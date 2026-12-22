//! Run: cargo run --example admitted_model -- MODEL.bin EXPECTED_SHA256 INPUT.wav
//! Optional fourth argument: retained-buffer budget in MiB (default: 4096).
//! The WAV must already be mono 16 kHz signed PCM16. Obtain the expected digest
//! independently from trusted model-store metadata.

use franken_whisper::native_engine::decode::DecodeParams;
use franken_whisper::native_engine::model_store::{
    AdmittedModel, CanonicalAudio, ModelAdmission, ModelAdmissionLimits, ModelStoreIdentity,
    SourceChargePolicy,
};
use franken_whisper::{FwError, FwResult};
use std::sync::Arc;
use std::time::Duration;

fn digest(value: &str) -> FwResult<[u8; 32]> {
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(FwError::InvalidRequest(
            "expected a 64-digit SHA-256".to_owned(),
        ));
    }
    let mut digest = [0; 32];
    for (byte, pair) in digest.iter_mut().zip(value.as_bytes().as_chunks::<2>().0) {
        let text = std::str::from_utf8(pair).expect("validated ASCII hex");
        *byte = u8::from_str_radix(text, 16).expect("validated hex pair");
    }
    Ok(digest)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !(3..=4).contains(&args.len()) {
        return Err(
            "usage: admitted_model MODEL.bin EXPECTED_SHA256 INPUT.wav [RESIDENT_MIB]".into(),
        );
    }
    let expected_digest = digest(&args[1])?;
    let resident_mib = args
        .get(3)
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(4096);
    let resident_bytes = resident_mib
        .checked_mul(1024 * 1024)
        .ok_or("buffer budget overflow")?;
    // The host owns file I/O. The admitted driver never receives this pathname.
    let source: Arc<[u8]> = std::fs::read(&args[0])?.into();
    let mut wav = hound::WavReader::open(&args[2])?;
    let spec = wav.spec();
    if spec.channels != 1
        || spec.sample_rate != 16_000
        || spec.bits_per_sample != 16
        || spec.sample_format != hound::SampleFormat::Int
    {
        return Err("input must be mono 16000 Hz signed PCM16 WAV".into());
    }
    let samples = wav
        .samples::<i16>()
        .map(|sample| sample.map(|value| f32::from(value) / 32768.0))
        .collect::<Result<Vec<_>, _>>()?;
    let admission = ModelAdmission::new(
        ModelStoreIdentity {
            store_id: "example-host-store".to_owned(),
            model_id: "whisper".to_owned(),
            sharing_authority: "example-session".to_owned(),
            generation: 1,
            sha256: expected_digest,
            preprocessing_revision: "pcm16-wav-to-f32-v1".to_owned(),
        },
        ModelAdmissionLimits {
            max_source_bytes: source.len(),
            max_resident_bytes: resident_bytes,
            max_workers: 2,
            max_read_bytes: 64 * 1024,
            source_charge_policy: SourceChargePolicy::SharedAllocation,
        },
    )?;
    let model = AdmittedModel::load(source, Arc::clone(&admission), || Ok(()))?;
    let result = model.transcribe(
        CanonicalAudio {
            samples: &samples,
            sample_rate_hz: 16_000,
            preprocessing_revision: "pcm16-wav-to-f32-v1",
        },
        &DecodeParams {
            n_threads: 2,
            ..DecodeParams::default()
        },
        &|| Ok(()),
    )?;
    let memory = model.resident_memory();
    let omissions: Vec<_> = result.output.dropped_windows.iter().map(|window| {
        serde_json::json!({"start_sec": window.start_sec, "end_sec": window.end_sec, "reason": window.reason})
    }).collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "model_sha256": args[1], "generation": result.identity.generation,
            "frontend_revision": result.frontend_revision, "sample_count": result.sample_count,
            "segments": result.output.segments, "dropped_windows": omissions,
            "retained_buffers": {
                "weights": memory.weight_bytes, "frontend": memory.frontend_bytes,
                "tokenizer": memory.tokenizer_bytes,
            },
        }))?
    );
    admission.revoke();
    assert!(
        !admission.snapshot().is_quiescent(),
        "live handle remains charged"
    );
    drop(model);
    if !admission.wait_for_quiescence(Duration::from_secs(1)) {
        return Err("driver-owned resources did not quiesce".into());
    }
    eprintln!("admission revoked; all driver-owned sources and buffers released");
    Ok(())
}
