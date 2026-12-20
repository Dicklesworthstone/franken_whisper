#![forbid(unsafe_code)]
//! Standalone qualification & separate default vs int8 benchmark consumer for
//! `Dicklesworthstone/franken_whisper#24`.
//!
//! Run offline (deterministic synthetic model):
//!   `cargo run --locked --example audit24_weight_access_benchmark`
//! Run with live pinned `ggml-tiny.en.bin` (recommended in `--release`):
//!   `FW_MODEL_STORE_TINY_EN=/path/to/ggml-tiny.en.bin cargo run --locked --release --example audit24_weight_access_benchmark`
//! Intentional failing control (must exit 1 with `FIRST_DIVERGENCE`):
//!   `cargo run --locked --example audit24_weight_access_benchmark -- --failing-control`

use std::io::Cursor;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use franken_whisper::native_engine::decode::DecodeParams;
use franken_whisper::native_engine::model_store::{
    AdmittedModel, AdmittedReadOnlyMapping, CallerWeightSource, CanonicalAudio,
    ComputeArithmeticPath, ModelAdmission, ModelAdmissionLimits, ModelStoreIdentity,
    SourceChargePolicy, WeightAccessSelectionPolicy, synthetic_qualification_ggml_bytes,
};
use sha2::{Digest, Sha256};

const PINNED_TINY_EN_SHA256: &str =
    "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f";
const WHISPER_CPP_JFK_REFERENCE: &str =
    "And so my fellow Americans ask not what your country can do for you.";
const PREP_REV: &str = "audit24-bench-v1";

fn hex_digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn proc_memory_kib() -> (Option<u64>, Option<u64>) {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return (None, None);
    };
    let mut rss = None;
    let mut hwm = None;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        }
    }
    (rss, hwm)
}

fn normalized_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let r = normalized_words(reference);
    let h = normalized_words(hypothesis);
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let mut dp = vec![vec![0usize; h.len() + 1]; r.len() + 1];
    for (i, row) in dp.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=r.len() {
        for j in 1..=h.len() {
            let cost = usize::from(r[i - 1] != h[j - 1]);
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    dp[r.len()][h.len()] as f64 / r.len() as f64
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).ceil() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn measure_path(
    label: &str,
    model_bytes: &Arc<[u8]>,
    samples: &[f32],
    path: ComputeArithmeticPath,
    workers: usize,
    warm_runs: usize,
    reference_text: Option<&str>,
) -> Result<(String, usize), String> {
    let limits = ModelAdmissionLimits {
        max_source_bytes: model_bytes.len(),
        max_resident_bytes: 512 * 1024 * 1024,
        max_workers: 8,
        max_read_bytes: 64 * 1024,
        source_charge_policy: SourceChargePolicy::SharedAllocation,
    };
    let identity = ModelStoreIdentity {
        store_id: "audit24-bench-store".to_owned(),
        model_id: label.to_owned(),
        sharing_authority: format!("bench-{}", path.as_str()),
        generation: 1,
        sha256: Sha256::digest(model_bytes).into(),
        preprocessing_revision: PREP_REV.to_owned(),
    };
    let grant = ModelAdmission::new(identity, limits).map_err(|e| e.to_string())?;
    let bytes_for_read = Arc::clone(model_bytes);
    let source = CallerWeightSource::positioned(model_bytes.len() as u64, move |off, out| {
        let s = usize::try_from(off).expect("offset");
        let take = out.len().min(31_337).min(bytes_for_read.len() - s);
        out[..take].copy_from_slice(&bytes_for_read[s..s + take]);
        Ok(take)
    })
    .map_err(|e| e.to_string())?;

    let t_load = Instant::now();
    let model = AdmittedModel::load_from_weight_source(
        source,
        Arc::clone(&grant),
        WeightAccessSelectionPolicy::RequirePositionedReadWindows,
        path,
        512 * 1024,
        || Ok(()),
    )
    .map_err(|e| e.to_string())?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let audio = || CanonicalAudio {
        samples,
        sample_rate_hz: 16_000,
        preprocessing_revision: PREP_REV,
    };
    let params = DecodeParams {
        n_threads: workers,
        timestamps: true,
        no_gpu: true,
        bypass_transcript_cache: true,
        suppress_global_segment_hook: true,
        ..DecodeParams::default()
    };
    let scratch_cap = model.estimated_inference_scratch_bytes() + 4096;

    let t_cold = Instant::now();
    let cold = model
        .transcribe_with_scratch_budget(audio(), &params, scratch_cap, &|| Ok(()))
        .map_err(|e| e.to_string())?;
    let cold_decode_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    let cold_total_ms = load_ms + cold_decode_ms;

    let cold_json = serde_json::to_string(&cold.output.segments).map_err(|e| e.to_string())?;
    let mut warm_ms = Vec::with_capacity(warm_runs);
    for _ in 0..warm_runs {
        let t0 = Instant::now();
        let warm = model
            .transcribe_with_scratch_budget(audio(), &params, scratch_cap, &|| Ok(()))
            .map_err(|e| e.to_string())?;
        warm_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        let warm_json = serde_json::to_string(&warm.output.segments).map_err(|e| e.to_string())?;
        if warm_json != cold_json {
            return Err(format!(
                "FIRST_DIVERGENCE path={} cold_vs_warm_mismatch",
                path.as_str()
            ));
        }
    }
    warm_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = percentile_ms(&warm_ms, 0.50);
    let p95 = percentile_ms(&warm_ms, 0.95);
    let text = cold
        .output
        .segments
        .iter()
        .map(|s| s.text.trim())
        .collect::<Vec<_>>()
        .join(" ");
    let ts_span = match (cold.output.segments.first(), cold.output.segments.last()) {
        (Some(f), Some(l)) => format!(
            "[{:.2}..{:.2}]",
            f.start_sec.unwrap_or(0.0),
            l.end_sec.unwrap_or(0.0)
        ),
        _ => "[empty]".to_owned(),
    };
    let wer_str = reference_text.map_or_else(
        || "n/a".to_owned(),
        |r| format!("{:.4}", word_error_rate(r, &text)),
    );
    let receipt = model.weight_access_receipt();
    let resident_bytes = model.resident_memory().total_bytes();
    let infer_scratch = model.estimated_inference_scratch_bytes();
    let (rss_kib, hwm_kib) = proc_memory_kib();
    println!(
        "  [PASS] path={} precision={:?} source={} route={} workers={} load_ms={:.2} cold_decode_ms={:.2} cold_total_ms={:.2} warm_p50_ms={:.2} warm_p95_ms={:.2} resident_bytes={} source_bytes={} infer_scratch_bytes={} short_reads={} rss_kib={:?} hwm_kib={:?} wer={} span={} text={:?}",
        path.as_str(),
        receipt.encoder_precision,
        receipt.encoder_precision_source,
        receipt.route.as_str(),
        workers,
        load_ms,
        cold_decode_ms,
        cold_total_ms,
        p50,
        p95,
        resident_bytes,
        grant.snapshot().source_bytes,
        infer_scratch,
        receipt.short_reads,
        rss_kib,
        hwm_kib,
        wer_str,
        ts_span,
        text
    );
    drop(model);
    if !grant.wait_for_quiescence(Duration::from_secs(2)) {
        return Err(format!("grant failed to quiesce for {}", path.as_str()));
    }
    Ok((cold_json, resident_bytes))
}

fn main() -> ExitCode {
    let failing_control = std::env::args().any(|a| a == "--failing-control");
    println!(
        "Audit #24 Caller-Owned Weight Access & Deterministic CPU Scheduling Report (franken_whisper)"
    );
    println!(
        "  target={}-{} profile={}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );

    let synth_bytes: Arc<[u8]> = Arc::from(synthetic_qualification_ggml_bytes());
    let synth_pcm: Vec<f32> = (0..4_800)
        .map(|i| 0.25 * ((i as f32 / 16_000.0) * 2.0 * std::f32::consts::PI * 300.0).sin())
        .collect();
    println!(
        "  synthetic_model_sha256={} bytes={}",
        hex_digest(&synth_bytes),
        synth_bytes.len()
    );

    if failing_control {
        let mapping =
            AdmittedReadOnlyMapping::new(Arc::clone(&synth_bytes), 4096).expect("mapping");
        let limits = ModelAdmissionLimits {
            max_source_bytes: synth_bytes.len() - 1,
            max_resident_bytes: 128 * 1024 * 1024,
            max_workers: 4,
            max_read_bytes: 4096,
            source_charge_policy: SourceChargePolicy::PerLoad,
        };
        let identity = ModelStoreIdentity {
            store_id: "audit24-control".to_owned(),
            model_id: "synthetic".to_owned(),
            sharing_authority: "control".to_owned(),
            generation: 1,
            sha256: Sha256::digest(&synth_bytes).into(),
            preprocessing_revision: PREP_REV.to_owned(),
        };
        let grant = ModelAdmission::new(identity, limits).expect("grant");
        let err = AdmittedModel::load_from_weight_source(
            CallerWeightSource::admitted_mapping(mapping).expect("src"),
            grant,
            WeightAccessSelectionPolicy::RequireAdmittedMapping,
            ComputeArithmeticPath::Default,
            64 * 1024,
            || Ok(()),
        )
        .err()
        .expect("intentional failing control must refuse over-budget mapping");
        println!(
            "  [FAIL] FIRST_DIVERGENCE case=failing_control_over_budget_mapping expected=admitted observed={err}"
        );
        println!("SUMMARY passed=0 failed=1 unrun=0");
        return ExitCode::from(1);
    }

    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut unrun = 0usize;

    match measure_path(
        "synthetic-whisper",
        &synth_bytes,
        &synth_pcm,
        ComputeArithmeticPath::Default,
        4,
        2,
        None,
    ) {
        Ok(_) => passed += 1,
        Err(e) => {
            println!("  [FAIL] synthetic_default: {e}");
            failed += 1;
        }
    }
    match measure_path(
        "synthetic-whisper",
        &synth_bytes,
        &synth_pcm,
        ComputeArithmeticPath::Int8Encoder,
        4,
        2,
        None,
    ) {
        Ok(_) => passed += 1,
        Err(e) => {
            println!("  [FAIL] synthetic_int8: {e}");
            failed += 1;
        }
    }

    if let Some(tiny_path) = std::env::var_os("FW_MODEL_STORE_TINY_EN") {
        let tiny_bytes: Arc<[u8]> = std::fs::read(&tiny_path)
            .expect("read FW_MODEL_STORE_TINY_EN")
            .into();
        let sha = hex_digest(&tiny_bytes);
        if sha != PINNED_TINY_EN_SHA256 {
            println!(
                "  [FAIL] FIRST_DIVERGENCE case=tiny_en_digest expected={PINNED_TINY_EN_SHA256} observed={sha}"
            );
            failed += 1;
        } else {
            let mut wav = hound::WavReader::new(Cursor::new(include_bytes!(
                "../tests/fixtures/native/jfk_cut8.bin"
            )))
            .expect("read jfk_cut8.bin");
            let jfk: Vec<f32> = wav
                .samples::<i16>()
                .map(|s| f32::from(s.expect("sample")) / 32768.0)
                .collect();
            println!(
                "  pinned_tiny_en_sha256={sha} bytes={} fixture=jfk_cut8.bin samples={}",
                tiny_bytes.len(),
                jfk.len()
            );
            for path in [
                ComputeArithmeticPath::Default,
                ComputeArithmeticPath::Int8Encoder,
            ] {
                match measure_path(
                    "ggml-tiny.en.bin",
                    &tiny_bytes,
                    &jfk,
                    path,
                    4,
                    3,
                    Some(WHISPER_CPP_JFK_REFERENCE),
                ) {
                    Ok(_) => passed += 1,
                    Err(e) => {
                        println!("  [FAIL] tiny_en_{}: {e}", path.as_str());
                        failed += 1;
                    }
                }
            }
        }
    } else {
        println!(
            "  [UNRUN] pinned_tiny_en_default_and_int8_bench: set FW_MODEL_STORE_TINY_EN=/path/to/ggml-tiny.en.bin (2 cells: default + int8)"
        );
        unrun += 2;
    }

    println!("SUMMARY passed={passed} failed={failed} unrun={unrun}");
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
