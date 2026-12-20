//! Reproducible FrankenOS UCR-18 (`bd-fos-ucr-18-171`) public-interface
//! consumer report for `franken_whisper::native_engine::model_store`.
//!
//! Exercises:
//! 1. Pinned immutable artifact admission (`ModelStoreIdentity`, `ModelAdmission`,
//!    `AdmittedModel`) without ambient path resolution, caches, or downloads.
//! 2. Digest tamper rejection & admission withdrawal leaving zero stale entries
//!    and full quiescence.
//! 3. Private (`PerLoad`) vs shared (`SharedAllocation`) overlap charging policy
//!    and resident-byte accounting through quiescence.
//! 4. Preprocessing revision invalidation requiring fresh admission/state.
//! 5. Optional real-speech parity check against pinned `ggml-tiny.en.bin` when
//!    `FW_MODEL_STORE_TINY_EN` is set (reported explicitly as `unrun=1` when unset).
//!
//! Run normal pass check:
//!   `cargo run --locked --example ucr18_model_store_consumer`
//!
//! Run intentional failing control (exits 1 with `FIRST_DIVERGENCE`):
//!   `cargo run --locked --example ucr18_model_store_consumer -- --failing-control`

#![forbid(unsafe_code)]

use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use franken_whisper::FwError;
use franken_whisper::native_engine::decode::{AudioCtxPolicy, DecodeParams, LoadedModel};
use franken_whisper::native_engine::ggml::GgmlModel;
use franken_whisper::native_engine::model_store::{
    AdmittedModel, CanonicalAudio, FRONTEND_REVISION, ModelAdmission, ModelAdmissionLimits,
    ModelStoreIdentity, SourceChargePolicy, synthetic_qualification_ggml_bytes,
};
use franken_whisper::native_engine::{ComputeDevicePolicy, with_compute_policy};
use sha2::{Digest, Sha256};

const PINNED_TINY_EN_SHA256: &str =
    "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f";

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn synthetic_pcm_16k(len: usize, freq_hz: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = (i as f32) / 16_000.0;
            (2.0 * std::f32::consts::PI * freq_hz * t).sin() * 0.25
        })
        .collect()
}

fn main() -> ExitCode {
    let failing_control = std::env::args().any(|a| a == "--failing-control");
    let source: Arc<[u8]> = synthetic_qualification_ggml_bytes().into();
    let digest_bytes: [u8; 32] = Sha256::digest(&source).into();
    let digest_hex = hex_lower(&digest_bytes);
    let samples = synthetic_pcm_16k(4800, 440.0);

    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut unrun = 0usize;

    println!("UCR-18 Speech Model Store & Admission Consumer Report (franken_whisper)");
    println!("  store_label=redacted:host-model-store.v1 frontend={FRONTEND_REVISION}");
    println!(
        "  synthetic_model_bytes={} synthetic_model_sha256={digest_hex}",
        source.len()
    );

    if failing_control {
        // Intentional failing control: tamper with expected digest and assert
        // explicit divergence reporting + non-zero exit.
        let mut expected = digest_bytes;
        expected[0] ^= 0xff;
        failed += 1;
        println!(
            "  [FAIL] FIRST_DIVERGENCE case=failing_control_digest_tamper expected={} observed={}",
            hex_lower(&expected),
            digest_hex
        );
        println!("SUMMARY passed={passed} failed={failed} unrun={unrun}");
        return ExitCode::FAILURE;
    }

    let base_identity = ModelStoreIdentity {
        store_id: "redacted:host-model-store.v1".into(),
        model_id: "synthetic-whisper-ucr18".into(),
        sharing_authority: "redacted:authority-alpha".into(),
        generation: 1,
        sha256: digest_bytes,
        preprocessing_revision: "pcm16k-rev-1".into(),
    };

    // Case 1: Digest tamper fails closed with zero stale entries and full quiescence.
    let mut tampered_id = base_identity.clone();
    tampered_id.sha256[31] ^= 1;
    let tamper_grant = ModelAdmission::new(
        tampered_id,
        ModelAdmissionLimits {
            max_source_bytes: source.len(),
            max_resident_bytes: 128 * 1024 * 1024,
            max_workers: 2,
            max_read_bytes: 64 * 1024,
            source_charge_policy: SourceChargePolicy::SharedAllocation,
        },
    )
    .expect("tamper grant");
    let tamper_err = AdmittedModel::load(Arc::clone(&source), Arc::clone(&tamper_grant), || Ok(()));
    if tamper_err.is_err() && tamper_grant.snapshot().is_quiescent() {
        passed += 1;
        println!("  [PASS] digest_tamper_rejected: quiescent=true source_bytes=0 resident_bytes=0");
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=digest_tamper_rejected");
    }

    // Case 2: Overlap charging policy distinguishes PerLoad vs SharedAllocation
    // and accounts resident bytes cleanly through quiescence.
    let shared_grant = ModelAdmission::new(
        base_identity.clone(),
        ModelAdmissionLimits {
            max_source_bytes: source.len(),
            max_resident_bytes: 256 * 1024 * 1024,
            max_workers: 2,
            max_read_bytes: 64 * 1024,
            source_charge_policy: SourceChargePolicy::SharedAllocation,
        },
    )
    .expect("shared grant");
    let m_shared_1 = AdmittedModel::load(Arc::clone(&source), Arc::clone(&shared_grant), || Ok(()))
        .expect("shared load 1");
    let m_shared_2 = AdmittedModel::load(Arc::clone(&source), Arc::clone(&shared_grant), || Ok(()))
        .expect("shared load 2");
    let snap_shared = shared_grant.snapshot();

    let perload_grant = ModelAdmission::new(
        base_identity.clone(),
        ModelAdmissionLimits {
            max_source_bytes: source.len(),
            max_resident_bytes: 256 * 1024 * 1024,
            max_workers: 2,
            max_read_bytes: 64 * 1024,
            source_charge_policy: SourceChargePolicy::PerLoad,
        },
    )
    .expect("perload grant");
    let m_priv = AdmittedModel::load(Arc::clone(&source), Arc::clone(&perload_grant), || Ok(()))
        .expect("private load 1");
    let perload_second =
        AdmittedModel::load(Arc::clone(&source), Arc::clone(&perload_grant), || Ok(()));

    if snap_shared.loaded_models == 2
        && snap_shared.source_bytes == source.len()
        && snap_shared.resident_bytes == m_shared_1.resident_memory().total_bytes() * 2
        && perload_second.is_err()
    {
        passed += 1;
        println!(
            "  [PASS] overlap_charging_policy: shared_loaded=2 shared_source_bytes={} shared_resident_bytes={} perload_second_rejected=true",
            snap_shared.source_bytes, snap_shared.resident_bytes
        );
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=overlap_charging_policy");
    }

    // Case 3: Private vs shared decode parity & preprocessing-revision mismatch refusal.
    let params = DecodeParams {
        n_threads: 1,
        no_gpu: true,
        audio_ctx: AudioCtxPolicy::Fixed(64),
        bypass_transcript_cache: true,
        suppress_global_segment_hook: true,
        ..DecodeParams::default()
    };
    let out_priv = m_priv
        .transcribe(
            CanonicalAudio {
                samples: &samples,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-rev-1",
            },
            &params,
            &|| Ok(()),
        )
        .expect("priv decode");
    let out_shared = m_shared_1
        .transcribe(
            CanonicalAudio {
                samples: &samples,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-rev-1",
            },
            &params,
            &|| Ok(()),
        )
        .expect("shared decode");
    let pre_mismatch = m_shared_1.transcribe(
        CanonicalAudio {
            samples: &samples,
            sample_rate_hz: 16_000,
            preprocessing_revision: "pcm16k-rev-2",
        },
        &params,
        &|| Ok(()),
    );
    if out_priv.sample_sha256 == out_shared.sample_sha256
        && serde_json::to_value(&out_priv.output.segments).ok()
            == serde_json::to_value(&out_shared.output.segments).ok()
        && matches!(pre_mismatch, Err(FwError::InvalidRequest(_)))
    {
        passed += 1;
        println!(
            "  [PASS] private_vs_shared_and_preprocessing_guard: sample_sha256={} mismatch_rejected=true",
            hex_lower(&out_priv.sample_sha256)
        );
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=private_vs_shared_and_preprocessing_guard");
    }

    // Case 4: Withdrawal blocks subsequent inference and releases all charges on quiescence.
    shared_grant.revoke();
    let post_revoke = m_shared_1.transcribe(
        CanonicalAudio {
            samples: &samples,
            sample_rate_hz: 16_000,
            preprocessing_revision: "pcm16k-rev-1",
        },
        &params,
        &|| Ok(()),
    );
    let quiescent_while_live = shared_grant.wait_for_quiescence(Duration::ZERO);
    drop(m_shared_1);
    drop(m_shared_2);
    let quiescent_after_drop = shared_grant.wait_for_quiescence(Duration::from_secs(1));
    perload_grant.revoke();
    drop(m_priv);
    let priv_quiescent = perload_grant.wait_for_quiescence(Duration::from_secs(1));

    if matches!(post_revoke, Err(FwError::Cancelled(_)))
        && !quiescent_while_live
        && quiescent_after_drop
        && priv_quiescent
    {
        passed += 1;
        println!(
            "  [PASS] withdrawal_and_quiescence: post_revoke_cancelled=true quiescent_while_live=false quiescent_after_drop=true"
        );
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=withdrawal_and_quiescence");
    }

    // Case 5 (optional real pinned model): ggml-tiny.en.bin + checked-in JFK speech fixture.
    if let Some(model_path) = std::env::var_os("FW_MODEL_STORE_TINY_EN") {
        let real_bytes: Arc<[u8]> = std::fs::read(&model_path)
            .expect("read FW_MODEL_STORE_TINY_EN")
            .into();
        let real_digest: [u8; 32] = Sha256::digest(&real_bytes).into();
        let real_hex = hex_lower(&real_digest);
        if real_hex != PINNED_TINY_EN_SHA256 {
            failed += 1;
            println!(
                "  [FAIL] FIRST_DIVERGENCE case=real_tiny_en_digest expected={PINNED_TINY_EN_SHA256} observed={real_hex}"
            );
        } else {
            let wav_path = std::path::Path::new("tests/fixtures/native/jfk_cut8.bin");
            let mut wav = hound::WavReader::open(wav_path).expect("open jfk_cut8.bin");
            let jfk: Vec<f32> = wav
                .samples::<i16>()
                .map(|s| f32::from(s.expect("sample")) / 32768.0)
                .collect();
            let real_params = DecodeParams {
                n_threads: 1,
                timestamps: true,
                no_gpu: true,
                bypass_transcript_cache: true,
                suppress_global_segment_hook: true,
                ..DecodeParams::default()
            };
            let ordinary = with_compute_policy(1, ComputeDevicePolicy::CpuOnly, || {
                let loaded =
                    LoadedModel::from_ggml(GgmlModel::load(std::path::Path::new(&model_path))?)?;
                franken_whisper::native_engine::decode::transcribe_samples(
                    &loaded,
                    &jfk,
                    &real_params,
                    &|| Ok(()),
                )
            })
            .expect("ordinary pool")
            .expect("ordinary decode");

            let real_grant = ModelAdmission::new(
                ModelStoreIdentity {
                    store_id: "redacted:host-model-store.v1".into(),
                    model_id: "ggml-tiny.en".into(),
                    sharing_authority: "redacted:authority-jfk".into(),
                    generation: 1,
                    sha256: real_digest,
                    preprocessing_revision: "pcm16k-wav-v1".into(),
                },
                ModelAdmissionLimits {
                    max_source_bytes: real_bytes.len(),
                    max_resident_bytes: 512 * 1024 * 1024,
                    max_workers: 4,
                    max_read_bytes: 64 * 1024,
                    source_charge_policy: SourceChargePolicy::SharedAllocation,
                },
            )
            .expect("real grant");
            let real_model = AdmittedModel::load(real_bytes, Arc::clone(&real_grant), || Ok(()))
                .expect("real admitted load");
            let admitted = real_model
                .transcribe(
                    CanonicalAudio {
                        samples: &jfk,
                        sample_rate_hz: 16_000,
                        preprocessing_revision: "pcm16k-wav-v1",
                    },
                    &DecodeParams {
                        n_threads: 4,
                        ..real_params
                    },
                    &|| Ok(()),
                )
                .expect("admitted real decode");
            let matches = !ordinary.segments.is_empty()
                && serde_json::to_value(&ordinary.segments).ok()
                    == serde_json::to_value(&admitted.output.segments).ok();
            let resident = real_model.resident_memory().total_bytes();
            real_grant.revoke();
            drop(real_model);
            let q = real_grant.wait_for_quiescence(Duration::from_secs(1));
            if matches && q {
                passed += 1;
                println!(
                    "  [PASS] real_tiny_en_jfk_parity: model_sha256={real_hex} segments={} resident_bytes={resident} quiescent=true",
                    admitted.output.segments.len()
                );
            } else {
                failed += 1;
                println!("  [FAIL] FIRST_DIVERGENCE case=real_tiny_en_jfk_parity");
            }
        }
    } else {
        unrun += 1;
        println!(
            "  [UNRUN] real_tiny_en_jfk_parity: set FW_MODEL_STORE_TINY_EN=/path/to/ggml-tiny.en.bin (expected sha256 {PINNED_TINY_EN_SHA256})"
        );
    }

    println!("SUMMARY passed={passed} failed={failed} unrun={unrun}");
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
