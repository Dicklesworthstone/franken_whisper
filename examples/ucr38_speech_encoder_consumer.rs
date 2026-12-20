//! Reproducible FrankenOS UCR-38 (`bd-fos-ucr-38-avo`) public-interface
//! consumer report for `franken_whisper::native_engine::encoder_state`.
//!
//! Run normal pass check (offline synthetic model; also exercises real pinned
//! `ggml-tiny.en.bin` + checked-in JFK speech when `FW_MODEL_STORE_TINY_EN` is set):
//!   `cargo run --locked --example ucr38_speech_encoder_consumer`
//!
//! Run intentional failing control (exits 1 with `FIRST_DIVERGENCE`):
//!   `cargo run --locked --example ucr38_speech_encoder_consumer -- --failing-control`

#![forbid(unsafe_code)]

use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use franken_whisper::FwError;
use franken_whisper::native_engine::encoder_state::{
    AudioFrameMask, ExactAudioInputKey, PrivateSpeechContinuationConfig,
    SPEECH_ATTENTION_PAGE_SCHEMA_VERSION, SPEECH_ENCODER_CONTRACT_VERSION, SpeechEncoderPrefixKey,
    SpeechEncoderStatePool, SpeechModelKey, SpeechNumericRouteKey, SpeechPagePlacementHint,
    SpeechPoolConfig, SpeechPoolTraceEvent, SpeechSharingAuthorityKey, decode_private_continuation,
};
use franken_whisper::native_engine::model_store::{
    AdmittedModel, CanonicalAudio, ModelAdmission, ModelAdmissionLimits, ModelStoreIdentity,
    SourceChargePolicy, synthetic_qualification_ggml_bytes,
};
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

fn synth_audio(samples: usize, freq_hz: f32, phase: f32) -> Vec<f32> {
    (0..samples)
        .map(|i| {
            let t = (i as f32) / 16_000.0;
            let a = (2.0 * std::f32::consts::PI * freq_hz * t + phase).sin();
            let b = (2.0 * std::f32::consts::PI * (freq_hz * 1.7) * t).cos() * 0.4;
            (a + b) * 0.2
        })
        .collect()
}

fn main() -> ExitCode {
    let failing_control = std::env::args().any(|a| a == "--failing-control");

    let source: Arc<[u8]> = synthetic_qualification_ggml_bytes().into();
    let digest: [u8; 32] = Sha256::digest(&source).into();
    let digest_hex = hex_lower(&digest);

    let grant = ModelAdmission::new(
        ModelStoreIdentity {
            store_id: "redacted:host-model-store.v1".to_owned(),
            model_id: "synthetic-whisper-g4".to_owned(),
            sharing_authority: "tenant-redacted-alpha".to_owned(),
            generation: 1,
            sha256: digest,
            preprocessing_revision: "pcm16k-v1".to_owned(),
        },
        ModelAdmissionLimits {
            max_source_bytes: source.len() * 2,
            max_resident_bytes: 128 * 1024 * 1024,
            max_workers: 4,
            max_read_bytes: 64 * 1024,
            source_charge_policy: SourceChargePolicy::SharedAllocation,
        },
    )
    .expect("grant");
    let model = AdmittedModel::load(source, Arc::clone(&grant), || Ok(())).expect("load");
    let state_dim = model.hparams().n_audio_state as usize;

    let target_pcm = synth_audio(4800, 340.0, 0.0);
    let neighbor_a = synth_audio(4800, 620.0, 0.5);
    let neighbor_b = synth_audio(4800, 910.0, 1.1);
    let mask = AudioFrameMask::unmasked(32);

    let target_audio = CanonicalAudio {
        samples: &target_pcm,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let target_key = SpeechEncoderPrefixKey {
        contract_version: SPEECH_ENCODER_CONTRACT_VERSION,
        input: ExactAudioInputKey::from_canonical_audio(&target_audio, 0, 32, &mask)
            .expect("target key"),
        model: SpeechModelKey::from_admitted_model(&model),
        authority: SpeechSharingAuthorityKey::from_admitted_model(&model),
        numeric_route: SpeechNumericRouteKey::g4_whisper_cpu_f32(),
    };
    let na_audio = CanonicalAudio {
        samples: &neighbor_a,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let na_key = SpeechEncoderPrefixKey {
        contract_version: SPEECH_ENCODER_CONTRACT_VERSION,
        input: ExactAudioInputKey::from_canonical_audio(&na_audio, 0, 32, &mask).expect("na key"),
        model: SpeechModelKey::from_admitted_model(&model),
        authority: SpeechSharingAuthorityKey::from_admitted_model(&model),
        numeric_route: SpeechNumericRouteKey::g4_whisper_cpu_f32(),
    };
    let nb_audio = CanonicalAudio {
        samples: &neighbor_b,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let nb_key = SpeechEncoderPrefixKey {
        contract_version: SPEECH_ENCODER_CONTRACT_VERSION,
        input: ExactAudioInputKey::from_canonical_audio(&nb_audio, 0, 32, &mask).expect("nb key"),
        model: SpeechModelKey::from_admitted_model(&model),
        authority: SpeechSharingAuthorityKey::from_admitted_model(&model),
        numeric_route: SpeechNumericRouteKey::g4_whisper_cpu_f32(),
    };

    let cfg = SpeechPoolConfig {
        physical_page_capacity_frames: 6,
        state_dim,
        max_live_bytes: 16 * 1024 * 1024,
    };

    let mut passed = 0usize;
    let mut failed = 0usize;
    // Unrun cell for G5 local text decoder sharing (tracked separately at G5 per UCR-38).
    let mut unrun = 1usize;

    println!("UCR-38 Immutable Speech Encoder-Frame & Attention-Page Report (franken_whisper)");
    println!(
        "  contract_version={SPEECH_ENCODER_CONTRACT_VERSION} attention_page_schema={SPEECH_ATTENTION_PAGE_SCHEMA_VERSION} route={}",
        target_key.numeric_route.route_id
    );
    println!(
        "  authority={} model={} weights_sha256={digest_hex}",
        target_key.authority.redacted_label(),
        target_key.model.model_id
    );
    println!(
        "  target_pcm_sha256={} samples={}",
        target_key.input.audio_samples_sha256, target_key.input.sample_count
    );

    let pool_iso = SpeechEncoderStatePool::new(cfg).expect("pool_iso");
    let iso = pool_iso
        .get_or_encode_isolated(
            &model,
            target_key.clone(),
            target_audio,
            SpeechPagePlacementHint {
                logical_chunk_start_offset_frames: 0,
            },
            1,
            &|| Ok(()),
        )
        .expect("iso");

    let pool_batch = SpeechEncoderStatePool::new(cfg).expect("pool_batch");
    let batch = pool_batch
        .get_or_encode_batch(
            &model,
            &[
                (
                    na_key,
                    na_audio,
                    SpeechPagePlacementHint {
                        logical_chunk_start_offset_frames: 0,
                    },
                ),
                (
                    target_key.clone(),
                    CanonicalAudio {
                        samples: &target_pcm,
                        sample_rate_hz: 16_000,
                        preprocessing_revision: "pcm16k-v1",
                    },
                    SpeechPagePlacementHint {
                        logical_chunk_start_offset_frames: 4,
                    },
                ),
                (
                    nb_key,
                    nb_audio,
                    SpeechPagePlacementHint {
                        logical_chunk_start_offset_frames: 2,
                    },
                ),
            ],
            4,
            &|| Ok(()),
        )
        .expect("batch");
    let batched_target = &batch[1];

    if failing_control {
        let expected = iso.state().reconstruct_logical_mat();
        let mut observed = batched_target.state().reconstruct_logical_mat();
        observed.data[9] = f32::from_bits(observed.data[9].to_bits() ^ 1);
        let div = expected
            .data
            .iter()
            .zip(observed.data.iter())
            .enumerate()
            .find_map(|(i, (e, o))| {
                if e.to_bits() != o.to_bits() {
                    Some((i, e.to_bits(), o.to_bits()))
                } else {
                    None
                }
            });
        if let Some((idx, eb, ob)) = div {
            failed += 1;
            println!(
                "  [FAIL] FIRST_DIVERGENCE case=failing_control_1ulp element={idx} expected_bits=0x{eb:08x} observed_bits=0x{ob:08x}"
            );
            println!("SUMMARY passed={passed} failed={failed} unrun={unrun}");
            return ExitCode::FAILURE;
        }
    }

    // Case 1: Isolated vs batched bit-exact parity across physical page boundaries.
    let parity = iso.state().bit_exact_parity(batched_target.state());
    let dec_a = PrivateSpeechContinuationConfig {
        session_id: "redacted:caller-a".to_owned(),
        language: Some("en".to_owned()),
        translate: false,
        private_prompt_tokens: vec![3, 9, 17],
        max_decode_tokens: 6,
        worker_grant: 1,
    };
    let out_iso =
        decode_private_continuation(&model, iso.state(), &dec_a, &|| Ok(())).expect("out_iso");
    let out_batch = decode_private_continuation(&model, batched_target.state(), &dec_a, &|| Ok(()))
        .expect("out_batch");
    if parity.bit_exact
        && iso.state().physical_page_ids() != batched_target.state().physical_page_ids()
        && out_iso == out_batch
    {
        passed += 1;
        println!(
            "  [PASS] isolated_vs_batched_page_boundary_parity: bit_exact=true frames={} bytes={} iso_pages={:?}(off={}) batch_pages={:?}(off={}) encoder_sha256={} mel_sha256={}",
            iso.state().frame_count,
            parity.compared_bytes,
            iso.state().physical_page_ids(),
            iso.state().logical_chunk_start_offset_frames,
            batched_target.state().physical_page_ids(),
            batched_target.state().logical_chunk_start_offset_frames,
            parity.expected_sha256,
            iso.state().mel_bytes_sha256
        );
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=isolated_vs_batched_page_boundary_parity");
    }

    // Case 2: Private continuation isolation on shared hit.
    let hit = pool_iso
        .get_or_encode_isolated(
            &model,
            target_key.clone(),
            CanonicalAudio {
                samples: &target_pcm,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-v1",
            },
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("hit");
    let dec_b = PrivateSpeechContinuationConfig {
        session_id: "redacted:caller-b".to_owned(),
        language: Some("en".to_owned()),
        translate: false,
        private_prompt_tokens: vec![24, 38, 51],
        max_decode_tokens: 6,
        worker_grant: 1,
    };
    let out_b =
        decode_private_continuation(&model, hit.state(), &dec_b, &|| Ok(())).expect("out_b");
    if hit.was_cache_hit()
        && out_b.source_encoder_bytes_sha256 == out_iso.source_encoder_bytes_sha256
        && out_b.private_continuation_sha256 != out_iso.private_continuation_sha256
    {
        passed += 1;
        println!(
            "  [PASS] private_decoder_continuation_isolation: shared_slot={} hit=true caller_a_cont={} caller_b_cont={} private_kv_bytes={}",
            hit.state().slot_id,
            &out_iso.private_continuation_sha256[..16],
            &out_b.private_continuation_sha256[..16],
            out_b.private_kv_bytes
        );
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=private_decoder_continuation_isolation");
    }

    // Case 3: Authority & 1-sample mutations force misses.
    let mut alt_auth = target_key.clone();
    alt_auth.authority.sharing_authority = "tenant-redacted-beta".to_owned();
    let l_auth = pool_iso
        .get_or_encode_isolated(
            &model,
            alt_auth,
            CanonicalAudio {
                samples: &target_pcm,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-v1",
            },
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("alt auth");
    let mut edited_pcm = target_pcm.clone();
    edited_pcm[777] += 0.25;
    let edited_audio = CanonicalAudio {
        samples: &edited_pcm,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let edited_key = SpeechEncoderPrefixKey {
        contract_version: SPEECH_ENCODER_CONTRACT_VERSION,
        input: ExactAudioInputKey::from_canonical_audio(&edited_audio, 0, 32, &mask)
            .expect("edited key"),
        model: SpeechModelKey::from_admitted_model(&model),
        authority: SpeechSharingAuthorityKey::from_admitted_model(&model),
        numeric_route: SpeechNumericRouteKey::g4_whisper_cpu_f32(),
    };
    let l_sample = pool_iso
        .get_or_encode_isolated(
            &model,
            edited_key,
            edited_audio,
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("edited sample");
    if !l_auth.was_cache_hit()
        && !l_sample.was_cache_hit()
        && l_sample.state().encoder_bytes_sha256 != iso.state().encoder_bytes_sha256
    {
        passed += 1;
        println!(
            "  [PASS] authority_and_sample_invalidation: auth_miss=true sample_miss=true encoder_changed=true mismatches_isolated={}",
            pool_iso.accounting().authority_or_route_mismatches_isolated
        );
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=authority_and_sample_invalidation");
    }

    // Case 4: Fence retirement, cancellation, and logical-release vs physical-reuse trace.
    let fence1 = iso.completion_fence();
    let pages1 = iso.state().physical_page_ids();
    assert!(pool_iso.retire_key(&target_key));
    drop(hit);
    drop(iso);
    let before_fence = pool_iso.reclaim_retired_pages();
    pool_iso.retire_fence(fence1).expect("retire fence1");
    let after_fence = pool_iso.reclaim_retired_pages();

    let cancel_flag = AtomicBool::new(true);
    let cancel_res = pool_iso.get_or_encode_isolated(
        &model,
        target_key.clone(),
        CanonicalAudio {
            samples: &target_pcm,
            sample_rate_hz: 16_000,
            preprocessing_revision: "pcm16k-v1",
        },
        SpeechPagePlacementHint::default(),
        1,
        &|| {
            if cancel_flag.load(Ordering::Acquire) {
                Err(FwError::Cancelled("cancelled".to_owned()))
            } else {
                Ok(())
            }
        },
    );
    let reused = pool_iso
        .get_or_encode_isolated(
            &model,
            target_key,
            CanonicalAudio {
                samples: &target_pcm,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-v1",
            },
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("reused");
    let acct = pool_iso.accounting();
    let trace = pool_iso.trace();
    let trace_ok = trace.iter().any(|e| {
        matches!(
            e,
            SpeechPoolTraceEvent::LogicalReleased {
                slot_id: 1,
                remaining_readers: 0,
                fence_retired: false,
            }
        )
    }) && trace
        .iter()
        .any(|e| matches!(e, SpeechPoolTraceEvent::FenceRetired { slot_id: 1, .. }))
        && trace.iter().any(|e| {
            matches!(
                e,
                SpeechPoolTraceEvent::PhysicallyReclaimed { slot_id: 1, .. }
            )
        })
        && trace
            .iter()
            .any(|e| matches!(e, SpeechPoolTraceEvent::CancelledBeforeFence { .. }))
        && trace.iter().any(|e| {
            matches!(
                e,
                SpeechPoolTraceEvent::PhysicallyReused {
                    reused_physical_page_ids,
                    ..
                } if reused_physical_page_ids == &pages1
            )
        });
    if before_fence == 0
        && after_fence == pages1.len()
        && matches!(cancel_res, Err(FwError::Cancelled(_)))
        && reused.state().physical_page_ids() == pages1
        && trace_ok
    {
        passed += 1;
        println!(
            "  [PASS] fence_retirement_cancellation_and_reuse: reclaimed_before_fence={before_fence} reclaimed_after_fence={after_fence} reused_pages={:?} live_bytes={} peak_bytes={} reclaimed_bytes={} physical_reuses={} trace_events={}",
            reused.state().physical_page_ids(),
            acct.live_allocated_bytes,
            acct.peak_allocated_bytes,
            acct.reclaimed_bytes,
            acct.physical_page_reuses,
            trace.len()
        );
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=fence_retirement_cancellation_and_reuse");
    }

    // Case 5 (optional real pinned ggml-tiny.en.bin + checked-in JFK speech).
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
            let real_grant = ModelAdmission::new(
                ModelStoreIdentity {
                    store_id: "redacted:host-model-store.v1".to_owned(),
                    model_id: "ggml-tiny.en".to_owned(),
                    sharing_authority: "tenant-redacted-jfk".to_owned(),
                    generation: 1,
                    sha256: real_digest,
                    preprocessing_revision: "pcm16k-wav-v1".to_owned(),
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
                .expect("real tiny.en");
            let mut wav = hound::WavReader::open("tests/fixtures/native/jfk_cut8.bin")
                .expect("open jfk_cut8.bin");
            let jfk: Vec<f32> = wav
                .samples::<i16>()
                .map(|s| f32::from(s.expect("sample")) / 32768.0)
                .collect();
            let neighbor = synth_audio(jfk.len(), 261.63, 0.3);
            let jfk_mask = AudioFrameMask::unmasked(3000);
            let jfk_audio = CanonicalAudio {
                samples: &jfk,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-wav-v1",
            };
            let n_audio = CanonicalAudio {
                samples: &neighbor,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-wav-v1",
            };
            let jfk_key = SpeechEncoderPrefixKey {
                contract_version: SPEECH_ENCODER_CONTRACT_VERSION,
                input: ExactAudioInputKey::from_canonical_audio(&jfk_audio, 0, 3000, &jfk_mask)
                    .expect("jfk key"),
                model: SpeechModelKey::from_admitted_model(&real_model),
                authority: SpeechSharingAuthorityKey::from_admitted_model(&real_model),
                numeric_route: SpeechNumericRouteKey::g4_whisper_cpu_f32(),
            };
            let n_key = SpeechEncoderPrefixKey {
                contract_version: SPEECH_ENCODER_CONTRACT_VERSION,
                input: ExactAudioInputKey::from_canonical_audio(&n_audio, 0, 3000, &jfk_mask)
                    .expect("n key"),
                model: SpeechModelKey::from_admitted_model(&real_model),
                authority: SpeechSharingAuthorityKey::from_admitted_model(&real_model),
                numeric_route: SpeechNumericRouteKey::g4_whisper_cpu_f32(),
            };
            let rcfg = SpeechPoolConfig {
                physical_page_capacity_frames: 256,
                state_dim: real_model.hparams().n_audio_state as usize,
                max_live_bytes: 64 * 1024 * 1024,
            };
            let r_iso_pool = SpeechEncoderStatePool::new(rcfg).expect("r_iso");
            let r_iso = r_iso_pool
                .get_or_encode_isolated(
                    &real_model,
                    jfk_key.clone(),
                    jfk_audio,
                    SpeechPagePlacementHint {
                        logical_chunk_start_offset_frames: 0,
                    },
                    1,
                    &|| Ok(()),
                )
                .expect("r_iso encode");
            let r_batch_pool = SpeechEncoderStatePool::new(rcfg).expect("r_batch");
            let r_batch = r_batch_pool
                .get_or_encode_batch(
                    &real_model,
                    &[
                        (n_key, n_audio, SpeechPagePlacementHint::default()),
                        (
                            jfk_key,
                            CanonicalAudio {
                                samples: &jfk,
                                sample_rate_hz: 16_000,
                                preprocessing_revision: "pcm16k-wav-v1",
                            },
                            SpeechPagePlacementHint {
                                logical_chunk_start_offset_frames: 113,
                            },
                        ),
                    ],
                    4,
                    &|| Ok(()),
                )
                .expect("r_batch encode");
            let rp = r_iso.state().bit_exact_parity(r_batch[1].state());
            let rdec = PrivateSpeechContinuationConfig {
                session_id: "redacted:jfk-caller".to_owned(),
                language: Some("en".to_owned()),
                translate: false,
                private_prompt_tokens: Vec::new(),
                max_decode_tokens: 24,
                worker_grant: 2,
            };
            let rd_iso = decode_private_continuation(&real_model, r_iso.state(), &rdec, &|| Ok(()))
                .expect("rd_iso");
            let rd_batch =
                decode_private_continuation(&real_model, r_batch[1].state(), &rdec, &|| Ok(()))
                    .expect("rd_batch");
            if rp.bit_exact && rd_iso == rd_batch {
                passed += 1;
                println!(
                    "  [PASS] real_tiny_en_jfk_ucr38_parity: bit_exact=true frames={} bytes={} encoder_sha256={} decoded={:?}",
                    r_iso.state().frame_count,
                    rp.compared_bytes,
                    rp.expected_sha256,
                    rd_iso.decoded_text.trim()
                );
            } else {
                failed += 1;
                println!("  [FAIL] FIRST_DIVERGENCE case=real_tiny_en_jfk_ucr38_parity");
            }
        }
    } else {
        unrun += 1;
        println!(
            "  [UNRUN] real_tiny_en_jfk_ucr38_parity: set FW_MODEL_STORE_TINY_EN=/path/to/ggml-tiny.en.bin"
        );
    }

    println!(
        "SUMMARY passed={passed} failed={failed} unrun={unrun} (includes 1 g5-local-text-decoder cell)"
    );
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
