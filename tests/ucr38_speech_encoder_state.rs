//! Focused FrankenOS UCR-38 (`bd-fos-ucr-38-avo`) acceptance suite for
//! `franken_whisper::native_engine::encoder_state`.
//!
//! Exercises real Whisper `log_mel`, `encoder::forward_from_full_mel_window`,
//! and `DecoderState` private continuations through `AdmittedModel` and
//! `SpeechEncoderStatePool`:
//!
//! 1. Isolated vs batched bit-exact parity across physical attention-page
//!    boundaries, varied chunk boundaries, and changed batch neighbors.
//! 2. Changing authority, generation, numeric route, preprocessing revision,
//!    mask, chunk position, or a single PCM audio sample forces a miss.
//! 3. Strict private decoder continuation isolation over shared immutable
//!    encoder frames.
//! 4. Completion-fence retirement, allocation accounting, budget refusal, and
//!    cancellation/reset trace separating logical release from physical reuse.
//! 5. Optional real pinned `ggml-tiny.en.bin` + real 8-second JFK speech parity
//!    gate (`#[ignore]`, armed by `FW_MODEL_STORE_TINY_EN`).

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use franken_whisper::FwError;
use franken_whisper::native_engine::encoder_state::{
    AudioFrameMask, ExactAudioInputKey, PrivateSpeechContinuationConfig,
    SPEECH_ENCODER_CONTRACT_VERSION, SpeechEncoderPrefixKey, SpeechEncoderStatePool,
    SpeechModelKey, SpeechNumericRouteKey, SpeechPagePlacementHint, SpeechPoolConfig,
    SpeechPoolTraceEvent, SpeechReductionContract, SpeechSharingAuthorityKey,
    decode_private_continuation,
};
use franken_whisper::native_engine::model_store::{
    AdmittedModel, CanonicalAudio, ModelAdmission, ModelAdmissionLimits, ModelStoreIdentity,
    SourceChargePolicy, synthetic_qualification_ggml_bytes,
};
use sha2::{Digest, Sha256};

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

fn load_synthetic_admitted(
    pre_rev: &str,
    authority: &str,
    generation: u64,
) -> (Arc<ModelAdmission>, AdmittedModel) {
    let bytes: Arc<[u8]> = synthetic_qualification_ggml_bytes().into();
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    let grant = ModelAdmission::new(
        ModelStoreIdentity {
            store_id: "ucr38-store".to_owned(),
            model_id: "synthetic-whisper-g4".to_owned(),
            sharing_authority: authority.to_owned(),
            generation,
            sha256: digest,
            preprocessing_revision: pre_rev.to_owned(),
        },
        ModelAdmissionLimits {
            max_source_bytes: bytes.len() * 2,
            max_resident_bytes: 128 * 1024 * 1024,
            max_workers: 4,
            max_read_bytes: 64 * 1024,
            source_charge_policy: SourceChargePolicy::SharedAllocation,
        },
    )
    .expect("grant");
    let model = AdmittedModel::load(bytes, Arc::clone(&grant), || Ok(())).expect("load");
    (grant, model)
}

fn build_key(
    model: &AdmittedModel,
    audio: &CanonicalAudio<'_>,
    chunk_offset: usize,
    chunk_n_frames: usize,
    mask: &AudioFrameMask,
) -> SpeechEncoderPrefixKey {
    SpeechEncoderPrefixKey {
        contract_version: SPEECH_ENCODER_CONTRACT_VERSION,
        input: ExactAudioInputKey::from_canonical_audio(audio, chunk_offset, chunk_n_frames, mask)
            .expect("audio key"),
        model: SpeechModelKey::from_admitted_model(model),
        authority: SpeechSharingAuthorityKey::from_admitted_model(model),
        numeric_route: SpeechNumericRouteKey::g4_whisper_cpu_f32(),
    }
}

#[test]
fn isolated_vs_batched_page_and_chunk_boundary_parity_is_bit_exact() {
    let (_grant, model) = load_synthetic_admitted("pcm16k-v1", "auth-alpha", 1);
    let state_dim = model.hparams().n_audio_state as usize; // 16
    let mask = AudioFrameMask::unmasked(32);

    // 4800 samples = 0.3s (30 mel frames, padded cleanly to 32 mel frames -> 16 encoder frames).
    let target_pcm = synth_audio(4800, 320.0, 0.0);
    let neighbor_a_pcm = synth_audio(4800, 610.0, 0.4);
    let neighbor_b_pcm = synth_audio(4800, 890.0, 1.1);

    let target_audio = CanonicalAudio {
        samples: &target_pcm,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let na_audio = CanonicalAudio {
        samples: &neighbor_a_pcm,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let nb_audio = CanonicalAudio {
        samples: &neighbor_b_pcm,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };

    let target_key = build_key(&model, &target_audio, 0, 32, &mask);
    let na_key = build_key(&model, &na_audio, 0, 32, &mask);
    let nb_key = build_key(&model, &nb_audio, 0, 32, &mask);

    let cfg = SpeechPoolConfig {
        physical_page_capacity_frames: 6, // 16 frames => 3 pages aligned, 4 pages straddled
        state_dim,
        max_live_bytes: 8 * 1024 * 1024,
    };

    // Run 1: isolated, page-aligned at offset 0 (3 pages: 6 + 6 + 4 frames), 1 worker.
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
        .expect("isolated encode");
    assert_eq!(iso.state().frame_count, 16);
    assert_eq!(iso.state().attention_pages().len(), 3);

    // Run 2: batched [neighbor_a, target, neighbor_b], target moved across a
    // physical page boundary (offset 4 => 4 pages: 2 + 6 + 6 + 2 frames), 2 workers.
    let pool_batch_a = SpeechEncoderStatePool::new(cfg).expect("pool_batch_a");
    let batch_a = pool_batch_a
        .get_or_encode_batch(
            &model,
            &[
                (
                    na_key.clone(),
                    CanonicalAudio {
                        samples: &neighbor_a_pcm,
                        sample_rate_hz: 16_000,
                        preprocessing_revision: "pcm16k-v1",
                    },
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
                    nb_key.clone(),
                    CanonicalAudio {
                        samples: &neighbor_b_pcm,
                        sample_rate_hz: 16_000,
                        preprocessing_revision: "pcm16k-v1",
                    },
                    SpeechPagePlacementHint {
                        logical_chunk_start_offset_frames: 2,
                    },
                ),
            ],
            2,
            &|| Ok(()),
        )
        .expect("batch A");
    let target_a = &batch_a[1];
    assert_eq!(target_a.state().attention_pages().len(), 4);
    assert_ne!(
        iso.state().physical_page_ids(),
        target_a.state().physical_page_ids()
    );

    // Run 3: batched with changed neighbor order [neighbor_b, neighbor_a, target]
    // and shifted physical page offset 5 (4 pages: 1 + 6 + 6 + 3 frames), 4 workers.
    let pool_batch_b = SpeechEncoderStatePool::new(cfg).expect("pool_batch_b");
    let batch_b = pool_batch_b
        .get_or_encode_batch(
            &model,
            &[
                (
                    nb_key,
                    CanonicalAudio {
                        samples: &neighbor_b_pcm,
                        sample_rate_hz: 16_000,
                        preprocessing_revision: "pcm16k-v1",
                    },
                    SpeechPagePlacementHint {
                        logical_chunk_start_offset_frames: 1,
                    },
                ),
                (
                    na_key,
                    CanonicalAudio {
                        samples: &neighbor_a_pcm,
                        sample_rate_hz: 16_000,
                        preprocessing_revision: "pcm16k-v1",
                    },
                    SpeechPagePlacementHint {
                        logical_chunk_start_offset_frames: 3,
                    },
                ),
                (
                    target_key,
                    CanonicalAudio {
                        samples: &target_pcm,
                        sample_rate_hz: 16_000,
                        preprocessing_revision: "pcm16k-v1",
                    },
                    SpeechPagePlacementHint {
                        logical_chunk_start_offset_frames: 5,
                    },
                ),
            ],
            4,
            &|| Ok(()),
        )
        .expect("batch B");
    let target_b = &batch_b[2];

    let parity_a = iso.state().bit_exact_parity(target_a.state());
    assert!(
        parity_a.bit_exact,
        "isolated vs batch A diverged: {parity_a:?}"
    );
    assert_eq!(parity_a.compared_elements, 16 * state_dim);
    assert_eq!(parity_a.compared_bytes, 16 * state_dim * 4);
    assert_eq!(
        iso.state().reconstruct_logical_bytes_le(),
        target_a.state().reconstruct_logical_bytes_le()
    );

    let parity_b = iso.state().bit_exact_parity(target_b.state());
    assert!(
        parity_b.bit_exact,
        "isolated vs batch B diverged: {parity_b:?}"
    );
    assert_eq!(
        iso.state().reconstruct_logical_bytes_le(),
        target_b.state().reconstruct_logical_bytes_le()
    );

    // Non-degeneracy: distinct audio neighbors must yield distinct encoder frames.
    assert_ne!(
        batch_a[0].state().encoder_bytes_sha256,
        target_a.state().encoder_bytes_sha256
    );
    assert_ne!(
        batch_a[2].state().encoder_bytes_sha256,
        target_a.state().encoder_bytes_sha256
    );

    // Private Whisper decoder continuation must match identically across isolated,
    // batch A, and batch B.
    let dec_cfg = PrivateSpeechContinuationConfig {
        session_id: "session-main".to_owned(),
        language: Some("en".to_owned()),
        translate: false,
        private_prompt_tokens: vec![5, 11],
        max_decode_tokens: 6,
        worker_grant: 1,
    };
    let cont_iso =
        decode_private_continuation(&model, iso.state(), &dec_cfg, &|| Ok(())).expect("iso dec");
    let cont_a = decode_private_continuation(&model, target_a.state(), &dec_cfg, &|| Ok(()))
        .expect("batch A dec");
    let cont_b = decode_private_continuation(&model, target_b.state(), &dec_cfg, &|| Ok(()))
        .expect("batch B dec");
    assert_eq!(cont_iso, cont_a);
    assert_eq!(cont_iso, cont_b);

    // Varying chunk boundaries (24 frames instead of 32, or offset 4 instead of 0)
    // produces a cache miss and distinct frame geometry/content.
    let shifted_mask = AudioFrameMask::unmasked(24);
    let shifted_key = build_key(
        &model,
        &CanonicalAudio {
            samples: &target_pcm,
            sample_rate_hz: 16_000,
            preprocessing_revision: "pcm16k-v1",
        },
        4,
        24,
        &shifted_mask,
    );
    let shifted = pool_iso
        .get_or_encode_isolated(
            &model,
            shifted_key,
            CanonicalAudio {
                samples: &target_pcm,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-v1",
            },
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("shifted chunk");
    assert!(!shifted.was_cache_hit());
    assert_eq!(shifted.state().frame_count, 12);
    assert_ne!(
        shifted.state().encoder_bytes_sha256,
        iso.state().encoder_bytes_sha256
    );
}

#[test]
fn changing_authority_generation_route_mask_sample_or_chunk_forces_miss() {
    let (_grant, model) = load_synthetic_admitted("pcm16k-v1", "auth-alpha", 1);
    let state_dim = model.hparams().n_audio_state as usize;
    let pool = SpeechEncoderStatePool::new(SpeechPoolConfig {
        physical_page_capacity_frames: 4,
        state_dim,
        max_live_bytes: 16 * 1024 * 1024,
    })
    .expect("pool");

    let pcm = synth_audio(4800, 440.0, 0.2);
    let audio = CanonicalAudio {
        samples: &pcm,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let mask = AudioFrameMask::unmasked(32);
    let base_key = build_key(&model, &audio, 0, 32, &mask);

    let base_lease = pool
        .get_or_encode_isolated(
            &model,
            base_key.clone(),
            audio,
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("base");
    assert!(!base_lease.was_cache_hit());
    let live_after_base = pool.accounting().live_allocated_bytes;

    // Exact same key -> HIT with zero extra allocation.
    let hit = pool
        .get_or_encode_isolated(
            &model,
            base_key.clone(),
            CanonicalAudio {
                samples: &pcm,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-v1",
            },
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("hit");
    assert!(hit.was_cache_hit());
    assert_eq!(pool.accounting().live_allocated_bytes, live_after_base);

    // 1. Change sharing authority -> MISS.
    let mut k_auth = base_key.clone();
    k_auth.authority.sharing_authority = "auth-beta".to_owned();
    let l_auth = pool
        .get_or_encode_isolated(
            &model,
            k_auth,
            CanonicalAudio {
                samples: &pcm,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-v1",
            },
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("auth miss");
    assert!(!l_auth.was_cache_hit());

    // 2. Change generation -> MISS.
    let mut k_gen = base_key.clone();
    k_gen.authority.generation = 2;
    let l_gen = pool
        .get_or_encode_isolated(
            &model,
            k_gen,
            CanonicalAudio {
                samples: &pcm,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-v1",
            },
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("gen miss");
    assert!(!l_gen.was_cache_hit());

    // 3. Change numeric route -> MISS.
    let mut k_route = base_key.clone();
    k_route.numeric_route = SpeechNumericRouteKey {
        route_id: "g4.whisper-encoder.cpu-f32.alt-route.v1".to_owned(),
        reduction_contract: SpeechReductionContract::BatchAndPageInvariantF32,
        precision_tag: "cpu-f32".to_owned(),
    };
    let l_route = pool
        .get_or_encode_isolated(
            &model,
            k_route,
            CanonicalAudio {
                samples: &pcm,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-v1",
            },
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("route miss");
    assert!(!l_route.was_cache_hit());

    // 4. Change 1 byte in mask -> MISS.
    let mut alt_mask = mask.clone();
    alt_mask.bytes[3] = 0;
    let mut k_mask = base_key.clone();
    k_mask.input.mask_digest_sha256 = alt_mask.digest_sha256();
    let l_mask = pool
        .get_or_encode_isolated(
            &model,
            k_mask,
            CanonicalAudio {
                samples: &pcm,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-v1",
            },
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("mask miss");
    assert!(!l_mask.was_cache_hit());

    // 5. Change ONE input PCM sample -> MISS AND genuinely different encoder frame bytes!
    let mut edited_pcm = pcm.clone();
    edited_pcm[1234] += 0.35;
    let edited_audio = CanonicalAudio {
        samples: &edited_pcm,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let k_sample = build_key(&model, &edited_audio, 0, 32, &mask);
    assert_ne!(
        k_sample.input.audio_samples_sha256,
        base_key.input.audio_samples_sha256
    );
    let l_sample = pool
        .get_or_encode_isolated(
            &model,
            k_sample,
            edited_audio,
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("sample miss");
    assert!(!l_sample.was_cache_hit());
    assert_ne!(
        l_sample.state().encoder_bytes_sha256,
        base_lease.state().encoder_bytes_sha256
    );

    // 6. Change preprocessing revision (with matching admitted model) -> MISS.
    let (_grant_v2, model_v2) = load_synthetic_admitted("pcm16k-v2", "auth-alpha", 1);
    let v2_audio = CanonicalAudio {
        samples: &pcm,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v2",
    };
    let k_pre = build_key(&model_v2, &v2_audio, 0, 32, &mask);
    let l_pre = pool
        .get_or_encode_isolated(
            &model_v2,
            k_pre,
            v2_audio,
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("pre miss");
    assert!(!l_pre.was_cache_hit());

    let acct = pool.accounting();
    assert_eq!(acct.cache_hits, 1);
    assert!(acct.authority_or_route_mismatches_isolated >= 5);
}

#[test]
fn private_decoder_continuation_isolation_across_shared_encoder_state() {
    let (_grant, model) = load_synthetic_admitted("pcm16k-v1", "shared-tenant", 1);
    let state_dim = model.hparams().n_audio_state as usize;
    let pool = SpeechEncoderStatePool::new(SpeechPoolConfig {
        physical_page_capacity_frames: 6,
        state_dim,
        max_live_bytes: 8 * 1024 * 1024,
    })
    .expect("pool");

    let pcm = synth_audio(4800, 500.0, 0.1);
    let audio = CanonicalAudio {
        samples: &pcm,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let mask = AudioFrameMask::unmasked(32);
    let key = build_key(&model, &audio, 0, 32, &mask);

    let lease_a = pool
        .get_or_encode_isolated(
            &model,
            key.clone(),
            audio,
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("encode A");
    let lease_b = pool
        .get_or_encode_isolated(
            &model,
            key,
            CanonicalAudio {
                samples: &pcm,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-v1",
            },
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("hit B");
    assert!(lease_b.was_cache_hit());
    assert_eq!(lease_a.state().slot_id, lease_b.state().slot_id);
    let before_bytes = lease_a.state().reconstruct_logical_bytes_le();

    let cfg_a = PrivateSpeechContinuationConfig {
        session_id: "caller-A-private".to_owned(),
        language: Some("en".to_owned()),
        translate: false,
        private_prompt_tokens: vec![2, 7, 13],
        max_decode_tokens: 6,
        worker_grant: 1,
    };
    let cfg_b = PrivateSpeechContinuationConfig {
        session_id: "caller-B-private".to_owned(),
        language: Some("en".to_owned()),
        translate: false,
        private_prompt_tokens: vec![21, 35, 48],
        max_decode_tokens: 6,
        worker_grant: 1,
    };

    let out_a1 = decode_private_continuation(&model, lease_a.state(), &cfg_a, &|| Ok(()))
        .expect("decode A1");
    let out_b =
        decode_private_continuation(&model, lease_b.state(), &cfg_b, &|| Ok(())).expect("decode B");
    let out_a2 = decode_private_continuation(&model, lease_a.state(), &cfg_a, &|| Ok(()))
        .expect("decode A2");

    assert_eq!(
        out_a1.source_encoder_bytes_sha256,
        out_b.source_encoder_bytes_sha256
    );
    assert_ne!(
        out_a1.private_continuation_sha256,
        out_b.private_continuation_sha256
    );
    assert_ne!(
        out_a1.first_step_logits_sha256,
        out_b.first_step_logits_sha256
    );
    assert_eq!(out_a1, out_a2);
    assert_eq!(before_bytes, lease_a.state().reconstruct_logical_bytes_le());
}

#[test]
fn completion_fence_retirement_allocation_accounting_and_cancellation_trace() {
    let (_grant, model) = load_synthetic_admitted("pcm16k-v1", "auth-life", 1);
    let state_dim = model.hparams().n_audio_state as usize;
    let mask = AudioFrameMask::unmasked(32);

    // 16 encoder frames / 8 frames per page = 2 physical pages per slot.
    // Max budget allows 4 live physical pages (2 full slots).
    let bytes_per_page = (8 * state_dim * 4) as u64;
    let pool = SpeechEncoderStatePool::new(SpeechPoolConfig {
        physical_page_capacity_frames: 8,
        state_dim,
        max_live_bytes: 4 * bytes_per_page,
    })
    .expect("pool");

    let pcm1 = synth_audio(4800, 300.0, 0.0);
    let pcm2 = synth_audio(4800, 500.0, 0.5);
    let pcm3 = synth_audio(4800, 700.0, 1.0);
    let a1 = CanonicalAudio {
        samples: &pcm1,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let a2 = CanonicalAudio {
        samples: &pcm2,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let a3 = CanonicalAudio {
        samples: &pcm3,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-v1",
    };
    let k1 = build_key(&model, &a1, 0, 32, &mask);
    let k2 = build_key(&model, &a2, 0, 32, &mask);
    let k3 = build_key(&model, &a3, 0, 32, &mask);

    // Slot 1 allocates physical pages [1, 2].
    let l1a = pool
        .get_or_encode_isolated(
            &model,
            k1.clone(),
            a1,
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("slot 1");
    let l1b = pool
        .get_or_encode_isolated(
            &model,
            k1.clone(),
            CanonicalAudio {
                samples: &pcm1,
                sample_rate_hz: 16_000,
                preprocessing_revision: "pcm16k-v1",
            },
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("slot 1 hit");
    assert!(l1b.was_cache_hit());
    let fence1 = l1a.completion_fence();
    assert_eq!(l1a.state().physical_page_ids(), vec![1, 2]);

    // Logically retire Slot 1 while readers are live + fence armed -> reclaim == 0.
    assert!(pool.retire_key(&k1));
    assert_eq!(pool.reclaim_retired_pages(), 0);
    assert_eq!(pool.accounting().retired_awaiting_fence_pages, 2);

    // Logical release of both leases -> readers == 0, STILL blocked on fence!
    drop(l1a);
    drop(l1b);
    assert_eq!(pool.reclaim_retired_pages(), 0);
    assert_eq!(pool.accounting().retired_awaiting_fence_pages, 2);

    // Slot 2 MUST allocate fresh pages [3, 4], never reusing [1, 2] before fence retires.
    let l2 = pool
        .get_or_encode_isolated(
            &model,
            k2,
            a2,
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("slot 2");
    assert_eq!(l2.state().physical_page_ids(), vec![3, 4]);
    assert_eq!(pool.accounting().physical_page_reuses, 0);

    // Slot 3 refused by budget before Slot 1 physical reclamation.
    let budget_err = pool.get_or_encode_isolated(
        &model,
        k3.clone(),
        CanonicalAudio {
            samples: &pcm3,
            sample_rate_hz: 16_000,
            preprocessing_revision: "pcm16k-v1",
        },
        SpeechPagePlacementHint::default(),
        1,
        &|| Ok(()),
    );
    assert!(matches!(budget_err, Err(FwError::InvalidRequest(_))));

    // Retire Slot 1 fence -> physical reclamation frees [1, 2].
    pool.retire_fence(fence1).expect("retire fence 1");
    assert_eq!(pool.reclaim_retired_pages(), 2);
    assert_eq!(pool.accounting().reclaimable_free_pages, 2);
    assert_eq!(pool.accounting().reclaimed_bytes, 2 * bytes_per_page);

    // Cooperative cancellation before publish leaves active index clean and
    // records CancelledBeforeFence without leaking pages.
    let cancel_flag = AtomicBool::new(true);
    let cancel_err = pool.get_or_encode_isolated(
        &model,
        k3.clone(),
        CanonicalAudio {
            samples: &pcm3,
            sample_rate_hz: 16_000,
            preprocessing_revision: "pcm16k-v1",
        },
        SpeechPagePlacementHint::default(),
        1,
        &|| {
            if cancel_flag.load(Ordering::Acquire) {
                Err(FwError::Cancelled("ucr38_cancel_before_publish".to_owned()))
            } else {
                Ok(())
            }
        },
    );
    assert!(matches!(cancel_err, Err(FwError::Cancelled(_))));
    assert!(pool.lookup(&k3).expect("lookup").is_none());
    assert_eq!(pool.accounting().cancelled_before_publish, 1);

    // Now Slot 3 succeeds and reuses reclaimed physical pages [1, 2]!
    let l3 = pool
        .get_or_encode_isolated(
            &model,
            k3,
            a3,
            SpeechPagePlacementHint::default(),
            1,
            &|| Ok(()),
        )
        .expect("slot 3 reuse");
    assert_eq!(l3.state().physical_page_ids(), vec![1, 2]);
    assert!(pool.accounting().physical_page_reuses >= 2);

    // Assert strict causal trace ordering:
    // LogicalReleased(slot 1, remaining=0) < FenceRetired(slot 1) <
    // PhysicallyReclaimed(slot 1) < CancelledBeforeFence < PhysicallyReused([1, 2]).
    let trace = pool.trace();
    let p_rel = trace
        .iter()
        .position(|e| {
            matches!(
                e,
                SpeechPoolTraceEvent::LogicalReleased {
                    slot_id: 1,
                    remaining_readers: 0,
                    fence_retired: false,
                }
            )
        })
        .expect("LogicalReleased");
    let p_fence = trace
        .iter()
        .position(|e| matches!(e, SpeechPoolTraceEvent::FenceRetired { slot_id: 1, .. }))
        .expect("FenceRetired");
    let p_reclaim = trace
        .iter()
        .position(|e| {
            matches!(
                e,
                SpeechPoolTraceEvent::PhysicallyReclaimed { slot_id: 1, .. }
            )
        })
        .expect("PhysicallyReclaimed");
    let p_cancel = trace
        .iter()
        .position(|e| matches!(e, SpeechPoolTraceEvent::CancelledBeforeFence { .. }))
        .expect("CancelledBeforeFence");
    let p_reuse = trace
        .iter()
        .position(|e| {
            matches!(
                e,
                SpeechPoolTraceEvent::PhysicallyReused {
                    reused_physical_page_ids,
                    ..
                } if reused_physical_page_ids == &vec![1, 2]
            )
        })
        .expect("PhysicallyReused");
    assert!(p_rel < p_fence);
    assert!(p_fence < p_reclaim);
    assert!(p_reclaim < p_cancel);
    assert!(p_cancel < p_reuse);

    // Reset logical index and verify full physical reclamation once fences retire.
    assert_eq!(pool.reset_logical_index(), 2);
    assert_eq!(pool.reclaim_retired_pages(), 0);
    let f2 = l2.completion_fence();
    let f3 = l3.completion_fence();
    drop(l2);
    drop(l3);
    assert_eq!(pool.reclaim_retired_pages(), 0);
    pool.retire_fence(f2).expect("f2");
    pool.retire_fence(f3).expect("f3");
    assert_eq!(pool.reclaim_retired_pages(), 4);
    assert_eq!(pool.accounting().live_allocated_bytes, 0);
}

#[test]
#[ignore = "requires pinned ggml-tiny.en.bin in FW_MODEL_STORE_TINY_EN"]
fn real_tiny_en_jfk_isolated_vs_batched_page_boundary_and_private_decoder_parity() {
    let path = std::path::PathBuf::from(
        std::env::var_os("FW_MODEL_STORE_TINY_EN")
            .expect("set FW_MODEL_STORE_TINY_EN to pinned ggml-tiny.en.bin"),
    );
    let source: Arc<[u8]> = std::fs::read(&path).expect("read tiny.en").into();
    let digest: [u8; 32] = Sha256::digest(&source).into();
    let digest_hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        digest_hex,
        "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f"
    );

    let grant = ModelAdmission::new(
        ModelStoreIdentity {
            store_id: "ucr38-real-store".to_owned(),
            model_id: "ggml-tiny.en".to_owned(),
            sharing_authority: "ucr38-jfk-tenant".to_owned(),
            generation: 1,
            sha256: digest,
            preprocessing_revision: "pcm16k-wav-v1".to_owned(),
        },
        ModelAdmissionLimits {
            max_source_bytes: source.len(),
            max_resident_bytes: 512 * 1024 * 1024,
            max_workers: 4,
            max_read_bytes: 64 * 1024,
            source_charge_policy: SourceChargePolicy::SharedAllocation,
        },
    )
    .expect("grant");
    let model = AdmittedModel::load(source, Arc::clone(&grant), || Ok(())).expect("load tiny.en");

    let mut wav =
        hound::WavReader::open("tests/fixtures/native/jfk_cut8.bin").expect("open jfk_cut8.bin");
    let jfk: Vec<f32> = wav
        .samples::<i16>()
        .map(|s| f32::from(s.expect("sample")) / 32768.0)
        .collect();
    let neighbor_pcm = synth_audio(jfk.len(), 261.63, 0.3);
    let mask = AudioFrameMask::unmasked(3000);

    let jfk_audio = CanonicalAudio {
        samples: &jfk,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-wav-v1",
    };
    let neighbor_audio = CanonicalAudio {
        samples: &neighbor_pcm,
        sample_rate_hz: 16_000,
        preprocessing_revision: "pcm16k-wav-v1",
    };
    let jfk_key = build_key(&model, &jfk_audio, 0, 3000, &mask);
    let neighbor_key = build_key(&model, &neighbor_audio, 0, 3000, &mask);

    let cfg = SpeechPoolConfig {
        physical_page_capacity_frames: 256, // 1500 frames => 6 pages aligned, 7 pages straddled
        state_dim: model.hparams().n_audio_state as usize, // 384
        max_live_bytes: 64 * 1024 * 1024,
    };

    let pool_iso = SpeechEncoderStatePool::new(cfg).expect("pool_iso");
    let iso = pool_iso
        .get_or_encode_isolated(
            &model,
            jfk_key.clone(),
            jfk_audio,
            SpeechPagePlacementHint {
                logical_chunk_start_offset_frames: 0,
            },
            1,
            &|| Ok(()),
        )
        .expect("iso jfk encode");

    let pool_batch = SpeechEncoderStatePool::new(cfg).expect("pool_batch");
    let batched = pool_batch
        .get_or_encode_batch(
            &model,
            &[
                (
                    neighbor_key,
                    neighbor_audio,
                    SpeechPagePlacementHint {
                        logical_chunk_start_offset_frames: 0,
                    },
                ),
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
        .expect("batched jfk encode");
    let batched_jfk = &batched[1];

    let parity = iso.state().bit_exact_parity(batched_jfk.state());
    assert!(
        parity.bit_exact,
        "real tiny.en JFK encoder parity failed: {parity:?}"
    );
    assert_eq!(parity.compared_bytes, 1500 * 384 * 4);
    assert_ne!(
        iso.state().physical_page_ids(),
        batched_jfk.state().physical_page_ids()
    );

    let dec_cfg = PrivateSpeechContinuationConfig {
        session_id: "jfk-caller-a".to_owned(),
        language: Some("en".to_owned()),
        translate: false,
        private_prompt_tokens: Vec::new(),
        max_decode_tokens: 24,
        worker_grant: 2,
    };
    let out_iso = decode_private_continuation(&model, iso.state(), &dec_cfg, &|| Ok(()))
        .expect("iso jfk decode");
    let out_batch = decode_private_continuation(&model, batched_jfk.state(), &dec_cfg, &|| Ok(()))
        .expect("batch jfk decode");
    assert_eq!(out_iso, out_batch);
    assert!(
        out_iso
            .decoded_text
            .to_ascii_lowercase()
            .contains("fellow americans"),
        "expected real JFK transcript, got {:?}",
        out_iso.decoded_text
    );
}
