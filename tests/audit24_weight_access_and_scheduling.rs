#![forbid(unsafe_code)]
//! FrankenOS audit #24 acceptance suite: caller-owned weight access, real I/O
//! vs memory route selection, deterministic CPU scheduling across 1..=8 worker
//! grants, short reads, mapping page boundaries, scratch & pending-read drain
//! on cancellation, competing streams, and separate default vs int8 paths.

use std::io::Cursor;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

use franken_whisper::error::FwError;
use franken_whisper::native_engine::decode::{DecodeOutput, DecodeParams};
use franken_whisper::native_engine::encoder::GemmPrecision;
use franken_whisper::native_engine::encoder_state::{
    AudioFrameMask, ExactAudioInputKey, SPEECH_ENCODER_CONTRACT_VERSION, SpeechEncoderPrefixKey,
    SpeechEncoderStatePool, SpeechModelKey, SpeechNumericRouteKey, SpeechPagePlacementHint,
    SpeechPoolConfig, SpeechSharingAuthorityKey,
};
use franken_whisper::native_engine::ggml::{GgmlModel, HostReader};
use franken_whisper::native_engine::model_store::{
    AdmittedModel, AdmittedReadOnlyMapping, CallerWeightSource, CanonicalAudio,
    ComputeArithmeticPath, ModelAdmission, ModelAdmissionLimits, ModelStoreIdentity,
    SourceChargePolicy, WeightAccessRoute, WeightAccessSelectionPolicy,
    synthetic_qualification_ggml_bytes,
};
use franken_whisper::native_engine::weights::SafetensorsFile;
use sha2::{Digest, Sha256};

const PINNED_TINY_EN_SHA256: &str =
    "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f";
const PREP_REV: &str = "audit24-prep-v1";

fn make_identity(bytes: &[u8], authority: &str, generation: u64) -> ModelStoreIdentity {
    ModelStoreIdentity {
        store_id: "audit24-store".to_owned(),
        model_id: "audit24-whisper".to_owned(),
        sharing_authority: authority.to_owned(),
        generation,
        sha256: Sha256::digest(bytes).into(),
        preprocessing_revision: PREP_REV.to_owned(),
    }
}

fn make_limits(
    max_source_bytes: usize,
    max_resident_bytes: usize,
    max_workers: usize,
    max_read_bytes: usize,
) -> ModelAdmissionLimits {
    ModelAdmissionLimits {
        max_source_bytes,
        max_resident_bytes,
        max_workers,
        max_read_bytes,
        source_charge_policy: SourceChargePolicy::SharedAllocation,
    }
}

fn deterministic_pcm(samples: usize, phase_shift: f32) -> Vec<f32> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let env = 0.5 + 0.5 * (t * 6.0 + phase_shift).sin();
            env * (0.28 * (t * 2.0 * std::f32::consts::PI * 240.0).sin()
                + 0.16 * (t * 2.0 * std::f32::consts::PI * 660.0 + 0.4).cos())
        })
        .collect()
}

fn canonical_decode_signature(
    output: &DecodeOutput,
) -> (Option<String>, String, Vec<(u64, u64, String)>) {
    let segments = serde_json::to_string(&output.segments).expect("serialize segments");
    let omissions = output
        .dropped_windows
        .iter()
        .map(|w| {
            (
                w.start_sec.to_bits(),
                w.end_sec.to_bits(),
                w.reason.to_owned(),
            )
        })
        .collect();
    (output.language.clone(), segments, omissions)
}

fn read_wav_16k_mono_pcm(bytes: &[u8]) -> Vec<f32> {
    let mut wav = hound::WavReader::new(Cursor::new(bytes)).expect("wav header");
    wav.samples::<i16>()
        .map(|s| f32::from(s.expect("sample")) / 32768.0)
        .collect()
}

fn encode_sha256(model: &AdmittedModel, samples: &[f32], workers: usize) -> String {
    let audio = CanonicalAudio {
        samples,
        sample_rate_hz: 16_000,
        preprocessing_revision: PREP_REV,
    };
    let mask = AudioFrameMask::unmasked(32);
    let prefix = SpeechEncoderPrefixKey {
        contract_version: SPEECH_ENCODER_CONTRACT_VERSION,
        input: ExactAudioInputKey::from_canonical_audio(&audio, 0, 32, &mask)
            .expect("exact audio key"),
        model: SpeechModelKey::from_admitted_model(model),
        authority: SpeechSharingAuthorityKey::from_admitted_model(model),
        numeric_route: SpeechNumericRouteKey::g4_whisper_cpu_f32(),
    };
    let state_dim = model.hparams().n_audio_state as usize;
    let pool = SpeechEncoderStatePool::new(SpeechPoolConfig {
        physical_page_capacity_frames: 6,
        state_dim,
        max_live_bytes: 16 * 1024 * 1024,
    })
    .expect("pool");
    let lease = pool
        .get_or_encode_isolated(
            model,
            prefix,
            audio,
            SpeechPagePlacementHint {
                logical_chunk_start_offset_frames: 0,
            },
            workers,
            &|| Ok(()),
        )
        .expect("isolated encoder frames");
    lease.state().encoder_bytes_sha256.clone()
}

fn make_short_read_source(
    bytes: Arc<[u8]>,
    short_cap: usize,
    extra_delay: Duration,
) -> CallerWeightSource {
    let total_len = bytes.len() as u64;
    CallerWeightSource::positioned(total_len, move |offset, out| {
        if !extra_delay.is_zero() {
            thread::sleep(extra_delay);
        }
        let start = usize::try_from(offset).expect("offset");
        let take = out.len().min(short_cap).min(bytes.len() - start);
        out[..take].copy_from_slice(&bytes[start..start + take]);
        Ok(take)
    })
    .expect("positioned source")
}

#[test]
fn worker_grants_1_to_8_short_reads_and_mapping_boundaries_match_exact() {
    let model_bytes: Arc<[u8]> = Arc::from(synthetic_qualification_ggml_bytes());
    let samples = deterministic_pcm(4_800, 0.25);
    let audio = || CanonicalAudio {
        samples: &samples,
        sample_rate_hz: 16_000,
        preprocessing_revision: PREP_REV,
    };
    let base_params = DecodeParams {
        n_threads: 1,
        timestamps: true,
        no_gpu: true,
        bypass_transcript_cache: true,
        suppress_global_segment_hook: true,
        ..DecodeParams::default()
    };

    // 1. AutoLowestCost selects PositionedReadWindows when source budget forbids
    //    retaining the full mapping slab (0 retained source bytes).
    let tight_source_limits = make_limits(model_bytes.len() / 2, 128 * 1024 * 1024, 8, 4096);
    let tight_grant = ModelAdmission::new(
        make_identity(&model_bytes, "tenant-positioned", 1),
        tight_source_limits,
    )
    .expect("tight grant");
    let hybrid_bytes = Arc::clone(&model_bytes);
    let mapping = AdmittedReadOnlyMapping::new(Arc::clone(&model_bytes), 4096).expect("mapping");
    let hybrid_source = CallerWeightSource::hybrid(mapping, move |offset, out| {
        let start = usize::try_from(offset).expect("offset");
        let take = out.len().min(257).min(hybrid_bytes.len() - start);
        out[..take].copy_from_slice(&hybrid_bytes[start..start + take]);
        Ok(take)
    })
    .expect("hybrid source");

    let positioned_model = AdmittedModel::load_from_weight_source(
        hybrid_source,
        Arc::clone(&tight_grant),
        WeightAccessSelectionPolicy::AutoLowestCost,
        ComputeArithmeticPath::Default,
        64 * 1024,
        || Ok(()),
    )
    .expect("auto route selects positioned windows under tight source cap");

    let pos_receipt = positioned_model.weight_access_receipt();
    assert_eq!(pos_receipt.route, WeightAccessRoute::PositionedReadWindows);
    assert!(!pos_receipt.cost_comparison.mapping_within_budget);
    assert!(pos_receipt.cost_comparison.positioned_within_budget);
    assert_eq!(tight_grant.snapshot().source_bytes, 0);
    assert!(pos_receipt.short_reads > 0, "short reads must be observed");
    assert!(pos_receipt.max_window_seen <= 4096);
    assert_eq!(pos_receipt.pending_reads_at_finish, 0);
    assert!(tight_grant.scratch_snapshot().is_quiescent());
    assert_eq!(pos_receipt.arithmetic_path, ComputeArithmeticPath::Default);
    assert_eq!(pos_receipt.encoder_precision.attn_qkv, GemmPrecision::F32);
    assert_eq!(pos_receipt.encoder_precision.attn_out, GemmPrecision::F32);
    assert_eq!(pos_receipt.encoder_precision_source, "admitted_default_f32");

    let ref_transcript = positioned_model
        .transcribe_with_scratch_budget(
            audio(),
            &base_params,
            positioned_model.estimated_inference_scratch_bytes() + 4096,
            &|| Ok(()),
        )
        .expect("reference 1-worker default transcript");
    let ref_sig = canonical_decode_signature(&ref_transcript.output);
    let ref_enc_sha = encode_sha256(&positioned_model, &samples, 1);

    for workers in 1..=8 {
        let params = DecodeParams {
            n_threads: workers,
            ..base_params.clone()
        };
        let actual = positioned_model
            .transcribe_with_scratch_budget(
                audio(),
                &params,
                positioned_model.estimated_inference_scratch_bytes() + 4096,
                &|| Ok(()),
            )
            .expect("worker grant decode");
        assert_eq!(
            canonical_decode_signature(&actual.output),
            ref_sig,
            "worker grant {workers} diverged from 1-worker reference on Default path"
        );
        assert_eq!(
            encode_sha256(&positioned_model, &samples, workers),
            ref_enc_sha,
            "encoder frames diverged at worker grant {workers}"
        );
        assert_eq!(tight_grant.snapshot().active_workers, 0);
        assert!(tight_grant.scratch_snapshot().is_quiescent());
    }

    // 2. AutoLowestCost selects AdmittedReadOnlyMapping when source budget fits
    //    and positioned reads have higher real I/O latency, across varied page sizes.
    for page_size in [512usize, 4096, 16384] {
        let map_limits = make_limits(model_bytes.len(), 128 * 1024 * 1024, 8, 8192);
        let map_grant = ModelAdmission::new(
            make_identity(&model_bytes, "tenant-mapped", page_size as u64),
            map_limits,
        )
        .expect("mapping grant");
        let slow_bytes = Arc::clone(&model_bytes);
        let mapping =
            AdmittedReadOnlyMapping::new(Arc::clone(&model_bytes), page_size).expect("mapping");
        let slow_hybrid = CallerWeightSource::hybrid(mapping, move |offset, out| {
            thread::sleep(Duration::from_micros(250));
            let start = usize::try_from(offset).expect("offset");
            let take = out.len().min(slow_bytes.len() - start);
            out[..take].copy_from_slice(&slow_bytes[start..start + take]);
            Ok(take)
        })
        .expect("hybrid slow source");

        let mapped_model = AdmittedModel::load_from_weight_source(
            slow_hybrid,
            Arc::clone(&map_grant),
            WeightAccessSelectionPolicy::AutoLowestCost,
            ComputeArithmeticPath::Default,
            64 * 1024,
            || Ok(()),
        )
        .expect("auto route selects admitted mapping");
        let map_receipt = mapped_model.weight_access_receipt();
        assert_eq!(
            map_receipt.route,
            WeightAccessRoute::AdmittedReadOnlyMapping
        );
        assert!(map_receipt.cost_comparison.mapping_within_budget);
        assert!(
            map_receipt.cost_comparison.mapping_estimated_total_io_ns
                <= map_receipt.cost_comparison.positioned_estimated_total_io_ns
        );
        assert!(
            map_receipt.page_boundary_crossings > 0,
            "mapping load must cross page boundaries for page_size={page_size}"
        );
        assert_eq!(map_grant.snapshot().source_bytes, model_bytes.len());

        for workers in [1usize, 3, 5, 8] {
            let params = DecodeParams {
                n_threads: workers,
                ..base_params.clone()
            };
            let actual = mapped_model
                .transcribe(audio(), &params, &|| Ok(()))
                .expect("mapped decode");
            assert_eq!(
                canonical_decode_signature(&actual.output),
                ref_sig,
                "mapping page_size={page_size} workers={workers} diverged from positioned reference"
            );
            assert_eq!(
                encode_sha256(&mapped_model, &samples, workers),
                ref_enc_sha,
                "mapping page_size={page_size} workers={workers} encoder frames diverged"
            );
        }
        drop(mapped_model);
        assert!(map_grant.wait_for_quiescence(Duration::from_secs(1)));
    }

    // 3. Separate Int8Encoder path: deterministic across 1..=8 workers & distinct
    //    short-read window (19 bytes), with explicit precision provenance.
    let int8_grant = ModelAdmission::new(
        make_identity(&model_bytes, "tenant-int8", 9),
        make_limits(model_bytes.len(), 128 * 1024 * 1024, 8, 2048),
    )
    .expect("int8 grant");
    let int8_source = make_short_read_source(Arc::clone(&model_bytes), 19, Duration::ZERO);
    let int8_model = AdmittedModel::load_from_weight_source(
        int8_source,
        Arc::clone(&int8_grant),
        WeightAccessSelectionPolicy::RequirePositionedReadWindows,
        ComputeArithmeticPath::Int8Encoder,
        64 * 1024,
        || Ok(()),
    )
    .expect("load explicit int8 model");
    let int8_receipt = int8_model.weight_access_receipt();
    assert_eq!(
        int8_receipt.arithmetic_path,
        ComputeArithmeticPath::Int8Encoder
    );
    assert_eq!(
        int8_receipt.encoder_precision_source,
        "admitted_opt_in_int8"
    );
    assert_eq!(int8_receipt.encoder_precision.attn_qkv, GemmPrecision::I7);
    assert_eq!(int8_receipt.encoder_precision.attn_out, GemmPrecision::I8);
    assert!(int8_receipt.short_reads > 100);

    let int8_ref = int8_model
        .transcribe(audio(), &base_params, &|| Ok(()))
        .expect("int8 1-worker ref");
    let int8_ref_sig = canonical_decode_signature(&int8_ref.output);
    let int8_ref_enc = encode_sha256(&int8_model, &samples, 1);
    for workers in 1..=8 {
        let params = DecodeParams {
            n_threads: workers,
            ..base_params.clone()
        };
        let actual = int8_model
            .transcribe(audio(), &params, &|| Ok(()))
            .expect("int8 worker decode");
        assert_eq!(
            canonical_decode_signature(&actual.output),
            int8_ref_sig,
            "int8 path diverged at worker grant {workers}"
        );
        assert_eq!(
            encode_sha256(&int8_model, &samples, workers),
            int8_ref_enc,
            "int8 encoder frames diverged at worker grant {workers}"
        );
    }

    drop(positioned_model);
    drop(int8_model);
    assert!(tight_grant.wait_for_quiescence(Duration::from_secs(1)));
    assert!(int8_grant.wait_for_quiescence(Duration::from_secs(1)));
}

#[test]
fn truncated_weights_mid_inference_withdrawal_competing_streams_and_scratch_drain() {
    let model_bytes: Arc<[u8]> = Arc::from(synthetic_qualification_ggml_bytes());
    let samples = deterministic_pcm(4_800, 0.5);
    let audio = || CanonicalAudio {
        samples: &samples,
        sample_rate_hz: 16_000,
        preprocessing_revision: PREP_REV,
    };

    // 1. Truncated weights (even with matching digest) + premature positioned EOF
    //    fail closed with 0 pending reads, 0 scratch, and full quiescence.
    let truncated: Arc<[u8]> = Arc::from(&model_bytes[..model_bytes.len() / 2]);
    let trunc_grant = ModelAdmission::new(
        make_identity(&truncated, "tenant-trunc", 1),
        make_limits(truncated.len(), 128 * 1024 * 1024, 2, 4096),
    )
    .expect("trunc grant");
    let trunc_src = make_short_read_source(Arc::clone(&truncated), 1024, Duration::ZERO);
    let trunc_err = AdmittedModel::load_from_weight_source(
        trunc_src.clone(),
        Arc::clone(&trunc_grant),
        WeightAccessSelectionPolicy::RequirePositionedReadWindows,
        ComputeArithmeticPath::Default,
        64 * 1024,
        || Ok(()),
    )
    .err()
    .expect("truncated GGML must fail closed");
    assert!(!trunc_err.to_string().is_empty());
    assert_eq!(trunc_src.pending_reads(), 0);
    assert!(trunc_grant.wait_for_quiescence(Duration::from_secs(1)));

    let eof_bytes = Arc::clone(&model_bytes);
    let eof_grant = ModelAdmission::new(
        make_identity(&model_bytes, "tenant-eof", 2),
        make_limits(model_bytes.len(), 128 * 1024 * 1024, 2, 4096),
    )
    .expect("eof grant");
    let eof_src = CallerWeightSource::positioned(model_bytes.len() as u64, move |offset, out| {
        if offset > 8192 {
            return Ok(0);
        }
        let start = usize::try_from(offset).expect("offset");
        let take = out.len().min(eof_bytes.len() - start);
        out[..take].copy_from_slice(&eof_bytes[start..start + take]);
        Ok(take)
    })
    .expect("eof source");
    let eof_err = AdmittedModel::load_from_weight_source(
        eof_src.clone(),
        Arc::clone(&eof_grant),
        WeightAccessSelectionPolicy::RequirePositionedReadWindows,
        ComputeArithmeticPath::Default,
        64 * 1024,
        || Ok(()),
    )
    .err()
    .expect("premature positioned EOF must fail");
    assert!(
        eof_err.to_string().contains("truncated_source"),
        "{eof_err}"
    );
    assert_eq!(eof_src.pending_reads(), 0);
    assert!(eof_grant.wait_for_quiescence(Duration::from_secs(1)));

    // 2. Revocation mid-mapping-load blocks stale page access and drains all charges.
    let stale_grant = ModelAdmission::new(
        make_identity(&model_bytes, "tenant-stale-page", 3),
        make_limits(model_bytes.len(), 128 * 1024 * 1024, 2, 16_384),
    )
    .expect("stale grant");
    let stale_mapping =
        AdmittedReadOnlyMapping::new(Arc::clone(&model_bytes), 512).expect("512B pages");
    let stale_source = CallerWeightSource::admitted_mapping(stale_mapping).expect("source");
    let revoke_handle = Arc::clone(&stale_grant);
    let cb_count = Arc::new(AtomicUsize::new(0));
    let cb_count_clone = Arc::clone(&cb_count);
    let stale_err = AdmittedModel::load_from_weight_source(
        stale_source.clone(),
        Arc::clone(&stale_grant),
        WeightAccessSelectionPolicy::RequireAdmittedMapping,
        ComputeArithmeticPath::Default,
        64 * 1024,
        move || {
            if cb_count_clone.fetch_add(1, Ordering::SeqCst) == 4 {
                revoke_handle.revoke();
            }
            Ok(())
        },
    )
    .err()
    .expect("revocation mid-load must cancel");
    assert!(matches!(stale_err, FwError::Cancelled(_)), "{stale_err}");
    assert_eq!(stale_source.pending_reads(), 0);
    assert!(stale_source.wait_for_pending_reads_drained(Duration::from_secs(1)));
    assert!(stale_grant.wait_for_quiescence(Duration::from_secs(1)));

    // 3. In-flight positioned read drains cleanly to 0 pending reads upon cancellation.
    let drain_grant = ModelAdmission::new(
        make_identity(&model_bytes, "tenant-drain", 4),
        make_limits(model_bytes.len(), 128 * 1024 * 1024, 2, 4096),
    )
    .expect("drain grant");
    let drain_bytes = Arc::clone(&model_bytes);
    let drain_revoke = Arc::clone(&drain_grant);
    let read_seq = Arc::new(AtomicUsize::new(0));
    let read_seq_clone = Arc::clone(&read_seq);
    let drain_source =
        CallerWeightSource::positioned(model_bytes.len() as u64, move |offset, out| {
            let n = read_seq_clone.fetch_add(1, Ordering::SeqCst);
            if n == 5 {
                drain_revoke.revoke();
                thread::sleep(Duration::from_millis(2));
            }
            let start = usize::try_from(offset).expect("offset");
            let take = out.len().min(drain_bytes.len() - start);
            out[..take].copy_from_slice(&drain_bytes[start..start + take]);
            Ok(take)
        })
        .expect("drain source");
    let drain_err = AdmittedModel::load_from_weight_source(
        drain_source.clone(),
        Arc::clone(&drain_grant),
        WeightAccessSelectionPolicy::RequirePositionedReadWindows,
        ComputeArithmeticPath::Default,
        64 * 1024,
        || Ok(()),
    )
    .err()
    .expect("in-flight revocation must cancel");
    assert!(matches!(drain_err, FwError::Cancelled(_)), "{drain_err}");
    assert_eq!(drain_source.pending_reads(), 0);
    assert!(drain_source.metrics().drained_reads >= 6);
    assert!(drain_grant.wait_for_quiescence(Duration::from_secs(1)));

    // 4. Scratch budget refusal at load leaves 0 live scratch/workers.
    let scratch_grant = ModelAdmission::new(
        make_identity(&model_bytes, "tenant-scratch", 5),
        make_limits(model_bytes.len(), 128 * 1024 * 1024, 2, 4096),
    )
    .expect("scratch grant");
    let scratch_err = AdmittedModel::load_from_weight_source(
        make_short_read_source(Arc::clone(&model_bytes), 4096, Duration::ZERO),
        Arc::clone(&scratch_grant),
        WeightAccessSelectionPolicy::RequirePositionedReadWindows,
        ComputeArithmeticPath::Default,
        1024,
        || Ok(()),
    )
    .err()
    .expect("tiny load scratch cap must fail");
    assert!(
        scratch_err.to_string().contains("scratch_budget"),
        "{scratch_err}"
    );
    assert!(scratch_grant.wait_for_quiescence(Duration::from_secs(1)));

    // 5. Competing streams under fixed worker grants + mid-inference withdrawal.
    let grant_a = ModelAdmission::new(
        make_identity(&model_bytes, "stream-a", 10),
        make_limits(model_bytes.len(), 128 * 1024 * 1024, 2, 4096),
    )
    .expect("grant_a");
    let grant_b = ModelAdmission::new(
        make_identity(&model_bytes, "stream-b", 11),
        make_limits(model_bytes.len(), 128 * 1024 * 1024, 2, 4096),
    )
    .expect("grant_b");
    let model_a = AdmittedModel::load_from_weight_source(
        make_short_read_source(Arc::clone(&model_bytes), 1024, Duration::ZERO),
        Arc::clone(&grant_a),
        WeightAccessSelectionPolicy::RequirePositionedReadWindows,
        ComputeArithmeticPath::Default,
        64 * 1024,
        || Ok(()),
    )
    .expect("model_a");
    let model_b = AdmittedModel::load_from_weight_source(
        CallerWeightSource::admitted_mapping(
            AdmittedReadOnlyMapping::new(Arc::clone(&model_bytes), 4096).expect("map b"),
        )
        .expect("src b"),
        Arc::clone(&grant_b),
        WeightAccessSelectionPolicy::RequireAdmittedMapping,
        ComputeArithmeticPath::Default,
        64 * 1024,
        || Ok(()),
    )
    .expect("model_b");

    let infer_scratch_err = model_a
        .transcribe_with_scratch_budget(audio(), &DecodeParams::default(), 64, &|| Ok(()))
        .err()
        .expect("insufficient inference scratch budget must fail");
    assert!(
        infer_scratch_err.to_string().contains("scratch_budget"),
        "{infer_scratch_err}"
    );
    assert!(grant_a.scratch_snapshot().is_quiescent());

    let competing_params = DecodeParams {
        n_threads: 2,
        timestamps: true,
        no_gpu: true,
        bypass_transcript_cache: true,
        suppress_global_segment_hook: true,
        ..DecodeParams::default()
    };
    let expected_b = canonical_decode_signature(
        &model_b
            .transcribe(audio(), &competing_params, &|| Ok(()))
            .expect("isolated b")
            .output,
    );

    let start_barrier = Arc::new(Barrier::new(2));
    let b_a = Arc::clone(&start_barrier);
    let b_b = Arc::clone(&start_barrier);
    let samples_a = samples.clone();
    let samples_b = samples;
    let grant_a_thread = Arc::clone(&grant_a);
    let scratch_ok = model_a.estimated_inference_scratch_bytes() + 4096;

    let handle_a = thread::spawn(move || {
        b_a.wait();
        let ticks = AtomicUsize::new(0);
        let saw_cpu = AtomicBool::new(false);
        let res = model_a.transcribe_with_scratch_budget(
            CanonicalAudio {
                samples: &samples_a,
                sample_rate_hz: 16_000,
                preprocessing_revision: PREP_REV,
            },
            &DecodeParams {
                n_threads: 2,
                timestamps: true,
                no_gpu: true,
                bypass_transcript_cache: true,
                suppress_global_segment_hook: true,
                ..DecodeParams::default()
            },
            scratch_ok,
            &|| {
                let n = ticks.fetch_add(1, Ordering::SeqCst);
                if n >= 2 && !saw_cpu.swap(true, Ordering::SeqCst) {
                    grant_a_thread.revoke();
                }
                Ok(())
            },
        );
        drop(model_a);
        res
    });

    let handle_b = thread::spawn(move || {
        b_b.wait();
        let res = model_b.transcribe_with_scratch_budget(
            CanonicalAudio {
                samples: &samples_b,
                sample_rate_hz: 16_000,
                preprocessing_revision: PREP_REV,
            },
            &DecodeParams {
                n_threads: 2,
                timestamps: true,
                no_gpu: true,
                bypass_transcript_cache: true,
                suppress_global_segment_hook: true,
                ..DecodeParams::default()
            },
            scratch_ok,
            &|| Ok(()),
        );
        drop(model_b);
        res
    });

    let res_a = handle_a.join().expect("thread a");
    let res_b = handle_b.join().expect("thread b");
    assert!(
        matches!(res_a, Err(FwError::Cancelled(_))),
        "revoked stream A must fail cancelled, never incomplete Ok"
    );
    let out_b = res_b.expect("competing stream B must succeed cleanly");
    assert_eq!(canonical_decode_signature(&out_b.output), expected_b);
    assert!(grant_a.wait_for_quiescence(Duration::from_secs(1)));
    assert!(grant_b.wait_for_quiescence(Duration::from_secs(1)));
    assert!(grant_a.scratch_snapshot().is_quiescent());
    assert!(grant_b.scratch_snapshot().is_quiescent());
}

#[test]
fn unsupported_inputs_fail_closed_with_typed_errors() {
    let mut bad_ftype = synthetic_qualification_ggml_bytes();
    bad_ftype[44..48].copy_from_slice(&(-1i32).to_le_bytes());
    let reader = HostReader::new_bounded(
        bad_ftype.len() as u64,
        4096,
        move |off, buf| {
            let s = off as usize;
            buf.copy_from_slice(&bad_ftype[s..s + buf.len()]);
            Ok(buf.len())
        },
        || Ok(()),
    )
    .expect("reader");
    assert!(
        matches!(
            GgmlModel::load_from_host_reader(reader),
            Err(FwError::Unsupported(_))
        ),
        "negative GGML ftype must return FwError::Unsupported"
    );

    let header = br#"{"bad":{"dtype":"BOOL","shape":[2],"data_offsets":[0,2]}}"#;
    let mut st = Vec::new();
    st.extend_from_slice(&(header.len() as u64).to_le_bytes());
    st.extend_from_slice(header);
    st.extend_from_slice(&[0u8, 1u8]);
    let st_err =
        SafetensorsFile::from_bytes(&st).expect_err("BOOL safetensors dtype must be rejected");
    assert!(st_err.to_string().contains("unsupported dtype"), "{st_err}");

    assert!(CallerWeightSource::positioned(0, |_, _| Ok(0)).is_err());
    assert!(AdmittedReadOnlyMapping::new(Arc::from([1u8, 2]), 0).is_err());
}

#[test]
#[ignore = "requires pinned ggml-tiny.en.bin in FW_MODEL_STORE_TINY_EN"]
fn real_tiny_en_jfk_workers_1_to_8_short_reads_mapping_default_and_int8() {
    let path = std::path::PathBuf::from(
        std::env::var_os("FW_MODEL_STORE_TINY_EN")
            .expect("set FW_MODEL_STORE_TINY_EN to pinned ggml-tiny.en.bin"),
    );
    let source_bytes: Arc<[u8]> = std::fs::read(&path).expect("read tiny.en").into();
    let digest = Sha256::digest(&source_bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    assert_eq!(
        digest, PINNED_TINY_EN_SHA256,
        "pinned tiny.en sha256 mismatch"
    );

    let samples = read_wav_16k_mono_pcm(include_bytes!("../tests/fixtures/native/jfk_cut8.bin"));
    assert_eq!(samples.len(), 128_000);
    let audio = || CanonicalAudio {
        samples: &samples,
        sample_rate_hz: 16_000,
        preprocessing_revision: PREP_REV,
    };
    let base_params = DecodeParams {
        n_threads: 1,
        timestamps: true,
        no_gpu: true,
        bypass_transcript_cache: true,
        suppress_global_segment_hook: true,
        ..DecodeParams::default()
    };

    // 1. Default path: positioned short reads across ALL 8 worker grants (1..=8).
    let pos_grant = ModelAdmission::new(
        make_identity(&source_bytes, "tiny-en-default-pos", 1),
        make_limits(source_bytes.len() / 2, 512 * 1024 * 1024, 8, 64 * 1024),
    )
    .expect("pos grant");
    let pos_model = AdmittedModel::load_from_weight_source(
        make_short_read_source(Arc::clone(&source_bytes), 31_337, Duration::ZERO),
        Arc::clone(&pos_grant),
        WeightAccessSelectionPolicy::RequirePositionedReadWindows,
        ComputeArithmeticPath::Default,
        512 * 1024,
        || Ok(()),
    )
    .expect("load tiny.en default via positioned short reads");
    assert_eq!(pos_grant.snapshot().source_bytes, 0);
    assert!(pos_model.weight_access_receipt().short_reads > 0);
    assert_eq!(pos_model.arithmetic_path(), ComputeArithmeticPath::Default);

    let default_ref = pos_model
        .transcribe(audio(), &base_params, &|| Ok(()))
        .expect("tiny.en default 1-worker");
    let default_ref_sig = canonical_decode_signature(&default_ref.output);
    let default_text: String = default_ref
        .output
        .segments
        .iter()
        .map(|s| s.text.trim())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        default_text.contains("fellow Americans"),
        "unexpected JFK transcript: {default_text}"
    );
    for workers in 1..=8 {
        let params = DecodeParams {
            n_threads: workers,
            ..base_params.clone()
        };
        let actual = pos_model
            .transcribe(audio(), &params, &|| Ok(()))
            .expect("tiny.en default workers decode");
        assert_eq!(
            canonical_decode_signature(&actual.output),
            default_ref_sig,
            "tiny.en Default diverged at workers={workers}"
        );
    }
    drop(pos_model);
    assert!(pos_grant.wait_for_quiescence(Duration::from_secs(2)));

    // 2. Default path via page-bounded AdmittedReadOnlyMapping (4096-byte pages).
    let map_grant = ModelAdmission::new(
        make_identity(&source_bytes, "tiny-en-default-map", 2),
        make_limits(source_bytes.len(), 512 * 1024 * 1024, 8, 64 * 1024),
    )
    .expect("map grant");
    let map_model = AdmittedModel::load_from_weight_source(
        CallerWeightSource::admitted_mapping(
            AdmittedReadOnlyMapping::new(Arc::clone(&source_bytes), 4096).expect("mapping"),
        )
        .expect("src"),
        Arc::clone(&map_grant),
        WeightAccessSelectionPolicy::RequireAdmittedMapping,
        ComputeArithmeticPath::Default,
        512 * 1024,
        || Ok(()),
    )
    .expect("load tiny.en default via admitted mapping");
    assert_eq!(map_grant.snapshot().source_bytes, source_bytes.len());
    assert!(map_model.weight_access_receipt().page_boundary_crossings > 0);
    let mapped_out = map_model
        .transcribe(
            audio(),
            &DecodeParams {
                n_threads: 4,
                ..base_params.clone()
            },
            &|| Ok(()),
        )
        .expect("mapped 4-worker");
    assert_eq!(
        canonical_decode_signature(&mapped_out.output),
        default_ref_sig
    );
    drop(map_model);
    assert!(map_grant.wait_for_quiescence(Duration::from_secs(2)));

    // 3. Separate Int8Encoder path: verified independently across [1, 4, 8] workers.
    let int8_grant = ModelAdmission::new(
        make_identity(&source_bytes, "tiny-en-int8", 3),
        make_limits(source_bytes.len(), 512 * 1024 * 1024, 8, 64 * 1024),
    )
    .expect("int8 grant");
    let int8_model = AdmittedModel::load_from_weight_source(
        make_short_read_source(Arc::clone(&source_bytes), 64 * 1024, Duration::ZERO),
        Arc::clone(&int8_grant),
        WeightAccessSelectionPolicy::RequirePositionedReadWindows,
        ComputeArithmeticPath::Int8Encoder,
        512 * 1024,
        || Ok(()),
    )
    .expect("load tiny.en explicit int8");
    assert_eq!(
        int8_model.arithmetic_path(),
        ComputeArithmeticPath::Int8Encoder
    );
    assert_eq!(
        int8_model.weight_access_receipt().encoder_precision_source,
        "admitted_opt_in_int8"
    );
    let int8_ref = int8_model
        .transcribe(audio(), &base_params, &|| Ok(()))
        .expect("tiny.en int8 1-worker");
    let int8_ref_sig = canonical_decode_signature(&int8_ref.output);
    for workers in [1usize, 4, 8] {
        let actual = int8_model
            .transcribe(
                audio(),
                &DecodeParams {
                    n_threads: workers,
                    ..base_params.clone()
                },
                &|| Ok(()),
            )
            .expect("tiny.en int8 workers");
        assert_eq!(
            canonical_decode_signature(&actual.output),
            int8_ref_sig,
            "tiny.en Int8Encoder diverged at workers={workers}"
        );
    }
    drop(int8_model);
    assert!(int8_grant.wait_for_quiescence(Duration::from_secs(2)));
}
