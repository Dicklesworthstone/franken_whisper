//! Real native whisper-diarization engine (bd-cidv).
//!
//! This module is the in-process, pure-Rust whisper-diarization engine. Like its
//! siblings [`whisper_cpp_native`](super::whisper_cpp_native) and
//! [`insanely_fast_native`](super::insanely_fast_native) it runs **genuine** ASR
//! inference through [`crate::native_engine`] (real ggml weights, real log-mel
//! frontend, real encoder/decoder forward passes) — there are **no canned
//! phrases, no mock segmentation, and no subprocess execution**. The former
//! `DiarizationPilot` that fabricated a fixed rotation of canned meeting phrases
//! from audio-energy regions is gone — it was the last canned-phrase mock left
//! in production.
//!
//! ## Pipeline
//!
//! 1. **Transcribe**: resolve the diarization request's Whisper checkpoint,
//!    load it, read the normalized WAV, and decode through the native engine.
//! 2. **Diarize**: assign a speaker to every real segment via the orchestrator's
//!    heuristic diarizer ([`crate::orchestrator::diarize_segments`]). These are
//!    provisional labels, so explicit count inputs are reserved for the later
//!    selected diarization stage and never applied to the heuristic. Segments
//!    are labeled `SPEAKER_NN` (DISC-002: cross-engine labels need not match
//!    exactly).
//!
//! ## Diarizer honesty — NOT a neural speaker encoder
//!
//! The diarization stage is a legacy **text/temporal heuristic**: it clusters
//! segments on temporal position, pacing, turn-taking gaps, and lexical
//! features. It does **not** extract acoustic speaker evidence from the waveform
//! and does not run a neural speaker encoder (ECAPA/TitaNet). Its labels are
//! explicitly rejected by the orchestrator's external-evidence gate, so they
//! cannot be promoted as acoustic or externally verified diarization. New code
//! uses [`crate::diarization`] for Rust-native waveform analysis; the neural
//! ECAPA upgrade remains tracked in bd-ohex.
//!
//! ## Model resolution, silence pre-gate, availability
//!
//! A diarization-specific ASR checkpoint takes precedence over the general
//! model. Speculative decoding selects each lane's own checkpoint. With no
//! explicit checkpoint, the adapter uses the configured or release default.
//! The silence pre-gate and default availability probe are shared with
//! [`whisper_cpp_native`](super::whisper_cpp_native).

use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use serde_json::{Value, json};

use crate::error::{FwError, FwResult};
use crate::model::{
    BackendKind, SpeakerCountRequest, TranscribeRequest, TranscriptionResult, TranscriptionSegment,
};
use crate::native_engine::dtw::WordTiming;
use crate::native_engine::{self, decode};
use crate::orchestrator::{self, DiarizeReport};

use super::native_audio::analyze_wav_with_token;
use super::whisper_cpp_native::{
    NativeStreamProjector, project_native_segments, request_needs_dtw,
};

/// Stable schema tag for the honest native raw-output metadata (shared with the
/// other native engines so the evidence ledger has one schema).
const SCHEMA_VERSION: &str = "native-v2";

/// Diarizer identity tag for `raw_output`. This is a text/temporal heuristic, not
/// a neural speaker encoder — see the module docs and [`DIARIZER_NOTE`].
const DIARIZER_TAG: &str = "text-temporal-heuristic";

/// Honest one-line statement of the diarizer's quality limitation, surfaced in
/// `raw_output` so no consumer mistakes it for neural diarization.
const DIARIZER_NOTE: &str = "legacy text/temporal heuristic without waveform speaker evidence; \
     excluded from acoustic and external evidence gates";

/// Honestly report whether the native whisper-diarization engine can run.
///
/// Delegates to
/// [`whisper_cpp_native::is_available`](super::whisper_cpp_native::is_available):
/// this engine runs the **same** [`crate::native_engine`] over the **same** ggml
/// model files, so the two must agree on availability. Reports `true` only when a
/// usable model header exists for the configured override or the pinned
/// release-package path. Never panics or performs network access.
#[must_use]
pub fn is_available() -> bool {
    super::whisper_cpp_native::is_available()
}

fn effective_model_spec(request: &TranscribeRequest) -> String {
    super::NativeAsrModel::for_request(BackendKind::WhisperDiarization, request)
        .spec()
        .to_owned()
}

/// Build the [`decode::DecodeParams`] for a request. Native speaker projection
/// and explicit word output both use the decoder's real attention-DTW times.
fn decode_params(request: &TranscribeRequest) -> decode::DecodeParams {
    let n_threads = super::request_compute_threads(request);
    let want_dtw = request_needs_dtw(request);
    let mut params = decode::DecodeParams {
        language: request.language.clone(),
        translate: request.translate,
        // Same quality knobs as the sequential native backend: a request prompt
        // (`--prompt`) and beam width (`--beam-size`) reach the engine. Diarization
        // runs one sequential `transcribe_samples`, so both apply cleanly.
        initial_prompt: request
            .backend_params
            .prompt
            .clone()
            .filter(|p| !p.is_empty()),
        carry_initial_prompt: request.backend_params.carry_initial_prompt,
        beam_size: request
            .backend_params
            .decoding
            .as_ref()
            .and_then(|d| d.beam_size)
            .map(|n| n as usize),
        // Suppress non-speech tokens (whisper `--suppress-nst`) for cleaner text.
        suppress_nst: request.backend_params.suppress_nst,
        // Max carried context (whisper `--max-context`); 0 disables prompt carry.
        max_context: request
            .backend_params
            .decoding
            .as_ref()
            .and_then(|d| d.max_context),
        // `--no-timestamps` hides the times afterwards (bd-ez5c).
        timestamps: true,
        n_threads,
        max_text_ctx: None,
        word_timestamps: want_dtw,
        model_hint: want_dtw.then(|| effective_model_spec(request)),
        ..decode::DecodeParams::default()
    };
    super::apply_native_decode_controls(&mut params, request);
    params
}

/// Bridge an optional orchestrator [`CancellationToken`] into the engine's
/// `checkpoint` closure shape (`Fn() -> FwResult<()>`).
fn checkpoint_for(
    token: Option<&crate::orchestrator::CancellationToken>,
) -> impl Fn() -> FwResult<()> + '_ {
    move || token.map_or(Ok(()), crate::orchestrator::CancellationToken::checkpoint)
}

fn speaker_count_for(request: &TranscribeRequest) -> SpeakerCountRequest {
    request
        .backend_params
        .acoustic_diarization
        .as_ref()
        .map_or(SpeakerCountRequest::Infer, |request| {
            request.speaker_count.clone()
        })
}

fn validate_speaker_count_capability(request: &TranscribeRequest) -> FwResult<SpeakerCountRequest> {
    let speaker_count = speaker_count_for(request);
    let selected_engine = request
        .backend_params
        .acoustic_diarization
        .as_ref()
        .map_or(crate::model::DiarizationEngine::Auto, |request| {
            request.engine
        });
    if matches!(
        speaker_count,
        SpeakerCountRequest::Prior { .. } | SpeakerCountRequest::Range { .. }
    ) && matches!(selected_engine, crate::model::DiarizationEngine::External)
    {
        return Err(FwError::InvalidRequest(
            "soft speaker-count priors and ranges require a native in-process diarization engine"
                .to_owned(),
        ));
    }
    // These labels are provisional backend output. The later selected
    // diarization stage owns every explicit count request.
    Ok(SpeakerCountRequest::Infer)
}

/// Compute the whole-clip audio duration in seconds for the diarizer, preferring
/// the request's duration hint, then the engine's window stats, then the segment
/// timestamps.
fn audio_duration_sec(request: &TranscribeRequest, output: &decode::DecodeOutput) -> Option<f64> {
    if let Some(ms) = request.backend_params.duration_ms {
        return Some(ms as f64 / 1_000.0);
    }
    output
        .segments
        .iter()
        .filter_map(|s| s.end_sec)
        .fold(None, |acc: Option<f64>, end| {
            Some(acc.map_or(end, |m| m.max(end)))
        })
}

/// Run real native whisper-diarization inference over `normalized_wav`
/// (guaranteed 16 kHz mono PCM16 by the pipeline): transcribe through the native
/// engine, then assign a speaker to every real segment with the heuristic
/// diarizer.
///
/// See the module docs for the diarizer-honesty, model-resolution, and
/// silence-pre-gate policies.
///
/// # Errors
///
/// - [`FwError::BackendUnavailable`] when no model can be resolved.
/// - [`FwError::Io`] / [`FwError::InvalidRequest`] when the WAV cannot be read.
/// - [`FwError::Cancelled`] when the cancellation token's deadline expires.
/// - Whatever model-load or decode errors the native engine surfaces.
pub fn run(
    request: &TranscribeRequest,
    normalized_wav: &Path,
    work_dir: &Path,
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<TranscriptionResult> {
    // `--threads` bounds the model load, the decode and the diarizer alike
    // (bd-threads-flag-unbounded-f4pq).
    super::with_native_timeout(timeout, token, |token| {
        super::with_native_compute(request, super::request_compute_threads(request), || {
            run_in_compute_pool(
                request,
                normalized_wav,
                work_dir,
                timeout,
                Some(token),
                None,
            )
        })
    })
}

/// Deliver provisional, unlabeled ASR segments to the pipeline while native
/// decoding is still running. The shared projector preserves source timestamps
/// and word/subtitle shaping, then flushes its final tail before the whole-clip
/// heuristic assigns speakers. Speaker boundaries can change subtitle groups,
/// so these previews need not match the final segment count or speaker labels.
///
/// This pipeline-only contract is distinct from [`run_streaming`], whose
/// callbacks replay the exact finalized, speaker-labeled segments.
pub(crate) fn run_with_progress(
    request: &TranscribeRequest,
    normalized_wav: &Path,
    work_dir: &Path,
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
    on_segment: &(dyn Fn(TranscriptionSegment) + Sync),
) -> FwResult<TranscriptionResult> {
    super::with_native_timeout(timeout, token, |token| {
        let mut result =
            super::with_native_compute(request, super::request_compute_threads(request), || {
                run_in_compute_pool(
                    request,
                    normalized_wav,
                    work_dir,
                    timeout,
                    Some(token),
                    Some(on_segment),
                )
            })?;
        // Silence, empty slices, and language-only detection return before the ASR
        // projector is constructed, but still identify their zero-preview path.
        if result
            .raw_output
            .get("streaming_preview_segments")
            .is_none()
        {
            result.raw_output["streaming_preview_segments"] = json!(0);
        }
        result.raw_output["streaming_preview_kind"] = json!("asr_before_diarization");
        Ok(result)
    })
}

fn run_in_compute_pool(
    request: &TranscribeRequest,
    normalized_wav: &Path,
    _work_dir: &Path,
    _timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
    on_segment: Option<&(dyn Fn(TranscriptionSegment) + Sync)>,
) -> FwResult<TranscriptionResult> {
    if let Some(tok) = token {
        tok.checkpoint()?;
    }

    // Reject unsupported count semantics before model resolution, audio reads,
    // or inference. Invalid soft evidence must not become an expensive late
    // failure or disappear behind the silence fast path.
    let speaker_count = validate_speaker_count_capability(request)?;

    // Select the model spec up front. Package authentication stays below the
    // silence pre-gate so silent clips avoid hashing multi-GB weights.
    let selection = super::NativeAsrModel::for_request(BackendKind::WhisperDiarization, request);
    selection.validate_task(request)?;
    let spec = selection.spec().to_owned();

    // Requested audio window (`--offset-ms` / `--duration-ms`): the normalized
    // PCM is sliced before decode and timestamps are shifted back into the
    // source timebase, exactly as on whisper.cpp native.
    let audio_window = super::requested_audio_window(request);

    // Silence pre-gate: cheap energy analysis avoids a multi-GB model load on a
    // digital-silence clip (shared policy with the sibling native engines).
    // Quiet or brief nonzero audio still reaches ASR. The analyzer scans the
    // whole clip, so a windowed request skips it.
    let analysis = if audio_window.is_none() {
        analyze_wav_with_token(normalized_wav, None, token)?
    } else {
        None
    };
    if let Some(analysis) = analysis.as_ref()
        && analysis.is_digital_silence()
    {
        return Ok(silence_result(request, &spec, analysis.duration_ms));
    }

    if let Some(tok) = token {
        tok.checkpoint()?;
    }

    // Resolve + load the model (cached). A resolution miss here is unavailable.
    let is_cancelled = || token.is_some_and(|token| token.checkpoint().is_err());
    let model_source = selection.resolve(&is_cancelled)
        .map_err(|error| match error {
            error @ FwError::Cancelled(_) => token
                .and_then(|token| token.checkpoint().err())
                .unwrap_or(error),
            error @ FwError::StageTimeout { .. } => error,
            other => FwError::BackendUnavailable(format!(
                "{other}; select a model with --model or FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL, or provision the default with `{}`", selection.install_hint()
            )),
        })?;
    let model_path = model_source.path().to_path_buf();
    let checkpoint = checkpoint_for(token);
    let model = model_source.load_with_checkpoint(&checkpoint)?;

    let Some((mut input, window_offset_ms)) =
        crate::audio::read_native_transcription_input_with_checkpoint(
            normalized_wav,
            audio_window,
            &checkpoint,
        )?
    else {
        let mut result = silence_result(request, &spec, 0);
        super::tag_audio_window(&mut result.raw_output, audio_window, true);
        return Ok(result);
    };

    if let Some(tok) = token {
        tok.checkpoint()?;
    }

    // `--detect-language-only`: report the language without decoding text.
    if request.backend_params.detect_language_only {
        let detection = match &mut input {
            crate::audio::NativeTranscriptionInput::Samples(samples) => {
                model.detect_language(samples, &checkpoint)?
            }
            #[cfg(not(target_arch = "wasm32"))]
            crate::audio::NativeTranscriptionInput::Source(source) => {
                decode::detect_language_source(model.loaded(), source, &checkpoint)?
            }
        };
        return Ok(super::native_language_detection_result(
            BackendKind::WhisperDiarization,
            "whisper-diarization-native",
            &spec,
            &detection,
        ));
    }

    // Real ASR: the engine decides what (and when) words were spoken.
    let params = decode_params(request);
    let stream = on_segment.map(|callback| {
        Mutex::new(NativeStreamProjector::new(
            request,
            token,
            callback,
            window_offset_ms as f64 / 1000.0,
        ))
    });
    let window_hook = |segments: &[TranscriptionSegment], timings: Option<&[Vec<WordTiming>]>| {
        stream
            .as_ref()
            .expect("window hook requires a stream")
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_window(segments, timings)
    };
    let on_window = stream
        .as_ref()
        .map(|_| &window_hook as decode::WindowHook<'_>);
    let mut output = match &mut input {
        crate::audio::NativeTranscriptionInput::Samples(samples) => {
            decode::transcribe_samples_with_window_hook(
                model.loaded(),
                samples,
                &params,
                &checkpoint,
                on_window,
            )?
        }
        #[cfg(not(target_arch = "wasm32"))]
        crate::audio::NativeTranscriptionInput::Source(source) => {
            decode::transcribe_source_with_window_hook(
                model.loaded(),
                source,
                &params,
                &checkpoint,
                on_window,
            )?
        }
    };
    // Even a retained subtitle tail must arrive before speaker clustering.
    // This count describes ASR previews, not the later speaker-shaped result.
    let preview_segments = stream
        .map(|stream| {
            stream
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .finish()
        })
        .transpose()?;

    if let Some(tok) = token {
        tok.checkpoint()?;
    }

    // Legacy diarization: assign provisional speaker labels from transcript
    // timing/text features. This path cannot fuse soft acoustic count evidence
    // and never forces cluster collapse from count cardinality alone. It runs
    // in the decoded audio's own timebase; a windowed run is shifted after.
    let duration_sec = audio_duration_sec(request, &output);
    let diarize_token = token
        .copied()
        .unwrap_or_else(crate::orchestrator::CancellationToken::unbounded);
    let report = orchestrator::diarize_segments(
        &mut output.segments,
        duration_sec,
        &speaker_count,
        &diarize_token,
    )?;
    if window_offset_ms > 0 {
        super::shift_decode_output(&mut output, window_offset_ms as f64 / 1000.0);
    }
    // Provisional labels remain associated with their source segment during
    // word shaping. The selected pipeline diarizer subsequently replaces them
    // using waveform evidence at these word boundaries.
    let projected = project_native_segments(
        request,
        &output.segments,
        output.word_timings.as_deref(),
        token,
    )?;

    // Honest audio provenance from the energy pre-gate (frame RMS, active
    // regions): this is the cheap waveform analysis, NOT the diarizer's clusters.
    let audio_provenance = analysis
        .as_ref()
        .map(super::native_audio::NativeAudioAnalysis::as_json);
    let version_tag = model.version_tag_with_checkpoint(&checkpoint)?;
    let mut raw_output = raw_output_json(
        &spec,
        &model_path,
        version_tag,
        &output.windows,
        &report,
        audio_provenance,
        false,
    );
    if let Value::Object(map) = &mut raw_output {
        map.extend(super::native_decode_recovery_fields(
            &output.dropped_windows,
            output.work.prompt_reset_retries,
            output.work.temperature_fallback_retries,
        ));
        map.extend(super::whisper_cpp_native::encoder_provenance_fields(
            native_engine::encoder_int8_effective_policy_decision(&model.loaded().hparams),
            &output.work.encoder_executions,
        ));
    }
    projected.annotate_raw_output(&mut raw_output);
    let language = super::native_transcript_language(
        model.loaded().tokenizer.is_multilingual(),
        output.language.as_deref(),
        !output.windows.is_empty(),
        &projected.transcript,
        request.language.as_deref(),
        &mut raw_output,
    );
    super::annotate_native_tiny_diarize(request, &mut raw_output, &output.speaker_turns_ms);
    super::tag_audio_window(&mut raw_output, audio_window, false);
    if let Some(emitted) = preview_segments {
        raw_output["streaming_preview_segments"] = json!(emitted);
    }

    Ok(TranscriptionResult {
        backend: BackendKind::WhisperDiarization,
        transcript: projected.transcript,
        language,
        segments: projected.segments,
        acceleration: None,
        diarization: None,
        raw_output,
        artifact_paths: Vec::new(),
    })
}

/// Streaming entry point.
///
/// Diarization needs the whole-clip segment set to cluster speakers, so this
/// runs the full [`run`] pathway and then replays the finalized diarized
/// segments through `on_segment` in order. The cancellation token is honored
/// between emitted segments. The pipeline uses [`run_with_progress`] for early
/// unlabeled ASR previews while decoding.
///
/// # Errors
///
/// Same as [`run`]; additionally aborts (before emitting all segments) if the
/// cancellation token expires mid-replay.
pub fn run_streaming(
    request: &TranscribeRequest,
    normalized_wav: &Path,
    work_dir: &Path,
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
    on_segment: &dyn Fn(TranscriptionSegment),
) -> FwResult<TranscriptionResult> {
    super::with_native_timeout(timeout, token, |token| {
        let mut result = run(request, normalized_wav, work_dir, timeout, Some(token))?;

        for segment in &result.segments {
            token.checkpoint()?;
            on_segment(segment.clone());
        }

        if let Value::Object(map) = &mut result.raw_output {
            map.insert(
                "streaming_emitted_segments".to_owned(),
                json!(result.segments.len()),
            );
        }

        Ok(result)
    })
}

/// The honest raw-output metadata JSON for a real-inference diarization run.
///
/// The diarizer fields are deliberately explicit about the heuristic's limits:
/// `"diarizer": "text-temporal-heuristic"` + a `"diarizer_note"` spelling out
/// that there is no neural speaker encoder. Never implies neural diarization.
fn raw_output_json(
    spec: &str,
    model_path: &Path,
    version_tag: String,
    windows: &[decode::WindowStats],
    report: &DiarizeReport,
    audio_provenance: Option<Value>,
    silence: bool,
) -> Value {
    let windows_json: Vec<Value> = windows
        .iter()
        .map(|w| {
            json!({
                "window_offset_sec": w.window_offset_sec,
                "tokens": w.tokens,
                "avg_logprob": w.avg_logprob,
                "no_speech_prob": w.no_speech_prob,
            })
        })
        .collect();
    json!({
        "engine": "whisper-diarization-native",
        "schema_version": SCHEMA_VERSION,
        "in_process": true,
        "implementation": "real-inference",
        "silence": silence,
        "model": spec,
        "model_path": model_path.display().to_string(),
        "model_version_tag": version_tag,
        "windows": windows_json,
        "diarizer": DIARIZER_TAG,
        "diarizer_note": DIARIZER_NOTE,
        "silhouette": report.silhouette_score,
        "speakers_detected": report.speakers_detected,
        "segments_labeled": report.segments_labeled,
        "diarizer_notes": report.notes,
        "audio_analysis": audio_provenance,
    })
}

/// Build the empty-but-valid result for a pure-silence clip, taken **without
/// loading the model** (the energy pre-gate already proved there is nothing to
/// transcribe — and nothing to diarize).
fn silence_result(
    request: &TranscribeRequest,
    spec: &str,
    duration_ms: u64,
) -> TranscriptionResult {
    let mut result = TranscriptionResult {
        backend: BackendKind::WhisperDiarization,
        transcript: String::new(),
        language: request
            .language
            .clone()
            .filter(|language| language != "auto"),
        segments: Vec::new(),
        acceleration: None,
        diarization: None,
        raw_output: json!({
            "engine": "whisper-diarization-native",
            "schema_version": SCHEMA_VERSION,
            "in_process": true,
            "implementation": "real-inference",
            "silence": true,
            "model": spec,
            "model_loaded": false,
            "duration_ms": duration_ms,
            "windows": [],
            "word_timestamps": "none",
            "diarizer": DIARIZER_TAG,
            "diarizer_note": DIARIZER_NOTE,
            "silhouette": Value::Null,
            "speakers_detected": 0,
            "segments_labeled": 0,
        }),
        artifact_paths: Vec::new(),
    };
    super::annotate_native_tiny_diarize(request, &mut result.raw_output, &[]);
    result
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::time::Duration;

    use crate::backend::Engine;
    use crate::model::{
        BackendKind, BackendParams, DiarizationRequest, InputSource, SpeakerCountRequest,
        TranscribeRequest,
    };
    use crate::native_engine::{self, decode};
    use crate::orchestrator::CancellationToken;

    use super::*;

    fn request() -> TranscribeRequest {
        TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("input.wav"),
            },
            backend: BackendKind::WhisperDiarization,
            model: Some("tiny.en".to_owned()),
            language: Some("en".to_owned()),
            translate: false,
            diarize: true,
            persist: false,
            db_path: PathBuf::from("state.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        }
    }

    #[test]
    fn diarization_model_controls_readiness_inference_and_word_alignment() {
        let mut req = request();
        req.backend_params.diarization_config = Some(crate::model::DiarizationConfig {
            whisper_model: Some("override.ggml".into()),
            suppress_numerals: true,
            ..Default::default()
        });
        assert!(decode_params(&req).suppress_numerals);
        assert_eq!(effective_model_spec(&req), "override.ggml");
        assert_eq!(
            decode_params(&req).model_hint.as_deref(),
            Some("override.ggml")
        );
        let reason = super::super::unavailable_reason(
            BackendKind::WhisperDiarization,
            super::super::NativeExecutionMode::NativeOnly,
            &req,
        );
        assert!(reason.contains("override.ggml"), "{reason}");
        for other in [BackendKind::WhisperCpp, BackendKind::InsanelyFast] {
            assert_eq!(
                super::super::requested_native_model(other, &req),
                Some("tiny.en")
            );
        }
        req.backend_params.speculative = Some(crate::model::SpeculativeRequest::default());
        req.model = Some("quality-lane.ggml".into());
        assert_eq!(effective_model_spec(&req), "quality-lane.ggml");
        req.backend_params.speculative = None;
        req.backend_params
            .diarization_config
            .as_mut()
            .unwrap()
            .whisper_model = Some(String::new());
        assert_eq!(effective_model_spec(&req), "quality-lane.ggml");
    }

    #[test]
    fn decode_params_maps_prompt_and_beam_size() {
        use crate::model::DecodingParams;
        let mut req = request();
        // Defaults: no prompt, greedy.
        let dp = decode_params(&req);
        assert_eq!(dp.initial_prompt, None);
        assert_eq!(dp.beam_size, None);
        // Request quality knobs (--prompt, --beam-size) reach the engine — the
        // diarize backend now honors them like the sequential backend.
        req.backend_params.prompt = Some("clinical notes".to_owned());
        req.backend_params.decoding = Some(DecodingParams {
            beam_size: Some(4),
            ..DecodingParams::default()
        });
        let dp = decode_params(&req);
        assert_eq!(dp.initial_prompt.as_deref(), Some("clinical notes"));
        assert_eq!(dp.beam_size, Some(4));
    }

    #[test]
    fn decode_params_enable_real_words_for_native_diarization_and_explicit_output() {
        let mut req = request();
        assert!(
            decode_params(&req).word_timestamps,
            "native diarization needs legal word boundaries"
        );
        assert_eq!(decode_params(&req).model_hint.as_deref(), Some("tiny.en"));

        req.backend_params.acoustic_diarization = Some(DiarizationRequest {
            engine: crate::model::DiarizationEngine::External,
            ..DiarizationRequest::default()
        });
        assert!(!decode_params(&req).word_timestamps);
        req.backend_params.timestamp_level = Some(crate::model::TimestampLevel::Word);
        assert!(decode_params(&req).word_timestamps);
        req.backend_params.no_timestamps = true;
        assert!(
            decode_params(&req).timestamps,
            "hidden times still steer the decoder"
        );
        assert!(!decode_params(&req).word_timestamps);
        assert!(decode_params(&req).model_hint.is_none());
    }

    #[test]
    fn tiny_diarize_is_explicit_for_native_diarization() {
        let mut req = request();
        assert!(!decode_params(&req).tiny_diarize);
        assert!(
            silence_result(&req, "small.en-tdrz", 5_000)
                .raw_output
                .get("tiny_diarize")
                .is_none()
        );
        req.backend_params.tiny_diarize = true;
        assert!(decode_params(&req).tiny_diarize);
        assert_eq!(
            silence_result(&req, "small.en-tdrz", 5_000).raw_output["tiny_diarize"]["boundaries_ms"],
            json!([])
        );
    }

    #[test]
    fn decode_params_maps_cpu_only_request() {
        let mut req = request();
        assert!(!decode_params(&req).no_gpu);
        req.backend_params.no_gpu = true;
        assert!(decode_params(&req).no_gpu);
    }

    #[test]
    fn decode_params_map_fallback_thresholds_and_audio_ctx_only_when_passed() {
        use crate::model::DecodingParams;
        use crate::native_engine::decode::AudioCtxPolicy;

        // No decoding flags: none of the bd-6goy controls are set, so the
        // engine decodes byte-identically to before (greedy, no ladder).
        let dp = decode_params(&request());
        assert_eq!(dp.temperature_fallback, None);
        assert_eq!(dp.best_of, None);
        assert_eq!(dp.temperature_increment_milli, None);
        assert_eq!(dp.logprob_threshold_milli, None);
        assert_eq!(dp.no_speech_threshold_milli, None);
        assert_eq!(dp.entropy_threshold_milli, None);
        assert_eq!(dp.audio_ctx, AudioCtxPolicy::Full);

        let mut req = request();
        req.backend_params.decoding = Some(DecodingParams {
            best_of: Some(3),
            temperature: Some(0.375),
            temperature_increment: Some(0.25),
            entropy_threshold: Some(2.2),
            logprob_threshold: Some(-0.75),
            no_speech_threshold: Some(0.65),
            ..DecodingParams::default()
        });
        req.backend_params.audio_ctx = Some(768);
        let dp = decode_params(&req);
        assert_eq!(dp.temperature_fallback, Some(true));
        assert_eq!(dp.best_of, Some(3));
        assert_eq!(dp.initial_temperature, 0.375_f32.into());
        assert_eq!(dp.temperature_increment_milli, Some(250));
        assert_eq!(dp.entropy_threshold_milli, Some(2200));
        assert_eq!(dp.logprob_threshold_milli, Some(-750));
        assert_eq!(dp.no_speech_threshold_milli, Some(650));
        assert_eq!(dp.audio_ctx, AudioCtxPolicy::fixed(768));

        // --no-fallback wins over every flag that would enable the ladder.
        req.backend_params.no_fallback = true;
        let dp = decode_params(&req);
        assert_eq!(dp.temperature_fallback, Some(false));
        assert_eq!(dp.initial_temperature, 0.375_f32.into());

        // --no-speech-threshold alone only moves the silence gate.
        let mut req = request();
        req.backend_params.decoding = Some(DecodingParams {
            no_speech_threshold: Some(0.8),
            ..DecodingParams::default()
        });
        req.backend_params.audio_ctx = Some(0);
        let dp = decode_params(&req);
        assert_eq!(dp.temperature_fallback, None);
        assert_eq!(dp.no_speech_threshold_milli, Some(800));
        assert_eq!(dp.audio_ctx, AudioCtxPolicy::Full, "0 = full context");
    }

    #[test]
    fn native_reports_whisper_cpp_options_it_cannot_honor() {
        use crate::model::DecodingParams;

        let warnings_for = |req: &TranscribeRequest| {
            super::super::native_ignored_option_warnings(req, BackendKind::WhisperDiarization)
        };
        assert!(warnings_for(&request()).is_empty());
        let mut req = request();
        req.backend_params.decoding = Some(DecodingParams {
            temperature: Some(0.0),
            ..DecodingParams::default()
        });
        assert!(
            warnings_for(&req).is_empty(),
            "temperature 0 is exactly the native greedy first pass"
        );
        req.backend_params.decoding = Some(DecodingParams {
            temperature: Some(0.4),
            max_segment_length: Some(40),
            ..DecodingParams::default()
        });
        // Every native backend implements language-only detection.
        req.backend_params.detect_language_only = true;
        req.backend_params.suppress_regex = Some("[0-9]".to_owned());
        req.backend_params.word_threshold = Some(0.25);
        assert_eq!(decode_params(&req).suppress_regex.as_deref(), Some("[0-9]"));
        req.backend_params.timestamp_level = Some(crate::model::TimestampLevel::Word);
        let warnings = warnings_for(&req);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings
                .iter()
                .all(|w| w.starts_with("native engine ignored"))
        );
        assert!(!warnings.iter().any(|w| w.contains("--temperature")));
        assert!(!warnings.iter().any(|w| w.contains("--max-segment-length")));
        assert!(!warnings.iter().any(|w| w.contains("--suppress-regex")));
        assert!(warnings.iter().any(|w| w.contains("--word-threshold")));
        assert!(
            warnings
                .iter()
                .all(|w| !w.contains("--timestamp-level word"))
        );
        assert!(
            !warnings
                .iter()
                .any(|w| w.contains("--detect-language-only"))
        );
        // The transcription backends regroup words to --max-segment-length
        // and split them for --timestamp-level word.
        for resolved in [BackendKind::WhisperCpp, BackendKind::InsanelyFast] {
            let warnings = super::super::native_ignored_option_warnings(&req, resolved);
            assert_eq!(warnings.len(), 1, "{resolved:?}: {warnings:?}");
            assert!(!warnings.iter().any(|w| w.contains("--max-segment-length")));
            assert!(!warnings.iter().any(|w| w.contains("--timestamp-level")));
        }

        // Options only an external engine reads.
        let mut req = request();
        req.backend_params.processors = Some(1);
        req.backend_params.batch_size = Some(8);
        assert!(
            super::super::native_ignored_option_warnings(&req, BackendKind::InsanelyFast)
                .is_empty(),
            "one processor is what the engine does, and this backend batches"
        );
        req.backend_params.processors = Some(2);
        req.backend_params.gpu_device = Some("0".to_owned());
        req.backend_params.flash_attention = Some(true);
        req.backend_params.insanely_fast_transcript_path = Some("out.json".into());
        assert_eq!(
            warnings_for(&req),
            [
                "--processors",
                "--batch-size",
                "--gpu-device",
                "--flash-attention",
                "--transcript-path",
            ]
            .map(|option| format!("native engine ignored unsupported option {option}"))
        );
    }

    fn write_pcm16_mono_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
        let data_len = (samples.len() * 2) as u32;
        let mut bytes = Vec::with_capacity(44 + data_len as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36u32 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("write wav");
    }

    /// A real-shaped engine segment, standing in for native decoder output.
    fn seg(start: f64, end: f64, text: &str) -> TranscriptionSegment {
        TranscriptionSegment {
            start_sec: Some(start),
            end_sec: Some(end),
            text: text.to_owned(),
            speaker: None,
            confidence: Some(0.9),
        }
    }

    fn window(offset: f64) -> decode::WindowStats {
        decode::WindowStats {
            avg_logprob: -0.2,
            no_speech_prob: 0.01,
            tokens: 5,
            window_offset_sec: offset,
            token_attn: Vec::new(),
        }
    }

    // ── Engine-trait shape ────────────────────────────────────────────────

    #[test]
    fn native_engine_name_follows_naming_convention() {
        let engine = super::super::WhisperDiarizationNativeEngine;
        assert_eq!(engine.name(), "whisper-diarization-native");
    }

    #[test]
    fn native_engine_kind_matches_bridge_adapter() {
        let native = super::super::WhisperDiarizationNativeEngine;
        let bridge = super::super::WhisperDiarizationEngine;
        assert_eq!(native.kind(), bridge.kind());
        assert_eq!(native.kind(), BackendKind::WhisperDiarization);
    }

    #[test]
    fn native_engine_name_distinct_from_bridge() {
        let native = super::super::WhisperDiarizationNativeEngine;
        let bridge = super::super::WhisperDiarizationEngine;
        assert_ne!(native.name(), bridge.name());
        assert!(native.name().contains("native"));
    }

    #[test]
    fn availability_agrees_with_whisper_cpp_native() {
        // Same native engine over the same model files: availability must match.
        assert_eq!(
            is_available(),
            super::super::whisper_cpp_native::is_available()
        );
    }

    #[test]
    fn native_available_routes_diarization_here() {
        // The router's native_available for WhisperDiarization must agree with
        // this module (it delegates to whisper_cpp_native::is_available too).
        assert_eq!(
            super::super::native_available(BackendKind::WhisperDiarization),
            is_available()
        );
    }

    // ── Model resolution / availability ───────────────────────────────────

    #[test]
    fn run_without_any_configured_or_release_model_is_backend_unavailable() {
        let mut req = request();
        req.model = None;
        if native_engine::configured_or_release_model_available() {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("a.wav");
        let mut samples = vec![0i16; 1_600];
        samples.extend((0..16_000).map(|i| if i % 2 == 0 { 9_000i16 } else { -9_000 }));
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let err = run(&req, &wav, dir.path(), Duration::from_secs(1), None)
            .expect_err("no model => unavailable");
        assert!(matches!(err, FwError::BackendUnavailable(_)));
        let msg = err.to_string();
        assert!(
            msg.contains("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL"),
            "message names the env var: {msg}"
        );
    }

    #[test]
    fn run_nonexistent_model_spec_is_backend_unavailable_with_dirs() {
        let mut req = request();
        req.model = Some("definitely-not-a-real-model-zzz".to_owned());
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("a.wav");
        let mut samples = vec![0i16; 1_600];
        samples.extend((0..16_000).map(|i| if i % 2 == 0 { 9_000i16 } else { -9_000 }));
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let err = run(&req, &wav, dir.path(), Duration::from_secs(1), None)
            .expect_err("missing model => unavailable");
        assert!(matches!(err, FwError::BackendUnavailable(_)));
        let msg = err.to_string();
        assert!(
            msg.contains("ggml-definitely-not-a-real-model-zzz.bin"),
            "message names the searched filename: {msg}"
        );
    }

    // ── Silence pre-gate ──────────────────────────────────────────────────

    #[test]
    fn run_pure_silence_returns_empty_without_loading_model() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("silence.wav");
        write_pcm16_mono_wav(&wav, 16_000, &vec![0i16; 16_000]);

        let req = request();
        let start = std::time::Instant::now();
        let result = run(&req, &wav, dir.path(), Duration::from_secs(5), None)
            .expect("silence run should succeed");
        let elapsed = start.elapsed();

        assert!(result.segments.is_empty(), "silence => no segments");
        assert!(result.transcript.is_empty(), "silence => empty transcript");
        assert_eq!(result.raw_output["silence"].as_bool(), Some(true));
        assert_eq!(result.raw_output["model_loaded"].as_bool(), Some(false));
        assert_eq!(
            result.raw_output["engine"].as_str(),
            Some("whisper-diarization-native")
        );
        assert_eq!(
            result.raw_output["schema_version"].as_str(),
            Some(SCHEMA_VERSION)
        );
        // Honest diarizer tag even on the silence path.
        assert_eq!(result.raw_output["diarizer"].as_str(), Some(DIARIZER_TAG));
        assert_eq!(result.raw_output["speakers_detected"].as_u64(), Some(0));
        assert!(
            elapsed < Duration::from_secs(2),
            "silence pre-gate should return fast, took {elapsed:?}"
        );
    }

    #[test]
    fn native_streaming_diarization_silence_reports_zero_previews() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("silence.wav");
        write_pcm16_mono_wav(&wav, 16_000, &vec![0_i16; 16_000]);
        let mut req = request();
        req.model = Some("definitely-not-a-real-model-zzz".to_owned());

        let batch = run(&req, &wav, dir.path(), Duration::from_secs(5), None)
            .expect("silence avoids loading a model");
        let mut progress = run_with_progress(
            &req,
            &wav,
            dir.path(),
            Duration::from_secs(5),
            None,
            &|_| panic!("silence must not publish an ASR preview"),
        )
        .expect("silence progress avoids loading a model");

        assert_eq!(progress.raw_output["streaming_preview_segments"], json!(0));
        assert_eq!(
            progress.raw_output["streaming_preview_kind"],
            json!("asr_before_diarization")
        );
        assert!(
            progress
                .raw_output
                .get("streaming_emitted_segments")
                .is_none()
        );
        let raw = progress.raw_output.as_object_mut().expect("raw metadata");
        raw.remove("streaming_preview_segments");
        raw.remove("streaming_preview_kind");
        assert_eq!(
            serde_json::to_value(&progress).expect("progress JSON"),
            serde_json::to_value(&batch).expect("batch JSON"),
            "progress preserves the silence result apart from preview metadata"
        );
    }

    // ── Cancellation ──────────────────────────────────────────────────────

    #[test]
    fn run_expired_token_is_cancelled_quickly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("tone.wav");
        let mut samples = vec![0i16; 1_600];
        samples.extend((0..16_000).map(|i| if i % 2 == 0 { 9_000i16 } else { -9_000 }));
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let req = request();
        let token = CancellationToken::with_deadline_from_now(Duration::from_millis(0));
        std::thread::sleep(Duration::from_millis(5));

        let start = std::time::Instant::now();
        let result = run(&req, &wav, dir.path(), Duration::from_secs(1), Some(&token));
        assert!(result.is_err(), "expired token must cancel");
        assert!(
            matches!(result.unwrap_err(), FwError::Cancelled(_)),
            "expected FW-CANCELLED"
        );
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "cancellation should be fast"
        );
    }

    #[test]
    fn native_streaming_diarization_expired_token_stops_before_previews() {
        let req = request();
        let token = CancellationToken::with_deadline_from_now(Duration::ZERO);
        let error = run_with_progress(
            &req,
            Path::new("definitely-not-an-audio-file.wav"),
            Path::new("."),
            Duration::from_secs(1),
            Some(&token),
            &|_| panic!("an expired request must not publish ASR previews"),
        )
        .expect_err("cancellation precedes model resolution and audio access");
        assert!(matches!(error, FwError::Cancelled(_)), "{error}");
    }

    // ── Speaker-label format + raw_output schema (hermetic) ───────────────

    #[test]
    fn diarized_segments_carry_speaker_nn_labels() {
        // Drive the real diarizer through real-shaped segments and assert every
        // segment gets a SPEAKER_NN label (DISC-002 label format).
        let mut segments = vec![
            seg(0.0, 2.0, "and so my fellow americans"),
            seg(5.0, 7.0, "ask not what your country can do"),
            seg(7.0, 9.0, "ask what you can do for your country"),
        ];
        let token = CancellationToken::unbounded();
        let report = orchestrator::diarize_segments(
            &mut segments,
            Some(9.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .expect("diarize");
        assert_eq!(report.segments_labeled, 3);
        let re = regex_speaker();
        for s in &segments {
            let label = s.speaker.as_deref().expect("speaker assigned");
            assert!(re(label), "label {label:?} must match SPEAKER_NN");
        }
    }

    /// Minimal `^SPEAKER_\d{2}$` matcher (no regex dependency in unit tests).
    fn regex_speaker() -> impl Fn(&str) -> bool {
        |label: &str| {
            let Some(rest) = label.strip_prefix("SPEAKER_") else {
                return false;
            };
            rest.len() == 2 && rest.bytes().all(|b| b.is_ascii_digit())
        }
    }

    #[test]
    fn raw_output_is_honest_about_heuristic_diarizer() {
        let report = DiarizeReport {
            segments_total: 3,
            speakers_detected: 2,
            segments_labeled: 3,
            silhouette_score: Some(0.42),
            notes: vec!["heuristic: acoustic-feature clustering".to_owned()],
        };
        let json = raw_output_json(
            "tiny.en",
            Path::new("/models/ggml-tiny.en.bin"),
            "fw-native-v1+sha256:abc".to_owned(),
            &[window(0.0)],
            &report,
            None,
            false,
        );
        assert_eq!(json["engine"].as_str(), Some("whisper-diarization-native"));
        assert_eq!(json["schema_version"].as_str(), Some(SCHEMA_VERSION));
        assert_eq!(json["implementation"].as_str(), Some("real-inference"));
        assert_eq!(json["in_process"].as_bool(), Some(true));
        // Diarizer honesty: heuristic tag + explanatory note, never "neural"/"ecapa".
        assert_eq!(json["diarizer"].as_str(), Some(DIARIZER_TAG));
        let note = json["diarizer_note"].as_str().expect("note present");
        assert!(
            note.contains("without waveform speaker evidence"),
            "note must state the limitation: {note}"
        );
        assert!(
            note.contains("excluded from acoustic and external evidence gates"),
            "note must state the evidence boundary: {note}"
        );
        let serialized = json.to_string().to_lowercase();
        assert!(
            !serialized.contains("ecapa\"") && !serialized.contains("\"neural\""),
            "diarizer must never claim neural/ecapa identity: {serialized}"
        );
        assert_eq!(json["silhouette"].as_f64(), Some(0.42));
        assert_eq!(json["speakers_detected"].as_u64(), Some(2));
        assert_eq!(json["segments_labeled"].as_u64(), Some(3));
    }

    #[test]
    fn audio_duration_sec_prefers_hint_then_segments() {
        let mut req = request();
        req.backend_params.duration_ms = Some(12_000);
        let output = decode::DecodeOutput {
            segments: vec![seg(0.0, 9.0, "x")],
            language: Some("en".to_owned()),
            windows: vec![],
            dropped_windows: Vec::new(),
            speaker_turns_ms: Vec::new(),
            work: decode::DecodeWorkStats::default(),
            word_timings: None,
        };
        assert_eq!(audio_duration_sec(&req, &output), Some(12.0));

        req.backend_params.duration_ms = None;
        assert_eq!(audio_duration_sec(&req, &output), Some(9.0));

        let empty = decode::DecodeOutput {
            segments: vec![],
            language: None,
            windows: vec![],
            dropped_windows: Vec::new(),
            speaker_turns_ms: Vec::new(),
            work: decode::DecodeWorkStats::default(),
            word_timings: None,
        };
        assert_eq!(audio_duration_sec(&req, &empty), None);
    }

    // ── Gated end-to-end against the real tiny.en model + jfk.wav ─────────

    /// The exact reference transcript from
    /// `tests/fixtures/native/jfk_tiny_reference.json` (joined, trimmed).
    const JFK_REFERENCE: &str = "And so my fellow Americans ask not what your country can do for \
        you ask what you can do for your country.";

    fn tiny_en_available() -> bool {
        native_engine::find_model_file("tiny.en").is_some()
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_transcript_and_speakers() {
        if !tiny_en_available() {
            eprintln!("SKIP gated_e2e_jfk: tiny.en model missing");
            return;
        }
        let wav = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/native/jfk.wav");
        let mut req = request();
        req.model = Some("tiny.en".to_owned());
        req.language = None;

        let engine = super::super::WhisperDiarizationNativeEngine;
        let result = crate::backend::Engine::run(
            &engine,
            &req,
            Path::new(wav),
            Path::new("."),
            Duration::from_secs(120),
            None,
        )
        .expect("e2e run");

        // Transcript matches the shared reference exactly (real inference).
        assert_eq!(result.transcript.trim(), JFK_REFERENCE);
        assert_eq!(
            result.raw_output["implementation"].as_str(),
            Some("real-inference")
        );
        assert_eq!(result.raw_output["silence"].as_bool(), Some(false));
        assert_eq!(result.raw_output["diarizer"].as_str(), Some(DIARIZER_TAG));

        // Every segment carries a SPEAKER_NN label.
        let re = regex_speaker();
        assert!(result.segments.len() >= 2, "expected >= 2 segments");
        for s in &result.segments {
            let label = s.speaker.as_deref().expect("segment has speaker");
            assert!(re(label), "label {label:?} must match SPEAKER_NN");
        }
        assert!(
            result.raw_output["speakers_detected"].as_u64().unwrap_or(0) >= 1,
            "at least one speaker detected"
        );
    }

    #[test]
    fn explicit_count_inputs_are_reserved_for_the_selected_diarization_stage() {
        for speaker_count in [
            SpeakerCountRequest::HardConstraint { count: 2 },
            SpeakerCountRequest::Range {
                minimum: 2,
                maximum: 4,
            },
            SpeakerCountRequest::Prior {
                bins: vec![crate::model::SpeakerCountPriorMass {
                    count: 2,
                    probability: 1.0,
                }],
            },
        ] {
            let mut req = request();
            req.model = Some("definitely-not-a-real-model-zzz".to_owned());
            req.backend_params.acoustic_diarization = Some(DiarizationRequest {
                speaker_count,
                ..DiarizationRequest::default()
            });

            assert_eq!(
                validate_speaker_count_capability(&req).expect("acoustic-stage count input"),
                SpeakerCountRequest::Infer,
                "legacy provisional labels must never consume the acoustic-stage count request"
            );
        }
    }

    #[test]
    fn soft_external_count_inputs_are_rejected_before_native_inference() {
        for speaker_count in [
            SpeakerCountRequest::Range {
                minimum: 2,
                maximum: 4,
            },
            SpeakerCountRequest::Prior {
                bins: vec![crate::model::SpeakerCountPriorMass {
                    count: 2,
                    probability: 1.0,
                }],
            },
        ] {
            let mut req = request();
            req.model = Some("definitely-not-a-real-model-zzz".to_owned());
            req.backend_params.acoustic_diarization = Some(DiarizationRequest {
                engine: crate::model::DiarizationEngine::External,
                speaker_count,
                ..DiarizationRequest::default()
            });

            let error = run(
                &req,
                Path::new("definitely-not-an-audio-file.wav"),
                Path::new("."),
                Duration::from_secs(1),
                None,
            )
            .expect_err("unsupported soft count input must fail before model or audio access");

            assert!(matches!(error, FwError::InvalidRequest(_)));
            assert!(
                error
                    .to_string()
                    .contains("native in-process diarization engine"),
                "{error}"
            );
        }
    }

    #[test]
    fn native_streaming_diarization_rejects_soft_external_counts_before_previews() {
        for speaker_count in [
            SpeakerCountRequest::Range {
                minimum: 2,
                maximum: 4,
            },
            SpeakerCountRequest::Prior {
                bins: vec![crate::model::SpeakerCountPriorMass {
                    count: 2,
                    probability: 1.0,
                }],
            },
        ] {
            let mut req = request();
            req.model = Some("definitely-not-a-real-model-zzz".to_owned());
            req.backend_params.acoustic_diarization = Some(DiarizationRequest {
                engine: crate::model::DiarizationEngine::External,
                speaker_count,
                ..DiarizationRequest::default()
            });

            let error = run_with_progress(
                &req,
                Path::new("definitely-not-an-audio-file.wav"),
                Path::new("."),
                Duration::from_secs(1),
                None,
                &|_| panic!("invalid speaker-count requests must not publish ASR previews"),
            )
            .expect_err("unsupported counts fail before model resolution and audio access");
            assert!(matches!(error, FwError::InvalidRequest(_)), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("native in-process diarization engine"),
                "{error}"
            );
        }
    }

    #[test]
    fn gated_diarization_progress_preserves_final_labels_and_unlabeled_source_times() {
        let Some(model_path) = native_engine::find_model_file("tiny.en") else {
            eprintln!("SKIP diarization progress: tiny.en model missing");
            return;
        };
        let samples = crate::audio::read_native_transcription_wav_with_checkpoint(
            Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/native/jfk.wav"
            )),
            &|| Ok(()),
        )
        .expect("JFK fixture");
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("source-offset.wav");
        let mut pcm = vec![0_i16; 16_016];
        pcm.extend(samples.iter().map(|sample| {
            (sample * 32_768.0)
                .round()
                .clamp(i16::MIN as f32, i16::MAX as f32) as i16
        }));
        write_pcm16_mono_wav(&wav, 16_000, &pcm);

        let mut req = request();
        req.model = Some(model_path.to_string_lossy().into_owned());
        req.diarize = false;
        req.backend_params.no_gpu = true;
        req.backend_params.threads = Some(2);
        req.backend_params.offset_ms = Some(1_001);
        // Reuse one actual model across identical decodes. Word grouping is
        // postprocessing, so later calls can reuse decoder output when caching
        // is enabled; this test does not require a cache hit.
        let held_model =
            native_engine::NativeWhisperModel::load(&model_path).expect("load tiny.en");
        for max_len in [1, 24] {
            req.backend_params.word_timestamps = Some(crate::model::WordTimestampParams {
                max_len: Some(max_len),
                ..Default::default()
            });
            let emitted = Mutex::new(Vec::new());
            let progress = run_with_progress(
                &req,
                &wav,
                dir.path(),
                Duration::from_secs(120),
                None,
                &|segment| emitted.lock().expect("preview lock").push(segment),
            )
            .expect("native diarization progress");
            let batch = run(&req, &wav, dir.path(), Duration::from_secs(120), None)
                .expect("native diarization batch");
            let emitted = emitted.into_inner().expect("previews");

            assert!(!emitted.is_empty(), "JFK produces real ASR previews");
            assert!(emitted.iter().all(|segment| segment.speaker.is_none()));
            assert!(
                batch
                    .segments
                    .iter()
                    .all(|segment| segment.speaker.is_some())
            );
            assert_eq!(progress.backend, batch.backend);
            assert_eq!(progress.transcript, batch.transcript);
            assert_eq!(progress.language, batch.language);
            assert_eq!(
                serde_json::to_value(&progress.segments).expect("progress segments"),
                serde_json::to_value(&batch.segments).expect("batch segments"),
                "early ASR delivery must preserve final speaker labels and grouping"
            );
            assert_eq!(
                progress.raw_output["streaming_preview_segments"],
                json!(emitted.len())
            );
            assert_eq!(
                progress.raw_output["streaming_preview_kind"],
                json!("asr_before_diarization")
            );
            assert!(batch.raw_output.get("streaming_preview_segments").is_none());
            assert!(batch.raw_output.get("streaming_preview_kind").is_none());
            assert!(
                progress
                    .raw_output
                    .get("streaming_emitted_segments")
                    .is_none()
            );
            assert_eq!(progress.raw_output["word_timestamps"], json!("dtw"));
            let preview_text = emitted
                .iter()
                .map(|segment| segment.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            assert_eq!(preview_text, batch.transcript);
            let mut previous_end = 1.001;
            for segment in &emitted {
                let start = segment.start_sec.expect("source start");
                let end = segment.end_sec.expect("source end");
                assert!(start >= previous_end, "preview times remain monotonic");
                assert!(end >= start, "preview span remains nonnegative");
                previous_end = end;
            }
            assert_eq!(
                emitted.first().and_then(|segment| segment.start_sec),
                batch.segments.first().and_then(|segment| segment.start_sec)
            );
            assert_eq!(
                emitted.last().and_then(|segment| segment.end_sec),
                batch.segments.last().and_then(|segment| segment.end_sec)
            );
            if max_len == 1 {
                let unlabeled_final = batch
                    .segments
                    .iter()
                    .cloned()
                    .map(|mut segment| {
                        segment.speaker = None;
                        segment
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    serde_json::to_value(&emitted).expect("preview segments"),
                    serde_json::to_value(&unlabeled_final).expect("unlabeled final segments"),
                    "word previews preserve exact final text, times, and confidence"
                );
            }
        }
        drop(held_model);
    }

    #[test]
    fn gated_e2e_streaming_replays_all_segments() {
        if !tiny_en_available() {
            eprintln!("SKIP gated_e2e_streaming: tiny.en model missing");
            return;
        }
        let wav = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/native/jfk.wav");
        let mut req = request();
        req.model = Some("tiny.en".to_owned());
        req.language = None;

        let emitted = Mutex::new(Vec::new());
        let result = run_streaming(
            &req,
            Path::new(wav),
            Path::new("."),
            Duration::from_secs(120),
            None,
            &|s| emitted.lock().expect("lock").push(s),
        )
        .expect("streaming e2e");

        let emitted = emitted.lock().expect("lock");
        assert_eq!(emitted.len(), result.segments.len());
        assert_eq!(
            result.raw_output["streaming_emitted_segments"].as_u64(),
            Some(result.segments.len() as u64)
        );
        // Replayed segments carry their speaker labels.
        assert!(emitted.iter().all(|s| s.speaker.is_some()));
        assert!(
            result
                .raw_output
                .get("streaming_preview_segments")
                .is_none()
        );
        assert!(result.raw_output.get("streaming_preview_kind").is_none());
    }
}
