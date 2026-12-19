//! Decode VAD speech intervals in their original source timebase.
//!
//! A single native runner owns the entire request. Each interval is a bounded
//! read of the original normalized WAV; no concatenated audio or timestamp
//! reconstruction is involved. Native windows can publish previews within an
//! interval. A failure retracts the whole provisional prefix.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::error::{FwError, FwResult};
use crate::model::{BackendKind, TranscribeRequest, TranscriptionResult, TranscriptionSegment};
use crate::orchestrator::CancellationToken;

use super::{
    BackendExecution, BackendImplementation, BackendStreamSink, DIARIZATION_WORD_UNITS_KEY,
    DiarizationWordUnitPlan, NativeExecutionMode, SegmentSink,
};

pub(crate) struct NativeSpeechRegions<'a> {
    pub(crate) request: &'a TranscribeRequest,
    pub(crate) normalized_wav: &'a Path,
    pub(crate) work_dir: &'a Path,
    pub(crate) command_timeout: Duration,
    pub(crate) recommended_order: Option<&'a [BackendKind]>,
    pub(crate) token: Option<&'a CancellationToken>,
    pub(crate) on_event: Option<super::BackendObserver<'a>>,
    pub(crate) regions: &'a [(f64, f64)],
    pub(crate) normalized_duration: Option<f64>,
    pub(crate) expected_input_sha256: Option<&'a str>,
    /// From the actual pipeline stage plan, not only the request's flag.
    pub(crate) common_diarization_planned: bool,
}

/// Run locally detected speech through one native implementation, under one
/// timeout/cancellation scope. An operator's bridge-only policy is respected;
/// bridge fallback cannot safely substitute for native source-window reads.
pub(crate) fn execute_native_speech_regions(
    input: NativeSpeechRegions<'_>,
) -> FwResult<BackendExecution> {
    // Each interval is a complete native run. Without a residency each one
    // would hash and parse the model again, which costs more than decoding it.
    let _residency = crate::native_engine::ModelResidency::begin();
    // Discovery consumes the same deadline as inference. Return the already
    // capped token; the observed execution must never start a fresh budget.
    let (token, rollout, regions, kind) = super::with_native_timeout(
        input.command_timeout,
        input.token,
        |token| {
            let rollout = super::native_rollout_stage();
            if super::native_execution_mode(rollout) == NativeExecutionMode::BridgeOnly {
                return Err(FwError::Unsupported(
                    "locally applied VAD speech-region decoding requires native ASR; bridge-only execution cannot honor this combination".to_owned(),
                ));
            }
            let regions =
                selected_regions(input.request, input.regions, input.normalized_duration)?;
            let kind =
                select_native_backend(input.request, input.recommended_order, !regions.is_empty())?;
            Ok((*token, rollout, regions, kind))
        },
    )?;
    observe_native_execution(
        kind,
        input.command_timeout,
        &token,
        input.on_event.map(|observer| observer.publish),
        |token, emit| {
            // One policy invocation records one routing outcome for the whole
            // request, not one artificially short outcome per speech interval.
            super::run_backend_with_mode_and_runners(
                kind,
                input.request,
                input.normalized_wav,
                input.work_dir,
                input.command_timeout,
                Some(token),
                NativeExecutionMode::NativeOnly,
                rollout,
                false,
                false,
                true,
                |_, _, _, _, _| {
                    Err(FwError::ContractViolation(
                        "speech-region execution attempted a bridge runner".to_owned(),
                    ))
                },
                |request, wav, dir, timeout, token| {
                    with_verified_source(wav, input.expected_input_sha256, token, || {
                        execute_regions_with_runner(
                            request,
                            kind,
                            &regions,
                            token,
                            emit,
                            input.common_diarization_planned,
                            |region_request, preview| {
                                super::run_native_with_progress(
                                    kind,
                                    region_request,
                                    wav,
                                    dir,
                                    timeout,
                                    token,
                                    preview,
                                    input.on_event.is_some_and(|observer| observer.live),
                                )
                            },
                        )
                    })
                },
            )
        },
    )
}

/// Preview ownership includes policy bookkeeping and the final deadline fence,
/// not just the native runner. A late failure must withdraw every preview.
fn observe_native_execution(
    kind: BackendKind,
    timeout: Duration,
    token: &CancellationToken,
    observer: Option<BackendStreamSink<'_>>,
    operation: impl FnOnce(&CancellationToken, Option<SegmentSink<'_>>) -> FwResult<BackendExecution>,
) -> FwResult<BackendExecution> {
    super::observe_backend_attempt_output(kind, BackendImplementation::Native, observer, |emit| {
        super::with_native_timeout(timeout, Some(token), |token| operation(token, emit))
    })
}

fn select_native_backend(
    request: &TranscribeRequest,
    recommended_order: Option<&[BackendKind]>,
    needs_inference: bool,
) -> FwResult<BackendKind> {
    let explicit = [request.backend];
    let candidates = if request.backend == BackendKind::Auto {
        recommended_order.unwrap_or_else(|| super::auto_priority(request.diarize))
    } else {
        &explicit
    };
    for &kind in candidates {
        if matches!(
            kind,
            BackendKind::WhisperCpp | BackendKind::InsanelyFast | BackendKind::WhisperDiarization
        ) && (!needs_inference || super::native_available_for_request(kind, request))
        {
            return Ok(kind);
        }
    }
    Err(FwError::BackendUnavailable(
        "no selected native ASR backend is available for VAD speech-region decoding".to_owned(),
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SpeechRegion {
    start_ms: u64,
    end_ms: u64,
}

impl SpeechRegion {
    fn contains_segment(self, segment: &TranscriptionSegment) -> bool {
        let epsilon = crate::conformance::CANONICAL_PROJECTION_EPSILON_SEC;
        [segment.start_sec, segment.end_sec]
            .into_iter()
            .flatten()
            .all(|time| {
                time.is_finite()
                    && time + epsilon >= self.start_ms as f64 / 1_000.0
                    && time <= self.end_ms as f64 / 1_000.0 + epsilon
            })
    }
}

fn contract(message: impl Into<String>) -> FwError {
    FwError::ContractViolation(format!("native VAD region: {}", message.into()))
}

fn seconds_to_ms(seconds: f64) -> FwResult<u64> {
    let ms = (seconds * 1_000.0).round();
    if !seconds.is_finite() || seconds < 0.0 || ms >= u64::MAX as f64 {
        return Err(contract(
            "non-finite, negative, or unrepresentable source timestamp",
        ));
    }
    Ok(ms as u64)
}

fn selected_regions(
    request: &TranscribeRequest,
    regions: &[(f64, f64)],
    normalized_duration: Option<f64>,
) -> FwResult<Vec<SpeechRegion>> {
    let source_end = normalized_duration.map(seconds_to_ms).transpose()?;
    let (window_start, duration) = super::requested_audio_window(request).unwrap_or((0, None));
    let window_end = duration
        .map(|duration| window_start.saturating_add(duration))
        .unwrap_or(u64::MAX)
        .min(source_end.unwrap_or(u64::MAX));
    let mut selected = Vec::with_capacity(regions.len());
    let mut previous_end = 0;
    for &(start, end) in regions {
        let start_ms = seconds_to_ms(start)?;
        let end_ms = seconds_to_ms(end)?;
        if end <= start || start_ms < previous_end {
            return Err(contract(
                "speech intervals must be ordered and non-overlapping",
            ));
        }
        previous_end = end_ms;
        let start_ms = start_ms.max(window_start);
        let end_ms = end_ms.min(window_end);
        // duration_ms=0 means unbounded to existing adapters, so never dispatch
        // empty intersections. Adjacent intervals remain separate: they may
        // be deliberate max-speech-duration splits.
        if end_ms > start_ms {
            selected.push(SpeechRegion { start_ms, end_ms });
        }
    }
    Ok(selected)
}

fn execute_regions_with_runner(
    request: &TranscribeRequest,
    kind: BackendKind,
    regions: &[SpeechRegion],
    token: Option<&CancellationToken>,
    emit: Option<SegmentSink<'_>>,
    common_diarization_planned: bool,
    mut run: impl FnMut(&TranscribeRequest, Option<SegmentSink<'_>>) -> FwResult<TranscriptionResult>,
) -> FwResult<TranscriptionResult> {
    if kind == BackendKind::WhisperDiarization
        && !request.backend_params.detect_language_only
        && (!request.diarize || !common_diarization_planned)
    {
        return Err(FwError::Unsupported(
            "native whisper-diarization with VAD speech regions requires --diarize and a Diarize pipeline stage so speaker identities are assigned once over the whole source; use whisper-cpp for ASR without diarization".to_owned(),
        ));
    }
    let mut aggregate = RegionAggregate::new(kind, request);
    for &region in regions {
        checkpoint(token)?;
        let mut region_request = request.clone();
        region_request.backend = kind;
        region_request.backend_params.offset_ms = Some(region.start_ms);
        region_request.backend_params.duration_ms = Some(region.end_ms - region.start_ms);
        // Match ordinary native decoding's one detected language per run.
        // Detection uses voiced audio instead of a leading silent window.
        if request
            .language
            .as_deref()
            .is_none_or(|language| language == "auto")
            && aggregate.language_from_inference
            && aggregate.result.language.is_some()
        {
            region_request
                .language
                .clone_from(&aggregate.result.language);
        }
        let mut result = if let Some(emit) = emit {
            // Native callbacks cannot return errors. Suppress a malformed
            // prefix at the boundary and fail the attempt before accepting
            // the completed region. The outer observer owns any earlier rows.
            let invalid_preview = AtomicBool::new(false);
            let preview = |mut segment: TranscriptionSegment| {
                if !region.contains_segment(&segment) {
                    invalid_preview.store(true, Ordering::Relaxed);
                } else if !invalid_preview.load(Ordering::Relaxed) {
                    if kind == BackendKind::WhisperDiarization {
                        segment.speaker = None;
                    }
                    emit(segment);
                }
            };
            let result = run(&region_request, Some(&preview))?;
            if invalid_preview.into_inner() {
                return Err(contract("runner preview was outside its source interval"));
            }
            result
        } else {
            run(&region_request, None)?
        };
        checkpoint(token)?;
        validate_region_result(
            &result,
            kind,
            region,
            request.backend_params.detect_language_only,
        )?;
        if kind == BackendKind::WhisperDiarization {
            // The adapter's provisional heuristic restarts its speaker IDs
            // for each interval. Only the later whole-source stage may assign
            // identities that connect distinct speech regions.
            for segment in &mut result.segments {
                segment.speaker = None;
            }
        }
        aggregate.append(result, region)?;
        if request.backend_params.detect_language_only {
            break;
        }
    }
    checkpoint(token)?;
    aggregate.finish(request, regions.len())
}

fn checkpoint(token: Option<&CancellationToken>) -> FwResult<()> {
    if let Some(token) = token {
        token.checkpoint()?;
    }
    Ok(())
}

/// Bind the VAD observations and every ASR interval to one source container.
/// Reopen for the final hash: a held descriptor alone would miss path replacement.
#[cfg(not(target_arch = "wasm32"))]
fn with_verified_source(
    path: &Path,
    expected_hash: Option<&str>,
    token: Option<&CancellationToken>,
    operation: impl FnOnce() -> FwResult<TranscriptionResult>,
) -> FwResult<TranscriptionResult> {
    use crate::native_engine::mel::PcmSource as _;

    let check = || checkpoint(token);
    let (mut source, original_hash) = crate::audio::NativePcmSource::open_with_hash(path, &check)?;
    if expected_hash.is_some_and(|expected| expected != original_hash) {
        return Err(contract(
            "normalized audio changed after voice-activity detection",
        ));
    }
    let mut result = operation()?;
    // A zero-length read validates the original descriptor's snapshot without
    // allocating PCM. The second bounded hash also covers the current path.
    source.read_samples(0, &mut [], &check)?;
    let (_, completed_hash) = crate::audio::NativePcmSource::open_with_hash(path, &check)?;
    if completed_hash != original_hash {
        return Err(contract(
            "normalized audio changed during speech-region decoding",
        ));
    }
    result.raw_output["vad_speech_regions"]["normalized_input_sha256"] = json!(original_hash);
    check()?;
    Ok(result)
}

#[cfg(target_arch = "wasm32")]
fn with_verified_source(
    _path: &Path,
    _expected_hash: Option<&str>,
    _token: Option<&CancellationToken>,
    _operation: impl FnOnce() -> FwResult<TranscriptionResult>,
) -> FwResult<TranscriptionResult> {
    Err(FwError::Unsupported(
        "file-backed VAD speech-region decoding is unavailable on wasm32".to_owned(),
    ))
}

fn validate_region_result(
    result: &TranscriptionResult,
    kind: BackendKind,
    region: SpeechRegion,
    language_only: bool,
) -> FwResult<()> {
    let raw = &result.raw_output;
    if result.backend != kind
        || raw.get("in_process").and_then(Value::as_bool) != Some(true)
        || raw.get("implementation").and_then(Value::as_str) != Some("real-inference")
        || raw.get("engine").and_then(Value::as_str)
            != Some(super::native_runtime_metadata(kind).identity.as_str())
    {
        return Err(contract(
            "runner changed backend or native implementation provenance",
        ));
    }
    if !language_only
        && (raw
            .pointer("/audio_window/offset_ms")
            .and_then(Value::as_u64)
            != Some(region.start_ms)
            || raw
                .pointer("/audio_window/duration_ms")
                .and_then(Value::as_u64)
                != Some(region.end_ms - region.start_ms)
            || raw
                .pointer("/audio_window/timebase")
                .and_then(Value::as_str)
                != Some("source"))
    {
        return Err(contract(
            "runner did not acknowledge the exact source audio window",
        ));
    }
    if result.acceleration.is_some() || result.diarization.is_some() {
        return Err(contract(
            "per-region postprocessing cannot replace whole-source pipeline stages",
        ));
    }
    crate::conformance::validate_segment_invariants(&result.segments)
        .map_err(|error| contract(error.to_string()))?;
    if result
        .segments
        .iter()
        .any(|segment| !region.contains_segment(segment))
    {
        return Err(contract(
            "runner returned a segment outside its source interval",
        ));
    }
    Ok(())
}

struct RegionAggregate {
    result: TranscriptionResult,
    /// A silence/empty result may repeat the requested hint without loading
    /// a model. Only inference establishes the language pinned across regions.
    language_from_inference: bool,
    identity: Map<String, Value>,
    regions: Vec<Value>,
    windows: Vec<Value>,
    dropped_windows: Vec<Value>,
    prompt_retries: u64,
    temperature_retries: u64,
    projection: Option<Map<String, Value>>,
    missing_projection: bool,
    word_plan: DiarizationWordUnitPlan,
    has_word_plan: bool,
    tiny_boundaries: Vec<u64>,
    encoder_executions: Vec<Value>,
    word_timestamps: Option<Value>,
}

impl RegionAggregate {
    fn new(kind: BackendKind, request: &TranscribeRequest) -> Self {
        Self {
            result: TranscriptionResult {
                backend: kind,
                transcript: String::new(),
                language: request.language.clone().filter(|language| {
                    !request.backend_params.detect_language_only && language != "auto"
                }),
                segments: Vec::new(),
                acceleration: None,
                diarization: None,
                raw_output: Value::Null,
                artifact_paths: Vec::new(),
            },
            language_from_inference: false,
            identity: Map::new(),
            regions: Vec::new(),
            windows: Vec::new(),
            dropped_windows: Vec::new(),
            prompt_retries: 0,
            temperature_retries: 0,
            projection: None,
            missing_projection: false,
            word_plan: DiarizationWordUnitPlan {
                units: 0,
                segments: Vec::new(),
            },
            has_word_plan: false,
            tiny_boundaries: Vec::new(),
            encoder_executions: Vec::new(),
            word_timestamps: None,
        }
    }

    fn append(&mut self, result: TranscriptionResult, region: SpeechRegion) -> FwResult<()> {
        let raw = &result.raw_output;
        for key in [
            "engine",
            "schema_version",
            "in_process",
            "implementation",
            "model",
            "model_path",
            "model_version_tag",
            "compute_device_policy",
            "encoder_int8_policy",
            "diarizer",
            "diarizer_note",
            "detect_language_only",
            "language",
            "multilingual_model",
            "language_probabilities",
        ] {
            if let Some(value) = raw.get(key) {
                if self
                    .identity
                    .get(key)
                    .is_some_and(|previous| previous != value)
                {
                    return Err(contract(format!("{key} changed between speech intervals")));
                }
                self.identity.insert(key.to_owned(), value.clone());
            }
        }
        let language_from_inference = raw
            .get("language_from_inference")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| raw.get("model_loaded").and_then(Value::as_bool) != Some(false));
        if language_from_inference {
            // An English-only model deliberately overrides a non-English
            // request hint with the language it actually decoded. The first
            // inference result owns that choice; only later inference can
            // contradict it. Keep request hints solely for no-inference runs.
            if self.language_from_inference
                && self
                    .result
                    .language
                    .as_ref()
                    .zip(result.language.as_ref())
                    .is_some_and(|(previous, language)| previous != language)
            {
                return Err(contract(
                    "detected language changed after being pinned for the run",
                ));
            }
            if !self.language_from_inference || result.language.is_some() {
                self.result.language.clone_from(&result.language);
            }
            self.language_from_inference = true;
        } else if !self.language_from_inference && result.language.is_some() {
            self.result.language.clone_from(&result.language);
        }
        self.append_projection(raw, result.segments.len())?;
        self.append_word_plan(&result)?;
        append_array(raw, "windows", &mut self.windows)?;
        self.append_dropped_windows(raw, region)?;
        self.append_tiny_boundaries(raw, region)?;
        self.prompt_retries = self.prompt_retries.saturating_add(
            raw.pointer("/decode_work/prompt_reset_retries")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        );
        self.temperature_retries = self.temperature_retries.saturating_add(
            raw.pointer("/decode_work/temperature_fallback_retries")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        );
        self.append_encoder_executions(raw)?;
        if !result.segments.is_empty()
            && let Some(word_timestamps) = raw.get("word_timestamps")
        {
            match &self.word_timestamps {
                None => self.word_timestamps = Some(word_timestamps.clone()),
                Some(previous) if previous != word_timestamps => {
                    self.word_timestamps = Some(json!("mixed"));
                }
                Some(_) => {}
            }
        }
        let transcript = result.transcript.trim();
        if !transcript.is_empty() {
            if !self.result.transcript.is_empty() {
                self.result.transcript.push(' ');
            }
            self.result.transcript.push_str(transcript);
        }
        self.result.segments.extend(result.segments);
        for artifact in result.artifact_paths {
            if !self.result.artifact_paths.contains(&artifact) {
                self.result.artifact_paths.push(artifact);
            }
        }
        self.regions.push(json!({
            "offset_ms": region.start_ms,
            "duration_ms": region.end_ms - region.start_ms,
            "raw_output": result.raw_output,
        }));
        Ok(())
    }

    fn append_projection(&mut self, raw: &Value, units: usize) -> FwResult<()> {
        let Some(next) = raw.get("projection_timeline") else {
            self.missing_projection |= units > 0;
            return Ok(());
        };
        let next = next
            .as_object()
            .ok_or_else(|| contract("invalid projection metadata"))?;
        if next.get("schema_version").and_then(Value::as_str)
            != Some(crate::conformance::DTW_PROJECTION_SCHEMA_VERSION)
        {
            return Err(contract("unknown projection schema"));
        }
        let Some(total) = &mut self.projection else {
            self.projection = Some(next.clone());
            return Ok(());
        };
        for key in [
            "schema_version",
            "unit",
            "interval_semantics",
            "timestamp_epsilon_sec",
            "minimum_duration_sec",
            "supported_provenance",
        ] {
            if total.get(key) != next.get(key) {
                return Err(contract(format!("incompatible projection {key}")));
            }
        }
        for key in [
            "input_engine_segments",
            "input_timed_segments",
            "canonical_units",
            "output_segments",
            "decoder_word_units",
            "interpolated_fallback_units",
            "segment_geometry_fallback_units",
            "interpolated_fallback_segments",
            "segment_geometry_fallback_segments",
            "clamped_units",
            "expanded_units",
        ] {
            let left = total
                .get(key)
                .and_then(Value::as_u64)
                .ok_or_else(|| contract(format!("invalid projection {key}")))?;
            let right = next
                .get(key)
                .and_then(Value::as_u64)
                .ok_or_else(|| contract(format!("invalid projection {key}")))?;
            total.insert(key.to_owned(), json!(left.saturating_add(right)));
        }
        let safe = total.get("word_aligned_safe").and_then(Value::as_bool) == Some(true)
            && next.get("word_aligned_safe").and_then(Value::as_bool) == Some(true);
        total.insert("word_aligned_safe".to_owned(), json!(safe));
        let reasons = next
            .get("fallback_reasons")
            .and_then(Value::as_array)
            .ok_or_else(|| contract("invalid projection fallback reasons"))?;
        let accumulated = total
            .get_mut("fallback_reasons")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| contract("invalid projection fallback reasons"))?;
        for reason in reasons {
            if !accumulated.contains(reason) {
                accumulated.push(reason.clone());
            }
        }
        Ok(())
    }

    fn append_word_plan(&mut self, result: &TranscriptionResult) -> FwResult<()> {
        let units = result.segments.len();
        let offset = self.result.segments.len();
        let Some(plan) = result.raw_output.get(DIARIZATION_WORD_UNITS_KEY) else {
            // A native DTW fallback can retain ordinary ASR segments. Those
            // segments each regroup to themselves; this preserves their text
            // without claiming word alignment when other regions have DTW.
            self.word_plan
                .segments
                .extend(result.segments.iter().enumerate().map(|(index, segment)| {
                    super::whisper_cpp_native::EngineSegmentUnits {
                        unit_start: offset + index,
                        unit_end: offset + index + 1,
                        start_sec: segment.start_sec,
                        end_sec: segment.end_sec,
                        text: segment.text.clone(),
                    }
                }));
            self.word_plan.units += units;
            return Ok(());
        };
        self.has_word_plan = true;
        let mut plan: DiarizationWordUnitPlan = serde_json::from_value(plan.clone())
            .map_err(|error| contract(format!("invalid diarization word-unit plan: {error}")))?;
        let mut expected = 0;
        for segment in &plan.segments {
            if segment.unit_start != expected || segment.unit_end <= segment.unit_start {
                return Err(contract("noncontiguous diarization word-unit plan"));
            }
            expected = segment.unit_end;
        }
        if plan.units != units || expected != units {
            return Err(contract(
                "diarization word-unit count does not match output",
            ));
        }
        for segment in &mut plan.segments {
            segment.unit_start += offset;
            segment.unit_end += offset;
        }
        self.word_plan.units += plan.units;
        self.word_plan.segments.extend(plan.segments);
        Ok(())
    }

    fn append_encoder_executions(&mut self, raw: &Value) -> FwResult<()> {
        let Some(entries) = raw.get("encoder_execution") else {
            return Ok(());
        };
        let entries = entries
            .as_array()
            .ok_or_else(|| contract("invalid encoder executions"))?;
        for entry in entries {
            let calls = entry
                .get("encoder_calls")
                .and_then(Value::as_u64)
                .ok_or_else(|| contract("invalid encoder forward count"))?;
            let matching = self.encoder_executions.iter_mut().find(|previous| {
                ["route", "precision", "precision_source"]
                    .iter()
                    .all(|key| previous.get(key) == entry.get(key))
            });
            if let Some(previous) = matching {
                let total = previous
                    .get("encoder_calls")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                previous["encoder_calls"] = json!(total.saturating_add(calls));
            } else {
                self.encoder_executions.push(entry.clone());
            }
        }
        Ok(())
    }

    fn append_dropped_windows(&mut self, raw: &Value, region: SpeechRegion) -> FwResult<()> {
        let Some(windows) = raw.get("dropped_windows") else {
            return Ok(());
        };
        let windows = windows
            .as_array()
            .ok_or_else(|| contract("invalid dropped windows"))?;
        for window in windows {
            let start = window
                .get("start_sec")
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite())
                .ok_or_else(|| contract("invalid dropped-window start"))?;
            let end = window
                .get("end_sec")
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite() && *value >= start)
                .ok_or_else(|| contract("invalid dropped-window end"))?;
            // Native quality accounting can describe a padded decoder window.
            // Only the source audio actually owned by this region was lost.
            let start = start.max(region.start_ms as f64 / 1_000.0);
            let end = end.min(region.end_ms as f64 / 1_000.0);
            if end > start {
                let mut window = window.clone();
                window["start_sec"] = json!(start);
                window["end_sec"] = json!(end);
                self.dropped_windows.push(window);
            }
        }
        Ok(())
    }

    fn append_tiny_boundaries(&mut self, raw: &Value, region: SpeechRegion) -> FwResult<()> {
        let Some(tiny) = raw.get("tiny_diarize") else {
            return Ok(());
        };
        if tiny.get("schema_version").and_then(Value::as_str) != Some("1")
            || tiny.get("source").and_then(Value::as_str) != Some("native_whisper.token_solm")
        {
            return Err(contract("invalid TinyDiarize observation schema"));
        }
        let boundaries = tiny
            .get("boundaries_ms")
            .and_then(Value::as_array)
            .ok_or_else(|| contract("invalid TinyDiarize boundaries"))?;
        for boundary in boundaries {
            let boundary = boundary
                .as_u64()
                .ok_or_else(|| contract("invalid TinyDiarize timestamp"))?;
            if boundary < region.start_ms
                || boundary > region.end_ms
                || self
                    .tiny_boundaries
                    .last()
                    .is_some_and(|previous| boundary < *previous)
            {
                return Err(contract(
                    "TinyDiarize boundaries left their source interval or order",
                ));
            }
            if boundary > 0 && self.tiny_boundaries.last() != Some(&boundary) {
                self.tiny_boundaries.push(boundary);
            }
        }
        Ok(())
    }

    fn finish(
        mut self,
        request: &TranscribeRequest,
        selected_count: usize,
    ) -> FwResult<TranscriptionResult> {
        crate::conformance::validate_segment_invariants(&self.result.segments)
            .map_err(|error| contract(error.to_string()))?;
        let executed = self.regions.len();
        let mut raw = Value::Object(self.identity);
        // Empty intersections run no ASR and establish no inference provenance.
        // The VAD disposition, rather than an invented model result, explains it.
        raw["vad_speech_regions"] = json!({
            "schema_version": "1", "timestamp_domain": "source",
            "selected_regions": selected_count, "decoded_regions": executed,
            "context_policy": "reset_each_speech_region",
            "language_policy": "first_inference_language",
            "provisional_region_speakers_discarded": self.result.backend == BackendKind::WhisperDiarization,
            "regions": self.regions,
        });
        raw["windows"] = json!(self.windows);
        raw["dropped_windows"] = json!(self.dropped_windows);
        raw["decode_work"] = json!({
            "scope": "vad_speech_regions",
            "prompt_reset_retries": self.prompt_retries,
            "temperature_fallback_retries": self.temperature_retries,
        });
        if let Some(route) = self
            .encoder_executions
            .first()
            .and_then(|entry| entry.get("route"))
            && self
                .encoder_executions
                .iter()
                .all(|entry| entry.get("route") == Some(route))
        {
            raw["encoder_route"] = route.clone();
        }
        raw["encoder_execution"] = json!(self.encoder_executions);
        if let Some(words) = self.word_timestamps {
            raw["word_timestamps"] = words;
        }
        if let Some(mut projection) = self.projection {
            projection.insert(
                "output_segments".to_owned(),
                json!(self.result.segments.len()),
            );
            if self.missing_projection {
                projection.insert("word_aligned_safe".to_owned(), json!(false));
                if let Some(reasons) = projection
                    .get_mut("fallback_reasons")
                    .and_then(Value::as_array_mut)
                {
                    reasons.push(json!("missing_region_projection"));
                }
            }
            raw["projection_timeline"] = Value::Object(projection);
        }
        if self.has_word_plan {
            raw[DIARIZATION_WORD_UNITS_KEY] = serde_json::to_value(self.word_plan)?;
        }
        super::annotate_native_tiny_diarize(request, &mut raw, &self.tiny_boundaries);
        super::tag_audio_window(
            &mut raw,
            super::requested_audio_window(request),
            executed == 0,
        );
        if executed == 0 {
            raw["vad_no_speech_in_selected_window"] = json!(true);
            raw["model_loaded"] = json!(false);
        }
        self.result.raw_output = raw;
        Ok(self.result)
    }
}

fn append_array(raw: &Value, key: &str, accumulated: &mut Vec<Value>) -> FwResult<()> {
    if let Some(value) = raw.get(key) {
        let array = value
            .as_array()
            .ok_or_else(|| contract(format!("invalid {key} array")))?;
        accumulated.extend(array.iter().cloned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;

    use crate::model::{BackendParams, InputSource};
    use crate::native_engine::dtw::WordTiming;

    use super::*;

    fn request() -> TranscribeRequest {
        TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("input.wav"),
            },
            backend: BackendKind::WhisperCpp,
            model: Some("fixture.ggml".to_owned()),
            language: None,
            translate: false,
            diarize: false,
            persist: false,
            db_path: PathBuf::from("state.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        }
    }

    fn result(request: &TranscribeRequest, text: &str) -> TranscriptionResult {
        let start = request.backend_params.offset_ms.expect("bounded start") as f64 / 1_000.0;
        let duration = request
            .backend_params
            .duration_ms
            .expect("bounded duration") as f64
            / 1_000.0;
        assert!(duration > 0.0);
        let mut raw = json!({
            "engine": "whisper.cpp-native", "schema_version": "native-v2",
            "in_process": true, "implementation": "real-inference",
            "model": "fixture.ggml", "model_version_tag": "fixture-sha256",
            "word_timestamps": "none", "windows": [{"window_offset_sec": start}],
        });
        super::super::tag_audio_window(
            &mut raw,
            super::super::requested_audio_window(request),
            false,
        );
        TranscriptionResult {
            backend: request.backend,
            transcript: text.to_owned(),
            language: Some("en".to_owned()),
            segments: vec![TranscriptionSegment {
                start_sec: Some(start),
                end_sec: Some(start + duration),
                text: text.to_owned(),
                speaker: None,
                confidence: Some(0.9),
            }],
            acceleration: None,
            diarization: None,
            raw_output: raw,
            artifact_paths: Vec::new(),
        }
    }

    fn publish_fixture(
        output: TranscriptionResult,
        emit: Option<SegmentSink<'_>>,
    ) -> FwResult<TranscriptionResult> {
        super::super::replay_completed_segments(&output, emit, None)?;
        Ok(output)
    }

    /// Produce metadata through the real native projection code. The merge
    /// tests must track its serialized proof and word-unit contract exactly.
    fn projected_result(request: &TranscribeRequest) -> TranscriptionResult {
        let mut result = result(request, "hello world");
        let start = result.segments[0].start_sec.unwrap();
        let end = result.segments[0].end_sec.unwrap();
        let middle = (start + end) / 2.0;
        let words = vec![vec![
            WordTiming {
                text: "hello".to_owned(),
                start_sec: start + 0.1,
                end_sec: middle,
            },
            WordTiming {
                text: "world".to_owned(),
                start_sec: middle,
                end_sec: end - 0.1,
            },
        ]];
        let projected = super::super::whisper_cpp_native::project_native_segments(
            request,
            &result.segments,
            Some(&words),
            None,
        )
        .expect("real native word projection");
        projected.annotate_raw_output(&mut result.raw_output);
        result.transcript = projected.transcript;
        result.segments = projected.segments;
        result
    }

    fn regions() -> [SpeechRegion; 2] {
        [
            SpeechRegion {
                start_ms: 1_000,
                end_ms: 3_000,
            },
            SpeechRegion {
                start_ms: 6_000,
                end_ms: 8_000,
            },
        ]
    }

    #[test]
    fn intersects_source_and_request_without_joining_max_speech_splits() {
        let mut request = request();
        request.backend_params.offset_ms = Some(1_500);
        request.backend_params.duration_ms = Some(8_500);
        let selected = selected_regions(
            &request,
            &[(0.0, 2.0), (4.0, 8.0), (8.0, 11.0), (14.0, 15.0)],
            Some(9.5),
        )
        .unwrap();
        assert_eq!(
            selected,
            [
                SpeechRegion {
                    start_ms: 1_500,
                    end_ms: 2_000
                },
                SpeechRegion {
                    start_ms: 4_000,
                    end_ms: 8_000
                },
                SpeechRegion {
                    start_ms: 8_000,
                    end_ms: 9_500
                },
            ]
        );
    }

    #[test]
    fn empty_intersection_never_dispatches_zero_duration_as_unbounded() {
        let mut request = request();
        request.backend_params.offset_ms = Some(5_000);
        request.backend_params.duration_ms = Some(1_000);
        let selected = selected_regions(&request, &[(1.0, 2.0)], Some(10.0)).unwrap();
        let result = execute_regions_with_runner(
            &request,
            request.backend,
            &selected,
            None,
            None,
            false,
            |_, _| panic!("an empty speech intersection must not invoke ASR"),
        )
        .unwrap();
        assert!(result.segments.is_empty());
        assert!(result.transcript.is_empty());
        assert_eq!(result.raw_output["vad_no_speech_in_selected_window"], true);
        assert_eq!(result.raw_output["model_loaded"], false);
        assert!(result.raw_output.get("in_process").is_none());
    }

    #[test]
    fn zero_request_duration_keeps_existing_unbounded_meaning() {
        let mut request = request();
        request.backend_params.offset_ms = Some(1_000);
        request.backend_params.duration_ms = Some(0);
        assert_eq!(
            selected_regions(&request, &[(2.0, 3.0)], Some(10.0)).unwrap(),
            [SpeechRegion {
                start_ms: 2_000,
                end_ms: 3_000
            },]
        );
    }

    #[test]
    fn rejects_invalid_detector_intervals_before_asr() {
        for bad in [
            vec![(f64::NAN, 2.0)],
            vec![(0.0, f64::INFINITY)],
            vec![(-1.0, 2.0)],
            vec![(1.0, 1.0)],
            vec![(2.0, 1.0)],
            vec![(1.0, 3.0), (2.0, 4.0)],
            vec![(5.0, 6.0), (1.0, 2.0)],
        ] {
            assert!(matches!(
                selected_regions(&request(), &bad, Some(10.0)),
                Err(FwError::ContractViolation(_))
            ));
        }
        assert!(selected_regions(&request(), &[(0.0, 1.0)], Some(f64::NAN)).is_err());
    }

    #[test]
    fn dispatches_absolute_windows_once_in_order_and_pins_detected_language() {
        let mut request = request();
        request.backend = BackendKind::Auto;
        let mut calls = Vec::new();
        let merged = execute_regions_with_runner(
            &request,
            BackendKind::WhisperCpp,
            &regions(),
            None,
            None,
            false,
            |region_request, _| {
                calls.push((
                    region_request.backend,
                    region_request.backend_params.offset_ms,
                    region_request.backend_params.duration_ms,
                    region_request.language.clone(),
                ));
                Ok(result(region_request, "speech"))
            },
        )
        .unwrap();
        assert_eq!(
            calls,
            [
                (BackendKind::WhisperCpp, Some(1_000), Some(2_000), None),
                (
                    BackendKind::WhisperCpp,
                    Some(6_000),
                    Some(2_000),
                    Some("en".to_owned())
                ),
            ]
        );
        assert_eq!(merged.transcript, "speech speech");
        assert_eq!(merged.segments[0].start_sec, Some(1.0));
        assert_eq!(merged.segments[1].start_sec, Some(6.0));
        assert_eq!(merged.language.as_deref(), Some("en"));
        assert_eq!(
            merged.raw_output["vad_speech_regions"]["decoded_regions"],
            2
        );
    }

    #[test]
    fn english_only_model_used_language_overrides_the_requested_hint() {
        let mut request = request();
        request.model = Some("tiny.en".to_owned());
        request.language = Some("fr".to_owned());
        let output = execute_regions_with_runner(
            &request,
            request.backend,
            &regions(),
            None,
            None,
            false,
            |req, _| {
                // Native English-only models return their used language,
                // even when a valid non-English language was requested.
                assert_eq!(req.language.as_deref(), Some("fr"));
                let mut output = result(req, "English speech");
                output.raw_output["model"] = json!("tiny.en");
                Ok(output)
            },
        )
        .expect("the native model's used language is authoritative");
        assert_eq!(output.language.as_deref(), Some("en"));
        assert_eq!(output.segments.len(), 2);
    }

    #[test]
    fn silence_language_hints_neither_pin_auto_detection_nor_override_inference() {
        for explicit_language in [None, Some("fr".to_owned())] {
            for silence_first in [false, true] {
                let mut request = request();
                request.language.clone_from(&explicit_language);
                let intervals = [
                    regions()[0],
                    regions()[1],
                    SpeechRegion {
                        start_ms: 10_000,
                        end_ms: 12_000,
                    },
                ];
                let mut seen_languages = Vec::new();
                let output = execute_regions_with_runner(
                    &request,
                    request.backend,
                    &intervals,
                    None,
                    None,
                    false,
                    |req, _| {
                        let index = seen_languages.len();
                        seen_languages.push(req.language.clone());
                        let mut output = result(req, "speech");
                        if index == usize::from(!silence_first) {
                            output.transcript.clear();
                            output.segments.clear();
                            output.language = Some("fr".to_owned());
                            output.raw_output["model_loaded"] = json!(false);
                            output.raw_output["silence"] = json!(true);
                        }
                        Ok(output)
                    },
                )
                .expect("non-inference language hints cannot conflict with actual model output");
                assert_eq!(output.language.as_deref(), Some("en"));
                assert_eq!(output.segments.len(), 2);
                assert_eq!(seen_languages[0], explicit_language);
                if explicit_language.is_none() {
                    assert_eq!(seen_languages[1], (!silence_first).then(|| "en".to_owned()));
                    assert_eq!(seen_languages[2].as_deref(), Some("en"));
                }
            }
        }
    }

    #[test]
    fn model_loaded_without_a_language_decision_cannot_pin_later_region_prompts() {
        let mut request = request();
        request.language = Some("auto".to_owned());
        let mut seen = Vec::new();
        let output = execute_regions_with_runner(
            &request,
            request.backend,
            &regions(),
            None,
            None,
            false,
            |req, _| {
                seen.push(req.language.clone());
                let mut result = result(req, "speech");
                if seen.len() == 1 {
                    result.transcript.clear();
                    result.segments.clear();
                    result.language = Some("fr".into());
                    result.raw_output["model_loaded"] = json!(true);
                    result.raw_output["language_from_inference"] = json!(false);
                }
                Ok(result)
            },
        )
        .expect("an empty model-loaded excerpt must not override speech");
        assert_eq!(seen, [Some("auto".to_owned()), Some("auto".to_owned())]);
        assert_eq!(output.language.as_deref(), Some("en"));
    }

    #[test]
    fn requests_without_any_inference_keep_the_existing_language_hint() {
        let mut request = request();
        request.language = Some("fr".to_owned());
        let empty = execute_regions_with_runner(
            &request,
            request.backend,
            &[],
            None,
            None,
            false,
            |_, _| panic!("empty selection"),
        )
        .unwrap();
        assert_eq!(empty.language.as_deref(), Some("fr"));
        let silent = execute_regions_with_runner(
            &request,
            request.backend,
            &regions(),
            None,
            None,
            false,
            |req, _| {
                let mut output = result(req, "");
                output.segments.clear();
                output.language.clone_from(&req.language);
                output.raw_output["model_loaded"] = json!(false);
                output.raw_output["silence"] = json!(true);
                Ok(output)
            },
        )
        .unwrap();
        assert_eq!(silent.language.as_deref(), Some("fr"));
    }

    #[test]
    fn merges_actual_word_projection_regrouping_and_recovery_metadata() {
        let mut request = request();
        request.backend_params.tiny_diarize = true;
        let merged = execute_regions_with_runner(
            &request,
            request.backend,
            &regions(),
            None,
            None,
            false,
            |region_request, _| {
                let mut result = projected_result(region_request);
                let offset = region_request.backend_params.offset_ms.unwrap();
                let dropped = crate::native_engine::decode::DroppedWindow {
                    start_sec: offset as f64 / 1_000.0 + 1.5,
                    end_sec: offset as f64 / 1_000.0 + 3.0,
                    reason: "window_closed_no_timestamp",
                    no_speech_prob: 0.1,
                    avg_logprob: -1.0,
                    retried: true,
                };
                result.raw_output.as_object_mut().unwrap().extend(
                    super::super::native_decode_recovery_fields(&[dropped], 1, 2),
                );
                super::super::annotate_native_tiny_diarize(
                    region_request,
                    &mut result.raw_output,
                    &[offset + 500],
                );
                result.raw_output["encoder_execution"] = json!([{
                    "route": "cpu", "precision": {"matmul": "f32"},
                    "precision_source": "fixture", "encoder_calls": 2,
                }]);
                result
                    .artifact_paths
                    .push(format!("artifact-{offset}.json"));
                Ok(result)
            },
        )
        .unwrap();
        let raw = &merged.raw_output;
        assert_eq!(merged.segments.len(), 4);
        assert_eq!(merged.segments[2].start_sec, Some(6.1));
        assert_eq!(raw["in_process"], true);
        assert_eq!(raw["implementation"], "real-inference");
        assert_eq!(raw["projection_timeline"]["word_aligned_safe"], true);
        assert_eq!(raw["projection_timeline"]["input_engine_segments"], 2);
        assert_eq!(raw["projection_timeline"]["decoder_word_units"], 4);
        assert_eq!(raw["projection_timeline"]["output_segments"], 4);
        let plan: DiarizationWordUnitPlan =
            serde_json::from_value(raw[DIARIZATION_WORD_UNITS_KEY].clone()).unwrap();
        assert_eq!(plan.units, 4);
        assert_eq!(
            (plan.segments[1].unit_start, plan.segments[1].unit_end),
            (2, 4)
        );
        let regrouped = plan
            .regroup(&merged.segments)
            .expect("whole-source regroup plan");
        assert_eq!(regrouped.len(), 2);
        assert_eq!(regrouped[1].text, "hello world");
        assert_eq!(regrouped[1].start_sec, Some(6.0));
        assert_eq!(raw["dropped_windows"][0]["start_sec"], 2.5);
        assert_eq!(raw["dropped_windows"][0]["end_sec"], 3.0);
        assert_eq!(raw["dropped_windows"][1]["start_sec"], 7.5);
        assert_eq!(raw["decode_work"]["prompt_reset_retries"], 2);
        assert_eq!(raw["decode_work"]["temperature_fallback_retries"], 4);
        assert_eq!(raw["tiny_diarize"]["boundaries_ms"], json!([1_500, 6_500]));
        assert_eq!(raw["encoder_execution"][0]["encoder_calls"], 4);
        assert_eq!(raw["encoder_route"], "cpu");
        assert_eq!(raw["windows"][1]["window_offset_sec"], 6.0);
        assert_eq!(
            merged.artifact_paths,
            ["artifact-1000.json", "artifact-6000.json"]
        );
    }

    #[test]
    fn mixed_projection_preserves_text_without_claiming_complete_word_alignment() {
        for dtw_first in [false, true] {
            let request = request();
            let mut call = 0;
            let merged = execute_regions_with_runner(
                &request,
                request.backend,
                &regions(),
                None,
                None,
                false,
                |req, _| {
                    let use_dtw = (call == 0) == dtw_first;
                    call += 1;
                    Ok(if use_dtw {
                        projected_result(req)
                    } else {
                        result(req, "plain segment")
                    })
                },
            )
            .unwrap();
            assert_eq!(
                merged.raw_output["projection_timeline"]["word_aligned_safe"],
                false
            );
            assert_eq!(
                merged.raw_output["projection_timeline"]["output_segments"],
                3
            );
            assert_eq!(merged.raw_output["word_timestamps"], "mixed");
            let plan: DiarizationWordUnitPlan =
                serde_json::from_value(merged.raw_output[DIARIZATION_WORD_UNITS_KEY].clone())
                    .unwrap();
            let regrouped = plan.regroup(&merged.segments).unwrap();
            assert_eq!(regrouped.len(), 2);
            assert_eq!(regrouped[usize::from(dtw_first)].text, "plain segment");
        }
    }

    #[test]
    fn rejects_backend_model_and_window_identity_drift() {
        for field in [
            "backend",
            "engine",
            "model_version_tag",
            "audio_window",
            "timestamp",
            "language",
        ] {
            let request = request();
            let mut calls = 0;
            let failure = execute_regions_with_runner(
                &request,
                request.backend,
                &regions(),
                None,
                None,
                false,
                |req, _| {
                    let mut output = result(req, "speech");
                    calls += 1;
                    if calls == 2 {
                        match field {
                            "backend" => output.backend = BackendKind::InsanelyFast,
                            "engine" => output.raw_output["engine"] = json!("external-whisper"),
                            "model_version_tag" => {
                                output.raw_output["model_version_tag"] = json!("different-weights");
                            }
                            "audio_window" => {
                                output.raw_output["audio_window"]["offset_ms"] = json!(0);
                            }
                            "timestamp" => output.segments[0].start_sec = Some(0.0),
                            "language" => output.language = Some("fr".to_owned()),
                            _ => unreachable!(),
                        }
                    }
                    Ok(output)
                },
            )
            .unwrap_err();
            assert!(
                matches!(failure, FwError::ContractViolation(_)),
                "{field}: {failure}"
            );
        }
    }

    #[test]
    fn failed_later_region_retracts_the_entire_published_prefix() {
        let request = request();
        let events = Mutex::new(Vec::new());
        let observer = |event| events.lock().unwrap().push(event);
        let mut calls = 0;
        let failed = super::super::observe_backend_attempt(
            request.backend,
            BackendImplementation::Native,
            Some(&observer),
            |emit| {
                execute_regions_with_runner(
                    &request,
                    request.backend,
                    &regions(),
                    None,
                    emit,
                    false,
                    |req, preview| {
                        calls += 1;
                        let output = result(req, "accepted prefix");
                        let output = publish_fixture(output, preview)?;
                        assert_eq!(events.lock().unwrap().len(), calls);
                        if calls == 2 {
                            return Err(FwError::Cancelled("caller cancelled".to_owned()));
                        }
                        Ok(output)
                    },
                )
            },
        )
        .unwrap_err();
        assert!(matches!(failed, FwError::Cancelled(_)));
        let events = events.into_inner().unwrap();
        assert!(matches!(
            &events[0],
            super::super::BackendStreamEvent::Segment {
                segment_index: 0,
                ..
            }
        ));
        assert!(matches!(
            &events[2],
            super::super::BackendStreamEvent::Reset {
                discarded_segments: 2,
                ..
            }
        ));
        assert_eq!(events.len(), 3);
    }

    #[test]
    fn successful_regions_publish_one_monotonic_segment_sequence() {
        let request = request();
        let events = Mutex::new(Vec::new());
        let observer = |event| events.lock().unwrap().push(event);
        super::super::observe_backend_attempt(
            request.backend,
            BackendImplementation::Native,
            Some(&observer),
            |emit| {
                execute_regions_with_runner(
                    &request,
                    request.backend,
                    &regions(),
                    None,
                    emit,
                    false,
                    |req, preview| publish_fixture(projected_result(req), preview),
                )
            },
        )
        .unwrap();
        let events = events.into_inner().unwrap();
        assert_eq!(events.len(), 4);
        for (expected, event) in events.into_iter().enumerate() {
            match event {
                super::super::BackendStreamEvent::Segment { segment_index, .. } => {
                    assert_eq!(segment_index, expected);
                }
                super::super::BackendStreamEvent::Reset { .. } => {
                    panic!("successful regions cannot reset predecessors")
                }
            }
        }
    }

    #[test]
    fn out_of_region_preview_is_suppressed_and_retracts_the_valid_prefix() {
        let request = request();
        let events = Mutex::new(Vec::new());
        let observer = |event| events.lock().unwrap().push(event);
        let failure = super::super::observe_backend_attempt(
            request.backend,
            BackendImplementation::Native,
            Some(&observer),
            |emit| {
                execute_regions_with_runner(
                    &request,
                    request.backend,
                    &regions()[..1],
                    None,
                    emit,
                    false,
                    |req, preview| {
                        let output = result(req, "visible");
                        let send = preview.expect("incremental sink");
                        let valid = output.segments[0].clone();
                        send(valid.clone());
                        let mut invalid = valid.clone();
                        invalid.start_sec = Some(0.0);
                        send(invalid);
                        send(valid);
                        // A later, valid completed report cannot legitimize
                        // malformed previews or resume their publication.
                        Ok(output)
                    },
                )
            },
        )
        .unwrap_err();
        assert!(matches!(failure, FwError::ContractViolation(_)));
        let events = events.into_inner().unwrap();
        assert!(matches!(
            &events[..],
            [
                super::super::BackendStreamEvent::Segment {
                    segment_index: 0,
                    ..
                },
                super::super::BackendStreamEvent::Reset {
                    discarded_segments: 1,
                    ..
                },
            ]
        ));
    }

    #[test]
    fn language_only_uses_first_selected_voiced_region() {
        let mut request = request();
        request.backend_params.detect_language_only = true;
        request.language = Some("fr".to_owned());
        let mut calls = 0;
        let merged = execute_regions_with_runner(
            &request,
            request.backend,
            &regions(),
            None,
            None,
            false,
            |req, _| {
                calls += 1;
                let mut output = result(req, "");
                output.segments.clear();
                output
                    .raw_output
                    .as_object_mut()
                    .unwrap()
                    .remove("audio_window");
                output.raw_output["detect_language_only"] = json!(true);
                output.raw_output["language_probabilities"] =
                    json!([{"language": "en", "probability": 0.9}]);
                Ok(output)
            },
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert!(merged.transcript.is_empty());
        assert_eq!(merged.language.as_deref(), Some("en"));
        assert_eq!(
            merged.raw_output["vad_speech_regions"]["selected_regions"],
            2
        );
        assert_eq!(
            merged.raw_output["vad_speech_regions"]["decoded_regions"],
            1
        );
        assert_eq!(
            merged.raw_output["language_probabilities"][0]["probability"],
            0.9
        );
    }

    #[test]
    fn expired_shared_token_does_not_start_a_region() {
        let request = request();
        let token = CancellationToken::already_expired();
        let failed = execute_regions_with_runner(
            &request,
            request.backend,
            &regions(),
            Some(&token),
            None,
            false,
            |_, _| panic!("expired shared request budget cannot start inference"),
        )
        .unwrap_err();
        assert!(matches!(failed, FwError::Cancelled(_)));
    }

    #[test]
    fn deadline_after_inference_withdraws_previews_without_resetting_the_budget() {
        let request = request();
        let events = Mutex::new(Vec::new());
        let observer = |event| events.lock().unwrap().push(event);
        let token = CancellationToken::unbounded()
            .with_stage_timeout("backend", Duration::from_millis(500));
        let failed = observe_native_execution(
            request.backend,
            Duration::from_secs(5),
            &token,
            Some(&observer),
            |token, emit| {
                let completed = execute_regions_with_runner(
                    &request,
                    request.backend,
                    &regions()[..1],
                    Some(token),
                    emit,
                    false,
                    |req, preview| publish_fixture(result(req, "completed inference"), preview),
                )?;
                // Inference succeeded and published. Simulate outcome
                // recording waiting behind a router lock until the original
                // deadline expires; it still returns a successful value.
                while token.checkpoint().is_ok() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Ok(BackendExecution {
                    result: completed,
                    runtime: super::super::native_runtime_metadata(request.backend),
                    implementation: BackendImplementation::Native,
                    execution_mode: "native_only".to_owned(),
                    rollout_stage: "sole".to_owned(),
                    native_fallback_error: None,
                })
            },
        )
        .unwrap_err();
        assert!(matches!(
            failed,
            FwError::StageTimeout { budget_ms: 500, .. }
        ));
        let events = events.into_inner().unwrap();
        assert_eq!(events.len(), 2);
        assert!(matches!(
            &events[0],
            super::super::BackendStreamEvent::Segment {
                segment_index: 0,
                ..
            }
        ));
        assert!(matches!(
            &events[1],
            super::super::BackendStreamEvent::Reset {
                discarded_segments: 1,
                ..
            }
        ));
    }

    #[test]
    fn native_runner_rejects_unconsumed_vad_and_accepts_pipeline_cleared_controls() {
        let mut request = request();
        request.backend_params.vad = Some(crate::model::VadParams {
            model_path: Some(PathBuf::from("silero_vad.safetensors")),
            threshold: Some(0.7),
            ..crate::model::VadParams::default()
        });
        assert!(matches!(
            super::super::validate_native_vad_consumed(&request),
            Err(FwError::InvalidRequest(_))
        ));
        request.backend_params.vad = None;
        super::super::validate_native_vad_consumed(&request)
            .expect("the pipeline consumed the detector controls");
    }

    #[test]
    fn legacy_vad_delegation_requires_explicit_external_whisper_cpp() {
        use NativeExecutionMode::{BridgeOnly, NativeOnly, NativePreferred};

        for (kind, mode, model, delegated) in [
            (BackendKind::WhisperCpp, BridgeOnly, None, true),
            (
                BackendKind::WhisperCpp,
                BridgeOnly,
                Some("ggml-silero.bin"),
                true,
            ),
            (
                BackendKind::WhisperCpp,
                BridgeOnly,
                Some("silero.safetensors"),
                false,
            ),
            (
                BackendKind::WhisperCpp,
                BridgeOnly,
                Some("SILERO.SAFETENSORS"),
                false,
            ),
            (
                BackendKind::WhisperCpp,
                NativeOnly,
                Some("ggml-silero.bin"),
                false,
            ),
            (
                BackendKind::WhisperCpp,
                NativePreferred,
                Some("ggml-silero.bin"),
                false,
            ),
            (
                BackendKind::Auto,
                BridgeOnly,
                Some("ggml-silero.bin"),
                false,
            ),
            (
                BackendKind::InsanelyFast,
                BridgeOnly,
                Some("ggml-silero.bin"),
                false,
            ),
            (
                BackendKind::WhisperDiarization,
                BridgeOnly,
                Some("ggml-silero.bin"),
                false,
            ),
            (
                BackendKind::NativeListen,
                BridgeOnly,
                Some("ggml-silero.bin"),
                false,
            ),
        ] {
            let mut request = request();
            request.backend = kind;
            request.backend_params.vad = Some(crate::model::VadParams {
                model_path: model.map(PathBuf::from),
                threshold: Some(0.7),
                ..crate::model::VadParams::default()
            });
            assert_eq!(
                super::super::delegates_vad_to_whisper_cpp_in_mode(&request, mode),
                delegated,
                "backend={kind:?}, mode={mode:?}, model={model:?}",
            );
        }
    }

    #[test]
    fn diarization_language_detection_needs_no_speaker_stage_or_requested_language() {
        let mut request = request();
        request.backend = BackendKind::WhisperDiarization;
        request.language = Some("fr".to_owned());
        request.backend_params.detect_language_only = true;
        let output = execute_regions_with_runner(
            &request,
            request.backend,
            &regions(),
            None,
            None,
            false,
            |req, _| {
                let mut output = result(req, "");
                output.segments.clear();
                output.raw_output["engine"] = json!("whisper-diarization-native");
                output.raw_output["detect_language_only"] = json!(true);
                Ok(output)
            },
        )
        .unwrap();
        assert_eq!(output.language.as_deref(), Some("en"));
        assert!(output.segments.is_empty());
    }

    #[test]
    fn legacy_diarization_adapter_requires_whole_source_speaker_assignment() {
        let mut request = request();
        request.backend = BackendKind::WhisperDiarization;
        let failure = execute_regions_with_runner(
            &request,
            request.backend,
            &regions(),
            None,
            None,
            true,
            |_, _| panic!("region-local speaker IDs must not escape as final identities"),
        )
        .unwrap_err();
        assert!(matches!(failure, FwError::Unsupported(_)));
        request.diarize = true;
        let no_stage = execute_regions_with_runner(
            &request,
            request.backend,
            &regions(),
            None,
            None,
            false,
            |_, _| panic!("the flag alone does not prove a custom pipeline has a Diarize stage"),
        )
        .unwrap_err();
        assert!(matches!(no_stage, FwError::Unsupported(_)));
        let previews = Mutex::new(Vec::new());
        let merged = execute_regions_with_runner(
            &request,
            request.backend,
            &regions(),
            None,
            Some(&|segment| previews.lock().unwrap().push(segment)),
            true,
            |req, preview| {
                let mut output = result(req, "speech");
                output.raw_output["engine"] = json!("whisper-diarization-native");
                output.raw_output["diarizer"] = json!("text-temporal-heuristic");
                output.segments[0].speaker = Some("SPEAKER_0".to_owned());
                publish_fixture(output, preview)
            },
        )
        .unwrap();
        let previews = previews.into_inner().unwrap();
        assert_eq!(previews.len(), 2);
        assert!(previews.iter().all(|segment| segment.speaker.is_none()));
        assert!(
            merged
                .segments
                .iter()
                .all(|segment| segment.speaker.is_none())
        );
        assert_eq!(
            merged.raw_output["vad_speech_regions"]["provisional_region_speakers_discarded"],
            true
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn write_wav(path: &Path, sample: i16) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for _ in 0..16_000 {
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn expected_vad_hash_is_checked_before_any_region_runs() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("source.wav");
        write_wav(&path, 10);
        let failed = with_verified_source(&path, Some("wrong-vad-hash"), None, || {
            panic!("a changed source cannot enter ASR")
        })
        .unwrap_err();
        assert!(matches!(failed, FwError::ContractViolation(_)));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn changed_source_path_retracts_decoded_prefix_even_with_original_descriptor_alive() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("source.wav");
        let replacement = directory.path().join("replacement.wav");
        write_wav(&path, 10);
        write_wav(&replacement, 20);
        let (_, expected_hash) =
            crate::audio::NativePcmSource::open_with_hash(&path, &|| Ok(())).unwrap();
        let request = request();
        let events = Mutex::new(Vec::new());
        let observer = |event| events.lock().unwrap().push(event);
        let failed = super::super::observe_backend_attempt(
            request.backend,
            BackendImplementation::Native,
            Some(&observer),
            |emit| {
                with_verified_source(&path, Some(&expected_hash), None, || {
                    let output = execute_regions_with_runner(
                        &request,
                        request.backend,
                        &regions()[..1],
                        None,
                        emit,
                        false,
                        |req, preview| publish_fixture(result(req, "provisional"), preview),
                    )?;
                    std::fs::rename(&replacement, &path)?;
                    Ok(output)
                })
            },
        )
        .unwrap_err();
        assert!(matches!(failed, FwError::ContractViolation(_)));
        let events = events.into_inner().unwrap();
        assert!(matches!(
            &events[1],
            super::super::BackendStreamEvent::Reset {
                discarded_segments: 1,
                ..
            }
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn unchanged_source_records_the_exact_vad_container_hash() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("source.wav");
        write_wav(&path, 10);
        let (_, expected_hash) =
            crate::audio::NativePcmSource::open_with_hash(&path, &|| Ok(())).unwrap();
        let request = request();
        let output = with_verified_source(&path, Some(&expected_hash), None, || {
            execute_regions_with_runner(
                &request,
                request.backend,
                &[],
                None,
                None,
                false,
                |_, _| panic!("no speech"),
            )
        })
        .unwrap();
        assert_eq!(
            output.raw_output["vad_speech_regions"]["normalized_input_sha256"],
            expected_hash
        );
    }
}
