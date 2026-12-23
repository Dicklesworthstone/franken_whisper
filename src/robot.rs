use std::path::Path;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::error::{FwError, FwResult};
use crate::model::{
    AccelerationReport, BackendDiscoveryEntry, BackendKind, BackendsReport, DiarizationReport,
    RunEvent, RunReport, TranscriptionResult, TranscriptionSegment,
};

// 1.0.0 -> 1.1.0 (bd-rt-events-ghdx): additive minor bump introducing the
// real-time listen session event family (listen.session_start,
// speech_started, transcript.delta, utterance_end, listen.warning,
// listen.session_stats). Later 1.1.0 additions include the default-off
// listen.controller evidence event, the youtube.* ingestion family, device
// discovery, and the routing-history terminal. No existing field was renamed
// or removed; 1.0.0 consumers that ignore unknown fields/events are unaffected.
pub const ROBOT_SCHEMA_VERSION: &str = "1.1.0";

pub const STAGE_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "stage",
    "code",
    "message",
    "payload",
];
pub const RUN_ERROR_REQUIRED_FIELDS: &[&str] = &["event", "schema_version", "code", "message"];
pub const RUN_START_REQUIRED_FIELDS: &[&str] = &["event", "schema_version", "request"];
pub const RUN_COMPLETE_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "trace_id",
    "started_at",
    "finished_at",
    "backend",
    "language",
    "transcript",
    "segments",
    "acceleration",
    "diarization",
    "warnings",
    "evidence",
];
pub const BACKENDS_DISCOVERY_REQUIRED_FIELDS: &[&str] = &["event", "schema_version", "backends"];
pub const ROUTING_DECISION_REQUIRED_FIELDS: &[&str] =
    &["event", "schema_version", "run_id", "ts", "code"];
pub const ROUTING_HISTORY_COMPLETE_REQUIRED_FIELDS: &[&str] =
    &["event", "schema_version", "records"];
pub const LISTEN_DEVICE_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "name",
    "default",
    "default_sample_rate_hz",
    "default_channels",
    "backend",
];

pub const YOUTUBE_RUN_START_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "output_dir",
    "n_urls",
    "batch_file",
    "concurrency",
    "batch_size",
    "backend",
    "model",
    "language",
    "diarize",
    "keep_audio",
    "retry_failed",
    "abort_on_error",
];
pub const YOUTUBE_DISCOVERED_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "id",
    "title",
    "url",
];
pub const YOUTUBE_DOWNLOADING_REQUIRED_FIELDS: &[&str] =
    &["event", "schema_version", "run_id", "seq", "ts", "id"];
pub const YOUTUBE_DOWNLOADED_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "id",
    "audio_path",
    "bytes",
    "reused",
];
pub const YOUTUBE_TRANSCRIBING_REQUIRED_FIELDS: &[&str] =
    &["event", "schema_version", "run_id", "seq", "ts", "id"];
pub const YOUTUBE_DONE_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "id",
    "md_path",
    "json_path",
    "wall_ms",
    "rtf",
];
pub const YOUTUBE_SKIPPED_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "id",
    "reason",
];
pub const YOUTUBE_FAILED_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "id",
    "title",
    "error",
    "attempts",
];
pub const YOUTUBE_SOURCE_FAILED_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "kind",
    "input",
    "code",
    "error",
];
pub const YOUTUBE_RUN_COMPLETE_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "done",
    "skipped",
    "failed",
    "cancelled",
];

pub const TRANSCRIPT_PARTIAL_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "text",
    "start_sec",
    "end_sec",
    "confidence",
    "speaker",
];

pub const TRANSCRIPT_CONFIRM_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "window_id",
    "quality_model_id",
    "drift",
    "latency_ms",
    "ts",
];

pub const HEALTH_REPORT_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "ts",
    "backends",
    "ffmpeg",
    "database",
    "resources",
    "audio_input",
    "overall_status",
];

pub const TRANSCRIPT_RETRACT_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "retracted_seq",
    "window_id",
    "reason",
    "quality_model_id",
    "ts",
];

pub const TRANSCRIPT_CORRECT_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "correction_id",
    "replaces_seq",
    "window_id",
    "segments",
    "drift",
    "latency_ms",
    "ts",
];

/// Required fields of the live confirm lane's `transcript.confirm`
/// ([`listen_transcript_confirm_value`], `fw robot listen`): keyed by
/// `utterance_id` where the speculative-window form carries `window_id`.
pub const LISTEN_TRANSCRIPT_CONFIRM_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "utterance_id",
    "quality_model_id",
    "drift",
    "latency_ms",
];

/// Required fields of the live confirm lane's `transcript.correct`
/// ([`listen_transcript_correct_value`], `fw robot listen`): keyed by
/// `utterance_id`, with no `window_id` and no `replaces_seq`.
pub const LISTEN_TRANSCRIPT_CORRECT_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "utterance_id",
    "correction_id",
    "segments",
    "quality_model_id",
    "drift",
    "latency_ms",
];

pub const SPECULATION_STATS_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "windows_processed",
    "corrections_emitted",
    "confirmations_emitted",
    "correction_rate",
    "mean_fast_latency_ms",
    "mean_quality_latency_ms",
    "current_window_size_ms",
    "mean_drift_wer",
    "ts",
];

pub fn emit_robot_start(request_summary: serde_json::Value) -> FwResult<()> {
    emit_line(&run_start_value(request_summary))
}

pub fn emit_robot_error(message: &str, code: &str) -> FwResult<()> {
    emit_line(&run_error_value(message, code))
}

/// Build the stable robot envelope for one enumerated input device.
#[must_use]
pub fn listen_device_value(device: &crate::capture::InputDeviceInfo) -> serde_json::Value {
    json!({
        "event": "listen.device",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "name": device.name,
        "default": device.is_default,
        "default_sample_rate_hz": device.default_sample_rate_hz,
        "default_channels": device.default_channels,
        "backend": "cpal",
    })
}

/// Build the terminal summary for `fw robot routing-history`.
#[must_use]
pub fn routing_history_complete_value(records: usize) -> serde_json::Value {
    json!({
        "event": "routing_history.complete",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "records": records,
    })
}

/// Emit a `run_error` event directly from an [`FwError`], using its
/// [`error_code()`](FwError::error_code) as the machine-readable code.
pub fn emit_robot_error_from_fw(error: &FwError) -> FwResult<()> {
    emit_line(&run_error_value_from_fw(error))
}

/// A failed run stays an error even when completed ASR text can be recovered.
/// The optional snapshot explicitly identifies its incomplete status and the
/// last completed stage; it is never presented as a successful run report.
#[must_use]
pub fn run_error_value_from_fw(error: &FwError) -> Value {
    let mut value = run_error_value(&error.to_string(), error.error_code());
    if let Some(recovery) = error.recovery() {
        value["run_id"] = json!(recovery.run_id);
        value["recovery"] = json!(recovery);
    }
    if let Some(artifacts) = error.recovery_artifacts() {
        value["recovery_artifacts"] = json!(artifacts);
    }
    value
}

pub fn emit_robot_stage(run_id: &str, event: &RunEvent) -> FwResult<()> {
    emit_line(&BorrowedStage::new(run_id, event))
}

pub fn emit_robot_complete(report: &RunReport) -> FwResult<()> {
    emit_line(&BorrowedComplete::new(report))
}

pub fn emit_robot_report(report: &RunReport) -> FwResult<()> {
    for event in &report.events {
        emit_robot_stage(&report.run_id, event)?;
    }
    emit_robot_complete(report)
}

/// Emit the human-facing pretty JSON report while transferring its owned
/// payloads into the temporary JSON DOM instead of cloning the complete report.
pub fn emit_pretty_run_report(report: RunReport) -> FwResult<()> {
    let value = owned_run_report_value(report)?;
    emit_pretty_value(&value)
}

// ---------------------------------------------------------------------------
// Batch mode (bd-batch-transcribe-rraf)
// ---------------------------------------------------------------------------

/// Schema id of each `fw transcribe --json` batch record.
pub const BATCH_RESULT_SCHEMA_VERSION: &str = "franken-whisper-batch-result-v1";
pub const BATCH_RESULT_REQUIRED_FIELDS: &[&str] =
    &["schema_version", "index", "total", "input", "status"];
pub const BATCH_COMPLETE_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "total",
    "succeeded",
    "failed",
    "skipped",
    "status",
];

/// One input's position in a batch. Robot `run_start`, `run_complete` and
/// `run_error` events carry it as `batch`; `fw transcribe --json` batch
/// records carry its fields at top level.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BatchItem {
    /// Zero-based position in input order.
    pub index: usize,
    /// Number of inputs in the batch.
    pub total: usize,
    /// The input path as given; a non-UTF-8 path is converted lossily (bytes
    /// that are not UTF-8 become U+FFFD), so match records by `index`.
    pub input: String,
}

impl BatchItem {
    #[must_use]
    pub fn new(index: usize, total: usize, input: &Path) -> Self {
        Self {
            index,
            total,
            input: input.to_string_lossy().into_owned(),
        }
    }
}

/// How a batch ended, as reported by `batch.complete`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchTally {
    pub total: usize,
    pub succeeded: usize,
    pub failed: usize,
    /// Ctrl+C interrupted the batch, so the process exits 130. The input it
    /// interrupted is counted in `failed` (its own error is `FW-CANCELLED`);
    /// the inputs it kept from starting are `skipped`. Set even when the
    /// interrupted input was the last one and nothing was skipped.
    pub interrupted: bool,
}

impl BatchTally {
    /// Inputs never attempted (an interrupted batch stops early).
    #[must_use]
    pub const fn skipped(&self) -> usize {
        self.total
            .saturating_sub(self.succeeded)
            .saturating_sub(self.failed)
    }

    /// Whether the batch was interrupted: flagged, or stopped before
    /// attempting every input.
    const fn cancelled(&self) -> bool {
        self.interrupted || self.skipped() > 0
    }

    /// `ok` when every input succeeded, `cancelled` when Ctrl+C interrupted
    /// the batch (whether or not inputs were left unattempted),
    /// `incomplete` when an input failed.
    #[must_use]
    pub const fn status(&self) -> &'static str {
        if self.cancelled() {
            "cancelled"
        } else if self.failed > 0 {
            "incomplete"
        } else {
            "ok"
        }
    }

    /// The batch's process outcome: [`FwError::Cancelled`] when it was
    /// interrupted (exit 130), [`FwError::BatchIncomplete`] when an input
    /// failed (exit 1). `batch.complete` reports the same error's code, so
    /// its `status` and `code` always agree with the exit status.
    ///
    /// # Errors
    ///
    /// As described above; `Ok(())` only when every input succeeded.
    pub fn outcome(&self) -> FwResult<()> {
        if self.cancelled() {
            return Err(FwError::Cancelled(
                "batch interrupted before every input finished".to_owned(),
            ));
        }
        if self.failed > 0 {
            return Err(FwError::BatchIncomplete {
                failed: self.failed,
                total: self.total,
            });
        }
        Ok(())
    }
}

/// The `fw transcribe --json` batch record for a successful input. `report`
/// is the exact object a single-input `fw transcribe --json` prints.
pub fn batch_result_value(item: &BatchItem, report: RunReport) -> FwResult<Value> {
    Ok(json!({
        "schema_version": BATCH_RESULT_SCHEMA_VERSION,
        "index": item.index,
        "total": item.total,
        "input": item.input,
        "status": "ok",
        "report": owned_run_report_value(report)?,
    }))
}

/// The `fw transcribe --json` batch record for a failed input.
#[must_use]
pub fn batch_error_value(item: &BatchItem, error: &FwError) -> Value {
    let mut value = json!({
        "schema_version": BATCH_RESULT_SCHEMA_VERSION,
        "index": item.index,
        "total": item.total,
        "input": item.input,
        "status": "error",
        "error": {
            "code": error.error_code(),
            "message": error.to_string(),
        },
    });
    if let Some(recovery) = error.recovery() {
        value["recovery"] = json!(recovery);
    }
    if let Some(artifacts) = error.recovery_artifacts() {
        value["recovery_artifacts"] = json!(artifacts);
    }
    value
}

/// Emit one compact `fw transcribe --json` batch record line.
pub fn emit_batch_record(value: &Value) -> FwResult<()> {
    emit_line(value)
}

/// The robot `batch.complete` terminal event. A batch that did not fully
/// succeed also carries `code`, the FW-* code of its process outcome
/// ([`BatchTally::outcome`]), so `FW-BATCH-INCOMPLETE` is observable on the
/// stream instead of only through the exit status.
#[must_use]
pub fn batch_complete_value(tally: &BatchTally) -> Value {
    let mut value = json!({
        "event": "batch.complete",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "total": tally.total,
        "succeeded": tally.succeeded,
        "failed": tally.failed,
        "skipped": tally.skipped(),
        "status": tally.status(),
    });
    if let Err(error) = tally.outcome() {
        value["code"] = Value::from(error.error_code());
    }
    value
}

/// Emit `run_start` for one batch input.
pub fn emit_robot_batch_start(request_summary: Value, item: &BatchItem) -> FwResult<()> {
    let mut value = run_start_value(request_summary);
    value["batch"] = serde_json::to_value(item)?;
    emit_line(&value)
}

/// Emit `run_complete` for one batch input.
pub fn emit_robot_batch_complete(report: &RunReport, item: &BatchItem) -> FwResult<()> {
    let mut complete = BorrowedComplete::new(report);
    complete.batch = Some(item);
    emit_line(&complete)
}

/// A checkpoint hit has the normal completed-result shape and explicitly
/// reports that it reused an earlier run instead of performing inference.
pub fn emit_robot_batch_reused(report: &RunReport, item: &BatchItem) -> FwResult<()> {
    let mut complete = BorrowedComplete::new(report);
    complete.batch = Some(item);
    complete.reused = Some(true);
    emit_line(&complete)
}

/// Emit `run_error` for one batch input.
pub fn emit_robot_batch_error(error: &FwError, item: &BatchItem) -> FwResult<()> {
    let mut value = run_error_value_from_fw(error);
    value["batch"] = serde_json::to_value(item)?;
    emit_line(&value)
}

fn owned_run_report_value(report: RunReport) -> serde_json::Result<Value> {
    let acceleration_context = acceleration_context_ref_from_evidence(&report.evidence).cloned();
    let RunReport {
        run_id,
        trace_id,
        started_at_rfc3339,
        finished_at_rfc3339,
        input_path,
        normalized_wav_path,
        request,
        result,
        events,
        warnings,
        evidence,
        replay,
    } = report;

    let mut object = Map::new();
    object.insert("run_id".to_owned(), Value::String(run_id));
    object.insert("trace_id".to_owned(), Value::String(trace_id));
    object.insert(
        "started_at_rfc3339".to_owned(),
        Value::String(started_at_rfc3339),
    );
    object.insert(
        "finished_at_rfc3339".to_owned(),
        Value::String(finished_at_rfc3339),
    );
    object.insert("input_path".to_owned(), Value::String(input_path));
    object.insert(
        "normalized_wav_path".to_owned(),
        Value::String(normalized_wav_path),
    );
    object.insert("request".to_owned(), serde_json::to_value(request)?);
    object.insert(
        "result".to_owned(),
        owned_transcription_result_value(result)?,
    );
    object.insert(
        "events".to_owned(),
        Value::Array(events.into_iter().map(owned_run_event_value).collect()),
    );
    object.insert("warnings".to_owned(), owned_string_array(warnings));
    object.insert("evidence".to_owned(), Value::Array(evidence));
    object.insert("replay".to_owned(), owned_replay_value(replay));
    if let Some(context) = acceleration_context {
        object.insert("acceleration_context".to_owned(), context);
    }
    Ok(Value::Object(object))
}

fn owned_transcription_result_value(result: TranscriptionResult) -> serde_json::Result<Value> {
    let TranscriptionResult {
        backend,
        transcript,
        language,
        segments,
        acceleration,
        diarization,
        raw_output,
        artifact_paths,
    } = result;

    let mut object = Map::new();
    object.insert("backend".to_owned(), serde_json::to_value(backend)?);
    object.insert("transcript".to_owned(), Value::String(transcript));
    object.insert(
        "language".to_owned(),
        language.map_or(Value::Null, Value::String),
    );
    object.insert(
        "segments".to_owned(),
        Value::Array(
            segments
                .into_iter()
                .map(owned_transcription_segment_value)
                .collect::<serde_json::Result<Vec<_>>>()?,
        ),
    );
    object.insert(
        "acceleration".to_owned(),
        match acceleration {
            Some(report) => owned_acceleration_value(report)?,
            None => Value::Null,
        },
    );
    if let Some(diarization) = diarization {
        object.insert("diarization".to_owned(), serde_json::to_value(diarization)?);
    }
    object.insert("raw_output".to_owned(), raw_output);
    object.insert(
        "artifact_paths".to_owned(),
        owned_string_array(artifact_paths),
    );
    Ok(Value::Object(object))
}

fn owned_acceleration_value(report: AccelerationReport) -> serde_json::Result<Value> {
    let mut object = Map::new();
    object.insert("backend".to_owned(), serde_json::to_value(report.backend)?);
    object.insert("input_values".to_owned(), Value::from(report.input_values));
    object.insert(
        "normalized_confidences".to_owned(),
        Value::Bool(report.normalized_confidences),
    );
    object.insert(
        "pre_mass".to_owned(),
        serde_json::to_value(report.pre_mass)?,
    );
    object.insert(
        "post_mass".to_owned(),
        serde_json::to_value(report.post_mass)?,
    );
    object.insert("notes".to_owned(), owned_string_array(report.notes));
    if !report.raw_confidences.is_empty() {
        object.insert(
            "raw_confidences".to_owned(),
            serde_json::to_value(report.raw_confidences)?,
        );
    }
    Ok(Value::Object(object))
}

fn owned_transcription_segment_value(segment: TranscriptionSegment) -> serde_json::Result<Value> {
    let mut object = Map::new();
    object.insert(
        "start_sec".to_owned(),
        serde_json::to_value(segment.start_sec)?,
    );
    object.insert("end_sec".to_owned(), serde_json::to_value(segment.end_sec)?);
    object.insert("text".to_owned(), Value::String(segment.text));
    object.insert(
        "speaker".to_owned(),
        segment.speaker.map_or(Value::Null, Value::String),
    );
    object.insert(
        "confidence".to_owned(),
        serde_json::to_value(segment.confidence)?,
    );
    Ok(Value::Object(object))
}

fn owned_run_event_value(event: RunEvent) -> Value {
    let mut object = Map::new();
    object.insert("seq".to_owned(), Value::from(event.seq));
    object.insert("ts_rfc3339".to_owned(), Value::String(event.ts_rfc3339));
    object.insert("stage".to_owned(), Value::String(event.stage));
    object.insert("code".to_owned(), Value::String(event.code));
    object.insert("message".to_owned(), Value::String(event.message));
    object.insert("payload".to_owned(), event.payload);
    Value::Object(object)
}

fn owned_replay_value(replay: crate::model::ReplayEnvelope) -> Value {
    let mut object = Map::new();
    if let Some(value) = replay.input_content_hash {
        object.insert("input_content_hash".to_owned(), Value::String(value));
    }
    if let Some(value) = replay.backend_identity {
        object.insert("backend_identity".to_owned(), Value::String(value));
    }
    if let Some(value) = replay.backend_version {
        object.insert("backend_version".to_owned(), Value::String(value));
    }
    if let Some(value) = replay.output_payload_hash {
        object.insert("output_payload_hash".to_owned(), Value::String(value));
    }
    Value::Object(object)
}

fn owned_string_array(values: Vec<String>) -> Value {
    Value::Array(values.into_iter().map(Value::String).collect())
}

/// Build a [`BackendsReport`] by probing all registered engines.
#[must_use]
pub fn build_backends_report() -> BackendsReport {
    let engines = crate::backend::all_engines();
    let backends = engines
        .iter()
        .map(|engine| BackendDiscoveryEntry {
            name: engine.name().to_owned(),
            kind: engine.kind(),
            available: engine.is_available(),
            capabilities: engine.capabilities(),
        })
        .collect();
    BackendsReport { backends }
}

/// Construct the `backends.discovery` NDJSON event value.
#[must_use]
pub fn backends_discovery_value(report: &BackendsReport) -> serde_json::Value {
    json!({
        "event": "backends.discovery",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "backends": report.backends,
    })
}

/// Emit a single `backends.discovery` NDJSON line to stdout.
pub fn emit_robot_backends_discovery(report: &BackendsReport) -> FwResult<()> {
    emit_line(&backends_discovery_value(report))
}

/// Construct the `routing_decision` NDJSON event value for `robot routing-history`.
#[must_use]
pub fn routing_decision_value(
    run_id: &str,
    ts: &str,
    code: &str,
    payload: &Value,
) -> serde_json::Value {
    json!({
        "event": "routing_decision",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "ts": ts,
        "code": code,
        "decision_id": payload.get("decision_id"),
        "chosen_action": payload.get("chosen_action"),
        "calibration_score": payload.get("calibration_score"),
        "e_process": payload.get("e_process"),
        "fallback_active": payload.get("fallback_active"),
        "recommended_order": payload.get("recommended_order"),
        "mode": payload.get("mode"),
    })
}

/// Serialize one `routing_decision` NDJSON line without building an owned JSON
/// object for values that already live in the stored event payload.
pub fn routing_decision_line(
    run_id: &str,
    ts: &str,
    code: &str,
    payload: &Value,
) -> serde_json::Result<String> {
    serde_json::to_string(&BorrowedRoutingDecision::new(run_id, ts, code, payload))
}

// ---------------------------------------------------------------------------
// bd-20g.3: Streaming partial transcript events
// ---------------------------------------------------------------------------

/// Construct a `transcript.partial` NDJSON event value for a single segment.
#[must_use]
pub fn transcript_partial_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    segment: &TranscriptionSegment,
) -> serde_json::Value {
    json!({
        "event": "transcript.partial",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "ts": ts,
        "text": segment.text,
        "start_sec": segment.start_sec,
        "end_sec": segment.end_sec,
        "confidence": segment.confidence,
        "speaker": segment.speaker,
    })
}

/// Emit a single `transcript.partial` NDJSON line to stdout.
pub fn emit_transcript_partial(
    run_id: &str,
    seq: u64,
    ts: &str,
    segment: &TranscriptionSegment,
) -> FwResult<()> {
    emit_line(&transcript_partial_value(run_id, seq, ts, segment))
}

/// Emit `transcript.partial` events for a batch of segments, assigning
/// sequential `seq` numbers starting from `start_seq`.
pub fn emit_transcript_partials(
    run_id: &str,
    start_seq: u64,
    ts: &str,
    segments: &[TranscriptionSegment],
) -> FwResult<()> {
    for (i, segment) in segments.iter().enumerate() {
        let seq = start_seq + i as u64;
        emit_transcript_partial(run_id, seq, ts, segment)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// bd-qlt.2: Speculative cancel-correct streaming robot events
// ---------------------------------------------------------------------------

/// Construct a `transcript.confirm` NDJSON event value.
#[must_use]
pub fn transcript_confirm_value(
    run_id: &str,
    seq: u64,
    window_id: u64,
    drift: &crate::speculation::CorrectionDrift,
    quality_latency_ms: u64,
    quality_model_id: &str,
) -> serde_json::Value {
    json!({
        "event": "transcript.confirm",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "window_id": window_id,
        "quality_model_id": quality_model_id,
        "drift": {
            "wer_approx": drift.wer_approx,
            "confidence_delta": drift.confidence_delta,
            "segment_count_delta": drift.segment_count_delta,
            "text_edit_distance": drift.text_edit_distance,
        },
        "latency_ms": quality_latency_ms,
        "ts": chrono::Utc::now().to_rfc3339(),
    })
}

/// Emit a `transcript.confirm` NDJSON line to stdout.
pub fn emit_transcript_confirm(
    run_id: &str,
    seq: u64,
    window_id: u64,
    drift: &crate::speculation::CorrectionDrift,
    quality_latency_ms: u64,
    quality_model_id: &str,
) -> FwResult<()> {
    emit_line(&transcript_confirm_value(
        run_id,
        seq,
        window_id,
        drift,
        quality_latency_ms,
        quality_model_id,
    ))
}

/// Construct a `transcript.retract` NDJSON event value.
#[must_use]
pub fn transcript_retract_value(
    run_id: &str,
    retracted_seq: u64,
    window_id: u64,
    reason: &str,
    quality_model_id: &str,
) -> serde_json::Value {
    json!({
        "event": "transcript.retract",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "retracted_seq": retracted_seq,
        "window_id": window_id,
        "reason": reason,
        "quality_model_id": quality_model_id,
        "ts": chrono::Utc::now().to_rfc3339(),
    })
}

/// Emit a `transcript.retract` NDJSON line to stdout.
pub fn emit_transcript_retract(
    run_id: &str,
    retracted_seq: u64,
    window_id: u64,
    reason: &str,
    quality_model_id: &str,
) -> FwResult<()> {
    emit_line(&transcript_retract_value(
        run_id,
        retracted_seq,
        window_id,
        reason,
        quality_model_id,
    ))
}

/// Construct a `transcript.correct` NDJSON event value.
#[must_use]
pub fn transcript_correct_value(
    run_id: &str,
    correction: &crate::speculation::CorrectionEvent,
) -> serde_json::Value {
    json!({
        "event": "transcript.correct",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "correction_id": correction.correction_id,
        "replaces_seq": correction.retracted_seq,
        "window_id": correction.window_id,
        "segments": correction.corrected_segments,
        "quality_model_id": correction.quality_model_id,
        "drift": {
            "wer_approx": correction.drift.wer_approx,
            "confidence_delta": correction.drift.confidence_delta,
            "segment_count_delta": correction.drift.segment_count_delta,
            "text_edit_distance": correction.drift.text_edit_distance,
        },
        "latency_ms": correction.quality_latency_ms,
        "ts": correction.corrected_at_rfc3339,
    })
}

/// Emit a `transcript.correct` NDJSON line to stdout.
pub fn emit_transcript_correct(
    run_id: &str,
    correction: &crate::speculation::CorrectionEvent,
) -> FwResult<()> {
    emit_line(&transcript_correct_value(run_id, correction))
}

/// Construct an utterance-keyed `transcript.confirm` NDJSON event value for
/// the live confirm lane (bd-rt-confirm-lane-3okr): the background quality
/// model re-transcribed a CLOSED utterance and agreed with the fast lane
/// within tolerance. The append-only contract is untouched — committed
/// deltas are never rewritten; this verdict is advisory metadata for agents
/// that want to know the fast text was verified (and how closely a second
/// engine agreed). Distinct from the speculative-window `transcript.confirm`
/// (which carries `window_id`/`seq` bookkeeping): the listen variant keys on
/// `utterance_id` and always follows its `utterance_end`.
/// Confidence drift is null when either lane lacks measured evidence;
/// text comparison still decides confirmation or correction.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn listen_transcript_confirm_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    utterance_id: u32,
    quality_model_id: &str,
    drift_wer: f64,
    drift_confidence_delta: impl Into<Option<f64>>,
    drift_edit_distance: usize,
    latency_ms: u64,
) -> serde_json::Value {
    let drift_confidence_delta = drift_confidence_delta.into();
    json!({
        "event": "transcript.confirm",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "ts": ts,
        "utterance_id": utterance_id,
        "quality_model_id": quality_model_id,
        "drift": {
            "wer_approx": drift_wer,
            "confidence_delta": drift_confidence_delta,
            "text_edit_distance": drift_edit_distance,
        },
        "latency_ms": latency_ms,
    })
}

/// Construct an utterance-keyed `transcript.correct` NDJSON event value for
/// the live confirm lane (bd-rt-confirm-lane-3okr): the quality model's
/// re-transcription drifted beyond tolerance, so `segments` carries the
/// batch-grade version of the utterance. There is deliberately NO
/// `replaces_seq`/retraction here: the fast lane's committed deltas are
/// already published history under the append-only contract, and agents
/// choose whether the corrected text supersedes what they acted on.
/// Persistence note (bd-rt-persist-a66y interplay): stored segments prefer
/// the corrected version when one arrives before the run finalizes.
/// Confidence drift is null when either lane lacks measured evidence;
/// text comparison can still correct or recover the utterance.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn listen_transcript_correct_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    utterance_id: u32,
    correction_id: u64,
    segments: &[crate::model::TranscriptionSegment],
    quality_model_id: &str,
    drift_wer: f64,
    drift_confidence_delta: impl Into<Option<f64>>,
    drift_edit_distance: usize,
    latency_ms: u64,
) -> serde_json::Value {
    let drift_confidence_delta = drift_confidence_delta.into();
    json!({
        "event": "transcript.correct",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "ts": ts,
        "utterance_id": utterance_id,
        "correction_id": correction_id,
        "segments": segments,
        "quality_model_id": quality_model_id,
        "drift": {
            "wer_approx": drift_wer,
            "confidence_delta": drift_confidence_delta,
            "text_edit_distance": drift_edit_distance,
        },
        "latency_ms": latency_ms,
    })
}

/// Construct a `transcript.speculation_stats` NDJSON event value.
#[must_use]
pub fn speculation_stats_value(
    run_id: &str,
    stats: &crate::speculation::SpeculationStats,
) -> serde_json::Value {
    json!({
        "event": "transcript.speculation_stats",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "windows_processed": stats.windows_processed,
        "corrections_emitted": stats.corrections_emitted,
        "confirmations_emitted": stats.confirmations_emitted,
        "correction_rate": stats.correction_rate,
        "mean_fast_latency_ms": stats.mean_fast_latency_ms,
        "mean_quality_latency_ms": stats.mean_quality_latency_ms,
        "current_window_size_ms": stats.current_window_size_ms,
        "mean_drift_wer": stats.mean_drift_wer,
        "ts": chrono::Utc::now().to_rfc3339(),
    })
}

/// Emit a `transcript.speculation_stats` NDJSON line to stdout.
pub fn emit_speculation_stats(
    run_id: &str,
    stats: &crate::speculation::SpeculationStats,
) -> FwResult<()> {
    emit_line(&speculation_stats_value(run_id, stats))
}

// ---------------------------------------------------------------------------
// bd-rt-events-ghdx: Real-time listen session robot events (schema 1.1.0)
//
// Contract summary (docs/realtime-streaming.md will carry the prose):
// - One id: `run_id` — a live session IS a run; `utterance_id` (monotonic u32
//   from 1) is the sub-grouping key. There is no separate session id.
// - Listen streams NEVER emit run_start or run_complete. `listen.session_start`
//   is the acceptance signal; a SUCCESS stream terminates with a final
//   `listen.session_stats` (`final: true`) and exit 0; a FATAL stream
//   terminates with `run_error` (final stats best-effort before it).
// - `transcript.delta` is append-only committed text: concatenating an
//   utterance's deltas yields its committed transcript, never rewritten by
//   later deltas. `transcript.partial` remains the mutable tail preview.
// - `transcript.confirm` / `transcript.correct` may arrive AFTER their
//   utterance's `utterance_end` (async quality lane) and carry `utterance_id`.
// - `diarization.update` is a separate finalized session-time speaker timeline;
//   it can arrive after text closes and never rewrites committed deltas.
// ---------------------------------------------------------------------------

pub const LISTEN_SESSION_START_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "source",
    "capture_backend",
    "device",
    "sample_rate_hz",
    "fast_model",
    "quality_model",
    "policy",
    "step_ms",
    "partials",
    "vad",
];

pub const SPEECH_STARTED_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "utterance_id",
    "t_session_sec",
];

pub const TRANSCRIPT_DELTA_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "utterance_id",
    "text",
    "t0_sec",
    "t1_sec",
    "tokens",
    "confidence",
    "stability",
];

pub const UTTERANCE_END_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "utterance_id",
    "reason",
    "t0_sec",
    "t1_sec",
    "text",
    "text_truncated",
    "delta_count",
];

pub const LISTEN_WARNING_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "reason",
    "detail",
];

pub const LISTEN_SESSION_STATS_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "final",
    "audio_sec",
    "wall_sec",
    "deltas",
    "utterances",
    "capture_overruns",
    "mean_step_latency_ms",
    "p95_step_latency_ms",
    "ttft_ms",
    "policy_holdbacks",
];

pub const LISTEN_CONTROLLER_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "controller",
    "from",
    "to",
    "reason",
    "brier",
    "observations",
    "fallback_active",
];

pub const LISTEN_DIARIZATION_UPDATE_REQUIRED_FIELDS: &[&str] = &[
    "event",
    "schema_version",
    "run_id",
    "seq",
    "ts",
    "revision",
    "sample_rate_hz",
    "start_sample",
    "end_sample",
    "t0_sec",
    "t1_sec",
    "turns",
    "stability",
];

/// `utterance_end.text` cap: beyond this the field is truncated (on a UTF-8
/// boundary) with `text_truncated: true`; the full text remains
/// reconstructable from the utterance's deltas, which are never truncated.
pub const UTTERANCE_END_TEXT_CAP_BYTES: usize = 32 * 1024;

/// Why an utterance closed (`utterance_end.reason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UtteranceEndReason {
    /// VAD detected end of speech (the normal, actionable case).
    Endpoint,
    /// `--max-utterance-sec` exceeded mid-speech; the next utterance opens
    /// immediately in the Speech state.
    Timeout,
    /// Session buffer forced-trim cascade under pathological continuous
    /// speech (degraded; see SessionBuffer cap notes).
    MaxLen,
    /// Source EOF / Ctrl-C / `--max-seconds` while speech was open.
    SessionEnd,
    /// Missing captured audio interrupts the current utterance. Later audio
    /// starts a new utterance with no decoder context carried across the gap.
    CaptureGap,
}

impl UtteranceEndReason {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Endpoint => "endpoint",
            Self::Timeout => "timeout",
            Self::MaxLen => "max_len",
            Self::SessionEnd => "session_end",
            Self::CaptureGap => "capture_gap",
        }
    }
}

/// Self-describing header for a live session (`listen.session_start`
/// payload). The event marks "model loaded, capture running, ready" —
/// agents key on it before feeding audio expectations.
#[derive(Debug, Clone)]
pub struct ListenSessionInfo {
    /// `mic` | `stdin-pcm` | `tty-audio` | `file-replay`.
    pub source: String,
    /// `cpal` | `ffmpeg` (or `none` for non-device sources).
    pub capture_backend: String,
    pub device: String,
    pub sample_rate_hz: u32,
    pub fast_model: String,
    /// `None` when the confirm lane is disabled.
    pub quality_model: Option<String>,
    /// `alignatt` | `alignatt-word` | `local-agreement` | `endpoint-commit`.
    pub policy: String,
    pub step_ms: u64,
    /// Whether mutable `transcript.partial` previews are emitted
    /// (`--no-partials` sets this false).
    pub partials: bool,
    /// VAD parameter snapshot (opaque object; agents display, not parse).
    pub vad: serde_json::Value,
    /// Explicitly enabled session speaker lane; absent/null means disabled.
    /// Contains authenticated model identity and bounds, never package paths.
    pub diarization: Option<crate::listen_diarization::ListenDiarizationInfo>,
}

/// Session counters for `listen.session_stats` (periodic heartbeat and the
/// success-terminal final event).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ListenSessionStats {
    pub audio_sec: f64,
    pub wall_sec: f64,
    pub deltas: u64,
    pub utterances: u64,
    pub capture_overruns: u64,
    /// Arithmetic mean over every completed decode step in the session.
    pub mean_step_latency_ms: f64,
    /// P95 over the latest at most 2,048 completed decode steps.
    pub p95_step_latency_ms: f64,
    /// Wall time from session start to the first `transcript.delta`;
    /// `None` until one is emitted.
    pub ttft_ms: Option<f64>,
    pub policy_holdbacks: u64,
    /// Confirm-lane verdicts that agreed with the fast lane
    /// (bd-rt-confirm-lane-3okr). Zero when the lane is disabled.
    pub confirmations_emitted: u64,
    /// Confirm-lane verdicts that corrected the fast lane. Zero when the
    /// lane is disabled.
    pub corrections_emitted: u64,
    /// Utterance_end -> verdict lag percentiles over the latest at most
    /// 2,048 verdicts, in ms. Absence/null means the lane is disabled or no
    /// verdict has been observed yet.
    pub confirm_lag_p50_ms: Option<f64>,
    pub confirm_lag_p95_ms: Option<f64>,
    /// Maximum verdict lag across the entire session, including observations
    /// that have left the rolling percentile window.
    pub confirm_lag_max_ms: Option<f64>,
    /// bd-rt-adaptive-contract-yw68: live controller state snapshots
    /// (`step_ms` / `holdback_frames` objects, or `{"enabled": false}`).
    /// Additive optional contract surface: `None` serializes as null and
    /// agents must treat that as "controllers off".
    pub controllers: Option<serde_json::Value>,
}

/// Construct a `listen.session_start` NDJSON event value.
#[must_use]
pub fn listen_session_start_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    info: &ListenSessionInfo,
) -> serde_json::Value {
    json!({
        "event": "listen.session_start",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "ts": ts,
        "source": info.source,
        "capture_backend": info.capture_backend,
        "device": info.device,
        "sample_rate_hz": info.sample_rate_hz,
        "fast_model": info.fast_model,
        "quality_model": info.quality_model,
        "policy": info.policy,
        "step_ms": info.step_ms,
        "partials": info.partials,
        "vad": info.vad,
        "diarization": info.diarization,
    })
}

/// Finalized session-time speaker evidence, independent of the append-only
/// text stream. One text delta can overlap several turns or speakers. Consumers
/// overlay this timeline on fast deltas or session-timed quality corrections;
/// they must not treat a model lane as a verified named identity.
#[must_use]
pub fn listen_diarization_update_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    coverage: &crate::listen_diarization::ListenDiarizationCoverage,
) -> serde_json::Value {
    let rate = crate::sortformer_inference::SORTFORMER_SAMPLE_RATE_HZ as f64;
    let turns = coverage
        .turns
        .iter()
        .map(|turn| {
            json!({
                "start_sample": turn.start_sample,
                "end_sample": turn.end_sample,
                "t0_sec": turn.start_sample as f64 / rate,
                "t1_sec": turn.end_sample as f64 / rate,
                "speaker": format!("SPEAKER_{:02}", turn.speaker),
            })
        })
        .collect::<Vec<_>>();
    json!({
        "event": "diarization.update",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "ts": ts,
        "revision": coverage.revision,
        "sample_rate_hz": crate::sortformer_inference::SORTFORMER_SAMPLE_RATE_HZ,
        "start_sample": coverage.start_sample,
        "end_sample": coverage.end_sample,
        "t0_sec": coverage.start_sample as f64 / rate,
        "t1_sec": coverage.end_sample as f64 / rate,
        "turns": turns,
        "stability": "finalized",
    })
}

/// Construct a `speech_started` NDJSON event value (VAD onset; barge-in
/// trigger for downstream voice loops).
#[must_use]
pub fn speech_started_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    utterance_id: u32,
    t_session_sec: f64,
) -> serde_json::Value {
    json!({
        "event": "speech_started",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "ts": ts,
        "utterance_id": utterance_id,
        "t_session_sec": t_session_sec,
    })
}

/// Construct a `transcript.delta` NDJSON event value — the append-only
/// committed-text stream agents act on.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn transcript_delta_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    utterance_id: u32,
    text: &str,
    t0_sec: f64,
    t1_sec: f64,
    tokens: u64,
    confidence: Option<f64>,
) -> serde_json::Value {
    json!({
        "event": "transcript.delta",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "ts": ts,
        "utterance_id": utterance_id,
        "text": text,
        "t0_sec": t0_sec,
        "t1_sec": t1_sec,
        "tokens": tokens,
        "confidence": confidence,
        "stability": "committed",
    })
}

/// Truncate to at most `cap` bytes on a UTF-8 character boundary.
fn truncate_utf8(text: &str, cap: usize) -> (&str, bool) {
    if text.len() <= cap {
        return (text, false);
    }
    let mut end = cap;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], true)
}

/// Construct an `utterance_end` NDJSON event value — the "act now" signal.
///
/// `text` is the full committed utterance (concatenated deltas); beyond
/// [`UTTERANCE_END_TEXT_CAP_BYTES`] it is truncated with
/// `text_truncated: true` (deltas are never truncated, so the full text
/// remains reconstructable).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn utterance_end_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    utterance_id: u32,
    reason: UtteranceEndReason,
    t0_sec: f64,
    t1_sec: f64,
    text: &str,
    delta_count: u64,
) -> serde_json::Value {
    let (emitted, truncated) = truncate_utf8(text, UTTERANCE_END_TEXT_CAP_BYTES);
    json!({
        "event": "utterance_end",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "ts": ts,
        "utterance_id": utterance_id,
        "reason": reason.as_str(),
        "t0_sec": t0_sec,
        "t1_sec": t1_sec,
        "text": emitted,
        "text_truncated": truncated,
        "delta_count": delta_count,
    })
}

/// Construct a `listen.warning` NDJSON event value (structured non-fatal
/// degradation: silent_input, capture_overrun, fallback_capture_backend,
/// fast_model_fallback, quality_model_unavailable, confirm_lag, forced_trim,
/// decode_behind, persist_degraded, endpoint_flush_timeout, ...).
#[must_use]
pub fn listen_warning_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    reason: &str,
    detail: serde_json::Value,
) -> serde_json::Value {
    json!({
        "event": "listen.warning",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "ts": ts,
        "reason": reason,
        "detail": detail,
    })
}

fn listen_latency_contract_value() -> serde_json::Value {
    json!({
        "percentile_scope": "latest_observations_per_lane",
        "percentile_window_observations": crate::listen::LISTEN_LATENCY_WINDOW,
        "mean_step_latency_ms_scope": "entire_session",
        "confirm_lag_max_ms_scope": "entire_session",
    })
}

/// Construct a `listen.session_stats` NDJSON event value. Periodic emissions
/// (`final: false`) double as a liveness heartbeat during long silence; the
/// success terminal is the final emission (`final: true`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn listen_session_stats_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    stats: &ListenSessionStats,
    is_final: bool,
) -> serde_json::Value {
    json!({
        "event": "listen.session_stats",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "ts": ts,
        "final": is_final,
        "audio_sec": stats.audio_sec,
        "wall_sec": stats.wall_sec,
        "deltas": stats.deltas,
        "utterances": stats.utterances,
        "capture_overruns": stats.capture_overruns,
        "controllers": stats.controllers,
        "mean_step_latency_ms": stats.mean_step_latency_ms,
        "p95_step_latency_ms": stats.p95_step_latency_ms,
        "latency_contract": listen_latency_contract_value(),
        "ttft_ms": stats.ttft_ms,
        "policy_holdbacks": stats.policy_holdbacks,
        "confirmations_emitted": stats.confirmations_emitted,
        "corrections_emitted": stats.corrections_emitted,
        "confirm_lag_p50_ms": stats.confirm_lag_p50_ms,
        "confirm_lag_p95_ms": stats.confirm_lag_p95_ms,
        "confirm_lag_max_ms": stats.confirm_lag_max_ms,
    })
}

/// Construct a `listen.controller` NDJSON event value (bd-rt-adaptive-
/// contract-yw68): one auditable adaptive-controller decision.
#[must_use]
pub fn listen_controller_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    entry: &crate::listen::AdaptiveControllerEntry,
) -> serde_json::Value {
    let mut value = json!({
        "event": "listen.controller",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "ts": ts,
    });
    if let (Some(obj), Ok(payload)) = (value.as_object_mut(), serde_json::to_value(entry))
        && let Some(fields) = payload.as_object()
    {
        for (key, item) in fields {
            obj.insert(key.clone(), item.clone());
        }
    }
    value
}

// ---------------------------------------------------------------------------
// bd-rt-events-ghdx: shared listen-stream invariant validator
// ---------------------------------------------------------------------------

/// Expected terminal shape of a listen stream (derived from the process exit
/// code by callers: 0 => Success, nonzero => Fatal).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamOutcome {
    /// Terminates with a final `listen.session_stats` (`final: true`).
    Success,
    /// Terminates with `run_error` (final stats best-effort before it).
    Fatal,
}

/// The single shared invariant engine for listen NDJSON streams
/// (bd-rt-events-ghdx polish item 5). Reused by the e2e suite, the TTY
/// relay round-trip test, and the TUI sink-ordering test — one set of teeth.
///
/// On violation, the error message names the invariant, the offending event
/// index and JSON, and up to three events of context on either side.
pub struct NdjsonStreamValidator {
    pub outcome: StreamOutcome,
}

impl NdjsonStreamValidator {
    #[must_use]
    pub fn new(outcome: StreamOutcome) -> Self {
        Self { outcome }
    }

    /// Validate a parsed listen event stream against the full 1.1.0 listen
    /// contract. Returns the first violation as a detailed message.
    pub fn validate(&self, events: &[serde_json::Value]) -> Result<(), String> {
        if events.is_empty() {
            return Err("empty stream: expected at least listen.session_start".into());
        }
        let name = |e: &serde_json::Value| -> String {
            e.get("event")
                .and_then(|v| v.as_str())
                .unwrap_or("<missing>")
                .to_owned()
        };

        // Per-event structural checks.
        let mut last_seq: Option<u64> = None;
        let mut speaker_revision = 0;
        let mut speaker_coverage_end = 0;
        for (idx, event) in events.iter().enumerate() {
            let kind = name(event);
            if kind == "<missing>" {
                return Err(violation(
                    events,
                    idx,
                    "every event carries a string `event` field",
                ));
            }
            match event.get("schema_version").and_then(|v| v.as_str()) {
                Some(ROBOT_SCHEMA_VERSION) => {}
                _ => {
                    return Err(violation(
                        events,
                        idx,
                        "every event carries schema_version == ROBOT_SCHEMA_VERSION",
                    ));
                }
            }
            if kind == "run_start" || kind == "run_complete" {
                return Err(violation(
                    events,
                    idx,
                    "listen streams never emit run_start/run_complete",
                ));
            }
            if let Some(required) = listen_required_fields(&kind) {
                for field in required {
                    if event.get(*field).is_none() {
                        return Err(violation(
                            events,
                            idx,
                            &format!("`{kind}` is missing required field `{field}`"),
                        ));
                    }
                }
            }
            if let Some(seq) = event.get("seq").and_then(serde_json::Value::as_u64) {
                if let Some(prev) = last_seq
                    && seq <= prev
                {
                    return Err(violation(
                        events,
                        idx,
                        &format!("seq must be strictly increasing (prev {prev}, got {seq})"),
                    ));
                }
                last_seq = Some(seq);
            }
            if kind == "diarization.update" {
                if !events[0].get("diarization").is_some_and(Value::is_object) {
                    return Err(violation(
                        events,
                        idx,
                        "speaker coverage requires an enabled diarization lane in session_start",
                    ));
                }
                if event.get("run_id").and_then(Value::as_str).is_none()
                    || event.get("run_id") != events[0].get("run_id")
                {
                    return Err(violation(
                        events,
                        idx,
                        "speaker coverage must belong to its listen session",
                    ));
                }
                let coverage = parse_listen_diarization_update(event)
                    .map_err(|error| violation(events, idx, &error))?;
                coverage
                    .validate_after(speaker_coverage_end, speaker_revision)
                    .map_err(|error| violation(events, idx, &error.to_string()))?;
                speaker_revision = coverage.revision;
                speaker_coverage_end = coverage.end_sample;
            }
        }

        // Stream shape: first and terminal events.
        if name(&events[0]) != "listen.session_start" {
            return Err(violation(
                events,
                0,
                "first event must be listen.session_start",
            ));
        }
        let last_idx = events.len() - 1;
        match self.outcome {
            StreamOutcome::Success => {
                let last = &events[last_idx];
                let is_final_stats = name(last) == "listen.session_stats"
                    && last.get("final").and_then(serde_json::Value::as_bool) == Some(true);
                if !is_final_stats {
                    return Err(violation(
                        events,
                        last_idx,
                        "success streams terminate with listen.session_stats {final: true}",
                    ));
                }
            }
            StreamOutcome::Fatal => {
                if name(&events[last_idx]) != "run_error" {
                    return Err(violation(
                        events,
                        last_idx,
                        "fatal streams terminate with run_error as the last event",
                    ));
                }
            }
        }

        // Utterance lifecycle + append-only reconstruction.
        let mut open: Option<(u32, String, u64)> = None; // (id, committed_text, delta_count)
        let mut next_expected_id: u32 = 1;
        let mut closed_ids: Vec<u32> = Vec::new();
        for (idx, event) in events.iter().enumerate() {
            let uid = event
                .get("utterance_id")
                .and_then(serde_json::Value::as_u64);
            match name(event).as_str() {
                "speech_started" => {
                    if open.is_some() {
                        return Err(violation(
                            events,
                            idx,
                            "speech_started while an utterance is already open (at most one open utterance)",
                        ));
                    }
                    let id = uid.unwrap_or(0) as u32;
                    if id != next_expected_id {
                        return Err(violation(
                            events,
                            idx,
                            &format!(
                                "utterance ids are monotonic from 1 (expected {next_expected_id}, got {id})"
                            ),
                        ));
                    }
                    open = Some((id, String::new(), 0));
                }
                "transcript.delta" => {
                    let Some((open_id, committed, count)) = open.as_mut() else {
                        return Err(violation(
                            events,
                            idx,
                            "transcript.delta outside an open utterance",
                        ));
                    };
                    if uid != Some(u64::from(*open_id)) {
                        return Err(violation(
                            events,
                            idx,
                            "transcript.delta utterance_id must match the open utterance",
                        ));
                    }
                    committed.push_str(event.get("text").and_then(|v| v.as_str()).unwrap_or(""));
                    *count += 1;
                }
                "transcript.partial" => {
                    if let (Some(partial_uid), Some((open_id, _, _))) = (uid, open.as_ref()) {
                        if partial_uid != u64::from(*open_id) {
                            return Err(violation(
                                events,
                                idx,
                                "transcript.partial utterance_id must match the open utterance",
                            ));
                        }
                    } else if uid.is_some() && open.is_none() {
                        return Err(violation(
                            events,
                            idx,
                            "transcript.partial with utterance_id outside an open utterance",
                        ));
                    }
                }
                "utterance_end" => {
                    let Some((open_id, committed, count)) = open.take() else {
                        return Err(violation(
                            events,
                            idx,
                            "utterance_end without a matching speech_started",
                        ));
                    };
                    if uid != Some(u64::from(open_id)) {
                        return Err(violation(
                            events,
                            idx,
                            "utterance_end utterance_id must match the open utterance",
                        ));
                    }
                    let text = event.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    let truncated = event
                        .get("text_truncated")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    let append_only_ok = if truncated {
                        committed.starts_with(text)
                    } else {
                        committed == text
                    };
                    if !append_only_ok {
                        return Err(violation(
                            events,
                            idx,
                            "append-only violation: utterance_end.text must equal the concatenated deltas",
                        ));
                    }
                    if event.get("delta_count").and_then(serde_json::Value::as_u64) != Some(count) {
                        return Err(violation(
                            events,
                            idx,
                            &format!("delta_count must equal the observed delta events ({count})"),
                        ));
                    }
                    closed_ids.push(open_id);
                    next_expected_id += 1;
                }
                "transcript.confirm" | "transcript.correct" => {
                    if let Some(confirm_uid) = uid {
                        let confirm_id = confirm_uid as u32;
                        if !closed_ids.contains(&confirm_id) {
                            return Err(violation(
                                events,
                                idx,
                                "confirm/correct must reference an already-closed utterance",
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some((open_id, _, _)) = open {
            return Err(format!(
                "utterance {open_id} was opened by speech_started but never closed by utterance_end \
                 (every speech_started pairs 1:1 with an utterance_end)"
            ));
        }
        Ok(())
    }
}

/// Required-field table for the listen event family (validator lookup).
fn listen_required_fields(event: &str) -> Option<&'static [&'static str]> {
    match event {
        "listen.session_start" => Some(LISTEN_SESSION_START_REQUIRED_FIELDS),
        "speech_started" => Some(SPEECH_STARTED_REQUIRED_FIELDS),
        "transcript.delta" => Some(TRANSCRIPT_DELTA_REQUIRED_FIELDS),
        "utterance_end" => Some(UTTERANCE_END_REQUIRED_FIELDS),
        "listen.warning" => Some(LISTEN_WARNING_REQUIRED_FIELDS),
        "listen.session_stats" => Some(LISTEN_SESSION_STATS_REQUIRED_FIELDS),
        "listen.controller" => Some(LISTEN_CONTROLLER_REQUIRED_FIELDS),
        "diarization.update" => Some(LISTEN_DIARIZATION_UPDATE_REQUIRED_FIELDS),
        "run_error" => Some(RUN_ERROR_REQUIRED_FIELDS),
        _ => None,
    }
}

pub(crate) fn parse_listen_diarization_update(
    value: &Value,
) -> Result<crate::listen_diarization::ListenDiarizationCoverage, String> {
    use crate::listen_diarization::{ListenDiarizationCoverage, ListenDiarizationTurn};
    const RATE: u64 = crate::sortformer_inference::SORTFORMER_SAMPLE_RATE_HZ as u64;
    let integer = |value: &Value, key: &str| {
        value
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("diarization.update `{key}` must be a nonnegative integer"))
    };
    let check_seconds = |value: &Value, key: &str, sample: u64| {
        if value.get(key).and_then(Value::as_f64) == Some(sample as f64 / RATE as f64) {
            Ok(())
        } else {
            Err(format!(
                "diarization.update `{key}` must match its session sample clock"
            ))
        }
    };
    if integer(value, "sample_rate_hz")? != RATE
        || value.get("stability").and_then(Value::as_str) != Some("finalized")
    {
        return Err("diarization.update requires finalized 16 kHz coverage".to_owned());
    }
    integer(value, "seq")?;
    if !value.get("ts").is_some_and(Value::is_string) {
        return Err("diarization.update ts must be a string".to_owned());
    }
    let start_sample = integer(value, "start_sample")?;
    let end_sample = integer(value, "end_sample")?;
    check_seconds(value, "t0_sec", start_sample)?;
    check_seconds(value, "t1_sec", end_sample)?;
    let turn_values = value
        .get("turns")
        .and_then(Value::as_array)
        .ok_or_else(|| "diarization.update turns must be an array".to_owned())?;
    if turn_values.len() > crate::listen_diarization::MAX_TURNS_PER_UPDATE {
        return Err("diarization.update exceeds the bounded turn capacity".to_owned());
    }
    let mut turns = Vec::with_capacity(turn_values.len());
    for turn in turn_values {
        let start_sample = integer(turn, "start_sample")?;
        let end_sample = integer(turn, "end_sample")?;
        check_seconds(turn, "t0_sec", start_sample)?;
        check_seconds(turn, "t1_sec", end_sample)?;
        let speaker = match turn.get("speaker").and_then(Value::as_str) {
            Some("SPEAKER_00") => 0,
            Some("SPEAKER_01") => 1,
            Some("SPEAKER_02") => 2,
            Some("SPEAKER_03") => 3,
            _ => {
                return Err(
                    "diarization.update speaker must name one of four session lanes".to_owned(),
                );
            }
        };
        turns.push(ListenDiarizationTurn {
            start_sample,
            end_sample,
            speaker,
        });
    }
    Ok(ListenDiarizationCoverage {
        revision: integer(value, "revision")?,
        start_sample,
        end_sample,
        turns,
    })
}

/// Format a validator violation with the offending event and ±3 events of
/// context so streaming-contract failures are debuggable from the message.
fn violation(events: &[serde_json::Value], idx: usize, invariant: &str) -> String {
    use std::fmt::Write as _;
    let mut msg = format!("listen stream invariant violated at event #{idx}: {invariant}\n");
    let start = idx.saturating_sub(3);
    let end = (idx + 4).min(events.len());
    for (i, event) in events.iter().enumerate().take(end).skip(start) {
        let marker = if i == idx { ">>>" } else { "   " };
        let _ = writeln!(msg, "{marker} [{i}] {event}");
    }
    msg
}

// ---------------------------------------------------------------------------
// bd-20g.5: Health report for system readiness check
// ---------------------------------------------------------------------------

/// Status of a dependency check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckStatus {
    Ok,
    Degraded,
    Unavailable,
}

impl CheckStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Degraded => "degraded",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Result of checking a single dependency or subsystem.
#[derive(Debug, Clone)]
pub struct DependencyCheck {
    pub name: String,
    pub available: bool,
    pub path: Option<String>,
    pub version: Option<String>,
    pub issues: Vec<String>,
}

/// System resource snapshot.
#[derive(Debug, Clone)]
pub struct ResourceSnapshot {
    pub disk_free_bytes: Option<u64>,
    pub disk_total_bytes: Option<u64>,
    pub memory_available_bytes: Option<u64>,
    pub memory_total_bytes: Option<u64>,
}

/// Full health report combining all subsystem checks.
#[derive(Debug, Clone)]
pub struct HealthReport {
    pub ts: String,
    pub backends: Vec<DependencyCheck>,
    pub ffmpeg: DependencyCheck,
    pub database: DependencyCheck,
    pub resources: ResourceSnapshot,
    /// Audio input availability (bd-rt-device-probe-wh02). Machine diagnostics
    /// defer hardware enumeration: native audio drivers can emit diagnostics
    /// outside Rust logging. `fw robot listen --list-devices` is the explicit probe.
    /// Additive to the 1.x schema (never in the required-field constants);
    /// does not participate in `overall_status` (a headless box without a
    /// mic is healthy for every batch workload).
    pub audio_input: AudioInputCheck,
    pub overall_status: CheckStatus,
}

/// Enumeration-only audio input snapshot for `health.report.audio_input`.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioInputCheck {
    /// False means availability and device count have not been measured.
    pub probed: bool,
    pub available: bool,
    pub default_device: Option<String>,
    pub device_count: usize,
    /// Capture backend the driver would try first.
    pub backend: &'static str,
    pub issues: Vec<String>,
}

/// Check if ffmpeg is available via env override, PATH, or provisioned bundle.
#[must_use]
pub fn check_ffmpeg() -> DependencyCheck {
    let path = crate::audio::locate_ffmpeg_program(None);
    let available = path.is_some();
    let issues = if available {
        vec![]
    } else {
        vec!["ffmpeg not found on PATH or provisioned bundle".to_owned()]
    };
    DependencyCheck {
        name: "ffmpeg".to_owned(),
        available,
        path: path.map(|p| p.display().to_string()),
        version: None,
        issues,
    }
}

/// Check database accessibility by verifying the path's parent directory
/// exists and is writable.
#[must_use]
pub fn check_database(db_path: &Path) -> DependencyCheck {
    let mut issues = Vec::new();
    let raw_parent = db_path.parent().unwrap_or_else(|| Path::new(""));
    let parent_path = if raw_parent == Path::new("") {
        Path::new(".")
    } else {
        raw_parent
    };
    let parent_exists = parent_path.exists();
    if !parent_exists {
        issues.push(format!(
            "database parent directory does not exist: {}",
            parent_path.display()
        ));
    }
    if parent_exists {
        match std::fs::metadata(parent_path) {
            Ok(metadata) if !metadata.is_dir() => {
                issues.push(format!(
                    "database parent path is not a directory: {}",
                    parent_path.display()
                ));
            }
            Ok(metadata) if metadata.permissions().readonly() => {
                issues.push(format!(
                    "database parent directory is not writable: {}",
                    parent_path.display()
                ));
            }
            Ok(_) => {}
            Err(error) => {
                issues.push(format!(
                    "failed to inspect database parent directory {}: {error}",
                    parent_path.display()
                ));
            }
        }
    }

    if db_path.exists() {
        match std::fs::metadata(db_path) {
            Ok(metadata) if metadata.is_dir() => {
                issues.push(format!(
                    "database path is a directory, not a file: {}",
                    db_path.display()
                ));
            }
            Ok(metadata) if metadata.permissions().readonly() => {
                issues.push(format!(
                    "database file is not writable: {}",
                    db_path.display()
                ));
            }
            Ok(_) => {}
            Err(error) => {
                issues.push(format!(
                    "failed to inspect database path {}: {error}",
                    db_path.display()
                ));
            }
        }
    }

    let available = issues.is_empty();
    DependencyCheck {
        name: "database".to_owned(),
        available,
        path: Some(db_path.display().to_string()),
        version: None,
        issues,
    }
}

/// Gather system resource information: memory, and disk space on the
/// filesystem that holds (or will hold) `storage_path`.
#[must_use]
pub fn snapshot_resources(storage_path: &Path) -> ResourceSnapshot {
    // Best-effort and without unsafe code: /proc/meminfo for memory, statvfs
    // for disk; anything unavailable on this platform stays None.
    let (memory_available_bytes, memory_total_bytes) = read_meminfo();
    let (disk_free_bytes, disk_total_bytes) = disk_space_for(storage_path);

    ResourceSnapshot {
        disk_free_bytes,
        disk_total_bytes,
        memory_available_bytes,
        memory_total_bytes,
    }
}

/// `(available-to-unprivileged, total)` bytes of the filesystem containing
/// the nearest existing ancestor of `path` (the store may not exist yet).
#[cfg(unix)]
fn disk_space_for(path: &Path) -> (Option<u64>, Option<u64>) {
    let Some(existing) = path.ancestors().find(|ancestor| {
        let probe = if ancestor.as_os_str().is_empty() {
            Path::new(".")
        } else {
            ancestor
        };
        probe.exists()
    }) else {
        return (None, None);
    };
    let probe = if existing.as_os_str().is_empty() {
        Path::new(".")
    } else {
        existing
    };
    match rustix::fs::statvfs(probe) {
        Ok(stats) => {
            let fragment = stats.f_frsize;
            (
                stats.f_bavail.checked_mul(fragment),
                stats.f_blocks.checked_mul(fragment),
            )
        }
        Err(_) => (None, None),
    }
}

#[cfg(not(unix))]
fn disk_space_for(_path: &Path) -> (Option<u64>, Option<u64>) {
    (None, None)
}

/// Parse `/proc/meminfo` for MemTotal and MemAvailable (Linux only).
fn read_meminfo() -> (Option<u64>, Option<u64>) {
    let Ok(content) = std::fs::read_to_string("/proc/meminfo") else {
        return (None, None);
    };
    let mut total: Option<u64> = None;
    let mut available: Option<u64> = None;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = parse_meminfo_kb(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            available = parse_meminfo_kb(rest);
        }
        if total.is_some() && available.is_some() {
            break;
        }
    }
    (available, total)
}

/// Parse a meminfo value like "  16384000 kB" into bytes.
fn parse_meminfo_kb(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    let numeric_part = trimmed.strip_suffix("kB").unwrap_or(trimmed).trim();
    numeric_part.parse::<u64>().ok().map(|kb| kb * 1024)
}

/// Build a health report without probing optional audio hardware.
#[must_use]
pub fn build_health_report(db_path: &Path) -> HealthReport {
    let ts = chrono::Utc::now().to_rfc3339();

    // Check backends using the existing engine infrastructure.
    let engines = crate::backend::all_engines();
    let backends: Vec<DependencyCheck> = engines
        .iter()
        .map(|engine| {
            let available = engine.is_available();
            DependencyCheck {
                name: engine.name().to_owned(),
                available,
                path: None,
                version: None,
                issues: if available {
                    vec![]
                } else {
                    vec![format!("{} backend not available", engine.name())]
                },
            }
        })
        .collect();

    let ffmpeg = check_ffmpeg();
    let database = check_database(db_path);
    let resources = snapshot_resources(db_path);

    // Inventory includes all six implementations, including bridges disabled
    // by a native-only rollout. Strict health needs a permitted batch route.
    let any_backend_available = [
        BackendKind::WhisperCpp,
        BackendKind::InsanelyFast,
        BackendKind::WhisperDiarization,
    ]
    .into_iter()
    .any(crate::backend::is_available);
    let overall_status = if any_backend_available && ffmpeg.available && database.available {
        CheckStatus::Ok
    } else if any_backend_available || ffmpeg.available {
        CheckStatus::Degraded
    } else {
        CheckStatus::Unavailable
    };

    let audio_input = AudioInputCheck {
        probed: false,
        available: false,
        default_device: None,
        device_count: 0,
        backend: "cpal",
        issues: vec![
            "audio input not probed; use `fw robot listen --list-devices` to enumerate hardware"
                .to_owned(),
        ],
    };

    HealthReport {
        ts,
        backends,
        ffmpeg,
        database,
        resources,
        audio_input,
        overall_status,
    }
}

/// Construct the `health.report` NDJSON event value.
#[must_use]
pub fn health_report_value(report: &HealthReport) -> serde_json::Value {
    let backends_json: Vec<serde_json::Value> =
        report.backends.iter().map(dependency_check_json).collect();

    json!({
        "event": "health.report",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "ts": report.ts,
        "backends": backends_json,
        "ffmpeg": dependency_check_json(&report.ffmpeg),
        "database": dependency_check_json(&report.database),
        "resources": {
            "disk_free_bytes": report.resources.disk_free_bytes,
            "disk_total_bytes": report.resources.disk_total_bytes,
            "memory_available_bytes": report.resources.memory_available_bytes,
            "memory_total_bytes": report.resources.memory_total_bytes,
        },
        "audio_input": {
            "probed": report.audio_input.probed,
            "available": report.audio_input.available,
            "default_device": report.audio_input.default_device,
            "device_count": report.audio_input.device_count,
            "backend": report.audio_input.backend,
            "issues": report.audio_input.issues,
        },
        "overall_status": report.overall_status.as_str(),
    })
}

/// Describe the running binary's stable agent-facing command and error
/// contract. This is intentionally generated in-process so packaged binaries
/// remain self-describing even when README files are unavailable.
#[must_use]
pub fn capabilities_value() -> serde_json::Value {
    let process_exit_codes: Vec<Value> = crate::error::PROCESS_EXIT_CODES
        .iter()
        .map(|(code, name, meaning)| json!({"code": code, "name": name, "meaning": meaning}))
        .collect();
    let error_codes: Vec<Value> = crate::error::ERROR_CODE_CATALOG
        .iter()
        .map(|(code, recovery)| json!({"code": code, "recovery": recovery}))
        .collect();

    json!({
        "schema_version": "franken-whisper-capabilities-v1",
        "tool": "franken_whisper",
        "version": env!("CARGO_PKG_VERSION"),
        "preferred_agent_binary": "fw",
        "aliases": ["fw", "franken_whisper"],
        "target": {
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
        },
        "compiled_features": {
            "tui": cfg!(feature = "tui"),
        },
        "native_compute": {
            "cpu_backend": "frankentorch",
            "metal_target_compiled": cfg!(target_os = "macos"),
            "metal_runtime_policy": "automatic_for_eligible_large_operations",
            "encoder_precision": encoder_precision_capability_value(),
        },
        "ios_surface": {
            "artifact": "fw-ios staticlib (C ABI) + SwiftUI app",
            "header": "fw-ios/include/fw_ios.h",
            "contract_doc": "docs/fw_ios_contract.md",
            "abi_parity_guard": "tests/fw_ios_header_parity.rs",
            "note": "separate build product; not part of this CLI binary",
        },
        "agent_orientation": {
            "command": "fw robot triage",
            "model_status": "fw models --json",
            "default_models_install": "fw pull all --json",
            "event_schema": "fw robot schema",
            "guide": "fw robot-docs guide",
        },
        "structured_commands": [
            {"command": "fw capabilities --json", "output": "json"},
            {"command": "fw models --json", "output": "json"},
            {"command": "fw pull all --json", "output": "json"},
            {"command": "fw pull whisper --json", "output": "json"},
            {"command": "fw pull sortformer --json", "output": "json"},
            {"command": "fw doctor --json", "output": "json"},
            {"command": "fw robot triage", "output": "json"},
            {"command": "fw robot schema", "output": "json"},
            {"command": "fw robot backends", "output": "json"},
            {"command": "fw robot run --input AUDIO", "output": "ndjson"},
            {"command": "fw robot run --inputs-from LIST", "output": "ndjson"},
            {"command": "fw robot listen --source tty-audio", "output": "ndjson"},
            {"command": "fw review --id RUN_ID --answers FILE --format json", "output": "json"},
            {"command": "fw review --id RUN_ID --answers FILE --format ndjson", "output": "ndjson"},
            {"command": "fw transcribe --inputs-from LIST --json", "output": "ndjson"},
            {"command": "fw youtube run --url URL --json-summary", "output": "json"},
            {"command": "fw youtube search QUERY [--limit N] [--flat]", "output": "json"},
            {"command": "fw youtube enrich URL_OR_ID...", "output": "json"},
        ],
        "batch": batch_capability_value(),
        "speaker_review": {
            "schema_version": crate::model::SPEAKER_REVIEW_SCHEMA_VERSION,
            "accepted_schemas": ["speaker-review-v1", "speaker-review-v2", "speaker-review-v3"],
            "actions": ["answer", "replace_answer", "retract_answer"],
            "retraction_field": "retracted_query_ids",
            "export": "fw runs --id RUN_ID --speaker-review",
            "reopen": "fw runs --id RUN_ID --reopen-speaker-review",
            "apply": "fw review --id RUN_ID --answers FILE",
            "reruns_asr": false,
            "reruns_audio_preparation_and_diarization": true,
            "requires_original_recording": true,
            "requires_native_diarization": true,
            "reuses_source_diarization_settings": true,
            "preserves_source_run": true,
            "persists_new_run": true,
            "projection_basis": "stored_segments",
            "live_source_supported": false,
        },
        "live_listen": {
            "sources": ["mic", "stdin-pcm", "tty-audio", "file-replay"],
            "tty_audio_input": {
                "protocol_version": 1,
                "codec": "mulaw+zlib+b64",
                "sample_rate_hz": crate::tty_audio::stream::PCM_SAMPLE_RATE_HZ,
                "channels": crate::tty_audio::stream::PCM_CHANNELS,
                "accepts_mic_audio_chunk_events": true,
                "incremental": true,
                "sequence_gaps": "error_after_verified_prefix",
                "explicit_close_flag": "--tty-require-close",
                "legacy_eof_accepted_by_default": true,
            },
        },
        "privacy": {
            "agent_discovery_network_access": false,
            "inference_model_downloads_automatic": false,
            "installer_provisions_default_models": true,
            "agent_discovery_emits_audio_or_transcript_paths": false,
            "agent_discovery_emits_operator_local_model_paths": false,
            "sortformer_distribution": crate::model_distribution::SORTFORMER_DISTRIBUTION_POLICY,
        },
        "process_exit_codes": process_exit_codes,
        "error_codes": error_codes,
        "robot_schema_version": ROBOT_SCHEMA_VERSION,
    })
}

/// The native Whisper encoder precision policy (bd-int8-encoder-mishears-m1q9):
/// which encoder arithmetic each calibrated model gets by default on this
/// build, why, and the process override. Every native backend's run records
/// the decision in `raw_output.encoder_int8_policy` and what its encoder
/// forwards actually ran in `raw_output.encoder_execution` (bd-nt0d).
fn encoder_precision_capability_value() -> Value {
    use crate::native_engine::EncoderInt8PolicyAction;
    let action = |action| match action {
        EncoderInt8PolicyAction::F32Encoder => "f32",
        EncoderInt8PolicyAction::QualitySafeInt8Encoder => "quality_safe_int8",
    };
    let calibrated: Vec<Value> = crate::native_engine::encoder_int8_calibrated_defaults()
        .iter()
        .map(|(model, decision)| {
            json!({
                "model": model,
                "default": action(decision.action),
                "reason": decision.reason,
                "measured_corpus_wer_delta": decision.measured_corpus_wer_delta,
            })
        })
        .collect();
    let process_override = match crate::native_engine::enc_attn_out_i8i32_override() {
        Some(true) => Value::from("quality_safe_int8"),
        Some(false) => Value::from("f32"),
        None => Value::Null,
    };
    // The Metal encoder's kernels from macOS 13 on (nothing rounded, conv stem
    // on the GPU), from the same function that fills a Metal run's record.
    let metal: serde_json::Map<String, Value> =
        crate::native_engine::encoder::metal_encoder_precision(true, false, false)
            .families()
            .iter()
            .map(|(family, p)| ((*family).to_owned(), Value::from(p.as_str())))
            .collect();
    json!({
        "int8_kernels_compiled": crate::native_engine::encoder_i8_kernel_supported(),
        "calibration_id": crate::native_engine::ENCODER_INT8_CALIBRATION_ID,
        "corpus_wer_delta_budget": crate::native_engine::ENCODER_INT8_WER_DELTA_BUDGET,
        "calibrated_models": calibrated,
        "uncalibrated_models": "f32",
        "override_env": "FW_ENC_ATTN_OUT_I8I32",
        "override_values": {
            "1": "quality_safe_int8 for every model on the CPU encoder (faster, different word errors); the macOS Metal encoder (models of width >= 1024) never runs the int8 kernels: f16 weights times f32 activations with f32 accumulation, see metal_encoder_precision",
            "0": "f32 for every model on the CPU encoder; the macOS Metal encoder is unchanged",
        },
        "metal_encoder_precision": metal,
        "process_override": process_override,
        "policy_record": "result.raw_output.encoder_int8_policy",
        "per_run_record": "result.raw_output.encoder_execution",
    })
}

/// The batch-mode contract advertised by `fw capabilities --json` so agents
/// can feature-detect it (bd-batch-transcribe-rraf).
fn batch_capability_value() -> Value {
    let transcribe_json = json!({
        "format": "ndjson",
        "schema_version": BATCH_RESULT_SCHEMA_VERSION,
        "required": BATCH_RESULT_REQUIRED_FIELDS,
        "status": ["ok", "error"],
        "ok": "`report` is the object single-input `fw transcribe --json` prints",
        "error": "`error` is {code, message} with a stable FW-* code",
        "order": "one line per attempted input, in input order",
        "outcome": "no summary line: the exit status is the batch outcome (0 every input ok; 1 an input failed, or the whole batch was invalid and printed no records, with the reason on stderr; 130 interrupted); FW-BATCH-INCOMPLETE itself appears only on the robot stream",
    });
    let robot_run = json!({
        "per_input": ["run_start", "stage*", "run_complete | run_error"],
        "batch_field": "run_start, run_complete and run_error carry batch {index, total, input}",
        "terminal": "batch.complete",
        "terminal_required": BATCH_COMPLETE_REQUIRED_FIELDS,
        "terminal_code": "present unless status is ok: FW-BATCH-INCOMPLETE (an input failed, exit 1) or FW-CANCELLED (interrupted by Ctrl+C, exit 130)",
        "batch_level_failure": "invalid shared flags or an unreadable --inputs-from list fail the whole batch before any input runs: run_start then run_error, both without `batch`, and no batch.complete (as for an invalid single run)",
    });
    json!({
        "supported": true,
        "commands": ["fw transcribe", "fw robot run"],
        "flags": {
            "--input PATH": "repeatable; two or more select batch mode",
            "--inputs-from FILE": "one path per line, `-` reads stdin; always batch mode",
            "--checkpoint FILE": "durable automatic resume for file inputs; requires persistence; selects batch mode even for one input",
            "--speaker-hints-for RECORDING HINTS": "repeatable local file binding, selects batch mode; malformed or unreadable hints fail only their recording; answered reviews must match its normalized audio hash",
        },
        "input_order": "every --input, then each --inputs-from line; blank lines skipped",
        "model_loads": "once per process; every input reuses the authenticated, parsed models",
        "per_input_result": "identical to a single-input run with the same flags",
        "transcribe_json": transcribe_json,
        "robot_run": robot_run,
        "checkpoint": {
            "identity": "input SHA-256 plus canonical settings, working directory, local model content and behavior overrides",
            "authority": "a receipt must match the readable SQLite request, result and history",
            "retry": "incomplete, failed, changed and missing results run again",
            "exports": "requested artifacts are regenerated from the authenticated saved result without inference",
            "reused": "reused records and run_complete add reused:true; batch.complete includes a reused count",
        },
        "failure_isolation": "a failed input does not stop the batch; a panicking input fails alone with FW-CONTRACT-VIOLATION in unwinding builds (the shipped release binary aborts on any panic)",
        "timeout": "--timeout SEC bounds each input separately: an input that exceeds it fails alone and the batch goes on; there is no whole-batch deadline",
        "exit_code_when_any_input_fails": 1,
        "error_code_when_any_input_fails": "FW-BATCH-INCOMPLETE",
        "unsupported_with": ["--stdin", "--mic", "--speaker-hints", "--transcript-path"],
        "output_files": "--output-* files go to ./<input stem>.<ext>; a batch naming two different files whose stems are equal ignoring case (one file on case-insensitive file systems) is rejected before any work",
    })
}

/// Report model/package readiness without returning local paths or downloading
/// anything. Release-package readiness includes every compiled size and hash
/// trust root; operator-configured Whisper files remain visible as a separate
/// local override state.
#[must_use]
pub fn models_report_value() -> serde_json::Value {
    models_report_value_with_cancel(|| false)
        .expect("an uncancelled model readiness report must not be interrupted")
}

/// Which installed release packages pass their size and SHA-256 check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PackageReadiness {
    whisper: bool,
    sortformer: bool,
    tiny_en: bool,
    tiny: bool,
}

/// Check the four release packages at once (bd-d2k7). One SHA-256 runs on one
/// thread, so the report then takes as long as the 1.6 GB Whisper file alone
/// instead of all 2.3 GB one after another.
fn release_package_readiness<F>(is_cancelled: &F) -> FwResult<PackageReadiness>
where
    F: Fn() -> bool + Sync,
{
    use crate::model_distribution::{
        FastLaneModel, cached_fast_lane_readiness_with_cancel,
        cached_sortformer_readiness_with_cancel, cached_whisper_readiness_with_cancel,
    };
    let [whisper, sortformer, tiny_en, tiny] = checks_at_once(
        || cached_whisper_readiness_with_cancel(is_cancelled),
        [
            &|| cached_sortformer_readiness_with_cancel(is_cancelled),
            &|| cached_fast_lane_readiness_with_cancel(FastLaneModel::TinyEn, is_cancelled),
            &|| cached_fast_lane_readiness_with_cancel(FastLaneModel::Tiny, is_cancelled),
        ],
    );
    Ok(PackageReadiness {
        whisper: whisper?,
        sortformer: sortformer?,
        tiny_en: tiny_en?,
        tiny: tiny?,
    })
}

/// Run `here` on this thread and each of `beside` on a thread of its own, and
/// give back their results in that order. A check whose thread cannot be
/// started runs here after `here`.
fn checks_at_once<T: Send>(
    here: impl FnOnce() -> T,
    beside: [&(dyn Fn() -> T + Sync); 3],
) -> [T; 4] {
    std::thread::scope(|scope| {
        let threads = beside.map(|check| {
            std::thread::Builder::new()
                .name("fw-package-check".to_owned())
                .spawn_scoped(scope, check)
                .ok()
        });
        let first = here();
        let [second, third, fourth] = threads;
        let [run_second, run_third, run_fourth] = beside;
        [
            first,
            joined_or_run(second, run_second),
            joined_or_run(third, run_third),
            joined_or_run(fourth, run_fourth),
        ]
    })
}

/// The result of `thread`, or of `run` here if the thread was never started.
fn joined_or_run<T>(
    thread: Option<std::thread::ScopedJoinHandle<'_, T>>,
    run: impl FnOnce() -> T,
) -> T {
    match thread {
        Some(thread) => thread
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
        None => run(),
    }
}

/// Cancellation-correct form of [`models_report_value`].
///
/// Verifying the four release packages hashes roughly 2.3 GB. Interactive and
/// robot command callers use this form so an interrupt is reported as
/// cancellation rather than incorrectly presenting an installed model as
/// missing.
pub fn models_report_value_with_cancel<F>(is_cancelled: F) -> FwResult<serde_json::Value>
where
    F: Fn() -> bool + Sync,
{
    let configured_whisper = crate::native_engine::default_model_spec();
    let packages = release_package_readiness(&is_cancelled)?;
    let whisper_package_available = packages.whisper;
    let whisper_available = if let Some(spec) = configured_whisper.as_deref() {
        if crate::native_engine::is_release_package_spec(spec) {
            // The readiness check above already hashed all 1.6 GB and
            // validated the compiled trust root. A configured sentinel is
            // still the release package, not a path or short-name override.
            whisper_package_available
        } else {
            crate::native_engine::resolve_model(spec).is_ok()
        }
    } else {
        whisper_package_available
    };
    let whisper_selection = if configured_whisper.is_some() {
        "configured"
    } else if whisper_package_available {
        "verified_release_package"
    } else {
        "missing"
    };

    let ecapa_available = crate::native_engine::weights::resolve_aux_model(
        crate::ecapa_conformance::ECAPA_PACKAGE_FILENAME,
    )
    .is_ok();
    let sortformer_available = packages.sortformer;
    let tiny_en_available = packages.tiny_en;
    let tiny_available = packages.tiny;

    Ok(json!({
        "schema_version": "franken-whisper-model-registry-v2",
        "network_access_performed": false,
        "local_paths_emitted": false,
        "models": [
            {
                "id": "native-acoustic-diarization",
                "kind": "built_in_signal_processing",
                "tasks": ["speaker_change_detection", "speaker_clustering", "overlap_evidence"],
                "runtime_status": "available_uncertified_heuristic",
                "installed": true,
                "artifact_required": false,
                "authority": "explicit_builtin_baseline_not_accuracy_certification",
            },
            {
                "id": "native-whisper-ggml",
                "kind": "whisper_asr",
                "tasks": ["transcription", "word_timestamps"],
                "runtime_status": if whisper_available { "ready" } else { "missing_artifact" },
                "installed": whisper_available,
                "selection": whisper_selection,
                "default_release_package_installed": whisper_package_available,
                "artifact": {
                    "format": "ggml",
                    "filename": crate::model_distribution::WHISPER_WEIGHTS_FILENAME,
                    "bytes": crate::model_distribution::WHISPER_WEIGHTS_BYTES,
                    "sha256": crate::model_distribution::WHISPER_WEIGHTS_SHA256,
                    "artifact_version": crate::model_distribution::WHISPER_ARTIFACT_VERSION,
                    "precision": "f16",
                    "preparation_recipe": crate::model_distribution::WHISPER_PREPARATION_RECIPE,
                    "weight_bytes_identity_preserved": true,
                    "validation": "compiled_size_and_sha256_then_header_and_tensor_contract_at_load",
                    "redistribution": crate::model_distribution::WHISPER_DISTRIBUTION_POLICY,
                    "license": "MIT",
                    "license_url": crate::model_distribution::WHISPER_LICENSE_URL,
                },
                "next_command": if whisper_available {
                    "fw robot run --input AUDIO"
                } else {
                    "fw pull whisper --json"
                },
            },
            {
                "id": "native-whisper-tiny-en-fast-lane",
                "kind": "whisper_asr",
                "role": "fast_lane_streaming",
                "tasks": ["streaming_transcription"],
                "runtime_status": if tiny_en_available { "ready" } else { "missing_artifact" },
                "installed": tiny_en_available,
                "artifact": {
                    "format": "ggml",
                    "filename": crate::model_distribution::TINY_EN_WEIGHTS_FILENAME,
                    "bytes": crate::model_distribution::TINY_EN_WEIGHTS_BYTES,
                    "sha256": crate::model_distribution::TINY_EN_WEIGHTS_SHA256,
                    "artifact_version": crate::model_distribution::TINY_EN_ARTIFACT_VERSION,
                    "precision": "f16",
                    "preparation_recipe": crate::model_distribution::WHISPER_PREPARATION_RECIPE,
                    "weight_bytes_identity_preserved": true,
                    "validation": "compiled_size_and_sha256_then_header_and_tensor_contract_at_load",
                    "redistribution": crate::model_distribution::WHISPER_DISTRIBUTION_POLICY,
                    "license": "MIT",
                    "license_url": crate::model_distribution::WHISPER_LICENSE_URL,
                },
                "next_command": if tiny_en_available {
                    "fw robot listen --language en"
                } else {
                    "fw pull tiny-en --json"
                },
            },
            {
                "id": "native-whisper-tiny-fast-lane",
                "kind": "whisper_asr",
                "role": "fast_lane_streaming",
                "tasks": ["streaming_transcription", "language_detection"],
                "runtime_status": if tiny_available { "ready" } else { "missing_artifact" },
                "installed": tiny_available,
                "artifact": {
                    "format": "ggml",
                    "filename": crate::model_distribution::TINY_WEIGHTS_FILENAME,
                    "bytes": crate::model_distribution::TINY_WEIGHTS_BYTES,
                    "sha256": crate::model_distribution::TINY_WEIGHTS_SHA256,
                    "artifact_version": crate::model_distribution::TINY_ARTIFACT_VERSION,
                    "precision": "f16",
                    "preparation_recipe": crate::model_distribution::WHISPER_PREPARATION_RECIPE,
                    "weight_bytes_identity_preserved": true,
                    "validation": "compiled_size_and_sha256_then_header_and_tensor_contract_at_load",
                    "redistribution": crate::model_distribution::WHISPER_DISTRIBUTION_POLICY,
                    "license": "MIT",
                    "license_url": crate::model_distribution::WHISPER_LICENSE_URL,
                },
                "next_command": if tiny_available {
                    "fw robot listen"
                } else {
                    "fw pull tiny --json"
                },
            },
            {
                "id": crate::ecapa_conformance::ECAPA_MODEL_ID,
                "kind": "speaker_embedding",
                "tasks": ["speaker_embedding", "speaker_clustering"],
                "runtime_status": if ecapa_available { "present_authentication_deferred" } else { "missing_artifact" },
                "installed": ecapa_available,
                "artifact": {
                    "filename": crate::ecapa_conformance::ECAPA_PACKAGE_FILENAME,
                    "bytes": crate::ecapa_conformance::ECAPA_PACKAGE_BYTES,
                    "sha256": crate::ecapa_conformance::ECAPA_PACKAGE_SHA256,
                    "validation": "sha256_and_tensor_contract_before_inference",
                    "redistribution": "operator_local_not_published",
                    "license": "Apache-2.0 source model",
                },
                "next_command": "fw robot-docs guide",
            },
            {
                "id": crate::sortformer_conformance::SORTFORMER_MODEL_ID,
                "revision": crate::sortformer_conformance::SORTFORMER_MODEL_REVISION,
                "kind": "streaming_speaker_diarization",
                "tasks": ["speaker_activity", "overlap", "speaker_turns"],
                "runtime_status": if sortformer_available { "native_default_ready_capped_four_lanes" } else { "native_default_missing_artifact" },
                "installed": sortformer_available,
                "certification": crate::sortformer_conformance::SORTFORMER_CERTIFICATION_STATUS,
                "speaker_lane_capacity": 4,
                "capacity_semantics": "four_lane_capped_output_true_speaker_count_unknown",
                "auto_routing_status": "owner_directed_native_default_accuracy_certification_pending",
                "artifact": {
                    "format": "safetensors_f32",
                    "bytes": crate::sortformer_conformance::SORTFORMER_PACKAGE_BYTES,
                    "sha256": crate::sortformer_conformance::SORTFORMER_PACKAGE_SHA256,
                    "receipt_schema": crate::sortformer_conformance::SORTFORMER_RECEIPT_SCHEMA,
                    "receipt_sha256": crate::sortformer_conformance::SORTFORMER_CONVERSION_RECEIPT_SHA256,
                    "validation": "compiled_receipt_and_package_trust_roots_before_inference",
                    "artifact_version": crate::model_distribution::SORTFORMER_ARTIFACT_VERSION,
                    "redistribution": crate::model_distribution::SORTFORMER_DISTRIBUTION_POLICY,
                    "license": "NVIDIA Open Model License",
                    "license_url": crate::sortformer_conformance::SORTFORMER_LICENSE_URL,
                    "required_notice": crate::model_distribution::SORTFORMER_REQUIRED_NOTICE,
                },
                "next_command": if sortformer_available {
                    "fw robot run --input AUDIO"
                } else {
                    "fw pull sortformer --json"
                },
            }
        ],
    }))
}

/// Produce detect-only installation diagnostics and exact next commands.
#[must_use]
pub fn doctor_report_value(db_path: &Path) -> serde_json::Value {
    doctor_report_value_with_cancel(db_path, || false)
        .expect("an uncancelled doctor report must not be interrupted")
}

/// Cancellation-correct form of [`doctor_report_value`].
pub fn doctor_report_value_with_cancel<F>(
    db_path: &Path,
    is_cancelled: F,
) -> FwResult<serde_json::Value>
where
    F: Fn() -> bool + Sync,
{
    let health = build_health_report(db_path);
    let health_value = health_report_value(&health);
    let models = models_report_value_with_cancel(is_cancelled)?;
    let whisper_ready = models["models"]
        .as_array()
        .and_then(|entries| {
            entries
                .iter()
                .find(|entry| entry["id"] == "native-whisper-ggml")
        })
        .and_then(|entry| entry["default_release_package_installed"].as_bool())
        .unwrap_or(false);
    let sortformer_ready = models["models"]
        .as_array()
        .and_then(|entries| {
            entries
                .iter()
                .find(|entry| entry["id"] == crate::sortformer_conformance::SORTFORMER_MODEL_ID)
        })
        .and_then(|entry| entry["installed"].as_bool())
        .unwrap_or(false);
    let default_pipeline_ready = whisper_ready && sortformer_ready;
    let fast_lane_installed = |id: &str| -> bool {
        models["models"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|entry| entry["id"] == id)
            .and_then(|entry| entry["installed"].as_bool())
            .unwrap_or(false)
    };
    let tiny_en_ready = fast_lane_installed("native-whisper-tiny-en-fast-lane");
    let tiny_ready = fast_lane_installed("native-whisper-tiny-fast-lane");

    let mut recommendations = Vec::new();
    if default_pipeline_ready {
        recommendations.push(json!({
            "reason": "both verified native default model packages are present; execution remains the runtime proof",
            "command": "fw robot run --input AUDIO",
        }));
    } else {
        recommendations.push(json!({
            "reason": "one or both verified native default model packages are missing",
            "command": "fw pull all --json",
        }));
    }
    if !health.database.available {
        recommendations.push(json!({
            "reason": "the configured persistence path is not ready",
            "command": "fw transcribe --input AUDIO --no-persist --json",
        }));
    }
    if !health.ffmpeg.available {
        recommendations.push(json!({
            "reason": "ffmpeg is optional for common audio but required for video and exotic codecs",
            "command": "fw capabilities --json",
        }));
    }
    if !sortformer_ready {
        recommendations.push(json!({
            "reason": "the native default Sortformer diarization package is not cached",
            "command": "fw pull sortformer --json",
        }));
    }
    if !tiny_ready {
        recommendations.push(json!({
            "reason": "the multilingual fast-lane package for `fw robot listen` is not cached (sessions fall back to the turbo model with the confirm lane disabled)",
            "command": "fw pull tiny --json",
        }));
    }

    Ok(json!({
        "schema_version": "franken-whisper-doctor-v1",
        "mode": "detect_only",
        "mutations_performed": false,
        "runtime_probe_performed": false,
        "operationally_verified": false,
        "readiness_authority": "static_preflight_not_transcription_proof",
        "ready": default_pipeline_ready,
        "status": if default_pipeline_ready { "preflight_ready_unverified" } else { "action_required" },
        "checks": {
            "native_whisper": if whisper_ready { "ready" } else { "not_cached_run_fw_pull_whisper" },
            "persistence": if health.database.available { "ready" } else { "optional_unavailable" },
            "ffmpeg_fallback": if health.ffmpeg.available { "ready" } else { "optional_unavailable" },
            "sortformer": if sortformer_ready {
                "native_default_ready_accuracy_certification_pending"
            } else {
                "not_cached_run_fw_pull_sortformer"
            },
        },
        "listen_ready": {
            "fast_lane_tiny_en": tiny_en_ready,
            "fast_lane_tiny": tiny_ready,
            "quality_model": whisper_ready,
            "status": if tiny_en_ready && tiny_ready && whisper_ready {
                "preflight_ready_unverified"
            } else if whisper_ready {
                "degraded_fast_model_fallback_available"
            } else {
                "action_required"
            },
        },
        "health": health_value,
        "model_registry": models,
        "recommendations": recommendations,
    }))
}

/// Single-round-trip orientation payload for software agents.
#[must_use]
pub fn triage_report_value(db_path: &Path) -> serde_json::Value {
    triage_report_value_with_cancel(db_path, || false)
        .expect("an uncancelled triage report must not be interrupted")
}

/// Cancellation-correct form of [`triage_report_value`].
pub fn triage_report_value_with_cancel<F>(
    db_path: &Path,
    is_cancelled: F,
) -> FwResult<serde_json::Value>
where
    F: Fn() -> bool + Sync,
{
    let doctor = doctor_report_value_with_cancel(db_path, is_cancelled)?;
    let ready = doctor["ready"].as_bool().unwrap_or(false);
    let model_entries = doctor["model_registry"]["models"]
        .as_array()
        .map_or(0, Vec::len);
    Ok(json!({
        "schema_version": "franken-whisper-triage-v1",
        "quick_ref": {
            "version": env!("CARGO_PKG_VERSION"),
            "ready": ready,
            "status": doctor["status"],
            "model_entries": model_entries,
            "next_command": doctor["recommendations"][0]["command"],
        },
        "doctor": doctor,
        "commands": {
            "capabilities": "fw capabilities --json",
            "models": "fw models --json",
            "schema": "fw robot schema",
            "backends": "fw robot backends",
            "guide": "fw robot-docs guide",
        },
        "process_exit_codes": crate::error::PROCESS_EXIT_CODES
            .iter()
            .map(|(code, name, meaning)| json!({"code": code, "name": name, "meaning": meaning}))
            .collect::<Vec<_>>(),
    }))
}

/// Compact built-in handbook that remains available in binary-only installs.
#[must_use]
pub const fn robot_docs_guide() -> &'static str {
    "# FrankenWhisper agent guide\n\n\
1. Run `fw robot triage` for live readiness and the next exact command.\n\
2. Run `fw models --json` to verify the native Whisper and Sortformer packages.\n\
3. Use `fw robot run --input AUDIO` for native ASR plus native diarization.\n\
4. Parse stdout only as JSON/NDJSON; diagnostics and tracing belong on stderr.\n\
5. On failure, branch on the stable `FW-*` code from `fw capabilities --json`.\n\
6. Run `fw pull all --json` to provision both hash-pinned native default packages.\n\
7. The installer does this automatically; inference itself never accesses the network.\n\
8. Curate the YouTube catalog with `fw youtube search QUERY` (deduped JSON hits;\n\
   `--flat` for cheap sweeps) and `fw youtube enrich URL_OR_ID...`; ingestion is\n\
   `fw youtube run --url URL` (`--robot` streams per-video NDJSON events;\n\
   `--json-summary` prints one final JSON blob).\n\
9. Batch many files in one process (the model loads once): repeat `--input` or\n\
   pass `--inputs-from LIST` (one path per line, `-` = stdin). `fw transcribe\n\
   --inputs-from LIST --json` prints one NDJSON record per input in input order\n\
   ({index, total, input, status: ok|error, report|error}); `fw robot run` tags\n\
   each input's run_start/run_complete/run_error with `batch` and ends with\n\
   `batch.complete`. A failed input never stops the batch; exit 1 if any failed.\n\
   A single `--input` is a plain run (no batch records), so use `--inputs-from`\n\
   when a list may hold one path. `--timeout` bounds each input, not the batch.\n"
}

/// Emit a single `health.report` NDJSON line to stdout.
pub fn emit_health_report(report: &HealthReport) -> FwResult<()> {
    emit_line(&health_report_value(report))
}

/// Extract acceleration stream ownership/cancellation telemetry from run evidence.
#[must_use]
pub fn acceleration_context_from_evidence(evidence: &[Value]) -> Option<Value> {
    acceleration_context_ref_from_evidence(evidence).cloned()
}

fn acceleration_context_ref_from_evidence(evidence: &[Value]) -> Option<&Value> {
    evidence.iter().rev().find(|entry| {
        let has_stream_owner = entry
            .get("logical_stream_owner_id")
            .and_then(Value::as_str)
            .is_some();
        let has_fence = entry
            .get("cancellation_fence")
            .is_some_and(Value::is_object);
        has_stream_owner && has_fence
    })
}

fn dependency_check_json(check: &DependencyCheck) -> serde_json::Value {
    json!({
        "name": check.name,
        "available": check.available,
        "path": check.path,
        "version": check.version,
        "issues": check.issues,
    })
}

fn health_report_schema_example() -> serde_json::Value {
    json!({
        "event": "health.report",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "ts": "2026-02-22T00:00:00Z",
        "backends": [
            {
                "name": "whisper.cpp",
                "available": true,
                "path": "/usr/local/bin/whisper-cli",
                "version": null,
                "issues": [],
            }
        ],
        "ffmpeg": {
            "name": "ffmpeg",
            "available": true,
            "path": "/usr/bin/ffmpeg",
            "version": null,
            "issues": [],
        },
        "database": {
            "name": "database",
            "available": true,
            "path": "db.sqlite3",
            "version": null,
            "issues": [],
        },
        "resources": {
            "disk_free_bytes": null,
            "disk_total_bytes": null,
            "memory_available_bytes": 8_000_000_000_u64,
            "memory_total_bytes": 16_000_000_000_u64,
        },
        "audio_input": {
            "probed": true,
            "available": true,
            "default_device": "Built-in Microphone",
            "device_count": 1,
            "backend": "cpal",
            "issues": [],
        },
        "overall_status": "ok",
    })
}

#[must_use]
pub fn robot_schema_value() -> serde_json::Value {
    let live_correct_segments = [TranscriptionSegment {
        start_sec: Some(0.0),
        end_sec: Some(1.5),
        text: "hello world".to_owned(),
        speaker: None,
        confidence: Some(0.97),
    }];
    let mut schema = json!({
        "version": ROBOT_SCHEMA_VERSION,
        "schema_version": ROBOT_SCHEMA_VERSION,
        "line_oriented": "ndjson",
        "agent_discovery": {
            "triage": "fw robot triage",
            "capabilities": "fw capabilities --json",
            "models": "fw models --json",
            "doctor": "fw doctor --json",
            "guide": "fw robot-docs guide",
        },
        "error_codes": crate::error::ERROR_CODE_CATALOG
            .iter()
            .map(|(code, recovery)| json!({"code": code, "recovery": recovery}))
            .collect::<Vec<_>>(),
        "events": {
            "run_start": {
                "required": RUN_START_REQUIRED_FIELDS,
                "example": run_start_value(json!({"backend": "auto"})),
            },
            "stage": {
                "required": STAGE_REQUIRED_FIELDS,
                "ordering_contract": {
                    "seq": "strictly increasing per run",
                    "ts": "non-decreasing RFC3339 timestamp per run",
                    "failure_path_example": [
                        "orchestration.budgets",
                        "ingest.start",
                        "ingest.error"
                    ],
                    "cancellation_path_example": [
                        "orchestration.budgets",
                        "orchestration.cancelled"
                    ],
                    "replay_rule": "persisted stage event order must match streamed stage event order",
                },
                "backend_transcript_stream": {
                    "enabled_by": "transcribe_with_stream and ordinary robot run; speculative mode retains its separate protocol",
                    "stage": "backend",
                    "partial_code": "transcript.partial",
                    "partial_payload_required": [
                        "event", "schema_version", "run_id", "seq", "ts", "text",
                        "start_sec", "end_sec", "confidence", "speaker", "attempt",
                        "segment_index", "backend", "implementation", "provisional"
                    ],
                    "delivery": "native engines emit completed ASR windows in source order; native whisper_diarization previews have speaker:null until whole-clip speaker processing; bridge adapters replay completed backend output",
                    "identity": "payload run_id, seq, and ts equal the outer stage envelope",
                    "attempt": "zero-based; advances after a transcript.reset",
                    "segment_index": "zero-based and contiguous within each attempt",
                    "reset_code": "transcript.reset",
                    "reset_payload_required": [
                        "event", "schema_version", "run_id", "seq", "ts", "attempt",
                        "backend", "implementation", "discarded_segments", "reason"
                    ],
                    "reset_rule": "discard all previews for the named attempt before accepting any replacement attempt",
                    "authority": "previews precede postprocessing; run_complete replaces them with the final transcript and segments; run_error never commits previews",
                },
                "speculative_transcript_stream": {
                    "enabled_by": "robot run --speculative",
                    "stage": "speculation",
                    "codes": [
                        "transcript.partial", "transcript.confirm", "transcript.retract",
                        "transcript.correct", "transcript.speculation_stats"
                    ],
                    "payload": "the catalog event named by code; robot run never emits these as events of their own",
                },
                "example": json!({
                    "event": "stage",
                    "schema_version": ROBOT_SCHEMA_VERSION,
                    "run_id": "run-123",
                    "seq": 1,
                    "ts": "2026-02-22T00:00:00Z",
                    "stage": "ingest",
                    "code": "ingest.start",
                    "message": "materializing input",
                    "payload": {"input": "..."},
                }),
            },
            "run_complete": {
                "required": RUN_COMPLETE_REQUIRED_FIELDS,
                "example": json!({
                    "event": "run_complete",
                    "schema_version": ROBOT_SCHEMA_VERSION,
                    "run_id": "run-123",
                    "trace_id": "00000000000000000000000000000000",
                    "started_at": "2026-02-22T00:00:00Z",
                    "finished_at": "2026-02-22T00:00:02Z",
                    "backend": "whisper_cpp",
                    "language": "en",
                    "transcript": "hello world",
                    "segments": [],
                    "acceleration": {
                        "backend": "none",
                        "input_values": 0,
                        "normalized_confidences": false,
                        "pre_mass": null,
                        "post_mass": null,
                        "notes": ["no segments available for acceleration"],
                    },
                    "diarization": null,
                    "acceleration_context": {
                        "logical_stream_owner_id": "trace:acceleration:none:cpu",
                        "logical_stream_kind": "cpu_lane",
                        "acceleration_backend": "none",
                        "mode": "cpu_normalization",
                        "cancellation_fence": {"status": "open"}
                    },
                    "warnings": [],
                    "evidence": [],
                }),
            },
            "run_error": {
                "required": RUN_ERROR_REQUIRED_FIELDS,
                "recovery": {
                    "field": "recovery",
                    "schema_version": "franken-whisper-recoverable-transcript-v1",
                    "status": "incomplete",
                    "description": "Optional last completed transcription snapshot when a later stage fails. The run remains failed; failed_stage and completed_stage identify its boundary. No successful persistence, final report, or artifact publication is implied.",
                },
                "example": run_error_value("backend failed", "FW-BACKEND-UNAVAILABLE"),
            },
            "backends.discovery": {
                "required": BACKENDS_DISCOVERY_REQUIRED_FIELDS,
                "example": json!({
                    "event": "backends.discovery",
                    "schema_version": ROBOT_SCHEMA_VERSION,
                    "backends": [
                        {
                            "name": "whisper.cpp",
                            "kind": "whisper_cpp",
                            "available": true,
                            "capabilities": {
                                "supports_diarization": false,
                                "supports_translation": true,
                                "supports_word_timestamps": true,
                                "supports_gpu": true,
                                "supports_streaming": false,
                            }
                        }
                    ]
                }),
            },
            "routing_decision": {
                "required": ROUTING_DECISION_REQUIRED_FIELDS,
                "example": json!({
                    "event": "routing_decision",
                    "schema_version": ROBOT_SCHEMA_VERSION,
                    "run_id": "run-123",
                    "ts": "2026-02-22T00:00:00Z",
                    "code": "backend.routing.decision_contract",
                    "decision_id": "dec-123",
                    "chosen_action": "try_whisper_cpp",
                    "calibration_score": 0.82,
                    "e_process": 1.4,
                    "fallback_active": false,
                    "recommended_order": ["whisper_cpp", "insanely_fast", "whisper_diarization"],
                    "mode": "adaptive",
                }),
            },
            "routing_history.complete": {
                "required": ROUTING_HISTORY_COMPLETE_REQUIRED_FIELDS,
                "terminal": true,
                "example": routing_history_complete_value(12),
            },
            "transcript.partial": {
                "required": TRANSCRIPT_PARTIAL_REQUIRED_FIELDS,
                "example": json!({
                    "event": "transcript.partial",
                    "schema_version": ROBOT_SCHEMA_VERSION,
                    "run_id": "run-123",
                    "seq": 0,
                    "ts": "2026-02-22T00:00:01Z",
                    "text": "hello world",
                    "start_sec": 0.0,
                    "end_sec": 1.5,
                    "confidence": 0.95,
                    "speaker": "SPEAKER_00",
                }),
            },
            "transcript.confirm": {
                "required": TRANSCRIPT_CONFIRM_REQUIRED_FIELDS,
                "example": json!({
                    "event": "transcript.confirm",
                    "schema_version": ROBOT_SCHEMA_VERSION,
                    "run_id": "run-123",
                    "seq": 0,
                    "window_id": 42,
                    "quality_model_id": "whisper-large",
                    "drift": {
                        "wer_approx": 0.0,
                        "confidence_delta": 0.05,
                        "segment_count_delta": 0,
                        "text_edit_distance": 0,
                    },
                    "latency_ms": 210,
                    "ts": "2026-02-22T00:00:01Z",
                }),
                "live_variant": {
                    "emitted_by": "fw robot listen confirm lane, after the utterance's utterance_end",
                    "keyed_by": "utterance_id",
                    "required": LISTEN_TRANSCRIPT_CONFIRM_REQUIRED_FIELDS,
                    "confidence_delta": {
                        "type": ["number", "null"],
                        "description": "Measured absolute segment-mean confidence difference; null when either lane lacks complete confidence evidence. Text tolerances still apply.",
                    },
                    "example": listen_transcript_confirm_value(
                        "run-123", 7, "2026-02-22T00:00:04Z", 1, "large-v3-turbo", 0.0, 0.03, 0, 812,
                    ),
                },
            },
            "transcript.retract": {
                "required": TRANSCRIPT_RETRACT_REQUIRED_FIELDS,
                "example": json!({
                    "event": "transcript.retract",
                    "schema_version": ROBOT_SCHEMA_VERSION,
                    "run_id": "run-123",
                    "retracted_seq": 0,
                    "window_id": 42,
                    "reason": "quality_correction",
                    "quality_model_id": "whisper-large",
                    "ts": "2026-02-22T00:00:01Z",
                }),
            },
            "transcript.correct": {
                "required": TRANSCRIPT_CORRECT_REQUIRED_FIELDS,
                "example": json!({
                    "event": "transcript.correct",
                    "schema_version": ROBOT_SCHEMA_VERSION,
                    "run_id": "run-123",
                    "correction_id": 7,
                    "replaces_seq": 0,
                    "window_id": 42,
                    "segments": [{
                        "start_sec": 0.0,
                        "end_sec": 1.5,
                        "text": "hello world",
                        "speaker": "SPEAKER_00",
                        "confidence": 0.97,
                    }],
                    "quality_model_id": "whisper-large",
                    "drift": {
                        "wer_approx": 0.25,
                        "confidence_delta": 0.12,
                        "segment_count_delta": 0,
                        "text_edit_distance": 2,
                    },
                    "latency_ms": 210,
                    "ts": "2026-02-22T00:00:01Z",
                }),
                "live_variant": {
                    "emitted_by": "fw robot listen confirm lane, after the utterance's utterance_end",
                    "keyed_by": "utterance_id",
                    "required": LISTEN_TRANSCRIPT_CORRECT_REQUIRED_FIELDS,
                    "confidence_delta": {
                        "type": ["number", "null"],
                        "description": "Measured absolute segment-mean confidence difference; null when either lane lacks complete confidence evidence. Text tolerances still apply.",
                    },
                    "example": listen_transcript_correct_value(
                        "run-123",
                        8,
                        "2026-02-22T00:00:05Z",
                        1,
                        0,
                        &live_correct_segments,
                        "large-v3-turbo",
                        0.25,
                        0.12,
                        2,
                        1930,
                    ),
                },
            },
            "transcript.speculation_stats": {
                "required": SPECULATION_STATS_REQUIRED_FIELDS,
                "example": json!({
                    "event": "transcript.speculation_stats",
                    "schema_version": ROBOT_SCHEMA_VERSION,
                    "run_id": "run-123",
                    "windows_processed": 42,
                    "corrections_emitted": 10,
                    "confirmations_emitted": 32,
                    "correction_rate": 0.2381,
                    "mean_fast_latency_ms": 48.5,
                    "mean_quality_latency_ms": 207.4,
                    "current_window_size_ms": 3000,
                    "mean_drift_wer": 0.11,
                    "ts": "2026-02-22T00:00:02Z",
                }),
            },
            "listen.device": {
                "required": LISTEN_DEVICE_REQUIRED_FIELDS,
                "example": listen_device_value(&crate::capture::InputDeviceInfo {
                    name: "Built-in Microphone".to_owned(),
                    is_default: true,
                    default_sample_rate_hz: Some(48_000),
                    default_channels: Some(2),
                }),
            },
            "listen.session_start": {
                "required": LISTEN_SESSION_START_REQUIRED_FIELDS,
                "lifecycle_contract": {
                    "identifier": "run_id is the only id; a live session IS a run; utterance_id (u32 from 1) is the sub-grouping key",
                    "terminals": "success streams end with listen.session_stats {final:true}; fatal streams end with run_error (final stats best-effort before it)",
                    "never_emitted": ["run_start", "run_complete"],
                },
                "example": listen_session_start_value("run-123", 0, "2026-02-22T00:00:00Z", &ListenSessionInfo {
                    source: "mic".into(),
                    capture_backend: "cpal".into(),
                    device: "<default>".into(),
                    sample_rate_hz: 48_000,
                    fast_model: "tiny.en".into(),
                    quality_model: Some("large-v3-turbo".into()),
                    policy: "alignatt".into(),
                    step_ms: 300,
                    partials: true,
                    vad: json!({"min_speech_ms": 250, "endpoint_ms": 600, "gate_db": 9}),
                    diarization: None,
                }),
            },
            "speech_started": {
                "required": SPEECH_STARTED_REQUIRED_FIELDS,
                "example": speech_started_value("run-123", 3, "2026-02-22T00:00:01Z", 1, 1.24),
            },
            "transcript.delta": {
                "required": TRANSCRIPT_DELTA_REQUIRED_FIELDS,
                "append_only_contract": "concatenating an utterance's deltas yields its committed transcript; committed text is never rewritten by later deltas (mutable previews live in transcript.partial)",
                "example": transcript_delta_value("run-123", 4, "2026-02-22T00:00:02Z", 1, "hello world", 1.24, 2.06, 3, Some(0.91)),
            },
            "utterance_end": {
                "description": "Closes one utterance. A capture_gap reason means missing source audio ended continuity; later speech opens a new utterance on the original source timeline.",
                "required": UTTERANCE_END_REQUIRED_FIELDS,
                "reasons": ["endpoint", "timeout", "max_len", "session_end", "capture_gap"],
                "text_cap_bytes": UTTERANCE_END_TEXT_CAP_BYTES,
                "example": utterance_end_value("run-123", 6, "2026-02-22T00:00:03Z", 1, UtteranceEndReason::Endpoint, 1.24, 2.80, "hello world again", 2),
            },
            "listen.warning": {
                "required": LISTEN_WARNING_REQUIRED_FIELDS,
                "example": listen_warning_value("run-123", 7, "2026-02-22T00:00:04Z", "capture_overrun", json!({"cumulative_frames_dropped": 4800})),
            },
            "listen.session_stats": {
                "required": LISTEN_SESSION_STATS_REQUIRED_FIELDS,
                "heartbeat_contract": "periodic emissions (final:false) double as a liveness heartbeat during silence; the success terminal is the final:true emission",
                "latency_contract": listen_latency_contract_value(),
                "example": listen_session_stats_value("run-123", 9, "2026-02-22T00:00:30Z", &ListenSessionStats {
                    audio_sec: 28.7,
                    wall_sec: 30.0,
                    deltas: 14,
                    utterances: 3,
                    capture_overruns: 0,
                    mean_step_latency_ms: 62.0,
                    p95_step_latency_ms: 118.0,
                    ttft_ms: Some(410.0),
                    policy_holdbacks: 9,
                    confirmations_emitted: 2,
                    corrections_emitted: 1,
                    confirm_lag_p50_ms: Some(812.0),
                    confirm_lag_p95_ms: Some(1930.0),
                    confirm_lag_max_ms: Some(2100.0),
                    controllers: Some(serde_json::json!({
                        "step_ms": { "enabled": true, "current": 300 },
                        "holdback_frames": { "enabled": true, "current": 10 },
                    })),
                }, false),
            },
            "listen.controller": {
                "required": LISTEN_CONTROLLER_REQUIRED_FIELDS,
                "default_on": false,
                "contract": "bounded adaptive cadence/holdback decision with Brier-gated deterministic fallback",
                "example": listen_controller_value("run-123", 8, "2026-02-22T00:00:12Z", &crate::listen::AdaptiveControllerEntry {
                    controller: "step_ms",
                    from: 300,
                    to: 350,
                    reason: "overrun_pressure".to_owned(),
                    brier: 0.12,
                    observations: 12,
                    fallback_active: false,
                }),
            },
            "diarization.update": {
                "required": LISTEN_DIARIZATION_UPDATE_REQUIRED_FIELDS,
                "default_on": false,
                "contract": "contiguous finalized coverage of received session PCM; independent of append-only text; four anonymous model lanes, with overlap preserved",
                "example": listen_diarization_update_value(
                    "run-123", 10, "2026-02-22T00:00:31Z",
                    &crate::listen_diarization::ListenDiarizationCoverage {
                        revision: 1,
                        start_sample: 0,
                        end_sample: 435_200,
                        turns: vec![crate::listen_diarization::ListenDiarizationTurn {
                            start_sample: 20_480,
                            end_sample: 44_800,
                            speaker: 0,
                        }],
                    },
                ),
            },
            "health.report": {
                "required": HEALTH_REPORT_REQUIRED_FIELDS,
                "example": health_report_schema_example(),
            },
        }
    });
    insert_batch_schema(&mut schema);
    let serde_json::Value::Object(youtube_events) = youtube_event_schema_value() else {
        unreachable!("youtube schema events are constructed as an object")
    };
    let events = schema["events"]
        .as_object_mut()
        .expect("robot schema events must be an object");
    let health_report = events
        .remove("health.report")
        .expect("robot schema includes the health report event");
    events.extend(youtube_events);
    events.insert("health.report".to_owned(), health_report);
    schema
}

/// Batch-mode schema additions (bd-batch-transcribe-rraf): the optional
/// `batch` object on a batch input's run_start / run_complete / run_error,
/// and the `batch.complete` terminal.
fn insert_batch_schema(schema: &mut Value) {
    let batch_field = json!({
        "batch": {
            "present": "only when the run is one input of a batch (`--inputs-from` or repeated `--input`)",
            "fields": {
                "index": "zero-based input position",
                "total": "number of inputs in the batch",
                "input": "the input path as given (a non-UTF-8 path is converted lossily; match by index)",
            },
        },
    });
    let events = schema["events"]
        .as_object_mut()
        .expect("robot schema events must be an object");
    for event in ["run_start", "run_complete", "run_error"] {
        if let Some(entry) = events.get_mut(event).and_then(Value::as_object_mut) {
            entry.insert("optional".to_owned(), batch_field.clone());
        }
    }
    events.insert(
        "batch.complete".to_owned(),
        json!({
            "required": BATCH_COMPLETE_REQUIRED_FIELDS,
            "terminal": true,
            "statuses": {
                "ok": "every input succeeded",
                "incomplete": "at least one input failed (process exit 1)",
                "cancelled": "interrupted by Ctrl+C (process exit 130), whether or not inputs were left unattempted",
            },
            "optional": {
                "code": "present unless status is ok: FW-BATCH-INCOMPLETE (incomplete) or FW-CANCELLED (cancelled)",
            },
            "not_emitted_when": "the whole batch is invalid before any input runs (shared flags, unreadable list): the stream is run_start then run_error",
            "example": batch_complete_value(&BatchTally {
                total: 3,
                succeeded: 2,
                failed: 1,
                interrupted: false,
            }),
        }),
    );
}

fn youtube_event_schema_value() -> serde_json::Value {
    json!({
        "youtube.run_start": {
            "required": YOUTUBE_RUN_START_REQUIRED_FIELDS,
            "example": {
                "event": "youtube.run_start",
                "schema_version": ROBOT_SCHEMA_VERSION,
                "run_id": "yt-run-123",
                "seq": 1,
                "ts": "2026-06-07T00:00:00Z",
                "output_dir": "youtube_transcripts",
                "n_urls": 1,
                "batch_file": null,
                "concurrency": 3,
                "batch_size": 0,
                "backend": "auto",
                "model": "tiny.en",
                "language": null,
                "diarize": true,
                "keep_audio": true,
                "retry_failed": true,
                "abort_on_error": false,
            },
        },
        "youtube.discovered": {
            "required": YOUTUBE_DISCOVERED_REQUIRED_FIELDS,
            "example": {
                "event": "youtube.discovered",
                "schema_version": ROBOT_SCHEMA_VERSION,
                "run_id": "yt-run-123",
                "seq": 2,
                "ts": "2026-06-07T00:00:01Z",
                "id": "jNQXAC9IVRw",
                "title": "Me at the zoo",
                "url": "https://www.youtube.com/watch?v=jNQXAC9IVRw",
            },
        },
        "youtube.downloading": {
            "required": YOUTUBE_DOWNLOADING_REQUIRED_FIELDS,
            "example": {
                "event": "youtube.downloading",
                "schema_version": ROBOT_SCHEMA_VERSION,
                "run_id": "yt-run-123",
                "seq": 3,
                "ts": "2026-06-07T00:00:02Z",
                "id": "jNQXAC9IVRw",
            },
        },
        "youtube.downloaded": {
            "required": YOUTUBE_DOWNLOADED_REQUIRED_FIELDS,
            "example": {
                "event": "youtube.downloaded",
                "schema_version": ROBOT_SCHEMA_VERSION,
                "run_id": "yt-run-123",
                "seq": 4,
                "ts": "2026-06-07T00:00:03Z",
                "id": "jNQXAC9IVRw",
                "audio_path": "youtube_transcripts/audio/jNQXAC9IVRw.webm",
                "bytes": 123456,
                "reused": false,
            },
        },
        "youtube.transcribing": {
            "required": YOUTUBE_TRANSCRIBING_REQUIRED_FIELDS,
            "example": {
                "event": "youtube.transcribing",
                "schema_version": ROBOT_SCHEMA_VERSION,
                "run_id": "yt-run-123",
                "seq": 5,
                "ts": "2026-06-07T00:00:04Z",
                "id": "jNQXAC9IVRw",
            },
        },
        "youtube.done": {
            "required": YOUTUBE_DONE_REQUIRED_FIELDS,
            "example": {
                "event": "youtube.done",
                "schema_version": ROBOT_SCHEMA_VERSION,
                "run_id": "yt-run-123",
                "seq": 6,
                "ts": "2026-06-07T00:00:05Z",
                "id": "jNQXAC9IVRw",
                "md_path": "youtube_transcripts/20050424_me_at_the_zoo_jNQXAC9IVRw.md",
                "json_path": "youtube_transcripts/20050424_me_at_the_zoo_jNQXAC9IVRw.json",
                "wall_ms": 480,
                "rtf": 0.025,
            },
        },
        "youtube.skipped": {
            "required": YOUTUBE_SKIPPED_REQUIRED_FIELDS,
            "example": {
                "event": "youtube.skipped",
                "schema_version": ROBOT_SCHEMA_VERSION,
                "run_id": "yt-run-123",
                "seq": 7,
                "ts": "2026-06-07T00:00:06Z",
                "id": "jNQXAC9IVRw",
                "reason": "already_done",
            },
        },
        "youtube.failed": {
            "required": YOUTUBE_FAILED_REQUIRED_FIELDS,
            "example": {
                "event": "youtube.failed",
                "schema_version": ROBOT_SCHEMA_VERSION,
                "run_id": "yt-run-123",
                "seq": 8,
                "ts": "2026-06-07T00:00:07Z",
                "id": "jNQXAC9IVRw",
                "title": "Me at the zoo",
                "error": "download failed",
                "attempts": 1,
            },
        },
        "youtube.source_failed": {
            "required": YOUTUBE_SOURCE_FAILED_REQUIRED_FIELDS,
            "example": {
                "event": "youtube.source_failed",
                "schema_version": ROBOT_SCHEMA_VERSION,
                "run_id": "yt-run-123",
                "seq": 9,
                "ts": "2026-06-07T00:00:08Z",
                "kind": "url",
                "input": "invalid-url",
                "code": "FW-INVALID-REQUEST",
                "error": "invalid request: not a recognized URL",
            },
        },
        "youtube.run_complete": {
            "required": YOUTUBE_RUN_COMPLETE_REQUIRED_FIELDS,
            "terminal": true,
            "example": {
                "event": "youtube.run_complete",
                "schema_version": ROBOT_SCHEMA_VERSION,
                "run_id": "yt-run-123",
                "seq": 9,
                "ts": "2026-06-07T00:00:08Z",
                "done": ["jNQXAC9IVRw"],
                "skipped": [],
                "failed": [],
                "cancelled": false,
            },
        },
    })
}

/// Draft 2020-12 JSON Schema for the robot NDJSON stream, generated from the
/// event catalog in [`robot_schema_value`] (bd-robot-event-schema-fixture-stale-t8la).
///
/// `tests/fixtures/schemas/robot_event_schema.json` is this value,
/// pretty-printed; `tests/cli_integration.rs` checks the file against it and
/// validates real `fw robot run` streams (single input, batch, error) with it.
///
/// Every catalog event gets a definition carrying its `*_REQUIRED_FIELDS`, its
/// `event` constant and `schema_version`. The `fw robot run` events
/// (`run_start`, `stage`, `run_complete`, `run_error`, `batch.complete`) and
/// `diarization.update` are closed: every emitted field is typed here, so a field added to
/// an emitter fails validation until it is described. `run_error.code` is the
/// [`crate::error::ERROR_CODE_CATALOG`] family ([`FwError::error_code`]).
/// The other events (listen, youtube, routing, health, discovery) are checked
/// for their required fields and stay open beyond them. An event whose catalog
/// entry has a `live_variant` (`transcript.confirm`, `transcript.correct`)
/// accepts either shape: the speculative-window one or the live confirm lane's
/// utterance-keyed one.
///
/// Only these keywords are used, so a small validator can check all of them:
/// `$schema`, `title`, `description`, `version` (annotations), `oneOf`,
/// `$ref`, `$defs`, `type`, `const`, `enum`, `required`, `properties`,
/// `additionalProperties`, `items`, `minimum`.
#[must_use]
pub fn robot_event_json_schema() -> Value {
    let catalog = robot_schema_value();
    let events = catalog["events"]
        .as_object()
        .expect("robot schema events must be an object");
    let error_codes: Vec<&str> = crate::error::ERROR_CODE_CATALOG
        .iter()
        .map(|(code, _)| *code)
        .collect();
    let mut defs = Map::new();
    let mut one_of = Vec::new();
    for (name, entry) in events {
        let mut properties = Map::new();
        properties.insert("event".to_owned(), json!({ "const": name }));
        properties.insert(
            "schema_version".to_owned(),
            json!({ "const": ROBOT_SCHEMA_VERSION }),
        );
        let closed = match run_event_properties(name, &error_codes) {
            Some(fields) => {
                properties.extend(fields);
                true
            }
            None => false,
        };
        let mut definition = Map::new();
        if let Some(description) = entry.get("description") {
            definition.insert("description".to_owned(), description.clone());
        }
        definition.insert("type".to_owned(), json!("object"));
        definition.insert("required".to_owned(), entry["required"].clone());
        definition.insert("properties".to_owned(), json!(properties));
        definition.insert("additionalProperties".to_owned(), json!(!closed));
        let definition = Value::Object(definition);
        // `transcript.confirm` / `transcript.correct` have two shapes: the
        // speculative-window one above and the live confirm lane's
        // utterance-keyed one (`fw robot listen`).
        let definition = match entry.get("live_variant") {
            Some(live) => json!({
                "description": format!(
                    "{name}: the speculative-window form, or the live form ({})",
                    live["emitted_by"].as_str().unwrap_or_default()
                ),
                "oneOf": [
                    definition,
                    {
                        "type": "object",
                        "required": live["required"],
                        "properties": properties,
                        "additionalProperties": !closed,
                    },
                ],
            }),
            None => definition,
        };
        defs.insert(name.clone(), definition);
        one_of.push(json!({ "$ref": format!("#/$defs/{name}") }));
    }
    defs.insert(
        "batch".to_owned(),
        json!({
            "description": "present only on run_start / run_complete / run_error of one batch input",
            "type": "object",
            "required": ["index", "total", "input"],
            "properties": {
                "index": { "type": "integer", "minimum": 0 },
                "total": { "type": "integer", "minimum": 0 },
                "input": { "type": "string" },
            },
            "additionalProperties": false,
        }),
    );
    defs.insert(
        "segment".to_owned(),
        json!({
            "type": "object",
            "required": ["start_sec", "end_sec", "text", "speaker", "confidence"],
            "properties": {
                "start_sec": { "type": ["number", "null"] },
                "end_sec": { "type": ["number", "null"] },
                "text": { "type": "string" },
                "speaker": { "type": ["string", "null"] },
                "confidence": { "type": ["number", "null"] },
            },
            "additionalProperties": false,
        }),
    );
    defs.insert(
        "recoverable_transcript".to_owned(),
        json!({
            "description": "Explicitly incomplete transcription retained after a later pipeline failure; never a completed run report.",
            "type": "object",
            "required": [
                "schema_version", "status", "run_id", "failed_stage", "completed_stage",
                "backend", "language", "transcript", "segments",
            ],
            "properties": {
                "schema_version": { "const": "franken-whisper-recoverable-transcript-v1" },
                "status": { "const": "incomplete" },
                "run_id": { "type": "string" },
                "failed_stage": { "type": "string" },
                "completed_stage": { "type": "string" },
                "backend": { "type": "string" },
                "language": { "type": ["string", "null"] },
                "transcript": { "type": "string" },
                "segments": { "type": "array", "items": { "$ref": "#/$defs/segment" } },
            },
            "additionalProperties": false,
        }),
    );
    defs.insert(
        "diarization_turn".to_owned(),
        json!({
            "type": "object",
            "required": ["start_sample", "end_sample", "t0_sec", "t1_sec", "speaker"],
            "properties": {
                "start_sample": { "type": "integer", "minimum": 0 },
                "end_sample": { "type": "integer", "minimum": 0 },
                "t0_sec": { "type": "number", "minimum": 0 },
                "t1_sec": { "type": "number", "minimum": 0 },
                "speaker": { "enum": ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_03"] },
            },
            "additionalProperties": false,
        }),
    );
    defs.insert(
        "acceleration_report".to_owned(),
        json!({
            "type": ["object", "null"],
            "required": [
                "backend",
                "input_values",
                "normalized_confidences",
                "pre_mass",
                "post_mass",
                "notes",
            ],
            "properties": {
                "backend": { "type": "string" },
                "input_values": { "type": "integer", "minimum": 0 },
                "normalized_confidences": { "type": "boolean" },
                "pre_mass": { "type": ["number", "null"] },
                "post_mass": { "type": ["number", "null"] },
                "notes": { "type": "array", "items": { "type": "string" } },
                "raw_confidences": {
                    "description": "the backend's own per-segment confidence before normalization, parallel to segments; omitted when empty",
                    "type": "array",
                    "items": { "type": ["number", "null"] },
                },
            },
            "additionalProperties": false,
        }),
    );
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "franken_whisper robot NDJSON events",
        "description": "Each stdout line of a robot command is one of these events. Generated from `fw robot schema` (src/robot.rs robot_event_json_schema); do not edit by hand.",
        "version": ROBOT_SCHEMA_VERSION,
        "oneOf": one_of,
        "$defs": defs,
    })
}

/// Typed fields of the closed robot events, beyond `event` and
/// `schema_version`; `None` for events with an open field catalog.
fn run_event_properties(name: &str, error_codes: &[&str]) -> Option<Map<String, Value>> {
    let batch = json!({ "$ref": "#/$defs/batch" });
    let string = json!({ "type": "string" });
    let fields = match name {
        "run_start" => json!({
            "request": { "type": "object" },
            "batch": batch,
        }),
        "stage" => json!({
            "run_id": string,
            "seq": { "type": "integer", "minimum": 0 },
            "ts": string,
            "stage": string,
            "code": string,
            "message": string,
            "payload": {},
        }),
        "run_complete" => json!({
            "run_id": string,
            "trace_id": string,
            "started_at": string,
            "finished_at": string,
            "backend": string,
            "language": { "type": ["string", "null"] },
            "transcript": string,
            "segments": { "type": "array", "items": { "$ref": "#/$defs/segment" } },
            "acceleration": { "$ref": "#/$defs/acceleration_report" },
            "diarization": { "type": ["object", "null"] },
            "acceleration_context": { "type": "object" },
            "warnings": { "type": "array", "items": string },
            "evidence": { "type": "array" },
            "batch": batch,
            "reused": { "type": "boolean" },
        }),
        "run_error" => json!({
            "code": { "enum": error_codes },
            "message": string,
            "run_id": string,
            "recovery": { "$ref": "#/$defs/recoverable_transcript" },
            "recovery_artifacts": {
                "type": "object",
                "required": ["artifact_paths", "warnings"],
                "properties": {
                    "artifact_paths": { "type": "array", "items": string },
                    "warnings": { "type": "array", "items": string },
                },
                "additionalProperties": false,
            },
            "clap_error_kind": string,
            "batch": batch,
        }),
        "diarization.update" => json!({
            "run_id": string,
            "seq": { "type": "integer", "minimum": 0 },
            "ts": string,
            "revision": { "type": "integer", "minimum": 1 },
            "sample_rate_hz": { "const": crate::sortformer_inference::SORTFORMER_SAMPLE_RATE_HZ },
            "start_sample": { "type": "integer", "minimum": 0 },
            "end_sample": { "type": "integer", "minimum": 0 },
            "t0_sec": { "type": "number", "minimum": 0 },
            "t1_sec": { "type": "number", "minimum": 0 },
            "turns": { "type": "array", "items": { "$ref": "#/$defs/diarization_turn" } },
            "stability": { "const": "finalized" },
        }),
        "batch.complete" => {
            let tallies = [
                BatchTally {
                    total: 1,
                    succeeded: 1,
                    failed: 0,
                    interrupted: false,
                },
                BatchTally {
                    total: 1,
                    succeeded: 0,
                    failed: 1,
                    interrupted: false,
                },
                BatchTally {
                    total: 1,
                    succeeded: 0,
                    failed: 1,
                    interrupted: true,
                },
            ];
            let statuses: Vec<&str> = tallies.iter().map(BatchTally::status).collect();
            let codes: Vec<&str> = tallies
                .iter()
                .filter_map(|tally| tally.outcome().err().map(|error| error.error_code()))
                .collect();
            let count = json!({ "type": "integer", "minimum": 0 });
            json!({
                "total": count,
                "succeeded": count,
                "failed": count,
                "skipped": count,
                "status": { "enum": statuses },
                "code": { "enum": codes },
                "reused": count,
            })
        }
        _ => return None,
    };
    match fields {
        Value::Object(fields) => Some(fields),
        _ => unreachable!("run event fields are built as an object"),
    }
}

/// Emit one arbitrary NDJSON event value (the live listen driver's sink;
/// same locked-stdout + explicit-flush path every robot event uses).
pub fn emit_event_value(value: &serde_json::Value) -> FwResult<()> {
    emit_line(value)
}

/// Fail with a broken-pipe error once stdout's reader has gone away.
///
/// Otherwise a robot stream learns that its consumer closed the pipe only
/// when an event write fails, and a backend stage writes nothing between
/// `backend.start` and `backend.ok`. The robot receive loops call this on
/// their idle tick, so a closed reader stops the run while the stage is still
/// running instead of after it. A pipe whose read end is closed reports
/// POLLERR on Linux and POLLHUP on macOS, and a socket whose peer has gone
/// reports POLLHUP; an open pipe (even a full one), a terminal or a file
/// reports neither. On other platforms this never fails, and the next event
/// write still notices the closed reader.
pub fn require_stdout_reader() -> FwResult<()> {
    if stdout_reader_gone() {
        return Err(FwError::Io(std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "stdout's reader closed",
        )));
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn stdout_reader_gone() -> bool {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};

    let stdout = std::io::stdout();
    // macOS reports a hang-up only through the events asked for, hence OUT.
    // The zero timeout reads the current state without waiting.
    let mut fds = [PollFd::new(&stdout, PollFlags::OUT)];
    matches!(poll(&mut fds, Some(&Timespec::default())), Ok(ready) if ready > 0)
        && fds[0].revents().intersects(PollFlags::ERR | PollFlags::HUP)
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
fn stdout_reader_gone() -> bool {
    false
}

fn emit_line<T: Serialize>(value: &T) -> FwResult<()> {
    // Stream the JSON straight to a locked stdout instead of allocating an
    // intermediate `String` (+ UTF-8 validation) via `to_string`. The emitted
    // bytes are identical (JSON + '\n'), and the newline flushes the line-buffered
    // handle exactly as `println!` did. ~1.2-1.3x on emission, no per-event
    // allocation (see benches/robot_emit_perf).
    use std::io::Write as _;
    let mut out = std::io::stdout().lock();
    serde_json::to_writer(&mut out, value)?;
    out.write_all(b"\n")?;
    // Explicit flush: real-time consumers (fw robot listen pipes into agents)
    // must never sit behind a buffer regardless of how stdout is wrapped.
    // LineWriter already flushes on '\n' today; this makes the guarantee
    // independent of that implementation detail (bd-rt-events-ghdx).
    out.flush()?;
    Ok(())
}

/// Print one pretty JSON document. A reader that has closed the pipe is an
/// error here, where `println!` would panic.
pub(crate) fn emit_pretty_value<T: Serialize>(value: &T) -> FwResult<()> {
    use std::io::Write as _;
    let mut text = serde_json::to_string_pretty(value)?;
    text.push('\n');
    std::io::stdout().lock().write_all(text.as_bytes())?;
    Ok(())
}

fn run_start_value(request_summary: serde_json::Value) -> serde_json::Value {
    json!({
        "event": "run_start",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "request": request_summary,
    })
}

fn run_error_value(message: &str, code: &str) -> serde_json::Value {
    json!({
        "event": "run_error",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "code": code,
        "message": message,
    })
}

#[derive(Serialize)]
struct BorrowedStage<'a> {
    event: &'static str,
    schema_version: &'static str,
    run_id: &'a str,
    seq: u64,
    ts: &'a str,
    stage: &'a str,
    code: &'a str,
    message: &'a str,
    payload: &'a Value,
}

#[derive(Serialize)]
struct BorrowedRoutingDecision<'a> {
    event: &'static str,
    schema_version: &'static str,
    run_id: &'a str,
    ts: &'a str,
    code: &'a str,
    decision_id: Option<&'a Value>,
    chosen_action: Option<&'a Value>,
    calibration_score: Option<&'a Value>,
    e_process: Option<&'a Value>,
    fallback_active: Option<&'a Value>,
    recommended_order: Option<&'a Value>,
    mode: Option<&'a Value>,
}

impl<'a> BorrowedRoutingDecision<'a> {
    fn new(run_id: &'a str, ts: &'a str, code: &'a str, payload: &'a Value) -> Self {
        Self {
            event: "routing_decision",
            schema_version: ROBOT_SCHEMA_VERSION,
            run_id,
            ts,
            code,
            decision_id: payload.get("decision_id"),
            chosen_action: payload.get("chosen_action"),
            calibration_score: payload.get("calibration_score"),
            e_process: payload.get("e_process"),
            fallback_active: payload.get("fallback_active"),
            recommended_order: payload.get("recommended_order"),
            mode: payload.get("mode"),
        }
    }
}

impl<'a> BorrowedStage<'a> {
    fn new(run_id: &'a str, event: &'a RunEvent) -> Self {
        Self {
            event: "stage",
            schema_version: ROBOT_SCHEMA_VERSION,
            run_id,
            seq: event.seq,
            ts: &event.ts_rfc3339,
            stage: &event.stage,
            code: &event.code,
            message: &event.message,
            payload: &event.payload,
        }
    }
}

#[derive(Serialize)]
struct BorrowedComplete<'a> {
    event: &'static str,
    schema_version: &'static str,
    run_id: &'a str,
    trace_id: &'a str,
    started_at: &'a str,
    finished_at: &'a str,
    backend: BackendKind,
    language: Option<&'a str>,
    transcript: &'a str,
    segments: &'a [TranscriptionSegment],
    acceleration: Option<&'a AccelerationReport>,
    diarization: Option<&'a DiarizationReport>,
    warnings: &'a [String],
    evidence: &'a [Value],
    #[serde(skip_serializing_if = "Option::is_none")]
    acceleration_context: Option<&'a Value>,
    /// Present only on a batch input's `run_complete`.
    #[serde(skip_serializing_if = "Option::is_none")]
    batch: Option<&'a BatchItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reused: Option<bool>,
}

impl<'a> BorrowedComplete<'a> {
    fn new(report: &'a RunReport) -> Self {
        Self {
            event: "run_complete",
            schema_version: ROBOT_SCHEMA_VERSION,
            run_id: &report.run_id,
            trace_id: &report.trace_id,
            started_at: &report.started_at_rfc3339,
            finished_at: &report.finished_at_rfc3339,
            backend: report.result.backend,
            language: report.result.language.as_deref(),
            transcript: &report.result.transcript,
            segments: &report.result.segments,
            acceleration: report.result.acceleration.as_ref(),
            diarization: report.result.diarization.as_ref(),
            warnings: &report.warnings,
            evidence: &report.evidence,
            acceleration_context: acceleration_context_ref_from_evidence(&report.evidence),
            batch: None,
            reused: None,
        }
    }
}

#[cfg(test)]
fn run_stage_value(run_id: &str, event: &RunEvent) -> serde_json::Value {
    json!({
        "event": "stage",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": run_id,
        "seq": event.seq,
        "ts": event.ts_rfc3339,
        "stage": event.stage,
        "code": event.code,
        "message": event.message,
        "payload": event.payload,
    })
}

#[cfg(test)]
fn run_complete_value(report: &RunReport) -> serde_json::Value {
    let mut value = json!({
        "event": "run_complete",
        "schema_version": ROBOT_SCHEMA_VERSION,
        "run_id": report.run_id,
        "trace_id": report.trace_id,
        "started_at": report.started_at_rfc3339,
        "finished_at": report.finished_at_rfc3339,
        "backend": report.result.backend,
        "language": report.result.language,
        "transcript": report.result.transcript,
        "segments": report.result.segments,
        "acceleration": report.result.acceleration,
        "diarization": report.result.diarization,
        "warnings": report.warnings,
        "evidence": report.evidence,
    });
    if let Some(acceleration_context) = acceleration_context_from_evidence(&report.evidence)
        && let Some(object) = value.as_object_mut()
    {
        object.insert("acceleration_context".to_owned(), acceleration_context);
    }
    value
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use serde_json::json;

    use crate::model::{RunEvent, TranscriptionSegment};

    #[allow(clippy::wildcard_imports)]
    use super::{
        LISTEN_CONTROLLER_REQUIRED_FIELDS, LISTEN_DEVICE_REQUIRED_FIELDS,
        LISTEN_SESSION_START_REQUIRED_FIELDS, LISTEN_SESSION_STATS_REQUIRED_FIELDS,
        LISTEN_WARNING_REQUIRED_FIELDS, ListenSessionInfo, ListenSessionStats,
        NdjsonStreamValidator, ROBOT_SCHEMA_VERSION, ROUTING_HISTORY_COMPLETE_REQUIRED_FIELDS,
        SPEECH_STARTED_REQUIRED_FIELDS, StreamOutcome, TRANSCRIPT_DELTA_REQUIRED_FIELDS,
        UTTERANCE_END_REQUIRED_FIELDS, UTTERANCE_END_TEXT_CAP_BYTES, UtteranceEndReason,
        listen_controller_value, listen_device_value, listen_session_start_value,
        listen_session_stats_value, listen_warning_value, routing_history_complete_value,
        speech_started_value, transcript_delta_value, utterance_end_value,
    };

    use super::{
        BorrowedComplete, BorrowedRoutingDecision, BorrowedStage, HEALTH_REPORT_REQUIRED_FIELDS,
        RUN_COMPLETE_REQUIRED_FIELDS, RUN_ERROR_REQUIRED_FIELDS, RUN_START_REQUIRED_FIELDS,
        SPECULATION_STATS_REQUIRED_FIELDS, STAGE_REQUIRED_FIELDS,
        TRANSCRIPT_CONFIRM_REQUIRED_FIELDS, TRANSCRIPT_CORRECT_REQUIRED_FIELDS,
        TRANSCRIPT_PARTIAL_REQUIRED_FIELDS, TRANSCRIPT_RETRACT_REQUIRED_FIELDS,
        owned_run_report_value, robot_schema_value, routing_decision_line, routing_decision_value,
        run_complete_value, run_error_value, run_stage_value, run_start_value,
        transcript_partial_value,
    };

    fn ultra_stress_enabled() -> bool {
        std::env::var("FRANKEN_WHISPER_ULTRA_STRESS").is_ok_and(|value| value == "1")
    }

    const ROBOT_SCHEMA_EVENT_TYPES: [&str; 33] = [
        "run_start",
        "stage",
        "run_complete",
        "run_error",
        "batch.complete",
        "backends.discovery",
        "routing_decision",
        "routing_history.complete",
        "transcript.partial",
        "transcript.confirm",
        "transcript.retract",
        "transcript.correct",
        "transcript.speculation_stats",
        "listen.device",
        "listen.session_start",
        "speech_started",
        "transcript.delta",
        "utterance_end",
        "listen.warning",
        "listen.session_stats",
        "listen.controller",
        "diarization.update",
        "youtube.run_start",
        "youtube.discovered",
        "youtube.downloading",
        "youtube.downloaded",
        "youtube.transcribing",
        "youtube.done",
        "youtube.skipped",
        "youtube.failed",
        "youtube.source_failed",
        "youtube.run_complete",
        "health.report",
    ];

    #[test]
    fn error_envelope_has_terminal_shape() {
        let value = run_error_value("boom", "FW-ROBOT-EXEC");
        assert_eq!(value["event"], "run_error");
        assert_eq!(value["code"], "FW-ROBOT-EXEC");
        assert_eq!(value["message"], "boom");
    }

    #[test]
    fn stage_envelope_preserves_event_payload() {
        let event = RunEvent {
            seq: 7,
            ts_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            stage: "normalize".to_owned(),
            code: "normalize.ok".to_owned(),
            message: "done".to_owned(),
            payload: json!({"duration_seconds": 12.34}),
        };

        let value = run_stage_value("run-xyz", &event);
        assert_eq!(value["event"], "stage");
        assert_eq!(value["run_id"], "run-xyz");
        assert_eq!(value["seq"], 7);
        assert_eq!(value["payload"]["duration_seconds"], 12.34);
    }

    #[test]
    fn stage_envelope_contains_required_fields() {
        let event = RunEvent {
            seq: 1,
            ts_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            stage: "ingest".to_owned(),
            code: "ingest.start".to_owned(),
            message: "begin".to_owned(),
            payload: json!({"input": "file.wav"}),
        };
        let value = run_stage_value("run-123", &event);

        for field in STAGE_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "missing required stage field `{field}`"
            );
        }
    }

    #[test]
    fn run_start_envelope_contains_required_fields() {
        let value = run_start_value(json!({"backend": "auto", "language": "en"}));
        for field in RUN_START_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "run_start missing required field `{field}`"
            );
        }
        assert_eq!(value["event"], "run_start");
    }

    #[test]
    fn run_error_envelope_contains_required_fields() {
        let value = run_error_value("pipeline crashed", "FW-ROBOT-EXEC");
        for field in RUN_ERROR_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "run_error missing required field `{field}`"
            );
        }
        assert_eq!(value["event"], "run_error");
    }

    #[test]
    fn run_complete_envelope_contains_required_fields() {
        use crate::model::{
            BackendKind, BackendParams, InputSource, RunReport, TranscriptionResult,
        };
        use std::path::PathBuf;

        let report = RunReport {
            run_id: "golden-run".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-22T00:00:05Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: "normalized.wav".to_owned(),
            request: crate::model::TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: Some("en".to_owned()),
                translate: false,
                diarize: false,
                persist: true,
                db_path: PathBuf::from("db.sqlite3"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "golden test".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: vec![],
            warnings: vec![],
            evidence: vec![],
            replay: crate::model::ReplayEnvelope::default(),
        };

        let value = run_complete_value(&report);
        for field in RUN_COMPLETE_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "run_complete missing required field `{field}`"
            );
        }
        assert_eq!(value["event"], "run_complete");
        assert_eq!(value["run_id"], "golden-run");
        assert_eq!(value["trace_id"], "00000000000000000000000000000000");
        assert_eq!(value["transcript"], "golden test");
    }

    #[test]
    fn run_complete_segments_serializes_speaker_and_confidence() {
        use crate::model::{
            BackendKind, BackendParams, InputSource, RunReport, TranscriptionResult,
            TranscriptionSegment,
        };
        use std::path::PathBuf;

        let report = RunReport {
            run_id: "seg-run".to_owned(),
            trace_id: "11111111111111111111111111111111".to_owned(),
            started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-22T00:00:02Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: "normalized.wav".to_owned(),
            request: crate::model::TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: true,
                persist: false,
                db_path: PathBuf::from("db.sqlite3"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperDiarization,
                transcript: "hello world".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(1.5),
                    text: "hello world".to_owned(),
                    speaker: Some("SPEAKER_00".to_owned()),
                    confidence: Some(0.95),
                }],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: vec![],
            warnings: vec!["test warning".to_owned()],
            evidence: vec![json!({"test": true})],
            replay: crate::model::ReplayEnvelope::default(),
        };

        let value = run_complete_value(&report);
        let segments = value["segments"]
            .as_array()
            .expect("segments should be array");
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0]["speaker"], "SPEAKER_00");
        assert_eq!(segments[0]["confidence"], 0.95);
        assert_eq!(segments[0]["text"], "hello world");

        let warnings = value["warnings"].as_array().expect("warnings array");
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0], "test warning");

        let evidence = value["evidence"].as_array().expect("evidence array");
        assert_eq!(evidence.len(), 1);
    }

    #[test]
    fn schema_declares_required_fields_for_each_event_type() {
        let schema = robot_schema_value();
        let events = schema["events"]
            .as_object()
            .expect("events should be object");

        assert_eq!(
            events["run_start"]["required"]
                .as_array()
                .expect("array")
                .len(),
            RUN_START_REQUIRED_FIELDS.len()
        );
        assert_eq!(
            events["stage"]["required"].as_array().expect("array").len(),
            STAGE_REQUIRED_FIELDS.len()
        );
        assert_eq!(
            events["run_complete"]["required"]
                .as_array()
                .expect("array")
                .len(),
            RUN_COMPLETE_REQUIRED_FIELDS.len()
        );
        assert_eq!(
            events["run_error"]["required"]
                .as_array()
                .expect("array")
                .len(),
            RUN_ERROR_REQUIRED_FIELDS.len()
        );
    }

    #[test]
    fn auxiliary_command_events_use_the_catalogued_contract() {
        let device = crate::capture::InputDeviceInfo {
            name: "Test Microphone".to_owned(),
            is_default: true,
            default_sample_rate_hz: Some(48_000),
            default_channels: Some(2),
        };
        let device_event = listen_device_value(&device);
        assert_eq!(device_event["event"], "listen.device");
        assert_eq!(device_event["name"], "Test Microphone");
        assert_eq!(device_event["default"], true);
        assert_eq!(device_event["backend"], "cpal");

        let routing_event = routing_history_complete_value(7);
        assert_eq!(routing_event["event"], "routing_history.complete");
        assert_eq!(routing_event["records"], 7);

        let schema = robot_schema_value();
        for (event_name, value, required) in [
            ("listen.device", device_event, LISTEN_DEVICE_REQUIRED_FIELDS),
            (
                "routing_history.complete",
                routing_event,
                ROUTING_HISTORY_COMPLETE_REQUIRED_FIELDS,
            ),
        ] {
            assert_eq!(schema["events"][event_name]["example"]["event"], event_name);
            assert_eq!(
                schema["events"][event_name]["required"],
                json!(required),
                "{event_name} schema/constant drift"
            );
            for field in required {
                assert!(
                    value.get(field).is_some(),
                    "{event_name} constructor is missing required field `{field}`"
                );
            }
        }
    }

    #[test]
    fn schema_examples_satisfy_their_own_required_fields() {
        let schema = robot_schema_value();
        let events = schema["events"]
            .as_object()
            .expect("events should be object");

        for (event_type, spec) in events {
            assert!(
                spec["required"].is_array(),
                "{event_type} should have required array"
            );
            let required = spec["required"].as_array().expect("required array");
            let example = &spec["example"];

            for field in required {
                let field_name = field.as_str().expect("required field should be string");
                assert!(
                    example.get(field_name).is_some(),
                    "schema example for `{event_type}` is missing required field `{field_name}`"
                );
            }
        }
    }

    #[test]
    fn stage_envelope_field_types_are_correct() {
        let event = RunEvent {
            seq: 42,
            ts_rfc3339: "2026-02-22T12:34:56Z".to_owned(),
            stage: "backend".to_owned(),
            code: "backend.start".to_owned(),
            message: "running whisper_cpp".to_owned(),
            payload: json!({"key": "value"}),
        };
        let value = run_stage_value("run-types", &event);

        assert!(value["event"].is_string(), "event should be string");
        assert!(value["run_id"].is_string(), "run_id should be string");
        assert!(value["seq"].is_u64(), "seq should be u64");
        assert!(value["ts"].is_string(), "ts should be string");
        assert!(value["stage"].is_string(), "stage should be string");
        assert!(value["code"].is_string(), "code should be string");
        assert!(value["message"].is_string(), "message should be string");
        assert!(value["payload"].is_object(), "payload should be object");
    }

    #[test]
    fn run_complete_field_types_are_correct() {
        use crate::model::{
            BackendKind, BackendParams, InputSource, RunReport, TranscriptionResult,
        };
        use std::path::PathBuf;

        let report = RunReport {
            run_id: "types-run".to_owned(),
            trace_id: "aaaabbbbccccddddeeeeffffaaaabbbb".to_owned(),
            started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-22T00:00:05Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: "normalized.wav".to_owned(),
            request: crate::model::TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: PathBuf::from("db.sqlite3"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "typed test".to_owned(),
                language: None,
                segments: vec![],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: vec![],
            warnings: vec![],
            evidence: vec![],
            replay: crate::model::ReplayEnvelope::default(),
        };

        let value = run_complete_value(&report);

        assert!(value["event"].is_string(), "event should be string");
        assert!(value["run_id"].is_string(), "run_id should be string");
        assert!(value["trace_id"].is_string(), "trace_id should be string");
        assert!(
            value["started_at"].is_string(),
            "started_at should be string"
        );
        assert!(
            value["finished_at"].is_string(),
            "finished_at should be string"
        );
        assert!(value["backend"].is_string(), "backend should be string");
        assert!(
            value["transcript"].is_string(),
            "transcript should be string"
        );
        assert!(value["segments"].is_array(), "segments should be array");
        assert!(value["warnings"].is_array(), "warnings should be array");
        assert!(value["evidence"].is_array(), "evidence should be array");
        // language and acceleration may be null (Option types)
        assert!(
            value["language"].is_string() || value["language"].is_null(),
            "language should be string or null"
        );
        assert!(
            value["acceleration"].is_object() || value["acceleration"].is_null(),
            "acceleration should be object or null"
        );
    }

    #[test]
    fn run_complete_evidence_with_multiple_entries() {
        use crate::model::{
            BackendKind, BackendParams, InputSource, RunReport, TranscriptionResult,
        };
        use std::path::PathBuf;

        let report = RunReport {
            run_id: "evidence-run".to_owned(),
            trace_id: "trace-abc-123".to_owned(),
            started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-22T00:00:01Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: "normalized.wav".to_owned(),
            request: crate::model::TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: PathBuf::from("db.sqlite3"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "evidence test".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: vec![],
            warnings: vec![],
            evidence: vec![
                json!({"contract": "backend_selection", "action": "try_whisper_cpp"}),
                json!({"contract": "calibration", "score": 0.85}),
                json!({"contract": "checkpoint", "stage": "normalize", "result": "ok"}),
            ],
            replay: crate::model::ReplayEnvelope::default(),
        };

        let value = run_complete_value(&report);
        let evidence = value["evidence"].as_array().expect("evidence array");
        assert_eq!(evidence.len(), 3);
        assert_eq!(evidence[0]["contract"], "backend_selection");
        assert_eq!(evidence[1]["score"], 0.85);
        assert_eq!(evidence[2]["stage"], "normalize");

        // Verify trace_id propagation
        assert_eq!(value["trace_id"], "trace-abc-123");
    }

    // --- Error envelope edge cases ---

    #[test]
    fn error_value_covers_all_robot_error_codes() {
        for code in [
            "FW-ROBOT-EXEC",
            "FW-ROBOT-TIMEOUT",
            "FW-ROBOT-BACKEND",
            "FW-ROBOT-REQUEST",
            "FW-ROBOT-STORAGE",
            "FW-ROBOT-CANCELLED",
        ] {
            let value = run_error_value("test message", code);
            assert_eq!(value["event"], "run_error");
            assert_eq!(value["code"], code);
            assert_eq!(value["message"], "test message");
        }
    }

    #[test]
    fn error_value_with_very_long_message() {
        let long_msg = "x".repeat(10_000);
        let value = run_error_value(&long_msg, "FW-ROBOT-EXEC");
        let msg = value["message"].as_str().expect("message should be string");
        assert_eq!(msg.len(), 10_000);
    }

    #[test]
    fn error_value_with_special_characters() {
        let msg = "failed: \"path/to/file\" with\nnewline & <xml> chars";
        let value = run_error_value(msg, "FW-ROBOT-EXEC");
        assert_eq!(value["message"], msg);
    }

    // --- Stage envelope edge cases ---

    #[test]
    fn stage_value_with_empty_object_payload() {
        let event = RunEvent {
            seq: 1,
            ts_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            stage: "ingest".to_owned(),
            code: "ingest.start".to_owned(),
            message: "starting".to_owned(),
            payload: json!({}),
        };
        let value = run_stage_value("run-empty-payload", &event);
        assert!(value["payload"].as_object().expect("object").is_empty());
    }

    #[test]
    fn stage_value_with_null_payload() {
        let event = RunEvent {
            seq: 1,
            ts_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            stage: "test".to_owned(),
            code: "test.code".to_owned(),
            message: "msg".to_owned(),
            payload: json!(null),
        };
        let value = run_stage_value("run-null-payload", &event);
        assert!(value["payload"].is_null());
    }

    #[test]
    fn stage_value_seq_zero_is_valid() {
        let event = RunEvent {
            seq: 0,
            ts_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            stage: "ingest".to_owned(),
            code: "ingest.start".to_owned(),
            message: "first".to_owned(),
            payload: json!({}),
        };
        let value = run_stage_value("run-seq0", &event);
        assert_eq!(value["seq"], 0);
    }

    // --- Schema edge cases ---

    #[test]
    fn schema_version_is_string() {
        let schema = robot_schema_value();
        assert!(schema["version"].is_string(), "version should be a string");
        assert!(
            schema["schema_version"].is_string(),
            "schema_version should be a string"
        );
    }

    #[test]
    fn schema_document_version_matches_robot_schema_version() {
        let schema = robot_schema_value();
        assert_eq!(schema["version"], super::ROBOT_SCHEMA_VERSION);
        assert_eq!(schema["schema_version"], super::ROBOT_SCHEMA_VERSION);
    }

    #[test]
    fn schema_line_oriented_is_ndjson() {
        let schema = robot_schema_value();
        assert_eq!(schema["line_oriented"], "ndjson");
    }

    // --- Start value edge cases ---

    #[test]
    fn run_start_value_with_empty_request_object() {
        let value = run_start_value(json!({}));
        assert_eq!(value["event"], "run_start");
        assert!(value["request"].is_object());
    }

    #[test]
    fn run_start_value_preserves_nested_request_fields() {
        let request = json!({
            "backend": "whisper_cpp",
            "language": "en",
            "nested": {"key": "val"}
        });
        let value = run_start_value(request);
        assert_eq!(value["request"]["nested"]["key"], "val");
    }

    #[test]
    fn run_complete_with_null_optionals_still_has_required_fields() {
        use crate::model::{
            BackendKind, BackendParams, InputSource, RunReport, TranscriptionResult,
        };
        use std::path::PathBuf;

        let report = RunReport {
            run_id: "null-opt".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-22T00:00:01Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: "normalized.wav".to_owned(),
            request: crate::model::TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: PathBuf::from("db.sqlite3"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::InsanelyFast,
                transcript: String::new(),
                language: None,
                segments: vec![],
                acceleration: None,
                diarization: None,
                raw_output: json!(null),
                artifact_paths: vec![],
            },
            events: vec![],
            warnings: vec![],
            evidence: vec![],
            replay: crate::model::ReplayEnvelope::default(),
        };

        let value = run_complete_value(&report);
        for field in RUN_COMPLETE_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "run_complete with null optionals missing field `{field}`"
            );
        }
    }

    // --- NDJSON formatting: each envelope must serialize to a single JSON line ---

    /// Helper: build a minimal RunReport for testing.
    fn test_report(
        events: Vec<RunEvent>,
        evidence: Vec<serde_json::Value>,
    ) -> crate::model::RunReport {
        use crate::model::{
            BackendKind, BackendParams, InputSource, RunReport, TranscriptionResult,
        };
        use std::path::PathBuf;

        RunReport {
            run_id: "ndjson-test".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-22T00:00:01Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: "normalized.wav".to_owned(),
            request: crate::model::TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: PathBuf::from("db.sqlite3"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "test".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events,
            warnings: vec![],
            evidence,
            replay: crate::model::ReplayEnvelope::default(),
        }
    }

    fn historical_pretty_run_report(report: &crate::model::RunReport) -> String {
        let mut value = serde_json::to_value(report).expect("historical report DOM");
        if let Some(acceleration_context) =
            super::acceleration_context_from_evidence(&report.evidence)
            && let Some(object) = value.as_object_mut()
        {
            object.insert("acceleration_context".to_owned(), acceleration_context);
        }
        serde_json::to_string_pretty(&value).expect("historical pretty report")
    }

    fn owned_pretty_run_report(report: crate::model::RunReport) -> String {
        let value = owned_run_report_value(report).expect("owned report DOM");
        serde_json::to_string_pretty(&value).expect("owned pretty report")
    }

    #[test]
    fn owned_pretty_run_report_serialization_matches_historical_bytes() {
        use crate::model::{
            AccelerationBackend, AccelerationReport, ReplayEnvelope, TranscriptionSegment,
        };

        let mut empty = test_report(vec![], vec![]);
        empty.result.language = None;
        empty.result.transcript.clear();
        empty.result.raw_output = serde_json::Value::Null;
        assert_eq!(
            owned_pretty_run_report(empty.clone()).as_bytes(),
            historical_pretty_run_report(&empty).as_bytes(),
            "empty report bytes differ"
        );

        let mut rich = test_report(
            vec![RunEvent {
                seq: u64::MAX,
                ts_rfc3339: "2026-07-13T23:59:59.999999999-04:00".to_owned(),
                stage: "backend\nquoted".to_owned(),
                code: "backend.λ".to_owned(),
                message: "line one\nline two \"quoted\" 🎧".to_owned(),
                payload: json!({
                    "z-last": [null, -0.0, {"nested": "日本語"}],
                    "a-first": true,
                }),
            }],
            vec![
                json!({"ordinary": {"z": 1, "a": 2}}),
                json!({
                    "logical_stream_owner_id": "owner-last",
                    "cancellation_fence": {"generation": 17, "closed": false},
                    "extra": ["kept", null],
                }),
            ],
        );
        rich.run_id = "run-\"quoted\"\\line\nnext".to_owned();
        rich.trace_id = "ffffffffffffffffffffffffffffffff".to_owned();
        rich.input_path = "audio/λ input.wav".to_owned();
        rich.normalized_wav_path = "tmp/normalized 日本語.wav".to_owned();
        rich.result.transcript = "hello\nλ 🎧 \\ \"world\"".repeat(16);
        rich.result.language = Some("zh-Hant".to_owned());
        rich.result.segments = vec![
            TranscriptionSegment {
                start_sec: Some(-0.0),
                end_sec: Some(1.25),
                text: "first\nsegment".to_owned(),
                speaker: Some("SPEAKER_00".to_owned()),
                confidence: Some(0.9375),
            },
            TranscriptionSegment {
                start_sec: None,
                end_sec: None,
                text: "第二段 🚀".to_owned(),
                speaker: None,
                confidence: None,
            },
        ];
        rich.result.acceleration = Some(AccelerationReport {
            backend: AccelerationBackend::Frankentorch,
            input_values: 65_537,
            normalized_confidences: true,
            pre_mass: Some(-0.0),
            post_mass: None,
            notes: vec!["accelerated\npath".to_owned(), "λ".to_owned()],
            raw_confidences: vec![Some(0.9), None, Some(1.0)],
        });
        rich.result.raw_output = json!({
            "segments": [{"text": "raw", "tokens": [1, 2, 3]}],
            "model": "tiny.en",
        });
        rich.result.artifact_paths = vec!["one.json".to_owned(), "two.srt".to_owned()];
        rich.warnings = vec!["warning \"quoted\"".to_owned()];
        rich.replay = ReplayEnvelope {
            input_content_hash: Some("input-hash".to_owned()),
            backend_identity: Some("native:test".to_owned()),
            backend_version: Some("1.2.3".to_owned()),
            output_payload_hash: Some("output-hash".to_owned()),
            pcm_sha256: None,
            live_note: None,
        };

        let historical = historical_pretty_run_report(&rich);
        let owned = owned_pretty_run_report(rich);
        assert_eq!(
            owned.as_bytes(),
            historical.as_bytes(),
            "rich report bytes differ"
        );
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&owned).expect("parse owned report"),
            serde_json::from_str::<serde_json::Value>(&historical)
                .expect("parse historical report")
        );
    }

    #[test]
    #[ignore = "perf microbench, not a correctness gate"]
    fn owned_pretty_run_report_serialization_perf() {
        use crate::model::{AccelerationBackend, AccelerationReport, TranscriptionSegment};
        use sha2::{Digest as _, Sha256};
        use std::hint::black_box;
        use std::time::Instant;

        const ITERATIONS: usize = 500;
        const SAMPLES: usize = 21;

        fn time_historical(base: &crate::model::RunReport) -> u128 {
            let reports = (0..ITERATIONS).map(|_| base.clone()).collect::<Vec<_>>();
            let started = Instant::now();
            for report in reports {
                drop(black_box(historical_pretty_run_report(black_box(&report))));
            }
            started.elapsed().as_nanos()
        }

        fn time_owned(base: &crate::model::RunReport) -> u128 {
            let reports = (0..ITERATIONS).map(|_| base.clone()).collect::<Vec<_>>();
            let started = Instant::now();
            for report in reports {
                drop(black_box(owned_pretty_run_report(black_box(report))));
            }
            started.elapsed().as_nanos()
        }

        fn percentile(values: &[f64], percentile: usize) -> f64 {
            let mut sorted = values.to_vec();
            sorted.sort_by(f64::total_cmp);
            sorted[(sorted.len() - 1) * percentile / 100]
        }

        fn median_ns(values: &[u128]) -> u128 {
            let mut sorted = values.to_vec();
            sorted.sort_unstable();
            sorted[sorted.len() / 2]
        }

        let mut report = test_report(vec![], vec![]);
        report.result.transcript =
            "The quick brown fox crosses the measured speech pipeline. ".repeat(18);
        report.result.segments = (0..10)
            .map(|index| TranscriptionSegment {
                start_sec: Some(f64::from(index) * 0.75),
                end_sec: Some(f64::from(index + 1) * 0.75),
                text: format!("segment {index}: measured pretty JSON output"),
                speaker: (index % 3 == 0).then(|| format!("SPEAKER_{index:02}")),
                confidence: Some(0.9 + f64::from(index) / 1_000.0),
            })
            .collect();
        report.result.acceleration = Some(AccelerationReport {
            backend: AccelerationBackend::Frankentorch,
            input_values: 16_000,
            normalized_confidences: true,
            pre_mass: Some(9.75),
            post_mass: Some(9.5),
            notes: vec!["native acceleration accepted".to_owned()],
            raw_confidences: Vec::new(),
        });
        report.result.raw_output = json!({
            "model": "tiny.en",
            "text": "raw backend payload with nested token metadata ".repeat(80),
            "segments": (0..10)
                .map(|index| json!({
                    "id": index,
                    "tokens": [50364 + index, 100, 200, 50365 + index],
                    "temperature": 0.0,
                }))
                .collect::<Vec<_>>(),
        });
        report.events = (0..20)
            .map(|index| RunEvent {
                seq: index,
                ts_rfc3339: format!("2026-07-13T21:30:{:02}-04:00", index % 60),
                stage: format!("stage-{}", index % 5),
                code: format!("stage.{}.ok", index % 5),
                message: format!("stage {index} completed with measured metadata"),
                payload: json!({
                    "elapsed_ms": 100 + index,
                    "posterior": {"accepted": index % 2 == 0, "score": 0.9375},
                    "actions": ["keep", "fallback"],
                }),
            })
            .collect();
        report.warnings = vec!["normalization used ffmpeg".to_owned()];
        report.evidence = vec![
            json!({"contract": "backend_selection", "action": "native"}),
            json!({"contract": "calibration", "score": 0.93}),
            json!({
                "logical_stream_owner_id": "owner-current-like",
                "cancellation_fence": {"generation": 7, "closed": true},
            }),
        ];

        let historical = historical_pretty_run_report(&report);
        let owned = owned_pretty_run_report(report.clone());
        assert_eq!(
            owned.as_bytes(),
            historical.as_bytes(),
            "benchmark byte parity"
        );

        let executable = std::fs::read(std::env::current_exe().expect("test executable path"))
            .expect("read test executable");
        eprintln!(
            "transcribe_pretty_json_ownership binary_sha256={}",
            crate::hex_lower(&Sha256::digest(executable))
        );
        eprintln!(
            "transcribe_pretty_json_ownership shape=current_like iterations={ITERATIONS} output_bytes={} output_sha256={}",
            historical.len(),
            crate::hex_lower(&Sha256::digest(historical.as_bytes()))
        );

        for _ in 0..3 {
            black_box(time_historical(&report));
            black_box(time_owned(&report));
        }

        let mut null_ratios = Vec::with_capacity(SAMPLES);
        let mut speedups = Vec::with_capacity(SAMPLES);
        let mut historical_times = Vec::with_capacity(SAMPLES);
        let mut owned_times = Vec::with_capacity(SAMPLES);
        for sample in 0..SAMPLES {
            let null_first = time_historical(&report);
            let null_second = time_historical(&report);
            let (null_numerator, null_denominator) = if sample % 2 == 0 {
                (null_first, null_second)
            } else {
                (null_second, null_first)
            };
            null_ratios.push(null_numerator as f64 / null_denominator as f64);

            let (historical, owned) = if sample % 2 == 0 {
                (time_historical(&report), time_owned(&report))
            } else {
                let owned = time_owned(&report);
                let historical = time_historical(&report);
                (historical, owned)
            };
            historical_times.push(historical);
            owned_times.push(owned);
            speedups.push(historical as f64 / owned as f64);
        }

        let null_p10 = percentile(&null_ratios, 10);
        let null_median = percentile(&null_ratios, 50);
        let null_p90 = percentile(&null_ratios, 90);
        let speedup_p10 = percentile(&speedups, 10);
        let speedup_median = percentile(&speedups, 50);
        let speedup_p90 = percentile(&speedups, 90);
        let wins = speedups.iter().filter(|ratio| **ratio > 1.0).count();
        eprintln!(
            "transcribe_pretty_json_ownership shape=current_like samples={SAMPLES} iterations={ITERATIONS} null_p10={null_p10:.6} null_median={null_median:.6} null_p90={null_p90:.6} historical_arm_median_ns={} owned_arm_median_ns={} speedup_p10={speedup_p10:.6} speedup_median={speedup_median:.6} speedup_p90={speedup_p90:.6} wins={wins}/{SAMPLES}",
            median_ns(&historical_times),
            median_ns(&owned_times),
        );
        eprintln!(
            "transcribe_pretty_json_ownership shape=current_like null_ratios={null_ratios:?} speedups={speedups:?}"
        );

        assert!(
            (0.95..=1.05).contains(&null_median),
            "null median {null_median:.6} outside predeclared guard"
        );
        assert!(
            speedup_p10 > null_p90,
            "candidate p10 {speedup_p10:.6} did not clear null p90 {null_p90:.6}"
        );
        assert!(wins >= 17, "candidate won only {wins}/{SAMPLES} pairs");
    }

    fn test_event(seq: u64, stage: &str, code: &str) -> RunEvent {
        RunEvent {
            seq,
            ts_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            stage: stage.to_owned(),
            code: code.to_owned(),
            message: format!("{code} message"),
            payload: json!({"seq": seq}),
        }
    }

    #[test]
    fn ndjson_run_start_serializes_to_single_line() {
        let value = run_start_value(json!({"backend": "auto", "note": "line\nbreak"}));
        let line = serde_json::to_string(&value).expect("serialize");
        assert!(
            !line.contains('\n'),
            "NDJSON line must not contain newlines"
        );
        // Must parse back to valid JSON.
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("parse back");
        assert_eq!(parsed["event"], "run_start");
    }

    #[test]
    fn ndjson_run_error_serializes_to_single_line() {
        let value = run_error_value("multi\nline\nerror", "FW-ROBOT-EXEC");
        let line = serde_json::to_string(&value).expect("serialize");
        assert!(
            !line.contains('\n'),
            "NDJSON line must not contain newlines"
        );
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("parse back");
        assert_eq!(parsed["event"], "run_error");
        // The message should preserve the newlines inside the JSON string.
        assert!(parsed["message"].as_str().unwrap().contains('\n'));
    }

    #[test]
    fn ndjson_stage_serializes_to_single_line() {
        let event = test_event(1, "backend", "backend.ok");
        let value = run_stage_value("run-ndjson", &event);
        let line = serde_json::to_string(&value).expect("serialize");
        assert!(
            !line.contains('\n'),
            "NDJSON line must not contain newlines"
        );
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("parse back");
        assert_eq!(parsed["event"], "stage");
    }

    #[test]
    fn borrowed_stage_serialization_matches_owned_value_bytes() {
        let cases = [
            (
                "run",
                RunEvent {
                    seq: 7,
                    ts_rfc3339: "ts".to_owned(),
                    stage: "stage".to_owned(),
                    code: "code".to_owned(),
                    message: "message".to_owned(),
                    payload: json!(null),
                },
            ),
            (
                "run-\"quoted\"\\line\nnext",
                RunEvent {
                    seq: u64::MAX,
                    ts_rfc3339: "2026-07-13T21:30:00-04:00".to_owned(),
                    stage: "backend/λ".to_owned(),
                    code: "backend.\0ok".to_owned(),
                    message: "line one\nline two 🚀".to_owned(),
                    payload: json!({
                        "ordered_first": [true, false, null],
                        "ordered_second": {"quote": "\\\"", "emoji": "🎧"},
                    }),
                },
            ),
            (
                "",
                RunEvent {
                    seq: 0,
                    ts_rfc3339: String::new(),
                    stage: String::new(),
                    code: String::new(),
                    message: String::new(),
                    payload: json!([0, "scalar", {"deep": [{"value": 1.25}]}]),
                },
            ),
        ];

        for (run_id, event) in &cases {
            let owned = serde_json::to_vec(&run_stage_value(run_id, event)).expect("owned stage");
            let borrowed =
                serde_json::to_vec(&BorrowedStage::new(run_id, event)).expect("borrowed stage");
            assert_eq!(borrowed, owned, "stage bytes differ for run_id {run_id:?}");
        }

        assert_eq!(
            serde_json::to_string(&BorrowedStage::new(cases[0].0, &cases[0].1))
                .expect("golden stage"),
            r#"{"event":"stage","schema_version":"1.1.0","run_id":"run","seq":7,"ts":"ts","stage":"stage","code":"code","message":"message","payload":null}"#,
        );
    }

    #[test]
    #[ignore = "perf microbench, not a correctness gate"]
    fn borrowed_stage_serialization_perf() {
        use sha2::{Digest as _, Sha256};
        use std::hint::black_box;
        use std::time::Instant;

        const SAMPLES: usize = 21;

        let executable = std::fs::read(std::env::current_exe().expect("test executable path"))
            .expect("read test executable");
        eprintln!(
            "robot_stage_serialization binary_sha256={}",
            crate::hex_lower(&Sha256::digest(executable))
        );

        fn time_owned(run_id: &str, event: &RunEvent, iterations: usize) -> u128 {
            let started = Instant::now();
            for _ in 0..iterations {
                let value = run_stage_value(black_box(run_id), black_box(event));
                let encoded = serde_json::to_string(black_box(&value)).expect("owned stage");
                drop(black_box(encoded));
            }
            started.elapsed().as_nanos()
        }

        fn time_borrowed(run_id: &str, event: &RunEvent, iterations: usize) -> u128 {
            let started = Instant::now();
            for _ in 0..iterations {
                let value = BorrowedStage::new(black_box(run_id), black_box(event));
                let encoded = serde_json::to_string(black_box(&value)).expect("borrowed stage");
                drop(black_box(encoded));
            }
            started.elapsed().as_nanos()
        }

        fn percentile(values: &[f64], percentile: usize) -> f64 {
            let mut sorted = values.to_vec();
            sorted.sort_by(f64::total_cmp);
            sorted[(sorted.len() - 1) * percentile / 100]
        }

        fn median_ns(values: &[u128]) -> u128 {
            let mut sorted = values.to_vec();
            sorted.sort_unstable();
            sorted[sorted.len() / 2]
        }

        fn run_shape(name: &str, event: &RunEvent, iterations: usize) {
            let run_id = "run-perf-0123456789abcdef";
            let owned_bytes =
                serde_json::to_vec(&run_stage_value(run_id, event)).expect("owned stage");
            let borrowed_bytes =
                serde_json::to_vec(&BorrowedStage::new(run_id, event)).expect("borrowed stage");
            assert_eq!(borrowed_bytes, owned_bytes, "{name} byte parity");

            for _ in 0..3 {
                black_box(time_owned(run_id, event, iterations));
                black_box(time_borrowed(run_id, event, iterations));
            }

            let mut null_ratios = Vec::with_capacity(SAMPLES);
            let mut speedups = Vec::with_capacity(SAMPLES);
            let mut owned_times = Vec::with_capacity(SAMPLES);
            let mut borrowed_times = Vec::with_capacity(SAMPLES);

            for sample in 0..SAMPLES {
                let null_first = time_owned(run_id, event, iterations);
                let null_second = time_owned(run_id, event, iterations);
                let (null_numerator, null_denominator) = if sample % 2 == 0 {
                    (null_first, null_second)
                } else {
                    (null_second, null_first)
                };
                null_ratios.push(null_numerator as f64 / null_denominator as f64);

                let (owned, borrowed) = if sample % 2 == 0 {
                    (
                        time_owned(run_id, event, iterations),
                        time_borrowed(run_id, event, iterations),
                    )
                } else {
                    let borrowed = time_borrowed(run_id, event, iterations);
                    let owned = time_owned(run_id, event, iterations);
                    (owned, borrowed)
                };
                owned_times.push(owned);
                borrowed_times.push(borrowed);
                speedups.push(owned as f64 / borrowed as f64);
            }

            eprintln!(
                "robot_stage_serialization shape={name} samples={SAMPLES} iterations={iterations} null_median={:.6} null_p90={:.6} owned_arm_median_ns={} borrowed_arm_median_ns={} speedup_median={:.6} speedup_p10={:.6}",
                percentile(&null_ratios, 50),
                percentile(&null_ratios, 90),
                median_ns(&owned_times),
                median_ns(&borrowed_times),
                percentile(&speedups, 50),
                percentile(&speedups, 10),
            );
            eprintln!(
                "robot_stage_serialization shape={name} null_ratios={null_ratios:?} speedups={speedups:?}"
            );
        }

        let current_like = RunEvent {
            seq: 3,
            ts_rfc3339: "2026-07-13T21:30:00-04:00".to_owned(),
            stage: "backend".to_owned(),
            code: "backend.ok".to_owned(),
            message: "backend completed".to_owned(),
            payload: json!({"resolved_backend": "native", "elapsed_ms": 711}),
        };
        let nested = RunEvent {
            seq: 9,
            ts_rfc3339: "2026-07-13T21:30:00-04:00".to_owned(),
            stage: "backend".to_owned(),
            code: "backend.routing.decision_contract".to_owned(),
            message: "routing evidence ready".to_owned(),
            payload: json!({
                "posterior": (0..32)
                    .map(|index| json!({
                        "backend": format!("candidate-{index}"),
                        "probability": f64::from(index) / 32.0,
                        "available": index % 3 != 0,
                    }))
                    .collect::<Vec<_>>(),
                "fallback_active": false,
            }),
        };

        run_shape("current_like", &current_like, 20_000);
        run_shape("nested", &nested, 2_000);
    }

    #[test]
    fn ndjson_run_complete_serializes_to_single_line() {
        let report = test_report(vec![], vec![json!({"k": "v"})]);
        let value = run_complete_value(&report);
        let line = serde_json::to_string(&value).expect("serialize");
        assert!(
            !line.contains('\n'),
            "NDJSON line must not contain newlines"
        );
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("parse back");
        assert_eq!(parsed["event"], "run_complete");
    }

    #[test]
    fn borrowed_complete_serialization_matches_owned_value_bytes() {
        use crate::model::{AccelerationBackend, AccelerationReport, TranscriptionSegment};

        fn assert_byte_parity(report: &crate::model::RunReport) -> Vec<u8> {
            let owned = serde_json::to_vec(&run_complete_value(report)).expect("owned complete");
            let borrowed =
                serde_json::to_vec(&BorrowedComplete::new(report)).expect("borrowed complete");
            assert_eq!(borrowed, owned, "run_complete bytes differ");
            borrowed
        }

        let mut empty = test_report(vec![], vec![]);
        empty.result.language = None;
        empty.result.transcript.clear();
        let empty_bytes = assert_byte_parity(&empty);
        assert_eq!(
            String::from_utf8(empty_bytes).expect("empty complete is UTF-8"),
            r#"{"event":"run_complete","schema_version":"1.1.0","run_id":"ndjson-test","trace_id":"00000000000000000000000000000000","started_at":"2026-02-22T00:00:00Z","finished_at":"2026-02-22T00:00:01Z","backend":"whisper_cpp","language":null,"transcript":"","segments":[],"acceleration":null,"diarization":null,"warnings":[],"evidence":[]}"#,
        );

        let mut rich = test_report(vec![], vec![]);
        rich.run_id = "run-\"quoted\"\\line\nnext".to_owned();
        rich.result.transcript = "hello\nλ 🎧 \\ \"world\"".repeat(8);
        rich.result.segments = vec![
            TranscriptionSegment {
                start_sec: Some(-0.0),
                end_sec: Some(1.25),
                text: "first\nsegment".to_owned(),
                speaker: Some("SPEAKER_00".to_owned()),
                confidence: Some(0.9375),
            },
            TranscriptionSegment {
                start_sec: None,
                end_sec: None,
                text: "第二段 🚀".to_owned(),
                speaker: None,
                confidence: None,
            },
        ];
        rich.result.acceleration = Some(AccelerationReport {
            backend: AccelerationBackend::Frankentorch,
            input_values: 257,
            normalized_confidences: true,
            pre_mass: Some(3.5),
            post_mass: None,
            notes: vec!["accelerated\npath".to_owned()],
            raw_confidences: Vec::new(),
        });
        rich.warnings = vec!["warning \"quoted\"".to_owned()];
        rich.evidence = vec![
            json!({
                "logical_stream_owner_id": "ignored",
                "cancellation_fence": [],
            }),
            json!({
                "logical_stream_owner_id": "owner-first",
                "cancellation_fence": {"generation": 1},
            }),
            json!({"nested": [{"ordered_first": true}, null]}),
            json!({
                "logical_stream_owner_id": "owner-last",
                "cancellation_fence": {},
                "extra": "kept",
            }),
        ];
        let rich_line =
            String::from_utf8(assert_byte_parity(&rich)).expect("rich complete is UTF-8");
        let evidence_offset = rich_line.find("\"evidence\"").expect("evidence field");
        let context_offset = rich_line
            .rfind("\"acceleration_context\"")
            .expect("acceleration context field");
        assert!(
            context_offset > evidence_offset,
            "context must remain final"
        );
        let parsed: serde_json::Value = serde_json::from_str(&rich_line).expect("parse rich");
        assert_eq!(
            parsed["acceleration_context"]["logical_stream_owner_id"],
            "owner-last"
        );
    }

    #[test]
    #[ignore = "perf microbench, not a correctness gate"]
    fn borrowed_complete_serialization_perf() {
        use crate::model::{AccelerationBackend, AccelerationReport, TranscriptionSegment};
        use sha2::{Digest as _, Sha256};
        use std::hint::black_box;
        use std::time::Instant;

        const SAMPLES: usize = 21;

        let executable = std::fs::read(std::env::current_exe().expect("test executable path"))
            .expect("read test executable");
        eprintln!(
            "robot_complete_serialization binary_sha256={}",
            crate::hex_lower(&Sha256::digest(executable))
        );

        fn time_owned(report: &crate::model::RunReport, iterations: usize) -> u128 {
            let started = Instant::now();
            for _ in 0..iterations {
                let value = run_complete_value(black_box(report));
                let encoded = serde_json::to_string(black_box(&value)).expect("owned complete");
                drop(black_box(encoded));
            }
            started.elapsed().as_nanos()
        }

        fn time_borrowed(report: &crate::model::RunReport, iterations: usize) -> u128 {
            let started = Instant::now();
            for _ in 0..iterations {
                let value = BorrowedComplete::new(black_box(report));
                let encoded = serde_json::to_string(black_box(&value)).expect("borrowed complete");
                drop(black_box(encoded));
            }
            started.elapsed().as_nanos()
        }

        fn percentile(values: &[f64], percentile: usize) -> f64 {
            let mut sorted = values.to_vec();
            sorted.sort_by(f64::total_cmp);
            sorted[(sorted.len() - 1) * percentile / 100]
        }

        fn median_ns(values: &[u128]) -> u128 {
            let mut sorted = values.to_vec();
            sorted.sort_unstable();
            sorted[sorted.len() / 2]
        }

        fn run_shape(name: &str, report: &crate::model::RunReport, iterations: usize) {
            let owned_bytes =
                serde_json::to_vec(&run_complete_value(report)).expect("owned complete");
            let borrowed_bytes =
                serde_json::to_vec(&BorrowedComplete::new(report)).expect("borrowed complete");
            assert_eq!(borrowed_bytes, owned_bytes, "{name} byte parity");
            eprintln!(
                "robot_complete_serialization shape={name} output_bytes={} output_sha256={}",
                owned_bytes.len(),
                crate::hex_lower(&Sha256::digest(&owned_bytes))
            );

            for _ in 0..3 {
                black_box(time_owned(report, iterations));
                black_box(time_borrowed(report, iterations));
            }

            let mut null_ratios = Vec::with_capacity(SAMPLES);
            let mut speedups = Vec::with_capacity(SAMPLES);
            let mut owned_times = Vec::with_capacity(SAMPLES);
            let mut borrowed_times = Vec::with_capacity(SAMPLES);

            for sample in 0..SAMPLES {
                let null_first = time_owned(report, iterations);
                let null_second = time_owned(report, iterations);
                let (null_numerator, null_denominator) = if sample % 2 == 0 {
                    (null_first, null_second)
                } else {
                    (null_second, null_first)
                };
                null_ratios.push(null_numerator as f64 / null_denominator as f64);

                let (owned, borrowed) = if sample % 2 == 0 {
                    (
                        time_owned(report, iterations),
                        time_borrowed(report, iterations),
                    )
                } else {
                    let borrowed = time_borrowed(report, iterations);
                    let owned = time_owned(report, iterations);
                    (owned, borrowed)
                };
                owned_times.push(owned);
                borrowed_times.push(borrowed);
                speedups.push(owned as f64 / borrowed as f64);
            }

            eprintln!(
                "robot_complete_serialization shape={name} samples={SAMPLES} iterations={iterations} null_p10={:.6} null_median={:.6} null_p90={:.6} owned_arm_median_ns={} borrowed_arm_median_ns={} speedup_p10={:.6} speedup_median={:.6} speedup_p90={:.6}",
                percentile(&null_ratios, 10),
                percentile(&null_ratios, 50),
                percentile(&null_ratios, 90),
                median_ns(&owned_times),
                median_ns(&borrowed_times),
                percentile(&speedups, 10),
                percentile(&speedups, 50),
                percentile(&speedups, 90),
            );
            eprintln!(
                "robot_complete_serialization shape={name} null_ratios={null_ratios:?} speedups={speedups:?}"
            );
        }

        let mut current_like = test_report(vec![], vec![]);
        current_like.result.transcript =
            "The quick brown fox crosses the low-latency speech pipeline. ".repeat(18);
        current_like.result.segments = (0..10)
            .map(|index| TranscriptionSegment {
                start_sec: Some(f64::from(index) * 0.75),
                end_sec: Some(f64::from(index + 1) * 0.75),
                text: format!("segment {index}: measured robot output"),
                speaker: (index % 3 == 0).then(|| format!("SPEAKER_{index:02}")),
                confidence: Some(0.9 + f64::from(index) / 1_000.0),
            })
            .collect();
        current_like.warnings = vec!["normalization used ffmpeg".to_owned()];
        current_like.evidence = vec![
            json!({"contract": "backend_selection", "action": "native"}),
            json!({"contract": "calibration", "score": 0.93}),
            json!({"contract": "checkpoint", "stage": "persist", "result": "ok"}),
        ];

        let mut heavy = test_report(vec![], vec![]);
        heavy.result.transcript = "wide transcript payload with Unicode λ and 🎧; ".repeat(700);
        heavy.result.segments = (0..128)
            .map(|index| TranscriptionSegment {
                start_sec: Some(f64::from(index) * 0.5),
                end_sec: Some(f64::from(index + 1) * 0.5),
                text: format!(
                    "segment {index:03}: long nested transcription text with escaped \"quotes\""
                ),
                speaker: Some(format!("SPEAKER_{:02}", index % 8)),
                confidence: Some(0.8 + f64::from(index % 20) / 100.0),
            })
            .collect();
        heavy.result.acceleration = Some(AccelerationReport {
            backend: AccelerationBackend::Frankentorch,
            input_values: 65_536,
            normalized_confidences: true,
            pre_mass: Some(127.75),
            post_mass: Some(127.5),
            notes: (0..8).map(|index| format!("note-{index}")).collect(),
            raw_confidences: Vec::new(),
        });
        heavy.warnings = (0..16)
            .map(|index| format!("heavy warning {index}"))
            .collect();
        heavy.evidence = (0..32)
            .map(|index| {
                json!({
                    "contract": format!("contract-{index}"),
                    "posterior": {"accepted": index % 2 == 0, "score": f64::from(index) / 32.0},
                    "actions": ["keep", "fallback"],
                })
            })
            .collect();
        heavy.evidence.push(json!({
            "logical_stream_owner_id": "stream-owner-heavy",
            "cancellation_fence": {"epoch": 17, "closed": false},
            "calibration": {"ece": 0.0125},
        }));

        run_shape("current_like", &current_like, 5_000);
        run_shape("heavy", &heavy, 100);
    }

    // --- emit_robot_report shape tests (value-level, not stdout) ---

    #[test]
    fn emit_report_with_empty_events_emits_only_complete() {
        // With no events, emit_robot_report should produce exactly one value:
        // run_complete. We verify the value layer produces the right shape.
        let report = test_report(vec![], vec![]);
        let complete = run_complete_value(&report);
        assert_eq!(complete["event"], "run_complete");
        assert!(complete["segments"].is_array());
    }

    #[test]
    fn emit_report_with_multiple_events_preserves_order() {
        let events = vec![
            test_event(1, "ingest", "ingest.start"),
            test_event(2, "normalize", "normalize.ok"),
            test_event(3, "backend", "backend.start"),
            test_event(4, "backend", "backend.ok"),
            test_event(5, "persist", "persist.ok"),
        ];
        let report = test_report(events, vec![]);

        // Collect all stage values in order.
        let stage_values: Vec<serde_json::Value> = report
            .events
            .iter()
            .map(|e| run_stage_value(&report.run_id, e))
            .collect();

        assert_eq!(stage_values.len(), 5);
        for (i, sv) in stage_values.iter().enumerate() {
            assert_eq!(sv["seq"], (i + 1) as u64);
            assert_eq!(sv["event"], "stage");
        }
        // Stage order matches insertion order.
        assert_eq!(stage_values[0]["code"], "ingest.start");
        assert_eq!(stage_values[4]["code"], "persist.ok");
    }

    #[test]
    fn emit_report_run_id_consistent_across_stages_and_complete() {
        let events = vec![
            test_event(1, "ingest", "ingest.ok"),
            test_event(2, "backend", "backend.ok"),
        ];
        let report = test_report(events, vec![]);

        for event in &report.events {
            let sv = run_stage_value(&report.run_id, event);
            assert_eq!(
                sv["run_id"], "ndjson-test",
                "stage run_id should match report"
            );
        }
        let cv = run_complete_value(&report);
        assert_eq!(
            cv["run_id"], "ndjson-test",
            "complete run_id should match report"
        );
    }

    // --- Round-trip serialization tests ---

    #[test]
    fn run_start_value_round_trips_through_json() {
        let original = run_start_value(json!({"backend": "whisper_cpp", "lang": "en"}));
        let json_str = serde_json::to_string(&original).expect("serialize");
        let round_tripped: serde_json::Value =
            serde_json::from_str(&json_str).expect("deserialize");
        assert_eq!(original, round_tripped);
    }

    #[test]
    fn run_error_value_round_trips_through_json() {
        let original = run_error_value("error msg", "FW-ROBOT-TIMEOUT");
        let json_str = serde_json::to_string(&original).expect("serialize");
        let round_tripped: serde_json::Value =
            serde_json::from_str(&json_str).expect("deserialize");
        assert_eq!(original, round_tripped);
    }

    #[test]
    fn run_stage_value_round_trips_through_json() {
        let event = test_event(42, "normalize", "normalize.ok");
        let original = run_stage_value("run-rt", &event);
        let json_str = serde_json::to_string(&original).expect("serialize");
        let round_tripped: serde_json::Value =
            serde_json::from_str(&json_str).expect("deserialize");
        assert_eq!(original, round_tripped);
    }

    #[test]
    fn run_complete_value_round_trips_through_json() {
        let report = test_report(vec![], vec![json!({"evidence": true})]);
        let original = run_complete_value(&report);
        let json_str = serde_json::to_string(&original).expect("serialize");
        let round_tripped: serde_json::Value =
            serde_json::from_str(&json_str).expect("deserialize");
        assert_eq!(original, round_tripped);
    }

    // --- Additional edge cases ---

    #[test]
    fn stage_value_with_large_seq_number() {
        let event = RunEvent {
            seq: u64::MAX,
            ts_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            stage: "backend".to_owned(),
            code: "backend.ok".to_owned(),
            message: "max seq".to_owned(),
            payload: json!({}),
        };
        let value = run_stage_value("run-maxseq", &event);
        assert_eq!(value["seq"], u64::MAX);
    }

    #[test]
    fn run_complete_with_multiple_warnings() {
        let mut report = test_report(vec![], vec![]);
        report.warnings = vec![
            "warning 1".to_owned(),
            "warning 2".to_owned(),
            "warning 3".to_owned(),
        ];
        let value = run_complete_value(&report);
        let warnings = value["warnings"].as_array().expect("array");
        assert_eq!(warnings.len(), 3);
        assert_eq!(warnings[0], "warning 1");
        assert_eq!(warnings[2], "warning 3");
    }

    #[test]
    fn run_complete_empty_transcript_is_empty_string() {
        let mut report = test_report(vec![], vec![]);
        report.result.transcript = String::new();
        let value = run_complete_value(&report);
        assert_eq!(value["transcript"], "");
    }

    #[test]
    fn run_start_value_with_null_request_is_valid() {
        let value = run_start_value(json!(null));
        assert_eq!(value["event"], "run_start");
        assert!(value["request"].is_null());
    }

    #[test]
    fn schema_has_expected_event_types() {
        let schema = robot_schema_value();
        let events = schema["events"]
            .as_object()
            .expect("events should be object");
        let actual: HashSet<&str> = events.keys().map(String::as_str).collect();
        let expected: HashSet<&str> = ROBOT_SCHEMA_EVENT_TYPES.into_iter().collect();
        assert_eq!(
            actual, expected,
            "schema must define the exact 31-event robot contract"
        );
    }

    #[test]
    fn stage_value_with_unicode_content() {
        let event = RunEvent {
            seq: 1,
            ts_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            stage: "backend".to_owned(),
            code: "backend.ok".to_owned(),
            message: "\u{1F600} café résumé".to_owned(),
            payload: json!({"text": "\u{4E16}\u{754C}"}),
        };
        let value = run_stage_value("run-unicode", &event);
        assert!(value["message"].as_str().unwrap().contains('\u{1F600}'));
        assert_eq!(value["payload"]["text"], "\u{4E16}\u{754C}");
        // Verify it serializes to valid single-line JSON.
        let line = serde_json::to_string(&value).expect("serialize");
        assert!(!line.contains('\n'));
    }

    #[test]
    fn stage_value_with_deeply_nested_payload() {
        let event = RunEvent {
            seq: 1,
            ts_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            stage: "backend".to_owned(),
            code: "backend.ok".to_owned(),
            message: "deep".to_owned(),
            payload: json!({"l1": {"l2": {"l3": {"l4": [1, 2, 3]}}}}),
        };
        let value = run_stage_value("run-deep", &event);
        assert_eq!(value["payload"]["l1"]["l2"]["l3"]["l4"][2], 3);
    }

    #[test]
    fn run_complete_with_acceleration_report() {
        use crate::model::{
            AccelerationBackend, AccelerationReport, BackendKind, BackendParams, InputSource,
            RunReport, TranscriptionResult,
        };
        use std::path::PathBuf;

        let report = RunReport {
            run_id: "accel-run".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-22T00:00:05Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: "normalized.wav".to_owned(),
            request: crate::model::TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: PathBuf::from("db.sqlite3"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "accel test".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![],
                acceleration: Some(AccelerationReport {
                    backend: AccelerationBackend::Frankentorch,
                    input_values: 42,
                    normalized_confidences: true,
                    pre_mass: Some(0.95),
                    post_mass: Some(0.99),
                    notes: vec!["accelerated".to_owned()],
                    raw_confidences: Vec::new(),
                }),
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: vec![],
            warnings: vec![],
            evidence: vec![],
            replay: crate::model::ReplayEnvelope::default(),
        };

        let value = run_complete_value(&report);
        assert!(value["acceleration"].is_object());
        assert_eq!(value["acceleration"]["backend"], "frankentorch");
    }

    #[test]
    fn run_complete_includes_acceleration_context_when_present_in_evidence() {
        use crate::model::{
            BackendKind, BackendParams, InputSource, RunReport, TranscriptionResult,
        };
        use std::path::PathBuf;

        let report = RunReport {
            run_id: "accel-ctx-run".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-22T00:00:05Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: "normalized.wav".to_owned(),
            request: crate::model::TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: PathBuf::from("db.sqlite3"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "accel ctx".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: vec![],
            warnings: vec![],
            evidence: vec![
                json!({"artifact": "other"}),
                json!({
                    "logical_stream_owner_id": "trace:acceleration:none:cpu",
                    "logical_stream_kind": "cpu_lane",
                    "acceleration_backend": "none",
                    "mode": "cpu_normalization",
                    "cancellation_fence": {"status": "open"},
                }),
            ],
            replay: crate::model::ReplayEnvelope::default(),
        };

        let value = run_complete_value(&report);
        assert_eq!(
            value["acceleration_context"]["logical_stream_owner_id"],
            "trace:acceleration:none:cpu"
        );
        assert_eq!(
            value["acceleration_context"]["cancellation_fence"]["status"],
            "open"
        );
    }

    #[test]
    fn run_complete_with_many_segments() {
        use crate::model::{
            BackendKind, BackendParams, InputSource, RunReport, TranscriptionResult,
            TranscriptionSegment,
        };
        use std::path::PathBuf;

        let segments: Vec<TranscriptionSegment> = (0..50)
            .map(|i| TranscriptionSegment {
                start_sec: Some(i as f64),
                end_sec: Some(i as f64 + 1.0),
                text: format!("segment {i}"),
                speaker: if i % 2 == 0 {
                    Some(format!("SPEAKER_{:02}", i % 3))
                } else {
                    None
                },
                confidence: if i % 3 == 0 { Some(0.95) } else { None },
            })
            .collect();

        let report = RunReport {
            run_id: "many-seg".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-22T00:00:50Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: "normalized.wav".to_owned(),
            request: crate::model::TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: PathBuf::from("db.sqlite3"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "many segments".to_owned(),
                language: Some("en".to_owned()),
                segments,
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: vec![],
            warnings: vec![],
            evidence: vec![],
            replay: crate::model::ReplayEnvelope::default(),
        };

        let value = run_complete_value(&report);
        let segs = value["segments"].as_array().expect("array");
        assert_eq!(segs.len(), 50);
        assert_eq!(segs[0]["text"], "segment 0");
        assert_eq!(segs[49]["text"], "segment 49");
    }

    #[test]
    fn error_value_with_empty_strings() {
        let value = run_error_value("", "");
        assert_eq!(value["event"], "run_error");
        assert_eq!(value["code"], "");
        assert_eq!(value["message"], "");
    }

    #[test]
    fn required_fields_constants_are_non_empty_and_unique() {
        use std::collections::HashSet;

        let all_constants: &[&[&str]] = &[
            STAGE_REQUIRED_FIELDS,
            RUN_ERROR_REQUIRED_FIELDS,
            RUN_START_REQUIRED_FIELDS,
            RUN_COMPLETE_REQUIRED_FIELDS,
        ];
        for fields in all_constants {
            assert!(
                !fields.is_empty(),
                "required fields constant must not be empty"
            );
            let unique: HashSet<_> = fields.iter().collect();
            assert_eq!(
                unique.len(),
                fields.len(),
                "required fields must be unique: {fields:?}"
            );
            for f in *fields {
                assert!(!f.is_empty(), "field name must not be empty string");
            }
        }
    }

    #[test]
    fn run_complete_backend_serializes_all_variants() {
        use crate::model::BackendKind;

        let backends = [
            (BackendKind::WhisperCpp, "whisper_cpp"),
            (BackendKind::InsanelyFast, "insanely_fast"),
            (BackendKind::WhisperDiarization, "whisper_diarization"),
            (BackendKind::Auto, "auto"),
        ];
        for (backend, expected_str) in backends {
            let mut report = test_report(vec![], vec![]);
            report.result.backend = backend;
            let value = run_complete_value(&report);
            assert_eq!(
                value["backend"], expected_str,
                "backend {backend:?} should serialize to `{expected_str}`"
            );
        }
    }

    #[test]
    fn stage_value_preserves_exact_timestamp_string() {
        let precise_ts = "2026-02-22T12:34:56.789012345Z";
        let event = RunEvent {
            seq: 1,
            ts_rfc3339: precise_ts.to_owned(),
            stage: "ingest".to_owned(),
            code: "ingest.ok".to_owned(),
            message: "done".to_owned(),
            payload: json!({}),
        };
        let value = run_stage_value("run-ts", &event);
        assert_eq!(
            value["ts"].as_str().unwrap(),
            precise_ts,
            "timestamp must be preserved exactly"
        );
    }

    #[test]
    fn run_complete_with_empty_run_id_and_trace_id() {
        let mut report = test_report(vec![], vec![]);
        report.run_id = String::new();
        report.trace_id = String::new();
        let value = run_complete_value(&report);
        assert_eq!(value["run_id"], "");
        assert_eq!(value["trace_id"], "");
        // Still must have all required fields present
        for field in RUN_COMPLETE_REQUIRED_FIELDS {
            assert!(value.get(*field).is_some(), "missing field `{field}`");
        }
    }

    #[test]
    fn run_start_with_array_request() {
        let value = run_start_value(json!(["item1", "item2"]));
        assert_eq!(value["event"], "run_start");
        assert!(value["request"].is_array());
        assert_eq!(value["request"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn run_complete_does_not_include_replay_field() {
        // Replay data is stored-only (persisted to SQLite), not streamed
        // via robot mode. It must NOT appear in run_complete output.
        let report = test_report(vec![], vec![]);
        let value = run_complete_value(&report);
        assert!(
            value.get("replay").is_none(),
            "run_complete should NOT include replay (it's stored-only, not streamed)"
        );
    }

    #[test]
    fn error_value_with_newlines_and_control_chars() {
        let message = "line1\nline2\ttab\rcarriage\0null";
        let value = run_error_value(message, "FW-MULTILINE");
        // JSON serialization should handle control characters.
        let json_str = serde_json::to_string(&value).expect("serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("parse");
        assert_eq!(parsed["message"].as_str().unwrap(), message);
    }

    #[test]
    fn run_complete_value_has_exactly_required_fields_plus_event() {
        let report = test_report(vec![], vec![]);
        let value = run_complete_value(&report);
        let obj = value.as_object().expect("object");
        // Every key in the output should be in the required fields list
        for key in obj.keys() {
            assert!(
                RUN_COMPLETE_REQUIRED_FIELDS.contains(&key.as_str()),
                "unexpected field `{key}` in run_complete output"
            );
        }
        // Every required field should be in the output
        for field in RUN_COMPLETE_REQUIRED_FIELDS {
            assert!(
                obj.contains_key(*field),
                "missing required field `{field}` in run_complete output"
            );
        }
    }

    #[test]
    fn batch_records_wrap_the_single_run_report_and_errors() {
        use crate::error::FwError;

        let report = test_report(vec![], vec![]);
        let item = super::BatchItem::new(1, 3, std::path::Path::new("clips/b c.wav"));
        let single = owned_run_report_value(report.clone()).expect("single-input report");
        let ok = super::batch_result_value(&item, report).expect("ok record");
        for field in super::BATCH_RESULT_REQUIRED_FIELDS {
            assert!(ok.get(*field).is_some(), "ok record lacks `{field}`");
        }
        assert_eq!(ok["schema_version"], super::BATCH_RESULT_SCHEMA_VERSION);
        assert_eq!(ok["index"], 1);
        assert_eq!(ok["total"], 3);
        assert_eq!(ok["input"], "clips/b c.wav");
        assert_eq!(ok["status"], "ok");
        assert_eq!(
            ok["report"], single,
            "a batch record embeds exactly the single-input --json report"
        );
        assert!(ok.get("error").is_none());

        let error = FwError::MissingArtifact(std::path::PathBuf::from("clips/missing.wav"));
        let failed = super::batch_error_value(&item, &error);
        for field in super::BATCH_RESULT_REQUIRED_FIELDS {
            assert!(failed.get(*field).is_some(), "error record lacks `{field}`");
        }
        assert_eq!(failed["status"], "error");
        assert_eq!(failed["error"]["code"], "FW-MISSING-ARTIFACT");
        assert_eq!(failed["error"]["message"], error.to_string());
        assert!(failed.get("report").is_none());
        for record in [&ok, &failed] {
            let line = serde_json::to_string(record).expect("serialize record");
            assert!(!line.contains('\n'), "one record per NDJSON line");
        }
    }

    #[test]
    fn batch_run_events_add_only_the_batch_object() {
        let report = test_report(vec![], vec![]);
        let item = super::BatchItem::new(0, 2, std::path::Path::new("a.wav"));
        let plain = serde_json::to_value(BorrowedComplete::new(&report)).expect("plain");
        assert!(
            plain.get("batch").is_none(),
            "single-run run_complete is unchanged"
        );
        let mut tagged = BorrowedComplete::new(&report);
        tagged.batch = Some(&item);
        let mut tagged = serde_json::to_value(tagged).expect("tagged");
        assert_eq!(
            tagged["batch"],
            json!({"index": 0, "total": 2, "input": "a.wav"})
        );
        tagged
            .as_object_mut()
            .expect("run_complete object")
            .remove("batch");
        assert_eq!(tagged, plain);
    }

    #[test]
    fn recovered_transcripts_remain_error_envelopes_with_exact_text_and_stage_provenance() {
        use crate::error::{FwError, RecoverableTranscript, RecoveryStatus};

        let segment = TranscriptionSegment {
            start_sec: Some(7.25),
            end_sec: Some(8.5),
            text: " Café — preserved.\n".to_owned(),
            speaker: Some("SPEAKER_01".to_owned()),
            confidence: Some(0.8),
        };
        for cause in [
            FwError::Storage("database unavailable".to_owned()),
            FwError::StageTimeout {
                stage: "align".to_owned(),
                budget_ms: 42,
            },
            FwError::Cancelled("caller stopped postprocessing".to_owned()),
        ] {
            let code = cause.error_code();
            let message = cause.to_string();
            let recovery = RecoverableTranscript {
                schema_version: "franken-whisper-recoverable-transcript-v1",
                status: RecoveryStatus::Incomplete,
                run_id: "recover-run".to_owned(),
                failed_stage: "align".to_owned(),
                completed_stage: "backend".to_owned(),
                backend: "whisper_cpp".to_owned(),
                language: Some("fr".to_owned()),
                transcript: segment.text.clone(),
                segments: vec![segment.clone()],
            };
            let expected = serde_json::to_value(&recovery).expect("recovery JSON");
            let error = FwError::RunIncomplete {
                artifacts: None,
                cause: Box::new(cause),
                recovery: Box::new(recovery),
            };
            let single = super::run_error_value_from_fw(&error);
            assert_eq!(single["event"], "run_error");
            assert_eq!(single["code"], code);
            assert_eq!(single["message"], message);
            assert_eq!(single["run_id"], "recover-run");
            assert_eq!(single["recovery"], expected);
            let item = super::BatchItem::new(1, 3, std::path::Path::new("recording.wav"));
            let batch = super::batch_error_value(&item, &error);
            assert_eq!(batch["status"], "error");
            assert_eq!(batch["error"]["code"], code);
            assert_eq!(batch["error"]["message"], message);
            assert_eq!(batch["recovery"], expected);
            assert_eq!(batch["index"], 1);
            for value in [&single, &batch] {
                assert!(value.get("report").is_none());
                assert_eq!(value["recovery"]["status"], "incomplete");
                for forbidden in ["raw_output", "artifact_paths", "audio", "model"] {
                    assert!(value["recovery"].get(forbidden).is_none());
                }
                let line = serde_json::to_string(value).expect("serialize one record");
                assert!(!line.contains('\n'));
            }
        }
    }

    #[test]
    fn errors_before_transcription_do_not_invent_recovery() {
        let error = crate::error::FwError::InvalidRequest("missing input".to_owned());
        let single = super::run_error_value_from_fw(&error);
        assert_eq!(
            single,
            run_error_value(&error.to_string(), error.error_code())
        );
        let item = super::BatchItem::new(0, 1, std::path::Path::new("missing.wav"));
        assert!(
            super::batch_error_value(&item, &error)
                .get("recovery")
                .is_none()
        );
    }

    #[test]
    fn batch_complete_reports_ok_incomplete_and_cancelled() {
        use super::{BATCH_COMPLETE_REQUIRED_FIELDS, BatchTally, batch_complete_value};

        for (tally, status, skipped, code) in [
            (
                BatchTally {
                    total: 2,
                    succeeded: 2,
                    failed: 0,
                    interrupted: false,
                },
                "ok",
                0,
                None,
            ),
            (
                BatchTally {
                    total: 0,
                    succeeded: 0,
                    failed: 0,
                    interrupted: false,
                },
                "ok",
                0,
                None,
            ),
            (
                BatchTally {
                    total: 3,
                    succeeded: 2,
                    failed: 1,
                    interrupted: false,
                },
                "incomplete",
                0,
                Some("FW-BATCH-INCOMPLETE"),
            ),
            (
                BatchTally {
                    total: 4,
                    succeeded: 1,
                    failed: 1,
                    interrupted: true,
                },
                "cancelled",
                2,
                Some("FW-CANCELLED"),
            ),
            // Ctrl+C during the LAST input: nothing was skipped, the
            // interrupted input failed with FW-CANCELLED and the process
            // exits 130, so the batch is cancelled, not incomplete.
            (
                BatchTally {
                    total: 2,
                    succeeded: 1,
                    failed: 1,
                    interrupted: true,
                },
                "cancelled",
                0,
                Some("FW-CANCELLED"),
            ),
            // Ctrl+C after the last input already succeeded.
            (
                BatchTally {
                    total: 2,
                    succeeded: 2,
                    failed: 0,
                    interrupted: true,
                },
                "cancelled",
                0,
                Some("FW-CANCELLED"),
            ),
        ] {
            let value = batch_complete_value(&tally);
            assert_eq!(value["event"], "batch.complete");
            assert_eq!(value["status"], status, "{tally:?}");
            assert_eq!(value["skipped"], skipped, "{tally:?}");
            for field in BATCH_COMPLETE_REQUIRED_FIELDS {
                assert!(value.get(*field).is_some(), "missing `{field}`");
            }
            // The advertised FW-BATCH-INCOMPLETE must be observable on the
            // stream, and it must be the process outcome's own code.
            assert_eq!(
                value.get("code").and_then(serde_json::Value::as_str),
                code,
                "{tally:?}"
            );
            assert_eq!(
                tally.outcome().err().map(|error| error.error_code()),
                code,
                "{tally:?}"
            );
        }
    }

    #[test]
    fn batch_mode_is_feature_detectable() {
        let capabilities = super::capabilities_value();
        let batch = &capabilities["batch"];
        assert_eq!(batch["supported"], true);
        assert_eq!(
            batch["transcribe_json"]["schema_version"],
            super::BATCH_RESULT_SCHEMA_VERSION
        );
        assert_eq!(batch["robot_run"]["terminal"], "batch.complete");
        assert_eq!(
            batch["error_code_when_any_input_fails"],
            "FW-BATCH-INCOMPLETE"
        );
        // Contract details an agent needs before relying on a batch
        // (bd-batch-timeout-scope-gbyf, bd-batch-output-case-collision-8y2r).
        for key in ["timeout", "output_files", "failure_isolation"] {
            assert!(batch[key].is_string(), "capabilities.batch.{key}");
        }
        assert!(
            batch["timeout"]
                .as_str()
                .is_some_and(|text| text.contains("each input separately")),
            "{}",
            batch["timeout"]
        );
        assert!(batch["transcribe_json"]["outcome"].is_string());
        assert!(capabilities["error_codes"].as_array().is_some_and(|codes| {
            codes
                .iter()
                .any(|code| code["code"] == "FW-BATCH-INCOMPLETE")
        }));

        let schema = robot_schema_value();
        assert_eq!(
            schema["events"]["batch.complete"]["required"],
            json!(super::BATCH_COMPLETE_REQUIRED_FIELDS)
        );
        for event in ["run_start", "run_complete", "run_error"] {
            assert!(
                schema["events"][event]["optional"]["batch"].is_object(),
                "{event} documents its optional batch object"
            );
        }
        assert!(super::robot_docs_guide().contains("--inputs-from"));
    }

    #[test]
    fn stage_value_has_exactly_required_fields() {
        let event = test_event(1, "ingest", "ingest.ok");
        let value = run_stage_value("run-exact", &event);
        let obj = value.as_object().expect("object");
        for key in obj.keys() {
            assert!(
                STAGE_REQUIRED_FIELDS.contains(&key.as_str()),
                "unexpected field `{key}` in stage output"
            );
        }
        for field in STAGE_REQUIRED_FIELDS {
            assert!(
                obj.contains_key(*field),
                "missing required field `{field}` in stage output"
            );
        }
    }

    #[test]
    fn run_complete_language_null_when_none() {
        let mut report = test_report(vec![], vec![]);
        report.result.language = None;
        let value = run_complete_value(&report);
        assert!(
            value["language"].is_null(),
            "None language should serialize to null"
        );
    }

    #[test]
    fn run_complete_does_not_leak_internal_paths_or_request() {
        let report = test_report(vec![], vec![]);
        let value = run_complete_value(&report);
        // These fields are in RunReport but intentionally excluded from streaming.
        assert!(
            value.get("input_path").is_none(),
            "input_path should not be streamed"
        );
        assert!(
            value.get("normalized_wav_path").is_none(),
            "normalized_wav_path should not be streamed"
        );
        assert!(
            value.get("request").is_none(),
            "request should not be streamed"
        );
        assert!(
            value.get("raw_output").is_none(),
            "raw_output should not be streamed"
        );
    }

    #[test]
    fn run_complete_with_acceleration_serializes_to_single_line() {
        let mut report = test_report(vec![], vec![]);
        report.result.acceleration = Some(crate::model::AccelerationReport {
            backend: crate::model::AccelerationBackend::Frankentorch,
            input_values: 100,
            normalized_confidences: true,
            pre_mass: Some(0.95),
            post_mass: Some(0.88),
            notes: vec!["batch mode".to_owned(), "GPU A100".to_owned()],
            raw_confidences: Vec::new(),
        });
        let value = run_complete_value(&report);
        let serialized = serde_json::to_string(&value).expect("serialize");
        assert!(
            !serialized.contains('\n'),
            "NDJSON envelope must be a single line"
        );
        assert_eq!(value["acceleration"]["backend"], "frankentorch");
        let notes = value["acceleration"]["notes"]
            .as_array()
            .expect("notes array");
        assert_eq!(notes.len(), 2);
        assert_eq!(notes[0], "batch mode");
    }

    #[test]
    fn schema_examples_have_correct_event_type_values() {
        let schema = robot_schema_value();
        let events = schema["events"].as_object().expect("events map");
        for (event_name, event_def) in events {
            let example = &event_def["example"];
            assert_eq!(
                example["event"].as_str().expect("event field"),
                event_name.as_str(),
                "schema example for '{event_name}' should have event == '{event_name}'"
            );
        }
    }

    #[test]
    fn run_start_value_with_scalar_request() {
        // run_start_value accepts any Value, including scalars.
        let value = run_start_value(json!("simple_string_request"));
        assert_eq!(value["event"], "run_start");
        assert_eq!(value["request"], "simple_string_request");

        let value2 = run_start_value(json!(42));
        assert_eq!(value2["request"], 42);
    }

    // ── Fifth-pass edge case tests ──

    #[test]
    fn run_complete_does_not_include_events_field() {
        // Events are emitted individually as stage envelopes; they should NOT
        // appear in the run_complete envelope to avoid duplication.
        let events = vec![
            test_event(1, "ingest", "ingest.ok"),
            test_event(2, "backend", "backend.ok"),
        ];
        let report = test_report(events, vec![]);
        assert_eq!(report.events.len(), 2, "report does have events");
        let value = run_complete_value(&report);
        assert!(
            value.get("events").is_none(),
            "run_complete should NOT include events field"
        );
    }

    #[test]
    fn run_complete_with_frankenjax_acceleration() {
        let mut report = test_report(vec![], vec![]);
        report.result.acceleration = Some(crate::model::AccelerationReport {
            backend: crate::model::AccelerationBackend::Frankenjax,
            input_values: 256,
            normalized_confidences: false,
            pre_mass: None,
            post_mass: None,
            notes: vec![],
            raw_confidences: Vec::new(),
        });
        let value = run_complete_value(&report);
        assert_eq!(value["acceleration"]["backend"], "frankenjax");
        assert_eq!(value["acceleration"]["input_values"], 256);
        assert_eq!(value["acceleration"]["normalized_confidences"], false);
        assert!(value["acceleration"]["pre_mass"].is_null());
        assert!(
            value["acceleration"]["notes"]
                .as_array()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn stage_value_with_all_empty_string_fields() {
        let event = RunEvent {
            seq: 0,
            ts_rfc3339: String::new(),
            stage: String::new(),
            code: String::new(),
            message: String::new(),
            payload: json!({}),
        };
        let value = run_stage_value("", &event);
        assert_eq!(value["run_id"], "");
        assert_eq!(value["ts"], "");
        assert_eq!(value["stage"], "");
        assert_eq!(value["code"], "");
        assert_eq!(value["message"], "");
        // Should still have all required fields present
        for field in STAGE_REQUIRED_FIELDS {
            assert!(value.get(*field).is_some(), "missing field `{field}`");
        }
    }

    #[test]
    fn run_complete_value_is_deterministic() {
        let report = test_report(
            vec![test_event(1, "ingest", "ingest.ok")],
            vec![json!({"k": "v"})],
        );
        let value1 = run_complete_value(&report);
        let value2 = run_complete_value(&report);
        assert_eq!(
            value1, value2,
            "run_complete_value should produce identical output for same input"
        );
        let json1 = serde_json::to_string(&value1).expect("serialize");
        let json2 = serde_json::to_string(&value2).expect("serialize");
        assert_eq!(json1, json2, "serialized JSON should be byte-identical");
    }

    #[test]
    fn run_start_value_has_exactly_three_fields() {
        let value = run_start_value(json!({"backend": "auto"}));
        let obj = value.as_object().expect("should be object");
        assert_eq!(
            obj.len(),
            3,
            "run_start should have exactly 3 fields (event, schema_version, request), got {}",
            obj.len()
        );
        assert!(obj.contains_key("event"));
        assert!(obj.contains_key("schema_version"));
        assert!(obj.contains_key("request"));
    }

    #[test]
    fn test_run_start_has_schema_version() {
        let value = run_start_value(json!({"backend": "auto"}));
        assert_eq!(
            value["schema_version"],
            super::ROBOT_SCHEMA_VERSION,
            "run_start event should contain schema_version"
        );
    }

    #[test]
    fn test_run_error_has_schema_version() {
        let value = run_error_value("something failed", "FW-ROBOT-EXEC");
        assert_eq!(
            value["schema_version"],
            super::ROBOT_SCHEMA_VERSION,
            "run_error event should contain schema_version"
        );
    }

    #[test]
    fn test_run_stage_has_schema_version() {
        let event = RunEvent {
            seq: 1,
            ts_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            stage: "ingest".to_owned(),
            code: "ingest.start".to_owned(),
            message: "begin".to_owned(),
            payload: json!({"input": "file.wav"}),
        };
        let value = run_stage_value("run-sv", &event);
        assert_eq!(
            value["schema_version"],
            super::ROBOT_SCHEMA_VERSION,
            "stage event should contain schema_version"
        );
    }

    #[test]
    fn test_run_complete_has_schema_version() {
        let report = test_report(vec![], vec![]);
        let value = run_complete_value(&report);
        assert_eq!(
            value["schema_version"],
            super::ROBOT_SCHEMA_VERSION,
            "run_complete event should contain schema_version"
        );
    }

    #[test]
    fn test_schema_version_is_valid_semver() {
        let version = super::ROBOT_SCHEMA_VERSION;
        let parts: Vec<&str> = version.split('.').collect();
        assert_eq!(
            parts.len(),
            3,
            "schema version should have 3 parts (major.minor.patch), got: {version}"
        );
        for (i, part) in parts.iter().enumerate() {
            assert!(
                part.parse::<u32>().is_ok(),
                "schema version part {i} ({part}) should be a valid integer"
            );
        }
    }

    #[test]
    fn test_emit_robot_error_from_fw_has_code() {
        use crate::error::FwError;

        // Test with a few representative FwError variants to verify the
        // JSON envelope produced by emit_robot_error_from_fw contains the
        // expected error_code() and message.
        let cases: Vec<(FwError, &str)> = vec![
            (
                FwError::Io(std::io::Error::other("disk read failed")),
                "FW-IO",
            ),
            (
                FwError::BackendUnavailable("whisper not found".to_owned()),
                "FW-BACKEND-UNAVAILABLE",
            ),
            (FwError::Cancelled("user abort".to_owned()), "FW-CANCELLED"),
            (
                FwError::StageTimeout {
                    stage: "backend".to_owned(),
                    budget_ms: 5000,
                },
                "FW-STAGE-TIMEOUT",
            ),
            (FwError::Storage("database locked".to_owned()), "FW-STORAGE"),
        ];

        for (error, expected_code) in &cases {
            // We cannot capture stdout in a unit test easily, so we verify
            // the JSON value that would be emitted by reconstructing it the
            // same way emit_robot_error_from_fw does.
            let value = json!({
                "event": "run_error",
                "schema_version": super::ROBOT_SCHEMA_VERSION,
                "code": error.error_code(),
                "message": error.to_string(),
            });

            assert_eq!(value["event"], "run_error");
            assert_eq!(
                value["code"].as_str().unwrap(),
                *expected_code,
                "error_code mismatch for {:?}",
                error
            );
            assert!(
                !value["message"].as_str().unwrap().is_empty(),
                "message should not be empty for {:?}",
                error
            );
            assert_eq!(value["schema_version"], super::ROBOT_SCHEMA_VERSION);

            // Verify all required run_error fields are present.
            for field in super::RUN_ERROR_REQUIRED_FIELDS {
                assert!(
                    value.get(*field).is_some(),
                    "missing required field `{field}` in emit_robot_error_from_fw output"
                );
            }
        }
    }

    // ── backends.discovery tests ──

    fn make_test_backends_report() -> crate::model::BackendsReport {
        use crate::model::{BackendDiscoveryEntry, BackendKind, EngineCapabilities};

        crate::model::BackendsReport {
            backends: vec![
                BackendDiscoveryEntry {
                    name: "whisper.cpp".to_owned(),
                    kind: BackendKind::WhisperCpp,
                    available: true,
                    capabilities: EngineCapabilities {
                        supports_diarization: false,
                        supports_translation: true,
                        supports_word_timestamps: true,
                        supports_gpu: true,
                        supports_streaming: false,
                    },
                },
                BackendDiscoveryEntry {
                    name: "insanely-fast-whisper".to_owned(),
                    kind: BackendKind::InsanelyFast,
                    available: false,
                    capabilities: EngineCapabilities {
                        supports_diarization: true,
                        supports_translation: true,
                        supports_word_timestamps: true,
                        supports_gpu: true,
                        supports_streaming: false,
                    },
                },
                BackendDiscoveryEntry {
                    name: "whisper-diarization".to_owned(),
                    kind: BackendKind::WhisperDiarization,
                    available: false,
                    capabilities: EngineCapabilities {
                        supports_diarization: true,
                        supports_translation: false,
                        supports_word_timestamps: false,
                        supports_gpu: true,
                        supports_streaming: false,
                    },
                },
            ],
        }
    }

    #[test]
    fn backends_discovery_event_type_is_correct() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        assert_eq!(value["event"], "backends.discovery");
    }

    #[test]
    fn backends_discovery_has_schema_version() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        assert_eq!(value["schema_version"], super::ROBOT_SCHEMA_VERSION);
    }

    #[test]
    fn backends_discovery_contains_required_fields() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        for field in super::BACKENDS_DISCOVERY_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "backends.discovery missing required field `{field}`"
            );
        }
    }

    #[test]
    fn backends_discovery_has_exactly_required_fields() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        let obj = value.as_object().expect("should be object");
        for key in obj.keys() {
            assert!(
                super::BACKENDS_DISCOVERY_REQUIRED_FIELDS.contains(&key.as_str()),
                "unexpected field `{key}` in backends.discovery output"
            );
        }
        for field in super::BACKENDS_DISCOVERY_REQUIRED_FIELDS {
            assert!(
                obj.contains_key(*field),
                "missing required field `{field}` in backends.discovery output"
            );
        }
    }

    #[test]
    fn backends_discovery_backends_is_array() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        assert!(
            value["backends"].is_array(),
            "backends field should be an array"
        );
    }

    #[test]
    fn backends_discovery_includes_all_three_backends() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        let backends = value["backends"].as_array().expect("backends array");
        assert_eq!(backends.len(), 3);
    }

    #[test]
    fn backends_discovery_entry_has_expected_fields() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        let backends = value["backends"].as_array().expect("backends array");

        let expected_entry_fields = ["name", "kind", "available", "capabilities"];
        for entry in backends {
            for field in &expected_entry_fields {
                assert!(
                    entry.get(*field).is_some(),
                    "backend entry missing field `{field}`: {entry}"
                );
            }
        }
    }

    #[test]
    fn backends_discovery_entry_capabilities_has_expected_flags() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        let backends = value["backends"].as_array().expect("backends array");

        let expected_cap_fields = [
            "supports_diarization",
            "supports_translation",
            "supports_word_timestamps",
            "supports_gpu",
            "supports_streaming",
        ];
        for entry in backends {
            let caps = &entry["capabilities"];
            for field in &expected_cap_fields {
                assert!(
                    caps.get(*field).is_some(),
                    "capabilities missing field `{field}` in entry: {entry}"
                );
                assert!(
                    caps[*field].is_boolean(),
                    "capabilities.{field} should be boolean in entry: {entry}"
                );
            }
        }
    }

    #[test]
    fn backends_discovery_whisper_cpp_capabilities_are_correct() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        let backends = value["backends"].as_array().expect("backends array");
        let wcpp = backends
            .iter()
            .find(|b| b["kind"] == "whisper_cpp")
            .expect("whisper_cpp entry");
        assert_eq!(wcpp["name"], "whisper.cpp");
        assert_eq!(wcpp["available"], true);
        assert_eq!(wcpp["capabilities"]["supports_diarization"], false);
        assert_eq!(wcpp["capabilities"]["supports_translation"], true);
        assert_eq!(wcpp["capabilities"]["supports_word_timestamps"], true);
        assert_eq!(wcpp["capabilities"]["supports_gpu"], true);
        assert_eq!(wcpp["capabilities"]["supports_streaming"], false);
    }

    #[test]
    fn backends_discovery_insanely_fast_capabilities_are_correct() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        let backends = value["backends"].as_array().expect("backends array");
        let ifw = backends
            .iter()
            .find(|b| b["kind"] == "insanely_fast")
            .expect("insanely_fast entry");
        assert_eq!(ifw["name"], "insanely-fast-whisper");
        assert_eq!(ifw["available"], false);
        assert_eq!(ifw["capabilities"]["supports_diarization"], true);
        assert_eq!(ifw["capabilities"]["supports_translation"], true);
    }

    #[test]
    fn backends_discovery_whisper_diarization_capabilities_are_correct() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        let backends = value["backends"].as_array().expect("backends array");
        let wd = backends
            .iter()
            .find(|b| b["kind"] == "whisper_diarization")
            .expect("whisper_diarization entry");
        assert_eq!(wd["name"], "whisper-diarization");
        assert_eq!(wd["available"], false);
        assert_eq!(wd["capabilities"]["supports_diarization"], true);
        assert_eq!(wd["capabilities"]["supports_translation"], false);
        assert_eq!(wd["capabilities"]["supports_word_timestamps"], false);
    }

    #[test]
    fn backends_discovery_serializes_to_single_ndjson_line() {
        let report = make_test_backends_report();
        let value = super::backends_discovery_value(&report);
        let line = serde_json::to_string(&value).expect("serialize");
        assert!(
            !line.contains('\n'),
            "NDJSON line must not contain newlines"
        );
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("parse back");
        assert_eq!(parsed["event"], "backends.discovery");
    }

    #[test]
    fn backends_discovery_round_trips_through_json() {
        let report = make_test_backends_report();
        let original = super::backends_discovery_value(&report);
        let json_str = serde_json::to_string(&original).expect("serialize");
        let round_tripped: serde_json::Value =
            serde_json::from_str(&json_str).expect("deserialize");
        assert_eq!(original, round_tripped);
    }

    #[test]
    fn backends_discovery_with_empty_backends() {
        let report = crate::model::BackendsReport { backends: vec![] };
        let value = super::backends_discovery_value(&report);
        assert_eq!(value["event"], "backends.discovery");
        let backends = value["backends"].as_array().expect("backends array");
        assert!(backends.is_empty());
        // Required fields still present.
        for field in super::BACKENDS_DISCOVERY_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "missing field `{field}` with empty backends"
            );
        }
    }

    #[test]
    fn backends_discovery_value_is_deterministic() {
        let report = make_test_backends_report();
        let v1 = super::backends_discovery_value(&report);
        let v2 = super::backends_discovery_value(&report);
        assert_eq!(v1, v2);
        let json1 = serde_json::to_string(&v1).expect("serialize");
        let json2 = serde_json::to_string(&v2).expect("serialize");
        assert_eq!(json1, json2, "serialized JSON should be byte-identical");
    }

    #[test]
    fn build_backends_report_returns_all_registered_backends() {
        let report = super::build_backends_report();
        assert_eq!(
            report.backends.len(),
            6,
            "should have exactly 6 backends (incl. 3 native pilots), got {}",
            report.backends.len()
        );
    }

    #[test]
    fn build_backends_report_covers_all_backend_kinds() {
        use crate::model::BackendKind;

        let report = super::build_backends_report();
        let kinds: Vec<BackendKind> = report.backends.iter().map(|b| b.kind).collect();
        assert!(kinds.contains(&BackendKind::WhisperCpp));
        assert!(kinds.contains(&BackendKind::InsanelyFast));
        assert!(kinds.contains(&BackendKind::WhisperDiarization));
    }

    #[test]
    fn build_backends_report_names_are_non_empty() {
        let report = super::build_backends_report();
        for entry in &report.backends {
            assert!(
                !entry.name.is_empty(),
                "backend name should not be empty for {:?}",
                entry.kind
            );
        }
    }

    #[test]
    fn build_backends_report_produces_valid_discovery_event() {
        let report = super::build_backends_report();
        let value = super::backends_discovery_value(&report);
        assert_eq!(value["event"], "backends.discovery");
        assert_eq!(value["schema_version"], super::ROBOT_SCHEMA_VERSION);
        let backends = value["backends"].as_array().expect("backends array");
        assert_eq!(backends.len(), 6);
        // Each entry has required structure.
        for entry in backends {
            assert!(entry["name"].is_string());
            assert!(entry["kind"].is_string());
            assert!(entry["available"].is_boolean());
            assert!(entry["capabilities"].is_object());
        }
    }

    #[test]
    fn backends_discovery_schema_example_satisfies_required_fields() {
        let schema = super::robot_schema_value();
        let disc = &schema["events"]["backends.discovery"];
        let required = disc["required"].as_array().expect("required array");
        let example = &disc["example"];
        for field in required {
            let field_name = field.as_str().expect("field string");
            assert!(
                example.get(field_name).is_some(),
                "schema example for backends.discovery missing required field `{field_name}`"
            );
        }
    }

    // ── routing_decision tests ──

    #[test]
    fn routing_decision_event_type_is_correct() {
        let payload = json!({
            "decision_id": "dec-1",
            "chosen_action": "try_whisper_cpp",
            "calibration_score": 0.91,
            "e_process": 1.23,
            "fallback_active": false,
            "recommended_order": ["whisper_cpp", "insanely_fast"],
            "mode": "adaptive",
        });
        let value = super::routing_decision_value(
            "run-123",
            "2026-02-22T00:00:00Z",
            "backend.routing.decision_contract",
            &payload,
        );
        assert_eq!(value["event"], "routing_decision");
        assert_eq!(value["schema_version"], super::ROBOT_SCHEMA_VERSION);
    }

    #[test]
    fn routing_decision_contains_required_fields() {
        let value = super::routing_decision_value(
            "run-123",
            "2026-02-22T00:00:00Z",
            "backend.routing.decision_contract",
            &json!({}),
        );
        for field in super::ROUTING_DECISION_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "routing_decision missing required field `{field}`"
            );
        }
    }

    #[test]
    fn borrowed_routing_decision_serialization_matches_owned_value_bytes() {
        let cases = [
            json!({
                "decision_id": "dec-1",
                "chosen_action": "try_whisper_cpp",
                "calibration_score": 0.91,
                "e_process": 1.23,
                "fallback_active": false,
                "recommended_order": ["whisper_cpp", "insanely_fast"],
                "mode": "adaptive",
            }),
            json!({}),
            json!({
                "decision_id": null,
                "chosen_action": {"nested": ["λ", "🎧", {"quote": "\""}]},
                "calibration_score": -0.0,
                "e_process": 1.0e30,
                "fallback_active": true,
                "recommended_order": [{"backend": "native"}, null],
                "mode": "safe\nmode",
                "ignored": "must not be emitted",
            }),
        ];

        for (index, payload) in cases.iter().enumerate() {
            let run_id = format!("run-{index}-λ");
            let ts = format!("2026-07-14T00:00:0{index}Z");
            let code = format!("backend.routing.case_{index}");
            let owned = serde_json::to_vec(&routing_decision_value(&run_id, &ts, &code, payload))
                .expect("owned routing decision");
            let borrowed =
                serde_json::to_vec(&BorrowedRoutingDecision::new(&run_id, &ts, &code, payload))
                    .expect("borrowed routing decision");
            assert_eq!(borrowed, owned, "case {index} byte parity");
            assert_eq!(
                routing_decision_line(&run_id, &ts, &code, payload)
                    .expect("routing decision line")
                    .as_bytes(),
                owned,
                "case {index} production line parity",
            );
        }

        assert_eq!(
            routing_decision_line(
                "run-123",
                "2026-02-22T00:00:00Z",
                "backend.routing.decision_contract",
                &cases[0],
            )
            .expect("golden routing decision"),
            r#"{"event":"routing_decision","schema_version":"1.1.0","run_id":"run-123","ts":"2026-02-22T00:00:00Z","code":"backend.routing.decision_contract","decision_id":"dec-1","chosen_action":"try_whisper_cpp","calibration_score":0.91,"e_process":1.23,"fallback_active":false,"recommended_order":["whisper_cpp","insanely_fast"],"mode":"adaptive"}"#,
        );
    }

    #[test]
    #[ignore = "perf microbench, not a correctness gate"]
    fn borrowed_routing_decision_serialization_perf() {
        use sha2::{Digest as _, Sha256};
        use std::hint::black_box;
        use std::time::Instant;

        const SAMPLES: usize = 21;
        const CALIBRATION_ITERATIONS: usize = 32;
        const TARGET_ARM_NS: u128 = 40_000_000;

        struct RoutingRow {
            run_id: String,
            ts: String,
            code: String,
            payload: serde_json::Value,
        }

        fn fixture_rows() -> Vec<RoutingRow> {
            (0..20)
                .map(|index| RoutingRow {
                    run_id: format!("run-{index:02}-0123456789abcdef"),
                    ts: format!("2026-07-14T00:00:{index:02}Z"),
                    code: if index % 3 == 0 {
                        "backend.routing.safe_mode".to_owned()
                    } else {
                        "backend.routing.decision_contract".to_owned()
                    },
                    payload: json!({
                        "decision_id": format!("decision-{index:02}"),
                        "chosen_action": if index % 2 == 0 { "native" } else { "whisper_cpp" },
                        "calibration_score": 0.75 + f64::from(index) / 100.0,
                        "e_process": 1.25 + f64::from(index) / 10.0,
                        "fallback_active": index % 3 == 0,
                        "recommended_order": ["native", "whisper_cpp", "insanely_fast"],
                        "mode": if index % 3 == 0 { "safe" } else { "adaptive" },
                        "ignored_evidence": {
                            "posterior": [0.5, 0.3, 0.2],
                            "note": "stored payload remains borrowed λ 🎧",
                        },
                    }),
                })
                .collect()
        }

        fn time_owned(rows: &[RoutingRow], iterations: usize) -> u128 {
            let started = Instant::now();
            for _ in 0..iterations {
                for row in rows {
                    let value = routing_decision_value(
                        black_box(&row.run_id),
                        black_box(&row.ts),
                        black_box(&row.code),
                        black_box(&row.payload),
                    );
                    let line =
                        serde_json::to_string(black_box(&value)).expect("owned routing decision");
                    drop(black_box(line));
                }
            }
            started.elapsed().as_nanos()
        }

        fn time_borrowed(rows: &[RoutingRow], iterations: usize) -> u128 {
            let started = Instant::now();
            for _ in 0..iterations {
                for row in rows {
                    let line = routing_decision_line(
                        black_box(&row.run_id),
                        black_box(&row.ts),
                        black_box(&row.code),
                        black_box(&row.payload),
                    )
                    .expect("borrowed routing decision");
                    drop(black_box(line));
                }
            }
            started.elapsed().as_nanos()
        }

        fn percentile(values: &[f64], percentile: usize) -> f64 {
            let mut sorted = values.to_vec();
            sorted.sort_by(f64::total_cmp);
            sorted[(sorted.len() - 1) * percentile / 100]
        }

        fn median_ns(values: &[u128]) -> u128 {
            let mut sorted = values.to_vec();
            sorted.sort_unstable();
            sorted[sorted.len() / 2]
        }

        fn coefficient_of_variation(values: &[u128]) -> f64 {
            let mean = values.iter().map(|value| *value as f64).sum::<f64>() / values.len() as f64;
            let variance = values
                .iter()
                .map(|value| {
                    let delta = *value as f64 - mean;
                    delta * delta
                })
                .sum::<f64>()
                / (values.len() - 1) as f64;
            variance.sqrt() / mean
        }

        let rows = fixture_rows();
        let owned_lines = rows
            .iter()
            .map(|row| {
                serde_json::to_string(&routing_decision_value(
                    &row.run_id,
                    &row.ts,
                    &row.code,
                    &row.payload,
                ))
                .expect("owned fixture line")
            })
            .collect::<Vec<_>>();
        let borrowed_lines = rows
            .iter()
            .map(|row| {
                routing_decision_line(&row.run_id, &row.ts, &row.code, &row.payload)
                    .expect("borrowed fixture line")
            })
            .collect::<Vec<_>>();
        assert_eq!(borrowed_lines, owned_lines, "fixture byte parity");
        let output = owned_lines.join("\n");
        let executable = std::fs::read(std::env::current_exe().expect("test executable path"))
            .expect("read test executable");
        eprintln!(
            "routing_decision_borrowed binary_sha256={} rows={} output_bytes={} output_sha256={}",
            crate::hex_lower(&Sha256::digest(executable)),
            rows.len(),
            output.len(),
            crate::hex_lower(&Sha256::digest(output.as_bytes())),
        );

        let calibration = time_owned(&rows, CALIBRATION_ITERATIONS);
        let iterations = ((TARGET_ARM_NS * CALIBRATION_ITERATIONS as u128) / calibration)
            .clamp(128, 10_000) as usize;
        eprintln!(
            "routing_decision_borrowed calibration_iterations={CALIBRATION_ITERATIONS} calibration_ns={calibration} iterations={iterations}"
        );

        for _ in 0..3 {
            black_box(time_owned(&rows, iterations));
            black_box(time_borrowed(&rows, iterations));
        }

        let mut null_ratios = Vec::with_capacity(SAMPLES);
        let mut speedups = Vec::with_capacity(SAMPLES);
        let mut owned_times = Vec::with_capacity(SAMPLES);
        let mut borrowed_times = Vec::with_capacity(SAMPLES);
        for sample in 0..SAMPLES {
            let null_first = time_owned(&rows, iterations);
            let null_second = time_owned(&rows, iterations);
            let (numerator, denominator) = if sample % 2 == 0 {
                (null_first, null_second)
            } else {
                (null_second, null_first)
            };
            null_ratios.push(numerator as f64 / denominator as f64);

            let (owned, borrowed) = if sample % 2 == 0 {
                (
                    time_owned(&rows, iterations),
                    time_borrowed(&rows, iterations),
                )
            } else {
                let borrowed = time_borrowed(&rows, iterations);
                let owned = time_owned(&rows, iterations);
                (owned, borrowed)
            };
            owned_times.push(owned);
            borrowed_times.push(borrowed);
            speedups.push(owned as f64 / borrowed as f64);
        }

        let null_p10 = percentile(&null_ratios, 10);
        let null_median = percentile(&null_ratios, 50);
        let null_p90 = percentile(&null_ratios, 90);
        let speedup_p10 = percentile(&speedups, 10);
        let speedup_median = percentile(&speedups, 50);
        let speedup_p90 = percentile(&speedups, 90);
        let wins = speedups.iter().filter(|ratio| **ratio > 1.0).count();
        eprintln!(
            "routing_decision_borrowed samples={SAMPLES} iterations={iterations} null_p10={null_p10:.6} null_median={null_median:.6} null_p90={null_p90:.6} owned_arm_median_ns={} borrowed_arm_median_ns={} borrowed_cv={:.4}% speedup_p10={speedup_p10:.6} speedup_median={speedup_median:.6} speedup_p90={speedup_p90:.6} wins={wins}/{SAMPLES}",
            median_ns(&owned_times),
            median_ns(&borrowed_times),
            coefficient_of_variation(&borrowed_times) * 100.0,
        );
        eprintln!(
            "routing_decision_borrowed null_ratios={null_ratios:?} speedups={speedups:?} owned_times_ns={owned_times:?} borrowed_times_ns={borrowed_times:?}"
        );

        assert!(
            (0.95..=1.05).contains(&null_median),
            "null median {null_median:.6} outside predeclared guard",
        );
        assert!(
            speedup_p10 > null_p90.max(1.10),
            "candidate p10 {speedup_p10:.6} did not clear max(null p90 {null_p90:.6}, 1.10)",
        );
        assert!(
            wins >= 18,
            "candidate won {wins}/{SAMPLES}; predeclared gate requires at least 18",
        );
    }

    #[test]
    fn routing_decision_schema_example_satisfies_required_fields() {
        let schema = super::robot_schema_value();
        let entry = &schema["events"]["routing_decision"];
        let required = entry["required"].as_array().expect("required array");
        let example = &entry["example"];
        for field in required {
            let field_name = field.as_str().expect("field string");
            assert!(
                example.get(field_name).is_some(),
                "schema example for routing_decision missing required field `{field_name}`"
            );
        }
    }

    // ══════════════════════════════════════════════════════════════════════
    // bd-20g.3: transcript.partial event tests
    // ══════════════════════════════════════════════════════════════════════

    fn make_test_segment() -> crate::model::TranscriptionSegment {
        crate::model::TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(1.5),
            text: "hello world".to_owned(),
            speaker: Some("SPEAKER_00".to_owned()),
            confidence: Some(0.95),
        }
    }

    fn make_test_segment_no_optionals() -> crate::model::TranscriptionSegment {
        crate::model::TranscriptionSegment {
            start_sec: None,
            end_sec: None,
            text: "bare segment".to_owned(),
            speaker: None,
            confidence: None,
        }
    }

    #[test]
    fn transcript_partial_event_type_is_correct() {
        let seg = make_test_segment();
        let value = transcript_partial_value("run-tp", 0, "2026-02-22T00:00:01Z", &seg);
        assert_eq!(value["event"], "transcript.partial");
    }

    #[test]
    fn transcript_partial_has_schema_version() {
        let seg = make_test_segment();
        let value = transcript_partial_value("run-tp", 0, "2026-02-22T00:00:01Z", &seg);
        assert_eq!(value["schema_version"], super::ROBOT_SCHEMA_VERSION);
    }

    #[test]
    fn transcript_partial_contains_required_fields() {
        let seg = make_test_segment();
        let value = transcript_partial_value("run-tp", 0, "2026-02-22T00:00:01Z", &seg);
        for field in TRANSCRIPT_PARTIAL_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "transcript.partial missing required field `{field}`"
            );
        }
    }

    #[test]
    fn transcript_partial_has_exactly_required_fields() {
        let seg = make_test_segment();
        let value = transcript_partial_value("run-tp", 0, "2026-02-22T00:00:01Z", &seg);
        let obj = value.as_object().expect("should be object");
        for key in obj.keys() {
            assert!(
                TRANSCRIPT_PARTIAL_REQUIRED_FIELDS.contains(&key.as_str()),
                "unexpected field `{key}` in transcript.partial output"
            );
        }
        for field in TRANSCRIPT_PARTIAL_REQUIRED_FIELDS {
            assert!(
                obj.contains_key(*field),
                "missing required field `{field}` in transcript.partial output"
            );
        }
    }

    #[test]
    fn transcript_partial_preserves_segment_data() {
        let seg = make_test_segment();
        let value = transcript_partial_value("run-tp", 42, "2026-02-22T00:00:01Z", &seg);
        assert_eq!(value["run_id"], "run-tp");
        assert_eq!(value["seq"], 42);
        assert_eq!(value["ts"], "2026-02-22T00:00:01Z");
        assert_eq!(value["text"], "hello world");
        assert_eq!(value["start_sec"], 0.0);
        assert_eq!(value["end_sec"], 1.5);
        assert_eq!(value["confidence"], 0.95);
        assert_eq!(value["speaker"], "SPEAKER_00");
    }

    #[test]
    fn transcript_partial_with_none_optionals_serializes_nulls() {
        let seg = make_test_segment_no_optionals();
        let value = transcript_partial_value("run-tp", 0, "2026-02-22T00:00:01Z", &seg);
        assert!(
            value["start_sec"].is_null(),
            "None start_sec should be null"
        );
        assert!(value["end_sec"].is_null(), "None end_sec should be null");
        assert!(
            value["confidence"].is_null(),
            "None confidence should be null"
        );
        assert!(value["speaker"].is_null(), "None speaker should be null");
        assert_eq!(value["text"], "bare segment");
    }

    #[test]
    fn transcript_partial_serializes_to_single_ndjson_line() {
        let seg = make_test_segment();
        let value = transcript_partial_value("run-tp", 0, "2026-02-22T00:00:01Z", &seg);
        let line = serde_json::to_string(&value).expect("serialize");
        assert!(
            !line.contains('\n'),
            "NDJSON line must not contain newlines"
        );
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("parse back");
        assert_eq!(parsed["event"], "transcript.partial");
    }

    #[test]
    fn transcript_partial_round_trips_through_json() {
        let seg = make_test_segment();
        let original = transcript_partial_value("run-tp", 5, "2026-02-22T12:00:00Z", &seg);
        let json_str = serde_json::to_string(&original).expect("serialize");
        let round_tripped: serde_json::Value =
            serde_json::from_str(&json_str).expect("deserialize");
        assert_eq!(original, round_tripped);
    }

    #[test]
    fn transcript_partial_value_is_deterministic() {
        let seg = make_test_segment();
        let v1 = transcript_partial_value("run-det", 0, "2026-02-22T00:00:00Z", &seg);
        let v2 = transcript_partial_value("run-det", 0, "2026-02-22T00:00:00Z", &seg);
        assert_eq!(v1, v2);
        let json1 = serde_json::to_string(&v1).expect("serialize");
        let json2 = serde_json::to_string(&v2).expect("serialize");
        assert_eq!(json1, json2, "serialized JSON should be byte-identical");
    }

    #[test]
    fn transcript_partial_with_unicode_text() {
        let seg = crate::model::TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(2.0),
            text: "日本語のテスト".to_owned(),
            speaker: Some("話者_01".to_owned()),
            confidence: Some(0.88),
        };
        let value = transcript_partial_value("run-unicode", 0, "2026-02-22T00:00:00Z", &seg);
        assert_eq!(value["text"], "日本語のテスト");
        assert_eq!(value["speaker"], "話者_01");
        // Single-line NDJSON.
        let line = serde_json::to_string(&value).expect("serialize");
        assert!(!line.contains('\n'));
    }

    #[test]
    fn transcript_partial_with_empty_text() {
        let seg = crate::model::TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(0.5),
            text: String::new(),
            speaker: None,
            confidence: Some(0.1),
        };
        let value = transcript_partial_value("run-empty", 0, "2026-02-22T00:00:00Z", &seg);
        assert_eq!(value["text"], "");
    }

    #[test]
    fn transcript_partial_with_newlines_in_text() {
        let seg = crate::model::TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(1.0),
            text: "line one\nline two".to_owned(),
            speaker: None,
            confidence: None,
        };
        let value = transcript_partial_value("run-nl", 0, "2026-02-22T00:00:00Z", &seg);
        let line = serde_json::to_string(&value).expect("serialize");
        assert!(!line.contains('\n'), "NDJSON must not contain raw newlines");
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("parse back");
        assert!(parsed["text"].as_str().unwrap().contains('\n'));
    }

    #[test]
    fn transcript_partial_seq_zero_is_valid() {
        let seg = make_test_segment();
        let value = transcript_partial_value("run-tp", 0, "2026-02-22T00:00:00Z", &seg);
        assert_eq!(value["seq"], 0);
    }

    #[test]
    fn transcript_partial_large_seq() {
        let seg = make_test_segment();
        let value = transcript_partial_value("run-tp", u64::MAX, "2026-02-22T00:00:00Z", &seg);
        assert_eq!(value["seq"], u64::MAX);
    }

    #[test]
    fn transcript_partial_with_zero_timestamps() {
        let seg = crate::model::TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(0.0),
            text: "instant".to_owned(),
            speaker: None,
            confidence: Some(1.0),
        };
        let value = transcript_partial_value("run-zero-ts", 0, "2026-02-22T00:00:00Z", &seg);
        assert_eq!(value["start_sec"], 0.0);
        assert_eq!(value["end_sec"], 0.0);
    }

    #[test]
    fn transcript_partial_with_high_precision_timestamps() {
        let seg = crate::model::TranscriptionSegment {
            start_sec: Some(123.456_789),
            end_sec: Some(456.789_012),
            text: "precise".to_owned(),
            speaker: None,
            confidence: Some(0.999_999),
        };
        let value = transcript_partial_value("run-prec", 0, "2026-02-22T00:00:00Z", &seg);
        assert_eq!(value["start_sec"], 123.456_789);
        assert_eq!(value["end_sec"], 456.789_012);
    }

    #[test]
    fn transcript_partial_with_empty_run_id() {
        let seg = make_test_segment();
        let value = transcript_partial_value("", 0, "2026-02-22T00:00:00Z", &seg);
        assert_eq!(value["run_id"], "");
        // Still has all required fields.
        for field in TRANSCRIPT_PARTIAL_REQUIRED_FIELDS {
            assert!(value.get(*field).is_some(), "missing field `{field}`");
        }
    }

    #[test]
    fn transcript_partial_field_types_are_correct() {
        let seg = make_test_segment();
        let value = transcript_partial_value("run-types", 1, "2026-02-22T00:00:00Z", &seg);
        assert!(value["event"].is_string());
        assert!(value["schema_version"].is_string());
        assert!(value["run_id"].is_string());
        assert!(value["seq"].is_u64());
        assert!(value["ts"].is_string());
        assert!(value["text"].is_string());
        assert!(value["start_sec"].is_f64());
        assert!(value["end_sec"].is_f64());
        assert!(value["confidence"].is_f64());
        assert!(value["speaker"].is_string());
    }

    #[test]
    fn transcript_partial_schema_example_satisfies_required_fields() {
        let schema = super::robot_schema_value();
        let tp = &schema["events"]["transcript.partial"];
        let required = tp["required"].as_array().expect("required array");
        let example = &tp["example"];
        for field in required {
            let field_name = field.as_str().expect("field string");
            assert!(
                example.get(field_name).is_some(),
                "schema example for transcript.partial missing required field `{field_name}`"
            );
        }
    }

    // ══════════════════════════════════════════════════════════════════════
    // bd-20g.5: health.report event tests
    // ══════════════════════════════════════════════════════════════════════

    fn make_test_health_report() -> super::HealthReport {
        super::HealthReport {
            ts: "2026-02-22T00:00:00Z".to_owned(),
            backends: vec![
                super::DependencyCheck {
                    name: "whisper.cpp".to_owned(),
                    available: true,
                    path: Some("/usr/local/bin/whisper-cli".to_owned()),
                    version: None,
                    issues: vec![],
                },
                super::DependencyCheck {
                    name: "insanely-fast-whisper".to_owned(),
                    available: false,
                    path: None,
                    version: None,
                    issues: vec!["insanely-fast-whisper not found".to_owned()],
                },
            ],
            ffmpeg: super::DependencyCheck {
                name: "ffmpeg".to_owned(),
                available: true,
                path: Some("/usr/bin/ffmpeg".to_owned()),
                version: None,
                issues: vec![],
            },
            database: super::DependencyCheck {
                name: "database".to_owned(),
                available: true,
                path: Some("/tmp/test.sqlite3".to_owned()),
                version: None,
                issues: vec![],
            },
            resources: super::ResourceSnapshot {
                disk_free_bytes: None,
                disk_total_bytes: None,
                memory_available_bytes: Some(8_000_000_000),
                memory_total_bytes: Some(16_000_000_000),
            },
            audio_input: super::AudioInputCheck {
                probed: true,
                available: true,
                default_device: Some("MacBook Pro Microphone".to_owned()),
                device_count: 1,
                backend: "cpal",
                issues: vec![],
            },
            overall_status: super::CheckStatus::Ok,
        }
    }

    #[test]
    fn health_report_event_type_is_correct() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        assert_eq!(value["event"], "health.report");
    }

    #[test]
    fn health_report_has_schema_version() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        assert_eq!(value["schema_version"], super::ROBOT_SCHEMA_VERSION);
    }

    #[test]
    fn health_report_contains_required_fields() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        for field in HEALTH_REPORT_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "health.report missing required field `{field}`"
            );
        }
    }

    #[test]
    fn health_report_has_exactly_required_fields() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        let obj = value.as_object().expect("should be object");
        for key in obj.keys() {
            assert!(
                HEALTH_REPORT_REQUIRED_FIELDS.contains(&key.as_str()),
                "unexpected field `{key}` in health.report output"
            );
        }
        for field in HEALTH_REPORT_REQUIRED_FIELDS {
            assert!(
                obj.contains_key(*field),
                "missing required field `{field}` in health.report output"
            );
        }
    }

    #[test]
    fn health_report_backends_is_array() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        assert!(value["backends"].is_array(), "backends should be array");
        assert_eq!(value["backends"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn health_report_ffmpeg_is_object() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        assert!(value["ffmpeg"].is_object(), "ffmpeg should be object");
        assert_eq!(value["ffmpeg"]["name"], "ffmpeg");
        assert_eq!(value["ffmpeg"]["available"], true);
    }

    #[test]
    fn health_report_database_is_object() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        assert!(value["database"].is_object(), "database should be object");
        assert_eq!(value["database"]["name"], "database");
        assert_eq!(value["database"]["available"], true);
    }

    #[test]
    fn health_report_resources_is_object() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        assert!(value["resources"].is_object(), "resources should be object");
        assert_eq!(
            value["resources"]["memory_available_bytes"],
            8_000_000_000_u64
        );
        assert_eq!(value["resources"]["memory_total_bytes"], 16_000_000_000_u64);
    }

    #[test]
    fn health_report_overall_status_ok() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        assert_eq!(value["overall_status"], "ok");
    }

    #[test]
    fn health_report_overall_status_degraded() {
        let mut report = make_test_health_report();
        report.overall_status = super::CheckStatus::Degraded;
        let value = super::health_report_value(&report);
        assert_eq!(value["overall_status"], "degraded");
    }

    #[test]
    fn health_report_overall_status_unavailable() {
        let mut report = make_test_health_report();
        report.overall_status = super::CheckStatus::Unavailable;
        let value = super::health_report_value(&report);
        assert_eq!(value["overall_status"], "unavailable");
    }

    #[test]
    fn health_report_serializes_to_single_ndjson_line() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        let line = serde_json::to_string(&value).expect("serialize");
        assert!(
            !line.contains('\n'),
            "NDJSON line must not contain newlines"
        );
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("parse back");
        assert_eq!(parsed["event"], "health.report");
    }

    #[test]
    fn health_report_round_trips_through_json() {
        let report = make_test_health_report();
        let original = super::health_report_value(&report);
        let json_str = serde_json::to_string(&original).expect("serialize");
        let round_tripped: serde_json::Value =
            serde_json::from_str(&json_str).expect("deserialize");
        assert_eq!(original, round_tripped);
    }

    #[test]
    fn health_report_with_no_backends() {
        let mut report = make_test_health_report();
        report.backends = vec![];
        let value = super::health_report_value(&report);
        let backends = value["backends"].as_array().expect("backends array");
        assert!(backends.is_empty());
        // Required fields still present.
        for field in HEALTH_REPORT_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "missing field `{field}` with empty backends"
            );
        }
    }

    #[test]
    fn health_report_backend_entry_has_expected_fields() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        let backends = value["backends"].as_array().expect("backends array");
        let expected_fields = ["name", "available", "path", "version", "issues"];
        for entry in backends {
            for field in &expected_fields {
                assert!(
                    entry.get(*field).is_some(),
                    "backend entry missing field `{field}`: {entry}"
                );
            }
        }
    }

    #[test]
    fn health_report_unavailable_backend_has_issues() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        let backends = value["backends"].as_array().expect("backends array");
        let unavailable = backends
            .iter()
            .find(|b| b["available"] == false)
            .expect("should have unavailable backend");
        let issues = unavailable["issues"].as_array().expect("issues array");
        assert!(!issues.is_empty(), "unavailable backend should have issues");
    }

    #[test]
    fn health_report_available_backend_has_no_issues() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        let backends = value["backends"].as_array().expect("backends array");
        let available = backends
            .iter()
            .find(|b| b["available"] == true)
            .expect("should have available backend");
        let issues = available["issues"].as_array().expect("issues array");
        assert!(issues.is_empty(), "available backend should have no issues");
    }

    #[test]
    fn health_report_resources_with_all_none() {
        let mut report = make_test_health_report();
        report.resources = super::ResourceSnapshot {
            disk_free_bytes: None,
            disk_total_bytes: None,
            memory_available_bytes: None,
            memory_total_bytes: None,
        };
        let value = super::health_report_value(&report);
        assert!(value["resources"]["disk_free_bytes"].is_null());
        assert!(value["resources"]["disk_total_bytes"].is_null());
        assert!(value["resources"]["memory_available_bytes"].is_null());
        assert!(value["resources"]["memory_total_bytes"].is_null());
    }

    #[test]
    fn health_report_resources_with_all_populated() {
        let mut report = make_test_health_report();
        report.resources = super::ResourceSnapshot {
            disk_free_bytes: Some(100_000_000_000),
            disk_total_bytes: Some(500_000_000_000),
            memory_available_bytes: Some(8_000_000_000),
            memory_total_bytes: Some(32_000_000_000),
        };
        let value = super::health_report_value(&report);
        assert_eq!(value["resources"]["disk_free_bytes"], 100_000_000_000_u64);
        assert_eq!(value["resources"]["disk_total_bytes"], 500_000_000_000_u64);
        assert_eq!(
            value["resources"]["memory_available_bytes"],
            8_000_000_000_u64
        );
        assert_eq!(value["resources"]["memory_total_bytes"], 32_000_000_000_u64);
    }

    #[test]
    fn health_report_schema_example_satisfies_required_fields() {
        let schema = super::robot_schema_value();
        let hr = &schema["events"]["health.report"];
        let required = hr["required"].as_array().expect("required array");
        let example = &hr["example"];
        for field in required {
            let field_name = field.as_str().expect("field string");
            assert!(
                example.get(field_name).is_some(),
                "schema example for health.report missing required field `{field_name}`"
            );
        }
    }

    #[test]
    fn health_report_preserves_timestamp() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        assert_eq!(value["ts"], "2026-02-22T00:00:00Z");
    }

    #[test]
    fn health_report_database_path_preserved() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        assert_eq!(value["database"]["path"], "/tmp/test.sqlite3");
    }

    #[test]
    fn health_report_ffmpeg_path_preserved() {
        let report = make_test_health_report();
        let value = super::health_report_value(&report);
        assert_eq!(value["ffmpeg"]["path"], "/usr/bin/ffmpeg");
    }

    // --- CheckStatus tests ---

    #[test]
    fn check_status_as_str_all_variants() {
        assert_eq!(super::CheckStatus::Ok.as_str(), "ok");
        assert_eq!(super::CheckStatus::Degraded.as_str(), "degraded");
        assert_eq!(super::CheckStatus::Unavailable.as_str(), "unavailable");
    }

    #[test]
    fn check_status_equality() {
        assert_eq!(super::CheckStatus::Ok, super::CheckStatus::Ok);
        assert_eq!(super::CheckStatus::Degraded, super::CheckStatus::Degraded);
        assert_eq!(
            super::CheckStatus::Unavailable,
            super::CheckStatus::Unavailable
        );
        assert_ne!(super::CheckStatus::Ok, super::CheckStatus::Degraded);
        assert_ne!(super::CheckStatus::Ok, super::CheckStatus::Unavailable);
        assert_ne!(
            super::CheckStatus::Degraded,
            super::CheckStatus::Unavailable
        );
    }

    // --- check_database tests ---

    #[test]
    fn check_database_with_existing_parent() {
        let check = super::check_database(std::path::Path::new("/tmp/test.sqlite3"));
        assert_eq!(check.name, "database");
        assert!(check.available, "/tmp exists so parent is accessible");
        assert!(check.issues.is_empty());
        assert_eq!(check.path.as_deref(), Some("/tmp/test.sqlite3"));
    }

    #[test]
    fn check_database_with_nonexistent_parent() {
        let check =
            super::check_database(std::path::Path::new("/nonexistent_dir_abc123/db.sqlite3"));
        assert!(!check.available, "nonexistent parent should be unavailable");
        assert!(!check.issues.is_empty(), "should report issues");
    }

    #[test]
    fn check_database_with_parent_file_is_unavailable() {
        use std::fs;

        let dir = tempfile::tempdir().expect("tempdir");
        let parent_file = dir.path().join("parent_file");
        fs::write(&parent_file, "not a directory").expect("write");

        let db_path = parent_file.join("db.sqlite3");
        let check = super::check_database(&db_path);
        assert!(
            !check.available,
            "parent file should not be treated as a writable directory"
        );
        assert!(
            check
                .issues
                .iter()
                .any(|issue| issue.contains("parent path is not a directory")),
            "issue should mention parent path not being a directory: {:?}",
            check.issues
        );
    }

    #[test]
    fn check_database_with_relative_path() {
        // A relative path like "db.sqlite3" has parent "" which is treated as
        // the current directory.
        let check = super::check_database(std::path::Path::new("db.sqlite3"));
        assert_eq!(check.name, "database");
        assert!(
            check.available,
            "relative path with empty parent should be ok"
        );
    }

    #[test]
    fn check_database_existing_directory_is_unavailable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let check = super::check_database(dir.path());
        assert!(
            !check.available,
            "directory path should not be treated as a writable database file"
        );
        assert!(
            check
                .issues
                .iter()
                .any(|issue| issue.contains("directory, not a file")),
            "issue should mention directory path: {:?}",
            check.issues
        );
    }

    #[test]
    fn check_database_read_only_file_is_unavailable() {
        use std::fs;

        let dir = tempfile::tempdir().expect("tempdir");
        let db_path = dir.path().join("readonly.sqlite3");
        fs::write(&db_path, "").expect("create db placeholder");

        let mut perms = fs::metadata(&db_path).expect("metadata").permissions();
        perms.set_readonly(true);
        fs::set_permissions(&db_path, perms).expect("set readonly");

        let check = super::check_database(&db_path);
        assert!(
            !check.available,
            "read-only database file should not be reported as writable"
        );
        assert!(
            check
                .issues
                .iter()
                .any(|issue| issue.contains("database file is not writable")),
            "issue should mention unwritable file: {:?}",
            check.issues
        );
    }

    // --- parse_meminfo_kb tests ---

    #[test]
    fn parse_meminfo_kb_typical_value() {
        let result = super::parse_meminfo_kb("  16384000 kB");
        assert_eq!(result, Some(16_384_000 * 1024));
    }

    #[test]
    fn parse_meminfo_kb_without_suffix() {
        let result = super::parse_meminfo_kb("  1024");
        assert_eq!(result, Some(1024 * 1024));
    }

    #[test]
    fn parse_meminfo_kb_non_numeric() {
        let result = super::parse_meminfo_kb("  not_a_number kB");
        assert_eq!(result, None);
    }

    #[test]
    fn parse_meminfo_kb_empty_string() {
        let result = super::parse_meminfo_kb("");
        assert_eq!(result, None);
    }

    #[test]
    fn parse_meminfo_kb_zero() {
        let result = super::parse_meminfo_kb("0 kB");
        assert_eq!(result, Some(0));
    }

    // --- snapshot_resources tests ---

    #[test]
    fn snapshot_resources_returns_valid_struct() {
        let snap =
            super::snapshot_resources(std::path::Path::new(".franken_whisper/storage.sqlite3"));
        #[cfg(unix)]
        {
            // The nearest existing ancestor (the cwd) always has a filesystem.
            let free = snap.disk_free_bytes.expect("disk free on unix");
            let total = snap.disk_total_bytes.expect("disk total on unix");
            assert!(total > 0 && free <= total, "free {free} / total {total}");
        }
        // On Linux with /proc/meminfo, memory fields should be Some.
        // On other platforms, they may be None. Either way the struct is valid.
        if let Some(avail) = snap.memory_available_bytes {
            assert!(avail > 0, "available memory should be positive if present");
        }
        if let Some(total) = snap.memory_total_bytes {
            assert!(total > 0, "total memory should be positive if present");
        }
        if let (Some(avail), Some(total)) = (snap.memory_available_bytes, snap.memory_total_bytes) {
            assert!(
                avail <= total,
                "available memory ({avail}) should not exceed total ({total})"
            );
        }
    }

    // --- build_health_report integration test ---

    #[test]
    fn build_health_report_returns_valid_report() {
        let report = super::build_health_report(std::path::Path::new("/tmp/test_health.sqlite3"));
        assert!(!report.audio_input.probed);
        assert!(report.audio_input.default_device.is_none());
        assert!(report.audio_input.issues[0].contains("fw robot listen --list-devices"));
        // Timestamp should be non-empty.
        assert!(!report.ts.is_empty(), "timestamp should be non-empty");
        // Should have at least one backend.
        assert!(
            !report.backends.is_empty(),
            "should report at least one backend"
        );
        // ffmpeg check should have a name.
        assert_eq!(report.ffmpeg.name, "ffmpeg");
        // database check should have a name.
        assert_eq!(report.database.name, "database");
        // overall_status should be one of the three variants.
        assert!(
            matches!(
                report.overall_status,
                super::CheckStatus::Ok
                    | super::CheckStatus::Degraded
                    | super::CheckStatus::Unavailable
            ),
            "overall_status should be a valid variant"
        );
    }

    #[test]
    fn build_health_report_produces_valid_ndjson_event() {
        let report = super::build_health_report(std::path::Path::new("/tmp/test_health.sqlite3"));
        let value = super::health_report_value(&report);
        assert_eq!(value["event"], "health.report");
        assert_eq!(value["schema_version"], super::ROBOT_SCHEMA_VERSION);
        // Required fields present.
        for field in HEALTH_REPORT_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "build_health_report output missing field `{field}`"
            );
        }
        // Serializes to single line.
        let line = serde_json::to_string(&value).expect("serialize");
        assert!(!line.contains('\n'), "NDJSON must be single line");
    }

    #[test]
    fn build_health_report_backends_have_names() {
        let report = super::build_health_report(std::path::Path::new("/tmp/test.sqlite3"));
        for backend in &report.backends {
            assert!(!backend.name.is_empty(), "backend name should not be empty");
        }
    }

    #[test]
    fn build_health_report_with_nonexistent_db_path() {
        let report =
            super::build_health_report(std::path::Path::new("/nonexistent_abc123/db.sqlite3"));
        assert!(
            !report.database.available,
            "db with nonexistent parent should be unavailable"
        );
        assert!(!report.database.issues.is_empty());
        // Overall status should be degraded or unavailable since db is not accessible.
        assert_ne!(
            report.overall_status,
            super::CheckStatus::Ok,
            "should not be ok when database is unavailable (unless no backends available either)"
        );
    }

    // --- Required fields constants tests ---

    #[test]
    fn transcript_partial_required_fields_are_non_empty_and_unique() {
        use std::collections::HashSet;
        assert!(
            !TRANSCRIPT_PARTIAL_REQUIRED_FIELDS.is_empty(),
            "required fields must not be empty"
        );
        let unique: HashSet<_> = TRANSCRIPT_PARTIAL_REQUIRED_FIELDS.iter().collect();
        assert_eq!(
            unique.len(),
            TRANSCRIPT_PARTIAL_REQUIRED_FIELDS.len(),
            "required fields must be unique"
        );
        for f in TRANSCRIPT_PARTIAL_REQUIRED_FIELDS {
            assert!(!f.is_empty(), "field name must not be empty string");
        }
    }

    #[test]
    fn health_report_required_fields_are_non_empty_and_unique() {
        use std::collections::HashSet;
        assert!(
            !HEALTH_REPORT_REQUIRED_FIELDS.is_empty(),
            "required fields must not be empty"
        );
        let unique: HashSet<_> = HEALTH_REPORT_REQUIRED_FIELDS.iter().collect();
        assert_eq!(
            unique.len(),
            HEALTH_REPORT_REQUIRED_FIELDS.len(),
            "required fields must be unique"
        );
        for f in HEALTH_REPORT_REQUIRED_FIELDS {
            assert!(!f.is_empty(), "field name must not be empty string");
        }
    }

    // --- DependencyCheck edge cases ---

    #[test]
    fn dependency_check_json_with_all_none_optionals() {
        let check = super::DependencyCheck {
            name: "test-dep".to_owned(),
            available: false,
            path: None,
            version: None,
            issues: vec![],
        };
        let json = super::dependency_check_json(&check);
        assert_eq!(json["name"], "test-dep");
        assert_eq!(json["available"], false);
        assert!(json["path"].is_null());
        assert!(json["version"].is_null());
        assert!(json["issues"].as_array().unwrap().is_empty());
    }

    #[test]
    fn dependency_check_json_with_all_populated() {
        let check = super::DependencyCheck {
            name: "ffmpeg".to_owned(),
            available: true,
            path: Some("/usr/bin/ffmpeg".to_owned()),
            version: Some("6.1.2".to_owned()),
            issues: vec!["warning: old version".to_owned()],
        };
        let json = super::dependency_check_json(&check);
        assert_eq!(json["name"], "ffmpeg");
        assert_eq!(json["available"], true);
        assert_eq!(json["path"], "/usr/bin/ffmpeg");
        assert_eq!(json["version"], "6.1.2");
        let issues = json["issues"].as_array().unwrap();
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0], "warning: old version");
    }

    #[test]
    fn dependency_check_json_serializes_to_single_line() {
        let check = super::DependencyCheck {
            name: "test".to_owned(),
            available: true,
            path: Some("/path/with\nnewline".to_owned()),
            version: None,
            issues: vec!["issue with\nnewline".to_owned()],
        };
        let json = super::dependency_check_json(&check);
        let line = serde_json::to_string(&json).expect("serialize");
        assert!(!line.contains('\n'), "should be single line");
    }

    #[test]
    fn transcript_confirm_value_contains_required_fields_and_drift() {
        use crate::speculation::CorrectionDrift;

        let drift = CorrectionDrift {
            wer_approx: 0.12,
            confidence_delta: -0.05,
            segment_count_delta: 1,
            text_edit_distance: 3,
        };
        let value = super::transcript_confirm_value("run-tc", 7, 42, &drift, 210, "whisper-large");
        assert_eq!(value["event"], "transcript.confirm");
        assert_eq!(value["run_id"], "run-tc");
        assert_eq!(value["seq"], 7);
        assert_eq!(value["window_id"], 42);
        assert_eq!(value["quality_model_id"], "whisper-large");
        assert_eq!(value["latency_ms"], 210);
        assert_eq!(value["drift"]["wer_approx"], 0.12);
        assert_eq!(value["drift"]["text_edit_distance"], 3);
        for field in TRANSCRIPT_CONFIRM_REQUIRED_FIELDS {
            assert!(value.get(*field).is_some(), "missing field `{field}`");
        }
    }

    /// bd-robot-event-schema-fixture-stale-t8la: the live confirm lane's
    /// utterance-keyed `transcript.confirm` / `transcript.correct` are a
    /// catalog `live_variant` whose required fields are exactly what the
    /// emitters write, and they lack the speculative form's `window_id`.
    #[test]
    fn live_confirm_lane_events_match_their_catalog_variant() {
        use super::{
            LISTEN_TRANSCRIPT_CONFIRM_REQUIRED_FIELDS, LISTEN_TRANSCRIPT_CORRECT_REQUIRED_FIELDS,
            listen_transcript_confirm_value, listen_transcript_correct_value,
        };

        let segment = TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(1.0),
            text: "ask not".to_owned(),
            speaker: None,
            confidence: Some(0.8),
        };
        let confirm =
            listen_transcript_confirm_value("run-live", 9, "t", 2, "turbo", 0.1, 0.0, 1, 40);
        let correct = listen_transcript_correct_value(
            "run-live",
            10,
            "t",
            2,
            0,
            std::slice::from_ref(&segment),
            "turbo",
            0.5,
            0.2,
            3,
            90,
        );
        let schema = robot_schema_value();
        for (event_name, value, required) in [
            (
                "transcript.confirm",
                confirm,
                LISTEN_TRANSCRIPT_CONFIRM_REQUIRED_FIELDS,
            ),
            (
                "transcript.correct",
                correct,
                LISTEN_TRANSCRIPT_CORRECT_REQUIRED_FIELDS,
            ),
        ] {
            let variant = &schema["events"][event_name]["live_variant"];
            assert_eq!(variant["required"], json!(required), "{event_name}");
            assert_eq!(variant["keyed_by"], "utterance_id");
            assert_eq!(variant["example"]["event"], event_name);
            let mut keys: Vec<&str> = value
                .as_object()
                .expect("event object")
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            let mut expected = required.to_vec();
            expected.sort_unstable();
            assert_eq!(keys, expected, "{event_name} live emitter fields");
            assert!(value.get("window_id").is_none());
        }
    }

    #[test]
    fn live_confirm_lane_reports_unknown_confidence_as_null() {
        let confirm = super::listen_transcript_confirm_value(
            "run-live",
            9,
            "t",
            2,
            "turbo",
            0.0,
            None::<f64>,
            0,
            40,
        );
        let correct = super::listen_transcript_correct_value(
            "run-live",
            10,
            "t",
            2,
            1,
            &[],
            "turbo",
            1.0,
            None::<f64>,
            12,
            90,
        );
        let schema = robot_schema_value();
        for (name, value) in [
            ("transcript.confirm", confirm),
            ("transcript.correct", correct),
        ] {
            assert!(value["drift"]["confidence_delta"].is_null());
            assert_eq!(
                schema["events"][name]["live_variant"]["confidence_delta"]["type"],
                json!(["number", "null"])
            );
            assert!(value["drift"]["wer_approx"].is_number());
            assert!(value["drift"]["text_edit_distance"].is_number());
        }
        let known = super::listen_transcript_confirm_value(
            "run-live",
            11,
            "t",
            3,
            "turbo",
            0.0,
            Some(0.03),
            0,
            40,
        );
        assert_eq!(known["drift"]["confidence_delta"], 0.03);
    }

    #[test]
    fn transcript_retract_value_contains_required_fields_and_reason() {
        let value = super::transcript_retract_value(
            "run-ret",
            5,
            11,
            "quality_correction",
            "whisper-large",
        );
        assert_eq!(value["event"], "transcript.retract");
        assert_eq!(value["retracted_seq"], 5);
        assert_eq!(value["window_id"], 11);
        assert_eq!(value["reason"], "quality_correction");
        assert_eq!(value["quality_model_id"], "whisper-large");
        assert!(value["ts"].is_string());
        for field in TRANSCRIPT_RETRACT_REQUIRED_FIELDS {
            assert!(value.get(*field).is_some(), "missing field `{field}`");
        }
    }

    #[test]
    fn transcript_correct_value_contains_required_fields_and_segments() {
        use crate::model::TranscriptionSegment;
        use crate::speculation::{CorrectionDrift, CorrectionEvent};

        let event = CorrectionEvent {
            correction_id: 7,
            retracted_seq: 3,
            window_id: 42,
            corrected_segments: vec![TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.5),
                text: "corrected text".to_owned(),
                speaker: Some("SPEAKER_00".to_owned()),
                confidence: Some(0.97),
            }],
            quality_model_id: "whisper-large".to_owned(),
            quality_latency_ms: 310,
            quality_confidence_mean: 0.95,
            drift: CorrectionDrift {
                wer_approx: 0.25,
                confidence_delta: 0.12,
                segment_count_delta: 0,
                text_edit_distance: 2,
            },
            corrected_at_rfc3339: "2026-02-22T00:00:01Z".to_owned(),
        };
        let value = super::transcript_correct_value("run-corr", &event);
        assert_eq!(value["event"], "transcript.correct");
        assert_eq!(value["correction_id"], 7);
        assert_eq!(value["replaces_seq"], 3);
        assert_eq!(value["window_id"], 42);
        assert_eq!(value["drift"]["wer_approx"], 0.25);
        let segs = value["segments"].as_array().expect("segments array");
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0]["text"], "corrected text");
        for field in TRANSCRIPT_CORRECT_REQUIRED_FIELDS {
            assert!(value.get(*field).is_some(), "missing field `{field}`");
        }
    }

    #[test]
    fn speculation_stats_value_contains_required_fields() {
        use crate::speculation::SpeculationStats;

        let stats = SpeculationStats {
            windows_processed: 42,
            corrections_emitted: 10,
            confirmations_emitted: 32,
            correction_rate: 0.2381,
            mean_fast_latency_ms: 48.5,
            mean_quality_latency_ms: 207.4,
            current_window_size_ms: 3000,
            mean_drift_wer: 0.11,
        };
        let value = super::speculation_stats_value("run-stats", &stats);
        assert_eq!(value["event"], "transcript.speculation_stats");
        assert_eq!(value["run_id"], "run-stats");
        assert_eq!(value["windows_processed"], 42);
        assert_eq!(value["corrections_emitted"], 10);
        assert_eq!(value["confirmations_emitted"], 32);
        assert_eq!(value["current_window_size_ms"], 3000);
        assert!(value["ts"].is_string());
        for field in SPECULATION_STATS_REQUIRED_FIELDS {
            assert!(value.get(*field).is_some(), "missing field `{field}`");
        }
    }

    #[test]
    fn snapshot_resources_memory_fields_not_swapped() {
        let snap = super::snapshot_resources(std::path::Path::new("."));
        if let (Some(avail), Some(total)) = (snap.memory_available_bytes, snap.memory_total_bytes) {
            assert!(
                avail <= total,
                "memory_available ({avail}) should be <= memory_total ({total})"
            );
            assert!(total >= 1_048_576, "total memory should be >= 1 MiB");
        }
    }

    // -- bd-251: robot.rs edge-case tests --

    #[test]
    fn parse_meminfo_kb_suffix_only_returns_none() {
        use super::parse_meminfo_kb;
        // " kB" → strip suffix → "" → parse fails → None
        assert_eq!(parse_meminfo_kb(" kB"), None);
        // "kB" → strip suffix → "" → parse fails → None
        assert_eq!(parse_meminfo_kb("kB"), None);
    }

    #[test]
    fn parse_meminfo_kb_valid_with_and_without_suffix() {
        use super::parse_meminfo_kb;
        // Normal case with kB suffix.
        assert_eq!(parse_meminfo_kb("16384 kB"), Some(16384 * 1024));
        // No suffix.
        assert_eq!(parse_meminfo_kb("8192"), Some(8192 * 1024));
        // Whitespace only → None.
        assert_eq!(parse_meminfo_kb("   "), None);
    }

    #[test]
    fn check_database_nonexistent_parent_reports_issue() {
        use std::path::Path;
        let dep = super::check_database(Path::new("/nonexistent_xyzzy_dir/test.db"));
        assert!(
            !dep.available,
            "should be unavailable for nonexistent parent"
        );
        assert!(
            !dep.issues.is_empty(),
            "should have issues for nonexistent parent"
        );
        assert!(
            dep.issues[0].contains("parent directory does not exist"),
            "issue should mention parent directory"
        );
    }

    #[test]
    fn check_database_current_dir_is_available() {
        use std::path::Path;
        let dep = super::check_database(Path::new("test.db"));
        // Parent is "" which maps to current dir — should be available.
        assert!(
            dep.available,
            "database in current directory should be available"
        );
        assert!(dep.issues.is_empty(), "should have no issues");
    }

    #[test]
    fn check_ffmpeg_result_has_correct_name() {
        let dep = super::check_ffmpeg();
        assert_eq!(dep.name, "ffmpeg");
        if dep.available {
            assert!(dep.path.is_some(), "path should be Some when available");
            assert!(dep.issues.is_empty(), "no issues when available");
        } else {
            assert!(dep.path.is_none(), "path should be None when unavailable");
            assert!(!dep.issues.is_empty(), "issues when unavailable");
            assert!(dep.issues[0].contains("not found"));
        }
    }

    // -----------------------------------------------------------------------
    // bd-1tl: acceleration_context_from_evidence tests
    // -----------------------------------------------------------------------

    #[test]
    fn acceleration_context_from_evidence_returns_none_on_empty() {
        let evidence: Vec<serde_json::Value> = vec![];
        assert!(super::acceleration_context_from_evidence(&evidence).is_none());
    }

    #[test]
    fn acceleration_context_from_evidence_returns_none_without_required_fields() {
        let evidence = vec![
            json!({"some_key": "some_value"}),
            json!({"logical_stream_owner_id": "trace:accel:none:cpu"}),
            json!({"cancellation_fence": {"epoch": 1}}),
        ];
        assert!(
            super::acceleration_context_from_evidence(&evidence).is_none(),
            "should return None when no single entry has both required fields"
        );
    }

    #[test]
    fn acceleration_context_from_evidence_returns_matching_entry() {
        let matching = json!({
            "logical_stream_owner_id": "trace:acceleration:none:cpu",
            "cancellation_fence": {"epoch": 1, "reason": "budget_exceeded"},
            "extra_field": 42,
        });
        let evidence = vec![json!({"unrelated": true}), matching.clone()];
        let result = super::acceleration_context_from_evidence(&evidence);
        assert!(result.is_some());
        assert_eq!(result.unwrap(), matching);
    }

    #[test]
    fn acceleration_context_from_evidence_returns_last_matching_entry() {
        let first_match = json!({
            "logical_stream_owner_id": "trace:accel:v1",
            "cancellation_fence": {"epoch": 1},
        });
        let second_match = json!({
            "logical_stream_owner_id": "trace:accel:v2",
            "cancellation_fence": {"epoch": 2},
        });
        let evidence = vec![first_match, second_match.clone()];
        let result = super::acceleration_context_from_evidence(&evidence).unwrap();
        assert_eq!(
            result["logical_stream_owner_id"], "trace:accel:v2",
            "should return the last (most recent) matching entry"
        );
    }

    #[test]
    fn acceleration_context_from_evidence_ignores_null_stream_owner() {
        let evidence = vec![json!({
            "logical_stream_owner_id": null,
            "cancellation_fence": {"epoch": 1},
        })];
        assert!(
            super::acceleration_context_from_evidence(&evidence).is_none(),
            "null stream owner should not match (as_str returns None)"
        );
    }

    #[test]
    fn acceleration_context_from_evidence_ignores_non_object_fence() {
        let evidence = vec![json!({
            "logical_stream_owner_id": "trace:accel:cpu",
            "cancellation_fence": "not-an-object",
        })];
        assert!(
            super::acceleration_context_from_evidence(&evidence).is_none(),
            "string cancellation_fence should not match (is_object returns false)"
        );
    }

    #[test]
    fn acceleration_context_from_evidence_ignores_array_fence() {
        let evidence = vec![json!({
            "logical_stream_owner_id": "trace:accel:cpu",
            "cancellation_fence": [1, 2, 3],
        })];
        assert!(
            super::acceleration_context_from_evidence(&evidence).is_none(),
            "array cancellation_fence should not match"
        );
    }

    #[test]
    fn acceleration_context_from_evidence_accepts_empty_object_fence() {
        let entry = json!({
            "logical_stream_owner_id": "trace:accel:cpu",
            "cancellation_fence": {},
        });
        let evidence = vec![entry.clone()];
        let result = super::acceleration_context_from_evidence(&evidence).unwrap();
        assert_eq!(result, entry, "empty object is still a valid object fence");
    }

    #[test]
    fn acceleration_context_from_evidence_skips_numeric_stream_owner() {
        let evidence = vec![json!({
            "logical_stream_owner_id": 12345,
            "cancellation_fence": {"epoch": 1},
        })];
        assert!(
            super::acceleration_context_from_evidence(&evidence).is_none(),
            "numeric stream owner should not match (as_str returns None)"
        );
    }

    // -----------------------------------------------------------------------
    // bd-1tl: run_complete_value includes acceleration_context when present
    // -----------------------------------------------------------------------

    #[test]
    fn run_complete_value_includes_acceleration_context_when_evidence_has_it() {
        use crate::model::{
            BackendKind, BackendParams, InputSource, RunReport, TranscriptionResult,
        };
        use std::path::PathBuf;

        let report = RunReport {
            run_id: "accel-ctx-test".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-02-26T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-26T00:00:01Z".to_owned(),
            input_path: "test.wav".to_owned(),
            normalized_wav_path: "norm.wav".to_owned(),
            request: crate::model::TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("test.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: PathBuf::from("test.db"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "hello".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: vec![],
            warnings: vec![],
            evidence: vec![json!({
                "logical_stream_owner_id": "trace:acceleration:none:cpu",
                "cancellation_fence": {"epoch": 1},
                "logical_stream_kind": "cpu_lane",
            })],
            replay: Default::default(),
        };

        let value = super::run_complete_value(&report);
        assert!(
            value.get("acceleration_context").is_some(),
            "run_complete should include acceleration_context when evidence matches"
        );
        assert_eq!(
            value["acceleration_context"]["logical_stream_owner_id"],
            "trace:acceleration:none:cpu"
        );
    }

    #[test]
    fn run_complete_value_omits_acceleration_context_when_evidence_lacks_it() {
        use crate::model::{
            BackendKind, BackendParams, InputSource, RunReport, TranscriptionResult,
        };
        use std::path::PathBuf;

        let report = RunReport {
            run_id: "no-ctx-test".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-02-26T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-26T00:00:01Z".to_owned(),
            input_path: "test.wav".to_owned(),
            normalized_wav_path: "norm.wav".to_owned(),
            request: crate::model::TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("test.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: PathBuf::from("test.db"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "hello".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: vec![],
            warnings: vec![],
            evidence: vec![json!({"unrelated": "data"})],
            replay: Default::default(),
        };

        let value = super::run_complete_value(&report);
        assert!(
            value.get("acceleration_context").is_none(),
            "run_complete should not include acceleration_context when evidence has no matching entry"
        );
    }

    // -----------------------------------------------------------------------
    // bd-1tl: transcript_retract_value schema compliance
    // -----------------------------------------------------------------------

    #[test]
    fn transcript_retract_value_contains_required_fields() {
        let value = super::transcript_retract_value(
            "run-retract",
            42,
            7,
            "quality model disagrees",
            "whisper-large-v3",
        );
        for field in super::TRANSCRIPT_RETRACT_REQUIRED_FIELDS {
            assert!(
                value.get(*field).is_some(),
                "transcript.retract missing required field `{field}`"
            );
        }
        assert_eq!(value["event"], "transcript.retract");
        assert_eq!(value["retracted_seq"], 42);
        assert_eq!(value["window_id"], 7);
        assert_eq!(value["reason"], "quality model disagrees");
        assert_eq!(value["quality_model_id"], "whisper-large-v3");
    }

    // -----------------------------------------------------------------------
    // bd-1tl: speculation_stats_value edge cases
    // -----------------------------------------------------------------------

    #[test]
    fn speculation_stats_value_zero_windows_produces_zero_rate() {
        let stats = crate::speculation::SpeculationStats {
            windows_processed: 0,
            corrections_emitted: 0,
            confirmations_emitted: 0,
            correction_rate: 0.0,
            mean_fast_latency_ms: 0.0,
            mean_quality_latency_ms: 0.0,
            current_window_size_ms: 5000,
            mean_drift_wer: 0.0,
        };
        let value = super::speculation_stats_value("run-zero", &stats);
        assert_eq!(value["windows_processed"], 0);
        assert_eq!(value["correction_rate"], 0.0);
        assert_eq!(value["current_window_size_ms"], 5000);
    }

    // -----------------------------------------------------------------------
    // bd-1tl: transcript_partial_value edge cases
    // -----------------------------------------------------------------------

    #[test]
    fn transcript_partial_value_with_all_none_optional_fields() {
        use crate::model::TranscriptionSegment;
        let seg = TranscriptionSegment {
            text: "hello".to_owned(),
            start_sec: None,
            end_sec: None,
            confidence: None,
            speaker: None,
        };
        let value = super::transcript_partial_value("run-opt", 0, "2026-02-26T00:00:00Z", &seg);
        assert!(value["start_sec"].is_null());
        assert!(value["end_sec"].is_null());
        assert!(value["confidence"].is_null());
        assert!(value["speaker"].is_null());
        assert_eq!(value["text"], "hello");
    }

    #[test]
    fn transcript_partial_value_with_all_fields_populated() {
        use crate::model::TranscriptionSegment;
        let seg = TranscriptionSegment {
            text: "world".to_owned(),
            start_sec: Some(1.5),
            end_sec: Some(3.25),
            confidence: Some(0.875),
            speaker: Some("SPEAKER_01".to_owned()),
        };
        let value = super::transcript_partial_value("run-full", 5, "2026-02-26T00:01:00Z", &seg);
        assert_eq!(value["text"], "world");
        assert_eq!(value["start_sec"], 1.5);
        assert_eq!(value["end_sec"], 3.25);
        assert_eq!(value["confidence"], 0.875);
        assert_eq!(value["speaker"], "SPEAKER_01");
        assert_eq!(value["seq"], 5);
    }

    // -----------------------------------------------------------------------
    // bd-1tl: backends_discovery_value edge cases
    // -----------------------------------------------------------------------

    #[test]
    fn backends_discovery_value_empty_backends_list() {
        use crate::model::BackendsReport;
        let report = BackendsReport { backends: vec![] };
        let value = super::backends_discovery_value(&report);
        assert_eq!(value["event"], "backends.discovery");
        assert!(value["backends"].as_array().unwrap().is_empty());
    }

    // -----------------------------------------------------------------------
    // bd-1tl: CheckStatus edge cases
    // -----------------------------------------------------------------------

    #[test]
    fn check_status_debug_representation() {
        assert_eq!(format!("{:?}", super::CheckStatus::Ok), "Ok");
        assert_eq!(format!("{:?}", super::CheckStatus::Degraded), "Degraded");
        assert_eq!(
            format!("{:?}", super::CheckStatus::Unavailable),
            "Unavailable"
        );
    }

    #[test]
    fn check_status_copy_semantics() {
        let status = super::CheckStatus::Degraded;
        let copied = status;
        let copied2 = status;
        assert_eq!(copied, copied2);
        assert_eq!(status, super::CheckStatus::Degraded);
    }

    #[test]
    fn capabilities_catalog_is_self_describing_and_complete() {
        let value = super::capabilities_value();
        assert_eq!(value["schema_version"], "franken-whisper-capabilities-v1");
        assert_eq!(value["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(value["preferred_agent_binary"], "fw");
        assert_eq!(
            value["agent_orientation"]["default_models_install"],
            "fw pull all --json"
        );
        assert!(
            value["agent_orientation"]
                .get("sortformer_install")
                .is_none()
        );
        assert_eq!(value["native_compute"]["cpu_backend"], "frankentorch");
        assert_eq!(
            value["native_compute"]["metal_target_compiled"],
            cfg!(target_os = "macos")
        );
        // bd-int8-encoder-mishears-m1q9: the encoder precision policy and its
        // override are discoverable, and agree with the policy the engine runs.
        let precision = &value["native_compute"]["encoder_precision"];
        assert_eq!(precision["override_env"], "FW_ENC_ATTN_OUT_I8I32");
        // bd-77qf / bd-nt0d: the Metal encoder is described by what its
        // kernels compute (f16 weights, f32 activations and accumulation),
        // never as plain f32, and the per-run record is what ran, not the
        // policy decision.
        let metal = &precision["metal_encoder_precision"];
        for family in ["conv_stem", "attn_qkv", "attn_out", "mlp_fc1", "mlp_fc2"] {
            assert_eq!(metal[family], "f16_weights", "{family}: {metal}");
        }
        assert_eq!(metal["attention"], "f32", "{metal}");
        let forced = precision["override_values"]["1"]
            .as_str()
            .expect("override_values.1 text");
        assert!(
            forced.contains("f16") && !forced.contains("in f32"),
            "the Metal encoder must not be described as computing in f32: {forced}"
        );
        assert_eq!(
            precision["per_run_record"],
            "result.raw_output.encoder_execution"
        );
        assert_eq!(
            precision["policy_record"],
            "result.raw_output.encoder_int8_policy"
        );
        assert_eq!(
            precision["calibration_id"],
            crate::native_engine::ENCODER_INT8_CALIBRATION_ID
        );
        assert_eq!(precision["corpus_wer_delta_budget"], 0.0);
        assert_eq!(
            precision["int8_kernels_compiled"],
            cfg!(all(target_arch = "x86_64", target_feature = "avx2"))
        );
        let calibrated = precision["calibrated_models"]
            .as_array()
            .expect("calibrated_models array");
        let models: Vec<&str> = calibrated
            .iter()
            .filter_map(|row| row["model"].as_str())
            .collect();
        assert_eq!(models, ["tiny.en", "large-v3-turbo"]);
        for row in calibrated {
            let delta = row["measured_corpus_wer_delta"]
                .as_f64()
                .expect("measured delta");
            let expected = if !cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
                ("f32", "cpu_feature_fallback")
            } else if delta > 0.0 {
                ("f32", "calibration_wer_budget_exceeded")
            } else {
                ("quality_safe_int8", "calibrated_model_budget_pass")
            };
            assert_eq!(
                (row["default"].as_str(), row["reason"].as_str()),
                (Some(expected.0), Some(expected.1)),
                "{row}"
            );
        }
        assert!(value["compiled_features"].get("gpu_frankentorch").is_none());
        assert!(value["compiled_features"].get("gpu_frankenjax").is_none());
        assert_eq!(
            value["privacy"]["inference_model_downloads_automatic"],
            false
        );
        assert_eq!(
            value["privacy"]["installer_provisions_default_models"],
            true
        );
        assert_eq!(
            value["error_codes"].as_array().map(Vec::len),
            Some(crate::error::ERROR_CODE_CATALOG.len())
        );
        assert!(
            value["structured_commands"]
                .as_array()
                .is_some_and(|commands| commands.iter().any(|entry| {
                    entry["command"] == "fw robot run --input AUDIO" && entry["output"] == "ndjson"
                }))
        );
        // bd-m7fv: the youtube curation subcommands must stay discoverable.
        let commands_text: Vec<String> = value["structured_commands"]
            .as_array()
            .expect("structured commands")
            .iter()
            .filter_map(|entry| entry["command"].as_str().map(str::to_owned))
            .collect();
        assert!(
            commands_text
                .iter()
                .any(|c| c.starts_with("fw youtube run "))
        );
        assert!(
            commands_text
                .iter()
                .any(|c| c.starts_with("fw youtube search "))
        );
        assert!(
            commands_text
                .iter()
                .any(|c| c.starts_with("fw youtube enrich "))
        );
    }

    #[test]
    fn model_registry_keeps_sortformer_release_bound_and_exact() {
        if !ultra_stress_enabled() {
            eprintln!("SKIP model registry cache authentication: ultra stress mode is disabled");
            return;
        }
        let value = super::models_report_value();
        assert_eq!(value["schema_version"], "franken-whisper-model-registry-v2");
        assert_eq!(value["network_access_performed"], false);
        assert_eq!(value["local_paths_emitted"], false);
        let entries = value["models"].as_array().expect("model entries");
        let sortformer = entries
            .iter()
            .find(|entry| entry["id"] == crate::sortformer_conformance::SORTFORMER_MODEL_ID)
            .expect("Sortformer registry entry");
        assert_eq!(sortformer["artifact"]["bytes"], 491_570_584_u64);
        assert_eq!(
            sortformer["artifact"]["redistribution"],
            crate::model_distribution::SORTFORMER_DISTRIBUTION_POLICY
        );
        assert!(sortformer["installed"].is_boolean());
        assert_eq!(
            sortformer["certification"],
            crate::sortformer_conformance::SORTFORMER_CERTIFICATION_STATUS
        );
        assert_eq!(
            sortformer["auto_routing_status"],
            "owner_directed_native_default_accuracy_certification_pending"
        );
        let serialized = serde_json::to_string(&value).expect("model registry JSON");
        assert!(!serialized.contains("/Users/"));
        assert!(!serialized.contains("/home/"));
    }

    #[test]
    fn model_registry_preserves_cache_hash_cancellation() {
        let error = super::models_report_value_with_cancel(|| true)
            .expect_err("cancelled readiness must not be reported as missing");
        assert!(matches!(error, crate::error::FwError::Cancelled(_)));
    }

    #[test]
    fn package_checks_run_at_once_and_keep_their_order() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::{Duration, Instant};

        // Each check waits until all four have started. One after another, the
        // first would wait out the deadline and see only itself.
        let started = AtomicUsize::new(0);
        let check = |value: u8| {
            started.fetch_add(1, Ordering::SeqCst);
            let deadline = Instant::now() + Duration::from_secs(30);
            while started.load(Ordering::SeqCst) < 4 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            (value, started.load(Ordering::SeqCst))
        };
        let results =
            super::checks_at_once(|| check(0), [&|| check(1), &|| check(2), &|| check(3)]);
        assert_eq!(results, [(0, 4), (1, 4), (2, 4), (3, 4)]);
    }

    #[test]
    fn doctor_and_triage_expose_stable_readiness_contracts() {
        if !ultra_stress_enabled() {
            eprintln!("SKIP doctor cache authentication: ultra stress mode is disabled");
            return;
        }
        let db = std::path::Path::new("nonexistent-parent/doctor.sqlite3");
        let doctor = super::doctor_report_value(db);
        assert_eq!(doctor["schema_version"], "franken-whisper-doctor-v1");
        assert_eq!(doctor["mode"], "detect_only");
        assert_eq!(doctor["mutations_performed"], false);
        assert!(doctor["ready"].is_boolean());
        assert!(
            doctor["recommendations"]
                .as_array()
                .is_some_and(|recommendations| !recommendations.is_empty())
        );

        let triage = super::triage_report_value(db);
        assert_eq!(triage["schema_version"], "franken-whisper-triage-v1");
        assert_eq!(triage["quick_ref"]["ready"], doctor["ready"]);
        assert!(triage["quick_ref"]["next_command"].is_string());
        assert_eq!(triage["commands"]["schema"], "fw robot schema");
    }

    #[test]
    fn built_in_agent_guide_names_orientation_and_privacy_boundaries() {
        let guide = super::robot_docs_guide();
        assert!(guide.contains("fw robot triage"));
        assert!(guide.contains("fw models --json"));
        assert!(guide.contains("fw pull all --json"));
        assert!(guide.contains("installer does this automatically"));
        assert!(guide.contains("inference itself never accesses the network"));
    }

    // -----------------------------------------------------------------------
    // bd-rt-events-ghdx: listen session event family + validator
    // -----------------------------------------------------------------------

    fn sample_session_info() -> ListenSessionInfo {
        ListenSessionInfo {
            source: "file-replay".into(),
            capture_backend: "none".into(),
            device: "<fixture>".into(),
            sample_rate_hz: 16_000,
            fast_model: "tiny.en".into(),
            quality_model: None,
            policy: "endpoint-commit".into(),
            step_ms: 300,
            partials: true,
            vad: json!({"min_speech_ms": 250, "endpoint_ms": 600, "gate_db": 9}),
            diarization: None,
        }
    }

    fn sample_stats() -> ListenSessionStats {
        ListenSessionStats {
            audio_sec: 2.5,
            wall_sec: 2.6,
            deltas: 2,
            utterances: 1,
            capture_overruns: 0,
            mean_step_latency_ms: 40.0,
            p95_step_latency_ms: 55.0,
            ttft_ms: Some(390.0),
            policy_holdbacks: 1,
            confirmations_emitted: 0,
            corrections_emitted: 0,
            confirm_lag_p50_ms: None,
            confirm_lag_p95_ms: None,
            confirm_lag_max_ms: None,
            controllers: None,
        }
    }

    /// A minimal well-formed success stream: one utterance, two deltas.
    fn sample_success_stream() -> Vec<serde_json::Value> {
        vec![
            listen_session_start_value("run-l", 0, "t0", &sample_session_info()),
            speech_started_value("run-l", 1, "t1", 1, 0.42),
            transcript_delta_value("run-l", 2, "t2", 1, "hello ", 0.42, 0.90, 2, Some(0.9)),
            transcript_partial_value(
                "run-l",
                3,
                "t3",
                &TranscriptionSegment {
                    start_sec: Some(0.9),
                    end_sec: Some(1.3),
                    text: "wor".into(),
                    speaker: None,
                    confidence: Some(0.5),
                },
            ),
            transcript_delta_value("run-l", 4, "t4", 1, "world", 0.90, 1.40, 1, Some(0.88)),
            utterance_end_value(
                "run-l",
                5,
                "t5",
                1,
                UtteranceEndReason::Endpoint,
                0.42,
                1.40,
                "hello world",
                2,
            ),
            listen_session_stats_value("run-l", 6, "t6", &sample_stats(), true),
        ]
    }

    #[test]
    fn listen_stats_expose_rolling_latency_scope_in_heartbeats_and_final_events() {
        let expected = json!({
            "percentile_scope": "latest_observations_per_lane",
            "percentile_window_observations": 2048,
            "mean_step_latency_ms_scope": "entire_session",
            "confirm_lag_max_ms_scope": "entire_session",
        });
        for is_final in [false, true] {
            let event = listen_session_stats_value("r", 1, "t", &sample_stats(), is_final);
            assert_eq!(event["latency_contract"], expected);
        }
        assert_eq!(
            robot_schema_value()["events"]["listen.session_stats"]["latency_contract"],
            expected
        );
    }

    #[test]
    fn listen_event_values_contain_all_required_fields() {
        let cases: Vec<(&str, &[&str], serde_json::Value)> = vec![
            (
                "listen.session_start",
                LISTEN_SESSION_START_REQUIRED_FIELDS,
                listen_session_start_value("r", 0, "t", &sample_session_info()),
            ),
            (
                "speech_started",
                SPEECH_STARTED_REQUIRED_FIELDS,
                speech_started_value("r", 1, "t", 1, 0.5),
            ),
            (
                "transcript.delta",
                TRANSCRIPT_DELTA_REQUIRED_FIELDS,
                transcript_delta_value("r", 2, "t", 1, "x", 0.0, 0.5, 1, None),
            ),
            (
                "utterance_end",
                UTTERANCE_END_REQUIRED_FIELDS,
                utterance_end_value(
                    "r",
                    3,
                    "t",
                    1,
                    UtteranceEndReason::Endpoint,
                    0.0,
                    0.5,
                    "x",
                    1,
                ),
            ),
            (
                "listen.warning",
                LISTEN_WARNING_REQUIRED_FIELDS,
                listen_warning_value("r", 4, "t", "silent_input", json!({})),
            ),
            (
                "listen.session_stats",
                LISTEN_SESSION_STATS_REQUIRED_FIELDS,
                listen_session_stats_value("r", 5, "t", &sample_stats(), false),
            ),
            (
                "listen.controller",
                LISTEN_CONTROLLER_REQUIRED_FIELDS,
                listen_controller_value(
                    "r",
                    6,
                    "t",
                    &crate::listen::AdaptiveControllerEntry {
                        controller: "step_ms",
                        from: 300,
                        to: 350,
                        reason: "overrun_pressure".to_owned(),
                        brier: 0.12,
                        observations: 12,
                        fallback_active: false,
                    },
                ),
            ),
        ];
        for (event_name, required, value) in &cases {
            assert_eq!(value["event"], *event_name);
            assert_eq!(value["schema_version"], ROBOT_SCHEMA_VERSION);
            for field in *required {
                assert!(
                    value.get(*field).is_some(),
                    "`{event_name}` missing required field `{field}`: {value}"
                );
            }
        }
    }

    #[test]
    fn utterance_end_reason_strings_cover_all_variants() {
        assert_eq!(UtteranceEndReason::Endpoint.as_str(), "endpoint");
        assert_eq!(UtteranceEndReason::Timeout.as_str(), "timeout");
        assert_eq!(UtteranceEndReason::MaxLen.as_str(), "max_len");
        assert_eq!(UtteranceEndReason::SessionEnd.as_str(), "session_end");
        assert_eq!(UtteranceEndReason::CaptureGap.as_str(), "capture_gap");
    }

    #[test]
    fn utterance_end_text_truncates_at_cap_on_char_boundary() {
        // Multibyte char straddling the cap must not split.
        let unit = "é"; // 2 bytes
        let text = unit.repeat(UTTERANCE_END_TEXT_CAP_BYTES); // 2x the cap in bytes
        let value = utterance_end_value(
            "r",
            1,
            "t",
            1,
            UtteranceEndReason::Timeout,
            0.0,
            1.0,
            &text,
            1,
        );
        assert_eq!(value["text_truncated"], true);
        let emitted = value["text"].as_str().unwrap();
        assert!(emitted.len() <= UTTERANCE_END_TEXT_CAP_BYTES);
        assert!(emitted.len() >= UTTERANCE_END_TEXT_CAP_BYTES - 4);
        assert!(text.starts_with(emitted));

        // Under the cap: untouched, flag false.
        let short = utterance_end_value(
            "r",
            2,
            "t",
            1,
            UtteranceEndReason::Endpoint,
            0.0,
            1.0,
            "short",
            1,
        );
        assert_eq!(short["text_truncated"], false);
        assert_eq!(short["text"], "short");
    }

    #[test]
    fn validator_accepts_well_formed_success_stream() {
        let events = sample_success_stream();
        NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .expect("well-formed stream must validate");
    }

    fn sample_diarization_stream() -> Vec<serde_json::Value> {
        use crate::listen_diarization::{
            ListenDiarizationCoverage, ListenDiarizationInfo, ListenDiarizationTurn,
        };
        let mut events = sample_success_stream();
        events[0]["diarization"] =
            serde_json::to_value(ListenDiarizationInfo::default()).expect("speaker info");
        let mut final_stats = events.pop().expect("final stats");
        events.push(super::listen_diarization_update_value(
            "run-l",
            6,
            "t6",
            &ListenDiarizationCoverage {
                revision: 1,
                start_sample: 0,
                end_sample: 16_000,
                turns: vec![
                    ListenDiarizationTurn {
                        start_sample: 6_400,
                        end_sample: 14_500,
                        speaker: 0,
                    },
                    ListenDiarizationTurn {
                        start_sample: 12_800,
                        end_sample: 16_000,
                        speaker: 1,
                    },
                ],
            },
        ));
        events.push(super::listen_diarization_update_value(
            "run-l",
            7,
            "t7",
            &ListenDiarizationCoverage {
                revision: 2,
                start_sample: 16_000,
                end_sample: 40_000,
                turns: Vec::new(),
            },
        ));
        final_stats["seq"] = json!(8);
        events.push(final_stats);
        events
    }

    #[test]
    fn listen_diarization_events_preserve_overlap_after_text_closes() {
        let events = sample_diarization_stream();
        NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .expect("independent session coverage");
        for field in super::LISTEN_DIARIZATION_UPDATE_REQUIRED_FIELDS {
            assert!(events[6].get(*field).is_some(), "missing {field}");
        }
        assert_eq!(events[6]["turns"][0]["speaker"], "SPEAKER_00");
        assert_eq!(events[6]["turns"][1]["speaker"], "SPEAKER_01");
        assert_eq!(events[6]["turns"][0]["t1_sec"], 14_500.0 / 16_000.0);
        assert_eq!(events[7]["turns"], json!([]));
        assert_eq!(events[5]["text"], "hello world");
        assert!(events[6].get("text").is_none());
        assert!(events[6].get("utterance_id").is_none());
        let schema = super::robot_event_json_schema();
        assert_eq!(
            schema["$defs"]["diarization.update"]["additionalProperties"],
            false
        );
        assert_eq!(
            schema["$defs"]["diarization_turn"]["additionalProperties"],
            false
        );
    }

    #[test]
    fn listen_diarization_validator_rejects_revisions_gaps_and_ambiguous_clocks() {
        let baseline = sample_diarization_stream();
        let validator = NdjsonStreamValidator::new(StreamOutcome::Success);
        let mut cases = Vec::new();

        let mut disabled = baseline.clone();
        disabled[0]["diarization"] = serde_json::Value::Null;
        cases.push(("disabled lane", disabled));
        let mut revision = baseline.clone();
        revision[7]["revision"] = json!(1);
        cases.push(("revision regression", revision));
        let mut gap = baseline.clone();
        gap[7]["start_sample"] = json!(16_160);
        gap[7]["t0_sec"] = json!(1.01);
        cases.push(("hidden coverage gap", gap));
        let mut clock = baseline.clone();
        clock[6]["t1_sec"] = json!(1.1);
        cases.push(("inconsistent sample clock", clock));
        let mut lane = baseline.clone();
        lane[6]["turns"][0]["speaker"] = json!("SPEAKER_04");
        cases.push(("fifth lane", lane));
        let mut overlap = baseline.clone();
        overlap[6]["turns"][1]["speaker"] = json!("SPEAKER_00");
        cases.push(("same-lane overlap", overlap));
        let mut outside = baseline.clone();
        outside[6]["turns"][1]["end_sample"] = json!(17_600);
        outside[6]["turns"][1]["t1_sec"] = json!(1.1);
        cases.push(("turn outside coverage", outside));
        let mut session = baseline.clone();
        session[6]["run_id"] = json!("another-session");
        cases.push(("cross-session identity", session));
        let mut sequence = baseline.clone();
        sequence[6]["seq"] = json!("6");
        cases.push(("untyped sequence", sequence));
        let mut required = baseline;
        required[6]
            .as_object_mut()
            .expect("coverage object")
            .remove("turns");
        cases.push(("missing turn list", required));

        for (name, events) in cases {
            assert!(validator.validate(&events).is_err(), "accepted {name}");
        }
    }

    #[test]
    fn validator_accepts_controller_and_rejects_missing_controller_evidence() {
        let mut events = sample_success_stream();
        let mut final_stats = events.pop().expect("final stats");
        let controller = listen_controller_value(
            "run-l",
            6,
            "t6",
            &crate::listen::AdaptiveControllerEntry {
                controller: "step_ms",
                from: 300,
                to: 350,
                reason: "overrun_pressure".to_owned(),
                brier: 0.12,
                observations: 12,
                fallback_active: false,
            },
        );
        final_stats["seq"] = json!(7);
        events.push(controller.clone());
        events.push(final_stats.clone());
        NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .expect("controller evidence must be accepted in a listen stream");

        let mut missing_brier = controller;
        missing_brier
            .as_object_mut()
            .expect("controller object")
            .remove("brier");
        events[6] = missing_brier;
        let err = NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .unwrap_err();
        assert!(err.contains("missing required field `brier`"), "{err}");
    }

    #[test]
    fn validator_accepts_fatal_stream_ending_in_run_error() {
        let mut events = sample_success_stream();
        events.pop(); // drop final stats
        events.push(run_error_value("device unplugged", "FW-IO"));
        NdjsonStreamValidator::new(StreamOutcome::Fatal)
            .validate(&events)
            .expect("fatal stream ending in run_error must validate");
    }

    #[test]
    fn validator_rejects_seq_regression() {
        let mut events = sample_success_stream();
        events[4]["seq"] = json!(2); // duplicate of an earlier seq
        let err = NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .unwrap_err();
        assert!(
            err.contains("strictly increasing"),
            "wrong invariant: {err}"
        );
        assert!(err.contains(">>>"), "violation context missing: {err}");
    }

    #[test]
    fn validator_rejects_rewritten_committed_text() {
        let mut events = sample_success_stream();
        // utterance_end.text disagrees with concatenated deltas.
        events[5]["text"] = json!("hello there");
        let err = NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .unwrap_err();
        assert!(err.contains("append-only"), "wrong invariant: {err}");
    }

    #[test]
    fn validator_rejects_unpaired_speech_started() {
        let mut events = sample_success_stream();
        events.remove(5); // drop utterance_end
        let err = NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .unwrap_err();
        assert!(err.contains("never closed"), "wrong invariant: {err}");
    }

    #[test]
    fn validator_rejects_run_complete_in_listen_stream() {
        let mut events = sample_success_stream();
        events.insert(
            6,
            json!({"event": "run_complete", "schema_version": ROBOT_SCHEMA_VERSION}),
        );
        let err = NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .unwrap_err();
        assert!(
            err.contains("never emit run_start/run_complete"),
            "wrong invariant: {err}"
        );
    }

    #[test]
    fn validator_rejects_confirm_for_open_or_unknown_utterance() {
        let mut events = sample_success_stream();
        // A confirm referencing utterance 9 (never existed).
        events.insert(
            6,
            json!({
                "event": "transcript.confirm",
                "schema_version": ROBOT_SCHEMA_VERSION,
                "run_id": "run-l",
                "seq": 6,
                "window_id": 0,
                "quality_model_id": "turbo",
                "drift": {},
                "latency_ms": 100,
                "ts": "t",
                "utterance_id": 9,
            }),
        );
        events[7]["seq"] = json!(7); // keep seq strictly increasing past the insert
        let err = NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .unwrap_err();
        assert!(err.contains("already-closed"), "wrong invariant: {err}");
    }

    #[test]
    fn validator_rejects_missing_success_terminal() {
        let mut events = sample_success_stream();
        events.pop(); // no final stats
        let err = NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .unwrap_err();
        assert!(err.contains("final: true"), "wrong invariant: {err}");
    }

    #[test]
    fn validator_rejects_delta_outside_open_utterance() {
        let mut events = sample_success_stream();
        events.insert(
            6,
            transcript_delta_value("run-l", 6, "t", 1, "late", 2.0, 2.5, 1, None),
        );
        events[7]["seq"] = json!(7); // keep seq strictly increasing past the insert
        let err = NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .unwrap_err();
        assert!(
            err.contains("outside an open utterance"),
            "wrong invariant: {err}"
        );
    }

    #[test]
    fn listen_golden_synthetic_session_is_byte_stable() {
        // Two independent constructions serialize byte-identically, and the
        // committed-delta shape matches the frozen literal (insertion-order
        // serialization is part of the contract surface).
        let a: Vec<String> = sample_success_stream()
            .iter()
            .map(|e| serde_json::to_string(e).unwrap())
            .collect();
        let b: Vec<String> = sample_success_stream()
            .iter()
            .map(|e| serde_json::to_string(e).unwrap())
            .collect();
        assert_eq!(
            a, b,
            "synthetic session serialization must be deterministic"
        );
        assert_eq!(
            a[2],
            r#"{"event":"transcript.delta","schema_version":"1.1.0","run_id":"run-l","seq":2,"ts":"t2","utterance_id":1,"text":"hello ","t0_sec":0.42,"t1_sec":0.9,"tokens":2,"confidence":0.9,"stability":"committed"}"#,
        );
        assert_eq!(
            a[5],
            r#"{"event":"utterance_end","schema_version":"1.1.0","run_id":"run-l","seq":5,"ts":"t5","utterance_id":1,"reason":"endpoint","t0_sec":0.42,"t1_sec":1.4,"text":"hello world","text_truncated":false,"delta_count":2}"#,
        );
    }

    #[test]
    fn listen_events_registered_in_robot_schema() {
        let schema = robot_schema_value();
        let events = schema["events"].as_object().expect("events map");
        for name in [
            "listen.session_start",
            "speech_started",
            "transcript.delta",
            "utterance_end",
            "listen.warning",
            "listen.session_stats",
            "listen.controller",
            "diarization.update",
        ] {
            let entry = events
                .get(name)
                .unwrap_or_else(|| panic!("`{name}` not registered"));
            assert!(
                entry.get("required").is_some(),
                "`{name}` lacks required list"
            );
            assert_eq!(
                entry["example"]["schema_version"], ROBOT_SCHEMA_VERSION,
                "`{name}` example version mismatch"
            );
        }
    }

    #[test]
    fn youtube_events_registered_in_robot_schema_with_complete_examples() {
        let schema = robot_schema_value();
        let events = schema["events"].as_object().expect("events map");
        for name in [
            "youtube.run_start",
            "youtube.discovered",
            "youtube.downloading",
            "youtube.downloaded",
            "youtube.transcribing",
            "youtube.done",
            "youtube.skipped",
            "youtube.failed",
            "youtube.source_failed",
            "youtube.run_complete",
        ] {
            let entry = events
                .get(name)
                .unwrap_or_else(|| panic!("`{name}` not registered"));
            let required = entry["required"]
                .as_array()
                .unwrap_or_else(|| panic!("`{name}` lacks required list"));
            let example = entry["example"]
                .as_object()
                .unwrap_or_else(|| panic!("`{name}` lacks example object"));
            for field in required {
                let field = field.as_str().expect("required field name");
                assert!(
                    example.contains_key(field),
                    "`{name}` example lacks required field `{field}`"
                );
            }
            assert_eq!(
                entry["example"]["schema_version"], ROBOT_SCHEMA_VERSION,
                "`{name}` example version mismatch"
            );
        }
    }
}
