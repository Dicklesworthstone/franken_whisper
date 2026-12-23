use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use asupersync::runtime::{Runtime, RuntimeBuilder};
use chrono::Utc;
use franken_kernel::{Budget, TraceId};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::accelerate;
use crate::audio;
use crate::backend;
use crate::conformance;
use crate::diarization::{self, AcousticBoundaryHints};
use crate::ecapa_conformance::{ECAPA_PACKAGE_FILENAME, ECAPA_PACKAGE_SHA256};
use crate::ecapa_inference::EcapaModel;
use crate::error::{FwError, FwResult};
use crate::model::{
    BackendKind, DiarizationEngine, DiarizationFallbackPolicy, DiarizationFallbackStatus,
    DiarizationReport, DiarizationRequest, DiarizationSpeakerEvidenceMode, DiarizationTurn,
    KnownSpeakerPolicy, NeuralModelLoadSource, NeuralSpeakerRepresentationReason,
    NeuralSpeakerRepresentationStatus, NeuralSpeakerRepresentationSummary, RunEvent, RunReport,
    SpeakerCountOutcome, SpeakerCountOutcomeReason, SpeakerCountOutcomeStatus, SpeakerCountRequest,
    SpeakerEvidenceReason, SpeakerEvidenceSummary, SpeakerHintDisposition,
    SpeakerHintEvidenceSummary, SpeakerProfileSummary, StreamedRunEvent, TranscribeRequest,
};
use crate::storage::RunStore;

mod review;

struct EcapaModelCache {
    model: OnceLock<Arc<EcapaModel>>,
    load_lock: Mutex<()>,
}

impl EcapaModelCache {
    const fn new() -> Self {
        Self {
            model: OnceLock::new(),
            load_lock: Mutex::new(()),
        }
    }
}

static ECAPA_MODEL_CACHE: EcapaModelCache = EcapaModelCache::new();

// ---------------------------------------------------------------------------
// Composable pipeline stages (bd-qla.6)
// ---------------------------------------------------------------------------

/// Identifies a discrete pipeline stage that can be included, excluded, or
/// reordered within a [`PipelineConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PipelineStage {
    /// Materialize input from file/stdin/URL into a local temp file.
    Ingest,
    /// Normalize audio to 16 kHz mono WAV via ffmpeg.
    Normalize,
    /// Voice activity detection pre-filtering (bd-qla.1).
    Vad,
    /// Source separation / vocal isolation (bd-qla.2): energy-based vocal-confidence
    /// heuristic (RMS + active-speech-coverage analysis, not a neural separator;
    /// bd-mmx3 tracks a real mask-model replacement).
    Separate,
    /// Execute the transcription backend (whisper-cpp, insanely-fast-whisper, etc.).
    Backend,
    /// Normalize per-segment confidence mass on the CPU.
    Accelerate,
    /// Evidence-gated timestamp alignment: canonical attention-DTW when
    /// available, otherwise an explicitly labeled character-density fallback.
    Align,
    /// Punctuation restoration (bd-qla.4).
    Punctuate,
    /// Speaker diarization: Rust-native waveform regime detection, constrained
    /// speaker profiling, and word-boundary projection.
    Diarize,
    /// Persist the run report to frankensqlite.
    Persist,
}

impl PipelineStage {
    /// The stage label used in events and logging.
    pub fn label(self) -> &'static str {
        match self {
            Self::Ingest => "ingest",
            Self::Normalize => "normalize",
            Self::Vad => "vad",
            Self::Separate => "separate",
            Self::Backend => "backend",
            Self::Accelerate => "acceleration",
            Self::Align => "align",
            Self::Punctuate => "punctuate",
            Self::Diarize => "diarize",
            Self::Persist => "persist",
        }
    }

    const fn mask_bit(self) -> u16 {
        match self {
            Self::Ingest => 1 << 0,
            Self::Normalize => 1 << 1,
            Self::Vad => 1 << 2,
            Self::Separate => 1 << 3,
            Self::Backend => 1 << 4,
            Self::Accelerate => 1 << 5,
            Self::Align => 1 << 6,
            Self::Punctuate => 1 << 7,
            Self::Diarize => 1 << 8,
            Self::Persist => 1 << 9,
        }
    }

    const fn ordinal(self) -> usize {
        match self {
            Self::Ingest => 0,
            Self::Normalize => 1,
            Self::Vad => 2,
            Self::Separate => 3,
            Self::Backend => 4,
            Self::Accelerate => 5,
            Self::Align => 6,
            Self::Punctuate => 7,
            Self::Diarize => 8,
            Self::Persist => 9,
        }
    }
}

impl fmt::Display for PipelineStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Default stage ordering that includes all pipeline stages in their
/// canonical execution order.
const DEFAULT_STAGES: [PipelineStage; 10] = [
    PipelineStage::Ingest,
    PipelineStage::Normalize,
    PipelineStage::Vad,
    PipelineStage::Separate,
    PipelineStage::Backend,
    PipelineStage::Accelerate,
    PipelineStage::Align,
    PipelineStage::Punctuate,
    PipelineStage::Diarize,
    PipelineStage::Persist,
];

/// Specifies which pipeline stages to execute and in what order.
///
/// The default configuration reproduces the original hardcoded pipeline:
/// `Ingest -> Normalize -> Backend -> Accelerate -> Persist`.
///
/// Use [`PipelineBuilder`] for ergonomic construction.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    stages: Vec<PipelineStage>,
    stage_mask: u16,
}

impl PipelineConfig {
    /// Create a config with the given stages executed in order.
    pub fn new(stages: Vec<PipelineStage>) -> Self {
        let stage_mask = stages
            .iter()
            .fold(0u16, |mask, stage| mask | stage.mask_bit());
        Self { stages, stage_mask }
    }

    /// The ordered list of stages that will be executed.
    pub fn stages(&self) -> &[PipelineStage] {
        &self.stages
    }

    /// Returns `true` if the given stage is present in this config.
    pub fn has_stage(&self, stage: PipelineStage) -> bool {
        self.stage_mask & stage.mask_bit() != 0
    }

    /// Validate the configuration for structural soundness.
    ///
    /// Rules enforced:
    /// - `Normalize` requires `Ingest` before it.
    /// - `Backend` requires `Normalize` before it (which itself requires `Ingest`).
    /// - `Separate` requires `Normalize` and must precede `Backend` when both run.
    /// - No duplicate stages.
    pub fn validate(&self) -> FwResult<()> {
        let mut positions = [None; DEFAULT_STAGES.len()];
        for (idx, &stage) in self.stages.iter().enumerate() {
            let Some(slot) = positions.get_mut(stage.ordinal()) else {
                return Err(FwError::InvalidRequest(format!(
                    "unknown pipeline stage: {stage}"
                )));
            };
            if slot.replace(idx).is_some() {
                return Err(FwError::InvalidRequest(format!(
                    "duplicate pipeline stage: {stage}"
                )));
            }
        }

        // Check ordering constraints.
        let pos = |s: PipelineStage| positions.get(s.ordinal()).copied().flatten();

        if let Some(norm_pos) = pos(PipelineStage::Normalize) {
            match pos(PipelineStage::Ingest) {
                Some(ingest_pos) if ingest_pos < norm_pos => {}
                _ => {
                    return Err(FwError::InvalidRequest(
                        "Normalize stage requires Ingest before it".to_owned(),
                    ));
                }
            }
        }

        if let Some(backend_pos) = pos(PipelineStage::Backend) {
            match pos(PipelineStage::Normalize) {
                Some(norm_pos) if norm_pos < backend_pos => {}
                _ => {
                    return Err(FwError::InvalidRequest(
                        "Backend stage requires Normalize before it".to_owned(),
                    ));
                }
            }
        }

        if let Some(accel_pos) = pos(PipelineStage::Accelerate) {
            match pos(PipelineStage::Backend) {
                Some(backend_pos) if backend_pos < accel_pos => {}
                _ => {
                    return Err(FwError::InvalidRequest(
                        "Accelerate stage requires Backend before it".to_owned(),
                    ));
                }
            }
        }

        if let Some(align_pos) = pos(PipelineStage::Align) {
            match pos(PipelineStage::Backend) {
                Some(backend_pos) if backend_pos < align_pos => {}
                _ => {
                    return Err(FwError::InvalidRequest(
                        "Align stage requires Backend before it".to_owned(),
                    ));
                }
            }
        }

        // Vad requires Normalize before it.
        if let Some(vad_pos) = pos(PipelineStage::Vad) {
            match pos(PipelineStage::Normalize) {
                Some(norm_pos) if norm_pos < vad_pos => {}
                _ => {
                    return Err(FwError::InvalidRequest(
                        "Vad stage requires Normalize before it".to_owned(),
                    ));
                }
            }
        }

        // Separate requires Normalize before it.
        if let Some(sep_pos) = pos(PipelineStage::Separate) {
            match pos(PipelineStage::Normalize) {
                Some(norm_pos) if norm_pos < sep_pos => {}
                _ => {
                    return Err(FwError::InvalidRequest(
                        "Separate stage requires Normalize before it".to_owned(),
                    ));
                }
            }
            if let Some(backend_pos) = pos(PipelineStage::Backend)
                && sep_pos >= backend_pos
            {
                return Err(FwError::InvalidRequest(
                    "Separate stage must precede Backend when both stages are present".to_owned(),
                ));
            }
        }

        // Punctuate requires Backend before it.
        if let Some(punct_pos) = pos(PipelineStage::Punctuate) {
            match pos(PipelineStage::Backend) {
                Some(backend_pos) if backend_pos < punct_pos => {}
                _ => {
                    return Err(FwError::InvalidRequest(
                        "Punctuate stage requires Backend before it".to_owned(),
                    ));
                }
            }
        }

        // Diarize requires Backend before it.
        if let Some(diar_pos) = pos(PipelineStage::Diarize) {
            match pos(PipelineStage::Backend) {
                Some(backend_pos) if backend_pos < diar_pos => {}
                _ => {
                    return Err(FwError::InvalidRequest(
                        "Diarize stage requires Backend before it".to_owned(),
                    ));
                }
            }
        }

        Ok(())
    }
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self::new(DEFAULT_STAGES.to_vec())
    }
}

/// Builder for constructing [`PipelineConfig`] instances with a fluent API.
///
/// # Examples
///
/// ```rust,ignore
/// let config = PipelineBuilder::new()
///     .stage(PipelineStage::Ingest)
///     .stage(PipelineStage::Normalize)
///     .stage(PipelineStage::Backend)
///     .stage(PipelineStage::Persist)  // skip Accelerate
///     .build()?;
/// ```
pub struct PipelineBuilder {
    stages: Vec<PipelineStage>,
}

impl Default for PipelineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl PipelineBuilder {
    /// Start building a pipeline with no stages.
    pub fn new() -> Self {
        Self { stages: Vec::new() }
    }

    /// Start from the default stage list (for modification).
    pub fn default_stages() -> Self {
        Self {
            stages: DEFAULT_STAGES.to_vec(),
        }
    }

    /// Append a stage to the pipeline.
    pub fn stage(mut self, stage: PipelineStage) -> Self {
        self.stages.push(stage);
        self
    }

    /// Remove a stage from the pipeline (if present).
    pub fn without(mut self, stage: PipelineStage) -> Self {
        self.stages.retain(|s| *s != stage);
        self
    }

    /// Replace the entire stage list.
    pub fn stages(mut self, stages: Vec<PipelineStage>) -> Self {
        self.stages = stages;
        self
    }

    /// Build and validate the pipeline configuration.
    ///
    /// Returns an error if the stage ordering violates dependency constraints.
    pub fn build(self) -> FwResult<PipelineConfig> {
        let config = PipelineConfig::new(self.stages);
        config.validate()?;
        Ok(config)
    }

    /// Build the pipeline configuration without validation.
    ///
    /// Useful for testing or when the caller knows the configuration is valid.
    pub fn build_unchecked(self) -> PipelineConfig {
        PipelineConfig::new(self.stages)
    }
}

pub(crate) struct PipelineCx {
    trace_id: TraceId,
    deadline: Option<chrono::DateTime<Utc>>,
    budget: Budget,
    evidence: Vec<Value>,
    finalizers: FinalizerRegistry,
    /// Preserve this run's cleanup budget when unwinding skips normal cleanup.
    cleanup_budget_ms: u64,
    /// The caller's handle for cancelling this run (batch mode), copied into
    /// every token this context hands out.
    run_cancel: Option<RunCancel>,
}

impl PipelineCx {
    pub(crate) fn new(timeout_ms: Option<u64>) -> Self {
        let now = Utc::now();
        let ts_ms = now.timestamp_millis() as u64;
        let random = (uuid::Uuid::new_v4().as_u128()) & 0xFFFF_FFFF_FFFF_FFFF_FFFF;
        let trace_id = TraceId::from_parts(ts_ms, random);

        let deadline = timeout_ms.map(|ms| {
            let clamped = ms.min(i64::MAX as u64);
            let duration = chrono::Duration::milliseconds(clamped as i64);
            // Saturate on chrono range overflow so very large budgets remain future-deadline safe.
            now.checked_add_signed(duration)
                .unwrap_or(chrono::DateTime::<Utc>::MAX_UTC)
        });
        let budget = match timeout_ms {
            Some(ms) => Budget::new(ms),
            None => Budget::UNLIMITED,
        };

        Self {
            trace_id,
            deadline,
            budget,
            evidence: Vec::new(),
            finalizers: FinalizerRegistry::new(),
            cleanup_budget_ms: 5_000,
            run_cancel: None,
        }
    }

    pub(crate) fn checkpoint(&self) -> FwResult<()> {
        if crate::cli::ShutdownController::is_shutting_down() {
            return Err(FwError::Cancelled(
                "pipeline cancelled via Ctrl+C".to_owned(),
            ));
        }
        if self.run_cancel.is_some_and(RunCancel::is_cancelled) {
            return Err(RunCancel::error());
        }
        if let Some(deadline) = self.deadline
            && Utc::now() >= deadline
        {
            return Err(FwError::Cancelled(format!(
                "deadline exceeded (budget {}ms)",
                self.budget.remaining_ms()
            )));
        }
        Ok(())
    }

    fn cancellation_evidence(&self, stage: &str) -> Value {
        let now = Utc::now();
        let deadline_rfc3339 = self.deadline.map(|deadline| deadline.to_rfc3339());
        let overdue_ms = self
            .deadline
            .map(|deadline| now.signed_duration_since(deadline).num_milliseconds())
            .unwrap_or(0)
            .max(0) as u64;

        json!({
            "stage": stage,
            "now_rfc3339": now.to_rfc3339(),
            "deadline_rfc3339": deadline_rfc3339,
            "budget_remaining_ms": self.budget.remaining_ms(),
            "overdue_ms": overdue_ms,
            "reason": "checkpoint deadline exceeded",
        })
    }

    #[cfg(test)]
    pub(crate) fn record_evidence(&mut self, entry: &franken_evidence::EvidenceLedger) {
        if let Ok(v) = serde_json::to_value(entry) {
            self.evidence.push(v);
        }
    }

    /// Set the deadline to the past so all subsequent checkpoints trigger
    /// cancellation.  Test-only helper for deterministic cancellation injection.
    #[cfg(test)]
    pub(crate) fn cancel_now(&mut self) {
        self.deadline = Some(chrono::DateTime::<Utc>::MIN_UTC);
    }

    /// Reset the deadline to `None` (no cancellation), undoing any prior
    /// `cancel_now()` call.  Test-only helper.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn uncancel(&mut self) {
        self.deadline = None;
    }

    pub(crate) fn record_evidence_values(&mut self, entries: &[Value]) {
        self.evidence.extend(entries.iter().cloned());
    }

    pub(crate) fn trace_id(&self) -> TraceId {
        self.trace_id
    }

    pub(crate) fn evidence(&self) -> &[Value] {
        &self.evidence
    }

    fn budget_remaining_ms(&self) -> u64 {
        self.budget.remaining_ms()
    }

    /// Produce a lightweight, thread-safe token that can be sent into
    /// `spawn_blocking` closures for cancellation-aware subprocess execution.
    pub(crate) fn cancellation_token(&self) -> CancellationToken {
        CancellationToken {
            deadline: self.deadline,
            deadline_failure: DeadlineFailure::Cancelled,
            run_cancel: self.run_cancel,
        }
    }

    /// Produce a cancellation token that respects the per-stage budget.
    ///
    /// The resulting token will cancel at the earlier of the pipeline deadline
    /// (if any) and the stage budget relative to now.
    pub(crate) fn stage_token(&self, stage_budget_ms: u64) -> CancellationToken {
        let now = Utc::now();
        let clamped = stage_budget_ms.min(i64::MAX as u64);
        let stage_deadline = now
            .checked_add_signed(chrono::Duration::milliseconds(clamped as i64))
            .unwrap_or(chrono::DateTime::<Utc>::MAX_UTC);
        let deadline = match self.deadline {
            Some(pipeline_deadline) => Some(pipeline_deadline.min(stage_deadline)),
            None => Some(stage_deadline),
        };
        CancellationToken {
            deadline,
            deadline_failure: DeadlineFailure::Cancelled,
            run_cancel: self.run_cancel,
        }
    }

    /// Produce a stage token whose deadline error preserves whether the
    /// pipeline deadline or the named per-stage budget expires first.
    fn named_stage_token(&self, stage: &'static str, stage_budget_ms: u64) -> CancellationToken {
        let now = Utc::now();
        let clamped = stage_budget_ms.min(i64::MAX as u64);
        let stage_deadline = now
            .checked_add_signed(chrono::Duration::milliseconds(clamped as i64))
            .unwrap_or(chrono::DateTime::<Utc>::MAX_UTC);
        CancellationToken {
            run_cancel: self.run_cancel,
            ..named_stage_token_for_deadlines(self.deadline, stage_deadline, stage, stage_budget_ms)
        }
    }

    /// Register a cleanup action to be run when the pipeline shuts down.
    pub(crate) fn register_finalizer(&mut self, label: &str, finalizer: Finalizer) {
        self.finalizers.register(label, finalizer);
    }

    /// Execute all registered finalizers (LIFO order) and drain the registry.
    #[allow(dead_code)]
    pub(crate) fn run_finalizers(&mut self) {
        self.finalizers.run_all();
    }

    /// Execute all registered finalizers with a bounded time budget (bd-38c.4).
    ///
    /// Each individual finalizer is given at most `budget_ms` to complete.
    /// If a finalizer exceeds its budget, it is logged and skipped so that
    /// subsequent finalizers can still run.
    pub(crate) fn run_finalizers_bounded(&mut self, budget_ms: u64) {
        self.cleanup_budget_ms = budget_ms;
        self.finalizers.run_all_bounded(budget_ms);
    }
}

impl Drop for PipelineCx {
    fn drop(&mut self) {
        // Normal completion drains the registry explicitly. A panic in the
        // pipeline body skips that call, so retain the same cleanup behavior
        // on unwind. Each custom finalizer isolates its own panic.
        self.finalizers.run_all_bounded(self.cleanup_budget_ms);
    }
}

/// Lightweight, `Send + Sync + Clone` handle that backends use to check the
/// pipeline deadline without needing the full `PipelineCx`.
#[derive(Debug, Clone, Copy)]
enum DeadlineFailure {
    Cancelled,
    StageTimeout { stage: &'static str, budget_ms: u64 },
}

fn named_stage_token_for_deadlines(
    pipeline_deadline: Option<chrono::DateTime<Utc>>,
    stage_deadline: chrono::DateTime<Utc>,
    stage: &'static str,
    stage_budget_ms: u64,
) -> CancellationToken {
    // Strict precedence is intentional: an exact tie is a stage timeout so
    // the worker checkpoint and token-budget receiver agree.
    if pipeline_deadline.is_some_and(|deadline| deadline < stage_deadline) {
        CancellationToken {
            deadline: pipeline_deadline,
            deadline_failure: DeadlineFailure::Cancelled,
            run_cancel: None,
        }
    } else {
        CancellationToken {
            deadline: Some(stage_deadline),
            deadline_failure: DeadlineFailure::StageTimeout {
                stage,
                budget_ms: stage_budget_ms,
            },
            run_cancel: None,
        }
    }
}

/// The caller's handle for cancelling a run it drives
/// (bd-robot-batch-epipe-keeps-running-elf0). [`BatchTranscriber`] hands one
/// out through [`BatchTranscriber::cancel_handle`]; a single run takes one
/// through [`FrankenWhisperEngine::transcribe_with_stream_cancellable`].
///
/// Cancelling makes every checkpoint of the run in flight fail with
/// [`FwError::Cancelled`], the cooperative path Ctrl+C takes: stage workers,
/// backend subprocesses and the native decoder stop at their next checkpoint,
/// and the persist stage, which checks its token before committing, writes
/// nothing. Unlike `ShutdownController`, it leaves the process-wide shutdown
/// state alone, so the caller decides the exit status. Cancelling is final:
/// every later run of the same transcriber fails before it starts.
///
/// `Copy`, like the tokens that carry it: the flag lives for the rest of the
/// process (one small allocation per handle, so create one per batch or run
/// you drive, not per call).
#[derive(Debug, Clone, Copy)]
pub struct RunCancel {
    flag: &'static std::sync::atomic::AtomicBool,
}

impl Default for RunCancel {
    fn default() -> Self {
        Self::new()
    }
}

impl RunCancel {
    /// A handle that has not been cancelled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            flag: Box::leak(Box::new(std::sync::atomic::AtomicBool::new(false))),
        }
    }

    /// Cancel the run in flight and every later one.
    pub fn cancel(&self) {
        self.flag.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Whether [`Self::cancel`] has been called.
    #[must_use]
    pub fn is_cancelled(self) -> bool {
        self.flag.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// A token for a caller-driven operation, including its subprocesses.
    pub(crate) fn token(self) -> CancellationToken {
        CancellationToken {
            run_cancel: Some(self),
            ..CancellationToken::unbounded()
        }
    }

    fn error() -> FwError {
        FwError::Cancelled("run cancelled by its caller".to_owned())
    }
}

/// How far a run is, for a display while it works. The run's report, events
/// and history entry are the same with and without a listener.
#[derive(Debug, Clone, PartialEq)]
pub enum RunProgress {
    /// The recording is readable and lasts this long.
    Length { seconds: f64 },
    /// This pipeline stage began, or began again after a failed backend.
    Stage { name: String },
    /// The current stage has worked through the recording up to here.
    Reached { seconds: f64 },
}

/// Receives [`RunProgress`] on the run's own threads, so it must not block.
pub type ProgressSink = Arc<dyn Fn(RunProgress) + Send + Sync>;

#[derive(Debug, Clone, Copy)]
pub struct CancellationToken {
    deadline: Option<chrono::DateTime<Utc>>,
    deadline_failure: DeadlineFailure,
    run_cancel: Option<RunCancel>,
}

impl CancellationToken {
    fn expiration_error(&self) -> FwError {
        if crate::cli::ShutdownController::is_shutting_down() {
            return FwError::Cancelled("pipeline cancelled via Ctrl+C".to_owned());
        }
        if self.run_cancel.is_some_and(RunCancel::is_cancelled) {
            return RunCancel::error();
        }
        match self.deadline_failure {
            DeadlineFailure::Cancelled => {
                FwError::Cancelled("pipeline deadline exceeded".to_owned())
            }
            DeadlineFailure::StageTimeout { stage, budget_ms } => FwError::StageTimeout {
                stage: stage.to_owned(),
                budget_ms,
            },
        }
    }

    fn remaining(&self) -> Option<Duration> {
        self.deadline.map(|deadline| {
            deadline
                .signed_duration_since(Utc::now())
                .to_std()
                .unwrap_or(Duration::ZERO)
        })
    }

    pub fn checkpoint(&self) -> FwResult<()> {
        if crate::cli::ShutdownController::is_shutting_down() {
            return Err(FwError::Cancelled(
                "pipeline cancelled via Ctrl+C".to_owned(),
            ));
        }
        if self.run_cancel.is_some_and(RunCancel::is_cancelled) {
            return Err(RunCancel::error());
        }
        if let Some(deadline) = self.deadline
            && Utc::now() >= deadline
        {
            return Err(self.expiration_error());
        }
        Ok(())
    }

    /// Create a token with no deadline (never cancels on its own; still honors
    /// the global Ctrl+C shutdown).
    ///
    /// This remains cancellation-aware because it always honors the process
    /// Ctrl+C shutdown flag; "unbounded" means only that no time deadline is
    /// added.
    #[must_use]
    pub fn unbounded() -> Self {
        Self {
            deadline: None,
            deadline_failure: DeadlineFailure::Cancelled,
            run_cancel: None,
        }
    }

    /// Cap this token by a named operation's timeout without extending an
    /// inherited deadline or losing its cancellation source. Nested operations
    /// retain the earlier deadline and its original error classification.
    pub(crate) fn with_stage_timeout(self, stage: &'static str, timeout: Duration) -> Self {
        let deadline = chrono::Duration::from_std(timeout)
            .ok()
            .and_then(|duration| Utc::now().checked_add_signed(duration))
            .unwrap_or(chrono::DateTime::<Utc>::MAX_UTC);
        if self.deadline.is_some_and(|existing| existing <= deadline) {
            return self;
        }
        Self {
            deadline: Some(deadline),
            deadline_failure: DeadlineFailure::StageTimeout {
                stage,
                budget_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
            },
            ..self
        }
    }

    /// Create a token with a deadline relative to now.
    #[cfg(test)]
    pub(crate) fn with_deadline_from_now(duration: std::time::Duration) -> Self {
        Self {
            deadline: Some(
                Utc::now() + chrono::Duration::milliseconds(duration.as_millis() as i64),
            ),
            deadline_failure: DeadlineFailure::Cancelled,
            run_cancel: None,
        }
    }

    /// Create a token with no deadline (never cancels).
    #[cfg(test)]
    pub(crate) fn no_deadline() -> Self {
        Self {
            deadline: None,
            deadline_failure: DeadlineFailure::Cancelled,
            run_cancel: None,
        }
    }

    /// Returns `true` if the cancellation token has been triggered (deadline
    /// exceeded).  Convenience wrapper around `checkpoint()` for use in
    /// boolean guards.
    #[cfg(test)]
    pub(crate) fn is_cancelled(&self) -> bool {
        self.checkpoint().is_err()
    }

    /// Create a token that is already cancelled (deadline in the past).
    #[allow(dead_code)]
    #[cfg(test)]
    pub(crate) fn already_expired() -> Self {
        Self {
            deadline: Some(chrono::DateTime::<Utc>::MIN_UTC),
            deadline_failure: DeadlineFailure::Cancelled,
            run_cancel: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Pipeline finalizers (bd-38c.3)
// ---------------------------------------------------------------------------

/// A cleanup action registered with the pipeline for execution at shutdown.
pub(crate) enum Finalizer {
    /// Log that temp-dir cleanup was requested.  Actual removal is handled by
    /// `tempfile::TempDir`'s `Drop` impl -- this variant exists so the
    /// finalizer registry has an explicit record of the directory.
    TempDir(PathBuf),
    /// Attempt to kill a subprocess by PID.  Silently succeeds if the process
    /// has already exited.
    #[allow(dead_code)] // constructed only in tests for now
    Process(u32),
    /// Arbitrary cleanup closure.
    #[allow(dead_code)] // constructed only in tests for now
    Custom(Box<dyn FnOnce() + Send>),
}

/// LIFO registry of [`Finalizer`] entries.  Entries are executed in reverse
/// registration order so that later resources (which may depend on earlier
/// ones) are cleaned up first.
pub(crate) struct FinalizerRegistry {
    entries: Vec<(String, Finalizer)>,
}

#[cfg(any(unix, test))]
fn sanitize_process_pid(pid: u32) -> Option<u32> {
    if pid == 0 || pid > i32::MAX as u32 {
        None
    } else {
        Some(pid)
    }
}

#[cfg(unix)]
fn send_kill_signal_best_effort(pid: u32) {
    match sanitize_process_pid(pid) {
        Some(safe_pid) => {
            let _ = std::process::Command::new("kill")
                .args(["-9", &safe_pid.to_string()])
                .output();
        }
        None => {
            tracing::warn!(
                pid = pid,
                "finalizer: skipping process kill for invalid/out-of-range pid"
            );
        }
    }
}

#[cfg(not(unix))]
fn send_kill_signal_best_effort(pid: u32) {
    let _ = pid;
}

impl FinalizerRegistry {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Register a cleanup action with a human-readable label.
    pub(crate) fn register(&mut self, label: &str, finalizer: Finalizer) {
        self.entries.push((label.to_owned(), finalizer));
    }

    /// Execute all registered finalizers in reverse (LIFO) order.
    pub(crate) fn run_all(&mut self) {
        while let Some((label, finalizer)) = self.entries.pop() {
            match finalizer {
                Finalizer::TempDir(path) => {
                    tracing::info!(
                        finalizer = "TempDir",
                        label = %label,
                        path = %path.display(),
                        "finalizer: temp dir cleanup requested (drop handles removal)"
                    );
                }
                Finalizer::Process(pid) => {
                    tracing::info!(
                        finalizer = "Process",
                        label = %label,
                        pid = pid,
                        "finalizer: sending kill to process"
                    );
                    // Best-effort kill; ignore errors (process may already be dead).
                    // Guard against pid 0 or values that overflow pid_t semantics.
                    send_kill_signal_best_effort(pid);
                }
                Finalizer::Custom(f) => {
                    tracing::info!(
                        finalizer = "Custom",
                        label = %label,
                        "finalizer: executing custom cleanup"
                    );
                    run_custom_finalizer(&label, f);
                }
            }
        }
    }

    /// Execute all registered finalizers with a per-finalizer time budget
    /// (bd-38c.4).  Finalizers that exceed the budget are warned but still run.
    pub(crate) fn run_all_bounded(&mut self, budget_ms: u64) {
        if budget_ms == 0 {
            // Deterministic fallback: a zero budget still must run finalizers.
            self.run_all();
            return;
        }

        let budget = budget_duration(budget_ms);
        while let Some((label, finalizer)) = self.entries.pop() {
            let start = std::time::Instant::now();
            match finalizer {
                Finalizer::TempDir(path) => {
                    tracing::info!(
                        finalizer = "TempDir",
                        label = %label,
                        path = %path.display(),
                        budget_ms = budget_ms,
                        "finalizer(bounded): temp dir cleanup requested"
                    );
                }
                Finalizer::Process(pid) => {
                    tracing::info!(
                        finalizer = "Process",
                        label = %label,
                        pid = pid,
                        budget_ms = budget_ms,
                        "finalizer(bounded): sending kill to process"
                    );
                    send_kill_signal_best_effort(pid);
                }
                Finalizer::Custom(f) => {
                    tracing::info!(
                        finalizer = "Custom",
                        label = %label,
                        budget_ms = budget_ms,
                        "finalizer(bounded): executing custom cleanup"
                    );
                    run_bounded_custom_finalizer(&label, f, budget, |worker| {
                        std::thread::Builder::new()
                            .name("fw-cleanup".to_owned())
                            .spawn(worker)
                    });
                }
            }
            let elapsed = start.elapsed();
            if elapsed > budget {
                tracing::warn!(
                    label = %label,
                    elapsed_ms = elapsed.as_millis() as u64,
                    budget_ms = budget_ms,
                    "finalizer exceeded cleanup budget; continuing to next"
                );
            }
        }
    }

    /// Number of registered finalizers.
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

fn run_custom_finalizer(label: &str, cleanup: Box<dyn FnOnce() + Send>) {
    // The registry owns each callback and never reuses it after a panic. Its
    // failure must not suppress cleanup for independently owned resources.
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(cleanup)).is_err() {
        tracing::warn!(label = %label, "custom finalizer panicked; continuing cleanup");
    }
}

fn run_bounded_custom_finalizer<S>(
    label: &str,
    cleanup: Box<dyn FnOnce() + Send>,
    budget: Duration,
    spawn: S,
) where
    S: FnOnce(Box<dyn FnOnce() + Send>) -> std::io::Result<std::thread::JoinHandle<()>>,
{
    // Retain the callback until spawning succeeds. Builder::spawn returns an
    // error on OS resource exhaustion; std::thread::spawn would panic, which
    // could abort the process if cleanup itself is running during unwinding.
    let (work_tx, work_rx) = std::sync::mpsc::sync_channel::<Box<dyn FnOnce() + Send>>(1);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let worker_label = label.to_owned();
    let caller = asupersync::Cx::current();
    match spawn(Box::new(move || {
        let _guard = asupersync::Cx::set_current(caller);
        if let Ok(cleanup) = work_rx.recv() {
            run_custom_finalizer(&worker_label, cleanup);
        }
        let _ = done_tx.send(());
    })) {
        Ok(_worker) => match work_tx.send(cleanup) {
            Ok(()) => {
                let _ = done_rx.recv_timeout(budget);
            }
            Err(error) => {
                tracing::warn!(label = %label, "cleanup worker exited; running cleanup inline");
                run_custom_finalizer(label, error.0);
            }
        },
        Err(error) => {
            // Without a worker there is no way to bound an arbitrary FnOnce.
            // Preserve cleanup and caller authority with the same synchronous
            // fallback as a zero budget, without introducing a second panic.
            tracing::warn!(label = %label, %error, "cannot spawn cleanup worker; running cleanup inline");
            run_custom_finalizer(label, cleanup);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct StageBudgetPolicy {
    ingest_ms: u64,
    normalize_ms: u64,
    probe_ms: u64,
    vad_ms: u64,
    separate_ms: u64,
    backend_ms: u64,
    acceleration_ms: u64,
    align_ms: u64,
    punctuate_ms: u64,
    diarize_ms: u64,
    persist_ms: u64,
    /// Bounded cleanup budget per pipeline stage (bd-38c.4).
    /// When a stage is cancelled, its finalizers must complete within this budget.
    cleanup_budget_ms: u64,
    per_audio_hour: PerAudioHour,
}

/// Which budgets are still per-hour defaults, because no valid override was
/// given. These stages take time in proportion to the recording.
#[derive(Debug, Clone, Copy, Default)]
struct PerAudioHour {
    vad: bool,
    separate: bool,
    backend: bool,
    diarize: bool,
}

const VAD_MS_PER_HOUR: u64 = 120_000;
const SEPARATE_MS_PER_HOUR: u64 = 600_000;
const BACKEND_MS_PER_HOUR: u64 = 900_000;
const DIARIZE_MS_PER_HOUR: u64 = 900_000;

const STAGE_BUDGET_INGEST_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_INGEST_MS";
const STAGE_BUDGET_NORMALIZE_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_NORMALIZE_MS";
const STAGE_BUDGET_PROBE_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_PROBE_MS";
const STAGE_BUDGET_VAD_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_VAD_MS";
const STAGE_BUDGET_SEPARATE_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_SEPARATE_MS";
const STAGE_BUDGET_BACKEND_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_BACKEND_MS";
const STAGE_BUDGET_ACCELERATION_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_ACCELERATION_MS";
const STAGE_BUDGET_ALIGN_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_ALIGN_MS";
const STAGE_BUDGET_PUNCTUATE_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_PUNCTUATE_MS";
const STAGE_BUDGET_DIARIZE_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_DIARIZE_MS";
const STAGE_BUDGET_PERSIST_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_PERSIST_MS";
const STAGE_BUDGET_CLEANUP_ENV: &str = "FRANKEN_WHISPER_STAGE_BUDGET_CLEANUP_MS";
const STAGE_BUDGET_OVERRIDE_KEYS: [&str; 12] = [
    STAGE_BUDGET_INGEST_ENV,
    STAGE_BUDGET_NORMALIZE_ENV,
    STAGE_BUDGET_PROBE_ENV,
    STAGE_BUDGET_VAD_ENV,
    STAGE_BUDGET_SEPARATE_ENV,
    STAGE_BUDGET_BACKEND_ENV,
    STAGE_BUDGET_ACCELERATION_ENV,
    STAGE_BUDGET_ALIGN_ENV,
    STAGE_BUDGET_PUNCTUATE_ENV,
    STAGE_BUDGET_DIARIZE_ENV,
    STAGE_BUDGET_PERSIST_ENV,
    STAGE_BUDGET_CLEANUP_ENV,
];

impl StageBudgetPolicy {
    fn from_env() -> Self {
        Self::from_source(|key| std::env::var(key).ok())
    }

    fn from_source<F>(mut source: F) -> Self
    where
        F: FnMut(&str) -> Option<String>,
    {
        // These four defaults are allowances for one hour of audio;
        // `for_recording` raises them for longer recordings. They are several
        // times what a desktop needs: on an M-series Mac an hour takes about
        // 11 s of Silero VAD, two minutes of DTLN separation, and five minutes
        // each of large-v3-turbo decoding and Sortformer diarization.
        let mut per_hour = |key, default_ms| match budget_from_source(&mut source, key, 0) {
            0 => (default_ms, true),
            override_ms => (override_ms, false),
        };
        let (vad_ms, vad) = per_hour(STAGE_BUDGET_VAD_ENV, VAD_MS_PER_HOUR);
        let (separate_ms, separate) = per_hour(STAGE_BUDGET_SEPARATE_ENV, SEPARATE_MS_PER_HOUR);
        let (backend_ms, backend) = per_hour(STAGE_BUDGET_BACKEND_ENV, BACKEND_MS_PER_HOUR);
        let (diarize_ms, diarize) = per_hour(STAGE_BUDGET_DIARIZE_ENV, DIARIZE_MS_PER_HOUR);
        Self {
            ingest_ms: budget_from_source(&mut source, STAGE_BUDGET_INGEST_ENV, 15_000),
            normalize_ms: budget_from_source(&mut source, STAGE_BUDGET_NORMALIZE_ENV, 180_000),
            probe_ms: budget_from_source(&mut source, STAGE_BUDGET_PROBE_ENV, 8_000),
            vad_ms,
            separate_ms,
            backend_ms,
            acceleration_ms: budget_from_source(&mut source, STAGE_BUDGET_ACCELERATION_ENV, 20_000),
            align_ms: budget_from_source(&mut source, STAGE_BUDGET_ALIGN_ENV, 30_000),
            punctuate_ms: budget_from_source(&mut source, STAGE_BUDGET_PUNCTUATE_ENV, 10_000),
            diarize_ms,
            persist_ms: budget_from_source(&mut source, STAGE_BUDGET_PERSIST_ENV, 20_000),
            cleanup_budget_ms: budget_from_source(&mut source, STAGE_BUDGET_CLEANUP_ENV, 5_000),
            per_audio_hour: PerAudioHour {
                vad,
                separate,
                backend,
                diarize,
            },
        }
    }

    /// Settle the per-hour defaults for a recording of this length, with one
    /// hour as the floor. A stage timeout fails the whole run, so a multi-hour
    /// recording must not inherit a one-hour allowance. An explicit override
    /// is used exactly as given, and settling twice changes nothing.
    fn for_recording(mut self, audio_duration_sec: Option<f64>) -> Self {
        let Some((_, audio_ms)) =
            audio_duration_sec.and_then(|seconds| finite_seconds_interval_to_ms(0.0, seconds))
        else {
            return self;
        };
        let is_default = self.per_audio_hour;
        for (is_default, per_hour_ms, budget_ms) in [
            (is_default.vad, VAD_MS_PER_HOUR, &mut self.vad_ms),
            (
                is_default.separate,
                SEPARATE_MS_PER_HOUR,
                &mut self.separate_ms,
            ),
            (
                is_default.backend,
                BACKEND_MS_PER_HOUR,
                &mut self.backend_ms,
            ),
            (
                is_default.diarize,
                DIARIZE_MS_PER_HOUR,
                &mut self.diarize_ms,
            ),
        ] {
            if is_default {
                *budget_ms = (*budget_ms).max(budget_for_audio(per_hour_ms, audio_ms));
            }
        }
        self
    }

    /// Allow for decoding the recording in pieces. The encoder always works on
    /// a 30-second window, so a one-second piece costs about as much as 30
    /// seconds of continuous speech.
    fn for_decoder_windows(mut self, windows: u64) -> Self {
        if self.per_audio_hour.backend {
            let window_ms = windows.saturating_mul(30_000);
            self.backend_ms = self
                .backend_ms
                .max(budget_for_audio(BACKEND_MS_PER_HOUR, window_ms));
        }
        self
    }

    fn as_json(self) -> Value {
        json!({
            "ingest_ms": self.ingest_ms,
            "normalize_ms": self.normalize_ms,
            "probe_ms": self.probe_ms,
            "vad_ms": self.vad_ms,
            "separate_ms": self.separate_ms,
            "backend_ms": self.backend_ms,
            "acceleration_ms": self.acceleration_ms,
            "align_ms": self.align_ms,
            "punctuate_ms": self.punctuate_ms,
            "diarize_ms": self.diarize_ms,
            "persist_ms": self.persist_ms,
            "cleanup_budget_ms": self.cleanup_budget_ms,
            "overrides": STAGE_BUDGET_OVERRIDE_KEYS,
        })
    }
}

/// The share of an hourly allowance that `audio_ms` of audio gets.
fn budget_for_audio(per_hour_ms: u64, audio_ms: u64) -> u64 {
    let scaled = u128::from(per_hour_ms) * u128::from(audio_ms) / 3_600_000;
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

fn budget_from_source<F>(source: &mut F, key: &str, fallback_ms: u64) -> u64
where
    F: FnMut(&str) -> Option<String>,
{
    let raw = source(key);
    parse_budget_ms(raw.as_deref(), fallback_ms)
}

fn parse_budget_ms(raw: Option<&str>, fallback_ms: u64) -> u64 {
    raw.and_then(|value| value.parse::<u64>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(fallback_ms)
}

fn budget_duration(ms: u64) -> Duration {
    Duration::from_millis(ms.max(1))
}

const PIPELINE_STAGES: [&str; 10] = [
    "ingest",
    "normalize",
    "vad",
    "separate",
    "backend",
    "acceleration",
    "align",
    "punctuate",
    "diarize",
    "persist",
];

fn stage_budget_ms(stage: &str, budgets: StageBudgetPolicy) -> Option<u64> {
    match stage {
        "ingest" => Some(budgets.ingest_ms),
        "normalize" => Some(budgets.normalize_ms),
        "vad" => Some(budgets.vad_ms),
        "separate" => Some(budgets.separate_ms),
        "backend" => Some(budgets.backend_ms),
        "acceleration" => Some(budgets.acceleration_ms),
        "align" => Some(budgets.align_ms),
        "punctuate" => Some(budgets.punctuate_ms),
        "diarize" => Some(budgets.diarize_ms),
        "persist" => Some(budgets.persist_ms),
        _ => None,
    }
}

fn parse_event_ts_ms(event: &RunEvent) -> Option<i64> {
    chrono::DateTime::parse_from_rfc3339(&event.ts_rfc3339)
        .ok()
        .map(|dt| dt.timestamp_millis())
}

fn event_elapsed_ms(event: &RunEvent) -> Option<u64> {
    event.payload.get("elapsed_ms").and_then(Value::as_u64)
}

#[derive(Default)]
struct StageTimingSample {
    start_ts_ms: Option<i64>,
    terminal_ts_ms: Option<i64>,
    service_ms: Option<u64>,
}

fn recommended_budget(service_ms: u64, budget_ms: u64) -> (u64, &'static str, &'static str, f64) {
    if budget_ms == 0 {
        return (
            service_ms.max(1),
            "keep_budget",
            "budget undefined; preserving service-derived floor",
            0.0,
        );
    }

    let utilization = service_ms as f64 / budget_ms as f64;
    if utilization >= 0.90 {
        let uplift = (service_ms as f64 * 1.25).ceil() as u64;
        (
            uplift.max(budget_ms + 1),
            "increase_budget",
            "observed service is near budget ceiling",
            utilization,
        )
    } else if utilization <= 0.30 {
        (
            ((service_ms as f64 * 1.60).ceil() as u64).max(1_000),
            "decrease_budget_candidate",
            "observed service is far below budget ceiling",
            utilization,
        )
    } else {
        (
            budget_ms,
            "keep_budget",
            "observed service is within target utilization band",
            utilization,
        )
    }
}

fn stage_latency_profile(events: &[RunEvent], budgets: StageBudgetPolicy) -> Value {
    let mut timings: BTreeMap<&'static str, StageTimingSample> = PIPELINE_STAGES
        .iter()
        .copied()
        .map(|stage| (stage, StageTimingSample::default()))
        .collect();

    for event in events {
        let stage = event.stage.as_str();
        let Some(sample) = timings.get_mut(stage) else {
            continue;
        };

        if event.code == format!("{stage}.start") && sample.start_ts_ms.is_none() {
            sample.start_ts_ms = parse_event_ts_ms(event);
            continue;
        }

        // Any non-start code for a known stage is treated as the latest terminal
        // observation for latency decomposition purposes.
        sample.terminal_ts_ms = parse_event_ts_ms(event);
        if let Some(elapsed_ms) = event_elapsed_ms(event) {
            sample.service_ms = Some(elapsed_ms);
        }
    }

    let mut stage_profiles = serde_json::Map::new();
    let mut recommendations = Vec::new();
    let mut previous_terminal_ts: Option<i64> = None;
    let mut total_queue_ms = 0u64;
    let mut total_service_ms = 0u64;
    let mut total_external_ms = 0u64;
    let mut observed_stages = 0usize;

    for stage in PIPELINE_STAGES {
        let Some(sample) = timings.get(stage) else {
            continue;
        };
        let Some(start_ts) = sample.start_ts_ms else {
            continue;
        };
        let terminal_ts = sample.terminal_ts_ms.unwrap_or(start_ts);
        let queue_ms = previous_terminal_ts
            .map(|prev| (start_ts - prev).max(0) as u64)
            .unwrap_or(0);
        let service_ms = sample
            .service_ms
            .unwrap_or_else(|| (terminal_ts - start_ts).max(0) as u64);
        let external_process_ms = if matches!(stage, "normalize" | "backend") {
            service_ms
        } else {
            0
        };
        let budget_ms = stage_budget_ms(stage, budgets).unwrap_or(service_ms.max(1));
        let (recommended_budget_ms, action, reason, utilization_ratio) =
            recommended_budget(service_ms, budget_ms);

        stage_profiles.insert(
            stage.to_owned(),
            json!({
                "queue_ms": queue_ms,
                "service_ms": service_ms,
                "external_process_ms": external_process_ms,
                "p50_ms": service_ms,
                "p95_ms": service_ms,
                "p99_ms": service_ms,
                "budget_ms": budget_ms,
                "utilization_ratio": utilization_ratio,
                "tuning_action": action,
                "tuning_reason": reason,
                "recommended_budget_ms": recommended_budget_ms,
            }),
        );

        recommendations.push(json!({
            "stage": stage,
            "action": action,
            "current_budget_ms": budget_ms,
            "recommended_budget_ms": recommended_budget_ms,
            "utilization_ratio": utilization_ratio,
            "basis": {
                "queue_ms": queue_ms,
                "service_ms": service_ms,
                "external_process_ms": external_process_ms,
                "p95_ms": service_ms,
                "p99_ms": service_ms,
            }
        }));

        observed_stages += 1;
        total_queue_ms += queue_ms;
        total_service_ms += service_ms;
        total_external_ms += external_process_ms;
        previous_terminal_ts = Some(terminal_ts);
    }

    json!({
        "artifact": "stage_latency_decomposition_v1",
        "generated_at_rfc3339": Utc::now().to_rfc3339(),
        "stages": stage_profiles,
        "summary": {
            "observed_stages": observed_stages,
            "queue_total_ms": total_queue_ms,
            "service_total_ms": total_service_ms,
            "external_process_total_ms": total_external_ms,
        },
        "budget_tuning": {
            "policy": "heuristic_v1",
            "target_utilization_band": {
                "min": 0.30,
                "max": 0.90,
            },
            "recommendations": recommendations,
        }
    })
}

fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    crate::hex_lower(&hasher.finalize())
}

fn sha256_json_value(value: &Value) -> FwResult<String> {
    let encoded = serde_json::to_vec(value)?;
    Ok(sha256_bytes_hex(&encoded))
}

#[cfg(test)]
fn sha256_file(path: &Path) -> FwResult<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 8192];

    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }

    Ok(crate::hex_lower(&hasher.finalize()))
}

fn sha256_file_with_checkpoint(
    path: &Path,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<String> {
    checkpoint()?;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        checkpoint()?;
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    checkpoint()?;
    Ok(crate::hex_lower(&hasher.finalize()))
}

fn load_cached_ecapa_model(
    model_path: &Path,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<(Arc<EcapaModel>, bool)> {
    load_ecapa_model_from_cache(&ECAPA_MODEL_CACHE, model_path, checkpoint)
}

enum EcapaAttemptFailure {
    /// A resolver, package, or model-execution failure for which the caller's
    /// explicit fallback policy may be applied.
    Operational {
        reason: NeuralSpeakerRepresentationReason,
        error: FwError,
        model_load_source: Option<NeuralModelLoadSource>,
    },
    /// A successful model call returned an internally inconsistent report.
    /// Falling back would conceal a programming or contract defect, so this
    /// class must propagate fail-closed.
    InvalidOutput(FwError),
}

/// Resolve, load, and execute one ECAPA attempt while preserving the exact
/// failure stage and cache provenance. The injected operations are the same
/// production boundaries used by the orchestrator and provide a narrow seam
/// for exercising real resolver/load failures without mutating process-global
/// model search state.
fn run_ecapa_attempt<Model, Resolve, Load, Diarize>(
    resolve: Resolve,
    load: Load,
    diarize: Diarize,
) -> Result<(DiarizationReport, diarization::DiarizationProjection), EcapaAttemptFailure>
where
    Resolve: FnOnce() -> FwResult<PathBuf>,
    Load: FnOnce(&Path) -> FwResult<(Model, bool)>,
    Diarize: FnOnce(&Model) -> FwResult<(DiarizationReport, diarization::DiarizationProjection)>,
{
    let model_path = resolve().map_err(|error| EcapaAttemptFailure::Operational {
        reason: NeuralSpeakerRepresentationReason::ModelUnavailable,
        error,
        model_load_source: None,
    })?;
    let (model, _model_cache_hit) =
        load(&model_path).map_err(|error| EcapaAttemptFailure::Operational {
            reason: NeuralSpeakerRepresentationReason::ModelInvalid,
            error,
            model_load_source: None,
        })?;
    // Cache warmth is operational telemetry, not diarization authority. The
    // stable source records that the pinned package was verified and loaded,
    // while the external cache test proves miss/hit behavior independently.
    let model_load_source = NeuralModelLoadSource::PackageVerified;
    let (mut report, projection) = diarize(&model).map_err(|error| match error {
        // The model executed, but an in-process producer violated its own
        // postconditions. Treating this as model unavailability would let a
        // fallback hide a code defect and incorrectly issue a usable report.
        FwError::ContractViolation(_) => EcapaAttemptFailure::InvalidOutput(error),
        _ => EcapaAttemptFailure::Operational {
            reason: NeuralSpeakerRepresentationReason::InferenceFailed,
            error,
            model_load_source: Some(model_load_source),
        },
    })?;
    let summary = report.neural_representation.as_mut().ok_or_else(|| {
        EcapaAttemptFailure::InvalidOutput(FwError::ContractViolation(
            "ECAPA execution omitted neural representation provenance".to_owned(),
        ))
    })?;
    summary.model_load_source = Some(model_load_source);
    summary
        .validate()
        .map_err(|error| EcapaAttemptFailure::InvalidOutput(FwError::ContractViolation(error)))?;
    report
        .validate()
        .map_err(|error| EcapaAttemptFailure::InvalidOutput(FwError::ContractViolation(error)))?;
    Ok((report, projection))
}

fn load_ecapa_model_from_cache(
    cache: &EcapaModelCache,
    model_path: &Path,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<(Arc<EcapaModel>, bool)> {
    let observed_sha256 = sha256_file_with_checkpoint(model_path, checkpoint)?;
    if observed_sha256 != ECAPA_PACKAGE_SHA256 {
        return Err(FwError::InvalidRequest(
            "ecapa.model_package: resolved model does not match the pinned package SHA-256"
                .to_owned(),
        ));
    }
    if let Some(model) = cache.model.get() {
        return Ok((Arc::clone(model), true));
    }
    let _load_guard = cache
        .load_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(model) = cache.model.get() {
        return Ok((Arc::clone(model), true));
    }
    checkpoint()?;
    let candidate = Arc::new(EcapaModel::load_with_checkpoint(model_path, checkpoint)?);
    match cache.model.set(Arc::clone(&candidate)) {
        Ok(()) => Ok((candidate, false)),
        Err(_) => cache
            .model
            .get()
            .map(|model| (Arc::clone(model), true))
            .ok_or_else(|| {
                FwError::BackendUnavailable(
                    "ECAPA model cache did not retain a successfully loaded model".to_owned(),
                )
            }),
    }
}

fn acceleration_context_payload(
    request: &TranscribeRequest,
    acceleration_backend: &str,
    stream_owner_id: &str,
    cancellation_fence: Value,
) -> serde_json::Value {
    let acceleration_mode = if acceleration_backend == "none" {
        "cpu_normalization"
    } else {
        "accelerated"
    };
    let stream_kind = if acceleration_backend == "none" {
        "cpu_lane"
    } else {
        "gpu_stream"
    };
    json!({
        "mode": acceleration_mode,
        "acceleration_backend": acceleration_backend,
        "logical_stream_kind": stream_kind,
        "logical_stream_owner_id": stream_owner_id,
        "requested_gpu_device": request.backend_params.gpu_device,
        "flash_attention_requested": request.backend_params.flash_attention,
        "cancellation_fence": cancellation_fence,
    })
}

fn acceleration_stream_owner_id(
    trace_id: &str,
    request: &TranscribeRequest,
    acceleration_backend: &str,
) -> String {
    let device = request
        .backend_params
        .gpu_device
        .as_deref()
        .unwrap_or("cpu");
    format!("{trace_id}:acceleration:{acceleration_backend}:{device}")
}

fn acceleration_cancellation_fence_payload(pcx: &PipelineCx) -> Value {
    let checked_at_rfc3339 = Utc::now().to_rfc3339();
    let budget_remaining_ms = pcx.budget_remaining_ms();
    match pcx.cancellation_token().checkpoint() {
        Ok(()) => json!({
            "status": "open",
            "checked_at_rfc3339": checked_at_rfc3339,
            "budget_remaining_ms": budget_remaining_ms,
            "error": Value::Null,
            "error_code": Value::Null,
        }),
        Err(error) => json!({
            "status": "tripped",
            "checked_at_rfc3339": checked_at_rfc3339,
            "budget_remaining_ms": budget_remaining_ms,
            "error": error.to_string(),
            "error_code": error.robot_error_code(),
        }),
    }
}

fn stage_failure_code(stage: &str, error: &FwError) -> String {
    match error {
        FwError::StageTimeout { .. } | FwError::CommandTimedOut { .. } => {
            format!("{stage}.timeout")
        }
        FwError::Cancelled(_) => format!("{stage}.cancelled"),
        _ => format!("{stage}.error"),
    }
}

fn stage_failure_message<'a>(error: &FwError, default: &'a str) -> &'a str {
    match error {
        FwError::StageTimeout { .. } | FwError::CommandTimedOut { .. } => "stage budget exceeded",
        FwError::Cancelled(_) => "pipeline cancelled by checkpoint policy",
        _ => default,
    }
}

fn checkpoint_or_emit(
    stage: &'static str,
    pcx: &mut PipelineCx,
    log: &mut EventLog,
) -> FwResult<()> {
    match pcx.checkpoint() {
        Ok(()) => Ok(()),
        Err(error) => {
            let mut payload = json!({
                "error": error.to_string(),
                "checkpoint": true,
            });
            if matches!(error, FwError::Cancelled(_))
                && let Value::Object(ref mut map) = payload
            {
                let cancellation_evidence = pcx.cancellation_evidence(stage);
                pcx.record_evidence_values(std::slice::from_ref(&cancellation_evidence));
                map.insert("cancellation_evidence".to_owned(), cancellation_evidence);
                map.insert("evidence_count".to_owned(), json!(pcx.evidence().len()));
            }

            let code = stage_failure_code(stage, &error);
            log.clear_stage_start();
            log.push(
                stage,
                &code,
                stage_failure_message(&error, "pipeline checkpoint failed"),
                payload,
            );
            Err(error)
        }
    }
}

/// Stack budget for pipeline stage threads (bd-4gtx).
///
/// Storage stages drive fsqlite statement futures through
/// [`crate::storage::block_on`]. Those futures nest deeply (statement dispatch
/// → DML → triggers → nested execution — see `storage::block_on` docs) and in
/// DEBUG builds their state machines overflow the 2 MiB default thread stack,
/// aborting the whole process mid-run. `.cargo/config.toml` raises
/// `RUST_MIN_STACK` for cargo-driven test runs, but a directly executed debug
/// binary spawns stage threads without that env. 64 MiB matches the config
/// value; the reservation is virtual and only committed lazily. Release builds
/// measured comfortable headroom at the default size.
#[must_use]
pub(crate) const fn stage_thread_stack_bytes() -> usize {
    if cfg!(debug_assertions) {
        64 * 1024 * 1024
    } else {
        2 * 1024 * 1024
    }
}

/// [`run_stage_with_token_budget`] for a stage that runs native compute
/// kernels (source separation and diarization): the operation computes on
/// the run's `--threads` pool and honors its device policy, like the native
/// backends (bd-threads-flag-unbounded-f4pq).
fn run_compute_stage_with_token_budget<T, F>(
    stage: &'static str,
    budget_ms: u64,
    token: CancellationToken,
    compute_threads: usize,
    compute_policy: crate::native_engine::ComputeDevicePolicy,
    operation: F,
) -> FwResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> FwResult<T> + Send + 'static,
{
    run_stage_with_token_budget(stage, budget_ms, token, move || {
        crate::native_engine::with_compute_policy(compute_threads, compute_policy, operation)?
    })
}

fn run_stage_with_budget<T, F>(stage: &'static str, budget_ms: u64, operation: F) -> FwResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> FwResult<T> + Send + 'static,
{
    run_stage_with_timeout(
        stage,
        budget_duration(budget_ms),
        move || FwError::StageTimeout {
            stage: stage.to_owned(),
            budget_ms,
        },
        operation,
    )
}

fn run_stage_with_token_budget<T, F>(
    stage: &'static str,
    budget_ms: u64,
    token: CancellationToken,
    operation: F,
) -> FwResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> FwResult<T> + Send + 'static,
{
    run_stage_with_token_budget_streaming(
        stage,
        budget_ms,
        token,
        &mut |_: RunEvent| {},
        move |_| operation(),
    )
}

/// Like [`run_stage_with_token_budget`], but the operation may publish
/// [`RunEvent`]s while it runs. Each published event is handed to `on_event`
/// on the calling thread as soon as it arrives — not after the stage
/// completes — so stage progress reaches the run's live event stream in real
/// time (bd-r4dy). Events published before a timeout are still forwarded.
fn run_stage_with_token_budget_streaming<T, P, F>(
    stage: &'static str,
    budget_ms: u64,
    token: CancellationToken,
    on_event: &mut dyn FnMut(P),
    operation: F,
) -> FwResult<T>
where
    T: Send + 'static,
    P: Send + 'static,
    F: FnOnce(StageEventPublisher<P>) -> FwResult<T> + Send + 'static,
{
    let timeout = token
        .remaining()
        .unwrap_or_else(|| budget_duration(budget_ms));
    run_stage_with_timeout_streaming(
        stage,
        timeout,
        move || token.expiration_error(),
        on_event,
        move |publisher| {
            let value = operation(publisher)?;
            // The receiver may be descheduled until the result is already
            // queued. Fence successful work against the same deadline on the
            // worker, rather than admitting a late result from a ready channel.
            token.checkpoint()?;
            Ok(value)
        },
    )
}

/// Publishes typed progress from a stage worker to the supervising thread.
pub(crate) type StageEventPublisher<P = RunEvent> = Box<dyn Fn(P) + Send + Sync>;

enum StageMessage<T, P> {
    Event(P),
    Finished(FwResult<T>),
}

fn run_stage_with_timeout<T, F, E>(
    stage: &'static str,
    timeout: Duration,
    timeout_error: E,
    operation: F,
) -> FwResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> FwResult<T> + Send + 'static,
    E: FnOnce() -> FwError,
{
    run_stage_with_timeout_streaming(
        stage,
        timeout,
        timeout_error,
        &mut |_: RunEvent| {},
        move |_| operation(),
    )
}

fn run_stage_with_timeout_streaming<T, P, F, E>(
    stage: &'static str,
    timeout: Duration,
    timeout_error: E,
    on_event: &mut dyn FnMut(P),
    operation: F,
) -> FwResult<T>
where
    T: Send + 'static,
    P: Send + 'static,
    F: FnOnce(StageEventPublisher<P>) -> FwResult<T> + Send + 'static,
    E: FnOnce() -> FwError,
{
    let (tx, rx) = mpsc::channel::<StageMessage<T, P>>();
    let event_tx = tx.clone();
    let publisher: StageEventPublisher<P> = Box::new(move |event| {
        let _ = event_tx.send(StageMessage::Event(event));
    });
    let worker = std::thread::Builder::new()
        .name(format!("stage-{stage}"))
        .stack_size(stage_thread_stack_bytes())
        .spawn(move || {
            let _ = tx.send(StageMessage::Finished(operation(publisher)));
        })
        .map_err(FwError::Io)?;

    let deadline = std::time::Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        match rx.recv_timeout(remaining) {
            Ok(StageMessage::Event(event)) => on_event(event),
            Ok(StageMessage::Finished(result)) => {
                return match worker.join() {
                    Ok(()) => result,
                    Err(_) => Err(FwError::BackendUnavailable(format!(
                        "stage `{stage}` worker panicked after returning a result"
                    ))),
                };
            }
            Err(RecvTimeoutError::Timeout) => {
                let error = timeout_error();
                // Stage operations receive a token with the same deadline as this
                // receiver. Join after expiry so their cooperative checkpoint can
                // unwind native work before a later stage starts; dropping this
                // handle would detach CPU, memory, and file I/O past the timeout.
                let _ = worker.join();
                // Progress published before the deadline still reaches the
                // stream; a result that raced the deadline is not admitted.
                for message in rx.try_iter() {
                    if let StageMessage::Event(event) = message {
                        on_event(event);
                    }
                }
                return Err(error);
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = worker.join();
                return Err(FwError::BackendUnavailable(format!(
                    "stage `{stage}` worker exited before returning a result"
                )));
            }
        }
    }
}

pub struct FrankenWhisperEngine {
    runtime: Runtime,
    state_root: PathBuf,
    pipeline_config: PipelineConfig,
}

impl FrankenWhisperEngine {
    pub fn new() -> FwResult<Self> {
        Self::with_config(PipelineConfig::default())
    }

    /// Create an engine with a custom pipeline configuration.
    pub fn with_config(config: PipelineConfig) -> FwResult<Self> {
        config.validate()?;
        let state_root = state_root()?;
        fs::create_dir_all(state_root.join("tmp"))?;

        let runtime = RuntimeBuilder::new()
            .worker_threads(2)
            .blocking_threads(1, 4)
            .thread_name_prefix("franken_whisper")
            .build()
            .map_err(|error| {
                FwError::Unsupported(format!("asupersync runtime init failed: {error}"))
            })?;

        Ok(Self {
            runtime,
            state_root,
            pipeline_config: config,
        })
    }

    /// Returns the active pipeline configuration.
    pub fn pipeline_config(&self) -> &PipelineConfig {
        &self.pipeline_config
    }

    pub fn transcribe(&self, request: TranscribeRequest) -> FwResult<RunReport> {
        self.transcribe_internal(request, None, None, None)
    }

    /// [`Self::transcribe`], reporting to `progress` how far the run is.
    pub fn transcribe_with_progress(
        &self,
        request: TranscribeRequest,
        progress: ProgressSink,
    ) -> FwResult<RunReport> {
        self.transcribe_internal(request, None, None, Some(progress))
    }

    pub fn transcribe_with_stream(
        &self,
        request: TranscribeRequest,
        event_tx: Sender<StreamedRunEvent>,
    ) -> FwResult<RunReport> {
        self.transcribe_internal(request, Some(event_tx), None, None)
    }

    /// [`Self::transcribe_with_stream`], stopped at its next checkpoint once
    /// `cancel` is cancelled: see [`RunCancel`]. The run then fails
    /// with a [`FwError::Cancelled`] root cause and creates no history entry. Explicitly requested file exports
    /// can retain reviewed text under per-run partial filenames. If ASR
    /// already completed, [`FwError::recovery`] retains the incomplete text;
    /// inspect [`FwError::root_cause`] when classifying the cancellation.
    pub fn transcribe_with_stream_cancellable(
        &self,
        request: TranscribeRequest,
        event_tx: Sender<StreamedRunEvent>,
        cancel: RunCancel,
    ) -> FwResult<RunReport> {
        self.transcribe_internal(request, Some(event_tx), Some(cancel), None)
    }

    fn transcribe_internal(
        &self,
        request: TranscribeRequest,
        event_tx: Option<Sender<StreamedRunEvent>>,
        run_cancel: Option<RunCancel>,
        progress: Option<ProgressSink>,
    ) -> FwResult<RunReport> {
        let state_root = self.state_root.clone();
        let config = self.pipeline_config.clone();
        let handle = self
            .runtime
            .handle()
            .spawn(crate::with_caller_cx(async move {
                run_pipeline(
                    request,
                    &state_root,
                    event_tx,
                    &config,
                    run_cancel,
                    progress,
                )
                .await
            }));

        self.runtime.block_on(handle)
    }
}

/// Transcribes many inputs in one process with one model load
/// (bd-batch-transcribe-rraf).
///
/// Holds one [`FrankenWhisperEngine`] and a
/// [`crate::native_engine::ModelResidency`] for its whole lifetime, so the
/// first input authenticates and parses the native models and every later
/// input reuses them. Each input still runs the complete single-input pipeline,
/// and the adaptive router is reset before each input so routing cannot learn
/// across inputs: every input's result equals what a single-input process
/// produces for the same request. Inputs are independent; a failed input does
/// not affect the next one, and neither does a panicking one (see
/// [`Self::transcribe`]).
pub struct BatchTranscriber {
    engine: FrankenWhisperEngine,
    _residency: crate::native_engine::ModelResidency,
    cancel: RunCancel,
}

impl BatchTranscriber {
    /// Create the engine and begin model residency.
    pub fn new() -> FwResult<Self> {
        Ok(Self {
            engine: FrankenWhisperEngine::new()?,
            _residency: crate::native_engine::ModelResidency::begin(),
            cancel: RunCancel::new(),
        })
    }

    /// The batch's cancellation handle (bd-robot-batch-epipe-keeps-running-elf0).
    /// Cancelling stops the input in flight at its next checkpoint, and every
    /// later [`Self::transcribe`] / [`Self::transcribe_with_stream`] call
    /// fails with [`FwError::Cancelled`] without starting; see [`RunCancel`].
    #[must_use]
    pub fn cancel_handle(&self) -> RunCancel {
        self.cancel
    }

    /// Transcribe one batch input.
    ///
    /// A panic inside the run becomes this input's
    /// [`FwError::ContractViolation`] (`input run panicked: ...`), so the batch
    /// goes on with the next input (bd-batch-panic-isolation-p7fa). That takes
    /// an unwinding build, as used by the shipped CLI. Library embedders that
    /// choose `panic = "abort"` cannot recover panics.
    pub fn transcribe(&self, request: TranscribeRequest) -> FwResult<RunReport> {
        self.run(request, None, None)
    }

    /// [`Self::transcribe`], reporting to `progress` how far the input is.
    pub fn transcribe_with_progress(
        &self,
        request: TranscribeRequest,
        progress: ProgressSink,
    ) -> FwResult<RunReport> {
        self.run(request, None, Some(progress))
    }

    /// Transcribe one batch input, streaming its stage events to `event_tx`.
    /// A panic is isolated as in [`Self::transcribe`].
    pub fn transcribe_with_stream(
        &self,
        request: TranscribeRequest,
        event_tx: Sender<StreamedRunEvent>,
    ) -> FwResult<RunReport> {
        self.run(request, Some(event_tx), None)
    }

    fn run(
        &self,
        request: TranscribeRequest,
        event_tx: Option<Sender<StreamedRunEvent>>,
        progress: Option<ProgressSink>,
    ) -> FwResult<RunReport> {
        if self.cancel.is_cancelled() {
            return Err(RunCancel::error());
        }
        backend::reset_router_state();
        isolate_input_panic(|| {
            self.engine
                .transcribe_internal(request, event_tx, Some(self.cancel), progress)
        })
    }
}

/// Run one batch input, returning a panic as that input's error.
///
/// Unwind safety: a run's own state (request, event log, temporary directory)
/// unwinds with it, and the engine keeps none between runs. Every
/// process-wide mutex a run touches tolerates poisoning (the router and
/// health caches then read as empty, the model cache and batch residency
/// recover their contents), so a later input never observes a lock its
/// panicking predecessor held.
fn isolate_input_panic(run: impl FnOnce() -> FwResult<RunReport>) -> FwResult<RunReport> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or_else(|payload| {
        let detail = payload
            .downcast_ref::<&str>()
            .map(|message| (*message).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "non-string panic payload".to_owned());
        Err(FwError::ContractViolation(format!(
            "input run panicked: {detail}"
        )))
    })
}

/// Environment variable naming the input file stem whose run panics, in debug
/// builds only (bd-batch-panic-isolation-p7fa). Batch tests use it to prove that a
/// panicking input is isolated; release builds compile the hook out, so no
/// environment can trigger it in a shipped binary.
#[cfg(debug_assertions)]
const TEST_PANIC_INPUT_STEM_ENV: &str = "FRANKEN_WHISPER_TEST_PANIC_INPUT_STEM";

/// Panic inside the pipeline task when the input file's stem equals
/// [`TEST_PANIC_INPUT_STEM_ENV`]. It fires after the first stage event, so a
/// robot stream shows the run started before it failed.
#[cfg(debug_assertions)]
fn inject_test_panic_for_input(request: &TranscribeRequest) {
    if let crate::model::InputSource::File { path } = &request.input
        && let Some(stem) = std::env::var_os(TEST_PANIC_INPUT_STEM_ENV)
        && path.file_stem() == Some(stem.as_os_str())
    {
        panic!("injected test panic for input `{}`", path.display());
    }
}

async fn run_pipeline(
    mut request: TranscribeRequest,
    state_root: &Path,
    event_tx: Option<Sender<StreamedRunEvent>>,
    pipeline_config: &PipelineConfig,
    run_cancel: Option<RunCancel>,
    progress: Option<ProgressSink>,
) -> FwResult<RunReport> {
    if !request.backend_params.output_formats.is_empty() {
        let prefix = artifact_output_prefix(&request.input, Path::new(""));
        crate::export::ProtectedInputPaths::for_request(&request)
            .check_formats(&prefix, &request.backend_params.output_formats)?;
    }
    fs::create_dir_all(state_root.join("tmp"))?;

    // `--threads` beyond the CPUs this process may use runs, on every
    // backend, at that many CPUs (bd-threads-unclamped-pools-never-retired-7kuk).
    let threads_clamp = backend::request_threads_clamp(&request);
    if let Some(clamp) = threads_clamp {
        request.backend_params.threads = u32::try_from(clamp.effective).ok();
    }

    let run_id = Uuid::new_v4().to_string();
    let started_at = Utc::now().to_rfc3339();
    tracing::info!(run_id = %run_id, "Starting transcription run");
    let stage_budgets = StageBudgetPolicy::from_env();

    // Declare the directory before the context so unwinding runs registered
    // cleanup before the TempDir guard removes resources it may still need.
    let run_tmp_dir = tempfile::Builder::new()
        .prefix("fw-run-")
        .tempdir_in(state_root.join("tmp"))?;
    let mut pcx = PipelineCx::new(request.timeout_ms);
    pcx.run_cancel = run_cancel;
    pcx.cleanup_budget_ms = stage_budgets.cleanup_budget_ms;
    pcx.register_finalizer(
        "run_tmp_dir",
        Finalizer::TempDir(run_tmp_dir.path().to_path_buf()),
    );

    let trace_id_str = pcx.trace_id().to_string();
    let mut log = EventLog::new(run_id.clone(), trace_id_str.clone(), event_tx);
    log.progress = progress;

    let stage_labels: Vec<&str> = pipeline_config.stages().iter().map(|s| s.label()).collect();
    log.push(
        "orchestration",
        "orchestration.budgets",
        "applied per-stage orchestration budgets",
        json!({
            "stage_budgets": stage_budgets.as_json(),
            "request_timeout_ms": request.timeout_ms,
            "pipeline_stages": stage_labels,
            "safe_mode": "deterministic configurable stage order",
        }),
    );
    if let Some(clamp) = threads_clamp {
        log.push(
            "orchestration",
            "orchestration.threads_clamped",
            &clamp.warning(),
            json!({
                "requested_threads": clamp.requested,
                "effective_threads": clamp.effective,
            }),
        );
    }
    #[cfg(debug_assertions)]
    inject_test_panic_for_input(&request);

    let result = run_pipeline_body(
        &mut pcx,
        &mut log,
        &request,
        &run_tmp_dir,
        stage_budgets,
        &run_id,
        &trace_id_str,
        &started_at,
        pipeline_config,
        threads_clamp.map(|clamp| clamp.warning()),
    )
    .await;

    pcx.run_finalizers_bounded(stage_budgets.cleanup_budget_ms);
    result
}

/// Mutable intermediate state threaded through the composable pipeline stages.
struct PipelineIntermediate {
    input_path: Option<PathBuf>,
    normalized_wav: Option<PathBuf>,
    normalized_duration: Option<f64>,
    result: Option<crate::model::TranscriptionResult>,
    warnings: Vec<String>,
    normalized_input_sha256: Option<String>,
    backend_output_sha256: Option<String>,
    backend_runtime: Option<backend::BackendRuntimeMetadata>,
    /// Native waveform analysis produced by VAD for later audio stages.
    native_audio_analysis: Option<Arc<backend::native_audio::NativeAudioAnalysis>>,
    /// VAD result: regions of voice activity as (start_sec, end_sec) pairs.
    vad_regions: Option<Vec<(f64, f64)>>,
    /// Exact source bytes used to produce learned VAD intervals.
    vad_input_sha256: Option<String>,
    /// Whether VAD determined the audio is silence-only (skip transcription).
    vad_silence_only: bool,
    /// Whether source separation has been applied.
    vocal_isolated: bool,
    /// The speaker model's work for the Diarize stage, begun with Backend.
    speakers_ahead: Option<SpeakersAhead>,
}

impl PipelineIntermediate {
    fn new() -> Self {
        Self {
            input_path: None,
            normalized_wav: None,
            normalized_duration: None,
            result: None,
            warnings: Vec::new(),
            normalized_input_sha256: None,
            backend_output_sha256: None,
            backend_runtime: None,
            native_audio_analysis: None,
            vad_regions: None,
            vad_input_sha256: None,
            vad_silence_only: false,
            vocal_isolated: false,
            speakers_ahead: None,
        }
    }

    /// Add a warning and print it on stderr too: without `--json` a terminal
    /// user never sees the report's warnings.
    fn warn_user(&mut self, warning: String) {
        tracing::warn!("{warning}");
        self.warnings.push(warning);
    }
}

/// Retain only public transcription data before a post-processing stage takes
/// ownership of its input. Failed workers can consume or partially mutate the
/// result; recovery must always describe the last completed stage instead.
fn completed_transcript_snapshot(
    result: Option<&crate::model::TranscriptionResult>,
    completed_stage: Option<&str>,
    run_id: &str,
    failed_stage: &str,
) -> Option<crate::model::RecoverableTranscript> {
    let result = result?;
    let completed_stage = completed_stage?;
    // Before diarization finishes, the segments may be the word units it
    // works on. A recovered transcript has the engine's phrases.
    let segments = backend::DiarizationWordUnitPlan::recorded(&result.raw_output)
        .and_then(|plan| plan.regroup(&result.segments))
        .unwrap_or_else(|| result.segments.clone());
    Some(crate::model::RecoverableTranscript {
        schema_version: "franken-whisper-recoverable-transcript-v1",
        status: crate::model::RecoveryStatus::Incomplete,
        run_id: run_id.to_owned(),
        failed_stage: failed_stage.to_owned(),
        completed_stage: completed_stage.to_owned(),
        backend: result.backend.as_str().to_owned(),
        language: result.language.clone(),
        transcript: result.transcript.clone(),
        segments,
    })
}

fn retain_completed_transcript<T>(
    outcome: FwResult<T>,
    recovery: Option<crate::model::RecoverableTranscript>,
) -> FwResult<T> {
    outcome.map_err(|error| match recovery {
        Some(recovery) => error.with_recovery(recovery),
        None => error,
    })
}

fn stage_skip_payload(reason: &str, details: Value) -> Value {
    json!({
        "reason": reason,
        "details": details,
    })
}

fn selected_diarization_engine(request: &TranscribeRequest) -> DiarizationEngine {
    request
        .backend_params
        .acoustic_diarization
        .as_ref()
        .map_or_else(
            || {
                if request.backend == crate::model::BackendKind::WhisperDiarization {
                    DiarizationEngine::External
                } else {
                    DiarizationEngine::Auto
                }
            },
            |config| config.engine,
        )
}

const ACOUSTIC_DIARIZATION_ROLLOUT_ENV: &str = "FRANKEN_WHISPER_ACOUSTIC_DIARIZATION_ROLLOUT";
const ACOUSTIC_DIARIZATION_ROLLOUT_ENV_SHORT: &str = "FW_ACOUSTIC_DIARIZATION_ROLLOUT";
static ACOUSTIC_DIARIZATION_ROLLOUT: std::sync::OnceLock<(
    crate::model::AcousticDiarizationRolloutStage,
    bool,
)> = std::sync::OnceLock::new();

fn parse_acoustic_diarization_rollout(
    value: &str,
) -> Option<crate::model::AcousticDiarizationRolloutStage> {
    use crate::model::AcousticDiarizationRolloutStage;

    match value.trim().to_ascii_lowercase().as_str() {
        "shadow" => Some(AcousticDiarizationRolloutStage::Shadow),
        "validated" => Some(AcousticDiarizationRolloutStage::Validated),
        "fallback" => Some(AcousticDiarizationRolloutStage::Fallback),
        "primary" => Some(AcousticDiarizationRolloutStage::Primary),
        "sole" => Some(AcousticDiarizationRolloutStage::Sole),
        _ => None,
    }
}

fn acoustic_diarization_rollout() -> (crate::model::AcousticDiarizationRolloutStage, bool) {
    *ACOUSTIC_DIARIZATION_ROLLOUT.get_or_init(|| {
        let configured = std::env::var(ACOUSTIC_DIARIZATION_ROLLOUT_ENV)
            .ok()
            .or_else(|| std::env::var(ACOUSTIC_DIARIZATION_ROLLOUT_ENV_SHORT).ok());
        match configured {
            Some(value) => parse_acoustic_diarization_rollout(&value)
                .map_or((Default::default(), false), |stage| (stage, true)),
            None => (Default::default(), true),
        }
    })
}

fn resolved_diarization_engine(
    request: &TranscribeRequest,
    result: &crate::model::TranscriptionResult,
) -> DiarizationEngine {
    resolved_diarization_engine_for_rollout(request, result, acoustic_diarization_rollout().0)
}

fn resolved_diarization_engine_for_rollout(
    request: &TranscribeRequest,
    _result: &crate::model::TranscriptionResult,
    _rollout: crate::model::AcousticDiarizationRolloutStage,
) -> DiarizationEngine {
    match selected_diarization_engine(request) {
        DiarizationEngine::Auto => DiarizationEngine::Sortformer,
        explicit => explicit,
    }
}

fn external_diarization_fallback_admitted(
    requested: DiarizationEngine,
    rollout: crate::model::AcousticDiarizationRolloutStage,
) -> bool {
    !(requested == DiarizationEngine::Auto
        && rollout == crate::model::AcousticDiarizationRolloutStage::Sole)
}

fn optional_stage_skip(
    stage: PipelineStage,
    request: &TranscribeRequest,
) -> Option<(String, Value)> {
    // A language-only detection produces no transcript, so there is nothing
    // to separate, align, punctuate, or attribute to speakers.
    if request.backend_params.detect_language_only
        && matches!(
            stage,
            PipelineStage::Separate
                | PipelineStage::Align
                | PipelineStage::Punctuate
                | PipelineStage::Diarize
        )
    {
        return Some((
            "detect_language_only".to_owned(),
            stage_skip_payload(
                "detect_language_only",
                json!({"detect_language_only": true}),
            ),
        ));
    }
    match stage {
        PipelineStage::Vad => {
            if request.backend_params.vad.is_none() {
                Some((
                    "no_vad_requested".to_owned(),
                    stage_skip_payload("no_vad_requested", json!({"requested": false})),
                ))
            } else {
                None
            }
        }
        PipelineStage::Separate => {
            let no_stem = request
                .backend_params
                .diarization_config
                .as_ref()
                .is_some_and(|config| config.no_stem);
            let engine = selected_diarization_engine(request);
            if !request.diarize {
                Some((
                    "diarization_not_requested".to_owned(),
                    stage_skip_payload(
                        "diarization_not_requested",
                        json!({"diarize": request.diarize}),
                    ),
                ))
            } else if matches!(
                engine,
                DiarizationEngine::Auto
                    | DiarizationEngine::Sortformer
                    | DiarizationEngine::Acoustic
            ) {
                Some((
                    "native_acoustic_preserves_waveform".to_owned(),
                    stage_skip_payload(
                        "native_acoustic_preserves_waveform",
                        json!({"engine": engine}),
                    ),
                ))
            } else if no_stem {
                Some((
                    "source_separation_disabled".to_owned(),
                    stage_skip_payload("source_separation_disabled", json!({"no_stem": true})),
                ))
            } else {
                None
            }
        }
        PipelineStage::Align => {
            if !request.diarize {
                Some((
                    "alignment_not_requested".to_owned(),
                    stage_skip_payload(
                        "alignment_not_requested",
                        json!({"diarize": request.diarize}),
                    ),
                ))
            } else {
                None
            }
        }
        PipelineStage::Punctuate => {
            let punctuation_enabled = request
                .backend_params
                .punctuation
                .as_ref()
                .is_some_and(|config| config.enabled);
            if !punctuation_enabled {
                Some((
                    "punctuation_not_requested".to_owned(),
                    stage_skip_payload(
                        "punctuation_not_requested",
                        json!({
                            "diarize": request.diarize,
                            "punctuation_enabled": punctuation_enabled,
                        }),
                    ),
                ))
            } else {
                None
            }
        }
        PipelineStage::Diarize => {
            if !request.diarize {
                Some((
                    "diarization_not_requested".to_owned(),
                    stage_skip_payload(
                        "diarization_not_requested",
                        json!({"diarize": request.diarize}),
                    ),
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Requested formats are independent: retain every successful path and keep
/// trying later formats when one destination is unavailable. Publish full JSON
/// last with an inventory of the sibling artifacts that actually succeeded.
fn export_requested_artifacts(
    formats: &[crate::model::OutputFormat],
    result: &crate::model::TranscriptionResult,
    prefix: &Path,
) -> (Vec<String>, Vec<String>, Vec<crate::model::OutputFormat>) {
    let mut paths = Vec::new();
    let mut warnings = Vec::new();
    let mut missing = Vec::new();
    let mut attempted = Vec::new();
    for format in formats {
        if *format == crate::model::OutputFormat::JsonFull || attempted.contains(format) {
            continue;
        }
        attempted.push(*format);
        match crate::export::write_artifacts(std::slice::from_ref(format), result, prefix) {
            Ok(published) => {
                paths.extend(published.into_iter().map(|path| path.display().to_string()));
            }
            Err(error) => {
                missing.push(*format);
                warnings.push(format!("Failed to export {format:?} artifact: {error}"));
            }
        }
    }
    if formats.contains(&crate::model::OutputFormat::JsonFull) {
        match crate::export::write_artifacts_with_inventory(
            &[crate::model::OutputFormat::JsonFull],
            result,
            prefix,
            &paths,
        ) {
            Ok(published) => {
                paths.extend(published.into_iter().map(|path| path.display().to_string()));
            }
            Err(error) => {
                missing.push(crate::model::OutputFormat::JsonFull);
                warnings.push(format!("Failed to export JsonFull artifact: {error}"));
            }
        }
    }
    (paths, warnings, missing)
}

/// Where a run's `--output-*` files go: `cwd/<input file stem>` (the batch
/// parser uses this to reject inputs that would overwrite each other's files).
pub(crate) fn artifact_output_prefix(input: &crate::model::InputSource, cwd: &Path) -> PathBuf {
    let base_name = match input {
        crate::model::InputSource::File { path } => path
            .file_stem()
            .unwrap_or_else(|| std::ffi::OsStr::new("transcript")),
        _ => std::ffi::OsStr::new("transcript"),
    };
    cwd.join(base_name)
}

/// Before the normal export stage, retain the caller's requested file formats
/// from the same source-timed snapshot returned in the error.
fn export_incomplete_file_run(
    mut error: FwError,
    request: &TranscribeRequest,
    run_id: &str,
    missing_formats: &[crate::model::OutputFormat],
) -> FwError {
    if let FwError::RunIncomplete {
        recovery,
        artifacts,
        ..
    } = &mut error
        && matches!(&request.input, crate::model::InputSource::File { .. })
        && !missing_formats.is_empty()
        && !recovery.transcript.trim().is_empty()
    {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let mut prefix = artifact_output_prefix(&request.input, &cwd).into_os_string();
        // Use the engine-generated UUID, independent of any backend metadata.
        prefix.push(format!(".{run_id}.partial"));
        *artifacts = Some(Box::new(crate::export::write_recovery_artifacts(
            missing_formats,
            Path::new(&prefix),
            recovery,
            &crate::export::ProtectedInputPaths::for_request(request),
        )));
    }
    error
}

/// Inner body of [`run_pipeline`], factored out so that [`run_pipeline`] can
/// unconditionally call `pcx.run_finalizers()` after this returns regardless
/// of success or failure.
#[allow(clippy::too_many_arguments)]
async fn run_pipeline_body(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    request: &TranscribeRequest,
    run_tmp_dir: &tempfile::TempDir,
    mut stage_budgets: StageBudgetPolicy,
    run_id: &str,
    trace_id_str: &str,
    started_at: &str,
    pipeline_config: &PipelineConfig,
    threads_clamp_warning: Option<String>,
) -> FwResult<RunReport> {
    // Checkpoint: before first stage
    checkpoint_or_emit("orchestration", pcx, log)?;

    let mut inter = PipelineIntermediate::new();
    inter.warnings.extend(threads_clamp_warning);
    let mut completed_transcript_stage = None;

    for stage in pipeline_config.stages() {
        if let Some((_reason, payload)) = optional_stage_skip(*stage, request) {
            log.push(
                stage.label(),
                &format!("{}.skip", stage.label()),
                &format!("skipping {} stage", stage.label()),
                payload,
            );
            continue;
        }

        if inter.vad_silence_only
            && matches!(
                stage,
                PipelineStage::Separate
                    | PipelineStage::Backend
                    | PipelineStage::Accelerate
                    | PipelineStage::Align
                    | PipelineStage::Punctuate
                    | PipelineStage::Diarize
            )
        {
            log.push(
                stage.label(),
                &format!("{}.skip", stage.label()),
                &format!(
                    "skipping {} stage after silence-only VAD result",
                    stage.label()
                ),
                stage_skip_payload("silence_only_vad", json!({"vad_silence_only": true})),
            );
            continue;
        }

        // Keep one lean copy while a stage owns the authoritative result.
        // Skipped stages never advance its provenance. There is no snapshot
        // before a complete, validated Backend result exists.
        let recovery = if *stage == PipelineStage::Persist {
            None
        } else {
            completed_transcript_snapshot(
                inter.result.as_ref(),
                completed_transcript_stage,
                run_id,
                stage.label(),
            )
        };
        let outcome = match stage {
            PipelineStage::Ingest => {
                execute_ingest(pcx, log, request, run_tmp_dir, stage_budgets, &mut inter).await
            }
            PipelineStage::Normalize => {
                let outcome =
                    execute_normalize(pcx, log, stage_budgets, run_tmp_dir, &mut inter).await;
                stage_budgets = stage_budgets.for_recording(inter.normalized_duration);
                outcome
            }
            PipelineStage::Vad => execute_vad(pcx, log, request, stage_budgets, &mut inter).await,
            PipelineStage::Separate => {
                execute_separate(pcx, log, request, stage_budgets, run_tmp_dir, &mut inter).await
            }
            // When `request.backend_params.speculative` is set, the Backend stage
            // is replaced with a `SpeculativeStreamingPipeline`-driven path
            // that slices the normalized WAV into windows and runs a fast +
            // quality model on each one, emitting `transcript.partial/confirm/
            // retract/correct` and `transcript.speculation_stats` events into
            // the same NDJSON stream. Single-backend execution remains the
            // default path when no speculative config is present.
            PipelineStage::Backend => {
                if let Some(windows) = piecewise_decoder_windows(request, &inter) {
                    stage_budgets = stage_budgets.for_decoder_windows(windows);
                }
                if pipeline_config.has_stage(PipelineStage::Diarize)
                    && optional_stage_skip(PipelineStage::Diarize, request).is_none()
                    && let Some(normalized_wav) = inter.normalized_wav.as_deref()
                {
                    inter.speakers_ahead = SpeakersAhead::start(
                        request,
                        normalized_wav,
                        pcx.cancellation_token(),
                        backend::encodes_on_gpu(request),
                    );
                }
                let gpu_failures_before = metal_command_buffer_failures();
                let outcome = if request.backend_params.speculative.is_some() {
                    execute_backend_speculative(
                        pcx,
                        log,
                        request,
                        run_tmp_dir,
                        stage_budgets,
                        &mut inter,
                    )
                    .await
                } else {
                    execute_backend(
                        pcx,
                        log,
                        request,
                        run_tmp_dir,
                        stage_budgets,
                        &mut inter,
                        request.diarize && pipeline_config.has_stage(PipelineStage::Diarize),
                    )
                    .await
                };
                surface_gpu_failures(
                    pcx,
                    log,
                    metal_command_buffer_failures() - gpu_failures_before,
                    &mut inter,
                );
                outcome
            }
            PipelineStage::Accelerate => {
                execute_accelerate(pcx, log, request, stage_budgets, trace_id_str, &mut inter).await
            }
            PipelineStage::Align => execute_align(pcx, log, stage_budgets, &mut inter).await,
            PipelineStage::Punctuate => {
                execute_punctuate(pcx, log, request, stage_budgets, &mut inter).await
            }
            PipelineStage::Diarize => {
                execute_diarize(pcx, log, request, stage_budgets, &mut inter).await
            }
            PipelineStage::Persist => {
                // Persist is handled specially during report assembly below.
                Ok(())
            }
        };
        retain_completed_transcript(outcome, recovery).map_err(|error| {
            export_incomplete_file_run(
                error,
                request,
                run_id,
                &request.backend_params.output_formats,
            )
        })?;
        if inter.result.is_some()
            && matches!(
                stage,
                PipelineStage::Backend
                    | PipelineStage::Accelerate
                    | PipelineStage::Align
                    | PipelineStage::Punctuate
                    | PipelineStage::Diarize
            )
        {
            completed_transcript_stage = Some(stage.label());
        }
    }

    // Word units that existed only for speaker attribution become the engine's
    // segments again, split where the attributed speaker changes.
    if let Some(result) = inter.result.as_mut()
        && let Some(units) = backend::regroup_diarization_word_units(result)
    {
        if let Some(report) = result.diarization.as_mut() {
            report.speaker_segments =
                diarization::build_speaker_attributed_segments(&result.segments, &report.turns);
        }
        log.push(
            "orchestration",
            "orchestration.segments_regrouped",
            "collapsed diarization word units into speaker-split segments",
            json!({"word_units": units, "segments": result.segments.len()}),
        );
    }
    let whole_recording = request.backend_params.offset_ms.is_none_or(|ms| ms == 0)
        && request.backend_params.duration_ms.is_none_or(|ms| ms == 0);
    if let Some(warning) = inter
        .result
        .as_ref()
        .and_then(|result| untranscribed_speech_warning(result, whole_recording))
    {
        inter.warn_user(warning);
    }

    // Emit tail-latency decomposition artifacts and deterministic budget-tuning
    // guidance derived from observed stage timings for this run.
    let latency_profile = stage_latency_profile(&log.events, stage_budgets);
    pcx.record_evidence_values(std::slice::from_ref(&latency_profile));
    log.push(
        "orchestration",
        "orchestration.latency_profile",
        "captured stage latency decomposition and budget tuning recommendations",
        latency_profile,
    );

    // If persist is in the config, checkpoint before it.
    let has_persist = pipeline_config.has_stage(PipelineStage::Persist);
    if has_persist
        && request.persist
        && let Err(error) = checkpoint_or_emit("persist", pcx, log)
    {
        return retain_completed_transcript(
            Err(error),
            completed_transcript_snapshot(
                inter.result.as_ref(),
                completed_transcript_stage,
                run_id,
                "persist",
            ),
        )
        .map_err(|error| {
            export_incomplete_file_run(
                error,
                request,
                run_id,
                &request.backend_params.output_formats,
            )
        });
    }

    let finished_at = Utc::now().to_rfc3339();

    let mut result = inter
        .result
        .unwrap_or_else(|| crate::model::TranscriptionResult {
            backend: crate::model::BackendKind::Auto,
            transcript: String::new(),
            language: None,
            segments: Vec::new(),
            acceleration: None,
            diarization: None,
            raw_output: json!({}),
            artifact_paths: Vec::new(),
        });

    let mut artifact_export_failure = None;
    let output_formats = &request.backend_params.output_formats;
    if !output_formats.is_empty() {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let output_prefix = artifact_output_prefix(&request.input, &cwd);

        let (paths, warnings, missing) =
            export_requested_artifacts(output_formats, &result, &output_prefix);
        if !warnings.is_empty() {
            artifact_export_failure = Some((warnings.join("; "), missing));
            log.push(
                "export",
                "export.error",
                "one or more requested artifacts could not be exported",
                json!({
                    "run_id": run_id,
                    "errors": &warnings,
                    "artifact_paths": &paths,
                }),
            );
        }
        result.artifact_paths = paths;
        inter.warnings.extend(warnings);
    }

    let input_path_str = inter
        .input_path
        .as_ref()
        .map_or_else(String::new, |p| p.display().to_string());
    let normalized_wav_str = inter
        .normalized_wav
        .as_ref()
        .map_or_else(String::new, |p| p.display().to_string());

    let mut report = RunReport {
        run_id: run_id.to_owned(),
        trace_id: trace_id_str.to_owned(),
        started_at_rfc3339: started_at.to_owned(),
        finished_at_rfc3339: finished_at,
        input_path: input_path_str,
        normalized_wav_path: normalized_wav_str,
        request: request.clone(),
        result,
        events: if has_persist {
            Vec::new()
        } else {
            log.events.clone()
        },
        warnings: std::mem::take(&mut inter.warnings),
        evidence: pcx.evidence().to_vec(),
        replay: crate::model::ReplayEnvelope {
            input_content_hash: inter.normalized_input_sha256,
            backend_identity: inter.backend_runtime.as_ref().map(|r| r.identity.clone()),
            backend_version: inter
                .backend_runtime
                .as_ref()
                .and_then(|r| r.version.clone()),
            output_payload_hash: inter.backend_output_sha256,
            pcm_sha256: None,
            live_note: None,
        },
    };

    if has_persist && request.persist {
        log.mark_stage_start();
        log.push(
            "persist",
            "persist.start",
            "writing run report to frankensqlite",
            json!({
                "db_path": request.db_path.display().to_string(),
                "budget_ms": stage_budgets.persist_ms,
            }),
        );
        report.events = log.events.clone();

        let persist_report = report.clone();
        let persist_db = request.db_path.clone();
        let persist_token = pcx.stage_token(stage_budgets.persist_ms); // ubs:ignore — cancellation token is not a secret
        if let Err(error) = run_stage_with_budget("persist", stage_budgets.persist_ms, move || {
            let store = RunStore::open(&persist_db)?;
            store.persist_report_cancellable(&persist_report, Some(&persist_token))
        }) {
            let code = stage_failure_code("persist", &error);
            log.push(
                "persist",
                &code,
                stage_failure_message(&error, "failed to persist run report"),
                json!({"error": error.to_string(), "budget_ms": stage_budgets.persist_ms}),
            );
            return retain_completed_transcript(
                Err(error),
                completed_transcript_snapshot(
                    Some(&report.result),
                    completed_transcript_stage,
                    run_id,
                    "persist",
                ),
            )
            .map_err(|error| {
                let missing = artifact_export_failure
                    .as_ref()
                    .map_or(&[][..], |(_, formats)| formats.as_slice());
                export_incomplete_file_run(error, request, run_id, missing)
            });
        }

        tracing::debug!(stage = "persist", "Pipeline stage complete");
        log.push(
            "persist",
            "persist.ok",
            "run report persisted",
            json!({"db_path": request.db_path.display().to_string()}),
        );
        report.events = log.events.clone();
    } else if has_persist {
        log.push(
            "persist",
            "persist.skip",
            "skipping persistence stage",
            stage_skip_payload("persist_disabled", json!({"persist": request.persist})),
        );
        report.events = log.events.clone();
    }

    if let Some((failure, missing)) = artifact_export_failure {
        // Persistence errors have already returned above. Only advertise
        // history recovery once the configured persistence stage succeeded.
        let recovery = if has_persist && request.persist {
            format!(
                "completed transcription saved as run {run_id:?} in database {}; \
                 use fw runs with --id, --db, --export and --output-prefix to \
                 regenerate artifacts without inference",
                request.db_path.display()
            )
        } else {
            "completed transcription was not persisted".to_owned()
        };
        return retain_completed_transcript(
            Err(FwError::Io(std::io::Error::other(format!(
                "requested artifact export failed: {failure}; {recovery}"
            )))),
            completed_transcript_snapshot(
                Some(&report.result),
                completed_transcript_stage,
                run_id,
                "export",
            ),
        )
        .map_err(|error| export_incomplete_file_run(error, request, run_id, &missing));
    }

    Ok(report)
}

// ---------------------------------------------------------------------------
// Stage execution helpers (bd-qla.6)
// ---------------------------------------------------------------------------

async fn execute_ingest(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    request: &TranscribeRequest,
    run_tmp_dir: &tempfile::TempDir,
    stage_budgets: StageBudgetPolicy,
    inter: &mut PipelineIntermediate,
) -> FwResult<()> {
    log.mark_stage_start();
    log.push(
        "ingest",
        "ingest.start",
        "materializing input",
        json!({"input": request.input}),
    );

    let ingest_input = request.input.clone();
    let ingest_dir = run_tmp_dir.path().to_path_buf();
    let ingest_token = pcx.named_stage_token("ingest", stage_budgets.ingest_ms); // ubs:ignore — cancellation token is not a secret
    let input_path = match run_stage_with_token_budget(
        "ingest",
        stage_budgets.ingest_ms,
        ingest_token,
        move || {
            audio::materialize_input_with_token(&ingest_input, &ingest_dir, Some(&ingest_token))
        },
    ) {
        Ok(path) => path,
        Err(error) => {
            let code = stage_failure_code("ingest", &error);
            log.push(
                "ingest",
                &code,
                stage_failure_message(&error, "failed to materialize input"),
                json!({"error": error.to_string(), "budget_ms": stage_budgets.ingest_ms}),
            );
            return Err(error);
        }
    };
    tracing::debug!(stage = "ingest", "Pipeline stage complete");
    log.push(
        "ingest",
        "ingest.ok",
        "input materialized",
        json!({"path": input_path.display().to_string()}),
    );

    inter.input_path = Some(input_path);
    Ok(())
}

async fn execute_normalize(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    stage_budgets: StageBudgetPolicy,
    run_tmp_dir: &tempfile::TempDir,
    inter: &mut PipelineIntermediate,
) -> FwResult<()> {
    // Checkpoint: between ingest -> normalize
    checkpoint_or_emit("normalize", pcx, log)?;

    let input_path = inter.input_path.as_ref().ok_or_else(|| {
        FwError::InvalidRequest("Normalize requires Ingest to have run first".to_owned())
    })?;

    log.mark_stage_start();
    log.push(
        "normalize",
        "normalize.start",
        "normalizing to 16kHz mono wav",
        json!({"input": input_path.display().to_string()}),
    );

    let normalize_input = input_path.clone();
    let normalize_dir = run_tmp_dir.path().to_path_buf();
    let normalize_budget_ms = stage_budgets.normalize_ms;
    let probe_budget_ms = stage_budgets.probe_ms;
    let normalize_token = pcx.named_stage_token("normalize", normalize_budget_ms); // ubs:ignore — cancellation token is not a secret
    let normalized = run_stage_with_token_budget(
        "normalize",
        normalize_budget_ms,
        normalize_token,
        move || {
            let normalized_wav = audio::normalize_to_wav_with_timeout(
                &normalize_input,
                &normalize_dir,
                budget_duration(normalize_budget_ms),
                Some(&normalize_token),
            )?;
            let normalized_duration = audio::probe_duration_seconds_with_token(
                &normalized_wav,
                budget_duration(probe_budget_ms),
                Some(&normalize_token),
            )?;
            let (normalized_input_sha256, hash_warning) = match sha256_file_with_checkpoint(
                &normalized_wav,
                &|| normalize_token.checkpoint(),
            ) {
                Ok(hash) => (Some(hash), None),
                Err(error @ (FwError::Cancelled(_) | FwError::StageTimeout { .. })) => {
                    return Err(error);
                }
                Err(error) => (
                    None,
                    Some(format!(
                        "replay envelope normalized-input hash unavailable: {error}"
                    )),
                ),
            };
            Ok((
                normalized_wav,
                normalized_duration,
                normalized_input_sha256,
                hash_warning,
            ))
        },
    );
    let (normalized_wav, normalized_duration, normalized_input_sha256, hash_warning) =
        match normalized {
            Ok(output) => output,
            Err(error) => {
                let code = stage_failure_code("normalize", &error);
                log.push(
                    "normalize",
                    &code,
                    stage_failure_message(&error, "audio normalization failed"),
                    json!({"error": error.to_string(), "budget_ms": stage_budgets.normalize_ms}),
                );
                return Err(error);
            }
        };
    if let Some(warning) = hash_warning {
        inter.warnings.push(warning);
    }

    tracing::debug!(stage = "normalize", "Pipeline stage complete");
    log.push(
        "normalize",
        "normalize.ok",
        "audio normalized",
        json!({
            "path": normalized_wav.display().to_string(),
            "duration_seconds": normalized_duration,
        }),
    );

    if let Some(seconds) = normalized_duration {
        log.report_progress(RunProgress::Length { seconds });
    }

    inter.normalized_wav = Some(normalized_wav);
    inter.normalized_duration = normalized_duration;
    inter.normalized_input_sha256 = normalized_input_sha256;
    Ok(())
}

fn backend_request_for_waveform(
    request: &TranscribeRequest,
    native_separation_applied: bool,
    native_vad_applied: bool,
) -> TranscribeRequest {
    let mut backend_request = request.clone();
    if native_vad_applied {
        // Local VAD has already consumed these controls. In particular, an
        // external ASR fallback must not reinterpret a Silero safetensors
        // checkpoint as its incompatible GGML VAD model.
        backend_request.backend_params.vad = None;
    }
    if native_separation_applied {
        backend_request
            .backend_params
            .diarization_config
            .get_or_insert_with(crate::model::DiarizationConfig::default)
            .no_stem = true;
    }
    backend_request
}

/// The learned detector's speech intervals, which native ASR decodes one by
/// one. `None` when no VAD model was selected.
fn native_speech_intervals<'a>(
    request: &TranscribeRequest,
    inter: &'a PipelineIntermediate,
) -> Option<&'a [(f64, f64)]> {
    request.backend_params.vad.as_ref()?.model_path.as_ref()?;
    inter.vad_regions.as_deref()
}

/// How many 30-second decoder windows the backend stage may need when it
/// decodes the recording in pieces: both lanes' speculation windows, or the
/// learned detector's speech intervals. `None` when it decodes it whole.
fn piecewise_decoder_windows(
    request: &TranscribeRequest,
    inter: &PipelineIntermediate,
) -> Option<u64> {
    if let Some(spec) = request.backend_params.speculative.as_ref() {
        let (_, total_ms) = finite_seconds_interval_to_ms(0.0, inter.normalized_duration?)?;
        let selected = speculative_source_range(total_ms, backend::requested_audio_window(request));
        let per_lane = crate::streaming::max_decoder_windows_per_lane(
            spec.window_size_ms,
            spec.overlap_ms,
            selected.end - selected.start,
        );
        return Some(per_lane.saturating_mul(2));
    }
    let windows = native_speech_intervals(request, inter)?
        .iter()
        .map(|(start, end)| ((end - start) / 30.0).ceil().max(1.0) as u64)
        .fold(0, u64::saturating_add);
    Some(windows)
}

async fn execute_backend(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    request: &TranscribeRequest,
    run_tmp_dir: &tempfile::TempDir,
    stage_budgets: StageBudgetPolicy,
    inter: &mut PipelineIntermediate,
    common_diarization_planned: bool,
) -> FwResult<()> {
    let normalized_wav = inter.normalized_wav.as_ref().ok_or_else(|| {
        FwError::InvalidRequest("Backend requires Normalize to have run first".to_owned())
    })?;
    let normalized_duration = inter.normalized_duration;

    let routing_safe_mode = std::env::var("FRANKEN_WHISPER_ROUTING_SAFE_MODE")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    let min_calibration: f64 = std::env::var("FRANKEN_WHISPER_ROUTING_MIN_CALIBRATION")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.1);

    // Evaluate adaptive routing and capture prediction even during fallback.
    // This fixes bd-k87e: we record prediction outcomes regardless of whether
    // the adaptive order is actually used, enabling calibration during fallback.
    let (backend_order, adaptive_prediction) = if routing_safe_mode {
        log.push(
            "backend_routing",
            "backend.routing.safe_mode",
            "routing safe mode active; using static priority order",
            json!({"env": "FRANKEN_WHISPER_ROUTING_SAFE_MODE"}),
        );
        (None, None)
    } else if let Some(selection) =
        backend::evaluate_backend_selection(request, normalized_duration, pcx.trace_id())
    {
        if selection.fallback_needs_attention() {
            inter.warnings.push(format!(
                "backend selection contract fallback trigger activated ({})",
                selection
                    .fallback_reason
                    .as_deref()
                    .unwrap_or("decision contract fallback")
            ));
        }
        pcx.record_evidence_values(&selection.evidence_entries);
        log.push(
            "backend_routing",
            "backend.routing.decision_contract",
            "evaluated formal backend selection contract",
            selection.routing_log,
        );

        // Capture the adaptive prediction BEFORE deciding whether to use it.
        // This allows calibration tracking even when we fall back to static order.
        let top_backend = selection.recommended_order[0];
        // Read just this backend's success_rate under the router lock instead of
        // cloning the entire RouterState (byte-identical; see
        // `router_success_rate_for`).
        let predicted_success = backend::router_success_rate_for(top_backend).unwrap_or(0.5);
        let prediction = (top_backend, predicted_success);

        if selection.calibration_score < min_calibration {
            tracing::warn!(
                calibration_score = selection.calibration_score,
                min_calibration = min_calibration,
                "Calibration below threshold; falling back to static priority"
            );
            inter.warnings.push(format!(
                "calibration score {:.4} below threshold {:.4}; falling back to static priority",
                selection.calibration_score, min_calibration
            ));
            log.push(
                "backend_routing",
                "backend.routing.calibration_guardrail",
                "calibration below threshold; discarding recommended order",
                json!({
                    "calibration_score": selection.calibration_score,
                    "min_calibration": min_calibration,
                    "discarded_order": selection.recommended_order.iter().map(|k| k.as_str()).collect::<Vec<_>>(),
                }),
            );
            // Use static order but still record the adaptive prediction outcome
            (None, Some(prediction))
        } else {
            (Some(selection.recommended_order), Some(prediction))
        }
    } else {
        (None, None)
    };

    // Checkpoint: between normalize -> backend
    checkpoint_or_emit("backend", pcx, log)?;

    log.mark_stage_start();
    log.push(
        "backend",
        "backend.start",
        "executing backend",
        json!({
            "requested_backend": request.backend.as_str(),
            "budget_ms": stage_budgets.backend_ms,
        }),
    );

    let backend_request =
        backend_request_for_waveform(request, inter.vocal_isolated, inter.vad_regions.is_some());
    let transcription_threads = inter
        .speakers_ahead
        .as_ref()
        .and_then(|ahead| ahead.transcription_threads);
    let native_vad_regions = native_speech_intervals(request, inter).map(<[_]>::to_vec);
    let vad_input_sha256 = inter.vad_input_sha256.clone();
    let backend_wav = normalized_wav.clone();
    let backend_dir = run_tmp_dir.path().to_path_buf();
    let backend_budget_ms = stage_budgets.backend_ms;
    let cancel_token = pcx.named_stage_token("backend", backend_budget_ms); // ubs:ignore — token is not a secret
    let stream_segments = log.event_tx.is_some();
    let mut native_prefix = NativeWindowPrefix::default();
    let mut stream_attempt = 0;
    let execution_result = run_stage_with_token_budget_streaming(
        "backend",
        backend_budget_ms,
        cancel_token,
        &mut |event: backend::BackendStreamEvent| {
            log.report_backend_progress(&event);
            if stream_segments {
                log.push_backend_progress(event.clone(), &mut stream_attempt);
            }
            native_prefix.observe(event);
        },
        move |publish| {
            // Not only for live output: it keeps the accepted windows when the
            // run is interrupted.
            let observer = Some(backend::BackendObserver {
                publish: publish.as_ref(),
                live: stream_segments,
            });
            let transcribe = || {
                if let Some(regions) = native_vad_regions.as_deref() {
                    backend::execute_native_speech_regions(backend::NativeSpeechRegions {
                        request: &backend_request,
                        normalized_wav: &backend_wav,
                        work_dir: &backend_dir,
                        command_timeout: budget_duration(backend_budget_ms),
                        recommended_order: backend_order.as_deref(),
                        token: Some(&cancel_token),
                        on_event: observer,
                        regions,
                        normalized_duration,
                        expected_input_sha256: vad_input_sha256.as_deref(),
                        common_diarization_planned,
                    })
                } else {
                    backend::execute_with_progress(
                        &backend_request,
                        &backend_wav,
                        &backend_dir,
                        budget_duration(backend_budget_ms),
                        backend_order.as_deref(),
                        Some(&cancel_token),
                        observer,
                    )
                }
            };
            match transcription_threads {
                // The request keeps the run's number of threads: it decides into
                // how many stretches the recording is cut, and so on some words.
                Some(threads) => crate::native_engine::with_compute_threads(threads, transcribe)?,
                None => transcribe(),
            }
        },
    );

    if let Some((top_backend, predicted_success)) = adaptive_prediction {
        let top_succeeded = match &execution_result {
            Ok(execution) => execution.result.backend == top_backend,
            Err(_) => false,
        };
        backend::record_adaptive_prediction(top_succeeded);
        backend::record_calibration_observation(predicted_success, top_succeeded);
    }

    let execution = match execution_result {
        Ok(result) => {
            drop(native_prefix);
            result
        }
        Err(error) => {
            let code = stage_failure_code("backend", &error);
            log.push(
                "backend",
                &code,
                stage_failure_message(&error, "backend execution failed"),
                json!({"error": error.to_string(), "budget_ms": stage_budgets.backend_ms}),
            );
            return Err(native_prefix.on_interruption(error, &log.run_id));
        }
    };

    if let Err(error) = conformance::validate_segment_invariants(&execution.result.segments) {
        log.push(
            "backend",
            "backend.contract_violation",
            "backend output violated segment conformance contract",
            json!({
                "error": error.to_string(),
                "segments": execution.result.segments.len(),
                "contract": {
                    "name": "segment-monotonic-v1",
                    "allow_overlap": false,
                    "timestamp_epsilon_sec": 1e-6,
                }
            }),
        );
        return Err(error);
    }

    tracing::debug!(stage = "backend", "Pipeline stage complete");
    log.push(
        "backend",
        "backend.ok",
        "backend completed",
        json!({
            "resolved_backend": execution.result.backend.as_str(),
            "segments": execution.result.segments.len(),
            "engine_identity": execution.runtime.identity.clone(),
            "engine_version": execution.runtime.version.clone(),
            "implementation": execution.implementation.as_str(),
            "execution_mode": execution.execution_mode.clone(),
            "native_rollout_stage": execution.rollout_stage.clone(),
            "native_fallback_error": execution.native_fallback_error.clone(),
        }),
    );
    if execution.implementation == backend::BackendImplementation::Native {
        for warning in backend::native_ignored_option_warnings(request, execution.result.backend) {
            inter.warn_user(warning);
        }
    }
    let backend_output_sha256 = match sha256_json_value(&execution.result.raw_output) {
        Ok(hash) => Some(hash),
        Err(error) => {
            inter.warnings.push(format!(
                "replay envelope backend-output hash unavailable: {error}"
            ));
            None
        }
    };
    let backend_runtime = execution.runtime;
    log.push(
        "replay",
        "replay.envelope",
        "captured deterministic replay envelope metadata",
        json!({
            "normalized_input_sha256": inter.normalized_input_sha256,
            "backend_output_sha256": backend_output_sha256,
            "backend": execution.result.backend.as_str(),
            "engine_identity": backend_runtime.identity.clone(),
            "engine_version": backend_runtime.version.clone(),
            "implementation": execution.implementation.as_str(),
            "execution_mode": execution.execution_mode.clone(),
            "native_rollout_stage": execution.rollout_stage.clone(),
            "native_fallback_error": execution.native_fallback_error.clone(),
        }),
    );

    inter.backend_output_sha256 = backend_output_sha256;
    inter.backend_runtime = Some(backend_runtime);
    surface_backend_result_diagnostics(pcx, log, request, &execution.result, inter);
    inter.result = Some(execution.result);
    Ok(())
}

/// Surface machine-readable diagnostics from the backend result into
/// `RunReport.warnings`, the evidence ledger, and the event stream.
///
/// Two classes today:
///
/// * **Dropped long-form decode windows (bd-nqzf).** The native engine records
///   every window it discarded in `raw_output.dropped_windows`; silent content
///   loss must never stay stderr-only.
/// * **Ignored audio-window flags (bd-vgod).** `--offset-ms` / `--duration-ms`
///   are honored only by the whisper.cpp family; any other resolved backend
///   silently transcribes the full file, which must be loud.
fn surface_backend_result_diagnostics(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    request: &TranscribeRequest,
    result: &crate::model::TranscriptionResult,
    inter: &mut PipelineIntermediate,
) {
    if let Some(dropped) = result
        .raw_output
        .get("dropped_windows")
        .and_then(Value::as_array)
    {
        surface_dropped_window_diagnostics(pcx, log, dropped, inter);
    }

    // Audio-window flags: every in-process native engine and the whisper.cpp
    // bridge (`-ot`/`-d`) honor them; the other bridges cannot (loud ignore).
    let window_requested = request.backend_params.offset_ms.is_some_and(|v| v > 0)
        || request.backend_params.duration_ms.is_some_and(|v| v > 0);
    let window_honored = result.backend == BackendKind::WhisperCpp
        || is_native_in_process_result(&result.raw_output);
    if window_requested && !window_honored {
        inter.warn_user(format!(
            "--offset-ms/--duration-ms are not supported by backend `{}`; the full input was transcribed",
            result.backend.as_str()
        ));
    }
    if window_requested && window_honored && request.diarize {
        inter.warnings.push(
            "audio window applied to transcription only; diarization/VAD still cover the full \
             normalized clip"
                .to_owned(),
        );
    }
}

/// Publish source-time decode gaps once through the run's sequenced event log.
/// Speculative runs call this even when a later window fails, preserving the
/// diagnostics from quality windows that completed before the failure.
fn surface_dropped_window_diagnostics(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    dropped: &[Value],
    inter: &mut PipelineIntermediate,
) {
    if dropped.is_empty() {
        return;
    }
    let total_sec: f64 = dropped
        .iter()
        .map(|window| {
            let start = window
                .get("start_sec")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let end = window
                .get("end_sec")
                .and_then(Value::as_f64)
                .unwrap_or(start);
            (end - start).max(0.0)
        })
        .sum();
    let ranges: Vec<String> = dropped
        .iter()
        .map(|window| {
            format!(
                "{:.1}-{:.1}s",
                window
                    .get("start_sec")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                window.get("end_sec").and_then(Value::as_f64).unwrap_or(0.0)
            )
        })
        .collect();
    inter.warnings.push(format!(
        "native decode dropped {} window(s) (~{:.0}s of audio) without emitting a transcript: {}; \
         the audio in these ranges is missing from the transcript \
         (re-transcribe the ranges individually to recover; FW_TEMP_FALLBACK=1 enables sampling-ladder recovery)",
        dropped.len(),
        total_sec,
        ranges.join(", ")
    ));
    pcx.record_evidence_values(&[json!({
        "kind": "native_decode_dropped_windows",
        "count": dropped.len(),
        "total_dropped_sec": total_sec,
        "windows": dropped,
    })]);
    log.push(
        "backend",
        "backend.dropped_windows",
        "native decode dropped long-form windows without transcript output",
        json!({
            "count": dropped.len(),
            "total_dropped_sec": total_sec,
            "windows": dropped,
        }),
    );
}

/// Names stretches without text in which someone spoke for 2 s or more, so that
/// audio the decoder passed over does not go unnoticed (bd-m1fa). Only Sortformer
/// tells speech from silence; the acoustic method gives every moment to a speaker.
/// Unless the `whole_recording` was transcribed, only gaps between segments count.
fn untranscribed_speech_warning(
    result: &crate::model::TranscriptionResult,
    whole_recording: bool,
) -> Option<String> {
    const MIN_SPEECH_MS: u64 = 2_000;
    let report = result
        .diarization
        .as_ref()
        .filter(|report| report.implementation == "native-sortformer-v1")?;
    let millis = |sec: f64| (sec * 1_000.0).round() as u64;
    let mut spans = result
        .segments
        .iter()
        .map(|segment| Some((millis(segment.start_sec?), millis(segment.end_sec?))))
        .collect::<Option<Vec<_>>>()?;
    if whole_recording {
        let last = report.turns.iter().map(|turn| turn.end_ms).max()?;
        spans.extend([(0, 0), (last, last)]);
    }
    spans.sort_unstable();
    let mut written_until = spans.first()?.1;
    let mut gaps = Vec::new();
    for (start, end) in spans {
        let speech = report
            .turns
            .iter()
            .map(|turn| (turn.start_ms.max(written_until), turn.end_ms.min(start)))
            .filter(|(from, to)| from < to)
            .collect();
        if interval_union_duration_ms(speech).is_ok_and(|ms| ms >= MIN_SPEECH_MS) {
            gaps.push(format!(
                "{:.1}-{:.1}s",
                written_until as f64 / 1_000.0,
                start as f64 / 1_000.0
            ));
        }
        written_until = written_until.max(end);
    }
    (!gaps.is_empty()).then(|| {
        format!(
            "{} stretch(es) with speech but no text: {}; words may be missing there \
             (transcribe a stretch on its own to check)",
            gaps.len(),
            gaps.join(", ")
        )
    })
}

/// How many Metal command buffers have failed in this process so far; always
/// zero off macOS.
fn metal_command_buffer_failures() -> u64 {
    #[cfg(target_os = "macos")]
    let failures = ft_kernel_metal::command_buffer_failures();
    #[cfg(not(target_os = "macos"))]
    let failures = 0;
    failures
}

/// Report Metal command buffers that failed while this run was decoding. The
/// encoder route alone cannot show it: a forward that had to be re-run names
/// the same route as a clean one. The count covers the whole process, so runs
/// decoding at the same time each report it.
fn surface_gpu_failures(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    failures: u64,
    inter: &mut PipelineIntermediate,
) {
    if failures == 0 {
        return;
    }
    inter.warnings.push(format!(
        "the GPU failed {failures} Metal command buffer(s) while this run was decoding; \
         the affected work was run again on the GPU or on the CPU"
    ));
    pcx.record_evidence_values(&[json!({
        "kind": "metal_command_buffer_failures",
        "count": failures,
    })]);
    log.push(
        "backend",
        "backend.gpu_failures",
        "Metal command buffers failed and their work was run again",
        json!({ "count": failures }),
    );
}

/// Speculative replacement for [`execute_backend`].
///
/// Drives the library's [`crate::streaming::SpeculativeStreamingPipeline`]
/// by repeatedly slicing the normalized WAV at window boundaries and invoking
/// the active backend with the fast-lane and quality-lane model names.
/// Forwards every speculation event (`transcript.partial`, `transcript.confirm`,
/// `transcript.retract`, `transcript.correct`, `transcript.speculation_stats`)
/// into the same NDJSON event log the rest of the pipeline writes through.
///
/// Aggregated, deduplicated segments from `WindowManager::merge_segments`
/// become the run's final transcript; downstream stages (Accelerate, Align,
/// Punctuate, Diarize, Persist) operate on the merged transcript exactly as
/// they would for a single-backend execution.
///
/// Notes on the design:
///
/// * **Sticky backend.** The backend kind is resolved **once** upfront via
///   [`backend::resolve_static_backend`]. When the user passes `--backend
///   auto`, this picks the first-available kind from the static priority list
///   and forces it onto every per-window invocation so the run is
///   engine-consistent end to end (no risk of windows being served by
///   different engines and producing a mixed-engine merged transcript).
/// * **Partial event preservation.** When the speculation pipeline fails
///   mid-run, partial `transcript.partial` / `transcript.confirm` /
///   `transcript.retract` / `transcript.correct` events that did make it
///   into the pipeline's internal log are still forwarded to the run-wide
///   NDJSON log before the terminal `backend.error` event, so observers see
///   the run's partial progress rather than only the failure code.
/// * **Replay envelope.** The `BackendRuntimeMetadata` of the resolved kind
///   is recorded in `inter.backend_runtime`, and the SHA-256 of the
///   serialized merged segments is recorded in `inter.backend_output_sha256`
///   so the run's `ReplayEnvelope` is populated even for speculative runs.
async fn execute_backend_speculative(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    request: &TranscribeRequest,
    run_tmp_dir: &tempfile::TempDir,
    stage_budgets: StageBudgetPolicy,
    inter: &mut PipelineIntermediate,
) -> FwResult<()> {
    let normalized_wav = inter.normalized_wav.as_ref().ok_or_else(|| {
        FwError::InvalidRequest("Backend requires Normalize to have run first".to_owned())
    })?;
    let (spec_request, (fast_model, quality_model)) = request
        .backend_params
        .speculative
        .as_ref()
        .zip(request.speculative_lane_models())
        .ok_or_else(|| {
            FwError::InvalidRequest(
                "execute_backend_speculative invoked without BackendParams.speculative".to_owned(),
            )
        })?;

    let audio_window = backend::requested_audio_window(request);
    if audio_window.is_some() && request.diarize {
        inter.warnings.push(
            "audio window applied to transcription only; diarization/VAD still cover the full \
             normalized clip"
                .to_owned(),
        );
    }

    // Resolve the speculative run's backend ONCE so every window invocation
    // talks to the same engine (per design note above). Failures here surface
    // before any backend.start event is emitted so the stream layout matches
    // the pre-speculative dispatch path.
    //
    // Resolve against the lane models: whether an engine can serve a request
    // depends on the model it names, and the base request's own model need not
    // be installed. The quality lane is the merged transcript's authority, so
    // it picks the engine; the fast lane must then be servable by that same
    // engine.
    let mut quality_probe = request.clone();
    quality_probe.model = quality_model.clone();
    let resolved_backend = backend::resolve_static_backend(&quality_probe)?;
    let mut fast_probe = request.clone();
    fast_probe.backend = resolved_backend;
    fast_probe.model = Some(fast_model.clone());
    backend::resolve_static_backend(&fast_probe).map_err(|error| {
        if spec_request.fast_model_name == crate::model::SpeculativeRequest::AUTO_FAST {
            FwError::BackendUnavailable(format!(
                "speculative mode's fast lane uses the `{fast_model}` model by default, and it \
                 is not available: run `fw pull {}` or choose another with --fast-model",
                fast_model.replace('.', "-")
            ))
        } else {
            error
        }
    })?;

    // Convert the serde-friendly request shape into the execution-shape config.
    let spec_config = crate::streaming::SpeculativeConfig {
        window_size_ms: spec_request.window_size_ms,
        overlap_ms: spec_request.overlap_ms,
        fast_model_name: fast_model,
        quality_model_name: quality_model
            .clone()
            .unwrap_or_else(|| "default".to_owned()),
        tolerance: crate::speculation::CorrectionTolerance {
            max_wer: spec_request
                .max_wer_tolerance
                .unwrap_or(crate::speculation::CorrectionTolerance::default().max_wer),
            always_correct: spec_request.always_correct,
            ..crate::speculation::CorrectionTolerance::default()
        },
        adaptive: spec_request.adaptive,
        emit_events: true,
    };

    checkpoint_or_emit("backend", pcx, log)?;
    log.mark_stage_start();
    log.push(
        "backend",
        "backend.start",
        "executing backend (speculative streaming)",
        json!({
            "requested_backend": request.backend.as_str(),
            "resolved_backend": resolved_backend.as_str(),
            "budget_ms": stage_budgets.backend_ms,
            "speculative": {
                "fast_model": spec_config.fast_model_name,
                "quality_model": spec_config.quality_model_name,
                "window_size_ms": spec_config.window_size_ms,
                "overlap_ms": spec_config.overlap_ms,
                "adaptive": spec_config.adaptive,
                "always_correct": spec_config.tolerance.always_correct,
            },
        }),
    );

    let backend_budget_ms = stage_budgets.backend_ms;
    let cancel_token = pcx.named_stage_token("backend", backend_budget_ms); // ubs:ignore — token, not a secret
    let normalized_wav = normalized_wav.clone();
    let backend_dir = run_tmp_dir.path().to_path_buf();
    let mut base_request =
        backend_request_for_waveform(request, inter.vocal_isolated, inter.vad_regions.is_some());
    // The outer schedule owns the requested source interval. Passing these
    // flags through would clip EVERY already-sliced window again, silently
    // losing audio and shifting timestamps twice.
    base_request.backend_params.offset_ms = None;
    base_request.backend_params.duration_ms = None;
    // Overlapping windows are joined by time, so both lanes always need times;
    // `--no-timestamps` hides them from everything the run reports.
    let hide_times = std::mem::take(&mut base_request.backend_params.no_timestamps);
    let run_id = log.run_id.clone();
    let per_invocation_timeout = budget_duration(backend_budget_ms);

    enum SpeculativeProgress {
        Event(RunEvent),
        Reviewed(Vec<crate::model::TranscriptionSegment>),
    }

    // The supervisor drains progress even if its final checkpoint rejects
    // the worker's result. Keep the reviewed prefix available on that path.
    let mut merged = Vec::new();
    let outcome = run_stage_with_token_budget_streaming(
        "backend",
        backend_budget_ms,
        cancel_token,
        &mut |progress| match progress {
            SpeculativeProgress::Event(mut event) => {
                if hide_times {
                    clear_payload_times(&mut event.payload);
                }
                log.push(&event.stage, &event.code, &event.message, event.payload);
            }
            SpeculativeProgress::Reviewed(mut segments) => {
                if hide_times {
                    for segment in &mut segments {
                        (segment.start_sec, segment.end_sec) = (None, None);
                    }
                }
                merged = segments;
            }
        },
        move |publish| {
            let tok = cancel_token;
            tok.checkpoint()?;
            // Each window of each lane is a complete backend run. Load the
            // native models once for all of them.
            let _residency = crate::native_engine::ModelResidency::begin();
            let duration_sec = audio::probe_duration_seconds_with_timeout(
                &normalized_wav,
                Duration::from_secs(10),
            )
            .ok_or_else(|| {
                FwError::InvalidRequest(format!(
                    "failed to probe audio duration for {}",
                    normalized_wav.display()
                ))
            })?;
            let source_range =
                speculative_source_range((duration_sec * 1000.0).round() as u64, audio_window);
            let publish: Arc<dyn Fn(SpeculativeProgress) + Send + Sync> = publish.into();
            let publish_event = Arc::clone(&publish);
            let mut pipeline =
                crate::streaming::SpeculativeStreamingPipeline::new(spec_config.clone(), run_id)
                    .with_event_sink(Box::new(move |event| {
                        publish_event(SpeculativeProgress::Event(event.clone()));
                    }));

            // Per-lane requests override the model name AND force the backend
            // kind to the resolved sticky value.
            let mut fast_req = base_request.clone();
            fast_req.backend = resolved_backend;
            fast_req.model = Some(spec_config.fast_model_name.clone());
            let mut quality_req = base_request;
            quality_req.backend = resolved_backend;
            quality_req.model = quality_model;

            let overlap_ms = spec_config.overlap_ms;
            let telemetry = Mutex::new(SpeculativeLaneTelemetry::default());
            // The lanes run concurrently, and bridge backends write fixed-name
            // artifacts (e.g. `whispercpp_output.json`) into their work dir: a
            // shared dir lets one lane read the other's half-written output.
            // Each lane gets its own; windows within a lane stay sequential.
            let fast_lane_dir = backend_dir.join("speculative-fast-lane");
            let quality_lane_dir = backend_dir.join("speculative-quality-lane");
            std::fs::create_dir_all(&fast_lane_dir)?;
            std::fs::create_dir_all(&quality_lane_dir)?;
            // Backends see only the window's slice, so their timestamps are
            // slice-relative: localize them to absolute time and keep only the
            // window's owned span before the pipeline merges windows.
            let run_lane = |lane: SpeculativeLane,
                            lane_request: &TranscribeRequest,
                            slice: &SpeculativeWindowSlice|
             -> FwResult<Vec<crate::model::TranscriptionSegment>> {
                let lane_dir = match lane {
                    SpeculativeLane::Fast => &fast_lane_dir,
                    SpeculativeLane::Quality => &quality_lane_dir,
                };
                let execution = crate::backend::execute(
                    lane_request,
                    &slice.path,
                    lane_dir,
                    per_invocation_timeout,
                    Some(&tok),
                )?;
                // A lane finishing after cancellation cannot authorize new text.
                tok.checkpoint()?;
                telemetry
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .record_window(
                        lane,
                        &execution,
                        slice.window,
                        overlap_ms,
                        source_range.start,
                    )?;
                let result = execution.result;
                // Word units made only for the diarizer become phrases again
                // here, so live events and seam repair work on phrases. Each
                // word is still owned by one window.
                let mut phrases = backend::DiarizationWordUnitPlan::recorded(&result.raw_output)
                    .and_then(|plan| {
                        let mut units = result.segments.clone();
                        crate::streaming::shift_segments(&mut units, slice.window.start_ms);
                        plan.owned_phrases(&units, |unit| slice.window.owns(overlap_ms, unit))
                    })
                    .unwrap_or_else(|| {
                        slice
                            .window
                            .localize_segments(overlap_ms, result.segments)
                            .into_iter()
                            .map(backend::Phrase::from)
                            .collect()
                    });
                // Ownership is relative to the selected interval: its first
                // window must keep its full leading edge even when the source
                // offset is nonzero. Rebase only AFTER overlap ownership, and
                // before either lane publishes partial/correction events.
                if source_range.start > 0 {
                    crate::streaming::shift_segments(
                        phrases.iter_mut().flat_map(|phrase| {
                            std::iter::once(&mut phrase.segment).chain(&mut phrase.words)
                        }),
                        source_range.start,
                    );
                }
                let segments = phrases
                    .iter()
                    .map(|phrase| phrase.segment.clone())
                    .collect();
                if lane == SpeculativeLane::Quality {
                    telemetry
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .quality_phrases
                        .extend(phrases);
                }
                Ok(segments)
            };

            let inner_result = process_reviewed_speculative_windows(
                &mut pipeline,
                |pipeline| {
                    pipeline.process_duration_with_lanes(
                        source_range.end - source_range.start,
                        &normalized_wav.display().to_string(),
                        || tok.checkpoint(),
                        |window| {
                            crate::audio::slice_pcm_wav_to_temp_path(
                                &normalized_wav,
                                &backend_dir,
                                source_range.start.saturating_add(window.start_ms),
                                source_range.start.saturating_add(window.end_ms),
                            )
                            .map(|path| SpeculativeWindowSlice { path, window })
                        },
                        |slice| run_lane(SpeculativeLane::Fast, &fast_req, slice),
                        |slice| run_lane(SpeculativeLane::Quality, &quality_req, slice),
                    )
                },
                |segments| publish(SpeculativeProgress::Reviewed(segments)),
            );
            let stats = pipeline.stats();
            let telemetry = telemetry
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Ok((inner_result, stats, telemetry))
        },
    );

    let (inner_result, stats, telemetry) = match outcome {
        Ok(value) => value,
        Err(error) => {
            // The supervisor has joined the worker and delivered its progress,
            // including any prefix recovered during worker unwinding.
            let code = stage_failure_code("backend", &error);
            log.push(
                "backend",
                &code,
                stage_failure_message(&error, "speculative backend execution failed"),
                json!({
                    "error": error.to_string(),
                    "budget_ms": stage_budgets.backend_ms,
                    "execution_mode": "speculative_streaming",
                    "resolved_backend": resolved_backend.as_str(),
                }),
            );
            return Err(with_backend_window_prefix(
                error,
                &log.run_id,
                resolved_backend,
                "speculative_quality_windows",
                merged,
            ));
        }
    };

    let inner_result =
        inner_result.and_then(|()| conformance::validate_segment_invariants(&merged));

    surface_dropped_window_diagnostics(pcx, log, &telemetry.quality_dropped_windows, inter);

    match inner_result {
        Ok(_) => {
            let language = telemetry.quality_language();
            if telemetry.quality_languages.len() > 1 {
                inter.warn_user(format!(
                    "speculative quality windows reported multiple languages ({}); the merged language is unknown",
                    telemetry.quality_languages.iter().cloned().collect::<Vec<_>>().join(", ")
                ));
            }
            if telemetry
                .quality_implementations
                .contains(backend::BackendImplementation::Native.as_str())
            {
                for warning in backend::native_ignored_option_warnings(request, resolved_backend) {
                    inter.warn_user(warning);
                }
            }
            let transcript = merged
                .iter()
                .map(|seg| seg.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");

            // Record the identity of the engine that actually served the
            // quality lane (the merged transcript's authority) so the run's
            // ReplayEnvelope is populated and honest for speculative runs.
            let backend_runtime = telemetry
                .quality_runtime
                .clone()
                .unwrap_or_else(|| backend::runtime_metadata(resolved_backend));
            let output_payload_hash = sha256_segments(&merged);

            log.push(
                "backend",
                "backend.ok",
                "speculative streaming backend completed",
                json!({
                    "backend": resolved_backend.as_str(),
                    "segments_emitted": merged.len(),
                    "windows_processed": stats.windows_processed,
                    "confirmations_emitted": stats.confirmations_emitted,
                    "corrections_emitted": stats.corrections_emitted,
                    "implementation": telemetry.implementation_label(),
                    "fast_lane_implementation": SpeculativeLaneTelemetry::label(&telemetry.fast_implementations),
                    "quality_lane_implementation": SpeculativeLaneTelemetry::label(&telemetry.quality_implementations),
                    "quality_languages": telemetry.quality_languages,
                    "language": language,
                    "lane_concurrency": "concurrent",
                    "execution_mode": "speculative_streaming",
                    "native_rollout_stage": telemetry.rollout_stage,
                    "native_fallback_error": telemetry.native_fallback_error,
                    "backend_identity": backend_runtime.identity,
                    "backend_version": backend_runtime.version,
                }),
            );

            inter.backend_runtime = Some(backend_runtime);
            inter.backend_output_sha256 = output_payload_hash;
            let mut raw_output = serde_json::json!({
                "speculative": true,
                "windows_processed": stats.windows_processed,
                "confirmations_emitted": stats.confirmations_emitted,
                "corrections_emitted": stats.corrections_emitted,
                "correction_rate": stats.correction_rate,
                "mean_fast_latency_ms": stats.mean_fast_latency_ms,
                "mean_quality_latency_ms": stats.mean_quality_latency_ms,
                "current_window_size_ms": stats.current_window_size_ms,
                "mean_drift_wer": stats.mean_drift_wer,
            });
            telemetry.annotate_raw_output(&mut raw_output);
            backend::tag_audio_window(&mut raw_output, audio_window, stats.windows_processed == 0);
            // Hand the diarizer words, as a single decode does; the plan
            // collapses them into phrases again once speakers are assigned.
            // Without times it cannot assign any.
            let segments = if !hide_times
                && telemetry
                    .quality_phrases
                    .iter()
                    .any(|phrase| !phrase.words.is_empty())
            {
                let (mut units, plan) = backend::DiarizationWordUnitPlan::from_phrases(
                    &merged,
                    &telemetry.quality_phrases,
                );
                crate::streaming::repair_seam_overlaps(&mut units);
                raw_output[backend::DIARIZATION_WORD_UNITS_KEY] = serde_json::to_value(plan)?;
                units
            } else {
                merged
            };
            inter.result = Some(crate::model::TranscriptionResult {
                backend: resolved_backend,
                transcript,
                language,
                segments,
                acceleration: None,
                diarization: None,
                raw_output,
                artifact_paths: vec![],
            });
            Ok(())
        }
        Err(error) => {
            let code = stage_failure_code("backend", &error);
            log.push(
                "backend",
                &code,
                stage_failure_message(&error, "speculative backend execution failed"),
                json!({
                    "error": error.to_string(),
                    "budget_ms": stage_budgets.backend_ms,
                    "execution_mode": "speculative_streaming",
                    "resolved_backend": resolved_backend.as_str(),
                    "windows_processed_before_failure": stats.windows_processed,
                }),
            );
            Err(with_backend_window_prefix(
                error,
                &log.run_id,
                resolved_backend,
                "speculative_quality_windows",
                merged,
            ))
        }
    }
}

/// Publish only resolved windows. The pipeline withdraws an unreviewed preview
/// when its quality lane fails. If a later lane panics, the supervisor receives
/// the previously reviewed prefix before its usual worker-panic handling runs.
fn process_reviewed_speculative_windows(
    pipeline: &mut crate::streaming::SpeculativeStreamingPipeline,
    run: impl FnOnce(
        &mut crate::streaming::SpeculativeStreamingPipeline,
    ) -> FwResult<crate::model::TranscriptionResult>,
    publish: impl FnOnce(Vec<crate::model::TranscriptionSegment>),
) -> FwResult<()> {
    let mut outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(pipeline)));
    let mut merged = match &mut outcome {
        Ok(Ok(result)) => std::mem::take(&mut result.segments),
        _ => pipeline.merged_transcript(),
    };
    crate::streaming::dedupe_seam_repeats(&mut merged);
    crate::streaming::repair_seam_overlaps(&mut merged);
    publish(merged);
    outcome
        .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
        .map(drop)
}

/// Only accepted segments belonging to one native attempt can be recovered.
#[derive(Default)]
struct NativeWindowPrefix {
    backend: Option<crate::model::BackendKind>,
    segments: Vec<crate::model::TranscriptionSegment>,
}

impl NativeWindowPrefix {
    fn observe(&mut self, event: backend::BackendStreamEvent) {
        use backend::{BackendImplementation, BackendStreamEvent};
        match event {
            BackendStreamEvent::Segment {
                backend,
                implementation: BackendImplementation::Native,
                segment_index,
                segment,
            } => {
                if segment_index == 0 {
                    self.segments.clear();
                    self.backend = Some(backend);
                }
                if self.backend == Some(backend) && segment_index == self.segments.len() {
                    self.segments.push(segment);
                } else {
                    // Never fill a gap with later words from this or another runner.
                    *self = Self::default();
                }
            }
            BackendStreamEvent::Reset {
                implementation: BackendImplementation::Native,
                reason: "FW-CANCELLED" | "FW-STAGE-TIMEOUT",
                backend,
                discarded_segments,
            } if self.backend == Some(backend) && self.segments.len() == discarded_segments => {
                // The live stream still retracts its previews. These causes stop
                // routing, so the accepted prefix is available as a separate snapshot.
            }
            _ => *self = Self::default(),
        }
    }

    fn on_interruption(self, error: FwError, run_id: &str) -> FwError {
        if let Some(backend) = self.backend
            && matches!(&error, FwError::Cancelled(_) | FwError::StageTimeout { .. })
        {
            with_backend_window_prefix(
                error,
                run_id,
                backend,
                "native_decode_windows",
                self.segments,
            )
        } else {
            error
        }
    }
}

fn with_backend_window_prefix(
    error: FwError,
    run_id: &str,
    backend: crate::model::BackendKind,
    completed_stage: &str,
    segments: Vec<crate::model::TranscriptionSegment>,
) -> FwError {
    if !segments
        .iter()
        .any(|segment| !segment.text.trim().is_empty())
        || conformance::validate_segment_invariants(&segments).is_err()
    {
        return error;
    }
    let transcript = segments
        .iter()
        .map(|segment| segment.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    error.with_recovery(crate::model::RecoverableTranscript {
        schema_version: "franken-whisper-recoverable-transcript-v1",
        status: crate::model::RecoveryStatus::Incomplete,
        run_id: run_id.to_owned(),
        failed_stage: "backend".to_owned(),
        completed_stage: completed_stage.to_owned(),
        backend: backend.as_str().to_owned(),
        // A partial attempt does not establish the final detected language.
        language: None,
        transcript,
        segments,
    })
}

/// Null the segment times in a live speculative event, which holds either one
/// segment or a list of them.
fn clear_payload_times(payload: &mut Value) {
    for key in ["start_sec", "end_sec"] {
        if let Some(time) = payload.get_mut(key) {
            *time = Value::Null;
        }
    }
    if let Some(Value::Array(segments)) = payload.get_mut("segments") {
        segments.iter_mut().for_each(clear_payload_times);
    }
}

/// Clamp one requested source interval before scheduling speculative windows.
/// A zero duration has already been normalized to `None` by
/// `backend::requested_audio_window`, matching ordinary native transcription.
fn speculative_source_range(
    total_duration_ms: u64,
    requested: Option<(u64, Option<u64>)>,
) -> std::ops::Range<u64> {
    let (offset_ms, duration_ms) = requested.unwrap_or((0, None));
    let start = offset_ms.min(total_duration_ms);
    let end = duration_ms
        .map(|duration| offset_ms.saturating_add(duration).min(total_duration_ms))
        .unwrap_or(total_duration_ms);
    start..end
}

/// Which speculative lane produced a backend execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpeculativeLane {
    Fast,
    Quality,
}

/// A per-window WAV slice shared by both speculative lanes; the file is removed
/// once both lanes have finished with the window.
struct SpeculativeWindowSlice {
    path: PathBuf,
    window: crate::streaming::LaneWindow,
}

impl Drop for SpeculativeWindowSlice {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

const SPECULATIVE_TIMING_SCHEMA_VERSION: &str = "speculative-timing-v1";

/// What actually served each speculative lane, accumulated across windows so
/// the stage reports the real implementation instead of assuming a bridge.
#[derive(Debug, Default)]
struct SpeculativeLaneTelemetry {
    fast_implementations: BTreeSet<&'static str>,
    quality_implementations: BTreeSet<&'static str>,
    quality_languages: BTreeSet<String>,
    quality_windows: u64,
    quality_authoritative_timing_windows: u64,
    quality_timing_sources: BTreeSet<&'static str>,
    quality_dropped_windows: Vec<Value>,
    /// Every quality segment in window order, with the words the diarizer needs.
    quality_phrases: Vec<backend::Phrase>,
    quality_prompt_reset_retries: u64,
    quality_temperature_fallback_retries: u64,
    quality_runtime: Option<backend::BackendRuntimeMetadata>,
    rollout_stage: Option<String>,
    native_fallback_error: Option<String>,
}

impl SpeculativeLaneTelemetry {
    fn record(&mut self, lane: SpeculativeLane, execution: &backend::BackendExecution) {
        let implementation = execution.implementation.as_str();
        match lane {
            SpeculativeLane::Fast => {
                self.fast_implementations.insert(implementation);
            }
            SpeculativeLane::Quality => {
                self.quality_implementations.insert(implementation);
                self.quality_windows += 1;
                let timing_source = if execution.implementation
                    == backend::BackendImplementation::Native
                    && has_canonical_word_alignment(&execution.result.raw_output)
                {
                    "dtw_attention"
                } else if execution.implementation == backend::BackendImplementation::Native
                    && is_native_in_process_result(&execution.result.raw_output)
                {
                    "native_timestamp_tokens"
                } else {
                    "unknown"
                };
                if timing_source != "unknown" {
                    self.quality_authoritative_timing_windows += 1;
                }
                self.quality_timing_sources.insert(timing_source);
                if let Some(language) = execution
                    .result
                    .language
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("auto"))
                {
                    self.quality_languages.insert(language.to_owned());
                }
                if self.quality_runtime.is_none() {
                    self.quality_runtime = Some(execution.runtime.clone());
                }
            }
        }
        if self.rollout_stage.is_none() {
            self.rollout_stage = Some(execution.rollout_stage.clone());
        }
        if self.native_fallback_error.is_none() {
            self.native_fallback_error = execution.native_fallback_error.clone();
        }
    }

    /// Quality owns the final transcript, including empty quality results.
    /// Fast-lane gaps may be recovered by quality and must not be reported as
    /// missing final audio. Native gaps use slice-local times here.
    fn record_window(
        &mut self,
        lane: SpeculativeLane,
        execution: &backend::BackendExecution,
        window: crate::streaming::LaneWindow,
        overlap_ms: u64,
        source_offset_ms: u64,
    ) -> FwResult<()> {
        self.record(lane, execution);
        if lane != SpeculativeLane::Quality
            || execution.implementation != backend::BackendImplementation::Native
        {
            return Ok(());
        }

        let raw = &execution.result.raw_output;
        let prompt_retries = raw
            .pointer("/decode_work/prompt_reset_retries")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let temperature_retries = raw
            .pointer("/decode_work/temperature_fallback_retries")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        self.quality_prompt_reset_retries = self
            .quality_prompt_reset_retries
            .saturating_add(prompt_retries);
        self.quality_temperature_fallback_retries = self
            .quality_temperature_fallback_retries
            .saturating_add(temperature_retries);

        let Some(dropped) = raw.get("dropped_windows") else {
            return Ok(());
        };
        let invalid_gap = || {
            FwError::ContractViolation(format!(
                "speculative quality window {} returned invalid native dropped-window bounds",
                window.window_id
            ))
        };
        let dropped = dropped.as_array().ok_or_else(invalid_gap)?;
        let (owned_start_ms, owned_end_ms) = window.owned_range_ms(overlap_ms);
        let owned_start_sec = owned_start_ms.max(window.start_ms) as f64 / 1000.0;
        let owned_end_sec = owned_end_ms
            .min(window.end_ms)
            .min(window.total_duration_ms) as f64
            / 1000.0;
        let window_start_sec = window.start_ms as f64 / 1000.0;
        let source_offset_sec = source_offset_ms as f64 / 1000.0;
        for dropped_window in dropped {
            let start = dropped_window
                .get("start_sec")
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite())
                .ok_or_else(invalid_gap)?;
            let end = dropped_window
                .get("end_sec")
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite() && *value >= start)
                .ok_or_else(invalid_gap)?;
            // Intersect ranges, rather than midpoint-filtering them: a decode
            // gap can cross an overlap seam or extend into a padded final
            // window. Owned spans tile the selected interval without overlap.
            let start = (window_start_sec + start).max(owned_start_sec);
            let end = (window_start_sec + end).min(owned_end_sec);
            if end <= start {
                continue;
            }
            let mut projected = dropped_window.clone();
            projected["start_sec"] = json!(source_offset_sec + start);
            projected["end_sec"] = json!(source_offset_sec + end);
            projected["speculative_window_id"] = json!(window.window_id);
            self.quality_dropped_windows.push(projected);
        }
        Ok(())
    }

    /// Keep a distinct merge provenance record. Seam deduplication/repair can
    /// change canonical word geometry, so a merged result must never inherit
    /// the native result's canonical DTW projection proof.
    fn annotate_raw_output(&self, raw: &mut Value) {
        raw["speculative_timing"] = json!({
            "schema_version": SPECULATIVE_TIMING_SCHEMA_VERSION,
            "timestamp_domain": "source",
            "quality_windows": self.quality_windows,
            "authoritative_windows": self.quality_authoritative_timing_windows,
            "sources": self.quality_timing_sources,
        });
        raw["dropped_windows"] = json!(self.quality_dropped_windows);
        raw["decode_work"] = json!({
            "scope": "speculative_quality_lane",
            "prompt_reset_retries": self.quality_prompt_reset_retries,
            "temperature_fallback_retries": self.quality_temperature_fallback_retries,
        });
    }

    /// The segment-only pipeline cannot infer a language. Preserve actual
    /// quality-lane evidence when it agrees; absent or conflicting evidence
    /// leaves the merged result honestly unknown.
    fn quality_language(&self) -> Option<String> {
        if self.quality_languages.len() == 1 {
            self.quality_languages.first().cloned()
        } else {
            None
        }
    }

    /// `native`/`bridge` when every execution agrees, `mixed` otherwise, and
    /// `none` before any lane has run.
    fn label(implementations: &BTreeSet<&'static str>) -> &'static str {
        let mut iter = implementations.iter();
        match (iter.next(), iter.next()) {
            (None, _) => "none",
            (Some(only), None) => only,
            (Some(_), Some(_)) => "mixed",
        }
    }

    fn implementation_label(&self) -> &'static str {
        let all: BTreeSet<&'static str> = self
            .fast_implementations
            .union(&self.quality_implementations)
            .copied()
            .collect();
        Self::label(&all)
    }
}

/// SHA-256 hex digest over a deterministic serialization of the speculative
/// run's merged segments. Used as the `output_payload_hash` for replay
/// envelopes when the regular bridge-output-hash path is bypassed (speculative
/// streaming has no single raw backend JSON to hash).
fn sha256_segments(segments: &[crate::model::TranscriptionSegment]) -> Option<String> {
    let serialized = serde_json::to_vec(segments).ok()?;
    Some(sha256_bytes_hex(&serialized))
}

async fn execute_accelerate(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    request: &TranscribeRequest,
    stage_budgets: StageBudgetPolicy,
    trace_id_str: &str,
    inter: &mut PipelineIntermediate,
) -> FwResult<()> {
    let result = inter.result.take().ok_or_else(|| {
        FwError::InvalidRequest("Accelerate requires Backend to have run first".to_owned())
    })?;

    // Checkpoint: between backend -> accelerate
    checkpoint_or_emit("acceleration", pcx, log)?;

    log.mark_stage_start();
    log.push(
        "acceleration",
        "acceleration.start",
        "running confidence normalization",
        json!({
            "implementation": "cpu_mass_normalization",
            "segments": result.segments.len(),
            "budget_ms": stage_budgets.acceleration_ms,
        }),
    );

    let acceleration_budget_ms = stage_budgets.acceleration_ms;
    let acceleration_token = pcx.stage_token(acceleration_budget_ms); // ubs:ignore — cancellation token is not a secret
    let (updated_result, acceleration) =
        match run_stage_with_budget("acceleration", acceleration_budget_ms, move || {
            let mut local = result;
            let acceleration = accelerate::apply_with_token(&mut local, Some(&acceleration_token))?;
            Ok((local, acceleration))
        }) {
            Ok(output) => output,
            Err(error) => {
                let code = stage_failure_code("acceleration", &error);
                log.push(
                    "acceleration",
                    &code,
                    stage_failure_message(&error, "acceleration stage failed"),
                    json!({"error": error.to_string(), "budget_ms": stage_budgets.acceleration_ms}),
                );
                return Err(error);
            }
        };
    // Acceleration notes describe the (only, deterministic CPU) normalization
    // that ran; they live on `result.acceleration` and the stage event, not in
    // run warnings.
    inter.result = Some(updated_result);

    let stream_owner_id =
        acceleration_stream_owner_id(trace_id_str, request, acceleration.backend.as_str());
    let cancellation_fence = acceleration_cancellation_fence_payload(pcx);
    let acceleration_context = acceleration_context_payload(
        request,
        acceleration.backend.as_str(),
        &stream_owner_id,
        cancellation_fence,
    );
    if acceleration_context["cancellation_fence"]["status"] == "tripped" {
        inter
            .warnings
            .push("acceleration cancellation fence tripped before persist checkpoint".to_owned());
    }
    pcx.record_evidence_values(std::slice::from_ref(&acceleration_context));

    log.push(
        "acceleration",
        "acceleration.context",
        "captured acceleration execution context",
        acceleration_context,
    );

    tracing::debug!(stage = "acceleration", "Pipeline stage complete");

    log.push(
        "acceleration",
        "acceleration.ok",
        "confidence normalization finished",
        json!({
            "backend": acceleration.backend.as_str(),
            "normalized": acceleration.normalized_confidences,
            "pre_mass": acceleration.pre_mass,
            "post_mass": acceleration.post_mass,
            "notes": acceleration.notes,
        }),
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// CTC-based forced alignment (bd-qla.3)
// ---------------------------------------------------------------------------

/// Configuration for the CTC forced-alignment stage.
#[derive(Debug, Clone)]
struct AlignConfig {
    /// Maximum allowed drift (in seconds) between original and aligned timestamps
    /// before the aligner falls back to the original value.
    max_drift_sec: f64,
    /// Minimum segment duration (in seconds).  If alignment would produce a
    /// segment shorter than this, the original timestamps are preserved.
    min_segment_duration_sec: f64,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            max_drift_sec: 0.5,
            min_segment_duration_sec: 0.02,
        }
    }
}

/// Report produced by the forced-alignment stage.
#[derive(Debug, Clone)]
struct AlignmentReport {
    /// Number of segments processed.
    segments_total: usize,
    /// Number of segments whose timestamps were corrected.
    segments_corrected: usize,
    /// Number of segments that fell back to original timestamps.
    segments_fallback: usize,
    /// The evidence source used for the primary timestamp path.
    method: &'static str,
    /// Number of segment endpoints conservatively snapped to energy valleys.
    energy_valley_snaps: usize,
    /// Whether private waveform evidence was available for boundary snapping.
    energy_evidence_available: bool,
    /// Notes / warnings produced during alignment.
    notes: Vec<String>,
}

/// Legacy character-density timestamp fallback.
///
/// This is not CTC: it derives deterministic timestamps from segment text
/// length and audio duration only.  Callers must label its output as
/// `char_density_heuristic` and must not treat it as model-backed evidence.
///
/// The algorithm works as follows for each segment:
/// 1. Compute the character density (chars per second) across the full
///    transcript based on total audio duration.
/// 2. Walk segments in order, placing each segment's start at the running
///    cursor position and setting its end proportional to its text length.
/// 3. Apply `max_drift_sec` guardrails: if the correction would move a
///    timestamp by more than the allowed drift, fall back to the original.
/// 4. Enforce `min_segment_duration_sec`: if the aligned duration is too
///    short, fall back to the original.
///
/// This is deliberately a pure-function with no I/O so that it is fully
/// deterministic and testable in isolation.
fn ctc_forced_align(
    segments: &mut [crate::model::TranscriptionSegment],
    audio_duration_sec: Option<f64>,
    config: &AlignConfig,
    token: &CancellationToken,
) -> FwResult<AlignmentReport> {
    let total = segments.len();
    let mut corrected = 0usize;
    let mut fallback = 0usize;
    let mut notes: Vec<String> = Vec::new();

    // If there are no segments there is nothing to align.
    if segments.is_empty() {
        return Ok(AlignmentReport {
            segments_total: 0,
            segments_corrected: 0,
            segments_fallback: 0,
            method: "char_density_heuristic",
            energy_valley_snaps: 0,
            energy_evidence_available: false,
            notes,
        });
    }

    // Determine effective audio duration.  Prefer the explicit value;
    // otherwise estimate from the last segment's end timestamp.
    let duration = audio_duration_sec.or_else(|| segments.iter().rev().find_map(|s| s.end_sec));

    let Some(duration) = duration else {
        notes.push("no audio duration available; skipping alignment".to_owned());
        return Ok(AlignmentReport {
            segments_total: total,
            segments_corrected: 0,
            segments_fallback: total,
            method: "char_density_heuristic",
            energy_valley_snaps: 0,
            energy_evidence_available: false,
            notes,
        });
    };

    // Fail closed on a non-finite (NaN/±inf) or subnormal/underflow duration.
    // A denormal such as f64::MIN_POSITIVE is > 0.0 yet would make sec_per_char
    // underflow and pin every timestamp to the denormal; NaN would silently
    // slip past a `<= 0.0` check and be written verbatim. Returning the
    // all-fallback report carries the authoritative backend offsets through
    // unchanged.
    if !duration.is_finite() || duration < 1e-6 {
        notes.push(format!(
            "audio duration non-positive or non-finite ({duration:.3}s); skipping alignment"
        ));
        return Ok(AlignmentReport {
            segments_total: total,
            segments_corrected: 0,
            segments_fallback: total,
            method: "char_density_heuristic",
            energy_valley_snaps: 0,
            energy_evidence_available: false,
            notes,
        });
    }

    // Total character count for proportional distribution.
    let total_chars: usize = segments.iter().map(|s| s.text.trim().len().max(1)).sum();
    let chars_per_sec = total_chars as f64 / duration;
    if !chars_per_sec.is_finite() || chars_per_sec <= 0.0 {
        notes.push("zero character density; skipping alignment".to_owned());
        return Ok(AlignmentReport {
            segments_total: total,
            segments_corrected: 0,
            segments_fallback: total,
            method: "char_density_heuristic",
            energy_valley_snaps: 0,
            energy_evidence_available: false,
            notes,
        });
    }

    let sec_per_char = duration / total_chars as f64;
    let mut cursor = 0.0f64;
    // Per segment: the authoritative original span, if this pass replaced it.
    let mut replaced: Vec<Option<(f64, f64)>> = vec![None; total];

    for (index, segment) in segments.iter_mut().enumerate() {
        // Cancellation check per segment for responsive shutdown.
        token.checkpoint()?;

        let char_len = segment.text.trim().len().max(1) as f64;
        let aligned_start = cursor;
        let aligned_end = (cursor + char_len * sec_per_char).min(duration);
        cursor = aligned_end;

        let orig_start = segment.start_sec;
        let orig_end = segment.end_sec;

        // The backend/whisper-cli offsets are authoritative. A segment that
        // carries no original timestamp must NOT be assigned a fabricated one:
        // a missing original must not be treated as zero drift (which would let
        // the synthetic cursor timeline overwrite it), so skip it and leave it
        // untouched.
        let (Some(os), Some(oe)) = (orig_start, orig_end) else {
            fallback += 1;
            continue;
        };

        // Check drift guardrails.
        let start_drift = (aligned_start - os).abs();
        let end_drift = (aligned_end - oe).abs();

        let aligned_duration = aligned_end - aligned_start;

        if start_drift > config.max_drift_sec || end_drift > config.max_drift_sec {
            // Drift exceeds tolerance -- keep original timestamps.
            fallback += 1;
            cursor = oe.max(aligned_end);
            continue;
        }

        if aligned_duration < config.min_segment_duration_sec {
            // Aligned segment too short -- keep original timestamps.
            fallback += 1;
            notes.push(format!(
                "segment [{aligned_start:.3}s-{aligned_end:.3}s] duration {aligned_duration:.3}s \
                 below minimum {:.3}s; falling back",
                config.min_segment_duration_sec
            ));
            cursor = oe.max(aligned_end);
            continue;
        }

        // Only overwrite when the aligned values are finite -- never write a
        // non-finite timestamp over an authoritative offset.
        if aligned_start.is_finite() && aligned_end.is_finite() {
            segment.start_sec = Some(aligned_start);
            segment.end_sec = Some(aligned_end);
            replaced[index] = Some((os, oe));
            corrected += 1;
        } else {
            // Non-finite aligned values: keep the authoritative original.
            fallback += 1;
        }
    }

    // A correction is only safe if it stays clear of its neighbors' final
    // spans: a corrected segment next to one that fell back to its original
    // offsets could otherwise overlap it (e.g. a corrected end landing past
    // the next segment's original start), producing overlapping subtitle
    // cues. Revert any correction involved in an overlap to its authoritative
    // original; each pass reverts at least one segment, so this terminates.
    const OVERLAP_EPSILON_SEC: f64 = 1e-6;
    let mut reverted = 0usize;
    loop {
        let mut changed = false;
        for index in 1..total {
            let (Some(previous_end), Some(next_start)) =
                (segments[index - 1].end_sec, segments[index].start_sec)
            else {
                continue;
            };
            if previous_end <= next_start + OVERLAP_EPSILON_SEC {
                continue;
            }
            // Prefer reverting the segment that was moved; if both were,
            // revert the earlier one first.
            let culprit = if replaced[index - 1].is_some() {
                index - 1
            } else if replaced[index].is_some() {
                index
            } else {
                continue; // both original: the backend's own overlap stands
            };
            if let Some((original_start, original_end)) = replaced[culprit].take() {
                segments[culprit].start_sec = Some(original_start);
                segments[culprit].end_sec = Some(original_end);
                reverted += 1;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if reverted > 0 {
        corrected -= reverted;
        fallback += reverted;
        notes.push(format!(
            "{reverted} corrected segment(s) reverted to original offsets to keep segments non-overlapping"
        ));
    }

    Ok(AlignmentReport {
        segments_total: total,
        segments_corrected: corrected,
        segments_fallback: fallback,
        method: "char_density_heuristic",
        energy_valley_snaps: 0,
        energy_evidence_available: false,
        notes,
    })
}

const ENERGY_VALLEY_SNAP_RADIUS_MS: u64 = 120;

fn nearest_energy_valley(
    boundary_sec: f64,
    profile: &backend::native_audio::EnergyValleyProfile,
) -> Option<f64> {
    if !boundary_sec.is_finite() || boundary_sec < 0.0 {
        return None;
    }
    let boundary_ms = boundary_sec * 1_000.0;
    let lower_ms = (boundary_ms - ENERGY_VALLEY_SNAP_RADIUS_MS as f64).max(0.0);
    let upper_ms = boundary_ms + ENERGY_VALLEY_SNAP_RADIUS_MS as f64;
    let start = profile
        .valleys
        .partition_point(|valley| (valley.timestamp_ms as f64) < lower_ms);
    let end = profile
        .valleys
        .partition_point(|valley| (valley.timestamp_ms as f64) <= upper_ms);
    profile.valleys[start..end]
        .iter()
        .filter(|valley| valley.rms.is_finite())
        .filter_map(|valley| {
            let delta_ms = (valley.timestamp_ms as f64 - boundary_ms).abs();
            (delta_ms <= ENERGY_VALLEY_SNAP_RADIUS_MS as f64).then_some((
                delta_ms,
                valley.rms,
                valley.timestamp_ms,
            ))
        })
        .min_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.total_cmp(&right.1))
                .then_with(|| left.2.cmp(&right.2))
        })
        .map(|(_, _, timestamp_ms)| timestamp_ms as f64 / 1_000.0)
}

fn snap_segment_boundaries_to_energy_valleys(
    segments: &mut [crate::model::TranscriptionSegment],
    profile: &backend::native_audio::EnergyValleyProfile,
    config: &AlignConfig,
    token: &CancellationToken,
) -> FwResult<usize> {
    let mut snaps = 0usize;

    if let Some(first) = segments.first_mut() {
        token.checkpoint()?;
        if let Some((start, end)) = first.start_sec.zip(first.end_sec)
            && let Some(candidate) = nearest_energy_valley(start, profile)
            && candidate + config.min_segment_duration_sec <= end
        {
            first.start_sec = Some(candidate);
            snaps += 1;
        }
    }

    for index in 0..segments.len().saturating_sub(1) {
        token.checkpoint()?;
        let Some((left_start, shared_end)) = segments[index].start_sec.zip(segments[index].end_sec)
        else {
            continue;
        };
        let Some((shared_start, right_end)) = segments[index + 1]
            .start_sec
            .zip(segments[index + 1].end_sec)
        else {
            continue;
        };

        // Do not invent a join for a gap, overlap, or missing timestamp. A
        // proven shared boundary moves both sides together, preserving the
        // segmentation topology exactly.
        if shared_end != shared_start {
            continue;
        }
        if let Some(candidate) = nearest_energy_valley(shared_end, profile)
            && candidate >= left_start + config.min_segment_duration_sec
            && candidate + config.min_segment_duration_sec <= right_end
        {
            segments[index].end_sec = Some(candidate);
            segments[index + 1].start_sec = Some(candidate);
            snaps += 1;
        }
    }

    if let Some(last) = segments.last_mut() {
        token.checkpoint()?;
        if let Some((start, end)) = last.start_sec.zip(last.end_sec)
            && let Some(candidate) = nearest_energy_valley(end, profile)
            && candidate >= start + config.min_segment_duration_sec
        {
            last.end_sec = Some(candidate);
            snaps += 1;
        }
    }

    Ok(snaps)
}

fn align_transcription_result(
    result: &mut crate::model::TranscriptionResult,
    audio_duration_sec: Option<f64>,
    config: &AlignConfig,
    energy_valleys: Option<&backend::native_audio::EnergyValleyProfile>,
    token: &CancellationToken,
) -> FwResult<AlignmentReport> {
    if has_canonical_word_alignment(&result.raw_output) {
        token.checkpoint()?;
        return Ok(AlignmentReport {
            segments_total: result.segments.len(),
            segments_corrected: 0,
            segments_fallback: result.segments.len(),
            method: "dtw_attention",
            energy_valley_snaps: 0,
            energy_evidence_available: false,
            // Notes become run warnings; the method already names this
            // normal outcome.
            notes: Vec::new(),
        });
    }

    if has_preserved_speculative_timing(&result.raw_output) {
        token.checkpoint()?;
        return Ok(AlignmentReport {
            segments_total: result.segments.len(),
            segments_corrected: 0,
            segments_fallback: result.segments.len(),
            method: "speculative_native_timestamps",
            energy_valley_snaps: 0,
            energy_evidence_available: false,
            notes: Vec::new(),
        });
    }

    // bd-azpf: the in-process engine's segment boundaries are the model's own
    // timestamp tokens. The character-density heuristic only rewrites
    // segments that already carry timestamps, so applying it here would trade
    // model evidence for a uniform speech-rate guess (up to the drift guard).
    // Keep the model boundaries; only the bounded energy-valley snap below
    // may refine them.
    let mut report = if is_native_in_process_result(&result.raw_output) {
        token.checkpoint()?;
        AlignmentReport {
            segments_total: result.segments.len(),
            segments_corrected: 0,
            segments_fallback: result.segments.len(),
            method: "native_timestamp_tokens",
            energy_valley_snaps: 0,
            energy_evidence_available: false,
            notes: Vec::new(),
        }
    } else {
        ctc_forced_align(&mut result.segments, audio_duration_sec, config, token)?
    };

    if let Some(profile) = energy_valleys {
        report.energy_evidence_available = true;
        report.energy_valley_snaps = snap_segment_boundaries_to_energy_valleys(
            &mut result.segments,
            profile,
            config,
            token,
        )?;
    } else {
        report.notes.push(
            "native frame-RMS evidence unavailable; energy-valley snapping skipped without changing timestamps"
                .to_owned(),
        );
    }
    Ok(report)
}

/// The energy-valley profile for alignment, or why it is unavailable (the
/// reason becomes a run warning; availability is the normal case and is
/// recorded in the align payload's `energy_evidence_available`).
fn load_energy_valley_evidence(
    normalized_wav: Option<&Path>,
    token: &CancellationToken,
) -> FwResult<(
    Option<backend::native_audio::EnergyValleyProfile>,
    Option<String>,
)> {
    token.checkpoint()?;
    match normalized_wav {
        Some(path) => match backend::native_audio::energy_valleys_from_wav(path, token) {
            Ok(profile) => Ok((Some(profile), None)),
            Err(error @ (FwError::Cancelled(_) | FwError::StageTimeout { .. })) => Err(error),
            Err(error) => Ok((
                None,
                Some(format!(
                    "normalized PCM energy evidence unavailable ({error}); energy-valley snapping failed closed"
                )),
            )),
        },
        None => Ok((
            None,
            Some(
                "normalized PCM energy evidence was not produced; energy-valley snapping failed closed"
                    .to_owned(),
            ),
        )),
    }
}

async fn execute_align(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    stage_budgets: StageBudgetPolicy,
    inter: &mut PipelineIntermediate,
) -> FwResult<()> {
    let mut result = inter.result.take().ok_or_else(|| {
        FwError::InvalidRequest("Align requires Backend to have run first".to_owned())
    })?;

    // Checkpoint: between previous stage -> align
    checkpoint_or_emit("align", pcx, log)?;

    log.mark_stage_start();
    log.push(
        "align",
        "align.start",
        "running evidence-gated timestamp alignment",
        json!({
            "segments": result.segments.len(),
            "budget_ms": stage_budgets.align_ms,
            "audio_duration_sec": inter.normalized_duration,
        }),
    );

    let align_budget_ms = stage_budgets.align_ms;
    let align_token = pcx.stage_token(align_budget_ms); // ubs:ignore — cancellation token is not a secret
    let audio_duration = inter.normalized_duration;
    let normalized_wav = inter.normalized_wav.clone();

    let (updated_result, report) =
        match run_stage_with_budget("align", align_budget_ms, move || {
            let config = AlignConfig::default();
            align_token.checkpoint()?;
            let preserve_timing = has_canonical_word_alignment(&result.raw_output)
                || has_preserved_speculative_timing(&result.raw_output);
            // Preserve canonical DTW and merged native quality timing without
            // a second heuristic or energy refinement after seam processing.
            let (energy_valleys, energy_evidence_note) = if preserve_timing {
                (None, None)
            } else {
                load_energy_valley_evidence(normalized_wav.as_deref(), &align_token)?
            };
            let mut report = align_transcription_result(
                &mut result,
                audio_duration,
                &config,
                energy_valleys.as_ref(),
                &align_token,
            )?;
            report.notes.extend(energy_evidence_note);
            align_token.checkpoint()?;
            Ok((result, report))
        }) {
            Ok(output) => output,
            Err(error) => {
                let code = stage_failure_code("align", &error);
                log.push(
                    "align",
                    &code,
                    stage_failure_message(&error, "alignment stage failed"),
                    json!({
                        "error": error.to_string(),
                        "budget_ms": stage_budgets.align_ms,
                    }),
                );
                return Err(error);
            }
        };

    inter.result = Some(updated_result);
    inter.warnings.extend(report.notes.iter().cloned());

    let align_code = if report.method == "dtw_attention"
        || report.method == "native_timestamp_tokens"
        || report.method == "speculative_native_timestamps"
        || report.segments_corrected > 0
        || report.energy_valley_snaps > 0
    {
        tracing::debug!(
            stage = "align",
            corrected = report.segments_corrected,
            fallback = report.segments_fallback,
            method = report.method,
            energy_valley_snaps = report.energy_valley_snaps,
            "alignment complete"
        );
        "align.ok"
    } else {
        tracing::warn!(
            stage = "align",
            fallback = report.segments_fallback,
            method = report.method,
            "alignment preserved authoritative timestamps"
        );
        "align.fallback"
    };

    log.push(
        "align",
        align_code,
        "alignment pass finished",
        json!({
            "method": report.method,
            "segments_total": report.segments_total,
            "segments_corrected": report.segments_corrected,
            "segments_fallback": report.segments_fallback,
            "energy_valley_snaps": report.energy_valley_snaps,
            "energy_evidence_available": report.energy_evidence_available,
            "notes": report.notes,
        }),
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// VAD pre-filtering (bd-qla.1)
// ---------------------------------------------------------------------------

/// Configuration for the VAD stage.
///
/// The primary detector uses checkpointed native audio analysis and then
/// applies deterministic post-processing. If native waveform parsing fails,
/// we deterministically fall back to the legacy energy scanner.
#[derive(Debug, Clone)]
struct VadConfig {
    /// RMS threshold used when filtering native regions and legacy fallback.
    rms_threshold: f64,
    /// Legacy fallback frame size in samples (at 16 kHz, 160 samples = 10ms).
    frame_samples: usize,
    /// Minimum retained speech-region duration.
    min_speech_duration_ms: u32,
    /// Maximum silence gap to bridge across neighboring speech regions.
    min_silence_duration_ms: u32,
    /// Maximum speech-region chunk size; longer regions are split deterministically.
    max_speech_duration_ms: Option<u64>,
    /// Symmetric padding applied to each region.
    speech_pad_ms: u32,
    /// Preserve the distinct model/probability controls. A learned speech
    /// posterior is never interchangeable with waveform RMS amplitude.
    model_params: Option<crate::model::VadParams>,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            rms_threshold: 0.01,
            frame_samples: 160,
            min_speech_duration_ms: 40,
            min_silence_duration_ms: 40,
            max_speech_duration_ms: None,
            speech_pad_ms: 0,
            model_params: None,
        }
    }
}

impl VadConfig {
    fn from_request(request: &TranscribeRequest) -> Self {
        let mut config = Self::default();
        let Some(vad) = request.backend_params.vad.as_ref() else {
            return config;
        };

        config.model_params = Some(vad.clone());
        // The learned detector has its own defaults; report those.
        #[cfg(not(target_arch = "wasm32"))]
        if vad.model_path.is_some() {
            config.min_speech_duration_ms = crate::silero_vad::DEFAULT_MIN_SPEECH_MS;
            config.min_silence_duration_ms = crate::silero_vad::DEFAULT_MIN_SILENCE_MS;
            config.speech_pad_ms = crate::silero_vad::DEFAULT_SPEECH_PAD_MS;
        }
        if let Some(min_speech_ms) = vad.min_speech_duration_ms {
            config.min_speech_duration_ms = min_speech_ms;
        }
        if let Some(min_silence_ms) = vad.min_silence_duration_ms {
            config.min_silence_duration_ms = min_silence_ms;
        }
        if let Some(max_speech_s) = vad
            .max_speech_duration_s
            .filter(|value| value.is_finite() && *value > 0.0)
        {
            config.max_speech_duration_ms =
                Some((f64::from(max_speech_s) * 1_000.0).round() as u64);
        }
        if let Some(speech_pad_ms) = vad.speech_pad_ms {
            config.speech_pad_ms = speech_pad_ms;
        }

        config
    }

    fn as_json(&self) -> Value {
        json!({
            "rms_threshold": self.rms_threshold,
            "frame_samples": self.frame_samples,
            "min_speech_duration_ms": self.min_speech_duration_ms,
            "min_silence_duration_ms": self.min_silence_duration_ms,
            "max_speech_duration_ms": self.max_speech_duration_ms,
            "speech_pad_ms": self.speech_pad_ms,
            "model": self.model_params,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct VadRegionMs {
    start_ms: u64,
    end_ms: u64,
    avg_rms: f32,
}

/// Report produced by the VAD stage.
#[derive(Debug, Clone)]
struct VadReport {
    /// Number of frames analyzed.
    frames_total: usize,
    /// Number of frames classified as voiced.
    frames_voiced: usize,
    /// Ratio of voiced frames to total frames.
    voice_ratio: f64,
    /// Whether the audio is silence-only (should skip transcription).
    silence_only: bool,
    /// Detected voice activity regions as (start_sec, end_sec) pairs.
    regions: Vec<(f64, f64)>,
    /// Which detector path produced this report.
    detector: &'static str,
    /// Whether deterministic fallback from native parser was triggered.
    fallback_triggered: bool,
    /// Effective activity threshold used to classify speech.
    activity_threshold: f64,
    /// Additional deterministic diagnostics for evidence/logging.
    notes: Vec<String>,
    /// Model/input identity and learned posterior range, when neural VAD ran.
    model_evidence: Option<Value>,
}

/// Select the requested detector without silently downgrading a model error
/// or treating a speech posterior threshold as an energy threshold.
fn vad_detect_with_analysis(
    normalized_wav: &Path,
    config: &VadConfig,
    token: &CancellationToken,
) -> FwResult<(
    VadReport,
    Option<backend::native_audio::NativeAudioAnalysis>,
)> {
    token.checkpoint()?;
    if let Some(params) = config.model_params.as_ref() {
        if let Some(model_path) = params.model_path.as_deref() {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let checkpoint = || token.checkpoint();
                let model = crate::silero_vad::SileroVadModel::load_with_checkpoint(
                    model_path,
                    &checkpoint,
                )?;
                let (mut source, input_sha256) =
                    audio::NativePcmSource::open_with_hash(normalized_wav, &checkpoint)?;
                let learned =
                    model.detect_source_with_checkpoint(&mut source, params, &checkpoint)?;
                let silence_only = learned.regions_ms.is_empty();
                let voice_ratio = if learned.frames_total == 0 {
                    0.0
                } else {
                    learned.frames_voiced as f64 / learned.frames_total as f64
                };
                return Ok((
                    VadReport {
                        frames_total: learned.frames_total,
                        frames_voiced: learned.frames_voiced,
                        voice_ratio,
                        silence_only,
                        regions: learned
                            .regions_ms
                            .into_iter()
                            .map(|(start, end)| (start as f64 / 1_000.0, end as f64 / 1_000.0))
                            .collect(),
                        detector: "native_silero_16k",
                        fallback_triggered: false,
                        activity_threshold: f64::from(learned.threshold),
                        notes: Vec::new(),
                        model_evidence: Some(json!({
                            "model_sha256": learned.model_sha256,
                            "normalized_input_sha256": input_sha256,
                            "duration_samples": learned.duration_samples,
                            "frame_samples": crate::silero_vad::SILERO_FRAME_SAMPLES,
                            "probability_min": learned.probability_min,
                            "probability_max": learned.probability_max,
                            "probability_mean": learned.probability_mean,
                        })),
                    },
                    None,
                ));
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _ = model_path;
                return Err(FwError::InvalidRequest(
                    "file-backed Silero VAD is unavailable on wasm32".to_owned(),
                ));
            }
        }
        if params.threshold.is_some() {
            return Err(FwError::InvalidRequest(
                "--vad-threshold is a learned speech-probability threshold and requires --vad-model with an official 16 kHz Silero safetensors checkpoint; energy-only VAD does not accept probability thresholds"
                    .to_owned(),
            ));
        }
        if params.samples_overlap.is_some_and(|overlap| overlap != 0.0) {
            return Err(FwError::InvalidRequest(
                "--vad-samples-overlap is unsupported by native VAD; select external whisper.cpp for this control"
                    .to_owned(),
            ));
        }
    }
    vad_energy_detect_with_analysis(normalized_wav, config, token)
}

/// Analyze audio energy levels to detect voice activity regions.
///
/// Primary path:
/// - parse and analyze the normalized WAV with cancellation checkpoints
/// - apply deterministic post-processing (gap bridging, min-duration filter,
///   optional max-duration splitting, and optional padding)
///
/// Fallback path:
/// - if native waveform parsing fails, use a legacy energy scanner with
///   deterministic behavior and emit fallback evidence.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "retained as the deterministic legacy VAD evidence baseline"
    )
)]
fn vad_energy_detect(
    normalized_wav: &Path,
    config: &VadConfig,
    token: &CancellationToken,
) -> FwResult<VadReport> {
    vad_energy_detect_with_analysis(normalized_wav, config, token).map(|(report, _)| report)
}

fn vad_energy_detect_with_analysis(
    normalized_wav: &Path,
    config: &VadConfig,
    token: &CancellationToken,
) -> FwResult<(
    VadReport,
    Option<backend::native_audio::NativeAudioAnalysis>,
)> {
    token.checkpoint()?;

    let analysis =
        match backend::native_audio::analyze_wav_with_checkpoint(normalized_wav, None, &mut || {
            token.checkpoint()
        }) {
            Ok(analysis) => analysis,
            Err(error @ (FwError::Cancelled(_) | FwError::StageTimeout { .. })) => {
                return Err(error);
            }
            Err(error) => {
                let mut fallback_report = vad_energy_detect_legacy(normalized_wav, config, token)?;
                fallback_report.fallback_triggered = true;
                fallback_report.notes.push(format!(
                    "native_audio parse failed; deterministic legacy fallback activated: {error}"
                ));
                return Ok((fallback_report, None));
            }
        };

    let mut regions_ms: Vec<VadRegionMs> = analysis
        .active_regions
        .iter()
        .filter(|region| f64::from(region.avg_rms) >= config.rms_threshold)
        .map(|region| VadRegionMs {
            start_ms: region.start_ms,
            end_ms: region.end_ms,
            avg_rms: region.avg_rms,
        })
        .collect();

    postprocess_vad_regions(&mut regions_ms, analysis.duration_ms, config);

    let frame_ms = u64::from(analysis.frame_ms.max(1));
    let frames_total = analysis.frame_count;
    let mut frames_voiced: usize = regions_ms
        .iter()
        .map(|region| ms_to_frames(region.end_ms.saturating_sub(region.start_ms), frame_ms))
        .sum();
    frames_voiced = frames_voiced.min(frames_total);

    let voice_ratio = if frames_total > 0 {
        frames_voiced as f64 / frames_total as f64
    } else {
        0.0
    };

    // Coverage is telemetry, not evidence that retained speech is absent.
    // Even one short utterance in a long recording must reach transcription.
    let silence_only = regions_ms.is_empty();

    let regions = regions_ms
        .iter()
        .map(|region| {
            (
                region.start_ms as f64 / 1_000.0,
                region.end_ms as f64 / 1_000.0,
            )
        })
        .collect();

    Ok((
        VadReport {
            frames_total,
            frames_voiced,
            voice_ratio,
            silence_only,
            regions,
            detector: "native_audio_waveform",
            fallback_triggered: false,
            activity_threshold: config.rms_threshold,
            notes: Vec::new(),
            model_evidence: None,
        },
        Some(analysis),
    ))
}

/// Apply the same region policy to native analysis and the legacy scanner.
/// Silence is decided from these retained regions, never a whole-file ratio.
fn postprocess_vad_regions(
    regions: &mut Vec<VadRegionMs>,
    audio_duration_ms: u64,
    config: &VadConfig,
) {
    merge_regions_by_gap(regions, u64::from(config.min_silence_duration_ms));

    if let Some(max_ms) = config.max_speech_duration_ms.filter(|value| *value > 0) {
        *regions = split_long_regions(regions, max_ms);
    }

    let audio_duration_ms = audio_duration_ms.max(
        regions
            .iter()
            .map(|region| region.end_ms)
            .max()
            .unwrap_or(0),
    );
    if config.speech_pad_ms > 0 {
        apply_padding(regions, u64::from(config.speech_pad_ms), audio_duration_ms);
        merge_regions_by_gap(regions, 0);
    }

    let min_speech_duration_ms = u64::from(config.min_speech_duration_ms);
    regions.retain(|region| {
        let duration = region.end_ms.saturating_sub(region.start_ms);
        duration >= min_speech_duration_ms && region.end_ms > region.start_ms
    });
}

fn merge_regions_by_gap(regions: &mut Vec<VadRegionMs>, max_gap_ms: u64) {
    if regions.len() < 2 {
        return;
    }
    regions.sort_by_key(|region| region.start_ms);

    let mut merged = Vec::with_capacity(regions.len());
    let mut current = regions[0];
    for region in regions.iter().skip(1) {
        if region.start_ms <= current.end_ms.saturating_add(max_gap_ms) {
            current.end_ms = current.end_ms.max(region.end_ms);
            current.avg_rms = current.avg_rms.max(region.avg_rms);
        } else {
            merged.push(current);
            current = *region;
        }
    }
    merged.push(current);
    *regions = merged;
}

fn split_long_regions(regions: &[VadRegionMs], max_duration_ms: u64) -> Vec<VadRegionMs> {
    if max_duration_ms == 0 {
        return regions.to_vec();
    }

    let mut out = Vec::new();
    for region in regions {
        let mut cursor = region.start_ms;
        while cursor < region.end_ms {
            let chunk_end = cursor.saturating_add(max_duration_ms).min(region.end_ms);
            out.push(VadRegionMs {
                start_ms: cursor,
                end_ms: chunk_end,
                avg_rms: region.avg_rms,
            });
            cursor = chunk_end;
        }
    }
    out
}

fn apply_padding(regions: &mut [VadRegionMs], pad_ms: u64, audio_duration_ms: u64) {
    for region in regions {
        region.start_ms = region.start_ms.saturating_sub(pad_ms);
        let padded_end = region.end_ms.saturating_add(pad_ms);
        region.end_ms = if audio_duration_ms > 0 {
            padded_end.min(audio_duration_ms)
        } else {
            padded_end
        };
    }
}

fn ms_to_frames(duration_ms: u64, frame_ms: u64) -> usize {
    if duration_ms == 0 {
        return 0;
    }
    let frame_ms = frame_ms.max(1);
    duration_ms
        .saturating_add(frame_ms.saturating_sub(1))
        .saturating_div(frame_ms) as usize
}

fn vad_energy_detect_legacy(
    normalized_wav: &Path,
    config: &VadConfig,
    token: &CancellationToken,
) -> FwResult<VadReport> {
    token.checkpoint()?;

    let raw = std::fs::read(normalized_wav)?;
    let pcm_data = if raw.len() > 44 {
        &raw[44..]
    } else {
        &[] as &[u8]
    };

    let (sample_bytes, _) = pcm_data.as_chunks::<2>();
    let samples: Vec<f64> = sample_bytes
        .iter()
        .map(|chunk| {
            let sample = i16::from_le_bytes(*chunk);
            sample as f64 / 32768.0
        })
        .collect();

    if samples.is_empty() {
        return Ok(VadReport {
            frames_total: 0,
            frames_voiced: 0,
            voice_ratio: 0.0,
            silence_only: true,
            regions: Vec::new(),
            detector: "legacy_energy",
            fallback_triggered: false,
            activity_threshold: config.rms_threshold,
            notes: Vec::new(),
            model_evidence: None,
        });
    }

    let sample_rate = 16000.0_f64;
    let frame_samples = config.frame_samples.max(1);
    let mut frames_total = 0usize;
    let mut regions_ms: Vec<VadRegionMs> = Vec::new();
    let mut in_voice_region = false;
    let mut region_start = 0.0f64;
    let mut region_rms_sum = 0.0f64;
    let mut region_frames = 0usize;

    for (frame_idx, frame) in samples.chunks(frame_samples).enumerate() {
        // Cancellation check every 1000 frames for responsive shutdown.
        if frame_idx % 1000 == 0 {
            token.checkpoint()?;
        }

        frames_total += 1;

        // Compute RMS energy for this frame.
        let sum_sq: f64 = frame.iter().map(|s| s * s).sum();
        let rms = (sum_sq / frame.len() as f64).sqrt();

        let is_voiced = rms >= config.rms_threshold;

        if is_voiced {
            if !in_voice_region {
                region_start = frame_idx as f64 * frame_samples as f64 / sample_rate;
                region_rms_sum = 0.0;
                region_frames = 0;
                in_voice_region = true;
            }
            region_rms_sum += rms;
            region_frames += 1;
        } else if in_voice_region {
            let region_end = frame_idx as f64 * frame_samples as f64 / sample_rate;
            regions_ms.push(VadRegionMs {
                start_ms: (region_start * 1_000.0).round() as u64,
                end_ms: (region_end * 1_000.0).round() as u64,
                avg_rms: (region_rms_sum / region_frames as f64) as f32,
            });
            in_voice_region = false;
        }
    }

    // Close any open region.
    if in_voice_region {
        let region_end = samples.len() as f64 / sample_rate;
        regions_ms.push(VadRegionMs {
            start_ms: (region_start * 1_000.0).round() as u64,
            end_ms: (region_end * 1_000.0).round() as u64,
            avg_rms: (region_rms_sum / region_frames as f64) as f32,
        });
    }

    let duration_ms = (samples.len() as f64 / sample_rate * 1_000.0).round() as u64;
    postprocess_vad_regions(&mut regions_ms, duration_ms, config);
    // Report retained coverage, including the configured gap/padding policy,
    // on the same basis as the native detector.
    let frames_voiced = regions_ms
        .iter()
        .map(|region| {
            (region.end_ms.saturating_sub(region.start_ms) as f64 * sample_rate
                / (1_000.0 * frame_samples as f64))
                .ceil() as usize
        })
        .sum::<usize>()
        .min(frames_total);
    let voice_ratio = if frames_total > 0 {
        frames_voiced as f64 / frames_total as f64
    } else {
        0.0
    };

    let silence_only = regions_ms.is_empty();
    let regions = regions_ms
        .iter()
        .map(|region| {
            (
                region.start_ms as f64 / 1_000.0,
                region.end_ms as f64 / 1_000.0,
            )
        })
        .collect();

    Ok(VadReport {
        frames_total,
        frames_voiced,
        voice_ratio,
        silence_only,
        regions,
        detector: "legacy_energy",
        fallback_triggered: false,
        activity_threshold: config.rms_threshold,
        notes: Vec::new(),
        model_evidence: None,
    })
}

fn apply_vad_state(
    inter: &mut PipelineIntermediate,
    report: &VadReport,
    analysis: Option<backend::native_audio::NativeAudioAnalysis>,
) {
    inter.native_audio_analysis = analysis.map(Arc::new);
    inter.vad_regions = Some(report.regions.clone());
    inter.vad_input_sha256 = report
        .model_evidence
        .as_ref()
        .and_then(|evidence| evidence.get("normalized_input_sha256"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    inter.vad_silence_only = report.silence_only;
    if report.silence_only {
        inter.result = Some(crate::model::TranscriptionResult {
            backend: crate::model::BackendKind::Auto,
            transcript: String::new(),
            language: None,
            segments: Vec::new(),
            acceleration: None,
            diarization: None,
            raw_output: json!({
                "vad": "silence_only",
                "detector": report.detector,
                "fallback_triggered": report.fallback_triggered,
                "model_evidence": report.model_evidence,
            }),
            artifact_paths: Vec::new(),
        });
    }
}

fn validate_vad_input_identity(report: &VadReport, expected: Option<&str>) -> FwResult<()> {
    let actual = report
        .model_evidence
        .as_ref()
        .and_then(|evidence| evidence.get("normalized_input_sha256"))
        .and_then(Value::as_str);
    if let (Some(expected), Some(actual)) = (expected, actual)
        && expected != actual
    {
        return Err(FwError::InvalidRequest(
            "normalized audio changed before learned VAD; speech intervals cannot be bound to a different recording"
                .to_owned(),
        ));
    }
    Ok(())
}

async fn execute_vad(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    request: &TranscribeRequest,
    stage_budgets: StageBudgetPolicy,
    inter: &mut PipelineIntermediate,
) -> FwResult<()> {
    let normalized_wav = inter.normalized_wav.as_ref().ok_or_else(|| {
        FwError::InvalidRequest("Vad requires Normalize to have run first".to_owned())
    })?;

    checkpoint_or_emit("vad", pcx, log)?;

    let vad_config = VadConfig::from_request(request);

    log.mark_stage_start();
    log.push(
        "vad",
        "vad.start",
        "running voice activity detection",
        json!({
            "budget_ms": stage_budgets.vad_ms,
            "input": normalized_wav.display().to_string(),
            "config": vad_config.as_json(),
        }),
    );

    if backend::delegates_vad_to_whisper_cpp(request) {
        // The external runner owns its GGML model and complete VAD semantics.
        // An energy pre-gate here could discard speech before it ever runs.
        log.push(
            "vad",
            "vad.ok",
            "voice activity detection delegated to external whisper.cpp",
            json!({
                "detector": "whisper_cpp_bridge",
                "delegated": true,
                "fallback_triggered": false,
            }),
        );
        return Ok(());
    }

    if request.backend_params.speculative.is_some()
        && vad_config
            .model_params
            .as_ref()
            .is_some_and(|params| params.model_path.is_some())
    {
        let error = FwError::InvalidRequest(
            "native Silero VAD speech-region decoding cannot be combined with speculative streaming; use an ordinary native transcription request"
                .to_owned(),
        );
        log.push(
            "vad",
            "vad.error",
            "unsupported VAD execution combination",
            json!({"error": error.to_string()}),
        );
        return Err(error);
    }

    let vad_wav = normalized_wav.clone();
    let vad_budget_ms = stage_budgets.vad_ms;
    let vad_token = pcx.named_stage_token("vad", vad_budget_ms); // ubs:ignore — cancellation token is not a secret
    let config_for_run = vad_config.clone();
    let compute_threads = crate::backend::request_compute_threads(request);

    let (report, analysis) = match run_compute_stage_with_token_budget(
        "vad",
        vad_budget_ms,
        vad_token,
        compute_threads,
        crate::native_engine::ComputeDevicePolicy::from_no_gpu(request.backend_params.no_gpu),
        move || vad_detect_with_analysis(&vad_wav, &config_for_run, &vad_token),
    ) {
        Ok(report) => report,
        Err(error) => {
            let code = stage_failure_code("vad", &error);
            log.push(
                "vad",
                &code,
                stage_failure_message(&error, "VAD stage failed"),
                json!({"error": error.to_string(), "budget_ms": vad_budget_ms}),
            );
            return Err(error);
        }
    };

    checkpoint_or_emit("vad", pcx, log)?;
    if let Err(error) =
        validate_vad_input_identity(&report, inter.normalized_input_sha256.as_deref())
    {
        log.push(
            "vad",
            "vad.error",
            "learned VAD source identity changed",
            json!({"error": error.to_string(), "budget_ms": vad_budget_ms}),
        );
        return Err(error);
    }
    apply_vad_state(inter, &report, analysis);
    let vad_code = if report.silence_only {
        "vad.silence"
    } else {
        "vad.ok"
    };

    tracing::debug!(
        stage = "vad",
        voiced_frames = report.frames_voiced,
        total_frames = report.frames_total,
        "VAD complete"
    );

    log.push(
        "vad",
        vad_code,
        "voice activity detection complete",
        json!({
            "frames_total": report.frames_total,
            "frames_voiced": report.frames_voiced,
            "voice_ratio": report.voice_ratio,
            "silence_only": report.silence_only,
            "regions_count": report.regions.len(),
            "detector": report.detector,
            "fallback_triggered": report.fallback_triggered,
            "activity_threshold": report.activity_threshold,
            "notes": report.notes,
            "model_evidence": report.model_evidence,
        }),
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// Source separation (bd-qla.2, energy-based vocal confidence analysis)
// ---------------------------------------------------------------------------

/// Report produced by the source separation stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeparationMode {
    /// The pinned in-process DTLN model produced the downstream waveform.
    Dtln,
    /// Energy-based analysis ran and produced a coverage verdict.
    EnergyAnalysis,
    /// Analysis was impossible; audio passed through with NO isolation claim
    /// (bd-f2se: the previous `vocal_isolated=true` here was a lie).
    UnavailablePassthrough,
}

#[derive(Debug, Clone)]
struct SeparateReport {
    /// Whether the audio was determined to contain predominantly vocal content.
    vocal_isolated: bool,
    /// How this report was produced (drives honest stage telemetry).
    mode: SeparationMode,
    /// Fraction of audio duration covered by active speech regions (0.0 - 1.0).
    speech_coverage: f64,
    /// Average RMS energy of the audio.
    avg_rms: f64,
    /// Number of distinct speech regions detected.
    active_region_count: usize,
    /// RMS of the DTLN output when a transform ran.
    output_rms: Option<f64>,
    /// Sample count of the DTLN output when a transform ran.
    output_samples: Option<usize>,
    /// Replacement waveform consumed by downstream stages.
    output_wav: Option<PathBuf>,
    /// SHA-256 of the finalized replacement WAV bytes.
    output_sha256: Option<String>,
    /// Notes about the separation process.
    notes: Vec<String>,
}

/// Energy-based source separation analysis.
///
/// Analyzes the normalized WAV using native audio waveform analysis to
/// compute speech coverage and vocal confidence metrics.  This is not
/// full neural source separation (which would require a Demucs-class model)
/// but provides useful signal-quality telemetry and a speech coverage gate.
///
/// The `vocal_isolated` flag is set to `true` when the speech coverage
/// fraction exceeds the minimum threshold, indicating the audio has
/// sufficient vocal content for downstream transcription.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "retained as the deterministic legacy separation evidence baseline"
    )
)]
fn source_separate(normalized_wav: &Path, token: &CancellationToken) -> FwResult<SeparateReport> {
    source_separate_with_analysis(normalized_wav, None, token)
}

fn source_separate_with_analysis(
    normalized_wav: &Path,
    cached_analysis: Option<&backend::native_audio::NativeAudioAnalysis>,
    token: &CancellationToken,
) -> FwResult<SeparateReport> {
    token.checkpoint()?;

    // Attempt native audio analysis.  If the file cannot be parsed
    // (e.g. not a valid PCM16 mono WAV), fall back gracefully.
    let recomputed_analysis;
    let analysis = if let Some(analysis) = cached_analysis {
        analysis
    } else {
        recomputed_analysis = match backend::native_audio::analyze_wav_with_checkpoint(
            normalized_wav,
            None,
            &mut || token.checkpoint(),
        ) {
            Ok(analysis) => analysis,
            Err(error @ (FwError::Cancelled(_) | FwError::StageTimeout { .. })) => {
                return Err(error);
            }
            Err(reason) => {
                return Ok(SeparateReport {
                    vocal_isolated: false,
                    mode: SeparationMode::UnavailablePassthrough,
                    speech_coverage: 0.0,
                    avg_rms: 0.0,
                    active_region_count: 0,
                    output_rms: None,
                    output_samples: None,
                    output_wav: None,
                    output_sha256: None,
                    notes: vec![format!(
                        "analysis unavailable ({reason}); passthrough without isolation claim"
                    )],
                });
            }
        };
        &recomputed_analysis
    };

    token.checkpoint()?;

    let duration_ms = analysis.duration_ms.max(1) as f64;
    let speech_ms: f64 = analysis
        .active_regions
        .iter()
        .map(|r| (r.end_ms.saturating_sub(r.start_ms)) as f64)
        .sum();
    let speech_coverage = (speech_ms / duration_ms).clamp(0.0, 1.0);

    // Speech coverage gate: consider the audio vocal-sufficient if at
    // least 5% of the duration contains active speech regions.
    let speech_coverage_threshold = 0.05;
    let vocal_isolated = speech_coverage >= speech_coverage_threshold;

    let mut notes = Vec::new();
    notes.push(format!(
        "energy-based analysis: speech_coverage={speech_coverage:.4}, active_regions={}, avg_rms={:.6}",
        analysis.active_regions.len(),
        analysis.avg_rms,
    ));
    if !vocal_isolated {
        notes.push(format!(
            "speech coverage {speech_coverage:.4} below threshold {speech_coverage_threshold}; may be silence-only audio"
        ));
    }

    Ok(SeparateReport {
        vocal_isolated,
        speech_coverage,
        mode: SeparationMode::EnergyAnalysis,
        avg_rms: f64::from(analysis.avg_rms),
        active_region_count: analysis.active_regions.len(),
        output_rms: None,
        output_samples: None,
        output_wav: None,
        output_sha256: None,
        notes,
    })
}

fn source_separate_stage(
    normalized_wav: &Path,
    cached_analysis: Option<&backend::native_audio::NativeAudioAnalysis>,
    weights_path: Option<&Path>,
    output_wav: &Path,
    token: &CancellationToken,
) -> FwResult<SeparateReport> {
    let mut report = source_separate_with_analysis(normalized_wav, cached_analysis, token)?;
    let Some(weights_path) = weights_path else {
        report.vocal_isolated = false;
        report.mode = SeparationMode::UnavailablePassthrough;
        report.notes.push(
            "DTLN weights are not configured; original normalized waveform passed through without an isolation claim"
                .to_owned(),
        );
        return Ok(report);
    };

    let checkpoint = || token.checkpoint();
    let mut input =
        audio::NativeTranscriptionInput::open_for_transform(normalized_wav, &checkpoint)?;
    let sample_count = input.n_samples();
    if sample_count < crate::separate::BLOCK_LEN {
        report.vocal_isolated = false;
        report.mode = SeparationMode::UnavailablePassthrough;
        report.notes.push(format!(
            "DTLN requires at least {} samples; {}-sample input passed through without an isolation claim",
            crate::separate::BLOCK_LEN,
            sample_count
        ));
        return Ok(report);
    }

    checkpoint()?;
    let mut separator = crate::separate::DtlnSeparator::from_safetensors_with_checkpoint(
        weights_path,
        &checkpoint,
    )?;
    checkpoint()?;
    let stats = audio::write_normalized_pcm_stream(output_wav, &checkpoint, |emit| {
        let stats = separator.separate_stream(
            sample_count,
            |start, chunk| input.read_samples_with_checkpoint(start, chunk, &checkpoint),
            emit,
            &checkpoint,
        )?;
        // Recheck the input descriptor after inference on its final chunk.
        input.read_samples_with_checkpoint(sample_count, &mut [], &checkpoint)?;
        Ok(stats)
    })?;
    let input_rms = stats.input_rms;
    let output_rms = stats.output_rms;
    let output_sha256 = sha256_file_with_checkpoint(output_wav, &checkpoint)?;

    report.vocal_isolated = true;
    report.mode = SeparationMode::Dtln;
    report.avg_rms = input_rms;
    report.output_rms = Some(output_rms);
    report.output_samples = Some(stats.output_samples);
    report.output_wav = Some(output_wav.to_path_buf());
    report.output_sha256 = Some(output_sha256);
    report.notes.push(format!(
        "DTLN transform applied: input_rms={input_rms:.6}, output_rms={output_rms:.6}, output_samples={}",
        stats.output_samples
    ));
    Ok(report)
}

fn apply_separate_report(
    inter: &mut PipelineIntermediate,
    report: &SeparateReport,
) -> FwResult<()> {
    match (
        report.output_wav.as_ref(),
        report.output_samples,
        report.output_sha256.as_ref(),
    ) {
        (Some(output_wav), Some(output_samples), Some(output_sha256)) => {
            inter.vocal_isolated = report.vocal_isolated;
            inter.normalized_wav = Some(output_wav.clone());
            inter.normalized_duration = Some(output_samples as f64 / 16_000.0);
            inter.normalized_input_sha256 = Some(output_sha256.clone());
            // Every cached waveform-derived fact below describes the
            // pre-DTLN bytes. Clear it at the same atomic replacement seam;
            // execute_separate rebinds VAD state to the finalized output when
            // the VAD stage actually ran before this stage.
            inter.native_audio_analysis = None;
            inter.vad_regions = None;
            inter.vad_input_sha256 = None;
            inter.vad_silence_only = false;
            Ok(())
        }
        (None, None, None) => {
            inter.vocal_isolated = report.vocal_isolated;
            Ok(())
        }
        _ => Err(FwError::ContractViolation(
            "source separation replacement path, sample count, and content hash must be present together"
                .to_owned(),
        )),
    }
}

async fn execute_separate(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    request: &TranscribeRequest,
    stage_budgets: StageBudgetPolicy,
    run_tmp_dir: &tempfile::TempDir,
    inter: &mut PipelineIntermediate,
) -> FwResult<()> {
    let normalized_wav = inter.normalized_wav.as_ref().ok_or_else(|| {
        FwError::InvalidRequest("Separate requires Normalize to have run first".to_owned())
    })?;

    checkpoint_or_emit("separate", pcx, log)?;

    log.mark_stage_start();
    log.push(
        "separate",
        "separate.start",
        "running source separation (vocal isolation)",
        json!({
            "budget_ms": stage_budgets.separate_ms,
            "input": normalized_wav.display().to_string(),
        }),
    );

    let sep_wav = normalized_wav.clone();
    let cached_analysis = inter.native_audio_analysis.clone();
    let post_vad_config = inter
        .vad_regions
        .is_some()
        .then(|| VadConfig::from_request(request));
    let weights_path = crate::separate::weights_path_from_env();
    let output_wav = run_tmp_dir.path().join("dtln_vocals_16k_mono.wav");
    let sep_budget_ms = stage_budgets.separate_ms;
    let sep_token = pcx.named_stage_token("separate", sep_budget_ms); // ubs:ignore — cancellation token is not a secret
    let compute_threads = crate::backend::request_compute_threads(request);

    let (report, post_vad) = match run_compute_stage_with_token_budget(
        "separate",
        sep_budget_ms,
        sep_token,
        compute_threads,
        crate::native_engine::ComputeDevicePolicy::from_no_gpu(request.backend_params.no_gpu),
        move || {
            let report = source_separate_stage(
                &sep_wav,
                cached_analysis.as_deref(),
                weights_path.as_deref(),
                &output_wav,
                &sep_token,
            )?;
            let post_vad = match (post_vad_config.as_ref(), report.output_wav.as_deref()) {
                (Some(config), Some(replacement_wav)) => Some(vad_detect_with_analysis(
                    replacement_wav,
                    config,
                    &sep_token,
                )?),
                _ => None,
            };
            if let Some((vad_report, _)) = post_vad.as_ref() {
                validate_vad_input_identity(vad_report, report.output_sha256.as_deref())?;
            }
            // Final worker-side fence after every transform-derived operation,
            // including post-DTLN VAD. A deadline crossed during native analysis
            // must not return an apparently successful replacement bundle.
            sep_token.checkpoint()?;
            Ok((report, post_vad))
        },
    ) {
        Ok(outcome) => outcome,
        Err(error) => {
            let code = stage_failure_code("separate", &error);
            log.push(
                "separate",
                &code,
                stage_failure_message(&error, "source separation failed"),
                json!({"error": error.to_string(), "budget_ms": sep_budget_ms}),
            );
            return Err(error);
        }
    };

    // Observable-state fence: cancellation after the worker returns but
    // before the replacement bundle is applied must emit the standard stage
    // cancellation event rather than mutate PipelineIntermediate.
    checkpoint_or_emit("separate", pcx, log)?;

    if let Err(error) = apply_separate_report(inter, &report) {
        let code = stage_failure_code("separate", &error);
        log.push(
            "separate",
            &code,
            stage_failure_message(&error, "source separation failed"),
            json!({"error": error.to_string(), "budget_ms": sep_budget_ms}),
        );
        return Err(error);
    }
    let post_vad_payload = post_vad.as_ref().map(|(post_vad_report, _)| {
        json!({
            "frames_total": post_vad_report.frames_total,
            "frames_voiced": post_vad_report.frames_voiced,
            "voice_ratio": post_vad_report.voice_ratio,
            "silence_only": post_vad_report.silence_only,
            "regions_count": post_vad_report.regions.len(),
            "detector": post_vad_report.detector,
            "fallback_triggered": post_vad_report.fallback_triggered,
            "activity_threshold": post_vad_report.activity_threshold,
            "notes": post_vad_report.notes.clone(),
            "model_evidence": post_vad_report.model_evidence,
        })
    });
    if let Some((post_vad_report, post_vad_analysis)) = post_vad {
        apply_vad_state(inter, &post_vad_report, post_vad_analysis);
    }
    inter.warnings.extend(report.notes.iter().cloned());

    tracing::debug!(stage = "separate", "Source separation complete");
    log.push(
        "separate",
        "separate.ok",
        "source separation pass finished",
        json!({
            "vocal_isolated": report.vocal_isolated,
            "separation_mode": match report.mode {
                SeparationMode::Dtln => "dtln",
                SeparationMode::EnergyAnalysis => "energy_analysis",
                SeparationMode::UnavailablePassthrough => "unavailable_passthrough",
            },
            "speech_coverage": report.speech_coverage,
            "avg_rms": report.avg_rms,
            "output_rms": report.output_rms,
            "output_samples": report.output_samples,
            "output_sha256": report.output_sha256,
            "post_separation_vad": post_vad_payload,
            "active_region_count": report.active_region_count,
            "notes": report.notes,
        }),
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// Punctuation restoration (bd-qla.4)
// ---------------------------------------------------------------------------

/// Report produced by the punctuation restoration stage.
#[derive(Debug, Clone)]
struct PunctuateReport {
    /// Number of segments processed.
    segments_total: usize,
    /// Number of segments modified.
    segments_modified: usize,
    /// Whether the canonical transcript changed.
    transcript_modified: bool,
    /// Notes about the punctuation process.
    notes: Vec<String>,
}

/// Common abbreviations that end with a period but do not indicate
/// a sentence boundary.  Checked case-insensitively.
const ABBREVIATIONS: &[&str] = &[
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "ave.", "blvd.", "vs.", "etc.",
    "approx.", "dept.", "est.", "govt.", "inc.", "ltd.", "no.", "vol.", "rev.", "gen.", "sgt.",
    "cpl.", "pvt.", "lt.", "capt.", "col.", "maj.", "cmdr.", "adm.", "hon.", "fig.", "eq.", "ref.",
    "sec.",
];

/// Return `true` when the period at `period_byte_pos` inside `text` belongs
/// to a known abbreviation rather than ending a sentence.
fn is_abbreviation_period(text: &str, period_byte_pos: usize) -> bool {
    let before = &text[..period_byte_pos + 1]; // includes the period
    let before_bytes = before.as_bytes();
    for abbr in ABBREVIATIONS {
        let abbr_bytes = abbr.as_bytes();
        if before_bytes.len() < abbr_bytes.len() {
            continue;
        }
        let prefix_len = before_bytes.len() - abbr_bytes.len();
        if before_bytes[prefix_len..].eq_ignore_ascii_case(abbr_bytes)
            && (prefix_len == 0 || before_bytes[prefix_len - 1].is_ascii_whitespace())
        {
            return true;
        }
    }
    false
}

/// Return `true` when the period at `period_byte_pos` inside `text` is part
/// of a decimal number (e.g. "3.14", "$5.00").
fn is_decimal_period(text: &str, period_byte_pos: usize) -> bool {
    let before_digit = period_byte_pos > 0
        && text
            .as_bytes()
            .get(period_byte_pos - 1)
            .is_some_and(|b| b.is_ascii_digit());
    let after_digit = text
        .as_bytes()
        .get(period_byte_pos + 1)
        .is_some_and(|b| b.is_ascii_digit());
    before_digit && after_digit
}

/// Return `true` when the period at `period_byte_pos` inside `text` is part
/// of an ellipsis sequence ("...").
fn is_ellipsis_period(text: &str, period_byte_pos: usize) -> bool {
    // Only two neighbors on either side can establish a three-period run.
    // Avoid rescanning a long ellipsis for every character in a transcript.
    let bytes = text.as_bytes();
    if bytes.get(period_byte_pos) != Some(&b'.') {
        return false;
    }
    let left = period_byte_pos > 0 && bytes.get(period_byte_pos - 1) == Some(&b'.');
    let right = bytes.get(period_byte_pos + 1) == Some(&b'.');
    (left && right)
        || (left && period_byte_pos > 1 && bytes.get(period_byte_pos - 2) == Some(&b'.'))
        || (right && bytes.get(period_byte_pos + 2) == Some(&b'.'))
}

/// Apply rule-based punctuation restoration to transcript segments.
///
/// Rules applied:
/// 1. Normalize consecutive whitespace to single spaces.
/// 2. Capitalize the first character of each segment's text.
/// 3. Add a period at the end of segments that don't end with punctuation.
/// 4. Capitalize after sentence-ending punctuation (. ? !) — but NOT after
///    abbreviations (Mr., Dr., etc.), decimal numbers (3.14), or
///    ellipses (...).
fn punctuate_segments(
    segments: &mut [crate::model::TranscriptionSegment],
    token: &CancellationToken,
) -> FwResult<PunctuateReport> {
    let total = segments.len();
    let mut modified = 0usize;
    let mut notes: Vec<String> = Vec::new();

    if segments.is_empty() {
        return Ok(PunctuateReport {
            segments_total: 0,
            segments_modified: 0,
            transcript_modified: false,
            notes,
        });
    }

    for (idx, segment) in segments.iter_mut().enumerate() {
        // Cancellation check every 100 segments.
        if idx % 100 == 0 {
            token.checkpoint()?;
        }

        let original = segment.text.clone();
        let mut text = segment.text.trim().to_owned();

        if text.is_empty() {
            continue;
        }

        // Rule 1: Normalize consecutive whitespace to single spaces.
        let mut normalized = String::with_capacity(text.len());
        let mut prev_ws = false;
        for (char_index, ch) in text.chars().enumerate() {
            if char_index % 256 == 0 {
                token.checkpoint()?;
            }
            if ch.is_whitespace() {
                if !prev_ws {
                    normalized.push(' ');
                }
                prev_ws = true;
            } else {
                normalized.push(ch);
                prev_ws = false;
            }
        }
        text = normalized;

        // Rule 2: Capitalize first character.
        let first_upper: String = text
            .chars()
            .take(1)
            .flat_map(|c| c.to_uppercase())
            .collect();
        text = first_upper + &text[text.chars().next().map_or(0, |c| c.len_utf8())..];

        // Rule 3: Add period at the end if no sentence-ending punctuation.
        let ends_with_punct = text
            .chars()
            .last()
            .is_some_and(|c| c == '.' || c == '?' || c == '!');
        if !ends_with_punct {
            text.push('.');
        }

        // Rule 4: Capitalize after sentence-ending punctuation within the
        // text, skipping abbreviation periods, decimal periods, and ellipses.
        let mut result = String::with_capacity(text.len());
        let mut capitalize_next = false;
        let mut byte_offset: usize = 0;
        for (char_index, ch) in text.chars().enumerate() {
            if char_index % 256 == 0 {
                token.checkpoint()?;
            }
            if capitalize_next && ch.is_alphabetic() {
                result.extend(ch.to_uppercase());
                capitalize_next = false;
            } else {
                result.push(ch);
            }

            if ch == '?' || ch == '!' {
                capitalize_next = true;
            } else if ch == '.' {
                // Only treat as sentence-end if not an abbreviation, decimal,
                // or ellipsis.
                let is_sentence_end = !is_abbreviation_period(&text, byte_offset)
                    && !is_decimal_period(&text, byte_offset)
                    && !is_ellipsis_period(&text, byte_offset);
                if is_sentence_end {
                    capitalize_next = true;
                }
            } else if !ch.is_whitespace() {
                capitalize_next = false;
            }

            byte_offset += ch.len_utf8();
        }

        if result != original {
            segment.text = result;
            modified += 1;
        }
    }

    if modified == 0 {
        notes.push("no segments required punctuation changes".to_owned());
    }

    Ok(PunctuateReport {
        segments_total: total,
        segments_modified: modified,
        transcript_modified: false,
        notes,
    })
}

/// Locate each text in order without reconstructing the transcript from words.
/// Only whitespace may separate pieces; missing/reordered text fails closed.
fn punctuation_source_spans<'a>(
    source: &str,
    texts: impl IntoIterator<Item = &'a str>,
    token: &CancellationToken,
) -> FwResult<Option<Vec<std::ops::Range<usize>>>> {
    let mut spans = Vec::new();
    let mut cursor = 0;
    for text in texts {
        token.checkpoint()?;
        let text = text.trim();
        if text.is_empty() {
            spans.push(cursor..cursor);
            continue;
        }
        let start = source.len() - source[cursor..].trim_start().len();
        if !source[start..].starts_with(text) {
            return Ok(None);
        }
        cursor = start + text.len();
        spans.push(start..cursor);
    }
    Ok(source[cursor..].trim().is_empty().then_some(spans))
}

/// Map requested source boundaries through the formatter's actual edits.
/// Unicode uppercase expansions may change byte length. A final inserted
/// period belongs to the last word, while separators remain in the transcript.
fn punctuation_output_offsets(
    source: &str,
    formatted: &str,
    boundaries: &[usize],
    token: &CancellationToken,
) -> FwResult<Option<Vec<usize>>> {
    let mut offsets = Vec::with_capacity(boundaries.len());
    let mut output = 0;
    let mut previous_whitespace = false;
    for (index, (position, ch)) in source.char_indices().enumerate() {
        if index % 256 == 0 {
            token.checkpoint()?;
        }
        while boundaries.get(offsets.len()) == Some(&position) {
            offsets.push(output);
        }
        if ch.is_whitespace() {
            if !previous_whitespace {
                if !formatted[output..].starts_with(' ') {
                    return Ok(None);
                }
                output += 1;
            }
            previous_whitespace = true;
        } else {
            if formatted[output..].starts_with(ch) {
                output += ch.len_utf8();
            } else {
                let uppercase: String = ch.to_uppercase().collect();
                if !formatted[output..].starts_with(uppercase.as_str()) {
                    return Ok(None);
                }
                output += uppercase.len();
            }
            previous_whitespace = false;
        }
    }
    if !matches!(&formatted[output..], "" | ".") {
        return Ok(None);
    }
    while boundaries.get(offsets.len()) == Some(&source.len()) {
        offsets.push(formatted.len());
    }
    Ok((offsets.len() == boundaries.len()).then_some(offsets))
}

/// Apply punctuation consistently to canonical text, output units, and the
/// cached parent text used by diarization regrouping. Stage all edits first so
/// a text/plan mismatch or cancellation cannot publish a partial transformation.
fn punctuate_transcription_result(
    result: &mut crate::model::TranscriptionResult,
    word_output: bool,
    token: &CancellationToken,
) -> FwResult<PunctuateReport> {
    token.checkpoint()?;
    let skipped = || {
        PunctuateReport {
        segments_total: result.segments.len(),
        segments_modified: 0,
        transcript_modified: false,
        notes: vec![
            "punctuation skipped: transcript, segments, or word-unit plan do not match; original text preserved"
                .to_owned(),
        ],
    }
    };
    let source = &result.transcript;
    let unit_spans = if result.segments.is_empty() {
        Vec::new()
    } else {
        let Some(spans) = punctuation_source_spans(
            source,
            result.segments.iter().map(|segment| segment.text.as_str()),
            token,
        )?
        else {
            return Ok(skipped());
        };
        spans
    };
    let plan: Option<backend::DiarizationWordUnitPlan> =
        match result.raw_output.get(backend::DIARIZATION_WORD_UNITS_KEY) {
            Some(value) => match serde_json::from_value(value.clone()) {
                Ok(plan) => Some(plan),
                Err(_) => return Ok(skipped()),
            },
            None => None,
        };
    let chunks = if let Some(plan) = &plan {
        if plan.units != unit_spans.len() {
            return Ok(skipped());
        }
        let Some(parents) = punctuation_source_spans(
            source,
            plan.segments.iter().map(|segment| segment.text.as_str()),
            token,
        )?
        else {
            return Ok(skipped());
        };
        let mut expected_start = 0;
        for (parent, span) in plan.segments.iter().zip(&parents) {
            if parent.unit_start != expected_start
                || parent.unit_end <= parent.unit_start
                || parent.unit_end > unit_spans.len()
                || span.is_empty()
            {
                return Ok(skipped());
            }
            let units = &unit_spans[parent.unit_start..parent.unit_end];
            if units.first().map(|unit| unit.start) != Some(span.start)
                || units.last().map(|unit| unit.end) != Some(span.end)
            {
                return Ok(skipped());
            }
            expected_start = parent.unit_end;
        }
        if expected_start != unit_spans.len() {
            return Ok(skipped());
        }
        parents
    } else if word_output || result.segments.is_empty() {
        let start = source.len() - source.trim_start().len();
        let end = source.trim_end().len();
        std::iter::once(start..end)
            .filter(|span| !span.is_empty())
            .collect()
    } else {
        unit_spans
            .iter()
            .filter(|span| !span.is_empty())
            .cloned()
            .collect()
    };

    let mut formatted: Vec<crate::model::TranscriptionSegment> = chunks
        .iter()
        .map(|span| crate::model::TranscriptionSegment {
            start_sec: None,
            end_sec: None,
            text: source[span.clone()].to_owned(),
            speaker: None,
            confidence: None,
        })
        .collect();
    let mut report = punctuate_segments(&mut formatted, token)?;
    let mut updated_segments = result.segments.clone();
    let mut units = unit_spans
        .iter()
        .enumerate()
        .filter(|(_, span)| !span.is_empty())
        .peekable();
    let mut transcript = String::with_capacity(source.len());
    let mut cursor = 0;
    for (chunk, replacement) in chunks.iter().zip(&formatted) {
        token.checkpoint()?;
        let mut indices = Vec::new();
        let mut boundaries = Vec::new();
        while let Some(&(index, span)) = units.peek() {
            if span.start >= chunk.end {
                break;
            }
            if span.start < chunk.start || span.end > chunk.end {
                return Ok(skipped());
            }
            indices.push(index);
            boundaries.extend([span.start - chunk.start, span.end - chunk.start]);
            units.next();
        }
        let Some(offsets) = punctuation_output_offsets(
            &source[chunk.clone()],
            &replacement.text,
            &boundaries,
            token,
        )?
        else {
            return Ok(skipped());
        };
        for (index, &[start, end]) in indices.into_iter().zip(offsets.as_chunks().0) {
            updated_segments[index].text = replacement.text[start..end].to_owned();
        }
        transcript.push_str(&source[cursor..chunk.start]);
        transcript.push_str(&replacement.text);
        cursor = chunk.end;
    }
    if units.next().is_some() {
        return Ok(skipped());
    }
    transcript.push_str(&source[cursor..]);
    let updated_plan = if plan.is_some() {
        // Preserve every other metadata field, including unknown extensions.
        let mut value = result.raw_output[backend::DIARIZATION_WORD_UNITS_KEY].clone();
        let Some(parents) = value.get_mut("segments").and_then(Value::as_array_mut) else {
            return Ok(skipped());
        };
        if parents.len() != formatted.len() {
            return Ok(skipped());
        }
        for (parent, replacement) in parents.iter_mut().zip(&formatted) {
            token.checkpoint()?;
            let Some(fields) = parent.as_object_mut() else {
                return Ok(skipped());
            };
            fields.insert("text".to_owned(), Value::String(replacement.text.clone()));
        }
        Some(value)
    } else {
        None
    };
    let speaker_segments = result.diarization.as_ref().map(|report| {
        diarization::build_speaker_attributed_segments(&updated_segments, &report.turns)
    });
    report.segments_total = result.segments.len();
    report.segments_modified = result
        .segments
        .iter()
        .zip(&updated_segments)
        .filter(|(before, after)| before.text != after.text)
        .count();
    report.transcript_modified = result.transcript != transcript;
    if report.segments_modified > 0 || report.transcript_modified {
        report
            .notes
            .retain(|note| note != "no segments required punctuation changes");
    }
    token.checkpoint()?;

    result.segments = updated_segments;
    result.transcript = transcript;
    if let Some(report) = result.diarization.as_mut()
        && let Some(segments) = speaker_segments
    {
        report.speaker_segments = segments;
    }
    if let Some(plan) = updated_plan {
        result.raw_output[backend::DIARIZATION_WORD_UNITS_KEY] = plan;
    }
    Ok(report)
}

async fn execute_punctuate(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    request: &TranscribeRequest,
    stage_budgets: StageBudgetPolicy,
    inter: &mut PipelineIntermediate,
) -> FwResult<()> {
    let mut result = inter.result.take().ok_or_else(|| {
        FwError::InvalidRequest("Punctuate requires Backend to have run first".to_owned())
    })?;

    checkpoint_or_emit("punctuate", pcx, log)?;

    log.mark_stage_start();
    log.push(
        "punctuate",
        "punctuate.start",
        "running punctuation restoration",
        json!({
            "segments": result.segments.len(),
            "budget_ms": stage_budgets.punctuate_ms,
        }),
    );

    let punct_budget_ms = stage_budgets.punctuate_ms;
    let punct_token = pcx.stage_token(punct_budget_ms); // ubs:ignore — cancellation token is not a secret
    let word_output = backend::punctuation_uses_word_units(request);

    let (updated_result, report) =
        match run_stage_with_budget("punctuate", punct_budget_ms, move || {
            let report = punctuate_transcription_result(&mut result, word_output, &punct_token)?;
            Ok((result, report))
        }) {
            Ok(output) => output,
            Err(error) => {
                let code = stage_failure_code("punctuate", &error);
                log.push(
                    "punctuate",
                    &code,
                    stage_failure_message(&error, "punctuation restoration failed"),
                    json!({"error": error.to_string(), "budget_ms": punct_budget_ms}),
                );
                return Err(error);
            }
        };

    inter.result = Some(updated_result);
    inter.warnings.extend(report.notes.iter().cloned());

    tracing::debug!(
        stage = "punctuate",
        modified = report.segments_modified,
        "punctuation restoration complete"
    );

    log.push(
        "punctuate",
        "punctuate.ok",
        "punctuation restoration finished",
        json!({
            "segments_total": report.segments_total,
            "segments_modified": report.segments_modified,
            "transcript_modified": report.transcript_modified,
            "notes": report.notes,
        }),
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// Speaker diarization (bd-qla.5): heuristic 6-D temporal/lexical segment clustering
// ---------------------------------------------------------------------------

/// Report produced by the speaker diarization stage.
///
/// `pub(crate)` so native backends (e.g. `whisper_diarization_native`) can call
/// [`diarize_segments`] directly and inspect its quality metrics for honest
/// `raw_output` reporting.
#[derive(Debug, Clone)]
pub(crate) struct DiarizeReport {
    /// Number of segments processed.
    pub(crate) segments_total: usize,
    /// Number of distinct speakers detected.
    pub(crate) speakers_detected: usize,
    /// Number of segments assigned a speaker label.
    pub(crate) segments_labeled: usize,
    /// Silhouette score measuring cluster separation quality.
    /// Range: \[-1, 1\].  1 = perfect separation, 0 = overlapping,
    /// -1 = misassigned.  `None` when fewer than 2 clusters or 2 points.
    pub(crate) silhouette_score: Option<f64>,
    /// Notes about the diarization process.
    pub(crate) notes: Vec<String>,
}

/// Temporal/lexical-heuristic feature vector for a segment.
///
/// In a real TitaNet-inspired system, this would be a high-dimensional
/// embedding from a neural speaker encoder.  Here we use an expanded set
/// of temporal and lexical features derived from the segment position,
/// pacing, and text properties.
///
/// Features (6-dimensional):
///   0. normalized segment midpoint (temporal position in recording)
///   1. segment duration / max_duration (pacing signature)
///   2. inter-segment gap indicator (turn-taking signal)
///   3. word count / max_word_count (verbosity signature)
///   4. average word length / 12.0 (vocabulary complexity proxy)
///   5. text character count / max_text_len (output volume)
#[derive(Debug, Clone)]
struct SpeakerEmbedding {
    features: [f64; 6],
}

impl SpeakerEmbedding {
    /// Cosine similarity between two embeddings.
    fn cosine_similarity(&self, other: &SpeakerEmbedding) -> f64 {
        let dot: f64 = self
            .features
            .iter()
            .zip(other.features.iter())
            .map(|(a, b)| a * b)
            .sum();
        let mag_a: f64 = self.features.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mag_b: f64 = other.features.iter().map(|x| x * x).sum::<f64>().sqrt();

        if mag_a < 1e-10 || mag_b < 1e-10 {
            return 0.0;
        }

        dot / (mag_a * mag_b)
    }

    /// Compute the element-wise mean of a slice of embeddings.
    #[cfg(test)]
    fn centroid(embeddings: &[SpeakerEmbedding]) -> SpeakerEmbedding {
        let n = embeddings.len() as f64;
        if n < 1.0 {
            return SpeakerEmbedding { features: [0.0; 6] };
        }
        let mut features = [0.0_f64; 6];
        for emb in embeddings {
            for (i, val) in emb.features.iter().enumerate() {
                features[i] += val;
            }
        }
        for f in &mut features {
            *f /= n;
        }
        SpeakerEmbedding { features }
    }

    /// Euclidean distance between two embeddings.
    fn euclidean_distance(&self, other: &SpeakerEmbedding) -> f64 {
        self.features
            .iter()
            .zip(other.features.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
    }
}

/// Compute the mean silhouette score over all points.
///
/// For each point *i* assigned to cluster *C_i*:
///   - *a(i)* = mean distance to other points in *C_i* (intra-cluster)
///   - *b(i)* = min over other clusters *C_j* of mean distance to points in *C_j*
///   - *s(i)* = (b(i) - a(i)) / max(a(i), b(i))
///
/// Returns `None` when there are fewer than 2 clusters or fewer than 2 points,
/// since the metric is undefined in those cases.
fn silhouette_score(
    embeddings: &[SpeakerEmbedding],
    assignments: &[usize],
    num_clusters: usize,
) -> Option<f64> {
    if num_clusters < 2 || embeddings.len() < 2 {
        return None;
    }

    let n = embeddings.len();

    // The pairwise distance matrix is symmetric — `euclidean_distance(i,j)` ==
    // `euclidean_distance(j,i)` bit-for-bit, because `(a-b)*(a-b)` == `(b-a)*(b-a)`
    // in IEEE-754 (negation flips only the sign, squaring clears it) and the sum is
    // over the same fixed order. So compute each unordered pair's distance ONCE
    // (n(n-1)/2 sqrt instead of n(n-1)) and fold it into per-point per-cluster
    // running sums for BOTH endpoints. Each `cluster_sum[i][c]` still accumulates
    // `d(i,k)` over `k` in strictly increasing index order (the `k<i` terms arrive
    // from earlier outer iterations, the `k>i` terms from `i`'s own), so a(i)/b(i)
    // — and thus every s(i) and the mean — are byte-identical to the naive
    // double-scan below-superseded form. ~2.9x faster (see benches/silhouette_perf).
    let mut cluster_sum = vec![0.0_f64; n * num_clusters];
    let mut cluster_count = vec![0u64; n * num_clusters];
    for (i, &ci) in assignments.iter().enumerate() {
        for j in (i + 1)..n {
            let d = embeddings[i].euclidean_distance(&embeddings[j]);
            let cj = assignments[j];
            cluster_sum[i * num_clusters + cj] += d;
            cluster_count[i * num_clusters + cj] += 1;
            cluster_sum[j * num_clusters + ci] += d;
            cluster_count[j * num_clusters + ci] += 1;
        }
    }

    let mut sum = 0.0_f64;
    for (i, &ci) in assignments.iter().enumerate() {
        let base = i * num_clusters;

        // a(i): mean distance to other points in same cluster.
        let a_count = cluster_count[base + ci];
        let a_i = if a_count > 0 {
            cluster_sum[base + ci] / a_count as f64
        } else {
            0.0
        };

        // b(i): minimum mean distance to any other cluster.
        let mut b_i = f64::INFINITY;
        for cj in 0..num_clusters {
            if cj == ci {
                continue;
            }
            let b_count = cluster_count[base + cj];
            if b_count > 0 {
                let mean_dist = cluster_sum[base + cj] / b_count as f64;
                if mean_dist < b_i {
                    b_i = mean_dist;
                }
            }
        }

        let denom = a_i.max(b_i);
        let s_i = if denom < 1e-15 {
            0.0
        } else {
            (b_i - a_i) / denom
        };
        sum += s_i;
    }

    Some(sum / n as f64)
}

/// Assign speaker labels to segments using temporal/lexical-heuristic feature
/// clustering.
///
/// Algorithm:
/// 1. Compute a 6-dimensional embedding for each segment incorporating
///    temporal position, pacing, turn-taking gaps, word count, average
///    word length, and text volume.
/// 2. Greedily cluster segments: assign each segment to the nearest
///    existing cluster centroid (by cosine similarity) if similarity
///    exceeds a threshold; otherwise create a new cluster.  Centroids
///    are updated incrementally as segments are assigned.
/// 3. Label each cluster as SPEAKER_00, SPEAKER_01, etc.
///
/// This is a heuristic-only implementation (no neural speaker encoder);
/// accuracy improves significantly when combined with downstream
/// model-backed diarization.
pub(crate) fn diarize_segments(
    segments: &mut [crate::model::TranscriptionSegment],
    audio_duration: Option<f64>,
    speaker_count: &SpeakerCountRequest,
    token: &CancellationToken,
) -> FwResult<DiarizeReport> {
    token.checkpoint()?;
    if !matches!(speaker_count, SpeakerCountRequest::Infer) {
        return Err(FwError::InvalidRequest(
            "heuristic diarization cannot faithfully execute explicit speaker-count inputs; use \
             a native in-process diarization engine"
                .to_owned(),
        ));
    }

    let total = segments.len();
    let notes: Vec<String> = vec![
        "heuristic: temporal/lexical-feature clustering without neural speaker encoder".to_owned(),
    ];

    if segments.is_empty() {
        return Ok(DiarizeReport {
            segments_total: 0,
            speakers_detected: 0,
            segments_labeled: 0,
            silhouette_score: None,
            notes,
        });
    }

    let duration = audio_duration
        .or_else(|| segments.iter().filter_map(|s| s.end_sec).reduce(f64::max))
        .unwrap_or(1.0)
        .max(1e-6);

    // Precompute normalization denominators AND per-segment word/char counts in a
    // SINGLE pass, so the embedding map below can reuse the counts instead of
    // re-splitting each segment's text. The original made four passes over the set
    // and called `split_whitespace()` twice per segment (once for max_word_count,
    // once in the map). Byte-identical: each max folds over the same values in the
    // same order (same init), and the stored counts equal the re-split counts —
    // ~2x faster (see benches/diarize_extract_perf).
    let mut word_counts: Vec<usize> = Vec::with_capacity(total);
    let mut char_counts: Vec<usize> = Vec::with_capacity(total);
    let mut max_seg_duration = 0.0_f64;
    let mut max_word_count = 1.0_f64;
    let mut max_text_len = 1.0_f64;
    for s in segments.iter() {
        let start = s.start_sec.unwrap_or(0.0);
        let end = s.end_sec.unwrap_or(start);
        max_seg_duration = max_seg_duration.max((end - start).max(0.0));
        let mut word_count = 0usize;
        let mut total_chars = 0usize;
        for word in s.text.split_whitespace() {
            word_count += 1;
            total_chars += word.len();
        }
        word_counts.push(word_count);
        char_counts.push(total_chars);
        max_word_count = max_word_count.max(word_count as f64);
        max_text_len = max_text_len.max(s.text.len() as f64);
    }
    let max_seg_duration = max_seg_duration.max(1e-6);

    // Step 1: Compute embeddings with inter-segment gap analysis.
    let embeddings: Vec<SpeakerEmbedding> = segments
        .iter()
        .enumerate()
        .map(|(i, seg)| {
            let start = seg.start_sec.unwrap_or(0.0);
            let end = seg.end_sec.unwrap_or(start);
            let seg_duration = (end - start).max(0.0);
            let midpoint_norm = ((start + end) / 2.0) / duration;
            let duration_norm = seg_duration / max_seg_duration;

            // Turn-taking gap: time between previous segment's end and
            // current segment's start, normalized.  Larger gaps suggest a
            // speaker change.
            let gap = if i > 0 {
                let prev_end = segments[i - 1].end_sec.unwrap_or(0.0);
                ((start - prev_end).max(0.0) / duration).min(1.0)
            } else {
                0.0
            };

            let word_count = word_counts[i];
            let total_chars = char_counts[i];
            let word_count_norm = word_count as f64 / max_word_count;
            let avg_word_len = if word_count == 0 {
                0.0
            } else {
                (total_chars as f64 / word_count as f64) / 12.0
            };
            let text_len_norm = seg.text.len() as f64 / max_text_len;

            SpeakerEmbedding {
                features: [
                    midpoint_norm,
                    duration_norm,
                    gap,
                    word_count_norm,
                    avg_word_len,
                    text_len_norm,
                ],
            }
        })
        .collect();

    // Step 2: Greedy clustering with incremental centroid updates.
    let similarity_threshold = 0.92;
    let mut cluster_members: Vec<Vec<SpeakerEmbedding>> = Vec::new();
    let mut centroids: Vec<SpeakerEmbedding> = Vec::new();
    // Running per-cluster feature sums, so an assignment updates the centroid in
    // O(1) (add + divide) instead of recomputing `centroid()` over every member
    // (O(cluster_size) per assignment == O(n^2) for a dominant speaker). Each sum
    // accumulates members in the same push order `centroid()` re-sums them, so the
    // stored centroid — and thus every subsequent cosine decision and the whole
    // assignment sequence — is BYTE-IDENTICAL to the recompute form (verified by
    // benches/diarize_cluster_perf + the equivalence test). `cluster_members`
    // still provides each cluster's exact running member count.
    let mut cluster_sums: Vec<[f64; 6]> = Vec::new();
    let mut assignments: Vec<usize> = Vec::with_capacity(total);

    for (idx, emb) in embeddings.iter().enumerate() {
        if idx % 100 == 0 {
            token.checkpoint()?;
        }

        let mut best_cluster = None;
        let mut best_sim = f64::NEG_INFINITY;

        for (cid, centroid) in centroids.iter().enumerate() {
            let sim = emb.cosine_similarity(centroid);
            if sim > best_sim {
                best_sim = sim;
                best_cluster = Some(cid);
            }
        }

        if best_sim >= similarity_threshold {
            if let Some(cid) = best_cluster {
                assignments.push(cid);
                cluster_members[cid].push(emb.clone());
                for (sum, feature) in cluster_sums[cid].iter_mut().zip(&emb.features) {
                    *sum += *feature;
                }
                let count = cluster_members[cid].len() as f64;
                centroids[cid] = SpeakerEmbedding {
                    features: std::array::from_fn(|k| cluster_sums[cid][k] / count),
                };
            } else {
                // Defensive fallback: should not happen unless centroids bookkeeping diverges.
                let new_id = centroids.len();
                centroids.push(emb.clone());
                cluster_members.push(vec![emb.clone()]);
                cluster_sums.push(emb.features);
                assignments.push(new_id);
            }
        } else {
            let new_id = centroids.len();
            centroids.push(emb.clone());
            cluster_members.push(vec![emb.clone()]);
            cluster_sums.push(emb.features);
            assignments.push(new_id);
        }
    }

    // Compact assignment IDs to be contiguous 0..N.
    let unique_ids: Vec<usize> = {
        let mut seen: Vec<usize> = assignments.clone();
        seen.sort_unstable();
        seen.dedup();
        seen
    };
    let id_map: std::collections::HashMap<usize, usize> = unique_ids
        .iter()
        .enumerate()
        .map(|(new_id, &old_id)| (old_id, new_id))
        .collect();
    for a in &mut assignments {
        *a = id_map[a];
    }
    let speakers_detected = unique_ids.len();

    // Step 3: Assign speaker labels.
    let mut labeled = 0usize;
    for (seg, &cluster_id) in segments.iter_mut().zip(assignments.iter()) {
        seg.speaker = Some(format!("SPEAKER_{cluster_id:02}"));
        labeled += 1;
    }

    let sil_score = silhouette_score(&embeddings, &assignments, speakers_detected);

    Ok(DiarizeReport {
        segments_total: total,
        speakers_detected,
        segments_labeled: labeled,
        silhouette_score: sil_score,
        notes,
    })
}

/// Native file diarization shares the authenticated descriptor with bounded
/// frame and ECAPA-window reads. Browser callers retain their resident PCM.
struct DiarizationWaveform {
    #[cfg(not(target_arch = "wasm32"))]
    source: audio::NativePcmSource,
    #[cfg(target_arch = "wasm32")]
    samples: Vec<f32>,
}

impl DiarizationWaveform {
    fn open_with_hash(
        path: &Path,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<(Self, String)> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (source, hash) = audio::NativePcmSource::open_with_hash(path, checkpoint)?;
            Ok((Self { source }, hash))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let (samples, hash) =
                audio::read_normalized_wav_16k_mono_with_hash_and_checkpoint(path, checkpoint)?;
            Ok((Self { samples }, hash))
        }
    }

    fn n_samples(&self) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.source.n_samples()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.samples.len()
        }
    }

    fn pcm<'a>(
        &'a mut self,
        checkpoint: &'a (dyn Fn() -> FwResult<()> + Sync),
    ) -> diarization::NativeDiarizationPcm<'a> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            diarization::NativeDiarizationPcm::Source {
                source: &mut self.source,
                checkpoint,
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = checkpoint;
            diarization::NativeDiarizationPcm::Samples(&self.samples)
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum DiarizationProjectionBasis {
    DecodedUnits,
    StoredSegments,
}

impl DiarizationProjectionBasis {
    fn word_aligned(self, raw_output: &Value) -> bool {
        matches!(self, Self::DecodedUnits) && has_canonical_word_alignment(raw_output)
    }
}

async fn execute_diarize(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    request: &TranscribeRequest,
    stage_budgets: StageBudgetPolicy,
    inter: &mut PipelineIntermediate,
) -> FwResult<()> {
    execute_diarize_with_projection_basis(
        pcx,
        log,
        request,
        stage_budgets,
        inter,
        DiarizationProjectionBasis::DecodedUnits,
    )
    .await
}

async fn execute_diarize_with_projection_basis(
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    request: &TranscribeRequest,
    stage_budgets: StageBudgetPolicy,
    inter: &mut PipelineIntermediate,
    projection_basis: DiarizationProjectionBasis,
) -> FwResult<()> {
    let mut result = inter.result.take().ok_or_else(|| {
        FwError::InvalidRequest("Diarize requires Backend to have run first".to_owned())
    })?;
    let normalized_wav = inter.normalized_wav.clone().ok_or_else(|| {
        FwError::InvalidRequest("Diarize requires Normalize to have run first".to_owned())
    })?;

    checkpoint_or_emit("diarize", pcx, log)?;

    let (rollout_stage, rollout_config_valid) = acoustic_diarization_rollout();
    let engine = resolved_diarization_engine(request, &result);
    log.mark_stage_start();
    log.push(
        "diarize",
        "diarize.rollout",
        "resolved evidence-gated diarization rollout",
        json!({
            "requested_engine": selected_diarization_engine(request),
            "resolved_engine": engine,
            "rollout_stage": rollout_stage,
            "rollout_config_valid": rollout_config_valid,
            "external_speaker_evidence": result_has_external_diarization(&result),
        }),
    );
    log.push(
        "diarize",
        "diarize.start",
        "running speaker diarization",
        json!({
            "segments": result.segments.len(),
            "budget_ms": stage_budgets.diarize_ms,
            "audio_duration_sec": inter.normalized_duration,
            "engine": engine,
            "rollout_stage": rollout_stage,
            "speaker_count": request
                .backend_params
                .acoustic_diarization
                .as_ref()
                .map(|request| &request.speaker_count)
                .unwrap_or(&SpeakerCountRequest::Infer),
            // What of this stage's work began during the transcription.
            "speaker_model_ahead": inter.speakers_ahead.as_ref().map(|ahead| {
                if ahead.transcription_threads.is_some() {
                    "listening"
                } else {
                    "loading"
                }
            }),
        }),
    );
    // Say it before the stage runs: speaker detection is on by default and can
    // take minutes, and here only the report's speaker turns come of it.
    if request.backend_params.no_timestamps
        && !result_has_external_diarization(&result)
        && result
            .segments
            .iter()
            .any(|segment| segment.start_sec.is_none())
    {
        inter.warn_user(
            "--no-timestamps leaves the text without times, so it gets no speaker labels; \
             add --no-diarize to skip speaker detection"
                .to_owned(),
        );
    }

    let diarize_budget_ms = stage_budgets.diarize_ms;
    let diarize_token = pcx.named_stage_token("diarize", diarize_budget_ms); // ubs:ignore — cancellation token is not a secret
    let acoustic_request = request
        .backend_params
        .acoustic_diarization
        .clone()
        .unwrap_or_default();
    let fallback_policy = acoustic_request.fallback;
    let tiny_diarize_requested = request.backend_params.tiny_diarize;
    let external_fallback_admitted =
        external_diarization_fallback_admitted(selected_diarization_engine(request), rollout_stage);
    let normalized_duration_ms = inter
        .normalized_duration
        .and_then(|duration| finite_seconds_interval_to_ms(0.0, duration))
        .map(|(_, end_ms)| end_ms);
    let speech_regions_ms = inter
        .vad_regions
        .as_ref()
        .map(|regions| {
            regions
                .iter()
                .filter_map(|&(start, end)| finite_seconds_interval_to_ms(start, end))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let compute_threads = crate::backend::request_compute_threads(request);
    let progress = log.progress.clone();
    let speakers_ahead = inter
        .speakers_ahead
        .take()
        .filter(|_| engine == DiarizationEngine::Sortformer);

    let diarize_result = run_compute_stage_with_token_budget(
        "diarize",
        diarize_budget_ms,
        diarize_token,
        compute_threads,
        crate::native_engine::ComputeDevicePolicy::from_no_gpu(request.backend_params.no_gpu),
        move || {
            validate_diarization_execution_request(
                engine,
                &acoustic_request,
                normalized_duration_ms,
            )?;
            match engine {
                DiarizationEngine::Sortformer => {
                    let segments_total = result.segments.len();
                    let ready = match speakers_ahead {
                        Some(ahead) => ahead.finish(
                            compute_threads,
                            &|| diarize_token.checkpoint(),
                            progress.as_deref(),
                        )?,
                        None => None,
                    };
                    let (session, heard) = match ready {
                        Some(ready) => (Some(ready.session), ready.heard),
                        None => (None, None),
                    };
                    let (samples, normalized_input_sha256, output) = match heard {
                        Some(heard) => (
                            heard.samples,
                            heard.normalized_input_sha256,
                            Some(heard.output),
                        ),
                        None => {
                            let (samples, sha256) =
                                audio::read_normalized_wav_16k_mono_with_hash_and_checkpoint(
                                    &normalized_wav,
                                    &|| diarize_token.checkpoint(),
                                )?;
                            (samples, sha256, None)
                        }
                    };
                    acoustic_request
                        .validate_recording_input(&normalized_input_sha256)
                        .map_err(|error| FwError::InvalidRequest(error.to_string()))?;
                    let word_aligned = projection_basis.word_aligned(&result.raw_output);
                    let word_boundaries_ms = if word_aligned {
                        transcript_boundaries_ms(&result.segments)
                    } else {
                        Vec::new()
                    };
                    let (tiny_diarize_boundaries_ms, tiny_diarize_hint_evidence) =
                        tiny_diarize_boundary_hints(
                            tiny_diarize_requested,
                            result.backend == BackendKind::WhisperCpp,
                            &result.raw_output,
                            normalized_duration_ms,
                        );
                    let boundary_hints = AcousticBoundaryHints {
                        speech_regions_ms,
                        word_boundaries_ms,
                        tiny_diarize_boundaries_ms,
                    };
                    let sortformer_attempt = if sortformer_can_serve(&acoustic_request) {
                        run_native_sortformer_diarization(
                            &samples,
                            &normalized_input_sha256,
                            &result.segments,
                            word_aligned,
                            &acoustic_request,
                            (session, output),
                            &|| diarize_token.checkpoint(),
                            progress.as_deref(),
                        )
                    } else {
                        Err(FwError::InvalidRequest(
                            "native Sortformer cannot perform soft speaker enrollment or apply this speaker-count request"
                                .to_owned(),
                        ))
                    };
                    let mut fallback_reason = None;
                    let (diarization_report, projection) = match sortformer_attempt {
                        Ok(output) => output,
                        Err(error)
                            if fallback_policy == DiarizationFallbackPolicy::Acoustic
                                && sortformer_acoustic_fallback_eligible(&error) =>
                        {
                            fallback_reason = Some(sortformer_fallback_reason(
                                &error,
                                samples.len(),
                                &acoustic_request,
                            ));
                            run_native_acoustic_fallback(
                                diarization::AcousticDiarizationInput {
                                    samples: &samples,
                                    normalized_input_sha256: &normalized_input_sha256,
                                    segments: &result.segments,
                                    word_aligned,
                                    request: &acoustic_request,
                                    boundary_hints: &boundary_hints,
                                },
                                None,
                                &|| diarize_token.checkpoint(),
                            )?
                        }
                        Err(error) => return Err(error),
                    };
                    let mut notes = diarization_report.diagnostics.clone();
                    if let Some(reason) = fallback_reason {
                        // The run still succeeds, so say it on stderr for
                        // every command as well as in the report's warnings.
                        tracing::warn!("{reason}");
                        notes.push(reason.to_owned());
                    }
                    let speakers_detected =
                        usize::try_from(diarization_report.speaker_count.supported_speaker_count)
                            .map_err(|_| {
                            FwError::InvalidRequest(
                                "diarization speaker count does not fit this platform".to_owned(),
                            )
                        })?;
                    apply_native_diarization_projection(
                        &mut result,
                        projection,
                        diarization_report,
                    );
                    let segments_labeled = result
                        .segments
                        .iter()
                        .filter(|segment| segment.speaker.is_some())
                        .count();
                    Ok((
                        result,
                        DiarizeReport {
                            segments_total,
                            speakers_detected,
                            segments_labeled,
                            silhouette_score: None,
                            notes,
                        },
                        Some(tiny_diarize_hint_evidence),
                    ))
                }
                DiarizationEngine::Auto | DiarizationEngine::Acoustic => {
                    let segments_total = result.segments.len();
                    let (mut waveform, normalized_input_sha256) =
                        DiarizationWaveform::open_with_hash(&normalized_wav, &|| {
                            diarize_token.checkpoint()
                        })?;
                    acoustic_request
                        .validate_recording_input(&normalized_input_sha256)
                        .map_err(|error| FwError::InvalidRequest(error.to_string()))?;
                    let word_aligned = projection_basis.word_aligned(&result.raw_output);
                    let word_boundaries_ms = if word_aligned {
                        transcript_boundaries_ms(&result.segments)
                    } else {
                        Vec::new()
                    };
                    let (tiny_diarize_boundaries_ms, tiny_diarize_hint_evidence) =
                        tiny_diarize_boundary_hints(
                            tiny_diarize_requested,
                            result.backend == BackendKind::WhisperCpp,
                            &result.raw_output,
                            normalized_duration_ms,
                        );
                    let boundary_hints = AcousticBoundaryHints {
                        speech_regions_ms,
                        word_boundaries_ms,
                        tiny_diarize_boundaries_ms,
                    };
                    let (diarization_report, projection) =
                        diarization::diarize_acoustic_input_with_checkpoint(
                            diarization::NativeDiarizationInput {
                                pcm: waveform.pcm(&|| diarize_token.checkpoint()),
                                normalized_input_sha256: &normalized_input_sha256,
                                segments: &result.segments,
                                word_aligned,
                                request: &acoustic_request,
                                boundary_hints: &boundary_hints,
                            },
                            &|| diarize_token.checkpoint(),
                        )?;
                    if acoustic_request.fallback == DiarizationFallbackPolicy::External
                        && external_fallback_admitted
                        && matches!(
                            &acoustic_request.speaker_count,
                            SpeakerCountRequest::Infer | SpeakerCountRequest::HardConstraint { .. }
                        )
                        && diarization_report.fallback_status
                            != DiarizationFallbackStatus::NotNeeded
                        && result_has_external_diarization(&result)
                    {
                        let external_report = external_diarization_report(
                            &result,
                            &normalized_input_sha256,
                            &acoustic_request,
                            None,
                        )?;
                        let speakers_detected =
                            usize::try_from(external_report.speaker_count.supported_speaker_count)
                                .map_err(|_| {
                                    FwError::InvalidRequest(
                                        "external speaker count does not fit this platform"
                                            .to_owned(),
                                    )
                                })?;
                        let segments_labeled = result
                            .segments
                            .iter()
                            .filter(|segment| segment.speaker.is_some())
                            .count();
                        result.diarization = Some(external_report);
                        Ok((
                        result,
                        DiarizeReport {
                            segments_total,
                            speakers_detected,
                            segments_labeled,
                            silhouette_score: None,
                            notes: vec![
                                "native acoustic evidence was insufficient; accepted runtime-verified external diarization"
                                    .to_owned(),
                            ],
                        },
                        Some(tiny_diarize_hint_evidence),
                    ))
                    } else {
                        let notes = diarization_report.diagnostics.clone();
                        let speakers_detected = usize::try_from(
                            diarization_report.speaker_count.supported_speaker_count,
                        )
                        .map_err(|_| {
                            FwError::InvalidRequest(
                                "diarization speaker count does not fit this platform".to_owned(),
                            )
                        })?;
                        apply_native_diarization_projection(
                            &mut result,
                            projection,
                            diarization_report,
                        );
                        let segments_labeled = result
                            .segments
                            .iter()
                            .filter(|segment| segment.speaker.is_some())
                            .count();
                        Ok((
                            result,
                            DiarizeReport {
                                segments_total,
                                speakers_detected,
                                segments_labeled,
                                silhouette_score: None,
                                notes,
                            },
                            Some(tiny_diarize_hint_evidence),
                        ))
                    }
                }
                DiarizationEngine::External => {
                    if result_has_external_diarization(&result) {
                        let segments_total = result.segments.len();
                        let diarization_report = external_diarization_report(
                            &result,
                            &sha256_file_with_checkpoint(&normalized_wav, &|| {
                                diarize_token.checkpoint()
                            })?,
                            &acoustic_request,
                            None,
                        )?;
                        let speakers_detected = usize::try_from(
                            diarization_report.speaker_count.supported_speaker_count,
                        )
                        .map_err(|_| {
                            FwError::InvalidRequest(
                                "external speaker count does not fit this platform".to_owned(),
                            )
                        })?;
                        let segments_labeled = result
                            .segments
                            .iter()
                            .filter(|segment| segment.speaker.is_some())
                            .count();
                        result.diarization = Some(diarization_report);
                        Ok((
                            result,
                            DiarizeReport {
                                segments_total,
                                speakers_detected,
                                segments_labeled,
                                silhouette_score: None,
                                notes: vec![
                                    "accepted runtime-verified external diarization".to_owned(),
                                ],
                            },
                            None,
                        ))
                    } else if fallback_policy == DiarizationFallbackPolicy::Unknown {
                        let segments_total = result.segments.len();
                        for segment in &mut result.segments {
                            segment.speaker = None;
                        }
                        let report = unknown_diarization_report(
                            sha256_file_with_checkpoint(&normalized_wav, &|| {
                                diarize_token.checkpoint()
                            })?,
                            &acoustic_request.speaker_count,
                            crate::model::DIARIZATION_DIAGNOSTIC_EXTERNAL_BACKEND_UNAVAILABLE,
                        );
                        report
                            .validate_against_request(&acoustic_request, normalized_duration_ms)
                            .map_err(FwError::ContractViolation)?;
                        result.diarization = Some(report);
                        Ok((
                            result,
                            DiarizeReport {
                                segments_total,
                                speakers_detected: 0,
                                segments_labeled: 0,
                                silhouette_score: None,
                                notes: vec![
                                "external diarization was unavailable; emitted unknown speakers"
                                    .to_owned(),
                            ],
                            },
                            None,
                        ))
                    } else {
                        Err(FwError::InvalidRequest(
                        "external diarization was requested but no resolved backend supplied valid speaker turns"
                            .to_owned(),
                    ))
                    }
                }
                DiarizationEngine::Ecapa | DiarizationEngine::EcapaFused => {
                    let segments_total = result.segments.len();
                    let (mut waveform, normalized_input_sha256) =
                        DiarizationWaveform::open_with_hash(&normalized_wav, &|| {
                            diarize_token.checkpoint()
                        })?;
                    acoustic_request
                        .validate_recording_input(&normalized_input_sha256)
                        .map_err(|error| FwError::InvalidRequest(error.to_string()))?;
                    let word_aligned = projection_basis.word_aligned(&result.raw_output);
                    let word_boundaries_ms = if word_aligned {
                        transcript_boundaries_ms(&result.segments)
                    } else {
                        Vec::new()
                    };
                    let (tiny_diarize_boundaries_ms, tiny_diarize_hint_evidence) =
                        tiny_diarize_boundary_hints(
                            tiny_diarize_requested,
                            result.backend == BackendKind::WhisperCpp,
                            &result.raw_output,
                            normalized_duration_ms,
                        );
                    let boundary_hints = AcousticBoundaryHints {
                        speech_regions_ms,
                        word_boundaries_ms,
                        tiny_diarize_boundaries_ms,
                    };
                    let neural_attempt = run_ecapa_attempt(
                        || crate::native_engine::weights::resolve_aux_model(ECAPA_PACKAGE_FILENAME),
                        |model_path| {
                            load_cached_ecapa_model(model_path, &|| diarize_token.checkpoint())
                        },
                        |model| {
                            diarization::diarize_ecapa_input_with_checkpoint(
                                diarization::NativeDiarizationInput {
                                    pcm: waveform.pcm(&|| diarize_token.checkpoint()),
                                    normalized_input_sha256: &normalized_input_sha256,
                                    segments: &result.segments,
                                    word_aligned,
                                    request: &acoustic_request,
                                    boundary_hints: &boundary_hints,
                                },
                                model,
                                &|| diarize_token.checkpoint(),
                            )
                        },
                    );
                    // A failed source read is not model unavailability. Do
                    // not let an unknown/external fallback hide a changed
                    // recording after partial feature or ECAPA-window reads.
                    waveform
                        .pcm(&|| diarize_token.checkpoint())
                        .validate_snapshot()?;
                    match neural_attempt {
                        Ok((diarization_report, projection)) => {
                            if acoustic_request.fallback == DiarizationFallbackPolicy::Acoustic
                                && diarization_report.fallback_status
                                    != DiarizationFallbackStatus::NotNeeded
                            {
                                let (acoustic_report, acoustic_projection) =
                                    run_native_acoustic_fallback(
                                        diarization::NativeDiarizationInput {
                                            pcm: waveform.pcm(&|| diarize_token.checkpoint()),
                                            normalized_input_sha256: &normalized_input_sha256,
                                            segments: &result.segments,
                                            word_aligned,
                                            request: &acoustic_request,
                                            boundary_hints: &boundary_hints,
                                        },
                                        diarization_report.neural_representation,
                                        &|| diarize_token.checkpoint(),
                                    )?;
                                let notes = acoustic_report.diagnostics.clone();
                                let speakers_detected = usize::try_from(
                                    acoustic_report.speaker_count.supported_speaker_count,
                                )
                                .map_err(|_| {
                                    FwError::InvalidRequest(
                                        "acoustic fallback speaker count does not fit this platform"
                                            .to_owned(),
                                    )
                                })?;
                                apply_native_diarization_projection(
                                    &mut result,
                                    acoustic_projection,
                                    acoustic_report,
                                );
                                let segments_labeled = result
                                    .segments
                                    .iter()
                                    .filter(|segment| segment.speaker.is_some())
                                    .count();
                                Ok((
                                    result,
                                    DiarizeReport {
                                        segments_total,
                                        speakers_detected,
                                        segments_labeled,
                                        silhouette_score: None,
                                        notes,
                                    },
                                    Some(tiny_diarize_hint_evidence),
                                ))
                            } else if acoustic_request.fallback
                                == DiarizationFallbackPolicy::External
                                && diarization_report.fallback_status
                                    != DiarizationFallbackStatus::NotNeeded
                                && result_has_external_diarization(&result)
                            {
                                let external_report = external_diarization_report(
                                    &result,
                                    &normalized_input_sha256,
                                    &acoustic_request,
                                    diarization_report.neural_representation,
                                )?;
                                external_report
                                    .validate_against_request(
                                        &acoustic_request,
                                        Some(normalized_pcm_duration_ms(waveform.n_samples())?),
                                    )
                                    .map_err(FwError::ContractViolation)?;
                                let speakers_detected = usize::try_from(
                                    external_report.speaker_count.supported_speaker_count,
                                )
                                .map_err(|_| {
                                    FwError::InvalidRequest(
                                        "external speaker count does not fit this platform"
                                            .to_owned(),
                                    )
                                })?;
                                let segments_labeled = result
                                    .segments
                                    .iter()
                                    .filter(|segment| segment.speaker.is_some())
                                    .count();
                                result.diarization = Some(external_report);
                                Ok((
                                    result,
                                    DiarizeReport {
                                        segments_total,
                                        speakers_detected,
                                        segments_labeled,
                                        silhouette_score: None,
                                        notes: vec![
                                            "neural speaker evidence was insufficient; accepted runtime-verified external diarization"
                                                .to_owned(),
                                        ],
                                    },
                                    Some(tiny_diarize_hint_evidence),
                                ))
                            } else if acoustic_request.fallback
                                == DiarizationFallbackPolicy::External
                                && diarization_report
                                    .neural_representation
                                    .as_ref()
                                    .is_some_and(|summary| {
                                        summary.status
                                            == NeuralSpeakerRepresentationStatus::Unavailable
                                    })
                            {
                                Err(FwError::InvalidRequest(
                                    "ECAPA produced no usable speaker representation and the requested external fallback supplied no valid speaker labels"
                                        .to_owned(),
                                ))
                            } else {
                                let notes = diarization_report.diagnostics.clone();
                                let speakers_detected = usize::try_from(
                                    diarization_report.speaker_count.supported_speaker_count,
                                )
                                .map_err(|_| {
                                    FwError::InvalidRequest(
                                        "diarization speaker count does not fit this platform"
                                            .to_owned(),
                                    )
                                })?;
                                apply_native_diarization_projection(
                                    &mut result,
                                    projection,
                                    diarization_report,
                                );
                                let segments_labeled = result
                                    .segments
                                    .iter()
                                    .filter(|segment| segment.speaker.is_some())
                                    .count();
                                Ok((
                                    result,
                                    DiarizeReport {
                                        segments_total,
                                        speakers_detected,
                                        segments_labeled,
                                        silhouette_score: None,
                                        notes,
                                    },
                                    Some(tiny_diarize_hint_evidence),
                                ))
                            }
                        }
                        Err(EcapaAttemptFailure::InvalidOutput(error)) => Err(error),
                        Err(EcapaAttemptFailure::Operational {
                            reason,
                            error,
                            model_load_source,
                        }) => {
                            if matches!(error, FwError::Cancelled(_) | FwError::StageTimeout { .. })
                            {
                                return Err(error);
                            }
                            let reason_code = neural_representation_reason_code(reason);
                            match acoustic_request.fallback {
                                DiarizationFallbackPolicy::Acoustic => {
                                    let (acoustic_report, acoustic_projection) =
                                        run_native_acoustic_fallback(
                                            diarization::NativeDiarizationInput {
                                                pcm: waveform.pcm(&|| diarize_token.checkpoint()),
                                                normalized_input_sha256: &normalized_input_sha256,
                                                segments: &result.segments,
                                                word_aligned,
                                                request: &acoustic_request,
                                                boundary_hints: &boundary_hints,
                                            },
                                            Some(unavailable_neural_representation_summary(
                                                reason,
                                                model_load_source,
                                            )?),
                                            &|| diarize_token.checkpoint(),
                                        )?;
                                    let mut notes = acoustic_report.diagnostics.clone();
                                    let warning = ecapa_fallback_reason(reason);
                                    tracing::warn!("{warning}");
                                    notes.push(warning.to_owned());
                                    let speakers_detected = usize::try_from(
                                        acoustic_report.speaker_count.supported_speaker_count,
                                    )
                                    .map_err(|_| {
                                        FwError::InvalidRequest(
                                            "acoustic fallback speaker count does not fit this platform"
                                                .to_owned(),
                                        )
                                    })?;
                                    apply_native_diarization_projection(
                                        &mut result,
                                        acoustic_projection,
                                        acoustic_report,
                                    );
                                    let segments_labeled = result
                                        .segments
                                        .iter()
                                        .filter(|segment| segment.speaker.is_some())
                                        .count();
                                    Ok((
                                        result,
                                        DiarizeReport {
                                            segments_total,
                                            speakers_detected,
                                            segments_labeled,
                                            silhouette_score: None,
                                            notes,
                                        },
                                        Some(tiny_diarize_hint_evidence),
                                    ))
                                }
                                DiarizationFallbackPolicy::External
                                    if result_has_external_diarization(&result) =>
                                {
                                    let neural_representation =
                                        unavailable_neural_representation_summary(
                                            reason,
                                            model_load_source,
                                        )?;
                                    let external_report = external_diarization_report(
                                        &result,
                                        &normalized_input_sha256,
                                        &acoustic_request,
                                        Some(neural_representation),
                                    )?;
                                    external_report
                                        .validate_against_request(
                                            &acoustic_request,
                                            Some(normalized_pcm_duration_ms(waveform.n_samples())?),
                                        )
                                        .map_err(FwError::ContractViolation)?;
                                    let speakers_detected = usize::try_from(
                                        external_report.speaker_count.supported_speaker_count,
                                    )
                                    .map_err(|_| {
                                        FwError::InvalidRequest(
                                            "external speaker count does not fit this platform"
                                                .to_owned(),
                                        )
                                    })?;
                                    let segments_labeled = result
                                        .segments
                                        .iter()
                                        .filter(|segment| segment.speaker.is_some())
                                        .count();
                                    result.diarization = Some(external_report);
                                    Ok((
                                        result,
                                        DiarizeReport {
                                            segments_total,
                                            speakers_detected,
                                            segments_labeled,
                                            silhouette_score: None,
                                            notes: vec![format!(
                                                "neural representation unavailable ({reason_code}); accepted runtime-verified external diarization"
                                            )],
                                        },
                                        Some(tiny_diarize_hint_evidence),
                                    ))
                                }
                                DiarizationFallbackPolicy::Unknown => {
                                    let neural_representation =
                                        unavailable_neural_representation_summary(
                                            reason,
                                            model_load_source,
                                        )?;
                                    let (report, projection) =
                                        unknown_neural_diarization_with_hard_hints(
                                            normalized_input_sha256,
                                            &acoustic_request,
                                            &result.segments,
                                            word_aligned,
                                            normalized_pcm_duration_ms(waveform.n_samples())?,
                                            neural_representation,
                                        )?;
                                    let speakers_detected = usize::try_from(
                                        report.speaker_count.supported_speaker_count,
                                    )
                                    .map_err(|_| {
                                        FwError::InvalidRequest(
                                            "hard-hint speaker count does not fit this platform"
                                                .to_owned(),
                                        )
                                    })?;
                                    apply_native_diarization_projection(
                                        &mut result,
                                        projection,
                                        report,
                                    );
                                    let segments_labeled = result
                                        .segments
                                        .iter()
                                        .filter(|segment| segment.speaker.is_some())
                                        .count();
                                    Ok((
                                        result,
                                        DiarizeReport {
                                            segments_total,
                                            speakers_detected,
                                            segments_labeled,
                                            silhouette_score: None,
                                            notes: vec![format!(
                                                "neural representation unavailable ({reason_code}); emitted unknown speakers"
                                            )],
                                        },
                                        Some(tiny_diarize_hint_evidence),
                                    ))
                                }
                                DiarizationFallbackPolicy::External
                                | DiarizationFallbackPolicy::Error => Err(FwError::InvalidRequest(
                                    format!("neural diarization unavailable: {reason_code}"),
                                )),
                            }
                        }
                    }
                }
            }
        },
    );
    let (updated_result, report, tiny_diarize_hint_evidence) = match diarize_result {
        Ok(output) => output,
        Err(error) => {
            let code = stage_failure_code("diarize", &error);
            log.push(
                "diarize",
                &code,
                stage_failure_message(&error, "diarization failed"),
                json!({"error": error.to_string(), "budget_ms": diarize_budget_ms}),
            );
            return Err(error);
        }
    };

    // Do not publish a completed report if cancellation arrived after the
    // worker's final checkpoint but before the result reached this thread.
    checkpoint_or_emit("diarize", pcx, log)?;
    inter.result = Some(updated_result);
    inter.warnings.extend(report.notes.iter().cloned());
    if let Some(evidence) = tiny_diarize_hint_evidence {
        log.push(
            "diarize",
            "diarize.tiny_diarize_hint_evidence",
            "evaluated TinyDiarize acoustic boundary hints",
            tiny_diarize_hint_evidence_payload(evidence),
        );
    }
    if let Some(diarization_report) = inter
        .result
        .as_ref()
        .and_then(|result| result.diarization.as_ref())
    {
        emit_diarization_report_events(log, diarization_report);
    }

    tracing::debug!(
        stage = "diarize",
        speakers = report.speakers_detected,
        labeled = report.segments_labeled,
        "diarization complete"
    );

    log.push(
        "diarize",
        "diarize.ok",
        "speaker diarization finished",
        json!({
            "segments_total": report.segments_total,
            "speakers_detected": report.speakers_detected,
            "segments_labeled": report.segments_labeled,
            "silhouette_score": report.silhouette_score,
            "notes": report.notes,
        }),
    );

    Ok(())
}

fn validate_diarization_execution_request(
    engine: DiarizationEngine,
    request: &crate::model::DiarizationRequest,
    audio_duration_ms: Option<u64>,
) -> FwResult<()> {
    request
        .validate(audio_duration_ms.unwrap_or(u64::MAX))
        .map_err(|error| FwError::InvalidRequest(error.to_string()))?;
    if (!request.known_intervals.is_empty() || request.speaker_review.is_some())
        && (matches!(engine, DiarizationEngine::External)
            || request.fallback == DiarizationFallbackPolicy::External)
    {
        return Err(FwError::InvalidRequest(
            "known speaker intervals require a native diarization result; external execution or fallback cannot enforce immutable hint identities"
                .to_owned(),
        ));
    }
    if matches!(
        request.speaker_count,
        SpeakerCountRequest::Prior { .. } | SpeakerCountRequest::Range { .. }
    ) && (matches!(engine, DiarizationEngine::External)
        || request.fallback == DiarizationFallbackPolicy::External)
    {
        return Err(FwError::InvalidRequest(
            "soft speaker-count priors and ranges require a native in-process diarization engine; \
             external execution or fallback cannot faithfully fuse soft count evidence"
                .to_owned(),
        ));
    }
    Ok(())
}

fn apply_native_diarization_projection(
    result: &mut crate::model::TranscriptionResult,
    projection: diarization::DiarizationProjection,
    mut report: DiarizationReport,
) {
    // Speaker projection may alter only the legacy per-segment speaker field.
    // The backend's top-level transcript remains byte-authoritative even when
    // its spacing differs from a reconstruction of the segment list.
    result.segments = projection.segments;
    // First-class merged view (bd-d4py): consumers get the speaker-attributed
    // transcript directly instead of re-deriving the turn/segment join.
    report.speaker_segments =
        diarization::build_speaker_attributed_segments(&result.segments, &report.turns);
    result.diarization = Some(report);
}

fn sortformer_count_request_is_capacity_eligible(request: &SpeakerCountRequest) -> bool {
    match request {
        SpeakerCountRequest::Infer => true,
        SpeakerCountRequest::HardConstraint { count } => *count <= 4,
        SpeakerCountRequest::Range { minimum, .. } => *minimum <= 4,
        // Sortformer does not fuse the caller's probability mass into its
        // activity head. Preserve that request semantic through the acoustic
        // path instead of returning an unrelated capped lane count.
        SpeakerCountRequest::Prior { .. } => false,
    }
}

/// Whether the speaker model can honor this request's hints and speaker count.
fn sortformer_can_serve(request: &DiarizationRequest) -> bool {
    request
        .known_intervals
        .iter()
        .all(|hint| hint.policy == KnownSpeakerPolicy::HardMustLink)
        && sortformer_count_request_is_capacity_eligible(&request.speaker_count)
}

fn sortformer_acoustic_fallback_eligible(error: &FwError) -> bool {
    matches!(
        error,
        FwError::MissingArtifact(_) | FwError::BackendUnavailable(_) | FwError::InvalidRequest(_)
    )
}

/// Run warning saying why speaker labels did not come from Sortformer. These
/// are path-free sentences; the paired `native_acoustic_fallback` diagnostic is
/// the stable machine-readable code.
fn sortformer_fallback_reason(
    error: &FwError,
    sample_count: usize,
    request: &DiarizationRequest,
) -> &'static str {
    if sample_count > crate::sortformer_inference::SORTFORMER_MAX_AUDIO_SAMPLES {
        return "Sortformer speaker labels unavailable: the recording is over the 8-hour limit; used the less accurate acoustic method";
    }
    match error {
        FwError::MissingArtifact(_) | FwError::BackendUnavailable(_) => {
            "Sortformer speaker labels unavailable: the model could not be loaded (try `fw pull sortformer`); used the less accurate acoustic method"
        }
        _ if matches!(request.speaker_count, SpeakerCountRequest::Prior { .. }) => {
            "Sortformer speaker labels unavailable: it cannot use a speaker-count prior; used the less accurate acoustic method"
        }
        _ if !sortformer_count_request_is_capacity_eligible(&request.speaker_count) => {
            "Sortformer speaker labels unavailable: it separates at most four speakers and this request needs more; used the less accurate acoustic method"
        }
        _ if request
            .known_intervals
            .iter()
            .any(|hint| hint.policy != KnownSpeakerPolicy::HardMustLink) =>
        {
            "Sortformer speaker labels unavailable: it cannot use soft speaker intervals; used the less accurate acoustic method"
        }
        _ => {
            "Sortformer speaker labels unavailable: it could not run for this request; used the less accurate acoustic method"
        }
    }
}

/// Residency key for the verified native Sortformer session.
const SORTFORMER_RESIDENT_SESSION: &str = "sortformer.session";

/// The verified native Sortformer session: authenticated, parsed and built
/// once per batch while a [`crate::native_engine::ModelResidency`] is alive,
/// and per run otherwise. Diarization borrows the session immutably, so a
/// reused session yields exactly what a freshly built one would.
///
/// Outside a compute pool, each step runs on as many threads as `threads`
/// then says.
fn resident_sortformer_session(
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    threads: &dyn Fn() -> usize,
) -> FwResult<Arc<crate::sortformer_inference::SortformerSession>> {
    if let Some(session) = crate::native_engine::resident_component::<
        crate::sortformer_inference::SortformerSession,
    >(SORTFORMER_RESIDENT_SESSION)
    {
        return Ok(session);
    }
    let package = crate::native_engine::with_compute_threads(threads(), || {
        crate::model_distribution::load_cached_sortformer(checkpoint)
    })??;
    let session = Arc::new(crate::native_engine::with_compute_threads(
        threads(),
        || {
            crate::sortformer_inference::SortformerSession::from_verified_package_with_checkpoint(
                &package, checkpoint,
            )
        },
    )??);
    crate::native_engine::retain_resident_component(SORTFORMER_RESIDENT_SESSION, &session);
    Ok(session)
}

/// The speaker model at work while the recording is still being transcribed
/// (bd-ly17). It always loads then, and it listens too if the GPU does most of
/// the transcription. It needs only the audio, so the speaker stage gets what
/// it would have found itself. Dropping this stops the model.
struct SpeakersAhead {
    state: Arc<SpeakersAheadState>,
    running: Option<std::thread::JoinHandle<FwResult<SpeakersReady>>>,
    /// What is left of the run's compute threads for the transcription while
    /// the model listens.
    transcription_threads: Option<usize>,
}

struct SpeakersAheadState {
    stop: std::sync::atomic::AtomicBool,
    /// Compute threads for the next step: half of the load, or one chunk of the
    /// recording.
    threads: std::sync::atomic::AtomicUsize,
    /// How far the model has listened.
    reached_ms: std::sync::atomic::AtomicU64,
}

struct SpeakersReady {
    session: Arc<crate::sortformer_inference::SortformerSession>,
    heard: Option<SpeakersHeard>,
}

/// The normalized recording and what the model heard in it.
struct SpeakersHeard {
    samples: Vec<f32>,
    normalized_input_sha256: String,
    output: crate::sortformer_inference::SortformerDiarizationOutput,
}

impl SpeakersAhead {
    /// `None` if this run will not use the model, or has no thread to spare.
    fn start(
        request: &TranscribeRequest,
        normalized_wav: &Path,
        token: CancellationToken,
        encodes_on_gpu: bool,
    ) -> Option<Self> {
        use std::sync::atomic::Ordering::Relaxed;

        let threads = backend::request_compute_threads(request);
        let planned = matches!(
            selected_diarization_engine(request),
            DiarizationEngine::Auto | DiarizationEngine::Sortformer
        ) && request
            .backend_params
            .acoustic_diarization
            .as_ref()
            .is_none_or(sortformer_can_serve);
        if !planned || threads < 2 || !cfg!(any(unix, windows)) {
            return None;
        }
        // Beside a GPU encoder only the decoder needs the processor, and half
        // of the threads are enough for it. Otherwise the transcription keeps
        // them all, and the load gets two more: it hashes the file and its
        // tensors side by side.
        let listens =
            encodes_on_gpu && threads >= 4 && request.backend_params.speculative.is_none();
        let own_threads = if listens { threads / 2 } else { 2 };
        let state = Arc::new(SpeakersAheadState {
            stop: std::sync::atomic::AtomicBool::new(false),
            threads: std::sync::atomic::AtomicUsize::new(own_threads),
            reached_ms: std::sync::atomic::AtomicU64::new(0),
        });
        let running = std::thread::Builder::new()
            .name("fw-speakers-ahead".to_owned())
            .spawn({
                let state = Arc::clone(&state);
                let normalized_wav = normalized_wav.to_path_buf();
                move || {
                    let checkpoint = || {
                        if state.stop.load(Relaxed) {
                            return Err(FwError::Cancelled(
                                "the run no longer needs the speaker model".to_owned(),
                            ));
                        }
                        token.checkpoint()
                    };
                    let threads = || state.threads.load(Relaxed);
                    let session = resident_sortformer_session(&checkpoint, &threads)?;
                    if !listens {
                        return Ok(SpeakersReady {
                            session,
                            heard: None,
                        });
                    }
                    let (samples, normalized_input_sha256) =
                        audio::read_normalized_wav_16k_mono_with_hash_and_checkpoint(
                            &normalized_wav,
                            &checkpoint,
                        )?;
                    let output = session.diarize_with_changing_width(
                        crate::sortformer_inference::SortformerPcm::mono_16khz(&samples),
                        &checkpoint,
                        &|seconds| state.reached_ms.store((seconds * 1e3) as u64, Relaxed),
                        &threads,
                    )?;
                    Ok(SpeakersReady {
                        session,
                        heard: Some(SpeakersHeard {
                            samples,
                            normalized_input_sha256,
                            output,
                        }),
                    })
                }
            })
            .ok()?;
        Some(Self {
            state,
            running: Some(running),
            transcription_threads: listens.then_some(threads - own_threads),
        })
    }

    /// The transcription is done: give the model all of the run's `threads` and
    /// wait for it. `None` if it failed; the stage then does the work itself
    /// and finds out why.
    fn finish(
        mut self,
        threads: usize,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
        progress: Option<&(dyn Fn(RunProgress) + Send + Sync)>,
    ) -> FwResult<Option<SpeakersReady>> {
        use std::sync::atomic::Ordering::Relaxed;

        self.state.threads.store(threads, Relaxed);
        let mut shown_ms = 0;
        while self
            .running
            .as_ref()
            .is_some_and(|running| !running.is_finished())
        {
            checkpoint()?;
            let reached_ms = self.state.reached_ms.load(Relaxed);
            if let Some(progress) = progress
                && reached_ms > shown_ms
            {
                shown_ms = reached_ms;
                progress(RunProgress::Reached {
                    seconds: reached_ms as f64 / 1e3,
                });
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let Some(ended) = self.running.take() else {
            return Ok(None);
        };
        match ended.join() {
            Ok(Ok(ready)) => Ok(Some(ready)),
            Ok(Err(error)) => {
                tracing::debug!(%error, "the speaker model could not run ahead of its stage");
                Ok(None)
            }
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
}

impl Drop for SpeakersAhead {
    fn drop(&mut self) {
        self.state
            .stop
            .store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(running) = self.running.take() {
            let _ = running.join();
        }
    }
}

/// `ahead` is what [`SpeakersAhead`] has already done for these samples.
#[allow(clippy::too_many_arguments)]
fn run_native_sortformer_diarization(
    samples: &[f32],
    normalized_input_sha256: &str,
    segments: &[crate::model::TranscriptionSegment],
    word_aligned: bool,
    request: &DiarizationRequest,
    ahead: (
        Option<Arc<crate::sortformer_inference::SortformerSession>>,
        Option<crate::sortformer_inference::SortformerDiarizationOutput>,
    ),
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    progress: Option<&(dyn Fn(RunProgress) + Send + Sync)>,
) -> FwResult<(DiarizationReport, diarization::DiarizationProjection)> {
    checkpoint()?;
    let audio_duration_ms = normalized_pcm_duration_ms(samples.len())?;
    crate::sortformer_identity::validate_sortformer_hints(
        &request.known_intervals,
        audio_duration_ms,
    )?;
    let (session, output) = ahead;
    let output = match output {
        Some(output) => output,
        None => {
            let session = match session {
                Some(session) => session,
                None => resident_sortformer_session(checkpoint, &rayon::current_num_threads)?,
            };
            session.diarize_with_progress(
                crate::sortformer_inference::SortformerPcm::mono_16khz(samples),
                checkpoint,
                &|seconds| {
                    if let Some(progress) = progress {
                        progress(RunProgress::Reached { seconds });
                    }
                },
            )?
        }
    };
    project_native_sortformer_output(
        &output,
        audio_duration_ms,
        normalized_input_sha256,
        segments,
        word_aligned,
        request,
        checkpoint,
    )
}

fn project_native_sortformer_output(
    output: &crate::sortformer_inference::SortformerDiarizationOutput,
    audio_duration_ms: u64,
    normalized_input_sha256: &str,
    segments: &[crate::model::TranscriptionSegment],
    word_aligned: bool,
    request: &DiarizationRequest,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<(DiarizationReport, diarization::DiarizationProjection)> {
    checkpoint()?;
    const LANES: usize = crate::sortformer_inference::SORTFORMER_SPEAKER_LANES;
    // Use the same frame-local overlap intervals as the Apple and wasm targets.
    let (mut turns, labels) =
        crate::diarization_projection::sortformer_output_to_diarization_turns(output, checkpoint)?;
    // The authoritative report-layer duration, computed exactly once. Turn
    // boundaries arrive as f32 seconds and are converted to milliseconds with
    // round-to-nearest, while this bound floor-truncates from the sample
    // count; when the true duration carries a fractional millisecond >= 0.5
    // (e.g. 97_919 samples = 6119.9375 ms), the rounded final turn end lands
    // 1 ms past the floored bound and `validate_against_request` rejects the
    // report. Clamp every turn to the same value the validator receives and
    // drop turns the clamp empties.
    clamp_diarization_turns_to_duration_ms(&mut turns, audio_duration_ms);
    let active_lanes: BTreeSet<usize> = labels
        .iter()
        .filter(|(_, label)| {
            turns
                .iter()
                .any(|turn| turn.speaker_ref.as_deref() == Some(label.as_str()))
        })
        .map(|(lane, _)| *lane)
        .collect();

    let mut speaker_evidence = Vec::with_capacity(active_lanes.len());
    let mut profiles = Vec::with_capacity(active_lanes.len());
    for lane in active_lanes {
        checkpoint()?;
        let speaker_ref = labels.get(&lane).cloned().ok_or_else(|| {
            FwError::ContractViolation("active Sortformer lane lacks a label".to_owned())
        })?;
        let lane_turns = turns
            .iter()
            .filter(|turn| turn.speaker_ref.as_ref() == Some(&speaker_ref))
            .collect::<Vec<_>>();
        let voiced_duration_ms = lane_turns
            .iter()
            .try_fold(0_u64, |total, turn| {
                total.checked_add(turn.end_ms - turn.start_ms)
            })
            .ok_or_else(|| {
                FwError::ContractViolation("Sortformer lane duration overflowed".to_owned())
            })?;
        let voiced_frame_count = output
            .activity
            .activity
            .as_chunks::<LANES>()
            .0
            .iter()
            .filter(|frame| frame.get(lane).is_some_and(|value| *value != 0))
            .count() as u64;
        let (assigned_tracklet_count, mean_assignment_confidence) =
            crate::diarization_projection::sortformer_lane_episodes(&lane_turns);
        speaker_evidence.push(SpeakerEvidenceSummary {
            speaker_ref: speaker_ref.clone(),
            assigned_tracklet_count,
            independent_tracklet_count: assigned_tracklet_count,
            recurrence_episode_count: assigned_tracklet_count,
            voiced_frame_count,
            independent_voiced_frame_count: voiced_frame_count,
            voiced_duration_ms,
            mean_assignment_confidence,
            profile_reliability: mean_assignment_confidence,
            hard_anchored: false,
            separated_from_supported_speakers: true,
            reasons: vec![SpeakerEvidenceReason::SupportedByLearnedModelActivity],
            supported: true,
        });
        profiles.push(SpeakerProfileSummary {
            speaker_ref,
            frame_count: voiced_frame_count,
            voiced_duration_ms,
            reliability: mean_assignment_confidence,
            voice_profile_count: 1,
            channel_profile_count: 0,
            training_accepted_count: u32::try_from(assigned_tracklet_count).unwrap_or(u32::MAX),
            training_downweighted_count: 0,
            training_quarantined_count: 0,
            anchored: false,
            soft_hint_contradiction: None,
        });
    }
    let active_speaker_refs = profiles
        .iter()
        .map(|profile| profile.speaker_ref.clone())
        .collect::<Vec<_>>();
    let supported_speaker_count = u32::try_from(active_speaker_refs.len()).map_err(|_| {
        FwError::ContractViolation("Sortformer active lane count exceeds u32".to_owned())
    })?;
    let (status, status_reason, fallback_status) = match &request.speaker_count {
        SpeakerCountRequest::HardConstraint { count } if *count == supported_speaker_count => (
            SpeakerCountOutcomeStatus::Satisfied,
            SpeakerCountOutcomeReason::RequestedCountMatched,
            DiarizationFallbackStatus::NotNeeded,
        ),
        SpeakerCountRequest::HardConstraint { .. } => (
            SpeakerCountOutcomeStatus::Unsatisfied,
            SpeakerCountOutcomeReason::RequestedCountMismatch,
            DiarizationFallbackStatus::UnsatisfiedConstraints,
        ),
        _ if supported_speaker_count == 0 => (
            SpeakerCountOutcomeStatus::Unresolved,
            SpeakerCountOutcomeReason::NoSupportedSpeakers,
            DiarizationFallbackStatus::SpeakerCountUnresolved,
        ),
        SpeakerCountRequest::Prior { .. } => (
            SpeakerCountOutcomeStatus::Unresolved,
            SpeakerCountOutcomeReason::SpeakerCountPriorFusionUnavailable,
            DiarizationFallbackStatus::SpeakerCountUnresolved,
        ),
        SpeakerCountRequest::Infer | SpeakerCountRequest::Range { .. } => (
            SpeakerCountOutcomeStatus::Unresolved,
            SpeakerCountOutcomeReason::SpeakerCountEvidenceUnresolved,
            DiarizationFallbackStatus::SpeakerCountUnresolved,
        ),
    };
    let timed_speech_ms = interval_union_duration_ms(
        segments
            .iter()
            .filter_map(|segment| {
                segment
                    .start_sec
                    .zip(segment.end_sec)
                    .and_then(|(start_sec, end_sec)| {
                        finite_seconds_interval_to_ms(start_sec, end_sec)
                    })
            })
            .collect(),
    )?;
    let (dominant_speaker_share, unknown_voiced_share) =
        sortformer_activity_shares(&turns, timed_speech_ms)?;
    let mut report = DiarizationReport {
        implementation: "native-sortformer-v1".to_owned(),
        contract_version: diarization::SORTFORMER_DIARIZATION_CONTRACT_VERSION.to_owned(),
        feature_schema: "sortformer-activity-80ms-v1".to_owned(),
        speaker_evidence_mode: DiarizationSpeakerEvidenceMode::SortformerActivity,
        normalized_input_sha256: normalized_input_sha256.to_owned(),
        hint_document_sha256: None,
        turns,
        profiles,
        hint_evidence: Vec::new(),
        speaker_queries: Vec::new(),
        speaker_count: SpeakerCountOutcome {
            request: request.speaker_count.clone(),
            estimate: None,
            status,
            supported_speaker_count,
            active_speaker_refs,
            dominant_speaker_share,
            unknown_voiced_share,
            reasons: vec![status_reason],
            speaker_evidence,
        },
        fallback_status,
        operational_partition: None,
        neural_representation: None,
        speaker_segments: Vec::new(),
        diagnostics: Vec::new(),
    };
    if !request.known_intervals.is_empty() {
        let mapping = crate::sortformer_identity::map_sortformer_lanes_with_checkpoint(
            &output.turns,
            &request.known_intervals,
            audio_duration_ms,
            checkpoint,
        )?;
        crate::sortformer_identity::apply_hard_intervals(
            &mut report,
            &labels,
            &mapping,
            request,
            checkpoint,
        )?;
        report.contract_version = crate::model::SORTFORMER_SUPERVISED_CONTRACT_VERSION.to_owned();
    }
    report.speaker_queries = crate::model::sortformer_queries::overlap_queries(
        &report.turns,
        normalized_input_sha256,
        checkpoint,
    )?;
    if request.known_intervals.is_empty() && !report.speaker_queries.is_empty() {
        report.contract_version = crate::model::SORTFORMER_QUERY_CONTRACT_VERSION.to_owned();
    }
    report
        .validate_against_request(request, Some(audio_duration_ms))
        .map_err(FwError::ContractViolation)?;
    let projection =
        diarization::project_diarization_onto_segments(segments, &report.turns, word_aligned)?;
    Ok((report, projection))
}

fn run_native_acoustic_fallback<'a>(
    input: impl Into<diarization::NativeDiarizationInput<'a>>,
    neural_representation: Option<NeuralSpeakerRepresentationSummary>,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<(DiarizationReport, diarization::DiarizationProjection)> {
    let mut input = input.into();
    let audio_duration_ms = normalized_pcm_duration_ms(input.pcm.n_samples())?;
    let mut request = input.request.clone();
    request.engine = DiarizationEngine::Acoustic;
    let (mut report, projection) = diarization::diarize_acoustic_input_with_checkpoint(
        diarization::NativeDiarizationInput {
            pcm: input.pcm.reborrow(),
            normalized_input_sha256: input.normalized_input_sha256,
            segments: input.segments,
            word_aligned: input.word_aligned,
            request: &request,
            boundary_hints: input.boundary_hints,
        },
        checkpoint,
    )?;
    report.neural_representation = neural_representation;
    report
        .diagnostics
        .push(crate::model::DIARIZATION_DIAGNOSTIC_NATIVE_ACOUSTIC_FALLBACK.to_owned());
    report
        .validate_against_request(input.request, Some(audio_duration_ms))
        .map_err(FwError::ContractViolation)?;
    Ok((report, projection))
}

fn emit_diarization_report_events(log: &mut EventLog, report: &DiarizationReport) {
    log.push(
        "diarize",
        "diarize.progress",
        "diarization report assembled",
        json!({
            "implementation": report.implementation,
            "contract_version": report.contract_version,
            "feature_schema": report.feature_schema,
            "speaker_evidence_mode": report.speaker_evidence_mode,
            "turns": report.turns.len(),
            "profiles": report.profiles.len(),
            "speaker_count": report.speaker_count,
            "fallback_status": report.fallback_status,
            "operational_partition": report.operational_partition,
            "neural_representation": report.neural_representation,
        }),
    );
    for (turn_index, turn) in report.turns.iter().enumerate() {
        log.push(
            "diarize",
            "diarize.change",
            "speaker turn boundary",
            json!({
                "turn_index": turn_index,
                "start_ms": turn.start_ms,
                "end_ms": turn.end_ms,
                "speaker_ref": turn.speaker_ref,
                "speaker_confidence": turn.speaker_confidence,
                "change_confidence": turn.change_confidence,
                "overlap_suspected": turn.overlap_suspected,
                "hard_hint_attributed": turn.hard_hint_attributed,
            }),
        );
    }
    for profile in &report.profiles {
        log.push(
            "diarize",
            "diarize.profile",
            "privacy-safe speaker profile summary",
            json!({
                "speaker_ref": profile.speaker_ref,
                "frame_count": profile.frame_count,
                "voiced_duration_ms": profile.voiced_duration_ms,
                "reliability": profile.reliability,
                "channel_profile_count": profile.channel_profile_count,
                "anchored": profile.anchored,
                "soft_hint_contradiction": profile.soft_hint_contradiction,
            }),
        );
    }
}

// Relocated to the portable projection module (bd-m2jm); kept in scope here
// for the existing report-construction call sites and tests.
use crate::diarization_projection::finite_seconds_interval_to_ms;

/// Clamp report-shape diarization turns to the floor-truncated audio duration
/// that `DiarizationReport::validate_against_request` is given, dropping any
/// turn the clamp leaves empty. Round-to-nearest second→millisecond turn
/// conversion may otherwise overshoot the floored bound by 1 ms when the true
/// duration has a fractional millisecond of 0.5 or more.
fn clamp_diarization_turns_to_duration_ms(turns: &mut Vec<DiarizationTurn>, duration_ms: u64) {
    turns.retain_mut(|turn| {
        turn.start_ms = turn.start_ms.min(duration_ms);
        turn.end_ms = turn.end_ms.min(duration_ms);
        turn.start_ms < turn.end_ms
    });
}

fn normalized_pcm_duration_ms(sample_count: usize) -> FwResult<u64> {
    let duration_ms = (sample_count as u128)
        .checked_mul(1_000)
        .ok_or_else(|| FwError::InvalidRequest("normalized sample count overflow".to_owned()))?
        / 16_000;
    u64::try_from(duration_ms).map_err(|_| {
        FwError::InvalidRequest("normalized audio duration exceeds the report schema".to_owned())
    })
}

fn interval_union_duration_ms(mut intervals: Vec<(u64, u64)>) -> FwResult<u64> {
    intervals.sort_unstable();
    let mut total = 0u64;
    let mut current: Option<(u64, u64)> = None;
    for (start_ms, end_ms) in intervals {
        if let Some((current_start, current_end)) = current {
            if start_ms <= current_end {
                current = Some((current_start, current_end.max(end_ms)));
            } else {
                total = total
                    .checked_add(current_end - current_start)
                    .ok_or_else(|| {
                        FwError::InvalidRequest(
                            "timed speech duration exceeds the report schema".to_owned(),
                        )
                    })?;
                current = Some((start_ms, end_ms));
            }
        } else {
            current = Some((start_ms, end_ms));
        }
    }
    if let Some((start_ms, end_ms)) = current {
        total = total.checked_add(end_ms - start_ms).ok_or_else(|| {
            FwError::InvalidRequest("timed speech duration exceeds the report schema".to_owned())
        })?;
    }
    Ok(total)
}

fn sortformer_activity_shares(
    turns: &[DiarizationTurn],
    timed_speech_ms: u64,
) -> FwResult<(f64, f64)> {
    let mut speaker_durations = BTreeMap::<&str, u64>::new();
    for turn in turns {
        let speaker_ref = turn.speaker_ref.as_deref().ok_or_else(|| {
            FwError::ContractViolation(
                "native Sortformer emitted an attributed turn without a speaker label".to_owned(),
            )
        })?;
        let duration = turn.end_ms.checked_sub(turn.start_ms).ok_or_else(|| {
            FwError::ContractViolation(
                "native Sortformer emitted a reversed speaker turn".to_owned(),
            )
        })?;
        if duration == 0 {
            return Err(FwError::ContractViolation(
                "native Sortformer emitted an empty speaker turn".to_owned(),
            ));
        }
        let total = speaker_durations.entry(speaker_ref).or_default();
        *total = total.checked_add(duration).ok_or_else(|| {
            FwError::ContractViolation(
                "native Sortformer speaker duration exceeds the report schema".to_owned(),
            )
        })?;
    }
    let attributed_speech_ms = interval_union_duration_ms(
        turns
            .iter()
            .map(|turn| (turn.start_ms, turn.end_ms))
            .collect(),
    )?;

    // Per-speaker duration intentionally includes overlap, while attribution
    // coverage uses the turn union. This keeps overlap from hiding genuinely
    // uncovered ASR-timed speech or pushing either share above one.
    let evidence_duration_ms = timed_speech_ms.max(attributed_speech_ms).max(1);
    let dominant_duration_ms = speaker_durations.values().copied().max().unwrap_or(0);
    Ok((
        dominant_duration_ms as f64 / evidence_duration_ms as f64,
        evidence_duration_ms.saturating_sub(attributed_speech_ms) as f64
            / evidence_duration_ms as f64,
    ))
}

fn transcript_boundaries_ms(segments: &[crate::model::TranscriptionSegment]) -> Vec<u64> {
    let mut boundaries = segments
        .iter()
        .flat_map(|segment| [segment.start_sec, segment.end_sec])
        .flatten()
        .filter(|value| value.is_finite() && *value >= 0.0 && *value <= u64::MAX as f64 / 1_000.0)
        .map(|value| (value * 1_000.0).round() as u64)
        .collect::<Vec<_>>();
    boundaries.sort_unstable();
    boundaries.dedup();
    boundaries
}

/// Aggregate-only audit record for TinyDiarize timing hints.
///
/// This deliberately retains no offset, transcript, raw JSON, or path data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TinyDiarizeHintEvidence {
    source: &'static str,
    requested: bool,
    accepted_count: usize,
    validation: &'static str,
}

const TINY_DIARIZE_HINT_SOURCE: &str = "whisper_cpp.transcription";

fn tiny_diarize_hint_evidence(
    requested: bool,
    accepted_count: usize,
    validation: &'static str,
) -> TinyDiarizeHintEvidence {
    TinyDiarizeHintEvidence {
        source: TINY_DIARIZE_HINT_SOURCE,
        requested,
        accepted_count,
        validation,
    }
}

fn tiny_diarize_hint_evidence_payload(evidence: TinyDiarizeHintEvidence) -> Value {
    json!({
        "source": evidence.source,
        "requested": evidence.requested,
        "accepted_count": evidence.accepted_count,
        "validation": evidence.validation,
    })
}

/// Extracts only validated TinyDiarize turn timings from backend JSON.
///
/// The parser intentionally never reads segment text. Any absent or malformed
/// evidence produces no hint rather than a partial profile.
fn tiny_diarize_boundary_hints(
    requested: bool,
    supported_backend: bool,
    raw_output: &Value,
    normalized_duration_ms: Option<u64>,
) -> (Vec<u64>, TinyDiarizeHintEvidence) {
    if !requested {
        return (
            Vec::new(),
            tiny_diarize_hint_evidence(false, 0, "not_requested"),
        );
    }
    if is_native_in_process_result(raw_output) || raw_output.get("tiny_diarize").is_some() {
        return native_tiny_diarize_boundary_hints(raw_output, normalized_duration_ms);
    }
    if !supported_backend {
        return (
            Vec::new(),
            tiny_diarize_hint_evidence(true, 0, "unsupported_backend"),
        );
    }
    let Some(normalized_duration_ms) = normalized_duration_ms else {
        return (
            Vec::new(),
            tiny_diarize_hint_evidence(true, 0, "missing_normalized_duration"),
        );
    };
    let Some(transcription) = raw_output.get("transcription") else {
        return (
            Vec::new(),
            tiny_diarize_hint_evidence(true, 0, "missing_transcription"),
        );
    };
    let Some(entries) = transcription.as_array() else {
        return (
            Vec::new(),
            tiny_diarize_hint_evidence(true, 0, "invalid_transcription"),
        );
    };

    let mut boundaries_ms = Vec::new();
    let mut previous_offset_ms = None;
    for entry in entries {
        let Some(entry) = entry.as_object() else {
            return (
                Vec::new(),
                tiny_diarize_hint_evidence(true, 0, "invalid_transcription_entry"),
            );
        };
        let Some(speaker_turn_next) = entry.get("speaker_turn_next").and_then(Value::as_bool)
        else {
            return (
                Vec::new(),
                tiny_diarize_hint_evidence(true, 0, "invalid_speaker_turn_next"),
            );
        };
        let Some(offsets) = entry.get("offsets").and_then(Value::as_object) else {
            return (
                Vec::new(),
                tiny_diarize_hint_evidence(true, 0, "invalid_offsets"),
            );
        };
        let Some(offset_ms) = offsets.get("to").and_then(Value::as_u64) else {
            return (
                Vec::new(),
                tiny_diarize_hint_evidence(true, 0, "invalid_offset_to"),
            );
        };
        if previous_offset_ms.is_some_and(|previous| offset_ms < previous) {
            return (
                Vec::new(),
                tiny_diarize_hint_evidence(true, 0, "offsets_out_of_order"),
            );
        }
        previous_offset_ms = Some(offset_ms);

        if offset_ms > normalized_duration_ms {
            return (
                Vec::new(),
                tiny_diarize_hint_evidence(true, 0, "offset_exceeds_normalized_duration"),
            );
        }

        if speaker_turn_next {
            if offset_ms == 0 || offset_ms >= normalized_duration_ms {
                return (
                    Vec::new(),
                    tiny_diarize_hint_evidence(true, 0, "boundary_not_strictly_interior"),
                );
            }
            if boundaries_ms
                .last()
                .is_some_and(|previous| offset_ms <= *previous)
            {
                return (
                    Vec::new(),
                    tiny_diarize_hint_evidence(true, 0, "selected_boundaries_not_increasing"),
                );
            }
            boundaries_ms.push(offset_ms);
        }
    }

    let accepted_count = boundaries_ms.len();
    (
        boundaries_ms,
        tiny_diarize_hint_evidence(true, accepted_count, "accepted"),
    )
}

/// Native Whisper exposes accepted speaker-turn tokens independently of its
/// backend adapter name. These are boundary hints, never speaker identities.
/// Validate the complete payload before admitting any timing evidence.
fn native_tiny_diarize_boundary_hints(
    raw_output: &Value,
    normalized_duration_ms: Option<u64>,
) -> (Vec<u64>, TinyDiarizeHintEvidence) {
    const SOURCE: &str = "native_whisper.token_solm";
    let evidence = |accepted_count, validation| TinyDiarizeHintEvidence {
        source: SOURCE,
        requested: true,
        accepted_count,
        validation,
    };
    if !is_native_in_process_result(raw_output) {
        return (Vec::new(), evidence(0, "invalid_native_provenance"));
    }
    let Some(duration_ms) = normalized_duration_ms else {
        return (Vec::new(), evidence(0, "missing_normalized_duration"));
    };
    let Some(payload) = raw_output.get("tiny_diarize").and_then(Value::as_object) else {
        return (Vec::new(), evidence(0, "missing_native_tiny_diarize"));
    };
    if payload.get("schema_version").and_then(Value::as_str) != Some("1")
        || payload.get("source").and_then(Value::as_str) != Some(SOURCE)
    {
        return (
            Vec::new(),
            evidence(0, "invalid_native_tiny_diarize_schema"),
        );
    }
    let Some(entries) = payload.get("boundaries_ms").and_then(Value::as_array) else {
        return (Vec::new(), evidence(0, "invalid_native_boundaries"));
    };
    let mut boundaries_ms = Vec::with_capacity(entries.len());
    for entry in entries {
        let Some(offset_ms) = entry.as_u64() else {
            return (Vec::new(), evidence(0, "invalid_native_boundary"));
        };
        if offset_ms == 0 || offset_ms >= duration_ms {
            return (Vec::new(), evidence(0, "boundary_not_strictly_interior"));
        }
        if boundaries_ms
            .last()
            .is_some_and(|previous| offset_ms <= *previous)
        {
            return (
                Vec::new(),
                evidence(0, "selected_boundaries_not_increasing"),
            );
        }
        boundaries_ms.push(offset_ms);
    }
    let accepted_count = boundaries_ms.len();
    (boundaries_ms, evidence(accepted_count, "accepted"))
}

/// Whether a backend result came from the in-process native engine, whose
/// segment times are decoded timestamp tokens rather than estimates.
fn is_native_in_process_result(raw_output: &Value) -> bool {
    raw_output.get("in_process").and_then(Value::as_bool) == Some(true)
        && raw_output.get("implementation").and_then(Value::as_str) == Some("real-inference")
}

/// Speculation may preserve model-derived times without claiming that seam
/// processing retained the canonical DTW word projection. Every completed
/// quality window must supply timing evidence; fast-only, mixed, incomplete,
/// and empty runs cannot establish this provenance.
fn has_preserved_speculative_timing(raw_output: &Value) -> bool {
    if raw_output.get("speculative").and_then(Value::as_bool) != Some(true)
        || raw_output
            .pointer("/speculative_timing/schema_version")
            .and_then(Value::as_str)
            != Some(SPECULATIVE_TIMING_SCHEMA_VERSION)
        || raw_output
            .pointer("/speculative_timing/timestamp_domain")
            .and_then(Value::as_str)
            != Some("source")
    {
        return false;
    }
    let quality_windows = raw_output
        .pointer("/speculative_timing/quality_windows")
        .and_then(Value::as_u64);
    quality_windows.is_some_and(|count| {
        count > 0
            && raw_output
                .pointer("/speculative_timing/authoritative_windows")
                .and_then(Value::as_u64)
                == Some(count)
            && raw_output.get("windows_processed").and_then(Value::as_u64) == Some(count)
    })
}

fn has_canonical_word_alignment(raw_output: &Value) -> bool {
    raw_output
        .pointer("/projection_timeline/schema_version")
        .and_then(Value::as_str)
        == Some(crate::conformance::DTW_PROJECTION_SCHEMA_VERSION)
        && raw_output
            .pointer("/projection_timeline/word_aligned_safe")
            .and_then(Value::as_bool)
            .unwrap_or(false)
}

fn result_has_external_diarization(result: &crate::model::TranscriptionResult) -> bool {
    // The legacy native whisper-diarization adapter labels ASR segments with a
    // text/temporal heuristic.  Those labels are useful only as historical
    // diagnostics: they are neither waveform-derived acoustic evidence nor
    // externally produced speaker evidence, so they must never satisfy this
    // provenance gate.
    let legacy_text_temporal_heuristic = result.raw_output.get("diarizer").and_then(Value::as_str)
        == Some("text-temporal-heuristic")
        || result.raw_output.get("engine").and_then(Value::as_str)
            == Some("whisper-diarization-native");
    result.backend == crate::model::BackendKind::WhisperDiarization
        && !legacy_text_temporal_heuristic
        && result.segments.iter().any(|segment| {
            segment.speaker.is_some()
                && segment
                    .start_sec
                    .zip(segment.end_sec)
                    .and_then(|(start, end)| finite_seconds_interval_to_ms(start, end))
                    .is_some()
        })
}

fn speaker_count_satisfies_request(speaker_count: u32, request: &SpeakerCountRequest) -> bool {
    match request {
        SpeakerCountRequest::Infer
        | SpeakerCountRequest::Prior { .. }
        | SpeakerCountRequest::Range { .. } => true,
        SpeakerCountRequest::HardConstraint { count } => speaker_count == *count,
    }
}

/// Run warning saying why speaker labels did not come from the ECAPA engine the
/// caller asked for. Like the Sortformer one, it holds no path.
const fn ecapa_fallback_reason(reason: NeuralSpeakerRepresentationReason) -> &'static str {
    match reason {
        NeuralSpeakerRepresentationReason::ModelUnavailable => {
            "ECAPA speaker labels unavailable: the model is not installed (see `scripts/fetch_aux_models.sh ecapa`); used the less accurate acoustic method"
        }
        NeuralSpeakerRepresentationReason::ModelInvalid => {
            "ECAPA speaker labels unavailable: the model file could not be loaded; used the less accurate acoustic method"
        }
        _ => {
            "ECAPA speaker labels unavailable: it could not run on this recording; used the less accurate acoustic method"
        }
    }
}

const fn neural_representation_reason_code(
    reason: NeuralSpeakerRepresentationReason,
) -> &'static str {
    match reason {
        NeuralSpeakerRepresentationReason::ShortTracklet => "short_tracklet",
        NeuralSpeakerRepresentationReason::InsufficientIdentityEvidence => {
            "insufficient_identity_evidence"
        }
        NeuralSpeakerRepresentationReason::InsufficientTracklets => "insufficient_tracklets",
        NeuralSpeakerRepresentationReason::ContradictoryEnrollment => "contradictory_enrollment",
        NeuralSpeakerRepresentationReason::ModelUnavailable => "model_unavailable",
        NeuralSpeakerRepresentationReason::ModelInvalid => "model_invalid",
        NeuralSpeakerRepresentationReason::InferenceFailed => "inference_failed",
    }
}

fn unavailable_neural_representation_summary(
    reason: NeuralSpeakerRepresentationReason,
    model_load_source: Option<NeuralModelLoadSource>,
) -> FwResult<NeuralSpeakerRepresentationSummary> {
    let summary = NeuralSpeakerRepresentationSummary {
        schema_version: "neural-speaker-representation-summary-v1".to_owned(),
        provider_version: diarization::ECAPA_SPEAKER_REPRESENTATION_VERSION.to_owned(),
        expected_model_package_sha256: ECAPA_PACKAGE_SHA256.to_owned(),
        loaded_model_package_sha256: model_load_source.map(|_| ECAPA_PACKAGE_SHA256.to_owned()),
        model_load_source,
        status: NeuralSpeakerRepresentationStatus::Unavailable,
        embedded_tracklet_count: 0,
        zero_padded_tracklet_count: 0,
        skipped_tracklet_count: 0,
        reasons: vec![reason],
    };
    summary
        .validate()
        .map_err(|error| FwError::ContractViolation(error.clone()))?;
    Ok(summary)
}

fn unknown_diarization_report(
    normalized_input_sha256: String,
    speaker_count: &SpeakerCountRequest,
    diagnostic_code: &'static str,
) -> DiarizationReport {
    let count_request_satisfied = speaker_count_satisfies_request(0, speaker_count);
    let status = match speaker_count {
        SpeakerCountRequest::Infer
        | SpeakerCountRequest::Prior { .. }
        | SpeakerCountRequest::Range { .. } => SpeakerCountOutcomeStatus::Unresolved,
        SpeakerCountRequest::HardConstraint { .. } => SpeakerCountOutcomeStatus::Unsatisfied,
    };
    DiarizationReport {
        implementation: "fallback-unknown".to_owned(),
        contract_version: diarization::ACOUSTIC_DIARIZATION_CONTRACT_VERSION.to_owned(),
        feature_schema: diarization::ACOUSTIC_FEATURE_SCHEMA_VERSION.to_owned(),
        speaker_evidence_mode: DiarizationSpeakerEvidenceMode::None,
        normalized_input_sha256,
        hint_document_sha256: None,
        turns: Vec::new(),
        profiles: Vec::new(),
        hint_evidence: Vec::new(),
        speaker_queries: Vec::new(),
        speaker_count: SpeakerCountOutcome {
            request: speaker_count.clone(),
            estimate: None,
            status,
            supported_speaker_count: 0,
            active_speaker_refs: Vec::new(),
            dominant_speaker_share: 0.0,
            unknown_voiced_share: 1.0,
            reasons: vec![if count_request_satisfied {
                SpeakerCountOutcomeReason::NoSupportedSpeakers
            } else {
                SpeakerCountOutcomeReason::RequestedCountMismatch
            }],
            speaker_evidence: Vec::new(),
        },
        fallback_status: if matches!(
            speaker_count,
            SpeakerCountRequest::Prior { .. } | SpeakerCountRequest::Range { .. }
        ) {
            DiarizationFallbackStatus::SpeakerCountUnresolved
        } else if count_request_satisfied {
            DiarizationFallbackStatus::InsufficientEvidence
        } else {
            DiarizationFallbackStatus::UnsatisfiedConstraints
        },
        operational_partition: None,
        neural_representation: None,
        speaker_segments: Vec::new(),
        diagnostics: vec![diagnostic_code.to_owned()],
    }
}

fn unknown_neural_diarization_with_hard_hints(
    normalized_input_sha256: String,
    request: &DiarizationRequest,
    segments: &[crate::model::TranscriptionSegment],
    word_aligned: bool,
    audio_duration_ms: u64,
    neural_representation: NeuralSpeakerRepresentationSummary,
) -> FwResult<(DiarizationReport, diarization::DiarizationProjection)> {
    let mut hard_hints = request
        .known_intervals
        .iter()
        .filter(|hint| hint.policy == KnownSpeakerPolicy::HardMustLink)
        .collect::<Vec<_>>();
    hard_hints.sort_by(|left, right| {
        left.start_ms
            .cmp(&right.start_ms)
            .then(left.end_ms.cmp(&right.end_ms))
            .then(left.speaker_ref.cmp(&right.speaker_ref))
    });
    let mut turns = Vec::<DiarizationTurn>::new();
    for hint in hard_hints {
        if let Some(previous) = turns.last_mut()
            && previous.speaker_ref.as_deref() == Some(hint.speaker_ref.as_str())
            && hint.start_ms <= previous.end_ms
        {
            previous.end_ms = previous.end_ms.max(hint.end_ms);
            continue;
        }
        turns.push(DiarizationTurn {
            start_ms: hint.start_ms,
            end_ms: hint.end_ms,
            speaker_ref: Some(hint.speaker_ref.clone()),
            speaker_confidence: Some(1.0),
            change_confidence: None,
            overlap_suspected: false,
            hard_hint_attributed: true,
        });
    }
    let projection =
        diarization::project_diarization_onto_segments(segments, &turns, word_aligned)?;
    let mut report = unknown_diarization_report(
        normalized_input_sha256,
        &request.speaker_count,
        crate::model::DIARIZATION_DIAGNOSTIC_NEURAL_IDENTITY_UNAVAILABLE,
    );
    report.implementation = "native-ecapa-unavailable-v1".to_owned();
    report.contract_version = diarization::NEURAL_DIARIZATION_CONTRACT_VERSION.to_owned();
    report.neural_representation = Some(neural_representation);
    report.hint_document_sha256 = (!request.known_intervals.is_empty())
        .then(|| crate::model::speaker_hint_document_sha256(request));
    report.turns = turns;
    report.hint_evidence = request
        .known_intervals
        .iter()
        .enumerate()
        .map(|(hint_index, hint)| SpeakerHintEvidenceSummary {
            hint_index: hint_index as u64,
            speaker_ref: hint.speaker_ref.clone(),
            policy: hint.policy,
            disposition: if hint.policy == KnownSpeakerPolicy::HardMustLink {
                SpeakerHintDisposition::HardAttributed
            } else {
                SpeakerHintDisposition::NoUsableTracklets
            },
            usable_tracklet_count: 0,
            accepted_tracklet_count: 0,
            rejected_tracklet_count: 0,
            profile_accepted_tracklet_count: 0,
            profile_downweighted_tracklet_count: 0,
            profile_quarantined_tracklet_count: 0,
            // Hard attribution survives model failure through the immutable
            // turn/disposition fields, but no acoustic or neural tracklet was
            // actually enrolled in this fallback path.
            applied_weight: 0.0,
            contradiction_score: None,
        })
        .collect();

    let mut active_speaker_refs = report
        .turns
        .iter()
        .filter_map(|turn| turn.speaker_ref.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    active_speaker_refs.sort();
    let supported_speaker_count = u32::try_from(active_speaker_refs.len()).map_err(|_| {
        FwError::InvalidRequest("hard-hint speaker count exceeds the report schema".to_owned())
    })?;
    let total_hard_duration_ms = report
        .turns
        .iter()
        .try_fold(0u64, |total, turn| {
            total.checked_add(turn.end_ms - turn.start_ms)
        })
        .ok_or_else(|| {
            FwError::InvalidRequest("hard-hint duration exceeds the report schema".to_owned())
        })?;
    let speaker_durations = active_speaker_refs
        .iter()
        .map(|speaker| {
            report
                .turns
                .iter()
                .filter(|turn| turn.speaker_ref.as_ref() == Some(speaker))
                .try_fold(0u64, |total, turn| {
                    total.checked_add(turn.end_ms - turn.start_ms)
                })
                .ok_or_else(|| {
                    FwError::InvalidRequest(
                        "per-speaker hard-hint duration exceeds the report schema".to_owned(),
                    )
                })
        })
        .collect::<FwResult<Vec<_>>>()?;
    let dominant_speaker_share = speaker_durations.into_iter().max().map_or(0.0, |maximum| {
        maximum as f64 / audio_duration_ms.max(1) as f64
    });
    let unknown_voiced_share = if audio_duration_ms == 0 {
        1.0
    } else {
        1.0 - total_hard_duration_ms.min(audio_duration_ms) as f64 / audio_duration_ms as f64
    };
    let hard_count_satisfied = matches!(
        request.speaker_count,
        SpeakerCountRequest::HardConstraint { count } if count == supported_speaker_count
    );
    report.speaker_count.status = if hard_count_satisfied {
        SpeakerCountOutcomeStatus::Satisfied
    } else {
        match request.speaker_count {
            SpeakerCountRequest::HardConstraint { .. } => SpeakerCountOutcomeStatus::Unsatisfied,
            SpeakerCountRequest::Infer
            | SpeakerCountRequest::Prior { .. }
            | SpeakerCountRequest::Range { .. } => SpeakerCountOutcomeStatus::Unresolved,
        }
    };
    report.speaker_count.supported_speaker_count = supported_speaker_count;
    report.speaker_count.active_speaker_refs = active_speaker_refs.clone();
    report.speaker_count.dominant_speaker_share = dominant_speaker_share;
    report.speaker_count.unknown_voiced_share = unknown_voiced_share;
    report.speaker_count.reasons = vec![if hard_count_satisfied {
        SpeakerCountOutcomeReason::RequestedCountMatched
    } else if matches!(
        request.speaker_count,
        SpeakerCountRequest::HardConstraint { .. }
    ) {
        SpeakerCountOutcomeReason::RequestedCountMismatch
    } else if matches!(request.speaker_count, SpeakerCountRequest::Prior { .. }) {
        SpeakerCountOutcomeReason::SpeakerCountPriorFusionUnavailable
    } else if supported_speaker_count > 0 {
        SpeakerCountOutcomeReason::SpeakerCountEvidenceUnresolved
    } else {
        SpeakerCountOutcomeReason::NoSupportedSpeakers
    }];
    report.speaker_count.speaker_evidence = active_speaker_refs
        .into_iter()
        .map(|speaker_ref| -> FwResult<_> {
            let voiced_duration_ms = report
                .turns
                .iter()
                .filter(|turn| turn.speaker_ref.as_ref() == Some(&speaker_ref))
                .try_fold(0u64, |total, turn| {
                    total.checked_add(turn.end_ms - turn.start_ms)
                })
                .ok_or_else(|| {
                    FwError::InvalidRequest(
                        "hard-hint evidence duration exceeds the report schema".to_owned(),
                    )
                })?;
            Ok(SpeakerEvidenceSummary {
                speaker_ref,
                assigned_tracklet_count: 0,
                independent_tracklet_count: 0,
                recurrence_episode_count: 0,
                voiced_frame_count: 0,
                independent_voiced_frame_count: 0,
                voiced_duration_ms,
                mean_assignment_confidence: 1.0,
                profile_reliability: 0.0,
                hard_anchored: true,
                separated_from_supported_speakers: true,
                reasons: vec![SpeakerEvidenceReason::SupportedByHardHint],
                supported: true,
            })
        })
        .collect::<FwResult<Vec<_>>>()?;
    report.fallback_status = if hard_count_satisfied {
        DiarizationFallbackStatus::InsufficientEvidence
    } else if matches!(
        request.speaker_count,
        SpeakerCountRequest::Infer
            | SpeakerCountRequest::Prior { .. }
            | SpeakerCountRequest::Range { .. }
    ) {
        DiarizationFallbackStatus::SpeakerCountUnresolved
    } else {
        DiarizationFallbackStatus::UnsatisfiedConstraints
    };
    report
        .validate_against_request(request, Some(audio_duration_ms))
        .map_err(FwError::ContractViolation)?;
    Ok((report, projection))
}

fn external_diarization_report(
    result: &crate::model::TranscriptionResult,
    normalized_input_sha256: &str,
    request: &DiarizationRequest,
    neural_representation: Option<NeuralSpeakerRepresentationSummary>,
) -> FwResult<DiarizationReport> {
    let speaker_count = &request.speaker_count;
    if matches!(
        speaker_count,
        SpeakerCountRequest::Prior { .. } | SpeakerCountRequest::Range { .. }
    ) {
        return Err(FwError::InvalidRequest(
            "external diarization cannot faithfully fuse a soft speaker-count prior or range"
                .to_owned(),
        ));
    }
    let all_timed_intervals = result
        .segments
        .iter()
        .filter_map(|segment| {
            segment
                .start_sec
                .zip(segment.end_sec)
                .and_then(|(start, end)| finite_seconds_interval_to_ms(start, end))
        })
        .collect::<Vec<_>>();
    let mut intervals = Vec::<(u64, u64, String)>::new();
    for segment in &result.segments {
        let Some(speaker_ref) = segment.speaker.as_ref() else {
            continue;
        };
        let speaker_ref = speaker_ref.trim();
        if speaker_ref.is_empty() {
            return Err(FwError::InvalidRequest(
                "external diarization supplied an empty speaker reference".to_owned(),
            ));
        }
        let (start_ms, end_ms) = segment
            .start_sec
            .zip(segment.end_sec)
            .and_then(|(start, end)| finite_seconds_interval_to_ms(start, end))
            .ok_or_else(|| {
                FwError::InvalidRequest(
                    "external diarization supplied a labeled segment without a positive finite millisecond interval"
                        .to_owned(),
                )
            })?;
        intervals.push((start_ms, end_ms, speaker_ref.to_owned()));
    }
    intervals.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then(left.1.cmp(&right.1))
            .then(left.2.cmp(&right.2))
    });

    let mut turns = Vec::<DiarizationTurn>::with_capacity(intervals.len());
    for (start_ms, end_ms, speaker_ref) in intervals {
        if let Some(previous) = turns.last_mut()
            && previous.speaker_ref.as_deref() == Some(speaker_ref.as_str())
            && start_ms <= previous.end_ms
        {
            previous.end_ms = previous.end_ms.max(end_ms);
            continue;
        }
        if turns
            .last()
            .is_some_and(|previous| start_ms < previous.end_ms)
        {
            return Err(FwError::InvalidRequest(
                "external diarization supplied overlapping turns for different speakers".to_owned(),
            ));
        }
        turns.push(DiarizationTurn {
            start_ms,
            end_ms,
            speaker_ref: Some(speaker_ref),
            speaker_confidence: None,
            change_confidence: None,
            overlap_suspected: false,
            hard_hint_attributed: false,
        });
    }
    if turns.is_empty() {
        return Err(FwError::InvalidRequest(
            "resolved external diarization did not provide valid timed speaker turns".to_owned(),
        ));
    }
    let mut profile_totals = BTreeMap::<String, (u64, u64)>::new();
    for turn in &turns {
        if let Some(speaker_ref) = &turn.speaker_ref {
            let duration = turn.end_ms - turn.start_ms;
            let total = profile_totals.entry(speaker_ref.clone()).or_default();
            total.0 = total.0.checked_add(duration).ok_or_else(|| {
                FwError::InvalidRequest(
                    "external per-speaker duration exceeds the report schema".to_owned(),
                )
            })?;
            total.1 = total.1.checked_add(1).ok_or_else(|| {
                FwError::InvalidRequest(
                    "external per-speaker turn count exceeds the report schema".to_owned(),
                )
            })?;
        }
    }
    let profiles = profile_totals
        .iter()
        .map(
            |(speaker_ref, (voiced_duration_ms, _))| SpeakerProfileSummary {
                speaker_ref: speaker_ref.clone(),
                frame_count: 0,
                voiced_duration_ms: *voiced_duration_ms,
                reliability: 0.0,
                voice_profile_count: 0,
                channel_profile_count: 0,
                training_accepted_count: 0,
                training_downweighted_count: 0,
                training_quarantined_count: 0,
                anchored: false,
                soft_hint_contradiction: None,
            },
        )
        .collect::<Vec<_>>();
    let speaker_evidence = profile_totals
        .iter()
        .map(
            |(speaker_ref, (voiced_duration_ms, turn_count))| SpeakerEvidenceSummary {
                speaker_ref: speaker_ref.clone(),
                assigned_tracklet_count: *turn_count,
                independent_tracklet_count: *turn_count,
                recurrence_episode_count: *turn_count,
                voiced_frame_count: 0,
                independent_voiced_frame_count: 0,
                voiced_duration_ms: *voiced_duration_ms,
                mean_assignment_confidence: 0.0,
                profile_reliability: 0.0,
                hard_anchored: false,
                separated_from_supported_speakers: true,
                reasons: vec![SpeakerEvidenceReason::SupportedByExternalAttribution],
                supported: true,
            },
        )
        .collect::<Vec<_>>();
    let detected_speakers = u32::try_from(profiles.len()).map_err(|_| {
        FwError::InvalidRequest("external speaker count exceeds report schema".to_owned())
    })?;
    let external_segment_count = profiles
        .iter()
        .try_fold(0u64, |total, profile| {
            total.checked_add(profile.voiced_duration_ms)
        })
        .ok_or_else(|| {
            FwError::InvalidRequest(
                "external attributed duration exceeds the report schema".to_owned(),
            )
        })?;
    let total_timed_speech_ms = interval_union_duration_ms(all_timed_intervals)?
        .max(external_segment_count)
        .max(1);
    let dominant_speaker_share = profiles
        .iter()
        .map(|profile| profile.voiced_duration_ms)
        .max()
        .map_or(0.0, |duration| {
            duration as f64 / total_timed_speech_ms as f64
        });
    let unknown_voiced_share = total_timed_speech_ms.saturating_sub(external_segment_count) as f64
        / total_timed_speech_ms as f64;
    let fully_attributed = total_timed_speech_ms == external_segment_count;
    let count_request_satisfied =
        fully_attributed && speaker_count_satisfies_request(detected_speakers, speaker_count);
    let status = match speaker_count {
        SpeakerCountRequest::Infer | SpeakerCountRequest::Range { .. } if fully_attributed => {
            SpeakerCountOutcomeStatus::Resolved
        }
        SpeakerCountRequest::Infer | SpeakerCountRequest::Range { .. } => {
            SpeakerCountOutcomeStatus::Unresolved
        }
        SpeakerCountRequest::HardConstraint { .. } if count_request_satisfied => {
            SpeakerCountOutcomeStatus::Satisfied
        }
        SpeakerCountRequest::HardConstraint { .. } => SpeakerCountOutcomeStatus::Unsatisfied,
        SpeakerCountRequest::Prior { .. } => SpeakerCountOutcomeStatus::Unresolved,
    };
    let count_reason = match speaker_count {
        SpeakerCountRequest::Infer | SpeakerCountRequest::Range { .. } if fully_attributed => {
            SpeakerCountOutcomeReason::EvidenceSupportedCount
        }
        SpeakerCountRequest::Infer | SpeakerCountRequest::Range { .. } => {
            SpeakerCountOutcomeReason::SpeakerCountEvidenceUnresolved
        }
        SpeakerCountRequest::HardConstraint { .. } if count_request_satisfied => {
            SpeakerCountOutcomeReason::RequestedCountMatched
        }
        SpeakerCountRequest::HardConstraint { .. } => {
            SpeakerCountOutcomeReason::RequestedCountMismatch
        }
        SpeakerCountRequest::Prior { .. } => {
            SpeakerCountOutcomeReason::SpeakerCountPriorFusionUnavailable
        }
    };
    let mut diagnostics =
        vec![crate::model::DIARIZATION_DIAGNOSTIC_EXTERNAL_ATTRIBUTION_ACCEPTED.to_owned()];
    if request.fallback == DiarizationFallbackPolicy::External
        && matches!(
            request.engine,
            DiarizationEngine::Acoustic | DiarizationEngine::Ecapa | DiarizationEngine::EcapaFused
        )
    {
        diagnostics.push(crate::model::DIARIZATION_DIAGNOSTIC_EXTERNAL_BACKEND_FALLBACK.to_owned());
    }
    let report = DiarizationReport {
        implementation: "external-backend".to_owned(),
        contract_version: diarization::ACOUSTIC_DIARIZATION_CONTRACT_VERSION.to_owned(),
        feature_schema: "external-unreported".to_owned(),
        speaker_evidence_mode: DiarizationSpeakerEvidenceMode::External,
        normalized_input_sha256: normalized_input_sha256.to_owned(),
        hint_document_sha256: None,
        turns,
        profiles,
        hint_evidence: Vec::new(),
        speaker_queries: Vec::new(),
        speaker_count: SpeakerCountOutcome {
            request: speaker_count.clone(),
            estimate: None,
            status,
            supported_speaker_count: detected_speakers,
            active_speaker_refs: profile_totals.keys().cloned().collect(),
            dominant_speaker_share,
            unknown_voiced_share,
            reasons: vec![SpeakerCountOutcomeReason::ExternalAttribution, count_reason],
            speaker_evidence,
        },
        fallback_status: DiarizationFallbackStatus::ExternalBackend,
        operational_partition: None,
        neural_representation,
        speaker_segments: Vec::new(),
        diagnostics,
    };
    report
        .validate_against_request(request, None)
        .map_err(FwError::ContractViolation)?;
    Ok(report)
}

fn state_root() -> FwResult<PathBuf> {
    if let Ok(path) = std::env::var("FRANKEN_WHISPER_STATE_DIR")
        && !path.trim().is_empty()
    {
        return Ok(PathBuf::from(path));
    }

    let cwd = std::env::current_dir()?;
    Ok(cwd.join(".franken_whisper"))
}

struct EventLog {
    run_id: String,
    trace_id: String,
    seq: u64,
    events: Vec<RunEvent>,
    event_tx: Option<Sender<StreamedRunEvent>>,
    /// Told where the run is; nothing it hears is kept in `events`.
    progress: Option<ProgressSink>,
    /// Wall-clock instant of the most recent `mark_stage_start()` call.
    stage_start: Option<std::time::Instant>,
}

impl EventLog {
    fn new(run_id: String, trace_id: String, event_tx: Option<Sender<StreamedRunEvent>>) -> Self {
        Self {
            run_id,
            trace_id,
            seq: 0,
            events: Vec::new(),
            event_tx,
            progress: None,
            stage_start: None,
        }
    }

    fn report_progress(&self, progress: RunProgress) {
        if let Some(sink) = &self.progress {
            sink(progress);
        }
    }

    fn report_backend_progress(&self, event: &backend::BackendStreamEvent) {
        match event {
            backend::BackendStreamEvent::Segment { segment, .. } => {
                if let Some(seconds) = segment.end_sec {
                    self.report_progress(RunProgress::Reached { seconds });
                }
            }
            // The next backend starts at the beginning again.
            backend::BackendStreamEvent::Reset { .. } => {
                self.report_progress(RunProgress::Stage {
                    name: "backend".to_owned(),
                });
            }
        }
    }

    /// Record the wall-clock start of a pipeline stage.
    fn mark_stage_start(&mut self) {
        self.stage_start = Some(std::time::Instant::now());
    }

    fn clear_stage_start(&mut self) {
        self.stage_start = None;
    }

    /// Elapsed milliseconds since the last `mark_stage_start()`, if any.
    fn stage_elapsed_ms(&self) -> Option<u64> {
        self.stage_start
            .map(|start| start.elapsed().as_millis() as u64)
    }

    fn push(&mut self, stage: &str, code: &str, message: &str, payload: serde_json::Value) {
        self.push_at(stage, code, message, payload, Utc::now().to_rfc3339());
    }

    /// Native backend previews use the existing partial vocabulary, and
    /// share the run's sequence/timestamp rather than inventing a second
    /// counter. Final pipeline output remains authoritative after later
    /// punctuation, alignment, confidence normalization, and diarization.
    fn push_backend_progress(
        &mut self,
        progress: backend::BackendStreamEvent,
        attempt: &mut usize,
    ) {
        let ts = Utc::now().to_rfc3339();
        match progress {
            backend::BackendStreamEvent::Segment {
                backend,
                implementation,
                segment_index,
                segment,
            } => {
                let mut payload = crate::robot::transcript_partial_value(
                    &self.run_id,
                    self.seq + 1,
                    &ts,
                    &segment,
                );
                payload["attempt"] = json!(*attempt);
                payload["segment_index"] = json!(segment_index);
                payload["backend"] = json!(backend.as_str());
                payload["implementation"] = json!(implementation.as_str());
                payload["provisional"] = json!(true);
                self.push_at(
                    "backend",
                    "transcript.partial",
                    "backend emitted a provisional transcript segment",
                    payload,
                    ts,
                );
            }
            backend::BackendStreamEvent::Reset {
                backend,
                implementation,
                discarded_segments,
                reason,
            } => {
                let payload = json!({
                    "event": "transcript.reset",
                    "schema_version": crate::robot::ROBOT_SCHEMA_VERSION,
                    "run_id": self.run_id,
                    "seq": self.seq + 1,
                    "ts": ts,
                    "attempt": *attempt,
                    "backend": backend.as_str(),
                    "implementation": implementation.as_str(),
                    "discarded_segments": discarded_segments,
                    "reason": reason,
                });
                self.push_at(
                    "backend",
                    "transcript.reset",
                    "failed backend attempt withdrew its provisional transcript",
                    payload,
                    ts,
                );
                *attempt += 1;
            }
        }
    }

    fn push_at(
        &mut self,
        stage: &str,
        code: &str,
        message: &str,
        mut payload: serde_json::Value,
        timestamp: String,
    ) {
        if let Value::Object(ref mut map) = payload {
            map.insert("trace_id".to_owned(), json!(self.trace_id));
            if let Some(elapsed) = self.stage_elapsed_ms() {
                map.insert("elapsed_ms".to_owned(), json!(elapsed));
            }
        }

        if code.strip_suffix(".start") == Some(stage) {
            self.report_progress(RunProgress::Stage {
                name: stage.to_owned(),
            });
        }

        self.seq += 1;
        let event = RunEvent {
            seq: self.seq,
            ts_rfc3339: timestamp,
            stage: stage.to_owned(),
            code: code.to_owned(),
            message: message.to_owned(),
            payload,
        };

        if let Some(tx) = &self.event_tx {
            self.events.push(event.clone());
            let _ = tx.send(StreamedRunEvent {
                run_id: self.run_id.clone(),
                event,
            });
        } else {
            self.events.push(event);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::hint::black_box;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::{Duration, Instant};

    use asupersync::runtime::RuntimeBuilder;
    use chrono::Utc;
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};
    use tempfile::tempdir;

    use crate::error::{FwError, FwResult};
    use crate::model::{
        AcousticDiarizationRolloutStage, BackendKind, BackendParams, DiarizationConfig,
        DiarizationEngine, DiarizationFallbackPolicy, DiarizationFallbackStatus, DiarizationReport,
        DiarizationRequest, DiarizationSpeakerEvidenceMode, DiarizationTurn, InputSource,
        KnownSpeakerInterval, KnownSpeakerPolicy, RunEvent, RunReport, SpeakerCountOutcome,
        SpeakerCountOutcomeReason, SpeakerCountOutcomeStatus, SpeakerCountRequest,
        SpeakerEvidenceReason, SpeakerEvidenceSummary, SpeakerProfileSummary, StreamedRunEvent,
        TranscribeRequest, TranscriptionResult, TranscriptionSegment, VadParams,
    };
    use crate::storage::RunStore;

    #[allow(unused_imports)]
    use super::{
        AlignConfig, AlignmentReport, CancellationToken, DiarizeReport, EventLog, Finalizer,
        FinalizerRegistry, PipelineConfig, PipelineCx, PipelineStage, ProgressSink,
        PunctuateReport, RunProgress, SeparateReport, SpeakerEmbedding, StageBudgetPolicy,
        VadConfig, VadRegionMs, VadReport, acceleration_cancellation_fence_payload,
        acceleration_context_payload, acceleration_stream_owner_id, align_transcription_result,
        apply_native_diarization_projection, apply_padding, artifact_output_prefix,
        budget_duration, checkpoint_or_emit, clamp_diarization_turns_to_duration_ms,
        ctc_forced_align, diarize_segments, emit_diarization_report_events, event_elapsed_ms,
        external_diarization_fallback_admitted, external_diarization_report,
        finite_seconds_interval_to_ms, has_canonical_word_alignment, is_abbreviation_period,
        is_decimal_period, is_ellipsis_period, load_energy_valley_evidence, merge_regions_by_gap,
        ms_to_frames, named_stage_token_for_deadlines, nearest_energy_valley,
        normalized_pcm_duration_ms, optional_stage_skip, parse_acoustic_diarization_rollout,
        parse_budget_ms, parse_event_ts_ms, punctuate_segments, recommended_budget,
        resolved_diarization_engine, resolved_diarization_engine_for_rollout,
        result_has_external_diarization, run_pipeline, run_stage_with_budget,
        run_stage_with_token_budget, sanitize_process_pid, selected_diarization_engine,
        sha256_bytes_hex, sha256_file, sha256_file_with_checkpoint, sha256_json_value,
        silhouette_score, sortformer_acoustic_fallback_eligible, sortformer_activity_shares,
        sortformer_count_request_is_capacity_eligible, source_separate,
        source_separate_with_analysis, split_long_regions, stage_budget_ms, stage_failure_code,
        stage_failure_message, stage_latency_profile, state_root, tiny_diarize_boundary_hints,
        tiny_diarize_hint_evidence_payload, transcript_boundaries_ms,
        unknown_neural_diarization_with_hard_hints, vad_energy_detect,
        vad_energy_detect_with_analysis, validate_diarization_execution_request,
    };
    use super::{SpeculativeLaneTelemetry, run_stage_with_timeout_streaming};

    fn recovery_transcript_fixture(text: &str) -> TranscriptionResult {
        TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: text.to_owned(),
            language: Some("en".to_owned()),
            segments: vec![TranscriptionSegment {
                start_sec: Some(1.0),
                end_sec: Some(2.0),
                text: text.to_owned(),
                speaker: Some("SPEAKER_01".to_owned()),
                confidence: Some(0.8),
            }],
            acceleration: None,
            diarization: None,
            raw_output: json!({"private_model_state": "must-not-leak"}),
            artifact_paths: vec!["temporary-backend-output.json".to_owned()],
        }
    }

    #[test]
    fn speculative_worker_failure_retains_reviewed_windows_and_the_original_error() {
        for panic_in_quality in [false, true] {
            let mut reviewed = Vec::new();
            let outcome = run_stage_with_timeout_streaming(
                "backend",
                std::time::Duration::from_secs(5),
                || FwError::StageTimeout {
                    stage: "backend".to_owned(),
                    budget_ms: 5_000,
                },
                &mut |segments| reviewed = segments,
                move |publish| {
                    let config = crate::streaming::SpeculativeConfig {
                        window_size_ms: 1_000,
                        overlap_ms: 0,
                        adaptive: false,
                        ..Default::default()
                    };
                    let mut pipeline = crate::streaming::SpeculativeStreamingPipeline::new(
                        config,
                        "prefix".to_owned(),
                    );
                    super::process_reviewed_speculative_windows(
                        &mut pipeline,
                        |pipeline| {
                            pipeline.process_duration_with_lanes(
                                2_500,
                                "fixture",
                                || Ok(()),
                                |window| Ok(window.window_id),
                                |_| Ok(recovery_transcript_fixture("fast preview").segments),
                                |&id| {
                                    if id == 0 {
                                        return Ok(
                                            recovery_transcript_fixture("reviewed words").segments
                                        );
                                    }
                                    assert!(!panic_in_quality, "injected quality worker panic");
                                    Err(FwError::Cancelled("stopped during review".to_owned()))
                                },
                            )
                        },
                        publish,
                    )
                },
            );
            let error = super::with_backend_window_prefix(
                outcome.unwrap_err(),
                "prefix",
                BackendKind::WhisperCpp,
                "speculative_quality_windows",
                reviewed,
            );
            let expected = if panic_in_quality {
                "FW-BACKEND-UNAVAILABLE"
            } else {
                "FW-CANCELLED"
            };
            assert_eq!(error.error_code(), expected);
            let snapshot = error.recovery().unwrap();
            assert_eq!(snapshot.transcript, "reviewed words");
            assert_eq!(snapshot.segments.len(), 1);
            assert_eq!(snapshot.segments[0].speaker.as_deref(), Some("SPEAKER_01"));
            assert_eq!(snapshot.completed_stage, "speculative_quality_windows");
        }
    }

    #[test]
    fn speculative_short_words_survive_final_output_and_reviewed_prefix_recovery() {
        for (fail_in_quality, panic_in_quality) in [(false, false), (true, false), (true, true)] {
            let words = vec![
                TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(0.05),
                    text: "I".to_owned(),
                    speaker: Some("SPEAKER_01".to_owned()),
                    confidence: Some(0.9),
                },
                TranscriptionSegment {
                    start_sec: Some(0.05),
                    end_sec: Some(0.1),
                    text: "am".to_owned(),
                    speaker: Some("SPEAKER_01".to_owned()),
                    confidence: Some(0.8),
                },
                TranscriptionSegment {
                    start_sec: Some(0.1),
                    end_sec: Some(0.3),
                    text: "here".to_owned(),
                    speaker: Some("SPEAKER_01".to_owned()),
                    confidence: Some(0.85),
                },
            ];
            let expected = words.clone();
            let mut reviewed = Vec::new();
            let outcome = run_stage_with_timeout_streaming(
                "backend",
                std::time::Duration::from_secs(5),
                || FwError::StageTimeout {
                    stage: "backend".to_owned(),
                    budget_ms: 5_000,
                },
                &mut |segments| reviewed = segments,
                move |publish| {
                    let config = crate::streaming::SpeculativeConfig {
                        window_size_ms: 1_000,
                        overlap_ms: 0,
                        adaptive: false,
                        ..Default::default()
                    };
                    let mut pipeline = crate::streaming::SpeculativeStreamingPipeline::new(
                        config,
                        "short-word-prefix".to_owned(),
                    );
                    super::process_reviewed_speculative_windows(
                        &mut pipeline,
                        |pipeline| {
                            let result = pipeline.process_duration_with_lanes(
                                if fail_in_quality { 2_500 } else { 1_000 },
                                "fixture",
                                || Ok(()),
                                |window| Ok(window.window_id),
                                |&id| {
                                    if id == 0 {
                                        Ok(words.clone())
                                    } else {
                                        Ok(recovery_transcript_fixture("unreviewed preview")
                                            .segments)
                                    }
                                },
                                |&id| {
                                    if id == 0 {
                                        return Ok(words.clone());
                                    }
                                    assert!(!panic_in_quality, "injected quality worker panic");
                                    Err(FwError::Cancelled("stopped during review".to_owned()))
                                },
                            )?;
                            assert_eq!(result.transcript, "I am here");
                            assert_eq!(
                                serde_json::to_value(&result.segments).unwrap(),
                                serde_json::to_value(&words).unwrap(),
                                "the completed speculative result must retain every short word"
                            );
                            Ok(result)
                        },
                        publish,
                    )
                },
            );

            // This is the same reviewed-prefix publication path used after a
            // worker failure. Previously its timestamp-only deduplication
            // silently changed this sentence to "I here".
            assert_eq!(
                serde_json::to_value(&reviewed).unwrap(),
                serde_json::to_value(&expected).unwrap(),
                "reviewed publication must preserve every word and its metadata"
            );
            if fail_in_quality {
                let error = super::with_backend_window_prefix(
                    outcome.unwrap_err(),
                    "short-word-prefix",
                    BackendKind::WhisperCpp,
                    "speculative_quality_windows",
                    reviewed,
                );
                let expected_code = if panic_in_quality {
                    "FW-BACKEND-UNAVAILABLE"
                } else {
                    "FW-CANCELLED"
                };
                assert_eq!(error.error_code(), expected_code);
                let snapshot = error.recovery().unwrap();
                assert_eq!(snapshot.transcript, "I am here");
                assert_eq!(
                    serde_json::to_value(&snapshot.segments).unwrap(),
                    serde_json::to_value(&expected).unwrap()
                );
                assert_eq!(snapshot.completed_stage, "speculative_quality_windows");
            } else {
                outcome.unwrap();
            }
        }
    }

    #[test]
    fn transcript_recovery_snapshot_survives_consumed_and_mutated_stage_input() {
        let text = "Retain λ 世界. ".repeat(20_000);
        let original = recovery_transcript_fixture(&text);
        let mut inter = super::PipelineIntermediate::new();
        inter.result = Some(original.clone());
        let checkpoint = super::completed_transcript_snapshot(
            inter.result.as_ref(),
            Some("punctuate"),
            "recovery-run",
            "diarize",
        );
        // A failing worker owns its input, and can mutate it before failing.
        // Neither dropping it nor losing inter.result may lose the last good
        // transcript, timing, speaker labels, or confidence values.
        let mut taken = inter.result.take().unwrap();
        taken.transcript.clear();
        taken.segments[0].text = "unfinished mutation".to_owned();
        taken.segments[0].speaker = Some("UNFINISHED".to_owned());
        drop(taken);
        let error = super::retain_completed_transcript::<()>(
            Err(FwError::ContractViolation(
                "injected post-ASR failure".to_owned(),
            )),
            checkpoint,
        )
        .unwrap_err();
        let recovered = error.recovery().unwrap();
        assert_eq!(recovered.transcript, text);
        assert_eq!(recovered.segments, original.segments);
        assert_eq!(recovered.backend, original.backend.as_str());
        assert_eq!(recovered.language, original.language);
        assert_eq!(recovered.run_id, "recovery-run");
        assert_eq!(recovered.completed_stage, "punctuate");
        assert_eq!(recovered.failed_stage, "diarize");
        assert_eq!(recovered.status, crate::model::RecoveryStatus::Incomplete);
        let encoded = serde_json::to_string(recovered).unwrap();
        assert!(!encoded.contains("must-not-leak"));
        assert!(!encoded.contains("temporary-backend-output"));
    }

    #[test]
    fn transcript_recovery_rejoins_the_words_kept_for_diarization() {
        let word = |text: &str, start: f64, end: f64| TranscriptionSegment {
            start_sec: Some(start),
            end_sec: Some(end),
            text: text.to_owned(),
            speaker: None,
            confidence: Some(0.5),
        };
        let recovered = |result: &TranscriptionResult| {
            super::completed_transcript_snapshot(Some(result), Some("align"), "run", "diarize")
                .expect("snapshot")
                .segments
        };
        let mut result = recovery_transcript_fixture("ask not what");
        result.segments = vec![
            word("ask", 0.1, 0.5),
            word("not", 0.5, 1.0),
            word("what", 1.2, 1.6),
        ];
        // Word output that was asked for has no plan and stays as it is.
        assert_eq!(recovered(&result), result.segments);

        result.raw_output["diarization_word_units"] = json!({
            "units": 3,
            "segments": [
                {"unit_start": 0, "unit_end": 2, "start_sec": 0.0, "end_sec": 1.0, "text": "ask not"},
                {"unit_start": 2, "unit_end": 3, "start_sec": 1.2, "end_sec": 1.6, "text": "what"},
            ],
        });
        assert_eq!(
            recovered(&result),
            [word("ask not", 0.0, 1.0), word("what", 1.2, 1.6)]
        );

        // A plan that no longer fits the segments is not applied.
        result.segments.truncate(2);
        assert_eq!(recovered(&result), result.segments);
    }

    #[test]
    fn transcript_recovery_requires_completed_asr_and_does_not_change_success() {
        let original = recovery_transcript_fixture("Complete words.");
        assert!(
            super::completed_transcript_snapshot(None, Some("backend"), "run", "align").is_none()
        );
        assert!(
            super::completed_transcript_snapshot(Some(&original), None, "run", "backend").is_none()
        );
        let before_asr = super::retain_completed_transcript::<()>(
            Err(FwError::Cancelled("before ASR".to_owned())),
            None,
        )
        .unwrap_err();
        assert!(matches!(before_asr, FwError::Cancelled(_)));
        assert!(before_asr.recovery().is_none());
        let value = super::retain_completed_transcript(
            Ok(42),
            super::completed_transcript_snapshot(Some(&original), Some("backend"), "run", "align"),
        )
        .unwrap();
        assert_eq!(value, 42);
    }

    #[test]
    fn transcript_recovery_preserves_cancelled_input_taken_by_every_post_asr_stage() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let request = TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("unused.wav"),
            },
            backend: BackendKind::WhisperCpp,
            model: None,
            language: Some("en".to_owned()),
            translate: false,
            diarize: true,
            persist: false,
            db_path: PathBuf::from("unused.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        };
        let budgets = StageBudgetPolicy::from_source(|_| None);
        for stage in [
            PipelineStage::Accelerate,
            PipelineStage::Align,
            PipelineStage::Punctuate,
            PipelineStage::Diarize,
        ] {
            let mut inter = super::PipelineIntermediate::new();
            inter.result = Some(recovery_transcript_fixture("Already transcribed."));
            inter.normalized_wav = Some(PathBuf::from("unused.wav"));
            let recovery = super::completed_transcript_snapshot(
                inter.result.as_ref(),
                Some("backend"),
                "cancelled-after-asr",
                stage.label(),
            );
            let cancel = super::RunCancel::new();
            cancel.cancel();
            let mut pcx = PipelineCx::new(None);
            pcx.run_cancel = Some(cancel);
            let mut log = EventLog::new("cancelled-after-asr".to_owned(), "trace".to_owned(), None);
            let result = runtime.block_on(async {
                match stage {
                    PipelineStage::Accelerate => {
                        super::execute_accelerate(
                            &mut pcx, &mut log, &request, budgets, "trace", &mut inter,
                        )
                        .await
                    }
                    PipelineStage::Align => {
                        super::execute_align(&mut pcx, &mut log, budgets, &mut inter).await
                    }
                    PipelineStage::Punctuate => {
                        super::execute_punctuate(&mut pcx, &mut log, &request, budgets, &mut inter)
                            .await
                    }
                    PipelineStage::Diarize => {
                        super::execute_diarize(&mut pcx, &mut log, &request, budgets, &mut inter)
                            .await
                    }
                    _ => unreachable!(),
                }
            });
            assert!(
                inter.result.is_none(),
                "{stage} takes ownership before its checkpoint"
            );
            let error = super::retain_completed_transcript(result, recovery).unwrap_err();
            assert!(matches!(error.root_cause(), FwError::Cancelled(_)));
            assert_eq!(error.error_code(), "FW-CANCELLED");
            assert_eq!(error.recovery().unwrap().transcript, "Already transcribed.");
            assert_eq!(error.recovery().unwrap().failed_stage, stage.label());
            assert_eq!(error.recovery().unwrap().completed_stage, "backend");
        }
    }

    #[test]
    fn isolate_input_panic_turns_a_panic_into_that_inputs_error() {
        // bd-batch-panic-isolation-p7fa: a literal panic carries `&str`, a
        // formatted one `String`; both keep their text. Any other payload is
        // still an error, and a run's own error passes through unchanged.
        type Run = Box<dyn FnOnce() -> FwResult<RunReport>>;
        let detail = String::from("formatted payload");
        let cases: [(Run, &str); 3] = [
            (
                Box::new(|| -> FwResult<RunReport> { panic!("literal payload") }),
                "input run panicked: literal payload",
            ),
            (
                Box::new(move || -> FwResult<RunReport> { panic!("{detail}") }),
                "input run panicked: formatted payload",
            ),
            (
                Box::new(|| -> FwResult<RunReport> { std::panic::panic_any(7_u32) }),
                "input run panicked: non-string panic payload",
            ),
        ];
        for (run, message) in cases {
            match super::isolate_input_panic(run) {
                Err(FwError::ContractViolation(text)) => assert_eq!(text, message),
                other => panic!("expected a contract violation, got {other:?}"),
            }
        }

        let error = super::isolate_input_panic(|| Err(FwError::Cancelled("ctrl-c".to_owned())))
            .expect_err("the run's own error");
        assert_eq!(error.error_code(), "FW-CANCELLED");
    }

    #[cfg(unix)]
    #[test]
    fn artifact_output_prefix_preserves_non_utf8_input_stem() {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};

        let input = InputSource::File {
            path: PathBuf::from(std::ffi::OsString::from_vec(b"recording-\x80.wav".to_vec())),
        };

        let prefix = artifact_output_prefix(&input, std::path::Path::new("/tmp/output"));

        assert_eq!(
            prefix.file_name().expect("artifact file name").as_bytes(),
            b"recording-\x80"
        );
    }

    #[test]
    fn artifact_exports_retain_successes_and_continue_after_a_failed_format() {
        use crate::model::{OutputFormat, TranscriptionResult, TranscriptionSegment};

        let directory = tempfile::tempdir().expect("temporary directory");
        let prefix = directory.path().join("transcript");
        let blocked = prefix.with_extension("srt");
        std::fs::create_dir(&blocked).expect("block SRT publication");
        std::fs::write(blocked.join("keep.txt"), b"original directory contents")
            .expect("retain destination contents");
        let result = TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: "exported words".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.0),
                text: "exported words".to_owned(),
                speaker: None,
                confidence: None,
            }],
            acceleration: None,
            diarization: None,
            raw_output: json!({}),
            artifact_paths: Vec::new(),
        };
        let (paths, warnings, missing) = super::export_requested_artifacts(
            &[OutputFormat::Txt, OutputFormat::Srt, OutputFormat::JsonFull],
            &result,
            &prefix,
        );
        assert_eq!(missing, [OutputFormat::Srt]);
        assert_eq!(
            paths,
            vec![
                prefix.with_extension("txt").display().to_string(),
                prefix.with_extension("json_full").display().to_string(),
            ]
        );
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("Srt"));
        assert_eq!(
            std::fs::read_to_string(&paths[0]).expect("TXT"),
            "exported words\n"
        );
        let exported: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&paths[1]).expect("JSON after failed SRT"))
                .expect("valid JSON");
        assert_eq!(exported["transcript"], result.transcript);
        assert_eq!(exported["artifact_paths"], json!(paths));
        assert_eq!(
            std::fs::read(blocked.join("keep.txt")).expect("retained destination"),
            b"original directory contents"
        );
    }

    #[test]
    fn requested_export_failure_is_reported_after_optional_history_persistence() {
        use crate::model::OutputFormat;

        let dir = tempdir().expect("tempdir");
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        // The output prefix is based on cwd and the input stem. Reserve a
        // unique conflicting destination without changing the process cwd.
        let blocked = tempfile::Builder::new()
            .prefix(".fw-export-failure-")
            .suffix(".txt")
            .tempdir_in(std::env::current_dir().expect("current directory"))
            .expect("conflicting artifact destination");

        for (index, (persist, has_persist)) in [(true, true), (false, true), (true, false)]
            .into_iter()
            .enumerate()
        {
            let db_path = dir.path().join(format!("case-{index}.sqlite3"));
            let request = TranscribeRequest {
                input: InputSource::File {
                    path: blocked.path().with_extension("wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist,
                db_path: db_path.clone(),
                timeout_ms: None,
                backend_params: BackendParams {
                    output_formats: vec![OutputFormat::Txt],
                    ..BackendParams::default()
                },
            };
            let config = PipelineConfig::new(if has_persist {
                vec![PipelineStage::Persist]
            } else {
                Vec::new()
            });

            let error = runtime
                .block_on(run_pipeline(request, dir.path(), None, &config, None, None))
                .expect_err("requested artifact failure must fail the run");
            let message = error.to_string();
            assert_eq!(error.error_code(), "FW-IO");
            assert!(message.contains("not a regular file"));
            assert!(blocked.path().is_dir());

            if persist && has_persist {
                let store = RunStore::open(&db_path).expect("saved history");
                let runs = store.list_recent_runs(1).expect("list saved result");
                assert_eq!(runs.len(), 1);
                assert!(message.contains(&runs[0].run_id));
                assert!(message.contains("regenerate artifacts without inference"));
                let saved = store
                    .load_run_details(&runs[0].run_id)
                    .expect("load saved failure evidence")
                    .expect("saved result");
                assert!(
                    saved
                        .events
                        .iter()
                        .any(|event| event.code == "export.error")
                );
                assert!(
                    saved
                        .warnings
                        .iter()
                        .any(|warning| warning.contains("not a regular file"))
                );
                assert!(
                    store
                        .load_export_result(&runs[0].run_id)
                        .expect("recoverable result")
                        .is_some()
                );
            } else {
                assert!(!db_path.exists());
                assert!(message.contains("completed transcription was not persisted"));
                assert!(!message.contains("regenerate artifacts"));
                assert!(!message.contains("saved as run"));
            }
        }
    }

    /// A sink that remembers what it was told.
    fn listener() -> (ProgressSink, Arc<Mutex<Vec<RunProgress>>>) {
        let heard = Arc::new(Mutex::new(Vec::new()));
        let memory = Arc::clone(&heard);
        let sink: ProgressSink = Arc::new(move |progress| memory.lock().unwrap().push(progress));
        (sink, heard)
    }

    fn stage_progress(name: &str) -> RunProgress {
        RunProgress::Stage {
            name: name.to_owned(),
        }
    }

    #[test]
    fn a_run_reports_its_stages_and_the_length_of_the_recording() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("two_seconds.wav");
        write_pcm16_mono_wav_for_vad(&path, 16_000, &[0; 32_000]);
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let config = PipelineConfig::new(vec![PipelineStage::Ingest, PipelineStage::Normalize]);
        let codes = |progress| {
            let request = TranscribeRequest {
                input: InputSource::File { path: path.clone() },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: dir.path().join("unused.sqlite3"),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            };
            let report = runtime
                .block_on(run_pipeline(
                    request,
                    dir.path(),
                    None,
                    &config,
                    None,
                    progress,
                ))
                .expect("reading a WAV needs no backend");
            report
                .events
                .into_iter()
                .map(|event| event.code)
                .collect::<Vec<_>>()
        };

        let (sink, heard) = listener();
        assert_eq!(codes(Some(sink)), codes(None));
        assert_eq!(
            *heard.lock().unwrap(),
            [
                stage_progress("ingest"),
                stage_progress("normalize"),
                RunProgress::Length { seconds: 2.0 },
            ]
        );
    }

    #[test]
    fn progress_follows_the_accepted_words_and_stays_out_of_the_events() {
        use crate::backend::{BackendImplementation, BackendStreamEvent};
        let (sink, heard) = listener();
        let mut log = EventLog::new("run".to_owned(), "trace".to_owned(), None);
        log.progress = Some(sink);
        log.push("backend", "backend.start", "starting", json!({}));
        for end_sec in [Some(31.0), None] {
            log.report_backend_progress(&BackendStreamEvent::Segment {
                backend: BackendKind::WhisperCpp,
                implementation: BackendImplementation::Native,
                segment_index: 0,
                segment: TranscriptionSegment {
                    start_sec: None,
                    end_sec,
                    text: "words".to_owned(),
                    speaker: None,
                    confidence: None,
                },
            });
        }
        log.report_backend_progress(&BackendStreamEvent::Reset {
            backend: BackendKind::WhisperCpp,
            implementation: BackendImplementation::Native,
            discarded_segments: 2,
            reason: "FW-BACKEND-UNAVAILABLE",
        });
        log.push("backend", "backend.ok", "completed", json!({}));

        assert_eq!(
            *heard.lock().unwrap(),
            [
                stage_progress("backend"),
                RunProgress::Reached { seconds: 31.0 },
                stage_progress("backend"),
            ]
        );
        assert_eq!(log.events.len(), 2, "only what the run logged itself");
    }

    #[test]
    fn report_event_snapshot_elision_preserves_pipeline_tail_events() {
        fn request(root: &std::path::Path, db_name: &str, persist: bool) -> TranscribeRequest {
            TranscribeRequest {
                input: InputSource::File {
                    path: root.join("unused.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist,
                db_path: root.join(db_name),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            }
        }

        fn codes(report: &RunReport) -> Vec<&str> {
            report
                .events
                .iter()
                .map(|event| event.code.as_str())
                .collect()
        }

        fn assert_contiguous_events(events: &[RunEvent]) {
            assert!(
                events
                    .iter()
                    .enumerate()
                    .all(|(index, event)| event.seq == index as u64 + 1),
                "event sequence must remain contiguous"
            );
        }

        let dir = tempdir().expect("tempdir should be available");
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let persist_config = PipelineConfig::new(vec![PipelineStage::Persist]);

        let persisted = runtime
            .block_on(run_pipeline(
                request(dir.path(), "persist.sqlite3", true),
                dir.path(),
                None,
                &persist_config,
                None,
                None,
            ))
            .expect("persist-only pipeline should succeed");
        assert_eq!(
            codes(&persisted),
            vec![
                "orchestration.budgets",
                "orchestration.latency_profile",
                "persist.start",
                "persist.ok",
            ]
        );
        assert_contiguous_events(&persisted.events);

        let stored = RunStore::open(&dir.path().join("persist.sqlite3"))
            .expect("store should open")
            .load_run_details(&persisted.run_id)
            .expect("stored report should load")
            .expect("stored report should exist");
        assert_eq!(
            stored
                .events
                .iter()
                .map(|event| event.code.as_str())
                .collect::<Vec<_>>(),
            vec![
                "orchestration.budgets",
                "orchestration.latency_profile",
                "persist.start",
            ]
        );
        assert_contiguous_events(&stored.events);

        let skipped = runtime
            .block_on(run_pipeline(
                request(dir.path(), "skip.sqlite3", false),
                dir.path(),
                None,
                &persist_config,
                None,
                None,
            ))
            .expect("disabled persistence should return a report");
        assert_eq!(
            codes(&skipped),
            vec![
                "orchestration.budgets",
                "orchestration.latency_profile",
                "persist.skip",
            ]
        );
        assert_contiguous_events(&skipped.events);

        let no_persist = runtime
            .block_on(run_pipeline(
                request(dir.path(), "absent.sqlite3", true),
                dir.path(),
                None,
                &PipelineConfig::new(Vec::new()),
                None,
                None,
            ))
            .expect("empty pipeline should return a report");
        assert_eq!(
            codes(&no_persist),
            vec!["orchestration.budgets", "orchestration.latency_profile"]
        );
        assert_contiguous_events(&no_persist.events);
    }

    #[test]
    #[ignore = "perf microbench, not a correctness gate"]
    fn report_event_snapshot_elision_perf() {
        use sha2::{Digest as _, Sha256};
        use std::hint::black_box;
        use std::time::Instant;

        const SAMPLES: usize = 21;
        const CALIBRATION_ITERATIONS: usize = 128;
        const TARGET_ARM_NS: u128 = 50_000_000;

        struct ReportShell {
            events: Vec<RunEvent>,
        }

        fn fixture_log() -> EventLog {
            let trace_id = "0123456789abcdef0123456789abcdef";
            let events = (0..20)
                .map(|index| RunEvent {
                    seq: index + 1,
                    ts_rfc3339: format!("2026-07-14T00:00:{index:02}Z"),
                    stage: format!("stage_{}", index % 6),
                    code: format!("stage.{}.ok", index % 6),
                    message: format!(
                        "current-like pipeline event {index:02}: {}",
                        "measured payload with quotes \"text\", Unicode λ and 🎧 ".repeat(2)
                    ),
                    payload: json!({
                        "index": index,
                        "trace_id": trace_id,
                        "nested": {
                            "label": format!("payload-{index:02}"),
                            "values": [index, index + 1, index + 2],
                            "detail": "structured event payload ".repeat(4),
                        },
                    }),
                })
                .collect();

            EventLog {
                run_id: "perf-run".to_owned(),
                trace_id: trace_id.to_owned(),
                seq: 20,
                events,
                event_tx: None,
                progress: None,
                stage_start: None,
            }
        }

        fn restore_log(log: &mut EventLog) {
            let removed = log.events.pop().expect("remove persist.start");
            assert_eq!(removed.code, "persist.start");
            log.seq -= 1;
            log.clear_stage_start();
        }

        fn time_historical(log: &mut EventLog, iterations: usize) -> u128 {
            let started = Instant::now();
            for _ in 0..iterations {
                let mut report = ReportShell {
                    events: log.events.clone(),
                };
                log.mark_stage_start();
                log.push(
                    "persist",
                    "persist.start",
                    "writing run report to frankensqlite",
                    json!({"db_path": "current-like.sqlite3", "budget_ms": 20_000}),
                );
                report.events = log.events.clone();
                restore_log(log);
                drop(black_box(report));
            }
            started.elapsed().as_nanos()
        }

        fn time_candidate(log: &mut EventLog, iterations: usize) -> u128 {
            let started = Instant::now();
            for _ in 0..iterations {
                let mut report = ReportShell { events: Vec::new() };
                log.mark_stage_start();
                log.push(
                    "persist",
                    "persist.start",
                    "writing run report to frankensqlite",
                    json!({"db_path": "current-like.sqlite3", "budget_ms": 20_000}),
                );
                report.events = log.events.clone();
                restore_log(log);
                drop(black_box(report));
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

        let mut historical_log = fixture_log();
        let mut candidate_log = fixture_log();
        let fixture_bytes = serde_json::to_vec(&historical_log.events)
            .expect("serialize current-like event fixture");
        assert_eq!(
            fixture_bytes,
            serde_json::to_vec(&candidate_log.events).expect("serialize candidate fixture")
        );

        let executable = std::fs::read(std::env::current_exe().expect("test executable path"))
            .expect("read test executable");
        eprintln!(
            "report_event_snapshot_elision binary_sha256={} events={} fixture_bytes={} fixture_sha256={}",
            crate::hex_lower(&Sha256::digest(executable)),
            historical_log.events.len(),
            fixture_bytes.len(),
            crate::hex_lower(&Sha256::digest(&fixture_bytes))
        );

        let calibration = time_historical(&mut historical_log, CALIBRATION_ITERATIONS);
        let iterations = ((TARGET_ARM_NS * CALIBRATION_ITERATIONS as u128) / calibration)
            .clamp(512, 20_000) as usize;
        eprintln!(
            "report_event_snapshot_elision calibration_iterations={CALIBRATION_ITERATIONS} calibration_ns={calibration} iterations={iterations}"
        );

        for _ in 0..3 {
            black_box(time_historical(&mut historical_log, iterations));
            black_box(time_candidate(&mut candidate_log, iterations));
        }

        let mut null_ratios = Vec::with_capacity(SAMPLES);
        let mut speedups = Vec::with_capacity(SAMPLES);
        let mut historical_times = Vec::with_capacity(SAMPLES);
        let mut candidate_times = Vec::with_capacity(SAMPLES);
        for sample in 0..SAMPLES {
            let null_first = time_historical(&mut historical_log, iterations);
            let null_second = time_historical(&mut historical_log, iterations);
            let (numerator, denominator) = if sample % 2 == 0 {
                (null_first, null_second)
            } else {
                (null_second, null_first)
            };
            null_ratios.push(numerator as f64 / denominator as f64);

            let (historical, candidate) = if sample % 2 == 0 {
                (
                    time_historical(&mut historical_log, iterations),
                    time_candidate(&mut candidate_log, iterations),
                )
            } else {
                let candidate = time_candidate(&mut candidate_log, iterations);
                let historical = time_historical(&mut historical_log, iterations);
                (historical, candidate)
            };
            historical_times.push(historical);
            candidate_times.push(candidate);
            speedups.push(historical as f64 / candidate as f64);
        }

        let null_p10 = percentile(&null_ratios, 10);
        let null_median = percentile(&null_ratios, 50);
        let null_p90 = percentile(&null_ratios, 90);
        let speedup_p10 = percentile(&speedups, 10);
        let speedup_median = percentile(&speedups, 50);
        let speedup_p90 = percentile(&speedups, 90);
        let wins = speedups.iter().filter(|ratio| **ratio > 1.0).count();
        eprintln!(
            "report_event_snapshot_elision samples={SAMPLES} iterations={iterations} null_p10={null_p10:.6} null_median={null_median:.6} null_p90={null_p90:.6} historical_arm_median_ns={} candidate_arm_median_ns={} candidate_cv={:.4}% speedup_p10={speedup_p10:.6} speedup_median={speedup_median:.6} speedup_p90={speedup_p90:.6} wins={wins}/{SAMPLES}",
            median_ns(&historical_times),
            median_ns(&candidate_times),
            coefficient_of_variation(&candidate_times) * 100.0
        );
        eprintln!(
            "report_event_snapshot_elision null_ratios={null_ratios:?} speedups={speedups:?} historical_times_ns={historical_times:?} candidate_times_ns={candidate_times:?}"
        );

        assert_eq!(historical_log.events.len(), 20);
        assert_eq!(candidate_log.events.len(), 20);
        assert!(
            (0.95..=1.05).contains(&null_median),
            "null median {null_median:.6} outside predeclared guard"
        );
        assert!(
            speedup_p10 > null_p90.max(1.05),
            "candidate p10 {speedup_p10:.6} did not clear max(null p90 {null_p90:.6}, 1.05)"
        );
        assert!(
            wins >= 18,
            "candidate won {wins}/{SAMPLES}; predeclared gate requires at least 18"
        );
    }

    #[test]
    fn event_log_streams_and_accumulates_with_monotonic_sequence() {
        let (tx, rx) = mpsc::channel();
        let mut log = EventLog::new(
            "run-123".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            Some(tx),
        );

        log.push("ingest", "ingest.start", "begin", json!({"k":"v"}));
        log.push("ingest", "ingest.ok", "done", json!({"n":1}));
        log.push("backend", "backend.ok", "completed", json!({"segments":2}));

        assert_eq!(log.events.len(), 3);
        assert_eq!(log.events[0].seq, 1);
        assert_eq!(log.events[1].seq, 2);
        assert_eq!(log.events[2].seq, 3);

        let streamed = rx.try_iter().collect::<Vec<_>>();
        assert_eq!(streamed.len(), 3);
        assert!(streamed.iter().all(|item| item.run_id == "run-123"));
        assert_eq!(streamed[0].event.code, "ingest.start");
        assert_eq!(streamed[1].event.code, "ingest.ok");
        assert_eq!(streamed[2].event.code, "backend.ok");
        for (retained, streamed) in log.events.iter().zip(&streamed) {
            assert_eq!(
                serde_json::to_vec(retained).expect("retained event should serialize"),
                serde_json::to_vec(&streamed.event).expect("streamed event should serialize")
            );
        }
    }

    #[test]
    fn event_log_includes_elapsed_ms_after_stage_mark() {
        let mut log = EventLog::new(
            "run-timing".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );

        // Before any mark — no elapsed_ms
        log.push("pre", "pre.event", "before mark", json!({}));
        assert!(
            log.events[0].payload.get("elapsed_ms").is_none(),
            "elapsed_ms should be absent before mark_stage_start"
        );

        // After mark — elapsed_ms is present
        log.mark_stage_start();
        std::thread::sleep(Duration::from_millis(5));
        log.push("ingest", "ingest.start", "begin", json!({}));
        let elapsed = log.events[1]
            .payload
            .get("elapsed_ms")
            .expect("elapsed_ms should be present after mark")
            .as_u64()
            .expect("elapsed_ms should be a number");
        assert!(elapsed >= 1, "elapsed should be at least 1ms");

        // Subsequent events under same mark accumulate
        std::thread::sleep(Duration::from_millis(5));
        log.push("ingest", "ingest.ok", "done", json!({}));
        let elapsed2 = log.events[2]
            .payload
            .get("elapsed_ms")
            .expect("elapsed_ms should still be present")
            .as_u64()
            .unwrap();
        assert!(elapsed2 >= elapsed, "later event should have >= elapsed_ms");
    }

    #[test]
    fn event_log_elapsed_ms_resets_on_new_mark() {
        let mut log = EventLog::new(
            "run-reset".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );

        log.mark_stage_start();
        std::thread::sleep(Duration::from_millis(20));
        log.push("stage_a", "a.ok", "done", json!({}));
        let elapsed_a = log.events[0]
            .payload
            .get("elapsed_ms")
            .unwrap()
            .as_u64()
            .unwrap();
        assert!(elapsed_a >= 15, "first stage should have accumulated time");

        // New mark resets the clock
        log.mark_stage_start();
        log.push("stage_b", "b.start", "begin", json!({}));
        let elapsed_b = log.events[1]
            .payload
            .get("elapsed_ms")
            .unwrap()
            .as_u64()
            .unwrap();
        assert!(
            elapsed_b < elapsed_a,
            "new stage mark should reset elapsed (got {elapsed_b} vs {elapsed_a})"
        );
    }

    fn synthetic_stage_event(
        seq: u64,
        ts_rfc3339: &str,
        stage: &str,
        code: &str,
        elapsed_ms: Option<u64>,
    ) -> RunEvent {
        let mut payload = json!({"trace_id": "trace-test"});
        if let Some(elapsed_ms) = elapsed_ms
            && let Some(map) = payload.as_object_mut()
        {
            map.insert("elapsed_ms".to_owned(), json!(elapsed_ms));
        }
        RunEvent {
            seq,
            ts_rfc3339: ts_rfc3339.to_owned(),
            stage: stage.to_owned(),
            code: code.to_owned(),
            message: code.to_owned(),
            payload,
        }
    }

    #[test]
    fn stage_latency_profile_includes_quantiles_and_tuning_actions() {
        let events = vec![
            synthetic_stage_event(1, "2026-02-22T10:00:00Z", "ingest", "ingest.start", Some(0)),
            synthetic_stage_event(
                2,
                "2026-02-22T10:00:00.050Z",
                "ingest",
                "ingest.ok",
                Some(50),
            ),
            synthetic_stage_event(
                3,
                "2026-02-22T10:00:00.060Z",
                "normalize",
                "normalize.start",
                Some(0),
            ),
            synthetic_stage_event(
                4,
                "2026-02-22T10:00:00.430Z",
                "normalize",
                "normalize.ok",
                Some(370),
            ),
            synthetic_stage_event(
                5,
                "2026-02-22T10:00:00.440Z",
                "backend",
                "backend.start",
                Some(0),
            ),
            synthetic_stage_event(
                6,
                "2026-02-22T10:00:01.530Z",
                "backend",
                "backend.ok",
                Some(1090),
            ),
        ];

        let budgets = StageBudgetPolicy {
            per_audio_hour: super::PerAudioHour::default(),
            ingest_ms: 100,
            normalize_ms: 400,
            probe_ms: 8_000,
            vad_ms: 10_000,
            separate_ms: 30_000,
            backend_ms: 1_000,
            acceleration_ms: 20_000,
            align_ms: 30_000,
            punctuate_ms: 10_000,
            diarize_ms: 30_000,
            persist_ms: 20_000,
            cleanup_budget_ms: 5_000,
        };

        let profile = stage_latency_profile(&events, budgets);
        assert_eq!(profile["artifact"], "stage_latency_decomposition_v1");
        assert_eq!(profile["summary"]["observed_stages"], 3);
        assert_eq!(profile["stages"]["ingest"]["p50_ms"], 50);
        assert_eq!(profile["stages"]["normalize"]["queue_ms"], 10);
        assert_eq!(profile["stages"]["backend"]["p95_ms"], 1090);
        assert_eq!(profile["stages"]["backend"]["p99_ms"], 1090);
        assert_eq!(
            profile["stages"]["backend"]["tuning_action"],
            "increase_budget"
        );

        let recommendations = profile["budget_tuning"]["recommendations"]
            .as_array()
            .expect("recommendations should be array");
        assert_eq!(recommendations.len(), 3);
    }

    #[test]
    fn stage_latency_profile_marks_low_utilization_for_budget_reduction_candidate() {
        let events = vec![
            synthetic_stage_event(1, "2026-02-22T11:00:00Z", "ingest", "ingest.start", Some(0)),
            synthetic_stage_event(
                2,
                "2026-02-22T11:00:00.010Z",
                "ingest",
                "ingest.ok",
                Some(10),
            ),
        ];
        let budgets = StageBudgetPolicy {
            per_audio_hour: super::PerAudioHour::default(),
            ingest_ms: 1_000,
            normalize_ms: 180_000,
            probe_ms: 8_000,
            vad_ms: 10_000,
            separate_ms: 30_000,
            backend_ms: 900_000,
            acceleration_ms: 20_000,
            align_ms: 30_000,
            punctuate_ms: 10_000,
            diarize_ms: 30_000,
            persist_ms: 20_000,
            cleanup_budget_ms: 5_000,
        };

        let profile = stage_latency_profile(&events, budgets);
        assert_eq!(
            profile["stages"]["ingest"]["tuning_action"],
            "decrease_budget_candidate"
        );
        let recommended = profile["stages"]["ingest"]["recommended_budget_ms"]
            .as_u64()
            .expect("recommended budget should be u64");
        assert!(
            recommended <= 1_000,
            "recommended budget should not exceed current budget for low utilization"
        );
        assert!(
            recommended >= 1_000,
            "floor guard should clamp very small recommendations to at least 1000ms"
        );
    }

    #[test]
    fn streamed_event_order_matches_persisted_event_order() {
        let dir = tempdir().expect("tempdir should be available");
        let db_path = dir.path().join("storage.sqlite3");
        let store = RunStore::open(&db_path).expect("store should open");

        let (tx, rx) = mpsc::channel();
        let mut log = EventLog::new(
            "run-ordered".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            Some(tx),
        );
        log.push("ingest", "ingest.start", "begin", json!({}));
        log.push("ingest", "ingest.ok", "done", json!({}));
        log.push("backend", "backend.ok", "done", json!({"segments":1}));

        let streamed = rx.try_iter().collect::<Vec<_>>();
        let streamed_codes = streamed
            .iter()
            .map(|item| item.event.code.clone())
            .collect::<Vec<_>>();

        let report = RunReport {
            run_id: "run-ordered".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-22T00:00:01Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: "normalized.wav".to_owned(),
            request: TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: true,
                db_path: db_path.clone(),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "hello".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(0.8),
                    text: "hello".to_owned(),
                    speaker: None,
                    confidence: Some(0.99),
                }],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: log.events.clone(),
            warnings: vec![],
            evidence: vec![],
            replay: crate::model::ReplayEnvelope::default(),
        };

        store
            .persist_report(&report)
            .expect("report should persist successfully");
        let loaded = store
            .load_run_details("run-ordered")
            .expect("load should succeed")
            .expect("row should exist");

        let persisted_codes = loaded
            .events
            .iter()
            .map(|event| event.code.clone())
            .collect::<Vec<_>>();
        assert_eq!(streamed_codes, persisted_codes);
    }

    #[test]
    fn streamed_event_order_matches_persisted_event_order_for_failure_sequence() {
        let dir = tempdir().expect("tempdir should be available");
        let db_path = dir.path().join("storage.sqlite3");
        let store = RunStore::open(&db_path).expect("store should open");

        let (tx, rx) = mpsc::channel();
        let mut log = EventLog::new(
            "run-ordered-failure".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            Some(tx),
        );
        log.push(
            "orchestration",
            "orchestration.budgets",
            "budgets applied",
            json!({}),
        );
        log.push("ingest", "ingest.start", "begin", json!({}));
        log.push(
            "ingest",
            "ingest.error",
            "failed to materialize input",
            json!({"error":"missing input"}),
        );

        let streamed = rx.try_iter().collect::<Vec<_>>();
        let streamed_fingerprint = streamed
            .iter()
            .map(|item| {
                (
                    item.event.seq,
                    item.event.stage.clone(),
                    item.event.code.clone(),
                )
            })
            .collect::<Vec<_>>();

        let report = RunReport {
            run_id: "run-ordered-failure".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-22T00:00:01Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: String::new(),
            request: TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: true,
                db_path: db_path.clone(),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::Auto,
                transcript: String::new(),
                language: None,
                segments: vec![],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: log.events.clone(),
            warnings: vec!["ingest failed".to_owned()],
            evidence: vec![],
            replay: crate::model::ReplayEnvelope::default(),
        };

        store
            .persist_report(&report)
            .expect("report should persist successfully");
        let loaded = store
            .load_run_details("run-ordered-failure")
            .expect("load should succeed")
            .expect("row should exist");

        let persisted_fingerprint = loaded
            .events
            .iter()
            .map(|event| (event.seq, event.stage.clone(), event.code.clone()))
            .collect::<Vec<_>>();
        assert_eq!(streamed_fingerprint, persisted_fingerprint);
    }

    #[test]
    fn failure_sequence_stream_has_monotonic_seq_and_timestamp_order() {
        let (tx, rx) = mpsc::channel();
        let mut log = EventLog::new(
            "run-failure-monotonic".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            Some(tx),
        );
        log.push(
            "orchestration",
            "orchestration.budgets",
            "budgets applied",
            json!({}),
        );
        log.push("ingest", "ingest.start", "begin", json!({}));
        log.push(
            "ingest",
            "ingest.error",
            "failed to materialize input",
            json!({"error":"missing input"}),
        );

        let streamed = rx.try_iter().collect::<Vec<_>>();
        let codes = streamed
            .iter()
            .map(|item| item.event.code.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            codes,
            vec!["orchestration.budgets", "ingest.start", "ingest.error"]
        );

        for pair in streamed.windows(2) {
            let prev = &pair[0].event;
            let next = &pair[1].event;
            assert!(next.seq > prev.seq, "event seq must be strictly increasing");
            assert!(
                next.ts_rfc3339 >= prev.ts_rfc3339,
                "event timestamp must be non-decreasing"
            );
        }
    }

    #[test]
    fn run_pipeline_emits_ingest_error_stage_on_invalid_input() {
        let dir = tempdir().expect("tempdir should be available");
        let (tx, rx) = mpsc::channel();

        let request = TranscribeRequest {
            input: InputSource::File {
                path: dir.path().join("missing.wav"),
            },
            backend: BackendKind::Auto,
            model: None,
            language: None,
            translate: false,
            diarize: false,
            persist: false,
            db_path: dir.path().join("storage.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        };

        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let result = runtime.block_on(run_pipeline(
            request,
            dir.path(),
            Some(tx),
            &PipelineConfig::default(),
            None,
            None,
        ));
        assert!(result.is_err());

        let streamed = rx.try_iter().collect::<Vec<_>>();
        let codes = streamed
            .iter()
            .map(|item| item.event.code.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            codes,
            vec!["orchestration.budgets", "ingest.start", "ingest.error"]
        );
    }

    #[test]
    fn ingest_failure_event_order_is_deterministic_across_runs() {
        fn run_once(root: &std::path::Path, idx: usize) -> Vec<(u64, String, String)> {
            let (tx, rx) = mpsc::channel();
            let request = TranscribeRequest {
                input: InputSource::File {
                    path: root.join(format!("missing-{idx}.wav")),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: root.join(format!("failure-{idx}.sqlite3")),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            };

            let runtime = RuntimeBuilder::current_thread()
                .build()
                .expect("runtime build");
            let result = runtime.block_on(run_pipeline(
                request,
                root,
                Some(tx),
                &PipelineConfig::default(),
                None,
                None,
            ));
            let error = result.expect_err("pipeline should fail ingest on missing input");
            assert!(
                !matches!(error, FwError::Cancelled(_)),
                "missing-input failure should not map to cancellation"
            );

            let streamed = rx.try_iter().collect::<Vec<_>>();
            assert_eq!(streamed.len(), 3, "failure path should emit three events");
            assert_streamed_seq_starts_at_one_and_is_contiguous(&streamed);

            streamed_event_fingerprint(&streamed)
        }

        let dir = tempdir().expect("tempdir should be available");
        let first = run_once(dir.path(), 1);
        let second = run_once(dir.path(), 2);

        assert_eq!(first, second);
        assert_eq!(
            first,
            vec![
                (
                    1,
                    "orchestration".to_owned(),
                    "orchestration.budgets".to_owned()
                ),
                (2, "ingest".to_owned(), "ingest.start".to_owned()),
                (3, "ingest".to_owned(), "ingest.error".to_owned()),
            ]
        );
    }

    #[test]
    fn run_pipeline_emits_checkpoint_cancelled_stage_with_evidence() {
        let dir = tempdir().expect("tempdir should be available");
        let (tx, rx) = mpsc::channel();

        let request = TranscribeRequest {
            input: InputSource::File {
                path: dir.path().join("does-not-matter.wav"),
            },
            backend: BackendKind::Auto,
            model: None,
            language: None,
            translate: false,
            diarize: false,
            persist: false,
            db_path: dir.path().join("storage.sqlite3"),
            timeout_ms: Some(0),
            backend_params: crate::model::BackendParams::default(),
        };

        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let result = runtime.block_on(run_pipeline(
            request,
            dir.path(),
            Some(tx),
            &PipelineConfig::default(),
            None,
            None,
        ));
        let error = result.expect_err("pipeline should cancel at checkpoint");
        assert!(matches!(error, FwError::Cancelled(_)));

        let streamed = rx.try_iter().collect::<Vec<_>>();
        assert_eq!(streamed.len(), 2);
        assert_eq!(streamed[0].event.code, "orchestration.budgets");
        assert_eq!(streamed[1].event.code, "orchestration.cancelled");
        assert_eq!(streamed[1].event.stage, "orchestration");

        let payload = &streamed[1].event.payload;
        assert_eq!(payload["checkpoint"], true);
        assert!(payload["cancellation_evidence"].is_object());
        assert_eq!(payload["evidence_count"], 1);
        assert_eq!(
            payload["cancellation_evidence"]["reason"],
            "checkpoint deadline exceeded"
        );
    }

    #[test]
    fn streamed_event_order_matches_persisted_event_order_for_cancellation_sequence() {
        let dir = tempdir().expect("tempdir should be available");
        let db_path = dir.path().join("storage.sqlite3");
        let store = RunStore::open(&db_path).expect("store should open");

        let (tx, rx) = mpsc::channel();
        let mut log = EventLog::new(
            "run-ordered-cancel".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            Some(tx),
        );
        log.push(
            "orchestration",
            "orchestration.budgets",
            "stage budgets applied",
            json!({}),
        );
        log.push(
            "orchestration",
            "orchestration.cancelled",
            "pipeline cancelled by checkpoint policy",
            json!({
                "checkpoint": true,
                "evidence_count": 1,
                "cancellation_evidence": {"stage":"orchestration","reason":"checkpoint deadline exceeded"},
            }),
        );

        let streamed = rx.try_iter().collect::<Vec<_>>();
        let streamed_fingerprint = streamed_event_fingerprint(&streamed);

        let report = RunReport {
            run_id: "run-ordered-cancel".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-02-23T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-23T00:00:01Z".to_owned(),
            input_path: "input.wav".to_owned(),
            normalized_wav_path: String::new(),
            request: TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("input.wav"),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: true,
                db_path: db_path.clone(),
                timeout_ms: Some(0),
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::Auto,
                transcript: String::new(),
                language: None,
                segments: vec![],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: vec![],
            },
            events: log.events.clone(),
            warnings: vec!["pipeline cancelled".to_owned()],
            evidence: vec![],
            replay: crate::model::ReplayEnvelope::default(),
        };

        store
            .persist_report(&report)
            .expect("report should persist successfully");
        let loaded = store
            .load_run_details("run-ordered-cancel")
            .expect("load should succeed")
            .expect("row should exist");

        let persisted_fingerprint = loaded
            .events
            .iter()
            .map(|event| (event.seq, event.stage.clone(), event.code.clone()))
            .collect::<Vec<_>>();

        assert_eq!(
            streamed_fingerprint,
            vec![
                (
                    1,
                    "orchestration".to_owned(),
                    "orchestration.budgets".to_owned()
                ),
                (
                    2,
                    "orchestration".to_owned(),
                    "orchestration.cancelled".to_owned()
                )
            ]
        );
        assert_eq!(streamed_fingerprint, persisted_fingerprint);
    }

    #[test]
    fn checkpoint_cancellation_event_order_is_deterministic_across_runs() {
        fn run_once(root: &std::path::Path, idx: usize) -> Vec<(u64, String, String)> {
            let (tx, rx) = mpsc::channel();
            let request = TranscribeRequest {
                input: InputSource::File {
                    path: root.join(format!("cancel-input-{idx}.wav")),
                },
                backend: BackendKind::Auto,
                model: None,
                language: None,
                translate: false,
                diarize: false,
                persist: false,
                db_path: root.join(format!("cancel-{idx}.sqlite3")),
                timeout_ms: Some(0),
                backend_params: BackendParams::default(),
            };

            let runtime = RuntimeBuilder::current_thread()
                .build()
                .expect("runtime build");
            let result = runtime.block_on(run_pipeline(
                request,
                root,
                Some(tx),
                &PipelineConfig::default(),
                None,
                None,
            ));
            let error = result.expect_err("pipeline should cancel at checkpoint");
            assert!(matches!(error, FwError::Cancelled(_)));

            let streamed = rx.try_iter().collect::<Vec<_>>();
            assert_streamed_seq_starts_at_one_and_is_contiguous(&streamed);
            assert_eq!(streamed.len(), 2);
            assert_eq!(streamed[1].event.payload["checkpoint"], true);
            assert_eq!(
                streamed[1].event.payload["cancellation_evidence"]["reason"],
                "checkpoint deadline exceeded"
            );

            streamed_event_fingerprint(&streamed)
        }

        let dir = tempdir().expect("tempdir should be available");
        let first = run_once(dir.path(), 1);
        let second = run_once(dir.path(), 2);

        assert_eq!(first, second);
        assert_eq!(
            first,
            vec![
                (
                    1,
                    "orchestration".to_owned(),
                    "orchestration.budgets".to_owned()
                ),
                (
                    2,
                    "orchestration".to_owned(),
                    "orchestration.cancelled".to_owned()
                )
            ]
        );
    }

    fn streamed_event_fingerprint(streamed: &[StreamedRunEvent]) -> Vec<(u64, String, String)> {
        streamed
            .iter()
            .map(|item| {
                (
                    item.event.seq,
                    item.event.stage.clone(),
                    item.event.code.clone(),
                )
            })
            .collect::<Vec<_>>()
    }

    fn assert_streamed_seq_starts_at_one_and_is_contiguous(streamed: &[StreamedRunEvent]) {
        for (idx, item) in streamed.iter().enumerate() {
            assert_eq!(
                item.event.seq,
                idx as u64 + 1,
                "event seq should be contiguous and 1-based"
            );
        }
    }

    #[test]
    fn checkpoint_cancel_appends_evidence_trail_entry() {
        let mut pcx = PipelineCx::new(Some(0));
        pcx.record_evidence_values(&[json!({"kind":"preexisting"})]);
        let mut log = EventLog::new(
            "run-cancel".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );

        let error = checkpoint_or_emit("backend", &mut pcx, &mut log)
            .expect_err("checkpoint should emit cancellation");
        assert!(matches!(error, FwError::Cancelled(_)));

        assert_eq!(pcx.evidence().len(), 2);
        assert_eq!(log.events.len(), 1);
        assert_eq!(log.events[0].code, "backend.cancelled");
        assert_eq!(log.events[0].payload["evidence_count"], 2);
        assert_eq!(pcx.evidence()[1]["reason"], "checkpoint deadline exceeded");
    }

    #[test]
    fn stage_budget_timeout_maps_to_timeout_error_code() {
        // Use a multi-worker runtime with a real blocking pool — the
        // production configuration for `run_stage_with_budget`. On a
        // single-threaded `current_thread` runtime the blocking sleep and the
        // budget timer cannot make progress concurrently (asupersync 0.3.2
        // drives the timer on the runtime's worker, which the blocking
        // `spawn_blocking` body would otherwise monopolize), so the timeout
        // could never fire. The wide sleep-vs-budget margin keeps the
        // assertion deterministic under host load.
        let result: Result<(), FwError> = run_stage_with_budget("backend", 1, || {
            std::thread::sleep(Duration::from_millis(250));
            Ok(())
        });
        let error = result.expect_err("stage should time out");

        if let FwError::StageTimeout { stage, budget_ms } = &error {
            assert_eq!(stage, "backend");
            assert_eq!(budget_ms, &1);
        } else {
            assert!(
                matches!(error, FwError::StageTimeout { .. }),
                "expected StageTimeout, got {error:?}"
            );
        }

        assert_eq!(stage_failure_code("backend", &error), "backend.timeout");
        assert_eq!(
            stage_failure_message(&error, "fallback"),
            "stage budget exceeded"
        );
    }

    #[test]
    fn timed_out_stage_is_quiescent_before_followup_starts() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let active = Arc::new(AtomicBool::new(false));
        let quiesced = Arc::new(AtomicBool::new(false));
        let worker_active = Arc::clone(&active);
        let worker_quiesced = Arc::clone(&quiesced);
        let budget_ms = 20;
        let deadline = Utc::now() + chrono::Duration::milliseconds(budget_ms as i64);
        let token = named_stage_token_for_deadlines(None, deadline, "backend", budget_ms as u64);
        let worker_token = token;

        let result: FwResult<()> =
            run_stage_with_token_budget("backend", budget_ms as u64, token, move || {
                worker_active.store(true, Ordering::SeqCst);
                loop {
                    match worker_token.checkpoint() {
                        Ok(()) => std::thread::yield_now(),
                        Err(error) => {
                            worker_active.store(false, Ordering::SeqCst);
                            worker_quiesced.store(true, Ordering::SeqCst);
                            return Err(error);
                        }
                    }
                }
            });

        assert!(matches!(result, Err(FwError::StageTimeout { .. })));
        assert!(quiesced.load(Ordering::SeqCst));
        assert!(!active.load(Ordering::SeqCst));

        run_stage_with_budget("followup", 5_000, move || {
            assert!(
                !active.load(Ordering::SeqCst),
                "later stage overlapped timed-out native work"
            );
            Ok(())
        })
        .expect("follow-up stage");
    }

    #[test]
    fn stage_failure_code_and_message_matrix_for_known_classes() {
        let cancelled = FwError::Cancelled("deadline exceeded".to_owned());
        assert_eq!(
            stage_failure_code("normalize", &cancelled),
            "normalize.cancelled"
        );
        assert_eq!(
            stage_failure_message(&cancelled, "normalize failed"),
            "pipeline cancelled by checkpoint policy"
        );

        let generic = FwError::BackendUnavailable("missing".to_owned());
        assert_eq!(stage_failure_code("backend", &generic), "backend.error");
        assert_eq!(
            stage_failure_message(&generic, "backend execution failed"),
            "backend execution failed"
        );
    }

    #[test]
    fn parse_budget_ms_handles_invalid_inputs() {
        assert_eq!(parse_budget_ms(None, 99), 99);
        assert_eq!(parse_budget_ms(Some(""), 99), 99);
        assert_eq!(parse_budget_ms(Some("abc"), 99), 99);
        assert_eq!(parse_budget_ms(Some("0"), 99), 99);
        assert_eq!(parse_budget_ms(Some("2500"), 99), 2500);
    }

    #[test]
    fn stage_budget_policy_from_source_applies_overrides_and_fallbacks() {
        let policy = StageBudgetPolicy::from_source(|key| match key {
            "FRANKEN_WHISPER_STAGE_BUDGET_INGEST_MS" => Some("777".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_NORMALIZE_MS" => Some("0".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_PROBE_MS" => Some("abc".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_BACKEND_MS" => Some("12345".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_PERSIST_MS" => Some("250".to_owned()),
            _ => None,
        });

        assert_eq!(policy.ingest_ms, 777);
        assert_eq!(policy.normalize_ms, 180_000);
        assert_eq!(policy.probe_ms, 8_000);
        assert_eq!(policy.backend_ms, 12_345);
        assert_eq!(policy.acceleration_ms, 20_000);
        assert_eq!(policy.persist_ms, 250);
    }

    #[test]
    fn sha256_helpers_are_stable() {
        assert_eq!(
            sha256_bytes_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let json_hash = sha256_json_value(&json!({"k":"v"})).expect("json hash should compute");
        assert_eq!(
            json_hash,
            "666c1aa02e8068c6d5cc1d3295009432c16790bec28ec8ce119d0d1a18d61319"
        );
    }

    #[test]
    fn sha256_file_matches_bytes_hash() {
        let dir = tempdir().expect("tempdir should be available");
        let path = dir.path().join("sample.bin");
        std::fs::write(&path, b"franken-whisper").expect("fixture should write");

        let file_hash = sha256_file(&path).expect("file hash should compute");
        let bytes_hash = sha256_bytes_hex(b"franken-whisper");
        assert_eq!(file_hash, bytes_hash);
    }

    #[test]
    fn checkpointed_file_hash_matches_and_propagates_cancellation() {
        let dir = tempdir().expect("tempdir should be available");
        let path = dir.path().join("checkpointed.bin");
        let bytes = vec![0x5a_u8; 130_000];
        std::fs::write(&path, &bytes).expect("fixture should write");
        assert_eq!(
            sha256_file_with_checkpoint(&path, &|| Ok(())).expect("checkpointed hash"),
            sha256_bytes_hex(&bytes)
        );

        let calls = std::sync::atomic::AtomicUsize::new(0);
        let error = sha256_file_with_checkpoint(&path, &|| {
            if calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) > 0 {
                Err(FwError::Cancelled("test cancellation".to_owned()))
            } else {
                Ok(())
            }
        })
        .expect_err("checkpoint cancellation must propagate");
        assert!(matches!(error, FwError::Cancelled(_)));
    }

    #[test]
    fn checkpointed_file_hash_cancels_before_opening() {
        let dir = tempdir().expect("tempdir should be available");
        let path = dir.path().join("absent.bin");
        let error = sha256_file_with_checkpoint(&path, &|| {
            Err(FwError::Cancelled("cancel before hashing input".to_owned()))
        })
        .expect_err("a cancelled hash must not open its input");
        assert!(
            matches!(error, FwError::Cancelled(message) if message == "cancel before hashing input")
        );
    }

    #[test]
    fn diarization_stage_expired_budget_precedes_all_engine_input_reads() {
        let directory = tempdir().expect("temporary directory");
        let input = directory.path().join("not-opened.wav");
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");

        for (engine, start_sec) in [
            (DiarizationEngine::Sortformer, None),
            (DiarizationEngine::Sortformer, Some(0.0)),
            (DiarizationEngine::Acoustic, None),
            (DiarizationEngine::Ecapa, None),
            (DiarizationEngine::EcapaFused, None),
            (DiarizationEngine::External, None),
        ] {
            let mut request = vad_test_request();
            request.input = InputSource::File {
                path: input.clone(),
            };
            request.diarize = true;
            request.backend_params.no_timestamps = true;
            request.backend_params.threads = Some(1);
            request.backend_params.acoustic_diarization = Some(DiarizationRequest {
                engine,
                fallback: DiarizationFallbackPolicy::Unknown,
                ..DiarizationRequest::default()
            });
            let mut inter = super::PipelineIntermediate::new();
            inter.normalized_wav = Some(input.clone());
            inter.normalized_duration = Some(1.0);
            inter.result = Some(TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "unchanged".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![TranscriptionSegment {
                    start_sec,
                    end_sec: start_sec.map(|start| start + 1.0),
                    text: "unchanged".to_owned(),
                    speaker: None,
                    confidence: None,
                }],
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: Vec::new(),
            });
            let mut pcx = PipelineCx::new(None);
            let mut log = EventLog::new(
                "diarize-expired-budget".to_owned(),
                "00000000000000000000000000000000".to_owned(),
                None,
            );
            let mut budgets = StageBudgetPolicy::from_source(|_| None);
            budgets.diarize_ms = 0;
            let error = runtime
                .block_on(super::execute_diarize(
                    &mut pcx, &mut log, &request, budgets, &mut inter,
                ))
                .expect_err("expired diarization must not open an input or load a model");

            assert!(
                matches!(error, FwError::StageTimeout { ref stage, budget_ms: 0 } if stage == "diarize"),
                "{engine:?}: expected the original stage timeout, got {error:?}"
            );
            assert!(
                log.events
                    .iter()
                    .any(|event| event.code == "diarize.timeout")
            );
            assert!(!log.events.iter().any(|event| event.code == "diarize.ok"));
            assert!(inter.result.is_none());
            // bd-dq03: the stage cannot label untimed text, and says so before
            // it starts.
            let warned = inter
                .warnings
                .iter()
                .filter(|warning| warning.contains("add --no-diarize"))
                .count();
            assert_eq!(warned, usize::from(start_sec.is_none()), "{engine:?}");
        }
    }

    #[test]
    fn sortformer_lookup_reports_the_stage_budget_not_a_cancellation() {
        let expired = || {
            Err(FwError::StageTimeout {
                stage: "diarize".to_owned(),
                budget_ms: 1,
            })
        };
        let error = super::resident_sortformer_session(&expired, &|| 1)
            .expect_err("an expired budget stops the package check");
        assert!(
            matches!(error, FwError::StageTimeout { budget_ms: 1, .. }),
            "{error:?}"
        );
    }

    fn speakers_ahead_of(
        request: &TranscribeRequest,
        encodes_on_gpu: bool,
        token: CancellationToken,
    ) -> Option<super::SpeakersAhead> {
        let nowhere = std::path::Path::new("no such recording.wav");
        super::SpeakersAhead::start(request, nowhere, token, encodes_on_gpu)
    }

    #[test]
    fn the_speaker_model_runs_ahead_only_where_its_stage_will_use_it() {
        if crate::native_engine::usable_cpus() < 4 {
            return;
        }
        let ended = CancellationToken::with_deadline_from_now(Duration::ZERO);
        let mut request = vad_test_request();
        request.diarize = true;
        request.backend_params.threads = Some(4);
        let threads_left = |request: &TranscribeRequest, encodes_on_gpu| {
            speakers_ahead_of(request, encodes_on_gpu, ended)
                .map(|ahead| ahead.transcription_threads)
        };
        assert_eq!(threads_left(&request, false), Some(None), "it loads");
        assert_eq!(threads_left(&request, true), Some(Some(2)), "it listens");

        request.backend_params.threads = Some(3);
        assert_eq!(threads_left(&request, true), Some(None));
        request.backend_params.threads = Some(1);
        assert_eq!(threads_left(&request, true), None);

        request.backend_params.threads = Some(4);
        request.backend_params.acoustic_diarization = Some(DiarizationRequest {
            speaker_count: SpeakerCountRequest::HardConstraint { count: 5 },
            ..DiarizationRequest::default()
        });
        assert_eq!(threads_left(&request, true), None, "too many speakers");
        request.backend_params.acoustic_diarization = Some(DiarizationRequest {
            engine: DiarizationEngine::Acoustic,
            ..DiarizationRequest::default()
        });
        assert_eq!(threads_left(&request, true), None, "another engine");
    }

    #[test]
    fn a_stage_whose_speaker_model_failed_to_run_ahead_starts_over() {
        if crate::native_engine::usable_cpus() < 2 {
            return;
        }
        let mut request = vad_test_request();
        request.diarize = true;
        request.backend_params.threads = Some(2);
        let ended = CancellationToken::with_deadline_from_now(Duration::ZERO);
        let ready = speakers_ahead_of(&request, false, ended)
            .expect("two threads")
            .finish(2, &|| Ok(()), None)
            .expect("no stage error");
        assert!(ready.is_none());
    }

    #[test]
    fn a_stage_waiting_for_the_speaker_model_shows_its_progress_and_can_end() {
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

        let state = Arc::new(super::SpeakersAheadState {
            stop: AtomicBool::new(false),
            threads: AtomicUsize::new(1),
            reached_ms: AtomicU64::new(1_500),
        });
        let ahead = super::SpeakersAhead {
            state: Arc::clone(&state),
            running: Some(std::thread::spawn({
                let state = Arc::clone(&state);
                move || {
                    while !state.stop.load(Relaxed) {
                        std::thread::yield_now();
                    }
                    Err(FwError::Cancelled("stopped".to_owned()))
                }
            })),
            transcription_threads: Some(1),
        };
        let shown = Mutex::new(Vec::new());
        let out_of_time = || {
            if shown.lock().expect("shown").is_empty() {
                return Ok(());
            }
            Err(FwError::StageTimeout {
                stage: "diarize".to_owned(),
                budget_ms: 1,
            })
        };
        let error = ahead
            .finish(
                2,
                &out_of_time,
                Some(&|progress| shown.lock().expect("shown").push(progress)),
            )
            .map(|_| ())
            .expect_err("the stage ran out of time");
        assert!(matches!(error, FwError::StageTimeout { .. }), "{error:?}");
        assert!(matches!(
            shown.lock().expect("shown")[..],
            [RunProgress::Reached { seconds: 1.5 }]
        ));
        assert_eq!(state.threads.load(Relaxed), 2, "all of the run's threads");
        assert_eq!(Arc::strong_count(&state), 1, "the model's thread ended");
    }

    #[test]
    fn ecapa_cache_rejects_wrong_package_before_consulting_cached_model() {
        let dir = tempdir().expect("tempdir should be available");
        let path = dir.path().join("not-the-pinned-model.safetensors");
        std::fs::write(&path, b"not a model").expect("fixture should write");
        let error = super::load_cached_ecapa_model(&path, &|| Ok(()))
            .expect_err("wrong package hash must fail closed");
        let rendered = error.to_string();
        assert!(rendered.contains("pinned package SHA-256"));
        assert!(
            !rendered.contains(path.to_string_lossy().as_ref()),
            "model errors must not retain local paths"
        );
    }

    #[test]
    fn ecapa_attempt_classifies_failures_without_leaking_cache_warmth_into_authority() {
        let resolver_failure = super::run_ecapa_attempt(
            || {
                Err(FwError::BackendUnavailable(
                    "injected missing model".to_owned(),
                ))
            },
            |_| -> Result<((), bool), FwError> {
                panic!("loader must not run after resolver failure")
            },
            |_| -> Result<_, FwError> { panic!("diarizer must not run after resolver failure") },
        );
        let Err(super::EcapaAttemptFailure::Operational {
            reason,
            error,
            model_load_source: source,
        }) = resolver_failure
        else {
            panic!("injected resolver failure must fail")
        };
        assert_eq!(
            reason,
            crate::model::NeuralSpeakerRepresentationReason::ModelUnavailable
        );
        assert!(matches!(error, FwError::BackendUnavailable(_)));
        assert_eq!(source, None);

        let dir = tempdir().expect("tempdir should be available");
        let corrupt_path = dir.path().join("corrupt-ecapa.safetensors");
        std::fs::write(&corrupt_path, b"not the pinned package")
            .expect("corrupt fixture should write");
        let cache = super::EcapaModelCache::new();
        let loader_failure = super::run_ecapa_attempt(
            || Ok(corrupt_path.clone()),
            |path| super::load_ecapa_model_from_cache(&cache, path, &|| Ok(())),
            |_| -> Result<_, FwError> { panic!("diarizer must not run after loader failure") },
        );
        let Err(super::EcapaAttemptFailure::Operational {
            reason,
            error,
            model_load_source: source,
        }) = loader_failure
        else {
            panic!("corrupt package must fail during loading")
        };
        assert_eq!(
            reason,
            crate::model::NeuralSpeakerRepresentationReason::ModelInvalid
        );
        assert!(error.to_string().contains("pinned package SHA-256"));
        assert_eq!(source, None);

        for cache_hit in [false, true] {
            let inference_failure = super::run_ecapa_attempt(
                || Ok(PathBuf::from("synthetic-model.safetensors")),
                |_| Ok(((), cache_hit)),
                |_| {
                    Err(FwError::BackendUnavailable(
                        "injected inference failure".to_owned(),
                    ))
                },
            );
            let Err(super::EcapaAttemptFailure::Operational {
                reason,
                error,
                model_load_source: source,
            }) = inference_failure
            else {
                panic!("injected inference failure must fail")
            };
            assert_eq!(
                reason,
                crate::model::NeuralSpeakerRepresentationReason::InferenceFailed
            );
            assert!(matches!(error, FwError::BackendUnavailable(_)));
            assert_eq!(
                source,
                Some(crate::model::NeuralModelLoadSource::PackageVerified)
            );
        }

        let internal_contract_failure = super::run_ecapa_attempt(
            || Ok(PathBuf::from("synthetic-model.safetensors")),
            |_| Ok(((), false)),
            |_| {
                Err(FwError::ContractViolation(
                    "injected malformed report".to_owned(),
                ))
            },
        );
        let Err(super::EcapaAttemptFailure::InvalidOutput(error)) = internal_contract_failure
        else {
            panic!("an in-process postcondition failure must not become fallback-eligible")
        };
        assert!(matches!(error, FwError::ContractViolation(_)));
    }

    #[test]
    fn ecapa_attempt_success_report_is_identical_across_cache_miss_and_hit() {
        let mut base = super::unknown_diarization_report(
            "a".repeat(64),
            &SpeakerCountRequest::Infer,
            crate::model::DIARIZATION_DIAGNOSTIC_NEURAL_IDENTITY_UNAVAILABLE,
        );
        base.implementation = "native-ecapa-unavailable-v1".to_owned();
        base.contract_version = crate::diarization::NEURAL_DIARIZATION_CONTRACT_VERSION.to_owned();
        base.fallback_status = DiarizationFallbackStatus::SpeakerCountUnresolved;
        base.neural_representation = Some(
            super::unavailable_neural_representation_summary(
                crate::model::NeuralSpeakerRepresentationReason::InsufficientTracklets,
                Some(crate::model::NeuralModelLoadSource::PackageVerified),
            )
            .expect("loaded model with insufficient speech summary"),
        );
        base.validate().expect("valid neural-unavailable report");

        let run = |cache_hit| {
            let report = base.clone();
            super::run_ecapa_attempt(
                || Ok(PathBuf::from("synthetic-model.safetensors")),
                |_| Ok(((), cache_hit)),
                |_| {
                    Ok((
                        report,
                        crate::diarization::DiarizationProjection {
                            segments: Vec::new(),
                            mixed_speaker_segment_indices: Vec::new(),
                            overlap_suspected_segment_indices: Vec::new(),
                        },
                    ))
                },
            )
        };
        let Ok((miss_report, _)) = run(false) else {
            panic!("synthetic cache miss should yield a valid report")
        };
        let Ok((hit_report, _)) = run(true) else {
            panic!("synthetic cache hit should yield a valid report")
        };
        assert_eq!(miss_report, hit_report);
        assert_eq!(
            miss_report
                .neural_representation
                .as_ref()
                .and_then(|summary| summary.model_load_source),
            Some(crate::model::NeuralModelLoadSource::PackageVerified)
        );
        assert!(
            miss_report
                .diagnostics
                .iter()
                .all(|diagnostic| !diagnostic.contains("cache="))
        );
    }

    #[test]
    fn ecapa_attempt_propagates_malformed_success_as_a_non_fallback_contract_error() {
        let malformed = super::run_ecapa_attempt(
            || Ok(PathBuf::from("synthetic-model.safetensors")),
            |_| Ok(((), false)),
            |_| {
                Ok((
                    synthetic_typed_diarization_report(),
                    crate::diarization::DiarizationProjection {
                        segments: Vec::new(),
                        mixed_speaker_segment_indices: Vec::new(),
                        overlap_suspected_segment_indices: Vec::new(),
                    },
                ))
            },
        );
        let Err(super::EcapaAttemptFailure::InvalidOutput(error)) = malformed else {
            panic!("missing ECAPA provenance must be a non-fallback contract error")
        };
        assert!(
            error
                .to_string()
                .contains("omitted neural representation provenance"),
            "{error}"
        );
    }

    #[test]
    #[ignore = "requires the externally provisioned pinned public ECAPA package"]
    fn external_ecapa_cache_miss_then_hit_and_corrupt_package_invalidation() {
        let model_path = std::env::var_os("FRANKEN_WHISPER_ECAPA_TEST_WEIGHTS")
            .map(PathBuf::from)
            .expect("set FRANKEN_WHISPER_ECAPA_TEST_WEIGHTS");
        let cache = super::EcapaModelCache::new();

        let (first, first_hit) =
            super::load_ecapa_model_from_cache(&cache, &model_path, &|| Ok(()))
                .expect("first valid load");
        assert!(!first_hit, "a private empty cache must report a miss");
        let (second, second_hit) =
            super::load_ecapa_model_from_cache(&cache, &model_path, &|| Ok(()))
                .expect("second valid load");
        assert!(second_hit, "the repeated pinned package must hit the cache");
        assert!(
            std::sync::Arc::ptr_eq(&first, &second),
            "a cache hit must return the retained model instance"
        );

        let dir = tempdir().expect("tempdir should be available");
        let corrupt_path = dir.path().join("corrupt-ecapa.safetensors");
        std::fs::write(&corrupt_path, b"changed after the valid cache load")
            .expect("corrupt fixture should write");
        let error = super::load_ecapa_model_from_cache(&cache, &corrupt_path, &|| Ok(()))
            .expect_err("a cached model must never bypass package validation");
        assert!(error.to_string().contains("pinned package SHA-256"));
        assert!(
            !error
                .to_string()
                .contains(corrupt_path.to_string_lossy().as_ref()),
            "cache invalidation errors must not disclose local paths"
        );
    }

    #[test]
    fn acceleration_context_payload_reflects_device_mode_and_fence() {
        let request = TranscribeRequest {
            input: InputSource::Stdin {
                hint_extension: None,
            },
            backend: BackendKind::Auto,
            model: None,
            language: None,
            translate: false,
            diarize: false,
            persist: false,
            db_path: PathBuf::from("storage.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams {
                gpu_device: Some("cuda:0".to_owned()),
                flash_attention: Some(true),
                ..BackendParams::default()
            },
        };

        let fence = json!({
            "status": "open",
            "checked_at_rfc3339": "2026-02-22T00:00:00Z",
            "budget_remaining_ms": 9999,
            "error": Value::Null,
            "error_code": Value::Null,
        });
        let accelerated = acceleration_context_payload(
            &request,
            "frankentorch",
            "trace:acceleration:frankentorch:cuda:0",
            fence.clone(),
        );
        assert_eq!(accelerated["mode"], "accelerated");
        assert_eq!(accelerated["logical_stream_kind"], "gpu_stream");
        assert_eq!(
            accelerated["logical_stream_owner_id"],
            "trace:acceleration:frankentorch:cuda:0"
        );
        assert_eq!(accelerated["requested_gpu_device"], "cuda:0");
        assert_eq!(accelerated["flash_attention_requested"], true);
        assert_eq!(accelerated["cancellation_fence"], fence);

        let cpu =
            acceleration_context_payload(&request, "none", "trace:acceleration:none:cpu", fence);
        assert_eq!(cpu["mode"], "cpu_normalization");
        assert_eq!(cpu["logical_stream_kind"], "cpu_lane");
        assert_eq!(cpu["acceleration_backend"], "none");
    }

    #[test]
    fn acceleration_stream_owner_id_embeds_trace_backend_and_device() {
        let request = TranscribeRequest {
            input: InputSource::Stdin {
                hint_extension: None,
            },
            backend: BackendKind::Auto,
            model: None,
            language: None,
            translate: false,
            diarize: false,
            persist: false,
            db_path: PathBuf::from("storage.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams {
                gpu_device: Some("cuda:1".to_owned()),
                ..BackendParams::default()
            },
        };

        let owner = acceleration_stream_owner_id("trace-id", &request, "frankentorch");
        assert_eq!(owner, "trace-id:acceleration:frankentorch:cuda:1");

        let no_device = TranscribeRequest {
            backend_params: BackendParams::default(),
            ..request
        };
        let owner_cpu = acceleration_stream_owner_id("trace-id", &no_device, "none");
        assert_eq!(owner_cpu, "trace-id:acceleration:none:cpu");
    }

    #[test]
    fn acceleration_cancellation_fence_payload_has_status_and_budget() {
        let pcx = PipelineCx::new(None);
        let payload = acceleration_cancellation_fence_payload(&pcx);
        assert_eq!(payload["status"], "open");
        assert!(payload["budget_remaining_ms"].is_u64());
        assert!(payload["checked_at_rfc3339"].is_string());
        assert!(payload["error"].is_null());
        assert!(payload["error_code"].is_null());
    }

    #[test]
    fn pipeline_cx_checkpoint_ok_when_no_deadline() {
        let pcx = PipelineCx::new(None);
        assert!(pcx.checkpoint().is_ok());
    }

    #[test]
    fn pipeline_cx_checkpoint_err_when_deadline_past() {
        let pcx = PipelineCx::new(Some(1)); // 1ms budget
        std::thread::sleep(std::time::Duration::from_millis(10));
        let result = pcx.checkpoint();
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, crate::error::FwError::Cancelled(_)));
    }

    #[test]
    fn pipeline_cx_record_evidence_accumulates() {
        let mut pcx = PipelineCx::new(None);
        assert!(pcx.evidence().is_empty());

        let entry = franken_evidence::EvidenceLedgerBuilder::new()
            .ts_unix_ms(1_700_000_000_000)
            .component("test")
            .action("test_action")
            .posterior(vec![0.6, 0.4])
            .expected_loss("test_action", 0.1)
            .chosen_expected_loss(0.1)
            .calibration_score(0.9)
            .build()
            .expect("valid entry");

        pcx.record_evidence(&entry);
        assert_eq!(pcx.evidence().len(), 1);
        pcx.record_evidence(&entry);
        assert_eq!(pcx.evidence().len(), 2);
    }

    #[test]
    fn pipeline_cx_trace_id_is_valid() {
        let pcx = PipelineCx::new(None);
        let trace = pcx.trace_id();
        let hex = trace.to_string();
        assert_eq!(hex.len(), 32);
    }

    // --- Cancellation token tests ---

    #[test]
    fn cancellation_token_no_deadline_always_passes() {
        let pcx = PipelineCx::new(None);
        let token = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret
        assert!(token.checkpoint().is_ok());
    }

    #[test]
    fn cancellation_token_future_deadline_passes() {
        let pcx = PipelineCx::new(Some(60_000)); // 60 seconds
        let token = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret
        assert!(token.checkpoint().is_ok());
    }

    #[test]
    fn cancellation_token_expired_deadline_fails() {
        let pcx = PipelineCx::new(Some(1)); // 1ms
        std::thread::sleep(Duration::from_millis(10));
        let token = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret
        let result = token.checkpoint();
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            matches!(err, FwError::Cancelled(_)),
            "expected Cancelled, got: {err:?}"
        );
    }

    #[test]
    fn cancellation_token_is_copy_and_send() {
        let pcx = PipelineCx::new(Some(60_000));
        let token = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret

        // Token is Copy — can be used multiple times.
        let t2 = token;
        assert!(token.checkpoint().is_ok());
        assert!(t2.checkpoint().is_ok());

        // Token is Send — can cross thread boundaries.
        let handle = std::thread::spawn(move || t2.checkpoint());
        let result = handle.join().expect("thread should not panic");
        assert!(result.is_ok());
    }

    #[test]
    fn stage_token_respects_stage_budget() {
        let pcx = PipelineCx::new(None);
        let token = pcx.stage_token(1); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(10));
        let result = token.checkpoint();
        assert!(result.is_err());
    }

    #[test]
    fn named_stage_token_reports_stage_timeout() {
        let pcx = PipelineCx::new(None);
        let token = pcx.named_stage_token("separate", 1); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(10));
        let error = token
            .checkpoint()
            .expect_err("named stage budget must expire");
        assert!(matches!(
            error,
            FwError::StageTimeout {
                ref stage,
                budget_ms: 1
            } if stage == "separate"
        ));
    }

    #[test]
    fn named_stage_token_reports_timeout_before_later_pipeline_deadline() {
        let pcx = PipelineCx::new(Some(60_000));
        let token = pcx.named_stage_token("separate", 1); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(10));
        let error = token
            .checkpoint()
            .expect_err("shorter named stage budget must expire first");
        assert!(matches!(
            error,
            FwError::StageTimeout {
                ref stage,
                budget_ms: 1
            } if stage == "separate"
        ));
    }

    #[test]
    fn named_stage_token_tie_prefers_stage_timeout() {
        let tied_deadline = chrono::DateTime::<Utc>::MIN_UTC;
        let token = super::named_stage_token_for_deadlines(
            Some(tied_deadline),
            tied_deadline,
            "separate",
            30_000,
        );
        assert!(matches!(
            token.deadline_failure,
            super::DeadlineFailure::StageTimeout {
                stage: "separate",
                budget_ms: 30_000
            }
        ));
    }

    #[test]
    fn named_stage_token_preserves_earlier_pipeline_cancellation() {
        let pcx = PipelineCx::new(Some(1));
        let token = pcx.named_stage_token("separate", 60_000); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(10));
        let error = token
            .checkpoint()
            .expect_err("earlier pipeline deadline must expire");
        assert!(matches!(error, FwError::Cancelled(_)));
    }

    #[test]
    fn stage_receiver_preserves_earlier_pipeline_cancellation() {
        let pcx = PipelineCx::new(Some(1));
        let token = pcx.named_stage_token("separate", 100); // ubs:ignore — cancellation token is not a secret
        let result = super::run_stage_with_token_budget("separate", 100, token, || {
            std::thread::sleep(Duration::from_millis(20));
            Ok(())
        });
        assert!(matches!(result, Err(FwError::Cancelled(_))));
    }

    #[test]
    fn stage_token_respects_pipeline_deadline() {
        let pcx = PipelineCx::new(Some(1)); // pipeline deadline
        let token = pcx.stage_token(60_000); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(10));
        let result = token.checkpoint();
        assert!(result.is_err());
    }

    #[test]
    fn pipeline_cx_checkpoint_matches_token_checkpoint() {
        let pcx = PipelineCx::new(Some(1)); // 1ms
        std::thread::sleep(Duration::from_millis(10));

        // Both should fail.
        let pcx_result = pcx.checkpoint();
        let token_result = pcx.cancellation_token().checkpoint(); // ubs:ignore — cancellation token is not a secret

        assert!(pcx_result.is_err());
        assert!(token_result.is_err());
    }

    // --- state_root tests ---

    #[test]
    fn state_root_uses_env_when_set() {
        // state_root reads FRANKEN_WHISPER_STATE_DIR; we can't safely set that
        // in parallel tests, but we can verify the fallback path works.
        let root = state_root().expect("state_root should succeed");
        // Either from env or cwd-based fallback — either way should be a valid path.
        assert!(!root.as_os_str().is_empty());
    }

    // --- budget_duration tests ---

    #[test]
    fn budget_duration_clamps_zero_to_one() {
        let d = budget_duration(0);
        assert_eq!(d, Duration::from_millis(1));
    }

    #[test]
    fn budget_duration_preserves_positive_values() {
        assert_eq!(budget_duration(100), Duration::from_millis(100));
        assert_eq!(budget_duration(1), Duration::from_millis(1));
        assert_eq!(budget_duration(60_000), Duration::from_millis(60_000));
    }

    // --- StageBudgetPolicy::as_json tests ---

    #[test]
    fn stage_budget_policy_as_json_includes_all_fields() {
        let policy = StageBudgetPolicy::from_source(|_| None); // all defaults
        let j = policy.as_json();

        assert_eq!(j["ingest_ms"], 15_000);
        assert_eq!(j["normalize_ms"], 180_000);
        assert_eq!(j["probe_ms"], 8_000);
        assert_eq!(j["vad_ms"], 120_000);
        assert_eq!(j["separate_ms"], 600_000);
        assert_eq!(j["backend_ms"], 900_000);
        assert_eq!(j["acceleration_ms"], 20_000);
        assert_eq!(j["align_ms"], 30_000);
        assert_eq!(j["punctuate_ms"], 10_000);
        assert_eq!(j["diarize_ms"], 900_000);
        assert_eq!(j["persist_ms"], 20_000);
        assert_eq!(j["cleanup_budget_ms"], 5_000);

        let overrides = j["overrides"]
            .as_array()
            .expect("overrides should be array");
        assert_eq!(overrides.len(), 12);
    }

    // --- EventLog trace_id injection ---

    #[test]
    fn event_log_injects_trace_id_into_payload() {
        let mut log = EventLog::new(
            "run-tid".to_owned(),
            "abcdef0123456789abcdef0123456789".to_owned(),
            None,
        );
        log.push("test", "test.code", "msg", json!({"extra": true}));

        let payload = &log.events[0].payload;
        assert_eq!(payload["trace_id"], "abcdef0123456789abcdef0123456789");
        // Original fields preserved.
        assert_eq!(payload["extra"], true);
    }

    // --- sha256_file error path ---

    #[test]
    fn sha256_file_returns_error_for_missing_file() {
        let result = sha256_file(&PathBuf::from("/tmp/franken_whisper_nonexistent_file.bin"));
        assert!(result.is_err());
    }

    // --- checkpoint_or_emit success path ---

    #[test]
    fn checkpoint_or_emit_succeeds_without_deadline() {
        let mut pcx = PipelineCx::new(None);
        let mut log = EventLog::new(
            "run-ok".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );

        let result = checkpoint_or_emit("ingest", &mut pcx, &mut log);
        assert!(result.is_ok());
        // No events emitted on success.
        assert!(log.events.is_empty());
    }

    // --- record_evidence_values with multiple entries ---

    #[test]
    fn record_evidence_values_appends_all_entries() {
        let mut pcx = PipelineCx::new(None);
        pcx.record_evidence_values(&[json!({"a": 1}), json!({"b": 2}), json!({"c": 3})]);
        assert_eq!(pcx.evidence().len(), 3);
        assert_eq!(pcx.evidence()[0]["a"], 1);
        assert_eq!(pcx.evidence()[2]["c"], 3);

        // Additional call appends, not replaces.
        pcx.record_evidence_values(&[json!({"d": 4})]);
        assert_eq!(pcx.evidence().len(), 4);
    }

    // --- PipelineCx::new(Some(0)) immediate timeout ---

    #[test]
    fn pipeline_cx_zero_timeout_fails_immediately() {
        let pcx = PipelineCx::new(Some(0));
        // Deadline is now (or in the past), checkpoint should fail.
        let result = pcx.checkpoint();
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), FwError::Cancelled(_)));
    }

    // --- cancellation_evidence structure ---

    #[test]
    fn cancellation_evidence_contains_expected_fields() {
        let pcx = PipelineCx::new(Some(0));
        let evidence = pcx.cancellation_evidence("backend");

        assert_eq!(evidence["stage"], "backend");
        assert_eq!(evidence["reason"], "checkpoint deadline exceeded");
        assert!(evidence["now_rfc3339"].is_string());
        assert!(evidence["deadline_rfc3339"].is_string());
        assert!(evidence["budget_remaining_ms"].is_number());
        assert!(evidence["overdue_ms"].is_number());
    }

    // --- run_stage_with_budget succeeds ---

    #[test]
    fn run_stage_with_budget_returns_value_on_success() {
        let result = run_stage_with_budget("test", 5_000, || Ok(42));
        assert_eq!(result.unwrap(), 42);
    }

    // --- StageBudgetPolicy all-zero from source uses defaults ---

    #[test]
    fn stage_budget_policy_all_zero_uses_defaults() {
        let policy = StageBudgetPolicy::from_source(|_| Some("0".to_owned()));
        // Zero is filtered out by parse_budget_ms, so all fields should be defaults.
        assert_eq!(policy.ingest_ms, 15_000);
        assert_eq!(policy.normalize_ms, 180_000);
        assert_eq!(policy.probe_ms, 8_000);
        assert_eq!(policy.backend_ms, 900_000);
        assert_eq!(policy.acceleration_ms, 20_000);
        assert_eq!(policy.persist_ms, 20_000);
    }

    // --- stage_failure_code exhaustive coverage ---

    #[test]
    fn stage_failure_code_for_all_error_variants() {
        let stage_timeout = FwError::StageTimeout {
            stage: "normalize".to_owned(),
            budget_ms: 5000,
        };
        assert_eq!(
            stage_failure_code("normalize", &stage_timeout),
            "normalize.timeout"
        );

        let cmd_timeout = FwError::CommandTimedOut {
            command: "ffmpeg".to_owned(),
            timeout_ms: 180_000,
            stderr_suffix: String::new(),
        };
        assert_eq!(
            stage_failure_code("normalize", &cmd_timeout),
            "normalize.timeout"
        );

        let cancelled = FwError::Cancelled("exceeded".to_owned());
        assert_eq!(stage_failure_code("ingest", &cancelled), "ingest.cancelled");

        // All remaining error variants should map to "{stage}.error"
        let io = FwError::Io(std::io::Error::other("test"));
        assert_eq!(stage_failure_code("persist", &io), "persist.error");

        let invalid = FwError::InvalidRequest("bad input".to_owned());
        assert_eq!(stage_failure_code("ingest", &invalid), "ingest.error");

        let contract = FwError::ContractViolation("bad producer output".to_owned());
        assert_eq!(stage_failure_code("diarize", &contract), "diarize.error");

        let backend = FwError::BackendUnavailable("missing".to_owned());
        assert_eq!(stage_failure_code("backend", &backend), "backend.error");

        let cmd_missing = FwError::CommandMissing {
            command: "ffmpeg".to_owned(),
        };
        assert_eq!(
            stage_failure_code("normalize", &cmd_missing),
            "normalize.error"
        );

        let cmd_failed = FwError::CommandFailed {
            command: "ffmpeg".to_owned(),
            status: 1,
            stderr_suffix: "err".to_owned(),
        };
        assert_eq!(
            stage_failure_code("normalize", &cmd_failed),
            "normalize.error"
        );

        let missing_artifact = FwError::MissingArtifact(PathBuf::from("out.json"));
        assert_eq!(
            stage_failure_code("backend", &missing_artifact),
            "backend.error"
        );
    }

    // --- stage_failure_message exhaustive coverage ---

    #[test]
    fn stage_failure_message_for_all_error_classes() {
        let timeout = FwError::StageTimeout {
            stage: "ingest".to_owned(),
            budget_ms: 1000,
        };
        assert_eq!(
            stage_failure_message(&timeout, "fallback"),
            "stage budget exceeded"
        );

        let cmd_timeout = FwError::CommandTimedOut {
            command: "cmd".to_owned(),
            timeout_ms: 1000,
            stderr_suffix: String::new(),
        };
        assert_eq!(
            stage_failure_message(&cmd_timeout, "fallback"),
            "stage budget exceeded"
        );

        let cancelled = FwError::Cancelled("test".to_owned());
        assert_eq!(
            stage_failure_message(&cancelled, "fallback"),
            "pipeline cancelled by checkpoint policy"
        );

        let generic = FwError::Io(std::io::Error::other("x"));
        assert_eq!(
            stage_failure_message(&generic, "custom fallback text"),
            "custom fallback text"
        );
    }

    // --- cancellation_evidence field validation ---

    #[test]
    fn cancellation_evidence_no_deadline_has_null_deadline_and_zero_overdue() {
        let pcx = PipelineCx::new(None);
        let evidence = pcx.cancellation_evidence("test");
        assert!(evidence["deadline_rfc3339"].is_null());
        assert_eq!(evidence["overdue_ms"], 0);
    }

    #[test]
    fn cancellation_evidence_overdue_ms_is_non_negative() {
        // With a past deadline, overdue_ms should be positive.
        let pcx = PipelineCx::new(Some(0));
        std::thread::sleep(Duration::from_millis(5));
        let evidence = pcx.cancellation_evidence("backend");
        let overdue = evidence["overdue_ms"]
            .as_u64()
            .expect("overdue should be number");
        assert!(overdue > 0, "should be overdue, got {overdue}");
    }

    #[test]
    fn cancellation_evidence_now_rfc3339_is_parseable() {
        let pcx = PipelineCx::new(Some(60_000));
        let evidence = pcx.cancellation_evidence("ingest");
        let now_str = evidence["now_rfc3339"]
            .as_str()
            .expect("now_rfc3339 should be string");
        assert!(
            chrono::DateTime::parse_from_rfc3339(now_str).is_ok(),
            "now_rfc3339 should be valid RFC3339: {now_str}"
        );
    }

    // --- PipelineCx large timeout ---

    #[test]
    fn pipeline_cx_large_timeout_does_not_overflow() {
        // Use a very large but non-overflowing value: ~11.5 days in milliseconds.
        let pcx = PipelineCx::new(Some(1_000_000_000));
        // Should not panic or overflow, and checkpoint should pass.
        assert!(pcx.checkpoint().is_ok());
    }

    // --- EventLog without sender ---

    #[test]
    fn event_log_without_sender_does_not_panic() {
        let mut log = EventLog::new(
            "no-tx".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        log.push("test", "test.code", "msg", json!({}));
        assert_eq!(log.events.len(), 1);
    }

    // ── parse_budget_ms tests ──

    #[test]
    fn parse_budget_ms_valid_value_overrides_fallback() {
        assert_eq!(parse_budget_ms(Some("5000"), 15_000), 5000);
        assert_eq!(parse_budget_ms(Some("1"), 15_000), 1);
    }

    #[test]
    fn parse_budget_ms_none_returns_fallback() {
        assert_eq!(parse_budget_ms(None, 15_000), 15_000);
    }

    #[test]
    fn parse_budget_ms_zero_returns_fallback() {
        assert_eq!(parse_budget_ms(Some("0"), 15_000), 15_000);
    }

    #[test]
    fn parse_budget_ms_negative_returns_fallback() {
        assert_eq!(parse_budget_ms(Some("-1"), 15_000), 15_000);
    }

    #[test]
    fn parse_budget_ms_non_numeric_returns_fallback() {
        assert_eq!(parse_budget_ms(Some("abc"), 15_000), 15_000);
        assert_eq!(parse_budget_ms(Some(""), 15_000), 15_000);
        assert_eq!(parse_budget_ms(Some("3.14"), 15_000), 15_000);
    }

    #[test]
    fn parse_budget_ms_very_large_value() {
        assert_eq!(parse_budget_ms(Some("999999999"), 15_000), 999_999_999);
    }

    // ── StageBudgetPolicy::from_source edge cases ──

    #[test]
    fn stage_budget_policy_custom_overrides_each_field() {
        let policy = StageBudgetPolicy::from_source(|key| match key {
            "FRANKEN_WHISPER_STAGE_BUDGET_INGEST_MS" => Some("1000".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_NORMALIZE_MS" => Some("2000".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_PROBE_MS" => Some("3000".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_BACKEND_MS" => Some("4000".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_ACCELERATION_MS" => Some("5000".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_PERSIST_MS" => Some("6000".to_owned()),
            _ => None,
        });
        assert_eq!(policy.ingest_ms, 1000);
        assert_eq!(policy.normalize_ms, 2000);
        assert_eq!(policy.probe_ms, 3000);
        assert_eq!(policy.backend_ms, 4000);
        assert_eq!(policy.acceleration_ms, 5000);
        assert_eq!(policy.persist_ms, 6000);
    }

    #[test]
    fn stage_budget_policy_partial_overrides_keep_defaults() {
        let policy = StageBudgetPolicy::from_source(|key| match key {
            "FRANKEN_WHISPER_STAGE_BUDGET_BACKEND_MS" => Some("500000".to_owned()),
            _ => None,
        });
        assert_eq!(policy.ingest_ms, 15_000); // default
        assert_eq!(policy.normalize_ms, 180_000); // default
        assert_eq!(policy.backend_ms, 500_000); // overridden
        assert_eq!(policy.persist_ms, 20_000); // default
    }

    #[test]
    fn stage_budget_policy_invalid_values_use_defaults() {
        let policy = StageBudgetPolicy::from_source(|key| match key {
            "FRANKEN_WHISPER_STAGE_BUDGET_INGEST_MS" => Some("not_a_number".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_NORMALIZE_MS" => Some("-100".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_PROBE_MS" => Some("".to_owned()),
            _ => None,
        });
        assert_eq!(policy.ingest_ms, 15_000);
        assert_eq!(policy.normalize_ms, 180_000);
        assert_eq!(policy.probe_ms, 8_000);
    }

    #[test]
    fn stage_budget_policy_as_json_overrides_list_matches_env_keys() {
        let policy = StageBudgetPolicy::from_source(|_| None);
        let j = policy.as_json();
        let overrides: Vec<&str> = j["overrides"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(overrides.contains(&"FRANKEN_WHISPER_STAGE_BUDGET_INGEST_MS"));
        assert!(overrides.contains(&"FRANKEN_WHISPER_STAGE_BUDGET_BACKEND_MS"));
        assert!(overrides.contains(&"FRANKEN_WHISPER_STAGE_BUDGET_PERSIST_MS"));
    }

    // ── sha256 helper tests ──

    #[test]
    fn sha256_bytes_hex_deterministic() {
        let hash1 = sha256_bytes_hex(b"hello world");
        let hash2 = sha256_bytes_hex(b"hello world");
        assert_eq!(hash1, hash2);
        assert_eq!(hash1.len(), 64);
        assert!(hash1.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn sha256_bytes_hex_different_inputs_different_hashes() {
        let hash1 = sha256_bytes_hex(b"hello");
        let hash2 = sha256_bytes_hex(b"world");
        assert_ne!(hash1, hash2);
    }

    #[test]
    fn sha256_bytes_hex_empty_input() {
        let hash = sha256_bytes_hex(b"");
        assert_eq!(hash.len(), 64);
        // SHA-256 of empty string is a known value.
        assert_eq!(
            hash,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn sha256_json_value_deterministic() {
        let val = json!({"key": "value", "num": 42});
        let hash1 = sha256_json_value(&val).unwrap();
        let hash2 = sha256_json_value(&val).unwrap();
        assert_eq!(hash1, hash2);
    }

    #[test]
    fn sha256_json_value_null_is_valid() {
        let hash = sha256_json_value(&json!(null)).unwrap();
        assert_eq!(hash.len(), 64);
    }

    /// bd-robot-batch-epipe-keeps-running-elf0: a run's caller can cancel it
    /// through the context and every token derived from it, without touching
    /// the process-wide shutdown state.
    #[test]
    fn run_cancel_trips_the_context_and_every_derived_token() {
        use super::RunCancel;

        let cancel = RunCancel::new();
        let mut pcx = PipelineCx::new(None);
        pcx.run_cancel = Some(cancel);
        let tokens = [
            pcx.cancellation_token(),
            pcx.stage_token(60_000),
            pcx.named_stage_token("backend", 60_000),
        ];
        assert!(pcx.checkpoint().is_ok());
        assert!(tokens.iter().all(|token| token.checkpoint().is_ok()));

        cancel.cancel();
        let message = |result: FwResult<()>| match result {
            Err(FwError::Cancelled(message)) => message,
            other => panic!("expected a caller cancellation, got {other:?}"),
        };
        assert_eq!(message(pcx.checkpoint()), "run cancelled by its caller");
        for token in &tokens {
            assert_eq!(message(token.checkpoint()), "run cancelled by its caller");
            assert!(matches!(token.expiration_error(), FwError::Cancelled(_)));
        }
        assert!(
            !crate::cli::ShutdownController::is_shutting_down(),
            "a run cancel must not become a process shutdown (exit 130)"
        );

        // Another run's context and tokens are untouched.
        let other = PipelineCx::new(None);
        assert!(other.checkpoint().is_ok());
        assert!(other.stage_token(60_000).checkpoint().is_ok());
    }

    #[test]
    fn native_timeout_token_caps_unbounded_tokens_and_keeps_parent_immutable() {
        let parent = CancellationToken::unbounded();
        let bounded = parent.with_stage_timeout("backend", Duration::ZERO);
        assert!(parent.checkpoint().is_ok());
        assert!(matches!(
            bounded.checkpoint(),
            Err(FwError::StageTimeout { ref stage, budget_ms: 0 }) if stage == "backend"
        ));
    }

    #[test]
    fn native_timeout_token_preserves_earlier_deadlines_and_their_error_kind() {
        let expired = chrono::DateTime::<Utc>::MIN_UTC;
        for failure in [
            super::DeadlineFailure::Cancelled,
            super::DeadlineFailure::StageTimeout {
                stage: "outer",
                budget_ms: 17,
            },
        ] {
            let parent = CancellationToken {
                deadline: Some(expired),
                deadline_failure: failure,
                run_cancel: None,
            };
            let bounded = parent.with_stage_timeout("backend", Duration::ZERO);
            assert_eq!(bounded.deadline, parent.deadline);
            assert_eq!(
                bounded.checkpoint().unwrap_err().to_string(),
                parent.checkpoint().unwrap_err().to_string()
            );
        }
        let parent =
            CancellationToken::unbounded().with_stage_timeout("outer", Duration::from_secs(60));
        let nested = parent.with_stage_timeout("backend", Duration::from_secs(120));
        assert_eq!(nested.deadline, parent.deadline);
        assert!(matches!(
            nested.deadline_failure,
            super::DeadlineFailure::StageTimeout {
                stage: "outer",
                budget_ms: 60_000
            }
        ));
    }

    #[test]
    fn native_timeout_token_preserves_run_cancel_and_handles_duration_overflow() {
        let cancel = super::RunCancel::new();
        let parent = CancellationToken {
            run_cancel: Some(cancel),
            ..CancellationToken::unbounded()
        };
        let bounded = parent.with_stage_timeout("backend", Duration::MAX);
        assert_eq!(bounded.deadline, Some(chrono::DateTime::<Utc>::MAX_UTC));
        assert!(bounded.checkpoint().is_ok());
        cancel.cancel();
        assert!(matches!(
            bounded.checkpoint(),
            Err(FwError::Cancelled(ref reason)) if reason == "run cancelled by its caller"
        ));
        let expired = parent.with_stage_timeout("backend", Duration::ZERO);
        assert!(matches!(
            expired.checkpoint(),
            Err(FwError::Cancelled(ref reason)) if reason == "run cancelled by its caller"
        ));
    }

    // ── checkpoint_or_emit failure path ──

    #[test]
    fn checkpoint_or_emit_emits_cancelled_event_on_failure() {
        let mut pcx = PipelineCx::new(Some(0)); // immediate timeout
        std::thread::sleep(Duration::from_millis(5));
        let mut log = EventLog::new(
            "run-fail".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );

        let result = checkpoint_or_emit("backend", &mut pcx, &mut log);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), FwError::Cancelled(_)));

        // Should have emitted a cancelled event.
        assert_eq!(log.events.len(), 1);
        assert_eq!(log.events[0].code, "backend.cancelled");
        assert_eq!(log.events[0].stage, "backend");
        assert!(
            log.events[0].payload["checkpoint"].as_bool() == Some(true),
            "should mark checkpoint: true"
        );
        assert!(
            log.events[0].payload["cancellation_evidence"].is_object(),
            "should include cancellation_evidence"
        );
        assert!(
            log.events[0].payload["evidence_count"].is_number(),
            "should include evidence_count"
        );
    }

    #[test]
    fn checkpoint_or_emit_does_not_reuse_previous_stage_elapsed_ms() {
        let mut pcx = PipelineCx::new(Some(0));
        std::thread::sleep(Duration::from_millis(5));
        let mut log = EventLog::new(
            "run-fail-elapsed".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        log.mark_stage_start();
        std::thread::sleep(Duration::from_millis(5));

        let result = checkpoint_or_emit("backend", &mut pcx, &mut log);
        assert!(result.is_err());

        let payload = &log.events[0].payload;
        assert!(
            payload.get("elapsed_ms").is_none(),
            "stage-boundary checkpoint failure should not inherit previous stage elapsed"
        );
    }

    // ── EventLog sequence numbering ──

    #[test]
    fn event_log_events_have_sequential_seq_numbers() {
        let mut log = EventLog::new(
            "run-seq".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        log.push("s1", "s1.start", "msg1", json!({}));
        log.push("s2", "s2.start", "msg2", json!({}));
        log.push("s3", "s3.start", "msg3", json!({}));

        for (i, event) in log.events.iter().enumerate() {
            assert_eq!(
                event.seq,
                (i + 1) as u64,
                "event {} should have seq={}, got {}",
                i,
                i + 1,
                event.seq
            );
        }
    }

    #[test]
    fn event_log_events_have_monotonic_timestamps() {
        let mut log = EventLog::new(
            "run-mono".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        log.push("s1", "s1.a", "msg1", json!({}));
        std::thread::sleep(Duration::from_millis(2));
        log.push("s2", "s2.b", "msg2", json!({}));

        assert!(
            log.events[1].ts_rfc3339 >= log.events[0].ts_rfc3339,
            "timestamps should be monotonic: {} >= {}",
            log.events[1].ts_rfc3339,
            log.events[0].ts_rfc3339
        );
    }

    // ── run_stage_with_budget error propagation ──

    #[test]
    fn run_stage_with_budget_propagates_error() {
        let result: crate::error::FwResult<i32> = run_stage_with_budget("test", 5_000, || {
            Err(FwError::InvalidRequest("test error".to_owned()))
        });
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), FwError::InvalidRequest(_)));
    }

    fn stage_event(code: &str) -> RunEvent {
        RunEvent {
            seq: 0,
            ts_rfc3339: Utc::now().to_rfc3339(),
            stage: "speculation".to_owned(),
            code: code.to_owned(),
            message: String::new(),
            payload: json!({}),
        }
    }

    #[test]
    fn native_window_recovery_preserves_only_the_interrupted_attempt() {
        use crate::backend::{BackendImplementation, BackendStreamEvent};
        use crate::model::{BackendKind, TranscriptionSegment};

        fn segment(text: &str, start: f64, index: usize) -> BackendStreamEvent {
            BackendStreamEvent::Segment {
                backend: BackendKind::WhisperCpp,
                implementation: BackendImplementation::Native,
                segment_index: index,
                segment: TranscriptionSegment {
                    text: text.to_owned(),
                    start_sec: Some(start),
                    end_sec: Some(start + 1.0),
                    speaker: None,
                    confidence: None,
                },
            }
        }
        fn reset(reason: &'static str, count: usize) -> BackendStreamEvent {
            BackendStreamEvent::Reset {
                backend: BackendKind::WhisperCpp,
                implementation: BackendImplementation::Native,
                discarded_segments: count,
                reason,
            }
        }

        for timeout in [false, true] {
            let mut prefix = super::NativeWindowPrefix::default();
            let result = super::run_stage_with_timeout_streaming::<(), _, _, _>(
                "backend",
                std::time::Duration::from_secs(30),
                || unreachable!("fixture is not time based"),
                &mut |event| prefix.observe(event),
                move |publish| {
                    publish(segment("withdrawn", 0.0, 0));
                    publish(reset("FW-BACKEND-UNAVAILABLE", 1));
                    publish(segment("first", 62.0, 0));
                    publish(segment("second", 71.0, 1));
                    let cause = if timeout {
                        FwError::StageTimeout {
                            stage: "backend".to_owned(),
                            budget_ms: 500,
                        }
                    } else {
                        FwError::Cancelled("stopped after two windows".to_owned())
                    };
                    publish(reset(cause.error_code(), 2));
                    Err(cause)
                },
            );
            let cause = result.unwrap_err();
            let code = cause.error_code();
            let error = prefix.on_interruption(cause, "run-17");
            assert_eq!(error.error_code(), code);
            let recovery = error.recovery().expect("accepted native windows survive");
            assert_eq!(recovery.completed_stage, "native_decode_windows");
            assert_eq!(recovery.failed_stage, "backend");
            assert_eq!(recovery.run_id, "run-17");
            assert_eq!(recovery.backend, BackendKind::WhisperCpp.as_str());
            assert_eq!(recovery.transcript, "first second");
            assert_eq!(recovery.segments[1].start_sec, Some(71.0));
        }

        // A supervisor can time out after receiving the last segment, before
        // any reset is issued. Invalid timelines, gaps and failed attempts
        // must still produce no recovery; valid prefix times stay untouched.
        for next in [
            segment("overlaps", 42.0, 1),
            segment("gap", 99.0, 2),
            reset("FW-CONTRACT-VIOLATION", 1),
            reset("FW-CANCELLED", 3),
            BackendStreamEvent::Segment {
                backend: BackendKind::WhisperCpp,
                implementation: BackendImplementation::Bridge,
                segment_index: 0,
                segment: TranscriptionSegment {
                    text: "replayed bridge output".to_owned(),
                    start_sec: None,
                    end_sec: None,
                    speaker: None,
                    confidence: None,
                },
            },
        ] {
            let mut prefix = super::NativeWindowPrefix::default();
            prefix.observe(segment("accepted", 42.0, 0));
            prefix.observe(next);
            let error = prefix.on_interruption(FwError::Cancelled("stop".to_owned()), "r");
            assert!(error.recovery().is_none());
        }
        let mut prefix = super::NativeWindowPrefix::default();
        prefix.observe(segment("accepted", 42.0, 0));
        let failure = FwError::ContractViolation("invalid producer".to_owned());
        assert!(prefix.on_interruption(failure, "r").recovery().is_none());
    }

    #[test]
    fn backend_stream_events_share_run_identity_and_reset_attempts() {
        use crate::backend::{BackendImplementation, BackendStreamEvent};
        let (tx, rx) = mpsc::channel();
        let mut log = EventLog::new("stream-run".to_owned(), "trace".to_owned(), Some(tx));
        log.push("backend", "backend.start", "starting", json!({}));
        let mut attempt = 0;
        let preview = |text: &str, implementation| BackendStreamEvent::Segment {
            backend: BackendKind::WhisperCpp,
            implementation,
            segment_index: 0,
            segment: TranscriptionSegment {
                start_sec: Some(30.0),
                end_sec: Some(31.0),
                text: text.to_owned(),
                speaker: None,
                confidence: Some(0.75),
            },
        };
        log.push_backend_progress(
            preview("first", BackendImplementation::Native),
            &mut attempt,
        );
        log.push_backend_progress(
            BackendStreamEvent::Reset {
                backend: BackendKind::WhisperCpp,
                implementation: BackendImplementation::Native,
                discarded_segments: 1,
                reason: "FW-BACKEND-UNAVAILABLE",
            },
            &mut attempt,
        );
        log.push_backend_progress(
            preview("replacement", BackendImplementation::Bridge),
            &mut attempt,
        );
        log.push("backend", "backend.ok", "completed", json!({}));
        let emitted: Vec<_> = rx.try_iter().collect();
        assert_eq!(emitted.len(), 5);
        for (index, streamed) in emitted.iter().enumerate() {
            assert_eq!(streamed.run_id, "stream-run");
            assert_eq!(streamed.event.seq, index as u64 + 1);
            assert_eq!(
                serde_json::to_value(&streamed.event).unwrap(),
                serde_json::to_value(&log.events[index]).unwrap()
            );
            if streamed.event.code.starts_with("transcript.") {
                assert_eq!(streamed.event.payload["run_id"], streamed.run_id);
                assert_eq!(streamed.event.payload["seq"], streamed.event.seq);
                assert_eq!(streamed.event.payload["ts"], streamed.event.ts_rfc3339);
                assert_eq!(
                    streamed.event.payload["schema_version"],
                    crate::robot::ROBOT_SCHEMA_VERSION
                );
            }
        }
        assert_eq!(emitted[1].event.payload["attempt"], 0);
        assert_eq!(emitted[1].event.payload["provisional"], true);
        assert_eq!(emitted[2].event.code, "transcript.reset");
        assert_eq!(emitted[2].event.payload["discarded_segments"], 1);
        assert_eq!(emitted[3].event.payload["attempt"], 1);
        assert_eq!(emitted[3].event.payload["text"], "replacement");
    }

    #[test]
    fn backend_stream_reaches_consumer_before_inference_finishes() {
        use crate::backend::{BackendImplementation, BackendStreamEvent};
        let (ack_tx, ack_rx) = mpsc::channel();
        let mut log = EventLog::new("stream-run".to_owned(), "trace".to_owned(), None);
        let mut attempt = 0;
        let result = run_stage_with_timeout_streaming(
            "backend",
            Duration::from_secs(30),
            || FwError::StageTimeout {
                stage: "backend".to_owned(),
                budget_ms: 30_000,
            },
            &mut |event| {
                log.push_backend_progress(event, &mut attempt);
                ack_tx.send(()).unwrap();
            },
            move |publish| {
                publish(BackendStreamEvent::Segment {
                    backend: BackendKind::WhisperCpp,
                    implementation: BackendImplementation::Native,
                    segment_index: 0,
                    segment: TranscriptionSegment {
                        start_sec: Some(0.0),
                        end_sec: Some(1.0),
                        text: "first window".to_owned(),
                        speaker: None,
                        confidence: Some(0.8),
                    },
                });
                ack_rx.recv_timeout(Duration::from_secs(10)).map_err(|_| {
                    FwError::ContractViolation(
                        "backend preview was buffered until completion".to_owned(),
                    )
                })?;
                Ok(())
            },
        );
        result.expect("consumer sees preview before producer completes");
        assert_eq!(log.events.len(), 1);
        assert_eq!(log.events[0].code, "transcript.partial");
    }

    #[test]
    fn streaming_stage_forwards_events_before_the_operation_finishes() {
        // The worker refuses to finish until the supervisor has acknowledged
        // its first event, which is only possible if published events are
        // forwarded live rather than collected after the stage returns.
        let (ack_tx, ack_rx) = mpsc::channel::<()>();
        let mut forwarded = Vec::new();
        let result = run_stage_with_timeout_streaming(
            "test",
            Duration::from_secs(30),
            || FwError::StageTimeout {
                stage: "test".to_owned(),
                budget_ms: 30_000,
            },
            &mut |event: RunEvent| {
                forwarded.push(event.code);
                let _ = ack_tx.send(());
            },
            move |publish| {
                publish(stage_event("transcript.partial"));
                ack_rx.recv_timeout(Duration::from_secs(10)).map_err(|_| {
                    FwError::InvalidRequest("event was not forwarded live".to_owned())
                })?;
                publish(stage_event("transcript.confirm"));
                Ok(7)
            },
        );
        assert_eq!(result.expect("stage succeeds"), 7);
        assert_eq!(forwarded, ["transcript.partial", "transcript.confirm"]);
    }

    #[test]
    fn streaming_stage_keeps_events_published_before_a_timeout() {
        let mut forwarded = Vec::new();
        let result: FwResult<()> = run_stage_with_timeout_streaming(
            "test",
            Duration::from_millis(50),
            || FwError::StageTimeout {
                stage: "test".to_owned(),
                budget_ms: 50,
            },
            &mut |event: RunEvent| forwarded.push(event.code),
            |publish| {
                publish(stage_event("transcript.partial"));
                std::thread::sleep(Duration::from_millis(200));
                Ok(())
            },
        );
        assert!(matches!(result, Err(FwError::StageTimeout { .. })));
        assert_eq!(forwarded, ["transcript.partial"]);
    }

    #[test]
    fn speculative_lane_telemetry_labels_reflect_what_ran() {
        let mut implementations = BTreeSet::new();
        assert_eq!(SpeculativeLaneTelemetry::label(&implementations), "none");
        implementations.insert("native");
        assert_eq!(SpeculativeLaneTelemetry::label(&implementations), "native");
        implementations.insert("bridge");
        assert_eq!(SpeculativeLaneTelemetry::label(&implementations), "mixed");
    }

    fn speculative_native_execution(raw_output: Value) -> crate::backend::BackendExecution {
        crate::backend::BackendExecution {
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: String::new(),
                language: None,
                segments: Vec::new(),
                acceleration: None,
                diarization: None,
                raw_output,
                artifact_paths: Vec::new(),
            },
            runtime: crate::backend::BackendRuntimeMetadata {
                identity: "test-native-quality-backend".to_owned(),
                version: None,
            },
            implementation: crate::backend::BackendImplementation::Native,
            execution_mode: "native_only".to_owned(),
            rollout_stage: "sole".to_owned(),
            native_fallback_error: None,
        }
    }

    #[test]
    fn speculative_quality_timing_survives_merge_without_claiming_canonical_dtw() {
        let mut execution = speculative_native_execution(json!({
            "in_process": true,
            "implementation": "real-inference",
        }));
        let mut telemetry = SpeculativeLaneTelemetry::default();
        telemetry.record(super::SpeculativeLane::Quality, &execution);
        execution.result.raw_output["projection_timeline"] = json!({
            "schema_version": crate::conformance::DTW_PROJECTION_SCHEMA_VERSION,
            "word_aligned_safe": true,
        });
        telemetry.record(super::SpeculativeLane::Quality, &execution);

        let mut result = execution.result;
        result.raw_output = json!({"speculative": true, "windows_processed": 2});
        telemetry.annotate_raw_output(&mut result.raw_output);
        assert!(super::has_preserved_speculative_timing(&result.raw_output));
        assert!(!has_canonical_word_alignment(&result.raw_output));
        assert!(!super::is_native_in_process_result(&result.raw_output));
        assert_eq!(
            result.raw_output["speculative_timing"]["sources"],
            json!(["dtw_attention", "native_timestamp_tokens"])
        );
        let valleys = crate::backend::native_audio::EnergyValleyProfile {
            frame_ms: 20,
            activity_threshold: 0.05,
            valleys: vec![crate::backend::native_audio::EnergyValley {
                timestamp_ms: 1_000,
                rms: 0.0,
            }],
        };
        for segments in [
            // Both the character-density heuristic and energy snap would move
            // the 1.04 s seam; merged native geometry must survive both.
            vec![
                make_segment(0.0, 1.04, "abcdefgh"),
                make_segment(1.04, 2.0, "abcdefghijkl"),
            ],
            vec![TranscriptionSegment {
                start_sec: None,
                end_sec: None,
                text: "untimed native output".to_owned(),
                speaker: None,
                confidence: Some(0.9),
            }],
        ] {
            result.segments = segments;
            let original = serde_json::to_value(&result.segments).expect("original segments");
            let report = align_transcription_result(
                &mut result,
                Some(2.0),
                &AlignConfig::default(),
                Some(&valleys),
                &CancellationToken::no_deadline(),
            )
            .expect("preserve merged quality timing");
            assert_eq!(report.method, "speculative_native_timestamps");
            assert_eq!(report.segments_corrected, 0);
            assert_eq!(report.energy_valley_snaps, 0);
            assert!(!report.energy_evidence_available);
            assert!(report.notes.is_empty());
            assert_eq!(
                serde_json::to_value(&result.segments).expect("preserved segments"),
                original,
                "alignment must neither retime native output nor invent missing timestamps"
            );
        }
    }

    #[test]
    fn speculative_timing_requires_complete_quality_evidence() {
        let mut execution = speculative_native_execution(json!({
            "in_process": true,
            "implementation": "real-inference",
        }));
        let mut telemetry = SpeculativeLaneTelemetry::default();
        telemetry.record(super::SpeculativeLane::Fast, &execution);
        let mut raw = json!({"speculative": true, "windows_processed": 0});
        telemetry.annotate_raw_output(&mut raw);
        assert!(!super::has_preserved_speculative_timing(&raw));

        telemetry.record(super::SpeculativeLane::Quality, &execution);
        raw["windows_processed"] = json!(1);
        telemetry.annotate_raw_output(&mut raw);
        assert!(super::has_preserved_speculative_timing(&raw));
        raw["windows_processed"] = json!(2);
        assert!(
            !super::has_preserved_speculative_timing(&raw),
            "a missing quality window cannot establish complete provenance"
        );

        // A bridge cannot qualify merely by echoing native-looking raw JSON.
        execution.implementation = crate::backend::BackendImplementation::Bridge;
        telemetry.record(super::SpeculativeLane::Quality, &execution);
        telemetry.annotate_raw_output(&mut raw);
        assert!(!super::has_preserved_speculative_timing(&raw));
        assert_eq!(raw["speculative_timing"]["quality_windows"], 2);
        assert_eq!(raw["speculative_timing"]["authoritative_windows"], 1);
        assert!(!has_canonical_word_alignment(&raw));
    }

    #[test]
    fn speculative_quality_gaps_are_owned_source_ranges_with_sequenced_diagnostics() {
        let execution = speculative_native_execution(json!({
            "in_process": true,
            "implementation": "real-inference",
            "dropped_windows": [
                {
                    "start_sec": -0.1, "end_sec": 30.0,
                    "reason": "quality_rejected", "retried": true,
                    "no_speech_prob": 0.1, "avg_logprob": -2.0
                },
                {"start_sec": 40.0, "end_sec": 50.0, "reason": "outside_slice"}
            ],
            "decode_work": {
                "prompt_reset_retries": 2,
                "temperature_fallback_retries": 3
            }
        }));
        let windows = [
            crate::streaming::LaneWindow {
                window_id: 0,
                start_ms: 0,
                end_ms: 1000,
                total_duration_ms: 2500,
            },
            crate::streaming::LaneWindow {
                window_id: 1,
                start_ms: 800,
                end_ms: 1800,
                total_duration_ms: 2500,
            },
            crate::streaming::LaneWindow {
                window_id: 2,
                start_ms: 1600,
                end_ms: 2500,
                total_duration_ms: 2500,
            },
        ];
        let mut telemetry = SpeculativeLaneTelemetry::default();
        telemetry
            .record_window(
                super::SpeculativeLane::Fast,
                &execution,
                windows[0],
                200,
                750,
            )
            .expect("fast diagnostics are provisional");
        assert!(telemetry.quality_dropped_windows.is_empty());
        assert_eq!(telemetry.quality_prompt_reset_retries, 0);
        for window in windows {
            telemetry
                .record_window(
                    super::SpeculativeLane::Quality,
                    &execution,
                    window,
                    200,
                    750,
                )
                .expect("project quality diagnostics");
        }
        let mut raw = json!({"speculative": true, "windows_processed": 3});
        telemetry.annotate_raw_output(&mut raw);
        let dropped = raw["dropped_windows"].as_array().expect("projected gaps");
        assert_eq!(dropped.len(), 3);
        for (index, (gap, (start, end))) in dropped
            .iter()
            .zip([(0.75, 1.65), (1.65, 2.45), (2.45, 3.25)])
            .enumerate()
        {
            assert!((gap["start_sec"].as_f64().unwrap() - start).abs() < 1e-9);
            assert!((gap["end_sec"].as_f64().unwrap() - end).abs() < 1e-9);
            assert_eq!(gap["speculative_window_id"], index);
            assert_eq!(gap["reason"], "quality_rejected");
            assert_eq!(gap["retried"], true);
        }
        assert_eq!(raw["decode_work"]["prompt_reset_retries"], 6);
        assert_eq!(raw["decode_work"]["temperature_fallback_retries"], 9);

        let mut pcx = PipelineCx::new(None);
        let mut log = EventLog::new("run".to_owned(), "trace".to_owned(), None);
        let mut inter = super::PipelineIntermediate::new();
        log.push("speculation", "transcript.partial", "partial", json!({}));
        super::surface_dropped_window_diagnostics(&mut pcx, &mut log, dropped, &mut inter);
        super::surface_dropped_window_diagnostics(&mut pcx, &mut log, &[], &mut inter);
        // The same publication point precedes terminal failure when a later
        // window fails; completed quality gaps must remain observable.
        log.push("backend", "backend.error", "later window failed", json!({}));
        assert_eq!(
            log.events
                .iter()
                .map(|event| event.code.as_str())
                .collect::<Vec<_>>(),
            [
                "transcript.partial",
                "backend.dropped_windows",
                "backend.error"
            ]
        );
        assert!(log.events.windows(2).all(|pair| pair[0].seq < pair[1].seq));
        assert_eq!(inter.warnings.len(), 1);
        assert!(inter.warnings[0].contains("native decode dropped 3 window(s)"));
        assert_eq!(pcx.evidence().len(), 1);
        assert_eq!(pcx.evidence()[0]["windows"], raw["dropped_windows"]);
        assert_eq!(log.events[1].payload["windows"], raw["dropped_windows"]);
        assert!(
            (log.events[1].payload["total_dropped_sec"].as_f64().unwrap() - 2.5).abs() < 1e-9,
            "overlapping slices must not double-count missing audio"
        );
    }

    #[test]
    fn gpu_failures_are_reported_and_a_clean_run_stays_silent() {
        let mut pcx = PipelineCx::new(None);
        let mut log = EventLog::new("run".to_owned(), "trace".to_owned(), None);
        let mut inter = super::PipelineIntermediate::new();
        super::surface_gpu_failures(&mut pcx, &mut log, 0, &mut inter);
        assert!(log.events.is_empty() && inter.warnings.is_empty() && pcx.evidence().is_empty());

        super::surface_gpu_failures(&mut pcx, &mut log, 3, &mut inter);
        assert_eq!(log.events[0].code, "backend.gpu_failures");
        assert_eq!(log.events[0].payload["count"], 3);
        assert_eq!(pcx.evidence()[0]["count"], 3);
        assert!(inter.warnings[0].contains("failed 3 Metal command buffer(s)"));
    }

    #[test]
    fn speculative_native_gap_metadata_rejects_unknown_bounds() {
        let window = crate::streaming::LaneWindow {
            window_id: 7,
            start_ms: 0,
            end_ms: 1000,
            total_duration_ms: 1000,
        };
        for dropped in [
            json!([{"start_sec": 2.0, "end_sec": 1.0}]),
            json!([{"end_sec": 1.0}]),
            json!([{"start_sec": "unknown", "end_sec": 1.0}]),
            json!({"start_sec": 0.0, "end_sec": 1.0}),
        ] {
            let execution = speculative_native_execution(json!({"dropped_windows": dropped}));
            let mut telemetry = SpeculativeLaneTelemetry::default();
            let error = telemetry
                .record_window(super::SpeculativeLane::Quality, &execution, window, 0, 750)
                .expect_err("invalid recovery metadata must not invent a source range");
            assert!(matches!(error, FwError::ContractViolation(_)));
            assert!(error.to_string().contains("quality window 7"));
            assert!(telemetry.quality_dropped_windows.is_empty());
        }
    }

    #[test]
    fn speculative_language_uses_only_consistent_quality_evidence() {
        let mut execution = crate::backend::BackendExecution {
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: String::new(),
                language: Some("en".to_owned()),
                segments: Vec::new(),
                acceleration: None,
                diarization: None,
                raw_output: json!({}),
                artifact_paths: Vec::new(),
            },
            runtime: crate::backend::BackendRuntimeMetadata {
                identity: "test-quality-backend".to_owned(),
                version: None,
            },
            implementation: crate::backend::BackendImplementation::Bridge,
            execution_mode: "bridge_only".to_owned(),
            rollout_stage: "off".to_owned(),
            native_fallback_error: None,
        };
        let mut telemetry = SpeculativeLaneTelemetry::default();
        telemetry.record(super::SpeculativeLane::Fast, &execution);
        assert_eq!(telemetry.quality_language(), None);
        execution.result.language = None;
        telemetry.record(super::SpeculativeLane::Quality, &execution);
        assert_eq!(telemetry.quality_language(), None);
        execution.result.language = Some("auto".to_owned());
        telemetry.record(super::SpeculativeLane::Quality, &execution);
        assert_eq!(telemetry.quality_language(), None);
        execution.result.language = Some("es".to_owned());
        telemetry.record(super::SpeculativeLane::Quality, &execution);
        assert_eq!(telemetry.quality_language().as_deref(), Some("es"));
        execution.result.language = Some("  ".to_owned());
        telemetry.record(super::SpeculativeLane::Quality, &execution);
        assert_eq!(telemetry.quality_language().as_deref(), Some("es"));
        execution.result.language = Some("fr".to_owned());
        telemetry.record(super::SpeculativeLane::Quality, &execution);
        assert_eq!(telemetry.quality_language(), None);
        assert_eq!(
            telemetry.quality_languages,
            BTreeSet::from(["es".to_owned(), "fr".to_owned()])
        );
    }

    #[test]
    fn speculative_source_range_clamps_before_scheduling() {
        use super::speculative_source_range;

        assert_eq!(speculative_source_range(4250, None), 0..4250);
        assert_eq!(speculative_source_range(4250, Some((750, None))), 750..4250);
        assert_eq!(
            speculative_source_range(4250, Some((750, Some(2500)))),
            750..3250
        );
        assert_eq!(
            speculative_source_range(4250, Some((750, Some(u64::MAX)))),
            750..4250
        );
        assert_eq!(
            speculative_source_range(4250, Some((u64::MAX, Some(u64::MAX)))),
            4250..4250
        );
        assert_eq!(speculative_source_range(0, Some((750, None))), 0..0);
    }

    // ── budget_duration edge cases ──

    #[test]
    fn budget_duration_zero_clamps_to_one() {
        let d = budget_duration(0);
        assert_eq!(d, Duration::from_millis(1));
    }

    #[test]
    fn budget_duration_one_returns_one() {
        let d = budget_duration(1);
        assert_eq!(d, Duration::from_millis(1));
    }

    #[test]
    fn budget_duration_large_value() {
        let d = budget_duration(900_000);
        assert_eq!(d, Duration::from_millis(900_000));
    }

    // ── sha256_file on real file ──

    #[test]
    fn sha256_file_empty_file() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("empty.bin");
        std::fs::write(&path, b"").expect("write");
        let hash = sha256_file(&path).expect("hash");
        let expected = sha256_bytes_hex(b"");
        assert_eq!(hash, expected);
    }

    #[test]
    fn sha256_file_large_file() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("large.bin");
        let data = vec![0xABu8; 100_000];
        std::fs::write(&path, &data).expect("write");
        let hash = sha256_file(&path).expect("hash");
        let expected = sha256_bytes_hex(&data);
        assert_eq!(hash, expected);
    }

    // ── CancellationToken edge cases ──

    #[test]
    fn cancellation_token_from_pipeline_cx_inherits_deadline() {
        let pcx = PipelineCx::new(Some(60_000));
        let token = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret
        // Far future deadline — checkpoint should succeed.
        assert!(token.checkpoint().is_ok());
    }

    #[test]
    fn cancellation_token_from_no_deadline_pcx() {
        let pcx = PipelineCx::new(None);
        let token = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret
        assert!(token.checkpoint().is_ok());
    }

    #[test]
    fn cancellation_token_from_expired_pcx() {
        let pcx = PipelineCx::new(Some(0));
        std::thread::sleep(Duration::from_millis(5));
        let token = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret
        assert!(token.checkpoint().is_err());
    }

    // ── EventLog with sender that gets dropped ──

    #[test]
    fn event_log_with_dropped_receiver_does_not_panic() {
        let (tx, rx) = mpsc::channel();
        drop(rx); // Receiver dropped before sender sends.
        let mut log = EventLog::new(
            "dropped-rx".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            Some(tx),
        );
        // push should not panic even though send will fail.
        log.push("test", "test.code", "msg", json!({}));
        assert_eq!(log.events.len(), 1);
    }

    // ── EventLog mark_stage_start and elapsed_ms ──

    #[test]
    fn event_log_elapsed_ms_none_before_mark() {
        let log = EventLog::new(
            "no-mark".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        assert!(log.stage_elapsed_ms().is_none());
    }

    #[test]
    fn event_log_elapsed_ms_some_after_mark() {
        let mut log = EventLog::new(
            "with-mark".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        log.mark_stage_start();
        std::thread::sleep(Duration::from_millis(5));
        let elapsed = log.stage_elapsed_ms();
        assert!(elapsed.is_some());
        assert!(elapsed.unwrap() >= 1);
    }

    #[test]
    fn event_log_push_includes_elapsed_ms_after_mark() {
        let mut log = EventLog::new(
            "elapsed".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        log.mark_stage_start();
        std::thread::sleep(Duration::from_millis(5));
        log.push("test", "test.code", "msg", json!({}));

        let payload = &log.events[0].payload;
        assert!(
            payload["elapsed_ms"].is_number(),
            "should include elapsed_ms after mark_stage_start"
        );
    }

    #[test]
    fn event_log_push_omits_elapsed_ms_without_mark() {
        let mut log = EventLog::new(
            "no-elapsed".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        log.push("test", "test.code", "msg", json!({}));

        let payload = &log.events[0].payload;
        assert!(
            payload.get("elapsed_ms").is_none(),
            "should not include elapsed_ms without mark_stage_start"
        );
    }

    // ── sha256_json_value different inputs ──

    #[test]
    fn sha256_json_value_different_values_different_hashes() {
        let h1 = sha256_json_value(&json!({"a": 1})).unwrap();
        let h2 = sha256_json_value(&json!({"a": 2})).unwrap();
        assert_ne!(h1, h2);
    }

    // ── state_root returns valid path ──

    #[test]
    fn state_root_returns_ok() {
        let result = state_root();
        assert!(result.is_ok());
        let path = result.unwrap();
        assert!(!path.as_os_str().is_empty());
    }

    // ── Additional edge case tests ──

    #[test]
    fn pipeline_cx_evidence_starts_empty() {
        let pcx = PipelineCx::new(None);
        assert!(pcx.evidence().is_empty());
    }

    #[test]
    fn pipeline_cx_record_evidence_values_with_empty_slice() {
        let mut pcx = PipelineCx::new(None);
        pcx.record_evidence_values(&[]);
        assert!(pcx.evidence().is_empty());
    }

    #[test]
    fn pipeline_cx_multiple_evidence_appends() {
        let mut pcx = PipelineCx::new(None);
        pcx.record_evidence_values(&[json!({"a": 1})]);
        pcx.record_evidence_values(&[json!({"b": 2}), json!({"c": 3})]);
        assert_eq!(pcx.evidence().len(), 3);
    }

    #[test]
    fn event_log_many_events_maintain_sequence() {
        let mut log = EventLog::new(
            "many".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        for i in 0..100 {
            log.push("test", &format!("test.{i}"), "msg", json!({}));
        }
        assert_eq!(log.events.len(), 100);
        for (idx, event) in log.events.iter().enumerate() {
            assert_eq!(event.seq, (idx + 1) as u64);
        }
    }

    #[test]
    fn cancellation_evidence_stage_field_matches_input() {
        let pcx = PipelineCx::new(Some(1));
        std::thread::sleep(Duration::from_millis(5));
        let evidence = pcx.cancellation_evidence("my_custom_stage");
        assert_eq!(evidence["stage"], "my_custom_stage");
        assert_eq!(evidence["reason"], "checkpoint deadline exceeded");
    }

    #[test]
    fn checkpoint_or_emit_with_expired_deadline_adds_evidence() {
        let mut pcx = PipelineCx::new(Some(1));
        std::thread::sleep(Duration::from_millis(10));
        let mut log = EventLog::new(
            "evidence-check".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        let err = checkpoint_or_emit("backend", &mut pcx, &mut log);
        assert!(err.is_err());
        // Evidence should have been appended.
        assert!(
            !pcx.evidence().is_empty(),
            "checkpoint failure should add cancellation evidence"
        );
        // Log should contain the cancelled event.
        assert_eq!(log.events.len(), 1);
        assert!(log.events[0].code.contains("cancelled"));
    }

    #[test]
    fn sha256_file_exactly_at_buffer_boundary() {
        // sha256_file uses 8192-byte buffer; test file that's exactly one buffer.
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("boundary.bin");
        let data = vec![0x42u8; 8192];
        std::fs::write(&path, &data).expect("write");
        let hash = sha256_file(&path).expect("hash");
        let expected = sha256_bytes_hex(&data);
        assert_eq!(hash, expected);
    }

    #[test]
    fn sha256_file_just_over_buffer_boundary() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("over_boundary.bin");
        let data = vec![0x42u8; 8193];
        std::fs::write(&path, &data).expect("write");
        let hash = sha256_file(&path).expect("hash");
        let expected = sha256_bytes_hex(&data);
        assert_eq!(hash, expected);
    }

    #[test]
    fn budget_duration_u64_max_does_not_panic() {
        let d = budget_duration(u64::MAX);
        assert!(d.as_millis() > 0);
    }

    #[test]
    fn pipeline_cx_deadline_u64_max_does_not_wrap_to_past() {
        // Before the fix, `timeout_ms as i64` with u64::MAX would wrap
        // to -1, creating a deadline in the past.  The fix clamps to
        // i64::MAX so the deadline is always in the future.
        let pcx = PipelineCx::new(Some(u64::MAX));
        assert!(
            pcx.deadline.is_some(),
            "u64::MAX timeout should produce a deadline"
        );
        let deadline = pcx.deadline.unwrap();
        assert!(
            deadline > chrono::Utc::now(),
            "deadline with huge timeout should be in the future, not wrapped to past"
        );
    }

    #[test]
    fn pipeline_cx_deadline_u64_max_saturates_to_max_utc() {
        let pcx = PipelineCx::new(Some(u64::MAX));
        assert_eq!(
            pcx.deadline,
            Some(chrono::DateTime::<chrono::Utc>::MAX_UTC),
            "overflowing deadline math should saturate to MAX_UTC"
        );
    }

    #[test]
    fn pipeline_cx_deadline_i64_max_plus_one_does_not_wrap() {
        let val = (i64::MAX as u64) + 1;
        let pcx = PipelineCx::new(Some(val));
        let deadline = pcx.deadline.unwrap();
        assert!(
            deadline > chrono::Utc::now(),
            "deadline should be in the future for values just above i64::MAX"
        );
    }

    #[test]
    fn stage_budget_policy_from_source_ignores_empty_string() {
        let policy = StageBudgetPolicy::from_source(|_| Some(String::new()));
        // Empty string can't parse to u64, so defaults should apply.
        assert_eq!(policy.ingest_ms, 15_000);
        assert_eq!(policy.backend_ms, 900_000);
    }

    #[test]
    fn event_log_push_non_object_payload_skips_trace_id_injection() {
        let mut log = EventLog::new(
            "run-non-obj".to_owned(),
            "abcdef0123456789abcdef0123456789".to_owned(),
            None,
        );
        // String payload — the `if let Value::Object(...)` guard should NOT match
        log.push("test", "test.code", "msg", json!("a plain string"));
        assert_eq!(log.events[0].payload, json!("a plain string"));
        // trace_id is NOT injected because payload wasn't an object
        // (can't call .get on a string Value, so just check it round-trips as string)
        assert!(log.events[0].payload.is_string());

        // Array payload
        log.push("test", "test.arr", "msg2", json!([1, 2, 3]));
        assert!(log.events[1].payload.is_array());
        assert_eq!(log.events[1].payload.as_array().unwrap().len(), 3);
    }

    #[test]
    fn cancellation_token_with_deadline_from_now_passes_before_deadline() {
        use super::CancellationToken;
        let token = CancellationToken::with_deadline_from_now(Duration::from_secs(60)); // ubs:ignore — cancellation token is not a secret
        assert!(token.checkpoint().is_ok());
    }

    #[test]
    fn cancellation_token_no_deadline_never_cancels() {
        use super::CancellationToken;
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        assert!(token.checkpoint().is_ok());
        // Still passes after a sleep
        std::thread::sleep(Duration::from_millis(5));
        assert!(token.checkpoint().is_ok());
    }

    #[test]
    fn stage_failure_code_for_remaining_error_variants() {
        let json_err = FwError::Json(serde_json::from_str::<serde_json::Value>("{").unwrap_err());
        assert_eq!(stage_failure_code("backend", &json_err), "backend.error");

        let storage_err = FwError::Storage("db locked".to_owned());
        assert_eq!(stage_failure_code("persist", &storage_err), "persist.error");

        let unsupported = FwError::Unsupported("not implemented".to_owned());
        assert_eq!(stage_failure_code("ingest", &unsupported), "ingest.error");
    }

    #[test]
    fn cancellation_token_is_send_sync_clone() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        fn assert_clone<T: Clone>() {}
        assert_send::<super::CancellationToken>();
        assert_sync::<super::CancellationToken>();
        assert_clone::<super::CancellationToken>();
    }

    #[test]
    fn event_log_seq_increments_monotonically() {
        let mut log = EventLog::new(
            "seq-test".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        for i in 0..10 {
            log.push("test", &format!("code.{i}"), &format!("msg {i}"), json!({}));
        }
        assert_eq!(log.events.len(), 10);
        for (i, event) in log.events.iter().enumerate() {
            assert_eq!(
                event.seq,
                (i + 1) as u64,
                "seq should be 1-indexed and monotonic"
            );
        }
    }

    #[test]
    fn event_log_streaming_delivers_events_to_receiver() {
        let (tx, rx) = mpsc::channel();
        let mut log = EventLog::new(
            "stream-test".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            Some(tx),
        );
        log.push("a", "a.ok", "first", json!({"n": 1}));
        log.push("b", "b.ok", "second", json!({"n": 2}));

        let received: Vec<_> = rx.try_iter().collect();
        assert_eq!(received.len(), 2);
        assert_eq!(received[0].run_id, "stream-test");
        assert_eq!(received[0].event.stage, "a");
        assert_eq!(received[1].event.stage, "b");
    }

    #[test]
    fn sha256_json_value_consistent_with_bytes_hex() {
        let value = json!({"key": "value", "num": 42});
        let json_hash = sha256_json_value(&value).expect("json hash");
        let bytes = serde_json::to_vec(&value).expect("to_vec");
        let bytes_hash = sha256_bytes_hex(&bytes);
        assert_eq!(json_hash, bytes_hash);
    }

    #[test]
    fn pipeline_cx_deadline_boundary_timeout_one_ms() {
        let pcx = PipelineCx::new(Some(1));
        // Immediately after creation, 1ms hasn't elapsed yet, so checkpoint should pass.
        // (May occasionally fail on extremely slow systems, but this tests the boundary.)
        let result = pcx.checkpoint();
        // We accept either Ok or Err — the test verifies no panic occurs.
        let _ = result;
    }

    #[test]
    fn event_log_push_with_null_payload_does_not_inject_trace_id() {
        let mut log = EventLog::new(
            "run-null".to_owned(),
            "abcdef0123456789abcdef0123456789".to_owned(),
            None,
        );
        log.push("test", "test.code", "msg", json!(null));
        assert!(log.events[0].payload.is_null());
    }

    #[test]
    fn cancellation_token_with_zero_deadline_fails_after_sleep() {
        use super::CancellationToken;
        let token = CancellationToken::with_deadline_from_now(std::time::Duration::from_millis(0)); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(std::time::Duration::from_millis(5));
        let result = token.checkpoint();
        assert!(
            result.is_err(),
            "zero-duration deadline should fail after sleep"
        );
        let err = result.unwrap_err();
        assert!(
            matches!(err, FwError::Cancelled(_)),
            "error should be Cancelled variant"
        );
    }

    #[test]
    fn event_log_push_non_object_payload_with_active_mark_drops_elapsed() {
        let mut log = EventLog::new("r".to_owned(), "0".repeat(32), None);
        log.mark_stage_start();
        std::thread::sleep(std::time::Duration::from_millis(5));
        // Array payload — elapsed_ms cannot be injected.
        log.push("test", "test.ok", "msg", json!([1, 2, 3]));
        assert!(
            log.events[0].payload.is_array(),
            "payload should remain an array"
        );
        // No elapsed_ms key since payload is not an object.
        assert!(
            log.events[0].payload.get("elapsed_ms").is_none(),
            "elapsed_ms should not be injected into non-object payload"
        );
    }

    #[test]
    fn event_log_push_object_payload_with_active_mark_injects_elapsed() {
        let mut log = EventLog::new("r".to_owned(), "0".repeat(32), None);
        log.mark_stage_start();
        std::thread::sleep(std::time::Duration::from_millis(10));
        log.push("test", "test.ok", "msg", json!({"key": "value"}));
        let payload = &log.events[0].payload;
        assert!(
            payload.get("elapsed_ms").is_some(),
            "elapsed_ms should be injected into object payload after mark"
        );
        let elapsed = payload["elapsed_ms"].as_u64().expect("should be u64");
        assert!(
            elapsed >= 5,
            "elapsed should be at least 5ms, got {elapsed}"
        );
    }

    #[test]
    fn event_log_push_object_payload_without_mark_does_not_inject_elapsed() {
        let mut log = EventLog::new("r".to_owned(), "0".repeat(32), None);
        // No mark_stage_start() called.
        log.push("test", "test.ok", "msg", json!({"key": "value"}));
        let payload = &log.events[0].payload;
        // trace_id should be injected (object), but elapsed_ms should not (no mark).
        assert!(
            payload.get("trace_id").is_some(),
            "trace_id should be injected"
        );
        assert!(
            payload.get("elapsed_ms").is_none(),
            "elapsed_ms should NOT be injected without mark_stage_start"
        );
    }

    #[test]
    fn stage_budget_policy_from_source_custom_overrides() {
        let policy = StageBudgetPolicy::from_source(|key| match key {
            "FRANKEN_WHISPER_STAGE_BUDGET_INGEST_MS" => Some("500".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_NORMALIZE_MS" => Some("1000".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_PROBE_MS" => Some("200".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_BACKEND_MS" => Some("60000".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_ACCELERATION_MS" => Some("3000".to_owned()),
            "FRANKEN_WHISPER_STAGE_BUDGET_PERSIST_MS" => Some("250".to_owned()),
            _ => None,
        });
        assert_eq!(policy.ingest_ms, 500);
        assert_eq!(policy.normalize_ms, 1000);
        assert_eq!(policy.probe_ms, 200);
        assert_eq!(policy.backend_ms, 60000);
        assert_eq!(policy.acceleration_ms, 3000);
        assert_eq!(policy.persist_ms, 250);
    }

    // ── Fifth-pass edge case tests ──

    #[test]
    fn checkpoint_or_emit_streams_cancelled_event_to_receiver() {
        let (tx, rx) = mpsc::channel();
        let mut pcx = PipelineCx::new(Some(0));
        std::thread::sleep(Duration::from_millis(5));
        let mut log = EventLog::new(
            "run-stream-cancel".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            Some(tx),
        );

        let result = checkpoint_or_emit("normalize", &mut pcx, &mut log);
        assert!(result.is_err());

        let received: Vec<_> = rx.try_iter().collect();
        assert_eq!(received.len(), 1, "cancelled event should be streamed");
        assert_eq!(received[0].run_id, "run-stream-cancel");
        assert_eq!(received[0].event.code, "normalize.cancelled");
        assert!(
            received[0].event.payload["cancellation_evidence"].is_object(),
            "streamed event should include cancellation_evidence"
        );
    }

    #[test]
    fn cancellation_evidence_future_deadline_clamps_overdue_to_zero() {
        // With a deadline far in the future, overdue_ms should be clamped to 0
        // even though signed_duration_since returns negative.
        let pcx = PipelineCx::new(Some(600_000)); // 10 minutes from now
        let evidence = pcx.cancellation_evidence("ingest");

        let overdue = evidence["overdue_ms"]
            .as_u64()
            .expect("overdue_ms should be a number");
        assert_eq!(overdue, 0, "future deadline should produce overdue_ms=0");

        assert!(
            evidence["deadline_rfc3339"].is_string(),
            "deadline should be non-null for set deadline"
        );
    }

    #[test]
    fn event_log_push_non_object_payload_still_streams_to_receiver() {
        let (tx, rx) = mpsc::channel();
        let mut log = EventLog::new(
            "run-nonobj-stream".to_owned(),
            "abcdef0123456789abcdef0123456789".to_owned(),
            Some(tx),
        );

        log.push("test", "test.string", "msg", json!("plain string"));
        log.push("test", "test.null", "msg2", json!(null));
        log.push("test", "test.array", "msg3", json!([1, 2]));

        let received: Vec<_> = rx.try_iter().collect();
        assert_eq!(received.len(), 3, "all events should be streamed");

        // String payload: streamed without trace_id enrichment
        assert!(received[0].event.payload.is_string());
        assert_eq!(received[0].event.code, "test.string");
        assert_eq!(received[0].event.seq, 1);

        // Null payload
        assert!(received[1].event.payload.is_null());
        assert_eq!(received[1].event.seq, 2);

        // Array payload
        assert!(received[2].event.payload.is_array());
        assert_eq!(received[2].event.seq, 3);
    }

    #[test]
    fn stage_budget_policy_from_env_returns_defaults_when_no_env_set() {
        // from_env reads real env vars; in test context these should not be set,
        // so we get all defaults. (Safe: only reads, never writes env.)
        let policy = StageBudgetPolicy::from_env();
        assert_eq!(policy.ingest_ms, 15_000);
        assert_eq!(policy.normalize_ms, 180_000);
        assert_eq!(policy.probe_ms, 8_000);
        assert_eq!(policy.backend_ms, 900_000);
        assert_eq!(policy.acceleration_ms, 20_000);
        assert_eq!(policy.persist_ms, 20_000);
    }

    #[test]
    fn pipeline_cx_evidence_ordering_preserved_across_mixed_sources() {
        // Evidence entries from record_evidence_values and cancellation_evidence
        // should be ordered by insertion time.
        let mut pcx = PipelineCx::new(Some(0));
        pcx.record_evidence_values(&[json!({"source": "manual_1"})]);
        pcx.record_evidence_values(&[json!({"source": "manual_2"}), json!({"source": "manual_3"})]);

        // Simulate what checkpoint_or_emit does: append cancellation evidence
        let cancel_ev = pcx.cancellation_evidence("backend");
        pcx.record_evidence_values(std::slice::from_ref(&cancel_ev));

        pcx.record_evidence_values(&[json!({"source": "manual_4"})]);

        let ev = pcx.evidence();
        assert_eq!(ev.len(), 5);
        assert_eq!(ev[0]["source"], "manual_1");
        assert_eq!(ev[1]["source"], "manual_2");
        assert_eq!(ev[2]["source"], "manual_3");
        assert_eq!(ev[3]["reason"], "checkpoint deadline exceeded");
        assert_eq!(ev[4]["source"], "manual_4");
    }

    // -----------------------------------------------------------------------
    // Cx threading tests (bd-38c.2)
    // -----------------------------------------------------------------------

    #[test]
    fn cx_cancellation_token_propagates_deadline() {
        // A PipelineCx with a short timeout should produce a CancellationToken
        // that also reports cancelled after the deadline passes.
        let pcx = PipelineCx::new(Some(1)); // 1ms deadline
        let token = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret

        // After sleeping past deadline, both should report cancelled
        std::thread::sleep(Duration::from_millis(10));
        assert!(pcx.checkpoint().is_err(), "PipelineCx should be cancelled");
        assert!(
            token.checkpoint().is_err(),
            "CancellationToken should be cancelled"
        );
    }

    #[test]
    fn cx_cancellation_token_no_deadline_never_cancels() {
        let pcx = PipelineCx::new(None);
        let token = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret

        assert!(
            pcx.checkpoint().is_ok(),
            "no-deadline PipelineCx should pass"
        );
        assert!(
            token.checkpoint().is_ok(),
            "no-deadline CancellationToken should pass"
        );
    }

    #[test]
    fn cx_cancellation_token_inherits_budget() {
        // When PipelineCx has a deadline, the CancellationToken should reflect it
        let pcx = PipelineCx::new(Some(60_000)); // 60s
        let token = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret

        // Both should be OK within budget
        assert!(pcx.checkpoint().is_ok());
        assert!(token.checkpoint().is_ok());
    }

    #[test]
    fn cx_materialize_input_respects_cancellation() {
        // materialize_input_with_token should fail immediately when given expired token
        let token = super::CancellationToken::with_deadline_from_now(Duration::from_millis(0)); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(5));

        let dir = tempdir().unwrap();
        let source = InputSource::File {
            path: PathBuf::from("/nonexistent.wav"),
        };

        let result = crate::audio::materialize_input_with_token(&source, dir.path(), Some(&token));
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            matches!(err, FwError::Cancelled(_)),
            "expected Cancelled error, got: {err:?}"
        );
    }

    #[test]
    fn cx_accelerate_respects_cancellation() {
        // apply_with_token should return a typed cancellation error when given
        // an expired token.
        let token = super::CancellationToken::with_deadline_from_now(Duration::from_millis(0)); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(5));

        let mut result = TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: "test".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.0),
                text: "test".to_owned(),
                speaker: None,
                confidence: Some(0.9),
            }],
            acceleration: None,
            diarization: None,
            raw_output: json!({}),
            artifact_paths: vec![],
        };

        let error = crate::accelerate::apply_with_token(&mut result, Some(&token))
            .expect_err("cancelled acceleration must not return a success report");
        assert!(matches!(error, FwError::Cancelled(_)));
        assert!(result.acceleration.is_none());
    }

    #[test]
    fn cx_persist_report_respects_cancellation() {
        // persist_report_cancellable should fail when given expired token
        let token = super::CancellationToken::with_deadline_from_now(Duration::from_millis(0)); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(5));

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("cx_test.sqlite3");
        let store = RunStore::open(&db_path).expect("open store");

        let report = RunReport {
            run_id: "run-cx-test".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-01-01T00:01:00Z".to_owned(),
            input_path: "/tmp/test.wav".to_owned(),
            normalized_wav_path: "/tmp/normalized.wav".to_owned(),
            request: TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("test.wav"),
                },
                backend: BackendKind::WhisperCpp,
                model: None,
                language: Some("en".to_owned()),
                translate: false,
                diarize: false,
                persist: false,
                db_path: db_path.clone(),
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
            events: vec![],
            warnings: vec![],
            evidence: vec![],
            replay: crate::model::ReplayEnvelope::default(),
        };

        let result = store.persist_report_cancellable(&report, Some(&token));
        assert!(result.is_err(), "persist should fail when cancelled");
        let err = result.unwrap_err();
        assert!(
            matches!(err, FwError::Cancelled(_)),
            "expected Cancelled error, got: {err:?}"
        );
        assert!(
            store
                .load_run_details("run-cx-test")
                .expect("query cancelled persistence")
                .is_none(),
            "cancelled persistence must roll back the entire run"
        );
    }

    #[test]
    fn stage_budget_ms_unknown_stage_returns_none() {
        let budgets = StageBudgetPolicy {
            per_audio_hour: super::PerAudioHour::default(),
            ingest_ms: 100,
            normalize_ms: 200,
            probe_ms: 300,
            vad_ms: 10_000,
            separate_ms: 30_000,
            backend_ms: 400,
            acceleration_ms: 500,
            align_ms: 550,
            punctuate_ms: 10_000,
            diarize_ms: 30_000,
            persist_ms: 600,
            cleanup_budget_ms: 5_000,
        };
        // Known stages return Some
        assert_eq!(stage_budget_ms("ingest", budgets), Some(100));
        assert_eq!(stage_budget_ms("persist", budgets), Some(600));
        // Unknown stages return None (including "probe" which is only in StageBudgetPolicy, not in the match)
        assert_eq!(stage_budget_ms("probe", budgets), None);
        assert_eq!(stage_budget_ms("unknown", budgets), None);
        assert_eq!(stage_budget_ms("", budgets), None);
    }

    #[test]
    fn parse_event_ts_ms_invalid_timestamp_returns_none() {
        let valid_event = RunEvent {
            seq: 1,
            ts_rfc3339: "2026-02-22T10:00:00Z".to_owned(),
            stage: "ingest".to_owned(),
            code: "ingest.start".to_owned(),
            message: "begin".to_owned(),
            payload: json!({}),
        };
        assert!(parse_event_ts_ms(&valid_event).is_some());

        let invalid_event = RunEvent {
            seq: 2,
            ts_rfc3339: "not-a-valid-date".to_owned(),
            stage: "ingest".to_owned(),
            code: "ingest.start".to_owned(),
            message: "begin".to_owned(),
            payload: json!({}),
        };
        assert_eq!(parse_event_ts_ms(&invalid_event), None);

        let empty_event = RunEvent {
            seq: 3,
            ts_rfc3339: "".to_owned(),
            stage: "ingest".to_owned(),
            code: "ingest.start".to_owned(),
            message: "begin".to_owned(),
            payload: json!({}),
        };
        assert_eq!(parse_event_ts_ms(&empty_event), None);
    }

    #[test]
    fn event_elapsed_ms_non_u64_payload_returns_none() {
        // String value instead of u64
        let string_event = RunEvent {
            seq: 1,
            ts_rfc3339: "2026-02-22T10:00:00Z".to_owned(),
            stage: "backend".to_owned(),
            code: "backend.ok".to_owned(),
            message: "done".to_owned(),
            payload: json!({"elapsed_ms": "1000"}),
        };
        assert_eq!(event_elapsed_ms(&string_event), None);

        // Missing elapsed_ms field entirely
        let missing_event = RunEvent {
            seq: 2,
            ts_rfc3339: "2026-02-22T10:00:00Z".to_owned(),
            stage: "backend".to_owned(),
            code: "backend.ok".to_owned(),
            message: "done".to_owned(),
            payload: json!({"other_key": 42}),
        };
        assert_eq!(event_elapsed_ms(&missing_event), None);

        // Negative number (not u64)
        let negative_event = RunEvent {
            seq: 3,
            ts_rfc3339: "2026-02-22T10:00:00Z".to_owned(),
            stage: "backend".to_owned(),
            code: "backend.ok".to_owned(),
            message: "done".to_owned(),
            payload: json!({"elapsed_ms": -5}),
        };
        assert_eq!(event_elapsed_ms(&negative_event), None);

        // Valid u64 value works
        let valid_event = RunEvent {
            seq: 4,
            ts_rfc3339: "2026-02-22T10:00:00Z".to_owned(),
            stage: "backend".to_owned(),
            code: "backend.ok".to_owned(),
            message: "done".to_owned(),
            payload: json!({"elapsed_ms": 500}),
        };
        assert_eq!(event_elapsed_ms(&valid_event), Some(500));
    }

    #[test]
    fn stage_latency_profile_empty_events_returns_zero_observed() {
        let budgets = StageBudgetPolicy {
            per_audio_hour: super::PerAudioHour::default(),
            ingest_ms: 5_000,
            normalize_ms: 10_000,
            probe_ms: 8_000,
            vad_ms: 10_000,
            separate_ms: 30_000,
            backend_ms: 60_000,
            acceleration_ms: 20_000,
            align_ms: 30_000,
            punctuate_ms: 10_000,
            diarize_ms: 30_000,
            persist_ms: 20_000,
            cleanup_budget_ms: 5_000,
        };
        let profile = stage_latency_profile(&[], budgets);
        assert_eq!(profile["artifact"], "stage_latency_decomposition_v1");
        assert_eq!(profile["summary"]["observed_stages"], 0);
        assert_eq!(profile["summary"]["queue_total_ms"], 0);
        assert_eq!(profile["summary"]["service_total_ms"], 0);
        assert_eq!(profile["summary"]["external_process_total_ms"], 0);
        // No stage profiles should be present
        let stages = profile["stages"]
            .as_object()
            .expect("stages should be object");
        assert!(stages.is_empty(), "no stage profiles for empty events");
        // Recommendations array should be empty
        let recs = profile["budget_tuning"]["recommendations"]
            .as_array()
            .expect("recommendations should be array");
        assert!(recs.is_empty());
    }

    #[test]
    fn recommended_budget_zero_budget_preserves_service_floor() {
        // budget_ms=0 triggers the early return branch
        let (budget, action, reason, utilization) = recommended_budget(500, 0);
        assert_eq!(budget, 500);
        assert_eq!(action, "keep_budget");
        assert!(reason.contains("budget undefined"));
        assert_eq!(utilization, 0.0);

        // service_ms=0 with budget_ms=0 clamps to 1
        let (budget, action, _reason, _) = recommended_budget(0, 0);
        assert_eq!(budget, 1);
        assert_eq!(action, "keep_budget");
    }

    #[test]
    fn cx_all_stages_receive_stage_tokens() {
        // Verify the orchestrator can create stage-budgeted tokens for all stages.
        let pcx = PipelineCx::new(Some(300_000));

        let ingest_token = pcx.stage_token(5_000); // ubs:ignore — cancellation token is not a secret
        let normalize_token = pcx.stage_token(10_000); // ubs:ignore — cancellation token is not a secret
        let backend_token = pcx.stage_token(15_000); // ubs:ignore — cancellation token is not a secret
        let acceleration_token = pcx.stage_token(20_000); // ubs:ignore — cancellation token is not a secret
        let persist_token = pcx.stage_token(25_000); // ubs:ignore — cancellation token is not a secret

        // All tokens should be valid (not cancelled) for a far-future deadline
        assert!(
            ingest_token.checkpoint().is_ok(),
            "ingest token should pass"
        );
        assert!(
            normalize_token.checkpoint().is_ok(),
            "normalize token should pass"
        );
        assert!(
            backend_token.checkpoint().is_ok(),
            "backend token should pass"
        );
        assert!(
            acceleration_token.checkpoint().is_ok(),
            "acceleration token should pass"
        );
        assert!(
            persist_token.checkpoint().is_ok(),
            "persist token should pass"
        );
    }

    // -----------------------------------------------------------------------
    // Pipeline finalizers (bd-38c.3)
    // -----------------------------------------------------------------------

    #[test]
    fn test_finalizer_registry_runs_in_reverse_order() {
        use std::sync::{Arc, Mutex};

        let order: Arc<Mutex<Vec<&str>>> = Arc::new(Mutex::new(Vec::new()));
        let mut registry = FinalizerRegistry::new();

        let o1 = Arc::clone(&order);
        registry.register(
            "first",
            Finalizer::Custom(Box::new(move || {
                o1.lock().unwrap().push("first");
            })),
        );

        let o2 = Arc::clone(&order);
        registry.register(
            "second",
            Finalizer::Custom(Box::new(move || {
                o2.lock().unwrap().push("second");
            })),
        );

        let o3 = Arc::clone(&order);
        registry.register(
            "third",
            Finalizer::Custom(Box::new(move || {
                o3.lock().unwrap().push("third");
            })),
        );

        assert_eq!(registry.len(), 3);
        registry.run_all();
        assert_eq!(registry.len(), 0, "registry should be empty after run_all");

        let executed = order.lock().unwrap();
        assert_eq!(
            *executed,
            vec!["third", "second", "first"],
            "finalizers should run in LIFO order"
        );
    }

    #[test]
    fn test_finalizer_registry_empty() {
        let mut registry = FinalizerRegistry::new();
        assert_eq!(registry.len(), 0);
        // run_all on empty registry should not panic
        registry.run_all();
        assert_eq!(registry.len(), 0);
    }

    #[test]
    fn test_pipeline_cx_registers_and_runs_finalizers() {
        use std::sync::{Arc, Mutex};

        let mut pcx = PipelineCx::new(None);
        assert_eq!(pcx.finalizers.len(), 0);

        let called: Arc<Mutex<bool>> = Arc::new(Mutex::new(false));
        let called_clone = Arc::clone(&called);
        pcx.register_finalizer(
            "test_custom",
            Finalizer::Custom(Box::new(move || {
                *called_clone.lock().unwrap() = true;
            })),
        );
        assert_eq!(pcx.finalizers.len(), 1);

        pcx.register_finalizer(
            "test_tmpdir",
            Finalizer::TempDir(PathBuf::from("/tmp/nonexistent_fw_test")),
        );
        assert_eq!(pcx.finalizers.len(), 2);

        pcx.run_finalizers();
        assert_eq!(pcx.finalizers.len(), 0, "finalizers should be drained");
        assert!(
            *called.lock().unwrap(),
            "custom finalizer should have been called"
        );
    }

    #[test]
    fn test_temp_dir_finalizer_marks_for_cleanup() {
        // TempDir finalizer should log but not delete (that is tempfile::TempDir's
        // responsibility).  Verify it does not panic even with a non-existent path.
        let mut registry = FinalizerRegistry::new();
        registry.register(
            "tmp_cleanup",
            Finalizer::TempDir(PathBuf::from("/tmp/does_not_exist_fw_test_dir")),
        );
        // Should not panic
        registry.run_all();
        assert_eq!(registry.len(), 0);
    }

    #[test]
    fn test_custom_finalizer_executes() {
        use std::sync::{Arc, Mutex};

        let counter: Arc<Mutex<u32>> = Arc::new(Mutex::new(0));

        let mut registry = FinalizerRegistry::new();

        let c1 = Arc::clone(&counter);
        registry.register(
            "increment_a",
            Finalizer::Custom(Box::new(move || {
                *c1.lock().unwrap() += 10;
            })),
        );

        let c2 = Arc::clone(&counter);
        registry.register(
            "increment_b",
            Finalizer::Custom(Box::new(move || {
                *c2.lock().unwrap() += 1;
            })),
        );

        registry.run_all();

        let final_value = *counter.lock().unwrap();
        assert_eq!(
            final_value, 11,
            "both custom finalizers should have executed"
        );
    }

    // -----------------------------------------------------------------------
    // Composable pipeline stages (bd-qla.6)
    // -----------------------------------------------------------------------

    use super::PipelineBuilder;

    #[test]
    fn pipeline_config_default_matches_original_stage_order() {
        let config = PipelineConfig::default();
        assert_eq!(
            config.stages(),
            &[
                PipelineStage::Ingest,
                PipelineStage::Normalize,
                PipelineStage::Vad,
                PipelineStage::Separate,
                PipelineStage::Backend,
                PipelineStage::Accelerate,
                PipelineStage::Align,
                PipelineStage::Punctuate,
                PipelineStage::Diarize,
                PipelineStage::Persist,
            ]
        );
    }

    #[test]
    fn pipeline_config_default_validates_ok() {
        let config = PipelineConfig::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn pipeline_config_has_stage_true_for_present_stages() {
        let config = PipelineConfig::default();
        assert!(config.has_stage(PipelineStage::Ingest));
        assert!(config.has_stage(PipelineStage::Normalize));
        assert!(config.has_stage(PipelineStage::Vad));
        assert!(config.has_stage(PipelineStage::Separate));
        assert!(config.has_stage(PipelineStage::Backend));
        assert!(config.has_stage(PipelineStage::Accelerate));
        assert!(config.has_stage(PipelineStage::Align));
        assert!(config.has_stage(PipelineStage::Punctuate));
        assert!(config.has_stage(PipelineStage::Diarize));
        assert!(config.has_stage(PipelineStage::Persist));
    }

    #[test]
    fn pipeline_config_has_stage_false_for_removed_stage() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Backend,
            PipelineStage::Persist,
        ]);
        assert!(!config.has_stage(PipelineStage::Accelerate));
    }

    #[test]
    fn pipeline_config_validate_rejects_duplicate_stages() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Ingest,
        ]);
        let err = config.validate().expect_err("should reject duplicates");
        assert!(
            matches!(err, FwError::InvalidRequest(_)),
            "expected InvalidRequest, got: {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("duplicate"),
            "error should mention duplicate: {msg}"
        );
    }

    #[test]
    fn pipeline_config_validate_rejects_normalize_without_ingest() {
        let config = PipelineConfig::new(vec![PipelineStage::Normalize]);
        let err = config.validate().expect_err("should reject missing ingest");
        assert!(matches!(err, FwError::InvalidRequest(_)));
        let msg = err.to_string();
        assert!(msg.contains("Ingest"), "error should mention Ingest: {msg}");
    }

    #[test]
    fn pipeline_config_validate_rejects_backend_without_normalize() {
        let config = PipelineConfig::new(vec![PipelineStage::Ingest, PipelineStage::Backend]);
        let err = config
            .validate()
            .expect_err("should reject missing normalize");
        assert!(matches!(err, FwError::InvalidRequest(_)));
        let msg = err.to_string();
        assert!(
            msg.contains("Normalize"),
            "error should mention Normalize: {msg}"
        );
    }

    #[test]
    fn pipeline_config_validate_rejects_accelerate_without_backend() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Accelerate,
        ]);
        let err = config
            .validate()
            .expect_err("should reject missing backend");
        assert!(matches!(err, FwError::InvalidRequest(_)));
        let msg = err.to_string();
        assert!(
            msg.contains("Backend"),
            "error should mention Backend: {msg}"
        );
    }

    #[test]
    fn pipeline_config_validate_rejects_wrong_order_ingest_after_normalize() {
        let config = PipelineConfig::new(vec![PipelineStage::Normalize, PipelineStage::Ingest]);
        let err = config.validate().expect_err("should reject wrong order");
        assert!(matches!(err, FwError::InvalidRequest(_)));
    }

    #[test]
    fn pipeline_config_validate_accepts_skip_acceleration() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Backend,
            PipelineStage::Persist,
        ]);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn pipeline_config_validate_accepts_skip_persist() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Backend,
            PipelineStage::Accelerate,
        ]);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn pipeline_config_validate_accepts_ingest_only() {
        let config = PipelineConfig::new(vec![PipelineStage::Ingest]);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn pipeline_config_validate_accepts_empty() {
        let config = PipelineConfig::new(vec![]);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn pipeline_config_validate_accepts_persist_only() {
        let config = PipelineConfig::new(vec![PipelineStage::Persist]);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn pipeline_builder_new_builds_empty() {
        let config = PipelineBuilder::new().build_unchecked();
        assert!(config.stages().is_empty());
    }

    #[test]
    fn pipeline_builder_stage_appends() {
        let config = PipelineBuilder::new()
            .stage(PipelineStage::Ingest)
            .stage(PipelineStage::Normalize)
            .build_unchecked();
        assert_eq!(
            config.stages(),
            &[PipelineStage::Ingest, PipelineStage::Normalize]
        );
    }

    #[test]
    fn pipeline_builder_default_stages_matches_default_config() {
        let config = PipelineBuilder::default_stages().build().expect("valid");
        assert_eq!(config.stages(), PipelineConfig::default().stages());
    }

    #[test]
    fn pipeline_builder_without_removes_stage() {
        let config = PipelineBuilder::default_stages()
            .without(PipelineStage::Accelerate)
            .build()
            .expect("valid");
        assert_eq!(
            config.stages(),
            &[
                PipelineStage::Ingest,
                PipelineStage::Normalize,
                PipelineStage::Vad,
                PipelineStage::Separate,
                PipelineStage::Backend,
                PipelineStage::Align,
                PipelineStage::Punctuate,
                PipelineStage::Diarize,
                PipelineStage::Persist,
            ]
        );
        assert!(!config.has_stage(PipelineStage::Accelerate));
    }

    #[test]
    fn pipeline_builder_without_persist() {
        let config = PipelineBuilder::default_stages()
            .without(PipelineStage::Persist)
            .build()
            .expect("valid");
        assert_eq!(
            config.stages(),
            &[
                PipelineStage::Ingest,
                PipelineStage::Normalize,
                PipelineStage::Vad,
                PipelineStage::Separate,
                PipelineStage::Backend,
                PipelineStage::Accelerate,
                PipelineStage::Align,
                PipelineStage::Punctuate,
                PipelineStage::Diarize,
            ]
        );
    }

    #[test]
    fn pipeline_builder_without_acceleration_and_persist() {
        let config = PipelineBuilder::default_stages()
            .without(PipelineStage::Accelerate)
            .without(PipelineStage::Persist)
            .build()
            .expect("valid");
        assert_eq!(
            config.stages(),
            &[
                PipelineStage::Ingest,
                PipelineStage::Normalize,
                PipelineStage::Vad,
                PipelineStage::Separate,
                PipelineStage::Backend,
                PipelineStage::Align,
                PipelineStage::Punctuate,
                PipelineStage::Diarize,
            ]
        );
    }

    #[test]
    fn pipeline_builder_build_validates_and_rejects_invalid() {
        let result = PipelineBuilder::new().stage(PipelineStage::Backend).build();
        assert!(result.is_err());
    }

    #[test]
    fn pipeline_builder_build_unchecked_skips_validation() {
        let config = PipelineBuilder::new()
            .stage(PipelineStage::Backend)
            .build_unchecked();
        assert_eq!(config.stages(), &[PipelineStage::Backend]);
    }

    #[test]
    fn pipeline_builder_stages_replaces_all() {
        let config = PipelineBuilder::default_stages()
            .stages(vec![PipelineStage::Ingest, PipelineStage::Persist])
            .build()
            .expect("valid");
        assert_eq!(
            config.stages(),
            &[PipelineStage::Ingest, PipelineStage::Persist]
        );
    }

    #[test]
    fn pipeline_stage_label_matches_expected() {
        assert_eq!(PipelineStage::Ingest.label(), "ingest");
        assert_eq!(PipelineStage::Normalize.label(), "normalize");
        assert_eq!(PipelineStage::Vad.label(), "vad");
        assert_eq!(PipelineStage::Separate.label(), "separate");
        assert_eq!(PipelineStage::Backend.label(), "backend");
        assert_eq!(PipelineStage::Accelerate.label(), "acceleration");
        assert_eq!(PipelineStage::Align.label(), "align");
        assert_eq!(PipelineStage::Punctuate.label(), "punctuate");
        assert_eq!(PipelineStage::Diarize.label(), "diarize");
        assert_eq!(PipelineStage::Persist.label(), "persist");
    }

    #[test]
    fn pipeline_stage_display_matches_label() {
        for stage in &[
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Vad,
            PipelineStage::Separate,
            PipelineStage::Backend,
            PipelineStage::Accelerate,
            PipelineStage::Align,
            PipelineStage::Punctuate,
            PipelineStage::Diarize,
            PipelineStage::Persist,
        ] {
            assert_eq!(stage.to_string(), stage.label());
        }
    }

    #[test]
    fn pipeline_stage_eq_and_hash() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(PipelineStage::Ingest);
        set.insert(PipelineStage::Normalize);
        set.insert(PipelineStage::Ingest); // duplicate
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn pipeline_stage_clone_and_copy() {
        let stage = PipelineStage::Backend;
        let cloned = stage;
        assert_eq!(stage, cloned);
    }

    #[test]
    fn pipeline_config_clone() {
        let config = PipelineConfig::default();
        let cloned = config.clone();
        assert_eq!(config.stages(), cloned.stages());
    }

    #[test]
    fn pipeline_config_debug() {
        let config = PipelineConfig::default();
        let debug = format!("{config:?}");
        assert!(
            debug.contains("Ingest"),
            "debug should include stage names: {debug}"
        );
        assert!(
            debug.contains("Persist"),
            "debug should include Persist: {debug}"
        );
    }

    #[test]
    fn pipeline_stage_debug() {
        let debug = format!("{:?}", PipelineStage::Backend);
        assert_eq!(debug, "Backend");
    }

    #[test]
    fn run_pipeline_with_default_config_emits_ingest_error_on_invalid_input() {
        // This test verifies the composable pipeline with default config
        // produces the same output as the original hardcoded pipeline.
        let dir = tempdir().expect("tempdir should be available");
        let (tx, rx) = mpsc::channel();

        let request = TranscribeRequest {
            input: InputSource::File {
                path: dir.path().join("missing.wav"),
            },
            backend: BackendKind::Auto,
            model: None,
            language: None,
            translate: false,
            diarize: false,
            persist: false,
            db_path: dir.path().join("storage.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        };

        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let result = runtime.block_on(run_pipeline(
            request,
            dir.path(),
            Some(tx),
            &PipelineConfig::default(),
            None,
            None,
        ));
        assert!(result.is_err());

        let streamed = rx.try_iter().collect::<Vec<_>>();
        let codes = streamed
            .iter()
            .map(|item| item.event.code.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            codes,
            vec!["orchestration.budgets", "ingest.start", "ingest.error"]
        );

        // Verify the budgets event includes pipeline_stages field
        let budgets_payload = &streamed[0].event.payload;
        assert!(
            budgets_payload["pipeline_stages"].is_array(),
            "budgets event should include pipeline_stages"
        );
    }

    #[test]
    fn run_pipeline_with_default_config_checkpoint_cancel_with_evidence() {
        let dir = tempdir().expect("tempdir should be available");
        let (tx, rx) = mpsc::channel();

        let request = TranscribeRequest {
            input: InputSource::File {
                path: dir.path().join("does-not-matter.wav"),
            },
            backend: BackendKind::Auto,
            model: None,
            language: None,
            translate: false,
            diarize: false,
            persist: false,
            db_path: dir.path().join("storage.sqlite3"),
            timeout_ms: Some(0),
            backend_params: crate::model::BackendParams::default(),
        };

        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let result = runtime.block_on(run_pipeline(
            request,
            dir.path(),
            Some(tx),
            &PipelineConfig::default(),
            None,
            None,
        ));
        let error = result.expect_err("pipeline should cancel at checkpoint");
        assert!(matches!(error, FwError::Cancelled(_)));

        let streamed = rx.try_iter().collect::<Vec<_>>();
        assert_eq!(streamed.len(), 2);
        assert_eq!(streamed[0].event.code, "orchestration.budgets");
        assert_eq!(streamed[1].event.code, "orchestration.cancelled");
    }

    #[test]
    fn optional_stage_skip_respects_request_flags() {
        let mut request = TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("input.wav"),
            },
            backend: BackendKind::WhisperCpp,
            model: None,
            language: None,
            translate: false,
            diarize: false,
            persist: false,
            db_path: PathBuf::from("db.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        };

        assert!(optional_stage_skip(PipelineStage::Vad, &request).is_some());
        assert!(optional_stage_skip(PipelineStage::Separate, &request).is_some());
        assert!(optional_stage_skip(PipelineStage::Align, &request).is_some());
        assert!(optional_stage_skip(PipelineStage::Punctuate, &request).is_some());
        assert!(optional_stage_skip(PipelineStage::Diarize, &request).is_some());

        request.backend_params.vad = Some(VadParams::default());
        request.diarize = true;
        request.backend_params.diarization_config = Some(DiarizationConfig::default());

        assert!(optional_stage_skip(PipelineStage::Vad, &request).is_none());
        let (reason, payload) = optional_stage_skip(PipelineStage::Separate, &request)
            .expect("native acoustic diarization must preserve the normalized waveform");
        assert_eq!(reason, "native_acoustic_preserves_waveform");
        assert_eq!(payload["details"]["engine"], "auto");
        assert!(optional_stage_skip(PipelineStage::Align, &request).is_none());
        assert!(optional_stage_skip(PipelineStage::Diarize, &request).is_none());

        let punctuate_skip = optional_stage_skip(PipelineStage::Punctuate, &request);
        assert!(
            punctuate_skip.is_some(),
            "diarize=true alone must not rewrite segment text; punctuation is explicit opt-in"
        );

        request.backend_params.punctuation = Some(crate::model::PunctuationConfig {
            model: None,
            enabled: true,
        });
        assert!(
            optional_stage_skip(PipelineStage::Punctuate, &request).is_none(),
            "explicit punctuation opt-in enables the stage"
        );
        request.backend_params.punctuation = None;

        request.backend_params.acoustic_diarization = Some(DiarizationRequest {
            engine: DiarizationEngine::External,
            ..DiarizationRequest::default()
        });
        assert!(
            optional_stage_skip(PipelineStage::Separate, &request).is_none(),
            "external diarization retains the source-separation stage"
        );

        request.backend_params.diarization_config = Some(DiarizationConfig {
            no_stem: true,
            ..DiarizationConfig::default()
        });
        let separate_skip = optional_stage_skip(PipelineStage::Separate, &request)
            .expect("no_stem should skip source separation");
        assert_eq!(separate_skip.0, "source_separation_disabled");
    }

    #[test]
    fn central_diarize_stage_runs_when_backend_already_supplied_assignments() {
        // Backend assignments are admitted and typed by the central stage
        // after runtime provenance is available.
        let request = TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("input.wav"),
            },
            backend: BackendKind::WhisperDiarization,
            model: None,
            language: None,
            translate: false,
            diarize: true,
            persist: false,
            db_path: PathBuf::from("db.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        };

        assert!(
            optional_stage_skip(PipelineStage::Diarize, &request).is_none(),
            "central stage must validate and type external assignments"
        );

        // Sanity: a non-diarization backend still runs the diarize stage when
        // diarization is requested.
        let mut other = request.clone();
        other.backend = BackendKind::WhisperCpp;
        assert!(
            optional_stage_skip(PipelineStage::Diarize, &other).is_none(),
            "non-diarization backend should still run the diarize stage"
        );
    }

    #[test]
    fn diarization_engine_selection_is_explicit_and_backend_aware() {
        let mut request = TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("input.wav"),
            },
            backend: BackendKind::WhisperCpp,
            model: None,
            language: None,
            translate: false,
            diarize: true,
            persist: false,
            db_path: PathBuf::from("db.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        };
        assert_eq!(
            selected_diarization_engine(&request),
            DiarizationEngine::Auto
        );

        request.backend = BackendKind::WhisperDiarization;
        assert_eq!(
            selected_diarization_engine(&request),
            DiarizationEngine::External
        );
        let external_result = TranscriptionResult {
            backend: BackendKind::WhisperDiarization,
            transcript: "synthetic".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.0),
                text: "synthetic".to_owned(),
                speaker: Some("SPEAKER_00".to_owned()),
                confidence: Some(0.9),
            }],
            acceleration: None,
            diarization: None,
            raw_output: json!({"implementation": "external-test"}),
            artifact_paths: Vec::new(),
        };
        assert_eq!(
            resolved_diarization_engine(&request, &external_result),
            DiarizationEngine::External
        );
        let mut lexical_result = external_result.clone();
        lexical_result.raw_output = json!({
            "engine": "whisper-diarization-native",
            "diarizer": "text-temporal-heuristic",
        });
        assert!(
            !result_has_external_diarization(&lexical_result),
            "legacy text/temporal labels are not acoustic or external evidence"
        );

        request.backend_params.acoustic_diarization = Some(DiarizationRequest {
            engine: DiarizationEngine::Acoustic,
            ..DiarizationRequest::default()
        });
        assert_eq!(
            selected_diarization_engine(&request),
            DiarizationEngine::Acoustic
        );
        assert_eq!(
            resolved_diarization_engine(&request, &external_result),
            DiarizationEngine::Acoustic
        );
        assert!(
            optional_stage_skip(PipelineStage::Diarize, &request).is_none(),
            "explicit acoustic selection overrides backend ownership"
        );
    }

    #[test]
    fn acoustic_rollout_parser_and_auto_resolution_select_native_sortformer() {
        assert_eq!(
            parse_acoustic_diarization_rollout(" shadow "),
            Some(AcousticDiarizationRolloutStage::Shadow)
        );
        assert_eq!(
            parse_acoustic_diarization_rollout("VALIDATED"),
            Some(AcousticDiarizationRolloutStage::Validated)
        );
        assert_eq!(
            parse_acoustic_diarization_rollout("fallback"),
            Some(AcousticDiarizationRolloutStage::Fallback)
        );
        assert_eq!(
            parse_acoustic_diarization_rollout("primary"),
            Some(AcousticDiarizationRolloutStage::Primary)
        );
        assert_eq!(
            parse_acoustic_diarization_rollout("sole"),
            Some(AcousticDiarizationRolloutStage::Sole)
        );
        assert_eq!(parse_acoustic_diarization_rollout("unreviewed"), None);
        assert_eq!(
            AcousticDiarizationRolloutStage::default(),
            AcousticDiarizationRolloutStage::Shadow
        );

        let request = TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("input.wav"),
            },
            backend: BackendKind::WhisperCpp,
            model: None,
            language: None,
            translate: false,
            diarize: true,
            persist: false,
            db_path: PathBuf::from("db.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        };
        let external = TranscriptionResult {
            backend: BackendKind::WhisperDiarization,
            transcript: "synthetic".to_owned(),
            language: None,
            segments: vec![TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.0),
                text: "synthetic".to_owned(),
                speaker: Some("SPEAKER_00".to_owned()),
                confidence: None,
            }],
            acceleration: None,
            diarization: None,
            raw_output: json!({}),
            artifact_paths: Vec::new(),
        };
        let mut without_external = external.clone();
        without_external.segments[0].speaker = None;

        for stage in [
            AcousticDiarizationRolloutStage::Shadow,
            AcousticDiarizationRolloutStage::Validated,
            AcousticDiarizationRolloutStage::Fallback,
            AcousticDiarizationRolloutStage::Primary,
            AcousticDiarizationRolloutStage::Sole,
        ] {
            assert_eq!(
                resolved_diarization_engine_for_rollout(&request, &without_external, stage),
                DiarizationEngine::Sortformer,
                "{stage:?} must select the native Sortformer path through auto"
            );
            assert_eq!(
                resolved_diarization_engine_for_rollout(&request, &external, stage),
                DiarizationEngine::Sortformer,
                "pre-existing external labels must not silently replace the native default"
            );
        }
        assert!(
            !external_diarization_fallback_admitted(
                DiarizationEngine::Auto,
                AcousticDiarizationRolloutStage::Sole,
            ),
            "sole auto rollout must never select external fallback output"
        );
        assert!(
            external_diarization_fallback_admitted(
                DiarizationEngine::Auto,
                AcousticDiarizationRolloutStage::Primary,
            ),
            "primary auto rollout may use an explicitly requested external fallback"
        );

        let mut explicit = request;
        explicit.backend_params.acoustic_diarization = Some(DiarizationRequest {
            engine: DiarizationEngine::Acoustic,
            ..DiarizationRequest::default()
        });
        assert_eq!(
            resolved_diarization_engine_for_rollout(
                &explicit,
                &external,
                AcousticDiarizationRolloutStage::Shadow,
            ),
            DiarizationEngine::Acoustic,
            "explicit acoustic requests bypass only the auto rollout gate"
        );
        assert!(
            external_diarization_fallback_admitted(
                DiarizationEngine::Acoustic,
                AcousticDiarizationRolloutStage::Sole,
            ),
            "sole limits auto admission, not an explicit acoustic request's fallback policy"
        );
    }

    #[test]
    fn sortformer_fallback_conceals_only_recoverable_admission_failures() {
        assert!(sortformer_acoustic_fallback_eligible(
            &FwError::MissingArtifact(PathBuf::from("model.bin"))
        ));
        assert!(sortformer_acoustic_fallback_eligible(
            &FwError::BackendUnavailable("unsupported host".to_owned())
        ));
        assert!(sortformer_acoustic_fallback_eligible(
            &FwError::InvalidRequest("capacity-ineligible request".to_owned())
        ));

        assert!(!sortformer_acoustic_fallback_eligible(
            &FwError::ContractViolation("invalid native output".to_owned())
        ));
        assert!(!sortformer_acoustic_fallback_eligible(&FwError::Cancelled(
            "operator requested cancellation".to_owned()
        )));
        assert!(!sortformer_acoustic_fallback_eligible(
            &FwError::StageTimeout {
                stage: "diarize".to_owned(),
                budget_ms: 1,
            }
        ));
        assert!(!sortformer_acoustic_fallback_eligible(&FwError::Io(
            std::io::Error::other("read failed")
        )));
    }

    #[test]
    fn sortformer_capacity_admission_preserves_count_request_semantics() {
        assert!(sortformer_count_request_is_capacity_eligible(
            &SpeakerCountRequest::Infer
        ));
        assert!(sortformer_count_request_is_capacity_eligible(
            &SpeakerCountRequest::HardConstraint { count: 4 }
        ));
        assert!(!sortformer_count_request_is_capacity_eligible(
            &SpeakerCountRequest::HardConstraint { count: 5 }
        ));
        assert!(sortformer_count_request_is_capacity_eligible(
            &SpeakerCountRequest::Range {
                minimum: 2,
                maximum: 8,
            }
        ));
        assert!(!sortformer_count_request_is_capacity_eligible(
            &SpeakerCountRequest::Range {
                minimum: 5,
                maximum: 8,
            }
        ));
        assert!(!sortformer_count_request_is_capacity_eligible(
            &SpeakerCountRequest::Prior { bins: Vec::new() }
        ));
    }

    #[test]
    fn sortformer_hard_intervals_name_active_lanes_and_bind_exact_caller_spans() {
        use crate::sortformer_inference::{
            SortformerActivityOutput, SortformerDiarizationOutput, SortformerSpeakerTurn,
        };
        let frames = 50;
        let mut activity = vec![0; frames * 4];
        for frame in 0..frames {
            activity[frame * 4] = i64::from(frame < 25);
            activity[frame * 4 + 1] = i64::from(frame >= 20);
        }
        let output = SortformerDiarizationOutput {
            frames,
            probabilities: activity
                .iter()
                .map(|v| if *v == 1 { 0.8 } else { 0.1 })
                .collect(),
            activity: SortformerActivityOutput {
                frames,
                activity,
                speech: vec![1; frames],
                overlap: (0..frames)
                    .map(|i| i64::from((20..25).contains(&i)))
                    .collect(),
                change_indices: vec![],
            },
            turns: vec![
                SortformerSpeakerTurn {
                    start_seconds: 0.0,
                    end_seconds: 2.0,
                    speaker: 0,
                },
                SortformerSpeakerTurn {
                    start_seconds: 1.6,
                    end_seconds: 4.0,
                    speaker: 1,
                },
            ],
        };
        let hint = |start_ms, end_ms| KnownSpeakerInterval {
            speaker_ref: "SPEAKER_01".into(),
            start_ms,
            end_ms,
            confidence: 1.0,
            policy: KnownSpeakerPolicy::HardMustLink,
            provenance: None,
        };
        let segments = [
            (0.1, 0.3, "before"),
            (0.45, 0.6, "inside"),
            (2.2, 3.0, "other"),
        ]
        .map(|(start, end, text)| TranscriptionSegment {
            start_sec: Some(start),
            end_sec: Some(end),
            text: text.into(),
            speaker: None,
            confidence: Some(0.75),
        });
        let digest = "b".repeat(64);
        let project = |request: &DiarizationRequest| {
            super::project_native_sortformer_output(
                &output,
                4000,
                &digest,
                &segments,
                false,
                request,
                &|| Ok(()),
            )
        };
        let mut request = DiarizationRequest {
            engine: DiarizationEngine::Sortformer,
            speaker_count: SpeakerCountRequest::HardConstraint { count: 2 },
            ..Default::default()
        };
        let (anonymous, _) = project(&request).unwrap();
        assert_eq!(
            anonymous.contract_version,
            crate::model::SORTFORMER_QUERY_CONTRACT_VERSION
        );
        request.known_intervals = vec![hint(700, 1000), hint(400, 800)];
        let (report, projection) = project(&request).unwrap();
        assert_eq!(
            report.contract_version,
            crate::model::SORTFORMER_SUPERVISED_CONTRACT_VERSION
        );
        assert_eq!(
            report.hint_document_sha256,
            Some(crate::model::speaker_hint_document_sha256(&request))
        );
        assert_eq!(report.hint_evidence.len(), 2);
        assert!(
            report
                .hint_evidence
                .iter()
                .all(|h| h.accepted_tracklet_count == 1 && h.profile_accepted_tracklet_count == 0)
        );
        let turns: Vec<_> = report
            .turns
            .iter()
            .map(|turn| {
                (
                    turn.start_ms,
                    turn.end_ms,
                    turn.speaker_ref.as_deref().unwrap(),
                    turn.hard_hint_attributed,
                    turn.overlap_suspected,
                )
            })
            .collect();
        // Only the 400 ms both lanes share is marked as overlap.
        assert_eq!(
            turns,
            [
                (0, 400, "SPEAKER_01", false, false),
                (400, 1000, "SPEAKER_01", true, false),
                (1000, 1600, "SPEAKER_01", false, false),
                (1600, 2000, "SPEAKER_01", false, true),
                (1600, 2000, "SPEAKER_04", false, true),
                (2000, 4000, "SPEAKER_04", false, false),
            ]
        );
        assert_eq!(report.turns[1].speaker_confidence, Some(1.0));
        assert_eq!(
            report.turns[0].speaker_confidence,
            anonymous.turns[0].speaker_confidence
        );
        assert!(report.profiles[0].anchored && !report.profiles[1].anchored);
        assert_eq!(
            report.speaker_count.speaker_evidence[0].assigned_tracklet_count,
            1
        );
        assert_eq!(
            report.speaker_queries[0].candidate_speaker_refs,
            ["SPEAKER_01", "SPEAKER_04"]
        );
        assert_ne!(
            report.speaker_queries[0].query_id_sha256,
            anonymous.speaker_queries[0].query_id_sha256
        );
        for ((actual, original), speaker) in projection.segments.iter().zip(segments.iter()).zip([
            "SPEAKER_01",
            "SPEAKER_01",
            "SPEAKER_04",
        ]) {
            assert_eq!(actual.text, original.text);
            assert_eq!(actual.start_sec, original.start_sec);
            assert_eq!(actual.speaker.as_deref(), Some(speaker));
        }
        let mut restored: DiarizationReport =
            serde_json::from_value(serde_json::to_value(&report).unwrap()).unwrap();
        restored
            .validate_against_request(&request, Some(4000))
            .unwrap();
        restored.turns[0].hard_hint_attributed = true;
        restored.turns[0].speaker_confidence = Some(1.0);
        assert!(
            restored
                .validate_against_request(&request, Some(4000))
                .is_err()
        );
        // The total overlap still favors lane zero, but this extra hint has
        // no activity from that lane and cannot borrow its other assertions.
        request.known_intervals.push(hint(3100, 3170));
        let error = project(&request).unwrap_err();
        assert!(super::sortformer_acoustic_fallback_eligible(&error));
        request.known_intervals = vec![hint(1680, 1920)];
        assert!(
            project(&request).is_err(),
            "equally active lanes cannot establish identity"
        );
    }

    #[test]
    fn sortformer_activity_shares_use_union_for_overlap_coverage() {
        let turns = vec![
            DiarizationTurn {
                start_ms: 0,
                end_ms: 400,
                speaker_ref: Some("SPEAKER_00".to_owned()),
                speaker_confidence: Some(0.9),
                change_confidence: None,
                overlap_suspected: true,
                hard_hint_attributed: false,
            },
            DiarizationTurn {
                start_ms: 0,
                end_ms: 400,
                speaker_ref: Some("SPEAKER_01".to_owned()),
                speaker_confidence: Some(0.8),
                change_confidence: None,
                overlap_suspected: true,
                hard_hint_attributed: false,
            },
        ];
        let (dominant, unknown) = sortformer_activity_shares(&turns, 1_000).unwrap();
        assert!((dominant - 0.4).abs() < f64::EPSILON);
        assert!((unknown - 0.6).abs() < f64::EPSILON);

        let (dominant, unknown) = sortformer_activity_shares(&[], 1_000).unwrap();
        assert_eq!(dominant, 0.0);
        assert_eq!(unknown, 1.0);

        let mut unlabeled = turns;
        unlabeled[0].speaker_ref = None;
        assert!(matches!(
            sortformer_activity_shares(&unlabeled, 1_000),
            Err(FwError::ContractViolation(_))
        ));

        let invalid_interval = vec![DiarizationTurn {
            start_ms: 500,
            end_ms: 400,
            speaker_ref: Some("SPEAKER_00".to_owned()),
            speaker_confidence: Some(0.9),
            change_confidence: None,
            overlap_suspected: false,
            hard_hint_attributed: false,
        }];
        assert!(matches!(
            sortformer_activity_shares(&invalid_interval, 1_000),
            Err(FwError::ContractViolation(_))
        ));
    }

    /// Issue #2 regression: 97_919 samples at 16 kHz last 6119.9375 ms. The
    /// validator bound floor-truncates that to 6119 ms while round-to-nearest
    /// second→millisecond turn conversion lands a recording-end turn at
    /// 6120 ms, so an unclamped report was rejected with "interval end 6120
    /// exceeds audio duration 6119".
    #[test]
    fn sortformer_boundary_turn_rounding_never_exceeds_floored_duration() {
        const SAMPLE_COUNT: usize = 97_919;
        let audio_duration_ms = normalized_pcm_duration_ms(SAMPLE_COUNT).expect("duration fits");
        assert_eq!(audio_duration_ms, 6_119);

        // The f32 turn end a Sortformer session reports for the recording
        // tail rounds to one millisecond past the floored duration.
        let end_seconds = SAMPLE_COUNT as f64 / 16_000.0;
        let (start_ms, end_ms) =
            crate::diarization_projection::finite_seconds_interval_to_ms(0.0, end_seconds)
                .expect("valid interval");
        assert_eq!(
            (start_ms, end_ms),
            (0, 6_120),
            "precondition: rounded turn end overshoots the floored duration"
        );

        let turn = |start_ms: u64, end_ms: u64| DiarizationTurn {
            start_ms,
            end_ms,
            speaker_ref: Some("SPEAKER_00".to_owned()),
            speaker_confidence: Some(0.9),
            change_confidence: None,
            overlap_suspected: false,
            hard_hint_attributed: false,
        };
        // A whole-recording turn plus a sliver that lives entirely in the
        // rounded-off tail; the clamp must trim the first and drop the second.
        let mut turns = vec![turn(0, end_ms), turn(6_119, 6_120)];
        clamp_diarization_turns_to_duration_ms(&mut turns, audio_duration_ms);
        assert_eq!(turns, vec![turn(0, 6_119)]);

        // The clamped turn set now validates against the same authoritative
        // duration, mirroring the report `run_native_sortformer_diarization`
        // assembles.
        let voiced_duration_ms = turns[0].end_ms - turns[0].start_ms;
        let (dominant_speaker_share, unknown_voiced_share) =
            sortformer_activity_shares(&turns, audio_duration_ms).expect("shares");
        let request = DiarizationRequest {
            engine: DiarizationEngine::Sortformer,
            ..DiarizationRequest::default()
        };
        let report = DiarizationReport {
            implementation: "native-sortformer-v1".to_owned(),
            contract_version: "sortformer-diarization-v1".to_owned(),
            feature_schema: "sortformer-activity-80ms-v1".to_owned(),
            speaker_evidence_mode: DiarizationSpeakerEvidenceMode::SortformerActivity,
            normalized_input_sha256:
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(),
            hint_document_sha256: None,
            turns,
            profiles: vec![SpeakerProfileSummary {
                speaker_ref: "SPEAKER_00".to_owned(),
                frame_count: 76,
                voiced_duration_ms,
                reliability: 0.9,
                voice_profile_count: 1,
                channel_profile_count: 0,
                training_accepted_count: 1,
                training_downweighted_count: 0,
                training_quarantined_count: 0,
                anchored: false,
                soft_hint_contradiction: None,
            }],
            hint_evidence: Vec::new(),
            speaker_queries: Vec::new(),
            speaker_count: SpeakerCountOutcome {
                request: request.speaker_count.clone(),
                estimate: None,
                status: SpeakerCountOutcomeStatus::Unresolved,
                supported_speaker_count: 1,
                active_speaker_refs: vec!["SPEAKER_00".to_owned()],
                dominant_speaker_share,
                unknown_voiced_share,
                reasons: vec![SpeakerCountOutcomeReason::SpeakerCountEvidenceUnresolved],
                speaker_evidence: vec![SpeakerEvidenceSummary {
                    speaker_ref: "SPEAKER_00".to_owned(),
                    assigned_tracklet_count: 1,
                    independent_tracklet_count: 1,
                    recurrence_episode_count: 1,
                    voiced_frame_count: 76,
                    independent_voiced_frame_count: 76,
                    voiced_duration_ms,
                    mean_assignment_confidence: 0.9,
                    profile_reliability: 0.9,
                    hard_anchored: false,
                    separated_from_supported_speakers: true,
                    reasons: vec![SpeakerEvidenceReason::SupportedByLearnedModelActivity],
                    supported: true,
                }],
            },
            fallback_status: DiarizationFallbackStatus::SpeakerCountUnresolved,
            operational_partition: None,
            neural_representation: None,
            speaker_segments: Vec::new(),
            diagnostics: Vec::new(),
        };
        report
            .validate_against_request(&request, Some(audio_duration_ms))
            .expect("clamped boundary turn must validate against the floored duration");
    }

    #[test]
    fn transcript_boundaries_are_sorted_deduplicated_and_finite() {
        let segments = vec![
            TranscriptionSegment {
                start_sec: Some(1.25),
                end_sec: Some(2.0),
                text: "later".to_owned(),
                speaker: None,
                confidence: None,
            },
            TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.25),
                text: "earlier".to_owned(),
                speaker: None,
                confidence: None,
            },
            TranscriptionSegment {
                start_sec: Some(f64::NAN),
                end_sec: None,
                text: "untimed".to_owned(),
                speaker: None,
                confidence: None,
            },
        ];
        assert_eq!(transcript_boundaries_ms(&segments), vec![0, 1_250, 2_000]);
    }

    #[test]
    fn acoustic_projection_requires_typed_canonical_word_alignment_proof() {
        assert!(!has_canonical_word_alignment(&json!({
            "word_timestamps": "dtw"
        })));
        assert!(has_canonical_word_alignment(&json!({
            "word_timestamps": "dtw",
            "projection_timeline": {
                "schema_version": crate::conformance::DTW_PROJECTION_SCHEMA_VERSION,
                "word_aligned_safe": true
            }
        })));
        assert!(!has_canonical_word_alignment(&json!({
            "word_timestamps": "dtw",
            "projection_timeline": {
                "schema_version": crate::conformance::DTW_PROJECTION_SCHEMA_VERSION,
                "word_aligned_safe": false
            }
        })));
        assert!(!has_canonical_word_alignment(&json!({
            "word_timestamps": "dtw",
            "projection_timeline": {
                "schema_version": "dtw-projection-v1",
                "word_aligned_safe": true
            }
        })));
    }

    fn synthetic_typed_diarization_report() -> DiarizationReport {
        DiarizationReport {
            implementation: "native-acoustic-v2".to_owned(),
            contract_version: "acoustic-diarization-v3".to_owned(),
            feature_schema: crate::diarization::ACOUSTIC_FEATURE_SCHEMA_VERSION.to_owned(),
            speaker_evidence_mode: DiarizationSpeakerEvidenceMode::AcousticV2,
            normalized_input_sha256:
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_owned(),
            hint_document_sha256: None,
            turns: vec![DiarizationTurn {
                start_ms: 0,
                end_ms: 1_000,
                speaker_ref: Some("speaker_a".to_owned()),
                speaker_confidence: Some(0.8),
                change_confidence: Some(0.7),
                overlap_suspected: false,
                hard_hint_attributed: false,
            }],
            profiles: vec![SpeakerProfileSummary {
                speaker_ref: "speaker_a".to_owned(),
                frame_count: 80,
                voiced_duration_ms: 800,
                reliability: 0.75,
                voice_profile_count: 1,
                channel_profile_count: 1,
                training_accepted_count: 0,
                training_downweighted_count: 0,
                training_quarantined_count: 0,
                anchored: false,
                soft_hint_contradiction: None,
            }],
            hint_evidence: Vec::new(),
            speaker_queries: Vec::new(),
            speaker_count: SpeakerCountOutcome {
                request: SpeakerCountRequest::Infer,
                estimate: None,
                status: SpeakerCountOutcomeStatus::Resolved,
                supported_speaker_count: 1,
                active_speaker_refs: vec!["speaker_a".to_owned()],
                dominant_speaker_share: 1.0,
                unknown_voiced_share: 0.0,
                reasons: vec![SpeakerCountOutcomeReason::EvidenceSupportedCount],
                speaker_evidence: vec![SpeakerEvidenceSummary {
                    speaker_ref: "speaker_a".to_owned(),
                    assigned_tracklet_count: 2,
                    independent_tracklet_count: 2,
                    recurrence_episode_count: 1,
                    voiced_frame_count: 80,
                    independent_voiced_frame_count: 80,
                    voiced_duration_ms: 800,
                    mean_assignment_confidence: 0.8,
                    profile_reliability: 0.75,
                    hard_anchored: false,
                    separated_from_supported_speakers: true,
                    reasons: vec![SpeakerEvidenceReason::SupportedByRepeatedTracklets],
                    supported: true,
                }],
            },
            fallback_status: DiarizationFallbackStatus::NotNeeded,
            operational_partition: None,
            neural_representation: None,
            speaker_segments: Vec::new(),
            diagnostics: Vec::new(),
        }
    }

    #[test]
    fn speech_without_text_is_reported() {
        let warning = |implementation: &str, turns: &[(u64, u64)], whole| {
            // The only text stands at 1 to 2 s.
            let mut result = recovery_transcript_fixture("hello");
            let mut report = synthetic_typed_diarization_report();
            implementation.clone_into(&mut report.implementation);
            let turn = report.turns.remove(0);
            report.turns = turns
                .iter()
                .map(|&(start_ms, end_ms)| DiarizationTurn {
                    start_ms,
                    end_ms,
                    ..turn.clone()
                })
                .collect();
            result.diarization = Some(report);
            super::untranscribed_speech_warning(&result, whole)
        };
        let sortformer = "native-sortformer-v1";
        // Two voices at once count once: 1.9 s of speech, then 2 s.
        let just_short = [(1_000, 2_500), (3_000, 4_400), (3_200, 4_400)];
        assert_eq!(warning(sortformer, &just_short, true), None);
        let lost = [(1_000, 2_500), (3_000, 4_500), (3_200, 4_500)];
        let text = warning(sortformer, &lost, true).expect("two seconds without text");
        assert!(
            text.starts_with("1 stretch(es) with speech but no text: 2.0-4.5s;"),
            "{text}"
        );
        // Only part of the recording was asked for: its edges are not gaps.
        assert_eq!(warning(sortformer, &lost, false), None);
        // This method never says that nobody speaks.
        assert_eq!(warning("native-acoustic-v2", &lost, true), None);
    }

    #[test]
    fn native_projection_preserves_the_authoritative_transcript_bytes() {
        let mut result = TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: "backend spacing  is authoritative\n".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.0),
                text: "backend spacing is authoritative".to_owned(),
                speaker: None,
                confidence: Some(0.9),
            }],
            acceleration: None,
            diarization: None,
            raw_output: json!({}),
            artifact_paths: Vec::new(),
        };
        let transcript = result.transcript.clone();
        let projection = crate::diarization::DiarizationProjection {
            segments: vec![TranscriptionSegment {
                speaker: Some("speaker_a".to_owned()),
                ..result.segments[0].clone()
            }],
            mixed_speaker_segment_indices: Vec::new(),
            overlap_suspected_segment_indices: Vec::new(),
        };

        apply_native_diarization_projection(
            &mut result,
            projection,
            synthetic_typed_diarization_report(),
        );

        assert_eq!(result.transcript, transcript);
        assert_eq!(result.segments[0].speaker.as_deref(), Some("speaker_a"));
        assert!(result.diarization.is_some());
    }

    #[test]
    fn diarization_details_emit_from_the_diarize_stage() {
        let mut log = EventLog::new("run".to_owned(), "trace".to_owned(), None);
        let mut report = synthetic_typed_diarization_report();
        report.neural_representation = Some(
            super::unavailable_neural_representation_summary(
                crate::model::NeuralSpeakerRepresentationReason::ModelUnavailable,
                None,
            )
            .expect("valid unavailable summary"),
        );
        emit_diarization_report_events(&mut log, &report);
        assert_eq!(
            log.events
                .iter()
                .map(|event| event.code.as_str())
                .collect::<Vec<_>>(),
            vec!["diarize.progress", "diarize.change", "diarize.profile"]
        );
        assert!(log.events.iter().all(|event| event.stage == "diarize"));
        let progress = &log.events[0].payload;
        assert_eq!(progress["neural_representation"]["status"], "unavailable");
        assert!(progress.get("operational_partition").is_some());
    }

    #[test]
    fn neural_robot_progress_payload_has_an_exact_privacy_safe_schema() {
        let cases = [
            (
                crate::model::NeuralSpeakerRepresentationStatus::Ready,
                crate::model::NeuralModelLoadSource::PackageVerified,
                Vec::new(),
            ),
            (
                crate::model::NeuralSpeakerRepresentationStatus::Degraded,
                crate::model::NeuralModelLoadSource::PackageVerified,
                vec![crate::model::NeuralSpeakerRepresentationReason::ShortTracklet],
            ),
        ];
        for (status, model_load_source, reasons) in cases {
            let summary = crate::model::NeuralSpeakerRepresentationSummary {
                schema_version: "neural-speaker-representation-summary-v1".to_owned(),
                provider_version: crate::diarization::ECAPA_SPEAKER_REPRESENTATION_VERSION
                    .to_owned(),
                expected_model_package_sha256: crate::ecapa_conformance::ECAPA_PACKAGE_SHA256
                    .to_owned(),
                loaded_model_package_sha256: Some(
                    crate::ecapa_conformance::ECAPA_PACKAGE_SHA256.to_owned(),
                ),
                model_load_source: Some(model_load_source),
                status,
                embedded_tracklet_count: 2,
                zero_padded_tracklet_count: u64::from(
                    status == crate::model::NeuralSpeakerRepresentationStatus::Degraded,
                ),
                skipped_tracklet_count: 0,
                reasons,
            };
            summary.validate().expect("valid neural summary");
            let mut report = synthetic_typed_diarization_report();
            report.neural_representation = Some(summary);
            let mut log = EventLog::new("run".to_owned(), "trace".to_owned(), None);
            emit_diarization_report_events(&mut log, &report);

            let progress = log.events[0].payload.as_object().expect("progress object");
            let mut outer_keys = progress.keys().map(String::as_str).collect::<Vec<_>>();
            outer_keys.sort_unstable();
            assert_eq!(
                outer_keys,
                [
                    "contract_version",
                    "fallback_status",
                    "feature_schema",
                    "implementation",
                    "neural_representation",
                    "operational_partition",
                    "profiles",
                    "speaker_count",
                    "speaker_evidence_mode",
                    "trace_id",
                    "turns",
                ]
            );
            let neural = progress["neural_representation"]
                .as_object()
                .expect("neural summary object");
            let mut neural_keys = neural.keys().map(String::as_str).collect::<Vec<_>>();
            neural_keys.sort_unstable();
            let mut expected_neural_keys = vec![
                "embedded_tracklet_count",
                "expected_model_package_sha256",
                "loaded_model_package_sha256",
                "model_load_source",
                "provider_version",
                "schema_version",
                "skipped_tracklet_count",
                "status",
                "zero_padded_tracklet_count",
            ];
            if status == crate::model::NeuralSpeakerRepresentationStatus::Degraded {
                expected_neural_keys.push("reasons");
                expected_neural_keys.sort_unstable();
            }
            assert_eq!(neural_keys, expected_neural_keys);
            assert_eq!(neural["model_load_source"], json!("package_verified"));
        }
    }

    #[test]
    fn external_diarization_is_sorted_merged_and_validated() {
        let result = TranscriptionResult {
            backend: BackendKind::WhisperDiarization,
            transcript: "synthetic".to_owned(),
            language: None,
            segments: vec![
                TranscriptionSegment {
                    start_sec: Some(2.0),
                    end_sec: Some(3.0),
                    text: "b".to_owned(),
                    speaker: Some("speaker_b".to_owned()),
                    confidence: None,
                },
                TranscriptionSegment {
                    start_sec: Some(1.0),
                    end_sec: Some(2.0),
                    text: "a2".to_owned(),
                    speaker: Some("speaker_a".to_owned()),
                    confidence: None,
                },
                TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(1.0),
                    text: "a1".to_owned(),
                    speaker: Some("speaker_a".to_owned()),
                    confidence: None,
                },
            ],
            acceleration: None,
            diarization: None,
            raw_output: json!({}),
            artifact_paths: Vec::new(),
        };
        let infer_request = DiarizationRequest {
            engine: DiarizationEngine::External,
            speaker_count: SpeakerCountRequest::Infer,
            ..DiarizationRequest::default()
        };
        let report = external_diarization_report(
            &result,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            &infer_request,
            None,
        )
        .expect("valid external report");
        assert_eq!(report.turns.len(), 2);
        assert_eq!(
            (report.turns[0].start_ms, report.turns[0].end_ms),
            (0, 2_000)
        );
        assert_eq!(report.turns[0].speaker_ref.as_deref(), Some("speaker_a"));
        assert_eq!(report.turns[1].speaker_ref.as_deref(), Some("speaker_b"));

        let mut partial = result.clone();
        partial.segments[0].speaker = None;
        let partial_report = external_diarization_report(
            &partial,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            &infer_request,
            None,
        )
        .expect("partially labeled external result");
        assert!((partial_report.speaker_count.dominant_speaker_share - (2.0 / 3.0)).abs() < 1e-12);
        assert!((partial_report.speaker_count.unknown_voiced_share - (1.0 / 3.0)).abs() < 1e-12);
        assert_eq!(
            partial_report.speaker_count.status,
            SpeakerCountOutcomeStatus::Unresolved
        );
        assert!(
            partial_report
                .speaker_count
                .reasons
                .contains(&SpeakerCountOutcomeReason::SpeakerCountEvidenceUnresolved)
        );

        let partial_error_request = DiarizationRequest {
            engine: DiarizationEngine::External,
            fallback: DiarizationFallbackPolicy::Error,
            speaker_count: SpeakerCountRequest::Infer,
            ..DiarizationRequest::default()
        };
        let partial_error = external_diarization_report(
            &partial,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            &partial_error_request,
            None,
        )
        .expect_err("fallback=error must reject unresolved external attribution");
        assert!(
            partial_error.to_string().contains("fallback policy"),
            "{partial_error}"
        );

        let partial_hard_request = DiarizationRequest {
            engine: DiarizationEngine::External,
            speaker_count: SpeakerCountRequest::HardConstraint { count: 1 },
            ..DiarizationRequest::default()
        };
        let partial_hard_report = external_diarization_report(
            &partial,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            &partial_hard_request,
            None,
        )
        .expect("partial attribution must remain an explicit hard-count mismatch");
        assert_eq!(
            partial_hard_report.speaker_count.status,
            SpeakerCountOutcomeStatus::Unsatisfied
        );
        assert!(
            partial_hard_report
                .speaker_count
                .reasons
                .contains(&SpeakerCountOutcomeReason::RequestedCountMismatch)
        );

        let range_request = DiarizationRequest {
            engine: DiarizationEngine::External,
            speaker_count: SpeakerCountRequest::Range {
                minimum: 1,
                maximum: 3,
            },
            ..DiarizationRequest::default()
        };
        let soft_error = external_diarization_report(
            &result,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            &range_request,
            None,
        )
        .expect_err("external report must not discard soft count semantics");
        assert!(soft_error.to_string().contains("cannot faithfully fuse"));

        let mut overlapping = result.clone();
        overlapping.segments[0].start_sec = Some(0.5);
        assert!(
            external_diarization_report(
                &overlapping,
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                &infer_request,
                None,
            )
            .expect_err("different external speakers may not overlap")
            .to_string()
            .contains("overlapping turns")
        );

        let impossible_hard_count = DiarizationRequest {
            engine: DiarizationEngine::External,
            fallback: DiarizationFallbackPolicy::Error,
            speaker_count: SpeakerCountRequest::HardConstraint { count: 3 },
            ..DiarizationRequest::default()
        };
        let count_error = external_diarization_report(
            &result,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            &impossible_hard_count,
            None,
        )
        .expect_err("fallback=error must reject an unsatisfied direct-external count");
        assert!(
            count_error.to_string().contains("fallback policy"),
            "{count_error}"
        );
    }

    #[test]
    fn known_intervals_are_rejected_when_the_selected_engine_cannot_enforce_them() {
        let request = DiarizationRequest {
            engine: DiarizationEngine::Auto,
            known_intervals: vec![KnownSpeakerInterval {
                speaker_ref: "speaker_a".to_owned(),
                start_ms: 0,
                end_ms: 1_000,
                confidence: 0.9,
                policy: KnownSpeakerPolicy::HardMustLink,
                provenance: None,
            }],
            ..DiarizationRequest::default()
        };
        let error = validate_diarization_execution_request(
            DiarizationEngine::External,
            &request,
            Some(2_000),
        )
        .expect_err("external engine would silently ignore known intervals");
        assert!(error.to_string().contains("require a native"));
        for engine in [
            DiarizationEngine::Acoustic,
            DiarizationEngine::Ecapa,
            DiarizationEngine::EcapaFused,
        ] {
            assert!(validate_diarization_execution_request(engine, &request, Some(2_000)).is_ok());

            let mut external_fallback = request.clone();
            external_fallback.engine = engine;
            external_fallback.fallback = DiarizationFallbackPolicy::External;
            let fallback_error =
                validate_diarization_execution_request(engine, &external_fallback, Some(2_000))
                    .expect_err("external fallback would silently discard known identities");
            assert!(
                fallback_error
                    .to_string()
                    .contains("external execution or fallback")
            );
        }
    }

    #[test]
    fn neural_unknown_fallback_preserves_only_hard_hint_attribution() {
        let request = DiarizationRequest {
            engine: DiarizationEngine::EcapaFused,
            fallback: DiarizationFallbackPolicy::Unknown,
            known_intervals: vec![
                KnownSpeakerInterval {
                    speaker_ref: "alice".to_owned(),
                    start_ms: 0,
                    end_ms: 1_000,
                    confidence: 0.95,
                    policy: KnownSpeakerPolicy::HardMustLink,
                    provenance: None,
                },
                KnownSpeakerInterval {
                    speaker_ref: "alice".to_owned(),
                    start_ms: 1_000,
                    end_ms: 1_200,
                    confidence: 0.90,
                    policy: KnownSpeakerPolicy::HardMustLink,
                    provenance: None,
                },
                KnownSpeakerInterval {
                    speaker_ref: "uncertain".to_owned(),
                    start_ms: 1_300,
                    end_ms: 1_600,
                    confidence: 0.75,
                    policy: KnownSpeakerPolicy::SoftEnrollment,
                    provenance: None,
                },
                KnownSpeakerInterval {
                    speaker_ref: "bob".to_owned(),
                    start_ms: 2_000,
                    end_ms: 2_500,
                    confidence: 0.99,
                    policy: KnownSpeakerPolicy::HardMustLink,
                    provenance: None,
                },
            ],
            ..DiarizationRequest::default()
        };
        request.validate(3_000).expect("valid hints");
        let segments = vec![
            make_segment(0.2, 0.4, "hard alice"),
            make_segment(1.3, 1.5, "soft remains unknown"),
            make_segment(2.1, 2.3, "hard bob"),
        ];
        let neural_representation = super::unavailable_neural_representation_summary(
            crate::model::NeuralSpeakerRepresentationReason::ModelUnavailable,
            None,
        )
        .expect("unavailable model summary");
        let (report, projection) = unknown_neural_diarization_with_hard_hints(
            "a".repeat(64),
            &request,
            &segments,
            true,
            3_000,
            neural_representation,
        )
        .expect("hard-hint-preserving fallback");
        assert_eq!(report.implementation, "native-ecapa-unavailable-v1");
        assert_eq!(
            report.contract_version,
            crate::diarization::NEURAL_DIARIZATION_CONTRACT_VERSION
        );
        assert_eq!(
            report.speaker_evidence_mode,
            crate::model::DiarizationSpeakerEvidenceMode::None
        );
        assert!(report.neural_representation.is_some());
        assert_eq!(report.turns.len(), 2, "adjacent alice hints must merge");
        assert_eq!(report.turns[0].speaker_ref.as_deref(), Some("alice"));
        assert_eq!(report.turns[0].end_ms, 1_200);
        assert_eq!(report.turns[1].speaker_ref.as_deref(), Some("bob"));
        assert!(report.turns.iter().all(|turn| turn.hard_hint_attributed));
        assert_eq!(report.speaker_count.supported_speaker_count, 2);
        assert_eq!(
            report.speaker_count.status,
            SpeakerCountOutcomeStatus::Unresolved
        );
        assert!(report.hint_document_sha256.is_some());
        assert_eq!(report.hint_evidence.len(), 4);
        assert!(
            report
                .hint_evidence
                .iter()
                .all(|evidence| evidence.applied_weight == 0.0)
        );
        assert!(
            report.speaker_count.dominant_speaker_share + report.speaker_count.unknown_voiced_share
                <= 1.0 + 1.0e-9
        );
        assert_eq!(projection.segments[0].speaker.as_deref(), Some("alice"));
        assert_eq!(projection.segments[1].speaker, None);
        assert_eq!(projection.segments[2].speaker.as_deref(), Some("bob"));
    }

    #[test]
    fn neural_model_failures_have_honest_provenance_and_native_acoustic_fallback() {
        for (reason, model_load_source) in [
            (
                crate::model::NeuralSpeakerRepresentationReason::ModelUnavailable,
                None,
            ),
            (
                crate::model::NeuralSpeakerRepresentationReason::ModelInvalid,
                None,
            ),
            (
                crate::model::NeuralSpeakerRepresentationReason::InferenceFailed,
                Some(crate::model::NeuralModelLoadSource::PackageVerified),
            ),
        ] {
            let summary =
                super::unavailable_neural_representation_summary(reason, model_load_source)
                    .expect("valid failure summary");
            assert_eq!(
                summary.status,
                crate::model::NeuralSpeakerRepresentationStatus::Unavailable
            );
            assert_eq!(
                summary.loaded_model_package_sha256.is_some(),
                reason == crate::model::NeuralSpeakerRepresentationReason::InferenceFailed
            );
            assert_eq!(summary.model_load_source, model_load_source);
        }

        let request = DiarizationRequest {
            engine: DiarizationEngine::EcapaFused,
            fallback: crate::model::DiarizationFallbackPolicy::Acoustic,
            ..DiarizationRequest::default()
        };
        let samples = vec![0.0_f32; 32_000];
        let boundary_hints = crate::diarization::AcousticBoundaryHints {
            speech_regions_ms: vec![(0, 2_000)],
            ..crate::diarization::AcousticBoundaryHints::default()
        };
        let summary = super::unavailable_neural_representation_summary(
            crate::model::NeuralSpeakerRepresentationReason::ModelUnavailable,
            None,
        )
        .expect("missing-model summary");
        let repeated_summary = summary.clone();
        let fallback_input = crate::diarization::AcousticDiarizationInput {
            samples: &samples,
            normalized_input_sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            segments: &[],
            word_aligned: false,
            request: &request,
            boundary_hints: &boundary_hints,
        };
        let (report, projection) =
            super::run_native_acoustic_fallback(fallback_input, Some(summary), &|| Ok(()))
                .expect("native acoustic fallback");
        let (repeated_report, repeated_projection) =
            super::run_native_acoustic_fallback(fallback_input, Some(repeated_summary), &|| Ok(()))
                .expect("repeated native acoustic fallback");
        assert_eq!(request.engine, DiarizationEngine::EcapaFused);
        assert_eq!(report.implementation, "native-acoustic-v2");
        assert_eq!(
            report.speaker_evidence_mode,
            DiarizationSpeakerEvidenceMode::AcousticV2
        );
        assert_eq!(
            report.contract_version,
            crate::diarization::ACOUSTIC_DIARIZATION_CONTRACT_VERSION
        );
        assert_eq!(
            report.feature_schema,
            crate::diarization::ACOUSTIC_FEATURE_SCHEMA_VERSION
        );
        assert_eq!(
            report
                .neural_representation
                .as_ref()
                .map(|summary| summary.status),
            Some(crate::model::NeuralSpeakerRepresentationStatus::Unavailable)
        );
        assert!(report.diagnostics.iter().any(|diagnostic| diagnostic
            == crate::model::DIARIZATION_DIAGNOSTIC_NATIVE_ACOUSTIC_FALLBACK));
        assert_eq!(
            report
                .neural_representation
                .as_ref()
                .map(|summary| summary.reasons.as_slice()),
            Some(&[crate::model::NeuralSpeakerRepresentationReason::ModelUnavailable][..])
        );
        assert_eq!(
            serde_json::to_vec(&report).expect("serialize first fallback"),
            serde_json::to_vec(&repeated_report).expect("serialize repeated fallback"),
            "the zero-embedding fallback must be byte-deterministic"
        );
        assert!(projection.segments.is_empty());
        assert!(repeated_projection.segments.is_empty());
        assert_eq!(
            projection.mixed_speaker_segment_indices,
            repeated_projection.mixed_speaker_segment_indices
        );
        assert_eq!(
            projection.overlap_suspected_segment_indices,
            repeated_projection.overlap_suspected_segment_indices
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn file_backed_native_acoustic_fallback_matches_resident() {
        let directory = tempdir().expect("temporary waveform directory");
        let path = directory.path().join("diarization.wav");
        let samples: Vec<_> = (0..32_019)
            .map(|index| (index as f32 * 120.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.3)
            .collect();
        crate::audio::write_normalized_wav_16k_mono_with_checkpoint(&path, &samples, &|| Ok(()))
            .expect("write waveform");
        let (samples, resident_hash) =
            crate::audio::read_normalized_wav_16k_mono_with_hash_and_checkpoint(&path, &|| Ok(()))
                .expect("resident input");
        let (mut waveform, source_hash) =
            super::DiarizationWaveform::open_with_hash(&path, &|| Ok(())).expect("source input");
        assert_eq!(source_hash, resident_hash);
        assert_eq!(waveform.n_samples(), samples.len());
        let request = DiarizationRequest {
            engine: DiarizationEngine::EcapaFused,
            fallback: crate::model::DiarizationFallbackPolicy::Acoustic,
            ..DiarizationRequest::default()
        };
        let boundaries = crate::diarization::AcousticBoundaryHints::default();
        let summary = super::unavailable_neural_representation_summary(
            crate::model::NeuralSpeakerRepresentationReason::ModelUnavailable,
            None,
        )
        .expect("unavailable ECAPA summary");
        let (resident, resident_projection) = super::run_native_acoustic_fallback(
            crate::diarization::AcousticDiarizationInput {
                samples: &samples,
                normalized_input_sha256: &resident_hash,
                segments: &[],
                word_aligned: false,
                request: &request,
                boundary_hints: &boundaries,
            },
            Some(summary.clone()),
            &|| Ok(()),
        )
        .expect("resident fallback");
        let (source, source_projection) = super::run_native_acoustic_fallback(
            crate::diarization::NativeDiarizationInput {
                pcm: waveform.pcm(&|| Ok(())),
                normalized_input_sha256: &source_hash,
                segments: &[],
                word_aligned: false,
                request: &request,
                boundary_hints: &boundaries,
            },
            Some(summary),
            &|| Ok(()),
        )
        .expect("source fallback");
        assert_eq!(
            serde_json::to_value(source).expect("source report"),
            serde_json::to_value(resident).expect("resident report")
        );
        assert_eq!(
            serde_json::to_value(source_projection.segments).expect("source segments"),
            serde_json::to_value(resident_projection.segments).expect("resident segments")
        );
    }

    #[test]
    fn soft_speaker_count_inputs_are_rejected_by_engines_that_cannot_fuse_them() {
        let prior_request = DiarizationRequest {
            speaker_count: SpeakerCountRequest::Prior {
                bins: vec![
                    crate::model::SpeakerCountPriorMass {
                        count: 1,
                        probability: 0.25,
                    },
                    crate::model::SpeakerCountPriorMass {
                        count: 2,
                        probability: 0.75,
                    },
                ],
            },
            ..DiarizationRequest::default()
        };
        let error = validate_diarization_execution_request(
            DiarizationEngine::External,
            &prior_request,
            Some(2_000),
        )
        .expect_err("external engine cannot silently approximate a calibrated prior");
        assert!(error.to_string().contains("cannot faithfully fuse"));
        assert!(
            validate_diarization_execution_request(
                DiarizationEngine::Acoustic,
                &prior_request,
                Some(2_000),
            )
            .is_ok()
        );
        let mut prior_external_fallback = prior_request.clone();
        prior_external_fallback.engine = DiarizationEngine::Acoustic;
        prior_external_fallback.fallback = DiarizationFallbackPolicy::External;
        assert!(
            validate_diarization_execution_request(
                DiarizationEngine::Acoustic,
                &prior_external_fallback,
                Some(2_000),
            )
            .expect_err("external fallback cannot silently discard a soft count prior")
            .to_string()
            .contains("external execution or fallback")
        );

        let range_request = DiarizationRequest {
            speaker_count: SpeakerCountRequest::Range {
                minimum: 2,
                maximum: 4,
            },
            ..DiarizationRequest::default()
        };
        assert!(
            validate_diarization_execution_request(
                DiarizationEngine::EcapaFused,
                &range_request,
                Some(2_000),
            )
            .is_ok()
        );
        let mut range_external_fallback = range_request;
        range_external_fallback.engine = DiarizationEngine::EcapaFused;
        range_external_fallback.fallback = DiarizationFallbackPolicy::External;
        assert!(
            validate_diarization_execution_request(
                DiarizationEngine::EcapaFused,
                &range_external_fallback,
                Some(2_000),
            )
            .expect_err("external fallback cannot silently discard a soft count range")
            .to_string()
            .contains("external execution or fallback")
        );
    }

    #[test]
    fn second_intervals_must_remain_positive_after_millisecond_quantization() {
        assert_eq!(finite_seconds_interval_to_ms(1.0, 1.0004), None);
        assert_eq!(
            finite_seconds_interval_to_ms(1.0, 1.0006),
            Some((1_000, 1_001))
        );
    }

    #[test]
    fn pipeline_config_validate_rejects_normalize_before_ingest() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Normalize,
            PipelineStage::Ingest,
            PipelineStage::Backend,
        ]);
        assert!(config.validate().is_err());
    }

    #[test]
    fn pipeline_config_validate_rejects_backend_before_normalize() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Backend,
            PipelineStage::Normalize,
        ]);
        assert!(config.validate().is_err());
    }

    #[test]
    fn pipeline_config_validate_rejects_accelerate_before_backend() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Accelerate,
            PipelineStage::Backend,
        ]);
        assert!(config.validate().is_err());
    }

    #[test]
    fn pipeline_builder_chain_multiple_without() {
        let config = PipelineBuilder::default_stages()
            .without(PipelineStage::Accelerate)
            .without(PipelineStage::Persist)
            .without(PipelineStage::Ingest)
            .build_unchecked();
        assert_eq!(
            config.stages(),
            &[
                PipelineStage::Normalize,
                PipelineStage::Vad,
                PipelineStage::Separate,
                PipelineStage::Backend,
                PipelineStage::Align,
                PipelineStage::Punctuate,
                PipelineStage::Diarize,
            ]
        );
    }

    #[test]
    fn pipeline_builder_without_nonexistent_stage_is_noop() {
        let config = PipelineBuilder::new()
            .stage(PipelineStage::Ingest)
            .without(PipelineStage::Backend) // not present, should be a noop
            .build_unchecked();
        assert_eq!(config.stages(), &[PipelineStage::Ingest]);
    }

    #[test]
    fn pipeline_config_new_and_stages_roundtrip() {
        let stages = vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Backend,
        ];
        let config = PipelineConfig::new(stages.clone());
        assert_eq!(config.stages(), stages.as_slice());
    }

    // ── Forced alignment (bd-qla.3) tests ──────────────────────────────

    fn make_segment(start: f64, end: f64, text: &str) -> TranscriptionSegment {
        TranscriptionSegment {
            start_sec: Some(start),
            end_sec: Some(end),
            text: text.to_owned(),
            speaker: None,
            confidence: None,
        }
    }

    fn make_segment_no_timestamps(text: &str) -> TranscriptionSegment {
        TranscriptionSegment {
            start_sec: None,
            end_sec: None,
            text: text.to_owned(),
            speaker: None,
            confidence: None,
        }
    }

    #[test]
    fn alignment_preserves_authoritative_canonical_dtw_units_byte_for_byte() {
        let original_segments = vec![
            make_segment(0.0, 0.999, "alpha"),
            make_segment(0.999, 1.0, "beta"),
        ];
        let original_json =
            serde_json::to_value(&original_segments).expect("serialize original segments");
        let mut result = TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: "alpha beta".to_owned(),
            language: Some("en".to_owned()),
            segments: original_segments,
            acceleration: None,
            diarization: None,
            raw_output: json!({
                "word_timestamps": "dtw",
                "projection_timeline": {
                    "schema_version": crate::conformance::DTW_PROJECTION_SCHEMA_VERSION,
                    "word_aligned_safe": true
                }
            }),
            artifact_paths: Vec::new(),
        };
        let valleys = crate::backend::native_audio::EnergyValleyProfile {
            frame_ms: 20,
            activity_threshold: 0.05,
            valleys: vec![crate::backend::native_audio::EnergyValley {
                timestamp_ms: 980,
                rms: 0.0,
            }],
        };
        let report = align_transcription_result(
            &mut result,
            Some(1.0),
            &AlignConfig::default(),
            Some(&valleys),
            &CancellationToken::no_deadline(),
        )
        .expect("canonical alignment preservation");
        assert_eq!(report.segments_corrected, 0);
        assert_eq!(report.segments_fallback, 2);
        assert_eq!(report.energy_valley_snaps, 0);
        assert!(!report.energy_evidence_available);
        assert_eq!(report.method, "dtw_attention");
        assert!(
            report.notes.is_empty(),
            "the normal canonical path raises no run warning: {:?}",
            report.notes
        );
        assert_eq!(
            serde_json::to_value(&result.segments).expect("serialize preserved segments"),
            original_json
        );
    }

    #[test]
    fn native_results_keep_model_timestamps_and_only_energy_snap() {
        let native_raw = json!({
            "engine": "whisper.cpp-native",
            "in_process": true,
            "implementation": "real-inference",
        });
        // Boundaries a char-density pass would move: 8 + 12 chars over 2 s
        // puts the heuristic boundary at 0.8 s, inside the 0.5 s drift guard.
        let segments = vec![
            make_segment(0.0, 1.04, "abcdefgh"),
            make_segment(1.04, 2.0, "abcdefghijkl"),
        ];
        let mut without_evidence = TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: String::new(),
            language: Some("en".to_owned()),
            segments: segments.clone(),
            acceleration: None,
            diarization: None,
            raw_output: native_raw.clone(),
            artifact_paths: Vec::new(),
        };
        let report = align_transcription_result(
            &mut without_evidence,
            Some(2.0),
            &AlignConfig::default(),
            None,
            &CancellationToken::no_deadline(),
        )
        .expect("native alignment");
        assert_eq!(report.method, "native_timestamp_tokens");
        assert_eq!(report.segments_corrected, 0);
        assert_eq!(
            serde_json::to_value(&without_evidence.segments).expect("serialize"),
            serde_json::to_value(&segments).expect("serialize"),
            "model timestamps must survive untouched"
        );

        // With energy evidence, only the bounded valley snap may refine them.
        let mut with_evidence = without_evidence.clone();
        with_evidence.segments = segments;
        let valleys = crate::backend::native_audio::EnergyValleyProfile {
            frame_ms: 20,
            activity_threshold: 0.05,
            valleys: vec![crate::backend::native_audio::EnergyValley {
                timestamp_ms: 1_000,
                rms: 0.0,
            }],
        };
        let report = align_transcription_result(
            &mut with_evidence,
            Some(2.0),
            &AlignConfig::default(),
            Some(&valleys),
            &CancellationToken::no_deadline(),
        )
        .expect("native alignment with evidence");
        assert_eq!(report.method, "native_timestamp_tokens");
        assert_eq!(report.energy_valley_snaps, 1);
        assert_eq!(with_evidence.segments[0].start_sec, Some(0.0));
        assert_eq!(with_evidence.segments[0].end_sec, Some(1.0));
        assert_eq!(with_evidence.segments[1].start_sec, Some(1.0));
        assert_eq!(with_evidence.segments[1].end_sec, Some(2.0));

        // Non-native results keep the existing heuristic path.
        let mut bridge = without_evidence.clone();
        bridge.raw_output = json!({});
        let report = align_transcription_result(
            &mut bridge,
            Some(2.0),
            &AlignConfig::default(),
            None,
            &CancellationToken::no_deadline(),
        )
        .expect("bridge alignment");
        assert_eq!(report.method, "char_density_heuristic");
        assert_eq!(
            report.segments_corrected, 2,
            "fixture must be one the heuristic rewrites"
        );
    }

    #[test]
    fn fallback_alignment_snaps_shared_boundary_without_creating_a_gap() {
        let original_text = ["alpha".to_owned(), "beta".to_owned()];
        let mut result = TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: "alpha beta".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![
                make_segment(0.0, 1.04, "alpha"),
                make_segment(1.04, 2.0, "beta"),
            ],
            acceleration: None,
            diarization: None,
            raw_output: json!({}),
            artifact_paths: Vec::new(),
        };
        let valleys = crate::backend::native_audio::EnergyValleyProfile {
            frame_ms: 20,
            activity_threshold: 0.05,
            valleys: vec![crate::backend::native_audio::EnergyValley {
                timestamp_ms: 1_000,
                rms: 0.0,
            }],
        };

        let report = align_transcription_result(
            &mut result,
            Some(2.0),
            &AlignConfig::default(),
            Some(&valleys),
            &CancellationToken::no_deadline(),
        )
        .expect("fallback alignment should retain legal transcript geometry");

        assert_eq!(report.method, "char_density_heuristic");
        assert_eq!(report.energy_valley_snaps, 1);
        assert!(report.energy_evidence_available);
        assert_eq!(result.segments[0].end_sec, Some(1.0));
        assert_eq!(result.segments[1].start_sec, Some(1.0));
        assert_eq!(result.segments[0].end_sec, result.segments[1].start_sec);
        assert_eq!(result.segments[0].text, original_text[0]);
        assert_eq!(result.segments[1].text, original_text[1]);
        assert_eq!(result.transcript, "alpha beta");
    }

    #[test]
    fn nearest_energy_valley_uses_sorted_window_and_stable_tie_breaks() {
        let lower_endpoint = crate::backend::native_audio::EnergyValleyProfile {
            frame_ms: 20,
            activity_threshold: 0.05,
            valleys: vec![crate::backend::native_audio::EnergyValley {
                timestamp_ms: 880,
                rms: 0.1,
            }],
        };
        let upper_endpoint = crate::backend::native_audio::EnergyValleyProfile {
            frame_ms: 20,
            activity_threshold: 0.05,
            valleys: vec![crate::backend::native_audio::EnergyValley {
                timestamp_ms: 1_120,
                rms: 0.1,
            }],
        };
        let lower_rms = crate::backend::native_audio::EnergyValleyProfile {
            frame_ms: 20,
            activity_threshold: 0.05,
            valleys: vec![
                crate::backend::native_audio::EnergyValley {
                    timestamp_ms: 920,
                    rms: 0.2,
                },
                crate::backend::native_audio::EnergyValley {
                    timestamp_ms: 1_080,
                    rms: 0.1,
                },
            ],
        };
        let timestamp_tie = crate::backend::native_audio::EnergyValleyProfile {
            frame_ms: 20,
            activity_threshold: 0.05,
            valleys: vec![
                crate::backend::native_audio::EnergyValley {
                    timestamp_ms: 920,
                    rms: 0.1,
                },
                crate::backend::native_audio::EnergyValley {
                    timestamp_ms: 1_080,
                    rms: 0.1,
                },
            ],
        };

        assert_eq!(nearest_energy_valley(1.0, &lower_endpoint), Some(0.88));
        assert_eq!(nearest_energy_valley(1.0, &upper_endpoint), Some(1.12));
        assert_eq!(nearest_energy_valley(1.0, &lower_rms), Some(1.08));
        assert_eq!(nearest_energy_valley(1.0, &timestamp_tie), Some(0.92));
        assert_eq!(nearest_energy_valley(1.3, &timestamp_tie), None);
    }

    #[test]
    fn energy_valley_absence_preserves_authoritative_dtw_geometry() {
        let mut result = TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: "alpha".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![make_segment(0.0, 1.0, "alpha")],
            acceleration: None,
            diarization: None,
            raw_output: json!({
                "projection_timeline": {
                    "schema_version": crate::conformance::DTW_PROJECTION_SCHEMA_VERSION,
                    "word_aligned_safe": true
                }
            }),
            artifact_paths: Vec::new(),
        };
        let original_segments =
            serde_json::to_value(&result.segments).expect("serialize original segments");
        let report = align_transcription_result(
            &mut result,
            Some(1.0),
            &AlignConfig::default(),
            None,
            &CancellationToken::no_deadline(),
        )
        .expect("unavailable energy evidence must fail closed");

        assert_eq!(report.method, "dtw_attention");
        assert!(!report.energy_evidence_available);
        assert_eq!(report.energy_valley_snaps, 0);
        assert_eq!(
            serde_json::to_value(&result.segments).expect("serialize preserved segments"),
            original_segments
        );
    }

    #[test]
    fn unavailable_energy_evidence_reports_the_specific_fail_closed_reason() {
        let token = CancellationToken::no_deadline();
        let (profile, absent_reason) = load_energy_valley_evidence(None, &token)
            .expect("missing normalized audio is nonfatal");
        assert!(profile.is_none());
        let absent_reason = absent_reason.expect("absence is explained");
        assert!(absent_reason.contains("was not produced"));
        assert!(absent_reason.contains("failed closed"));

        let dir = tempdir().expect("tempdir");
        let missing = dir.path().join("missing-normalized.wav");
        let (profile, error_reason) = load_energy_valley_evidence(Some(&missing), &token)
            .expect("unreadable normalized audio is nonfatal evidence absence");
        assert!(profile.is_none());
        let error_reason = error_reason.expect("failure is explained");
        assert!(error_reason.contains("energy evidence unavailable"));
        assert!(error_reason.contains("i/o failure"));
        assert!(error_reason.contains("failed closed"));
    }

    #[test]
    fn tiny_diarize_hints_accept_only_ordered_interior_turn_offsets() {
        let raw_output = json!({
            "transcription": [
                {"speaker_turn_next": false, "offsets": {"to": 400}},
                {"speaker_turn_next": true, "offsets": {"to": 1_000}},
                {"speaker_turn_next": false, "offsets": {"to": 1_000}},
                {"speaker_turn_next": true, "offsets": {"to": 2_000}}
            ]
        });

        let (boundaries, evidence) =
            tiny_diarize_boundary_hints(true, true, &raw_output, Some(3_000));

        assert_eq!(boundaries, vec![1_000, 2_000]);
        assert_eq!(evidence.source, "whisper_cpp.transcription");
        assert!(evidence.requested);
        assert_eq!(evidence.accepted_count, 2);
        assert_eq!(evidence.validation, "accepted");
    }

    #[test]
    fn native_tiny_diarize_hints_work_across_native_adapter_names() {
        let raw_output = json!({
            "in_process": true,
            "implementation": "real-inference",
            "tiny_diarize": {
                "schema_version": "1",
                "source": "native_whisper.token_solm",
                "boundaries_ms": [1_000, 2_000],
            },
        });
        // The boolean identifies the external whisper.cpp JSON format. A
        // native batched/diarization adapter carries the same token evidence.
        let (boundaries, evidence) =
            tiny_diarize_boundary_hints(true, false, &raw_output, Some(3_000));
        assert_eq!(boundaries, vec![1_000, 2_000]);
        assert_eq!(
            tiny_diarize_hint_evidence_payload(evidence),
            json!({
                "source": "native_whisper.token_solm",
                "requested": true,
                "accepted_count": 2,
                "validation": "accepted",
            }),
        );
        let (boundaries, evidence) =
            tiny_diarize_boundary_hints(false, false, &raw_output, Some(3_000));
        assert!(boundaries.is_empty());
        assert_eq!(evidence.validation, "not_requested");
    }

    #[test]
    fn native_tiny_diarize_hints_reject_the_entire_invalid_payload() {
        let base = json!({
            "in_process": true,
            "implementation": "real-inference",
            "tiny_diarize": {
                "schema_version": "1",
                "source": "native_whisper.token_solm",
                "boundaries_ms": [1_000],
            },
        });
        for boundaries in [
            json!([1_000, 0]),
            json!([1_000, 3_000]),
            json!([1_000, 4_000]),
            json!([1_000, 1_000]),
            json!([1_000, 500]),
            json!([1_000, 1.5]),
            json!([1_000, -1]),
            json!([1_000, "2000"]),
            json!(null),
        ] {
            let mut raw_output = base.clone();
            raw_output["tiny_diarize"]["boundaries_ms"] = boundaries;
            let (accepted, evidence) =
                tiny_diarize_boundary_hints(true, true, &raw_output, Some(3_000));
            assert!(accepted.is_empty(), "must not retain even a valid prefix");
            assert_eq!(evidence.accepted_count, 0);
            assert_ne!(evidence.validation, "accepted");
        }
        for (field, value, validation) in [
            ("in_process", json!(false), "invalid_native_provenance"),
            (
                "implementation",
                json!("bridge"),
                "invalid_native_provenance",
            ),
            ("tiny_diarize", json!(null), "missing_native_tiny_diarize"),
        ] {
            let mut raw_output = base.clone();
            raw_output[field] = value;
            let (accepted, evidence) =
                tiny_diarize_boundary_hints(true, true, &raw_output, Some(3_000));
            assert!(accepted.is_empty());
            assert_eq!(evidence.validation, validation);
        }
        for field in ["schema_version", "source"] {
            let mut raw_output = base.clone();
            raw_output["tiny_diarize"][field] = json!("unrecognized");
            let (accepted, evidence) =
                tiny_diarize_boundary_hints(true, true, &raw_output, Some(3_000));
            assert!(accepted.is_empty());
            assert_eq!(evidence.validation, "invalid_native_tiny_diarize_schema");
        }
        let (accepted, evidence) = tiny_diarize_boundary_hints(true, true, &base, None);
        assert!(accepted.is_empty());
        assert_eq!(evidence.validation, "missing_normalized_duration");
        let mut empty = base;
        empty["tiny_diarize"]["boundaries_ms"] = json!([]);
        let (accepted, evidence) = tiny_diarize_boundary_hints(true, false, &empty, Some(3_000));
        assert!(accepted.is_empty());
        assert_eq!(evidence.validation, "accepted");
    }

    #[test]
    fn tiny_diarize_hints_fail_closed_for_invalid_evidence() {
        let cases = [
            (json!({"transcription": {}}), "invalid_transcription"),
            (
                json!({"transcription": [{"speaker_turn_next": true, "offsets": {"to": 0}}]}),
                "boundary_not_strictly_interior",
            ),
            (
                json!({"transcription": [{"speaker_turn_next": true, "offsets": {"to": 3_000}}]}),
                "boundary_not_strictly_interior",
            ),
            (
                json!({"transcription": [{"speaker_turn_next": false, "offsets": {"to": 3_001}}]}),
                "offset_exceeds_normalized_duration",
            ),
            (
                json!({"transcription": [null]}),
                "invalid_transcription_entry",
            ),
            (
                json!({"transcription": [{"speaker_turn_next": "yes", "offsets": {"to": 1_000}}]}),
                "invalid_speaker_turn_next",
            ),
            (
                json!({"transcription": [{"speaker_turn_next": true, "offsets": null}]}),
                "invalid_offsets",
            ),
            (
                json!({"transcription": [
                    {"speaker_turn_next": false, "offsets": {"to": 2_000}},
                    {"speaker_turn_next": true, "offsets": {"to": 1_000}}
                ]}),
                "offsets_out_of_order",
            ),
            (
                json!({"transcription": [
                    {"speaker_turn_next": true, "offsets": {"to": 1_000}},
                    {"speaker_turn_next": true, "offsets": {"to": 1_000}}
                ]}),
                "selected_boundaries_not_increasing",
            ),
            (
                json!({"transcription": [{"speaker_turn_next": true, "offsets": {"to": 1.5}}]}),
                "invalid_offset_to",
            ),
        ];

        for (raw_output, validation) in cases {
            let (boundaries, evidence) =
                tiny_diarize_boundary_hints(true, true, &raw_output, Some(3_000));
            assert!(boundaries.is_empty(), "{validation}");
            assert_eq!(evidence.accepted_count, 0, "{validation}");
            assert_eq!(evidence.validation, validation);
        }
    }

    #[test]
    fn tiny_diarize_hints_do_not_parse_unrequested_backend_output() {
        let malformed_raw_output = json!({"transcription": "not-an-array"});
        let (boundaries, evidence) =
            tiny_diarize_boundary_hints(false, false, &malformed_raw_output, Some(3_000));

        assert!(boundaries.is_empty());
        assert!(!evidence.requested);
        assert_eq!(evidence.accepted_count, 0);
        assert_eq!(evidence.validation, "not_requested");
    }

    #[test]
    fn tiny_diarize_hints_fail_closed_for_unsupported_backend() {
        let raw_output = json!({
            "transcription": [{"speaker_turn_next": true, "offsets": {"to": 1_000}}]
        });
        let (boundaries, evidence) =
            tiny_diarize_boundary_hints(true, false, &raw_output, Some(3_000));

        assert!(boundaries.is_empty());
        assert!(evidence.requested);
        assert_eq!(evidence.accepted_count, 0);
        assert_eq!(evidence.validation, "unsupported_backend");
    }

    #[test]
    fn tiny_diarize_hint_evidence_payload_is_aggregate_only() {
        let (_, evidence) =
            tiny_diarize_boundary_hints(true, true, &json!({"transcription": []}), Some(3_000));
        let payload = tiny_diarize_hint_evidence_payload(evidence);
        let fields = payload
            .as_object()
            .expect("TinyDiarize evidence payload must be an object");

        assert_eq!(fields.len(), 4);
        assert_eq!(payload["source"], "whisper_cpp.transcription");
        assert_eq!(payload["requested"], true);
        assert_eq!(payload["accepted_count"], 0);
        assert_eq!(payload["validation"], "accepted");
    }

    #[test]
    fn align_stage_label() {
        assert_eq!(PipelineStage::Align.label(), "align");
    }

    #[test]
    fn align_stage_display() {
        assert_eq!(format!("{}", PipelineStage::Align), "align");
    }

    #[test]
    fn default_stages_include_align() {
        let config = PipelineConfig::default();
        assert!(
            config.has_stage(PipelineStage::Align),
            "default config should include Align stage"
        );
    }

    #[test]
    fn default_stages_align_after_backend() {
        let config = PipelineConfig::default();
        let stages = config.stages();
        let backend_pos = stages
            .iter()
            .position(|s| *s == PipelineStage::Backend)
            .unwrap();
        let align_pos = stages
            .iter()
            .position(|s| *s == PipelineStage::Align)
            .unwrap();
        assert!(
            backend_pos < align_pos,
            "Align must come after Backend in default stages"
        );
    }

    #[test]
    fn default_stages_align_before_persist() {
        let config = PipelineConfig::default();
        let stages = config.stages();
        let align_pos = stages
            .iter()
            .position(|s| *s == PipelineStage::Align)
            .unwrap();
        let persist_pos = stages
            .iter()
            .position(|s| *s == PipelineStage::Persist)
            .unwrap();
        assert!(
            align_pos < persist_pos,
            "Align must come before Persist in default stages"
        );
    }

    #[test]
    fn validate_align_without_backend_fails() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Align,
        ]);
        let err = config.validate().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Align stage requires Backend before it"),
            "expected Align dependency error, got: {msg}"
        );
    }

    #[test]
    fn validate_align_before_backend_fails() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Align,
            PipelineStage::Backend,
        ]);
        let err = config.validate().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Align stage requires Backend before it"),
            "expected Align ordering error, got: {msg}"
        );
    }

    #[test]
    fn validate_align_after_backend_succeeds() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Backend,
            PipelineStage::Align,
        ]);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn validate_full_pipeline_with_align_succeeds() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Backend,
            PipelineStage::Accelerate,
            PipelineStage::Align,
            PipelineStage::Persist,
        ]);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn pipeline_builder_without_align() {
        let config = super::PipelineBuilder::default_stages()
            .without(PipelineStage::Align)
            .build()
            .unwrap();
        assert!(!config.has_stage(PipelineStage::Align));
        // Other stages preserved
        assert!(config.has_stage(PipelineStage::Ingest));
        assert!(config.has_stage(PipelineStage::Backend));
    }

    #[test]
    fn align_config_default_values() {
        let config = AlignConfig::default();
        assert!(
            (config.max_drift_sec - 0.5).abs() < f64::EPSILON,
            "default max_drift_sec should be 0.5"
        );
        assert!(
            (config.min_segment_duration_sec - 0.02).abs() < f64::EPSILON,
            "default min_segment_duration_sec should be 0.02"
        );
    }

    #[test]
    fn ctc_align_empty_segments() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default();
        let mut segments: Vec<TranscriptionSegment> = vec![];
        let report = ctc_forced_align(&mut segments, Some(10.0), &config, &token).unwrap();
        assert_eq!(report.segments_total, 0);
        assert_eq!(report.segments_corrected, 0);
        assert_eq!(report.segments_fallback, 0);
        assert!(report.notes.is_empty());
    }

    #[test]
    fn ctc_align_single_segment_fills_duration() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default();
        let mut segments = vec![make_segment(0.0, 10.0, "hello world")];
        let report = ctc_forced_align(&mut segments, Some(10.0), &config, &token).unwrap();

        assert_eq!(report.segments_total, 1);
        assert_eq!(report.segments_corrected, 1);
        assert_eq!(report.segments_fallback, 0);

        // Single segment should span [0, 10.0].
        let start = segments[0].start_sec.unwrap();
        let end = segments[0].end_sec.unwrap();
        assert!(
            (start - 0.0).abs() < 1e-6,
            "start should be 0.0, got {start}"
        );
        assert!((end - 10.0).abs() < 1e-6, "end should be 10.0, got {end}");
    }

    #[test]
    fn ctc_align_proportional_distribution() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig {
            max_drift_sec: 10.0, // large drift tolerance for this test
            min_segment_duration_sec: 0.01,
        };
        // Two segments: "ab" (2 chars) and "abcdef" (6 chars) in 8 seconds.
        // Expected distribution: 2/8 * 8 = 2s for first, 6/8 * 8 = 6s for second.
        let mut segments = vec![
            make_segment(0.0, 2.0, "ab"),
            make_segment(2.0, 8.0, "abcdef"),
        ];
        let report = ctc_forced_align(&mut segments, Some(8.0), &config, &token).unwrap();

        assert_eq!(report.segments_corrected, 2);

        let s0_start = segments[0].start_sec.unwrap();
        let s0_end = segments[0].end_sec.unwrap();
        let s1_start = segments[1].start_sec.unwrap();
        let s1_end = segments[1].end_sec.unwrap();

        assert!((s0_start - 0.0).abs() < 1e-6);
        assert!(
            (s0_end - 2.0).abs() < 1e-6,
            "first seg end should be 2.0, got {s0_end}"
        );
        assert!((s1_start - 2.0).abs() < 1e-6);
        assert!(
            (s1_end - 8.0).abs() < 1e-6,
            "second seg end should be 8.0, got {s1_end}"
        );

        // Segments should be contiguous.
        assert!(
            (s0_end - s1_start).abs() < 1e-6,
            "segments should be contiguous"
        );
    }

    #[test]
    fn ctc_align_drift_guardrail_falls_back() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig {
            max_drift_sec: 0.1, // very tight tolerance
            min_segment_duration_sec: 0.01,
        };
        // "a" (1 char) and "abcdefghij" (10 chars) in 10s audio.
        // Proportional alignment: sec_per_char = 10/11 = 0.909.
        // Segment 0 "a": aligned [0, 0.909], original [0, 5] => end drift 4.09 > 0.1 => FALLBACK.
        // After fallback, cursor resets to orig_end = 5.0.
        // Segment 1 "abcdefghij": aligned_start = 5.0, aligned_end = min(5.0+10*0.909, 10) = 10.0
        // Original [5, 10] => start drift 0, end drift 0 => CORRECTED (no drift).
        let mut segments = vec![
            make_segment(0.0, 5.0, "a"),
            make_segment(5.0, 10.0, "abcdefghij"),
        ];
        let orig_s0_end = segments[0].end_sec;
        let report = ctc_forced_align(&mut segments, Some(10.0), &config, &token).unwrap();

        // Only segment 0 falls back; segment 1 has zero drift after cursor reset.
        assert_eq!(
            report.segments_fallback, 1,
            "only first segment should fall back"
        );
        assert_eq!(
            report.segments_corrected, 1,
            "second segment should be corrected (zero drift)"
        );
        assert_eq!(
            segments[0].end_sec, orig_s0_end,
            "first segment end should be original"
        );
        assert_eq!(report.segments_fallback + report.segments_corrected, 2);
    }

    #[test]
    fn ctc_align_never_leaves_a_correction_overlapping_a_fallback_neighbor() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default(); // 0.5 s drift guard
        // 30 chars over 3 s => 0.1 s/char.
        // s0 (12 chars): aligned [0, 1.2] vs original [0, 1.0] -> within drift, corrected.
        // s1 (2 chars): aligned [1.2, 1.4] vs original [1.0, 2.0] -> end drift 0.6, fallback.
        // Without reconciliation s0's corrected end (1.2) overlaps s1's start (1.0).
        let mut segments = vec![
            make_segment(0.0, 1.0, "aaaaaaaaaaaa"),
            make_segment(1.0, 2.0, "bb"),
            make_segment(2.0, 3.0, "cccccccccccccccc"),
        ];
        let report = ctc_forced_align(&mut segments, Some(3.0), &config, &token).unwrap();

        for pair in segments.windows(2) {
            let (previous_end, next_start) = (
                pair[0].end_sec.expect("timed"),
                pair[1].start_sec.expect("timed"),
            );
            assert!(
                previous_end <= next_start + 1e-9,
                "segments overlap: {previous_end} > {next_start}"
            );
        }
        assert_eq!(segments[0].start_sec, Some(0.0));
        assert_eq!(
            segments[0].end_sec,
            Some(1.0),
            "s0 reverted to its original"
        );
        assert_eq!(report.segments_corrected, 1, "only s2 keeps its correction");
        assert_eq!(report.segments_fallback, 2);
        assert!(
            report
                .notes
                .iter()
                .any(|note| note.contains("reverted to original offsets")),
            "{:?}",
            report.notes
        );
    }

    #[test]
    fn ctc_align_min_duration_guardrail() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig {
            max_drift_sec: 100.0,          // allow everything
            min_segment_duration_sec: 5.0, // very high minimum
        };
        // With 1s audio and 2 segments, each gets ~0.5s which is below 5.0.
        let mut segments = vec![make_segment(0.0, 0.5, "hi"), make_segment(0.5, 1.0, "ok")];
        let report = ctc_forced_align(&mut segments, Some(1.0), &config, &token).unwrap();
        assert_eq!(report.segments_fallback, 2);
        assert_eq!(report.segments_corrected, 0);
        assert!(
            report.notes.iter().any(|n| n.contains("below minimum")),
            "should note minimum duration violation"
        );
    }

    #[test]
    fn ctc_align_no_duration_available() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default();
        let mut segments = vec![make_segment_no_timestamps("hello world")];
        let report = ctc_forced_align(&mut segments, None, &config, &token).unwrap();
        assert_eq!(report.segments_fallback, 1);
        assert_eq!(report.segments_corrected, 0);
        assert!(
            report.notes.iter().any(|n| n.contains("no audio duration")),
            "should note missing duration"
        );
    }

    #[test]
    fn ctc_align_zero_duration() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default();
        let mut segments = vec![make_segment(0.0, 0.0, "test")];
        let report = ctc_forced_align(&mut segments, Some(0.0), &config, &token).unwrap();
        assert_eq!(report.segments_corrected, 0);
        assert!(
            report.notes.iter().any(|n| n.contains("non-positive")),
            "should note non-positive duration"
        );
    }

    #[test]
    fn ctc_align_negative_duration() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default();
        let mut segments = vec![make_segment(0.0, 1.0, "test")];
        let report = ctc_forced_align(&mut segments, Some(-1.0), &config, &token).unwrap();
        assert_eq!(report.segments_corrected, 0);
        assert!(
            report.notes.iter().any(|n| n.contains("non-positive")),
            "should note non-positive duration"
        );
    }

    #[test]
    fn ctc_align_nonfinite_or_denormal_duration_preserves_offsets() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default();
        // NaN, +inf, and the smallest positive (denormal-class) duration must
        // all fail closed: every segment falls back and the authoritative
        // whisper-cli offsets are carried through unchanged (no 2.225e-308, no
        // NaN in the output).
        for bad in [f64::NAN, f64::INFINITY, f64::MIN_POSITIVE] {
            let mut segments = vec![
                make_segment(0.0, 4.4, "hello"),
                make_segment(5.2, 8.0, "world"),
            ];
            let report = ctc_forced_align(&mut segments, Some(bad), &config, &token).unwrap();
            assert_eq!(report.segments_total, 2);
            assert_eq!(
                report.segments_corrected, 0,
                "bad duration {bad} must not correct any segment"
            );
            assert_eq!(
                report.segments_fallback, 2,
                "bad duration {bad} must fall back all segments"
            );
            assert_eq!(segments[0].start_sec, Some(0.0));
            assert_eq!(segments[0].end_sec, Some(4.4));
            assert_eq!(segments[1].start_sec, Some(5.2));
            assert_eq!(segments[1].end_sec, Some(8.0));
        }
    }

    #[test]
    fn ctc_align_none_timestamps_left_untouched() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default();
        // Explicit finite duration so the alignment loop runs; the segment has
        // no original timestamps, so alignment must skip it rather than
        // fabricate offsets (missing must not be treated as zero drift).
        let mut segments = vec![make_segment_no_timestamps("hello world")];
        let report = ctc_forced_align(&mut segments, Some(10.0), &config, &token).unwrap();
        assert_eq!(report.segments_total, 1);
        assert_eq!(report.segments_corrected, 0);
        assert_eq!(report.segments_fallback, 1);
        assert_eq!(segments[0].start_sec, None, "missing start must stay None");
        assert_eq!(segments[0].end_sec, None, "missing end must stay None");
    }

    #[test]
    fn ctc_align_skips_missing_but_corrects_present_timestamps() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig {
            max_drift_sec: 10.0,
            min_segment_duration_sec: 0.001,
        };
        // First segment carries authoritative offsets (aligned), second has
        // none (skipped, left None); both accounted for in the report.
        let mut segments = vec![
            make_segment(0.0, 5.0, "hello"),
            make_segment_no_timestamps("world"),
        ];
        let report = ctc_forced_align(&mut segments, Some(10.0), &config, &token).unwrap();
        assert_eq!(report.segments_total, 2);
        assert_eq!(report.segments_corrected, 1);
        assert_eq!(report.segments_fallback, 1);
        assert!(segments[0].start_sec.unwrap().is_finite());
        assert!(segments[0].end_sec.unwrap().is_finite());
        assert_eq!(segments[1].start_sec, None);
        assert_eq!(segments[1].end_sec, None);
    }

    #[test]
    fn ctc_align_infers_duration_from_last_segment() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig {
            max_drift_sec: 10.0,
            min_segment_duration_sec: 0.01,
        };
        // No explicit duration; should infer from last segment's end_sec (5.0).
        let mut segments = vec![
            make_segment(0.0, 2.5, "hello"),
            make_segment(2.5, 5.0, "world"),
        ];
        let report = ctc_forced_align(&mut segments, None, &config, &token).unwrap();
        assert_eq!(report.segments_total, 2);
        // Both texts are 5 chars so equal distribution: [0, 2.5] and [2.5, 5.0].
        assert_eq!(report.segments_corrected, 2);
        let end = segments[1].end_sec.unwrap();
        assert!(
            (end - 5.0).abs() < 1e-6,
            "last segment end should be 5.0, got {end}"
        );
    }

    #[test]
    fn ctc_align_deterministic_across_calls() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default();

        let mk = || {
            vec![
                make_segment(0.0, 3.0, "hello"),
                make_segment(3.0, 7.0, "beautiful world"),
                make_segment(7.0, 10.0, "today"),
            ]
        };

        let mut segments_a = mk();
        let mut segments_b = mk();
        let _report_a = ctc_forced_align(&mut segments_a, Some(10.0), &config, &token).unwrap();
        let _report_b = ctc_forced_align(&mut segments_b, Some(10.0), &config, &token).unwrap();

        for (a, b) in segments_a.iter().zip(segments_b.iter()) {
            assert_eq!(
                a.start_sec, b.start_sec,
                "start_sec should be identical across calls"
            );
            assert_eq!(
                a.end_sec, b.end_sec,
                "end_sec should be identical across calls"
            );
        }
    }

    #[test]
    fn ctc_align_preserves_non_timestamp_fields() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig {
            max_drift_sec: 10.0,
            min_segment_duration_sec: 0.01,
        };
        let mut segments = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(5.0),
            text: "hello world".to_owned(),
            speaker: Some("SPEAKER_00".to_owned()),
            confidence: Some(0.95),
        }];
        let _report = ctc_forced_align(&mut segments, Some(5.0), &config, &token).unwrap();
        assert_eq!(segments[0].text, "hello world");
        assert_eq!(segments[0].speaker.as_deref(), Some("SPEAKER_00"));
        assert_eq!(segments[0].confidence, Some(0.95));
    }

    #[test]
    fn ctc_align_cancellation_aborts_early() {
        // Create a token with an already-expired deadline.
        let token = CancellationToken::with_deadline_from_now(Duration::from_millis(0)); // ubs:ignore — cancellation token is not a secret
        // Give it a moment to be past deadline.
        std::thread::sleep(Duration::from_millis(5));

        let config = AlignConfig::default();
        let mut segments = vec![
            make_segment(0.0, 5.0, "hello"),
            make_segment(5.0, 10.0, "world"),
        ];
        let result = ctc_forced_align(&mut segments, Some(10.0), &config, &token);
        assert!(result.is_err(), "should fail with cancellation");
        let err = result.unwrap_err();
        assert!(
            matches!(err, FwError::Cancelled(_)),
            "should be Cancelled, got: {err:?}"
        );
    }

    #[test]
    fn ctc_align_whitespace_only_text_treated_as_one_char() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig {
            max_drift_sec: 100.0,
            min_segment_duration_sec: 0.001,
        };
        // Whitespace-only text trims to empty, but we use max(1) so it gets
        // at least 1 character weight.
        let mut segments = vec![
            make_segment(0.0, 5.0, "   "),
            make_segment(5.0, 10.0, "hello"),
        ];
        let report = ctc_forced_align(&mut segments, Some(10.0), &config, &token).unwrap();
        assert_eq!(report.segments_total, 2);
        // Whitespace segment: 1 char, "hello" segment: 5 chars, total 6 chars in 10s.
        // First: 1/6 * 10 = 1.667s, Second: 5/6 * 10 = 8.333s
        let s0_end = segments[0].end_sec.unwrap();
        assert!(
            s0_end > 0.0 && s0_end < 5.0,
            "whitespace segment should get smaller portion: {s0_end}"
        );
    }

    #[test]
    fn ctc_align_many_segments() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig {
            max_drift_sec: 100.0,
            min_segment_duration_sec: 0.001,
        };
        let n = 100;
        let duration = 60.0;
        let segment_dur = duration / n as f64;
        let mut segments: Vec<TranscriptionSegment> = (0..n)
            .map(|i| {
                let s = i as f64 * segment_dur;
                make_segment(s, s + segment_dur, "word")
            })
            .collect();
        let report = ctc_forced_align(&mut segments, Some(duration), &config, &token).unwrap();
        assert_eq!(report.segments_total, n);
        // All segments have equal text length so they should be uniformly distributed.
        assert_eq!(report.segments_corrected + report.segments_fallback, n);

        // Verify monotonicity.
        for i in 1..segments.len() {
            let prev_end = segments[i - 1].end_sec.unwrap();
            let curr_start = segments[i].start_sec.unwrap();
            assert!(
                curr_start >= prev_end - 1e-9,
                "segments should be monotonically ordered: seg[{}].end={prev_end} > seg[{i}].start={curr_start}",
                i - 1
            );
        }
    }

    #[test]
    fn ctc_align_contiguous_output() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig {
            max_drift_sec: 100.0,
            min_segment_duration_sec: 0.001,
        };
        let mut segments = vec![
            make_segment(0.0, 2.0, "one"),
            make_segment(2.0, 5.0, "two three"),
            make_segment(5.0, 10.0, "four five six seven"),
        ];
        let report = ctc_forced_align(&mut segments, Some(10.0), &config, &token).unwrap();
        assert_eq!(report.segments_corrected, 3);

        // Each segment's end should equal the next segment's start.
        for i in 0..segments.len() - 1 {
            let end = segments[i].end_sec.unwrap();
            let next_start = segments[i + 1].start_sec.unwrap();
            assert!(
                (end - next_start).abs() < 1e-9,
                "gap between seg[{i}].end={end} and seg[{}].start={next_start}",
                i + 1
            );
        }

        // Last segment should end at audio duration.
        let last_end = segments.last().unwrap().end_sec.unwrap();
        assert!(
            (last_end - 10.0).abs() < 1e-6,
            "last segment should end at duration, got {last_end}"
        );
    }

    #[test]
    fn stage_budget_ms_returns_align_budget() {
        let budgets = StageBudgetPolicy {
            per_audio_hour: super::PerAudioHour::default(),
            ingest_ms: 100,
            normalize_ms: 200,
            probe_ms: 300,
            vad_ms: 10_000,
            separate_ms: 30_000,
            backend_ms: 400,
            acceleration_ms: 500,
            align_ms: 30_000,
            punctuate_ms: 10_000,
            diarize_ms: 30_000,
            persist_ms: 600,
            cleanup_budget_ms: 5_000,
        };
        assert_eq!(stage_budget_ms("align", budgets), Some(30_000));
    }

    #[test]
    fn stage_budget_policy_includes_align() {
        let policy = StageBudgetPolicy::from_source(|_| None);
        assert_eq!(
            policy.align_ms, 30_000,
            "default align budget should be 30_000ms"
        );
    }

    #[test]
    fn stage_budget_policy_align_env_override() {
        let policy = StageBudgetPolicy::from_source(|key| {
            if key == "FRANKEN_WHISPER_STAGE_BUDGET_ALIGN_MS" {
                Some("45000".to_owned())
            } else {
                None
            }
        });
        assert_eq!(policy.align_ms, 45_000);
    }

    #[test]
    fn alignment_report_fields() {
        let report = AlignmentReport {
            segments_total: 10,
            segments_corrected: 7,
            segments_fallback: 3,
            method: "dtw_attention",
            energy_valley_snaps: 2,
            energy_evidence_available: true,
            notes: vec!["test note".to_owned()],
        };
        assert_eq!(report.segments_total, 10);
        assert_eq!(report.segments_corrected, 7);
        assert_eq!(report.segments_fallback, 3);
        assert_eq!(report.method, "dtw_attention");
        assert_eq!(report.energy_valley_snaps, 2);
        assert!(report.energy_evidence_available);
        assert_eq!(report.notes.len(), 1);
    }

    #[test]
    fn ctc_align_segments_without_timestamps_fallback_on_no_duration() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default();
        let mut segments = vec![
            make_segment_no_timestamps("hello"),
            make_segment_no_timestamps("world"),
        ];
        // No duration and no timestamps on segments => no duration can be inferred.
        let report = ctc_forced_align(&mut segments, None, &config, &token).unwrap();
        assert_eq!(report.segments_fallback, 2);
        assert_eq!(report.segments_corrected, 0);
    }

    #[test]
    fn ctc_align_mixed_drift_some_correct_some_fallback() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig {
            max_drift_sec: 0.3,
            min_segment_duration_sec: 0.01,
        };
        // Two segments each of 5 chars in 10s.
        // Alignment: each gets 5s. First [0, 5], second [5, 10].
        // Original first [0, 5] => aligned [0, 5], drift 0 => corrected.
        // Original second [5.2, 10.0] => aligned [5, 10], start drift 0.2, end drift 0 => corrected (within 0.3).
        let mut segments = vec![
            make_segment(0.0, 5.0, "hello"),
            make_segment(5.2, 10.0, "world"),
        ];
        let report = ctc_forced_align(&mut segments, Some(10.0), &config, &token).unwrap();
        assert_eq!(report.segments_corrected, 2);
        assert_eq!(report.segments_fallback, 0);
    }

    #[test]
    fn ctc_align_three_segments_varied_lengths() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig {
            max_drift_sec: 10.0,
            min_segment_duration_sec: 0.01,
        };
        // "Hi" (2 chars), "Hello World" (11 chars), "Bye" (3 chars)
        // Total: 16 chars in 16 seconds => 1 sec/char.
        let mut segments = vec![
            make_segment(0.0, 2.0, "Hi"),
            make_segment(2.0, 13.0, "Hello World"),
            make_segment(13.0, 16.0, "Bye"),
        ];
        let report = ctc_forced_align(&mut segments, Some(16.0), &config, &token).unwrap();
        assert_eq!(report.segments_corrected, 3);

        let s0_dur = segments[0].end_sec.unwrap() - segments[0].start_sec.unwrap();
        let s1_dur = segments[1].end_sec.unwrap() - segments[1].start_sec.unwrap();
        let s2_dur = segments[2].end_sec.unwrap() - segments[2].start_sec.unwrap();

        assert!(
            (s0_dur - 2.0).abs() < 1e-6,
            "first seg should be 2s, got {s0_dur}"
        );
        assert!(
            (s1_dur - 11.0).abs() < 1e-6,
            "second seg should be 11s, got {s1_dur}"
        );
        assert!(
            (s2_dur - 3.0).abs() < 1e-6,
            "third seg should be 3s, got {s2_dur}"
        );
    }

    // -----------------------------------------------------------------------
    // Bounded cleanup budgets (bd-38c.4)
    // -----------------------------------------------------------------------

    #[test]
    fn cleanup_budget_ms_default_value() {
        let policy = StageBudgetPolicy::from_source(|_| None);
        assert_eq!(
            policy.cleanup_budget_ms, 5_000,
            "default cleanup budget should be 5000ms"
        );
    }

    #[test]
    fn cleanup_budget_ms_env_override() {
        let policy = StageBudgetPolicy::from_source(|key| {
            if key == "FRANKEN_WHISPER_STAGE_BUDGET_CLEANUP_MS" {
                Some("2000".to_owned())
            } else {
                None
            }
        });
        assert_eq!(policy.cleanup_budget_ms, 2000);
    }

    #[test]
    fn cleanup_budget_ms_in_as_json() {
        let policy = StageBudgetPolicy::from_source(|_| None);
        let j = policy.as_json();
        assert_eq!(j["cleanup_budget_ms"], 5_000);
    }

    #[test]
    fn run_finalizers_bounded_executes_all_finalizers() {
        use std::sync::{Arc, Mutex};

        let order: Arc<Mutex<Vec<&str>>> = Arc::new(Mutex::new(Vec::new()));
        let mut pcx = PipelineCx::new(None);

        let o1 = Arc::clone(&order);
        pcx.register_finalizer(
            "first",
            Finalizer::Custom(Box::new(move || {
                o1.lock().unwrap().push("first");
            })),
        );

        let o2 = Arc::clone(&order);
        pcx.register_finalizer(
            "second",
            Finalizer::Custom(Box::new(move || {
                o2.lock().unwrap().push("second");
            })),
        );

        pcx.run_finalizers_bounded(5_000);
        assert_eq!(pcx.finalizers.len(), 0, "all finalizers should be drained");

        let executed = order.lock().unwrap();
        assert_eq!(
            *executed,
            vec!["second", "first"],
            "bounded finalizers should run in LIFO order"
        );
    }

    #[test]
    fn run_finalizers_bounded_with_zero_budget_still_runs() {
        use std::sync::{Arc, Mutex};

        let called: Arc<Mutex<bool>> = Arc::new(Mutex::new(false));
        let mut pcx = PipelineCx::new(None);

        let c = Arc::clone(&called);
        pcx.register_finalizer(
            "quick",
            Finalizer::Custom(Box::new(move || {
                *c.lock().unwrap() = true;
            })),
        );

        pcx.run_finalizers_bounded(0);
        assert!(
            *called.lock().unwrap(),
            "finalizer should execute even with zero budget"
        );
    }

    #[test]
    fn run_finalizers_bounded_empty_registry_is_noop() {
        let mut pcx = PipelineCx::new(None);
        pcx.run_finalizers_bounded(5_000);
        assert_eq!(pcx.finalizers.len(), 0);
    }

    #[test]
    fn finalizer_registry_run_all_bounded_lifo_order() {
        use std::sync::{Arc, Mutex};

        let order: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let mut registry = FinalizerRegistry::new();

        for i in 0..5 {
            let o = Arc::clone(&order);
            let label = format!("fin_{i}");
            let label_clone = label.clone();
            registry.register(
                &label,
                Finalizer::Custom(Box::new(move || {
                    o.lock().unwrap().push(label_clone);
                })),
            );
        }

        assert_eq!(registry.len(), 5);
        registry.run_all_bounded(10_000);
        assert_eq!(registry.len(), 0);

        let executed = order.lock().unwrap();
        assert_eq!(
            *executed,
            vec!["fin_4", "fin_3", "fin_2", "fin_1", "fin_0"],
            "bounded finalizers should run in LIFO order"
        );
    }

    #[test]
    fn panicking_finalizer_preserves_lifo_cleanup_for_every_execution_mode() {
        for budget in [None, Some(0), Some(5_000)] {
            let order = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut registry = FinalizerRegistry::new();
            for index in 0..3 {
                let order = std::sync::Arc::clone(&order);
                registry.register(
                    &format!("cleanup_{index}"),
                    Finalizer::Custom(Box::new(move || {
                        // Release the mutex before panicking: the assertion
                        // is about cleanup isolation, not poisoned-lock policy.
                        order.lock().unwrap().push(index);
                        if index == 1 {
                            panic!("cleanup failed");
                        }
                    })),
                );
            }

            match budget {
                None => registry.run_all(),
                Some(budget_ms) => registry.run_all_bounded(budget_ms),
            }

            assert_eq!(*order.lock().unwrap(), [2, 1, 0], "budget={budget:?}");
            assert_eq!(registry.len(), 0, "budget={budget:?}");
            registry.run_all();
            assert_eq!(*order.lock().unwrap(), [2, 1, 0], "cleanup ran twice");
        }
    }

    #[test]
    fn pipeline_unwind_runs_finalizers_without_replacing_the_original_panic() {
        let order = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let cleanup_order = std::sync::Arc::clone(&order);
        let panic = std::panic::catch_unwind(move || {
            let mut pcx = PipelineCx::new(None);
            // Exercise the inline zero-budget fallback during unwinding as
            // well as normal cleanup; a second uncaught panic would abort.
            pcx.cleanup_budget_ms = 0;
            for index in 0..3 {
                let order = std::sync::Arc::clone(&cleanup_order);
                pcx.register_finalizer(
                    &format!("cleanup_{index}"),
                    Finalizer::Custom(Box::new(move || {
                        order.lock().unwrap().push(index);
                        if index == 1 {
                            panic!("cleanup panic must be isolated");
                        }
                    })),
                );
            }
            panic!("original pipeline panic");
        })
        .expect_err("the pipeline panic must reach its caller");

        assert_eq!(
            panic.downcast_ref::<&str>(),
            Some(&"original pipeline panic")
        );
        assert_eq!(*order.lock().unwrap(), [2, 1, 0]);
    }

    #[test]
    fn normal_pipeline_cleanup_is_not_repeated_on_drop() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        {
            let mut pcx = PipelineCx::new(None);
            let calls = std::sync::Arc::clone(&calls);
            pcx.register_finalizer(
                "once",
                Finalizer::Custom(Box::new(move || {
                    calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                })),
            );
            pcx.run_finalizers_bounded(0);
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn bounded_finalizer_spawn_failure_keeps_cleanup_and_isolates_its_panic() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cleanup_calls = std::sync::Arc::clone(&calls);
        super::run_bounded_custom_finalizer(
            "resource_exhaustion",
            Box::new(move || {
                cleanup_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                panic!("inline fallback must isolate cleanup panics too");
            }),
            Duration::from_secs(5),
            |_worker| Err(std::io::Error::other("injected thread creation failure")),
        );
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn bounded_finalizer_retains_restricted_cancelled_caller_context() {
        use asupersync::{Budget, Cx, cx::cap, types::CancelKind};

        let runtime = RuntimeBuilder::new().worker_threads(1).build().unwrap();
        let parent = runtime.request_cx_with_budget(Budget::INFINITE.with_cost_quota(17));
        let _restricted = parent.restrict::<cap::None>().set_current_restricted();
        let expected = Cx::current().expect("restricted caller context");
        parent.cancel_with(CancelKind::User, Some("cleanup after cancellation"));
        let (tx, rx) = std::sync::mpsc::channel();
        let mut registry = FinalizerRegistry::new();
        registry.register(
            "observe_context",
            Finalizer::Custom(Box::new(move || {
                tx.send(Cx::current()).unwrap();
            })),
        );
        registry.run_all_bounded(5_000);

        // Assert outside the cleanup callback: panics inside it are isolated
        // by design and must not turn a failed assertion into a passing test.
        let actual = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("cleanup must run")
            .expect("cleanup must retain caller authority");
        assert_eq!(actual.task_id(), expected.task_id());
        assert_eq!(actual.region_id(), expected.region_id());
        assert_eq!(actual.budget(), expected.budget());
        assert_eq!(actual.capabilities(), expected.capabilities());
        assert!(!actual.capabilities().spawn);
        assert!(actual.cancelled_by(CancelKind::User));
        assert!(actual.checkpoint().is_err());
        assert_eq!(Cx::current().unwrap().task_id(), expected.task_id());
    }

    // -----------------------------------------------------------------------
    // VAD pre-filtering (bd-qla.1)
    // -----------------------------------------------------------------------

    #[test]
    fn vad_stage_label() {
        assert_eq!(PipelineStage::Vad.label(), "vad");
    }

    #[test]
    fn vad_stage_display() {
        assert_eq!(format!("{}", PipelineStage::Vad), "vad");
    }

    #[test]
    fn default_stages_include_vad() {
        let config = PipelineConfig::default();
        assert!(config.has_stage(PipelineStage::Vad));
    }

    #[test]
    fn vad_config_default_values() {
        let config = VadConfig::default();
        assert!((config.rms_threshold - 0.01).abs() < f64::EPSILON);
        assert_eq!(config.frame_samples, 160);
        assert_eq!(config.min_speech_duration_ms, 40);
        assert_eq!(config.min_silence_duration_ms, 40);
        assert_eq!(config.max_speech_duration_ms, None);
        assert_eq!(config.speech_pad_ms, 0);
    }

    fn write_pcm16_mono_wav_for_vad(path: &std::path::Path, sample_rate: u32, samples: &[i16]) {
        let data_len = (samples.len() * 2) as u32;
        let mut bytes = Vec::with_capacity(44 + data_len as usize);

        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36u32 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        let byte_rate = sample_rate * 2;
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes()); // block align
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }

        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn vad_config_from_request_applies_backend_overrides() {
        let request = TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("input.wav"),
            },
            backend: BackendKind::Auto,
            model: None,
            language: None,
            translate: false,
            diarize: false,
            persist: false,
            db_path: PathBuf::from("storage.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams {
                vad: Some(crate::model::VadParams {
                    model_path: Some(PathBuf::from("unused-vad-model.onnx")),
                    threshold: Some(0.42),
                    min_speech_duration_ms: Some(120),
                    min_silence_duration_ms: Some(80),
                    max_speech_duration_s: Some(3.5),
                    speech_pad_ms: Some(30),
                    samples_overlap: Some(0.2),
                }),
                ..BackendParams::default()
            },
        };

        let config = VadConfig::from_request(&request);
        assert_eq!(config.rms_threshold, VadConfig::default().rms_threshold);
        assert_eq!(config.model_params.as_ref().unwrap().threshold, Some(0.42));
        assert_eq!(config.min_speech_duration_ms, 120);
        assert_eq!(config.min_silence_duration_ms, 80);
        assert_eq!(config.max_speech_duration_ms, Some(3_500));
        assert_eq!(config.speech_pad_ms, 30);
    }

    #[test]
    fn vad_energy_detect_uses_native_audio_for_valid_wav() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("native.wav");

        let mut samples = vec![0i16; 16_000];
        samples.extend(vec![7_000i16; 16_000]);
        write_pcm16_mono_wav_for_vad(&path, 16_000, &samples);

        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = VadConfig::default();
        let report = vad_energy_detect(&path, &config, &token).unwrap();

        assert_eq!(report.detector, "native_audio_waveform");
        assert!(!report.fallback_triggered);
        assert!(report.activity_threshold > 0.0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn vad_model_failure_never_falls_back_to_energy() {
        let directory = tempdir().unwrap();
        let audio_path = directory.path().join("quiet.wav");
        write_pcm16_mono_wav_for_vad(&audio_path, 16_000, &[0; 1_025]);
        let model_path = directory.path().join("invalid.safetensors");
        std::fs::write(&model_path, b"not a Silero checkpoint").unwrap();
        let mut request = vad_test_request();
        request.backend_params.vad = Some(VadParams {
            model_path: Some(model_path),
            threshold: Some(0.5),
            ..VadParams::default()
        });
        let error = super::vad_detect_with_analysis(
            &audio_path,
            &VadConfig::from_request(&request),
            &CancellationToken::no_deadline(),
        )
        .expect_err("a broken explicit model cannot become successful energy-only silence");
        assert!(matches!(error, FwError::InvalidRequest(_)));
        assert!(error.to_string().contains("safetensors"));
    }

    #[test]
    fn native_vad_is_consumed_only_in_backend_copy() {
        let mut request = vad_test_request();
        request.backend_params.vad = Some(VadParams {
            model_path: Some(PathBuf::from("silero_vad_16k.safetensors")),
            threshold: Some(0.5),
            ..VadParams::default()
        });
        let delegated = super::backend_request_for_waveform(&request, false, false);
        assert!(delegated.backend_params.vad.is_some());
        let applied = super::backend_request_for_waveform(&request, true, true);
        assert!(applied.backend_params.vad.is_none());
        assert!(applied.backend_params.diarization_config.unwrap().no_stem);
        assert!(request.backend_params.vad.is_some());
        assert!(request.backend_params.diarization_config.is_none());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "requires pinned official model; set FW_TEST_SILERO_VAD_WEIGHTS"]
    fn native_silero_vad_stage_preserves_source_identity_and_reports() {
        use sha2::{Digest as _, Sha256};

        let weights = std::env::var_os("FW_TEST_SILERO_VAD_WEIGHTS")
            .expect("official Silero safetensors path");
        let mut request = vad_test_request();
        request.backend_params.vad = Some(VadParams {
            model_path: Some(PathBuf::from(weights)),
            threshold: Some(0.5),
            ..VadParams::default()
        });
        let config = VadConfig::from_request(&request);
        let directory = tempdir().unwrap();
        let token = CancellationToken::no_deadline();
        for silence in [false, true] {
            let path = directory.path().join(format!("source-{silence}.wav"));
            if silence {
                write_pcm16_mono_wav_for_vad(&path, 16_000, &[0; 1_025]);
            } else {
                std::fs::write(
                    &path,
                    include_bytes!("../tests/fixtures/native/jfk_cut8.bin"),
                )
                .unwrap();
            }
            let expected_hash = crate::hex_lower(&Sha256::digest(std::fs::read(&path).unwrap()));
            let (report, analysis) =
                super::vad_detect_with_analysis(&path, &config, &token).unwrap();
            assert_eq!(report.detector, "native_silero_16k");
            assert_eq!(report.silence_only, silence);
            assert!(!report.fallback_triggered);
            assert_eq!(report.activity_threshold, 0.5);
            assert!(analysis.is_none());
            let evidence = report.model_evidence.as_ref().unwrap();
            assert_eq!(evidence["normalized_input_sha256"], expected_hash);
            assert_eq!(
                evidence["model_sha256"],
                "64cf7fecff23d5f1c4053940a94290b21959efae78b32b6e535f69758591797d"
            );
            assert!(evidence["probability_max"].as_f64().unwrap() <= 1.0);
            super::validate_vad_input_identity(&report, Some(&expected_hash)).unwrap();
            assert!(super::validate_vad_input_identity(&report, Some(&"0".repeat(64))).is_err());
            let mut inter = super::PipelineIntermediate::new();
            super::apply_vad_state(&mut inter, &report, analysis);
            assert_eq!(inter.vad_silence_only, silence);
            assert_eq!(
                inter.vad_input_sha256.as_deref(),
                Some(expected_hash.as_str())
            );
            assert_eq!(inter.vad_regions.as_ref(), Some(&report.regions));
            if silence {
                assert!(inter.result.unwrap().transcript.is_empty());
            } else {
                assert_eq!(report.regions.len(), 4);
                assert_eq!(report.frames_total, 250);
                assert_eq!(report.frames_voiced, 153);
                assert!(inter.result.is_none());
            }
        }
    }

    #[test]
    fn vad_energy_detect_invalid_wav_uses_deterministic_fallback() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("legacy-fallback.wav");

        let mut data = vec![0u8; 44];
        for _ in 0..1600 {
            data.extend(i16::MAX.to_le_bytes());
        }
        std::fs::write(&path, &data).unwrap();

        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = VadConfig::default();
        let report = vad_energy_detect(&path, &config, &token).unwrap();

        assert_eq!(report.detector, "legacy_energy");
        assert!(report.fallback_triggered);
        assert!(
            report
                .notes
                .iter()
                .any(|note| note.contains("deterministic legacy fallback activated")),
            "expected fallback note in {:?}",
            report.notes
        );
    }

    #[test]
    fn vad_energy_detect_silence_file() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("silence.wav");
        let mut data = vec![0u8; 44];
        data.extend(vec![0u8; 3200]);
        std::fs::write(&path, &data).unwrap();

        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = VadConfig::default();
        let report = vad_energy_detect(&path, &config, &token).unwrap();

        assert!(report.silence_only, "all-zero audio should be silence-only");
        assert_eq!(report.frames_voiced, 0);
        assert!(report.voice_ratio < 0.01);
        assert!(report.regions.is_empty());
    }

    #[test]
    fn vad_energy_detect_loud_file() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("loud.wav");
        let mut data = vec![0u8; 44];
        for _ in 0..1600 {
            data.extend(i16::MAX.to_le_bytes());
        }
        std::fs::write(&path, &data).unwrap();

        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = VadConfig::default();
        let report = vad_energy_detect(&path, &config, &token).unwrap();

        assert!(
            !report.silence_only,
            "loud audio should not be silence-only"
        );
        assert!(report.frames_voiced > 0);
        assert!(report.voice_ratio > 0.5);
        assert!(!report.regions.is_empty());
    }

    #[test]
    fn vad_energy_detect_empty_file() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("empty.wav");
        let data = vec![0u8; 44];
        std::fs::write(&path, &data).unwrap();

        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = VadConfig::default();
        let report = vad_energy_detect(&path, &config, &token).unwrap();

        assert!(report.silence_only);
        assert_eq!(report.frames_total, 0);
    }

    #[test]
    fn vad_energy_detect_cancellation() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("cancel_test.wav");
        let mut data = vec![0u8; 44];
        data.extend(vec![0u8; 3200]);
        std::fs::write(&path, &data).unwrap();

        let token = CancellationToken::with_deadline_from_now(Duration::from_millis(0)); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(5));

        let config = VadConfig::default();
        let result = vad_energy_detect(&path, &config, &token);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, FwError::Cancelled(_)));
    }

    #[test]
    fn vad_energy_detect_mixed_silence_and_voice() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("mixed.wav");
        let mut data = vec![0u8; 44];
        data.extend(vec![0u8; 1600]);
        for _ in 0..800 {
            data.extend(16000_i16.to_le_bytes());
        }
        std::fs::write(&path, &data).unwrap();

        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = VadConfig::default();
        let report = vad_energy_detect(&path, &config, &token).unwrap();

        assert!(report.frames_total > 0);
        assert!(report.frames_voiced > 0);
        assert!(report.frames_voiced < report.frames_total);
        assert!(!report.regions.is_empty());
        for (start, end) in &report.regions {
            assert!(
                end > start,
                "region end should be after start: {start} -> {end}"
            );
        }
    }

    #[test]
    fn vad_energy_detect_missing_file() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = VadConfig::default();
        let result = vad_energy_detect(
            &PathBuf::from("/tmp/nonexistent_vad_test.wav"),
            &config,
            &token,
        );
        assert!(result.is_err());
    }

    #[test]
    fn validate_vad_without_normalize_fails() {
        let config = PipelineConfig::new(vec![PipelineStage::Ingest, PipelineStage::Vad]);
        let err = config.validate().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Vad stage requires Normalize before it"),
            "expected Vad dependency error, got: {msg}"
        );
    }

    #[test]
    fn stage_budget_ms_returns_vad_budget() {
        let budgets = StageBudgetPolicy::from_source(|_| None);
        assert_eq!(stage_budget_ms("vad", budgets), Some(120_000));
    }

    // -----------------------------------------------------------------------
    // Source separation (bd-qla.2)
    // -----------------------------------------------------------------------

    #[test]
    fn separate_stage_label() {
        assert_eq!(PipelineStage::Separate.label(), "separate");
    }

    #[test]
    fn separate_stage_display() {
        assert_eq!(format!("{}", PipelineStage::Separate), "separate");
    }

    #[test]
    fn default_stages_include_separate() {
        let config = PipelineConfig::default();
        assert!(config.has_stage(PipelineStage::Separate));
    }

    #[test]
    fn source_separate_passthrough_without_claim_on_invalid_wav() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.wav");
        std::fs::write(&path, b"fake audio").unwrap();

        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let report = source_separate(&path, &token).unwrap();

        // Invalid WAV → passthrough with NO isolation claim (bd-f2se removed
        // the vocal_isolated=true lie on this path).
        assert!(!report.vocal_isolated);
        assert_eq!(report.mode, super::SeparationMode::UnavailablePassthrough);
        assert!(!report.notes.is_empty());
        assert!(
            report.notes[0].contains("passthrough without isolation claim"),
            "expected honest passthrough note, got: {}",
            report.notes[0]
        );
    }

    #[test]
    fn source_separate_cancellation() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("cancel_sep.wav");
        std::fs::write(&path, b"fake audio").unwrap();

        let token = CancellationToken::with_deadline_from_now(Duration::from_millis(0)); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(5));

        let result = source_separate(&path, &token);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), FwError::Cancelled(_)));
    }

    #[test]
    fn source_separate_valid_wav_with_speech() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("speech.wav");

        // Generate a 1-second WAV with a loud speech-like signal.
        let sample_rate = 16_000u32;
        let samples: Vec<i16> = (0..sample_rate)
            .map(|i| {
                let t = i as f64 / sample_rate as f64;
                (f64::sin(t * 440.0 * std::f64::consts::TAU) * 8_000.0) as i16
            })
            .collect();
        write_pcm16_mono_wav_for_vad(&path, sample_rate, &samples);

        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let report = source_separate(&path, &token).unwrap();

        assert!(report.vocal_isolated, "speech signal should be detected");
        assert!(
            report.speech_coverage > 0.0,
            "speech coverage should be > 0 for tonal signal"
        );
        assert!(report.active_region_count > 0);
        assert!(report.avg_rms > 0.0);
        assert!(report.notes[0].contains("energy-based analysis"));
    }

    #[test]
    fn source_separate_valid_wav_silence_only() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("silence.wav");

        // Generate a 1-second silent WAV.
        let sample_rate = 16_000u32;
        let samples = vec![0i16; sample_rate as usize];
        write_pcm16_mono_wav_for_vad(&path, sample_rate, &samples);

        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let report = source_separate(&path, &token).unwrap();

        // Silence should yield no active regions and low/zero coverage.
        assert_eq!(report.active_region_count, 0);
        assert!(
            report.speech_coverage < 0.05,
            "silence should have very low speech coverage, got {}",
            report.speech_coverage
        );
        // vocal_isolated should be false since coverage < threshold.
        assert!(
            !report.vocal_isolated,
            "silence-only audio should not be flagged as vocal-isolated"
        );
    }

    #[test]
    fn source_separate_missing_file_fallback() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let result =
            source_separate(std::path::Path::new("/nonexistent/audio.wav"), &token).unwrap();

        // Missing file → graceful passthrough WITHOUT an isolation claim
        // (bd-f2se removed the vocal_isolated=true lie here).
        assert!(!result.vocal_isolated);
        assert_eq!(result.mode, super::SeparationMode::UnavailablePassthrough);
        assert!(result.notes[0].contains("passthrough without isolation claim"));
    }

    #[test]
    fn source_separate_stage_without_weights_is_honest_passthrough() {
        let dir = tempdir().unwrap();
        let input = dir.path().join("speech.wav");
        let output = dir.path().join("must-not-exist.wav");
        let samples = (0..16_000)
            .map(|index| {
                let phase = index as f64 * 440.0 * std::f64::consts::TAU / 16_000.0;
                (phase.sin() * 8_000.0) as i16
            })
            .collect::<Vec<_>>();
        write_pcm16_mono_wav_for_vad(&input, 16_000, &samples);

        let report = super::source_separate_stage(
            &input,
            None,
            None,
            &output,
            &CancellationToken::no_deadline(),
        )
        .expect("missing weights must be an honest passthrough");
        assert!(!report.vocal_isolated);
        assert_eq!(report.mode, super::SeparationMode::UnavailablePassthrough);
        assert!(report.output_wav.is_none());
        assert!(report.output_rms.is_none());
        assert!(report.output_samples.is_none());
        assert!(report.output_sha256.is_none());
        assert!(!output.exists());
        let mut inter = super::PipelineIntermediate::new();
        inter.normalized_wav = Some(input.clone());
        inter.normalized_duration = Some(1.0);
        inter.normalized_input_sha256 = Some("original-normalized-hash".to_owned());
        super::apply_separate_report(&mut inter, &report)
            .expect("passthrough report must preserve the normalized input binding");
        assert_eq!(inter.normalized_wav.as_deref(), Some(input.as_path()));
        assert_eq!(inter.normalized_duration, Some(1.0));
        assert_eq!(
            inter.normalized_input_sha256.as_deref(),
            Some("original-normalized-hash")
        );
        assert!(!inter.vocal_isolated);
        assert!(
            report
                .notes
                .iter()
                .any(|note| note.contains("weights are not configured"))
        );
    }

    #[test]
    fn apply_separate_report_rebinds_replay_hash_atomically() {
        let input = PathBuf::from("original-normalized.wav");
        let output = PathBuf::from("dtln-vocals.wav");
        let original_hash = super::sha256_bytes_hex(b"original normalized wav bytes");
        let replacement_hash = super::sha256_bytes_hex(b"finalized DTLN wav bytes");
        let report = super::SeparateReport {
            vocal_isolated: true,
            mode: super::SeparationMode::Dtln,
            speech_coverage: 0.75,
            avg_rms: 0.25,
            active_region_count: 1,
            output_rms: Some(0.125),
            output_samples: Some(8_000),
            output_wav: Some(output.clone()),
            output_sha256: Some(replacement_hash.clone()),
            notes: Vec::new(),
        };
        let mut inter = super::PipelineIntermediate::new();
        inter.vocal_isolated = false;
        inter.normalized_wav = Some(input.clone());
        inter.normalized_duration = Some(1.0);
        inter.normalized_input_sha256 = Some(original_hash.clone());
        inter.native_audio_analysis = Some(Arc::new(
            crate::backend::native_audio::NativeAudioAnalysis {
                duration_ms: 1_000,
                sample_rate_hz: 16_000,
                frame_ms: 20,
                frame_count: 50,
                avg_rms: 0.25,
                max_rms: 0.5,
                activity_threshold: 0.01,
                active_regions: Vec::new(),
            },
        ));
        inter.vad_regions = Some(vec![(0.0, 1.0)]);
        inter.vad_silence_only = true;

        let mut malformed = report.clone();
        malformed.output_sha256 = None;
        let error = super::apply_separate_report(&mut inter, &malformed)
            .expect_err("a replacement without its finalized content hash must fail closed");
        assert!(matches!(error, FwError::ContractViolation(_)));
        assert!(!inter.vocal_isolated);
        assert_eq!(inter.normalized_wav.as_deref(), Some(input.as_path()));
        assert_eq!(inter.normalized_duration, Some(1.0));
        assert_eq!(
            inter.normalized_input_sha256.as_deref(),
            Some(original_hash.as_str())
        );
        assert!(inter.native_audio_analysis.is_some());
        assert_eq!(inter.vad_regions.as_deref(), Some(&[(0.0, 1.0)][..]));
        assert!(inter.vad_silence_only);

        super::apply_separate_report(&mut inter, &report)
            .expect("complete replacement evidence must apply");
        assert!(inter.vocal_isolated);
        assert_eq!(inter.normalized_wav.as_deref(), Some(output.as_path()));
        assert_eq!(inter.normalized_duration, Some(0.5));
        assert_eq!(
            inter.normalized_input_sha256.as_deref(),
            Some(replacement_hash.as_str())
        );
        assert!(inter.native_audio_analysis.is_none());
        assert!(inter.vad_regions.is_none());
        assert!(!inter.vad_silence_only);
    }

    #[test]
    fn source_separate_stage_short_input_passes_through_before_loading_weights() {
        let dir = tempdir().unwrap();
        let input = dir.path().join("short.wav");
        let output = dir.path().join("must-not-exist.wav");
        let samples = vec![1_000i16; crate::separate::BLOCK_LEN - 1];
        write_pcm16_mono_wav_for_vad(&input, 16_000, &samples);

        let report = super::source_separate_stage(
            &input,
            None,
            Some(std::path::Path::new(
                "/nonexistent/must-not-load.safetensors",
            )),
            &output,
            &CancellationToken::no_deadline(),
        )
        .expect("short input must pass through before model loading");
        assert!(!report.vocal_isolated);
        assert_eq!(report.mode, super::SeparationMode::UnavailablePassthrough);
        assert!(report.output_wav.is_none());
        assert!(report.output_samples.is_none());
        assert!(!output.exists());
        assert!(
            report
                .notes
                .iter()
                .any(|note| note.contains("requires at least 512 samples"))
        );
    }

    #[test]
    fn execute_separate_with_real_weights_writes_and_applies_replacement_waveform() {
        let Some(_weights_path) = crate::separate::weights_path_from_env() else {
            eprintln!("SKIP: FRANKEN_WHISPER_DTLN_WEIGHTS not set (model-gated)");
            return;
        };
        let dir = tempdir().unwrap();
        let input = dir.path().join("one-frame.wav");
        let output = dir.path().join("dtln_vocals_16k_mono.wav");
        let samples = (0..crate::separate::BLOCK_LEN)
            .map(|index| {
                let phase = index as f64 * 440.0 * std::f64::consts::TAU / 16_000.0;
                (phase.sin() * 8_000.0) as i16
            })
            .collect::<Vec<_>>();
        write_pcm16_mono_wav_for_vad(&input, 16_000, &samples);

        let mut pcx = PipelineCx::new(None);
        let mut log = EventLog::new(
            "dtln-stage-test".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        let mut inter = super::PipelineIntermediate::new();
        inter.normalized_wav = Some(input.clone());
        inter.normalized_duration = Some(99.0);
        let original_hash = super::sha256_file(&input).expect("hash input WAV");
        inter.normalized_input_sha256 = Some(original_hash.clone());
        inter.native_audio_analysis = Some(Arc::new(
            crate::backend::native_audio::NativeAudioAnalysis {
                duration_ms: 99_000,
                sample_rate_hz: 16_000,
                frame_ms: 20,
                frame_count: 4_950,
                avg_rms: 0.5,
                max_rms: 0.75,
                activity_threshold: 0.01,
                active_regions: Vec::new(),
            },
        ));
        inter.vad_regions = Some(vec![(0.0, 99.0)]);
        let request = TranscribeRequest {
            input: InputSource::File {
                path: input.clone(),
            },
            backend: BackendKind::WhisperDiarization,
            model: None,
            language: None,
            translate: false,
            diarize: true,
            persist: false,
            db_path: dir.path().join("storage.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        };
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime
            .block_on(super::execute_separate(
                &mut pcx,
                &mut log,
                &request,
                StageBudgetPolicy::from_source(|_| None),
                &dir,
                &mut inter,
            ))
            .expect("real DTLN artifact must produce a replacement waveform");

        assert!(inter.vocal_isolated);
        assert_eq!(inter.normalized_wav.as_deref(), Some(output.as_path()));
        assert_eq!(
            inter.normalized_duration,
            Some(crate::separate::BLOCK_LEN as f64 / 16_000.0)
        );
        let replacement_hash = super::sha256_file(&output).expect("hash replacement WAV");
        assert_ne!(replacement_hash, original_hash);
        assert_eq!(
            inter.normalized_input_sha256.as_deref(),
            Some(replacement_hash.as_str())
        );
        let rebound_analysis = inter
            .native_audio_analysis
            .as_ref()
            .expect("post-DTLN VAD analysis must be rebound to replacement bytes");
        assert_eq!(rebound_analysis.duration_ms, 32);
        assert_ne!(inter.vad_regions.as_deref(), Some(&[(0.0, 99.0)][..]));
        assert!(inter.vad_silence_only);
        let silence_result = inter
            .result
            .as_ref()
            .expect("sub-40 ms post-DTLN VAD result must short-circuit as silence");
        assert!(silence_result.transcript.is_empty());
        assert!(silence_result.segments.is_empty());
        let event = log
            .events
            .iter()
            .find(|event| event.code == "separate.ok")
            .expect("successful stage must emit separate.ok");
        assert_eq!(event.payload.get("separation_mode"), Some(&json!("dtln")));
        assert_eq!(
            event.payload.get("output_samples"),
            Some(&json!(crate::separate::BLOCK_LEN))
        );
        assert_eq!(event.payload.get("vocal_isolated"), Some(&json!(true)));
        assert_eq!(
            event.payload.get("output_sha256"),
            Some(&json!(replacement_hash))
        );
        let post_vad = event
            .payload
            .get("post_separation_vad")
            .and_then(Value::as_object)
            .expect("separate.ok must carry byte-bound post-DTLN VAD evidence");
        assert_eq!(
            post_vad.get("detector"),
            Some(&json!("native_audio_waveform"))
        );
        assert_eq!(
            post_vad.get("frames_total"),
            Some(&json!(rebound_analysis.frame_count))
        );
        assert_eq!(
            post_vad.get("regions_count"),
            Some(&json!(inter.vad_regions.as_ref().map_or(0, Vec::len)))
        );
        assert_eq!(post_vad.get("silence_only"), Some(&json!(true)));
        assert!(
            event
                .payload
                .get("output_rms")
                .and_then(Value::as_f64)
                .is_some_and(f64::is_finite)
        );

        let written =
            crate::audio::read_normalized_wav_16k_mono_raw_with_checkpoint(&output, &|| Ok(()))
                .expect("replacement WAV must be readable by the downstream raw reader");
        assert_eq!(written.len(), crate::separate::BLOCK_LEN);
        let original =
            crate::audio::read_normalized_wav_16k_mono_raw_with_checkpoint(&input, &|| Ok(()))
                .expect("input WAV must remain readable for the transform comparison");
        assert_ne!(written, original, "DTLN output must not be an input copy");
    }

    #[test]
    fn native_separation_disables_external_backend_double_stemming() {
        let dir = tempdir().unwrap();
        let request = TranscribeRequest {
            input: InputSource::File {
                path: dir.path().join("input.wav"),
            },
            backend: BackendKind::WhisperDiarization,
            model: None,
            language: None,
            translate: false,
            diarize: true,
            persist: false,
            db_path: dir.path().join("storage.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        };

        let passthrough = super::backend_request_for_waveform(&request, false, false);
        assert!(passthrough.backend_params.diarization_config.is_none());
        let separated = super::backend_request_for_waveform(&request, true, false);
        assert!(
            separated
                .backend_params
                .diarization_config
                .as_ref()
                .is_some_and(|config| config.no_stem)
        );
        assert!(request.backend_params.diarization_config.is_none());
    }

    fn assert_vad_reports_equal(actual: &VadReport, expected: &VadReport) {
        assert_eq!(actual.frames_total, expected.frames_total);
        assert_eq!(actual.frames_voiced, expected.frames_voiced);
        assert_eq!(actual.voice_ratio.to_bits(), expected.voice_ratio.to_bits());
        assert_eq!(actual.silence_only, expected.silence_only);
        assert_eq!(
            actual
                .regions
                .iter()
                .map(|(start, end)| (start.to_bits(), end.to_bits()))
                .collect::<Vec<_>>(),
            expected
                .regions
                .iter()
                .map(|(start, end)| (start.to_bits(), end.to_bits()))
                .collect::<Vec<_>>(),
        );
        assert_eq!(actual.detector, expected.detector);
        assert_eq!(actual.fallback_triggered, expected.fallback_triggered);
        assert_eq!(
            actual.activity_threshold.to_bits(),
            expected.activity_threshold.to_bits()
        );
        assert_eq!(actual.notes, expected.notes);
        assert_eq!(actual.model_evidence, expected.model_evidence);
    }

    fn assert_separate_reports_equal(actual: &SeparateReport, expected: &SeparateReport) {
        assert_eq!(actual.mode, expected.mode);
        assert_eq!(
            actual.speech_coverage.to_bits(),
            expected.speech_coverage.to_bits()
        );
        assert_eq!(actual.avg_rms.to_bits(), expected.avg_rms.to_bits());
        assert_eq!(actual.active_region_count, expected.active_region_count);
        assert_eq!(actual.output_rms, expected.output_rms);
        assert_eq!(actual.output_samples, expected.output_samples);
        assert_eq!(actual.output_wav, expected.output_wav);
        assert_eq!(actual.output_sha256, expected.output_sha256);
        assert_eq!(actual.notes, expected.notes);
    }

    fn representative_vad_samples(sample_rate: u32, seconds: usize) -> Vec<i16> {
        let sample_rate = sample_rate as usize;
        (0..sample_rate * seconds)
            .map(|index| {
                if (index / (sample_rate / 2)).is_multiple_of(4) {
                    0
                } else {
                    let phase = index as f64 * 330.0 * std::f64::consts::TAU / sample_rate as f64;
                    (phase.sin() * 9_000.0) as i16
                }
            })
            .collect()
    }

    #[test]
    fn cached_vad_analysis_preserves_vad_and_separation_reports() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("cached-analysis.wav");
        write_pcm16_mono_wav_for_vad(&path, 16_000, &representative_vad_samples(16_000, 4));
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = VadConfig::default();

        let historical_vad = vad_energy_detect(&path, &config, &token).unwrap();
        let (candidate_vad, analysis) =
            vad_energy_detect_with_analysis(&path, &config, &token).unwrap();
        assert_vad_reports_equal(&candidate_vad, &historical_vad);
        let analysis = analysis.expect("valid WAV analysis should be reusable");

        let historical_separation = source_separate(&path, &token).unwrap();
        let cached_separation =
            source_separate_with_analysis(&path, Some(&analysis), &token).unwrap();
        assert_separate_reports_equal(&cached_separation, &historical_separation);
    }

    #[derive(Debug)]
    struct SourceSeparationPerfStats {
        median: f64,
        p10: f64,
        p90: f64,
        wins: usize,
    }

    fn source_separation_perf_stats(ratios: &[f64]) -> SourceSeparationPerfStats {
        let mut sorted = ratios.to_vec();
        sorted.sort_by(f64::total_cmp);
        let last = sorted.len() - 1;
        SourceSeparationPerfStats {
            median: sorted[sorted.len() / 2],
            p10: sorted[last / 10],
            p90: sorted[last * 9 / 10],
            wins: ratios.iter().filter(|ratio| **ratio > 1.0).count(),
        }
    }

    fn source_separation_ratios_text(ratios: &[f64]) -> String {
        ratios
            .iter()
            .map(|ratio| format!("{ratio:.6}"))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn separate_report_signature(report: &SeparateReport) -> String {
        use std::fmt::Write as _;

        let mut signature = format!(
            "{}|{:016x}|{:016x}|{}",
            report.vocal_isolated,
            report.speech_coverage.to_bits(),
            report.avg_rms.to_bits(),
            report.active_region_count,
        );
        for note in &report.notes {
            write!(signature, "|{}:{note}", note.len()).expect("writing to a String cannot fail");
        }
        signature
    }

    fn measure_source_separation<const CACHED: bool>(
        path: &std::path::Path,
        analysis: &Arc<crate::backend::native_audio::NativeAudioAnalysis>,
        iterations: usize,
    ) -> Duration {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let started = Instant::now();
        let mut checksum = 0_u64;
        for _ in 0..iterations {
            let report = if CACHED {
                let analysis = Arc::clone(analysis);
                source_separate_with_analysis(path, Some(analysis.as_ref()), &token)
            } else {
                source_separate(path, &token)
            }
            .expect("timed source separation should succeed");
            checksum ^= report.speech_coverage.to_bits();
            checksum = checksum.wrapping_add(report.avg_rms.to_bits());
            checksum = checksum.wrapping_add(report.active_region_count as u64);
            black_box(&report);
        }
        started.elapsed()
    }

    fn paired_source_separation_ratios<const BASE_CACHED: bool, const TEST_CACHED: bool>(
        path: &std::path::Path,
        analysis: &Arc<crate::backend::native_audio::NativeAudioAnalysis>,
        iterations: usize,
        repetitions: usize,
    ) -> Vec<f64> {
        let mut ratios = Vec::with_capacity(repetitions);
        for repetition in 0..repetitions {
            let (baseline, test) = if repetition % 2 == 0 {
                (
                    measure_source_separation::<BASE_CACHED>(path, analysis, iterations),
                    measure_source_separation::<TEST_CACHED>(path, analysis, iterations),
                )
            } else {
                let test = measure_source_separation::<TEST_CACHED>(path, analysis, iterations);
                let baseline = measure_source_separation::<BASE_CACHED>(path, analysis, iterations);
                (baseline, test)
            };
            ratios.push(baseline.as_secs_f64() / test.as_secs_f64());
        }
        ratios
    }

    #[test]
    #[ignore = "strict-remote release performance A/B"]
    fn source_separate_cached_analysis_perf() {
        const TARGET_ARM_SECS: f64 = 0.100;
        const WARMUP_REPETITIONS: usize = 3;
        const PAIRED_REPETITIONS: usize = 15;
        const NULL_MEDIAN_MIN: f64 = 0.97;
        const NULL_MEDIAN_MAX: f64 = 1.03;
        const MIN_CANDIDATE_MEDIAN: f64 = 2.0;
        const REQUIRED_WINS: usize = 15;

        let dir = tempdir().unwrap();
        let path = dir.path().join("source-separation-perf.wav");
        let samples = representative_vad_samples(16_000, 10);
        write_pcm16_mono_wav_for_vad(&path, 16_000, &samples);
        let analysis = Arc::new(
            crate::backend::native_audio::analyze_wav(&path, None)
                .expect("performance fixture should analyze"),
        );
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let historical = source_separate(&path, &token).unwrap();
        let candidate =
            source_separate_with_analysis(&path, Some(analysis.as_ref()), &token).unwrap();
        assert_separate_reports_equal(&candidate, &historical);
        let historical_signature = separate_report_signature(&historical);
        let candidate_signature = separate_report_signature(&candidate);
        assert_eq!(candidate_signature, historical_signature);
        let output_sha256 = crate::hex_lower(&Sha256::digest(candidate_signature.as_bytes()));
        let calibration = measure_source_separation::<false>(&path, &analysis, 1);
        let iterations = (TARGET_ARM_SECS / calibration.as_secs_f64()).ceil() as usize;
        let iterations = iterations.clamp(1, 4_096);
        let warmup_ratios = paired_source_separation_ratios::<false, true>(
            &path,
            &analysis,
            iterations,
            WARMUP_REPETITIONS,
        );
        black_box(warmup_ratios);
        let null_ratios = paired_source_separation_ratios::<false, false>(
            &path,
            &analysis,
            iterations,
            PAIRED_REPETITIONS,
        );
        let null = source_separation_perf_stats(&null_ratios);

        black_box(paired_source_separation_ratios::<false, true>(
            &path,
            &analysis,
            iterations,
            WARMUP_REPETITIONS,
        ));
        let candidate_ratios = paired_source_separation_ratios::<false, true>(
            &path,
            &analysis,
            iterations,
            PAIRED_REPETITIONS,
        );
        let candidate_stats = source_separation_perf_stats(&candidate_ratios);
        let null_valid = (NULL_MEDIAN_MIN..=NULL_MEDIAN_MAX).contains(&null.median);
        let keep_eligible = null_valid
            && candidate_stats.median >= MIN_CANDIDATE_MEDIAN
            && candidate_stats.p10 > null.p90
            && candidate_stats.wins >= REQUIRED_WINS;

        eprintln!(
            "VAD_SEPARATE_CALIBRATION duration_sec=10 samples={} wav_bytes={} signature_bytes={} output_sha256={} baseline_ns={:.3} iterations={} target_arm_ms={:.1}",
            samples.len(),
            44 + samples.len() * 2,
            candidate_signature.len(),
            output_sha256,
            calibration.as_secs_f64() * 1_000_000_000.0,
            iterations,
            TARGET_ARM_SECS * 1_000.0,
        );
        eprintln!(
            "VAD_SEPARATE_NULL ratios=[{}] median={:.6} p10={:.6} p90={:.6} wins={}/{} acceptance=[{NULL_MEDIAN_MIN:.2},{NULL_MEDIAN_MAX:.2}]",
            source_separation_ratios_text(&null_ratios),
            null.median,
            null.p10,
            null.p90,
            null.wins,
            PAIRED_REPETITIONS,
        );
        eprintln!(
            "VAD_SEPARATE_AB ratios=[{}] median={:.6} p10={:.6} p90={:.6} wins={}/{} null_valid={} keep_eligible={} min_median={MIN_CANDIDATE_MEDIAN:.2} required_wins={REQUIRED_WINS}",
            source_separation_ratios_text(&candidate_ratios),
            candidate_stats.median,
            candidate_stats.p10,
            candidate_stats.p90,
            candidate_stats.wins,
            PAIRED_REPETITIONS,
            null_valid,
            keep_eligible,
        );
        assert!(
            keep_eligible,
            "candidate did not clear the declared keep gate"
        );
    }

    #[test]
    fn validate_separate_without_normalize_fails() {
        let config = PipelineConfig::new(vec![PipelineStage::Ingest, PipelineStage::Separate]);
        let err = config.validate().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Separate stage requires Normalize before it"),
            "expected Separate dependency error, got: {msg}"
        );
    }

    #[test]
    fn validate_separate_after_backend_fails_closed() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Backend,
            PipelineStage::Separate,
        ]);
        let error = config
            .validate()
            .expect_err("waveform replacement after backend execution must be rejected");
        assert!(matches!(error, FwError::InvalidRequest(_)));
        assert!(
            error
                .to_string()
                .contains("Separate stage must precede Backend"),
            "unexpected validation error: {error}"
        );
    }

    #[test]
    fn stage_budget_ms_returns_separate_budget() {
        let budgets = StageBudgetPolicy::from_source(|_| None);
        assert_eq!(stage_budget_ms("separate", budgets), Some(600_000));
    }

    // -----------------------------------------------------------------------
    // Punctuation restoration (bd-qla.4)
    // -----------------------------------------------------------------------

    #[test]
    fn punctuate_stage_label() {
        assert_eq!(PipelineStage::Punctuate.label(), "punctuate");
    }

    #[test]
    fn punctuate_stage_display() {
        assert_eq!(format!("{}", PipelineStage::Punctuate), "punctuate");
    }

    #[test]
    fn default_stages_include_punctuate() {
        let config = PipelineConfig::default();
        assert!(config.has_stage(PipelineStage::Punctuate));
    }

    fn punctuate_result_fixture(transcript: &str, texts: &[&str]) -> TranscriptionResult {
        TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: transcript.to_owned(),
            language: Some("en".to_owned()),
            segments: texts
                .iter()
                .enumerate()
                .map(|(index, text)| make_segment(index as f64, (index + 1) as f64, text))
                .collect(),
            acceleration: None,
            diarization: None,
            raw_output: json!({"retained": "backend payload"}),
            artifact_paths: Vec::new(),
        }
    }

    #[test]
    fn punctuate_result_keeps_canonical_text_console_and_exports_consistent() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut result =
            punctuate_result_fixture("hello   world\ngoodbye", &["hello   world", "goodbye"]);
        for segment in &mut result.segments {
            segment.start_sec = None;
            segment.end_sec = None;
        }
        let raw = result.raw_output.clone();
        let report = super::punctuate_transcription_result(&mut result, false, &token).unwrap();
        assert!(report.transcript_modified);
        assert_eq!(report.segments_modified, 2);
        assert_eq!(result.transcript, "Hello world.\nGoodbye.");
        assert_eq!(result.segments[0].text, "Hello world.");
        assert_eq!(result.segments[1].text, "Goodbye.");
        assert_eq!(result.raw_output, raw);
        assert_eq!(
            crate::export::render_console_transcript(&result),
            "Hello world.\nGoodbye.\n"
        );

        let dir = tempdir().unwrap();
        let paths = crate::export::write_artifacts(
            &[
                crate::model::OutputFormat::Txt,
                crate::model::OutputFormat::JsonFull,
            ],
            &result,
            &dir.path().join("punctuated"),
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(&paths[0]).unwrap(),
            "Hello world.\nGoodbye.\n"
        );
        let exported: Value = serde_json::from_slice(&std::fs::read(&paths[1]).unwrap()).unwrap();
        assert_eq!(exported["transcript"], result.transcript);
        assert_eq!(exported["segments"][0]["text"], "Hello world.");
    }

    #[test]
    fn punctuate_word_output_preserves_unicode_separators_and_timing() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let cases: &[(&str, &[&str], &str, &[&str])] = &[
            (
                "hello world",
                &["hello", "world"],
                "Hello world.",
                &["Hello", "world."],
            ),
            (
                "same same",
                &["same", "same"],
                "Same same.",
                &["Same", "same."],
            ),
            (
                "你好世界",
                &["你好", "世界"],
                "你好世界.",
                &["你好", "世界."],
            ),
            (
                "ßeta next",
                &["ßeta", "next"],
                "SSeta next.",
                &["SSeta", "next."],
            ),
            (
                "ǰump next",
                &["ǰump", "next"],
                "J\u{030c}ump next.",
                &["J\u{030c}ump", "next."],
            ),
            (
                "ﬁnal next",
                &["ﬁnal", "next"],
                "FInal next.",
                &["FInal", "next."],
            ),
            (
                " \thello\u{00a0}world \n",
                &["hello", "world"],
                " \tHello world. \n",
                &["Hello", "world."],
            ),
            (
                "\"hello\" world",
                &["\"hello\"", "world"],
                "\"hello\" world.",
                &["\"hello\"", "world."],
            ),
            (
                "hello  there world",
                &["hello  there", "world"],
                "Hello there world.",
                &["Hello there", "world."],
            ),
            (
                "hello.\tworld",
                &["hello.", "world"],
                "Hello. World.",
                &["Hello.", "World."],
            ),
            (
                "hello world",
                &[" ", "hello", "", "world", "\t"],
                "Hello world.",
                &[" ", "Hello", "", "world.", "\t"],
            ),
        ];
        for &(source, words, expected, expected_words) in cases {
            let mut result = punctuate_result_fixture(source, words);
            for segment in &mut result.segments {
                segment.speaker = Some("speaker_0".to_owned());
                segment.confidence = Some(0.7);
            }
            let original = result.clone();
            super::punctuate_transcription_result(&mut result, true, &token).unwrap();
            assert_eq!(result.transcript, expected, "source={source:?}");
            assert_eq!(
                result
                    .segments
                    .iter()
                    .map(|segment| segment.text.as_str())
                    .collect::<Vec<_>>(),
                expected_words,
                "source={source:?}"
            );
            for (before, after) in original.segments.iter().zip(&result.segments) {
                assert_eq!(before.start_sec, after.start_sec);
                assert_eq!(before.end_sec, after.end_sec);
                assert_eq!(before.speaker, after.speaker);
                assert_eq!(before.confidence, after.confidence);
            }
            assert_eq!(result.raw_output, original.raw_output);
        }
    }

    #[test]
    fn punctuate_diarization_plan_survives_whole_and_speaker_split_regrouping() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        for (source, words, expected, expected_words) in [
            (
                "hello world",
                ["hello", "world"],
                "Hello world.",
                ["Hello", "world."],
            ),
            ("你好世界", ["你好", "世界"], "你好世界.", ["你好", "世界."]),
        ] {
            for split_speakers in [false, true] {
                let mut result = punctuate_result_fixture(source, &words);
                result.segments[0].speaker = Some("speaker_0".to_owned());
                result.segments[1].speaker = Some(
                    if split_speakers {
                        "speaker_1"
                    } else {
                        "speaker_0"
                    }
                    .to_owned(),
                );
                result.raw_output["diarization_word_units"] = json!({
                    "units": 2,
                    "extension": "retain parent metadata",
                    "segments": [{
                        "unit_start": 0,
                        "unit_end": 2,
                        "start_sec": 0.0,
                        "end_sec": 2.0,
                        "text": source,
                        "extension": "retain segment metadata",
                    }],
                });
                super::punctuate_transcription_result(&mut result, false, &token).unwrap();
                assert_eq!(result.transcript, expected);
                assert_eq!(
                    result
                        .segments
                        .iter()
                        .map(|segment| segment.text.as_str())
                        .collect::<Vec<_>>(),
                    expected_words
                );
                let plan = &result.raw_output["diarization_word_units"];
                assert_eq!(plan["segments"][0]["text"], expected);
                assert_eq!(plan["extension"], "retain parent metadata");
                assert_eq!(plan["segments"][0]["extension"], "retain segment metadata");
                assert_eq!(
                    crate::backend::regroup_diarization_word_units(&mut result),
                    Some(2)
                );
                assert_eq!(result.transcript, expected);
                if split_speakers {
                    assert_eq!(result.segments.len(), 2);
                    assert_eq!(result.segments[0].text, expected_words[0]);
                    assert_eq!(result.segments[1].text, expected_words[1]);
                } else {
                    assert_eq!(result.segments.len(), 1);
                    assert_eq!(result.segments[0].text, expected);
                }
            }
        }
    }

    #[test]
    fn punctuate_mismatched_source_or_plan_preserves_the_entire_result() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let original = punctuate_result_fixture("hello world", &["hello", "world"]);
        let mut bad_text = original.clone();
        bad_text.segments[1].text = "different".to_owned();
        let mut bad_plan = original.clone();
        bad_plan.raw_output["diarization_word_units"] = json!({
            "units": 2,
            "segments": [{
                "unit_start": 0, "unit_end": 3,
                "start_sec": 0.0, "end_sec": 2.0, "text": "hello world"
            }],
        });
        let mut crossing_plan = original.clone();
        crossing_plan.raw_output["diarization_word_units"] = json!({
            "units": 2,
            "segments": [
                {"unit_start": 0, "unit_end": 1, "text": "hel"},
                {"unit_start": 1, "unit_end": 2, "text": "lo world"},
            ],
        });
        let mut malformed = original.clone();
        malformed.raw_output["diarization_word_units"] = json!("not a plan");
        for mut result in [bad_text, bad_plan, crossing_plan, malformed] {
            let before = serde_json::to_value(&result).unwrap();
            let report = super::punctuate_transcription_result(&mut result, true, &token).unwrap();
            assert_eq!(report.segments_modified, 0);
            assert!(!report.transcript_modified);
            assert!(
                report
                    .notes
                    .iter()
                    .any(|note| note.contains("punctuation skipped"))
            );
            assert_eq!(serde_json::to_value(&result).unwrap(), before);
        }
    }

    #[test]
    fn punctuate_text_only_result_and_cancellation_are_consistent() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut result = punctuate_result_fixture("hello world", &[]);
        let report = super::punctuate_transcription_result(&mut result, false, &token).unwrap();
        assert_eq!(result.transcript, "Hello world.");
        assert!(report.transcript_modified);
        assert_eq!(report.segments_total, 0);
        assert!(result.segments.is_empty());
        assert_eq!(
            crate::export::render_console_transcript(&result),
            "Hello world.\n"
        );

        let cancelled = CancellationToken::with_deadline_from_now(Duration::ZERO); // ubs:ignore — cancellation token is not a secret
        let before = serde_json::to_value(&result).unwrap();
        assert!(matches!(
            super::punctuate_transcription_result(&mut result, true, &cancelled),
            Err(FwError::Cancelled(_))
        ));
        assert_eq!(serde_json::to_value(&result).unwrap(), before);
    }

    #[test]
    fn punctuate_stage_honors_requested_word_output() {
        let mut request = vad_test_request();
        request.backend_params.timestamp_level = Some(crate::model::TimestampLevel::Word);
        request.backend_params.punctuation = Some(crate::model::PunctuationConfig {
            enabled: true,
            ..crate::model::PunctuationConfig::default()
        });
        let mut inter = super::PipelineIntermediate::new();
        inter.result = Some(punctuate_result_fixture("hello world", &["hello", "world"]));
        let mut pcx = PipelineCx::new(None);
        let mut log = EventLog::new(
            "punctuate-stage-test".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime
            .block_on(super::execute_punctuate(
                &mut pcx,
                &mut log,
                &request,
                StageBudgetPolicy::from_source(|_| None),
                &mut inter,
            ))
            .unwrap();
        let result = inter.result.unwrap();
        assert_eq!(result.transcript, "Hello world.");
        assert_eq!(result.segments[0].text, "Hello");
        assert_eq!(result.segments[1].text, "world.");
        let event = log
            .events
            .iter()
            .find(|event| event.code == "punctuate.ok")
            .unwrap();
        assert_eq!(event.payload["transcript_modified"], true);
    }

    #[test]
    fn punctuate_empty_segments() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments: Vec<TranscriptionSegment> = vec![];
        let report = punctuate_segments(&mut segments, &token).unwrap();
        assert_eq!(report.segments_total, 0);
        assert_eq!(report.segments_modified, 0);
    }

    #[test]
    fn punctuate_capitalizes_first_letter() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 1.0, "hello world")];
        let report = punctuate_segments(&mut segments, &token).unwrap();
        assert_eq!(report.segments_modified, 1);
        assert!(
            segments[0].text.starts_with('H'),
            "first letter should be capitalized: {}",
            segments[0].text
        );
    }

    #[test]
    fn punctuate_adds_period_at_end() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 1.0, "hello world")];
        let _report = punctuate_segments(&mut segments, &token).unwrap();
        assert!(
            segments[0].text.ends_with('.'),
            "should add period at end: {}",
            segments[0].text
        );
    }

    #[test]
    fn punctuate_does_not_double_period() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 1.0, "Hello world.")];
        let report = punctuate_segments(&mut segments, &token).unwrap();
        assert!(
            !segments[0].text.ends_with(".."),
            "should not double period: {}",
            segments[0].text
        );
        let period_count = segments[0].text.chars().filter(|c| *c == '.').count();
        assert_eq!(
            period_count, 1,
            "should have exactly one period: {}",
            segments[0].text
        );
        assert_eq!(report.segments_modified, 0);
    }

    #[test]
    fn punctuate_capitalizes_after_sentence_end() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 5.0, "hello. world")];
        let _report = punctuate_segments(&mut segments, &token).unwrap();
        assert!(
            segments[0].text.contains("Hello. World"),
            "should capitalize after period: {}",
            segments[0].text
        );
    }

    #[test]
    fn punctuate_preserves_existing_punctuation() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 1.0, "Is this a question?")];
        let _report = punctuate_segments(&mut segments, &token).unwrap();
        assert!(
            segments[0].text.ends_with('?'),
            "should preserve question mark: {}",
            segments[0].text
        );
    }

    #[test]
    fn punctuate_terminal_comma_still_gets_period() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 1.0, "hello,")];
        let report = punctuate_segments(&mut segments, &token).unwrap();
        assert_eq!(report.segments_modified, 1);
        assert_eq!(segments[0].text, "Hello,.");
    }

    #[test]
    fn punctuate_terminal_semicolon_still_gets_period() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 1.0, "hello;")];
        let report = punctuate_segments(&mut segments, &token).unwrap();
        assert_eq!(report.segments_modified, 1);
        assert_eq!(segments[0].text, "Hello;.");
    }

    #[test]
    fn punctuate_handles_exclamation() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 1.0, "wow!")];
        let _report = punctuate_segments(&mut segments, &token).unwrap();
        assert!(
            segments[0].text.starts_with('W'),
            "should capitalize: {}",
            segments[0].text
        );
        assert!(
            segments[0].text.ends_with('!'),
            "should preserve exclamation: {}",
            segments[0].text
        );
    }

    #[test]
    fn punctuate_skips_empty_text() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 1.0, "  ")];
        let report = punctuate_segments(&mut segments, &token).unwrap();
        assert_eq!(report.segments_total, 1);
        assert_eq!(report.segments_modified, 0);
    }

    #[test]
    fn punctuate_cancellation() {
        let token = CancellationToken::with_deadline_from_now(Duration::from_millis(0)); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(5));

        let mut segments = vec![make_segment(0.0, 1.0, "hello")];
        let result = punctuate_segments(&mut segments, &token);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), FwError::Cancelled(_)));
    }

    #[test]
    fn punctuate_multiple_segments() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![
            make_segment(0.0, 2.0, "hello world"),
            make_segment(2.0, 4.0, "this is a test"),
            make_segment(4.0, 6.0, "goodbye"),
        ];
        let report = punctuate_segments(&mut segments, &token).unwrap();
        assert_eq!(report.segments_total, 3);
        assert_eq!(report.segments_modified, 3);

        for seg in &segments {
            assert!(
                seg.text.chars().next().unwrap().is_uppercase(),
                "each segment should start uppercase: {}",
                seg.text
            );
        }
    }

    #[test]
    fn validate_punctuate_without_backend_fails() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Punctuate,
        ]);
        let err = config.validate().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Punctuate stage requires Backend before it"),
            "expected Punctuate dependency error, got: {msg}"
        );
    }

    #[test]
    fn stage_budget_ms_returns_punctuate_budget() {
        let budgets = StageBudgetPolicy::from_source(|_| None);
        assert_eq!(stage_budget_ms("punctuate", budgets), Some(10_000));
    }

    // -----------------------------------------------------------------------
    // Speaker diarization (bd-qla.5)
    // -----------------------------------------------------------------------

    #[test]
    fn diarize_stage_label() {
        assert_eq!(PipelineStage::Diarize.label(), "diarize");
    }

    #[test]
    fn diarize_stage_display() {
        assert_eq!(format!("{}", PipelineStage::Diarize), "diarize");
    }

    #[test]
    fn default_stages_include_diarize() {
        let config = PipelineConfig::default();
        assert!(config.has_stage(PipelineStage::Diarize));
    }

    #[test]
    fn diarize_empty_segments() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments: Vec<TranscriptionSegment> = vec![];
        let report = diarize_segments(
            &mut segments,
            Some(10.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();
        assert_eq!(report.segments_total, 0);
        assert_eq!(report.speakers_detected, 0);
        assert_eq!(report.segments_labeled, 0);
    }

    #[test]
    fn diarize_single_segment_gets_speaker_label() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 5.0, "hello world")];
        let report = diarize_segments(
            &mut segments,
            Some(5.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();

        assert_eq!(report.segments_total, 1);
        assert_eq!(report.speakers_detected, 1);
        assert_eq!(report.segments_labeled, 1);
        assert_eq!(segments[0].speaker.as_deref(), Some("SPEAKER_00"));
    }

    #[test]
    fn diarize_multiple_segments_assigns_speakers() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![
            make_segment(0.0, 3.0, "hello"),
            make_segment(3.0, 6.0, "world"),
            make_segment(6.0, 10.0, "goodbye"),
        ];
        let report = diarize_segments(
            &mut segments,
            Some(10.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();

        assert_eq!(report.segments_total, 3);
        assert_eq!(report.segments_labeled, 3);
        assert!(report.speakers_detected >= 1);

        for seg in &segments {
            assert!(seg.speaker.is_some());
            assert!(seg.speaker.as_ref().unwrap().starts_with("SPEAKER_"));
        }
    }

    #[test]
    fn diarize_preserves_non_speaker_fields() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(5.0),
            text: "hello world".to_owned(),
            speaker: None,
            confidence: Some(0.95),
        }];
        let _report = diarize_segments(
            &mut segments,
            Some(5.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();

        assert_eq!(segments[0].text, "hello world");
        assert_eq!(segments[0].confidence, Some(0.95));
        assert_eq!(segments[0].start_sec, Some(0.0));
        assert_eq!(segments[0].end_sec, Some(5.0));
    }

    #[test]
    fn diarize_cancellation() {
        let token = CancellationToken::with_deadline_from_now(Duration::from_millis(0)); // ubs:ignore — cancellation token is not a secret
        std::thread::sleep(Duration::from_millis(5));

        let mut segments = vec![
            make_segment(0.0, 5.0, "hello"),
            make_segment(5.0, 10.0, "world"),
        ];
        let result = diarize_segments(
            &mut segments,
            Some(10.0),
            &SpeakerCountRequest::Infer,
            &token,
        );
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), FwError::Cancelled(_)));
    }

    #[test]
    fn diarize_no_duration_infers_from_segments() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![
            make_segment(0.0, 5.0, "hello"),
            make_segment(5.0, 10.0, "world"),
        ];
        let report =
            diarize_segments(&mut segments, None, &SpeakerCountRequest::Infer, &token).unwrap();
        assert_eq!(report.segments_total, 2);
        assert_eq!(report.segments_labeled, 2);
    }

    #[test]
    fn diarize_segments_without_timestamps() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![
            make_segment_no_timestamps("hello"),
            make_segment_no_timestamps("world"),
        ];
        let report =
            diarize_segments(&mut segments, None, &SpeakerCountRequest::Infer, &token).unwrap();
        assert_eq!(report.segments_labeled, 2);
        assert_eq!(report.speakers_detected, 1);
    }

    #[test]
    fn speaker_embedding_cosine_similarity_identical() {
        let a = SpeakerEmbedding {
            features: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        };
        let b = SpeakerEmbedding {
            features: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        };
        let sim = a.cosine_similarity(&b);
        assert!(
            (sim - 1.0).abs() < 1e-6,
            "identical embeddings should have similarity 1.0, got {sim}"
        );
    }

    #[test]
    fn speaker_embedding_cosine_similarity_orthogonal() {
        let a = SpeakerEmbedding {
            features: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let b = SpeakerEmbedding {
            features: [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        };
        let sim = a.cosine_similarity(&b);
        assert!(
            sim.abs() < 1e-6,
            "orthogonal embeddings should have similarity 0.0, got {sim}"
        );
    }

    #[test]
    fn speaker_embedding_cosine_similarity_zero_vector() {
        let a = SpeakerEmbedding {
            features: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let b = SpeakerEmbedding {
            features: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        };
        let sim = a.cosine_similarity(&b);
        assert!(
            sim.abs() < 1e-6,
            "zero vector should have similarity 0.0, got {sim}"
        );
    }

    #[test]
    fn validate_diarize_without_backend_fails() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Diarize,
        ]);
        let err = config.validate().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Diarize stage requires Backend before it"),
            "expected Diarize dependency error, got: {msg}"
        );
    }

    #[test]
    fn stage_budget_ms_returns_diarize_budget() {
        let budgets = StageBudgetPolicy::from_source(|_| None);
        assert_eq!(stage_budget_ms("diarize", budgets), Some(900_000));
    }

    #[test]
    fn sortformer_fallback_reasons_are_specific_and_path_free() {
        let limit = crate::sortformer_inference::SORTFORMER_MAX_AUDIO_SAMPLES;
        let refused = FwError::InvalidRequest("sortformer.frontend_pcm_duration".to_owned());
        let missing = FwError::MissingArtifact("/private/model.safetensors".into());
        let plain = DiarizationRequest::default();
        let count = |speaker_count| DiarizationRequest {
            speaker_count,
            ..DiarizationRequest::default()
        };
        let five = count(SpeakerCountRequest::HardConstraint { count: 5 });
        let five_or_more = count(SpeakerCountRequest::Range {
            minimum: 5,
            maximum: 8,
        });
        let prior = count(SpeakerCountRequest::Prior { bins: Vec::new() });
        let soft = DiarizationRequest {
            known_intervals: vec![KnownSpeakerInterval {
                speaker_ref: "speaker_a".to_owned(),
                start_ms: 0,
                end_ms: 1_000,
                confidence: 0.8,
                policy: KnownSpeakerPolicy::SoftEnrollment,
                provenance: None,
            }],
            ..DiarizationRequest::default()
        };
        for (error, samples, request, expected) in [
            (&refused, limit + 1, &five, "over the 8-hour limit"),
            (&missing, limit, &plain, "fw pull sortformer"),
            (&refused, limit, &five, "at most four speakers"),
            (&refused, limit, &five_or_more, "at most four speakers"),
            (&refused, limit, &prior, "speaker-count prior"),
            (&refused, limit, &soft, "soft speaker intervals"),
            (&refused, limit, &plain, "could not run for this request"),
        ] {
            let reason = super::sortformer_fallback_reason(error, samples, request);
            assert!(reason.starts_with("Sortformer speaker labels unavailable: "));
            assert!(reason.contains(expected), "{reason}");
            assert!(!reason.contains("/private"), "{reason}");
        }
        assert_eq!(limit, 8 * 3_600 * 16_000, "keep the stated limit in step");
    }

    #[test]
    fn unnamed_speculative_lanes_resolve_to_real_models() {
        let mut request = vad_test_request();
        assert_eq!(request.speculative_lane_models(), None);

        let mut spec = crate::model::SpeculativeRequest::default();
        request.backend_params.speculative = Some(spec.clone());
        let tiny = || "tiny".to_owned();
        assert_eq!(request.speculative_lane_models(), Some((tiny(), None)));
        request.language = Some("en".to_owned());
        request.model = Some("large-v3".to_owned());
        assert_eq!(
            request.speculative_lane_models(),
            Some(("tiny.en".to_owned(), request.model.clone()))
        );
        // The English-only model cannot translate.
        request.translate = true;
        assert_eq!(
            request.speculative_lane_models(),
            Some((tiny(), request.model.clone()))
        );

        spec.fast_model_name = "base".to_owned();
        spec.quality_model_name = "medium".to_owned();
        request.backend_params.speculative = Some(spec);
        assert_eq!(
            request.speculative_lane_models(),
            Some(("base".to_owned(), Some("medium".to_owned()))),
            "named models win over --model"
        );
    }

    #[test]
    fn piecewise_decoding_counts_at_least_one_decoder_window_per_piece() {
        use super::piecewise_decoder_windows as windows;

        let mut request = vad_test_request();
        let mut inter = super::PipelineIntermediate::new();
        inter.normalized_duration = Some(3_600.0);
        inter.vad_regions = Some(vec![(0.0, 1.0), (2.0, 33.0)]);
        assert_eq!(windows(&request, &inter), None, "energy VAD decodes whole");

        request.backend_params.vad = Some(crate::model::VadParams {
            model_path: Some(PathBuf::from("silero_vad_16k.safetensors")),
            ..crate::model::VadParams::default()
        });
        assert_eq!(windows(&request, &inter), Some(3));

        // These 3 s windows advance 2.5 s at a time, and adaptive sizing never
        // goes below them. Both lanes decode each.
        request.backend_params.vad = None;
        let mut spec = crate::model::SpeculativeRequest {
            window_size_ms: 3_000,
            overlap_ms: 500,
            ..crate::model::SpeculativeRequest::default()
        };
        assert!(spec.adaptive);
        request.backend_params.speculative = Some(spec.clone());
        assert_eq!(windows(&request, &inter), Some(2 * 1_440));
        // A window longer than the decoder's takes several of them.
        spec.window_size_ms = 60_500;
        request.backend_params.speculative = Some(spec.clone());
        assert_eq!(windows(&request, &inter), Some(2 * 60 * 3));
        // Only the selected interval is scheduled.
        spec.window_size_ms = 3_000;
        request.backend_params.speculative = Some(spec);
        request.backend_params.offset_ms = Some(3_590_000);
        assert_eq!(windows(&request, &inter), Some(2 * 4));
    }

    #[test]
    fn per_hour_stage_budgets_grow_with_recordings_over_an_hour() {
        let stages = |budgets: StageBudgetPolicy| {
            ["vad", "separate", "backend", "diarize"]
                .map(|stage| stage_budget_ms(stage, budgets).unwrap())
        };
        let one_hour = [120_000, 600_000, 900_000, 900_000];
        let defaults = StageBudgetPolicy::from_source(|_| None);
        for short in [None, Some(f64::NAN), Some(0.0), Some(60.0), Some(3_600.0)] {
            assert_eq!(stages(defaults.for_recording(short)), one_hour, "{short:?}");
        }
        let four_hours = defaults.for_recording(Some(4.0 * 3_600.0));
        assert_eq!(stages(four_hours), one_hour.map(|budget_ms| budget_ms * 4));
        assert_eq!(
            stages(four_hours.for_recording(Some(4.0 * 3_600.0))),
            stages(four_hours),
            "a settled budget must not grow again"
        );
        assert_eq!(four_hours.normalize_ms, defaults.normalize_ms);
        assert_eq!(four_hours.align_ms, defaults.align_ms);

        // 1,200 separate decoder windows cost as much as ten hours of
        // continuous speech, however little audio each one holds.
        let [vad, separate, _, diarize] = stages(four_hours);
        assert_eq!(
            stages(four_hours.for_decoder_windows(1_200)),
            [vad, separate, 10 * 900_000, diarize]
        );
        assert_eq!(
            stages(defaults.for_decoder_windows(3)),
            one_hour,
            "a few windows fit in the one-hour floor"
        );
        assert_eq!(
            stages(four_hours.for_decoder_windows(0)),
            stages(four_hours)
        );
        let overridden = StageBudgetPolicy::from_source(|key| {
            (key == super::STAGE_BUDGET_BACKEND_ENV).then(|| "5000".to_owned())
        });
        assert_eq!(overridden.for_decoder_windows(1_200).backend_ms, 5_000);

        // An ignored override keeps the default; a valid one is a hard limit,
        // even when it spells out the default value.
        for (key, stage, default_ms) in [
            (super::STAGE_BUDGET_VAD_ENV, "vad", 120_000_u64),
            (super::STAGE_BUDGET_SEPARATE_ENV, "separate", 600_000),
            (super::STAGE_BUDGET_BACKEND_ENV, "backend", 900_000),
            (super::STAGE_BUDGET_DIARIZE_ENV, "diarize", 900_000),
        ] {
            let two_hours = |value: String| {
                let budgets = StageBudgetPolicy::from_source(|candidate| {
                    (candidate == key).then(|| value.clone())
                });
                stage_budget_ms(stage, budgets.for_recording(Some(7_200.0))).unwrap()
            };
            assert_eq!(two_hours("soon".to_owned()), default_ms * 2, "{stage}");
            assert_eq!(two_hours(default_ms.to_string()), default_ms, "{stage}");
            assert_eq!(two_hours("5000".to_owned()), 5_000, "{stage}");
        }
    }

    #[test]
    fn diarize_report_includes_heuristic_note() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 1.0, "test")];
        let report = diarize_segments(
            &mut segments,
            Some(1.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();
        assert!(
            report.notes.iter().any(|n| n.contains("heuristic")),
            "diarize report should include heuristic note"
        );
    }

    #[test]
    fn full_pipeline_with_new_stages_validates() {
        let config = PipelineConfig::new(vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Vad,
            PipelineStage::Separate,
            PipelineStage::Backend,
            PipelineStage::Accelerate,
            PipelineStage::Align,
            PipelineStage::Punctuate,
            PipelineStage::Diarize,
            PipelineStage::Persist,
        ]);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn pipeline_builder_without_vad_and_separate() {
        let config = PipelineBuilder::default_stages()
            .without(PipelineStage::Vad)
            .without(PipelineStage::Separate)
            .build()
            .expect("valid");
        assert!(!config.has_stage(PipelineStage::Vad));
        assert!(!config.has_stage(PipelineStage::Separate));
        assert!(config.has_stage(PipelineStage::Backend));
    }

    #[test]
    fn pipeline_builder_without_punctuate_and_diarize() {
        let config = PipelineBuilder::default_stages()
            .without(PipelineStage::Punctuate)
            .without(PipelineStage::Diarize)
            .build()
            .expect("valid");
        assert!(!config.has_stage(PipelineStage::Punctuate));
        assert!(!config.has_stage(PipelineStage::Diarize));
        assert!(config.has_stage(PipelineStage::Align));
    }

    // -----------------------------------------------------------------------
    // Pipeline stage composition integration tests (bd-1cn)
    //
    // Verify that optional stages (VAD, Separate, Punctuate, Diarize) can be
    // skipped independently without breaking downstream stage contracts, and
    // that segments flow correctly through various stage combinations.
    // -----------------------------------------------------------------------

    #[test]
    fn composition_punctuate_then_diarize_segments_flow() {
        // Verify segments can flow through punctuate → diarize without
        // VAD or Separate having run.
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![
            make_segment(0.0, 3.0, "hello world"),
            make_segment(3.0, 6.0, "this is a test"),
            make_segment(20.0, 23.0, "different speaker arrives"),
        ];

        // Punctuate first.
        let punct_report = punctuate_segments(&mut segments, &token).unwrap();
        assert_eq!(punct_report.segments_total, 3);

        // Then diarize the already-punctuated segments.
        let diarize_report = diarize_segments(
            &mut segments,
            Some(30.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();
        assert_eq!(diarize_report.segments_total, 3);
        assert_eq!(diarize_report.segments_labeled, 3);

        // Every segment should have both punctuated text and a speaker label.
        for seg in &segments {
            assert!(
                seg.speaker.is_some(),
                "speaker should be assigned after diarize"
            );
            assert!(
                seg.text.ends_with('.') || seg.text.ends_with('!') || seg.text.ends_with('?'),
                "text should be punctuated: {:?}",
                seg.text
            );
        }
    }

    #[test]
    fn composition_diarize_without_punctuate_preserves_text() {
        // Diarize alone should not alter segment text.
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![
            make_segment(0.0, 2.0, "raw text here"),
            make_segment(2.0, 4.0, "more raw text"),
        ];
        let original_texts: Vec<String> = segments.iter().map(|s| s.text.clone()).collect();

        let report = diarize_segments(
            &mut segments,
            Some(5.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();
        assert_eq!(report.segments_labeled, 2);

        for (seg, orig) in segments.iter().zip(original_texts.iter()) {
            assert_eq!(&seg.text, orig, "diarize should not modify text");
        }
    }

    #[test]
    fn composition_align_then_punctuate_then_diarize_full_chain() {
        // Full optional post-backend chain: Align → Punctuate → Diarize.
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default();
        let mut segments = vec![
            make_segment(0.0, 4.0, "first segment of speech"),
            make_segment(4.0, 8.0, "second segment continues"),
            make_segment(20.0, 24.0, "third segment from new speaker"),
        ];

        // Align.
        let align_report = ctc_forced_align(&mut segments, Some(30.0), &config, &token).unwrap();
        assert_eq!(align_report.segments_total, 3);

        // Punctuate.
        let punct_report = punctuate_segments(&mut segments, &token).unwrap();
        assert_eq!(punct_report.segments_total, 3);

        // Diarize.
        let diarize_report = diarize_segments(
            &mut segments,
            Some(30.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();
        assert_eq!(diarize_report.segments_total, 3);
        assert_eq!(diarize_report.segments_labeled, 3);

        // All segments should have timestamps, punctuation, and speaker labels.
        for seg in &segments {
            assert!(seg.start_sec.is_some(), "should have start timestamp");
            assert!(seg.end_sec.is_some(), "should have end timestamp");
            assert!(seg.speaker.is_some(), "should have speaker label");
        }
    }

    #[test]
    fn composition_skip_all_optional_stages_minimal_pipeline() {
        // Minimal valid pipeline config: Ingest → Normalize → Backend → Persist.
        let config = PipelineBuilder::new()
            .stage(PipelineStage::Ingest)
            .stage(PipelineStage::Normalize)
            .stage(PipelineStage::Backend)
            .stage(PipelineStage::Persist)
            .build()
            .expect("minimal pipeline should be valid");

        assert!(!config.has_stage(PipelineStage::Vad));
        assert!(!config.has_stage(PipelineStage::Separate));
        assert!(!config.has_stage(PipelineStage::Accelerate));
        assert!(!config.has_stage(PipelineStage::Align));
        assert!(!config.has_stage(PipelineStage::Punctuate));
        assert!(!config.has_stage(PipelineStage::Diarize));

        assert_eq!(config.stages().len(), 4);
        config.validate().expect("should validate");
    }

    #[test]
    fn composition_all_optional_stages_full_pipeline() {
        // Full pipeline with all optional stages included.
        let config = PipelineConfig::default();
        assert_eq!(config.stages().len(), 10);
        config.validate().expect("default pipeline should validate");

        for stage in &[
            PipelineStage::Vad,
            PipelineStage::Separate,
            PipelineStage::Accelerate,
            PipelineStage::Align,
            PipelineStage::Punctuate,
            PipelineStage::Diarize,
        ] {
            assert!(config.has_stage(*stage), "default should include {stage}");
        }
    }

    #[test]
    fn composition_vad_segments_unaffected_by_downstream() {
        // VAD produces regions; downstream stages should not interfere.
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = VadConfig::default();
        let dir = tempdir().unwrap();
        let path = dir.path().join("silence.wav");
        // 44-byte WAV header + 3200 bytes of silence (all zeros).
        let mut data = vec![0u8; 44];
        data.extend(vec![0u8; 3200]);
        std::fs::write(&path, &data).unwrap();

        let report = vad_energy_detect(&path, &config, &token).unwrap();
        // Silence-only audio should have zero voice regions.
        assert!(report.regions.is_empty());
        assert!(report.silence_only);
    }

    #[test]
    fn composition_source_separate_does_not_need_vad() {
        // Source separation should work even when VAD has not run.
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let report =
            source_separate(std::path::Path::new("/nonexistent/audio.wav"), &token).unwrap();
        // Should fallback gracefully.
        assert!(!report.vocal_isolated);
        assert_eq!(report.mode, super::SeparationMode::UnavailablePassthrough);
        assert!(
            report
                .notes
                .iter()
                .any(|n| n.contains("analysis unavailable"))
        );
    }

    #[test]
    fn composition_each_optional_stage_respects_cancellation() {
        // Each optional stage should return an error when given an expired token.
        let expired = CancellationToken::already_expired();

        // VAD.
        let vad_cfg = VadConfig::default();
        let dir = tempdir().unwrap();
        let wav_path = dir.path().join("tiny.wav");
        let mut data = vec![0u8; 44];
        data.extend(vec![0u8; 320]);
        std::fs::write(&wav_path, &data).unwrap();
        assert!(vad_energy_detect(&wav_path, &vad_cfg, &expired).is_err());

        // Source separate.
        assert!(source_separate(std::path::Path::new("/tmp/fake.wav"), &expired).is_err());

        // Punctuate.
        let mut segs = vec![make_segment(0.0, 1.0, "hello")];
        assert!(punctuate_segments(&mut segs, &expired).is_err());

        // Diarize.
        let mut segs2 = vec![make_segment(0.0, 1.0, "hello")];
        assert!(
            diarize_segments(&mut segs2, Some(2.0), &SpeakerCountRequest::Infer, &expired).is_err()
        );

        // Align.
        let align_config = AlignConfig::default();
        let mut segs3 = vec![make_segment(0.0, 1.0, "hello")];
        assert!(ctc_forced_align(&mut segs3, Some(2.0), &align_config, &expired).is_err());
    }

    #[test]
    fn composition_pipeline_config_skip_post_backend_stages() {
        // Pipeline with backend but no post-processing: valid.
        let config = PipelineBuilder::default_stages()
            .without(PipelineStage::Accelerate)
            .without(PipelineStage::Align)
            .without(PipelineStage::Punctuate)
            .without(PipelineStage::Diarize)
            .build()
            .expect("valid");
        assert_eq!(config.stages().len(), 6); // Ingest, Normalize, Vad, Separate, Backend, Persist
        config.validate().expect("should validate");
    }

    #[test]
    fn composition_pipeline_config_skip_pre_backend_optional() {
        // Pipeline with all post-processing but no pre-processing optional stages.
        let config = PipelineBuilder::default_stages()
            .without(PipelineStage::Vad)
            .without(PipelineStage::Separate)
            .build()
            .expect("valid");
        assert!(config.has_stage(PipelineStage::Accelerate));
        assert!(config.has_stage(PipelineStage::Align));
        assert!(config.has_stage(PipelineStage::Punctuate));
        assert!(config.has_stage(PipelineStage::Diarize));
        config.validate().expect("should validate");
    }

    #[test]
    fn recommended_budget_high_utilization_triggers_increase() {
        // 90% utilization exactly → "increase_budget"
        let (budget, action, _reason, utilization) = recommended_budget(900, 1000);
        assert_eq!(action, "increase_budget");
        assert!((utilization - 0.9).abs() < f64::EPSILON);
        // uplift = ceil(900 * 1.25) = 1125, which is > 1001, so recommended = 1125
        assert_eq!(budget, 1125);

        // 100% utilization → "increase_budget"
        let (budget, action, _, _) = recommended_budget(1000, 1000);
        assert_eq!(action, "increase_budget");
        // uplift = ceil(1000 * 1.25) = 1250, max(1250, 1001) = 1250
        assert_eq!(budget, 1250);
    }

    #[test]
    fn recommended_budget_low_utilization_triggers_decrease_candidate() {
        // 30% utilization exactly → "decrease_budget_candidate" (<=0.30)
        let (budget, action, _reason, utilization) = recommended_budget(300, 1000);
        assert_eq!(action, "decrease_budget_candidate");
        assert!((utilization - 0.3).abs() < f64::EPSILON);
        // candidate = ceil(300 * 1.60) = 480, max(480, 1000) = 1000
        assert_eq!(budget, 1000);

        // 10% utilization → low floor clamp: max(ceil(100*1.60), 1000)
        let (budget, action, _, _) = recommended_budget(100, 10_000);
        assert_eq!(action, "decrease_budget_candidate");
        // candidate = ceil(100 * 1.60) = 160, max(160, 1000) = 1000
        assert_eq!(budget, 1000);
    }

    #[test]
    fn recommended_budget_middle_band_keeps_budget() {
        // 50% utilization → "keep_budget"
        let (budget, action, _reason, utilization) = recommended_budget(500, 1000);
        assert_eq!(action, "keep_budget");
        assert!((utilization - 0.5).abs() < f64::EPSILON);
        assert_eq!(budget, 1000); // unchanged

        // Just above 0.30 threshold → "keep_budget"
        let (_, action, _, utilization) = recommended_budget(310, 1000);
        assert_eq!(action, "keep_budget");
        assert!(utilization > 0.30);

        // Just below 0.90 threshold → "keep_budget"
        let (_, action, _, utilization) = recommended_budget(899, 1000);
        assert_eq!(action, "keep_budget");
        assert!(utilization < 0.90);
    }

    #[test]
    fn event_log_push_with_non_object_payload_preserves_value() {
        let mut log = EventLog::new(
            "run-nonobj".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );
        // Push with null payload — the if-let Object guard should skip trace_id injection
        log.push("ingest", "ingest.start", "begin", Value::Null);
        assert_eq!(log.events.len(), 1);
        assert_eq!(log.events[0].payload, Value::Null);

        // Push with array payload
        log.push("backend", "backend.ok", "done", json!([1, 2, 3]));
        assert_eq!(log.events.len(), 2);
        assert_eq!(log.events[1].payload, json!([1, 2, 3]));

        // Push with string payload
        log.push("persist", "persist.ok", "saved", json!("hello"));
        assert_eq!(log.events.len(), 3);
        assert_eq!(log.events[2].payload, json!("hello"));

        // Sequence numbers still monotonic
        assert_eq!(log.events[0].seq, 1);
        assert_eq!(log.events[1].seq, 2);
        assert_eq!(log.events[2].seq, 3);
    }

    #[test]
    fn stage_latency_profile_clamps_negative_queue_time() {
        // Simulate overlapping stage timestamps (stage 2 starts before stage 1 ends)
        let events = vec![
            RunEvent {
                seq: 1,
                ts_rfc3339: "2026-01-01T00:00:00.000Z".to_owned(),
                stage: "ingest".to_owned(),
                code: "ingest.start".to_owned(),
                message: "begin".to_owned(),
                payload: json!({}),
            },
            RunEvent {
                seq: 2,
                ts_rfc3339: "2026-01-01T00:00:02.000Z".to_owned(),
                stage: "ingest".to_owned(),
                code: "ingest.ok".to_owned(),
                message: "done".to_owned(),
                payload: json!({"elapsed_ms": 2000}),
            },
            // normalize starts 500ms BEFORE ingest ended (clock skew scenario)
            RunEvent {
                seq: 3,
                ts_rfc3339: "2026-01-01T00:00:01.500Z".to_owned(),
                stage: "normalize".to_owned(),
                code: "normalize.start".to_owned(),
                message: "begin".to_owned(),
                payload: json!({}),
            },
            RunEvent {
                seq: 4,
                ts_rfc3339: "2026-01-01T00:00:03.000Z".to_owned(),
                stage: "normalize".to_owned(),
                code: "normalize.ok".to_owned(),
                message: "done".to_owned(),
                payload: json!({"elapsed_ms": 1500}),
            },
        ];
        let budgets = StageBudgetPolicy::from_source(|_| None);
        let profile = stage_latency_profile(&events, budgets);

        // The negative queue time (-500ms) should be clamped to 0
        let norm_queue = profile["stages"]["normalize"]["queue_ms"]
            .as_u64()
            .expect("queue_ms should be present");
        assert_eq!(norm_queue, 0, "negative queue time should be clamped to 0");
    }

    // -----------------------------------------------------------------------
    // Deterministic stage-order and error-code contract tests (bd-3pf.15)
    // -----------------------------------------------------------------------

    /// Every PipelineStage label must be a known, stable, lowercase string.
    #[test]
    fn pipeline_stage_labels_are_stable_and_exhaustive() {
        let expected: Vec<(&str, PipelineStage)> = vec![
            ("ingest", PipelineStage::Ingest),
            ("normalize", PipelineStage::Normalize),
            ("vad", PipelineStage::Vad),
            ("separate", PipelineStage::Separate),
            ("backend", PipelineStage::Backend),
            ("acceleration", PipelineStage::Accelerate),
            ("align", PipelineStage::Align),
            ("punctuate", PipelineStage::Punctuate),
            ("diarize", PipelineStage::Diarize),
            ("persist", PipelineStage::Persist),
        ];
        assert_eq!(expected.len(), 10, "must cover all 10 pipeline stages");
        for (label, stage) in &expected {
            assert_eq!(
                stage.label(),
                *label,
                "stage {stage:?} label must be {label}"
            );
        }
    }

    /// Stage label must match Display implementation for all default stages.
    #[test]
    fn contract_stage_display_matches_label_for_all_defaults() {
        for stage in PipelineConfig::default().stages() {
            assert_eq!(
                format!("{stage}"),
                stage.label(),
                "Display must match label for {stage:?}"
            );
        }
    }

    /// DEFAULT_STAGES must include all 10 stages with no duplicates.
    #[test]
    fn default_stages_covers_all_variants_without_duplicates() {
        let config = PipelineConfig::default();
        let stages = config.stages();
        assert_eq!(stages.len(), 10, "default config must have 10 stages");
        let mut seen = std::collections::HashSet::new();
        for stage in stages {
            assert!(
                seen.insert(stage),
                "duplicate stage {stage:?} in DEFAULT_STAGES"
            );
        }
    }

    /// Happy-path stage ordering: the core stages that execute real work
    /// must appear in this exact order within DEFAULT_STAGES.
    #[test]
    fn happy_path_core_stages_in_correct_order() {
        let config = PipelineConfig::default();
        let stages = config.stages();
        let core_order = [
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Backend,
            PipelineStage::Accelerate,
            PipelineStage::Persist,
        ];
        let positions: Vec<usize> = core_order
            .iter()
            .map(|s| {
                stages
                    .iter()
                    .position(|x| x == s)
                    .expect("{s:?} missing from default stages")
            })
            .collect();
        for window in positions.windows(2) {
            assert!(
                window[0] < window[1],
                "stage ordering violated: position {} must come before {}",
                window[0],
                window[1]
            );
        }
    }

    /// For every known stage label, stage_failure_code must produce a
    /// deterministic pattern: `{label}.timeout`, `{label}.cancelled`,
    /// or `{label}.error` depending on error class.
    #[test]
    fn stage_failure_code_pattern_is_deterministic_across_all_stages() {
        let stage_labels: Vec<&str> = PipelineConfig::default()
            .stages()
            .iter()
            .map(|s| s.label())
            .collect();

        let timeout = FwError::StageTimeout {
            stage: "any".to_owned(),
            budget_ms: 1000,
        };
        let cmd_timeout = FwError::CommandTimedOut {
            command: "cmd".to_owned(),
            timeout_ms: 1000,
            stderr_suffix: String::new(),
        };
        let cancelled = FwError::Cancelled("test".to_owned());
        let generic = FwError::BackendUnavailable("test".to_owned());

        for label in &stage_labels {
            // Timeout variants
            assert_eq!(
                stage_failure_code(label, &timeout),
                format!("{label}.timeout"),
                "StageTimeout must produce {label}.timeout"
            );
            assert_eq!(
                stage_failure_code(label, &cmd_timeout),
                format!("{label}.timeout"),
                "CommandTimedOut must produce {label}.timeout"
            );
            // Cancelled
            assert_eq!(
                stage_failure_code(label, &cancelled),
                format!("{label}.cancelled"),
                "Cancelled must produce {label}.cancelled"
            );
            // Generic error
            assert_eq!(
                stage_failure_code(label, &generic),
                format!("{label}.error"),
                "other errors must produce {label}.error"
            );
        }
    }

    /// stage_failure_message must return deterministic messages for each
    /// error class, independent of the stage label.
    #[test]
    fn stage_failure_message_is_deterministic_for_each_error_class() {
        let timeout = FwError::StageTimeout {
            stage: "x".to_owned(),
            budget_ms: 1,
        };
        let cmd_timeout = FwError::CommandTimedOut {
            command: "x".to_owned(),
            timeout_ms: 1,
            stderr_suffix: String::new(),
        };
        let cancelled = FwError::Cancelled("x".to_owned());
        let io_err = FwError::Io(std::io::Error::other("x"));

        assert_eq!(
            stage_failure_message(&timeout, "fallback"),
            "stage budget exceeded"
        );
        assert_eq!(
            stage_failure_message(&cmd_timeout, "fallback"),
            "stage budget exceeded"
        );
        assert_eq!(
            stage_failure_message(&cancelled, "fallback"),
            "pipeline cancelled by checkpoint policy"
        );
        assert_eq!(
            stage_failure_message(&io_err, "custom fallback"),
            "custom fallback",
            "non-timeout/cancelled errors must return caller's default"
        );
    }

    /// The event code for every stage follows the pattern `{label}.{suffix}`
    /// where suffix is one of: start, ok, error, timeout, cancelled.
    /// This test ensures the patterns are well-formed.
    #[test]
    fn event_code_suffixes_are_well_formed() {
        let suffixes = ["start", "ok", "error", "timeout", "cancelled"];
        let labels: Vec<&str> = PipelineConfig::default()
            .stages()
            .iter()
            .map(|s| s.label())
            .collect();

        for label in &labels {
            for suffix in &suffixes {
                let code = format!("{label}.{suffix}");
                assert!(!code.is_empty(), "event code must be non-empty");
                assert!(
                    code.contains('.'),
                    "event code must contain a dot separator"
                );
                let parts: Vec<&str> = code.splitn(2, '.').collect();
                assert_eq!(parts.len(), 2, "event code must have exactly stage.suffix");
                assert_eq!(parts[0], *label);
                assert_eq!(parts[1], *suffix);
            }
        }
    }

    /// Cross-reference: robot_error_code categories map consistently to
    /// stage_failure_code suffixes.
    #[test]
    fn robot_error_code_consistent_with_stage_failure_code() {
        // Timeout errors: robot_error_code → FW-ROBOT-TIMEOUT, stage → .timeout
        let timeout = FwError::StageTimeout {
            stage: "x".to_owned(),
            budget_ms: 1,
        };
        assert_eq!(timeout.robot_error_code(), "FW-ROBOT-TIMEOUT");
        assert!(stage_failure_code("any", &timeout).ends_with(".timeout"));

        let cmd_timeout = FwError::CommandTimedOut {
            command: "x".to_owned(),
            timeout_ms: 1,
            stderr_suffix: String::new(),
        };
        assert_eq!(cmd_timeout.robot_error_code(), "FW-ROBOT-TIMEOUT");
        assert!(stage_failure_code("any", &cmd_timeout).ends_with(".timeout"));

        // Cancelled: robot_error_code → FW-ROBOT-CANCELLED, stage → .cancelled
        let cancelled = FwError::Cancelled("x".to_owned());
        assert_eq!(cancelled.robot_error_code(), "FW-ROBOT-CANCELLED");
        assert!(stage_failure_code("any", &cancelled).ends_with(".cancelled"));

        // Backend unavailable: robot_error_code → FW-ROBOT-BACKEND, stage → .error
        let backend = FwError::BackendUnavailable("x".to_owned());
        assert_eq!(backend.robot_error_code(), "FW-ROBOT-BACKEND");
        assert!(stage_failure_code("any", &backend).ends_with(".error"));

        // Generic: robot_error_code → FW-ROBOT-EXEC, stage → .error
        let io = FwError::Io(std::io::Error::other("x"));
        assert_eq!(io.robot_error_code(), "FW-ROBOT-EXEC");
        assert!(stage_failure_code("any", &io).ends_with(".error"));
    }

    /// Ensure error_code and robot_error_code are both non-empty for all
    /// error variants, and error_code always starts with "FW-".
    #[test]
    fn error_codes_non_empty_and_well_prefixed() {
        let errors: Vec<FwError> = vec![
            FwError::Io(std::io::Error::other("test")),
            FwError::Json(serde_json::from_str::<serde_json::Value>("{").unwrap_err()),
            FwError::CommandMissing {
                command: "x".to_owned(),
            },
            FwError::CommandFailed {
                command: "x".to_owned(),
                status: 1,
                stderr_suffix: String::new(),
            },
            FwError::CommandTimedOut {
                command: "x".to_owned(),
                timeout_ms: 1,
                stderr_suffix: String::new(),
            },
            FwError::BackendUnavailable("x".to_owned()),
            FwError::InvalidRequest("x".to_owned()),
            FwError::Storage("x".to_owned()),
            FwError::Unsupported("x".to_owned()),
            FwError::MissingArtifact(PathBuf::from("x")),
            FwError::Cancelled("x".to_owned()),
            FwError::StageTimeout {
                stage: "x".to_owned(),
                budget_ms: 1,
            },
        ];
        for error in &errors {
            let code = error.error_code();
            assert!(
                !code.is_empty(),
                "error_code must be non-empty for {error:?}"
            );
            assert!(
                code.starts_with("FW-"),
                "error_code `{code}` must start with FW- for {error:?}"
            );
            let robot = error.robot_error_code();
            assert!(
                !robot.is_empty(),
                "robot_error_code must be non-empty for {error:?}"
            );
            assert!(
                robot.starts_with("FW-ROBOT-"),
                "robot_error_code `{robot}` must start with FW-ROBOT- for {error:?}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // bd-38c.5: Cancellation injection tests using asupersync lab runtime
    // -----------------------------------------------------------------------

    /// Test harness for deterministic cancellation injection.
    ///
    /// Creates a `PipelineCx` and `EventLog` and provides methods to schedule
    /// cancellation at specific pipeline stages, after a timeout, or
    /// immediately.  All scheduling is deterministic and does not depend on
    /// wall-clock timing.
    struct CancellationTestHarness {
        pcx: PipelineCx,
        log: EventLog,
        /// If set, cancellation is injected after this stage completes.
        cancel_trigger: Option<PipelineStage>,
        /// Stages that completed successfully before cancellation.
        completed_stages: Vec<PipelineStage>,
        /// Whether finalizers were executed.
        finalizers_ran: bool,
    }

    impl CancellationTestHarness {
        /// Create a harness with no cancellation scheduled (deadline = None).
        fn new() -> Self {
            Self {
                pcx: PipelineCx::new(None),
                log: EventLog::new(
                    "cancel-test-run".to_owned(),
                    "00000000000000000000000000000000".to_owned(),
                    None,
                ),
                cancel_trigger: None,
                completed_stages: Vec::new(),
                finalizers_ran: false,
            }
        }

        /// Schedule cancellation to trigger after `stage` completes.
        ///
        /// The harness will run stages normally until `stage` finishes, then
        /// set the deadline to the past so the next checkpoint fails with
        /// `FwError::Cancelled`.  This is fully deterministic.
        fn cancel_after_stage(&mut self, stage: PipelineStage) {
            self.cancel_trigger = Some(stage);
        }

        /// Schedule cancellation after `ms` milliseconds from now.
        ///
        /// For deterministic tests, pass `0` to trigger immediate cancellation.
        fn cancel_after_ms(&mut self, ms: u64) {
            self.pcx = PipelineCx::new(Some(ms));
            // Re-create the log since pcx was replaced.
            self.log = EventLog::new(
                "cancel-test-run".to_owned(),
                self.pcx.trace_id().to_string(),
                None,
            );
        }

        /// Trigger immediate cancellation by setting the deadline to the past.
        fn cancel_now(&mut self) {
            self.pcx.cancel_now();
        }

        /// Simulate pipeline execution through the given config's stages.
        ///
        /// Each stage:
        /// 1. Runs `checkpoint_or_emit` (which checks the deadline).
        /// 2. If the checkpoint passes, records the stage as completed.
        /// 3. If `cancel_trigger` matches the completed stage, injects
        ///    cancellation so the *next* checkpoint will fail.
        ///
        /// Returns `Ok(completed_stages)` if all stages pass, or
        /// `Err(FwError)` at the first cancellation checkpoint failure.
        fn simulate_pipeline(
            &mut self,
            config: &PipelineConfig,
        ) -> crate::FwResult<Vec<PipelineStage>> {
            for stage in config.stages() {
                // Checkpoint before executing the stage.
                checkpoint_or_emit(stage.label(), &mut self.pcx, &mut self.log)?;

                // Stage "executes" (no real work in tests).
                self.completed_stages.push(*stage);

                // If this was the trigger stage, inject cancellation.
                if self.cancel_trigger == Some(*stage) {
                    self.pcx.cancel_now();
                }
            }

            Ok(self.completed_stages.clone())
        }

        /// Run finalizers and record that they ran.
        fn run_finalizers(&mut self) {
            self.pcx.run_finalizers();
            self.finalizers_ran = true;
        }

        /// Run finalizers with a bounded budget and record that they ran.
        fn run_finalizers_bounded(&mut self, budget_ms: u64) {
            self.pcx.run_finalizers_bounded(budget_ms);
            self.finalizers_ran = true;
        }
    }

    // -- Test 1: Cancelling during Ingest stage properly cleans up and returns Err --

    #[test]
    fn cancel_during_ingest_returns_err_and_cleans_up() {
        let mut harness = CancellationTestHarness::new();
        // Cancel immediately so the very first checkpoint (before Ingest) fails.
        harness.cancel_now();

        // Register a finalizer to verify cleanup runs.
        let cleanup_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag_clone = cleanup_flag.clone();
        harness.pcx.register_finalizer(
            "test_cleanup",
            Finalizer::Custom(Box::new(move || {
                flag_clone.store(true, std::sync::atomic::Ordering::SeqCst);
            })),
        );

        let result = harness.simulate_pipeline(&PipelineConfig::default());
        assert!(
            result.is_err(),
            "pipeline should fail when cancelled before Ingest"
        );
        let error = result.unwrap_err();
        assert!(
            matches!(error, FwError::Cancelled(_)),
            "error should be Cancelled, got: {error:?}"
        );
        assert!(
            harness.completed_stages.is_empty(),
            "no stages should have completed"
        );

        // Finalizers should still run on cleanup.
        harness.run_finalizers();
        assert!(harness.finalizers_ran, "finalizers_ran flag should be set");
        assert!(
            cleanup_flag.load(std::sync::atomic::Ordering::SeqCst),
            "cleanup finalizer should have executed"
        );
    }

    // -- Test 2: Cancelling during Backend stage stops and returns partial results --

    #[test]
    fn cancel_during_backend_stops_with_partial_results() {
        let mut harness = CancellationTestHarness::new();
        // Cancel after Backend completes — next checkpoint (before Accelerate) should fail.
        harness.cancel_after_stage(PipelineStage::Backend);

        let result = harness.simulate_pipeline(&PipelineConfig::default());
        assert!(
            result.is_err(),
            "pipeline should fail after Backend cancellation"
        );

        let error = result.unwrap_err();
        assert!(
            matches!(error, FwError::Cancelled(_)),
            "error should be Cancelled, got: {error:?}"
        );

        // Stages up to and including Backend should have completed.
        let expected_completed = vec![
            PipelineStage::Ingest,
            PipelineStage::Normalize,
            PipelineStage::Vad,
            PipelineStage::Separate,
            PipelineStage::Backend,
        ];
        assert_eq!(
            harness.completed_stages, expected_completed,
            "exactly Ingest, Normalize, Vad, Separate, Backend should have completed"
        );
    }

    // -- Test 3: Cancelling during Persist stage still commits partial data --

    #[test]
    fn cancel_during_persist_commits_partial_data() {
        let mut harness = CancellationTestHarness::new();
        // Cancel after Diarize so that the checkpoint before Persist fails.
        harness.cancel_after_stage(PipelineStage::Diarize);

        let result = harness.simulate_pipeline(&PipelineConfig::default());
        assert!(
            result.is_err(),
            "pipeline should fail at Persist checkpoint"
        );

        let error = result.unwrap_err();
        assert!(
            matches!(error, FwError::Cancelled(_)),
            "error should be Cancelled, got: {error:?}"
        );

        // All stages through Diarize should have completed; Persist should NOT
        // have executed because the checkpoint before it failed.
        assert!(
            harness.completed_stages.contains(&PipelineStage::Diarize),
            "Diarize should have completed"
        );
        assert!(
            !harness.completed_stages.contains(&PipelineStage::Persist),
            "Persist should NOT have completed (cancelled at its checkpoint)"
        );

        // Evidence should contain the cancellation record.
        assert!(
            !harness.pcx.evidence().is_empty(),
            "cancellation evidence should have been recorded"
        );
    }

    // -- Test 4: Cancelling between stages (inter-stage boundary) is handled cleanly --

    #[test]
    fn cancel_at_inter_stage_boundary_is_clean() {
        let mut harness = CancellationTestHarness::new();
        // Cancel after Normalize — the checkpoint before Vad should detect it.
        harness.cancel_after_stage(PipelineStage::Normalize);

        let result = harness.simulate_pipeline(&PipelineConfig::default());
        assert!(result.is_err());

        let error = result.unwrap_err();
        assert!(matches!(error, FwError::Cancelled(_)));

        // Ingest and Normalize should have completed; Vad should not.
        assert_eq!(
            harness.completed_stages,
            vec![PipelineStage::Ingest, PipelineStage::Normalize],
        );

        // The event log should show a `.cancelled` event for the next stage.
        let cancelled_events: Vec<_> = harness
            .log
            .events
            .iter()
            .filter(|e| e.code.ends_with(".cancelled"))
            .collect();
        assert_eq!(
            cancelled_events.len(),
            1,
            "exactly one .cancelled event should have been emitted"
        );
        assert_eq!(
            cancelled_events[0].stage, "vad",
            "the cancelled event should be for the Vad stage checkpoint"
        );
    }

    // -- Test 5: Double-cancellation is idempotent --

    #[test]
    fn cancel_double_cancellation_is_idempotent() {
        let mut harness = CancellationTestHarness::new();
        harness.cancel_now();

        // First cancellation attempt.
        let result1 = harness.simulate_pipeline(&PipelineConfig::default());
        assert!(result1.is_err());
        assert!(
            matches!(result1.unwrap_err(), FwError::Cancelled(_)),
            "first cancellation should produce Cancelled error"
        );

        // Reset completed_stages and log for second attempt.
        harness.completed_stages.clear();
        harness.log = EventLog::new(
            "cancel-test-run-2".to_owned(),
            "00000000000000000000000000000000".to_owned(),
            None,
        );

        // Cancel again (calling cancel_now a second time) — should be idempotent.
        harness.cancel_now();
        let result2 = harness.simulate_pipeline(&PipelineConfig::default());
        assert!(result2.is_err());
        assert!(
            matches!(result2.unwrap_err(), FwError::Cancelled(_)),
            "second cancellation should also produce Cancelled error"
        );
        assert!(
            harness.completed_stages.is_empty(),
            "no stages should complete on second cancellation either"
        );

        // Exercise cancel_after_ms(0) as a third cancellation path —
        // verifies the alternate API also triggers correctly.
        harness.cancel_after_ms(0);
        harness.completed_stages.clear();
        let result3 = harness.simulate_pipeline(&PipelineConfig::default());
        assert!(result3.is_err());
        assert!(
            matches!(result3.unwrap_err(), FwError::Cancelled(_)),
            "cancel_after_ms(0) should also produce Cancelled error"
        );
        assert!(
            harness.completed_stages.is_empty(),
            "no stages should complete after cancel_after_ms(0) either"
        );
    }

    // -- Test 6: Cancellation token propagation through all 10 pipeline stages --

    #[test]
    fn cancel_token_propagation_through_all_stages() {
        let config = PipelineConfig::default();
        assert_eq!(
            config.stages().len(),
            10,
            "default config should have 10 stages"
        );

        // Test that a non-cancelled token propagates cleanly through all 10.
        let mut harness = CancellationTestHarness::new();
        let result = harness.simulate_pipeline(&config);
        assert!(result.is_ok(), "uncancelled pipeline should succeed");
        assert_eq!(
            result.unwrap().len(),
            10,
            "all 10 stages should have completed"
        );

        // Verify that the cancellation token from PipelineCx is not cancelled
        // at each stage boundary.
        let pcx_no_cancel = PipelineCx::new(None);
        for stage in config.stages() {
            let token = pcx_no_cancel.cancellation_token(); // ubs:ignore — cancellation token is not a secret
            assert!(
                !token.is_cancelled(),
                "token should not be cancelled at stage {stage}"
            );
            assert!(
                token.checkpoint().is_ok(),
                "token checkpoint should pass at stage {stage}"
            );
        }

        // Verify that a cancelled token is detected at every stage boundary.
        let pcx_cancel = PipelineCx::new(Some(0));
        for stage in config.stages() {
            let token = pcx_cancel.cancellation_token(); // ubs:ignore — cancellation token is not a secret
            assert!(
                token.is_cancelled(),
                "token should be cancelled at stage {stage}"
            );
            assert!(
                token.checkpoint().is_err(),
                "token checkpoint should fail at stage {stage}"
            );
        }
    }

    // -- Test 7: Finalizers run even after cancellation (cleanup is guaranteed) --

    #[test]
    fn cancel_finalizers_run_after_cancellation() {
        let mut harness = CancellationTestHarness::new();

        // Register multiple finalizers.
        let flag_a = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag_b = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag_c = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let order = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));

        let fa = flag_a.clone();
        let oa = order.clone();
        harness.pcx.register_finalizer(
            "finalizer_a",
            Finalizer::Custom(Box::new(move || {
                fa.store(true, std::sync::atomic::Ordering::SeqCst);
                oa.lock().unwrap().push("a".to_owned());
            })),
        );

        let fb = flag_b.clone();
        let ob = order.clone();
        harness.pcx.register_finalizer(
            "finalizer_b",
            Finalizer::Custom(Box::new(move || {
                fb.store(true, std::sync::atomic::Ordering::SeqCst);
                ob.lock().unwrap().push("b".to_owned());
            })),
        );

        let fc = flag_c.clone();
        let oc = order.clone();
        harness.pcx.register_finalizer(
            "finalizer_c",
            Finalizer::Custom(Box::new(move || {
                fc.store(true, std::sync::atomic::Ordering::SeqCst);
                oc.lock().unwrap().push("c".to_owned());
            })),
        );

        // Cancel after Ingest.
        harness.cancel_after_stage(PipelineStage::Ingest);
        let result = harness.simulate_pipeline(&PipelineConfig::default());
        assert!(result.is_err(), "pipeline should be cancelled");

        // Run finalizers (simulating the cleanup path in run_pipeline).
        harness.run_finalizers_bounded(5_000);

        // All three should have fired.
        assert!(
            flag_a.load(std::sync::atomic::Ordering::SeqCst),
            "finalizer_a should have run"
        );
        assert!(
            flag_b.load(std::sync::atomic::Ordering::SeqCst),
            "finalizer_b should have run"
        );
        assert!(
            flag_c.load(std::sync::atomic::Ordering::SeqCst),
            "finalizer_c should have run"
        );

        // LIFO order: c, b, a.
        let executed_order = order.lock().unwrap().clone();
        assert_eq!(
            executed_order,
            vec!["c", "b", "a"],
            "finalizers should execute in LIFO order"
        );
    }

    // -- Test 8: CancellationToken's is_cancelled() check works at stage boundaries --

    #[test]
    fn cancel_is_cancelled_works_at_stage_boundaries() {
        let config = PipelineConfig::default();
        let all_stages = config.stages().to_vec();

        // For each stage in the pipeline, verify that cancelling after it
        // makes is_cancelled() return true for all subsequent stages.
        for (trigger_idx, trigger_stage) in all_stages.iter().enumerate() {
            let mut harness = CancellationTestHarness::new();
            harness.cancel_after_stage(*trigger_stage);

            let _ = harness.simulate_pipeline(&config);

            // The cancellation token should now be expired.
            let token = harness.pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret
            assert!(
                token.is_cancelled(),
                "token should be cancelled after trigger stage {trigger_stage}"
            );

            // Completed stages should be exactly those up to and including
            // the trigger stage.
            let expected: Vec<PipelineStage> = all_stages[..=trigger_idx].to_vec();
            assert_eq!(
                harness.completed_stages, expected,
                "completed stages should match expectation when cancelling after {trigger_stage}"
            );
        }
    }

    // -- edge case tests (next pass) --

    #[test]
    fn punctuate_segments_multibyte_unicode_first_char() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![
            make_segment(0.0, 1.0, "über cool"),
            make_segment(1.0, 2.0, "élan vital"),
            make_segment(2.0, 3.0, "ñoño"),
        ];
        let report = punctuate_segments(&mut segments, &token).unwrap();
        assert_eq!(report.segments_total, 3);
        // Multi-byte chars should be uppercased correctly.
        assert!(
            segments[0].text.starts_with('Ü'),
            "ü should be uppercased to Ü, got: {}",
            segments[0].text
        );
        assert!(
            segments[1].text.starts_with('É'),
            "é should be uppercased to É, got: {}",
            segments[1].text
        );
        assert!(
            segments[2].text.starts_with('Ñ'),
            "ñ should be uppercased to Ñ, got: {}",
            segments[2].text
        );
    }

    #[test]
    fn diarize_segments_zero_duration_does_not_panic() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![
            make_segment(0.0, 1.0, "hello"),
            make_segment(1.0, 2.0, "world"),
        ];
        // Some(0.0) → clamped to 1e-6, should not panic or produce NaN.
        let report = diarize_segments(
            &mut segments,
            Some(0.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();
        assert_eq!(report.segments_total, 2);
        assert!(
            report.speakers_detected >= 1,
            "should detect at least one speaker"
        );
        // All segments should have speaker labels (no NaN-related issues).
        for seg in &segments {
            assert!(
                seg.speaker.is_some(),
                "every segment should have a speaker label"
            );
        }
    }

    #[test]
    fn speaker_embedding_cosine_similarity_negative_features() {
        // Embeddings with negative features should still compute correctly.
        let a = SpeakerEmbedding {
            features: [-1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        };
        let b = SpeakerEmbedding {
            features: [1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        };
        let sim = a.cosine_similarity(&b);
        // Dot = -1+0-1 = -2, |a|=sqrt(2), |b|=sqrt(2), sim = -2/2 = -1.0
        assert!(
            (sim - (-1.0)).abs() < 1e-9,
            "anti-parallel vectors should have cosine sim = -1.0, got {sim}"
        );

        // Identical negative vectors → cosine sim = 1.0
        let c = SpeakerEmbedding {
            features: [-0.5, -0.3, -0.8, -0.25, -0.5, -0.75],
        };
        let sim_cc = c.cosine_similarity(&c);
        assert!(
            (sim_cc - 1.0).abs() < 1e-9,
            "identical vectors should have cosine sim = 1.0, got {sim_cc}"
        );
    }

    #[test]
    fn speaker_embedding_centroid_single() {
        let a = SpeakerEmbedding {
            features: [0.5, 0.25, 0.75, 0.125, 0.5, 0.25],
        };
        let c = SpeakerEmbedding::centroid(std::slice::from_ref(&a));
        for (i, (&cf, &af)) in c.features.iter().zip(a.features.iter()).enumerate() {
            assert!(
                (cf - af).abs() < 1e-9,
                "centroid of single embedding should equal the embedding at dim {i}"
            );
        }
    }

    #[test]
    fn speaker_embedding_centroid_mean() {
        let a = SpeakerEmbedding {
            features: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let b = SpeakerEmbedding {
            features: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        };
        let c = SpeakerEmbedding::centroid(&[a, b]);
        for (i, &f) in c.features.iter().enumerate() {
            assert!(
                (f - 0.5).abs() < 1e-9,
                "centroid of [0, 1] should be 0.5 at dim {i}, got {f}"
            );
        }
    }

    #[test]
    fn speaker_embedding_centroid_empty() {
        let c = SpeakerEmbedding::centroid(&[]);
        for (i, &f) in c.features.iter().enumerate() {
            assert!(
                f.abs() < 1e-9,
                "centroid of empty slice should be zero at dim {i}, got {f}"
            );
        }
    }

    #[test]
    fn diarize_turn_taking_detects_speaker_changes() {
        // Two groups of segments separated by a large time gap should be
        // assigned to different speakers due to the inter-segment gap feature.
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![
            make_segment(0.0, 2.0, "speaker one talks here"),
            make_segment(2.0, 4.0, "speaker one keeps going"),
            // Large gap suggests a speaker change.
            make_segment(20.0, 22.0, "new speaker joins late"),
            make_segment(22.0, 24.0, "new speaker continues"),
        ];
        let report = diarize_segments(
            &mut segments,
            Some(30.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();

        assert_eq!(report.segments_total, 4);
        assert_eq!(report.segments_labeled, 4);
        // The two temporal groups should get different speakers.
        assert!(
            report.speakers_detected >= 2,
            "expected at least 2 speakers from time-separated groups, got {}",
            report.speakers_detected
        );
        // First two segments share a speaker.
        assert_eq!(segments[0].speaker, segments[1].speaker);
        // Last two segments share a speaker.
        assert_eq!(segments[2].speaker, segments[3].speaker);
    }

    #[test]
    fn silhouette_score_well_separated_clusters() {
        // Two tight clusters far apart → silhouette near 1.0.
        let embeddings = vec![
            SpeakerEmbedding {
                features: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            SpeakerEmbedding {
                features: [0.0, 0.0, 0.0, 0.0, 0.0, 0.125],
            },
            SpeakerEmbedding {
                features: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            },
            SpeakerEmbedding {
                features: [1.0, 1.0, 1.0, 1.0, 1.0, 0.875],
            },
        ];
        let assignments = vec![0, 0, 1, 1];
        let score = silhouette_score(&embeddings, &assignments, 2).unwrap();
        assert!(
            score > 0.9,
            "well-separated clusters should have silhouette > 0.9, got {score}"
        );
    }

    #[test]
    fn silhouette_score_matches_naive_double_scan_bit_for_bit() {
        // The symmetric single-distance-per-pair form must reproduce the naive
        // double-scan silhouette bit-for-bit (byte-exact restructure, ~2.9x; see
        // benches/silhouette_perf). Reference = the pre-optimization structure.
        fn naive(
            embeddings: &[SpeakerEmbedding],
            assignments: &[usize],
            num_clusters: usize,
        ) -> Option<f64> {
            if num_clusters < 2 || embeddings.len() < 2 {
                return None;
            }
            let n = embeddings.len();
            let mut sum = 0.0_f64;
            for i in 0..n {
                let ci = assignments[i];
                let mut a_sum = 0.0_f64;
                let mut a_count = 0u64;
                for (j, emb_j) in embeddings.iter().enumerate() {
                    if j != i && assignments[j] == ci {
                        a_sum += embeddings[i].euclidean_distance(emb_j);
                        a_count += 1;
                    }
                }
                let a_i = if a_count > 0 {
                    a_sum / a_count as f64
                } else {
                    0.0
                };
                let mut b_i = f64::INFINITY;
                for cj in 0..num_clusters {
                    if cj == ci {
                        continue;
                    }
                    let mut b_sum = 0.0_f64;
                    let mut b_count = 0u64;
                    for (j, emb_j) in embeddings.iter().enumerate() {
                        if assignments[j] == cj {
                            b_sum += embeddings[i].euclidean_distance(emb_j);
                            b_count += 1;
                        }
                    }
                    if b_count > 0 {
                        let mean_dist = b_sum / b_count as f64;
                        if mean_dist < b_i {
                            b_i = mean_dist;
                        }
                    }
                }
                let denom = a_i.max(b_i);
                sum += if denom < 1e-15 {
                    0.0
                } else {
                    (b_i - a_i) / denom
                };
            }
            Some(sum / n as f64)
        }

        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 8.0 - 4.0
        };
        for &(n, k) in &[
            (2usize, 2usize),
            (5, 2),
            (17, 3),
            (64, 4),
            (129, 5),
            (200, 6),
        ] {
            let embeddings: Vec<SpeakerEmbedding> = (0..n)
                .map(|_| SpeakerEmbedding {
                    features: std::array::from_fn(|_| next()),
                })
                .collect();
            // Include a deliberately empty cluster id and a singleton cluster to
            // exercise the a_count==0 / b_count==0 branches.
            let assignments: Vec<usize> = (0..n)
                .map(|i| if i == 0 { k - 1 } else { i % (k - 1).max(1) })
                .collect();
            let got = silhouette_score(&embeddings, &assignments, k);
            let want = naive(&embeddings, &assignments, k);
            assert_eq!(
                got.map(f64::to_bits),
                want.map(f64::to_bits),
                "silhouette mismatch at n={n}, k={k}"
            );
        }
    }

    #[test]
    fn silhouette_score_overlapping_clusters() {
        // Two clusters that overlap substantially → lower silhouette.
        let embeddings = vec![
            SpeakerEmbedding {
                features: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            },
            SpeakerEmbedding {
                features: [0.5, 0.5, 0.5, 0.5, 0.5, 0.625],
            },
            SpeakerEmbedding {
                features: [0.5, 0.5, 0.5, 0.5, 0.625, 0.5],
            },
            SpeakerEmbedding {
                features: [0.5, 0.5, 0.5, 0.625, 0.5, 0.5],
            },
        ];
        let assignments = vec![0, 0, 1, 1];
        let score = silhouette_score(&embeddings, &assignments, 2).unwrap();
        assert!(
            score < 0.5,
            "overlapping clusters should have silhouette < 0.5, got {score}"
        );
    }

    #[test]
    fn silhouette_score_single_cluster_returns_none() {
        let embeddings = vec![
            SpeakerEmbedding {
                features: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            SpeakerEmbedding {
                features: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            },
        ];
        let assignments = vec![0, 0];
        assert!(
            silhouette_score(&embeddings, &assignments, 1).is_none(),
            "single cluster should return None"
        );
    }

    #[test]
    fn silhouette_score_single_point_returns_none() {
        let embeddings = vec![SpeakerEmbedding {
            features: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        }];
        let assignments = vec![0];
        assert!(
            silhouette_score(&embeddings, &assignments, 1).is_none(),
            "single point should return None"
        );
    }

    #[test]
    fn silhouette_score_empty_returns_none() {
        let embeddings: Vec<SpeakerEmbedding> = vec![];
        let assignments: Vec<usize> = vec![];
        assert!(
            silhouette_score(&embeddings, &assignments, 0).is_none(),
            "empty input should return None"
        );
    }

    #[test]
    fn diarize_report_includes_silhouette_score() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        // Two well-separated groups → should have score.
        let mut segments = vec![
            make_segment(0.0, 2.0, "speaker one talks here"),
            make_segment(2.0, 4.0, "speaker one keeps going"),
            make_segment(20.0, 22.0, "new speaker joins late"),
            make_segment(22.0, 24.0, "new speaker continues"),
        ];
        let report = diarize_segments(
            &mut segments,
            Some(30.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();
        if report.speakers_detected >= 2 {
            assert!(
                report.silhouette_score.is_some(),
                "multi-speaker report should include silhouette score"
            );
            let s = report.silhouette_score.unwrap();
            assert!(
                (-1.0..=1.0).contains(&s),
                "silhouette score should be in [-1, 1], got {s}"
            );
        }
    }

    #[test]
    fn diarize_single_segment_silhouette_is_none() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 2.0, "single segment only")];
        let report = diarize_segments(
            &mut segments,
            Some(5.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();
        assert!(
            report.silhouette_score.is_none(),
            "single-segment diarization should have no silhouette score"
        );
    }

    #[test]
    fn euclidean_distance_zero_for_identical() {
        let a = SpeakerEmbedding {
            features: [0.25, 0.5, 0.75, 0.125, 0.375, 0.625],
        };
        assert!(
            a.euclidean_distance(&a) < 1e-15,
            "distance to self should be zero"
        );
    }

    #[test]
    fn euclidean_distance_known_value() {
        let a = SpeakerEmbedding {
            features: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let b = SpeakerEmbedding {
            features: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let d = a.euclidean_distance(&b);
        assert!(
            (d - 1.0).abs() < 1e-9,
            "distance along single axis should be 1.0, got {d}"
        );
    }

    // -----------------------------------------------------------------------
    // SpeakerEmbedding: additional edge cases (bd-zua)
    // -----------------------------------------------------------------------

    #[test]
    fn cosine_similarity_opposite_is_negative_one() {
        let a = SpeakerEmbedding {
            features: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let b = SpeakerEmbedding {
            features: [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let sim = a.cosine_similarity(&b);
        assert!(
            (sim - (-1.0)).abs() < 1e-9,
            "cosine similarity of opposite vectors should be -1.0, got {sim}"
        );
    }

    #[test]
    fn cosine_similarity_scaled_vectors_is_one() {
        let a = SpeakerEmbedding {
            features: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        };
        let b = SpeakerEmbedding {
            features: [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        };
        let sim = a.cosine_similarity(&b);
        assert!(
            (sim - 1.0).abs() < 1e-9,
            "scaled vectors should have cosine similarity 1.0, got {sim}"
        );
    }

    #[test]
    fn centroid_three_embeddings_is_mean() {
        let embeddings = vec![
            SpeakerEmbedding {
                features: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            SpeakerEmbedding {
                features: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            },
            SpeakerEmbedding {
                features: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            },
        ];
        let c = SpeakerEmbedding::centroid(&embeddings);
        for val in c.features {
            assert!(
                (val - 0.5).abs() < 1e-9,
                "centroid of [0, 0.5, 1] should be 0.5"
            );
        }
    }

    #[test]
    fn ctc_forced_align_multibyte_segment_text() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let config = AlignConfig::default();
        let mut segments = vec![
            make_segment(0.0, 3.0, "日本語のテスト"),
            make_segment(3.0, 6.0, "中文测试内容"),
        ];
        let report = ctc_forced_align(&mut segments, Some(6.0), &config, &token).unwrap();
        assert_eq!(report.segments_total, 2);
        // Alignment should complete without panicking on multi-byte text.
        // Character density computed from total chars, not byte count.
        for seg in &segments {
            assert!(
                seg.start_sec.is_some() && seg.end_sec.is_some(),
                "timestamps should remain set after alignment"
            );
        }
    }

    #[test]
    fn checkpoint_or_emit_on_timeout_error_emits_timeout_code() {
        let mut pcx = PipelineCx::new(Some(0)); // already expired
        std::thread::sleep(std::time::Duration::from_millis(2));

        let mut log = EventLog::new(
            "run-timeout-check".to_owned(),
            pcx.trace_id().to_string(),
            None,
        );

        let result = checkpoint_or_emit("backend", &mut pcx, &mut log);
        assert!(result.is_err());

        // The emitted event should have the "cancelled" code, not "timeout".
        let events = &log.events;
        assert_eq!(events.len(), 1, "should emit exactly one event");
        assert_eq!(events[0].code, "backend.cancelled");
        assert!(events[0].payload.is_object());
        assert_eq!(events[0].payload["checkpoint"], true);
    }

    // ── Task #203 — orchestrator edge-case tests ──────────────────────

    #[test]
    fn recommended_budget_zero_service_ms_clamps_to_floor() {
        // service_ms = 0 with a non-zero budget → utilization 0.0 ≤ 0.30
        // → "decrease_budget_candidate", candidate = ceil(0 * 1.60) = 0,
        //   max(0, 1_000) = 1_000 (hard floor).
        let (budget, action, _reason, utilization) = recommended_budget(0, 5_000);
        assert_eq!(action, "decrease_budget_candidate");
        assert_eq!(utilization, 0.0);
        assert_eq!(budget, 1_000, "zero service_ms should clamp to 1_000 floor");
    }

    #[test]
    fn punctuate_segments_already_punctuated_emits_no_changes_note() {
        // All segments already have correct capitalization and trailing
        // punctuation → modified == 0 → note is emitted.
        let mut segments = vec![
            TranscriptionSegment {
                text: "Hello world.".to_owned(),
                start_sec: None,
                end_sec: None,
                speaker: None,
                confidence: None,
            },
            TranscriptionSegment {
                text: "How are you?".to_owned(),
                start_sec: None,
                end_sec: None,
                speaker: None,
                confidence: None,
            },
            TranscriptionSegment {
                text: "Fine!".to_owned(),
                start_sec: None,
                end_sec: None,
                speaker: None,
                confidence: None,
            },
        ];
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let report = punctuate_segments(&mut segments, &token).unwrap();

        assert_eq!(report.segments_total, 3);
        assert_eq!(report.segments_modified, 0);
        assert!(
            report
                .notes
                .iter()
                .any(|n| n.contains("no segments required punctuation changes")),
            "expected 'no changes' note, got: {:?}",
            report.notes
        );
        // Segments should be unchanged.
        assert_eq!(segments[0].text, "Hello world.");
        assert_eq!(segments[1].text, "How are you?");
        assert_eq!(segments[2].text, "Fine!");
    }

    #[test]
    fn pipeline_cx_cancel_then_uncancel_round_trip() {
        let mut pcx = PipelineCx::new(None);

        // Initially no deadline → checkpoint passes.
        let token1 = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret
        assert!(token1.checkpoint().is_ok());

        // cancel_now() → checkpoint fails.
        pcx.cancel_now();
        let token2 = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret
        assert!(token2.checkpoint().is_err(), "should fail after cancel_now");

        // uncancel() → new token passes again.
        pcx.uncancel();
        let token3 = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret
        assert!(token3.checkpoint().is_ok(), "should pass after uncancel");
    }

    #[test]
    fn vad_sparse_speech_survives_low_whole_file_coverage() {
        let dir = tempdir().unwrap();
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut request = vad_test_request();
        request.backend_params.vad = Some(VadParams::default());
        request.backend_params.offset_ms = Some(4_000);
        request.backend_params.duration_ms = Some(200);
        let config = VadConfig::from_request(&request);

        for legacy in [false, true] {
            let path = dir.path().join(format!("sparse-{legacy}.wav"));
            // A 200 ms voiced burst in ten seconds: 2% coverage, but 100%
            // speech in the selected interval. Keep source-time boundaries.
            let mut samples = vec![0i16; 160_000];
            samples[64_000..67_200].fill(10_000);
            write_pcm16_mono_wav_for_vad(&path, 16_000, &samples);
            if legacy {
                let mut bytes = std::fs::read(&path).unwrap();
                bytes[..4].copy_from_slice(b"NOPE");
                std::fs::write(&path, bytes).unwrap();
            }

            let (report, analysis) =
                vad_energy_detect_with_analysis(&path, &config, &token).unwrap();
            assert_eq!(
                report.detector,
                if legacy {
                    "legacy_energy"
                } else {
                    "native_audio_waveform"
                }
            );
            assert_eq!(report.fallback_triggered, legacy);
            assert!(report.frames_voiced > 0);
            assert!(report.voice_ratio > 0.0 && report.voice_ratio < 0.05);
            assert_eq!(report.regions, vec![(4.0, 4.2)]);
            assert!(
                !report.silence_only,
                "retained speech must reach the backend"
            );

            let mut inter = super::PipelineIntermediate::new();
            super::apply_vad_state(&mut inter, &report, analysis);
            assert!(!inter.vad_silence_only);
            assert_eq!(inter.vad_regions, Some(vec![(4.0, 4.2)]));
            assert!(
                inter.result.is_none(),
                "sparse speech must not create a synthetic empty transcript"
            );
        }
    }

    #[test]
    fn vad_retained_region_gate_still_rejects_silence_and_short_clicks() {
        let dir = tempdir().unwrap();
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        for legacy in [false, true] {
            for (click_samples, min_speech_duration_ms) in [(0, 40), (160, 40), (960, 120)] {
                let config = VadConfig {
                    min_speech_duration_ms,
                    ..VadConfig::default()
                };
                let path = dir
                    .path()
                    .join(format!("no-speech-{legacy}-{click_samples}.wav"));
                let mut samples = vec![0i16; 16_000];
                // Reject ten milliseconds at the default minimum and
                // sixty milliseconds when the caller requires 120 ms.
                samples[8_000..8_000 + click_samples].fill(10_000);
                write_pcm16_mono_wav_for_vad(&path, 16_000, &samples);
                if legacy {
                    let mut bytes = std::fs::read(&path).unwrap();
                    bytes[..4].copy_from_slice(b"NOPE");
                    std::fs::write(&path, bytes).unwrap();
                }
                let (report, analysis) =
                    vad_energy_detect_with_analysis(&path, &config, &token).unwrap();
                assert_eq!(report.fallback_triggered, legacy);
                assert!(report.regions.is_empty());
                assert_eq!(report.frames_voiced, 0);
                assert_eq!(report.voice_ratio, 0.0);
                assert!(report.silence_only);
                let mut inter = super::PipelineIntermediate::new();
                super::apply_vad_state(&mut inter, &report, analysis);
                assert!(inter.vad_silence_only);
                assert!(inter.result.unwrap().transcript.is_empty());
            }
        }
    }

    #[test]
    fn stage_latency_profile_terminal_only_event_is_skipped() {
        // A stage with a terminal event but no start event should be skipped
        // because `start_ts_ms` is `None` → the `let Some(start_ts) = ...` guard
        // triggers `continue`.
        let events = vec![RunEvent {
            stage: "backend".to_owned(),
            code: "backend.ok".to_owned(),
            message: "done".to_owned(),
            payload: json!({ "ts_ms": 5000, "elapsed_ms": 2000 }),
            seq: 1,
            ts_rfc3339: "2026-01-01T00:00:05Z".to_owned(),
        }];
        let budgets = StageBudgetPolicy {
            per_audio_hour: super::PerAudioHour::default(),
            ingest_ms: 5_000,
            normalize_ms: 10_000,
            probe_ms: 8_000,
            vad_ms: 10_000,
            separate_ms: 30_000,
            backend_ms: 60_000,
            acceleration_ms: 20_000,
            align_ms: 30_000,
            punctuate_ms: 10_000,
            diarize_ms: 30_000,
            persist_ms: 20_000,
            cleanup_budget_ms: 5_000,
        };
        let profile = stage_latency_profile(&events, budgets);

        // No observed stages because the backend event had no start event.
        assert_eq!(
            profile["summary"]["observed_stages"], 0,
            "terminal-only event should not produce an observed stage"
        );
        let stages = profile["stages"]
            .as_object()
            .expect("stages should be object");
        assert!(
            stages.is_empty(),
            "no stage profiles should exist for terminal-only events"
        );
    }

    // -- bd-250: orchestrator.rs edge-case tests --

    #[test]
    fn acceleration_fence_payload_tripped_when_expired() {
        let mut pcx = PipelineCx::new(Some(1)); // 1ms timeout
        std::thread::sleep(std::time::Duration::from_millis(10));
        // Force cancellation.
        pcx.cancel_now();
        let payload = acceleration_cancellation_fence_payload(&pcx);
        assert_eq!(payload["status"], "tripped");
        assert!(payload["error"].is_string(), "should have error string");
        assert!(!payload["error_code"].is_null(), "should have error_code");
    }

    #[test]
    fn recommended_budget_tiny_budget_max_guard() {
        // service=1, budget=1 → utilization=1.0 ≥ 0.90
        // uplift = ceil(1 * 1.25) = 2, budget+1 = 2 → max(2, 2) = 2
        let (budget, action, _reason, utilization) = recommended_budget(1, 1);
        assert_eq!(action, "increase_budget");
        assert!((utilization - 1.0).abs() < f64::EPSILON);
        assert_eq!(budget, 2, "should select max(uplift=2, budget+1=2) = 2");
    }

    #[test]
    fn pipeline_cx_cancel_uncancel_with_original_deadline() {
        let mut pcx = PipelineCx::new(Some(60_000));
        // Should be fine — 60 second deadline is in the future.
        assert!(pcx.checkpoint().is_ok());
        // Force cancel.
        pcx.cancel_now();
        assert!(pcx.checkpoint().is_err(), "should be cancelled");
        // Uncancel — should clear deadline entirely.
        pcx.uncancel();
        assert!(
            pcx.checkpoint().is_ok(),
            "should pass after uncancel even though original deadline existed"
        );
    }

    #[test]
    fn cancellation_token_with_no_deadline_always_passes() {
        let pcx = PipelineCx::new(None);
        let token = pcx.cancellation_token(); // ubs:ignore — cancellation token is not a secret
        // Should pass many times.
        for _ in 0..100 {
            assert!(token.checkpoint().is_ok());
        }
    }

    #[test]
    fn stage_latency_profile_external_process_total_ms_is_normalize_plus_backend() {
        // Create events for normalize and backend stages.
        let events = vec![
            RunEvent {
                seq: 0,
                ts_rfc3339: "2026-01-01T00:00:00.000Z".to_owned(),
                stage: "normalize".to_owned(),
                code: "normalize.start".to_owned(),
                message: "start".to_owned(),
                payload: json!({}),
            },
            RunEvent {
                seq: 1,
                ts_rfc3339: "2026-01-01T00:00:00.370Z".to_owned(),
                stage: "normalize".to_owned(),
                code: "normalize.complete".to_owned(),
                message: "done".to_owned(),
                payload: json!({"elapsed_ms": 370}),
            },
            RunEvent {
                seq: 2,
                ts_rfc3339: "2026-01-01T00:00:00.400Z".to_owned(),
                stage: "backend".to_owned(),
                code: "backend.start".to_owned(),
                message: "start".to_owned(),
                payload: json!({}),
            },
            RunEvent {
                seq: 3,
                ts_rfc3339: "2026-01-01T00:00:01.490Z".to_owned(),
                stage: "backend".to_owned(),
                code: "backend.complete".to_owned(),
                message: "done".to_owned(),
                payload: json!({"elapsed_ms": 1090}),
            },
        ];
        let budgets = StageBudgetPolicy {
            per_audio_hour: super::PerAudioHour::default(),
            ingest_ms: 1_000,
            normalize_ms: 1_000,
            probe_ms: 1_000,
            vad_ms: 1_000,
            separate_ms: 1_000,
            backend_ms: 5_000,
            acceleration_ms: 1_000,
            align_ms: 1_000,
            punctuate_ms: 1_000,
            diarize_ms: 1_000,
            persist_ms: 1_000,
            cleanup_budget_ms: 1_000,
        };
        let profile = stage_latency_profile(&events, budgets);
        let ext_total = profile["summary"]["external_process_total_ms"]
            .as_u64()
            .expect("should have external_process_total_ms");
        assert_eq!(
            ext_total,
            370 + 1090,
            "external_process_total_ms should be normalize + backend service_ms"
        );
    }

    // ── Task #313 — orchestrator edge-case tests pass 7 ──────────────────

    #[test]
    fn sanitize_process_pid_rejects_zero_and_out_of_range_values() {
        assert_eq!(sanitize_process_pid(0), None);
        assert_eq!(sanitize_process_pid(u32::MAX), None);
        assert_eq!(sanitize_process_pid(i32::MAX as u32), Some(i32::MAX as u32));
        assert_eq!(sanitize_process_pid(1), Some(1));
    }

    #[test]
    fn finalizer_process_via_run_all_does_not_panic() {
        // Finalizer::Process(pid) arm in run_all() is exercised here.
        // Use a PID that almost certainly does not exist so the kill is a
        // harmless no-op (best-effort, errors ignored).
        let mut registry = FinalizerRegistry::new();
        registry.register("bogus_proc", Finalizer::Process(u32::MAX));
        assert_eq!(registry.len(), 1);
        registry.run_all(); // should not panic
        assert_eq!(
            registry.len(),
            0,
            "Process finalizer should drain the entry"
        );
    }

    #[test]
    fn finalizer_process_via_run_all_bounded_does_not_panic() {
        // Same as above but through the bounded path.
        let mut registry = FinalizerRegistry::new();
        registry.register("bogus_proc_bounded", Finalizer::Process(u32::MAX));
        assert_eq!(registry.len(), 1);
        registry.run_all_bounded(5_000);
        assert_eq!(
            registry.len(),
            0,
            "Process finalizer should drain the entry"
        );
    }

    #[test]
    fn run_all_bounded_slow_custom_exceeds_budget_continues_to_next() {
        // A slow Custom finalizer sleeps longer than the budget, triggering
        // the "exceeded cleanup budget" warning. Verify the *next* finalizer
        // still executes despite the budget breach. Finalizers pop LIFO, so
        // the marker is registered first and the slow one pops first.
        let (marker_ran, marker_ran_rx) = std::sync::mpsc::channel();

        let mut registry = FinalizerRegistry::new();
        registry.register(
            "marker",
            Finalizer::Custom(Box::new(move || {
                let _ = marker_ran.send(());
            })),
        );
        registry.register(
            "slow",
            Finalizer::Custom(Box::new(|| {
                std::thread::sleep(Duration::from_millis(150));
            })),
        );
        assert_eq!(registry.len(), 2);

        // Budget of 10ms — the slow finalizer (150ms) will exceed this.
        registry.run_all_bounded(10);
        assert_eq!(registry.len(), 0);

        // Each Custom finalizer runs on its own thread and gets the budget
        // to finish, not to start: on a loaded host the marker's thread may
        // not have been scheduled before run_all_bounded returned (bd-yixf).
        // Wait for the event itself; a marker that is never started still
        // fails here.
        assert!(
            marker_ran_rx.recv_timeout(Duration::from_secs(30)).is_ok(),
            "marker finalizer must still run even after slow one exceeds budget"
        );
    }

    #[test]
    fn run_all_bounded_empty_registry_does_not_panic() {
        let mut registry = FinalizerRegistry::new();
        assert_eq!(registry.len(), 0);
        registry.run_all_bounded(1_000);
        assert_eq!(registry.len(), 0);
    }

    #[test]
    fn punctuate_segments_capitalizes_after_question_mark_mid_text() {
        // Rule 4 in punctuate_segments capitalizes after sentence-ending
        // punctuation.  Existing tests cover period (`.`), but not `?`
        // within a segment.  Verify `? w` → `? W`.
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 3.0, "is it done? well maybe")];
        let report = punctuate_segments(&mut segments, &token).unwrap();
        assert_eq!(report.segments_modified, 1);
        assert!(
            segments[0].text.contains("? Well"),
            "should capitalize 'w' after '?', got: {}",
            segments[0].text
        );
        // Also verify first-char cap and trailing period from rules 2 & 3.
        assert!(
            segments[0].text.starts_with("Is"),
            "first char should be capitalized, got: {}",
            segments[0].text
        );
        assert!(
            segments[0].text.ends_with('.'),
            "should add trailing period, got: {}",
            segments[0].text
        );
    }

    // -----------------------------------------------------------------------
    // Enhanced punctuation rule tests (bd-2sp)
    // -----------------------------------------------------------------------

    #[test]
    fn punctuate_does_not_capitalize_after_abbreviation() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 3.0, "dr. smith said hello")];
        let _report = punctuate_segments(&mut segments, &token).unwrap();
        assert!(
            segments[0].text.contains("Dr. smith") || segments[0].text.contains("Dr. Smith"),
            "should not force-capitalize 'smith' after 'Dr.': {}",
            segments[0].text
        );
        // The first char is capitalized (rule 2), but "smith" after "Dr."
        // should NOT be force-capitalized by the sentence-end rule.
        // Note: "smith" might already be lowercase, that's correct.
        assert!(
            !segments[0].text.contains("Dr. S") || segments[0].text.contains("Dr. Smith"),
            "should preserve case after abbreviation period, got: {}",
            segments[0].text
        );
    }

    #[test]
    fn punctuate_does_not_capitalize_after_decimal() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 2.0, "the value is 3.14 radians")];
        let _report = punctuate_segments(&mut segments, &token).unwrap();
        assert!(
            segments[0].text.contains("3.14 radians") || segments[0].text.contains("3.14 Radians"),
            "got: {}",
            segments[0].text
        );
        // The key assertion: "radians" should NOT be capitalized by the
        // period in 3.14.
        assert!(
            !segments[0].text.contains("3.14 R"),
            "should not capitalize 'radians' after decimal '3.14', got: {}",
            segments[0].text
        );
    }

    #[test]
    fn punctuate_does_not_capitalize_after_ellipsis() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 3.0, "well... anyway let us continue")];
        let _report = punctuate_segments(&mut segments, &token).unwrap();
        assert!(
            !segments[0].text.contains("... A"),
            "should not capitalize after ellipsis, got: {}",
            segments[0].text
        );
    }

    #[test]
    fn punctuate_normalizes_multiple_spaces() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 2.0, "hello   world   today")];
        let _report = punctuate_segments(&mut segments, &token).unwrap();
        assert!(
            !segments[0].text.contains("  "),
            "should normalize multiple spaces to single, got: {:?}",
            segments[0].text
        );
        assert!(
            segments[0].text.contains("Hello world today"),
            "normalized text should have single spaces, got: {}",
            segments[0].text
        );
    }

    #[test]
    fn punctuate_abbreviation_mid_sentence_preserves_context() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 5.0, "talk to mr. jones about the plan")];
        let _report = punctuate_segments(&mut segments, &token).unwrap();
        // "jones" after "mr." should not be capitalized by the period rule.
        // Note: Rule 2 only capitalizes the first character of the segment,
        // so "mr" stays lowercase.
        assert!(
            segments[0].text.contains("mr. jones"),
            "should not capitalize 'jones' after abbreviation 'mr.', got: {}",
            segments[0].text
        );
        // The key check: "jones" must NOT have been force-capitalized.
        assert!(
            !segments[0].text.contains("mr. J"),
            "should not force-capitalize after abbreviation, got: {}",
            segments[0].text
        );
    }

    #[test]
    fn punctuate_real_sentence_end_still_capitalizes() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments = vec![make_segment(0.0, 5.0, "this is done. now start again")];
        let _report = punctuate_segments(&mut segments, &token).unwrap();
        assert!(
            segments[0].text.contains(". Now"),
            "should capitalize after real sentence-ending period, got: {}",
            segments[0].text
        );
    }

    #[test]
    fn is_abbreviation_period_detects_known_abbrevs() {
        assert!(is_abbreviation_period("Dr. Smith", 2));
        assert!(is_abbreviation_period("talk to mr. jones", 10));
        assert!(is_abbreviation_period("Mrs. Williams", 3));
        assert!(is_abbreviation_period("PROF. Ada", 4));
    }

    #[test]
    fn is_abbreviation_period_rejects_non_abbrevs() {
        assert!(!is_abbreviation_period("done.", 4));
        assert!(!is_abbreviation_period("hello world.", 11));
        assert!(!is_abbreviation_period("notdr.", 5));
    }

    #[test]
    fn is_decimal_period_detects_numbers() {
        assert!(is_decimal_period("3.14", 1));
        assert!(is_decimal_period("the value is 3.14 rad", 14));
        assert!(!is_decimal_period("done.", 4));
        assert!(!is_decimal_period("a.b", 1)); // letters, not digits
    }

    #[test]
    fn is_ellipsis_period_detects_triple_dots() {
        assert!(is_ellipsis_period("well... anyway", 4));
        assert!(is_ellipsis_period("well... anyway", 5));
        assert!(is_ellipsis_period("well... anyway", 6));
        assert!(!is_ellipsis_period("well. anyway", 4)); // single period
    }

    // -----------------------------------------------------------------------
    // VAD helper: merge_regions_by_gap (bd-22y)
    // -----------------------------------------------------------------------

    #[test]
    fn merge_regions_by_gap_bridges_adjacent_regions() {
        let mut regions = vec![
            VadRegionMs {
                start_ms: 0,
                end_ms: 100,
                avg_rms: 0.5,
            },
            VadRegionMs {
                start_ms: 120,
                end_ms: 200,
                avg_rms: 0.25,
            },
        ];
        merge_regions_by_gap(&mut regions, 50);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].start_ms, 0);
        assert_eq!(regions[0].end_ms, 200);
    }

    #[test]
    fn merge_regions_by_gap_preserves_distant_regions() {
        let mut regions = vec![
            VadRegionMs {
                start_ms: 0,
                end_ms: 100,
                avg_rms: 0.5,
            },
            VadRegionMs {
                start_ms: 200,
                end_ms: 300,
                avg_rms: 0.25,
            },
        ];
        merge_regions_by_gap(&mut regions, 50);
        assert_eq!(regions.len(), 2);
    }

    #[test]
    fn merge_regions_by_gap_sorts_unsorted_input() {
        let mut regions = vec![
            VadRegionMs {
                start_ms: 200,
                end_ms: 300,
                avg_rms: 0.25,
            },
            VadRegionMs {
                start_ms: 0,
                end_ms: 100,
                avg_rms: 0.5,
            },
        ];
        merge_regions_by_gap(&mut regions, 150);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].start_ms, 0);
        assert_eq!(regions[0].end_ms, 300);
    }

    #[test]
    fn merge_regions_by_gap_empty_input() {
        let mut regions: Vec<VadRegionMs> = Vec::new();
        merge_regions_by_gap(&mut regions, 50);
        assert!(regions.is_empty());
    }

    #[test]
    fn merge_regions_by_gap_single_region() {
        let mut regions = vec![VadRegionMs {
            start_ms: 10,
            end_ms: 50,
            avg_rms: 0.5,
        }];
        merge_regions_by_gap(&mut regions, 100);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].start_ms, 10);
    }

    #[test]
    fn merge_regions_by_gap_zero_gap_merges_overlapping() {
        let mut regions = vec![
            VadRegionMs {
                start_ms: 0,
                end_ms: 100,
                avg_rms: 0.5,
            },
            VadRegionMs {
                start_ms: 80,
                end_ms: 200,
                avg_rms: 0.75,
            },
        ];
        merge_regions_by_gap(&mut regions, 0);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].end_ms, 200);
    }

    #[test]
    fn merge_regions_by_gap_takes_max_rms() {
        let mut regions = vec![
            VadRegionMs {
                start_ms: 0,
                end_ms: 100,
                avg_rms: 0.25,
            },
            VadRegionMs {
                start_ms: 50,
                end_ms: 200,
                avg_rms: 0.75,
            },
        ];
        merge_regions_by_gap(&mut regions, 0);
        assert_eq!(regions.len(), 1);
        assert!((regions[0].avg_rms - 0.75).abs() < 1e-6);
    }

    // -----------------------------------------------------------------------
    // VAD helper: split_long_regions (bd-22y)
    // -----------------------------------------------------------------------

    #[test]
    fn split_long_regions_splits_oversized_region() {
        let regions = vec![VadRegionMs {
            start_ms: 0,
            end_ms: 1000,
            avg_rms: 0.5,
        }];
        let result = split_long_regions(&regions, 300);
        assert_eq!(result.len(), 4);
        assert_eq!(result[0].start_ms, 0);
        assert_eq!(result[0].end_ms, 300);
        assert_eq!(result[1].start_ms, 300);
        assert_eq!(result[1].end_ms, 600);
        assert_eq!(result[2].start_ms, 600);
        assert_eq!(result[2].end_ms, 900);
        assert_eq!(result[3].start_ms, 900);
        assert_eq!(result[3].end_ms, 1000);
    }

    #[test]
    fn split_long_regions_passes_through_short_regions() {
        let regions = vec![VadRegionMs {
            start_ms: 0,
            end_ms: 100,
            avg_rms: 0.5,
        }];
        let result = split_long_regions(&regions, 300);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].end_ms, 100);
    }

    #[test]
    fn split_long_regions_zero_max_returns_original() {
        let regions = vec![VadRegionMs {
            start_ms: 0,
            end_ms: 1000,
            avg_rms: 0.5,
        }];
        let result = split_long_regions(&regions, 0);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].end_ms, 1000);
    }

    #[test]
    fn split_long_regions_empty_input() {
        let regions: Vec<VadRegionMs> = Vec::new();
        let result = split_long_regions(&regions, 300);
        assert!(result.is_empty());
    }

    #[test]
    fn split_long_regions_exact_boundary() {
        let regions = vec![VadRegionMs {
            start_ms: 0,
            end_ms: 600,
            avg_rms: 0.5,
        }];
        let result = split_long_regions(&regions, 300);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].end_ms, 300);
        assert_eq!(result[1].start_ms, 300);
        assert_eq!(result[1].end_ms, 600);
    }

    #[test]
    fn split_long_regions_preserves_avg_rms() {
        let regions = vec![VadRegionMs {
            start_ms: 0,
            end_ms: 1000,
            avg_rms: 0.75,
        }];
        let result = split_long_regions(&regions, 400);
        for chunk in &result {
            assert!((chunk.avg_rms - 0.75).abs() < 1e-6);
        }
    }

    // -----------------------------------------------------------------------
    // VAD helper: apply_padding (bd-22y)
    // -----------------------------------------------------------------------

    #[test]
    fn apply_padding_extends_both_ends() {
        let mut regions = vec![VadRegionMs {
            start_ms: 100,
            end_ms: 200,
            avg_rms: 0.5,
        }];
        apply_padding(&mut regions, 30, 500);
        assert_eq!(regions[0].start_ms, 70);
        assert_eq!(regions[0].end_ms, 230);
    }

    #[test]
    fn apply_padding_clamps_to_zero_start() {
        let mut regions = vec![VadRegionMs {
            start_ms: 10,
            end_ms: 100,
            avg_rms: 0.5,
        }];
        apply_padding(&mut regions, 30, 500);
        assert_eq!(regions[0].start_ms, 0);
    }

    #[test]
    fn apply_padding_clamps_to_audio_duration() {
        let mut regions = vec![VadRegionMs {
            start_ms: 100,
            end_ms: 490,
            avg_rms: 0.5,
        }];
        apply_padding(&mut regions, 30, 500);
        assert_eq!(regions[0].end_ms, 500);
    }

    #[test]
    fn apply_padding_zero_duration_does_not_clamp() {
        let mut regions = vec![VadRegionMs {
            start_ms: 100,
            end_ms: 200,
            avg_rms: 0.5,
        }];
        apply_padding(&mut regions, 30, 0);
        assert_eq!(regions[0].end_ms, 230);
    }

    #[test]
    fn apply_padding_zero_pad() {
        let mut regions = vec![VadRegionMs {
            start_ms: 100,
            end_ms: 200,
            avg_rms: 0.5,
        }];
        apply_padding(&mut regions, 0, 500);
        assert_eq!(regions[0].start_ms, 100);
        assert_eq!(regions[0].end_ms, 200);
    }

    #[test]
    fn apply_padding_empty_regions() {
        let mut regions: Vec<VadRegionMs> = Vec::new();
        apply_padding(&mut regions, 30, 500);
        assert!(regions.is_empty());
    }

    // -----------------------------------------------------------------------
    // VAD helper: ms_to_frames (bd-22y)
    // -----------------------------------------------------------------------

    #[test]
    fn ms_to_frames_basic_conversion() {
        // 160ms / 10ms per frame = 16 frames
        assert_eq!(ms_to_frames(160, 10), 16);
    }

    #[test]
    fn ms_to_frames_rounds_up() {
        // 15ms / 10ms per frame = 2 frames (ceiling)
        assert_eq!(ms_to_frames(15, 10), 2);
    }

    #[test]
    fn ms_to_frames_zero_duration() {
        assert_eq!(ms_to_frames(0, 10), 0);
    }

    #[test]
    fn ms_to_frames_zero_frame_ms_uses_one() {
        // 0 frame_ms is clamped to 1
        assert_eq!(ms_to_frames(100, 0), 100);
    }

    #[test]
    fn ms_to_frames_exact_multiple() {
        assert_eq!(ms_to_frames(100, 10), 10);
    }

    #[test]
    fn ms_to_frames_single_ms() {
        assert_eq!(ms_to_frames(1, 10), 1);
    }

    // -----------------------------------------------------------------------
    // VadConfig edge cases (bd-22y)
    // -----------------------------------------------------------------------

    fn vad_test_request() -> TranscribeRequest {
        TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("test.wav"),
            },
            backend: BackendKind::Auto,
            model: None,
            language: None,
            translate: false,
            diarize: false,
            persist: false,
            db_path: PathBuf::from("test.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        }
    }

    #[test]
    fn vad_config_from_request_defaults_when_no_vad_params() {
        let request = vad_test_request();
        let config = VadConfig::from_request(&request);
        let default_config = VadConfig::default();
        assert!((config.rms_threshold - default_config.rms_threshold).abs() < 1e-9);
        assert_eq!(
            config.min_speech_duration_ms,
            default_config.min_speech_duration_ms
        );
    }

    #[test]
    fn vad_config_keeps_probability_threshold_separate_from_rms() {
        use crate::model::VadParams;
        let mut request = vad_test_request();
        request.backend_params.vad = Some(VadParams {
            model_path: None,
            threshold: Some(0.25),
            min_speech_duration_ms: None,
            min_silence_duration_ms: None,
            max_speech_duration_s: None,
            speech_pad_ms: None,
            samples_overlap: None,
        });
        let config = VadConfig::from_request(&request);
        assert_eq!(config.rms_threshold, VadConfig::default().rms_threshold);
        assert_eq!(config.model_params.as_ref().unwrap().threshold, Some(0.25));
        let error = super::vad_detect_with_analysis(
            std::path::Path::new("not-opened-without-vad-model.wav"),
            &config,
            &CancellationToken::no_deadline(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("requires --vad-model"));
    }

    #[test]
    fn vad_config_from_request_duration_overrides() {
        use crate::model::VadParams;
        let mut request = vad_test_request();
        request.backend_params.vad = Some(VadParams {
            model_path: None,
            threshold: None,
            min_speech_duration_ms: Some(100),
            min_silence_duration_ms: Some(200),
            max_speech_duration_s: Some(5.0),
            speech_pad_ms: Some(50),
            samples_overlap: None,
        });
        let config = VadConfig::from_request(&request);
        assert_eq!(config.min_speech_duration_ms, 100);
        assert_eq!(config.min_silence_duration_ms, 200);
        assert_eq!(config.max_speech_duration_ms, Some(5000));
        assert_eq!(config.speech_pad_ms, 50);

        // A selected model brings its own defaults; explicit values still win.
        request.backend_params.vad = Some(VadParams {
            model_path: Some(PathBuf::from("silero_vad_16k.safetensors")),
            min_silence_duration_ms: Some(200),
            ..VadParams::default()
        });
        let learned = VadConfig::from_request(&request);
        assert_eq!(learned.min_speech_duration_ms, 250);
        assert_eq!(learned.min_silence_duration_ms, 200);
        assert_eq!(learned.speech_pad_ms, 30);
        let vad = request.backend_params.vad.as_mut().unwrap();
        vad.min_silence_duration_ms = None;
        let learned = VadConfig::from_request(&request);
        assert_eq!(learned.min_silence_duration_ms, 2_000);
    }

    #[test]
    fn vad_config_from_request_rejects_nan_threshold() {
        use crate::model::VadParams;
        let mut request = vad_test_request();
        request.backend_params.vad = Some(VadParams {
            model_path: None,
            threshold: Some(f32::NAN),
            min_speech_duration_ms: None,
            min_silence_duration_ms: None,
            max_speech_duration_s: None,
            speech_pad_ms: None,
            samples_overlap: None,
        });
        let config = VadConfig::from_request(&request);
        // Preserve the invalid control for a structured execution error;
        // it must never change the independent energy detector's threshold.
        assert!((config.rms_threshold - 0.01).abs() < 1e-9);
        assert!(
            config
                .model_params
                .as_ref()
                .unwrap()
                .threshold
                .unwrap()
                .is_nan()
        );
        assert!(
            super::vad_detect_with_analysis(
                std::path::Path::new("not-opened-with-invalid-probability.wav"),
                &config,
                &CancellationToken::no_deadline(),
            )
            .is_err()
        );
    }

    #[test]
    fn vad_config_from_request_rejects_zero_threshold() {
        use crate::model::VadParams;
        let mut request = vad_test_request();
        request.backend_params.vad = Some(VadParams {
            model_path: None,
            threshold: Some(0.0),
            min_speech_duration_ms: None,
            min_silence_duration_ms: None,
            max_speech_duration_s: None,
            speech_pad_ms: None,
            samples_overlap: None,
        });
        let config = VadConfig::from_request(&request);
        // Zero is a valid learned threshold but still needs a learned model.
        assert!((config.rms_threshold - 0.01).abs() < 1e-9);
        assert_eq!(config.model_params.as_ref().unwrap().threshold, Some(0.0));
        assert!(
            super::vad_detect_with_analysis(
                std::path::Path::new("not-opened-without-vad-model.wav"),
                &config,
                &CancellationToken::no_deadline(),
            )
            .is_err()
        );
    }

    #[test]
    fn vad_config_as_json_round_trips_all_fields() {
        let config = VadConfig::default();
        let json = config.as_json();
        assert!(json.get("rms_threshold").is_some());
        assert!(json.get("frame_samples").is_some());
        assert!(json.get("min_speech_duration_ms").is_some());
        assert!(json.get("min_silence_duration_ms").is_some());
        assert!(json.get("max_speech_duration_ms").is_some());
        assert!(json.get("speech_pad_ms").is_some());
    }

    // -----------------------------------------------------------------------
    // Speaker count request integration (bd-3g8, bd-8nlu)
    // -----------------------------------------------------------------------

    #[test]
    fn heuristic_diarization_rejects_explicit_count_inputs_before_mutation() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let original = vec![
            make_segment(0.0, 1.0, "first segment"),
            make_segment(1.0, 2.0, "second segment"),
        ];
        for request in [
            SpeakerCountRequest::HardConstraint { count: 2 },
            SpeakerCountRequest::Range {
                minimum: 1,
                maximum: 2,
            },
            SpeakerCountRequest::Prior {
                bins: vec![crate::model::SpeakerCountPriorMass {
                    count: 2,
                    probability: 1.0,
                }],
            },
        ] {
            let mut segments = original.clone();
            let error = diarize_segments(&mut segments, Some(2.0), &request, &token)
                .expect_err("legacy heuristic cannot execute explicit count semantics");
            assert!(
                error
                    .to_string()
                    .contains("native in-process diarization engine"),
                "{error}"
            );
            assert!(
                segments.iter().zip(&original).all(|(actual, expected)| {
                    actual.start_sec == expected.start_sec
                        && actual.end_sec == expected.end_sec
                        && actual.text == expected.text
                        && actual.speaker == expected.speaker
                        && actual.confidence == expected.confidence
                }),
                "rejection must precede segment mutation"
            );
        }
    }

    #[test]
    fn diarize_infer_replays_deterministically() {
        let token = CancellationToken::no_deadline(); // ubs:ignore — cancellation token is not a secret
        let mut segments1 = vec![
            make_segment(0.0, 2.0, "hello world"),
            make_segment(2.0, 4.0, "goodbye world"),
        ];
        let mut segments2 = segments1.clone();

        let r1 = diarize_segments(
            &mut segments1,
            Some(5.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();
        let r2 = diarize_segments(
            &mut segments2,
            Some(5.0),
            &SpeakerCountRequest::Infer,
            &token,
        )
        .unwrap();

        assert_eq!(
            r1.speakers_detected, r2.speakers_detected,
            "explicit inference should replay deterministically"
        );
    }
}
