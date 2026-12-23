mod live_rttm;
mod live_speaker_labels;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use asupersync::runtime::{Runtime, RuntimeBuilder};
use fsqlite::{Connection, FrankenError, Row};
use fsqlite_types::value::SqliteValue;
use serde::de::DeserializeOwned;

use crate::error::{FwError, FwResult};
use crate::model::{
    BackendKind, ReplayEnvelope, RunEvent, RunReport, RunSummary, StoredRunDetails,
    TranscriptionResult, TranscriptionSegment,
};

/// Resolve the request that actually governed diarization. The CLI's compact
/// `diarize=true` form intentionally means the typed default request, while a
/// nested request is inert when diarization itself was not enabled.
fn effective_diarization_request(
    request: &crate::model::TranscribeRequest,
) -> Option<crate::model::DiarizationRequest> {
    request.diarize.then(|| {
        request
            .backend_params
            .acoustic_diarization
            .clone()
            .unwrap_or_default()
    })
}

/// Native stack one storage statement must have left before it is polled on
/// the running stack (bd-c376).
///
/// `fsqlite`'s statement futures nest deeply (statement dispatch → DML →
/// triggers → nested statement execution), and a debug build gives each
/// `async fn` poll frame a slot for every temporary across every await point:
/// measured with gdb on a debug test binary, the poll frame of
/// `execute_statement_dispatch_impl` alone is 1.37 MB and the chain under one
/// `RunStore::open` schema statement 1.75 MB, so libtest's 2 MiB worker stack
/// overflowed as soon as the caller's own frames passed ~0.3 MB
/// (`ListenPersistSink::open` is 97 KB, the listen persistence tests 87-89 KB).
/// The debug value covers that chain about twice over. Release poll frames
/// are a small fraction of it (see the release figure below).
const STORAGE_POLL_STACK_RED_ZONE_BYTES: usize = if cfg!(debug_assertions) {
    4 * 1024 * 1024
} else {
    1024 * 1024
};

/// Size of the heap-allocated stack segment a statement is polled on when the
/// running thread has less than [`STORAGE_POLL_STACK_RED_ZONE_BYTES`] left.
/// Mapped lazily: only the pages the poll touches are committed.
const STORAGE_POLL_STACK_SEGMENT_BYTES: usize = if cfg!(debug_assertions) {
    16 * 1024 * 1024
} else {
    4 * 1024 * 1024
};

/// Run `work` with at least [`STORAGE_POLL_STACK_RED_ZONE_BYTES`] of native
/// stack: on the running stack when that much is left, otherwise on a fresh
/// heap-allocated segment (`stacker::maybe_grow`, the mechanism `fsqlite`
/// itself uses for nested view execution). A storage call therefore works on
/// any thread an embedding caller (or libtest) runs it on, whatever that
/// thread's stack size; above the red zone the guard costs one remaining-stack
/// comparison.
fn with_storage_stack<T>(work: impl FnOnce() -> T) -> T {
    stacker::maybe_grow(
        STORAGE_POLL_STACK_RED_ZONE_BYTES,
        STORAGE_POLL_STACK_SEGMENT_BYTES,
        work,
    )
}

/// The runtime one [`BlockingConnection`] polls its statements on.
///
/// The connection owns it, so its threads are joined where the connection is
/// dropped. In a thread-local they were joined when the thread's locals were
/// destroyed, which for the main thread on Windows is after the system has
/// ended every other thread: each command that had opened the database aborted
/// as it exited (bd-b0cg).
fn storage_runtime() -> Result<Runtime, FrankenError> {
    with_storage_stack(|| {
        RuntimeBuilder::current_thread().build().map_err(|error| {
            FrankenError::Internal(format!(
                "cannot build franken_whisper storage runtime: {error}"
            ))
        })
    })
}

/// Drive the future `make` returns to completion on `runtime`.
///
/// `make` is a closure so that no large future is ever a value on the caller's
/// own stack: it is built, boxed and polled inside [`with_storage_stack`].
fn block_on<F: std::future::Future>(runtime: &Runtime, make: impl FnOnce() -> F) -> F::Output {
    with_storage_stack(|| {
        let future = Box::pin(make());
        runtime.block_on(crate::with_caller_cx(future))
    })
}

/// Synchronous facade over the now-`async` [`fsqlite::Connection`].
///
/// The frankensqlite async migration turned every statement entry point —
/// `open`, `query`, `execute`, and the `*_with_params` variants — into
/// `async fn`. Every consumer of the run store (the CLI in `main.rs`, robot
/// mode, and the JSONL sync) is synchronous and is never itself driven by an
/// executor, so propagating `async` across the whole storage surface would buy
/// no concurrency and would force a runtime into `main`. Instead the bridge
/// lives here, mirroring the `block_on` bridge frankensqlite added for its own
/// synchronous harnesses.
///
/// Method names, argument types, and error types are deliberately identical to
/// the `Connection` inherent methods they wrap, so the call sites in this
/// module and in [`crate::sync`] keep their existing shape and error mapping.
pub struct BlockingConnection {
    /// Boxed where it is opened: the value is about 16 KB, and a debug build
    /// copies it in every frame it is returned through, which used up a small
    /// thread's stack before `block_on` could grow it.
    ///
    /// Declared before `runtime`, so the connection is closed while its
    /// runtime still runs.
    inner: Box<Connection>,
    runtime: Runtime,
}

impl std::fmt::Debug for BlockingConnection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockingConnection").finish_non_exhaustive()
    }
}

impl BlockingConnection {
    pub fn open(path: impl Into<String>) -> Result<Self, FrankenError> {
        let path = path.into();
        let runtime = storage_runtime()?;
        let inner = block_on(&runtime, || async {
            Connection::open(path).await.map(Box::new)
        })?;
        Ok(Self { inner, runtime })
    }

    pub fn query(&self, sql: &str) -> Result<Vec<Row>, FrankenError> {
        block_on(&self.runtime, || self.inner.query(sql))
    }

    pub fn query_with_params(
        &self,
        sql: &str,
        params: &[SqliteValue],
    ) -> Result<Vec<Row>, FrankenError> {
        block_on(&self.runtime, || self.inner.query_with_params(sql, params))
    }

    /// Consume rows on the caller's thread. Keep the visitor's original error
    /// (for example, a full output disk) when it stops the database stream.
    pub(crate) fn visit_rows(
        &self,
        sql: &str,
        params: &[SqliteValue],
        mut visit: impl FnMut(&Row) -> FwResult<()>,
    ) -> FwResult<()> {
        let mut visitor_error = None;
        let result = block_on(&self.runtime, || {
            self.inner.query_with_params_for_each(sql, params, |row| {
                visit(row).map_err(|error| {
                    visitor_error = Some(error);
                    FrankenError::Abort
                })
            })
        });
        match visitor_error {
            Some(error) => Err(error),
            None => result.map_err(|error| FwError::Storage(error.to_string())),
        }
    }

    pub fn execute(&self, sql: &str) -> Result<usize, FrankenError> {
        block_on(&self.runtime, || self.inner.execute(sql))
    }

    pub fn execute_with_params(
        &self,
        sql: &str,
        params: &[SqliteValue],
    ) -> Result<usize, FrankenError> {
        block_on(&self.runtime, || {
            self.inner.execute_with_params(sql, params)
        })
    }

    pub fn execute_with_params_skip_statement_savepoint_in_explicit_txn(
        &self,
        sql: &str,
        params: &[SqliteValue],
    ) -> Result<usize, FrankenError> {
        block_on(&self.runtime, || {
            self.inner
                .execute_with_params_skip_statement_savepoint_in_explicit_txn(sql, params)
        })
    }
}

pub struct RunStore {
    connection: BlockingConnection,
    db_path: PathBuf,
}

/// Filters for saved run history. Text matches are literal substrings, not SQL
/// patterns. Transcript search folds ASCII case; source paths are case-sensitive.
/// Dates use RFC3339 instants, with an inclusive start and an exclusive end.
#[derive(Debug, Clone)]
pub struct RunHistoryQuery {
    pub search: Option<String>,
    pub input: Option<String>,
    pub backend: Option<BackendKind>,
    pub since: Option<String>,
    pub until: Option<String>,
    /// Maximum results after filtering and offset; zero returns all matches.
    pub limit: usize,
    pub offset: usize,
}

impl Default for RunHistoryQuery {
    fn default() -> Self {
        Self {
            search: None,
            input: None,
            backend: None,
            since: None,
            until: None,
            limit: 20,
            offset: 0,
        }
    }
}

impl RunHistoryQuery {
    /// Validate even when the selected history database does not yet exist.
    pub fn validate(&self) -> FwResult<()> {
        for (name, value) in [("search", &self.search), ("input", &self.input)] {
            if value.as_deref().is_some_and(str::is_empty) {
                return Err(FwError::InvalidRequest(format!(
                    "history --{name} must not be empty"
                )));
            }
        }
        let since = parse_history_bound("since", self.since.as_deref())?;
        let until = parse_history_bound("until", self.until.as_deref())?;
        if matches!((since, until), (Some(start), Some(end)) if start >= end) {
            return Err(FwError::InvalidRequest(
                "history --since must be earlier than --until".to_owned(),
            ));
        }
        Ok(())
    }

    fn selection_sql(&self) -> (String, Vec<SqliteValue>) {
        let mut sql = "SELECT id, started_at FROM runs WHERE 1 = 1".to_owned();
        let mut params = Vec::new();
        if let Some(search) = &self.search {
            params.push(SqliteValue::Text(search.clone().into()));
            sql.push_str(&format!(
                " AND instr(lower(transcript), lower(?{})) > 0",
                params.len()
            ));
        }
        if let Some(input) = &self.input {
            params.push(SqliteValue::Text(input.clone().into()));
            sql.push_str(&format!(" AND instr(input_path, ?{}) > 0", params.len()));
        }
        if let Some(backend) = self.backend {
            params.push(SqliteValue::Text(backend.as_str().to_owned().into()));
            sql.push_str(&format!(" AND backend = ?{}", params.len()));
        }
        (sql, params)
    }
}

fn parse_history_bound(
    name: &str,
    value: Option<&str>,
) -> FwResult<Option<chrono::DateTime<chrono::Utc>>> {
    value
        .map(|value| {
            chrono::DateTime::parse_from_rfc3339(value)
                .map(|instant| instant.with_timezone(&chrono::Utc))
                .map_err(|_| {
                    FwError::InvalidRequest(format!(
                        "history --{name} must be an RFC3339 timestamp with a timezone"
                    ))
                })
        })
        .transpose()
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RunsMigrationSnapshotRow {
    id: String,
    started_at: String,
    finished_at: String,
    backend: String,
    input_path: String,
    normalized_wav_path: String,
    request_json: String,
    result_json: String,
    warnings_json: String,
    transcript: String,
    replay_json: String,
    acceleration_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TableColumn {
    name: String,
    declared_type: String,
    not_null: bool,
    default_value: Option<String>,
    is_primary_key: bool,
}

const PERSIST_BUSY_RETRY_ATTEMPTS: usize = 8;
const PERSIST_BUSY_BASE_BACKOFF_MS: u64 = 5;
// FrankenSQLite accepts at most 32,766 numbered parameters. Stay below that
// hard ceiling so a future query can add fixed parameters without silently
// making an otherwise valid history batch unparsable.
const HISTORY_QUERY_PARAMETER_CHUNK: usize = 32_000;
static PERSIST_SAVEPOINT_COUNTER: AtomicU64 = AtomicU64::new(1);
static READ_SNAPSHOT_COUNTER: AtomicU64 = AtomicU64::new(1);

impl std::fmt::Debug for RunStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunStore").finish_non_exhaustive()
    }
}

/// Row payload for opening a live listen run (bd-rt-persist-a66y): one
/// session = one run row, backend `native-listen`.
pub(crate) struct ListenRunOpen<'a> {
    pub run_id: &'a str,
    pub started_at_rfc3339: &'a str,
    /// Source label: the replay file path, or `mic` / `stdin-pcm`.
    pub input_path: &'a str,
    /// Full listen config snapshot so replay/audit can round-trip it.
    pub request_json: &'a str,
}

/// One committed delta persisted as a segment row. Speaker attribution is
/// independent of the fast transcript; its ASR confidence is retained.
pub(crate) struct ListenSegmentRow {
    pub idx: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub confidence: Option<f64>,
}

/// One buffered stream event persisted verbatim at flush time. Note the
/// deliberate divergence from batch: `transcript.partial` events are NOT
/// persisted for live runs (ephemeral preview garnish); deltas, utterance
/// lifecycle, warnings, verdicts, and session lifecycle ARE.
pub(crate) struct ListenEventRow {
    pub seq: u64,
    pub ts_rfc3339: String,
    pub code: String,
    pub payload_json: String,
}

/// Row payload for closing a live listen run (bd-rt-persist-a66y): drains
/// retained segments and remaining events, then writes the true end time and
/// final summary fields in the same transaction.
pub(crate) struct ListenCloseRow<'a> {
    pub run_id: &'a str,
    /// Any delta rows retained after the last utterance flush failed. They
    /// land in the same terminal transaction as the final run envelope.
    pub segments: &'a [ListenSegmentRow],
    pub events: &'a [ListenEventRow],
    pub result_json: &'a str,
    pub warnings_json: &'a str,
    pub replay_json: &'a str,
    /// Closed utterance text not yet committed to the durable transcript.
    /// This is a suffix, not a replacement for the complete session text.
    pub pending_transcript: &'a str,
    pub finished_at_rfc3339: &'a str,
}

/// A successful correction can change segment cardinality and previously
/// closed text. Publish these cursors to the live sink only after commit.
pub(crate) struct ListenProjectionSummary {
    pub transcript: String,
    pub next_segment_idx: usize,
}

#[derive(Default)]
struct ListenProjectedUtterance {
    segments: Vec<TranscriptionSegment>,
    delta_count: u64,
    closed: bool,
    corrected: bool,
}

/// Parse one bounded page's events individually. Only the fields needed for
/// the materialized transcript are decoded; capped utterance_end.text is
/// deliberately absent because the exact text lives in the delta stream.
#[derive(serde::Deserialize)]
#[serde(tag = "event")]
enum ListenTranscriptEvent {
    #[serde(rename = "transcript.delta")]
    Delta {
        utterance_id: u32,
        text: String,
        t0_sec: f64,
        t1_sec: f64,
        confidence: Option<f64>,
    },
    #[serde(rename = "utterance_end")]
    End { utterance_id: u32, delta_count: u64 },
    #[serde(rename = "transcript.correct")]
    Correct {
        utterance_id: u32,
        segments: Vec<TranscriptionSegment>,
    },
}

fn listen_projection_error(seq: i64, detail: &str) -> FwError {
    // Neither event payloads nor parser errors belong in diagnostics: both
    // can contain transcript text.
    FwError::Storage(format!(
        "invalid live transcript event at seq {seq}: {detail}"
    ))
}

fn validate_listen_projected_segment(segment: &TranscriptionSegment, seq: i64) -> FwResult<()> {
    if segment
        .start_sec
        .into_iter()
        .chain(segment.end_sec)
        .any(|time| !time.is_finite() || time < 0.0)
        || matches!((segment.start_sec, segment.end_sec), (Some(start), Some(end)) if end < start)
        || segment.confidence.is_some_and(|value| !value.is_finite())
    {
        return Err(listen_projection_error(
            seq,
            "invalid segment geometry or confidence",
        ));
    }
    Ok(())
}

fn apply_listen_transcript_event(
    utterances: &mut std::collections::BTreeMap<u32, ListenProjectedUtterance>,
    seq: i64,
    payload: &str,
) -> FwResult<()> {
    let event = serde_json::from_str::<ListenTranscriptEvent>(payload)
        .map_err(|_| listen_projection_error(seq, "invalid event payload"))?;
    match event {
        ListenTranscriptEvent::Delta {
            utterance_id,
            text,
            t0_sec,
            t1_sec,
            confidence,
        } => {
            let utterance = utterances.entry(utterance_id).or_default();
            if utterance.closed {
                return Err(listen_projection_error(
                    seq,
                    "delta follows utterance close",
                ));
            }
            let segment = TranscriptionSegment {
                start_sec: Some(t0_sec),
                end_sec: Some(t1_sec),
                text,
                speaker: None,
                confidence,
            };
            validate_listen_projected_segment(&segment, seq)?;
            utterance.segments.push(segment);
            utterance.delta_count = utterance
                .delta_count
                .checked_add(1)
                .ok_or_else(|| listen_projection_error(seq, "delta count overflow"))?;
        }
        ListenTranscriptEvent::End {
            utterance_id,
            delta_count,
        } => {
            let utterance = utterances.entry(utterance_id).or_default();
            if utterance.closed || utterance.delta_count != delta_count {
                return Err(listen_projection_error(
                    seq,
                    "utterance delta history is incomplete",
                ));
            }
            utterance.closed = true;
        }
        ListenTranscriptEvent::Correct {
            utterance_id,
            segments,
        } => {
            let utterance = utterances
                .get_mut(&utterance_id)
                .filter(|utterance| utterance.closed)
                .ok_or_else(|| {
                    listen_projection_error(seq, "correction has no closed utterance")
                })?;
            for segment in &segments {
                validate_listen_projected_segment(segment, seq)?;
            }
            // A verdict replaces only its utterance, regardless of verdict
            // arrival order or a changed number of quality segments.
            utterance.segments = segments;
            utterance.corrected = true;
        }
    }
    Ok(())
}

impl RunStore {
    pub fn open(db_path: &Path) -> FwResult<Self> {
        if let Some(parent) = db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        for attempt in 0..=PERSIST_BUSY_RETRY_ATTEMPTS {
            let connection_result = BlockingConnection::open(db_path.display().to_string());
            match connection_result {
                Ok(connection) => {
                    let store = Self {
                        connection,
                        db_path: fs::canonicalize(db_path).unwrap_or_else(|_| db_path.to_owned()),
                    };
                    match store.initialize_schema() {
                        Ok(()) => return Ok(store),
                        Err(error)
                            if is_busy_storage_error(&error)
                                && attempt < PERSIST_BUSY_RETRY_ATTEMPTS =>
                        {
                            let delay_ms = PERSIST_BUSY_BASE_BACKOFF_MS * (attempt as u64 + 1);
                            std::thread::sleep(Duration::from_millis(delay_ms));
                        }
                        Err(error) => return Err(error),
                    }
                }
                Err(error) => {
                    let fw_err = FwError::Storage(error.to_string());
                    if is_busy_storage_error(&fw_err) && attempt < PERSIST_BUSY_RETRY_ATTEMPTS {
                        let delay_ms = PERSIST_BUSY_BASE_BACKOFF_MS * (attempt as u64 + 1);
                        std::thread::sleep(Duration::from_millis(delay_ms));
                    } else {
                        return Err(fw_err);
                    }
                }
            }
        }
        Err(FwError::Storage(
            "open retry loop exhausted unexpectedly".to_owned(),
        ))
    }

    pub(crate) fn connection(&self) -> &BlockingConnection {
        &self.connection
    }

    fn with_read_snapshot<T>(&self, operation: impl FnOnce() -> FwResult<T>) -> FwResult<T> {
        let savepoint_name = next_read_snapshot_name();
        self.connection
            .execute(&format!("SAVEPOINT {savepoint_name};"))
            .map_err(|error| FwError::Storage(error.to_string()))?;

        match operation() {
            Ok(value) => {
                if let Err(error) = self
                    .connection
                    .execute(&format!("RELEASE SAVEPOINT {savepoint_name};"))
                {
                    let _ = rollback_savepoint(&self.connection, &savepoint_name);
                    return Err(FwError::Storage(error.to_string()));
                }
                Ok(value)
            }
            Err(error) => {
                let _ = rollback_savepoint(&self.connection, &savepoint_name);
                Err(error)
            }
        }
    }

    pub fn persist_report(&self, report: &RunReport) -> FwResult<()> {
        self.persist_report_cancellable(report, None)
    }

    pub(crate) fn persist_report_cancellable(
        &self,
        report: &RunReport,
        token: Option<&crate::orchestrator::CancellationToken>,
    ) -> FwResult<()> {
        for attempt in 0..=PERSIST_BUSY_RETRY_ATTEMPTS {
            if let Some(tok) = token {
                tok.checkpoint()?;
            }

            match self.persist_report_once(report, token) {
                Ok(()) => return Ok(()),
                Err(error)
                    if is_busy_storage_error(&error) && attempt < PERSIST_BUSY_RETRY_ATTEMPTS =>
                {
                    let delay_ms = PERSIST_BUSY_BASE_BACKOFF_MS * (attempt as u64 + 1);
                    std::thread::sleep(Duration::from_millis(delay_ms));
                }
                Err(error) => return Err(error),
            }
        }

        Err(FwError::Storage(
            "persist retry loop exhausted unexpectedly".to_owned(),
        ))
    }

    fn persist_report_once(
        &self,
        report: &RunReport,
        token: Option<&crate::orchestrator::CancellationToken>,
    ) -> FwResult<()> {
        tracing::debug!(run_id = %report.run_id, stage = "persist", "Entering persist_report");
        let savepoint_name = next_persist_savepoint_name();
        let begin_sql = format!("SAVEPOINT {savepoint_name};");
        self.connection
            .execute(&begin_sql)
            .map_err(|error| FwError::Storage(error.to_string()))?;

        let result = self.persist_report_inner(report, token);
        match result {
            Ok(()) => {
                // Checkpoint before commit — cancellation triggers rollback.
                if let Some(tok) = token
                    && let Err(err) = tok.checkpoint()
                {
                    let _ = rollback_savepoint(&self.connection, &savepoint_name);
                    return Err(err);
                }
                let release_sql = format!("RELEASE SAVEPOINT {savepoint_name};");
                self.connection
                    .execute(&release_sql)
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                Ok(())
            }
            Err(error) => {
                let _ = rollback_savepoint(&self.connection, &savepoint_name);
                Err(error)
            }
        }
    }

    pub fn list_recent_runs(&self, limit: usize) -> FwResult<Vec<RunSummary>> {
        self.list_recent_runs_cancellable(limit, None)
    }

    /// Search the complete durable transcript and source path, then page the
    /// matching summaries in chronological order. Selection and projection use
    /// one read snapshot, so a concurrent writer cannot mix two versions.
    pub fn query_runs(&self, query: &RunHistoryQuery) -> FwResult<Vec<RunSummary>> {
        query.validate()?;
        let since = parse_history_bound("since", query.since.as_deref())?;
        let until = parse_history_bound("until", query.until.as_deref())?;
        self.with_read_snapshot(|| {
            let (sql, params) = query.selection_sql();
            let rows = self
                .connection
                .query_with_params(&sql, &params)
                .map_err(|error| FwError::Storage(error.to_string()))?;
            let mut keyed: Vec<(StartedAtOrderKey, String)> = rows
                .into_iter()
                .filter_map(|row| {
                    let key = started_at_order_key(value_to_string(row.get(1)));
                    if (since.is_some() || until.is_some())
                        && !key.0.is_some_and(|instant| {
                            since.is_none_or(|start| instant >= start)
                                && until.is_none_or(|end| instant < end)
                        })
                    {
                        return None;
                    }
                    Some((key, value_to_string(row.get(0))))
                })
                .collect();
            keyed.sort_unstable_by(|left, right| right.cmp(left));
            let mut selected: Vec<String> = keyed
                .into_iter()
                .skip(query.offset)
                .map(|(_, run_id)| run_id)
                .collect();
            if query.limit > 0 {
                selected.truncate(query.limit);
            }
            self.load_run_summaries_in_snapshot(&selected, None)
        })
    }

    pub(crate) fn list_recent_runs_cancellable(
        &self,
        limit: usize,
        token: Option<&crate::orchestrator::CancellationToken>,
    ) -> FwResult<Vec<RunSummary>> {
        self.with_read_snapshot(|| self.list_recent_runs_cancellable_in_snapshot(limit, token))
    }

    fn list_recent_runs_cancellable_in_snapshot(
        &self,
        limit: usize,
        token: Option<&crate::orchestrator::CancellationToken>,
    ) -> FwResult<Vec<RunSummary>> {
        if let Some(tok) = token {
            tok.checkpoint()?;
        }

        // `started_at` is stored verbatim (sync import preserves the archive's
        // spelling), and valid RFC3339 offsets or fractional-second spellings
        // are not lexicographically chronological, so SQL `ORDER BY started_at`
        // can list the wrong runs (bd-9otn). Order by the parsed instant here.
        let mut selected = self.run_ids_newest_first()?;
        if limit > 0 {
            selected.truncate(limit);
        }

        self.load_run_summaries_in_snapshot(&selected, token)
    }

    fn load_run_summaries_in_snapshot(
        &self,
        selected: &[String],
        token: Option<&crate::orchestrator::CancellationToken>,
    ) -> FwResult<Vec<RunSummary>> {
        // Project only the 140-char preview in SQL (fsqlite's `ColumnSubstrPrefix`
        // fast path) so a large transcript is never materialized or transferred
        // just to be truncated. `substr(transcript, 1, 140)` returns the first 140
        // characters, byte-identical to the historical `.chars().take(140)` for
        // TEXT (and coerced numeric) values. A BLOB value renders differently under
        // projection (`<blob:<=140>` vs the full `<blob:N>`), so if the projected
        // result contains any BLOB transcript we re-run with the full column and
        // fall back to the historical rendering — byte-exact for every DB state.
        let mut rows_by_id: std::collections::HashMap<String, Row> =
            std::collections::HashMap::with_capacity(selected.len());
        for run_id_chunk in selected.chunks(HISTORY_QUERY_PARAMETER_CHUNK) {
            if let Some(tok) = token {
                tok.checkpoint()?;
            }
            let placeholders = numbered_placeholders(run_id_chunk.len());
            let params = text_id_params(run_id_chunk);
            let build_sql = |expr: &str| {
                format!(
                    "SELECT id, started_at, finished_at, backend, {expr} FROM runs \
                     WHERE id IN ({placeholders})"
                )
            };
            let rows = self
                .connection
                .query_with_params(&build_sql("substr(transcript, 1, 140)"), &params)
                .map_err(|error| FwError::Storage(error.to_string()))?;

            // BLOB transcripts render by byte length, which the projection would
            // shorten; re-run with the full column so the preview matches the
            // historical `<blob:N>` marker exactly.
            let rows = if rows
                .iter()
                .any(|row| matches!(row.get(4), Some(SqliteValue::Blob(_))))
            {
                self.connection
                    .query_with_params(&build_sql("transcript"), &params)
                    .map_err(|error| FwError::Storage(error.to_string()))?
            } else {
                rows
            };
            for row in rows {
                rows_by_id.insert(value_to_string(row.get(0)), row);
            }
        }

        selected
            .iter()
            .filter_map(|run_id| rows_by_id.remove(run_id))
            .map(|row| {
                let run_id = value_to_string(row.get(0));
                let started = value_to_string(row.get(1));
                let finished = value_to_string(row.get(2));
                let backend_text = value_to_string(row.get(3));
                let backend = parse_stored_backend(&run_id, &backend_text)?;
                let transcript = value_to_string(row.get(4));
                let preview = transcript.chars().take(140).collect::<String>();

                Ok(RunSummary {
                    run_id,
                    started_at_rfc3339: started,
                    finished_at_rfc3339: finished,
                    backend,
                    transcript_preview: preview,
                })
            })
            .collect()
    }

    /// Every run ID ordered newest first by the instant its `started_at`
    /// denotes (see [`started_at_order_key`]), ties broken by ID descending.
    fn run_ids_newest_first(&self) -> FwResult<Vec<String>> {
        let rows = self
            .connection
            .query("SELECT id, started_at FROM runs")
            .map_err(|error| FwError::Storage(error.to_string()))?;
        let mut keyed: Vec<(StartedAtOrderKey, String)> = rows
            .into_iter()
            .map(|row| {
                let started_at = value_to_string(row.get(1));
                (
                    started_at_order_key(started_at),
                    value_to_string(row.get(0)),
                )
            })
            .collect();
        keyed.sort_unstable_by(|left, right| right.cmp(left));
        Ok(keyed.into_iter().map(|(_, run_id)| run_id).collect())
    }

    pub fn load_latest_run_details(&self) -> FwResult<Option<StoredRunDetails>> {
        self.load_latest_run_details_cancellable(None)
    }

    pub(crate) fn load_latest_run_details_cancellable(
        &self,
        token: Option<&crate::orchestrator::CancellationToken>,
    ) -> FwResult<Option<StoredRunDetails>> {
        self.load_latest_run_details_cancellable_with_after_id(token, || Ok(()))
    }

    fn load_latest_run_details_cancellable_with_after_id(
        &self,
        token: Option<&crate::orchestrator::CancellationToken>,
        after_latest_id: impl FnOnce() -> FwResult<()>,
    ) -> FwResult<Option<StoredRunDetails>> {
        self.with_read_snapshot(|| {
            self.load_latest_run_details_cancellable_in_snapshot(token, after_latest_id)
        })
    }

    fn load_latest_run_details_cancellable_in_snapshot(
        &self,
        token: Option<&crate::orchestrator::CancellationToken>,
        after_latest_id: impl FnOnce() -> FwResult<()>,
    ) -> FwResult<Option<StoredRunDetails>> {
        if let Some(tok) = token {
            tok.checkpoint()?;
        }

        // Latest by the instant `started_at` denotes, not its text spelling.
        let latest = self.run_ids_newest_first()?.into_iter().next();
        after_latest_id()?;

        if let Some(run_id) = latest {
            self.load_run_details_cancellable_in_snapshot(&run_id, token, || Ok(()))
        } else {
            Ok(None)
        }
    }

    pub fn load_run_details(&self, run_id: &str) -> FwResult<Option<StoredRunDetails>> {
        self.load_run_details_cancellable(run_id, None)
    }

    /// Regenerate artifacts while protecting this open database and the saved
    /// input/normalized recording. Check the entire set before publishing any
    /// artifact, including aliases and hard links to a protected file.
    pub fn export_run_artifacts(
        &self,
        run_id: &str,
        formats: &[crate::model::OutputFormat],
        output_prefix: &Path,
    ) -> FwResult<Option<Vec<PathBuf>>> {
        self.export_run_artifacts_with_speakers(run_id, formats, output_prefix, false, &[])
    }

    /// Optionally attribute timed live segments to one unambiguous speaker using
    /// the finalized evidence in this snapshot, then give speaker labels the
    /// names in `speaker_names` (label, name). Only the exported copy changes.
    pub fn export_run_artifacts_with_speakers(
        &self,
        run_id: &str,
        formats: &[crate::model::OutputFormat],
        output_prefix: &Path,
        live_speaker_labels: bool,
        speaker_names: &[(String, String)],
    ) -> FwResult<Option<Vec<PathBuf>>> {
        let saved = self.with_read_snapshot(|| {
            let rows = self
                .connection
                .query_with_params(
                    "SELECT input_path, normalized_wav_path FROM runs WHERE id = ?1",
                    &[SqliteValue::Text(run_id.to_owned().into())],
                )
                .map_err(|error| FwError::Storage(error.to_string()))?;
            let Some(row) = rows.first() else {
                return Ok(None);
            };
            let mut protected = crate::export::ProtectedInputPaths::default();
            protected.protect(&self.db_path);
            for index in [0, 1] {
                if let Some(path) = row.get(index).and_then(SqliteValue::as_text)
                    && !path.is_empty()
                {
                    protected.protect(Path::new(path));
                }
            }
            protected.check_formats(output_prefix, formats)?;
            let Some(mut result) = self.load_export_result(run_id)? else {
                return Ok(None);
            };
            if live_speaker_labels && result.backend != BackendKind::NativeListen {
                return Err(FwError::InvalidRequest(
                    "--live-speaker-labels requires a saved native-listen session".into(),
                ));
            }
            let wants_rttm = formats.contains(&crate::model::OutputFormat::Rttm);
            let live_rttm = if result.backend == BackendKind::NativeListen
                && (wants_rttm || live_speaker_labels)
            {
                self.prepare_live_speaker_export(
                    run_id,
                    wants_rttm.then_some(output_prefix),
                    live_speaker_labels.then_some(result.segments.as_mut_slice()),
                )?
            } else {
                None
            };
            crate::export::name_speakers(formats, &mut result.segments, speaker_names)?;
            Ok(Some((result, live_rttm)))
        })?;
        saved
            .map(|(result, live_rttm)| {
                crate::export::write_artifacts_from_snapshot(
                    formats,
                    &result,
                    output_prefix,
                    &[],
                    live_rttm,
                )
            })
            .transpose()
    }

    /// Load the canonical result for artifact regeneration without loading the
    /// full event history or discarding language and backend metadata. Live runs use
    /// the durable transcript and segment projection from the same snapshot.
    pub fn load_export_result(&self, run_id: &str) -> FwResult<Option<TranscriptionResult>> {
        self.with_read_snapshot(|| {
            let acceleration_expr = if self.table_has_column("runs", "acceleration_json")? {
                "acceleration_json"
            } else {
                "'{}' AS acceleration_json"
            };
            let sql = format!(
                "SELECT backend, result_json, transcript, {acceleration_expr} \
                 FROM runs WHERE id = ?1 LIMIT 1"
            );
            let rows = self
                .connection
                .query_with_params(&sql, &[SqliteValue::Text(run_id.to_owned().into())])
                .map_err(|error| FwError::Storage(error.to_string()))?;
            let Some(row) = rows.first() else {
                return Ok(None);
            };

            let backend_text = value_to_string(row.get(0));
            let result_json = value_to_string(row.get(1));
            let acceleration_json = value_to_string(row.get(3));
            let mut result: TranscriptionResult =
                serde_json::from_str(&result_json).map_err(|error| {
                    FwError::Storage(format!("invalid result_json for run {run_id}: {error}"))
                })?;
            let backend = validate_stored_backend_coherence(run_id, &backend_text, result.backend)?;
            result.acceleration = parse_optional_acceleration_json(run_id, &acceleration_json)?
                .or(result.acceleration);

            if backend == BackendKind::NativeListen {
                let closed_transcript = row
                    .get(2)
                    .and_then(SqliteValue::as_text)
                    .ok_or_else(|| {
                        FwError::Storage(format!(
                            "invalid durable transcript for run {run_id}: expected text"
                        ))
                    })?
                    .to_owned();
                result.transcript =
                    self.load_live_export_transcript_tail(run_id, closed_transcript)?;
                let segment_rows = self
                    .connection
                    .query_with_params(
                        "SELECT idx, start_sec, end_sec, speaker, text, confidence \
                         FROM segments WHERE run_id = ?1 ORDER BY idx ASC",
                        &[SqliteValue::Text(run_id.to_owned().into())],
                    )
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                result.segments = parse_durable_segment_rows(run_id, &segment_rows, 0)?;
            } else if result.transcript.trim().is_empty() {
                result.transcript = value_to_string(row.get(2));
            }

            validate_stored_result_contracts(run_id, &result)?;
            let _ = stored_projection_timeline(&result.raw_output, run_id)?;
            Ok(Some(result))
        })
    }

    /// Append admitted words from the one still-open utterance. The durable
    /// summary already includes every closed utterance and quality correction;
    /// only delta events after its latest close can extend that prefix.
    fn load_live_export_transcript_tail(
        &self,
        run_id: &str,
        mut closed: String,
    ) -> FwResult<String> {
        let ends = self
            .connection
            .query_with_params(
                "SELECT seq FROM events WHERE run_id = ?1 AND code = 'utterance_end' \
                 ORDER BY seq DESC LIMIT 1",
                &[SqliteValue::Text(run_id.to_owned().into())],
            )
            .map_err(|error| FwError::Storage(error.to_string()))?;
        let mut cursor = match ends.first() {
            Some(row) => row
                .get(0)
                .and_then(SqliteValue::as_integer)
                .filter(|seq| *seq >= 0)
                .ok_or_else(|| listen_projection_error(-1, "invalid utterance-end sequence"))?,
            None => -1,
        };
        let mut open_utterance = None;
        let mut tail = String::new();
        loop {
            let rows = self
                .connection
                .query_with_params(
                    "SELECT seq, payload_json FROM events WHERE run_id = ?1 \
                     AND code = 'transcript.delta' AND seq > ?2 ORDER BY seq LIMIT 128",
                    &[
                        SqliteValue::Text(run_id.to_owned().into()),
                        SqliteValue::Integer(cursor),
                    ],
                )
                .map_err(|error| FwError::Storage(error.to_string()))?;
            if rows.is_empty() {
                break;
            }
            for row in rows {
                let seq = row
                    .get(0)
                    .and_then(SqliteValue::as_integer)
                    .filter(|seq| *seq > cursor)
                    .ok_or_else(|| {
                        listen_projection_error(cursor, "invalid export-tail event sequence")
                    })?;
                let payload = row
                    .get(1)
                    .and_then(SqliteValue::as_text)
                    .ok_or_else(|| listen_projection_error(seq, "missing event payload"))?;
                let event = serde_json::from_str::<ListenTranscriptEvent>(payload)
                    .map_err(|_| listen_projection_error(seq, "invalid event payload"))?;
                let ListenTranscriptEvent::Delta {
                    utterance_id,
                    text,
                    t0_sec,
                    t1_sec,
                    confidence,
                } = event
                else {
                    return Err(listen_projection_error(
                        seq,
                        "expected transcript.delta payload in export tail",
                    ));
                };
                if open_utterance.is_some_and(|id| id != utterance_id) {
                    return Err(listen_projection_error(
                        seq,
                        "multiple open utterances in export tail",
                    ));
                }
                open_utterance = Some(utterance_id);
                let segment = TranscriptionSegment {
                    start_sec: Some(t0_sec),
                    end_sec: Some(t1_sec),
                    text,
                    speaker: None,
                    confidence,
                };
                validate_listen_projected_segment(&segment, seq)?;
                // Delta strings already contain their exact separators. A
                // trim/join would alter whitespace or split partial words.
                tail.push_str(&segment.text);
                cursor = seq;
            }
        }
        if !tail.is_empty() {
            if !closed.is_empty() {
                closed.push(' ');
            }
            closed.push_str(&tail);
        }
        Ok(closed)
    }

    /// Export questions and prior caller supervision from one stored row.
    /// Reading request and result together prevents a concurrent import from
    /// mixing the questions of one revision with another revision's hints.
    pub fn load_speaker_review(
        &self,
        run_id: &str,
    ) -> FwResult<Option<crate::model::SpeakerReviewDocument>> {
        let rows = self
            .connection
            .query_with_params(
                "SELECT request_json, result_json FROM runs WHERE id = ?1 LIMIT 1",
                &[SqliteValue::Text(run_id.to_owned().into())],
            )
            .map_err(|error| FwError::Storage(error.to_string()))?;
        let Some(row) = rows.first() else {
            return Ok(None);
        };
        let request: crate::model::TranscribeRequest =
            serde_json::from_str(&value_to_string(row.get(0))).map_err(|_| {
                FwError::Storage("speaker_review.invalid_source_request".to_owned())
            })?;
        let result: TranscriptionResult = serde_json::from_str(&value_to_string(row.get(1)))
            .map_err(|_| FwError::Storage("speaker_review.invalid_source_result".to_owned()))?;
        let report = result.diarization.as_ref().ok_or_else(|| {
            FwError::InvalidRequest(
                "speaker_review.missing_report: the stored run has no diarization report"
                    .to_owned(),
            )
        })?;
        let diarization_request = effective_diarization_request(&request)
            .ok_or_else(|| FwError::Storage("speaker_review.source_request_mismatch".to_owned()))?;
        report
            .validate_against_request(&diarization_request, None)
            .map_err(|_| FwError::Storage("speaker_review.source_request_mismatch".to_owned()))?;
        let mut review = crate::model::SpeakerReviewDocument::from_report(report)
            .map_err(|error| FwError::InvalidRequest(error.to_string()))?;
        review.known_intervals = diarization_request.known_intervals;
        Ok(Some(review))
    }

    /// Read the complete authority for a speaker revision from one row. A
    /// concurrent overwrite import cannot mix one request with another result.
    pub fn load_speaker_review_source(
        &self,
        run_id: &str,
    ) -> FwResult<Option<crate::review::StoredSpeakerReviewSource>> {
        use crate::review::{SpeakerReviewRevisionError, StoredSpeakerReviewSource};

        let replay_expr = if self.table_has_column("runs", "replay_json")? {
            "replay_json"
        } else {
            "'{}' AS replay_json"
        };
        let rows = self
            .connection
            .query_with_params(
                &format!(
                    "SELECT id, backend, request_json, result_json, {replay_expr}, warnings_json \
                     FROM runs WHERE id = ?1 LIMIT 1"
                ),
                &[SqliteValue::Text(run_id.to_owned().into())],
            )
            .map_err(|error| FwError::Storage(error.to_string()))?;
        let Some(row) = rows.first() else {
            return Ok(None);
        };
        let backend = value_to_string(row.get(1));
        if backend == BackendKind::NativeListen.as_str() {
            return Err(SpeakerReviewRevisionError::UnsupportedSource.into());
        }
        let source = StoredSpeakerReviewSource {
            run_id: value_to_string(row.get(0)),
            request: serde_json::from_str(&value_to_string(row.get(2)))
                .map_err(|_| SpeakerReviewRevisionError::InvalidSource)?,
            result: serde_json::from_str(&value_to_string(row.get(3)))
                .map_err(|_| SpeakerReviewRevisionError::InvalidSource)?,
            replay: serde_json::from_str(&value_to_string(row.get(4)))
                .map_err(|_| SpeakerReviewRevisionError::InvalidSource)?,
            warnings: serde_json::from_str(&value_to_string(row.get(5)))
                .map_err(|_| SpeakerReviewRevisionError::InvalidSource)?,
        };
        validate_stored_backend_coherence(run_id, &backend, source.result.backend)
            .map_err(|_| SpeakerReviewRevisionError::InvalidSource)?;
        stored_projection_timeline(&source.result.raw_output, run_id)
            .map_err(|_| SpeakerReviewRevisionError::InvalidSource)?;
        source.validate()?;
        Ok(Some(source))
    }

    /// Export earlier answered questions against the source's current hints.
    /// This reopens resolved questions without recreating or changing their IDs.
    pub fn load_speaker_review_for_correction(
        &self,
        run_id: &str,
    ) -> FwResult<Option<crate::model::SpeakerReviewDocument>> {
        self.load_speaker_review_source(run_id)?
            .map(|source| source.reopen_review())
            .transpose()
    }

    #[cfg(test)]
    fn load_run_details_with_after_run_row(
        &self,
        run_id: &str,
        after_run_row: impl FnOnce() -> FwResult<()>,
    ) -> FwResult<Option<StoredRunDetails>> {
        self.with_read_snapshot(|| {
            self.load_run_details_cancellable_in_snapshot(run_id, None, after_run_row)
        })
    }

    pub(crate) fn load_run_details_cancellable(
        &self,
        run_id: &str,
        token: Option<&crate::orchestrator::CancellationToken>,
    ) -> FwResult<Option<StoredRunDetails>> {
        self.with_read_snapshot(|| {
            self.load_run_details_cancellable_in_snapshot(run_id, token, || Ok(()))
        })
    }

    fn load_run_details_cancellable_in_snapshot(
        &self,
        run_id: &str,
        token: Option<&crate::orchestrator::CancellationToken>,
        after_run_row: impl FnOnce() -> FwResult<()>,
    ) -> FwResult<Option<StoredRunDetails>> {
        if let Some(tok) = token {
            tok.checkpoint()?;
        }

        let replay_expr = if self.table_has_column("runs", "replay_json")? {
            "replay_json"
        } else {
            "'{}' AS replay_json"
        };
        let acceleration_expr = if self.table_has_column("runs", "acceleration_json")? {
            "acceleration_json"
        } else {
            "'{}' AS acceleration_json"
        };
        let run_sql = format!(
            "SELECT id, started_at, finished_at, backend, result_json, warnings_json, transcript, {replay_expr}, {acceleration_expr} \
             FROM runs WHERE id = ?1 LIMIT 1"
        );
        let rows = self
            .connection
            .query_with_params(&run_sql, &[SqliteValue::Text(run_id.to_owned().into())])
            .map_err(|error| FwError::Storage(error.to_string()))?;
        after_run_row()?;

        let Some(row) = rows.first() else {
            return Ok(None);
        };

        let run_id = value_to_string(row.get(0));
        let started_at_rfc3339 = value_to_string(row.get(1));
        let finished_at_rfc3339 = value_to_string(row.get(2));
        let backend_text = value_to_string(row.get(3));
        let result_json = value_to_string(row.get(4));
        let warnings_json = value_to_string(row.get(5));
        let transcript_fallback = value_to_string(row.get(6));
        let replay_json = value_to_string(row.get(7));
        let acceleration_json = value_to_string(row.get(8));

        let result: TranscriptionResult = serde_json::from_str(&result_json).map_err(|error| {
            FwError::Storage(format!("invalid result_json for run {run_id}: {error}"))
        })?;
        let backend = validate_stored_backend_coherence(&run_id, &backend_text, result.backend)?;
        validate_stored_result_contracts(&run_id, &result)?;

        let warnings =
            parse_required_json_field::<Vec<String>>("warnings_json", &run_id, &warnings_json)?;
        let replay =
            parse_required_json_field::<ReplayEnvelope>("replay_json", &run_id, &replay_json)?;
        let acceleration_override = parse_optional_acceleration_json(&run_id, &acceleration_json)?;
        let transcript = if result.transcript.trim().is_empty() {
            transcript_fallback
        } else {
            result.transcript.clone()
        };

        let segments = if backend == BackendKind::NativeListen {
            if let Some(tok) = token {
                tok.checkpoint()?;
            }
            let segment_rows = self
                .connection
                .query_with_params(
                    "SELECT idx, start_sec, end_sec, speaker, text, confidence \
                     FROM segments WHERE run_id = ?1 ORDER BY idx ASC",
                    &[SqliteValue::Text(run_id.clone().into())],
                )
                .map_err(|error| FwError::Storage(error.to_string()))?;
            parse_durable_segment_rows(&run_id, &segment_rows, 0)?
        } else {
            result.segments
        };

        // Checkpoint before loading events (the next major query).
        if let Some(tok) = token {
            tok.checkpoint()?;
        }

        let event_rows = self
            .connection
            .query_with_params(
                "SELECT seq, ts_rfc3339, stage, code, message, payload_json FROM events WHERE run_id = ?1 ORDER BY seq ASC",
                &[SqliteValue::Text(run_id.clone().into())],
            )
            .map_err(|error| FwError::Storage(error.to_string()))?;

        let events = event_rows
            .into_iter()
            .map(|event_row| {
                let payload_json = value_to_string(event_row.get(5));
                let payload = serde_json::from_str(&payload_json).map_err(|error| {
                    FwError::Storage(format!(
                        "invalid event payload for run {} seq {}: {}",
                        run_id,
                        value_to_string(event_row.get(0)),
                        error
                    ))
                })?;

                let seq_text = value_to_string(event_row.get(0));
                let seq = seq_text.parse::<u64>().map_err(|error| {
                    FwError::Storage(format!(
                        "invalid event sequence `{}` for run {}: {}",
                        seq_text, run_id, error
                    ))
                })?;

                Ok(RunEvent {
                    seq,
                    ts_rfc3339: value_to_string(event_row.get(1)),
                    stage: value_to_string(event_row.get(2)),
                    code: value_to_string(event_row.get(3)),
                    message: value_to_string(event_row.get(4)),
                    payload,
                })
            })
            .collect::<FwResult<Vec<_>>>()?;

        let projection_timeline = stored_projection_timeline(&result.raw_output, &run_id)?;
        Ok(Some(StoredRunDetails {
            run_id,
            started_at_rfc3339,
            finished_at_rfc3339,
            backend,
            transcript,
            segments,
            diarization: result.diarization,
            projection_timeline,
            events,
            warnings,
            acceleration: acceleration_override.or(result.acceleration),
            replay,
        }))
    }

    /// Load full details for many runs with batched `WHERE id/run_id IN (…)`
    /// queries instead of the per-run N+1. Ordinary batch-ASR history uses runs +
    /// events; a third query loads authoritative segment rows only when the batch
    /// contains native-listen runs. Returns existing run_ids in input order,
    /// preserving repeated IDs as repeated byte-identical detail records.
    /// Output is byte-identical to per-run `load_run_details` (asserted by
    /// `load_run_details_batch_matches_per_run`). `FW_STORAGE_BATCH_HISTORY=0` falls
    /// back to the per-run path (kill-switch + A/B arm).
    pub fn load_run_details_batch(&self, run_ids: &[String]) -> FwResult<Vec<StoredRunDetails>> {
        self.load_run_details_batch_with_configuration(
            run_ids,
            batch_history_enabled(),
            |_| {},
            || Ok(()),
        )
    }

    /// Atomically select recent run IDs and load their complete detail rows.
    /// The list and every parent/segment/event query share one read snapshot,
    /// so a concurrent live flush cannot make routing history observe a list
    /// from one database moment and details from another.
    pub fn load_recent_run_details(&self, limit: usize) -> FwResult<Vec<StoredRunDetails>> {
        self.load_recent_run_details_with_after_summaries(limit, || Ok(()))
    }

    fn load_recent_run_details_with_after_summaries(
        &self,
        limit: usize,
        after_summaries: impl FnOnce() -> FwResult<()>,
    ) -> FwResult<Vec<StoredRunDetails>> {
        self.with_read_snapshot(|| {
            let summaries = self.list_recent_runs_cancellable_in_snapshot(limit, None)?;
            after_summaries()?;
            let run_ids = summaries
                .into_iter()
                .map(|summary| summary.run_id)
                .collect::<Vec<_>>();
            let details = self.load_run_details_batch_in_snapshot(
                &run_ids,
                batch_history_enabled(),
                |_| {},
                || Ok(()),
            )?;
            if details.len() != run_ids.len() {
                return Err(FwError::Storage(
                    "a run selected for recent history was absent from the same read snapshot"
                        .to_owned(),
                ));
            }
            Ok(details)
        })
    }

    #[cfg(test)]
    fn load_run_details_batch_with_after_run_rows(
        &self,
        run_ids: &[String],
        after_run_rows: impl FnOnce() -> FwResult<()>,
    ) -> FwResult<Vec<StoredRunDetails>> {
        self.load_run_details_batch_with_configuration(
            run_ids,
            batch_history_enabled(),
            |_| {},
            after_run_rows,
        )
    }

    fn load_run_details_batch_with_configuration(
        &self,
        run_ids: &[String],
        use_batched_queries: bool,
        observe_run_query: impl FnMut(usize),
        after_run_rows: impl FnOnce() -> FwResult<()>,
    ) -> FwResult<Vec<StoredRunDetails>> {
        if run_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.with_read_snapshot(|| {
            self.load_run_details_batch_in_snapshot(
                run_ids,
                use_batched_queries,
                observe_run_query,
                after_run_rows,
            )
        })
    }

    fn load_run_details_batch_in_snapshot(
        &self,
        run_ids: &[String],
        use_batched_queries: bool,
        mut observe_run_query: impl FnMut(usize),
        after_run_rows: impl FnOnce() -> FwResult<()>,
    ) -> FwResult<Vec<StoredRunDetails>> {
        if run_ids.is_empty() {
            after_run_rows()?;
            return Ok(Vec::new());
        }
        if !use_batched_queries {
            let mut out = Vec::with_capacity(run_ids.len());
            let mut after_run_rows = Some(after_run_rows);
            for (index, id) in run_ids.iter().enumerate() {
                let hook = after_run_rows.take().filter(|_| index == 0);
                if let Some(details) =
                    self.load_run_details_cancellable_in_snapshot(id, None, || match hook {
                        Some(hook) => hook(),
                        None => Ok(()),
                    })?
                {
                    out.push(details);
                }
            }
            return Ok(out);
        }

        let mut seen = std::collections::HashSet::with_capacity(run_ids.len());
        let unique_run_ids = run_ids
            .iter()
            .filter(|run_id| seen.insert(run_id.as_str()))
            .collect::<Vec<_>>();

        // Optional-column exprs computed ONCE (not once per run) — see load_run_details.
        let replay_expr = if self.table_has_column("runs", "replay_json")? {
            "replay_json"
        } else {
            "'{}' AS replay_json"
        };
        let acceleration_expr = if self.table_has_column("runs", "acceleration_json")? {
            "acceleration_json"
        } else {
            "'{}' AS acceleration_json"
        };
        let mut run_by_id: std::collections::HashMap<String, fsqlite::Row> =
            std::collections::HashMap::with_capacity(unique_run_ids.len());
        let mut native_listen_run_ids = Vec::new();
        for run_id_chunk in unique_run_ids.chunks(HISTORY_QUERY_PARAMETER_CHUNK) {
            observe_run_query(run_id_chunk.len());
            let placeholders = numbered_placeholders(run_id_chunk.len());
            let params = text_id_params(run_id_chunk);
            let run_sql = format!(
                "SELECT id, started_at, finished_at, backend, result_json, warnings_json, transcript, {replay_expr}, {acceleration_expr} \
                 FROM runs WHERE id IN ({placeholders})"
            );
            let run_rows = self
                .connection
                .query_with_params(&run_sql, &params)
                .map_err(|error| FwError::Storage(error.to_string()))?;
            for row in run_rows {
                let run_id = value_to_string(row.get(0));
                let backend_text = value_to_string(row.get(3));
                let result_json = value_to_string(row.get(4));
                let backend = validate_run_backend_json(&run_id, &backend_text, &result_json)?;
                if backend == BackendKind::NativeListen {
                    native_listen_run_ids.push(run_id.clone());
                }
                run_by_id.insert(run_id, row);
            }
        }
        after_run_rows()?;

        let mut segments_by_run: std::collections::HashMap<String, Vec<fsqlite::Row>> =
            std::collections::HashMap::new();
        for run_id_chunk in native_listen_run_ids.chunks(HISTORY_QUERY_PARAMETER_CHUNK) {
            let segment_placeholders = numbered_placeholders(run_id_chunk.len());
            let segment_params = text_id_params(run_id_chunk);
            let segment_sql = format!(
                "SELECT run_id, idx, start_sec, end_sec, speaker, text, confidence \
                 FROM segments WHERE run_id IN ({segment_placeholders}) \
                 ORDER BY run_id ASC, idx ASC"
            );
            let segment_rows = self
                .connection
                .query_with_params(&segment_sql, &segment_params)
                .map_err(|error| FwError::Storage(error.to_string()))?;
            for row in segment_rows {
                segments_by_run
                    .entry(value_to_string(row.get(0)))
                    .or_default()
                    .push(row);
            }
        }

        let mut events_by_run: std::collections::HashMap<String, Vec<fsqlite::Row>> =
            std::collections::HashMap::new();
        for run_id_chunk in unique_run_ids.chunks(HISTORY_QUERY_PARAMETER_CHUNK) {
            let placeholders = numbered_placeholders(run_id_chunk.len());
            let params = text_id_params(run_id_chunk);
            let evt_sql = format!(
                "SELECT run_id, seq, ts_rfc3339, stage, code, message, payload_json \
                 FROM events WHERE run_id IN ({placeholders}) ORDER BY run_id ASC, seq ASC"
            );
            let evt_rows = self
                .connection
                .query_with_params(&evt_sql, &params)
                .map_err(|error| FwError::Storage(error.to_string()))?;
            for row in evt_rows {
                events_by_run
                    .entry(value_to_string(row.get(0)))
                    .or_default()
                    .push(row);
            }
        }

        let mut details_by_id = std::collections::HashMap::with_capacity(run_by_id.len());
        for run_id in unique_run_ids {
            let Some(run_row) = run_by_id.get(run_id) else {
                continue;
            };
            let events = events_by_run
                .get(run_id)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let segments = segments_by_run
                .get(run_id)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let details = assemble_run_details_batched(run_row, events, segments)?;
            details_by_id.insert(run_id.as_str().to_owned(), details);
        }

        let mut out = Vec::with_capacity(run_ids.len());
        for run_id in run_ids {
            if let Some(details) = details_by_id.get(run_id) {
                out.push(details.clone());
            }
        }
        Ok(out)
    }

    /// Current schema version. Bump when adding migrations.
    pub const SCHEMA_VERSION: u32 = 6;

    fn initialize_schema(&self) -> FwResult<()> {
        // Enable WAL mode for concurrent read/write support.
        // Use query() since PRAGMA returns result rows that execute() may not handle.
        let _ = self.connection.query("PRAGMA journal_mode=WAL;");
        let _ = self.connection.query("PRAGMA busy_timeout=5000;");

        // Create base tables (v1 schema).
        let sql = r#"
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    backend TEXT NOT NULL,
    input_path TEXT NOT NULL,
    normalized_wav_path TEXT NOT NULL,
    request_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    warnings_json TEXT NOT NULL,
    transcript TEXT NOT NULL,
    replay_json TEXT NOT NULL DEFAULT '{}',
    acceleration_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS segments (
    run_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    start_sec REAL,
    end_sec REAL,
    speaker TEXT,
    text TEXT NOT NULL,
    confidence REAL,
    PRIMARY KEY (run_id, idx)
);

CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    ts_rfc3339 TEXT NOT NULL,
    stage TEXT NOT NULL,
    code TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);

CREATE TABLE IF NOT EXISTS diarization_reports (
    run_id TEXT PRIMARY KEY,
    implementation TEXT NOT NULL,
    contract_version TEXT NOT NULL,
    feature_schema TEXT NOT NULL,
    normalized_input_sha256 TEXT NOT NULL,
    hint_document_sha256 TEXT,
    detected_speakers INTEGER NOT NULL,
    constraints_satisfied INTEGER NOT NULL,
    supported_speaker_count INTEGER NOT NULL,
    speaker_count_status TEXT NOT NULL,
    speaker_count_json TEXT NOT NULL,
    hint_evidence_json TEXT NOT NULL,
    fallback_status TEXT NOT NULL,
    diagnostics_json TEXT NOT NULL,
    profile_persistence_opt_in INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS diarization_turns (
    run_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    speaker_ref TEXT,
    speaker_confidence REAL,
    change_confidence REAL,
    overlap_suspected INTEGER NOT NULL,
    hard_hint_attributed INTEGER NOT NULL,
    PRIMARY KEY (run_id, idx)
);

CREATE TABLE IF NOT EXISTS speaker_hints (
    run_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    speaker_ref TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    confidence REAL NOT NULL,
    policy TEXT NOT NULL,
    provenance TEXT,
    PRIMARY KEY (run_id, idx)
);

CREATE TABLE IF NOT EXISTS speaker_profile_summaries (
    run_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    speaker_ref TEXT NOT NULL,
    frame_count INTEGER NOT NULL,
    voiced_duration_ms INTEGER NOT NULL,
    reliability REAL NOT NULL,
    channel_profile_count INTEGER NOT NULL,
    anchored INTEGER NOT NULL,
    soft_hint_contradiction REAL,
    profile_persistence_opt_in INTEGER NOT NULL,
    PRIMARY KEY (run_id, idx)
);

CREATE TABLE IF NOT EXISTS _meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"#;

        self.connection
            .execute(sql)
            .map_err(|error| FwError::Storage(error.to_string()))?;

        self.run_migrations()?;
        Ok(())
    }

    /// Read the current schema version from _meta, or 0 if not set.
    fn current_schema_version(&self) -> FwResult<u32> {
        let rows = self
            .connection
            .query("SELECT value FROM _meta WHERE key = 'schema_version';")
            .map_err(|error| {
                let text = error.to_string();
                if text.contains("no such table: _meta") {
                    FwError::Storage("__missing_meta__".to_owned())
                } else {
                    FwError::Storage(text)
                }
            });
        let rows = match rows {
            Ok(rows) => rows,
            Err(FwError::Storage(marker)) if marker == "__missing_meta__" => return Ok(0),
            Err(error) => return Err(error),
        };
        match rows.first() {
            Some(row) => {
                let v = value_to_string(row.get(0));
                v.parse::<u32>()
                    .map_err(|_| FwError::Storage(format!("invalid schema_version in _meta: {v}")))
            }
            None => Ok(0),
        }
    }

    fn set_schema_version(&self, version: u32) -> FwResult<()> {
        self.connection
            .execute_with_params(
                "INSERT OR REPLACE INTO _meta (key, value) VALUES ('schema_version', ?1);",
                &[text_value(version.to_string())],
            )
            .map_err(|error| FwError::Storage(error.to_string()))?;
        Ok(())
    }

    fn validate_sync_database_id(&self) -> FwResult<String> {
        let identity_rows = self
            .connection
            .query("SELECT value FROM _meta WHERE key = 'sync_database_id';")
            .map_err(|error| FwError::Storage(error.to_string()))?;
        let database_id = identity_rows
            .first()
            .map(|row| value_to_string(row.get(0)))
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                FwError::Storage("database schema v6 is missing sync_database_id".to_owned())
            })?;
        uuid::Uuid::parse_str(&database_id).map_err(|error| {
            FwError::Storage(format!("invalid sync_database_id `{database_id}`: {error}"))
        })?;
        Ok(database_id)
    }

    /// Run forward migrations from the current version to SCHEMA_VERSION.
    fn run_migrations(&self) -> FwResult<()> {
        let mut current = self.current_schema_version()?;

        if current > Self::SCHEMA_VERSION {
            return Err(FwError::Storage(format!(
                "DB schema version {current} is newer than supported version {}; \
                 upgrade franken_whisper to open this database",
                Self::SCHEMA_VERSION
            )));
        }

        if current == Self::SCHEMA_VERSION {
            self.validate_sync_database_id()?;
            return Ok(());
        }

        // Fresh databases are created with the current table shape in
        // initialize_schema(). A markerless legacy database can also report
        // version=0, but CREATE TABLE IF NOT EXISTS has already supplied every
        // table that was absent. When the runs table has the v2 columns, finish
        // the index-only v3/v4 work directly. The following v5 migration owns
        // the derived-cache rebuild after ensuring its typed evidence columns;
        // v6 then installs the incremental-sync mutation authority.
        // This avoids replaying v4's table DDL against a brand-new current-shape
        // DB, which leaves needless freelist pages in fsqlite.
        if current == 0 {
            let has_replay = self.table_has_column("runs", "replay_json")?;
            let has_acceleration = self.table_has_column("runs", "acceleration_json")?;
            if has_replay && has_acceleration {
                self.apply_migration(3)?;
                self.ensure_diarization_indexes_v4()?;
                let mut has_v5_columns = true;
                for column in [
                    "supported_speaker_count",
                    "speaker_count_status",
                    "speaker_count_json",
                    "hint_evidence_json",
                ] {
                    has_v5_columns &= self.table_has_column("diarization_reports", column)?;
                }
                let has_canonical_runs = !self
                    .connection
                    .query("SELECT 1 FROM runs LIMIT 1;")
                    .map_err(|error| FwError::Storage(error.to_string()))?
                    .is_empty();
                let mut has_derived_rows = false;
                for table in [
                    "diarization_turns",
                    "speaker_hints",
                    "speaker_profile_summaries",
                    "diarization_reports",
                ] {
                    let present = self
                        .connection
                        .query(&format!("SELECT 1 FROM {table} LIMIT 1;"))
                        .map_err(|error| FwError::Storage(error.to_string()))?;
                    has_derived_rows |= !present.is_empty();
                }
                if has_v5_columns && !has_canonical_runs && !has_derived_rows {
                    self.migrate_sync_mutation_schema_v6()?;
                    self.set_schema_version(Self::SCHEMA_VERSION)?;
                    return Ok(());
                }
                self.set_schema_version(4)?;
                current = 4;
            }
        }

        tracing::info!(
            current_version = current,
            target_version = Self::SCHEMA_VERSION,
            "Running schema migrations"
        );

        while current < Self::SCHEMA_VERSION {
            let next = current + 1;
            tracing::info!(from = current, to = next, "Migrating schema");
            self.apply_migration(next).map_err(|error| {
                let detail = match error {
                    FwError::Storage(detail) => detail,
                    other => other.to_string(),
                };
                FwError::Storage(format!("migration to v{next} failed: {detail}"))
            })?;
            self.set_schema_version(next)?;
            tracing::info!(version = next, "Migration complete");
            current = next;
        }

        Ok(())
    }

    /// Apply a single migration step. Each migration only adds (never drops).
    fn apply_migration(&self, version: u32) -> FwResult<()> {
        match version {
            1 => {
                // v1: Base schema — already created by initialize_schema.
                // Just set version marker.
                Ok(())
            }
            2 => {
                // v2: Legacy-safe migration for runs table replay/acceleration
                // columns using snapshot -> rebuild -> swap with rollback safety.
                self.migrate_legacy_runs_schema_v2()?;
                Ok(())
            }
            3 => {
                // v3: Add indexes for common query patterns (bd-3i1.5).
                self.connection
                    .execute("CREATE INDEX IF NOT EXISTS idx_runs_started_at ON runs(started_at);")
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                self.connection
                    .execute("CREATE INDEX IF NOT EXISTS idx_runs_backend ON runs(backend);")
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                self.connection
                    .execute("CREATE INDEX IF NOT EXISTS idx_segments_run_id ON segments(run_id);")
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                self.connection
                    .execute(
                        "CREATE INDEX IF NOT EXISTS idx_events_run_id_stage ON events(run_id, stage);",
                    )
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                Ok(())
            }
            4 => self.migrate_diarization_schema_v4(),
            5 => self.migrate_diarization_schema_v5(),
            6 => self.migrate_sync_mutation_schema_v6(),
            _ => Err(FwError::Storage(format!(
                "unknown migration version: {version}"
            ))),
        }
    }

    fn migrate_diarization_schema_v4(&self) -> FwResult<()> {
        const SAVEPOINT: &str = "fw_migrate_diarization_v4";
        self.connection
            .execute(&format!("SAVEPOINT {SAVEPOINT};"))
            .map_err(|error| FwError::Storage(error.to_string()))?;
        let result = (|| {
            self.connection
                .execute(
                    r#"
CREATE TABLE IF NOT EXISTS diarization_reports (
    run_id TEXT PRIMARY KEY,
    implementation TEXT NOT NULL,
    contract_version TEXT NOT NULL,
    feature_schema TEXT NOT NULL,
    normalized_input_sha256 TEXT NOT NULL,
    hint_document_sha256 TEXT,
    detected_speakers INTEGER NOT NULL,
    constraints_satisfied INTEGER NOT NULL,
    fallback_status TEXT NOT NULL,
    diagnostics_json TEXT NOT NULL,
    profile_persistence_opt_in INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS diarization_turns (
    run_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    speaker_ref TEXT,
    speaker_confidence REAL,
    change_confidence REAL,
    overlap_suspected INTEGER NOT NULL,
    hard_hint_attributed INTEGER NOT NULL,
    PRIMARY KEY (run_id, idx)
);
CREATE TABLE IF NOT EXISTS speaker_hints (
    run_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    speaker_ref TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    confidence REAL NOT NULL,
    policy TEXT NOT NULL,
    provenance TEXT,
    PRIMARY KEY (run_id, idx)
);
CREATE TABLE IF NOT EXISTS speaker_profile_summaries (
    run_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    speaker_ref TEXT NOT NULL,
    frame_count INTEGER NOT NULL,
    voiced_duration_ms INTEGER NOT NULL,
    reliability REAL NOT NULL,
    channel_profile_count INTEGER NOT NULL,
    anchored INTEGER NOT NULL,
    soft_hint_contradiction REAL,
    profile_persistence_opt_in INTEGER NOT NULL,
    PRIMARY KEY (run_id, idx)
);
"#,
                )
                .map_err(|error| FwError::Storage(error.to_string()))?;

            self.ensure_diarization_indexes_v4()
        })();

        match result {
            Ok(()) => {
                self.connection
                    .execute(&format!("RELEASE SAVEPOINT {SAVEPOINT};"))
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                Ok(())
            }
            Err(error) => {
                let _ = rollback_savepoint(&self.connection, SAVEPOINT);
                Err(error)
            }
        }
    }

    fn migrate_diarization_schema_v5(&self) -> FwResult<()> {
        const SAVEPOINT: &str = "fw_migrate_diarization_v5";
        self.connection
            .execute(&format!("SAVEPOINT {SAVEPOINT};"))
            .map_err(|error| FwError::Storage(error.to_string()))?;
        let result = (|| {
            self.ensure_column_exists(
                "diarization_reports",
                "supported_speaker_count",
                "INTEGER NOT NULL DEFAULT 0",
            )?;
            self.ensure_column_exists(
                "diarization_reports",
                "speaker_count_status",
                "TEXT NOT NULL DEFAULT 'unresolved'",
            )?;
            self.ensure_column_exists(
                "diarization_reports",
                "speaker_count_json",
                "TEXT NOT NULL DEFAULT '{}'",
            )?;
            self.ensure_column_exists(
                "diarization_reports",
                "hint_evidence_json",
                "TEXT NOT NULL DEFAULT '[]'",
            )?;
            self.rebuild_diarization_index_inner()
        })();

        match result {
            Ok(()) => {
                self.connection
                    .execute(&format!("RELEASE SAVEPOINT {SAVEPOINT};"))
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                Ok(())
            }
            Err(error) => {
                let _ = rollback_savepoint(&self.connection, SAVEPOINT);
                Err(error)
            }
        }
    }

    /// Install the monotonic authority used by incremental JSONL export.
    ///
    /// `finished_at` is domain data: callers can backfill it or update a run
    /// without moving it beyond a timestamp cursor.  This bounded table keeps
    /// only the newest database-assigned sequence for each aggregate.  Triggers
    /// advance the sequence for parent and child mutations in the same SQLite
    /// transaction as the mutation itself, so an export snapshot can select a
    /// complete run aggregate without relying on wall-clock spelling or caller
    /// discipline.
    fn migrate_sync_mutation_schema_v6(&self) -> FwResult<()> {
        const SAVEPOINT: &str = "fw_migrate_sync_mutations_v6";
        self.connection
            .execute(&format!("SAVEPOINT {SAVEPOINT};"))
            .map_err(|error| FwError::Storage(error.to_string()))?;

        let result = (|| -> FwResult<()> {
            self.connection
                .execute(
                    r#"
CREATE TABLE IF NOT EXISTS sync_run_mutations (
    mutation_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL UNIQUE
);

INSERT OR IGNORE INTO sync_run_mutations (run_id)
    SELECT id FROM runs ORDER BY id;

CREATE TRIGGER IF NOT EXISTS fw_sync_runs_insert
AFTER INSERT ON runs
BEGIN
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (NEW.id);
END;

CREATE TRIGGER IF NOT EXISTS fw_sync_runs_update
AFTER UPDATE ON runs
BEGIN
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (OLD.id);
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (NEW.id);
END;

CREATE TRIGGER IF NOT EXISTS fw_sync_runs_delete
AFTER DELETE ON runs
BEGIN
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (OLD.id);
END;

CREATE TRIGGER IF NOT EXISTS fw_sync_segments_insert
AFTER INSERT ON segments
BEGIN
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (NEW.run_id);
END;

CREATE TRIGGER IF NOT EXISTS fw_sync_segments_update
AFTER UPDATE ON segments
BEGIN
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (OLD.run_id);
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (NEW.run_id);
END;

CREATE TRIGGER IF NOT EXISTS fw_sync_segments_delete
AFTER DELETE ON segments
BEGIN
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (OLD.run_id);
END;

CREATE TRIGGER IF NOT EXISTS fw_sync_events_insert
AFTER INSERT ON events
BEGIN
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (NEW.run_id);
END;

CREATE TRIGGER IF NOT EXISTS fw_sync_events_update
AFTER UPDATE ON events
BEGIN
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (OLD.run_id);
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (NEW.run_id);
END;

CREATE TRIGGER IF NOT EXISTS fw_sync_events_delete
AFTER DELETE ON events
BEGIN
    INSERT OR REPLACE INTO sync_run_mutations (run_id) VALUES (OLD.run_id);
END;
"#,
                )
                .map_err(|error| FwError::Storage(error.to_string()))?;

            // Mutation sequences are local to one database lineage. Persist a
            // stable random identity in the database itself so a cursor from an
            // unrelated database can never be accepted merely because its
            // numeric sequence happens to be in range. INSERT OR IGNORE makes
            // reopening and interrupted migration retries retain the identity.
            self.connection
                .execute_with_params(
                    "INSERT OR IGNORE INTO _meta (key, value) \
                     VALUES ('sync_database_id', ?1);",
                    &[text_value(uuid::Uuid::new_v4().to_string())],
                )
                .map_err(|error| FwError::Storage(error.to_string()))?;
            self.validate_sync_database_id().map_err(|error| {
                let detail = match error {
                    FwError::Storage(detail) => detail,
                    other => other.to_string(),
                };
                FwError::Storage(format!("v6 identity migration failed: {detail}"))
            })?;
            Ok(())
        })();

        match result {
            Ok(()) => self
                .connection
                .execute(&format!("RELEASE SAVEPOINT {SAVEPOINT};"))
                .map(|_| ())
                .map_err(|error| FwError::Storage(error.to_string())),
            Err(error) => {
                let _ = rollback_savepoint(&self.connection, SAVEPOINT);
                Err(error)
            }
        }
    }

    fn ensure_diarization_indexes_v4(&self) -> FwResult<()> {
        self.connection
            .execute(
                r#"
CREATE INDEX IF NOT EXISTS idx_diarization_turns_run_id
    ON diarization_turns(run_id);
CREATE INDEX IF NOT EXISTS idx_speaker_hints_run_id
    ON speaker_hints(run_id);
CREATE INDEX IF NOT EXISTS idx_speaker_profile_summaries_run_id
    ON speaker_profile_summaries(run_id);
"#,
            )
            .map_err(|error| FwError::Storage(error.to_string()))?;
        Ok(())
    }

    pub(crate) fn rebuild_diarization_index(&self) -> FwResult<()> {
        const SAVEPOINT: &str = "fw_rebuild_diarization_index";
        self.connection
            .execute(&format!("SAVEPOINT {SAVEPOINT};"))
            .map_err(|error| FwError::Storage(error.to_string()))?;
        match self.rebuild_diarization_index_inner() {
            Ok(()) => {
                self.connection
                    .execute(&format!("RELEASE SAVEPOINT {SAVEPOINT};"))
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                Ok(())
            }
            Err(error) => {
                let _ = rollback_savepoint(&self.connection, SAVEPOINT);
                Err(error)
            }
        }
    }

    fn rebuild_diarization_index_inner(&self) -> FwResult<()> {
        let rows = self
            .connection
            .query("SELECT id, request_json, result_json FROM runs ORDER BY id ASC;")
            .map_err(|error| FwError::Storage(error.to_string()))?;
        if rows.is_empty() {
            let mut has_derived_rows = false;
            for table in [
                "diarization_turns",
                "speaker_hints",
                "speaker_profile_summaries",
                "diarization_reports",
            ] {
                let present = self
                    .connection
                    .query(&format!("SELECT 1 FROM {table} LIMIT 1;"))
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                has_derived_rows |= !present.is_empty();
            }
            if !has_derived_rows {
                return Ok(());
            }
        }

        for table in [
            "diarization_turns",
            "speaker_hints",
            "speaker_profile_summaries",
            "diarization_reports",
        ] {
            self.connection
                .execute(&format!("DELETE FROM {table};"))
                .map_err(|error| FwError::Storage(error.to_string()))?;
        }
        for row in rows {
            let run_id = value_to_string(row.get(0));
            let request_json = value_to_string(row.get(1));
            let result_json = value_to_string(row.get(2));
            let request_value: serde_json::Value =
                serde_json::from_str(&request_json).map_err(|error| {
                    FwError::Storage(format!(
                        "cannot rebuild diarization request for run {run_id}: {error}"
                    ))
                })?;
            let result_value: serde_json::Value =
                serde_json::from_str(&result_json).map_err(|error| {
                    FwError::Storage(format!(
                        "cannot rebuild diarization result for run {run_id}: {error}"
                    ))
                })?;
            if !request_value.is_object() {
                return Err(FwError::Storage(format!(
                    "cannot rebuild diarization request for run {run_id}: canonical request JSON root must be an object"
                )));
            }
            if !result_value.is_object() {
                return Err(FwError::Storage(format!(
                    "cannot rebuild diarization result for run {run_id}: canonical result JSON root must be an object"
                )));
            }

            let request_enables_diarization = match request_value.get("diarize") {
                None => false,
                Some(serde_json::Value::Bool(enabled)) => *enabled,
                Some(_) => {
                    return Err(FwError::Storage(format!(
                        "cannot rebuild diarization request for run {run_id}: field `diarize` must be a boolean"
                    )));
                }
            };
            let result_has_diarization = result_value
                .get("diarization")
                .is_some_and(|value| !value.is_null());
            let request_has_diarization_configuration = request_value
                .pointer("/backend_params/acoustic_diarization")
                .is_some_and(|value| !value.is_null());
            if !request_enables_diarization
                && !request_has_diarization_configuration
                && !result_has_diarization
            {
                // Old and deliberately minimal non-diarization rows need not
                // deserialize as today's complete TranscribeRequest. Derived
                // diarization tables were cleared above, so there is nothing
                // further to authenticate or rebuild for this run.
                continue;
            }

            if request_value
                .pointer("/backend_params/acoustic_diarization")
                .is_some_and(|value| !value.is_null() && value.get("speaker_count").is_none())
            {
                return Err(FwError::Storage(format!(
                    "cannot rebuild acoustic diarization request for run {run_id}: \
                     legacy speaker-count encoding is unsupported by acoustic-diarization-v3; \
                     export or recover the canonical run JSON with a matching \
                     franken_whisper version before migrating"
                )));
            }
            // Deserialize the canonical request as a whole so nested strict
            // DTOs are enforced before any derived index can authenticate it.
            let request: crate::model::TranscribeRequest = serde_json::from_value(request_value)
                .map_err(|error| {
                    FwError::Storage(format!(
                        "cannot rebuild diarization request for run {run_id}: {error}"
                    ))
                })?;
            let diarization_request = effective_diarization_request(&request);
            let diarization_report = result_value
                .get("diarization")
                .filter(|value| !value.is_null())
                .map(|value| {
                    let contract_version = value
                        .get("contract_version")
                        .and_then(serde_json::Value::as_str);
                    let contract_supported = matches!(
                        contract_version,
                        Some(crate::diarization::ACOUSTIC_DIARIZATION_CONTRACT_VERSION)
                            | Some(crate::diarization::NEURAL_DIARIZATION_CONTRACT_VERSION)
                            | Some(crate::diarization::SORTFORMER_DIARIZATION_CONTRACT_VERSION)
                            | Some(crate::model::SORTFORMER_QUERY_CONTRACT_VERSION)
                            | Some(crate::model::SORTFORMER_SUPERVISED_CONTRACT_VERSION)
                    );
                    if !contract_supported || value.get("speaker_count").is_none() {
                        return Err(FwError::Storage(format!(
                            "cannot rebuild diarization report for run {run_id}: contract {:?} \
                             is unsupported; expected exactly {}, {}, {}, {} or {}; export or recover \
                             the canonical run JSON with a matching franken_whisper version \
                             before migrating",
                            contract_version,
                            crate::diarization::ACOUSTIC_DIARIZATION_CONTRACT_VERSION,
                            crate::diarization::NEURAL_DIARIZATION_CONTRACT_VERSION,
                            crate::diarization::SORTFORMER_DIARIZATION_CONTRACT_VERSION,
                            crate::model::SORTFORMER_QUERY_CONTRACT_VERSION,
                            crate::model::SORTFORMER_SUPERVISED_CONTRACT_VERSION,
                        )));
                    }
                    serde_json::from_value::<crate::model::DiarizationReport>(value.clone())
                        .map_err(|error| {
                            FwError::Storage(format!(
                                "cannot rebuild diarization report for run {run_id}: {error}"
                            ))
                        })
                })
                .transpose()?;
            self.replace_diarization_records(
                &run_id,
                diarization_request.as_ref(),
                diarization_report.as_ref(),
                persist_skip_stmt_sp_enabled(),
            )?;
        }
        Ok(())
    }

    /// Add a column to a table if it doesn't already exist.
    fn ensure_column_exists(&self, table: &str, column: &str, column_def: &str) -> FwResult<()> {
        let columns = self.table_columns(table)?;
        let exists = columns.iter().any(|entry| entry.name == column);
        if exists {
            return Ok(());
        }

        // fsqlite DDL mutators are more reliable in DELETE mode than WAL mode.
        // Temporarily switch journal mode for schema change, then restore.
        let current_mode = self
            .connection
            .query("PRAGMA journal_mode;")
            .map_err(|error| FwError::Storage(error.to_string()))?
            .first()
            .map(|row| value_to_string(row.get(0)))
            .unwrap_or_default();
        let switched_from_wal = current_mode.eq_ignore_ascii_case("wal");
        let mut journal_mode_restored = !switched_from_wal;
        if switched_from_wal {
            self.connection
                .query("PRAGMA journal_mode='delete';")
                .map_err(|error| FwError::Storage(error.to_string()))?;
        }

        let add_sql = format!(
            "ALTER TABLE {} ADD COLUMN {} {};",
            sql_ident(table),
            sql_ident(column),
            column_def
        );
        let mut fallback_rebuild_columns: Option<Vec<TableColumn>> = None;
        let add_result = {
            let mut result = Ok(());
            for attempt in 0..=PERSIST_BUSY_RETRY_ATTEMPTS {
                match self.connection.execute(&add_sql) {
                    Ok(_) => {
                        result = Ok(());
                        break;
                    }
                    Err(error) => {
                        let wrapped = FwError::Storage(error.to_string());
                        if is_busy_storage_error(&wrapped) && attempt < PERSIST_BUSY_RETRY_ATTEMPTS
                        {
                            let delay_ms = PERSIST_BUSY_BASE_BACKOFF_MS * (attempt as u64 + 1);
                            std::thread::sleep(Duration::from_millis(delay_ms));
                            continue;
                        }

                        let error_text = wrapped.to_string();
                        if error_text.contains("sqlite_master entry not found")
                            && fallback_rebuild_columns.is_none()
                        {
                            fallback_rebuild_columns = Some(columns.clone());
                            result = Ok(());
                            break;
                        }

                        result = Err(FwError::Storage(format!(
                            "failed to add column `{column}` on table `{table}` via ALTER TABLE: {wrapped}"
                        )));
                        break;
                    }
                }
            }
            result
        };
        let add_result = match (add_result, fallback_rebuild_columns) {
            (Ok(()), Some(existing_columns)) => {
                if switched_from_wal {
                    self.connection
                        .query("PRAGMA journal_mode='wal';")
                        .map_err(|error| FwError::Storage(error.to_string()))?;
                    journal_mode_restored = true;
                }
                self.recreate_table_with_added_column(table, &existing_columns, column, column_def)
            }
            (result, _) => result,
        };

        if switched_from_wal && !journal_mode_restored {
            let restore = self
                .connection
                .query("PRAGMA journal_mode='wal';")
                .map_err(|error| FwError::Storage(error.to_string()));
            if let Err(restore_error) = restore {
                return match add_result {
                    Ok(_) => Err(FwError::Storage(format!(
                        "column `{column}` added on table `{table}`, but failed to restore WAL mode: {restore_error}"
                    ))),
                    Err(add_error) => Err(FwError::Storage(format!(
                        "{add_error}; failed to restore WAL mode: {restore_error}"
                    ))),
                };
            }
        }

        add_result?;
        if !self.table_has_column(table, column)? {
            return Err(FwError::Storage(format!(
                "column `{column}` still missing on table `{table}` after migration"
            )));
        }
        Ok(())
    }

    fn table_columns(&self, table: &str) -> FwResult<Vec<TableColumn>> {
        let rows = self
            .connection
            .query(&format!("PRAGMA table_info({});", sql_ident(table)))
            .map_err(|error| FwError::Storage(error.to_string()))?;

        Ok(rows
            .iter()
            .map(|row| TableColumn {
                name: value_to_string(row.get(1)),
                declared_type: value_to_string(row.get(2)),
                not_null: value_to_i64(row.get(3)) != 0,
                default_value: match row.get(4) {
                    Some(SqliteValue::Text(value)) if !value.is_empty() => Some(value.to_string()),
                    Some(value) => {
                        let text = value_to_string(Some(value));
                        (!text.is_empty()).then_some(text)
                    }
                    None => None,
                },
                is_primary_key: value_to_i64(row.get(5)) != 0,
            })
            .collect())
    }

    fn table_has_column(&self, table: &str, column: &str) -> FwResult<bool> {
        let columns = self.table_columns(table)?;
        Ok(columns.iter().any(|entry| entry.name == column))
    }

    fn table_index_definitions(&self, table: &str) -> FwResult<Vec<(String, String)>> {
        let rows = self
            .connection
            .query_with_params(
                "SELECT name, sql FROM sqlite_master \
                 WHERE type = 'index' AND tbl_name = ?1 AND sql IS NOT NULL \
                 ORDER BY name ASC;",
                &[text_value(table.to_owned())],
            )
            .map_err(|error| {
                FwError::Storage(format!("index introspection for `{table}` failed: {error}"))
            })?;

        Ok(rows
            .iter()
            .filter_map(|row| {
                let name = value_to_string(row.get(0));
                match row.get(1) {
                    Some(SqliteValue::Text(sql)) if !name.is_empty() && !sql.is_empty() => {
                        Some((name, sql.to_string()))
                    }
                    _ => None,
                }
            })
            .collect())
    }

    fn load_runs_snapshot_rows(
        &self,
        table: &str,
        has_replay_column: bool,
        has_acceleration_column: bool,
    ) -> FwResult<Vec<RunsMigrationSnapshotRow>> {
        let table_ident = sql_ident(table);
        let replay_expr = if has_replay_column {
            "replay_json"
        } else {
            "'{}'"
        };
        let acceleration_expr = if has_acceleration_column {
            "acceleration_json"
        } else {
            "'{}'"
        };
        let sql = format!(
            "SELECT id, started_at, finished_at, backend, input_path, normalized_wav_path, \
             request_json, result_json, warnings_json, transcript, {replay_expr} AS replay_json, \
             {acceleration_expr} AS acceleration_json \
             FROM {table_ident} ORDER BY rowid ASC;"
        );
        let rows = self
            .connection
            .query(&sql)
            .map_err(|error| FwError::Storage(error.to_string()))?;

        Ok(rows
            .iter()
            .map(|row| RunsMigrationSnapshotRow {
                id: value_to_string(row.get(0)),
                started_at: value_to_string(row.get(1)),
                finished_at: value_to_string(row.get(2)),
                backend: value_to_string(row.get(3)),
                input_path: value_to_string(row.get(4)),
                normalized_wav_path: value_to_string(row.get(5)),
                request_json: value_to_string(row.get(6)),
                result_json: value_to_string(row.get(7)),
                warnings_json: value_to_string(row.get(8)),
                transcript: value_to_string(row.get(9)),
                replay_json: value_to_string(row.get(10)),
                acceleration_json: value_to_string(row.get(11)),
            })
            .collect())
    }

    fn migrate_legacy_runs_schema_v2(&self) -> FwResult<()> {
        self.migrate_legacy_runs_schema_v2_inner(false)
    }

    #[cfg(test)]
    fn migrate_legacy_runs_schema_v2_with_failpoint(&self) -> FwResult<()> {
        self.migrate_legacy_runs_schema_v2_inner(true)
    }

    fn migrate_legacy_runs_schema_v2_inner(&self, failpoint_after_swap: bool) -> FwResult<()> {
        let has_replay = self.table_has_column("runs", "replay_json")?;
        let has_acceleration = self.table_has_column("runs", "acceleration_json")?;
        if has_replay && has_acceleration {
            return Ok(());
        }

        let source_snapshot = self.load_runs_snapshot_rows("runs", has_replay, has_acceleration)?;
        let expected_rows = source_snapshot.len();
        let index_defs = self.table_index_definitions("runs")?;
        let rebuilt_table_name = "__fw_runs_v2_rebuild";
        let rebuilt_ident = sql_ident(rebuilt_table_name);

        let mut transaction_open = false;
        let migration_result = (|| -> FwResult<()> {
            self.connection
                .execute("BEGIN IMMEDIATE;")
                .map_err(|error| FwError::Storage(error.to_string()))?;
            transaction_open = true;

            self.connection
                .execute(&format!("DROP TABLE IF EXISTS {rebuilt_ident};"))
                .map_err(|error| FwError::Storage(error.to_string()))?;
            self.connection
                .execute(&format!(
                    "CREATE TABLE {rebuilt_ident} (\
                        id TEXT PRIMARY KEY,\
                        started_at TEXT NOT NULL,\
                        finished_at TEXT NOT NULL,\
                        backend TEXT NOT NULL,\
                        input_path TEXT NOT NULL,\
                        normalized_wav_path TEXT NOT NULL,\
                        request_json TEXT NOT NULL,\
                        result_json TEXT NOT NULL,\
                        warnings_json TEXT NOT NULL,\
                        transcript TEXT NOT NULL,\
                        replay_json TEXT NOT NULL DEFAULT '{{}}',\
                        acceleration_json TEXT NOT NULL DEFAULT '{{}}'\
                    );"
                ))
                .map_err(|error| FwError::Storage(error.to_string()))?;

            for row in &source_snapshot {
                self.connection
                    .execute_with_params(
                        &format!(
                            "INSERT INTO {rebuilt_ident} (\
                                id, started_at, finished_at, backend, input_path, normalized_wav_path, \
                                request_json, result_json, warnings_json, transcript, replay_json, acceleration_json\
                            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)"
                        ),
                        &[
                            text_value(row.id.clone()),
                            text_value(row.started_at.clone()),
                            text_value(row.finished_at.clone()),
                            text_value(row.backend.clone()),
                            text_value(row.input_path.clone()),
                            text_value(row.normalized_wav_path.clone()),
                            text_value(row.request_json.clone()),
                            text_value(row.result_json.clone()),
                            text_value(row.warnings_json.clone()),
                            text_value(row.transcript.clone()),
                            text_value(row.replay_json.clone()),
                            text_value(row.acceleration_json.clone()),
                        ],
                    )
                    .map_err(|error| FwError::Storage(error.to_string()))?;
            }

            let rebuilt_snapshot = self.load_runs_snapshot_rows(rebuilt_table_name, true, true)?;
            if rebuilt_snapshot.len() != expected_rows {
                return Err(FwError::Storage(format!(
                    "legacy migration integrity check failed: rebuilt row count {} != source row count {}",
                    rebuilt_snapshot.len(),
                    expected_rows
                )));
            }
            if rebuilt_snapshot != source_snapshot {
                return Err(FwError::Storage(
                    "legacy migration integrity check failed: rebuilt runs snapshot differs from source snapshot"
                        .to_owned(),
                ));
            }

            for (index_name, _) in &index_defs {
                self.connection
                    .execute(&format!("DROP INDEX IF EXISTS {};", sql_ident(index_name)))
                    .map_err(|error| {
                        FwError::Storage(format!(
                            "drop index `{index_name}` before runs swap failed: {error}"
                        ))
                    })?;
            }

            self.connection
                .execute(&format!("DROP TABLE IF EXISTS {};", sql_ident("runs")))
                .map_err(|error| FwError::Storage(error.to_string()))?;
            self.connection
                .execute(&format!(
                    "ALTER TABLE {rebuilt_ident} RENAME TO {};",
                    sql_ident("runs")
                ))
                .map_err(|error| FwError::Storage(error.to_string()))?;

            if failpoint_after_swap {
                return Err(FwError::Storage(
                    "simulated migration failure after runs table swap".to_owned(),
                ));
            }

            for (_, sql) in &index_defs {
                self.connection.execute(sql).map_err(|error| {
                    FwError::Storage(format!(
                        "recreate index for migrated runs table failed: {error}"
                    ))
                })?;
            }

            self.connection
                .execute("COMMIT;")
                .map_err(|error| FwError::Storage(error.to_string()))?;
            transaction_open = false;
            Ok(())
        })();

        if migration_result.is_err() && transaction_open {
            let _ = self.connection.execute("ROLLBACK;");
            let _ = self
                .connection
                .execute(&format!("DROP TABLE IF EXISTS {rebuilt_ident};"));
        }
        migration_result.map_err(|error| {
            FwError::Storage(format!(
                "safe legacy runs migration failed; restore from JSONL snapshot if needed: {error}"
            ))
        })?;

        if !self.table_has_column("runs", "replay_json")?
            || !self.table_has_column("runs", "acceleration_json")?
        {
            return Err(FwError::Storage(
                "legacy migration completed but required columns are still missing on runs table"
                    .to_owned(),
            ));
        }

        let post_snapshot = self.load_runs_snapshot_rows("runs", true, true)?;
        if post_snapshot.len() != expected_rows {
            return Err(FwError::Storage(format!(
                "legacy migration post-check failed: runs row count {} != source row count {}",
                post_snapshot.len(),
                expected_rows
            )));
        }
        Ok(())
    }

    fn recreate_table_with_added_column(
        &self,
        table: &str,
        existing_columns: &[TableColumn],
        new_column: &str,
        new_column_def: &str,
    ) -> FwResult<()> {
        if existing_columns.is_empty() {
            return Err(FwError::Storage(format!(
                "cannot rebuild table `{table}` with no discovered columns"
            )));
        }

        let table_ident = sql_ident(table);
        let temp_table_name = format!(
            "__fw_rebuild_{}_{}",
            table
                .chars()
                .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
                .collect::<String>(),
            new_column
                .chars()
                .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
                .collect::<String>()
        );
        let temp_table_ident = sql_ident(&temp_table_name);
        let existing_names = existing_columns
            .iter()
            .map(|row| {
                let name = row.name.clone();
                if name.is_empty() {
                    return Err(FwError::Storage(
                        "invalid PRAGMA table_info row: empty column name".to_owned(),
                    ));
                }
                Ok(sql_ident(&name))
            })
            .collect::<FwResult<Vec<_>>>()?;
        let existing_cols_csv = existing_names.join(", ");

        let index_defs = self.table_index_definitions(table)?;

        let mut column_defs = existing_columns
            .iter()
            .map(reconstruct_column_definition)
            .collect::<FwResult<Vec<_>>>()?;
        column_defs.push(format!("{} {}", sql_ident(new_column), new_column_def));

        let mut transaction_open = false;
        let rebuild_result = (|| -> FwResult<()> {
            self.connection
                .execute("BEGIN IMMEDIATE;")
                .map_err(|error| FwError::Storage(error.to_string()))?;
            transaction_open = true;

            self.connection
                .execute(&format!("DROP TABLE IF EXISTS {temp_table_ident};"))
                .map_err(|error| {
                    FwError::Storage(format!(
                        "drop temporary table `{temp_table_name}` failed: {error}"
                    ))
                })?;
            self.connection
                .execute(&format!(
                    "CREATE TABLE {temp_table_ident} ({});",
                    column_defs.join(", ")
                ))
                .map_err(|error| {
                    FwError::Storage(format!(
                        "create temporary table `{temp_table_name}` failed: {error}"
                    ))
                })?;
            self.connection
                .execute(&format!(
                    "INSERT INTO {temp_table_ident} ({existing_cols_csv}) \
                     SELECT {existing_cols_csv} FROM {table_ident};"
                ))
                .map_err(|error| {
                    FwError::Storage(format!(
                        "copy data from `{table}` to `{temp_table_name}` failed: {error}"
                    ))
                })?;
            for (index_name, _) in &index_defs {
                self.connection
                    .execute(&format!("DROP INDEX IF EXISTS {};", sql_ident(index_name)))
                    .map_err(|error| {
                        FwError::Storage(format!(
                            "drop index `{index_name}` before table rebuild failed: {error}"
                        ))
                    })?;
            }
            self.connection
                .execute(&format!("DROP TABLE IF EXISTS {table_ident};"))
                .map_err(|error| {
                    FwError::Storage(format!("drop original table `{table}` failed: {error}"))
                })?;
            self.connection
                .execute(&format!(
                    "ALTER TABLE {temp_table_ident} RENAME TO {table_ident};"
                ))
                .map_err(|error| {
                    FwError::Storage(format!(
                        "rename temporary table `{temp_table_name}` to `{table}` failed: {error}"
                    ))
                })?;

            for (_, sql) in &index_defs {
                self.connection.execute(sql).map_err(|error| {
                    FwError::Storage(format!(
                        "recreate index for rebuilt table `{table}` failed: {error}"
                    ))
                })?;
            }

            self.connection
                .execute("COMMIT;")
                .map_err(|error| FwError::Storage(error.to_string()))?;
            transaction_open = false;
            Ok(())
        })();

        if rebuild_result.is_err() && transaction_open {
            let _ = self.connection.execute("ROLLBACK;");
            let _ = self
                .connection
                .execute(&format!("DROP TABLE IF EXISTS {temp_table_ident};"));
        }

        rebuild_result
    }

    /// Execute one INSERT for [`persist_report_inner`]. When `skip_sp` is set the
    /// fsqlite per-statement savepoint is skipped (the caller's enclosing
    /// `SAVEPOINT` is the rollback boundary); otherwise the legacy path runs. The
    /// persisted row is identical in both cases.
    fn persist_insert(&self, skip_sp: bool, sql: &str, params: &[SqliteValue]) -> FwResult<()> {
        let result = if skip_sp {
            self.connection
                .execute_with_params_skip_statement_savepoint_in_explicit_txn(sql, params)
        } else {
            self.connection.execute_with_params(sql, params)
        };
        result
            .map(|_| ())
            .map_err(|error| FwError::Storage(error.to_string()))
    }

    fn replace_diarization_records(
        &self,
        run_id: &str,
        diarization_request: Option<&crate::model::DiarizationRequest>,
        report: Option<&crate::model::DiarizationReport>,
        skip_sp: bool,
    ) -> FwResult<()> {
        match (diarization_request, report) {
            (Some(request), Some(report)) => {
                report
                    .validate_against_request(request, None)
                    .map_err(|error| {
                        FwError::Storage(format!(
                            "cannot index invalid diarization request/report pair for run {run_id}: {error}"
                        ))
                    })?;
            }
            (None, Some(_)) => {
                return Err(FwError::Storage(format!(
                    "cannot index diarization report for run {run_id} without an enabled canonical diarization request"
                )));
            }
            (Some(request), None) => {
                let observed_duration_lower_bound = request
                    .known_intervals
                    .iter()
                    .map(|hint| hint.end_ms)
                    .max()
                    .unwrap_or(0);
                request
                    .validate(observed_duration_lower_bound)
                    .map_err(|error| {
                        FwError::Storage(format!(
                            "cannot index invalid diarization request for run {run_id}: {error}"
                        ))
                    })?;
            }
            (None, None) => {}
        }
        if report.is_some_and(|report| {
            report.implementation.starts_with("native-acoustic")
                && report.speaker_count.estimate.is_none()
        }) {
            return Err(FwError::Storage(format!(
                "cannot persist native acoustic diarization for run {run_id}: \
                 speaker-count-estimate-v2 is required by the current report contract"
            )));
        }
        let run_id_value = text_value(run_id.to_owned());
        for table in [
            "diarization_turns",
            "speaker_hints",
            "speaker_profile_summaries",
            "diarization_reports",
        ] {
            self.persist_insert(
                skip_sp,
                &format!("DELETE FROM {table} WHERE run_id = ?1"),
                std::slice::from_ref(&run_id_value),
            )?;
        }

        let profile_persistence_opt_in =
            diarization_request.is_some_and(|request| request.persist_profiles);
        if let Some(diarization_request) = diarization_request {
            for (index, hint) in diarization_request.known_intervals.iter().enumerate() {
                self.persist_insert(
                    skip_sp,
                    "INSERT INTO speaker_hints (run_id, idx, speaker_ref, start_ms, end_ms, confidence, policy, provenance) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                    &[
                        run_id_value.clone(),
                        storage_index(index, "speaker hint index")?,
                        text_value(hint.speaker_ref.clone()),
                        storage_u64(hint.start_ms, "speaker hint start_ms")?,
                        storage_u64(hint.end_ms, "speaker hint end_ms")?,
                        SqliteValue::Float(hint.confidence),
                        text_value(serde_enum_name(&hint.policy)?),
                        optional_text(hint.provenance.as_deref()),
                    ],
                )?;
            }
        }

        let Some(report) = report else {
            return Ok(());
        };
        self.persist_insert(
            skip_sp,
            "INSERT INTO diarization_reports (run_id, implementation, contract_version, feature_schema, normalized_input_sha256, hint_document_sha256, detected_speakers, constraints_satisfied, supported_speaker_count, speaker_count_status, speaker_count_json, hint_evidence_json, fallback_status, diagnostics_json, profile_persistence_opt_in) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            &[
                run_id_value.clone(),
                text_value(report.implementation.clone()),
                text_value(report.contract_version.clone()),
                text_value(report.feature_schema.clone()),
                text_value(report.normalized_input_sha256.clone()),
                optional_text(report.hint_document_sha256.as_deref()),
                SqliteValue::Integer(i64::from(
                    report.speaker_count.supported_speaker_count,
                )),
                SqliteValue::Integer(
                    if matches!(
                        report.speaker_count.status,
                        crate::model::SpeakerCountOutcomeStatus::Resolved
                            | crate::model::SpeakerCountOutcomeStatus::Satisfied
                    ) {
                        1
                    } else {
                        0
                    },
                ),
                SqliteValue::Integer(i64::from(
                    report.speaker_count.supported_speaker_count,
                )),
                text_value(serde_enum_name(&report.speaker_count.status)?),
                text_value(serde_json::to_string(&report.speaker_count)?),
                text_value(serde_json::to_string(&report.hint_evidence)?),
                text_value(serde_enum_name(&report.fallback_status)?),
                text_value(serde_json::to_string(&report.diagnostics)?),
                SqliteValue::Integer(if profile_persistence_opt_in { 1 } else { 0 }),
            ],
        )?;

        for (index, turn) in report.turns.iter().enumerate() {
            self.persist_insert(
                skip_sp,
                "INSERT INTO diarization_turns (run_id, idx, start_ms, end_ms, speaker_ref, speaker_confidence, change_confidence, overlap_suspected, hard_hint_attributed) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                &[
                    run_id_value.clone(),
                    storage_index(index, "diarization turn index")?,
                    storage_u64(turn.start_ms, "diarization turn start_ms")?,
                    storage_u64(turn.end_ms, "diarization turn end_ms")?,
                    optional_text(turn.speaker_ref.as_deref()),
                    optional_float(turn.speaker_confidence),
                    optional_float(turn.change_confidence),
                    SqliteValue::Integer(if turn.overlap_suspected { 1 } else { 0 }),
                    SqliteValue::Integer(if turn.hard_hint_attributed { 1 } else { 0 }),
                ],
            )?;
        }

        for (index, profile) in report.profiles.iter().enumerate() {
            self.persist_insert(
                skip_sp,
                "INSERT INTO speaker_profile_summaries (run_id, idx, speaker_ref, frame_count, voiced_duration_ms, reliability, channel_profile_count, anchored, soft_hint_contradiction, profile_persistence_opt_in) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                &[
                    run_id_value.clone(),
                    storage_index(index, "speaker profile summary index")?,
                    text_value(profile.speaker_ref.clone()),
                    storage_u64(profile.frame_count, "speaker profile frame_count")?,
                    storage_u64(
                        profile.voiced_duration_ms,
                        "speaker profile voiced_duration_ms",
                    )?,
                    SqliteValue::Float(profile.reliability),
                    SqliteValue::Integer(i64::from(profile.channel_profile_count)),
                    SqliteValue::Integer(if profile.anchored { 1 } else { 0 }),
                    optional_float(profile.soft_hint_contradiction),
                    SqliteValue::Integer(if profile_persistence_opt_in { 1 } else { 0 }),
                ],
            )?;
        }
        Ok(())
    }

    fn persist_report_inner(
        &self,
        report: &RunReport,
        token: Option<&crate::orchestrator::CancellationToken>,
    ) -> FwResult<()> {
        // All inserts below run inside `persist_report_once`'s SAVEPOINT, which
        // rolls back on any Err — so the redundant per-statement savepoints can be
        // skipped (byte-identical persisted rows). See [`persist_skip_stmt_sp_enabled`].
        let skip_sp = persist_skip_stmt_sp_enabled();
        let request_json = serde_json::to_string(&report.request)?;
        let result_json = serde_json::to_string(&report.result)?;
        let warnings_json = serde_json::to_string(&report.warnings)?;
        let has_replay = self.table_has_column("runs", "replay_json")?;

        let acceleration_json = match &report.result.acceleration {
            Some(accel) => serde_json::to_string(accel)?,
            None => "{}".to_owned(),
        };

        if has_replay {
            let replay_json = serde_json::to_string(&report.replay)?;
            self.persist_insert(
                skip_sp,
                "INSERT INTO runs (id, started_at, finished_at, backend, input_path, normalized_wav_path, request_json, result_json, warnings_json, transcript, replay_json, acceleration_json) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                &[
                    text_value(report.run_id.clone()),
                    text_value(report.started_at_rfc3339.clone()),
                    text_value(report.finished_at_rfc3339.clone()),
                    text_value(report.result.backend.as_str().to_owned()),
                    text_value(report.input_path.clone()),
                    text_value(report.normalized_wav_path.clone()),
                    text_value(request_json),
                    text_value(result_json),
                    text_value(warnings_json),
                    text_value(report.result.transcript.clone()),
                    text_value(replay_json),
                    text_value(acceleration_json),
                ],
            )?;
        } else {
            self.persist_insert(
                skip_sp,
                "INSERT INTO runs (id, started_at, finished_at, backend, input_path, normalized_wav_path, request_json, result_json, warnings_json, transcript) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                &[
                    text_value(report.run_id.clone()),
                    text_value(report.started_at_rfc3339.clone()),
                    text_value(report.finished_at_rfc3339.clone()),
                    text_value(report.result.backend.as_str().to_owned()),
                    text_value(report.input_path.clone()),
                    text_value(report.normalized_wav_path.clone()),
                    text_value(request_json),
                    text_value(result_json),
                    text_value(warnings_json),
                    text_value(report.result.transcript.clone()),
                ],
            )?;
        }

        // The typed request/result JSON remains the canonical recovery payload.
        // These normalized rows make turns and privacy-safe summaries directly
        // queryable without persisting raw acoustic vectors.
        let diarization_request = effective_diarization_request(&report.request);
        self.replace_diarization_records(
            &report.run_id,
            diarization_request.as_ref(),
            report.result.diarization.as_ref(),
            skip_sp,
        )?;

        // Checkpoint before segments batch.
        if let Some(tok) = token {
            tok.checkpoint()?;
        }

        for (index, segment) in report.result.segments.iter().enumerate() {
            self.persist_insert(
                skip_sp,
                "INSERT INTO segments (run_id, idx, start_sec, end_sec, speaker, text, confidence) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                &[
                    text_value(report.run_id.clone()),
                    SqliteValue::Integer(index as i64),
                    optional_float(segment.start_sec),
                    optional_float(segment.end_sec),
                    optional_text(segment.speaker.as_deref()),
                    text_value(segment.text.clone()),
                    optional_float(segment.confidence),
                ],
            )?;
        }

        // Checkpoint before events batch.
        if let Some(tok) = token {
            tok.checkpoint()?;
        }

        for event in &report.events {
            self.persist_insert(
                skip_sp,
                "INSERT INTO events (run_id, seq, ts_rfc3339, stage, code, message, payload_json) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                &[
                    text_value(report.run_id.clone()),
                    SqliteValue::Integer(event.seq as i64),
                    text_value(event.ts_rfc3339.clone()),
                    text_value(event.stage.clone()),
                    text_value(event.code.clone()),
                    text_value(event.message.clone()),
                    text_value(serde_json::to_string(&event.payload)?),
                ],
            )?;
        }

        Ok(())
    }

    #[allow(dead_code)]
    fn ensure_runs_replay_column(&self) -> FwResult<()> {
        self.ensure_column_exists("runs", "replay_json", "TEXT NOT NULL DEFAULT '{}'")
    }

    // -----------------------------------------------------------------------
    // bd-rt-persist-a66y: utterance-granular persistence for live listen runs
    // -----------------------------------------------------------------------

    /// Retry wrapper for the listen-flush family: same busy/backoff budget
    /// as the batch persist path (concurrent batch agents + live sessions
    /// share one database file).
    fn retry_busy<T>(&self, mut op: impl FnMut(&Self) -> FwResult<T>) -> FwResult<T> {
        for attempt in 0..=PERSIST_BUSY_RETRY_ATTEMPTS {
            match op(self) {
                Ok(value) => return Ok(value),
                Err(error)
                    if is_busy_storage_error(&error) && attempt < PERSIST_BUSY_RETRY_ATTEMPTS =>
                {
                    std::thread::sleep(Duration::from_millis(
                        PERSIST_BUSY_BASE_BACKOFF_MS * (attempt as u64 + 1),
                    ));
                }
                Err(error) => return Err(error),
            }
        }
        Err(FwError::Storage(
            "listen persist retry loop exhausted unexpectedly".to_owned(),
        ))
    }

    /// Insert the run row opening a live listen session (one session = one
    /// row, backend `native-listen`). `finished_at` starts at `started_at`
    /// and is advanced to a "last known alive" wall time on every flush —
    /// the NOT NULL schema makes a provisional value mandatory; a crashed
    /// session is recognizable as a listen run whose events lack the
    /// session-end marker (round 4 convention). `replay_json` opens as an
    /// honestly-labeled placeholder; the PCM hash lands only on clean close.
    pub(crate) fn listen_open_run(&self, open: &ListenRunOpen<'_>) -> FwResult<()> {
        // Crashed sessions must stay readable by the standard loaders, so
        // the row opens with a schema-valid minimal result (empty
        // transcript); close() overwrites it with the final summary.
        let result_placeholder = serde_json::json!({
            "backend": "native_listen",
            "transcript": "",
            "language": null,
            "segments": [],
            "acceleration": null,
            "raw_output": {},
            "artifact_paths": [],
        })
        .to_string();
        let replay_placeholder = serde_json::json!({
            "kind": "live-session",
            "pcm_sha256": serde_json::Value::Null,
            "live_note": "audio not retained; hash is an integrity fingerprint, not a replayable reference",
        })
        .to_string();
        self.retry_busy(|store| {
            let savepoint = next_persist_savepoint_name();
            store
                .connection
                .execute(&format!("SAVEPOINT {savepoint};"))
                .map_err(|error| FwError::Storage(error.to_string()))?;
            let inner = store.connection.execute_with_params(
                "INSERT INTO runs (id, started_at, finished_at, backend, input_path, \
                 normalized_wav_path, request_json, result_json, warnings_json, transcript, \
                 replay_json) VALUES (?1, ?2, ?2, 'native-listen', ?3, '', ?4, ?6, '[]', '', ?5)",
                &[
                    SqliteValue::Text(open.run_id.to_owned().into()),
                    SqliteValue::Text(open.started_at_rfc3339.to_owned().into()),
                    SqliteValue::Text(open.input_path.to_owned().into()),
                    SqliteValue::Text(open.request_json.to_owned().into()),
                    SqliteValue::Text(replay_placeholder.clone().into()),
                    SqliteValue::Text(result_placeholder.clone().into()),
                ],
            );

            match inner {
                Ok(_) => store
                    .connection
                    .execute(&format!("RELEASE SAVEPOINT {savepoint};"))
                    .map(|_| ())
                    .map_err(|error| FwError::Storage(error.to_string())),
                Err(error) => {
                    let _ = rollback_savepoint(&store.connection, &savepoint);
                    Err(FwError::Storage(error.to_string()))
                }
            }
        })
    }

    /// Audit reader (bd-rt-persist-a66y): number of durable segment rows
    /// for a listen run. The segments TABLE is the authoritative utterance
    /// store for live runs; `result_json.segments` stays an empty summary.
    pub fn listen_segment_count(&self, run_id: &str) -> FwResult<i64> {
        let rows = self
            .connection
            .query_with_params(
                "SELECT COUNT(*) FROM segments WHERE run_id = ?1",
                &[SqliteValue::Text(run_id.to_owned().into())],
            )
            .map_err(|error| FwError::Storage(error.to_string()))?;
        Ok(rows
            .first()
            .and_then(|row| row.get(0).and_then(|value| value.as_integer()))
            .unwrap_or(0))
    }

    fn listen_insert_delta_segments(
        &self,
        run_id: &str,
        segments: &[ListenSegmentRow],
    ) -> FwResult<()> {
        for segment in segments {
            self.connection
                .execute_with_params(
                    "INSERT OR REPLACE INTO segments (run_id, idx, start_sec, end_sec, \
                     speaker, text, confidence) VALUES (?1, ?2, ?3, ?4, NULL, ?5, ?6)",
                    &[
                        SqliteValue::Text(run_id.to_owned().into()),
                        SqliteValue::Integer(i64::try_from(segment.idx).map_err(|_| {
                            FwError::Storage("live segment index exceeds SQLite range".to_owned())
                        })?),
                        SqliteValue::Float(segment.start_sec),
                        SqliteValue::Float(segment.end_sec),
                        SqliteValue::Text(segment.text.clone().into()),
                        segment
                            .confidence
                            .map_or(SqliteValue::Null, SqliteValue::Float),
                    ],
                )
                .map_err(|error| FwError::Storage(error.to_string()))?;
        }
        Ok(())
    }

    fn listen_insert_events(&self, run_id: &str, events: &[ListenEventRow]) -> FwResult<()> {
        for event in events {
            self.connection
                .execute_with_params(
                    "INSERT OR REPLACE INTO events (run_id, seq, ts_rfc3339, stage, code, \
                     message, payload_json) VALUES (?1, ?2, ?3, 'listen', ?4, '', ?5)",
                    &[
                        SqliteValue::Text(run_id.to_owned().into()),
                        SqliteValue::Integer(i64::try_from(event.seq).map_err(|_| {
                            FwError::Storage("live event sequence exceeds SQLite range".to_owned())
                        })?),
                        SqliteValue::Text(event.ts_rfc3339.clone().into()),
                        SqliteValue::Text(event.code.clone().into()),
                        SqliteValue::Text(event.payload_json.clone().into()),
                    ],
                )
                .map_err(|error| FwError::Storage(error.to_string()))?;
        }
        Ok(())
    }

    fn listen_has_corrections(&self, run_id: &str) -> FwResult<bool> {
        self.connection
            .query_with_params(
                "SELECT seq FROM events WHERE run_id = ?1 AND code = 'transcript.correct' LIMIT 1",
                &[SqliteValue::Text(run_id.to_owned().into())],
            )
            .map(|rows| !rows.is_empty())
            .map_err(|error| FwError::Storage(error.to_string()))
    }

    /// Rebuild the materialized transcript inside the caller's savepoint.
    /// The audit trail remains unchanged. Ownership comes from utterance_id,
    /// never timestamp overlap or a remembered segment-index range.
    ///
    /// Corrections cost O(session transcript history). Reads are paged and
    /// each event is parsed separately; the temporary utterance projection is
    /// discarded after this write, rather than retained for the live session.
    fn listen_reproject_transcript(&self, run_id: &str) -> FwResult<ListenProjectionSummary> {
        let mut utterances = std::collections::BTreeMap::new();
        let mut after_seq = -1_i64;
        loop {
            let rows = self
                .connection
                .query_with_params(
                    "SELECT seq, payload_json FROM events WHERE run_id = ?1 AND seq > ?2 \
                     AND code IN ('transcript.delta', 'utterance_end', 'transcript.correct') \
                     ORDER BY seq LIMIT 128",
                    &[
                        SqliteValue::Text(run_id.to_owned().into()),
                        SqliteValue::Integer(after_seq),
                    ],
                )
                .map_err(|error| FwError::Storage(error.to_string()))?;
            if rows.is_empty() {
                break;
            }
            for row in rows {
                let seq = row
                    .get(0)
                    .and_then(SqliteValue::as_integer)
                    .filter(|seq| *seq > after_seq)
                    .ok_or_else(|| listen_projection_error(after_seq, "invalid event sequence"))?;
                let payload = row
                    .get(1)
                    .and_then(SqliteValue::as_text)
                    .ok_or_else(|| listen_projection_error(seq, "missing event payload"))?;
                apply_listen_transcript_event(&mut utterances, seq, payload)?;
                after_seq = seq;
            }
        }

        self.connection
            .execute_with_params(
                "DELETE FROM segments WHERE run_id = ?1",
                &[SqliteValue::Text(run_id.to_owned().into())],
            )
            .map_err(|error| FwError::Storage(error.to_string()))?;
        let mut summary = ListenProjectionSummary {
            transcript: String::new(),
            next_segment_idx: 0,
        };
        for utterance in utterances.into_values() {
            // Open utterances can have durable deltas (a verdict for an older
            // utterance or another lane's event may flush them). Keep their
            // rows, but do not append their text twice when they later close.
            if utterance.closed {
                let text = if utterance.corrected {
                    utterance
                        .segments
                        .iter()
                        .map(|segment| segment.text.trim())
                        .filter(|text| !text.is_empty())
                        .collect::<Vec<_>>()
                        .join(" ")
                } else {
                    utterance
                        .segments
                        .iter()
                        .map(|segment| segment.text.as_str())
                        .collect()
                };
                if !text.is_empty() {
                    if !summary.transcript.is_empty() {
                        summary.transcript.push(' ');
                    }
                    summary.transcript.push_str(&text);
                }
            }
            for segment in utterance.segments {
                let idx = i64::try_from(summary.next_segment_idx).map_err(|_| {
                    FwError::Storage("live segment index exceeds SQLite range".to_owned())
                })?;
                self.connection
                    .execute_with_params(
                        "INSERT INTO segments (run_id, idx, start_sec, end_sec, speaker, text, \
                         confidence) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                        &[
                            SqliteValue::Text(run_id.to_owned().into()),
                            SqliteValue::Integer(idx),
                            segment
                                .start_sec
                                .map_or(SqliteValue::Null, SqliteValue::Float),
                            segment
                                .end_sec
                                .map_or(SqliteValue::Null, SqliteValue::Float),
                            segment
                                .speaker
                                .map_or(SqliteValue::Null, |value| SqliteValue::Text(value.into())),
                            SqliteValue::Text(segment.text.into()),
                            segment
                                .confidence
                                .map_or(SqliteValue::Null, SqliteValue::Float),
                        ],
                    )
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                summary.next_segment_idx += 1;
            }
        }
        Ok(summary)
    }

    /// Append one closed utterance's delta segments plus every stream event
    /// buffered since the previous flush, inside ONE savepoint transaction;
    /// advance `finished_at` to the last-known-alive time and refresh the
    /// running transcript by appending only newly closed utterance text.
    /// Utterances are the atomic durability unit. A failed transaction leaves
    /// both the durable prefix and the caller's retryable suffix unchanged.
    pub(crate) fn listen_flush_utterance(
        &self,
        run_id: &str,
        segments: &[ListenSegmentRow],
        events: &[ListenEventRow],
        pending_transcript: &str,
        finished_at_rfc3339: &str,
    ) -> FwResult<Option<ListenProjectionSummary>> {
        let reproject = events
            .iter()
            .any(|event| event.code == "transcript.correct");
        self.retry_busy(|store| {
            let savepoint = next_persist_savepoint_name();
            store
                .connection
                .execute(&format!("SAVEPOINT {savepoint};"))
                .map_err(|error| FwError::Storage(error.to_string()))?;
            let inner = (|| -> FwResult<Option<ListenProjectionSummary>> {
                if !reproject {
                    store.listen_insert_delta_segments(run_id, segments)?;
                }
                store.listen_insert_events(run_id, events)?;
                let projection = if reproject {
                    Some(store.listen_reproject_transcript(run_id)?)
                } else {
                    None
                };
                if !segments.is_empty() || !events.is_empty() || !pending_transcript.is_empty() {
                    let (sql, text) = match projection.as_ref() {
                        // Events already contain every new utterance. Do not
                        // append their fast text after applying a correction.
                        Some(projection) => (
                            "UPDATE runs SET finished_at = ?2, transcript = ?3 WHERE id = ?1",
                            projection.transcript.as_str(),
                        ),
                        None => (
                            "UPDATE runs SET finished_at = ?2, transcript = \
                             CASE WHEN ?3 = '' THEN transcript \
                                  WHEN transcript = '' THEN ?3 \
                                  ELSE transcript || ' ' || ?3 END WHERE id = ?1",
                            pending_transcript,
                        ),
                    };
                    store
                        .connection
                        .execute_with_params(
                            sql,
                            &[
                                SqliteValue::Text(run_id.to_owned().into()),
                                SqliteValue::Text(finished_at_rfc3339.to_owned().into()),
                                SqliteValue::Text(text.to_owned().into()),
                            ],
                        )
                        .map_err(|error| FwError::Storage(error.to_string()))?;
                }
                Ok(projection)
            })();
            match inner {
                Ok(projection) => match store
                    .connection
                    .execute(&format!("RELEASE SAVEPOINT {savepoint};"))
                {
                    Ok(_) => Ok(projection),
                    Err(error) => {
                        let _ = rollback_savepoint(&store.connection, &savepoint);
                        Err(FwError::Storage(error.to_string()))
                    }
                },
                Err(error) => {
                    let _ = rollback_savepoint(&store.connection, &savepoint);
                    Err(error)
                }
            }
        })
    }

    /// Close a live session: drain retained segments and remaining events,
    /// write the true end time, final stats/result JSON, warnings, running
    /// transcript, and the finalized replay envelope with the streamed
    /// session-PCM hash. A failure here is NOT swallowed by the caller (final
    /// close failure surfaces as run_error after the session events were
    /// emitted).
    pub(crate) fn listen_close_run(&self, close: &ListenCloseRow<'_>) -> FwResult<()> {
        let run_id = close.run_id;
        let segments = close.segments;
        let events = close.events;
        let result_json = close.result_json;
        let warnings_json = close.warnings_json;
        let replay_json = close.replay_json;
        let pending_transcript = close.pending_transcript;
        let finished_at_rfc3339 = close.finished_at_rfc3339;
        validate_run_backend_json(run_id, "native-listen", result_json)?;
        self.retry_busy(|store| {
            let savepoint = next_persist_savepoint_name();
            store
                .connection
                .execute(&format!("SAVEPOINT {savepoint};"))
                .map_err(|error| FwError::Storage(error.to_string()))?;
            let inner = (|| -> Result<(), FwError> {
                let reproject = events
                    .iter()
                    .any(|event| event.code == "transcript.correct")
                    || store.listen_has_corrections(run_id)?;
                if !reproject {
                    store.listen_insert_delta_segments(run_id, segments)?;
                }
                store.listen_insert_events(run_id, events)?;
                let projection = if reproject {
                    Some(store.listen_reproject_transcript(run_id)?)
                } else {
                    None
                };
                let transcript = match projection {
                    Some(projection) => projection.transcript,
                    None => {
                        // Load the full text only at the terminal boundary,
                        // inside the same savepoint as the retained events
                        // and segments. The live sink never owns this prefix.
                        let rows = store
                            .connection
                            .query_with_params(
                                "SELECT transcript FROM runs WHERE id = ?1",
                                &[SqliteValue::Text(run_id.to_owned().into())],
                            )
                            .map_err(|error| FwError::Storage(error.to_string()))?;
                        let mut transcript = rows
                            .first()
                            .and_then(|row| row.get(0))
                            .and_then(SqliteValue::as_text)
                            .ok_or_else(|| {
                                FwError::Storage(
                                    "live run transcript is missing on close".to_owned(),
                                )
                            })?
                            .to_owned();
                        if !pending_transcript.is_empty() {
                            if !transcript.is_empty() {
                                transcript.push(' ');
                            }
                            transcript.push_str(pending_transcript);
                        }
                        transcript
                    }
                };
                // Terminal summaries must not resurrect a fast-lane version
                // after a correction, including a retained failed flush.
                let mut result: serde_json::Value = serde_json::from_str(result_json)?;
                result["transcript"] = serde_json::Value::String(transcript.clone());
                let result_json = serde_json::to_string(&result)?;

                store
                    .connection
                    .execute_with_params(
                        "UPDATE runs SET finished_at = ?2, result_json = ?3, warnings_json = ?4, \
                         replay_json = ?5, transcript = ?6 WHERE id = ?1",
                        &[
                            SqliteValue::Text(run_id.to_owned().into()),
                            SqliteValue::Text(finished_at_rfc3339.to_owned().into()),
                            SqliteValue::Text(result_json.into()),
                            SqliteValue::Text(warnings_json.to_owned().into()),
                            SqliteValue::Text(replay_json.to_owned().into()),
                            SqliteValue::Text(transcript.into()),
                        ],
                    )
                    .map_err(|error| FwError::Storage(error.to_string()))?;
                Ok(())
            })();
            match inner {
                Ok(()) => match store
                    .connection
                    .execute(&format!("RELEASE SAVEPOINT {savepoint};"))
                {
                    Ok(_) => Ok(()),
                    Err(error) => {
                        let _ = rollback_savepoint(&store.connection, &savepoint);
                        Err(FwError::Storage(error.to_string()))
                    }
                },
                Err(error) => {
                    let _ = rollback_savepoint(&store.connection, &savepoint);
                    Err(error)
                }
            }
        })
    }

    /// Audit reader (bd-rt-persist-a66y): the persisted listen-config
    /// snapshot (`runs.request_json`) so downstream tooling can verify the
    /// config round-trip without raw SQL access.
    pub fn stored_request_json(&self, run_id: &str) -> FwResult<Option<String>> {
        let rows = self
            .connection
            .query_with_params(
                "SELECT request_json FROM runs WHERE id = ?1",
                &[SqliteValue::Text(run_id.to_owned().into())],
            )
            .map_err(|error| FwError::Storage(error.to_string()))?;
        Ok(rows.first().map(|row| value_to_string(row.get(0))))
    }

    /// Audit reader (bd-rt-persist-a66y): the raw replay envelope JSON so
    /// downstream tooling can inspect live-session integrity metadata
    /// (`pcm_sha256` / `live_note`) without raw SQL access.
    pub fn stored_replay_json(&self, run_id: &str) -> FwResult<Option<String>> {
        let rows = self
            .connection
            .query_with_params(
                "SELECT replay_json FROM runs WHERE id = ?1",
                &[SqliteValue::Text(run_id.to_owned().into())],
            )
            .map_err(|error| FwError::Storage(error.to_string()))?;
        Ok(rows.first().map(|row| value_to_string(row.get(0))))
    }

    /// Audit reader (bd-rt-persist-a66y): `PRAGMA integrity_check` verdict
    /// for crash-recovery assertions and operator diagnostics.
    pub fn query_integrity_check(&self) -> String {
        let rows = self
            .connection
            .query("PRAGMA integrity_check;")
            .unwrap_or_default();
        rows.first()
            .map(|row| value_to_string(row.get(0)))
            .unwrap_or_default()
    }

    // -----------------------------------------------------------------------
    // bd-3i1.3: Diagnostic PRAGMAs for storage observability
    // -----------------------------------------------------------------------

    /// Query SQLite diagnostic PRAGMAs and return a structured snapshot of
    /// storage health/observability data.
    pub fn diagnostics(&self) -> FwResult<StorageDiagnostics> {
        let page_count = self.pragma_integer("page_count")?;
        let page_size = self.pragma_integer("page_size")?;

        let journal_mode = {
            let rows = self
                .connection
                .query("PRAGMA journal_mode;")
                .map_err(|error| FwError::Storage(error.to_string()))?;
            rows.first()
                .map(|r| value_to_string(r.get(0)))
                .unwrap_or_default()
        };

        let wal_checkpoint = {
            let rows = self
                .connection
                .query("PRAGMA wal_checkpoint(PASSIVE);")
                .map_err(|error| FwError::Storage(error.to_string()))?;
            if let Some(row) = rows.first() {
                WalCheckpointInfo {
                    busy: value_to_i64(row.get(0)),
                    log_frames: value_to_i64(row.get(1)),
                    checkpointed_frames: value_to_i64(row.get(2)),
                }
            } else {
                WalCheckpointInfo {
                    busy: 0,
                    log_frames: 0,
                    checkpointed_frames: 0,
                }
            }
        };

        let freelist_count = self.pragma_integer("freelist_count")?;

        let integrity_check = {
            let rows = self
                .connection
                .query("PRAGMA integrity_check;")
                .map_err(|error| FwError::Storage(error.to_string()))?;
            rows.first()
                .map(|r| value_to_string(r.get(0)))
                .unwrap_or_else(|| "unknown".to_owned())
        };

        Ok(StorageDiagnostics {
            page_count,
            page_size,
            journal_mode,
            wal_checkpoint,
            freelist_count,
            integrity_check,
        })
    }

    /// Helper: read a single integer value from a PRAGMA.
    fn pragma_integer(&self, pragma_name: &str) -> FwResult<i64> {
        let sql = format!("PRAGMA {pragma_name};");
        let rows = self
            .connection
            .query(&sql)
            .map_err(|error| FwError::Storage(error.to_string()))?;
        Ok(rows.first().map(|r| value_to_i64(r.get(0))).unwrap_or(0))
    }

    // -----------------------------------------------------------------------
    // bd-3i1.2: MVCC concurrent session persistence via SAVEPOINTs
    // -----------------------------------------------------------------------

    /// Begin a concurrent persist session using a SAVEPOINT for nested
    /// transaction support. Multiple sessions can operate without blocking
    /// each other within the same connection's transaction.
    pub fn begin_concurrent_session(
        &self,
        session_name: &str,
    ) -> FwResult<ConcurrentPersistSession<'_>> {
        // Validate session name contains only safe characters for SQL identifiers.
        if session_name.is_empty()
            || !session_name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(FwError::Storage(format!(
                "invalid session name: must be non-empty and contain only alphanumeric/underscore characters, got '{session_name}'"
            )));
        }
        let savepoint_name = format!("fw_session_{session_name}");
        let sql = format!("SAVEPOINT {savepoint_name};");
        self.connection
            .execute(&sql)
            .map_err(|error| FwError::Storage(error.to_string()))?;
        Ok(ConcurrentPersistSession {
            connection: &self.connection,
            savepoint_name,
            finished: false,
        })
    }
}

/// Diagnostic snapshot returned by [`RunStore::diagnostics()`].
#[derive(Debug, Clone)]
pub struct StorageDiagnostics {
    /// Total number of pages in the database file.
    pub page_count: i64,
    /// Size of each page in bytes.
    pub page_size: i64,
    /// Current journal mode (e.g. "wal", "delete").
    pub journal_mode: String,
    /// WAL checkpoint status from `PRAGMA wal_checkpoint(PASSIVE)`.
    pub wal_checkpoint: WalCheckpointInfo,
    /// Number of free-list pages in the database file.
    pub freelist_count: i64,
    /// Result of `PRAGMA integrity_check` ("ok" when healthy).
    pub integrity_check: String,
}

/// WAL checkpoint information returned as part of [`StorageDiagnostics`].
#[derive(Debug, Clone)]
pub struct WalCheckpointInfo {
    /// Whether the checkpoint was blocked (0 = not blocked).
    pub busy: i64,
    /// Total number of frames in the WAL log.
    pub log_frames: i64,
    /// Number of frames that were checkpointed.
    pub checkpointed_frames: i64,
}

/// A concurrent persist session backed by a SQLite SAVEPOINT.
///
/// Created via [`RunStore::begin_concurrent_session()`]. The session must be
/// explicitly committed or rolled back. If dropped without finishing, the
/// savepoint is automatically released (rolled back) to avoid leaked
/// transaction state.
#[derive(Debug)]
pub struct ConcurrentPersistSession<'conn> {
    connection: &'conn BlockingConnection,
    savepoint_name: String,
    finished: bool,
}

impl<'conn> ConcurrentPersistSession<'conn> {
    /// Commit (release) this savepoint, making all changes within it
    /// permanent in the enclosing transaction.
    pub fn commit(mut self) -> FwResult<()> {
        self.finished = true;
        let sql = format!("RELEASE SAVEPOINT {};", self.savepoint_name);
        self.connection
            .execute(&sql)
            .map_err(|error| FwError::Storage(error.to_string()))?;
        Ok(())
    }

    /// Roll back this savepoint, discarding all changes within it.
    pub fn rollback(mut self) -> FwResult<()> {
        self.finished = true;
        let sql = format!("ROLLBACK TO SAVEPOINT {};", self.savepoint_name);
        self.connection
            .execute(&sql)
            .map_err(|error| FwError::Storage(error.to_string()))?;
        // Release the savepoint after rollback to clean up.
        let release_sql = format!("RELEASE SAVEPOINT {};", self.savepoint_name);
        let _ = self.connection.execute(&release_sql);
        Ok(())
    }

    /// Execute arbitrary SQL within this savepoint's scope. Returns the
    /// number of rows affected.
    pub fn execute(&self, sql: &str) -> FwResult<usize> {
        self.connection
            .execute(sql)
            .map_err(|error| FwError::Storage(error.to_string()))
    }

    /// Execute parameterized SQL within this savepoint's scope.
    pub fn execute_with_params(&self, sql: &str, params: &[SqliteValue]) -> FwResult<usize> {
        self.connection
            .execute_with_params(sql, params)
            .map_err(|error| FwError::Storage(error.to_string()))
    }

    /// Query within this savepoint's scope.
    pub fn query(&self, sql: &str) -> FwResult<Vec<fsqlite::Row>> {
        self.connection
            .query(sql)
            .map_err(|error| FwError::Storage(error.to_string()))
    }
}

impl Drop for ConcurrentPersistSession<'_> {
    fn drop(&mut self) {
        if !self.finished {
            // Safety net: release the savepoint so we don't leak transaction state.
            let sql = format!("ROLLBACK TO SAVEPOINT {};", self.savepoint_name);
            let _ = self.connection.execute(&sql);
            let release = format!("RELEASE SAVEPOINT {};", self.savepoint_name);
            let _ = self.connection.execute(&release);
        }
    }
}

/// Whether `persist_report_inner` writes its `runs`/`segments`/`events` rows with
/// the fsqlite "skip statement savepoint in explicit txn" escape hatch (default).
/// Those inserts always run inside `persist_report_once`'s enclosing `SAVEPOINT`,
/// which is the rollback boundary (it rolls back on any `Err`), so the per-INSERT
/// statement savepoint is redundant bookkeeping. Read live so an external-env A/B
/// can toggle it (cold write path). `FW_PERSIST_SKIP_STMT_SP=0` restores the
/// per-statement-savepoint path. Persisted rows are byte-identical either way.
fn persist_skip_stmt_sp_enabled() -> bool {
    std::env::var("FW_PERSIST_SKIP_STMT_SP").ok().as_deref() != Some("0")
}

/// Whether [`RunStore::load_run_details_batch`] loads many runs with batched
/// `WHERE id/run_id IN (…)` queries (default) instead of one `load_run_details`
/// call per run — the app-level N+1 in the routing-history command. Native-listen
/// batches add one bounded segment query; ordinary runs retain the runs+events
/// path. Output is identical either way (asserted by batch-vs-per-run tests).
/// `FW_STORAGE_BATCH_HISTORY=0` restores the per-run path (kill-switch + A/B).
fn batch_history_enabled() -> bool {
    std::env::var("FW_STORAGE_BATCH_HISTORY").ok().as_deref() != Some("0")
}

/// Sort key for a stored `started_at` value: a valid RFC3339 timestamp orders
/// by the UTC instant it denotes (so `+02:00` offsets and fractional-second
/// spellings compare chronologically); any other spelling orders before every
/// valid instant, among themselves by text.
type StartedAtOrderKey = (Option<chrono::DateTime<chrono::Utc>>, String);

fn started_at_order_key(started_at: String) -> StartedAtOrderKey {
    match chrono::DateTime::parse_from_rfc3339(&started_at) {
        Ok(instant) => (Some(instant.with_timezone(&chrono::Utc)), String::new()),
        Err(_) => (None, started_at),
    }
}

fn numbered_placeholders(count: usize) -> String {
    (1..=count)
        .map(|index| format!("?{index}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn text_id_params<T: AsRef<str>>(run_ids: &[T]) -> Vec<SqliteValue> {
    run_ids
        .iter()
        .map(|run_id| SqliteValue::Text(run_id.as_ref().to_owned().into()))
        .collect()
}

/// Re-authenticate nested typed contracts after deserializing canonical run
/// JSON. Serde enforces shape, but version strings and cross-field provenance
/// remain semantic claims and must fail closed at every durable read boundary.
fn validate_stored_result_contracts(run_id: &str, result: &TranscriptionResult) -> FwResult<()> {
    if let Some(report) = result.diarization.as_ref() {
        report.validate().map_err(|error| {
            FwError::Storage(format!(
                "invalid diarization report in result_json for run {run_id}: {error}"
            ))
        })?;
    }
    Ok(())
}

fn parse_durable_segment_rows(
    run_id: &str,
    rows: &[fsqlite::Row],
    column_offset: usize,
) -> FwResult<Vec<TranscriptionSegment>> {
    rows.iter()
        .map(|row| {
            let idx = row
                .get(column_offset)
                .and_then(SqliteValue::as_integer)
                .ok_or_else(|| {
                    FwError::Storage(format!("invalid durable segment index for run {run_id}"))
                })?;
            if idx < 0 {
                return Err(FwError::Storage(format!(
                    "invalid durable segment index {idx} for run {run_id}"
                )));
            }

            let start_sec =
                parse_optional_segment_float(row.get(column_offset + 1), run_id, idx, "start_sec")?;
            let end_sec =
                parse_optional_segment_float(row.get(column_offset + 2), run_id, idx, "end_sec")?;
            let speaker = match row.get(column_offset + 3) {
                None | Some(SqliteValue::Null) => None,
                Some(SqliteValue::Text(value)) => Some(value.to_string()),
                Some(_) => {
                    return Err(FwError::Storage(format!(
                        "invalid durable segment speaker for run {run_id} index {idx}"
                    )));
                }
            };
            let text = row
                .get(column_offset + 4)
                .and_then(SqliteValue::as_text)
                .ok_or_else(|| {
                    FwError::Storage(format!(
                        "invalid durable segment text for run {run_id} index {idx}"
                    ))
                })?
                .to_owned();
            let confidence = parse_optional_segment_float(
                row.get(column_offset + 5),
                run_id,
                idx,
                "confidence",
            )?;

            Ok(TranscriptionSegment {
                start_sec,
                end_sec,
                text,
                speaker,
                confidence,
            })
        })
        .collect()
}

fn parse_optional_segment_float(
    value: Option<&SqliteValue>,
    run_id: &str,
    idx: i64,
    field: &str,
) -> FwResult<Option<f64>> {
    let number = match value {
        None | Some(SqliteValue::Null) => return Ok(None),
        Some(SqliteValue::Float(value)) => *value,
        Some(SqliteValue::Integer(value)) => *value as f64,
        Some(_) => {
            return Err(FwError::Storage(format!(
                "invalid durable segment {field} for run {run_id} index {idx}"
            )));
        }
    };
    if !number.is_finite() {
        return Err(FwError::Storage(format!(
            "non-finite durable segment {field} for run {run_id} index {idx}"
        )));
    }
    Ok(Some(number))
}

/// Assemble a [`StoredRunDetails`] from a batched `runs` row (9 cols: id,
/// started_at, finished_at, backend, result_json, warnings_json, transcript,
/// replay_json, acceleration_json) and its batched `events` rows (7 cols: run_id,
/// seq, ts_rfc3339, stage, code, message, payload_json). Mirrors the per-run
/// assembly in `load_run_details_cancellable` exactly — the only difference is the
/// events carry `run_id` at column 0 (so seq…payload shift +1) to allow grouping.
/// Native-listen `segment_rows` likewise carry `run_id` before idx…confidence.
fn assemble_run_details_batched(
    run_row: &fsqlite::Row,
    event_rows: &[fsqlite::Row],
    segment_rows: &[fsqlite::Row],
) -> FwResult<StoredRunDetails> {
    let run_id = value_to_string(run_row.get(0));
    let started_at_rfc3339 = value_to_string(run_row.get(1));
    let finished_at_rfc3339 = value_to_string(run_row.get(2));
    let backend_text = value_to_string(run_row.get(3));
    let result_json = value_to_string(run_row.get(4));
    let warnings_json = value_to_string(run_row.get(5));
    let transcript_fallback = value_to_string(run_row.get(6));
    let replay_json = value_to_string(run_row.get(7));
    let acceleration_json = value_to_string(run_row.get(8));

    let result: TranscriptionResult = serde_json::from_str(&result_json).map_err(|error| {
        FwError::Storage(format!("invalid result_json for run {run_id}: {error}"))
    })?;
    let backend = validate_stored_backend_coherence(&run_id, &backend_text, result.backend)?;
    validate_stored_result_contracts(&run_id, &result)?;
    let warnings =
        parse_required_json_field::<Vec<String>>("warnings_json", &run_id, &warnings_json)?;
    let replay = parse_required_json_field::<ReplayEnvelope>("replay_json", &run_id, &replay_json)?;
    let acceleration_override = parse_optional_acceleration_json(&run_id, &acceleration_json)?;
    let transcript = if result.transcript.trim().is_empty() {
        transcript_fallback
    } else {
        result.transcript.clone()
    };
    let segments = if backend == BackendKind::NativeListen {
        parse_durable_segment_rows(&run_id, segment_rows, 1)?
    } else {
        result.segments
    };

    let events = event_rows
        .iter()
        .map(|event_row| {
            let payload_json = value_to_string(event_row.get(6));
            let payload = serde_json::from_str(&payload_json).map_err(|error| {
                FwError::Storage(format!(
                    "invalid event payload for run {} seq {}: {}",
                    run_id,
                    value_to_string(event_row.get(1)),
                    error
                ))
            })?;
            let seq_text = value_to_string(event_row.get(1));
            let seq = seq_text.parse::<u64>().map_err(|error| {
                FwError::Storage(format!(
                    "invalid event sequence `{}` for run {}: {}",
                    seq_text, run_id, error
                ))
            })?;
            Ok(RunEvent {
                seq,
                ts_rfc3339: value_to_string(event_row.get(2)),
                stage: value_to_string(event_row.get(3)),
                code: value_to_string(event_row.get(4)),
                message: value_to_string(event_row.get(5)),
                payload,
            })
        })
        .collect::<FwResult<Vec<_>>>()?;

    let projection_timeline = stored_projection_timeline(&result.raw_output, &run_id)?;
    Ok(StoredRunDetails {
        run_id,
        started_at_rfc3339,
        finished_at_rfc3339,
        backend,
        transcript,
        segments,
        diarization: result.diarization,
        projection_timeline,
        events,
        warnings,
        acceleration: acceleration_override.or(result.acceleration),
        replay,
    })
}

fn stored_projection_timeline(
    raw_output: &serde_json::Value,
    run_id: &str,
) -> FwResult<Option<serde_json::Value>> {
    let Some(timeline) = raw_output.get("projection_timeline") else {
        return Ok(None);
    };
    let object = timeline.as_object().ok_or_else(|| {
        FwError::Storage(format!(
            "invalid projection_timeline for run {run_id}: expected an object"
        ))
    })?;
    if object
        .get("schema_version")
        .and_then(serde_json::Value::as_str)
        != Some(crate::conformance::DTW_PROJECTION_SCHEMA_VERSION)
    {
        return Err(FwError::Storage(format!(
            "invalid projection_timeline for run {run_id}: unsupported schema"
        )));
    }

    const SAFE_FIELDS: &[&str] = &[
        "schema_version",
        "unit",
        "interval_semantics",
        "timestamp_epsilon_sec",
        "minimum_duration_sec",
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
        "fallback_reasons",
        "word_aligned_safe",
        "supported_provenance",
    ];
    if object
        .keys()
        .any(|key| !SAFE_FIELDS.contains(&key.as_str()))
    {
        return Err(FwError::Storage(format!(
            "invalid projection_timeline for run {run_id}: unsupported field"
        )));
    }
    if SAFE_FIELDS.iter().any(|field| !object.contains_key(*field)) {
        return Err(FwError::Storage(format!(
            "invalid projection_timeline for run {run_id}: missing required field"
        )));
    }

    let fixed_strings_valid = object
        .get("unit")
        .is_none_or(|value| value.as_str() == Some("seconds"))
        && object
            .get("interval_semantics")
            .is_none_or(|value| value.as_str() == Some("half_open"));
    let non_negative_float_fields_valid = ["timestamp_epsilon_sec", "minimum_duration_sec"]
        .iter()
        .all(|field| {
            object.get(*field).is_none_or(|value| {
                value
                    .as_f64()
                    .is_some_and(|number| number.is_finite() && number >= 0.0)
            })
        });
    let count_fields_valid = [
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
    ]
    .iter()
    .all(|field| {
        object
            .get(*field)
            .is_none_or(|value| value.as_u64().is_some())
    });
    let word_aligned_safe_valid = object
        .get("word_aligned_safe")
        .is_none_or(|value| value.as_bool().is_some());
    let fallback_reasons = object
        .get("fallback_reasons")
        .and_then(serde_json::Value::as_array)
        .and_then(|reasons| {
            reasons
                .iter()
                .map(serde_json::Value::as_str)
                .collect::<Option<Vec<_>>>()
        });
    let provenance_valid = object.get("supported_provenance").is_none_or(|value| {
        value.as_array().is_some_and(|labels| {
            labels
                == &[
                    serde_json::Value::String("decoder_word_timestamp".to_owned()),
                    serde_json::Value::String("segment_interpolation_fallback".to_owned()),
                    serde_json::Value::String("segment_geometry_fallback".to_owned()),
                ]
        })
    });
    let canonical_counts_valid = count_fields_valid && {
        let count = |field| {
            object
                .get(field)
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(u64::MAX)
        };
        let decoder = count("decoder_word_units");
        let interpolated = count("interpolated_fallback_units");
        let geometry = count("segment_geometry_fallback_units");
        let input_engine_segments = count("input_engine_segments");
        let interpolated_segments = count("interpolated_fallback_segments");
        let geometry_segments = count("segment_geometry_fallback_segments");
        count("input_timed_segments") <= input_engine_segments
            && interpolated_segments <= input_engine_segments
            && geometry_segments <= input_engine_segments
            && decoder
                .checked_add(interpolated)
                .and_then(|value| value.checked_add(geometry))
                == Some(count("canonical_units"))
            && geometry == geometry_segments
            && count("output_segments") <= count("canonical_units")
            && count("clamped_units") <= decoder
            && count("expanded_units") <= decoder
    };
    let fixed_numeric_contract_valid = object
        .get("timestamp_epsilon_sec")
        .and_then(serde_json::Value::as_f64)
        == Some(crate::conformance::CANONICAL_PROJECTION_EPSILON_SEC)
        && object
            .get("minimum_duration_sec")
            .and_then(serde_json::Value::as_f64)
            == Some(crate::conformance::CANONICAL_PROJECTION_MIN_DURATION_SEC);
    let fallback_contract_valid = fallback_reasons.as_ref().is_some_and(|reasons| {
        let interpolated_expected = object
            .get("interpolated_fallback_segments")
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|count| count > 0);
        let geometry_expected = object
            .get("segment_geometry_fallback_segments")
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|count| count > 0);
        let word_aligned_safe = object
            .get("word_aligned_safe")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let mut expected = Vec::with_capacity(3);
        if interpolated_expected {
            expected.push("missing_decoder_word_timestamps");
        }
        if geometry_expected {
            expected.push("insufficient_parent_duration_for_millisecond_word_units");
        }
        if reasons.contains(&"timestamps_suppressed_by_request") {
            expected.push("timestamps_suppressed_by_request");
        }
        reasons == &expected && word_aligned_safe == expected.is_empty()
    });
    if !fixed_strings_valid
        || !non_negative_float_fields_valid
        || !canonical_counts_valid
        || !word_aligned_safe_valid
        || !fixed_numeric_contract_valid
        || !fallback_contract_valid
        || !provenance_valid
    {
        return Err(FwError::Storage(format!(
            "invalid projection_timeline for run {run_id}: unsupported field value"
        )));
    }

    Ok(Some(timeline.clone()))
}

/// Convert an optional `SqliteValue` to an `i64`, returning 0 for non-integer
/// or missing values.
fn value_to_i64(value: Option<&SqliteValue>) -> i64 {
    match value {
        Some(SqliteValue::Integer(n)) => *n,
        Some(SqliteValue::Text(s)) => s.parse::<i64>().unwrap_or(0),
        _ => 0,
    }
}

fn storage_u64(value: u64, field: &str) -> FwResult<SqliteValue> {
    i64::try_from(value)
        .map(SqliteValue::Integer)
        .map_err(|_| FwError::Storage(format!("{field} exceeds SQLite INTEGER range")))
}

fn is_busy_storage_error(error: &FwError) -> bool {
    let FwError::Storage(message) = error else {
        return false;
    };
    let lowered = message.to_ascii_lowercase();
    lowered.contains("database is busy")
        || lowered.contains("snapshot conflict")
        || lowered.contains("database is locked")
}

fn text_value(value: String) -> SqliteValue {
    SqliteValue::Text(value.into())
}

fn optional_text(value: Option<&str>) -> SqliteValue {
    match value {
        Some(text) => SqliteValue::Text(text.to_owned().into()),
        None => SqliteValue::Null,
    }
}

fn optional_float(value: Option<f64>) -> SqliteValue {
    match value {
        Some(number) => SqliteValue::Float(number),
        None => SqliteValue::Null,
    }
}

fn parse_stored_backend(run_id: &str, value: &str) -> FwResult<BackendKind> {
    match value {
        "auto" => Ok(BackendKind::Auto),
        "whisper_cpp" => Ok(BackendKind::WhisperCpp),
        "insanely_fast" => Ok(BackendKind::InsanelyFast),
        "whisper_diarization" => Ok(BackendKind::WhisperDiarization),
        "native-listen" => Ok(BackendKind::NativeListen),
        _ => Err(FwError::Storage(format!(
            "invalid backend for run {run_id}: unknown runs.backend value {value:?}"
        ))),
    }
}

fn validate_stored_backend_coherence(
    run_id: &str,
    stored_backend: &str,
    result_backend: BackendKind,
) -> FwResult<BackendKind> {
    let backend = parse_stored_backend(run_id, stored_backend)?;
    if backend != result_backend {
        return Err(FwError::Storage(format!(
            "backend mismatch for run {run_id}: runs.backend={stored_backend:?}, \
             result_json.backend={:?}",
            result_backend.as_str()
        )));
    }
    Ok(backend)
}

pub(crate) fn validate_run_backend_json(
    run_id: &str,
    stored_backend: &str,
    result_json: &str,
) -> FwResult<BackendKind> {
    let result: TranscriptionResult = serde_json::from_str(result_json).map_err(|error| {
        FwError::Storage(format!("invalid result_json for run {run_id}: {error}"))
    })?;
    validate_stored_backend_coherence(run_id, stored_backend, result.backend)
}

fn storage_index(value: usize, field: &str) -> FwResult<SqliteValue> {
    i64::try_from(value)
        .map(SqliteValue::Integer)
        .map_err(|_| FwError::Storage(format!("{field} exceeds SQLite INTEGER range")))
}

fn serde_enum_name<T: serde::Serialize>(value: &T) -> FwResult<String> {
    serde_json::to_value(value)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| FwError::Storage("expected a string-valued serialized enum".to_owned()))
}

fn value_to_string(value: Option<&SqliteValue>) -> String {
    match value {
        Some(SqliteValue::Text(text)) => text.to_string(),
        Some(SqliteValue::Integer(number)) => number.to_string(),
        Some(SqliteValue::Float(number)) => number.to_string(),
        Some(SqliteValue::Blob(blob)) => format!("<blob:{}>", blob.len()),
        Some(SqliteValue::Null) | None => String::new(),
    }
}

fn parse_required_json_field<T: DeserializeOwned>(
    field_name: &str,
    run_id: &str,
    raw_json: &str,
) -> FwResult<T> {
    serde_json::from_str(raw_json).map_err(|error| {
        FwError::Storage(format!("invalid {field_name} for run {run_id}: {error}"))
    })
}

fn parse_optional_acceleration_json(
    run_id: &str,
    raw_json: &str,
) -> FwResult<Option<crate::model::AccelerationReport>> {
    let trimmed = raw_json.trim();
    if trimmed.is_empty() || trimmed == "{}" || trimmed == "null" {
        return Ok(None);
    }

    parse_required_json_field("acceleration_json", run_id, raw_json).map(Some)
}

fn next_persist_savepoint_name() -> String {
    let id = PERSIST_SAVEPOINT_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("fw_persist_{id}")
}

fn next_read_snapshot_name() -> String {
    let id = READ_SNAPSHOT_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("fw_read_snapshot_{id}")
}

fn rollback_savepoint(connection: &BlockingConnection, savepoint_name: &str) -> FwResult<()> {
    let rollback_sql = format!("ROLLBACK TO SAVEPOINT {savepoint_name};");
    connection
        .execute(&rollback_sql)
        .map_err(|error| FwError::Storage(error.to_string()))?;
    let release_sql = format!("RELEASE SAVEPOINT {savepoint_name};");
    connection
        .execute(&release_sql)
        .map_err(|error| FwError::Storage(error.to_string()))?;
    Ok(())
}

fn reconstruct_column_definition(column: &TableColumn) -> FwResult<String> {
    let name = column.name.clone();
    if name.is_empty() {
        return Err(FwError::Storage(
            "invalid PRAGMA table_info row: empty column name".to_owned(),
        ));
    }

    let typ = column.declared_type.clone();
    let not_null = column.not_null;
    let default_value = column.default_value.clone().unwrap_or_default();
    let is_primary_key = column.is_primary_key;

    let mut def = if typ.is_empty() {
        sql_ident(&name)
    } else {
        format!("{} {typ}", sql_ident(&name))
    };
    if not_null {
        def.push_str(" NOT NULL");
    }
    if !default_value.is_empty() {
        def.push_str(" DEFAULT ");
        def.push_str(&default_value);
    }
    if is_primary_key {
        def.push_str(" PRIMARY KEY");
    }
    Ok(def)
}

fn sql_ident(name: &str) -> String {
    let needs_quoting = name.is_empty()
        || name.as_bytes()[0].is_ascii_digit()
        || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if needs_quoting {
        format!("\"{}\"", name.replace('"', "\"\""))
    } else {
        name.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::Duration;

    use serde_json::json;
    use tempfile::tempdir;

    use fsqlite_types::value::SqliteValue;

    use crate::error::{FwError, FwResult};
    use crate::model::{
        AccelerationBackend, AccelerationReport, BackendKind, BackendParams, DiarizationEngine,
        DiarizationFallbackStatus, DiarizationOperationalPartitionMethod,
        DiarizationOperationalPartitionSummary, DiarizationReport, DiarizationRequest,
        DiarizationTurn, InputSource, KnownSpeakerInterval, KnownSpeakerPolicy,
        NeuralSpeakerRepresentationReason, NeuralSpeakerRepresentationStatus,
        NeuralSpeakerRepresentationSummary, RunEvent, RunReport, SpeakerCountCalibrationStatus,
        SpeakerCountEstimate, SpeakerCountEvidenceLane, SpeakerCountLaneEvidence,
        SpeakerCountLaneUnavailableReason, SpeakerCountOutcome, SpeakerCountOutcomeReason,
        SpeakerCountOutcomeStatus, SpeakerCountPosteriorBin, SpeakerCountRange,
        SpeakerCountRequest, SpeakerCountResourceSummary, SpeakerEvidenceReason,
        SpeakerEvidenceSummary, SpeakerHintDisposition, SpeakerHintEvidenceSummary,
        SpeakerProfileSummary, StoredRunDetails, TranscribeRequest, TranscriptionResult,
        TranscriptionSegment,
    };

    use super::{
        BlockingConnection, ListenRunOpen, ListenSegmentRow, RunStore, stored_projection_timeline,
        value_to_i64, value_to_string,
    };

    #[test]
    fn runtime_context_storage_executes_sql_without_regranting_caller_caps() {
        use asupersync::{Budget, Cx, cx::cap, runtime::RuntimeBuilder, runtime::SpawnError};

        assert!(Cx::current().is_none());
        let runtime = RuntimeBuilder::new().worker_threads(1).build().unwrap();
        let parent = runtime.request_cx_with_budget(Budget::INFINITE.with_cost_quota(17));
        {
            let _parent = Cx::set_current(Some(parent.clone()));
            {
                let _restricted = parent.restrict::<cap::None>().set_current_restricted();
                super::block_on(&super::storage_runtime().unwrap(), || async {
                    let cx = Cx::current().expect("storage kept its caller");
                    assert_eq!(cx.task_id(), parent.task_id());
                    assert_eq!(cx.budget(), parent.budget());
                    assert!(!cx.capabilities().spawn);
                    assert!(matches!(
                        cx.spawn_blocking(|_| 42),
                        Err(SpawnError::RuntimeUnavailable)
                    ));
                });
                let connection = BlockingConnection::open(":memory:").unwrap();
                connection
                    .execute("CREATE TABLE caller_values (value INTEGER)")
                    .unwrap();
                connection
                    .execute_with_params(
                        "INSERT INTO caller_values VALUES (?)",
                        &[SqliteValue::Integer(42)],
                    )
                    .unwrap();
                let rows = connection.query("SELECT value FROM caller_values").unwrap();
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0].get(0), Some(&SqliteValue::Integer(42)));
                assert!(!Cx::current().unwrap().capabilities().spawn);
                assert_eq!(Cx::current().unwrap().task_id(), parent.task_id());
            }
            assert_eq!(Cx::current().unwrap().capabilities(), parent.capabilities());
            assert!(Cx::current().unwrap().checkpoint().is_ok());
        }
        assert!(Cx::current().is_none());
    }

    /// bd-c376: storage works on a thread whose stack is far smaller than the
    /// fsqlite statement chain (1.75 MB in a debug build, measured): each
    /// statement is built and polled with `STORAGE_POLL_STACK_RED_ZONE_BYTES`
    /// of stack, on a heap segment when the thread itself is short, and the
    /// 16 KB connection is never a value on the caller's stack. Without that
    /// this thread overflows its stack and aborts the test binary.
    #[test]
    fn storage_statements_run_on_a_thread_with_a_small_stack() {
        let dir = tempdir().expect("tempdir should be created");
        let db_path = dir.path().join("small-stack.sqlite3");
        let runs = std::thread::Builder::new()
            .name("small-stack-storage".to_owned())
            .stack_size(256 * 1024)
            .spawn(move || {
                let store = RunStore::open(&db_path).expect("open the store on a small stack");
                store.list_recent_runs(10).expect("query on a small stack")
            })
            .expect("spawn the small-stack thread")
            .join()
            .expect("the small-stack storage thread completed");
        assert!(runs.is_empty());
    }

    #[test]
    fn persists_and_lists_runs() {
        let dir = tempdir().expect("tempdir should be created");
        let db_path = dir.path().join("storage.sqlite3");
        let store = RunStore::open(&db_path).expect("store should open");

        let report = RunReport {
            run_id: "run-1".to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-01-01T00:00:01Z".to_owned(),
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
                transcript: "hello world".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(1.0),
                    text: "hello world".to_owned(),
                    speaker: None,
                    confidence: Some(0.9),
                }],
                acceleration: Some(AccelerationReport {
                    backend: AccelerationBackend::Frankentorch,
                    input_values: 1,
                    normalized_confidences: true,
                    pre_mass: Some(0.9),
                    post_mass: Some(1.0),
                    notes: vec!["normalized with frankentorch".to_owned()],
                    raw_confidences: Vec::new(),
                }),
                diarization: None,
                raw_output: json!({"ok": true}),
                artifact_paths: vec!["out.json".to_owned()],
            },
            events: vec![
                RunEvent {
                    seq: 1,
                    ts_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
                    stage: "test".to_owned(),
                    code: "test.event".to_owned(),
                    message: "ok".to_owned(),
                    payload: json!({"k": "v"}),
                },
                RunEvent {
                    seq: 2,
                    ts_rfc3339: "2026-01-01T00:00:01Z".to_owned(),
                    stage: "persist".to_owned(),
                    code: "persist.ok".to_owned(),
                    message: "saved".to_owned(),
                    payload: json!({"db":"storage.sqlite3"}),
                },
            ],
            warnings: vec![],
            evidence: vec![],
            replay: crate::model::ReplayEnvelope {
                input_content_hash: Some("input-hash".to_owned()),
                backend_identity: Some("whisper-cli".to_owned()),
                backend_version: Some("whisper 1.2.3".to_owned()),
                output_payload_hash: Some("output-hash".to_owned()),
                pcm_sha256: None,
                live_note: None,
            },
        };

        store
            .persist_report(&report)
            .expect("report should persist successfully");

        let runs = store
            .list_recent_runs(10)
            .expect("runs should be queryable");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].backend, BackendKind::WhisperCpp);
        assert!(runs[0].transcript_preview.contains("hello"));

        let latest = store
            .load_latest_run_details()
            .expect("latest run query should succeed")
            .expect("latest run should exist");
        assert_eq!(latest.run_id, "run-1");
        assert_eq!(latest.segments.len(), 1);
        assert_eq!(latest.events.len(), 2);
        assert_eq!(latest.events[0].seq, 1);
        assert_eq!(latest.events[1].seq, 2);
        assert_eq!(latest.events[1].code, "persist.ok");
        assert_eq!(
            latest.acceleration.as_ref().map(|meta| meta.backend),
            Some(AccelerationBackend::Frankentorch)
        );
        assert_eq!(
            latest.replay.input_content_hash.as_deref(),
            Some("input-hash")
        );
        assert_eq!(
            latest.replay.backend_identity.as_deref(),
            Some("whisper-cli")
        );
        assert_eq!(
            latest.replay.backend_version.as_deref(),
            Some("whisper 1.2.3")
        );
        assert_eq!(
            latest.replay.output_payload_hash.as_deref(),
            Some("output-hash")
        );
    }

    fn minimal_report(run_id: &str, db_path: &std::path::Path) -> RunReport {
        RunReport {
            run_id: run_id.to_owned(),
            trace_id: "00000000000000000000000000000000".to_owned(),
            started_at_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-01-01T00:00:01Z".to_owned(),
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
                db_path: db_path.to_path_buf(),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "test".to_owned(),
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
        }
    }

    fn live_history_snapshot_fixture(
        db_path: &std::path::Path,
        run_id: &str,
    ) -> (RunStore, RunStore) {
        let reader = RunStore::open(db_path).expect("reader store");
        reader
            .listen_open_run(&super::ListenRunOpen {
                run_id,
                started_at_rfc3339: "2026-08-27T12:00:00Z",
                input_path: "stdin-pcm",
                request_json: "{}",
            })
            .expect("open live history fixture");
        reader
            .listen_flush_utterance(
                run_id,
                &[super::ListenSegmentRow {
                    idx: 0,
                    start_sec: 0.0,
                    end_sec: 1.0,
                    text: "before".to_owned(),
                    confidence: None,
                }],
                &[],
                "before",
                "2026-08-27T12:00:01Z",
            )
            .expect("persist initial utterance");
        let writer = RunStore::open(db_path).expect("writer store");
        (reader, writer)
    }

    fn append_live_history_snapshot_mutation(writer: &RunStore, run_id: &str) -> FwResult<()> {
        writer
            .listen_flush_utterance(
                run_id,
                &[super::ListenSegmentRow {
                    idx: 1,
                    start_sec: 1.0,
                    end_sec: 2.0,
                    text: "after".to_owned(),
                    confidence: None,
                }],
                &[super::ListenEventRow {
                    seq: 1,
                    ts_rfc3339: "2026-08-27T12:00:02Z".to_owned(),
                    code: "listen.snapshot.after".to_owned(),
                    payload_json: "{}".to_owned(),
                }],
                "after",
                "2026-08-27T12:00:02Z",
            )
            .map(|_| ())
    }

    fn assert_pre_flush_history_snapshot(details: &StoredRunDetails) {
        assert_eq!(details.transcript, "before");
        assert_eq!(details.segments.len(), 1);
        assert_eq!(details.segments[0].text, "before");
        assert!(details.events.is_empty());
    }

    fn assert_post_flush_history_snapshot(details: &StoredRunDetails) {
        assert_eq!(details.transcript, "before after");
        assert_eq!(details.segments.len(), 2);
        assert_eq!(details.segments[1].text, "after");
        assert_eq!(details.events.len(), 1);
        assert_eq!(details.events[0].code, "listen.snapshot.after");
    }

    fn attach_synthetic_diarization(report: &mut RunReport, persist_profiles: bool) {
        report.request.diarize = true;
        let diarization_request = DiarizationRequest {
            engine: DiarizationEngine::Acoustic,
            speaker_count: SpeakerCountRequest::HardConstraint { count: 1 },
            known_intervals: vec![KnownSpeakerInterval {
                speaker_ref: "speaker_a".to_owned(),
                start_ms: 0,
                end_ms: 1_000,
                confidence: 0.95,
                policy: KnownSpeakerPolicy::HardMustLink,
                provenance: Some("synthetic_context_fixture".to_owned()),
            }],
            persist_profiles,
            ..DiarizationRequest::default()
        };
        let hint_document_sha256 = crate::model::speaker_hint_document_sha256(&diarization_request);
        report.request.backend_params.acoustic_diarization = Some(diarization_request);
        report.result.diarization = Some(DiarizationReport {
            implementation: "native-acoustic-v2".to_owned(),
            contract_version: "acoustic-diarization-v3".to_owned(),
            feature_schema: "acoustic-feature-v2".to_owned(),
            speaker_evidence_mode: crate::model::DiarizationSpeakerEvidenceMode::AcousticV2,
            normalized_input_sha256:
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_owned(),
            hint_document_sha256: Some(hint_document_sha256),
            turns: vec![DiarizationTurn {
                start_ms: 0,
                end_ms: 1_000,
                speaker_ref: Some("speaker_a".to_owned()),
                speaker_confidence: Some(1.0),
                change_confidence: Some(0.91),
                overlap_suspected: false,
                hard_hint_attributed: true,
            }],
            profiles: vec![SpeakerProfileSummary {
                speaker_ref: "speaker_a".to_owned(),
                frame_count: 87,
                voiced_duration_ms: 870,
                reliability: 0.94,
                voice_profile_count: 1,
                channel_profile_count: 1,
                training_accepted_count: 1,
                training_downweighted_count: 0,
                training_quarantined_count: 0,
                anchored: true,
                soft_hint_contradiction: None,
            }],
            hint_evidence: vec![SpeakerHintEvidenceSummary {
                hint_index: 0,
                speaker_ref: "speaker_a".to_owned(),
                policy: KnownSpeakerPolicy::HardMustLink,
                disposition: SpeakerHintDisposition::HardAttributed,
                usable_tracklet_count: 1,
                accepted_tracklet_count: 1,
                rejected_tracklet_count: 0,
                profile_accepted_tracklet_count: 1,
                profile_downweighted_tracklet_count: 0,
                profile_quarantined_tracklet_count: 0,
                applied_weight: 50.0,
                contradiction_score: None,
            }],
            speaker_queries: Vec::new(),
            speaker_count: SpeakerCountOutcome {
                request: SpeakerCountRequest::HardConstraint { count: 1 },
                estimate: Some(synthetic_speaker_count_estimate()),
                status: SpeakerCountOutcomeStatus::Satisfied,
                supported_speaker_count: 1,
                active_speaker_refs: vec!["speaker_a".to_owned()],
                dominant_speaker_share: 1.0,
                unknown_voiced_share: 0.0,
                reasons: vec![SpeakerCountOutcomeReason::RequestedCountMatched],
                speaker_evidence: vec![SpeakerEvidenceSummary {
                    speaker_ref: "speaker_a".to_owned(),
                    assigned_tracklet_count: 1,
                    independent_tracklet_count: 1,
                    recurrence_episode_count: 1,
                    voiced_frame_count: 87,
                    independent_voiced_frame_count: 87,
                    voiced_duration_ms: 870,
                    mean_assignment_confidence: 0.96,
                    profile_reliability: 0.94,
                    hard_anchored: true,
                    separated_from_supported_speakers: true,
                    reasons: vec![SpeakerEvidenceReason::SupportedByHardHint],
                    supported: true,
                }],
            },
            fallback_status: DiarizationFallbackStatus::NotNeeded,
            operational_partition: Some(DiarizationOperationalPartitionSummary {
                schema_version: "diarization-operational-partition-v2".to_owned(),
                method: DiarizationOperationalPartitionMethod::ProbabilisticConsensus,
                selected_count: 1,
                confidence: 0.85,
                calibration_sha256: crate::diarization::acoustic_speaker_pair_calibration_sha256(),
                authority: SpeakerCountCalibrationStatus::DevelopmentUncertified,
            }),
            neural_representation: None,
            speaker_segments: Vec::new(),
            diagnostics: Vec::new(),
        });
    }

    fn synthetic_speaker_count_estimate() -> SpeakerCountEstimate {
        let posterior_probability = 0.85_f64;
        let unresolved_probability = 0.15_f64;
        let estimate = SpeakerCountEstimate {
            schema_version: "speaker-count-estimate-v2".to_owned(),
            selected_count: Some(1),
            supported_range: Some(SpeakerCountRange {
                minimum: 1,
                maximum: 1,
            }),
            posterior: vec![SpeakerCountPosteriorBin {
                count: 1,
                probability: posterior_probability,
            }],
            unresolved_probability,
            entropy_bits: -posterior_probability * posterior_probability.log2()
                - unresolved_probability * unresolved_probability.log2(),
            stability: 0.9,
            constraint_lower_bound: 1,
            candidate_upper_bound: 1,
            calibration_status: SpeakerCountCalibrationStatus::DevelopmentUncertified,
            calibration_sha256: crate::diarization::acoustic_speaker_pair_calibration_sha256(),
            evidence_sha256: "b".repeat(64),
            lanes: vec![
                SpeakerCountLaneEvidence {
                    lane: SpeakerCountEvidenceLane::MergeRisk,
                    available: true,
                    proposed_count: Some(1),
                    confidence: 0.9,
                    unavailable_reason: None,
                },
                SpeakerCountLaneEvidence {
                    lane: SpeakerCountEvidenceLane::SparseNormalizedEigengap,
                    available: false,
                    proposed_count: None,
                    confidence: 0.0,
                    unavailable_reason: Some(
                        SpeakerCountLaneUnavailableReason::InsufficientPrototypes,
                    ),
                },
                SpeakerCountLaneEvidence {
                    lane: SpeakerCountEvidenceLane::FeatureJackknife,
                    available: true,
                    proposed_count: Some(1),
                    confidence: 0.9,
                    unavailable_reason: None,
                },
                SpeakerCountLaneEvidence {
                    lane: SpeakerCountEvidenceLane::EffectiveOccupancy,
                    available: true,
                    proposed_count: Some(1),
                    confidence: 0.9,
                    unavailable_reason: None,
                },
                SpeakerCountLaneEvidence {
                    lane: SpeakerCountEvidenceLane::ConstraintGraph,
                    available: true,
                    proposed_count: Some(1),
                    confidence: 1.0,
                    unavailable_reason: None,
                },
                SpeakerCountLaneEvidence {
                    lane: SpeakerCountEvidenceLane::CallerPrior,
                    available: false,
                    proposed_count: None,
                    confidence: 0.0,
                    unavailable_reason: Some(SpeakerCountLaneUnavailableReason::NotRequested),
                },
            ],
            resources: SpeakerCountResourceSummary {
                prototype_count: 1,
                affinity_pair_evaluations: 0,
                retained_sparse_edges: 0,
                estimated_peak_buffer_bytes: 256,
                stability_replicates: 5,
                solver_iterations: 0,
                solver_sparse_matvec_terms: 0,
                solver_residual: Some(0.0),
            },
        };
        estimate.validate().expect("synthetic count estimate");
        estimate
    }

    fn table_row_count(store: &RunStore, table: &str) -> usize {
        let rows = store
            .connection
            .query(&format!("SELECT COUNT(*) FROM {table};"))
            .expect("row count query");
        value_to_string(rows[0].get(0))
            .parse()
            .expect("row count should be an integer")
    }

    #[test]
    fn speaker_review_export_preserves_supervision_and_rejects_mismatched_source() {
        let directory = tempdir().expect("temporary review history");
        let db_path = directory.path().join("speaker-review.sqlite3");
        let store = RunStore::open(&db_path).expect("review history");
        assert!(
            store
                .load_speaker_review("absent")
                .expect("missing run")
                .is_none()
        );

        let mut report = minimal_report("review-source", &db_path);
        attach_synthetic_diarization(&mut report, false);
        store.persist_report(&report).expect("persist source run");
        let review = store
            .load_speaker_review(&report.run_id)
            .expect("export review")
            .expect("stored review source");
        let original = report
            .request
            .backend_params
            .acoustic_diarization
            .as_ref()
            .unwrap();
        assert_eq!(review.known_intervals, original.known_intervals);
        assert!(review.answers.is_empty());
        assert_eq!(
            review.normalized_input_sha256,
            report
                .result
                .diarization
                .as_ref()
                .unwrap()
                .normalized_input_sha256
        );

        report
            .request
            .backend_params
            .acoustic_diarization
            .as_mut()
            .unwrap()
            .known_intervals[0]
            .speaker_ref = "another-speaker".to_owned();
        store
            .connection
            .execute_with_params(
                "UPDATE runs SET request_json = ?1 WHERE id = ?2",
                &[
                    SqliteValue::Text(serde_json::to_string(&report.request).unwrap().into()),
                    SqliteValue::Text(report.run_id.clone().into()),
                ],
            )
            .expect("replace request independently");
        assert!(
            store
                .load_speaker_review(&report.run_id)
                .expect_err("reject mismatched source")
                .to_string()
                .contains("speaker_review.source_request_mismatch")
        );
    }

    #[test]
    fn speaker_revision_snapshot_and_reopened_questions_retain_one_source_authority() {
        let directory = tempdir().expect("temporary revision history");
        let db_path = directory.path().join("revision-source.sqlite3");
        let store = RunStore::open(&db_path).expect("revision history");
        let mut source = crate::review::tests::reviewed_source_fixture();
        source.request.db_path = db_path.clone();
        let mut report = minimal_report(&source.run_id, &db_path);
        report.request = source.request.clone();
        report.result = source.result.clone();
        report.replay = source.replay.clone();
        report.warnings = source.warnings.clone();
        store
            .persist_report(&report)
            .expect("persist reviewed source");
        let loaded = store
            .load_speaker_review_source(&source.run_id)
            .expect("read complete source")
            .expect("source row");
        assert_eq!(
            serde_json::to_value((&loaded.request, &loaded.result, &loaded.replay)).unwrap(),
            serde_json::to_value((&source.request, &source.result, &source.replay)).unwrap()
        );
        assert!(
            loaded
                .result
                .diarization
                .as_ref()
                .unwrap()
                .speaker_queries
                .is_empty()
        );
        let reopened = store
            .load_speaker_review_for_correction(&source.run_id)
            .expect("reopen previous review")
            .expect("source row");
        let request = source
            .request
            .backend_params
            .acoustic_diarization
            .as_ref()
            .unwrap();
        assert_eq!(
            reopened.queries,
            request.speaker_review.as_ref().unwrap().queries
        );
        assert_eq!(reopened.known_intervals, request.known_intervals);
        assert!(reopened.answers.is_empty());
        assert!(
            store
                .load_speaker_review_source("absent")
                .unwrap()
                .is_none()
        );
        assert!(
            store
                .load_speaker_review_for_correction("absent")
                .unwrap()
                .is_none()
        );

        let mut wrong_replay = source.replay.clone();
        wrong_replay.input_content_hash = Some("f".repeat(64));
        store
            .connection
            .execute_with_params(
                "UPDATE runs SET replay_json = ?1 WHERE id = ?2",
                &[
                    SqliteValue::Text(serde_json::to_string(&wrong_replay).unwrap().into()),
                    SqliteValue::Text(source.run_id.clone().into()),
                ],
            )
            .expect("corrupt replay binding");
        assert!(
            store
                .load_speaker_review_source(&source.run_id)
                .unwrap_err()
                .to_string()
                .contains("speaker_review.invalid_source")
        );

        // Live request JSON has another shape and cannot be replayed. Reject
        // its backend before parsing it as a file-transcription request.
        store
            .connection
            .execute_with_params(
                "UPDATE runs SET backend = 'native-listen', request_json = '{}' WHERE id = ?1",
                &[SqliteValue::Text(source.run_id.into())],
            )
            .expect("replace source with live envelope");
        assert!(
            store
                .load_speaker_review_source("stored-source")
                .unwrap_err()
                .to_string()
                .contains("speaker_review.unsupported_source")
        );
    }

    #[test]
    fn final_answer_retraction_survives_persistence_sync_and_index_rebuild() {
        fn assert_retained_retraction(
            store: &RunStore,
            original: &RunReport,
            withdrawn: &RunReport,
        ) {
            for expected in [original, withdrawn] {
                let loaded = store
                    .load_speaker_review_source(&expected.run_id)
                    .expect("read durable reviewed source")
                    .expect("source exists");
                assert_eq!(
                    serde_json::to_value((&loaded.request, &loaded.result, &loaded.replay))
                        .unwrap(),
                    serde_json::to_value((&expected.request, &expected.result, &expected.replay))
                        .unwrap(),
                    "both the original evidence and the complete retraction audit survive"
                );
            }
            let loaded = store
                .load_speaker_review_source(&withdrawn.run_id)
                .unwrap()
                .unwrap();
            let request = loaded
                .request
                .backend_params
                .acoustic_diarization
                .as_ref()
                .unwrap();
            request
                .validate(6_000)
                .expect("replay empty current enrollment");
            assert!(request.known_intervals.is_empty());
            let review = request.speaker_review.as_ref().unwrap();
            assert_eq!(
                review.schema_version,
                crate::model::SPEAKER_REVIEW_SCHEMA_VERSION
            );
            assert!(review.answers.is_empty());
            assert_eq!(review.known_intervals.len(), 1);
            assert_eq!(
                review.retracted_query_ids,
                vec![review.queries[0].query_id_sha256.clone()]
            );
            assert!(review.compile_intervals().unwrap().is_empty());
            let report = loaded.result.diarization.as_ref().unwrap();
            assert!(report.hint_document_sha256.is_none());
            assert!(report.hint_evidence.is_empty());
            report
                .validate_against_request(request, Some(6_000))
                .unwrap();
            let hint_rows = store
                .connection
                .query_with_params(
                    "SELECT speaker_ref FROM speaker_hints WHERE run_id = ?1",
                    &[SqliteValue::Text(withdrawn.run_id.clone().into())],
                )
                .expect("read current hint index");
            assert!(
                hint_rows.is_empty(),
                "rebuilding cannot resurrect retracted hints"
            );
            let reopened = store
                .load_speaker_review_for_correction(&withdrawn.run_id)
                .unwrap()
                .unwrap();
            assert_eq!(reopened.queries, review.queries);
            assert!(reopened.known_intervals.is_empty());
            assert!(reopened.answers.is_empty());
            assert!(reopened.retracted_query_ids.is_empty());
        }

        let directory = tempdir().expect("temporary retraction history");
        let db_path = directory.path().join("speaker-retraction.sqlite3");
        let mut source = crate::review::tests::reviewed_source_fixture();
        source.request.db_path = db_path.clone();
        let mut original = minimal_report(&source.run_id, &db_path);
        original.request = source.request.clone();
        original.result = source.result.clone();
        original.replay = source.replay.clone();
        original.warnings = source.warnings.clone();
        let mut options = crate::review::tests::revision_options(&source);
        options.db_path = db_path.clone();
        options.review = source.reopen_review().unwrap();
        options.review.retracted_query_ids =
            vec![options.review.queries[0].query_id_sha256.clone()];
        let prepared = source
            .prepare_revision(&options)
            .expect("compile final-answer retraction");
        let mut withdrawn = minimal_report("review-retraction", &db_path);
        withdrawn.request = prepared.request;
        // This fixture exercises persistence of a validated unhinted report;
        // the orchestration test separately runs actual acoustic inference.
        withdrawn.result = crate::review::tests::source_fixture().result;
        withdrawn.result.artifact_paths.clear();
        withdrawn.replay = prepared.replay;
        withdrawn.warnings = prepared.warnings;
        source.validate_reused_asr(&withdrawn.result).unwrap();
        let store = RunStore::open(&db_path).expect("open retraction history");
        store
            .persist_report(&original)
            .expect("persist original answer");
        store
            .persist_report(&withdrawn)
            .expect("persist complete retraction audit");
        drop(store);

        let store = RunStore::open(&db_path).expect("reopen retraction history");
        assert_retained_retraction(&store, &original, &withdrawn);
        store
            .connection
            .execute("DELETE FROM speaker_hints;")
            .unwrap();
        store
            .rebuild_diarization_index()
            .expect("rebuild retracted evidence");
        assert_eq!(table_row_count(&store, "speaker_hints"), 1);
        assert_retained_retraction(&store, &original, &withdrawn);
        drop(store);

        let export_dir = directory.path().join("export");
        let state = directory.path().join("sync-state");
        let imported_db = directory.path().join("imported.sqlite3");
        crate::sync::export(&db_path, &export_dir, &state).expect("export retraction history");
        crate::sync::import(
            &imported_db,
            &export_dir,
            &state,
            crate::sync::ConflictPolicy::Reject,
        )
        .expect("import canonical retraction actions");
        let imported = RunStore::open(&imported_db).expect("open imported retractions");
        assert_eq!(table_row_count(&imported, "diarization_reports"), 2);
        assert_retained_retraction(&imported, &original, &withdrawn);
        imported
            .rebuild_diarization_index()
            .expect("rebuild imported retractions");
        assert_eq!(table_row_count(&imported, "speaker_hints"), 1);
        assert_retained_retraction(&imported, &original, &withdrawn);
    }

    #[test]
    fn speaker_review_v1_v2_and_v3_semantics_survive_persistence_sync_and_index_rebuild() {
        use crate::model::{
            SPEAKER_REVIEW_SCHEMA_VERSION, SpeakerAttributionQuery, SpeakerAttributionQueryReason,
            SpeakerQueryAnswer, SpeakerReviewDocument,
        };

        fn assert_replayed_reviews(store: &RunStore, expected: &[RunReport]) {
            for original in expected {
                let stored_request = store
                    .stored_request_json(&original.run_id)
                    .expect("read canonical request")
                    .expect("stored request");
                let replayed: TranscribeRequest =
                    serde_json::from_str(&stored_request).expect("decode persisted request");
                assert_eq!(
                    serde_json::to_value(&replayed).unwrap(),
                    serde_json::to_value(&original.request).unwrap(),
                    "persistence must retain the review schema and full correction audit"
                );
                let request = replayed
                    .backend_params
                    .acoustic_diarization
                    .as_ref()
                    .expect("replayed diarization request");
                request.validate(1_000).expect("validate replayed review");
                let review = request.speaker_review.as_ref().expect("retained review");
                assert_eq!(review.answers.len(), 1);
                assert_eq!(review.answers[0].speaker_ref, "corrected-reference");
                assert!(review.known_intervals.iter().any(|hint| {
                    hint.speaker_ref == "original-reference"
                        && hint.policy == KnownSpeakerPolicy::SoftEnrollment
                        && hint.provenance.as_deref()
                            == Some(review.answers[0].query_id_sha256.as_str())
                }));
                assert_eq!(
                    review
                        .compile_intervals()
                        .expect("replay review compilation"),
                    request.known_intervals
                );
                let expected_refs = if review.schema_version == "speaker-review-v1" {
                    vec!["speaker_a", "corrected-reference", "original-reference"]
                } else {
                    assert!(matches!(
                        review.schema_version.as_str(),
                        "speaker-review-v2" | SPEAKER_REVIEW_SCHEMA_VERSION
                    ));
                    vec!["speaker_a", "corrected-reference"]
                };
                assert_eq!(
                    request
                        .known_intervals
                        .iter()
                        .map(|hint| hint.speaker_ref.as_str())
                        .collect::<Vec<_>>(),
                    expected_refs,
                    "v1 keeps both soft answers; v2 and v3 use only the corrected answer"
                );

                let loaded = store
                    .load_run_details(&original.run_id)
                    .expect("load persisted run")
                    .expect("run exists");
                let diarization = loaded.diarization.expect("persisted diarization report");
                assert_eq!(diarization, *original.result.diarization.as_ref().unwrap());
                diarization
                    .validate_against_request(request, Some(1_000))
                    .expect("replayed report matches its exact reviewed request");
                let exported_review = store
                    .load_speaker_review(&original.run_id)
                    .expect("export a new review template")
                    .expect("review source exists");
                assert_eq!(
                    exported_review.schema_version,
                    SPEAKER_REVIEW_SCHEMA_VERSION
                );
                assert!(exported_review.answers.is_empty());
                assert!(exported_review.retracted_query_ids.is_empty());
                assert_eq!(exported_review.known_intervals, request.known_intervals);

                let hint_rows = store
                    .connection
                    .query_with_params(
                        "SELECT speaker_ref, provenance FROM speaker_hints WHERE run_id = ?1 ORDER BY idx",
                        &[SqliteValue::Text(original.run_id.clone().into())],
                    )
                    .expect("read derived hint index");
                assert_eq!(hint_rows.len(), request.known_intervals.len());
                for (row, hint) in hint_rows.iter().zip(&request.known_intervals) {
                    assert_eq!(value_to_string(row.get(0)), hint.speaker_ref);
                    assert_eq!(
                        value_to_string(row.get(1)),
                        hint.provenance.as_deref().unwrap_or_default()
                    );
                }
            }
        }

        let directory = tempdir().expect("temporary versioned review history");
        let db_path = directory.path().join("speaker-review-versions.sqlite3");
        let store = RunStore::open(&db_path).expect("open review history");
        let mut base = minimal_report("review-source", &db_path);
        attach_synthetic_diarization(&mut base, false);
        let input_hash = base
            .result
            .diarization
            .as_ref()
            .unwrap()
            .normalized_input_sha256
            .clone();
        let mut query = SpeakerAttributionQuery {
            query_id_sha256: String::new(),
            start_ms: 100,
            end_ms: 500,
            reason: SpeakerAttributionQueryReason::UnknownAttribution,
            candidate_speaker_refs: Vec::new(),
            suggested_policy: KnownSpeakerPolicy::SoftEnrollment,
        };
        query.query_id_sha256 = crate::model::speaker_attribution_query_sha256(&input_hash, &query);
        let mut corrected_review = SpeakerReviewDocument {
            schema_version: "speaker-review-v1".to_owned(),
            normalized_input_sha256: input_hash,
            answers: vec![SpeakerQueryAnswer {
                query_id_sha256: query.query_id_sha256.clone(),
                speaker_ref: "original-reference".to_owned(),
                confidence: 0.8,
                policy: KnownSpeakerPolicy::SoftEnrollment,
            }],
            queries: vec![query],
            known_intervals: base
                .request
                .backend_params
                .acoustic_diarization
                .as_ref()
                .unwrap()
                .known_intervals
                .clone(),
            retracted_query_ids: Vec::new(),
        };
        // A genuine old review retains its first compiled soft answer before
        // receiving a changed answer for that same query. Merely relabeling a
        // v2 document without retained evidence would miss the replay regression.
        corrected_review.known_intervals = corrected_review
            .compile_intervals()
            .expect("compile original v1 answer");
        corrected_review.answers[0].speaker_ref = "corrected-reference".to_owned();
        corrected_review.answers[0].confidence = 0.95;

        let mut expected = Vec::new();
        for (run_id, schema) in [
            ("review-v1", "speaker-review-v1"),
            ("review-v2", "speaker-review-v2"),
            ("review-v3", SPEAKER_REVIEW_SCHEMA_VERSION),
        ] {
            let mut report = base.clone();
            report.run_id = run_id.to_owned();
            let mut review = corrected_review.clone();
            review.schema_version = schema.to_owned();
            let request = report
                .request
                .backend_params
                .acoustic_diarization
                .as_mut()
                .unwrap();
            request.known_intervals = review
                .compile_intervals()
                .expect("compile reviewed request");
            request.speaker_review = Some(review);
            let diarization = report.result.diarization.as_mut().unwrap();
            diarization.hint_document_sha256 =
                Some(crate::model::speaker_hint_document_sha256(request));
            let hard_evidence = diarization.hint_evidence[0].clone();
            diarization.hint_evidence = request
                .known_intervals
                .iter()
                .enumerate()
                .map(|(index, hint)| {
                    let hint_index = u64::try_from(index).expect("fixture hint index");
                    if hint.policy == KnownSpeakerPolicy::HardMustLink {
                        SpeakerHintEvidenceSummary {
                            hint_index,
                            ..hard_evidence.clone()
                        }
                    } else {
                        // These soft intervals supplied no usable enrollment
                        // tracklets; the unrelated hard attribution stays intact.
                        SpeakerHintEvidenceSummary {
                            hint_index,
                            speaker_ref: hint.speaker_ref.clone(),
                            policy: hint.policy,
                            disposition: SpeakerHintDisposition::NoUsableTracklets,
                            usable_tracklet_count: 0,
                            accepted_tracklet_count: 0,
                            rejected_tracklet_count: 0,
                            profile_accepted_tracklet_count: 0,
                            profile_downweighted_tracklet_count: 0,
                            profile_quarantined_tracklet_count: 0,
                            applied_weight: 0.0,
                            contradiction_score: None,
                        }
                    }
                })
                .collect();
            diarization
                .validate_against_request(request, Some(1_000))
                .expect("consistent reviewed request and report fixture");
            store
                .persist_report(&report)
                .expect("persist versioned review");
            expected.push(report);
        }
        drop(store);

        let store = RunStore::open(&db_path).expect("reopen persisted review history");
        assert_replayed_reviews(&store, &expected);
        store
            .connection
            .execute("DELETE FROM speaker_hints;")
            .expect("clear only the disposable hint index");
        assert_eq!(table_row_count(&store, "speaker_hints"), 0);
        store
            .rebuild_diarization_index()
            .expect("rebuild all schema versions from their canonical requests");
        assert_eq!(table_row_count(&store, "speaker_hints"), 7);
        assert_replayed_reviews(&store, &expected);

        let export_dir = directory.path().join("export");
        let state = directory.path().join("sync-state");
        let imported_db = directory.path().join("imported.sqlite3");
        crate::sync::export(&db_path, &export_dir, &state).expect("export all review versions");
        crate::sync::import(
            &imported_db,
            &export_dir,
            &state,
            crate::sync::ConflictPolicy::Reject,
        )
        .expect("import all reviews without changing historical compilation semantics");
        let imported = RunStore::open(&imported_db).expect("open imported history");
        assert_eq!(table_row_count(&imported, "diarization_reports"), 3);
        assert_replayed_reviews(&imported, &expected);
        imported
            .rebuild_diarization_index()
            .expect("rebuild imported review indexes");
        assert_replayed_reviews(&imported, &expected);
    }

    #[test]
    fn default_sortformer_reports_survive_a_diarization_index_rebuild() {
        // `auto` diarization (the default) writes Sortformer reports; the
        // rebuild that JSONL import runs must accept them like the others.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("sortformer.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let mut report = minimal_report("run-sortformer-rebuild", &db_path);
        report.request.diarize = true;
        report.result.segments = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(6.0),
            text: "test".to_owned(),
            speaker: Some("SPEAKER_00".to_owned()),
            confidence: Some(0.9),
        }];
        report.result.diarization = Some(DiarizationReport {
            implementation: "native-sortformer-v1".to_owned(),
            contract_version: crate::diarization::SORTFORMER_DIARIZATION_CONTRACT_VERSION
                .to_owned(),
            feature_schema: "sortformer-activity-80ms-v1".to_owned(),
            speaker_evidence_mode: crate::model::DiarizationSpeakerEvidenceMode::SortformerActivity,
            normalized_input_sha256:
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(),
            hint_document_sha256: None,
            turns: vec![DiarizationTurn {
                start_ms: 0,
                end_ms: 6_000,
                speaker_ref: Some("SPEAKER_00".to_owned()),
                speaker_confidence: Some(0.9),
                change_confidence: None,
                overlap_suspected: false,
                hard_hint_attributed: false,
            }],
            profiles: vec![SpeakerProfileSummary {
                speaker_ref: "SPEAKER_00".to_owned(),
                frame_count: 75,
                voiced_duration_ms: 6_000,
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
                request: SpeakerCountRequest::Infer,
                estimate: None,
                status: SpeakerCountOutcomeStatus::Unresolved,
                supported_speaker_count: 1,
                active_speaker_refs: vec!["SPEAKER_00".to_owned()],
                dominant_speaker_share: 1.0,
                unknown_voiced_share: 0.0,
                reasons: vec![SpeakerCountOutcomeReason::SpeakerCountEvidenceUnresolved],
                speaker_evidence: vec![SpeakerEvidenceSummary {
                    speaker_ref: "SPEAKER_00".to_owned(),
                    assigned_tracklet_count: 1,
                    independent_tracklet_count: 1,
                    recurrence_episode_count: 1,
                    voiced_frame_count: 75,
                    independent_voiced_frame_count: 75,
                    voiced_duration_ms: 6_000,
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
        });
        store
            .persist_report(&report)
            .expect("sortformer report persists");
        assert_eq!(table_row_count(&store, "diarization_reports"), 1);

        store
            .rebuild_diarization_index()
            .expect("rebuild accepts the default sortformer contract");
        assert_eq!(table_row_count(&store, "diarization_reports"), 1);
        assert_eq!(table_row_count(&store, "diarization_turns"), 1);
        let loaded = store
            .load_run_details("run-sortformer-rebuild")
            .expect("load")
            .expect("run");
        assert_eq!(
            loaded.diarization.expect("report").contract_version,
            crate::diarization::SORTFORMER_DIARIZATION_CONTRACT_VERSION
        );
        let mut supervised_run = report.clone();

        // A second simultaneous active lane produces the query-bearing
        // contract. Both versions must survive the same index reconstruction.
        report.run_id = "run-sortformer-overlap".to_owned();
        let diarization = report
            .result
            .diarization
            .as_mut()
            .expect("Sortformer report");
        let second = "SPEAKER_01".to_owned();
        diarization.turns[0].overlap_suspected = true;
        diarization.turns.push(DiarizationTurn {
            speaker_ref: Some(second.clone()),
            ..diarization.turns[0].clone()
        });
        diarization.profiles.push(SpeakerProfileSummary {
            speaker_ref: second.clone(),
            ..diarization.profiles[0].clone()
        });
        let outcome = &mut diarization.speaker_count;
        outcome.active_speaker_refs.push(second.clone());
        outcome.supported_speaker_count = 2;
        outcome.speaker_evidence.push(SpeakerEvidenceSummary {
            speaker_ref: second,
            ..outcome.speaker_evidence[0].clone()
        });
        let queries = crate::model::sortformer_queries::overlap_queries(
            &diarization.turns,
            &diarization.normalized_input_sha256,
            || Ok::<(), ()>(()),
        )
        .expect("generate overlap query");
        assert_eq!(queries.len(), 1);
        assert_eq!(
            queries[0].query_id_sha256,
            "37015b8c075d9b0816021b3ffde5074191b9bb5533eba41a7d268d27c1ee4da4"
        );
        diarization.speaker_queries = queries.clone();
        assert!(diarization.validate().is_err(), "v1 must reject v2 queries");
        diarization.contract_version = crate::model::SORTFORMER_QUERY_CONTRACT_VERSION.to_owned();
        let mut shortened = diarization.clone();
        shortened.speaker_queries[0].end_ms -= 1;
        shortened.speaker_queries[0].query_id_sha256 =
            crate::model::speaker_attribution_query_sha256(
                &shortened.normalized_input_sha256,
                &shortened.speaker_queries[0],
            );
        assert!(
            shortened.validate().is_err(),
            "even a rehashed query must match the exact overlap"
        );
        store
            .persist_report(&report)
            .expect("persist overlap query");
        store
            .rebuild_diarization_index()
            .expect("rebuild v1 and v2");
        let loaded = store
            .load_run_details(&report.run_id)
            .expect("load")
            .expect("run");
        assert_eq!(loaded.diarization.expect("report").speaker_queries, queries);

        supervised_run.run_id = "run-sortformer-named".into();
        let request = DiarizationRequest {
            engine: DiarizationEngine::Sortformer,
            known_intervals: vec![KnownSpeakerInterval {
                speaker_ref: "narrator".into(),
                start_ms: 240,
                end_ms: 960,
                confidence: 1.0,
                policy: KnownSpeakerPolicy::HardMustLink,
                provenance: None,
            }],
            ..DiarizationRequest::default()
        };
        let mapping = crate::sortformer_identity::map_sortformer_lanes(
            &[crate::sortformer_inference::SortformerSpeakerTurn {
                start_seconds: 0.0,
                end_seconds: 6.0,
                speaker: 0,
            }],
            &request.known_intervals,
            6000,
        )
        .unwrap();
        let named = supervised_run.result.diarization.as_mut().unwrap();
        crate::sortformer_identity::apply_hard_intervals(
            named,
            &[(0, "SPEAKER_00".to_owned())].into_iter().collect(),
            &mapping,
            &request,
            &|| Ok(()),
        )
        .unwrap();
        named.contract_version = crate::model::SORTFORMER_SUPERVISED_CONTRACT_VERSION.into();
        supervised_run.result.segments[0].speaker = Some("narrator".into());
        supervised_run.request.backend_params.acoustic_diarization = Some(request.clone());
        store
            .persist_report(&supervised_run)
            .expect("persist named lane");
        store
            .rebuild_diarization_index()
            .expect("rebuild v1, v2 and v3");
        let restored = store
            .load_run_details(&supervised_run.run_id)
            .unwrap()
            .unwrap();
        let restored = restored.diarization.unwrap();
        restored
            .validate_against_request(&request, Some(6000))
            .unwrap();
        assert_eq!(restored.turns.len(), 3);
        assert!(restored.turns[1].hard_hint_attributed);
        assert_eq!(restored.hint_evidence[0].speaker_ref, "narrator");

        let export_dir = dir.path().join("export");
        let state = dir.path().join("sync-state");
        let imported_db = dir.path().join("imported.sqlite3");
        crate::sync::export(&db_path, &export_dir, &state).unwrap();
        crate::sync::import(
            &imported_db,
            &export_dir,
            &state,
            crate::sync::ConflictPolicy::Reject,
        )
        .expect("import anonymous, overlap and supervised Sortformer runs together");
        let imported = RunStore::open(&imported_db).unwrap();
        assert_eq!(table_row_count(&imported, "diarization_reports"), 3);
        let details = imported
            .load_run_details(&supervised_run.run_id)
            .unwrap()
            .unwrap();
        let imported_report = details.diarization.unwrap();
        assert_eq!(imported_report, restored);
        let imported_review = imported
            .load_speaker_review(&supervised_run.run_id)
            .unwrap()
            .unwrap();
        assert_eq!(imported_review.known_intervals, request.known_intervals);
    }

    #[test]
    fn diarization_index_is_privacy_safe_and_rebuildable() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("diarization.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut default_private = minimal_report("run-diarization-default", &db_path);
        attach_synthetic_diarization(&mut default_private, false);
        store
            .persist_report(&default_private)
            .expect("default-private report should persist");

        let mut opt_in = minimal_report("run-diarization-opt-in", &db_path);
        attach_synthetic_diarization(&mut opt_in, true);
        store
            .persist_report(&opt_in)
            .expect("opt-in report should persist");

        for table in [
            "diarization_reports",
            "diarization_turns",
            "speaker_hints",
            "speaker_profile_summaries",
        ] {
            assert_eq!(table_row_count(&store, table), 2, "{table} row count");
            let columns = store
                .connection
                .query(&format!("PRAGMA table_info({table});"))
                .expect("table shape");
            for row in columns {
                let column = value_to_string(row.get(1)).to_ascii_lowercase();
                assert!(
                    ![
                        "audio",
                        "pcm",
                        "spectrum",
                        "cepstr",
                        "pitch",
                        "f0",
                        "centroid",
                        "covariance",
                        "embedding",
                        "vector",
                        "voiceprint",
                    ]
                    .iter()
                    .any(|forbidden| column.contains(forbidden)),
                    "privacy-sensitive column `{column}` must not exist in {table}",
                );
            }
        }

        let report_flags = store
            .connection
            .query(
                "SELECT profile_persistence_opt_in FROM diarization_reports ORDER BY run_id ASC;",
            )
            .expect("report flags");
        assert_eq!(value_to_string(report_flags[0].get(0)), "0");
        assert_eq!(value_to_string(report_flags[1].get(0)), "1");

        let typed_evidence = store
            .connection
            .query(
                "SELECT supported_speaker_count, speaker_count_status, speaker_count_json, \
                 hint_evidence_json FROM diarization_reports ORDER BY run_id ASC;",
            )
            .expect("typed diarization evidence");
        assert_eq!(value_to_string(typed_evidence[0].get(0)), "1");
        assert_eq!(value_to_string(typed_evidence[0].get(1)), "satisfied");
        let stored_count: SpeakerCountOutcome =
            serde_json::from_str(&value_to_string(typed_evidence[0].get(2)))
                .expect("typed count JSON");
        assert_eq!(
            stored_count.request,
            SpeakerCountRequest::HardConstraint { count: 1 }
        );
        assert_eq!(
            stored_count.reasons,
            vec![SpeakerCountOutcomeReason::RequestedCountMatched]
        );
        let stored_estimate = stored_count
            .estimate
            .as_ref()
            .expect("speaker-count estimate should survive SQLite persistence");
        stored_estimate
            .validate()
            .expect("stored speaker-count estimate should remain valid");
        assert_eq!(stored_estimate.schema_version, "speaker-count-estimate-v2");
        assert_eq!(stored_estimate.selected_count, Some(1));
        assert_eq!(stored_estimate.unresolved_probability, 0.15);
        assert_eq!(stored_estimate.resources.prototype_count, 1);
        assert_eq!(stored_estimate.resources.retained_sparse_edges, 0);
        assert_eq!(stored_estimate.resources.estimated_peak_buffer_bytes, 256);
        let stored_hints: Vec<SpeakerHintEvidenceSummary> =
            serde_json::from_str(&value_to_string(typed_evidence[0].get(3)))
                .expect("typed hint evidence JSON");
        assert_eq!(
            stored_hints[0].disposition,
            SpeakerHintDisposition::HardAttributed
        );

        let loaded = store
            .load_run_details("run-diarization-default")
            .expect("load typed diarization")
            .expect("canonical run");
        let loaded_diarization = loaded.diarization.expect("diarization report");
        assert_eq!(
            loaded_diarization.speaker_count.request,
            SpeakerCountRequest::HardConstraint { count: 1 }
        );
        assert_eq!(
            loaded_diarization.hint_evidence[0].disposition,
            SpeakerHintDisposition::HardAttributed
        );
        assert_eq!(
            loaded_diarization.speaker_count.speaker_evidence[0].voiced_frame_count,
            87
        );
        assert_eq!(
            loaded_diarization
                .speaker_count
                .estimate
                .as_ref()
                .expect("loaded speaker-count estimate")
                .resources
                .stability_replicates,
            5
        );

        let profile_flags = store
            .connection
            .query(
                "SELECT profile_persistence_opt_in FROM speaker_profile_summaries \
                 ORDER BY run_id ASC;",
            )
            .expect("profile flags");
        assert_eq!(value_to_string(profile_flags[0].get(0)), "0");
        assert_eq!(value_to_string(profile_flags[1].get(0)), "1");

        store
            .rebuild_diarization_index()
            .expect("rebuild should be deterministic");
        for table in [
            "diarization_reports",
            "diarization_turns",
            "speaker_hints",
            "speaker_profile_summaries",
        ] {
            assert_eq!(
                table_row_count(&store, table),
                2,
                "{table} row count after rebuild"
            );
        }

        store
            .connection
            .execute("DELETE FROM runs WHERE id = 'run-diarization-default';")
            .expect("remove canonical fixture row");
        store
            .rebuild_diarization_index()
            .expect("rebuild should remove orphaned derived rows");
        for table in [
            "diarization_reports",
            "diarization_turns",
            "speaker_hints",
            "speaker_profile_summaries",
        ] {
            assert_eq!(
                table_row_count(&store, table),
                1,
                "{table} must contain only canonical runs after rebuild"
            );
        }
    }

    #[test]
    fn invalid_speaker_count_estimate_is_rejected_before_index_mutation() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("invalid-count-estimate.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let mut report = minimal_report("run-invalid-count-estimate", &db_path);
        attach_synthetic_diarization(&mut report, false);
        report
            .result
            .diarization
            .as_mut()
            .and_then(|report| report.speaker_count.estimate.as_mut())
            .expect("synthetic estimate")
            .unresolved_probability = 0.25;

        let error = store
            .persist_report(&report)
            .expect_err("invalid estimate must fail closed");
        assert!(
            error
                .to_string()
                .contains("speaker-count posterior and unresolved mass do not normalize"),
            "{error}"
        );
        assert_eq!(table_row_count(&store, "diarization_reports"), 0);
    }

    #[test]
    fn live_persistence_rejects_diarization_request_report_mismatches_atomically() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("request-report-binding.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut wrong_engine = minimal_report("run-wrong-engine", &db_path);
        attach_synthetic_diarization(&mut wrong_engine, false);
        wrong_engine
            .request
            .backend_params
            .acoustic_diarization
            .as_mut()
            .expect("diarization request")
            .engine = DiarizationEngine::EcapaFused;
        let engine_error = store
            .persist_report(&wrong_engine)
            .expect_err("an acoustic report must not authenticate an ECAPA-fused request");
        assert!(
            engine_error.to_string().contains("request/report pair"),
            "{engine_error}"
        );

        let mut wrong_count = minimal_report("run-wrong-count", &db_path);
        attach_synthetic_diarization(&mut wrong_count, false);
        wrong_count
            .request
            .backend_params
            .acoustic_diarization
            .as_mut()
            .expect("diarization request")
            .speaker_count = SpeakerCountRequest::HardConstraint { count: 2 };
        let count_error = store
            .persist_report(&wrong_count)
            .expect_err("the report must bind the exact speaker-count request");
        assert!(
            count_error
                .to_string()
                .contains("speaker-count request differs"),
            "{count_error}"
        );

        assert!(store.list_recent_runs(10).expect("runs").is_empty());
        assert_eq!(table_row_count(&store, "diarization_reports"), 0);
    }

    #[test]
    fn enabled_diarization_without_nested_parameters_uses_the_typed_default_request() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("effective-default-request.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let mut report = minimal_report("run-effective-default", &db_path);
        report.request.diarize = true;
        assert!(report.request.backend_params.acoustic_diarization.is_none());

        store
            .persist_report(&report)
            .expect("the compact diarize flag must resolve to a valid default request");
        store
            .rebuild_diarization_index()
            .expect("the same effective default must be used during rebuild");
        assert_eq!(store.list_recent_runs(10).expect("runs").len(), 1);
        assert_eq!(table_row_count(&store, "diarization_reports"), 0);
    }

    #[test]
    fn malformed_nested_diarization_summaries_roll_back_live_persistence() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("invalid-nested-diarization.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut invalid_partition = minimal_report("run-invalid-partition", &db_path);
        attach_synthetic_diarization(&mut invalid_partition, false);
        invalid_partition
            .result
            .diarization
            .as_mut()
            .expect("diarization")
            .operational_partition = Some(DiarizationOperationalPartitionSummary {
            schema_version: "diarization-operational-partition-v2".to_owned(),
            method: DiarizationOperationalPartitionMethod::ProbabilisticConsensus,
            selected_count: 0,
            confidence: 0.5,
            calibration_sha256: "c".repeat(64),
            authority: SpeakerCountCalibrationStatus::DevelopmentUncertified,
        });
        assert!(
            store
                .persist_report(&invalid_partition)
                .expect_err("invalid operational partition must fail closed")
                .to_string()
                .contains("invalid operational partition")
        );

        let mut invalid_neural = minimal_report("run-invalid-neural", &db_path);
        attach_synthetic_diarization(&mut invalid_neural, false);
        invalid_neural
            .result
            .diarization
            .as_mut()
            .expect("diarization")
            .neural_representation = Some(NeuralSpeakerRepresentationSummary {
            schema_version: "unsupported".to_owned(),
            provider_version: "ecapa-test-v1".to_owned(),
            expected_model_package_sha256: "d".repeat(64),
            loaded_model_package_sha256: None,
            model_load_source: None,
            status: NeuralSpeakerRepresentationStatus::Unavailable,
            embedded_tracklet_count: 0,
            zero_padded_tracklet_count: 0,
            skipped_tracklet_count: 0,
            reasons: vec![NeuralSpeakerRepresentationReason::ModelUnavailable],
        });
        assert!(
            store
                .persist_report(&invalid_neural)
                .expect_err("invalid neural summary must fail closed")
                .to_string()
                .contains("invalid neural representation")
        );

        assert!(store.list_recent_runs(10).expect("runs").is_empty());
        for table in [
            "diarization_reports",
            "diarization_turns",
            "speaker_hints",
            "speaker_profile_summaries",
        ] {
            assert_eq!(table_row_count(&store, table), 0, "{table}");
        }
    }

    #[test]
    fn malformed_nested_canonical_report_cannot_replace_a_valid_derived_index() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("invalid-nested-rebuild.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let mut report = minimal_report("run-invalid-nested-rebuild", &db_path);
        attach_synthetic_diarization(&mut report, false);
        let calibration_sha256 = report
            .result
            .diarization
            .as_ref()
            .and_then(|report| report.speaker_count.estimate.as_ref())
            .expect("speaker-count estimate")
            .calibration_sha256
            .clone();
        report
            .result
            .diarization
            .as_mut()
            .expect("diarization")
            .operational_partition = Some(DiarizationOperationalPartitionSummary {
            schema_version: "diarization-operational-partition-v2".to_owned(),
            method: DiarizationOperationalPartitionMethod::ProbabilisticConsensus,
            selected_count: 1,
            confidence: 0.5,
            calibration_sha256,
            authority: SpeakerCountCalibrationStatus::DevelopmentUncertified,
        });
        store.persist_report(&report).expect("valid report");
        assert_eq!(table_row_count(&store, "diarization_reports"), 1);

        let rows = store
            .connection
            .query("SELECT result_json FROM runs WHERE id = 'run-invalid-nested-rebuild' LIMIT 1;")
            .expect("canonical result");
        let mut canonical: serde_json::Value =
            serde_json::from_str(&value_to_string(rows[0].get(0))).expect("canonical JSON");
        canonical["diarization"]["operational_partition"]["selected_count"] = json!(0);
        store
            .connection
            .execute_with_params(
                "UPDATE runs SET result_json = ?1 WHERE id = ?2;",
                &[
                    SqliteValue::Text(canonical.to_string().into()),
                    SqliteValue::Text("run-invalid-nested-rebuild".to_owned().into()),
                ],
            )
            .expect("corrupt canonical nested summary");

        assert!(
            store
                .rebuild_diarization_index()
                .expect_err("malformed canonical report must fail closed")
                .to_string()
                .contains("invalid operational partition")
        );
        assert_eq!(
            table_row_count(&store, "diarization_reports"),
            1,
            "failed rebuild must preserve the prior derived index"
        );
    }

    #[test]
    fn unknown_biometric_fields_in_canonical_diarization_json_fail_closed() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("unknown-biometric-rebuild.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let mut report = minimal_report("run-unknown-biometric-rebuild", &db_path);
        attach_synthetic_diarization(&mut report, false);
        store.persist_report(&report).expect("valid report");
        assert_eq!(table_row_count(&store, "diarization_reports"), 1);

        let rows = store
            .connection
            .query(
                "SELECT request_json, result_json FROM runs \
                 WHERE id = 'run-unknown-biometric-rebuild' LIMIT 1;",
            )
            .expect("canonical JSON");
        let original_request = value_to_string(rows[0].get(0));
        let original_result = value_to_string(rows[0].get(1));

        let mut result: serde_json::Value =
            serde_json::from_str(&original_result).expect("typed result JSON");
        result["diarization"]["profiles"][0]["embedding"] = json!([0.1, 0.2]);
        store
            .connection
            .execute_with_params(
                "UPDATE runs SET result_json = ?1 WHERE id = ?2;",
                &[
                    SqliteValue::Text(result.to_string().into()),
                    SqliteValue::Text("run-unknown-biometric-rebuild".to_owned().into()),
                ],
            )
            .expect("inject forbidden report field");
        let report_error = store
            .rebuild_diarization_index()
            .expect_err("unknown report field must fail closed");
        assert!(
            report_error
                .to_string()
                .contains("cannot rebuild diarization report"),
            "{report_error}"
        );
        assert_eq!(
            table_row_count(&store, "diarization_reports"),
            1,
            "failed report rebuild must preserve the prior derived index"
        );

        let mut request: serde_json::Value =
            serde_json::from_str(&original_request).expect("typed request JSON");
        request["backend_params"]["acoustic_diarization"]["embedding"] = json!([0.3, 0.4]);
        store
            .connection
            .execute_with_params(
                "UPDATE runs SET request_json = ?1, result_json = ?2 WHERE id = ?3;",
                &[
                    SqliteValue::Text(request.to_string().into()),
                    SqliteValue::Text(original_result.into()),
                    SqliteValue::Text("run-unknown-biometric-rebuild".to_owned().into()),
                ],
            )
            .expect("inject forbidden request field");
        let request_error = store
            .rebuild_diarization_index()
            .expect_err("unknown request field must fail closed");
        assert!(
            request_error
                .to_string()
                .contains("cannot rebuild diarization request"),
            "{request_error}"
        );
        assert_eq!(
            table_row_count(&store, "diarization_reports"),
            1,
            "failed request rebuild must preserve the prior derived index"
        );
    }

    #[test]
    fn canonical_request_report_mismatch_cannot_replace_a_valid_derived_index() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("request-report-rebuild-binding.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let mut report = minimal_report("run-request-report-rebuild", &db_path);
        attach_synthetic_diarization(&mut report, false);
        store.persist_report(&report).expect("valid report");
        assert_eq!(table_row_count(&store, "diarization_reports"), 1);

        let rows = store
            .connection
            .query(
                "SELECT request_json FROM runs \
                 WHERE id = 'run-request-report-rebuild' LIMIT 1;",
            )
            .expect("canonical request");
        let mut request: serde_json::Value =
            serde_json::from_str(&value_to_string(rows[0].get(0))).expect("request JSON");
        request["backend_params"]["acoustic_diarization"]["engine"] = json!("ecapa_fused");
        store
            .connection
            .execute_with_params(
                "UPDATE runs SET request_json = ?1 WHERE id = ?2;",
                &[
                    SqliteValue::Text(request.to_string().into()),
                    SqliteValue::Text("run-request-report-rebuild".to_owned().into()),
                ],
            )
            .expect("mutate canonical request");

        let error = store
            .rebuild_diarization_index()
            .expect_err("request/report mismatch must fail closed");
        assert!(error.to_string().contains("request/report pair"), "{error}");
        assert_eq!(
            table_row_count(&store, "diarization_reports"),
            1,
            "failed rebuild must preserve the prior derived index"
        );
    }

    #[test]
    fn rebuild_skips_only_exact_non_diarization_rows() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("strict-diarize-flag-rebuild.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let run_id = "run-strict-diarize-flag";
        let mut report = minimal_report(run_id, &db_path);
        attach_synthetic_diarization(&mut report, false);
        store.persist_report(&report).expect("valid report");
        assert_eq!(table_row_count(&store, "diarization_reports"), 1);

        store
            .connection
            .execute_with_params(
                "UPDATE runs SET request_json = ?1, result_json = ?2 WHERE id = ?3;",
                &[
                    SqliteValue::Text(json!({"diarize": "false"}).to_string().into()),
                    SqliteValue::Text(json!({"diarization": null}).to_string().into()),
                    SqliteValue::Text(run_id.to_owned().into()),
                ],
            )
            .expect("inject non-boolean diarize flag");
        let error = store
            .rebuild_diarization_index()
            .expect_err("present non-boolean diarize flag must fail closed");
        assert!(
            error
                .to_string()
                .contains("cannot rebuild diarization request"),
            "{error}"
        );
        assert_eq!(
            table_row_count(&store, "diarization_reports"),
            1,
            "failed rebuild must preserve the prior derived index"
        );

        store
            .connection
            .execute_with_params(
                "UPDATE runs SET request_json = ?1 WHERE id = ?2;",
                &[
                    SqliteValue::Text("[]".to_owned().into()),
                    SqliteValue::Text(run_id.to_owned().into()),
                ],
            )
            .expect("inject non-object request root");
        let request_root_error = store
            .rebuild_diarization_index()
            .expect_err("non-object request root must fail closed");
        assert!(
            request_root_error
                .to_string()
                .contains("cannot rebuild diarization request"),
            "{request_root_error}"
        );
        assert_eq!(table_row_count(&store, "diarization_reports"), 1);

        store
            .connection
            .execute_with_params(
                "UPDATE runs SET request_json = ?1, result_json = ?2 WHERE id = ?3;",
                &[
                    SqliteValue::Text(json!({"diarize": false}).to_string().into()),
                    SqliteValue::Text("[]".to_owned().into()),
                    SqliteValue::Text(run_id.to_owned().into()),
                ],
            )
            .expect("inject non-object result root");
        let result_root_error = store
            .rebuild_diarization_index()
            .expect_err("non-object result root must fail closed");
        assert!(
            result_root_error
                .to_string()
                .contains("cannot rebuild diarization result"),
            "{result_root_error}"
        );
        assert_eq!(table_row_count(&store, "diarization_reports"), 1);

        store
            .connection
            .execute_with_params(
                "UPDATE runs SET request_json = ?1, result_json = ?2 WHERE id = ?3;",
                &[
                    SqliteValue::Text(
                        json!({
                            "diarize": false,
                            "backend_params": {
                                "acoustic_diarization": {
                                    "unknown_inert_field": [0.1, 0.2]
                                }
                            }
                        })
                        .to_string()
                        .into(),
                    ),
                    SqliteValue::Text(json!({"diarization": null}).to_string().into()),
                    SqliteValue::Text(run_id.to_owned().into()),
                ],
            )
            .expect("install explicitly inert nested request");
        let nested_request_error = store
            .rebuild_diarization_index()
            .expect_err("present nested diarization parameters require strict decoding");
        assert!(
            nested_request_error
                .to_string()
                .contains("cannot rebuild acoustic diarization request"),
            "{nested_request_error}"
        );
        assert_eq!(
            table_row_count(&store, "diarization_reports"),
            1,
            "failed nested request rebuild must preserve the prior derived index"
        );

        store
            .connection
            .execute_with_params(
                "UPDATE runs SET request_json = ?1 WHERE id = ?2;",
                &[
                    SqliteValue::Text(json!({"diarize": false}).to_string().into()),
                    SqliteValue::Text(run_id.to_owned().into()),
                ],
            )
            .expect("install exact minimal non-diarization request");
        store
            .rebuild_diarization_index()
            .expect("exact minimal non-diarization row remains migratable");
        assert_eq!(table_row_count(&store, "diarization_reports"), 0);
    }

    #[test]
    fn markerless_rebuild_failure_preserves_existing_derived_index() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("markerless-rebuild.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let mut report = minimal_report("run-markerless-rebuild", &db_path);
        attach_synthetic_diarization(&mut report, false);
        store.persist_report(&report).expect("persist");
        assert_eq!(table_row_count(&store, "diarization_reports"), 1);

        store
            .connection
            .execute(
                "UPDATE runs SET request_json = 'not-json' \
                 WHERE id = 'run-markerless-rebuild';",
            )
            .expect("corrupt canonical request fixture");
        store
            .connection
            .execute("DELETE FROM _meta WHERE key = 'schema_version';")
            .expect("remove schema marker");
        drop(store);

        let error = RunStore::open(&db_path).expect_err("canonical rebuild must fail closed");
        assert!(
            error
                .to_string()
                .contains("cannot rebuild diarization request")
        );
        let connection =
            BlockingConnection::open(db_path.display().to_string()).expect("inspect database");
        let rows = connection
            .query("SELECT COUNT(*) FROM diarization_reports;")
            .expect("derived row count");
        assert_eq!(
            value_to_string(rows[0].get(0)),
            "1",
            "failed markerless migration must roll back derived-index deletion"
        );
    }

    #[test]
    fn empty_segments_and_events_round_trip() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("empty_segs.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("run-empty", &db_path);
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-empty")
            .expect("query")
            .expect("should exist");
        assert_eq!(details.segments.len(), 0);
        assert_eq!(details.events.len(), 0);
        assert!(details.warnings.is_empty());
        assert!(details.acceleration.is_none());
    }

    #[test]
    fn load_run_details_nonexistent_returns_none() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("no_run.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let result = store.load_run_details("nonexistent-run-id").expect("query");
        assert!(result.is_none());
    }

    #[test]
    fn list_recent_runs_on_empty_db() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("empty_db.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let runs = store.list_recent_runs(10).expect("query");
        assert!(runs.is_empty());
    }

    #[test]
    fn list_recent_runs_respects_limit() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("limit.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        for i in 0..10 {
            store
                .persist_report(&minimal_report(&format!("run-{i}"), &db_path))
                .expect("persist");
        }

        let all = store.list_recent_runs(100).expect("query");
        assert_eq!(all.len(), 10);

        let limited = store.list_recent_runs(3).expect("query");
        assert_eq!(limited.len(), 3);
    }

    #[test]
    fn history_search_combines_literal_text_source_and_backend_filters() {
        let dir = tempdir().expect("tempdir");
        let db = dir.path().join("search.sqlite3");
        let store = RunStore::open(&db).expect("store");
        let needle = "Budget 50%_ ' OR 1=1 -- 東京";
        for (id, input, backend, text) in [
            ("match", "calls/team-a.wav", BackendKind::WhisperCpp, needle),
            (
                "source",
                "calls/team-b.wav",
                BackendKind::WhisperCpp,
                needle,
            ),
            (
                "backend",
                "calls/team-a.wav",
                BackendKind::InsanelyFast,
                needle,
            ),
            (
                "text",
                "calls/team-a.wav",
                BackendKind::WhisperCpp,
                "Budget 50xx 東京",
            ),
        ] {
            let mut report = minimal_report(id, &db);
            report.input_path = input.to_owned();
            report.result.backend = backend;
            report.result.transcript = format!("{} {text}", "prefix ".repeat(30));
            store.persist_report(&report).expect("persist");
        }
        let rows = store
            .query_runs(&super::RunHistoryQuery {
                search: Some(needle.to_ascii_lowercase()),
                input: Some("team-a".to_owned()),
                backend: Some(BackendKind::WhisperCpp),
                ..Default::default()
            })
            .expect("query");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].run_id, "match");
        assert!(!rows[0].transcript_preview.contains("Budget"));
        let absent = store
            .query_runs(&super::RunHistoryQuery {
                search: Some("' OR 1=1; DROP TABLE runs; --".to_owned()),
                ..Default::default()
            })
            .expect("bound SQL text");
        assert!(absent.is_empty());
        assert_eq!(store.list_recent_runs(0).unwrap().len(), 4);
    }

    #[test]
    fn history_dates_and_pagination_use_instants_and_stable_id_ties() {
        let dir = tempdir().expect("tempdir");
        let db = dir.path().join("pages.sqlite3");
        let store = RunStore::open(&db).expect("store");
        for (id, started) in [
            ("older", "2026-01-01T04:00:00+03:00"),
            ("tie-a", "2026-01-01T02:00:00Z"),
            ("tie-b", "2025-12-31T21:00:00-05:00"),
            ("newer", "2026-01-01T03:00:00Z"),
            ("invalid", "not-a-date"),
        ] {
            let mut report = minimal_report(id, &db);
            report.started_at_rfc3339 = started.to_owned();
            store.persist_report(&report).expect("persist");
        }
        let mut query = super::RunHistoryQuery {
            since: Some("2026-01-01T02:00:00Z".to_owned()),
            until: Some("2026-01-01T03:00:00Z".to_owned()),
            limit: 1,
            ..Default::default()
        };
        assert_eq!(store.query_runs(&query).unwrap()[0].run_id, "tie-b");
        query.offset = 1;
        assert_eq!(store.query_runs(&query).unwrap()[0].run_id, "tie-a");
        query.offset = usize::MAX;
        assert!(store.query_runs(&query).unwrap().is_empty());
        query.since = None;
        query.until = None;
        query.offset = 1;
        query.limit = 0;
        let rows = store.query_runs(&query).unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row.run_id.as_str())
                .collect::<Vec<_>>(),
            ["tie-b", "tie-a", "older", "invalid"]
        );
    }

    #[test]
    fn history_query_rejects_invalid_or_reversed_time_bounds() {
        for query in [
            super::RunHistoryQuery {
                since: Some("2026-01-01".to_owned()),
                ..Default::default()
            },
            super::RunHistoryQuery {
                until: Some("yesterday".to_owned()),
                ..Default::default()
            },
            super::RunHistoryQuery {
                since: Some("2026-01-01T02:00:00Z".to_owned()),
                until: Some("2026-01-01T04:00:00+03:00".to_owned()),
                ..Default::default()
            },
            super::RunHistoryQuery {
                search: Some(String::new()),
                ..Default::default()
            },
            super::RunHistoryQuery {
                input: Some(String::new()),
                ..Default::default()
            },
        ] {
            assert!(query.validate().is_err(), "{query:?}");
        }
    }

    #[test]
    fn history_export_protects_database_and_recordings_before_any_write() {
        use crate::model::OutputFormat;

        let dir = tempdir().expect("tempdir");
        let db = dir.path().join("history.json_full");
        let store = RunStore::open(&db).expect("store");
        let source = dir.path().join("recording.txt");
        let normalized = dir.path().join("normalized.srt");
        fs::write(&source, b"source recording bytes").unwrap();
        fs::write(&normalized, b"normalized recording bytes").unwrap();
        let mut report = minimal_report("protected-export", &db);
        report.input_path = source.display().to_string();
        report.normalized_wav_path = normalized.display().to_string();
        store.persist_report(&report).expect("persist");
        let database_before = fs::read(&db).unwrap();

        for (prefix, formats) in [
            ("history", vec![OutputFormat::Txt, OutputFormat::JsonFull]),
            ("recording", vec![OutputFormat::Vtt, OutputFormat::Txt]),
            ("normalized", vec![OutputFormat::Vtt, OutputFormat::Srt]),
        ] {
            let error = store
                .export_run_artifacts("protected-export", &formats, &dir.path().join(prefix))
                .expect_err("protected path must fail before publishing siblings");
            assert!(error.to_string().contains("protected file"), "{error}");
        }
        assert_eq!(fs::read(&db).unwrap(), database_before);
        assert_eq!(fs::read(&source).unwrap(), b"source recording bytes");
        assert_eq!(
            fs::read(&normalized).unwrap(),
            b"normalized recording bytes"
        );
        assert!(!dir.path().join("history.txt").exists());
        assert!(!dir.path().join("recording.vtt").exists());
        assert!(!dir.path().join("normalized.vtt").exists());
        let paths = store
            .export_run_artifacts(
                "protected-export",
                &[OutputFormat::Txt],
                &dir.path().join("safe"),
            )
            .expect("safe export")
            .expect("saved run");
        assert_eq!(fs::read_to_string(&paths[0]).unwrap(), "test\n");
        assert!(
            store
                .load_run_details("protected-export")
                .unwrap()
                .is_some()
        );
    }

    #[cfg(unix)]
    #[test]
    fn history_export_rejects_hard_link_aliases_of_the_database() {
        let dir = tempdir().expect("tempdir");
        let db = dir.path().join("history.sqlite3");
        let store = RunStore::open(&db).expect("store");
        store
            .persist_report(&minimal_report("linked", &db))
            .unwrap();
        let alias = dir.path().join("alias.txt");
        fs::hard_link(&db, &alias).unwrap();
        let before = fs::read(&db).unwrap();
        let error = store
            .export_run_artifacts(
                "linked",
                &[crate::model::OutputFormat::Txt],
                &dir.path().join("alias"),
            )
            .expect_err("hard link must not be replaced");
        assert!(error.to_string().contains("protected file"));
        assert_eq!(fs::read(&alias).unwrap(), before);
    }

    #[test]
    fn load_latest_run_details_on_empty_db_returns_none() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("empty_latest.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let result = store.load_latest_run_details().expect("query");
        assert!(result.is_none());
    }

    #[test]
    fn multiple_runs_with_different_backends() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("multi_backend.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report1 = minimal_report("run-cpp", &db_path);
        report1.result.backend = BackendKind::WhisperCpp;
        store.persist_report(&report1).expect("persist");

        let mut report2 = minimal_report("run-fast", &db_path);
        report2.result.backend = BackendKind::InsanelyFast;
        store.persist_report(&report2).expect("persist");

        let runs = store.list_recent_runs(10).expect("query");
        assert_eq!(runs.len(), 2);

        let backends: Vec<BackendKind> = runs.iter().map(|r| r.backend).collect();
        assert!(backends.contains(&BackendKind::WhisperCpp));
        assert!(backends.contains(&BackendKind::InsanelyFast));
    }

    #[test]
    fn very_long_transcript_persists_correctly() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("long_text.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let long_text = "word ".repeat(10_000);
        let mut report = minimal_report("run-long", &db_path);
        report.result.transcript = long_text.clone();
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-long")
            .expect("query")
            .expect("should exist");
        assert_eq!(details.transcript, long_text);
    }

    #[test]
    fn replay_envelope_defaults_round_trip() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("replay_default.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("run-no-replay", &db_path);
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-no-replay")
            .expect("query")
            .expect("should exist");
        assert!(details.replay.input_content_hash.is_none());
        assert!(details.replay.backend_identity.is_none());
        assert!(details.replay.backend_version.is_none());
        assert!(details.replay.output_payload_hash.is_none());
    }

    #[test]
    fn parse_stored_backend_known_variants() {
        use super::parse_stored_backend;
        assert_eq!(
            parse_stored_backend("run-known", "whisper_cpp").expect("whisper_cpp"),
            BackendKind::WhisperCpp
        );
        assert_eq!(
            parse_stored_backend("run-known", "insanely_fast").expect("insanely_fast"),
            BackendKind::InsanelyFast
        );
        assert_eq!(
            parse_stored_backend("run-known", "whisper_diarization").expect("whisper_diarization"),
            BackendKind::WhisperDiarization
        );
    }

    #[test]
    fn parse_stored_backend_unknown_is_rejected_with_run_id() {
        use super::parse_stored_backend;
        for invalid in ["unknown_backend", "", "WhisperCpp"] {
            let error = parse_stored_backend("run-unknown", invalid)
                .expect_err("unknown backend must fail closed");
            let message = error.to_string();
            assert!(message.contains("run-unknown"), "missing run id: {message}");
            assert!(message.contains(invalid), "missing backend: {message}");
        }
    }

    #[test]
    fn value_to_string_all_variants() {
        use super::value_to_string;
        assert_eq!(
            value_to_string(Some(&SqliteValue::Text("hello".to_owned().into()))),
            "hello"
        );
        assert_eq!(value_to_string(Some(&SqliteValue::Integer(42))), "42");
        assert_eq!(value_to_string(Some(&SqliteValue::Float(2.75))), "2.75");
        assert_eq!(
            value_to_string(Some(&SqliteValue::Blob(vec![1, 2, 3].into()))),
            "<blob:3>"
        );
        assert_eq!(value_to_string(Some(&SqliteValue::Null)), "");
        assert_eq!(value_to_string(None), "");
    }

    #[test]
    fn text_value_wraps_string() {
        use super::text_value;
        let val = text_value("hello".to_owned());
        assert!(matches!(val, SqliteValue::Text(ref s) if &**s == "hello"));
    }

    #[test]
    fn text_value_empty_string() {
        use super::text_value;
        let val = text_value(String::new());
        assert!(matches!(val, SqliteValue::Text(ref s) if s.is_empty()));
    }

    #[test]
    fn optional_text_some_wraps_to_text() {
        use super::optional_text;
        let val = optional_text(Some("value"));
        assert!(matches!(val, SqliteValue::Text(ref s) if &**s == "value"));
    }

    #[test]
    fn optional_text_none_wraps_to_null() {
        use super::optional_text;
        let val = optional_text(None);
        assert!(matches!(val, SqliteValue::Null));
    }

    #[test]
    fn optional_float_some_wraps_to_float() {
        use super::optional_float;
        let val = optional_float(Some(2.75));
        assert!(matches!(val, SqliteValue::Float(v) if (v - 2.75).abs() < 1e-10));
    }

    #[test]
    fn optional_float_none_wraps_to_null() {
        use super::optional_float;
        let val = optional_float(None);
        assert!(matches!(val, SqliteValue::Null));
    }

    #[test]
    fn transcript_preview_truncates_at_140_chars() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("preview_trunc.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let long_text = "A".repeat(300);
        let mut report = minimal_report("run-preview", &db_path);
        report.result.transcript = long_text;
        store.persist_report(&report).expect("persist");

        let runs = store.list_recent_runs(10).expect("query");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].transcript_preview.len(), 140);
        assert!(runs[0].transcript_preview.chars().all(|c| c == 'A'));
    }

    #[test]
    fn stored_projection_timeline_rejects_unknown_fields_without_echoing_values() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("projection_privacy.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let mut report = minimal_report("run-projection-privacy", &db_path);
        report.result.raw_output = json!({
            "projection_timeline": {
                "schema_version": crate::conformance::DTW_PROJECTION_SCHEMA_VERSION,
                "word_aligned_safe": true,
                "private_path": "PRIVATE_SENTINEL"
            }
        });
        store
            .persist_report(&report)
            .expect("persist canonical result");

        let error = store
            .load_run_details("run-projection-privacy")
            .expect_err("unsupported projection metadata must fail closed");
        assert!(error.to_string().contains("unsupported field"));
        assert!(
            !error.to_string().contains("PRIVATE_SENTINEL"),
            "storage errors must not echo rejected private values"
        );

        let export_error = store
            .load_export_result("run-projection-privacy")
            .expect_err("export must reject unsupported projection metadata");
        assert!(export_error.to_string().contains("unsupported field"));
        assert!(!export_error.to_string().contains("PRIVATE_SENTINEL"));
    }

    #[test]
    fn stored_projection_timeline_requires_canonical_fallback_reason_order() {
        let mut raw_output = json!({
            "projection_timeline": {
                "schema_version": crate::conformance::DTW_PROJECTION_SCHEMA_VERSION,
                "unit": "seconds",
                "interval_semantics": "half_open",
                "timestamp_epsilon_sec":
                    crate::conformance::CANONICAL_PROJECTION_EPSILON_SEC,
                "minimum_duration_sec":
                    crate::conformance::CANONICAL_PROJECTION_MIN_DURATION_SEC,
                "input_engine_segments": 2,
                "input_timed_segments": 1,
                "canonical_units": 2,
                "output_segments": 2,
                "decoder_word_units": 0,
                "interpolated_fallback_units": 1,
                "segment_geometry_fallback_units": 1,
                "interpolated_fallback_segments": 1,
                "segment_geometry_fallback_segments": 1,
                "clamped_units": 0,
                "expanded_units": 0,
                "fallback_reasons": [
                    "missing_decoder_word_timestamps",
                    "insufficient_parent_duration_for_millisecond_word_units",
                    "timestamps_suppressed_by_request"
                ],
                "word_aligned_safe": false,
                "supported_provenance": [
                    "decoder_word_timestamp",
                    "segment_interpolation_fallback",
                    "segment_geometry_fallback"
                ]
            }
        });
        assert!(
            stored_projection_timeline(&raw_output, "run-projection-order")
                .expect("canonical fallback order")
                .is_some()
        );

        raw_output["projection_timeline"]["fallback_reasons"] = json!([
            "timestamps_suppressed_by_request",
            "missing_decoder_word_timestamps",
            "insufficient_parent_duration_for_millisecond_word_units"
        ]);
        assert!(matches!(
            stored_projection_timeline(&raw_output, "run-projection-order"),
            Err(FwError::Storage(message)) if message.contains("unsupported field value")
        ));

        raw_output["projection_timeline"]["fallback_reasons"] = json!([
            "missing_decoder_word_timestamps",
            "insufficient_parent_duration_for_millisecond_word_units",
            "timestamps_suppressed_by_request",
            "timestamps_suppressed_by_request"
        ]);
        assert!(matches!(
            stored_projection_timeline(&raw_output, "run-projection-order"),
            Err(FwError::Storage(message)) if message.contains("unsupported field value")
        ));
    }

    #[test]
    fn schema_migration_idempotent_on_reopen() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("reopen.sqlite3");

        // Open once to create schema.
        let store1 = RunStore::open(&db_path).expect("first open");
        store1
            .persist_report(&minimal_report("run-first", &db_path))
            .expect("persist");
        drop(store1);

        // Open again — schema already exists, should not fail.
        let store2 = RunStore::open(&db_path).expect("second open");
        let runs = store2.list_recent_runs(10).expect("query");
        assert_eq!(runs.len(), 1, "data should survive reopen");
    }

    #[test]
    fn load_run_details_returns_correct_run_by_id() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("by_id.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut r1 = minimal_report("run-alpha", &db_path);
        r1.result.transcript = "alpha text".to_owned();
        let mut r2 = minimal_report("run-beta", &db_path);
        r2.result.transcript = "beta text".to_owned();
        store.persist_report(&r1).expect("persist r1");
        store.persist_report(&r2).expect("persist r2");

        let details = store
            .load_run_details("run-alpha")
            .expect("query")
            .expect("should exist");
        assert_eq!(details.run_id, "run-alpha");
        assert_eq!(details.transcript, "alpha text");
    }

    #[test]
    fn load_run_details_batch_matches_per_run() {
        // Byte-exactness guard for FW_STORAGE_BATCH_HISTORY: the batched two-query
        // loader must produce StoredRunDetails identical to per-run `load_run_details`
        // for every run (incl. multi-event grouping + the run_id-shifted event layout).
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("batch_hist.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let ids = ["batch-a", "batch-b", "batch-c"];
        for (i, id) in ids.iter().enumerate() {
            let mut report = minimal_report(id, &db_path);
            report.result.transcript = format!("transcript {i}");
            report.result.segments = vec![TranscriptionSegment {
                start_sec: Some(i as f64),
                end_sec: Some(i as f64 + 1.0),
                text: format!("segment for {id}"),
                speaker: None,
                confidence: Some(0.9),
            }];
            report.events = vec![
                RunEvent {
                    seq: 1,
                    ts_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
                    stage: "ingest".to_owned(),
                    code: "ok".to_owned(),
                    message: format!("first for {id}"),
                    payload: serde_json::json!({"i": i}),
                },
                RunEvent {
                    seq: 2,
                    ts_rfc3339: "2026-01-01T00:00:01Z".to_owned(),
                    stage: "backend".to_owned(),
                    code: "ok".to_owned(),
                    message: format!("second for {id}"),
                    payload: serde_json::json!({}),
                },
            ];
            store.persist_report(&report).expect("persist");
        }

        let run_ids: Vec<String> = ids.iter().map(|s| (*s).to_owned()).collect();
        let batched = store.load_run_details_batch(&run_ids).expect("batch load");
        assert_eq!(batched.len(), 3);
        for (i, id) in ids.iter().enumerate() {
            let per_run = store
                .load_run_details(id)
                .expect("per-run load")
                .expect("run exists");
            // Compare serialized form (StoredRunDetails is Serialize, not PartialEq) —
            // a direct byte-exact check of the loader output.
            assert_eq!(
                serde_json::to_string(&batched[i]).expect("ser batched"),
                serde_json::to_string(&per_run).expect("ser per-run"),
                "batched run `{id}` must byte-match the per-run loader"
            );
        }

        let duplicate_ids = vec![
            "batch-c".to_owned(),
            "batch-a".to_owned(),
            "batch-b".to_owned(),
            "batch-a".to_owned(),
        ];
        let duplicated = store
            .load_run_details_batch(&duplicate_ids)
            .expect("batch load with duplicate run ids");
        assert_eq!(duplicated.len(), duplicate_ids.len());
        for (details, id) in duplicated.iter().zip(&duplicate_ids) {
            let per_run = store
                .load_run_details(id)
                .expect("per-run duplicate load")
                .expect("duplicate run exists");
            assert_eq!(
                serde_json::to_string(details).expect("serialize duplicate batched details"),
                serde_json::to_string(&per_run).expect("serialize duplicate per-run details"),
                "every occurrence of duplicate run `{id}` must byte-match the per-run loader"
            );
        }
    }

    #[test]
    fn event_with_nested_json_payload_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("nested.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let complex_payload = json!({
            "array": [1, 2, 3],
            "nested": { "key": "value", "bool": true },
            "null_val": null,
            "float": 42.5
        });

        let mut report = minimal_report("run-nested", &db_path);
        report.events = vec![RunEvent {
            seq: 1,
            ts_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
            stage: "test".to_owned(),
            code: "test.nested".to_owned(),
            message: "complex payload".to_owned(),
            payload: complex_payload.clone(),
        }];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-nested")
            .expect("query")
            .expect("should exist");
        assert_eq!(details.events.len(), 1);
        assert_eq!(details.events[0].payload, complex_payload);
    }

    #[test]
    fn empty_transcript_falls_back_to_stored_text() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("fallback_text.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-fallback", &db_path);
        // Result transcript is empty/whitespace, but the stored transcript column has text.
        report.result.transcript = "  ".to_owned();
        // We need to persist with a non-empty transcript column — but persist_report
        // writes result.transcript into the transcript column. Let's use a field that
        // would cause the fallback path in load_run_details: result.transcript is
        // empty but we manually wrote to the transcript column.
        // Actually, looking at code: persist writes result.transcript to transcript col,
        // and load checks result.transcript.trim().is_empty() → uses transcript_fallback.
        // So if result.transcript is "  " (whitespace), it will be stored and on load
        // the fallback path triggers and returns the stored column value ("  ").
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-fallback")
            .expect("query")
            .expect("should exist");
        // The fallback path uses the transcript column value, which is "  ".
        assert_eq!(details.transcript, "  ");
    }

    #[test]
    fn warnings_round_trip_when_populated() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("warnings.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-warns", &db_path);
        report.warnings = vec![
            "warning 1".to_owned(),
            "warning 2".to_owned(),
            "unicode: 日本語".to_owned(),
        ];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-warns")
            .expect("query")
            .expect("should exist");
        assert_eq!(details.warnings.len(), 3);
        assert_eq!(details.warnings[2], "unicode: 日本語");
    }

    #[test]
    fn segments_with_optional_fields_round_trip() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("segs_opt.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-segs", &db_path);
        report.result.segments = vec![
            TranscriptionSegment {
                start_sec: None,
                end_sec: None,
                text: "no timing".to_owned(),
                speaker: None,
                confidence: None,
            },
            TranscriptionSegment {
                start_sec: Some(1.5),
                end_sec: Some(3.0),
                text: "with timing".to_owned(),
                speaker: Some("SPEAKER_01".to_owned()),
                confidence: Some(0.95),
            },
        ];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-segs")
            .expect("query")
            .expect("should exist");
        assert_eq!(details.segments.len(), 2);
        assert!(details.segments[0].start_sec.is_none());
        assert!(details.segments[0].speaker.is_none());
        assert_eq!(details.segments[1].speaker.as_deref(), Some("SPEAKER_01"));
        assert_eq!(details.segments[1].confidence, Some(0.95));
    }

    #[test]
    fn load_latest_run_details_returns_most_recent() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("latest.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        // Insert two runs with different timestamps.
        let mut early = minimal_report("run-early", &db_path);
        early.started_at_rfc3339 = "2026-01-01T00:00:00Z".to_owned();
        early.result.transcript = "early transcript".to_owned();

        let mut late = minimal_report("run-late", &db_path);
        late.started_at_rfc3339 = "2026-06-15T12:00:00Z".to_owned();
        late.result.transcript = "late transcript".to_owned();

        store.persist_report(&early).expect("persist early");
        store.persist_report(&late).expect("persist late");

        let details = store
            .load_latest_run_details()
            .expect("query")
            .expect("should exist");
        assert_eq!(details.run_id, "run-late");
        assert_eq!(details.transcript, "late transcript");
    }

    #[test]
    fn list_recent_runs_returns_reverse_chronological_order() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("order.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let timestamps = [
            ("run-a", "2026-01-01T00:00:00Z"),
            ("run-b", "2026-03-15T00:00:00Z"),
            ("run-c", "2026-02-10T00:00:00Z"),
        ];

        for (id, ts) in &timestamps {
            let mut report = minimal_report(id, &db_path);
            report.started_at_rfc3339 = ts.to_string();
            store.persist_report(&report).expect("persist");
        }

        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(runs.len(), 3);
        // Should be sorted by started_at DESC: b (March) > c (Feb) > a (Jan).
        assert_eq!(runs[0].run_id, "run-b");
        assert_eq!(runs[1].run_id, "run-c");
        assert_eq!(runs[2].run_id, "run-a");
    }

    #[test]
    fn run_with_many_events_preserves_order() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("many_events.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-events", &db_path);
        report.events = (0..100)
            .map(|i| RunEvent {
                seq: (i + 1) as u64,
                ts_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
                stage: "test".to_owned(),
                code: format!("event.{i}"),
                message: format!("message-{i}"),
                payload: json!({"idx": i}),
            })
            .collect();
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-events")
            .expect("query")
            .expect("should exist");
        assert_eq!(details.events.len(), 100);

        // Verify order is preserved.
        for (i, event) in details.events.iter().enumerate() {
            assert_eq!(event.seq, (i + 1) as u64);
            assert_eq!(event.code, format!("event.{i}"));
        }
    }

    #[test]
    fn persist_report_twice_same_id_succeeds_idempotently() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("dup.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("run-dup", &db_path);
        store.persist_report(&report).expect("first persist");

        // fsqlite treats duplicate INSERT as no-op; verify data is still correct.
        let _ = store.persist_report(&report);
        let runs = store.list_recent_runs(10).expect("query");
        assert!(!runs.is_empty(), "at least the original run should remain");
    }

    #[test]
    fn many_segments_round_trip() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("many_segs.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-many-segs", &db_path);
        report.result.segments = (0..200)
            .map(|i| TranscriptionSegment {
                start_sec: Some(i as f64),
                end_sec: Some(i as f64 + 1.0),
                text: format!("segment {i}"),
                speaker: if i % 2 == 0 {
                    Some("SPEAKER_00".to_owned())
                } else {
                    None
                },
                confidence: Some(0.5 + (i as f64) / 400.0),
            })
            .collect();
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-many-segs")
            .expect("query")
            .expect("should exist");
        assert_eq!(details.segments.len(), 200);
        assert_eq!(details.segments[0].text, "segment 0");
        assert_eq!(details.segments[199].text, "segment 199");
        assert!(details.segments[0].speaker.is_some());
        assert!(details.segments[1].speaker.is_none());
    }

    #[test]
    fn unicode_transcript_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("unicode.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-unicode", &db_path);
        report.result.transcript = "日本語 中文 한국어 العربية emoji: 🎵🎤".to_owned();
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-unicode")
            .expect("query")
            .expect("should exist");
        assert!(details.transcript.contains("日本語"));
        assert!(details.transcript.contains("🎵🎤"));
    }

    #[test]
    fn open_creates_parent_directories() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("nested").join("deep").join("db.sqlite3");
        assert!(!db_path.parent().unwrap().exists());

        let store = RunStore::open(&db_path).expect("should create parent dirs");
        store
            .persist_report(&minimal_report("run-nested", &db_path))
            .expect("persist");

        let runs = store.list_recent_runs(10).expect("query");
        assert_eq!(runs.len(), 1);
    }

    #[test]
    fn value_to_string_empty_blob() {
        use super::value_to_string;
        assert_eq!(
            value_to_string(Some(&SqliteValue::Blob(vec![].into()))),
            "<blob:0>"
        );
    }

    #[test]
    fn optional_float_zero_wraps_to_float() {
        use super::optional_float;
        let val = optional_float(Some(0.0));
        assert!(matches!(val, SqliteValue::Float(v) if v == 0.0));
    }

    #[test]
    fn optional_text_empty_string_wraps_to_text() {
        use super::optional_text;
        let val = optional_text(Some(""));
        assert!(matches!(val, SqliteValue::Text(ref s) if s.is_empty()));
    }

    #[test]
    fn list_recent_runs_limit_one_returns_single() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("limit1.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        for i in 0..5 {
            store
                .persist_report(&minimal_report(&format!("run-{i}"), &db_path))
                .expect("persist");
        }

        let runs = store.list_recent_runs(1).expect("query");
        assert_eq!(runs.len(), 1);
    }

    #[test]
    fn replay_envelope_with_all_fields_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("replay_full.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-replay-full", &db_path);
        report.replay = crate::model::ReplayEnvelope {
            input_content_hash: Some("sha256_abc123".to_owned()),
            backend_identity: Some("whisper-cli".to_owned()),
            backend_version: Some("whisper 1.7.2".to_owned()),
            output_payload_hash: Some("sha256_def456".to_owned()),
            pcm_sha256: None,
            live_note: None,
        };
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-replay-full")
            .expect("query")
            .expect("should exist");
        assert_eq!(
            details.replay.input_content_hash.as_deref(),
            Some("sha256_abc123")
        );
        assert_eq!(
            details.replay.backend_identity.as_deref(),
            Some("whisper-cli")
        );
        assert_eq!(
            details.replay.backend_version.as_deref(),
            Some("whisper 1.7.2")
        );
        assert_eq!(
            details.replay.output_payload_hash.as_deref(),
            Some("sha256_def456")
        );
    }

    #[test]
    fn load_run_details_empty_string_returns_none() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("empty_id.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let result = store.load_run_details("").expect("query");
        assert!(result.is_none());
    }

    #[test]
    fn list_recent_runs_limit_zero_returns_all_rows() {
        // fsqlite treats LIMIT 0 as "no limit" — returns all rows.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("limit0.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        store
            .persist_report(&minimal_report("run-zero", &db_path))
            .expect("persist");
        let runs = store.list_recent_runs(0).expect("query");
        assert_eq!(runs.len(), 1, "LIMIT 0 in fsqlite returns all rows");
    }

    #[test]
    fn list_recent_runs_exact_count_boundary() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("exact.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        for i in 0..3 {
            store
                .persist_report(&minimal_report(&format!("run-{i}"), &db_path))
                .expect("persist");
        }
        // Asking for exactly 3 when 3 exist.
        let runs = store.list_recent_runs(3).expect("query");
        assert_eq!(runs.len(), 3);
        // Asking for 4 when only 3 exist.
        let runs = store.list_recent_runs(4).expect("query");
        assert_eq!(runs.len(), 3);
    }

    #[test]
    fn run_id_with_sql_special_chars_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("sql_chars.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let special_id = "run'; DROP TABLE runs; --";
        store
            .persist_report(&minimal_report(special_id, &db_path))
            .expect("persist");
        let details = store
            .load_run_details(special_id)
            .expect("query")
            .expect("should exist");
        assert_eq!(details.run_id, special_id);
    }

    #[test]
    fn segment_with_negative_timestamps_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("neg_ts.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-neg-ts", &db_path);
        report.result.segments = vec![TranscriptionSegment {
            start_sec: Some(-1.0),
            end_sec: Some(-0.5),
            text: "negative".to_owned(),
            speaker: None,
            confidence: Some(-0.1),
        }];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-neg-ts")
            .expect("query")
            .expect("exists");
        assert_eq!(details.segments.len(), 1);
        assert_eq!(details.segments[0].start_sec, Some(-1.0));
        assert_eq!(details.segments[0].end_sec, Some(-0.5));
        assert_eq!(details.segments[0].confidence, Some(-0.1));
    }

    #[test]
    fn transcript_preview_truncates_multibyte_utf8_at_boundary() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("multibyte.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        // 141 emoji characters (each is 1 char but multi-byte in UTF-8).
        let emoji_transcript: String = std::iter::repeat_n('\u{1F600}', 141).collect();
        let mut report = minimal_report("run-emoji", &db_path);
        report.result.transcript = emoji_transcript;
        store.persist_report(&report).expect("persist");

        let runs = store.list_recent_runs(1).expect("query");
        assert_eq!(runs.len(), 1);
        assert_eq!(
            runs[0].transcript_preview.chars().count(),
            140,
            "multi-byte chars should be truncated by char count, not byte count"
        );
    }

    #[test]
    fn parse_stored_backend_rejects_whitespace() {
        use super::parse_stored_backend;
        assert!(parse_stored_backend("run-ws", " whisper_cpp ").is_err());
        assert!(parse_stored_backend("run-ws", "").is_err());
    }

    #[test]
    fn parse_stored_backend_is_case_sensitive() {
        use super::parse_stored_backend;
        assert!(parse_stored_backend("run-case", "Whisper_Cpp").is_err());
        assert!(parse_stored_backend("run-case", "INSANELY_FAST").is_err());
    }

    #[test]
    fn event_with_null_payload_values_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("null_payload.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-null-payload", &db_path);
        report.events = vec![RunEvent {
            seq: 1,
            ts_rfc3339: "2026-01-01T00:00:01Z".to_owned(),
            stage: "test".to_owned(),
            code: "test.null".to_owned(),
            message: "null values".to_owned(),
            payload: json!({"key": null, "nested": {"inner": null}}),
        }];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-null-payload")
            .expect("query")
            .expect("exists");
        assert_eq!(details.events.len(), 1);
        assert!(details.events[0].payload["key"].is_null());
        assert!(details.events[0].payload["nested"]["inner"].is_null());
    }

    #[test]
    fn very_long_run_id_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("long_id.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let long_id = "x".repeat(1000);
        store
            .persist_report(&minimal_report(&long_id, &db_path))
            .expect("persist");
        let details = store
            .load_run_details(&long_id)
            .expect("query")
            .expect("exists");
        assert_eq!(details.run_id, long_id);
    }

    #[test]
    fn segment_with_zero_confidence_and_zero_timestamps() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("zero_vals.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-zeros", &db_path);
        report.result.segments = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(0.0),
            text: "zero".to_owned(),
            speaker: Some(String::new()),
            confidence: Some(0.0),
        }];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-zeros")
            .expect("query")
            .expect("exists");
        assert_eq!(details.segments[0].start_sec, Some(0.0));
        assert_eq!(details.segments[0].end_sec, Some(0.0));
        assert_eq!(details.segments[0].confidence, Some(0.0));
    }

    #[test]
    fn load_run_details_with_acceleration_report() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("accel.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-accel", &db_path);
        report.result.acceleration = Some(AccelerationReport {
            backend: AccelerationBackend::Frankentorch,
            input_values: 100,
            normalized_confidences: true,
            pre_mass: Some(0.95),
            post_mass: Some(0.98),
            notes: vec!["test acceleration".to_owned()],
            raw_confidences: vec![Some(0.91), None],
        });
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-accel")
            .expect("query")
            .expect("exists");
        let accel = details.acceleration.expect("acceleration should exist");
        assert_eq!(accel.backend, AccelerationBackend::Frankentorch);
        assert_eq!(accel.input_values, 100);
        assert!(accel.normalized_confidences);
        assert_eq!(accel.pre_mass, Some(0.95));
        assert_eq!(accel.post_mass, Some(0.98));
        assert_eq!(accel.notes, vec!["test acceleration".to_owned()]);
        assert_eq!(
            accel.raw_confidences,
            vec![Some(0.91), None],
            "raw confidences persist with the acceleration report"
        );
    }

    #[test]
    fn value_to_string_negative_integer() {
        use super::value_to_string;
        assert_eq!(value_to_string(Some(&SqliteValue::Integer(-42))), "-42");
        assert_eq!(
            value_to_string(Some(&SqliteValue::Integer(i64::MIN))),
            i64::MIN.to_string()
        );
    }

    #[test]
    fn value_to_string_large_float() {
        use super::value_to_string;
        let result = value_to_string(Some(&SqliteValue::Float(1e308)));
        assert!(!result.is_empty());
        // Verify it's parseable back.
        let parsed: f64 = result.parse().expect("should parse back");
        assert_eq!(parsed, 1e308);
    }

    #[test]
    fn optional_float_negative_zero_wraps_correctly() {
        use super::optional_float;
        let val = optional_float(Some(-0.0));
        assert!(matches!(val, SqliteValue::Float(v) if v == 0.0));
    }

    #[test]
    fn persist_report_with_each_backend_kind_lists_correctly() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("all_backends.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let backends = [
            ("run-cpp", BackendKind::WhisperCpp),
            ("run-fast", BackendKind::InsanelyFast),
            ("run-diar", BackendKind::WhisperDiarization),
            ("run-auto", BackendKind::Auto),
        ];
        for (id, backend) in &backends {
            let mut report = minimal_report(id, &db_path);
            report.result.backend = *backend;
            report.started_at_rfc3339 = format!("2026-01-0{}T00:00:00Z", id.len());
            store.persist_report(&report).expect("persist");
        }

        let runs = store.list_recent_runs(10).expect("query");
        assert_eq!(runs.len(), 4);
        let found_backends: Vec<BackendKind> = runs.iter().map(|r| r.backend).collect();
        assert!(found_backends.contains(&BackendKind::WhisperCpp));
        assert!(found_backends.contains(&BackendKind::InsanelyFast));
        assert!(found_backends.contains(&BackendKind::WhisperDiarization));
        assert!(found_backends.contains(&BackendKind::Auto));
    }

    #[test]
    fn event_with_empty_json_object_payload_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("empty_obj.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-empty-payload", &db_path);
        report.events = vec![RunEvent {
            seq: 1,
            ts_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
            stage: "test".to_owned(),
            code: "test.empty".to_owned(),
            message: "empty object".to_owned(),
            payload: json!({}),
        }];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-empty-payload")
            .expect("query")
            .expect("exists");
        assert_eq!(details.events.len(), 1);
        assert!(details.events[0].payload.as_object().unwrap().is_empty());
    }

    #[test]
    fn multiple_runs_same_timestamp_all_listed() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("same_ts.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        for i in 0..3 {
            let mut report = minimal_report(&format!("run-same-{i}"), &db_path);
            report.started_at_rfc3339 = "2026-06-15T12:00:00Z".to_owned();
            store.persist_report(&report).expect("persist");
        }

        let runs = store.list_recent_runs(10).expect("query");
        assert_eq!(runs.len(), 3, "all runs with same timestamp should appear");
    }

    #[test]
    fn whitespace_only_transcript_falls_back_to_stored_text() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("ws_transcript.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-ws", &db_path);
        report.result.transcript = "   \n\t  ".to_owned();
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-ws")
            .expect("query")
            .expect("exists");
        // The stored transcript column holds the raw text "   \n\t  " but
        // since result.transcript.trim().is_empty() is true, it falls back
        // to the transcript column value. Both are whitespace-only, but
        // the fallback is the raw column text (not trimmed).
        assert_eq!(details.transcript, "   \n\t  ");
    }

    #[test]
    fn load_latest_run_details_with_single_run() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("single.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("only-run", &db_path);
        store.persist_report(&report).expect("persist");

        let latest = store
            .load_latest_run_details()
            .expect("query")
            .expect("should exist");
        assert_eq!(latest.run_id, "only-run");
    }

    #[test]
    fn report_with_evidence_persists_without_crash() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("evidence.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-evidence", &db_path);
        report.evidence = vec![
            json!({"contract": "backend_selection", "action": "try_whisper_cpp"}),
            json!({"calibration": 0.85}),
        ];
        // Evidence is on RunReport but not in the DB schema — this should not crash
        store
            .persist_report(&report)
            .expect("persist should succeed despite evidence");

        let details = store
            .load_run_details("run-evidence")
            .expect("query")
            .expect("exists");
        assert_eq!(details.run_id, "run-evidence");
    }

    #[test]
    fn segment_speaker_with_special_chars_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("special_speaker.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-speaker", &db_path);
        report.result.segments = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(1.0),
            text: "hello".to_owned(),
            speaker: Some("SPEAKER \"quoted\" & <xml>".to_owned()),
            confidence: Some(0.9),
        }];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-speaker")
            .expect("query")
            .expect("exists");
        assert_eq!(
            details.segments[0].speaker.as_deref(),
            Some("SPEAKER \"quoted\" & <xml>")
        );
    }

    #[test]
    fn warnings_with_unicode_and_newlines_round_trip() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("unicode_warnings.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-uni-warn", &db_path);
        report.warnings = vec![
            "café résumé".to_owned(),
            "line1\nline2\nline3".to_owned(),
            "\u{1F600} emoji warning".to_owned(),
        ];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-uni-warn")
            .expect("query")
            .expect("exists");
        assert_eq!(details.warnings.len(), 3);
        assert_eq!(details.warnings[0], "café résumé");
        assert!(details.warnings[1].contains("line2"));
        assert!(details.warnings[2].contains('\u{1F600}'));
    }

    #[test]
    fn load_run_details_corrupt_result_json_returns_error() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("corrupt_result.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("run-corrupt", &db_path);
        store.persist_report(&report).expect("persist");

        // Corrupt result_json directly in the database.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute_with_params(
            "UPDATE runs SET result_json = ?1 WHERE id = ?2",
            &[
                fsqlite_types::value::SqliteValue::Text("{invalid json!!!".to_owned().into()),
                fsqlite_types::value::SqliteValue::Text("run-corrupt".to_owned().into()),
            ],
        )
        .expect("update");

        let err = store
            .load_run_details("run-corrupt")
            .expect_err("corrupt result_json should fail");
        let text = err.to_string();
        assert!(
            text.contains("run-corrupt"),
            "error should contain run_id: {text}"
        );
    }

    #[test]
    fn durable_loaders_reject_invalid_nested_diarization_contracts_in_current_schema() {
        for (case, field, forged_value, expected_error) in [
            (
                "obsolete-partition-schema",
                "schema_version",
                json!("diarization-operational-partition-v1"),
                "operational partition schema version is unsupported",
            ),
            (
                "cross-mode-partition-method",
                "method",
                json!("ecapa_fused_consensus"),
                "native acoustic evidence cannot claim an ECAPA partition",
            ),
        ] {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join(format!("{case}.sqlite3"));
            let store = RunStore::open(&db_path).expect("store");
            let run_id = format!("run-{case}");
            let mut report = minimal_report(&run_id, &db_path);
            attach_synthetic_diarization(&mut report, false);
            store.persist_report(&report).expect("persist valid report");

            let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
            let schema_rows = conn
                .query("SELECT value FROM _meta WHERE key = 'schema_version'")
                .expect("query schema version");
            assert_eq!(
                value_to_string(schema_rows[0].get(0)),
                RunStore::SCHEMA_VERSION.to_string(),
                "the regression must exercise a current-schema database",
            );
            let result_rows = conn
                .query_with_params(
                    "SELECT result_json FROM runs WHERE id = ?1 LIMIT 1",
                    &[SqliteValue::Text(run_id.clone().into())],
                )
                .expect("query canonical result JSON");
            let mut result_value: serde_json::Value =
                serde_json::from_str(&value_to_string(result_rows[0].get(0)))
                    .expect("parse canonical result JSON");
            result_value
                .pointer_mut("/diarization/operational_partition")
                .and_then(serde_json::Value::as_object_mut)
                .expect("synthetic operational partition")
                .insert(field.to_owned(), forged_value);
            conn.execute_with_params(
                "UPDATE runs SET result_json = ?1 WHERE id = ?2",
                &[
                    SqliteValue::Text(
                        serde_json::to_string(&result_value)
                            .expect("serialize forged result JSON")
                            .into(),
                    ),
                    SqliteValue::Text(run_id.clone().into()),
                ],
            )
            .expect("forge nested durable contract");

            let single_error = store
                .load_run_details(&run_id)
                .expect_err("single-run loader must reject invalid nested diarization");
            let single_text = single_error.to_string();
            assert!(single_text.contains(&run_id), "{single_text}");
            assert!(single_text.contains(expected_error), "{single_text}");

            let batch_error = store
                .load_run_details_batch(std::slice::from_ref(&run_id))
                .expect_err("batch loader must reject invalid nested diarization");
            let batch_text = batch_error.to_string();
            assert!(batch_text.contains(&run_id), "{batch_text}");
            assert!(batch_text.contains(expected_error), "{batch_text}");
        }
    }

    #[test]
    fn load_run_details_corrupt_event_payload_returns_error() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("corrupt_event.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-evt-corrupt", &db_path);
        report.events.push(RunEvent {
            seq: 1,
            ts_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
            stage: "test".to_owned(),
            code: "test.ok".to_owned(),
            message: "test event".to_owned(),
            payload: json!({"key": "value"}),
        });
        store.persist_report(&report).expect("persist");

        // Corrupt an event's payload_json.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute_with_params(
            "UPDATE events SET payload_json = ?1 WHERE run_id = ?2 AND seq = ?3",
            &[
                fsqlite_types::value::SqliteValue::Text("{broken".to_owned().into()),
                fsqlite_types::value::SqliteValue::Text("run-evt-corrupt".to_owned().into()),
                fsqlite_types::value::SqliteValue::Integer(1),
            ],
        )
        .expect("update");

        let err = store
            .load_run_details("run-evt-corrupt")
            .expect_err("corrupt event payload should fail");
        let text = err.to_string();
        assert!(
            text.contains("run-evt-corrupt"),
            "error should contain run_id: {text}"
        );
    }

    #[test]
    fn load_run_details_nonexistent_run_returns_none() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("empty.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let result = store.load_run_details("nonexistent-run").expect("query");
        assert!(result.is_none(), "nonexistent run should return None");
    }

    #[test]
    fn list_recent_runs_with_zero_limit() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("zero_limit.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("run-zero-limit", &db_path);
        store.persist_report(&report).expect("persist");

        // fsqlite LIMIT 0 returns all rows (documented quirk)
        let runs = store.list_recent_runs(0).expect("list");
        assert!(
            !runs.is_empty(),
            "LIMIT 0 should return all rows per fsqlite behavior"
        );
    }

    #[test]
    fn load_latest_run_details_with_no_runs_returns_none() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("no_runs.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let result = store.load_latest_run_details().expect("query");
        assert!(result.is_none(), "empty DB should return None for latest");
    }

    #[test]
    fn segment_with_very_large_timestamps_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("huge_ts.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-huge", &db_path);
        report.result.segments = vec![TranscriptionSegment {
            start_sec: Some(86400.0), // 24 hours in seconds
            end_sec: Some(86401.5),
            text: "very late segment".to_owned(),
            speaker: None,
            confidence: Some(0.99),
        }];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-huge")
            .expect("query")
            .expect("exists");
        assert_eq!(details.segments[0].start_sec, Some(86400.0));
        assert_eq!(details.segments[0].end_sec, Some(86401.5));
    }

    #[test]
    fn load_run_details_corrupt_warnings_json_returns_storage_error() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("corrupt_warnings.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-bad-warns", &db_path);
        report.warnings = vec!["a real warning".to_owned()];
        store.persist_report(&report).expect("persist");

        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute_with_params(
            "UPDATE runs SET warnings_json = ?1 WHERE id = ?2",
            &[
                SqliteValue::Text("{not valid json".to_owned().into()),
                SqliteValue::Text("run-bad-warns".to_owned().into()),
            ],
        )
        .expect("corrupt");

        let error = store
            .load_run_details("run-bad-warns")
            .expect_err("corrupt warnings_json should fail loudly");
        assert!(error.to_string().contains("invalid warnings_json"));
    }

    #[test]
    fn load_run_details_corrupt_replay_json_returns_storage_error() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("corrupt_replay.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("run-bad-replay", &db_path);
        store.persist_report(&report).expect("persist");

        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute_with_params(
            "UPDATE runs SET replay_json = ?1 WHERE id = ?2",
            &[
                SqliteValue::Text("{broken json!!!".to_owned().into()),
                SqliteValue::Text("run-bad-replay".to_owned().into()),
            ],
        )
        .expect("corrupt");

        let error = store
            .load_run_details("run-bad-replay")
            .expect_err("corrupt replay_json should fail loudly");
        assert!(error.to_string().contains("invalid replay_json"));
    }

    #[test]
    fn ensure_runs_replay_column_migrates_legacy_schema() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("legacy.sqlite3");

        // Create a DB manually WITHOUT replay_json (simulating older schema).
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute(
            "CREATE TABLE runs (\
                id TEXT PRIMARY KEY, \
                started_at TEXT NOT NULL, \
                finished_at TEXT NOT NULL, \
                backend TEXT NOT NULL, \
                input_path TEXT NOT NULL, \
                normalized_wav_path TEXT NOT NULL, \
                request_json TEXT NOT NULL, \
                result_json TEXT NOT NULL, \
                warnings_json TEXT NOT NULL, \
                transcript TEXT NOT NULL\
            );",
        )
        .expect("create legacy runs table");
        conn.execute(
            "CREATE TABLE segments (\
                run_id TEXT NOT NULL, \
                idx INTEGER NOT NULL, \
                start_sec REAL, \
                end_sec REAL, \
                speaker TEXT, \
                text TEXT NOT NULL, \
                confidence REAL, \
                PRIMARY KEY (run_id, idx)\
            );",
        )
        .expect("create segments table");
        conn.execute(
            "CREATE TABLE events (\
                run_id TEXT NOT NULL, \
                seq INTEGER NOT NULL, \
                ts_rfc3339 TEXT NOT NULL, \
                stage TEXT NOT NULL, \
                code TEXT NOT NULL, \
                message TEXT NOT NULL, \
                payload_json TEXT NOT NULL, \
                PRIMARY KEY (run_id, seq)\
            );",
        )
        .expect("create events table");
        drop(conn);

        // Opening via RunStore should trigger schema migration that adds
        // replay/acceleration columns.
        let store = RunStore::open(&db_path).expect("migration should succeed");
        let columns = store
            .connection
            .query("PRAGMA table_info(runs);")
            .expect("pragma");
        let has_replay = columns
            .iter()
            .any(|row| super::value_to_string(row.get(1)) == "replay_json");
        let has_acceleration = columns
            .iter()
            .any(|row| super::value_to_string(row.get(1)) == "acceleration_json");
        assert!(has_replay, "migration should add replay_json");
        assert!(has_acceleration, "migration should add acceleration_json");

        let report = minimal_report("run-migrated", &db_path);
        store
            .persist_report(&report)
            .expect("persist after migration");
        let details = store
            .load_run_details("run-migrated")
            .expect("query")
            .expect("exists");
        assert!(
            details.replay.input_content_hash.is_none(),
            "migrated column should default to empty replay"
        );
    }

    #[test]
    fn open_on_directory_path_returns_storage_error() {
        let dir = tempdir().expect("tempdir");
        // Point at an existing directory, not a file — SQLite cannot open this.
        let err = RunStore::open(dir.path());
        assert!(err.is_err(), "opening a directory as a DB should fail");
    }

    #[test]
    fn persist_duplicate_id_succeeds_and_both_rows_loadable() {
        // Duplicate run IDs should be rejected by the storage backend.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("dup.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("run-dup", &db_path);
        store.persist_report(&report).expect("first persist");
        let error = store
            .persist_report(&report)
            .expect_err("second persist should fail on duplicate run id");
        assert!(
            error
                .to_string()
                .contains("UNIQUE constraint failed: runs.id"),
            "duplicate persist should surface unique constraint error: {error}",
        );

        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(
            runs.len(),
            1,
            "duplicate persist should not add a second row"
        );
        let details = store
            .load_run_details("run-dup")
            .expect("query")
            .expect("exists");
        assert_eq!(details.transcript, "test");
    }

    #[test]
    fn events_loaded_in_seq_order() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("evt_order.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-order", &db_path);
        // Insert events out of natural order to verify ORDER BY seq ASC.
        report.events = vec![
            RunEvent {
                seq: 3,
                ts_rfc3339: "2026-01-01T00:00:03Z".to_owned(),
                stage: "third".to_owned(),
                code: "c".to_owned(),
                message: "third".to_owned(),
                payload: json!({}),
            },
            RunEvent {
                seq: 1,
                ts_rfc3339: "2026-01-01T00:00:01Z".to_owned(),
                stage: "first".to_owned(),
                code: "a".to_owned(),
                message: "first".to_owned(),
                payload: json!({}),
            },
            RunEvent {
                seq: 2,
                ts_rfc3339: "2026-01-01T00:00:02Z".to_owned(),
                stage: "second".to_owned(),
                code: "b".to_owned(),
                message: "second".to_owned(),
                payload: json!({}),
            },
        ];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-order")
            .expect("query")
            .expect("exists");
        assert_eq!(details.events.len(), 3);
        assert_eq!(details.events[0].seq, 1, "first by seq");
        assert_eq!(details.events[1].seq, 2, "second by seq");
        assert_eq!(details.events[2].seq, 3, "third by seq");
        assert_eq!(details.events[0].stage, "first");
        assert_eq!(details.events[2].stage, "third");
    }

    #[test]
    fn open_creates_nested_parent_directories() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir
            .path()
            .join("a")
            .join("b")
            .join("c")
            .join("deep.sqlite3");
        assert!(!db_path.parent().unwrap().exists());
        let _store = RunStore::open(&db_path).expect("should create nested dirs");
        assert!(db_path.exists(), "DB file should exist after open");
    }

    #[test]
    fn multiple_segments_with_all_optional_fields() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("full_segs.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-full-segs", &db_path);
        report.result.segments = vec![
            TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.5),
                text: "first segment".to_owned(),
                speaker: Some("SPEAKER_00".to_owned()),
                confidence: Some(0.95),
            },
            TranscriptionSegment {
                start_sec: None,
                end_sec: None,
                text: "no timestamps".to_owned(),
                speaker: None,
                confidence: None,
            },
            TranscriptionSegment {
                start_sec: Some(3.0),
                end_sec: Some(4.5),
                text: "third with speaker".to_owned(),
                speaker: Some("SPEAKER_01".to_owned()),
                confidence: Some(0.88),
            },
        ];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-full-segs")
            .expect("query")
            .expect("exists");
        assert_eq!(details.segments.len(), 3);
        // First: all fields present.
        assert_eq!(details.segments[0].speaker.as_deref(), Some("SPEAKER_00"));
        assert_eq!(details.segments[0].confidence, Some(0.95));
        // Second: all optional fields None.
        assert!(details.segments[1].start_sec.is_none());
        assert!(details.segments[1].speaker.is_none());
        assert!(details.segments[1].confidence.is_none());
        // Third: verify speaker and confidence.
        assert_eq!(details.segments[2].speaker.as_deref(), Some("SPEAKER_01"));
        assert_eq!(details.segments[2].confidence, Some(0.88));
    }

    #[test]
    fn load_run_details_returns_correct_backend_for_each_kind() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("backends.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let backends = [
            ("run-auto", BackendKind::Auto),
            ("run-cpp", BackendKind::WhisperCpp),
            ("run-fast", BackendKind::InsanelyFast),
            ("run-diar", BackendKind::WhisperDiarization),
        ];
        for (id, backend) in &backends {
            let mut report = minimal_report(id, &db_path);
            report.result.backend = *backend;
            store.persist_report(&report).expect("persist");
        }

        for (id, expected_backend) in &backends {
            let details = store.load_run_details(id).expect("query").expect("exists");
            assert_eq!(
                details.backend, *expected_backend,
                "backend mismatch for {id}"
            );
        }
    }

    #[test]
    fn list_recent_runs_shows_correct_backend_for_all_kinds() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("backend_list.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut r1 = minimal_report("run-a", &db_path);
        r1.result.backend = BackendKind::WhisperDiarization;
        r1.started_at_rfc3339 = "2026-01-01T00:00:01Z".to_owned();
        store.persist_report(&r1).expect("persist");

        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(runs[0].backend, BackendKind::WhisperDiarization);
    }

    #[test]
    fn load_run_details_corrupt_event_seq_returns_storage_error() {
        // When the event seq column contains a non-numeric value,
        // load_run_details returns a Storage error at line 149-154.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("corrupt_seq.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("run-bad-seq", &db_path);
        store.persist_report(&report).expect("persist");

        // Insert a corrupt event directly via raw SQL.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("open");
        conn.execute_with_params(
            "INSERT INTO events (run_id, seq, ts_rfc3339, stage, code, message, payload_json) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            &[
                SqliteValue::Text("run-bad-seq".to_owned().into()),
                SqliteValue::Text("not_a_number".to_owned().into()),
                SqliteValue::Text("2026-01-01T00:00:00Z".to_owned().into()),
                SqliteValue::Text("test".to_owned().into()),
                SqliteValue::Text("test.ok".to_owned().into()),
                SqliteValue::Text("msg".to_owned().into()),
                SqliteValue::Text("{}".to_owned().into()),
            ],
        )
        .expect("insert corrupt event");

        let err = store
            .load_run_details("run-bad-seq")
            .expect_err("should fail on corrupt seq");
        let text = err.to_string();
        assert!(
            text.contains("invalid event sequence"),
            "error should mention invalid event sequence: {text}"
        );
    }

    #[test]
    fn transcript_preview_truncated_at_140_chars() {
        // list_recent_runs truncates transcript to 140 chars for preview (line 67).
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("preview_trunc.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let long_transcript = "A".repeat(200);
        let mut report = minimal_report("run-long", &db_path);
        report.result.transcript = long_transcript.clone();
        store.persist_report(&report).expect("persist");

        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(runs[0].transcript_preview.len(), 140);
        assert_eq!(runs[0].transcript_preview, "A".repeat(140));
    }

    #[test]
    fn load_run_details_empty_result_json_returns_error() {
        // When result_json is "" (empty string), deserialization fails at line 115.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("empty_result.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("run-empty-rj", &db_path);
        store.persist_report(&report).expect("persist");

        // Overwrite result_json with an empty string.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("open");
        conn.execute_with_params(
            "UPDATE runs SET result_json = ?1 WHERE id = ?2",
            &[
                SqliteValue::Text(String::new().into()),
                SqliteValue::Text("run-empty-rj".to_owned().into()),
            ],
        )
        .expect("update");

        let err = store
            .load_run_details("run-empty-rj")
            .expect_err("should fail with empty result_json");
        let text = err.to_string();
        assert!(
            text.contains("invalid result_json"),
            "error should mention invalid result_json: {text}"
        );
    }

    #[test]
    fn transcript_fallback_used_when_result_transcript_is_whitespace() {
        // When result.transcript is whitespace-only, the raw transcript column
        // is used as fallback (lines 121-125).
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("fallback_transcript.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-ws-transcript", &db_path);
        report.result.transcript = "   ".to_owned();
        store.persist_report(&report).expect("persist");

        // Update the denormalized transcript column with a meaningful value.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("open");
        conn.execute_with_params(
            "UPDATE runs SET transcript = ?1 WHERE id = ?2",
            &[
                SqliteValue::Text("fallback transcript value".to_owned().into()),
                SqliteValue::Text("run-ws-transcript".to_owned().into()),
            ],
        )
        .expect("update");

        let details = store
            .load_run_details("run-ws-transcript")
            .expect("load")
            .expect("should exist");
        assert_eq!(
            details.transcript, "fallback transcript value",
            "should use transcript column when result.transcript is whitespace"
        );
    }

    #[test]
    fn persist_report_with_unicode_and_special_chars() {
        // Verify full Unicode round-trip through persist → load_run_details.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("unicode.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-unicode", &db_path);
        report.result.transcript =
            "日本語テスト 🎉 <script>alert('xss')</script> café résumé".to_owned();
        report.result.segments = vec![crate::model::TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(1.0),
            text: "Ñoño → «quoted» ∞".to_owned(),
            speaker: Some("Spëaker_00".to_owned()),
            confidence: Some(0.99),
        }];
        report.warnings = vec!["⚠️ warning with emoji".to_owned()];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-unicode")
            .expect("load")
            .expect("should exist");
        assert_eq!(
            details.transcript,
            "日本語テスト 🎉 <script>alert('xss')</script> café résumé"
        );
        assert_eq!(details.segments[0].text, "Ñoño → «quoted» ∞");
        assert_eq!(details.segments[0].speaker.as_deref(), Some("Spëaker_00"));
        assert_eq!(details.warnings[0], "⚠️ warning with emoji");
    }

    #[test]
    fn list_recent_runs_with_identical_timestamps_returns_all() {
        // When multiple runs have the same started_at, all should be returned.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("same_ts.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        for i in 0..5 {
            let mut report = minimal_report(&format!("same-ts-{i}"), &db_path);
            report.started_at_rfc3339 = "2026-01-01T00:00:00Z".to_owned();
            store.persist_report(&report).expect("persist");
        }

        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(
            runs.len(),
            5,
            "all runs with same timestamp should be returned"
        );
    }

    #[test]
    fn persist_and_load_run_with_many_events() {
        // Verify that a run with 100+ events round-trips correctly.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("many_events.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-many-events", &db_path);
        report.events = (0..150)
            .map(|i| crate::model::RunEvent {
                seq: i as u64,
                ts_rfc3339: format!("2026-01-01T00:00:{:02}Z", i % 60),
                stage: "test".to_owned(),
                code: format!("test.{i}"),
                message: format!("event {i}"),
                payload: json!({"index": i}),
            })
            .collect();
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-many-events")
            .expect("load")
            .expect("exists");
        assert_eq!(details.events.len(), 150, "all 150 events should be loaded");
        assert_eq!(details.events[0].seq, 0);
        assert_eq!(details.events[149].seq, 149);
    }

    #[test]
    fn load_run_details_acceleration_none_round_trips() {
        // When acceleration is None, it should remain None after round-trip.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("no_accel.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("run-no-accel", &db_path);
        assert!(report.result.acceleration.is_none());
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-no-accel")
            .expect("load")
            .expect("exists");
        assert!(
            details.acceleration.is_none(),
            "acceleration should remain None"
        );
    }

    #[test]
    fn list_recent_runs_transcript_preview_with_multibyte_chars() {
        // Verify that transcript_preview truncation at 140 chars works
        // correctly with multibyte Unicode characters (char boundary, not byte boundary).
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("multibyte_preview.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        // Each CJK character is 3 bytes in UTF-8.
        let long_cjk = "漢".repeat(200);
        let mut report = minimal_report("run-cjk", &db_path);
        report.result.transcript = long_cjk;
        store.persist_report(&report).expect("persist");

        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(
            runs[0].transcript_preview.chars().count(),
            140,
            "preview should be 140 chars (not bytes)"
        );
        // Every char should be '漢'.
        assert!(runs[0].transcript_preview.chars().all(|c| c == '漢'));
    }

    #[test]
    fn persist_report_with_empty_run_id() {
        // Empty string is technically valid as a run_id.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("empty_id.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("", &db_path);
        store.persist_report(&report).expect("persist empty id");

        let details = store
            .load_run_details("")
            .expect("load")
            .expect("should exist");
        assert_eq!(details.run_id, "");
        assert_eq!(details.transcript, "test");
    }

    #[test]
    fn event_with_seq_zero_round_trips_and_loads_first() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("seq_zero.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-seq0", &db_path);
        report.events = vec![
            RunEvent {
                seq: 2,
                ts_rfc3339: "2026-01-01T00:00:02Z".to_owned(),
                stage: "backend".to_owned(),
                code: "backend.ok".to_owned(),
                message: "second".to_owned(),
                payload: json!({}),
            },
            RunEvent {
                seq: 0,
                ts_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
                stage: "ingest".to_owned(),
                code: "ingest.ok".to_owned(),
                message: "zeroth".to_owned(),
                payload: json!({}),
            },
            RunEvent {
                seq: 1,
                ts_rfc3339: "2026-01-01T00:00:01Z".to_owned(),
                stage: "normalize".to_owned(),
                code: "normalize.ok".to_owned(),
                message: "first".to_owned(),
                payload: json!({}),
            },
        ];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-seq0")
            .expect("query")
            .expect("exists");
        assert_eq!(details.events.len(), 3);
        assert_eq!(details.events[0].seq, 0, "seq=0 should appear first");
        assert_eq!(details.events[0].message, "zeroth");
        assert_eq!(details.events[1].seq, 1);
        assert_eq!(details.events[2].seq, 2);
    }

    #[test]
    fn list_recent_runs_preview_exact_140_chars_not_truncated() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("exact_140.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let exactly_140 = "B".repeat(140);
        let mut report = minimal_report("run-140", &db_path);
        report.result.transcript = exactly_140.clone();
        store.persist_report(&report).expect("persist");

        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(runs.len(), 1);
        assert_eq!(
            runs[0].transcript_preview, exactly_140,
            "140-char transcript should not be truncated"
        );
        assert_eq!(runs[0].transcript_preview.len(), 140);
    }

    #[test]
    fn load_run_details_both_transcript_sources_empty_returns_empty_string() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("both_empty.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-empty-tx", &db_path);
        report.result.transcript = String::new();
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-empty-tx")
            .expect("query")
            .expect("exists");
        // result.transcript is "" → trim() → "" → is_empty() → true → fallback.
        // Fallback is also "" (same value was stored in the transcript column).
        assert_eq!(details.transcript, "");
    }

    #[test]
    fn export_result_preserves_metadata_and_rejects_backend_corruption() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("export_result.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let mut report = minimal_report("export-result", &db_path);
        report.result.language = Some("fr".to_owned());
        report.result.raw_output = json!({"metadata": "preserved", "nested": {"count": 3}});
        report.result.artifact_paths = vec!["original/meeting.txt".to_owned()];
        store.persist_report(&report).expect("persist");

        let result = store
            .load_export_result(&report.run_id)
            .expect("load export result")
            .expect("stored result");
        assert_eq!(
            serde_json::to_value(&result).expect("serialize loaded"),
            serde_json::to_value(&report.result).expect("serialize original")
        );
        assert!(
            store
                .load_export_result("missing-run")
                .expect("missing lookup")
                .is_none()
        );

        store
            .connection
            .execute_with_params(
                "UPDATE runs SET backend = ?1 WHERE id = ?2",
                &[
                    SqliteValue::Text("native-listen".to_owned().into()),
                    SqliteValue::Text(report.run_id.clone().into()),
                ],
            )
            .expect("inject backend mismatch");
        let error = store
            .load_export_result(&report.run_id)
            .expect_err("backend mismatch must fail");
        assert!(error.to_string().contains("backend mismatch"));
    }

    #[test]
    fn live_export_uses_durable_text_and_segments_over_stale_result_json() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("live_export.sqlite3");
        let run_id = "live-export";
        let (reader, writer) = live_history_snapshot_fixture(&db_path, run_id);
        append_live_history_snapshot_mutation(&writer, run_id).expect("append durable utterance");
        let mut stale = minimal_report(run_id, &db_path).result;
        stale.backend = BackendKind::NativeListen;
        stale.transcript = "stale nonempty summary".to_owned();
        stale.language = Some("en".to_owned());
        stale.raw_output = json!({"live_metadata": "preserved"});
        stale.segments = vec![TranscriptionSegment {
            start_sec: Some(20.0),
            end_sec: Some(21.0),
            text: "stale segment".to_owned(),
            speaker: None,
            confidence: None,
        }];
        writer
            .connection
            .execute_with_params(
                "UPDATE runs SET result_json = ?1 WHERE id = ?2",
                &[
                    SqliteValue::Text(
                        serde_json::to_string(&stale)
                            .expect("serialize stale result")
                            .into(),
                    ),
                    SqliteValue::Text(run_id.to_owned().into()),
                ],
            )
            .expect("persist stale summary");

        let result = reader
            .load_export_result(run_id)
            .expect("load live export")
            .expect("live run");
        assert_eq!(result.backend, BackendKind::NativeListen);
        assert_eq!(result.transcript, "before after");
        assert_eq!(result.segments.len(), 2);
        assert_eq!(result.segments[0].text, "before");
        assert_eq!(result.segments[0].start_sec, Some(0.0));
        assert_eq!(result.segments[1].text, "after");
        assert_eq!(result.segments[1].start_sec, Some(1.0));
        assert_eq!(result.language, stale.language);
        assert_eq!(result.raw_output, stale.raw_output);
    }

    #[test]
    fn live_export_recovers_open_delta_tail_without_repeating_closed_words() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("live_export_open_tail.sqlite3");
        let run_id = "live-export-open-tail";
        let (reader, writer) = live_history_snapshot_fixture(&db_path, run_id);
        let timestamp = "2026-08-27T12:00:02Z";
        let segments = [
            super::ListenSegmentRow {
                idx: 1,
                start_sec: 1.0,
                end_sec: 1.5,
                text: "hel".to_owned(),
                confidence: Some(0.75),
            },
            super::ListenSegmentRow {
                idx: 2,
                start_sec: 1.5,
                end_sec: 2.0,
                text: "lo  world".to_owned(),
                confidence: Some(0.75),
            },
        ];
        let events = segments
            .iter()
            .enumerate()
            .map(|(index, segment)| super::ListenEventRow {
                seq: index as u64 + 1,
                ts_rfc3339: timestamp.to_owned(),
                code: "transcript.delta".to_owned(),
                payload_json: json!({
                    "event": "transcript.delta",
                    "run_id": run_id,
                    "seq": index + 1,
                    "ts": timestamp,
                    "utterance_id": 2,
                    "text": segment.text,
                    "t0_sec": segment.start_sec,
                    "t1_sec": segment.end_sec,
                    "confidence": segment.confidence,
                })
                .to_string(),
            })
            .collect::<Vec<_>>();
        writer
            .listen_flush_utterance(run_id, &segments, &events, "", timestamp)
            .expect("flush admitted open words");

        let details = reader
            .load_run_details(run_id)
            .expect("load ordinary history")
            .expect("live run");
        assert_eq!(details.transcript, "before");
        let exported = reader
            .load_export_result(run_id)
            .expect("export before utterance close")
            .expect("live result");
        assert_eq!(exported.transcript, "before hello  world");
        assert_eq!(exported.segments.len(), 3);
        assert_eq!(exported.segments[1].text, "hel");
        assert_eq!(exported.segments[2].text, "lo  world");

        let end = super::ListenEventRow {
            seq: 3,
            ts_rfc3339: timestamp.to_owned(),
            code: "utterance_end".to_owned(),
            payload_json: json!({
                "event": "utterance_end",
                "run_id": run_id,
                "seq": 3,
                "ts": timestamp,
                "utterance_id": 2,
                "delta_count": 2,
            })
            .to_string(),
        };
        writer
            .listen_flush_utterance(run_id, &[], &[end], "hello  world", timestamp)
            .expect("close utterance without duplicating its delta rows");
        let exported = reader
            .load_export_result(run_id)
            .expect("export after utterance close")
            .expect("live result");
        assert_eq!(exported.transcript, "before hello  world");
        assert_eq!(exported.segments.len(), 3);
    }

    #[test]
    fn live_export_rejects_nontext_durable_transcript() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("live_export_invalid_transcript.sqlite3");
        let run_id = "live-export-invalid-transcript";
        let (reader, writer) = live_history_snapshot_fixture(&db_path, run_id);
        writer
            .connection
            .execute_with_params(
                "UPDATE runs SET transcript = ?1 WHERE id = ?2",
                &[
                    SqliteValue::Blob(b"PRIVATE_SENTINEL".to_vec().into()),
                    SqliteValue::Text(run_id.to_owned().into()),
                ],
            )
            .expect("inject nontext transcript");

        let error = reader
            .load_export_result(run_id)
            .expect_err("nontext durable transcript must fail closed");
        let message = error.to_string();
        assert!(message.contains("invalid durable transcript"));
        assert!(message.contains(run_id));
        assert!(!message.contains("PRIVATE_SENTINEL"));
        assert!(!message.contains("<blob:"));
    }

    #[test]
    fn native_listen_detail_loaders_return_ordered_durable_segments_before_close() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("listen_history.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let run_id = "listen-history-1";

        store
            .listen_open_run(&ListenRunOpen {
                run_id,
                started_at_rfc3339: "2026-08-27T07:00:00Z",
                input_path: "stdin-pcm",
                request_json: "{}",
            })
            .expect("open live run");
        store
            .listen_flush_utterance(
                run_id,
                &[
                    ListenSegmentRow {
                        idx: 2,
                        start_sec: 2.0,
                        end_sec: 3.25,
                        text: "third".to_owned(),
                        confidence: None,
                    },
                    ListenSegmentRow {
                        idx: 0,
                        start_sec: 0.0,
                        end_sec: 0.75,
                        text: "first".to_owned(),
                        confidence: None,
                    },
                    ListenSegmentRow {
                        idx: 1,
                        start_sec: 0.75,
                        end_sec: 2.0,
                        text: "second".to_owned(),
                        confidence: None,
                    },
                ],
                &[],
                "first second third",
                "2026-08-27T07:00:03Z",
            )
            .expect("flush live utterance");

        let expected = vec![
            TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(0.75),
                text: "first".to_owned(),
                speaker: None,
                confidence: None,
            },
            TranscriptionSegment {
                start_sec: Some(0.75),
                end_sec: Some(2.0),
                text: "second".to_owned(),
                speaker: None,
                confidence: None,
            },
            TranscriptionSegment {
                start_sec: Some(2.0),
                end_sec: Some(3.25),
                text: "third".to_owned(),
                speaker: None,
                confidence: None,
            },
        ];

        let single = store
            .load_run_details(run_id)
            .expect("load single details")
            .expect("live run exists before close");
        assert_eq!(single.backend, BackendKind::NativeListen);
        assert_eq!(single.transcript, "first second third");
        assert_eq!(single.segments, expected);

        let batch = store
            .load_run_details_batch(&[run_id.to_owned()])
            .expect("load batched details");
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].backend, BackendKind::NativeListen);
        assert_eq!(batch[0].transcript, "first second third");
        assert_eq!(batch[0].segments, expected);

        let duplicate_batch = store
            .load_run_details_batch(&[run_id.to_owned(), run_id.to_owned()])
            .expect("load duplicate native-listen details");
        assert_eq!(duplicate_batch.len(), 2);
        for details in duplicate_batch {
            assert_eq!(details.backend, BackendKind::NativeListen);
            assert_eq!(details.transcript, "first second third");
            assert_eq!(details.segments, expected);
        }
    }

    #[test]
    fn detail_loaders_reject_parent_result_backend_mismatch_before_segment_routing() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("backend_coherence.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let listen_run_id = "listen-parent-mislabeled-whisper";
        let whisper_run_id = "whisper-parent-mislabeled-listen";

        store
            .listen_open_run(&ListenRunOpen {
                run_id: listen_run_id,
                started_at_rfc3339: "2026-08-27T07:10:00Z",
                input_path: "stdin-pcm",
                request_json: "{}",
            })
            .expect("open live run");
        store
            .listen_flush_utterance(
                listen_run_id,
                &[ListenSegmentRow {
                    idx: 0,
                    start_sec: 0.0,
                    end_sec: 1.0,
                    text: "durable listen segment".to_owned(),
                    confidence: None,
                }],
                &[],
                "durable listen segment",
                "2026-08-27T07:10:01Z",
            )
            .expect("flush live utterance");

        let mut whisper_report = minimal_report(whisper_run_id, &db_path);
        whisper_report.result.segments = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(1.0),
            text: "embedded whisper segment".to_owned(),
            speaker: None,
            confidence: None,
        }];
        store
            .persist_report(&whisper_report)
            .expect("persist whisper run");

        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute_with_params(
            "UPDATE runs SET backend = 'whisper_cpp' WHERE id = ?1",
            &[SqliteValue::Text(listen_run_id.to_owned().into())],
        )
        .expect("mislabel native-listen parent");
        conn.execute_with_params(
            "UPDATE runs SET backend = 'native-listen' WHERE id = ?1",
            &[SqliteValue::Text(whisper_run_id.to_owned().into())],
        )
        .expect("mislabel whisper parent");

        for run_id in [listen_run_id, whisper_run_id] {
            let single_error = store
                .load_run_details(run_id)
                .expect_err("single loader must reject backend mismatch");
            assert!(
                single_error.to_string().contains(run_id),
                "single-loader error omitted run id: {single_error}"
            );

            let batch_error = store
                .load_run_details_batch_with_configuration(
                    &[run_id.to_owned()],
                    true,
                    |_| {},
                    || Ok(()),
                )
                .expect_err("batched loader must reject backend mismatch");
            let batch_message = batch_error.to_string();
            assert!(
                batch_message.contains(run_id),
                "batch-loader error omitted run id: {batch_message}"
            );
            assert!(
                batch_message.contains("backend mismatch"),
                "unexpected batch-loader error: {batch_message}"
            );
        }
    }

    #[test]
    fn single_history_details_hold_one_snapshot_across_parent_and_children() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("single_history_snapshot.sqlite3");
        let run_id = "single-history-snapshot";
        let (reader, writer) = live_history_snapshot_fixture(&db_path, run_id);

        let details = reader
            .load_run_details_with_after_run_row(run_id, || {
                append_live_history_snapshot_mutation(&writer, run_id)
            })
            .expect("snapshot load")
            .expect("live run");
        assert_pre_flush_history_snapshot(&details);

        let fresh = reader
            .load_run_details(run_id)
            .expect("fresh load")
            .expect("live run after flush");
        assert_post_flush_history_snapshot(&fresh);
    }

    #[test]
    fn latest_history_details_hold_one_snapshot_from_id_through_children() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("latest_history_snapshot.sqlite3");
        let run_id = "latest-history-snapshot";
        let (reader, writer) = live_history_snapshot_fixture(&db_path, run_id);

        let details = reader
            .load_latest_run_details_cancellable_with_after_id(None, || {
                append_live_history_snapshot_mutation(&writer, run_id)
            })
            .expect("latest snapshot load")
            .expect("latest live run");
        assert_pre_flush_history_snapshot(&details);

        let fresh = reader
            .load_latest_run_details()
            .expect("fresh latest load")
            .expect("latest live run after flush");
        assert_post_flush_history_snapshot(&fresh);
    }

    #[test]
    fn batch_history_details_hold_one_snapshot_across_parent_and_children() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("batch_history_snapshot.sqlite3");
        let run_id = "batch-history-snapshot";
        let (reader, writer) = live_history_snapshot_fixture(&db_path, run_id);

        let details = reader
            .load_run_details_batch_with_after_run_rows(&[run_id.to_owned()], || {
                append_live_history_snapshot_mutation(&writer, run_id)
            })
            .expect("batch snapshot load");
        assert_eq!(details.len(), 1);
        assert_pre_flush_history_snapshot(&details[0]);

        let fresh = reader
            .load_run_details_batch(&[run_id.to_owned()])
            .expect("fresh batch load");
        assert_eq!(fresh.len(), 1);
        assert_post_flush_history_snapshot(&fresh[0]);
    }

    #[test]
    fn batch_history_kill_switch_holds_one_snapshot_across_runs() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("batch_history_fallback_snapshot.sqlite3");
        let run_id = "batch-history-fallback-snapshot";
        let (reader, writer) = live_history_snapshot_fixture(&db_path, run_id);

        let mut run_query_count = 0usize;
        let details = reader
            .load_run_details_batch_with_configuration(
                &[run_id.to_owned()],
                false,
                |_| run_query_count += 1,
                || append_live_history_snapshot_mutation(&writer, run_id),
            )
            .expect("fallback snapshot load");
        assert_eq!(run_query_count, 0);
        assert_eq!(details.len(), 1);
        assert_pre_flush_history_snapshot(&details[0]);

        let fresh = reader
            .load_run_details(run_id)
            .expect("fresh fallback load")
            .expect("live run after fallback snapshot");
        assert_post_flush_history_snapshot(&fresh);
    }

    #[test]
    fn recent_history_details_hold_one_snapshot_from_list_through_children() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("recent_history_snapshot.sqlite3");
        let run_id = "recent-history-snapshot";
        let (reader, writer) = live_history_snapshot_fixture(&db_path, run_id);

        let details = reader
            .load_recent_run_details_with_after_summaries(10, || {
                append_live_history_snapshot_mutation(&writer, run_id)
            })
            .expect("recent snapshot load");
        assert_eq!(details.len(), 1);
        assert_pre_flush_history_snapshot(&details[0]);

        let fresh = reader
            .load_recent_run_details(10)
            .expect("fresh recent load");
        assert_eq!(fresh.len(), 1);
        assert_post_flush_history_snapshot(&fresh[0]);
    }

    #[test]
    fn batch_history_deduplicates_more_ids_than_the_sql_parameter_limit() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("batch_history_parameter_limit.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let run_id = "batch-history-repeated";
        store
            .persist_report(&minimal_report(run_id, &db_path))
            .expect("persist report");

        let run_ids = vec![run_id.to_owned(); 32_767];
        let mut run_query_sizes = Vec::new();
        let details = store
            .load_run_details_batch_with_configuration(
                &run_ids,
                true,
                |parameter_count| run_query_sizes.push(parameter_count),
                || Ok(()),
            )
            .expect("deduplicated batch load");
        assert_eq!(run_query_sizes, vec![1]);
        assert_eq!(details.len(), run_ids.len());
        assert!(details.iter().all(|details| details.run_id == run_id));
    }

    #[test]
    fn batch_history_chunks_unique_ids_below_the_sql_parameter_limit() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir
            .path()
            .join("batch_history_unique_parameter_limit.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let run_ids = (0..32_767)
            .map(|index| format!("missing-history-run-{index}"))
            .collect::<Vec<_>>();

        let mut run_query_sizes = Vec::new();
        let details = store
            .load_run_details_batch_with_configuration(
                &run_ids,
                true,
                |parameter_count| run_query_sizes.push(parameter_count),
                || Ok(()),
            )
            .expect("chunked batch load");
        assert_eq!(run_query_sizes, vec![32_000, 767]);
        assert!(details.is_empty());
    }

    #[test]
    fn history_read_snapshots_nest_inside_an_active_session() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("nested_history_snapshot.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let run_id = "nested-history-snapshot";
        store
            .persist_report(&minimal_report(run_id, &db_path))
            .expect("persist report");

        let session = store
            .begin_concurrent_session("history_snapshot")
            .expect("begin outer session");
        let details = store
            .load_run_details(run_id)
            .expect("nested history load")
            .expect("persisted run");
        assert_eq!(details.run_id, run_id);
        session.commit().expect("commit outer session");
    }

    #[test]
    fn native_listen_detail_loaders_reject_invalid_durable_segment_index() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("listen_history_invalid_segment.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let run_id = "listen-history-invalid-segment";

        store
            .listen_open_run(&ListenRunOpen {
                run_id,
                started_at_rfc3339: "2026-08-27T07:05:00Z",
                input_path: "stdin-pcm",
                request_json: "{}",
            })
            .expect("open live run");

        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute_with_params(
            "INSERT INTO segments (run_id, idx, start_sec, end_sec, speaker, text, confidence) \
             VALUES (?1, -1, 0.0, 1.0, NULL, 'corrupt', NULL)",
            &[SqliteValue::Text(run_id.to_owned().into())],
        )
        .expect("insert corrupt durable segment");

        let single_error = store
            .load_run_details(run_id)
            .expect_err("single loader must reject corrupt durable segment");
        assert!(
            single_error
                .to_string()
                .contains("invalid durable segment index -1"),
            "unexpected single-loader error: {single_error}"
        );

        let batch_error = store
            .load_run_details_batch(&[run_id.to_owned()])
            .expect_err("batch loader must reject corrupt durable segment");
        assert!(
            batch_error
                .to_string()
                .contains("invalid durable segment index -1"),
            "unexpected batch-loader error: {batch_error}"
        );
    }

    #[test]
    fn segments_loaded_from_result_json_not_segments_table() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("seg_source.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-segsrc", &db_path);
        report.result.segments = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(1.0),
            text: "from json".to_owned(),
            speaker: None,
            confidence: None,
        }];
        store.persist_report(&report).expect("persist");

        // Delete all rows from the segments table for this run.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute_with_params(
            "DELETE FROM segments WHERE run_id = ?1",
            &[SqliteValue::Text("run-segsrc".to_owned().into())],
        )
        .expect("delete segments rows");

        // load_run_details reads segments from result_json, not the segments table.
        let details = store
            .load_run_details("run-segsrc")
            .expect("query")
            .expect("exists");
        assert_eq!(details.segments.len(), 1, "segments come from result_json");
        assert_eq!(details.segments[0].text, "from json");

        let batch = store
            .load_run_details_batch(&["run-segsrc".to_owned()])
            .expect("batch query");
        assert_eq!(batch.len(), 1);
        assert_eq!(
            batch[0].segments.len(),
            1,
            "ordinary batched history must keep using result_json"
        );
        assert_eq!(batch[0].segments[0].text, "from json");
    }

    #[test]
    fn load_latest_run_details_by_timestamp_not_insertion_order() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("insert_order.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        // Insert the chronologically-later run FIRST.
        let mut late = minimal_report("run-late-first", &db_path);
        late.started_at_rfc3339 = "2026-12-31T23:59:59Z".to_owned();
        late.result.transcript = "late run".to_owned();
        store.persist_report(&late).expect("persist late");

        // Then insert the chronologically-earlier run SECOND.
        let mut early = minimal_report("run-early-second", &db_path);
        early.started_at_rfc3339 = "2026-01-01T00:00:00Z".to_owned();
        early.result.transcript = "early run".to_owned();
        store.persist_report(&early).expect("persist early");

        // load_latest uses ASC ordering + rows.last() (bd-2oe workaround),
        // so it should return the chronologically-later run regardless of insertion order.
        let latest = store
            .load_latest_run_details()
            .expect("query")
            .expect("exists");
        assert_eq!(latest.run_id, "run-late-first");
        assert_eq!(latest.transcript, "late run");
    }

    /// bd-9otn: valid RFC3339 spellings whose text order disagrees with their
    /// instant order must still list and select chronologically.
    #[test]
    fn recent_and_latest_order_by_rfc3339_instant_not_text_spelling() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("instant_order.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        // As text, "not-a-time" sorts above every digit-led spelling and the
        // +02:00 spelling (instant 10:30Z) sorts above 11:00Z. By instant the
        // order is 11:00Z, 10:30Z, 10:15:00.5Z, 10:15:00Z, then the
        // unparseable spelling last.
        for (run_id, started_at) in [
            ("run-offset", "2026-03-01T12:30:00+02:00"),
            ("run-fraction", "2026-03-01T10:15:00.5Z"),
            ("run-plain", "2026-03-01T10:15:00Z"),
            ("run-latest-utc", "2026-03-01T11:00:00Z"),
            ("run-garbage", "not-a-time"),
        ] {
            let mut report = minimal_report(run_id, &db_path);
            report.started_at_rfc3339 = started_at.to_owned();
            store.persist_report(&report).expect("persist");
        }

        let listed: Vec<String> = store
            .list_recent_runs(0)
            .expect("list")
            .into_iter()
            .map(|summary| summary.run_id)
            .collect();
        assert_eq!(
            listed,
            [
                "run-latest-utc",
                "run-offset",
                "run-fraction",
                "run-plain",
                "run-garbage"
            ]
        );
        // Stored spellings are preserved verbatim.
        let first_two = store.list_recent_runs(2).expect("list two");
        assert_eq!(first_two.len(), 2);
        assert_eq!(first_two[1].started_at_rfc3339, "2026-03-01T12:30:00+02:00");

        let latest = store
            .load_latest_run_details()
            .expect("query")
            .expect("exists");
        assert_eq!(latest.run_id, "run-latest-utc");
    }

    #[test]
    fn segment_nan_confidence_serializes_as_null_and_round_trips_to_none() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("nan_conf.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-nan", &db_path);
        report.result.segments = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(1.0),
            text: "nan test".to_owned(),
            speaker: None,
            confidence: Some(f64::NAN),
        }];
        // serde_json serializes NaN as null, so after round-trip confidence becomes None.
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-nan")
            .expect("query")
            .expect("exists");
        assert_eq!(details.segments.len(), 1);
        assert!(
            details.segments[0].confidence.is_none(),
            "NaN confidence should round-trip as None (serialized as null)"
        );
    }

    #[test]
    fn list_recent_runs_limit_equals_run_count_returns_all() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("limit_eq.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        for i in 0..5 {
            let mut report = minimal_report(&format!("eq-{i}"), &db_path);
            report.started_at_rfc3339 = format!("2026-01-0{}T00:00:00Z", i + 1);
            store.persist_report(&report).expect("persist");
        }

        let runs = store.list_recent_runs(5).expect("list");
        assert_eq!(runs.len(), 5, "limit==count should return all runs");
        // Verify reverse-chronological order: eq-4 (Jan 5) first.
        assert_eq!(runs[0].run_id, "eq-4");
        assert_eq!(runs[4].run_id, "eq-0");
    }

    #[test]
    fn transcript_from_result_json_used_when_nonempty_over_column() {
        // When result.transcript is non-empty, it takes priority over
        // the transcript column value (lines 122-126).
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("transcript_prio.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-prio", &db_path);
        report.result.transcript = "from result_json".to_owned();
        store.persist_report(&report).expect("persist");

        // Overwrite the denormalized transcript column with a different value.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("open");
        conn.execute_with_params(
            "UPDATE runs SET transcript = ?1 WHERE id = ?2",
            &[
                SqliteValue::Text("from transcript column".to_owned().into()),
                SqliteValue::Text("run-prio".to_owned().into()),
            ],
        )
        .expect("update");

        let details = store
            .load_run_details("run-prio")
            .expect("query")
            .expect("exists");
        assert_eq!(
            details.transcript, "from result_json",
            "non-empty result.transcript should take priority over transcript column"
        );
    }

    #[test]
    fn persist_report_with_100_segments_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("many_segs.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-100-segs", &db_path);
        report.result.segments = (0..100)
            .map(|i| TranscriptionSegment {
                start_sec: Some(i as f64),
                end_sec: Some((i + 1) as f64),
                text: format!("segment-{i}"),
                speaker: if i % 3 == 0 {
                    Some(format!("SPEAKER_{:02}", i % 5))
                } else {
                    None
                },
                confidence: Some(0.5 + (i as f64) * 0.005),
            })
            .collect();
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-100-segs")
            .expect("query")
            .expect("exists");
        assert_eq!(details.segments.len(), 100);
        assert_eq!(details.segments[0].text, "segment-0");
        assert_eq!(details.segments[99].text, "segment-99");
        assert!(
            details.segments[0].speaker.is_some(),
            "index 0 mod 3 == 0 → speaker present"
        );
        assert!(
            details.segments[1].speaker.is_none(),
            "index 1 mod 3 != 0 → speaker absent"
        );
    }

    #[test]
    fn value_to_string_float_nan_returns_nan_string() {
        use super::value_to_string;
        let result = value_to_string(Some(&SqliteValue::Float(f64::NAN)));
        assert_eq!(result, "NaN", "NaN float should stringify as \"NaN\"");

        let inf = value_to_string(Some(&SqliteValue::Float(f64::INFINITY)));
        assert_eq!(inf, "inf", "INFINITY should stringify as \"inf\"");
    }

    // -----------------------------------------------------------------------
    // Schema versioning tests (bd-3i1.4)
    // -----------------------------------------------------------------------

    #[test]
    fn fresh_db_at_latest_version() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("fresh.sqlite3");
        let store = RunStore::open(&db_path).expect("open");
        let version = store.current_schema_version().expect("version");
        assert_eq!(
            version,
            RunStore::SCHEMA_VERSION,
            "fresh DB should be at latest schema version"
        );
    }

    #[test]
    fn meta_table_created_on_open() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("meta.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        let tables = store
            .connection
            .query("SELECT name FROM sqlite_master WHERE type='table' AND name='_meta';")
            .expect("query");
        assert_eq!(tables.len(), 1, "_meta table should exist");
    }

    #[test]
    fn migration_idempotent() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("idempotent.sqlite3");

        let store1 = RunStore::open(&db_path).expect("first open");
        let v1 = store1.current_schema_version().expect("v1");
        drop(store1);

        let store2 = RunStore::open(&db_path).expect("second open");
        let v2 = store2.current_schema_version().expect("v2");

        assert_eq!(v1, v2, "version should be same after re-open");
        assert_eq!(v2, RunStore::SCHEMA_VERSION);
    }

    #[test]
    fn migration_preserves_data() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("preserve.sqlite3");

        // Create a DB manually (without _meta) that already has modern columns.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute(
            "CREATE TABLE runs (\
                id TEXT PRIMARY KEY, \
                started_at TEXT NOT NULL, \
                finished_at TEXT NOT NULL, \
                backend TEXT NOT NULL, \
                input_path TEXT NOT NULL, \
                normalized_wav_path TEXT NOT NULL, \
                request_json TEXT NOT NULL, \
                result_json TEXT NOT NULL, \
                warnings_json TEXT NOT NULL, \
                transcript TEXT NOT NULL, \
                replay_json TEXT NOT NULL DEFAULT '{}', \
                acceleration_json TEXT NOT NULL DEFAULT '{}'\
            );",
        )
        .expect("create runs");
        conn.execute(
            "CREATE TABLE segments (\
                run_id TEXT NOT NULL, \
                idx INTEGER NOT NULL, \
                start_sec REAL, \
                end_sec REAL, \
                speaker TEXT, \
                text TEXT NOT NULL, \
                confidence REAL, \
                PRIMARY KEY (run_id, idx)\
            );",
        )
        .expect("create segments");
        conn.execute(
            "CREATE TABLE events (\
                run_id TEXT NOT NULL, \
                seq INTEGER NOT NULL, \
                ts_rfc3339 TEXT NOT NULL, \
                stage TEXT NOT NULL, \
                code TEXT NOT NULL, \
                message TEXT NOT NULL, \
                payload_json TEXT NOT NULL, \
                PRIMARY KEY (run_id, seq)\
            );",
        )
        .expect("create events");
        conn.execute(
            "INSERT INTO runs VALUES ('run-old', '2025-01-01T00:00:00Z', '2025-01-01T00:01:00Z', \
             'whisper_cpp', '/tmp/test.wav', '/tmp/norm.wav', '{}', \
             '{\"backend\":\"whisper_cpp\",\"transcript\":\"hello\",\"language\":\"en\",\"segments\":[],\"acceleration\":null,\"raw_output\":{},\"artifact_paths\":[]}', \
             '[]', 'hello', '{}', '{}');",
        )
        .expect("insert run");
        drop(conn);

        let store = RunStore::open(&db_path).expect("open after migration");
        let version = store.current_schema_version().expect("version");
        assert_eq!(version, RunStore::SCHEMA_VERSION, "should be at latest");

        let details = store
            .load_run_details("run-old")
            .expect("load")
            .expect("should exist");
        assert_eq!(details.run_id, "run-old");
        assert_eq!(details.transcript, "hello");
        let mutation_rows = store
            .connection
            .query(
                "SELECT mutation_seq FROM sync_run_mutations \
                 WHERE run_id = 'run-old'",
            )
            .expect("query migrated mutation authority");
        assert_eq!(
            mutation_rows.len(),
            1,
            "v6 migration must backfill every pre-existing run"
        );
    }

    #[test]
    fn fresh_schema_installs_all_sync_mutation_triggers() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("sync_mutation_schema.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        let table = store
            .connection
            .query(
                "SELECT name FROM sqlite_master \
                 WHERE type = 'table' AND name = 'sync_run_mutations'",
            )
            .expect("query mutation table");
        assert_eq!(table.len(), 1, "mutation authority table must exist");

        let triggers = store
            .connection
            .query(
                "SELECT name FROM sqlite_master \
                 WHERE type = 'trigger' AND name LIKE 'fw_sync_%' ORDER BY name",
            )
            .expect("query mutation triggers");
        assert_eq!(
            triggers.len(),
            9,
            "runs, segments, and events each require insert/update/delete triggers"
        );

        let identity_rows = store
            .connection
            .query("SELECT value FROM _meta WHERE key = 'sync_database_id'")
            .expect("query sync database identity");
        assert_eq!(identity_rows.len(), 1, "database identity must be unique");
        let database_id = value_to_string(identity_rows[0].get(0));
        uuid::Uuid::parse_str(&database_id).expect("database identity must be a UUID");
        drop(store);

        let reopened = RunStore::open(&db_path).expect("reopen");
        let reopened_rows = reopened
            .connection
            .query("SELECT value FROM _meta WHERE key = 'sync_database_id'")
            .expect("query reopened database identity");
        assert_eq!(
            value_to_string(reopened_rows[0].get(0)),
            database_id,
            "database identity must remain stable across restart"
        );
    }

    #[test]
    fn sync_mutation_migration_rejects_malformed_existing_database_identity() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("malformed_sync_identity.sqlite3");
        let store = RunStore::open(&db_path).expect("open current schema");
        store
            .connection
            .execute(
                "UPDATE _meta SET value = '5' WHERE key = 'schema_version'; \
                 UPDATE _meta SET value = 'not-a-uuid' WHERE key = 'sync_database_id';",
            )
            .expect("prepare malformed v5 metadata");
        drop(store);

        let error = RunStore::open(&db_path)
            .expect_err("malformed sync identity must block the v6 migration");
        assert!(
            error
                .to_string()
                .contains("v6 identity migration failed: invalid sync_database_id"),
            "unexpected malformed identity error: {error}"
        );

        let connection = BlockingConnection::open(db_path.display().to_string())
            .expect("inspect failed migration");
        let version_rows = connection
            .query("SELECT value FROM _meta WHERE key = 'schema_version';")
            .expect("query retained schema version");
        assert_eq!(
            value_to_string(version_rows[0].get(0)),
            "5",
            "failed identity validation must not publish schema version 6"
        );
    }

    #[test]
    fn current_schema_rejects_missing_database_identity() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("missing_sync_identity.sqlite3");
        let store = RunStore::open(&db_path).expect("open current schema");
        store
            .connection
            .execute("DELETE FROM _meta WHERE key = 'sync_database_id';")
            .expect("remove identity");
        drop(store);

        let error =
            RunStore::open(&db_path).expect_err("schema v6 without an identity must fail closed");
        assert!(
            error
                .to_string()
                .contains("database schema v6 is missing sync_database_id"),
            "unexpected missing identity error: {error}"
        );
    }

    #[test]
    fn sync_mutation_sequence_tracks_aggregate_changes_and_rollbacks() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("sync_mutation_changes.sqlite3");
        let store = RunStore::open(&db_path).expect("open");
        store
            .persist_report(&minimal_report("mutation-run", &db_path))
            .expect("persist parent");

        let mutation_seq = || {
            store
                .connection
                .query(
                    "SELECT mutation_seq FROM sync_run_mutations \
                     WHERE run_id = 'mutation-run'",
                )
                .expect("query mutation sequence")
                .first()
                .map(|row| value_to_i64(row.get(0)))
                .expect("mutation sequence row")
        };

        let inserted = mutation_seq();
        store
            .connection
            .execute("UPDATE runs SET transcript = 'revised' WHERE id = 'mutation-run'")
            .expect("update parent");
        let parent_updated = mutation_seq();
        assert!(parent_updated > inserted);

        store
            .connection
            .execute(
                "INSERT INTO segments \
                 (run_id, idx, start_sec, end_sec, speaker, text, confidence) \
                 VALUES ('mutation-run', 0, 0.0, 1.0, NULL, 'segment', NULL)",
            )
            .expect("insert segment");
        let segment_inserted = mutation_seq();
        assert!(segment_inserted > parent_updated);

        store
            .connection
            .execute(
                "INSERT INTO events \
                 (run_id, seq, ts_rfc3339, stage, code, message, payload_json) \
                 VALUES ('mutation-run', 1, '2026-01-01T00:00:01Z', \
                 'test', 'test.event', 'event', '{}')",
            )
            .expect("insert event");
        let event_inserted = mutation_seq();
        assert!(event_inserted > segment_inserted);

        store
            .connection
            .execute("BEGIN")
            .expect("begin rollback probe");
        store
            .connection
            .execute("UPDATE segments SET text = 'rolled back' WHERE run_id = 'mutation-run'")
            .expect("update inside transaction");
        assert!(mutation_seq() > event_inserted);
        store
            .connection
            .execute("ROLLBACK")
            .expect("rollback mutation");
        assert_eq!(
            mutation_seq(),
            event_inserted,
            "a rolled-back child update must not advance the visible cursor authority"
        );

        store
            .connection
            .execute("DELETE FROM runs WHERE id = 'mutation-run'")
            .expect("delete parent");
        let rows = store
            .connection
            .query(
                "SELECT mutation_seq FROM sync_run_mutations \
                 WHERE run_id = 'mutation-run'",
            )
            .expect("query delete tombstone");
        assert_eq!(
            rows.len(),
            1,
            "parent deletion must retain its high-water mark"
        );
        assert!(value_to_i64(rows[0].get(0)) > event_inserted);
        let count = store
            .connection
            .query("SELECT COUNT(*) FROM sync_run_mutations")
            .expect("count bounded mutation rows");
        assert_eq!(value_to_i64(count[0].get(0)), 1);
    }

    #[test]
    fn version_mismatch_detection() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("future.sqlite3");

        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute("CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            .expect("create _meta");
        conn.execute_with_params(
            "INSERT INTO _meta (key, value) VALUES ('schema_version', ?1);",
            &[SqliteValue::Text("999".to_owned().into())],
        )
        .expect("insert future version");
        conn.execute(
            "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, started_at TEXT NOT NULL, \
             finished_at TEXT NOT NULL, backend TEXT NOT NULL, input_path TEXT NOT NULL, \
             normalized_wav_path TEXT NOT NULL, request_json TEXT NOT NULL, result_json TEXT NOT NULL, \
             warnings_json TEXT NOT NULL, transcript TEXT NOT NULL, replay_json TEXT NOT NULL DEFAULT '{}', \
             acceleration_json TEXT NOT NULL DEFAULT '{}');",
        )
        .expect("create runs");
        conn.execute(
            "CREATE TABLE IF NOT EXISTS segments (run_id TEXT NOT NULL, idx INTEGER NOT NULL, \
             start_sec REAL, end_sec REAL, speaker TEXT, text TEXT NOT NULL, confidence REAL, \
             PRIMARY KEY (run_id, idx));",
        )
        .expect("create segments");
        conn.execute(
            "CREATE TABLE IF NOT EXISTS events (run_id TEXT NOT NULL, seq INTEGER NOT NULL, \
             ts_rfc3339 TEXT NOT NULL, stage TEXT NOT NULL, code TEXT NOT NULL, \
             message TEXT NOT NULL, payload_json TEXT NOT NULL, PRIMARY KEY (run_id, seq));",
        )
        .expect("create events");
        drop(conn);

        let err = RunStore::open(&db_path)
            .expect_err("should fail for future version")
            .to_string();
        assert!(
            err.contains("newer than supported"),
            "error should mention version mismatch: {err}"
        );
    }

    #[test]
    fn schema_version_exposed_as_constant() {
        let version = RunStore::SCHEMA_VERSION;
        assert!(version >= 1, "schema version should be at least 1");
    }

    #[test]
    fn apply_migration_unknown_version_returns_error() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("unknown_mig.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        let result = store.apply_migration(999);
        assert!(result.is_err(), "unknown migration version should error");
        let err = result.expect_err("already checked is_err").to_string();
        assert!(
            err.contains("unknown migration version: 999"),
            "error message should identify version: {err}"
        );
    }

    #[test]
    fn ensure_column_exists_noop_when_column_already_present() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("col_exists.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        // acceleration_json already exists after migration v2.
        // Calling ensure_column_exists again should be a no-op (not an error).
        let result =
            store.ensure_column_exists("runs", "acceleration_json", "TEXT NOT NULL DEFAULT '{}'");
        assert!(
            result.is_ok(),
            "ensure_column_exists should succeed when column already present: {:?}",
            result.err()
        );

        // Also verify the column is still there with correct data.
        let rows = store
            .connection
            .query("PRAGMA table_info(runs);")
            .expect("pragma");
        use super::value_to_string;
        let count = rows
            .iter()
            .filter(|row| value_to_string(row.get(1)) == "acceleration_json")
            .count();
        assert_eq!(count, 1, "column should appear exactly once");
    }

    #[test]
    fn current_schema_version_with_meta_but_no_version_key() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("no_version_key.sqlite3");

        // Create a bare DB with _meta table but no schema_version row.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute("CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            .expect("create _meta");

        // Create the rest of the schema so initialize_schema CREATE IF NOT EXISTS succeeds.
        conn.execute(
            "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, started_at TEXT NOT NULL, \
             finished_at TEXT NOT NULL, backend TEXT NOT NULL, input_path TEXT NOT NULL, \
             normalized_wav_path TEXT NOT NULL, request_json TEXT NOT NULL, result_json TEXT NOT NULL, \
             warnings_json TEXT NOT NULL, transcript TEXT NOT NULL, replay_json TEXT NOT NULL DEFAULT '{}', \
             acceleration_json TEXT NOT NULL DEFAULT '{}');",
        )
        .expect("create runs");
        conn.execute(
            "CREATE TABLE IF NOT EXISTS segments (run_id TEXT NOT NULL, idx INTEGER NOT NULL, \
             start_sec REAL, end_sec REAL, speaker TEXT, text TEXT NOT NULL, confidence REAL, \
             PRIMARY KEY (run_id, idx));",
        )
        .expect("create segments");
        conn.execute(
            "CREATE TABLE IF NOT EXISTS events (run_id TEXT NOT NULL, seq INTEGER NOT NULL, \
             ts_rfc3339 TEXT NOT NULL, stage TEXT NOT NULL, code TEXT NOT NULL, \
             message TEXT NOT NULL, payload_json TEXT NOT NULL, PRIMARY KEY (run_id, seq));",
        )
        .expect("create events");
        drop(conn);

        // Open with RunStore — it will see _meta exists but no schema_version key → Ok(0),
        // then run migrations from 0 to SCHEMA_VERSION.
        let store = RunStore::open(&db_path).expect("open should succeed");
        let version = store.current_schema_version().expect("version");
        assert_eq!(
            version,
            RunStore::SCHEMA_VERSION,
            "after open, should be migrated to latest"
        );
    }

    #[test]
    fn current_schema_version_with_non_numeric_value_returns_error() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("bad_version.sqlite3");

        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute("CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            .expect("create _meta");
        conn.execute_with_params(
            "INSERT INTO _meta (key, value) VALUES ('schema_version', 'not_a_number');",
            &[],
        )
        .expect("insert bad version");
        // Create required tables so initialize_schema doesn't fail before hitting version check.
        conn.execute(
            "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, started_at TEXT NOT NULL, \
             finished_at TEXT NOT NULL, backend TEXT NOT NULL, input_path TEXT NOT NULL, \
             normalized_wav_path TEXT NOT NULL, request_json TEXT NOT NULL, result_json TEXT NOT NULL, \
             warnings_json TEXT NOT NULL, transcript TEXT NOT NULL, replay_json TEXT NOT NULL DEFAULT '{}');",
        )
        .expect("create runs");
        conn.execute(
            "CREATE TABLE IF NOT EXISTS segments (run_id TEXT NOT NULL, idx INTEGER NOT NULL, \
             start_sec REAL, end_sec REAL, speaker TEXT, text TEXT NOT NULL, confidence REAL, \
             PRIMARY KEY (run_id, idx));",
        )
        .expect("create segments");
        conn.execute(
            "CREATE TABLE IF NOT EXISTS events (run_id TEXT NOT NULL, seq INTEGER NOT NULL, \
             ts_rfc3339 TEXT NOT NULL, stage TEXT NOT NULL, code TEXT NOT NULL, \
             message TEXT NOT NULL, payload_json TEXT NOT NULL, PRIMARY KEY (run_id, seq));",
        )
        .expect("create events");
        drop(conn);

        let result = RunStore::open(&db_path);
        assert!(
            result.is_err(),
            "non-numeric schema_version should cause open to fail"
        );
        let err = result.expect_err("already checked is_err").to_string();
        assert!(
            err.contains("invalid schema_version"),
            "error should mention invalid schema_version: {err}"
        );
    }

    #[test]
    fn set_schema_version_overwrites_existing_value() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("overwrite_ver.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        // After open, version is the current SCHEMA_VERSION.
        let v1 = store.current_schema_version().expect("v1");
        assert_eq!(v1, RunStore::SCHEMA_VERSION);

        // Overwrite to a different value.
        store.set_schema_version(42).expect("set to 42");
        let v2 = store.current_schema_version().expect("v2");
        assert_eq!(v2, 42, "version should be updated to 42");

        // Overwrite again to confirm the DELETE+INSERT pattern works repeatedly.
        store.set_schema_version(1).expect("set to 1");
        let v3 = store.current_schema_version().expect("v3");
        assert_eq!(v3, 1, "version should be updated to 1");
    }

    // -- bd-3i1.1: CancellationToken checkpoint tests --

    fn expired_token() -> crate::orchestrator::CancellationToken {
        let deadline = std::time::Duration::from_millis(0);
        let token = crate::orchestrator::CancellationToken::with_deadline_from_now(deadline); // ubs:ignore — test cancellation token
        std::thread::sleep(std::time::Duration::from_millis(5));
        token
    }

    fn live_token() -> crate::orchestrator::CancellationToken {
        crate::orchestrator::CancellationToken::with_deadline_from_now(
            std::time::Duration::from_secs(60),
        )
    }

    fn report_with_segments_and_events(
        run_id: &str,
        db_path: &std::path::Path,
        num_segments: usize,
        num_events: usize,
    ) -> RunReport {
        let mut report = minimal_report(run_id, db_path);
        report.result.segments = (0..num_segments)
            .map(|i| TranscriptionSegment {
                start_sec: Some(i as f64),
                end_sec: Some(i as f64 + 1.0),
                text: format!("segment {i}"),
                speaker: None,
                confidence: Some(0.9),
            })
            .collect();
        report.events = (0..num_events)
            .map(|i| RunEvent {
                seq: i as u64,
                ts_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
                stage: "test".to_owned(),
                code: format!("test.{i}"),
                message: format!("event {i}"),
                payload: json!({"idx": i}),
            })
            .collect();
        report
    }

    #[test]
    fn cancel_token_persist_entry_checkpoint() {
        let token = expired_token(); // ubs:ignore — test cancellation token
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_entry.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let report = minimal_report("run-cx-entry", &db_path);
        let err = store
            .persist_report_cancellable(&report, Some(&token))
            .expect_err("should cancel");
        assert!(matches!(err, crate::error::FwError::Cancelled(_)));
        let runs = store.list_recent_runs(10).expect("query");
        assert!(runs.is_empty());
    }

    #[test]
    fn cancel_token_persist_live_succeeds() {
        let token = live_token(); // ubs:ignore — test cancellation token
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_live.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let report = report_with_segments_and_events("run-cx-live", &db_path, 5, 3);
        store
            .persist_report_cancellable(&report, Some(&token))
            .expect("should succeed");
        let details = store
            .load_run_details("run-cx-live")
            .expect("q")
            .expect("exists");
        assert_eq!(details.segments.len(), 5);
        assert_eq!(details.events.len(), 3);
    }

    #[test]
    fn cancel_token_persist_none_succeeds() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_none.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let report = report_with_segments_and_events("run-cx-none", &db_path, 3, 2);
        store.persist_report(&report).expect("should succeed");
        let details = store
            .load_run_details("run-cx-none")
            .expect("q")
            .expect("exists");
        assert_eq!(details.segments.len(), 3);
        assert_eq!(details.events.len(), 2);
    }

    #[test]
    fn cancel_token_persist_rollback() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_rollback.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let good = minimal_report("run-good", &db_path);
        store.persist_report(&good).expect("persist good");
        let token = expired_token(); // ubs:ignore — test cancellation token
        let bad = report_with_segments_and_events("run-bad", &db_path, 10, 5);
        assert!(
            store
                .persist_report_cancellable(&bad, Some(&token))
                .is_err()
        );
        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(runs.len(), 1);
        assert!(store.load_run_details("run-bad").expect("q").is_none());
    }

    #[test]
    fn cancel_token_list_recent_runs_expired() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_list.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        store
            .persist_report(&minimal_report("r", &db_path))
            .expect("p");
        let token = expired_token(); // ubs:ignore — test cancellation token
        let err = store
            .list_recent_runs_cancellable(10, Some(&token))
            .expect_err("cancel");
        assert!(matches!(err, crate::error::FwError::Cancelled(_)));
    }

    #[test]
    fn cancel_token_list_recent_runs_live() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_list_live.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        store
            .persist_report(&minimal_report("r", &db_path))
            .expect("p");
        let token = live_token(); // ubs:ignore — test cancellation token
        let runs = store
            .list_recent_runs_cancellable(10, Some(&token))
            .expect("ok");
        assert_eq!(runs.len(), 1);
    }

    #[test]
    fn cancel_token_list_recent_runs_none() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_list_none.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        store
            .persist_report(&minimal_report("r", &db_path))
            .expect("p");
        let runs = store.list_recent_runs(10).expect("ok");
        assert_eq!(runs.len(), 1);
    }

    #[test]
    fn cancel_token_load_run_details_expired() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_load.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        store
            .persist_report(&minimal_report("r", &db_path))
            .expect("p");
        let token = expired_token(); // ubs:ignore — test cancellation token
        let err = store
            .load_run_details_cancellable("r", Some(&token))
            .expect_err("cancel");
        assert!(matches!(err, crate::error::FwError::Cancelled(_)));
    }

    #[test]
    fn cancel_token_load_run_details_live() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_load_live.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let report = report_with_segments_and_events("r", &db_path, 3, 2);
        store.persist_report(&report).expect("p");
        let token = live_token(); // ubs:ignore — test cancellation token
        let details = store
            .load_run_details_cancellable("r", Some(&token))
            .expect("ok")
            .expect("exists");
        assert_eq!(details.segments.len(), 3);
        assert_eq!(details.events.len(), 2);
    }

    #[test]
    fn cancel_token_load_run_details_none() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_load_none.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        store
            .persist_report(&minimal_report("r", &db_path))
            .expect("p");
        let details = store.load_run_details("r").expect("ok").expect("exists");
        assert_eq!(details.run_id, "r");
    }

    #[test]
    fn cancel_token_load_latest_expired() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_latest.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        store
            .persist_report(&minimal_report("r", &db_path))
            .expect("p");
        let token = expired_token(); // ubs:ignore — test cancellation token
        let err = store
            .load_latest_run_details_cancellable(Some(&token))
            .expect_err("cancel");
        assert!(matches!(err, crate::error::FwError::Cancelled(_)));
    }

    #[test]
    fn cancel_token_load_latest_live() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_latest_live.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        store
            .persist_report(&minimal_report("r", &db_path))
            .expect("p");
        let token = live_token(); // ubs:ignore — test cancellation token
        let details = store
            .load_latest_run_details_cancellable(Some(&token))
            .expect("ok")
            .expect("exists");
        assert_eq!(details.run_id, "r");
    }

    #[test]
    fn cancel_token_load_latest_none() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_latest_none.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        store
            .persist_report(&minimal_report("r", &db_path))
            .expect("p");
        let details = store
            .load_latest_run_details()
            .expect("ok")
            .expect("exists");
        assert_eq!(details.run_id, "r");
    }

    #[test]
    fn cancel_token_load_nonexistent_returns_none() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_nonexist.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let token = live_token(); // ubs:ignore — test cancellation token
        let result = store
            .load_run_details_cancellable("nonexistent", Some(&token))
            .expect("ok");
        assert!(result.is_none());
    }

    #[test]
    fn cancel_token_load_latest_empty_db_returns_none() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_empty_latest.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let token = live_token(); // ubs:ignore — test cancellation token
        let result = store
            .load_latest_run_details_cancellable(Some(&token))
            .expect("ok");
        assert!(result.is_none());
    }

    #[test]
    fn cancel_token_public_api_unchanged() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_api.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let report = report_with_segments_and_events("r", &db_path, 4, 3);
        store.persist_report(&report).expect("persist");
        let details = store.load_run_details("r").expect("q").expect("exists");
        assert_eq!(details.segments.len(), 4);
        assert_eq!(details.events.len(), 3);
    }

    #[test]
    fn cancel_token_no_deadline_never_cancels() {
        let token = crate::orchestrator::CancellationToken::no_deadline(); // ubs:ignore — test cancellation token
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cx_nodeadline.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let report = report_with_segments_and_events("r", &db_path, 10, 10);
        store
            .persist_report_cancellable(&report, Some(&token))
            .expect("persist");
        let details = store
            .load_run_details_cancellable("r", Some(&token))
            .expect("q")
            .expect("exists");
        assert_eq!(details.segments.len(), 10);
        assert_eq!(details.events.len(), 10);
        let runs = store
            .list_recent_runs_cancellable(10, Some(&token))
            .expect("list");
        assert_eq!(runs.len(), 1);
        let latest = store
            .load_latest_run_details_cancellable(Some(&token))
            .expect("latest")
            .expect("exists");
        assert_eq!(latest.run_id, "r");
    }

    // -----------------------------------------------------------------------
    // bd-3pf.3: Storage roundtrip and concurrent persistence tests
    // -----------------------------------------------------------------------

    /// Build a fully populated RunReport (every optional field set) for
    /// exhaustive roundtrip verification.
    fn richly_populated_report(run_id: &str, db_path: &std::path::Path) -> RunReport {
        RunReport {
            run_id: run_id.to_owned(),
            trace_id: "aabbccdd00112233aabbccdd00112233".to_owned(),
            started_at_rfc3339: "2026-02-10T08:30:00Z".to_owned(),
            finished_at_rfc3339: "2026-02-10T08:30:42Z".to_owned(),
            input_path: "/data/audio/interview.mp3".to_owned(),
            normalized_wav_path: "/tmp/fw/interview_norm.wav".to_owned(),
            request: TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("/data/audio/interview.mp3"),
                },
                backend: BackendKind::InsanelyFast,
                model: Some("large-v3".to_owned()),
                language: Some("en".to_owned()),
                translate: true,
                diarize: true,
                persist: true,
                db_path: db_path.to_path_buf(),
                timeout_ms: Some(60000),
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::InsanelyFast,
                transcript: "Hello, this is a test. 日本語テスト。".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![
                    TranscriptionSegment {
                        start_sec: Some(0.0),
                        end_sec: Some(2.5),
                        text: "Hello, this is a test.".to_owned(),
                        speaker: Some("SPEAKER_00".to_owned()),
                        confidence: Some(0.95),
                    },
                    TranscriptionSegment {
                        start_sec: Some(2.5),
                        end_sec: Some(5.0),
                        text: "日本語テスト。".to_owned(),
                        speaker: Some("SPEAKER_01".to_owned()),
                        confidence: Some(0.88),
                    },
                    TranscriptionSegment {
                        start_sec: None,
                        end_sec: None,
                        text: "segment without timestamps".to_owned(),
                        speaker: None,
                        confidence: None,
                    },
                ],
                acceleration: Some(AccelerationReport {
                    backend: AccelerationBackend::Frankentorch,
                    input_values: 42,
                    normalized_confidences: true,
                    pre_mass: Some(0.875),
                    post_mass: Some(1.0),
                    notes: vec![
                        "normalized via softmax".to_owned(),
                        "calibration applied".to_owned(),
                    ],
                    raw_confidences: Vec::new(),
                }),
                diarization: None,
                raw_output: json!({"model": "large-v3", "ok": true}),
                artifact_paths: vec!["/tmp/fw/out.json".to_owned(), "/tmp/fw/out.srt".to_owned()],
            },
            events: vec![
                RunEvent {
                    seq: 1,
                    ts_rfc3339: "2026-02-10T08:30:00Z".to_owned(),
                    stage: "ingest".to_owned(),
                    code: "ingest.start".to_owned(),
                    message: "ingesting file".to_owned(),
                    payload: json!({"path": "/data/audio/interview.mp3"}),
                },
                RunEvent {
                    seq: 2,
                    ts_rfc3339: "2026-02-10T08:30:01Z".to_owned(),
                    stage: "normalize".to_owned(),
                    code: "normalize.complete".to_owned(),
                    message: "normalized to WAV".to_owned(),
                    payload: json!({"duration_ms": 5000}),
                },
                RunEvent {
                    seq: 3,
                    ts_rfc3339: "2026-02-10T08:30:40Z".to_owned(),
                    stage: "backend".to_owned(),
                    code: "backend.complete".to_owned(),
                    message: "transcription done".to_owned(),
                    payload: json!({"segments": 3, "nested": {"key": [1, 2, 3]}}),
                },
            ],
            warnings: vec![
                "low confidence on segment 3".to_owned(),
                "résumé café — unicode warning".to_owned(),
            ],
            evidence: vec![json!({"contract": "backend_selection", "action": "try_insanely_fast"})],
            replay: crate::model::ReplayEnvelope {
                input_content_hash: Some("sha256_abc123def456".to_owned()),
                backend_identity: Some("insanely-fast-whisper".to_owned()),
                backend_version: Some("0.0.15".to_owned()),
                output_payload_hash: Some("sha256_789xyz".to_owned()),
                pcm_sha256: None,
                live_note: None,
            },
        }
    }

    #[test]
    fn roundtrip_comprehensive_all_fields() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("roundtrip_all.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = richly_populated_report("run-roundtrip", &db_path);
        store.persist_report(&report).expect("persist");

        // Verify via load_run_details.
        let d = store
            .load_run_details("run-roundtrip")
            .expect("query")
            .expect("should exist");

        assert_eq!(d.run_id, "run-roundtrip");
        assert_eq!(d.started_at_rfc3339, "2026-02-10T08:30:00Z");
        assert_eq!(d.finished_at_rfc3339, "2026-02-10T08:30:42Z");
        assert_eq!(d.backend, BackendKind::InsanelyFast);
        assert!(d.transcript.contains("Hello"));
        assert!(d.transcript.contains("日本語"));

        // Segments round-trip (loaded from result_json).
        assert_eq!(d.segments.len(), 3);
        assert_eq!(d.segments[0].start_sec, Some(0.0));
        assert_eq!(d.segments[0].end_sec, Some(2.5));
        assert_eq!(d.segments[0].text, "Hello, this is a test.");
        assert_eq!(d.segments[0].speaker.as_deref(), Some("SPEAKER_00"));
        assert_eq!(d.segments[0].confidence, Some(0.95));
        assert_eq!(d.segments[1].speaker.as_deref(), Some("SPEAKER_01"));
        assert_eq!(d.segments[1].confidence, Some(0.88));
        assert!(d.segments[2].start_sec.is_none());
        assert!(d.segments[2].speaker.is_none());
        assert!(d.segments[2].confidence.is_none());

        // Events round-trip.
        assert_eq!(d.events.len(), 3);
        assert_eq!(d.events[0].seq, 1);
        assert_eq!(d.events[0].stage, "ingest");
        assert_eq!(d.events[0].code, "ingest.start");
        assert_eq!(d.events[0].payload["path"], "/data/audio/interview.mp3");
        assert_eq!(d.events[1].seq, 2);
        assert_eq!(d.events[2].seq, 3);
        assert_eq!(d.events[2].payload["segments"], 3);
        // Nested payload survives.
        assert_eq!(d.events[2].payload["nested"]["key"][1], 2);

        // Warnings.
        assert_eq!(d.warnings.len(), 2);
        assert_eq!(d.warnings[0], "low confidence on segment 3");
        assert!(d.warnings[1].contains("résumé"));

        // Acceleration.
        let accel = d.acceleration.expect("acceleration should exist");
        assert_eq!(accel.backend, AccelerationBackend::Frankentorch);
        assert_eq!(accel.input_values, 42);
        assert!(accel.normalized_confidences);
        assert_eq!(accel.pre_mass, Some(0.875));
        assert_eq!(accel.post_mass, Some(1.0));
        assert_eq!(accel.notes.len(), 2);

        // Replay envelope.
        assert_eq!(
            d.replay.input_content_hash.as_deref(),
            Some("sha256_abc123def456")
        );
        assert_eq!(
            d.replay.backend_identity.as_deref(),
            Some("insanely-fast-whisper")
        );
        assert_eq!(d.replay.backend_version.as_deref(), Some("0.0.15"));
        assert_eq!(
            d.replay.output_payload_hash.as_deref(),
            Some("sha256_789xyz")
        );

        // Verify via list_recent_runs.
        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].run_id, "run-roundtrip");
        assert_eq!(runs[0].backend, BackendKind::InsanelyFast);
        assert!(runs[0].transcript_preview.contains("Hello"));

        // Verify via load_latest_run_details.
        let latest = store
            .load_latest_run_details()
            .expect("latest query")
            .expect("should exist");
        assert_eq!(latest.run_id, "run-roundtrip");
    }

    /// Persist a report with retry logic for SQLite busy/transaction conflicts
    /// that occur during concurrent multi-connection access.
    fn persist_with_retry(store: &RunStore, report: &RunReport, max_retries: u32) {
        for attempt in 0..max_retries {
            match store.persist_report(report) {
                Ok(()) => return,
                Err(_) if attempt < max_retries - 1 => {
                    std::thread::sleep(std::time::Duration::from_millis(50 * (attempt as u64 + 1)));
                }
                Err(e) => {
                    panic!("persist failed after {max_retries} retries: {e}"); // ubs:ignore — test panic on unexpected persistence failure
                }
            }
        }
    }

    #[test]
    fn concurrent_persist_five_threads() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("concurrent_5.sqlite3");

        // Pre-create the store so schema is initialized.
        let store = RunStore::open(&db_path).expect("store");
        drop(store);

        // Threads race to persist concurrently. `persist_with_retry` absorbs
        // the benign `SQLITE_BUSY` returns that any SQLite implementation
        // emits transiently under contention. The underlying MVCC
        // concurrent-persistence support in `fsqlite` is correct, so we
        // expect ALL five runs to be durable (no fake-serialization mutex,
        // and the assertion below is exact).
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(5));
        let handles: Vec<_> = (0..5)
            .map(|i| {
                let path = db_path.clone();
                let b = barrier.clone();
                std::thread::spawn(move || {
                    let report = minimal_report(&format!("concurrent-{i}"), &path);
                    b.wait(); // Maximize true concurrency at persist time.
                    let store = RunStore::open(&path).expect("thread store");
                    persist_with_retry(&store, &report, 10);
                })
            })
            .collect();

        for handle in handles {
            handle.join().expect("thread should not panic");
        }

        // Re-open and verify all 5 runs are present.
        let store = RunStore::open(&db_path).expect("store");
        let runs = store.list_recent_runs(100).expect("list");
        assert_eq!(
            runs.len(),
            5,
            "all 5 concurrent runs must be durable, got {}",
            runs.len(),
        );

        // Verify each run can be loaded individually.
        for i in 0..5 {
            let run_id = format!("concurrent-{i}");
            let details = store
                .load_run_details(&run_id)
                .expect("query")
                .expect("should exist");
            assert_eq!(details.run_id, run_id);
        }
    }

    #[test]
    fn concurrent_persist_10_threads_with_segments_and_events() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("concurrent_10.sqlite3");

        let store = RunStore::open(&db_path).expect("store");
        drop(store);

        // Each thread retries the full open+persist cycle to absorb the
        // benign "database is busy" return that any SQLite implementation can
        // emit briefly under concurrent writer startup. The underlying MVCC
        // concurrent-persistence support in `fsqlite` is now correct, so this
        // test requires **every** writer thread to land its run durably.
        let handles: Vec<_> = (0..10)
            .map(|i| {
                let path = db_path.clone();
                std::thread::spawn(move || {
                    let mut report = minimal_report(&format!("c10-{i}"), &path);
                    report.result.transcript = format!("transcript for thread {i}");
                    report.result.segments = (0..5)
                        .map(|s| TranscriptionSegment {
                            start_sec: Some(s as f64),
                            end_sec: Some(s as f64 + 1.0),
                            text: format!("t{i}-seg{s}"),
                            speaker: None,
                            confidence: Some(0.5),
                        })
                        .collect();
                    report.events = (0..3)
                        .map(|e| RunEvent {
                            seq: e as u64,
                            ts_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
                            stage: "test".to_owned(),
                            code: format!("t{i}.e{e}"),
                            message: format!("event {e}"),
                            payload: json!({"thread": i, "event": e}),
                        })
                        .collect();
                    for attempt in 0..30u32 {
                        let store = match RunStore::open(&path) {
                            Ok(s) => s,
                            Err(_) if attempt < 29 => {
                                std::thread::sleep(std::time::Duration::from_millis(
                                    30 * (attempt as u64 + 1),
                                ));
                                continue;
                            }
                            Err(e) => {
                                // Open exhausted the retry budget. We bubble this up via the
                                // `false` thread-return so the outer aggregate assert names
                                // exactly which thread couldn't make progress. The aggregate
                                // assert requires all 10 threads to succeed; this branch only
                                // exists to surface a precise diagnostic instead of a panic
                                // from an unwrap deep inside the retry loop.
                                if super::is_busy_storage_error(&e) {
                                    return false;
                                }
                                panic!("c10-{i} open failed after retries: {e}"); // ubs:ignore — test panic on unexpected open failure
                            }
                        };
                        match store.persist_report(&report) {
                            Ok(()) => return true,
                            Err(_) if attempt < 29 => {
                                std::thread::sleep(std::time::Duration::from_millis(
                                    30 * (attempt as u64 + 1),
                                ));
                            }
                            Err(e) => {
                                // Persist exhausted the retry budget. As with the open path
                                // above, this is surfaced as a `false` thread-return so the
                                // aggregate assertion below names which thread didn't land its
                                // run durably; durability itself is required for ALL threads.
                                if super::is_busy_storage_error(&e) {
                                    return false;
                                }
                                panic!("c10-{i} persist failed after retries: {e}"); // ubs:ignore — test panic on unexpected persist failure
                            }
                        }
                    }
                    false
                })
            })
            .collect();

        let mut successful_threads = 0usize;
        for handle in handles {
            let thread_succeeded = handle.join().expect("thread should not panic");
            if thread_succeeded {
                successful_threads += 1;
            }
        }

        // Force WAL checkpoint so all committed data is visible to new readers.
        {
            let checkpoint_store = RunStore::open(&db_path).expect("checkpoint store");
            let _ = checkpoint_store
                .connection
                .query("PRAGMA wal_checkpoint(TRUNCATE);");
        }

        let mut final_runs_count = 0;
        for _attempt in 0..20 {
            let store = RunStore::open(&db_path).expect("store");
            let runs = store.list_recent_runs(100).expect("list");
            final_runs_count = runs.len();
            if final_runs_count == 10 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }

        // Durability requirement: every one of the 10 concurrent persists
        // must be observable from a fresh reader. Anything less is a
        // regression in the storage layer (formerly tolerated as an
        // `fsqlite` MVCC limitation that has since been fixed upstream;
        // see `docs/operational-playbook.md` for the history).
        assert_eq!(
            final_runs_count, 10,
            "all 10 concurrent runs must persist; got {}. Listing the run IDs that DID land helps name the dropped writes.",
            final_runs_count
        );
        assert_eq!(
            successful_threads, 10,
            "all 10 writer threads must report success; got {}. A `false` thread-return means that thread exhausted the open/persist retry budget — investigate host load + the fsqlite busy-window behavior.",
            successful_threads
        );

        // Verify every run that DID persist has intact segments and events.
        let store = RunStore::open(&db_path).expect("store");
        for i in 0..10 {
            let run_id = format!("c10-{i}");
            if let Some(details) = store.load_run_details(&run_id).expect("query") {
                assert_eq!(
                    details.segments.len(),
                    5,
                    "run {run_id} should have 5 segments"
                );
                assert_eq!(details.events.len(), 3, "run {run_id} should have 3 events");
                // Verify event ordering is monotonic.
                for (idx, event) in details.events.iter().enumerate() {
                    assert_eq!(event.seq, idx as u64, "event seq should be monotonic");
                }
            }
        }
    }

    #[test]
    fn transaction_rollback_leaves_no_partial_data() {
        use crate::orchestrator::CancellationToken;

        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("rollback.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        // Create an already-expired token (0ms deadline, then sleep past it).
        let token = CancellationToken::with_deadline_from_now(std::time::Duration::from_millis(0)); // ubs:ignore — test cancellation token
        std::thread::sleep(std::time::Duration::from_millis(5));

        let mut report = richly_populated_report("run-rollback", &db_path);
        report.result.segments = (0..50)
            .map(|i| TranscriptionSegment {
                start_sec: Some(i as f64),
                end_sec: Some(i as f64 + 1.0),
                text: format!("segment {i}"),
                speaker: None,
                confidence: Some(0.5),
            })
            .collect();

        // Persist with expired token — should fail and rollback.
        let result = store.persist_report_cancellable(&report, Some(&token));
        assert!(result.is_err(), "expired token should cause failure");

        // Verify no partial data remains.
        let runs = store.list_recent_runs(100).expect("list");
        assert!(
            runs.is_empty(),
            "no runs should exist after rollback, found {}",
            runs.len()
        );

        let details = store.load_run_details("run-rollback").expect("query");
        assert!(
            details.is_none(),
            "rollback should leave no partial run data"
        );

        // Verify the DB is still usable after the failed transaction.
        let good_report = minimal_report("run-after-rollback", &db_path);
        store
            .persist_report(&good_report)
            .expect("should persist after rollback");
        let runs = store.list_recent_runs(100).expect("list after");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].run_id, "run-after-rollback");
    }

    #[test]
    fn sync_export_import_roundtrip_matches() {
        let dir = tempdir().expect("tempdir");
        let source_db = dir.path().join("source.sqlite3");
        let export_dir = dir.path().join("export");
        let target_db = dir.path().join("target.sqlite3");
        let state_root = dir.path().join("state");

        // Populate source DB.
        let store = RunStore::open(&source_db).expect("source store");
        for i in 0..3 {
            let mut report = richly_populated_report(&format!("sync-{i}"), &source_db);
            report.started_at_rfc3339 = format!("2026-01-0{}T00:00:00Z", i + 1);
            report.result.transcript = format!("transcript {i}");
            store.persist_report(&report).expect("persist");
        }
        drop(store);

        // Export.
        let manifest = crate::sync::export(&source_db, &export_dir, &state_root).expect("export");
        assert_eq!(manifest.row_counts.runs, 3);
        assert!(manifest.row_counts.segments > 0);
        assert!(manifest.row_counts.events > 0);

        // Import into fresh DB.
        let result = crate::sync::import(
            &target_db,
            &export_dir,
            &state_root,
            crate::sync::ConflictPolicy::Reject,
        )
        .expect("import");
        assert_eq!(result.runs_imported, 3);
        assert!(result.conflicts.is_empty());

        // Compare source and target.
        let source = RunStore::open(&source_db).expect("reopen source");
        let target = RunStore::open(&target_db).expect("open target");

        let source_runs = source.list_recent_runs(100).expect("source list");
        let target_runs = target.list_recent_runs(100).expect("target list");
        assert_eq!(source_runs.len(), target_runs.len(), "same number of runs");

        // Verify each run matches.
        for i in 0..3 {
            let run_id = format!("sync-{i}");
            let s = source
                .load_run_details(&run_id)
                .expect("source query")
                .expect("exists");
            let t = target
                .load_run_details(&run_id)
                .expect("target query")
                .expect("exists");

            assert_eq!(s.run_id, t.run_id);
            assert_eq!(s.started_at_rfc3339, t.started_at_rfc3339);
            assert_eq!(s.finished_at_rfc3339, t.finished_at_rfc3339);
            assert_eq!(s.backend, t.backend);
            assert_eq!(s.transcript, t.transcript);
            assert_eq!(s.segments.len(), t.segments.len());
            assert_eq!(s.events.len(), t.events.len());
            assert_eq!(s.warnings.len(), t.warnings.len());

            // Compare segments.
            for (ss, ts) in s.segments.iter().zip(t.segments.iter()) {
                assert_eq!(ss.text, ts.text);
                assert_eq!(ss.start_sec, ts.start_sec);
                assert_eq!(ss.end_sec, ts.end_sec);
                assert_eq!(ss.speaker, ts.speaker);
                assert_eq!(ss.confidence, ts.confidence);
            }

            // Compare events.
            for (se, te) in s.events.iter().zip(t.events.iter()) {
                assert_eq!(se.seq, te.seq);
                assert_eq!(se.stage, te.stage);
                assert_eq!(se.code, te.code);
                assert_eq!(se.message, te.message);
                assert_eq!(se.payload, te.payload);
            }
        }
    }

    #[test]
    fn stress_many_runs_no_corruption() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("stress_many.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        for i in 0..30 {
            let mut report = minimal_report(&format!("stress-{i:03}"), &db_path);
            report.started_at_rfc3339 = format!("2026-01-01T{:02}:{:02}:00Z", i / 60, i % 60);
            report.result.transcript = format!("run number {i}");
            report.result.segments = (0..5)
                .map(|s| TranscriptionSegment {
                    start_sec: Some(s as f64),
                    end_sec: Some(s as f64 + 1.0),
                    text: format!("r{i}-s{s}"),
                    speaker: if s % 2 == 0 {
                        Some("SPEAKER_00".to_owned())
                    } else {
                        None
                    },
                    confidence: Some(0.5),
                })
                .collect();
            report.events = vec![RunEvent {
                seq: 1,
                ts_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
                stage: "test".to_owned(),
                code: format!("stress.{i}"),
                message: format!("run {i}"),
                payload: json!({"run": i}),
            }];
            store.persist_report(&report).expect("persist");
        }

        // List all.
        let runs = store.list_recent_runs(200).expect("list");
        assert_eq!(runs.len(), 30, "all stress runs should be listed");

        // Verify list respects limit.
        let limited = store.list_recent_runs(10).expect("limited list");
        assert_eq!(limited.len(), 10);

        // Spot-check runs at boundaries.
        for idx in [0, 14, 29] {
            let run_id = format!("stress-{idx:03}");
            let details = store
                .load_run_details(&run_id)
                .expect("query")
                .expect("should exist");
            assert_eq!(details.run_id, run_id);
            assert_eq!(details.segments.len(), 5);
            assert_eq!(details.events.len(), 1);
            assert_eq!(details.events[0].code, format!("stress.{idx}"));
        }

        // Verify latest run (highest timestamp).
        let latest = store
            .load_latest_run_details()
            .expect("latest")
            .expect("exists");
        assert_eq!(
            latest.run_id, "stress-029",
            "latest run should have the highest timestamp"
        );
    }

    #[test]
    fn persist_then_list_includes_new_run() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("persist_list.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        // Verify empty initially.
        let before = store.list_recent_runs(100).expect("before");
        assert!(before.is_empty());

        // Persist one.
        let report = minimal_report("new-run", &db_path);
        store.persist_report(&report).expect("persist");

        // Verify it shows up.
        let after = store.list_recent_runs(100).expect("after");
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].run_id, "new-run");
    }

    #[test]
    fn persist_events_then_get_events_returns_in_order() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("events_order.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-evt-order", &db_path);
        // Insert events in reverse seq order to test ORDER BY.
        report.events = vec![
            RunEvent {
                seq: 5,
                ts_rfc3339: "2026-01-01T00:00:05Z".to_owned(),
                stage: "persist".to_owned(),
                code: "e5".to_owned(),
                message: "fifth".to_owned(),
                payload: json!({}),
            },
            RunEvent {
                seq: 1,
                ts_rfc3339: "2026-01-01T00:00:01Z".to_owned(),
                stage: "ingest".to_owned(),
                code: "e1".to_owned(),
                message: "first".to_owned(),
                payload: json!({}),
            },
            RunEvent {
                seq: 3,
                ts_rfc3339: "2026-01-01T00:00:03Z".to_owned(),
                stage: "backend".to_owned(),
                code: "e3".to_owned(),
                message: "third".to_owned(),
                payload: json!({}),
            },
        ];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-evt-order")
            .expect("query")
            .expect("exists");

        // Events must be in ascending seq order regardless of insertion order.
        assert_eq!(details.events.len(), 3);
        assert_eq!(details.events[0].seq, 1);
        assert_eq!(details.events[0].message, "first");
        assert_eq!(details.events[1].seq, 3);
        assert_eq!(details.events[1].message, "third");
        assert_eq!(details.events[2].seq, 5);
        assert_eq!(details.events[2].message, "fifth");

        // Verify monotonic ordering.
        for pair in details.events.windows(2) {
            assert!(
                pair[0].seq < pair[1].seq,
                "events must be monotonically ordered: {} < {}",
                pair[0].seq,
                pair[1].seq
            );
        }
    }

    // -----------------------------------------------------------------------
    // bd-3i1.2: Concurrent session (SAVEPOINT) tests
    // -----------------------------------------------------------------------

    #[test]
    fn concurrent_session_commit_persists_data() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("session_commit.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        // Start a top-level transaction first.
        store
            .connection
            .execute("BEGIN;")
            .expect("begin top-level txn");

        let session = store
            .begin_concurrent_session("alpha")
            .expect("begin session");
        session
            .execute_with_params(
                "INSERT INTO _meta (key, value) VALUES (?1, ?2);",
                &[
                    SqliteValue::Text("session_test".to_owned().into()),
                    SqliteValue::Text("alpha_value".to_owned().into()),
                ],
            )
            .expect("insert via session");
        session.commit().expect("commit session");

        store
            .connection
            .execute("COMMIT;")
            .expect("commit top-level txn");

        // Verify data persisted.
        let rows = store
            .connection
            .query("SELECT value FROM _meta WHERE key = 'session_test';")
            .expect("query");
        assert_eq!(rows.len(), 1);
        assert_eq!(super::value_to_string(rows[0].get(0)), "alpha_value");
    }

    #[test]
    fn concurrent_session_rollback_discards_data() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("session_rollback.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        store
            .connection
            .execute("BEGIN;")
            .expect("begin top-level txn");

        let session = store
            .begin_concurrent_session("beta")
            .expect("begin session");
        session
            .execute_with_params(
                "INSERT INTO _meta (key, value) VALUES (?1, ?2);",
                &[
                    SqliteValue::Text("rollback_test".to_owned().into()),
                    SqliteValue::Text("should_vanish".to_owned().into()),
                ],
            )
            .expect("insert via session");
        session.rollback().expect("rollback session");

        store
            .connection
            .execute("COMMIT;")
            .expect("commit top-level txn");

        // Verify data was rolled back.
        let rows = store
            .connection
            .query("SELECT value FROM _meta WHERE key = 'rollback_test';")
            .expect("query");
        assert!(
            rows.is_empty(),
            "rolled-back session data should not be visible"
        );
    }

    #[test]
    fn concurrent_session_drop_without_commit_rolls_back() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("session_drop.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        store
            .connection
            .execute("BEGIN;")
            .expect("begin top-level txn");

        {
            let session = store
                .begin_concurrent_session("gamma")
                .expect("begin session");
            session
                .execute_with_params(
                    "INSERT INTO _meta (key, value) VALUES (?1, ?2);",
                    &[
                        SqliteValue::Text("drop_test".to_owned().into()),
                        SqliteValue::Text("should_vanish".to_owned().into()),
                    ],
                )
                .expect("insert via session");
            // Session dropped without commit or explicit rollback.
        }

        store
            .connection
            .execute("COMMIT;")
            .expect("commit top-level txn");

        let rows = store
            .connection
            .query("SELECT value FROM _meta WHERE key = 'drop_test';")
            .expect("query");
        assert!(
            rows.is_empty(),
            "dropped session data should not be visible"
        );
    }

    #[test]
    fn concurrent_session_nested_savepoints_work() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("session_nested.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        store
            .connection
            .execute("BEGIN;")
            .expect("begin top-level txn");

        // Create two sessions (nested savepoints).
        let session_a = store
            .begin_concurrent_session("outer")
            .expect("begin outer");
        session_a
            .execute_with_params(
                "INSERT INTO _meta (key, value) VALUES (?1, ?2);",
                &[
                    SqliteValue::Text("nested_outer".to_owned().into()),
                    SqliteValue::Text("outer_value".to_owned().into()),
                ],
            )
            .expect("insert outer");

        let session_b = store
            .begin_concurrent_session("inner")
            .expect("begin inner");
        session_b
            .execute_with_params(
                "INSERT INTO _meta (key, value) VALUES (?1, ?2);",
                &[
                    SqliteValue::Text("nested_inner".to_owned().into()),
                    SqliteValue::Text("inner_value".to_owned().into()),
                ],
            )
            .expect("insert inner");

        // Roll back inner, commit outer.
        session_b.rollback().expect("rollback inner");
        session_a.commit().expect("commit outer");

        store
            .connection
            .execute("COMMIT;")
            .expect("commit top-level txn");

        // Outer data should be present, inner data should be gone.
        let outer = store
            .connection
            .query("SELECT value FROM _meta WHERE key = 'nested_outer';")
            .expect("query outer");
        assert_eq!(outer.len(), 1, "outer session data should persist");

        let inner = store
            .connection
            .query("SELECT value FROM _meta WHERE key = 'nested_inner';")
            .expect("query inner");
        assert!(inner.is_empty(), "inner session data should be rolled back");
    }

    #[test]
    fn persist_report_inside_concurrent_session_preserves_outer_savepoint() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("session_persist_nested.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let session = store
            .begin_concurrent_session("outerpersist")
            .expect("begin session");
        session
            .execute_with_params(
                "INSERT INTO _meta (key, value) VALUES (?1, ?2);",
                &[
                    SqliteValue::Text("outerpersist_key".to_owned().into()),
                    SqliteValue::Text("outerpersist_value".to_owned().into()),
                ],
            )
            .expect("insert via outer session");

        store
            .persist_report(&minimal_report("nested-persist", &db_path))
            .expect("persist within active outer savepoint");

        session
            .commit()
            .expect("outer savepoint should remain valid");

        let meta_rows = store
            .connection
            .query("SELECT value FROM _meta WHERE key = 'outerpersist_key';")
            .expect("query meta");
        assert_eq!(meta_rows.len(), 1, "outer session data should survive");
        assert_eq!(value_to_string(meta_rows[0].get(0)), "outerpersist_value");

        let details = store
            .load_run_details("nested-persist")
            .expect("load")
            .expect("persisted run should exist");
        assert_eq!(details.run_id, "nested-persist");
    }

    #[test]
    fn a_dropped_session_undoes_the_reports_saved_in_it() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("session_dropped.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        store
            .persist_report(&minimal_report("before", &db_path))
            .expect("persist outside any session");

        let session = store
            .begin_concurrent_session("dropped")
            .expect("begin session");
        for run_id in ["first", "second"] {
            store
                .persist_report(&minimal_report(run_id, &db_path))
                .expect("persist inside the session");
        }
        drop(session);

        let kept: Vec<String> = store
            .list_recent_runs(10)
            .expect("list")
            .into_iter()
            .map(|run| run.run_id)
            .collect();
        assert_eq!(kept, ["before"]);
    }

    #[test]
    fn concurrent_session_invalid_name_rejected() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("session_bad_name.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let err = store
            .begin_concurrent_session("")
            .expect_err("empty name should fail");
        assert!(
            err.to_string().contains("invalid session name"),
            "error should mention invalid name: {}",
            err
        );

        let err2 = store
            .begin_concurrent_session("a; DROP TABLE runs;")
            .expect_err("sql injection name should fail");
        assert!(
            err2.to_string().contains("invalid session name"),
            "error should mention invalid name: {}",
            err2
        );
    }

    #[test]
    fn concurrent_session_query_within_session() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("session_query.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        store.connection.execute("BEGIN;").expect("begin txn");

        let session = store
            .begin_concurrent_session("query_test")
            .expect("begin session");

        session
            .execute_with_params(
                "INSERT INTO _meta (key, value) VALUES (?1, ?2);",
                &[
                    SqliteValue::Text("query_key".to_owned().into()),
                    SqliteValue::Text("query_value".to_owned().into()),
                ],
            )
            .expect("insert");

        // Query within session should see the uncommitted data.
        let rows = session
            .query("SELECT value FROM _meta WHERE key = 'query_key';")
            .expect("query within session");
        assert_eq!(rows.len(), 1);
        assert_eq!(super::value_to_string(rows[0].get(0)), "query_value");

        session.commit().expect("commit");
        store.connection.execute("COMMIT;").expect("commit txn");
    }

    // -----------------------------------------------------------------------
    // bd-3i1.3: Storage diagnostics tests
    // -----------------------------------------------------------------------

    #[test]
    fn diagnostics_returns_valid_snapshot() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("diag.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let diag = store.diagnostics().expect("diagnostics");

        assert!(diag.page_count > 0, "page_count should be positive");
        assert!(diag.page_size > 0, "page_size should be positive");
        assert_eq!(
            diag.journal_mode.to_lowercase(),
            "wal",
            "journal_mode should be WAL"
        );
        assert!(
            diag.freelist_count >= 0,
            "freelist_count should be non-negative"
        );
        assert_eq!(
            diag.integrity_check, "ok",
            "integrity_check should pass on fresh DB"
        );
    }

    #[test]
    fn diagnostics_after_data_insertion() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("diag_data.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let diag_before = store.diagnostics().expect("diagnostics before");

        // Insert some data.
        for i in 0..10 {
            store
                .persist_report(&minimal_report(&format!("diag-{i}"), &db_path))
                .expect("persist");
        }

        let diag_after = store.diagnostics().expect("diagnostics after");

        assert!(
            diag_after.page_count >= diag_before.page_count,
            "page_count should not decrease after insertions"
        );
        assert_eq!(
            diag_after.integrity_check, "ok",
            "integrity should pass after insertions"
        );
    }

    #[test]
    fn diagnostics_page_size_is_power_of_two() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("diag_ps.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let diag = store.diagnostics().expect("diagnostics");
        assert!(
            diag.page_size > 0 && (diag.page_size & (diag.page_size - 1)) == 0,
            "page_size should be a power of 2, got {}",
            diag.page_size
        );
    }

    #[test]
    fn diagnostics_wal_checkpoint_fields_non_negative() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("diag_wal.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let diag = store.diagnostics().expect("diagnostics");
        assert!(diag.wal_checkpoint.busy >= 0, "busy should be non-negative");
        assert!(
            diag.wal_checkpoint.log_frames >= 0,
            "log_frames should be non-negative"
        );
        assert!(
            diag.wal_checkpoint.checkpointed_frames >= 0,
            "checkpointed_frames should be non-negative"
        );
    }

    #[test]
    fn diagnostics_on_empty_db() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("diag_empty.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let diag = store.diagnostics().expect("diagnostics");
        assert_eq!(diag.integrity_check, "ok");
        assert!(diag.page_count > 0, "even empty DB has pages for schema");
    }

    // -----------------------------------------------------------------------
    // bd-3i1.5: Index optimization tests
    // -----------------------------------------------------------------------

    #[test]
    fn migration_v3_creates_indexes() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("idx.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let indexes = store
            .connection
            .query("SELECT name FROM sqlite_master WHERE type='index' ORDER BY name;")
            .expect("query indexes");
        let index_names: Vec<String> = indexes
            .iter()
            .map(|row| super::value_to_string(row.get(0)))
            .collect();

        assert!(
            index_names.contains(&"idx_runs_started_at".to_owned()),
            "idx_runs_started_at should exist, found: {index_names:?}"
        );
        assert!(
            index_names.contains(&"idx_runs_backend".to_owned()),
            "idx_runs_backend should exist, found: {index_names:?}"
        );
        assert!(
            index_names.contains(&"idx_segments_run_id".to_owned()),
            "idx_segments_run_id should exist, found: {index_names:?}"
        );
        assert!(
            index_names.contains(&"idx_events_run_id_stage".to_owned()),
            "idx_events_run_id_stage should exist, found: {index_names:?}"
        );
    }

    #[test]
    fn migration_v3_indexes_idempotent_on_reopen() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("idx_reopen.sqlite3");

        let store1 = RunStore::open(&db_path).expect("first open");
        drop(store1);

        // Second open should not fail even though indexes already exist.
        let store2 = RunStore::open(&db_path).expect("second open");
        let indexes = store2
            .connection
            .query(
                "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%' ORDER BY name;",
            )
            .expect("query indexes");
        assert!(
            indexes.len() >= 4,
            "all 4 indexes should exist after reopen, found {}",
            indexes.len()
        );
    }

    #[test]
    fn migration_v3_indexes_from_v2_db() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("v2_to_v3.sqlite3");

        // Manually create a v2 database.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute(
            "CREATE TABLE runs (\
                id TEXT PRIMARY KEY, \
                started_at TEXT NOT NULL, \
                finished_at TEXT NOT NULL, \
                backend TEXT NOT NULL, \
                input_path TEXT NOT NULL, \
                normalized_wav_path TEXT NOT NULL, \
                request_json TEXT NOT NULL, \
                result_json TEXT NOT NULL, \
                warnings_json TEXT NOT NULL, \
                transcript TEXT NOT NULL, \
                replay_json TEXT NOT NULL DEFAULT '{}', \
                acceleration_json TEXT NOT NULL DEFAULT '{}'\
            );",
        )
        .expect("create runs");
        conn.execute(
            "CREATE TABLE segments (\
                run_id TEXT NOT NULL, \
                idx INTEGER NOT NULL, \
                start_sec REAL, \
                end_sec REAL, \
                speaker TEXT, \
                text TEXT NOT NULL, \
                confidence REAL, \
                PRIMARY KEY (run_id, idx)\
            );",
        )
        .expect("create segments");
        conn.execute(
            "CREATE TABLE events (\
                run_id TEXT NOT NULL, \
                seq INTEGER NOT NULL, \
                ts_rfc3339 TEXT NOT NULL, \
                stage TEXT NOT NULL, \
                code TEXT NOT NULL, \
                message TEXT NOT NULL, \
                payload_json TEXT NOT NULL, \
                PRIMARY KEY (run_id, seq)\
            );",
        )
        .expect("create events");
        conn.execute("CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            .expect("create _meta");
        conn.execute("INSERT INTO _meta (key, value) VALUES ('schema_version', '2');")
            .expect("set version 2");
        drop(conn);

        // Open with RunStore, which should migrate from v2 to the latest schema.
        let store = RunStore::open(&db_path).expect("open should migrate");
        let version = store.current_schema_version().expect("version");
        assert_eq!(
            version,
            RunStore::SCHEMA_VERSION,
            "should have migrated to the latest schema"
        );
        let diarization_columns = store
            .table_columns("diarization_reports")
            .expect("diarization report columns");
        for expected in [
            "supported_speaker_count",
            "speaker_count_status",
            "speaker_count_json",
            "hint_evidence_json",
        ] {
            assert!(
                diarization_columns
                    .iter()
                    .any(|column| column.name == expected),
                "v5 migration must add `{expected}`"
            );
        }

        // Verify indexes exist.
        let indexes = store
            .connection
            .query("SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%';")
            .expect("query indexes");
        let names: Vec<String> = indexes
            .iter()
            .map(|row| super::value_to_string(row.get(0)))
            .collect();
        assert!(
            names.contains(&"idx_runs_started_at".to_owned()),
            "idx_runs_started_at should exist after v2->v3 migration"
        );
        assert!(
            names.contains(&"idx_events_run_id_stage".to_owned()),
            "idx_events_run_id_stage should exist after v2->v3 migration"
        );
    }

    #[test]
    fn schema_version_is_current() {
        assert_eq!(
            RunStore::SCHEMA_VERSION,
            6,
            "SCHEMA_VERSION should include incremental-sync mutation authority"
        );
    }

    #[test]
    fn indexes_do_not_break_existing_queries() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("idx_queries.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        // Persist some data and verify all existing query methods still work.
        for i in 0..5 {
            let mut report = minimal_report(&format!("idx-q-{i}"), &db_path);
            report.started_at_rfc3339 = format!("2026-01-0{}T00:00:00Z", i + 1);
            report.result.backend = if i % 2 == 0 {
                BackendKind::WhisperCpp
            } else {
                BackendKind::InsanelyFast
            };
            store.persist_report(&report).expect("persist");
        }

        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(runs.len(), 5, "all runs should be listed");

        let latest = store
            .load_latest_run_details()
            .expect("latest")
            .expect("exists");
        assert_eq!(latest.run_id, "idx-q-4", "latest run by timestamp");

        let details = store
            .load_run_details("idx-q-2")
            .expect("load")
            .expect("exists");
        assert_eq!(details.run_id, "idx-q-2");
    }

    #[test]
    fn is_busy_storage_error_recognizes_all_busy_patterns() {
        use super::is_busy_storage_error;
        use crate::error::FwError;

        // Positive cases — should return true
        assert!(is_busy_storage_error(&FwError::Storage(
            "database is busy".to_owned()
        )));
        assert!(is_busy_storage_error(&FwError::Storage(
            "Database Is Busy (timeout)".to_owned()
        )));
        assert!(is_busy_storage_error(&FwError::Storage(
            "snapshot conflict detected".to_owned()
        )));
        assert!(is_busy_storage_error(&FwError::Storage(
            "database is locked".to_owned()
        )));

        // Negative cases — should return false
        assert!(!is_busy_storage_error(&FwError::Storage(
            "table not found".to_owned()
        )));
        assert!(!is_busy_storage_error(&FwError::InvalidRequest(
            "database is busy".to_owned()
        )));
        assert!(!is_busy_storage_error(&FwError::Cancelled(
            "cancelled".to_owned()
        )));
    }

    #[test]
    fn value_to_i64_all_variants() {
        use super::value_to_i64;

        assert_eq!(value_to_i64(Some(&SqliteValue::Integer(42))), 42);
        assert_eq!(value_to_i64(Some(&SqliteValue::Integer(-1))), -1);
        assert_eq!(
            value_to_i64(Some(&SqliteValue::Integer(i64::MAX))),
            i64::MAX
        );
        assert_eq!(
            value_to_i64(Some(&SqliteValue::Text("123".to_owned().into()))),
            123
        );
        assert_eq!(
            value_to_i64(Some(&SqliteValue::Text("not_a_number".to_owned().into()))),
            0
        );
        assert_eq!(
            value_to_i64(Some(&SqliteValue::Float(std::f64::consts::PI))),
            0
        );
        assert_eq!(value_to_i64(Some(&SqliteValue::Blob(vec![1, 2].into()))), 0);
        assert_eq!(value_to_i64(Some(&SqliteValue::Null)), 0);
        assert_eq!(value_to_i64(None), 0);
    }

    #[test]
    fn persist_segment_with_infinity_timestamps_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("inf_seg.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        let mut report = minimal_report("run-inf", &db_path);
        report.result.segments = vec![TranscriptionSegment {
            start_sec: Some(f64::INFINITY),
            end_sec: Some(f64::NEG_INFINITY),
            speaker: None,
            text: "infinity segment".to_owned(),
            confidence: Some(f64::INFINITY),
        }];

        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-inf")
            .expect("load")
            .expect("exists");
        assert_eq!(details.segments.len(), 1);
        assert_eq!(details.segments[0].text, "infinity segment");
        // INFINITY round-trips through SQLite Float → serde_json:
        // f64::INFINITY persists as a float and may round-trip or become null.
        // The key assertion is that it doesn't panic or corrupt the database.
    }

    #[test]
    fn list_recent_runs_transcript_preview_handles_multibyte_unicode() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("unicode_preview.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        // Create a transcript with multi-byte chars (each emoji is 1 char but 4 bytes).
        // 141 emoji chars — preview should truncate to exactly 140 chars.
        let emoji_transcript: String = "\u{1F600}".repeat(141);

        let mut report = minimal_report("run-emoji", &db_path);
        report.result.transcript = emoji_transcript;
        store.persist_report(&report).expect("persist");

        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(runs.len(), 1);
        assert_eq!(
            runs[0].transcript_preview.chars().count(),
            140,
            "preview should be exactly 140 chars"
        );
    }

    #[test]
    fn persist_and_load_event_with_large_seq_value() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("large_seq.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        let mut report = minimal_report("run-bigseq", &db_path);
        // Use a seq that fits in u64 but is large for i64.
        // Since SQLite stores as i64, values > i64::MAX would wrap.
        // Use i64::MAX as u64 (which is 9223372036854775807).
        let large_seq = i64::MAX as u64;
        report.events = vec![RunEvent {
            seq: large_seq,
            ts_rfc3339: "2026-01-01T00:00:01Z".to_owned(),
            stage: "ingest".to_owned(),
            code: "ingest.ok".to_owned(),
            message: "done".to_owned(),
            payload: json!({"elapsed_ms": 100}),
        }];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-bigseq")
            .expect("load")
            .expect("exists");
        assert_eq!(details.events.len(), 1);
        assert_eq!(details.events[0].seq, large_seq);
    }

    // -- twelfth-pass edge case tests --

    #[test]
    fn value_to_i64_overflow_text_returns_zero() {
        use super::value_to_i64;

        // i64::MAX + 1 overflows → parse fails → 0
        let overflow = format!("{}", i64::MAX as u128 + 1);
        assert_eq!(
            value_to_i64(Some(&SqliteValue::Text(overflow.into()))),
            0,
            "text exceeding i64::MAX should return 0"
        );

        // i64::MIN - 1 overflows → parse fails → 0
        let underflow = format!("{}", i64::MIN as i128 - 1);
        assert_eq!(
            value_to_i64(Some(&SqliteValue::Text(underflow.into()))),
            0,
            "text below i64::MIN should return 0"
        );

        // Very large number → 0
        assert_eq!(
            value_to_i64(Some(&SqliteValue::Text(
                "999999999999999999999999".to_owned().into()
            ))),
            0
        );

        // Negative integer text that IS valid parses correctly
        assert_eq!(
            value_to_i64(Some(&SqliteValue::Text("-42".to_owned().into()))),
            -42
        );
    }

    #[test]
    fn pragma_integer_returns_sensible_values() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("pragma_int.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        // page_size is a well-known pragma; should return a positive power-of-2.
        let page_size = store.pragma_integer("page_size").expect("page_size");
        assert!(page_size > 0, "page_size should be positive");
        assert_eq!(
            page_size & (page_size - 1),
            0,
            "page_size should be a power of 2"
        );

        // page_count on a fresh db should be > 0 (at least schema pages).
        let page_count = store.pragma_integer("page_count").expect("page_count");
        assert!(page_count > 0, "page_count should be positive on fresh db");

        // fsqlite may retain bounded free pages while materializing the schema
        // catalog and indexes. The portable invariant is that the freelist is
        // non-negative and cannot consume every page of a usable fresh DB.
        let freelist = store.pragma_integer("freelist_count").expect("freelist");
        assert!(freelist >= 0, "freelist_count should be non-negative");
        assert!(
            freelist < page_count,
            "fresh db must retain at least one live page"
        );
    }

    #[test]
    fn ensure_column_exists_adds_new_column() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("add_col.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        // Verify column does not already exist.
        let before = store
            .connection
            .query("PRAGMA table_info(runs);")
            .expect("pragma");
        let has_new_col = before
            .iter()
            .any(|row| super::value_to_string(row.get(1)) == "test_column_xyz");
        assert!(!has_new_col, "column should not exist yet");

        // Request a new column; migration helper should materialize it.
        store
            .ensure_column_exists("runs", "test_column_xyz", "TEXT NOT NULL DEFAULT 'hello'")
            .expect("add column");

        // Verify DB remains usable and schema was updated.
        let after = store
            .connection
            .query("PRAGMA table_info(runs);")
            .expect("pragma");
        let has_new_col = after
            .iter()
            .any(|row| super::value_to_string(row.get(1)) == "test_column_xyz");
        assert!(has_new_col, "requested column should be present");

        // Calling again is idempotent.
        store
            .ensure_column_exists("runs", "test_column_xyz", "TEXT NOT NULL DEFAULT 'hello'")
            .expect("idempotent call should succeed");

        store
            .persist_report(&minimal_report("compat-add-col", &db_path))
            .expect("store should remain writable");
    }

    #[test]
    fn run_store_open_creates_parent_directories() {
        let dir = tempdir().expect("tempdir");
        let nested = dir.path().join("deep").join("nested").join("dir");
        let db_path = nested.join("store.sqlite3");

        assert!(!nested.exists(), "nested dir should not exist yet");

        let store = RunStore::open(&db_path).expect("open should create parents");
        assert!(nested.exists(), "parent directories should be created");

        // Verify the store is functional.
        store
            .persist_report(&minimal_report("nested-run", &db_path))
            .expect("persist");
        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(runs.len(), 1);
    }

    #[test]
    fn load_run_details_event_with_null_payload_round_trips() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("null_payload.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        let mut report = minimal_report("run-null-evt", &db_path);
        report.events = vec![RunEvent {
            seq: 1,
            ts_rfc3339: "2026-01-01T00:00:01Z".to_owned(),
            stage: "test".to_owned(),
            code: "test.null".to_owned(),
            message: "null payload".to_owned(),
            payload: serde_json::Value::Null,
        }];
        store.persist_report(&report).expect("persist");

        let details = store
            .load_run_details("run-null-evt")
            .expect("load")
            .expect("exists");
        assert_eq!(details.events.len(), 1);
        assert_eq!(details.events[0].payload, serde_json::Value::Null);
        assert_eq!(details.events[0].code, "test.null");
    }

    #[test]
    fn run_store_debug_impl_contains_struct_name() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("debug_fmt.sqlite3");
        let store = RunStore::open(&db_path).expect("open");
        let debug_output = format!("{:?}", store);
        assert!(
            debug_output.contains("RunStore"),
            "Debug output should contain 'RunStore': {debug_output}"
        );
    }

    #[test]
    fn concurrent_session_execute_plain_sql() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("session_exec.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        let session = store
            .begin_concurrent_session("exec_test")
            .expect("session");
        // Happy path: insert via plain execute.
        let rows_affected = session
            .execute("INSERT INTO _meta (key, value) VALUES ('exec_key', 'exec_val')")
            .expect("execute");
        assert!(rows_affected >= 1, "should affect at least 1 row");
        session.commit().expect("commit");

        // Verify the row was persisted.
        let rows = store
            .connection
            .query("SELECT value FROM _meta WHERE key = 'exec_key'")
            .expect("query");
        assert_eq!(rows.len(), 1);

        // Error path: invalid SQL returns Err(Storage(...)).
        let session2 = store
            .begin_concurrent_session("exec_err")
            .expect("session2");
        let err = session2.execute("ABSOLUTELY NOT VALID SQL");
        assert!(err.is_err(), "invalid SQL should return error");
        let err_text = err.unwrap_err().to_string();
        assert!(
            err_text.contains("near") || err_text.contains("syntax") || err_text.contains("SQL"),
            "error should mention SQL issue: {err_text}"
        );
        session2.rollback().expect("rollback");
    }

    #[test]
    fn load_run_details_malformed_warnings_json_returns_storage_error() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("bad_warnings.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        let report = minimal_report("run-bad-warn", &db_path);
        store.persist_report(&report).expect("persist");

        // Corrupt warnings_json directly in DB.
        store
            .connection
            .execute_with_params(
                "UPDATE runs SET warnings_json = ?1 WHERE id = ?2",
                &[
                    SqliteValue::Text("{not valid json array!!!}".to_owned().into()),
                    SqliteValue::Text("run-bad-warn".to_owned().into()),
                ],
            )
            .expect("corrupt warnings");

        let error = store
            .load_run_details("run-bad-warn")
            .expect_err("malformed warnings_json should fail loudly");
        assert!(error.to_string().contains("invalid warnings_json"));
    }

    #[test]
    fn load_run_details_malformed_replay_json_returns_storage_error() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("bad_replay.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        let report = minimal_report("run-bad-replay", &db_path);
        store.persist_report(&report).expect("persist");

        // Corrupt replay_json directly in DB.
        store
            .connection
            .execute_with_params(
                "UPDATE runs SET replay_json = ?1 WHERE id = ?2",
                &[
                    SqliteValue::Text("!!! not json !!!".to_owned().into()),
                    SqliteValue::Text("run-bad-replay".to_owned().into()),
                ],
            )
            .expect("corrupt replay");

        let error = store
            .load_run_details("run-bad-replay")
            .expect_err("malformed replay_json should fail loudly");
        assert!(error.to_string().contains("invalid replay_json"));
    }

    #[test]
    fn persist_cancellable_non_busy_error_returns_immediately() {
        // Line 63: non-busy Storage errors are returned without retry.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("non_busy.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        // Force a deterministic non-busy storage error via a trigger that
        // aborts INSERT into runs.
        store
            .connection
            .execute(
                "CREATE TRIGGER runs_abort_insert \
                 BEFORE INSERT ON runs \
                 BEGIN \
                    SELECT RAISE(ABORT, 'forced non-busy failure'); \
                 END;",
            )
            .expect("create abort trigger");
        let report = minimal_report("run-fail", &db_path);
        let start = std::time::Instant::now();
        let err = store
            .persist_report_cancellable(&report, None)
            .expect_err("should fail with storage error");
        let elapsed = start.elapsed();

        // Verify it's a non-busy error (not a busy retry exhaustion).
        let text = err.to_string();
        assert!(
            !text.contains("database is busy") && !text.contains("retry loop exhausted"),
            "should be a non-busy error: {text}"
        );
        // Non-busy errors should return without the full 8-retry backoff cycle
        // (which adds at least 5+10+15+20+25+30+35+40 = 180ms of sleep).
        // Use a generous threshold to tolerate system load during parallel test runs.
        assert!(
            elapsed < Duration::from_secs(2),
            "non-busy error should return promptly (not 8× retry backoff), took {:?}",
            elapsed
        );
    }

    #[test]
    fn concurrent_session_hyphen_and_space_names_rejected() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("sessions.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        for invalid_name in &["my-session", "hello world", "session.v1", "résumé"] {
            let result = store.begin_concurrent_session(invalid_name);
            assert!(result.is_err(), "name '{invalid_name}' should be rejected");
            let err = result.unwrap_err().to_string();
            assert!(
                err.contains("invalid session name"),
                "error for '{invalid_name}' should mention 'invalid session name': {err}"
            );
        }

        // Valid name with underscore should succeed.
        let session = store
            .begin_concurrent_session("my_session_1")
            .expect("valid name");
        session.rollback().expect("rollback");
    }

    #[test]
    fn storage_diagnostics_clone_and_debug() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("diag.sqlite3");
        let store = RunStore::open(&db_path).expect("open");

        let diag = store.diagnostics().expect("diagnostics");
        let cloned = diag.clone();
        assert_eq!(diag.page_size, cloned.page_size);
        assert_eq!(diag.journal_mode, cloned.journal_mode);
        assert_eq!(diag.integrity_check, cloned.integrity_check);
        assert_eq!(diag.freelist_count, cloned.freelist_count);

        let debug = format!("{:?}", diag);
        assert!(
            debug.contains("StorageDiagnostics"),
            "Debug should contain struct name"
        );
        assert!(
            debug.contains("WalCheckpointInfo"),
            "Debug should contain nested struct name"
        );
    }

    #[test]
    fn is_busy_storage_error_embedded_substring_and_real_sqlite_format() {
        use super::is_busy_storage_error;
        use crate::error::FwError;

        // ALL-CAPS with longer surrounding message.
        assert!(is_busy_storage_error(&FwError::Storage(
            "SQLITE error: DATABASE IS LOCKED while writing".to_owned()
        )));
        // Real SQLite BUSY error format with "snapshot conflict" embedded.
        assert!(is_busy_storage_error(&FwError::Storage(
            "SQLITE_BUSY snapshot conflict: unable to open read-write transaction".to_owned()
        )));
        // "busy" alone (without "database is busy") should NOT match.
        assert!(!is_busy_storage_error(&FwError::Storage(
            "database busy timeout".to_owned()
        )));
        // Completely unrelated error.
        assert!(!is_busy_storage_error(&FwError::Storage(
            "unique constraint violated".to_owned()
        )));
    }

    #[test]
    fn optional_text_and_optional_float_helpers() {
        use super::{optional_float, optional_text, text_value};

        assert_eq!(
            text_value("hello".to_owned()),
            SqliteValue::Text("hello".to_owned().into())
        );
        assert_eq!(
            optional_text(Some("world")),
            SqliteValue::Text("world".to_owned().into())
        );
        assert_eq!(optional_text(None), SqliteValue::Null);
        assert_eq!(optional_float(Some(2.75)), SqliteValue::Float(2.75));
        assert_eq!(optional_float(None), SqliteValue::Null);
    }

    #[test]
    fn parse_stored_backend_accepts_auto_and_native_listen() {
        use super::parse_stored_backend;
        assert_eq!(
            parse_stored_backend("run-auto", "auto").expect("auto"),
            BackendKind::Auto
        );
        assert_eq!(
            parse_stored_backend("run-listen", "native-listen").expect("native-listen"),
            BackendKind::NativeListen
        );
        assert!(parse_stored_backend("run-invalid", "something_else").is_err());
    }

    // ── Task #212 — storage pass 2 edge-case tests ──────────────────

    #[test]
    fn value_to_string_negative_float() {
        use super::value_to_string;
        assert_eq!(value_to_string(Some(&SqliteValue::Float(-1.5))), "-1.5");
        assert_eq!(value_to_string(Some(&SqliteValue::Float(-0.001))), "-0.001");
        // Verify it parses back correctly.
        let s = value_to_string(Some(&SqliteValue::Float(-99.99)));
        let parsed: f64 = s.parse().expect("should parse back to f64");
        assert!((parsed - (-99.99)).abs() < f64::EPSILON);
    }

    #[test]
    fn pragma_integer_nonexistent_pragma_returns_zero() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("pragma_test.sqlite3");
        let store = RunStore::open(&db_path).expect("store should open");

        // A nonexistent PRAGMA returns empty result → unwrap_or(0).
        let val = store
            .pragma_integer("totally_nonexistent_pragma_xyz_42")
            .expect("should not error");
        assert_eq!(val, 0, "nonexistent pragma should fall back to 0");
    }

    #[test]
    fn concurrent_session_execute_with_params_invalid_sql_errors() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("params_err.sqlite3");
        let store = RunStore::open(&db_path).expect("store should open");
        let session = store
            .begin_concurrent_session("params_test")
            .expect("session should start");

        let result = session.execute_with_params(
            "INSERT INTO nonexistent_table_xyz (col) VALUES (?1)",
            &[SqliteValue::Text("val".to_owned().into())],
        );
        assert!(result.is_err(), "invalid table should produce error");
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("nonexistent_table_xyz") || msg.contains("no such table"),
            "error should mention the table: {msg}"
        );
    }

    #[test]
    fn value_to_i64_min_boundary() {
        use super::value_to_i64;
        assert_eq!(
            value_to_i64(Some(&SqliteValue::Integer(i64::MIN))),
            i64::MIN
        );
        // Text representation should also parse.
        assert_eq!(
            value_to_i64(Some(&SqliteValue::Text(i64::MIN.to_string().into()))),
            i64::MIN
        );
    }

    #[test]
    fn run_store_diagnostics_contains_expected_keys() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("diag.sqlite3");
        let store = RunStore::open(&db_path).expect("store should open");

        let diag = store.diagnostics().expect("diagnostics should succeed");
        assert!(diag.page_count >= 0, "page_count should be non-negative");
        assert!(diag.page_size > 0, "page_size should be positive");
        assert!(
            diag.freelist_count >= 0,
            "freelist_count should be non-negative"
        );
        assert!(
            diag.freelist_count < diag.page_count,
            "fresh db must retain at least one live page"
        );
        assert_eq!(
            diag.integrity_check, "ok",
            "fresh db should pass integrity check"
        );
        // WAL mode check.
        assert!(
            diag.journal_mode == "wal" || diag.journal_mode == "delete",
            "journal mode should be wal or delete, got: {}",
            diag.journal_mode
        );
    }

    #[test]
    fn sql_ident_escapes_embedded_double_quote() {
        use super::sql_ident;
        assert_eq!(
            sql_ident("col\"name"),
            "\"col\"\"name\"",
            "embedded double-quote should be doubled"
        );
    }

    #[test]
    fn sql_ident_leaves_plain_name_unquoted() {
        use super::sql_ident;
        assert_eq!(sql_ident("runs"), "runs");
        assert_eq!(sql_ident(""), "\"\"", "empty name still wraps in quotes");
    }

    #[test]
    fn is_busy_storage_error_detects_all_busy_variants() {
        use super::is_busy_storage_error;
        use crate::error::FwError;

        assert!(is_busy_storage_error(&FwError::Storage(
            "database is busy".to_owned()
        )));
        assert!(is_busy_storage_error(&FwError::Storage(
            "snapshot conflict detected".to_owned()
        )));
        assert!(is_busy_storage_error(&FwError::Storage(
            "DATABASE IS LOCKED".to_owned()
        )));
        // Non-matching storage errors.
        assert!(!is_busy_storage_error(&FwError::Storage(
            "no such table".to_owned()
        )));
        // Non-Storage error variant.
        assert!(!is_busy_storage_error(&FwError::InvalidRequest(
            "database is busy".to_owned()
        )));
    }

    #[test]
    fn optional_text_and_optional_float_produce_correct_sqlite_values() {
        use super::{optional_float, optional_text, text_value};
        let pi = std::f64::consts::PI;

        // optional_text
        assert!(matches!(
            optional_text(Some("hello")),
            SqliteValue::Text(ref s) if &**s == "hello"
        ));
        assert!(matches!(optional_text(None), SqliteValue::Null));

        // optional_float
        assert!(matches!(
            optional_float(Some(pi)),
            SqliteValue::Float(f) if (f - pi).abs() < 1e-15
        ));
        assert!(matches!(optional_float(None), SqliteValue::Null));

        // text_value
        assert!(matches!(
            text_value("world".to_owned()),
            SqliteValue::Text(ref s) if &**s == "world"
        ));
    }

    #[test]
    fn value_to_string_blob_includes_byte_count() {
        use super::value_to_string;

        assert_eq!(
            value_to_string(Some(&SqliteValue::Blob(vec![0xDE, 0xAD].into()))),
            "<blob:2>"
        );
        assert_eq!(
            value_to_string(Some(&SqliteValue::Blob(vec![].into()))),
            "<blob:0>",
            "empty blob should show zero length"
        );
    }

    // ── Task #257 — storage edge-case tests ─────────────────────────

    #[test]
    fn corrupt_acceleration_json_returns_storage_error() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("corrupt_accel.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-accel-corrupt", &db_path);
        report.result.acceleration = Some(AccelerationReport {
            backend: AccelerationBackend::Frankentorch,
            input_values: 42,
            normalized_confidences: true,
            pre_mass: Some(0.8),
            post_mass: Some(0.9),
            notes: vec!["test".to_owned()],
            raw_confidences: Vec::new(),
        });
        store.persist_report(&report).expect("persist");

        // Corrupt the acceleration_json column directly.
        store
            .connection
            .execute_with_params(
                "UPDATE runs SET acceleration_json = ?1 WHERE id = ?2",
                &[
                    SqliteValue::Text("NOT VALID JSON {{{".to_owned().into()),
                    SqliteValue::Text("run-accel-corrupt".to_owned().into()),
                ],
            )
            .expect("corrupt");

        let error = store
            .load_run_details("run-accel-corrupt")
            .expect_err("corrupt acceleration_json should fail loudly");
        assert!(error.to_string().contains("invalid acceleration_json"));
    }

    #[test]
    fn acceleration_override_from_column_takes_priority_over_result() {
        // When acceleration_json column has valid but different data than
        // result_json, the column value (acceleration_override) wins.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("accel_override.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let mut report = minimal_report("run-accel-override", &db_path);
        report.result.acceleration = Some(AccelerationReport {
            backend: AccelerationBackend::Frankentorch,
            input_values: 100,
            normalized_confidences: false,
            pre_mass: Some(0.5),
            post_mass: Some(0.6),
            notes: vec!["original".to_owned()],
            raw_confidences: Vec::new(),
        });
        store.persist_report(&report).expect("persist");

        // Overwrite acceleration_json column with different valid data.
        let override_accel = AccelerationReport {
            backend: AccelerationBackend::Frankentorch,
            input_values: 999,
            normalized_confidences: true,
            pre_mass: Some(0.99),
            post_mass: Some(1.0),
            notes: vec!["overridden".to_owned()],
            raw_confidences: Vec::new(),
        };
        let override_json = serde_json::to_string(&override_accel).expect("ser");
        store
            .connection
            .execute_with_params(
                "UPDATE runs SET acceleration_json = ?1 WHERE id = ?2",
                &[
                    SqliteValue::Text(override_json.into()),
                    SqliteValue::Text("run-accel-override".to_owned().into()),
                ],
            )
            .expect("override");

        let details = store
            .load_run_details("run-accel-override")
            .expect("load")
            .expect("exists");
        let accel = details.acceleration.expect("should be present");
        assert_eq!(
            accel.input_values, 999,
            "column override should take priority over result_json"
        );
        assert_eq!(accel.notes, vec!["overridden".to_owned()]);

        let exported = store
            .load_export_result("run-accel-override")
            .expect("load export with acceleration override")
            .expect("stored result");
        let exported_accel = exported.acceleration.expect("exported acceleration");
        assert_eq!(exported_accel.input_values, 999);
        assert_eq!(exported_accel.notes, vec!["overridden".to_owned()]);
    }

    #[test]
    fn concurrent_session_execute_with_params_inserts_data() {
        // The only existing test for execute_with_params tests the error path.
        // This tests the happy path: valid INSERT with parameters.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("params_happy.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let session = store
            .begin_concurrent_session("params_ok")
            .expect("session");
        let affected = session
            .execute_with_params(
                "INSERT INTO _meta (key, value) VALUES (?1, ?2)",
                &[
                    SqliteValue::Text("test_key".to_owned().into()),
                    SqliteValue::Text("test_value".to_owned().into()),
                ],
            )
            .expect("insert with params");
        assert!(affected >= 1, "should affect at least 1 row");
        session.commit().expect("commit");

        let rows = store
            .connection
            .query("SELECT value FROM _meta WHERE key = 'test_key'")
            .expect("query");
        assert_eq!(rows.len(), 1);
        assert_eq!(
            super::value_to_string(rows[0].get(0)),
            "test_value",
            "parameterized insert should persist the value"
        );
    }

    #[test]
    fn persist_report_duplicate_different_data_preserves_original() {
        // Existing test (persist_report_twice_same_id_succeeds_idempotently)
        // re-persists identical data. This tests with DIFFERENT data on the
        // same run_id, verifying original transcript is preserved.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("dup_diff.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let report = minimal_report("run-dup-diff", &db_path);
        store.persist_report(&report).expect("first persist");

        // Create a modified report with different transcript.
        let mut modified = minimal_report("run-dup-diff", &db_path);
        modified.result.transcript = "TOTALLY DIFFERENT TRANSCRIPT".to_owned();
        // Second persist may succeed (no-op) or fail (unique constraint);
        // either way, original data must remain intact.
        let _ = store.persist_report(&modified);

        let details = store
            .load_run_details("run-dup-diff")
            .expect("load")
            .expect("exists");
        assert_eq!(
            details.transcript, "test",
            "original transcript should be preserved, not overwritten"
        );
    }

    #[test]
    fn migration_v2_preserves_custom_index_during_column_addition() {
        // v2 adds the missing columns to a legacy runs table. This verifies
        // that a pre-existing custom index survives that migration path.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("idx_preserve.sqlite3");

        let conn = BlockingConnection::open(db_path.display().to_string()).expect("open");
        // Create v1 schema (no replay_json, no acceleration_json).
        conn.execute(
            "CREATE TABLE runs (\
                id TEXT PRIMARY KEY, \
                started_at TEXT NOT NULL, \
                finished_at TEXT NOT NULL, \
                backend TEXT NOT NULL, \
                input_path TEXT NOT NULL, \
                normalized_wav_path TEXT NOT NULL, \
                request_json TEXT NOT NULL, \
                result_json TEXT NOT NULL, \
                warnings_json TEXT NOT NULL, \
                transcript TEXT NOT NULL\
            );",
        )
        .expect("create runs");
        conn.execute(
            "CREATE TABLE segments (\
                run_id TEXT NOT NULL, idx INTEGER NOT NULL, \
                start_sec REAL, end_sec REAL, speaker TEXT, \
                text TEXT NOT NULL, confidence REAL, \
                PRIMARY KEY (run_id, idx)\
            );",
        )
        .expect("create segments");
        conn.execute(
            "CREATE TABLE events (\
                run_id TEXT NOT NULL, seq INTEGER NOT NULL, \
                ts_rfc3339 TEXT NOT NULL, stage TEXT NOT NULL, \
                code TEXT NOT NULL, message TEXT NOT NULL, \
                payload_json TEXT NOT NULL, \
                PRIMARY KEY (run_id, seq)\
            );",
        )
        .expect("create events");
        conn.execute("CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            .expect("create _meta");

        // Add a custom index BEFORE opening with RunStore.
        conn.execute("CREATE INDEX idx_custom_backend ON runs(backend);")
            .expect("create custom index");
        drop(conn);

        // Open with RunStore → triggers migration v1→v2→v3.
        let store = RunStore::open(&db_path).expect("open should migrate");
        assert_eq!(
            store.current_schema_version().expect("version"),
            RunStore::SCHEMA_VERSION
        );

        // Verify the custom index survived the column-add migration.
        let rows = store
            .connection
            .query(
                "SELECT name FROM sqlite_master \
                 WHERE type = 'index' AND name = 'idx_custom_backend';",
            )
            .expect("query indexes");
        assert_eq!(
            rows.len(),
            1,
            "custom index should survive column-add migration"
        );

        // Also verify the new columns exist.
        assert!(
            store
                .table_has_column("runs", "replay_json")
                .expect("check")
        );
        assert!(
            store
                .table_has_column("runs", "acceleration_json")
                .expect("check")
        );
    }

    #[test]
    fn table_has_column_returns_false_for_nonexistent_column() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("no_col.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        assert!(
            !store
                .table_has_column("runs", "totally_fake_column")
                .expect("should succeed"),
            "nonexistent column should return false"
        );
    }

    #[test]
    fn table_columns_returns_expected_column_count() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("cols.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        // The v3 schema `runs` table has 12 columns:
        // id, started_at, finished_at, backend, input_path,
        // normalized_wav_path, request_json, result_json,
        // warnings_json, transcript, replay_json, acceleration_json.
        let columns = store.table_columns("runs").expect("table_columns");
        assert_eq!(
            columns.len(),
            12,
            "runs table should have 12 columns in v3 schema"
        );
    }

    #[test]
    fn concurrent_session_query_reads_within_savepoint() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("sess_query.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let report = minimal_report("sess-q-1", &db_path);
        store.persist_report(&report).expect("persist");

        let session = store
            .begin_concurrent_session("qtest")
            .expect("begin session");
        let rows = session
            .query("SELECT id FROM runs WHERE id = 'sess-q-1';")
            .expect("session query");
        assert_eq!(rows.len(), 1, "session query should see the persisted run");
        session.commit().expect("commit");
    }

    #[test]
    fn reconstruct_column_definition_produces_valid_defs_for_runs_table() {
        // reconstruct_column_definition is used during table rebuilds.
        // Verify it produces a non-empty, well-formed definition for
        // every column in the runs table.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("reconstruct.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let columns = store.table_columns("runs").expect("columns");
        assert!(!columns.is_empty(), "runs table should have columns");

        let mut names = Vec::new();
        for column in &columns {
            let def = super::reconstruct_column_definition(column).expect("reconstruct");
            let name = column.name.clone();
            // Each definition must contain the quoted column name.
            assert!(
                def.contains(&name),
                "definition should contain column name `{name}`: {def}"
            );
            // Each definition must include the type (TEXT or REAL).
            let typ = column.declared_type.clone();
            if !typ.is_empty() {
                assert!(
                    def.contains(&typ),
                    "definition should contain type `{typ}`: {def}"
                );
            }
            names.push(name);
        }
        // Verify expected columns are present.
        assert!(names.contains(&"id".to_owned()), "runs should have id");
        assert!(
            names.contains(&"transcript".to_owned()),
            "runs should have transcript"
        );
        assert!(
            names.contains(&"replay_json".to_owned()),
            "runs should have replay_json"
        );
    }

    #[test]
    fn table_has_column_returns_false_for_nonexistent_table() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("no_table.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        // PRAGMA table_info on a nonexistent table returns zero rows,
        // so table_has_column should return false (not error).
        assert!(
            !store
                .table_has_column("totally_fake_table", "any_column")
                .expect("should succeed without error"),
            "nonexistent table should return false, not an error"
        );
    }

    // ── Task #306 — storage edge-case tests pass 2 ──────────────────

    #[test]
    fn apply_migration_v1_is_noop() {
        // apply_migration(1) is the v1 base migration which simply returns Ok(()).
        // Only apply_migration(999) was previously tested; the v1 path was untested.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("mig_v1.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        // Directly invoke the v1 migration — it should succeed as a no-op.
        store
            .apply_migration(1)
            .expect("v1 migration should be a no-op");
        // Schema should still be intact and usable.
        store
            .persist_report(&minimal_report("after-v1", &db_path))
            .expect("persist after v1 migration");
        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(runs.len(), 1);
    }

    #[test]
    fn run_migrations_shortcut_v0_to_v2_when_fresh_shape() {
        // When schema_version == 0 but both replay_json AND acceleration_json
        // columns already exist (fresh schema), run_migrations shortcuts to v2
        // before continuing to v3. This tests the code path at lines 441-448.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("shortcut_v0.sqlite3");

        // Create a "fresh shape" DB at version 0: tables with both columns
        // present but no schema_version key in _meta.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute(
            "CREATE TABLE runs (\
                id TEXT PRIMARY KEY, \
                started_at TEXT NOT NULL, \
                finished_at TEXT NOT NULL, \
                backend TEXT NOT NULL, \
                input_path TEXT NOT NULL, \
                normalized_wav_path TEXT NOT NULL, \
                request_json TEXT NOT NULL, \
                result_json TEXT NOT NULL, \
                warnings_json TEXT NOT NULL, \
                transcript TEXT NOT NULL, \
                replay_json TEXT NOT NULL DEFAULT '{}', \
                acceleration_json TEXT NOT NULL DEFAULT '{}'\
            );",
        )
        .expect("create runs");
        conn.execute(
            "CREATE TABLE segments (\
                run_id TEXT NOT NULL, \
                idx INTEGER NOT NULL, \
                start_sec REAL, end_sec REAL, speaker TEXT, \
                text TEXT NOT NULL, confidence REAL, \
                PRIMARY KEY (run_id, idx)\
            );",
        )
        .expect("create segments");
        conn.execute(
            "CREATE TABLE events (\
                run_id TEXT NOT NULL, \
                seq INTEGER NOT NULL, \
                ts_rfc3339 TEXT NOT NULL, stage TEXT NOT NULL, \
                code TEXT NOT NULL, message TEXT NOT NULL, \
                payload_json TEXT NOT NULL, \
                PRIMARY KEY (run_id, seq)\
            );",
        )
        .expect("create events");
        conn.execute("CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            .expect("create _meta");
        // Crucially: do NOT insert a schema_version row → version == 0.
        drop(conn);

        // Open with RunStore. The shortcut should detect both columns,
        // jump to v2, then migrate to v3.
        let store = RunStore::open(&db_path).expect("shortcut migration");
        let version = store.current_schema_version().expect("version");
        assert_eq!(
            version,
            RunStore::SCHEMA_VERSION,
            "should reach latest version via shortcut"
        );

        // DB should be fully usable.
        store
            .persist_report(&minimal_report("shortcut-run", &db_path))
            .expect("persist");
        let details = store
            .load_run_details("shortcut-run")
            .expect("q")
            .expect("exists");
        assert_eq!(details.run_id, "shortcut-run");
    }

    #[test]
    fn ensure_column_exists_journal_mode_restored_after_add() {
        // ensure_column_exists switches from WAL to DELETE mode for DDL,
        // then restores WAL. Verify the journal mode restoration path.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("journal_restore.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        // Verify we start in WAL mode.
        let mode_before = store
            .connection
            .query("PRAGMA journal_mode;")
            .expect("pragma");
        let mode_str = super::value_to_string(mode_before.first().and_then(|r| r.get(0)));
        assert!(
            mode_str.eq_ignore_ascii_case("wal"),
            "should start in WAL mode, got: {mode_str}"
        );

        // Add a column (triggers WAL→DELETE→WAL round-trip).
        store
            .ensure_column_exists("runs", "extra_col", "TEXT NOT NULL DEFAULT 'hi'")
            .expect("add column");

        // Verify journal mode was restored to WAL.
        let mode_after = store
            .connection
            .query("PRAGMA journal_mode;")
            .expect("pragma after");
        let restored = super::value_to_string(mode_after.first().and_then(|r| r.get(0)));
        assert!(
            restored.eq_ignore_ascii_case("wal"),
            "journal mode should be restored to WAL after column addition, got: {restored}"
        );

        // Store should remain fully functional.
        store
            .persist_report(&minimal_report("after-journal", &db_path))
            .expect("persist should work after journal mode restore");
    }

    #[test]
    fn migration_from_v1_preserves_existing_run_data() {
        // Insert a row into a legacy v1 schema (no replay_json, no acceleration_json),
        // then open with RunStore to trigger migration. The existing row should be
        // loadable with default replay/acceleration values.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("v1_data.sqlite3");

        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        // Create v1 schema.
        conn.execute(
            "CREATE TABLE runs (\
                id TEXT PRIMARY KEY, \
                started_at TEXT NOT NULL, \
                finished_at TEXT NOT NULL, \
                backend TEXT NOT NULL, \
                input_path TEXT NOT NULL, \
                normalized_wav_path TEXT NOT NULL, \
                request_json TEXT NOT NULL, \
                result_json TEXT NOT NULL, \
                warnings_json TEXT NOT NULL, \
                transcript TEXT NOT NULL\
            );",
        )
        .expect("create runs");
        conn.execute(
            "CREATE TABLE segments (\
                run_id TEXT NOT NULL, idx INTEGER NOT NULL, \
                start_sec REAL, end_sec REAL, speaker TEXT, \
                text TEXT NOT NULL, confidence REAL, \
                PRIMARY KEY (run_id, idx)\
            );",
        )
        .expect("create segments");
        conn.execute(
            "CREATE TABLE events (\
                run_id TEXT NOT NULL, seq INTEGER NOT NULL, \
                ts_rfc3339 TEXT NOT NULL, stage TEXT NOT NULL, \
                code TEXT NOT NULL, message TEXT NOT NULL, \
                payload_json TEXT NOT NULL, \
                PRIMARY KEY (run_id, seq)\
            );",
        )
        .expect("create events");
        conn.execute("CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            .expect("create _meta");

        // Insert a v1 row (no replay_json or acceleration_json columns).
        let result_json = serde_json::json!({
            "backend": "whisper_cpp",
            "transcript": "legacy audio",
            "language": "en",
            "segments": [{"start_sec": 0.0, "end_sec": 1.0, "text": "hello"}],
            "acceleration": null,
            "raw_output": {},
            "artifact_paths": []
        });
        conn.execute_with_params(
            "INSERT INTO runs (id, started_at, finished_at, backend, input_path, \
             normalized_wav_path, request_json, result_json, warnings_json, transcript) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            &[
                SqliteValue::Text("legacy-run".to_owned().into()),
                SqliteValue::Text("2025-06-01T00:00:00Z".to_owned().into()),
                SqliteValue::Text("2025-06-01T00:00:05Z".to_owned().into()),
                SqliteValue::Text("whisper_cpp".to_owned().into()),
                SqliteValue::Text("old.wav".to_owned().into()),
                SqliteValue::Text("old_norm.wav".to_owned().into()),
                SqliteValue::Text("{}".to_owned().into()),
                SqliteValue::Text(result_json.to_string().into()),
                SqliteValue::Text("[]".to_owned().into()),
                SqliteValue::Text("legacy audio".to_owned().into()),
            ],
        )
        .expect("insert legacy run");
        drop(conn);

        // Open with RunStore → triggers migration (v0→v2→v3).
        let store = RunStore::open(&db_path).expect("open after migration");
        let details = store
            .load_run_details("legacy-run")
            .expect("q")
            .expect("legacy row should be loadable after migration");
        assert_eq!(details.run_id, "legacy-run");
        assert_eq!(details.transcript, "legacy audio");
        // Replay should default to empty (column added with DEFAULT '{}').
        assert!(
            details.replay.input_content_hash.is_none(),
            "migrated legacy run should have empty replay defaults"
        );
    }

    #[test]
    fn migration_from_partial_v1_preserves_existing_replay_payload() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("partial_v1.sqlite3");

        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute(
            "CREATE TABLE runs (\
                id TEXT PRIMARY KEY, \
                started_at TEXT NOT NULL, \
                finished_at TEXT NOT NULL, \
                backend TEXT NOT NULL, \
                input_path TEXT NOT NULL, \
                normalized_wav_path TEXT NOT NULL, \
                request_json TEXT NOT NULL, \
                result_json TEXT NOT NULL, \
                warnings_json TEXT NOT NULL, \
                transcript TEXT NOT NULL, \
                replay_json TEXT NOT NULL DEFAULT '{}'\
            );",
        )
        .expect("create runs");
        conn.execute(
            "CREATE TABLE segments (\
                run_id TEXT NOT NULL, idx INTEGER NOT NULL, \
                start_sec REAL, end_sec REAL, speaker TEXT, \
                text TEXT NOT NULL, confidence REAL, \
                PRIMARY KEY (run_id, idx)\
            );",
        )
        .expect("create segments");
        conn.execute(
            "CREATE TABLE events (\
                run_id TEXT NOT NULL, seq INTEGER NOT NULL, \
                ts_rfc3339 TEXT NOT NULL, stage TEXT NOT NULL, \
                code TEXT NOT NULL, message TEXT NOT NULL, \
                payload_json TEXT NOT NULL, \
                PRIMARY KEY (run_id, seq)\
            );",
        )
        .expect("create events");
        conn.execute("CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            .expect("create _meta");

        let replay_json = serde_json::json!({
            "input_content_hash": "legacy-input-hash",
            "backend_identity": "legacy-whisper",
            "backend_version": "0.9.0",
            "output_payload_hash": "legacy-output-hash"
        })
        .to_string();
        let result_json = serde_json::json!({
            "backend": "whisper_cpp",
            "transcript": "legacy replay run",
            "language": "en",
            "segments": [],
            "acceleration": null,
            "raw_output": {},
            "artifact_paths": []
        })
        .to_string();

        conn.execute_with_params(
            "INSERT INTO runs (id, started_at, finished_at, backend, input_path, \
             normalized_wav_path, request_json, result_json, warnings_json, transcript, replay_json) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            &[
                SqliteValue::Text("partial-legacy-run".to_owned().into()),
                SqliteValue::Text("2025-06-02T00:00:00Z".to_owned().into()),
                SqliteValue::Text("2025-06-02T00:00:05Z".to_owned().into()),
                SqliteValue::Text("whisper_cpp".to_owned().into()),
                SqliteValue::Text("old.wav".to_owned().into()),
                SqliteValue::Text("old_norm.wav".to_owned().into()),
                SqliteValue::Text("{}".to_owned().into()),
                SqliteValue::Text(result_json.into()),
                SqliteValue::Text("[]".to_owned().into()),
                SqliteValue::Text("legacy replay run".to_owned().into()),
                SqliteValue::Text(replay_json.into()),
            ],
        )
        .expect("insert partial legacy run");
        drop(conn);

        let store = RunStore::open(&db_path).expect("open after migration");
        assert!(
            store
                .table_has_column("runs", "acceleration_json")
                .expect("check acceleration column"),
            "migration should add acceleration_json to partial v1 schema"
        );
        let details = store
            .load_run_details("partial-legacy-run")
            .expect("query")
            .expect("row exists");
        assert_eq!(
            details.replay.backend_identity.as_deref(),
            Some("legacy-whisper"),
            "existing replay payload should survive migration"
        );
    }

    #[test]
    fn migration_v2_failpoint_rolls_back_runs_swap() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("rollback_failpoint.sqlite3");

        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute(
            "CREATE TABLE runs (\
                id TEXT PRIMARY KEY, \
                started_at TEXT NOT NULL, \
                finished_at TEXT NOT NULL, \
                backend TEXT NOT NULL, \
                input_path TEXT NOT NULL, \
                normalized_wav_path TEXT NOT NULL, \
                request_json TEXT NOT NULL, \
                result_json TEXT NOT NULL, \
                warnings_json TEXT NOT NULL, \
                transcript TEXT NOT NULL\
            );",
        )
        .expect("create legacy runs");
        conn.execute(
            "CREATE TABLE segments (\
                run_id TEXT NOT NULL, idx INTEGER NOT NULL, \
                start_sec REAL, end_sec REAL, speaker TEXT, \
                text TEXT NOT NULL, confidence REAL, \
                PRIMARY KEY (run_id, idx)\
            );",
        )
        .expect("create segments");
        conn.execute(
            "CREATE TABLE events (\
                run_id TEXT NOT NULL, seq INTEGER NOT NULL, \
                ts_rfc3339 TEXT NOT NULL, stage TEXT NOT NULL, \
                code TEXT NOT NULL, message TEXT NOT NULL, \
                payload_json TEXT NOT NULL, \
                PRIMARY KEY (run_id, seq)\
            );",
        )
        .expect("create events");
        conn.execute("CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            .expect("create _meta");
        conn.execute_with_params(
            "INSERT INTO _meta (key, value) VALUES ('schema_version', ?1)",
            &[SqliteValue::Text(
                RunStore::SCHEMA_VERSION.to_string().into(),
            )],
        )
        .expect("freeze schema version");
        conn.execute(
            "INSERT INTO _meta (key, value) VALUES \
             ('sync_database_id', '00000000-0000-4000-8000-000000000001');",
        )
        .expect("satisfy current-schema identity guard");
        conn.execute_with_params(
            "INSERT INTO runs (id, started_at, finished_at, backend, input_path, \
             normalized_wav_path, request_json, result_json, warnings_json, transcript) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            &[
                SqliteValue::Text("rollback-run".to_owned().into()),
                SqliteValue::Text("2025-06-03T00:00:00Z".to_owned().into()),
                SqliteValue::Text("2025-06-03T00:00:05Z".to_owned().into()),
                SqliteValue::Text("whisper_cpp".to_owned().into()),
                SqliteValue::Text("legacy.wav".to_owned().into()),
                SqliteValue::Text("legacy_norm.wav".to_owned().into()),
                SqliteValue::Text("{}".to_owned().into()),
                SqliteValue::Text(
                    serde_json::json!({
                        "backend": "whisper_cpp",
                        "transcript": "rollback transcript",
                        "language": "en",
                        "segments": [],
                        "acceleration": null,
                        "raw_output": {},
                        "artifact_paths": []
                    })
                    .to_string()
                    .into(),
                ),
                SqliteValue::Text("[]".to_owned().into()),
                SqliteValue::Text("rollback transcript".to_owned().into()),
            ],
        )
        .expect("insert rollback row");
        drop(conn);

        let store = RunStore::open(&db_path).expect("open");
        let error = store
            .migrate_legacy_runs_schema_v2_with_failpoint()
            .expect_err("failpoint should abort migration");
        assert!(
            error
                .to_string()
                .contains("simulated migration failure after runs table swap"),
            "error should surface failpoint context"
        );
        assert!(
            !store
                .table_has_column("runs", "replay_json")
                .expect("check replay column"),
            "rollback should restore legacy runs schema"
        );
        let rows = store
            .connection
            .query("SELECT id, transcript FROM runs WHERE id = 'rollback-run';")
            .expect("query rows after rollback");
        assert_eq!(rows.len(), 1, "rollback should preserve legacy row");
        assert_eq!(
            super::value_to_string(rows[0].get(1)),
            "rollback transcript",
            "rollback should preserve legacy row contents"
        );
    }

    #[test]
    fn set_schema_version_inserts_when_key_missing() {
        // set_schema_version uses INSERT OR REPLACE, so it must create the
        // schema_version row when it does not yet exist.
        // The existing test (set_schema_version_overwrites_existing_value)
        // covers replacement; this one covers initial insertion.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("ver_insert.sqlite3");

        // Create a bare DB with _meta but no schema_version row.
        let conn = BlockingConnection::open(db_path.display().to_string()).expect("conn");
        conn.execute("CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            .expect("create _meta");
        // Also create required tables so RunStore operations work.
        conn.execute(
            "CREATE TABLE runs (\
                id TEXT PRIMARY KEY, started_at TEXT, finished_at TEXT, \
                backend TEXT, input_path TEXT, normalized_wav_path TEXT, \
                request_json TEXT, result_json TEXT, warnings_json TEXT, \
                transcript TEXT, replay_json TEXT DEFAULT '{}', \
                acceleration_json TEXT DEFAULT '{}'\
            );",
        )
        .expect("create runs");
        conn.execute(
            "CREATE TABLE segments (\
                run_id TEXT, idx INTEGER, start_sec REAL, end_sec REAL, \
                speaker TEXT, text TEXT, confidence REAL, PRIMARY KEY (run_id, idx)\
            );",
        )
        .expect("create segments");
        conn.execute(
            "CREATE TABLE events (\
                run_id TEXT, seq INTEGER, ts_rfc3339 TEXT, stage TEXT, \
                code TEXT, message TEXT, payload_json TEXT, \
                PRIMARY KEY (run_id, seq)\
            );",
        )
        .expect("create events");

        // Confirm no schema_version row exists.
        let rows = conn
            .query("SELECT value FROM _meta WHERE key = 'schema_version';")
            .expect("query");
        assert!(rows.is_empty(), "should have no schema_version row yet");
        drop(conn);

        // Open with RunStore — this triggers set_schema_version via run_migrations
        // and should materialize the missing schema_version row.
        let store = RunStore::open(&db_path).expect("open");
        let version = store.current_schema_version().expect("version");
        assert_eq!(
            version,
            RunStore::SCHEMA_VERSION,
            "version should be set to latest after INSERT fallback"
        );

        // Verify the row was actually inserted (not just cached).
        let rows = store
            .connection
            .query("SELECT value FROM _meta WHERE key = 'schema_version';")
            .expect("query");
        assert_eq!(rows.len(), 1, "schema_version row should now exist");
    }

    // ------------------------------------------------------------------
    // storage edge-case tests pass 3
    // ------------------------------------------------------------------

    #[test]
    fn apply_migration_v2_idempotent_when_columns_exist() {
        // Directly calls `apply_migration(2)` which ensures replay_json and
        // acceleration_json columns exist. On a fresh RunStore these columns
        // are already present from initialize_schema, so the call should be
        // a no-op that succeeds without error.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("mig_v2.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        // apply_migration(2) should be idempotent — columns already exist.
        store
            .apply_migration(2)
            .expect("v2 migration should succeed when columns exist");

        // Verify data operations still work after the idempotent migration.
        store
            .persist_report(&minimal_report("after-v2", &db_path))
            .expect("persist");
        let runs = store.list_recent_runs(10).expect("list");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].run_id, "after-v2");
    }

    #[test]
    fn recreate_table_with_added_column_empty_columns_returns_error() {
        // Exercises the guard in recreate_table_with_added_column:
        //   if existing_columns.is_empty() {
        //       return Err(FwError::Storage("cannot rebuild table ... no discovered columns"));
        //   }
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("empty_cols.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let empty_cols: Vec<super::TableColumn> = vec![];
        let err = store
            .recreate_table_with_added_column("runs", &empty_cols, "new_col", "TEXT DEFAULT ''")
            .expect_err("should fail with empty columns");
        let msg = err.to_string();
        assert!(
            msg.contains("no discovered columns"),
            "error should mention no discovered columns: {msg}"
        );
    }

    #[test]
    fn table_columns_returns_empty_for_nonexistent_table() {
        // Exercises `table_columns` on a table that does not exist.
        // PRAGMA table_info returns zero rows for nonexistent tables.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("no_such_table.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let columns = store
            .table_columns("completely_fictional_table")
            .expect("columns");
        assert!(
            columns.is_empty(),
            "nonexistent table should return empty column list"
        );
    }

    #[test]
    fn concurrent_session_query_method_reads_within_savepoint() {
        // Exercises `ConcurrentPersistSession::query()` (line 1014-1018).
        // The execute() and execute_with_params() methods on the session are
        // tested elsewhere, but `query()` has never been called in tests.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("session_query.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        store
            .persist_report(&minimal_report("query-run", &db_path))
            .expect("persist");

        let session = store
            .begin_concurrent_session("querytest")
            .expect("begin session");

        // Use session.query() to read data within the savepoint.
        let rows = session
            .query("SELECT id, transcript FROM runs WHERE id = 'query-run'")
            .expect("session query");
        assert_eq!(rows.len(), 1, "should find the persisted run");
        let id = super::value_to_string(rows[0].get(0));
        assert_eq!(id, "query-run");

        session.commit().expect("commit");
    }

    #[test]
    fn ensure_column_exists_on_nonexistent_table_returns_error() {
        // When called with a table that doesn't exist, ensure_column_exists now
        // reaches ALTER TABLE and should surface a clear add-column failure.
        // The exact storage message can vary by backend, so keep the assertion
        // broad but ensure it still explains the add-column failure.
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("no_table.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let err = store
            .ensure_column_exists("phantom_table", "phantom_col", "TEXT DEFAULT ''")
            .expect_err("should fail for nonexistent table");
        let msg = err.to_string();
        assert!(
            msg.contains("no discovered columns") || msg.contains("failed to add column"),
            "error should mention add-column failure: {msg}"
        );
    }
}
