//! Caller-admitted, immutable model generations for embedded CPU inference.
//!
//! The host supplies an `Arc<[u8]>`. This boundary never resolves a pathname,
//! downloads weights, or consults the process-wide model cache. The digest
//! authenticates the same immutable allocation used by the parser. Revocation
//! stops loading and decoding at their next checkpoint; live owners keep their
//! charges until their buffers and source references have been dropped.
//!
//! # Accounting scope
//!
//! Source charges cover driver-held references under the selected overlap
//! policy. Resident charges cover [`LoadedModelMemory`] buffer capacities and
//! are admitted **after construction, before publication**. They do not bound
//! peak construction memory, inference scratch, allocator overhead, caller-held
//! source references or process RSS. The host must budget those separately.
//! CPU placement avoids process-global Metal weight caches. Request results
//! and custom-vocabulary tries are never retained in this model's caches.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use super::decode::{self, DecodeOutput, DecodeParams, LoadedModel, LoadedModelMemory};
use super::encoder::EncoderPrecision;
use super::ggml::{GgmlModel, HostReader};
use super::{ComputeDevicePolicy, WhisperHParams};
use crate::error::{FwError, FwResult};

/// Native frontend revision for canonical, 16 kHz mono f32 PCM. The artifact
/// digest also binds the model's embedded mel filterbank.
pub const FRONTEND_REVISION: &str = "fw-whisper-pcm16k-logmel-v1";

/// A host-defined artifact generation and its sharing authority. Changing the
/// upstream preprocessing revision requires a new grant and fresh state.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModelStoreIdentity {
    pub store_id: String,
    pub model_id: String,
    pub sharing_authority: String,
    pub generation: u64,
    pub sha256: [u8; 32],
    pub preprocessing_revision: String,
}

impl ModelStoreIdentity {
    fn validate(&self) -> FwResult<()> {
        for (name, value) in [
            ("store_id", &self.store_id),
            ("model_id", &self.model_id),
            ("sharing_authority", &self.sharing_authority),
            ("preprocessing_revision", &self.preprocessing_revision),
        ] {
            if value.trim().is_empty() || value.len() > 4096 {
                return Err(FwError::InvalidRequest(format!(
                    "model_store.identity: {name} must contain 1..=4096 bytes"
                )));
            }
        }
        Ok(())
    }
}

/// How overlapping immutable source allocations are charged under one grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceChargePolicy {
    /// Charge each load, even if its source allocation overlaps another load.
    PerLoad,
    /// Charge clones of the same allocation once until the last admitted load
    /// releases it. Equal bytes in distinct allocations are charged twice.
    SharedAllocation,
}

/// Limits shared by all operations and models using one admission.
#[derive(Clone, Copy, Debug)]
pub struct ModelAdmissionLimits {
    pub max_source_bytes: usize,
    /// Retained immutable buffer capacity; see the module's accounting scope.
    pub max_resident_bytes: usize,
    /// Total workers reserved by concurrently active operations on this grant.
    pub max_workers: usize,
    /// Maximum bytes supplied to an underlying source-read callback.
    pub max_read_bytes: usize,
    pub source_charge_policy: SourceChargePolicy,
}

/// A consistent view of logical revocation and physical driver ownership.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdmissionSnapshot {
    pub revoked: bool,
    pub source_bytes: usize,
    pub resident_bytes: usize,
    pub loaded_models: usize,
    pub active_operations: usize,
    pub active_workers: usize,
}

impl AdmissionSnapshot {
    /// All driver-owned resources have been released. Original source Arcs
    /// retained by the host may independently keep their allocation alive.
    pub fn is_quiescent(self) -> bool {
        self.source_bytes == 0
            && self.resident_bytes == 0
            && self.loaded_models == 0
            && self.active_operations == 0
            && self.active_workers == 0
    }
}

/// Explicit CPU arithmetic path selected at load time so default and opt-in
/// int8 paths are independently qualified and never pooled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ComputeArithmeticPath {
    /// Shipping CPU default (`f32` encoder, standard decoder).
    #[default]
    Default,
    /// Opt-in quality-safe quantized encoder path (`i7` Q/K/V/MLP + full-`i8`
    /// residual `attn.out`), independent of ambient environment overrides.
    Int8Encoder,
}

impl ComputeArithmeticPath {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default-f32-encoder",
            Self::Int8Encoder => "opt-in-quality-safe-int8-encoder",
        }
    }
}

/// Weight access route chosen for an admitted load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightAccessRoute {
    /// Positioned caller callbacks bounded by `max_read_bytes` (zero retained
    /// source slab bytes after load; supports arbitrary short reads).
    PositionedReadWindows,
    /// Caller-owned immutable read-only mapping sliced strictly on page
    /// boundaries and guarded against stale post-revocation reads.
    AdmittedReadOnlyMapping,
}

impl WeightAccessRoute {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PositionedReadWindows => "positioned-read-windows",
            Self::AdmittedReadOnlyMapping => "admitted-read-only-mapping",
        }
    }
}

/// Policy governing how [`CallerWeightSource`] selects between positioned read
/// windows and an optional admitted read-only mapping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WeightAccessSelectionPolicy {
    /// Probe actual read I/O cost and compare source-memory budget feasibility
    /// before choosing the lowest-cost feasible route.
    #[default]
    AutoLowestCost,
    /// Require bounded positioned read windows (fail closed if unavailable).
    RequirePositionedReadWindows,
    /// Require the caller's admitted read-only mapping (fail closed if
    /// unavailable or over `max_source_bytes`).
    RequireAdmittedMapping,
}

/// Real I/O and memory cost comparison recorded before loading weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightAccessCostComparison {
    pub source_len: u64,
    pub max_read_bytes: usize,
    pub mapping_page_size_bytes: Option<usize>,
    pub positioned_available: bool,
    pub mapping_available: bool,
    pub positioned_probe_bytes: usize,
    pub positioned_probe_ns: u64,
    pub positioned_estimated_read_calls: u64,
    pub positioned_estimated_total_io_ns: u64,
    pub positioned_source_memory_bytes: usize,
    pub positioned_scratch_window_bytes: usize,
    pub positioned_within_budget: bool,
    pub mapping_probe_ns: u64,
    pub mapping_estimated_page_reads: u64,
    pub mapping_estimated_total_io_ns: u64,
    pub mapping_source_memory_bytes: usize,
    pub mapping_within_budget: bool,
    pub selected_route: WeightAccessRoute,
    pub selection_reason: String,
}

/// Scratch and pending-read accounting snapshot for one [`ModelAdmission`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScratchAccountingSnapshot {
    pub live_scratch_bytes: usize,
    pub peak_scratch_bytes: usize,
    pub active_pending_reads: usize,
    pub drained_reads: u64,
}

impl ScratchAccountingSnapshot {
    #[must_use]
    pub const fn is_quiescent(self) -> bool {
        self.live_scratch_bytes == 0 && self.active_pending_reads == 0
    }
}

/// Live counters exposed by [`CallerWeightSource`] for auditing read windows,
/// short reads, page crossings, stale-page blocks, and pending-read drain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WeightSourceMetrics {
    pub read_calls: u64,
    pub short_reads: u64,
    pub bytes_read: u64,
    pub max_window_seen: usize,
    pub page_boundary_crossings: u64,
    pub stale_page_blocks: u64,
    pub pending_reads: usize,
    pub drained_reads: u64,
}

/// Receipt attached to every loaded [`AdmittedModel`] describing the selected
/// weight route, cost comparison, arithmetic path, and I/O/scratch counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightAccessReceipt {
    pub route: WeightAccessRoute,
    pub arithmetic_path: ComputeArithmeticPath,
    pub encoder_precision: EncoderPrecision,
    pub encoder_precision_source: &'static str,
    pub cost_comparison: WeightAccessCostComparison,
    pub read_calls: u64,
    pub short_reads: u64,
    pub bytes_read: u64,
    pub max_window_seen: usize,
    pub page_boundary_crossings: u64,
    pub stale_page_blocks: u64,
    pub peak_load_scratch_bytes: usize,
    pub pending_reads_at_finish: usize,
}

type PositionedReadFn = dyn Fn(u64, &mut [u8]) -> FwResult<usize> + Send + Sync;

#[derive(Default)]
struct WeightSourceCounters {
    read_calls: AtomicU64,
    short_reads: AtomicU64,
    bytes_read: AtomicU64,
    max_window_seen: AtomicUsize,
    page_boundary_crossings: AtomicU64,
    stale_page_blocks: AtomicU64,
    pending_reads: AtomicUsize,
    drained_reads: AtomicU64,
    drained_mu: Mutex<()>,
    drained_cv: Condvar,
}

impl WeightSourceCounters {
    fn snapshot(&self) -> WeightSourceMetrics {
        WeightSourceMetrics {
            read_calls: self.read_calls.load(Ordering::Acquire),
            short_reads: self.short_reads.load(Ordering::Acquire),
            bytes_read: self.bytes_read.load(Ordering::Acquire),
            max_window_seen: self.max_window_seen.load(Ordering::Acquire),
            page_boundary_crossings: self.page_boundary_crossings.load(Ordering::Acquire),
            stale_page_blocks: self.stale_page_blocks.load(Ordering::Acquire),
            pending_reads: self.pending_reads.load(Ordering::Acquire),
            drained_reads: self.drained_reads.load(Ordering::Acquire),
        }
    }

    fn record_window(&self, window: usize) {
        let mut current = self.max_window_seen.load(Ordering::Relaxed);
        while window > current {
            match self.max_window_seen.compare_exchange_weak(
                current,
                window,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }

    fn wait_drained(&self, timeout: Duration) -> bool {
        let guard = self
            .drained_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (guard, _) = self
            .drained_cv
            .wait_timeout_while(guard, timeout, |_| {
                self.pending_reads.load(Ordering::Acquire) > 0
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        drop(guard);
        self.pending_reads.load(Ordering::Acquire) == 0
    }
}

struct InFlightReadGuard {
    counters: Arc<WeightSourceCounters>,
    admission: Arc<ModelAdmission>,
}

impl InFlightReadGuard {
    fn enter(counters: &Arc<WeightSourceCounters>, admission: &Arc<ModelAdmission>) -> Self {
        counters.pending_reads.fetch_add(1, Ordering::AcqRel);
        admission.begin_pending_read();
        Self {
            counters: Arc::clone(counters),
            admission: Arc::clone(admission),
        }
    }
}

impl Drop for InFlightReadGuard {
    fn drop(&mut self) {
        self.counters.drained_reads.fetch_add(1, Ordering::AcqRel);
        let prev = self.counters.pending_reads.fetch_sub(1, Ordering::AcqRel);
        self.admission.finish_pending_read();
        if prev == 1 {
            let _guard = self
                .counters
                .drained_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.counters.drained_cv.notify_all();
        }
    }
}

/// Optional caller-owned read-only weight mapping with explicit page boundaries.
#[derive(Clone)]
pub struct AdmittedReadOnlyMapping {
    bytes: Arc<[u8]>,
    page_size_bytes: usize,
}

impl AdmittedReadOnlyMapping {
    /// Construct a page-bounded read-only mapping view over immutable `bytes`.
    pub fn new(bytes: Arc<[u8]>, page_size_bytes: usize) -> FwResult<Self> {
        if bytes.is_empty() {
            return Err(FwError::InvalidRequest(
                "model_store.mapping: empty mapping".to_owned(),
            ));
        }
        if page_size_bytes == 0 {
            return Err(FwError::InvalidRequest(
                "model_store.mapping: page_size_bytes must be positive".to_owned(),
            ));
        }
        Ok(Self {
            bytes,
            page_size_bytes,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    #[must_use]
    pub const fn page_size_bytes(&self) -> usize {
        self.page_size_bytes
    }
}

/// Caller-controlled immutable weight source supporting bounded positioned read
/// windows, an optional admitted read-only mapping, or both for cost-based
/// route selection.
#[derive(Clone)]
pub struct CallerWeightSource {
    total_len: u64,
    positioned_read_at: Option<Arc<PositionedReadFn>>,
    admitted_mapping: Option<AdmittedReadOnlyMapping>,
    counters: Arc<WeightSourceCounters>,
}

impl CallerWeightSource {
    /// Build a positioned-read-only immutable weight source.
    pub fn positioned(
        total_len: u64,
        read_at: impl Fn(u64, &mut [u8]) -> FwResult<usize> + Send + Sync + 'static,
    ) -> FwResult<Self> {
        if total_len == 0 {
            return Err(FwError::InvalidRequest(
                "model_store.source: total_len must be positive".to_owned(),
            ));
        }
        Ok(Self {
            total_len,
            positioned_read_at: Some(Arc::new(read_at)),
            admitted_mapping: None,
            counters: Arc::new(WeightSourceCounters::default()),
        })
    }

    /// Build an admitted-mapping-only immutable weight source.
    pub fn admitted_mapping(mapping: AdmittedReadOnlyMapping) -> FwResult<Self> {
        let total_len = u64::try_from(mapping.len()).map_err(|_| {
            FwError::InvalidRequest("model_store.mapping: length overflow".to_owned())
        })?;
        Ok(Self {
            total_len,
            positioned_read_at: None,
            admitted_mapping: Some(mapping),
            counters: Arc::new(WeightSourceCounters::default()),
        })
    }

    /// Build a hybrid source offering both bounded positioned reads and an
    /// optional admitted read-only mapping so [`WeightAccessSelectionPolicy::AutoLowestCost`]
    /// can compare real I/O and memory costs before choosing a route.
    pub fn hybrid(
        mapping: AdmittedReadOnlyMapping,
        read_at: impl Fn(u64, &mut [u8]) -> FwResult<usize> + Send + Sync + 'static,
    ) -> FwResult<Self> {
        let total_len = u64::try_from(mapping.len()).map_err(|_| {
            FwError::InvalidRequest("model_store.mapping: length overflow".to_owned())
        })?;
        Ok(Self {
            total_len,
            positioned_read_at: Some(Arc::new(read_at)),
            admitted_mapping: Some(mapping),
            counters: Arc::new(WeightSourceCounters::default()),
        })
    }

    #[must_use]
    pub const fn total_len(&self) -> u64 {
        self.total_len
    }

    #[must_use]
    pub fn metrics(&self) -> WeightSourceMetrics {
        self.counters.snapshot()
    }

    #[must_use]
    pub fn pending_reads(&self) -> usize {
        self.counters.pending_reads.load(Ordering::Acquire)
    }

    /// Wait until every in-flight read callback started on this source has
    /// returned and released its guard.
    #[must_use]
    pub fn wait_for_pending_reads_drained(&self, timeout: Duration) -> bool {
        self.counters.wait_drained(timeout)
    }
}

#[derive(Default)]
struct AdmissionState {
    snapshot: AdmissionSnapshot,
    shared_sources: HashMap<usize, SharedSource>,
    scratch_bytes: usize,
    peak_scratch_bytes: usize,
    active_pending_reads: usize,
    drained_reads: u64,
}

struct SharedSource {
    references: usize,
    // Keep the allocation's address reserved until its registration is removed
    // under the grant lock, even after its last strong reference drops. Without
    // this weak owner an allocator could reuse the address in the gap before
    // SourceCharge::drop, making a different source look already charged.
    _allocation: Weak<[u8]>,
}

/// A revocable grant bound to one exact identity. Sharing this Arc deliberately
/// shares authority and budget. No global registry returns another grant.
pub struct ModelAdmission {
    identity: ModelStoreIdentity,
    limits: ModelAdmissionLimits,
    state: Mutex<AdmissionState>,
    released: Condvar,
}

impl ModelAdmission {
    pub fn new(identity: ModelStoreIdentity, limits: ModelAdmissionLimits) -> FwResult<Arc<Self>> {
        identity.validate()?;
        if limits.max_source_bytes == 0
            || limits.max_resident_bytes == 0
            || limits.max_workers == 0
            || limits.max_read_bytes == 0
        {
            return Err(FwError::InvalidRequest(
                "model_store.limits: byte limits, workers and read window must be positive"
                    .to_owned(),
            ));
        }
        Ok(Arc::new(Self {
            identity,
            limits,
            state: Mutex::new(AdmissionState::default()),
            released: Condvar::new(),
        }))
    }

    pub fn identity(&self) -> &ModelStoreIdentity {
        &self.identity
    }

    pub fn snapshot(&self) -> AdmissionSnapshot {
        self.state().snapshot
    }

    /// Current live/peak scratch bytes and pending-read drain counts on this grant.
    pub fn scratch_snapshot(&self) -> ScratchAccountingSnapshot {
        let state = self.state();
        ScratchAccountingSnapshot {
            live_scratch_bytes: state.scratch_bytes,
            peak_scratch_bytes: state.peak_scratch_bytes,
            active_pending_reads: state.active_pending_reads,
            drained_reads: state.drained_reads,
        }
    }

    /// Irreversible logical withdrawal. In-flight work drains cooperatively;
    /// memory held by live owners remains charged until they release it.
    pub fn revoke(&self) {
        self.state().snapshot.revoked = true;
        self.released.notify_all();
    }

    /// A blocking host-side completion fence. A live model handle prevents
    /// quiescence even after revocation; drop it before waiting for release.
    pub fn wait_for_quiescence(&self, timeout: Duration) -> bool {
        let (state, _) = self
            .released
            .wait_timeout_while(self.state(), timeout, |state| {
                !(state.snapshot.is_quiescent()
                    && state.scratch_bytes == 0
                    && state.active_pending_reads == 0)
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.snapshot.is_quiescent() && state.scratch_bytes == 0 && state.active_pending_reads == 0
    }

    fn begin_pending_read(&self) {
        let mut state = self.state();
        state.active_pending_reads += 1;
    }

    fn finish_pending_read(&self) {
        let mut state = self.state();
        state.active_pending_reads = state.active_pending_reads.saturating_sub(1);
        state.drained_reads = state.drained_reads.saturating_add(1);
        self.released.notify_all();
    }

    fn reserve_scratch(
        self: &Arc<Self>,
        bytes: usize,
        max_scratch_bytes: usize,
    ) -> FwResult<ScratchCharge> {
        let mut state = self.state();
        check_admitted(&state)?;
        let next = checked_charge(
            state.scratch_bytes,
            bytes,
            max_scratch_bytes,
            "scratch_budget",
        )?;
        state.scratch_bytes = next;
        if next > state.peak_scratch_bytes {
            state.peak_scratch_bytes = next;
        }
        Ok(ScratchCharge {
            admission: Arc::clone(self),
            bytes,
        })
    }

    fn additional_source_charge_needed(&self, mapping: &AdmittedReadOnlyMapping) -> usize {
        let shared = self.limits.source_charge_policy == SourceChargePolicy::SharedAllocation;
        let state = self.state();
        let key = mapping.bytes.as_ptr() as usize;
        if shared && state.shared_sources.contains_key(&key) {
            0
        } else {
            mapping.len()
        }
    }

    fn state(&self) -> MutexGuard<'_, AdmissionState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn check(&self) -> FwResult<()> {
        check_admitted(&self.state())
    }

    fn begin(self: &Arc<Self>, requested_workers: usize) -> FwResult<Operation> {
        let workers = requested_workers
            .max(1)
            .min(self.limits.max_workers)
            .min(super::usable_cpus().max(1));
        let mut state = self.state();
        check_admitted(&state)?;
        let active_workers = checked_charge(
            state.snapshot.active_workers,
            workers,
            self.limits.max_workers,
            "worker_budget",
        )?;
        state.snapshot.active_workers = active_workers;
        state.snapshot.active_operations += 1;
        Ok(Operation {
            admission: Arc::clone(self),
            workers,
        })
    }

    fn retain_source(self: &Arc<Self>, bytes: Arc<[u8]>) -> FwResult<Arc<AdmittedSource>> {
        if bytes.is_empty() {
            return Err(FwError::InvalidRequest(
                "model_store.source: empty artifact".to_owned(),
            ));
        }
        let key = bytes.as_ptr() as usize;
        let len = bytes.len();
        let shared = self.limits.source_charge_policy == SourceChargePolicy::SharedAllocation;
        let mut state = self.state();
        check_admitted(&state)?;
        let already_charged = shared && state.shared_sources.contains_key(&key);
        if !already_charged {
            state.snapshot.source_bytes = checked_charge(
                state.snapshot.source_bytes,
                len,
                self.limits.max_source_bytes,
                "source_budget",
            )?;
        }
        if shared {
            state
                .shared_sources
                .entry(key)
                .or_insert_with(|| SharedSource {
                    references: 0,
                    _allocation: Arc::downgrade(&bytes),
                })
                .references += 1;
        }
        Ok(Arc::new(AdmittedSource {
            bytes,
            _charge: SourceCharge {
                admission: Arc::clone(self),
                key,
                len,
                shared,
            },
        }))
    }

    fn retain_model(self: &Arc<Self>, bytes: usize) -> FwResult<ResidentCharge> {
        let mut state = self.state();
        check_admitted(&state)?;
        state.snapshot.resident_bytes = checked_charge(
            state.snapshot.resident_bytes,
            bytes,
            self.limits.max_resident_bytes,
            "resident_budget",
        )?;
        state.snapshot.loaded_models += 1;
        Ok(ResidentCharge {
            admission: Arc::clone(self),
            bytes,
        })
    }
}

fn check_admitted(state: &AdmissionState) -> FwResult<()> {
    if state.snapshot.revoked {
        Err(FwError::Cancelled(
            "model_store.admission_revoked".to_owned(),
        ))
    } else {
        Ok(())
    }
}

fn checked_charge(current: usize, added: usize, limit: usize, kind: &str) -> FwResult<usize> {
    current
        .checked_add(added)
        .filter(|&total| total <= limit)
        .ok_or_else(|| {
            FwError::InvalidRequest(format!(
                "model_store.{kind}: charge {added} with {current} already reserved exceeds {limit}"
            ))
        })
}

struct Operation {
    admission: Arc<ModelAdmission>,
    workers: usize,
}

impl Operation {
    fn run<R: Send>(&self, work: impl FnOnce() -> FwResult<R> + Send) -> FwResult<R> {
        // Normal nested calls inherit their enclosing width. An admitted call
        // leases its own bounded CPU pool so a wider caller cannot exceed the
        // grant. The worker reservation outlives this compute lease.
        super::encoder::ensure_compute_pool_switch_safe()?;
        let pool = super::lease_compute_pool(self.workers, ComputeDevicePolicy::CpuOnly)?;
        pool.pool.install(work)
    }
}

impl Drop for Operation {
    fn drop(&mut self) {
        let mut state = self.admission.state();
        state.snapshot.active_operations -= 1;
        state.snapshot.active_workers -= self.workers;
        self.admission.released.notify_all();
    }
}

struct SourceCharge {
    admission: Arc<ModelAdmission>,
    key: usize,
    len: usize,
    shared: bool,
}

impl Drop for SourceCharge {
    fn drop(&mut self) {
        let mut state = self.admission.state();
        let release = if self.shared {
            let entry = state
                .shared_sources
                .get_mut(&self.key)
                .expect("live source charge");
            entry.references -= 1;
            if entry.references == 0 {
                state.shared_sources.remove(&self.key);
                true
            } else {
                false
            }
        } else {
            true
        };
        if release {
            state.snapshot.source_bytes -= self.len;
        }
        self.admission.released.notify_all();
    }
}

struct AdmittedSource {
    // Fields drop in declaration order: release our reference before its charge.
    bytes: Arc<[u8]>,
    _charge: SourceCharge,
}

struct ResidentCharge {
    admission: Arc<ModelAdmission>,
    bytes: usize,
}

impl Drop for ResidentCharge {
    fn drop(&mut self) {
        let mut state = self.admission.state();
        state.snapshot.resident_bytes -= self.bytes;
        state.snapshot.loaded_models -= 1;
        self.admission.released.notify_all();
    }
}

struct ScratchCharge {
    admission: Arc<ModelAdmission>,
    bytes: usize,
}

impl Drop for ScratchCharge {
    fn drop(&mut self) {
        let mut state = self.admission.state();
        state.scratch_bytes = state.scratch_bytes.saturating_sub(self.bytes);
        self.admission.released.notify_all();
    }
}

struct AdmittedModelInner {
    // Physical buffers drop before publishing the final accounting release.
    loaded: LoadedModel,
    _source: Option<Arc<AdmittedSource>>,
    _resident: ResidentCharge,
    memory: LoadedModelMemory,
    weight_access: WeightAccessReceipt,
}

/// An inference-ready model. Clones share weights and one set of charges.
/// Native inference uses copied weight representations, not zero-copy mapping.
#[derive(Clone)]
pub struct AdmittedModel {
    inner: Arc<AdmittedModelInner>,
    admission: Arc<ModelAdmission>,
}

impl AdmittedModel {
    /// Authenticate and load caller-owned immutable bytes. The checkpoint is
    /// owned because the parser owns its reader callbacks; no checkpoint is
    /// retained by the returned model after this synchronous call completes.
    pub fn load(
        bytes: Arc<[u8]>,
        admission: Arc<ModelAdmission>,
        checkpoint: impl Fn() -> FwResult<()> + Send + Sync + 'static,
    ) -> FwResult<Self> {
        let operation = admission.begin(admission.limits.max_workers)?;
        let source = admission.retain_source(bytes)?;
        let checked_admission = Arc::clone(&admission);
        let checkpoint = Arc::new(move || {
            checked_admission.check()?;
            checkpoint()?;
            checked_admission.check()
        });
        checkpoint()?;
        let mut digest = Sha256::new();
        for chunk in source.bytes.chunks(admission.limits.max_read_bytes) {
            checkpoint()?;
            digest.update(chunk);
        }
        checkpoint()?;
        let actual: [u8; 32] = digest.finalize().into();
        if actual != admission.identity.sha256 {
            return Err(FwError::InvalidRequest(
                "model_store.digest_mismatch: artifact does not match the admitted digest"
                    .to_owned(),
            ));
        }
        let read_source = Arc::clone(&source);
        let read_checkpoint = Arc::clone(&checkpoint);
        let reader = HostReader::new_bounded(
            source.bytes.len() as u64,
            admission.limits.max_read_bytes,
            move |offset, output| {
                let start = usize::try_from(offset).map_err(|_| {
                    FwError::InvalidRequest("model_store.source_offset: overflow".to_owned())
                })?;
                let end = start.checked_add(output.len()).ok_or_else(|| {
                    FwError::InvalidRequest("model_store.source_offset: overflow".to_owned())
                })?;
                let input = read_source.bytes.get(start..end).ok_or_else(|| {
                    FwError::InvalidRequest("model_store.source_range: out of bounds".to_owned())
                })?;
                output.copy_from_slice(input);
                Ok(output.len())
            },
            move || read_checkpoint(),
        )?;
        let loaded = operation.run(|| {
            let ggml = GgmlModel::load_from_host_reader(reader)?;
            LoadedModel::from_ggml_with_checkpoint(ggml, &*checkpoint)
        })?;
        checkpoint()?;
        let memory = loaded.resident_memory();
        let resident = admission.retain_model(memory.total_bytes())?;
        let (encoder_precision, encoder_precision_source) = loaded.encoder.cpu_precision();
        let source_len = source.bytes.len();
        let cost_comparison = WeightAccessCostComparison {
            source_len: source_len as u64,
            max_read_bytes: admission.limits.max_read_bytes,
            mapping_page_size_bytes: Some(4096),
            positioned_available: false,
            mapping_available: true,
            positioned_probe_bytes: 0,
            positioned_probe_ns: 0,
            positioned_estimated_read_calls: 0,
            positioned_estimated_total_io_ns: 0,
            positioned_source_memory_bytes: 0,
            positioned_scratch_window_bytes: admission.limits.max_read_bytes,
            positioned_within_budget: false,
            mapping_probe_ns: 0,
            mapping_estimated_page_reads: (source_len as u64).div_ceil(4096),
            mapping_estimated_total_io_ns: 0,
            mapping_source_memory_bytes: source_len,
            mapping_within_budget: true,
            selected_route: WeightAccessRoute::AdmittedReadOnlyMapping,
            selection_reason: "direct AdmittedModel::load admitted-mapping path".to_owned(),
        };
        let weight_access = WeightAccessReceipt {
            route: WeightAccessRoute::AdmittedReadOnlyMapping,
            arithmetic_path: ComputeArithmeticPath::Default,
            encoder_precision,
            encoder_precision_source,
            cost_comparison,
            read_calls: (source_len as u64).div_ceil(admission.limits.max_read_bytes as u64),
            short_reads: 0,
            bytes_read: source_len as u64,
            max_window_seen: admission.limits.max_read_bytes.min(source_len),
            page_boundary_crossings: (source_len as u64).div_ceil(4096).saturating_sub(1),
            stale_page_blocks: 0,
            peak_load_scratch_bytes: 0,
            pending_reads_at_finish: 0,
        };
        let model = Self {
            inner: Arc::new(AdmittedModelInner {
                loaded,
                _source: Some(source),
                _resident: resident,
                memory,
                weight_access,
            }),
            admission,
        };
        checkpoint()?;
        Ok(model)
    }

    /// Compare real I/O and memory costs for `source`, select the route under
    /// `policy`, authenticate the immutable bytes, and load weights for the
    /// requested [`ComputeArithmeticPath`] while accounting for scratch and
    /// draining all pending reads on cancellation or withdrawal.
    pub fn load_from_weight_source(
        source: CallerWeightSource,
        admission: Arc<ModelAdmission>,
        policy: WeightAccessSelectionPolicy,
        arithmetic_path: ComputeArithmeticPath,
        max_scratch_bytes: usize,
        checkpoint: impl Fn() -> FwResult<()> + Send + Sync + 'static,
    ) -> FwResult<Self> {
        let operation = admission.begin(admission.limits.max_workers)?;
        let checked_admission = Arc::clone(&admission);
        let checkpoint = Arc::new(move || {
            checked_admission.check()?;
            checkpoint()?;
            checked_admission.check()
        });
        checkpoint()?;

        let cost_comparison = select_weight_access_route(
            &source,
            &admission,
            policy,
            max_scratch_bytes,
            &*checkpoint,
        )?;
        let selected_route = cost_comparison.selected_route;
        let window_bytes = admission
            .limits
            .max_read_bytes
            .min(usize::try_from(source.total_len).unwrap_or(usize::MAX));
        let _load_scratch = admission.reserve_scratch(window_bytes, max_scratch_bytes)?;

        // Retain the admitted mapping charge only when the mapping route is chosen.
        let retained_source = match selected_route {
            WeightAccessRoute::PositionedReadWindows => None,
            WeightAccessRoute::AdmittedReadOnlyMapping => {
                let mapping = source.admitted_mapping.as_ref().ok_or_else(|| {
                    FwError::InvalidRequest(
                        "model_store.route: admitted mapping unavailable".to_owned(),
                    )
                })?;
                Some(admission.retain_source(Arc::clone(&mapping.bytes))?)
            }
        };

        // Construct the guarded, route-specific reader closure used for both
        // digest authentication and GGML tensor loading.
        let read_at = make_guarded_route_reader(
            selected_route,
            &source,
            retained_source.as_ref(),
            &admission,
        )?;

        // Authenticate exact SHA-256 across bounded read windows (supporting
        // short reads and per-page revocation checks).
        let mut digest = Sha256::new();
        let mut digest_buf = vec![0u8; window_bytes];
        let mut offset = 0u64;
        while offset < source.total_len {
            let want = usize::try_from((source.total_len - offset).min(window_bytes as u64))
                .map_err(|_| {
                    FwError::InvalidRequest("model_store.source_offset: overflow".to_owned())
                })?;
            let mut filled = 0usize;
            while filled < want {
                checkpoint()?;
                let n = read_at(offset + filled as u64, &mut digest_buf[filled..want])?;
                checkpoint()?;
                if n == 0 {
                    return Err(FwError::InvalidRequest(format!(
                        "model_store.truncated_source: EOF at {} before {}",
                        offset + filled as u64,
                        source.total_len
                    )));
                }
                if n > want - filled {
                    return Err(FwError::ContractViolation(format!(
                        "model_store.source_overread: returned {n} for {} bytes",
                        want - filled
                    )));
                }
                filled += n;
            }
            digest.update(&digest_buf[..want]);
            offset += want as u64;
        }
        checkpoint()?;
        let actual: [u8; 32] = digest.finalize().into();
        if actual != admission.identity.sha256 {
            return Err(FwError::InvalidRequest(
                "model_store.digest_mismatch: artifact does not match the admitted digest"
                    .to_owned(),
            ));
        }

        let reader_fn = Arc::clone(&read_at);
        let reader_checkpoint = Arc::clone(&checkpoint);
        let reader = HostReader::new_bounded(
            source.total_len,
            admission.limits.max_read_bytes,
            move |off, out| reader_fn(off, out),
            move || reader_checkpoint(),
        )?;

        let use_int8 = matches!(arithmetic_path, ComputeArithmeticPath::Int8Encoder);
        let loaded_result = operation.run(|| {
            let ggml = GgmlModel::load_from_host_reader(reader)?;
            LoadedModel::from_ggml_with_explicit_encoder_int8(ggml, use_int8, &*checkpoint)
        });
        let _ = source.wait_for_pending_reads_drained(Duration::from_secs(5));
        let loaded = loaded_result?;
        checkpoint()?;

        let memory = loaded.resident_memory();
        let resident = admission.retain_model(memory.total_bytes())?;
        let (encoder_precision, encoder_precision_source) = loaded.encoder.cpu_precision();
        let metrics = source.metrics();
        let scratch_snap = admission.scratch_snapshot();
        let weight_access = WeightAccessReceipt {
            route: selected_route,
            arithmetic_path,
            encoder_precision,
            encoder_precision_source,
            cost_comparison,
            read_calls: metrics.read_calls,
            short_reads: metrics.short_reads,
            bytes_read: metrics.bytes_read,
            max_window_seen: metrics.max_window_seen,
            page_boundary_crossings: metrics.page_boundary_crossings,
            stale_page_blocks: metrics.stale_page_blocks,
            peak_load_scratch_bytes: scratch_snap.peak_scratch_bytes,
            pending_reads_at_finish: metrics.pending_reads,
        };
        let model = Self {
            inner: Arc::new(AdmittedModelInner {
                loaded,
                _source: retained_source,
                _resident: resident,
                memory,
                weight_access,
            }),
            admission,
        };
        checkpoint()?;
        Ok(model)
    }

    /// Return the weight-access route, real I/O + memory cost comparison,
    /// arithmetic path provenance, and read/scratch telemetry from loading this model.
    #[must_use]
    pub fn weight_access_receipt(&self) -> &WeightAccessReceipt {
        &self.inner.weight_access
    }

    /// Return the explicit [`ComputeArithmeticPath`] bound to this loaded model.
    #[must_use]
    pub fn arithmetic_path(&self) -> ComputeArithmeticPath {
        self.inner.weight_access.arithmetic_path
    }

    /// Conservative estimate of per-request CPU inference scratch (log-mel
    /// staging + encoder activation slab + private decoder KV cache) for this model.
    #[must_use]
    pub fn estimated_inference_scratch_bytes(&self) -> usize {
        let hp = self.inner.loaded.hparams;
        let n_mels = usize::try_from(hp.n_mels.max(0)).unwrap_or(0);
        let n_audio_ctx = usize::try_from(hp.n_audio_ctx.max(0)).unwrap_or(0);
        let n_audio_state = usize::try_from(hp.n_audio_state.max(0)).unwrap_or(0);
        let n_text_ctx = usize::try_from(hp.n_text_ctx.max(0)).unwrap_or(0);
        let n_text_state = usize::try_from(hp.n_text_state.max(0)).unwrap_or(0);
        let n_text_layer = usize::try_from(hp.n_text_layer.max(0)).unwrap_or(0);
        let mel_bytes = n_mels.saturating_mul(3000).saturating_mul(4);
        let enc_bytes = n_audio_ctx.saturating_mul(n_audio_state).saturating_mul(4);
        let dec_kv_bytes = n_text_layer
            .saturating_mul(2)
            .saturating_mul(n_text_ctx)
            .saturating_mul(n_text_state)
            .saturating_mul(4);
        mel_bytes
            .saturating_add(enc_bytes)
            .saturating_add(dec_kv_bytes)
    }

    /// Decode canonical PCM while explicitly accounting for inference scratch
    /// against `max_scratch_bytes`, releasing the charge on return or cancellation.
    pub fn transcribe_with_scratch_budget(
        &self,
        audio: CanonicalAudio<'_>,
        params: &DecodeParams,
        max_scratch_bytes: usize,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<AdmittedTranscript> {
        let scratch_need = self.estimated_inference_scratch_bytes();
        let _scratch = self
            .admission
            .reserve_scratch(scratch_need, max_scratch_bytes)?;
        self.transcribe(audio, params, checkpoint)
    }

    pub fn identity(&self) -> &ModelStoreIdentity {
        self.admission.identity()
    }

    pub fn hparams(&self) -> WhisperHParams {
        self.inner.loaded.hparams
    }

    pub fn resident_memory(&self) -> LoadedModelMemory {
        self.inner.memory
    }

    /// Decode canonical PCM with private continuation, vocabulary and result
    /// state. Withdrawal/cancellation before the final checkpoint fails the
    /// request instead of publishing an incomplete transcript as success.
    pub fn transcribe(
        &self,
        audio: CanonicalAudio<'_>,
        params: &DecodeParams,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<AdmittedTranscript> {
        let operation = self.admission.begin(params.n_threads)?;
        let checkpoint = || {
            self.admission.check()?;
            checkpoint()?;
            self.admission.check()
        };
        checkpoint()?;
        if audio.sample_rate_hz != 16_000
            || audio.preprocessing_revision != self.identity().preprocessing_revision
        {
            return Err(FwError::InvalidRequest(
                "model_store.preprocessing_mismatch: expected admitted revision and 16000 Hz mono PCM"
                    .to_owned(),
            ));
        }
        let mut digest = Sha256::new();
        for chunk in audio.samples.chunks(4096) {
            checkpoint()?;
            for sample in chunk {
                if !sample.is_finite() {
                    return Err(FwError::InvalidRequest(
                        "model_store.audio: non-finite PCM sample".to_owned(),
                    ));
                }
                digest.update(sample.to_le_bytes());
            }
        }
        let mut effective = params.clone();
        effective.n_threads = operation.workers;
        effective.no_gpu = true;
        effective.bypass_transcript_cache = true;
        effective.suppress_global_segment_hook = true;
        let output = operation.run(|| {
            decode::transcribe_samples(&self.inner.loaded, audio.samples, &effective, &checkpoint)
        })?;
        checkpoint()?;
        Ok(AdmittedTranscript {
            identity: self.identity().clone(),
            frontend_revision: FRONTEND_REVISION,
            sample_sha256: digest.finalize().into(),
            sample_count: audio.samples.len(),
            output,
        })
    }

    /// Execute caller-bounded CPU inference work inside this model's admitted
    /// worker grant and revocation checks, exposing the immutable
    /// [`LoadedModel`] reference strictly for the duration of the operation.
    pub(crate) fn run_admitted_compute<R: Send>(
        &self,
        requested_workers: usize,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
        work: impl FnOnce(&LoadedModel, usize, &(dyn Fn() -> FwResult<()> + Sync)) -> FwResult<R> + Send,
    ) -> FwResult<R> {
        let operation = self.admission.begin(requested_workers)?;
        let guarded = || {
            self.admission.check()?;
            checkpoint()?;
            self.admission.check()
        };
        guarded()?;
        let workers = operation.workers;
        let result = operation.run(|| work(&self.inner.loaded, workers, &guarded))?;
        guarded()?;
        Ok(result)
    }

    /// Check that this model's admission grant has not been revoked.
    pub(crate) fn check_admitted(&self) -> FwResult<()> {
        self.admission.check()
    }
}

fn select_weight_access_route(
    source: &CallerWeightSource,
    admission: &Arc<ModelAdmission>,
    policy: WeightAccessSelectionPolicy,
    max_scratch_bytes: usize,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<WeightAccessCostComparison> {
    checkpoint()?;
    let total_len = source.total_len;
    let max_read_bytes = admission.limits.max_read_bytes;
    let window_bytes = max_read_bytes.min(usize::try_from(total_len).unwrap_or(usize::MAX));
    let positioned_available = source.positioned_read_at.is_some();
    let mapping_available = source.admitted_mapping.is_some();
    if let Some(mapping) = source.admitted_mapping.as_ref()
        && mapping.len() as u64 != total_len
    {
        return Err(FwError::InvalidRequest(format!(
            "model_store.mapping_len_mismatch: mapping len {} != source len {total_len}",
            mapping.len()
        )));
    }
    let mapping_page_size = source
        .admitted_mapping
        .as_ref()
        .map(AdmittedReadOnlyMapping::page_size_bytes);
    let positioned_within_budget = positioned_available && window_bytes <= max_scratch_bytes;
    let mapping_source_charge = source
        .admitted_mapping
        .as_ref()
        .map_or(0, |m| admission.additional_source_charge_needed(m));
    let current_source_bytes = admission.snapshot().source_bytes;
    let mapping_within_budget = mapping_available
        && window_bytes <= max_scratch_bytes
        && current_source_bytes
            .checked_add(mapping_source_charge)
            .is_some_and(|total| total <= admission.limits.max_source_bytes);

    let probe_len = window_bytes.clamp(1, 4096);
    let positioned_estimated_read_calls = total_len.div_ceil(window_bytes.max(1) as u64);
    let mapping_estimated_page_reads =
        mapping_page_size.map_or(0, |ps| total_len.div_ceil(ps.max(1) as u64));

    let mut positioned_probe_bytes = 0usize;
    let mut positioned_probe_ns = 0u64;
    if let Some(read_fn) = source.positioned_read_at.as_ref() {
        checkpoint()?;
        let mut probe_buf = vec![0u8; probe_len];
        let _guard = InFlightReadGuard::enter(&source.counters, admission);
        let t0 = Instant::now();
        let n = read_fn(0, &mut probe_buf)?;
        let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        source.counters.read_calls.fetch_add(1, Ordering::AcqRel);
        source.counters.record_window(probe_len);
        if n > probe_len {
            return Err(FwError::ContractViolation(format!(
                "model_store.probe_overread: returned {n} for {probe_len} bytes"
            )));
        }
        if n == 0 {
            return Err(FwError::InvalidRequest(
                "model_store.probe_eof: positioned probe returned 0 bytes".to_owned(),
            ));
        }
        if n < probe_len {
            source.counters.short_reads.fetch_add(1, Ordering::AcqRel);
        }
        source
            .counters
            .bytes_read
            .fetch_add(n as u64, Ordering::AcqRel);
        positioned_probe_bytes = n;
        positioned_probe_ns = elapsed_ns.max(1);
    }

    let mut mapping_probe_ns = 0u64;
    if let Some(mapping) = source.admitted_mapping.as_ref() {
        checkpoint()?;
        let t0 = Instant::now();
        let end = probe_len.min(mapping.page_size_bytes).min(mapping.len());
        let mut acc = 0u8;
        for &byte in &mapping.bytes[..end] {
            acc ^= byte;
        }
        std::hint::black_box(acc);
        mapping_probe_ns = u64::try_from(t0.elapsed().as_nanos())
            .unwrap_or(u64::MAX)
            .max(1);
    }

    let positioned_estimated_total_io_ns =
        positioned_probe_ns.saturating_mul(positioned_estimated_read_calls);
    let mapping_estimated_total_io_ns =
        mapping_probe_ns.saturating_mul(mapping_estimated_page_reads);

    let (selected_route, selection_reason) = match policy {
        WeightAccessSelectionPolicy::RequirePositionedReadWindows => {
            if !positioned_available {
                return Err(FwError::InvalidRequest(
                    "model_store.route: positioned read callback not supplied".to_owned(),
                ));
            }
            if !positioned_within_budget {
                return Err(FwError::InvalidRequest(format!(
                    "model_store.scratch_budget: read window {window_bytes} exceeds max_scratch_bytes {max_scratch_bytes}"
                )));
            }
            (
                WeightAccessRoute::PositionedReadWindows,
                "caller required positioned read windows".to_owned(),
            )
        }
        WeightAccessSelectionPolicy::RequireAdmittedMapping => {
            if !mapping_available {
                return Err(FwError::InvalidRequest(
                    "model_store.route: admitted read-only mapping not supplied".to_owned(),
                ));
            }
            if window_bytes > max_scratch_bytes {
                return Err(FwError::InvalidRequest(format!(
                    "model_store.scratch_budget: read window {window_bytes} exceeds max_scratch_bytes {max_scratch_bytes}"
                )));
            }
            if !mapping_within_budget {
                return Err(FwError::InvalidRequest(format!(
                    "model_store.source_budget: mapping charge {mapping_source_charge} with {current_source_bytes} reserved exceeds {}",
                    admission.limits.max_source_bytes
                )));
            }
            (
                WeightAccessRoute::AdmittedReadOnlyMapping,
                "caller required admitted read-only mapping".to_owned(),
            )
        }
        WeightAccessSelectionPolicy::AutoLowestCost => {
            match (positioned_within_budget, mapping_within_budget) {
                (false, false) => {
                    if window_bytes > max_scratch_bytes {
                        return Err(FwError::InvalidRequest(format!(
                            "model_store.scratch_budget: read window {window_bytes} exceeds max_scratch_bytes {max_scratch_bytes}"
                        )));
                    }
                    return Err(FwError::InvalidRequest(
                        "model_store.route: no weight access route satisfies admission limits"
                            .to_owned(),
                    ));
                }
                (true, false) => (
                    WeightAccessRoute::PositionedReadWindows,
                    if mapping_available {
                        format!(
                            "selected positioned windows (0 retained source bytes) because admitted mapping ({mapping_source_charge} bytes) exceeds source budget"
                        )
                    } else {
                        "selected positioned windows (only available route)".to_owned()
                    },
                ),
                (false, true) => (
                    WeightAccessRoute::AdmittedReadOnlyMapping,
                    "selected admitted read-only mapping (only feasible route)".to_owned(),
                ),
                (true, true) => {
                    if mapping_estimated_total_io_ns <= positioned_estimated_total_io_ns {
                        (
                            WeightAccessRoute::AdmittedReadOnlyMapping,
                            format!(
                                "selected admitted mapping within source budget (est mapping_io_ns={mapping_estimated_total_io_ns} <= positioned_io_ns={positioned_estimated_total_io_ns})"
                            ),
                        )
                    } else {
                        (
                            WeightAccessRoute::PositionedReadWindows,
                            format!(
                                "selected positioned windows with lower estimated I/O cost and 0 source slab retention (positioned_io_ns={positioned_estimated_total_io_ns} < mapping_io_ns={mapping_estimated_total_io_ns})"
                            ),
                        )
                    }
                }
            }
        }
    };

    Ok(WeightAccessCostComparison {
        source_len: total_len,
        max_read_bytes,
        mapping_page_size_bytes: mapping_page_size,
        positioned_available,
        mapping_available,
        positioned_probe_bytes,
        positioned_probe_ns,
        positioned_estimated_read_calls,
        positioned_estimated_total_io_ns,
        positioned_source_memory_bytes: 0,
        positioned_scratch_window_bytes: window_bytes,
        positioned_within_budget,
        mapping_probe_ns,
        mapping_estimated_page_reads,
        mapping_estimated_total_io_ns,
        mapping_source_memory_bytes: mapping_source_charge,
        mapping_within_budget,
        selected_route,
        selection_reason,
    })
}

fn make_guarded_route_reader(
    route: WeightAccessRoute,
    source: &CallerWeightSource,
    retained_source: Option<&Arc<AdmittedSource>>,
    admission: &Arc<ModelAdmission>,
) -> FwResult<Arc<PositionedReadFn>> {
    let counters = Arc::clone(&source.counters);
    let admission_guard = Arc::clone(admission);
    match route {
        WeightAccessRoute::PositionedReadWindows => {
            let positioned = source.positioned_read_at.clone().ok_or_else(|| {
                FwError::InvalidRequest("model_store.route: positioned reader missing".to_owned())
            })?;
            Ok(Arc::new(move |offset, output| {
                let _in_flight = InFlightReadGuard::enter(&counters, &admission_guard);
                if admission_guard.check().is_err() {
                    counters.stale_page_blocks.fetch_add(1, Ordering::AcqRel);
                    return Err(FwError::Cancelled(
                        "model_store.stale_read_blocked".to_owned(),
                    ));
                }
                counters.read_calls.fetch_add(1, Ordering::AcqRel);
                counters.record_window(output.len());
                let count = positioned(offset, output)?;
                if count > 0 && count < output.len() {
                    counters.short_reads.fetch_add(1, Ordering::AcqRel);
                }
                counters
                    .bytes_read
                    .fetch_add(count as u64, Ordering::AcqRel);
                Ok(count)
            }))
        }
        WeightAccessRoute::AdmittedReadOnlyMapping => {
            let mapping = source.admitted_mapping.as_ref().ok_or_else(|| {
                FwError::InvalidRequest("model_store.route: mapping missing".to_owned())
            })?;
            let page_size = mapping.page_size_bytes;
            let bytes = retained_source
                .map(|retained| Arc::clone(&retained.bytes))
                .unwrap_or_else(|| Arc::clone(&mapping.bytes));
            Ok(Arc::new(move |offset, output| {
                let _in_flight = InFlightReadGuard::enter(&counters, &admission_guard);
                let start = usize::try_from(offset).map_err(|_| {
                    FwError::InvalidRequest("model_store.mapping_offset: overflow".to_owned())
                })?;
                let end = start.checked_add(output.len()).ok_or_else(|| {
                    FwError::InvalidRequest("model_store.mapping_offset: overflow".to_owned())
                })?;
                if end > bytes.len() {
                    return Err(FwError::InvalidRequest(
                        "model_store.mapping_range: out of bounds".to_owned(),
                    ));
                }
                counters.read_calls.fetch_add(1, Ordering::AcqRel);
                counters.record_window(output.len());
                let mut copied = 0usize;
                while copied < output.len() {
                    if admission_guard.check().is_err() {
                        counters.stale_page_blocks.fetch_add(1, Ordering::AcqRel);
                        return Err(FwError::Cancelled(
                            "model_store.stale_page_blocked".to_owned(),
                        ));
                    }
                    let pos = start + copied;
                    let page_rem = page_size - (pos % page_size);
                    let take = (output.len() - copied).min(page_rem);
                    output[copied..copied + take].copy_from_slice(&bytes[pos..pos + take]);
                    copied += take;
                    if copied < output.len() {
                        counters
                            .page_boundary_crossings
                            .fetch_add(1, Ordering::AcqRel);
                    }
                }
                counters
                    .bytes_read
                    .fetch_add(copied as u64, Ordering::AcqRel);
                Ok(copied)
            }))
        }
    }
}

/// Build a deterministic, non-trivial, self-contained Whisper GGML model blob
/// suitable for offline reproducible qualification of [`AdmittedModel`] and
/// immutable speech encoder-state sharing without external multi-MB downloads.
///
/// Uses `n_vocab = 51864` (matching `tiny.en`), `n_mels = 16`,
/// `n_audio_ctx = 1500`, `n_audio_state = 16`, `n_audio_head = 2`,
/// `n_audio_layer = 2`, `n_text_ctx = 32`, `n_text_state = 16`,
/// `n_text_head = 2`, `n_text_layer = 1`, `ftype = 0` (`f32`), a non-zero
/// triangular mel filterbank (`16 x 201`), and deterministic non-trivial
/// encoder/decoder weights so distinct PCM inputs yield distinct log-mel
/// spectrograms, distinct encoder frames, and distinct decoder logits.
#[must_use]
pub fn synthetic_qualification_ggml_bytes() -> Vec<u8> {
    const GGML_MAGIC: u32 = 0x6767_6d6c;
    const N_VOCAB: i32 = 51_864;
    const N_AUDIO_CTX: i32 = 1500;
    const N_AUDIO_STATE: i32 = 16;
    const N_AUDIO_HEAD: i32 = 2;
    const N_AUDIO_LAYER: i32 = 2;
    const N_TEXT_CTX: i32 = 32;
    const N_TEXT_STATE: i32 = 16;
    const N_TEXT_HEAD: i32 = 2;
    const N_TEXT_LAYER: i32 = 1;
    const N_MELS: i32 = 16;
    const N_FFT_BINS: i32 = 201;
    const FILE_VOCAB: usize = 64;

    let n_state = N_AUDIO_STATE as usize;
    let n_mels = N_MELS as usize;
    let n_audio_ctx = N_AUDIO_CTX as usize;
    let n_text_ctx = N_TEXT_CTX as usize;
    let n_vocab = N_VOCAB as usize;
    let mlp_hidden = 4 * n_state;
    let conv_k = 3usize;

    fn det_val(index: usize, salt: u64, scale: f32) -> f32 {
        let mixed = (index as u64)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(salt.wrapping_mul(40_503))
            % 1009;
        (((mixed as f32) / 1009.0) - 0.5) * scale
    }

    fn push_tensor(
        out: &mut Vec<u8>,
        name: &str,
        logical_shape: &[usize],
        salt: u64,
        scale: f32,
        bias_offset: f32,
    ) {
        out.extend_from_slice(&(logical_shape.len() as i32).to_le_bytes());
        out.extend_from_slice(&(name.len() as i32).to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes()); // f32
        for &d in logical_shape.iter().rev() {
            out.extend_from_slice(&(d as i32).to_le_bytes());
        }
        out.extend_from_slice(name.as_bytes());
        let n_elements: usize = logical_shape.iter().product();
        for i in 0..n_elements {
            let v = bias_offset + det_val(i, salt, scale);
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    let mut b = Vec::with_capacity(4 * 1024 * 1024);
    b.extend_from_slice(&GGML_MAGIC.to_le_bytes());
    for v in [
        N_VOCAB,
        N_AUDIO_CTX,
        N_AUDIO_STATE,
        N_AUDIO_HEAD,
        N_AUDIO_LAYER,
        N_TEXT_CTX,
        N_TEXT_STATE,
        N_TEXT_HEAD,
        N_TEXT_LAYER,
        N_MELS,
        0, // ftype = f32
    ] {
        b.extend_from_slice(&v.to_le_bytes());
    }

    // Triangular mel filterbank spanning 201 FFT bins across 16 mel bands.
    b.extend_from_slice(&N_MELS.to_le_bytes());
    b.extend_from_slice(&N_FFT_BINS.to_le_bytes());
    let bins = N_FFT_BINS as usize;
    for mel_idx in 0..n_mels {
        let center = ((mel_idx + 1) * (bins - 2)) / (n_mels + 1);
        let half_width = (bins / (n_mels + 1)).max(3);
        for bin in 0..bins {
            let dist = bin.abs_diff(center);
            let weight = if dist < half_width {
                1.0 - (dist as f32) / (half_width as f32)
            } else {
                0.0
            };
            b.extend_from_slice(&weight.to_le_bytes());
        }
    }

    // Printable word-like ASCII vocabulary tokens for readable deterministic decodes.
    b.extend_from_slice(&(FILE_VOCAB as i32).to_le_bytes());
    for i in 0..FILE_VOCAB {
        let tok = format!(" w{i:02}");
        b.extend_from_slice(&(tok.len() as u32).to_le_bytes());
        b.extend_from_slice(tok.as_bytes());
    }

    // Encoder tensors.
    push_tensor(
        &mut b,
        "encoder.conv1.weight",
        &[n_state, n_mels, conv_k],
        11,
        0.25,
        0.0,
    );
    push_tensor(&mut b, "encoder.conv1.bias", &[n_state], 13, 0.05, 0.0);
    push_tensor(
        &mut b,
        "encoder.conv2.weight",
        &[n_state, n_state, conv_k],
        17,
        0.25,
        0.0,
    );
    push_tensor(&mut b, "encoder.conv2.bias", &[n_state], 19, 0.05, 0.0);
    push_tensor(
        &mut b,
        "encoder.positional_embedding",
        &[n_audio_ctx, n_state],
        23,
        0.15,
        0.0,
    );
    for i in 0..(N_AUDIO_LAYER as usize) {
        let s = 100 + (i as u64) * 31;
        let p = |k: &str| format!("encoder.blocks.{i}.{k}");
        push_tensor(&mut b, &p("attn_ln.weight"), &[n_state], s + 1, 0.1, 1.0);
        push_tensor(&mut b, &p("attn_ln.bias"), &[n_state], s + 2, 0.05, 0.0);
        push_tensor(
            &mut b,
            &p("attn.query.weight"),
            &[n_state, n_state],
            s + 3,
            0.2,
            0.0,
        );
        push_tensor(&mut b, &p("attn.query.bias"), &[n_state], s + 4, 0.05, 0.0);
        push_tensor(
            &mut b,
            &p("attn.key.weight"),
            &[n_state, n_state],
            s + 5,
            0.2,
            0.0,
        );
        push_tensor(
            &mut b,
            &p("attn.value.weight"),
            &[n_state, n_state],
            s + 6,
            0.2,
            0.0,
        );
        push_tensor(&mut b, &p("attn.value.bias"), &[n_state], s + 7, 0.05, 0.0);
        push_tensor(
            &mut b,
            &p("attn.out.weight"),
            &[n_state, n_state],
            s + 8,
            0.2,
            0.0,
        );
        push_tensor(&mut b, &p("attn.out.bias"), &[n_state], s + 9, 0.05, 0.0);
        push_tensor(&mut b, &p("mlp_ln.weight"), &[n_state], s + 10, 0.1, 1.0);
        push_tensor(&mut b, &p("mlp_ln.bias"), &[n_state], s + 11, 0.05, 0.0);
        push_tensor(
            &mut b,
            &p("mlp.0.weight"),
            &[mlp_hidden, n_state],
            s + 12,
            0.2,
            0.0,
        );
        push_tensor(&mut b, &p("mlp.0.bias"), &[mlp_hidden], s + 13, 0.05, 0.0);
        push_tensor(
            &mut b,
            &p("mlp.2.weight"),
            &[n_state, mlp_hidden],
            s + 14,
            0.2,
            0.0,
        );
        push_tensor(&mut b, &p("mlp.2.bias"), &[n_state], s + 15, 0.05, 0.0);
    }
    push_tensor(&mut b, "encoder.ln_post.weight", &[n_state], 401, 0.1, 1.0);
    push_tensor(&mut b, "encoder.ln_post.bias", &[n_state], 403, 0.05, 0.0);

    // Decoder tensors.
    push_tensor(
        &mut b,
        "decoder.token_embedding.weight",
        &[n_vocab, n_state],
        501,
        0.2,
        0.0,
    );
    push_tensor(
        &mut b,
        "decoder.positional_embedding",
        &[n_text_ctx, n_state],
        503,
        0.1,
        0.0,
    );
    push_tensor(&mut b, "decoder.ln.weight", &[n_state], 509, 0.1, 1.0);
    push_tensor(&mut b, "decoder.ln.bias", &[n_state], 511, 0.05, 0.0);
    for i in 0..(N_TEXT_LAYER as usize) {
        let s = 600 + (i as u64) * 37;
        let p = |k: &str| format!("decoder.blocks.{i}.{k}");
        push_tensor(&mut b, &p("attn_ln.weight"), &[n_state], s + 1, 0.1, 1.0);
        push_tensor(&mut b, &p("attn_ln.bias"), &[n_state], s + 2, 0.05, 0.0);
        push_tensor(
            &mut b,
            &p("attn.query.weight"),
            &[n_state, n_state],
            s + 3,
            0.2,
            0.0,
        );
        push_tensor(&mut b, &p("attn.query.bias"), &[n_state], s + 4, 0.05, 0.0);
        push_tensor(
            &mut b,
            &p("attn.key.weight"),
            &[n_state, n_state],
            s + 5,
            0.2,
            0.0,
        );
        push_tensor(
            &mut b,
            &p("attn.value.weight"),
            &[n_state, n_state],
            s + 6,
            0.2,
            0.0,
        );
        push_tensor(&mut b, &p("attn.value.bias"), &[n_state], s + 7, 0.05, 0.0);
        push_tensor(
            &mut b,
            &p("attn.out.weight"),
            &[n_state, n_state],
            s + 8,
            0.2,
            0.0,
        );
        push_tensor(&mut b, &p("attn.out.bias"), &[n_state], s + 9, 0.05, 0.0);
        push_tensor(
            &mut b,
            &p("cross_attn_ln.weight"),
            &[n_state],
            s + 10,
            0.1,
            1.0,
        );
        push_tensor(
            &mut b,
            &p("cross_attn_ln.bias"),
            &[n_state],
            s + 11,
            0.05,
            0.0,
        );
        push_tensor(
            &mut b,
            &p("cross_attn.query.weight"),
            &[n_state, n_state],
            s + 12,
            0.2,
            0.0,
        );
        push_tensor(
            &mut b,
            &p("cross_attn.query.bias"),
            &[n_state],
            s + 13,
            0.05,
            0.0,
        );
        push_tensor(
            &mut b,
            &p("cross_attn.key.weight"),
            &[n_state, n_state],
            s + 14,
            0.2,
            0.0,
        );
        push_tensor(
            &mut b,
            &p("cross_attn.value.weight"),
            &[n_state, n_state],
            s + 15,
            0.2,
            0.0,
        );
        push_tensor(
            &mut b,
            &p("cross_attn.value.bias"),
            &[n_state],
            s + 16,
            0.05,
            0.0,
        );
        push_tensor(
            &mut b,
            &p("cross_attn.out.weight"),
            &[n_state, n_state],
            s + 17,
            0.2,
            0.0,
        );
        push_tensor(
            &mut b,
            &p("cross_attn.out.bias"),
            &[n_state],
            s + 18,
            0.05,
            0.0,
        );
        push_tensor(&mut b, &p("mlp_ln.weight"), &[n_state], s + 19, 0.1, 1.0);
        push_tensor(&mut b, &p("mlp_ln.bias"), &[n_state], s + 20, 0.05, 0.0);
        push_tensor(
            &mut b,
            &p("mlp.0.weight"),
            &[mlp_hidden, n_state],
            s + 21,
            0.2,
            0.0,
        );
        push_tensor(&mut b, &p("mlp.0.bias"), &[mlp_hidden], s + 22, 0.05, 0.0);
        push_tensor(
            &mut b,
            &p("mlp.2.weight"),
            &[n_state, mlp_hidden],
            s + 23,
            0.2,
            0.0,
        );
        push_tensor(&mut b, &p("mlp.2.bias"), &[n_state], s + 24, 0.05, 0.0);
    }

    b
}

/// Canonical audio prepared using the host's named preprocessing recipe.
pub struct CanonicalAudio<'a> {
    pub samples: &'a [f32],
    pub sample_rate_hz: u32,
    pub preprocessing_revision: &'a str,
}

/// Completed output bound to a model generation and exact f32 sample bits
/// (little-endian SHA-256, preserving signed zero).
pub struct AdmittedTranscript {
    pub identity: ModelStoreIdentity,
    pub frontend_revision: &'static str,
    pub sample_sha256: [u8; 32],
    pub sample_count: usize,
    pub output: DecodeOutput,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn bytes() -> Arc<[u8]> {
        Arc::from(crate::native_engine::tests::synthetic_model_bytes())
    }

    fn identity(bytes: &[u8]) -> ModelStoreIdentity {
        ModelStoreIdentity {
            store_id: "test-store".to_owned(),
            model_id: "synthetic-whisper".to_owned(),
            sharing_authority: "test-tenant".to_owned(),
            generation: 7,
            sha256: Sha256::digest(bytes).into(),
            preprocessing_revision: "test-resampler-v1".to_owned(),
        }
    }

    fn limits(bytes: &[u8]) -> ModelAdmissionLimits {
        ModelAdmissionLimits {
            max_source_bytes: bytes.len() * 2,
            max_resident_bytes: 128 * 1024 * 1024,
            max_workers: 1,
            max_read_bytes: 4096,
            source_charge_policy: SourceChargePolicy::SharedAllocation,
        }
    }

    fn grant(bytes: &[u8]) -> Arc<ModelAdmission> {
        ModelAdmission::new(identity(bytes), limits(bytes)).expect("admission")
    }

    fn audio(samples: &[f32]) -> CanonicalAudio<'_> {
        CanonicalAudio {
            samples,
            sample_rate_hz: 16_000,
            preprocessing_revision: "test-resampler-v1",
        }
    }

    fn error<T>(result: FwResult<T>) -> FwError {
        match result {
            Ok(_) => panic!("operation unexpectedly succeeded"),
            Err(error) => error,
        }
    }

    #[test]
    fn authenticated_model_clones_hold_charges_until_last_owner_drops() {
        let bytes = bytes();
        let grant = grant(&bytes);
        let model = AdmittedModel::load(Arc::clone(&bytes), Arc::clone(&grant), || Ok(()))
            .expect("load native weights from immutable source");
        assert_eq!(model.hparams().n_vocab, 51_864);
        assert_eq!(model.identity(), grant.identity());
        let memory = model.resident_memory();
        assert!(memory.weight_bytes > bytes.len() / 2);
        assert!(memory.frontend_bytes > 0);
        assert!(memory.tokenizer_bytes > 0);
        let snapshot = grant.snapshot();
        assert_eq!(snapshot.source_bytes, bytes.len());
        assert_eq!(
            Arc::weak_count(&bytes),
            1,
            "registration prevents address reuse"
        );
        assert_eq!(snapshot.resident_bytes, memory.total_bytes());
        assert_eq!(snapshot.loaded_models, 1);
        assert_eq!(snapshot.active_workers, 0);
        let clone = model.clone();
        assert_eq!(grant.snapshot(), snapshot, "cloning must not double-charge");
        grant.revoke();
        assert!(!grant.wait_for_quiescence(Duration::ZERO));
        assert!(matches!(
            clone.transcribe(audio(&[0.0; 800]), &DecodeParams::default(), &|| Ok(())),
            Err(FwError::Cancelled(_))
        ));
        drop(model);
        assert_eq!(grant.snapshot().loaded_models, 1);
        drop(clone);
        assert!(grant.wait_for_quiescence(Duration::ZERO));
        assert_eq!(Arc::strong_count(&bytes), 1);
        assert_eq!(
            Arc::weak_count(&bytes),
            0,
            "last registration releases its weak owner"
        );
    }

    #[test]
    fn digest_and_truncation_fail_without_retaining_a_model_or_source() {
        let bytes = bytes();
        let mut wrong = identity(&bytes);
        wrong.sha256[0] ^= 1;
        let grant = ModelAdmission::new(wrong, limits(&bytes)).expect("grant");
        let failure = error(AdmittedModel::load(
            Arc::clone(&bytes),
            Arc::clone(&grant),
            || Ok(()),
        ));
        assert!(failure.to_string().contains("digest_mismatch"), "{failure}");
        assert!(grant.snapshot().is_quiescent());
        assert_eq!(Arc::strong_count(&bytes), 1);
        // A correct digest for truncated data must still fail GGML validation.
        let truncated: Arc<[u8]> = Arc::from(&bytes[..bytes.len() - 3]);
        let grant = super::tests::grant(&truncated);
        assert!(AdmittedModel::load(truncated, Arc::clone(&grant), || Ok(())).is_err());
        assert!(grant.snapshot().is_quiescent());
    }

    #[test]
    fn denied_budgets_release_every_charge() {
        let bytes = bytes();
        let mut small = limits(&bytes);
        small.max_source_bytes = bytes.len() - 1;
        let grant = ModelAdmission::new(identity(&bytes), small).expect("grant");
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        let failure = error(AdmittedModel::load(
            Arc::clone(&bytes),
            Arc::clone(&grant),
            move || {
                observed.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        ));
        assert!(failure.to_string().contains("source_budget"));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "denial precedes source access"
        );
        assert!(grant.snapshot().is_quiescent());
        small.max_source_bytes = bytes.len();
        small.max_resident_bytes = 1;
        let grant = ModelAdmission::new(identity(&bytes), small).expect("grant");
        let failure = error(AdmittedModel::load(
            Arc::clone(&bytes),
            Arc::clone(&grant),
            || Ok(()),
        ));
        assert!(failure.to_string().contains("resident_budget"), "{failure}");
        assert!(grant.snapshot().is_quiescent());
        assert_eq!(Arc::strong_count(&bytes), 1);
    }

    #[test]
    fn overlap_policy_distinguishes_allocation_sharing_from_equal_bytes() {
        let bytes = bytes();
        for policy in [
            SourceChargePolicy::PerLoad,
            SourceChargePolicy::SharedAllocation,
        ] {
            let mut limit = limits(&bytes);
            limit.max_source_bytes = bytes.len();
            limit.source_charge_policy = policy;
            let grant = ModelAdmission::new(identity(&bytes), limit).expect("grant");
            let first = AdmittedModel::load(Arc::clone(&bytes), Arc::clone(&grant), || Ok(()))
                .expect("first load");
            let second = AdmittedModel::load(Arc::clone(&bytes), Arc::clone(&grant), || Ok(()));
            if policy == SourceChargePolicy::SharedAllocation {
                let second = second.expect("same allocation shares source charge");
                assert_eq!(grant.snapshot().loaded_models, 2);
                assert_eq!(grant.snapshot().source_bytes, bytes.len());
                let distinct: Arc<[u8]> = Arc::from(bytes.as_ref());
                let failure = error(AdmittedModel::load(distinct, Arc::clone(&grant), || Ok(())));
                assert!(failure.to_string().contains("source_budget"));
                drop(first);
                assert_eq!(grant.snapshot().source_bytes, bytes.len());
                drop(second);
            } else {
                assert!(error(second).to_string().contains("source_budget"));
                drop(first);
            }
            assert!(grant.snapshot().is_quiescent());
        }
    }

    #[test]
    fn revocation_and_deadlines_remain_typed_during_loading() {
        let bytes = bytes();
        let grant = grant(&bytes);
        grant.revoke();
        assert!(matches!(
            AdmittedModel::load(Arc::clone(&bytes), Arc::clone(&grant), || panic!(
                "denied callback"
            )),
            Err(FwError::Cancelled(_))
        ));
        assert!(grant.snapshot().is_quiescent());
        let grant = super::tests::grant(&bytes);
        let revoke = Arc::clone(&grant);
        let calls = AtomicUsize::new(0);
        let result = AdmittedModel::load(Arc::clone(&bytes), Arc::clone(&grant), move || {
            if calls.fetch_add(1, Ordering::SeqCst) == 3 {
                revoke.revoke();
            }
            Ok(())
        });
        assert!(matches!(result, Err(FwError::Cancelled(_))));
        assert!(grant.snapshot().is_quiescent());
        let grant = super::tests::grant(&bytes);
        let result = AdmittedModel::load(Arc::clone(&bytes), Arc::clone(&grant), || {
            if super::super::current_compute_device_policy() == ComputeDevicePolicy::CpuOnly {
                Err(FwError::StageTimeout {
                    stage: "admitted_load".to_owned(),
                    budget_ms: 1,
                })
            } else {
                Ok(())
            }
        });
        assert!(matches!(result, Err(FwError::StageTimeout { .. })));
        assert!(grant.snapshot().is_quiescent());
        assert_eq!(Arc::strong_count(&bytes), 1);
    }

    #[test]
    fn preprocessing_and_authority_bind_independent_model_handles() {
        let bytes = bytes();
        let a = grant(&bytes);
        let mut identity_b = identity(&bytes);
        identity_b.sharing_authority = "different-tenant".to_owned();
        identity_b.preprocessing_revision = "test-resampler-v2".to_owned();
        let b = ModelAdmission::new(identity_b, limits(&bytes)).expect("second grant");
        let first =
            AdmittedModel::load(Arc::clone(&bytes), Arc::clone(&a), || Ok(())).expect("first");
        let second = AdmittedModel::load(bytes, Arc::clone(&b), || Ok(())).expect("second");
        assert!(!Arc::ptr_eq(&first.inner, &second.inner));
        let mismatch =
            error(second.transcribe(audio(&[0.0; 800]), &DecodeParams::default(), &|| Ok(())));
        assert!(mismatch.to_string().contains("preprocessing_mismatch"));
        a.revoke();
        assert!(!b.snapshot().revoked);
        drop(first);
        assert!(a.snapshot().is_quiescent());
        assert!(!b.snapshot().is_quiescent());
    }

    #[test]
    fn silent_inference_binds_sample_bits_and_checks_cancellation_before_success() {
        let bytes = bytes();
        let grant = grant(&bytes);
        let model = AdmittedModel::load(bytes, Arc::clone(&grant), || Ok(())).expect("load");
        let params = DecodeParams::default();
        let samples = [0.0; 800];
        let result = model
            .transcribe(audio(&samples), &params, &|| Ok(()))
            .expect("silence");
        assert!(result.output.segments.is_empty(), "zero PCM has no speech");
        assert_eq!(result.identity, *model.identity());
        assert_eq!(result.frontend_revision, FRONTEND_REVISION);
        assert_eq!(result.sample_count, samples.len());
        let expected: [u8; 32] = Sha256::digest([0_u8; 3200]).into();
        assert_eq!(result.sample_sha256, expected);
        let mut changed = samples;
        changed[0] = -0.0;
        let other = model
            .transcribe(audio(&changed), &params, &|| Ok(()))
            .expect("signed zero");
        assert_ne!(result.sample_sha256, other.sample_sha256);

        let entered_cpu = AtomicBool::new(false);
        let result = model.transcribe(audio(&samples), &params, &|| {
            if super::super::current_compute_device_policy() == ComputeDevicePolicy::CpuOnly {
                entered_cpu.store(true, Ordering::SeqCst);
            } else if entered_cpu.load(Ordering::SeqCst) {
                return Err(FwError::Cancelled("cancel after decode".to_owned()));
            }
            Ok(())
        });
        assert!(matches!(result, Err(FwError::Cancelled(_))));
        assert_eq!(grant.snapshot().active_operations, 0);
        assert_eq!(grant.snapshot().active_workers, 0);
    }

    #[test]
    #[ignore = "requires the pinned tiny.en artifact in FW_MODEL_STORE_TINY_EN"]
    fn real_tiny_en_admission_matches_private_native_decode_across_worker_grants() {
        let path = std::path::PathBuf::from(
            std::env::var_os("FW_MODEL_STORE_TINY_EN")
                .expect("set FW_MODEL_STORE_TINY_EN to the pinned ggml-tiny.en.bin"),
        );
        let source: Arc<[u8]> = std::fs::read(&path).expect("read admitted artifact").into();
        let digest = Sha256::digest(&source)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(
            digest, "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f",
            "the parity fixture must use the independently pinned model"
        );
        let samples =
            decode::read_wav_16k_mono(include_bytes!("../../tests/fixtures/native/jfk_cut8.bin"))
                .expect("read the checked-in speech fixture");
        assert_eq!(samples.len(), 128_000, "eight seconds of real speech");
        let params = DecodeParams {
            n_threads: 1,
            timestamps: true,
            no_gpu: true,
            bypass_transcript_cache: true,
            suppress_global_segment_hook: true,
            ..DecodeParams::default()
        };
        // Drop the ordinary model before loading the admitted model, keeping
        // the comparison's peak ownership to one set of inference weights.
        let ordinary = super::super::with_compute_policy(1, ComputeDevicePolicy::CpuOnly, || {
            let loaded = LoadedModel::from_ggml(GgmlModel::load(&path)?)?;
            decode::transcribe_samples(&loaded, &samples, &params, &|| Ok(()))
        })
        .expect("ordinary CPU pool")
        .expect("ordinary native transcription");
        assert!(!ordinary.segments.is_empty(), "speech must produce text");
        assert!(ordinary.work.encoder_calls > 0);
        let expected = serde_json::to_value(&ordinary.segments).expect("ordinary segments");
        let omissions = |output: &DecodeOutput| {
            output
                .dropped_windows
                .iter()
                .map(|window| {
                    (
                        window.start_sec.to_bits(),
                        window.end_sec.to_bits(),
                        window.reason.to_owned(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let mut limit = limits(&source);
        limit.max_source_bytes = source.len();
        limit.max_resident_bytes = 512 * 1024 * 1024;
        limit.max_workers = 4;
        limit.max_read_bytes = 64 * 1024;
        let grant = ModelAdmission::new(identity(&source), limit).expect("real model grant");
        let model = AdmittedModel::load(source, Arc::clone(&grant), || Ok(()))
            .expect("authenticated native weights");
        // The repeated width also verifies warm inference really executes;
        // returning a cached transcript must not satisfy this comparison.
        for workers in [1, 2, 4, 1] {
            let request = DecodeParams {
                n_threads: workers,
                ..params.clone()
            };
            let actual = model
                .transcribe(audio(&samples), &request, &|| Ok(()))
                .expect("admitted real speech");
            assert!(actual.output.work.encoder_calls > 0);
            assert_eq!(actual.output.language, ordinary.language);
            assert_eq!(
                serde_json::to_value(&actual.output.segments).expect("admitted segments"),
                expected,
                "requested worker grant {workers} must preserve exact segments"
            );
            assert_eq!(omissions(&actual.output), omissions(&ordinary));
            assert_eq!(actual.output.speaker_turns_ms, ordinary.speaker_turns_ms);
            assert_eq!(grant.snapshot().active_workers, 0);
        }
        grant.revoke();
        drop(model);
        assert!(grant.wait_for_quiescence(Duration::from_secs(1)));
    }

    #[test]
    fn worker_grants_bound_nested_pools_and_exclude_competing_operations() {
        let bytes = bytes();
        for workers in 1..=8 {
            let mut limit = limits(&bytes);
            limit.max_workers = workers;
            let grant = ModelAdmission::new(identity(&bytes), limit).expect("grant");
            let operation = grant.begin(workers).expect("reserve workers");
            let available = limit.max_workers - operation.workers;
            if available == 0 {
                assert!(
                    grant.begin(workers).is_err(),
                    "competing request exceeds grant"
                );
            }
            super::super::with_compute_threads(8, || {
                operation.run(|| {
                    assert_eq!(rayon::current_num_threads(), operation.workers);
                    assert_eq!(
                        super::super::current_compute_device_policy(),
                        ComputeDevicePolicy::CpuOnly
                    );
                    Ok(())
                })
            })
            .expect("outer pool")
            .expect("admitted nested pool");
            drop(operation);
            assert!(grant.snapshot().is_quiescent());
        }
    }

    #[test]
    fn invalid_limits_identity_audio_and_overflow_fail_closed() {
        let bytes = bytes();
        let mut empty = identity(&bytes);
        empty.sharing_authority.clear();
        assert!(ModelAdmission::new(empty, limits(&bytes)).is_err());
        let mut limit = limits(&bytes);
        limit.max_workers = 0;
        assert!(ModelAdmission::new(identity(&bytes), limit).is_err());
        assert!(checked_charge(usize::MAX, 1, usize::MAX, "test").is_err());
        let model =
            AdmittedModel::load(Arc::clone(&bytes), grant(&bytes), || Ok(())).expect("load");
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                model.transcribe(audio(&[value]), &DecodeParams::default(), &|| Ok(())),
                Err(FwError::InvalidRequest(_))
            ));
        }
        let wrong_rate = CanonicalAudio {
            sample_rate_hz: 48_000,
            ..audio(&[0.0; 800])
        };
        assert!(
            error(model.transcribe(wrong_rate, &DecodeParams::default(), &|| Ok(())))
                .to_string()
                .contains("preprocessing_mismatch")
        );
    }
}
