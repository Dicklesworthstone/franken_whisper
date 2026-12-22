#![cfg_attr(feature = "nightly-simd", feature(portable_simd))]

//! fw-ios — the C ABI the FrankenWhisper iPhone app links against (bd-n6wl).
//!
//! One code path: the modules below are the parent crate's OWN sources,
//! mounted by `#[path]` — not copies — exactly like `fw-wasm/`. The design
//! rules are inherited from franken_ocr's `focr-ios` and frankentts'
//! `ftts-ffi`:
//!
//! * **Errors are values, never panics.** Every fallible edge returns a
//!   status or NULL and leaves a human-readable reason in the calling
//!   thread's error slot. The release profile is `panic = "abort"`, so an
//!   escaping panic would kill the app; every entry point catches unwinds
//!   anyway so debug builds stay sound.
//! * **This crate adds zero numerics.** It stages PCM, calls the same
//!   `transcribe_samples` / `SortformerSession::diarize` /
//!   projection-fusion entry points the CLI and the browser call, and
//!   serializes the result. There is exactly one inference implementation.
//! * **No environment reads at this boundary.** Session-wide engine levers
//!   (`FW_*`) are set by the app via `setenv` before the first engine call,
//!   mirroring the CLI's `OnceLock` contract; nothing here mutates env.
//! * **The whisper model loads from a PATH, not from bytes**, so the app can
//!   enable `FW_STREAM_LOAD` and hold per-tensor pread buffers instead of a
//!   resident 874 MB blob during load.
//!
//! Ownership and threading are specified in `include/fw_ios.h`, which is the
//! document the Swift side actually reads. Keep the two in lockstep.

// The parent crate's error module, verbatim (thiserror + std only).
#[path = "../../src/error.rs"]
pub mod error;

// The same minimal shims fw-wasm uses (mounted from there, not copied): the
// canonical `model` / `model_distribution` modules drag clap/uuid/fs
// machinery an app bundle can never use.
#[path = "../../fw-wasm/src/model.rs"]
pub mod model;
#[path = "../../fw-wasm/src/model_distribution.rs"]
pub mod model_distribution;

#[path = "../../src/simd.rs"]
mod simd;

// The engine itself: the exact sources the native binary ships.
#[path = "../../src/native_engine/mod.rs"]
pub mod native_engine;
// The same AlignAtt commit/preview decision used by `fw robot listen`.
#[path = "../../src/live_policy.rs"]
pub mod live_policy;

// The diarization stack, same deal — the parent's OWN sources.
#[path = "../../src/diarization_projection.rs"]
pub mod diarization_projection;
#[path = "../../src/sortformer_conformance.rs"]
pub mod sortformer_conformance;
#[path = "../../src/sortformer_inference.rs"]
pub mod sortformer_inference;

// bytes → 16 kHz mono f32 (symphonia; compiled for wasm32 and iOS only —
// its module-level cfg lives in the mounted file).
#[path = "../../fw-wasm/src/audio_decode.rs"]
pub mod audio_decode;

// The neural denoise stage, the parent's own module (FastEnhancer-S via
// ftts-kernels; length-preserving 16 kHz in/out).
#[path = "../../src/denoise.rs"]
pub mod denoise;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use crate::error::{FwError, FwResult};
use crate::native_engine::decode::{self, AudioCtxPolicy, DecodeParams, LoadedModel};
use crate::native_engine::ggml::GgmlModel;
use crate::sortformer_inference::{SortformerPcm, SortformerSession};

// ── Exit codes (documented in fw_ios.h; keep the two in lockstep) ──────────

const EXIT_OK: i32 = 0;
const EXIT_GENERIC: i32 = 1;
const EXIT_USAGE: i32 = 2;
const EXIT_MODEL_IO: i32 = 3;
const EXIT_INPUT_DECODE: i32 = 4;
const EXIT_UNSUPPORTED: i32 = 5;
const EXIT_CANCELLED: i32 = 6;

fn code_for(err: &FwError) -> i32 {
    match err {
        FwError::Cancelled(_) => EXIT_CANCELLED,
        FwError::Unsupported(_) => EXIT_UNSUPPORTED,
        FwError::InvalidRequest(_) => EXIT_INPUT_DECODE,
        FwError::Io(_) => EXIT_MODEL_IO,
        _ => EXIT_GENERIC,
    }
}

// ── Error slot ─────────────────────────────────────────────────────────────

thread_local! {
    /// The calling thread's last error. Thread-local so two threads reporting
    /// failures cannot overwrite each other's message, and so no lock is
    /// taken on the error path.
    static LAST_ERROR: RefCell<CString> =
        RefCell::new(CString::new("").expect("empty string has no interior NUL"));
}

fn set_error(message: impl Into<String>) {
    let message = message.into();
    // A NUL inside the message would truncate it silently at the boundary;
    // replace rather than drop the diagnostic entirely.
    let sanitized = message.replace('\0', "?");
    let value = CString::new(sanitized)
        .unwrap_or_else(|_| CString::new("error message contained a NUL").expect("literal"));
    LAST_ERROR.with(|slot| {
        if let Ok(mut slot) = slot.try_borrow_mut() {
            *slot = value;
        }
    });
}

fn clear_error() {
    LAST_ERROR.with(|slot| {
        if let Ok(mut slot) = slot.try_borrow_mut() {
            *slot = CString::new("").expect("literal");
        }
    });
}

/// Record `err` (with the failing stage's name) and return its stable exit
/// code, so the Swift side can branch on "cancelled" vs "bad audio" without
/// string matching.
fn fail(stage: &str, err: &FwError) -> i32 {
    set_error(format!("{stage}: {err}"));
    code_for(err)
}

/// Run `body`, converting an unwind into a recorded error plus `fallback`.
fn guarded<T>(fallback: T, body: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(value) => value,
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic payload".to_string());
            set_error(format!("internal panic: {message}"));
            fallback
        }
    }
}

// ── Pointer helpers (the audited island) ───────────────────────────────────
//
// Everything that dereferences a caller-supplied pointer goes through here,
// so the `unsafe` surface is a handful of small functions with one SAFETY
// note each rather than a scattering across every entry point.
#[allow(unsafe_code)]
mod ptr_island {
    use super::{CStr, c_char};

    /// Borrow a caller-supplied NUL-terminated UTF-8 string.
    ///
    /// # Safety
    /// `s` must be NULL or a valid pointer to a NUL-terminated string that
    /// stays alive and unmodified for the duration of the call.
    pub(super) unsafe fn opt_str<'a>(s: *const c_char) -> Option<&'a str> {
        if s.is_null() {
            return None;
        }
        // SAFETY: non-null by the check above; the caller's contract
        // (documented in fw_ios.h) guarantees NUL termination and validity.
        unsafe { CStr::from_ptr(s) }.to_str().ok()
    }

    /// Borrow a caller-supplied byte buffer.
    ///
    /// # Safety
    /// `ptr` must be NULL, or point to `len` initialized bytes that stay
    /// alive and unmodified for the duration of the call. A zero `len`
    /// yields an empty slice without dereferencing `ptr`.
    pub(super) unsafe fn opt_bytes<'a>(ptr: *const u8, len: usize) -> Option<&'a [u8]> {
        if ptr.is_null() {
            return None;
        }
        if len == 0 {
            return Some(&[]);
        }
        // SAFETY: non-null and len > 0 by the checks above; the caller's
        // contract guarantees `len` initialized bytes valid for the call.
        Some(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    /// Borrow a caller-supplied f32 buffer.
    ///
    /// # Safety
    /// Same contract as [`opt_bytes`], element type `f32`.
    pub(super) unsafe fn opt_f32s<'a>(ptr: *const f32, len: usize) -> Option<&'a [f32]> {
        if ptr.is_null() {
            return None;
        }
        if len == 0 {
            return Some(&[]);
        }
        // SAFETY: non-null and len > 0 by the checks above; the caller's
        // contract guarantees `len` initialized floats valid for the call.
        Some(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    /// Write `value` through a caller-supplied out-parameter, if non-NULL.
    ///
    /// # Safety
    /// `out` must be NULL or a valid, aligned, writable pointer to a `T`.
    pub(super) unsafe fn write_out<T>(out: *mut T, value: T) -> bool {
        if out.is_null() {
            return false;
        }
        // SAFETY: non-null by the check above; the caller's contract
        // guarantees it is aligned and writable.
        unsafe { out.write(value) };
        true
    }
}

/// Move a Rust `String` across the boundary as a caller-owned `char *`.
/// Returns NULL (and records an error) if the string contains a NUL.
fn into_owned_c_string(value: String) -> *mut c_char {
    match CString::new(value) {
        Ok(c) => c.into_raw(),
        Err(_) => {
            set_error("result contained an interior NUL and could not be returned");
            std::ptr::null_mut()
        }
    }
}

/// Hand a JSON result back through `out_json`, reclaiming it if the slot is
/// NULL (nobody would free it otherwise).
#[allow(unsafe_code)]
fn deliver_json(entry: &str, json: String, out_json: *mut *mut c_char) -> i32 {
    let ptr = into_owned_c_string(json);
    if ptr.is_null() {
        return EXIT_GENERIC;
    }
    // SAFETY: `out_json` is the caller's out-parameter, documented as NULL or
    // a valid writable `char *` slot.
    if !unsafe { ptr_island::write_out(out_json, ptr) } {
        // SAFETY: `ptr` is the CString we just produced above.
        drop(unsafe { CString::from_raw(ptr) });
        set_error(format!("{entry}: out_json was NULL"));
        return EXIT_USAGE;
    }
    EXIT_OK
}

// ── Cancellation ───────────────────────────────────────────────────────────

static CANCEL: AtomicBool = AtomicBool::new(false);

fn checkpoint() -> FwResult<()> {
    if CANCEL.load(Ordering::Relaxed) {
        Err(FwError::Cancelled("cancelled by host".to_string()))
    } else {
        Ok(())
    }
}

/// See `fw_ios.h`.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub extern "C" fn fw_request_cancel() {
    CANCEL.store(true, Ordering::Relaxed);
}

/// See `fw_ios.h`.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub extern "C" fn fw_reset_cancel() {
    CANCEL.store(false, Ordering::Relaxed);
}

/// A cancellation token dedicated to one live decode or its cold model load.
pub struct FwLiveCancellation(AtomicBool);

impl FwLiveCancellation {
    fn check(&self) -> FwResult<()> {
        if self.0.load(Ordering::Relaxed) {
            Err(FwError::Cancelled(
                "live operation cancelled by host".into(),
            ))
        } else {
            Ok(())
        }
    }
}

#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub extern "C" fn fw_live_cancel_create() -> *mut FwLiveCancellation {
    Box::into_raw(Box::new(FwLiveCancellation(AtomicBool::new(false))))
}

/// # Safety
/// A non-NULL token must remain allocated throughout this call. Concurrent
/// requests and reads on the same token are safe.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_live_cancel_request(token: *const FwLiveCancellation) {
    // SAFETY: guaranteed by the caller; only atomic operations access the flag.
    if let Some(token) = unsafe { token.as_ref() } {
        token.0.store(true, Ordering::Relaxed);
    }
}

/// # Safety
/// A non-NULL token must remain allocated throughout this call.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_live_cancel_requested(token: *const FwLiveCancellation) -> bool {
    // SAFETY: the caller owns the token's lifetime.
    unsafe { token.as_ref() }.is_some_and(|token| token.0.load(Ordering::Relaxed))
}

/// # Safety
/// A non-NULL token must come from fw_live_cancel_create, be released once,
/// and have no calls still using it.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_live_cancel_free(token: *mut FwLiveCancellation) {
    if !token.is_null() {
        // SAFETY: the caller gives the unique allocation back after its last use.
        drop(unsafe { Box::from_raw(token) });
    }
}

// ── Diagnostics ────────────────────────────────────────────────────────────

/// See `fw_ios.h`.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub extern "C" fn fw_last_error_message() -> *const c_char {
    // Returning a pointer into thread-local storage is sound for the
    // documented lifetime ("valid until the next call that replaces it on
    // this thread"): the CString is owned by this thread's slot and is only
    // replaced by another call on this same thread.
    LAST_ERROR.with(|slot| match slot.try_borrow() {
        Ok(slot) => slot.as_ptr(),
        Err(_) => c"".as_ptr(),
    })
}

/// See `fw_ios.h`.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub extern "C" fn fw_version() -> *const c_char {
    static VERSION: OnceLock<CString> = OnceLock::new();
    VERSION
        .get_or_init(|| CString::new(env!("CARGO_PKG_VERSION")).unwrap_or_else(|_| c"0".to_owned()))
        .as_ptr()
}

// ── Progress + live-transcript callbacks ───────────────────────────────────
//
// The engine's per-window heartbeat (`plat::emit_span`, counted by the app's
// progress bar) and per-window segment feed (`plat::emit_partial_segments`,
// the live transcript) forward into C callbacks installed here. On non-iOS
// targets those plat hooks do not exist, so installation is a no-op there —
// the entry points still exist so the host `cargo check` and any future
// Catalyst lane keep one surface.

/// See `fw_ios.h`.
pub type FwProgressFn = extern "C" fn(ctx: *mut c_void, span: *const c_char, value: f64);
/// See `fw_ios.h`.
pub type FwSegmentsFn = extern "C" fn(ctx: *mut c_void, segments_json: *const c_char);

/// A C callback plus its opaque context, parked in a global so the engine's
/// hooks can reach it from whichever thread runs the decode loop.
#[derive(Clone, Copy)]
struct CallbackTarget<F: Copy> {
    func: F,
    ctx: *mut c_void,
}

// SAFETY: `ctx` is never dereferenced by Rust — it is an opaque token handed
// straight back to `func`. The header makes thread-safety the callback's
// obligation ("invoked from the decode thread; must be thread-safe") and
// makes lifetime the installer's obligation ("clear it before releasing
// whatever ctx points at"). Under those documented conditions, moving the
// pair between threads is sound.
#[allow(unsafe_code)]
unsafe impl<F: Copy> Send for CallbackTarget<F> {}
// SAFETY: as above; the target is immutable once installed, so shared
// references carry no additional obligation beyond `Send`.
#[allow(unsafe_code)]
unsafe impl<F: Copy> Sync for CallbackTarget<F> {}

struct CallbackState<F: Copy> {
    target: Option<CallbackTarget<F>>,
    in_flight: usize,
}

struct CallbackRegistry<F: Copy> {
    state: Mutex<CallbackState<F>>,
    quiesced: Condvar,
    /// Serialize external calls without holding the state mutex. Besides
    /// stable callback order, this prevents two simultaneous callbacks from
    /// both clearing themselves and cyclically waiting for the other lease.
    invocation_gate: Mutex<()>,
}

impl<F: Copy> CallbackRegistry<F> {
    const fn new() -> Self {
        Self {
            state: Mutex::new(CallbackState {
                target: None,
                in_flight: 0,
            }),
            quiesced: Condvar::new(),
            invocation_gate: Mutex::new(()),
        }
    }

    fn replace(&self, target: Option<CallbackTarget<F>>, owned_in_flight: usize) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.target = None;
        // SAFETY: a callback is allowed to clear or replace itself, so it
        // cannot wait for its own lease. It must still wait for every lease
        // held by another thread before the old opaque context may be freed.
        while state.in_flight > owned_in_flight {
            state = self
                .quiesced
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        state.target = target;
    }
}

#[derive(Clone, Copy)]
enum CallbackKind {
    Progress,
    Segments,
}

thread_local! {
    static PROGRESS_CALLBACK_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SEGMENTS_CALLBACK_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn callback_depth(kind: CallbackKind) -> usize {
    match kind {
        CallbackKind::Progress => PROGRESS_CALLBACK_DEPTH.with(std::cell::Cell::get),
        CallbackKind::Segments => SEGMENTS_CALLBACK_DEPTH.with(std::cell::Cell::get),
    }
}

fn change_callback_depth(kind: CallbackKind, change: isize) {
    let apply = |depth: &std::cell::Cell<usize>| {
        if change > 0 {
            depth.set(
                depth
                    .get()
                    .checked_add(change as usize)
                    .expect("callback nesting depth overflow"),
            );
        } else {
            let decrement = change.unsigned_abs();
            debug_assert!(depth.get() >= decrement);
            depth.set(depth.get() - decrement);
        }
    };
    match kind {
        CallbackKind::Progress => PROGRESS_CALLBACK_DEPTH.with(apply),
        CallbackKind::Segments => SEGMENTS_CALLBACK_DEPTH.with(apply),
    }
}

struct CallbackInvocation<F: Copy + 'static> {
    registry: &'static CallbackRegistry<F>,
    target: CallbackTarget<F>,
    kind: CallbackKind,
    _gate: std::sync::MutexGuard<'static, ()>,
}

impl<F: Copy + 'static> CallbackInvocation<F> {
    fn begin(registry: &'static CallbackRegistry<F>, kind: CallbackKind) -> Option<Self> {
        // SAFETY: a host callback that violates the boundary contract by recursively starting
        // engine work must fail closed, not self-deadlock on this registry's non-reentrant
        // invocation gate. Different callback kinds retain independent serialization lanes.
        if callback_depth(kind) != 0 {
            return None;
        }
        let gate = registry
            .invocation_gate
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let target = {
            let mut state = registry
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let target = state.target?;
            state.in_flight = state
                .in_flight
                .checked_add(1)
                .expect("callback in-flight count overflow");
            target
        };
        change_callback_depth(kind, 1);
        Some(Self {
            registry,
            target,
            kind,
            _gate: gate,
        })
    }
}

impl<F: Copy + 'static> Drop for CallbackInvocation<F> {
    fn drop(&mut self) {
        change_callback_depth(self.kind, -1);
        let mut state = self
            .registry
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        debug_assert!(state.in_flight > 0);
        state.in_flight -= 1;
        if state.in_flight == 0 {
            self.registry.quiesced.notify_all();
        }
    }
}

fn progress_registry() -> &'static CallbackRegistry<FwProgressFn> {
    static REGISTRY: OnceLock<CallbackRegistry<FwProgressFn>> = OnceLock::new();
    REGISTRY.get_or_init(CallbackRegistry::new)
}

fn segments_registry() -> &'static CallbackRegistry<FwSegmentsFn> {
    static REGISTRY: OnceLock<CallbackRegistry<FwSegmentsFn>> = OnceLock::new();
    REGISTRY.get_or_init(CallbackRegistry::new)
}

fn emit_progress_to_callback(span: &str, value: f64) {
    let Some(invocation) = CallbackInvocation::begin(progress_registry(), CallbackKind::Progress)
    else {
        return;
    };
    let Ok(span) = CString::new(span) else {
        return;
    };
    (invocation.target.func)(invocation.target.ctx, span.as_ptr(), value);
}

fn emit_segments_to_callback(json: &str) {
    let Some(invocation) = CallbackInvocation::begin(segments_registry(), CallbackKind::Segments)
    else {
        return;
    };
    let Ok(json) = CString::new(json) else {
        return;
    };
    (invocation.target.func)(invocation.target.ctx, json.as_ptr());
}

/// Install the plat hooks exactly once; they forward through the slots above
/// so callback replacement never races the decode loop.
#[cfg(target_os = "ios")]
fn ensure_hooks_installed() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        crate::native_engine::plat::set_span_hook(Box::new(|span, ms| {
            emit_progress_to_callback(span, ms);
        }));
        crate::native_engine::plat::set_segment_hook(Box::new(|json| {
            emit_segments_to_callback(json);
        }));
    });
}

#[cfg(not(target_os = "ios"))]
fn ensure_hooks_installed() {}

/// Forward a stage marker to the app's progress callback (the FFI-level
/// analogue of the browser's `fw_stage`; spans emitted by the engine itself
/// arrive through the same callback via the plat hook).
fn emit_stage(name: &str, value: f64) {
    emit_progress_to_callback(name, value);
}

/// Exercise progress delivery from the integration-test crate without enabling the
/// mounted parent engine's unrelated `cfg(test)` modules.
#[cfg(feature = "ffi-registry-test-hooks")]
#[doc(hidden)]
pub fn callback_test_emit_progress() {
    emit_stage("integration-test", 0.0);
}

/// Exercise segment delivery from the integration-test crate without enabling the
/// mounted parent engine's unrelated `cfg(test)` modules.
#[cfg(feature = "ffi-registry-test-hooks")]
#[doc(hidden)]
pub fn callback_test_emit_segments() {
    emit_segments_to_callback("[]");
}

/// See `fw_ios.h`.
///
/// # Safety
/// `ctx` is never dereferenced here — it is an opaque token handed back to
/// `func` — but the caller must keep whatever it points at alive for as long
/// as the callback is installed, and must clear the callback (`func = NULL`)
/// before releasing it. `func` may be invoked from any thread.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_set_progress_callback(func: Option<FwProgressFn>, ctx: *mut c_void) {
    guarded((), || {
        ensure_hooks_installed();
        progress_registry().replace(
            func.map(|func| CallbackTarget { func, ctx }),
            callback_depth(CallbackKind::Progress),
        );
    });
}

/// See `fw_ios.h`.
///
/// # Safety
/// Same contract as [`fw_set_progress_callback`].
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_set_segments_callback(func: Option<FwSegmentsFn>, ctx: *mut c_void) {
    guarded((), || {
        ensure_hooks_installed();
        segments_registry().replace(
            func.map(|func| CallbackTarget { func, ctx }),
            callback_depth(CallbackKind::Segments),
        );
    });
}

// ── Engine ─────────────────────────────────────────────────────────────────

/// Opaque engine handle: the loaded whisper model, the optional Sortformer
/// diarizer and FastEnhancer denoiser, the PCM staged between `fw_stage_*`
/// and `fw_run_prepared`, and the info JSON whose pointer was handed out for
/// it (valid exactly as long as the engine is).
pub struct FwEngine {
    model: LoadedModel,
    diarizer: Option<SortformerSession>,
    denoiser: Option<crate::denoise::Denoiser>,
    /// Decoded 16 kHz mono PCM staged by `fw_stage_audio_file` /
    /// `fw_stage_pcm` (with the trimmed leading-silence offset in seconds),
    /// consumed by `fw_run_prepared` — split so the app learns the duration
    /// (and the window count its progress bar needs) before the long stage.
    staged: Option<(Vec<f32>, f64)>,
    info: CString,
}

fn model_info_json(model: &LoadedModel) -> String {
    let hp = &model.hparams;
    serde_json::json!({
        "crate_version": env!("CARGO_PKG_VERSION"),
        "n_vocab": hp.n_vocab,
        "n_audio_layer": hp.n_audio_layer,
        "n_text_layer": hp.n_text_layer,
        "n_mels": hp.n_mels,
        "multilingual": hp.n_vocab >= 51_865,
        "default_threads": crate::native_engine::default_threads(),
    })
    .to_string()
}

/// See `fw_ios.h`.
///
/// # Safety
/// `model_path` must be NULL or point to a NUL-terminated UTF-8 string that
/// stays valid for the duration of the call. A non-NULL return is a handle
/// the caller owns and must release exactly once with [`fw_engine_close`].
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_engine_open(model_path: *const c_char) -> *mut FwEngine {
    // SAFETY: same path contract; a null token preserves the original loader.
    unsafe { fw_engine_open_with_cancel(model_path, std::ptr::null()) }
}

/// Load a model with an optional operation-local cancellation token.
///
/// # Safety
/// Same path and ownership requirements as `fw_engine_open`. A non-NULL
/// token must remain allocated through the return of this synchronous call.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_engine_open_with_cancel(
    model_path: *const c_char,
    token: *const FwLiveCancellation,
) -> *mut FwEngine {
    guarded(std::ptr::null_mut(), || {
        clear_error();
        // SAFETY: documented as NULL or a valid NUL-terminated string.
        let Some(path) = (unsafe { ptr_island::opt_str(model_path) }) else {
            set_error("fw_engine_open: model_path was NULL or not valid UTF-8");
            return std::ptr::null_mut();
        };
        // SAFETY: the caller retains the token through all joined load workers.
        let token = unsafe { token.as_ref() };
        let check = || token.map_or(Ok(()), FwLiveCancellation::check);
        emit_stage("whisper:scan", 0.0);
        let ggml = match GgmlModel::load_with_checkpoint(Path::new(path), &check) {
            Ok(ggml) => ggml,
            Err(err) => {
                fail("fw_engine_open(parse)", &err);
                return std::ptr::null_mut();
            }
        };
        emit_stage("whisper:weights", 0.0);
        let model = match LoadedModel::from_ggml_with_checkpoint(ggml, &check) {
            Ok(model) => model,
            Err(err) => {
                fail("fw_engine_open(weights)", &err);
                return std::ptr::null_mut();
            }
        };
        let info = model_info_json(&model);
        let info = CString::new(info).unwrap_or_else(|_| c"{}".to_owned());
        // A progress callback may itself cancel, so check again before
        // transferring the completed handle to the caller.
        let ready = check().and_then(|()| {
            emit_stage("whisper:ready", 0.0);
            check()
        });
        if let Err(err) = ready {
            fail("fw_engine_open(publish)", &err);
            return std::ptr::null_mut();
        }
        Box::into_raw(Box::new(FwEngine {
            model,
            diarizer: None,
            denoiser: None,
            staged: None,
            info,
        }))
    })
}

/// See `fw_ios.h`.
///
/// # Safety
/// `engine` must be NULL, or a handle returned by [`fw_engine_open`] that has
/// not already been closed. Closing the same handle twice is undefined;
/// closing NULL is an explicit no-op.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_engine_close(engine: *mut FwEngine) {
    if engine.is_null() {
        return;
    }
    guarded((), || {
        // SAFETY: non-null by the check above, and documented as a pointer
        // previously returned by `fw_engine_open` and not yet closed. Taking
        // ownership back into a Box drops the model and its caches.
        drop(unsafe { Box::from_raw(engine) });
    });
}

/// Borrow an engine handle.
///
/// # Safety
/// `engine` must be NULL or a live handle from `fw_engine_open`; access must
/// be serialized by the caller (see fw_ios.h).
#[allow(unsafe_code)]
unsafe fn engine_mut<'a>(engine: *mut FwEngine) -> Option<&'a mut FwEngine> {
    if engine.is_null() {
        return None;
    }
    // SAFETY: non-null by the check above; the caller's contract guarantees
    // the handle is live and access to it is serialized.
    Some(unsafe { &mut *engine })
}

/// See `fw_ios.h`.
///
/// # Safety
/// `engine` must be NULL or a live handle from [`fw_engine_open`]. The
/// returned pointer is owned by the engine and valid only until it is closed.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_engine_info_json(engine: *const FwEngine) -> *const c_char {
    if engine.is_null() {
        return c"{}".as_ptr();
    }
    // SAFETY: non-null by the check above; documented as a live handle.
    unsafe { &*engine }.info.as_ptr()
}

/// See `fw_ios.h`.
///
/// # Safety
/// `engine` must be NULL or a live handle; `receipt_path` / `package_path`
/// must be NULL or valid NUL-terminated UTF-8 strings for the call.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_engine_load_sortformer(
    engine: *mut FwEngine,
    receipt_path: *const c_char,
    package_path: *const c_char,
) -> i32 {
    guarded(EXIT_GENERIC, || {
        clear_error();
        // SAFETY: documented as NULL or a live engine handle.
        let Some(engine) = (unsafe { engine_mut(engine) }) else {
            set_error("fw_engine_load_sortformer: engine was NULL");
            return EXIT_USAGE;
        };
        // SAFETY: documented as NULL or valid NUL-terminated strings.
        let (Some(receipt_path), Some(package_path)) =
            (unsafe { ptr_island::opt_str(receipt_path) }, unsafe {
                ptr_island::opt_str(package_path)
            })
        else {
            set_error("fw_engine_load_sortformer: a path was NULL or not valid UTF-8");
            return EXIT_USAGE;
        };
        emit_stage("sortformer:verify", 0.0);
        let read = |p: &str| -> FwResult<Vec<u8>> { Ok(std::fs::read(p)?) };
        let receipt = match read(receipt_path) {
            Ok(bytes) => bytes,
            Err(err) => return fail("fw_engine_load_sortformer(receipt)", &err),
        };
        let package = match read(package_path) {
            Ok(bytes) => bytes,
            Err(err) => return fail("fw_engine_load_sortformer(package)", &err),
        };
        let package =
            match crate::sortformer_conformance::load_verified_sortformer_package_from_bytes(
                receipt,
                package,
                &checkpoint,
            ) {
                Ok(package) => package,
                Err(err) => return fail("fw_engine_load_sortformer(verify)", &err),
            };
        emit_stage("sortformer:weights", 0.0);
        match SortformerSession::from_verified_package(&package) {
            Ok(session) => {
                engine.diarizer = Some(session);
                emit_stage("sortformer:ready", 0.0);
                EXIT_OK
            }
            Err(err) => fail("fw_engine_load_sortformer(graph)", &err),
        }
    })
}

/// See `fw_ios.h`.
///
/// # Safety
/// `engine` must be NULL or a live handle; `artifact_path` must be NULL or a
/// valid NUL-terminated UTF-8 string for the call.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_engine_load_denoiser(
    engine: *mut FwEngine,
    artifact_path: *const c_char,
) -> i32 {
    guarded(EXIT_GENERIC, || {
        clear_error();
        // SAFETY: documented as NULL or a live engine handle.
        let Some(engine) = (unsafe { engine_mut(engine) }) else {
            set_error("fw_engine_load_denoiser: engine was NULL");
            return EXIT_USAGE;
        };
        // SAFETY: documented as NULL or a valid NUL-terminated string.
        let Some(path) = (unsafe { ptr_island::opt_str(artifact_path) }) else {
            set_error("fw_engine_load_denoiser: artifact_path was NULL or not valid UTF-8");
            return EXIT_USAGE;
        };
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(err) => return fail("fw_engine_load_denoiser(read)", &FwError::Io(err)),
        };
        match crate::denoise::Denoiser::from_bytes(bytes) {
            Ok(denoiser) => {
                engine.denoiser = Some(denoiser);
                EXIT_OK
            }
            Err(err) => fail("fw_engine_load_denoiser(hydrate)", &err),
        }
    })
}

/// See `fw_ios.h`.
///
/// # Safety
/// `engine` must be NULL or a live handle from [`fw_engine_open`].
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_engine_has_sortformer(engine: *const FwEngine) -> i32 {
    if engine.is_null() {
        return 0;
    }
    // SAFETY: non-null by the check above; documented as a live handle.
    i32::from(unsafe { &*engine }.diarizer.is_some())
}

/// See `fw_ios.h`.
///
/// # Safety
/// `engine` must be NULL or a live handle from [`fw_engine_open`].
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_engine_has_denoiser(engine: *const FwEngine) -> i32 {
    if engine.is_null() {
        return 0;
    }
    // SAFETY: non-null by the check above; documented as a live handle.
    i32::from(unsafe { &*engine }.denoiser.is_some())
}

mod translation;
mod waveform;

// ── Staging ────────────────────────────────────────────────────────────────

/// Denoise (optional) + leading-silence trim + stage. The staged tuple is
/// `(pcm, skipped_leading_sec)`; every emitted timestamp gets the offset
/// added back so output times stay truthful to the ORIGINAL audio.
fn stage_samples(engine: &mut FwEngine, mut samples: Vec<f32>, denoise: bool) -> FwResult<String> {
    checkpoint()?;
    let denoised = denoise
        && if let Some(denoiser) = engine.denoiser.as_ref() {
            samples = denoiser.denoise_16k_with_progress_and_checkpoint(
                &samples,
                |completed, total| {
                    emit_stage("audio:denoise", completed as f64 / (total.max(1)) as f64);
                },
                &checkpoint,
            )?;
            true
        } else {
            false
        };

    // Trim leading silence before the model hears anything (whisper
    // hallucinates on a silent first window). Compiled only where the
    // audio_decode module exists; elsewhere (host checks) trim nothing.
    #[cfg(target_os = "ios")]
    let skip = crate::audio_decode::leading_silence_samples(&samples);
    #[cfg(not(target_os = "ios"))]
    let skip = 0usize;
    let offset_sec = skip as f64 / 16_000.0;
    if skip > 0 {
        samples.drain(..skip);
    }
    let audio_sec = samples.len() as f64 / 16_000.0;
    let waveform_peaks = waveform::waveform_peaks(&samples);
    checkpoint()?;
    engine.staged = Some((samples, offset_sec));
    Ok(serde_json::json!({
        "audio_sec": audio_sec,
        "skipped_leading_sec": offset_sec,
        "denoised": denoised,
        "waveform_peaks": waveform_peaks,
    })
    .to_string())
}

/// See `fw_ios.h`.
///
/// # Safety
/// `engine` must be NULL or a live handle (serialized access); `bytes` must
/// be NULL or `len` initialized bytes valid for the call; `ext` NULL or a
/// valid NUL-terminated string; `out_json` NULL or a writable `char *` slot
/// (on success it receives a caller-owned string for [`fw_string_free`]).
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_stage_audio_file(
    engine: *mut FwEngine,
    bytes: *const u8,
    len: usize,
    ext: *const c_char,
    denoise: bool,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(EXIT_GENERIC, || {
        clear_error();
        // SAFETY: documented as NULL or a live engine handle.
        let Some(engine) = (unsafe { engine_mut(engine) }) else {
            set_error("fw_stage_audio_file: engine was NULL");
            return EXIT_USAGE;
        };
        // SAFETY: documented as NULL or `len` initialized bytes.
        let Some(bytes) = (unsafe { ptr_island::opt_bytes(bytes, len) }) else {
            set_error("fw_stage_audio_file: bytes was NULL");
            return EXIT_USAGE;
        };
        if bytes.is_empty() {
            set_error("fw_stage_audio_file: bytes was empty");
            return EXIT_INPUT_DECODE;
        }
        // SAFETY: documented as NULL or a valid NUL-terminated string.
        let ext = unsafe { ptr_island::opt_str(ext) }.unwrap_or("");
        #[cfg(target_os = "ios")]
        {
            emit_stage("audio:decode", 0.0);
            if let Err(err) = checkpoint() {
                return fail("fw_stage_audio_file", &err);
            }
            let samples = match crate::audio_decode::decode_to_16k_mono_with_checkpoint(
                bytes.to_vec(),
                ext,
                checkpoint,
            ) {
                Ok(samples) => samples,
                Err(err) => return fail("fw_stage_audio_file(decode)", &err),
            };
            match stage_samples(engine, samples, denoise) {
                Ok(json) => deliver_json("fw_stage_audio_file", json, out_json),
                Err(err) => fail("fw_stage_audio_file", &err),
            }
        }
        #[cfg(not(target_os = "ios"))]
        {
            let _ = (engine, ext, denoise, out_json);
            fail(
                "fw_stage_audio_file",
                &FwError::Unsupported(
                    "in-crate audio decode is compiled for iOS targets only".to_string(),
                ),
            )
        }
    })
}

/// See `fw_ios.h`.
///
/// # Safety
/// `engine` must be NULL or a live handle (serialized access); `pcm` must be
/// NULL or `len` initialized f32 samples (16 kHz mono, [-1, 1]) valid for the
/// call; `out_json` NULL or a writable `char *` slot (caller-owned result).
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_stage_pcm(
    engine: *mut FwEngine,
    pcm: *const f32,
    len: usize,
    denoise: bool,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(EXIT_GENERIC, || {
        clear_error();
        // SAFETY: documented as NULL or a live engine handle.
        let Some(engine) = (unsafe { engine_mut(engine) }) else {
            set_error("fw_stage_pcm: engine was NULL");
            return EXIT_USAGE;
        };
        // SAFETY: documented as NULL or `len` initialized f32 samples.
        let Some(pcm) = (unsafe { ptr_island::opt_f32s(pcm, len) }) else {
            set_error("fw_stage_pcm: pcm was NULL");
            return EXIT_USAGE;
        };
        if pcm.is_empty() {
            set_error("fw_stage_pcm: pcm was empty");
            return EXIT_INPUT_DECODE;
        }
        if let Err(err) = checkpoint() {
            return fail("fw_stage_pcm", &err);
        }
        match stage_samples(engine, pcm.to_vec(), denoise) {
            Ok(json) => deliver_json("fw_stage_pcm", json, out_json),
            Err(err) => fail("fw_stage_pcm", &err),
        }
    })
}

// ── The run ────────────────────────────────────────────────────────────────

/// Options accepted by [`fw_run_prepared`]; every field optional, unknown
/// fields rejected so a typo'd key fails loudly instead of silently running
/// with defaults.
#[derive(serde::Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct RunOptions {
    /// The CLI's `--language`. None/empty/"auto" = auto-detect.
    language: Option<String>,
    /// The CLI's `--prompt`. None/empty is byte-identical to no prompt.
    initial_prompt: Option<String>,
    custom_vocab: Option<crate::native_engine::tokenizer::CustomVocabulary>,
    /// Translate to English instead of transcribing.
    translate: bool,
    /// Optional pinned multilingual tiny weights used only for this translation.
    translation_model_path: Option<std::path::PathBuf>,
    /// Run the loaded Sortformer diarizer and project turns onto segments.
    /// Errors if no diarizer was loaded.
    diarize: bool,
    /// Emit timestamp tokens / timed segments. Default true.
    timestamps: Option<bool>,
    /// Real DTW word-level timestamps (adds `words` to the result).
    word_timestamps: bool,
    /// Beam width, clamped [1, 8] by the engine. None/1 = greedy.
    beam_size: Option<usize>,
    /// Thread-count hint; defaults to the engine's host policy.
    n_threads: Option<usize>,
}

/// A single low-latency decode: in segment grain of the utterance's
/// uncommitted audio, in word grain of all of it. Capture, VAD, and the exact
/// session clock stay host-owned; decode and the AlignAtt durability decision
/// stay engine-owned.
#[derive(serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
struct LiveDecodeOptions {
    language: Option<String>,
    initial_prompt: Option<String>,
    custom_vocab: Option<crate::native_engine::tokenizer::CustomVocabulary>,
    end_of_utterance: bool,
    alignatt_holdback_ms: u64,
    alignatt_grain: crate::live_policy::AlignAttGrain,
    /// Word grain only: what the previous call for this utterance returned
    /// under the same name. None starts an utterance.
    committed_words: Option<crate::live_policy::CommittedWords>,
    n_threads: usize,
}

// Match the core live driver's bounded holdback envelope. Apart from avoiding
// a narrowing cast on hostile ABI input, anything larger than the five-minute
// rolling-buffer ceiling cannot express a meaningful stability boundary.
const MAX_LIVE_HOLDBACK_MS: u64 = 300_000;

impl Default for LiveDecodeOptions {
    fn default() -> Self {
        Self {
            language: None,
            initial_prompt: None,
            custom_vocab: None,
            end_of_utterance: false,
            alignatt_holdback_ms: 200,
            alignatt_grain: crate::live_policy::AlignAttGrain::Segment,
            committed_words: None,
            n_threads: 4,
        }
    }
}

fn run_live_decode(
    engine: &mut FwEngine,
    samples: &[f32],
    opts: &LiveDecodeOptions,
    check: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<String> {
    let minimum_samples = if opts.end_of_utterance { 1 } else { 8_000 };
    if samples.len() < minimum_samples {
        return Err(FwError::InvalidRequest(
            if opts.end_of_utterance {
                "live endpoint decode needs non-empty 16 kHz mono PCM"
            } else {
                "live step decode needs at least 0.5 seconds of 16 kHz mono PCM"
            }
            .to_string(),
        ));
    }
    if opts.alignatt_holdback_ms > MAX_LIVE_HOLDBACK_MS {
        return Err(FwError::InvalidRequest(format!(
            "alignatt_holdback_ms must be at most {MAX_LIVE_HOLDBACK_MS} milliseconds"
        )));
    }
    let word_grain = opts.alignatt_grain == crate::live_policy::AlignAttGrain::Word;
    if opts.committed_words.is_some() && !word_grain {
        return Err(FwError::InvalidRequest(
            "committed_words needs alignatt_grain \"word\"".to_string(),
        ));
    }
    check()?;
    let params = DecodeParams {
        language: opts
            .language
            .clone()
            .filter(|language| !language.trim().is_empty() && language != "auto"),
        initial_prompt: opts
            .initial_prompt
            .clone()
            .filter(|prompt| !prompt.trim().is_empty()),
        custom_vocab: opts.custom_vocab.clone(),
        timestamps: true,
        n_threads: opts.n_threads.clamp(1, 32),
        audio_ctx: if opts.end_of_utterance {
            AudioCtxPolicy::Full
        } else {
            AudioCtxPolicy::Auto
        },
        suppress_nst: true,
        // The next preview decodes this audio again; a retry would only delay it.
        temperature_fallback: (!opts.end_of_utterance).then_some(false),
        bypass_transcript_cache: true,
        record_token_attn: !opts.end_of_utterance,
        record_token_attn_text: word_grain && !opts.end_of_utterance,
        word_timestamps: word_grain,
        ..DecodeParams::default()
    };
    let out = decode::transcribe_samples(&engine.model, samples, &params, check)?;
    check()?;
    let mut decision = if opts.end_of_utterance {
        crate::live_policy::finalize(&out)
    } else {
        let frames = ((opts.alignatt_holdback_ms / 20).max(1)) as u32;
        opts.alignatt_grain
            .step(&out, samples.len() as f64 / 16_000.0, frames)
    };
    let committed_words = word_grain.then(|| {
        let mut committed = opts.committed_words.clone().unwrap_or_default();
        decision = committed.release(&out, std::mem::take(&mut decision));
        committed
    });
    Ok(serde_json::json!({
        "language": out.language,
        "commit_text": decision.commit_text,
        "commit_through_sec": decision.commit_through_sec,
        "partial_tail": decision.partial_tail,
        "commit_tokens": decision.commit_tokens,
        "commit_confidence": decision.commit_confidence,
        "holdback": decision.holdback,
        "continuation_separator": decision.continuation_separator,
        "committed_words": committed_words,
        "end_of_utterance": opts.end_of_utterance,
        "dropped_windows": out.dropped_windows.len(),
        "dropped_window_details": crate::native_engine::dropped_window_details(&out.dropped_windows, 0.0),
    })
    .to_string())
}

/// Decode one host-owned live utterance, or in segment grain what is left of
/// it, and return the exact AlignAtt commit/preview decision used by the CLI
/// live driver.
///
/// # Safety
/// `engine` must be a live serialized handle; `pcm` must point to `len`
/// initialized f32 values; `options_json` must be NULL or valid UTF-8 JSON;
/// `out_json` must be NULL or a writable caller-owned string slot.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_live_decode_pcm(
    engine: *mut FwEngine,
    pcm: *const f32,
    len: usize,
    options_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    // SAFETY: identical pointer contract. NULL selects the process-wide flag.
    unsafe {
        fw_live_decode_pcm_with_cancel(engine, pcm, len, options_json, std::ptr::null(), out_json)
    }
}

/// Decode a live slice using an independent cancellation token when supplied.
///
/// # Safety
/// Same buffer and engine requirements as `fw_live_decode_pcm`. A non-NULL
/// token must remain allocated until this synchronous call returns.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_live_decode_pcm_with_cancel(
    engine: *mut FwEngine,
    pcm: *const f32,
    len: usize,
    options_json: *const c_char,
    token: *const FwLiveCancellation,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(EXIT_GENERIC, || {
        clear_error();
        // SAFETY: documented as NULL or a live serialized engine handle.
        let Some(engine) = (unsafe { engine_mut(engine) }) else {
            set_error("fw_live_decode_pcm: engine was NULL");
            return EXIT_USAGE;
        };
        // SAFETY: documented as a pointer to `len` initialized f32 values.
        let Some(samples) = (unsafe { ptr_island::opt_f32s(pcm, len) }) else {
            set_error("fw_live_decode_pcm: pcm was NULL");
            return EXIT_USAGE;
        };
        // SAFETY: documented as NULL or a valid NUL-terminated string.
        let options = match unsafe { ptr_island::opt_str(options_json) } {
            None | Some("") => LiveDecodeOptions::default(),
            Some(raw) => match serde_json::from_str(raw) {
                Ok(options) => options,
                Err(error) => {
                    set_error(format!("fw_live_decode_pcm: bad options_json: {error}"));
                    return EXIT_USAGE;
                }
            },
        };
        // SAFETY: the caller retains the token through all joined worker calls.
        let token = unsafe { token.as_ref() };
        let check = || match token {
            None => checkpoint(),
            Some(token) => token.check(),
        };
        match run_live_decode(engine, samples, &options, &check) {
            Ok(json) => deliver_json("fw_live_decode_pcm", json, out_json),
            Err(error) => fail("fw_live_decode_pcm", &error),
        }
    })
}

fn run_fused(engine: &mut FwEngine, opts: &RunOptions) -> FwResult<String> {
    // Fail-fast BEFORE the expensive decode (and before consuming the staged
    // PCM): a missing diarizer is a caller bug, and discovering it after
    // minutes of transcription would throw the whole transcript away.
    if opts.diarize && engine.diarizer.is_none() {
        return Err(FwError::InvalidRequest(
            "diarize requested but no diarizer loaded: call fw_engine_load_sortformer first"
                .to_string(),
        ));
    }
    if opts.translation_model_path.is_some() && !opts.translate {
        return Err(FwError::InvalidRequest(
            "translation_model_path requires translate".into(),
        ));
    }
    if engine.staged.is_none() {
        return Err(FwError::InvalidRequest("no audio prepared: call fw_stage_* first".into()));
    }

    // Keep the batch handle's staged audio, denoiser and diarizer. Only the
    // ASR decoder changes, and its extra weights live for one decode.
    let translation_model = opts.translation_model_path.as_deref()
        .map(|path| translation::load(path, &checkpoint)).transpose()?;
    let model = translation_model.as_ref().unwrap_or(&engine.model);
    if opts.translate {
        model.hparams.require_translation()?;
    }
    let (samples, offset_sec) = engine.staged.take().ok_or_else(|| {
        FwError::InvalidRequest("no audio prepared: call fw_stage_* first".to_string())
    })?;
    let audio_sec = samples.len() as f64 / 16_000.0;

    let params = DecodeParams {
        timestamps: opts.timestamps.unwrap_or(true),
        n_threads: opts
            .n_threads
            .unwrap_or_else(crate::native_engine::default_threads),
        translate: opts.translate,
        // A 32-layer large checkpoint needs a trusted model name to select
        // its DTW heads. Use the browser's family guard for implicit DTW.
        word_timestamps: opts.word_timestamps
            || (opts.diarize
                && opts.timestamps.unwrap_or(true)
                && !(model.hparams.n_text_layer == 32
                    && model.hparams.n_text_state == 1_280)),
        beam_size: opts.beam_size,
        initial_prompt: opts.initial_prompt.clone().filter(|p| !p.trim().is_empty()),
        custom_vocab: opts.custom_vocab.clone(),
        language: opts
            .language
            .clone()
            .filter(|l| !l.trim().is_empty() && l != "auto"),
        ..DecodeParams::default()
    };
    emit_stage("whisper:decode", 0.0);
    let out = match decode::transcribe_samples(model, &samples, &params, &checkpoint) {
        // A vocabulary can be valid as text but unencodable by this model.
        // Let the caller correct the request and retry the staged audio.
        Err(err @ FwError::InvalidRequest(_)) if opts.custom_vocab.is_some() => {
            engine.staged = Some((samples, offset_sec));
            return Err(err);
        }
        result => result?,
    };
    drop(translation_model);

    let mut segments = out.segments;
    let mut word_timings = out.word_timings;
    let mut turns = Vec::new();
    let mut speaker_segments = Vec::new();
    let mut mixed_indices = Vec::new();
    let mut overlap_indices = Vec::new();
    // Populated when the diarize stage fails for a non-cancellation reason
    // (e.g. Sortformer's eight-hour limit): the finished transcript is worth
    // minutes of battery, so it degrades to speakerless output with a named
    // reason instead of being discarded.
    let mut diarization_error: Option<String> = None;

    if opts.diarize {
        let session = engine
            .diarizer
            .as_ref()
            .expect("checked before the decode started");
        let attempt = || -> FwResult<_> {
            emit_stage("sortformer:diarize", 0.0);
            // The diarizer has no window structure to count, so its heartbeat
            // is the cancellation checkpoint: one throttled span per 256
            // calls tells the app the stage is alive and moving.
            let ticks = std::sync::atomic::AtomicU64::new(0);
            let diar_checkpoint = move || {
                let n = ticks.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_multiple_of(256) {
                    emit_stage("sortformer_tick", n as f64);
                }
                checkpoint()
            };
            let diarization = session
                .diarize_with_checkpoint(SortformerPcm::mono_16khz(&samples), &diar_checkpoint)?;

            emit_stage("fuse:project", 0.0);
            let (mapped_turns, _labels) =
                crate::diarization_projection::sortformer_output_to_diarization_turns(
                    &diarization,
                    &checkpoint,
                )?;
            // Keep segment-level evidence indexed by the original decoder
            // segments. The display and export runs may split at timed words.
            let projection = crate::diarization_projection::project_diarization_onto_segments(
                &segments,
                &mapped_turns,
                false,
            )?;
            let runs = crate::diarization_projection::build_word_timed_speaker_runs(
                &projection.segments,
                word_timings.as_deref(),
                &mapped_turns,
                checkpoint,
            )?;
            Ok((mapped_turns, projection, runs))
        };
        match attempt() {
            Ok((mapped_turns, projection, runs)) => {
                segments = projection.segments;
                mixed_indices = projection.mixed_speaker_segment_indices;
                overlap_indices = projection.overlap_suspected_segment_indices;
                turns = mapped_turns;
                speaker_segments = runs;
            }
            // A host cancel must still abort the whole call.
            Err(err @ FwError::Cancelled(_)) => return Err(err),
            Err(err) => diarization_error = Some(err.to_string()),
        }
    }

    if !opts.word_timestamps {
        word_timings = None;
    }
    // Add the trimmed leading-silence offset back to every emitted time, so
    // output timestamps stay truthful to the ORIGINAL audio.
    if offset_sec > 0.0 {
        let offset_ms = (offset_sec * 1_000.0).round() as u64;
        for seg in &mut segments {
            seg.start_sec = seg.start_sec.map(|s| s + offset_sec);
            seg.end_sec = seg.end_sec.map(|s| s + offset_sec);
        }
        for turn in &mut turns {
            turn.start_ms += offset_ms;
            turn.end_ms += offset_ms;
        }
        for run in &mut speaker_segments {
            run.start_sec = run.start_sec.map(|s| s + offset_sec);
            run.end_sec = run.end_sec.map(|s| s + offset_sec);
        }
        if let Some(words) = word_timings.as_mut() {
            for segment_words in words.iter_mut() {
                for word in segment_words.iter_mut() {
                    word.start_sec += offset_sec;
                    word.end_sec += offset_sec;
                }
            }
        }
    }

    // WordTiming has no serde derives in the engine; serialize by hand.
    let words_json = word_timings.map(|per_segment| {
        per_segment
            .into_iter()
            .map(|words| {
                words
                    .into_iter()
                    .map(|w| {
                        serde_json::json!({
                            "text": w.text,
                            "start_sec": w.start_sec,
                            "end_sec": w.end_sec,
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    });

    emit_stage("done", 0.0);
    Ok(serde_json::json!({
        "language": out.language,
        "segments": segments,
        "turns": turns,
        "speaker_segments": speaker_segments,
        "mixed_speaker_segment_indices": mixed_indices,
        "overlap_suspected_segment_indices": overlap_indices,
        "words": words_json,
        "dropped_windows": out.dropped_windows.len(),
        "dropped_window_details": crate::native_engine::dropped_window_details(&out.dropped_windows, offset_sec),
        "audio_sec": audio_sec,
        "skipped_leading_sec": offset_sec,
        "diarization_error": diarization_error,
    })
    .to_string())
}

/// See `fw_ios.h`.
///
/// # Safety
/// `engine` must be NULL or a live handle (serialized access);
/// `options_json` NULL (all defaults) or a valid NUL-terminated UTF-8 JSON
/// object; `out_json` NULL or a writable `char *` slot, which on success
/// receives a caller-owned string to release with [`fw_string_free`].
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_run_prepared(
    engine: *mut FwEngine,
    options_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(EXIT_GENERIC, || {
        clear_error();
        // SAFETY: documented as NULL or a live engine handle.
        let Some(engine) = (unsafe { engine_mut(engine) }) else {
            set_error("fw_run_prepared: engine was NULL");
            return EXIT_USAGE;
        };
        // SAFETY: documented as NULL or a valid NUL-terminated string.
        let opts = match unsafe { ptr_island::opt_str(options_json) } {
            None => RunOptions::default(),
            Some(raw) if raw.trim().is_empty() => RunOptions::default(),
            Some(raw) => match serde_json::from_str::<RunOptions>(raw) {
                Ok(opts) => opts,
                Err(err) => {
                    set_error(format!("fw_run_prepared: bad options_json: {err}"));
                    return EXIT_USAGE;
                }
            },
        };
        match run_fused(engine, &opts) {
            Ok(json) => deliver_json("fw_run_prepared", json, out_json),
            Err(err) => fail("fw_run_prepared", &err),
        }
    })
}

// ── Memory ─────────────────────────────────────────────────────────────────

/// See `fw_ios.h`.
///
/// # Safety
/// `s` must be NULL, or a pointer this library returned through a `char **`
/// out-parameter and that has not already been freed.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn fw_string_free(s: *mut c_char) {
    if s.is_null() {
        return;
    }
    // SAFETY: documented as a pointer previously returned by this library
    // through a `char **` out-parameter and not yet freed.
    drop(unsafe { CString::from_raw(s) });
}

#[cfg(test)]
mod apple_vocabulary_options_tests {
    use super::{LiveDecodeOptions, RunOptions};

    #[test]
    fn apple_vocabulary_reaches_both_ffi_option_schemas() {
        let options = r#"{"initial_prompt":"prior speech","custom_vocab":{"phrases":["東京駅","ACME, Inc."],"bias":3.5}}"#;
        let batch: RunOptions = serde_json::from_str(options).unwrap();
        let live: LiveDecodeOptions = serde_json::from_str(options).unwrap();
        assert_eq!(batch.initial_prompt.as_deref(), Some("prior speech"));
        assert_eq!(live.initial_prompt, batch.initial_prompt);
        let vocab = batch.custom_vocab.as_ref().unwrap();
        assert_eq!(vocab.phrases(), &["ACME, Inc.", "東京駅"]);
        assert_eq!(vocab.bias(), 3.5);
        assert_eq!(live.custom_vocab, batch.custom_vocab);
        assert!(RunOptions::default().custom_vocab.is_none());
        assert!(LiveDecodeOptions::default().custom_vocab.is_none());
        for invalid in [
            r#"{"custom_vocab":{"phrases":[]}}"#,
            r#"{"custom_vocab":{"phrases":["ok"],"bias":6}}"#,
            r#"{"custom_vocab":{"phrases":["ok"],"strength":1}}"#,
        ] {
            assert!(serde_json::from_str::<RunOptions>(invalid).is_err());
            assert!(serde_json::from_str::<LiveDecodeOptions>(invalid).is_err());
        }
    }
}
