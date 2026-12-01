//! Exercise per-operation cancellation at both cold model-load boundaries.
#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicBool, Ordering};

use fw_ios::{
    FwLiveCancellation, fw_engine_open, fw_engine_open_with_cancel, fw_last_error_message,
    fw_live_cancel_create, fw_live_cancel_free, fw_live_cancel_request, fw_set_progress_callback,
};

struct CancelAt {
    token: *mut FwLiveCancellation,
    stage: &'static CStr,
    observed: AtomicBool,
}

extern "C" fn cancel_at(ctx: *mut c_void, span: *const c_char, _: f64) {
    // SAFETY: the test owns the context and token until it clears this callback.
    unsafe {
        let state = &*ctx.cast::<CancelAt>();
        if CStr::from_ptr(span) == state.stage {
            state.observed.store(true, Ordering::Relaxed);
            fw_live_cancel_request(state.token);
        }
    }
}

fn last_error() -> String {
    // SAFETY: the FFI owns a NUL-terminated string valid until the next call.
    unsafe { CStr::from_ptr(fw_last_error_message()) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn cold_load_observes_its_own_cancellation_during_scan_and_hydration() {
    // A valid GGML directory with no weights. Uncancelled opens will reach
    // hydration and report a missing weight; no model download is needed.
    let mut data = Vec::new();
    for value in [0x6767_6d6c_i32, 5, 1500, 384, 6, 4, 448, 384, 6, 4, 80, 1] {
        data.extend_from_slice(&value.to_le_bytes());
    }
    // One filter coefficient and one single-byte vocabulary token.
    for value in [1_i32, 1, 0, 1, 1] {
        data.extend_from_slice(&value.to_le_bytes());
    }
    data.push(b'a');
    let file = std::env::temp_dir().join(format!("fw-ios-cancel-load-{}.bin", std::process::id()));
    std::fs::write(&file, data).unwrap();
    let path = CString::new(file.to_str().unwrap()).unwrap();

    for stage in [c"whisper:scan", c"whisper:weights"] {
        let mut state = CancelAt {
            token: fw_live_cancel_create(),
            stage,
            observed: AtomicBool::new(false),
        };
        // SAFETY: both path and token outlive the synchronous open. The callback
        // is unregistered before its context or token is allowed to expire.
        let handle = unsafe {
            fw_set_progress_callback(Some(cancel_at), (&raw mut state).cast());
            let handle = fw_engine_open_with_cancel(path.as_ptr(), state.token);
            fw_set_progress_callback(None, std::ptr::null_mut());
            fw_live_cancel_free(state.token);
            handle
        };
        assert!(handle.is_null());
        assert!(state.observed.load(Ordering::Relaxed), "{stage:?}");
        assert!(last_error().contains("cancelled"), "{}", last_error());
    }

    // A subsequent foreground open has its own outcome even though the
    // preceding reviews were cancelled.
    // SAFETY: path is a live NUL-terminated string.
    assert!(unsafe { fw_engine_open(path.as_ptr()) }.is_null());
    assert!(
        last_error().contains("fw_engine_open(weights)"),
        "{}",
        last_error()
    );
    assert!(!last_error().contains("cancelled"));
    std::fs::remove_file(file).unwrap();
}
