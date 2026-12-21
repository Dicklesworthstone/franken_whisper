//! Host-side smoke harness for the fw-ios C ABI (bd-n6wl).
//!
//! `cargo test -p fw-ios` cannot exist (the `#[path]`-mounted engine sources
//! carry `#[cfg(test)]` modules that reference parent-only modules), so this
//! example is the executable proof that the boundary behaves: it drives the
//! exact `extern "C"` surface the Swift app calls, on the host, against the
//! locally cached tiny.en model and the repo's JFK speech fixture.
//!
//!     cargo run --release --example smoke
//!
//! Model-gated stages print SKIP (and still exit 0) when an artifact is
//! absent; contract stages (NULL safety, error slot, options validation,
//! fail-fast ordering, cancellation) always run. Any violated expectation
//! panics, so a non-zero exit is a real regression.
//!
//! Host caveats this harness respects: `fw_stage_audio_file` is documented
//! as iOS-only (expects code 5 here), and the live-segment / span hooks are
//! `target_os = "ios"` plat seams, so only the FFI-level stage markers are
//! asserted on the progress callback and the segments callback is not.
#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use fw_ios::{
    FwEngine, fw_engine_close, fw_engine_has_denoiser, fw_engine_has_sortformer,
    fw_engine_info_json, fw_engine_load_sortformer, fw_engine_open, fw_last_error_message,
    fw_live_cancel_create, fw_live_cancel_free, fw_live_cancel_request, fw_live_cancel_requested,
    fw_live_decode_pcm, fw_live_decode_pcm_with_cancel, fw_request_cancel, fw_reset_cancel,
    fw_run_prepared, fw_set_progress_callback, fw_stage_audio_file, fw_stage_pcm, fw_string_free,
    fw_version,
};

static PROGRESS_CALLS: AtomicUsize = AtomicUsize::new(0);

extern "C" fn count_progress(_ctx: *mut c_void, _span: *const c_char, _value: f64) {
    PROGRESS_CALLS.fetch_add(1, Ordering::Relaxed);
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(fw_last_error_message()) }
        .to_string_lossy()
        .into_owned()
}

/// Take a `char **` result, free it, return the parsed JSON.
fn take_json(code: i32, out: *mut c_char, context: &str) -> serde_json::Value {
    assert_eq!(code, 0, "{context}: code {code}, error: {}", last_error());
    assert!(!out.is_null(), "{context}: success but NULL out_json");
    let text = unsafe { CStr::from_ptr(out) }
        .to_string_lossy()
        .into_owned();
    unsafe { fw_string_free(out) };
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{context}: unparseable JSON ({e})"))
}

/// Minimal RIFF reader for the fixture: 16-bit PCM, 16 kHz, mono → f32.
fn read_wav_16k_mono(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read jfk.wav");
    assert_eq!(&bytes[0..4], b"RIFF", "not a RIFF file");
    assert_eq!(&bytes[8..12], b"WAVE", "not a WAVE file");
    let mut at = 12usize;
    let mut data: Option<&[u8]> = None;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let size =
            u32::from_le_bytes(bytes[at + 4..at + 8].try_into().expect("chunk size")) as usize;
        let body = &bytes[at + 8..(at + 8 + size).min(bytes.len())];
        if id == b"fmt " {
            let channels = u16::from_le_bytes(body[2..4].try_into().expect("channels"));
            let rate = u32::from_le_bytes(body[4..8].try_into().expect("rate"));
            let bits = u16::from_le_bytes(body[14..16].try_into().expect("bits"));
            assert_eq!(
                (channels, rate, bits),
                (1, 16_000, 16),
                "fixture format drifted"
            );
        } else if id == b"data" {
            data = Some(body);
        }
        at += 8 + size + (size & 1);
    }
    let data = data.expect("no data chunk");
    data.chunks_exact(2)
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32_768.0)
        .collect()
}

fn stage(engine: *mut FwEngine, pcm: &[f32]) -> serde_json::Value {
    let mut out: *mut c_char = std::ptr::null_mut();
    let code = unsafe { fw_stage_pcm(engine, pcm.as_ptr(), pcm.len(), false, &raw mut out) };
    take_json(code, out, "fw_stage_pcm")
}

fn run(engine: *mut FwEngine, options: &str) -> (i32, Option<serde_json::Value>) {
    let options = CString::new(options).expect("options");
    let mut out: *mut c_char = std::ptr::null_mut();
    let code = unsafe { fw_run_prepared(engine, options.as_ptr(), &raw mut out) };
    if code == 0 {
        (0, Some(take_json(code, out, "fw_run_prepared")))
    } else {
        assert!(out.is_null(), "failure must not hand out a result");
        (code, None)
    }
}

fn live_decode(
    engine: *mut FwEngine,
    pcm: &[f32],
    options: &str,
) -> (i32, Option<serde_json::Value>) {
    let options = CString::new(options).expect("options");
    let mut out: *mut c_char = std::ptr::null_mut();
    let code = unsafe {
        fw_live_decode_pcm(
            engine,
            pcm.as_ptr(),
            pcm.len(),
            options.as_ptr(),
            &raw mut out,
        )
    };
    if code == 0 {
        (0, Some(take_json(code, out, "fw_live_decode_pcm")))
    } else {
        assert!(out.is_null(), "failure must not hand out a live result");
        (code, None)
    }
}

fn main() {
    // ── Contract stages (always run) ───────────────────────────────────────
    let version = unsafe { CStr::from_ptr(fw_version()) }.to_string_lossy();
    assert!(!version.is_empty());
    println!("fw-ios {version}");

    // NULL safety: every entry point must refuse, not crash.
    unsafe {
        assert!(fw_engine_open(std::ptr::null()).is_null());
        assert!(
            last_error().contains("fw_engine_open"),
            "error slot names the stage"
        );
        fw_engine_close(std::ptr::null_mut());
        assert_eq!(fw_engine_has_sortformer(std::ptr::null()), 0);
        assert_eq!(fw_engine_has_denoiser(std::ptr::null()), 0);
        let info = CStr::from_ptr(fw_engine_info_json(std::ptr::null()));
        assert_eq!(info.to_str().expect("utf8"), "{}");
        assert_eq!(
            fw_stage_pcm(
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                false,
                std::ptr::null_mut()
            ),
            2
        );
        assert_eq!(
            fw_run_prepared(std::ptr::null_mut(), std::ptr::null(), std::ptr::null_mut()),
            2
        );
        assert_eq!(
            fw_live_decode_pcm(
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            2
        );
        assert_eq!(
            fw_engine_load_sortformer(std::ptr::null_mut(), std::ptr::null(), std::ptr::null()),
            2
        );
        fw_string_free(std::ptr::null_mut());
        fw_reset_cancel();
    }
    println!("PASS null-safety + error slot");

    unsafe { fw_set_progress_callback(Some(count_progress), std::ptr::null_mut()) };

    // ── Model-gated stages ─────────────────────────────────────────────────
    let home = std::env::var("HOME").expect("HOME");
    let model = PathBuf::from(&home).join(".cache/franken_whisper/models/ggml-tiny.en.bin");
    if !model.is_file() {
        println!("SKIP model-gated stages (tiny.en missing)");
        return;
    }
    let wav = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/native/jfk2_tiled.bin");

    let model_c = CString::new(model.to_string_lossy().into_owned()).expect("path");
    let engine = unsafe { fw_engine_open(model_c.as_ptr()) };
    assert!(!engine.is_null(), "open tiny.en: {}", last_error());
    let info: serde_json::Value = serde_json::from_str(
        unsafe { CStr::from_ptr(fw_engine_info_json(engine)) }
            .to_str()
            .expect("utf8"),
    )
    .expect("info json");
    assert_eq!(
        info["multilingual"],
        serde_json::Value::Bool(false),
        "tiny.en is English-only"
    );
    assert!(
        PROGRESS_CALLS.load(Ordering::Relaxed) >= 3,
        "open must emit whisper:scan/weights/ready stage markers"
    );
    println!("PASS open + info: {info}");

    // File staging is an iOS-only lane; the host must refuse with code 5.
    {
        let bytes = [0u8; 4];
        let mut out: *mut c_char = std::ptr::null_mut();
        let code = unsafe {
            fw_stage_audio_file(
                engine,
                bytes.as_ptr(),
                bytes.len(),
                c"wav".as_ptr(),
                false,
                &raw mut out,
            )
        };
        assert_eq!(code, 5, "host fw_stage_audio_file must be unsupported");
        assert!(out.is_null());
    }

    // Run before staging: named refusal, code 4.
    let (code, _) = run(engine, "");
    assert_eq!(code, 4, "run without staged audio must be 4");
    assert!(last_error().contains("no audio prepared"));

    // Options validation: malformed JSON and unknown keys are usage errors.
    let mut pcm = read_wav_16k_mono(&wav);
    assert_eq!(pcm.len(), 2 * 11 * 16_000, "two 11-second JFK clips");
    pcm.truncate(11 * 16_000);

    // The native Live/Keyboard path calls this dedicated seam directly: a
    // mid-utterance step returns append-only commit fields plus a mutable
    // tail; endpoint close commits the remaining full-context transcript.
    let (code, _) = live_decode(engine, &pcm[..16_000.min(pcm.len())], r#"{"unknown":true}"#);
    assert_eq!(code, 2, "unknown live option keys must be rejected");
    let (code, _) = live_decode(
        engine,
        &pcm[..16_000.min(pcm.len())],
        r#"{"alignatt_holdback_ms":300001}"#,
    );
    assert_eq!(code, 4, "unbounded live holdback must be rejected");
    let (code, _) = live_decode(engine, &pcm, r#"{"alignatt_grain":"token"}"#);
    assert_eq!(code, 2, "unknown live commit grain must be rejected");
    let (code, live_step) = live_decode(engine, &pcm, "{}");
    assert_eq!(code, 0, "live step: {}", last_error());
    let live_step = live_step.expect("live step json");
    assert_eq!(live_step["end_of_utterance"], false);
    assert!(live_step["commit_text"].is_string());
    assert!(live_step["commit_tokens"].is_u64());
    assert!(live_step["holdback"].is_boolean());
    let (code, segment) = live_decode(engine, &pcm, r#"{"alignatt_grain":"segment"}"#);
    assert_eq!(code, 0, "segment preview: {}", last_error());
    assert_eq!(segment.as_ref(), Some(&live_step), "default grain changed");

    let (code, words) = live_decode(engine, &pcm, r#"{"alignatt_grain":"word"}"#);
    assert_eq!(code, 0, "word preview: {}", last_error());
    let words = words.expect("word preview json");
    assert_eq!(words["end_of_utterance"], false);
    let text = words["commit_text"].as_str().expect("word commit text");
    if text.is_empty() {
        assert!(words["commit_through_sec"].is_null(), "{words}");
    } else {
        let cut = words["commit_through_sec"]
            .as_f64()
            .expect("word commit time");
        assert!(cut > 0.0 && cut <= pcm.len() as f64 / 16_000.0, "{words}");
    }
    let (code, live_endpoint) = live_decode(engine, &pcm, r#"{"end_of_utterance":true}"#);
    assert_eq!(code, 0, "live endpoint: {}", last_error());
    let live_endpoint = live_endpoint.expect("live endpoint json");
    assert_eq!(live_endpoint["end_of_utterance"], true);
    assert_eq!(live_endpoint["dropped_windows"], 0);
    assert!(
        live_endpoint["commit_text"]
            .as_str()
            .unwrap_or("")
            .to_lowercase()
            .contains("country"),
        "endpoint transcript drifted: {live_endpoint}"
    );
    // A foreground reset cannot revive a cancelled quality pass. Conversely a
    // fresh quality pass can still decode when the foreground flag is set.
    let cancelled = fw_live_cancel_create();
    let independent = fw_live_cancel_create();
    let options = c"{\"alignatt_grain\":\"word\",\"end_of_utterance\":true}";
    let mut out = std::ptr::null_mut();
    unsafe {
        fw_live_cancel_request(cancelled);
        fw_reset_cancel();
        assert!(fw_live_cancel_requested(cancelled));
        assert!(!fw_live_cancel_requested(independent));
        let code = fw_live_decode_pcm_with_cancel(
            engine,
            pcm.as_ptr(),
            pcm.len(),
            options.as_ptr(),
            cancelled,
            &raw mut out,
        );
        assert_eq!(code, 6);
        assert!(out.is_null());
        fw_live_cancel_free(cancelled);
    }
    fw_request_cancel();
    let code = unsafe {
        fw_live_decode_pcm_with_cancel(
            engine,
            pcm.as_ptr(),
            pcm.len(),
            options.as_ptr(),
            independent,
            &raw mut out,
        )
    };
    fw_reset_cancel();
    unsafe { fw_live_cancel_free(independent) };
    let word_endpoint = take_json(code, out, "independently cancellable live endpoint");
    assert_eq!(
        word_endpoint["commit_text"], live_endpoint["commit_text"],
        "endpoint grain parity"
    );

    // One utterance word by word, as the app drives it: every call takes the
    // audio from the start and the previous call's committed_words. Nothing
    // may be repeated or left out.
    let (code, _) = live_decode(
        engine,
        &pcm,
        r#"{"committed_words":{"units":[],"through_sec":0.0}}"#,
    );
    assert_eq!(
        code, 4,
        "segment grain must refuse words it would not honor"
    );
    let mut state = serde_json::Value::Null;
    let mut spoken = String::new();
    let mut commits = 0;
    for end in (1..=11).map(|second| second * 16_000) {
        let last = end == pcm.len();
        let options = serde_json::json!({
            "alignatt_grain": "word", "committed_words": state, "end_of_utterance": last,
        });
        let (code, step) = live_decode(engine, &pcm[..end], &options.to_string());
        assert_eq!(code, 0, "word step: {}", last_error());
        let mut step = step.expect("word step json");
        let fresh = step["commit_text"].as_str().expect("commit text");
        commits += usize::from(!fresh.is_empty() && !last);
        spoken = format!("{spoken} {fresh}");
        state = step["committed_words"].take();
    }
    let words = |text: &str| -> Vec<String> {
        text.split_whitespace()
            .map(|word| word.trim_matches(|c: char| !c.is_alphanumeric()))
            .filter(|word| !word.is_empty())
            .map(str::to_lowercase)
            .collect()
    };
    assert_eq!(
        words(&spoken),
        words(live_endpoint["commit_text"].as_str().expect("text")),
        "words committed one by one"
    );
    assert!(commits >= 3, "only {commits} commits before the endpoint");
    println!("PASS live AlignAtt segment + word previews, word-by-word commits, endpoint parity");

    fw_request_cancel();
    let mut cancelled_out = std::ptr::null_mut();
    let code = unsafe {
        fw_stage_pcm(
            engine,
            pcm.as_ptr(),
            pcm.len(),
            false,
            &raw mut cancelled_out,
        )
    };
    assert_eq!(code, 6, "staging should honor host cancellation");
    assert!(cancelled_out.is_null());
    fw_reset_cancel();
    let (code, _) = run(engine, "{}");
    assert_eq!(code, 4, "cancelled PCM should not have been staged");

    let staged = stage(engine, &pcm);
    println!("PASS stage: {staged}");
    let (code, _) = run(engine, "{not json");
    assert_eq!(code, 2, "malformed options must be 2");
    let (code, _) = run(engine, r#"{"beam_widthhh": 3}"#);
    assert_eq!(code, 2, "unknown option keys must be rejected");

    // Fail-fast ordering: diarize without a diarizer refuses BEFORE the
    // decode and must NOT consume the staged PCM…
    let (code, _) = run(engine, r#"{"diarize": true}"#);
    assert_eq!(code, 4, "diarize without diarizer must be 4");
    assert!(last_error().contains("no diarizer loaded"));
    // …so this plain run works without re-staging and yields the transcript.
    let (code, result) = run(engine, "{}");
    assert_eq!(code, 0, "plain run: {}", last_error());
    let result = result.expect("result json");
    let transcript = result["segments"]
        .as_array()
        .expect("segments array")
        .iter()
        .map(|s| s["text"].as_str().unwrap_or(""))
        .collect::<String>()
        .to_lowercase();
    assert!(
        transcript.contains("country"),
        "jfk transcript drifted: {transcript:?}"
    );
    assert!(result["diarization_error"].is_null());
    assert!(result["words"].is_null(), "words absent unless requested");
    println!("PASS transcribe: {transcript:?}");

    // No-timestamp decoding advances a full 30-second window even though
    // this recording ends at 11 seconds. Word alignment must use real audio.
    stage(engine, &pcm);
    let (code, aligned) = run(engine, r#"{"timestamps":false,"word_timestamps":true}"#);
    assert_eq!(code, 0, "word-aligned run: {}", last_error());
    let aligned = aligned.expect("word-aligned result");
    let words = aligned["words"]
        .as_array()
        .expect("word lists")
        .iter()
        .flat_map(|segment| segment.as_array().expect("segment words"))
        .collect::<Vec<_>>();
    assert!(words.len() >= 10, "JFK speech must have timed words");
    let duration = pcm.len() as f64 / 16_000.0;
    for word in words {
        let start = word["start_sec"].as_f64().expect("word start");
        let end = word["end_sec"].as_f64().expect("word end");
        assert!(
            0.0 <= start && start <= end && end <= duration,
            "word extends into padded audio: {word} (duration {duration})"
        );
    }
    println!("PASS word timestamps stay within the actual recording");

    // Cancellation: sticky flag aborts the next run with code 6.
    stage(engine, &pcm);
    fw_request_cancel();
    let (code, _) = run(engine, "{}");
    assert_eq!(
        code,
        6,
        "cancelled run must be 6, got error: {}",
        last_error()
    );
    fw_reset_cancel();

    // ── Diarizer-gated stage ───────────────────────────────────────────────
    let sf = PathBuf::from(&home)
        .join(".cache/franken_whisper/models/sortformer/sortformer-v2.1-f32-v1");
    let receipt = sf.join("conversion-receipt.json");
    let package = sf.join("weights.safetensors");
    if receipt.is_file() && package.is_file() {
        let receipt_c = CString::new(receipt.to_string_lossy().into_owned()).expect("path");
        let package_c = CString::new(package.to_string_lossy().into_owned()).expect("path");
        let code =
            unsafe { fw_engine_load_sortformer(engine, receipt_c.as_ptr(), package_c.as_ptr()) };
        assert_eq!(code, 0, "sortformer load: {}", last_error());
        assert_eq!(unsafe { fw_engine_has_sortformer(engine) }, 1);

        stage(engine, &pcm);
        let (code, result) = run(engine, r#"{"diarize": true, "word_timestamps": true}"#);
        assert_eq!(code, 0, "diarized run: {}", last_error());
        let result = result.expect("result json");
        assert!(
            result["diarization_error"].is_null(),
            "clean fixture must diarize"
        );
        let turns = result["turns"].as_array().expect("turns").len();
        let runs = result["speaker_segments"]
            .as_array()
            .expect("speaker runs")
            .len();
        let words: usize = result["words"]
            .as_array()
            .expect("words present when requested")
            .iter()
            .map(|w| w.as_array().map_or(0, Vec::len))
            .sum();
        assert!(turns >= 1, "one speaker, at least one turn");
        assert!(runs >= 1, "at least one attributed run");
        assert!(words >= 10, "jfk has ~22 timed words, got {words}");
        println!("PASS diarize+words: {turns} turn(s), {runs} run(s), {words} word(s)");
    } else {
        println!("SKIP diarizer stage (sortformer package missing)");
    }

    unsafe { fw_engine_close(engine) };
    println!("SMOKE OK");
}
