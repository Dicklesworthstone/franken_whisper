//! End-to-end tests of `fw robot listen` (bd-rt-e2e-0zo5): the real binary
//! over a public clip, its stdout held to the event contract. Most sessions
//! run faster than real time, so no result depends on the clock.
//!
//! Without the model packages a test prints SKIP and passes: read the output
//! (`--nocapture`) before taking a green run for proof. Persistence has its
//! own file, `listen_persist_tests.rs`.

use std::io::{BufRead, BufReader, Read as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use franken_whisper::robot::{NdjsonStreamValidator, StreamOutcome};

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The audio fixture: gitignored (no media in the repo) and provisioned with
/// the model by `scripts/fetch_test_models.sh`; called only past the gates.
fn jfk_wav() -> PathBuf {
    let path = manifest_dir()
        .join("tests")
        .join("fixtures")
        .join("native")
        .join("jfk.wav");
    assert!(
        path.is_file(),
        "{} is missing: run scripts/fetch_test_models.sh (it fetches the pinned whisper.cpp sample)",
        path.display()
    );
    path
}

fn fast_model_ready() -> bool {
    static READY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *READY.get_or_init(|| {
        franken_whisper::model_distribution::resolve_cached_fast_lane_with_cancel(
            franken_whisper::model_distribution::FastLaneModel::TinyEn,
            || false,
        )
        .is_ok()
    })
}

fn quality_model_ready() -> bool {
    static READY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *READY.get_or_init(|| {
        franken_whisper::model_distribution::resolve_cached_whisper_with_cancel(|| false).is_ok()
    })
}

/// Model gate: both lanes authenticate through the same compiled package
/// trust roots used by the listen binary. Returns `false` after printing a
/// SKIP line when either package is missing or corrupt.
fn require_both_models() -> bool {
    let fast_ok = fast_model_ready();
    let quality_ok = quality_model_ready();
    if !fast_ok || !quality_ok {
        eprintln!(
            "SKIP confirm_lane_e2e: missing model package(s) \
             (tiny.en={fast_ok}, large-v3-turbo={quality_ok}); \
             install with `fw pull tiny-en` / `fw pull whisper`"
        );
        return false;
    }
    true
}

fn require_fast_model() -> bool {
    if !fast_model_ready() {
        eprintln!("SKIP confirm_lane_e2e: tiny.en package missing (`fw pull tiny-en`)");
        return false;
    }
    true
}

/// Robot mode's stdout is one JSON event a line and nothing else.
fn robot_event(line: &str) -> serde_json::Value {
    serde_json::from_str(line)
        .unwrap_or_else(|error| panic!("robot stdout line is not JSON ({error}): {line:?}"))
}

/// The production producer and receiver share an OS pipe. This gate uses the
/// authenticated fast model and the shared invariant validator, so a transport
/// implementation that drops committed text or lifecycle events fails here.
#[test]
fn live_listen_tty_relay_round_trips_through_the_receiver_cli() {
    if !require_fast_model() {
        return;
    }
    let mut sender = Command::new(env!("CARGO_BIN_EXE_fw"))
        .args([
            "robot",
            "listen",
            "--tty-frames",
            "--source",
            "file-replay",
            "--input",
        ])
        .arg(jfk_wav())
        .args([
            "--fast-model",
            "tiny.en",
            "--language",
            "en",
            "--quality-model",
            "none",
            "--no-persist",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn live TTY producer");
    let stderr = sender.stderr.take().expect("sender stderr");
    let stderr_handle = std::thread::spawn(move || {
        let mut tail = std::collections::VecDeque::new();
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            tail.push_back(line);
            if tail.len() > 40 {
                tail.pop_front();
            }
        }
        tail.into_iter().collect::<Vec<_>>().join("\n")
    });
    let restored = Command::new(env!("CARGO_BIN_EXE_fw"))
        .args(["tty-audio", "decode-transcript"])
        .stdin(sender.stdout.take().expect("sender stdout pipe"))
        .output()
        .expect("run transcript receiver");
    let sender_status = sender.wait().expect("wait producer");
    let sender_stderr = stderr_handle.join().expect("stderr reader");
    assert!(sender_status.success(), "producer failed: {sender_stderr}");
    assert!(
        restored.status.success(),
        "receiver failed: {}",
        String::from_utf8_lossy(&restored.stderr)
    );
    let events: Vec<serde_json::Value> = String::from_utf8(restored.stdout)
        .expect("UTF-8 events")
        .lines()
        .map(|line| serde_json::from_str(line).expect("restored robot JSON"))
        .collect();
    NdjsonStreamValidator::new(StreamOutcome::Success)
        .validate(&events)
        .expect("real-model TTY round trip must retain the complete listen contract");
    assert!(
        events
            .iter()
            .any(|event| event["event"] == "transcript.delta"),
        "a relay must carry real committed speech, not only lifecycle frames"
    );
}

/// Read a session to its end: (events, exit code, stderr). Both streams are
/// kept in files; the test harness shows where only when the test fails.
fn finish_listen(mut child: Child) -> (Vec<serde_json::Value>, i32, String) {
    let mut stderr = child.stderr.take().expect("piped stderr");
    // On its own thread, so the child never blocks on a full pipe.
    let stderr = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stderr.read_to_end(&mut bytes);
        String::from_utf8_lossy(&bytes).into_owned()
    });
    let deadline = Instant::now() + Duration::from_secs(600);
    let mut timed_out = false;
    let mut lines = Vec::new();
    for line in BufReader::new(child.stdout.take().expect("piped stdout"))
        .lines()
        .map_while(Result::ok)
    {
        lines.push(line);
        if Instant::now() > deadline {
            timed_out = true;
            let _ = child.kill();
            break;
        }
    }
    let status = child.wait().expect("wait for fw");
    let stderr = stderr.join().expect("stderr reader");

    let test = std::thread::current();
    let kept = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("listen-e2e")
        .join(test.name().unwrap_or("main"));
    std::fs::create_dir_all(&kept).expect("create the folder for the streams");
    std::fs::write(kept.join("stdout.ndjson"), lines.join("\n")).expect("keep stdout");
    std::fs::write(kept.join("stderr.txt"), &stderr).expect("keep stderr");
    eprintln!("stdout.ndjson and stderr.txt are in {}", kept.display());

    assert!(!timed_out, "fw robot listen exceeded 600 s");
    let events = lines.iter().map(|line| robot_event(line)).collect();
    (events, status.code().unwrap_or(-1), stderr)
}

/// Run `fw robot listen` over the fixture, as fast as it goes and without
/// writing to a run database.
fn run_listen(extra_args: &[&str]) -> (Vec<serde_json::Value>, i32, String) {
    finish_listen(
        Command::new(env!("CARGO_BIN_EXE_fw"))
            .args(["robot", "listen", "--source", "file-replay", "--input"])
            .arg(jfk_wav())
            .arg("--no-persist")
            .args(extra_args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn fw robot listen"),
    )
}

fn verdict_event_ids(events: &[serde_json::Value]) -> Vec<u32> {
    events
        .iter()
        .filter(|e| {
            matches!(
                e.get("event").and_then(|v| v.as_str()),
                Some("transcript.confirm") | Some("transcript.correct")
            )
        })
        .filter_map(|e| e.get("utterance_id").and_then(|v| v.as_u64()))
        .map(|id| id as u32)
        .collect()
}

/// The dual-model contract: tiny.en fast lane + large-v3-turbo confirm lane
/// over the JFK fixture. The stream must satisfy the full 1.1.0 listen
/// contract, carry at least one verdict, key every verdict to an
/// already-closed utterance (validator-enforced ordering), and reconcile
/// verdict counts with the final session_stats.
#[test]
fn confirm_lane_e2e_turbo_verifies_fast_lane_utterances() {
    if !require_both_models() {
        return;
    }
    let (events, code, stderr) = run_listen(&[
        "--fast-model",
        "tiny.en",
        "--language",
        "en",
        "--quality-model",
        "large-v3-turbo",
        "--policy",
        "alignatt",
        // No --confirm-drain-sec: unpaced replay drains the confirm lane to
        // idle (bd-fdk6), so every verdict lands however slow the host is.
    ]);
    assert_eq!(code, 0, "listen session must exit 0; stderr:\n{stderr}");
    NdjsonStreamValidator::new(StreamOutcome::Success)
        .validate(&events)
        .expect("confirm-lane stream must satisfy the listen contract");

    let verdicts = verdict_event_ids(&events);
    assert!(
        !verdicts.is_empty(),
        "expected at least one transcript.confirm/correct from the turbo lane"
    );

    // Every verdict carries the full payload contract.
    for event in events.iter().filter(|e| {
        matches!(
            e.get("event").and_then(|v| v.as_str()),
            Some("transcript.confirm") | Some("transcript.correct")
        )
    }) {
        assert!(
            event
                .get("quality_model_id")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty()),
            "verdict must name its quality model: {event}"
        );
        assert!(
            event
                .get("drift")
                .and_then(|d| d.get("wer_approx"))
                .and_then(|v| v.as_f64())
                .is_some(),
            "verdict must carry drift.wer_approx: {event}"
        );
        assert!(
            event.get("latency_ms").and_then(|v| v.as_u64()).is_some(),
            "verdict must carry latency_ms: {event}"
        );
        if event.get("event").and_then(|v| v.as_str()) == Some("transcript.correct") {
            assert!(
                event
                    .get("segments")
                    .and_then(|v| v.as_array())
                    .is_some_and(|a| !a.is_empty()),
                "correct verdict must carry the quality segments: {event}"
            );
            assert!(
                event.get("correction_id").is_some(),
                "correct verdict must carry correction_id: {event}"
            );
        }
    }

    // session_stats reconciliation: emitted verdict counts must equal the
    // number of verdict events observed on the stream.
    let final_stats = events
        .iter()
        .rev()
        .find(|e| e.get("event").and_then(|v| v.as_str()) == Some("listen.session_stats"))
        .expect("success stream ends with session_stats");
    let confirmations = final_stats
        .get("confirmations_emitted")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let corrections = final_stats
        .get("corrections_emitted")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    assert_eq!(
        usize::try_from(confirmations + corrections).unwrap_or(0),
        verdicts.len(),
        "stats verdict counts must reconcile with emitted events"
    );
}

/// `--quality-model none` opts out: zero verdict events, contract intact.
#[test]
fn confirm_lane_e2e_quality_model_none_emits_zero_verdicts() {
    if !require_fast_model() {
        return;
    }
    let (events, code, stderr) = run_listen(&[
        "--fast-model",
        "tiny.en",
        "--language",
        "en",
        "--quality-model",
        "none",
        "--policy",
        "alignatt",
    ]);
    assert_eq!(code, 0, "listen session must exit 0; stderr:\n{stderr}");
    NdjsonStreamValidator::new(StreamOutcome::Success)
        .validate(&events)
        .expect("fast-only stream must satisfy the listen contract");
    let verdicts = verdict_event_ids(&events);
    assert!(
        verdicts.is_empty(),
        "quality-model none must emit zero confirm/correct events, got {verdicts:?}"
    );
    let final_stats = events
        .iter()
        .rev()
        .find(|e| e.get("event").and_then(|v| v.as_str()) == Some("listen.session_stats"))
        .expect("success stream ends with session_stats");
    assert_eq!(
        final_stats
            .get("confirmations_emitted")
            .and_then(|v| v.as_u64()),
        Some(0)
    );
    assert_eq!(
        final_stats
            .get("corrections_emitted")
            .and_then(|v| v.as_u64()),
        Some(0)
    );
}

/// Opt-in word-grain mode keeps the existing robot transcript contract.
#[test]
fn word_grain_e2e_preserves_the_append_only_listen_contract() {
    if !require_fast_model() {
        return;
    }
    let (events, code, stderr) = run_listen(&[
        "--fast-model",
        "tiny.en",
        "--language",
        "en",
        "--quality-model",
        "none",
        "--policy",
        "alignatt",
        "--alignatt-grain",
        "word",
        "--realtime-pace",
    ]);
    assert_eq!(code, 0, "word-grain listen failed: {stderr}");
    NdjsonStreamValidator::new(StreamOutcome::Success)
        .validate(&events)
        .expect("word-grain deltas reconstruct each final utterance exactly");
    assert_eq!(events[0]["policy"], "alignatt-word");
    assert!(events.iter().any(|event| {
        event["event"] == "transcript.delta"
            && event["text"]
                .as_str()
                .is_some_and(|text| !text.trim().is_empty())
    }));
}

/// LocalAgreement-2 fallback policy (bd-rt-local-agreement-l5x8): the
/// stream must be contract-valid and append-only, and session_start must
/// announce the policy so agents can tell lanes apart. Event SHAPES are
/// identical to AlignAtt — that is the contract.
#[test]
fn local_agreement_e2e_stream_is_contract_valid_and_labeled() {
    if !require_fast_model() {
        return;
    }
    for policy in ["local-agreement", "local-agreement-word"] {
        let (events, code, stderr) = run_listen(&[
            "--fast-model",
            "tiny.en",
            "--language",
            "en",
            "--quality-model",
            "none",
            "--policy",
            policy,
        ]);
        assert_eq!(code, 0, "{policy} listen session failed: {stderr}");
        NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .expect("local-agreement stream must satisfy the listen contract");
        assert_eq!(events[0]["policy"], policy);
    }
}

#[test]
fn unpaced_replay_publishes_partials_on_the_audio_step_clock() {
    if !require_fast_model() {
        return;
    }
    let (events, code, stderr) = run_listen(&[
        "--fast-model",
        "tiny.en",
        "--language",
        "en",
        "--quality-model",
        "none",
        "--no-vad",
        "--policy",
        "endpoint-commit",
        "--step-ms",
        "2000",
    ]);
    assert_eq!(code, 0, "unpaced replay failed: {stderr}");
    NdjsonStreamValidator::new(StreamOutcome::Success)
        .validate(&events)
        .expect("unpaced replay must satisfy the listen contract");
    let partial_ends: Vec<f64> = events
        .iter()
        .filter(|event| event["event"] == "transcript.partial")
        .map(|event| event["end_sec"].as_f64().expect("partial end time"))
        .collect();
    // At 16 kHz mono the fixture reader delivers exactly two seconds of
    // source audio per full read. A fast host previously produced at most
    // its initial preview while the remaining audio raced past the deadline.
    assert!(
        partial_ends.len() >= 2,
        "expected multiple spoken previews: {partial_ends:?}"
    );
    assert!(
        partial_ends
            .iter()
            .all(|end| *end > 0.0 && end % 2.0 == 0.0)
    );
}

/// Word error rate of `hypothesis` against `reference` after lowercasing and
/// stripping punctuation (word-level Levenshtein / reference length).
fn normalized_wer(reference: &str, hypothesis: &str) -> f64 {
    let words = |text: &str| -> Vec<String> {
        text.split_whitespace()
            .map(|word| {
                word.chars()
                    .filter(|ch| ch.is_alphanumeric() || *ch == '\'')
                    .collect::<String>()
                    .to_lowercase()
            })
            .filter(|word| !word.is_empty())
            .collect()
    };
    let reference = words(reference);
    let hypothesis = words(hypothesis);
    let mut previous: Vec<usize> = (0..=hypothesis.len()).collect();
    for (i, ref_word) in reference.iter().enumerate() {
        let mut current = vec![i + 1; hypothesis.len() + 1];
        for (j, hyp_word) in hypothesis.iter().enumerate() {
            let substitution = previous[j] + usize::from(ref_word != hyp_word);
            current[j + 1] = substitution.min(previous[j + 1] + 1).min(current[j] + 1);
        }
        previous = current;
    }
    previous[hypothesis.len()] as f64 / reference.len().max(1) as f64
}

const JFK_REFERENCE: &str = "And so my fellow Americans, ask not what your country can do \
                             for you, ask what you can do for your country.";

/// Declared live-transcript quality bound for the tiny.en fast lane on JFK:
/// every emission policy must keep the whole speech. Dropping one phrase
/// (e.g. "what your country can do", 5 of 22 words, the onset regression the
/// voiced-density VAD fixed) costs far more than this bound allows.
const JFK_LIVE_WER_BOUND: f64 = 0.15;

#[test]
fn live_transcript_keeps_all_speech_for_every_policy() {
    if !require_fast_model() {
        return;
    }
    for policy in ["alignatt", "local-agreement", "endpoint-commit"] {
        let (events, code, stderr) = run_listen(&[
            "--fast-model",
            "tiny.en",
            "--language",
            "en",
            "--quality-model",
            "none",
            "--policy",
            policy,
        ]);
        assert_eq!(code, 0, "{policy}: listen must exit 0; stderr:\n{stderr}");
        NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .unwrap_or_else(|error| panic!("{policy}: contract violation: {error:?}"));
        let committed = events
            .iter()
            .filter(|e| e.get("event").and_then(|v| v.as_str()) == Some("utterance_end"))
            .filter_map(|e| e.get("text").and_then(|v| v.as_str()))
            .collect::<Vec<_>>()
            .join(" ");
        let wer = normalized_wer(JFK_REFERENCE, &committed);
        assert!(
            wer <= JFK_LIVE_WER_BOUND,
            "{policy}: live WER {wer:.3} exceeds {JFK_LIVE_WER_BOUND}: {committed:?}"
        );
    }
}

/// Spawn `fw robot listen --source stdin-pcm` (tiny.en, no confirm lane, no
/// persistence) and hand stdin to `feed`, which owns writing and closing it.
/// Returns (events, exit code, wall seconds).
fn run_stdin_listen(
    extra_args: &[&str],
    feed: impl FnOnce(std::process::ChildStdin) + Send + 'static,
) -> (Vec<serde_json::Value>, i32, f64) {
    let started = Instant::now();
    let mut child = Command::new(env!("CARGO_BIN_EXE_fw"))
        .args(["robot", "listen", "--source", "stdin-pcm"])
        .args(["--fast-model", "tiny.en", "--language", "en"])
        .args(["--quality-model", "none", "--no-persist"])
        .args(extra_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn fw robot listen");
    let stdin = child.stdin.take().expect("piped stdin");
    let feeder = std::thread::spawn(move || feed(stdin));
    let (events, code, _) = finish_listen(child);
    feeder.join().expect("stdin feeder");
    (events, code, started.elapsed().as_secs_f64())
}

/// The fixture's samples: 16 kHz mono s16le.
fn jfk_pcm() -> Vec<u8> {
    let mut wav = std::fs::read(jfk_wav()).expect("read jfk.wav");
    let data = wav
        .windows(4)
        .position(|chunk| chunk == b"data")
        .expect("jfk.wav has a data chunk")
        + 8;
    wav.split_off(data)
}

/// bd-rt-e2e-0zo5: the stream ends while someone is talking ("ask what you |
/// can do"). What was heard is still written, up to the last sample.
#[test]
fn speech_cut_off_by_the_end_of_the_stream_is_still_written() {
    if !require_fast_model() {
        return;
    }
    let mut pcm = jfk_pcm();
    pcm.truncate(9 * 32_000);
    let (events, code, _) = run_stdin_listen(&[], move |mut stdin| {
        use std::io::Write as _;
        let _ = stdin.write_all(&pcm);
    });
    assert_eq!(code, 0, "{events:?}");
    NdjsonStreamValidator::new(StreamOutcome::Success)
        .validate(&events)
        .unwrap_or_else(|error| panic!("{error}"));
    let last = events
        .iter()
        .rfind(|event| event["event"] == "utterance_end")
        .unwrap_or_else(|| panic!("no utterance: {events:?}"));
    assert_eq!(last["reason"], "session_end", "{last}");
    assert_eq!(last["t1_sec"], 9.0_f64, "{last}");
    let text = last["text"].as_str().unwrap_or_default().to_lowercase();
    assert!(text.contains("ask what"), "{last}");
}

/// bd-rt-e2e-0zo5: `--no-partials` leaves out the previews and nothing else.
#[test]
fn no_partials_leaves_the_final_text_as_it_was() {
    if !require_fast_model() {
        return;
    }
    let run = |flags: &[&str]| {
        let mut args = vec!["--fast-model", "tiny.en", "--language", "en"];
        args.extend(["--quality-model", "none"]);
        args.extend(flags);
        let (events, code, stderr) = run_listen(&args);
        assert_eq!(code, 0, "{flags:?}: {stderr}");
        NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&events)
            .unwrap_or_else(|error| panic!("{flags:?}: {error}"));
        events
    };
    let texts = |events: &[serde_json::Value], kind: &str| -> Vec<String> {
        events
            .iter()
            .filter(|event| event["event"] == kind)
            .filter_map(|event| event["text"].as_str().map(str::to_owned))
            .collect()
    };
    let with = run(&[]);
    let without = run(&["--no-partials"]);
    assert!(!texts(&with, "transcript.partial").is_empty());
    assert!(texts(&without, "transcript.partial").is_empty());
    for kind in ["transcript.delta", "utterance_end"] {
        let expected = texts(&with, kind);
        assert!(!expected.is_empty(), "{with:?}");
        assert_eq!(texts(&without, kind), expected);
    }
}

/// bd-rt-e2e-0zo5: `--no-vad` keeps a recording in one utterance, pauses
/// included, from its first sample to its last.
#[test]
fn no_vad_makes_the_recording_one_utterance() {
    if !require_fast_model() {
        return;
    }
    let (events, code, _) = run_stdin_listen(&["--no-vad"], |mut stdin| {
        use std::io::Write as _;
        let _ = stdin.write_all(&jfk_pcm());
    });
    assert_eq!(code, 0, "{events:?}");
    NdjsonStreamValidator::new(StreamOutcome::Success)
        .validate(&events)
        .unwrap_or_else(|error| panic!("{error}"));
    let ends: Vec<_> = events
        .iter()
        .filter(|event| event["event"] == "utterance_end")
        .collect();
    let [end] = ends[..] else {
        panic!("expected one utterance: {ends:?}");
    };
    assert_eq!(end["reason"], "session_end");
    assert_eq!(end["t0_sec"], 0.0_f64, "{end}");
    assert_eq!(end["t1_sec"], 11.0_f64, "{end}");
    let text = end["text"].as_str().unwrap_or_default().to_lowercase();
    assert!(
        text.contains("fellow americans") && text.contains("for your country"),
        "{end}"
    );
}

/// bd-obl5: a microphone name that does not exist is the caller's to fix, so
/// the session ends with the names that do. macOS must say so by itself: its
/// ffmpeg fallback looked for a camera of that name.
#[test]
fn a_missing_microphone_ends_the_session_with_the_ones_that_exist() {
    if !require_fast_model() {
        return;
    }
    let backend = if cfg!(target_os = "macos") {
        "auto"
    } else {
        "cpal"
    };
    let (events, code, stderr) = finish_listen(
        Command::new(env!("CARGO_BIN_EXE_fw"))
            .args(["robot", "listen", "--no-persist"])
            .args(["--fast-model", "tiny.en", "--language", "en"])
            .args(["--quality-model", "none", "--capture-backend", backend])
            .args(["--mic-device", "Imaginary USB Mic 9000"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn fw robot listen"),
    );
    assert_eq!(code, 1, "{events:?}\n{stderr}");
    let [error] = &events[..] else {
        panic!("expected only the error: {events:?}");
    };
    assert_eq!(error["event"], "run_error");
    assert_eq!(error["code"], "FW-INVALID-REQUEST", "{error}");
    let message = error["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("Imaginary USB Mic 9000") && message.contains("available input devices"),
        "{error}"
    );
}

/// bd-rt-e2e-0zo5 error path: a stdin stream that ends inside a PCM frame is
/// malformed input, not a clean end of session.
#[test]
fn stdin_pcm_ending_inside_a_sample_fails_the_session() {
    if !require_fast_model() {
        return;
    }
    let (events, code, _) =
        run_stdin_listen(&["--no-vad", "--stdin-rate", "48000"], |mut stdin| {
            use std::io::Write as _;
            // 0.5 s of 48 kHz s16le silence plus half a sample. Disabling VAD
            // makes the complete frames an open utterance independently of WER.
            let mut bytes = vec![0_u8; 48_000];
            bytes.push(0x7f);
            let _ = stdin.write_all(&bytes);
            // Dropping stdin closes the pipe: EOF lands mid-sample.
        });
    assert_ne!(code, 0, "a torn PCM stream must not exit successfully");
    let error = events
        .iter()
        .find(|event| event["event"] == "run_error")
        .unwrap_or_else(|| panic!("expected run_error, got {events:?}"));
    assert_eq!(events.last(), Some(error), "run_error must be terminal");
    let ended = events
        .iter()
        .find(|event| event["event"] == "utterance_end")
        .unwrap_or_else(|| panic!("valid PCM must close before the error: {events:?}"));
    assert_eq!(ended["reason"], "session_end");
    let through = ended["t1_sec"].as_f64().expect("utterance audio end");
    assert!(
        (0.5..0.51).contains(&through),
        "valid resampled audio ended at {through}"
    );
    let message = error["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("incomplete PCM frame") || message.contains("trailing byte"),
        "{message}"
    );
    assert!(
        !events
            .iter()
            .any(|event| event["event"] == "listen.session_stats" && event["final"] == true),
        "a failed session must not also report a successful final stats event"
    );
}

/// bd-rt-e2e-0zo5: `--max-seconds` bounds an endless live stream, measured
/// from capture start (model load excluded), and ends the session cleanly.
#[test]
fn max_seconds_bounds_an_endless_stdin_stream() {
    if !require_fast_model() {
        return;
    }
    let (events, code, wall_sec) = run_stdin_listen(&["--max-seconds", "2"], |mut stdin| {
        use std::io::Write as _;
        // 100 ms chunks of silence until the session closes the pipe (or a
        // generous safety cap, so a regression cannot hang the suite).
        let chunk = vec![0_u8; 3_200];
        for _ in 0..3_000 {
            if stdin.write_all(&chunk).is_err() {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    });
    assert_eq!(
        code, 0,
        "a time-bounded session ends successfully: {events:?}"
    );
    let final_stats = events
        .iter()
        .find(|event| event["event"] == "listen.session_stats" && event["final"] == true)
        .unwrap_or_else(|| panic!("expected final stats, got {events:?}"));
    let audio_sec = final_stats["audio_sec"].as_f64().expect("audio_sec");
    assert!(
        audio_sec >= 1.5,
        "the budget must cover listening time, not model load: audio_sec={audio_sec}"
    );
    assert!(
        wall_sec < 240.0,
        "session must end near its budget: {wall_sec:.1}s"
    );
}

/// bd-rt-e2e-0zo5: Ctrl-C is how a microphone session usually ends. Pressed
/// while someone is talking, it commits the words heard so far, closes the
/// stream like any other session, and exits 130 with the pipe still open.
#[cfg(unix)]
#[test]
fn ctrl_c_mid_speech_commits_the_words_heard_so_far() {
    use std::io::Write as _;

    if !require_fast_model() {
        return;
    }
    let pcm = jfk_pcm();
    let mut child = Command::new(env!("CARGO_BIN_EXE_fw"))
        .args(["robot", "listen", "--source", "stdin-pcm"])
        .args(["--fast-model", "tiny.en", "--language", "en"])
        .args(["--quality-model", "none", "--no-persist"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn fw robot listen");
    let mut stdin = child.stdin.take().expect("piped stdin");
    let (stop_feed, feed_stopped) = std::sync::mpsc::channel::<()>();
    let feeder = std::thread::spawn(move || {
        // The clip over and over at real speed, so the session does not end by
        // itself. The cap of five minutes keeps a regression from hanging the
        // suite: the session then exits 0 and the test fails.
        for chunk in pcm.chunks(3_200).cycle().take(3_000) {
            if stdin.write_all(chunk).is_err()
                || feed_stopped.recv_timeout(Duration::from_millis(100))
                    != Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            {
                return;
            }
        }
    });

    let pid = child.id().to_string();
    let first_word = |text: &serde_json::Value| -> Option<String> {
        text.as_str()?
            .split(|c: char| !c.is_alphanumeric())
            .find(|word| !word.is_empty())
            .map(str::to_lowercase)
    };
    let mut events = Vec::new();
    // The open utterance at Ctrl-C and the first word it shows as not final.
    let mut pending: Option<(serde_json::Value, String)> = None;
    for line in BufReader::new(child.stdout.take().expect("piped stdout"))
        .lines()
        .map_while(Result::ok)
    {
        let event = robot_event(&line);
        if pending.is_none()
            && event["event"] == "transcript.partial"
            && let Some(word) = first_word(&event["text"])
        {
            let status = Command::new("kill")
                .args(["-INT", &pid])
                .status()
                .expect("invoke kill -INT");
            assert!(status.success(), "deliver SIGINT");
            pending = Some((event["utterance_id"].clone(), word));
        }
        events.push(event);
    }
    let code = child.wait().expect("wait for fw").code();
    drop(stop_feed);
    feeder.join().expect("stdin feeder");

    let (utterance, word) = pending.unwrap_or_else(|| panic!("no partial text: {events:?}"));
    assert_eq!(code, Some(130), "Ctrl-C exits 130: {events:?}");
    NdjsonStreamValidator::new(StreamOutcome::Success)
        .validate(&events)
        .unwrap_or_else(|err| panic!("{err}: {events:?}"));
    let committed: String = events
        .iter()
        .filter(|event| event["event"] == "transcript.delta" && event["utterance_id"] == utterance)
        .filter_map(|event| event["text"].as_str())
        .collect();
    assert!(
        committed.to_lowercase().contains(&word),
        "`{word}` was shown but not committed: {events:?}"
    );
}

#[test]
fn normalized_wer_counts_dropped_phrases() {
    assert_eq!(normalized_wer(JFK_REFERENCE, JFK_REFERENCE), 0.0);
    let dropped =
        "And so my fellow Americans asked not for you ask what you can do for your country";
    let wer = normalized_wer(JFK_REFERENCE, dropped);
    assert!((wer - 6.0 / 22.0).abs() < 1e-9, "{wer}");
    assert!(wer > JFK_LIVE_WER_BOUND);
}

/// bd-threads-unclamped-pools-never-retired-7kuk: with a confirm lane the two
/// live lanes split the default width (here `RAYON_NUM_THREADS=4`: 2 + 2)
/// instead of each decoding on a pool of the whole default, so from
/// `listen.session_start` on, never more than 4 compute workers are runnable
/// at once. Before the split, a tiny.en lane and a large-v3-turbo lane on two
/// 4-worker pools ran 8 at once whenever their decodes overlapped. Sampled
/// from `/proc` (state `R` of the `fw-compute-*` threads), Linux only; the
/// initial fast-model load, before `session_start`, is not sampled.
#[cfg(target_os = "linux")]
#[test]
fn live_lanes_together_never_run_more_compute_workers_than_the_default_width() {
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    if !require_both_models() {
        return;
    }
    const DEFAULT_WIDTH: usize = 4;
    let mut child = Command::new(env!("CARGO_BIN_EXE_fw"))
        .args(["robot", "listen", "--source", "file-replay", "--input"])
        .arg(jfk_wav())
        .args([
            "--fast-model",
            "tiny.en",
            "--language",
            "en",
            "--quality-model",
            "large-v3-turbo",
            "--no-persist",
        ])
        .env("RAYON_NUM_THREADS", DEFAULT_WIDTH.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn fw robot listen");
    let pid = child.id();
    let session_started = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let peak_running = Arc::new(AtomicUsize::new(0));
    let samples = Arc::new(AtomicU32::new(0));
    let peak_names = Arc::new(Mutex::new(Vec::<String>::new()));
    let sampler = std::thread::spawn({
        let (session_started, finished) = (Arc::clone(&session_started), Arc::clone(&finished));
        let (peak_running, samples) = (Arc::clone(&peak_running), Arc::clone(&samples));
        let peak_names = Arc::clone(&peak_names);
        move || {
            while !finished.load(Ordering::Acquire) {
                if session_started.load(Ordering::Acquire) {
                    let Ok(tasks) = std::fs::read_dir(format!("/proc/{pid}/task")) else {
                        break;
                    };
                    let running: Vec<String> = tasks
                        .flatten()
                        .filter_map(|task| std::fs::read_to_string(task.path().join("stat")).ok())
                        .filter_map(|stat| {
                            let open = stat.find('(')?;
                            let close = stat.rfind(')')?;
                            let name = &stat[open + 1..close];
                            let state = stat[close + 1..].split_whitespace().next()?;
                            (name.starts_with("fw-compute") && state == "R")
                                .then(|| name.to_owned())
                        })
                        .collect();
                    samples.fetch_add(1, Ordering::Relaxed);
                    if running.len() > peak_running.fetch_max(running.len(), Ordering::AcqRel) {
                        *peak_names.lock().expect("peak names") = running;
                    }
                }
                std::thread::sleep(Duration::from_micros(500));
            }
        }
    });
    let mut events = Vec::new();
    for line in BufReader::new(child.stdout.take().expect("piped stdout")).lines() {
        let Ok(line) = line else { break };
        let event = robot_event(&line);
        if event["event"] == "listen.session_start" {
            session_started.store(true, Ordering::Release);
        }
        events.push(event);
    }
    let status = child.wait().expect("wait for fw");
    finished.store(true, Ordering::Release);
    sampler.join().expect("sampler thread");

    assert!(status.success(), "listen session must exit 0: {status:?}");
    assert!(
        !verdict_event_ids(&events).is_empty(),
        "the confirm lane must have decoded (no verdict events)"
    );
    assert!(
        samples.load(Ordering::Relaxed) > 0,
        "the session was never sampled"
    );
    let peak = peak_running.load(Ordering::Acquire);
    eprintln!(
        "live lanes at RAYON_NUM_THREADS={DEFAULT_WIDTH}: peak {peak} runnable compute workers \
         over {} samples",
        samples.load(Ordering::Relaxed)
    );
    assert!(
        peak <= DEFAULT_WIDTH,
        "{peak} compute workers ran at once (bound {DEFAULT_WIDTH}): {:?}",
        peak_names.lock().expect("peak names")
    );
}
