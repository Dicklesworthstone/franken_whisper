//! End-to-end integration test for the `youtube` subcommand, driven entirely
//! by a hermetic `yt-dlp` stub (no network).
//!
//! The stub (`tests/fixtures/youtube/ytdlp_stub.sh`) answers `--version`,
//! `--flat-playlist --dump-json`, `-j` metadata, and best-audio downloads
//! (copying the repo `jfk.wav` as the "downloaded" track). Transcription
//! still needs a real model, so native-ASR tests are GATED on `tiny.en` being
//! resolvable and force the native engine (`FRANKEN_WHISPER_NATIVE_EXECUTION=1`,
//! rollout `sole`, all bridge bins missing) — exactly like the other gated
//! e2e tests. When the model is absent they print a `SKIP` line and pass unless
//! `FW_REQUIRE_YOUTUBE_E2E=1` selects the strict closure lane, where absence is
//! a hard failure rather than vacuous credit. Resume-state tests instead use
//! the tracked whisper.cpp mock and run without model weights.

use std::path::Path;
use std::process::{Command as ProcessCommand, Stdio};

fn model_present() -> bool {
    franken_whisper::native_engine::find_model_file("tiny.en").is_some()
}

fn model_present_or_skip() -> bool {
    if model_present() {
        return true;
    }
    assert_ne!(
        std::env::var("FW_REQUIRE_YOUTUBE_E2E").as_deref(),
        Ok("1"),
        "FW_REQUIRE_YOUTUBE_E2E=1 but ggml-tiny.en.bin is not resolvable; run scripts/fetch_test_models.sh"
    );
    eprintln!("SKIP: ggml-tiny.en.bin not resolvable (see scripts/fetch_test_models.sh)");
    false
}

fn stub_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/youtube/ytdlp_stub.sh")
}

struct CliRun {
    status: std::process::ExitStatus,
    stdout: String,
    stderr: String,
}

/// Run `franken_whisper youtube run <args>` with the stub wired in and the native
/// engine forced (no network, no bridge binaries).
fn run_youtube(args: &[&str], state_root: &Path) -> CliRun {
    let mut cmd = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"));
    cmd.arg("youtube");
    cmd.arg("run");
    cmd.args(args);
    cmd.env("FRANKEN_WHISPER_STATE_DIR", state_root);
    cmd.env("FRANKEN_WHISPER_YTDLP_BIN", stub_path());
    cmd.env("FRANKEN_WHISPER_NATIVE_EXECUTION", "1");
    cmd.env("FRANKEN_WHISPER_NATIVE_ROLLOUT_STAGE", "sole");
    cmd.env("FRANKEN_WHISPER_WHISPER_CPP_BIN", "/nonexistent-bridge");
    cmd.env("FRANKEN_WHISPER_INSANELY_FAST_BIN", "/nonexistent-bridge");
    cmd.env("FRANKEN_WHISPER_PYTHON_BIN", "/nonexistent-bridge");
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    let output = cmd.output().expect("spawn franken_whisper youtube");
    CliRun {
        status: output.status,
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

/// Exercise successful transcription/render/resume without downloading model
/// weights: only the external ASR process is replaced by the tracked fixture.
fn run_mock_youtube(args: &[&str], state_root: &Path, default_model: Option<&str>) -> CliRun {
    run_mock_youtube_with_output(args, state_root, default_model, None)
}

fn run_mock_youtube_with_output(
    args: &[&str],
    state_root: &Path,
    default_model: Option<&str>,
    asr_json: Option<&Path>,
) -> CliRun {
    let mut command = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"));
    command
        .args(["youtube", "run"])
        .args(args)
        .env("FRANKEN_WHISPER_STATE_DIR", state_root)
        .env("FRANKEN_WHISPER_YTDLP_BIN", stub_path())
        .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
        .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
        .env(
            "FRANKEN_WHISPER_WHISPER_CPP_BIN",
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/mocks/mock_whisper_cpp.sh"),
        )
        .env("FW_DENOISE", "0")
        .env("STUB_CALL_LOG", state_root.join("ytdlp-calls.log"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    match default_model {
        Some(model) => {
            command.env("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL", model);
        }
        None => {
            command.env_remove("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL");
        }
    }
    command.env_remove("FW_TEST_WHISPER_CPP_JSON");
    if let Some(path) = asr_json {
        command.env("FW_TEST_WHISPER_CPP_JSON", path);
    }
    let output = command.output().expect("spawn mock-backed YouTube run");
    CliRun {
        status: output.status,
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

fn successful_robot_events(run: CliRun) -> Vec<serde_json::Value> {
    assert!(
        run.status.success(),
        "YouTube run failed: stdout={} stderr={}",
        run.stdout,
        run.stderr
    );
    let events: Vec<serde_json::Value> = run
        .stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("robot event"))
        .collect();
    assert_eq!(
        events.last().expect("terminal event")["event"],
        "youtube.run_complete"
    );
    events
}

#[test]
fn youtube_speaker_hints_are_scoped_and_reprocess_only_the_changed_recording() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let file = dir.path().join("hints.json");
    let binding = format!("SPEAKER0001={}", file.display());
    let invoke = |bindings: &[&str]| {
        let mut args = vec![
            "https://www.youtube.com/watch?v=SPEAKER0001",
            "https://www.youtube.com/watch?v=SPEAKER0002",
            "--output-dir",
            out.to_str().unwrap(),
            "--backend",
            "whisper-cpp",
            "--model",
            "mock-model",
            "--robot",
        ];
        for binding in bindings {
            args.extend(["--speaker-hints-for", binding]);
        }
        run_mock_youtube(&args, dir.path(), None)
    };
    let manifest = || -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(out.join(".fw_youtube_manifest.json")).unwrap())
            .unwrap()
    };
    let hint = |name: &str| {
        serde_json::json!({
            "schema_version": "speaker-hints-v1",
            "known_intervals": [{
                "speaker_ref": name, "start_ms": 0, "end_ms": 6000,
                "confidence": 1.0, "policy": "hard_must_link",
            }]
        })
    };
    successful_robot_events(invoke(&[]));
    let initial = manifest();
    let mut previous_key = initial["entries"]["SPEAKER0001"]["request_fingerprint"].clone();
    for name in ["participant-a", "participant-b"] {
        std::fs::write(&file, hint(name).to_string()).unwrap();
        let events = successful_robot_events(invoke(&[&binding]));
        let terminal = events.last().unwrap();
        assert_eq!(terminal["done"], serde_json::json!(["SPEAKER0001"]));
        assert_eq!(terminal["skipped"], serde_json::json!(["SPEAKER0002"]));
        let current = manifest();
        assert_eq!(
            current["entries"]["SPEAKER0002"],
            initial["entries"]["SPEAKER0002"]
        );
        let entry = &current["entries"]["SPEAKER0001"];
        assert_ne!(entry["request_fingerprint"], previous_key);
        previous_key = entry["request_fingerprint"].clone();
        let sidecar: serde_json::Value = serde_json::from_slice(
            &std::fs::read(entry["state"]["json_path"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(
            sidecar["run"]["speaker_hint_document_sha256"]
                .as_str()
                .unwrap()
                .len(),
            64
        );
        assert!(
            sidecar["utterances"]
                .as_array()
                .unwrap()
                .iter()
                .any(|u| u["speaker"] == name)
        );
    }
    let stable = manifest();
    let repeat = successful_robot_events(invoke(&[&binding]));
    assert_eq!(repeat.last().unwrap()["done"], serde_json::json!([]));
    std::fs::write(&file, "invalid JSON").unwrap();
    let unknown = format!("OTHERID={}", file.display());
    let failed = invoke(&[&binding, &unknown]);
    assert!(!failed.status.success());
    let terminal: serde_json::Value =
        serde_json::from_str(failed.stdout.lines().last().unwrap()).unwrap();
    assert_eq!(terminal["failed_sources"].as_array().unwrap().len(), 2);
    assert_eq!(terminal["done"], serde_json::json!([]));
    assert_eq!(terminal["skipped"], serde_json::json!(["SPEAKER0002"]));
    assert_eq!(manifest(), stable);
}

#[test]
fn youtube_preserves_bridge_transcript_without_segment_timestamps() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let fixture = dir.path().join("untimed.json");
    let transcript = "# Notes\nSpoken words with no segment timestamps.";
    std::fs::write(
        &fixture,
        serde_json::json!({ "text": transcript }).to_string(),
    )
    .unwrap();
    let run = run_mock_youtube_with_output(
        &[
            "https://www.youtube.com/watch?v=UNTIMED0001",
            "--output-dir",
            out.to_str().unwrap(),
            "--backend",
            "whisper-cpp",
            "--no-diarize",
            "--model",
            "mock-model",
            "--robot",
        ],
        dir.path(),
        None,
        Some(&fixture),
    );
    let events = successful_robot_events(run);
    let done = events
        .iter()
        .find(|event| event["event"] == "youtube.done")
        .unwrap();
    let markdown = std::fs::read_to_string(done["md_path"].as_str().unwrap()).unwrap();
    assert!(markdown.contains(r"\# Notes"));
    assert!(markdown.contains("Spoken words with no segment timestamps."));
    assert!(!markdown.contains("No speech detected"));
    assert!(!markdown.contains("?t="));
    let sidecar: serde_json::Value =
        serde_json::from_slice(&std::fs::read(done["json_path"].as_str().unwrap()).unwrap())
            .unwrap();
    assert_eq!(sidecar["transcript"], transcript);
    assert_eq!(sidecar["utterances"], serde_json::json!([]));
}

#[test]
fn youtube_batch_source_failures_preserve_valid_work_and_resume() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    let batch = dir.path().join("inputs.txt");
    let unavailable = "https://www.youtube.com/playlist?list=PLtest&fw_stub_fail=private";
    let good = "https://www.youtube.com/watch?v=SOURCEGOOD1";
    std::fs::write(&batch, format!("bad-link\n{unavailable}\n{good}\n")).unwrap();
    let invoke = |extra: &[&str]| {
        let mut args = vec![
            "--batch-file",
            batch.to_str().unwrap(),
            "--output-dir",
            out.to_str().unwrap(),
            "--backend",
            "whisper-cpp",
            "--no-diarize",
            "--model",
            "mock-model",
            "--robot",
        ];
        args.extend_from_slice(extra);
        run_mock_youtube(&args, dir.path(), None)
    };
    let fail_fast = invoke(&["--abort-on-error"]);
    assert!(!fail_fast.status.success());
    let events: Vec<serde_json::Value> = fail_fast
        .stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let terminal = events.last().unwrap();
    assert_eq!(terminal["event"], "youtube.run_complete");
    assert_eq!(terminal["failed_sources"].as_array().unwrap().len(), 1);
    assert_eq!(terminal["cancelled"], false);
    assert!(
        !std::fs::read_to_string(dir.path().join("ytdlp-calls.log"))
            .unwrap()
            .contains("--flat-playlist")
    );

    let mixed = invoke(&[]);
    assert!(!mixed.status.success(), "a partial batch must exit nonzero");
    let events: Vec<serde_json::Value> = mixed
        .stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let terminal = events.last().unwrap();
    assert_eq!(terminal["event"], "youtube.run_complete");
    assert_eq!(
        terminal["done"],
        serde_json::json!(["SOURCEGOOD1"]),
        "{}",
        mixed.stderr
    );
    assert_eq!(terminal["failed"], serde_json::json!([]));
    let failures = terminal["failed_sources"].as_array().unwrap();
    assert_eq!(failures.len(), 2);
    assert_eq!(failures[0]["input"], "bad-link");
    assert_eq!(failures[0]["code"], "FW-INVALID-REQUEST");
    assert_eq!(failures[1]["input"], unavailable);
    assert!(
        failures[1]["error"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains("private")
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event["event"] == "youtube.source_failed")
            .count(),
        2
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.join(".fw_youtube_manifest.json")).unwrap())
            .unwrap();
    let state = &manifest["entries"]["SOURCEGOOD1"]["state"];
    assert_eq!(state["state"], "done");
    assert!(Path::new(state["json_path"].as_str().unwrap()).is_file());

    std::fs::write(&batch, good).unwrap();
    let resumed = successful_robot_events(invoke(&[]));
    assert_eq!(
        resumed.last().unwrap()["skipped"],
        serde_json::json!(["SOURCEGOOD1"])
    );
}

#[test]
fn youtube_batch_source_failures_allow_explicit_url_with_unreadable_list() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    let missing = dir.path().join("missing.txt");
    let run = run_mock_youtube(
        &[
            "https://www.youtube.com/watch?v=SOURCEGOOD2",
            "--batch-file",
            missing.to_str().unwrap(),
            "--output-dir",
            out.to_str().unwrap(),
            "--backend",
            "whisper-cpp",
            "--no-diarize",
            "--model",
            "mock-model",
            "--json-summary",
        ],
        dir.path(),
        None,
    );
    assert!(!run.status.success());
    let summary: serde_json::Value = serde_json::from_str(&run.stdout).unwrap();
    assert_eq!(
        summary["done"],
        serde_json::json!(["SOURCEGOOD2"]),
        "{}",
        run.stderr
    );
    assert_eq!(summary["failed_sources"][0]["kind"], "batch_file");
    assert_eq!(
        summary["failed_sources"][0]["input"],
        missing.to_str().unwrap()
    );
}

#[test]
fn youtube_resume_reprocesses_changed_and_legacy_requests_without_redownloading() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    let manifest_path = out.join(".fw_youtube_manifest.json");
    let invoke = |model: &str, naming: &str, controls: &[&str]| {
        let mut args = vec![
            "https://www.youtube.com/watch?v=RESUME00001",
            "--output-dir",
            out.to_str().expect("output path"),
            "--backend",
            "whisper-cpp",
            "--no-diarize",
            "--model",
            model,
            "--naming-style",
            naming,
            "--robot",
        ];
        args.extend_from_slice(controls);
        successful_robot_events(run_mock_youtube(&args, dir.path(), None))
    };
    let load_manifest = || -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(&manifest_path).expect("read manifest"))
            .expect("manifest JSON")
    };

    let first = invoke("requested-model-a", "slug", &[]);
    assert!(first.iter().any(|event| event["event"] == "youtube.done"));
    let original = load_manifest();
    let original_entry = &original["entries"]["RESUME00001"];
    assert_eq!(original_entry["state"]["state"], "done");
    let original_key = original_entry["request_fingerprint"].clone();
    assert!(
        original_key
            .as_str()
            .is_some_and(|key| key.starts_with("youtube-request-v1:"))
    );
    let audio_path = original_entry["state"]["audio_path"]
        .as_str()
        .expect("retained audio");
    let recording = std::fs::read(audio_path).expect("read recording");

    let unchanged = invoke(
        "requested-model-a",
        "slug",
        &[
            "--concurrency",
            "2",
            "--batch-size",
            "1",
            "--no-retry",
            "--abort-on-error",
        ],
    );
    assert!(
        unchanged
            .iter()
            .any(|event| event["event"] == "youtube.skipped" && event["reason"] == "already_done")
    );
    assert!(
        unchanged
            .iter()
            .all(|event| event["event"] != "youtube.transcribing")
    );
    assert_eq!(
        load_manifest()["entries"]["RESUME00001"]["request_fingerprint"],
        original_key
    );

    let changed = invoke("requested-model-b", "pretty", &[]);
    assert!(
        changed
            .iter()
            .any(|event| event["event"] == "youtube.downloaded" && event["reused"] == true)
    );
    assert!(
        changed
            .iter()
            .any(|event| event["event"] == "youtube.transcribing")
    );
    assert!(changed.iter().any(|event| event["event"] == "youtube.done"));
    let updated = load_manifest();
    let updated_entry = &updated["entries"]["RESUME00001"];
    assert_eq!(updated_entry["state"]["state"], "done");
    assert_ne!(updated_entry["request_fingerprint"], original_key);
    assert_ne!(
        updated_entry["state"]["json_path"],
        original_entry["state"]["json_path"]
    );
    let sidecar: serde_json::Value = serde_json::from_slice(
        &std::fs::read(
            updated_entry["state"]["json_path"]
                .as_str()
                .expect("JSON path"),
        )
        .expect("updated JSON"),
    )
    .expect("sidecar JSON");
    assert_eq!(sidecar["run"]["model"], "requested-model-b");
    assert_eq!(
        std::fs::read(audio_path).expect("reused recording"),
        recording
    );

    // A newly completed request must publish its identity with Done, or this
    // next identical invocation would retranscribe indefinitely.
    let completed = invoke("requested-model-b", "pretty", &[]);
    assert!(
        completed
            .iter()
            .any(|event| event["event"] == "youtube.skipped")
    );
    assert!(
        completed
            .iter()
            .all(|event| event["event"] != "youtube.transcribing")
    );

    let mut legacy = updated.clone();
    assert!(
        legacy["entries"]["RESUME00001"]
            .as_object_mut()
            .expect("entry")
            .remove("request_fingerprint")
            .is_some()
    );
    std::fs::write(
        &manifest_path,
        serde_json::to_vec(&legacy).expect("legacy JSON"),
    )
    .expect("seed legacy manifest");
    let migrated = invoke("requested-model-b", "pretty", &[]);
    assert!(
        migrated
            .iter()
            .any(|event| event["event"] == "youtube.done")
    );
    assert!(
        migrated
            .iter()
            .any(|event| event["event"] == "youtube.downloaded" && event["reused"] == true)
    );
    assert_eq!(
        load_manifest()["entries"]["RESUME00001"]["request_fingerprint"],
        updated_entry["request_fingerprint"]
    );
    assert_eq!(
        std::fs::read(audio_path).expect("retained recording"),
        recording
    );

    let calls =
        std::fs::read_to_string(dir.path().join("ytdlp-calls.log")).expect("yt-dlp call log");
    assert_eq!(
        calls
            .lines()
            .filter(|line| line.contains("bestaudio/best"))
            .count(),
        1,
        "configuration changes must reuse audio, not download it again"
    );
}

#[test]
fn youtube_resume_repairs_missing_retained_audio_without_retranscribing() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let url = "https://youtu.be/REPAIRAUD01";
    let run = |source: &[&str]| {
        let mut args = source.to_vec();
        args.extend([
            "--output-dir",
            out.to_str().unwrap(),
            "--backend",
            "whisper-cpp",
            "--model",
            "mock-model",
            "--no-diarize",
            "--robot",
        ]);
        run_mock_youtube(&args, dir.path(), None)
    };
    let entry = || -> serde_json::Value {
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(out.join(".fw_youtube_manifest.json")).unwrap())
                .unwrap();
        manifest["entries"]["REPAIRAUD01"].clone()
    };
    successful_robot_events(run(&[url]));
    let first = entry();
    let audio = Path::new(first["state"]["audio_path"].as_str().unwrap());
    let markdown = Path::new(first["state"]["markdown_path"].as_str().unwrap());
    let json = Path::new(first["state"]["json_path"].as_str().unwrap());
    let original_audio = std::fs::read(audio).unwrap();
    let transcripts = || {
        (
            std::fs::read(markdown).unwrap(),
            std::fs::read(json).unwrap(),
        )
    };
    let original_transcripts = transcripts();
    let metadata = out.join("audio/.REPAIRAUD01.fw-metadata-v1.json");
    let original_metadata = std::fs::read(&metadata).unwrap();
    let log = dir.path().join("ytdlp-calls.log");
    let calls = std::fs::read(&log).unwrap();

    // The unchanged request must notice the missing promised output offline.
    std::fs::remove_file(audio).unwrap();
    for _ in 0..4 {
        let offline = run(&["--offline"]);
        assert!(!offline.status.success());
        assert!(offline.stdout.contains("no retained audio"));
    }
    assert_eq!(std::fs::read(&log).unwrap(), calls);
    let pending = entry();
    assert_eq!(pending["state"]["state"], "audio_repair_pending");
    assert_eq!(pending["state"]["attempts"], 0);
    assert_eq!(pending["request_fingerprint"], first["request_fingerprint"]);
    assert_eq!(transcripts(), original_transcripts);
    assert_eq!(std::fs::read(&metadata).unwrap(), original_metadata);

    // An occupied destination must survive a failed repair. It can be moved
    // aside before an online retry without spending another ASR pass.
    std::fs::create_dir(audio).unwrap();
    let blocked = run(&[url]);
    assert!(!blocked.status.success());
    assert!(blocked.stdout.contains("cannot restore audio"));
    assert!(audio.is_dir());
    assert_eq!(entry()["state"]["attempts"], 1);
    assert_eq!(transcripts(), original_transcripts);
    std::fs::remove_dir(audio).unwrap();

    // Restoring the file locally satisfies the request even after a failed
    // online attempt. The operator need not retry yt-dlp or rerun ASR.
    std::fs::write(audio, &original_audio).unwrap();
    let before_local = std::fs::read(&log).unwrap();
    let local = successful_robot_events(run(&["--offline", "--no-retry"]));
    assert!(local.iter().any(|event| event["reason"] == "already_done"));
    assert_eq!(entry()["state"], first["state"]);
    assert_eq!(std::fs::read(&log).unwrap(), before_local);
    std::fs::remove_file(audio).unwrap();
    let repaired = successful_robot_events(run(&[url]));
    assert!(
        repaired
            .iter()
            .any(|event| event["event"] == "youtube.done")
    );
    assert!(
        !repaired
            .iter()
            .any(|event| event["event"] == "youtube.transcribing")
    );
    assert_eq!(entry()["state"], first["state"]);
    assert_eq!(std::fs::read(audio).unwrap(), original_audio);
    assert_eq!(transcripts(), original_transcripts);
    assert_eq!(std::fs::read(&metadata).unwrap(), original_metadata);

    let complete = successful_robot_events(run(&["--offline"]));
    assert!(
        complete
            .iter()
            .any(|event| event["reason"] == "already_done")
    );

    successful_robot_events(run(&[url, "--no-keep-audio"]));
    assert!(!audio.exists());
    let intentionally_removed = successful_robot_events(run(&["--offline", "--no-keep-audio"]));
    assert!(
        intentionally_removed
            .iter()
            .any(|event| event["reason"] == "already_done")
    );
}

#[test]
fn youtube_offline_reprocesses_retained_audio_and_metadata_without_ytdlp() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    let output = out.to_str().unwrap();
    let run = |source: &[&str], model: &str| {
        let mut args = source.to_vec();
        args.extend([
            "--output-dir",
            output,
            "--model",
            model,
            "--no-diarize",
            "--backend",
            "whisper-cpp",
            "--robot",
        ]);
        run_mock_youtube(&args, dir.path(), None)
    };
    successful_robot_events(run(&["https://youtu.be/OFFLINE0001"], "model-a"));
    let log = dir.path().join("ytdlp-calls.log");
    let original_calls = std::fs::read(&log).unwrap();
    let events = successful_robot_events(run(&["--offline"], "model-b"));
    assert!(
        events
            .iter()
            .any(|e| e["event"] == "youtube.downloaded" && e["reused"] == true)
    );
    assert!(
        events
            .iter()
            .any(|e| e["event"] == "youtube.done" && e["id"] == "OFFLINE0001")
    );

    // Neither a damaged local record nor a missing recording can dispatch
    // a remote request or exhaust the budget for a subsequent online repair.
    let cached = out.join("audio/.OFFLINE0001.fw-metadata-v1.json");
    let mut wrong_id: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&cached).unwrap()).unwrap();
    wrong_id["id"] = serde_json::json!("OTHER000001");
    std::fs::write(&cached, serde_json::to_vec(&wrong_id).unwrap()).unwrap();
    for _ in 0..4 {
        let attempt = run(&["--offline"], "model-c");
        assert!(!attempt.status.success());
        assert!(attempt.stdout.contains("no valid retained metadata"));
        assert!(!attempt.stdout.contains("youtube.transcribing"));
    }
    assert_eq!(std::fs::read(&log).unwrap(), original_calls);

    let repaired = successful_robot_events(run(&["https://youtu.be/OFFLINE0001"], "model-c"));
    assert!(repaired.iter().any(|e| e["event"] == "youtube.done"));
    let calls = std::fs::read_to_string(&log).unwrap();
    assert_eq!(
        calls
            .lines()
            .filter(|line| line.contains("bestaudio/best"))
            .count(),
        1
    );
    // Legacy entries had neither a source checkpoint nor, in older manifests,
    // a request fingerprint. Keep the saved title and mark other fields unknown.
    std::fs::remove_file(&cached).unwrap();
    let manifest_path = out.join(".fw_youtube_manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    manifest.as_object_mut().unwrap().remove("order");
    let entry = &mut manifest["entries"]["OFFLINE0001"];
    entry.as_object_mut().unwrap().remove("request_fingerprint");
    entry["title"] = serde_json::json!("Local saved title");
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let legacy = successful_robot_events(run(&["--offline"], "model-c"));
    assert!(
        legacy
            .iter()
            .any(|e| e["event"] == "youtube.downloaded" && e["metadata_source"] == "manifest_only")
    );
    let done = legacy
        .iter()
        .find(|e| e["event"] == "youtube.done")
        .unwrap();
    let sidecar: serde_json::Value =
        serde_json::from_slice(&std::fs::read(done["json_path"].as_str().unwrap()).unwrap())
            .unwrap();
    assert_eq!(sidecar["video"]["id"], "OFFLINE0001");
    assert_eq!(sidecar["video"]["title"], "Local saved title");
    assert_eq!(sidecar["video"]["metadata_source"], "manifest_only");
    assert!(sidecar["video"]["channel"].is_null());

    manifest["entries"]["OFFLINE0001"]
        .as_object_mut()
        .unwrap()
        .remove("title");
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let untitled = successful_robot_events(run(&["--offline"], "model-c"));
    let done = untitled
        .iter()
        .find(|e| e["event"] == "youtube.done")
        .unwrap();
    let sidecar: serde_json::Value =
        serde_json::from_slice(&std::fs::read(done["json_path"].as_str().unwrap()).unwrap())
            .unwrap();
    assert_eq!(sidecar["video"]["title"], "OFFLINE0001");
    assert_eq!(std::fs::read_to_string(&log).unwrap(), calls);
    std::fs::remove_file(out.join("audio/OFFLINE0001.wav")).unwrap();
    let missing = run(&["--offline"], "model-d");
    assert!(!missing.status.success());
    assert!(missing.stdout.contains("no retained audio"));
    assert_eq!(std::fs::read_to_string(&log).unwrap(), calls);
}

#[test]
fn youtube_resume_tracks_default_model_only_when_request_uses_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    let invoke = |default_model: &str, explicit_model: Option<&str>| {
        let mut args = vec![
            "https://www.youtube.com/watch?v=DEFAULT0001",
            "--output-dir",
            out.to_str().expect("output path"),
            "--backend",
            "whisper-cpp",
            "--no-diarize",
            "--robot",
        ];
        if let Some(model) = explicit_model {
            args.extend_from_slice(&["--model", model]);
        }
        successful_robot_events(run_mock_youtube(&args, dir.path(), Some(default_model)))
    };
    assert!(
        invoke("first-default", None)
            .iter()
            .any(|event| event["event"] == "youtube.done")
    );
    assert!(
        invoke("first-default", None)
            .iter()
            .any(|event| event["event"] == "youtube.skipped")
    );
    let changed = invoke("second-default", None);
    assert!(changed.iter().any(|event| event["event"] == "youtube.done"));
    assert!(
        changed
            .iter()
            .any(|event| event["event"] == "youtube.downloaded" && event["reused"] == true)
    );
    assert!(
        invoke("second-default", Some("explicit-model"))
            .iter()
            .any(|event| event["event"] == "youtube.done")
    );
    let explicit = invoke("irrelevant-default", Some("explicit-model"));
    assert!(
        explicit
            .iter()
            .any(|event| event["event"] == "youtube.skipped")
    );
    assert!(
        explicit
            .iter()
            .all(|event| event["event"] != "youtube.transcribing")
    );
}

#[test]
fn gated_youtube_batch_file_produces_md_and_json_then_resumes() {
    if !model_present_or_skip() {
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    let batch = dir.path().join("urls.txt");
    // Two distinct watch URLs -> the stub derives distinct ids -> 2 videos.
    std::fs::write(
        &batch,
        "# my videos\nhttps://www.youtube.com/watch?v=AAAAAAAAAAA\n\nhttps://youtu.be/BBBBBBBBBBB\n",
    )
    .expect("write batch file");

    let run = run_youtube(
        &[
            "--batch-file",
            batch.to_str().unwrap(),
            "--output-dir",
            out.to_str().unwrap(),
            "--model",
            "tiny.en",
            "--json-summary",
        ],
        dir.path(),
    );
    assert!(
        run.status.success(),
        "youtube run failed: stdout={} stderr={}",
        run.stdout,
        run.stderr
    );

    // Two markdown + two json outputs, named with the derived ids.
    let mds: Vec<_> = std::fs::read_dir(&out)
        .expect("read out dir")
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("md"))
        .collect();
    let jsons: Vec<_> = std::fs::read_dir(&out)
        .expect("read out dir")
        .filter_map(Result::ok)
        .filter(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            // Exclude the .fw_youtube_manifest.json (a dotfile).
            !name.starts_with('.') && name.ends_with(".json")
        })
        .collect();
    assert_eq!(mds.len(), 2, "expected 2 markdown files, got {mds:?}");
    assert_eq!(jsons.len(), 2, "expected 2 json files");

    // The default slug style preserves each case-sensitive id as the final
    // filename component; both transcripts contain real text.
    let names: Vec<String> = mds
        .iter()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        names.iter().any(|n| n.ends_with("_AAAAAAAAAAA.md")),
        "names missing first id: {names:?}"
    );
    assert!(
        names.iter().any(|n| n.ends_with("_BBBBBBBBBBB.md")),
        "names missing second id: {names:?}"
    );
    for md in &mds {
        let body = std::fs::read_to_string(md.path()).expect("read md");
        assert!(body.starts_with("# "), "md missing H1 header");
        assert!(
            body.contains("youtu.be/"),
            "md missing deep link in {:?}",
            md.path()
        );
    }
    // The JSON carries per-utterance records and the exact native-v2 decoder
    // window evidence; JFK speech must not produce a vacuous empty array.
    for j in &jsons {
        let v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(j.path()).expect("read json")).expect("parse");
        assert!(v["video"]["id"].is_string());
        assert!(v["utterances"].is_array());
        let windows = v["windows"].as_array().expect("native windows array");
        assert!(
            !windows.is_empty(),
            "speech sidecar must carry native windows"
        );
        for window in windows {
            assert!(window["window_offset_sec"].as_f64().is_some());
            assert!(window["tokens"].as_u64().is_some());
            assert!(window["avg_logprob"].as_f64().is_some());
            let no_speech = window["no_speech_prob"]
                .as_f64()
                .expect("numeric no_speech_prob");
            assert!((0.0..=1.0).contains(&no_speech));
        }
    }

    // The summary reports 2 done, 0 failed.
    let summary: serde_json::Value = serde_json::from_str(&run.stdout).expect("summary json");
    assert_eq!(summary["done"].as_array().map(Vec::len), Some(2));
    assert_eq!(summary["failed"].as_array().map(Vec::len), Some(0));

    // Manifest exists.
    assert!(out.join(".fw_youtube_manifest.json").exists());

    // ── Idempotent re-run: both videos already done -> both skipped. ──
    let rerun = run_youtube(
        &[
            "--batch-file",
            batch.to_str().unwrap(),
            "--output-dir",
            out.to_str().unwrap(),
            "--model",
            "tiny.en",
            "--json-summary",
        ],
        dir.path(),
    );
    assert!(
        rerun.status.success(),
        "resume run failed: {}",
        rerun.stderr
    );
    let s2: serde_json::Value = serde_json::from_str(&rerun.stdout).expect("rerun summary");
    assert_eq!(
        s2["skipped"].as_array().map(Vec::len),
        Some(2),
        "resume should skip both already-done videos"
    );
    assert_eq!(s2["done"].as_array().map(Vec::len), Some(0));
}

#[test]
fn youtube_private_video_fails_gracefully_without_model() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");

    let mut cmd = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"));
    cmd.arg("youtube")
        .arg("run")
        .arg("https://www.youtube.com/watch?v=PRIVATE00001&fw_stub_fail=private")
        .arg("--output-dir")
        .arg(out.to_str().unwrap())
        .arg("--model")
        .arg("tiny.en")
        .arg("--robot")
        .env("FRANKEN_WHISPER_STATE_DIR", dir.path())
        .env("FRANKEN_WHISPER_YTDLP_BIN", stub_path())
        .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "1")
        .env("FRANKEN_WHISPER_NATIVE_ROLLOUT_STAGE", "sole")
        .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", "/nonexistent-bridge")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = cmd.output().expect("spawn");
    assert!(
        !output.status.success(),
        "private-video run should exit non-zero"
    );
    let events: Vec<serde_json::Value> = String::from_utf8(output.stdout)
        .expect("robot stdout utf8")
        .lines()
        .map(|line| serde_json::from_str(line).expect("robot NDJSON line"))
        .collect();
    let failed: Vec<_> = events
        .iter()
        .filter(|event| event["event"] == "youtube.failed")
        .collect();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["id"], "PRIVATE00001");
    assert!(
        failed[0]["error"]
            .as_str()
            .expect("private error")
            .contains("private"),
        "the failure must come from the private-video contract"
    );
    assert_eq!(
        events.last().expect("terminal")["event"],
        "youtube.run_complete"
    );
    assert_eq!(events.last().expect("terminal")["cancelled"], false);

    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(out.join(".fw_youtube_manifest.json")).expect("manifest"),
    )
    .expect("parse manifest");
    assert_eq!(
        manifest["entries"]["PRIVATE00001"]["state"]["state"],
        "failed"
    );
    assert_eq!(manifest["entries"]["PRIVATE00001"]["state"]["attempts"], 1);
}

#[test]
fn youtube_robot_abort_on_transcription_failure_exits_nonzero_and_persists_failure() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    let missing_model = dir.path().join("definitely-missing-model.bin");
    let run = run_youtube(
        &[
            "https://www.youtube.com/watch?v=MISSING0001",
            "https://www.youtube.com/watch?v=AFTERFAIL01",
            "--output-dir",
            out.to_str().expect("output path"),
            "--model",
            missing_model.to_str().expect("model path"),
            "--no-diarize",
            "--abort-on-error",
            "--batch-size",
            "1",
            "--robot",
        ],
        dir.path(),
    );
    assert!(!run.status.success(), "missing model must fail the run");

    let events: Vec<serde_json::Value> = run
        .stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("robot NDJSON line"))
        .collect();
    let failed: Vec<_> = events
        .iter()
        .filter(|event| event["event"] == "youtube.failed")
        .collect();
    assert_eq!(failed.len(), 1, "exactly one per-video failure event");
    assert_eq!(failed[0]["id"], "MISSING0001");
    assert_eq!(failed[0]["title"], "Stub Title MISSING0001");
    assert_eq!(failed[0]["attempts"], 1);
    assert!(
        failed[0]["error"]
            .as_str()
            .expect("failure message")
            .contains("model")
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event["event"] == "youtube.done")
            .count(),
        0
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event["id"] == "AFTERFAIL01")
            .filter(|event| event["event"] != "youtube.discovered")
            .count(),
        0,
        "the later wave must remain undispatched after transcription fails"
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event["event"] == "youtube.run_complete")
            .count(),
        1
    );
    assert_eq!(
        events.last().expect("terminal event")["event"],
        "youtube.run_complete"
    );
    assert_eq!(
        events.last().expect("terminal event")["cancelled"],
        false,
        "--abort-on-error must not be misclassified as Ctrl+C cancellation"
    );

    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(out.join(".fw_youtube_manifest.json")).expect("manifest"),
    )
    .expect("parse manifest");
    assert_eq!(
        manifest["entries"]["MISSING0001"]["state"]["state"],
        "failed"
    );
    assert_eq!(manifest["entries"]["MISSING0001"]["state"]["attempts"], 1);
    assert_eq!(
        manifest["entries"]["AFTERFAIL01"]["state"]["state"],
        "pending"
    );
}

#[cfg(unix)]
#[test]
fn youtube_recovers_completed_asr_without_replacing_final_transcripts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    let args = [
        "https://www.youtube.com/watch?v=PARTIAL0001",
        "--model",
        "fixture",
        "--output-dir",
        out.to_str().expect("output path"),
        "--backend",
        "whisper-cpp",
        "--robot",
    ];
    let mut first_args = args.to_vec();
    first_args.push("--no-diarize");
    successful_robot_events(run_mock_youtube(&first_args, dir.path(), None));

    let manifest_path = out.join(".fw_youtube_manifest.json");
    let read_manifest = || -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(&manifest_path).expect("manifest"))
            .expect("valid manifest")
    };
    let original = read_manifest();
    let done = &original["entries"]["PARTIAL0001"]["state"];
    let markdown = Path::new(done["markdown_path"].as_str().expect("final Markdown"));
    let json = Path::new(done["json_path"].as_str().expect("final JSON"));
    let final_markdown = std::fs::read(markdown).expect("read final Markdown");
    let final_json = std::fs::read(json).expect("read final JSON");

    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args(["youtube", "run"])
        .args(args)
        .arg("--diarize")
        .env("FRANKEN_WHISPER_STATE_DIR", dir.path())
        .env("FRANKEN_WHISPER_YTDLP_BIN", stub_path())
        .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
        .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
        .env("FRANKEN_WHISPER_WAV_PASSTHROUGH", "0")
        .env(
            "FRANKEN_WHISPER_WHISPER_CPP_BIN",
            stub_path().with_file_name("whisper_missing_postprocess_input.sh"),
        )
        .env("FW_DENOISE", "0")
        .output()
        .expect("run YouTube CLI with failing postprocessing");
    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).expect("robot stream");
    let terminal: serde_json::Value =
        serde_json::from_str(stdout.lines().last().expect("terminal event"))
            .expect("terminal JSON");
    assert_eq!(terminal["event"], "youtube.run_complete");
    assert_eq!(terminal["cancelled"], false);
    assert_eq!(terminal["failed"][0]["id"], "PARTIAL0001");
    let artifact = &terminal["partial_transcripts"]["PARTIAL0001"];
    assert_eq!(artifact["status"], "saved");
    let path = artifact["path"].as_str().expect("published recovery path");
    assert!(path.ends_with(".partial.json"));
    let bytes = std::fs::read(path).expect("published partial");
    let partial: serde_json::Value = serde_json::from_slice(&bytes).expect("partial JSON");
    assert_eq!(partial["status"], "incomplete");
    assert_eq!(partial["video_id"], "PARTIAL0001");
    assert_eq!(partial["failed_stage"], "diarize");
    assert!(
        partial["transcript"]
            .as_str()
            .expect("retained text")
            .contains("Hello world")
    );
    assert!(!partial["segments"].as_array().expect("segments").is_empty());
    let failed = read_manifest();
    let entry = &failed["entries"]["PARTIAL0001"];
    assert_eq!(partial["request_fingerprint"], entry["request_fingerprint"]);
    assert_eq!(entry["state"]["state"], "failed");
    assert_eq!(entry["state"]["attempts"], 1);
    assert_eq!(std::fs::read(markdown).unwrap(), final_markdown);
    assert_eq!(std::fs::read(json).unwrap(), final_json);

    let mut no_retry_args = args.to_vec();
    no_retry_args.extend(["--diarize", "--no-retry"]);
    let skipped = successful_robot_events(run_mock_youtube(&no_retry_args, dir.path(), None));
    assert!(
        skipped
            .iter()
            .any(|event| event["reason"] == "previously_failed_no_retry")
    );
    let repaired = successful_robot_events(run_mock_youtube(&first_args, dir.path(), None));
    assert!(
        repaired
            .iter()
            .any(|event| event["event"] == "youtube.done")
    );
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}

#[cfg(unix)]
#[test]
fn youtube_abort_stops_an_inflight_sibling_download_without_spending_its_retry_budget() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args([
            "youtube",
            "run",
            "https://www.youtube.com/watch?v=ABORTSLOW01",
            "https://www.youtube.com/watch?v=ABORTFAIL01",
            "--concurrency",
            "2",
            "--batch-size",
            "2",
            "--abort-on-error",
            "--robot",
            "--output-dir",
        ])
        .arg(&out)
        .env("FRANKEN_WHISPER_STATE_DIR", dir.path())
        .env("FRANKEN_WHISPER_YTDLP_BIN", stub_path())
        .env("STUB_ABORT_SYNC_DIR", dir.path())
        .output()
        .expect("run fail-fast CLI");
    assert!(!output.status.success());
    assert_ne!(output.status.code(), Some(130));
    assert!(
        dir.path().join("started").is_file(),
        "sibling reached download"
    );
    assert!(
        !dir.path().join("completed").exists(),
        "aborted download ran to completion"
    );
    let events: Vec<serde_json::Value> = String::from_utf8(output.stdout)
        .expect("robot output")
        .lines()
        .map(|line| serde_json::from_str(line).expect("robot event"))
        .collect();
    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["event"], "youtube.run_complete");
    assert_eq!(terminal["cancelled"], false);
    let failed = terminal["failed"].as_array().expect("failed videos");
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["id"], "ABORTFAIL01");
    assert!(
        failed[0]["error"]
            .as_str()
            .expect("error")
            .contains("private")
    );

    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(out.join(".fw_youtube_manifest.json")).expect("manifest"),
    )
    .expect("valid manifest");
    assert_eq!(
        manifest["entries"]["ABORTSLOW01"]["state"]["state"],
        "pending"
    );
    assert_eq!(manifest["entries"]["ABORTFAIL01"]["state"]["attempts"], 1);
}

#[cfg(unix)]
#[test]
fn youtube_real_sigint_exits_130() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    let call_log = dir.path().join("ytdlp-calls.log");
    let mut command = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"));
    command
        .arg("youtube")
        .arg("run")
        .arg("https://www.youtube.com/watch?v=SIGINT00001&fw_stub_fail=429")
        .arg("--output-dir")
        .arg(&out)
        .arg("--model")
        .arg(dir.path().join("unused-missing-model.bin"))
        .arg("--robot")
        .env("FRANKEN_WHISPER_STATE_DIR", dir.path())
        .env("FRANKEN_WHISPER_YTDLP_BIN", stub_path())
        .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "1")
        .env("FRANKEN_WHISPER_NATIVE_ROLLOUT_STAGE", "sole")
        .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", "/nonexistent-bridge")
        .env("FRANKEN_WHISPER_INSANELY_FAST_BIN", "/nonexistent-bridge")
        .env("FRANKEN_WHISPER_PYTHON_BIN", "/nonexistent-bridge")
        .env("STUB_CALL_LOG", &call_log)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().expect("spawn franken_whisper youtube");

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let worker_is_active = std::fs::read_to_string(&call_log)
            .is_ok_and(|calls| calls.contains("fw_stub_fail=429"));
        if worker_is_active {
            break;
        }
        if let Some(status) = child.try_wait().expect("inspect youtube CLI") {
            let output = child
                .wait_with_output()
                .expect("collect early youtube exit");
            panic!(
                "youtube CLI exited as {status} before the signal probe became active; stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        if std::time::Instant::now() >= deadline {
            child.kill().expect("terminate timed-out youtube CLI");
            let output = child
                .wait_with_output()
                .expect("collect timed-out youtube CLI");
            panic!(
                "yt-dlp worker path did not become active before SIGINT deadline; stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    let signal_status = ProcessCommand::new("kill")
        .arg("-INT")
        .arg(child.id().to_string())
        .status()
        .expect("invoke kill -INT");
    assert!(signal_status.success(), "deliver SIGINT to youtube CLI");

    let output = child
        .wait_with_output()
        .expect("reap interrupted youtube CLI");
    assert_eq!(
        output.status.code(),
        Some(130),
        "real SIGINT must retain the stable interrupted exit code; stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("robot output");
    let terminal: serde_json::Value =
        serde_json::from_str(stdout.lines().last().expect("terminal line")).expect("terminal JSON");
    assert_eq!(terminal["event"], "youtube.run_complete");
    assert_eq!(terminal["cancelled"], true);
}
