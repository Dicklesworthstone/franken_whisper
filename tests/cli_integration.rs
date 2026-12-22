use std::path::PathBuf;
use std::process::{Command as ProcessCommand, Stdio};

use serde_json::json;
use tempfile::tempdir;

use franken_whisper::backend;
use franken_whisper::cli::{
    Cli, Command, RunsOutputFormat, TtyAudioCommand, TtyAudioControlCommand, TtyAudioRecoveryPolicy,
};
use franken_whisper::confidential_evaluation::{
    CONFIDENTIAL_EVALUATION_AGGREGATE_SCHEMA_VERSION,
    CONFIDENTIAL_EVALUATION_MANIFEST_SCHEMA_VERSION,
};
use franken_whisper::diarization::{
    DIARIZATION_HYPOTHESIS_SCHEMA_VERSION, DIARIZATION_REFERENCE_SCHEMA_VERSION,
    DiarizationHypothesisDocument, DiarizationReferenceDocument, DiarizationScorerConfig,
    EvaluationTurn,
};
use franken_whisper::model::{
    BackendKind, BackendParams, DecodingParams, DiarizationConfig, DiarizationEngine,
    DiarizationFallbackPolicy, DiarizationRequest, InputSource, OutputFormat, RunEvent, RunReport,
    SpeakerCountRequest, TimestampLevel, TranscribeRequest, TranscriptionResult,
    TranscriptionSegment, VadParams,
};
use franken_whisper::public_corpus::{
    PUBLIC_CORPUS_BUNDLE_SCHEMA_VERSION, PUBLIC_CORPUS_INPUT_SCHEMA_VERSION,
    PUBLIC_CORPUS_SIDECAR_STUDY_RUNNER_VERSION, PUBLIC_CORPUS_SIDECAR_STUDY_SCHEMA_VERSION,
    PublicCorpusEvaluationStage, PublicCorpusSidecarDisposition, PublicCorpusSidecarLane,
    parse_public_corpus_sidecar_study_evidence,
};
use franken_whisper::storage::RunStore;
use franken_whisper::sync::{self, ConflictPolicy};

/// Robot mode's stdout is one JSON event a line and nothing else.
fn robot_events(stdout: &str) -> Vec<serde_json::Value> {
    stdout
        .lines()
        .map(|line| {
            serde_json::from_str(line)
                .unwrap_or_else(|error| panic!("robot stdout line is not JSON ({error}): {line:?}"))
        })
        .collect()
}

fn private_tempdir_in(root: &std::path::Path, prefix: &str) -> tempfile::TempDir {
    let directory = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in(root)
        .unwrap_or_else(|error| panic!("private temporary directory {prefix}: {error}"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;

        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o700))
            .unwrap_or_else(|error| panic!("private temporary directory {prefix}: {error}"));
    }
    directory
}

fn private_external_temp_root(prefix: &str) -> tempfile::TempDir {
    let project = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .canonicalize()
        .expect("canonical project root");
    let platform_temp = std::env::temp_dir();
    if let Ok(platform_temp) = platform_temp.canonicalize()
        && !platform_temp.starts_with(&project)
        && !project.starts_with(&platform_temp)
        && let Ok(directory) = tempfile::Builder::new()
            .prefix(prefix)
            .tempdir_in(&platform_temp)
    {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o700))
                .unwrap_or_else(|error| panic!("private external root {prefix}: {error}"));
        }
        return directory;
    }
    let project_parent = project.parent().expect("project parent");
    private_tempdir_in(project_parent, prefix)
}

fn run_agent_command(binary: &str, args: &[&str]) -> std::process::Output {
    ProcessCommand::new(binary)
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("agent command {args:?} failed to execute: {error}"))
}

#[cfg(unix)]
fn wait_for_pid_witness(
    path: &std::path::Path,
    deadline: std::time::Instant,
    parent: &mut std::process::Child,
) -> rustix::process::Pid {
    loop {
        if let Ok(text) = std::fs::read_to_string(path)
            && let Ok(raw) = text.parse::<i32>()
            && let Some(pid) = rustix::process::Pid::from_raw(raw)
        {
            return pid;
        }
        match parent.try_wait() {
            Ok(Some(status)) => panic!(
                "PID-witness fixture exited before publishing {}: {status}",
                path.display()
            ),
            Ok(None) => {}
            Err(error) => {
                let _ = parent.kill();
                let _ = parent.wait();
                panic!(
                    "could not inspect PID-witness fixture while waiting for {}: {error}",
                    path.display()
                );
            }
        }
        if std::time::Instant::now() >= deadline {
            let _ = parent.kill();
            let _ = parent.wait();
            panic!(
                "PID witness was not published before the deadline: {}",
                path.display()
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[cfg(unix)]
#[test]
fn comparison_cancel_probe_rejects_an_unleased_process_group_root() {
    use std::os::unix::process::CommandExt as _;

    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .arg("__comparison-cancel-probe")
        .process_group(0)
        .env_remove("FRANKEN_WHISPER_PARENT_LIVENESS_FD")
        .env_remove("FRANKEN_WHISPER_PARENT_LIVENESS_PID")
        .output()
        .expect("run unleased cancellation-probe root");
    assert!(
        !output.status.success(),
        "a fresh process-group root must not authenticate without the inherited liveness lease"
    );
}

#[cfg(unix)]
#[test]
fn abrupt_comparison_parent_death_terminates_the_complete_worker_group() {
    let directory = private_external_temp_root("fw-abrupt-parent-");
    let root_pid_path = directory.path().join("root.pid");
    let descendant_pid_path = directory.path().join("descendant.pid");
    let mut parent = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args([
            "__comparison-cancel-probe",
            "--lease-parent",
            "--root-pid-file",
            root_pid_path.to_str().expect("UTF-8 root PID path"),
            "--descendant-pid-file",
            descendant_pid_path
                .to_str()
                .expect("UTF-8 descendant PID path"),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn abrupt-parent fixture");

    // Debug builds on macOS may spend several seconds initializing each of the
    // three nested CLI processes. The complete integration suite also launches
    // many agent-discovery subprocesses concurrently, so setup gets a generous
    // scheduling window; the post-kill cleanup contract remains two seconds.
    let root_deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let root_pid = wait_for_pid_witness(&root_pid_path, root_deadline, &mut parent);
    let descendant_deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let descendant_pid =
        wait_for_pid_witness(&descendant_pid_path, descendant_deadline, &mut parent);
    assert_eq!(
        rustix::process::getpgid(Some(root_pid)).expect("worker process group"),
        root_pid
    );
    assert_eq!(
        rustix::process::getpgid(Some(descendant_pid)).expect("descendant process group"),
        root_pid
    );
    assert!(
        parent.try_wait().expect("inspect fixture parent").is_none(),
        "fixture parent exited before abrupt termination"
    );

    parent.kill().expect("abruptly terminate fixture parent");
    parent.wait().expect("reap fixture parent");

    let cleanup_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        match rustix::process::test_kill_process_group(root_pid) {
            Err(error) if error == rustix::io::Errno::SRCH => break,
            _ if std::time::Instant::now() < cleanup_deadline => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            result => {
                let _ =
                    rustix::process::kill_process_group(root_pid, rustix::process::Signal::KILL);
                panic!("worker group survived abrupt parent death: {result:?}");
            }
        }
    }
}

#[test]
fn packaged_binary_names_share_version_help_and_schema_contracts() {
    let long = env!("CARGO_BIN_EXE_franken_whisper");
    let short = env!("CARGO_BIN_EXE_fw");

    for args in [
        &["--version"][..],
        &["--help"][..],
        &["robot", "schema"][..],
    ] {
        let long_output = run_agent_command(long, args);
        let short_output = run_agent_command(short, args);
        assert!(
            long_output.status.success(),
            "long binary failed for {args:?}"
        );
        assert!(
            short_output.status.success(),
            "short binary failed for {args:?}"
        );
        if args == ["--help"] {
            let long_help = std::str::from_utf8(&long_output.stdout)
                .expect("long-form help must be valid UTF-8");
            let short_help = std::str::from_utf8(&short_output.stdout)
                .expect("short-form help must be valid UTF-8");
            assert!(long_help.contains("Usage: franken_whisper <COMMAND>"));
            assert!(short_help.contains("Usage: fw <COMMAND>"));
            assert_eq!(
                long_help.replace(
                    "Usage: franken_whisper <COMMAND>",
                    "Usage: <BINARY> <COMMAND>"
                ),
                short_help.replace("Usage: fw <COMMAND>", "Usage: <BINARY> <COMMAND>"),
                "help contract drift beyond the intentionally invoked binary name"
            );
        } else {
            assert_eq!(
                long_output.stdout, short_output.stdout,
                "stdout drift for {args:?}"
            );
        }
        assert_eq!(
            long_output.stderr, short_output.stderr,
            "stderr drift for {args:?}"
        );
        if args == ["--version"] {
            let version =
                String::from_utf8(long_output.stdout).expect("version report must be valid UTF-8");
            assert_eq!(
                version.lines().next(),
                Some(concat!("franken_whisper ", env!("CARGO_PKG_VERSION"))),
                "Clap must add the command name exactly once"
            );
        }
    }
}

#[test]
fn robot_help_remains_human_help_for_both_binary_names() {
    for binary in [
        env!("CARGO_BIN_EXE_franken_whisper"),
        env!("CARGO_BIN_EXE_fw"),
    ] {
        let output = run_agent_command(binary, &["robot", "--help"]);
        assert!(output.status.success());
        assert!(output.stderr.is_empty());
        let stdout = String::from_utf8(output.stdout).expect("help must be UTF-8");
        assert!(stdout.contains("Usage:"));
        assert!(stdout.contains("triage"));
        assert!(!stdout.contains("\"event\":\"run_error\""));
    }
}

#[test]
fn agent_discovery_json_commands_are_single_line_and_path_safe() {
    let binary = env!("CARGO_BIN_EXE_fw");
    for args in [
        &["capabilities", "--json"][..],
        &["models", "--json"][..],
        &["doctor", "--json"][..],
        &["robot", "triage"][..],
        &["robot", "schema"][..],
    ] {
        let output = run_agent_command(binary, args);
        assert!(
            output.status.success(),
            "agent discovery command {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stderr.is_empty(), "stderr pollution for {args:?}");
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 agent JSON");
        assert_eq!(
            stdout.lines().count(),
            1,
            "expected one JSON line for {args:?}"
        );
        let value: serde_json::Value =
            serde_json::from_str(stdout.trim()).expect("valid agent discovery JSON");
        assert!(value.is_object(), "object response for {args:?}");
        if args == ["models", "--json"] {
            assert_eq!(value["local_paths_emitted"], false);
            let encoded = serde_json::to_string(&value).expect("re-encode model registry");
            assert!(!encoded.contains("/Users/"));
            assert!(!encoded.contains("/home/"));
            assert!(encoded.contains("github_release_with_license_and_notice"));
        }
    }
}

#[test]
fn release_model_sentinels_ignore_same_named_cwd_files() {
    let runtime = tempdir().expect("isolated runtime directory");
    let cache = tempdir().expect("isolated model cache");
    let home = tempdir().expect("isolated home");

    let mut valid_header = Vec::new();
    valid_header.extend_from_slice(&0x6767_6d6cu32.to_le_bytes());
    for value in [51865i32, 1500, 384, 6, 4, 448, 384, 6, 4, 80, 1] {
        valid_header.extend_from_slice(&value.to_le_bytes());
    }
    for name in ["default", "DEFAULT", "large-v3-turbo"] {
        std::fs::write(runtime.path().join(name), &valid_header).expect("write CWD collision");
    }

    let report_for = |spec: &str| -> serde_json::Value {
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
            .args(["models", "--json"])
            .current_dir(runtime.path())
            .env("HOME", home.path())
            .env("FRANKEN_WHISPER_MODEL_DIR", cache.path())
            .env("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL", spec)
            .env_remove("FRANKEN_WHISPER_TEST_MODEL_DIR")
            .output()
            .expect("run model report");
        assert!(
            output.status.success(),
            "model report failed for {spec:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("model report JSON")
    };

    for sentinel in ["default", "DEFAULT", "large-v3-turbo"] {
        let report = report_for(sentinel);
        let whisper = report["models"]
            .as_array()
            .expect("models array")
            .iter()
            .find(|entry| entry["id"] == "native-whisper-ggml")
            .expect("Whisper model entry");
        assert_eq!(
            whisper["installed"], false,
            "bare sentinel {sentinel:?} must not resolve through CWD"
        );
        assert_eq!(whisper["default_release_package_installed"], false);
    }

    let missing_binary = runtime.path().join("missing-backend-binary");
    for sentinel in ["default", "large-v3-turbo"] {
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
            .args(["robot", "backends"])
            .current_dir(runtime.path())
            .env("HOME", home.path())
            .env("FRANKEN_WHISPER_MODEL_DIR", cache.path())
            .env("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL", sentinel)
            .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &missing_binary)
            .env("FRANKEN_WHISPER_INSANELY_FAST_BIN", &missing_binary)
            .env("FRANKEN_WHISPER_PYTHON_BIN", &missing_binary)
            .env_remove("FRANKEN_WHISPER_TEST_MODEL_DIR")
            .output()
            .expect("run backend discovery");
        assert!(output.status.success(), "backend discovery must succeed");
        let report: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("backend discovery JSON");
        let backends = report["backends"].as_array().expect("backends array");
        for native_name in [
            "whisper.cpp-native",
            "insanely-fast-native",
            "whisper-diarization-native",
        ] {
            let backend = backends
                .iter()
                .find(|entry| entry["name"] == native_name)
                .expect("native backend entry");
            assert_eq!(
                backend["available"], false,
                "CWD collision must not make {native_name} available for {sentinel}"
            );
        }
    }

    let voiced_wav = runtime.path().join("voiced.wav");
    let wav_spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&voiced_wav, wav_spec).expect("create voiced WAV");
    for index in 0..1_600 {
        writer
            .write_sample(if index % 2 == 0 {
                8_000_i16
            } else {
                -8_000_i16
            })
            .expect("write voiced sample");
    }
    writer.finalize().expect("finalize voiced WAV");

    for sentinel in ["default", "large-v3-turbo"] {
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
            .args([
                "robot",
                "run",
                "--input",
                voiced_wav.to_str().expect("UTF-8 WAV path"),
                "--backend",
                "whisper-cpp",
                "--model",
                sentinel,
                "--no-persist",
                "--no-diarize",
            ])
            .current_dir(runtime.path())
            .env("HOME", home.path())
            .env("FRANKEN_WHISPER_MODEL_DIR", cache.path())
            .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "1")
            .env("FRANKEN_WHISPER_NATIVE_ROLLOUT_STAGE", "sole")
            .env("FRANKEN_WHISPER_WAV_PASSTHROUGH", "1")
            .env_remove("FRANKEN_WHISPER_TEST_MODEL_DIR")
            .output()
            .expect("run native request");
        assert!(
            !output.status.success(),
            "missing release package must fail"
        );
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 robot output");
        let run_error = robot_events(&stdout)
            .into_iter()
            .find(|event| event["event"] == "run_error")
            .expect("terminal run_error");
        assert_eq!(run_error["code"], "FW-BACKEND-UNAVAILABLE");
        let message = run_error["message"].as_str().expect("error message");
        assert!(
            message.contains("no usable copy of the default Whisper model"),
            "execution must report the release package's absence: {message}"
        );
        assert!(
            !message.contains(runtime.path().to_string_lossy().as_ref()),
            "execution must not report the same-named CWD file: {message}"
        );
    }

    let explicit = runtime.path().join("default");
    let report = report_for(explicit.to_str().expect("UTF-8 explicit path"));
    let whisper = report["models"]
        .as_array()
        .expect("models array")
        .iter()
        .find(|entry| entry["id"] == "native-whisper-ggml")
        .expect("Whisper model entry");
    assert_eq!(
        whisper["installed"], true,
        "an explicit path with a reserved basename remains a custom model"
    );
    assert_eq!(whisper["default_release_package_installed"], false);
}

/// The first run after an install has no models. Its error must say which one is
/// missing and how to get it, once, however many engines were considered.
#[test]
fn a_missing_model_is_reported_once_with_the_command_that_installs_it() {
    let dir = tempdir().expect("isolated home and model cache");
    let input = dir.path().join("voiced.wav");
    std::fs::write(&input, include_bytes!("fixtures/native/jfk_cut8.bin")).unwrap();

    let cases: [(&[&str], &str); 5] = [
        (&[], "`fw pull whisper`"),
        (&["--backend", "whisper-cpp"], "`fw pull whisper`"),
        (&["--speculative"], "`fw pull whisper`"),
        (&["--model", "tiny.en"], "`fw pull tiny-en`"),
        (&["--model", "mistyped"], "`fw pull whisper`"),
    ];
    for (args, command) in cases {
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
            .args(["robot", "run", "--no-persist", "--input"])
            .arg(&input)
            .args(args)
            .env("HOME", dir.path())
            .env("FRANKEN_WHISPER_MODEL_DIR", dir.path().join("models"))
            .env("FRANKEN_WHISPER_STATE_DIR", dir.path().join("state"))
            .env("FRANKEN_WHISPER_WAV_PASSTHROUGH", "1")
            .env("RUST_LOG", "franken_whisper=info")
            .env_remove("RUST_LOG_FORMAT")
            .env_remove("FRANKEN_WHISPER_TEST_MODEL_DIR")
            .env_remove("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL")
            .env_remove("FRANKEN_WHISPER_NATIVE_EXECUTION")
            .env_remove("FRANKEN_WHISPER_NATIVE_ROLLOUT_STAGE")
            .output()
            .expect("run without any model");
        assert!(!output.status.success(), "{args:?} must fail");
        let events = ndjson_lines(&output);
        let error = events
            .iter()
            .find(|event| event["event"] == "run_error")
            .expect("terminal run_error");
        assert_eq!(error["code"], "FW-BACKEND-UNAVAILABLE", "{args:?}");
        let message = error["message"].as_str().expect("error message");
        assert_eq!(message.matches("fw pull").count(), 1, "{args:?}: {message}");
        assert!(message.contains(command), "{args:?}: {message}");

        // This stderr is a pipe, so its log lines carry no colour codes.
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("INFO"), "{args:?}: {stderr}");
        assert!(!stderr.contains('\u{1b}'), "{args:?}: {stderr:?}");
    }
}

/// A 48-byte header admits the custom model to the native route, but has no
/// weights. This separates routing from model loading without a large fixture.
#[test]
fn insanely_fast_diarization_uses_the_requested_model_for_token_admission() {
    let dir = tempdir().expect("isolated routes");
    let header = dir.path().join("custom.bin");
    let mut bytes = 0x6767_6d6cu32.to_le_bytes().to_vec();
    for value in [51865i32, 1500, 384, 6, 4, 448, 384, 6, 4, 80, 1] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(&header, bytes).unwrap();
    let missing = dir.path().join("missing.bin");
    let input = dir.path().join("voiced.wav");
    std::fs::write(&input, include_bytes!("fixtures/native/jfk_cut8.bin")).unwrap();

    let run = |default: &std::path::Path, model: &std::path::Path, bridge: &std::path::Path| {
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
            .args([
                "robot",
                "run",
                "--backend",
                "insanely-fast",
                "--diarize",
                "--no-persist",
                "--threads",
                "1",
            ])
            .arg("--input")
            .arg(&input)
            .arg("--model")
            .arg(model)
            .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "1")
            .env("FRANKEN_WHISPER_NATIVE_ROLLOUT_STAGE", "primary")
            .env("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL", default)
            .env("FRANKEN_WHISPER_INSANELY_FAST_BIN", bridge)
            .env("FRANKEN_WHISPER_WAV_PASSTHROUGH", "1")
            .env("FRANKEN_WHISPER_STATE_DIR", dir.path().join("state"))
            .env_remove("FRANKEN_WHISPER_HF_TOKEN")
            .env_remove("HF_TOKEN")
            .output()
            .expect("run isolated token-free request");
        assert!(!output.status.success());
        let events = ndjson_lines(&output);
        events
            .iter()
            .find(|event| event["event"] == "run_error")
            .and_then(|event| event["message"].as_str())
            .expect("terminal error")
            .to_owned()
    };

    let error = run(&missing, &header, &missing);
    assert!(error.contains("failed and bridge unavailable"), "{error}");

    let bridge = std::path::Path::new(env!("CARGO_BIN_EXE_fw"));
    let error = run(&header, &missing, bridge);
    assert!(
        error.contains("diarization via the insanely-fast bridge requires an HF token"),
        "{error}"
    );
    assert!(!error.contains("bridge fallback failed"), "{error}");

    let error = run(&missing, &header, bridge);
    assert!(error.contains("bridge fallback failed"), "{error}");
    assert!(error.contains("requires an HF token"), "{error}");
}

#[test]
fn listen_tty_relay_keeps_pre_session_errors_in_one_wire_format() {
    for extra_args in [
        vec!["--source", "file-replay"], // semantic validation before model load
        vec!["--step-ms", "not-a-number"], // Clap failure before dispatch
        vec!["--list-devices"],          // output modes conflict
    ] {
        let mut sender = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
            .args(["robot", "listen", "--tty-frames"])
            .args(&extra_args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn TTY listen producer");
        let receiver = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
            .args(["tty-audio", "decode-transcript"])
            .stdin(sender.stdout.take().expect("sender pipe"))
            .output()
            .expect("run TTY receiver");
        let sender = sender.wait_with_output().expect("reap sender");
        assert!(
            !sender.status.success(),
            "invalid sender args: {extra_args:?}"
        );
        assert_eq!(
            receiver.status.code(),
            Some(1),
            "remote failure must propagate"
        );
        let events: Vec<serde_json::Value> = String::from_utf8(receiver.stdout)
            .expect("UTF-8 events")
            .lines()
            .map(|line| serde_json::from_str(line).expect("restored JSON"))
            .collect();
        assert_eq!(
            events.len(),
            1,
            "exactly the original run_error: {events:?}"
        );
        assert_eq!(events[0]["event"], "run_error");
        assert_eq!(events[0]["code"], "FW-INVALID-REQUEST");
        assert!(
            !events[0]["message"]
                .as_str()
                .unwrap()
                .contains("tty listen"),
            "receiver must preserve the producer's error instead of replacing it"
        );
    }
}

#[test]
fn tty_transcript_receiver_preserves_success_cancellation_and_transport_failure_status() {
    use franken_whisper::robot::{
        self, ListenSessionInfo, ListenSessionStats, NdjsonStreamValidator, StreamOutcome,
    };
    use franken_whisper::tty_audio::{ListenFrameWriter, SessionCloseReason};
    use std::io::Write;

    let events = vec![
        robot::listen_session_start_value(
            "relay",
            0,
            "t0",
            &ListenSessionInfo {
                source: "file-replay".to_owned(),
                capture_backend: "none".to_owned(),
                device: "fixture".to_owned(),
                sample_rate_hz: 16_000,
                fast_model: "tiny.en".to_owned(),
                quality_model: None,
                diarization: None,
                policy: "alignatt".to_owned(),
                step_ms: 300,
                partials: true,
                vad: json!({"enabled": true}),
            },
        ),
        robot::listen_session_stats_value("relay", 1, "t1", &ListenSessionStats::default(), true),
    ];
    for (reason, expected_code) in [
        (SessionCloseReason::Normal, 0),
        (SessionCloseReason::PeerRequested, 130),
    ] {
        let mut wire = Vec::new();
        let mut encoder = ListenFrameWriter::new(&mut wire, 2).expect("encoder");
        for event in &events {
            encoder.emit_event(event.clone()).expect("event");
        }
        encoder.finish(reason).expect("close");
        let mut receiver = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
            .args(["tty-audio", "decode-transcript"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("receiver");
        receiver
            .stdin
            .take()
            .expect("stdin")
            .write_all(&wire)
            .expect("write frames");
        let output = receiver.wait_with_output().expect("wait receiver");
        assert_eq!(output.status.code(), Some(expected_code));
        let restored: Vec<serde_json::Value> = String::from_utf8(output.stdout)
            .expect("UTF-8 events")
            .lines()
            .map(|line| serde_json::from_str(line).expect("event"))
            .collect();
        assert_eq!(restored, events);
        NdjsonStreamValidator::new(StreamOutcome::Success)
            .validate(&restored)
            .expect("restored terminal stream");
    }

    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
        .args(["tty-audio", "decode-transcript"])
        .stdin(Stdio::null())
        .output()
        .expect("truncated receiver");
    assert_eq!(output.status.code(), Some(1));
    let error: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("structured transport error");
    assert_eq!(error["event"], "run_error");
    assert_eq!(error["code"], "FW-INVALID-REQUEST");
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .contains("without session_close")
    );

    let remote_error = json!({
        "event": "run_error",
        "schema_version": robot::ROBOT_SCHEMA_VERSION,
        "code": "FW-BACKEND-UNAVAILABLE",
        "message": "original remote model failure",
    });
    for remote_events in [
        vec![remote_error.clone()],
        vec![events[0].clone(), remote_error],
    ] {
        let mut wire = Vec::new();
        let mut encoder = ListenFrameWriter::new(&mut wire, 2).expect("encoder");
        for event in &remote_events {
            encoder.emit_event(event.clone()).expect("remote event");
        }
        encoder
            .finish(SessionCloseReason::Error)
            .expect("error close");
        let close_start = wire[..wire.len() - 1]
            .iter()
            .rposition(|byte| *byte == b'\n')
            .expect("close line")
            + 1;
        let open = &wire[..close_start];
        for (case, damaged) in [
            ("missing close", open.to_vec()),
            ("malformed close", [open, b"{invalid close}\n"].concat()),
            (
                "post-close garbage",
                [wire.as_slice(), b"unexpected garbage\n"].concat(),
            ),
        ] {
            let mut receiver = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
                .args(["tty-audio", "decode-transcript"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("receiver");
            receiver
                .stdin
                .take()
                .expect("stdin")
                .write_all(&damaged)
                .expect("write frames");
            let output = receiver.wait_with_output().expect("wait receiver");
            assert_eq!(output.status.code(), Some(1), "{case}");
            let restored: Vec<serde_json::Value> = String::from_utf8(output.stdout)
                .expect("UTF-8 events")
                .lines()
                .map(|line| serde_json::from_str(line).expect("event"))
                .collect();
            assert_eq!(
                restored, remote_events,
                "{case}: preserve the sole remote fatal terminal"
            );
            if remote_events.len() > 1 {
                NdjsonStreamValidator::new(StreamOutcome::Fatal)
                    .validate(&restored)
                    .expect("restored fatal stream");
            }
        }
    }
}

#[test]
#[cfg(unix)]
fn tty_transcript_receiver_cancels_a_stalled_open_pipe_without_duplicate_terminals() {
    use franken_whisper::robot::{self, ListenSessionInfo, NdjsonStreamValidator, StreamOutcome};
    use franken_whisper::tty_audio::ListenFrameWriter;
    use std::io::Write;
    use std::time::{Duration, Instant};

    let start = robot::listen_session_start_value(
        "relay",
        0,
        "t0",
        &ListenSessionInfo {
            source: "file-replay".to_owned(),
            capture_backend: "none".to_owned(),
            device: "fixture".to_owned(),
            sample_rate_hz: 16_000,
            fast_model: "tiny.en".to_owned(),
            quality_model: None,
            diarization: None,
            policy: "alignatt".to_owned(),
            step_ms: 300,
            partials: true,
            vad: json!({"enabled": true}),
        },
    );
    let remote_error = json!({
        "event": "run_error", "schema_version": robot::ROBOT_SCHEMA_VERSION,
        "code": "FW-BACKEND-UNAVAILABLE", "message": "original remote failure",
    });
    for already_fatal in [false, true] {
        let runtime = tempdir().expect("receiver output directory");
        let output_path = runtime.path().join("events.ndjson");
        let stdout = std::fs::File::create(&output_path).expect("receiver output file");
        let mut receiver = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
            .args(["tty-audio", "decode-transcript"])
            .stdin(Stdio::piped())
            .stdout(stdout)
            .stderr(Stdio::piped())
            .spawn()
            .expect("receiver");
        let mut input = receiver.stdin.take().expect("keep stdin pipe open");
        let mut expected = vec![start.clone()];
        if already_fatal {
            expected.push(remote_error.clone());
        }
        let mut wire = Vec::new();
        let mut encoder = ListenFrameWriter::new(&mut wire, 2).expect("encoder");
        for event in &expected {
            encoder.emit_event(event.clone()).expect("event");
        }
        // Deliberately omit close and keep the OS pipe open.
        input.write_all(&wire).expect("write framed prefix");

        let ready_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let text = std::fs::read_to_string(&output_path).expect("receiver output");
            let emitted = text
                .lines()
                .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
                .count();
            if emitted == expected.len() {
                break;
            }
            if let Some(status) = receiver.try_wait().expect("poll receiver") {
                panic!("receiver exited before the framed prefix was flushed: {status}; {text}");
            }
            if Instant::now() >= ready_deadline {
                let _ = receiver.kill();
                let _ = receiver.wait();
                panic!("receiver did not flush the framed prefix while stdin stayed open: {text}");
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        assert!(
            ProcessCommand::new("kill")
                .arg("-INT")
                .arg(receiver.id().to_string())
                .status()
                .expect("signal receiver")
                .success()
        );
        let exit_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if receiver.try_wait().expect("poll cancellation").is_some() {
                break;
            }
            if Instant::now() >= exit_deadline {
                let _ = receiver.kill();
                let _ = receiver.wait();
                panic!("SIGINT did not stop the receiver while its stdin pipe remained open");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let output = receiver
            .wait_with_output()
            .expect("reap cancelled receiver");
        assert_eq!(
            output.status.code(),
            Some(130),
            "stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        drop(input); // Exit must not depend on this EOF.
        let text = std::fs::read_to_string(output_path).expect("final receiver output");
        let restored: Vec<serde_json::Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("restored JSON"))
            .collect();
        if already_fatal {
            assert_eq!(
                restored, expected,
                "retain the sole remote fatal on local cancellation"
            );
        } else {
            assert_eq!(&restored[..expected.len()], &expected);
            assert_eq!(restored.len(), expected.len() + 1);
            assert_eq!(restored.last().unwrap()["code"], "FW-CANCELLED");
        }
        NdjsonStreamValidator::new(StreamOutcome::Fatal)
            .validate(&restored)
            .expect("cancelled receiver has exactly one valid fatal terminal");
    }
}

#[test]
fn listen_pinned_fast_lane_names_reject_unauthenticated_cache_files() {
    let runtime = tempdir().expect("isolated runtime directory");
    let cache = tempdir().expect("isolated model cache");
    let home = tempdir().expect("isolated home");
    let cache_root = cache.path().join("whisper");

    for (artifact_version, filename) in [
        (
            franken_whisper::model_distribution::TINY_EN_ARTIFACT_VERSION,
            franken_whisper::model_distribution::TINY_EN_WEIGHTS_FILENAME,
        ),
        (
            franken_whisper::model_distribution::TINY_ARTIFACT_VERSION,
            franken_whisper::model_distribution::TINY_WEIGHTS_FILENAME,
        ),
    ] {
        let directory = cache_root.join(artifact_version);
        std::fs::create_dir_all(&directory).expect("create fast-lane package directory");
        let mut valid_header = [0_u8; 48];
        valid_header[0..4].copy_from_slice(&0x6767_6d6c_u32.to_le_bytes());
        valid_header[44..48].copy_from_slice(&1_i32.to_le_bytes());
        std::fs::write(directory.join(filename), valid_header)
            .expect("write header-valid but unauthenticated package");
    }

    let assert_rejected = |case: &str, extra_args: &[&str], expected_filename: &str| {
        let command = if expected_filename.ends_with(".en.bin") {
            "run `fw pull tiny-en`"
        } else {
            "run `fw pull tiny`"
        };
        let mut args = vec![
            "robot",
            "listen",
            "--source",
            "stdin-pcm",
            "--quality-model",
            "none",
            "--no-persist",
        ];
        args.extend_from_slice(extra_args);
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
            .args(&args)
            .current_dir(runtime.path())
            .env("HOME", home.path())
            .env("FRANKEN_WHISPER_MODEL_DIR", cache.path())
            .env_remove("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL")
            .env_remove("FRANKEN_WHISPER_TEST_MODEL_DIR")
            .output()
            .unwrap_or_else(|error| panic!("run listen case {case}: {error}"));

        assert!(!output.status.success(), "{case} must fail closed");
        let events: Vec<serde_json::Value> = String::from_utf8(output.stdout)
            .expect("UTF-8 robot output")
            .lines()
            .map(|line| serde_json::from_str(line).expect("NDJSON event"))
            .collect();
        assert!(
            events.iter().all(|event| event["event"] != "session_start"),
            "{case} emitted readiness before authenticating the fast lane"
        );
        let error = events
            .iter()
            .find(|event| event["event"] == "run_error")
            .unwrap_or_else(|| panic!("{case} missing terminal run_error: {events:?}"));
        assert_eq!(error["code"], "FW-MISSING-ARTIFACT", "{case}");
        assert!(
            error["message"].as_str().is_some_and(
                |message| message.contains(expected_filename) && message.contains(command)
            ),
            "{case} did not identify the unauthenticated package or how to install it: {error}"
        );
    };

    assert_rejected(
        "default multilingual tiny",
        &[],
        franken_whisper::model_distribution::TINY_WEIGHTS_FILENAME,
    );
    assert_rejected(
        "language-selected tiny.en",
        &["--language", "en"],
        franken_whisper::model_distribution::TINY_EN_WEIGHTS_FILENAME,
    );
    assert_rejected(
        "explicit bare tiny",
        &["--fast-model", "tiny"],
        franken_whisper::model_distribution::TINY_WEIGHTS_FILENAME,
    );
    assert_rejected(
        "explicit bare tiny.en",
        &["--fast-model", "tiny.en"],
        franken_whisper::model_distribution::TINY_EN_WEIGHTS_FILENAME,
    );
}

#[test]
fn robot_syntax_errors_are_one_json_line_with_usage_exit_code() {
    let output = run_agent_command(
        env!("CARGO_BIN_EXE_fw"),
        &["robot", "run", "--inpt", "private-call.m4a"],
    );
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 robot syntax error");
    assert_eq!(stdout.lines().count(), 1);
    let value: serde_json::Value = serde_json::from_str(stdout.trim()).expect("JSON syntax error");
    assert_eq!(value["event"], "run_error");
    assert_eq!(value["code"], "FW-INVALID-REQUEST");
    assert!(!stdout.contains("private-call.m4a"));
}

#[test]
fn sortformer_runtime_errors_are_one_path_safe_json_line() {
    let cache = tempfile::tempdir().expect("isolated model cache");
    let private_input = "/private/confidential/customer-call.m4a";
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_fw"))
        .args(["sortformer-diarize", "--input", private_input])
        .env("FRANKEN_WHISPER_MODEL_DIR", cache.path())
        .output()
        .expect("run Sortformer command");
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 Sortformer error");
    assert_eq!(stdout.lines().count(), 1);
    let value: serde_json::Value = serde_json::from_str(stdout.trim()).expect("JSON runtime error");
    assert_eq!(value["schema_version"], "sortformer-diarization-v1");
    assert_eq!(
        value["certification"],
        franken_whisper::sortformer_conformance::SORTFORMER_CERTIFICATION_STATUS
    );
    assert_eq!(value["status"], "error");
    assert_eq!(value["local_paths_emitted"], false);
    assert!(!stdout.contains(private_input));
    assert!(!stdout.contains(cache.path().to_string_lossy().as_ref()));
}

#[test]
fn sortformer_syntax_errors_are_one_path_safe_json_line() {
    let private_input = "/private/confidential/customer-call.m4a";
    let output = run_agent_command(
        env!("CARGO_BIN_EXE_fw"),
        &["sortformer-diarize", "--inpt", private_input],
    );
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 Sortformer syntax error");
    assert_eq!(stdout.lines().count(), 1);
    let value: serde_json::Value = serde_json::from_str(stdout.trim()).expect("JSON syntax error");
    assert_eq!(value["schema_version"], "sortformer-diarization-v1");
    assert_eq!(
        value["certification"],
        franken_whisper::sortformer_conformance::SORTFORMER_CERTIFICATION_STATUS
    );
    assert_eq!(value["code"], "FW-INVALID-REQUEST");
    assert_eq!(value["local_paths_emitted"], false);
    assert!(!stdout.contains(private_input));
}

#[test]
fn json_model_pull_syntax_errors_are_one_path_safe_json_line() {
    let output = run_agent_command(
        env!("CARGO_BIN_EXE_fw"),
        &["pull", "sortformer", "--json", "--unknown-private-flag"],
    );
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 pull syntax error");
    assert_eq!(stdout.lines().count(), 1);
    let value: serde_json::Value = serde_json::from_str(stdout.trim()).expect("JSON syntax error");
    assert_eq!(value["schema_version"], "franken-whisper-model-pull-v2");
    assert!(value["model"].is_null());
    assert_eq!(value["code"], "FW-INVALID-REQUEST");
    assert_eq!(value["local_paths_emitted"], false);
    assert!(!stdout.contains("unknown-private-flag"));
}

#[test]
fn json_model_pull_runtime_errors_are_one_path_safe_json_line() {
    let private_relative_cache = "private/customer/cache";
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_fw"))
        .args(["pull", "sortformer", "--json"])
        .env("FRANKEN_WHISPER_MODEL_DIR", private_relative_cache)
        .output()
        .expect("run model-pull command");
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 pull runtime error");
    assert_eq!(stdout.lines().count(), 1);
    let value: serde_json::Value = serde_json::from_str(stdout.trim()).expect("JSON runtime error");
    assert_eq!(value["schema_version"], "franken-whisper-model-pull-v2");
    assert_eq!(value["status"], "error");
    assert_eq!(value["local_paths_emitted"], false);
    assert!(!stdout.contains(private_relative_cache));
}

// ---------------------------------------------------------------------------
// Storage: runs get --id
// ---------------------------------------------------------------------------

fn fixture_report(id: &str, db_path: &std::path::Path) -> RunReport {
    RunReport {
        run_id: id.to_owned(),
        started_at_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
        finished_at_rfc3339: "2026-02-22T00:00:05Z".to_owned(),
        input_path: "test.wav".to_owned(),
        normalized_wav_path: "normalized.wav".to_owned(),
        request: TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("test.wav"),
            },
            backend: BackendKind::Auto,
            model: None,
            language: Some("en".to_owned()),
            translate: false,
            diarize: false,
            persist: true,
            db_path: db_path.to_path_buf(),
            timeout_ms: None,
            backend_params: franken_whisper::model::BackendParams::default(),
        },
        result: TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: "integration test transcript".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![
                TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(2.0),
                    text: "integration test".to_owned(),
                    speaker: Some("SPEAKER_00".to_owned()),
                    confidence: Some(0.92),
                },
                TranscriptionSegment {
                    start_sec: Some(2.0),
                    end_sec: Some(4.0),
                    text: "transcript".to_owned(),
                    speaker: None,
                    confidence: None,
                },
            ],
            acceleration: None,
            diarization: None,
            raw_output: json!({"test": true}),
            artifact_paths: vec![],
        },
        events: vec![
            RunEvent {
                seq: 1,
                ts_rfc3339: "2026-02-22T00:00:01Z".to_owned(),
                stage: "ingest".to_owned(),
                code: "ingest.ok".to_owned(),
                message: "materialized".to_owned(),
                payload: json!({}),
            },
            RunEvent {
                seq: 2,
                ts_rfc3339: "2026-02-22T00:00:03Z".to_owned(),
                stage: "backend".to_owned(),
                code: "backend.ok".to_owned(),
                message: "done".to_owned(),
                payload: json!({"segments": 2}),
            },
        ],
        warnings: vec![],
        evidence: vec![],
        trace_id: "00000000000000000000000000000000".to_owned(),
        replay: franken_whisper::model::ReplayEnvelope::default(),
    }
}

#[cfg(unix)]
fn ffmpeg_available() -> bool {
    ProcessCommand::new("ffmpeg")
        .args(["-hide_banner", "-version"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// Put the tracked stub script `tests/fixtures/cli/<stub>` at `dir/<link_name>`
/// as a symlink and return that path (bd-wijg).
///
/// No test here writes a script that is then exec'd. On Linux, execve fails
/// with ETXTBSY while any process holds the file open for writing, and a child
/// that another test thread forks while `std::fs::write` has the file open
/// inherits that descriptor and keeps it until the child itself execs: the
/// writer closing (or renaming) its own copy does not release the inode. A
/// symlink is created without opening its target, and nothing opens the
/// tracked scripts for writing, so the exec cannot meet a writer.
#[cfg(unix)]
fn link_tracked_stub(dir: &std::path::Path, stub: &str, link_name: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let target = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/cli")
        .join(stub);
    let mode = std::fs::metadata(&target)
        .unwrap_or_else(|error| panic!("tracked stub {}: {error}", target.display()))
        .permissions()
        .mode();
    assert_eq!(
        mode & 0o111,
        0o111,
        "tracked stub {} must be executable (git mode 100755)",
        target.display()
    );
    std::fs::create_dir_all(dir).expect("create stub directory");
    let link = dir.join(link_name);
    std::os::unix::fs::symlink(&target, &link)
        .unwrap_or_else(|error| panic!("link {} -> {}: {error}", link.display(), target.display()));
    link
}

/// `FW_TEST_STUB_LOG` (optional) records `<model>\t<output prefix>` per
/// invocation so tests can assert which work directory each run used.
#[cfg(unix)]
fn write_whisper_cpp_stub_binary(dir: &std::path::Path) -> PathBuf {
    link_tracked_stub(dir, "whisper_cpp_stub.sh", "whisper_cpp_stub.sh")
}

#[cfg(unix)]
fn write_whisper_cpp_zero_duration_word_stub_binary(dir: &std::path::Path) -> PathBuf {
    link_tracked_stub(
        dir,
        "whisper_cpp_zero_duration_word_stub.sh",
        "whisper_cpp_zero_duration_word_stub.sh",
    )
}

#[cfg(unix)]
fn write_whisper_cpp_tiny_diarize_stub_binary(dir: &std::path::Path) -> PathBuf {
    link_tracked_stub(
        dir,
        "whisper_cpp_tiny_diarize_stub.sh",
        "whisper_cpp_tiny_diarize_stub.sh",
    )
}

#[cfg(unix)]
fn write_whisper_cpp_stub_binary_without_speaker(dir: &std::path::Path) -> PathBuf {
    link_tracked_stub(
        dir,
        "whisper_cpp_stub_no_speaker.sh",
        "whisper_cpp_stub_no_speaker.sh",
    )
}

#[cfg(unix)]
fn generate_voiced_wav(path: &std::path::Path) {
    let status = ProcessCommand::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=0.3",
            "-ac",
            "1",
            "-ar",
            "16000",
        ])
        .arg(path)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "ffmpeg should synthesize voiced wav");
}

#[cfg(unix)]
fn generate_voiced_wav_without_ffmpeg(path: &std::path::Path, duration_ms: u16) {
    generate_voiced_wav_at(path, duration_ms, 8_000);
}

#[cfg(unix)]
fn generate_voiced_wav_at(path: &std::path::Path, duration_ms: u16, sample_rate: u16) {
    use std::f32::consts::TAU;

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: u32::from(sample_rate),
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).expect("create wav");
    let total_samples = usize::from(sample_rate) * usize::from(duration_ms) / 1_000;
    for idx in 0..total_samples {
        let phase = TAU * 440.0 * (idx as f32 / f32::from(sample_rate));
        let sample = (phase.sin() * 0.25 * f32::from(i16::MAX)).round() as i16;
        writer.write_sample(sample).expect("write sample");
    }
    writer.finalize().expect("finalize wav");
}

#[cfg(unix)]
fn write_provisioned_ffmpeg_stub(bin_dir: &std::path::Path) -> PathBuf {
    link_tracked_stub(bin_dir, "ffmpeg_stub.sh", "ffmpeg")
}

#[cfg(unix)]
fn write_provisioned_ffprobe_stub(bin_dir: &std::path::Path) -> PathBuf {
    link_tracked_stub(bin_dir, "ffprobe_stub.sh", "ffprobe")
}

#[cfg(unix)]
fn run_transcribe_json_with_stub(
    args: &[&str],
    stdin_payload: Option<&[u8]>,
    stub_bin: &std::path::Path,
    state_root: &std::path::Path,
) -> serde_json::Value {
    run_transcribe_json_with_stub_env(args, stdin_payload, stub_bin, state_root, &[])
}

#[cfg(unix)]
fn run_transcribe_json_with_stub_env(
    args: &[&str],
    stdin_payload: Option<&[u8]>,
    stub_bin: &std::path::Path,
    state_root: &std::path::Path,
    extra_env: &[(&str, &str)],
) -> serde_json::Value {
    let mut cmd = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"));
    cmd.arg("transcribe");
    cmd.args(args);
    // This helper owns the external bridge fixture contract. Keep the
    // independent default Sortformer stage out of these focused ingest,
    // normalization, backend, and persistence tests; the actual all-native
    // default is covered by native_engine_e2e.
    cmd.arg("--no-diarize");
    cmd.env("FRANKEN_WHISPER_WHISPER_CPP_BIN", stub_bin);
    // These tests assert the external stub's exact transcript and bridge
    // metadata. A locally cached native model must not silently bypass the
    // fixture and make the result depend on developer-machine state.
    cmd.env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0");
    cmd.env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0");
    cmd.env("FRANKEN_WHISPER_STATE_DIR", state_root);
    for (key, value) in extra_env {
        cmd.env(key, value);
    }
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let output = if let Some(payload) = stdin_payload {
        use std::io::Write;
        cmd.stdin(Stdio::piped());
        let mut child = cmd.spawn().expect("spawn transcribe");
        let mut stdin = child.stdin.take().expect("stdin pipe");
        stdin.write_all(payload).expect("write payload");
        drop(stdin);
        child.wait_with_output().expect("wait transcribe")
    } else {
        cmd.output().expect("run transcribe")
    };

    assert!(
        output.status.success(),
        "transcribe failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout_text = String::from_utf8_lossy(&output.stdout);
    let json_start = stdout_text.find('{');
    assert!(
        json_start.is_some(),
        "json report parse failed: no JSON object in stdout\nstdout:\n{}\nstderr:\n{}",
        stdout_text,
        String::from_utf8_lossy(&output.stderr)
    );
    let json_start = json_start.unwrap_or(0);
    let json_payload = &stdout_text[json_start..];
    let parsed = serde_json::from_str(json_payload);
    assert!(
        parsed.is_ok(),
        "json report parse failed: {}\nstdout:\n{}\nstderr:\n{}",
        parsed
            .as_ref()
            .err()
            .map(|error| error.to_string())
            .unwrap_or_default(),
        stdout_text,
        String::from_utf8_lossy(&output.stderr)
    );
    parsed.unwrap()
}

#[test]
fn run_get_by_id_returns_full_details() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("storage.sqlite3");
    let store = RunStore::open(&db_path).expect("store should open");

    let report = fixture_report("integ-run-1", &db_path);
    store.persist_report(&report).expect("persist");

    let details = store
        .load_run_details("integ-run-1")
        .expect("query should succeed")
        .expect("run should exist");

    assert_eq!(details.run_id, "integ-run-1");
    assert_eq!(details.transcript, "integration test transcript");
    assert_eq!(details.segments.len(), 2);
    assert_eq!(details.events.len(), 2);
    assert_eq!(details.events[0].code, "ingest.ok");
    assert_eq!(details.events[1].code, "backend.ok");
}

#[test]
fn runs_json_exposes_only_privacy_safe_projection_provenance() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("storage.sqlite3");
    let store = RunStore::open(&db_path).expect("store should open");
    let mut report = fixture_report("integ-projection-1", &db_path);
    report.result.raw_output = json!({
        "model_path": "PRIVATE_MODEL_PATH_SENTINEL",
        "projection_timeline": {
            "schema_version": franken_whisper::conformance::DTW_PROJECTION_SCHEMA_VERSION,
            "unit": "seconds",
            "interval_semantics": "half_open",
            "timestamp_epsilon_sec":
                franken_whisper::conformance::CANONICAL_PROJECTION_EPSILON_SEC,
            "minimum_duration_sec":
                franken_whisper::conformance::CANONICAL_PROJECTION_MIN_DURATION_SEC,
            "input_engine_segments": 2,
            "input_timed_segments": 2,
            "canonical_units": 2,
            "output_segments": 2,
            "decoder_word_units": 2,
            "interpolated_fallback_units": 0,
            "segment_geometry_fallback_units": 0,
            "interpolated_fallback_segments": 0,
            "segment_geometry_fallback_segments": 0,
            "clamped_units": 0,
            "expanded_units": 0,
            "fallback_reasons": [],
            "word_aligned_safe": true,
            "supported_provenance": [
                "decoder_word_timestamp",
                "segment_interpolation_fallback",
                "segment_geometry_fallback"
            ]
        }
    });
    store.persist_report(&report).expect("persist");

    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args([
            "runs",
            "--db",
            db_path.to_str().expect("utf8 db"),
            "--id",
            "integ-projection-1",
            "--format",
            "json",
        ])
        .output()
        .expect("runs command");
    assert!(
        output.status.success(),
        "runs command failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    let details: serde_json::Value = serde_json::from_str(&stdout).expect("runs JSON");
    assert_eq!(
        details["projection_timeline"]["schema_version"],
        franken_whisper::conformance::DTW_PROJECTION_SCHEMA_VERSION
    );
    assert!(details.get("raw_output").is_none());
    assert!(
        !stdout.contains("PRIVATE_MODEL_PATH_SENTINEL"),
        "run-history output must not expose unrelated backend raw metadata"
    );
}

#[test]
fn confidential_diarization_eval_cli_emits_only_external_aggregates() {
    // RCH may place the process temporary directory beneath the synchronized
    // checkout. Prefer the platform temp root when it is disjoint; otherwise
    // create one private sibling of the checkout without assuming `/tmp`.
    let external_root = private_external_temp_root("fw-confidential-root-");
    let external_temp_root = external_root.path();
    let input = tempfile::Builder::new()
        .prefix("fw-confidential-input-")
        .tempdir_in(external_temp_root)
        .expect("external input");
    let output = tempfile::Builder::new()
        .prefix("fw-confidential-output-")
        .tempdir_in(external_temp_root)
        .expect("external output");
    let runtime_project =
        private_tempdir_in(external_temp_root, "fw-confidential-evaluation-project-");
    std::fs::create_dir(runtime_project.path().join(".git")).expect("project marker");
    std::fs::write(
        runtime_project.path().join("Cargo.toml"),
        "[package]\nname = \"confidential-evaluation-e2e-root\"\nversion = \"0.0.0\"\n",
    )
    .expect("project manifest");
    let audio_path = input.path().join("PRIVATE_AUDIO_CLI_SENTINEL.m4a");
    let reference_path = input.path().join("PRIVATE_REFERENCE_CLI_SENTINEL.json");
    let hypothesis_path = input.path().join("PRIVATE_HYPOTHESIS_CLI_SENTINEL.json");
    let manifest_path = input.path().join("PRIVATE_MANIFEST_CLI_SENTINEL.json");
    let aggregate_path = output.path().join("aggregate.json");
    std::fs::write(&audio_path, b"synthetic CLI audio bytes").expect("audio");
    let reference = DiarizationReferenceDocument {
        schema_version: DIARIZATION_REFERENCE_SCHEMA_VERSION.to_owned(),
        recording_id: "private-cli-recording".to_owned(),
        duration_ms: 1_000,
        turns: vec![EvaluationTurn::labeled(0, 1_000, "private-speaker")],
        ignored_regions: vec![],
        speaker_hints: vec![],
        words: vec![],
    };
    let hypothesis = DiarizationHypothesisDocument {
        schema_version: DIARIZATION_HYPOTHESIS_SCHEMA_VERSION.to_owned(),
        recording_id: "private-cli-recording".to_owned(),
        duration_ms: 1_000,
        turns: vec![EvaluationTurn {
            speaker_confidence: Some(0.75),
            ..EvaluationTurn::labeled(0, 1_000, "private-cluster")
        }],
        speaker_count_estimate: None,
        performance: None,
    };
    std::fs::write(
        &reference_path,
        serde_json::to_vec(&reference).expect("reference JSON"),
    )
    .expect("reference");
    std::fs::write(
        &hypothesis_path,
        serde_json::to_vec(&hypothesis).expect("hypothesis JSON"),
    )
    .expect("hypothesis");
    std::fs::write(
        &manifest_path,
        serde_json::to_vec(&json!({
            "schema_version": CONFIDENTIAL_EVALUATION_MANIFEST_SCHEMA_VERSION,
            "dataset_id": "private-cli-dataset",
            "config": DiarizationScorerConfig::default(),
            "recordings": [{
                "recording_id": "private-cli-recording",
                "audio_path": audio_path,
                "reference_path": reference_path,
                "hypothesis_path": hypothesis_path
            }]
        }))
        .expect("manifest JSON"),
    )
    .expect("manifest");

    let result = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .current_dir(runtime_project.path())
        .args([
            "diarization-eval",
            "--input-root",
            input.path().to_str().expect("UTF-8 input root"),
            "--manifest",
            manifest_path.to_str().expect("UTF-8 manifest"),
            "--output",
            aggregate_path.to_str().expect("UTF-8 aggregate"),
        ])
        .output()
        .expect("confidential evaluator");
    assert!(
        result.status.success(),
        "confidential evaluator failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let stdout = String::from_utf8(result.stdout).expect("UTF-8 stdout");
    let retained = std::fs::read_to_string(aggregate_path).expect("aggregate output");
    let aggregate: serde_json::Value = serde_json::from_str(&stdout).expect("aggregate JSON");
    assert_eq!(
        aggregate["schema_version"],
        CONFIDENTIAL_EVALUATION_AGGREGATE_SCHEMA_VERSION
    );
    assert_eq!(aggregate["recording_count"], 1);
    assert_eq!(
        aggregate["speaker_count_posterior"]["observed_recordings"],
        0
    );
    assert_eq!(
        aggregate["speaker_count_posterior"]["unavailable_recordings"],
        1
    );
    assert_eq!(
        aggregate["speaker_count_posterior"]["unresolved_recordings"],
        1
    );
    assert_eq!(aggregate["word_attribution"]["reference_word_count"], 0);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&retained).expect("retained aggregate"),
        aggregate
    );
    for forbidden in [
        "PRIVATE_",
        "private-cli-recording",
        "private-cli-dataset",
        "private-speaker",
        "private-cluster",
        "audio_path",
        "reference_path",
        "hypothesis_path",
        "transcript",
    ] {
        assert!(!stdout.contains(forbidden));
        assert!(!retained.contains(forbidden));
    }
}

#[cfg_attr(
    not(any(target_os = "linux", target_os = "android", target_vendor = "apple")),
    ignore = "public artifact publication is unsupported on this platform"
)]
#[test]
fn public_diarization_corpus_cli_builds_external_path_free_bundle() {
    use sha2::{Digest, Sha256};

    let external_root = private_external_temp_root("fw-public-corpus-root-");
    let external_temp_root = external_root.path();
    let input = private_tempdir_in(external_temp_root, "fw-public-corpus-input-");
    let output = private_tempdir_in(external_temp_root, "fw-public-corpus-output-");
    let runtime_project = private_tempdir_in(external_temp_root, "fw-public-corpus-project-");
    std::fs::create_dir(runtime_project.path().join(".git")).expect("project marker");
    std::fs::write(
        runtime_project.path().join("Cargo.toml"),
        "[package]\nname = \"public-corpus-e2e-root\"\nversion = \"0.0.0\"\n",
    )
    .expect("project manifest");
    let audio_path = input.path().join("fixture.wav");
    let annotation_path = input.path().join("fixture.rttm");
    let descriptor_path = input.path().join("descriptor.json");
    let bundle_path = output.path().join("bundle.json");
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 8_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&audio_path, spec).expect("WAV");
    for _ in 0..16_000 {
        writer.write_sample(0_i16).expect("sample");
    }
    writer.finalize().expect("finalize WAV");
    std::fs::write(
        &annotation_path,
        concat!(
            "SPEAKER public-call 1 0.000 0.600 <NA> <NA> local-a <NA> <NA>\n",
            "SPEAKER public-call 1 0.400 0.500 <NA> <NA> local-b <NA> <NA>\n",
        ),
    )
    .expect("RTTM");
    let audio_sha256 = franken_whisper::hex_lower(&Sha256::digest(
        std::fs::read(&audio_path).expect("WAV bytes"),
    ));
    let annotation_sha256 = franken_whisper::hex_lower(&Sha256::digest(
        std::fs::read(&annotation_path).expect("RTTM bytes"),
    ));
    std::fs::write(
        &descriptor_path,
        serde_json::to_vec_pretty(&json!({
            "schema_version": PUBLIC_CORPUS_INPUT_SCHEMA_VERSION,
            "corpus_key": "aishell-4-openslr111-v1",
            "source_version": "cli-fixture-v1",
            "recordings": [{
                "recording_id": "public-cli-recording",
                "split": "development",
                "origin_recording_id": "public-cli-origin",
                "audio_path": "fixture.wav",
                "audio_sha256": audio_sha256,
                "expected_sample_rate_hz": 8_000,
                "expected_channel_count": 2,
                "selected_channel": 1,
                "annotation_path": "fixture.rttm",
                "annotation_sha256": annotation_sha256,
                "annotation_recording_id": "public-call",
                "annotation_channel": "1",
                "speaker_map": {
                    "local-a": "public-cli-speaker-a",
                    "local-b": "public-cli-speaker-b"
                },
                "ignored_regions": [{
                    "start_ms": 900,
                    "end_ms": 950,
                    "reason_code": "annotation_uncertain"
                }]
            }]
        }))
        .expect("descriptor JSON"),
    )
    .expect("descriptor");

    let result = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .current_dir(runtime_project.path())
        .args([
            "diarization-corpus",
            "build",
            "--input-root",
            input.path().to_str().expect("UTF-8 input root"),
            "--descriptor",
            descriptor_path.to_str().expect("UTF-8 descriptor"),
            "--output",
            bundle_path.to_str().expect("UTF-8 output"),
            "--license-ack",
            "accept-aishell-4-cc-by-sa-4.0",
        ])
        .output()
        .expect("public corpus adapter");
    assert!(
        result.status.success(),
        "public corpus adapter failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let stdout = String::from_utf8(result.stdout).expect("UTF-8 stdout");
    let retained = std::fs::read_to_string(&bundle_path).expect("bundle output");
    let bundle: serde_json::Value = serde_json::from_str(&stdout).expect("bundle JSON");
    assert_eq!(
        bundle["schema_version"],
        PUBLIC_CORPUS_BUNDLE_SCHEMA_VERSION
    );
    assert_eq!(
        bundle["references"][0]["turns"].as_array().unwrap().len(),
        2
    );
    assert_eq!(bundle["recordings"][0]["overlap_turn_count"], 2);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&retained).expect("retained bundle"),
        bundle
    );
    for forbidden in [
        input.path().to_str().expect("input path"),
        output.path().to_str().expect("output path"),
        "audio_path",
        "annotation_path",
        "fixture.wav",
        "fixture.rttm",
        "local-a",
        "local-b",
        "transcript",
    ] {
        assert!(!stdout.contains(forbidden));
        assert!(!retained.contains(forbidden));
    }
}

#[cfg_attr(
    not(any(target_os = "linux", target_os = "android", target_vendor = "apple")),
    ignore = "public artifact publication is unsupported on this platform"
)]
#[test]
fn public_diarization_corpus_cli_runs_external_path_free_sidecar_study() {
    use sha2::{Digest, Sha256};

    let external_root = private_external_temp_root("fw-sidecar-corpus-root-");
    let external_temp_root = external_root.path();
    let input = private_tempdir_in(external_temp_root, "fw-sidecar-corpus-input-");
    let output = private_tempdir_in(external_temp_root, "fw-sidecar-corpus-output-");
    let runtime_project = private_tempdir_in(external_temp_root, "fw-sidecar-corpus-project-");
    let canonical_input_root = input.path().canonicalize().expect("canonical input root");
    let canonical_output_root = output.path().canonicalize().expect("canonical output root");
    let canonical_runtime_project_root = runtime_project
        .path()
        .canonicalize()
        .expect("canonical runtime project root");
    std::fs::create_dir(runtime_project.path().join(".git")).expect("project marker");
    std::fs::write(
        runtime_project.path().join("Cargo.toml"),
        "[package]\nname = \"sidecar-corpus-e2e-root\"\nversion = \"0.0.0\"\n",
    )
    .expect("project manifest");

    let audio_name = "sidecar-private-audio.wav";
    let annotation_name = "sidecar-private-reference.rttm";
    let descriptor_name = "sidecar-private-descriptor.json";
    let bundle_name = "sidecar-private-bundle.json";
    let evidence_name = "sidecar-private-evidence.json";
    let audio_path = input.path().join(audio_name);
    let annotation_path = input.path().join(annotation_name);
    let descriptor_path = input.path().join(descriptor_name);
    let bundle_path = output.path().join(bundle_name);
    let evidence_path = output.path().join(evidence_name);

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&audio_path, spec).expect("WAV");
    for sample_index in 0..20_000 {
        let seconds = sample_index as f32 / 16_000.0;
        let normalized = if sample_index < 10_000 {
            0.24 * (std::f32::consts::TAU * 140.0 * seconds).sin()
                + 0.06 * (std::f32::consts::TAU * 280.0 * seconds).sin()
        } else {
            0.18 * (std::f32::consts::TAU * 260.0 * seconds).sin()
                + 0.04 * (std::f32::consts::TAU * 520.0 * seconds).sin()
        };
        let sample = (normalized * f32::from(i16::MAX)).round() as i16;
        writer.write_sample(sample).expect("sample");
    }
    writer.finalize().expect("finalize WAV");
    std::fs::write(
        &annotation_path,
        concat!(
            "SPEAKER sidecar-source 1 0.000 0.625 <NA> <NA> sidecar-source-near <NA> <NA>\n",
            "SPEAKER sidecar-source 1 0.625 0.625 <NA> <NA> sidecar-source-far <NA> <NA>\n",
        ),
    )
    .expect("RTTM");
    let audio_sha256 = franken_whisper::hex_lower(&Sha256::digest(
        std::fs::read(&audio_path).expect("WAV bytes"),
    ));
    let annotation_sha256 = franken_whisper::hex_lower(&Sha256::digest(
        std::fs::read(&annotation_path).expect("RTTM bytes"),
    ));
    std::fs::write(
        &descriptor_path,
        serde_json::to_vec_pretty(&json!({
            "schema_version": PUBLIC_CORPUS_INPUT_SCHEMA_VERSION,
            "corpus_key": "aishell-4-openslr111-v1",
            "source_version": "sidecar-cli-fixture-v1",
            "recordings": [{
                "recording_id": "sidecar-cli-development",
                "split": "development",
                "origin_recording_id": "sidecar-cli-origin",
                "audio_path": audio_name,
                "audio_sha256": audio_sha256,
                "expected_sample_rate_hz": 16_000,
                "expected_channel_count": 1,
                "selected_channel": 1,
                "annotation_path": annotation_name,
                "annotation_sha256": annotation_sha256,
                "annotation_recording_id": "sidecar-source",
                "annotation_channel": "1",
                "speaker_map": {
                    "sidecar-source-near": "sidecar-cli-speaker-near",
                    "sidecar-source-far": "sidecar-cli-speaker-far"
                },
                "ignored_regions": []
            }]
        }))
        .expect("descriptor JSON"),
    )
    .expect("descriptor");

    let invoke = || {
        ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
            .current_dir(runtime_project.path())
            .args([
                "diarization-corpus",
                "sidecar-study",
                "--input-root",
                input.path().to_str().expect("UTF-8 input root"),
                "--descriptor",
                descriptor_path.to_str().expect("UTF-8 descriptor"),
                "--bundle-output",
                bundle_path.to_str().expect("UTF-8 bundle output"),
                "--output",
                evidence_path.to_str().expect("UTF-8 evidence output"),
                "--license-ack",
                "accept-aishell-4-cc-by-sa-4.0",
                "--maximum-recording-duration-ms",
                "1250",
                "--stage",
                "development",
            ])
            .output()
            .expect("public sidecar study")
    };

    let result = invoke();
    assert!(
        result.status.success(),
        "public sidecar study failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let retained_evidence = std::fs::read(&evidence_path).expect("sidecar evidence output");
    assert_eq!(
        result.stdout, retained_evidence,
        "stdout and the retained evidence file must be byte-identical"
    );
    let evidence = parse_public_corpus_sidecar_study_evidence(&retained_evidence)
        .expect("verified sidecar evidence");
    assert_eq!(
        evidence.schema_version,
        PUBLIC_CORPUS_SIDECAR_STUDY_SCHEMA_VERSION
    );
    assert_eq!(
        evidence.schema_version,
        "public-diarization-acoustic-sidecar-study-v6"
    );
    assert_eq!(
        evidence.runner_version,
        PUBLIC_CORPUS_SIDECAR_STUDY_RUNNER_VERSION
    );
    assert_eq!(
        evidence.runner_version,
        "public-diarization-acoustic-sidecar-study-runner-v8"
    );
    assert_eq!(
        evidence.protocol.pair_calibration_fit_id,
        "public-sidecar-pair-calibration-empirical-grid-v1"
    );
    assert_eq!(
        evidence.protocol.fusion_id,
        "acoustic-sidecar-boundary-fusion-v2"
    );
    assert_eq!(
        evidence.protocol.pair_probability_target_id,
        "public-sidecar-different-speaker-given-selected-comparable-frozen-lag-pair-v1"
    );
    assert_eq!(
        evidence.protocol.pair_population_id,
        "public-sidecar-reference-labeled-frozen-lag-pair-population-v1"
    );
    assert_eq!(
        evidence.protocol.pair_selection_key_id,
        "public-sidecar-conditional-pair-bottom-k-normalized-pcm-sha256-v3"
    );
    assert_eq!(
        evidence.protocol.pair_selection_digest_id,
        "public-sidecar-reference-labeled-selected-pair-sequence-sha256-v2"
    );
    assert_eq!(
        evidence.protocol.pair_scorer_id,
        "public-sidecar-conditional-pair-calibrated-v3"
    );
    assert_eq!(
        evidence.protocol.selection_policy_id,
        "public-sidecar-selection-policy-v3"
    );
    assert_eq!(evidence.protocol.pair_score_bins, 100);
    assert!(
        evidence.variants[1].pair_calibration.is_some(),
        "the two-speaker fixture must retain an independently fitted pair calibration"
    );
    let retained_json: serde_json::Value =
        serde_json::from_slice(&retained_evidence).expect("sidecar wire JSON");
    assert!(!retained_json["variants"][1]["pair_calibration"].is_null());
    assert_eq!(
        evidence.evaluation_stage,
        PublicCorpusEvaluationStage::Development
    );
    assert_eq!(evidence.variants.len(), PublicCorpusSidecarLane::ALL.len());
    let retained_lane_order = evidence
        .variants
        .iter()
        .map(|variant| variant.lane)
        .collect::<Vec<_>>();
    assert_eq!(
        retained_lane_order.as_slice(),
        PublicCorpusSidecarLane::ALL.as_slice()
    );
    assert_eq!(
        evidence.variants[0].disposition,
        PublicCorpusSidecarDisposition::Baseline
    );
    assert!(
        evidence.variants[0].splits[0]
            .coverage
            .pair_selection_sha256
            .is_none(),
        "the unfused baseline must not publish a candidate pair-selection identity"
    );
    assert!(evidence.variants[1..].iter().all(|variant| {
        variant.splits.iter().all(|split| {
            split.coverage.fusion_executed_recording_count
                <= split.coverage.consumed_probability_count
        })
    }));
    assert!(
        evidence.variants[1..]
            .iter()
            .all(|variant| variant.disposition == PublicCorpusSidecarDisposition::Rejected)
    );
    assert!(evidence.selected_candidate_lane.is_none());
    assert!(evidence.adopted_candidate_lane.is_none());
    assert_eq!(evidence.deterministic_accuracy_sha256.len(), 64);
    assert_eq!(evidence.result_sha256.len(), 64);
    assert!(bundle_path.is_file());

    let stdout = String::from_utf8(result.stdout).expect("UTF-8 stdout");
    let retained = String::from_utf8(retained_evidence.clone()).expect("UTF-8 evidence");
    let retained_bundle = std::fs::read_to_string(&bundle_path).expect("UTF-8 bundle");
    for forbidden in [
        input.path().to_str().expect("input path"),
        output.path().to_str().expect("output path"),
        runtime_project.path().to_str().expect("project path"),
        canonical_input_root.to_str().expect("canonical input path"),
        canonical_output_root
            .to_str()
            .expect("canonical output path"),
        canonical_runtime_project_root
            .to_str()
            .expect("canonical project path"),
        audio_name,
        annotation_name,
        descriptor_name,
        bundle_name,
        evidence_name,
        "audio_path",
        "annotation_path",
        "descriptor_path",
    ] {
        assert!(
            !retained_bundle.contains(forbidden),
            "bundle leaked {forbidden}"
        );
    }
    for forbidden in [
        input.path().to_str().expect("input path"),
        output.path().to_str().expect("output path"),
        runtime_project.path().to_str().expect("project path"),
        canonical_input_root.to_str().expect("canonical input path"),
        canonical_output_root
            .to_str()
            .expect("canonical output path"),
        canonical_runtime_project_root
            .to_str()
            .expect("canonical project path"),
        audio_name,
        annotation_name,
        descriptor_name,
        bundle_name,
        evidence_name,
        "sidecar-corpus-e2e-root",
        "sidecar-source",
        "sidecar-source-near",
        "sidecar-source-far",
        "sidecar-cli-development",
        "sidecar-cli-origin",
        "sidecar-cli-speaker-near",
        "sidecar-cli-speaker-far",
        "audio_path",
        "annotation_path",
        "descriptor_path",
        "bundle_output_path",
        "evidence_output_path",
        "locked_development_evidence_path",
        "recording_id",
        "speaker_id",
        "speaker_ref",
        "frame_index",
        "start_ms",
        "end_ms",
        "transcript",
    ] {
        assert!(!stdout.contains(forbidden), "stdout leaked {forbidden}");
        assert!(!retained.contains(forbidden), "file leaked {forbidden}");
    }

    let original_bundle = std::fs::read(&bundle_path).expect("original bundle");
    let second = invoke();
    assert!(!second.status.success(), "create-new replay must fail");
    assert!(
        second.stdout.is_empty(),
        "failed replay must not emit evidence"
    );
    assert_eq!(
        std::fs::read(&bundle_path).expect("unchanged bundle"),
        original_bundle
    );
    assert_eq!(
        std::fs::read(&evidence_path).expect("unchanged evidence"),
        retained_evidence
    );
    let stderr = String::from_utf8(second.stderr).expect("UTF-8 stderr");
    for forbidden in [
        input.path().to_str().expect("input path"),
        output.path().to_str().expect("output path"),
        runtime_project.path().to_str().expect("project path"),
        canonical_input_root.to_str().expect("canonical input path"),
        canonical_output_root
            .to_str()
            .expect("canonical output path"),
        canonical_runtime_project_root
            .to_str()
            .expect("canonical project path"),
        audio_name,
        annotation_name,
        descriptor_name,
        bundle_name,
        evidence_name,
        "sidecar-corpus-e2e-root",
        "sidecar-cli-development",
        "sidecar-cli-speaker-near",
        "sidecar-cli-speaker-far",
    ] {
        assert!(!stderr.contains(forbidden), "stderr leaked {forbidden}");
    }

    let certification_bundle_name = "sidecar-private-certification-bundle.json";
    let certification_evidence_name = "sidecar-private-certification-evidence.json";
    let certification_bundle_path = output.path().join(certification_bundle_name);
    let certification_evidence_path = output.path().join(certification_evidence_name);
    let certification = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .current_dir(runtime_project.path())
        .args([
            "diarization-corpus",
            "sidecar-study",
            "--input-root",
            input.path().to_str().expect("UTF-8 input root"),
            "--descriptor",
            descriptor_path.to_str().expect("UTF-8 descriptor"),
            "--bundle-output",
            certification_bundle_path
                .to_str()
                .expect("UTF-8 certification bundle output"),
            "--output",
            certification_evidence_path
                .to_str()
                .expect("UTF-8 certification evidence output"),
            "--license-ack",
            "accept-aishell-4-cc-by-sa-4.0",
            "--maximum-recording-duration-ms",
            "1250",
            "--stage",
            "certification",
            "--locked-development-evidence",
            evidence_path.to_str().expect("UTF-8 development lock"),
        ])
        .output()
        .expect("rejected-lock certification attempt");
    assert!(
        !certification.status.success(),
        "a rejected development artifact must not unlock certification"
    );
    assert!(
        certification.stdout.is_empty(),
        "failed certification must not emit evidence"
    );
    assert!(!certification_bundle_path.exists());
    assert!(!certification_evidence_path.exists());
    let certification_stderr =
        String::from_utf8(certification.stderr).expect("UTF-8 certification stderr");
    assert!(certification_stderr.contains("sidecar_stage_lock"));
    assert!(!certification_stderr.contains("sidecar_split_missing"));
    for forbidden in [
        input.path().to_str().expect("input path"),
        output.path().to_str().expect("output path"),
        runtime_project.path().to_str().expect("project path"),
        canonical_input_root.to_str().expect("canonical input path"),
        canonical_output_root
            .to_str()
            .expect("canonical output path"),
        canonical_runtime_project_root
            .to_str()
            .expect("canonical project path"),
        audio_name,
        annotation_name,
        descriptor_name,
        bundle_name,
        evidence_name,
        certification_bundle_name,
        certification_evidence_name,
        "sidecar-corpus-e2e-root",
        "sidecar-cli-development",
        "sidecar-cli-speaker-near",
        "sidecar-cli-speaker-far",
    ] {
        assert!(
            !certification_stderr.contains(forbidden),
            "certification stderr leaked {forbidden}"
        );
    }
}

#[test]
fn run_get_nonexistent_returns_none() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("storage.sqlite3");
    let store = RunStore::open(&db_path).expect("store should open");

    let details = store
        .load_run_details("nonexistent")
        .expect("query should succeed");

    assert!(details.is_none());
}

#[test]
fn runs_empty_db_returns_empty_list() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("storage.sqlite3");
    let store = RunStore::open(&db_path).expect("store should open");

    let runs = store.list_recent_runs(10).expect("list should succeed");
    assert!(runs.is_empty());
}

// ---------------------------------------------------------------------------
// Robot backends: diagnostics
// ---------------------------------------------------------------------------

#[test]
fn backend_diagnostics_returns_three_entries() {
    let diags = backend::diagnostics();
    assert_eq!(diags.len(), 3);

    let backend_names: Vec<&str> = diags
        .iter()
        .filter_map(|entry| entry.get("backend").and_then(|v| v.as_str()))
        .collect();

    assert!(backend_names.contains(&"whisper_cpp"));
    assert!(backend_names.contains(&"insanely_fast"));
    assert!(backend_names.contains(&"whisper_diarization"));

    // Each entry has required fields
    for entry in &diags {
        assert!(entry.get("available").is_some());
        assert!(entry.get("backend").is_some());
        assert!(entry.get("unsupported_options").is_some());
        assert!(entry.get("unsupported_options").unwrap().is_array());
    }
}

#[test]
fn strict_health_requires_a_backend_permitted_by_the_rollout() {
    let dir = tempdir().expect("isolated health paths");
    let binary = env!("CARGO_BIN_EXE_fw");
    // These probes check executable discovery only. Reuse a known executable
    // as the discovered bridge and ffmpeg so the test is host-independent.
    for (stage, ready) in [("sole", false), ("primary", true)] {
        let output = ProcessCommand::new(binary)
            .args(["robot", "health", "--strict", "--db"])
            .arg(dir.path().join("runs.sqlite3"))
            .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "1")
            .env("FRANKEN_WHISPER_NATIVE_ROLLOUT_STAGE", stage)
            .env(
                "FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL",
                dir.path().join("absent.bin"),
            )
            .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", binary)
            .env("FRANKEN_WHISPER_FFMPEG_BIN", binary)
            .output()
            .expect("probe isolated rollout");
        let events = ndjson_lines(&output);
        let report = events
            .iter()
            .find(|event| event["event"] == "health.report")
            .expect("health report");
        assert!(
            report["backends"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry["name"] == "whisper.cpp" && entry["available"] == true)
        );
        assert_eq!(output.status.success(), ready, "{stage}: {report}");
        assert_eq!(
            report["overall_status"],
            if ready { "ok" } else { "degraded" }
        );
    }
}

#[test]
fn backend_diagnostics_is_valid_json() {
    let diags = backend::diagnostics();
    let payload = json!({
        "event": "backends",
        "backends": diags,
    });
    let serialized = serde_json::to_string(&payload).expect("should serialize");
    let _parsed: serde_json::Value = serde_json::from_str(&serialized).expect("should parse back");
}

// ---------------------------------------------------------------------------
// Sync: export empty DB, round-trip, checksum validation
// ---------------------------------------------------------------------------

#[test]
fn sync_export_empty_db_valid_manifest() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("empty.sqlite3");
    let export_dir = dir.path().join("export");
    let state_root = dir.path().join("state");

    let _store = RunStore::open(&db_path).expect("store");
    let manifest = sync::export(&db_path, &export_dir, &state_root).expect("export");

    assert_eq!(manifest.schema_version, "1.1");
    assert_eq!(manifest.export_format_version, "2.0");
    assert!(manifest.channels_dir.is_some());
    assert_eq!(manifest.row_counts.runs, 0);
    assert_eq!(manifest.row_counts.segments, 0);
    assert_eq!(manifest.row_counts.events, 0);

    // Manifest file should exist and be valid JSON
    let manifest_text =
        std::fs::read_to_string(export_dir.join("manifest.json")).expect("manifest file");
    let parsed: sync::SyncManifest =
        serde_json::from_str(&manifest_text).expect("valid manifest json");
    assert_eq!(parsed.schema_version, "1.1");
}

/// The sync CLI exposes incremental export (with the deleted-run channel),
/// gzip archives, and standalone validation, and import does not report a
/// spurious validation failure for a partial (incremental) archive.
#[test]
fn sync_cli_incremental_gzip_export_import_and_validate() {
    use std::process::Command as ProcessCommand;

    let dir = tempdir().expect("tempdir");
    let source_db = dir.path().join("source.sqlite3");
    let target_db = dir.path().join("target.sqlite3");
    let state_root = dir.path().join("state");
    let target_state = dir.path().join("target_state");
    let store = RunStore::open(&source_db).expect("store");
    for run_id in ["cli-keep", "cli-gone"] {
        store
            .persist_report(&fixture_report(run_id, &source_db))
            .expect("persist");
    }
    drop(store);

    let fw = |args: &[&str]| {
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
            .args(args)
            .output()
            .expect("run franken_whisper");
        let stdout = String::from_utf8(output.stdout).expect("utf-8 stdout");
        let stderr = String::from_utf8(output.stderr).expect("utf-8 stderr");
        (output.status.success(), stdout, stderr)
    };
    let path = |p: &std::path::Path| p.to_str().expect("utf-8 path").to_owned();

    // Full snapshot validates against its own database.
    let full = dir.path().join("full");
    let (ok, _, stderr) = fw(&[
        "sync",
        "export-jsonl",
        "--db",
        &path(&source_db),
        "--output",
        &path(&full),
        "--state-root",
        &path(&state_root),
    ]);
    assert!(ok, "full export failed: {stderr}");
    let (ok, stdout, stderr) = fw(&[
        "sync",
        "validate-jsonl",
        "--db",
        &path(&source_db),
        "--input",
        &path(&full),
    ]);
    assert!(
        ok,
        "validation of a fresh full snapshot must pass: {stdout}{stderr}"
    );
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("report json");
    assert_eq!(report["is_valid"], true);

    // First incremental export (gzip) carries both runs to the target.
    let inc1 = dir.path().join("inc1");
    let (ok, stdout, stderr) = fw(&[
        "sync",
        "export-jsonl",
        "--incremental",
        "--gzip",
        "--db",
        &path(&source_db),
        "--output",
        &path(&inc1),
        "--state-root",
        &path(&state_root),
    ]);
    assert!(ok, "incremental export failed: {stderr}");
    let manifest: serde_json::Value = serde_json::from_str(&stdout).expect("manifest json");
    assert_eq!(manifest["export_mode"], "incremental");
    assert_eq!(manifest["row_counts"]["runs"], 2);
    let channels = inc1.join(
        manifest["channels_dir"]
            .as_str()
            .expect("snapshot directory"),
    );
    let gzip_files = manifest["gzip_files"]
        .as_array()
        .expect("compressed file paths");
    assert_eq!(gzip_files.len(), 4);
    for file in gzip_files {
        let path = inc1.join(file.as_str().expect("relative channel path"));
        assert_eq!(path.parent(), Some(channels.as_path()));
        assert!(path.is_file());
    }
    assert!(channels.join("runs.jsonl.gz").is_file());
    assert!(channels.join("deleted_runs.jsonl.gz").is_file());
    assert!(!channels.join("runs.jsonl").exists());
    let (ok, stdout, stderr) = fw(&[
        "sync",
        "import-jsonl",
        "--db",
        &path(&target_db),
        "--input",
        &path(&inc1),
        "--state-root",
        &path(&target_state),
    ]);
    assert!(ok, "gzip incremental import failed: {stdout}{stderr}");
    let result: serde_json::Value = serde_json::from_str(&stdout).expect("import json");
    assert_eq!(result["runs_imported"], 2);
    assert_eq!(result["archive_mode"], "incremental");
    assert!(result["validation_ok"].is_null(), "{result}");

    // Delete one run at the source; the next incremental export propagates it.
    let conn =
        franken_whisper::storage::BlockingConnection::open(path(&source_db)).expect("open source");
    for sql in [
        "DELETE FROM segments WHERE run_id = 'cli-gone'",
        "DELETE FROM events WHERE run_id = 'cli-gone'",
        "DELETE FROM runs WHERE id = 'cli-gone'",
    ] {
        conn.execute(sql).expect("delete");
    }
    drop(conn);
    let inc2 = dir.path().join("inc2");
    let (ok, stdout, stderr) = fw(&[
        "sync",
        "export-jsonl",
        "--incremental",
        "--db",
        &path(&source_db),
        "--output",
        &path(&inc2),
        "--state-root",
        &path(&state_root),
    ]);
    assert!(ok, "second incremental export failed: {stderr}");
    let manifest: serde_json::Value = serde_json::from_str(&stdout).expect("manifest json");
    assert_eq!(manifest["row_counts"]["runs"], 0);
    assert_eq!(manifest["deleted_runs"]["count"], 1);
    let (ok, stdout, stderr) = fw(&[
        "sync",
        "import-jsonl",
        "--db",
        &path(&target_db),
        "--input",
        &path(&inc2),
        "--state-root",
        &path(&target_state),
    ]);
    assert!(!ok, "default import must reject an unverifiable deletion");
    assert!(stderr.contains("import rejected"), "{stdout}{stderr}");
    let preserved = RunStore::open(&target_db).expect("target after rejection");
    assert_eq!(
        preserved.list_recent_runs(0).expect("preserved runs").len(),
        2
    );
    assert!(
        preserved
            .load_run_details("cli-gone")
            .expect("preserved aggregate")
            .is_some()
    );
    drop(preserved);

    let (ok, stdout, stderr) = fw(&[
        "sync",
        "import-jsonl",
        "--db",
        &path(&target_db),
        "--input",
        &path(&inc2),
        "--state-root",
        &path(&target_state),
        "--conflict-policy",
        "overwrite-strict",
    ]);
    assert!(ok, "authorized tombstone import failed: {stdout}{stderr}");
    let result: serde_json::Value = serde_json::from_str(&stdout).expect("import json");
    assert_eq!(result["runs_deleted"], 1);
    let remaining: Vec<String> = RunStore::open(&target_db)
        .expect("target")
        .list_recent_runs(0)
        .expect("list")
        .into_iter()
        .map(|summary| summary.run_id)
        .collect();
    assert_eq!(remaining, ["cli-keep"]);
}

/// `sync verify-jsonl` accepts an archive that can be restored, plain or
/// gzip, refuses a damaged one, and leaves nothing behind.
#[test]
fn sync_cli_verifies_an_archive_without_any_database() {
    use std::collections::BTreeMap;
    use std::path::Path;

    fn files(dir: &Path, into: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in std::fs::read_dir(dir).expect("read directory") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                files(&path, into);
            } else {
                into.insert(path.clone(), std::fs::read(&path).expect("read file"));
            }
        }
    }

    let dir = tempdir().expect("tempdir");
    let source_db = dir.path().join("source.sqlite3");
    let store = RunStore::open(&source_db).expect("store");
    for run_id in ["one", "two"] {
        store
            .persist_report(&fixture_report(run_id, &source_db))
            .expect("persist");
    }
    drop(store);
    let empty = dir.path().join("empty");
    std::fs::create_dir(&empty).expect("working directory");
    let fw = |args: &[&str]| {
        ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
            .current_dir(&empty)
            .env_remove("FRANKEN_WHISPER_DB")
            .env_remove("FRANKEN_WHISPER_STATE_DIR")
            .args(args)
            .output()
            .expect("run franken_whisper")
    };

    let state = dir.path().join("state");
    for gzip in [false, true] {
        let archive = dir.path().join(if gzip { "gzip" } else { "plain" });
        let archive_arg = archive.to_str().expect("utf-8 path");
        let mut export = vec![
            "sync",
            "export-jsonl",
            "--db",
            source_db.to_str().expect("utf-8 path"),
            "--state-root",
            state.to_str().expect("utf-8 path"),
            "--output",
            archive_arg,
        ];
        if gzip {
            export.push("--gzip");
        }
        assert!(fw(&export).status.success());

        let mut before = BTreeMap::new();
        files(&archive, &mut before);
        let verify = ["sync", "verify-jsonl", "--input", archive_arg];
        let output = fw(&verify);
        assert!(output.status.success(), "{output:?}");
        let report: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("report json");
        assert_eq!(report["is_valid"], true);
        assert_eq!(report["archive_mode"], "full");
        assert_eq!(report["row_counts"]["runs"], 2);
        let mut after = BTreeMap::new();
        files(&archive, &mut after);
        assert!(before == after, "the archive changed");
        assert_eq!(std::fs::read_dir(&empty).expect("list").count(), 0);

        let (runs, bytes) = before
            .iter()
            .find(|(path, _)| {
                path.file_name()
                    .is_some_and(|name| name == "runs.jsonl" || name == "runs.jsonl.gz")
            })
            .expect("the archive's runs");
        let mut damaged = bytes.clone();
        let middle = damaged.len() / 2;
        damaged[middle] ^= 1;
        let refused = || {
            let output = fw(&verify);
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            assert!(output.stdout.is_empty(), "{output:?}");
            // The reader learns which of the files it is.
            let reason = String::from_utf8_lossy(&output.stderr);
            assert!(reason.contains("runs.jsonl"), "{reason}");
        };
        std::fs::write(runs, damaged).expect("damage one byte");
        refused();
        std::fs::rename(runs, dir.path().join("moved")).expect("take the file away");
        refused();
    }
}

#[test]
fn sync_round_trip_preserves_data() {
    let dir = tempdir().expect("tempdir");
    let source_db = dir.path().join("source.sqlite3");
    let target_db = dir.path().join("target.sqlite3");
    let export_dir = dir.path().join("export");
    let state_root = dir.path().join("state");

    // Persist two runs
    let store = RunStore::open(&source_db).expect("store");
    store
        .persist_report(&fixture_report("rt-1", &source_db))
        .expect("persist 1");
    store
        .persist_report(&fixture_report("rt-2", &source_db))
        .expect("persist 2");

    // Export
    let manifest = sync::export(&source_db, &export_dir, &state_root).expect("export");
    assert_eq!(manifest.row_counts.runs, 2);
    assert_eq!(manifest.row_counts.segments, 4);
    assert_eq!(manifest.row_counts.events, 4);

    // Import to fresh DB
    let result =
        sync::import(&target_db, &export_dir, &state_root, ConflictPolicy::Reject).expect("import");
    assert_eq!(result.runs_imported, 2);
    assert_eq!(result.segments_imported, 4);
    assert_eq!(result.events_imported, 4);
    assert!(result.conflicts.is_empty());

    // Verify target DB
    let target_store = RunStore::open(&target_db).expect("target store");
    let runs = target_store.list_recent_runs(10).expect("list");
    assert_eq!(runs.len(), 2);

    // Verify detailed load
    let details = target_store
        .load_run_details("rt-1")
        .expect("load")
        .expect("exists");
    assert_eq!(details.segments.len(), 2);
    assert_eq!(details.events.len(), 2);
}

#[test]
fn sync_import_rejects_tampered_files() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("source.sqlite3");
    let export_dir = dir.path().join("export");
    let state_root = dir.path().join("state");

    let store = RunStore::open(&db_path).expect("store");
    store
        .persist_report(&fixture_report("tamper-1", &db_path))
        .expect("persist");
    let manifest = sync::export(&db_path, &export_dir, &state_root).expect("export");

    // Tamper with events.jsonl
    let channels = manifest
        .channel_directory(&export_dir)
        .expect("export channels");
    std::fs::write(channels.join("events.jsonl"), "tampered\n").expect("tamper");

    let target_db = dir.path().join("target.sqlite3");
    let result = sync::import(&target_db, &export_dir, &state_root, ConflictPolicy::Reject);
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("checksum"));
}

#[test]
fn sync_import_missing_manifest_fails() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("target.sqlite3");
    let empty_dir = dir.path().join("empty");
    std::fs::create_dir_all(&empty_dir).expect("mkdir");
    let state_root = dir.path().join("state");

    let result = sync::import(&db_path, &empty_dir, &state_root, ConflictPolicy::Reject);
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("manifest.json"));
}

// ---------------------------------------------------------------------------
// Robot mode: NDJSON contract validation
// ---------------------------------------------------------------------------

#[test]
fn robot_report_produces_valid_ndjson() {
    let report = fixture_report("ndjson-1", std::path::Path::new("/tmp/test.db"));
    let mut buf = Vec::new();

    // Simulate emit_robot_report by serializing events + final envelope
    for event in &report.events {
        let line = serde_json::to_string(&json!({
            "event": "stage",
            "run_id": report.run_id,
            "seq": event.seq,
            "ts": event.ts_rfc3339,
            "stage": event.stage,
            "code": event.code,
            "message": event.message,
            "payload": event.payload,
        }))
        .expect("serialize");
        buf.push(line);
    }

    let complete = serde_json::to_string(&json!({
        "event": "run_complete",
        "run_id": report.run_id,
        "backend": report.result.backend,
        "transcript": report.result.transcript,
    }))
    .expect("serialize");
    buf.push(complete);

    // Every line must be valid JSON
    for (index, line) in buf.iter().enumerate() {
        let parsed_result: Result<serde_json::Value, _> = serde_json::from_str(line);
        assert!(
            parsed_result.is_ok(),
            "line {index} invalid JSON: {}",
            parsed_result
                .as_ref()
                .err()
                .map(|error| error.to_string())
                .unwrap_or_default()
        );
        let parsed = parsed_result.unwrap();
        assert!(
            parsed.get("event").is_some(),
            "line {index} missing 'event' field"
        );
    }
}

#[test]
fn robot_routing_history_args_parse_correctly() {
    use clap::Parser;
    let cli = Cli::parse_from([
        "franken_whisper",
        "robot",
        "routing-history",
        "--db",
        "/tmp/test.sqlite3",
        "--run-id",
        "run-abc",
        "--limit",
        "5",
    ]);
    let command = cli.command;
    assert!(
        matches!(
            &command,
            Command::Robot {
                command: franken_whisper::cli::RobotCommand::RoutingHistory(_)
            }
        ),
        "expected Robot RoutingHistory"
    );
    let Command::Robot {
        command: franken_whisper::cli::RobotCommand::RoutingHistory(args),
    } = command
    else {
        return;
    };
    assert_eq!(args.db, PathBuf::from("/tmp/test.sqlite3"));
    assert_eq!(args.run_id.as_deref(), Some("run-abc"));
    assert_eq!(args.limit, 5);
}

#[test]
fn robot_routing_history_extracts_decision_events() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("routing.sqlite3");
    let store = RunStore::open(&db_path).expect("store open");

    // Build a report with a routing decision event in its events.
    let mut report = fixture_report("routing-hist-1", &db_path);
    report.events.push(RunEvent {
        seq: 10,
        ts_rfc3339: "2026-02-22T00:00:00Z".to_owned(),
        stage: "backend_routing".to_owned(),
        code: "backend.routing.decision_contract".to_owned(),
        message: "evaluated formal backend selection contract".to_owned(),
        payload: json!({
            "mode": "active",
            "chosen_action": "try_whisper_cpp",
            "decision_id": "d-123",
            "calibration_score": 0.85,
            "e_process": 1.18,
            "fallback_active": false,
            "recommended_order": ["whisper_cpp", "insanely_fast", "whisper_diarization"],
        }),
    });

    store.persist_report(&report).expect("persist");

    // Load and verify routing events can be extracted.
    let details = store
        .load_run_details("routing-hist-1")
        .expect("load")
        .expect("run exists");

    let routing_events: Vec<_> = details
        .events
        .iter()
        .filter(|e| e.code == "backend.routing.decision_contract")
        .collect();

    assert_eq!(routing_events.len(), 1);
    assert_eq!(
        routing_events[0].payload["chosen_action"],
        "try_whisper_cpp"
    );
    assert_eq!(routing_events[0].payload["mode"], "active");
    assert_eq!(routing_events[0].payload["calibration_score"], 0.85);
}

#[test]
fn robot_run_invalid_request_emits_run_error() {
    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args(["robot", "run"])
        .output()
        .expect("robot command should execute");

    assert!(
        !output.status.success(),
        "invalid request should return non-zero"
    );

    let stdout = String::from_utf8(output.stdout).expect("stdout should be utf-8");
    let lines: Vec<serde_json::Value> = stdout
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            !trimmed.is_empty() && trimmed.starts_with('{')
        })
        .map(|line| {
            let parsed: Result<serde_json::Value, _> = serde_json::from_str(line);
            assert!(
                parsed.is_ok(),
                "line should be valid json: {}; line={line}",
                parsed
                    .as_ref()
                    .err()
                    .map(|error| error.to_string())
                    .unwrap_or_default()
            );
            parsed.unwrap()
        })
        .collect();

    assert!(!lines.is_empty(), "expected NDJSON output");
    assert_eq!(lines[0]["event"], "run_start");

    let run_error = lines
        .iter()
        .find(|line| line["event"] == "run_error")
        .expect("run_error envelope should be emitted");

    assert_eq!(run_error["code"], "FW-INVALID-REQUEST");
    let message = run_error["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("--input") && message.contains("--stdin") && message.contains("--mic"),
        "expected invalid request message, got: {message}"
    );
}

#[test]
fn robot_run_emits_cancelled_stage_before_terminal_run_error() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let db_path = dir.path().join("storage.sqlite3");

    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args([
            "robot",
            "run",
            "--stdin",
            "--timeout",
            "0",
            "--no-persist",
            "--db",
            db_path.to_str().expect("db path should be utf-8"),
        ])
        .env("FRANKEN_WHISPER_STATE_DIR", &state_root)
        .output()
        .expect("robot command should execute");

    assert!(
        !output.status.success(),
        "timeout/cancellation path should return non-zero"
    );

    let stdout = String::from_utf8(output.stdout).expect("stdout should be utf-8");
    let lines: Vec<&str> = stdout
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            !trimmed.is_empty() && trimmed.starts_with('{')
        })
        .collect();
    assert!(
        lines.len() >= 4,
        "expected at least run_start + 2 stage lines + run_error, got {lines:?}"
    );

    let parsed: Vec<serde_json::Value> = lines
        .iter()
        .map(|line| {
            let parsed: Result<serde_json::Value, _> = serde_json::from_str(line);
            assert!(
                parsed.is_ok(),
                "line should be valid json: {}; line={line}",
                parsed
                    .as_ref()
                    .err()
                    .map(|error| error.to_string())
                    .unwrap_or_default()
            );
            parsed.unwrap()
        })
        .collect();

    assert_eq!(parsed[0]["event"], "run_start");

    let budgets_idx = parsed
        .iter()
        .position(|line| line["event"] == "stage" && line["code"] == "orchestration.budgets")
        .expect("orchestration budget line should be present");
    let cancelled_idx = parsed
        .iter()
        .position(|line| line["event"] == "stage" && line["code"] == "orchestration.cancelled")
        .expect("cancellation stage line should be present");
    let error_idx = parsed
        .iter()
        .position(|line| line["event"] == "run_error")
        .expect("terminal run_error should be present");

    assert!(budgets_idx < cancelled_idx);
    assert!(cancelled_idx < error_idx);
    assert_eq!(parsed[error_idx]["code"], "FW-CANCELLED");
    assert_eq!(
        parsed[cancelled_idx]["payload"]["cancellation_evidence"]["reason"],
        "checkpoint deadline exceeded"
    );
}

#[cfg(unix)]
#[test]
fn robot_run_normalize_stage_timeout_maps_to_timeout_error_code() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let db_path = dir.path().join("storage.sqlite3");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let ffmpeg_stub = write_provisioned_ffmpeg_stub(dir.path());
    let input_wav = dir.path().join("timeout-input.wav");
    generate_voiced_wav_without_ffmpeg(&input_wav, 300);

    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args([
            "robot",
            "run",
            "--input",
            input_wav.to_str().expect("input path should be utf-8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--db",
            db_path.to_str().expect("db path should be utf-8"),
        ])
        .env("FRANKEN_WHISPER_STATE_DIR", &state_root)
        .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub_bin)
        .env("FRANKEN_WHISPER_FFMPEG_BIN", &ffmpeg_stub)
        .env("FRANKEN_WHISPER_FORCE_FFMPEG_NORMALIZE", "1")
        .env("FRANKEN_WHISPER_TEST_FFMPEG_DELAY_SECONDS", "0.2")
        .env("FRANKEN_WHISPER_STAGE_BUDGET_NORMALIZE_MS", "10")
        .output()
        .expect("robot command should execute");

    assert!(
        !output.status.success(),
        "forced stage timeout should return non-zero"
    );

    let stdout = String::from_utf8(output.stdout).expect("stdout should be utf-8");
    let lines: Vec<serde_json::Value> = stdout
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            !trimmed.is_empty() && trimmed.starts_with('{')
        })
        .map(|line| {
            let parsed: Result<serde_json::Value, _> = serde_json::from_str(line);
            assert!(
                parsed.is_ok(),
                "line should be valid json: {}; line={line}",
                parsed
                    .as_ref()
                    .err()
                    .map(|error| error.to_string())
                    .unwrap_or_default()
            );
            parsed.unwrap()
        })
        .collect();

    let timeout_stage = lines
        .iter()
        .find(|line| line["event"] == "stage" && line["code"] == "normalize.timeout")
        .expect("normalize.timeout stage event should be emitted");
    assert_eq!(timeout_stage["stage"], "normalize");

    let run_error = lines
        .iter()
        .find(|line| line["event"] == "run_error")
        .expect("run_error envelope should be emitted");
    assert_eq!(run_error["code"], "FW-STAGE-TIMEOUT");
}

#[test]
fn robot_budget_stage_reflects_env_overrides_and_invalid_fallbacks() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let db_path = dir.path().join("storage.sqlite3");

    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args([
            "robot",
            "run",
            "--stdin",
            "--timeout",
            "0",
            "--no-persist",
            "--db",
            db_path.to_str().expect("db path should be utf-8"),
        ])
        .env("FRANKEN_WHISPER_STATE_DIR", &state_root)
        .env("FRANKEN_WHISPER_STAGE_BUDGET_INGEST_MS", "321")
        .env("FRANKEN_WHISPER_STAGE_BUDGET_NORMALIZE_MS", "0")
        .env("FRANKEN_WHISPER_STAGE_BUDGET_BACKEND_MS", "2222")
        .env("FRANKEN_WHISPER_STAGE_BUDGET_ACCELERATION_MS", "bad-value")
        .output()
        .expect("robot command should execute");

    assert!(!output.status.success());

    let stdout = String::from_utf8(output.stdout).expect("stdout should be utf-8");
    let budgets_line = stdout
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            !trimmed.is_empty() && trimmed.starts_with('{')
        })
        .map(|line| {
            let parsed: Result<serde_json::Value, _> = serde_json::from_str(line);
            assert!(
                parsed.is_ok(),
                "line should parse as json: {}; line={line}",
                parsed
                    .as_ref()
                    .err()
                    .map(|error| error.to_string())
                    .unwrap_or_default()
            );
            parsed.unwrap()
        })
        .find(|line| line["event"] == "stage" && line["code"] == "orchestration.budgets")
        .expect("orchestration budget stage should be present");

    let budgets = &budgets_line["payload"]["stage_budgets"];
    assert_eq!(budgets["ingest_ms"], 321);
    assert_eq!(budgets["normalize_ms"], 180000);
    assert_eq!(budgets["backend_ms"], 2222);
    assert_eq!(budgets["acceleration_ms"], 20000);
    assert_eq!(budgets["persist_ms"], 20000);
}

// ---------------------------------------------------------------------------
// CLI argument validation
// ---------------------------------------------------------------------------

#[test]
fn transcribe_args_rejects_no_input() {
    use franken_whisper::cli::TranscribeArgs;

    let args = TranscribeArgs {
        vocabulary: franken_whisper::cli::CustomVocabularyArgs::default(),
        input: Vec::new(),
        inputs_from: None,
        checkpoint: None,
        stdin: false,
        mic: false,
        mic_seconds: 15,
        mic_device: None,
        mic_ffmpeg_format: None,
        mic_ffmpeg_source: None,
        backend: BackendKind::Auto,
        model: None,
        language: None,
        translate: false,
        diarize: false,
        no_diarize: false,
        diarization_engine: DiarizationEngine::Auto,
        diarization_fallback: DiarizationFallbackPolicy::Unknown,
        speaker_hints: None,
        speaker_hints_for: Vec::new(),
        enrollment_edge_guard_ms: 100,
        diarization_max_prototypes: 512,
        persist_speaker_profiles: false,
        db: PathBuf::from(".franken_whisper/storage.sqlite3"),
        no_persist: false,
        timeout: None,
        json: false,
        output_md: false,
        output_txt: false,
        output_vtt: false,
        output_srt: false,
        output_csv: false,
        output_json_full: false,
        output_lrc: false,
        output_rttm: false,
        replay_pack: None,
        no_timestamps: false,
        detect_language_only: false,
        split_on_word: false,
        best_of: None,
        beam_size: None,
        max_context: None,
        max_segment_length: None,
        temperature: None,
        temperature_increment: None,
        entropy_threshold: None,
        logprob_threshold: None,
        no_speech_threshold: None,
        vad: false,
        vad_model: None,
        vad_threshold: None,
        vad_min_speech_ms: None,
        vad_min_silence_ms: None,
        vad_max_speech_s: None,
        vad_speech_pad_ms: None,
        vad_samples_overlap: None,
        batch_size: None,
        timestamp_level: None,
        speaker_count_hard: None,
        speaker_count_range: None,
        speaker_count_prior: None,
        gpu_device: None,
        flash_attention: false,
        hf_token: None,
        transcript_path: None,
        no_stem: false,
        diarization_model: None,
        suppress_numerals: false,
        threads: None,
        processors: None,
        no_gpu: false,
        prompt: None,
        carry_initial_prompt: false,
        no_fallback: false,
        suppress_nst: false,
        tiny_diarize: false,
        normalize_segment_text: false,
        offset_ms: None,
        duration_ms: None,
        audio_ctx: None,
        word_threshold: None,
        suppress_regex: None,
        speculative: false,
        fast_model: None,
        quality_model: None,
        speculative_window_ms: None,
        speculative_overlap_ms: None,
        correction_tolerance_wer: None,
        no_adaptive: false,
        always_correct: false,
    };

    let result = args.to_request();
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("specify one of"));
}

#[test]
fn transcribe_args_rejects_multiple_inputs() {
    use franken_whisper::cli::TranscribeArgs;

    let args = TranscribeArgs {
        vocabulary: franken_whisper::cli::CustomVocabularyArgs::default(),
        input: vec![PathBuf::from("file.wav")],
        inputs_from: None,
        checkpoint: None,
        stdin: true,
        mic: false,
        mic_seconds: 15,
        mic_device: None,
        mic_ffmpeg_format: None,
        mic_ffmpeg_source: None,
        backend: BackendKind::Auto,
        model: None,
        language: None,
        translate: false,
        diarize: false,
        no_diarize: false,
        diarization_engine: DiarizationEngine::Auto,
        diarization_fallback: DiarizationFallbackPolicy::Unknown,
        speaker_hints: None,
        speaker_hints_for: Vec::new(),
        enrollment_edge_guard_ms: 100,
        diarization_max_prototypes: 512,
        persist_speaker_profiles: false,
        db: PathBuf::from(".franken_whisper/storage.sqlite3"),
        no_persist: false,
        timeout: None,
        json: false,
        output_md: false,
        output_txt: false,
        output_vtt: false,
        output_srt: false,
        output_csv: false,
        output_json_full: false,
        output_lrc: false,
        output_rttm: false,
        replay_pack: None,
        no_timestamps: false,
        detect_language_only: false,
        split_on_word: false,
        best_of: None,
        beam_size: None,
        max_context: None,
        max_segment_length: None,
        temperature: None,
        temperature_increment: None,
        entropy_threshold: None,
        logprob_threshold: None,
        no_speech_threshold: None,
        vad: false,
        vad_model: None,
        vad_threshold: None,
        vad_min_speech_ms: None,
        vad_min_silence_ms: None,
        vad_max_speech_s: None,
        vad_speech_pad_ms: None,
        vad_samples_overlap: None,
        batch_size: None,
        timestamp_level: None,
        speaker_count_hard: None,
        speaker_count_range: None,
        speaker_count_prior: None,
        gpu_device: None,
        flash_attention: false,
        hf_token: None,
        transcript_path: None,
        no_stem: false,
        diarization_model: None,
        suppress_numerals: false,
        threads: None,
        processors: None,
        no_gpu: false,
        prompt: None,
        carry_initial_prompt: false,
        no_fallback: false,
        suppress_nst: false,
        tiny_diarize: false,
        normalize_segment_text: false,
        offset_ms: None,
        duration_ms: None,
        audio_ctx: None,
        word_threshold: None,
        suppress_regex: None,
        speculative: false,
        fast_model: None,
        quality_model: None,
        speculative_window_ms: None,
        speculative_overlap_ms: None,
        correction_tolerance_wer: None,
        no_adaptive: false,
        always_correct: false,
    };

    let result = args.to_request();
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("mutually exclusive")
    );
}

#[test]
fn transcribe_args_parses_hf_token_override_for_insanely_fast() {
    use clap::Parser as _;

    let cli = Cli::parse_from([
        "franken_whisper",
        "transcribe",
        "--input",
        "sample.wav",
        "--backend",
        "insanely-fast",
        "--diarize",
        "--hf-token",
        "hf_cli_token",
    ]);

    let command = cli.command;
    assert!(
        matches!(&command, Command::Transcribe(_)),
        "expected transcribe command"
    );
    let Command::Transcribe(args) = command else {
        return;
    };
    assert_eq!(args.hf_token.as_deref(), Some("hf_cli_token"));
    let request = args.to_request().expect("valid request");
    assert_eq!(
        request.backend_params.insanely_fast_hf_token.as_deref(),
        Some("hf_cli_token")
    );
}

#[test]
fn transcribe_args_parses_insanely_fast_transcript_path_override() {
    use clap::Parser as _;

    let cli = Cli::parse_from([
        "franken_whisper",
        "transcribe",
        "--input",
        "sample.wav",
        "--backend",
        "insanely-fast",
        "--transcript-path",
        "artifacts/ifw-output.json",
    ]);

    let command = cli.command;
    assert!(
        matches!(&command, Command::Transcribe(_)),
        "expected transcribe command"
    );
    let Command::Transcribe(args) = command else {
        return;
    };
    assert_eq!(
        args.transcript_path.as_deref(),
        Some(PathBuf::from("artifacts/ifw-output.json").as_path())
    );
    let request = args.to_request().expect("valid request");
    assert_eq!(
        request
            .backend_params
            .insanely_fast_transcript_path
            .as_deref(),
        Some(PathBuf::from("artifacts/ifw-output.json").as_path())
    );
}

#[test]
fn runs_command_accepts_json_output_format() {
    use clap::Parser as _;

    let cli = Cli::parse_from(["franken_whisper", "runs", "--format", "json"]);
    let command = cli.command;
    assert!(
        matches!(&command, Command::Runs(_)),
        "expected runs command"
    );
    let Command::Runs(args) = command else {
        return;
    };
    assert_eq!(args.format, RunsOutputFormat::Json);
    assert_eq!(args.limit, 20);
}

#[test]
fn runs_command_defaults_to_plain_output_format() {
    use clap::Parser as _;

    let cli = Cli::parse_from(["franken_whisper", "runs"]);
    let command = cli.command;
    assert!(
        matches!(&command, Command::Runs(_)),
        "expected runs command"
    );
    let Command::Runs(args) = command else {
        return;
    };
    assert_eq!(args.format, RunsOutputFormat::Plain);
}

#[test]
fn runs_command_accepts_ndjson_output_format() {
    use clap::Parser as _;

    let cli = Cli::parse_from(["franken_whisper", "runs", "--format", "ndjson"]);
    let command = cli.command;
    assert!(
        matches!(&command, Command::Runs(_)),
        "expected runs command"
    );
    let Command::Runs(args) = command else {
        return;
    };
    assert_eq!(args.format, RunsOutputFormat::Ndjson);
}

#[test]
fn tty_audio_decode_defaults_to_fail_closed_recovery() {
    use clap::Parser as _;

    let cli = Cli::parse_from([
        "franken_whisper",
        "tty-audio",
        "decode",
        "--output",
        "out.wav",
    ]);
    let command = cli.command;
    assert!(
        matches!(
            &command,
            Command::TtyAudio {
                command: TtyAudioCommand::Decode { .. }
            }
        ),
        "expected tty-audio decode command"
    );
    let Command::TtyAudio {
        command: TtyAudioCommand::Decode { recovery, .. },
    } = command
    else {
        return;
    };
    assert_eq!(recovery, TtyAudioRecoveryPolicy::FailClosed);
}

#[test]
fn tty_audio_decode_accepts_skip_missing_recovery() {
    use clap::Parser as _;

    let cli = Cli::parse_from([
        "franken_whisper",
        "tty-audio",
        "decode",
        "--output",
        "out.wav",
        "--recovery",
        "skip_missing",
    ]);
    let command = cli.command;
    assert!(
        matches!(
            &command,
            Command::TtyAudio {
                command: TtyAudioCommand::Decode { .. }
            }
        ),
        "expected tty-audio decode command"
    );
    let Command::TtyAudio {
        command: TtyAudioCommand::Decode { recovery, .. },
    } = command
    else {
        return;
    };
    assert_eq!(recovery, TtyAudioRecoveryPolicy::SkipMissing);
}

#[test]
fn tty_audio_retransmit_plan_defaults_to_skip_missing_recovery() {
    use clap::Parser as _;

    let cli = Cli::parse_from(["franken_whisper", "tty-audio", "retransmit-plan"]);
    let command = cli.command;
    assert!(
        matches!(
            &command,
            Command::TtyAudio {
                command: TtyAudioCommand::RetransmitPlan { .. }
            }
        ),
        "expected tty-audio retransmit-plan command"
    );
    let Command::TtyAudio {
        command: TtyAudioCommand::RetransmitPlan { recovery },
    } = command
    else {
        return;
    };
    assert_eq!(recovery, TtyAudioRecoveryPolicy::SkipMissing);
}

#[test]
fn tty_audio_control_ack_parses_expected_fields() {
    use clap::Parser as _;

    let cli = Cli::parse_from([
        "franken_whisper",
        "tty-audio",
        "control",
        "ack",
        "--up-to-seq",
        "12",
    ]);
    let command = cli.command;
    assert!(
        matches!(
            &command,
            Command::TtyAudio {
                command: TtyAudioCommand::Control {
                    command: TtyAudioControlCommand::Ack { .. }
                }
            }
        ),
        "expected tty-audio control ack command"
    );
    let Command::TtyAudio {
        command:
            TtyAudioCommand::Control {
                command: TtyAudioControlCommand::Ack { up_to_seq },
            },
    } = command
    else {
        return;
    };
    assert_eq!(up_to_seq, 12);
}

#[test]
fn tty_audio_control_retransmit_loop_defaults_are_deterministic() {
    use clap::Parser as _;

    let cli = Cli::parse_from(["franken_whisper", "tty-audio", "control", "retransmit-loop"]);
    let command = cli.command;
    assert!(
        matches!(
            &command,
            Command::TtyAudio {
                command: TtyAudioCommand::Control {
                    command: TtyAudioControlCommand::RetransmitLoop { .. }
                }
            }
        ),
        "expected tty-audio control retransmit-loop command"
    );
    let Command::TtyAudio {
        command:
            TtyAudioCommand::Control {
                command: TtyAudioControlCommand::RetransmitLoop { recovery, rounds },
            },
    } = command
    else {
        return;
    };
    assert_eq!(recovery, TtyAudioRecoveryPolicy::SkipMissing);
    assert_eq!(rounds, 1);
}

#[test]
fn tty_audio_control_ack_command_emits_control_ndjson() {
    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args(["tty-audio", "control", "ack", "--up-to-seq", "42"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run command");

    assert!(
        output.status.success(),
        "command failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let payload: serde_json::Value = serde_json::from_slice(&output.stdout).expect("json output");
    assert_eq!(payload["frame_type"], "ack");
    assert_eq!(payload["up_to_seq"], 42);
}

#[test]
fn tty_audio_control_retransmit_loop_emits_request_then_response() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD_NO_PAD;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use sha2::{Digest, Sha256};
    use std::io::Write;

    fn payload_b64(data: &[u8]) -> String {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(data).expect("write");
        let compressed = encoder.finish().expect("finish");
        STANDARD_NO_PAD.encode(compressed)
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(data);
        hasher.finalize()
    }

    fn sha256_hex(data: &[u8]) -> String {
        franken_whisper::hex_lower(&Sha256::digest(data))
    }

    let chunk0 = b"chunk-0";
    let chunk3 = b"chunk-3";
    let chunk4 = b"chunk-4";

    let lines = vec![
        serde_json::json!({
            "protocol_version": 1,
            "seq": 0,
            "codec": "mulaw+zlib+b64",
            "sample_rate_hz": 8000,
            "channels": 1,
            "payload_b64": payload_b64(chunk0),
            "crc32": crc32(chunk0),
            "payload_sha256": sha256_hex(chunk0),
        }),
        serde_json::json!({
            "protocol_version": 1,
            "seq": 3,
            "codec": "mulaw+zlib+b64",
            "sample_rate_hz": 8000,
            "channels": 1,
            "payload_b64": payload_b64(chunk3),
            "crc32": crc32(chunk3),
            "payload_sha256": sha256_hex(chunk3),
        }),
        serde_json::json!({
            "protocol_version": 1,
            "seq": 4,
            "codec": "mulaw+zlib+b64",
            "sample_rate_hz": 8000,
            "channels": 1,
            "payload_b64": payload_b64(chunk4),
            "crc32": crc32(chunk4),
            "payload_sha256": "deadbeef",
        }),
    ];

    let ndjson = lines
        .into_iter()
        .map(|line| serde_json::to_string(&line).expect("serialize"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";

    let mut child = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args(["tty-audio", "control", "retransmit-loop", "--rounds", "2"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn retransmit-loop");

    {
        let mut stdin = child.stdin.take().expect("stdin");
        stdin.write_all(ndjson.as_bytes()).expect("write ndjson");
    }

    let output = child.wait_with_output().expect("wait");
    assert!(
        output.status.success(),
        "retransmit-loop failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let lines = String::from_utf8(output.stdout).expect("utf8");
    let frames: Vec<serde_json::Value> = lines
        .lines()
        .map(|line| serde_json::from_str(line).expect("json line"))
        .collect();

    assert_eq!(frames.len(), 3, "2 requests + 1 response expected");
    assert_eq!(frames[0]["frame_type"], "retransmit_request");
    assert_eq!(frames[0]["sequences"], json!([1, 2, 4]));
    assert_eq!(frames[1]["frame_type"], "retransmit_request");
    assert_eq!(frames[1]["sequences"], json!([1, 2, 4]));
    assert_eq!(frames[2]["frame_type"], "retransmit_response");
    assert_eq!(frames[2]["sequences"], json!([1, 2, 4]));
}

#[test]
fn tty_audio_retransmit_plan_outputs_missing_and_corrupt_ranges() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD_NO_PAD;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use sha2::{Digest, Sha256};
    use std::io::Write;

    fn payload_b64(data: &[u8]) -> String {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(data).expect("write");
        let compressed = encoder.finish().expect("finish");
        STANDARD_NO_PAD.encode(compressed)
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(data);
        hasher.finalize()
    }

    fn sha256_hex(data: &[u8]) -> String {
        franken_whisper::hex_lower(&Sha256::digest(data))
    }

    let chunk0 = b"chunk-0";
    let chunk3 = b"chunk-3";
    let chunk4 = b"chunk-4";

    let lines = vec![
        serde_json::json!({
            "protocol_version": 1,
            "seq": 0,
            "codec": "mulaw+zlib+b64",
            "sample_rate_hz": 8000,
            "channels": 1,
            "payload_b64": payload_b64(chunk0),
            "crc32": crc32(chunk0),
            "payload_sha256": sha256_hex(chunk0),
        }),
        serde_json::json!({
            "protocol_version": 1,
            "seq": 3,
            "codec": "mulaw+zlib+b64",
            "sample_rate_hz": 8000,
            "channels": 1,
            "payload_b64": payload_b64(chunk3),
            "crc32": crc32(chunk3),
            "payload_sha256": sha256_hex(chunk3),
        }),
        serde_json::json!({
            "protocol_version": 1,
            "seq": 4,
            "codec": "mulaw+zlib+b64",
            "sample_rate_hz": 8000,
            "channels": 1,
            "payload_b64": payload_b64(chunk4),
            "crc32": crc32(chunk4),
            "payload_sha256": "deadbeef",
        }),
    ];

    let ndjson = lines
        .into_iter()
        .map(|line| serde_json::to_string(&line).expect("serialize"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";

    let mut child = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args(["tty-audio", "retransmit-plan"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn retransmit-plan");

    {
        let mut stdin = child.stdin.take().expect("stdin");
        stdin.write_all(ndjson.as_bytes()).expect("write ndjson");
    }

    let output = child.wait_with_output().expect("wait");
    assert!(
        output.status.success(),
        "retransmit-plan failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let payload: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("json retransmit-plan");
    assert_eq!(payload["protocol_version"], 1);
    assert_eq!(payload["requested_sequences"], json!([1, 2, 4]));
    assert_eq!(
        payload["requested_ranges"],
        json!([
            {"start_seq": 1, "end_seq": 2},
            {"start_seq": 4, "end_seq": 4}
        ])
    );
    assert_eq!(payload["gap_count"], 1);
    assert_eq!(payload["integrity_failure_count"], 1);
}

// ---------------------------------------------------------------------------
// Phase 3: word-level segment extraction
// ---------------------------------------------------------------------------

#[test]
fn extract_word_level_segments_from_chunks() {
    let input = json!({
        "chunks": [
            {
                "timestamp": [0.0, 2.0],
                "text": "hello world",
                "speaker": "SPEAKER_00",
                "words": [
                    {"word": "hello", "start": 0.0, "end": 0.8, "confidence": 0.95},
                    {"word": "world", "start": 0.8, "end": 2.0, "confidence": 0.88}
                ]
            },
            {
                "timestamp": [2.0, 3.5],
                "text": "test",
                "words": [
                    {"word": "test", "start": 2.0, "end": 3.5}
                ]
            }
        ]
    });
    let segments = backend::extract_segments_from_json(&input);
    assert_eq!(segments.len(), 3);
    assert_eq!(segments[0].text, "hello");
    assert_eq!(segments[0].start_sec, Some(0.0));
    assert_eq!(segments[0].end_sec, Some(0.8));
    assert_eq!(segments[0].confidence, Some(0.95));
    assert_eq!(segments[0].speaker.as_deref(), Some("SPEAKER_00"));
    assert_eq!(segments[1].text, "world");
    assert_eq!(segments[1].speaker.as_deref(), Some("SPEAKER_00"));
    assert_eq!(segments[2].text, "test");
    assert!(segments[2].speaker.is_none());
}

#[test]
fn extract_chunk_level_segments_without_words() {
    let input = json!({
        "chunks": [
            {"timestamp": [0.0, 1.5], "text": "hello"},
            {"timestamp": [1.5, 3.0], "text": "world"}
        ]
    });
    let segments = backend::extract_segments_from_json(&input);
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].text, "hello");
    assert_eq!(segments[0].start_sec, Some(0.0));
    assert_eq!(segments[1].text, "world");
}

// ---------------------------------------------------------------------------
// Phase 3: backend params serialization round-trip
// ---------------------------------------------------------------------------

#[test]
fn backend_params_default_round_trips_through_json() {
    let params = BackendParams::default();
    let json_str = serde_json::to_string(&params).expect("serialize");
    assert!(
        !json_str.contains("hf_example_token"),
        "hf token should be redacted from serialized params"
    );
    assert!(
        !json_str.contains("insanely_fast_hf_token"),
        "hf token field should be omitted from serialized params"
    );
    let parsed: BackendParams = serde_json::from_str(&json_str).expect("deserialize");
    assert!(parsed.output_formats.is_empty());
    assert!(parsed.timestamp_level.is_none());
    assert!(parsed.decoding.is_none());
    assert!(parsed.vad.is_none());
    assert!(parsed.insanely_fast_hf_token.is_none());
    assert!(parsed.insanely_fast_transcript_path.is_none());
    assert!(!parsed.no_timestamps);
    assert!(!parsed.detect_language_only);
}

#[test]
fn backend_params_populated_round_trips_through_json() {
    let params = BackendParams {
        output_formats: vec![OutputFormat::Srt, OutputFormat::Vtt, OutputFormat::Lrc],
        timestamp_level: Some(TimestampLevel::Word),
        decoding: Some(DecodingParams {
            best_of: Some(5),
            beam_size: Some(3),
            temperature: Some(0.2),
            ..DecodingParams::default()
        }),
        vad: Some(VadParams {
            threshold: Some(0.5),
            min_speech_duration_ms: Some(250),
            ..VadParams::default()
        }),
        acoustic_diarization: Some(DiarizationRequest {
            speaker_count: SpeakerCountRequest::Range {
                minimum: 2,
                maximum: 5,
            },
            ..DiarizationRequest::default()
        }),
        diarization_config: Some(DiarizationConfig {
            no_stem: true,
            suppress_numerals: true,
            ..DiarizationConfig::default()
        }),
        gpu_device: Some("0".to_owned()),
        flash_attention: Some(true),
        insanely_fast_hf_token: Some("hf_example_token".to_owned()),
        insanely_fast_transcript_path: Some(PathBuf::from("artifacts/ifw.json")),
        no_timestamps: false,
        detect_language_only: false,
        batch_size: Some(16),
        split_on_word: true,
        threads: Some(4),
        processors: Some(2),
        no_gpu: false,
        prompt: Some("medical terminology".to_owned()),
        carry_initial_prompt: true,
        no_fallback: false,
        suppress_nst: true,
        tiny_diarize: false,
        offset_ms: Some(1000),
        duration_ms: Some(30000),
        audio_ctx: Some(0),
        word_threshold: Some(0.01),
        suppress_regex: Some(r"\[.*\]".to_owned()),
        ..BackendParams::default()
    };
    let json_str = serde_json::to_string(&params).expect("serialize");
    assert!(
        !json_str.contains("hf_example_token"),
        "hf token should be redacted from serialized params"
    );
    assert!(
        !json_str.contains("insanely_fast_hf_token"),
        "hf token field should be omitted from serialized params"
    );
    let parsed: BackendParams = serde_json::from_str(&json_str).expect("deserialize");
    assert_eq!(parsed.output_formats.len(), 3);
    assert_eq!(parsed.timestamp_level, Some(TimestampLevel::Word));
    assert_eq!(parsed.decoding.as_ref().unwrap().best_of, Some(5));
    assert_eq!(parsed.vad.as_ref().unwrap().threshold, Some(0.5));
    assert_eq!(
        parsed
            .acoustic_diarization
            .as_ref()
            .map(|request| &request.speaker_count),
        Some(&SpeakerCountRequest::Range {
            minimum: 2,
            maximum: 5
        })
    );
    assert!(parsed.diarization_config.as_ref().unwrap().no_stem);
    assert_eq!(parsed.batch_size, Some(16));
    assert!(
        parsed.insanely_fast_hf_token.is_none(),
        "hf token should not round-trip through serialized params"
    );
    assert_eq!(
        parsed.insanely_fast_transcript_path.as_deref(),
        Some(PathBuf::from("artifacts/ifw.json").as_path())
    );
    assert!(parsed.split_on_word);
    assert_eq!(parsed.threads, Some(4));
    assert_eq!(parsed.processors, Some(2));
    assert!(!parsed.no_gpu);
    assert_eq!(parsed.prompt.as_deref(), Some("medical terminology"));
    assert!(parsed.carry_initial_prompt);
    assert!(parsed.suppress_nst);
    assert_eq!(parsed.offset_ms, Some(1000));
    assert_eq!(parsed.duration_ms, Some(30000));
    assert_eq!(parsed.audio_ctx, Some(0));
    assert_eq!(parsed.word_threshold, Some(0.01));
    assert_eq!(parsed.suppress_regex.as_deref(), Some(r"\[.*\]"));
}

#[test]
fn transcribe_request_missing_backend_params_deserializes_with_default() {
    // Simulates loading old data that lacks the backend_params field.
    let old_json = json!({
        "input": {"kind": "file", "path": "test.wav"},
        "backend": "auto",
        "model": null,
        "language": "en",
        "translate": false,
        "diarize": false,
        "persist": true,
        "db_path": "db.sqlite3",
        "timeout_ms": null
    });
    let request: TranscribeRequest =
        serde_json::from_value(old_json).expect("should deserialize with default backend_params");
    assert!(request.backend_params.output_formats.is_empty());
    assert!(request.backend_params.decoding.is_none());
    assert!(!request.backend_params.no_timestamps);
}

// ---------------------------------------------------------------------------
// Phase 3: CLI args → BackendParams mapping
// ---------------------------------------------------------------------------

#[test]
fn transcribe_args_maps_output_formats_to_backend_params() {
    use franken_whisper::cli::TranscribeArgs;

    let args = TranscribeArgs {
        vocabulary: franken_whisper::cli::CustomVocabularyArgs::default(),
        input: vec![PathBuf::from("test.wav")],
        inputs_from: None,
        checkpoint: None,
        stdin: false,
        mic: false,
        mic_seconds: 15,
        mic_device: None,
        mic_ffmpeg_format: None,
        mic_ffmpeg_source: None,
        backend: BackendKind::Auto,
        model: None,
        language: None,
        translate: false,
        diarize: true,
        no_diarize: false,
        diarization_engine: DiarizationEngine::Auto,
        diarization_fallback: DiarizationFallbackPolicy::Unknown,
        speaker_hints: None,
        speaker_hints_for: Vec::new(),
        enrollment_edge_guard_ms: 100,
        diarization_max_prototypes: 512,
        persist_speaker_profiles: false,
        db: PathBuf::from(".franken_whisper/storage.sqlite3"),
        no_persist: false,
        timeout: None,
        json: false,
        output_md: false,
        output_txt: true,
        output_vtt: false,
        output_srt: true,
        output_csv: false,
        output_json_full: false,
        output_lrc: true,
        output_rttm: false,
        replay_pack: None,
        no_timestamps: false,
        detect_language_only: false,
        split_on_word: false,
        best_of: Some(5),
        beam_size: Some(3),
        max_context: None,
        max_segment_length: None,
        temperature: Some(0.1),
        temperature_increment: None,
        entropy_threshold: None,
        logprob_threshold: None,
        no_speech_threshold: None,
        vad: true,
        vad_model: None,
        vad_threshold: Some(0.6),
        vad_min_speech_ms: None,
        vad_min_silence_ms: None,
        vad_max_speech_s: None,
        vad_speech_pad_ms: None,
        vad_samples_overlap: None,
        batch_size: Some(24),
        timestamp_level: Some(TimestampLevel::Word),
        speaker_count_hard: None,
        speaker_count_range: Some("2..4".to_owned()),
        speaker_count_prior: None,
        gpu_device: Some("0".to_owned()),
        flash_attention: true,
        hf_token: None,
        transcript_path: None,
        no_stem: false,
        diarization_model: None,
        suppress_numerals: false,
        threads: None,
        processors: None,
        no_gpu: false,
        prompt: None,
        carry_initial_prompt: false,
        no_fallback: false,
        suppress_nst: false,
        tiny_diarize: false,
        normalize_segment_text: false,
        offset_ms: None,
        duration_ms: None,
        audio_ctx: None,
        word_threshold: None,
        suppress_regex: None,
        speculative: false,
        fast_model: None,
        quality_model: None,
        speculative_window_ms: None,
        speculative_overlap_ms: None,
        correction_tolerance_wer: None,
        no_adaptive: false,
        always_correct: false,
    };

    let request = args.to_request().expect("valid request");
    let bp = &request.backend_params;

    // Output formats.
    assert_eq!(bp.output_formats.len(), 3);
    assert!(bp.output_formats.contains(&OutputFormat::Txt));
    assert!(bp.output_formats.contains(&OutputFormat::Srt));
    assert!(bp.output_formats.contains(&OutputFormat::Lrc));

    // Decoding params.
    let dec = bp.decoding.as_ref().expect("decoding should be Some");
    assert_eq!(dec.best_of, Some(5));
    assert_eq!(dec.beam_size, Some(3));
    assert_eq!(dec.temperature, Some(0.1));

    // VAD params.
    let vad = bp.vad.as_ref().expect("vad should be Some");
    assert_eq!(vad.threshold, Some(0.6));

    // Speaker count request.
    let count = &bp
        .acoustic_diarization
        .as_ref()
        .expect("speaker count request")
        .speaker_count;
    assert_eq!(
        count,
        &SpeakerCountRequest::Range {
            minimum: 2,
            maximum: 4
        }
    );

    // Top-level batch/timestamp/GPU.
    assert_eq!(bp.batch_size, Some(24));
    assert_eq!(bp.timestamp_level, Some(TimestampLevel::Word));
    assert_eq!(bp.gpu_device.as_deref(), Some("0"));
    assert_eq!(bp.flash_attention, Some(true));
}

// ---------------------------------------------------------------------------
// Phase 3: run report with populated backend_params persists + restores
// ---------------------------------------------------------------------------

#[test]
fn run_report_with_backend_params_round_trips_through_storage() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("storage.sqlite3");
    let store = RunStore::open(&db_path).expect("store");

    let mut report = fixture_report("bp-rt-1", &db_path);
    report.request.backend_params = BackendParams {
        output_formats: vec![OutputFormat::Srt],
        batch_size: Some(16),
        timestamp_level: Some(TimestampLevel::Word),
        no_timestamps: true,
        ..BackendParams::default()
    };
    store.persist_report(&report).expect("persist");

    // Export and import to a fresh DB to test full serialization round-trip.
    let export_dir = dir.path().join("export");
    let state_root = dir.path().join("state");
    sync::export(&db_path, &export_dir, &state_root).expect("export");

    let target_db = dir.path().join("target.sqlite3");
    let result =
        sync::import(&target_db, &export_dir, &state_root, ConflictPolicy::Reject).expect("import");
    assert_eq!(result.runs_imported, 1);
}

// ---------------------------------------------------------------------------
// Phase 3: cross-input mode error consistency
// ---------------------------------------------------------------------------

#[test]
fn file_stdin_mic_all_produce_input_source_variants() {
    // Verify all three input modes produce the correct InputSource variant.
    let file_request = TranscribeRequest {
        input: InputSource::File {
            path: PathBuf::from("test.wav"),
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
    };
    assert!(matches!(file_request.input, InputSource::File { .. }));

    let stdin_request = TranscribeRequest {
        input: InputSource::Stdin {
            hint_extension: None,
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
    };
    assert!(matches!(stdin_request.input, InputSource::Stdin { .. }));

    let mic_request = TranscribeRequest {
        input: InputSource::Microphone {
            seconds: 5,
            device: None,
            ffmpeg_format: None,
            ffmpeg_source: None,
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
    };
    assert!(matches!(mic_request.input, InputSource::Microphone { .. }));

    // All three should serialize cleanly.
    for request in [&file_request, &stdin_request, &mic_request] {
        let json_str = serde_json::to_string(request).expect("serialize");
        let _parsed: TranscribeRequest =
            serde_json::from_str(&json_str).expect("round-trip deserialize");
    }
}

#[cfg(unix)]
#[test]
fn transcribe_file_input_crosses_ingest_normalize_backend_with_stub_whisper_cpp() {
    if !ffmpeg_available() {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let input_wav = dir.path().join("file_input.wav");
    generate_voiced_wav(&input_wav);

    let report = run_transcribe_json_with_stub(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
    );

    assert_eq!(report["result"]["backend"], "whisper_cpp");
    assert_eq!(report["result"]["transcript"], "stub transcript");
    assert_eq!(report["result"]["segments"][0]["speaker"], "SPEAKER_00");
}

#[cfg(unix)]
#[test]
fn tiny_diarize_emits_native_json_artifact_and_preserves_speaker_turn_signal() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_tiny_diarize_stub_binary(dir.path());
    let input_wav = dir.path().join("tiny_diarize_input.wav");
    generate_voiced_wav_without_ffmpeg(&input_wav, 250);

    let report = run_transcribe_json_with_stub(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--tiny-diarize",
            "--max-context",
            "0",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
    );

    assert_eq!(report["result"]["backend"], "whisper_cpp");
    assert_eq!(
        report["result"]["transcript"],
        "synthetic speaker one synthetic speaker two"
    );
    assert_eq!(
        report["result"]["segments"][0]["text"],
        "synthetic speaker one"
    );
    assert_eq!(report["result"]["segments"][0]["start_sec"], 0.0);
    assert_eq!(report["result"]["segments"][0]["end_sec"], 0.5);
    assert_eq!(report["result"]["segments"][1]["start_sec"], 0.5);
    assert_eq!(report["result"]["segments"][1]["end_sec"], 1.0);
    assert_eq!(
        report["result"]["raw_output"]["transcription"][0]["speaker_turn_next"],
        true
    );
    assert_eq!(
        report["result"]["raw_output"]["transcription"][1]["speaker_turn_next"],
        false
    );
    assert!(
        report["result"]["artifact_paths"]
            .as_array()
            .expect("artifact paths")
            .iter()
            .filter_map(serde_json::Value::as_str)
            .any(|path| path.ends_with("/whispercpp_output.json")),
        "expected artifact path basename whispercpp_output.json"
    );
}

#[cfg(unix)]
#[test]
fn split_on_word_bridge_preserves_zero_duration_observation_in_final_json() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_zero_duration_word_stub_binary(dir.path());
    let input_wav = dir.path().join("zero_duration_word_input.wav");
    generate_voiced_wav_without_ffmpeg(&input_wav, 250);

    let report = run_transcribe_json_with_stub(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--split-on-word",
            "--max-segment-length",
            "100",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
    );

    let segments = report["result"]["segments"]
        .as_array()
        .expect("final result segments");
    assert_eq!(segments.len(), 3);
    assert_eq!(segments[0]["text"], "first");
    assert_eq!(segments[0]["start_sec"], 0.0);
    assert_eq!(segments[0]["end_sec"], 1.0);
    assert_eq!(segments[1]["text"], "zero-width");
    let total_confidence = 0.91 + 0.72 + 0.83;
    for (segment, raw_confidence) in segments.iter().zip([0.91, 0.72, 0.83]) {
        assert_eq!(segment["confidence"], raw_confidence / total_confidence);
    }
    assert_eq!(
        report["result"]["raw_output"]["transcription"][1]["confidence"],
        0.72
    );
    assert!(segments[1]["start_sec"].is_null());
    assert!(segments[1]["end_sec"].is_null());
    assert_eq!(segments[2]["text"], "third");
    assert_eq!(segments[2]["start_sec"], 1.5);
    assert_eq!(segments[2]["end_sec"], 2.0);

    assert_eq!(
        report["result"]["raw_output"]["transcription"][1]["offsets"],
        serde_json::json!({"from": 1000, "to": 1000}),
        "the adapter must preserve the decoder's raw evidence"
    );
}

#[cfg(unix)]
#[test]
fn robot_tiny_diarize_emits_redacted_hint_evidence_and_native_acoustic_report() {
    let dir = tempdir().expect("private test directory");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_tiny_diarize_stub_binary(dir.path());
    let input_wav = dir.path().join("tiny_diarize_robot_input.wav");
    generate_voiced_wav_without_ffmpeg(&input_wav, 1_250);

    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args([
            "robot",
            "run",
            "--input",
            input_wav.to_str().expect("test input must be valid UTF-8"),
            "--backend",
            "whisper-cpp",
            "--tiny-diarize",
            "--max-context",
            "0",
            "--diarize",
            "--diarization-engine",
            "acoustic",
            "--no-persist",
        ])
        .env("FRANKEN_WHISPER_STATE_DIR", &state_root)
        .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub_bin)
        // This fixture proves propagation of whisper.cpp's TinyDiarize turn
        // markers into the acoustic report. A cached native Whisper model must
        // not bypass the purpose-built bridge response on developer machines.
        .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
        .output()
        .expect("robot TinyDiarize acoustic run must execute");

    assert!(
        output.status.success(),
        "robot TinyDiarize acoustic run must succeed; stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let stdout = String::from_utf8(output.stdout)
        .expect("robot TinyDiarize acoustic output must be valid UTF-8");
    let events: Vec<serde_json::Value> = stdout
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("robot output line must be valid NDJSON"))
        .collect();

    let hint_evidence = events
        .iter()
        .find(|event| {
            event["event"] == "stage" && event["code"] == "diarize.tiny_diarize_hint_evidence"
        })
        .expect("robot run must emit TinyDiarize hint evidence");
    let serialized_hint_evidence = hint_evidence.to_string();
    for (description, forbidden) in [
        ("fixture transcript data", "synthetic speaker one"),
        ("fixture transcript data", "synthetic speaker two"),
        ("turn metadata", "speaker_turn_next"),
        ("backend raw material", "raw_output"),
    ] {
        assert!(
            !serialized_hint_evidence.contains(forbidden),
            "TinyDiarize hint evidence must not expose {description}"
        );
    }
    assert!(
        hint_evidence["stage"] == "diarize",
        "TinyDiarize hint evidence must be a diarize stage event"
    );
    let payload = hint_evidence["payload"]
        .as_object()
        .expect("TinyDiarize hint evidence payload must be an object");
    assert!(
        payload.len() == 6
            && [
                "source",
                "requested",
                "accepted_count",
                "validation",
                "trace_id",
                "elapsed_ms",
            ]
            .into_iter()
            .all(|field| payload.contains_key(field)),
        "TinyDiarize hint evidence must contain only aggregate evidence and generic event metadata"
    );
    assert!(
        payload["source"] == "whisper_cpp.transcription",
        "TinyDiarize hint evidence source must identify whisper.cpp transcription"
    );
    assert!(
        payload["requested"] == true,
        "TinyDiarize hint evidence must record requested=true"
    );
    assert!(
        payload["accepted_count"] == 1,
        "TinyDiarize hint evidence must record one accepted boundary"
    );
    assert!(
        payload["validation"] == "accepted",
        "TinyDiarize hint evidence must record accepted validation"
    );
    assert!(
        payload["trace_id"]
            .as_str()
            .is_some_and(|value| !value.is_empty()),
        "TinyDiarize hint evidence must retain a non-empty event trace identifier"
    );
    assert!(
        payload["elapsed_ms"].as_u64().is_some(),
        "TinyDiarize hint evidence must retain bounded elapsed-time metadata"
    );
    for forbidden_key in ["offsets", "transcription", "text", "raw_output", "path"] {
        assert!(
            !payload.contains_key(forbidden_key),
            "TinyDiarize hint evidence must not expose `{forbidden_key}`"
        );
    }

    let run_complete = events
        .iter()
        .find(|event| event["event"] == "run_complete")
        .expect("robot run must emit run_complete");
    assert!(
        run_complete["backend"] == "whisper_cpp",
        "run_complete must identify the whisper.cpp backend"
    );
    let diarization_report = serde_json::from_value::<franken_whisper::model::DiarizationReport>(
        run_complete["diarization"].clone(),
    )
    .expect("run_complete must contain a typed native acoustic report");
    diarization_report
        .speaker_count
        .estimate
        .as_ref()
        .expect("native acoustic report must retain its speaker-count estimate")
        .validate()
        .expect("native acoustic speaker-count estimate must satisfy its public contract");
    assert!(
        run_complete["diarization"]["implementation"] == "native-acoustic-v2",
        "run_complete diarization must identify the native acoustic implementation"
    );
    assert!(
        run_complete["diarization"]["contract_version"] == "acoustic-diarization-v3",
        "run_complete diarization must use the acoustic contract"
    );
    assert!(
        run_complete["diarization"]["feature_schema"] == "acoustic-feature-v2",
        "run_complete diarization must use the native acoustic feature schema"
    );
    assert!(
        !run_complete
            .as_object()
            .expect("run_complete must be an object")
            .contains_key("raw_output"),
        "run_complete must not expose backend raw_output"
    );
}

#[cfg(unix)]
#[test]
fn transcribe_bridge_fixture_with_no_diarize_emits_skip_events_and_preserves_segments() {
    if !ffmpeg_available() {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary_without_speaker(dir.path());
    let input_wav = dir.path().join("file_input_no_optional.wav");
    generate_voiced_wav(&input_wav);

    let report = run_transcribe_json_with_stub(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
    );

    assert_eq!(report["result"]["backend"], "whisper_cpp");
    assert_eq!(report["result"]["transcript"], "stub transcript");
    assert_eq!(report["result"]["segments"][0]["text"], "stub transcript");
    assert!(
        report["result"]["segments"][0]["speaker"].is_null(),
        "speaker should remain null when the fixture helper disables pipeline diarization"
    );

    let events = report["events"].as_array().expect("events");
    let codes = events
        .iter()
        .filter_map(|event| event["code"].as_str())
        .collect::<Vec<_>>();
    for code in [
        "vad.skip",
        "separate.skip",
        "align.skip",
        "punctuate.skip",
        "diarize.skip",
        "persist.skip",
    ] {
        assert!(
            codes.contains(&code),
            "expected skip event `{code}` in {codes:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn transcribe_file_input_uses_builtin_normalizer_when_ffmpeg_missing() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let input_wav = dir.path().join("file_input_builtin.wav");
    generate_voiced_wav_without_ffmpeg(&input_wav, 250);

    let report = run_transcribe_json_with_stub_env(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
        &[("PATH", "")],
    );

    assert_eq!(report["result"]["backend"], "whisper_cpp");
    assert_eq!(report["result"]["transcript"], "stub transcript");
    let events = report["events"].as_array().expect("events");
    assert!(
        events.iter().any(|event| event["code"] == "ingest.ok"),
        "expected ingest.ok event in report events"
    );
    assert!(
        events.iter().any(|event| event["code"] == "normalize.ok"),
        "expected normalize.ok event in report events"
    );
}

#[cfg(unix)]
#[test]
fn transcribe_file_input_falls_back_to_builtin_when_auto_provision_is_disabled() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let input_wav = dir.path().join("file_input_builtin_no_autoprov.wav");
    generate_voiced_wav_without_ffmpeg(&input_wav, 250);

    let report = run_transcribe_json_with_stub_env(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
        &[("PATH", ""), ("FRANKEN_WHISPER_AUTO_PROVISION_FFMPEG", "0")],
    );

    assert_eq!(report["result"]["backend"], "whisper_cpp");
    assert_eq!(report["result"]["transcript"], "stub transcript");
    let events = report["events"].as_array().expect("events");
    assert!(
        events.iter().any(|event| event["code"] == "ingest.ok"),
        "expected ingest.ok event in report events"
    );
    assert!(
        events.iter().any(|event| event["code"] == "normalize.ok"),
        "expected normalize.ok event in report events"
    );
}

#[cfg(unix)]
#[test]
fn transcribe_file_input_uses_state_dir_provisioned_ffmpeg_when_path_is_missing() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let input_wav = dir.path().join("file_input_provisioned_ffmpeg.wav");
    let provisioned_bin_dir = state_root.join("tools/ffmpeg/bin");
    let ffmpeg_marker = dir.path().join("ffmpeg_invocation.txt");
    let ffprobe_marker = dir.path().join("ffprobe_invocation.txt");
    // The stub copies its input, so the input must already be what ffmpeg
    // would write: 16 kHz mono.
    generate_voiced_wav_at(&input_wav, 250, 16_000);
    write_provisioned_ffmpeg_stub(&provisioned_bin_dir);
    write_provisioned_ffprobe_stub(&provisioned_bin_dir);
    let ffmpeg_marker_env = ffmpeg_marker
        .to_str()
        .expect("marker path should be valid utf-8");
    let ffprobe_marker_env = ffprobe_marker
        .to_str()
        .expect("marker path should be valid utf-8");

    let report = run_transcribe_json_with_stub_env(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
        &[
            ("PATH", ""),
            ("FRANKEN_WHISPER_AUTO_PROVISION_FFMPEG", "0"),
            // Force the ffmpeg normalizer so the provisioned stub is actually
            // invoked. Without this, the built-in symphonia decoder handles
            // WAV files natively and ffmpeg is never called.
            ("FRANKEN_WHISPER_FORCE_FFMPEG_NORMALIZE", "1"),
            ("FRANKEN_WHISPER_TEST_FFMPEG_MARKER", ffmpeg_marker_env),
            ("FRANKEN_WHISPER_TEST_FFPROBE_MARKER", ffprobe_marker_env),
        ],
    );

    assert_eq!(report["result"]["backend"], "whisper_cpp");
    assert_eq!(report["result"]["transcript"], "stub transcript");
    let events = report["events"].as_array().expect("events");
    assert!(
        events.iter().any(|event| event["code"] == "normalize.ok"),
        "expected normalize.ok event in report events"
    );
    assert!(
        ffmpeg_marker.is_file(),
        "state-dir provisioned ffmpeg should be invoked when PATH ffmpeg is unavailable"
    );
    assert!(
        !ffprobe_marker.exists(),
        "normalized PCM WAV duration should use the exact header probe without spawning ffprobe"
    );
}

#[cfg(unix)]
#[test]
fn transcribe_mic_input_uses_state_dir_provisioned_ffmpeg_when_path_is_missing() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let provisioned_bin_dir = state_root.join("tools/ffmpeg/bin");
    let ffmpeg_marker = dir.path().join("ffmpeg_invocation_mic.txt");
    let ffprobe_marker = dir.path().join("ffprobe_invocation_mic.txt");
    let capture = dir.path().join("captured.wav");
    generate_voiced_wav_at(&capture, 1_000, 16_000);
    write_provisioned_ffmpeg_stub(&provisioned_bin_dir);
    write_provisioned_ffprobe_stub(&provisioned_bin_dir);
    let ffmpeg_marker_env = ffmpeg_marker
        .to_str()
        .expect("marker path should be valid utf-8");
    let ffprobe_marker_env = ffprobe_marker
        .to_str()
        .expect("marker path should be valid utf-8");

    let report = run_transcribe_json_with_stub_env(
        &[
            "--mic",
            "--mic-seconds",
            "1",
            "--mic-ffmpeg-format",
            "lavfi",
            "--mic-ffmpeg-source",
            "anullsrc=r=16000:cl=mono",
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
        &[
            ("PATH", ""),
            ("FRANKEN_WHISPER_AUTO_PROVISION_FFMPEG", "0"),
            (
                "FRANKEN_WHISPER_TEST_FFMPEG_CAPTURE",
                capture.to_str().expect("utf8"),
            ),
            ("FRANKEN_WHISPER_TEST_FFMPEG_MARKER", ffmpeg_marker_env),
            ("FRANKEN_WHISPER_TEST_FFPROBE_MARKER", ffprobe_marker_env),
        ],
    );

    let events = report["events"].as_array().expect("events");
    assert!(
        events.iter().any(|event| event["code"] == "ingest.ok"),
        "expected ingest.ok event in report events"
    );
    assert!(
        events.iter().any(|event| event["code"] == "normalize.ok"),
        "expected normalize.ok event in report events"
    );
    assert!(
        ffmpeg_marker.is_file(),
        "state-dir provisioned ffmpeg should be invoked for mic flow when PATH ffmpeg is unavailable"
    );
    assert!(
        !ffprobe_marker.exists(),
        "a recorded PCM WAV's duration comes from its header, without spawning ffprobe"
    );
}

#[cfg(unix)]
#[test]
fn transcribe_stdin_input_crosses_ingest_normalize_backend_with_stub_whisper_cpp() {
    if !ffmpeg_available() {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let input_wav = dir.path().join("stdin_input.wav");
    generate_voiced_wav(&input_wav);
    let wav_bytes = std::fs::read(&input_wav).expect("wav bytes");

    let report = run_transcribe_json_with_stub(
        &[
            "--stdin",
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        Some(&wav_bytes),
        &stub_bin,
        &state_root,
    );

    assert_eq!(report["result"]["backend"], "whisper_cpp");
    assert_eq!(report["result"]["transcript"], "stub transcript");
}

#[cfg(unix)]
#[test]
fn transcribe_mic_line_in_input_crosses_ingest_normalize_backend_with_stub_whisper_cpp() {
    if !ffmpeg_available() {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());

    let report = run_transcribe_json_with_stub(
        &[
            "--mic",
            "--mic-seconds",
            "1",
            "--mic-ffmpeg-format",
            "lavfi",
            "--mic-ffmpeg-source",
            "sine=frequency=440:sample_rate=16000:duration=0.3",
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
    );

    assert_eq!(report["result"]["backend"], "whisper_cpp");
    assert_eq!(report["result"]["transcript"], "stub transcript");
}

#[cfg(unix)]
#[test]
fn transcribe_happy_path_stage_sequence_contract_is_stable() {
    if !ffmpeg_available() {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let db_path = dir.path().join("happy_path.sqlite3");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let input_wav = dir.path().join("happy_path.wav");
    generate_voiced_wav(&input_wav);

    let report = run_transcribe_json_with_stub(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--db",
            db_path.to_str().expect("utf8"),
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
    );

    let events = report["events"]
        .as_array()
        .expect("events should be an array");
    assert!(
        !events.is_empty(),
        "report should include stage events in json output"
    );

    let code_index = |code: &str| -> usize {
        let position = events.iter().position(|event| event["code"] == code);
        assert!(
            position.is_some(),
            "expected event code `{code}` in {events:?}"
        );
        position.unwrap()
    };
    let ingest_start = code_index("ingest.start");
    let normalize_start = code_index("normalize.start");
    let backend_start = code_index("backend.start");
    let acceleration_start = code_index("acceleration.start");
    let acceleration_terminal = code_index("acceleration.ok");
    let persist_start = code_index("persist.start");
    let persist_ok = code_index("persist.ok");

    assert!(ingest_start < normalize_start);
    assert!(normalize_start < backend_start);
    assert!(backend_start < acceleration_start);
    assert!(acceleration_start < acceleration_terminal);
    assert!(acceleration_terminal < persist_start);
    assert!(persist_start < persist_ok);
}

#[cfg(unix)]
#[test]
fn transcribe_backend_stage_payload_exposes_execution_metadata() {
    if !ffmpeg_available() {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let input_wav = dir.path().join("backend_meta.wav");
    generate_voiced_wav(&input_wav);

    let report = run_transcribe_json_with_stub_env(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
        &[("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")],
    );

    let events = report["events"].as_array().expect("events should be array");
    let backend_ok = events
        .iter()
        .find(|event| event["code"] == "backend.ok")
        .expect("backend.ok stage should be present");
    let backend_payload = &backend_ok["payload"];

    assert_eq!(backend_payload["resolved_backend"], "whisper_cpp");
    assert_eq!(backend_payload["implementation"], "bridge");
    assert_eq!(backend_payload["execution_mode"], "bridge_only");
    assert_eq!(backend_payload["native_rollout_stage"], "sole");
    assert!(backend_payload["engine_identity"].is_string());
    assert!(
        backend_payload["engine_version"].is_string()
            || backend_payload["engine_version"].is_null()
    );
    assert!(backend_payload["native_fallback_error"].is_null());

    let replay_event = events
        .iter()
        .find(|event| event["code"] == "replay.envelope")
        .expect("replay.envelope stage should be present");
    let replay_payload = &replay_event["payload"];
    assert_eq!(
        replay_payload["implementation"],
        backend_payload["implementation"]
    );
    assert_eq!(
        replay_payload["execution_mode"],
        backend_payload["execution_mode"]
    );
    assert_eq!(
        replay_payload["native_rollout_stage"],
        backend_payload["native_rollout_stage"]
    );
    assert_eq!(
        replay_payload["native_fallback_error"],
        backend_payload["native_fallback_error"]
    );
}

#[cfg(unix)]
#[test]
fn transcribe_bridge_only_mode_recovers_with_native_when_bridge_binary_missing() {
    if !ffmpeg_available() {
        return;
    }
    // The native engine is now real inference (bd-jryr): recovery requires a
    // resolvable model file. Skip when the gated test model is absent.
    if franken_whisper::native_engine::find_model_file("tiny.en").is_none() {
        eprintln!("skipping: ggml-tiny.en.bin not found (see scripts/fetch_test_models.sh)");
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let missing_bridge_bin = dir.path().join("missing-whisper-cli");
    let input_wav = dir.path().join("bridge_recovery.wav");
    generate_voiced_wav(&input_wav);

    let report = run_transcribe_json_with_stub_env(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
        &[
            (
                "FRANKEN_WHISPER_WHISPER_CPP_BIN",
                missing_bridge_bin.to_str().expect("utf8"),
            ),
            ("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL", "tiny.en"),
            ("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "1"),
        ],
    );

    let events = report["events"].as_array().expect("events should be array");
    let backend_ok = events
        .iter()
        .find(|event| event["code"] == "backend.ok")
        .expect("backend.ok stage should be present");
    let backend_payload = &backend_ok["payload"];

    assert_eq!(backend_payload["resolved_backend"], "whisper_cpp");
    assert_eq!(backend_payload["implementation"], "native");
    assert_eq!(
        backend_payload["execution_mode"],
        "bridge_only_native_recovery"
    );
    assert_eq!(backend_payload["native_rollout_stage"], "sole");
    assert!(backend_payload["native_fallback_error"].is_string());

    let replay_event = events
        .iter()
        .find(|event| event["code"] == "replay.envelope")
        .expect("replay.envelope stage should be present");
    let replay_payload = &replay_event["payload"];

    assert_eq!(
        replay_payload["implementation"],
        backend_payload["implementation"]
    );
    assert_eq!(
        replay_payload["execution_mode"],
        backend_payload["execution_mode"]
    );
    assert_eq!(
        replay_payload["native_rollout_stage"],
        backend_payload["native_rollout_stage"]
    );
    assert_eq!(
        replay_payload["native_fallback_error"],
        backend_payload["native_fallback_error"]
    );
}

#[cfg(unix)]
#[test]
fn transcribe_acceleration_context_telemetry_round_trips_in_run_artifacts() {
    if !ffmpeg_available() {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let db_path = dir.path().join("telemetry.sqlite3");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let input_wav = dir.path().join("telemetry.wav");
    generate_voiced_wav(&input_wav);

    let report = run_transcribe_json_with_stub(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--db",
            db_path.to_str().expect("utf8"),
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
    );

    let events = report["events"].as_array().expect("events should be array");
    let accel_event = events
        .iter()
        .find(|event| event["code"] == "acceleration.context")
        .expect("acceleration.context stage event should be present");
    let payload = &accel_event["payload"];
    assert!(payload["logical_stream_owner_id"].is_string());
    assert!(payload["logical_stream_kind"].is_string());
    assert!(payload["acceleration_backend"].is_string());
    assert!(payload["mode"].is_string());
    let fence = &payload["cancellation_fence"];
    assert_eq!(fence["status"], "open");
    assert!(fence["checked_at_rfc3339"].is_string());
    assert!(fence["budget_remaining_ms"].is_number() || fence["budget_remaining_ms"].is_null());
    assert!(fence["error"].is_null());
    assert!(fence["error_code"].is_null());

    let run_level_context = &report["acceleration_context"];
    assert_eq!(
        run_level_context["logical_stream_owner_id"],
        payload["logical_stream_owner_id"]
    );
    assert_eq!(
        run_level_context["logical_stream_kind"],
        payload["logical_stream_kind"]
    );
    assert_eq!(
        run_level_context["cancellation_fence"],
        payload["cancellation_fence"]
    );

    let evidence = report["evidence"]
        .as_array()
        .expect("run artifact should include evidence array");
    let accel_evidence = evidence
        .iter()
        .find(|entry| entry["logical_stream_owner_id"].is_string())
        .expect("acceleration context should be captured in run evidence");
    assert_eq!(
        accel_evidence["logical_stream_owner_id"],
        payload["logical_stream_owner_id"]
    );
    assert_eq!(
        accel_evidence["logical_stream_kind"],
        payload["logical_stream_kind"]
    );
    assert_eq!(
        accel_evidence["cancellation_fence"],
        payload["cancellation_fence"]
    );

    let run_id = report["run_id"].as_str().expect("run_id should be present");
    let store = RunStore::open(&db_path).expect("store should open");
    let details = store
        .load_run_details(run_id)
        .expect("load should succeed")
        .expect("persisted run should exist");
    let persisted_event = details
        .events
        .iter()
        .find(|event| event.code == "acceleration.context")
        .expect("acceleration.context event should be persisted");
    assert_eq!(
        persisted_event.payload["logical_stream_owner_id"],
        payload["logical_stream_owner_id"]
    );
    assert_eq!(
        persisted_event.payload["logical_stream_kind"],
        payload["logical_stream_kind"]
    );
    assert_eq!(
        persisted_event.payload["cancellation_fence"],
        payload["cancellation_fence"]
    );
}

#[cfg(unix)]
#[test]
fn transcribe_backend_routing_stage_event_has_required_decision_contract_fields() {
    if !ffmpeg_available() {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let input_wav = dir.path().join("routing.wav");
    generate_voiced_wav(&input_wav);

    let report = run_transcribe_json_with_stub(
        &[
            "--input",
            input_wav.to_str().expect("utf8"),
            "--backend",
            "auto",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
    );

    let events = report["events"].as_array().expect("events should be array");
    let routing_event = events
        .iter()
        .find(|event| event["code"] == "backend.routing.decision_contract")
        .expect("routing decision contract stage should be present");
    let payload = &routing_event["payload"];

    let required_non_null_fields = [
        "version",
        "schema_version",
        "policy_id",
        "mode",
        "contract",
        "state_space",
        "observed_state",
        "action_set",
        "chosen_action",
        "fallback_active",
        "expected_losses",
        "posterior_snapshot",
        "calibration_score",
        "e_process",
        "ci_width",
        "recommended_order",
        "static_order",
        "availability",
        "provenance",
        "duration_seconds",
        "duration_bucket",
        "diarize",
        "decision_id",
        "trace_id",
    ];
    for field in required_non_null_fields {
        assert!(
            !payload[field].is_null(),
            "routing stage payload missing required field `{field}`"
        );
    }
    assert!(
        payload.get("adaptive_router_state").is_some(),
        "routing stage payload should include adaptive_router_state key"
    );
}

#[test]
fn transcribe_args_maps_mic_line_in_envelope_into_request() {
    use franken_whisper::cli::TranscribeArgs;

    let args = TranscribeArgs {
        vocabulary: franken_whisper::cli::CustomVocabularyArgs::default(),
        input: Vec::new(),
        inputs_from: None,
        checkpoint: None,
        stdin: false,
        mic: true,
        mic_seconds: 42,
        mic_device: Some("hw:2,0".to_owned()),
        mic_ffmpeg_format: Some("alsa".to_owned()),
        mic_ffmpeg_source: Some("hw:2,0".to_owned()),
        backend: BackendKind::WhisperCpp,
        model: Some("base.en".to_owned()),
        language: Some("en".to_owned()),
        translate: false,
        diarize: false,
        no_diarize: false,
        diarization_engine: DiarizationEngine::Auto,
        diarization_fallback: DiarizationFallbackPolicy::Unknown,
        speaker_hints: None,
        speaker_hints_for: Vec::new(),
        enrollment_edge_guard_ms: 100,
        diarization_max_prototypes: 512,
        persist_speaker_profiles: false,
        db: PathBuf::from(".franken_whisper/storage.sqlite3"),
        no_persist: true,
        timeout: Some(30),
        json: false,
        output_md: false,
        output_txt: false,
        output_vtt: false,
        output_srt: false,
        output_csv: false,
        output_json_full: false,
        output_lrc: false,
        output_rttm: false,
        replay_pack: None,
        no_timestamps: false,
        detect_language_only: false,
        split_on_word: false,
        best_of: None,
        beam_size: None,
        max_context: None,
        max_segment_length: None,
        temperature: None,
        temperature_increment: None,
        entropy_threshold: None,
        logprob_threshold: None,
        no_speech_threshold: None,
        vad: false,
        vad_model: None,
        vad_threshold: None,
        vad_min_speech_ms: None,
        vad_min_silence_ms: None,
        vad_max_speech_s: None,
        vad_speech_pad_ms: None,
        vad_samples_overlap: None,
        batch_size: None,
        timestamp_level: None,
        speaker_count_hard: None,
        speaker_count_range: None,
        speaker_count_prior: None,
        gpu_device: None,
        flash_attention: false,
        hf_token: None,
        transcript_path: None,
        no_stem: false,
        diarization_model: None,
        suppress_numerals: false,
        threads: None,
        processors: None,
        no_gpu: false,
        prompt: None,
        carry_initial_prompt: false,
        no_fallback: false,
        suppress_nst: false,
        tiny_diarize: false,
        normalize_segment_text: false,
        offset_ms: None,
        duration_ms: None,
        audio_ctx: None,
        word_threshold: None,
        suppress_regex: None,
        speculative: false,
        fast_model: None,
        quality_model: None,
        speculative_window_ms: None,
        speculative_overlap_ms: None,
        correction_tolerance_wer: None,
        no_adaptive: false,
        always_correct: false,
    };

    let request = args.to_request().expect("valid mic request");
    let input = request.input;
    assert!(
        matches!(
            &input,
            InputSource::Microphone {
                seconds: _,
                device: _,
                ffmpeg_format: _,
                ffmpeg_source: _
            }
        ),
        "expected microphone input source, got {input:?}"
    );
    if let InputSource::Microphone {
        seconds,
        device,
        ffmpeg_format,
        ffmpeg_source,
    } = input
    {
        assert_eq!(seconds, 42);
        assert_eq!(device.as_deref(), Some("hw:2,0"));
        assert_eq!(ffmpeg_format.as_deref(), Some("alsa"));
        assert_eq!(ffmpeg_source.as_deref(), Some("hw:2,0"));
    } else {
        return;
    }
    assert_eq!(request.backend, BackendKind::WhisperCpp);
    assert!(!request.persist);
    assert_eq!(request.timeout_ms, Some(30_000));
}

// ---------------------------------------------------------------------------
// Conformance: segment invariant enforcement
// ---------------------------------------------------------------------------

#[test]
fn conformance_rejects_out_of_bounds_confidence() {
    use franken_whisper::conformance::validate_segment_invariants;

    let segments = vec![TranscriptionSegment {
        start_sec: Some(0.0),
        end_sec: Some(1.0),
        text: "hello".to_owned(),
        speaker: None,
        confidence: Some(1.5),
    }];
    let error = validate_segment_invariants(&segments).expect_err("should reject confidence > 1.0");
    assert!(error.to_string().contains("confidence"));
}

#[test]
fn conformance_rejects_negative_confidence() {
    use franken_whisper::conformance::validate_segment_invariants;

    let segments = vec![TranscriptionSegment {
        start_sec: Some(0.0),
        end_sec: Some(1.0),
        text: "hello".to_owned(),
        speaker: None,
        confidence: Some(-0.01),
    }];
    let error = validate_segment_invariants(&segments).expect_err("should reject confidence < 0.0");
    assert!(error.to_string().contains("confidence"));
}

#[test]
fn conformance_rejects_empty_speaker_label() {
    use franken_whisper::conformance::validate_segment_invariants;

    let segments = vec![TranscriptionSegment {
        start_sec: Some(0.0),
        end_sec: Some(1.0),
        text: "hello".to_owned(),
        speaker: Some("   ".to_owned()),
        confidence: None,
    }];
    let error = validate_segment_invariants(&segments).expect_err("should reject empty speaker");
    assert!(error.to_string().contains("empty speaker"));
}

#[test]
fn conformance_accepts_valid_segments_with_all_fields() {
    use franken_whisper::conformance::validate_segment_invariants;

    let segments = vec![
        TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(1.0),
            text: "hello".to_owned(),
            speaker: Some("SPEAKER_00".to_owned()),
            confidence: Some(0.0),
        },
        TranscriptionSegment {
            start_sec: Some(1.0),
            end_sec: Some(2.0),
            text: "world".to_owned(),
            speaker: Some("SPEAKER_01".to_owned()),
            confidence: Some(1.0),
        },
    ];
    assert!(validate_segment_invariants(&segments).is_ok());
}

#[test]
fn conformance_engine_trait_capabilities_are_consistent() {
    use franken_whisper::backend::{
        Engine, InsanelyFastEngine, WhisperCppEngine, WhisperDiarizationEngine,
    };

    let wcpp = WhisperCppEngine;
    assert_eq!(wcpp.kind(), BackendKind::WhisperCpp);
    assert!(!wcpp.capabilities().supports_diarization);
    assert!(wcpp.capabilities().supports_translation);

    let ifw = InsanelyFastEngine;
    assert_eq!(ifw.kind(), BackendKind::InsanelyFast);
    assert!(ifw.capabilities().supports_diarization);
    assert!(ifw.capabilities().supports_gpu);

    let wd = WhisperDiarizationEngine;
    assert_eq!(wd.kind(), BackendKind::WhisperDiarization);
    assert!(wd.capabilities().supports_diarization);
    assert!(!wd.capabilities().supports_translation);
}

#[test]
fn conformance_all_engines_returns_three_engines() {
    use franken_whisper::backend::all_engines;

    let engines = all_engines();
    assert_eq!(engines.len(), 6);

    let names: Vec<&str> = engines.iter().map(|e| e.name()).collect();
    assert!(names.contains(&"whisper.cpp"));
    assert!(names.contains(&"insanely-fast-whisper"));
    assert!(names.contains(&"whisper-diarization"));
}

#[test]
fn conformance_engine_for_returns_correct_engine() {
    use franken_whisper::backend::engine_for;

    let engine = engine_for(BackendKind::WhisperCpp).expect("should return engine");
    assert_eq!(engine.name(), "whisper.cpp");

    let engine = engine_for(BackendKind::InsanelyFast).expect("should return engine");
    assert_eq!(engine.name(), "insanely-fast-whisper");

    assert!(engine_for(BackendKind::Auto).is_none());
}

// ---------------------------------------------------------------------------
// Sync: ConflictPolicy::Overwrite
// ---------------------------------------------------------------------------

#[test]
fn sync_overwrite_policy_replaces_conflicting_run() {
    let dir = tempdir().expect("tempdir");
    let source_db = dir.path().join("source.sqlite3");
    let target_db = dir.path().join("target.sqlite3");
    let export_dir = dir.path().join("export");
    let state_root = dir.path().join("state");

    // Persist run in source and target (same run_id, different transcripts)
    let store = RunStore::open(&source_db).expect("source store");
    let mut source_report = fixture_report("conflict-1", &source_db);
    source_report.result.transcript = "updated transcript".to_owned();
    store
        .persist_report(&source_report)
        .expect("persist source");

    let target_store = RunStore::open(&target_db).expect("target store");
    target_store
        .persist_report(&fixture_report("conflict-1", &target_db))
        .expect("persist target");

    // Export source
    sync::export(&source_db, &export_dir, &state_root).expect("export");

    // Import with Overwrite policy
    let result = sync::import(
        &target_db,
        &export_dir,
        &state_root,
        ConflictPolicy::Overwrite,
    )
    .expect("import with overwrite");

    assert_eq!(result.runs_imported, 1);

    // Verify overwritten data
    let details = target_store
        .load_run_details("conflict-1")
        .expect("load")
        .expect("exists");
    assert_eq!(details.transcript, "updated transcript");
}

#[test]
fn sync_overwrite_strict_policy_replaces_conflicting_segment_row() {
    use franken_whisper::storage::BlockingConnection as Connection;
    use fsqlite_types::SqliteValue;

    let dir = tempdir().expect("tempdir");
    let source_db = dir.path().join("source.sqlite3");
    let target_db = dir.path().join("target.sqlite3");
    let export_dir = dir.path().join("export");
    let state_root = dir.path().join("state");

    let source_store = RunStore::open(&source_db).expect("source store");
    source_store
        .persist_report(&fixture_report("strict-seg-1", &source_db))
        .expect("persist source");

    let target_store = RunStore::open(&target_db).expect("target store");
    target_store
        .persist_report(&fixture_report("strict-seg-1", &target_db))
        .expect("persist target");

    // Introduce a child-row payload conflict without changing the parent run row.
    let conn = Connection::open(target_db.display().to_string()).expect("conn");
    conn.execute_with_params(
        "UPDATE segments SET text = ?1 WHERE run_id = ?2 AND idx = ?3",
        &[
            SqliteValue::Text("mutated segment text".to_owned().into()),
            SqliteValue::Text("strict-seg-1".to_owned().into()),
            SqliteValue::Integer(0),
        ],
    )
    .expect("mutate target segment");

    sync::export(&source_db, &export_dir, &state_root).expect("export");
    sync::import(
        &target_db,
        &export_dir,
        &state_root,
        ConflictPolicy::OverwriteStrict,
    )
    .expect("strict overwrite import should reconcile child conflict");

    let details = target_store
        .load_run_details("strict-seg-1")
        .expect("load")
        .expect("exists");
    assert_eq!(
        details.segments[0].text, "integration test",
        "strict overwrite should restore source segment payload"
    );
}

#[test]
fn sync_reject_policy_fails_on_conflict() {
    let dir = tempdir().expect("tempdir");
    let source_db = dir.path().join("source.sqlite3");
    let target_db = dir.path().join("target.sqlite3");
    let export_dir = dir.path().join("export");
    let state_root = dir.path().join("state");

    // Same run in both databases
    let store = RunStore::open(&source_db).expect("source store");
    store
        .persist_report(&fixture_report("dup-1", &source_db))
        .expect("persist source");

    let target_store = RunStore::open(&target_db).expect("target store");
    let mut alt_report = fixture_report("dup-1", &target_db);
    alt_report.result.transcript = "different".to_owned();
    target_store
        .persist_report(&alt_report)
        .expect("persist target");

    sync::export(&source_db, &export_dir, &state_root).expect("export");

    let result = sync::import(&target_db, &export_dir, &state_root, ConflictPolicy::Reject);
    assert!(result.is_err(), "reject policy should fail on conflict");
}

// ---------------------------------------------------------------------------
// Storage: list_recent_runs with limit, load_latest_run_details
// ---------------------------------------------------------------------------

#[test]
fn list_recent_runs_respects_limit() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("storage.sqlite3");
    let store = RunStore::open(&db_path).expect("store");

    for i in 0..10 {
        store
            .persist_report(&fixture_report(&format!("limit-{i}"), &db_path))
            .expect("persist");
    }

    let all = store.list_recent_runs(100).expect("list all");
    assert_eq!(all.len(), 10);

    let limited = store.list_recent_runs(3).expect("list limited");
    assert_eq!(limited.len(), 3);
}

#[test]
fn load_latest_run_details_returns_most_recent() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("storage.sqlite3");
    let store = RunStore::open(&db_path).expect("store");

    let mut report1 = fixture_report("first", &db_path);
    report1.started_at_rfc3339 = "2026-02-20T00:00:00Z".to_owned();
    store.persist_report(&report1).expect("persist 1");

    let mut report2 = fixture_report("second", &db_path);
    report2.started_at_rfc3339 = "2026-02-22T00:00:00Z".to_owned();
    store.persist_report(&report2).expect("persist 2");

    let latest = store
        .load_latest_run_details()
        .expect("load latest")
        .expect("should exist");
    assert_eq!(latest.run_id, "second");
}

// ---------------------------------------------------------------------------
// Sync: idempotent re-import
// ---------------------------------------------------------------------------

#[test]
fn sync_double_import_is_idempotent() {
    let dir = tempdir().expect("tempdir");
    let source_db = dir.path().join("source.sqlite3");
    let target_db = dir.path().join("target.sqlite3");
    let export_dir = dir.path().join("export");
    let state_root = dir.path().join("state");

    let store = RunStore::open(&source_db).expect("store");
    store
        .persist_report(&fixture_report("idem-1", &source_db))
        .expect("persist");

    sync::export(&source_db, &export_dir, &state_root).expect("export");

    // First import
    let result1 = sync::import(&target_db, &export_dir, &state_root, ConflictPolicy::Reject)
        .expect("import 1");
    assert_eq!(result1.runs_imported, 1);

    // Second import with overwrite — same data, should succeed
    let result2 = sync::import(
        &target_db,
        &export_dir,
        &state_root,
        ConflictPolicy::Overwrite,
    )
    .expect("import 2");
    assert_eq!(result2.runs_imported, 1);

    // Verify only 1 run in target
    let target_store = RunStore::open(&target_db).expect("target store");
    let runs = target_store.list_recent_runs(100).expect("list");
    assert_eq!(runs.len(), 1);
}

// ---------------------------------------------------------------------------
// Storage: report with evidence and warnings round-trip
// ---------------------------------------------------------------------------

#[test]
fn run_report_with_evidence_and_warnings_round_trips() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("storage.sqlite3");
    let store = RunStore::open(&db_path).expect("store");

    let mut report = fixture_report("evidence-1", &db_path);
    report.evidence = vec![
        json!({"type": "decision", "action": "try_whisper_cpp"}),
        json!({"type": "calibration", "score": 0.85}),
    ];
    report.warnings = vec![
        "fallback: deterministic route used".to_owned(),
        "divergence: replay drift detected".to_owned(),
    ];
    store.persist_report(&report).expect("persist");

    let details = store
        .load_run_details("evidence-1")
        .expect("load")
        .expect("exists");
    assert_eq!(details.run_id, "evidence-1");
    assert_eq!(details.segments.len(), 2);
    assert_eq!(details.events.len(), 2);
}

// ---------------------------------------------------------------------------
// Robot: health subcommand
// ---------------------------------------------------------------------------

#[test]
fn robot_health_args_parse_correctly() {
    use clap::Parser;
    let cli = Cli::parse_from([
        "franken_whisper",
        "robot",
        "health",
        "--db",
        "/tmp/health_test.sqlite3",
    ]);
    let command = cli.command;
    assert!(
        matches!(
            &command,
            Command::Robot {
                command: franken_whisper::cli::RobotCommand::Health(_)
            }
        ),
        "expected Robot Health"
    );
    let Command::Robot {
        command: franken_whisper::cli::RobotCommand::Health(args),
    } = command
    else {
        return;
    };
    assert_eq!(
        args.db,
        std::path::PathBuf::from("/tmp/health_test.sqlite3")
    );
}

#[test]
fn robot_health_default_db_path() {
    use clap::Parser;
    let cli = Cli::parse_from(["franken_whisper", "robot", "health"]);
    let command = cli.command;
    assert!(
        matches!(
            &command,
            Command::Robot {
                command: franken_whisper::cli::RobotCommand::Health(_)
            }
        ),
        "expected Robot Health"
    );
    let Command::Robot {
        command: franken_whisper::cli::RobotCommand::Health(args),
    } = command
    else {
        return;
    };
    assert_eq!(
        args.db,
        std::path::PathBuf::from(".franken_whisper/storage.sqlite3")
    );
}

#[test]
fn robot_health_produces_valid_ndjson_event() {
    use franken_whisper::robot::{
        HEALTH_REPORT_REQUIRED_FIELDS, build_health_report, health_report_value,
    };

    let report = build_health_report(std::path::Path::new("/tmp/health_integration_test.sqlite3"));
    let value = health_report_value(&report);

    // Verify all required fields are present.
    for field in HEALTH_REPORT_REQUIRED_FIELDS {
        assert!(
            value.get(field).is_some(),
            "health report missing required field `{field}`"
        );
    }

    // Verify event type.
    assert_eq!(value["event"], "health.report");

    // Verify overall_status is one of the valid values.
    let status = value["overall_status"].as_str().unwrap();
    assert!(
        ["ok", "degraded", "unavailable"].contains(&status),
        "unexpected overall_status: {status}"
    );

    // Verify backends is an array.
    assert!(value["backends"].is_array(), "backends should be an array");

    // Verify the output serializes to valid NDJSON.
    let serialized = serde_json::to_string(&value).expect("serialize");
    let _roundtrip: serde_json::Value = serde_json::from_str(&serialized).expect("roundtrip parse");
}

// ---------------------------------------------------------------------------
// Robot: backends subcommand (bd-38s)
// ---------------------------------------------------------------------------

#[test]
fn robot_backends_args_parse_correctly() {
    use clap::Parser;
    let cli = Cli::parse_from(["franken_whisper", "robot", "backends"]);
    let command = cli.command;
    assert!(
        matches!(
            &command,
            Command::Robot {
                command: franken_whisper::cli::RobotCommand::Backends
            }
        ),
        "expected Robot Backends"
    );
}

#[test]
fn robot_backends_report_contains_all_backend_kinds() {
    use franken_whisper::robot::build_backends_report;

    let report = build_backends_report();
    let names: Vec<&str> = report.backends.iter().map(|b| b.name.as_str()).collect();

    assert!(
        names.contains(&"whisper.cpp"),
        "missing whisper.cpp in backends report"
    );
    assert!(
        names.contains(&"insanely-fast-whisper"),
        "missing insanely-fast-whisper in backends report"
    );
    assert!(
        names.contains(&"whisper-diarization"),
        "missing whisper-diarization in backends report"
    );
}

#[test]
fn robot_backends_discovery_event_has_required_fields() {
    use franken_whisper::robot::{
        BACKENDS_DISCOVERY_REQUIRED_FIELDS, backends_discovery_value, build_backends_report,
    };

    let report = build_backends_report();
    let value = backends_discovery_value(&report);

    for field in BACKENDS_DISCOVERY_REQUIRED_FIELDS {
        assert!(
            value.get(field).is_some(),
            "backends discovery missing required field `{field}`"
        );
    }

    assert_eq!(value["event"], "backends.discovery");
    assert!(value["backends"].is_array(), "backends should be an array");

    // Each backend entry should have name, kind, available, and capabilities.
    for entry in value["backends"].as_array().unwrap() {
        assert!(entry.get("name").is_some(), "backend entry missing `name`");
        assert!(entry.get("kind").is_some(), "backend entry missing `kind`");
        assert!(
            entry.get("available").is_some(),
            "backend entry missing `available`"
        );
        assert!(
            entry.get("capabilities").is_some(),
            "backend entry missing `capabilities`"
        );
    }
}

#[test]
fn robot_backends_discovery_serializes_to_valid_ndjson() {
    use franken_whisper::robot::{backends_discovery_value, build_backends_report};

    let report = build_backends_report();
    let value = backends_discovery_value(&report);
    let serialized = serde_json::to_string(&value).expect("serialize backends discovery");

    // Must be valid JSON (single line = valid NDJSON entry).
    let roundtrip: serde_json::Value = serde_json::from_str(&serialized).expect("roundtrip parse");
    assert_eq!(roundtrip["event"], "backends.discovery");

    // Must not contain embedded newlines (valid NDJSON = single line).
    assert!(
        !serialized.contains('\n'),
        "NDJSON must be single-line, but got newlines"
    );
}

// ---------------------------------------------------------------------------
// Robot: schema subcommand (bd-38s)
// ---------------------------------------------------------------------------

#[test]
fn robot_schema_args_parse_correctly() {
    use clap::Parser;
    let cli = Cli::parse_from(["franken_whisper", "robot", "schema"]);
    let command = cli.command;
    assert!(
        matches!(
            &command,
            Command::Robot {
                command: franken_whisper::cli::RobotCommand::Schema
            }
        ),
        "expected Robot Schema"
    );
}

#[test]
fn robot_schema_value_contains_version_and_events() {
    use franken_whisper::robot::robot_schema_value;

    let schema = robot_schema_value();

    assert!(schema.get("version").is_some(), "schema missing `version`");
    assert!(
        schema.get("schema_version").is_some(),
        "schema missing `schema_version`"
    );
    assert!(schema.get("events").is_some(), "schema missing `events`");
    assert_eq!(
        schema["line_oriented"], "ndjson",
        "schema should declare ndjson line-oriented format"
    );
}

#[test]
fn robot_schema_value_documents_all_core_event_types() {
    use franken_whisper::robot::robot_schema_value;

    let schema = robot_schema_value();
    let events = schema["events"]
        .as_object()
        .expect("events should be an object");

    let expected_events = [
        "run_start",
        "stage",
        "run_complete",
        "run_error",
        "backends.discovery",
        "health.report",
    ];

    for event_name in expected_events {
        assert!(
            events.contains_key(event_name),
            "schema missing event type `{event_name}`"
        );
    }
}

#[test]
fn robot_schema_event_entries_have_required_and_example() {
    use franken_whisper::robot::robot_schema_value;

    let schema = robot_schema_value();
    let events = schema["events"]
        .as_object()
        .expect("events should be an object");

    for (name, entry) in events {
        assert!(
            entry.get("required").is_some(),
            "event `{name}` missing `required` field"
        );
        assert!(
            entry.get("example").is_some(),
            "event `{name}` missing `example` field"
        );
    }
}

// ---------------------------------------------------------------------------
// Robot: routing-history with empty DB (bd-38s)
// ---------------------------------------------------------------------------

#[test]
fn robot_routing_history_empty_db_emits_terminal_count() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("empty_routing.sqlite3");
    let store = RunStore::open(&db_path).expect("store open");

    // Query with no runs — should return empty.
    let runs = store.list_recent_runs(10).expect("list runs");
    assert!(runs.is_empty(), "fresh DB should have no runs");

    let output = run_agent_command(
        env!("CARGO_BIN_EXE_fw"),
        &[
            "robot",
            "routing-history",
            "--db",
            db_path.to_str().expect("UTF-8 database path"),
        ],
    );
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 routing history");
    assert_eq!(stdout.lines().count(), 1);
    let terminal: serde_json::Value = serde_json::from_str(stdout.trim()).expect("terminal JSON");
    assert_eq!(terminal["event"], "routing_history.complete");
    assert_eq!(terminal["records"], 0);
}

#[test]
fn robot_routing_history_filters_by_run_id() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("filter_routing.sqlite3");
    let store = RunStore::open(&db_path).expect("store open");

    // Insert two reports with different IDs.
    let report_a = fixture_report("routing-filter-a", &db_path);
    let report_b = fixture_report("routing-filter-b", &db_path);
    store.persist_report(&report_a).expect("persist a");
    store.persist_report(&report_b).expect("persist b");

    // Filtering by specific run_id should return only that run.
    let details = store
        .load_run_details("routing-filter-a")
        .expect("load details");
    assert!(details.is_some(), "should find run routing-filter-a");
    assert_eq!(details.unwrap().run_id, "routing-filter-a");

    // Non-existent run_id should return None.
    let missing = store
        .load_run_details("nonexistent-run-xyz")
        .expect("load missing");
    assert!(missing.is_none(), "non-existent run_id should return None");
}

// ---------------------------------------------------------------------------
// Speculative CLI integration: end-to-end exercise of the dispatch path that
// routes `--speculative` requests through `SpeculativeStreamingPipeline` in
// `execute_backend_speculative()`. The bridged whisper.cpp invocation is
// stubbed to return canned segments so the test stays hermetic and fast.
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[test]
fn speculative_cli_dispatch_emits_partial_confirm_and_stats_events() {
    use std::fs;

    // Skip if ffmpeg/ffprobe aren't available — the speculation pipeline calls
    // `probe_duration_seconds_with_timeout` which shells out to ffprobe, and the
    // normalize stage uses ffmpeg as a fallback (even though our input is
    // already 16 kHz mono and should bypass it).
    if !ffmpeg_available() {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    fs::create_dir_all(&state_root).expect("state root");

    // Pre-normalized 16 kHz mono WAV so the Normalize stage detects passthrough.
    let input_wav = dir.path().join("speculative_input.wav");
    generate_voiced_wav(&input_wav);

    // Stub whisper.cpp: writes a canned JSON-encoded transcript for each invocation.
    // The speculative pipeline calls this twice per window (fast lane, then quality
    // lane); both invocations write to the work directory and the bridge reads the
    // most recent one for each lane.
    let bin_dir = dir.path().join("bin");
    std::fs::create_dir_all(&bin_dir).expect("bin dir");
    let stub_bin = write_whisper_cpp_stub_binary(&bin_dir);

    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args([
            "robot",
            "run",
            "--input",
            input_wav.to_str().expect("utf-8 path"),
            "--backend",
            "whisper-cpp",
            "--no-diarize",
            "--no-persist",
            // Single window so the stub only fires twice (fast + quality).
            "--speculative",
            "--fast-model",
            "tiny",
            "--quality-model",
            "large",
            "--speculative-window-ms",
            "10000",
            "--speculative-overlap-ms",
            "0",
        ])
        .env("FRANKEN_WHISPER_STATE_DIR", &state_root)
        .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub_bin)
        .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
        .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
        .output()
        .expect("robot transcribe should execute");

    let stdout = String::from_utf8(output.stdout).expect("stdout utf-8");
    let stderr = String::from_utf8(output.stderr).expect("stderr utf-8");
    assert!(
        output.status.success(),
        "speculative dispatch should succeed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    let events = robot_events(&stdout);
    assert!(
        events.len() >= 5,
        "expected run_start + several stage lines + run_complete, got {} events",
        events.len()
    );

    // run_start MUST be first; run_complete MUST be last.
    assert_eq!(events.first().expect("first")["event"], "run_start");
    let last = events.last().expect("last");
    assert_eq!(
        last["event"], "run_complete",
        "speculative pipeline should land on run_complete (got {last:?})"
    );

    // The speculative backend stage MUST advertise execution_mode=speculative_streaming
    // and report the sticky resolved backend (so callers don't see "auto" leaking
    // through when the actual engine choice has been fixed for the run).
    let backend_ok = events
        .iter()
        .find(|event| event["event"] == "stage" && event["code"] == "backend.ok")
        .expect("backend.ok must be emitted");
    assert_eq!(
        backend_ok["payload"]["execution_mode"], "speculative_streaming",
        "backend.ok must mark execution_mode=speculative_streaming when --speculative was set"
    );
    assert_eq!(
        backend_ok["payload"]["backend"], "whisper_cpp",
        "backend.ok must report the resolved sticky backend (whisper_cpp), not e.g. \"auto\""
    );
    // bd-spec-cli.replay: ReplayEnvelope-feeding fields must be present so the
    // run-wide ReplayEnvelope is fully populated even for speculative runs.
    assert!(
        backend_ok["payload"]["backend_identity"].is_string(),
        "backend.ok must carry a string backend_identity for the ReplayEnvelope"
    );
    let backend_start = events
        .iter()
        .find(|event| event["event"] == "stage" && event["code"] == "backend.start")
        .expect("backend.start must be emitted");
    assert_eq!(
        backend_start["payload"]["resolved_backend"], "whisper_cpp",
        "backend.start must announce the sticky-resolved backend kind"
    );

    // The speculation pipeline MUST emit at least one transcript.partial event
    // (the fast-lane result) and at least one terminal confirmation or correction
    // (transcript.confirm OR transcript.correct, depending on drift). With the
    // whisper.cpp stub returning identical text for both lanes, drift is zero and
    // we expect a confirm.
    let partial_count = events
        .iter()
        .filter(|event| event["code"] == "transcript.partial")
        .count();
    assert!(
        partial_count >= 1,
        "expected at least one transcript.partial, got 0 (events: {})",
        events
            .iter()
            .map(|event| event["code"].as_str().unwrap_or("?"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let resolved_count = events
        .iter()
        .filter(|event| {
            event["code"] == "transcript.confirm" || event["code"] == "transcript.correct"
        })
        .count();
    assert!(
        resolved_count >= 1,
        "expected at least one transcript.confirm or transcript.correct, got 0"
    );

    // The aggregate speculation_stats event MUST be emitted at the end of the
    // speculative backend phase with the contract-required field set.
    let stats = events
        .iter()
        .find(|event| event["code"] == "transcript.speculation_stats")
        .expect("speculation_stats must be emitted at end of speculative backend phase");
    let stats_payload = &stats["payload"];
    for field in [
        "windows_processed",
        "corrections_emitted",
        "confirmations_emitted",
        "correction_rate",
        "current_window_size_ms",
        "mean_drift_wer",
    ] {
        assert!(
            stats_payload.get(field).is_some(),
            "speculation_stats payload missing required field `{field}`"
        );
    }
    assert_eq!(
        stats_payload["windows_processed"], 1,
        "single-window run should report exactly one window processed"
    );

    // The final transcript must reflect the merged segments from the
    // speculation pipeline (the stub emits "stub transcript").
    assert_eq!(
        last["transcript"], "stub transcript",
        "merged transcript should equal the stub's canned text"
    );
}

/// The default run-history database follows `FRANKEN_WHISPER_STATE_DIR`
/// (as the pipeline's work dirs already did), and `FRANKEN_WHISPER_DB`
/// overrides it for every command — so a service with a state dir never
/// writes its history into whatever directory it was started from.
#[cfg(unix)]
#[test]
fn default_history_db_follows_state_dir_and_db_env() {
    use std::fs;

    if !ffmpeg_available() {
        return;
    }
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let workdir = dir.path().join("cwd");
    fs::create_dir_all(&workdir).expect("cwd");
    let input_wav = dir.path().join("history_input.wav");
    generate_voiced_wav(&input_wav);
    let bin_dir = dir.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    let stub_bin = write_whisper_cpp_stub_binary(&bin_dir);

    let fw = || {
        let mut command = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"));
        command
            .current_dir(&workdir)
            .env_remove("FRANKEN_WHISPER_DB")
            .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub_bin)
            .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
            .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0");
        command
    };

    // Persisted run with no --db: the store lands under the state dir.
    let output = fw()
        .args([
            "robot",
            "run",
            "--input",
            input_wav.to_str().expect("utf-8 path"),
            "--backend",
            "whisper-cpp",
            "--no-diarize",
        ])
        .env("FRANKEN_WHISPER_STATE_DIR", &state_root)
        .output()
        .expect("robot run");
    assert!(
        output.status.success(),
        "persisted run should succeed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(state_root.join("storage.sqlite3").exists());
    assert!(
        !workdir.join(".franken_whisper/storage.sqlite3").exists(),
        "history must not be written relative to the working directory"
    );

    let list_runs = |command: &mut ProcessCommand| -> Vec<serde_json::Value> {
        let output = command
            .args(["runs", "--format", "json"])
            .output()
            .expect("fw runs");
        assert!(output.status.success());
        serde_json::from_slice(&output.stdout).expect("runs json")
    };
    let mut via_state_dir = fw();
    via_state_dir.env("FRANKEN_WHISPER_STATE_DIR", &state_root);
    assert_eq!(list_runs(&mut via_state_dir).len(), 1);

    // FRANKEN_WHISPER_DB wins over a different state dir.
    let mut via_db_env = fw();
    via_db_env
        .env("FRANKEN_WHISPER_STATE_DIR", dir.path().join("elsewhere"))
        .env("FRANKEN_WHISPER_DB", state_root.join("storage.sqlite3"));
    assert_eq!(list_runs(&mut via_db_env).len(), 1);
}

/// bd-r4dy: backends only see a window's audio slice, so their timestamps are
/// slice-relative. A multi-window speculative run must localize every window's
/// segments to absolute time, stream partials before the backend stage
/// completes, and report what actually served the lanes.
#[cfg(unix)]
#[test]
fn speculative_cli_multi_window_run_localizes_segments_and_streams_partials_first() {
    use std::fs;

    if !ffmpeg_available() {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    fs::create_dir_all(&state_root).expect("state root");
    let input_wav = dir.path().join("speculative_multi_window.wav");
    let status = ProcessCommand::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=3.5",
            "-ac",
            "1",
            "-ar",
            "16000",
        ])
        .arg(&input_wav)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "ffmpeg should synthesize a 3.5 s wav");

    let bin_dir = dir.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    // Every invocation reports one segment at slice-relative [0.0, 0.5].
    let stub_bin = write_whisper_cpp_stub_binary(&bin_dir);
    let stub_log = dir.path().join("stub_invocations.log");

    let run = |extra: &[&str]| -> Vec<serde_json::Value> {
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
            .args([
                "robot",
                "run",
                "--input",
                input_wav.to_str().expect("utf-8 path"),
                "--backend",
                "whisper-cpp",
                "--no-diarize",
                "--no-persist",
                "--speculative",
                "--fast-model",
                "tiny",
                "--quality-model",
                "large",
                "--speculative-window-ms",
                "1000",
                "--speculative-overlap-ms",
                "0",
                "--no-adaptive",
            ])
            .args(extra)
            .env("FRANKEN_WHISPER_STATE_DIR", &state_root)
            .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub_bin)
            .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
            .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
            .env("FW_TEST_STUB_LOG", &stub_log)
            .output()
            .expect("robot run should execute");
        assert!(
            output.status.success(),
            "speculative run should succeed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        ndjson_lines(&output)
    };
    let events = run(&[]);

    // The lanes run concurrently and the bridge writes a fixed-name JSON into
    // its work dir: each lane must own a distinct dir, or one lane can read
    // the other's half-written output (seen as `EOF while parsing` under load).
    let invocations = fs::read_to_string(&stub_log).expect("stub invocation log");
    let lane_dirs = |model: &str| -> std::collections::BTreeSet<PathBuf> {
        invocations
            .lines()
            .filter_map(|line| line.split_once('\t'))
            .filter(|(logged_model, _)| *logged_model == model)
            .map(|(_, prefix)| {
                std::path::Path::new(prefix)
                    .parent()
                    .expect("prefix has a parent dir")
                    .to_path_buf()
            })
            .collect()
    };
    let (fast_dirs, quality_dirs) = (lane_dirs("tiny"), lane_dirs("large"));
    assert_eq!(fast_dirs.len(), 1, "fast lane work dirs: {invocations}");
    assert_eq!(
        quality_dirs.len(),
        1,
        "quality lane work dirs: {invocations}"
    );
    assert!(
        fast_dirs.is_disjoint(&quality_dirs),
        "concurrent lanes must not share a work dir: {invocations}"
    );

    let position = |code: &str| {
        events
            .iter()
            .position(|event| event["code"] == code)
            .unwrap_or_else(|| panic!("missing {code} event"))
    };
    assert!(
        position("transcript.partial") < position("backend.ok"),
        "speculative partials must stream before the backend stage completes"
    );

    let backend_ok = &events[position("backend.ok")]["payload"];
    assert_eq!(backend_ok["windows_processed"], 3);
    assert_eq!(backend_ok["implementation"], "bridge");
    assert_eq!(backend_ok["fast_lane_implementation"], "bridge");
    assert_eq!(backend_ok["quality_lane_implementation"], "bridge");
    assert_eq!(backend_ok["lane_concurrency"], "concurrent");

    let last = events.last().expect("run_complete");
    assert_eq!(last["event"], "run_complete");
    let starts: Vec<f64> = last["segments"]
        .as_array()
        .expect("segments array")
        .iter()
        .map(|segment| segment["start_sec"].as_f64().expect("timed segment"))
        .collect();
    assert_eq!(
        starts,
        [0.0, 1.0, 2.0],
        "each window's slice-relative segment must be shifted to its window start"
    );

    // bd-a4vk: the lanes need times to join windows, so `--no-timestamps`
    // hides them from the live events and the result instead of doing without.
    let untimed = run(&["--no-timestamps", "--always-correct"]);
    let untimed_last = untimed.last().expect("run_complete");
    assert_eq!(untimed_last["transcript"], last["transcript"]);
    let mut checked = 0;
    for event in &untimed {
        let segments = match event["code"].as_str() {
            Some("transcript.partial") => std::slice::from_ref(&event["payload"]),
            Some("transcript.correct") => event["payload"]["segments"].as_array().unwrap(),
            _ if event["event"] == "run_complete" => event["segments"].as_array().unwrap(),
            _ => continue,
        };
        for segment in segments {
            assert_eq!(segment.get("start_sec"), Some(&serde_json::Value::Null));
            assert_eq!(segment.get("end_sec"), Some(&serde_json::Value::Null));
            checked += 1;
        }
    }
    assert_eq!(checked, 9, "3 previews, 3 corrections, 3 final segments");
}

#[cfg(unix)]
#[test]
fn speculative_failure_recovers_only_reviewed_windows_on_every_cli_surface() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("recording.wav");
    generate_voiced_wav_without_ffmpeg(&input, 3_000);
    let stub = write_whisper_cpp_stub_binary(&dir.path().join("bin"));
    std::fs::write(
        dir.path().join("recording.txt"),
        "previous complete transcript",
    )
    .unwrap();
    let output_dir = dir.path().canonicalize().unwrap();
    let partials = || {
        std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .contains(".partial.")
            })
            .collect::<Vec<_>>()
    };
    let schema = robot_event_schema_fixture();
    let mut original_code = None;
    for surface in ["first-window", "no-exports", "json", "robot", "human"] {
        let sentinel = dir.path().join(surface);
        if surface == "first-window" {
            std::fs::write(&sentinel, b"fail immediately").unwrap();
        }
        let mut args = match surface {
            "robot" => vec!["robot", "run"],
            "human" => vec!["transcribe"],
            _ => vec!["transcribe", "--json"],
        };
        args.extend([
            "--input",
            input.to_str().unwrap(),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--speculative",
            "--fast-model",
            "tiny",
            "--quality-model",
            "large",
            "--speculative-window-ms",
            "1000",
            "--speculative-overlap-ms",
            "0",
            "--offset-ms",
            "250",
            "--no-adaptive",
            "--always-correct",
        ]);
        if surface != "no-exports" {
            args.extend([
                "--output-md",
                "--output-txt",
                "--output-vtt",
                "--output-srt",
                "--output-csv",
                "--output-json-full",
                "--output-lrc",
            ]);
        }
        let previous_partials = partials().len();
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
            .args(&args)
            .arg("--no-diarize")
            .current_dir(dir.path())
            .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub)
            .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
            .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
            .env("FRANKEN_WHISPER_STATE_DIR", dir.path().join("state"))
            .env("FW_TEST_STUB_QUALITY_MODEL", "large")
            .env("FW_TEST_STUB_QUALITY_SENTINEL", &sentinel)
            .output()
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join("recording.txt")).unwrap(),
            "previous complete transcript"
        );
        let created = partials().len() - previous_partials;
        assert_eq!(
            created,
            if matches!(surface, "first-window" | "no-exports") {
                0
            } else {
                7
            }
        );
        assert_eq!(output.status.code(), Some(1), "surface {surface}");
        if surface == "human" {
            let stdout = String::from_utf8(output.stdout).unwrap();
            assert!(
                stdout.contains("Partial transcript") && stdout.contains("reviewed words"),
                "{stdout}"
            );
            assert!(!stdout.contains("fast preview"));
            assert_eq!(stdout.matches("Incomplete artifact: ").count(), 7);
            continue;
        }
        let events = ndjson_lines(&output);
        let terminal = events.last().unwrap();
        assert_eq!(terminal["event"], "run_error", "{events:?}");
        if surface == "first-window" {
            assert!(terminal.get("recovery").is_none(), "{terminal}");
            assert!(terminal["code"].as_str().is_some());
            original_code = terminal["code"].as_str().map(str::to_owned);
            continue;
        }
        assert_eq!(terminal["code"].as_str(), original_code.as_deref());
        assert!(
            schema_violation(&schema, &schema, terminal, "$").is_none(),
            "{terminal}"
        );
        let recovery = &terminal["recovery"];
        if surface == "no-exports" {
            assert!(terminal.get("recovery_artifacts").is_none());
        } else {
            let report = &terminal["recovery_artifacts"];
            assert!(report["warnings"].as_array().unwrap().is_empty());
            let run_id = recovery["run_id"].as_str().unwrap();
            let paths = report["artifact_paths"].as_array().unwrap();
            assert_eq!(paths.len(), 7);
            for extension in ["md", "txt", "vtt", "srt", "csv", "json_full", "lrc"] {
                let path = output_dir.join(format!("recording.{run_id}.partial.{extension}"));
                assert!(paths.iter().any(|entry| entry.as_str() == path.to_str()));
                let text = std::fs::read_to_string(&path).unwrap();
                assert!(text.contains("reviewed words") && !text.contains("fast preview"));
                match extension {
                    "md" => assert!(text.contains("> Incomplete: ")),
                    "srt" => assert!(text.contains("00:00:00,250 --> 00:00:00,750")),
                    "vtt" => assert!(text.contains("00:00:00.250 --> 00:00:00.750")),
                    "lrc" => assert!(text.contains("[00:00.25]")),
                    "csv" => assert!(text.contains("0.25,0.75,")),
                    "json_full" => assert_eq!(
                        &serde_json::from_str::<serde_json::Value>(&text).unwrap(),
                        recovery
                    ),
                    _ => {}
                }
            }
        }
        assert_eq!(recovery["status"], "incomplete");
        assert_eq!(recovery["failed_stage"], "backend");
        assert_eq!(recovery["completed_stage"], "speculative_quality_windows");
        assert_eq!(recovery["transcript"], "reviewed words");
        assert_eq!(recovery["segments"].as_array().unwrap().len(), 1);
        let segment = &recovery["segments"][0];
        assert_eq!(segment["start_sec"], 0.25);
        assert_eq!(segment["end_sec"], 0.75);
        assert_eq!(segment["text"], "reviewed words");
    }
}

#[cfg(unix)]
#[test]
fn speculative_cli_applies_source_window_once_and_preserves_quality_language() {
    let dir = tempdir().expect("tempdir");
    let input_wav = dir.path().join("window_source.wav");
    let source_samples: Vec<i16> = (0..68_000).map(|index| (index % 30_000) as i16).collect();
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&input_wav, spec).expect("create source WAV");
    for sample in &source_samples {
        writer.write_sample(*sample).expect("write source sample");
    }
    writer.finalize().expect("finish source WAV");
    let stub = write_whisper_cpp_stub_binary(&dir.path().join("bin"));

    for (case, offset_ms, duration_ms, overlap_ms, expected_ranges, quality_language) in [
        (
            "bounded",
            750,
            2500,
            0,
            vec![(750_u64, 1750_u64), (1750, 3250)],
            "\"es\"",
        ),
        (
            "overlapping",
            750,
            2500,
            200,
            vec![(750, 1750), (1550, 3250)],
            "\"es\"",
        ),
        (
            "remaining",
            750,
            0,
            0,
            vec![(750, 1750), (1750, 2750), (2750, 4250)],
            "null",
        ),
        ("past_eof", u64::MAX, u64::MAX, 0, Vec::new(), "\"es\""),
    ] {
        let captured = dir.path().join(case);
        std::fs::create_dir_all(&captured).expect("capture directory");
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
            .args([
                "robot",
                "run",
                "--backend",
                "whisper-cpp",
                "--no-diarize",
                "--no-persist",
                "--speculative",
                "--fast-model",
                "tiny",
                "--quality-model",
                "large",
                "--speculative-window-ms",
                "1000",
                "--no-adaptive",
                "--always-correct",
            ])
            .arg("--speculative-overlap-ms")
            .arg(overlap_ms.to_string())
            .arg("--input")
            .arg(&input_wav)
            .arg("--offset-ms")
            .arg(offset_ms.to_string())
            .arg("--duration-ms")
            .arg(duration_ms.to_string())
            .env("FRANKEN_WHISPER_STATE_DIR", dir.path().join("state"))
            .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub)
            .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
            .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
            .env("FRANKEN_WHISPER_WAV_PASSTHROUGH", "1")
            .env("FRANKEN_WHISPER_FORCE_FFMPEG_NORMALIZE", "0")
            .env("FW_TEST_STUB_AUDIO_DIR", &captured)
            .env("FW_TEST_STUB_LANGUAGE_JSON", "\"en\"")
            .env("FW_TEST_STUB_QUALITY_MODEL", "large")
            .env("FW_TEST_STUB_QUALITY_LANGUAGE_JSON", quality_language)
            .output()
            .expect("run speculative source window");
        let stdout = String::from_utf8(output.stdout).expect("stdout UTF-8");
        let stderr = String::from_utf8(output.stderr).expect("stderr UTF-8");
        assert!(
            output.status.success(),
            "{case}: speculative run failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        let events: Vec<serde_json::Value> = stdout
            .lines()
            .map(|line| serde_json::from_str(line).expect("robot line must be JSON"))
            .collect();
        let complete = events.last().expect("terminal event");
        assert_eq!(complete["event"], "run_complete", "{case}: {stdout}");
        let expected_starts: Vec<f64> = expected_ranges
            .iter()
            .map(|(start, _)| *start as f64 / 1000.0)
            .collect();
        let final_starts: Vec<f64> = complete["segments"]
            .as_array()
            .expect("final segments")
            .iter()
            .map(|segment| segment["start_sec"].as_f64().expect("source timestamp"))
            .collect();
        let partial_starts: Vec<f64> = events
            .iter()
            .filter(|event| event["code"] == "transcript.partial")
            .map(|event| {
                event["payload"]["start_sec"]
                    .as_f64()
                    .expect("partial time")
            })
            .collect();
        let corrected_starts: Vec<f64> = events
            .iter()
            .filter(|event| event["code"] == "transcript.correct")
            .flat_map(|event| event["payload"]["segments"].as_array().expect("correction"))
            .map(|segment| segment["start_sec"].as_f64().expect("correction time"))
            .collect();
        assert_eq!(final_starts, expected_starts, "{case}: final source times");
        assert_eq!(
            partial_starts, expected_starts,
            "{case}: partial source times"
        );
        assert_eq!(
            corrected_starts, expected_starts,
            "{case}: correction source times"
        );
        let backend_ok = events
            .iter()
            .find(|event| event["code"] == "backend.ok")
            .expect("backend.ok");
        assert_eq!(
            backend_ok["payload"]["windows_processed"].as_u64(),
            Some(expected_ranges.len() as u64),
            "{case}: only selected windows run"
        );
        if expected_ranges.is_empty() || quality_language == "null" {
            assert!(complete["language"].is_null(), "{case}: unknown language");
        } else {
            assert_eq!(complete["language"], "es", "quality language must win");
        }
        assert!(
            complete["warnings"]
                .as_array()
                .expect("warnings")
                .iter()
                .all(|warning| !warning
                    .as_str()
                    .unwrap_or("")
                    .contains("full input was transcribed")),
            "{case}: window must not be ignored"
        );
        assert_eq!(
            std::fs::read_dir(&captured)
                .expect("captured slices")
                .count(),
            expected_ranges.len() * 2,
            "{case}: exactly one captured slice per lane and window"
        );
        for (start, end) in &expected_ranges {
            for model in ["tiny", "large"] {
                let path = captured.join(format!("{model}-slice_{start}_{end}.wav"));
                let mut reader = hound::WavReader::open(&path).expect("captured WAV");
                assert_eq!(reader.spec(), spec, "{case}: {}", path.display());
                let actual = reader
                    .samples::<i16>()
                    .collect::<Result<Vec<_>, _>>()
                    .expect("captured samples");
                assert_eq!(
                    actual,
                    source_samples[*start as usize * 16..*end as usize * 16],
                    "{case}: both lanes must receive the exact selected source samples"
                );
            }
        }
    }
}

/// File previews share the run's stage ordering and remain provisional until
/// the final result. This helper checks the wire contract, not inference speed.
#[cfg(unix)]
fn successful_backend_previews(events: &[serde_json::Value]) -> Vec<&serde_json::Value> {
    assert_eq!(events.first().expect("run_start")["event"], "run_start");
    assert_eq!(
        events.last().expect("run_complete")["event"],
        "run_complete"
    );
    let stages: Vec<_> = events
        .iter()
        .filter(|event| event["event"] == "stage")
        .collect();
    let mut previous_seq = 0;
    for event in &stages {
        let seq = event["seq"].as_u64().expect("stage sequence");
        assert!(seq > previous_seq, "stage sequence must strictly increase");
        previous_seq = seq;
    }
    let start_seq = stages
        .iter()
        .find(|event| event["code"] == "backend.start")
        .expect("backend.start")["seq"]
        .as_u64()
        .unwrap();
    let completed_seq = stages
        .iter()
        .find(|event| event["code"] == "backend.ok")
        .expect("backend.ok")["seq"]
        .as_u64()
        .unwrap();
    let previews: Vec<_> = stages
        .into_iter()
        .filter(|event| event["stage"] == "backend" && event["code"] == "transcript.partial")
        .collect();
    assert!(
        !previews.is_empty(),
        "ordinary robot run must expose backend segments"
    );
    for (index, preview) in previews.iter().enumerate() {
        let payload = &preview["payload"];
        assert_eq!(payload["event"], "transcript.partial");
        for field in ["schema_version", "run_id", "seq", "ts"] {
            assert_eq!(payload[field], preview[field], "payload identity {field}");
        }
        assert_eq!(payload["attempt"], 0);
        assert_eq!(payload["segment_index"], index);
        assert_eq!(payload["provisional"], true);
        assert!(payload["text"].is_string());
        let seq = preview["seq"].as_u64().unwrap();
        assert!(start_seq < seq);
        assert!(seq < completed_seq);
    }
    assert!(events.iter().all(|event| event["stage"] != "speculation"));
    assert!(
        events
            .iter()
            .all(|event| event["code"] != "transcript.reset")
    );
    previews
}

#[cfg(unix)]
#[test]
fn robot_backend_previews_persist_in_stream_order_without_changing_the_final_result() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let db_path = dir.path().join("previews.sqlite3");
    let stub = write_whisper_cpp_stub_binary(dir.path());
    let input = dir.path().join("input.wav");
    generate_voiced_wav_without_ffmpeg(&input, 600);
    let output = run_fw_with_stub(
        &[
            "robot",
            "run",
            "--input",
            input.to_str().unwrap(),
            "--backend",
            "whisper-cpp",
            "--db",
            db_path.to_str().unwrap(),
        ],
        None,
        &stub,
        &state_root,
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let events = ndjson_lines(&output);
    let previews = successful_backend_previews(&events);
    assert_eq!(previews.len(), 1);
    assert_eq!(previews[0]["payload"]["text"], "stub transcript");
    assert_eq!(previews[0]["payload"]["backend"], "whisper_cpp");
    assert_eq!(previews[0]["payload"]["implementation"], "bridge");
    assert!(event_schema_violations(&robot_event_schema_fixture(), &events).is_empty());

    let complete = events.last().unwrap();
    let plain = run_transcribe_json_with_stub(
        &[
            "--input",
            input.to_str().unwrap(),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub,
        &state_root,
    );
    assert_eq!(
        comparable_result(complete),
        comparable_result(&plain["result"])
    );
    assert!(
        plain["events"]
            .as_array()
            .unwrap()
            .iter()
            .all(|event| { event["stage"] != "backend" || event["code"] != "transcript.partial" }),
        "the plain API must not request or retain streaming previews"
    );

    let store = RunStore::open(&db_path).expect("open persisted preview run");
    let stored = store
        .load_run_details(complete["run_id"].as_str().unwrap())
        .expect("load run")
        .expect("persisted run");
    assert_eq!(stored.transcript, complete["transcript"].as_str().unwrap());
    for preview in previews {
        let persisted = stored
            .events
            .iter()
            .find(|event| event.seq == preview["seq"].as_u64().unwrap())
            .expect("preview must survive persistence");
        assert_eq!(persisted.code, "transcript.partial");
        assert_eq!(persisted.ts_rfc3339, preview["ts"].as_str().unwrap());
        assert_eq!(persisted.payload, preview["payload"]);
    }
}

/// Real model coverage for the file-preview wiring, including source-time
/// offsets and the final-result equivalence contract. The native backend's
/// scoped-hook tests separately prove delivery before the next window starts.
#[cfg(unix)]
#[test]
fn native_robot_file_previews_cover_multiple_windows_at_source_timestamps() {
    assert_native_file_previews_match_batch(BackendKind::WhisperCpp);
}

/// Multiple native ranges must preserve source-time ordering and subtitle
/// grouping even when a later range finishes first. The coordinator's unit
/// tests force that schedule; this test covers the real CLI and DTW projection.
#[cfg(unix)]
#[test]
fn native_insanely_fast_robot_previews_cover_parallel_ranges_at_source_timestamps() {
    assert_native_file_previews_match_batch(BackendKind::InsanelyFast);
}

/// Speaker labels depend on the full clip. The pipeline must expose useful
/// ASR text first without presenting those provisional words as labeled turns.
#[cfg(unix)]
#[test]
fn native_diarization_robot_previews_are_unlabeled_before_final_speaker_assignment() {
    assert_native_file_previews_match_batch(BackendKind::WhisperDiarization);
}

#[cfg(unix)]
fn assert_native_file_previews_match_batch(backend: BackendKind) {
    let parallel = backend == BackendKind::InsanelyFast;
    let pending_speakers = backend == BackendKind::WhisperDiarization;
    let backend_arg = match backend {
        BackendKind::WhisperCpp => "whisper-cpp",
        BackendKind::InsanelyFast => "insanely-fast",
        BackendKind::WhisperDiarization => "whisper-diarization",
        _ => panic!("unsupported backend in native preview fixture"),
    };
    let explicitly_enabled = std::env::var_os("FRANKEN_WHISPER_TEST_MODEL_DIR").is_some()
        || std::env::var("FRANKEN_WHISPER_ULTRA_STRESS").is_ok_and(|value| value == "1");
    if !explicitly_enabled {
        eprintln!(
            "SKIP {backend_arg} file previews: set FRANKEN_WHISPER_TEST_MODEL_DIR with tiny.en"
        );
        return;
    }
    let Some(model) = franken_whisper::native_engine::find_model_file("tiny.en") else {
        eprintln!("SKIP {backend_arg} file previews: tiny.en model missing");
        return;
    };
    if parallel && franken_whisper::native_engine::usable_cpus() < 2 {
        eprintln!("SKIP parallel native file previews: at least two usable CPUs required");
        return;
    }
    let dir = tempdir().expect("tempdir");
    let input = dir.path().join("long.wav");
    std::fs::write(&input, include_bytes!("fixtures/native/jfk3_tiled.bin"))
        .expect("materialize the public multi-window WAV fixture");
    let duration_ms = if parallel { "32000" } else { "31000" };
    let source_end_sec = if parallel { 33.0 } else { 32.0 };
    let mut arguments = vec![
        "--input",
        input.to_str().unwrap(),
        "--model",
        model.to_str().unwrap(),
        "--backend",
        backend_arg,
        "--language",
        "en",
        "--threads",
        "2",
        "--offset-ms",
        "1000",
        "--duration-ms",
        duration_ms,
        "--beam-size",
        "1",
        "--no-fallback",
        "--no-diarize",
        "--no-persist",
    ];
    if parallel {
        // Keep the worker partition identical in both invocations.
        arguments.extend(["--batch-size", "2"]);
    }
    if parallel || pending_speakers {
        // Grouped DTW output can span a worker seam; the diarization backend
        // may additionally split the final groups at speaker changes.
        arguments.extend(["--max-segment-length", "24"]);
    }
    let run = |robot: bool| {
        let mut command = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"));
        if robot {
            command.args(["robot", "run"]);
        } else {
            command.args(["transcribe", "--json"]);
        }
        command
            .args(&arguments)
            .env("FRANKEN_WHISPER_STATE_DIR", dir.path().join("state"))
            .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "1")
            .env("FRANKEN_WHISPER_NATIVE_ROLLOUT_STAGE", "sole")
            .env(
                "FRANKEN_WHISPER_WHISPER_CPP_BIN",
                dir.path().join("absent-bridge"),
            )
            .env("FRANKEN_WHISPER_WAV_PASSTHROUGH", "1")
            .env("FW_DENOISE", "0");
        if parallel {
            // Functional path coverage on a two-CPU host, not a performance
            // measurement. The existing knob lowers the worker headroom floor
            // while --threads still bounds the complete compute pool to two.
            command.env("FRANKEN_WHISPER_IF_MIN_THREADS", "1").env(
                "FRANKEN_WHISPER_INSANELY_FAST_BIN",
                dir.path().join("absent-bridge"),
            );
        }
        let output = command.output().expect("run native file transcription");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        output
    };
    let stream = run(true);
    let events = ndjson_lines(&stream);
    let previews = successful_backend_previews(&events);
    assert!(
        previews.len() >= 2,
        "long recording must expose multiple segments"
    );
    let mut previous_end = 1.0;
    for preview in previews {
        let payload = &preview["payload"];
        assert_eq!(payload["backend"], backend.as_str());
        assert_eq!(payload["implementation"], "native");
        if pending_speakers {
            assert!(
                payload["speaker"].is_null(),
                "ASR previews have no speaker evidence"
            );
        }
        let start = payload["start_sec"].as_f64().expect("source timestamp");
        let end = payload["end_sec"].as_f64().expect("source timestamp");
        assert!(start >= previous_end - 1e-6 && end >= start, "{payload}");
        assert!(
            end <= source_end_sec + 1e-6,
            "segment extends beyond the requested source slice"
        );
        previous_end = end;
    }
    assert!(
        previous_end > if parallel { 31.0 } else { 30.0 },
        "previews must reach the second decode window/range"
    );
    let plain = run(false);
    let report: serde_json::Value =
        serde_json::from_slice(&plain.stdout).expect("plain JSON report");
    assert!(
        report["result"]["raw_output"]["windows"]
            .as_array()
            .unwrap()
            .len()
            >= 2,
        "the native fixture must actually execute more than one decode window"
    );
    if parallel {
        let raw = &report["result"]["raw_output"];
        assert_eq!(raw["workers"], 2, "fixture must exercise parallel workers");
        let ranges = raw["ranges"].as_array().unwrap();
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0]["start_sec"], 0.0);
        assert_eq!(ranges[0]["end_sec"], ranges[1]["start_sec"]);
    }
    if parallel || pending_speakers {
        let raw = &report["result"]["raw_output"];
        assert_eq!(
            raw["word_timestamps"], "dtw",
            "fixture must use real DTW output"
        );
    }
    if pending_speakers {
        let final_event = events.last().unwrap();
        assert!(
            final_event["segments"]
                .as_array()
                .unwrap()
                .iter()
                .all(|segment| segment["speaker"].is_string()),
            "whole-clip native labels must remain in the final result"
        );
        assert!(
            report["result"]["raw_output"]
                .get("streaming_preview_segments")
                .is_none()
        );
    }
    assert_eq!(
        comparable_result(events.last().unwrap()),
        comparable_result(&report["result"])
    );
}

/// Model-gated: speculative mode on the native engine with only the requested
/// lane model installed. Backend resolution must consider the lane models
/// (the default large-v3-turbo package is absent from this model dir), both
/// lanes must report the native implementation, and the merged transcript
/// must keep every JFK word at absolute, monotonic timestamps.
#[test]
fn speculative_native_lanes_resolve_by_lane_model_and_merge_in_absolute_time() {
    let Ok(package) = franken_whisper::model_distribution::resolve_cached_fast_lane_with_cancel(
        franken_whisper::model_distribution::FastLaneModel::TinyEn,
        || false,
    ) else {
        eprintln!("SKIP speculative_native_lanes: tiny.en package missing (`fw pull tiny-en`)");
        return;
    };
    let jfk = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/native/jfk.wav");
    if !jfk.exists() {
        eprintln!("SKIP speculative_native_lanes: tests/fixtures/native/jfk.wav missing");
        return;
    }
    let dir = tempdir().expect("tempdir");
    let model_dir = dir.path().join("models");
    std::fs::create_dir_all(&model_dir).expect("model dir");
    let model_copy = model_dir.join("ggml-tiny.en.bin");
    if std::fs::hard_link(&package.weights_path, &model_copy).is_err() {
        std::fs::copy(&package.weights_path, &model_copy).expect("copy tiny.en");
    }

    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args(["robot", "run", "--input"])
        .arg(&jfk)
        .args([
            "--no-diarize",
            "--no-persist",
            "--backend",
            "whisper-cpp",
            "--speculative",
            "--fast-model",
            "tiny.en",
            "--quality-model",
            "tiny.en",
            "--speculative-window-ms",
            "4000",
            "--speculative-overlap-ms",
            "1000",
            "--no-adaptive",
        ])
        .env("FRANKEN_WHISPER_MODEL_DIR", &model_dir)
        .env("FRANKEN_WHISPER_STATE_DIR", dir.path().join("state"))
        .env_remove("FRANKEN_WHISPER_TEST_MODEL_DIR")
        .output()
        .expect("run speculative native");
    let stdout = String::from_utf8(output.stdout).expect("stdout utf-8");
    let stderr = String::from_utf8(output.stderr).expect("stderr utf-8");
    assert!(
        output.status.success(),
        "speculative native run failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let events = robot_events(&stdout);
    let backend_ok = events
        .iter()
        .find(|event| event["code"] == "backend.ok")
        .expect("backend.ok");
    assert_eq!(backend_ok["payload"]["implementation"], "native");
    assert_eq!(backend_ok["payload"]["fast_lane_implementation"], "native");
    assert_eq!(
        backend_ok["payload"]["quality_lane_implementation"],
        "native"
    );

    let last = events.last().expect("run_complete");
    assert_eq!(last["event"], "run_complete", "{last}");
    let segments = last["segments"].as_array().expect("segments");
    let mut previous_end = 0.0_f64;
    for segment in segments {
        let start = segment["start_sec"].as_f64().expect("timed start");
        let end = segment["end_sec"].as_f64().expect("timed end");
        assert!(start >= previous_end - 1e-9 && end >= start, "{segments:?}");
        previous_end = end;
    }
    assert!(
        previous_end > 8.0,
        "segments must reach the JFK tail: {segments:?}"
    );
    let transcript = last["transcript"]
        .as_str()
        .expect("transcript")
        .to_lowercase();
    for phrase in [
        "fellow americans",
        "what your country can do",
        "for your country",
    ] {
        assert!(
            transcript.contains(phrase),
            "missing {phrase:?}: {transcript}"
        );
    }
}

#[cfg(unix)]
#[test]
fn speculative_cli_without_flag_uses_single_backend_dispatch() {
    // Without `--speculative`, ordinary backend previews still reach the
    // consumer, while speculation events and lane statistics remain absent.
    // This guards against silently routing every transcription through the
    // speculative path just because both routes emit transcript.partial.

    if !ffmpeg_available() {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    std::fs::create_dir_all(&state_root).expect("state root");

    let input_wav = dir.path().join("plain_input.wav");
    generate_voiced_wav(&input_wav);

    let bin_dir = dir.path().join("bin");
    std::fs::create_dir_all(&bin_dir).expect("bin dir");
    let stub_bin = write_whisper_cpp_stub_binary(&bin_dir);

    let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args([
            "robot",
            "run",
            "--input",
            input_wav.to_str().expect("utf-8"),
            "--backend",
            "whisper-cpp",
            "--no-diarize",
            "--no-persist",
        ])
        .env("FRANKEN_WHISPER_STATE_DIR", &state_root)
        .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub_bin)
        .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
        .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
        .output()
        .expect("robot transcribe should execute");

    assert!(
        output.status.success(),
        "non-speculative transcribe should succeed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let stdout = String::from_utf8(output.stdout).expect("stdout utf-8");
    let events = robot_events(&stdout);

    let backend_ok = events
        .iter()
        .find(|event| event["event"] == "stage" && event["code"] == "backend.ok")
        .expect("backend.ok must be emitted");
    assert_ne!(
        backend_ok["payload"]["execution_mode"], "speculative_streaming",
        "non-speculative request must NOT take the speculative dispatch branch"
    );

    let backend_previews = successful_backend_previews(&events);
    assert_eq!(
        backend_previews.len(),
        1,
        "the single backend emits its one segment"
    );
    assert_eq!(backend_previews[0]["payload"]["implementation"], "bridge");
    assert_eq!(backend_previews[0]["payload"]["text"], "stub transcript");

    let speculative_partial_count = events
        .iter()
        .filter(|event| event["stage"] == "speculation" && event["code"] == "transcript.partial")
        .count();
    assert_eq!(
        speculative_partial_count, 0,
        "non-speculative request must not emit speculation partials"
    );
    let stats_count = events
        .iter()
        .filter(|event| event["code"] == "transcript.speculation_stats")
        .count();
    assert_eq!(
        stats_count, 0,
        "non-speculative request should emit zero speculation_stats events"
    );
}

// ---------------------------------------------------------------------------
// Batch mode (bd-batch-transcribe-rraf)
// ---------------------------------------------------------------------------

/// A whisper.cpp bridge stub whose transcript is the CRC of the normalized
/// input it was handed, so every distinct input yields a distinct, stable
/// transcript and batch ordering is observable.
#[cfg(unix)]
fn write_whisper_cpp_checksum_stub_binary(dir: &std::path::Path) -> PathBuf {
    link_tracked_stub(
        dir,
        "whisper_cpp_checksum_stub.sh",
        "whisper_cpp_checksum_stub.sh",
    )
}

/// Run `franken_whisper <args> --no-diarize` against the bridge stub without
/// asserting success, so batch exit codes and both streams stay observable.
#[cfg(unix)]
fn run_fw_with_stub(
    args: &[&str],
    stdin_payload: Option<&[u8]>,
    stub_bin: &std::path::Path,
    state_root: &std::path::Path,
) -> std::process::Output {
    run_fw_with_stub_env(args, &[], stdin_payload, stub_bin, state_root)
}

/// [`run_fw_with_stub`] with extra environment variables for the process.
#[cfg(unix)]
fn run_fw_with_stub_env(
    args: &[&str],
    envs: &[(&str, &str)],
    stdin_payload: Option<&[u8]>,
    stub_bin: &std::path::Path,
    state_root: &std::path::Path,
) -> std::process::Output {
    use std::io::Write as _;

    let mut cmd = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"));
    cmd.args(args);
    // Speaker labels are on by default; only a test that names an engine
    // wants them.
    if !args.contains(&"--diarization-engine") {
        cmd.arg("--no-diarize");
    }
    cmd.env("FRANKEN_WHISPER_WHISPER_CPP_BIN", stub_bin);
    cmd.env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0");
    cmd.env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0");
    cmd.env("FRANKEN_WHISPER_STATE_DIR", state_root);
    cmd.envs(envs.iter().copied());
    cmd.stdin(Stdio::piped());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn franken_whisper");
    let mut stdin = child.stdin.take().expect("stdin pipe");
    if let Some(payload) = stdin_payload {
        stdin.write_all(payload).expect("write stdin payload");
    }
    drop(stdin);
    child.wait_with_output().expect("wait franken_whisper")
}

fn ndjson_lines(output: &std::process::Output) -> Vec<serde_json::Value> {
    String::from_utf8(output.stdout.clone())
        .expect("UTF-8 stdout")
        .lines()
        .map(|line| {
            serde_json::from_str(line).unwrap_or_else(|error| {
                panic!(
                    "every stdout line must be JSON ({error}): {line}\nstderr:\n{}",
                    String::from_utf8_lossy(&output.stderr)
                )
            })
        })
        .collect()
}

/// The per-input result fields a batch must reproduce exactly.
#[cfg(unix)]
fn comparable_result(result: &serde_json::Value) -> serde_json::Value {
    json!({
        "backend": result["backend"],
        "language": result["language"],
        "transcript": result["transcript"],
        "segments": result["segments"],
        "acceleration": result["acceleration"],
    })
}

#[cfg(unix)]
fn batch_fixture_clips(dir: &std::path::Path) -> Vec<PathBuf> {
    [("a.wav", 250_u16), ("b.wav", 300), ("c.wav", 350)]
        .into_iter()
        .map(|(name, duration_ms)| {
            let path = dir.join(name);
            generate_voiced_wav_without_ffmpeg(&path, duration_ms);
            path
        })
        .collect()
}

/// `--diarization-engine ecapa` used to label speakers with another method and
/// say nothing when its model file was absent.
#[cfg(unix)]
#[test]
fn a_missing_ecapa_model_is_reported_when_another_method_labels_the_speakers() {
    let dir = tempdir().unwrap();
    let stub = write_whisper_cpp_stub_binary_without_speaker(dir.path());
    let input = dir.path().join("voiced.wav");
    generate_voiced_wav_without_ffmpeg(&input, 1_250);
    let empty = dir.path().join("no-models");
    let empty = empty.to_str().unwrap();
    for engine in ["ecapa", "ecapa-fused"] {
        let output = run_fw_with_stub_env(
            &[
                "transcribe",
                "--json",
                "--no-persist",
                "--backend",
                "whisper-cpp",
                "--diarization-engine",
                engine,
                "--input",
                input.to_str().unwrap(),
            ],
            &[("HOME", empty), ("FRANKEN_WHISPER_MODEL_DIR", empty)],
            None,
            &stub,
            &dir.path().join("state"),
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{engine}: {stderr}");
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let expected = "ECAPA speaker labels unavailable: the model is not installed";
        let warnings = report["warnings"].as_array().expect("warnings");
        assert_eq!(
            warnings
                .iter()
                .filter(|warning| warning.as_str().is_some_and(|w| w.starts_with(expected)))
                .count(),
            1,
            "{engine}: {warnings:?}"
        );
        assert!(stderr.contains(expected), "{engine}: {stderr}");
    }
}

#[cfg(unix)]
#[test]
fn file_batch_speaker_hints_isolate_invalid_documents_on_both_cli_surfaces() {
    let dir = tempdir().unwrap();
    let clips = batch_fixture_clips(dir.path());
    let stub = write_whisper_cpp_checksum_stub_binary(dir.path());
    let invalid = dir.path().join("invalid-review.json");
    std::fs::write(&invalid, b"broken JSON").unwrap();
    for (prefix, robot) in [
        (vec!["transcribe", "--json"], false),
        (vec!["robot", "run"], true),
    ] {
        let mut args = prefix;
        args.extend(["--backend", "whisper-cpp", "--no-persist"]);
        for clip in &clips {
            args.extend(["--input", clip.to_str().unwrap()]);
        }
        args.extend([
            "--diarization-engine",
            "acoustic",
            "--speaker-hints-for",
            clips[1].to_str().unwrap(),
            invalid.to_str().unwrap(),
        ]);
        let output = run_fw_with_stub(&args, None, &stub, &dir.path().join("state"));
        assert_eq!(
            output.status.code(),
            Some(1),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let records = ndjson_lines(&output);
        if robot {
            let starts: Vec<_> = records
                .iter()
                .filter(|r| r["event"] == "run_start")
                .map(|r| r["request"]["speaker_hints_present"].as_bool().unwrap())
                .collect();
            assert_eq!(starts, [false, true, false]);
            let failures: Vec<_> = records
                .iter()
                .filter(|r| r["event"] == "run_error")
                .collect();
            assert_eq!(failures.len(), 1);
            assert_eq!(failures[0]["batch"]["index"], 1);
            assert_eq!(records.last().unwrap()["succeeded"], 2);
        } else {
            let statuses: Vec<_> = records
                .iter()
                .map(|r| r["status"].as_str().unwrap())
                .collect();
            assert_eq!(statuses, ["ok", "error", "ok"]);
        }
        assert!(!String::from_utf8_lossy(&output.stdout).contains("invalid-review.json"));
    }
}

#[cfg(unix)]
#[test]
fn checkpointed_batches_resume_retry_and_repair_outputs_across_cli_surfaces() {
    for mode in ["human", "json", "robot"] {
        let directory = tempdir().unwrap();
        let clips = batch_fixture_clips(directory.path());
        let missing = directory.path().join("initially-missing.wav");
        let inputs = [&clips[0], &missing, &clips[2]];
        let counter = directory.path().join("backend-calls.txt");
        let model = directory.path().join("ggml-tiny.en.bin");
        let mut header = vec![0_u8; 48];
        header[..4].copy_from_slice(&0x6767_6d6c_u32.to_le_bytes());
        std::fs::write(&model, &header).unwrap();
        // Adds a line to the counter per transcription, not per version probe.
        let stub = write_whisper_cpp_checksum_stub_binary(directory.path());
        let checkpoint = directory.path().join("progress.json");
        let database = directory.path().join("history.sqlite3");
        let run = |language: &str| {
            let mut command = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"));
            command.current_dir(directory.path());
            if mode == "robot" {
                command.args(["robot", "run"]);
            } else {
                command.arg("transcribe");
            }
            for input in inputs {
                command.arg("--input").arg(input);
            }
            command.args([
                "--backend",
                "whisper-cpp",
                "--no-diarize",
                "--output-txt",
                "--language",
                language,
            ]);
            command.args(["--model", "tiny.en"]);
            command
                .arg("--checkpoint")
                .arg(&checkpoint)
                .arg("--db")
                .arg(&database);
            if mode == "json" {
                command.arg("--json");
            }
            command
                .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub)
                .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
                .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
                .env("FRANKEN_WHISPER_STATE_DIR", directory.path().join("state"))
                .env("FRANKEN_WHISPER_MODEL_DIR", directory.path())
                .env("FW_CHECKPOINT_TEST_COUNTER", &counter)
                .output()
                .unwrap()
        };
        let calls = || std::fs::read_to_string(&counter).unwrap().lines().count();

        let first = run("en");
        assert_eq!(
            first.status.code(),
            Some(1),
            "{mode}: {}",
            String::from_utf8_lossy(&first.stderr)
        );
        assert_eq!(calls(), 2, "failed input must not reach the backend");
        let completed_text = std::fs::read_to_string(directory.path().join("a.txt")).unwrap();

        generate_voiced_wav_without_ffmpeg(&missing, 275);
        let second = run("en");
        assert!(
            second.status.success(),
            "{mode}: {}",
            String::from_utf8_lossy(&second.stderr)
        );
        assert_eq!(calls(), 3, "only the previously failed input should run");
        if mode == "json" {
            let records = ndjson_lines(&second);
            assert_eq!(records.len(), 3);
            assert_eq!(records[0]["reused"], true);
            assert!(records[1].get("reused").is_none());
            assert_eq!(records[2]["reused"], true);
            for (index, record) in records.iter().enumerate() {
                assert_eq!(record["index"], index);
            }
        }

        // A regular file can be stale, not merely absent. Every requested
        // artifact must be rebuilt from the authoritative reused result.
        std::fs::write(
            directory.path().join("a.txt"),
            "wrong transcript from another run",
        )
        .unwrap();
        std::fs::rename(
            directory.path().join("c.txt"),
            directory.path().join("retained-c.txt"),
        )
        .unwrap();
        let third = run("en");
        assert!(
            third.status.success(),
            "{mode}: {}",
            String::from_utf8_lossy(&third.stderr)
        );
        assert_eq!(
            calls(),
            3,
            "resume and artifact repair must not perform inference"
        );
        assert_eq!(
            std::fs::read_to_string(directory.path().join("a.txt")).unwrap(),
            completed_text
        );
        assert_eq!(
            std::fs::read(directory.path().join("c.txt")).unwrap(),
            std::fs::read(directory.path().join("retained-c.txt")).unwrap()
        );
        if mode == "robot" {
            let records = ndjson_lines(&third);
            let completed: Vec<_> = records
                .iter()
                .filter(|row| row["event"] == "run_complete")
                .collect();
            assert_eq!(completed.len(), 3);
            for (index, record) in completed.iter().enumerate() {
                assert_eq!(record["batch"]["index"], index);
                assert_eq!(record["reused"], true);
            }
            assert!(!records.iter().any(|row| row["event"] == "stage"));
            assert_eq!(records.last().unwrap()["reused"], 3);
            assert_eq!(records.last().unwrap()["status"], "ok");
        } else if mode == "human" {
            assert_eq!(
                String::from_utf8(third.stdout)
                    .unwrap()
                    .matches("Resumed stored run")
                    .count(),
                3
            );
        }

        let changed_settings = run("fr");
        assert!(
            changed_settings.status.success(),
            "{mode}: {}",
            String::from_utf8_lossy(&changed_settings.stderr)
        );
        assert_eq!(calls(), 6, "changed settings must perform fresh inference");
        header.extend_from_slice(b"changed selected named model weights");
        std::fs::write(model, header).unwrap();
        let changed_model = run("fr");
        assert!(
            changed_model.status.success(),
            "{mode}: {}",
            String::from_utf8_lossy(&changed_model.stderr)
        );
        assert_eq!(calls(), 9, "changed resolved model must invalidate reuse");
    }
}

#[cfg(unix)]
#[test]
fn post_asr_storage_failure_delivers_recovery_across_cli_surfaces_and_stays_failed() {
    let directory = tempdir().expect("tempdir");
    let state_root = directory.path().join("state");
    let stub = write_whisper_cpp_stub_binary(directory.path());
    let clips = batch_fixture_clips(directory.path());
    // A directory is an invalid database file, but does not prevent ASR from
    // completing. Failure is real at the requested persistence boundary.
    let invalid_db = directory.path().join("database-is-a-directory");
    std::fs::create_dir(&invalid_db).expect("invalid database fixture");
    let retained = invalid_db.join("keep.txt");
    std::fs::write(&retained, b"retained").expect("retained directory contents");

    for mode in ["human", "json", "robot"] {
        for count in [1, 2] {
            let mut args = if mode == "robot" {
                vec!["robot", "run"]
            } else {
                vec!["transcribe"]
            };
            for clip in &clips[..count] {
                args.extend(["--input", clip.to_str().expect("UTF-8 input")]);
            }
            args.extend([
                "--backend",
                "whisper-cpp",
                "--db",
                invalid_db.to_str().expect("UTF-8 database"),
            ]);
            if mode == "json" {
                args.push("--json");
            }
            let output = run_fw_with_stub(&args, None, &stub, &state_root);
            assert_eq!(
                output.status.code(),
                Some(1),
                "{mode}, {count} inputs: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            if mode == "human" {
                let stdout = String::from_utf8(output.stdout).expect("human output");
                assert_eq!(
                    stdout
                        .matches("Partial transcript — incomplete run")
                        .count(),
                    count
                );
                assert_eq!(stdout.matches("stub transcript").count(), count);
                assert!(stdout.contains("persist failed"));
                continue;
            }
            let records = ndjson_lines(&output);
            let failures: Vec<_> = records
                .iter()
                .filter(|record| record["event"] == "run_error" || record["status"] == "error")
                .collect();
            assert_eq!(failures.len(), count, "{mode}: {records:?}");
            for failure in failures {
                let code = if failure.get("error").is_some() {
                    &failure["error"]["code"]
                } else {
                    &failure["code"]
                };
                assert_eq!(code, "FW-STORAGE");
                let recovery = &failure["recovery"];
                assert_eq!(recovery["status"], "incomplete");
                assert_eq!(recovery["failed_stage"], "persist");
                assert_eq!(recovery["transcript"], "stub transcript");
                assert_eq!(recovery["segments"][0]["text"], "stub transcript");
                assert_eq!(recovery["backend"], "whisper_cpp");
                assert!(
                    recovery["completed_stage"]
                        .as_str()
                        .is_some_and(|stage| !stage.is_empty() && stage != "persist")
                );
                assert!(failure.get("report").is_none());
                assert!(recovery.get("raw_output").is_none());
            }
            assert!(
                !records
                    .iter()
                    .any(|record| record["event"] == "run_complete")
            );
            if mode == "robot" {
                let errors = event_schema_violations(&robot_event_schema_fixture(), &records);
                assert!(
                    errors.is_empty(),
                    "recovery events must satisfy the closed schema: {errors:?}"
                );
                if count == 2 {
                    let summary = records.last().expect("batch summary");
                    assert_eq!(summary["event"], "batch.complete");
                    assert_eq!(summary["status"], "incomplete");
                    assert_eq!(summary["failed"], 2);
                    assert_eq!(summary["succeeded"], 0);
                }
            }
        }
    }
    assert_eq!(
        std::fs::read(&retained).expect("retained directory content"),
        b"retained"
    );
}

#[cfg(unix)]
#[test]
fn transcribe_json_ingest_failure_emits_error_without_recovery() {
    let directory = tempdir().expect("tempdir");
    let state_root = directory.path().join("state");
    let stub = write_whisper_cpp_stub_binary(directory.path());
    let missing = directory.path().join("missing.wav");
    let output = run_fw_with_stub(
        &[
            "transcribe",
            "--input",
            missing.to_str().expect("UTF-8 input"),
            "--json",
            "--no-persist",
        ],
        None,
        &stub,
        &state_root,
    );
    assert_eq!(output.status.code(), Some(1));
    let records = ndjson_lines(&output);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["event"], "run_error");
    assert_eq!(records[0]["code"], "FW-INVALID-REQUEST");
    assert!(records[0].get("recovery").is_none());

    let output = run_fw_with_stub(
        &[
            "transcribe",
            "--inputs-from",
            missing.to_str().expect("UTF-8 input list"),
            "--json",
            "--no-persist",
        ],
        None,
        &stub,
        &state_root,
    );
    assert_eq!(output.status.code(), Some(1));
    let records = ndjson_lines(&output);
    assert_eq!(records.len(), 1, "batch preparation emits its own failure");
    assert_eq!(records[0]["event"], "run_error");
    assert_eq!(records[0]["code"], "FW-INVALID-REQUEST");
    assert!(records[0].get("recovery").is_none());
}

#[cfg(unix)]
fn single_run_result(
    clip: &std::path::Path,
    stub_bin: &std::path::Path,
    state_root: &std::path::Path,
) -> serde_json::Value {
    let report = run_transcribe_json_with_stub(
        &[
            "--input",
            clip.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        stub_bin,
        state_root,
    );
    comparable_result(&report["result"])
}

#[cfg(unix)]
#[test]
fn batch_transcribe_json_matches_single_runs_in_input_order_and_isolates_failures() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_checksum_stub_binary(dir.path());
    let clips = batch_fixture_clips(dir.path());
    let singles: Vec<serde_json::Value> = clips
        .iter()
        .map(|clip| single_run_result(clip, &stub_bin, &state_root))
        .collect();
    assert_ne!(singles[0]["transcript"], singles[1]["transcript"]);
    assert_ne!(singles[1]["transcript"], singles[2]["transcript"]);

    // Deliberately not alphabetical, with a missing file among good ones.
    let missing = dir.path().join("missing.wav");
    let order = [&clips[2], &missing, &clips[0], &clips[1]];
    let list = dir.path().join("inputs.txt");
    let list_text: String = order
        .iter()
        .map(|path| format!("{}\n", path.display()))
        .collect();
    std::fs::write(&list, list_text).expect("write input list");

    let output = run_fw_with_stub(
        &[
            "transcribe",
            "--inputs-from",
            list.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a failed input makes the batch exit 1\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("batch incomplete: 1 of 4 inputs failed"),
        "stderr names the batch outcome:\n{stderr}"
    );

    let records = ndjson_lines(&output);
    assert_eq!(records.len(), 4, "one record per input: {records:#?}");
    let expected_single = [
        Some(&singles[2]),
        None,
        Some(&singles[0]),
        Some(&singles[1]),
    ];
    for (index, (record, path)) in records.iter().zip(order).enumerate() {
        assert_eq!(record["schema_version"], "franken-whisper-batch-result-v1");
        assert_eq!(record["index"], index, "records arrive in input order");
        assert_eq!(record["total"], 4);
        assert_eq!(record["input"], path.to_str().expect("utf8"));
        match expected_single[index] {
            Some(single) => {
                assert_eq!(record["status"], "ok", "{record:#?}");
                assert_eq!(
                    &comparable_result(&record["report"]["result"]),
                    single,
                    "batch input {index} must equal its single-input run"
                );
                assert!(record.get("error").is_none());
            }
            None => {
                assert_eq!(record["status"], "error", "{record:#?}");
                assert!(
                    record["error"]["code"]
                        .as_str()
                        .is_some_and(|code| code.starts_with("FW-")),
                    "a failed input carries a stable FW-* code: {record:#?}"
                );
                assert!(record["error"]["message"].is_string());
                assert!(record.get("report").is_none());
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn batch_robot_run_tags_each_input_and_ends_with_batch_complete() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_checksum_stub_binary(dir.path());
    let clips = batch_fixture_clips(dir.path());
    let singles: Vec<serde_json::Value> = clips
        .iter()
        .map(|clip| single_run_result(clip, &stub_bin, &state_root))
        .collect();
    let missing = dir.path().join("missing.wav");

    let output = run_fw_with_stub(
        &[
            "robot",
            "run",
            "--input",
            clips[1].to_str().expect("utf8"),
            "--input",
            missing.to_str().expect("utf8"),
            "--input",
            clips[0].to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
        ],
        None,
        &stub_bin,
        &state_root,
    );
    assert_eq!(output.status.code(), Some(1));
    // `ndjson_lines` fails on any non-JSON stdout line: no human decoration.
    let events = ndjson_lines(&output);
    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["event"], "batch.complete");
    assert_eq!(terminal["total"], 3);
    assert_eq!(terminal["succeeded"], 2);
    assert_eq!(terminal["failed"], 1);
    assert_eq!(terminal["skipped"], 0);
    assert_eq!(terminal["status"], "incomplete");
    assert_eq!(
        terminal["code"], "FW-BATCH-INCOMPLETE",
        "the advertised batch error code is on the stream"
    );

    let inputs = [&clips[1], &missing, &clips[0]];
    let mut index = 0usize;
    let mut open = false;
    for event in &events[..events.len() - 1] {
        assert!(event["event"].is_string(), "every line is an event");
        match event["event"].as_str() {
            Some("run_start") => {
                assert!(!open, "run_start {index} before the previous run ended");
                assert_eq!(event["batch"]["index"], index);
                assert_eq!(event["batch"]["total"], 3);
                assert_eq!(
                    event["batch"]["input"],
                    inputs[index].to_str().expect("utf8")
                );
                open = true;
            }
            Some("stage") => assert!(open, "stage events belong to an open run"),
            Some("run_complete") => {
                assert!(open);
                assert_eq!(event["batch"]["index"], index);
                let single = if index == 0 { &singles[1] } else { &singles[0] };
                assert_eq!(&comparable_result(event), single, "robot input {index}");
                open = false;
                index += 1;
            }
            Some("run_error") => {
                assert!(open);
                assert_eq!(event["batch"]["index"], index);
                assert_eq!(index, 1, "only the missing input fails");
                assert!(
                    event["code"]
                        .as_str()
                        .is_some_and(|code| code.starts_with("FW-"))
                );
                open = false;
                index += 1;
            }
            other => panic!("unexpected robot event {other:?}: {event}"),
        }
    }
    assert_eq!(index, 3, "every input reported exactly once");
}

/// A whisper-cli stub whose transcription takes `FW_TEST_STUB_SLEEP_SECONDS`
/// and records each invocation's PID in `FW_TEST_STUB_PID_LOG` first.
#[cfg(unix)]
fn write_whisper_cpp_slow_stub_binary(dir: &std::path::Path) -> PathBuf {
    link_tracked_stub(dir, "whisper_cpp_slow_stub.sh", "whisper_cpp_slow_stub.sh")
}

/// bd-robot-batch-epipe-keeps-running-elf0: when the consumer of a robot
/// batch goes away, the input in flight is cancelled instead of transcribed
/// (and persisted) for nobody. The stub transcription takes 60 s; the
/// process must be gone long before that, with exit status 1 (a stdout
/// failure, not Ctrl+C's 130), no stub process left running, and nothing
/// persisted.
///
/// The first input's normalization (a forced ffmpeg stub) is held until the
/// reader has closed, so its `normalize.ok` is always written to a broken
/// pipe while the input is in flight. Without the hold the test would race
/// the ~1 ms between `run_start` and `backend.start`: a reader that closes
/// later leaves no stage event to write until the 60 s stub returns.
#[cfg(unix)]
#[test]
fn batch_robot_run_cancels_the_input_in_flight_when_stdout_closes() {
    use std::io::BufRead as _;

    const STUB_SECONDS: u64 = 60;
    const PROMPT: std::time::Duration = std::time::Duration::from_secs(10);
    const GIVE_UP: std::time::Duration = std::time::Duration::from_secs(30);

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let db = dir.path().join("runs.sqlite3");
    let pid_log = dir.path().join("stub_pids.txt");
    let release_normalize = dir.path().join("release_normalize");
    let ffmpeg_marker = dir.path().join("ffmpeg_calls.txt");
    let stub_bin = write_whisper_cpp_slow_stub_binary(dir.path());
    let ffmpeg_stub = write_provisioned_ffmpeg_stub(&dir.path().join("ffmpeg-bin"));
    let clips = batch_fixture_clips(dir.path());

    let mut child = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args([
            "robot",
            "run",
            "--input",
            clips[0].to_str().expect("utf8"),
            "--input",
            clips[1].to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--db",
            db.to_str().expect("utf8"),
            "--no-diarize",
        ])
        .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub_bin)
        .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
        .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
        .env("FRANKEN_WHISPER_STATE_DIR", &state_root)
        .env("FW_TEST_STUB_PID_LOG", &pid_log)
        .env("FW_TEST_STUB_SLEEP_SECONDS", STUB_SECONDS.to_string())
        .env("FRANKEN_WHISPER_FFMPEG_BIN", &ffmpeg_stub)
        .env("FRANKEN_WHISPER_FORCE_FFMPEG_NORMALIZE", "1")
        .env("FRANKEN_WHISPER_TEST_FFMPEG_MARKER", &ffmpeg_marker)
        .env(
            "FRANKEN_WHISPER_TEST_FFMPEG_RELEASE_FILE",
            &release_normalize,
        )
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn franken_whisper");

    // Read the first event, then close the read end of stdout.
    let mut stdout = std::io::BufReader::new(child.stdout.take().expect("stdout pipe"));
    let mut first = String::new();
    stdout.read_line(&mut first).expect("read the first event");
    let first: serde_json::Value = serde_json::from_str(&first).expect("first line is JSON");
    assert_eq!(first["event"], "run_start");
    assert_eq!(first["batch"]["index"], 0);
    // Close once the first input is held in its normalization, then let the
    // normalization finish: its `normalize.ok` meets the broken pipe.
    let waiting_since = std::time::Instant::now();
    while std::fs::read_to_string(&ffmpeg_marker)
        .unwrap_or_default()
        .is_empty()
    {
        assert!(
            waiting_since.elapsed() < GIVE_UP,
            "the first input never reached its normalization"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    drop(stdout);
    std::fs::write(&release_normalize, b"").expect("release the normalization");
    let closed_at = std::time::Instant::now();

    let status = loop {
        if let Some(status) = child.try_wait().expect("poll franken_whisper") {
            break status;
        }
        if closed_at.elapsed() > GIVE_UP {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "fw robot run was still running {GIVE_UP:?} after its stdout reader closed: \
                 the input in flight was not cancelled"
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let elapsed = closed_at.elapsed();
    let pids = std::fs::read_to_string(&pid_log).unwrap_or_default();
    eprintln!(
        "fw exited {status:?} {elapsed:?} after its stdout reader closed; stub runs started: {}",
        pids.lines().count()
    );

    assert_eq!(
        status.code(),
        Some(1),
        "a broken stdout exits 1, not 130: {status:?}"
    );
    assert!(
        elapsed < PROMPT,
        "exited {elapsed:?} after stdout closed; the stub alone takes {STUB_SECONDS} s"
    );

    // The reader closed while the first input was held in its normalization,
    // and the second input never reached its own.
    let normalizations = std::fs::read_to_string(&ffmpeg_marker).unwrap_or_default();
    assert_eq!(
        normalizations.lines().count(),
        1,
        "only the first input normalizes: {normalizations:?}"
    );

    // No transcription work outlives the process: any stub that started has
    // been killed, and the second input never started.
    let pids: Vec<&str> = pids.lines().collect();
    assert!(pids.len() <= 1, "the second input must not start: {pids:?}");
    for pid in pids {
        let alive = ProcessCommand::new("kill")
            .args(["-0", pid])
            .stderr(Stdio::null())
            .status()
            .expect("run kill -0")
            .success();
        assert!(
            !alive,
            "stub transcription {pid} still running after fw exited"
        );
    }

    // The cancelled input is not persisted.
    if db.exists() {
        let runs = RunStore::open(&db)
            .expect("open run store")
            .list_recent_runs(10)
            .expect("list runs");
        assert!(
            runs.is_empty(),
            "a cancelled input persisted runs: {runs:?}"
        );
    }
}

/// A reader that closes while the backend stage runs stops
/// `fw robot run` within a receive tick, not when the stage ends. The stage
/// writes nothing between `backend.start` and `backend.ok`, so no failing
/// write can reveal the closed pipe: the stream is read up to `backend.start`
/// and the reader closed once the stub transcription (60 s) is running. The
/// process must exit 1 long before the stub would return, with the stub
/// killed and nothing persisted. With `batch`, a second input follows, and it
/// must never start.
#[cfg(unix)]
fn assert_robot_run_stops_mid_backend_when_stdout_closes(batch: bool) {
    use std::io::BufRead as _;

    const STUB_SECONDS: u64 = 60;
    const PROMPT: std::time::Duration = std::time::Duration::from_secs(10);
    const GIVE_UP: std::time::Duration = std::time::Duration::from_secs(30);

    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let db = dir.path().join("runs.sqlite3");
    let pid_log = dir.path().join("stub_pids.txt");
    let stub_bin = write_whisper_cpp_slow_stub_binary(dir.path());
    let clips = batch_fixture_clips(dir.path());

    let mut args = vec!["robot", "run", "--input", clips[0].to_str().expect("utf8")];
    if batch {
        args.extend(["--input", clips[1].to_str().expect("utf8")]);
    }
    args.extend([
        "--backend",
        "whisper-cpp",
        "--db",
        db.to_str().expect("utf8"),
        "--no-diarize",
    ]);
    let mut child = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args(&args)
        .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub_bin)
        .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
        .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
        .env("FRANKEN_WHISPER_STATE_DIR", &state_root)
        .env("FW_TEST_STUB_PID_LOG", &pid_log)
        .env("FW_TEST_STUB_SLEEP_SECONDS", STUB_SECONDS.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn franken_whisper");

    // Read every event up to the first input's backend.start: nothing more
    // is written until its backend.ok.
    let mut stdout = std::io::BufReader::new(child.stdout.take().expect("stdout pipe"));
    loop {
        let mut line = String::new();
        let read = stdout.read_line(&mut line).expect("read an event");
        assert!(read > 0, "the stream ended before backend.start");
        let event: serde_json::Value = serde_json::from_str(&line).expect("events are JSON");
        if event["event"] == "stage" && event["code"] == "backend.start" {
            break;
        }
    }
    let waiting_since = std::time::Instant::now();
    while std::fs::read_to_string(&pid_log)
        .unwrap_or_default()
        .is_empty()
    {
        assert!(
            waiting_since.elapsed() < GIVE_UP,
            "the stub transcription never started"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    drop(stdout);
    let closed_at = std::time::Instant::now();

    let status = loop {
        if let Some(status) = child.try_wait().expect("poll franken_whisper") {
            break status;
        }
        if closed_at.elapsed() > GIVE_UP {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "fw robot run was still running {GIVE_UP:?} after its stdout reader closed \
                 mid-backend: the closed reader went unnoticed until the stage's next write"
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let elapsed = closed_at.elapsed();
    eprintln!("fw exited {status:?} {elapsed:?} after its stdout reader closed mid-backend");

    assert_eq!(
        status.code(),
        Some(1),
        "a closed stdout reader exits 1, not 130: {status:?}"
    );
    assert!(
        elapsed < PROMPT,
        "exited {elapsed:?} after stdout closed; the stub alone takes {STUB_SECONDS} s"
    );

    // Exactly the first input's stub ran, and it did not outlive the process.
    let pids = std::fs::read_to_string(&pid_log).unwrap_or_default();
    let pids: Vec<&str> = pids.lines().collect();
    assert_eq!(pids.len(), 1, "only the first input's stub runs: {pids:?}");
    let alive = ProcessCommand::new("kill")
        .args(["-0", pids[0]])
        .stderr(Stdio::null())
        .status()
        .expect("run kill -0")
        .success();
    assert!(!alive, "stub {} outlived fw", pids[0]);

    // The cancelled run is not persisted.
    if db.exists() {
        let runs = RunStore::open(&db)
            .expect("open run store")
            .list_recent_runs(10)
            .expect("list runs");
        assert!(runs.is_empty(), "a cancelled run persisted: {runs:?}");
    }
}

/// `fw robot schema | head -c 1`: output to a reader that has gone exits 1
/// without a panic message (bd-cvg6).
#[test]
fn command_output_to_a_closed_reader_exits_without_a_panic() {
    let state = tempdir().expect("tempdir");
    let db = state.path().join("storage.sqlite3");
    for args in [
        vec!["robot", "schema"],
        vec![
            "runs",
            "--format",
            "json",
            "--db",
            db.to_str().expect("utf8"),
        ],
    ] {
        let (reader, writer) = std::io::pipe().expect("pipe");
        drop(reader);
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_fw"))
            .args(&args)
            .env("FRANKEN_WHISPER_STATE_DIR", state.path())
            .stdout(writer)
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn fw")
            .wait_with_output()
            .expect("wait for fw");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(!stderr.contains("panicked"), "{args:?}: {stderr}");
    }
}

#[cfg(unix)]
#[test]
fn robot_run_stops_mid_backend_when_stdout_closes() {
    assert_robot_run_stops_mid_backend_when_stdout_closes(false);
}

#[cfg(unix)]
#[test]
fn batch_robot_run_stops_mid_backend_when_stdout_closes() {
    assert_robot_run_stops_mid_backend_when_stdout_closes(true);
}

// ---------------------------------------------------------------------------
// Robot event JSON Schema (bd-robot-event-schema-fixture-stale-t8la)
// ---------------------------------------------------------------------------

const ROBOT_EVENT_SCHEMA_FIXTURE: &str = "tests/fixtures/schemas/robot_event_schema.json";

/// The keywords `robot_event_json_schema` may use: annotations, and the
/// assertions [`schema_violation`] checks. A keyword outside both lists would
/// be silently ignored by that validator, so the fixture test refuses it.
const SCHEMA_ANNOTATIONS: &[&str] = &["$schema", "title", "description", "version"];
const SCHEMA_ASSERTIONS: &[&str] = &[
    "oneOf",
    "$ref",
    "$defs",
    "type",
    "const",
    "enum",
    "required",
    "properties",
    "additionalProperties",
    "items",
    "minimum",
];

fn robot_event_schema_fixture() -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(ROBOT_EVENT_SCHEMA_FIXTURE);
    serde_json::from_str(&std::fs::read_to_string(path).expect("read the robot event schema"))
        .expect("the robot event schema is JSON")
}

/// Keywords of `schema` (recursively) outside [`SCHEMA_ANNOTATIONS`] and
/// [`SCHEMA_ASSERTIONS`].
fn unsupported_schema_keywords(schema: &serde_json::Value, found: &mut Vec<String>) {
    let serde_json::Value::Object(map) = schema else {
        return;
    };
    for (key, value) in map {
        if !SCHEMA_ANNOTATIONS.contains(&key.as_str()) && !SCHEMA_ASSERTIONS.contains(&key.as_str())
        {
            found.push(key.clone());
        }
        match key.as_str() {
            "properties" | "$defs" => {
                for sub in value.as_object().into_iter().flat_map(|map| map.values()) {
                    unsupported_schema_keywords(sub, found);
                }
            }
            "items" | "additionalProperties" => unsupported_schema_keywords(value, found),
            "oneOf" => {
                for sub in value.as_array().into_iter().flatten() {
                    unsupported_schema_keywords(sub, found);
                }
            }
            _ => {}
        }
    }
}

fn json_type_name(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(number) if number.is_i64() || number.is_u64() => "integer",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// A small draft 2020-12 validator for exactly the keywords in
/// [`SCHEMA_ASSERTIONS`] (no new dependency for this one fixture). Returns the
/// first violation, naming its JSON path.
fn schema_violation(
    root: &serde_json::Value,
    schema: &serde_json::Value,
    instance: &serde_json::Value,
    path: &str,
) -> Option<String> {
    use serde_json::Value;

    let Value::Object(schema) = schema else {
        return None;
    };
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        let name = reference
            .strip_prefix("#/$defs/")
            .unwrap_or_else(|| panic!("only local $defs references are used: {reference}"));
        let target = &root["$defs"][name];
        assert!(target.is_object(), "dangling $ref {reference}");
        if let Some(violation) = schema_violation(root, target, instance, path) {
            return Some(violation);
        }
    }
    if let Some(types) = schema.get("type") {
        let allowed: Vec<&str> = match types {
            Value::String(name) => vec![name.as_str()],
            Value::Array(names) => names.iter().filter_map(Value::as_str).collect(),
            other => panic!("invalid `type` keyword {other}"),
        };
        let actual = json_type_name(instance);
        if !allowed
            .iter()
            .any(|name| *name == actual || (*name == "number" && actual == "integer"))
        {
            return Some(format!("{path}: expected type {allowed:?}, found {actual}"));
        }
    }
    if let Some(expected) = schema.get("const")
        && instance != expected
    {
        return Some(format!("{path}: expected {expected}, found {instance}"));
    }
    if let Some(Value::Array(options)) = schema.get("enum")
        && !options.contains(instance)
    {
        return Some(format!("{path}: {instance} is not one of {options:?}"));
    }
    if let (Some(minimum), Some(number)) = (
        schema.get("minimum").and_then(Value::as_f64),
        instance.as_f64(),
    ) && number < minimum
    {
        return Some(format!("{path}: {number} is below the minimum {minimum}"));
    }
    if let Value::Object(object) = instance {
        for field in schema
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if !object.contains_key(field) {
                return Some(format!("{path}: missing required field `{field}`"));
            }
        }
        let properties = schema.get("properties").and_then(Value::as_object);
        for (key, value) in object {
            let child = format!("{path}.{key}");
            let violation = match properties.and_then(|properties| properties.get(key)) {
                Some(sub) => schema_violation(root, sub, value, &child),
                None => match schema.get("additionalProperties") {
                    Some(Value::Bool(false)) => Some(format!("{path}: unexpected field `{key}`")),
                    Some(sub @ Value::Object(_)) => schema_violation(root, sub, value, &child),
                    _ => None,
                },
            };
            if violation.is_some() {
                return violation;
            }
        }
    }
    if let (Some(items), Value::Array(values)) = (schema.get("items"), instance) {
        for (index, value) in values.iter().enumerate() {
            if let Some(violation) =
                schema_violation(root, items, value, &format!("{path}[{index}]"))
            {
                return Some(violation);
            }
        }
    }
    if let Some(Value::Array(branches)) = schema.get("oneOf") {
        let matching = branches
            .iter()
            .filter(|branch| schema_violation(root, branch, instance, path).is_none())
            .count();
        if matching != 1 {
            let detail = branches
                .iter()
                .filter_map(|branch| {
                    let reference = branch.get("$ref")?.as_str()?;
                    let event = reference.strip_prefix("#/$defs/")?;
                    (instance.get("event").and_then(Value::as_str) == Some(event))
                        .then(|| schema_violation(root, branch, instance, path))
                        .flatten()
                })
                .next()
                .unwrap_or_default();
            return Some(format!(
                "{path}: matches {matching} of the oneOf branches (event {}) {detail}",
                instance.get("event").unwrap_or(&Value::Null)
            ));
        }
    }
    None
}

fn event_schema_violations(
    schema: &serde_json::Value,
    events: &[serde_json::Value],
) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| schema_violation(schema, schema, event, "$"))
        .collect()
}

/// The committed fixture is exactly the schema the code generates from the
/// robot event catalog, and uses only keywords the validator checks.
#[test]
fn robot_event_schema_fixture_is_generated_from_the_robot_catalog() {
    let generated = franken_whisper::robot::robot_event_json_schema();
    let rendered = format!(
        "{}\n",
        serde_json::to_string_pretty(&generated).expect("render the schema")
    );
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(ROBOT_EVENT_SCHEMA_FIXTURE);
    if std::env::var_os("FW_UPDATE_ROBOT_EVENT_SCHEMA").is_some() {
        std::fs::write(&path, &rendered).expect("write the robot event schema");
    }
    let committed = std::fs::read_to_string(&path).expect("read the robot event schema");
    let first_difference = committed
        .lines()
        .zip(rendered.lines())
        .enumerate()
        .find(|(_, (committed, generated))| committed != generated);
    assert!(
        committed == rendered,
        "{ROBOT_EVENT_SCHEMA_FIXTURE} differs from robot_event_json_schema(), first at (line \
         index, (committed, generated)) {first_difference:?}; regenerate it with \
         FW_UPDATE_ROBOT_EVENT_SCHEMA=1 cargo test --test cli_integration \
         robot_event_schema_fixture_is_generated_from_the_robot_catalog"
    );

    let mut unsupported = Vec::new();
    unsupported_schema_keywords(&generated, &mut unsupported);
    assert!(
        unsupported.is_empty(),
        "keywords the test validator would ignore: {unsupported:?}"
    );

    // Every catalog event has a branch, and run_error.code is the whole
    // FwError::error_code() catalog.
    let catalog = franken_whisper::robot::robot_schema_value();
    let events = catalog["events"].as_object().expect("event catalog");
    let branches = generated["oneOf"].as_array().expect("oneOf");
    assert_eq!(branches.len(), events.len());
    for name in events.keys() {
        assert!(
            generated["$defs"][name].is_object(),
            "no definition for {name}"
        );
    }
    let codes: Vec<&str> = franken_whisper::error::ERROR_CODE_CATALOG
        .iter()
        .map(|(code, _)| *code)
        .collect();
    assert_eq!(
        generated["$defs"]["run_error"]["properties"]["code"]["enum"],
        json!(codes)
    );
}

#[test]
fn recoverable_transcript_error_schema_accepts_incomplete_and_rejects_success_claims() {
    use franken_whisper::error::{FwError, RecoverableTranscript, RecoveryStatus};

    let error = FwError::RunIncomplete {
        artifacts: None,
        cause: Box::new(FwError::Storage("fixture persistence failure".to_owned())),
        recovery: Box::new(RecoverableTranscript {
            schema_version: "franken-whisper-recoverable-transcript-v1",
            status: RecoveryStatus::Incomplete,
            run_id: "recovered-run".to_owned(),
            failed_stage: "persist".to_owned(),
            completed_stage: "align".to_owned(),
            backend: "whisper_cpp".to_owned(),
            language: Some("en".to_owned()),
            transcript: "retained words".to_owned(),
            segments: vec![TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.0),
                text: "retained words".to_owned(),
                speaker: None,
                confidence: Some(0.9),
            }],
        }),
    };
    let schema = robot_event_schema_fixture();
    let value = franken_whisper::robot::run_error_value_from_fw(&error);
    assert!(schema_violation(&schema, &schema, &value, "$").is_none());
    let mut invalid = value.clone();
    invalid["recovery"]["status"] = json!("complete");
    assert!(schema_violation(&schema, &schema, &invalid, "$").is_some());
    let mut invalid = value.clone();
    invalid["recovery"]
        .as_object_mut()
        .unwrap()
        .remove("failed_stage");
    assert!(schema_violation(&schema, &schema, &invalid, "$").is_some());
    let mut invalid = value;
    invalid["recovery"]["artifact_paths"] = json!(["temporary.wav"]);
    assert!(schema_violation(&schema, &schema, &invalid, "$").is_some());
}

#[test]
fn checkpoint_reuse_fields_have_typed_optional_robot_schema_entries() {
    let schema = robot_event_schema_fixture();
    let catalog = franken_whisper::robot::robot_schema_value();
    for (event, valid, invalid) in [
        ("run_complete", json!(true), json!("true")),
        ("batch.complete", json!(2), json!(-1)),
    ] {
        let mut record = catalog["events"][event]["example"].clone();
        assert!(schema_violation(&schema, &schema, &record, "$").is_none());
        record["reused"] = valid;
        assert!(schema_violation(&schema, &schema, &record, "$").is_none());
        record["reused"] = invalid;
        assert!(schema_violation(&schema, &schema, &record, "$").is_some());
        record.as_object_mut().unwrap().remove("reused");
        record["unexpected_resume_field"] = json!(true);
        assert!(schema_violation(&schema, &schema, &record, "$").is_some());
    }
}

/// Real `fw robot run` output (single input, batch, error) validates against
/// the committed schema, and the schema rejects a stream that lost a required
/// field, carries an unknown event or field, or is checked against a stale
/// code enum.
#[cfg(unix)]
#[test]
fn real_robot_run_streams_validate_against_the_event_schema() {
    let schema = robot_event_schema_fixture();
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let clips = batch_fixture_clips(dir.path());
    let missing = dir.path().join("missing.wav");
    let run = |inputs: &[&std::path::Path]| {
        let mut args = vec!["robot".to_owned(), "run".to_owned()];
        for input in inputs {
            args.push("--input".to_owned());
            args.push(input.to_str().expect("utf8").to_owned());
        }
        args.extend(["--backend", "whisper-cpp", "--no-persist"].map(str::to_owned));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        run_fw_with_stub(&args, None, &stub_bin, &state_root)
    };

    let single = run(&[&clips[0]]);
    assert_eq!(single.status.code(), Some(0));
    let batch = run(&[&clips[0], &missing, &clips[1]]);
    assert_eq!(batch.status.code(), Some(1));
    let error = run(&[&missing]);
    assert_eq!(error.status.code(), Some(1));

    let mut seen = std::collections::BTreeSet::new();
    for (name, output) in [("single", &single), ("batch", &batch), ("error", &error)] {
        let events = ndjson_lines(output);
        assert!(!events.is_empty(), "{name}: no events");
        let violations = event_schema_violations(&schema, &events);
        assert!(
            violations.is_empty(),
            "{name}: real robot events violate {ROBOT_EVENT_SCHEMA_FIXTURE}:\n{}",
            violations.join("\n")
        );
        for event in &events {
            let kind = event["event"].as_str().expect("event name").to_owned();
            let batched = event.get("batch").is_some();
            seen.insert(format!("{kind}{}", if batched { "+batch" } else { "" }));
        }
    }
    for expected in [
        "run_start",
        "run_start+batch",
        "stage",
        "run_complete",
        "run_complete+batch",
        "run_error",
        "run_error+batch",
        "batch.complete",
    ] {
        assert!(
            seen.contains(expected),
            "no {expected} event was checked: {seen:?}"
        );
    }

    // Planted negatives on the real batch stream.
    let events = ndjson_lines(&batch);
    let find = |kind: &str| {
        events
            .iter()
            .find(|event| event["event"] == kind)
            .unwrap_or_else(|| panic!("no {kind} in the batch stream"))
            .clone()
    };
    let rejects = |event: &serde_json::Value, schema: &serde_json::Value| {
        schema_violation(schema, schema, event, "$").is_some()
    };

    let mut lost_field = find("run_complete");
    lost_field
        .as_object_mut()
        .expect("object")
        .remove("transcript");
    assert!(
        rejects(&lost_field, &schema),
        "a missing required field must fail"
    );

    let mut unknown_event = find("stage");
    unknown_event["event"] = json!("stage_v2");
    assert!(
        rejects(&unknown_event, &schema),
        "an unknown event type must fail"
    );

    let mut unknown_field = find("run_complete");
    unknown_field["surprise"] = json!(true);
    assert!(
        rejects(&unknown_field, &schema),
        "an undescribed run_complete field must fail"
    );

    let run_error = find("run_error");
    assert!(!rejects(&run_error, &schema));
    let mut stale = schema.clone();
    stale["$defs"]["run_error"]["properties"]["code"]["enum"] = json!([
        "FW-ROBOT-EXEC",
        "FW-ROBOT-TIMEOUT",
        "FW-ROBOT-BACKEND",
        "FW-ROBOT-REQUEST",
        "FW-ROBOT-STORAGE",
        "FW-ROBOT-CANCELLED"
    ]);
    assert!(
        rejects(&run_error, &stale),
        "the pre-regeneration FW-ROBOT-* code enum must reject the live run_error {run_error}"
    );
}

/// `fw robot listen`'s confirm lane writes utterance-keyed
/// `transcript.confirm` / `transcript.correct` (no `window_id`). Events from
/// the emitters it uses validate against the schema, as do the
/// speculative-window forms, and a schema that knows only the window form
/// rejects the live ones.
#[test]
fn live_confirm_lane_events_validate_against_the_event_schema() {
    use franken_whisper::robot::{
        listen_transcript_confirm_value, listen_transcript_correct_value,
    };

    let schema = robot_event_schema_fixture();
    let segment = TranscriptionSegment {
        start_sec: Some(0.0),
        end_sec: Some(4.24),
        text: "And so, my fellow Americans, ask not.".to_owned(),
        speaker: None,
        confidence: Some(0.78),
    };
    let live = [
        listen_transcript_confirm_value(
            "run-live",
            9,
            "ts",
            1,
            "large-v3-turbo",
            0.0,
            0.01,
            0,
            812,
        ),
        listen_transcript_correct_value(
            "run-live",
            10,
            "ts",
            1,
            0,
            std::slice::from_ref(&segment),
            "large-v3-turbo",
            0.57,
            0.78,
            5,
            2947,
        ),
    ];
    let catalog = franken_whisper::robot::robot_schema_value();
    let window = [
        catalog["events"]["transcript.confirm"]["example"].clone(),
        catalog["events"]["transcript.correct"]["example"].clone(),
    ];
    let violations = event_schema_violations(&schema, &live);
    assert!(violations.is_empty(), "live confirm lane: {violations:?}");
    let violations = event_schema_violations(&schema, &window);
    assert!(violations.is_empty(), "speculative window: {violations:?}");

    // Planted negatives: the window form alone (the catalog before the live
    // variant) rejects both live events, and a live correct that lost its
    // `utterance_id` matches neither form.
    let mut window_only = schema.clone();
    for name in ["transcript.confirm", "transcript.correct"] {
        let window_form = window_only["$defs"][name]["oneOf"][0].clone();
        assert_eq!(window_form["required"], catalog["events"][name]["required"]);
        window_only["$defs"][name] = window_form;
    }
    assert_eq!(
        event_schema_violations(&window_only, &live).len(),
        2,
        "the window form alone must reject both live events"
    );
    let mut lost_key = live[1].clone();
    lost_key
        .as_object_mut()
        .expect("object")
        .remove("utterance_id");
    assert!(
        schema_violation(&schema, &schema, &lost_key, "$").is_some(),
        "a live transcript.correct without utterance_id must fail"
    );
}

#[cfg(unix)]
#[test]
fn a_call_becomes_a_page_whose_speakers_can_be_named_later() {
    let dir = tempdir().expect("tempdir");
    generate_voiced_wav_without_ffmpeg(&dir.path().join("call.wav"), 500);
    let stub = write_whisper_cpp_stub_binary(dir.path());
    let fw = |args: &[&str]| {
        let output = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
            .current_dir(dir.path())
            .args(args)
            .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub)
            .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
            .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
            .env("FRANKEN_WHISPER_STATE_DIR", dir.path().join("state"))
            .env_remove("FRANKEN_WHISPER_DB")
            .output()
            .expect("run franken_whisper");
        let text = |bytes| String::from_utf8(bytes).expect("UTF-8 output");
        let (stdout, stderr) = (text(output.stdout), text(output.stderr));
        assert!(output.status.success(), "{args:?}: {stdout}{stderr}");
        (stdout, stderr)
    };
    let transcribe = [
        "transcribe",
        "--input",
        "call.wav",
        "--no-diarize",
        "--backend",
        "whisper-cpp",
    ];
    let transcript = "[00:00:00.000 --> 00:00:00.500]  [SPEAKER_00] stub transcript\n";
    let page = |title: &str, speaker: &str| {
        format!("# {title}\n\n**{speaker}** *(0:00)*: stub transcript\n")
    };
    let read = |name: &str| std::fs::read_to_string(dir.path().join(name)).expect("page");

    let (stdout, stderr) = fw(&[&transcribe[..], &["--output-md"]].concat());
    assert_eq!(stdout, transcript);
    assert_eq!(read("call.md"), page("call", "SPEAKER_00"));
    let after = |start: &str| stderr.lines().find_map(|line| line.strip_prefix(start));
    assert!(after("Wrote ").is_some_and(|path| path.ends_with("/call.md")));
    let run_id = after("Saved as run ").expect("run ID");

    let export = ["runs", "--id", run_id, "--export", "md"];
    let names = [
        "--output-prefix",
        "named",
        "--speaker-name",
        "SPEAKER_00=Ann",
    ];
    fw(&[&export[..], &names].concat());
    assert_eq!(read("named.md"), page("named", "Ann"));

    // Nothing was written or saved, so nothing is announced.
    let (stdout, stderr) = fw(&[&transcribe[..], &["--no-persist"]].concat());
    assert_eq!(stdout, transcript);
    assert!(
        !stderr.contains("Wrote ") && !stderr.contains("Saved "),
        "{stderr}"
    );
}

#[cfg(unix)]
#[test]
fn every_completed_run_writes_the_replay_pack_asked_for() {
    let dir = tempdir().expect("tempdir");
    generate_voiced_wav_without_ffmpeg(&dir.path().join("one.wav"), 500);
    generate_voiced_wav_without_ffmpeg(&dir.path().join("two.wav"), 250);
    let stub = write_whisper_cpp_stub_binary(dir.path());
    let fw = |command: &[&str], inputs: &[&str], packs: &str| {
        let mut process = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"));
        process.current_dir(dir.path()).args(command).args([
            "--no-diarize",
            "--no-persist",
            "--backend",
            "whisper-cpp",
            "--prompt",
            "Zurich",
            "--replay-pack",
            packs,
        ]);
        for &input in inputs {
            process.args(["--input", input]);
        }
        process
            .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub)
            .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
            .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
            .env("FRANKEN_WHISPER_STATE_DIR", dir.path().join("state"))
            .output()
            .expect("run franken_whisper")
    };
    let read = |run_id: &serde_json::Value, name: &str| -> serde_json::Value {
        let run_id = run_id.as_str().expect("run ID");
        let path = dir.path().join("packs/new").join(run_id).join(name);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        serde_json::from_str(&text).expect("JSON")
    };
    let count = || {
        std::fs::read_dir(dir.path().join("packs/new"))
            .expect("packs")
            .count()
    };

    // For a person: the folder is named after the transcript.
    let output = fw(&["transcribe"], &["one.wav"], "packs/new");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let folder = stderr
        .lines()
        .find_map(|line| line.strip_prefix("Wrote packs/new/"))
        .expect("the pack's folder");
    let first = serde_json::json!(folder);
    assert_eq!(read(&first, "manifest.json")["run_id"], first);
    assert_eq!(
        read(&first, "env.json")["franken_whisper_version"],
        env!("CARGO_PKG_VERSION")
    );
    let request = &read(&first, "repro.lock")["request"];
    assert_eq!(request["input"]["path"], "one.wav");
    assert_eq!(request["backend_params"]["prompt"], "Zurich");
    assert_eq!(
        read(&first, "tolerance_manifest.json")["segment_count"],
        read(&first, "manifest.json")["segment_count"]
    );

    // A batch: one folder per input, and the same audio has the same hash.
    let output = fw(
        &["transcribe", "--json"],
        &["one.wav", "two.wav"],
        "packs/new",
    );
    let records = ndjson_lines(&output);
    assert_eq!(records.len(), 2, "{records:?}");
    let hash =
        |run_id: &serde_json::Value| read(run_id, "manifest.json")["input_content_hash"].clone();
    assert!(hash(&first).is_string());
    assert_eq!(hash(&records[0]["report"]["run_id"]), hash(&first));
    assert_ne!(hash(&records[1]["report"]["run_id"]), hash(&first));
    assert_eq!(count(), 3);

    // For an agent: one run and a batch.
    let output = fw(&["robot", "run"], &["one.wav"], "packs/new");
    let events = ndjson_lines(&output);
    let last = events.last().expect("run_complete");
    assert_eq!(last["event"], "run_complete");
    let robot = read(&last["run_id"], "manifest.json");
    assert_eq!(robot["run_id"], last["run_id"]);
    // The same result, whichever command made it.
    assert!(robot["result_hash"].is_string());
    assert_eq!(
        robot["result_hash"],
        read(&first, "manifest.json")["result_hash"]
    );
    fw(&["robot", "run"], &["one.wav", "two.wav"], "packs/new");
    assert_eq!(count(), 6);

    // A folder that cannot be made is refused before any work.
    let refused: [(&[&str], &[&str]); 4] = [
        (&["transcribe", "--json"], &["one.wav"]),
        (&["transcribe", "--json"], &["one.wav", "two.wav"]),
        (&["robot", "run"], &["one.wav"]),
        (&["robot", "run"], &["one.wav", "two.wav"]),
    ];
    for (command, inputs) in refused {
        let output = fw(command, inputs, "one.wav/packs");
        assert_eq!(output.status.code(), Some(1));
        let events = ndjson_lines(&output);
        let last = events.last().expect("run_error");
        assert_eq!(last["code"], "FW-INVALID-REQUEST", "{events:?}");
        assert!(last.to_string().contains("--replay-pack"), "{last}");
        assert!(events.iter().all(|event| event["event"] != "stage"));
    }
}

#[cfg(unix)]
#[test]
fn transcript_exports_preserve_input_lists_and_recordings_before_asr() {
    let dir = tempdir().expect("tempdir");
    let recordings = dir.path().join("recordings");
    std::fs::create_dir(&recordings).expect("recordings directory");
    for name in ["earlier.wav", "interview.wav"] {
        generate_voiced_wav_without_ffmpeg(&recordings.join(name), 250);
    }
    let list = dir.path().join("interview.txt");
    let contents = "recordings/earlier.wav\nrecordings/interview.wav\n";
    std::fs::write(&list, contents).expect("input list");
    let stub = write_whisper_cpp_stub_binary(dir.path());
    let run = |args: &[&str]| {
        ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
            .current_dir(dir.path())
            .args([
                "transcribe",
                "--no-diarize",
                "--no-persist",
                "--backend",
                "whisper-cpp",
                "--json",
            ])
            .args(args)
            .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub)
            .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
            .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
            .env("FRANKEN_WHISPER_STATE_DIR", dir.path().join("state"))
            .output()
            .expect("run franken_whisper")
    };
    let assert_collision = |output: std::process::Output| {
        assert_eq!(output.status.code(), Some(1));
        let events = ndjson_lines(&output);
        assert_eq!(events.len(), 1, "{events:?}");
        assert_eq!(events[0]["event"], "run_error");
        assert_eq!(events[0]["code"], "FW-INVALID-REQUEST");
        assert!(
            events[0]
                .to_string()
                .contains("would overwrite protected file"),
            "{events:?}"
        );
    };

    assert_collision(run(&["--inputs-from", "interview.txt", "--output-txt"]));
    assert_eq!(std::fs::read_to_string(&list).unwrap(), contents);
    assert!(
        !dir.path().join("earlier.txt").exists(),
        "validate the entire batch before starting"
    );

    // A WAV container can use a transcript extension. Both names refer to the
    // same recording even when the selected input is a symbolic link.
    let recording = dir.path().join("session.srt");
    generate_voiced_wav_without_ffmpeg(&recording, 250);
    let audio = std::fs::read(&recording).unwrap();
    std::os::unix::fs::symlink(&recording, recordings.join("session.wav")).unwrap();
    assert_collision(run(&["--input", "recordings/session.wav", "--output-srt"]));
    assert_eq!(std::fs::read(&recording).unwrap(), audio);

    // Identical basenames in different directories are legitimate, and an
    // existing unrelated transcript at the destination can still be replaced.
    std::fs::rename(&list, recordings.join("interview.txt")).unwrap();
    std::fs::write(&list, "old transcript").unwrap();
    let output = run(&["--inputs-from", "recordings/interview.txt", "--output-txt"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(ndjson_lines(&output).len(), 2);
    assert_ne!(std::fs::read_to_string(&list).unwrap(), "old transcript");
    assert_eq!(
        std::fs::read_to_string(recordings.join("interview.txt")).unwrap(),
        contents
    );
}

#[cfg(unix)]
#[test]
fn batch_empty_and_stdin_lists() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_checksum_stub_binary(dir.path());
    let clips = batch_fixture_clips(dir.path());

    // An empty list is a successful empty batch: no records, exit 0.
    let empty = dir.path().join("empty.txt");
    std::fs::write(&empty, "\n\n").expect("write empty list");
    let output = run_fw_with_stub(
        &[
            "transcribe",
            "--inputs-from",
            empty.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        None,
        &stub_bin,
        &state_root,
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty(), "no inputs, no records");

    // Robot mode still terminates the (empty) stream with batch.complete.
    let output = run_fw_with_stub(
        &[
            "robot",
            "run",
            "--inputs-from",
            "-",
            "--backend",
            "whisper-cpp",
            "--no-persist",
        ],
        Some(b""),
        &stub_bin,
        &state_root,
    );
    assert!(output.status.success());
    let events = ndjson_lines(&output);
    assert_eq!(events.len(), 1, "{events:#?}");
    assert_eq!(events[0]["event"], "batch.complete");
    assert_eq!(events[0]["total"], 0);
    assert_eq!(events[0]["status"], "ok");
    assert!(
        events[0].get("code").is_none(),
        "an ok batch carries no code"
    );

    // A one-path stdin list is still batch mode: one NDJSON record.
    let list = format!("{}\r\n", clips[0].display());
    let output = run_fw_with_stub(
        &[
            "transcribe",
            "--inputs-from",
            "-",
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--json",
        ],
        Some(list.as_bytes()),
        &stub_bin,
        &state_root,
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let records = ndjson_lines(&output);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["status"], "ok");
    assert_eq!(records[0]["input"], clips[0].to_str().expect("utf8"));
}

#[cfg(unix)]
#[test]
fn batch_human_output_prints_each_transcript_under_its_input() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_checksum_stub_binary(dir.path());
    let clips = batch_fixture_clips(dir.path());
    let output = run_fw_with_stub(
        &[
            "transcribe",
            "--input",
            clips[0].to_str().expect("utf8"),
            "--input",
            clips[1].to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
        ],
        None,
        &stub_bin,
        &state_root,
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
    let first = stdout
        .find(&format!("==> {} <==", clips[0].display()))
        .expect("first header");
    let second = stdout
        .find(&format!("==> {} <==", clips[1].display()))
        .expect("second header");
    assert!(first < second, "inputs print in order:\n{stdout}");
    assert!(
        stdout.contains("clip"),
        "transcripts are printed:\n{stdout}"
    );
}

/// A whisper.cpp bridge stub that appends one line to `$FW_TEST_STUB_CALL_LOG`
/// per transcription call (one with `-f`; probes are not logged) and answers
/// the first at once but blocks every later one, so a test can interrupt a
/// batch while its last input is running. With `$FW_TEST_STUB_BLOCK_ONLY_CALL`
/// set to N it blocks only the Nth call and answers the others at once.
#[cfg(unix)]
fn write_whisper_cpp_blocking_stub_binary(dir: &std::path::Path) -> PathBuf {
    link_tracked_stub(
        dir,
        "whisper_cpp_blocking_stub.sh",
        "whisper_cpp_blocking_stub.sh",
    )
}

#[cfg(unix)]
#[test]
fn batch_interrupted_during_its_last_input_reports_cancelled() {
    // Ctrl+C while the LAST input runs: every input was attempted, the
    // interrupted one fails with FW-CANCELLED and the process exits 130.
    // batch.complete must agree with that exit status (cancelled /
    // FW-CANCELLED), not report an `incomplete` batch, whose documented
    // exit status is 1.
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let call_log = dir.path().join("stub-calls.log");
    let stub_bin = write_whisper_cpp_blocking_stub_binary(dir.path());
    let clips = batch_fixture_clips(dir.path());
    let mut child = ProcessCommand::new(env!("CARGO_BIN_EXE_franken_whisper"))
        .args([
            "robot",
            "run",
            "--input",
            clips[0].to_str().expect("utf8"),
            "--input",
            clips[1].to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--no-diarize",
        ])
        .env("FRANKEN_WHISPER_WHISPER_CPP_BIN", &stub_bin)
        .env("FRANKEN_WHISPER_NATIVE_EXECUTION", "0")
        .env("FRANKEN_WHISPER_BRIDGE_NATIVE_RECOVERY", "0")
        .env("FRANKEN_WHISPER_STATE_DIR", &state_root)
        .env("FW_TEST_STUB_CALL_LOG", &call_log)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn franken_whisper robot batch");

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        let calls = std::fs::read_to_string(&call_log)
            .map(|log| log.lines().count())
            .unwrap_or(0);
        if calls >= 2 {
            break;
        }
        if let Some(status) = child.try_wait().expect("inspect robot batch") {
            let output = child.wait_with_output().expect("collect early exit");
            panic!(
                "robot batch exited as {status} before its last input started; stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        if std::time::Instant::now() >= deadline {
            child.kill().expect("terminate stalled robot batch");
            let output = child.wait_with_output().expect("collect stalled batch");
            panic!(
                "the last batch input never reached the bridge; stdout={} stderr={}",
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
    assert!(signal_status.success(), "deliver SIGINT to the robot batch");
    let output = child
        .wait_with_output()
        .expect("reap interrupted robot batch");
    assert_eq!(
        output.status.code(),
        Some(130),
        "an interrupted batch exits 130; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );

    let events = ndjson_lines(&output);
    let errors: Vec<&serde_json::Value> = events
        .iter()
        .filter(|event| event["event"] == "run_error")
        .collect();
    assert_eq!(errors.len(), 1, "{events:#?}");
    assert_eq!(
        errors[0]["batch"]["index"], 1,
        "the last input was interrupted"
    );
    assert_eq!(errors[0]["code"], "FW-CANCELLED");

    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["event"], "batch.complete", "{events:#?}");
    assert_eq!(terminal["succeeded"], 1);
    assert_eq!(terminal["failed"], 1);
    assert_eq!(terminal["skipped"], 0);
    assert_eq!(
        terminal["status"], "cancelled",
        "exit 130 is a cancelled batch, not an incomplete one: {terminal}"
    );
    assert_eq!(terminal["code"], "FW-CANCELLED", "{terminal}");
}

#[cfg(unix)]
#[test]
fn batch_level_robot_failure_opens_with_run_start_like_a_single_run() {
    // The robot contract: a semantically invalid request emits run_start
    // followed by the terminal run_error. A batch whose shared flags are
    // invalid fails before any input runs, so its stream is exactly that
    // pair, untagged (no `batch` object) and without batch.complete.
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_checksum_stub_binary(dir.path());
    let clips = batch_fixture_clips(dir.path());
    let hints = dir.path().join("hints.json");
    std::fs::write(&hints, "[]").expect("write speaker hints");
    for invalid in [
        vec!["--speaker-hints", hints.to_str().expect("utf8")],
        vec!["--inputs-from", "/nonexistent/fw-batch-list.txt"],
    ] {
        let mut args = vec![
            "robot",
            "run",
            "--input",
            clips[0].to_str().expect("utf8"),
            "--input",
            clips[1].to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
        ];
        args.extend(&invalid);
        let output = run_fw_with_stub(&args, None, &stub_bin, &state_root);
        assert_eq!(output.status.code(), Some(1), "{invalid:?}");
        let events = ndjson_lines(&output);
        assert_eq!(events.len(), 2, "{invalid:?}: {events:#?}");
        assert_eq!(events[0]["event"], "run_start", "{invalid:?}: {events:#?}");
        assert!(events[0].get("batch").is_none(), "{invalid:?}");
        assert_eq!(events[1]["event"], "run_error", "{invalid:?}");
        assert_eq!(events[1]["code"], "FW-INVALID-REQUEST", "{invalid:?}");
        assert!(events[1].get("batch").is_none(), "{invalid:?}");
    }
}

/// A panic inside one batch input's run is that input's error, in
/// `fw transcribe --json` and `fw robot run` alike: the input reports
/// FW-CONTRACT-VIOLATION, the inputs after it still run (and still equal their
/// single-input runs), and the process exits 1 (bd-batch-panic-isolation-p7fa).
/// The panic comes from the debug-only `FRANKEN_WHISPER_TEST_PANIC_INPUT_STEM`
/// hook, which release builds compile out, so the test exists only where the
/// hook does.
#[cfg(all(unix, debug_assertions))]
#[test]
fn batch_isolates_a_panicking_input_in_both_commands() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_checksum_stub_binary(dir.path());
    let clips = batch_fixture_clips(dir.path());
    let singles: Vec<serde_json::Value> = [&clips[0], &clips[2]]
        .into_iter()
        .map(|clip| single_run_result(clip, &stub_bin, &state_root))
        .collect();
    let panic_env = [("FRANKEN_WHISPER_TEST_PANIC_INPUT_STEM", "b")];
    let batch_args = |command: &[&'static str]| {
        let mut args: Vec<&str> = command.to_vec();
        for clip in &clips {
            args.push("--input");
            args.push(clip.to_str().expect("utf8"));
        }
        args.extend(["--backend", "whisper-cpp", "--no-persist"]);
        args
    };

    let output = run_fw_with_stub_env(
        &batch_args(&["transcribe", "--json"]),
        &panic_env,
        None,
        &stub_bin,
        &state_root,
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a panicking input fails only itself; the batch exits 1\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("batch incomplete: 1 of 3 inputs failed"),
        "{stderr}"
    );
    let records = ndjson_lines(&output);
    assert_eq!(records.len(), 3, "one record per input: {records:#?}");
    assert_eq!(records[1]["status"], "error", "{records:#?}");
    assert_eq!(records[1]["error"]["code"], "FW-CONTRACT-VIOLATION");
    let panic_message = records[1]["error"]["message"]
        .as_str()
        .expect("error message")
        .to_owned();
    assert!(
        panic_message.contains("panicked") && panic_message.contains("injected test panic"),
        "the record names the panic: {panic_message}"
    );
    for (record, single) in [(&records[0], &singles[0]), (&records[2], &singles[1])] {
        assert_eq!(record["status"], "ok", "{record:#?}");
        assert_eq!(&comparable_result(&record["report"]["result"]), single);
    }

    let output = run_fw_with_stub_env(
        &batch_args(&["robot", "run"]),
        &panic_env,
        None,
        &stub_bin,
        &state_root,
    );
    assert_eq!(output.status.code(), Some(1));
    let events = ndjson_lines(&output);
    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["event"], "batch.complete", "{events:#?}");
    assert_eq!(terminal["succeeded"], 2);
    assert_eq!(terminal["failed"], 1);
    assert_eq!(terminal["skipped"], 0);
    assert_eq!(terminal["status"], "incomplete");
    assert_eq!(terminal["code"], "FW-BATCH-INCOMPLETE");
    let errors: Vec<&serde_json::Value> = events
        .iter()
        .filter(|event| event["event"] == "run_error")
        .collect();
    assert_eq!(errors.len(), 1, "{events:#?}");
    assert_eq!(errors[0]["batch"]["index"], 1);
    assert_eq!(errors[0]["code"], "FW-CONTRACT-VIOLATION");
    assert_eq!(
        errors[0]["message"], panic_message,
        "both commands report the same error for the same panic"
    );
    let completes: Vec<&serde_json::Value> = events
        .iter()
        .filter(|event| event["event"] == "run_complete")
        .collect();
    assert_eq!(completes.len(), 2, "{events:#?}");
    for (complete, single) in completes.into_iter().zip(&singles) {
        assert_eq!(&comparable_result(complete), single);
    }
}

/// `--timeout` bounds each batch input separately, as `--help`, the README
/// and `fw capabilities` say (bd-batch-timeout-scope-gbyf): the input whose
/// bridge call hangs fails on its own when its budget runs out, and the input
/// after it starts with a fresh budget and succeeds. Under a whole-batch
/// deadline the last input would start with the budget already spent.
#[cfg(unix)]
#[test]
fn batch_timeout_bounds_each_input_separately() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let call_log = dir.path().join("stub-calls.log");
    let stub_bin = write_whisper_cpp_blocking_stub_binary(dir.path());
    let clips = batch_fixture_clips(dir.path());
    // Only the hung input should reach this limit. The others take well under a
    // second, but a busy host can stretch that a lot (bd-e60p).
    let mut args = vec!["transcribe", "--json", "--timeout", "20"];
    for clip in &clips {
        args.push("--input");
        args.push(clip.to_str().expect("utf8"));
    }
    args.extend(["--backend", "whisper-cpp", "--no-persist"]);

    let started = std::time::Instant::now();
    let output = run_fw_with_stub_env(
        &args,
        &[
            ("FW_TEST_STUB_CALL_LOG", call_log.to_str().expect("utf8")),
            ("FW_TEST_STUB_BLOCK_ONLY_CALL", "2"),
        ],
        None,
        &stub_bin,
        &state_root,
    );
    let elapsed = started.elapsed();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "stderr:\n{stderr}");
    let records = ndjson_lines(&output);
    let statuses: Vec<&str> = records
        .iter()
        .map(|record| record["status"].as_str().unwrap_or("?"))
        .collect();
    assert_eq!(
        statuses,
        ["ok", "error", "ok"],
        "only the hung input fails; the next one gets its own budget: {records:#?}"
    );
    assert!(
        records[1]["error"]["code"]
            .as_str()
            .is_some_and(|code| code.starts_with("FW-")),
        "{records:#?}"
    );
    assert!(
        elapsed < std::time::Duration::from_secs(50),
        "the hung bridge call ends at its input's deadline, not after its 60 s sleep: {elapsed:?}"
    );
}

// ---------------------------------------------------------------------------
// --threads beyond the usable CPUs (bd-threads-unclamped-pools-never-retired-7kuk)
// ---------------------------------------------------------------------------

/// The width fw computes on when `--threads` asks for more CPUs than this
/// process may use: the test process and the fw child share affinity mask
/// and cgroup, so they see the same count.
#[cfg(unix)]
fn usable_cpus_of_this_process() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
}

/// A human `transcribe` warns on stderr and runs, on every backend, at the
/// usable CPU count; a `--threads` within it is taken as given, silently.
#[cfg(unix)]
#[test]
fn transcribe_threads_beyond_the_usable_cpus_warns_and_is_clamped() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let input = dir.path().join("threads-clamp.wav");
    generate_voiced_wav_without_ffmpeg(&input, 250);
    let usable = usable_cpus_of_this_process();
    let run = |threads: &str| {
        run_fw_with_stub(
            &[
                "transcribe",
                "--input",
                input.to_str().expect("utf8"),
                "--backend",
                "whisper-cpp",
                "--no-persist",
                "--json",
                "--threads",
                threads,
            ],
            None,
            &stub_bin,
            &state_root,
        )
    };
    let warning = format!(
        "--threads 100000 exceeds the {usable} CPUs this process may use; computing on {usable} threads"
    );

    let output = run("100000");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr
            .lines()
            .any(|line| line == format!("warning: {warning}")),
        "stderr must carry the clamp warning:\n{stderr}"
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON report");
    assert_eq!(
        report["request"]["backend_params"]["threads"],
        json!(usable)
    );
    assert!(
        report["warnings"]
            .as_array()
            .expect("warnings")
            .iter()
            .any(|value| value == &json!(warning)),
        "{report:#}"
    );

    let within = usable.to_string();
    let output = run(&within);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr:\n{stderr}");
    assert!(!stderr.contains("CPUs this process may use"), "{stderr}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON report");
    assert_eq!(
        report["request"]["backend_params"]["threads"],
        json!(usable)
    );
}

/// Robot mode carries the clamp in-band: an `orchestration.threads_clamped`
/// stage event and a `run_complete` warning, nothing on stderr.
#[cfg(unix)]
#[test]
fn robot_run_threads_beyond_the_usable_cpus_emits_a_warning_event() {
    let dir = tempdir().expect("tempdir");
    let state_root = dir.path().join("state");
    let stub_bin = write_whisper_cpp_stub_binary(dir.path());
    let input = dir.path().join("threads-clamp-robot.wav");
    generate_voiced_wav_without_ffmpeg(&input, 250);
    let usable = usable_cpus_of_this_process();

    let output = run_fw_with_stub(
        &[
            "robot",
            "run",
            "--input",
            input.to_str().expect("utf8"),
            "--backend",
            "whisper-cpp",
            "--no-persist",
            "--threads",
            "100000",
        ],
        None,
        &stub_bin,
        &state_root,
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr:\n{stderr}");
    assert!(!stderr.contains("CPUs this process may use"), "{stderr}");
    let lines = ndjson_lines(&output);
    let clamped: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["event"] == "stage" && line["code"] == "orchestration.threads_clamped")
        .collect();
    assert_eq!(clamped.len(), 1, "{lines:#?}");
    assert_eq!(clamped[0]["payload"]["requested_threads"], json!(100_000));
    assert_eq!(clamped[0]["payload"]["effective_threads"], json!(usable));
    let complete = lines
        .iter()
        .find(|line| line["event"] == "run_complete")
        .expect("run_complete");
    assert!(
        complete["warnings"]
            .as_array()
            .expect("warnings")
            .iter()
            .any(|value| value
                .as_str()
                .is_some_and(|text| text.contains("--threads 100000 exceeds"))),
        "{complete:#}"
    );
}
