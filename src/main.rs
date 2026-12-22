// The CLI promises per-input panic isolation and terminal robot events. Rust
// abort builds bypass those recovery boundaries, including worker joins.
#[cfg(panic = "abort")]
compile_error!("fw requires panic = \"unwind\" for batch isolation and robot error recovery");

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use clap::Parser;
use franken_whisper::cli;
use franken_whisper::cli::{
    Cli, Command, ControlFrameKind, DifferentialOracleCommand, PublicCorpusCommand, PullModelArg,
    ReviewOutputFormat, RobotCommand, RobotDocsCommand, RunsOutputFormat, ShutdownController,
    SyncCommand, TtyAudioCommand, TtyAudioControlCommand, TuiCommand,
};
use franken_whisper::logging::ProgressLine;
use franken_whisper::model::{StoredRunDetails, StreamedRunEvent};
use franken_whisper::robot::{
    BatchItem, BatchTally, backends_discovery_value, batch_complete_value, batch_error_value,
    batch_result_value, build_backends_report, build_health_report, emit_batch_record,
    emit_event_value, emit_health_report, emit_pretty_run_report, emit_robot_batch_complete,
    emit_robot_batch_error, emit_robot_batch_reused, emit_robot_batch_start, emit_robot_complete,
    emit_robot_error_from_fw, emit_robot_stage, emit_robot_start, listen_device_value,
    require_stdout_reader, robot_schema_value, routing_decision_line,
    routing_history_complete_value, run_error_value_from_fw,
};
use franken_whisper::storage::RunStore;
use franken_whisper::tty_audio;
use franken_whisper::{
    BatchTranscriber, FrankenWhisperEngine, FwError, FwResult, RunCancel, RunReport,
    TranscribeRequest,
};

/// Write command output. std's `print!` panics once the reader has closed the
/// pipe, as `fw robot schema | head` does; that exits 1 here without a message,
/// like a robot stream whose reader is gone.
fn write_stdout(text: std::fmt::Arguments<'_>) {
    use std::io::Write as _;

    if let Err(error) = std::io::stdout().write_fmt(text) {
        if error.kind() != std::io::ErrorKind::BrokenPipe {
            eprintln!("error: cannot write to stdout: {error}");
        }
        std::process::exit(1);
    }
}

// Every print in this binary goes through `write_stdout`.
macro_rules! print {
    ($($arg:tt)*) => { write_stdout(format_args!($($arg)*)) };
}
macro_rules! println {
    () => { write_stdout(format_args!("\n")) };
    ($($arg:tt)*) => { write_stdout(format_args!("{}\n", format_args!($($arg)*))) };
}

pub(crate) fn main() {
    franken_whisper::logging::init();

    // bd-38c.6: Install graceful Ctrl+C shutdown handler.
    if let Err(e) = ShutdownController::install(None) {
        tracing::warn!("failed to install Ctrl+C handler: {e}");
    }

    let cli = parse_cli();
    let machine_output = command_uses_machine_output(&cli.command);
    let is_sortformer = matches!(cli.command, Command::SortformerDiarize(_));

    if let Err(error) = run(cli) {
        if is_sortformer {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "schema_version": "sortformer-diarization-v1",
                    "certification": franken_whisper::sortformer_conformance::SORTFORMER_CERTIFICATION_STATUS,
                    "status": "error",
                    "code": error.error_code(),
                    "message": "native Sortformer diarization failed",
                    "local_paths_emitted": false,
                }))
                .expect("the fixed Sortformer error envelope must serialize")
            );
        }
        // If shutdown was triggered via Ctrl+C, exit with signal code.
        if ShutdownController::is_shutting_down() {
            if !machine_output {
                eprintln!("interrupted");
            }
            std::process::exit(ShutdownController::signal_exit_code());
        }
        if !machine_output {
            eprintln!("error: {error}");
        }
        std::process::exit(1);
    }

    // If we completed but Ctrl+C was pressed (e.g. during finalization),
    // use the signal exit code.
    if ShutdownController::is_shutting_down() {
        std::process::exit(ShutdownController::signal_exit_code());
    }
}

/// Parse Clap under program control so a syntactically invalid `robot`
/// invocation still emits one path-free JSON error object instead of human
/// prose on stderr. Other commands retain Clap's normal, high-quality errors.
fn parse_cli() -> Cli {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    let command = args.get(1).and_then(|arg| arg.to_str());
    let robot_intent = command.is_some_and(|arg| matches!(arg, "robot" | "agent"));
    let tty_listen_intent = robot_intent
        && args.get(2).and_then(|arg| arg.to_str()) == Some("listen")
        && args.iter().skip(3).any(|arg| arg == "--tty-frames");
    let sortformer_intent =
        command.is_some_and(|arg| matches!(arg, "sortformer-diarize" | "sortformer"));
    let json_pull_intent = command == Some("pull")
        && args
            .iter()
            .skip(2)
            .any(|arg| arg.to_str() == Some("--json"));
    match Cli::try_parse_from(&args) {
        Ok(cli) => cli,
        Err(error)
            if robot_intent
                && !matches!(
                    error.kind(),
                    clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
                ) =>
        {
            let value = serde_json::json!({
                "event": "run_error",
                "schema_version": franken_whisper::robot::ROBOT_SCHEMA_VERSION,
                "code": "FW-INVALID-REQUEST",
                "message": format!(
                    "invalid robot command-line arguments{}; run `fw robot --help` or the selected subcommand with `--help`",
                    rejected_arguments(&error, &args)
                ),
                "clap_error_kind": format!("{:?}", error.kind()),
            });
            if tty_listen_intent {
                if let Ok(mut output) = tty_audio::ListenFrameWriter::new(
                    std::io::stdout().lock(),
                    tty_audio::TRANSCRIPT_PROTOCOL_VERSION,
                ) {
                    let _ = output.emit_event(value);
                    let _ = output.finish(tty_audio::SessionCloseReason::Error);
                }
            } else {
                println!(
                    "{}",
                    serde_json::to_string(&value)
                        .expect("the fixed robot parse-error envelope must serialize")
                );
            }
            std::process::exit(error.exit_code());
        }
        Err(error)
            if sortformer_intent
                && !matches!(
                    error.kind(),
                    clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
                ) =>
        {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "schema_version": "sortformer-diarization-v1",
                    "certification": franken_whisper::sortformer_conformance::SORTFORMER_CERTIFICATION_STATUS,
                    "status": "error",
                    "code": "FW-INVALID-REQUEST",
                    "message": format!(
                        "invalid native Sortformer command-line arguments{}; run `fw sortformer-diarize --help`",
                        rejected_arguments(&error, &args)
                    ),
                    "clap_error_kind": format!("{:?}", error.kind()),
                    "local_paths_emitted": false,
                }))
                .expect("the fixed Sortformer parse-error envelope must serialize")
            );
            std::process::exit(error.exit_code());
        }
        Err(error)
            if json_pull_intent
                && !matches!(
                    error.kind(),
                    clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
                ) =>
        {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "schema_version": "franken-whisper-model-pull-v2",
                    "command": "pull",
                    "model": null,
                    "status": "error",
                    "code": "FW-INVALID-REQUEST",
                    "message": format!(
                        "invalid model-pull command-line arguments{}; run `fw pull --help`",
                        rejected_arguments(&error, &args)
                    ),
                    "clap_error_kind": format!("{:?}", error.kind()),
                    "local_paths_emitted": false,
                }))
                .expect("the fixed model-pull parse-error envelope must serialize")
            );
            std::process::exit(error.exit_code());
        }
        Err(error) => error.exit(),
    }
}

/// What Clap objected to, in the command's own vocabulary. Anything the caller
/// typed could be private, so an unknown option is given by its place in `args`,
/// where the program itself is 0.
fn rejected_arguments(error: &clap::Error, args: &[std::ffi::OsString]) -> String {
    use clap::error::{ContextKind, ContextValue, ErrorKind};

    let listed = |kind| match error.get(kind) {
        Some(ContextValue::String(value)) => std::slice::from_ref(value),
        Some(ContextValue::Strings(values)) => values.as_slice(),
        _ => &[],
    };
    let rejected = listed(ContextKind::InvalidArg);
    if error.kind() == ErrorKind::UnknownArgument {
        let Some(typed) = rejected.first().filter(|typed| typed.starts_with('-')) else {
            return ": a value was given without its option".to_owned();
        };
        let place = args.iter().position(|arg| {
            arg.as_encoded_bytes()
                .strip_prefix(typed.as_bytes())
                .is_some_and(|rest| matches!(rest, [] | [b'=', ..]))
        });
        let mut text = match place {
            Some(place) => format!(": argument {place} is not an option of this command"),
            None => ": unknown option".to_owned(),
        };
        if let [suggestion] = listed(ContextKind::SuggestedArg) {
            text.push_str(&format!(" (did you mean `{suggestion}`?)"));
        }
        return text;
    }
    if rejected.is_empty() {
        return String::new();
    }
    let options: Vec<String> = rejected
        .iter()
        .chain(listed(ContextKind::PriorArg))
        .map(|name| format!("`{name}`"))
        .collect();
    let problem = match error.kind() {
        ErrorKind::MissingRequiredArgument => "missing",
        ErrorKind::ArgumentConflict => "conflicting",
        _ => "invalid value for",
    };
    let mut text = format!(": {problem} {}", options.join(", "));
    let accepted = listed(ContextKind::ValidValue);
    if !accepted.is_empty() {
        text.push_str(&format!(" (accepts {})", accepted.join(", ")));
    }
    text
}

fn command_uses_machine_output(command: &Command) -> bool {
    match command {
        Command::Robot { .. } => true,
        Command::Transcribe(args) => args.json,
        Command::Review(args) => args.format != ReviewOutputFormat::Text,
        Command::TtyAudio {
            command: TtyAudioCommand::DecodeTranscript,
        } => true,
        Command::Capabilities(args) => args.json,
        Command::Models(args) => args.json,
        Command::Pull(args) => args.json,
        Command::SortformerDiarize(_) => true,
        Command::ComparisonWorker => true,
        Command::ComparisonCancelProbe(_) => true,
        Command::Doctor(args) => args.json,
        _ => false,
    }
}

fn sortformer_audio_duration_ms(sample_count: usize) -> FwResult<u64> {
    let samples = u64::try_from(sample_count).map_err(|_| {
        FwError::InvalidRequest("native Sortformer sample count exceeds u64".to_owned())
    })?;
    let sample_rate = u64::try_from(
        franken_whisper::sortformer_inference::SORTFORMER_SAMPLE_RATE_HZ,
    )
    .map_err(|_| FwError::InvalidRequest("native Sortformer sample rate exceeds u64".to_owned()))?;
    samples
        .checked_mul(1_000)
        .ok_or_else(|| {
            FwError::InvalidRequest("native Sortformer audio duration overflows u64".to_owned())
        })
        .map(|milliseconds| milliseconds.div_ceil(sample_rate))
}

fn run_robot_listen(args: franken_whisper::cli::ListenArgs) -> FwResult<()> {
    let stdout = std::io::stdout();
    let mut framed = if args.tty_frames {
        Some(tty_audio::ListenFrameWriter::new(
            stdout.lock(),
            tty_audio::TRANSCRIPT_PROTOCOL_VERSION,
        )?)
    } else {
        None
    };
    let mut emit = |value: serde_json::Value| match framed.as_mut() {
        Some(writer) => writer.emit_event(value),
        None => emit_event_value(&value),
    };
    let result = (|| {
        if args.list_devices {
            for device in franken_whisper::capture::enumerate_input_devices()? {
                emit(listen_device_value(&device))?;
            }
            return Ok(false);
        }

        let config = args.to_listen_config()?;
        // main() already installed Ctrl-C. Capture and decoding use exactly
        // the ordinary driver; only its event sink differs for a TTY relay.
        franken_whisper::listen::run_listen_session(
            &config,
            &mut emit,
            &ShutdownController::is_shutting_down,
        )
    })();
    match result {
        Ok(cancelled) => {
            if let Some(writer) = framed.as_mut() {
                writer.finish(if cancelled {
                    tty_audio::SessionCloseReason::PeerRequested
                } else {
                    tty_audio::SessionCloseReason::Normal
                })?;
            }
            if cancelled {
                std::process::exit(130);
            }
            Ok(())
        }
        Err(error) => {
            // Includes pre-session validation/model/capture failures. Keep
            // every event in the selected wire format, including the terminal.
            let _ = emit(serde_json::json!({
                "event": "run_error",
                "schema_version": franken_whisper::robot::ROBOT_SCHEMA_VERSION,
                "code": error.error_code(),
                "message": error.to_string(),
            }));
            if let Some(writer) = framed.as_mut() {
                let _ = writer.finish(tty_audio::SessionCloseReason::Error);
            }
            Err(error)
        }
    }
}

fn run_tty_transcript_decoder() -> FwResult<()> {
    enum DecoderOutput {
        Event(serde_json::Value),
        Complete(FwResult<tty_audio::SessionCloseReason>),
    }

    // Stdin may stay open indefinitely on a stalled link. Keep its blocking
    // read off the foreground thread so Ctrl+C still ends the CLI promptly.
    // A one-event queue bounds memory; each flush is acknowledged before the
    // decoder reads another frame, preserving the streaming sink contract.
    let (output_tx, output_rx) = mpsc::sync_channel(1);
    let (flushed_tx, flushed_rx) = mpsc::sync_channel(0);
    let mut fatal_emitted = false;
    let result = (|| {
        // On cancellation this handle is intentionally detached: the CLI
        // exits 130, terminating any stdin read still blocked in the worker.
        let _worker = std::thread::Builder::new()
            .name("fw-tty-transcript-input".to_owned())
            .spawn(move || {
                let stdin = std::io::stdin();
                let result =
                    tty_audio::decode_listen_frames_with_sink(&mut stdin.lock(), &mut |event| {
                        output_tx
                            .send(DecoderOutput::Event(event.clone()))
                            .map_err(|_| {
                                FwError::Io(std::io::Error::new(
                                    std::io::ErrorKind::BrokenPipe,
                                    "tty transcript output closed",
                                ))
                            })?;
                        flushed_rx.recv().map_err(|_| {
                            FwError::Io(std::io::Error::new(
                                std::io::ErrorKind::BrokenPipe,
                                "tty transcript output closed before flush",
                            ))
                        })
                    });
                let _ = output_tx.send(DecoderOutput::Complete(result));
            })?;
        loop {
            if ShutdownController::is_shutting_down() {
                return Err(FwError::Cancelled(
                    "tty transcript relay interrupted".to_owned(),
                ));
            }
            match output_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(DecoderOutput::Event(event)) => {
                    emit_event_value(&event)?;
                    fatal_emitted |=
                        event.get("event").and_then(serde_json::Value::as_str) == Some("run_error");
                    flushed_tx.send(()).map_err(|_| {
                        FwError::ContractViolation(
                            "tty transcript reader stopped before flush acknowledgment".to_owned(),
                        )
                    })?;
                }
                Ok(DecoderOutput::Complete(result)) => return result,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(FwError::ContractViolation(
                        "tty transcript reader stopped without an outcome".to_owned(),
                    ));
                }
            }
        }
    })();
    drop(flushed_tx);
    drop(output_rx);
    match result {
        Ok(tty_audio::SessionCloseReason::Normal) => Ok(()),
        Ok(tty_audio::SessionCloseReason::PeerRequested) => std::process::exit(130),
        Ok(tty_audio::SessionCloseReason::Error | tty_audio::SessionCloseReason::Timeout) => {
            // The remote run_error has already been restored; do not replace
            // its error code or append a second terminal event.
            Err(FwError::ContractViolation(
                "remote listen session ended with an error".to_owned(),
            ))
        }
        Err(error) => {
            // A truncated/corrupt link is a fatal stream, even if the last
            // completely received event happened to be final statistics. An
            // already restored remote error remains the sole fatal terminal.
            if !fatal_emitted {
                let _ = emit_robot_error_from_fw(&error);
            }
            Err(error)
        }
    }
}

fn pull_models(model: PullModelArg, json_output: bool) -> FwResult<()> {
    let pull_whisper = matches!(model, PullModelArg::All | PullModelArg::Whisper);
    let pull_sortformer = matches!(model, PullModelArg::All | PullModelArg::Sortformer);
    let pull_tiny_en = matches!(model, PullModelArg::All | PullModelArg::TinyEn);
    let pull_tiny = matches!(model, PullModelArg::All | PullModelArg::Tiny);
    let requested_model = match model {
        PullModelArg::All => "all",
        PullModelArg::Whisper => "whisper",
        PullModelArg::Sortformer => "sortformer",
        PullModelArg::TinyEn => "tiny-en",
        PullModelArg::Tiny => "tiny",
    };
    let result = (|| {
        let mut pulled = Vec::new();
        if pull_whisper {
            let outcome = franken_whisper::model_distribution::pull_whisper(
                ShutdownController::is_shutting_down,
                |line| {
                    if !json_output {
                        eprintln!("fw pull whisper: {line}");
                    }
                },
            )?;
            if !json_output {
                eprintln!(
                    "fw pull whisper: ready ({})",
                    if outcome.from_cache {
                        "already cached"
                    } else {
                        "downloaded and verified"
                    }
                );
            }
            pulled.push(serde_json::json!({
                "model": "whisper",
                "status": "ready",
                "from_cache": outcome.from_cache,
                "artifact_version": outcome.package.artifact_version,
                "package_sha256": outcome.package.weights_sha256,
                "distribution_policy": franken_whisper::model_distribution::WHISPER_DISTRIBUTION_POLICY,
                "license": "MIT",
                "weight_bytes_identity_preserved": true,
                "preparation_recipe": franken_whisper::model_distribution::WHISPER_PREPARATION_RECIPE,
            }));
        }
        if pull_sortformer {
            let outcome = franken_whisper::model_distribution::pull_sortformer(
                ShutdownController::is_shutting_down,
                |line| {
                    if !json_output {
                        eprintln!("fw pull sortformer: {line}");
                    }
                },
            )?;
            if !json_output {
                eprintln!(
                    "fw pull sortformer: ready ({})",
                    if outcome.from_cache {
                        "already cached"
                    } else {
                        "downloaded and verified"
                    }
                );
            }
            pulled.push(serde_json::json!({
                "model": "sortformer",
                "status": "ready",
                "from_cache": outcome.from_cache,
                "artifact_version": outcome.package.artifact_version,
                "package_sha256": outcome.package.package_sha256,
                "distribution_policy": franken_whisper::model_distribution::SORTFORMER_DISTRIBUTION_POLICY,
                "model_license_notice": franken_whisper::model_distribution::SORTFORMER_REQUIRED_NOTICE,
            }));
        }
        for (enabled, fast_lane) in [
            (
                pull_tiny_en,
                franken_whisper::model_distribution::FastLaneModel::TinyEn,
            ),
            (
                pull_tiny,
                franken_whisper::model_distribution::FastLaneModel::Tiny,
            ),
        ] {
            if !enabled {
                continue;
            }
            let name = fast_lane.pull_name();
            let outcome = franken_whisper::model_distribution::pull_fast_lane(
                fast_lane,
                ShutdownController::is_shutting_down,
                |line| {
                    if !json_output {
                        eprintln!("fw pull {name}: {line}");
                    }
                },
            )?;
            if !json_output {
                eprintln!(
                    "fw pull {name}: ready ({})",
                    if outcome.from_cache {
                        "already cached"
                    } else {
                        "downloaded and verified"
                    }
                );
            }
            pulled.push(serde_json::json!({
                "model": name,
                "role": "fast_lane_streaming",
                "status": "ready",
                "from_cache": outcome.from_cache,
                "artifact_version": outcome.package.artifact_version,
                "package_sha256": outcome.package.weights_sha256,
                "distribution_policy": franken_whisper::model_distribution::WHISPER_DISTRIBUTION_POLICY,
                "license": "MIT",
                "weight_bytes_identity_preserved": true,
                "preparation_recipe": franken_whisper::model_distribution::WHISPER_PREPARATION_RECIPE,
            }));
        }
        Ok::<_, FwError>(pulled)
    })();

    match result {
        Ok(pulled) => {
            if json_output {
                println!(
                    "{}",
                    serde_json::to_string(&serde_json::json!({
                        "schema_version": "franken-whisper-model-pull-v2",
                        "command": "pull",
                        "model": requested_model,
                        "status": "ready",
                        "models": pulled,
                        "local_paths_emitted": false,
                    }))?
                );
            }
            Ok(())
        }
        Err(error) if json_output => {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "schema_version": "franken-whisper-model-pull-v2",
                    "command": "pull",
                    "model": requested_model,
                    "status": "error",
                    "code": error.error_code(),
                    "message": "model provisioning failed",
                    "local_paths_emitted": false,
                }))?
            );
            Err(error)
        }
        Err(error) => Err(error),
    }
}

/// Tell a CLI user that `--threads` asked for more CPUs than this process may
/// use and the run computes on fewer (bd-threads-unclamped-pools-never-retired-7kuk).
/// Robot runs carry the same notice in-band instead (an
/// `orchestration.threads_clamped` stage event and a `run_complete` warning).
fn warn_if_threads_clamped(request: &TranscribeRequest) {
    if let Some(clamp) = franken_whisper::backend::request_threads_clamp(request) {
        eprintln!("warning: {}", clamp.warning());
    }
}

/// Present recoverable text without implying that postprocessing or storage
/// completed. The caller still returns the original pipeline failure.
fn write_human_recovery(
    writer: &mut impl std::io::Write,
    error: &FwError,
    input: Option<&str>,
) -> FwResult<()> {
    let Some(recovery) = error.recovery() else {
        return Ok(());
    };
    if let Some(input) = input {
        writeln!(writer, "==> {input} <==")?;
    }
    writeln!(
        writer,
        "Partial transcript — incomplete run {} ({} failed; completed through {}).",
        recovery.run_id, recovery.failed_stage, recovery.completed_stage,
    )?;
    writer.write_all(recovery.transcript.as_bytes())?;
    if !recovery.transcript.ends_with('\n') {
        writeln!(writer)?;
    }
    if let Some(artifacts) = error.recovery_artifacts() {
        for path in &artifacts.artifact_paths {
            writeln!(writer, "Incomplete artifact: {path}")?;
        }
        for warning in &artifacts.warnings {
            writeln!(writer, "Warning: {warning}")?;
        }
    }
    writer.flush()?;
    Ok(())
}

/// Fail on an unusable `--replay-pack` folder before the work, not after it.
fn create_replay_packs_dir(packs: Option<&Path>) -> FwResult<()> {
    let Some(packs) = packs else { return Ok(()) };
    std::fs::create_dir_all(packs).map_err(|error| {
        FwError::InvalidRequest(format!(
            "cannot use the --replay-pack folder `{}`: {error}",
            packs.display()
        ))
    })
}

/// Write the pack of a completed run to its own folder and return that folder.
/// The transcript is done by now, so a failure is a warning of the run, as it
/// is for the other output files.
fn write_replay_pack(packs: Option<&Path>, report: &mut RunReport) -> Option<PathBuf> {
    let pack = packs?.join(&report.run_id);
    match franken_whisper::replay_pack::write_replay_pack(report, &pack) {
        Ok(()) => Some(pack),
        Err(error) => {
            let warning = format!("Failed to write replay pack {}: {error}", pack.display());
            eprintln!("warning: {warning}");
            report.warnings.push(warning);
            None
        }
    }
}

/// Print the transcript, and say on stderr which files were written and how to
/// find the run again.
fn print_human_report(report: &RunReport, replay_pack: Option<&Path>) {
    print!(
        "{}",
        franken_whisper::export::render_console_transcript(&report.result)
    );
    // Without a requested format the list can name a backend's temporary files.
    if !report.request.backend_params.output_formats.is_empty() {
        for path in &report.result.artifact_paths {
            eprintln!("Wrote {path}");
        }
    }
    if let Some(pack) = replay_pack {
        eprintln!("Wrote {}", pack.display());
    }
    if report.request.persist {
        eprintln!("Saved as run {}", report.run_id);
    }
}

fn checkpoint_interrupt() -> FwResult<()> {
    if ShutdownController::is_shutting_down() {
        Err(FwError::Cancelled(
            "batch checkpoint interrupted".to_owned(),
        ))
    } else {
        Ok(())
    }
}

/// Preserve the ordinary per-input error path and the robot stdout-error
/// boundary while sharing checkpoint preparation/publication across both CLIs.
fn run_checkpointed_input(
    checkpoint: &mut Option<franken_whisper::batch_checkpoint::BatchCheckpoint>,
    request: FwResult<TranscribeRequest>,
    run: impl FnOnce(TranscribeRequest) -> FwResult<FwResult<RunReport>>,
) -> FwResult<FwResult<(RunReport, bool)>> {
    let mut request = match request {
        Ok(request) => request,
        Err(error) => return Ok(Err(error)),
    };
    let started = std::time::Instant::now();
    let budget = request.timeout_ms;
    let check = || {
        checkpoint_interrupt()?;
        if let Some(budget_ms) = budget
            && started.elapsed().as_millis() >= u128::from(budget_ms)
        {
            return Err(FwError::StageTimeout {
                stage: "checkpoint".to_owned(),
                budget_ms,
            });
        }
        Ok(())
    };
    let mut prepared = match checkpoint.as_ref() {
        Some(checkpoint) => match checkpoint.prepare(&request, &check) {
            Ok(prepared) => Some(prepared),
            Err(error) => return Ok(Err(error)),
        },
        None => None,
    };
    if let Some(prepared) = prepared.as_mut()
        && let Some(report) = prepared.reused.take()
    {
        if let Err(error) = check() {
            return Ok(Err(
                franken_whisper::batch_checkpoint::retain_checkpoint_result(error, &report),
            ));
        }
        return Ok(Ok((report, true)));
    }
    if checkpoint.is_some() {
        if let Err(error) = check() {
            return Ok(Err(error));
        }
        if let Some(budget_ms) = budget {
            request.timeout_ms = Some(
                budget_ms
                    .saturating_sub(
                        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                    )
                    .max(1),
            );
        }
    }
    let report = match run(request)? {
        Ok(report) => report,
        Err(error) => return Ok(Err(error)),
    };
    if let (Some(checkpoint), Some(prepared)) = (checkpoint.as_mut(), prepared)
        && let Err(error) = checkpoint.complete(prepared, &report, &check)
    {
        return Ok(Err(
            franken_whisper::batch_checkpoint::retain_checkpoint_result(error, &report),
        ));
    }
    Ok(Ok((report, false)))
}

/// `fw transcribe` batch mode (bd-batch-transcribe-rraf): one engine and one
/// model residency serve every input. With `--json`, stdout carries exactly
/// one compact batch record per attempted input, in input order; otherwise
/// each transcript prints under a `==> INPUT <==` header and failures go to
/// stderr. A failed input never stops the batch; neither does a panicking one,
/// since [`BatchTranscriber`] returns its panic as the
/// input's error, exactly as for `fw robot run`.
fn run_transcribe_batch(args: cli::TranscribeArgs) -> FwResult<()> {
    let json = args.json;
    let packs = args.replay_pack.clone();
    let prepared = args.into_batch().and_then(|batch| {
        create_replay_packs_dir(packs.as_deref())?;
        let checkpoint = batch.open_checkpoint(&checkpoint_interrupt)?;
        Ok((batch, checkpoint, BatchTranscriber::new()?))
    });
    let (batch, mut checkpoint, transcriber) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            if json {
                emit_event_value(&run_error_value_from_fw(&error))?;
            }
            return Err(error);
        }
    };
    if let Some(warning) = checkpoint
        .as_ref()
        .and_then(|checkpoint| checkpoint.reuse_warning())
    {
        eprintln!("warning: {warning}");
    }
    let total = batch.inputs.len();
    let mut tally = BatchTally {
        total,
        succeeded: 0,
        failed: 0,
        interrupted: false,
    };
    for (index, path) in batch.inputs.iter().enumerate() {
        if ShutdownController::is_shutting_down() {
            break;
        }
        let item = BatchItem::new(index, total, path);
        let request = batch.try_request_for(path);
        if index == 0
            && let Ok(request) = &request
        {
            warn_if_threads_clamped(request);
        }
        match run_checkpointed_input(&mut checkpoint, request, |request| {
            let line = ProgressLine::start(!json);
            Ok(transcriber.transcribe_with_progress(request, line.sink()))
        })? {
            Ok((mut report, reused)) => {
                tally.succeeded += 1;
                // A resumed result was made by an earlier run, perhaps on another
                // version or machine, and a pack would name this one.
                let packs = packs.as_deref().filter(|_| !reused);
                let pack = write_replay_pack(packs, &mut report);
                if json {
                    let mut record = batch_result_value(&item, report)?;
                    if reused {
                        record["reused"] = serde_json::json!(true);
                    }
                    emit_batch_record(&record)?;
                } else {
                    if tally.succeeded > 1 {
                        println!();
                    }
                    println!("==> {} <==", item.input);
                    if reused {
                        println!("Resumed stored run {} (no inference).", report.run_id);
                    }
                    print_human_report(&report, pack.as_deref());
                }
            }
            Err(error) => {
                tally.failed += 1;
                if json {
                    emit_batch_record(&batch_error_value(&item, &error))?;
                } else {
                    write_human_recovery(&mut std::io::stdout().lock(), &error, Some(&item.input))?;
                    eprintln!("error: {}: {error}", item.input);
                }
            }
        }
    }
    // Interrupted batches exit as cancelled (130 via the shutdown
    // controller), even when Ctrl+C hit the last input; a failed input makes
    // the process exit 1.
    tally.interrupted = ShutdownController::is_shutting_down();
    let outcome = tally.outcome();
    // The records on stdout report each input. `main` prints no error in
    // `--json` mode, so the batch's own outcome is reported here.
    if json && let Err(error @ FwError::BatchIncomplete { .. }) = &outcome {
        eprintln!("error: {error}");
    }
    outcome
}

/// `fw robot run` batch mode: each input streams its own `run_start` (tagged
/// with `batch`), stage events and `run_complete` / `run_error`, in input
/// order, and `batch.complete` is the final line. A batch-level failure
/// (unreadable list, invalid shared flags) is reported like an invalid single
/// run: an untagged `run_start`, then the terminal `run_error`.
fn run_robot_batch(args: cli::TranscribeArgs) -> FwResult<()> {
    let summary = args.robot_summary();
    let packs = args.replay_pack.clone();
    let prepared = args.into_batch().and_then(|batch| {
        create_replay_packs_dir(packs.as_deref())?;
        let checkpoint = batch.open_checkpoint(&checkpoint_interrupt)?;
        Ok((batch, checkpoint, BatchTranscriber::new()?))
    });
    let (batch, mut checkpoint, transcriber) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            emit_robot_start(summary)?;
            emit_robot_error_from_fw(&error)?;
            return Err(error);
        }
    };
    if let Some(warning) = checkpoint
        .as_ref()
        .and_then(|checkpoint| checkpoint.reuse_warning())
    {
        eprintln!("warning: {warning}");
    }
    let total = batch.inputs.len();
    let checkpointed = checkpoint.is_some();
    let mut reused_count = 0;
    let mut tally = BatchTally {
        total,
        succeeded: 0,
        failed: 0,
        interrupted: false,
    };
    for (index, path) in batch.inputs.iter().enumerate() {
        if ShutdownController::is_shutting_down() {
            break;
        }
        let item = BatchItem::new(index, total, path);
        let mut input_summary = summary.clone();
        input_summary["speaker_hints_present"] = serde_json::json!(batch.has_speaker_hints(path));
        emit_robot_batch_start(input_summary, &item)?;
        match run_checkpointed_input(&mut checkpoint, batch.try_request_for(path), |request| {
            stream_robot_run(&transcriber, request)
        })? {
            Ok((mut report, reused)) => {
                tally.succeeded += 1;
                if reused {
                    reused_count += 1;
                    emit_robot_batch_reused(&report, &item)?;
                } else {
                    write_replay_pack(packs.as_deref(), &mut report);
                    emit_robot_batch_complete(&report, &item)?;
                }
            }
            Err(error) => {
                tally.failed += 1;
                emit_robot_batch_error(&error, &item)?;
            }
        }
    }
    // Ctrl+C during the last input leaves nothing skipped, but the process
    // still exits 130: batch.complete must say cancelled, not incomplete.
    tally.interrupted = ShutdownController::is_shutting_down();
    let mut complete = batch_complete_value(&tally);
    if checkpointed {
        complete["reused"] = serde_json::json!(reused_count);
    }
    emit_event_value(&complete)?;
    tally.outcome()
}

/// Run one batch input on a scoped worker thread, streaming its stage events
/// to stdout as they happen. The outer error is an stdout failure; the inner
/// result is the run's own outcome.
///
/// When stdout fails (the consumer is gone: an event write fails with EPIPE,
/// or [`forward_robot_events`] sees the closed reader between events), the
/// batch's cancellation handle stops the input in flight before the scope
/// joins its worker, so the process exits at the run's next checkpoint
/// instead of transcribing (and persisting) the rest of the input for nobody
/// (bd-robot-batch-epipe-keeps-running-elf0). The exit status stays that of
/// the stdout error (1), not Ctrl+C's 130.
fn stream_robot_run(
    transcriber: &BatchTranscriber,
    request: TranscribeRequest,
) -> FwResult<FwResult<RunReport>> {
    let (event_tx, event_rx) = mpsc::channel();
    let cancel = transcriber.cancel_handle();
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || transcriber.transcribe_with_stream(request, event_tx));
        if let Err(stdout_error) = forward_robot_events(&event_rx, &|| worker.is_finished()) {
            cancel.cancel();
            return Err(stdout_error);
        }
        // BatchTranscriber already returns a run's panic as its error (the
        // same one `fw transcribe` reports); this only covers a panic outside
        // the run itself.
        Ok(worker.join().unwrap_or_else(|_| {
            Err(FwError::ContractViolation(
                "robot worker thread panicked".to_owned(),
            ))
        }))
    })
}

/// Write a robot run's stage events to stdout as they arrive, until its
/// worker finishes. Fails with the stdout error when a write fails, or when
/// stdout's reader goes away while no event is due: a backend stage
/// writes nothing between `backend.start` and `backend.ok`, so without the
/// idle-tick check a closed reader would be noticed only after the stage.
fn forward_robot_events(
    event_rx: &mpsc::Receiver<StreamedRunEvent>,
    worker_finished: &dyn Fn() -> bool,
) -> FwResult<()> {
    loop {
        match event_rx.recv_timeout(Duration::from_millis(40)) {
            Ok(streamed) => emit_robot_stage(&streamed.run_id, &streamed.event)?,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if worker_finished() {
                    break;
                }
                require_stdout_reader()?;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    while let Ok(streamed) = event_rx.try_recv() {
        emit_robot_stage(&streamed.run_id, &streamed.event)?;
    }
    Ok(())
}

fn run_speaker_review(args: cli::ReviewArgs) -> FwResult<()> {
    let format = args.format;
    let outcome = (|| {
        if format == ReviewOutputFormat::Ndjson {
            emit_robot_start(serde_json::json!({
                "operation": "speaker_review",
                "source_run_id": &args.id,
            }))?;
        }
        let request = args.into_request()?;
        if format != ReviewOutputFormat::Ndjson {
            return FrankenWhisperEngine::new()?.apply_speaker_review(request);
        }
        let (event_tx, event_rx) = mpsc::channel();
        let cancel = RunCancel::new();
        std::thread::scope(|scope| {
            let worker = scope.spawn(move || {
                FrankenWhisperEngine::new()?
                    .apply_speaker_review_with_stream_cancellable(request, event_tx, cancel)
            });
            if let Err(stdout_error) = forward_robot_events(&event_rx, &|| worker.is_finished()) {
                cancel.cancel();
                let _ = worker.join();
                return Err(stdout_error);
            }
            worker.join().unwrap_or_else(|_| {
                Err(FwError::ContractViolation(
                    "speaker review worker thread panicked".to_owned(),
                ))
            })
        })
    })();
    let report = match outcome {
        Ok(report) => report,
        Err(error) => {
            match format {
                ReviewOutputFormat::Text => {
                    write_human_recovery(&mut std::io::stdout().lock(), &error, None)?;
                }
                ReviewOutputFormat::Json => emit_event_value(&run_error_value_from_fw(&error))?,
                ReviewOutputFormat::Ndjson => emit_robot_error_from_fw(&error)?,
            }
            return Err(error);
        }
    };
    match format {
        ReviewOutputFormat::Text => {
            println!("Speaker review saved as run {}", report.run_id);
            print!(
                "{}",
                franken_whisper::export::render_console_transcript(&report.result)
            );
            Ok(())
        }
        ReviewOutputFormat::Json => emit_pretty_run_report(report),
        ReviewOutputFormat::Ndjson => emit_robot_complete(&report),
    }
}

fn run(cli: Cli) -> FwResult<()> {
    match cli.command {
        Command::Review(args) => run_speaker_review(args),
        Command::Transcribe(args) => {
            if args.is_batch() {
                return run_transcribe_batch(*args);
            }
            let json = args.json;
            let packs = args.replay_pack.clone();
            let outcome = (|| {
                let request = (*args).into_request()?;
                create_replay_packs_dir(packs.as_deref())?;
                warn_if_threads_clamped(&request);
                let engine = FrankenWhisperEngine::new()?;
                let line = ProgressLine::start(!json);
                engine.transcribe_with_progress(request, line.sink())
            })();
            let mut report = match outcome {
                Ok(report) => report,
                Err(error) => {
                    if json {
                        emit_event_value(&run_error_value_from_fw(&error))?;
                    } else {
                        write_human_recovery(&mut std::io::stdout().lock(), &error, None)?;
                    }
                    return Err(error);
                }
            };

            let pack = write_replay_pack(packs.as_deref(), &mut report);
            if json {
                emit_pretty_run_report(report)?;
            } else {
                print_human_report(&report, pack.as_deref());
            }
            Ok(())
        }
        Command::Robot { command } => match command {
            RobotCommand::Run(args) if args.is_batch() => run_robot_batch(*args),
            RobotCommand::Run(args) => {
                emit_robot_start(args.robot_summary())?;
                let packs = args.replay_pack.clone();
                let request = match (*args).into_request().and_then(|request| {
                    create_replay_packs_dir(packs.as_deref())?;
                    Ok(request)
                }) {
                    Ok(request) => request,
                    Err(error) => {
                        emit_robot_error_from_fw(&error)?;
                        return Err(error);
                    }
                };

                let (event_tx, event_rx) = mpsc::channel();
                let cancel = RunCancel::new();
                let worker = std::thread::spawn(move || -> FwResult<_> {
                    let engine = FrankenWhisperEngine::new()?;
                    engine.transcribe_with_stream_cancellable(request, event_tx, cancel)
                });

                if let Err(stdout_error) = forward_robot_events(&event_rx, &|| worker.is_finished())
                {
                    // Stop the run and its backend subprocess before exiting
                    // on the stdout error, so no transcription outlives the
                    // process for nobody.
                    cancel.cancel();
                    let _ = worker.join();
                    return Err(stdout_error);
                }

                match worker.join() {
                    Ok(Ok(mut report)) => {
                        write_replay_pack(packs.as_deref(), &mut report);
                        emit_robot_complete(&report)
                    }
                    Ok(Err(error)) => {
                        emit_robot_error_from_fw(&error)?;
                        Err(error)
                    }
                    Err(_) => {
                        let error =
                            FwError::ContractViolation("robot worker thread panicked".to_owned());
                        emit_robot_error_from_fw(&error)?;
                        Err(error)
                    }
                }
            }
            RobotCommand::Listen(args) => run_robot_listen(*args),
            RobotCommand::Schema => {
                println!("{}", serde_json::to_string(&robot_schema_value())?);
                Ok(())
            }
            RobotCommand::RoutingHistory(args) => {
                // A missing store is empty history: never create one here.
                let details_list = match open_existing_history(&args.db)? {
                    Some(store) => {
                        load_routing_history_details(&store, args.run_id.as_deref(), args.limit)?
                    }
                    None => Vec::new(),
                };

                let mut records = 0_usize;
                for details in details_list {
                    for event in &details.events {
                        if event.code == "backend.routing.decision_contract"
                            || event.code == "backend.routing.safe_mode"
                            || event.code == "backend.routing.calibration_guardrail"
                        {
                            records += 1;
                            println!(
                                "{}",
                                routing_decision_line(
                                    &details.run_id,
                                    &event.ts_rfc3339,
                                    &event.code,
                                    &event.payload,
                                )?
                            );
                        }
                    }
                }
                emit_event_value(&routing_history_complete_value(records))?;
                Ok(())
            }
            RobotCommand::Health(args) => {
                let report = build_health_report(&args.db);
                let healthy = report.overall_status == franken_whisper::robot::CheckStatus::Ok;
                emit_health_report(&report)?;
                if args.strict && !healthy {
                    return Err(FwError::BackendUnavailable(
                        "health report is not ok; run `fw robot triage` for exact next commands"
                            .to_owned(),
                    ));
                }
                Ok(())
            }
            RobotCommand::Triage(args) => {
                let value = franken_whisper::robot::triage_report_value_with_cancel(
                    &args.db,
                    ShutdownController::is_shutting_down,
                )?;
                let ready = value["quick_ref"]["ready"].as_bool().unwrap_or(false);
                println!("{}", serde_json::to_string(&value)?);
                if args.strict && !ready {
                    return Err(FwError::BackendUnavailable(
                        "no transcription path is ready; follow the triage recommendation"
                            .to_owned(),
                    ));
                }
                Ok(())
            }
            RobotCommand::Backends => {
                println!("{}", backends_command_output()?);
                Ok(())
            }
        },
        Command::Capabilities(args) => {
            let value = franken_whisper::robot::capabilities_value();
            if args.json {
                println!("{}", serde_json::to_string(&value)?);
            } else {
                println!("franken_whisper {}", env!("CARGO_PKG_VERSION"));
                println!("Agent orientation: fw robot triage");
                println!("Machine contract: fw capabilities --json");
                println!("Model readiness: fw models --json");
                println!("Robot schema: fw robot schema");
            }
            Ok(())
        }
        Command::Models(args) => {
            let value = franken_whisper::robot::models_report_value_with_cancel(
                ShutdownController::is_shutting_down,
            )?;
            if args.json {
                println!("{}", serde_json::to_string(&value)?);
            } else {
                println!("FrankenWhisper model readiness (no network access performed)");
                for entry in value["models"].as_array().into_iter().flatten() {
                    println!(
                        "- {}: {}",
                        entry["id"].as_str().unwrap_or("unknown"),
                        entry["runtime_status"].as_str().unwrap_or("unknown")
                    );
                }
                println!("Details: fw models --json");
            }
            Ok(())
        }
        Command::Pull(args) => pull_models(args.model, args.json),
        Command::Doctor(args) => {
            let value = franken_whisper::robot::doctor_report_value_with_cancel(
                &args.db,
                ShutdownController::is_shutting_down,
            )?;
            let ready = value["ready"].as_bool().unwrap_or(false);
            if args.json {
                println!("{}", serde_json::to_string(&value)?);
            } else {
                println!(
                    "FrankenWhisper doctor: {}",
                    value["status"].as_str().unwrap_or("unknown")
                );
                for recommendation in value["recommendations"].as_array().into_iter().flatten() {
                    println!(
                        "- {}",
                        recommendation["command"]
                            .as_str()
                            .unwrap_or("fw robot triage")
                    );
                }
            }
            if args.strict && !ready {
                return Err(FwError::BackendUnavailable(
                    "installation is not ready for transcription; follow the doctor recommendation"
                        .to_owned(),
                ));
            }
            Ok(())
        }
        Command::RobotDocs { command } => match command {
            RobotDocsCommand::Guide => {
                print!("{}", franken_whisper::robot::robot_docs_guide());
                Ok(())
            }
        },
        Command::Runs(args) => {
            let query = franken_whisper::storage::RunHistoryQuery {
                search: args.search.clone(),
                input: args.input.clone(),
                backend: args.backend,
                since: args.since.clone(),
                until: args.until.clone(),
                limit: args.limit,
                offset: args.offset,
            };
            query.validate()?;
            // Querying history must not create a database: a mistyped or
            // never-used `--db` path is reported, not silently initialized.
            let Some(store) = open_existing_history(&args.db)? else {
                if let Some(run_id) = &args.id {
                    return Err(FwError::InvalidRequest(format!(
                        "no run found with id `{run_id}`: no run history database at {}",
                        args.db.display()
                    )));
                }
                match args.format {
                    RunsOutputFormat::Plain => eprintln!(
                        "no run history at {} (runs are recorded by `fw transcribe`; select another store with --db)",
                        args.db.display()
                    ),
                    RunsOutputFormat::Json => println!("[]"),
                    RunsOutputFormat::Ndjson => {}
                }
                return Ok(());
            };

            if let Some(run_id) = &args.id {
                if !args.export.is_empty() {
                    let prefix = args.output_prefix.as_deref().ok_or_else(|| {
                        FwError::InvalidRequest("--export requires --output-prefix".to_owned())
                    })?;
                    let paths = store
                        .export_run_artifacts_with_speakers(
                            run_id,
                            &args.export,
                            prefix,
                            args.live_speaker_labels,
                            &args.speaker_name,
                        )?
                        .ok_or_else(|| {
                            FwError::InvalidRequest(format!("no run found with id `{run_id}`"))
                        })?;
                    match args.format {
                        RunsOutputFormat::Plain => {
                            for path in &paths {
                                println!("{}", path.display());
                            }
                        }
                        RunsOutputFormat::Json | RunsOutputFormat::Ndjson => {
                            let receipt = serde_json::json!({
                                "run_id": run_id,
                                "artifact_paths": paths.iter()
                                    .map(|path| path.display().to_string())
                                    .collect::<Vec<_>>(),
                            });
                            let serialized = if args.format == RunsOutputFormat::Json {
                                serde_json::to_string_pretty(&receipt)?
                            } else {
                                serde_json::to_string(&receipt)?
                            };
                            println!("{serialized}");
                        }
                    }
                    return Ok(());
                }
                if args.speaker_review || args.reopen_speaker_review {
                    let review = if args.reopen_speaker_review {
                        store.load_speaker_review_for_correction(run_id)?
                    } else {
                        store.load_speaker_review(run_id)?
                    }
                    .ok_or_else(|| {
                        FwError::InvalidRequest(format!("no run found with id `{run_id}`"))
                    })?;
                    println!("{}", serde_json::to_string_pretty(&review)?);
                    return Ok(());
                }
                match store.load_run_details(run_id)? {
                    Some(details) => match args.format {
                        RunsOutputFormat::Plain => {
                            println!("{}", details.transcript);
                        }
                        RunsOutputFormat::Json => {
                            println!("{}", serde_json::to_string_pretty(&details)?);
                        }
                        RunsOutputFormat::Ndjson => {
                            println!("{}", serde_json::to_string(&details)?);
                        }
                    },
                    None => {
                        return Err(FwError::InvalidRequest(format!(
                            "no run found with id `{run_id}`"
                        )));
                    }
                }
            } else {
                let runs = store.query_runs(&query)?;
                match args.format {
                    RunsOutputFormat::Plain => {
                        for run in runs {
                            println!(
                                "{} | {} | {} | {}",
                                run.started_at_rfc3339,
                                run.backend.as_str(),
                                run.run_id,
                                run.transcript_preview
                            );
                        }
                    }
                    RunsOutputFormat::Json => {
                        println!("{}", serde_json::to_string_pretty(&runs)?);
                    }
                    RunsOutputFormat::Ndjson => {
                        for run in runs {
                            println!("{}", serde_json::to_string(&run)?);
                        }
                    }
                }
            }
            Ok(())
        }
        Command::DiarizationEval(args) => {
            let current_dir = std::env::current_dir().map_err(|_| {
                FwError::InvalidRequest(
                    "confidential_evaluation.project_root: current directory could not be resolved"
                        .to_owned(),
                )
            })?;
            let project_root =
                franken_whisper::confidential_evaluation::discover_project_root(&current_dir)?;
            let aggregate =
                franken_whisper::confidential_evaluation::run_confidential_evaluation_with_cancel(
                    &project_root,
                    &args.input_root,
                    &args.manifest,
                    &args.output,
                    ShutdownController::is_shutting_down,
                )?;
            println!("{}", serde_json::to_string_pretty(&aggregate)?);
            Ok(())
        }
        Command::DiarizationCorpus { command } => match command {
            PublicCorpusCommand::Registry => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &franken_whisper::public_corpus::public_corpus_registry()
                    )?
                );
                Ok(())
            }
            PublicCorpusCommand::PrepareVoxconverse(args) => {
                let current_dir = std::env::current_dir().map_err(|_| {
                    FwError::InvalidRequest(
                        "public_corpus.project_root: current directory could not be resolved"
                            .to_owned(),
                    )
                })?;
                let project_root =
                    franken_whisper::confidential_evaluation::discover_project_root(&current_dir)?;
                let summary =
                    franken_whisper::public_corpus::prepare_voxconverse_descriptor_with_cancel(
                        franken_whisper::public_corpus::VoxconverseDescriptorPreparationRequest {
                            project_root: &project_root,
                            input_root: &args.input_root,
                            development_audio_root: &args.development_audio_root,
                            test_audio_root: &args.test_audio_root,
                            annotation_root: &args.annotation_root,
                            output_path: &args.output,
                            source_version: &args.source_version,
                            license_acknowledgement_id: &args.license_ack,
                        },
                        ShutdownController::is_shutting_down,
                    )?;
                println!("{}", serde_json::to_string_pretty(&summary)?);
                Ok(())
            }
            PublicCorpusCommand::Build(args) => {
                let current_dir = std::env::current_dir().map_err(|_| {
                    FwError::InvalidRequest(
                        "public_corpus.project_root: current directory could not be resolved"
                            .to_owned(),
                    )
                })?;
                let project_root =
                    franken_whisper::confidential_evaluation::discover_project_root(&current_dir)?;
                let bundle =
                    franken_whisper::public_corpus::build_public_corpus_bundle_with_cancel(
                        &project_root,
                        &args.input_root,
                        &args.descriptor,
                        &args.output,
                        &args.license_ack,
                        ShutdownController::is_shutting_down,
                    )?;
                println!("{}", serde_json::to_string_pretty(&bundle)?);
                Ok(())
            }
            PublicCorpusCommand::Ablate(args) => {
                let current_dir = std::env::current_dir().map_err(|_| {
                    FwError::InvalidRequest(
                        "public_corpus.project_root: current directory could not be resolved"
                            .to_owned(),
                    )
                })?;
                let project_root =
                    franken_whisper::confidential_evaluation::discover_project_root(&current_dir)?;
                let evidence =
                    franken_whisper::public_corpus::run_public_corpus_ablation_with_cancel(
                        franken_whisper::public_corpus::PublicCorpusAblationRequest {
                            project_root: &project_root,
                            input_root: &args.input_root,
                            descriptor_path: &args.descriptor,
                            bundle_output_path: &args.bundle_output,
                            evidence_output_path: &args.output,
                            license_acknowledgement_id: &args.license_ack,
                            maximum_recording_duration_ms: args.maximum_recording_duration_ms,
                            evaluation_stage: args.stage.into(),
                            locked_development_evidence_path: args
                                .locked_development_evidence
                                .as_deref(),
                        },
                        ShutdownController::is_shutting_down,
                    )?;
                println!("{}", serde_json::to_string_pretty(&evidence)?);
                Ok(())
            }
            PublicCorpusCommand::SidecarStudy(args) => {
                let current_dir = std::env::current_dir().map_err(|_| {
                    FwError::InvalidRequest(
                        "public_corpus.project_root: current directory could not be resolved"
                            .to_owned(),
                    )
                })?;
                let project_root =
                    franken_whisper::confidential_evaluation::discover_project_root(&current_dir)?;
                let evidence =
                    franken_whisper::public_corpus::run_public_corpus_sidecar_study_with_cancel(
                        franken_whisper::public_corpus::PublicCorpusSidecarStudyRequest {
                            project_root: &project_root,
                            input_root: &args.input_root,
                            descriptor_path: &args.descriptor,
                            bundle_output_path: &args.bundle_output,
                            evidence_output_path: &args.output,
                            license_acknowledgement_id: &args.license_ack,
                            maximum_recording_duration_ms: args.maximum_recording_duration_ms,
                            evaluation_stage: args.stage.into(),
                            locked_development_evidence_path: args
                                .locked_development_evidence
                                .as_deref(),
                        },
                        ShutdownController::is_shutting_down,
                    )?;
                println!("{}", serde_json::to_string_pretty(&evidence)?);
                Ok(())
            }
            PublicCorpusCommand::CompareModels(args) => {
                let current_dir = std::env::current_dir().map_err(|_| {
                    FwError::InvalidRequest(
                        "public_corpus.project_root: current directory could not be resolved"
                            .to_owned(),
                    )
                })?;
                let project_root =
                    franken_whisper::confidential_evaluation::discover_project_root(&current_dir)?;
                let evidence =
                    franken_whisper::public_corpus::run_public_model_comparison_with_cancel(
                        franken_whisper::public_corpus::PublicModelComparisonRequest {
                            project_root: &project_root,
                            input_root: &args.input_root,
                            descriptor_path: &args.descriptor,
                            bundle_output_path: &args.bundle_output,
                            evidence_output_path: &args.output,
                            license_acknowledgement_id: &args.license_ack,
                            evaluation_split:
                                franken_whisper::diarization::EvaluationSplit::Development,
                            attempt_hard_timeout: Duration::from_secs(
                                franken_whisper::public_corpus::PUBLIC_MODEL_COMPARISON_ATTEMPT_TIMEOUT_SECONDS,
                            ),
                        },
                        ShutdownController::is_shutting_down,
                    )?;
                println!("{}", serde_json::to_string_pretty(&evidence)?);
                Ok(())
            }
        },
        Command::DiarizationOracle { command } => match command {
            DifferentialOracleCommand::Registry => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &franken_whisper::differential_oracle::differential_oracle_registry()
                    )?
                );
                Ok(())
            }
            DifferentialOracleCommand::Run(args) => {
                let current_dir = std::env::current_dir().map_err(|_| {
                    FwError::InvalidRequest(
                        "differential_oracle.project_root: current directory could not be resolved"
                            .to_owned(),
                    )
                })?;
                let project_root =
                    franken_whisper::confidential_evaluation::discover_project_root(&current_dir)?;
                let report =
                    franken_whisper::differential_oracle::run_differential_oracle(
                        franken_whisper::differential_oracle::DifferentialOracleRequest {
                            project_root: &project_root,
                            audio_path: &args.audio,
                            native_document_path: &args.native,
                            reference_document_path: args.reference.as_deref(),
                            output_path: &args.output,
                            tool: args.tool.into(),
                            hard_timeout: Duration::from_secs(args.timeout_seconds),
                            comparison_config: franken_whisper::differential_oracle::DifferentialComparisonConfig::default(),
                        },
                    )?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                Ok(())
            }
        },
        Command::SortformerDiarize(args) => {
            let cancellation = franken_whisper::orchestrator::CancellationToken::unbounded();
            let checkpoint = || {
                cancellation.checkpoint().map_err(|_| {
                    FwError::Cancelled("native Sortformer diarization interrupted".to_owned())
                })
            };
            checkpoint()?;
            let loaded_hints = args.load_speaker_hints()?;
            let speaker_hints = &loaded_hints.known_intervals;
            franken_whisper::sortformer_identity::validate_sortformer_hint_structure(
                speaker_hints,
            )?;
            let (receipt_path, package_path, artifact_source, distribution_policy) = match (
                args.receipt.as_ref(),
                args.package.as_ref(),
            ) {
                (Some(receipt), Some(package)) => {
                    (receipt.clone(), package.clone(), "explicit_paths", None)
                }
                (None, None) => {
                    let cached =
                        franken_whisper::model_distribution::resolve_cached_sortformer_with_cancel(
                            ShutdownController::is_shutting_down,
                        )?;
                    (
                        cached.receipt_path,
                        cached.package_path,
                        "verified_release_cache",
                        Some(franken_whisper::model_distribution::SORTFORMER_DISTRIBUTION_POLICY),
                    )
                }
                _ => {
                    return Err(FwError::InvalidRequest(
                            "--receipt and --package must be supplied together, or both omitted to use `fw pull sortformer` cache"
                                .to_owned(),
                        ));
                }
            };
            let package_admission_started = std::time::Instant::now();
            let package = franken_whisper::sortformer_conformance::load_verified_sortformer_package_with_checkpoint(
                    &receipt_path,
                    &package_path,
                    &checkpoint,
                )?;
            let package_admission_seconds = package_admission_started.elapsed().as_secs_f64();
            let work_dir = tempfile::tempdir()?;
            let normalized = franken_whisper::audio::normalize_to_wav_with_cancel(
                &args.input,
                work_dir.path(),
                &cancellation,
            )?;
            let samples = if let Some(review) = &loaded_hints.speaker_review {
                let (samples, normalized_input_sha256) =
                    franken_whisper::audio::read_normalized_wav_16k_mono_with_hash_and_checkpoint(
                        &normalized,
                        &checkpoint,
                    )?;
                review
                    .validate_recording_input(&normalized_input_sha256)
                    .map_err(|error| FwError::InvalidRequest(error.to_string()))?;
                samples
            } else {
                franken_whisper::audio::read_normalized_wav_16k_mono_with_checkpoint(
                    &normalized,
                    &checkpoint,
                )?
            };
            let audio_duration_ms = sortformer_audio_duration_ms(samples.len())?;
            franken_whisper::sortformer_identity::validate_sortformer_hints(
                speaker_hints,
                audio_duration_ms,
            )?;
            let session_materialization_started = std::time::Instant::now();
            let session = franken_whisper::sortformer_inference::SortformerSession::from_verified_package_with_checkpoint(
                &package,
                &checkpoint,
            )?;
            let session_materialization_seconds =
                session_materialization_started.elapsed().as_secs_f64();
            let inference_started = std::time::Instant::now();
            let output = session.diarize_with_checkpoint(
                franken_whisper::sortformer_inference::SortformerPcm::mono_16khz(&samples),
                &checkpoint,
            )?;
            let inference_seconds = inference_started.elapsed().as_secs_f64();
            let audio_seconds = samples.len() as f64
                / franken_whisper::sortformer_inference::SORTFORMER_SAMPLE_RATE_HZ as f64;
            let real_time_factor = (audio_seconds > 0.0).then(|| inference_seconds / audio_seconds);
            let mut active_speakers = std::collections::BTreeSet::new();
            for (index, turn) in output.turns.iter().enumerate() {
                if index.is_multiple_of(1_024) {
                    checkpoint()?;
                }
                active_speakers.insert(turn.speaker);
            }
            let identity_mapping =
                franken_whisper::sortformer_identity::map_sortformer_lanes_with_checkpoint(
                    &output.turns,
                    speaker_hints,
                    audio_duration_ms,
                    &checkpoint,
                )?;
            let turns = output
                .turns
                .iter()
                .enumerate()
                .map(|(index, turn)| {
                    if index.is_multiple_of(1_024) {
                        checkpoint()?;
                    }
                    let hard_speaker_ref = identity_mapping.hard_speaker_ref(turn.speaker);
                    Ok(serde_json::json!({
                        "start_seconds": turn.start_seconds,
                        "end_seconds": turn.end_seconds,
                        "speaker_lane": turn.speaker,
                        "speaker_ref": hard_speaker_ref,
                        "speaker_ref_authority": if hard_speaker_ref.is_some() { "derived_from_caller_hard_interval" } else { "anonymous" },
                        "soft_speaker_suggestion": identity_mapping.soft_speaker_suggestion(turn.speaker),
                    }))
                })
                .collect::<FwResult<Vec<_>>>()?;
            checkpoint()?;
            let receipt = package.receipt();
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "schema_version": "sortformer-diarization-v1",
                    "certification": franken_whisper::sortformer_conformance::SORTFORMER_CERTIFICATION_STATUS,
                    "status": "ok",
                    "network_access_performed": false,
                    "local_paths_emitted": false,
                    "model": {
                        "id": receipt.model.model_id,
                        "revision": receipt.model.model_revision,
                        "package_sha256": receipt.package.sha256,
                        "package_bytes": receipt.package.bytes,
                        "distribution_policy": distribution_policy,
                        "artifact_source": artifact_source,
                    },
                    "audio": {
                        "duration_seconds": audio_seconds,
                        "sample_rate_hz": franken_whisper::sortformer_inference::SORTFORMER_SAMPLE_RATE_HZ,
                        "channels": 1,
                    },
                    "result": {
                        "model_frames": output.frames,
                        "active_lane_count": active_speakers.len(),
                        "capacity": {
                            "speaker_lane_capacity": franken_whisper::sortformer_inference::SORTFORMER_SPEAKER_LANES,
                            "status": "four_lane_capped_output_true_speaker_count_unknown",
                            "true_speaker_count_certified": false,
                        },
                        "speech_frames": output.activity.speech.iter().sum::<i64>(),
                        "overlap_frames": output.activity.overlap.iter().sum::<i64>(),
                        "turns": turns,
                        "identity_mapping": identity_mapping,
                    },
                    "performance": {
                        "package_admission_seconds": package_admission_seconds,
                        "session_materialization_seconds": session_materialization_seconds,
                        "model_load_seconds": package_admission_seconds + session_materialization_seconds,
                        "inference_seconds": inference_seconds,
                        "real_time_factor": real_time_factor,
                    },
                }))?
            );
            Ok(())
        }
        Command::ComparisonWorker => {
            let response =
                franken_whisper::public_corpus::run_model_comparison_worker_from_stdio()?;
            println!("{response}");
            Ok(())
        }
        Command::ComparisonCancelProbe(args) => {
            franken_whisper::public_corpus::run_model_comparison_cancel_probe(
                args.descendant,
                args.lease_parent,
                args.root_pid_file.as_deref(),
                args.descendant_pid_file.as_deref(),
            )
        }
        Command::Sync { command } => match command {
            SyncCommand::Export(args) => {
                let compression = if args.gzip {
                    franken_whisper::sync::CompressionMode::Gzip
                } else {
                    franken_whisper::sync::CompressionMode::None
                };
                let (mut manifest, compressed) = if args.incremental {
                    let (manifest, compressed) =
                        franken_whisper::sync::export_incremental_with_compression(
                            &args.db,
                            &args.output,
                            &args.state_root,
                            compression,
                        )?;
                    (serde_json::to_value(manifest)?, compressed)
                } else {
                    let (manifest, compressed) = franken_whisper::sync::export_with_compression(
                        &args.db,
                        &args.output,
                        &args.state_root,
                        compression,
                    )?;
                    (serde_json::to_value(manifest)?, compressed)
                };
                if let serde_json::Value::Object(ref mut map) = manifest {
                    map.insert("gzip_files".to_owned(), serde_json::json!(compressed));
                }
                println!("{}", serde_json::to_string_pretty(&manifest)?);
                Ok(())
            }
            SyncCommand::Validate(args) => {
                let report = franken_whisper::sync::validate_sync(&args.db, &args.input)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                if report.is_valid {
                    Ok(())
                } else {
                    Err(franken_whisper::error::FwError::Storage(
                        "database does not match the JSONL snapshot; see the printed report"
                            .to_owned(),
                    ))
                }
            }
            SyncCommand::Verify(args) => {
                let report = franken_whisper::sync::verify_archive(&args.input)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                Ok(())
            }
            SyncCommand::Import(args) => {
                let result = franken_whisper::sync::import(
                    &args.db,
                    &args.input,
                    &args.state_root,
                    args.conflict_policy,
                )?;
                // Use the manifest mode authenticated for the bytes actually
                // replayed. Reopening the source here would reintroduce a TOCTOU
                // race: a replaced manifest could change post-import validation.
                let incremental =
                    result.archive_mode == franken_whisper::sync::ArchiveMode::Incremental;
                let validation = (!incremental)
                    .then(|| franken_whisper::sync::validate_sync(&args.db, &args.input));
                let (validation_report, validation_error) = match validation {
                    Some(Ok(report)) => (Some(report), None),
                    Some(Err(error)) => (None, Some(error.to_string())),
                    None => (None, None),
                };
                let validation_ok = validation_report.as_ref().map(|report| report.is_valid);
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "runs_imported": result.runs_imported,
                        "segments_imported": result.segments_imported,
                        "events_imported": result.events_imported,
                        "runs_deleted": result.runs_deleted,
                        "conflicts": result.conflicts,
                        "archive_mode": if incremental { "incremental" } else { "full" },
                        "validation_ok": validation_ok,
                        "validation": validation_report,
                        "validation_error": validation_error,
                    }))?
                );
                Ok(())
            }
        },
        Command::TtyAudio { command } => match command {
            TtyAudioCommand::Encode { input, chunk_ms } => {
                tty_audio::encode_to_stdout(&input, chunk_ms)
            }
            TtyAudioCommand::Decode { output, recovery } => {
                tty_audio::decode_from_stdin_to_wav_with_policy(&output, recovery.into())
            }
            TtyAudioCommand::DecodeTranscript => run_tty_transcript_decoder(),
            TtyAudioCommand::RetransmitPlan { recovery } => {
                let plan = tty_audio::retransmit_plan_from_stdin(recovery.into())?;
                println!("{}", serde_json::to_string(&plan)?);
                Ok(())
            }
            TtyAudioCommand::Control { command } => match command {
                TtyAudioControlCommand::Handshake {
                    min_version,
                    max_version,
                    supported_codecs,
                } => tty_audio::emit_control_frame_to_stdout(
                    &tty_audio::TtyControlFrame::Handshake {
                        min_version,
                        max_version,
                        supported_codecs,
                    },
                ),
                TtyAudioControlCommand::HandshakeAck {
                    negotiated_version,
                    negotiated_codec,
                } => tty_audio::emit_control_frame_to_stdout(
                    &tty_audio::TtyControlFrame::HandshakeAck {
                        negotiated_version,
                        negotiated_codec,
                    },
                ),
                TtyAudioControlCommand::Ack { up_to_seq } => {
                    tty_audio::emit_control_frame_to_stdout(&tty_audio::TtyControlFrame::Ack {
                        up_to_seq,
                    })
                }
                TtyAudioControlCommand::Backpressure { remaining_capacity } => {
                    tty_audio::emit_control_frame_to_stdout(
                        &tty_audio::TtyControlFrame::Backpressure { remaining_capacity },
                    )
                }
                TtyAudioControlCommand::RetransmitRequest { sequences } => {
                    tty_audio::emit_control_frame_to_stdout(
                        &tty_audio::TtyControlFrame::RetransmitRequest { sequences },
                    )
                }
                TtyAudioControlCommand::RetransmitResponse { sequences } => {
                    tty_audio::emit_control_frame_to_stdout(
                        &tty_audio::TtyControlFrame::RetransmitResponse { sequences },
                    )
                }
                TtyAudioControlCommand::RetransmitLoop { recovery, rounds } => {
                    tty_audio::emit_retransmit_loop_from_stdin(recovery.into(), rounds)
                }
            },

            // bd-2xe.4: convenience send-control command
            TtyAudioCommand::SendControl { frame_type } => send_control_frame(frame_type),

            // bd-2xe.4: convenience retransmit command
            TtyAudioCommand::Retransmit { recovery, rounds } => {
                tty_audio::emit_retransmit_loop_from_stdin(recovery.into(), rounds)
            }
        },
        Command::Tui { db, command: None } => franken_whisper::tui::run_tui(db),
        Command::Tui {
            command: Some(TuiCommand::Listen(args)),
            ..
        } => {
            if args.tty_frames {
                return Err(FwError::InvalidRequest(
                    "--tty-frames is a robot listen output mode; use fw robot listen --tty-frames"
                        .to_owned(),
                ));
            }
            if args.list_devices {
                let devices = franken_whisper::capture::enumerate_input_devices()?;
                if devices.is_empty() {
                    eprintln!("No microphone or other input device found.");
                }
                for device in devices {
                    let default = if device.is_default { " (default)" } else { "" };
                    println!("{}{default}", device.name);
                }
                return Ok(());
            }
            franken_whisper::tui::run_live_listen_tui(args.to_listen_config()?)
        }
        Command::Youtube(command) => match command {
            cli::YoutubeCommand::Run(args) => {
                let opts = args.to_options()?;
                let summary = franken_whisper::youtube::pipeline::run(&opts)?;
                if !args.robot {
                    if args.json_summary {
                        println!("{}", serde_json::to_string_pretty(&summary)?);
                    } else {
                        println!(
                            "YouTube ingestion: {} done, {} skipped, {} videos failed, {} sources failed{}",
                            summary.done.len(),
                            summary.skipped.len(),
                            summary.failed.len(),
                            summary.failed_sources.len(),
                            if summary.cancelled {
                                " (cancelled)"
                            } else {
                                ""
                            },
                        );
                        for f in &summary.failed {
                            eprintln!("  failed {}: {} — {}", f.id, f.title, f.error);
                        }
                        for source in &summary.failed_sources {
                            eprintln!(
                                "  failed {} {}: {}",
                                source.kind, source.input, source.error
                            );
                        }
                        use franken_whisper::youtube::pipeline::PartialTranscriptOutput;
                        for (id, output) in &summary.partial_transcripts {
                            match output {
                                PartialTranscriptOutput::Saved { path } => {
                                    eprintln!("  incomplete transcript for {id}: {path}");
                                }
                                PartialTranscriptOutput::WriteFailed { error } => {
                                    eprintln!(
                                        "  could not save incomplete transcript for {id}: {error}"
                                    );
                                }
                            }
                        }
                    }
                }
                // Robot mode (bd-27v1.1): the streamed NDJSON events ending in
                // youtube.run_complete are the entire stdout contract; no
                // trailing human/summary output is appended.
                // Any failed video is a non-zero outcome; cancellation is
                // surfaced through the global shutdown exit code in main().
                if (!summary.failed.is_empty() || !summary.failed_sources.is_empty())
                    && !summary.cancelled
                {
                    return Err(FwError::Unsupported(format!(
                        "{} youtube video(s) failed, {} input source(s) failed",
                        summary.failed.len(),
                        summary.failed_sources.len()
                    )));
                }
                Ok(())
            }
            cli::YoutubeCommand::Search(search_args) => {
                franken_whisper::cli::run_youtube_search(&search_args)
            }
            cli::YoutubeCommand::Enrich(enrich_args) => {
                franken_whisper::cli::run_youtube_enrich(&enrich_args)
            }
        },
    }
}

/// Open a run-history store only if it already exists; `Ok(None)` for a
/// missing path, so read-only history commands never create a database.
fn open_existing_history(db: &std::path::Path) -> FwResult<Option<RunStore>> {
    if !db.try_exists()? {
        return Ok(None);
    }
    RunStore::open(db).map(Some)
}

fn load_routing_history_details(
    store: &RunStore,
    run_id: Option<&str>,
    limit: usize,
) -> FwResult<Vec<StoredRunDetails>> {
    if let Some(run_id) = run_id {
        return Ok(store.load_run_details(run_id)?.into_iter().collect());
    }

    store.load_recent_run_details(limit)
}

fn backends_command_output() -> FwResult<String> {
    let report = build_backends_report();
    Ok(serde_json::to_string(&backends_discovery_value(&report))?)
}

// ---------------------------------------------------------------------------
// bd-2xe.4: send-control helper
// ---------------------------------------------------------------------------

/// Emit a control frame to stdout based on the simplified `ControlFrameKind`.
///
/// - `Handshake` emits a default handshake with protocol v1 and the standard
///   codec.
/// - `Eof` emits an end-of-stream control frame.
/// - `Reset` emits a stream-reset control frame.
fn send_control_frame(kind: ControlFrameKind) -> FwResult<()> {
    match kind {
        ControlFrameKind::Handshake => {
            tty_audio::emit_control_frame_to_stdout(&tty_audio::TtyControlFrame::Handshake {
                min_version: 1,
                max_version: 1,
                supported_codecs: vec!["mulaw+zlib+b64".to_owned()],
            })
        }
        ControlFrameKind::Eof => tty_audio::emit_session_close(
            &mut std::io::stdout().lock(),
            tty_audio::SessionCloseReason::Normal,
            None,
        ),
        ControlFrameKind::Reset => tty_audio::emit_session_close(
            &mut std::io::stdout().lock(),
            tty_audio::SessionCloseReason::Error,
            None,
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use serde_json::json;

    use super::{backends_command_output, load_routing_history_details};
    use franken_whisper::model::{
        BackendKind, BackendParams, InputSource, RunReport, TranscribeRequest, TranscriptionResult,
    };
    use franken_whisper::storage::RunStore;
    use tempfile::tempdir;

    #[test]
    fn rejected_arguments_name_the_option_but_never_a_typed_value() {
        use clap::Parser as _;

        for (args, expected) in [
            (
                &["listen", "--source", "/private/call.wav"][..],
                ": invalid value for `--source <SOURCE>` (accepts mic, stdin-pcm, tty-audio, file-replay)",
            ),
            (
                &["run", "--input", "--my-patient.wav"][..],
                ": argument 4 is not an option of this command",
            ),
            (
                &["run", "--input", "/private/call.wav", "--inputs", "x"][..],
                ": argument 5 is not an option of this command (did you mean `--input`?)",
            ),
            (
                &[
                    "run",
                    "--input",
                    "/private/call.wav",
                    "--langage=/private/x",
                ][..],
                ": argument 5 is not an option of this command (did you mean `--language`?)",
            ),
            (
                &["run", "/private/call.wav"][..],
                ": a value was given without its option",
            ),
        ] {
            let args: Vec<_> = ["fw", "robot"]
                .iter()
                .chain(args)
                .map(std::ffi::OsString::from)
                .collect();
            let error = super::Cli::try_parse_from(&args).expect_err("rejected");
            assert_eq!(
                super::rejected_arguments(&error, &args),
                expected,
                "{args:?}"
            );
        }
    }

    #[test]
    fn human_recovery_labels_incomplete_output_and_preserves_canonical_text() {
        use franken_whisper::error::{RecoverableTranscript, RecoveryStatus};

        let text = " Café\n你好 — retained words.";
        let error = super::FwError::RunIncomplete {
            artifacts: None,
            cause: Box::new(super::FwError::Storage("database unavailable".to_owned())),
            recovery: Box::new(RecoverableTranscript {
                schema_version: "franken-whisper-recoverable-transcript-v1",
                status: RecoveryStatus::Incomplete,
                run_id: "recover-run".to_owned(),
                failed_stage: "persist".to_owned(),
                completed_stage: "punctuate".to_owned(),
                backend: "whisper_cpp".to_owned(),
                language: Some("en".to_owned()),
                transcript: text.to_owned(),
                segments: Vec::new(),
            }),
        };
        for input in [None, Some("recording.wav")] {
            let mut bytes = Vec::new();
            super::write_human_recovery(&mut bytes, &error, input).expect("render recovery");
            let output = String::from_utf8(bytes).expect("UTF-8 output");
            assert!(output.contains("Partial transcript — incomplete run recover-run"));
            assert!(output.contains("persist failed; completed through punctuate"));
            assert!(output.ends_with(&format!("{text}\n")));
            assert_eq!(output.contains("==> recording.wav <=="), input.is_some());
            assert_eq!(error.error_code(), "FW-STORAGE");
        }
        let mut bytes = Vec::new();
        super::write_human_recovery(
            &mut bytes,
            &super::FwError::InvalidRequest("missing input".to_owned()),
            Some("missing.wav"),
        )
        .expect("no recovery");
        assert!(bytes.is_empty());
    }

    fn fixture_report(run_id: &str, db_path: &Path) -> RunReport {
        RunReport {
            run_id: run_id.to_owned(),
            trace_id: format!("trace-{run_id}"),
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
                language: Some("en".to_owned()),
                translate: false,
                diarize: false,
                persist: true,
                db_path: db_path.to_path_buf(),
                timeout_ms: None,
                backend_params: BackendParams::default(),
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "test transcript".to_owned(),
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
            replay: franken_whisper::model::ReplayEnvelope::default(),
        }
    }

    #[test]
    fn a_replay_pack_that_cannot_be_written_is_a_warning_of_the_run() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut report = fixture_report("run-1", Path::new("db.sqlite3"));

        assert_eq!(super::write_replay_pack(None, &mut report), None);
        let pack = super::write_replay_pack(Some(dir.path()), &mut report);
        assert_eq!(pack, Some(dir.path().join("run-1")));
        assert!(dir.path().join("run-1/repro.lock").is_file());
        assert!(report.warnings.is_empty());

        // A file stands where the pack's folder should go.
        report.run_id = "run-2".to_owned();
        std::fs::write(dir.path().join("run-2"), "in the way").expect("file");
        let pack = super::write_replay_pack(Some(dir.path()), &mut report);
        assert_eq!(pack, None);
        assert!(
            report.warnings[0].contains("run-2"),
            "{:?}",
            report.warnings
        );
    }

    #[test]
    fn backends_command_output_matches_robot_contract() {
        let line = backends_command_output().expect("backends command should serialize");
        let parsed: serde_json::Value =
            serde_json::from_str(&line).expect("backends command output should be valid json");

        assert_eq!(parsed["event"], "backends.discovery");
        assert_eq!(
            parsed["schema_version"],
            franken_whisper::robot::ROBOT_SCHEMA_VERSION
        );
        assert!(parsed["backends"].is_array());
    }

    #[test]
    fn sortformer_audio_duration_uses_an_inclusive_millisecond_ceiling() {
        assert_eq!(super::sortformer_audio_duration_ms(0).expect("zero"), 0);
        assert_eq!(
            super::sortformer_audio_duration_ms(1).expect("one sample"),
            1
        );
        assert_eq!(
            super::sortformer_audio_duration_ms(16_000).expect("one second"),
            1_000
        );
        assert_eq!(
            super::sortformer_audio_duration_ms(16_001).expect("one second plus one sample"),
            1_001
        );
    }

    #[test]
    fn runs_exports_saved_results_without_source_audio_or_inference() {
        use franken_whisper::model::{OutputFormat, TranscriptionSegment};

        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("history.sqlite3");
        let mut report = fixture_report("saved-export", &db_path);
        let missing_audio = dir.path().join("removed-source.wav");
        report.request.input = InputSource::File {
            path: missing_audio.clone(),
        };
        report.input_path = missing_audio.display().to_string();
        report.result.transcript = "bonjour".to_owned();
        report.result.language = Some("fr".to_owned());
        report.result.raw_output = json!({"original_decoder": "preserved"});
        report.result.artifact_paths = vec!["old/meeting.txt".to_owned()];
        report.result.segments = vec![TranscriptionSegment {
            start_sec: Some(0.25),
            end_sec: Some(1.75),
            text: "bonjour".to_owned(),
            speaker: Some("Speaker 1".to_owned()),
            confidence: Some(0.9),
        }];
        RunStore::open(&db_path)
            .expect("store")
            .persist_report(&report)
            .expect("persist");
        assert!(!missing_audio.exists());
        let prefix = dir.path().join("exports/meeting");

        super::run(super::Cli {
            command: super::Command::Runs(franken_whisper::cli::RunsArgs {
                db: db_path.clone(),
                id: Some(report.run_id.clone()),
                search: None,
                input: None,
                backend: None,
                since: None,
                until: None,
                offset: 0,
                speaker_review: false,
                reopen_speaker_review: false,
                live_speaker_labels: false,
                speaker_name: Vec::new(),
                export: vec![OutputFormat::Txt, OutputFormat::Srt, OutputFormat::JsonFull],
                output_prefix: Some(prefix.clone()),
                limit: 20,
                format: super::RunsOutputFormat::Json,
            }),
        })
        .expect("export saved result");

        assert_eq!(
            std::fs::read_to_string(prefix.with_extension("srt")).expect("SRT"),
            "1\n00:00:00,250 --> 00:00:01,750\n[Speaker 1] bonjour\n\n"
        );
        let exported: TranscriptionResult = serde_json::from_slice(
            &std::fs::read(prefix.with_extension("json_full")).expect("full JSON"),
        )
        .expect("parse full JSON");
        assert_eq!(exported.language, report.result.language);
        assert_eq!(exported.raw_output, report.result.raw_output);
        assert_eq!(exported.segments, report.result.segments);
        assert_eq!(
            exported.artifact_paths,
            ["txt", "srt", "json_full"]
                .iter()
                .map(|ext| prefix.with_extension(ext).display().to_string())
                .collect::<Vec<_>>()
        );

        let named = |name: &str| {
            let mut arguments = vec!["fw", "runs", "--id", report.run_id.as_str(), "--db"];
            arguments.push(db_path.to_str().expect("UTF-8 path"));
            arguments.extend(["--export", "md", "--speaker-name", name, "--output-prefix"]);
            arguments.push(prefix.to_str().expect("UTF-8 path"));
            super::run(<super::Cli as clap::Parser>::try_parse_from(arguments).expect("arguments"))
        };
        assert!(named("Speaker 2=Ann").is_err());
        assert!(!prefix.with_extension("md").exists());
        named("Speaker 1=Ann").expect("export with a name");
        assert_eq!(
            std::fs::read_to_string(prefix.with_extension("md")).expect("Markdown"),
            "# meeting\n\n**Ann** *(0:00)*: bonjour\n"
        );

        let stored = RunStore::open(&db_path)
            .expect("reopen history")
            .load_export_result(&report.run_id)
            .expect("reload result")
            .expect("stored result");
        assert_eq!(stored.artifact_paths, vec!["old/meeting.txt"]);
        assert_eq!(stored.segments, report.result.segments);
    }

    #[test]
    fn runs_propagates_requested_artifact_failure() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("history.sqlite3");
        RunStore::open(&db_path)
            .expect("store")
            .persist_report(&fixture_report("failed-export", &db_path))
            .expect("persist");
        let prefix = dir.path().join("meeting");
        std::fs::create_dir(prefix.with_extension("txt")).expect("conflicting destination");

        let error = super::run(super::Cli {
            command: super::Command::Runs(franken_whisper::cli::RunsArgs {
                db: db_path,
                id: Some("failed-export".to_owned()),
                search: None,
                input: None,
                backend: None,
                since: None,
                until: None,
                offset: 0,
                speaker_review: false,
                reopen_speaker_review: false,
                live_speaker_labels: false,
                speaker_name: Vec::new(),
                export: vec![franken_whisper::model::OutputFormat::Txt],
                output_prefix: Some(prefix.clone()),
                limit: 20,
                format: super::RunsOutputFormat::Ndjson,
            }),
        })
        .expect_err("requested export cannot silently succeed");

        assert!(error.to_string().contains("not a regular file"));
        assert!(prefix.with_extension("txt").is_dir());
    }

    #[test]
    fn history_queries_never_create_a_missing_database() {
        let dir = tempdir().expect("tempdir");
        let missing = dir.path().join("never-created.sqlite3");
        assert!(
            super::open_existing_history(&missing)
                .expect("probe")
                .is_none()
        );
        let created: Vec<_> = std::fs::read_dir(dir.path())
            .expect("read dir")
            .filter_map(Result::ok)
            .map(|entry| entry.file_name())
            .collect();
        assert!(created.is_empty(), "no files may be created: {created:?}");

        let existing = dir.path().join("existing.sqlite3");
        RunStore::open(&existing)
            .expect("create store")
            .persist_report(&fixture_report("history-run", &existing))
            .expect("persist");
        let store = super::open_existing_history(&existing)
            .expect("open")
            .expect("existing store opens");
        assert_eq!(store.list_recent_runs(5).expect("list").len(), 1);
    }

    #[test]
    fn load_routing_history_details_returns_specific_run_when_present() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("routing_history_specific.sqlite3");
        let store = RunStore::open(&db_path).expect("store");
        let report = fixture_report("routing-run", &db_path);
        store.persist_report(&report).expect("persist");

        let details =
            load_routing_history_details(&store, Some("routing-run"), 10).expect("load details");
        assert_eq!(details.len(), 1, "specific run should yield one record");
        assert_eq!(details[0].run_id, "routing-run");
    }

    #[test]
    fn load_routing_history_details_propagates_corrupt_run_errors() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("routing_history_corrupt.sqlite3");
        let store = RunStore::open(&db_path).expect("store");

        let older = fixture_report("routing-good", &db_path);
        let mut newer = fixture_report("routing-bad", &db_path);
        newer.started_at_rfc3339 = "2026-02-22T00:00:02Z".to_owned();
        newer.finished_at_rfc3339 = "2026-02-22T00:00:03Z".to_owned();

        store.persist_report(&older).expect("persist good");
        store.persist_report(&newer).expect("persist bad");

        let connection =
            franken_whisper::storage::BlockingConnection::open(db_path.display().to_string())
                .expect("conn");
        connection
            .execute_with_params(
                "UPDATE runs SET result_json = ?1 WHERE id = ?2",
                &[
                    fsqlite_types::value::SqliteValue::Text("not valid json".to_owned().into()),
                    fsqlite_types::value::SqliteValue::Text("routing-bad".to_owned().into()),
                ],
            )
            .expect("corrupt result_json");

        let error = load_routing_history_details(&store, None, 10)
            .expect_err("corrupt run should surface an error");
        assert!(
            error.to_string().contains("invalid result_json"),
            "error should expose the corrupt run details: {error}"
        );
    }
}
