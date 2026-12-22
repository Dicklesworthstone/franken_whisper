//! Structured logging configuration for franken_whisper.
//!
//! Initializes a `tracing` subscriber with:
//! - `RUST_LOG` environment filter support
//! - Default level: WARN (`RUST_LOG=info` restores the per-stage and routing
//!   diagnostics; run outcomes are already in the command's own output)
//! - JSON output when `RUST_LOG_FORMAT=json`
//! - Human-readable output otherwise
//!
//! Also draws the [`ProgressLine`], which shares stderr with those messages.

use std::io::{self, IsTerminal as _, Write};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use tracing_subscriber::EnvFilter;

use crate::orchestrator::{ProgressSink, RunProgress};
use crate::youtube::render::format_timestamp_label;

/// Filter used when `RUST_LOG` is unset.
const DEFAULT_FILTER: &str = "franken_whisper=warn";

/// Characters of the progress line now on the terminal; 0 without one. Whoever
/// writes to stderr during a run holds it, so messages and line never mix.
static LINE_WIDTH: Mutex<usize> = Mutex::new(0);

/// Write `text` over the progress line; an empty text takes the line away.
fn draw_line(out: &mut impl Write, width: &mut usize, text: &str) -> io::Result<()> {
    if text.is_empty() && *width == 0 {
        return Ok(());
    }
    // Spaces cover the old text on every terminal, unlike an escape code.
    let mut line = format!("\r{text:<width$}", width = *width);
    if text.is_empty() {
        line.push('\r');
    }
    *width = text.chars().count();
    out.write_all(line.as_bytes())?;
    out.flush()
}

/// Messages waiting for a view that owns the terminal; `None` without one.
static HELD: Mutex<Option<Vec<u8>>> = Mutex::new(None);

/// Once this many bytes wait, later messages are dropped.
const MAX_HELD_BYTES: usize = 1 << 20;

/// Add `message` to those `waiting` while there is room, and say so once
/// there is none.
fn hold(waiting: &mut Vec<u8>, message: &[u8], limit: usize) {
    if waiting.len() < limit {
        waiting.extend_from_slice(message);
        if waiting.len() >= limit {
            waiting.extend_from_slice(b"Later messages were dropped; `2> FILE` keeps them all.\n");
        }
    }
}

/// Keeps log messages off the terminal while a view is drawn there; they
/// would land in the middle of it. Dropping this value prints them.
pub struct HeldMessages(());

impl HeldMessages {
    /// Messages redirected to a file or a pipe disturb nothing and go through.
    #[must_use]
    pub fn start() -> Self {
        if io::stderr().is_terminal() {
            *HELD.lock().unwrap_or_else(PoisonError::into_inner) = Some(Vec::new());
        }
        Self(())
    }
}

impl Drop for HeldMessages {
    fn drop(&mut self) {
        let held = HELD.lock().unwrap_or_else(PoisonError::into_inner).take();
        let _ = io::stderr().write_all(&held.unwrap_or_default());
    }
}

/// Stderr for log messages, which take the place of the progress line. The
/// line comes back below them at its next update.
struct LogWriter;

impl Write for LogWriter {
    fn write(&mut self, message: &[u8]) -> io::Result<usize> {
        let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(waiting) = held.as_mut() {
            hold(waiting, message, MAX_HELD_BYTES);
            return Ok(message.len());
        }
        drop(held);
        let mut width = LINE_WIDTH.lock().unwrap_or_else(PoisonError::into_inner);
        let mut stderr = io::stderr().lock();
        draw_line(&mut stderr, &mut width, "")?;
        stderr.write(message)
    }

    fn flush(&mut self) -> io::Result<()> {
        io::stderr().flush()
    }
}

/// What the progress line says.
#[derive(Default)]
struct Position {
    stage: String,
    length: Option<f64>,
    reached: Option<f64>,
}

impl Position {
    fn update(&mut self, progress: RunProgress) {
        match progress {
            RunProgress::Length { seconds } => self.length = Some(seconds),
            RunProgress::Stage { name } => {
                self.stage = name;
                self.reached = None;
            }
            RunProgress::Reached { seconds } => {
                self.reached = Some(self.reached.map_or(seconds, |before| before.max(seconds)));
            }
        }
    }

    fn line(&self, elapsed: Duration) -> String {
        let activity = match self.stage.as_str() {
            // For a microphone this is the recording itself.
            "" | "ingest" | "normalize" => "Reading the audio",
            "vad" => "Finding the speech",
            "separate" => "Separating the voices",
            "backend" => "Transcribing",
            "diarize" => "Finding the speakers",
            "persist" => "Saving",
            _ => "Working on the text",
        };
        let position = match (self.reached, self.length) {
            (Some(reached), Some(length)) => format!(
                ": {} of {}",
                format_timestamp_label(reached.min(length)),
                format_timestamp_label(length)
            ),
            _ => String::new(),
        };
        let elapsed = format_timestamp_label(elapsed.as_secs_f64());
        format!("{activity}{position} ({elapsed} so far)")
    }
}

/// One line on the terminal that says how far a run is. It comes up after a
/// second and is gone once this value is dropped.
pub struct ProgressLine {
    /// `None` tells the painter to stop.
    updates: mpsc::Sender<Option<RunProgress>>,
    painter: Option<JoinHandle<()>>,
}

impl ProgressLine {
    /// Without `wanted`, or when stderr is no terminal, nothing is written.
    #[must_use]
    pub fn start(wanted: bool) -> Self {
        let (updates, inbox) = mpsc::channel();
        let painter = (wanted && io::stderr().is_terminal())
            .then(|| {
                std::thread::Builder::new()
                    .name("progress-line".to_owned())
                    .spawn(move || paint(&inbox))
                    .ok()
            })
            .flatten();
        Self { updates, painter }
    }

    /// Where the run reports to.
    #[must_use]
    pub fn sink(&self) -> ProgressSink {
        let updates = self.updates.clone();
        // Without a painter nobody listens, and sending fails harmlessly.
        Arc::new(move |progress| {
            let _ = updates.send(Some(progress));
        })
    }
}

impl Drop for ProgressLine {
    fn drop(&mut self) {
        let _ = self.updates.send(None);
        if let Some(painter) = self.painter.take() {
            let _ = painter.join();
        }
    }
}

/// Redraw the line every second until told to stop. A line that cannot be
/// written is no reason to disturb the run.
fn paint(inbox: &mpsc::Receiver<Option<RunProgress>>) {
    const TICK: Duration = Duration::from_secs(1);
    let draw = |text: &str| {
        let mut width = LINE_WIDTH.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = draw_line(&mut io::stderr().lock(), &mut width, text);
    };
    let started = Instant::now();
    let mut position = Position::default();
    let mut next = started + TICK;
    loop {
        match inbox.recv_timeout(next.saturating_duration_since(Instant::now())) {
            Ok(Some(progress)) => position.update(progress),
            Ok(None) | Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {
                draw(&position.line(started.elapsed()));
                next += TICK;
            }
        }
    }
    draw("");
}

/// Initialize the global tracing subscriber.
///
/// Call this once at program startup (main.rs).
/// Safe to call multiple times (subsequent calls are no-ops).
pub fn init() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(DEFAULT_FILTER));

    let is_json = std::env::var("RUST_LOG_FORMAT")
        .map(|v| v.eq_ignore_ascii_case("json"))
        .unwrap_or(false);

    // Colour codes belong on a terminal, not in a redirected log.
    let color = std::io::stderr().is_terminal()
        && std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty());

    let subscriber = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(|| LogWriter)
        .with_ansi(color)
        .with_target(true)
        .with_thread_ids(false)
        .with_file(false)
        .with_line_number(false);

    if is_json {
        let _ = subscriber.json().try_init();
    } else {
        let _ = subscriber.try_init();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_does_not_panic() {
        // Calling init() should not panic even if called multiple times
        init();
        init();
    }

    #[test]
    fn the_progress_line_says_what_runs_and_how_far_it_is() {
        let mut position = Position::default();
        let mut line = |progress, elapsed| {
            position.update(progress);
            position.line(Duration::from_secs(elapsed))
        };
        let stage = |name: &str| RunProgress::Stage {
            name: name.to_owned(),
        };
        let reached = |seconds| RunProgress::Reached { seconds };

        assert_eq!(
            line(stage("normalize"), 1),
            "Reading the audio (0:01 so far)"
        );
        line(RunProgress::Length { seconds: 13_570.0 }, 2);
        assert_eq!(line(stage("backend"), 3), "Transcribing (0:03 so far)");
        assert_eq!(
            line(reached(200.4), 65),
            "Transcribing: 3:20 of 3:46:10 (1:05 so far)"
        );
        // Words can be reported out of order, and end after the recording.
        assert_eq!(
            line(reached(30.0), 66),
            "Transcribing: 3:20 of 3:46:10 (1:06 so far)"
        );
        assert_eq!(
            line(reached(13_571.0), 900),
            "Transcribing: 3:46:10 of 3:46:10 (15:00 so far)"
        );
        // Another stage starts at the beginning of the recording again.
        assert_eq!(
            line(stage("diarize"), 901),
            "Finding the speakers (15:01 so far)"
        );
        assert_eq!(
            line(stage("align"), 902),
            "Working on the text (15:02 so far)"
        );
    }

    #[test]
    fn a_shorter_progress_line_covers_the_longer_one_before_it() {
        let mut screen = Vec::new();
        let mut width = 0;
        for text in ["", "abcdef", "xy", "", ""] {
            draw_line(&mut screen, &mut width, text).expect("a Vec takes every write");
        }
        assert_eq!(
            String::from_utf8(screen).expect("ASCII"),
            "\rabcdef\rxy    \r  \r"
        );
    }

    #[test]
    fn log_messages_wait_while_a_view_owns_the_terminal() {
        // Other tests may log at the same time, so look for this message only.
        let held = || HELD.lock().unwrap_or_else(PoisonError::into_inner);
        *held() = Some(Vec::new());
        let view = HeldMessages(());
        LogWriter.write_all(b"held for the view\n").expect("held");
        let waiting = held().clone().expect("still waiting");
        assert!(String::from_utf8_lossy(&waiting).contains("held for the view\n"));

        drop(view);
        assert!(held().is_none(), "later messages go straight to stderr");
    }

    #[test]
    fn too_many_waiting_messages_end_with_one_notice() {
        let mut waiting = Vec::new();
        for message in ["first\n", "second\n", "third\n", "fourth\n"] {
            hold(&mut waiting, message.as_bytes(), 10);
        }
        assert_eq!(
            String::from_utf8_lossy(&waiting),
            "first\nsecond\nLater messages were dropped; `2> FILE` keeps them all.\n"
        );
    }

    #[test]
    fn env_filter_accepts_global_level() {
        // `RUST_LOG=warn` is a valid operator choice and intentionally does
        // not contain the crate name. The previous assertion depended on the
        // developer's ambient environment and failed whenever a global level
        // was configured.
        let filter = EnvFilter::try_new("warn").expect("global level filter");
        assert!(format!("{filter:?}").to_ascii_lowercase().contains("warn"));
    }

    #[test]
    fn default_filter_targets_the_crate_at_warn() {
        // Validates the exact filter string used in production init().
        let filter = EnvFilter::try_new(DEFAULT_FILTER).expect("default filter parses");
        let dbg = format!("{filter:?}").to_ascii_lowercase();
        assert!(
            dbg.contains("franken_whisper") && dbg.contains("warn"),
            "default filter should target franken_whisper crate at warn: {dbg}"
        );
    }

    #[test]
    fn env_filter_with_multiple_targets_does_not_panic() {
        // Edge case: a user could set RUST_LOG to a multi-target directive.
        // Verify that EnvFilter accepts compound directives without panicking.
        let filter = EnvFilter::new("franken_whisper=trace,hyper=warn,tower=off");
        let dbg = format!("{filter:?}");
        assert!(dbg.contains("franken_whisper"));
    }
}
