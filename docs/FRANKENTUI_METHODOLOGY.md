# FRANKENTUI_METHODOLOGY.md

> Planning methodology for the optional TUI feature in franken_whisper,
> covering the separation between robot mode and TUI mode, the integration
> with the `ftui-*` crates, and guidelines for extending the TUI.

---

## 1. Design Principles

franken_whisper is agent-first. The primary interface is robot mode: line-oriented
NDJSON output with a versioned schema, designed for machine consumption. The TUI is
a secondary, optional interface for human operators who want to inspect runs,
segments, and pipeline events interactively.

This ordering is not negotiable. Robot mode correctness and schema stability always
take priority. TUI features must never alter the pipeline's behavior, output
contracts, or persistence format.

---

## 2. Feature Gating

The TUI is behind the `tui` Cargo feature, which is on by default so that the
released programs contain it:

```toml
[features]
default = ["tui"]
tui = ["dep:ftui-core", "dep:ftui-layout", "dep:ftui-render", "dep:ftui-style", "dep:ftui-text"]
```

Built with `--no-default-features`, `run_tui()` returns an error:

```rust
#[cfg(not(feature = "tui"))]
pub fn run_tui(_db_path: std::path::PathBuf) -> FwResult<()> {
    Err(FwError::Unsupported(
        "this program was built without its default `tui` feature".to_owned(),
    ))
}
```

When `tui` is enabled, five crates of `../frankentui` provide the terminal session
(`ftui-core`, through `crossterm`), layout, drawing, styles and text wrapping. The
`ftui` crate itself is not among them: it brings in `ftui-runtime`, which only a
nightly compiler builds on Unix, and this project's programs are built with a
stable one. `src/tui.rs` has its own event loop (`show`) and its own bordered
paragraph (`widgets`) for that reason.

This means the TUI adds zero compile-time or runtime cost when the feature is off.

---

## 3. Robot Mode vs. TUI Mode

### Robot Mode (Agent-First)

- Entry point: `franken_whisper robot run <args>`
- Output: NDJSON to stdout, one line per event.
- Schema version: `ROBOT_SCHEMA_VERSION` (currently `"1.1.0"` — the additive listen-family bump), included in every line.
- Event types:
  `run_start`, `stage`, `run_complete`, `run_error`,
  diagnostic/introspection events such as `backends.discovery` and `health.report`,
  `routing_decision` output from `franken_whisper robot routing-history`,
  and speculative streaming events such as
  `transcript.partial`, `transcript.confirm`, `transcript.retract`,
  `transcript.correct`, and `transcript.speculation_stats`, plus the live
  listen family (`listen.session_start`, `speech_started`,
  `transcript.delta`, `utterance_end`, `listen.warning`,
  `listen.session_stats`) and default-off adaptive `listen.controller`
  decisions emitted by `fw robot listen`, plus the `youtube.*` ingestion
  lifecycle emitted by `fw youtube run --robot`.
- Streaming: pipeline events arrive via `mpsc::channel` from `FrankenWhisperEngine::transcribe_with_stream` and are emitted as they arrive.
- Contract: deterministic where possible, explicit error codes, no human decoration mixed with machine output.
- Introspection: `franken_whisper robot schema` emits a self-describing JSON document with required fields and examples for every event type.

### TUI Mode (Human-First)

- Entry points: `fw tui` for the run history, `fw tui listen` for a live session.
- Output: interactive terminal UI on the terminal's alternate screen. After `fw tui listen` closes, it prints the session's transcript.
- `fw tui` reads from frankensqlite (`RunStore`) on startup and on periodic ticks (every 7.5 seconds, via 500ms tick with reload every 15 ticks). It runs no transcriptions. DB path: `--db`, else the `FRANKEN_WHISPER_DB` env var, else `.franken_whisper/storage.sqlite3`.
- `fw tui listen` runs the session of `fw robot listen` on a worker thread and draws its events (`LiveListenApp`).

### Key Separation Rules

1. TUI code lives entirely in `src/tui.rs`, wrapped in `#[cfg(feature = "tui")] mod enabled`.
2. TUI never imports or calls robot mode functions. Robot mode never imports TUI.
3. The pipeline (`src/orchestrator.rs`) has no knowledge of TUI existence.
4. Both modes share the same data model (`src/model.rs`) and storage layer (`src/storage.rs`).
5. While a view is drawn, log messages wait (`logging::HeldMessages`) and appear on stderr after it closes.

---

## 4. Current TUI Architecture

### Application Structure

The TUI follows the Model-View-Update (MVU) architecture. `show` draws a `View`
and passes it keys and ticks until it closes:

```
WhisperTuiApp (state)
    |
    +-- View::update(Msg) -> Next   (state transitions; stay or close)
    +-- View::view(&self, Frame)    (rendering)
    +-- View::TICK                  (time between two ticks)
```

**State** (`WhisperTuiApp`):
- `db_path: PathBuf` -- frankensqlite database location.
- `runs: Vec<RunSummary>` -- recent runs (capped at `RUNS_LIMIT = 64`).
- `selected_run: usize` -- index of the highlighted run.
- `details: Option<StoredRunDetails>` -- full details for the selected run (segments, events, etc.).
- `focus: FocusPane` -- which pane has keyboard focus (`Runs`, `Timeline`, `Events`).
- `timeline_scroll: u16` / `events_scroll: u16` -- scroll offsets for detail panes, in wrapped rows.
- `timeline_end` / `events_end: Cell<u16>` -- the last offset worth scrolling to, set while drawing.
- `show_help: bool` -- help overlay toggle.
- `status_line: String` -- status message in the header.
- `tick_count: u64` -- monotonic tick counter for periodic refresh.

**Messages** (`Msg`):
- `Key(KeyEvent)` -- keyboard input.
- `Tick` -- every 500 ms (`View::TICK`).

### Screen Layout

```
+------------------------------------------------------------------+
| franken_whisper :: Loaded N runs ...                              |
+--------------------+---------------------------------------------+
|                    |                                             |
|  Runs [FOCUS]      |  Transcript Timeline                       |
|  > Feb 22 09:41 So |  000 00:00:00 -> 00:01:02 segment text    |
|    Feb 21 17:05 We |  001 00:01:02 -> 00:02:15 ...             |
|    ...             |                                             |
|                    +---------------------------------------------+
|                    |  Stage Events of 94e0435c-..., whisper_cpp  |
|                    |  001 [ingest] ingest.start | materializing  |
|                    |  002 [ingest] ingest.ok | input materialized|
+--------------------+---------------------------------------------+
| q quit | h/? help | Tab/Shift+Tab focus=Runs | Up/Down navigate  |
+------------------------------------------------------------------+
```

Three panes:
- **Runs** (left, 33%): recent runs, each with its start in local time and the beginning of its text; `>` marks the selected one.
- **Transcript Timeline** (right-top, ~62%): segments for the selected run with timestamps, speaker labels, and confidence scores.
- **Stage Events** (right-bottom, ~38%): pipeline events for the selected run showing sequence, stage, code, and message. The title gives the run ID and backend.

Compact mode: when terminal is smaller than 70x16 characters, the layout collapses to a single-pane summary.

Help overlay: toggled with `h` or `?`, rendered as a centered bordered rectangle.

### Keyboard Controls

| Key              | Action                                    |
|-----------------|-------------------------------------------|
| Tab             | Cycle focus forward: Runs -> Timeline -> Events -> Runs |
| Shift+Tab       | Cycle focus backward                       |
| Up/Down         | In Runs: move selection. In Timeline/Events: scroll. |
| PageUp/PageDown | Move/scroll by 8 units                     |
| Home/End        | First or last run or row                   |
| / then n/N, Esc | Search the transcript (section 4.4)        |
| r               | Force reload from database                 |
| h / ?           | Toggle help overlay                        |
| q / Ctrl+C      | Quit                                       |

### Data Flow

```
frankensqlite (storage.sqlite3)
    |
    +-- RunStore::open(db_path)
    |
    +-- list_recent_runs(RUNS_LIMIT) -> Vec<RunSummary>
    |       used for the Runs pane
    |
    +-- load_run_details(run_id) -> Option<StoredRunDetails>
            used for Timeline and Events panes
            includes: segments, events, warnings, acceleration, replay
```

The TUI opens a fresh `RunStore` connection on each reload cycle. This avoids holding
a long-lived database handle and ensures the TUI always sees the latest committed data,
even if another process (robot mode run, sync import) has written to the database since
the last reload.

---

## 4.1 LiveTranscriptionView (bd-339.1)

**No command uses this component.** `fw tui listen` draws live sessions with
`LiveListenApp` instead; whether this one stays is open (bd-bxcj). The filter and
export code next to it in `src/tui.rs` is in the same state. Its `WaveformState`
draws the input row of `fw tui listen`.

The `LiveTranscriptionView` is a standalone TUI component designed for real-time
transcription display. Unlike the main TUI (which reads persisted data from the
database), it is meant to be fed segments as they arrive from the
`StreamingEngine`.

### Component Structure

```rust
pub(crate) struct LiveTranscriptionView {
    segments: Vec<TranscriptionSegment>,  // accumulated segments, arrival order
    diarization_active: bool,             // controls speaker label display
    backend: BackendKind,                 // backend producing the transcription
    started_epoch_secs: f64,              // wall-clock start time
    current_epoch_secs: f64,              // updated via tick
    scroll_offset: u16,                   // vertical scroll position
    auto_scroll: bool,                    // auto-follow latest segment
    max_segments: usize,                  // retention limit (default 10,000)
}
```

### Key Behaviors

- **Auto-scroll**: Enabled by default. The view automatically adjusts `scroll_offset`
  so the most recently arrived segment is always visible. Scrolling up manually
  disables auto-scroll; scrolling to the bottom re-enables it. `jump_to_latest()`
  force-re-enables auto-scroll.

- **Segment retention**: When `segments.len()` exceeds `max_segments` (default
  `DEFAULT_MAX_SEGMENTS = 10_000`), the oldest segments are drained from the front.
  The scroll offset is adjusted to compensate for removed entries.

- **Speaker labels**: When `diarization_active` is true, each segment line includes
  a `[SPEAKER_XX]` prefix extracted from `TranscriptionSegment::speaker`.

- **Status bar**: Rendered at the bottom of the view area. Shows elapsed time
  (`HH:MM:SS`), segment count, backend name, scroll state (`LIVE` or `PAUSED`),
  and diarization status.

- **Rendering**: `render(area, frame, focused)` splits the area into transcript +
  status bar. The transcript uses `Paragraph` with scroll; the border style changes
  based on focus state (cyan when focused, gray when not).

### API for Integration

| Method                     | Purpose                                    |
|---------------------------|--------------------------------------------|
| `new(backend, diarize)`   | Create view in initial empty state          |
| `push_segment(seg)`       | Add a single segment (auto-scroll aware)    |
| `push_segments(iter)`     | Batch add segments                          |
| `tick(epoch_secs)`        | Update wall-clock for elapsed display       |
| `scroll_up(n)`            | Manual scroll up, disables auto-scroll      |
| `scroll_down(n)`          | Manual scroll down, re-enables at bottom    |
| `jump_to_latest()`        | Force re-enable auto-scroll                 |
| `segment_count()`         | Number of accumulated segments              |
| `segment_lines()`         | Formatted lines for rendering               |
| `effective_scroll(height)`| Compute scroll offset for visible area      |
| `status_bar_text()`       | Formatted status bar string                 |
| `render(area, frame, focused)` | Full render into given area            |

### Segment Line Format

```
{index:03} {start_ts} -> {end_ts} [{speaker}] {text} ({confidence:.3})
```

Where `start_ts` and `end_ts` are formatted as `HH:MM:SS.mmm`, the speaker label
appears only when diarization is active, and confidence appears when present.

---

## 4.2 Speaker Color-Coding

The Timeline pane draws each segment in the color of its speaker.
`SpeakerColorMap` derives the color from the label, so a speaker has the same one
in every run. Segments without a speaker keep the terminal's own color.

---

## 4.3 Planned: Waveform Visualization

A waveform display component showing audio amplitude over time, synchronized with
the transcript timeline. This provides visual context for segment boundaries and
silence regions.

Implementation plan:
- Read amplitude data from the normalized WAV file (already available at persist time).
- Render a sparkline or block-character waveform using ftui primitives.
- Synchronize horizontal scroll with the Timeline pane's time axis.
- Highlight the currently selected segment's time range.

Status: **Planned** -- requires reading PCM sample data and downsampling for display.
The `audio` module already produces 16kHz mono WAV files suitable for this purpose.

---

## 4.4 Search

`/` starts a search in the transcript of the selected run, `Enter` goes to the
first segment whose text or speaker label contains the words (upper and lower
case are the same), `n` and `N` go on to the next and previous one, and `Esc` ends
the search. The current match is drawn reversed, the others underlined
(`TranscriptSearch`). A phrase that runs over the end of a segment is not found,
and stage events are not searched.

---

## 5. How to Add New TUI Screens/Views

### Step 1: Define the New Pane

Add a variant to `FocusPane`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FocusPane {
    Runs,
    Timeline,
    Events,
    NewPane,  // <-- add here
}
```

Update the `next()` and `prev()` methods to include the new variant in the focus cycle.

### Step 2: Add State Fields

Add any state the new pane needs to `WhisperTuiApp`:

```rust
struct WhisperTuiApp {
    // ... existing fields ...
    new_pane_scroll: u16,
    new_pane_data: Vec<String>,
}
```

Initialize the new fields in `WhisperTuiApp::new()`.

### Step 3: Add Data Loading

If the new pane needs data from storage, add a query method to `RunStore` in
`src/storage.rs`, then call it from `WhisperTuiApp::reload_data()`.

If the new pane derives its content from existing `StoredRunDetails` fields, add
a rendering helper method on `WhisperTuiApp` (following the pattern of
`timeline_lines()` and `event_lines()`).

### Step 4: Handle Input

In `View::update`, add key handling for the new pane under the appropriate
`FocusPane` match arm:

```rust
KeyCode::Up => match self.focus {
    // ... existing arms ...
    FocusPane::NewPane => {
        self.new_pane_scroll = self.new_pane_scroll.saturating_sub(1);
    }
},
```

### Step 5: Render the Pane

In `View::view`, adjust the layout constraints to accommodate the new pane. Use
`ftui_layout::Flex` to split the available area. Render the pane content using
`Paragraph` (from the `widgets` module) inside a `Block::bordered()` with a title
that reflects focus state.

Follow the existing pattern:

```rust
let title = if self.focus == FocusPane::NewPane {
    "New Pane [FOCUS]"
} else {
    "New Pane"
};
Paragraph::new(self.new_pane_content())
    .scroll(self.new_pane_scroll)
    .block(Block::bordered().title(title).border_style(
        if self.focus == FocusPane::NewPane {
            Style::new().fg(PackedRgba::rgb(/* focus color */)).bold()
        } else {
            Style::new().fg(PackedRgba::rgb(120, 120, 120))
        },
    ))
    .render(pane_rect, frame);
```

### Step 6: Add Tests

Add tests in the `#[cfg(test)] mod tests` block inside `mod enabled`. Tests should:
- Verify the new pane's data loading (use `seed_runs` fixture helper).
- Verify input handling (construct `Msg::Key` events and call `app.update`).
- Verify the focus cycle includes the new pane.
- Verify edge cases (empty database, high-volume data, scroll boundary clamping).

Tests run without a terminal -- a `View` is a state machine that can be exercised
without rendering.

---

## 6. Event Model: Pipeline to TUI Display

The pipeline and TUI are decoupled through the persistence layer:

```
Pipeline (orchestrator.rs)
    |
    +-- EventLog::push() emits RunEvent with monotonic seq
    |       |
    |       +-- [optional] Sender<StreamedRunEvent> for robot mode live streaming
    |
    +-- RunReport assembled at pipeline end
    |
    +-- RunStore::persist_report() writes to frankensqlite
            |
            +-- runs table (metadata, result, replay envelope)
            +-- segments table (per-segment records)
            +-- events table (stage events with payload)

TUI (tui.rs)
    |
    +-- RunStore::list_recent_runs() -> Runs pane
    +-- RunStore::load_run_details() -> Timeline pane (segments) + Events pane (events)
```

`fw tui` never receives live events from the pipeline. It polls the database on a
timer (every 15 ticks at 500ms = ~7.5s reload interval) and refreshes its state.
Only `fw tui listen` takes events directly, from the live session it runs itself.

This design has several advantages:
- The pipeline has no runtime coupling to the TUI.
- The TUI can be started and stopped independently of pipeline execution.
- Multiple TUI instances can read the same database concurrently.
- The TUI always shows the persisted (committed) state, which matches what robot
  mode would have emitted.

For future real-time TUI updates during a live pipeline run, the `StreamedRunEvent`
mechanism (currently used only by robot mode) could be extended to also feed a TUI
event channel, which the view would read on each tick as `LiveListenApp` does. The
pipeline-side infrastructure (`EventLog` with `event_tx`) already supports it.

---

## 7. ftui Framework Integration Points

The `ftui-*` crates provide:

| Component                  | Usage in franken_whisper                        |
|---------------------------|-------------------------------------------------|
| `ftui_core::terminal_session::TerminalSession` | Raw mode, alternate screen, key events; gives the terminal back on exit, on a panic and on a signal |
| `ftui_core::shutdown_signal` | Tells `show` about a signal the session caught |
| `ftui_core::event::Event` | Terminal events; only keys are used             |
| `ftui_layout::Flex`, `Constraint` | Layout splitting and sizes (Fixed, Fill, Percentage) |
| `ftui_render::frame::Frame` | Render target for `view()`                     |
| `ftui_render::drawing::Draw` | Text, borders and filled areas, used by `widgets` |
| `ftui_render::diff::BufferDiff`, `presenter::Presenter` | Write only the changed cells to the terminal |
| `ftui_style::Style`, `PackedRgba` | Styling (colors, bold)                   |
| `ftui_text::wrap_text`, `Text`, `Line` | Wrapping and styled lines           |

The TUI uses the whole terminal and its alternate screen, so the terminal shows
its earlier content again after the view closes.

---

## 8. Testing Strategy

TUI tests live inside `#[cfg(feature = "tui")] mod enabled` and exercise:

1. **State management**: selection, scrolling, focus cycling, reload.
2. **Data volume**: 120 runs (verifies RUNS_LIMIT cap), 2000 events per run (verifies scroll stability).
3. **Edge cases**: empty database, no events, extreme scroll positions.
4. **Fixture helpers**: `seed_runs(db_path, count, events_per_run)` creates realistic test data via `RunStore`.

Tests need no terminal. They create `WhisperTuiApp` or `LiveListenApp`
instances and assert on state, or draw them into an `ftui` `Frame` of a given
size and read the text back (`live_tests::screen`). The `View::update` method is
called with constructed `Msg` values to simulate keyboard input.

Run TUI tests with:

```bash
cargo test --lib tui::
```

---

## 9. Future Directions

### Recently Implemented

- **Live session view** (`fw tui listen`, bd-rt-tui-live-zx0x, bd-ndl3):
  committed text, partial tail, corrections, speaker turns and warnings of a
  running session, wrapped to the terminal, and a row with the loudness of the
  latest audio.
- **Speaker colors in the timeline** (section 4.2).
- **Transcript search** (section 4.4).

### Planned TUI Enhancements

All enhancements preserve the robot mode contract.

- **Waveform visualization** (section 4.3): Sparkline/block-character audio amplitude
  display synchronized with the transcript timeline.
- Live pipeline progress view via `StreamedRunEvent` channel.
- Evidence ledger explorer pane showing backend routing decisions from the
  `RoutingEvidenceLedger`.
- Replay pack inspector for forensic analysis.
- Latency decomposition visualization (stage timing sparklines), consuming the
  `stage_latency_decomposition_v1` artifact from the orchestrator.
- Acceleration/GPU status dashboard.
- Configuration editor for stage budgets and routing policy.

### Rules for Future TUI Work

All future TUI work must follow the same rules:
- Gated behind `#[cfg(feature = "tui")]`.
- Read-only access to pipeline data (via storage or event channel).
- No impact on robot mode output or pipeline behavior.
- Tested with the fixture-based approach (no terminal rendering in tests).
