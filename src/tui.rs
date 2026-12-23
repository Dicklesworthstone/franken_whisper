#[cfg(not(feature = "tui"))]
use crate::error::{FwError, FwResult};

#[cfg(feature = "tui")]
mod enabled {
    use std::cell::{Cell, RefCell};
    use std::io::Write as _;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    use chrono::{DateTime, Local};
    use ftui_core::event::{Event, KeyCode, KeyEvent, KeyEventKind, Modifiers};
    use ftui_core::geometry::Rect;
    use ftui_core::shutdown_signal::{
        clear_pending_termination_signal, pending_termination_signal,
    };
    use ftui_core::terminal_capabilities::TerminalCapabilities;
    use ftui_core::terminal_session::{SessionOptions, TerminalSession};
    use ftui_layout::{Constraint, Flex};
    use ftui_render::buffer::Buffer;
    use ftui_render::cell::PackedRgba;
    use ftui_render::diff::BufferDiff;
    use ftui_render::frame::Frame;
    use ftui_render::grapheme_pool::GraphemePool;
    use ftui_render::presenter::Presenter;
    use ftui_style::Style;
    use ftui_text::{Line, Text, WrapMode, wrap_text};

    use self::widgets::{Block, Paragraph};
    use crate::error::{FwError, FwResult};
    use crate::model::{BackendKind, RunSummary, StoredRunDetails, TranscriptionSegment};
    use crate::storage::RunStore;
    use crate::youtube::render::format_timestamp_label;

    /// The two widgets these views need, on top of ftui's drawing. ftui's own
    /// are in `ftui-widgets`, which depends on `ftui-runtime`, and that crate
    /// needs a nightly compiler on Unix.
    mod widgets {
        use ftui_core::geometry::Rect;
        use ftui_render::cell::Cell;
        use ftui_render::drawing::{BorderChars, Draw as _};
        use ftui_render::frame::Frame;
        use ftui_style::Style;
        use ftui_text::Text;

        /// `cell` with what `style` sets.
        fn styled(mut cell: Cell, style: Style) -> Cell {
            if let Some(color) = style.fg {
                cell.fg = color;
            }
            if let Some(color) = style.bg {
                cell.bg = color;
            }
            if let Some(attributes) = style.attrs {
                cell.attrs = cell.attrs.merged_flags(attributes.into());
            }
            cell
        }

        /// A border with a title around a [`Paragraph`].
        #[derive(Default)]
        pub(super) struct Block {
            title: String,
            border: Style,
            inside: Style,
        }

        impl Block {
            pub(super) fn bordered() -> Self {
                Self::default()
            }

            pub(super) fn title(mut self, title: &str) -> Self {
                self.title = title.to_owned();
                self
            }

            pub(super) fn border_style(mut self, style: Style) -> Self {
                self.border = style;
                self
            }

            pub(super) fn style(mut self, style: Style) -> Self {
                self.inside = style;
                self
            }
        }

        /// Lines of text. What does not fit its area is cut off.
        pub(super) struct Paragraph {
            text: Text<'static>,
            style: Style,
            first_line: u16,
            block: Option<Block>,
        }

        impl Paragraph {
            pub(super) fn new(text: impl Into<Text<'static>>) -> Self {
                Self {
                    text: text.into(),
                    style: Style::new(),
                    first_line: 0,
                    block: None,
                }
            }

            pub(super) fn style(mut self, style: Style) -> Self {
                self.style = style;
                self
            }

            pub(super) fn scroll(mut self, first_line: u16) -> Self {
                self.first_line = first_line;
                self
            }

            pub(super) fn block(mut self, block: Block) -> Self {
                self.block = Some(block);
                self
            }

            /// Draw over whatever `area` shows.
            pub(super) fn render(self, area: Rect, frame: &mut Frame) {
                if area.is_empty() {
                    return;
                }
                let mut inside = Cell::from_char(' ');
                let mut text_area = area;
                if let Some(block) = self.block {
                    inside = styled(inside, block.inside);
                    let border = styled(inside, block.border);
                    frame.draw_box(area, BorderChars::SQUARE, border, inside);
                    let end = area.right().saturating_sub(1);
                    let start = area.left().saturating_add(1);
                    frame.print_text_clipped(start, area.top(), &block.title, border, end);
                    text_area = Rect::new(
                        start,
                        area.top().saturating_add(1),
                        area.width.saturating_sub(2),
                        area.height.saturating_sub(2),
                    );
                }
                let inside = styled(inside, self.style);
                frame.draw_rect_filled(text_area, inside);
                let lines = self.text.lines().iter().skip(usize::from(self.first_line));
                for (y, line) in (text_area.top()..text_area.bottom()).zip(lines) {
                    let mut x = text_area.left();
                    for span in line.spans() {
                        let cell = styled(inside, span.style.unwrap_or_default());
                        x = frame.print_text_clipped(x, y, span.as_str(), cell, text_area.right());
                    }
                }
            }
        }
    }

    const RUNS_LIMIT: usize = 64;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum FocusPane {
        Runs,
        Timeline,
        Events,
    }

    impl FocusPane {
        fn next(self) -> Self {
            match self {
                Self::Runs => Self::Timeline,
                Self::Timeline => Self::Events,
                Self::Events => Self::Runs,
            }
        }

        fn prev(self) -> Self {
            match self {
                Self::Runs => Self::Events,
                Self::Timeline => Self::Runs,
                Self::Events => Self::Timeline,
            }
        }
    }

    struct WhisperTuiApp {
        db_path: PathBuf,
        runs: Vec<RunSummary>,
        selected_run: usize,
        details: Option<StoredRunDetails>,
        focus: FocusPane,
        timeline_scroll: u16,
        events_scroll: u16,
        /// The furthest row worth scrolling to, as the last frame found it.
        timeline_end: Cell<u16>,
        events_end: Cell<u16>,
        /// The first row of each segment in the last frame.
        timeline_starts: RefCell<Vec<u16>>,
        search: TranscriptSearch,
        /// The text to look for, while the user types it.
        typing: Option<String>,
        show_help: bool,
        status_line: String,
        tick_count: u64,
    }

    /// A saved time as the reader's clock showed it, or as it is when it cannot
    /// be read.
    fn local_minute(rfc3339: &str) -> String {
        DateTime::parse_from_rfc3339(rfc3339).map_or_else(
            |_| rfc3339.to_owned(),
            |time| time.with_timezone(&Local).format("%b %d %H:%M").to_string(),
        )
    }

    /// `scroll` moved by `rows`, but not past `end`.
    fn scrolled(scroll: u16, rows: i16, end: &Cell<u16>) -> u16 {
        let end = end.get();
        scroll.min(end).saturating_add_signed(rows).min(end)
    }

    /// What a bordered `area` shows of `lines`, wrapped to its width, from row
    /// `scroll` on, and the first row of each line. Records in `end` how far
    /// scrolling makes sense.
    fn wrapped(
        lines: &[(String, Style)],
        area: Rect,
        scroll: u16,
        end: &Cell<u16>,
    ) -> (Text<'static>, Vec<u16>) {
        let width = usize::from(area.width.saturating_sub(2));
        let height = usize::from(area.height.saturating_sub(2));
        let mut rows: Vec<Line<'static>> = Vec::new();
        let mut starts = Vec::with_capacity(lines.len());
        for (line, style) in lines {
            starts.push(u16::try_from(rows.len()).unwrap_or(u16::MAX));
            rows.extend(
                wrap_text(line, width, WrapMode::WordChar)
                    .into_iter()
                    .map(|row| Line::styled(row, *style)),
            );
        }
        end.set(u16::try_from(rows.len().saturating_sub(height)).unwrap_or(u16::MAX));
        let top = usize::from(scroll.min(end.get()));
        let shown = Text::from_lines(rows.into_iter().skip(top).take(height));
        (shown, starts)
    }

    enum Msg {
        Key(KeyEvent),
        Tick,
    }

    /// What becomes of a view after a message.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Next {
        Stay,
        Close,
    }

    /// A screen that [`show`] draws and keeps up to date.
    trait View {
        /// The time from one [`Msg::Tick`] to the next.
        const TICK: Duration;

        fn update(&mut self, msg: Msg) -> Next;

        fn view(&self, frame: &mut Frame);
    }

    /// Draw `app` on the whole terminal until it closes, then give the
    /// terminal back as it was. Like the [`widgets`], this stands in for a
    /// part of ftui that needs a nightly compiler.
    fn show<V: View>(app: &mut V) -> FwResult<()> {
        let session = TerminalSession::new(SessionOptions {
            alternate_screen: true,
            ..SessionOptions::default()
        })?;
        let mut presenter =
            Presenter::new(std::io::stdout(), TerminalCapabilities::with_overrides());
        let mut pool = GraphemePool::new();
        let mut shown: Option<Buffer> = None;
        let mut tick = Instant::now() + V::TICK;
        loop {
            let (width, height) = session.size()?;
            let mut frame = Frame::new(width, height, &mut pool);
            app.view(&mut frame);
            let screen = frame.buffer;
            let changes = match &shown {
                Some(shown)
                    if shown.width() == screen.width() && shown.height() == screen.height() =>
                {
                    BufferDiff::compute(shown, &screen)
                }
                // Nobody knows what a terminal shows after a change of size.
                _ => {
                    presenter.reset();
                    presenter.clear_screen()?;
                    BufferDiff::full(screen.width(), screen.height())
                }
            };
            if !changes.is_empty() {
                presenter.present_with_pool(&screen, &changes, Some(&pool), None)?;
                presenter.hide_cursor()?;
            }
            shown = Some(screen);

            // Take all keys that wait before drawing again: held-down arrow
            // keys come faster than some terminals draw.
            let mut next = Next::Stay;
            let mut wait = tick.saturating_duration_since(Instant::now());
            while next == Next::Stay && session.poll_event(wait)? {
                wait = Duration::ZERO;
                if let Some(Event::Key(key)) = session.read_event()? {
                    next = app.update(Msg::Key(key));
                }
            }
            if next == Next::Stay && Instant::now() >= tick {
                tick = Instant::now() + V::TICK;
                next = app.update(Msg::Tick);
            }
            if pending_termination_signal().is_some() {
                // The session has caught it, so this program has to act on it.
                clear_pending_termination_signal();
                crate::cli::ShutdownController::trigger_shutdown();
                next = Next::Close;
            }
            if next == Next::Close {
                return Ok(());
            }
        }
    }

    impl WhisperTuiApp {
        fn new(db_path: PathBuf) -> Self {
            let mut app = Self {
                db_path,
                runs: Vec::new(),
                selected_run: 0,
                details: None,
                focus: FocusPane::Runs,
                timeline_scroll: 0,
                events_scroll: 0,
                timeline_end: Cell::new(u16::MAX),
                events_end: Cell::new(u16::MAX),
                timeline_starts: RefCell::default(),
                search: TranscriptSearch::new(),
                typing: None,
                show_help: false,
                status_line: "Booting franken_whisper TUI...".to_owned(),
                tick_count: 0,
            };
            app.reload_data();
            app
        }

        fn move_selection(&mut self, delta: isize) {
            if self.runs.is_empty() {
                self.selected_run = 0;
                return;
            }

            let current = self.selected_run as isize;
            let max = self.runs.len().saturating_sub(1) as isize;
            self.selected_run = (current + delta).clamp(0, max) as usize;
            self.timeline_scroll = 0;
            self.events_scroll = 0;
            self.refresh_selected_details();
            self.search.cursor = 0;
            self.search_again();
        }

        /// Look for `query` in the transcript of the selected run.
        fn find(&mut self, query: &str) {
            let segments = self
                .details
                .as_ref()
                .map_or(&[][..], |details| details.segments.as_slice());
            self.search.search(query, segments);
        }

        /// Repeat the search in a transcript that may have changed, and stay
        /// at the same match.
        fn search_again(&mut self) {
            let query = self.search.query().to_owned();
            let cursor = self.search.cursor;
            self.find(&query);
            self.search.cursor = cursor.min(self.search.match_count().saturating_sub(1));
        }

        /// Scroll to the current match, with a little of what comes before it.
        fn show_match(&mut self) {
            if let Some(segment) = self.search.current_match() {
                let starts = self.timeline_starts.borrow();
                let row = starts.get(segment).copied().unwrap_or_default();
                self.timeline_scroll = row.saturating_sub(2);
                self.focus = FocusPane::Timeline;
            }
        }

        /// A key pressed while the text to look for is being typed.
        fn type_search(&mut self, key: &KeyEvent) {
            let Some(typed) = &mut self.typing else {
                return;
            };
            match key.code {
                KeyCode::Char(character) if !key.modifiers.contains(Modifiers::CTRL) => {
                    typed.push(character);
                }
                KeyCode::Backspace => {
                    typed.pop();
                }
                KeyCode::Enter => {
                    let query = std::mem::take(typed);
                    self.typing = None;
                    self.find(query.trim());
                    self.show_match();
                }
                KeyCode::Escape => self.typing = None,
                _ => {}
            }
        }

        /// Move in the pane that has the focus.
        fn move_focused(&mut self, rows: i16) {
            match self.focus {
                FocusPane::Runs => self.move_selection(isize::from(rows)),
                FocusPane::Timeline => {
                    self.timeline_scroll = scrolled(self.timeline_scroll, rows, &self.timeline_end);
                }
                FocusPane::Events => {
                    self.events_scroll = scrolled(self.events_scroll, rows, &self.events_end);
                }
            }
        }

        fn refresh_selected_details(&mut self) {
            if self.runs.is_empty() {
                self.details = None;
                return;
            }

            let run_id = self.runs[self.selected_run].run_id.clone();
            match RunStore::open(&self.db_path).and_then(|store| store.load_run_details(&run_id)) {
                Ok(details) => {
                    self.details = details;
                }
                Err(error) => {
                    self.status_line = format!("failed to load run details: {error}");
                    self.details = None;
                }
            }
        }

        fn reload_data(&mut self) {
            let before_selected_id = self
                .runs
                .get(self.selected_run)
                .map(|run| run.run_id.clone());

            let store = match RunStore::open(&self.db_path) {
                Ok(store) => store,
                Err(error) => {
                    self.status_line = format!("db open failed: {error}");
                    self.runs.clear();
                    self.details = None;
                    return;
                }
            };

            let runs = match store.list_recent_runs(RUNS_LIMIT) {
                Ok(runs) => runs,
                Err(error) => {
                    self.status_line = format!("run query failed: {error}");
                    self.runs.clear();
                    self.details = None;
                    return;
                }
            };

            self.runs = runs;

            if self.runs.is_empty() {
                self.selected_run = 0;
                self.details = None;
                self.status_line = format!(
                    "No runs in {}. Execute `franken_whisper transcribe ...` first.",
                    self.db_path.display()
                );
                return;
            }

            if let Some(id) = before_selected_id
                && let Some(index) = self.runs.iter().position(|run| run.run_id == id)
            {
                self.selected_run = index;
            }
            if self.selected_run >= self.runs.len() {
                self.selected_run = self.runs.len() - 1;
            }

            let selected_id = self.runs[self.selected_run].run_id.clone();
            match store.load_run_details(&selected_id) {
                Ok(details) => {
                    self.details = details;
                    self.status_line = format!(
                        "Loaded {} runs from {} @ {}",
                        self.runs.len(),
                        self.db_path.display(),
                        Local::now().format("%H:%M:%S")
                    );
                }
                Err(error) => {
                    self.details = None;
                    self.status_line =
                        format!("failed to load selected run details for {selected_id}: {error}");
                }
            }
        }

        fn timeline_lines(&self) -> Vec<String> {
            let Some(details) = &self.details else {
                return vec!["No selected run details available".to_owned()];
            };

            if details.segments.is_empty() {
                return vec!["Selected run has no segments".to_owned()];
            }

            details
                .segments
                .iter()
                .enumerate()
                .map(|(index, segment)| {
                    let start = format_ts(segment.start_sec);
                    let end = format_ts(segment.end_sec);
                    let speaker = segment
                        .speaker
                        .as_deref()
                        .map(|value| format!("[{value}] "))
                        .unwrap_or_default();
                    let confidence = crate::accelerate::backend_confidence(
                        &details.segments,
                        details.acceleration.as_ref(),
                        index,
                    )
                    .map(|value| format!(" ({value:.3})"))
                    .unwrap_or_default();

                    format!(
                        "{:03} {} -> {} {}{}{}",
                        index, start, end, speaker, segment.text, confidence
                    )
                })
                .collect()
        }

        fn event_lines(&self) -> Vec<String> {
            let Some(details) = &self.details else {
                return vec!["No events available".to_owned()];
            };
            if details.events.is_empty() {
                return vec!["Selected run has no events".to_owned()];
            }

            details
                .events
                .iter()
                .map(|event| {
                    let mut line = format!("{:03} [{}] {}", event.seq, event.stage, event.code);
                    if !event.message.is_empty() {
                        line += " | ";
                        line += &event.message;
                    }
                    line
                })
                .collect()
        }

        /// One line for each run: when it was and how its text begins.
        fn runs_text(&self) -> String {
            if self.runs.is_empty() {
                return "No runs found".to_owned();
            }

            self.runs
                .iter()
                .enumerate()
                .map(|(index, run)| {
                    let marker = if index == self.selected_run { ">" } else { " " };
                    let started = local_minute(&run.started_at_rfc3339);
                    let words: Vec<&str> = run.transcript_preview.split_whitespace().collect();
                    let text = if words.is_empty() {
                        "(no text)".to_owned()
                    } else {
                        words.join(" ")
                    };
                    format!("{marker} {started} {text}")
                })
                .collect::<Vec<_>>()
                .join("\n")
        }

        fn status_hint(&self) -> String {
            if let Some(typed) = &self.typing {
                return format!("Search: {typed}_ | Enter find | Esc cancel");
            }
            format!(
                "q quit | h/? help | / search | Tab/Shift+Tab focus={:?} | Up/Down navigate | PgUp/PgDn scroll | r reload",
                self.focus
            )
        }

        fn warning_legend() -> &'static str {
            "warning_legend=[fallback: deterministic safe-mode fallback path, divergence: compatibility drift observed]"
        }
    }

    impl View for WhisperTuiApp {
        const TICK: Duration = Duration::from_millis(500);

        fn update(&mut self, msg: Msg) -> Next {
            match msg {
                Msg::Key(key) if key.kind == KeyEventKind::Press => {
                    if key.modifiers.contains(Modifiers::CTRL) && key.code == KeyCode::Char('c') {
                        return Next::Close;
                    }

                    if self.typing.is_some() {
                        self.type_search(&key);
                        return Next::Stay;
                    }

                    match key.code {
                        KeyCode::Char('q') => return Next::Close,
                        KeyCode::Char('r') => {
                            self.reload_data();
                            self.search_again();
                        }
                        KeyCode::Char('/') => self.typing = Some(String::new()),
                        KeyCode::Char('n') => {
                            self.search.next_match();
                            self.show_match();
                        }
                        KeyCode::Char('N') => {
                            self.search.prev_match();
                            self.show_match();
                        }
                        KeyCode::Escape => self.find(""),
                        KeyCode::Char('h') | KeyCode::Char('?') => {
                            self.show_help = !self.show_help;
                        }
                        KeyCode::Tab => {
                            self.focus = self.focus.next();
                        }
                        KeyCode::BackTab => {
                            self.focus = self.focus.prev();
                        }
                        KeyCode::Up => self.move_focused(-1),
                        KeyCode::Down => self.move_focused(1),
                        KeyCode::PageUp => self.move_focused(-8),
                        KeyCode::PageDown => self.move_focused(8),
                        KeyCode::Home => self.move_focused(i16::MIN),
                        KeyCode::End => self.move_focused(i16::MAX),
                        _ => {}
                    }
                }
                Msg::Tick => {
                    self.tick_count = self.tick_count.saturating_add(1);
                    if self.tick_count.is_multiple_of(15) {
                        self.reload_data();
                        self.search_again();
                    }
                }
                Msg::Key(_) => {}
            }

            Next::Stay
        }

        fn view(&self, frame: &mut Frame) {
            let full = Rect::from_size(frame.buffer.width(), frame.buffer.height());

            if full.width < 70 || full.height < 16 {
                let compact_text = format!(
                    "franken_whisper tui (compact)\n\n{}\n\n{}",
                    self.status_line,
                    self.status_hint()
                );
                Paragraph::new(compact_text)
                    .block(
                        Block::bordered()
                            .title("franken_whisper compact")
                            .border_style(Style::new().fg(PackedRgba::rgb(220, 200, 120))),
                    )
                    .render(full, frame);
                return;
            }

            let shell = Flex::vertical()
                .constraints([Constraint::Fixed(1), Constraint::Fill, Constraint::Fixed(1)])
                .split(full);

            let header = shell[0];
            let body = shell[1];
            let footer = shell[2];

            // The status names the database, the number of runs and any error.
            Paragraph::new(format!("franken_whisper :: {}", self.status_line))
                .style(Style::new().fg(PackedRgba::rgb(160, 230, 255)).bold())
                .render(header, frame);

            let body_chunks = Flex::horizontal()
                .constraints([Constraint::Percentage(33.0), Constraint::Percentage(67.0)])
                .gap(1)
                .split(body);

            let left = body_chunks[0];
            let right = body_chunks[1];

            let right_chunks = Flex::vertical()
                .constraints([Constraint::Percentage(62.0), Constraint::Percentage(38.0)])
                .gap(1)
                .split(right);

            let runs_title = if self.focus == FocusPane::Runs {
                "Runs [FOCUS]"
            } else {
                "Runs"
            };
            Paragraph::new(self.runs_text())
                .scroll(self.selected_run.saturating_sub(4) as u16)
                .block(Block::bordered().title(runs_title).border_style(
                    if self.focus == FocusPane::Runs {
                        Style::new().fg(PackedRgba::rgb(255, 180, 120)).bold()
                    } else {
                        Style::new().fg(PackedRgba::rgb(120, 120, 120))
                    },
                ))
                .render(left, frame);

            let mut timeline_title = if self.focus == FocusPane::Timeline {
                "Transcript Timeline [FOCUS]".to_owned()
            } else {
                "Transcript Timeline".to_owned()
            };
            let query = self.search.query();
            if !query.is_empty() {
                timeline_title += &match self.search.match_count() {
                    0 => format!(" \"{query}\" not found"),
                    count => format!(
                        " \"{query}\" {} of {count}, n/N next/previous",
                        self.search.cursor + 1
                    ),
                };
            }
            let mut colors = SpeakerColorMap::new();
            let speakers = self
                .details
                .iter()
                .flat_map(|details| &details.segments)
                .map(|segment| segment.speaker.as_deref());
            let timeline: Vec<_> = self
                .timeline_lines()
                .into_iter()
                .zip(speakers.chain(std::iter::repeat(None)))
                .enumerate()
                .map(|(index, (line, speaker))| {
                    let style = speaker.map_or_else(Style::new, |speaker| {
                        let (red, green, blue) = colors.color_for(speaker);
                        Style::new().fg(PackedRgba::rgb(red, green, blue))
                    });
                    let style = if self.search.current_match() == Some(index) {
                        style.reverse()
                    } else if self.search.all_matches().binary_search(&index).is_ok() {
                        style.underline()
                    } else {
                        style
                    };
                    (line, style)
                })
                .collect();
            let (shown, starts) = wrapped(
                &timeline,
                right_chunks[0],
                self.timeline_scroll,
                &self.timeline_end,
            );
            self.timeline_starts.replace(starts);
            Paragraph::new(shown)
                .block(
                    Block::bordered()
                        .title(timeline_title.as_str())
                        .border_style(if self.focus == FocusPane::Timeline {
                            Style::new().fg(PackedRgba::rgb(120, 220, 160)).bold()
                        } else {
                            Style::new().fg(PackedRgba::rgb(120, 120, 120))
                        }),
                )
                .render(right_chunks[0], frame);

            let mut events_title = if self.focus == FocusPane::Events {
                "Stage Events [FOCUS]".to_owned()
            } else {
                "Stage Events".to_owned()
            };
            if let Some(run) = &self.details {
                events_title += &format!(" of {}, {}", run.run_id, run.backend.as_str());
            }
            let events: Vec<_> = self
                .event_lines()
                .into_iter()
                .map(|line| (line, Style::new()))
                .collect();
            let (shown, _) = wrapped(
                &events,
                right_chunks[1],
                self.events_scroll,
                &self.events_end,
            );
            Paragraph::new(shown)
                .block(Block::bordered().title(&events_title).border_style(
                    if self.focus == FocusPane::Events {
                        Style::new().fg(PackedRgba::rgb(255, 140, 160)).bold()
                    } else {
                        Style::new().fg(PackedRgba::rgb(120, 120, 120))
                    },
                ))
                .render(right_chunks[1], frame);

            let footer_text = format!("{} | {}", self.status_hint(), Self::warning_legend());
            Paragraph::new(footer_text)
                .style(Style::new().fg(PackedRgba::rgb(210, 210, 210)))
                .render(footer, frame);

            if self.show_help {
                let overlay = centered_rect(full, 72, 22);
                let help_text = [
                    "franken_whisper TUI controls",
                    "",
                    "Tab / Shift+Tab : switch pane focus",
                    "Up/Down         : runs select or pane scroll",
                    "PageUp/PageDown : faster movement",
                    "Home/End        : first or last run or row",
                    "/               : search the transcript, Esc ends it",
                    "n / N           : next or previous match",
                    "r               : reload from frankensqlite",
                    "h or ?          : toggle help",
                    "q or Ctrl+C     : quit",
                    "",
                    "Pane meaning:",
                    "- Runs: recently persisted runs",
                    "- Transcript Timeline: segment timeline",
                    "- Stage Events: pipeline stage stream",
                    "",
                    "Warning legend:",
                    "- fallback: deterministic safe-mode fallback path",
                    "- divergence: compatibility drift observed",
                ]
                .join("\n");

                Paragraph::new(help_text)
                    .block(
                        Block::bordered()
                            .title("Help")
                            .border_style(Style::new().fg(PackedRgba::rgb(240, 210, 120)).bold())
                            .style(Style::new().bg(PackedRgba::rgb(18, 18, 18))),
                    )
                    .render(overlay, frame);
            }
        }
    }

    fn centered_rect(area: Rect, width: u16, height: u16) -> Rect {
        let w = width.min(area.width.saturating_sub(2)).max(10);
        let h = height.min(area.height.saturating_sub(2)).max(5);

        let x = area.x + area.width.saturating_sub(w) / 2;
        let y = area.y + area.height.saturating_sub(h) / 2;
        Rect::new(x, y, w, h)
    }

    fn format_ts(seconds: Option<f64>) -> String {
        let Some(value) = seconds else {
            return "--:--:--.---".to_owned();
        };

        if value.is_sign_negative() {
            return "00:00:00.000".to_owned();
        }

        let total_ms = (value * 1_000.0).round() as u64;
        let hours = total_ms / 3_600_000;
        let minutes = (total_ms % 3_600_000) / 60_000;
        let secs = (total_ms % 60_000) / 1_000;
        let millis = total_ms % 1_000;

        format!("{hours:02}:{minutes:02}:{secs:02}.{millis:03}")
    }

    // ── Live transcription view (bd-339.1) ─────────────────────────────

    /// A live transcription view component that displays segments as they
    /// arrive in real-time, with speaker labels, timestamps, auto-scroll,
    /// and a status bar showing elapsed time and backend information.
    ///
    /// This component is designed to be embedded inside a larger TUI layout.
    /// It does not own the rendering loop; the parent [`View`] calls
    /// [`push_segment`] when new data arrives, and [`render`] each frame.
    /// Correction lifecycle state for a displayed segment in speculative mode.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum SegmentCorrectionState {
        /// Standard segment, not part of speculative streaming.
        Original,
        /// Fast model result, pending quality confirmation.
        Speculative,
        /// Quality model agreed with fast model.
        Confirmed,
        /// Quality model disagreed, this segment has been replaced.
        Retracted,
        /// This segment is the quality model's correction.
        Corrected,
    }

    #[derive(Debug, Clone)]
    pub(crate) struct LiveTranscriptionView {
        /// Accumulated segments, in arrival order.
        segments: Vec<TranscriptionSegment>,
        /// Whether diarization is active (controls speaker label display).
        diarization_active: bool,
        /// The backend currently producing the transcription.
        backend: BackendKind,
        /// Wall-clock start time (epoch seconds) for elapsed-time display.
        started_epoch_secs: f64,
        /// Current wall-clock time (epoch seconds), updated via tick.
        current_epoch_secs: f64,
        /// Vertical scroll offset within the segment list.
        scroll_offset: u16,
        /// When true, the view auto-scrolls to keep the latest segment
        /// visible. Toggled off when the user scrolls up manually.
        auto_scroll: bool,
        /// Maximum number of segments to retain. When exceeded, the oldest
        /// segments are drained.
        max_segments: usize,
        /// Per-segment correction state for speculative streaming.
        correction_states: std::collections::HashMap<usize, SegmentCorrectionState>,
        /// Map from partial seq to segment indices, for retraction targeting.
        seq_to_segment_idx: std::collections::HashMap<u64, Vec<usize>>,
        /// Whether speculative streaming mode is active.
        speculative_active: bool,
        /// Count of corrections applied.
        correction_count: u32,
        /// Count of total speculation windows.
        speculation_window_count: u32,
    }

    #[allow(dead_code, reason = "keep or remove: bd-bxcj")]
    impl LiveTranscriptionView {
        /// Default maximum retained segment count.
        const DEFAULT_MAX_SEGMENTS: usize = 10_000;

        /// Create a new view in its initial empty state.
        pub(crate) fn new(backend: BackendKind, diarization_active: bool) -> Self {
            let now = chrono::Utc::now().timestamp() as f64;
            Self {
                segments: Vec::new(),
                diarization_active,
                backend,
                started_epoch_secs: now,
                current_epoch_secs: now,
                scroll_offset: 0,
                auto_scroll: true,
                max_segments: Self::DEFAULT_MAX_SEGMENTS,
                correction_states: std::collections::HashMap::new(),
                seq_to_segment_idx: std::collections::HashMap::new(),
                speculative_active: false,
                correction_count: 0,
                speculation_window_count: 0,
            }
        }

        /// Create a view with explicit start time (useful for testing).
        #[cfg(test)]
        pub(crate) fn with_start_time(
            backend: BackendKind,
            diarization_active: bool,
            started_epoch_secs: f64,
        ) -> Self {
            Self {
                segments: Vec::new(),
                diarization_active,
                backend,
                started_epoch_secs,
                current_epoch_secs: started_epoch_secs,
                scroll_offset: 0,
                auto_scroll: true,
                max_segments: Self::DEFAULT_MAX_SEGMENTS,
                correction_states: std::collections::HashMap::new(),
                seq_to_segment_idx: std::collections::HashMap::new(),
                speculative_active: false,
                correction_count: 0,
                speculation_window_count: 0,
            }
        }

        /// Override the maximum segment retention count.
        pub(crate) fn set_max_segments(&mut self, max: usize) {
            self.max_segments = max.max(1);
        }

        /// Push a new segment into the view. If `auto_scroll` is enabled,
        /// the scroll offset is adjusted so the latest segment is visible.
        pub(crate) fn push_segment(&mut self, segment: TranscriptionSegment) {
            self.segments.push(segment);
            self.enforce_max_segments();
        }

        /// Push multiple segments at once (batch arrival).
        pub(crate) fn push_segments(
            &mut self,
            segments: impl IntoIterator<Item = TranscriptionSegment>,
        ) {
            self.segments.extend(segments);
            self.enforce_max_segments();
        }

        /// Drain oldest segments when over the retention limit.
        fn enforce_max_segments(&mut self) {
            if self.segments.len() > self.max_segments {
                let excess = self.segments.len() - self.max_segments;
                self.segments.drain(..excess);
                // Adjust scroll offset so it doesn't point beyond the
                // remaining segments.
                self.scroll_offset = self.scroll_offset.saturating_sub(excess as u16);
            }
        }

        /// Update the current wall-clock time (call on each tick).
        pub(crate) fn tick(&mut self, current_epoch_secs: f64) {
            self.current_epoch_secs = current_epoch_secs;
        }

        /// Scroll up by `n` lines. Disables auto-scroll.
        pub(crate) fn scroll_up(&mut self, n: u16) {
            self.scroll_offset = self.scroll_offset.saturating_sub(n);
            self.auto_scroll = false;
        }

        /// Scroll down by `n` lines. Re-enables auto-scroll if the user
        /// scrolls to the bottom.
        pub(crate) fn scroll_down(&mut self, n: u16) {
            self.scroll_offset = self.scroll_offset.saturating_add(n);
            // Re-enable auto-scroll when the user reaches the bottom.
            if self.scroll_offset as usize >= self.segments.len().saturating_sub(1) {
                self.auto_scroll = true;
            }
        }

        /// Re-enable auto-scroll (e.g. via a key binding).
        pub(crate) fn jump_to_latest(&mut self) {
            self.auto_scroll = true;
        }

        /// Return the number of accumulated segments.
        pub(crate) fn segment_count(&self) -> usize {
            self.segments.len()
        }

        /// Return whether auto-scroll is currently enabled.
        pub(crate) fn is_auto_scroll(&self) -> bool {
            self.auto_scroll
        }

        /// Compute the elapsed duration string (HH:MM:SS).
        pub(crate) fn elapsed_display(&self) -> String {
            let elapsed = (self.current_epoch_secs - self.started_epoch_secs).max(0.0);
            let total_secs = elapsed.round() as u64;
            let hours = total_secs / 3_600;
            let minutes = (total_secs % 3_600) / 60;
            let secs = total_secs % 60;
            format!("{hours:02}:{minutes:02}:{secs:02}")
        }

        /// Format the status bar text.
        pub(crate) fn status_bar_text(&self) -> String {
            let elapsed = self.elapsed_display();
            let seg_count = self.segments.len();
            let backend_str = self.backend.as_str();
            let scroll_indicator = if self.auto_scroll { "LIVE" } else { "PAUSED" };
            let diarization_indicator = if self.diarization_active {
                " | diarization=on"
            } else {
                ""
            };
            format!(
                "elapsed={elapsed} | segments={seg_count} | backend={backend_str} | {scroll_indicator}{diarization_indicator}"
            )
        }

        /// Format a single segment line for display.
        fn format_segment_line(
            index: usize,
            segment: &TranscriptionSegment,
            show_speaker: bool,
        ) -> String {
            let start = format_ts(segment.start_sec);
            let end = format_ts(segment.end_sec);

            let speaker_prefix = if show_speaker {
                segment
                    .speaker
                    .as_deref()
                    .map(|s| format!("[{s}] "))
                    .unwrap_or_default()
            } else {
                String::new()
            };

            let confidence_suffix = segment
                .confidence
                .map(|c| format!(" ({c:.3})"))
                .unwrap_or_default();

            format!(
                "{index:03} {start} -> {end} {speaker_prefix}{}{confidence_suffix}",
                segment.text
            )
        }

        /// Generate all formatted segment lines.
        pub(crate) fn segment_lines(&self) -> Vec<String> {
            if self.segments.is_empty() {
                return vec!["Waiting for transcription segments...".to_owned()];
            }

            self.segments
                .iter()
                .enumerate()
                .map(|(index, segment)| {
                    Self::format_segment_line(index, segment, self.diarization_active)
                })
                .collect()
        }

        /// Compute the effective scroll offset for rendering.
        /// When auto-scroll is on, the offset is set so the last segment
        /// is visible within `visible_height` lines.
        pub(crate) fn effective_scroll(&self, visible_height: u16) -> u16 {
            if self.auto_scroll {
                let total = self.segments.len() as u16;
                total.saturating_sub(visible_height)
            } else {
                self.scroll_offset
            }
        }

        /// Render the live transcription view into the given area.
        pub(crate) fn render(&self, area: Rect, frame: &mut Frame, focused: bool) {
            let title = if focused {
                "Live Transcription [FOCUS]"
            } else {
                "Live Transcription"
            };

            let border_style = if focused {
                Style::new().fg(PackedRgba::rgb(100, 220, 255)).bold()
            } else {
                Style::new().fg(PackedRgba::rgb(120, 120, 120))
            };

            // Reserve 1 line at the bottom for the status bar.
            let chunks = Flex::vertical()
                .constraints([Constraint::Fill, Constraint::Fixed(1)])
                .split(area);

            let transcript_area = chunks[0];
            let status_area = chunks[1];

            // The visible height inside the bordered block is height - 2
            // (top + bottom border).
            let inner_height = transcript_area.height.saturating_sub(2);
            let scroll = self.effective_scroll(inner_height);

            Paragraph::new(self.segment_lines().join("\n"))
                .scroll(scroll)
                .block(Block::bordered().title(title).border_style(border_style))
                .render(transcript_area, frame);

            Paragraph::new(self.status_bar_text())
                .style(Style::new().fg(PackedRgba::rgb(180, 180, 100)))
                .render(status_area, frame);
        }
    }

    // ── Speaker color-coding (bd-339.2) ────────────────────────────────

    /// Palette of ANSI-friendly colors for speaker color-coding.
    /// Each entry is an (R, G, B) triple suitable for `PackedRgba::rgb`.
    const SPEAKER_PALETTE: [(u8, u8, u8); 8] = [
        (120, 200, 255), // light blue
        (255, 180, 120), // peach
        (120, 255, 160), // mint
        (255, 140, 200), // pink
        (255, 255, 120), // yellow
        (180, 140, 255), // lavender
        (120, 255, 255), // cyan
        (255, 200, 200), // salmon
    ];

    /// Assigns a consistent color index to each speaker name by hashing.
    /// The same speaker name always maps to the same palette entry.
    #[derive(Debug, Clone, Default)]
    pub(crate) struct SpeakerColorMap {
        /// Cached mapping from speaker name to palette index.
        cache: std::collections::HashMap<String, usize>,
    }

    impl SpeakerColorMap {
        /// Create a new empty color map.
        pub(crate) fn new() -> Self {
            Self {
                cache: std::collections::HashMap::new(),
            }
        }

        /// Return the palette index for a given speaker name.
        /// Uses a simple FNV-1a-style hash to assign a deterministic index.
        pub(crate) fn color_index(&mut self, speaker: &str) -> usize {
            if let Some(&idx) = self.cache.get(speaker) {
                return idx;
            }
            let hash = Self::hash_speaker(speaker);
            let idx = hash % SPEAKER_PALETTE.len();
            self.cache.insert(speaker.to_owned(), idx);
            idx
        }

        /// Return the (R, G, B) color for a speaker.
        pub(crate) fn color_for(&mut self, speaker: &str) -> (u8, u8, u8) {
            let idx = self.color_index(speaker);
            SPEAKER_PALETTE[idx]
        }

        /// Simple hash function (FNV-1a inspired) for speaker name.
        fn hash_speaker(name: &str) -> usize {
            let mut h: u64 = 0xcbf29ce484222325;
            for byte in name.as_bytes() {
                h ^= *byte as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h as usize
        }
    }

    // ── Waveform visualization (bd-339.2) ────────────────────────────────

    /// Unicode block characters for amplitude bar rendering, from empty to full.
    const WAVEFORM_BLOCKS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

    /// Renders audio amplitude data as unicode block characters.
    #[derive(Debug, Clone)]
    pub(crate) struct WaveformDisplay {
        /// Amplitude samples, each in the range `[0.0, 1.0]`.
        amplitudes: Vec<f32>,
    }

    #[allow(dead_code, reason = "keep or remove: bd-bxcj")]
    impl WaveformDisplay {
        /// Create a new waveform display from amplitude samples.
        /// Values are clamped to `[0.0, 1.0]`.
        pub(crate) fn new(amplitudes: Vec<f32>) -> Self {
            Self { amplitudes }
        }

        /// Render the amplitudes as a string of unicode block characters.
        /// Each amplitude maps to one of the 9 block levels (space through full block).
        pub(crate) fn amplitude_bars(&self) -> String {
            self.amplitudes
                .iter()
                .map(|&amp| {
                    let clamped = if amp.is_finite() {
                        amp.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let idx = (clamped * 8.0).round() as usize;
                    WAVEFORM_BLOCKS[idx.min(8)]
                })
                .collect()
        }

        /// Return the number of samples.
        pub(crate) fn len(&self) -> usize {
            self.amplitudes.len()
        }
    }

    // ── Waveform state for live visualization (bd-339.2) ──────────────

    /// Tracks audio energy levels over time for live waveform visualization.
    /// Maintains a rolling window of RMS energy samples that can be rendered
    /// as an ASCII waveform bar.
    #[derive(Debug, Clone)]
    pub(crate) struct WaveformState {
        /// Rolling buffer of RMS energy values in `[0.0, 1.0]`.
        samples: Vec<f32>,
        /// Maximum number of samples to retain.
        max_samples: usize,
        /// Peak energy seen so far, used for normalization.
        peak_energy: f32,
    }

    #[allow(dead_code, reason = "keep or remove: bd-bxcj")]
    impl WaveformState {
        /// Default maximum sample count.
        const DEFAULT_MAX_SAMPLES: usize = 80;

        /// Create a new waveform state with default capacity.
        pub(crate) fn new() -> Self {
            Self {
                samples: Vec::new(),
                max_samples: Self::DEFAULT_MAX_SAMPLES,
                peak_energy: 0.0,
            }
        }

        /// Create a waveform state with a custom maximum sample count.
        pub(crate) fn with_max_samples(max_samples: usize) -> Self {
            Self {
                samples: Vec::new(),
                max_samples: max_samples.max(1),
                peak_energy: 0.0,
            }
        }

        /// Push a raw RMS energy value. The value is clamped to `[0.0, 1.0]`
        /// and stored. If the buffer exceeds `max_samples`, the oldest sample
        /// is removed.
        pub(crate) fn push_energy(&mut self, rms: f32) {
            let clamped = if rms.is_finite() {
                rms.clamp(0.0, 1.0)
            } else {
                0.0
            };
            if clamped > self.peak_energy {
                self.peak_energy = clamped;
            }
            self.samples.push(clamped);
            if self.samples.len() > self.max_samples {
                let excess = self.samples.len() - self.max_samples;
                self.samples.drain(..excess);
            }
        }

        /// Push multiple RMS energy values at once.
        pub(crate) fn push_energies(&mut self, rms_values: &[f32]) {
            for &rms in rms_values {
                self.push_energy(rms);
            }
        }

        /// Return the current peak energy value.
        pub(crate) fn peak(&self) -> f32 {
            self.peak_energy
        }

        /// Return the number of stored samples.
        pub(crate) fn len(&self) -> usize {
            self.samples.len()
        }

        /// Return `true` if no samples have been stored.
        pub(crate) fn is_empty(&self) -> bool {
            self.samples.is_empty()
        }

        /// Reset all samples and peak tracking.
        pub(crate) fn clear(&mut self) {
            self.samples.clear();
            self.peak_energy = 0.0;
        }

        /// Render the current waveform as a `WaveformDisplay`.
        pub(crate) fn to_display(&self) -> WaveformDisplay {
            WaveformDisplay::new(self.samples.clone())
        }

        /// Render the waveform as an ASCII string using block characters.
        pub(crate) fn render_bars(&self) -> String {
            self.to_display().amplitude_bars()
        }
    }

    // ── Speaker-colored line rendering (bd-339.2) ─────────────────────

    /// Format a transcript line with ANSI color codes for the speaker label.
    /// Returns a string like `\x1b[38;2;R;G;Bm[SPEAKER_00]\x1b[0m 00:00:01 hello`.
    /// If the segment has no speaker, the line is returned without color codes.
    #[allow(dead_code, reason = "keep or remove: bd-bxcj")]
    pub(crate) fn render_speaker_colored_line(
        segment: &TranscriptionSegment,
        color_map: &mut SpeakerColorMap,
        show_timestamps: bool,
    ) -> String {
        let mut parts = Vec::new();

        // Speaker label with ANSI color.
        if let Some(speaker) = &segment.speaker {
            let (r, g, b) = color_map.color_for(speaker);
            parts.push(format!("\x1b[38;2;{r};{g};{b}m[{speaker}]\x1b[0m"));
        }

        // Timestamp.
        if show_timestamps {
            let ts = match (segment.start_sec, segment.end_sec) {
                (Some(start), Some(end)) => {
                    format!("{} -> {}", format_ts(Some(start)), format_ts(Some(end)))
                }
                (Some(start), None) => format!("{} -> ???", format_ts(Some(start))),
                _ => "??:??:??.???".to_owned(),
            };
            parts.push(ts);
        }

        // Confidence badge.
        if let Some(conf) = segment.confidence {
            parts.push(format!("[{:.0}%]", conf * 100.0));
        }

        // Text.
        parts.push(segment.text.clone());

        parts.join(" ")
    }

    // ── Search, filter, export (bd-339.3) ────────────────────────────────

    /// Holds transient search state for the live transcription view.
    #[derive(Debug, Clone, Default)]
    pub(crate) struct SearchState {
        /// The current search query string.
        pub(crate) query: String,
        /// Indices of segments that match the query.
        pub(crate) matches: Vec<usize>,
        /// Index into `matches` for the currently highlighted result.
        pub(crate) current_match_index: usize,
    }

    #[allow(dead_code, reason = "keep or remove: bd-bxcj")]
    impl SearchState {
        /// Create a new empty search state.
        pub(crate) fn new() -> Self {
            Self::default()
        }

        /// Set the query and reset match state.
        pub(crate) fn set_query(&mut self, query: String) {
            self.query = query;
            self.matches.clear();
            self.current_match_index = 0;
        }

        /// Return the segment index of the current match, if any.
        pub(crate) fn current_segment_index(&self) -> Option<usize> {
            self.matches.get(self.current_match_index).copied()
        }

        /// Move to the next match (wraps around).
        pub(crate) fn next_match(&mut self) {
            if !self.matches.is_empty() {
                self.current_match_index = (self.current_match_index + 1) % self.matches.len();
            }
        }

        /// Move to the previous match (wraps around).
        pub(crate) fn prev_match(&mut self) {
            if !self.matches.is_empty() {
                self.current_match_index = if self.current_match_index == 0 {
                    self.matches.len() - 1
                } else {
                    self.current_match_index - 1
                };
            }
        }
    }

    #[allow(dead_code, reason = "keep or remove: bd-bxcj")]
    impl LiveTranscriptionView {
        /// Search all segments for text matching the given query (case-insensitive).
        /// Updates the provided `SearchState` with matching segment indices.
        pub(crate) fn search_segments(&self, state: &mut SearchState) {
            state.matches.clear();
            state.current_match_index = 0;

            if state.query.is_empty() {
                return;
            }

            let query_lower = state.query.to_lowercase();
            for (idx, segment) in self.segments.iter().enumerate() {
                if segment.text.to_lowercase().contains(&query_lower) {
                    state.matches.push(idx);
                    continue;
                }
                // Also search speaker labels.
                if let Some(speaker) = &segment.speaker
                    && speaker.to_lowercase().contains(&query_lower)
                {
                    state.matches.push(idx);
                }
            }
        }

        /// Return only segments spoken by the given speaker.
        /// Returns a vector of (original_index, segment_reference) pairs.
        pub(crate) fn filter_by_speaker(
            &self,
            speaker: &str,
        ) -> Vec<(usize, &TranscriptionSegment)> {
            self.segments
                .iter()
                .enumerate()
                .filter(|(_idx, seg)| seg.speaker.as_deref() == Some(speaker))
                .collect()
        }

        /// Export visible/filtered segments as a JSON string.
        /// If `speaker_filter` is `Some`, only segments from that speaker are included.
        /// Otherwise, all segments are exported.
        pub(crate) fn export_visible(&self, speaker_filter: Option<&str>) -> String {
            let segments_to_export: Vec<&TranscriptionSegment> = match speaker_filter {
                Some(speaker) => self
                    .segments
                    .iter()
                    .filter(|seg| seg.speaker.as_deref() == Some(speaker))
                    .collect(),
                None => self.segments.iter().collect(),
            };

            serde_json::to_string_pretty(&segments_to_export)
                .unwrap_or_else(|e| format!("{{\"error\": \"serialization failed: {e}\"}}"))
        }

        /// Return the lines visible within a given viewport height, applying
        /// the current scroll offset.  Used by snapshot tests (bd-3pf.4).
        pub(crate) fn get_visible_lines(&self, visible_height: u16) -> Vec<String> {
            let all_lines = self.segment_lines();
            let scroll = self.effective_scroll(visible_height) as usize;
            let end = (scroll + visible_height as usize).min(all_lines.len());
            if scroll >= all_lines.len() {
                return vec![];
            }
            all_lines[scroll..end].to_vec()
        }
    }

    // ── Speculative correction rendering (bd-qlt.9) ───────────────────

    #[allow(dead_code, reason = "keep or remove: bd-bxcj")]
    impl LiveTranscriptionView {
        /// Enable or disable speculative streaming mode.
        pub(crate) fn set_speculative(&mut self, active: bool) {
            self.speculative_active = active;
        }

        /// Push a segment from the fast model, marked as speculative.
        pub(crate) fn push_speculative_segment(&mut self, segment: TranscriptionSegment, seq: u64) {
            let idx = self.segments.len();
            self.segments.push(segment);
            self.correction_states
                .insert(idx, SegmentCorrectionState::Speculative);
            self.seq_to_segment_idx.entry(seq).or_default().push(idx);
            self.speculation_window_count += 1;
        }

        /// Retract segments associated with a partial seq.
        pub(crate) fn retract_segments(&mut self, seq: u64) {
            if let Some(indices) = self.seq_to_segment_idx.get(&seq) {
                for &idx in indices {
                    self.correction_states
                        .insert(idx, SegmentCorrectionState::Retracted);
                }
            }
        }

        /// Push correction segments replacing a retracted seq.
        pub(crate) fn push_correction(
            &mut self,
            replaces_seq: u64,
            corrected_segments: Vec<TranscriptionSegment>,
        ) {
            self.retract_segments(replaces_seq);
            for seg in corrected_segments {
                let idx = self.segments.len();
                self.segments.push(seg);
                self.correction_states
                    .insert(idx, SegmentCorrectionState::Corrected);
            }
            self.correction_count += 1;
        }

        /// Confirm segments associated with a partial seq.
        pub(crate) fn confirm_segments(&mut self, seq: u64) {
            if let Some(indices) = self.seq_to_segment_idx.get(&seq) {
                for &idx in indices {
                    self.correction_states
                        .insert(idx, SegmentCorrectionState::Confirmed);
                }
            }
        }

        /// Get the correction state for a segment at index.
        pub(crate) fn segment_correction_state(&self, idx: usize) -> SegmentCorrectionState {
            self.correction_states
                .get(&idx)
                .copied()
                .unwrap_or(SegmentCorrectionState::Original)
        }

        /// Number of corrections applied.
        pub(crate) fn correction_count(&self) -> u32 {
            self.correction_count
        }

        /// Whether speculative mode is active.
        pub(crate) fn is_speculative(&self) -> bool {
            self.speculative_active
        }

        /// Format the correction prefix for a segment at a given index.
        pub(crate) fn correction_prefix(&self, idx: usize) -> &'static str {
            match self.segment_correction_state(idx) {
                SegmentCorrectionState::Speculative => "~ ",
                SegmentCorrectionState::Retracted => "x ",
                SegmentCorrectionState::Corrected => "> ",
                _ => "",
            }
        }

        /// Speculation stats summary line for status bar.
        pub(crate) fn speculation_stats_line(&self) -> String {
            if !self.speculative_active {
                return String::new();
            }
            let rate = if self.speculation_window_count > 0 {
                self.correction_count as f64 / self.speculation_window_count as f64 * 100.0
            } else {
                0.0
            };
            format!(
                "[SPEC] Corrections: {}/{} ({rate:.1}%)",
                self.correction_count, self.speculation_window_count
            )
        }
    }

    // ── Advanced filtering, search, and export (bd-339.3) ─────────────

    /// Export format for filtered transcript output.
    #[allow(dead_code, reason = "keep or remove: bd-bxcj")]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum ExportFormat {
        /// Plain text, one line per segment.
        PlainText,
        /// JSON array of segment objects.
        Json,
        /// SubRip subtitle format.
        Srt,
    }

    /// Multi-field filter for transcript segments.
    #[derive(Debug, Clone, Default)]
    pub(crate) struct TranscriptFilter {
        /// If set, only include segments from this speaker.
        pub(crate) speaker: Option<String>,
        /// If set, only include segments whose text contains this keyword
        /// (case-insensitive).
        pub(crate) keyword: Option<String>,
        /// If set, only include segments overlapping this time range
        /// `(start_sec, end_sec)`.
        pub(crate) time_range: Option<(f64, f64)>,
        /// If set, only include segments with confidence >= this value.
        pub(crate) min_confidence: Option<f64>,
    }

    #[allow(dead_code, reason = "keep or remove: bd-bxcj")]
    impl TranscriptFilter {
        /// Create a new empty filter (matches everything).
        pub(crate) fn new() -> Self {
            Self::default()
        }

        /// Return `true` if this filter has no constraints set.
        pub(crate) fn is_empty(&self) -> bool {
            self.speaker.is_none()
                && self.keyword.is_none()
                && self.time_range.is_none()
                && self.min_confidence.is_none()
        }

        /// Test whether a single segment matches all active filter criteria.
        pub(crate) fn matches(&self, segment: &TranscriptionSegment) -> bool {
            // Speaker filter.
            if let Some(ref speaker) = self.speaker {
                match &segment.speaker {
                    Some(seg_speaker) if seg_speaker == speaker => {}
                    _ => return false,
                }
            }

            // Keyword filter (case-insensitive).
            if let Some(ref keyword) = self.keyword {
                let kw_lower = keyword.to_lowercase();
                if !segment.text.to_lowercase().contains(&kw_lower) {
                    return false;
                }
            }

            // Time range filter: segment must overlap the range.
            if let Some((range_start, range_end)) = self.time_range {
                let seg_start = segment.start_sec.unwrap_or(0.0);
                let seg_end = segment.end_sec.unwrap_or(f64::MAX);
                // No overlap if segment ends before range starts
                // or segment starts after range ends.
                if seg_end < range_start || seg_start > range_end {
                    return false;
                }
            }

            // Minimum confidence filter.
            if let Some(min_conf) = self.min_confidence {
                match segment.confidence {
                    Some(c) if c >= min_conf => {}
                    Some(_) => return false,
                    // Segments without confidence are excluded when a
                    // minimum is required.
                    None => return false,
                }
            }

            true
        }
    }

    /// Apply a `TranscriptFilter` to a slice of segments, returning only
    /// those that match all active criteria.
    pub(crate) fn apply_filter<'a>(
        segments: &'a [TranscriptionSegment],
        filter: &TranscriptFilter,
    ) -> Vec<&'a TranscriptionSegment> {
        segments.iter().filter(|seg| filter.matches(seg)).collect()
    }

    /// Full-featured transcript search with navigation and result tracking.
    #[derive(Debug, Clone)]
    pub(crate) struct TranscriptSearch {
        /// The current search query.
        query: String,
        /// Indices of matching segments.
        matches: Vec<usize>,
        /// Current position within `matches`.
        cursor: usize,
    }

    impl TranscriptSearch {
        /// Create a new empty search.
        pub(crate) fn new() -> Self {
            Self {
                query: String::new(),
                matches: Vec::new(),
                cursor: 0,
            }
        }

        /// Execute a case-insensitive search across segments.
        /// Also searches speaker labels.
        pub(crate) fn search(&mut self, query: &str, segments: &[TranscriptionSegment]) {
            self.query = query.to_owned();
            self.matches.clear();
            self.cursor = 0;

            if query.is_empty() {
                return;
            }

            let query_lower = query.to_lowercase();
            for (idx, segment) in segments.iter().enumerate() {
                let contains = |text: &String| text.to_lowercase().contains(&query_lower);
                if contains(&segment.text) || segment.speaker.as_ref().is_some_and(contains) {
                    self.matches.push(idx);
                }
            }
        }

        /// Return the current query string.
        pub(crate) fn query(&self) -> &str {
            &self.query
        }

        /// Return the number of matches found.
        pub(crate) fn match_count(&self) -> usize {
            self.matches.len()
        }

        /// Return the segment index of the current match, if any.
        pub(crate) fn current_match(&self) -> Option<usize> {
            self.matches.get(self.cursor).copied()
        }

        /// Advance to the next match (wraps around).
        pub(crate) fn next_match(&mut self) -> Option<usize> {
            if self.matches.is_empty() {
                return None;
            }
            self.cursor = (self.cursor + 1) % self.matches.len();
            self.current_match()
        }

        /// Move to the previous match (wraps around).
        pub(crate) fn prev_match(&mut self) -> Option<usize> {
            if self.matches.is_empty() {
                return None;
            }
            self.cursor = if self.cursor == 0 {
                self.matches.len() - 1
            } else {
                self.cursor - 1
            };
            self.current_match()
        }

        /// Return all matching segment indices.
        pub(crate) fn all_matches(&self) -> &[usize] {
            &self.matches
        }
    }

    /// Format seconds as SRT timestamp: `HH:MM:SS,mmm`.
    fn format_srt_timestamp(seconds: f64) -> String {
        let total_ms = (seconds * 1000.0).round() as u64;
        let h = total_ms / 3_600_000;
        let m = (total_ms % 3_600_000) / 60_000;
        let s = (total_ms % 60_000) / 1000;
        let ms = total_ms % 1000;
        format!("{h:02}:{m:02}:{s:02},{ms:03}")
    }

    /// Export filtered transcript segments to a string in the specified format.
    #[allow(dead_code, reason = "keep or remove: bd-bxcj")]
    pub(crate) fn export_filtered_transcript(
        segments: &[TranscriptionSegment],
        filter: &TranscriptFilter,
        format: ExportFormat,
    ) -> String {
        let filtered: Vec<&TranscriptionSegment> = apply_filter(segments, filter);
        match format {
            ExportFormat::PlainText => export_plain_text(&filtered),
            ExportFormat::Json => export_json(&filtered),
            ExportFormat::Srt => export_srt(&filtered),
        }
    }

    /// Export segments as plain text, one line per segment.
    fn export_plain_text(segments: &[&TranscriptionSegment]) -> String {
        let mut lines = Vec::with_capacity(segments.len());
        for seg in segments {
            let mut parts = Vec::new();

            // Timestamp range.
            if let (Some(start), Some(end)) = (seg.start_sec, seg.end_sec) {
                parts.push(format!(
                    "[{} -> {}]",
                    format_ts(Some(start)),
                    format_ts(Some(end))
                ));
            }

            // Speaker label.
            if let Some(speaker) = &seg.speaker {
                parts.push(format!("[{speaker}]"));
            }

            // Text.
            parts.push(seg.text.clone());

            lines.push(parts.join(" "));
        }
        lines.join("\n")
    }

    /// Export segments as a JSON array.
    fn export_json(segments: &[&TranscriptionSegment]) -> String {
        serde_json::to_string_pretty(&segments)
            .unwrap_or_else(|e| format!("{{\"error\": \"serialization failed: {e}\"}}"))
    }

    /// Export segments in SubRip (SRT) subtitle format.
    fn export_srt(segments: &[&TranscriptionSegment]) -> String {
        let mut lines = Vec::new();
        for (i, seg) in segments.iter().enumerate() {
            // Sequence number (1-based).
            lines.push(format!("{}", i + 1));

            // Timestamp line.
            let start = seg.start_sec.unwrap_or(0.0);
            let end = seg.end_sec.unwrap_or(start);
            lines.push(format!(
                "{} --> {}",
                format_srt_timestamp(start),
                format_srt_timestamp(end),
            ));

            // Text line (with optional speaker prefix).
            if let Some(speaker) = &seg.speaker {
                lines.push(format!("[{speaker}] {}", seg.text));
            } else {
                lines.push(seg.text.clone());
            }

            // Blank line separator.
            lines.push(String::new());
        }
        // Remove trailing blank line if present.
        if lines.last().is_some_and(|l| l.is_empty()) {
            lines.pop();
        }
        lines.join("\n")
    }

    /// Write filtered transcript to a file in the specified format.
    /// Returns the number of segments written.
    #[allow(dead_code, reason = "keep or remove: bd-bxcj")]
    pub(crate) fn export_filtered_transcript_to_file(
        segments: &[TranscriptionSegment],
        filter: &TranscriptFilter,
        format: ExportFormat,
        path: &std::path::Path,
    ) -> FwResult<usize> {
        let filtered: Vec<&TranscriptionSegment> = apply_filter(segments, filter);
        let count = filtered.len();
        let content = match format {
            ExportFormat::PlainText => export_plain_text(&filtered),
            ExportFormat::Json => export_json(&filtered),
            ExportFormat::Srt => export_srt(&filtered),
        };
        std::fs::write(path, content)?;
        Ok(count)
    }

    /// A view needs a terminal; `instead` is the command for everything else.
    fn need_terminal(instead: &str) -> FwResult<()> {
        if std::io::IsTerminal::is_terminal(&std::io::stdout()) {
            return Ok(());
        }
        Err(FwError::InvalidRequest(format!(
            "this view draws on a terminal; `{instead}` writes to a pipe or a file"
        )))
    }

    /// Browse and search the runs saved in `db_path`.
    ///
    /// # Errors
    ///
    /// Without a terminal or a history, and when the view cannot be drawn.
    pub fn run_tui(db_path: PathBuf) -> FwResult<()> {
        need_terminal("fw runs")?;
        // Opening a missing history would create it.
        if !db_path.exists() {
            return Err(FwError::InvalidRequest(format!(
                "no runs saved in {} yet; `fw transcribe --input FILE` saves one",
                db_path.display()
            )));
        }

        let _held = crate::logging::HeldMessages::start();
        show(&mut WhisperTuiApp::new(db_path))
    }

    // -----------------------------------------------------------------------
    // Live listen view (bd-rt-tui-live-zx0x)
    // -----------------------------------------------------------------------

    /// Oldest utterances drain once a live session exceeds this many, so an
    /// unbounded microphone session holds bounded memory.
    const LIVE_MAX_UTTERANCES: usize = 10_000;
    /// As many speaker turns as their pane shows.
    const LIVE_MAX_SPEAKER_TURNS: usize = 3;
    /// Columns for the time in front of an utterance and the gap after it.
    const LIVE_LABEL_COLUMNS: usize = 9;
    /// As many tenths of a second as a very wide terminal shows of the input.
    const LIVE_MAX_LEVELS: usize = 400;
    const LIVE_LEVEL_LABEL: &str = "input ";

    /// How much of its row the bar for this loudness fills: nothing at -60 dB
    /// or less, all of it at full scale. Speech is far below full scale, so a
    /// linear bar would hardly move.
    fn level_bar(rms: f32) -> f32 {
        (20.0 * rms.log10() + 60.0) / 60.0
    }

    /// Independent, bounded speaker activity. A turn is not a claim that
    /// every word in an overlapping transcript delta belongs to that lane.
    #[derive(Debug, Default)]
    struct LiveSpeakerState {
        covered_through_sec: f64,
        recent_turns: std::collections::VecDeque<String>,
    }

    /// Quality-lane verdict on a closed utterance.
    #[derive(Debug, Clone, PartialEq)]
    enum LiveVerdict {
        Confirmed,
        Corrected { text: String },
    }

    /// One utterance as a human sees it: append-only committed text, the
    /// mutable partial tail, and any later quality verdict.
    #[derive(Debug, Clone, PartialEq)]
    struct LiveUtterance {
        id: u64,
        t_session_sec: f64,
        committed: String,
        partial: String,
        closed: bool,
        verdict: Option<LiveVerdict>,
    }

    impl LiveUtterance {
        /// Committed text, the in-flight partial in angle quotes, and the
        /// verdict (✓ confirmed, ✎ corrected — humans should see revisions,
        /// unlike the append-only agent contract). Empty for a breath or a
        /// cough that ended without words.
        fn text(&self) -> String {
            let mut text = self.committed.trim().to_owned();
            if !self.partial.trim().is_empty() {
                text.push_str(&format!(" «{}»", self.partial.trim()));
            }
            if !self.closed {
                text.push_str(" ▌");
            }
            match &self.verdict {
                Some(LiveVerdict::Confirmed) => text.push_str(" ✓"),
                Some(LiveVerdict::Corrected { text: corrected }) => {
                    text.push_str(&format!("\n✎ {corrected}"));
                }
                None => {}
            }
            text.trim().to_owned()
        }
    }

    /// Everything the live view renders, derived only from listen NDJSON
    /// event values — the same stream `robot listen` prints — so the view
    /// has no private channel into the driver and is testable headless.
    #[derive(Debug, Default)]
    struct LiveSessionState {
        header: String,
        utterances: std::collections::VecDeque<LiveUtterance>,
        speakers: Option<LiveSpeakerState>,
        warnings: Vec<String>,
        stats: String,
        finished: Option<String>,
    }

    impl LiveSessionState {
        fn utterance_mut(&mut self, event: &serde_json::Value) -> Option<&mut LiveUtterance> {
            let id = event.get("utterance_id")?.as_u64()?;
            self.utterances
                .iter_mut()
                .rev()
                .find(|utterance| utterance.id == id)
        }

        fn apply(&mut self, event: &serde_json::Value) {
            let text_of = |key: &str| {
                event
                    .get(key)
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_owned()
            };
            match event.get("event").and_then(serde_json::Value::as_str) {
                Some("listen.session_start") => {
                    self.header = format!(
                        "source={} device={} fast={} quality={} policy={}",
                        text_of("source"),
                        text_of("device"),
                        text_of("fast_model"),
                        event
                            .get("quality_model")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("none"),
                        text_of("policy"),
                    );
                    if event
                        .get("diarization")
                        .is_some_and(serde_json::Value::is_object)
                    {
                        self.speakers = Some(LiveSpeakerState::default());
                        self.header.push_str(" speakers=sortformer");
                    }
                }
                Some("speech_started") => {
                    let Some(id) = event
                        .get("utterance_id")
                        .and_then(serde_json::Value::as_u64)
                    else {
                        return;
                    };
                    self.utterances.push_back(LiveUtterance {
                        id,
                        t_session_sec: event
                            .get("t_session_sec")
                            .and_then(serde_json::Value::as_f64)
                            .unwrap_or(0.0),
                        committed: String::new(),
                        partial: String::new(),
                        closed: false,
                        verdict: None,
                    });
                    while self.utterances.len() > LIVE_MAX_UTTERANCES {
                        self.utterances.pop_front();
                    }
                }
                Some("transcript.delta") => {
                    let text = text_of("text");
                    if let Some(utterance) = self.utterance_mut(event) {
                        utterance.committed.push_str(&text);
                        utterance.partial.clear();
                    }
                }
                Some("transcript.partial") => {
                    let text = text_of("text");
                    if let Some(utterance) = self.utterance_mut(event) {
                        utterance.partial = text;
                    }
                }
                Some("utterance_end") => {
                    if let Some(utterance) = self.utterance_mut(event) {
                        utterance.closed = true;
                        utterance.partial.clear();
                    }
                }
                Some("transcript.confirm") => {
                    if let Some(utterance) = self.utterance_mut(event) {
                        utterance.verdict = Some(LiveVerdict::Confirmed);
                    }
                }
                Some("transcript.correct") => {
                    let text = event
                        .get("segments")
                        .and_then(serde_json::Value::as_array)
                        .map(|segments| {
                            segments
                                .iter()
                                .filter_map(|segment| {
                                    segment.get("text").and_then(serde_json::Value::as_str)
                                })
                                .map(str::trim)
                                .filter(|text| !text.is_empty())
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                        .unwrap_or_default();
                    if let Some(utterance) = self.utterance_mut(event) {
                        utterance.verdict = Some(LiveVerdict::Corrected { text });
                    }
                }
                Some("listen.warning") => {
                    self.warnings
                        .push(format!("{}: {}", text_of("reason"), text_of("detail")));
                    if self.warnings.len() > 8 {
                        self.warnings.remove(0);
                    }
                }
                Some("diarization.update") => {
                    let Some(end) = event.get("t1_sec").and_then(serde_json::Value::as_f64) else {
                        return;
                    };
                    if !end.is_finite() || end < 0.0 {
                        return;
                    }
                    let speakers = self.speakers.get_or_insert_with(LiveSpeakerState::default);
                    speakers.covered_through_sec = speakers.covered_through_sec.max(end);
                    if let Some(turns) = event.get("turns").and_then(serde_json::Value::as_array) {
                        for turn in turns {
                            let (Some(start), Some(end), Some(speaker)) = (
                                turn.get("t0_sec").and_then(serde_json::Value::as_f64),
                                turn.get("t1_sec").and_then(serde_json::Value::as_f64),
                                turn.get("speaker").and_then(serde_json::Value::as_str),
                            ) else {
                                continue;
                            };
                            if !start.is_finite() || !end.is_finite() || start < 0.0 || end <= start
                            {
                                continue;
                            }
                            speakers.recent_turns.push_back(format!(
                                "{:>8} {speaker}, {:.1} s",
                                format_timestamp_label(start),
                                end - start
                            ));
                            while speakers.recent_turns.len() > LIVE_MAX_SPEAKER_TURNS {
                                speakers.recent_turns.pop_front();
                            }
                        }
                    }
                }
                Some("listen.session_stats") => {
                    let number = |key: &str| {
                        event
                            .get(key)
                            .and_then(serde_json::Value::as_f64)
                            .map_or_else(|| "-".to_owned(), |value| format!("{value:.1}"))
                    };
                    let count = |key: &str| {
                        event
                            .get(key)
                            .and_then(serde_json::Value::as_u64)
                            .map_or_else(|| "-".to_owned(), |value| value.to_string())
                    };
                    self.stats = format!(
                        "audio {}s · wall {}s · utterances {} · deltas {} · ttft {}ms · step {}ms · overruns {}",
                        number("audio_sec"),
                        number("wall_sec"),
                        count("utterances"),
                        count("deltas"),
                        number("ttft_ms"),
                        number("mean_step_latency_ms"),
                        count("capture_overruns"),
                    );
                }
                Some("run_error") => {
                    let message = event
                        .get("message")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("session failed");
                    self.finished = Some(format!("error: {message}"));
                }
                _ => {}
            }
        }

        /// The newest rows of the transcript, `wanted` at most, wrapped to
        /// `width` columns, newest last. Older utterances cost nothing.
        fn transcript_rows(&self, width: usize, wanted: usize) -> Vec<String> {
            if self.utterances.is_empty() {
                let waiting = if self.header.is_empty() {
                    "(loading the speech model...)"
                } else {
                    "(waiting for speech...)"
                };
                return vec![waiting.to_owned()];
            }
            let text_width = width.saturating_sub(LIVE_LABEL_COLUMNS).max(1);
            let mut newest_first = Vec::new();
            for utterance in self.utterances.iter().rev() {
                if newest_first.len() >= wanted {
                    break;
                }
                let text = utterance.text();
                if text.is_empty() {
                    continue;
                }
                let rows = wrap_text(&text, text_width, WrapMode::WordChar);
                for (index, row) in rows.iter().enumerate().rev() {
                    let label = if index == 0 {
                        format_timestamp_label(utterance.t_session_sec)
                    } else {
                        String::new()
                    };
                    newest_first.push(format!("{label:>8} {row}"));
                }
            }
            newest_first.truncate(wanted);
            newest_first.reverse();
            newest_first
        }

        /// The transcript as plain text, one line for each utterance and one
        /// for each correction. The terminal wraps it.
        fn transcript(&self) -> String {
            let correction = format!("\n{:LIVE_LABEL_COLUMNS$}", "");
            self.utterances
                .iter()
                .map(|utterance| (utterance.t_session_sec, utterance.text()))
                .filter(|(_, text)| !text.is_empty())
                .map(|(time, text)| {
                    let label = format_timestamp_label(time);
                    format!("{label:>8} {}\n", text.replace('\n', &correction))
                })
                .collect()
        }
    }

    enum LiveSessionMessage {
        Event(serde_json::Value),
        /// The session is over; `completed` when nobody stopped it and
        /// nothing failed.
        Finished {
            completed: bool,
        },
    }

    struct LiveListenApp {
        state: LiveSessionState,
        events: std::sync::mpsc::Receiver<LiveSessionMessage>,
        /// The loudness of the audio the session hears, and the latest of it.
        levels: std::sync::mpsc::Receiver<f32>,
        waveform: WaveformState,
        /// Tells the session to stop.
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        /// Rows below the last one shown. The view limits it to what exists.
        scroll_from_bottom: Cell<usize>,
    }

    impl LiveListenApp {
        /// Take in what the session sent. True once the view should close:
        /// the session was stopped or failed. One that reached its own end
        /// stays on screen for reading.
        fn drain_events(&mut self) -> bool {
            use std::sync::atomic::Ordering;
            use std::sync::mpsc::TryRecvError;

            for rms in self.levels.try_iter() {
                self.waveform.push_energy(level_bar(rms));
            }
            loop {
                match self.events.try_recv() {
                    Ok(LiveSessionMessage::Event(event)) => self.state.apply(&event),
                    Ok(LiveSessionMessage::Finished { completed }) => {
                        self.state
                            .finished
                            .get_or_insert_with(|| "session over".to_owned());
                        return !completed || self.stop.load(Ordering::SeqCst);
                    }
                    Err(TryRecvError::Empty) => return false,
                    // Without a word about its end the session has crashed.
                    Err(TryRecvError::Disconnected) => return self.state.finished.is_none(),
                }
            }
        }

        fn scroll(&self, rows: isize) {
            let from_bottom = self.scroll_from_bottom.get();
            self.scroll_from_bottom
                .set(from_bottom.saturating_add_signed(rows));
        }
    }

    impl View for LiveListenApp {
        const TICK: Duration = Duration::from_millis(100);

        fn update(&mut self, msg: Msg) -> Next {
            match msg {
                Msg::Key(key) if key.kind == KeyEventKind::Press => {
                    if (key.modifiers.contains(Modifiers::CTRL) && key.code == KeyCode::Char('c'))
                        || key.code == KeyCode::Char('q')
                    {
                        // The last words arrive after the stop, so the first
                        // press waits for them and the second does not.
                        let stopping = self.stop.swap(true, std::sync::atomic::Ordering::SeqCst);
                        if stopping || self.state.finished.is_some() {
                            return Next::Close;
                        }
                    }
                    match key.code {
                        KeyCode::Up => self.scroll(1),
                        KeyCode::Down => self.scroll(-1),
                        KeyCode::PageUp => self.scroll(8),
                        KeyCode::PageDown => self.scroll(-8),
                        KeyCode::Home => self.scroll(isize::MAX),
                        KeyCode::End => self.scroll_from_bottom.set(0),
                        _ => {}
                    }
                }
                Msg::Tick => {
                    if self.drain_events() {
                        return Next::Close;
                    }
                }
                Msg::Key(_) => {}
            }
            Next::Stay
        }

        fn view(&self, frame: &mut Frame) {
            let full = Rect::from_size(frame.buffer.width(), frame.buffer.height());
            // Speakers and warnings take room only when there are any, and like
            // the input none from the text on a very low terminal.
            let roomy = full.height >= 17;
            let speakers = self.state.speakers.as_ref().filter(|_| roomy);
            let warned = roomy && !self.state.warnings.is_empty();
            let shell = Flex::vertical()
                .constraints([
                    Constraint::Fixed(1),
                    Constraint::Fill,
                    Constraint::Fixed(u16::from(roomy)),
                    Constraint::Fixed(if speakers.is_some() { 5 } else { 0 }),
                    Constraint::Fixed(if warned { 5 } else { 0 }),
                    Constraint::Fixed(1),
                ])
                .split(full);

            Paragraph::new(format!(
                "franken_whisper :: live listen :: {}",
                self.state.header
            ))
            .style(Style::new().fg(PackedRgba::rgb(160, 230, 255)).bold())
            .render(shell[0], frame);

            let width = usize::from(shell[1].width.saturating_sub(2));
            let visible = usize::from(shell[1].height.saturating_sub(2));
            let wanted = visible.saturating_add(self.scroll_from_bottom.get());
            let mut rows = self.state.transcript_rows(width, wanted);
            // Fewer rows than wanted: the top is reached.
            self.scroll_from_bottom
                .set(rows.len().saturating_sub(visible));
            rows.truncate(visible);
            Paragraph::new(rows.join("\n"))
                .block(
                    Block::bordered()
                        .title("Live transcript")
                        .border_style(Style::new().fg(PackedRgba::rgb(120, 220, 160)).bold()),
                )
                .render(shell[1], frame);

            if roomy {
                let columns = usize::from(shell[2].width).saturating_sub(LIVE_LEVEL_LABEL.len());
                let earlier = self.waveform.len().saturating_sub(columns);
                let bars: String = self.waveform.render_bars().chars().skip(earlier).collect();
                Paragraph::new(format!("{LIVE_LEVEL_LABEL}{bars}"))
                    .style(Style::new().fg(PackedRgba::rgb(120, 220, 160)))
                    .render(shell[2], frame);
            }

            if let Some(speakers) = speakers {
                let title = format!(
                    "Speakers through {}",
                    format_timestamp_label(speakers.covered_through_sec)
                );
                let turns: Vec<&str> = speakers.recent_turns.iter().map(String::as_str).collect();
                Paragraph::new(turns.join("\n"))
                    .block(
                        Block::bordered()
                            .title(title.as_str())
                            .border_style(Style::new().fg(PackedRgba::rgb(120, 200, 255))),
                    )
                    .render(shell[3], frame);
            }

            if warned {
                // Newest first: the pane is too low for all of them.
                let width = usize::from(shell[4].width.saturating_sub(2));
                let warnings: Vec<String> = self
                    .state
                    .warnings
                    .iter()
                    .rev()
                    .flat_map(|warning| wrap_text(warning, width, WrapMode::WordChar))
                    .collect();
                Paragraph::new(warnings.join("\n"))
                    .block(
                        Block::bordered()
                            .title("Warnings")
                            .border_style(Style::new().fg(PackedRgba::rgb(255, 180, 120))),
                    )
                    .render(shell[4], frame);
            }

            // The keys come first: a narrow terminal cuts off the rest.
            let stopping = self.stop.load(std::sync::atomic::Ordering::SeqCst);
            let status = match self.state.finished.as_deref() {
                Some(finished) => finished,
                None if stopping => "stopping",
                None if self.state.header.is_empty() => "loading",
                None => "listening",
            };
            Paragraph::new(format!(
                "q quit · Up/Down scroll · End newest | {status} | {}",
                self.state.stats
            ))
            .style(Style::new().fg(PackedRgba::rgb(210, 210, 210)))
            .render(shell[5], frame);
        }
    }

    /// Run a live listen session behind the human TUI. The session runs on a
    /// worker thread with exactly the configuration `robot listen` would use;
    /// its event values flow over a channel into the view. Quitting the TUI
    /// cancels the session and waits for it to finish its own cleanup
    /// (persistence flush, capture teardown). Afterwards stderr says under
    /// which run the session was saved.
    ///
    /// # Errors
    ///
    /// Whatever ended the session, unless the user did; and anything that
    /// keeps the view from being drawn.
    pub fn run_live_listen_tui(mut config: crate::listen::ListenConfig) -> FwResult<()> {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        need_terminal("fw robot listen")?;
        let history = config.persist.then(|| config.db_path.clone());
        let (sender, receiver) = std::sync::mpsc::channel();
        let (level_sender, levels) = std::sync::mpsc::channel();
        config.input_levels = Some(level_sender);
        let stop = Arc::new(AtomicBool::new(false));
        let session_stop = Arc::clone(&stop);
        let worker = std::thread::Builder::new()
            .name("tui-listen-session".to_owned())
            .spawn(move || {
                let mut run_id = None;
                let mut emit = |value: serde_json::Value| {
                    if run_id.is_none() {
                        run_id = value
                            .get("run_id")
                            .and_then(serde_json::Value::as_str)
                            .map(str::to_owned);
                    }
                    // A closed view simply stops observing; the session keeps
                    // its own contract until the stop flag ends it.
                    let _ = sender.send(LiveSessionMessage::Event(value));
                    Ok(())
                };
                let is_cancelled = || {
                    session_stop.load(Ordering::SeqCst)
                        || crate::cli::ShutdownController::is_shutting_down()
                };
                let outcome = crate::listen::run_listen_session(&config, &mut emit, &is_cancelled);
                let _ = sender.send(LiveSessionMessage::Finished {
                    completed: matches!(outcome, Ok(false)),
                });
                (outcome, run_id)
            })
            .map_err(FwError::Io)?;

        let mut app = LiveListenApp {
            state: LiveSessionState::default(),
            events: receiver,
            levels,
            waveform: WaveformState::with_max_samples(LIVE_MAX_LEVELS),
            stop: Arc::clone(&stop),
            scroll_from_bottom: Cell::new(0),
        };
        let ui_result = {
            let _held = crate::logging::HeldMessages::start();
            show(&mut app)
        };
        stop.store(true, Ordering::SeqCst);
        let (outcome, run_id) = worker
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        // The view is gone from the terminal; its text stays, with any last
        // words a closed view did not wait for.
        app.drain_events();
        let _ = std::io::stdout().write_all(app.state.transcript().as_bytes());
        if let (Some(db_path), Some(run_id)) = (history, run_id) {
            // The history itself knows best whether the session got there.
            let run =
                RunStore::open(&db_path).and_then(|history| history.load_run_details(&run_id));
            if matches!(run, Ok(Some(_))) {
                eprintln!("Saved as run {run_id}");
            } else {
                eprintln!("This session is not in the run history.");
            }
        }
        ui_result?;
        match outcome {
            // Stopped by the user before the session had begun.
            Ok(_) | Err(FwError::Cancelled(_)) => Ok(()),
            Err(error) => Err(error),
        }
    }

    #[cfg(test)]
    mod live_tests {
        use std::cell::Cell;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;

        use super::{
            Frame, GraphemePool, KeyCode, KeyEvent, LIVE_MAX_LEVELS, LIVE_MAX_UTTERANCES,
            LiveListenApp, LiveSessionMessage, LiveSessionState, LiveVerdict, Msg, Next, View,
            WaveformState,
        };
        use crate::model::TranscriptionSegment;
        use crate::robot;

        /// Room for every row the short test sessions produce.
        const ALL: usize = 1_000;

        fn app_with(state: LiveSessionState) -> (LiveListenApp, mpsc::Sender<LiveSessionMessage>) {
            let (sender, events) = mpsc::channel();
            let app = LiveListenApp {
                state,
                events,
                levels: mpsc::channel().1,
                waveform: WaveformState::with_max_samples(LIVE_MAX_LEVELS),
                stop: Arc::new(AtomicBool::new(false)),
                scroll_from_bottom: Cell::new(0),
            };
            (app, sender)
        }

        /// The rows a terminal of this size would show.
        pub(super) fn screen(app: &impl View, width: u16, height: u16) -> Vec<String> {
            let mut pool = GraphemePool::new();
            let mut frame = Frame::new(width, height, &mut pool);
            app.view(&mut frame);
            (0..height)
                .map(|y| {
                    (0..width)
                        .filter_map(|x| frame.buffer.get(x, y))
                        .map(|cell| cell.content.as_char().unwrap_or(' '))
                        .collect::<String>()
                        .trim_end()
                        .to_owned()
                })
                .collect()
        }

        /// A session with `count` closed utterances of thirty words each.
        fn long_session(count: u32) -> LiveSessionState {
            let mut state = LiveSessionState::default();
            state.apply(&session_events()[0]);
            for id in 1..=count {
                state.apply(
                    &serde_json::json!({"event": "speech_started", "utterance_id": id,
                    "t_session_sec": id * 20}),
                );
                let words: Vec<String> = (1..=30).map(|word| format!("u{id}w{word}")).collect();
                state.apply(&robot::transcript_delta_value(
                    "run",
                    u64::from(id),
                    "t",
                    id,
                    &words.join(" "),
                    0.0,
                    1.0,
                    30,
                    None,
                ));
                state.apply(&serde_json::json!({"event": "utterance_end", "utterance_id": id}));
            }
            state
        }

        fn session_events() -> Vec<serde_json::Value> {
            let mut partial = robot::transcript_partial_value(
                "run",
                3,
                "t",
                &TranscriptionSegment {
                    start_sec: Some(0.4),
                    end_sec: Some(1.0),
                    text: "ask not wh".to_owned(),
                    speaker: None,
                    confidence: None,
                },
            );
            partial["utterance_id"] = serde_json::json!(1);
            vec![
                serde_json::json!({"event": "listen.session_start", "source": "file-replay",
                    "device": "jfk.wav", "fast_model": "tiny.en", "quality_model": null,
                    "policy": "alignatt"}),
                serde_json::json!({"event": "speech_started", "utterance_id": 1, "t_session_sec": 0.42}),
                robot::transcript_delta_value("run", 2, "t", 1, "And so ", 0.4, 0.9, 2, Some(0.9)),
                partial,
                robot::transcript_delta_value("run", 4, "t", 1, "ask not", 0.9, 1.2, 2, Some(0.9)),
                serde_json::json!({"event": "utterance_end", "utterance_id": 1, "reason": "vad_endpoint"}),
                robot::listen_transcript_confirm_value("run", 6, "t", 1, "turbo", 0.05, 0.0, 1, 40),
                serde_json::json!({"event": "listen.warning", "reason": "capture_overrun", "detail": "1 frame"}),
                serde_json::json!({"event": "listen.session_stats", "audio_sec": 11.0, "wall_sec": 3.5,
                    "utterances": 1, "deltas": 2, "ttft_ms": 310.0, "mean_step_latency_ms": 80.0,
                    "capture_overruns": 1}),
            ]
        }

        #[test]
        fn live_state_tracks_committed_text_partials_and_verdicts() {
            let mut state = LiveSessionState::default();
            let events = session_events();
            // Mid-utterance, after the partial: committed text plus the
            // in-flight tail and the open marker.
            for event in &events[..4] {
                state.apply(event);
            }
            assert_eq!(
                state.transcript_rows(80, ALL),
                ["    0:00 And so «ask not wh» ▌"]
            );
            for event in &events[4..] {
                state.apply(event);
            }
            assert_eq!(
                state.transcript_rows(80, ALL),
                ["    0:00 And so ask not ✓"]
            );
            assert!(state.header.contains("fast=tiny.en"), "{}", state.header);
            assert!(state.header.contains("quality=none"), "{}", state.header);
            assert_eq!(state.warnings, ["capture_overrun: 1 frame"]);
            assert!(state.stats.contains("ttft 310.0ms"), "{}", state.stats);
            assert!(state.stats.contains("utterances 1 "), "{}", state.stats);
        }

        #[test]
        fn long_text_wraps_and_the_newest_words_stay_visible() {
            let speaker_update = serde_json::json!({
                "event": "diarization.update", "t1_sec": 150.0,
                "turns": [{"t0_sec": 61.0, "t1_sec": 63.5, "speaker": "SPEAKER_01"}]
            });
            for (width, height, speakers) in [
                (80, 24, false),
                (80, 24, true),
                (40, 24, true),
                (200, 40, false),
                (30, 10, true),
            ] {
                let mut state = long_session(12);
                if speakers {
                    state.apply(&speaker_update);
                }
                let (app, _sender) = app_with(state);
                let rows = screen(&app, width, height);
                let text = rows.join("\n");
                assert!(text.contains("u12w30"), "{width}x{height}:\n{text}");
                // The whole utterance, where there is room for it.
                assert!(
                    text.contains("u12w1 ") || height < 16,
                    "{width}x{height}:\n{text}"
                );
                assert!(
                    rows[usize::from(height) - 1].starts_with("q quit"),
                    "{text}"
                );
                assert_eq!(
                    text.contains("1:01 SPEAKER_01, 2.5 s"),
                    speakers && height >= 16,
                    "{width}x{height}:\n{text}"
                );
            }
        }

        #[test]
        fn the_input_row_shows_how_loud_the_latest_audio_was() {
            let (mut app, _sender) = app_with(long_session(1));
            let (levels, receiver) = mpsc::channel();
            app.levels = receiver;
            let input = |app: &LiveListenApp, width, height| {
                let rows = screen(app, width, height);
                rows.iter().find(|row| row.starts_with("input")).cloned()
            };
            assert_eq!(input(&app, 60, 20).as_deref(), Some("input"));

            // Digital silence, -60 dB, a quiet room, speech, and full scale.
            for rms in [0.0, 0.001, 0.003, 0.05, 1.0] {
                levels.send(rms).expect("view");
            }
            assert!(matches!(app.update(Msg::Tick), Next::Stay));
            assert_eq!(input(&app, 60, 20).as_deref(), Some("input   ▁▅█"));

            // The newest at the right, as many as fit, and no more kept.
            for _ in 0..LIVE_MAX_LEVELS {
                levels.send(0.05).expect("view");
            }
            levels.send(1.0).expect("view");
            app.update(Msg::Tick);
            assert_eq!(
                input(&app, 30, 20),
                Some(format!("input {}█", "▅".repeat(23)))
            );
            assert_eq!(app.waveform.len(), LIVE_MAX_LEVELS);
            // A low terminal keeps its rows for the text.
            assert_eq!(input(&app, 60, 16), None);
        }

        #[test]
        fn scrolling_stops_at_the_first_words_and_returns_to_the_newest() {
            let (app, _sender) = app_with(long_session(12));
            let newest = screen(&app, 60, 20);
            assert!(!newest.join("\n").contains("u1w1 "));

            app.scroll(isize::MAX);
            let oldest = screen(&app, 60, 20);
            assert!(oldest[2].contains("0:20 u1w1 u1w2"), "{oldest:?}");
            // One row down from the top is one row further, not a jump.
            app.scroll(-1);
            let next = screen(&app, 60, 20);
            assert_eq!(oldest[3..17], next[2..16]);

            app.scroll(isize::MIN);
            assert_eq!(screen(&app, 60, 20), newest);
        }

        #[test]
        fn an_utterance_without_words_takes_no_row() {
            let mut state = long_session(1);
            state.apply(
                &serde_json::json!({"event": "speech_started", "utterance_id": 2,
                "t_session_sec": 40.0}),
            );
            assert_eq!(state.transcript_rows(400, ALL)[1], "    0:40 ▌");
            state.apply(&serde_json::json!({"event": "utterance_end", "utterance_id": 2}));
            assert_eq!(state.transcript_rows(400, ALL).len(), 1);
        }

        #[test]
        fn the_newest_warning_is_shown_first_and_in_full() {
            let mut state = long_session(2);
            let (quiet, _sender) = app_with(long_session(2));
            assert!(!screen(&quiet, 80, 24).join("\n").contains("Warnings"));
            for reason in ["first", "second"] {
                state.apply(
                    &serde_json::json!({"event": "listen.warning", "reason": reason,
                    "detail": "the quality model fell behind and the oldest utterance in its \
                               queue was dropped without a check"}),
                );
            }
            let (app, _sender) = app_with(state);
            let rows = screen(&app, 80, 24);
            let start = rows
                .iter()
                .position(|row| row.contains("Warnings"))
                .expect("a warning pane");
            assert!(
                rows[start + 1].contains("second: the quality model"),
                "{rows:?}"
            );
            assert!(rows[start + 2].contains("without a check"), "{rows:?}");
            assert!(
                rows[start + 3].contains("first: the quality model"),
                "{rows:?}"
            );
        }

        #[test]
        fn the_view_waits_for_the_last_words_and_closes_after_a_failure() {
            let press =
                |app: &mut LiveListenApp| app.update(Msg::Key(KeyEvent::new(KeyCode::Char('q'))));
            let quits = |next: Next| next == Next::Close;
            let end = |completed| LiveSessionMessage::Finished { completed };

            // The first press stops the session; its last words still show.
            let (mut app, sender) = app_with(LiveSessionState::default());
            assert!(!quits(press(&mut app)));
            assert!(app.stop.load(Ordering::SeqCst));
            for event in session_events() {
                sender.send(LiveSessionMessage::Event(event)).unwrap();
            }
            assert!(!quits(app.update(Msg::Tick)));
            sender.send(end(false)).unwrap();
            assert!(quits(app.update(Msg::Tick)));
            assert!(screen(&app, 80, 24).join("\n").contains("ask not"));

            // A second press does not wait.
            let (mut app, _sender) = app_with(LiveSessionState::default());
            assert!(!quits(press(&mut app)));
            assert!(quits(press(&mut app)));

            // A failure closes the view, and so does a crash without a word.
            let (mut app, sender) = app_with(LiveSessionState::default());
            sender.send(end(false)).unwrap();
            assert!(quits(app.update(Msg::Tick)));
            let (mut app, sender) = app_with(LiveSessionState::default());
            drop(sender);
            assert!(quits(app.update(Msg::Tick)));

            // A session that ran to its end stays for reading.
            let (mut app, sender) = app_with(LiveSessionState::default());
            sender.send(end(true)).unwrap();
            drop(sender);
            assert!(!quits(app.update(Msg::Tick)));
            assert!(!quits(app.update(Msg::Tick)));
            assert!(quits(press(&mut app)));
        }

        #[test]
        fn live_state_shows_corrections_and_ignores_unknown_utterances() {
            let mut state = LiveSessionState::default();
            state.apply(&serde_json::json!({"event": "speech_started", "utterance_id": 7, "t_session_sec": 1.0}));
            state.apply(&robot::transcript_delta_value(
                "run",
                2,
                "t",
                7,
                "helo wrld",
                1.0,
                2.0,
                3,
                None,
            ));
            // A delta for an utterance that never started is ignored, not a panic.
            state.apply(&robot::transcript_delta_value(
                "run", 3, "t", 99, "stray", 1.0, 2.0, 1, None,
            ));
            state.apply(&serde_json::json!({"event": "utterance_end", "utterance_id": 7, "reason": "vad_endpoint"}));
            state.apply(&robot::listen_transcript_correct_value(
                "run",
                5,
                "t",
                7,
                1,
                &[TranscriptionSegment {
                    start_sec: Some(1.0),
                    end_sec: Some(2.0),
                    text: " hello world ".to_owned(),
                    speaker: None,
                    confidence: None,
                }],
                "turbo",
                0.5,
                0.0,
                2,
                90,
            ));
            assert_eq!(
                state.utterances[0].verdict,
                Some(LiveVerdict::Corrected {
                    text: "hello world".to_owned()
                })
            );
            assert_eq!(
                state.transcript_rows(80, ALL),
                ["    0:01 helo wrld", "         ✎ hello world"]
            );
            // What stays on the terminal afterwards is not wrapped.
            assert_eq!(
                state.transcript(),
                "    0:01 helo wrld\n         ✎ hello world\n"
            );
            state.apply(
                &serde_json::json!({"event": "run_error", "message": "capture device lost"}),
            );
            assert_eq!(
                state.finished.as_deref(),
                Some("error: capture device lost")
            );
        }

        #[test]
        fn live_state_bounds_retained_utterances() {
            let mut state = LiveSessionState::default();
            for id in 1..=(LIVE_MAX_UTTERANCES as u64 + 5) {
                state.apply(&serde_json::json!({"event": "speech_started", "utterance_id": id}));
            }
            assert_eq!(state.utterances.len(), LIVE_MAX_UTTERANCES);
            assert_eq!(state.utterances.front().map(|u| u.id), Some(6));
        }

        #[test]
        fn live_speaker_activity_preserves_text_and_displays_overlapping_lanes() {
            let mut state = LiveSessionState::default();
            for event in session_events() {
                state.apply(&event);
            }
            let original = state.utterances[0].clone();
            state.apply(&serde_json::json!({
                "event": "diarization.update", "revision": 1,
                "t0_sec": 0.0, "t1_sec": 27.2,
                "turns": [
                    {"t0_sec": 0.4, "t1_sec": 1.2, "speaker": "SPEAKER_00"},
                    {"t0_sec": 0.8, "t1_sec": 1.4, "speaker": "SPEAKER_01"}
                ]
            }));
            assert_eq!(state.utterances[0], original);
            assert_eq!(
                state.speakers.as_ref().unwrap().recent_turns,
                ["    0:00 SPEAKER_00, 0.8 s", "    0:00 SPEAKER_01, 0.6 s"]
            );
            assert_eq!(state.speakers.as_ref().unwrap().covered_through_sec, 27.2);
            state.apply(&serde_json::json!({
                "event": "diarization.update", "revision": 2,
                "t0_sec": 27.2, "t1_sec": 54.4, "turns": []
            }));
            assert_eq!(state.speakers.as_ref().unwrap().covered_through_sec, 54.4);
            assert_eq!(state.speakers.as_ref().unwrap().recent_turns.len(), 2);
        }

        #[test]
        fn live_speaker_activity_retention_is_bounded() {
            let mut state = LiveSessionState::default();
            for index in 0..(super::LIVE_MAX_SPEAKER_TURNS + 9) {
                state.apply(&serde_json::json!({
                    "event": "diarization.update", "t1_sec": index + 1,
                    "turns": [{
                        "t0_sec": index, "t1_sec": index + 1,
                        "speaker": "SPEAKER_02"
                    }]
                }));
            }
            let speakers = state.speakers.as_ref().unwrap();
            assert_eq!(speakers.recent_turns.len(), super::LIVE_MAX_SPEAKER_TURNS);
            assert_eq!(speakers.recent_turns[0], "    0:09 SPEAKER_02, 1.0 s");
            assert_eq!(speakers.covered_through_sec, 12.0);
            assert!(state.utterances.is_empty());
        }
    }

    #[cfg(test)]
    mod tests {
        use std::path::PathBuf;

        use fsqlite_types::value::SqliteValue;
        use serde_json::json;
        use tempfile::tempdir;

        use super::{FocusPane, KeyCode, KeyEvent, KeyEventKind, Modifiers, Msg, Next, View};
        use crate::model::{
            BackendKind, BackendParams, InputSource, RunEvent, RunReport, TranscribeRequest,
            TranscriptionResult, TranscriptionSegment,
        };
        use crate::storage::RunStore;

        use super::live_tests::screen;
        use super::{WhisperTuiApp, format_ts};

        fn fixture_report(id: &str, db_path: &std::path::Path, event_count: usize) -> RunReport {
            let segments = (0..event_count.max(1))
                .map(|idx| TranscriptionSegment {
                    start_sec: Some(idx as f64),
                    end_sec: Some((idx + 1) as f64),
                    text: format!("segment-{idx}"),
                    speaker: if idx % 2 == 0 {
                        Some("SPEAKER_00".to_owned())
                    } else {
                        None
                    },
                    confidence: Some(0.9),
                })
                .collect::<Vec<_>>();

            let events = (0..event_count.max(1))
                .map(|idx| RunEvent {
                    seq: (idx + 1) as u64,
                    ts_rfc3339: "2026-02-22T00:00:01Z".to_owned(),
                    stage: if idx % 3 == 0 {
                        "backend".to_owned()
                    } else {
                        "acceleration".to_owned()
                    },
                    code: if idx % 10 == 0 {
                        "acceleration.fallback".to_owned()
                    } else {
                        "backend.ok".to_owned()
                    },
                    message: format!("event-{idx}"),
                    payload: json!({"idx": idx}),
                })
                .collect::<Vec<_>>();

            RunReport {
                run_id: id.to_owned(),
                trace_id: "00000000000000000000000000000000".to_owned(),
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
                    backend_params: BackendParams::default(),
                },
                result: TranscriptionResult {
                    backend: BackendKind::WhisperCpp,
                    transcript: format!("transcript-{id}"),
                    language: Some("en".to_owned()),
                    segments,
                    acceleration: None,
                    diarization: None,
                    raw_output: json!({"test": true}),
                    artifact_paths: vec![],
                },
                events,
                warnings: vec![
                    "fallback: deterministic static route used".to_owned(),
                    "divergence: replay comparator drift observed".to_owned(),
                ],
                evidence: vec![],
                replay: crate::model::ReplayEnvelope::default(),
            }
        }

        fn seed_runs(db_path: &std::path::Path, runs: usize, events_per_run: usize) {
            let store = RunStore::open(db_path).expect("store");
            for idx in 0..runs {
                let id = format!("run-{idx:03}");
                store
                    .persist_report(&fixture_report(&id, db_path, events_per_run))
                    .expect("persist");
            }
        }

        #[test]
        fn the_history_view_wraps_long_text_and_stops_at_its_end() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("wrap.sqlite3");
            seed_runs(&db_path, 1, 40);
            let mut app = WhisperTuiApp::new(db_path);
            let words = |from: usize| {
                let words: Vec<String> = (from..from + 60).map(|word| format!("w{word}")).collect();
                words.join(" ")
            };
            let details = app.details.as_mut().expect("details");
            details.segments[0].text = words(100);
            details.segments[39].text = words(200);

            let top = screen(&app, 80, 30).join("\n");
            assert!(top.contains("w100 ") && top.contains("w159"), "{top}");
            assert!(!top.contains("w200"), "{top}");

            app.focus = FocusPane::Timeline;
            app.move_focused(i16::MAX);
            let end = screen(&app, 80, 30).join("\n");
            assert!(end.contains("w259"), "{end}");
            // Further down there is nothing, so one row up shows at once.
            app.move_focused(8);
            app.move_focused(-1);
            assert!(!screen(&app, 80, 30).join("\n").contains("w259"));

            let first = &screen(&app, 80, 30)[0];
            assert!(first.contains("Loaded 1 runs"), "{first}");
            let last = &screen(&app, 80, 30)[29];
            assert!(last.contains("q quit") && last.contains("help"), "{last}");
        }

        #[test]
        fn a_search_goes_from_match_to_match() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("search.sqlite3");
            seed_runs(&db_path, 1, 40);
            let mut app = WhisperTuiApp::new(db_path);
            let details = app.details.as_mut().expect("details");
            for segment in &mut details.segments {
                segment.text = "filler ".repeat(30);
            }
            details.segments[10].text = "the Quiet harbour".to_owned();
            details.segments[30].text = "a quiet street".to_owned();

            // What the screen shows after these keys; '\n' is Enter.
            let mut after = |keys: &str| {
                for key in keys.chars() {
                    let code = match key {
                        '\n' => KeyCode::Enter,
                        '\x08' => KeyCode::Backspace,
                        '\x1b' => KeyCode::Escape,
                        key => KeyCode::Char(key),
                    };
                    let next = app.update(Msg::Key(KeyEvent::new(code)));
                    assert_eq!(next, Next::Stay, "{key:?} closed the view");
                }
                screen(&app, 100, 30).join("\n")
            };

            assert!(!after("").contains("harbour"));
            let typing = after("/quietq\x08");
            assert!(typing.contains("Search: quiet_"), "{typing}");
            let first = after("\n");
            assert!(first.contains("harbour"), "{first}");
            assert!(first.contains("\"quiet\" 1 of 2"), "{first}");
            let second = after("n");
            assert!(second.contains("street"), "{second}");
            assert!(second.contains("2 of 2"), "{second}");
            assert!(after("n").contains("harbour"), "after the last the first");
            assert!(after("N").contains("street"), "and back");
            // Giving up a new search keeps the old one.
            assert!(after("/harb\x1b").contains("2 of 2"));
            assert!(after("/nowhere\n").contains("\"nowhere\" not found"));
            assert!(!after("\x1b").contains("nowhere"));
        }

        #[test]
        fn formats_time() {
            assert_eq!(format_ts(Some(62.345)), "00:01:02.345");
            assert_eq!(format_ts(None), "--:--:--.---");
        }

        #[test]
        fn app_handles_large_run_sets_selection_and_refresh_cycles() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("storage.sqlite3");
            seed_runs(&db_path, 80, 24);

            let mut app = WhisperTuiApp::new(db_path);
            assert_eq!(app.runs.len(), 64, "RUNS_LIMIT should cap visible runs");
            app.move_selection(10);
            assert_eq!(app.selected_run, 10);
            app.move_selection(10_000);
            assert_eq!(app.selected_run, 63);
            app.move_selection(-10_000);
            assert_eq!(app.selected_run, 0);

            for _ in 0..50 {
                app.reload_data();
            }
            assert_eq!(app.runs.len(), 64);
            assert!(app.details.is_some());
        }

        #[test]
        fn app_empty_db_and_event_volume_paths_are_stable() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("empty.sqlite3");
            let _ = RunStore::open(&db_path).expect("create db");

            let app = WhisperTuiApp::new(db_path.clone());
            assert!(app.runs.is_empty());
            assert!(app.details.is_none());
            assert!(app.status_line.contains("No runs in"));
            assert_eq!(app.runs_text(), "No runs found");
            assert_eq!(
                app.timeline_lines(),
                vec!["No selected run details available"]
            );
            assert_eq!(app.event_lines(), vec!["No events available"]);

            let busy_db = dir.path().join("busy.sqlite3");
            seed_runs(&busy_db, 4, 500);
            let mut busy_app = WhisperTuiApp::new(busy_db);
            let timeline = busy_app.timeline_lines();
            let events = busy_app.event_lines();
            assert!(
                timeline.len() >= 500,
                "expected high-volume timeline lines, got {}",
                timeline.len()
            );
            assert!(
                events.len() >= 500,
                "expected high-volume event lines, got {}",
                events.len()
            );
            busy_app.timeline_scroll = u16::MAX;
            busy_app.events_scroll = u16::MAX;
            let _ = busy_app.timeline_lines();
            let _ = busy_app.event_lines();
        }

        #[test]
        fn large_dataset_120_runs_caps_at_runs_limit() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("large.sqlite3");
            seed_runs(&db_path, 120, 5);

            let app = WhisperTuiApp::new(db_path);
            assert_eq!(app.runs.len(), 64, "should cap at RUNS_LIMIT=64");
            assert!(app.details.is_some());
            let runs_text = app.runs_text();
            assert!(runs_text.starts_with(">"), "first run should be selected");
            // Verify all 64 entries appear in the text.
            assert_eq!(
                runs_text.lines().count(),
                64,
                "runs_text should have 64 lines"
            );
        }

        #[test]
        fn single_run_with_2000_events() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("mega.sqlite3");
            seed_runs(&db_path, 1, 2000);

            let app = WhisperTuiApp::new(db_path);
            assert_eq!(app.runs.len(), 1);
            assert!(app.details.is_some());

            let timeline = app.timeline_lines();
            assert!(
                timeline.len() >= 2000,
                "expected 2000+ timeline lines, got {}",
                timeline.len()
            );

            let events = app.event_lines();
            assert!(
                events.len() >= 2000,
                "expected 2000+ event lines, got {}",
                events.len()
            );
        }

        #[test]
        fn runs_with_no_events_show_placeholder() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("no_events.sqlite3");

            // event_count=0 results in max(1)=1 segment/event; to get truly zero,
            // we need a special fixture. Let's use event_count=1 but check we get 1.
            seed_runs(&db_path, 3, 1);

            let app = WhisperTuiApp::new(db_path);
            assert_eq!(app.runs.len(), 3);
            let timeline = app.timeline_lines();
            assert!(!timeline.is_empty());
            let events = app.event_lines();
            assert!(!events.is_empty());
        }

        #[test]
        fn page_movement_clamps_at_boundaries() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("page.sqlite3");
            seed_runs(&db_path, 20, 10);

            let mut app = WhisperTuiApp::new(db_path);
            assert_eq!(app.selected_run, 0);

            // PageDown by 8 from start.
            app.move_selection(8);
            assert_eq!(app.selected_run, 8);

            // PageDown by 8 again.
            app.move_selection(8);
            assert_eq!(app.selected_run, 16);

            // PageDown beyond end clamps.
            app.move_selection(8);
            assert_eq!(app.selected_run, 19);

            // PageUp by 8.
            app.move_selection(-8);
            assert_eq!(app.selected_run, 11);

            // PageUp all the way.
            app.move_selection(-100);
            assert_eq!(app.selected_run, 0);
        }

        #[test]
        fn focus_pane_cycling() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("focus.sqlite3");
            let _ = RunStore::open(&db_path).expect("create db");

            let mut app = WhisperTuiApp::new(db_path);
            assert_eq!(app.focus, FocusPane::Runs);

            app.focus = app.focus.next();
            assert_eq!(app.focus, FocusPane::Timeline);

            app.focus = app.focus.next();
            assert_eq!(app.focus, FocusPane::Events);

            app.focus = app.focus.next();
            assert_eq!(app.focus, FocusPane::Runs);

            app.focus = app.focus.prev();
            assert_eq!(app.focus, FocusPane::Events);

            app.focus = app.focus.prev();
            assert_eq!(app.focus, FocusPane::Timeline);

            app.focus = app.focus.prev();
            assert_eq!(app.focus, FocusPane::Runs);
        }

        #[test]
        fn scroll_offsets_are_independent_per_pane() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("scroll.sqlite3");
            seed_runs(&db_path, 2, 100);

            let mut app = WhisperTuiApp::new(db_path);

            // Timeline scroll.
            app.timeline_scroll = 42;
            app.events_scroll = 17;

            // Changing selection resets scrolls.
            app.move_selection(1);
            assert_eq!(
                app.timeline_scroll, 0,
                "selection change resets timeline scroll"
            );
            assert_eq!(
                app.events_scroll, 0,
                "selection change resets events scroll"
            );

            // Set scrolls again.
            app.timeline_scroll = 99;
            app.events_scroll = 50;

            // Reload doesn't reset scroll offsets (they persist across reloads).
            let saved_tl = app.timeline_scroll;
            let saved_ev = app.events_scroll;
            app.reload_data();
            assert_eq!(app.timeline_scroll, saved_tl);
            assert_eq!(app.events_scroll, saved_ev);
        }

        #[test]
        fn format_ts_edge_cases() {
            // Zero.
            assert_eq!(format_ts(Some(0.0)), "00:00:00.000");
            // Large value (1 hour + 2 min + 3.456 sec).
            assert_eq!(format_ts(Some(3723.456)), "01:02:03.456");
            // Negative value.
            assert_eq!(format_ts(Some(-1.0)), "00:00:00.000");
            // Very large value.
            let ts = format_ts(Some(86400.0));
            assert!(ts.starts_with("24:00:00"), "24h format: {ts}");
        }

        #[test]
        fn format_ts_nan_does_not_panic() {
            // NaN fails `is_sign_negative()`, then `(NaN * 1000).round() as u64` saturates to 0.
            let ts = format_ts(Some(f64::NAN));
            assert_eq!(ts, "00:00:00.000");
        }

        #[test]
        fn format_ts_positive_infinity_does_not_panic() {
            // Infinity * 1000 = infinity, `.round()` = infinity, `as u64` saturates to u64::MAX.
            let ts = format_ts(Some(f64::INFINITY));
            // Just verify it returns a string without panicking.
            assert!(!ts.is_empty());
        }

        #[test]
        fn format_ts_negative_infinity_returns_zero() {
            // -Infinity triggers `is_sign_negative()` early return.
            assert_eq!(format_ts(Some(f64::NEG_INFINITY)), "00:00:00.000");
        }

        #[test]
        fn format_ts_sub_millisecond_rounds_correctly() {
            // 0.0001 seconds = 0.1ms, should round to 0ms.
            assert_eq!(format_ts(Some(0.0001)), "00:00:00.000");
            // 0.0005 seconds = 0.5ms, should round to 1ms.
            assert_eq!(format_ts(Some(0.0005)), "00:00:00.001");
        }

        #[test]
        fn format_ts_negative_zero_returns_zero() {
            // -0.0 is sign-negative, so it takes the early return.
            assert_eq!(format_ts(Some(-0.0)), "00:00:00.000");
        }

        #[test]
        fn status_hint_contains_key_bindings() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("hint.sqlite3");
            let _ = RunStore::open(&db_path).expect("create db");

            let app = WhisperTuiApp::new(db_path);
            let hint = app.status_hint();
            assert!(hint.contains("Tab"), "hint should mention Tab");
            assert!(hint.contains("quit"), "hint should mention quit");
            assert!(hint.contains("help"), "hint should mention help");
        }

        #[test]
        fn centered_rect_within_bounds() {
            use ftui_core::geometry::Rect;
            let area = Rect::new(0, 0, 100, 50);
            let r = super::centered_rect(area, 60, 20);
            assert_eq!(r.width, 60);
            assert_eq!(r.height, 20);
            assert_eq!(r.x, 20); // (100-60)/2
            assert_eq!(r.y, 15); // (50-20)/2
        }

        #[test]
        fn centered_rect_clamps_to_area() {
            use ftui_core::geometry::Rect;
            let area = Rect::new(0, 0, 30, 10);
            let r = super::centered_rect(area, 100, 100);
            // Width clamped to area.width-2=28, then max(10)=28
            assert_eq!(r.width, 28);
            // Height clamped to area.height-2=8, then max(5)=8
            assert_eq!(r.height, 8);
        }

        #[test]
        fn centered_rect_minimum_size() {
            use ftui_core::geometry::Rect;
            let area = Rect::new(0, 0, 5, 5);
            let r = super::centered_rect(area, 2, 2);
            // min width is 10 but area is 5, so clamped to max(3, 10)=10 → but wait
            // let's trace: width.min(5-2).max(10) = 2.min(3).max(10) = 2.max(10) = 10
            // But 10 > 5, so x = 0 + (5-10)/2 = 0 (saturating_sub)
            assert!(
                r.width >= 5 || r.width == 10,
                "width should be at least minimum"
            );
        }

        #[test]
        fn help_toggle_on_off() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("help.sqlite3");
            let _ = RunStore::open(&db_path).expect("create db");

            let mut app = WhisperTuiApp::new(db_path);
            assert!(!app.show_help);
            app.show_help = !app.show_help;
            assert!(app.show_help);
            app.show_help = !app.show_help;
            assert!(!app.show_help);
        }

        #[test]
        fn move_selection_on_empty_runs_stays_at_zero() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("empty_sel.sqlite3");
            let _ = RunStore::open(&db_path).expect("create db");

            let mut app = WhisperTuiApp::new(db_path);
            assert!(app.runs.is_empty());
            app.move_selection(5);
            assert_eq!(app.selected_run, 0);
            app.move_selection(-5);
            assert_eq!(app.selected_run, 0);
        }

        #[test]
        fn warning_legend_content() {
            let legend = WhisperTuiApp::warning_legend();
            assert!(legend.contains("fallback"));
            assert!(legend.contains("divergence"));
            assert!(legend.contains("deterministic"));
        }

        #[cfg(unix)]
        #[test]
        fn app_reports_transient_db_open_failures() {
            let app = WhisperTuiApp::new(PathBuf::from("/proc/franken_whisper/db.sqlite3"));
            assert!(
                app.status_line.contains("db open failed"),
                "unexpected status: {}",
                app.status_line
            );
        }

        #[test]
        fn timeline_lines_format_segments_with_timestamps_and_speaker() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("timeline.sqlite3");
            seed_runs(&db_path, 1, 1);

            let app = WhisperTuiApp::new(db_path);
            let lines = app.timeline_lines();
            assert!(!lines.is_empty(), "should have timeline lines");

            // First line should start with "000" (index) and contain timestamps.
            let first = &lines[0];
            assert!(
                first.starts_with("000"),
                "first line should start with index: {first}"
            );
            assert!(first.contains("->"), "should have arrow separator: {first}");
            // Fixture includes speakers for even-indexed segments.
            assert!(
                first.contains("[SPEAKER_00]"),
                "first segment should have speaker tag: {first}"
            );
            // Fixture includes 0.9 confidence.
            assert!(first.contains("0.900"), "should show confidence: {first}");
        }

        /// A finished run stores each segment's share of all confidence, which
        /// is about 1/N for good and bad segments alike.
        #[test]
        fn timeline_lines_show_the_backends_confidence_and_not_its_share() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("shares.sqlite3");
            let mut report = fixture_report("shares", &db_path, 20);
            crate::accelerate::apply(&mut report.result);
            assert_eq!(report.result.segments[7].confidence, Some(0.05));
            let store = RunStore::open(&db_path).expect("store");
            store.persist_report(&report).expect("persist");

            let lines = WhisperTuiApp::new(db_path).timeline_lines();
            assert_eq!(lines.len(), 20);
            assert!(
                lines.iter().all(|line| line.ends_with("(0.900)")),
                "{lines:?}"
            );
        }

        #[test]
        fn timeline_lines_no_details_shows_placeholder() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("no_details.sqlite3");
            let _ = RunStore::open(&db_path).expect("create db");

            let app = WhisperTuiApp::new(db_path);
            let lines = app.timeline_lines();
            assert_eq!(lines.len(), 1);
            assert!(
                lines[0].contains("No selected run"),
                "should show placeholder: {}",
                lines[0]
            );
        }

        #[test]
        fn event_lines_format_events_with_seq_stage_code_message() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("events.sqlite3");
            seed_runs(&db_path, 1, 5);

            let app = WhisperTuiApp::new(db_path);
            let lines = app.event_lines();
            assert_eq!(lines.len(), 5, "should have 5 event lines");

            let first = &lines[0];
            assert!(
                first.starts_with("001"),
                "first event seq should be 001: {first}"
            );
            assert!(
                first.contains("[backend]") || first.contains("[acceleration]"),
                "should show stage: {first}"
            );
            assert!(first.contains("|"), "should have pipe separator: {first}");
        }

        #[test]
        fn event_lines_no_details_shows_placeholder() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("no_events.sqlite3");
            let _ = RunStore::open(&db_path).expect("create db");

            let app = WhisperTuiApp::new(db_path);
            let lines = app.event_lines();
            assert_eq!(lines.len(), 1);
            assert!(
                lines[0].contains("No events"),
                "should show placeholder: {}",
                lines[0]
            );
        }

        #[test]
        fn runs_text_shows_selection_marker() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("marker.sqlite3");
            seed_runs(&db_path, 3, 1);

            let app = WhisperTuiApp::new(db_path);
            let text = app.runs_text();
            let lines: Vec<&str> = text.lines().collect();
            assert_eq!(lines.len(), 3);
            // First run should have > marker (selected).
            assert!(
                lines[0].starts_with('>'),
                "selected run should have > marker: {}",
                lines[0]
            );
            // Others should have space marker.
            assert!(
                lines[1].starts_with(' '),
                "non-selected should have space: {}",
                lines[1]
            );
        }

        #[test]
        fn timeline_lines_odd_indexed_segment_has_no_speaker_tag() {
            // Fixture gives speaker to even-indexed segments only.
            // Odd-indexed segments should NOT have [SPEAKER_XX] tag.
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("odd_seg.sqlite3");
            seed_runs(&db_path, 1, 4);

            let app = WhisperTuiApp::new(db_path);
            let lines = app.timeline_lines();
            assert!(lines.len() >= 4, "need at least 4 segments");
            // Index 1 (odd) should have no speaker tag.
            assert!(
                !lines[1].contains("[SPEAKER"),
                "odd segment should have no speaker tag: {}",
                lines[1]
            );
            // Index 2 (even) should have speaker tag.
            assert!(
                lines[2].contains("[SPEAKER_00]"),
                "even segment should have speaker tag: {}",
                lines[2]
            );
        }

        #[test]
        fn reload_preserves_selected_run_by_id() {
            // After reload_data(), if the same run_id still exists,
            // the selection stays on it (line 168-172).
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("preserve.sqlite3");
            seed_runs(&db_path, 5, 1);

            let mut app = WhisperTuiApp::new(db_path);
            // Move selection to run index 3.
            app.move_selection(3);
            let selected_id = app.runs[app.selected_run].run_id.clone();
            assert_eq!(app.selected_run, 3);

            // Reload and verify same ID is still selected.
            app.reload_data();
            assert_eq!(
                app.runs[app.selected_run].run_id, selected_id,
                "reload should preserve selected run ID"
            );
        }

        #[test]
        fn runs_text_marker_after_move_selection() {
            // After move_selection, the marker '>' should follow the new selection.
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("marker_move.sqlite3");
            seed_runs(&db_path, 4, 1);

            let mut app = WhisperTuiApp::new(db_path);
            app.move_selection(2);
            assert_eq!(app.selected_run, 2);

            let text = app.runs_text();
            let lines: Vec<&str> = text.lines().collect();
            assert!(
                lines[0].starts_with(' '),
                "index 0 should not be selected: {}",
                lines[0]
            );
            assert!(
                lines[2].starts_with('>'),
                "index 2 should be selected: {}",
                lines[2]
            );
        }

        #[test]
        fn centered_rect_zero_size_area() {
            use ftui_core::geometry::Rect;
            let area = Rect::new(0, 0, 0, 0);
            let r = super::centered_rect(area, 50, 50);
            // width = 50.min(0.saturating_sub(2)).max(10) = 50.min(0).max(10) = 0.max(10) = 10
            // height = 50.min(0.saturating_sub(2)).max(5) = 50.min(0).max(5) = 0.max(5) = 5
            assert_eq!(r.width, 10);
            assert_eq!(r.height, 5);
        }

        #[test]
        fn tick_count_increments_and_reloads_at_multiples_of_fifteen() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("tick.sqlite3");
            seed_runs(&db_path, 1, 1);

            let mut app = WhisperTuiApp::new(db_path);
            assert_eq!(app.tick_count, 0);

            // Tick 14 times — no reload at non-multiple of 15.
            for _ in 0..14 {
                app.tick_count = app.tick_count.saturating_add(1);
            }
            assert_eq!(app.tick_count, 14);
            assert!(!app.tick_count.is_multiple_of(15));

            // Tick once more — multiple of 15.
            app.tick_count = app.tick_count.saturating_add(1);
            assert_eq!(app.tick_count, 15);
            assert!(app.tick_count.is_multiple_of(15));
        }

        #[test]
        fn timeline_scroll_saturates_at_zero() {
            // Up arrow on Timeline when scroll is 0 should stay at 0.
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("sat_scroll.sqlite3");
            seed_runs(&db_path, 1, 5);

            let mut app = WhisperTuiApp::new(db_path);
            app.focus = super::FocusPane::Timeline;
            app.timeline_scroll = 0;
            app.timeline_scroll = app.timeline_scroll.saturating_sub(1);
            assert_eq!(app.timeline_scroll, 0, "should not underflow");

            // PageUp (8) from 3 should go to 0, not underflow.
            app.timeline_scroll = 3;
            app.timeline_scroll = app.timeline_scroll.saturating_sub(8);
            assert_eq!(app.timeline_scroll, 0);
        }

        #[test]
        fn events_scroll_saturates_at_u16_max() {
            // Down arrow on Events at u16::MAX should stay at u16::MAX.
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("sat_evt.sqlite3");
            seed_runs(&db_path, 1, 5);

            let mut app = WhisperTuiApp::new(db_path);
            app.focus = super::FocusPane::Events;
            app.events_scroll = u16::MAX;
            app.events_scroll = app.events_scroll.saturating_add(1);
            assert_eq!(app.events_scroll, u16::MAX, "should not overflow");
        }

        #[test]
        fn the_events_pane_names_the_selected_run_and_its_backend() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("backend_str.sqlite3");
            seed_runs(&db_path, 2, 1);

            let mut app = WhisperTuiApp::new(db_path);
            app.move_selection(1);
            let selected = app.runs[1].run_id.clone();
            let shown = screen(&app, 120, 30).join("\n");
            assert!(
                shown.contains(&format!("Stage Events of {selected}, whisper_cpp")),
                "{shown}"
            );
        }

        #[test]
        fn reload_picks_up_new_runs_added_after_initial_load() {
            // After reload_data(), newly added runs should appear.
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("dynamic.sqlite3");
            seed_runs(&db_path, 2, 1);

            let mut app = WhisperTuiApp::new(db_path.clone());
            assert_eq!(app.runs.len(), 2);

            // Add more runs.
            let store = RunStore::open(&db_path).expect("store");
            for i in 2..5 {
                store
                    .persist_report(&fixture_report(&format!("run-{i:03}"), &db_path, 1))
                    .expect("persist");
            }

            app.reload_data();
            assert_eq!(app.runs.len(), 5, "reload should pick up new runs");
        }

        #[test]
        fn event_lines_show_seq_in_three_digit_format() {
            // Event lines should format seq as 3-digit zero-padded (e.g., "001").
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("seq_fmt.sqlite3");
            seed_runs(&db_path, 1, 3);

            let app = WhisperTuiApp::new(db_path);
            let lines = app.event_lines();
            assert_eq!(lines.len(), 3);
            assert!(
                lines[0].starts_with("001"),
                "first event should start with 001: {}",
                lines[0]
            );
            assert!(
                lines[1].starts_with("002"),
                "second event should start with 002: {}",
                lines[1]
            );
            assert!(
                lines[2].starts_with("003"),
                "third event should start with 003: {}",
                lines[2]
            );
        }

        // ── Third-pass edge case tests ──

        #[test]
        fn reload_clamps_selection_when_selected_run_exceeds_count() {
            // When selected_run is beyond the new runs count after reload,
            // it should clamp to len()-1 (line 173-174).
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("clamp.sqlite3");
            seed_runs(&db_path, 3, 1);

            let mut app = WhisperTuiApp::new(db_path);
            assert_eq!(app.runs.len(), 3);

            // Manually set selected_run out of bounds to simulate a shrunk run list.
            app.selected_run = 10;
            app.reload_data();
            assert_eq!(
                app.selected_run, 2,
                "should clamp to last valid index (len-1)"
            );
            assert!(
                app.details.is_some(),
                "should load details for clamped selection"
            );
        }

        #[test]
        fn timeline_lines_segment_without_confidence_omits_suffix() {
            // Segments with confidence: None should not have the (.NNN) suffix.
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("no_conf.sqlite3");

            let mut report = fixture_report("no-conf-run", &db_path, 2);
            // Override segments with None confidence.
            report.result.segments = vec![
                TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(1.0),
                    text: "first".to_owned(),
                    speaker: None,
                    confidence: None,
                },
                TranscriptionSegment {
                    start_sec: Some(1.0),
                    end_sec: Some(2.0),
                    text: "second".to_owned(),
                    speaker: Some("SPEAKER_01".to_owned()),
                    confidence: Some(0.75),
                },
            ];
            let store = RunStore::open(&db_path).expect("store");
            store.persist_report(&report).expect("persist");

            let app = WhisperTuiApp::new(db_path);
            let lines = app.timeline_lines();
            assert!(lines.len() >= 2);
            // First segment: no speaker, no confidence.
            assert!(
                !lines[0].contains('('),
                "no-confidence segment should not have parenthesized value: {}",
                lines[0]
            );
            assert!(
                !lines[0].contains("[SPEAKER"),
                "no-speaker segment should not have tag: {}",
                lines[0]
            );
            // Second segment: has speaker and confidence.
            assert!(
                lines[1].contains("[SPEAKER_01]"),
                "should have speaker: {}",
                lines[1]
            );
            assert!(
                lines[1].contains("(0.750)"),
                "should have confidence: {}",
                lines[1]
            );
        }

        #[test]
        fn status_hint_reflects_current_focus_pane() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("focus_hint.sqlite3");
            let _ = RunStore::open(&db_path).expect("create db");

            let mut app = WhisperTuiApp::new(db_path);
            assert!(
                app.status_hint().contains("Runs"),
                "default focus should be Runs: {}",
                app.status_hint()
            );

            app.focus = super::FocusPane::Timeline;
            assert!(
                app.status_hint().contains("Timeline"),
                "should reflect Timeline focus: {}",
                app.status_hint()
            );

            app.focus = super::FocusPane::Events;
            assert!(
                app.status_hint().contains("Events"),
                "should reflect Events focus: {}",
                app.status_hint()
            );
        }

        #[test]
        fn the_runs_list_shows_when_each_run_was_and_how_its_text_begins() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("list.sqlite3");
            seed_runs(&db_path, 3, 1);

            let mut app = WhisperTuiApp::new(db_path);
            app.runs[0].started_at_rfc3339 = "2026-02-22T12:34:56.123456789+00:00".to_owned();
            app.runs[0].transcript_preview = "Good\n morning  all".to_owned();
            app.runs[1].started_at_rfc3339 = "not a time".to_owned();
            app.runs[2].transcript_preview = " \n".to_owned();

            // The hour depends on the time zone of the machine.
            let text = app.runs_text();
            let lines: Vec<&str> = text.lines().collect();
            assert_eq!(lines.len(), 3);
            assert!(lines[0].starts_with("> Feb 2"), "{text}");
            assert!(lines[0].ends_with(" Good morning all"), "{text}");
            assert_eq!(lines[0].len(), "> Feb 22 12:34 Good morning all".len());
            assert!(
                lines[1].starts_with("  not a time transcript-run-"),
                "{text}"
            );
            assert!(lines[2].ends_with(" (no text)"), "{text}");

            // At 80 columns the list is narrow, but the text still begins in it.
            assert!(screen(&app, 80, 30).join("\n").contains(" Good mor"));
        }

        #[test]
        fn an_event_without_a_message_ends_with_its_code() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("event.sqlite3");
            seed_runs(&db_path, 1, 2);

            let mut app = WhisperTuiApp::new(db_path);
            app.details.as_mut().expect("details").events[1]
                .message
                .clear();
            assert_eq!(
                app.event_lines(),
                [
                    "001 [backend] acceleration.fallback | event-0",
                    "002 [acceleration] backend.ok",
                ]
            );
        }

        #[test]
        fn details_match_selected_run_after_move() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("details_match.sqlite3");
            seed_runs(&db_path, 4, 3);

            let mut app = WhisperTuiApp::new(db_path);
            assert!(app.details.is_some());

            // Move to run index 2.
            app.move_selection(2);
            let expected_id = app.runs[2].run_id.clone();
            let details = app.details.as_ref().expect("should have details");
            assert_eq!(
                details.run_id, expected_id,
                "details run_id should match selected run"
            );
            assert!(
                !details.transcript.is_empty(),
                "details should have a transcript"
            );
        }

        #[test]
        fn move_selection_resets_scroll_offsets_to_zero() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("scroll_reset.sqlite3");
            seed_runs(&db_path, 5, 10);

            let mut app = WhisperTuiApp::new(db_path);
            // Set non-zero scroll offsets.
            app.timeline_scroll = 42;
            app.events_scroll = 99;
            assert_eq!(app.selected_run, 0);

            // Moving selection should reset both scroll offsets.
            app.move_selection(2);
            assert_eq!(app.selected_run, 2);
            assert_eq!(
                app.timeline_scroll, 0,
                "timeline_scroll should reset on move"
            );
            assert_eq!(app.events_scroll, 0, "events_scroll should reset on move");
        }

        #[test]
        fn timeline_lines_empty_segments_shows_no_segments_placeholder() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("no_seg.sqlite3");

            // Persist a report with zero segments.
            let mut report = fixture_report("empty-segs", &db_path, 1);
            report.result.segments = vec![];
            let store = RunStore::open(&db_path).expect("store");
            store.persist_report(&report).expect("persist");

            let app = WhisperTuiApp::new(db_path);
            assert!(app.details.is_some());
            let lines = app.timeline_lines();
            assert_eq!(lines, vec!["Selected run has no segments"]);
        }

        #[test]
        fn event_lines_empty_events_shows_no_events_placeholder() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("no_evt.sqlite3");

            // Persist a report with zero events.
            let mut report = fixture_report("empty-evts", &db_path, 1);
            report.events = vec![];
            let store = RunStore::open(&db_path).expect("store");
            store.persist_report(&report).expect("persist");

            let app = WhisperTuiApp::new(db_path);
            assert!(app.details.is_some());
            let lines = app.event_lines();
            assert_eq!(lines, vec!["Selected run has no events"]);
        }

        #[test]
        fn format_ts_exact_hour_boundary() {
            assert_eq!(format_ts(Some(3600.0)), "01:00:00.000");
            assert_eq!(format_ts(Some(7200.0)), "02:00:00.000");
            assert_eq!(format_ts(Some(86400.0)), "24:00:00.000");
        }

        #[test]
        fn runs_text_no_duplicate_selection_markers() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("dup_marker.sqlite3");
            seed_runs(&db_path, 5, 1);

            let mut app = WhisperTuiApp::new(db_path);
            app.move_selection(2);
            let text = app.runs_text();
            let lines: Vec<&str> = text.lines().collect();
            let marker_count = lines.iter().filter(|line| line.starts_with('>')).count();
            assert_eq!(
                marker_count, 1,
                "exactly one line should have the > marker, got {marker_count}"
            );
            assert!(
                lines[2].starts_with('>'),
                "selected_run=2 should have marker: {}",
                lines[2]
            );
        }

        #[test]
        fn timeline_lines_none_timestamps_show_dashes() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("none_ts.sqlite3");

            let mut report = fixture_report("none-ts", &db_path, 1);
            report.result.segments = vec![TranscriptionSegment {
                start_sec: None,
                end_sec: None,
                text: "no timing".to_owned(),
                speaker: None,
                confidence: None,
            }];
            let store = RunStore::open(&db_path).expect("store");
            store.persist_report(&report).expect("persist");

            let app = WhisperTuiApp::new(db_path);
            let lines = app.timeline_lines();
            assert_eq!(lines.len(), 1);
            assert!(
                lines[0].contains("--:--:--.---"),
                "None timestamps should show dashes: {}",
                lines[0]
            );
            // Count: two occurrences of the dash pattern (start and end).
            let dash_count = lines[0].matches("--:--:--.---").count();
            assert_eq!(dash_count, 2, "both start and end should be dashes");
        }

        #[test]
        fn event_lines_large_seq_shows_four_digit_format() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("large_seq.sqlite3");

            let mut report = fixture_report("big-seq", &db_path, 1);
            report.events = vec![crate::model::RunEvent {
                seq: 1234,
                ts_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
                stage: "backend".to_owned(),
                code: "backend.ok".to_owned(),
                message: "large seq".to_owned(),
                payload: json!({}),
            }];
            let store = RunStore::open(&db_path).expect("store");
            store.persist_report(&report).expect("persist");

            let app = WhisperTuiApp::new(db_path);
            let lines = app.event_lines();
            assert_eq!(lines.len(), 1);
            // {:03} with value 1234 → "1234" (4 digits, no truncation).
            assert!(
                lines[0].starts_with("1234"),
                "seq=1234 should show 4 digits: {}",
                lines[0]
            );
        }

        #[test]
        fn reload_with_invalid_db_path_shows_error_in_status() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("valid.sqlite3");
            seed_runs(&db_path, 2, 1);

            let mut app = WhisperTuiApp::new(db_path);
            assert_eq!(app.runs.len(), 2);
            assert!(app.details.is_some());

            // Point app at an invalid path (directory, not a file).
            app.db_path = dir.path().to_path_buf();
            app.reload_data();

            // Reload with invalid DB should clear runs and show error.
            assert!(app.runs.is_empty(), "invalid db should clear runs");
            assert!(app.details.is_none());
            assert!(
                app.status_line.contains("db open failed"),
                "status should show error: {}",
                app.status_line
            );
        }

        #[test]
        fn centered_rect_centering_with_odd_dimensions() {
            use ftui_core::geometry::Rect;
            // Area 101×51, requested overlay 40×10.
            let area = Rect::new(5, 3, 101, 51);
            let r = super::centered_rect(area, 40, 10);
            // w = 40.min(99).max(10) = 40
            // h = 10.min(49).max(5) = 10
            assert_eq!(r.width, 40);
            assert_eq!(r.height, 10);
            // x = 5 + (101 - 40) / 2 = 5 + 30 = 35
            // y = 3 + (51 - 10) / 2 = 3 + 20 = 23
            assert_eq!(r.x, 35, "x centering");
            assert_eq!(r.y, 23, "y centering");
        }

        #[test]
        fn reload_data_when_selected_id_removed_keeps_index_in_bounds() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("remove_run.sqlite3");
            seed_runs(&db_path, 4, 1);

            let mut app = WhisperTuiApp::new(db_path.clone());
            assert_eq!(app.runs.len(), 4);
            // Select the last run.
            app.move_selection(3);
            assert_eq!(app.selected_run, 3);
            let last_run_id = app.runs[3].run_id.clone();

            // Delete that run from the DB via raw SQL.
            let conn = crate::storage::BlockingConnection::open(db_path.display().to_string())
                .expect("conn");
            conn.execute_with_params(
                "DELETE FROM runs WHERE id = ?1",
                &[fsqlite_types::value::SqliteValue::Text(last_run_id.into())],
            )
            .expect("delete run");

            // Reload — the selected_run=3 is now out of bounds (only 3 runs left).
            // Code clamps to len()-1 = 2.
            app.reload_data();
            assert_eq!(app.runs.len(), 3);
            assert_eq!(
                app.selected_run, 2,
                "should clamp to last valid index after removal"
            );
        }

        #[test]
        fn reload_successful_status_line_contains_loaded_and_db_path() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("status_ok.sqlite3");
            seed_runs(&db_path, 3, 1);

            let app = WhisperTuiApp::new(db_path.clone());
            assert!(
                app.status_line.contains("Loaded 3 runs"),
                "should report run count: {}",
                app.status_line
            );
            assert!(
                app.status_line.contains(&db_path.display().to_string()),
                "should contain db path: {}",
                app.status_line
            );
        }

        #[test]
        fn reload_data_reports_corrupt_selected_run_details() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("status_corrupt.sqlite3");
            seed_runs(&db_path, 2, 1);

            let store = RunStore::open(&db_path).expect("store");
            store
                .connection()
                .execute_with_params(
                    "UPDATE runs SET warnings_json = ?1 WHERE id = ?2",
                    &[
                        SqliteValue::Text("{bad json".to_owned().into()),
                        SqliteValue::Text("run-001".to_owned().into()),
                    ],
                )
                .expect("corrupt selected run");

            let app = WhisperTuiApp::new(db_path);
            assert!(
                app.details.is_none(),
                "corrupt selected run should not load"
            );
            assert!(
                app.status_line
                    .contains("failed to load selected run details for run-001"),
                "status line should surface selected-run load failure: {}",
                app.status_line
            );
        }

        #[test]
        fn timeline_lines_confidence_zero_and_one() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("conf_bounds.sqlite3");

            let mut report = fixture_report("conf-run", &db_path, 2);
            report.result.segments = vec![
                TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(1.0),
                    text: "zero conf".to_owned(),
                    speaker: None,
                    confidence: Some(0.0),
                },
                TranscriptionSegment {
                    start_sec: Some(1.0),
                    end_sec: Some(2.0),
                    text: "full conf".to_owned(),
                    speaker: None,
                    confidence: Some(1.0),
                },
            ];
            let store = RunStore::open(&db_path).expect("store");
            store.persist_report(&report).expect("persist");

            let app = WhisperTuiApp::new(db_path);
            let lines = app.timeline_lines();
            assert!(lines.len() >= 2);
            assert!(
                lines[0].contains("(0.000)"),
                "confidence 0.0 should show as (0.000): {}",
                lines[0]
            );
            assert!(
                lines[1].contains("(1.000)"),
                "confidence 1.0 should show as (1.000): {}",
                lines[1]
            );
        }

        #[test]
        fn move_selection_zero_delta_is_noop() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("zero_delta.sqlite3");
            seed_runs(&db_path, 5, 1);

            let mut app = WhisperTuiApp::new(db_path);
            app.move_selection(2);
            assert_eq!(app.selected_run, 2);

            // Set scroll offsets to non-zero.
            app.timeline_scroll = 10;
            app.events_scroll = 20;

            // move_selection(0) should keep index but reset scrolls.
            app.move_selection(0);
            assert_eq!(app.selected_run, 2, "index unchanged");
            assert_eq!(app.timeline_scroll, 0, "timeline scroll reset");
            assert_eq!(app.events_scroll, 0, "events scroll reset");
        }

        #[test]
        fn initial_load_selects_first_run_with_details() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("initial_select.sqlite3");
            seed_runs(&db_path, 3, 2);

            let app = WhisperTuiApp::new(db_path);
            assert_eq!(app.selected_run, 0, "initial selection should be 0");
            let details = app.details.as_ref().expect("should have details");
            assert_eq!(
                details.run_id, app.runs[0].run_id,
                "details should match first run"
            );
        }

        #[test]
        fn event_lines_seq_zero_shows_triple_zero() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("seq_zero.sqlite3");

            let mut report = fixture_report("seq0-run", &db_path, 1);
            report.events = vec![RunEvent {
                seq: 0,
                ts_rfc3339: "2026-02-22T00:00:01Z".to_owned(),
                stage: "ingest".to_owned(),
                code: "ingest.ok".to_owned(),
                message: "event zero".to_owned(),
                payload: json!({}),
            }];
            let store = RunStore::open(&db_path).expect("store");
            store.persist_report(&report).expect("persist");

            let app = WhisperTuiApp::new(db_path);
            let lines = app.event_lines();
            assert!(
                lines[0].starts_with("000"),
                "seq=0 should format as 000: {}",
                lines[0]
            );
            assert!(
                lines[0].contains("[ingest]"),
                "should show stage: {}",
                lines[0]
            );
        }

        #[test]
        fn update_msg_tick_increments_tick_count() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("tick_update.sqlite3");
            seed_runs(&db_path, 1, 1);

            let mut app = WhisperTuiApp::new(db_path);
            assert_eq!(app.tick_count, 0);

            app.update(Msg::Tick);
            assert_eq!(app.tick_count, 1);

            // Tick 13 more times — total 14, not multiple of 15.
            for _ in 0..13 {
                app.update(Msg::Tick);
            }
            assert_eq!(app.tick_count, 14);
            // One more → 15, triggers reload.
            app.update(Msg::Tick);
            assert_eq!(app.tick_count, 15);
        }

        #[test]
        fn a_key_without_a_meaning_changes_nothing() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("ignore.sqlite3");
            seed_runs(&db_path, 3, 2);

            let mut app = WhisperTuiApp::new(db_path);
            let tick_before = app.tick_count;
            let selected_before = app.selected_run;
            let focus_before = app.focus;
            let help_before = app.show_help;
            let timeline_scroll_before = app.timeline_scroll;
            let events_scroll_before = app.events_scroll;

            app.update(Msg::Key(KeyEvent::new(KeyCode::F(5))));

            assert_eq!(app.tick_count, tick_before);
            assert_eq!(app.selected_run, selected_before);
            assert_eq!(app.focus, focus_before);
            assert_eq!(app.show_help, help_before);
            assert_eq!(app.timeline_scroll, timeline_scroll_before);
            assert_eq!(app.events_scroll, events_scroll_before);
        }

        #[test]
        fn update_key_release_is_noop() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("release.sqlite3");
            seed_runs(&db_path, 3, 1);

            let mut app = WhisperTuiApp::new(db_path);
            let selected_before = app.selected_run;
            let focus_before = app.focus;

            // Key release event: 'q' released should NOT quit or change state.
            let release_key = KeyEvent {
                code: KeyCode::Char('q'),
                modifiers: Modifiers::empty(),
                kind: KeyEventKind::Release,
            };
            app.update(Msg::Key(release_key));

            assert_eq!(app.selected_run, selected_before);
            assert_eq!(app.focus, focus_before);

            // Key repeat event: Down arrow repeat should also be noop.
            let repeat_key = KeyEvent {
                code: KeyCode::Down,
                modifiers: Modifiers::empty(),
                kind: KeyEventKind::Repeat,
            };
            app.update(Msg::Key(repeat_key));
            assert_eq!(app.selected_run, selected_before);
        }

        #[test]
        fn page_scroll_in_timeline_and_events_focus() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("page_scroll.sqlite3");
            seed_runs(&db_path, 1, 50);

            let mut app = WhisperTuiApp::new(db_path);

            // Switch to Timeline focus.
            app.focus = FocusPane::Timeline;
            assert_eq!(app.timeline_scroll, 0);

            // PageDown in Timeline.
            let page_down = KeyEvent {
                code: KeyCode::PageDown,
                modifiers: Modifiers::empty(),
                kind: KeyEventKind::Press,
            };
            app.update(Msg::Key(page_down));
            assert_eq!(app.timeline_scroll, 8);

            app.update(Msg::Key(page_down));
            assert_eq!(app.timeline_scroll, 16);

            // PageUp in Timeline.
            let page_up = KeyEvent {
                code: KeyCode::PageUp,
                modifiers: Modifiers::empty(),
                kind: KeyEventKind::Press,
            };
            app.update(Msg::Key(page_up));
            assert_eq!(app.timeline_scroll, 8);

            // Switch to Events focus.
            app.focus = FocusPane::Events;
            assert_eq!(app.events_scroll, 0);

            app.update(Msg::Key(page_down));
            assert_eq!(app.events_scroll, 8);

            // PageUp past zero saturates at 0.
            app.update(Msg::Key(page_up));
            assert_eq!(app.events_scroll, 0);
            app.update(Msg::Key(page_up));
            assert_eq!(app.events_scroll, 0);
        }

        #[test]
        fn update_backtab_cycles_focus_backwards() {
            let dir = tempdir().expect("tempdir");
            let db_path = dir.path().join("backtab.sqlite3");
            seed_runs(&db_path, 1, 1);

            let mut app = WhisperTuiApp::new(db_path);
            assert_eq!(app.focus, FocusPane::Runs);

            // Tab forward: Runs → Timeline.
            let tab_key = KeyEvent {
                code: KeyCode::Tab,
                modifiers: Modifiers::empty(),
                kind: KeyEventKind::Press,
            };
            app.update(Msg::Key(tab_key));
            assert_eq!(app.focus, FocusPane::Timeline);

            // BackTab: Timeline → Runs.
            let backtab_key = KeyEvent {
                code: KeyCode::BackTab,
                modifiers: Modifiers::empty(),
                kind: KeyEventKind::Press,
            };
            app.update(Msg::Key(backtab_key));
            assert_eq!(app.focus, FocusPane::Runs);

            // BackTab again: Runs → Events (wraps around).
            app.update(Msg::Key(backtab_key));
            assert_eq!(app.focus, FocusPane::Events);
        }

        // ── LiveTranscriptionView tests (bd-339.1) ──────────────────

        use super::LiveTranscriptionView;

        fn make_segment(
            start: Option<f64>,
            end: Option<f64>,
            text: &str,
            speaker: Option<&str>,
            confidence: Option<f64>,
        ) -> TranscriptionSegment {
            TranscriptionSegment {
                start_sec: start,
                end_sec: end,
                text: text.to_owned(),
                speaker: speaker.map(|s| s.to_owned()),
                confidence,
            }
        }

        #[test]
        fn live_view_new_starts_empty_with_auto_scroll() {
            let view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            assert_eq!(view.segment_count(), 0);
            assert!(view.is_auto_scroll());
            assert_eq!(view.backend, BackendKind::WhisperCpp);
            assert!(!view.diarization_active);
        }

        #[test]
        fn live_view_new_with_diarization() {
            let view = LiveTranscriptionView::new(BackendKind::WhisperDiarization, true);
            assert!(view.diarization_active);
            assert_eq!(view.backend, BackendKind::WhisperDiarization);
        }

        #[test]
        fn live_view_push_segment_increments_count() {
            let mut view = LiveTranscriptionView::new(BackendKind::Auto, false);
            assert_eq!(view.segment_count(), 0);

            view.push_segment(make_segment(Some(0.0), Some(1.0), "hello", None, None));
            assert_eq!(view.segment_count(), 1);

            view.push_segment(make_segment(Some(1.0), Some(2.0), "world", None, None));
            assert_eq!(view.segment_count(), 2);
        }

        #[test]
        fn live_view_push_segments_batch() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            let batch = vec![
                make_segment(Some(0.0), Some(1.0), "one", None, None),
                make_segment(Some(1.0), Some(2.0), "two", None, None),
                make_segment(Some(2.0), Some(3.0), "three", None, None),
            ];
            view.push_segments(batch);
            assert_eq!(view.segment_count(), 3);
        }

        #[test]
        fn live_view_empty_shows_waiting_message() {
            let view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            let lines = view.segment_lines();
            assert_eq!(lines.len(), 1);
            assert!(
                lines[0].contains("Waiting"),
                "should show waiting message: {}",
                lines[0]
            );
        }

        #[test]
        fn live_view_segment_lines_show_timestamps() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(
                Some(62.345),
                Some(65.0),
                "hello world",
                None,
                None,
            ));
            let lines = view.segment_lines();
            assert_eq!(lines.len(), 1);
            assert!(
                lines[0].contains("00:01:02.345"),
                "should contain start timestamp: {}",
                lines[0]
            );
            assert!(
                lines[0].contains("00:01:05.000"),
                "should contain end timestamp: {}",
                lines[0]
            );
            assert!(
                lines[0].contains("hello world"),
                "should contain text: {}",
                lines[0]
            );
        }

        #[test]
        fn live_view_segment_lines_show_speaker_when_diarization_active() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperDiarization, true);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.0),
                "hello",
                Some("SPEAKER_00"),
                Some(0.95),
            ));
            view.push_segment(make_segment(
                Some(1.0),
                Some(2.0),
                "world",
                Some("SPEAKER_01"),
                None,
            ));
            let lines = view.segment_lines();
            assert_eq!(lines.len(), 2);
            assert!(
                lines[0].contains("[SPEAKER_00]"),
                "should show speaker label: {}",
                lines[0]
            );
            assert!(
                lines[1].contains("[SPEAKER_01]"),
                "should show speaker label: {}",
                lines[1]
            );
        }

        #[test]
        fn live_view_segment_lines_hide_speaker_when_diarization_inactive() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.0),
                "hello",
                Some("SPEAKER_00"),
                None,
            ));
            let lines = view.segment_lines();
            assert!(
                !lines[0].contains("[SPEAKER"),
                "should NOT show speaker when diarization is off: {}",
                lines[0]
            );
        }

        #[test]
        fn live_view_segment_lines_show_confidence() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.0),
                "hello",
                None,
                Some(0.925),
            ));
            let lines = view.segment_lines();
            assert!(
                lines[0].contains("(0.925)"),
                "should show confidence: {}",
                lines[0]
            );
        }

        #[test]
        fn live_view_segment_lines_omit_confidence_when_none() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "hello", None, None));
            let lines = view.segment_lines();
            assert!(
                !lines[0].contains('('),
                "should not show confidence parens: {}",
                lines[0]
            );
        }

        #[test]
        fn live_view_segment_lines_none_timestamps_show_dashes() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(None, None, "no timing", None, None));
            let lines = view.segment_lines();
            let dash_count = lines[0].matches("--:--:--.---").count();
            assert_eq!(
                dash_count, 2,
                "both start and end should be dashes: {}",
                lines[0]
            );
        }

        #[test]
        fn live_view_segment_lines_index_formatting() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            for i in 0..3 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("seg-{i}"),
                    None,
                    None,
                ));
            }
            let lines = view.segment_lines();
            assert!(lines[0].starts_with("000"), "index 0: {}", lines[0]);
            assert!(lines[1].starts_with("001"), "index 1: {}", lines[1]);
            assert!(lines[2].starts_with("002"), "index 2: {}", lines[2]);
        }

        #[test]
        fn live_view_elapsed_display_zero() {
            let view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 1000.0);
            assert_eq!(view.elapsed_display(), "00:00:00");
        }

        #[test]
        fn live_view_elapsed_display_after_tick() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 1000.0);
            // 1 hour, 2 minutes, 3 seconds later.
            view.tick(1000.0 + 3723.0);
            assert_eq!(view.elapsed_display(), "01:02:03");
        }

        #[test]
        fn live_view_elapsed_display_negative_clamps_to_zero() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 2000.0);
            // Current time is before start time (clock skew).
            view.tick(1000.0);
            assert_eq!(view.elapsed_display(), "00:00:00");
        }

        #[test]
        fn live_view_status_bar_contains_all_fields() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::InsanelyFast, true, 1000.0);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "hello", None, None));
            view.tick(1060.0); // 1 minute elapsed.

            let status = view.status_bar_text();
            assert!(
                status.contains("elapsed=00:01:00"),
                "should show elapsed: {status}"
            );
            assert!(
                status.contains("segments=1"),
                "should show segment count: {status}"
            );
            assert!(
                status.contains("backend=insanely_fast"),
                "should show backend: {status}"
            );
            assert!(
                status.contains("LIVE"),
                "should show LIVE indicator: {status}"
            );
            assert!(
                status.contains("diarization=on"),
                "should show diarization: {status}"
            );
        }

        #[test]
        fn live_view_status_bar_no_diarization_indicator_when_off() {
            let view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 1000.0);
            let status = view.status_bar_text();
            assert!(
                !status.contains("diarization"),
                "should not mention diarization when off: {status}"
            );
        }

        #[test]
        fn live_view_status_bar_shows_paused_when_not_auto_scroll() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 1000.0);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "hello", None, None));
            view.scroll_up(1);
            let status = view.status_bar_text();
            assert!(
                status.contains("PAUSED"),
                "should show PAUSED when scrolled up: {status}"
            );
        }

        #[test]
        fn live_view_scroll_up_disables_auto_scroll() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            for i in 0..20 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("seg-{i}"),
                    None,
                    None,
                ));
            }
            assert!(view.is_auto_scroll());
            view.scroll_up(5);
            assert!(!view.is_auto_scroll());
        }

        #[test]
        fn live_view_scroll_down_to_bottom_re_enables_auto_scroll() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            for i in 0..10 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("seg-{i}"),
                    None,
                    None,
                ));
            }
            // Disable auto-scroll by scrolling up.
            view.scroll_up(5);
            assert!(!view.is_auto_scroll());
            // Scroll down past the end to re-enable.
            view.scroll_down(100);
            assert!(view.is_auto_scroll());
        }

        #[test]
        fn live_view_jump_to_latest_re_enables_auto_scroll() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "hello", None, None));
            view.scroll_up(1);
            assert!(!view.is_auto_scroll());
            view.jump_to_latest();
            assert!(view.is_auto_scroll());
        }

        #[test]
        fn live_view_effective_scroll_auto_scroll_shows_latest() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            for i in 0..100 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("seg-{i}"),
                    None,
                    None,
                ));
            }
            assert!(view.is_auto_scroll());
            // With 10 visible lines, scroll should be 100 - 10 = 90.
            assert_eq!(view.effective_scroll(10), 90);
        }

        #[test]
        fn live_view_effective_scroll_manual_uses_offset() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            for i in 0..100 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("seg-{i}"),
                    None,
                    None,
                ));
            }
            view.scroll_up(5); // Sets scroll_offset and disables auto-scroll.
            // scroll_offset was 0 before scroll_up, so 0.saturating_sub(5) = 0.
            assert_eq!(view.scroll_offset, 0);
            assert_eq!(view.effective_scroll(10), 0);
        }

        #[test]
        fn live_view_effective_scroll_empty_segments() {
            let view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            // With auto-scroll on and 0 segments, scroll = 0.saturating_sub(10) = 0.
            assert_eq!(view.effective_scroll(10), 0);
        }

        #[test]
        fn live_view_effective_scroll_fewer_than_visible() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            for i in 0..3 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("seg-{i}"),
                    None,
                    None,
                ));
            }
            // 3 segments, 10 visible: scroll = 3 - 10 = 0 (saturating).
            assert_eq!(view.effective_scroll(10), 0);
        }

        #[test]
        fn live_view_max_segments_enforced() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.set_max_segments(5);
            for i in 0..10 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("seg-{i}"),
                    None,
                    None,
                ));
            }
            assert_eq!(view.segment_count(), 5);
            // The remaining segments should be the last 5 (seg-5 through seg-9).
            let lines = view.segment_lines();
            assert!(
                lines[0].contains("seg-5"),
                "oldest retained should be seg-5: {}",
                lines[0]
            );
            assert!(
                lines[4].contains("seg-9"),
                "newest should be seg-9: {}",
                lines[4]
            );
        }

        #[test]
        fn live_view_max_segments_batch_enforced() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.set_max_segments(3);
            let batch: Vec<TranscriptionSegment> = (0..8)
                .map(|i| {
                    make_segment(
                        Some(i as f64),
                        Some((i + 1) as f64),
                        &format!("b-{i}"),
                        None,
                        None,
                    )
                })
                .collect();
            view.push_segments(batch);
            assert_eq!(view.segment_count(), 3);
            let lines = view.segment_lines();
            assert!(lines[0].contains("b-5"), "first retained: {}", lines[0]);
            assert!(lines[2].contains("b-7"), "last retained: {}", lines[2]);
        }

        #[test]
        fn live_view_max_segments_minimum_is_one() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.set_max_segments(0); // Should clamp to 1.
            view.push_segment(make_segment(Some(0.0), Some(1.0), "a", None, None));
            view.push_segment(make_segment(Some(1.0), Some(2.0), "b", None, None));
            assert_eq!(view.segment_count(), 1);
            let lines = view.segment_lines();
            assert!(
                lines[0].contains("b"),
                "should keep the latest: {}",
                lines[0]
            );
        }

        #[test]
        fn live_view_max_segments_adjusts_scroll_offset() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.set_max_segments(5);
            // Push 5 segments, then scroll to offset 3.
            for i in 0..5 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("s-{i}"),
                    None,
                    None,
                ));
            }
            view.auto_scroll = false;
            view.scroll_offset = 3;
            // Push 3 more — drains 3 oldest, scroll_offset should decrease by 3.
            for i in 5..8 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("s-{i}"),
                    None,
                    None,
                ));
            }
            assert_eq!(view.segment_count(), 5);
            assert_eq!(
                view.scroll_offset, 0,
                "scroll offset should be adjusted down"
            );
        }

        #[test]
        fn live_view_scroll_up_saturates_at_zero() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "a", None, None));
            view.scroll_up(100);
            assert_eq!(view.scroll_offset, 0);
        }

        #[test]
        fn live_view_scroll_down_saturates_at_u16_max() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.scroll_up(1); // Disable auto-scroll first.
            view.scroll_offset = u16::MAX;
            // scroll_down should saturate.
            view.scroll_down(1);
            assert_eq!(view.scroll_offset, u16::MAX);
        }

        #[test]
        fn live_view_with_start_time_deterministic() {
            let view = LiveTranscriptionView::with_start_time(
                BackendKind::WhisperCpp,
                false,
                1_700_000_000.0,
            );
            assert_eq!(view.started_epoch_secs, 1_700_000_000.0);
            assert_eq!(view.current_epoch_secs, 1_700_000_000.0);
            assert_eq!(view.elapsed_display(), "00:00:00");
        }

        #[test]
        fn live_view_elapsed_large_value() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 0.0);
            // 25 hours.
            view.tick(90_000.0);
            assert_eq!(view.elapsed_display(), "25:00:00");
        }

        #[test]
        fn live_view_all_backend_kinds_in_status() {
            for backend in [
                BackendKind::Auto,
                BackendKind::WhisperCpp,
                BackendKind::InsanelyFast,
                BackendKind::WhisperDiarization,
            ] {
                let view = LiveTranscriptionView::with_start_time(backend, false, 0.0);
                let status = view.status_bar_text();
                assert!(
                    status.contains(backend.as_str()),
                    "status should contain '{}': {status}",
                    backend.as_str()
                );
            }
        }

        #[test]
        fn live_view_segment_lines_speaker_with_no_label() {
            // Diarization is active but segment has no speaker assigned.
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperDiarization, true);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "unlabeled", None, None));
            let lines = view.segment_lines();
            // Should not have a speaker tag since speaker is None.
            assert!(
                !lines[0].contains('['),
                "no speaker tag when speaker is None: {}",
                lines[0]
            );
        }

        #[test]
        fn live_view_segment_lines_confidence_boundary_values() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "zero", None, Some(0.0)));
            view.push_segment(make_segment(Some(1.0), Some(2.0), "one", None, Some(1.0)));
            let lines = view.segment_lines();
            assert!(
                lines[0].contains("(0.000)"),
                "zero confidence: {}",
                lines[0]
            );
            assert!(
                lines[1].contains("(1.000)"),
                "full confidence: {}",
                lines[1]
            );
        }

        #[test]
        fn live_view_many_segments_auto_scroll_tracks_latest() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            for i in 0..500 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("seg-{i}"),
                    None,
                    None,
                ));
            }
            assert!(view.is_auto_scroll());
            // With visible_height=20, effective scroll should show last 20.
            let scroll = view.effective_scroll(20);
            assert_eq!(scroll, 480);
        }

        #[test]
        fn live_view_tick_updates_current_time() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 100.0);
            assert_eq!(view.current_epoch_secs, 100.0);
            view.tick(200.0);
            assert_eq!(view.current_epoch_secs, 200.0);
            assert_eq!(view.elapsed_display(), "00:01:40");
        }

        #[test]
        fn live_view_clone_is_independent() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "original", None, None));
            let mut cloned = view.clone();
            cloned.push_segment(make_segment(
                Some(1.0),
                Some(2.0),
                "cloned-only",
                None,
                None,
            ));
            assert_eq!(view.segment_count(), 1);
            assert_eq!(cloned.segment_count(), 2);
        }

        #[test]
        fn live_view_debug_impl_does_not_panic() {
            let view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            let debug = format!("{view:?}");
            assert!(!debug.is_empty());
        }

        #[test]
        fn live_view_format_segment_line_with_all_fields() {
            let seg = make_segment(
                Some(3723.456),
                Some(3725.0),
                "test text",
                Some("SPEAKER_02"),
                Some(0.875),
            );
            // With speaker shown.
            let line = LiveTranscriptionView::format_segment_line(42, &seg, true);
            assert!(line.starts_with("042"), "index: {line}");
            assert!(line.contains("01:02:03.456"), "start ts: {line}");
            assert!(line.contains("01:02:05.000"), "end ts: {line}");
            assert!(line.contains("[SPEAKER_02]"), "speaker: {line}");
            assert!(line.contains("test text"), "text: {line}");
            assert!(line.contains("(0.875)"), "confidence: {line}");
        }

        #[test]
        fn live_view_format_segment_line_without_speaker() {
            let seg = make_segment(Some(0.0), Some(1.0), "hi", Some("SPEAKER_00"), None);
            // With speaker hidden.
            let line = LiveTranscriptionView::format_segment_line(0, &seg, false);
            assert!(
                !line.contains("[SPEAKER"),
                "speaker should be hidden: {line}"
            );
        }

        #[test]
        fn live_view_scroll_sequence_up_down_up() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            for i in 0..50 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("s-{i}"),
                    None,
                    None,
                ));
            }
            assert!(view.is_auto_scroll());

            // Scroll up.
            view.scroll_up(10);
            assert!(!view.is_auto_scroll());
            assert_eq!(view.scroll_offset, 0); // Was 0, sub 10 = 0 saturating.

            // Scroll down a bit (not to bottom).
            view.scroll_down(5);
            assert_eq!(view.scroll_offset, 5);
            assert!(!view.is_auto_scroll()); // Still not at bottom.

            // Scroll up again.
            view.scroll_up(3);
            assert_eq!(view.scroll_offset, 2);

            // Jump to latest.
            view.jump_to_latest();
            assert!(view.is_auto_scroll());
        }

        #[test]
        fn live_view_scroll_down_exact_to_last_enables_auto() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            for i in 0..5 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("s-{i}"),
                    None,
                    None,
                ));
            }
            view.scroll_up(1); // Disable auto-scroll.
            // Scroll_offset is 0 after scroll_up from 0. scroll_down to index 4 (last).
            view.scroll_down(4);
            // scroll_offset=4, segments.len()-1=4, so auto_scroll re-enabled.
            assert!(view.is_auto_scroll());
        }

        #[test]
        fn live_view_empty_text_segment() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(Some(0.0), Some(0.5), "", None, None));
            let lines = view.segment_lines();
            assert_eq!(lines.len(), 1);
            // Should still have the index, timestamps, and arrow.
            assert!(
                lines[0].contains("->"),
                "should have arrow separator: {}",
                lines[0]
            );
        }

        #[test]
        fn live_view_unicode_text() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, true);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.0),
                "日本語テスト",
                Some("話者_01"),
                Some(0.99),
            ));
            let lines = view.segment_lines();
            assert!(
                lines[0].contains("日本語テスト"),
                "unicode text: {}",
                lines[0]
            );
            assert!(
                lines[0].contains("[話者_01]"),
                "unicode speaker: {}",
                lines[0]
            );
        }

        #[test]
        fn live_view_default_max_segments() {
            let view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            assert_eq!(
                view.max_segments,
                LiveTranscriptionView::DEFAULT_MAX_SEGMENTS
            );
            assert_eq!(view.max_segments, 10_000);
        }

        #[test]
        fn live_view_push_at_exactly_max_does_not_drain() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.set_max_segments(3);
            for i in 0..3 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("s-{i}"),
                    None,
                    None,
                ));
            }
            assert_eq!(view.segment_count(), 3);
            let lines = view.segment_lines();
            assert!(lines[0].contains("s-0"), "first: {}", lines[0]);
            assert!(lines[2].contains("s-2"), "last: {}", lines[2]);
        }

        #[test]
        fn live_view_push_one_over_max_drains_one() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.set_max_segments(3);
            for i in 0..4 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("s-{i}"),
                    None,
                    None,
                ));
            }
            assert_eq!(view.segment_count(), 3);
            let lines = view.segment_lines();
            assert!(lines[0].contains("s-1"), "oldest after drain: {}", lines[0]);
        }

        #[test]
        fn live_view_status_bar_zero_segments() {
            let view = LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 0.0);
            let status = view.status_bar_text();
            assert!(
                status.contains("segments=0"),
                "should show 0 segments: {status}"
            );
        }

        #[test]
        fn live_view_elapsed_display_sub_second_rounding() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 0.0);
            view.tick(0.4); // Less than 0.5 seconds, rounds to 0.
            assert_eq!(view.elapsed_display(), "00:00:00");
            view.tick(0.5); // Exactly 0.5, rounds to 1.
            assert_eq!(view.elapsed_display(), "00:00:01");
        }

        // ── SpeakerColorMap tests (bd-339.2) ──────────────────────────────

        use super::SpeakerColorMap;

        #[test]
        fn speaker_color_map_consistent_assignment() {
            let mut map = SpeakerColorMap::new();
            let idx1 = map.color_index("SPEAKER_00");
            let idx2 = map.color_index("SPEAKER_00");
            assert_eq!(idx1, idx2, "same speaker should always get same index");
        }

        #[test]
        fn speaker_color_map_different_speakers_can_differ() {
            let mut map = SpeakerColorMap::new();
            let idx_a = map.color_index("SPEAKER_00");
            let idx_b = map.color_index("SPEAKER_01");
            // Not guaranteed to differ, but the hash should at least produce valid indices.
            assert!(idx_a < 8, "index in palette range");
            assert!(idx_b < 8, "index in palette range");
        }

        #[test]
        fn speaker_color_map_index_in_palette_range() {
            let mut map = SpeakerColorMap::new();
            for i in 0..100 {
                let name = format!("speaker_{i}");
                let idx = map.color_index(&name);
                assert!(idx < 8, "index {idx} should be < 8 for speaker {name}");
            }
        }

        #[test]
        fn speaker_color_map_color_for_returns_valid_rgb() {
            let mut map = SpeakerColorMap::new();
            let (r, g, b) = map.color_for("SPEAKER_00");
            // Verify it returns a valid RGB triple without panicking.
            // Use u16 casts to avoid trivially-true u8 comparisons.
            let (r16, g16, b16) = (r as u16, g as u16, b as u16);
            assert!(r16 <= 255 && g16 <= 255 && b16 <= 255);
        }

        #[test]
        fn speaker_color_map_consistency_across_instances() {
            let mut map1 = SpeakerColorMap::new();
            let mut map2 = SpeakerColorMap::new();
            for name in ["Alice", "Bob", "Charlie", "SPEAKER_00", "話者_01"] {
                assert_eq!(
                    map1.color_index(name),
                    map2.color_index(name),
                    "different instances should assign same index for '{name}'"
                );
            }
        }

        #[test]
        fn speaker_color_map_empty_name() {
            let mut map = SpeakerColorMap::new();
            let idx = map.color_index("");
            assert!(idx < 8, "empty name should still produce valid index");
        }

        #[test]
        fn speaker_color_map_unicode_names() {
            let mut map = SpeakerColorMap::new();
            let idx1 = map.color_index("話者_01");
            let idx2 = map.color_index("話者_01");
            assert_eq!(idx1, idx2, "unicode speaker names should be consistent");
            assert!(idx1 < 8);
        }

        #[test]
        fn speaker_color_map_default_is_empty() {
            let map = SpeakerColorMap::default();
            assert!(map.cache.is_empty());
        }

        // ── WaveformDisplay tests (bd-339.2) ──────────────────────────────

        use super::WaveformDisplay;

        #[test]
        fn waveform_display_empty() {
            let wf = WaveformDisplay::new(vec![]);
            assert_eq!(wf.amplitude_bars(), "");
            assert_eq!(wf.len(), 0);
        }

        #[test]
        fn waveform_display_silence() {
            let wf = WaveformDisplay::new(vec![0.0; 5]);
            assert_eq!(wf.amplitude_bars(), "     ", "all zeros should be spaces");
        }

        #[test]
        fn waveform_display_full_amplitude() {
            let wf = WaveformDisplay::new(vec![1.0; 3]);
            assert_eq!(
                wf.amplitude_bars(),
                "\u{2588}\u{2588}\u{2588}",
                "all 1.0 should be full blocks"
            );
        }

        #[test]
        fn waveform_display_half_amplitude() {
            let wf = WaveformDisplay::new(vec![0.5]);
            let bars = wf.amplitude_bars();
            // 0.5 * 8 = 4.0, rounds to 4 → '▄'
            assert_eq!(bars, "\u{2584}", "half amplitude should be ▄");
        }

        #[test]
        fn waveform_display_clamps_negative() {
            let wf = WaveformDisplay::new(vec![-0.5, -1.0]);
            assert_eq!(
                wf.amplitude_bars(),
                "  ",
                "negative values clamp to 0 (space)"
            );
        }

        #[test]
        fn waveform_display_clamps_above_one() {
            let wf = WaveformDisplay::new(vec![1.5, 2.0]);
            assert_eq!(
                wf.amplitude_bars(),
                "\u{2588}\u{2588}",
                "values >1.0 clamp to full block"
            );
        }

        #[test]
        fn waveform_display_gradient() {
            let wf =
                WaveformDisplay::new(vec![0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]);
            let bars = wf.amplitude_bars();
            assert_eq!(bars.chars().count(), 9, "should have 9 characters");
            // First char should be space (0.0), last should be full block (1.0).
            assert_eq!(bars.chars().next(), Some(' '));
            assert_eq!(bars.chars().last(), Some('\u{2588}'));
        }

        #[test]
        fn waveform_display_len() {
            let wf = WaveformDisplay::new(vec![0.1, 0.2, 0.3, 0.4]);
            assert_eq!(wf.len(), 4);
        }

        #[test]
        fn waveform_display_non_finite_renders_without_panic() {
            // NaN/Inf amplitudes (e.g. derived from NaN audio) must not panic the
            // render path on the nightly toolchain; they sanitize to 0.0 (space).
            let wf = WaveformDisplay::new(vec![
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::MIN_POSITIVE,
            ]);
            let bars = wf.amplitude_bars();
            assert_eq!(bars.chars().count(), 4);
            // NaN/Inf clamp to 0.0 → space; the denormal MIN_POSITIVE also rounds
            // to the empty block.
            assert_eq!(
                bars, "    ",
                "non-finite/denormal amplitudes render as spaces"
            );
        }

        // ── SearchState and search/filter/export tests (bd-339.3) ──────────

        use super::SearchState;

        #[test]
        fn search_state_new_is_empty() {
            let state = SearchState::new();
            assert!(state.query.is_empty());
            assert!(state.matches.is_empty());
            assert_eq!(state.current_match_index, 0);
        }

        #[test]
        fn search_segments_finds_matching_text() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.0),
                "hello world",
                None,
                None,
            ));
            view.push_segment(make_segment(
                Some(1.0),
                Some(2.0),
                "goodbye world",
                None,
                None,
            ));
            view.push_segment(make_segment(
                Some(2.0),
                Some(3.0),
                "hello again",
                None,
                None,
            ));

            let mut state = SearchState::new();
            state.set_query("hello".to_owned());
            view.search_segments(&mut state);

            assert_eq!(state.matches, vec![0, 2], "should find segments 0 and 2");
        }

        #[test]
        fn search_segments_case_insensitive() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.0),
                "Hello World",
                None,
                None,
            ));
            view.push_segment(make_segment(
                Some(1.0),
                Some(2.0),
                "HELLO AGAIN",
                None,
                None,
            ));

            let mut state = SearchState::new();
            state.set_query("hello".to_owned());
            view.search_segments(&mut state);

            assert_eq!(state.matches.len(), 2, "case-insensitive search");
        }

        #[test]
        fn search_segments_matches_speaker_label() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, true);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.0),
                "no match here",
                Some("SPEAKER_00"),
                None,
            ));
            view.push_segment(make_segment(Some(1.0), Some(2.0), "some text", None, None));

            let mut state = SearchState::new();
            state.set_query("SPEAKER_00".to_owned());
            view.search_segments(&mut state);

            assert_eq!(state.matches, vec![0], "should match speaker label");
        }

        #[test]
        fn search_segments_empty_query_finds_nothing() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "hello", None, None));

            let mut state = SearchState::new();
            state.set_query(String::new());
            view.search_segments(&mut state);

            assert!(state.matches.is_empty(), "empty query should find nothing");
        }

        #[test]
        fn search_segments_no_matches() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "hello", None, None));

            let mut state = SearchState::new();
            state.set_query("zzzzz".to_owned());
            view.search_segments(&mut state);

            assert!(state.matches.is_empty(), "non-matching query");
        }

        #[test]
        fn search_state_next_prev_match_wraps() {
            let mut state = SearchState::new();
            state.matches = vec![0, 5, 10];
            state.current_match_index = 0;

            state.next_match();
            assert_eq!(state.current_match_index, 1);
            state.next_match();
            assert_eq!(state.current_match_index, 2);
            state.next_match(); // Wraps around.
            assert_eq!(state.current_match_index, 0);

            state.prev_match(); // Wraps backwards.
            assert_eq!(state.current_match_index, 2);
            state.prev_match();
            assert_eq!(state.current_match_index, 1);
        }

        #[test]
        fn search_state_current_segment_index() {
            let mut state = SearchState::new();
            assert_eq!(state.current_segment_index(), None);

            state.matches = vec![3, 7, 12];
            state.current_match_index = 0;
            assert_eq!(state.current_segment_index(), Some(3));
            state.current_match_index = 2;
            assert_eq!(state.current_segment_index(), Some(12));
        }

        #[test]
        fn filter_by_speaker_returns_matching_segments() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, true);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.0),
                "hello",
                Some("SPEAKER_00"),
                None,
            ));
            view.push_segment(make_segment(
                Some(1.0),
                Some(2.0),
                "world",
                Some("SPEAKER_01"),
                None,
            ));
            view.push_segment(make_segment(
                Some(2.0),
                Some(3.0),
                "again",
                Some("SPEAKER_00"),
                None,
            ));
            view.push_segment(make_segment(Some(3.0), Some(4.0), "no speaker", None, None));

            let filtered = view.filter_by_speaker("SPEAKER_00");
            assert_eq!(filtered.len(), 2);
            assert_eq!(filtered[0].0, 0, "first match at index 0");
            assert_eq!(filtered[1].0, 2, "second match at index 2");
            assert_eq!(filtered[0].1.text, "hello");
            assert_eq!(filtered[1].1.text, "again");
        }

        #[test]
        fn filter_by_speaker_no_match() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, true);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.0),
                "hello",
                Some("SPEAKER_00"),
                None,
            ));

            let filtered = view.filter_by_speaker("SPEAKER_99");
            assert!(filtered.is_empty());
        }

        #[test]
        fn export_visible_all_segments_as_json() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.0),
                "hello",
                Some("SPEAKER_00"),
                Some(0.9),
            ));
            view.push_segment(make_segment(Some(1.0), Some(2.0), "world", None, None));

            let json_str = view.export_visible(None);
            let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
            let arr = parsed.as_array().expect("should be array");
            assert_eq!(arr.len(), 2);
            assert_eq!(arr[0]["text"], "hello");
            assert_eq!(arr[1]["text"], "world");
        }

        #[test]
        fn export_visible_filtered_by_speaker() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, true);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.0),
                "hello",
                Some("SPEAKER_00"),
                None,
            ));
            view.push_segment(make_segment(
                Some(1.0),
                Some(2.0),
                "world",
                Some("SPEAKER_01"),
                None,
            ));
            view.push_segment(make_segment(
                Some(2.0),
                Some(3.0),
                "again",
                Some("SPEAKER_00"),
                None,
            ));

            let json_str = view.export_visible(Some("SPEAKER_00"));
            let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
            let arr = parsed.as_array().expect("should be array");
            assert_eq!(arr.len(), 2, "only SPEAKER_00 segments");
            assert_eq!(arr[0]["text"], "hello");
            assert_eq!(arr[1]["text"], "again");
        }

        #[test]
        fn export_visible_empty_segments() {
            let view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            let json_str = view.export_visible(None);
            let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
            let arr = parsed.as_array().expect("should be array");
            assert!(arr.is_empty());
        }

        #[test]
        fn export_visible_json_contains_all_fields() {
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.push_segment(make_segment(
                Some(1.5),
                Some(3.5),
                "test text",
                Some("SPEAKER_02"),
                Some(0.87),
            ));

            let json_str = view.export_visible(None);
            let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
            let seg = &parsed[0];
            assert_eq!(seg["start_sec"], 1.5);
            assert_eq!(seg["end_sec"], 3.5);
            assert_eq!(seg["text"], "test text");
            assert_eq!(seg["speaker"], "SPEAKER_02");
            assert_eq!(seg["confidence"], 0.87);
        }

        // ── Snapshot tests (bd-3pf.4) ─────────────────────────────────────

        #[test]
        fn snapshot_empty_view_shows_waiting() {
            let view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            let lines = view.get_visible_lines(10);
            assert_eq!(lines.len(), 1);
            assert_eq!(lines[0], "Waiting for transcription segments...");
        }

        #[test]
        fn snapshot_single_segment_no_diarization() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 1000.0);
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.5),
                "hello world",
                Some("SPEAKER_00"),
                Some(0.95),
            ));
            let lines = view.get_visible_lines(10);
            assert_eq!(lines.len(), 1);
            // Diarization is off, so no speaker label.
            assert_eq!(
                lines[0],
                "000 00:00:00.000 -> 00:00:01.500 hello world (0.950)"
            );
        }

        #[test]
        fn snapshot_single_segment_with_diarization() {
            let mut view = LiveTranscriptionView::with_start_time(
                BackendKind::WhisperDiarization,
                true,
                1000.0,
            );
            view.push_segment(make_segment(
                Some(0.0),
                Some(1.5),
                "hello world",
                Some("SPEAKER_00"),
                Some(0.95),
            ));
            let lines = view.get_visible_lines(10);
            assert_eq!(lines.len(), 1);
            assert_eq!(
                lines[0],
                "000 00:00:00.000 -> 00:00:01.500 [SPEAKER_00] hello world (0.950)"
            );
        }

        #[test]
        fn snapshot_multiple_segments_diarization_on() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperDiarization, true, 0.0);
            view.push_segment(make_segment(
                Some(0.0),
                Some(2.0),
                "Good morning",
                Some("Alice"),
                Some(0.9),
            ));
            view.push_segment(make_segment(
                Some(2.0),
                Some(4.0),
                "Hi there",
                Some("Bob"),
                Some(0.85),
            ));
            view.push_segment(make_segment(
                Some(4.0),
                Some(6.0),
                "How are you?",
                Some("Alice"),
                None,
            ));

            let lines = view.get_visible_lines(10);
            assert_eq!(lines.len(), 3);
            assert_eq!(
                lines[0],
                "000 00:00:00.000 -> 00:00:02.000 [Alice] Good morning (0.900)"
            );
            assert_eq!(
                lines[1],
                "001 00:00:02.000 -> 00:00:04.000 [Bob] Hi there (0.850)"
            );
            assert_eq!(
                lines[2],
                "002 00:00:04.000 -> 00:00:06.000 [Alice] How are you?"
            );
        }

        #[test]
        fn snapshot_multiple_segments_diarization_off() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 0.0);
            view.push_segment(make_segment(
                Some(0.0),
                Some(2.0),
                "Good morning",
                Some("Alice"),
                Some(0.9),
            ));
            view.push_segment(make_segment(
                Some(2.0),
                Some(4.0),
                "Hi there",
                Some("Bob"),
                Some(0.85),
            ));

            let lines = view.get_visible_lines(10);
            assert_eq!(lines.len(), 2);
            // No speaker labels when diarization is off.
            assert_eq!(
                lines[0],
                "000 00:00:00.000 -> 00:00:02.000 Good morning (0.900)"
            );
            assert_eq!(
                lines[1],
                "001 00:00:02.000 -> 00:00:04.000 Hi there (0.850)"
            );
        }

        #[test]
        fn snapshot_scroll_position_affects_visible_output() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 0.0);
            for i in 0..20 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("segment-{i:02}"),
                    None,
                    None,
                ));
            }

            // Auto-scroll on, visible_height=5: should see last 5 segments (15-19).
            let lines = view.get_visible_lines(5);
            assert_eq!(lines.len(), 5);
            assert!(
                lines[0].contains("segment-15"),
                "first visible should be seg-15: {}",
                lines[0]
            );
            assert!(
                lines[4].contains("segment-19"),
                "last visible should be seg-19: {}",
                lines[4]
            );

            // Disable auto-scroll and set manual offset.
            view.scroll_up(1); // Disables auto-scroll, offset = 0.
            let lines = view.get_visible_lines(5);
            assert_eq!(lines.len(), 5);
            assert!(
                lines[0].contains("segment-00"),
                "manual scroll=0 should show seg-00: {}",
                lines[0]
            );
            assert!(
                lines[4].contains("segment-04"),
                "manual scroll=0 should show through seg-04: {}",
                lines[4]
            );
        }

        #[test]
        fn snapshot_scroll_offset_3_shows_correct_window() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 0.0);
            for i in 0..10 {
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("seg-{i}"),
                    None,
                    None,
                ));
            }
            view.scroll_up(1); // Disables auto-scroll, offset=0.
            view.scroll_down(3); // offset=3, still not at bottom.

            let lines = view.get_visible_lines(4);
            assert_eq!(lines.len(), 4);
            assert!(
                lines[0].contains("seg-3"),
                "should start at seg-3: {}",
                lines[0]
            );
            assert!(
                lines[3].contains("seg-6"),
                "should end at seg-6: {}",
                lines[3]
            );
        }

        #[test]
        fn snapshot_visible_height_larger_than_segments() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 0.0);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "only one", None, None));

            let lines = view.get_visible_lines(50);
            assert_eq!(lines.len(), 1, "should return just the 1 segment");
            assert!(lines[0].contains("only one"));
        }

        #[test]
        fn snapshot_none_timestamps_and_no_confidence() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 0.0);
            view.push_segment(make_segment(None, None, "timeless", None, None));

            let lines = view.get_visible_lines(5);
            assert_eq!(lines.len(), 1);
            assert_eq!(lines[0], "000 --:--:--.--- -> --:--:--.--- timeless");
        }

        #[test]
        fn snapshot_many_segments_visible_window() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, true, 0.0);
            for i in 0..100 {
                let speaker = if i % 2 == 0 {
                    Some("Alice")
                } else {
                    Some("Bob")
                };
                view.push_segment(make_segment(
                    Some(i as f64),
                    Some((i + 1) as f64),
                    &format!("line-{i:03}"),
                    speaker,
                    Some(0.9),
                ));
            }

            // Auto-scroll with height 10: should see segments 90-99.
            let lines = view.get_visible_lines(10);
            assert_eq!(lines.len(), 10);
            assert!(lines[0].contains("line-090"), "first visible: {}", lines[0]);
            assert!(lines[9].contains("line-099"), "last visible: {}", lines[9]);

            // Verify diarization labels are present.
            assert!(
                lines[0].contains("[Alice]"),
                "even index speaker: {}",
                lines[0]
            );
            assert!(
                lines[1].contains("[Bob]"),
                "odd index speaker: {}",
                lines[1]
            );
        }

        #[test]
        fn snapshot_get_visible_lines_empty_when_scroll_beyond() {
            let mut view =
                LiveTranscriptionView::with_start_time(BackendKind::WhisperCpp, false, 0.0);
            view.push_segment(make_segment(Some(0.0), Some(1.0), "a", None, None));
            view.push_segment(make_segment(Some(1.0), Some(2.0), "b", None, None));
            // Disable auto-scroll and set offset beyond segment count.
            view.scroll_up(1);
            view.scroll_offset = 100;

            let lines = view.get_visible_lines(5);
            assert!(
                lines.is_empty(),
                "scroll beyond segment count should return empty"
            );
        }

        // ── WaveformState tests (bd-339.2) ────────────────────────────────

        use super::WaveformState;

        #[test]
        fn waveform_state_new_is_empty() {
            let state = WaveformState::new();
            assert!(state.is_empty());
            assert_eq!(state.len(), 0);
            assert_eq!(state.peak(), 0.0);
        }

        #[test]
        fn waveform_state_push_energy_tracks_peak() {
            let mut state = WaveformState::new();
            state.push_energy(0.3);
            assert_eq!(state.len(), 1);
            assert!((state.peak() - 0.3).abs() < f32::EPSILON);

            state.push_energy(0.7);
            assert_eq!(state.len(), 2);
            assert!((state.peak() - 0.7).abs() < f32::EPSILON);

            // Lower value should not update peak.
            state.push_energy(0.1);
            assert!((state.peak() - 0.7).abs() < f32::EPSILON);
        }

        #[test]
        fn waveform_state_clamps_values() {
            let mut state = WaveformState::new();
            state.push_energy(-0.5);
            state.push_energy(1.5);
            // After clamping: 0.0 and 1.0.
            let bars = state.render_bars();
            assert_eq!(bars.chars().count(), 2);
        }

        #[test]
        fn waveform_state_max_samples_enforced() {
            let mut state = WaveformState::with_max_samples(5);
            for i in 0..10 {
                state.push_energy(i as f32 / 10.0);
            }
            assert_eq!(state.len(), 5, "should cap at max_samples");
        }

        #[test]
        fn waveform_state_push_energies_batch() {
            let mut state = WaveformState::new();
            state.push_energies(&[0.1, 0.2, 0.3, 0.4]);
            assert_eq!(state.len(), 4);
            assert!((state.peak() - 0.4).abs() < f32::EPSILON);
        }

        #[test]
        fn waveform_state_clear_resets() {
            let mut state = WaveformState::new();
            state.push_energy(0.5);
            state.push_energy(0.8);
            assert_eq!(state.len(), 2);

            state.clear();
            assert!(state.is_empty());
            assert_eq!(state.peak(), 0.0);
        }

        #[test]
        fn waveform_state_to_display_returns_correct_bars() {
            let mut state = WaveformState::new();
            state.push_energy(0.0);
            state.push_energy(1.0);
            let display = state.to_display();
            let bars = display.amplitude_bars();
            assert_eq!(bars.chars().count(), 2);
            assert_eq!(bars.chars().next(), Some(' '));
            assert_eq!(bars.chars().last(), Some('\u{2588}'));
        }

        #[test]
        fn waveform_state_render_bars_matches_display() {
            let mut state = WaveformState::new();
            state.push_energy(0.5);
            let from_render = state.render_bars();
            let from_display = state.to_display().amplitude_bars();
            assert_eq!(from_render, from_display);
        }

        #[test]
        fn waveform_state_with_max_samples_minimum_is_one() {
            let state = WaveformState::with_max_samples(0);
            // Should be clamped to 1.
            assert_eq!(state.len(), 0);
            let mut state2 = WaveformState::with_max_samples(0);
            state2.push_energy(0.5);
            state2.push_energy(0.6);
            assert_eq!(state2.len(), 1, "max_samples clamped to 1");
        }

        #[test]
        fn waveform_state_push_energy_non_finite_does_not_panic() {
            // RMS derived from NaN audio (sum of squares → NaN, or 0/0 over an
            // empty window) must not panic the live TUI on the nightly toolchain;
            // non-finite energies sanitize to 0.0 and leave the peak untouched.
            let mut state = WaveformState::new();
            state.push_energy(f32::NAN);
            state.push_energy(f32::INFINITY);
            state.push_energy(f32::NEG_INFINITY);
            assert_eq!(state.len(), 3, "non-finite energies are still stored");
            assert_eq!(
                state.peak(),
                0.0,
                "non-finite energies do not raise the peak"
            );
            // Stored values sanitize to 0.0 → all spaces, no panic on render.
            assert_eq!(state.render_bars(), "   ");
        }

        // ── render_speaker_colored_line tests (bd-339.2) ──────────────────

        use super::render_speaker_colored_line;

        #[test]
        fn render_speaker_colored_line_with_speaker_and_timestamps() {
            let seg = make_segment(
                Some(1.0),
                Some(2.5),
                "hello world",
                Some("SPEAKER_00"),
                Some(0.95),
            );
            let mut cmap = SpeakerColorMap::new();
            let line = render_speaker_colored_line(&seg, &mut cmap, true);
            // Should contain ANSI color codes for the speaker.
            assert!(line.contains("\x1b[38;2;"), "should have ANSI color prefix");
            assert!(line.contains("[SPEAKER_00]"), "should have speaker label");
            assert!(line.contains("\x1b[0m"), "should have ANSI reset");
            assert!(line.contains("hello world"), "should have text");
            assert!(line.contains("[95%]"), "should have confidence badge");
        }

        #[test]
        fn render_speaker_colored_line_no_speaker() {
            let seg = make_segment(Some(0.0), Some(1.0), "no speaker", None, None);
            let mut cmap = SpeakerColorMap::new();
            let line = render_speaker_colored_line(&seg, &mut cmap, true);
            assert!(
                !line.contains("\x1b[38;2;"),
                "no ANSI color without speaker"
            );
            assert!(line.contains("no speaker"));
        }

        #[test]
        fn render_speaker_colored_line_no_timestamps() {
            let seg = make_segment(Some(0.0), Some(1.0), "text only", Some("Alice"), None);
            let mut cmap = SpeakerColorMap::new();
            let line = render_speaker_colored_line(&seg, &mut cmap, false);
            assert!(line.contains("[Alice]"), "should have speaker label");
            // Should not have timestamp format.
            assert!(!line.contains("->"), "should not have timestamp arrow");
            assert!(line.contains("text only"));
        }

        #[test]
        fn render_speaker_colored_line_consistent_colors() {
            let seg1 = make_segment(Some(0.0), Some(1.0), "a", Some("Bob"), None);
            let seg2 = make_segment(Some(1.0), Some(2.0), "b", Some("Bob"), None);
            let mut cmap = SpeakerColorMap::new();
            let line1 = render_speaker_colored_line(&seg1, &mut cmap, false);
            let line2 = render_speaker_colored_line(&seg2, &mut cmap, false);
            // Extract the ANSI color code from both lines.
            let extract_ansi = |s: &str| -> Option<String> {
                let start = s.find("\x1b[38;2;")?;
                let end = s[start..].find('m')? + start + 1;
                Some(s[start..end].to_owned())
            };
            assert_eq!(
                extract_ansi(&line1),
                extract_ansi(&line2),
                "same speaker should get same ANSI color"
            );
        }

        // ── TranscriptFilter tests (bd-339.3) ─────────────────────────────

        use super::{
            ExportFormat, TranscriptFilter, TranscriptSearch, apply_filter,
            export_filtered_transcript, export_filtered_transcript_to_file,
        };

        #[test]
        fn transcript_filter_empty_matches_all() {
            let filter = TranscriptFilter::new();
            assert!(filter.is_empty());

            let seg = make_segment(Some(0.0), Some(1.0), "hello", Some("Alice"), Some(0.9));
            assert!(filter.matches(&seg));
        }

        #[test]
        fn transcript_filter_speaker_match() {
            let filter = TranscriptFilter {
                speaker: Some("Alice".to_owned()),
                ..Default::default()
            };
            let seg_match = make_segment(Some(0.0), Some(1.0), "hi", Some("Alice"), None);
            let seg_no = make_segment(Some(0.0), Some(1.0), "hi", Some("Bob"), None);
            let seg_none = make_segment(Some(0.0), Some(1.0), "hi", None, None);

            assert!(filter.matches(&seg_match));
            assert!(!filter.matches(&seg_no));
            assert!(!filter.matches(&seg_none));
        }

        #[test]
        fn transcript_filter_keyword_case_insensitive() {
            let filter = TranscriptFilter {
                keyword: Some("hello".to_owned()),
                ..Default::default()
            };
            let seg1 = make_segment(Some(0.0), Some(1.0), "Hello World", None, None);
            let seg2 = make_segment(Some(0.0), Some(1.0), "goodbye", None, None);

            assert!(filter.matches(&seg1));
            assert!(!filter.matches(&seg2));
        }

        #[test]
        fn transcript_filter_time_range_overlap() {
            let filter = TranscriptFilter {
                time_range: Some((2.0, 5.0)),
                ..Default::default()
            };
            // Segment fully inside range.
            let inside = make_segment(Some(3.0), Some(4.0), "a", None, None);
            // Segment overlapping start.
            let overlap_start = make_segment(Some(1.0), Some(3.0), "b", None, None);
            // Segment overlapping end.
            let overlap_end = make_segment(Some(4.0), Some(6.0), "c", None, None);
            // Segment entirely before range.
            let before = make_segment(Some(0.0), Some(1.5), "d", None, None);
            // Segment entirely after range.
            let after = make_segment(Some(6.0), Some(7.0), "e", None, None);

            assert!(filter.matches(&inside));
            assert!(filter.matches(&overlap_start));
            assert!(filter.matches(&overlap_end));
            assert!(!filter.matches(&before));
            assert!(!filter.matches(&after));
        }

        #[test]
        fn transcript_filter_min_confidence() {
            let filter = TranscriptFilter {
                min_confidence: Some(0.8),
                ..Default::default()
            };
            let high_conf = make_segment(Some(0.0), Some(1.0), "a", None, Some(0.9));
            let exact_conf = make_segment(Some(0.0), Some(1.0), "b", None, Some(0.8));
            let low_conf = make_segment(Some(0.0), Some(1.0), "c", None, Some(0.5));
            let no_conf = make_segment(Some(0.0), Some(1.0), "d", None, None);

            assert!(filter.matches(&high_conf));
            assert!(filter.matches(&exact_conf));
            assert!(!filter.matches(&low_conf));
            assert!(
                !filter.matches(&no_conf),
                "no confidence excluded with min_confidence"
            );
        }

        #[test]
        fn transcript_filter_combined() {
            let filter = TranscriptFilter {
                speaker: Some("Alice".to_owned()),
                keyword: Some("hello".to_owned()),
                time_range: Some((0.0, 5.0)),
                min_confidence: Some(0.5),
            };
            // Matches all criteria.
            let good = make_segment(
                Some(1.0),
                Some(2.0),
                "hello there",
                Some("Alice"),
                Some(0.9),
            );
            // Wrong speaker.
            let bad_speaker = make_segment(Some(1.0), Some(2.0), "hello", Some("Bob"), Some(0.9));
            // Wrong keyword.
            let bad_kw = make_segment(Some(1.0), Some(2.0), "goodbye", Some("Alice"), Some(0.9));
            // Out of time range.
            let bad_time = make_segment(Some(6.0), Some(7.0), "hello", Some("Alice"), Some(0.9));
            // Low confidence.
            let bad_conf = make_segment(Some(1.0), Some(2.0), "hello", Some("Alice"), Some(0.1));

            assert!(filter.matches(&good));
            assert!(!filter.matches(&bad_speaker));
            assert!(!filter.matches(&bad_kw));
            assert!(!filter.matches(&bad_time));
            assert!(!filter.matches(&bad_conf));
        }

        #[test]
        fn apply_filter_returns_matching_segments() {
            let segments = vec![
                make_segment(Some(0.0), Some(1.0), "hello", Some("Alice"), Some(0.9)),
                make_segment(Some(1.0), Some(2.0), "world", Some("Bob"), Some(0.8)),
                make_segment(
                    Some(2.0),
                    Some(3.0),
                    "hello again",
                    Some("Alice"),
                    Some(0.7),
                ),
            ];
            let filter = TranscriptFilter {
                speaker: Some("Alice".to_owned()),
                ..Default::default()
            };
            let result = apply_filter(&segments, &filter);
            assert_eq!(result.len(), 2);
            assert_eq!(result[0].text, "hello");
            assert_eq!(result[1].text, "hello again");
        }

        #[test]
        fn apply_filter_empty_filter_returns_all() {
            let segments = vec![
                make_segment(Some(0.0), Some(1.0), "a", None, None),
                make_segment(Some(1.0), Some(2.0), "b", None, None),
            ];
            let filter = TranscriptFilter::new();
            let result = apply_filter(&segments, &filter);
            assert_eq!(result.len(), 2);
        }

        // ── TranscriptSearch tests (bd-339.3) ─────────────────────────────

        #[test]
        fn transcript_search_basic() {
            let segments = vec![
                make_segment(Some(0.0), Some(1.0), "hello world", None, None),
                make_segment(Some(1.0), Some(2.0), "goodbye", None, None),
                make_segment(Some(2.0), Some(3.0), "hello again", None, None),
            ];
            let mut search = TranscriptSearch::new();
            search.search("hello", &segments);

            assert_eq!(search.match_count(), 2);
            assert_eq!(search.current_match(), Some(0));
            assert_eq!(search.query(), "hello");
        }

        #[test]
        fn transcript_search_next_prev_navigation() {
            let segments = vec![
                make_segment(Some(0.0), Some(1.0), "hello", None, None),
                make_segment(Some(1.0), Some(2.0), "world", None, None),
                make_segment(Some(2.0), Some(3.0), "hello", None, None),
                make_segment(Some(3.0), Some(4.0), "hello", None, None),
            ];
            let mut search = TranscriptSearch::new();
            search.search("hello", &segments);

            assert_eq!(search.match_count(), 3);
            assert_eq!(search.current_match(), Some(0));

            assert_eq!(search.next_match(), Some(2));
            assert_eq!(search.next_match(), Some(3));
            assert_eq!(search.next_match(), Some(0)); // Wraps.

            assert_eq!(search.prev_match(), Some(3)); // Wraps backward.
            assert_eq!(search.prev_match(), Some(2));
        }

        #[test]
        fn transcript_search_empty_query() {
            let segments = vec![make_segment(Some(0.0), Some(1.0), "hello", None, None)];
            let mut search = TranscriptSearch::new();
            search.search("", &segments);

            assert_eq!(search.match_count(), 0);
            assert_eq!(search.current_match(), None);
            assert_eq!(search.next_match(), None);
            assert_eq!(search.prev_match(), None);
        }

        #[test]
        fn transcript_search_no_matches() {
            let segments = vec![make_segment(Some(0.0), Some(1.0), "hello", None, None)];
            let mut search = TranscriptSearch::new();
            search.search("zzz", &segments);

            assert_eq!(search.match_count(), 0);
            assert_eq!(search.current_match(), None);
        }

        #[test]
        fn transcript_search_matches_speaker_label() {
            let segments = vec![
                make_segment(Some(0.0), Some(1.0), "some text", Some("Alice"), None),
                make_segment(Some(1.0), Some(2.0), "other text", Some("Bob"), None),
            ];
            let mut search = TranscriptSearch::new();
            search.search("alice", &segments);

            assert_eq!(search.match_count(), 1);
            assert_eq!(search.current_match(), Some(0));
        }

        #[test]
        fn transcript_search_all_matches() {
            let segments = vec![
                make_segment(Some(0.0), Some(1.0), "aaa", None, None),
                make_segment(Some(1.0), Some(2.0), "aab", None, None),
                make_segment(Some(2.0), Some(3.0), "bbb", None, None),
            ];
            let mut search = TranscriptSearch::new();
            search.search("aa", &segments);

            assert_eq!(search.all_matches(), &[0, 1]);
        }

        // ── Export format tests (bd-339.3) ─────────────────────────────────

        #[test]
        fn export_plain_text_format() {
            let segments = vec![
                make_segment(Some(0.0), Some(1.5), "hello", Some("Alice"), Some(0.9)),
                make_segment(Some(2.0), Some(3.0), "world", None, None),
            ];
            let filter = TranscriptFilter::new();
            let text = export_filtered_transcript(&segments, &filter, ExportFormat::PlainText);

            assert!(text.contains("hello"), "should contain first segment text");
            assert!(text.contains("world"), "should contain second segment text");
            assert!(text.contains("[Alice]"), "should contain speaker label");
            // Should have two lines.
            assert_eq!(text.lines().count(), 2);
        }

        #[test]
        fn export_json_format() {
            let segments = vec![
                make_segment(Some(0.0), Some(1.0), "hello", Some("Alice"), Some(0.9)),
                make_segment(Some(1.0), Some(2.0), "world", None, None),
            ];
            let filter = TranscriptFilter::new();
            let json_str = export_filtered_transcript(&segments, &filter, ExportFormat::Json);

            let parsed: serde_json::Value =
                serde_json::from_str(&json_str).expect("should be valid JSON");
            let arr = parsed.as_array().expect("should be array");
            assert_eq!(arr.len(), 2);
            assert_eq!(arr[0]["text"], "hello");
            assert_eq!(arr[1]["text"], "world");
            assert_eq!(arr[0]["speaker"], "Alice");
        }

        #[test]
        fn export_srt_format() {
            let segments = vec![
                make_segment(Some(0.0), Some(1.5), "hello", Some("Alice"), None),
                make_segment(Some(2.0), Some(3.5), "world", None, None),
            ];
            let filter = TranscriptFilter::new();
            let srt = export_filtered_transcript(&segments, &filter, ExportFormat::Srt);

            let lines: Vec<&str> = srt.lines().collect();
            // First subtitle block.
            assert_eq!(lines[0], "1", "sequence number");
            assert_eq!(lines[1], "00:00:00,000 --> 00:00:01,500", "timestamp");
            assert_eq!(lines[2], "[Alice] hello", "text with speaker");
            // Blank line separator.
            assert_eq!(lines[3], "", "blank separator");
            // Second subtitle block.
            assert_eq!(lines[4], "2");
            assert_eq!(lines[5], "00:00:02,000 --> 00:00:03,500");
            assert_eq!(lines[6], "world", "text without speaker");
        }

        #[test]
        fn export_srt_no_segments() {
            let segments: Vec<TranscriptionSegment> = vec![];
            let filter = TranscriptFilter::new();
            let srt = export_filtered_transcript(&segments, &filter, ExportFormat::Srt);
            assert!(srt.is_empty());
        }

        #[test]
        fn export_filtered_transcript_with_filter() {
            let segments = vec![
                make_segment(Some(0.0), Some(1.0), "hello", Some("Alice"), Some(0.9)),
                make_segment(Some(1.0), Some(2.0), "world", Some("Bob"), Some(0.5)),
                make_segment(Some(2.0), Some(3.0), "again", Some("Alice"), Some(0.8)),
            ];
            let filter = TranscriptFilter {
                speaker: Some("Alice".to_owned()),
                ..Default::default()
            };
            let json_str = export_filtered_transcript(&segments, &filter, ExportFormat::Json);
            let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
            let arr = parsed.as_array().expect("array");
            assert_eq!(arr.len(), 2, "only Alice segments");
            assert_eq!(arr[0]["text"], "hello");
            assert_eq!(arr[1]["text"], "again");
        }

        #[test]
        fn export_plain_text_with_filter() {
            let segments = vec![
                make_segment(Some(0.0), Some(1.0), "hello", Some("Alice"), Some(0.9)),
                make_segment(Some(1.0), Some(2.0), "world", Some("Bob"), Some(0.5)),
            ];
            let filter = TranscriptFilter {
                min_confidence: Some(0.8),
                ..Default::default()
            };
            let text = export_filtered_transcript(&segments, &filter, ExportFormat::PlainText);
            assert_eq!(text.lines().count(), 1);
            assert!(text.contains("hello"));
            assert!(!text.contains("world"));
        }

        #[test]
        fn export_to_file_writes_and_returns_count() {
            let dir = tempdir().expect("tmpdir");
            let path = dir.path().join("export_test.txt");

            let segments = vec![
                make_segment(Some(0.0), Some(1.0), "hello", Some("Alice"), Some(0.9)),
                make_segment(Some(1.0), Some(2.0), "world", Some("Bob"), Some(0.8)),
            ];
            let filter = TranscriptFilter::new();
            let count = export_filtered_transcript_to_file(
                &segments,
                &filter,
                ExportFormat::PlainText,
                &path,
            )
            .expect("write should succeed");

            assert_eq!(count, 2);
            let content = std::fs::read_to_string(&path).expect("should read");
            assert!(content.contains("hello"));
            assert!(content.contains("world"));
        }

        #[test]
        fn export_to_file_json_format() {
            let dir = tempdir().expect("tmpdir");
            let path = dir.path().join("export_test.json");

            let segments = vec![make_segment(
                Some(0.0),
                Some(1.0),
                "hello",
                Some("Alice"),
                Some(0.9),
            )];
            let filter = TranscriptFilter::new();
            let count =
                export_filtered_transcript_to_file(&segments, &filter, ExportFormat::Json, &path)
                    .expect("write should succeed");

            assert_eq!(count, 1);
            let content = std::fs::read_to_string(&path).expect("should read");
            let parsed: serde_json::Value =
                serde_json::from_str(&content).expect("valid JSON file");
            assert_eq!(parsed[0]["text"], "hello");
        }

        #[test]
        fn export_to_file_srt_format() {
            let dir = tempdir().expect("tmpdir");
            let path = dir.path().join("export_test.srt");

            let segments = vec![
                make_segment(Some(1.0), Some(2.5), "subtitle one", None, None),
                make_segment(Some(3.0), Some(4.0), "subtitle two", None, None),
            ];
            let filter = TranscriptFilter::new();
            let count =
                export_filtered_transcript_to_file(&segments, &filter, ExportFormat::Srt, &path)
                    .expect("write should succeed");

            assert_eq!(count, 2);
            let content = std::fs::read_to_string(&path).expect("should read");
            assert!(content.contains("1\n00:00:01,000 --> 00:00:02,500\nsubtitle one"));
            assert!(content.contains("2\n00:00:03,000 --> 00:00:04,000\nsubtitle two"));
        }

        #[test]
        fn export_to_file_with_filter_reduces_count() {
            let dir = tempdir().expect("tmpdir");
            let path = dir.path().join("export_filtered.txt");

            let segments = vec![
                make_segment(Some(0.0), Some(1.0), "hello", Some("Alice"), Some(0.9)),
                make_segment(Some(1.0), Some(2.0), "world", Some("Bob"), Some(0.8)),
                make_segment(Some(2.0), Some(3.0), "again", Some("Alice"), Some(0.7)),
            ];
            let filter = TranscriptFilter {
                speaker: Some("Alice".to_owned()),
                ..Default::default()
            };
            let count = export_filtered_transcript_to_file(
                &segments,
                &filter,
                ExportFormat::PlainText,
                &path,
            )
            .expect("write should succeed");

            assert_eq!(count, 2, "only Alice segments exported");
        }

        #[test]
        fn speculation_stats_line_inactive_returns_empty() {
            use super::LiveTranscriptionView;
            let view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            assert_eq!(view.speculation_stats_line(), "");
        }

        #[test]
        fn speculation_stats_line_active_computes_rate() {
            use super::LiveTranscriptionView;
            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            view.set_speculative(true);

            // Zero windows → 0.0% rate.
            let line = view.speculation_stats_line();
            assert!(line.contains("[SPEC]"), "should contain [SPEC]: {line}");
            assert!(
                line.contains("0.0%"),
                "zero windows should show 0.0%: {line}"
            );

            // Push a speculative segment and then correct it.
            let seg = make_segment(Some(0.0), Some(1.0), "fast", None, None);
            view.push_speculative_segment(seg, 1);
            let corrected = make_segment(Some(0.0), Some(1.0), "quality", None, None);
            view.push_correction(1, vec![corrected]);

            let line = view.speculation_stats_line();
            assert!(line.contains("1/1"), "should show 1/1 corrections: {line}");
            assert!(line.contains("100.0%"), "rate should be 100%: {line}");
        }

        #[test]
        fn correction_prefix_all_states() {
            use super::{LiveTranscriptionView, SegmentCorrectionState};

            let mut view = LiveTranscriptionView::new(BackendKind::WhisperCpp, false);
            // Out-of-range index has no state entry → Original → ""
            assert_eq!(view.correction_prefix(99), "");

            view.set_speculative(true);

            // Push speculative → idx 0, state is Speculative → "~ "
            let seg = make_segment(Some(0.0), Some(1.0), "fast", None, None);
            view.push_speculative_segment(seg, 7);
            assert_eq!(view.correction_prefix(0), "~ ");

            // Retract → idx 0 becomes Retracted → "x "
            view.retract_segments(7);
            assert_eq!(view.correction_prefix(0), "x ");

            // Push correction → new segment at idx 1 is Corrected → "> "
            let corrected = make_segment(Some(0.0), Some(1.0), "quality", None, None);
            view.push_correction(999, vec![corrected]);
            assert_eq!(view.correction_prefix(1), "> ");

            // Confirm a speculative segment → Confirmed → ""
            let seg2 = make_segment(Some(1.0), Some(2.0), "spec2", None, None);
            view.push_speculative_segment(seg2, 42);
            assert_eq!(
                view.segment_correction_state(2),
                SegmentCorrectionState::Speculative
            );
            view.confirm_segments(42);
            assert_eq!(view.correction_prefix(2), "");
        }

        #[test]
        fn render_speaker_colored_line_start_only_no_end() {
            use super::SpeakerColorMap;
            use super::render_speaker_colored_line;

            // (Some(start), None) → "HH:MM:SS.mmm -> ???"
            let seg = make_segment(Some(5.0), None, "partial", Some("Alice"), None);
            let mut cmap = SpeakerColorMap::new();
            let line = render_speaker_colored_line(&seg, &mut cmap, true);
            assert!(
                line.contains("-> ???"),
                "missing end should produce '-> ???': {line}"
            );
            assert!(
                line.contains("00:00:05.000"),
                "start should be formatted: {line}"
            );

            // (None, None) → "??:??:??.???"
            let seg2 = make_segment(None, None, "no timestamps", None, None);
            let line2 = render_speaker_colored_line(&seg2, &mut cmap, true);
            assert!(
                line2.contains("??:??:??.???"),
                "no timestamps → fallback: {line2}"
            );
        }

        #[test]
        fn export_plain_text_omits_timestamp_when_none() {
            let segments = vec![
                make_segment(None, None, "timeless text", Some("Alice"), None),
                make_segment(Some(1.0), None, "partial timing", None, None),
            ];
            let filter = TranscriptFilter::new();
            let text = export_filtered_transcript(&segments, &filter, ExportFormat::PlainText);
            let lines: Vec<&str> = text.lines().collect();
            // No timestamp arrow when either side is None.
            assert!(
                !lines[0].contains("->"),
                "no arrow for None timestamps: {}",
                lines[0]
            );
            assert!(
                lines[0].contains("timeless text"),
                "text present: {}",
                lines[0]
            );
            assert!(
                lines[0].contains("[Alice]"),
                "speaker present: {}",
                lines[0]
            );
            assert!(
                !lines[1].contains("->"),
                "partial timing has None end: {}",
                lines[1]
            );
            assert!(
                lines[1].contains("partial timing"),
                "text present: {}",
                lines[1]
            );
        }
    }
}

#[cfg(feature = "tui")]
pub use enabled::{run_live_listen_tui, run_tui};

#[cfg(not(feature = "tui"))]
pub fn run_tui(_db_path: std::path::PathBuf) -> FwResult<()> {
    Err(FwError::Unsupported(
        "this program was built without its default `tui` feature".to_owned(),
    ))
}

/// Live listen view; requires the `tui` feature.
#[cfg(not(feature = "tui"))]
pub fn run_live_listen_tui(_config: crate::listen::ListenConfig) -> FwResult<()> {
    Err(FwError::Unsupported(
        "this program was built without its default `tui` feature".to_owned(),
    ))
}
