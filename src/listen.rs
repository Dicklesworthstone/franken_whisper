//! Live-session building blocks for `fw robot listen` (bd-rt-listen-epic-polh).
//!
//! This module hosts the real-time driver's audio-side state. First resident:
//! [`SessionBuffer`] (bd-rt-buffer-a6l5) — the bounded rolling buffer that
//! turns "re-decode a growing file" (O(n²) over a session) into "re-decode a
//! bounded window" (O(1) per step). The driver loop, emission policies, and
//! VAD land here in their own beads (bd-rt-listen-cmd-i48i and friends).
//!
//! Design (locked in the bead):
//! - Bounded rolling buffer (default cap 12 s), trimmed at committed word
//!   boundaries minus a keep-back margin (default 200 ms, mirroring
//!   whisper.cpp `--keep`) so a word is never clipped at the seam.
//! - Linguistic context crosses trims as decoder PROMPT text, not audio:
//!   within-utterance committed text, plus the tail of the previous
//!   utterance (~200 chars, word-boundary trimmed) seeding the next
//!   utterance (`--no-context` disables). String prompt is the v1 mechanism,
//!   matching whisper_streaming's proven approach.
//! - Exact session clock: buffer index -> absolute session time via a
//!   trimmed-samples counter in SAMPLES (never floats), so arbitrary
//!   push/trim sequences keep the mapping consistent. The resampler's
//!   sub-5 ms group delay is deliberately ignored (far under the 20 ms
//!   mel frame; bd-rt-resampler-pbk9 note).
//! - Silence retention: trims always keep at least `min_tail_sec` of audio
//!   so a new speech onset after long silence still gets its full VAD
//!   pre-pad (bd-rt-buffer polish item 2).
//! - Allocation-stable: front-trims use `Vec::drain`, which memmoves in
//!   place and never shrinks capacity — after warmup the buffer stops
//!   allocating (asserted by test).
//!
//! Why not seek-resume in the engine instead: cross-attention K/V is
//! invalidated whenever encoder input grows, so carrying decoder state
//! across ticks buys little for a large engine change (investigation
//! conclusion recorded in the bead). Bounded buffer + prompt carry is the
//! published pattern (whisper_streaming, SimulStreaming `--audio_max_len`,
//! whisper.cpp stream `--length`/`--keep`).

use crate::native_engine::mel::SAMPLE_RATE;

/// Configuration for [`SessionBuffer`]. Defaults match the CLI defaults
/// consolidated in the driver bead (`--max-buffer-sec 12`, keep-back 200 ms,
/// `--no-context` => `prompt_carry: false`).
#[derive(Debug, Clone)]
pub struct SessionBufferConfig {
    /// Hard cap on buffered audio; beyond it [`SessionBuffer::enforce_cap`]
    /// force-trims from the front (degraded, surfaced as a warning).
    pub max_buffer_sec: f64,
    /// Audio retained BEHIND the committed watermark on a trim so the next
    /// decode still hears the seam word.
    pub keep_back_sec: f64,
    /// Minimum audio always retained (VAD pre-pad lookback), even through
    /// long silence.
    pub min_tail_sec: f64,
    /// Whether committed text carries across trims/utterances as decoder
    /// prompt (`--no-context` sets false).
    pub prompt_carry: bool,
    /// Front-truncation cap for the assembled prompt, in characters. The
    /// driver sizes this to the engine's max_prompt_ctx semantics; the
    /// default is conservative.
    pub prompt_cap_chars: usize,
    /// How much of the PREVIOUS utterance's committed text seeds the next
    /// utterance's prompt (word-boundary trimmed).
    pub cross_utterance_tail_chars: usize,
}

impl Default for SessionBufferConfig {
    fn default() -> Self {
        Self {
            max_buffer_sec: 12.0,
            keep_back_sec: 0.2,
            min_tail_sec: 0.2,
            prompt_carry: true,
            prompt_cap_chars: 896,
            cross_utterance_tail_chars: 200,
        }
    }
}

/// Report of a forced front-trim under the buffer cap (pathological
/// continuous speech the policy could not commit). The driver surfaces this
/// as `listen.warning {reason: "forced_trim"}` and counts it in
/// `session_stats`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForcedTrim {
    /// Audio dropped from the front, in seconds.
    pub dropped_sec: f64,
}

/// Bounded rolling 16 kHz mono session buffer with an exact session clock,
/// commit-boundary trimming, and prompt carry. See the module docs for the
/// design rationale.
#[derive(Debug)]
pub struct SessionBuffer {
    cfg: SessionBufferConfig,
    /// Buffered samples (16 kHz mono f32).
    samples: Vec<f32>,
    /// Absolute sample origin, including trimmed audio and skipped capture
    /// gaps. Buffer index i corresponds to session sample `trimmed + i`.
    trimmed: u64,
    /// Actual samples received after resampling, excluding capture gaps.
    received_samples: u64,
    /// Prompt continuity changes only at an admitted capture discontinuity.
    context_epoch: u64,
    /// Absolute session sample up to which text is committed.
    committed_through: u64,
    /// Committed text of the CURRENT utterance (grows by deltas).
    current_utterance_text: String,
    /// Word-boundary tail of the previous utterance (cross-utterance seed).
    prev_utterance_tail: Option<String>,
    /// Largest buffered length observed (for `session_stats`).
    high_water_samples: usize,
    /// Total forced-trim events (for `session_stats`).
    forced_trims: u64,
}

/// An exact, retained interval on the session sample clock. The start can
/// differ from the requested time after a forced trim, so consumers must
/// rebase decoder-relative timestamps with this interval's actual origin.
struct SessionWindow<'a> {
    samples: &'a [f32],
    start_sample: u64,
    end_sample: u64,
}

impl SessionWindow<'_> {
    fn start_sec(&self) -> f64 {
        samples_to_seconds(self.start_sample)
    }

    fn end_sec(&self) -> f64 {
        samples_to_seconds(self.end_sample)
    }
}

impl SessionBuffer {
    #[must_use]
    pub fn new(cfg: SessionBufferConfig) -> Self {
        let cap_samples = seconds_to_samples(cfg.max_buffer_sec);
        Self {
            cfg,
            // Reserve the cap up front: after this, steady-state operation
            // performs no allocations on the audio path.
            samples: Vec::with_capacity(cap_samples + SAMPLE_RATE),
            trimmed: 0,
            received_samples: 0,
            context_epoch: 0,
            committed_through: 0,
            current_utterance_text: String::new(),
            prev_utterance_tail: None,
            high_water_samples: 0,
            forced_trims: 0,
        }
    }

    // -- audio ------------------------------------------------------------

    /// Append capture audio (post-resample, 16 kHz mono).
    pub fn push(&mut self, chunk: &[f32]) {
        self.samples.extend_from_slice(chunk);
        self.received_samples = self.received_samples.saturating_add(chunk.len() as u64);
        self.high_water_samples = self.high_water_samples.max(self.samples.len());
    }

    /// Start a new contiguous island without inserting synthetic PCM. Call
    /// after closing the previous utterance over its retained audio only.
    fn reset_after_capture_gap(&mut self, start_sample: u64) -> FwResult<()> {
        if start_sample < self.end_sample() {
            return Err(FwError::ContractViolation(
                "capture discontinuity moved the session clock backwards".to_owned(),
            ));
        }
        let next_epoch = self.context_epoch.checked_add(1).ok_or_else(|| {
            FwError::ContractViolation("capture continuity epoch overflow".to_owned())
        })?;
        self.samples.clear();
        self.trimmed = start_sample;
        self.committed_through = start_sample;
        self.current_utterance_text.clear();
        self.prev_utterance_tail = None;
        self.context_epoch = next_epoch;
        Ok(())
    }

    /// The current decode window (the whole buffer).
    #[must_use]
    pub fn window(&self) -> &[f32] {
        &self.samples
    }

    /// The decode window starting at an absolute session time (clamped to
    /// the buffered range). The driver slices each utterance's decodes to
    /// the utterance span so the keep-back / min-tail audio retained from
    /// the PREVIOUS utterance is never re-transcribed — the first live
    /// session showed exactly that seam duplication (text from utterance
    /// N-1 reappearing in N's transcript) when decoding the whole buffer.
    #[must_use]
    pub fn window_from(&self, session_sec: f64) -> &[f32] {
        self.window_between(session_sec, self.session_duration_sec())
            .samples
    }

    /// Select only the retained audio in the requested session interval.
    /// A VAD endpoint can lie inside the latest capture block, before later
    /// speech in that same block. Neither lane may decode beyond that edge.
    /// Reversed or fully trimmed intervals are empty, never a later tail.
    fn window_between(&self, from_sec: f64, through_sec: f64) -> SessionWindow<'_> {
        let buffer_end = self.trimmed + self.samples.len() as u64;
        let start_sample =
            (seconds_to_samples(from_sec.max(0.0)) as u64).clamp(self.trimmed, buffer_end);
        let end_sample =
            (seconds_to_samples(through_sec.max(0.0)) as u64).clamp(start_sample, buffer_end);
        let start = (start_sample - self.trimmed) as usize;
        let end = (end_sample - self.trimmed) as usize;
        SessionWindow {
            samples: &self.samples[start..end],
            start_sample,
            end_sample,
        }
    }

    /// Buffered audio duration in seconds.
    #[must_use]
    pub fn buffer_sec(&self) -> f64 {
        samples_to_seconds(self.samples.len() as u64)
    }

    /// Session time of the START of the buffer (how much audio has been
    /// trimmed since session start).
    #[must_use]
    pub fn session_offset_sec(&self) -> f64 {
        samples_to_seconds(self.trimmed)
    }

    /// Absolute session timeline end, including skipped capture intervals.
    #[must_use]
    pub fn session_duration_sec(&self) -> f64 {
        samples_to_seconds(self.end_sample())
    }

    fn received_audio_sec(&self) -> f64 {
        samples_to_seconds(self.received_samples)
    }

    fn end_sample(&self) -> u64 {
        self.trimmed + self.samples.len() as u64
    }

    /// Map a buffer-relative time (e.g. a segment timestamp from decoding
    /// [`Self::window`]) to absolute session time.
    #[must_use]
    pub fn session_time_of(&self, window_relative_sec: f64) -> f64 {
        self.session_offset_sec() + window_relative_sec
    }

    /// Largest buffered length observed, in seconds (for `session_stats`).
    #[must_use]
    pub fn high_water_sec(&self) -> f64 {
        samples_to_seconds(self.high_water_samples as u64)
    }

    /// Count of forced trims (for `session_stats`).
    #[must_use]
    pub fn forced_trims(&self) -> u64 {
        self.forced_trims
    }

    // -- committed watermark + trimming ------------------------------------

    /// Advance the committed watermark to an absolute session time (from the
    /// emission policy's last committed word boundary). Monotonic: earlier
    /// values are ignored; values beyond buffered audio are clamped.
    pub fn set_committed_through(&mut self, session_sec: f64) {
        let sample = seconds_to_samples(session_sec.max(0.0)) as u64;
        let end = self.trimmed + self.samples.len() as u64;
        self.committed_through = self.committed_through.max(sample.min(end));
    }

    /// Trim audio before the committed watermark minus the keep-back margin.
    /// Call ONLY between decodes (never mid-decode). Respects the minimum
    /// tail retention. Returns seconds trimmed.
    pub fn trim_to_committed(&mut self) -> f64 {
        let keep_back = seconds_to_samples(self.cfg.keep_back_sec) as u64;
        let target_start = self.committed_through.saturating_sub(keep_back);
        self.trim_front_to(target_start)
    }

    /// Split an open utterance before cap enforcement discards any audio
    /// needed by the endpoint or its full-utterance confirmation. Measure
    /// speech on the source sample clock so fast replay and a stalled input
    /// have the same boundaries as a live microphone.
    fn utterance_limit(
        &self,
        start_sec: f64,
        max_utterance_sec: f64,
    ) -> Option<UtteranceEndReason> {
        let end = self.trimmed + self.samples.len() as u64;
        let frames = end.saturating_sub(seconds_to_samples(start_sec) as u64);
        if frames >= seconds_to_samples(max_utterance_sec).max(1) as u64 {
            Some(UtteranceEndReason::Timeout)
        } else if frames > seconds_to_samples(self.cfg.max_buffer_sec) as u64 {
            Some(UtteranceEndReason::MaxLen)
        } else {
            None
        }
    }

    /// Where to split an utterance that has reached its limit. The limit
    /// itself usually falls inside a word, and then neither decode hears that
    /// word whole (bd-51u0). Take the middle of the quietest 100 ms in the
    /// last quarter of the utterance instead, at most 3 s back, and never
    /// before the end of the text already committed.
    fn split_point_sec(&self, utterance_t0: f64, committed_end_sec: f64) -> f64 {
        let end = self.session_duration_sec();
        let search_sec = ((end - utterance_t0) / 4.0).min(3.0);
        let recent = self.window_between((end - search_sec).max(committed_end_sec), end);
        crate::audio::quietest_moment(recent.samples).map_or(end, |middle| {
            samples_to_seconds(recent.start_sample + middle as u64)
        })
    }

    /// Enforce the buffer cap by force-trimming from the front when the
    /// policy cannot commit (pathological continuous speech). Returns the
    /// forced-trim report when a trim happened; the driver must surface it.
    pub fn enforce_cap(&mut self) -> Option<ForcedTrim> {
        let cap = seconds_to_samples(self.cfg.max_buffer_sec);
        if self.samples.len() <= cap {
            return None;
        }
        let excess = (self.samples.len() - cap) as u64;
        let target_start = self.trimmed + excess;
        let dropped = self.trim_front_to(target_start);
        if dropped > 0.0 {
            self.forced_trims += 1;
            // Audio ahead of the watermark was dropped: move the watermark up
            // so later trims/mappings stay consistent (the text for this
            // audio comes from the last partial — degraded but honest).
            self.committed_through = self.committed_through.max(self.trimmed);
            Some(ForcedTrim {
                dropped_sec: dropped,
            })
        } else {
            None
        }
    }

    /// Trim the buffer front so it starts at absolute sample
    /// `target_start`, clamped by the minimum-tail retention. Returns
    /// seconds trimmed.
    fn trim_front_to(&mut self, target_start: u64) -> f64 {
        let min_tail = seconds_to_samples(self.cfg.min_tail_sec);
        let end = self.trimmed + self.samples.len() as u64;
        // Never trim into the minimum retained tail.
        let max_start = end.saturating_sub(min_tail as u64);
        let new_start = target_start.min(max_start);
        if new_start <= self.trimmed {
            return 0.0;
        }
        let drop = (new_start - self.trimmed) as usize;
        self.samples.drain(..drop); // memmove; capacity preserved
        self.trimmed = new_start;
        samples_to_seconds(drop as u64)
    }

    // -- prompt carry -------------------------------------------------------

    /// Record committed text (a delta) for the current utterance.
    pub fn append_committed_text(&mut self, text: &str) {
        if self.cfg.prompt_carry && !text.is_empty() {
            if !self.current_utterance_text.is_empty()
                && !self.current_utterance_text.ends_with(' ')
            {
                self.current_utterance_text.push(' ');
            }
            self.current_utterance_text.push_str(text);
        }
    }

    /// Carry the same source-preserving bytes that the live delta emitted.
    fn append_committed_delta(&mut self, delta: &str) {
        if self.cfg.prompt_carry {
            self.current_utterance_text.push_str(delta);
        }
    }

    /// Close the current utterance: its committed tail becomes the seed for
    /// the next utterance's prompt (cross-utterance carry, bd-rt-buffer
    /// polish item 1).
    pub fn end_utterance(&mut self) {
        if !self.cfg.prompt_carry {
            self.current_utterance_text.clear();
            return;
        }
        let text = std::mem::take(&mut self.current_utterance_text);
        let tail = word_boundary_tail(&text, self.cfg.cross_utterance_tail_chars);
        if !tail.is_empty() {
            self.prev_utterance_tail = Some(tail.to_owned());
        }
    }

    /// The decoder prompt for the next step decode: previous-utterance tail
    /// plus the current utterance's committed text, front-truncated to the
    /// configured cap (oldest text drops first). `None` when carry is
    /// disabled or there is nothing to carry.
    #[must_use]
    pub fn prompt(&self) -> Option<String> {
        if !self.cfg.prompt_carry {
            return None;
        }
        let mut assembled = String::new();
        if let Some(tail) = &self.prev_utterance_tail {
            assembled.push_str(tail);
            if !self.current_utterance_text.is_empty() && !assembled.ends_with(' ') {
                assembled.push(' ');
            }
        }
        assembled.push_str(&self.current_utterance_text);
        if assembled.trim().is_empty() {
            return None;
        }
        Some(front_truncate_at_word(&assembled, self.cfg.prompt_cap_chars).to_owned())
    }

    /// The prompt as it stood when the open utterance began. A decode that
    /// covers the utterance from its start must not be told its own words.
    fn utterance_prompt(&self) -> Option<String> {
        self.prev_utterance_tail
            .as_deref()
            .filter(|tail| self.cfg.prompt_carry && !tail.trim().is_empty())
            .map(|tail| front_truncate_at_word(tail, self.cfg.prompt_cap_chars).to_owned())
    }
}

// -- helpers ----------------------------------------------------------------

fn seconds_to_samples(sec: f64) -> usize {
    (sec * SAMPLE_RATE as f64).round() as usize
}

fn samples_to_seconds(samples: u64) -> f64 {
    samples as f64 / SAMPLE_RATE as f64
}

/// The last at-most-`cap` characters of `text`, starting at a word boundary
/// where possible.
fn word_boundary_tail(text: &str, cap: usize) -> &str {
    let trimmed = text.trim();
    if trimmed.chars().count() <= cap {
        return trimmed;
    }
    // Find the byte index `cap` characters from the end.
    let start_char = trimmed.chars().count() - cap;
    let mut byte = 0;
    for (count, (idx, _)) in trimmed.char_indices().enumerate() {
        if count == start_char {
            byte = idx;
            break;
        }
    }
    let slice = &trimmed[byte..];
    // Advance to the next word boundary so we never start mid-word.
    match slice.find(' ') {
        Some(space) => slice[space..].trim_start(),
        None => slice,
    }
}

/// Front-truncate to at most `cap` characters, preferring a word boundary.
fn front_truncate_at_word(text: &str, cap: usize) -> &str {
    word_boundary_tail(text, cap)
}

// ---------------------------------------------------------------------------
// bd-rt-vad-stream-ulp5: StreamingVad — causal VAD for the live driver
//
// The batch VAD derives its activity threshold from GLOBAL whole-file RMS
// statistics (orchestrator vad_energy_detect_with_analysis) — impossible for
// a stream. This is the causal replacement: a per-frame adaptive energy
// pre-gate (running noise floor + relative dB gate) feeding a
// neural second tier ([`VoiceClassifier`]; the earshot tier was EVALUATED
// and REJECTED — see the ignored `earshot_eval_*` tests and the bead close
// comment: it passes loud harmonic music at every usable threshold).
// Energy-only is the shipped v1; the trait seam stays for future
// classifiers.
//
// TIME BASES (bd-rt-vad-stream polish item 2): 20 ms frames = 320 samples
// @16 kHz = one encoder frame (2 mel hops). This module is the single
// authority for VAD frame math; AlignAtt frames and mel frames land on the
// same 20 ms grid.
// ---------------------------------------------------------------------------

/// VAD frame length: 20 ms at 16 kHz — aligned with encoder frames (2 mel
/// hops of 160 samples). Single authority for the 20 ms grid.
pub const VAD_FRAME_SAMPLES: usize = SAMPLE_RATE / 50;

/// Convert a VAD frame index to seconds on the session clock.
#[must_use]
pub fn vad_frame_to_sec(frame: u64) -> f64 {
    frame as f64 * VAD_FRAME_SAMPLES as f64 / SAMPLE_RATE as f64
}

/// Optional second-tier voice classifier (the earshot seam). Runs only on
/// frames that pass the energy pre-gate; returning `false` vetoes them.
pub trait VoiceClassifier: Send {
    fn is_voice(&mut self, frame: &[f32]) -> bool;
}

/// Configuration for [`StreamingVad`]. Defaults match the driver CLI
/// defaults (`--vad-min-speech-ms 250`, `--vad-endpoint-ms 600`,
/// `--vad-gate-db 9` — renamed from --vad-threshold to avoid the semantic
/// collision with transcribe's flag).
#[derive(Debug, Clone)]
pub struct StreamingVadConfig {
    /// Voiced audio required before an utterance opens, counted within a
    /// window twice as long (so brief inter-syllable dips do not reset it).
    pub min_speech_ms: u64,
    /// Sustained silence that closes an utterance.
    pub endpoint_ms: u64,
    /// Energy gate: frame must exceed the running noise floor by this many
    /// dB to count as voiced.
    pub gate_db: f64,
    /// Pre-onset audio attributed to the utterance (ring lookback).
    pub pre_pad_ms: u64,
    /// Absolute floor: frames below this dBFS never count as voiced
    /// (guards digital silence from gate-relative false positives).
    pub min_voice_dbfs: f64,
    /// Noise-floor upward drift while NOT in speech (fast re-adaptation to
    /// louder environments), dB per second.
    pub floor_rise_db_per_sec_silence: f64,
    /// Noise-floor upward drift while IN speech, dB per second. Default
    /// equals the silence rate: real speech is protected by the INSTANT
    /// downward floor reset on inter-word dips (which re-anchor the floor
    /// every few hundred ms), while steady tones (fans, hums) that opened a
    /// false utterance get reclassified as floor within ~2-3 s and the
    /// endpoint machinery closes it — the desired discriminator. Lower this
    /// only for sustained-tone speech (singing), at the cost of slower
    /// hum recovery.
    pub floor_rise_db_per_sec_speech: f64,
}

impl Default for StreamingVadConfig {
    fn default() -> Self {
        Self {
            min_speech_ms: 250,
            endpoint_ms: 600,
            gate_db: 9.0,
            pre_pad_ms: 200,
            min_voice_dbfs: -55.0,
            floor_rise_db_per_sec_silence: 10.0,
            floor_rise_db_per_sec_speech: 10.0,
        }
    }
}

/// An edge event from the VAD state machine, on the session clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VadEdge {
    /// Sustained speech confirmed. `t_sec` is the utterance start: first
    /// voiced frame minus pre-pad (clamped to the previous endpoint).
    SpeechStarted { t_sec: f64 },
    /// Sustained silence after speech. `t_sec` is the end of the last
    /// voiced frame.
    Endpoint { t_sec: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VadState {
    Silence,
    Speech,
}

/// Causal streaming VAD: push 16 kHz mono samples, receive edge events.
/// Costs a handful of arithmetic ops per sample (<< 1 ms per driver step).
pub struct StreamingVad {
    cfg: StreamingVadConfig,
    classifier: Option<Box<dyn VoiceClassifier>>,
    /// Partial frame carried across pushes.
    partial: Vec<f32>,
    /// Absolute origin of this contiguous island; it need not align to the
    /// 320-sample VAD grid of the preceding island.
    origin_sample: u64,
    /// Complete frames consumed within this contiguous island.
    frames: u64,
    state: VadState,
    /// Running noise floor estimate, dBFS.
    noise_floor_db: f64,
    /// Voiced frame indices inside the onset window (silence state only).
    ///
    /// Speech opens once `min_speech_ms` worth of voiced frames fall within a
    /// window twice that long. Requiring an unbroken run instead let ordinary
    /// inter-syllable dips just under the gate reset onset over and over, so
    /// whole spoken phrases never opened an utterance and were silently lost
    /// (JFK 5.5-6.9 s, "what your country can do"); a density window still
    /// rejects sparse transients such as keystrokes.
    onset_window: std::collections::VecDeque<u64>,
    /// Unvoiced frames since the last voiced frame (in Speech state).
    unvoiced_run: u32,
    /// Frame AFTER the last voiced frame (end of voiced audio).
    last_voiced_end: u64,
    /// Session time before which a new utterance's pre-pad may not reach
    /// (the previous endpoint).
    floor_time_sec: f64,
    /// Frames rejected by the second-tier classifier (for stats/eval).
    classifier_vetoes: u64,
}

impl std::fmt::Debug for StreamingVad {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingVad")
            .field("state", &self.state)
            .field("frames", &self.frames)
            .field("noise_floor_db", &self.noise_floor_db)
            .finish_non_exhaustive()
    }
}

impl StreamingVad {
    #[must_use]
    pub fn new(cfg: StreamingVadConfig) -> Self {
        Self {
            cfg,
            classifier: None,
            partial: Vec::with_capacity(VAD_FRAME_SAMPLES),
            origin_sample: 0,
            frames: 0,
            state: VadState::Silence,
            noise_floor_db: -70.0,
            onset_window: std::collections::VecDeque::new(),
            unvoiced_run: 0,
            last_voiced_end: 0,
            floor_time_sec: 0.0,
            classifier_vetoes: 0,
        }
    }

    /// Attach the optional second-tier classifier (earshot seam).
    pub fn with_classifier(mut self, classifier: Box<dyn VoiceClassifier>) -> Self {
        self.classifier = Some(classifier);
        self
    }

    fn reset_at_sample(&mut self, origin_sample: u64) {
        self.partial.clear();
        self.origin_sample = origin_sample;
        self.frames = 0;
        self.state = VadState::Silence;
        self.noise_floor_db = -70.0;
        self.onset_window.clear();
        self.unvoiced_run = 0;
        self.last_voiced_end = 0;
        self.floor_time_sec = samples_to_seconds(origin_sample);
    }

    fn frame_time_sec(&self, frame: u64) -> f64 {
        samples_to_seconds(self.origin_sample + frame * VAD_FRAME_SAMPLES as u64)
    }

    /// Whether the machine currently considers speech open.
    #[must_use]
    pub fn in_speech(&self) -> bool {
        self.state == VadState::Speech
    }

    /// Current noise-floor estimate (dBFS), for logging/diagnostics.
    #[must_use]
    pub fn noise_floor_db(&self) -> f64 {
        self.noise_floor_db
    }

    /// Frames vetoed by the second-tier classifier (for stats).
    #[must_use]
    pub fn classifier_vetoes(&self) -> u64 {
        self.classifier_vetoes
    }

    /// Push new session audio (16 kHz mono, any chunk size); returns edge
    /// events in order. Chunk-size invariant: identical audio in different
    /// split points yields identical edges.
    pub fn push(&mut self, samples: &[f32]) -> Vec<VadEdge> {
        let mut edges = Vec::new();
        let mut rest = samples;
        // Complete a carried partial frame first.
        if !self.partial.is_empty() {
            let need = VAD_FRAME_SAMPLES - self.partial.len();
            let take = need.min(rest.len());
            self.partial.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            if self.partial.len() == VAD_FRAME_SAMPLES {
                let frame = std::mem::take(&mut self.partial);
                self.step_frame(&frame, &mut edges);
            }
        }
        let whole = rest.len() - rest.len() % VAD_FRAME_SAMPLES;
        for frame in rest[..whole].as_chunks::<VAD_FRAME_SAMPLES>().0 {
            self.step_frame(frame, &mut edges);
        }
        self.partial.extend_from_slice(&rest[whole..]);
        edges
    }

    fn step_frame(&mut self, frame: &[f32], edges: &mut Vec<VadEdge>) {
        let frame_index = self.frames;
        self.frames += 1;

        let rms_db = frame_dbfs(frame);
        // Noise floor: instant drop to quieter frames; bounded upward drift
        // whose rate depends on state (fast in silence, slow in speech).
        if rms_db < self.noise_floor_db {
            self.noise_floor_db = rms_db.max(-90.0);
        } else {
            let rate = if self.state == VadState::Speech {
                self.cfg.floor_rise_db_per_sec_speech
            } else {
                self.cfg.floor_rise_db_per_sec_silence
            };
            self.noise_floor_db += rate * (VAD_FRAME_SAMPLES as f64 / SAMPLE_RATE as f64);
        }

        let mut voiced =
            rms_db > self.noise_floor_db + self.cfg.gate_db && rms_db > self.cfg.min_voice_dbfs;
        if voiced
            && let Some(classifier) = self.classifier.as_mut()
            && !classifier.is_voice(frame)
        {
            voiced = false;
            self.classifier_vetoes += 1;
        }

        if voiced {
            self.last_voiced_end = frame_index + 1;
        }

        match self.state {
            VadState::Silence => {
                let needed_frames = self.cfg.min_speech_ms.div_ceil(20);
                let window_frames = needed_frames.saturating_mul(2).max(1);
                if voiced {
                    self.onset_window.push_back(frame_index);
                }
                while self
                    .onset_window
                    .front()
                    .is_some_and(|&first| frame_index - first >= window_frames)
                {
                    self.onset_window.pop_front();
                }
                if voiced && self.onset_window.len() as u64 >= needed_frames {
                    let start = self.onset_window.front().copied().unwrap_or(frame_index);
                    self.state = VadState::Speech;
                    self.unvoiced_run = 0;
                    let pre_pad_sec = self.cfg.pre_pad_ms as f64 / 1000.0;
                    let t = (self.frame_time_sec(start) - pre_pad_sec).max(self.floor_time_sec);
                    edges.push(VadEdge::SpeechStarted { t_sec: t });
                    self.onset_window.clear();
                }
            }
            VadState::Speech => {
                if voiced {
                    self.unvoiced_run = 0;
                } else {
                    self.unvoiced_run += 1;
                    if u64::from(self.unvoiced_run) * 20 >= self.cfg.endpoint_ms {
                        self.state = VadState::Silence;
                        let t = self.frame_time_sec(self.last_voiced_end);
                        self.floor_time_sec = t;
                        edges.push(VadEdge::Endpoint { t_sec: t });
                        self.onset_window.clear();
                        self.unvoiced_run = 0;
                    }
                }
            }
        }
    }
}

/// Frame RMS level in dBFS (f32 full scale = 0 dBFS).
fn frame_dbfs(frame: &[f32]) -> f64 {
    let mean_sq = frame
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / frame.len() as f64;
    if mean_sq <= 1e-12 {
        return -120.0;
    }
    10.0 * mean_sq.log10()
}

// ---------------------------------------------------------------------------
// bd-rt-listen-cmd-i48i: the live driver — `fw robot listen`
//
// A deliberately boring, single-threaded loop composing the tested pieces:
// capture -> resample -> SessionBuffer -> StreamingVad -> step decode ->
// EmissionPolicy -> NDJSON events. It bypasses the 10-stage orchestrator on
// purpose (path-typed stages + fixed wall-clock budgets are structurally
// wrong for an unbounded session; decided in the epic, do not relitigate).
// Every piece of intelligence lives behind a trait (capture source, policy,
// VAD) so it is unit-testable and swappable.
//
// v1 scope notes (staged landing, each with its owning bead):
// - Emission policy: built-in `endpoint-commit` bootstrap (partials each
//   step, one committed delta at utterance close). AlignAtt
//   (bd-rt-alignatt-fry9) and LocalAgreement (bd-rt-local-agreement-l5x8)
//   plug into `EmissionPolicy` and flip the default when they land.
// - Confirm lane (bd-rt-confirm-lane-3okr) and persistence
//   (bd-rt-persist-a66y) attach at the utterance_end seam below; the
//   `--quality-model` / `--db` flags land WITH those beads.
// ---------------------------------------------------------------------------

use crate::error::{FwError, FwResult};
pub use crate::live_policy::AlignAttGrain;
use crate::robot::{self, ListenSessionInfo, ListenSessionStats, UtteranceEndReason};

/// Where the session's audio comes from.
#[derive(Debug, Clone)]
pub enum ListenSource {
    /// Live microphone: cpal primary, ffmpeg fallback (with a warning).
    Mic {
        device: Option<String>,
        backend: CaptureBackend,
    },
    /// Raw PCM on stdin (`--source stdin-pcm`) — the composable path.
    StdinPcm {
        format: crate::capture::PcmFormat,
        sample_rate: u32,
        channels: u16,
    },
    /// Framed v1 mu-law TTY audio, decoded incrementally from stdin.
    TtyAudio {
        /// Reject transport EOF unless a valid session_close was received.
        require_session_close: bool,
    },
    /// Replay WAV, MP3, M4A/AAC, FLAC, or Ogg audio, paced or as-fast-as-possible.
    FileReplay {
        path: std::path::PathBuf,
        realtime_pace: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureBackend {
    Auto,
    Cpal,
    Ffmpeg,
}

impl ListenSource {
    fn is_unpaced_replay(&self) -> bool {
        matches!(
            self,
            Self::FileReplay {
                realtime_pace: false,
                ..
            }
        )
    }

    /// The fixture reader can deliver a whole recording before one real-time
    /// step has elapsed. Its decode deadlines follow the resampled audio
    /// consumed. Real-time captures keep their completion-based wall clock.
    fn step_elapsed(&self, wall: std::time::Duration, audio_sec: f64) -> std::time::Duration {
        if self.is_unpaced_replay() {
            std::time::Duration::from_secs_f64(audio_sec)
        } else {
            wall
        }
    }
}

/// A decode deadline can expire while a mic or pipe has supplied no new
/// samples. Re-decoding that same audio would let LocalAgreement use a
/// hypothesis as its own independent confirmation.
#[derive(Default)]
struct LiveStepSchedule {
    deadline: std::time::Duration,
    last_audio_end: u64,
}

impl LiveStepSchedule {
    fn capture_wait(&self, now: std::time::Duration, audio_end: u64) -> std::time::Duration {
        let poll = std::time::Duration::from_millis(100);
        if audio_end <= self.last_audio_end {
            // Capture returns as soon as data arrives. Give it time to wait
            // even when the wall-clock deadline is already in the past.
            poll
        } else {
            self.deadline.saturating_sub(now).min(poll)
        }
    }

    fn due(&self, now: std::time::Duration, audio_end: u64) -> bool {
        now >= self.deadline && audio_end > self.last_audio_end
    }

    fn advance(&mut self, now: std::time::Duration, audio_end: u64, step_ms: u64) {
        self.last_audio_end = audio_end;
        self.deadline = now + std::time::Duration::from_millis(step_ms);
    }
}

/// Validate the ordered native-frame clock before admitting PCM or a loss
/// marker. Capture telemetry alone cannot move this cursor.
fn capture_read_end(
    read: &crate::capture::CaptureRead,
    native_cursor: u64,
    capacity_frames: usize,
) -> FwResult<u64> {
    if read.frames > capacity_frames {
        return Err(FwError::ContractViolation(
            "capture source returned more frames than the supplied buffer".to_owned(),
        ));
    }
    if let Some(gap) = read.discontinuity {
        if read.frames != 0 || read.ended {
            return Err(FwError::ContractViolation(
                "capture discontinuity must be a separate nonterminal read".to_owned(),
            ));
        }
        if gap.start_frame != native_cursor || gap.end_frame <= gap.start_frame {
            return Err(FwError::ContractViolation(
                "capture discontinuity does not follow the admitted native-frame cursor".to_owned(),
            ));
        }
        return Ok(gap.end_frame);
    }
    let frames = u64::try_from(read.frames).map_err(|_| {
        FwError::ContractViolation("capture frame count exceeds the session clock".to_owned())
    })?;
    native_cursor
        .checked_add(frames)
        .ok_or_else(|| FwError::ContractViolation("capture native-frame clock overflow".to_owned()))
}

/// Stop new input once, then continue pulling the producer's accepted frames
/// and loss markers. File readers stop at their current position.
#[derive(Default)]
struct ListenCaptureDrain {
    deadline: Option<std::time::Instant>,
}

impl ListenCaptureDrain {
    fn stop(
        &mut self,
        source: &mut dyn crate::capture::CaptureSource,
        endpoint_budget_ms: impl FnOnce() -> u64,
    ) -> FwResult<()> {
        if self.deadline.is_none() {
            self.deadline = Some(
                std::time::Instant::now() + std::time::Duration::from_millis(endpoint_budget_ms()),
            );
            source.stop()?;
        }
        Ok(())
    }

    fn read(
        &mut self,
        source: &mut dyn crate::capture::CaptureSource,
        raw: &mut [f32],
        wait: std::time::Duration,
        request_stop: bool,
        endpoint_budget_ms: impl FnOnce() -> u64,
    ) -> FwResult<crate::capture::CaptureRead> {
        use std::time::{Duration, Instant};
        if request_stop {
            self.stop(source, endpoint_budget_ms)?;
        }
        let wait = self.deadline.map_or(wait, |deadline| {
            deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(10))
        });
        let read = source.read(raw, wait)?;
        if read.frames == 0
            && !read.ended
            && read.discontinuity.is_none()
            && self
                .deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return Err(FwError::ContractViolation(
                "stopped capture failed to reach end of stream".to_owned(),
            ));
        }
        Ok(read)
    }
}

/// Full session configuration (CLI flags marshal into this).
#[derive(Debug, Clone)]
pub struct ListenConfig {
    pub source: ListenSource,
    /// Fast model spec; `None` = language-keyed default (en => tiny.en,
    /// otherwise multilingual tiny; bd-rt-model-provision contract).
    pub fast_model: Option<String>,
    /// Native phrase-continuation bias shared by fast and confirmation lanes.
    pub custom_vocab: Option<crate::native_engine::tokenizer::CustomVocabulary>,
    pub language: Option<String>,
    /// Translate source speech to English on both decoding lanes.
    pub translate: bool,
    pub step_ms: u64,
    pub buffer: SessionBufferConfig,
    pub vad: StreamingVadConfig,
    pub vad_enabled: bool,
    pub max_seconds: f64,
    pub max_utterance_sec: f64,
    pub emit_partials: bool,
    pub stats_interval_sec: f64,
    pub capture_buffer_sec: f64,
    pub policy: ListenPolicy,
    pub alignatt_holdback_ms: u64,
    /// Opt-in word commits use DTW boundaries in addition to attention taps.
    pub alignatt_grain: AlignAttGrain,
    /// bd-rt-adaptive-contract-yw68: enable the two adaptive controllers
    /// (`--adaptive`). Default OFF; flipping the default later requires
    /// harness evidence per ledger discipline.
    pub adaptive_controllers: bool,
    /// Confirm-lane quality model (bd-rt-confirm-lane-3okr).
    pub quality_model: QualityModelSetting,
    /// Max unconfirmed jobs before the oldest is dropped (`confirm_lag`
    /// warning). Live output never blocks on the quality lane.
    pub confirm_queue_bound: usize,
    /// Seconds the session-end path waits for in-flight confirms before
    /// abandoning them with a `confirm_drain_timeout` warning.
    pub confirm_drain_sec: f64,
    /// Explicitly enabled, session-continuous native speaker activity.
    /// The speaker timeline is independent of fast/quality transcript text.
    pub diarization: Option<crate::listen_diarization::ListenDiarizationConfig>,
    /// Persist the session to SQLite at utterance granularity
    /// (bd-rt-persist-a66y). Library default OFF; the CLI turns it on
    /// unless `--no-persist` (mirrors the batch transcribe flag).
    pub persist: bool,
    /// Database file for the persistence sink (canonical default:
    /// `.franken_whisper/storage.sqlite3`, same as batch/sync tooling).
    pub db_path: std::path::PathBuf,
}

/// Rolling buffers are a latency/backpressure tool, not session retention.
/// Five minutes is already ten times the CLI capture default and keeps a bad
/// agent-supplied value from becoming an unbounded allocation request.
const MAX_LIVE_BUFFER_SEC: f64 = 300.0;
const MAX_LISTEN_STEP_MS: u64 = 60_000;
const MAX_LIVE_BUFFER_MS: u64 = MAX_LIVE_BUFFER_SEC as u64 * 1_000;
const MAX_CONFIRM_QUEUE_BOUND: usize = 64;
/// VAD dB controls outside this envelope have no physical meaning for f32 PCM
/// and can make otherwise finite downstream additions overflow to infinity.
const MAX_ABS_VAD_DB: f64 = 1_000.0;
const MAX_VAD_FLOOR_RISE_DB_PER_SEC: f64 = 1_000.0;
/// A quality-lane drain is deliberately bounded. Larger waits turn terminal
/// cleanup into an operational hang and can exceed platform `Instant` ranges.
const MAX_CONFIRM_DRAIN_SEC: f64 = 3_600.0;

fn invalid_listen_config(field: &str, requirement: &str) -> FwError {
    FwError::InvalidRequest(format!("listen configuration `{field}` {requirement}"))
}

fn require_finite(field: &str, value: f64) -> FwResult<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(invalid_listen_config(field, "must be finite"))
    }
}

fn require_nonnegative_finite(field: &str, value: f64) -> FwResult<()> {
    require_finite(field, value)?;
    if value >= 0.0 {
        Ok(())
    } else {
        Err(invalid_listen_config(field, "must be nonnegative"))
    }
}

fn require_positive_bounded(field: &str, value: f64, maximum: f64) -> FwResult<()> {
    require_finite(field, value)?;
    if value > 0.0 && value <= maximum {
        Ok(())
    } else {
        Err(invalid_listen_config(
            field,
            &format!("must be greater than zero and at most {maximum} seconds"),
        ))
    }
}

impl ListenConfig {
    /// Validate the complete live-session numeric contract before model
    /// resolution, capture startup, persistence, or event emission.
    pub fn validate(&self) -> FwResult<()> {
        let _ = crate::native_engine::tokenizer::requested_language_code(self.language.as_deref())?;
        if let Some(diarization) = &self.diarization {
            diarization.validate()?;
        }
        if self.alignatt_grain == AlignAttGrain::Word && self.policy != ListenPolicy::AlignAtt {
            return Err(invalid_listen_config(
                "alignatt_grain",
                "word grain requires the alignatt policy",
            ));
        }
        if self.step_ms == 0 || self.step_ms > MAX_LISTEN_STEP_MS {
            return Err(invalid_listen_config(
                "step_ms",
                &format!("must be in 1..={MAX_LISTEN_STEP_MS} milliseconds"),
            ));
        }

        require_positive_bounded(
            "buffer.max_buffer_sec",
            self.buffer.max_buffer_sec,
            MAX_LIVE_BUFFER_SEC,
        )?;
        require_nonnegative_finite("buffer.keep_back_sec", self.buffer.keep_back_sec)?;
        require_nonnegative_finite("buffer.min_tail_sec", self.buffer.min_tail_sec)?;
        if self.buffer.keep_back_sec > self.buffer.max_buffer_sec {
            return Err(invalid_listen_config(
                "buffer.keep_back_sec",
                "must not exceed buffer.max_buffer_sec",
            ));
        }
        if self.buffer.min_tail_sec > self.buffer.max_buffer_sec {
            return Err(invalid_listen_config(
                "buffer.min_tail_sec",
                "must not exceed buffer.max_buffer_sec",
            ));
        }

        if self.vad.min_speech_ms == 0 || self.vad.min_speech_ms > MAX_LIVE_BUFFER_MS {
            return Err(invalid_listen_config(
                "vad.min_speech_ms",
                &format!("must be in 1..={MAX_LIVE_BUFFER_MS} milliseconds"),
            ));
        }
        if self.vad.endpoint_ms == 0 || self.vad.endpoint_ms > MAX_LIVE_BUFFER_MS {
            return Err(invalid_listen_config(
                "vad.endpoint_ms",
                &format!("must be in 1..={MAX_LIVE_BUFFER_MS} milliseconds"),
            ));
        }
        if self.vad.pre_pad_ms > MAX_LIVE_BUFFER_MS {
            return Err(invalid_listen_config(
                "vad.pre_pad_ms",
                &format!("must be at most {MAX_LIVE_BUFFER_MS} milliseconds"),
            ));
        }
        require_finite("vad.gate_db", self.vad.gate_db)?;
        if self.vad.gate_db.abs() > MAX_ABS_VAD_DB {
            return Err(invalid_listen_config(
                "vad.gate_db",
                &format!("must be within +/-{MAX_ABS_VAD_DB} dB"),
            ));
        }
        require_finite("vad.min_voice_dbfs", self.vad.min_voice_dbfs)?;
        if self.vad.min_voice_dbfs.abs() > MAX_ABS_VAD_DB {
            return Err(invalid_listen_config(
                "vad.min_voice_dbfs",
                &format!("must be within +/-{MAX_ABS_VAD_DB} dBFS"),
            ));
        }
        require_nonnegative_finite(
            "vad.floor_rise_db_per_sec_silence",
            self.vad.floor_rise_db_per_sec_silence,
        )?;
        if self.vad.floor_rise_db_per_sec_silence > MAX_VAD_FLOOR_RISE_DB_PER_SEC {
            return Err(invalid_listen_config(
                "vad.floor_rise_db_per_sec_silence",
                &format!("must be at most {MAX_VAD_FLOOR_RISE_DB_PER_SEC} dB per second"),
            ));
        }
        require_nonnegative_finite(
            "vad.floor_rise_db_per_sec_speech",
            self.vad.floor_rise_db_per_sec_speech,
        )?;
        if self.vad.floor_rise_db_per_sec_speech > MAX_VAD_FLOOR_RISE_DB_PER_SEC {
            return Err(invalid_listen_config(
                "vad.floor_rise_db_per_sec_speech",
                &format!("must be at most {MAX_VAD_FLOOR_RISE_DB_PER_SEC} dB per second"),
            ));
        }

        require_nonnegative_finite("max_seconds", self.max_seconds)?;
        require_finite("max_utterance_sec", self.max_utterance_sec)?;
        if self.max_utterance_sec <= 0.0 {
            return Err(invalid_listen_config(
                "max_utterance_sec",
                "must be greater than zero",
            ));
        }
        require_nonnegative_finite("stats_interval_sec", self.stats_interval_sec)?;
        require_positive_bounded(
            "capture_buffer_sec",
            self.capture_buffer_sec,
            MAX_LIVE_BUFFER_SEC,
        )?;
        require_nonnegative_finite("confirm_drain_sec", self.confirm_drain_sec)?;
        if self.confirm_drain_sec > MAX_CONFIRM_DRAIN_SEC {
            return Err(invalid_listen_config(
                "confirm_drain_sec",
                &format!("must be at most {MAX_CONFIRM_DRAIN_SEC} seconds"),
            ));
        }
        if self.alignatt_holdback_ms > MAX_LIVE_BUFFER_MS {
            return Err(invalid_listen_config(
                "alignatt_holdback_ms",
                &format!("must be at most {MAX_LIVE_BUFFER_MS} milliseconds"),
            ));
        }
        if self.confirm_queue_bound == 0 || self.confirm_queue_bound > MAX_CONFIRM_QUEUE_BOUND {
            return Err(invalid_listen_config(
                "confirm_queue_bound",
                &format!("must be in 1..={MAX_CONFIRM_QUEUE_BOUND}"),
            ));
        }

        if let ListenSource::StdinPcm {
            sample_rate,
            channels,
            ..
        } = &self.source
        {
            if *sample_rate == 0 {
                return Err(invalid_listen_config(
                    "source.stdin.sample_rate",
                    "must be greater than zero",
                ));
            }
            if *channels == 0 {
                return Err(invalid_listen_config(
                    "source.stdin.channels",
                    "must be greater than zero",
                ));
            }
            crate::capture::capture_ring_capacity_samples(
                *sample_rate,
                *channels,
                self.capture_buffer_sec,
            )
            .map_err(|error| {
                invalid_listen_config("source.stdin.capture_ring", &format!("is unsafe: {error}"))
            })?;
            crate::capture::StreamingResampler::validate_config(
                *sample_rate,
                *channels,
                SAMPLE_RATE as u32,
            )
            .map_err(|error| {
                invalid_listen_config("source.stdin.resampler", &format!("is unsafe: {error}"))
            })?;
        }
        Ok(())
    }
}

/// `--quality-model` setting for the confirm lane (bd-rt-confirm-lane-3okr).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QualityModelSetting {
    /// Default product behavior: large-v3-turbo when its package is
    /// installed; lane disabled otherwise. Never downloads models.
    Auto,
    /// Explicit opt-out (`--quality-model none`).
    Disabled,
    /// Explicit model spec (`--quality-model <spec>`).
    Explicit(String),
}

/// Which emission policy drives commits (bd-rt-alignatt-fry9 owns the
/// default flip to AlignAtt).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListenPolicy {
    /// AlignAtt (default): attention-gated incremental commits.
    AlignAtt,
    /// Baseline: one commit per utterance at close.
    EndpointCommit,
    /// Fallback (bd-rt-local-agreement-l5x8): commit only what two
    /// consecutive decodes agree on. Model-agnostic; never the default.
    LocalAgreement,
    /// LocalAgreement using DTW word boundaries for intra-segment commits.
    LocalAgreementWord,
}

// ── bd-rt-adaptive-contract-yw68: adaptive controllers ──────────────────────
//
// Two knobs adapt, nothing else; both ship the full alien-artifact contract
// (state space, action space, loss, Beta posterior, Brier-scored calibration,
// deterministic fallback) by copying the shape of
// [`crate::speculation::SpeculationWindowController`]. Default OFF via
// [`ListenConfig::adaptive_controllers`].

pub(crate) const ADAPTIVE_STEP_MIN_MS: u64 = 200;
pub(crate) const ADAPTIVE_STEP_MAX_MS: u64 = 1000;
pub(crate) const ADAPTIVE_STEP_DELTA_MS: u64 = 50;
pub(crate) const ADAPTIVE_HOLDBACK_MIN_FRAMES: u32 = 5;
pub(crate) const ADAPTIVE_HOLDBACK_MAX_FRAMES: u32 = 25;
pub(crate) const ADAPTIVE_HOLDBACK_DELTA_FRAMES: u32 = 2;

/// One auditable controller decision (surfaced as a `listen.controller`
/// event and mirrored into the session-stats snapshot).
#[derive(Debug, Clone, serde::Serialize)]
pub struct AdaptiveControllerEntry {
    pub controller: &'static str,
    pub from: u64,
    pub to: u64,
    pub reason: String,
    pub brier: f64,
    pub observations: u64,
    pub fallback_active: bool,
}

/// Shared contract machinery: Brier-gated deterministic fallback.
const ADAPTIVE_BRIER_FALLBACK_THRESHOLD: f64 = 0.25;
const ADAPTIVE_MIN_CALIBRATION_SAMPLES: usize = 10;

/// Adaptive step-cadence controller.
///
/// State space: overrun posterior (decode latency exceeding the current
/// step budget) + Brier calibration. Action space: {keep, +50 ms, −50 ms}
/// within [200, 1000] ms. Loss: missed-tick rate (overruns) dominates;
/// staleness shrinks only when overruns are rare. Fallback: revert to the
/// configured `--step-ms` while calibration degrades.
pub struct AdaptiveStepController {
    configured_step_ms: u64,
    current_step_ms: u64,
    posterior: crate::speculation::BetaPosterior,
    calibration: crate::speculation::CalibrationTracker,
    observations: u64,
    pending_prediction: Option<f64>,
    fallback_active: bool,
    ledger: Vec<AdaptiveControllerEntry>,
}

const ADAPTIVE_MIN_OBS_BEFORE_ADAPT: u64 = 5;
const ADAPTIVE_GROW_OVERRUN_RATE: f64 = 0.5;
const ADAPTIVE_SHRINK_OVERRUN_RATE: f64 = 0.125;

impl AdaptiveStepController {
    #[must_use]
    pub fn new(configured_step_ms: u64) -> Self {
        Self {
            configured_step_ms,
            current_step_ms: configured_step_ms.clamp(ADAPTIVE_STEP_MIN_MS, ADAPTIVE_STEP_MAX_MS),
            posterior: crate::speculation::BetaPosterior::weakly_informative(),
            calibration: crate::speculation::CalibrationTracker::new(20),
            observations: 0,
            pending_prediction: None,
            fallback_active: false,
            ledger: Vec::new(),
        }
    }

    #[must_use]
    pub fn current_step_ms(&self) -> u64 {
        self.current_step_ms
    }

    #[must_use]
    pub fn fallback_active(&self) -> bool {
        self.fallback_active
    }

    #[must_use]
    pub fn ledger(&self) -> &[AdaptiveControllerEntry] {
        &self.ledger
    }

    /// Snapshot for `listen.session_stats`.
    #[must_use]
    pub fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "current": self.current_step_ms,
            "configured": self.configured_step_ms,
            "observations": self.observations,
            "brier": self.calibration.brier_score(),
            "overrun_rate": Self::event_rate(self.posterior.alpha, self.posterior.beta),
            "fallback_active": self.fallback_active,
        })
    }

    fn event_rate(alpha: f64, beta: f64) -> f64 {
        let total = alpha + beta - 4.0;
        if total > 0.0 {
            (alpha - 2.0) / total
        } else {
            0.0
        }
    }

    /// Called before each step decode: records the overrun prediction that
    /// [`Self::resolve_step`] scores against the measured latency.
    pub fn begin_step(&mut self) {
        self.pending_prediction = Some(self.posterior.mean());
    }

    /// Resolve the pending prediction with the step's decode latency and
    /// return a decision entry when the cadence changed.
    pub fn resolve_step(&mut self, elapsed_ms: f64) -> Option<AdaptiveControllerEntry> {
        let prediction = self.pending_prediction.take()?;
        let overran = elapsed_ms > self.current_step_ms as f64;
        self.calibration.record(prediction, overran);
        if overran {
            self.posterior.observe_correction();
        } else {
            self.posterior.observe_confirmation();
        }
        self.observations += 1;

        let brier = self.calibration.brier_score();
        let degraded = brier > ADAPTIVE_BRIER_FALLBACK_THRESHOLD
            && self.calibration.sample_count() >= ADAPTIVE_MIN_CALIBRATION_SAMPLES;
        if degraded {
            if !self.fallback_active || self.current_step_ms != self.configured_step_ms {
                self.fallback_active = true;
                return Some(self.entry(
                    self.current_step_ms,
                    self.configured_step_ms,
                    format!("brier={brier:.3}"),
                    brier,
                ));
            }
            return None;
        }
        // Calibration healthy again: release the fallback pin deterministically.
        if self.fallback_active {
            self.fallback_active = false;
        }

        if self.observations < ADAPTIVE_MIN_OBS_BEFORE_ADAPT {
            return None;
        }
        let rate = Self::event_rate(self.posterior.alpha, self.posterior.beta);
        if rate > ADAPTIVE_GROW_OVERRUN_RATE && self.current_step_ms < ADAPTIVE_STEP_MAX_MS {
            let to = (self.current_step_ms + ADAPTIVE_STEP_DELTA_MS).min(ADAPTIVE_STEP_MAX_MS);
            return Some(self.entry(
                self.current_step_ms,
                to,
                format!("overrun_rate={rate:.3}"),
                brier,
            ));
        }
        if rate < ADAPTIVE_SHRINK_OVERRUN_RATE && self.current_step_ms > ADAPTIVE_STEP_MIN_MS {
            let to = (self.current_step_ms - ADAPTIVE_STEP_DELTA_MS).max(ADAPTIVE_STEP_MIN_MS);
            return Some(self.entry(
                self.current_step_ms,
                to,
                format!("overrun_rate={rate:.3}"),
                brier,
            ));
        }
        None
    }

    fn entry(&mut self, from: u64, to: u64, reason: String, brier: f64) -> AdaptiveControllerEntry {
        self.current_step_ms = to;
        let entry = AdaptiveControllerEntry {
            controller: "step_ms",
            from,
            to,
            reason,
            brier,
            observations: self.observations,
            fallback_active: self.fallback_active,
        };
        // Ledger is audit state, not unbounded memory: keep the most recent
        // decisions only.
        if self.ledger.len() >= 512 {
            self.ledger.remove(0);
        }
        self.ledger.push(entry.clone());
        entry
    }
}

/// Adaptive AlignAtt holdback controller.
///
/// State space: correction posterior over confirm-lane verdicts + Brier
/// calibration. Action space: {keep, +2, −2 frames} within [5, 25]
/// (20 ms encoder frames). Loss asymmetry: committed-text stability is
/// sacred, corrections cost 10x staleness, so growth triggers earlier than
/// shrink. Fallback: configured holdback (default 10 frames).
pub struct AdaptiveHoldbackController {
    configured_frames: u32,
    current_frames: u32,
    posterior: crate::speculation::BetaPosterior,
    calibration: crate::speculation::CalibrationTracker,
    verdicts: u64,
    fallback_active: bool,
    ledger: Vec<AdaptiveControllerEntry>,
}

const ADAPTIVE_SHRINK_MIN_VERDICTS: u64 = 10;
const ADAPTIVE_GROW_CORRECTION_RATE: f64 = 0.25;
const ADAPTIVE_SHRINK_CORRECTION_RATE: f64 = 0.0625;

impl AdaptiveHoldbackController {
    #[must_use]
    pub fn new(holdback_ms: u64) -> Self {
        let configured = (((holdback_ms / 20).max(1)) as u32)
            .clamp(ADAPTIVE_HOLDBACK_MIN_FRAMES, ADAPTIVE_HOLDBACK_MAX_FRAMES);
        Self {
            configured_frames: configured,
            current_frames: configured,
            posterior: crate::speculation::BetaPosterior::weakly_informative(),
            calibration: crate::speculation::CalibrationTracker::new(20),
            verdicts: 0,
            fallback_active: false,
            ledger: Vec::new(),
        }
    }

    #[must_use]
    pub fn current_frames(&self) -> u32 {
        self.current_frames
    }

    #[must_use]
    pub fn fallback_active(&self) -> bool {
        self.fallback_active
    }

    #[must_use]
    pub fn ledger(&self) -> &[AdaptiveControllerEntry] {
        &self.ledger
    }

    /// Prediction recorded before the next batch of verdicts resolves.
    pub fn begin_batch(&mut self) -> f64 {
        self.posterior.mean()
    }

    /// Resolve a batch of confirm-lane verdicts; returns a decision entry
    /// when the applied frame count changed (driver re-applies it to the
    /// emission policy).
    pub fn resolve_verdicts(
        &mut self,
        predicted: f64,
        confirmations: u64,
        corrections: u64,
    ) -> Option<AdaptiveControllerEntry> {
        if confirmations + corrections == 0 {
            return None;
        }
        for _ in 0..corrections {
            self.posterior.observe_correction();
            self.calibration.record(predicted, true);
        }
        for _ in 0..confirmations {
            self.posterior.observe_confirmation();
            self.calibration.record(predicted, false);
        }
        self.verdicts += confirmations + corrections;

        let brier = self.calibration.brier_score();
        let degraded = brier > ADAPTIVE_BRIER_FALLBACK_THRESHOLD
            && self.calibration.sample_count() >= ADAPTIVE_MIN_CALIBRATION_SAMPLES;
        if degraded {
            if !self.fallback_active || self.current_frames != self.configured_frames {
                self.fallback_active = true;
                return Some(self.entry(
                    u64::from(self.current_frames),
                    u64::from(self.configured_frames),
                    format!("brier={brier:.3}"),
                    brier,
                ));
            }
            return None;
        }
        self.fallback_active = false;

        let rate = AdaptiveStepController::event_rate(self.posterior.alpha, self.posterior.beta);
        if rate > ADAPTIVE_GROW_CORRECTION_RATE
            && self.current_frames < ADAPTIVE_HOLDBACK_MAX_FRAMES
        {
            let to = (self.current_frames + ADAPTIVE_HOLDBACK_DELTA_FRAMES)
                .min(ADAPTIVE_HOLDBACK_MAX_FRAMES);
            return Some(self.entry(
                u64::from(self.current_frames),
                u64::from(to),
                format!("correction_rate={rate:.3}"),
                brier,
            ));
        }
        if rate < ADAPTIVE_SHRINK_CORRECTION_RATE
            && self.verdicts >= ADAPTIVE_SHRINK_MIN_VERDICTS
            && self.current_frames > ADAPTIVE_HOLDBACK_MIN_FRAMES
        {
            let to = (self.current_frames - ADAPTIVE_HOLDBACK_DELTA_FRAMES)
                .max(ADAPTIVE_HOLDBACK_MIN_FRAMES);
            return Some(self.entry(
                u64::from(self.current_frames),
                u64::from(to),
                format!("correction_rate={rate:.3}"),
                brier,
            ));
        }
        None
    }

    fn entry(&mut self, from: u64, to: u64, reason: String, brier: f64) -> AdaptiveControllerEntry {
        self.current_frames = u32::try_from(to).unwrap_or(self.current_frames);
        let entry = AdaptiveControllerEntry {
            controller: "holdback_frames",
            from,
            to,
            reason,
            brier,
            observations: self.verdicts,
            fallback_active: self.fallback_active,
        };
        if self.ledger.len() >= 512 {
            self.ledger.remove(0);
        }
        self.ledger.push(entry.clone());
        entry
    }

    /// Snapshot for `listen.session_stats`.
    #[must_use]
    pub fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "current": self.current_frames,
            "configured": self.configured_frames,
            "verdicts": self.verdicts,
            "brier": self.calibration.brier_score(),
            "correction_rate": AdaptiveStepController::event_rate(self.posterior.alpha, self.posterior.beta),
            "fallback_active": self.fallback_active,
        })
    }
}

impl Default for ListenConfig {
    fn default() -> Self {
        Self {
            source: ListenSource::StdinPcm {
                format: crate::capture::PcmFormat::S16le,
                sample_rate: 16_000,
                channels: 1,
            },
            fast_model: None,
            custom_vocab: None,
            language: None,
            translate: false,
            step_ms: 300,
            buffer: SessionBufferConfig::default(),
            vad: StreamingVadConfig::default(),
            vad_enabled: true,
            max_seconds: 0.0,
            max_utterance_sec: 90.0,
            emit_partials: true,
            stats_interval_sec: 30.0,
            capture_buffer_sec: 30.0,
            policy: ListenPolicy::AlignAtt,
            alignatt_holdback_ms: 200,
            alignatt_grain: AlignAttGrain::Segment,
            adaptive_controllers: false,
            quality_model: QualityModelSetting::Auto,
            confirm_queue_bound: CONFIRM_QUEUE_DEFAULT_BOUND,
            confirm_drain_sec: CONFIRM_DRAIN_DEFAULT_SEC,
            diarization: None,
            persist: false,
            db_path: std::path::PathBuf::from(".franken_whisper/storage.sqlite3"),
        }
    }
}

/// What a policy decided for one step decode.
#[derive(Debug, Clone, Default)]
pub struct PolicyDecision {
    /// Newly committed text (append-only; empty when nothing commits).
    pub commit_text: String,
    /// Committed-through time relative to the decoded slice (word boundary).
    pub commit_through_sec: Option<f64>,
    /// Mutable tail preview (emitted as transcript.partial when enabled).
    pub partial_tail: Option<String>,
    /// How much `commit_text` holds (the delta event's `tokens`): segments
    /// under segment-grain AlignAtt, model tokens under endpoint-commit, and
    /// words, or characters of an unspaced script, under the other policies.
    pub commit_tokens: u64,
    /// Mean confidence proxy for the committed text.
    pub commit_confidence: Option<f64>,
    /// True when the policy withheld an otherwise-eligible commit this step
    /// (quality gate / holdback zone) — counted into session stats.
    pub holdback: bool,
    /// Verified separator before the held continuation, including adjacency.
    pub continuation_separator: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ListenDecodePhase {
    Step,
    Endpoint,
    SessionEnd,
    CaptureGap,
}

impl ListenDecodePhase {
    fn configure_alignment(
        self,
        params: &mut crate::native_engine::decode::DecodeParams,
        record_token_attn: bool,
        word_timestamps: bool,
    ) {
        // Only an open utterance needs admission evidence. Once audio closes,
        // every policy finalizes the decoded text without a tap. Word times
        // still locate the part of it that has already been committed.
        params.record_token_attn = self == Self::Step && record_token_attn;
        params.word_timestamps = word_timestamps;
        params.record_token_attn_text = params.word_timestamps && params.record_token_attn;
    }
}

/// Maximum observations retained for live latency percentiles. Means, maxima,
/// and sample counts remain cumulative across the entire session.
pub(crate) const LISTEN_LATENCY_WINDOW: usize = 2_048;

/// Fixed-memory latency history for indefinite microphone sessions. Rolling
/// percentiles describe current load; lifetime aggregates never forget an
/// earlier observation when the percentile window advances.
#[derive(Default)]
struct ListenLatencySummary {
    recent_ms: std::collections::VecDeque<f64>,
    count: u64,
    total_ms: f64,
    max_ms: f64,
}

impl ListenLatencySummary {
    fn record(&mut self, elapsed_ms: f64) {
        if self.recent_ms.len() == LISTEN_LATENCY_WINDOW {
            self.recent_ms.pop_front();
        }
        self.recent_ms.push_back(elapsed_ms);
        self.count += 1;
        self.total_ms += elapsed_ms;
        self.max_ms = self.max_ms.max(elapsed_ms);
    }

    fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn mean_ms(&self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            self.total_ms / self.count as f64
        }
    }

    /// Upper median and p95 over the latest at most 2,048 observations.
    fn rolling_percentiles_ms(&self) -> Option<(f64, f64)> {
        if self.is_empty() {
            return None;
        }
        let mut sorted: Vec<f64> = self.recent_ms.iter().copied().collect();
        sorted.sort_unstable_by(f64::total_cmp);
        Some((
            sorted[sorted.len() / 2],
            sorted[(sorted.len() * 95 / 100).min(sorted.len() - 1)],
        ))
    }

    fn endpoint_budget_ms(&self) -> u64 {
        // Read logical recency rather than the ring's physical storage order.
        // The budget still uses exactly the last 31 steps, independently of
        // the larger percentile window.
        let mut recent = [0.0; 31];
        let count = self.recent_ms.len().min(recent.len());
        for (slot, value) in recent.iter_mut().zip(self.recent_ms.iter().rev()) {
            *slot = *value;
        }
        endpoint_flush_budget_ms(&recent[..count])
    }
}

/// Use recent step costs so a long-running session adapts to its current
/// model and load. The median is robust to one anomalously slow step.
fn endpoint_flush_budget_ms(step_latencies_ms: &[f64]) -> u64 {
    let recent = &step_latencies_ms[step_latencies_ms.len().saturating_sub(31)..];
    let mut samples = [0.0; 31];
    let samples = &mut samples[..recent.len()];
    samples.copy_from_slice(recent);
    samples.sort_unstable_by(f64::total_cmp);
    let twice_median = match samples.len() {
        0 => 0.0,
        n if n.is_multiple_of(2) => samples[n / 2 - 1] + samples[n / 2],
        n => 2.0 * samples[n / 2],
    };
    (twice_median.ceil() as u64).max(1_000)
}

/// A deadline stops expensive inference at its next native checkpoint. A
/// completed result is still usable even if the last kernel ran long.
fn decode_endpoint_with_budget<T>(
    budget_ms: Option<u64>,
    elapsed: impl Fn() -> std::time::Duration + Sync,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    decode: impl FnOnce(&(dyn Fn() -> FwResult<()> + Sync)) -> FwResult<T>,
) -> FwResult<Option<T>> {
    let check = || {
        checkpoint()?;
        if let Some(ms) = budget_ms
            && elapsed() >= std::time::Duration::from_millis(ms)
        {
            return Err(FwError::StageTimeout {
                stage: "listen.endpoint".to_owned(),
                budget_ms: ms,
            });
        }
        Ok(())
    };
    match check().and_then(|()| decode(&check)) {
        Err(FwError::StageTimeout { stage, .. }) if stage == "listen.endpoint" => Ok(None),
        other => other.map(Some),
    }
}

/// Keep a decode's effective audio origin beside its output. A requested
/// origin can have been evicted by the rolling-buffer cap; using the old
/// origin would shift every subsequent delta backwards and overstate the
/// live slice length passed to the attention policy.
struct DecodedListenWindow {
    output: crate::native_engine::decode::DecodeOutput,
    start_sec: f64,
    end_sec: f64,
}

impl DecodedListenWindow {
    fn duration_sec(&self) -> f64 {
        self.end_sec - self.start_sec
    }

    /// Publish the same sample boundary that the next decode will use. Model
    /// timestamps are slice-relative and may round past the last input frame.
    fn commit_end_sec(&self, through: Option<f64>) -> f64 {
        let end = (self.start_sec + through.unwrap_or_default())
            .max(self.start_sec)
            .min(self.end_sec);
        samples_to_seconds(seconds_to_samples(end) as u64)
    }

    /// Native language detection runs before window acceptance. A noise-only
    /// or dropped first decode may name a language even without any recognized
    /// speech. Keep auto-detection active until the source audio supports it.
    fn pin_language_from_speech(&self, pinned: &mut Option<String>) {
        if pinned.is_some() || !self.output.dropped_windows.is_empty() {
            return;
        }
        // Whisper detects the source language on its first encoder window.
        // Apply the live speech-confidence gate to that same window.
        let credible = self.output.windows.first().is_some_and(|window| {
            (0.0..=0.6).contains(&window.no_speech_prob)
                && window.avg_logprob.is_finite()
                && window.avg_logprob >= -1.0
        });
        if credible
            && self
                .output
                .segments
                .iter()
                .any(|s| !s.text.trim().is_empty())
        {
            pinned.clone_from(&self.output.language);
        }
    }
}

#[derive(Clone, Copy)]
enum DecodeGapPhase {
    Step,
    Final,
    Quality,
}

/// Preserve every native loss record on the machine surface without copying
/// transcript text or PCM. Native times are relative to the decoded input;
/// live consumers need the corresponding absolute session interval.
fn decode_gap_detail(
    utterance_id: u32,
    start_sec: f64,
    dropped: &[crate::native_engine::decode::DroppedWindow],
    phase: DecodeGapPhase,
) -> serde_json::Value {
    let (phase, action) = match phase {
        DecodeGapPhase::Step => ("step", "retry_retained_audio"),
        DecodeGapPhase::Final => ("final", "retained_surviving_text"),
        DecodeGapPhase::Quality => ("quality", "kept_fast_transcript"),
    };
    let windows: Vec<serde_json::Value> = dropped
        .iter()
        .map(|window| {
            serde_json::json!({
                "start_sec": start_sec + window.start_sec,
                "end_sec": start_sec + window.end_sec,
                "reason": window.reason,
                "no_speech_prob": window.no_speech_prob,
                "avg_logprob": window.avg_logprob,
                "retried": window.retried,
            })
        })
        .collect();
    serde_json::json!({
        "utterance_id": utterance_id,
        "phase": phase,
        "action": action,
        "timebase": "session",
        "dropped_window_count": dropped.len(),
        "dropped_windows": windows,
    })
}

#[derive(Debug, PartialEq, Eq)]
struct DecodeGapIdentity {
    start_bits: u64,
    end_bits: u64,
    reason: &'static str,
    retried: bool,
}

/// Keep only the previous step's gap identities, bounded by one decode over
/// the capped audio buffer. Unchanged retries do not flood the output;
/// changed intervals, a new utterance, and unresolved final losses remain
/// visible. Quality jobs each publish one terminal result independently.
#[derive(Default)]
struct DecodeGapWarnings {
    utterance_id: u32,
    last_step: Vec<DecodeGapIdentity>,
}

impl DecodeGapWarnings {
    fn observe(
        &mut self,
        utterance_id: u32,
        decoded: &DecodedListenWindow,
        finalizing: bool,
    ) -> Option<serde_json::Value> {
        let dropped = &decoded.output.dropped_windows;
        if dropped.is_empty() {
            self.last_step.clear();
            return None;
        }
        let identities: Vec<DecodeGapIdentity> = dropped
            .iter()
            .map(|window| DecodeGapIdentity {
                start_bits: (decoded.start_sec + window.start_sec).to_bits(),
                end_bits: (decoded.start_sec + window.end_sec).to_bits(),
                reason: window.reason,
                retried: window.retried,
            })
            .collect();
        if !finalizing && self.utterance_id == utterance_id && self.last_step == identities {
            return None;
        }
        self.utterance_id = utterance_id;
        if finalizing {
            self.last_step.clear();
        } else {
            self.last_step = identities;
        }
        Some(decode_gap_detail(
            utterance_id,
            decoded.start_sec,
            dropped,
            if finalizing {
                DecodeGapPhase::Final
            } else {
                DecodeGapPhase::Step
            },
        ))
    }
}

/// Append the policy's next text chunk and return exactly the bytes added.
/// The separator belongs to the delta as well as the final utterance: robot
/// consumers reconstruct committed text by concatenating delta.text verbatim.
fn append_live_commit<'a>(
    committed: &'a mut String,
    continuation_separator: &mut Option<String>,
    decision: &PolicyDecision,
) -> &'a str {
    let start = committed.len();
    if !decision.commit_text.is_empty() {
        if !committed.is_empty() {
            committed.push_str(continuation_separator.as_deref().unwrap_or(" "));
        }
        committed.push_str(&decision.commit_text);
        *continuation_separator = decision.continuation_separator.clone();
    }
    &committed[start..]
}

/// The production audio-to-decoder boundary, shared by step and endpoint
/// decodes. The injected function also lets tests observe exactly which
/// capture samples reach inference without loading a model.
fn decode_listen_window(
    buffer: &SessionBuffer,
    from_sec: f64,
    through_sec: f64,
    decode: impl FnOnce(&[f32]) -> FwResult<crate::native_engine::decode::DecodeOutput>,
) -> FwResult<DecodedListenWindow> {
    let window = buffer.window_between(from_sec, through_sec);
    let output = if window.samples.is_empty() {
        // All audio may already have committed before the VAD closes it.
        // The native engine correctly rejects empty audio, but a live flush
        // with no remaining audio is a successful, empty policy decision.
        crate::native_engine::decode::DecodeOutput {
            segments: Vec::new(),
            language: None,
            windows: Vec::new(),
            dropped_windows: Vec::new(),
            work: crate::native_engine::decode::DecodeWorkStats::default(),
            speaker_turns_ms: Vec::new(),
            word_timings: None,
        }
    } else {
        decode(window.samples)?
    };
    Ok(DecodedListenWindow {
        output,
        start_sec: window.start_sec(),
        end_sec: window.end_sec(),
    })
}

/// The emission-policy seam (bd-rt-listen-cmd + policy beads): decides,
/// per step decode over the rolling buffer, what becomes committed
/// (append-only `transcript.delta`) versus mutable preview.
pub trait EmissionPolicy: Send {
    /// A mid-utterance step decode (slice edge is LIVE — audio continues).
    /// `slice_sec` is the decoded utterance slice's audio duration; all
    /// [`PolicyDecision`] times are SLICE-relative (driver re-bases).
    fn step(
        &mut self,
        out: &crate::native_engine::decode::DecodeOutput,
        slice_sec: f64,
    ) -> PolicyDecision;
    /// The endpoint decode (audio for this utterance is COMPLETE — no
    /// holdback; retain all surviving text not yet committed). The driver
    /// reports any dropped windows before publishing this final result.
    fn finalize(
        &mut self,
        out: &crate::native_engine::decode::DecodeOutput,
        slice_sec: f64,
    ) -> PolicyDecision;
    /// Whether decodes must record the per-token attention tap.
    fn needs_token_attn(&self) -> bool {
        false
    }
    /// Whether the live policy needs DTW word boundaries and BPE text taps.
    fn needs_word_timestamps(&self) -> bool {
        false
    }
    /// Whether every decode covers the open utterance from its start, so that
    /// the policy itself leaves out what it has already committed. Otherwise
    /// a decode starts where the last commit ended.
    fn decodes_whole_utterance(&self) -> bool {
        false
    }
    /// Reset per-utterance state.
    fn reset(&mut self);
    /// Stable policy name for listen.session_start.
    fn name(&self) -> &'static str;
    /// bd-rt-adaptive-contract-yw68: adapt the AlignAtt holdback width.
    /// Default no-op so policies without a holdback knob ignore adaptation;
    /// `frames` is clamped to the contract bounds [5, 25].
    fn set_holdback_frames(&mut self, _frames: u32) {}
}

/// Bootstrap policy: zero intelligence, maximum honesty. Every step's full
/// decode is the mutable preview; nothing commits until the endpoint decode
/// commits the entire utterance as one delta. This is the baseline arm the
/// latency harness keeps forever.
#[derive(Debug, Default)]
pub struct EndpointCommitPolicy;

impl EmissionPolicy for EndpointCommitPolicy {
    fn step(
        &mut self,
        out: &crate::native_engine::decode::DecodeOutput,
        _slice_sec: f64,
    ) -> PolicyDecision {
        let tail = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        PolicyDecision {
            partial_tail: if tail.is_empty() { None } else { Some(tail) },
            holdback: !out.dropped_windows.is_empty(),
            ..PolicyDecision::default()
        }
    }

    fn finalize(
        &mut self,
        out: &crate::native_engine::decode::DecodeOutput,
        _slice_sec: f64,
    ) -> PolicyDecision {
        let text = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        let confidences: Vec<f64> = out.segments.iter().filter_map(|s| s.confidence).collect();
        let commit_confidence = if confidences.is_empty() {
            None
        } else {
            Some(confidences.iter().sum::<f64>() / confidences.len() as f64)
        };
        let end = out
            .segments
            .iter()
            .filter_map(|s| s.end_sec)
            .fold(None::<f64>, |acc, t| Some(acc.map_or(t, |a| a.max(t))));
        PolicyDecision {
            // SLICE-relative (driver re-bases with the utterance start).
            commit_through_sec: end,
            commit_tokens: out.windows.iter().map(|w| w.tokens as u64).sum(),
            commit_confidence,
            commit_text: text,
            partial_tail: None,
            holdback: false,
            continuation_separator: None,
        }
    }

    fn reset(&mut self) {}

    fn name(&self) -> &'static str {
        "endpoint-commit"
    }
}

/// AlignAtt emission policy (bd-rt-alignatt-fry9), segment grain by default.
///
/// The published policy (Simul-Whisper / SimulStreaming): a token whose
/// alignment-head cross-attention focuses at least `holdback_frames`
/// (20 ms encoder frames) before the live slice edge is stable; commit it.
/// The default applies the rule at SEGMENT granularity: the attention prefix
/// rule (walk tokens in order, stop at the first token past the safe
/// limit — never commit past a hole) yields a safe TIME boundary, and
/// whole segments ending before that boundary commit. Segment grain keeps
/// append-only reconstruction trivial (utterance text == joined committed
/// segments == joined deltas). Opt-in word grain additionally binds the safe
/// BPE text prefix to DTW word ends, and decodes the whole utterance at every
/// step: audio cut at each word is too short to recognize (bd-ncwi).
///
/// A boundary guard also keeps the slice's final segment (or final word in
/// word mode) mutable even when its attention appears safe; audio closure
/// lifts that guard.
#[derive(Debug)]
pub struct AlignAttPolicy {
    /// Danger-zone width in 20 ms encoder frames (default 10 = 200 ms).
    holdback_frames: u32,
    grain: AlignAttGrain,
    /// Word grain only.
    committed: crate::live_policy::CommittedWords,
}

impl AlignAttPolicy {
    #[must_use]
    pub fn new(holdback_ms: u64) -> Self {
        Self::with_grain(holdback_ms, AlignAttGrain::Segment)
    }

    #[must_use]
    pub fn with_grain(holdback_ms: u64, grain: AlignAttGrain) -> Self {
        Self {
            holdback_frames: ((holdback_ms / 20).max(1)) as u32,
            grain,
            committed: crate::live_policy::CommittedWords::default(),
        }
    }

    fn release(
        &mut self,
        out: &crate::native_engine::decode::DecodeOutput,
        decision: crate::live_policy::LivePolicyDecision,
    ) -> PolicyDecision {
        match self.grain {
            AlignAttGrain::Segment => decision,
            AlignAttGrain::Word => self.committed.release(out, decision),
        }
        .into()
    }
}

impl From<crate::live_policy::LivePolicyDecision> for PolicyDecision {
    fn from(decision: crate::live_policy::LivePolicyDecision) -> Self {
        Self {
            commit_text: decision.commit_text,
            commit_through_sec: decision.commit_through_sec,
            partial_tail: decision.partial_tail,
            commit_tokens: decision.commit_tokens,
            commit_confidence: decision.commit_confidence,
            holdback: decision.holdback,
            continuation_separator: decision.continuation_separator,
        }
    }
}

impl EmissionPolicy for AlignAttPolicy {
    fn step(
        &mut self,
        out: &crate::native_engine::decode::DecodeOutput,
        slice_sec: f64,
    ) -> PolicyDecision {
        // Hallucination gate: a commit is irreversible, so a slice that
        // smells like non-speech commits nothing (classic Whisper gate:
        // high no-speech probability or very low mean log-prob — first
        // campaign receipt: alignatt committed invented text on the
        // music-only negative fixture; endpoint-commit did not, because it
        // only ever emits VAD-closed utterance text). The tail still flows
        // as a mutable partial; finalize/utterance close is unaffected.
        let decision = self.release(out, self.grain.step(out, slice_sec, self.holdback_frames));
        tracing::debug!(
            slice_sec,
            segments = out.segments.len(),
            committed_chars = decision.commit_text.len(),
            partial_chars = decision.partial_tail.as_deref().map_or(0, str::len),
            held = decision.holdback,
            "alignatt step"
        );
        decision
    }

    fn finalize(
        &mut self,
        out: &crate::native_engine::decode::DecodeOutput,
        _slice_sec: f64,
    ) -> PolicyDecision {
        self.release(out, crate::live_policy::finalize(out))
    }

    fn reset(&mut self) {
        self.committed = crate::live_policy::CommittedWords::default();
    }

    fn decodes_whole_utterance(&self) -> bool {
        self.grain == AlignAttGrain::Word
    }

    fn set_holdback_frames(&mut self, frames: u32) {
        self.holdback_frames =
            frames.clamp(ADAPTIVE_HOLDBACK_MIN_FRAMES, ADAPTIVE_HOLDBACK_MAX_FRAMES);
    }

    fn name(&self) -> &'static str {
        match self.grain {
            AlignAttGrain::Segment => "alignatt",
            AlignAttGrain::Word => "alignatt-word",
        }
    }

    fn needs_token_attn(&self) -> bool {
        true
    }

    fn needs_word_timestamps(&self) -> bool {
        self.grain == AlignAttGrain::Word
    }
}

/// LocalAgreement-2 emission policy (bd-rt-local-agreement-l5x8), segment
/// grain — the recorded v1 grain of this codebase (mirrors AlignAtt v1 so
/// harness WER comparisons stay apples-to-apples).
///
/// The published fallback (whisper_streaming, arXiv 2307.14743), adapted to
/// this driver's contract: every step decode covers the open utterance from
/// its start, so any two consecutive outputs are directly comparable. The
/// longest common word prefix is compared independently of segment breaks;
/// only complete current segments within that prefix commit, less the words
/// already committed. The disagreeing or partially agreed segment stays a
/// mutable `transcript.partial`. Model-agnostic by construction: needs
/// nothing from decoder internals (no attention tap; `needs_token_attn` is
/// false).
///
/// Decoding only the audio after the last commit would leave fragments that
/// Whisper completes with invented words (bd-ncwi).
#[derive(Debug)]
pub struct LocalAgreementPolicy {
    /// Segment texts of the previous step decode of this utterance.
    prev_segments: Option<Vec<String>>,
    /// Why `prev_segments` is empty, for the step log.
    reset_cause: &'static str,
    word_grain: bool,
    committed: crate::live_policy::CommittedWords,
}

impl LocalAgreementPolicy {
    #[must_use]
    pub fn new() -> Self {
        Self {
            prev_segments: None,
            reset_cause: "utterance",
            word_grain: false,
            committed: crate::live_policy::CommittedWords::default(),
        }
    }

    #[must_use]
    pub fn word_grain() -> Self {
        Self {
            word_grain: true,
            ..Self::new()
        }
    }

    /// Commit nothing from a decode that cannot be trusted.
    fn hold(&mut self, out: &crate::native_engine::decode::DecodeOutput) -> PolicyDecision {
        let mut held = crate::live_policy::decision(out, 0);
        held.holdback = true;
        self.committed.release(out, held).into()
    }
}

impl Default for LocalAgreementPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl EmissionPolicy for LocalAgreementPolicy {
    fn step(
        &mut self,
        out: &crate::native_engine::decode::DecodeOutput,
        slice_sec: f64,
    ) -> PolicyDecision {
        if !out.dropped_windows.is_empty() {
            // Two identical incomplete hypotheses must never agree a hole
            // into durable history. A later complete decode starts fresh.
            self.prev_segments = None;
            self.reset_cause = "incomplete_decode";
            return self.hold(out);
        }
        // Same hallucination gate as AlignAtt: irreversible commits demand
        // a speech-confidence floor even when two decodes agree — two
        // hallucinations can agree with each other.
        let no_speech = out
            .windows
            .iter()
            .map(|w| w.no_speech_prob)
            .fold(0.0_f64, f64::max);
        let avg_logprob = out
            .windows
            .iter()
            .map(|w| w.avg_logprob)
            .fold(0.0_f64, f64::min);
        if no_speech > 0.6 || avg_logprob < -1.0 {
            self.prev_segments = None;
            self.reset_cause = "low_confidence";
            tracing::debug!(
                slice_sec,
                no_speech,
                avg_logprob,
                agreed_prefix_segments = 0,
                prev_len = 0,
                cur_len = out.segments.len(),
                reset_cause = self.reset_cause,
                "localagreement step: low-confidence slice, commits held"
            );
            return self.hold(out);
        }

        let cur: Vec<String> = out
            .segments
            .iter()
            .map(|s| s.text.trim().to_owned())
            .collect();
        // The first decode after a reset has nothing to agree with yet (this is
        // LA's +1-step lag).
        let segment_decision = crate::live_policy::local_agreement_segment_step(
            self.prev_segments.as_deref().unwrap_or_default(),
            out,
            slice_sec,
            self.word_grain,
        );
        let reset_cause = if self.prev_segments.is_some() {
            "none"
        } else {
            self.reset_cause
        };
        tracing::debug!(
            slice_sec,
            agreed_prefix_segments = segment_decision.commit_tokens,
            prev_len = self.prev_segments.as_ref().map_or(0, Vec::len),
            cur_len = cur.len(),
            reset_cause,
            "localagreement step"
        );
        let word_decision = self
            .prev_segments
            .as_ref()
            .filter(|_| self.word_grain)
            .and_then(|previous| {
                crate::live_policy::local_agreement_word_step(previous, out, slice_sec)
            });
        self.prev_segments = Some(cur);
        self.committed
            .release(out, word_decision.unwrap_or(segment_decision))
            .into()
    }

    fn finalize(
        &mut self,
        out: &crate::native_engine::decode::DecodeOutput,
        _slice_sec: f64,
    ) -> PolicyDecision {
        // Audio complete: agreement is moot — commit everything.
        self.committed
            .release(out, crate::live_policy::finalize(out))
            .into()
    }

    fn reset(&mut self) {
        self.prev_segments = None;
        self.reset_cause = "utterance";
        self.committed = crate::live_policy::CommittedWords::default();
    }

    fn decodes_whole_utterance(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        if self.word_grain {
            "local-agreement-word"
        } else {
            "local-agreement"
        }
    }

    fn needs_token_attn(&self) -> bool {
        false
    }

    fn needs_word_timestamps(&self) -> bool {
        self.word_grain
    }
}

/// Classify the two bare names reserved for authenticated fast-lane packages.
/// Path-bearing spellings such as `./tiny` deliberately remain custom models.
fn pinned_fast_lane_model(spec: &str) -> Option<crate::model_distribution::FastLaneModel> {
    let spec = spec.trim();
    if spec.eq_ignore_ascii_case("tiny.en") {
        Some(crate::model_distribution::FastLaneModel::TinyEn)
    } else if spec.eq_ignore_ascii_case("tiny") {
        Some(crate::model_distribution::FastLaneModel::Tiny)
    } else {
        None
    }
}

fn pinned_fast_lane_label(model: crate::model_distribution::FastLaneModel) -> &'static str {
    match model {
        crate::model_distribution::FastLaneModel::TinyEn => "tiny.en",
        crate::model_distribution::FastLaneModel::Tiny => "tiny",
    }
}

/// Resolve a listen-lane model spec: the bare pinned names (`tiny`,
/// `tiny.en`) always go through the authenticated fast-lane package (size +
/// SHA-256 + bound descriptor), every other spelling through the generic
/// resolver (release sentinels are authenticated there; explicit paths are
/// the caller's choice). Shared by the fast and confirm lanes so a pinned
/// name can never load an unauthenticated same-named file.
fn resolve_listen_model_source(
    spec: &str,
    is_cancelled: &(dyn Fn() -> bool + Sync),
) -> FwResult<crate::native_engine::ResolvedWhisperModel> {
    match pinned_fast_lane_model(spec) {
        Some(model) => {
            crate::model_distribution::resolve_cached_fast_lane_with_cancel(model, is_cancelled)
                .map(crate::native_engine::ResolvedWhisperModel::Authenticated)
                .map_err(|error| {
                    crate::model_distribution::name_install_command(
                        error,
                        &format!("the live model `{}`", pinned_fast_lane_label(model)),
                        model.pull_name(),
                    )
                })
        }
        None => crate::native_engine::resolve_model_source_with_cancel(spec, is_cancelled),
    }
}

/// Resolve and authenticate the fast-lane source while retaining the verified
/// descriptor for the model loader. Keeping source selection separate makes
/// the trust-boundary policy directly testable without allocating a complete
/// Whisper model.
fn resolve_fast_model_path(
    config: &ListenConfig,
    is_cancelled: &(dyn Fn() -> bool + Sync),
) -> FwResult<(
    crate::native_engine::ResolvedWhisperModel,
    String,
    Option<String>,
)> {
    let default_spec = if !config.translate && config.language.as_deref() == Some("en") {
        "tiny.en"
    } else {
        "tiny"
    };
    let spec = config.fast_model.as_deref().unwrap_or(default_spec).trim();
    let pinned_model = pinned_fast_lane_model(spec);
    let resolved = resolve_listen_model_source(spec, is_cancelled);

    match resolved {
        Ok(path) => Ok((
            path,
            pinned_model.map_or_else(
                || spec.to_owned(),
                |model| pinned_fast_lane_label(model).to_owned(),
            ),
            None,
        )),
        Err(cancelled @ FwError::Cancelled(_)) => Err(cancelled),
        // The installed fallback is turbo, a transcription-only model.
        Err(missing) if config.translate => Err(missing),
        Err(missing) => {
            // Fallback contract: session MUST start when the default
            // release package is present; degraded latency beats refusal.
            // Cancellation during the fallback authentication is authoritative;
            // it must never be rewritten as the earlier fast-package miss.
            let fallback =
                match crate::model_distribution::resolve_cached_whisper_with_cancel(is_cancelled) {
                    Ok(package) => {
                        crate::native_engine::ResolvedWhisperModel::Authenticated(package)
                    }
                    Err(cancelled @ FwError::Cancelled(_)) => return Err(cancelled),
                    Err(_) => return Err(missing),
                };
            let next_action = match pinned_model {
                Some(crate::model_distribution::FastLaneModel::Tiny) => "run `fw pull tiny`",
                Some(crate::model_distribution::FastLaneModel::TinyEn) => "run `fw pull tiny-en`",
                None => "pass an existing explicit model path or install a pinned fast lane",
            };
            Ok((
                fallback,
                "large-v3-turbo".to_owned(),
                Some(format!(
                    "fast model `{spec}` is not cached; using the turbo package as the fast lane \
                     (higher latency). Next action: {next_action}"
                )),
            ))
        }
    }
}

/// Resolve the fast-lane model per the bd-rt-model-provision contract.
/// Returns (loaded model, model label, fallback_warning).
fn resolve_fast_model(
    config: &ListenConfig,
    is_cancelled: &(dyn Fn() -> bool + Sync),
) -> FwResult<(
    std::sync::Arc<crate::native_engine::NativeWhisperModel>,
    String,
    Option<String>,
)> {
    let (source, label, warning) = resolve_fast_model_path(config, is_cancelled)?;
    let checkpoint = || {
        if is_cancelled() {
            Err(FwError::Cancelled("listen model load cancelled".to_owned()))
        } else {
            Ok(())
        }
    };
    let model = source.load_with_checkpoint(&checkpoint)?;
    if config.translate {
        model.loaded().hparams.require_translation()?;
    }
    Ok((model, label, warning))
}

/// (source, capture-backend label, device label, optional fallback warning).
type OpenedCapture = (
    Box<dyn crate::capture::CaptureSource>,
    &'static str,
    String,
    Option<String>,
);

fn open_capture_source(config: &ListenConfig) -> FwResult<OpenedCapture> {
    match &config.source {
        ListenSource::FileReplay {
            path,
            realtime_pace,
        } => {
            let source = crate::capture::open_file_capture(
                path,
                *realtime_pace,
                std::time::Duration::from_millis(config.step_ms),
            )?;
            Ok((source, "none", path.display().to_string(), None))
        }
        ListenSource::StdinPcm {
            format,
            sample_rate,
            channels,
        } => {
            use std::io::IsTerminal as _;
            let source = crate::capture::StdinPcmSource::open(
                *format,
                *sample_rate,
                *channels,
                config.capture_buffer_sec,
                std::io::stdin().is_terminal(),
            )?;
            Ok((Box::new(source), "none", "<stdin>".to_owned(), None))
        }
        ListenSource::TtyAudio {
            require_session_close,
        } => {
            let source = crate::capture::TtyAudioSource::open(
                config.capture_buffer_sec,
                *require_session_close,
            )?;
            Ok((
                Box::new(source),
                "none",
                "<tty-audio:stdin>".to_owned(),
                None,
            ))
        }
        ListenSource::Mic { device, backend } => {
            let device_label = device.clone().unwrap_or_else(|| "<default>".to_owned());
            match backend {
                CaptureBackend::Ffmpeg => {
                    let source = crate::capture::FfmpegCaptureSource::open(
                        device.as_deref(),
                        None,
                        None,
                        config.capture_buffer_sec,
                    )?;
                    Ok((Box::new(source), "ffmpeg", device_label, None))
                }
                CaptureBackend::Cpal => {
                    let source = crate::capture::CpalCaptureSource::open(
                        device.as_deref(),
                        config.capture_buffer_sec,
                    )?;
                    Ok((Box::new(source), "cpal", device_label, None))
                }
                CaptureBackend::Auto => {
                    match crate::capture::CpalCaptureSource::open(
                        device.as_deref(),
                        config.capture_buffer_sec,
                    ) {
                        Ok(source) => Ok((Box::new(source), "cpal", device_label, None)),
                        Err(cpal_error) => {
                            let source = crate::capture::FfmpegCaptureSource::open(
                                device.as_deref(),
                                None,
                                None,
                                config.capture_buffer_sec,
                            )
                            .map_err(|ffmpeg_error| {
                                FwError::BackendUnavailable(format!(
                                    "no capture backend available: cpal failed ({cpal_error}); \
                                     ffmpeg failed ({ffmpeg_error})"
                                ))
                            })?;
                            Ok((
                                Box::new(source),
                                "ffmpeg",
                                device_label,
                                Some(format!(
                                    "cpal capture unavailable ({cpal_error}); fell back to ffmpeg \
                                     device capture"
                                )),
                            ))
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// bd-rt-confirm-lane-3okr: background per-utterance quality confirmation
// ---------------------------------------------------------------------------

/// Default bound on unconfirmed confirm-lane jobs. When the queue is full,
/// the OLDEST unconfirmed utterance is dropped (with a `confirm_lag`
/// warning): the live fast lane must never block on the quality lane.
pub const CONFIRM_QUEUE_DEFAULT_BOUND: usize = 4;

/// Default seconds the session-end path waits for in-flight confirms before
/// abandoning them (`confirm_drain_timeout` warning).
pub const CONFIRM_DRAIN_DEFAULT_SEC: f64 = 10.0;

const CONFIRM_QUALITY_MODEL_DEFAULT: &str = "large-v3-turbo";

/// What `ConfirmLane::submit` does when the queue is at its bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConfirmBackpressure {
    /// Live capture: never block the fast lane; drop the OLDEST unconfirmed
    /// job and report it (`confirm_lag`).
    DropOldest,
    /// Unlimited unpaced file replay (bd-fdk6): there is no real-time deadline, so the
    /// fast lane waits for a free slot instead of dropping work. Together with
    /// [`ConfirmLane::drain_until_idle`] this makes the verdict stream
    /// independent of host speed.
    Block,
}

impl ConfirmBackpressure {
    /// Only unlimited as-fast-as-possible replay may wait for queue space.
    /// An explicit listening budget must retain nonblocking admission so the
    /// driver can observe its wall-clock deadline even when quality inference
    /// cannot keep up. Real-time sources always keep that same contract.
    pub(crate) fn for_session(source: &ListenSource, max_seconds: f64) -> Self {
        if source.is_unpaced_replay() && max_seconds == 0.0 {
            Self::Block
        } else {
            Self::DropOldest
        }
    }
}

/// Confidence is measured evidence, not a default for missing metadata.
fn measured_confidence(confidence: Option<f64>) -> Option<f64> {
    confidence.filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
}

/// The same unweighted source-segment mean used by CorrectionDrift, retained
/// across incremental commits without copying the utterance's text history.
/// A delta may contain several segments, or part of one segment in word mode;
/// neither delta count nor the policy-dependent token counter is a weight.
#[derive(Default)]
struct CommittedConfidence {
    sum: f64,
    count: u64,
    incomplete: bool,
}

impl CommittedConfidence {
    /// Record the source of a commit. A decode of the whole utterance covers
    /// all of its committed text, so it replaces what earlier ones measured.
    fn observe(
        &mut self,
        out: &crate::native_engine::decode::DecodeOutput,
        decision: &PolicyDecision,
        whole_utterance: bool,
    ) {
        if !whole_utterance || decision.commit_text.is_empty() {
            return self.observe_commit(&out.segments, &decision.commit_text);
        }
        let text = crate::live_policy::finalize(out).commit_text;
        let committed = decision
            .partial_tail
            .as_deref()
            .and_then(|tail| text.strip_suffix(tail))
            .unwrap_or(&text);
        *self = Self::default();
        self.observe_commit(&out.segments, committed.trim_end());
    }

    fn observe_commit(&mut self, segments: &[crate::model::TranscriptionSegment], committed: &str) {
        if committed.is_empty() {
            return;
        }
        let mut remaining = committed;
        for segment in segments {
            let text = segment.text.trim();
            if text.is_empty() {
                continue;
            }
            let suffix = if let Some(suffix) = remaining.strip_prefix(text) {
                suffix
            } else if text.starts_with(remaining) {
                // Word-grain commits can end inside the last source segment.
                ""
            } else {
                self.incomplete = true;
                return;
            };
            if let Some(confidence) = measured_confidence(segment.confidence) {
                self.sum += confidence;
                self.count += 1;
            } else {
                self.incomplete = true;
            }
            if suffix.is_empty() {
                return;
            }
            let Some(next) = suffix.strip_prefix(' ') else {
                self.incomplete = true;
                return;
            };
            remaining = next;
        }
        // A policy whose text cannot be traced to this decode has no usable
        // confidence evidence. Its text still receives quality comparison.
        self.incomplete = true;
    }

    fn mean(&self) -> Option<f64> {
        (!self.incomplete && self.count > 0).then(|| self.sum / self.count as f64)
    }
}

/// One closed utterance awaiting quality-lane re-transcription.
pub(crate) struct ConfirmJob {
    pub utterance_id: u32,
    /// Quality prompt carry must never cross a known capture discontinuity,
    /// even when older jobs finish after the fast lane has admitted the gap.
    pub context_epoch: u64,
    /// Session origin of the complete utterance PCM, used for loss reporting
    /// and converting quality-decoder timestamps into session coordinates.
    pub start_sec: f64,
    /// Full-utterance PCM captured at close (batch-grade context: no slice
    /// truncation compromises).
    pub pcm: Vec<f32>,
    /// The fast lane's committed text for this utterance.
    pub committed_text: String,
    /// Measured mean of the source segments backing committed text. None
    /// disables only confidence comparison, never text confirmation/repair.
    pub committed_confidence: Option<f64>,
    /// Fast lane's pinned/detected language at close (stability: the quality
    /// decode must not re-detect and diverge mid-session).
    pub language: Option<String>,
}

impl ConfirmJob {
    /// A quality verdict replaces the complete utterance, so it must hear
    /// that same complete interval. After a forced trim, comparing only the
    /// retained tail against all committed text could propose deleting the
    /// earlier words. Degrade visibly instead; the fast transcript survives.
    fn from_buffer(
        buffer: &SessionBuffer,
        utterance_id: u32,
        from_sec: f64,
        through_sec: f64,
        committed_text: &str,
        committed_confidence: Option<f64>,
        language: &Option<String>,
    ) -> Result<Self, ConfirmLaneEvent> {
        let window = buffer.window_between(from_sec, through_sec);
        let requested_start = seconds_to_samples(from_sec.max(0.0)) as u64;
        let requested_end = seconds_to_samples(through_sec.max(0.0)) as u64;
        if window.start_sample != requested_start || window.end_sample != requested_end {
            return Err(ConfirmLaneEvent::Warning {
                reason: "confirm_audio_unavailable".to_owned(),
                detail: serde_json::json!({
                    "detail": "complete utterance audio is no longer buffered; kept fast transcript without a partial-audio correction",
                    "utterance_id": utterance_id,
                    "t0_sec": from_sec,
                    "t1_sec": through_sec,
                    "available_t0_sec": window.start_sec(),
                    "available_t1_sec": window.end_sec(),
                }),
            });
        }
        Ok(Self {
            utterance_id,
            context_epoch: buffer.context_epoch,
            start_sec: window.start_sec(),
            pcm: window.samples.to_vec(),
            committed_text: committed_text.to_owned(),
            committed_confidence: measured_confidence(committed_confidence),
            language: language.clone(),
        })
    }
}

/// A quality decode sees one utterance's PCM, whereas robot events and saved
/// history use the session clock. Translate once at the worker boundary,
/// before the tracker can publish corrected segments.
fn confirm_segments_to_session_time(
    origin_sec: f64,
    segments: &mut [crate::model::TranscriptionSegment],
) -> FwResult<()> {
    if !origin_sec.is_finite() || origin_sec < 0.0 {
        return Err(FwError::ContractViolation(
            "quality decode has an invalid session origin".to_owned(),
        ));
    }
    for segment in segments.iter() {
        if segment
            .start_sec
            .into_iter()
            .chain(segment.end_sec)
            .any(|time| !time.is_finite() || time < 0.0 || !(origin_sec + time).is_finite())
            || matches!((segment.start_sec, segment.end_sec), (Some(start), Some(end)) if end < start)
            || segment.confidence.is_some_and(|value| !value.is_finite())
        {
            return Err(FwError::ContractViolation(
                "quality decode produced invalid segment timing or confidence".to_owned(),
            ));
        }
    }
    for segment in segments {
        segment.start_sec = segment.start_sec.map(|time| origin_sec + time);
        segment.end_sec = segment.end_sec.map(|time| origin_sec + time);
    }
    Ok(())
}

/// What the worker sends back to the session loop.
#[derive(Debug)]
pub(crate) enum ConfirmLaneEvent {
    Verdict(ConfirmVerdict),
    Warning {
        reason: String,
        detail: serde_json::Value,
    },
    /// The oldest queued job was dropped because the queue was full.
    DroppedOldest {
        utterance_id: u32,
        queue_bound: usize,
    },
}

/// Mapped outcome of one quality-lane decode + tracker comparison.
#[derive(Debug)]
pub(crate) struct ConfirmVerdict {
    pub utterance_id: u32,
    pub confirmed: bool,
    pub correction_id: u64,
    /// Quality segments in session-absolute seconds (empty on confirm).
    pub corrected_segments: Vec<crate::model::TranscriptionSegment>,
    pub drift_wer: f64,
    /// None when either lane lacks complete, valid confidence evidence.
    pub drift_confidence_delta: Option<f64>,
    pub drift_edit_distance: usize,
    pub decode_ms: u64,
    pub quality_model_id: String,
}

/// Re-transcription result contract for the injected decoder seam. The
/// production decoder lazily loads the quality model on first call; tests
/// inject fakes without touching disk.
pub(crate) enum DecodeOutcome {
    Segments(Vec<crate::model::TranscriptionSegment>, String),
    /// Inference ran, but omitted speech. Its surviving segments cannot
    /// certify or replace the complete fast-lane utterance.
    Incomplete(Vec<crate::native_engine::decode::DroppedWindow>),
    /// Quality model could not be loaded/used at all (missing package,
    /// corrupt file, OOM). The lane disables itself; the session continues
    /// fast-only (graceful degradation is LOCKED policy).
    Unavailable(String),
    /// Decode aborted because the session ended (checkpoint fired).
    Aborted,
    Failed(String),
}

impl DecodeOutcome {
    fn from_native_output(
        output: crate::native_engine::decode::DecodeOutput,
        model_id: String,
    ) -> Self {
        if output.dropped_windows.is_empty() {
            Self::Segments(output.segments, model_id)
        } else {
            Self::Incomplete(output.dropped_windows)
        }
    }
}

pub(crate) type QualityDecoder =
    Box<dyn FnMut(&ConfirmJob, &str, &(dyn Fn() -> bool + Sync)) -> DecodeOutcome + Send>;

/// Batch-grade confirmation keeps its language and compute share pinned.
/// Prompt carry is independently optional; domain vocabulary never consumes
/// the prompt budget and remains active with `--no-context`.
fn confirm_decode_params(
    job: &ConfirmJob,
    previous_confirmed: &str,
    carry_prompt: bool,
    translate: bool,
    custom_vocab: Option<&crate::native_engine::tokenizer::CustomVocabulary>,
    n_threads: usize,
) -> crate::native_engine::decode::DecodeParams {
    use crate::native_engine::decode::{AudioCtxPolicy, DecodeParams};
    DecodeParams {
        language: job.language.clone(),
        translate,
        timestamps: true,
        audio_ctx: AudioCtxPolicy::Full,
        bypass_transcript_cache: true,
        initial_prompt: (carry_prompt && !previous_confirmed.is_empty())
            .then(|| previous_confirmed.to_owned()),
        custom_vocab: custom_vocab.cloned(),
        n_threads,
        ..DecodeParams::default()
    }
}

struct ConfirmQueueState {
    jobs: std::collections::VecDeque<ConfirmJob>,
    bound: usize,
    shutdown: bool,
}

type ConfirmQueue = std::sync::Arc<(std::sync::Mutex<ConfirmQueueState>, std::sync::Condvar)>;

/// Marks the queue shut down and wakes every waiter when the worker thread
/// exits for ANY reason (clean shutdown, poison pill, abort, or a panicking
/// decoder), so a producer blocked under [`ConfirmBackpressure::Block`] can
/// never wait on a lane that has no consumer.
struct ConfirmWorkerExit(ConfirmQueue);

impl Drop for ConfirmWorkerExit {
    fn drop(&mut self) {
        let (queue_mtx, queue_cv) = &*self.0;
        queue_mtx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .shutdown = true;
        queue_cv.notify_all();
    }
}

/// Handle owned by the session loop: bounded job queue + results channel.
pub(crate) struct ConfirmLane {
    shared: ConfirmQueue,
    backpressure: ConfirmBackpressure,
    abort: std::sync::Arc<std::sync::atomic::AtomicBool>,
    results_tx: std::sync::mpsc::Sender<ConfirmLaneEvent>,
    results_rx: std::sync::mpsc::Receiver<ConfirmLaneEvent>,
    depth: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl ConfirmLane {
    /// Spawn the single background worker. `decoder` runs entirely on the
    /// worker thread; the tracker lives there too.
    #[allow(clippy::type_complexity)]
    pub(crate) fn spawn(
        bound: usize,
        backpressure: ConfirmBackpressure,
        mut decoder: QualityDecoder,
    ) -> Self {
        let shared: ConfirmQueue = std::sync::Arc::new((
            std::sync::Mutex::new(ConfirmQueueState {
                jobs: std::collections::VecDeque::new(),
                bound,
                shutdown: false,
            }),
            std::sync::Condvar::new(),
        ));
        let abort = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let depth = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (results_tx, results_rx) = std::sync::mpsc::channel::<ConfirmLaneEvent>();
        let worker_shared = std::sync::Arc::clone(&shared);
        let worker_abort = std::sync::Arc::clone(&abort);
        let worker_depth = std::sync::Arc::clone(&depth);
        let spawned = {
            let results_tx = results_tx.clone();
            std::thread::Builder::new()
                .name("fw-confirm".to_owned())
                .spawn(move || {
                    let _exit = ConfirmWorkerExit(std::sync::Arc::clone(&worker_shared));
                    let (queue_mtx, queue_cv) = &*worker_shared;
                    let mut tracker = crate::speculation::CorrectionTracker::with_history(
                        crate::speculation::CorrectionTolerance::default(),
                        crate::speculation::CorrectionHistory::PendingOnly,
                    );
                    let mut prev_confirmed_text = String::new();
                    let mut previous_context_epoch = None;
                    // window_id/seq namespace: the utterance id itself (unique
                    // per session; the tracker instance is per-worker).
                    loop {
                        let job = {
                            let mut state = queue_mtx.lock().expect("confirm queue poisoned");
                            loop {
                                if state.shutdown {
                                    break None;
                                }
                                if let Some(job) = state.jobs.pop_front() {
                                    // A slot just freed: wake a producer blocked
                                    // under `ConfirmBackpressure::Block`.
                                    queue_cv.notify_all();
                                    break Some(job);
                                }
                                state = queue_cv.wait(state).expect("confirm queue poisoned");
                            }
                        };
                        let Some(job) = job else { break };
                        if previous_context_epoch != Some(job.context_epoch) {
                            prev_confirmed_text.clear();
                            previous_context_epoch = Some(job.context_epoch);
                        }
                        let queue_depth = worker_depth.load(std::sync::atomic::Ordering::Relaxed);
                        let is_abort = || worker_abort.load(std::sync::atomic::Ordering::Acquire);
                        let decode_started = std::time::Instant::now();
                        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            decoder(&job, &prev_confirmed_text, &is_abort)
                        }));
                        let outcome = match outcome {
                            Ok(outcome) => outcome,
                            Err(_) => {
                                // A failed quality pass must not strand a replay producer
                                // or silently disable corrections for the rest of a live
                                // session. Do not include the panic payload: decoders may
                                // include transcript or model contents in it.
                                let _ = results_tx.send(ConfirmLaneEvent::Warning {
                                    reason: "confirm_worker_failed".to_owned(),
                                    detail: serde_json::json!({
                                        "detail": "quality decoder panicked; confirmation disabled; fast transcript retained",
                                        "utterance_id": job.utterance_id,
                                    }),
                                });
                                let mut state = queue_mtx.lock().expect("confirm queue poisoned");
                                state.shutdown = true;
                                state.jobs.clear();
                                worker_depth.store(0, std::sync::atomic::Ordering::Release);
                                break;
                            }
                        };
                        match outcome {
                            DecodeOutcome::Aborted => break,
                            DecodeOutcome::Unavailable(detail) => {
                                // Locked graceful-degradation shape: warn once,
                                // disable the lane, keep the session alive.
                                let _ = results_tx.send(ConfirmLaneEvent::Warning {
                                    reason: "quality_model_unavailable".to_owned(),
                                    detail: serde_json::json!({ "detail": detail }),
                                });
                                // Poison-pill the queue: everything already
                                // queued is skipped silently (the fast text is
                                // already published history). Depth resets to
                                // zero — nothing remains queued or in flight,
                                // so session-end drain must not report
                                // phantom abandons.
                                {
                                    let mut state =
                                        queue_mtx.lock().expect("confirm queue poisoned");
                                    // Disable submissions while holding the same mutex used by
                                    // `submit`. If shutdown were published after releasing this
                                    // lock, a producer could enqueue between `clear` and the
                                    // worker's exit, stranding a job in a lane with no consumer.
                                    state.shutdown = true;
                                    state.jobs.clear();
                                    // SAFETY: publish the warning before publishing idle. `drain`
                                    // uses an Acquire load before its final channel sweep, so a
                                    // completed warning cannot be stranded in `results_rx` merely
                                    // because the worker reached depth zero first.
                                    worker_depth.store(0, std::sync::atomic::Ordering::Release);
                                }
                                break;
                            }
                            DecodeOutcome::Failed(detail) => {
                                tracing::info!(
                                    utterance_id = job.utterance_id,
                                    queue_depth,
                                    verdict = "failed",
                                    wer_drift = -1.0_f64,
                                    "confirm job failed"
                                );
                                let _ = results_tx.send(ConfirmLaneEvent::Warning {
                                    reason: "confirm_job_failed".to_owned(),
                                    detail: serde_json::json!({
                                        "detail": detail,
                                        "utterance_id": job.utterance_id,
                                    }),
                                });
                            }
                            DecodeOutcome::Incomplete(dropped) => {
                                // Do not submit partial-audio evidence to the
                                // correction tracker or carry it as a prompt.
                                // Later jobs remain eligible for confirmation.
                                let _ = results_tx.send(ConfirmLaneEvent::Warning {
                                    reason: "confirm_decode_incomplete".to_owned(),
                                    detail: decode_gap_detail(
                                        job.utterance_id,
                                        job.start_sec,
                                        &dropped,
                                        DecodeGapPhase::Quality,
                                    ),
                                });
                            }
                            DecodeOutcome::Segments(mut segments, quality_model_id) => {
                                if let Err(error) =
                                    confirm_segments_to_session_time(job.start_sec, &mut segments)
                                {
                                    let _ = results_tx.send(ConfirmLaneEvent::Warning {
                                        reason: "confirm_job_failed".to_owned(),
                                        detail: serde_json::json!({
                                            "detail": error.to_string(),
                                            "utterance_id": job.utterance_id,
                                        }),
                                    });
                                    worker_depth
                                        .fetch_sub(1, std::sync::atomic::Ordering::Release);
                                    continue;
                                }
                                let decode_ms = decode_started.elapsed().as_millis() as u64;
                                let window_id = u64::from(job.utterance_id);
                                let fast_confidence = measured_confidence(job.committed_confidence);
                                let compare_confidence = fast_confidence.is_some()
                                    && !segments.is_empty()
                                    && segments.iter().all(|segment| {
                                        measured_confidence(segment.confidence).is_some()
                                    });
                                let fast_segment = crate::model::TranscriptionSegment {
                                    start_sec: Some(job.start_sec),
                                    end_sec: None,
                                    text: job.committed_text.clone(),
                                    speaker: None,
                                    confidence: fast_confidence,
                                };
                                tracker.register_partial(crate::speculation::PartialTranscript::new(
                                    window_id,
                                    window_id,
                                    "fast".to_owned(),
                                    vec![fast_segment],
                                    0,
                                    chrono::Utc::now().to_rfc3339(),
                                ));
                                // Unknown evidence removes only the confidence criterion.
                                // Complete quality text can still confirm, repair, or recover
                                // an utterance whose fast decode committed no words.
                                let mapped = match tracker
                                    .submit_quality_result_with_confidence_comparison(
                                        window_id,
                                        &quality_model_id,
                                        segments,
                                        decode_ms,
                                        compare_confidence,
                                    )
                                {
                                    Ok(crate::speculation::CorrectionDecision::Confirm {
                                        drift,
                                        ..
                                    }) => {
                                        prev_confirmed_text = job.committed_text.clone();
                                        tracing::info!(
                                            utterance_id = job.utterance_id,
                                            queue_depth,
                                            decode_ms,
                                            verdict = "confirm",
                                            wer_drift = drift.wer_approx,
                                            "confirm verdict"
                                        );
                                        ConfirmVerdict {
                                            utterance_id: job.utterance_id,
                                            confirmed: true,
                                            correction_id: 0,
                                            corrected_segments: Vec::new(),
                                            drift_wer: drift.wer_approx,
                                            drift_confidence_delta: compare_confidence
                                                .then_some(drift.confidence_delta),
                                            drift_edit_distance: drift.text_edit_distance,
                                            decode_ms,
                                            quality_model_id,
                                        }
                                    }
                                    Ok(crate::speculation::CorrectionDecision::Correct {
                                        correction,
                                    }) => {
                                        prev_confirmed_text = correction
                                            .corrected_segments
                                            .iter()
                                            .map(|segment| segment.text.trim())
                                            .filter(|text| !text.is_empty())
                                            .collect::<Vec<_>>()
                                            .join(" ");
                                        tracing::info!(
                                            utterance_id = job.utterance_id,
                                            queue_depth,
                                            decode_ms,
                                            verdict = "correct",
                                            wer_drift = correction.drift.wer_approx,
                                            correction_id = correction.correction_id,
                                            "confirm verdict"
                                        );
                                        ConfirmVerdict {
                                            utterance_id: job.utterance_id,
                                            confirmed: false,
                                            correction_id: correction.correction_id,
                                            corrected_segments: correction.corrected_segments,
                                            drift_wer: correction.drift.wer_approx,
                                            drift_confidence_delta: compare_confidence
                                                .then_some(correction.drift.confidence_delta),
                                            drift_edit_distance: correction
                                                .drift
                                                .text_edit_distance,
                                            decode_ms,
                                            quality_model_id: correction.quality_model_id,
                                        }
                                    }
                                    Err(error) => {
                                        let _ = results_tx.send(ConfirmLaneEvent::Warning {
                                            reason: "confirm_job_failed".to_owned(),
                                            detail: serde_json::json!({
                                                "detail": error.to_string(),
                                                "utterance_id": job.utterance_id,
                                            }),
                                        });
                                        worker_depth
                                            .fetch_sub(1, std::sync::atomic::Ordering::Release);
                                        continue;
                                    }
                                };
                                let _ = results_tx.send(ConfirmLaneEvent::Verdict(mapped));
                            }
                        }
                        // SAFETY: every result publication is sequenced before this Release.
                        // `drain` observes completion with Acquire and then performs a final
                        // channel sweep, preserving completed verdicts at the idle boundary.
                        worker_depth.fetch_sub(1, std::sync::atomic::Ordering::Release);
                    }
                })
        };
        if let Err(error) = spawned {
            // Worker threads are best-effort infrastructure; if the OS
            // refuses the thread the session degrades to fast-only.
            // Disable BOTH backpressure modes. Otherwise the live path keeps
            // allocating PCM jobs for a queue that can never be consumed.
            shared.0.lock().expect("confirm queue poisoned").shutdown = true;
            let _ = results_tx.send(ConfirmLaneEvent::Warning {
                reason: "confirm_worker_unavailable".to_owned(),
                detail: serde_json::json!({
                    "detail": format!("could not start quality worker: {error}"),
                }),
            });
        }
        Self {
            shared,
            backpressure,
            abort,
            results_tx,
            results_rx,
            depth,
        }
    }
    /// Enqueue one closed utterance. Under [`ConfirmBackpressure::DropOldest`]
    /// this NEVER blocks: when the queue is at its bound, the oldest
    /// unconfirmed job is dropped and reported so the session loop can emit
    /// the `confirm_lag` warning. Under [`ConfirmBackpressure::Block`] it waits
    /// for the worker to take a job, cancellation, or lane shutdown. Returns
    /// whether the job was accepted so the caller only tracks pending work
    /// that can actually produce a verdict.
    pub(crate) fn submit(&self, job: ConfirmJob, is_cancelled: &dyn Fn() -> bool) -> bool {
        let (queue_mtx, queue_cv) = &*self.shared;
        let mut state = queue_mtx.lock().expect("confirm queue poisoned");
        if self.backpressure == ConfirmBackpressure::Block {
            while !state.shutdown && state.jobs.len() >= state.bound.max(1) {
                if is_cancelled() {
                    return false;
                }
                // Cancellation is not a queue notification. A bounded poll
                // keeps Ctrl-C responsive even while the decoder is busy.
                (state, _) = queue_cv
                    .wait_timeout(state, std::time::Duration::from_millis(50))
                    .expect("confirm queue poisoned");
            }
        }
        if state.shutdown || is_cancelled() {
            return false;
        }
        let mut dropped = None;
        while state.jobs.len() >= state.bound {
            if let Some(old) = state.jobs.pop_front() {
                dropped = Some(old.utterance_id);
                self.depth
                    .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                break;
            }
        }
        state.jobs.push_back(job);
        self.depth
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        drop(state);
        queue_cv.notify_one();
        if let Some(utterance_id) = dropped {
            let _ = self.results_tx.send(ConfirmLaneEvent::DroppedOldest {
                utterance_id,
                queue_bound: self.bound(),
            });
        }
        true
    }

    fn bound(&self) -> usize {
        self.shared.0.lock().expect("confirm queue poisoned").bound
    }

    pub(crate) fn try_recv(&self) -> Option<ConfirmLaneEvent> {
        self.results_rx.try_recv().ok()
    }

    /// Session-end collection: gather worker events for up to `drain_sec`,
    /// then shut the lane down (queue cleared, abort fired so an in-flight
    /// decode checkpoints out promptly). Returns the collected events plus
    /// the number of jobs abandoned unfinished (0 when the lane drained
    /// cleanly). Never blocks past `drain_sec`.
    pub(crate) fn drain(
        &self,
        drain_sec: f64,
        is_cancelled: &dyn Fn() -> bool,
    ) -> (Vec<ConfirmLaneEvent>, usize) {
        let deadline =
            std::time::Instant::now() + std::time::Duration::from_secs_f64(drain_sec.max(0.0));
        self.drain_inner(Some(deadline), is_cancelled)
    }

    /// Session-end collection for unpaced file replay (bd-fdk6): wait for
    /// EVERY queued and in-flight confirm, with no wall-clock deadline, so the
    /// verdict stream does not depend on host speed. Stops early only when
    /// `is_cancelled` fires (Ctrl-C) or the worker thread has exited; whatever
    /// is still unfinished then is reported as abandoned, exactly like
    /// [`Self::drain`].
    pub(crate) fn drain_until_idle(
        &self,
        is_cancelled: &dyn Fn() -> bool,
    ) -> (Vec<ConfirmLaneEvent>, usize) {
        self.drain_inner(None, is_cancelled)
    }

    fn drain_inner(
        &self,
        deadline: Option<std::time::Instant>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> (Vec<ConfirmLaneEvent>, usize) {
        let mut events = Vec::new();
        loop {
            // Drain everything already visible before consulting the depth. This also
            // collects events completed between the session loop's last poll and drain.
            while let Ok(event) = self.results_rx.try_recv() {
                events.push(event);
            }
            // SAFETY: worker completion is a Release publication after its channel send.
            // Seeing zero with Acquire makes the final channel sweep below observe every
            // event from completed jobs instead of losing the last verdict at shutdown.
            if self.depth.load(std::sync::atomic::Ordering::Acquire) == 0 {
                events.extend(self.results_rx.try_iter());
                break;
            }
            // A worker that exited (poison pill, abort, panic) can never finish
            // the remaining depth; `ConfirmWorkerExit` published `shutdown`
            // after the worker's last send, so sweep once more and stop.
            if self
                .shared
                .0
                .lock()
                .expect("confirm queue poisoned")
                .shutdown
            {
                events.extend(self.results_rx.try_iter());
                break;
            }
            if is_cancelled() {
                break;
            }
            let now = std::time::Instant::now();
            if deadline.is_some_and(|deadline| now >= deadline) {
                break;
            }
            let wait = deadline.map_or(std::time::Duration::from_millis(50), |deadline| {
                std::time::Duration::from_millis(50).min(deadline.saturating_duration_since(now))
            });
            match self.results_rx.recv_timeout(wait) {
                Ok(event) => events.push(event),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        self.shutdown();
        let abandoned = self.depth.load(std::sync::atomic::Ordering::Acquire);
        if abandoned == 0 {
            // The final decode can finish while the deadline/cancellation
            // check is running, after the last sweep above. Its Release
            // publication proves the result was sent before this idle read.
            events.extend(self.results_rx.try_iter());
        }
        (events, abandoned)
    }

    fn shutdown(&self) {
        // Also used by Drop on capture, persistence, emitter, and decoder
        // errors. Publish cancellation before waking the worker so it cannot
        // start another expensive decode while its owner is unwinding.
        self.abort.store(true, std::sync::atomic::Ordering::Release);
        let (queue_mtx, queue_cv) = &*self.shared;
        let mut state = queue_mtx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.shutdown = true;
        state.jobs.clear();
        drop(state);
        queue_cv.notify_all();
    }
}

impl Drop for ConfirmLane {
    fn drop(&mut self) {
        // No blocking join: in-flight inference exits through its checkpoint,
        // and an idle worker is explicitly awakened to release its model.
        // Previously every early-return path could leak the worker forever.
        self.shutdown();
    }
}

/// Compute widths of the live lanes, `(fast, confirm)`, from the process
/// default width `default_width` (`RAYON_NUM_THREADS`, else
/// `default_threads()`; listen has no `--threads`)
/// (bd-threads-unclamped-pools-never-retired-7kuk).
///
/// Each lane decodes on its own compute pool, and both can decode at once, so
/// two default-width pools ran up to twice the default. With a confirm lane
/// the two split the default instead: the fast lane, whose latency is the
/// live caption, gets `ceil(default / 2)` and the confirm lane the remaining
/// `floor(default / 2)`, each at least 1 (a default of 1 still runs one worker
/// per lane). Without a confirm lane the fast lane keeps the whole default.
pub(crate) fn live_lane_compute_threads(
    default_width: usize,
    confirm_lane: bool,
) -> (usize, usize) {
    let default_width = default_width.max(1);
    if !confirm_lane {
        return (default_width, 0);
    }
    let fast = default_width.div_ceil(2);
    (fast, (default_width - fast).max(1))
}

/// Decide confirm-lane enablement + quality-model label up front (session
/// start stays fast: resolution is a cheap path stat, the LOAD stays lazy on
/// the worker thread). Matrix (polish round 1 item 2):
/// - `Disabled` => off.
/// - `Auto` => ON iff the turbo package is installed AND the fast lane did
///   NOT fall back to turbo (self-confirmation is meaningless).
/// - `Explicit(spec)` => honored unless `spec` IS the effective fast model.
///   Missing or invalid explicit models reach the lazy worker, which emits
///   `quality_model_unavailable` once before continuing fast-only.
pub(crate) fn resolve_confirm_lane(
    setting: &QualityModelSetting,
    effective_fast_label: &str,
) -> Option<String> {
    match setting {
        QualityModelSetting::Disabled => None,
        QualityModelSetting::Auto => {
            if effective_fast_label == CONFIRM_QUALITY_MODEL_DEFAULT {
                return None;
            }
            crate::native_engine::resolve_model(CONFIRM_QUALITY_MODEL_DEFAULT)
                .ok()
                .map(|_| CONFIRM_QUALITY_MODEL_DEFAULT.to_owned())
        }
        QualityModelSetting::Explicit(spec) => {
            if spec == effective_fast_label {
                return None;
            }
            // Do not erase an explicit request with a best-effort existence
            // probe. Authentication and loading belong to the lazy worker,
            // whose unavailable outcome is observable and disables the lane.
            Some(spec.clone())
        }
    }
}

// ---------------------------------------------------------------------------
// bd-rt-persist-a66y: utterance-granular SQLite persistence for live runs
// ---------------------------------------------------------------------------

const LISTEN_PERSIST_FLUSH_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);
const LISTEN_PERSIST_FLUSH_ROWS: usize = 64;
const LISTEN_PERSIST_FLUSH_BYTES: usize = 256 * 1024;
const LISTEN_PERSIST_MAX_PENDING_ROWS: usize = 1024;
const LISTEN_PERSIST_MAX_PENDING_BYTES: usize = 4 * 1024 * 1024;
const LISTEN_WARNING_SUMMARY_LIMIT: usize = 64;
const LISTEN_WARNING_REASON_MAX_BYTES: usize = 256;
const LISTEN_WARNING_SUMMARY_OVERFLOW: &str = "warning_summary_truncated";

/// Serialize into a bounded temporary, before admitting either an event or
/// its segment. A malformed/oversized producer cannot allocate another
/// unbounded transcript copy merely by reaching the persistence boundary.
fn serialized_listen_event(value: &serde_json::Value) -> FwResult<String> {
    struct EventBuffer(Vec<u8>);
    impl std::io::Write for EventBuffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if bytes.len() > LISTEN_PERSIST_MAX_PENDING_BYTES.saturating_sub(self.0.len()) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "live persistence event exceeds the 4 MiB pending limit",
                ));
            }
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut output = EventBuffer(Vec::new());
    serde_json::to_writer(&mut output, value)
        .map_err(|error| FwError::Storage(error.to_string()))?;
    String::from_utf8(output.0).map_err(|error| FwError::Storage(error.to_string()))
}

/// Crash-durable sink for one live session. One session = ONE run row
/// (`backend = "native-listen"`). Closed utterances append their complete
/// text atomically; periodic/size flushes also preserve exact event prefixes
/// and any open-utterance deltas. Every successful flush advances
/// `finished_at` to a "last known alive" wall time (runs.finished_at is NOT
/// NULL; an interrupted session lacks its session-end marker).
/// `transcript.partial` events remain ephemeral and are never persisted.
pub(crate) struct ListenPersistSink {
    store: crate::storage::RunStore,
    run_id: String,
    translate: bool,
    pending_segments: Vec<crate::storage::ListenSegmentRow>,
    pending_events: Vec<crate::storage::ListenEventRow>,
    /// Closed utterance text since the last successful transaction. Durable
    /// history lives in SQLite; retaining its full prefix here would grow
    /// memory for the lifetime of a microphone session.
    pending_transcript: String,
    /// Owned string bytes plus row storage, bounded even if writes keep
    /// failing. Rejected admission leaves the exact retryable prefix intact.
    pending_bytes: usize,
    last_flush_attempt: std::time::Instant,
    last_flush_failed: bool,
    /// Streamed SHA-256 over the concatenated session PCM (16 kHz mono f32,
    /// little-endian), fed as audio arrives. Schema-coherent integrity
    /// metadata ONLY: the audio itself is not retained, so nothing can
    /// verify it today (round-2 anti-ceremony correction). It becomes a
    /// verifiable reference only if `--keep-session-audio` ever lands.
    pcm_hasher: sha2::Sha256,
    next_segment_idx: usize,
}

impl ListenPersistSink {
    /// Open the store, insert the run row, and start the envelope.
    pub(crate) fn open(
        db_path: &std::path::Path,
        run_id: &str,
        started_at_rfc3339: &str,
        input_path_label: &str,
        request_json: &str,
        translate: bool,
    ) -> FwResult<Self> {
        let store = crate::storage::RunStore::open(db_path)?;
        store.listen_open_run(&crate::storage::ListenRunOpen {
            run_id,
            started_at_rfc3339,
            input_path: input_path_label,
            request_json,
        })?;
        Ok(Self {
            store,
            run_id: run_id.to_owned(),
            translate,
            pending_segments: Vec::new(),
            pending_events: Vec::new(),
            pending_transcript: String::new(),
            pending_bytes: 0,
            last_flush_attempt: std::time::Instant::now(),
            last_flush_failed: false,
            pcm_hasher: sha2::Digest::new(),
            next_segment_idx: 0,
        })
    }

    /// Feed resampled 16 kHz mono session PCM into the streamed hash.
    pub(crate) fn feed_pcm(&mut self, samples: &[f32]) {
        use sha2::Digest as _;
        for sample in samples {
            self.pcm_hasher.update(sample.to_le_bytes());
        }
    }

    fn pending_rows(&self) -> usize {
        self.pending_segments.len() + self.pending_events.len()
    }

    fn flush_due(&self, now: std::time::Instant) -> bool {
        self.pending_rows() > 0
            && (now.saturating_duration_since(self.last_flush_attempt)
                >= LISTEN_PERSIST_FLUSH_INTERVAL
                || (!self.last_flush_failed
                    && (self.pending_rows() >= LISTEN_PERSIST_FLUSH_ROWS
                        || self.pending_bytes >= LISTEN_PERSIST_FLUSH_BYTES)))
    }

    fn reserve_pending(&mut self, rows: usize, bytes: usize, timestamp: &str) -> FwResult<()> {
        if rows > LISTEN_PERSIST_MAX_PENDING_ROWS || bytes > LISTEN_PERSIST_MAX_PENDING_BYTES {
            return Err(FwError::Storage(
                "live persistence item exceeds the bounded pending buffer; stopped before admission"
                    .to_owned(),
            ));
        }
        if rows > LISTEN_PERSIST_MAX_PENDING_ROWS.saturating_sub(self.pending_rows())
            || bytes > LISTEN_PERSIST_MAX_PENDING_BYTES.saturating_sub(self.pending_bytes)
        {
            // One final real write attempt may make room after a transient
            // outage. Never drop old rows or continue a supposedly durable
            // session after this exact prefix can no longer be retained.
            self.flush_utterance(timestamp).map_err(|error| {
                FwError::Storage(format!(
                    "live persistence backlog reached its bound; stopped before admitting more data \
                     (retained {} rows, {} bytes): {error}",
                    self.pending_rows(),
                    self.pending_bytes,
                ))
            })?;
        }
        Ok(())
    }

    /// Buffer one stream event and, for a delta, its segment in a single
    /// admission decision. A flush/capacity error cannot separate the row
    /// from the exact event that owns it.
    fn record_stream_event(
        &mut self,
        seq: u64,
        timestamp: &str,
        event_name: &str,
        value: &serde_json::Value,
        closed_transcript: Option<&str>,
    ) -> FwResult<()> {
        if closed_transcript.is_some() && event_name != "utterance_end" {
            return Err(FwError::ContractViolation(
                "closed live transcript requires its utterance_end event".to_owned(),
            ));
        }
        if event_name == "transcript.partial" {
            return Ok(());
        }
        let payload_json = serialized_listen_event(value)?;
        let delta = if event_name == "transcript.delta" {
            let invalid =
                || FwError::ContractViolation("invalid live delta persistence fields".to_owned());
            Some((
                value
                    .get("t0_sec")
                    .and_then(serde_json::Value::as_f64)
                    .ok_or_else(invalid)?,
                value
                    .get("t1_sec")
                    .and_then(serde_json::Value::as_f64)
                    .ok_or_else(invalid)?,
                value
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(invalid)?,
                value.get("confidence").and_then(serde_json::Value::as_f64),
            ))
        } else {
            None
        };
        let bytes = payload_json.len()
            + timestamp.len()
            + event_name.len()
            + std::mem::size_of::<crate::storage::ListenEventRow>()
            + delta.map_or(0, |(_, _, text, _)| {
                text.len() + std::mem::size_of::<crate::storage::ListenSegmentRow>()
            });
        let suffix = closed_transcript.filter(|text| !text.is_empty());
        // Reserve the optional separator conservatively: a capacity flush
        // may clear the older suffix before this complete close is admitted.
        self.reserve_pending(
            1 + usize::from(delta.is_some()),
            bytes + suffix.map_or(0, |text| text.len() + 1),
            timestamp,
        )?;
        if let Some((start_sec, end_sec, text, confidence)) = delta {
            let next = self
                .next_segment_idx
                .checked_add(1)
                .ok_or_else(|| FwError::Storage("live segment index exceeded usize".to_owned()))?;
            self.pending_segments
                .push(crate::storage::ListenSegmentRow {
                    idx: self.next_segment_idx,
                    start_sec,
                    end_sec,
                    text: text.to_owned(),
                    confidence,
                });
            self.next_segment_idx = next;
        }
        self.pending_events.push(crate::storage::ListenEventRow {
            seq,
            ts_rfc3339: timestamp.to_owned(),
            code: event_name.to_owned(),
            payload_json,
        });
        self.pending_bytes += bytes;
        if let Some(text) = suffix {
            if !self.pending_transcript.is_empty() {
                self.pending_transcript.push(' ');
                self.pending_bytes += 1;
            }
            self.pending_transcript.push_str(text);
            self.pending_bytes += text.len();
        }
        Ok(())
    }

    /// Buffer an event without deriving a delta (terminal events and the
    /// lower-level transaction fixtures use this path).
    pub(crate) fn record_event(
        &mut self,
        seq: u64,
        ts_rfc3339: &str,
        event_name: &str,
        value: &serde_json::Value,
    ) -> FwResult<()> {
        if event_name == "transcript.partial" {
            return Ok(());
        }
        let payload_json = serialized_listen_event(value)?;
        let bytes = payload_json.len()
            + ts_rfc3339.len()
            + event_name.len()
            + std::mem::size_of::<crate::storage::ListenEventRow>();
        self.reserve_pending(1, bytes, ts_rfc3339)?;
        self.pending_events.push(crate::storage::ListenEventRow {
            seq,
            ts_rfc3339: ts_rfc3339.to_owned(),
            code: event_name.to_owned(),
            payload_json,
        });
        self.pending_bytes += bytes;
        Ok(())
    }

    /// Buffer one committed delta slice of the open utterance.
    #[cfg(test)]
    pub(crate) fn record_delta(
        &mut self,
        start_sec: f64,
        end_sec: f64,
        text: &str,
        confidence: Option<f64>,
    ) -> FwResult<()> {
        let bytes = text.len() + std::mem::size_of::<crate::storage::ListenSegmentRow>();
        self.reserve_pending(1, bytes, "")?;
        let idx = self.next_segment_idx;
        self.next_segment_idx += 1;
        self.pending_segments
            .push(crate::storage::ListenSegmentRow {
                idx,
                start_sec,
                end_sec,
                text: text.to_owned(),
                confidence,
            });
        self.pending_bytes += bytes;
        Ok(())
    }

    /// Buffer closed-utterance text for the next atomic append to SQLite.
    #[cfg(test)]
    pub(crate) fn append_transcript(&mut self, utterance_text: &str) -> FwResult<()> {
        if utterance_text.is_empty() {
            return Ok(());
        }
        let bytes = utterance_text.len() + usize::from(!self.pending_transcript.is_empty());
        let timestamp = self
            .pending_events
            .last()
            .map(|event| event.ts_rfc3339.clone());
        self.reserve_pending(0, bytes, timestamp.as_deref().unwrap_or_default())?;
        if !self.pending_transcript.is_empty() {
            self.pending_transcript.push(' ');
        }
        self.pending_transcript.push_str(utterance_text);
        self.pending_bytes += bytes;
        Ok(())
    }

    /// Durability point: append pending segments, events, and complete closed
    /// text atomically, then advance the last-known-alive timestamp. Open
    /// deltas may flush without being appended to the transcript summary.
    pub(crate) fn flush_utterance(&mut self, now_rfc3339: &str) -> FwResult<()> {
        if self.pending_segments.is_empty()
            && self.pending_events.is_empty()
            && self.pending_transcript.is_empty()
        {
            return Ok(());
        }
        self.last_flush_attempt = std::time::Instant::now();
        let result = self.store.listen_flush_utterance(
            &self.run_id,
            &self.pending_segments,
            &self.pending_events,
            &self.pending_transcript,
            now_rfc3339,
        );
        self.last_flush_failed = result.is_err();
        if let Some(projection) = result? {
            self.next_segment_idx = projection.next_segment_idx;
        }
        self.pending_segments.clear();
        self.pending_events.clear();
        // A recovered backlog can be much larger than one utterance. Release
        // its allocation too, instead of retaining its high-water capacity
        // for the rest of a long session.
        self.pending_transcript = String::new();
        self.pending_bytes = 0;
        Ok(())
    }

    /// Close the run: drain retained segments and remaining events, write true
    /// end time + final stats/warnings + finalized replay envelope with the
    /// PCM hash.
    pub(crate) fn close(
        &mut self,
        warnings_json: &str,
        finished_at_rfc3339: &str,
        language: Option<&str>,
    ) -> FwResult<String> {
        use sha2::Digest as _;
        // A failed terminal transaction must leave the exact retryable prefix
        // intact. Failure recovery still owns this sink and may flush it.
        let pcm_sha256 = format!("{:x}", self.pcm_hasher.clone().finalize());
        let replay_json = serde_json::json!({
            "kind": "live-session",
            "pcm_sha256": pcm_sha256,
            "live_note": "audio not retained; hash is an integrity fingerprint, not a replayable reference",
        })
        .to_string();
        // Batch-shaped summary so the EXISTING loaders (`fw runs show`,
        // load_run_details) consume listen rows unchanged. The closing
        // transaction supplies the complete authoritative transcript from
        // SQLite, including any retained suffix or quality corrections.
        // Segments stay empty: their table is the authoritative store.
        let raw_output = if self.translate {
            serde_json::json!({"task": "translate", "output_language": "en"})
        } else {
            serde_json::json!({})
        };
        let result_json = serde_json::json!({
            "backend": "native_listen",
            "transcript": "",
            "language": language,
            "segments": [],
            "acceleration": null,
            "raw_output": raw_output,
            "artifact_paths": [],
        })
        .to_string();
        self.store
            .listen_close_run(&crate::storage::ListenCloseRow {
                run_id: &self.run_id,
                segments: &self.pending_segments,
                events: &self.pending_events,
                result_json: &result_json,
                warnings_json,
                replay_json: &replay_json,
                pending_transcript: &self.pending_transcript,
                finished_at_rfc3339,
            })?;
        self.pending_segments.clear();
        self.pending_events.clear();
        self.pending_transcript = String::new();
        self.pending_bytes = 0;
        Ok(pcm_sha256)
    }
}

fn listen_event_identity(value: &serde_json::Value, expected_seq: u64) -> FwResult<(&str, &str)> {
    let event_name = value
        .get("event")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            FwError::ContractViolation(
                "listen event is missing its required string `event` field".to_owned(),
            )
        })?;
    let event_seq = value
        .get("seq")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            FwError::ContractViolation(format!(
                "listen event `{event_name}` is missing its required integer `seq` field"
            ))
        })?;
    if event_seq != expected_seq {
        return Err(FwError::ContractViolation(format!(
            "listen event `{event_name}` has seq {event_seq}, expected {expected_seq}"
        )));
    }
    let timestamp = value
        .get("ts")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            FwError::ContractViolation(format!(
                "listen event `{event_name}` is missing its required string `ts` field"
            ))
        })?;
    Ok((event_name, timestamp))
}

fn record_warning_summary(warnings: &mut Vec<String>, reason: &str) {
    if warnings.iter().any(|known| known == reason) {
        return;
    }
    if reason.len() <= LISTEN_WARNING_REASON_MAX_BYTES
        && warnings.len() < LISTEN_WARNING_SUMMARY_LIMIT
    {
        warnings.push(reason.to_owned());
    } else if !warnings
        .iter()
        .any(|known| known == LISTEN_WARNING_SUMMARY_OVERFLOW)
    {
        warnings.push(LISTEN_WARNING_SUMMARY_OVERFLOW.to_owned());
    }
}

/// Flush silence/heartbeat history independently of utterance endings. A
/// transient error retains the exact batch and emits a normal warning; a
/// later admission that cannot fit after its final flush attempt is fatal.
fn flush_listen_events_if_due(
    run_id: &str,
    timestamp: &str,
    seq: &mut u64,
    emit: &mut dyn FnMut(serde_json::Value) -> FwResult<()>,
    sink: &mut Option<ListenPersistSink>,
    persist_warnings: &mut Vec<String>,
) -> FwResult<()> {
    let result = sink
        .as_mut()
        .filter(|sink| sink.flush_due(std::time::Instant::now()))
        .map(|sink| sink.flush_utterance(timestamp));
    if let Some(Err(error)) = result {
        record_and_emit_listen_value(
            robot::listen_warning_value(
                run_id,
                *seq,
                timestamp,
                "persist_degraded",
                serde_json::json!({
                    "detail": format!("periodic live flush failed; exact pending data retained for retry: {error}"),
                    "pending_row_limit": LISTEN_PERSIST_MAX_PENDING_ROWS,
                    "pending_byte_limit": LISTEN_PERSIST_MAX_PENDING_BYTES,
                }),
            ),
            seq,
            emit,
            sink,
            persist_warnings,
        )?;
    }
    Ok(())
}

/// Inspect, persist, and emit one already-owned event value. The constructor
/// runs before this function exactly once; persistence serializes this same
/// value, including its timestamp, before ownership moves to the emitter.
fn record_and_emit_listen_value(
    value: serde_json::Value,
    seq: &mut u64,
    emit: &mut dyn FnMut(serde_json::Value) -> FwResult<()>,
    sink: &mut Option<ListenPersistSink>,
    persist_warnings: &mut Vec<String>,
) -> FwResult<()> {
    record_and_emit_listen_value_with_transcript(value, None, seq, emit, sink, persist_warnings)
}

/// An utterance's full text can exceed its capped public end-event field.
/// Carry that text beside the owned event so admission and persistence stay
/// atomic without reconstructing it from a truncated summary.
fn record_and_emit_listen_value_with_transcript(
    value: serde_json::Value,
    closed_transcript: Option<&str>,
    seq: &mut u64,
    emit: &mut dyn FnMut(serde_json::Value) -> FwResult<()>,
    sink: &mut Option<ListenPersistSink>,
    persist_warnings: &mut Vec<String>,
) -> FwResult<()> {
    let (event_name, timestamp) = listen_event_identity(&value, *seq)?;
    let next_seq = (*seq).checked_add(1).ok_or_else(|| {
        FwError::ContractViolation("listen event sequence overflowed u64".to_owned())
    })?;
    // The close seam flushes its admitted end event and full text together.
    // Persistence warnings avoid recursively retrying their own failed flush.
    let deferred_flush = event_name == "utterance_end"
        || (event_name == "listen.warning"
            && value.get("reason").and_then(serde_json::Value::as_str) == Some("persist_degraded"));
    let run_id = value
        .get("run_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let timestamp = timestamp.to_owned();
    if let Some(sink) = sink.as_mut() {
        sink.record_stream_event(*seq, &timestamp, event_name, &value, closed_transcript)?;
    }
    if event_name == "listen.warning"
        && let Some(reason) = value.get("reason").and_then(serde_json::Value::as_str)
        && !persist_warnings.iter().any(|recorded| recorded == reason)
    {
        record_warning_summary(persist_warnings, reason);
    }
    // Admission owns this sequence even if the output pipe fails. Recovery
    // must append after the admitted event, never overwrite it with an error.
    *seq = next_seq;
    emit(value)?;
    if !deferred_flush {
        flush_listen_events_if_due(&run_id, &timestamp, seq, emit, sink, persist_warnings)?;
    }
    Ok(())
}

/// Stop the capture owner, record the terminal stats value, close its
/// persistence sink, then emit the exact same owned value. Capture cleanup
/// happens first so a surviving process tree cannot coexist with a durably
/// successful session row or `final: true` event.
#[allow(
    clippy::too_many_arguments,
    reason = "the terminal seam keeps capture, persistence, and exact event ownership explicit"
)]
fn stop_close_and_emit_final_listen_value(
    capture: &mut dyn crate::capture::CaptureSource,
    value: serde_json::Value,
    seq: &mut u64,
    emit: &mut dyn FnMut(serde_json::Value) -> FwResult<()>,
    sink: &mut Option<ListenPersistSink>,
    persist_warnings: &[String],
    finished_at_rfc3339: &dyn Fn() -> String,
    language: Option<&str>,
) -> FwResult<()> {
    capture.stop()?;
    let (event_name, timestamp) = listen_event_identity(&value, *seq)?;
    if event_name != "listen.session_stats"
        || value.get("final") != Some(&serde_json::Value::Bool(true))
    {
        return Err(FwError::ContractViolation(
            "listen success boundary requires final session stats".to_owned(),
        ));
    }
    let next_seq = seq.checked_add(1).ok_or_else(|| {
        FwError::ContractViolation("listen terminal event sequence overflowed u64".to_owned())
    })?;
    if let Some(sink) = sink.as_mut() {
        sink.record_event(*seq, timestamp, event_name, &value)?;
    }
    if let Some(sink) = sink.as_mut() {
        let provisional = sink.pending_events.last().ok_or_else(|| {
            FwError::ContractViolation("listen terminal event was not admitted".to_owned())
        })?;
        let provisional_bytes = provisional.payload_json.len()
            + provisional.ts_rfc3339.len()
            + provisional.code.len()
            + std::mem::size_of::<crate::storage::ListenEventRow>();
        let close_result = {
            let finished_at_rfc3339 = finished_at_rfc3339();
            sink.close(
                &serde_json::Value::Array(
                    persist_warnings
                        .iter()
                        .map(|reason| serde_json::json!(reason))
                        .collect::<Vec<_>>(),
                )
                .to_string(),
                &finished_at_rfc3339,
                language,
            )
        };
        if let Err(error) = close_result {
            // This success marker has not been emitted or committed. Keep
            // every earlier data event for the ordinary failure boundary.
            sink.pending_events.pop();
            sink.pending_bytes -= provisional_bytes;
            return Err(FwError::Storage(format!(
                "listen persistence failed on final close: {error}"
            )));
        }
    }
    *seq = next_seq;
    emit(value)?;
    // Keep the handle until delivery succeeds: a broken output pipe after a
    // durable close still needs a failed-session marker in local history.
    sink.take();
    Ok(())
}

/// Preserve admitted live data on every ordinary error exit. The CLI owns
/// terminal error delivery; this boundary writes its durable counterpart
/// without trying to use a possibly broken output stream for the data itself.
#[allow(clippy::too_many_arguments)]
fn finish_listen_session_outcome(
    outcome: FwResult<bool>,
    capture: &mut dyn crate::capture::CaptureSource,
    run_id: &str,
    seq: &mut u64,
    emit: &mut dyn FnMut(serde_json::Value) -> FwResult<()>,
    sink: &mut Option<ListenPersistSink>,
    now_rfc3339: &str,
) -> FwResult<bool> {
    let Err(original) = outcome else {
        return outcome;
    };
    let cleanup_error = capture.stop().err();
    if let Some(error) = &cleanup_error {
        tracing::error!(%error, %original, "capture cleanup after failed live session");
    }
    let recovery = (|| -> FwResult<()> {
        let Some(sink) = sink.as_mut() else {
            return Ok(());
        };
        // Save the exact admitted prefix before allocating or admitting a
        // failure marker. A marker failure must not strand recoverable words.
        sink.flush_utterance(now_rfc3339)?;
        let next_seq = seq.checked_add(1).ok_or_else(|| {
            FwError::ContractViolation("listen failure event sequence overflowed u64".to_owned())
        })?;
        let failure = serde_json::json!({
            "event": "run_error",
            "schema_version": robot::ROBOT_SCHEMA_VERSION,
            "run_id": run_id,
            "seq": *seq,
            "ts": now_rfc3339,
            "code": original.error_code(),
            "message": original.to_string(),
            "capture_cleanup_error": cleanup_error.as_ref().map(ToString::to_string),
        });
        sink.record_event(*seq, now_rfc3339, "run_error", &failure)?;
        *seq = next_seq;
        sink.flush_utterance(now_rfc3339)
    })();
    if let Err(error) = recovery {
        // Keep the initiating typed error (including cancellation and I/O)
        // while making a failed recovery visible to both logs and any live
        // consumer whose output stream still works.
        tracing::error!(%error, %original, "failed to persist live session recovery");
        let warning = robot::listen_warning_value(
            run_id,
            *seq,
            now_rfc3339,
            "persist_recovery_failed",
            serde_json::json!({
                "detail": error.to_string(),
                "original_code": original.error_code(),
                "detail_contract": "the last durable prefix is retained; pending live data could not be saved",
            }),
        );
        if let Some(next_seq) = seq.checked_add(1) {
            *seq = next_seq;
            if let Err(output_error) = emit(warning) {
                tracing::warn!(%output_error, "could not deliver live recovery warning");
            }
        }
    }
    Err(original)
}

/// Resources prepared before the ready event. Keeping acquisition outside the
/// driver also lets deterministic capture/decoder fixtures exercise the exact
/// production lifecycle, persistence, and failure-recovery paths.
struct PreparedListenSession {
    capture: OpenedCapture,
    resampler: Option<crate::capture::StreamingResampler>,
    fast_model_label: String,
    initial_language: Option<&'static str>,
    fallback_warning: Option<String>,
    confirm_label: Option<String>,
    confirm_lane: Option<ConfirmLane>,
    diarization_lane: Option<crate::listen_diarization::ListenDiarizationLane>,
    diarization_mode: crate::listen_diarization::ListenDiarizationMode,
    fast_lane_threads: usize,
    session_started: std::time::Instant,
}

type ListenFastDecoder<'a> = dyn FnMut(
        &[f32],
        &crate::native_engine::decode::DecodeParams,
        &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<crate::native_engine::decode::DecodeOutput>
    + 'a;

/// Run one live session, emitting NDJSON event values through `emit`.
/// Returns `Ok(cancelled)` — `true` when the session ended on Ctrl-C (the
/// caller maps that to exit code 130). Fatal errors propagate; the CLI
/// wrapper converts them to the terminal `run_error` event.
///
/// # Utterance lifecycle contract (bd-rt-endpoint-i3k2)
///
/// Every `speech_started` is matched by exactly one later `utterance_end`
/// carrying the same `utterance_id`; ids allocate monotonically from 1 and
/// utterances never nest. `speech_started` fires eagerly at VAD onset, so an
/// utterance whose decode commits nothing still closes with
/// `utterance_end{text:"", delta_count:0}` — empty-text utterance ends are
/// normal (breath/cough triggers), never an error. Deltas for an utterance
/// always precede its `utterance_end`, and the session's `seq` strictly
/// increases across every event.
pub fn run_listen_session(
    config: &ListenConfig,
    emit: &mut dyn FnMut(serde_json::Value) -> FwResult<()>,
    is_cancelled: &(dyn Fn() -> bool + Sync),
) -> FwResult<bool> {
    config.validate()?;
    let session_started = std::time::Instant::now();

    // Model first: session_start marks "ready" (agents key on it).
    let (model, fast_model_label, fallback_warning) = resolve_fast_model(config, is_cancelled)?;
    // Resolve the actual model's vocabulary before opening capture. Automatic
    // detection starts unpinned on multilingual models; English-only models
    // supply their known language even though their decode output omits it.
    let initial_language = model
        .loaded()
        .tokenizer
        .resolve_decode_language(config.language.as_deref())?;
    let checkpoint = || -> FwResult<()> {
        if is_cancelled() {
            Err(FwError::Cancelled("listen session interrupted".to_owned()))
        } else {
            Ok(())
        }
    };
    // Auto confirmation only offers turbo, which cannot confirm translations.
    let confirm_label =
        if config.translate && matches!(config.quality_model, QualityModelSetting::Auto) {
            None
        } else {
            resolve_confirm_lane(&config.quality_model, &fast_model_label)
        };
    let available_threads = crate::native_engine::effective_compute_threads(None);
    let speaker_threads = if config.diarization.is_some() {
        (available_threads / if confirm_label.is_some() { 3 } else { 2 }).max(1)
    } else {
        0
    };
    let (fast_lane_threads, confirm_lane_threads) = live_lane_compute_threads(
        available_threads.saturating_sub(speaker_threads).max(1),
        confirm_label.is_some(),
    );
    // A requested speaker model must be ready before opening capture: its
    // authentication/load must not consume the input ring or create a hole at
    // the beginning of the session's speaker state.
    let diarization_mode = crate::listen_diarization::ListenDiarizationMode::for_session(
        config.source.is_unpaced_replay(),
        config.max_seconds,
    );
    let diarization_lane = config
        .diarization
        .as_ref()
        .map(|settings| {
            crate::listen_diarization::ListenDiarizationLane::open(
                settings,
                speaker_threads,
                diarization_mode,
                &checkpoint,
            )
        })
        .transpose()?;
    let (capture, capture_backend, device_label, capture_warning) = open_capture_source(config)?;
    // A source can supply its rate/channel layout only after opening (notably
    // cpal device discovery and WAV headers). Complete the allocation-safety
    // check before spawning the confirm lane, opening persistence, or emitting
    // session_start, whose contract means the session is ready.
    let resampler = if capture.sample_rate() != SAMPLE_RATE as u32 || capture.channels() != 1 {
        Some(crate::capture::StreamingResampler::new(
            capture.sample_rate(),
            capture.channels(),
            SAMPLE_RATE as u32,
        )?)
    } else {
        None
    };

    // Confirm lane (bd-rt-confirm-lane-3okr): resolve enablement + label
    // up front (cheap stat), spawn the worker; the model LOAD itself stays
    // lazy on the worker thread so time-to-session_start is unaffected.
    let confirm_lane = confirm_label.as_ref().map(|spec| {
        let spec_owned = spec.clone();
        let custom_vocab = config.custom_vocab.clone();
        let carry_prompt = config.buffer.prompt_carry;
        let translate = config.translate;
        let mut loaded: Option<(
            std::sync::Arc<crate::native_engine::NativeWhisperModel>,
            String,
        )> = None;
        let decoder: QualityDecoder = Box::new(move |job, prev_confirmed, is_abort| {
            let (model, label) = match loaded.as_ref() {
                Some(pair) => pair.clone(),
                None => {
                    let resolved =
                        resolve_listen_model_source(&spec_owned, is_abort).and_then(|source| {
                            let checkpoint = || {
                                if is_abort() {
                                    Err(FwError::Cancelled(
                                        "confirm lane model load abandoned".to_owned(),
                                    ))
                                } else {
                                    Ok(())
                                }
                            };
                            // The lazy load runs while the fast lane decodes,
                            // so it computes on this lane's share too.
                            crate::native_engine::with_compute_threads(confirm_lane_threads, || {
                                source.load_with_checkpoint(&checkpoint)
                            })
                            .and_then(std::convert::identity)
                            .and_then(|m| {
                                if translate {
                                    m.loaded().hparams.require_translation()?;
                                }
                                Ok((m, spec_owned.clone()))
                            })
                        });
                    match resolved {
                        Ok(pair) => {
                            loaded = Some(pair.clone());
                            pair
                        }
                        Err(FwError::Cancelled(_)) => return DecodeOutcome::Aborted,
                        Err(error) => return DecodeOutcome::Unavailable(error.to_string()),
                    }
                }
            };
            if is_abort() {
                return DecodeOutcome::Aborted;
            }
            let params = confirm_decode_params(
                job,
                prev_confirmed,
                carry_prompt,
                translate,
                custom_vocab.as_ref(),
                confirm_lane_threads,
            );
            let checkpoint = || -> FwResult<()> {
                if is_abort() {
                    Err(FwError::Cancelled("confirm lane abandoned".to_owned()))
                } else {
                    Ok(())
                }
            };
            match model.transcribe(&job.pcm, &params, &checkpoint) {
                Ok(out) => DecodeOutcome::from_native_output(out, label),
                Err(FwError::Cancelled(_)) => DecodeOutcome::Aborted,
                Err(error) => DecodeOutcome::Failed(error.to_string()),
            }
        });
        ConfirmLane::spawn(
            config.confirm_queue_bound,
            ConfirmBackpressure::for_session(&config.source, config.max_seconds),
            decoder,
        )
    });

    run_prepared_listen_session(
        config,
        emit,
        is_cancelled,
        PreparedListenSession {
            capture: (capture, capture_backend, device_label, capture_warning),
            resampler,
            fast_model_label,
            initial_language,
            fallback_warning,
            confirm_label,
            confirm_lane,
            diarization_lane,
            diarization_mode,
            fast_lane_threads,
            session_started,
        },
        &mut |samples, params, check| model.transcribe(samples, params, check),
    )
}

fn run_prepared_listen_session(
    config: &ListenConfig,
    emit: &mut dyn FnMut(serde_json::Value) -> FwResult<()>,
    is_cancelled: &(dyn Fn() -> bool + Sync),
    prepared: PreparedListenSession,
    decode_audio: &mut ListenFastDecoder<'_>,
) -> FwResult<bool> {
    use crate::native_engine::decode::{AudioCtxPolicy, DecodeParams};
    let PreparedListenSession {
        capture: (mut capture, capture_backend, device_label, capture_warning),
        mut resampler,
        fast_model_label,
        initial_language,
        fallback_warning,
        confirm_label,
        confirm_lane,
        diarization_lane,
        diarization_mode,
        fast_lane_threads,
        session_started,
    } = prepared;
    let run_id = uuid::Uuid::new_v4().to_string();
    let mut seq: u64 = 0;
    let now_ts = || chrono::Utc::now().to_rfc3339();
    let mut step_ctrl = config
        .adaptive_controllers
        .then(|| AdaptiveStepController::new(config.step_ms));
    let mut hold_ctrl = config
        .adaptive_controllers
        .then(|| AdaptiveHoldbackController::new(config.alignatt_holdback_ms));
    let source_label = match &config.source {
        ListenSource::Mic { .. } => "mic",
        ListenSource::StdinPcm { .. } => "stdin-pcm",
        ListenSource::TtyAudio { .. } => "tty-audio",
        ListenSource::FileReplay { .. } => "file-replay",
    };
    let mut policy: Box<dyn EmissionPolicy> = match config.policy {
        ListenPolicy::AlignAtt => Box::new(AlignAttPolicy::with_grain(
            config.alignatt_holdback_ms,
            config.alignatt_grain,
        )),
        ListenPolicy::EndpointCommit => Box::new(EndpointCommitPolicy),
        ListenPolicy::LocalAgreement => Box::new(LocalAgreementPolicy::new()),
        ListenPolicy::LocalAgreementWord => Box::new(LocalAgreementPolicy::word_grain()),
    };
    let record_token_attn = policy.needs_token_attn();
    let word_timestamps = policy.needs_word_timestamps();
    let confirm_disabled_by_fallback = fallback_warning.is_some();

    // Persistence sink (bd-rt-persist-a66y): one run row per session,
    // utterance-granular flushes. Open failure degrades the session to
    // fast-only; the warning is EMITTED after session_start (streams start
    // with session_start, always) and recorded like every other event.
    let mut persist_open_error: Option<String> = None;
    let input_label = match &config.source {
        ListenSource::FileReplay { path, .. } => path.display().to_string(),
        ListenSource::Mic { .. } => "mic".to_owned(),
        ListenSource::StdinPcm {
            format,
            sample_rate,
            channels,
        } => format!("stdin-pcm:{format:?}/{sample_rate}Hz/{channels}ch"),
        ListenSource::TtyAudio { .. } => "tty-audio:mulaw/8000Hz/1ch".to_owned(),
    };
    let request_json = serde_json::json!({
        "kind": "listen",
        "source": source_label,
        "tty_require_close": matches!(&config.source, ListenSource::TtyAudio { require_session_close: true }),
        "fast_model": config.fast_model,
        "custom_vocab": config.custom_vocab,
        "language": config.language,
        "translate": config.translate,
        "step_ms": config.step_ms,
        "policy": match config.policy {
            ListenPolicy::AlignAtt => "alignatt",
            ListenPolicy::EndpointCommit => "endpoint-commit",
            ListenPolicy::LocalAgreement => "local-agreement",
            ListenPolicy::LocalAgreementWord => "local-agreement-word",
        },
        "alignatt_grain": match config.alignatt_grain {
            AlignAttGrain::Segment => "segment",
            AlignAttGrain::Word => "word",
        },
        "quality_model": match &config.quality_model {
            QualityModelSetting::Auto => "auto".to_owned(),
            QualityModelSetting::Disabled => "none".to_owned(),
            QualityModelSetting::Explicit(spec) => spec.clone(),
        },
        "diarization": diarization_lane
            .as_ref()
            .map(|_| crate::listen_diarization::ListenDiarizationInfo::default()),
        "diarization_drain_sec": config.diarization.as_ref().map(|settings| settings.drain_sec),
        "vad_enabled": config.vad_enabled,
        "emit_partials": config.emit_partials,
        "max_seconds": config.max_seconds,
    })
    .to_string();
    let mut persist_sink: Option<ListenPersistSink> = if config.persist {
        match ListenPersistSink::open(
            &config.db_path,
            &run_id,
            &now_ts(),
            &input_label,
            &request_json,
            config.translate,
        ) {
            Ok(sink) => Some(sink),
            Err(error) => {
                persist_open_error = Some(error.to_string());
                None
            }
        }
    } else {
        None
    };
    // Distinct warning reasons collected for warnings_json at close. Detailed
    // occurrences remain in the event trail; repeated degradation cannot grow
    // this summary for the lifetime of a microphone session.
    let mut persist_warnings: Vec<String> = Vec::new();

    // Every post-open error, including session_start/output, decode, lane,
    // and terminal-close errors, returns through the same recovery boundary.
    // No fallible work is deferred to Drop.
    let outcome = (|| -> FwResult<bool> {
        // Every constructor expression is bound once before the same owned value
        // is inspected, persisted, and moved to the emitter.
        macro_rules! emit_seq {
            ($value:expr) => {{
                let value = $value;
                record_and_emit_listen_value(
                    value,
                    &mut seq,
                    emit,
                    &mut persist_sink,
                    &mut persist_warnings,
                )?;
            }};
        }

        // Speaker coverage can advance during silence or long open utterances.
        // Flush its exact event with any preceding deltas now, so durability does
        // not depend on another VAD boundary eventually arriving.
        macro_rules! emit_speaker_event {
        ($event:expr) => {{
            emit_seq!(listen_diarization_event_value(&run_id, seq, &now_ts(), $event));
            let flush_result = persist_sink.as_mut().map(|sink| sink.flush_utterance(&now_ts()));
            if let Some(Err(error)) = flush_result {
                emit_seq!(robot::listen_warning_value(
                    &run_id,
                    seq,
                    &now_ts(),
                    "persist_degraded",
                    serde_json::json!({
                        "detail": format!("speaker event flush failed; retained for retry: {error}"),
                    }),
                ));
            }
        }};
    }

        let info = ListenSessionInfo {
            source: source_label.to_owned(),
            capture_backend: capture_backend.to_owned(),
            device: device_label,
            sample_rate_hz: capture.sample_rate(),
            fast_model: fast_model_label.clone(),
            quality_model: confirm_label.clone(),
            diarization: diarization_lane
                .as_ref()
                .map(|_| crate::listen_diarization::ListenDiarizationInfo::default()),
            policy: policy.name().to_owned(),
            step_ms: config.step_ms,
            partials: config.emit_partials,
            vad: serde_json::json!({
                "enabled": config.vad_enabled,
                "min_speech_ms": config.vad.min_speech_ms,
                "endpoint_ms": config.vad.endpoint_ms,
                "gate_db": config.vad.gate_db,
            }),
        };
        let mut session_start = robot::listen_session_start_value(&run_id, seq, &now_ts(), &info);
        if config.translate {
            session_start["task"] = serde_json::json!("translate");
            session_start["output_language"] = serde_json::json!("en");
        }
        emit_seq!(session_start);
        if let Some(message) = &fallback_warning {
            emit_seq!(robot::listen_warning_value(
                &run_id,
                seq,
                &now_ts(),
                "fast_model_fallback",
                serde_json::json!({"detail": message, "confirm_lane_disabled": confirm_disabled_by_fallback}),
            ));
        }
        if let Some(message) = capture_warning {
            emit_seq!(robot::listen_warning_value(
                &run_id,
                seq,
                &now_ts(),
                "fallback_capture_backend",
                serde_json::json!({"detail": message}),
            ));
        }
        if let Some(detail) = persist_open_error {
            emit_seq!(robot::listen_warning_value(
                &run_id,
                seq,
                &now_ts(),
                "persist_degraded",
                serde_json::json!({
                    "detail": format!("persistence disabled for this session: {detail}"),
                }),
            ));
        }

        let mut buffer = SessionBuffer::new(config.buffer.clone());
        let mut vad = StreamingVad::new(config.vad.clone());
        let mut watchdog = crate::capture::SilentInputWatchdog::new(
            3.0,
            crate::native_engine::mel::SAMPLE_RATE as u32,
        );
        let mut pinned_language = initial_language.map(str::to_owned);

        // Session state.
        let mut utterance_id: u32 = 0;
        let mut in_speech = false;
        let mut utterance_t0: f64 = 0.0;
        let mut committed_text = String::new();
        let mut committed_confidence = CommittedConfidence::default();
        let mut continuation_separator = None;
        // Absolute end of audio already covered by a delta in this utterance.
        let mut committed_end_sec = 0.0;
        let mut delta_count: u64 = 0;
        let mut partial_generation: u64 = 0;
        let mut partial_visible = false;
        let mut gap_warnings = DecodeGapWarnings::default();
        let mut stats = ListenSessionStats::default();
        let mut pending_confirm_since: std::collections::HashMap<u32, std::time::Instant> =
            std::collections::HashMap::new();
        let mut confirm_lag_ms = ListenLatencySummary::default();
        let mut step_latencies_ms = ListenLatencySummary::default();
        let mut last_stats_emit = std::time::Instant::now();
        let mut step_schedule = LiveStepSchedule::default();
        let mut raw = vec![0f32; 48_000];
        let mut resampled: Vec<f32> = Vec::new();
        let mut source_ended = false;
        let mut source_error = None;
        // Stopping a producer freezes its ring. PCM and ordered gap markers
        // already admitted to that ring still belong to this session.
        let mut capture_drain = ListenCaptureDrain::default();
        let mut native_capture_cursor = 0u64;
        let mut admitted_capture_drops = 0u64;
        let mut overrun_notice_pending = false;
        // This flag is per contiguous island: a trailing gap must not flush
        // a reset resampler's empty history into fabricated audio at EOF.
        let mut received_capture_frames = false;
        let mut cancelled = false;
        // `--max-seconds` bounds the listening itself: it starts when capture
        // reading begins, not at process start, so a slow model load (e.g. the
        // turbo fast-lane fallback) cannot consume the whole budget and end the
        // session before a single frame is read.
        let capture_started = std::time::Instant::now();
        let capture_limit = std::time::Duration::try_from_secs_f64(config.max_seconds)
            .ok()
            .filter(|_| config.max_seconds > 0.0);
        let remaining =
            || capture_limit.map(|limit| limit.saturating_sub(capture_started.elapsed()));
        let out_of_time = || remaining().is_some_and(|left| left.is_zero());
        let capture_checkpoint = || {
            if is_cancelled() || out_of_time() {
                Err(FwError::Cancelled("listen capture stopped".to_owned()))
            } else {
                Ok(())
            }
        };
        let step_time = |buffer: &SessionBuffer| {
            config
                .source
                .step_elapsed(capture_started.elapsed(), buffer.session_duration_sec())
        };

        // Utterance-granular durability point (bd-rt-persist-a66y): called at
        // every utterance close. Flush failure emits `persist_degraded` and the
        // session continues — live output is the product.
        macro_rules! emit_utterance_end {
            ($value:expr) => {{
                let value = $value;
                record_and_emit_listen_value_with_transcript(
                    value,
                    Some(&committed_text),
                    &mut seq,
                    emit,
                    &mut persist_sink,
                    &mut persist_warnings,
                )?;
            }};
        }

        // A failed decoder cannot produce another delta. Close the open
        // utterance with exactly the prefix already admitted to consumers.
        // Recovery flushes the same end record and then the typed run error.
        macro_rules! fail_open_decode {
            ($error:expr, $through:expr) => {{
                let error = $error;
                let mut value = robot::utterance_end_value(
                    &run_id,
                    seq,
                    &now_ts(),
                    utterance_id,
                    UtteranceEndReason::SessionEnd,
                    utterance_t0,
                    $through,
                    &committed_text,
                    delta_count,
                );
                value["decode_error_code"] = serde_json::json!(error.error_code());
                if let Err(close_error) = record_and_emit_listen_value_with_transcript(
                    value,
                    Some(&committed_text),
                    &mut seq,
                    emit,
                    &mut persist_sink,
                    &mut persist_warnings,
                ) {
                    tracing::warn!(%close_error, %error, "could not deliver interrupted utterance");
                }
                return Err(error);
            }};
        }

        macro_rules! persist_flush {
        () => {{
            let flush_result =
                persist_sink.as_mut().map(|sink| sink.flush_utterance(&now_ts()));
            if let Some(Err(error)) = flush_result {
                emit_seq!(robot::listen_warning_value(
                    &run_id,
                    seq,
                    &now_ts(),
                    "persist_degraded",
                    serde_json::json!({"detail": error.to_string()}),
                ));
            }
        }};
    }

        macro_rules! submit_confirm {
            ($through_sec:expr) => {{
                if source_error.is_none()
                    && let Some(lane) = confirm_lane.as_ref()
                {
                    match ConfirmJob::from_buffer(
                        &buffer,
                        utterance_id,
                        utterance_t0,
                        $through_sec,
                        &committed_text,
                        committed_confidence.mean(),
                        &pinned_language,
                    ) {
                        Ok(job) => {
                            let submitted_at = std::time::Instant::now();
                            if lane.submit(job, &|| is_cancelled()) {
                                pending_confirm_since.insert(utterance_id, submitted_at);
                            }
                            cancelled |= is_cancelled();
                        }
                        Err(event) => handle_confirm_event(
                            event,
                            &run_id,
                            &mut seq,
                            &now_ts,
                            emit,
                            &mut stats,
                            &mut confirm_lag_ms,
                            &mut pending_confirm_since,
                            &mut persist_sink,
                            &mut persist_warnings,
                        )?,
                    }
                }
            }};
        }

        macro_rules! report_decode_gaps {
            ($decoded:expr, $finalizing:expr) => {{
                if let Some(detail) = gap_warnings.observe(utterance_id, $decoded, $finalizing) {
                    emit_seq!(robot::listen_warning_value(
                        &run_id,
                        seq,
                        &now_ts(),
                        "fast_decode_incomplete",
                        detail,
                    ));
                }
            }};
        }

        // Decodes cover the open utterance from its start, or from the last
        // commit when the policy commits whole segments. Earlier audio is
        // never transcribed again; the prompt carries what it said.
        let whole_utterance = policy.decodes_whole_utterance();
        let mut fast_params = DecodeParams {
            translate: config.translate,
            timestamps: true,
            // Auto tracks Full's text on JFK slices with a smaller encoder
            // context (see audio_ctx_auto_probe and bd-rt-audio-ctx-auto-empty-4c2i).
            audio_ctx: AudioCtxPolicy::Auto,
            // Suppress bracketed noise markers on trailing silence in live captions.
            suppress_nst: true,
            bypass_transcript_cache: true,
            custom_vocab: config.custom_vocab.clone(),
            n_threads: fast_lane_threads,
            ..DecodeParams::default()
        };
        let mut decode_utterance = |buffer: &SessionBuffer,
                                    from_sec: f64,
                                    through_sec: f64,
                                    pinned_language: &Option<String>,
                                    phase: ListenDecodePhase,
                                    check: &(dyn Fn() -> FwResult<()> + Sync)|
         -> FwResult<DecodedListenWindow> {
            fast_params.language.clone_from(pinned_language);
            fast_params.initial_prompt = if whole_utterance {
                buffer.utterance_prompt()
            } else {
                buffer.prompt()
            };
            phase.configure_alignment(&mut fast_params, record_token_attn, word_timestamps);
            decode_listen_window(buffer, from_sec, through_sec, |samples| {
                decode_audio(samples, &fast_params, check)
            })
        };
        // All three close paths share the same deadline, loss report, and
        // language/finalization policy. The caller always emits utterance_end.
        macro_rules! finalize_tail {
        ($through:expr, $phase:expr) => {{
            let from = committed_end_sec;
            let decode_from = if whole_utterance { utterance_t0 } else { from };
            let phase = $phase;
            // Unpaced replay is an accuracy/evaluation path: host speed must
            // not decide which words make it into a clean replay transcript.
            let (result, started, budget_ms) = loop {
                cancelled |= is_cancelled();
                if cancelled || out_of_time() {
                    capture_drain.stop(capture.as_mut(), || step_latencies_ms.endpoint_budget_ms())?;
                }
                let started = std::time::Instant::now();
                let budget_ms = match capture_drain.deadline {
                    Some(deadline) => Some(deadline.saturating_duration_since(started).as_millis() as u64),
                    None => (phase == ListenDecodePhase::CaptureGap || !config.source.is_unpaced_replay() || source_error.is_some() || config.max_seconds > 0.0)
                        .then(|| step_latencies_ms.endpoint_budget_ms()),
                };
                let draining = capture_drain.deadline.is_some();
                let check = || if draining { Ok(()) } else { capture_checkpoint() };
                let result = decode_endpoint_with_budget(budget_ms, || started.elapsed(), &check, |check| {
                    decode_utterance(&buffer, decode_from, $through, &pinned_language, phase, check)
                });
                if !draining && matches!(result, Err(FwError::Cancelled(_))) {
                    // The VAD already consumed the entire read. Finish this
                    // boundary before processing the remaining edges in it.
                    cancelled |= is_cancelled() || !out_of_time();
                    capture_drain.stop(capture.as_mut(), || step_latencies_ms.endpoint_budget_ms())?;
                    continue;
                }
                break (result, started, budget_ms);
            };
            match result {
                Ok(Some(decoded)) => {
                    report_decode_gaps!(&decoded, true);
                    decoded.pin_language_from_speech(&mut pinned_language);
                    let decision = policy.finalize(&decoded.output, decoded.duration_sec());
                    if confirm_lane.is_some() {
                        committed_confidence.observe(&decoded.output, &decision, whole_utterance);
                    }
                    (decoded.start_sec.max(from), decision)
                }
                Ok(None) => {
                    emit_seq!(robot::listen_warning_value(
                        &run_id, seq, &now_ts(), "endpoint_flush_timeout",
                        serde_json::json!({
                            "utterance_id": utterance_id, "budget_ms": budget_ms,
                            "elapsed_ms": started.elapsed().as_millis() as u64,
                            "t0_sec": from.max(buffer.session_offset_sec()), "t1_sec": $through,
                            "detail": "Final decode exceeded its budget; retained previously committed words.",
                        }),
                    ));
                    (from, PolicyDecision::default())
                }
                Err(error) if source_error.is_some() || phase == ListenDecodePhase::CaptureGap => {
                    emit_seq!(robot::listen_warning_value(
                        &run_id, seq, &now_ts(), "endpoint_flush_failed",
                        serde_json::json!({"utterance_id": utterance_id, "detail": error.to_string()}),
                    ));
                    (from, PolicyDecision::default())
                }
                Err(error) => fail_open_decode!(error, $through),
            }
        }};
    }
        'session: loop {
            // This clock runs even with no speech, no speaker lane, and disabled
            // stats heartbeats. Silence cannot retain event JSON indefinitely.
            flush_listen_events_if_due(
                &run_id,
                &now_ts(),
                &mut seq,
                emit,
                &mut persist_sink,
                &mut persist_warnings,
            )?;
            while let Some(event) = diarization_lane.as_ref().and_then(|lane| lane.try_recv()) {
                emit_speaker_event!(event);
            }
            // -- collect finished confirm-lane verdicts (non-blocking) --------
            // bd-rt-adaptive-contract-yw68: the holdback controller scores the
            // verdict batch (corrections drive holdback growth — committed-text
            // stability is sacred) and re-applies the frame width to the
            // emission policy when it changes.
            let confirm_before = stats.confirmations_emitted;
            let correct_before = stats.corrections_emitted;
            while let Some(event) = confirm_lane.as_ref().and_then(|lane| lane.try_recv()) {
                handle_confirm_event(
                    event,
                    &run_id,
                    &mut seq,
                    &now_ts,
                    emit,
                    &mut stats,
                    &mut confirm_lag_ms,
                    &mut pending_confirm_since,
                    &mut persist_sink,
                    &mut persist_warnings,
                )?;
            }
            if let Some(controller) = hold_ctrl.as_mut() {
                let predicted = controller.begin_batch();
                let entry = controller.resolve_verdicts(
                    predicted,
                    stats.confirmations_emitted - confirm_before,
                    stats.corrections_emitted - correct_before,
                );
                if let Some(entry) = entry {
                    policy.set_holdback_frames(u32::try_from(entry.to).unwrap_or(10));
                    emit_seq!(robot::listen_controller_value(
                        &run_id,
                        seq,
                        &now_ts(),
                        &entry,
                    ));
                }
            }

            // -- termination checks ------------------------------------------
            if is_cancelled() {
                cancelled = true;
            }
            if source_ended {
                // Final flush when speech is open.
                if in_speech {
                    let t1 = buffer.session_duration_sec();
                    let (delta_start, decision) = finalize_tail!(t1, ListenDecodePhase::SessionEnd);
                    if !decision.commit_text.is_empty() {
                        let delta_text = append_live_commit(
                            &mut committed_text,
                            &mut continuation_separator,
                            &decision,
                        );
                        buffer.append_committed_delta(delta_text);
                        delta_count += 1;
                        stats.deltas += 1;
                        emit_seq!(robot::transcript_delta_value(
                            &run_id,
                            seq,
                            &now_ts(),
                            utterance_id,
                            delta_text,
                            delta_start,
                            t1,
                            decision.commit_tokens,
                            decision.commit_confidence,
                        ));
                    }
                    stats.utterances += 1;
                    emit_utterance_end!(robot::utterance_end_value(
                        &run_id,
                        seq,
                        &now_ts(),
                        utterance_id,
                        UtteranceEndReason::SessionEnd,
                        utterance_t0,
                        t1,
                        &committed_text,
                        delta_count,
                    ));
                    persist_flush!();
                    submit_confirm!(t1);
                }
                break 'session;
            }

            // -- pull audio up to the next step deadline ----------------------
            let wait = step_schedule.capture_wait(step_time(&buffer), buffer.end_sample());
            let wait = remaining().map_or(wait, |left| wait.min(left));
            let read = capture_drain
                .read(
                    capture.as_mut(),
                    &mut raw,
                    wait,
                    cancelled || out_of_time(),
                    || step_latencies_ms.endpoint_budget_ms(),
                )
                .and_then(|read| {
                    native_capture_cursor = capture_read_end(
                        &read,
                        native_capture_cursor,
                        raw.len() / usize::from(capture.channels()),
                    )?;
                    Ok(read)
                });
            let (frames, discontinuity) = match read {
                Ok(read) => {
                    source_ended = read.ended;
                    if read.overrun_frames_dropped > stats.capture_overruns {
                        if let Some(lane) = &diarization_lane {
                            lane.capture_gap(read.overrun_frames_dropped);
                        }
                        if !overrun_notice_pending {
                            emit_seq!(robot::listen_warning_value(
                                &run_id,
                                seq,
                                &now_ts(),
                                "capture_overrun",
                                serde_json::json!({
                                    "phase": "detected",
                                    "cumulative_frames_dropped": read.overrun_frames_dropped,
                                    "native_sample_rate_hz": capture.sample_rate(),
                                    "action": "waiting_for_ordered_boundary",
                                }),
                            ));
                            overrun_notice_pending = true;
                        }
                    }
                    stats.capture_overruns =
                        stats.capture_overruns.max(read.overrun_frames_dropped);
                    received_capture_frames |= read.frames > 0;
                    (read.frames, read.discontinuity)
                }
                Err(error) => {
                    // The source drained its valid frames before reporting the
                    // failure. Finish the resampler and the pending utterance
                    // over exactly that audio, then return the original error.
                    source_error = Some(error);
                    source_ended = true;
                    (0, None)
                }
            };

            if let Some(gap) = discontinuity {
                let (start_sample, end_sample) = match resampler.as_ref() {
                    Some(rs) => (
                        rs.output_frame_at_native_frame(gap.start_frame)?,
                        rs.output_frame_at_native_frame(gap.end_frame)?,
                    ),
                    None => (gap.start_frame, gap.end_frame),
                };
                if start_sample != buffer.end_sample() {
                    return Err(FwError::ContractViolation(
                        "capture discontinuity does not follow the admitted session sample clock"
                            .to_owned(),
                    ));
                }
                let context_epoch = buffer.context_epoch.checked_add(1).ok_or_else(|| {
                    FwError::ContractViolation("capture continuity epoch overflow".to_owned())
                })?;
                let dropped_frames = gap.end_frame - gap.start_frame;
                admitted_capture_drops += dropped_frames;
                stats.capture_overruns = stats.capture_overruns.max(admitted_capture_drops);
                if let Some(lane) = &diarization_lane {
                    // The ordered marker is authoritative even if a custom
                    // source's cumulative telemetry has not caught up yet.
                    lane.capture_gap(stats.capture_overruns);
                }
                let retained_through_sec = buffer.session_duration_sec();
                emit_seq!(robot::listen_warning_value(
                    &run_id,
                    seq,
                    &now_ts(),
                    "capture_overrun",
                    serde_json::json!({
                        "phase": "boundary",
                        "start_frame": gap.start_frame,
                        "end_frame": gap.end_frame,
                        "dropped_frames": dropped_frames,
                        "native_sample_rate_hz": capture.sample_rate(),
                        "start_sample": start_sample,
                        "end_sample": end_sample,
                        "t0_sec": samples_to_seconds(start_sample),
                        "t1_sec": samples_to_seconds(end_sample),
                        "retained_through_sec": retained_through_sec,
                        "cumulative_frames_dropped": stats.capture_overruns,
                        "context_epoch": context_epoch,
                        "action": "closed_utterance_reset_context",
                    }),
                ));
                cancelled |= is_cancelled();
                if in_speech {
                    let (delta_start, decision) =
                        finalize_tail!(retained_through_sec, ListenDecodePhase::CaptureGap);
                    if !decision.commit_text.is_empty() {
                        let delta_text = append_live_commit(
                            &mut committed_text,
                            &mut continuation_separator,
                            &decision,
                        );
                        buffer.append_committed_delta(delta_text);
                        delta_count += 1;
                        stats.deltas += 1;
                        emit_seq!(robot::transcript_delta_value(
                            &run_id,
                            seq,
                            &now_ts(),
                            utterance_id,
                            delta_text,
                            delta_start,
                            retained_through_sec,
                            decision.commit_tokens,
                            decision.commit_confidence,
                        ));
                    }
                    stats.utterances += 1;
                    emit_utterance_end!(robot::utterance_end_value(
                        &run_id,
                        seq,
                        &now_ts(),
                        utterance_id,
                        UtteranceEndReason::CaptureGap,
                        utterance_t0,
                        retained_through_sec,
                        &committed_text,
                        delta_count,
                    ));
                }
                persist_flush!();
                if in_speech {
                    submit_confirm!(retained_through_sec);
                }
                // Discard the resampler's pending filter history instead of
                // zero-flushing it across audio that was never captured.
                if let Some(rs) = resampler.as_mut() {
                    rs.reset_at_native_frame(gap.end_frame)?;
                }
                resampled.clear();
                received_capture_frames = false;
                buffer.reset_after_capture_gap(end_sample)?;
                vad.reset_at_sample(end_sample);
                policy.reset();
                gap_warnings = DecodeGapWarnings::default();
                in_speech = false;
                utterance_t0 = samples_to_seconds(end_sample);
                committed_end_sec = utterance_t0;
                committed_text.clear();
                committed_confidence = CommittedConfidence::default();
                continuation_separator = None;
                delta_count = 0;
                partial_generation = 0;
                partial_visible = false;
                step_schedule.advance(step_time(&buffer), buffer.end_sample(), config.step_ms);
                overrun_notice_pending = admitted_capture_drops < stats.capture_overruns;
                continue 'session;
            }

            let fresh: &[f32] = &raw[..frames * usize::from(capture.channels())];
            let fresh_16k: &[f32] = if let Some(rs) = resampler.as_mut() {
                resampled.clear();
                rs.process(fresh, &mut resampled)?;
                if source_ended && received_capture_frames {
                    rs.flush(&mut resampled);
                }
                &resampled
            } else {
                fresh
            };
            if !fresh_16k.is_empty() {
                if let Some(lane) = &diarization_lane {
                    // Use the same absolute sample clock as the ASR buffer,
                    // before pushing this block. Feed all audio, including silence.
                    lane.submit_with_events(
                        buffer.end_sample(),
                        fresh_16k,
                        is_cancelled,
                        &mut |event| {
                            emit_speaker_event!(event);
                            Ok(())
                        },
                    )?;
                }
                if watchdog.observe(fresh_16k) {
                    emit_seq!(robot::listen_warning_value(
                        &run_id,
                        seq,
                        &now_ts(),
                        "silent_input",
                        serde_json::json!({
                            "detail": crate::capture::MIC_PERMISSION_REMEDIATION,
                            "leading_silent_sec": 3.0,
                        }),
                    ));
                }
                // Streamed session-PCM integrity hash (bd-rt-persist-a66y):
                // fed with the resampled 16 kHz mono stream exactly as heard.
                if let Some(sink) = persist_sink.as_mut() {
                    sink.feed_pcm(fresh_16k);
                }
                buffer.push(fresh_16k);
                stats.audio_sec = buffer.received_audio_sec();

                // -- VAD edges -------------------------------------------------
                let edges = if config.vad_enabled {
                    vad.push(fresh_16k)
                } else if !in_speech {
                    vec![VadEdge::SpeechStarted {
                        t_sec: buffer.session_offset_sec(),
                    }]
                } else {
                    Vec::new()
                };
                for edge in edges {
                    match edge {
                        VadEdge::SpeechStarted { t_sec } => {
                            if !in_speech {
                                in_speech = true;
                                utterance_id += 1;
                                // A pre-pad following a forced split cannot reclaim
                                // audio already finalized in the previous utterance.
                                let t_sec = t_sec.max(samples_to_seconds(buffer.committed_through));
                                utterance_t0 = t_sec;
                                committed_text.clear();
                                committed_confidence = CommittedConfidence::default();
                                continuation_separator = None;
                                committed_end_sec = utterance_t0;
                                delta_count = 0;
                                partial_generation = 0;
                                partial_visible = false;
                                policy.reset();
                                emit_seq!(robot::speech_started_value(
                                    &run_id,
                                    seq,
                                    &now_ts(),
                                    utterance_id,
                                    t_sec,
                                ));
                            }
                        }
                        VadEdge::Endpoint { t_sec } => {
                            if in_speech {
                                // VAD reports the last voiced frame after a silence
                                // hangover. A live delta can already own audio in
                                // that hangover. Keep its full interval in the close,
                                // the quality job, and the next onset's pre-pad floor.
                                let t_sec = t_sec.max(committed_end_sec);
                                let flush_started = std::time::Instant::now();
                                let (delta_start, decision) =
                                    finalize_tail!(t_sec, ListenDecodePhase::Endpoint);
                                if !decision.commit_text.is_empty() {
                                    let delta_text = append_live_commit(
                                        &mut committed_text,
                                        &mut continuation_separator,
                                        &decision,
                                    );
                                    buffer.append_committed_delta(delta_text);
                                    delta_count += 1;
                                    stats.deltas += 1;
                                    if stats.ttft_ms.is_none() {
                                        stats.ttft_ms =
                                            Some(session_started.elapsed().as_secs_f64() * 1000.0);
                                    }
                                    emit_seq!(robot::transcript_delta_value(
                                        &run_id,
                                        seq,
                                        &now_ts(),
                                        utterance_id,
                                        delta_text,
                                        delta_start,
                                        t_sec,
                                        decision.commit_tokens,
                                        decision.commit_confidence,
                                    ));
                                }
                                stats.utterances += 1;
                                emit_utterance_end!(robot::utterance_end_value(
                                    &run_id,
                                    seq,
                                    &now_ts(),
                                    utterance_id,
                                    UtteranceEndReason::Endpoint,
                                    utterance_t0,
                                    t_sec,
                                    &committed_text,
                                    delta_count,
                                ));
                                tracing::info!(
                                    utterance_id,
                                    speech_sec = t_sec - utterance_t0,
                                    deltas = delta_count,
                                    chars = committed_text.len(),
                                    endpoint_flush_ms = flush_started.elapsed().as_millis() as u64,
                                    reason = "endpoint",
                                    "utterance closed"
                                );
                                persist_flush!();
                                submit_confirm!(t_sec);
                                // Trim + prompt carry.
                                buffer.set_committed_through(t_sec);
                                buffer.trim_to_committed();
                                buffer.end_utterance();
                                in_speech = false;
                            }
                        }
                    }
                }
            }

            // EOF owns the last flush. Preserve the final block until that flush
            // and avoid opening an empty successor at a coincident length limit.
            if source_ended
                || (capture_drain.deadline.is_none() && (is_cancelled() || out_of_time()))
            {
                continue 'session;
            }

            // -- utterance duration / retention limit --------------------------
            if in_speech
                && let Some(reason) = buffer.utterance_limit(utterance_t0, config.max_utterance_sec)
            {
                let t1 = buffer.split_point_sec(utterance_t0, committed_end_sec);
                let (delta_start, decision) = finalize_tail!(t1, ListenDecodePhase::Endpoint);
                if !decision.commit_text.is_empty() {
                    let delta_text = append_live_commit(
                        &mut committed_text,
                        &mut continuation_separator,
                        &decision,
                    );
                    buffer.append_committed_delta(delta_text);
                    delta_count += 1;
                    stats.deltas += 1;
                    emit_seq!(robot::transcript_delta_value(
                        &run_id,
                        seq,
                        &now_ts(),
                        utterance_id,
                        delta_text,
                        delta_start,
                        t1,
                        decision.commit_tokens,
                        decision.commit_confidence,
                    ));
                }
                stats.utterances += 1;
                emit_utterance_end!(robot::utterance_end_value(
                    &run_id,
                    seq,
                    &now_ts(),
                    utterance_id,
                    reason,
                    utterance_t0,
                    t1,
                    &committed_text,
                    delta_count,
                ));
                persist_flush!();
                submit_confirm!(t1);
                buffer.set_committed_through(t1);
                buffer.trim_to_committed();
                buffer.end_utterance();
                // Forced end mid-speech: next utterance opens immediately.
                utterance_id += 1;
                utterance_t0 = t1;
                committed_text.clear();
                committed_confidence = CommittedConfidence::default();
                continuation_separator = None;
                committed_end_sec = utterance_t0;
                delta_count = 0;
                partial_generation = 0;
                partial_visible = false;
                policy.reset();
                emit_seq!(robot::speech_started_value(
                    &run_id,
                    seq,
                    &now_ts(),
                    utterance_id,
                    t1
                ));
            }

            // -- buffer cap ----------------------------------------------------
            if let Some(forced) = buffer.enforce_cap() {
                // Trimming old silence or already-committed audio leaves the
                // next decode's origin intact. Only eviction into its window
                // makes the previous LocalAgreement hypothesis incomparable.
                if buffer.trimmed > seconds_to_samples(committed_end_sec) as u64 {
                    policy.reset();
                }
                emit_seq!(robot::listen_warning_value(
                    &run_id,
                    seq,
                    &now_ts(),
                    "forced_trim",
                    serde_json::json!({"dropped_sec": forced.dropped_sec}),
                ));
            }

            // -- step decode (mid-utterance partials) ---------------------------
            if capture_drain.deadline.is_none()
                && in_speech
                && step_schedule.due(step_time(&buffer), buffer.end_sample())
            {
                let step_started = std::time::Instant::now();
                if let Some(controller) = step_ctrl.as_mut() {
                    controller.begin_step();
                }
                let decode_from = if whole_utterance {
                    utterance_t0
                } else {
                    committed_end_sec
                };
                let decoded = match decode_utterance(
                    &buffer,
                    decode_from,
                    buffer.session_duration_sec(),
                    &pinned_language,
                    ListenDecodePhase::Step,
                    &capture_checkpoint,
                ) {
                    Err(FwError::Cancelled(_)) => {
                        cancelled |= is_cancelled() || !out_of_time();
                        capture_drain
                            .stop(capture.as_mut(), || step_latencies_ms.endpoint_budget_ms())?;
                        continue 'session;
                    }
                    Err(error) => fail_open_decode!(error, buffer.session_duration_sec()),
                    Ok(decoded) => decoded,
                };
                report_decode_gaps!(&decoded, false);
                decoded.pin_language_from_speech(&mut pinned_language);
                let decision = policy.step(&decoded.output, decoded.duration_sec());
                if confirm_lane.is_some() {
                    committed_confidence.observe(&decoded.output, &decision, whole_utterance);
                }
                if decision.holdback {
                    stats.policy_holdbacks += 1;
                }
                // Incremental commits (AlignAtt): append-only deltas mid-utterance.
                // A segment commit ADVANCES the decode-slice origin past the
                // committed audio (prefix-advancing): later decodes never
                // re-transcribe it, so append-only holds by construction;
                // linguistic continuity rides the prompt
                // (append_committed_delta below). The other policies hear the
                // utterance again and release only what follows their commits.
                if !decision.commit_text.is_empty() {
                    let delta_t0 = decoded.start_sec.max(committed_end_sec);
                    let delta_t1 = decoded
                        .commit_end_sec(decision.commit_through_sec)
                        .max(delta_t0);
                    committed_end_sec = delta_t1;
                    let delta_text = append_live_commit(
                        &mut committed_text,
                        &mut continuation_separator,
                        &decision,
                    );
                    buffer.append_committed_delta(delta_text);
                    delta_count += 1;
                    stats.deltas += 1;
                    if stats.ttft_ms.is_none() {
                        stats.ttft_ms = Some(session_started.elapsed().as_secs_f64() * 1000.0);
                    }
                    emit_seq!(robot::transcript_delta_value(
                        &run_id,
                        seq,
                        &now_ts(),
                        utterance_id,
                        delta_text,
                        delta_t0,
                        delta_t1,
                        decision.commit_tokens,
                        decision.commit_confidence,
                    ));
                    // A committed delta replaces the current mutable preview.
                    partial_visible = false;
                }
                let elapsed_ms = step_started.elapsed().as_secs_f64() * 1000.0;
                step_latencies_ms.record(elapsed_ms);
                if let Some(entry) = step_ctrl
                    .as_mut()
                    .and_then(|controller| controller.resolve_step(elapsed_ms))
                {
                    emit_seq!(robot::listen_controller_value(
                        &run_id,
                        seq,
                        &now_ts(),
                        &entry
                    ));
                }
                tracing::debug!(
                    step = step_latencies_ms.count,
                    buffer_sec = buffer.buffer_sec(),
                    decoded_ms = elapsed_ms as u64,
                    partial_chars = decision.partial_tail.as_deref().map_or(0, str::len),
                    "listen step"
                );
                if config.emit_partials {
                    let tail = decision.partial_tail.unwrap_or_default();
                    // A newer decode may reject an earlier preview completely.
                    // Publish that empty replacement once, or consumers retain
                    // discarded words until a later delta/utterance boundary.
                    if !tail.is_empty() || partial_visible {
                        partial_visible = !tail.is_empty();
                        partial_generation += 1;
                        let segment = crate::model::TranscriptionSegment {
                            start_sec: Some(decoded.start_sec.max(committed_end_sec)),
                            end_sec: Some(decoded.end_sec),
                            text: tail,
                            speaker: None,
                            confidence: None,
                        };
                        let mut value =
                            robot::transcript_partial_value(&run_id, seq, &now_ts(), &segment);
                        value["utterance_id"] = serde_json::json!(utterance_id);
                        value["generation"] = serde_json::json!(partial_generation);
                        emit_seq!(value);
                    }
                }
                // Skip logic: schedule from completion (an overrunning decode
                // skips ticks instead of queueing them). bd-yw68: the adaptive
                // controller's cadence replaces the configured one mid-session.
                let effective_step_ms = step_ctrl
                    .as_ref()
                    .map_or(config.step_ms, |c| c.current_step_ms());
                step_schedule.advance(step_time(&buffer), buffer.end_sample(), effective_step_ms);
            } else if !in_speech {
                step_schedule.advance(step_time(&buffer), buffer.end_sample(), config.step_ms);
            }

            // -- periodic stats heartbeat ---------------------------------------
            if config.stats_interval_sec > 0.0
                && last_stats_emit.elapsed().as_secs_f64() >= config.stats_interval_sec
            {
                // bd-yw68: surface live controller state in every heartbeat so
                // post-hoc audit never depends on process-internal state.
                stats.controllers = Some(serde_json::json!({
                    "step_ms": step_ctrl.as_ref().map_or(
                        serde_json::json!({ "enabled": false }),
                        |c| {
                            let mut snap = c.snapshot();
                            snap["enabled"] = serde_json::json!(true);
                            snap
                        },
                    ),
                    "holdback_frames": hold_ctrl.as_ref().map_or(
                        serde_json::json!({ "enabled": false }),
                        |c| {
                            let mut snap = c.snapshot();
                            snap["enabled"] = serde_json::json!(true);
                            snap
                        },
                    ),
                }));
                fill_step_stats(
                    &mut stats,
                    &step_latencies_ms,
                    &confirm_lag_ms,
                    session_started,
                    &buffer,
                );
                emit_seq!(robot::listen_session_stats_value(
                    &run_id,
                    seq,
                    &now_ts(),
                    &stats,
                    false
                ));
                // Silence may last indefinitely. Persist the heartbeat and any open
                // deltas now instead of retaining events until another utterance
                // ends. Do not append committed_text here: the close path owns it.
                // A failed write keeps its exact prefix; frequent heartbeats must
                // respect the retry interval while the bounded buffer fills.
                let flush_result = persist_sink
                    .as_mut()
                    .filter(|sink| {
                        !sink.last_flush_failed || sink.flush_due(std::time::Instant::now())
                    })
                    .map(|sink| sink.flush_utterance(&now_ts()));
                if let Some(Err(error)) = flush_result {
                    emit_seq!(robot::listen_warning_value(
                        &run_id,
                        seq,
                        &now_ts(),
                        "persist_degraded",
                        serde_json::json!({"detail": error.to_string()}),
                    ));
                }
                last_stats_emit = std::time::Instant::now();
            }
        }

        // Finalize the short speaker tail before the terminal event and before a
        // potentially long quality drain. Already finalized speaker coverage is
        // still published when the input ends with an error or cancellation.
        if let Some(lane) = &diarization_lane {
            let drain_until_idle = diarization_mode
                == crate::listen_diarization::ListenDiarizationMode::Replay
                && source_ended
                && source_error.is_none()
                && !cancelled;
            lane.finish_and_drain_with_events(is_cancelled, drain_until_idle, &mut |event| {
                emit_speaker_event!(event);
                Ok(())
            })?;
            cancelled |= is_cancelled();
        }

        if let Some(error) = source_error {
            return Err(error);
        }

        // Terminal: confirm-lane drain (bd-rt-confirm-lane-3okr) — a bounded
        // wait so in-flight quality decodes land before history freezes; then
        // the final stats. Unpaced file replay that ended on its own drains to
        // idle instead (bd-fdk6: the verdict stream must not depend on host
        // speed), provided it has no explicit listening budget. Timed or
        // interrupted sessions keep the bounded wait. run_error is
        // the fatal terminal and is emitted by the CLI wrapper when this
        // function errors.
        if let Some(lane) = confirm_lane.as_ref() {
            let drain_until_idle = source_ended
                && !cancelled
                && config.max_seconds == 0.0
                && lane.backpressure == ConfirmBackpressure::Block;
            let (events, abandoned) = if drain_until_idle {
                lane.drain_until_idle(&|| is_cancelled())
            } else {
                lane.drain(config.confirm_drain_sec, &|| is_cancelled())
            };
            // Ctrl-C can arrive during the final quality pass, after the capture
            // loop has already finished. Preserve its interrupted exit status.
            cancelled |= is_cancelled();
            for event in events {
                handle_confirm_event(
                    event,
                    &run_id,
                    &mut seq,
                    &now_ts,
                    emit,
                    &mut stats,
                    &mut confirm_lag_ms,
                    &mut pending_confirm_since,
                    &mut persist_sink,
                    &mut persist_warnings,
                )?;
            }
            if abandoned > 0 {
                emit_seq!(robot::listen_warning_value(
                    &run_id,
                    seq,
                    &now_ts(),
                    "confirm_drain_timeout",
                    serde_json::json!({
                        "detail": "session ended before the quality lane drained",
                        "abandoned_utterances": abandoned,
                        "drain": if drain_until_idle { "until_idle" } else { "bounded" },
                        "drain_sec": (!drain_until_idle).then_some(config.confirm_drain_sec),
                    }),
                ));
            }
        }
        fill_step_stats(
            &mut stats,
            &step_latencies_ms,
            &confirm_lag_ms,
            session_started,
            &buffer,
        );
        // Final stats event is recorded into the sink BEFORE close so the
        // persisted event trail ends exactly like the stdout stream.
        let final_stats_value =
            robot::listen_session_stats_value(&run_id, seq, &now_ts(), &stats, true);
        // Close the run: true end time + final stats/warnings + finalized
        // replay envelope. Failure here surfaces as run_error AFTER the session
        // events were emitted (never silently lost).
        stop_close_and_emit_final_listen_value(
            capture.as_mut(),
            final_stats_value,
            &mut seq,
            emit,
            &mut persist_sink,
            &persist_warnings,
            &now_ts,
            pinned_language.as_deref(),
        )?;
        Ok(cancelled)
    })();
    // Cancel worker owners before writing failure recovery. No more lane
    // corrections or speaker events are admitted after this boundary.
    drop(confirm_lane);
    drop(diarization_lane);
    finish_listen_session_outcome(
        outcome,
        capture.as_mut(),
        &run_id,
        &mut seq,
        emit,
        &mut persist_sink,
        &now_ts(),
    )
}

fn listen_diarization_event_value(
    run_id: &str,
    seq: u64,
    ts: &str,
    event: crate::listen_diarization::ListenDiarizationEvent,
) -> serde_json::Value {
    match event {
        crate::listen_diarization::ListenDiarizationEvent::Coverage(coverage) => {
            robot::listen_diarization_update_value(run_id, seq, ts, &coverage)
        }
        crate::listen_diarization::ListenDiarizationEvent::Warning { reason, detail } => {
            robot::listen_warning_value(run_id, seq, ts, reason, detail)
        }
    }
}

fn fill_step_stats(
    stats: &mut ListenSessionStats,
    step_latencies_ms: &ListenLatencySummary,
    confirm_lag_ms: &ListenLatencySummary,
    session_started: std::time::Instant,
    buffer: &SessionBuffer,
) {
    stats.wall_sec = session_started.elapsed().as_secs_f64();
    stats.audio_sec = buffer.received_audio_sec();
    stats.mean_step_latency_ms = step_latencies_ms.mean_ms();
    if let Some((_, p95)) = step_latencies_ms.rolling_percentiles_ms() {
        stats.p95_step_latency_ms = p95;
    }
    if let Some((p50, p95)) = confirm_lag_ms.rolling_percentiles_ms() {
        stats.confirm_lag_p50_ms = Some(p50);
        stats.confirm_lag_p95_ms = Some(p95);
        stats.confirm_lag_max_ms = Some(confirm_lag_ms.max_ms);
    }
}
/// Map one confirm-lane event to its robot NDJSON emission + session-stat
/// updates (bd-rt-confirm-lane-3okr). Shared by the in-loop drain and the
/// terminal drain so ordering/seq discipline is identical on both paths.
#[allow(clippy::too_many_arguments)]
fn handle_confirm_event(
    event: ConfirmLaneEvent,
    run_id: &str,
    seq: &mut u64,
    now_ts: &dyn Fn() -> String,
    emit: &mut dyn FnMut(serde_json::Value) -> FwResult<()>,
    stats: &mut ListenSessionStats,
    lag_samples_ms: &mut ListenLatencySummary,
    pending_since: &mut std::collections::HashMap<u32, std::time::Instant>,
    sink: &mut Option<ListenPersistSink>,
    persist_warnings: &mut Vec<String>,
) -> FwResult<()> {
    let correction = matches!(&event, ConfirmLaneEvent::Verdict(verdict) if !verdict.confirmed);
    let value = match event {
        ConfirmLaneEvent::Verdict(verdict) => {
            // Confirm lag = utterance_end -> verdict arrival (observation
            // for the latency harness; not a ledger claim).
            if let Some(started) = pending_since.remove(&verdict.utterance_id) {
                lag_samples_ms.record(started.elapsed().as_secs_f64() * 1000.0);
            }
            if verdict.confirmed {
                stats.confirmations_emitted += 1;
                robot::listen_transcript_confirm_value(
                    run_id,
                    *seq,
                    &now_ts(),
                    verdict.utterance_id,
                    &verdict.quality_model_id,
                    verdict.drift_wer,
                    verdict.drift_confidence_delta,
                    verdict.drift_edit_distance,
                    verdict.decode_ms,
                )
            } else {
                stats.corrections_emitted += 1;
                robot::listen_transcript_correct_value(
                    run_id,
                    *seq,
                    &now_ts(),
                    verdict.utterance_id,
                    verdict.correction_id,
                    &verdict.corrected_segments,
                    &verdict.quality_model_id,
                    verdict.drift_wer,
                    verdict.drift_confidence_delta,
                    verdict.drift_edit_distance,
                    verdict.decode_ms,
                )
            }
        }
        ConfirmLaneEvent::Warning { reason, detail } => {
            match reason.as_str() {
                "quality_model_unavailable"
                | "confirm_worker_unavailable"
                | "confirm_worker_failed" => {
                    pending_since.clear();
                }
                "confirm_job_failed" | "confirm_decode_incomplete" => {
                    if let Some(id) = detail["utterance_id"]
                        .as_u64()
                        .and_then(|id| u32::try_from(id).ok())
                    {
                        pending_since.remove(&id);
                    }
                }
                _ => {}
            }
            robot::listen_warning_value(run_id, *seq, &now_ts(), &reason, detail)
        }
        ConfirmLaneEvent::DroppedOldest {
            utterance_id,
            queue_bound,
        } => {
            pending_since.remove(&utterance_id);
            robot::listen_warning_value(
                run_id,
                *seq,
                &now_ts(),
                "confirm_lag",
                serde_json::json!({
                    "detail": "confirm queue full; dropped oldest unconfirmed utterance",
                    "dropped_utterance_id": utterance_id,
                    "queue_bound": queue_bound,
                }),
            )
        }
    };
    let correction_timestamp = correction
        .then(|| listen_event_identity(&value, *seq).map(|(_, timestamp)| timestamp.to_owned()))
        .transpose()?;
    record_and_emit_listen_value(value, seq, emit, sink, persist_warnings)?;
    if let Some(timestamp) = correction_timestamp
        && let Some(persist_sink) = sink.as_mut()
        && let Err(error) = persist_sink.flush_utterance(&timestamp)
    {
        // The correction and its authoritative projection share a savepoint.
        // Keep the exact pending batch on failure for the next flush or close.
        let warning = robot::listen_warning_value(
            run_id,
            *seq,
            &now_ts(),
            "persist_degraded",
            serde_json::json!({"detail": error.to_string()}),
        );
        return record_and_emit_listen_value(warning, seq, emit, sink, persist_warnings);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn warning_summary_is_bounded_without_suppressing_warning_events() {
        let mut summary = Vec::new();
        let mut seq = 0;
        let mut delivered = 0;
        for index in 0..2_000 {
            record_and_emit_listen_value(
                robot::listen_warning_value(
                    "warning-summary",
                    seq,
                    "2026-12-01T00:00:00Z",
                    "confirm_lag",
                    serde_json::json!({"utterance_id": index}),
                ),
                &mut seq,
                &mut |value| {
                    assert_eq!(value["detail"]["utterance_id"], index);
                    delivered += 1;
                    Ok(())
                },
                &mut None,
                &mut summary,
            )
            .unwrap();
        }
        assert_eq!(delivered, 2_000);
        assert_eq!(seq, 2_000);
        assert_eq!(summary, ["confirm_lag"]);
        for index in 0..100 {
            record_warning_summary(&mut summary, &format!("reason_{index}"));
        }
        record_warning_summary(
            &mut summary,
            &"x".repeat(LISTEN_WARNING_REASON_MAX_BYTES + 1),
        );
        assert_eq!(summary.len(), LISTEN_WARNING_SUMMARY_LIMIT + 1);
        assert_eq!(summary.last().unwrap(), LISTEN_WARNING_SUMMARY_OVERFLOW);
        assert!(
            summary
                .iter()
                .all(|reason| reason.len() <= LISTEN_WARNING_REASON_MAX_BYTES)
        );
    }

    fn cfg() -> SessionBufferConfig {
        SessionBufferConfig::default()
    }

    fn secs(buffer: &SessionBuffer) -> (f64, f64) {
        (buffer.session_offset_sec(), buffer.buffer_sec())
    }

    #[test]
    fn file_replay_opens_24_bit_stereo_as_a_bounded_capture_source() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        {
            let mut writer = hound::WavWriter::new(
                file.as_file_mut(),
                hound::WavSpec {
                    channels: 2,
                    sample_rate: 48_000,
                    bits_per_sample: 24,
                    sample_format: hound::SampleFormat::Int,
                },
            )
            .unwrap();
            for _ in 0..100 {
                writer.write_sample(-4_194_304_i32).unwrap();
                writer.write_sample(4_194_304_i32).unwrap();
            }
            writer.finalize().unwrap();
        }
        let config = ListenConfig {
            source: ListenSource::FileReplay {
                path: file.path().to_owned(),
                realtime_pace: false,
            },
            step_ms: 1,
            ..ListenConfig::default()
        };
        let (mut source, backend, _, warning) = open_capture_source(&config).unwrap();
        assert_eq!(backend, "none");
        assert!(warning.is_none());
        assert_eq!((source.sample_rate(), source.channels()), (48_000, 2));
        let mut out = [0.0; 256];
        let first = source.read(&mut out, Duration::ZERO).unwrap();
        assert_eq!((first.frames, first.ended), (48, false));
        assert!(out[..96].chunks_exact(2).all(|frame| frame == [-0.5, 0.5]));
        source.stop().unwrap();
        let stopped = source.read(&mut out, Duration::ZERO).unwrap();
        assert_eq!((stopped.frames, stopped.ended), (0, true));
    }

    fn live_decode_output(
        segments: &[(f64, f64, &str)],
        attn_frames: &[u32],
    ) -> crate::native_engine::decode::DecodeOutput {
        use crate::native_engine::decode::{DecodeOutput, TokenAttn, WindowStats};

        DecodeOutput {
            segments: segments
                .iter()
                .map(|&(start, end, text)| crate::model::TranscriptionSegment {
                    start_sec: Some(start),
                    end_sec: Some(end),
                    text: text.to_owned(),
                    speaker: None,
                    confidence: Some(0.9),
                })
                .collect(),
            language: Some("en".to_owned()),
            windows: vec![WindowStats {
                avg_logprob: -0.1,
                no_speech_prob: 0.01,
                tokens: attn_frames.len(),
                window_offset_sec: 0.0,
                token_attn: attn_frames
                    .iter()
                    .enumerate()
                    .map(|(index, &attn_frame)| TokenAttn {
                        token_index: index as u32,
                        attn_frame,
                        text_bytes: Vec::new(),
                    })
                    .collect(),
            }],
            dropped_windows: Vec::new(),
            work: crate::native_engine::decode::DecodeWorkStats::default(),
            speaker_turns_ms: Vec::new(),
            word_timings: None,
        }
    }

    #[test]
    fn capture_gap_read_requires_ordered_unmixed_native_boundaries() {
        use crate::capture::{CaptureDiscontinuity, CaptureRead};

        let boundary = CaptureRead {
            frames: 0,
            ended: false,
            overrun_frames_dropped: 10,
            discontinuity: Some(CaptureDiscontinuity {
                start_frame: 10,
                end_frame: 20,
            }),
        };
        assert_eq!(capture_read_end(&boundary, 10, 100).unwrap(), 20);
        for invalid in [
            CaptureRead {
                frames: 1,
                ..boundary
            },
            CaptureRead {
                ended: true,
                ..boundary
            },
            CaptureRead {
                discontinuity: Some(CaptureDiscontinuity {
                    start_frame: 9,
                    end_frame: 20,
                }),
                ..boundary
            },
            CaptureRead {
                discontinuity: Some(CaptureDiscontinuity {
                    start_frame: 11,
                    end_frame: 20,
                }),
                ..boundary
            },
            CaptureRead {
                discontinuity: Some(CaptureDiscontinuity {
                    start_frame: 10,
                    end_frame: 10,
                }),
                ..boundary
            },
            CaptureRead {
                discontinuity: Some(CaptureDiscontinuity {
                    start_frame: 10,
                    end_frame: 9,
                }),
                ..boundary
            },
        ] {
            assert!(capture_read_end(&invalid, 10, 100).is_err());
        }
        let telemetry_only = CaptureRead {
            discontinuity: None,
            overrun_frames_dropped: 999,
            ..boundary
        };
        assert_eq!(capture_read_end(&telemetry_only, 10, 100).unwrap(), 10);
        let pcm = CaptureRead {
            frames: 2,
            ..telemetry_only
        };
        assert_eq!(capture_read_end(&pcm, 10, 100).unwrap(), 12);
        assert!(capture_read_end(&pcm, 10, 1).is_err());
        assert!(capture_read_end(&pcm, u64::MAX, 100).is_err());
    }

    #[test]
    fn capture_gap_buffer_reset_preserves_received_count_and_drops_context() {
        let mut buffer = SessionBuffer::new(cfg());
        buffer.push(&[0.1; 800]);
        buffer.append_committed_text("previous utterance");
        buffer.end_utterance();
        buffer.append_committed_text("current committed words");
        assert!(buffer.prompt().is_some());
        buffer.reset_after_capture_gap(1_777).unwrap();
        assert!(buffer.window().is_empty());
        assert!(buffer.prompt().is_none());
        assert_eq!(buffer.end_sample(), 1_777);
        assert_eq!(buffer.committed_through, 1_777);
        assert_eq!(buffer.received_audio_sec(), 0.05);
        assert_eq!(buffer.context_epoch, 1);
        buffer.push(&[0.2; 320]);
        assert_eq!(buffer.end_sample(), 2_097);
        assert_eq!(buffer.received_audio_sec(), 0.07);
        assert!(buffer.reset_after_capture_gap(2_096).is_err());
        assert_eq!(buffer.window(), &[0.2; 320]);
        // A native-rate loss can fit between two 16 kHz sample positions.
        // Even a zero-width mapped gap must break prompt continuity.
        buffer.append_committed_text("must not carry");
        buffer.reset_after_capture_gap(2_097).unwrap();
        assert!(buffer.prompt().is_none());
        assert_eq!(buffer.context_epoch, 2);
        assert_eq!(buffer.received_audio_sec(), 0.07);
    }

    #[test]
    fn capture_gap_vad_reset_discards_partial_frames_and_onset_evidence() {
        let mut vad = StreamingVad::new(StreamingVadConfig {
            min_speech_ms: 40,
            endpoint_ms: 40,
            pre_pad_ms: 200,
            ..StreamingVadConfig::default()
        });
        assert!(vad.push(&[0.1; 480]).is_empty());
        assert_eq!(vad.partial.len(), 160);
        assert_eq!(vad.onset_window.len(), 1);
        vad.reset_at_sample(1_003);
        assert!(vad.partial.is_empty());
        assert!(vad.onset_window.is_empty());
        assert!(!vad.in_speech());
        assert!(vad.push(&[0.2; 320]).is_empty());
        assert_eq!(
            vad.push(&[0.2; 320]),
            vec![VadEdge::SpeechStarted {
                t_sec: 1_003.0 / 16_000.0
            }]
        );
        assert_eq!(
            vad.push(&[0.0; 640]),
            vec![VadEdge::Endpoint {
                t_sec: 1_643.0 / 16_000.0
            }]
        );
    }

    fn capture_gap_config() -> ListenConfig {
        ListenConfig {
            source: ListenSource::FileReplay {
                path: std::path::PathBuf::from("injected-capture.wav"),
                realtime_pace: false,
            },
            policy: ListenPolicy::EndpointCommit,
            quality_model: QualityModelSetting::Disabled,
            vad_enabled: false,
            stats_interval_sec: 0.0,
            ..ListenConfig::default()
        }
    }

    fn prepared_capture_fixture(
        sample_rate: u32,
        script: Vec<crate::capture::MockStep>,
    ) -> PreparedListenSession {
        PreparedListenSession {
            capture: (
                Box::new(crate::capture::MockCaptureSource::new(
                    sample_rate,
                    1,
                    script,
                )),
                "injected",
                "injected capture".to_owned(),
                None,
            ),
            resampler: (sample_rate != SAMPLE_RATE as u32).then(|| {
                crate::capture::StreamingResampler::new(sample_rate, 1, SAMPLE_RATE as u32)
                    .expect("fixture resampler")
            }),
            fast_model_label: "injected-fast".to_owned(),
            initial_language: None,
            fallback_warning: None,
            confirm_label: None,
            confirm_lane: None,
            diarization_lane: None,
            diarization_mode: crate::listen_diarization::ListenDiarizationMode::Replay,
            fast_lane_threads: 1,
            session_started: Instant::now(),
        }
    }

    #[test]
    fn interrupt_in_capture_gap_decode_preserves_the_pre_gap_tail() {
        use crate::capture::{CaptureDiscontinuity, MockStep};
        use std::sync::atomic::{AtomicBool, Ordering};

        let prepared = prepared_capture_fixture(
            16_000,
            vec![
                MockStep::Deliver(vec![0.1; 1_600]),
                MockStep::Discontinuity(CaptureDiscontinuity {
                    start_frame: 1_600,
                    end_frame: 3_200,
                }),
                MockStep::End,
            ],
        );
        let signal = AtomicBool::new(false);
        let mut events = Vec::new();
        let mut calls = 0;
        let cancelled = run_prepared_listen_session(
            &capture_gap_config(),
            &mut |event| {
                events.push(event);
                Ok(())
            },
            &|| signal.load(Ordering::SeqCst),
            prepared,
            &mut |pcm, _, check| {
                calls += 1;
                if calls == 2 {
                    // A provisional step preceded this first gap close.
                    signal.store(true, Ordering::SeqCst);
                    check()?;
                    panic!("gap decode should yield to the interrupt");
                }
                check()?;
                assert_eq!(pcm.len(), 1_600);
                Ok(live_decode_output(&[(0.0, 0.1, "last words")], &[]))
            },
        )
        .expect("bounded gap finalization");
        assert!(cancelled);
        assert_eq!(calls, 3);
        let ends: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "utterance_end")
            .collect();
        assert_eq!(ends.len(), 1);
        assert_eq!(ends[0]["reason"], "capture_gap");
        assert_eq!(ends[0]["text"], "last words");
        assert_eq!(ends[0]["t1_sec"], 0.1);
    }

    #[test]
    fn interrupted_endpoint_preserves_both_utterances_in_the_current_read() {
        use crate::capture::MockStep;
        use std::sync::atomic::{AtomicBool, Ordering};

        let config = ListenConfig {
            vad_enabled: true,
            vad: StreamingVadConfig {
                min_speech_ms: 40,
                endpoint_ms: 40,
                pre_pad_ms: 0,
                ..StreamingVadConfig::default()
            },
            ..capture_gap_config()
        };
        // Two speech/silence pairs in ONE capture read. At the first
        // endpoint the VAD has already consumed the second pair as well.
        let mut pcm = Vec::new();
        for level in [0.1, 0.0, 0.2, 0.0] {
            pcm.extend(std::iter::repeat_n(level, 640));
        }
        let prepared =
            prepared_capture_fixture(16_000, vec![MockStep::Deliver(pcm), MockStep::End]);
        let signal = AtomicBool::new(false);
        let mut events = Vec::new();
        let mut calls = 0;
        let cancelled = run_prepared_listen_session(
            &config,
            &mut |event| {
                events.push(event);
                Ok(())
            },
            &|| signal.load(Ordering::SeqCst),
            prepared,
            &mut |pcm, _, check| {
                calls += 1;
                if calls == 1 {
                    signal.store(true, Ordering::SeqCst);
                    check()?;
                    panic!("first endpoint should yield to the interrupt");
                }
                check()?;
                assert_eq!(pcm.len(), 640);
                let label = if pcm[0] == 0.1 { "first" } else { "second" };
                Ok(live_decode_output(&[(0.0, 0.04, label)], &[]))
            },
        )
        .expect("interrupted VAD block");
        assert!(cancelled);
        assert_eq!(calls, 3);
        let ends: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "utterance_end")
            .collect();
        assert_eq!(ends.len(), 2);
        for (end, (text, from, through)) in ends
            .iter()
            .zip([("first", 0.0, 0.04), ("second", 0.08, 0.12)])
        {
            assert_eq!(end["text"], text);
            assert_eq!(end["reason"], "endpoint");
            assert_eq!(end["t0_sec"], from);
            assert_eq!(end["t1_sec"], through);
        }
    }

    #[test]
    fn wall_time_limit_cancels_a_provisional_decode_and_finishes_accepted_audio() {
        use crate::capture::MockStep;

        let config = ListenConfig {
            max_seconds: 0.25,
            ..capture_gap_config()
        };
        let prepared = prepared_capture_fixture(
            16_000,
            vec![MockStep::Deliver(vec![0.1; 1_600]), MockStep::End],
        );
        let mut calls = 0;
        let mut events = Vec::new();
        let interrupted = run_prepared_listen_session(
            &config,
            &mut |event| {
                events.push(event);
                Ok(())
            },
            &|| false,
            prepared,
            &mut |_, _, check| {
                calls += 1;
                if calls == 1 {
                    std::thread::sleep(Duration::from_millis(260));
                    check()?;
                    panic!("expired capture must stop the provisional pass");
                }
                check()?;
                Ok(live_decode_output(&[(0.0, 0.1, "saved")], &[]))
            },
        )
        .expect("bounded listening");
        assert!(!interrupted, "wall-time expiry is a normal completion");
        assert_eq!(calls, 2);
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "utterance_end" && event["text"] == "saved")
        );
        assert!(
            !events
                .iter()
                .any(|event| event["event"] == "transcript.partial")
        );
    }

    #[test]
    fn interrupted_and_timed_capture_preserve_buffered_speech_across_ordered_loss() {
        use crate::capture::{
            CaptureDiscontinuity, CaptureRead, CaptureSource, MockCaptureSource, MockStep,
        };
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        struct BufferedMic {
            ring: MockCaptureSource,
            first_read: Arc<AtomicBool>,
            stopped: Arc<AtomicBool>,
        }
        impl CaptureSource for BufferedMic {
            fn sample_rate(&self) -> u32 {
                self.ring.sample_rate()
            }
            fn channels(&self) -> u16 {
                self.ring.channels()
            }
            fn read(&mut self, raw: &mut [f32], wait: Duration) -> FwResult<CaptureRead> {
                if self.first_read.swap(true, Ordering::SeqCst) {
                    assert!(
                        self.stopped.load(Ordering::SeqCst),
                        "freeze the microphone before draining"
                    );
                }
                self.ring.read(raw, wait)
            }
            fn stop(&mut self) -> FwResult<()> {
                // A stopped microphone retains the frames accepted by its callback.
                self.stopped.store(true, Ordering::SeqCst);
                Ok(())
            }
        }

        for interrupt in [true, false] {
            let config = ListenConfig {
                source: ListenSource::Mic {
                    device: None,
                    backend: CaptureBackend::Cpal,
                },
                max_seconds: if interrupt { 0.0 } else { f64::MIN_POSITIVE },
                ..capture_gap_config()
            };
            let first_read = Arc::new(AtomicBool::new(false));
            let stopped = Arc::new(AtomicBool::new(false));
            let mut prepared = prepared_capture_fixture(16_000, vec![]);
            prepared.capture.0 = Box::new(BufferedMic {
                ring: MockCaptureSource::new(
                    16_000,
                    1,
                    vec![
                        MockStep::Deliver(vec![0.1; 1_600]),
                        MockStep::Discontinuity(CaptureDiscontinuity {
                            start_frame: 1_600,
                            end_frame: 3_200,
                        }),
                        MockStep::Deliver(vec![0.2; 1_600]),
                        MockStep::End,
                    ],
                ),
                first_read: Arc::clone(&first_read),
                stopped: Arc::clone(&stopped),
            });
            let mut events = Vec::new();
            let cancelled = run_prepared_listen_session(
                &config,
                &mut |event| {
                    events.push(event);
                    Ok(())
                },
                &|| interrupt && first_read.load(Ordering::SeqCst),
                prepared,
                &mut |pcm, _, check| {
                    check()?;
                    assert!(stopped.load(Ordering::SeqCst));
                    assert_eq!(pcm.len(), 1_600);
                    let label = if pcm[0] == 0.1 { "before" } else { "after" };
                    assert!(pcm.iter().all(|&sample| sample == pcm[0]));
                    Ok(live_decode_output(&[(0.0, 0.1, label)], &[]))
                },
            )
            .expect("drain queued microphone data");
            assert_eq!(cancelled, interrupt);
            let ends: Vec<_> = events
                .iter()
                .filter(|event| event["event"] == "utterance_end")
                .collect();
            assert_eq!(ends.len(), 2);
            assert_eq!(ends[0]["reason"], "capture_gap");
            assert_eq!(ends[0]["text"], "before");
            assert_eq!(ends[1]["reason"], "session_end");
            assert_eq!(ends[1]["text"], "after");
            assert_eq!(ends[1]["t0_sec"], 0.2);
            assert_eq!(ends[1]["t1_sec"], 0.3);
            assert_eq!(events.last().unwrap()["audio_sec"], 0.2);
            assert_eq!(events.last().unwrap()["capture_overruns"], 1_600);
        }
    }

    #[test]
    fn live_partial_retraction_clears_discarded_words_once_and_honors_no_partials() {
        use crate::capture::MockStep;

        for policy in [
            ListenPolicy::AlignAtt,
            ListenPolicy::EndpointCommit,
            ListenPolicy::LocalAgreement,
            ListenPolicy::LocalAgreementWord,
        ] {
            for emit_partials in [true, false] {
                let config = ListenConfig {
                    policy,
                    emit_partials,
                    step_ms: 20,
                    ..capture_gap_config()
                };
                let prepared = prepared_capture_fixture(
                    SAMPLE_RATE as u32,
                    vec![
                        MockStep::Deliver(vec![0.1; 320]),
                        MockStep::Deliver(vec![0.1; 320]),
                        MockStep::Deliver(vec![0.1; 320]),
                        MockStep::Deliver(vec![0.1; 320]),
                        MockStep::End,
                    ],
                );
                let mut calls = 0;
                let mut events = Vec::new();
                run_prepared_listen_session(
                    &config,
                    &mut |event| {
                        events.push(event);
                        Ok(())
                    },
                    &|| false,
                    prepared,
                    &mut |pcm, _, _| {
                        calls += 1;
                        let text = match calls {
                            2 => "discarded preview",
                            5 => "accepted words",
                            _ => return Ok(live_decode_output(&[], &[])),
                        };
                        Ok(live_decode_output(
                            &[(0.0, pcm.len() as f64 / SAMPLE_RATE as f64, text)],
                            &[],
                        ))
                    },
                )
                .expect("mutable preview can become empty before finalization");
                assert_eq!(calls, 5);
                robot::NdjsonStreamValidator::new(robot::StreamOutcome::Success)
                    .validate(&events)
                    .expect("retraction preserves the live event contract");
                let partials: Vec<_> = events
                    .iter()
                    .filter(|event| event["event"] == "transcript.partial")
                    .collect();
                let delta = events
                    .iter()
                    .find(|event| event["event"] == "transcript.delta")
                    .unwrap();
                assert_eq!(delta["text"], "accepted words");
                if emit_partials {
                    assert_eq!(partials.len(), 2, "policy {policy:?}");
                    assert_eq!(partials[0]["text"], "discarded preview");
                    assert_eq!(partials[0]["generation"], 1);
                    assert_eq!(partials[1]["text"], "");
                    assert_eq!(partials[1]["generation"], 2);
                    assert!(partials[1]["seq"].as_u64() < delta["seq"].as_u64());
                } else {
                    assert!(partials.is_empty(), "--no-partials policy {policy:?}");
                }
                let end = events
                    .iter()
                    .find(|event| event["event"] == "utterance_end")
                    .unwrap();
                assert_eq!(end["text"], "accepted words");
            }
        }
    }

    #[test]
    fn committed_delta_clears_the_preview_without_an_extra_empty_partial() {
        use crate::capture::MockStep;

        let config = ListenConfig {
            policy: ListenPolicy::LocalAgreement,
            step_ms: 20,
            ..capture_gap_config()
        };
        let prepared = prepared_capture_fixture(
            SAMPLE_RATE as u32,
            vec![
                MockStep::Deliver(vec![0.1; 320]),
                MockStep::Deliver(vec![0.1; 320]),
                MockStep::Deliver(vec![0.1; 320]),
                MockStep::End,
            ],
        );
        let mut calls = 0;
        let mut events = Vec::new();
        run_prepared_listen_session(
            &config,
            &mut |event| {
                events.push(event);
                Ok(())
            },
            &|| false,
            prepared,
            &mut |pcm, _, _| {
                calls += 1;
                if calls <= 2 {
                    Ok(live_decode_output(
                        &[(0.0, pcm.len() as f64 / SAMPLE_RATE as f64, "agreed")],
                        &[],
                    ))
                } else {
                    Ok(live_decode_output(&[], &[]))
                }
            },
        )
        .unwrap();
        let partials: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "transcript.partial")
            .collect();
        assert_eq!(partials.len(), 1, "the delta itself clears the preview");
        assert_eq!(partials[0]["text"], "agreed");
        let delta = events
            .iter()
            .find(|event| event["event"] == "transcript.delta")
            .unwrap();
        assert_eq!(delta["text"], "agreed");
        assert!(delta["seq"].as_u64() > partials[0]["seq"].as_u64());
        robot::NdjsonStreamValidator::new(robot::StreamOutcome::Success)
            .validate(&events)
            .unwrap();
    }

    #[test]
    fn resegmented_local_agreement_advances_live_audio_and_preserves_delta_bytes() {
        use crate::capture::MockStep;

        for policy in [
            ListenPolicy::LocalAgreement,
            ListenPolicy::LocalAgreementWord,
        ] {
            let config = ListenConfig {
                policy,
                step_ms: 20,
                ..capture_gap_config()
            };
            let prepared = prepared_capture_fixture(
                SAMPLE_RATE as u32,
                vec![
                    MockStep::Deliver(vec![0.1; 320]),
                    MockStep::Deliver(vec![0.2; 320]),
                    MockStep::Deliver(vec![0.3; 320]),
                    MockStep::Deliver(vec![0.4; 320]),
                    MockStep::End,
                ],
            );
            let mut calls = 0;
            let mut events = Vec::new();
            run_prepared_listen_session(
                &config,
                &mut |event| {
                    events.push(event);
                    Ok(())
                },
                &|| false,
                prepared,
                &mut |pcm, params, _| {
                    calls += 1;
                    assert!(!params.record_token_attn);
                    assert_eq!(
                        params.word_timestamps,
                        policy == ListenPolicy::LocalAgreementWord && calls < 5
                    );
                    let segments = match calls {
                        1 => {
                            assert_eq!(pcm, &[0.1; 320]);
                            assert_eq!(params.initial_prompt, None);
                            vec![(0.0, 0.02, "Au café bleu")]
                        }
                        2 => {
                            assert_eq!(pcm.len(), 640);
                            assert_eq!(pcm.first(), Some(&0.1));
                            // Shared words now occupy a shorter complete segment.
                            vec![(0.0, 0.02, "Au\t café"), (0.02, 0.04, "noir")]
                        }
                        3 => {
                            assert_eq!(pcm.len(), 640);
                            assert_eq!(pcm.first(), Some(&0.2));
                            assert_eq!(params.initial_prompt.as_deref(), Some("Au\t café"));
                            vec![(0.0, 0.04, "noir encore")]
                        }
                        4 => {
                            assert_eq!(pcm.len(), 960);
                            assert_eq!(pcm.first(), Some(&0.2));
                            vec![(0.0, 0.02, "noir"), (0.02, 0.06, "toujours")]
                        }
                        5 => {
                            // Endpoint sees only the audio after both commits.
                            assert_eq!(pcm.len(), 640);
                            assert_eq!(pcm.first(), Some(&0.3));
                            assert_eq!(pcm.last(), Some(&0.4));
                            assert_eq!(params.initial_prompt.as_deref(), Some("Au\t café noir"));
                            vec![(0.0, 0.04, "toujours")]
                        }
                        _ => panic!("unexpected decode {calls}"),
                    };
                    // Exercise both the model-agnostic policy and the word
                    // policy's unsupported/missing-DTW fallback in the driver.
                    Ok(live_decode_output(&segments, &[]))
                },
            )
            .expect("resegmented agreement must drive real live commits");
            assert_eq!(calls, 5);
            robot::NdjsonStreamValidator::new(robot::StreamOutcome::Success)
                .validate(&events)
                .expect("append-only live event contract");
            let deltas: Vec<_> = events
                .iter()
                .filter(|event| event["event"] == "transcript.delta")
                .collect();
            assert_eq!(deltas.len(), 3);
            assert_eq!(deltas[0]["text"], "Au\t café");
            assert_eq!(deltas[1]["text"], " noir");
            assert_eq!(deltas[2]["text"], " toujours");
            assert_eq!(deltas[0]["t1_sec"], deltas[1]["t0_sec"]);
            assert_eq!(deltas[1]["t1_sec"], deltas[2]["t0_sec"]);
            assert_eq!(deltas[0]["t1_sec"], 0.02);
            assert_eq!(deltas[1]["t1_sec"], 0.04);
            let end = events
                .iter()
                .find(|event| event["event"] == "utterance_end")
                .unwrap();
            assert_eq!(end["text"], "Au\t café noir toujours");
            assert_eq!(
                end["text"].as_str().unwrap(),
                deltas
                    .iter()
                    .map(|event| event["text"].as_str().unwrap())
                    .collect::<String>()
            );
        }
    }

    #[test]
    fn rolling_out_idle_audio_preserves_local_agreement_during_speech() {
        use crate::capture::MockStep;

        let config = ListenConfig {
            policy: ListenPolicy::LocalAgreement,
            step_ms: 20,
            vad_enabled: true,
            vad: StreamingVadConfig {
                min_speech_ms: 20,
                pre_pad_ms: 0,
                ..StreamingVadConfig::default()
            },
            buffer: SessionBufferConfig {
                max_buffer_sec: 0.2,
                ..SessionBufferConfig::default()
            },
            ..capture_gap_config()
        };
        // Each speech block evicts 40 ms of old silence. Both step decodes
        // still begin at the exact same speech onset, 400 ms into the session.
        let prepared = prepared_capture_fixture(
            16_000,
            vec![
                MockStep::Deliver(vec![0.0; 6400]),
                MockStep::Deliver(vec![0.1; 640]),
                MockStep::Deliver(vec![0.1; 640]),
                MockStep::End,
            ],
        );
        let mut events = Vec::new();
        run_prepared_listen_session(
            &config,
            &mut |event| {
                events.push(event);
                Ok(())
            },
            &|| false,
            prepared,
            &mut |pcm, params, _| {
                assert!(pcm.iter().all(|&sample| sample == 0.1));
                let text = if params.initial_prompt.is_some() {
                    "tail"
                } else {
                    "stable"
                };
                Ok(live_decode_output(&[(0.0, 0.02, text)], &[]))
            },
        )
        .unwrap();
        let deltas: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "transcript.delta")
            .collect();
        assert_eq!(deltas.len(), 2);
        assert_eq!(deltas[0]["text"], "stable");
        assert_eq!(deltas[1]["text"], " tail");
        assert_eq!(deltas[0]["t1_sec"], deltas[1]["t0_sec"]);
    }

    #[test]
    fn live_confirmation_retains_source_confidence_across_commits_and_resets_after_gap() {
        use crate::capture::{CaptureDiscontinuity, MockStep};

        let config = ListenConfig {
            policy: ListenPolicy::LocalAgreement,
            step_ms: 20,
            ..capture_gap_config()
        };
        let mut prepared = prepared_capture_fixture(
            SAMPLE_RATE as u32,
            vec![
                MockStep::Deliver(vec![0.1; 320]),
                MockStep::Deliver(vec![0.1; 320]),
                MockStep::Discontinuity(CaptureDiscontinuity {
                    start_frame: 640,
                    end_frame: 1_280,
                }),
                MockStep::Deliver(vec![0.2; 320]),
                MockStep::End,
            ],
        );
        let (sent, observed) = std::sync::mpsc::channel();
        let decoder: QualityDecoder = Box::new(move |job, _, _| {
            sent.send((
                job.utterance_id,
                job.committed_text.clone(),
                job.committed_confidence,
            ))
            .unwrap();
            let mut quality = if job.utterance_id == 1 {
                live_decode_output(
                    &[
                        (0.0, 0.005, "first"),
                        (0.005, 0.01, "second"),
                        (0.01, 0.04, "third"),
                    ],
                    &[],
                )
                .segments
            } else {
                vec![segment("after")]
            };
            if job.utterance_id == 1 {
                quality[0].confidence = Some(0.2);
                quality[1].confidence = Some(0.8);
            } else {
                quality[0].confidence = Some(0.4);
            }
            DecodeOutcome::Segments(quality, "quality".to_owned())
        });
        prepared.confirm_label = Some("quality".to_owned());
        prepared.confirm_lane = Some(ConfirmLane::spawn(2, ConfirmBackpressure::Block, decoder));
        let mut before_gap_decodes = 0;
        let mut events = Vec::new();
        run_prepared_listen_session(
            &config,
            &mut |event| {
                events.push(event);
                Ok(())
            },
            &|| false,
            prepared,
            &mut |pcm, _, _| {
                let duration = samples_to_seconds(pcm.len() as u64);
                if pcm[0] == 0.2 {
                    let mut output = live_decode_output(&[(0.0, duration, "after")], &[]);
                    output.segments[0].confidence = Some(0.4);
                    return Ok(output);
                }
                before_gap_decodes += 1;
                if before_gap_decodes == 3 {
                    return Ok(live_decode_output(&[(0.0, duration, "third")], &[]));
                }
                let tail = if before_gap_decodes == 1 {
                    "maybe"
                } else {
                    "changing"
                };
                let mut output = live_decode_output(
                    &[
                        (0.0, 0.005, "first"),
                        (0.005, 0.01, "second"),
                        (0.01, duration, tail),
                    ],
                    &[],
                );
                output.segments[0].confidence = Some(0.2);
                output.segments[1].confidence = Some(0.8);
                output.segments[2].confidence = None;
                Ok(output)
            },
        )
        .expect("source confidence follows every committed prefix");
        assert_eq!(before_gap_decodes, 3);
        robot::NdjsonStreamValidator::new(robot::StreamOutcome::Success)
            .validate(&events)
            .expect("confidence-aware confirmation preserves the event contract");
        let jobs: Vec<_> = observed.try_iter().collect();
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].0, 1);
        assert_eq!(jobs[0].1, "first second third");
        assert!((jobs[0].2.unwrap() - 1.9 / 3.0).abs() < 1e-12);
        assert_eq!(jobs[1], (2, "after".to_owned(), Some(0.4)));
        let confirms: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "transcript.confirm")
            .collect();
        assert_eq!(confirms.len(), 2);
        assert!(
            confirms
                .iter()
                .all(|event| event["drift"]["confidence_delta"] == 0.0)
        );
        assert!(
            !events
                .iter()
                .any(|event| event["event"] == "transcript.correct")
        );
    }

    #[test]
    fn backdated_vad_endpoint_preserves_committed_audio_and_next_onset() {
        use crate::capture::MockStep;

        let config = ListenConfig {
            policy: ListenPolicy::LocalAgreement,
            step_ms: 20,
            vad_enabled: true,
            vad: StreamingVadConfig {
                min_speech_ms: 40,
                endpoint_ms: 80,
                pre_pad_ms: 200,
                ..StreamingVadConfig::default()
            },
            ..capture_gap_config()
        };
        let mut prepared = prepared_capture_fixture(
            16_000,
            vec![
                MockStep::Deliver(vec![0.1; 640]),
                MockStep::Deliver(vec![0.0; 640]), // agreement at 80 ms
                MockStep::Deliver(vec![0.0; 640]), // endpoint backdated to 40 ms
                MockStep::Deliver(vec![0.2; 640]),
                MockStep::End,
            ],
        );
        let (sent, observed) = std::sync::mpsc::channel();
        let decoder: QualityDecoder = Box::new(move |job, _, _| {
            sent.send((job.utterance_id, job.pcm.len())).unwrap();
            DecodeOutcome::Segments(vec![segment(&job.committed_text)], "quality".to_owned())
        });
        prepared.confirm_label = Some("quality".to_owned());
        prepared.confirm_lane = Some(ConfirmLane::spawn(2, ConfirmBackpressure::Block, decoder));
        let mut events = Vec::new();
        run_prepared_listen_session(
            &config,
            &mut |event| {
                events.push(event);
                Ok(())
            },
            &|| false,
            prepared,
            &mut |pcm, _, _| {
                let text = if pcm.contains(&0.1) {
                    "first"
                } else {
                    "second"
                };
                Ok(live_decode_output(
                    &[(0.0, samples_to_seconds(pcm.len() as u64), text)],
                    &[],
                ))
            },
        )
        .unwrap();

        let delta = events
            .iter()
            .find(|event| event["event"] == "transcript.delta")
            .unwrap();
        let end = events
            .iter()
            .find(|event| event["event"] == "utterance_end")
            .unwrap();
        let next = events
            .iter()
            .find(|event| event["event"] == "speech_started" && event["utterance_id"] == 2)
            .unwrap();
        assert_eq!(delta["t1_sec"], 0.08);
        assert_eq!(end["t1_sec"], delta["t1_sec"]);
        assert_eq!(end["text"], "first");
        assert_eq!(next["t_session_sec"], end["t1_sec"]);
        assert_eq!(
            observed.try_iter().collect::<Vec<_>>(),
            [(1, 1280), (2, 1280)]
        );
    }

    fn assert_capture_gap_driver_timestamps(persist: bool) {
        use crate::capture::{CaptureDiscontinuity, MockStep};

        let directory = tempfile::tempdir().unwrap();
        let config = ListenConfig {
            persist,
            db_path: directory.path().join("capture-gap.sqlite3"),
            ..capture_gap_config()
        };
        let prepared = prepared_capture_fixture(
            16_000,
            vec![
                MockStep::Deliver(vec![0.1; 800]),
                // Telemetry races ahead of retained pre-gap audio. It must
                // not close the utterance or move its sample clock early.
                MockStep::Overruns(1_600),
                MockStep::Deliver(vec![0.1; 800]),
                MockStep::Discontinuity(CaptureDiscontinuity {
                    start_frame: 1_600,
                    end_frame: 3_200,
                }),
                MockStep::Deliver(vec![0.2; 1_600]),
                MockStep::End,
            ],
        );
        let mut events = Vec::new();
        let mut decoded = Vec::new();
        let cancelled = run_prepared_listen_session(
            &config,
            &mut |event| {
                events.push(event);
                Ok(())
            },
            &|| false,
            prepared,
            &mut |pcm, params, check| {
                check()?;
                assert!(pcm.iter().all(|sample| *sample == pcm[0]));
                decoded.push((pcm.len(), pcm[0], params.initial_prompt.clone()));
                let text = if pcm[0] == 0.1 { "before" } else { "after" };
                Ok(live_decode_output(
                    &[(0.0, pcm.len() as f64 / SAMPLE_RATE as f64, text)],
                    &[],
                ))
            },
        )
        .expect("recover across capture gap");
        assert!(!cancelled);
        assert_eq!(
            decoded,
            vec![(800, 0.1, None), (1_600, 0.1, None), (1_600, 0.2, None)]
        );
        for (index, event) in events.iter().enumerate() {
            assert_eq!(event["seq"], index as u64);
        }
        let closed: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "utterance_end")
            .collect();
        assert_eq!(closed.len(), 2);
        assert_eq!(closed[0]["reason"], "capture_gap");
        assert_eq!(closed[0]["text"], "before");
        assert_eq!(closed[0]["t0_sec"], 0.0);
        assert_eq!(closed[0]["t1_sec"], 0.1);
        assert_eq!(closed[1]["text"], "after");
        assert_eq!(closed[1]["t0_sec"], 0.2);
        assert_eq!(closed[1]["t1_sec"], 0.3);
        let notices: Vec<_> = events
            .iter()
            .filter(|event| event["reason"] == "capture_overrun")
            .collect();
        assert_eq!(notices.len(), 2);
        assert_eq!(notices[0]["detail"]["phase"], "detected");
        assert_eq!(notices[1]["detail"]["phase"], "boundary");
        assert_eq!(notices[1]["detail"]["start_sample"], 1_600);
        assert_eq!(notices[1]["detail"]["end_sample"], 3_200);
        assert_eq!(notices[1]["detail"]["context_epoch"], 1);
        assert!(notices[1]["seq"].as_u64().unwrap() < closed[0]["seq"].as_u64().unwrap());
        let final_stats = events.last().unwrap();
        assert_eq!(final_stats["event"], "listen.session_stats");
        assert_eq!(final_stats["audio_sec"], 0.2);
        assert_eq!(final_stats["capture_overruns"], 1_600);

        if persist {
            let run_id = events[0]["run_id"].as_str().unwrap();
            let store = crate::storage::RunStore::open(&config.db_path).unwrap();
            let saved = store.load_run_details(run_id).unwrap().unwrap();
            assert_eq!(saved.transcript, "before after");
            assert_eq!(saved.segments.len(), 2);
            assert_eq!(saved.segments[0].end_sec, Some(0.1));
            assert_eq!(saved.segments[1].start_sec, Some(0.2));
            assert!(
                saved
                    .warnings
                    .iter()
                    .any(|warning| warning == "capture_overrun")
            );
            assert!(
                saved
                    .events
                    .iter()
                    .any(|event| event.code == "utterance_end"
                        && event.payload["reason"] == "capture_gap")
            );
        }
    }

    #[test]
    fn live_translation_pins_the_source_language_and_marks_english_output() {
        use crate::capture::MockStep;
        let directory = tempfile::tempdir().unwrap();
        let config = ListenConfig {
            persist: true,
            db_path: directory.path().join("translated.sqlite3"),
            translate: true,
            language: Some("auto".to_owned()),
            step_ms: 20,
            ..capture_gap_config()
        };
        let prepared = prepared_capture_fixture(
            16_000,
            vec![
                MockStep::Deliver(vec![0.1; 640]),
                MockStep::Deliver(vec![0.2; 640]),
                MockStep::End,
            ],
        );
        let mut calls = 0;
        let mut events = Vec::new();
        run_prepared_listen_session(
            &config,
            &mut |event| {
                events.push(event);
                Ok(())
            },
            &|| false,
            prepared,
            &mut |pcm, params, _check| {
                assert!(params.translate);
                assert_eq!(params.language.as_deref(), (calls > 0).then_some("es"));
                calls += 1;
                let mut output =
                    live_decode_output(&[(0.0, pcm.len() as f64 / 16_000.0, "good morning")], &[]);
                output.language = Some("es".to_owned());
                Ok(output)
            },
        )
        .unwrap();
        assert!(calls >= 2, "exercise the first and a later decode");
        assert_eq!(events[0]["task"], "translate");
        assert_eq!(events[0]["output_language"], "en");
        let store = crate::storage::RunStore::open(&config.db_path).unwrap();
        let run = store
            .load_run_details(events[0]["run_id"].as_str().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(run.transcript, "good morning");
        let request_json = store
            .stored_request_json(events[0]["run_id"].as_str().unwrap())
            .unwrap()
            .unwrap();
        let request: serde_json::Value = serde_json::from_str(&request_json).unwrap();
        assert_eq!(request["translate"], true);
        assert_eq!(request["language"], "auto");
    }

    #[test]
    fn live_translation_checks_loaded_model_geometry_independent_of_quantization() {
        let mut model = crate::native_engine::WhisperHParams {
            n_vocab: 51_864,
            n_audio_ctx: 1_500,
            n_audio_state: 384,
            n_audio_head: 6,
            n_audio_layer: 4,
            n_text_ctx: 448,
            n_text_state: 384,
            n_text_head: 6,
            n_text_layer: 4,
            n_mels: 80,
            ftype: 1,
        };
        assert!(model.require_translation().is_err());
        model.n_vocab = 51_865;
        assert!(model.require_translation().is_ok());
        model.n_vocab = 51_866;
        model.n_audio_layer = 32;
        for ftype in [1, 7] {
            model.ftype = ftype;
            assert!(model.require_translation().is_err());
        }
        model.n_text_layer = 32;
        assert!(model.require_translation().is_ok());
    }

    #[test]
    fn automatic_language_is_pinned_for_later_steps_and_quality_review() {
        use crate::capture::MockStep;

        let config = ListenConfig {
            language: Some("auto".to_owned()),
            step_ms: 1,
            ..capture_gap_config()
        };
        let mut prepared = prepared_capture_fixture(
            16_000,
            vec![
                MockStep::Deliver(vec![0.2; SAMPLE_RATE / 2]),
                MockStep::Deliver(vec![0.2; SAMPLE_RATE / 2]),
                MockStep::End,
            ],
        );
        let (sent, observed) = std::sync::mpsc::channel();
        let decoder: QualityDecoder = Box::new(move |job, _, _| {
            sent.send(job.language.clone()).unwrap();
            DecodeOutcome::Segments(vec![segment(&job.committed_text)], "quality".to_owned())
        });
        prepared.confirm_label = Some("quality".to_owned());
        prepared.confirm_lane = Some(ConfirmLane::spawn(1, ConfirmBackpressure::Block, decoder));
        let mut languages = Vec::new();
        run_prepared_listen_session(
            &config,
            &mut |_| Ok(()),
            &|| false,
            prepared,
            &mut |_, params, _| {
                languages.push(params.language.clone());
                if languages.len() == 1 {
                    let mut noise = live_decode_output(&[], &[]);
                    noise.language = Some("en".to_owned());
                    noise.dropped_windows.push(dropped_speech(0.0, 0.4));
                    return Ok(noise);
                }
                let mut output = live_decode_output(&[(0.0, 0.4, "hola")], &[]);
                output.language = Some("es".to_owned());
                Ok(output)
            },
        )
        .unwrap();
        assert_eq!(languages, [None, None, Some("es".to_owned())]);
        assert_eq!(observed.try_recv().unwrap().as_deref(), Some("es"));
    }

    #[test]
    fn unsupported_language_guesses_do_not_lock_later_speech_to_the_wrong_language() {
        let window = |text| DecodedListenWindow {
            start_sec: 0.0,
            end_sec: 1.0,
            output: live_decode_output(&[(0.0, 1.0, text)], &[]),
        };
        let mut language = None;
        window("   ").pin_language_from_speech(&mut language);
        let mut dropped = window("fragment");
        dropped
            .output
            .dropped_windows
            .push(dropped_speech(0.4, 0.8));
        dropped.pin_language_from_speech(&mut language);
        let mut noise = window("noise");
        noise.output.windows[0].no_speech_prob = 0.9;
        noise.pin_language_from_speech(&mut language);
        let mut uncertain = window("uncertain");
        uncertain.output.windows[0].avg_logprob = -2.0;
        uncertain.pin_language_from_speech(&mut language);
        assert!(language.is_none());

        let mut speech = window("bonjour");
        speech.output.language = Some("fr".to_owned());
        speech.pin_language_from_speech(&mut language);
        window("hello").pin_language_from_speech(&mut language);
        assert_eq!(language.as_deref(), Some("fr"));

        let mut explicit = Some("de".to_owned());
        speech.pin_language_from_speech(&mut explicit);
        assert_eq!(explicit.as_deref(), Some("de"));
    }

    #[test]
    fn fast_decode_error_closes_and_persists_only_the_committed_prefix() {
        use crate::capture::MockStep;

        // A second block either triggers another step or stays buffered until
        // the EOF decode. Both failure paths must finalize the same prefix.
        for step_ms in [1, 60_000] {
            let dir = tempfile::tempdir().unwrap();
            let config = ListenConfig {
                step_ms,
                policy: ListenPolicy::AlignAtt,
                persist: true,
                db_path: dir.path().join("failed-live.sqlite3"),
                ..capture_gap_config()
            };
            let prepared = prepared_capture_fixture(
                16_000,
                vec![
                    MockStep::Deliver(vec![0.2; SAMPLE_RATE]),
                    MockStep::Deliver(vec![0.2; SAMPLE_RATE / 4]),
                    MockStep::End,
                ],
            );
            let mut events = Vec::new();
            let mut calls = 0;
            let error = run_prepared_listen_session(
                &config,
                &mut |event| {
                    events.push(event);
                    Ok(())
                },
                &|| false,
                prepared,
                &mut |_, _, _| {
                    calls += 1;
                    if calls == 1 {
                        Ok(live_decode_output(
                            &[(0.0, 0.3, "kept"), (0.3, 0.9, "tentative")],
                            &[20],
                        ))
                    } else {
                        Err(FwError::InvalidRequest(
                            "injected decode failure".to_owned(),
                        ))
                    }
                },
            )
            .unwrap_err();

            assert!(matches!(
                &error,
                FwError::InvalidRequest(message) if message == "injected decode failure"
            ));
            assert_eq!(calls, 2);
            let closed = events.last().unwrap();
            assert_eq!(closed["event"], "utterance_end");
            assert_eq!(closed["reason"], "session_end");
            assert_eq!(closed["decode_error_code"], error.error_code());
            assert_eq!(closed["text"], "kept");
            assert_eq!(closed["delta_count"], 1);
            assert_eq!(closed["t1_sec"], 1.25);
            assert_eq!(
                events
                    .iter()
                    .filter(|v| v["event"] == "utterance_end")
                    .count(),
                1
            );
            assert!(
                events
                    .iter()
                    .any(|v| { v["event"] == "transcript.partial" && v["text"] == "tentative" })
            );
            let store = crate::storage::RunStore::open(&config.db_path).unwrap();
            let saved = store
                .load_run_details(closed["run_id"].as_str().unwrap())
                .unwrap()
                .unwrap();
            assert_eq!(saved.transcript, "kept");
            let mut tail = saved.events.iter().rev();
            assert_eq!(tail.next().unwrap().code, "run_error");
            assert_eq!(tail.next().unwrap().payload, *closed);
        }
    }

    #[test]
    fn capture_gap_driver_closes_exact_audio_and_preserves_separate_timestamps() {
        assert_capture_gap_driver_timestamps(false);
    }

    #[test]
    fn capture_gap_driver_closes_exact_audio_and_persists_separate_timestamps() {
        assert_capture_gap_driver_timestamps(true);
    }

    #[test]
    fn capture_gap_trailing_resampler_reset_never_flushes_synthetic_audio() {
        use crate::capture::{CaptureDiscontinuity, MockStep, StreamingResampler};

        for before_frames in [0usize, 4_800] {
            let before = vec![0.1; before_frames];
            let mut retained = Vec::new();
            StreamingResampler::new(48_000, 1, 16_000)
                .unwrap()
                .process(&before, &mut retained)
                .unwrap();
            let prepared = prepared_capture_fixture(
                48_000,
                vec![
                    MockStep::Deliver(before),
                    MockStep::Discontinuity(CaptureDiscontinuity {
                        start_frame: before_frames as u64,
                        end_frame: before_frames as u64 + 3,
                    }),
                    MockStep::End,
                ],
            );
            let mut events = Vec::new();
            let mut decoded = Vec::new();
            run_prepared_listen_session(
                &capture_gap_config(),
                &mut |event| {
                    events.push(event);
                    Ok(())
                },
                &|| false,
                prepared,
                &mut |pcm, _, check| {
                    check()?;
                    decoded.push(pcm.to_vec());
                    Ok(live_decode_output(
                        &[(0.0, pcm.len() as f64 / 16_000.0, "retained")],
                        &[],
                    ))
                },
            )
            .unwrap();

            let closed: Vec<_> = events
                .iter()
                .filter(|event| event["event"] == "utterance_end")
                .collect();
            if retained.is_empty() {
                assert!(decoded.is_empty());
                assert!(closed.is_empty());
            } else {
                assert_eq!(decoded.len(), 2, "step and capture-gap finalization only");
                assert_eq!(decoded.last().unwrap(), &retained);
                assert_eq!(closed.len(), 1);
                assert_eq!(closed[0]["reason"], "capture_gap");
                assert_eq!(closed[0]["t1_sec"], retained.len() as f64 / 16_000.0);
            }
            assert_eq!(
                events.last().unwrap()["audio_sec"],
                retained.len() as f64 / 16_000.0
            );
            let boundary = events
                .iter()
                .find(|event| event["detail"]["phase"] == "boundary")
                .unwrap();
            assert_eq!(
                boundary["detail"]["end_sample"],
                (before_frames as u64 + 3).div_ceil(3)
            );
        }
    }

    #[test]
    fn capture_gap_driver_discards_partial_vad_onset_and_uses_exact_new_origin() {
        use crate::capture::{CaptureDiscontinuity, MockStep};

        let config = ListenConfig {
            vad_enabled: true,
            vad: StreamingVadConfig {
                min_speech_ms: 40,
                endpoint_ms: 40,
                pre_pad_ms: 200,
                ..StreamingVadConfig::default()
            },
            ..capture_gap_config()
        };
        let prepared = prepared_capture_fixture(
            16_000,
            vec![
                MockStep::Deliver(vec![0.1; 480]),
                MockStep::Discontinuity(CaptureDiscontinuity {
                    start_frame: 480,
                    end_frame: 1_003,
                }),
                MockStep::Deliver(vec![0.2; 320]),
                MockStep::Deliver(vec![0.2; 320]),
                MockStep::End,
            ],
        );
        let mut events = Vec::new();
        let mut decoded = Vec::new();
        run_prepared_listen_session(
            &config,
            &mut |event| {
                events.push(event);
                Ok(())
            },
            &|| false,
            prepared,
            &mut |pcm, params, check| {
                check()?;
                assert!(pcm.iter().all(|sample| *sample == 0.2));
                assert!(params.initial_prompt.is_none());
                decoded.push(pcm.len());
                Ok(live_decode_output(
                    &[(0.0, pcm.len() as f64 / 16_000.0, "after")],
                    &[],
                ))
            },
        )
        .unwrap();

        assert_eq!(decoded, vec![640]);
        let started: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "speech_started")
            .collect();
        assert_eq!(started.len(), 1);
        assert_eq!(started[0]["t_session_sec"], 1_003.0 / 16_000.0);
        let closed: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "utterance_end")
            .collect();
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0]["t0_sec"], 1_003.0 / 16_000.0);
        assert_eq!(closed[0]["t1_sec"], 1_643.0 / 16_000.0);
    }

    fn assert_capture_gap_cancellation(persist: bool) {
        use crate::capture::{CaptureDiscontinuity, MockStep};
        use std::sync::atomic::{AtomicBool, Ordering};

        let directory = tempfile::tempdir().unwrap();
        let config = ListenConfig {
            persist,
            db_path: directory.path().join("cancel-at-gap.sqlite3"),
            ..capture_gap_config()
        };
        let prepared = prepared_capture_fixture(
            16_000,
            vec![
                MockStep::Deliver(vec![0.1; 1_600]),
                MockStep::Discontinuity(CaptureDiscontinuity {
                    start_frame: 1_600,
                    end_frame: 3_200,
                }),
                MockStep::Deliver(vec![0.2; 1_600]),
                MockStep::End,
            ],
        );
        let cancelled = AtomicBool::new(false);
        let mut events = Vec::new();
        let interrupted = run_prepared_listen_session(
            &config,
            &mut |event| {
                if event["detail"]["phase"] == "boundary" {
                    cancelled.store(true, Ordering::Release);
                }
                events.push(event);
                Ok(())
            },
            &|| cancelled.load(Ordering::Acquire),
            prepared,
            &mut |pcm, _, check| {
                check()?;
                assert!(pcm.iter().all(|sample| *sample == 0.1));
                Ok(live_decode_output(
                    &[(0.0, pcm.len() as f64 / 16_000.0, "retained")],
                    &[],
                ))
            },
        )
        .expect("graceful cancellation at gap");
        assert!(interrupted);
        let closed: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "utterance_end")
            .collect();
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0]["reason"], "capture_gap");
        assert_eq!(closed[0]["text"], "retained");
        assert_eq!(events.last().unwrap()["audio_sec"], 0.1);
        if persist {
            let run_id = events[0]["run_id"].as_str().unwrap();
            let saved = crate::storage::RunStore::open(&config.db_path)
                .unwrap()
                .load_run_details(run_id)
                .unwrap()
                .unwrap();
            assert_eq!(saved.transcript, "retained");
            assert_eq!(saved.segments.len(), 1);
            assert_eq!(saved.segments[0].end_sec, Some(0.1));
            assert!(
                saved
                    .events
                    .iter()
                    .any(|event| event.code == "utterance_end"
                        && event.payload["reason"] == "capture_gap")
            );
        }
    }

    #[test]
    fn capture_gap_cancellation_closes_only_the_retained_prefix() {
        assert_capture_gap_cancellation(false);
    }

    #[test]
    fn capture_gap_cancellation_closes_and_persists_only_the_retained_prefix() {
        assert_capture_gap_cancellation(true);
    }

    struct TerminalCapture {
        fail_stop: bool,
        stop_calls: usize,
    }

    impl crate::capture::CaptureSource for TerminalCapture {
        fn sample_rate(&self) -> u32 {
            16_000
        }

        fn channels(&self) -> u16 {
            1
        }

        fn read(
            &mut self,
            _out: &mut [f32],
            _max_wait: Duration,
        ) -> FwResult<crate::capture::CaptureRead> {
            Ok(crate::capture::CaptureRead {
                frames: 0,
                ended: true,
                overrun_frames_dropped: 0,
                discontinuity: None,
            })
        }

        fn stop(&mut self) -> FwResult<()> {
            self.stop_calls += 1;
            if self.fail_stop {
                Err(FwError::ContractViolation(
                    "test capture process tree survived cleanup".to_owned(),
                ))
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn listen_event_identity_fails_closed_on_missing_or_wrong_identity() {
        for (value, expected_error) in [
            (
                serde_json::json!({"seq": 0, "ts": "2026-08-27T00:00:00Z"}),
                "missing its required string `event` field",
            ),
            (
                serde_json::json!({"event": "listen.warning", "ts": "2026-08-27T00:00:00Z"}),
                "missing its required integer `seq` field",
            ),
            (
                serde_json::json!({"event": "listen.warning", "seq": 9, "ts": "2026-08-27T00:00:00Z"}),
                "has seq 9, expected 0",
            ),
            (
                serde_json::json!({"event": "listen.warning", "seq": 0}),
                "missing its required string `ts` field",
            ),
        ] {
            let error = listen_event_identity(&value, 0).expect_err("invalid identity must fail");
            assert!(
                error.to_string().contains(expected_error),
                "unexpected error for {value}: {error}"
            );
        }
    }

    #[test]
    fn capture_stop_failure_prevents_successful_terminal_event() {
        // Deliberately leave the unique test database in the system temp
        // directory: repository policy forbids automated file deletion.
        let dir = std::env::temp_dir().join(format!(
            "fw_listen_capture_stop_failure_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp directory");
        let db_path = dir.join("capture-stop-failure.sqlite3");
        let mut sink = Some(
            ListenPersistSink::open(
                &db_path,
                "capture-stop-failure",
                "2026-08-27T00:00:00Z",
                "test-input",
                r#"{"kind":"listen-test"}"#,
                false,
            )
            .expect("open listen persistence sink"),
        );
        let mut capture = TerminalCapture {
            fail_stop: true,
            stop_calls: 0,
        };
        let mut emitted = false;
        let mut emit = |_value| {
            emitted = true;
            Ok(())
        };
        let final_stats = robot::listen_session_stats_value(
            "capture-stop-failure",
            0,
            "2026-08-27T00:00:00Z",
            &robot::ListenSessionStats::default(),
            true,
        );

        let error = stop_close_and_emit_final_listen_value(
            &mut capture,
            final_stats,
            &mut 0,
            &mut emit,
            &mut sink,
            &[],
            &|| "2026-08-27T00:00:01Z".to_owned(),
            None,
        )
        .expect_err("capture cleanup failure must prevent successful finalization");

        assert!(matches!(error, FwError::ContractViolation(_)));
        assert_eq!(capture.stop_calls, 1);
        assert!(!emitted, "final stats were emitted after cleanup failed");
        assert!(
            sink.is_some(),
            "persistence sink was consumed and durably closed after cleanup failed"
        );
    }

    #[test]
    fn confirm_and_terminal_events_match_exact_sqlite_payloads() {
        // Deliberately leave the unique test database in the system temp
        // directory: repository policy forbids automated file deletion.
        let dir = std::env::temp_dir().join(format!(
            "fw_listen_event_exactness_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp directory");
        let db_path = dir.join("listen-event-exactness.sqlite3");
        let mut sink = Some(
            ListenPersistSink::open(
                &db_path,
                "listen-event-exactness",
                "2026-08-27T00:00:00Z",
                "test-input",
                r#"{"kind":"listen-test"}"#,
                false,
            )
            .expect("open listen persistence sink"),
        );
        let clock_calls = std::cell::Cell::new(0u32);
        let now_ts = || {
            let call = clock_calls.get() + 1;
            clock_calls.set(call);
            format!("2026-08-27T00:00:{call:02}Z")
        };
        let mut seq = 0;
        let mut stats = ListenSessionStats::default();
        let mut lag_samples = ListenLatencySummary::default();
        let mut pending_since = std::collections::HashMap::from([
            (1, std::time::Instant::now()),
            (2, std::time::Instant::now()),
            (4, std::time::Instant::now()),
        ]);
        let mut warnings = Vec::new();
        let mut emitted = Vec::new();
        {
            let mut emit = |value| {
                let mut bytes = Vec::new();
                serde_json::to_writer(&mut bytes, &value).expect("serialize emitted event");
                emitted.push((value, bytes));
                Ok(())
            };
            // The quality pass can recover speech from an empty fast
            // utterance, but its correction still belongs to a closed one.
            record_and_emit_listen_value(
                robot::utterance_end_value(
                    "listen-event-exactness",
                    seq,
                    "2026-08-27T00:00:00Z",
                    2,
                    UtteranceEndReason::Endpoint,
                    0.0,
                    1.0,
                    "",
                    0,
                ),
                &mut seq,
                &mut emit,
                &mut sink,
                &mut warnings,
            )
            .expect("record closed utterance ownership");
            for event in [
                ConfirmLaneEvent::Verdict(ConfirmVerdict {
                    utterance_id: 1,
                    confirmed: true,
                    correction_id: 0,
                    corrected_segments: Vec::new(),
                    drift_wer: 0.0,
                    drift_confidence_delta: Some(0.0),
                    drift_edit_distance: 0,
                    decode_ms: 10,
                    quality_model_id: "quality-model".to_owned(),
                }),
                ConfirmLaneEvent::Verdict(ConfirmVerdict {
                    utterance_id: 2,
                    confirmed: false,
                    correction_id: 7,
                    corrected_segments: vec![segment("corrected text")],
                    drift_wer: 0.5,
                    drift_confidence_delta: Some(0.25),
                    drift_edit_distance: 2,
                    decode_ms: 11,
                    quality_model_id: "quality-model".to_owned(),
                }),
                ConfirmLaneEvent::Warning {
                    reason: "quality_model_unavailable".to_owned(),
                    detail: serde_json::json!({"detail": "fixture warning"}),
                },
                ConfirmLaneEvent::DroppedOldest {
                    utterance_id: 4,
                    queue_bound: 2,
                },
            ] {
                handle_confirm_event(
                    event,
                    "listen-event-exactness",
                    &mut seq,
                    &now_ts,
                    &mut emit,
                    &mut stats,
                    &mut lag_samples,
                    &mut pending_since,
                    &mut sink,
                    &mut warnings,
                )
                .expect("record and emit one owned event value");
            }
        }

        assert_eq!(clock_calls.get(), 4, "one timestamp call per event");
        assert_eq!(seq, 5);
        assert_eq!(stats.confirmations_emitted, 1);
        assert_eq!(stats.corrections_emitted, 1);
        assert_eq!(
            warnings,
            vec![
                "quality_model_unavailable".to_owned(),
                "confirm_lag".to_owned(),
            ]
        );
        sink.as_mut()
            .expect("sink remains open")
            .flush_utterance("2026-08-27T00:00:05Z")
            .expect("persist exact emitted events");
        let final_stats_value = robot::listen_session_stats_value(
            "listen-event-exactness",
            seq,
            &now_ts(),
            &stats,
            true,
        );
        let mut capture = TerminalCapture {
            fail_stop: false,
            stop_calls: 0,
        };
        {
            let mut emit = |value| {
                let mut bytes = Vec::new();
                serde_json::to_writer(&mut bytes, &value).expect("serialize terminal event");
                emitted.push((value, bytes));
                Ok(())
            };
            stop_close_and_emit_final_listen_value(
                &mut capture,
                final_stats_value,
                &mut seq,
                &mut emit,
                &mut sink,
                &warnings,
                &|| "2026-08-27T00:00:06Z".to_owned(),
                None,
            )
            .expect("persist, close, and emit exact terminal event");
        }
        assert_eq!(capture.stop_calls, 1);
        assert!(sink.is_none(), "terminal event closes the persistence sink");
        assert_eq!(clock_calls.get(), 5, "one timestamp call per event");
        assert_eq!(
            emitted
                .last()
                .and_then(|(value, _)| value["event"].as_str()),
            Some("listen.session_stats")
        );
        assert_eq!(
            emitted
                .last()
                .and_then(|(value, _)| value["final"].as_bool()),
            Some(true)
        );
        let inspection = crate::storage::BlockingConnection::open(db_path.display().to_string())
            .expect("open inspection connection");
        let persisted = inspection
            .query(
                "SELECT seq, ts_rfc3339, code, payload_json FROM events \
                 WHERE run_id = 'listen-event-exactness' ORDER BY seq",
            )
            .expect("query persisted exact events");
        assert_eq!(persisted.len(), emitted.len());
        for (row, (value, emitted_bytes)) in persisted.iter().zip(&emitted) {
            let expected_seq = i64::try_from(value["seq"].as_u64().expect("event seq"))
                .expect("event seq fits SQLite integer");
            assert_eq!(
                row.get(0).and_then(|column| column.as_integer()),
                Some(expected_seq)
            );
            assert_eq!(
                row.get(1).and_then(|column| column.as_text()),
                Some(value["ts"].as_str().expect("event timestamp"))
            );
            assert_eq!(
                row.get(2).and_then(|column| column.as_text()),
                Some(value["event"].as_str().expect("event name"))
            );
            assert_eq!(
                row.get(3)
                    .and_then(|column| column.as_text())
                    .expect("persisted payload")
                    .as_bytes(),
                emitted_bytes,
                "persisted and emitted JSON must be byte-identical"
            );
        }
    }

    struct QualityPersistenceFixture {
        db_path: std::path::PathBuf,
        run_id: String,
        sink: Option<ListenPersistSink>,
        seq: u64,
        emitted: Vec<serde_json::Value>,
        warnings: Vec<String>,
        stats: ListenSessionStats,
    }

    impl QualityPersistenceFixture {
        const TS: &'static str = "2026-12-01T00:00:00Z";

        fn new(run_id: &str) -> Self {
            // Leave the unique database in place, matching the repository's
            // no-automatic-file-deletion policy.
            let dir = std::env::temp_dir().join(format!(
                "fw_{run_id}_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .expect("clock")
                    .as_nanos()
            ));
            std::fs::create_dir_all(&dir).expect("create persistence fixture directory");
            let db_path = dir.join("listen.sqlite3");
            let sink =
                ListenPersistSink::open(&db_path, run_id, Self::TS, "stdin-pcm", "{}", false)
                    .expect("open live persistence");
            Self {
                db_path,
                run_id: run_id.to_owned(),
                sink: Some(sink),
                seq: 0,
                emitted: Vec::new(),
                warnings: Vec::new(),
                stats: ListenSessionStats::default(),
            }
        }

        fn emit(&mut self, value: serde_json::Value) {
            record_and_emit_listen_value(
                value,
                &mut self.seq,
                &mut |value| {
                    self.emitted.push(value);
                    Ok(())
                },
                &mut self.sink,
                &mut self.warnings,
            )
            .expect("record exact live event");
        }

        fn delta(&mut self, utterance: u32, start: f64, end: f64, text: &str) {
            self.emit(robot::transcript_delta_value(
                &self.run_id,
                self.seq,
                Self::TS,
                utterance,
                text,
                start,
                end,
                1,
                Some(0.75),
            ));
        }

        fn end(&mut self, utterance: u32, text: &str, deltas: u64) {
            record_and_emit_listen_value_with_transcript(
                robot::utterance_end_value(
                    &self.run_id,
                    self.seq,
                    Self::TS,
                    utterance,
                    UtteranceEndReason::Endpoint,
                    0.0,
                    100.0,
                    text,
                    deltas,
                ),
                Some(text),
                &mut self.seq,
                &mut |value| {
                    self.emitted.push(value);
                    Ok(())
                },
                &mut self.sink,
                &mut self.warnings,
            )
            .expect("admit a complete utterance close");
            self.flush();
        }

        fn flush(&mut self) {
            self.sink
                .as_mut()
                .unwrap()
                .flush_utterance(Self::TS)
                .expect("flush pending live data");
        }

        fn heartbeat(&mut self) {
            self.emit(robot::listen_session_stats_value(
                &self.run_id,
                self.seq,
                Self::TS,
                &self.stats,
                false,
            ));
        }

        fn correct(
            &mut self,
            utterance_id: u32,
            correction_id: u64,
            segments: Vec<crate::model::TranscriptionSegment>,
        ) {
            handle_confirm_event(
                ConfirmLaneEvent::Verdict(ConfirmVerdict {
                    utterance_id,
                    confirmed: false,
                    correction_id,
                    corrected_segments: segments,
                    drift_wer: 1.0,
                    drift_confidence_delta: Some(0.1),
                    drift_edit_distance: 10,
                    decode_ms: 1,
                    quality_model_id: "fixture-quality".to_owned(),
                }),
                &self.run_id,
                &mut self.seq,
                &|| Self::TS.to_owned(),
                &mut |value| {
                    self.emitted.push(value);
                    Ok(())
                },
                &mut self.stats,
                &mut ListenLatencySummary::default(),
                &mut std::collections::HashMap::new(),
                &mut self.sink,
                &mut self.warnings,
            )
            .expect("quality verdict remains observable");
        }

        fn assert_history(
            &self,
            transcript: &str,
            segments: &[crate::model::TranscriptionSegment],
        ) -> crate::model::StoredRunDetails {
            let store = crate::storage::RunStore::open(&self.db_path).expect("reopen history");
            let single = store.load_run_details(&self.run_id).unwrap().unwrap();
            assert_eq!(single.transcript, transcript);
            assert_eq!(single.segments.as_slice(), segments);
            let mut other_views = store
                .load_run_details_batch(&[self.run_id.clone(), self.run_id.clone()])
                .unwrap();
            other_views.push(store.load_latest_run_details().unwrap().unwrap());
            other_views.extend(store.load_recent_run_details(10).unwrap());
            for view in other_views {
                assert_eq!(view.transcript, transcript);
                assert_eq!(view.segments.as_slice(), segments);
            }
            single
        }

        fn assert_exact_events(&self) {
            let store = crate::storage::RunStore::open(&self.db_path).expect("reopen events");
            let rows = store
                .connection()
                .query_with_params(
                    "SELECT payload_json FROM events WHERE run_id = ?1 ORDER BY seq",
                    &[fsqlite_types::value::SqliteValue::Text(
                        self.run_id.clone().into(),
                    )],
                )
                .unwrap();
            assert_eq!(rows.len(), self.emitted.len());
            for (row, emitted) in rows.iter().zip(&self.emitted) {
                assert_eq!(
                    row.get(0).and_then(|value| value.as_text()).unwrap(),
                    emitted.to_string(),
                    "audit events must remain byte-identical through materialization"
                );
            }
        }

        fn close(&mut self) {
            let final_stats = robot::listen_session_stats_value(
                &self.run_id,
                self.seq,
                Self::TS,
                &self.stats,
                true,
            );
            let mut capture = TerminalCapture {
                fail_stop: false,
                stop_calls: 0,
            };
            stop_close_and_emit_final_listen_value(
                &mut capture,
                final_stats,
                &mut self.seq,
                &mut |value| {
                    self.emitted.push(value);
                    Ok(())
                },
                &mut self.sink,
                &self.warnings,
                &|| Self::TS.to_owned(),
                Some("en"),
            )
            .expect("close corrected history");
            assert!(self.sink.is_none());
            assert_eq!(capture.stop_calls, 1);
        }
    }

    fn quality_history_segment(
        start: Option<f64>,
        end: Option<f64>,
        text: &str,
        speaker: Option<&str>,
        confidence: Option<f64>,
    ) -> crate::model::TranscriptionSegment {
        crate::model::TranscriptionSegment {
            start_sec: start,
            end_sec: end,
            text: text.to_owned(),
            speaker: speaker.map(str::to_owned),
            confidence,
        }
    }

    #[test]
    fn failed_live_decode_recovers_open_deltas_without_success_marker() {
        let mut fixture = QualityPersistenceFixture::new("failed-live-decode");
        fixture.delta(1, 0.0, 0.5, "recover");
        fixture.delta(1, 0.5, 1.0, " these words");
        let original_events = fixture.emitted.clone();
        let mut capture = TerminalCapture {
            fail_stop: false,
            stop_calls: 0,
        };
        let error = finish_listen_session_outcome(
            Err(FwError::ContractViolation(
                "injected decoder failure".to_owned(),
            )),
            &mut capture,
            &fixture.run_id,
            &mut fixture.seq,
            &mut |_| panic!("the CLI owns terminal error emission"),
            &mut fixture.sink,
            QualityPersistenceFixture::TS,
        )
        .unwrap_err();
        assert!(
            matches!(error, FwError::ContractViolation(ref message) if message == "injected decoder failure")
        );
        assert_eq!(capture.stop_calls, 1);
        let details = fixture.assert_history(
            "",
            &[
                quality_history_segment(Some(0.0), Some(0.5), "recover", None, Some(0.75)),
                quality_history_segment(Some(0.5), Some(1.0), " these words", None, Some(0.75)),
            ],
        );
        assert_eq!(details.events.len(), 3);
        for (event, original) in details.events.iter().zip(&original_events) {
            assert_eq!(&event.payload, original);
        }
        let terminal = &details.events[2];
        assert_eq!(terminal.code, "run_error");
        assert_eq!(terminal.payload["code"], "FW-CONTRACT-VIOLATION");
        assert_eq!(terminal.payload["seq"], 2);
        assert!(
            details
                .events
                .iter()
                .all(|event| event.payload["final"] != true)
        );
        let store = crate::storage::RunStore::open(&fixture.db_path).unwrap();
        let replay: serde_json::Value =
            serde_json::from_str(&store.stored_replay_json(&fixture.run_id).unwrap().unwrap())
                .unwrap();
        assert!(replay["pcm_sha256"].is_null());
        assert!(fixture.sink.as_ref().unwrap().pending_events.is_empty());
        assert_eq!(fixture.seq, 3);
    }

    #[test]
    fn failed_live_emitter_preserves_admitted_event_and_error_sequence() {
        let mut fixture = QualityPersistenceFixture::new("failed-live-emitter");
        fixture.delta(1, 0.0, 0.5, "durable");
        let last_delta = robot::transcript_delta_value(
            &fixture.run_id,
            fixture.seq,
            QualityPersistenceFixture::TS,
            1,
            " despite broken pipe",
            0.5,
            1.0,
            3,
            Some(0.9),
        );
        let output = record_and_emit_listen_value(
            last_delta.clone(),
            &mut fixture.seq,
            &mut |_| {
                Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "consumer exited").into())
            },
            &mut fixture.sink,
            &mut fixture.warnings,
        );
        assert_eq!(fixture.seq, 2, "admitted delta retains its own sequence");
        let mut capture = TerminalCapture {
            fail_stop: false,
            stop_calls: 0,
        };
        let error = finish_listen_session_outcome(
            output.map(|()| false),
            &mut capture,
            &fixture.run_id,
            &mut fixture.seq,
            &mut |_| panic!("recovery must not require a working output pipe"),
            &mut fixture.sink,
            QualityPersistenceFixture::TS,
        )
        .unwrap_err();
        assert!(
            matches!(error, FwError::Io(ref error) if error.kind() == std::io::ErrorKind::BrokenPipe)
        );
        let details = fixture.assert_history(
            "",
            &[
                quality_history_segment(Some(0.0), Some(0.5), "durable", None, Some(0.75)),
                quality_history_segment(
                    Some(0.5),
                    Some(1.0),
                    " despite broken pipe",
                    None,
                    Some(0.9),
                ),
            ],
        );
        assert_eq!(details.events.len(), 3);
        assert_eq!(details.events[1].payload, last_delta);
        assert_eq!(details.events[2].code, "run_error");
        assert_eq!(details.events[2].payload["seq"], 2);
        assert_eq!(details.events[2].payload["code"], "FW-IO");
    }

    #[test]
    fn failed_live_close_keeps_exact_prefix_and_emits_no_success() {
        let mut fixture = QualityPersistenceFixture::new("failed-live-close");
        fixture.delta(1, 0.0, 1.0, "keep the final words");
        let before = fixture.sink.as_ref().unwrap().pending_events[0]
            .payload_json
            .clone();
        let before_bytes = fixture.sink.as_ref().unwrap().pending_bytes;
        fixture
            .sink
            .as_ref()
            .unwrap()
            .store
            .connection()
            .execute(
                "CREATE TRIGGER fail_terminal_summary BEFORE UPDATE OF result_json ON runs \
             WHEN NEW.id = 'failed-live-close' \
             BEGIN SELECT RAISE(ABORT, 'injected terminal summary failure'); END;",
            )
            .unwrap();
        let mut capture = TerminalCapture {
            fail_stop: false,
            stop_calls: 0,
        };
        let final_stats = robot::listen_session_stats_value(
            &fixture.run_id,
            fixture.seq,
            QualityPersistenceFixture::TS,
            &fixture.stats,
            true,
        );
        let close = stop_close_and_emit_final_listen_value(
            &mut capture,
            final_stats,
            &mut fixture.seq,
            &mut |_| panic!("failed close must not emit success"),
            &mut fixture.sink,
            &fixture.warnings,
            &|| QualityPersistenceFixture::TS.to_owned(),
            Some("en"),
        );
        assert!(close.is_err());
        let retained = fixture.sink.as_ref().unwrap();
        assert_eq!(retained.pending_events.len(), 1);
        assert_eq!(retained.pending_events[0].payload_json, before);
        assert_eq!(retained.pending_segments.len(), 1);
        assert_eq!(retained.pending_bytes, before_bytes);
        assert_eq!(fixture.seq, 1);
        let error = finish_listen_session_outcome(
            close.map(|()| false),
            &mut capture,
            &fixture.run_id,
            &mut fixture.seq,
            &mut |_| panic!("error recovery must not emit success"),
            &mut fixture.sink,
            QualityPersistenceFixture::TS,
        )
        .unwrap_err();
        assert!(
            matches!(error, FwError::Storage(ref message) if message.contains("injected terminal summary failure"))
        );
        let details = fixture.assert_history(
            "",
            &[quality_history_segment(
                Some(0.0),
                Some(1.0),
                "keep the final words",
                None,
                Some(0.75),
            )],
        );
        assert_eq!(details.events.len(), 2);
        assert_eq!(details.events[0].payload.to_string(), before);
        assert_eq!(details.events[1].code, "run_error");
        assert!(
            details
                .events
                .iter()
                .all(|event| event.payload["final"] != true)
        );
    }

    #[test]
    fn failed_live_final_delivery_keeps_completed_capture_and_records_delivery_error() {
        let mut fixture = QualityPersistenceFixture::new("failed-live-final-delivery");
        fixture.delta(1, 0.0, 1.0, "completed capture");
        fixture.end(1, "completed capture", 1);
        fixture.sink.as_mut().unwrap().feed_pcm(&[0.25, -0.75]);
        let final_seq = fixture.seq;
        let final_stats = robot::listen_session_stats_value(
            &fixture.run_id,
            fixture.seq,
            QualityPersistenceFixture::TS,
            &fixture.stats,
            true,
        );
        let mut capture = TerminalCapture {
            fail_stop: false,
            stop_calls: 0,
        };
        let close = stop_close_and_emit_final_listen_value(
            &mut capture,
            final_stats.clone(),
            &mut fixture.seq,
            &mut |_| {
                Err(
                    std::io::Error::new(std::io::ErrorKind::BrokenPipe, "final delivery failed")
                        .into(),
                )
            },
            &mut fixture.sink,
            &fixture.warnings,
            &|| QualityPersistenceFixture::TS.to_owned(),
            Some("en"),
        );
        assert_eq!(fixture.seq, final_seq + 1);
        assert!(fixture.sink.is_some());
        let error = finish_listen_session_outcome(
            close.map(|()| false),
            &mut capture,
            &fixture.run_id,
            &mut fixture.seq,
            &mut |_| panic!("recovery must not depend on the broken output pipe"),
            &mut fixture.sink,
            QualityPersistenceFixture::TS,
        )
        .unwrap_err();
        assert!(
            matches!(error, FwError::Io(ref error) if error.kind() == std::io::ErrorKind::BrokenPipe)
        );
        assert_eq!(capture.stop_calls, 2, "capture stop is idempotent");
        let details = fixture.assert_history(
            "completed capture",
            &[quality_history_segment(
                Some(0.0),
                Some(1.0),
                "completed capture",
                None,
                Some(0.75),
            )],
        );
        // The capture completed and was committed before delivery failed.
        // Keep that evidence and its valid PCM hash, then append the failure
        // as the final event instead of rewriting the successful transaction.
        assert_eq!(details.events[final_seq as usize].payload, final_stats);
        let terminal = details.events.last().unwrap();
        assert_eq!(terminal.code, "run_error");
        assert_eq!(terminal.seq, final_seq + 1);
        assert_eq!(terminal.payload["code"], "FW-IO");
        let store = crate::storage::RunStore::open(&fixture.db_path).unwrap();
        let replay: serde_json::Value =
            serde_json::from_str(&store.stored_replay_json(&fixture.run_id).unwrap().unwrap())
                .unwrap();
        use sha2::Digest as _;
        let bytes: Vec<u8> = [0.25_f32, -0.75_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(
            replay["pcm_sha256"],
            format!("{:x}", sha2::Sha256::digest(bytes))
        );
    }

    #[test]
    fn failed_live_recovery_reports_storage_failure_and_preserves_typed_cancellation() {
        let mut fixture = QualityPersistenceFixture::new("failed-live-recovery");
        fixture.delta(1, 0.0, 1.0, "pending words");
        fixture
            .sink
            .as_ref()
            .unwrap()
            .store
            .connection()
            .execute(
                "CREATE TRIGGER fail_recovery_segment BEFORE INSERT ON segments \
             WHEN NEW.run_id = 'failed-live-recovery' \
             BEGIN SELECT RAISE(ABORT, 'injected recovery write failure'); END;",
            )
            .unwrap();
        let mut capture = TerminalCapture {
            fail_stop: true,
            stop_calls: 0,
        };
        let mut emitted = Vec::new();
        let error = finish_listen_session_outcome(
            Err(FwError::Cancelled(
                "cancelled while publishing speaker coverage".to_owned(),
            )),
            &mut capture,
            &fixture.run_id,
            &mut fixture.seq,
            &mut |value| {
                emitted.push(value);
                Ok(())
            },
            &mut fixture.sink,
            QualityPersistenceFixture::TS,
        )
        .unwrap_err();
        assert!(
            matches!(error, FwError::Cancelled(ref message) if message == "cancelled while publishing speaker coverage")
        );
        assert_eq!(capture.stop_calls, 1);
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0]["reason"], "persist_recovery_failed");
        assert_eq!(emitted[0]["detail"]["original_code"], "FW-CANCELLED");
        assert!(
            emitted[0]["detail"]["detail"]
                .as_str()
                .unwrap()
                .contains("injected recovery write failure")
        );
        let retained = fixture.sink.as_mut().unwrap();
        assert_eq!(retained.pending_events.len(), 1);
        assert_eq!(retained.pending_segments.len(), 1);
        retained
            .store
            .connection()
            .execute("DROP TRIGGER fail_recovery_segment;")
            .unwrap();
        retained
            .flush_utterance(QualityPersistenceFixture::TS)
            .unwrap();
        fixture.assert_history(
            "",
            &[quality_history_segment(
                Some(0.0),
                Some(1.0),
                "pending words",
                None,
                Some(0.75),
            )],
        );
    }

    #[test]
    fn failed_live_boundary_leaves_clean_and_interrupted_success_unchanged() {
        for cancelled in [false, true] {
            let mut capture = TerminalCapture {
                fail_stop: true,
                stop_calls: 0,
            };
            let mut seq = 5;
            assert_eq!(
                finish_listen_session_outcome(
                    Ok(cancelled),
                    &mut capture,
                    "already-closed",
                    &mut seq,
                    &mut |_| panic!("successful path was already finalized"),
                    &mut None,
                    QualityPersistenceFixture::TS,
                )
                .unwrap(),
                cancelled,
            );
            assert_eq!(capture.stop_calls, 0);
            assert_eq!(seq, 5);
        }
    }

    #[test]
    fn periodic_live_flush_persists_silence_without_an_utterance_or_new_event() {
        let mut fixture = QualityPersistenceFixture::new("silent-periodic-flush");
        fixture.heartbeat();
        assert_eq!(fixture.sink.as_ref().unwrap().pending_events.len(), 1);
        fixture.sink.as_mut().unwrap().last_flush_attempt = Instant::now()
            .checked_sub(LISTEN_PERSIST_FLUSH_INTERVAL)
            .unwrap();
        // This is the driver's independent timer path, with neither an
        // utterance endpoint nor another stats heartbeat to trigger it.
        flush_listen_events_if_due(
            &fixture.run_id,
            "2026-12-01T00:00:05Z",
            &mut fixture.seq,
            &mut |value| {
                fixture.emitted.push(value);
                Ok(())
            },
            &mut fixture.sink,
            &mut fixture.warnings,
        )
        .unwrap();
        assert_eq!(fixture.emitted.len(), 1);
        assert!(fixture.sink.as_ref().unwrap().pending_events.is_empty());
        assert_eq!(fixture.sink.as_ref().unwrap().pending_bytes, 0);
        fixture.assert_exact_events();
        let store = crate::storage::RunStore::open(&fixture.db_path).unwrap();
        let details = store.load_run_details(&fixture.run_id).unwrap().unwrap();
        assert!(details.transcript.is_empty());
        assert!(details.segments.is_empty());
        assert_eq!(details.finished_at_rfc3339, "2026-12-01T00:00:05Z");
    }

    #[test]
    fn size_flush_then_quality_correction_preserves_an_open_utterance_exactly_once() {
        let mut fixture = QualityPersistenceFixture::new("size-flush-open-utterance");
        fixture.delta(1, 0.0, 1.0, "old words");
        fixture.end(1, "old words", 1);
        fixture.delta(2, 1.0, 1.5, "pending");
        // A delta owns both a segment and an event. The remaining heartbeat
        // rows reach the exact automatic flush threshold during open speech.
        for _ in 2..LISTEN_PERSIST_FLUSH_ROWS {
            fixture.heartbeat();
        }
        let sink = fixture.sink.as_ref().unwrap();
        assert!(sink.pending_events.is_empty());
        assert!(sink.pending_segments.is_empty());
        assert!(sink.pending_transcript.is_empty());
        let pending = quality_history_segment(Some(1.0), Some(1.5), "pending", None, Some(0.75));
        fixture.assert_history(
            "old words",
            &[
                quality_history_segment(Some(0.0), Some(1.0), "old words", None, Some(0.75)),
                pending.clone(),
            ],
        );
        fixture.assert_exact_events();

        let corrected =
            quality_history_segment(Some(0.0), Some(1.0), "corrected", None, Some(0.95));
        fixture.correct(1, 1, vec![corrected.clone()]);
        fixture.assert_history("corrected", &[corrected.clone(), pending.clone()]);
        fixture.delta(2, 1.5, 2.0, " tail");
        fixture.end(2, "pending tail", 2);
        let expected = [
            corrected,
            pending,
            quality_history_segment(Some(1.5), Some(2.0), " tail", None, Some(0.75)),
        ];
        fixture.assert_history("corrected pending tail", &expected);
        fixture.close();
        fixture.assert_history("corrected pending tail", &expected);
        fixture.assert_exact_events();
    }

    #[test]
    fn automatic_live_flush_retains_failed_exact_batch_then_recovers() {
        let mut fixture = QualityPersistenceFixture::new("automatic-flush-retry");
        fixture
            .sink
            .as_ref()
            .unwrap()
            .store
            .connection()
            .execute(
                "CREATE TRIGGER fail_automatic_live_flush BEFORE INSERT ON events \
             WHEN NEW.run_id = 'automatic-flush-retry' AND NEW.seq = 1 \
             BEGIN SELECT RAISE(ABORT, 'injected automatic flush failure'); END;",
            )
            .unwrap();
        for _ in 0..LISTEN_PERSIST_FLUSH_ROWS {
            fixture.heartbeat();
        }
        assert_eq!(fixture.warnings, ["persist_degraded"]);
        assert_eq!(fixture.emitted.len(), LISTEN_PERSIST_FLUSH_ROWS + 1);
        let sink = fixture.sink.as_ref().unwrap();
        assert_eq!(sink.pending_events.len(), fixture.emitted.len());
        assert!(sink.last_flush_failed);
        assert!(
            !sink.flush_due(Instant::now()),
            "failed size flushes must back off"
        );
        for (pending, emitted) in sink.pending_events.iter().zip(&fixture.emitted) {
            assert_eq!(pending.payload_json, emitted.to_string());
        }
        let store = crate::storage::RunStore::open(&fixture.db_path).unwrap();
        assert!(
            store
                .load_run_details(&fixture.run_id)
                .unwrap()
                .unwrap()
                .events
                .is_empty()
        );
        sink.store
            .connection()
            .execute("DROP TRIGGER fail_automatic_live_flush;")
            .unwrap();
        fixture.sink.as_mut().unwrap().last_flush_attempt = Instant::now()
            .checked_sub(LISTEN_PERSIST_FLUSH_INTERVAL)
            .unwrap();
        flush_listen_events_if_due(
            &fixture.run_id,
            QualityPersistenceFixture::TS,
            &mut fixture.seq,
            &mut |value| {
                fixture.emitted.push(value);
                Ok(())
            },
            &mut fixture.sink,
            &mut fixture.warnings,
        )
        .unwrap();
        assert!(fixture.sink.as_ref().unwrap().pending_events.is_empty());
        assert_eq!(fixture.sink.as_ref().unwrap().pending_bytes, 0);
        fixture.assert_exact_events();
        fixture.flush();
        fixture.assert_exact_events();
    }

    #[test]
    fn persistent_write_failure_stops_before_pending_prefix_overflow() {
        let mut fixture = QualityPersistenceFixture::new("bounded-persist-failure");
        fixture
            .sink
            .as_ref()
            .unwrap()
            .store
            .connection()
            .execute(
                "CREATE TRIGGER fail_bounded_live_flush BEFORE INSERT ON events \
             WHEN NEW.run_id = 'bounded-persist-failure' \
             BEGIN SELECT RAISE(ABORT, 'injected permanent write failure'); END;",
            )
            .unwrap();
        let mut failure = None;
        for _ in 0..=LISTEN_PERSIST_MAX_PENDING_ROWS {
            let result = record_and_emit_listen_value(
                robot::listen_session_stats_value(
                    &fixture.run_id,
                    fixture.seq,
                    QualityPersistenceFixture::TS,
                    &fixture.stats,
                    false,
                ),
                &mut fixture.seq,
                &mut |value| {
                    fixture.emitted.push(value);
                    Ok(())
                },
                &mut fixture.sink,
                &mut fixture.warnings,
            );
            if let Err(error) = result {
                failure = Some(error);
                break;
            }
        }
        let error = failure.expect("an indefinite write outage must stop at the buffer bound");
        assert!(matches!(&error, FwError::Storage(_)));
        assert!(
            error
                .to_string()
                .contains("stopped before admitting more data")
        );
        let sink = fixture.sink.as_ref().unwrap();
        assert_eq!(sink.pending_rows(), LISTEN_PERSIST_MAX_PENDING_ROWS);
        assert!(sink.pending_bytes <= LISTEN_PERSIST_MAX_PENDING_BYTES);
        assert_eq!(sink.pending_events.len(), fixture.emitted.len());
        assert_eq!(fixture.seq, fixture.emitted.len() as u64);
        for (pending, emitted) in sink.pending_events.iter().zip(&fixture.emitted) {
            assert_eq!(pending.payload_json, emitted.to_string());
            assert_ne!(
                emitted["final"], true,
                "failed sessions cannot publish success"
            );
        }
        // Admission did not drop or mutate the retained batch. If storage
        // returns before teardown, exactly that prefix can still be retried.
        sink.store
            .connection()
            .execute("DROP TRIGGER fail_bounded_live_flush;")
            .unwrap();
        fixture.flush();
        fixture.assert_exact_events();
    }

    #[test]
    fn oversized_live_delta_rejects_both_segment_and_event_before_emission() {
        let mut fixture = QualityPersistenceFixture::new("oversized-live-delta");
        let error = record_and_emit_listen_value(
            robot::transcript_delta_value(
                &fixture.run_id,
                fixture.seq,
                QualityPersistenceFixture::TS,
                1,
                &"x".repeat(LISTEN_PERSIST_MAX_PENDING_BYTES),
                0.0,
                1.0,
                1,
                None,
            ),
            &mut fixture.seq,
            &mut |value| {
                fixture.emitted.push(value);
                Ok(())
            },
            &mut fixture.sink,
            &mut fixture.warnings,
        )
        .expect_err("oversized input must fail before admitting half a delta/event pair");
        assert!(matches!(error, FwError::Storage(_)));
        let sink = fixture.sink.as_ref().unwrap();
        assert!(sink.pending_events.is_empty());
        assert!(sink.pending_segments.is_empty());
        assert_eq!(sink.pending_bytes, 0);
        assert_eq!(sink.next_segment_idx, 0);
        assert_eq!(fixture.seq, 0);
        assert!(fixture.emitted.is_empty());
    }

    #[test]
    fn capacity_recovery_keeps_full_utterance_text_with_its_end_event() {
        let mut fixture = QualityPersistenceFixture::new("atomic-capacity-close");
        let text = "word ".repeat(80_000);
        fixture.delta(1, 0.0, 1.0, &text);
        // This large delta is durable, while its still-open utterance is
        // absent from the transcript until its complete close is committed.
        assert!(fixture.sink.as_ref().unwrap().pending_events.is_empty());
        fixture
            .sink
            .as_ref()
            .unwrap()
            .store
            .connection()
            .execute(
                "CREATE TRIGGER fail_capacity_close BEFORE INSERT ON events \
             WHEN NEW.run_id = 'atomic-capacity-close' AND NEW.seq > 0 \
             BEGIN SELECT RAISE(ABORT, 'injected close backlog'); END;",
            )
            .unwrap();
        fixture.emit(robot::listen_warning_value(
            &fixture.run_id,
            fixture.seq,
            QualityPersistenceFixture::TS,
            "fixture_backlog",
            serde_json::json!({"detail": "x".repeat(15 * LISTEN_PERSIST_MAX_PENDING_BYTES / 16)}),
        ));
        assert!(fixture.sink.as_ref().unwrap().last_flush_failed);
        fixture
            .sink
            .as_ref()
            .unwrap()
            .store
            .connection()
            .execute("DROP TRIGGER fail_capacity_close;")
            .unwrap();
        let previously_emitted = fixture.emitted.len();
        record_and_emit_listen_value_with_transcript(
            robot::utterance_end_value(
                &fixture.run_id,
                fixture.seq,
                QualityPersistenceFixture::TS,
                1,
                UtteranceEndReason::Endpoint,
                0.0,
                1.0,
                &text,
                1,
            ),
            Some(&text),
            &mut fixture.seq,
            &mut |value| {
                fixture.emitted.push(value);
                Ok(())
            },
            &mut fixture.sink,
            &mut fixture.warnings,
        )
        .unwrap();
        let sink = fixture.sink.as_ref().unwrap();
        assert_eq!(
            sink.pending_events.len(),
            1,
            "only the earlier prefix should make room"
        );
        assert_eq!(sink.pending_events[0].code, "utterance_end");
        assert_eq!(sink.pending_transcript, text);
        let store = crate::storage::RunStore::open(&fixture.db_path).unwrap();
        let before_close = store.load_run_details(&fixture.run_id).unwrap().unwrap();
        assert_eq!(before_close.events.len(), previously_emitted);
        assert!(before_close.transcript.is_empty());
        assert!(
            before_close
                .events
                .iter()
                .all(|event| event.code != "utterance_end")
        );

        fixture.flush();
        fixture.assert_history(
            &text,
            &[quality_history_segment(
                Some(0.0),
                Some(1.0),
                &text,
                None,
                Some(0.75),
            )],
        );
        fixture.assert_exact_events();
        fixture.flush();
        fixture.assert_exact_events();
    }

    #[test]
    fn live_heartbeats_flush_idle_events_and_open_deltas_without_duplicate_text() {
        let mut fixture = QualityPersistenceFixture::new("heartbeat-durability");
        // A quiet microphone has no utterance boundary to flush its heartbeats.
        for _ in 0..12 {
            fixture.emit(robot::listen_session_stats_value(
                &fixture.run_id,
                fixture.seq,
                QualityPersistenceFixture::TS,
                &fixture.stats,
                false,
            ));
            fixture.flush();
            assert!(fixture.sink.as_ref().unwrap().pending_events.is_empty());
        }
        fixture.assert_exact_events();

        fixture.delta(1, 0.0, 1.0, "hello");
        fixture.emit(robot::listen_session_stats_value(
            &fixture.run_id,
            fixture.seq,
            QualityPersistenceFixture::TS,
            &fixture.stats,
            false,
        ));
        fixture.flush();
        assert!(fixture.sink.as_ref().unwrap().pending_segments.is_empty());
        assert!(fixture.sink.as_ref().unwrap().pending_transcript.is_empty());

        // The heartbeat stores open deltas, but the utterance end remains the
        // sole owner of the aggregate text append.
        fixture.delta(1, 1.0, 2.0, " world");
        fixture.end(1, "hello world", 2);
        let expected = vec![
            quality_history_segment(Some(0.0), Some(1.0), "hello", None, Some(0.75)),
            quality_history_segment(Some(1.0), Some(2.0), " world", None, Some(0.75)),
        ];
        fixture.assert_history("hello world", &expected);
        fixture.close();
        fixture.assert_history("hello world", &expected);
        fixture.assert_exact_events();
    }

    #[test]
    fn live_persistence_releases_durable_text_after_each_flush() {
        let mut fixture = QualityPersistenceFixture::new("bounded-durable-transcript");
        let text = "synthetic-word ".repeat(128);
        let mut transcript = String::new();
        let mut expected = Vec::new();
        for utterance in 1..=12 {
            let start = f64::from(utterance);
            fixture.delta(utterance, start, start + 0.5, &text);
            fixture.end(utterance, &text, 1);
            if !transcript.is_empty() {
                transcript.push(' ');
            }
            transcript.push_str(&text);
            expected.push(quality_history_segment(
                Some(start),
                Some(start + 0.5),
                &text,
                None,
                Some(0.75),
            ));
            let sink = fixture.sink.as_ref().unwrap();
            assert!(
                sink.pending_transcript.is_empty(),
                "committed text must no longer be retained by the sink"
            );
            assert!(
                sink.pending_transcript.capacity() <= text.len() * 2,
                "buffer capacity must track one pending utterance, not session history"
            );
            assert!(sink.pending_segments.is_empty());
            assert!(sink.pending_events.is_empty());
        }
        fixture.assert_history(&transcript, &expected);
        fixture.flush(); // A drained flush must not append a duplicate suffix.
        fixture.assert_history(&transcript, &expected);
        fixture.close();
        fixture.assert_history(&transcript, &expected);
        fixture.assert_exact_events();
    }

    #[test]
    fn live_pending_text_append_rolls_back_retries_and_closes_exactly_once() {
        let mut fixture = QualityPersistenceFixture::new("pending-transcript-retry");
        fixture.delta(1, 0.0, 1.0, "durable prefix");
        fixture.end(1, "durable prefix", 1);
        let mut expected = vec![quality_history_segment(
            Some(0.0),
            Some(1.0),
            "durable prefix",
            None,
            Some(0.75),
        )];
        fixture
            .sink
            .as_ref()
            .unwrap()
            .store
            .connection()
            .execute(
                "CREATE TRIGGER fail_live_transcript_append BEFORE UPDATE ON runs \
                 WHEN NEW.id = 'pending-transcript-retry' \
                 BEGIN SELECT RAISE(ABORT, 'injected transcript append failure'); END;",
            )
            .unwrap();

        fixture.delta(2, 1.0, 2.0, "retry suffix");
        fixture.emit(robot::utterance_end_value(
            &fixture.run_id,
            fixture.seq,
            QualityPersistenceFixture::TS,
            2,
            UtteranceEndReason::Endpoint,
            1.0,
            2.0,
            "retry suffix",
            1,
        ));
        let sink = fixture.sink.as_mut().unwrap();
        sink.append_transcript("retry suffix").unwrap();
        sink.flush_utterance(QualityPersistenceFixture::TS)
            .expect_err("failure after segment/event inserts must roll back the entire append");
        assert_eq!(sink.pending_transcript, "retry suffix");
        assert_eq!(sink.pending_segments.len(), 1);
        assert_eq!(sink.pending_events.len(), 2);
        fixture.assert_history("durable prefix", &expected);
        fixture
            .sink
            .as_ref()
            .unwrap()
            .store
            .connection()
            .execute("DROP TRIGGER fail_live_transcript_append;")
            .unwrap();
        fixture.flush();
        expected.push(quality_history_segment(
            Some(1.0),
            Some(2.0),
            "retry suffix",
            None,
            Some(0.75),
        ));
        fixture.assert_history("durable prefix retry suffix", &expected);
        assert!(fixture.sink.as_ref().unwrap().pending_transcript.is_empty());

        // Leave the last suffix unflushed. The terminal transaction must join
        // it to SQLite's authoritative prefix in both persisted summaries.
        fixture.delta(3, 2.0, 3.0, "terminal suffix");
        fixture.emit(robot::utterance_end_value(
            &fixture.run_id,
            fixture.seq,
            QualityPersistenceFixture::TS,
            3,
            UtteranceEndReason::SessionEnd,
            2.0,
            3.0,
            "terminal suffix",
            1,
        ));
        fixture
            .sink
            .as_mut()
            .unwrap()
            .append_transcript("terminal suffix")
            .unwrap();
        expected.push(quality_history_segment(
            Some(2.0),
            Some(3.0),
            "terminal suffix",
            None,
            Some(0.75),
        ));
        fixture.close();
        let transcript = "durable prefix retry suffix terminal suffix";
        fixture.assert_history(transcript, &expected);
        fixture.assert_exact_events();
        let store = crate::storage::RunStore::open(&fixture.db_path).unwrap();
        let rows = store
            .connection()
            .query("SELECT transcript, result_json FROM runs WHERE id = 'pending-transcript-retry'")
            .unwrap();
        assert_eq!(
            rows[0].get(0).and_then(|value| value.as_text()),
            Some(transcript)
        );
        let summary: serde_json::Value =
            serde_json::from_str(rows[0].get(1).and_then(|value| value.as_text()).unwrap())
                .unwrap();
        assert_eq!(summary["transcript"], transcript);
    }

    #[test]
    fn quality_corrections_replace_saved_utterances_without_losing_pending_deltas() {
        let mut fixture = QualityPersistenceFixture::new("quality-out-of-order");
        fixture.delta(1, 1.0, 1.5, "first");
        fixture.delta(1, 1.5, 2.0, " phrase");
        fixture.end(1, "first phrase", 2);
        fixture.delta(2, 10.0, 10.5, "second");
        fixture.delta(2, 10.5, 11.0, " typo");
        fixture.end(2, "second typo", 2);
        fixture.delta(3, 20.0, 20.5, "pending");

        let coverage = crate::listen_diarization::ListenDiarizationCoverage {
            revision: 1,
            start_sample: 0,
            end_sample: 16_000,
            turns: vec![
                crate::listen_diarization::ListenDiarizationTurn {
                    start_sample: 1_600,
                    end_sample: 8_000,
                    speaker: 0,
                },
                crate::listen_diarization::ListenDiarizationTurn {
                    start_sample: 6_400,
                    end_sample: 12_000,
                    speaker: 1,
                },
            ],
        };
        fixture.emit(robot::listen_diarization_update_value(
            &fixture.run_id,
            fixture.seq,
            QualityPersistenceFixture::TS,
            &coverage,
        ));

        let second = vec![
            quality_history_segment(
                Some(10.0),
                Some(10.5),
                "  quality ",
                Some("SPEAKER_01"),
                Some(0.91),
            ),
            quality_history_segment(None, None, " \t", None, None),
            quality_history_segment(
                Some(10.5),
                Some(11.0),
                " second  ",
                Some("SPEAKER_01"),
                Some(0.88),
            ),
        ];
        // Later verdict first, with MORE segments than the fast utterance.
        fixture.correct(2, 1, second.clone());
        let mut expected = vec![
            quality_history_segment(Some(1.0), Some(1.5), "first", None, Some(0.75)),
            quality_history_segment(Some(1.5), Some(2.0), " phrase", None, Some(0.75)),
        ];
        expected.extend(second.clone());
        expected.push(quality_history_segment(
            Some(20.0),
            Some(20.5),
            "pending",
            None,
            Some(0.75),
        ));
        fixture.assert_history("first phrase quality second", &expected);
        fixture.assert_exact_events();
        assert_eq!(fixture.sink.as_ref().unwrap().next_segment_idx, 6);

        // Earlier verdict second, with FEWER segments; later utterances and
        // the independent speaker timeline retain their data and order.
        let first =
            quality_history_segment(Some(1.0), Some(2.0), " fixed first ", None, Some(0.98));
        fixture.correct(1, 2, vec![first.clone()]);
        expected = vec![first];
        expected.extend(second);
        expected.push(quality_history_segment(
            Some(20.0),
            Some(20.5),
            "pending",
            None,
            Some(0.75),
        ));
        fixture.assert_history("fixed first quality second", &expected);
        assert_eq!(fixture.sink.as_ref().unwrap().next_segment_idx, 5);

        // Closing the already-persisted open utterance appends it exactly
        // once, and the next delta uses the corrected segment cardinality.
        fixture.delta(3, 20.5, 21.0, " tail");
        fixture.end(3, "pending tail", 2);
        expected.push(quality_history_segment(
            Some(20.5),
            Some(21.0),
            " tail",
            None,
            Some(0.75),
        ));
        fixture.assert_history("fixed first quality second pending tail", &expected);
        fixture.close();
        fixture.assert_history("fixed first quality second pending tail", &expected);
        fixture.assert_exact_events();
        assert!(fixture.warnings.is_empty());
    }

    #[test]
    fn quality_correction_projection_rolls_back_retries_and_survives_final_close() {
        let mut fixture = QualityPersistenceFixture::new("quality-retry");
        fixture.delta(1, 3.0, 4.0, "first wrong");
        fixture.end(1, "first wrong", 1);
        fixture.delta(2, 7.0, 8.0, "second wrong");
        fixture.end(2, "second wrong", 1);
        let original = vec![
            quality_history_segment(Some(3.0), Some(4.0), "first wrong", None, Some(0.75)),
            quality_history_segment(Some(7.0), Some(8.0), "second wrong", None, Some(0.75)),
        ];
        let original_events = fixture.emitted.len();
        fixture
            .sink
            .as_ref()
            .unwrap()
            .store
            .connection()
            .execute(
                "CREATE TRIGGER fail_quality_projection BEFORE INSERT ON segments \
             WHEN NEW.run_id = 'quality-retry' AND NEW.idx = 1 \
             BEGIN SELECT RAISE(ABORT, 'injected quality projection failure'); END;",
            )
            .unwrap();
        let corrected = vec![
            quality_history_segment(Some(3.0), Some(3.5), "first", None, Some(0.9)),
            quality_history_segment(Some(3.5), Some(4.0), " corrected", None, Some(0.95)),
        ];
        fixture.correct(1, 1, corrected.clone());

        // Failure occurs after the correction event, DELETE, and first new
        // segment INSERT. Readers must still see the complete old snapshot.
        let unchanged = fixture.assert_history("first wrong second wrong", &original);
        assert_eq!(unchanged.events.len(), original_events);
        assert_eq!(fixture.warnings, vec!["persist_degraded"]);
        let retained = fixture.sink.as_ref().unwrap();
        assert_eq!(retained.pending_events.len(), 2);
        assert_eq!(retained.pending_events[0].code, "transcript.correct");
        assert_eq!(
            retained.pending_events[0].payload_json,
            fixture.emitted[original_events].to_string()
        );
        assert_eq!(retained.next_segment_idx, 2);
        assert!(retained.pending_transcript.is_empty());
        retained
            .store
            .connection()
            .execute("DROP TRIGGER fail_quality_projection;")
            .unwrap();

        fixture.flush();
        let mut expected = corrected.clone();
        expected.push(original[1].clone());
        fixture.assert_history("first corrected second wrong", &expected);
        fixture.assert_exact_events();
        assert_eq!(fixture.sink.as_ref().unwrap().next_segment_idx, 3);
        fixture.flush(); // Retrying an already drained batch is a no-op.
        fixture.assert_exact_events();

        // A later quality verdict removes a false-positive utterance. Its
        // failed flush is retried by close itself, not an ordinary flush.
        fixture
            .sink
            .as_ref()
            .unwrap()
            .store
            .connection()
            .execute(
                "CREATE TRIGGER fail_quality_projection BEFORE INSERT ON segments \
             WHEN NEW.run_id = 'quality-retry' AND NEW.idx = 0 \
             BEGIN SELECT RAISE(ABORT, 'injected terminal projection failure'); END;",
            )
            .unwrap();
        fixture.correct(2, 2, Vec::new());
        fixture.assert_history("first corrected second wrong", &expected);
        fixture
            .sink
            .as_ref()
            .unwrap()
            .store
            .connection()
            .execute("DROP TRIGGER fail_quality_projection;")
            .unwrap();
        fixture.close();
        fixture.assert_history("first corrected", &corrected);
        fixture.assert_exact_events();
        assert_eq!(fixture.stats.corrections_emitted, 2);

        let store = crate::storage::RunStore::open(&fixture.db_path).unwrap();
        let rows = store
            .connection()
            .query("SELECT result_json FROM runs WHERE id = 'quality-retry'")
            .unwrap();
        let result: serde_json::Value =
            serde_json::from_str(rows[0].get(0).and_then(|value| value.as_text()).unwrap())
                .unwrap();
        assert_eq!(result["transcript"], "first corrected");
        assert_eq!(result["segments"], serde_json::json!([]));
    }

    #[test]
    fn quality_projection_uses_full_delta_text_across_event_pages() {
        let mut fixture = QualityPersistenceFixture::new("quality-paged-history");
        let mut text = "λ".repeat(robot::UTTERANCE_END_TEXT_CAP_BYTES / 2 + 1);
        fixture.delta(1, 0.0, 0.01, &text);
        let mut expected = vec![quality_history_segment(
            Some(0.0),
            Some(0.01),
            &text,
            None,
            Some(0.75),
        )];
        // More than one projection page, including a multibyte transcript
        // whose utterance_end payload is deliberately truncated.
        for index in 1..130 {
            let start = f64::from(index) / 100.0;
            let end = f64::from(index + 1) / 100.0;
            fixture.delta(1, start, end, " x");
            text.push_str(" x");
            expected.push(quality_history_segment(
                Some(start),
                Some(end),
                " x",
                None,
                Some(0.75),
            ));
        }
        fixture.end(1, &text, 130);
        assert_eq!(fixture.emitted.last().unwrap()["text_truncated"], true);
        fixture.delta(2, 2.0, 3.0, "wrong");
        fixture.end(2, "wrong", 1);
        let replacement =
            quality_history_segment(Some(2.0), Some(3.0), "correct", None, Some(0.99));
        fixture.correct(2, 1, vec![replacement.clone()]);
        expected.push(replacement);
        let transcript = format!("{text} correct");
        fixture.assert_history(&transcript, &expected);
        fixture.close();
        fixture.assert_history(&transcript, &expected);
        fixture.assert_exact_events();
    }

    #[test]
    fn failed_persist_flush_retains_exact_rows_for_retry_and_close() {
        // Deliberately leave the unique test database in the system temp
        // directory: repository policy forbids automated file deletion.
        let dir = std::env::temp_dir().join(format!(
            "fw_listen_flush_retry_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp directory");
        let db_path = dir.join("listen-flush-retry.sqlite3");
        let run_id = "listen-flush-retry";
        let mut sink = ListenPersistSink::open(
            &db_path,
            run_id,
            "2026-08-26T00:00:00Z",
            "test-input",
            r#"{"kind":"listen-test"}"#,
            false,
        )
        .expect("open listen persistence sink");
        let inspection = crate::storage::BlockingConnection::open(db_path.display().to_string())
            .expect("open inspection connection");

        sink.record_delta(0.0, 0.5, "alpha", None).unwrap();
        sink.record_delta(0.5, 1.0, "bravo", None).unwrap();
        sink.record_event(
            7,
            "2026-08-26T00:00:01Z",
            "transcript.delta",
            &serde_json::json!({"text": "alpha"}),
        )
        .unwrap();
        sink.record_event(
            8,
            "2026-08-26T00:00:02Z",
            "utterance_end",
            &serde_json::json!({"text": "alpha bravo"}),
        )
        .unwrap();
        sink.append_transcript("alpha bravo").unwrap();

        // Fail after both segment inserts and the first event insert. The
        // savepoint must roll back the partial database work, while the sink
        // retains the complete in-memory batch for a later attempt.
        sink.store
            .connection()
            .execute(
                "CREATE TRIGGER fail_listen_event_flush \
                 BEFORE INSERT ON events \
                 WHEN NEW.run_id = 'listen-flush-retry' AND NEW.seq = 8 \
                 BEGIN \
                    SELECT RAISE(ABORT, 'injected listen flush failure'); \
                 END;",
            )
            .expect("create failure trigger");
        let error = sink
            .flush_utterance("2026-08-26T00:00:02Z")
            .expect_err("injected flush must fail");
        assert!(matches!(&error, FwError::Storage(_)));
        assert!(
            error.to_string().contains("injected listen flush failure"),
            "unexpected failure source: {error}"
        );
        assert_eq!(sink.pending_segments.len(), 2);
        assert_eq!(sink.pending_events.len(), 2);
        assert_eq!(sink.pending_segments[0].idx, 0);
        assert_eq!(sink.pending_segments[0].start_sec, 0.0);
        assert_eq!(sink.pending_segments[0].end_sec, 0.5);
        assert_eq!(sink.pending_segments[0].text, "alpha");
        assert_eq!(sink.pending_segments[1].idx, 1);
        assert_eq!(sink.pending_segments[1].text, "bravo");
        assert_eq!(sink.pending_events[0].seq, 7);
        assert_eq!(sink.pending_events[0].ts_rfc3339, "2026-08-26T00:00:01Z");
        assert_eq!(sink.pending_events[0].code, "transcript.delta");
        assert_eq!(sink.pending_events[0].payload_json, r#"{"text":"alpha"}"#);
        assert_eq!(sink.pending_events[1].seq, 8);
        assert_eq!(sink.pending_events[1].code, "utterance_end");

        let segment_count = inspection
            .query("SELECT COUNT(*) FROM segments WHERE run_id = 'listen-flush-retry'")
            .expect("count rolled-back segments");
        assert_eq!(
            segment_count[0].get(0).and_then(|value| value.as_integer()),
            Some(0)
        );
        let event_count = inspection
            .query("SELECT COUNT(*) FROM events WHERE run_id = 'listen-flush-retry'")
            .expect("count rolled-back events");
        assert_eq!(
            event_count[0].get(0).and_then(|value| value.as_integer()),
            Some(0)
        );
        let run_after_failed_flush = inspection
            .query(
                "SELECT finished_at, transcript FROM runs \
                 WHERE id = 'listen-flush-retry'",
            )
            .expect("query run state after failed flush");
        assert_eq!(run_after_failed_flush.len(), 1);
        assert_eq!(
            run_after_failed_flush[0]
                .get(0)
                .and_then(|value| value.as_text()),
            Some("2026-08-26T00:00:00Z")
        );
        assert_eq!(
            run_after_failed_flush[0]
                .get(1)
                .and_then(|value| value.as_text()),
            Some("")
        );

        sink.store
            .connection()
            .execute("DROP TRIGGER fail_listen_event_flush;")
            .expect("remove failure trigger");
        sink.flush_utterance("2026-08-26T00:00:03Z")
            .expect("retry retained rows");
        assert!(sink.pending_segments.is_empty());
        assert!(sink.pending_events.is_empty());
        sink.flush_utterance("2026-08-26T00:00:03.500Z")
            .expect("empty retry is idempotent");
        let after_empty_retry = inspection
            .query(
                "SELECT finished_at, transcript FROM runs \
                 WHERE id = 'listen-flush-retry'",
            )
            .expect("query no-op retry timestamp");
        assert_eq!(
            after_empty_retry[0]
                .get(0)
                .and_then(|value| value.as_text()),
            Some("2026-08-26T00:00:03Z")
        );
        assert_eq!(
            after_empty_retry[0]
                .get(1)
                .and_then(|value| value.as_text()),
            Some("alpha bravo")
        );

        // Recreate the same failure on a later batch, then finish the session
        // without another ordinary flush. Final close must carry the retained
        // segment into its terminal transaction with the event and envelope.
        sink.record_delta(1.0, 1.5, "charlie", None).unwrap();
        sink.record_event(
            9,
            "2026-08-26T00:00:04Z",
            "transcript.delta",
            &serde_json::json!({"text": "charlie"}),
        )
        .unwrap();
        sink.append_transcript("charlie").unwrap();
        sink.store
            .connection()
            .execute(
                "CREATE TRIGGER fail_listen_event_flush \
                 BEFORE INSERT ON events \
                 WHEN NEW.run_id = 'listen-flush-retry' AND NEW.seq = 9 \
                 BEGIN \
                    SELECT RAISE(ABORT, 'injected final listen flush failure'); \
                 END;",
            )
            .expect("create final failure trigger");
        let error = sink
            .flush_utterance("2026-08-26T00:00:04Z")
            .expect_err("injected final flush must fail");
        assert!(
            error
                .to_string()
                .contains("injected final listen flush failure"),
            "unexpected final failure source: {error}"
        );
        assert_eq!(sink.pending_segments.len(), 1);
        assert_eq!(sink.pending_events.len(), 1);
        sink.store
            .connection()
            .execute("DROP TRIGGER fail_listen_event_flush;")
            .expect("remove final failure trigger");
        sink.close("[]", "2026-08-26T00:00:05Z", Some("en"))
            .expect("close persists rows retained from the final failed flush");

        let segments = inspection
            .query(
                "SELECT idx, start_sec, end_sec, text FROM segments \
                 WHERE run_id = 'listen-flush-retry' ORDER BY idx",
            )
            .expect("query persisted segments");
        assert_eq!(segments.len(), 3);
        for (row, (idx, start, end, text)) in segments.iter().zip([
            (0, 0.0, 0.5, "alpha"),
            (1, 0.5, 1.0, "bravo"),
            (2, 1.0, 1.5, "charlie"),
        ]) {
            assert_eq!(row.get(0).and_then(|value| value.as_integer()), Some(idx));
            assert_eq!(row.get(1).and_then(|value| value.as_float()), Some(start));
            assert_eq!(row.get(2).and_then(|value| value.as_float()), Some(end));
            assert_eq!(row.get(3).and_then(|value| value.as_text()), Some(text));
        }

        let events = inspection
            .query(
                "SELECT seq, ts_rfc3339, code, payload_json FROM events \
                 WHERE run_id = 'listen-flush-retry' ORDER BY seq",
            )
            .expect("query persisted events");
        assert_eq!(events.len(), 3);
        for (row, (seq, timestamp, code, payload)) in events.iter().zip([
            (
                7,
                "2026-08-26T00:00:01Z",
                "transcript.delta",
                r#"{"text":"alpha"}"#,
            ),
            (
                8,
                "2026-08-26T00:00:02Z",
                "utterance_end",
                r#"{"text":"alpha bravo"}"#,
            ),
            (
                9,
                "2026-08-26T00:00:04Z",
                "transcript.delta",
                r#"{"text":"charlie"}"#,
            ),
        ]) {
            assert_eq!(row.get(0).and_then(|value| value.as_integer()), Some(seq));
            assert_eq!(
                row.get(1).and_then(|value| value.as_text()),
                Some(timestamp)
            );
            assert_eq!(row.get(2).and_then(|value| value.as_text()), Some(code));
            assert_eq!(row.get(3).and_then(|value| value.as_text()), Some(payload));
        }

        let run = inspection
            .query(
                "SELECT finished_at, transcript, result_json FROM runs \
                 WHERE id = 'listen-flush-retry'",
            )
            .expect("query finalized run");
        assert_eq!(run.len(), 1);
        assert_eq!(
            run[0].get(0).and_then(|value| value.as_text()),
            Some("2026-08-26T00:00:05Z")
        );
        assert_eq!(
            run[0].get(1).and_then(|value| value.as_text()),
            Some("alpha bravo charlie")
        );
        let result: serde_json::Value = serde_json::from_str(
            run[0]
                .get(2)
                .and_then(|value| value.as_text())
                .expect("result_json text"),
        )
        .expect("valid result_json");
        assert_eq!(result["transcript"], "alpha bravo charlie");
    }

    #[test]
    fn endpoint_decodes_isolate_utterances_within_one_capture_block() {
        // Two distinct utterances and their endpoint silence fit in one
        // capture read. Test several chunk sizes: inference must see the
        // same closed intervals whether VAD emits one edge or four at once.
        let mut audio = vec![0.0; 2 * VAD_FRAME_SAMPLES];
        audio.extend(vec![0.1; 20 * VAD_FRAME_SAMPLES]);
        audio.extend(vec![0.0; 6 * VAD_FRAME_SAMPLES]);
        audio.extend(vec![0.2; 20 * VAD_FRAME_SAMPLES]);
        audio.extend(vec![0.0; 6 * VAD_FRAME_SAMPLES]);

        for chunk_size in [audio.len(), VAD_FRAME_SAMPLES, 997] {
            let mut buffer = SessionBuffer::new(cfg());
            let mut vad = StreamingVad::new(StreamingVadConfig {
                min_speech_ms: 40,
                endpoint_ms: 80,
                pre_pad_ms: 0,
                ..StreamingVadConfig::default()
            });
            let mut start = None;
            let mut closed = Vec::new();
            for chunk in audio.chunks(chunk_size) {
                // Production ordering: retain the entire read before
                // processing the edges discovered inside it.
                buffer.push(chunk);
                for edge in vad.push(chunk) {
                    match edge {
                        VadEdge::SpeechStarted { t_sec } => start = Some(t_sec),
                        VadEdge::Endpoint { t_sec } => {
                            let from = start.take().expect("matching speech start");
                            let (expected_sample, expected_text) = match closed.len() {
                                0 => (0.1, "alpha"),
                                1 => (0.2, "bravo"),
                                _ => panic!("unexpected utterance"),
                            };
                            let decoded = decode_listen_window(&buffer, from, t_sec, |pcm| {
                                assert_eq!(pcm.len(), 20 * VAD_FRAME_SAMPLES);
                                assert!(
                                    pcm.iter().all(|&sample| sample == expected_sample),
                                    "fast decode included adjacent speech or endpoint silence"
                                );
                                Ok(live_decode_output(&[(0.0, 0.4, expected_text)], &[]))
                            })
                            .expect("endpoint decode");
                            let decision = EndpointCommitPolicy
                                .finalize(&decoded.output, decoded.duration_sec());
                            let job = ConfirmJob::from_buffer(
                                &buffer,
                                closed.len() as u32 + 1,
                                from,
                                t_sec,
                                &decision.commit_text,
                                decision.commit_confidence,
                                &decoded.output.language,
                            )
                            .expect("complete utterance is retained");
                            assert_eq!(job.pcm, vec![expected_sample; 20 * VAD_FRAME_SAMPLES]);
                            assert_eq!(job.committed_text, expected_text);
                            closed.push((decoded.start_sec, decoded.end_sec, decision.commit_text));
                            buffer.set_committed_through(t_sec);
                            buffer.trim_to_committed();
                        }
                    }
                }
            }
            assert_eq!(closed.len(), 2, "chunk size {chunk_size}");
            for ((start, end, text), (want_start, want_end, want_text)) in closed
                .iter()
                .zip([(0.04, 0.44, "alpha"), (0.56, 0.96, "bravo")])
            {
                assert!((start - want_start).abs() < 1e-9);
                assert!((end - want_end).abs() < 1e-9);
                assert_eq!(text, want_text);
            }
        }
    }

    #[test]
    fn length_split_retains_the_open_utterance_for_both_decode_lanes() {
        let mut buffer = SessionBuffer::new(SessionBufferConfig {
            max_buffer_sec: 2.0,
            ..cfg()
        });
        // Leading silence may be trimmed without closing speech early.
        buffer.push(&vec![0.0; SAMPLE_RATE * 2]);
        let start = buffer.session_duration_sec();
        buffer.push(&vec![0.25; SAMPLE_RATE]);
        assert_eq!(buffer.utterance_limit(start, 90.0), None);
        buffer.enforce_cap().unwrap();
        buffer.push(&vec![0.25; SAMPLE_RATE]);
        assert_eq!(buffer.utterance_limit(start, 90.0), None);
        buffer.enforce_cap().unwrap();

        buffer.push(&[0.5]);
        assert_eq!(
            buffer.utterance_limit(start, 90.0),
            Some(UtteranceEndReason::MaxLen)
        );
        let end = buffer.session_duration_sec();
        let job = ConfirmJob::from_buffer(&buffer, 1, start, end, "speech", None, &None).unwrap();
        assert_eq!(job.pcm.len(), 2 * SAMPLE_RATE + 1);
        assert_eq!(job.pcm.last(), Some(&0.5));
        assert_eq!(buffer.window_between(start, end).samples, job.pcm);
        buffer.set_committed_through(end);
        buffer.trim_to_committed();
        assert_eq!(buffer.utterance_limit(end, 90.0), None);

        // One second of unpaced source audio reaches a one-second timeout
        // even if the entire recording was consumed in a single CPU tick.
        buffer.push(&vec![0.75; SAMPLE_RATE]);
        assert_eq!(
            buffer.utterance_limit(end, 1.0),
            Some(UtteranceEndReason::Timeout)
        );
    }

    #[test]
    fn length_split_lands_in_the_quietest_recent_moment_after_committed_text() {
        // 100 s into a session, 12 s of speech with three 200 ms pauses, each
        // less quiet than the one before.
        let mut speech = vec![0.2_f32; 12 * SAMPLE_RATE];
        for (from_ms, level) in [(8_500, 0.0), (9_600, 0.001), (11_000, 0.01)] {
            let from = from_ms * SAMPLE_RATE / 1_000;
            speech[from..from + SAMPLE_RATE / 5].fill(level);
        }
        let mut buffer = SessionBuffer::new(cfg());
        buffer
            .reset_after_capture_gap(100 * SAMPLE_RATE as u64)
            .unwrap();
        buffer.push(&speech);

        // 8.5 s is silent but too far back; 9.6 s is the quietest in reach.
        let split = buffer.split_point_sec(100.0, 100.0);
        assert!((109.65..=109.75).contains(&split), "{split}");
        // Text committed through 10 s leaves only the later pause.
        let split = buffer.split_point_sec(100.0, 110.0);
        assert!((111.05..=111.15).contains(&split), "{split}");
        // Less than 100 ms is left after the committed text: split at the end.
        assert_eq!(buffer.split_point_sec(100.0, 111.95), 112.0);
        // Equally loud throughout: the latest span wins.
        let split = buffer.split_point_sec(100.0, 111.5);
        assert!((111.94..=111.96).contains(&split), "{split}");
        // A short utterance searches only its own last quarter.
        let split = buffer.split_point_sec(111.0, 111.0);
        assert!(split > 111.75, "{split}");

        // The next utterance keeps everything after the split.
        let split = buffer.split_point_sec(100.0, 100.0);
        buffer.set_committed_through(split);
        buffer.trim_to_committed();
        assert_eq!(buffer.utterance_limit(split, 90.0), None);
        assert_eq!(
            buffer.window_from(split).len(),
            (112 * SAMPLE_RATE) - seconds_to_samples(split)
        );
    }

    #[test]
    fn live_decode_after_forced_trim_uses_retained_origin_and_duration() {
        let mut buffer = SessionBuffer::new(SessionBufferConfig {
            max_buffer_sec: 2.0,
            ..cfg()
        });
        buffer.push(&vec![0.1; SAMPLE_RATE * 3]);
        buffer.push(&vec![0.2; SAMPLE_RATE * 2]);
        buffer.enforce_cap().expect("evict first three seconds");

        let mut decoded = decode_listen_window(&buffer, 0.0, 5.0, |pcm| {
            assert_eq!(pcm, vec![0.2; SAMPLE_RATE * 2]);
            Ok(live_decode_output(
                &[(0.0, 1.5, "retained"), (1.5, 1.95, "tail")],
                &[95],
            ))
        })
        .expect("decode retained interval");
        assert_eq!((decoded.start_sec, decoded.end_sec), (3.0, 5.0));
        assert_eq!(decoded.duration_sec(), 2.0);
        let mut policy = AlignAttPolicy::new(200);
        let held = policy.step(&decoded.output, decoded.duration_sec());
        assert!(
            held.commit_text.is_empty(),
            "1.9 s attention is inside the live holdback, not behind a stale 5 s edge"
        );

        decoded.output.windows[0].token_attn[0].attn_frame = 80;
        let decision = policy.step(&decoded.output, decoded.duration_sec());
        assert_eq!(decision.commit_text, "retained");
        assert_eq!(decoded.commit_end_sec(Some(2.01)), decoded.end_sec);
        assert_eq!(decoded.commit_end_sec(Some(-0.01)), decoded.start_sec);
        let committed_through = decoded.commit_end_sec(decision.commit_through_sec);
        assert_eq!(committed_through, 4.5);
        let next = decode_listen_window(&buffer, committed_through, 5.0, |pcm| {
            assert_eq!(pcm.len(), SAMPLE_RATE / 2);
            Ok(live_decode_output(&[(0.0, 0.5, "tail")], &[]))
        })
        .expect("decode only the uncommitted tail");
        assert_eq!(next.start_sec, 4.5);
        let final_decision = policy.finalize(&next.output, next.duration_sec());
        assert_eq!(final_decision.commit_text, "tail");
        assert_eq!(
            format!("{} {}", decision.commit_text, final_decision.commit_text),
            "retained tail"
        );
    }

    #[test]
    fn live_endpoint_with_no_uncommitted_audio_does_not_call_native_decoder() {
        let mut buffer = SessionBuffer::new(cfg());
        buffer.push(&vec![0.1; SAMPLE_RATE]);
        // LocalAgreement can commit through the final word before VAD
        // observes the following silence. Closing that utterance must not
        // fail with the engine's "empty audio" validation error.
        for (from, through) in [(1.0, 1.0), (1.0, 0.8), (2.0, 2.0)] {
            let decoded = decode_listen_window(&buffer, from, through, |_| {
                panic!("empty endpoint must not invoke inference")
            })
            .expect("successful empty flush");
            let decision = EndpointCommitPolicy.finalize(&decoded.output, decoded.duration_sec());
            assert!(decision.commit_text.is_empty());
            assert!(decision.partial_tail.is_none());
            assert_eq!(decoded.duration_sec(), 0.0);
        }
    }

    #[test]
    fn live_latency_history_stays_bounded_and_preserves_lifetime_aggregates() {
        let mut history = ListenLatencySummary::default();
        assert_eq!(history.mean_ms(), 0.0);
        assert_eq!(history.rolling_percentiles_ms(), None);
        history.record(1_000_000.0);
        for elapsed in 1..=100_000 {
            history.record(f64::from(elapsed));
        }
        assert_eq!(history.recent_ms.len(), 2_048);
        assert_eq!(history.count, 100_001);
        assert_eq!(
            history.max_ms, 1_000_000.0,
            "eviction must not erase the maximum"
        );
        assert_eq!(
            history.mean_ms(),
            (1_000_000.0 + 100_000.0 * 100_001.0 / 2.0) / 100_001.0
        );
        assert_eq!(history.recent_ms.front(), Some(&97_953.0));
        assert_eq!(history.recent_ms.back(), Some(&100_000.0));
        assert_eq!(history.rolling_percentiles_ms(), Some((98_977.0, 99_898.0)));
    }

    #[test]
    fn live_latency_endpoint_budget_uses_recent_steps_after_ring_wraparound() {
        let mut history = ListenLatencySummary::default();
        assert_eq!(history.endpoint_budget_ms(), 1_000);
        for _ in 0..5_000 {
            history.record(10_000.0);
        }
        for _ in 0..31 {
            history.record(600.5);
        }
        assert_eq!(history.endpoint_budget_ms(), 1_201);
        assert_eq!(history.rolling_percentiles_ms(), Some((10_000.0, 10_000.0)));
    }

    #[test]
    fn live_latency_heartbeat_reports_rolling_quantiles_and_lifetime_mean_and_max() {
        let mut steps = ListenLatencySummary::default();
        let mut confirms = ListenLatencySummary::default();
        steps.record(1_000_000.0);
        confirms.record(500_000.0);
        for _ in 0..2_048 {
            steps.record(40.0);
            confirms.record(75.0);
        }
        let mut stats = ListenSessionStats::default();
        let buffer = SessionBuffer::new(cfg());
        fill_step_stats(&mut stats, &steps, &confirms, Instant::now(), &buffer);
        assert_eq!(
            stats.mean_step_latency_ms,
            (1_000_000.0 + 2_048.0 * 40.0) / 2_049.0
        );
        assert_eq!(stats.p95_step_latency_ms, 40.0);
        assert_eq!(stats.confirm_lag_p50_ms, Some(75.0));
        assert_eq!(stats.confirm_lag_p95_ms, Some(75.0));
        assert_eq!(stats.confirm_lag_max_ms, Some(500_000.0));

        let event = robot::listen_session_stats_value(
            "long-session",
            1,
            "2026-12-02T00:00:00Z",
            &stats,
            false,
        );
        assert_eq!(event["final"], false);
        assert_eq!(event["p95_step_latency_ms"], 40.0);
        assert_eq!(event["confirm_lag_p95_ms"], 75.0);
        assert_eq!(event["confirm_lag_max_ms"], 500_000.0);
    }

    #[test]
    fn live_repeated_warning_summary_deduplicates_without_dropping_events() {
        let mut seq = 0;
        let mut reasons = Vec::new();
        let mut emitted = Vec::new();
        let mut sink = None;
        for count in 0..100 {
            let reason = if count % 2 == 0 {
                "confirm_lag"
            } else {
                "forced_trim"
            };
            record_and_emit_listen_value(
                robot::listen_warning_value(
                    "warning-session",
                    seq,
                    "2026-12-02T00:00:00Z",
                    reason,
                    serde_json::json!({"count": count}),
                ),
                &mut seq,
                &mut |value| {
                    emitted.push(value);
                    Ok(())
                },
                &mut sink,
                &mut reasons,
            )
            .unwrap();
        }
        assert_eq!(seq, 100);
        assert_eq!(reasons, vec!["confirm_lag", "forced_trim"]);
        assert_eq!(emitted.len(), 100);
        assert_eq!(emitted[99]["detail"]["count"], 99);
    }

    #[test]
    fn endpoint_flush_budget_tracks_recent_step_costs_with_a_one_second_floor() {
        assert_eq!(endpoint_flush_budget_ms(&[]), 1_000);
        assert_eq!(endpoint_flush_budget_ms(&[100.0, 125.0, 12_000.0]), 1_000);
        assert_eq!(endpoint_flush_budget_ms(&[500.0, 800.0]), 1_300);
        let mut costs = vec![10_000.0; 32];
        costs.extend([600.5; 31]);
        assert_eq!(endpoint_flush_budget_ms(&costs), 1_201);
    }

    #[test]
    fn endpoint_timeout_keeps_prior_words_and_does_not_mask_interrupts_or_replay() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::Duration;

        let ticks = AtomicU64::new(999);
        let elapsed = || Duration::from_millis(ticks.load(Ordering::Relaxed));
        let tail = decode_endpoint_with_budget(Some(1_000), elapsed, &|| Ok(()), |check| {
            check()?;
            ticks.store(1_000, Ordering::Relaxed);
            check()?;
            Ok("unfinished tail")
        })
        .unwrap();
        assert_eq!(tail, None);
        let replay = decode_endpoint_with_budget(None, elapsed, &|| Ok(()), |check| {
            check()?;
            Ok("completed tail")
        })
        .unwrap();
        assert_eq!(replay, Some("completed tail"));
        let cancelled = || Err(FwError::Cancelled("operator".to_owned()));
        assert!(matches!(
            decode_endpoint_with_budget(Some(1_000), elapsed, &cancelled, |check| check()),
            Err(FwError::Cancelled(_))
        ));
    }

    #[test]
    fn closed_utterances_skip_live_attention_but_keep_word_times() {
        use crate::native_engine::decode::DecodeParams;

        for (attention, words) in [(false, false), (true, false), (true, true), (false, true)] {
            let mut params = DecodeParams::default();
            for phase in [
                ListenDecodePhase::Step,
                ListenDecodePhase::Endpoint,
                ListenDecodePhase::Step,
                ListenDecodePhase::SessionEnd,
                ListenDecodePhase::CaptureGap,
            ] {
                phase.configure_alignment(&mut params, attention, words);
                let live = phase == ListenDecodePhase::Step;
                assert_eq!(params.record_token_attn, live && attention);
                assert_eq!(params.record_token_attn_text, live && words && attention);
                assert_eq!(params.word_timestamps, words);
            }
        }
    }

    #[test]
    fn live_incremental_deltas_reconstruct_final_flush_text_verbatim() {
        let mut policy = AlignAttPolicy::new(200);
        let decisions = [
            policy.step(
                &live_decode_output(&[(0.0, 0.5, "alpha"), (0.5, 0.9, "beta")], &[30]),
                1.0,
            ),
            policy.step(
                &live_decode_output(&[(0.0, 0.5, "beta"), (0.5, 0.9, "café")], &[30]),
                1.0,
            ),
            policy.finalize(&live_decode_output(&[(0.0, 0.5, "café")], &[]), 0.5),
        ];
        assert_live_deltas_reconstruct_text(decisions, "alignatt", ["alpha", " beta", " café"]);
    }

    #[test]
    fn word_commits_rehear_the_utterance_and_reconstruct_utf8_deltas() {
        let mut buffer = SessionBuffer::new(cfg());
        buffer.push(&vec![0.1; SAMPLE_RATE / 2]);
        buffer.push(&vec![0.2; SAMPLE_RATE / 2]);
        buffer.push(&vec![0.3; SAMPLE_RATE / 2]);
        let make_output = |text: &str, words: &[&str], frames: &[u32]| {
            let end = words.len() as f64 * 0.5;
            let mut out = live_decode_output(&[(0.0, end, text)], frames);
            out.word_timings = Some(vec![
                words
                    .iter()
                    .enumerate()
                    .map(|(index, &word)| crate::native_engine::dtw::WordTiming {
                        text: word.to_owned(),
                        start_sec: index as f64 * 0.5,
                        end_sec: (index + 1) as f64 * 0.5,
                    })
                    .collect(),
            ]);
            for (tap, word) in out.windows[0].token_attn.iter_mut().zip(words) {
                tap.text_bytes = format!(" {word}").into_bytes();
            }
            out
        };
        let mut policy = AlignAttPolicy::with_grain(200, AlignAttGrain::Word);
        assert!(policy.needs_token_attn() && policy.needs_word_timestamps());
        let first = decode_listen_window(&buffer, 0.0, 1.5, |samples| {
            assert_eq!(samples.len(), SAMPLE_RATE * 3 / 2);
            Ok(make_output(
                "alpha beta café",
                &["alpha", "beta", "café"],
                &[5, 70, 40],
            ))
        })
        .unwrap();
        let first_decision = policy.step(&first.output, first.duration_sec());
        assert_eq!(first_decision.commit_text, "alpha");
        assert_eq!(first_decision.commit_through_sec, Some(0.5));
        assert_eq!(first_decision.partial_tail.as_deref(), Some("beta café"));
        assert!(policy.decodes_whole_utterance());
        let second = decode_listen_window(&buffer, 0.0, 1.5, |_| {
            Ok(make_output(
                "Alpha, beta café",
                &["Alpha,", "beta", "café"],
                &[5, 30, 40],
            ))
        })
        .unwrap();
        let second_decision = policy.step(&second.output, second.duration_sec());
        assert_eq!(second_decision.commit_text, "beta");
        assert_eq!(second_decision.commit_through_sec, Some(1.0));
        assert_eq!(second_decision.partial_tail.as_deref(), Some("café"));
        let final_decode = decode_listen_window(&buffer, 0.0, 1.5, |_| {
            Ok(live_decode_output(&[(0.0, 1.5, "Alpha beta café")], &[]))
        })
        .unwrap();
        let final_decision = policy.finalize(&final_decode.output, final_decode.duration_sec());
        assert_eq!(final_decision.partial_tail, None);
        assert_live_deltas_reconstruct_text(
            [first_decision, second_decision, final_decision],
            policy.name(),
            ["alpha", " beta", " café"],
        );
    }

    #[test]
    fn unicode_word_policies_preserve_source_separators_through_endpoint_and_prompt() {
        for expected_deltas in [
            ["你", "好", "世界"],
            ["你好", "\t Rust", "  世界"],
            ["你好", "Rust", "世界"],
        ] {
            for local_agreement in [false, true] {
                let mut policy: Box<dyn EmissionPolicy> = if local_agreement {
                    Box::new(LocalAgreementPolicy::word_grain())
                } else {
                    Box::new(AlignAttPolicy::with_grain(200, AlignAttGrain::Word))
                };
                // One decode of the utterance so far, a word per delta.
                let make_output = |heard: &[&str]| {
                    let end = heard.len() as f64 * 0.5;
                    let frames = &[5, 30, 40][..heard.len()];
                    let mut out = live_decode_output(&[(0.0, end, &heard.concat())], frames);
                    out.language = Some("zh".to_owned());
                    out.word_timings = Some(vec![
                        heard
                            .iter()
                            .enumerate()
                            .map(|(index, word)| crate::native_engine::dtw::WordTiming {
                                text: word.trim().to_owned(),
                                start_sec: index as f64 * 0.5,
                                end_sec: (index + 1) as f64 * 0.5,
                            })
                            .collect(),
                    ]);
                    for (tap, word) in out.windows[0].token_attn.iter_mut().zip(heard) {
                        tap.text_bytes = word.as_bytes().to_vec();
                    }
                    out
                };
                let mut buffer = SessionBuffer::new(cfg());
                buffer.push(&vec![0.1; SAMPLE_RATE / 2]);
                buffer.push(&vec![0.2; SAMPLE_RATE / 2]);
                buffer.push(&vec![0.3; SAMPLE_RATE / 2]);
                let first = decode_listen_window(&buffer, 0.0, 1.5, |_| {
                    Ok(make_output(&expected_deltas[..2]))
                })
                .unwrap();
                if local_agreement {
                    assert!(
                        policy
                            .step(&first.output, first.duration_sec())
                            .commit_text
                            .is_empty()
                    );
                }
                let first_decision = policy.step(&first.output, first.duration_sec());
                assert_eq!(first_decision.commit_through_sec, Some(0.5));
                let second =
                    decode_listen_window(&buffer, 0.0, 1.5, |_| Ok(make_output(&expected_deltas)))
                        .unwrap();
                let second_decision = policy.step(&second.output, second.duration_sec());
                assert_eq!(second_decision.commit_through_sec, Some(1.0));
                let final_decode = decode_listen_window(&buffer, 0.0, 1.5, |_| {
                    let mut out = make_output(&expected_deltas);
                    out.word_timings = None;
                    Ok(out)
                })
                .unwrap();
                let final_decision =
                    policy.finalize(&final_decode.output, final_decode.duration_sec());
                assert_live_deltas_reconstruct_text(
                    [first_decision, second_decision, final_decision],
                    policy.name(),
                    expected_deltas,
                );
            }
        }
    }

    fn assert_live_deltas_reconstruct_text(
        decisions: [PolicyDecision; 3],
        policy: &str,
        expected_deltas: [&str; 3],
    ) {
        let info = ListenSessionInfo {
            source: "file-replay".to_owned(),
            capture_backend: "none".to_owned(),
            device: "fixture".to_owned(),
            sample_rate_hz: 16_000,
            fast_model: "test-model".to_owned(),
            quality_model: None,
            diarization: None,
            policy: policy.to_owned(),
            step_ms: 300,
            partials: false,
            vad: serde_json::json!({"enabled": true}),
        };
        let mut events = vec![
            robot::listen_session_start_value("append-only", 0, "t0", &info),
            robot::speech_started_value("append-only", 1, "t1", 1, 0.0),
        ];
        let mut committed_text = String::new();
        let mut continuation_separator = None;
        let mut buffer = SessionBuffer::new(cfg());
        for (index, decision) in decisions.iter().enumerate() {
            assert!(!decision.commit_text.is_empty());
            let delta_text =
                append_live_commit(&mut committed_text, &mut continuation_separator, decision);
            assert_eq!(delta_text, expected_deltas[index]);
            buffer.append_committed_delta(delta_text);
            events.push(robot::transcript_delta_value(
                "append-only",
                events.len() as u64,
                "t2",
                1,
                delta_text,
                index as f64 * 0.5,
                (index + 1) as f64 * 0.5,
                decision.commit_tokens,
                decision.commit_confidence,
            ));
            let saved_separator = continuation_separator.clone();
            assert_eq!(
                append_live_commit(
                    &mut committed_text,
                    &mut continuation_separator,
                    &PolicyDecision::default(),
                ),
                ""
            );
            assert_eq!(continuation_separator, saved_separator);
        }
        assert_eq!(committed_text, expected_deltas.concat());
        assert_eq!(buffer.prompt().as_deref(), Some(committed_text.as_str()));
        events.push(robot::utterance_end_value(
            "append-only",
            events.len() as u64,
            "t3",
            1,
            UtteranceEndReason::SessionEnd,
            0.0,
            1.5,
            &committed_text,
            3,
        ));
        events.push(robot::listen_session_stats_value(
            "append-only",
            events.len() as u64,
            "t4",
            &ListenSessionStats {
                deltas: 3,
                utterances: 1,
                ..ListenSessionStats::default()
            },
            true,
        ));
        robot::NdjsonStreamValidator::new(robot::StreamOutcome::Success)
            .validate(&events)
            .expect("real multi-delta stream must satisfy append-only reconstruction");
    }

    #[test]
    fn live_confirmation_rejects_audio_lost_to_a_forced_trim() {
        let mut buffer = SessionBuffer::new(SessionBufferConfig {
            max_buffer_sec: 2.0,
            ..cfg()
        });
        buffer.push(&vec![0.1; SAMPLE_RATE * 5]);
        buffer.enforce_cap().expect("evict first three seconds");
        let event = match ConfirmJob::from_buffer(
            &buffer,
            7,
            0.0,
            5.0,
            "earlier words retained tail",
            None,
            &Some("en".to_owned()),
        ) {
            Ok(_) => panic!("tail-only audio cannot certify the complete utterance"),
            Err(event) => event,
        };
        let mut emitted = Vec::new();
        let mut seq = 0;
        let mut stats = ListenSessionStats::default();
        let mut warnings = Vec::new();
        handle_confirm_event(
            event,
            "trimmed-session",
            &mut seq,
            &|| "2026-08-27T00:00:00Z".to_owned(),
            &mut |value| {
                emitted.push(value);
                Ok(())
            },
            &mut stats,
            &mut ListenLatencySummary::default(),
            &mut std::collections::HashMap::new(),
            &mut None,
            &mut warnings,
        )
        .expect("emit visible quality degradation");
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0]["event"], "listen.warning");
        assert_eq!(emitted[0]["reason"], "confirm_audio_unavailable");
        assert_eq!(emitted[0]["detail"]["utterance_id"], 7);
        assert_eq!(emitted[0]["detail"]["available_t0_sec"], 3.0);
        assert_eq!(stats.corrections_emitted, 0);
        assert_eq!(stats.confirmations_emitted, 0);
        assert_eq!(warnings, vec!["confirm_audio_unavailable"]);

        let complete_tail =
            ConfirmJob::from_buffer(&buffer, 8, 3.0, 5.0, "retained tail", None, &None)
                .expect("a complete later utterance remains eligible");
        assert_eq!(complete_tail.start_sec, 3.0);
        assert_eq!(complete_tail.pcm.len(), SAMPLE_RATE * 2);
    }

    fn dropped_speech(start_sec: f64, end_sec: f64) -> crate::native_engine::decode::DroppedWindow {
        crate::native_engine::decode::DroppedWindow {
            start_sec,
            end_sec,
            reason: "no_timestamp",
            no_speech_prob: 0.01,
            avg_logprob: -0.1,
            retried: true,
        }
    }

    #[test]
    fn incomplete_live_decode_retries_the_same_audio_before_advancing_and_keeps_exact_deltas() {
        let mut buffer = SessionBuffer::new(cfg());
        buffer.push(&vec![0.1; SAMPLE_RATE / 2]);
        buffer.push(&vec![0.2; SAMPLE_RATE / 2]);
        buffer.push(&vec![0.3; SAMPLE_RATE / 2]);
        let mut policy = AlignAttPolicy::new(200);
        let incomplete = decode_listen_window(&buffer, 0.0, 1.5, |_| {
            let mut out = live_decode_output(
                &[
                    (0.0, 0.25, "alpha"),
                    (0.75, 1.0, "after"),
                    (1.0, 1.5, "café"),
                ],
                &[55],
            );
            out.dropped_windows.push(dropped_speech(0.25, 0.75));
            Ok(out)
        })
        .unwrap();
        let held = policy.step(&incomplete.output, incomplete.duration_sec());
        assert!(held.holdback && held.commit_text.is_empty());
        assert_eq!(held.commit_through_sec, None);
        assert!(buffer.prompt().is_none());

        let retry_from = incomplete.start_sec + held.commit_through_sec.unwrap_or(0.0);
        let recovered = decode_listen_window(&buffer, retry_from, 1.5, |samples| {
            assert_eq!(samples.len(), SAMPLE_RATE * 3 / 2);
            assert_eq!(
                &samples[SAMPLE_RATE / 2..SAMPLE_RATE],
                vec![0.2; SAMPLE_RATE / 2]
            );
            Ok(live_decode_output(
                &[(0.0, 0.5, "alpha"), (0.5, 1.0, "beta"), (1.0, 1.5, "café")],
                &[30],
            ))
        })
        .unwrap();
        let first = policy.step(&recovered.output, recovered.duration_sec());
        assert_eq!(first.commit_text, "alpha");
        let next_from = recovered.start_sec + first.commit_through_sec.unwrap();
        assert_eq!(next_from, 0.5);
        let next = decode_listen_window(&buffer, next_from, 1.5, |samples| {
            assert_eq!(samples.first(), Some(&0.2));
            Ok(live_decode_output(
                &[(0.0, 0.5, "beta"), (0.5, 1.0, "café")],
                &[30],
            ))
        })
        .unwrap();
        let second = policy.step(&next.output, next.duration_sec());
        let final_from = next.start_sec + second.commit_through_sec.unwrap();
        assert_eq!(final_from, 1.0);
        let final_decode = decode_listen_window(&buffer, final_from, 1.5, |samples| {
            assert_eq!(samples, vec![0.3; SAMPLE_RATE / 2]);
            Ok(live_decode_output(&[(0.0, 0.5, "café")], &[]))
        })
        .unwrap();
        let last = policy.finalize(&final_decode.output, final_decode.duration_sec());
        assert_live_deltas_reconstruct_text(
            [first, second, last],
            policy.name(),
            ["alpha", " beta", " café"],
        );
    }

    #[test]
    fn decode_gap_warnings_rebase_every_window_dedupe_retries_and_keep_final_loss_visible() {
        let mut out = live_decode_output(&[(0.0, 2.0, "sensitive transcript")], &[20]);
        out.dropped_windows = vec![dropped_speech(0.25, 0.75), dropped_speech(1.0, 1.5)];
        let mut decoded = DecodedListenWindow {
            output: out,
            start_sec: 42.0,
            end_sec: 44.0,
        };
        let mut warnings = DecodeGapWarnings::default();
        let first = warnings
            .observe(7, &decoded, false)
            .expect("initial loss warning");
        assert_eq!(first["timebase"], "session");
        assert_eq!(first["phase"], "step");
        assert_eq!(first["action"], "retry_retained_audio");
        assert_eq!(first["dropped_window_count"], 2);
        assert_eq!(first["dropped_windows"][0]["start_sec"], 42.25);
        assert_eq!(first["dropped_windows"][0]["end_sec"], 42.75);
        assert_eq!(first["dropped_windows"][1]["start_sec"], 43.0);
        assert_eq!(first["dropped_windows"][1]["end_sec"], 43.5);
        assert_eq!(first["dropped_windows"][0]["retried"], true);
        assert_eq!(first["dropped_windows"][0]["reason"], "no_timestamp");
        assert!(!first.to_string().contains("sensitive transcript"));
        assert!(warnings.observe(7, &decoded, false).is_none());
        decoded.output.dropped_windows[0].avg_logprob = -0.2;
        assert!(
            warnings.observe(7, &decoded, false).is_none(),
            "QC jitter is not a new gap"
        );
        decoded.output.dropped_windows[0].end_sec = 0.8;
        assert!(
            warnings.observe(7, &decoded, false).is_some(),
            "changed gap stays visible"
        );
        let last = warnings
            .observe(7, &decoded, true)
            .expect("final loss is never deduplicated away");
        assert_eq!(last["phase"], "final");
        assert_eq!(last["action"], "retained_surviving_text");
        assert!(
            warnings.observe(8, &decoded, false).is_some(),
            "new utterance owns new warnings"
        );
        let dropped = std::mem::take(&mut decoded.output.dropped_windows);
        assert!(warnings.observe(8, &decoded, false).is_none());
        decoded.output.dropped_windows = dropped;
        assert!(
            warnings.observe(8, &decoded, false).is_some(),
            "a later failure after recovery is visible"
        );
    }

    #[test]
    fn incomplete_local_agreement_hypotheses_cannot_certify_each_other_or_seed_recovery() {
        let complete = live_decode_output(
            &[(0.0, 0.5, "alpha"), (0.5, 1.0, "beta"), (1.0, 1.5, "café")],
            &[],
        );
        let mut incomplete = complete.clone();
        incomplete.segments.remove(1);
        incomplete.dropped_windows.push(dropped_speech(0.5, 1.0));
        let mut policy = LocalAgreementPolicy::new();
        assert!(policy.step(&complete, 1.5).commit_text.is_empty());
        for _ in 0..2 {
            let held = policy.step(&incomplete, 1.5);
            assert!(held.holdback && held.commit_text.is_empty());
            assert_eq!(held.commit_through_sec, None);
        }
        assert!(
            policy.step(&complete, 1.5).commit_text.is_empty(),
            "complete output needs new agreement"
        );
        assert_eq!(policy.step(&complete, 1.5).commit_text, "alpha beta café");
        let mut endpoint = EndpointCommitPolicy;
        assert!(endpoint.step(&incomplete, 1.5).holdback);
        assert_eq!(
            endpoint.finalize(&incomplete, 1.5).commit_text,
            "alpha café"
        );
    }

    #[test]
    fn time_mapping_is_exact_across_pushes_and_trims() {
        let mut b = SessionBuffer::new(cfg());
        b.push(&vec![0.0; SAMPLE_RATE * 3]); // 3 s
        assert_eq!(secs(&b), (0.0, 3.0));
        b.set_committed_through(2.0);
        let trimmed = b.trim_to_committed();
        // Trim to 2.0 - 0.2 keep-back = 1.8 s.
        assert!((trimmed - 1.8).abs() < 1e-9, "trimmed {trimmed}");
        assert!((b.session_offset_sec() - 1.8).abs() < 1e-9);
        // A window-relative timestamp re-bases exactly.
        assert!((b.session_time_of(0.5) - 2.3).abs() < 1e-9);
        b.push(&vec![0.0; SAMPLE_RATE]); // +1 s
        assert!((b.session_duration_sec() - 4.0).abs() < 1e-9);
    }

    #[test]
    fn property_random_push_trim_keeps_clock_consistent() {
        // Deterministic pseudo-random walk (no rand dep): LCG.
        let mut state: u64 = 0x1234_5678;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut b = SessionBuffer::new(cfg());
        let mut pushed: u64 = 0;
        for _ in 0..200 {
            let n = next() % (SAMPLE_RATE / 2) + 1;
            b.push(&vec![0.0; n]);
            pushed += n as u64;
            if next() % 3 == 0 {
                let commit_sec = (pushed as f64 / SAMPLE_RATE as f64) * 0.8;
                b.set_committed_through(commit_sec);
                b.trim_to_committed();
            }
            let _ = b.enforce_cap();
            // Invariant: offset + buffered == total pushed, exactly.
            let total = b.session_offset_sec() + b.buffer_sec();
            let expected = pushed as f64 / SAMPLE_RATE as f64;
            assert!(
                (total - expected).abs() < 1e-9,
                "clock drift: offset+buffer={total} expected={expected}"
            );
        }
    }

    #[test]
    fn cap_enforcement_force_trims_and_reports() {
        let mut b = SessionBuffer::new(cfg());
        b.push(&vec![0.0; SAMPLE_RATE * 15]); // 15 s > 12 s cap
        let forced = b.enforce_cap().expect("cap must force a trim");
        assert!((forced.dropped_sec - 3.0).abs() < 1e-9);
        assert!((b.buffer_sec() - 12.0).abs() < 1e-9);
        assert_eq!(b.forced_trims(), 1);
        // Under cap: no-op.
        assert!(b.enforce_cap().is_none());
    }

    #[test]
    fn keep_back_margin_is_honored() {
        let mut b = SessionBuffer::new(cfg());
        b.push(&vec![0.0; SAMPLE_RATE * 5]);
        b.set_committed_through(3.0);
        b.trim_to_committed();
        // Buffer must still start 200 ms BEFORE the committed watermark.
        assert!((b.session_offset_sec() - 2.8).abs() < 1e-9);
    }

    // ------------------------------------------------------------------
    // bd-rt-confirm-lane-3okr: confirm-lane unit tests (injected decoder,
    // no models on disk required)
    // ------------------------------------------------------------------

    #[test]
    fn committed_confidence_uses_source_segments_instead_of_delta_or_token_counts() {
        let mut first = live_decode_output(
            &[
                (0.0, 0.1, "first"),
                (0.1, 0.2, "second"),
                (0.2, 0.3, "mutable suffix"),
            ],
            &[],
        );
        first.segments[0].confidence = Some(0.2);
        first.segments[1].confidence = Some(0.8);
        first.segments[2].confidence = None;
        let mut evidence = CommittedConfidence::default();
        evidence.observe_commit(&first.segments, "first second");
        assert_eq!(evidence.mean(), Some(0.5));

        // One later segment must not receive the weight of the earlier
        // two-segment delta. The unknown mutable suffix was never evidence.
        let later = live_decode_output(&[(0.0, 0.1, "third")], &[]);
        evidence.observe_commit(&later.segments, "third");
        assert!((evidence.mean().unwrap() - 1.9 / 3.0).abs() < 1e-12);

        // Word-grain and adjacent Unicode prefixes use their actual source
        // segment confidence without rebuilding or splitting the transcript.
        for (source, committed) in [
            ("hello   world continues", "hello   world"),
            ("你好世界", "你好"),
        ] {
            let output = live_decode_output(&[(0.0, 0.5, source)], &[]);
            let mut evidence = CommittedConfidence::default();
            evidence.observe_commit(&output.segments, committed);
            assert_eq!(evidence.mean(), Some(0.9));
        }
    }

    #[test]
    fn committed_confidence_keeps_missing_or_invalid_evidence_unknown() {
        assert_eq!(CommittedConfidence::default().mean(), None);
        for confidence in [None, Some(f64::NAN), Some(-0.1), Some(1.1)] {
            let mut output = live_decode_output(&[(0.0, 0.1, "first")], &[]);
            output.segments[0].confidence = confidence;
            let mut evidence = CommittedConfidence::default();
            evidence.observe_commit(&output.segments, "first");
            assert_eq!(evidence.mean(), None);
            output.segments[0].text = "later".to_owned();
            output.segments[0].confidence = Some(0.9);
            evidence.observe_commit(&output.segments, "later");
            assert_eq!(
                evidence.mean(),
                None,
                "later evidence cannot fill a prior hole"
            );
        }
        let mut output = live_decode_output(&[(0.0, 0.1, "measured zero")], &[]);
        output.segments[0].confidence = Some(0.0);
        let mut evidence = CommittedConfidence::default();
        evidence.observe_commit(&output.segments, "measured zero");
        assert_eq!(evidence.mean(), Some(0.0));
        evidence.observe_commit(&output.segments, "untraceable text");
        assert_eq!(evidence.mean(), None);
    }

    fn fake_job(id: u32, text: &str) -> ConfirmJob {
        ConfirmJob {
            utterance_id: id,
            context_epoch: 0,
            start_sec: 0.0,
            pcm: vec![0.0; 1600],
            committed_text: text.to_owned(),
            committed_confidence: Some(0.9),
            language: Some("en".to_owned()),
        }
    }

    fn segment(text: &str) -> crate::model::TranscriptionSegment {
        crate::model::TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: None,
            text: text.to_owned(),
            speaker: None,
            confidence: Some(0.9),
        }
    }

    /// Collect lane events until `want` arrived or the deadline expired.
    fn collect(lane: &ConfirmLane, want: usize, secs: u64) -> Vec<ConfirmLaneEvent> {
        let deadline = Instant::now() + Duration::from_secs(secs);
        let mut events = Vec::new();
        while events.len() < want && Instant::now() < deadline {
            match lane.try_recv() {
                Some(event) => events.push(event),
                None => std::thread::sleep(Duration::from_millis(5)),
            }
        }
        events
    }

    #[test]
    fn confirm_lane_confirms_match_and_pins_language_and_prompt() {
        type SeenLog = std::sync::Arc<std::sync::Mutex<Vec<(Option<String>, String, String)>>>;
        let seen: SeenLog = std::sync::Arc::default();
        let seen_for_decoder = std::sync::Arc::clone(&seen);
        let decoder: QualityDecoder = Box::new(move |job, prev_confirmed, _abort| {
            seen_for_decoder.lock().expect("seen lock").push((
                job.language.clone(),
                prev_confirmed.to_owned(),
                job.committed_text.clone(),
            ));
            DecodeOutcome::Segments(vec![segment(&job.committed_text)], "fake-qm".to_owned())
        });
        let lane = ConfirmLane::spawn(4, ConfirmBackpressure::DropOldest, decoder);
        assert!(lane.submit(fake_job(1, "hello world"), &|| false));
        assert!(lane.submit(fake_job(2, "second utterance"), &|| false));
        let events = collect(&lane, 2, 5);
        let verdicts: Vec<&ConfirmVerdict> = events
            .iter()
            .filter_map(|e| match e {
                ConfirmLaneEvent::Verdict(v) => Some(v),
                _ => None,
            })
            .collect();
        assert_eq!(verdicts.len(), 2, "both utterances confirm: {events:?}");
        assert!(verdicts.iter().all(|v| v.confirmed));
        assert_eq!(verdicts[0].quality_model_id, "fake-qm");
        assert!(
            verdicts
                .iter()
                .all(|v| v.drift_confidence_delta == Some(0.0))
        );
        // Language pinning: the quality decode receives the fast lane's
        // pinned language, not a re-detection.
        let seen = seen.lock().expect("seen lock");
        assert_eq!(seen[0].0.as_deref(), Some("en"));
        assert_eq!(seen[1].0.as_deref(), Some("en"));
        // Prompt continuity: first job has no prior confirmed text; the
        // second carries the first's confirmed text.
        assert!(seen[0].1.is_empty());
        assert_eq!(seen[1].1, "hello world");
        let (_, abandoned) = lane.drain(0.05, &|| false);
        assert_eq!(abandoned, 0);
    }

    #[test]
    fn confirm_lane_uses_measured_confidence_and_preserves_measured_zero() {
        let decoder: QualityDecoder = Box::new(move |job, _, _| {
            let mut quality = segment(&job.committed_text);
            if job.utterance_id == 2 {
                quality.confidence = Some(0.0);
            }
            DecodeOutcome::Segments(vec![quality], "quality".to_owned())
        });
        let lane = ConfirmLane::spawn(2, ConfirmBackpressure::Block, decoder);
        let mut low_confidence = fake_job(1, "same words");
        low_confidence.committed_confidence = Some(0.2);
        let mut measured_zero = fake_job(2, "zero is measured evidence");
        measured_zero.committed_confidence = Some(0.0);
        assert!(lane.submit(low_confidence, &|| false));
        assert!(lane.submit(measured_zero, &|| false));
        let (events, abandoned) = lane.drain_until_idle(&|| false);
        assert_eq!(abandoned, 0);
        assert_eq!(events.len(), 2);
        let ConfirmLaneEvent::Verdict(first) = &events[0] else {
            panic!("expected a confidence correction");
        };
        assert!(!first.confirmed);
        assert_eq!(first.drift_wer, 0.0);
        assert_eq!(first.drift_edit_distance, 0);
        assert!((first.drift_confidence_delta.unwrap() - 0.7).abs() < 1e-12);
        assert_eq!(first.corrected_segments[0].confidence, Some(0.9));
        let ConfirmLaneEvent::Verdict(second) = &events[1] else {
            panic!("expected confirmation of measured zero");
        };
        assert!(second.confirmed);
        assert_eq!(second.drift_confidence_delta, Some(0.0));
    }

    #[test]
    fn unknown_confidence_preserves_text_confirmation_correction_and_recovery() {
        let prompts = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = std::sync::Arc::clone(&prompts);
        let decoder: QualityDecoder = Box::new(move |job, previous, _| {
            seen.lock().unwrap().push(previous.to_owned());
            let text = match job.utterance_id {
                3 => "corrected words",
                4 => "recovered speech",
                6 => "corrected without quality confidence",
                7 => return DecodeOutcome::Segments(Vec::new(), "quality".to_owned()),
                _ => &job.committed_text,
            };
            let mut quality = segment(text);
            if matches!(job.utterance_id, 5 | 6) {
                quality.confidence = None;
            }
            DecodeOutcome::Segments(vec![quality], "quality".to_owned())
        });
        let lane = ConfirmLane::spawn(8, ConfirmBackpressure::Block, decoder);
        for (id, text) in [
            (1, "trusted words"),
            (2, "missing fast metadata"),
            (3, "wrong words"),
            (4, ""),
            (5, "missing quality metadata"),
            (6, "another wrong result"),
            (7, "fast hallucination"),
            (8, "later healthy utterance"),
        ] {
            let mut job = fake_job(id, text);
            if matches!(id, 2..=4) {
                job.committed_confidence = None;
            }
            assert!(lane.submit(job, &|| false));
        }
        let (events, abandoned) = lane.drain_until_idle(&|| false);
        assert_eq!(abandoned, 0);
        assert_eq!(events.len(), 8);
        for (index, event) in events.iter().enumerate() {
            let ConfirmLaneEvent::Verdict(verdict) = event else {
                panic!("unknown confidence must not discard a complete text verdict");
            };
            let id = index as u32 + 1;
            assert_eq!(verdict.utterance_id, id);
            assert_eq!(verdict.confirmed, matches!(id, 1 | 2 | 5 | 8));
            assert_eq!(
                verdict.drift_confidence_delta,
                matches!(id, 1 | 8).then_some(0.0)
            );
        }
        let seen = prompts.lock().unwrap();
        assert_eq!(seen[2], "missing fast metadata");
        assert_eq!(seen[3], "corrected words");
        assert_eq!(seen[4], "recovered speech");
        assert_eq!(seen[6], "corrected without quality confidence");
        assert!(
            seen[7].is_empty(),
            "confirmed silence clears carried speech"
        );
        drop(seen);

        // The robot boundary retains the distinction between unknown drift
        // and a measured match, while both kinds retire pending jobs.
        let mut pending = (1..=8).map(|id| (id, Instant::now())).collect();
        let mut seq = 0;
        let mut emitted = Vec::new();
        let mut stats = ListenSessionStats::default();
        let mut lag = ListenLatencySummary::default();
        let mut warnings = Vec::new();
        for event in events {
            handle_confirm_event(
                event,
                "confidence-session",
                &mut seq,
                &|| "2026-12-07T00:00:00Z".to_owned(),
                &mut |value| {
                    emitted.push(value);
                    Ok(())
                },
                &mut stats,
                &mut lag,
                &mut pending,
                &mut None,
                &mut warnings,
            )
            .expect("confidence availability is advisory metadata");
        }
        assert!(pending.is_empty());
        assert!(warnings.is_empty());
        assert_eq!(stats.confirmations_emitted, 4);
        assert_eq!(stats.corrections_emitted, 4);
        assert_eq!(emitted[0]["drift"]["confidence_delta"], 0.0);
        for event in &emitted[1..7] {
            assert!(event["drift"]["confidence_delta"].is_null());
        }
        assert_eq!(emitted[3]["segments"][0]["text"], "recovered speech");
        assert_eq!(emitted[6]["segments"], serde_json::json!([]));
    }

    #[test]
    fn capture_gap_quality_prompt_does_not_cross_queued_context_epochs() {
        let prompts = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed = std::sync::Arc::clone(&prompts);
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let decoder: QualityDecoder = Box::new(move |job, previous, _abort| {
            observed
                .lock()
                .unwrap()
                .push((job.utterance_id, previous.to_owned()));
            if job.utterance_id == 1 {
                started_tx.send(()).unwrap();
                release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            DecodeOutcome::Segments(
                vec![segment(&job.committed_text)],
                "injected-quality".to_owned(),
            )
        });
        let lane = ConfirmLane::spawn(4, ConfirmBackpressure::Block, decoder);
        assert!(lane.submit(fake_job(1, "old in flight"), &|| false));
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(lane.submit(fake_job(2, "old queued"), &|| false));
        let mut first_after = fake_job(3, "new first");
        first_after.context_epoch = 1;
        let mut second_after = fake_job(4, "new second");
        second_after.context_epoch = 1;
        assert!(lane.submit(first_after, &|| false));
        assert!(lane.submit(second_after, &|| false));
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let (events, abandoned) = lane.drain_until_idle(&|| Instant::now() >= deadline);
        assert_eq!(abandoned, 0);
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, ConfirmLaneEvent::Verdict(_)))
                .count(),
            4
        );
        assert_eq!(
            *prompts.lock().unwrap(),
            vec![
                (1, String::new()),
                (2, "old in flight".to_owned()),
                (3, String::new()),
                (4, "new first".to_owned()),
            ]
        );
    }

    #[test]
    fn quality_decode_parameters_honor_no_context_without_disabling_vocabulary() {
        use crate::native_engine::decode::AudioCtxPolicy;
        use crate::native_engine::tokenizer::CustomVocabulary;

        let mut job = fake_job(1, "current utterance");
        job.language = Some("ja".to_owned());
        let vocabulary = CustomVocabulary::new(vec!["Kubernetes".to_owned()], 3.0).unwrap();
        for (carry_prompt, previous, expected_prompt) in [
            (true, "previous utterance", Some("previous utterance")),
            (false, "previous utterance", None),
            (true, "", None),
            (false, "", None),
        ] {
            let params =
                confirm_decode_params(&job, previous, carry_prompt, true, Some(&vocabulary), 3);
            assert!(params.translate);
            assert_eq!(params.initial_prompt.as_deref(), expected_prompt);
            assert_eq!(params.custom_vocab.as_ref(), Some(&vocabulary));
            assert_eq!(params.language.as_deref(), Some("ja"));
            assert!(params.timestamps && params.bypass_transcript_cache);
            assert_eq!(params.audio_ctx, AudioCtxPolicy::Full);
            assert_eq!(params.n_threads, 3);
        }
        let defaults = confirm_decode_params(&job, "previous utterance", true, false, None, 1);
        assert!(!defaults.translate);
        assert!(defaults.custom_vocab.is_none());
        assert_eq!(
            defaults.initial_prompt.as_deref(),
            Some("previous utterance")
        );
    }

    #[test]
    fn incomplete_quality_decode_cannot_replace_fast_text_or_poison_later_confirmation() {
        let prompts = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = std::sync::Arc::clone(&prompts);
        let decoder: QualityDecoder = Box::new(move |job, previous, _abort| {
            seen.lock()
                .unwrap()
                .push((job.utterance_id, previous.to_owned()));
            let mut output = live_decode_output(&[], &[]);
            output.segments = vec![segment(&job.committed_text)];
            if job.utterance_id == 2 {
                output.segments[0].text = "surviving fragment".to_owned();
                output.dropped_windows.push(dropped_speech(1.0, 2.0));
            }
            // Exercise the same conversion used after real native inference.
            DecodeOutcome::from_native_output(output, "fake-qm".to_owned())
        });
        let lane = ConfirmLane::spawn(4, ConfirmBackpressure::Block, decoder);
        assert!(lane.submit(fake_job(1, "trusted prior text"), &|| false));
        let mut damaged = fake_job(2, "fast words must survive");
        damaged.start_sec = 30.0;
        damaged.pcm = vec![0.0; SAMPLE_RATE * 3];
        assert!(lane.submit(damaged, &|| false));
        assert!(lane.submit(fake_job(3, "later utterance"), &|| false));
        let (events, abandoned) = lane.drain_until_idle(&|| false);
        assert_eq!(abandoned, 0);
        let verdicts: Vec<&ConfirmVerdict> = events
            .iter()
            .filter_map(|event| match event {
                ConfirmLaneEvent::Verdict(verdict) => Some(verdict),
                _ => None,
            })
            .collect();
        assert_eq!(
            verdicts.iter().map(|v| v.utterance_id).collect::<Vec<_>>(),
            vec![1, 3]
        );
        assert!(verdicts.iter().all(|verdict| verdict.confirmed));
        let warnings: Vec<(&str, &serde_json::Value)> = events
            .iter()
            .filter_map(|event| match event {
                ConfirmLaneEvent::Warning { reason, detail } => Some((reason.as_str(), detail)),
                _ => None,
            })
            .collect();
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].0, "confirm_decode_incomplete");
        assert_eq!(warnings[0].1["utterance_id"], 2);
        assert_eq!(warnings[0].1["action"], "kept_fast_transcript");
        assert_eq!(warnings[0].1["dropped_windows"][0]["start_sec"], 31.0);
        assert_eq!(warnings[0].1["dropped_windows"][0]["end_sec"], 32.0);
        assert!(!warnings[0].1.to_string().contains("surviving fragment"));
        assert!(!warnings[0].1.to_string().contains("fast words"));
        let seen = prompts.lock().unwrap();
        assert_eq!(seen[1].1, "trusted prior text");
        assert_eq!(seen[2].1, "trusted prior text");
    }

    #[test]
    fn empty_first_window_quality_gap_never_retracts_fast_words() {
        for reason in ["window_closed_no_timestamp", "window_emitted_no_text"] {
            let decoder: QualityDecoder = Box::new(move |job, previous, _abort| {
                let mut output = live_decode_output(&[], &[]);
                if job.utterance_id == 1 {
                    output
                        .dropped_windows
                        .push(crate::native_engine::decode::DroppedWindow {
                            start_sec: 0.0,
                            end_sec: 0.75,
                            reason,
                            no_speech_prob: 0.1,
                            avg_logprob: -0.25,
                            retried: false,
                        });
                } else {
                    assert!(
                        previous.is_empty(),
                        "missing quality text must not seed context"
                    );
                    output.segments = vec![segment(&job.committed_text)];
                }
                DecodeOutcome::from_native_output(output, "fake-qm".to_owned())
            });
            let lane = ConfirmLane::spawn(2, ConfirmBackpressure::Block, decoder);
            let mut first = fake_job(1, "fast words must survive an empty quality result");
            first.start_sec = 42.125;
            first.pcm = vec![0.0; SAMPLE_RATE * 3 / 4];
            assert!(lane.submit(first, &|| false));
            assert!(lane.submit(fake_job(2, "later words"), &|| false));
            let (events, abandoned) = lane.drain_until_idle(&|| false);
            assert_eq!(abandoned, 0);
            let verdicts: Vec<_> = events
                .iter()
                .filter_map(|event| match event {
                    ConfirmLaneEvent::Verdict(verdict) => Some(verdict),
                    _ => None,
                })
                .collect();
            assert_eq!(
                verdicts.len(),
                1,
                "the incomplete first pass must emit no replacement"
            );
            assert_eq!(verdicts[0].utterance_id, 2);
            assert!(verdicts[0].confirmed);
            let warnings: Vec<_> = events
                .iter()
                .filter_map(|event| match event {
                    ConfirmLaneEvent::Warning { reason, detail } => Some((reason, detail)),
                    _ => None,
                })
                .collect();
            assert_eq!(warnings.len(), 1);
            assert_eq!(warnings[0].0, "confirm_decode_incomplete");
            assert_eq!(warnings[0].1["utterance_id"], 1);
            assert_eq!(warnings[0].1["action"], "kept_fast_transcript");
            let gap = &warnings[0].1["dropped_windows"][0];
            assert_eq!(gap["start_sec"], 42.125);
            assert_eq!(gap["end_sec"], 42.875);
            assert_eq!(gap["reason"], reason);
            assert!(!warnings[0].1.to_string().contains("fast words"));
        }
    }

    #[test]
    fn confirm_lane_corrects_beyond_wer_tolerance() {
        let decoder: QualityDecoder = Box::new(move |_job, _prev, _abort| {
            let mut quality = segment(
                "the quick brown fox jumps over the lazy dog and then \
                 keeps running far beyond every expectation",
            );
            quality.start_sec = Some(0.125);
            quality.end_sec = Some(1.25);
            quality.speaker = Some("SPEAKER_02".to_owned());
            quality.confidence = Some(0.9);
            DecodeOutcome::Segments(vec![quality], "fake-qm".to_owned())
        });
        let lane = ConfirmLane::spawn(4, ConfirmBackpressure::DropOldest, decoder);
        let mut buffer = SessionBuffer::new(SessionBufferConfig {
            max_buffer_sec: 2.0,
            ..cfg()
        });
        buffer.push(&vec![0.1; SAMPLE_RATE * 8]);
        buffer.enforce_cap().expect("trim earlier session audio");
        let job = ConfirmJob::from_buffer(
            &buffer,
            7,
            6.5,
            8.0,
            "hello",
            Some(0.9),
            &Some("en".to_owned()),
        )
        .expect("complete later utterance remains buffered");
        assert!(lane.submit(job, &|| false));
        let events = collect(&lane, 1, 5);
        assert_eq!(events.len(), 1, "expected exactly one event: {events:?}");
        match &events[0] {
            ConfirmLaneEvent::Verdict(v) => {
                assert!(!v.confirmed, "divergent text must correct");
                assert_eq!(v.utterance_id, 7);
                assert_eq!(v.corrected_segments[0].start_sec, Some(6.625));
                assert_eq!(v.corrected_segments[0].end_sec, Some(7.75));
                assert_eq!(
                    v.corrected_segments[0].speaker.as_deref(),
                    Some("SPEAKER_02")
                );
                assert_eq!(v.corrected_segments[0].confidence, Some(0.9));
                assert!(
                    v.drift_wer > 0.1,
                    "wer drift {} must exceed tolerance",
                    v.drift_wer
                );
            }
            other => panic!("expected verdict, got {other:?}"),
        }
    }

    #[test]
    fn confirm_lane_rejects_invalid_quality_times_without_advancing_prompt() {
        let prompts = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = std::sync::Arc::clone(&prompts);
        let decoder: QualityDecoder = Box::new(move |job, previous, _abort| {
            seen.lock().unwrap().push(previous.to_owned());
            let mut quality = segment(&job.committed_text);
            if job.utterance_id == 1 {
                quality.start_sec = Some(f64::NAN);
            }
            DecodeOutcome::Segments(vec![quality], "fake-qm".to_owned())
        });
        let lane = ConfirmLane::spawn(2, ConfirmBackpressure::Block, decoder);
        assert!(lane.submit(
            fake_job(1, "invalid timing must not enter the prompt"),
            &|| false
        ));
        assert!(lane.submit(fake_job(2, "valid next utterance"), &|| false));
        let events = collect(&lane, 2, 5);
        assert_eq!(events.len(), 2);
        assert!(matches!(
            &events[0],
            ConfirmLaneEvent::Warning { reason, detail }
                if reason == "confirm_job_failed" && detail["utterance_id"] == 1
        ));
        assert!(matches!(
            &events[1],
            ConfirmLaneEvent::Verdict(verdict) if verdict.confirmed && verdict.utterance_id == 2
        ));
        assert_eq!(*prompts.lock().unwrap(), vec![String::new(), String::new()]);
    }

    #[test]
    fn queue_bound_drops_oldest_with_warning_event() {
        // The bound counts QUEUED jobs; the one the worker is decoding is no
        // longer queued. Which jobs drop therefore depends on what the worker
        // has taken, so the test fixes that state instead of racing the
        // worker thread's start (bd-listen-queue-bound-flake-5c69): the
        // worker takes job 1 and holds it in decode until released.
        let (started_tx, started_rx) = std::sync::mpsc::channel::<u32>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let decoder: QualityDecoder = Box::new(move |job, _prev, _abort| {
            let _ = started_tx.send(job.utterance_id);
            if job.utterance_id == 1 {
                release_rx.recv().expect("the test releases job 1");
            }
            DecodeOutcome::Segments(vec![segment(&job.committed_text)], "fake-qm".to_owned())
        });
        let lane = ConfirmLane::spawn(4, ConfirmBackpressure::DropOldest, decoder);
        assert!(lane.submit(fake_job(1, "text"), &|| false));
        assert_eq!(
            started_rx.recv_timeout(Duration::from_secs(30)),
            Ok(1),
            "the worker takes job 1"
        );
        // Job 1 in flight, queue empty: 2-5 fill the bound of 4, then 6 and 7
        // each push out the oldest queued job.
        for id in 2..=7 {
            assert!(lane.submit(fake_job(id, "text"), &|| false));
        }
        release_tx.send(()).expect("worker alive");
        let events = collect(&lane, 7, 30);
        let dropped: Vec<u32> = events
            .iter()
            .filter_map(|e| match e {
                ConfirmLaneEvent::DroppedOldest {
                    utterance_id,
                    queue_bound,
                } => {
                    assert_eq!(*queue_bound, 4);
                    Some(*utterance_id)
                }
                _ => None,
            })
            .collect();
        assert_eq!(dropped, vec![2, 3], "oldest unconfirmed jobs drop first");
        assert_eq!(verdict_ids(&events), vec![1, 4, 5, 6, 7]);
        // Wait for the worker to go idle (no wall-clock budget to race; the
        // deadline only turns a hang into a failure).
        let give_up = Instant::now() + Duration::from_secs(30);
        let (_, abandoned) = lane.drain_until_idle(&|| Instant::now() >= give_up);
        assert_eq!(abandoned, 0);
    }

    fn verdict_ids(events: &[ConfirmLaneEvent]) -> Vec<u32> {
        events
            .iter()
            .filter_map(|e| match e {
                ConfirmLaneEvent::Verdict(v) => Some(v.utterance_id),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn backpressure_blocks_only_for_unlimited_unpaced_file_replay() {
        let replay = |realtime_pace| ListenSource::FileReplay {
            path: std::path::PathBuf::from("fixture.wav"),
            realtime_pace,
        };
        assert_eq!(
            ConfirmBackpressure::for_session(&replay(false), 0.0),
            ConfirmBackpressure::Block
        );
        for max_seconds in [0.0, 1.0] {
            for source in [
                replay(true),
                ListenSource::TtyAudio {
                    require_session_close: false,
                },
                ListenSource::StdinPcm {
                    format: crate::capture::PcmFormat::S16le,
                    sample_rate: 16_000,
                    channels: 1,
                },
                ListenSource::Mic {
                    device: None,
                    backend: CaptureBackend::Auto,
                },
            ] {
                assert_eq!(
                    ConfirmBackpressure::for_session(&source, max_seconds),
                    ConfirmBackpressure::DropOldest
                );
            }
        }
        assert_eq!(
            ConfirmBackpressure::for_session(&replay(false), 1.0),
            ConfirmBackpressure::DropOldest
        );
    }

    #[test]
    fn timed_replay_confirmation_admission_does_not_wait_for_a_saturated_worker() {
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (stopped_tx, stopped_rx) = std::sync::mpsc::channel();
        let decoder: QualityDecoder = Box::new(move |_job, _previous, abort| {
            started_tx.send(()).unwrap();
            while !abort() {
                std::thread::sleep(Duration::from_millis(5));
            }
            stopped_tx.send(()).unwrap();
            DecodeOutcome::Aborted
        });
        let source = ListenSource::FileReplay {
            path: "injected.wav".into(),
            realtime_pace: false,
        };
        let lane = ConfirmLane::spawn(1, ConfirmBackpressure::for_session(&source, 1.0), decoder);
        assert!(lane.submit(fake_job(1, "in flight"), &|| false));
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(lane.submit(fake_job(2, "queued"), &|| false));

        // The quality decoder cannot complete. Admission must replace the
        // queued job without waiting for this emergency test cancellation.
        let deadline = Instant::now() + Duration::from_millis(100);
        assert!(lane.submit(fake_job(3, "newest"), &|| Instant::now() >= deadline));
        assert!(matches!(
            lane.try_recv(),
            Some(ConfirmLaneEvent::DroppedOldest {
                utterance_id: 2,
                queue_bound: 1,
            })
        ));
        let (events, abandoned) = lane.drain(0.0, &|| false);
        assert_eq!(abandoned, 2);
        assert!(events.is_empty());
        stopped_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("bounded drain must cancel the active decoder");
    }

    #[test]
    fn timed_replay_drains_quality_with_a_bound_at_eof_and_capture_deadline() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct IdleReplay {
            eof: bool,
            stopped: Arc<AtomicBool>,
        }

        impl crate::capture::CaptureSource for IdleReplay {
            fn sample_rate(&self) -> u32 {
                SAMPLE_RATE as u32
            }

            fn channels(&self) -> u16 {
                1
            }

            fn read(
                &mut self,
                _out: &mut [f32],
                _max_wait: Duration,
            ) -> FwResult<crate::capture::CaptureRead> {
                let ended = self.eof || self.stopped.load(Ordering::Acquire);
                if !ended {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Ok(crate::capture::CaptureRead {
                    frames: 0,
                    ended,
                    overrun_frames_dropped: 0,
                    discontinuity: None,
                })
            }

            fn stop(&mut self) -> FwResult<()> {
                self.stopped.store(true, Ordering::Release);
                Ok(())
            }
        }

        for eof in [true, false] {
            let config = ListenConfig {
                max_seconds: if eof { 60.0 } else { 0.02 },
                confirm_drain_sec: 0.01,
                ..capture_gap_config()
            };
            let (started_tx, started_rx) = std::sync::mpsc::channel();
            let (stopped_tx, stopped_rx) = std::sync::mpsc::channel();
            let decoder: QualityDecoder = Box::new(move |_job, _previous, abort| {
                started_tx.send(()).unwrap();
                while !abort() {
                    std::thread::sleep(Duration::from_millis(5));
                }
                stopped_tx.send(()).unwrap();
                DecodeOutcome::Aborted
            });
            // Inject a blocking lane deliberately: terminal safety must not
            // depend only on selecting the correct admission policy at startup.
            let lane = ConfirmLane::spawn(1, ConfirmBackpressure::Block, decoder);
            assert!(lane.submit(fake_job(1, "in flight"), &|| false));
            started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(lane.submit(fake_job(2, "queued"), &|| false));
            let capture_stopped = Arc::new(AtomicBool::new(false));
            let mut prepared = prepared_capture_fixture(16_000, vec![]);
            prepared.capture.0 = Box::new(IdleReplay {
                eof,
                stopped: Arc::clone(&capture_stopped),
            });
            prepared.confirm_label = Some("injected-quality".to_owned());
            prepared.confirm_lane = Some(lane);
            let mut events = Vec::new();
            let emergency_deadline = Instant::now() + Duration::from_secs(2);
            let interrupted = run_prepared_listen_session(
                &config,
                &mut |event| {
                    events.push(event);
                    Ok(())
                },
                &|| Instant::now() >= emergency_deadline,
                prepared,
                &mut |_, _, _| panic!("silent capture must not invoke fast decoding"),
            )
            .unwrap();
            assert!(
                !interrupted,
                "timed replay waited for emergency cancellation"
            );
            assert!(capture_stopped.load(Ordering::Acquire));
            stopped_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("terminal drain must stop the quality worker");
            let warning = events
                .iter()
                .find(|event| event["reason"] == "confirm_drain_timeout")
                .expect("unfinished quality work must be reported");
            assert_eq!(warning["detail"]["drain"], "bounded");
            assert_eq!(warning["detail"]["abandoned_utterances"], 2);
            assert_eq!(warning["detail"]["drain_sec"], 0.01);
            let terminal = events.last().unwrap();
            assert_eq!(terminal["event"], "listen.session_stats");
            assert_eq!(terminal["final"], true);
            assert!(
                events
                    .iter()
                    .all(|event| event["event"] != "transcript.confirm")
            );
        }
    }

    #[test]
    fn capture_timeouts_cannot_confirm_a_hypothesis_against_the_same_audio() {
        let mut steps = LiveStepSchedule::default();
        let ms = Duration::from_millis;
        let mut buffer = SessionBuffer::new(cfg());
        buffer.push(&[0.3; 1_600]);
        assert!(steps.due(ms(0), buffer.end_sample()));
        steps.advance(ms(0), buffer.end_sample(), 300);

        // A stalled pipe can time out repeatedly while the VAD stays open.
        // It should sleep for capture and never ask for an identical decode.
        for time in [300, 600, 900] {
            assert!(!steps.due(ms(time), buffer.end_sample()));
            assert_eq!(steps.capture_wait(ms(time), buffer.end_sample()), ms(100));
        }
        buffer.push(&[0.0; 160]); // silence is real new audio
        assert!(steps.due(ms(901), buffer.end_sample()));
        steps.advance(ms(901), buffer.end_sample(), 300);

        // New audio arriving early still gets decoded at the deadline,
        // even if the subsequent read itself supplied zero frames.
        buffer.push(&[0.4; 160]);
        assert_eq!(steps.capture_wait(ms(1_200), buffer.end_sample()), ms(1));
        assert!(!steps.due(ms(1_200), buffer.end_sample()));
        assert!(steps.due(ms(1_201), buffer.end_sample()));
    }

    #[test]
    fn unpaced_replay_steps_follow_delivered_fixture_audio_regardless_of_host_speed() {
        use crate::capture::{CaptureSource, FixtureCaptureSource};

        let source = ListenSource::FileReplay {
            path: "fixture.wav".into(),
            realtime_pace: false,
        };
        let run = |wall_per_read: Duration| {
            let mut input =
                FixtureCaptureSource::new_unpaced(vec![0.25; 16_000], 16_000, 1, 1_600).unwrap();
            let mut pcm = [0.0; 1_600];
            let mut wall = Duration::ZERO;
            let mut frames = 0;
            let mut schedule = LiveStepSchedule::default();
            let mut step_frames = Vec::new();
            loop {
                let read = input.read(&mut pcm, Duration::ZERO).unwrap();
                frames += read.frames;
                wall += wall_per_read;
                let elapsed = source.step_elapsed(wall, frames as f64 / 16_000.0);
                if schedule.due(elapsed, frames as u64) {
                    step_frames.push(frames);
                    schedule.advance(elapsed, frames as u64, 300);
                }
                if read.ended {
                    break;
                }
            }
            step_frames
        };
        let expected = vec![1_600, 6_400, 11_200, 16_000];
        assert_eq!(run(Duration::ZERO), expected);
        assert_eq!(run(Duration::from_secs(3)), expected);
    }

    #[test]
    fn real_time_sources_keep_wall_clock_step_throttling() {
        for source in [
            ListenSource::TtyAudio {
                require_session_close: true,
            },
            ListenSource::Mic {
                device: None,
                backend: CaptureBackend::Auto,
            },
            ListenSource::StdinPcm {
                format: crate::capture::PcmFormat::S16le,
                sample_rate: 16_000,
                channels: 1,
            },
            ListenSource::FileReplay {
                path: "fixture.wav".into(),
                realtime_pace: true,
            },
        ] {
            let wall = Duration::from_millis(100);
            assert_eq!(source.step_elapsed(wall, 5.0), wall);
            assert_eq!(source.step_elapsed(wall, 0.0), wall);
        }
    }

    #[test]
    fn block_backpressure_confirms_every_job_and_drains_past_the_bounded_budget() {
        // Slow quality lane + bound 1: drop-oldest would shed most of these,
        // and a 50 ms bounded drain would abandon the tail.
        let decoder: QualityDecoder = Box::new(move |job, _prev, _abort| {
            std::thread::sleep(Duration::from_millis(40));
            DecodeOutcome::Segments(vec![segment(&job.committed_text)], "fake-qm".to_owned())
        });
        let lane = ConfirmLane::spawn(1, ConfirmBackpressure::Block, decoder);
        for id in 1..=5 {
            assert!(lane.submit(fake_job(id, "text"), &|| false));
        }
        let (events, abandoned) = lane.drain_until_idle(&|| false);
        assert_eq!(abandoned, 0);
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, ConfirmLaneEvent::DroppedOldest { .. })),
            "block backpressure must never drop work: {events:?}"
        );
        assert_eq!(verdict_ids(&events), vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn drain_until_idle_stops_when_cancelled() {
        let decoder: QualityDecoder = Box::new(move |_job, _prev, abort| {
            while !abort() {
                std::thread::sleep(Duration::from_millis(5));
            }
            DecodeOutcome::Aborted
        });
        let lane = ConfirmLane::spawn(4, ConfirmBackpressure::Block, decoder);
        assert!(lane.submit(fake_job(1, "never finishes"), &|| false));
        let started = Instant::now();
        let (events, abandoned) =
            lane.drain_until_idle(&|| started.elapsed() > Duration::from_millis(100));
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(abandoned, 1);
        assert!(verdict_ids(&events).is_empty());
    }

    #[test]
    fn block_backpressure_observes_cancellation_without_a_queue_notification() {
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let decoder: QualityDecoder = Box::new(move |_job, _prev, abort| {
            started_tx.send(()).expect("test receiver alive");
            while !abort() {
                std::thread::sleep(Duration::from_millis(5));
            }
            DecodeOutcome::Aborted
        });
        let lane = ConfirmLane::spawn(1, ConfirmBackpressure::Block, decoder);
        assert!(lane.submit(fake_job(1, "in flight"), &|| false));
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker started");
        assert!(lane.submit(fake_job(2, "queued"), &|| false));

        // The first cancellation check permits a wait. The second cancels,
        // without the decoder completing or notifying the queue condvar.
        let polls = std::cell::Cell::new(0);
        let started = Instant::now();
        assert!(!lane.submit(fake_job(3, "must not enqueue"), &|| {
            let previous = polls.replace(polls.get() + 1);
            previous > 0
        }));
        assert!(polls.get() >= 2);
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(lane.depth.load(std::sync::atomic::Ordering::Acquire), 2);
        let (_, abandoned) = lane.drain(60.0, &|| true);
        assert_eq!(abandoned, 2);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "cancelled drain waited its full budget"
        );
    }

    #[test]
    fn confirm_drain_keeps_verdict_published_at_cancellation_boundary() {
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let decoder: QualityDecoder = Box::new(move |job, _prev, _abort| {
            release_rx.recv().expect("release final decode");
            DecodeOutcome::Segments(vec![segment(&job.committed_text)], "fake-qm".to_owned())
        });
        let lane = ConfirmLane::spawn(1, ConfirmBackpressure::Block, decoder);
        assert!(lane.submit(fake_job(1, "finished at cancellation"), &|| false));
        let (events, abandoned) = lane.drain_until_idle(&|| {
            // Finish real worker processing after drain's initial channel
            // sweep and nonzero-depth observation, but before shutdown.
            release_tx.send(()).expect("worker waiting for release");
            let deadline = Instant::now() + Duration::from_secs(5);
            while lane.depth.load(std::sync::atomic::Ordering::Acquire) != 0 {
                assert!(
                    Instant::now() < deadline,
                    "worker did not publish completion"
                );
                std::thread::yield_now();
            }
            true
        });
        assert_eq!(abandoned, 0);
        assert_eq!(
            verdict_ids(&events),
            vec![1],
            "completed verdict was lost at shutdown"
        );
    }

    struct ConfirmWorkerLifetime(std::sync::mpsc::Sender<()>);

    impl Drop for ConfirmWorkerLifetime {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }

    #[test]
    fn dropping_idle_confirm_lane_releases_the_worker_and_loaded_state() {
        let (released_tx, released_rx) = std::sync::mpsc::channel();
        let lifetime = ConfirmWorkerLifetime(released_tx);
        let decoder: QualityDecoder = Box::new(move |job, _prev, _abort| {
            let _keep_alive = &lifetime;
            DecodeOutcome::Segments(vec![segment(&job.committed_text)], "fake-qm".to_owned())
        });
        let lane = ConfirmLane::spawn(1, ConfirmBackpressure::DropOldest, decoder);
        // This is the same cleanup path as a failed session_start emitter:
        // no job was ever submitted and the normal drain was never reached.
        drop(lane);
        released_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("idle worker and its model state were stranded after owner exit");
    }

    #[test]
    fn dropping_busy_confirm_lane_cancels_inference_and_discards_queued_audio() {
        let (released_tx, released_rx) = std::sync::mpsc::channel();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let worker_calls = std::sync::Arc::clone(&calls);
        let lifetime = ConfirmWorkerLifetime(released_tx);
        let decoder: QualityDecoder = Box::new(move |_job, _prev, abort| {
            let _keep_alive = &lifetime;
            worker_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            started_tx.send(()).expect("test receiver alive");
            while !abort() {
                std::thread::sleep(Duration::from_millis(5));
            }
            DecodeOutcome::Aborted
        });
        let lane = ConfirmLane::spawn(1, ConfirmBackpressure::DropOldest, decoder);
        assert!(lane.submit(fake_job(1, "in flight"), &|| false));
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker started");
        assert!(lane.submit(fake_job(2, "queued"), &|| false));
        // A capture or stdout failure exits without the terminal drain.
        drop(lane);
        released_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("active inference never observed owner cancellation");
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn confirm_failures_retire_pending_latency_tracking() {
        let mut pending = std::collections::HashMap::from([
            (1, Instant::now()),
            (2, Instant::now()),
            (3, Instant::now()),
        ]);
        let mut seq = 0;
        let mut emitted = Vec::new();
        let mut stats = ListenSessionStats::default();
        let mut lag = ListenLatencySummary::default();
        let mut warnings = Vec::new();
        for (reason, detail, remaining) in [
            (
                "confirm_job_failed",
                serde_json::json!({"utterance_id": 1}),
                2,
            ),
            (
                "confirm_decode_incomplete",
                serde_json::json!({"utterance_id": 2}),
                1,
            ),
            (
                "confirm_worker_failed",
                serde_json::json!({"utterance_id": 3}),
                0,
            ),
        ] {
            handle_confirm_event(
                ConfirmLaneEvent::Warning {
                    reason: reason.to_owned(),
                    detail,
                },
                "failed-confirm-session",
                &mut seq,
                &|| "2026-11-30T00:00:00Z".to_owned(),
                &mut |value| {
                    emitted.push(value);
                    Ok(())
                },
                &mut stats,
                &mut lag,
                &mut pending,
                &mut None,
                &mut warnings,
            )
            .expect("failure warning remains observable");
            assert_eq!(pending.len(), remaining);
        }
        assert_eq!(emitted.len(), 3);
        assert_eq!(
            warnings,
            vec![
                "confirm_job_failed",
                "confirm_decode_incomplete",
                "confirm_worker_failed"
            ]
        );
        assert!(
            lag.is_empty(),
            "failed work must not masquerade as confirmed latency"
        );
    }

    #[test]
    fn block_backpressure_never_strands_the_producer_when_the_worker_dies() {
        let decoder: QualityDecoder = Box::new(move |_job, _prev, _abort| {
            panic!("simulated quality-lane crash");
        });
        let lane = ConfirmLane::spawn(1, ConfirmBackpressure::Block, decoder);
        // The first job crashes the worker; later submissions must return
        // (refused) instead of waiting on a lane with no consumer.
        for id in 1..=3 {
            lane.submit(fake_job(id, "text"), &|| false);
        }
        let (events, abandoned) = lane.drain_until_idle(&|| false);
        assert!(verdict_ids(&events).is_empty());
        assert_eq!(abandoned, 0, "failed work is reported by the warning");
        assert_eq!(events.len(), 1, "one visible lane failure: {events:?}");
        assert!(
            matches!(&events[0], ConfirmLaneEvent::Warning { reason, .. }
            if reason == "confirm_worker_failed")
        );
        assert!(!lane.submit(fake_job(4, "after crash"), &|| false));
    }

    #[test]
    fn explicit_missing_quality_model_warns_once_and_keeps_fast_transcript() {
        let missing =
            std::env::temp_dir().join(format!("fw-missing-confirm-{}.bin", uuid::Uuid::new_v4()));
        let spec = missing.to_string_lossy().into_owned();
        assert!(!missing.exists());
        for backpressure in [ConfirmBackpressure::DropOldest, ConfirmBackpressure::Block] {
            let selected =
                resolve_confirm_lane(&QualityModelSetting::Explicit(spec.clone()), "tiny.en")
                    .expect("an explicit missing model must reach the lazy-load warning path");
            assert_eq!(selected, spec);
            let decoder: QualityDecoder = Box::new(move |_job, _previous, is_abort| {
                match resolve_listen_model_source(&selected, is_abort) {
                    Err(FwError::Cancelled(_)) => DecodeOutcome::Aborted,
                    Err(error) => DecodeOutcome::Unavailable(error.to_string()),
                    Ok(_) => panic!("a nonexistent explicit path must not resolve"),
                }
            });
            let lane = ConfirmLane::spawn(2, backpressure, decoder);
            assert!(lane.submit(fake_job(1, "fast words remain"), &|| false));
            let events = collect(&lane, 1, 5);
            assert_eq!(events.len(), 1, "one warning, no verdict or retraction");
            assert!(matches!(
                &events[0],
                ConfirmLaneEvent::Warning { reason, detail }
                    if reason == "quality_model_unavailable"
                        && detail["detail"].as_str().is_some_and(|message| !message.is_empty())
            ));
            // Observe the worker's idle publication before testing refusal:
            // drain() itself shuts a lane down and would mask this guarantee.
            let deadline = Instant::now() + Duration::from_secs(5);
            while lane.depth.load(std::sync::atomic::Ordering::Acquire) != 0
                && Instant::now() < deadline
            {
                std::thread::yield_now();
            }
            assert_eq!(lane.depth.load(std::sync::atomic::Ordering::Acquire), 0);
            assert!(!lane.submit(fake_job(2, "later fast words"), &|| false));
            let (extra, abandoned) = lane.drain(0.05, &|| false);
            assert_eq!(abandoned, 0, "a disabled lane must not leave phantom jobs");
            assert!(
                extra.is_empty(),
                "disabled lane must not emit later verdicts"
            );
        }
    }

    #[test]
    fn quality_model_unavailable_disables_lane_without_killing_it() {
        let decoder: QualityDecoder = Box::new(move |_job, _prev, _abort| {
            DecodeOutcome::Unavailable("package not installed".to_owned())
        });
        let lane = ConfirmLane::spawn(4, ConfirmBackpressure::DropOldest, decoder);
        assert!(lane.submit(fake_job(1, "one"), &|| false));
        lane.submit(fake_job(2, "two"), &|| false);
        let events = collect(&lane, 1, 5);
        let warnings: Vec<(&str, &serde_json::Value)> = events
            .iter()
            .filter_map(|e| match e {
                ConfirmLaneEvent::Warning { reason, detail } => Some((reason.as_str(), detail)),
                _ => None,
            })
            .collect();
        assert_eq!(warnings.len(), 1, "exactly one unavailable warning");
        assert_eq!(warnings[0].0, "quality_model_unavailable");
        // No verdicts may follow a load failure; queued jobs are skipped.
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, ConfirmLaneEvent::Verdict(_))),
            "lane disabled: no verdicts"
        );
        // Once the worker disables itself, later producers must not be able to strand new work
        // in its now-consumerless queue.
        assert!(!lane.submit(fake_job(3, "submitted after disable"), &|| false));
        // The handle still drains cleanly (session keeps running fast-only).
        let (extra, abandoned) = lane.drain(0.05, &|| false);
        assert_eq!(abandoned, 0);
        assert!(
            !extra
                .iter()
                .any(|e| matches!(e, ConfirmLaneEvent::Verdict(_)))
        );
    }

    #[test]
    fn drain_abandons_stuck_decode_within_deadline() {
        // Decoder honors the abort flag only on its poll loop — mirrors the
        // real checkpoint behavior inside transcribe.
        let decoder: QualityDecoder = Box::new(move |_job, _prev, is_abort| {
            loop {
                if is_abort() {
                    return DecodeOutcome::Aborted;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        let lane = ConfirmLane::spawn(4, ConfirmBackpressure::DropOldest, decoder);
        assert!(lane.submit(fake_job(1, "stuck"), &|| false));
        let started = Instant::now();
        let (events, abandoned) = lane.drain(0.2, &|| false);
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "drain must be bounded"
        );
        assert!(events.is_empty(), "no verdict from an abandoned decode");
        assert!(abandoned >= 1, "the in-flight job counts as abandoned");
    }

    #[test]
    fn drain_collects_results_that_finished_before_drain_started() {
        // Regression for the idle-boundary publication race: the old drain checked
        // `depth == 0` before touching the results channel and therefore discarded a
        // verdict that was already complete when session shutdown began.
        for utterance_id in 1..=10 {
            let decoder: QualityDecoder = Box::new(move |job, _prev, _abort| {
                DecodeOutcome::Segments(vec![segment(&job.committed_text)], "fake-qm".to_owned())
            });
            let lane = ConfirmLane::spawn(1, ConfirmBackpressure::DropOldest, decoder);
            assert!(lane.submit(fake_job(utterance_id, "finished before drain"), &|| false));

            let deadline = Instant::now() + Duration::from_secs(5);
            while lane.depth.load(std::sync::atomic::Ordering::Acquire) != 0
                && Instant::now() < deadline
            {
                std::thread::yield_now();
            }
            assert_eq!(
                lane.depth.load(std::sync::atomic::Ordering::Acquire),
                0,
                "worker must complete before exercising the idle-boundary drain"
            );

            let (events, abandoned) = lane.drain(0.05, &|| false);
            assert_eq!(abandoned, 0);
            assert!(
                events.iter().any(|event| matches!(
                    event,
                    ConfirmLaneEvent::Verdict(verdict)
                        if verdict.utterance_id == utterance_id
                )),
                "completed verdict {utterance_id} was lost: {events:?}"
            );
        }
    }

    #[test]
    fn confirm_lane_resolution_matrix_excludes_self_confirmation() {
        use QualityModelSetting::{Auto, Disabled, Explicit};
        // Explicit opt-out is always off.
        assert_eq!(resolve_confirm_lane(&Disabled, "tiny.en"), None);
        // Fast lane fell back to turbo (label says so): Auto must NOT
        // self-confirm against itself.
        assert_eq!(
            resolve_confirm_lane(&Auto, CONFIRM_QUALITY_MODEL_DEFAULT),
            None
        );
        // Explicit spec identical to the effective fast model: off.
        assert_eq!(
            resolve_confirm_lane(&Explicit("tiny.en".to_owned()), "tiny.en"),
            None
        );
        // Missing explicit specs are selected for lazy loading, so their
        // failure is reported rather than silently disabling confirmation.
        assert_eq!(
            resolve_confirm_lane(&Explicit("no-such-model-anywhere".to_owned()), "tiny.en"),
            Some("no-such-model-anywhere".to_owned())
        );
        // NOTE: the `Auto` + turbo-installed branch is intentionally NOT
        // asserted here — it depends on whether the release package is
        // cached on this machine; the model-gated e2e covers that shape.
    }

    /// bd-threads-unclamped-pools-never-retired-7kuk: with a confirm lane the
    /// two lanes split the default width (fast lane rounds up) instead of each
    /// taking all of it; alone, the fast lane keeps it.
    #[test]
    fn live_lanes_split_the_default_width() {
        for default_width in 1..=64 {
            let (fast, confirm) = live_lane_compute_threads(default_width, true);
            assert!(
                fast >= 1 && confirm >= 1,
                "{default_width}: {fast}+{confirm}"
            );
            assert!(
                fast >= confirm && fast - confirm <= 1,
                "{default_width}: {fast}+{confirm}"
            );
            assert_eq!(
                fast + confirm,
                default_width.max(2),
                "{default_width}: two lanes decoding at once stay within the default"
            );
            assert_eq!(
                live_lane_compute_threads(default_width, false),
                (default_width, 0)
            );
        }
        assert_eq!(live_lane_compute_threads(32, true), (16, 16));
        assert_eq!(live_lane_compute_threads(7, true), (4, 3));
        assert_eq!(live_lane_compute_threads(1, true), (1, 1));
        assert_eq!(live_lane_compute_threads(0, false), (1, 0));
    }

    #[test]
    fn min_tail_survives_aggressive_trims_after_long_silence() {
        let mut b = SessionBuffer::new(cfg());
        b.push(&vec![0.0; SAMPLE_RATE * 10]);
        // Watermark at the very end (everything committed / silence).
        b.set_committed_through(10.0);
        b.trim_to_committed();
        // At least min_tail (0.2 s) must remain for VAD pre-pad lookback.
        assert!(
            b.buffer_sec() >= 0.2 - 1e-9,
            "tail {} below min retention",
            b.buffer_sec()
        );
    }

    #[test]
    fn watermark_is_monotonic_and_clamped() {
        let mut b = SessionBuffer::new(cfg());
        b.push(&vec![0.0; SAMPLE_RATE * 2]);
        b.set_committed_through(1.5);
        b.set_committed_through(1.0); // earlier: ignored
        b.trim_to_committed();
        assert!((b.session_offset_sec() - 1.3).abs() < 1e-9);
        // Beyond buffered audio: clamped to end.
        b.set_committed_through(99.0);
        b.trim_to_committed();
        assert!(b.buffer_sec() >= 0.2 - 1e-9);
    }

    #[test]
    fn chunk_size_invariance_metamorphic() {
        // Same PCM in different push sizes -> identical state at equal times.
        let pcm: Vec<f32> = (0..SAMPLE_RATE * 4).map(|i| (i as f32).sin()).collect();
        let build = |chunks: &[usize]| {
            let mut b = SessionBuffer::new(cfg());
            let mut pos = 0;
            for &n in chunks {
                let end = (pos + n).min(pcm.len());
                b.push(&pcm[pos..end]);
                pos = end;
            }
            b.push(&pcm[pos..]);
            b.set_committed_through(2.0);
            b.trim_to_committed();
            b
        };
        let a = build(&[160; 100]);
        let c = build(&[1024, 3, 7777, 1]);
        assert_eq!(a.window(), c.window());
        assert_eq!(a.session_offset_sec(), c.session_offset_sec());
    }

    #[test]
    fn long_session_through_cap_keeps_offsets_exact() {
        let mut b = SessionBuffer::new(cfg());
        for _ in 0..60 {
            b.push(&vec![0.0; SAMPLE_RATE]); // 1 s at a time
            let _ = b.enforce_cap();
            assert!(b.buffer_sec() <= 12.0 + 1e-9);
        }
        assert!((b.session_duration_sec() - 60.0).abs() < 1e-9);
        assert!((b.session_offset_sec() - 48.0).abs() < 1e-9);
    }

    #[test]
    fn allocation_stability_after_warmup() {
        let mut b = SessionBuffer::new(cfg());
        b.push(&vec![0.0; SAMPLE_RATE * 12]);
        let _ = b.enforce_cap();
        let cap_before = b.samples.capacity();
        for _ in 0..50 {
            b.push(&vec![0.0; SAMPLE_RATE / 2]);
            b.set_committed_through(b.session_duration_sec() - 0.5);
            b.trim_to_committed();
            let _ = b.enforce_cap();
        }
        assert_eq!(
            b.samples.capacity(),
            cap_before,
            "steady-state operation must not reallocate"
        );
    }

    // -- prompt carry -------------------------------------------------------

    #[test]
    fn prompt_assembles_current_utterance_text() {
        let mut b = SessionBuffer::new(cfg());
        b.append_committed_text("hello ");
        b.append_committed_text("world");
        assert_eq!(b.prompt().as_deref(), Some("hello world"));
    }

    #[test]
    fn prompt_carries_previous_utterance_tail_across_end_utterance() {
        let mut b = SessionBuffer::new(cfg());
        b.append_committed_text("first utterance text");
        b.end_utterance();
        assert_eq!(b.prompt().as_deref(), Some("first utterance text"));
        b.append_committed_text("second begins");
        let p = b.prompt().expect("prompt");
        assert!(p.starts_with("first utterance text"), "got: {p}");
        assert!(p.ends_with("second begins"), "got: {p}");
    }

    #[test]
    fn prompt_front_truncates_at_word_boundary() {
        let small = SessionBufferConfig {
            prompt_cap_chars: 12,
            ..SessionBufferConfig::default()
        };
        let mut b = SessionBuffer::new(small);
        b.append_committed_text("alpha beta gamma delta");
        let p = b.prompt().expect("prompt");
        assert!(p.chars().count() <= 12, "cap exceeded: {p:?}");
        // Never starts mid-word: the surviving text starts at a word start.
        assert!(
            "alpha beta gamma delta".contains(&format!(" {p}"))
                || "alpha beta gamma delta".starts_with(&p),
            "mid-word start: {p:?}"
        );
    }

    #[test]
    fn cross_utterance_tail_respects_its_own_cap() {
        let c = SessionBufferConfig {
            cross_utterance_tail_chars: 10,
            ..SessionBufferConfig::default()
        };
        let mut b = SessionBuffer::new(c);
        b.append_committed_text("one two three four five six");
        b.end_utterance();
        let p = b.prompt().expect("prompt");
        assert!(p.chars().count() <= 10, "tail cap exceeded: {p:?}");
    }

    #[test]
    fn no_context_disables_all_carry() {
        let c = SessionBufferConfig {
            prompt_carry: false,
            ..SessionBufferConfig::default()
        };
        let mut b = SessionBuffer::new(c);
        b.append_committed_text("ignored");
        b.end_utterance();
        b.append_committed_text("also ignored");
        assert_eq!(b.prompt(), None);
    }

    #[test]
    fn empty_prompt_is_none_not_empty_string() {
        let b = SessionBuffer::new(cfg());
        assert_eq!(b.prompt(), None);
    }

    #[test]
    fn multibyte_text_never_splits_in_prompt_paths() {
        let c = SessionBufferConfig {
            prompt_cap_chars: 5,
            cross_utterance_tail_chars: 5,
            ..SessionBufferConfig::default()
        };
        let mut b = SessionBuffer::new(c);
        b.append_committed_text("héllo wörld émoji");
        b.end_utterance();
        // Must not panic on char boundaries; result respects the char cap.
        if let Some(p) = b.prompt() {
            assert!(p.chars().count() <= 5, "cap exceeded: {p:?}");
        }
    }

    // -----------------------------------------------------------------------
    // bd-rt-vad-stream-ulp5: StreamingVad
    // -----------------------------------------------------------------------

    /// Frames of loudness `db` dBFS as raw samples (constant amplitude).
    fn frames_at_db(db: f64, frames: usize) -> Vec<f32> {
        let amp = 10f64.powf(db / 20.0) as f32;
        vec![amp; frames * VAD_FRAME_SAMPLES]
    }

    fn edges_of(vad: &mut StreamingVad, audio: &[f32]) -> Vec<VadEdge> {
        vad.push(audio)
    }

    #[test]
    fn vad_opens_after_min_speech_and_closes_after_endpoint_silence() {
        let mut vad = StreamingVad::new(StreamingVadConfig::default());
        // 1 s of quiet establishes the floor (~-60 dB).
        assert!(edges_of(&mut vad, &frames_at_db(-60.0, 50)).is_empty());
        // 300 ms of speech-level audio (well above floor + 9 dB gate).
        let edges = edges_of(&mut vad, &frames_at_db(-20.0, 15));
        assert_eq!(edges.len(), 1, "expected SpeechStarted, got {edges:?}");
        let VadEdge::SpeechStarted { t_sec } = edges[0] else {
            panic!("expected SpeechStarted, got {edges:?}");
        };
        // Onset = first voiced frame (t=1.0s) minus 200 ms pre-pad.
        assert!((t_sec - 0.8).abs() < 0.021, "onset {t_sec}");
        assert!(vad.in_speech());
        // 700 ms of silence closes it (endpoint at 600 ms).
        let edges = edges_of(&mut vad, &frames_at_db(-60.0, 35));
        assert_eq!(edges.len(), 1, "expected Endpoint, got {edges:?}");
        let VadEdge::Endpoint { t_sec } = edges[0] else {
            panic!("expected Endpoint, got {edges:?}");
        };
        // Last voiced frame ended at 1.0 + 0.3 = 1.3 s.
        assert!((t_sec - 1.3).abs() < 0.021, "endpoint {t_sec}");
        assert!(!vad.in_speech());
    }

    #[test]
    fn vad_short_blip_below_min_speech_never_opens() {
        let mut vad = StreamingVad::new(StreamingVadConfig::default());
        let _ = edges_of(&mut vad, &frames_at_db(-60.0, 50));
        // 100 ms blip (5 frames) < 250 ms min-speech.
        let mut edges = edges_of(&mut vad, &frames_at_db(-20.0, 5));
        edges.extend(edges_of(&mut vad, &frames_at_db(-60.0, 50)));
        assert!(
            edges.is_empty(),
            "blip must not open an utterance: {edges:?}"
        );
    }

    /// Regression for the dropped JFK phrase: real speech whose syllables
    /// dip under the gate for several frames at a time (here 3-frame dips
    /// after every 3 voiced frames, 50% voiced) must still open an utterance.
    #[test]
    fn vad_choppy_speech_with_multi_frame_dips_opens() {
        let mut vad = StreamingVad::new(StreamingVadConfig::default());
        let _ = edges_of(&mut vad, &frames_at_db(-60.0, 50));
        let mut audio = Vec::new();
        for _ in 0..8 {
            audio.extend(frames_at_db(-20.0, 3));
            audio.extend(frames_at_db(-60.0, 3));
        }
        let edges = edges_of(&mut vad, &audio);
        let Some(VadEdge::SpeechStarted { t_sec }) = edges.first() else {
            panic!("choppy speech must open an utterance: {edges:?}");
        };
        // Onset = first voiced frame (t=1.0 s) minus the 200 ms pre-pad.
        assert!((t_sec - 0.8).abs() < 0.021, "onset {t_sec}");
    }

    /// Sparse transients (one 20 ms click every 120 ms, ~17% voiced) must
    /// not accumulate into an utterance however long they continue.
    #[test]
    fn vad_sparse_clicks_never_open() {
        let mut vad = StreamingVad::new(StreamingVadConfig::default());
        let _ = edges_of(&mut vad, &frames_at_db(-60.0, 50));
        let mut audio = Vec::new();
        for _ in 0..60 {
            audio.extend(frames_at_db(-20.0, 1));
            audio.extend(frames_at_db(-60.0, 5));
        }
        let edges = edges_of(&mut vad, &audio);
        assert!(edges.is_empty(), "clicks opened an utterance: {edges:?}");
    }

    #[test]
    fn vad_grace_frames_bridge_glottal_gaps() {
        let mut vad = StreamingVad::new(StreamingVadConfig::default());
        let _ = edges_of(&mut vad, &frames_at_db(-60.0, 50));
        // Voiced run with single-frame dips every 4 frames: grace (2) must
        // bridge them so the run still accumulates to min-speech.
        let mut audio = Vec::new();
        for _ in 0..5 {
            audio.extend(frames_at_db(-20.0, 4));
            audio.extend(frames_at_db(-60.0, 1));
        }
        let edges = edges_of(&mut vad, &audio);
        assert!(
            edges
                .iter()
                .any(|e| matches!(e, VadEdge::SpeechStarted { .. })),
            "gapped speech must still open: {edges:?}"
        );
    }

    #[test]
    fn vad_noise_floor_readapts_to_louder_environment_within_2s() {
        let mut vad = StreamingVad::new(StreamingVadConfig::default());
        // Quiet room.
        let _ = edges_of(&mut vad, &frames_at_db(-60.0, 50));
        // Environment jumps to a steady -35 dB hum. Initially this reads as
        // voiced (it clears -60+9), but the floor rises at 10 dB/s in
        // silence-adjacent states; after ~3 s of sustained hum with no
        // dynamics the machine must NOT be reporting speech anymore.
        let mut edges = Vec::new();
        for _ in 0..150 {
            edges.extend(vad.push(&frames_at_db(-35.0, 1)));
        }
        // The hum may have transiently opened an utterance; it must have
        // closed again (floor caught up, frames stopped being voiced).
        // Wait out an endpoint window at the hum level.
        for _ in 0..40 {
            edges.extend(vad.push(&frames_at_db(-35.0, 1)));
        }
        assert!(
            !vad.in_speech(),
            "floor must adapt to steady hum: {edges:?}"
        );
        assert!(
            vad.noise_floor_db() > -45.0,
            "floor {} too low",
            vad.noise_floor_db()
        );
    }

    #[test]
    fn vad_digital_silence_never_voiced_despite_low_floor() {
        let mut vad = StreamingVad::new(StreamingVadConfig::default());
        // Pure zeros push the floor to the -90 clamp; a -58 dB whisper-of-a
        // -signal clears floor+gate but sits under min_voice_dbfs (-55):
        // must NOT count as voice.
        let _ = edges_of(&mut vad, &vec![0.0f32; VAD_FRAME_SAMPLES * 50]);
        let edges = edges_of(&mut vad, &frames_at_db(-58.0, 20));
        assert!(edges.is_empty(), "sub-threshold audio opened: {edges:?}");
    }

    #[test]
    fn vad_chunk_size_invariance_metamorphic() {
        let mut audio = frames_at_db(-60.0, 50);
        audio.extend(frames_at_db(-20.0, 20));
        audio.extend(frames_at_db(-60.0, 40));
        audio.extend(frames_at_db(-18.0, 25));
        audio.extend(frames_at_db(-60.0, 40));

        let run = |chunk: usize| {
            let mut vad = StreamingVad::new(StreamingVadConfig::default());
            let mut edges = Vec::new();
            for c in audio.chunks(chunk) {
                edges.extend(vad.push(c));
            }
            edges
        };
        let a = run(VAD_FRAME_SAMPLES); // exact frames
        let b = run(7); // pathological tiny
        let c = run(4096); // large
        assert_eq!(a, b, "chunk-size variance (320 vs 7)");
        assert_eq!(a, c, "chunk-size variance (320 vs 4096)");
        assert_eq!(
            a.iter()
                .filter(|e| matches!(e, VadEdge::SpeechStarted { .. }))
                .count(),
            2,
            "expected two utterances: {a:?}"
        );
    }

    #[test]
    fn vad_pre_pad_clamps_to_previous_endpoint() {
        let cfg = StreamingVadConfig {
            endpoint_ms: 200,
            pre_pad_ms: 400,
            ..StreamingVadConfig::default()
        };
        let mut vad = StreamingVad::new(cfg);
        let mut edges = Vec::new();
        edges.extend(vad.push(&frames_at_db(-60.0, 25)));
        edges.extend(vad.push(&frames_at_db(-20.0, 15)));
        edges.extend(vad.push(&frames_at_db(-60.0, 12))); // 240ms silence -> endpoint
        edges.extend(vad.push(&frames_at_db(-20.0, 15)));
        let starts: Vec<f64> = edges
            .iter()
            .filter_map(|e| match e {
                VadEdge::SpeechStarted { t_sec } => Some(*t_sec),
                VadEdge::Endpoint { .. } => None,
            })
            .collect();
        let ends: Vec<f64> = edges
            .iter()
            .filter_map(|e| match e {
                VadEdge::Endpoint { t_sec } => Some(*t_sec),
                VadEdge::SpeechStarted { .. } => None,
            })
            .collect();
        assert_eq!(starts.len(), 2, "{edges:?}");
        assert_eq!(ends.len(), 1, "{edges:?}");
        // Second utterance's 400 ms pre-pad would reach into the first
        // utterance; it must clamp at the endpoint time.
        assert!(
            starts[1] >= ends[0] - 1e-9,
            "pre-pad crossed the previous endpoint: start {} < end {}",
            starts[1],
            ends[0]
        );
    }

    #[test]
    fn vad_classifier_veto_blocks_energy_passing_frames() {
        struct RejectAll;
        impl VoiceClassifier for RejectAll {
            fn is_voice(&mut self, _frame: &[f32]) -> bool {
                false
            }
        }
        let mut vad =
            StreamingVad::new(StreamingVadConfig::default()).with_classifier(Box::new(RejectAll));
        let _ = vad.push(&frames_at_db(-60.0, 50));
        let edges = vad.push(&frames_at_db(-20.0, 30));
        assert!(edges.is_empty(), "vetoed frames opened an utterance");
        assert!(vad.classifier_vetoes() > 0);
    }

    #[test]
    fn vad_cost_is_trivial_per_step() {
        // Not a ledger claim — an order-of-magnitude guard: 30 s of audio
        // through the VAD must be far under a driver step budget.
        let audio = frames_at_db(-30.0, 1500); // 30 s
        let mut vad = StreamingVad::new(StreamingVadConfig::default());
        let started = Instant::now();
        let _ = vad.push(&audio);
        assert!(
            started.elapsed() < Duration::from_millis(50),
            "VAD too slow: {:?}",
            started.elapsed()
        );
    }

    // -----------------------------------------------------------------------
    // bd-rt-vad-stream-ulp5: earshot second-tier EVALUATION (VERDICT: NO)
    //
    // Decision rule (locked in the bead): ship energy pre-gate + earshot
    // only if the classifier measurably vetoes loud non-speech without
    // hurting speech recall. Measured result (2026-08-22, release build):
    // harmonic music at -14 dBFS scores mean 0.886 / max 0.958 — 99.5% of
    // frames PASS the 0.5 voice threshold and still 80% pass at 0.85;
    // raising the cutoff to 0.95 finally vetoes the music but kills half
    // the real speech (jfk.wav mask-recall 0.50). No separating threshold
    // exists. Hum/noise rejection IS excellent (0.00 / 0.04) and cost is
    // trivial (4.2 us per 16 ms frame, ~RTF 0.00026) — but loud music is
    // exactly the case the relative-energy gate cannot veto.
    // Energy-only v1 ships; the tests below document the negative result
    // and stay runnable (`cargo test --lib earshot_eval -- --ignored
    // --nocapture`) for re-evaluation against future earshot versions;
    // full numbers live in the bead close comment.
    // -----------------------------------------------------------------------

    /// earshot's native input frame: 256 samples @ 16 kHz = 16 ms.
    const EARSHOT_FRAME_SAMPLES: usize = 256;

    /// Contiguous [-1, 1] stream -> per-16 ms-frame voice scores.
    fn earshot_scores(samples: &[f32]) -> Vec<f32> {
        let mut det = earshot::Detector::default_boxed();
        samples
            .as_chunks::<EARSHOT_FRAME_SAMPLES>()
            .0
            .iter()
            .map(|f| det.predict_f32(f))
            .collect()
    }

    /// Deterministic LCG white noise at `db` dBFS (reproducible across runs).
    fn lcg_noise(len: usize, seed: u64, db: f64) -> Vec<f32> {
        let amp = 10f64.powf(db / 20.0);
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = (s >> 33) as f64 / ((u64::MAX >> 33) as f64) * 2.0 - 1.0;
                (u * amp) as f32
            })
            .collect()
    }

    /// Deterministic music-like signal: C-major arpeggio, harmonic-rich
    /// plucked notes with vibrato and note envelopes, at `db` dBFS. Loud
    /// music passes any relative-energy gate — the exact case tier-2
    /// exists for.
    fn music_signal(len: usize, db: f64) -> Vec<f32> {
        const PI: f64 = std::f64::consts::PI;
        let amp = 10f64.powf(db / 20.0);
        let notes = [261.63_f64, 329.63, 392.0, 523.25];
        let note_len = 0.15_f64;
        (0..len)
            .map(|i| {
                let t = i as f64 / SAMPLE_RATE as f64;
                let idx = (t / note_len) as usize % notes.len();
                let tt = t % note_len;
                let env =
                    ((tt / 0.01).min(1.0) * ((note_len - tt) / 0.03).min(1.0)).clamp(0.0, 1.0);
                let vib = 1.0 + 0.004 * (2.0 * PI * 5.5 * t).sin();
                let f = notes[idx] * vib;
                let s = (2.0 * PI * f * t).sin()
                    + 0.35 * (2.0 * PI * 2.0 * f * t).sin()
                    + 0.12 * (2.0 * PI * 3.0 * f * t).sin();
                (amp * env * s * 0.5) as f32
            })
            .collect()
    }

    /// Deterministic mains hum: 60 Hz + harmonics, slow AM, at `db` dBFS.
    fn hum_signal(len: usize, db: f64) -> Vec<f32> {
        const PI: f64 = std::f64::consts::PI;
        let amp = 10f64.powf(db / 20.0);
        (0..len)
            .map(|i| {
                let t = i as f64 / SAMPLE_RATE as f64;
                let am = 0.85 + 0.15 * (2.0 * PI * 0.7 * t).sin();
                let s = (2.0 * PI * 60.0 * t).sin()
                    + 0.5 * (2.0 * PI * 120.0 * t).sin()
                    + 0.25 * (2.0 * PI * 180.0 * t).sin()
                    + 0.12 * (2.0 * PI * 240.0 * t).sin();
                (amp * am * s * 0.53) as f32
            })
            .collect()
    }

    fn jfk_samples() -> Vec<f32> {
        let mut reader =
            hound::WavReader::open("tests/fixtures/native/jfk.wav").expect("open jfk.wav");
        assert_eq!(
            reader.spec().sample_rate,
            u32::try_from(SAMPLE_RATE).unwrap()
        );
        assert_eq!(reader.spec().channels, 1);
        reader
            .samples::<i16>()
            .map(|s| f32::from(s.expect("pcm")) / 32_768.0)
            .collect()
    }

    #[ignore = "bd-rt-vad-stream-ulp5 verdict: earshot REJECTED — music -14 dB passes at every usable threshold (0.995@0.5, 0.80@0.85); kept as a re-evaluation harness"]
    #[test]
    fn earshot_eval_raw_scores_on_labeled_fixtures() {
        // clip the reference mask is a BATCH energy mask (p75 of frame RMS)
        // — eval-only ground truth approximation, never runtime logic.
        // Every fixture is scored and printed BEFORE any assertion so one
        // manual run records the complete matrix.
        let dur = |v: &[f32]| v.len() as f64 / SAMPLE_RATE as f64;

        let music = music_signal(SAMPLE_RATE * 6, -14.0);
        let noise = lcg_noise(SAMPLE_RATE * 4, 0xC0FFEE, -20.0);
        let hum = hum_signal(SAMPLE_RATE * 4, -18.0);
        let mut violations: Vec<String> = Vec::new();
        let row = |name: &str, samples: &[f32], scores: &[f32], violations: &mut Vec<String>| {
            let voiced = scores.iter().filter(|&&s| s >= 0.5).count();
            let frac = f64::from(voiced as u32) / scores.len() as f64;
            println!(
                "eval {name}: {voiced}/{} frames voiced ({frac:.4}), mean {:.3}, max {:.3} [{:.2}s]",
                scores.len(),
                scores.iter().sum::<f32>() / scores.len() as f32,
                scores.iter().cloned().fold(f32::MIN, f32::max),
                dur(samples)
            );
            if frac > 0.05 {
                violations.push(format!("{name}: {frac:.3} of loud non-speech passed"));
            }
        };

        let music_scores = earshot_scores(&music);
        row("music -14 dB", &music, &music_scores, &mut violations);
        row(
            "white noise -20 dB",
            &noise,
            &earshot_scores(&noise),
            &mut violations,
        );
        row(
            "mains hum -18 dB",
            &hum,
            &earshot_scores(&hum),
            &mut violations,
        );

        let jfk = jfk_samples();
        let speech_scores = earshot_scores(&jfk);
        let rms: Vec<f32> = jfk
            .as_chunks::<EARSHOT_FRAME_SAMPLES>()
            .0
            .iter()
            .map(|f| {
                let sq: f32 = f.iter().map(|v| v * v).sum();
                (sq / EARSHOT_FRAME_SAMPLES as f32).sqrt()
            })
            .collect();
        let mut sorted = rms.clone();
        sorted.sort_by(f32::total_cmp);
        let p75 = sorted[sorted.len() * 3 / 4];
        let speech_frames = rms.iter().filter(|&&r| r > p75).count();
        let voiced_total = speech_scores.iter().filter(|&&s| s >= 0.5).count();
        println!(
            "eval jfk.wav {:.2}s: {} frames, speech-mask {speech_frames}, earshot voiced \
             {voiced_total} ({:.3} of all)",
            dur(&jfk),
            speech_scores.len(),
            voiced_total as f64 / speech_scores.len() as f64,
        );

        // Threshold separation sweep: is there ANY cutoff that vetoes the
        // music while still catching speech?
        println!("threshold sweep [t]: music-pass-rate | jfk-mask-recall");
        for t in [0.30_f32, 0.50, 0.70, 0.85, 0.95] {
            let mp =
                music_scores.iter().filter(|&&s| s >= t).count() as f64 / music_scores.len() as f64;
            let rec = rms
                .iter()
                .zip(&speech_scores)
                .filter(|&(&r, &s)| r > p75 && s >= t)
                .count() as f64
                / speech_frames.max(1) as f64;
            println!("  [{t:.2}] {mp:.4} | {rec:.4}");
        }

        assert!(
            violations.is_empty(),
            "earshot failed the labeled-fixture evaluation: {violations:?}"
        );
    }

    #[ignore = "accuracy verdict is negative (see raw-scores harness); cost itself is fine — 4.2 us/16ms frame release; debug timing on shared rch workers is not decision-grade"]
    #[test]
    fn earshot_eval_cost_per_frame_is_far_under_step_budget() {
        // may cost at most ~1 ms per step => <=200 us per 16 ms predict.
        let audio = music_signal(SAMPLE_RATE * 10, -14.0);
        let mut det = earshot::Detector::default_boxed();
        let frames: Vec<&[f32]> = audio
            .as_chunks::<EARSHOT_FRAME_SAMPLES>()
            .0
            .iter()
            .map(|chunk| chunk.as_slice())
            .collect();
        for f in &frames[..32] {
            let _ = det.predict_f32(f); // warmup
        }
        let started = Instant::now();
        let mut sink = 0.0_f32;
        for f in &frames {
            sink += det.predict_f32(f);
        }
        let elapsed = started.elapsed();
        let per_frame_us = elapsed.as_nanos() as f64 / 1_000.0 / frames.len() as f64;
        println!(
            "eval earshot cost: {:.1} us per 16 ms frame over {} frames ({sink:.0} sink)",
            per_frame_us,
            frames.len()
        );
        assert!(
            per_frame_us < 200.0,
            "tier-2 too slow: {per_frame_us:.1} us/frame"
        );
    }
}

#[cfg(test)]
mod alignatt_tests {
    use super::*;
    use crate::model::TranscriptionSegment;
    use crate::native_engine::decode::{DecodeOutput, TokenAttn, WindowStats};

    /// Build a DecodeOutput with the given segments and one window whose
    /// token_attn carries the given attention frames (in decode order).
    fn out(segments: &[(f64, f64, &str)], attn_frames: &[u32]) -> DecodeOutput {
        DecodeOutput {
            segments: segments
                .iter()
                .map(|(start, end, text)| TranscriptionSegment {
                    start_sec: Some(*start),
                    end_sec: Some(*end),
                    text: (*text).to_owned(),
                    speaker: None,
                    confidence: Some(0.9),
                })
                .collect(),
            language: Some("en".to_owned()),
            windows: vec![WindowStats {
                avg_logprob: -0.1,
                no_speech_prob: 0.01,
                tokens: attn_frames.len(),
                window_offset_sec: 0.0,
                token_attn: attn_frames
                    .iter()
                    .enumerate()
                    .map(|(i, f)| TokenAttn {
                        token_index: i as u32,
                        attn_frame: *f,
                        text_bytes: Vec::new(),
                    })
                    .collect(),
            }],
            dropped_windows: Vec::new(),
            work: crate::native_engine::decode::DecodeWorkStats::default(),
            speaker_turns_ms: Vec::new(),
            word_timings: None,
        }
    }

    #[test]
    fn commits_segments_wholly_behind_the_attention_boundary() {
        // 10 s slice, 200 ms holdback -> limit frame 490. Attention prefix
        // reaches frame 480 -> safe boundary 9.6 s. "alpha" and "bravo" end
        // behind it; "charlie" is the slice's final segment and is barred by
        // the closure guard regardless of attention.
        let mut p = AlignAttPolicy::new(200);
        let o = out(
            &[
                (0.0, 4.0, "alpha"),
                (4.0, 9.0, "bravo"),
                (9.0, 9.8, "charlie"),
            ],
            &[100, 200, 480],
        );
        let d = EmissionPolicy::step(&mut p, &o, 10.0);
        assert_eq!(d.commit_text, "alpha bravo");
        assert_eq!(d.commit_tokens, 2);
        assert_eq!(d.commit_through_sec, Some(9.0));
        assert_eq!(d.partial_tail.as_deref(), Some("charlie"));
        assert!(d.commit_confidence.is_some());
    }

    #[test]
    fn attention_prefix_rule_never_commits_past_an_unsafe_token() {
        // Middle token attends INSIDE the holdback zone (frame 495 > 490):
        // the prefix stops there; the trailing "safe" token must not
        // resurrect the boundary. Safe frame stays 100 -> 2.0 s -> nothing
        // commits.
        let mut p = AlignAttPolicy::new(200);
        let o = out(
            &[(0.0, 4.0, "alpha"), (4.0, 9.0, "bravo")],
            &[100, 495, 200],
        );
        let d = EmissionPolicy::step(&mut p, &o, 10.0);
        assert_eq!(d.commit_text, "");
        assert_eq!(d.commit_tokens, 0);
        assert_eq!(d.partial_tail.as_deref(), Some("alpha bravo"));
    }

    #[test]
    fn closure_guard_never_commits_a_slice_final_segment_mid_utterance() {
        // First-campaign regression: a truncated slice decoded a confident,
        // WRONG sentence close ("And so am I fellow Americans.") whose
        // attention sat safely behind the boundary, and committing it
        // dropped the utterance's real text. The slice's final segment
        // never commits mid-utterance, however safe its attention looks.
        let mut p = AlignAttPolicy::new(200);
        let o = out(&[(0.0, 2.0, "hallucinated close")], &[80]);
        let d = EmissionPolicy::step(&mut p, &o, 10.0);
        assert_eq!(d.commit_text, "");
        assert_eq!(d.partial_tail.as_deref(), Some("hallucinated close"));
        // finalize (audio complete) lifts the guard.
        let d = EmissionPolicy::finalize(&mut p, &o, 10.0);
        assert_eq!(d.commit_text, "hallucinated close");
        assert!(d.partial_tail.is_none());
    }

    #[test]
    fn slices_are_fresh_no_cross_decode_bookkeeping() {
        // The driver advances the slice origin past committed audio, so a
        // later step sees only uncommitted segments and the policy commits
        // from the front without any memory of earlier decodes.
        let mut p = AlignAttPolicy::new(200);
        let d1 = EmissionPolicy::step(
            &mut p,
            &out(&[(0.0, 2.0, "alpha"), (2.0, 4.5, "bravo")], &[150]),
            5.0,
        );
        assert_eq!(d1.commit_text, "alpha");
        assert_eq!(d1.commit_through_sec, Some(2.0));
        // Next slice starts where the commit ended: times re-zero, "bravo"
        // is now first and commits once a segment follows it.
        let d2 = EmissionPolicy::step(
            &mut p,
            &out(&[(0.0, 2.5, "bravo"), (2.5, 5.8, "charlie")], &[140]),
            6.0,
        );
        assert_eq!(d2.commit_text, "bravo");
        assert_eq!(d2.commit_through_sec, Some(2.5));
        assert_eq!(d2.partial_tail.as_deref(), Some("charlie"));
    }

    #[test]
    fn finalize_commits_everything_including_the_final_segment() {
        let mut p = AlignAttPolicy::new(200);
        let o = out(&[(0.0, 2.0, "alpha"), (2.0, 3.9, "bravo")], &[120]);
        let d = EmissionPolicy::finalize(&mut p, &o, 4.0);
        assert_eq!(d.commit_text, "alpha bravo");
        assert_eq!(d.commit_through_sec, Some(3.9));
        assert!(d.partial_tail.is_none());
    }

    #[test]
    fn empty_decode_yields_an_empty_decision() {
        let mut p = AlignAttPolicy::new(200);
        let d = EmissionPolicy::step(&mut p, &out(&[], &[]), 1.0);
        assert_eq!(d.commit_text, "");
        assert!(d.partial_tail.is_none());
        assert!(d.commit_through_sec.is_none());
    }

    #[test]
    fn hallucination_gate_holds_commits_on_low_confidence_slices() {
        // Campaign receipt: a step decode over pure tone produced
        // confident-looking segments; committing them puts invented text
        // in the append-only stream. High no-speech probability (or very
        // low avg logprob) must hold ALL commits for that step.
        let mut p = AlignAttPolicy::new(200);
        let mut o = out(&[(0.0, 2.0, "ghost"), (2.0, 4.0, "words")], &[80, 150]);
        o.windows[0].no_speech_prob = 0.9;
        let d = EmissionPolicy::step(&mut p, &o, 10.0);
        assert_eq!(d.commit_text, "");
        assert!(d.holdback);
        assert_eq!(d.partial_tail.as_deref(), Some("ghost words"));
        // Same segments with healthy stats commit normally.
        let o2 = out(&[(0.0, 2.0, "real"), (2.0, 4.0, "words")], &[80, 150]);
        let d2 = EmissionPolicy::step(&mut p, &o2, 10.0);
        assert_eq!(d2.commit_text, "real");
        assert!(!d2.holdback);
        // Very low avg_logprob trips the gate too.
        let mut o3 = out(&[(0.0, 2.0, "mush"), (2.0, 4.0, "tail")], &[80, 150]);
        o3.windows[0].avg_logprob = -1.5;
        assert!(EmissionPolicy::step(&mut p, &o3, 10.0).holdback);
    }

    #[test]
    fn holdback_floors_at_one_frame_and_policies_declare_attn_needs() {
        // 0 ms holdback still keeps one frame of guard.
        let p = AlignAttPolicy::new(0);
        assert_eq!(p.holdback_frames, 1);
        assert!(EmissionPolicy::needs_token_attn(&p));
        assert!(!EmissionPolicy::needs_token_attn(&EndpointCommitPolicy));
        assert_eq!(EmissionPolicy::name(&p), "alignatt");
    }
}

#[cfg(test)]
mod localagreement_tests {
    use super::*;
    use crate::model::TranscriptionSegment;
    use crate::native_engine::decode::{DecodeOutput, WindowStats};

    /// Build a DecodeOutput from (start, end, text) segments with healthy
    /// window stats (no hallucination-gate trip).
    fn out(segments: &[(f64, f64, &str)]) -> DecodeOutput {
        DecodeOutput {
            segments: segments
                .iter()
                .map(|(start, end, text)| TranscriptionSegment {
                    start_sec: Some(*start),
                    end_sec: Some(*end),
                    text: (*text).to_owned(),
                    speaker: None,
                    confidence: Some(0.9),
                })
                .collect(),
            language: Some("en".to_owned()),
            windows: vec![WindowStats {
                avg_logprob: -0.1,
                no_speech_prob: 0.01,
                tokens: 0,
                window_offset_sec: 0.0,
                token_attn: Vec::new(),
            }],
            dropped_windows: Vec::new(),
            work: crate::native_engine::decode::DecodeWorkStats::default(),
            speaker_turns_ms: Vec::new(),
            word_timings: None,
        }
    }

    #[test]
    fn first_step_commits_nothing_and_second_agrees_full_prefix() {
        let mut policy = LocalAgreementPolicy::new();
        // Step 1: no history — nothing commits (+1-step lag by design).
        let d1 = EmissionPolicy::step(&mut policy, &out(&[(0.0, 2.0, "hello")]), 2.0);
        assert!(d1.commit_text.is_empty());
        assert_eq!(d1.partial_tail.as_deref(), Some("hello"));

        // Step 2 repeats the segment: agreement.
        let d2 = EmissionPolicy::step(&mut policy, &out(&[(0.0, 2.0, "hello")]), 3.0);
        assert_eq!(d2.commit_text, "hello");
        assert_eq!(d2.commit_through_sec, Some(2.0));
        // Later decodes hear the utterance again. What it already committed
        // stays out of both the delta and the preview.
        let longer = out(&[(0.0, 2.0, "hello"), (2.0, 4.0, "world")]);
        let d3 = EmissionPolicy::step(&mut policy, &longer, 4.0);
        assert!(d3.commit_text.is_empty(), "\"world\" was heard only once");
        assert_eq!(d3.commit_through_sec, None);
        assert_eq!(d3.partial_tail.as_deref(), Some("world"));
        let d4 = EmissionPolicy::step(&mut policy, &longer, 4.5);
        assert_eq!(d4.commit_text, "world");
        assert_eq!(d4.commit_through_sec, Some(4.0));
        assert!(d4.partial_tail.is_none());
        assert!(policy.finalize(&longer, 4.5).commit_text.is_empty());
    }

    #[test]
    fn partial_agreement_commits_only_the_stable_head() {
        let mut policy = LocalAgreementPolicy::new();
        let _ = EmissionPolicy::step(&mut policy, &out(&[(0.0, 1.0, "alpha")]), 1.0);
        let d = EmissionPolicy::step(
            &mut policy,
            &out(&[(0.0, 1.0, "alpha"), (1.0, 2.0, "bravo")]),
            2.0,
        );
        assert_eq!(d.commit_text, "alpha");
        assert_eq!(d.partial_tail.as_deref(), Some("bravo"));
    }

    #[test]
    fn word_agreement_commits_at_a_current_dtw_cut_across_segment_rewrites() {
        let mut policy = LocalAgreementPolicy::word_grain();
        assert!(policy.needs_word_timestamps());
        assert!(!policy.needs_token_attn());
        let previous = out(&[(0.0, 0.4, "Au"), (0.4, 1.2, "café bleu")]);
        assert!(policy.step(&previous, 1.2).commit_text.is_empty());
        let mut current = out(&[(0.0, 1.5, "Au café blanc")]);
        current.word_timings = Some(vec![
            [(0.0, 0.3, "Au"), (0.3, 0.8, "café"), (0.8, 1.5, "blanc")]
                .into_iter()
                .map(
                    |(start_sec, end_sec, text)| crate::native_engine::dtw::WordTiming {
                        text: text.to_owned(),
                        start_sec,
                        end_sec,
                    },
                )
                .collect(),
        ]);
        let delta = policy.step(&current, 1.5);
        assert_eq!(delta.commit_text, "Au café");
        assert_eq!(delta.commit_through_sec, Some(0.8));
        assert_eq!(delta.commit_tokens, 2);
        assert_eq!(delta.partial_tail.as_deref(), Some("blanc"));
        for _ in 0..2 {
            let again = policy.step(&current, 1.5);
            assert!(again.commit_text.is_empty(), "\"blanc\" can still change");
            assert_eq!(again.partial_tail.as_deref(), Some("blanc"));
        }
        assert_eq!(policy.finalize(&current, 1.5).commit_text, "blanc");
    }

    #[test]
    fn absent_word_boundaries_fall_back_to_closed_agreed_segments() {
        let mut policy = LocalAgreementPolicy::word_grain();
        let mut current = out(&[(0.0, 0.5, "one two"), (0.5, 1.0, "three")]);
        policy.step(&current, 1.0);
        let cut = policy.step(&current, 1.0);
        assert_eq!(cut.commit_text, "one two");
        assert_eq!(cut.commit_through_sec, Some(0.5));
        assert_eq!(cut.partial_tail.as_deref(), Some("three"));
        for end in [None, Some(0.0), Some(2.0)] {
            current.segments[0].end_sec = end;
            policy.reset();
            policy.step(&current, 1.0);
            assert!(policy.step(&current, 1.0).commit_text.is_empty());
        }
    }

    #[test]
    fn zero_agreement_commits_nothing_but_keeps_partial() {
        let mut policy = LocalAgreementPolicy::new();
        let _ = EmissionPolicy::step(&mut policy, &out(&[(0.0, 1.0, "alpha")]), 1.0);
        let d = EmissionPolicy::step(&mut policy, &out(&[(0.0, 1.0, "totally")]), 1.5);
        assert!(d.commit_text.is_empty());
        assert_eq!(d.partial_tail.as_deref(), Some("totally"));
    }

    #[test]
    fn resegmented_agreement_commits_without_word_timing_evidence_and_resets() {
        for word_grain in [false, true] {
            for malformed_words in [false, true] {
                let mut policy = if word_grain {
                    LocalAgreementPolicy::word_grain()
                } else {
                    LocalAgreementPolicy::new()
                };
                let previous = out(&[(0.0, 1.0, "Au café bleu")]);
                assert!(policy.step(&previous, 1.0).commit_text.is_empty());
                let mut current = out(&[(0.0, 0.8, "Au\t café"), (0.8, 1.5, "blanc")]);
                if malformed_words {
                    current.word_timings = Some(Vec::new());
                }
                let cut = policy.step(&current, 1.5);
                assert_eq!(cut.commit_text, "Au\t café");
                assert_eq!(cut.commit_through_sec, Some(0.8));
                assert_eq!(cut.partial_tail.as_deref(), Some("blanc"));
                assert_eq!(cut.continuation_separator, None);
                let next = policy.step(&current, 1.5).commit_text;
                assert_eq!(
                    next,
                    if word_grain { "" } else { "blanc" },
                    "a committed word must not come back"
                );
                policy.reset();
                assert!(policy.step(&current, 1.5).commit_text.is_empty());
                let restarted = policy.step(&current, 1.5).commit_text;
                assert!(
                    restarted.starts_with("Au\t café"),
                    "a new utterance starts with nothing committed"
                );
            }
        }
    }

    #[test]
    fn utterance_reset_forces_fresh_agreement() {
        let mut policy = LocalAgreementPolicy::new();
        let _ = EmissionPolicy::step(&mut policy, &out(&[(0.0, 1.0, "alpha")]), 1.0);
        EmissionPolicy::reset(&mut policy);
        assert_eq!(policy.prev_segments, None);
        assert_eq!(policy.reset_cause, "utterance");
        let d = EmissionPolicy::step(&mut policy, &out(&[(0.0, 1.0, "alpha")]), 1.0);
        assert!(
            d.commit_text.is_empty(),
            "reset drops history: no agreement yet"
        );
    }

    #[test]
    fn finalize_commits_everything_without_agreement() {
        let mut policy = LocalAgreementPolicy::new();
        let d = EmissionPolicy::finalize(
            &mut policy,
            &out(&[(0.0, 1.0, "alpha"), (1.0, 2.0, "bravo")]),
            2.0,
        );
        assert_eq!(d.commit_text, "alpha bravo");
        assert_eq!(d.commit_through_sec, Some(2.0));
        assert!(d.partial_tail.is_none());
    }

    #[test]
    fn hallucination_gate_holds_commits_even_under_agreement() {
        let mut policy = LocalAgreementPolicy::new();
        let _ = EmissionPolicy::step(&mut policy, &out(&[(0.0, 1.0, "alpha")]), 1.0);
        let mut gated = out(&[(0.0, 1.0, "alpha")]);
        gated.windows[0].no_speech_prob = 0.9;
        let d = EmissionPolicy::step(&mut policy, &gated, 1.5);
        assert!(d.commit_text.is_empty());
        assert!(d.holdback);
        let clean = out(&[(0.0, 1.0, "alpha")]);
        assert!(policy.step(&clean, 2.0).commit_text.is_empty());
        assert_eq!(policy.step(&clean, 2.5).commit_text, "alpha");
    }

    #[test]
    fn policy_metadata_is_model_agnostic() {
        let p = LocalAgreementPolicy::new();
        assert_eq!(EmissionPolicy::name(&p), "local-agreement");
        assert!(!EmissionPolicy::needs_token_attn(&p));
    }
}

#[cfg(test)]
mod adaptive_contract_tests {
    use super::*;
    use crate::model::TranscriptionSegment;

    /// Drive one begin/resolve cycle; returns the decision target.
    fn step_once(controller: &mut AdaptiveStepController, overran: bool) -> u64 {
        let elapsed = controller.current_step_ms() as f64 + if overran { 10.0 } else { -50.0 };
        controller.begin_step();
        let entry = controller.resolve_step(elapsed);
        entry.map_or(controller.current_step_ms(), |e| e.to)
    }

    #[test]
    fn step_controller_grows_under_sustained_overruns_and_respects_cap() {
        let mut c = AdaptiveStepController::new(300);
        let mut last = 300_u64;
        for _ in 0..40 {
            let to = step_once(&mut c, true);
            assert!(
                to >= last,
                "sustained overruns must never shrink: {to} < {last}"
            );
            last = to;
        }
        assert_eq!(last, ADAPTIVE_STEP_MAX_MS, "must grow to the contract cap");
    }

    #[test]
    fn step_controller_shrinks_only_when_overruns_are_rare() {
        let mut c = AdaptiveStepController::new(600);
        // Warm-up observations (>= 5) with accurate "no overrun" predictions.
        for _ in 0..8 {
            step_once(&mut c, false);
        }
        let before = c.current_step_ms();
        let to = step_once(&mut c, false);
        assert!(
            to < before,
            "rare overruns with healthy calibration must shrink: {before} -> {to}"
        );
        assert!(to >= ADAPTIVE_STEP_MIN_MS);
    }

    #[test]
    fn brier_degradation_pins_configured_fallback_then_recovers() {
        let mut c = AdaptiveStepController::new(400);
        // Poison calibration: drive the posterior to predict overrun ~1.0,
        // then resolve repeatedly with NO overrun (every Brier term ~1.0).
        for _ in 0..20 {
            c.posterior.observe_correction();
        }
        let mut saw_fallback = false;
        for _ in 0..15 {
            c.begin_step();
            let _entry = c.resolve_step(1.0);
            if c.fallback_active() {
                saw_fallback = true;
                assert_eq!(c.current_step_ms(), 400, "fallback pins configured value");
            }
        }
        assert!(
            saw_fallback,
            "Brier > threshold with >= 10 samples must fire fallback"
        );
        // Recovery: reset the poisoned state, then feed calm accurate steps.
        c.posterior = crate::speculation::BetaPosterior::weakly_informative();
        c.calibration = crate::speculation::CalibrationTracker::new(20);
        for _ in 0..12 {
            step_once(&mut c, false);
        }
        assert!(
            !c.fallback_active(),
            "healthy calibration must release the pin"
        );
        assert!(
            c.ledger().iter().any(|e| e.fallback_active),
            "fallback must be auditable via the ledger"
        );
    }

    #[test]
    fn holdback_grows_on_corrections_caps_at_contract_max() {
        let mut c = AdaptiveHoldbackController::new(200); // 10 frames
        let mut last = c.current_frames();
        for _ in 0..30 {
            let predicted = c.begin_batch();
            let _entry = c.resolve_verdicts(predicted, 0, 4);
            let cur = c.current_frames();
            assert!(cur >= last, "corrections must never shrink holdback");
            assert!(cur <= ADAPTIVE_HOLDBACK_MAX_FRAMES);
            last = cur;
        }
        assert_eq!(last, ADAPTIVE_HOLDBACK_MAX_FRAMES);
    }

    #[test]
    fn holdback_shrinks_late_and_never_below_floor() {
        let mut c = AdaptiveHoldbackController::new(500); // 25 frames
        for _ in 0..40 {
            let predicted = c.begin_batch();
            let _entry = c.resolve_verdicts(predicted, 9, 0);
            assert!(c.current_frames() >= ADAPTIVE_HOLDBACK_MIN_FRAMES);
        }
        assert!(
            c.current_frames() < 25,
            "sustained confirmations must eventually relax holdback"
        );
    }

    #[test]
    fn alignatt_policy_applies_adapted_holdback_width() {
        use crate::native_engine::decode::{DecodeOutput, TokenAttn, WindowStats};
        let mk = |attn: &[u32]| DecodeOutput {
            segments: vec![
                TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(9.0),
                    text: "alpha".to_owned(),
                    speaker: None,
                    confidence: Some(0.9),
                },
                TranscriptionSegment {
                    start_sec: Some(9.0),
                    end_sec: Some(9.8),
                    text: "tail".to_owned(),
                    speaker: None,
                    confidence: Some(0.9),
                },
            ],
            language: Some("en".to_owned()),
            windows: vec![WindowStats {
                avg_logprob: -0.1,
                no_speech_prob: 0.01,
                tokens: attn.len(),
                window_offset_sec: 0.0,
                token_attn: attn
                    .iter()
                    .enumerate()
                    .map(|(i, f)| TokenAttn {
                        token_index: i as u32,
                        attn_frame: *f,
                        text_bytes: Vec::new(),
                    })
                    .collect(),
            }],
            dropped_windows: Vec::new(),
            work: crate::native_engine::decode::DecodeWorkStats::default(),
            speaker_turns_ms: Vec::new(),
            word_timings: None,
        };
        // Attention at frame 492 of a 500-frame slice: the default 200 ms
        // (10 frames) holdback bars it (limit 490 < 492); relaxing to 5
        // frames (limit 495) lets the segment commit.
        let mut p = AlignAttPolicy::new(200);
        let tight = EmissionPolicy::step(&mut p, &mk(&[492]), 10.0);
        assert!(tight.commit_text.is_empty());
        p.set_holdback_frames(5);
        let relaxed = EmissionPolicy::step(&mut p, &mk(&[492]), 10.0);
        assert_eq!(relaxed.commit_text, "alpha");
    }

    #[test]
    fn listen_config_default_has_controllers_off() {
        let config = ListenConfig::default();
        assert!(!config.adaptive_controllers);
        config.validate().expect("default listen config is valid");
    }

    #[test]
    fn listen_config_rejects_every_nonfinite_float_field() {
        type Setter = fn(&mut ListenConfig, f64);
        let setters: &[(&str, Setter)] = &[
            ("buffer.max_buffer_sec", |config, value| {
                config.buffer.max_buffer_sec = value;
            }),
            ("buffer.keep_back_sec", |config, value| {
                config.buffer.keep_back_sec = value;
            }),
            ("buffer.min_tail_sec", |config, value| {
                config.buffer.min_tail_sec = value;
            }),
            ("vad.gate_db", |config, value| {
                config.vad.gate_db = value;
            }),
            ("vad.min_voice_dbfs", |config, value| {
                config.vad.min_voice_dbfs = value;
            }),
            ("vad.floor_rise_db_per_sec_silence", |config, value| {
                config.vad.floor_rise_db_per_sec_silence = value;
            }),
            ("vad.floor_rise_db_per_sec_speech", |config, value| {
                config.vad.floor_rise_db_per_sec_speech = value;
            }),
            ("max_seconds", |config, value| {
                config.max_seconds = value;
            }),
            ("max_utterance_sec", |config, value| {
                config.max_utterance_sec = value;
            }),
            ("stats_interval_sec", |config, value| {
                config.stats_interval_sec = value;
            }),
            ("capture_buffer_sec", |config, value| {
                config.capture_buffer_sec = value;
            }),
            ("confirm_drain_sec", |config, value| {
                config.confirm_drain_sec = value;
            }),
        ];

        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for &(field, setter) in setters {
                let mut config = ListenConfig::default();
                setter(&mut config, value);
                let error = config
                    .validate()
                    .expect_err("non-finite listen config must fail closed");
                assert_eq!(error.error_code(), "FW-INVALID-REQUEST");
                assert!(
                    error.to_string().contains(field),
                    "wrong field for {field}={value:?}: {error}"
                );
            }
        }
    }

    #[test]
    fn listen_config_rejects_invalid_ranges_and_buffer_relationships() {
        macro_rules! expect_invalid {
            ($field:literal, $mutate:expr) => {{
                let mut config = ListenConfig::default();
                ($mutate)(&mut config);
                let error = config
                    .validate()
                    .expect_err("invalid listen config must fail closed");
                assert_eq!(error.error_code(), "FW-INVALID-REQUEST");
                assert!(
                    error.to_string().contains($field),
                    "wrong field for {}: {error}",
                    $field
                );
            }};
        }

        expect_invalid!("step_ms", |config: &mut ListenConfig| config.step_ms = 0);
        expect_invalid!("step_ms", |config: &mut ListenConfig| {
            config.step_ms = MAX_LISTEN_STEP_MS + 1;
        });
        expect_invalid!("buffer.max_buffer_sec", |config: &mut ListenConfig| {
            config.buffer.max_buffer_sec = 0.0;
        });
        expect_invalid!("buffer.max_buffer_sec", |config: &mut ListenConfig| {
            config.buffer.max_buffer_sec = MAX_LIVE_BUFFER_SEC + 1.0;
        });
        expect_invalid!("buffer.keep_back_sec", |config: &mut ListenConfig| {
            config.buffer.keep_back_sec = -0.1;
        });
        expect_invalid!("buffer.keep_back_sec", |config: &mut ListenConfig| {
            config.buffer.keep_back_sec = config.buffer.max_buffer_sec + 0.1;
        });
        expect_invalid!("buffer.min_tail_sec", |config: &mut ListenConfig| {
            config.buffer.min_tail_sec = -0.1;
        });
        expect_invalid!("buffer.min_tail_sec", |config: &mut ListenConfig| {
            config.buffer.min_tail_sec = config.buffer.max_buffer_sec + 0.1;
        });
        expect_invalid!("vad.min_speech_ms", |config: &mut ListenConfig| {
            config.vad.min_speech_ms = 0;
        });
        expect_invalid!("vad.min_speech_ms", |config: &mut ListenConfig| {
            config.vad.min_speech_ms = MAX_LIVE_BUFFER_MS + 1;
        });
        expect_invalid!("vad.endpoint_ms", |config: &mut ListenConfig| {
            config.vad.endpoint_ms = 0;
        });
        expect_invalid!("vad.endpoint_ms", |config: &mut ListenConfig| {
            config.vad.endpoint_ms = MAX_LIVE_BUFFER_MS + 1;
        });
        expect_invalid!("vad.pre_pad_ms", |config: &mut ListenConfig| {
            config.vad.pre_pad_ms = MAX_LIVE_BUFFER_MS + 1;
        });
        expect_invalid!(
            "vad.floor_rise_db_per_sec_silence",
            |config: &mut ListenConfig| {
                config.vad.floor_rise_db_per_sec_silence = -0.1;
            }
        );
        expect_invalid!(
            "vad.floor_rise_db_per_sec_speech",
            |config: &mut ListenConfig| {
                config.vad.floor_rise_db_per_sec_speech = -0.1;
            }
        );
        expect_invalid!("vad.gate_db", |config: &mut ListenConfig| {
            config.vad.gate_db = MAX_ABS_VAD_DB + 1.0;
        });
        expect_invalid!("vad.min_voice_dbfs", |config: &mut ListenConfig| {
            config.vad.min_voice_dbfs = -(MAX_ABS_VAD_DB + 1.0);
        });
        expect_invalid!(
            "vad.floor_rise_db_per_sec_silence",
            |config: &mut ListenConfig| {
                config.vad.floor_rise_db_per_sec_silence = MAX_VAD_FLOOR_RISE_DB_PER_SEC + 1.0;
            }
        );
        expect_invalid!(
            "vad.floor_rise_db_per_sec_speech",
            |config: &mut ListenConfig| {
                config.vad.floor_rise_db_per_sec_speech = MAX_VAD_FLOOR_RISE_DB_PER_SEC + 1.0;
            }
        );
        expect_invalid!("max_seconds", |config: &mut ListenConfig| {
            config.max_seconds = -0.1;
        });
        expect_invalid!("max_utterance_sec", |config: &mut ListenConfig| {
            config.max_utterance_sec = 0.0;
        });
        expect_invalid!("stats_interval_sec", |config: &mut ListenConfig| {
            config.stats_interval_sec = -0.1;
        });
        expect_invalid!("capture_buffer_sec", |config: &mut ListenConfig| {
            config.capture_buffer_sec = 0.0;
        });
        expect_invalid!("capture_buffer_sec", |config: &mut ListenConfig| {
            config.capture_buffer_sec = MAX_LIVE_BUFFER_SEC + 1.0;
        });
        expect_invalid!("confirm_drain_sec", |config: &mut ListenConfig| {
            config.confirm_drain_sec = -0.1;
        });
        expect_invalid!("confirm_drain_sec", |config: &mut ListenConfig| {
            config.confirm_drain_sec = MAX_CONFIRM_DRAIN_SEC + 1.0;
        });
        expect_invalid!("alignatt_holdback_ms", |config: &mut ListenConfig| {
            config.alignatt_holdback_ms = MAX_LIVE_BUFFER_MS + 1;
        });
        expect_invalid!("confirm_queue_bound", |config: &mut ListenConfig| {
            config.confirm_queue_bound = 0;
        });
        expect_invalid!("confirm_queue_bound", |config: &mut ListenConfig| {
            config.confirm_queue_bound = MAX_CONFIRM_QUEUE_BOUND + 1;
        });
        expect_invalid!("source.stdin.sample_rate", |config: &mut ListenConfig| {
            config.source = ListenSource::StdinPcm {
                format: crate::capture::PcmFormat::S16le,
                sample_rate: 0,
                channels: 1,
            };
        });
        expect_invalid!("source.stdin.channels", |config: &mut ListenConfig| {
            config.source = ListenSource::StdinPcm {
                format: crate::capture::PcmFormat::S16le,
                sample_rate: 16_000,
                channels: 0,
            };
        });
        expect_invalid!("source.stdin.capture_ring", |config: &mut ListenConfig| {
            config.source = ListenSource::StdinPcm {
                format: crate::capture::PcmFormat::S16le,
                sample_rate: u32::MAX,
                channels: u16::MAX,
            };
        });
        expect_invalid!("source.stdin.resampler", |config: &mut ListenConfig| {
            config.capture_buffer_sec = 0.000_001;
            config.source = ListenSource::StdinPcm {
                format: crate::capture::PcmFormat::S16le,
                sample_rate: u32::MAX,
                channels: 1,
            };
        });
        expect_invalid!("source.stdin.resampler", |config: &mut ListenConfig| {
            config.capture_buffer_sec = 0.001;
            config.source = ListenSource::StdinPcm {
                format: crate::capture::PcmFormat::S16le,
                sample_rate: 16_000,
                channels: 65,
            };
        });
    }

    #[test]
    fn run_listen_session_validates_before_model_capture_or_output() {
        let config = ListenConfig {
            fast_model: Some("definitely-missing-listen-validation-model".to_owned()),
            capture_buffer_sec: f64::INFINITY,
            ..ListenConfig::default()
        };
        let mut emitted = false;
        let mut emit = |_value| {
            emitted = true;
            Ok(())
        };

        let error = run_listen_session(&config, &mut emit, &|| false)
            .expect_err("invalid config must fail before resolving external resources");

        assert_eq!(error.error_code(), "FW-INVALID-REQUEST");
        assert!(error.to_string().contains("capture_buffer_sec"));
        assert!(!emitted, "invalid config emitted a session event");
    }

    #[test]
    fn unknown_listen_language_fails_before_model_resolution() {
        let config = ListenConfig {
            language: Some("not-a-language".to_owned()),
            fast_model: Some("missing-model.bin".to_owned()),
            ..ListenConfig::default()
        };
        let error = run_listen_session(
            &config,
            &mut |_| panic!("invalid session reached output"),
            &|| false,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            FwError::InvalidRequest(message) if message.contains("not-a-language")
        ));
    }

    #[test]
    fn pinned_fast_lane_names_do_not_capture_explicit_paths() {
        use crate::model_distribution::FastLaneModel;

        assert_eq!(pinned_fast_lane_model("tiny"), Some(FastLaneModel::Tiny));
        assert_eq!(
            pinned_fast_lane_model("TINY.EN"),
            Some(FastLaneModel::TinyEn)
        );
        assert_eq!(pinned_fast_lane_model("./tiny"), None);
        assert_eq!(pinned_fast_lane_model("/models/tiny.en"), None);
    }

    #[test]
    fn explicit_fast_model_path_remains_selectable() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("tiny.en");
        let mut header = [0_u8; 48];
        header[0..4].copy_from_slice(&0x6767_6d6c_u32.to_le_bytes());
        header[44..48].copy_from_slice(&1_i32.to_le_bytes());
        std::fs::write(&path, header).expect("write model header");

        let config = ListenConfig {
            fast_model: Some(path.to_string_lossy().into_owned()),
            ..ListenConfig::default()
        };
        let (resolved, label, warning) = resolve_fast_model_path(&config, &|| false)
            .expect("an explicit custom path remains supported");

        assert_eq!(
            resolved.path(),
            path.canonicalize().expect("canonical fixture")
        );
        assert_eq!(label, path.to_string_lossy().into_owned());
        assert!(warning.is_none());
    }

    #[test]
    fn fallback_authentication_cancellation_wins_over_primary_miss() {
        let directory = tempfile::tempdir().expect("tempdir");
        let config = ListenConfig {
            fast_model: Some(
                directory
                    .path()
                    .join("missing-custom-model.bin")
                    .to_string_lossy()
                    .into_owned(),
            ),
            ..ListenConfig::default()
        };

        let error = resolve_fast_model_path(&config, &|| true)
            .expect_err("fallback cancellation must remain authoritative");
        assert!(matches!(error, FwError::Cancelled(_)));
    }
}
