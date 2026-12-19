//! Real native whisper.cpp engine (bd-jryr).
//!
//! This module is the in-process, pure-Rust whisper engine. It runs genuine
//! ASR inference through [`crate::native_engine`] — it parses a ggml model,
//! computes the log-mel frontend, and runs the encoder/decoder forward passes
//! — and contains **no canned phrases, no mock segmentation, and no subprocess
//! execution**. The former "pilot" that fabricated deterministic phrases from
//! audio-energy regions is gone; the real decoder decides what (and when) words
//! were spoken.
//!
//! ## Model resolution & availability
//!
//! [`run`] resolves the model from `request.model`, falling back to
//! `$FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL`. With neither set it returns
//! [`FwError::BackendUnavailable`] carrying the model resolver's own
//! search-dir-listing message (actionable: drop a `ggml-*.bin` in a search dir,
//! or set the env var). [`is_available`] is now **honest**: it reports `true`
//! only when a usable model header exists (either the configured default
//! resolves, or any `ggml-*.bin` with a valid header sits in a search dir). The
//! old always-`true` lie is dead — with no model, the router stays bridge-only
//! instead of advertising a fake native recovery path.
//!
//! ## Silence pre-gate
//!
//! Before loading the model (a multi-GB cost for large models), [`run`] runs
//! the cheap energy analyzer ([`analyze_wav_with_token`]). If every decoded PCM
//! sample is exactly zero, it returns an empty-but-valid result tagged
//! `"silence": true` **without loading any weights**. Otherwise the energy
//! analysis is ignored for segmentation: the real engine, not waveform energy,
//! decides segment boundaries.
//!
//! ## Word timestamps
//!
//! When attention-DTW timings are available, raw decoder-grid observations are
//! normalized once into positive, non-overlapping half-open projection units
//! before they can reach diarization. The raw-output metadata distinguishes
//! real DTW units from the explicit segment interpolation fallback.

use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::conformance::DTW_PROJECTION_SCHEMA_VERSION;
#[cfg(test)]
use crate::diarization_projection::CanonicalProjectionUnit;
use crate::diarization_projection::{
    CANONICAL_PROJECTION_EPSILON_SEC, CANONICAL_PROJECTION_MIN_DURATION_SEC,
    ProjectionUnitProvenance, normalize_dtw_projection_units, word_byte_starts,
};
use crate::error::{FwError, FwResult};
use crate::model::{
    BackendKind, DiarizationEngine, TimestampLevel, TranscribeRequest, TranscriptionResult,
    TranscriptionSegment, WordTimestampParams,
};
use crate::native_engine::dtw::WordTiming;
use crate::native_engine::{self, WhisperHParams, decode};

use super::native_audio::analyze_wav_with_token;
use super::{requested_audio_window, shift_decode_output, tag_audio_window};

/// Stable schema tag for the honest native raw-output metadata.
const SCHEMA_VERSION: &str = "native-v2";

/// Word-timestamp post-processing mode derived from the request.
///
/// `pub(crate)` so sibling native engines (e.g. `insanely_fast_native`) reuse
/// the same word-splitting/grouping policy rather than re-deriving it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WordTimestampMode {
    /// No word-level splitting: keep the engine's native segments.
    None,
    /// Split every segment into individual words.
    Word,
    /// Split into words, then regroup runs of words up to `max_len` characters.
    MaxLen(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DtwProjectionReport {
    input_engine_segments: usize,
    input_timed_segments: usize,
    canonical_units: usize,
    output_segments: usize,
    decoder_word_units: usize,
    interpolated_fallback_units: usize,
    segment_geometry_fallback_units: usize,
    interpolated_fallback_segments: usize,
    segment_geometry_fallback_segments: usize,
    clamped_units: usize,
    expanded_units: usize,
    timestamps_suppressed: bool,
    word_aligned_safe: bool,
}

impl DtwProjectionReport {
    fn fallback_reasons(&self) -> Vec<&'static str> {
        let mut reasons = Vec::with_capacity(3);
        if self.interpolated_fallback_segments > 0 {
            reasons.push("missing_decoder_word_timestamps");
        }
        if self.segment_geometry_fallback_segments > 0 {
            reasons.push("insufficient_parent_duration_for_millisecond_word_units");
        }
        if self.timestamps_suppressed {
            reasons.push("timestamps_suppressed_by_request");
        }
        reasons
    }

    fn to_json(&self) -> Value {
        json!({
            "schema_version": DTW_PROJECTION_SCHEMA_VERSION,
            "unit": "seconds",
            "interval_semantics": "half_open",
            "timestamp_epsilon_sec": CANONICAL_PROJECTION_EPSILON_SEC,
            "minimum_duration_sec": CANONICAL_PROJECTION_MIN_DURATION_SEC,
            "input_engine_segments": self.input_engine_segments,
            "input_timed_segments": self.input_timed_segments,
            "canonical_units": self.canonical_units,
            "output_segments": self.output_segments,
            "decoder_word_units": self.decoder_word_units,
            "interpolated_fallback_units": self.interpolated_fallback_units,
            "segment_geometry_fallback_units": self.segment_geometry_fallback_units,
            "interpolated_fallback_segments": self.interpolated_fallback_segments,
            "segment_geometry_fallback_segments": self.segment_geometry_fallback_segments,
            "clamped_units": self.clamped_units,
            "expanded_units": self.expanded_units,
            "fallback_reasons": self.fallback_reasons(),
            "word_aligned_safe": self.word_aligned_safe,
            "supported_provenance": ProjectionUnitProvenance::supported_labels(),
        })
    }
}

#[derive(Debug, Clone)]
struct DtwSegmentsOutcome {
    segments: Vec<TranscriptionSegment>,
    /// Engine segment each output unit came from (1:1 with `segments` unless
    /// a `MaxLen` grouping merged units).
    unit_source_segments: Vec<usize>,
    #[cfg(test)]
    canonical_units: Vec<CanonicalProjectionUnit>,
    report: DtwProjectionReport,
}

/// `raw_output` key of the [`DiarizationWordUnitPlan`].
pub(crate) const DIARIZATION_WORD_UNITS_KEY: &str = "diarization_word_units";

/// How the per-word units emitted only so native diarization can attribute
/// speakers word by word map back onto the engine's own segments.
///
/// The caller did not ask for word-level output, so once speakers are
/// attributed the orchestrator collapses the units back with [`Self::regroup`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct DiarizationWordUnitPlan {
    /// Number of word units the backend emitted.
    pub(crate) units: usize,
    /// One entry per engine segment that produced units, in order.
    pub(crate) segments: Vec<EngineSegmentUnits>,
}

/// One engine segment and the contiguous word-unit range it produced.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct EngineSegmentUnits {
    pub(crate) unit_start: usize,
    pub(crate) unit_end: usize,
    pub(crate) start_sec: Option<f64>,
    pub(crate) end_sec: Option<f64>,
    pub(crate) text: String,
}

impl DiarizationWordUnitPlan {
    /// The plan a native backend recorded in its `raw_output`, if any.
    pub(crate) fn recorded(raw_output: &Value) -> Option<Self> {
        let plan = raw_output.get(DIARIZATION_WORD_UNITS_KEY)?;
        serde_json::from_value(plan.clone()).ok()
    }

    /// Plan from the engine segments and each unit's source segment index;
    /// `None` if an index does not name an engine segment.
    fn new(
        engine_segments: &[TranscriptionSegment],
        unit_source_segments: &[usize],
    ) -> Option<Self> {
        let mut segments = Vec::new();
        let mut unit_start = 0;
        while let Some(&source) = unit_source_segments.get(unit_start) {
            let run = unit_source_segments[unit_start..]
                .iter()
                .take_while(|&&index| index == source)
                .count();
            let engine = engine_segments.get(source)?;
            segments.push(EngineSegmentUnits {
                unit_start,
                unit_end: unit_start + run,
                start_sec: engine.start_sec,
                end_sec: engine.end_sec,
                text: engine.text.trim().to_owned(),
            });
            unit_start += run;
        }
        Some(Self {
            units: unit_source_segments.len(),
            segments,
        })
    }

    /// Collapse speaker-attributed word units into the engine's segments,
    /// split only where the attributed speaker changes. A run covering a whole
    /// engine segment keeps that segment's text and timestamps; a split keeps
    /// the engine bounds at the segment's outer edges and the word units'
    /// times at the speaker change.
    ///
    /// Returns `None` (keep the units) when `units` no longer has the shape
    /// this plan describes.
    pub(crate) fn regroup(
        &self,
        units: &[TranscriptionSegment],
    ) -> Option<Vec<TranscriptionSegment>> {
        if !self.describes(units) {
            return None;
        }

        let mut regrouped = Vec::with_capacity(self.segments.len());
        for segment in &self.segments {
            let words = &units[segment.unit_start..segment.unit_end];
            let starts =
                word_byte_starts(&segment.text, words.iter().map(|word| word.text.as_str()))?;
            let mut run_start = 0;
            while run_start < words.len() {
                let speaker = &words[run_start].speaker;
                let run_end = run_start
                    + words[run_start..]
                        .iter()
                        .take_while(|word| &word.speaker == speaker)
                        .count();
                let run = &words[run_start..run_end];
                let whole = run_start == 0 && run_end == words.len();
                let confidences: Vec<f64> = run.iter().filter_map(|word| word.confidence).collect();
                regrouped.push(TranscriptionSegment {
                    start_sec: if run_start == 0 {
                        segment.start_sec
                    } else {
                        run[0].start_sec
                    },
                    end_sec: if run_end == words.len() {
                        segment.end_sec
                    } else {
                        run[run.len() - 1].end_sec
                    },
                    text: if whole {
                        segment.text.clone()
                    } else {
                        segment.text[starts[run_start]..starts[run_end]]
                            .trim_end()
                            .to_owned()
                    },
                    speaker: speaker.clone(),
                    confidence: run_confidence(&confidences),
                });
                run_start = run_end;
            }
        }
        Some(regrouped)
    }

    /// Whether the segments' ranges tile exactly these units.
    fn describes(&self, units: &[TranscriptionSegment]) -> bool {
        let mut expected_start = 0;
        for segment in &self.segments {
            if segment.unit_start != expected_start || segment.unit_end <= segment.unit_start {
                return false;
            }
            expected_start = segment.unit_end;
        }
        expected_start == self.units && units.len() == self.units
    }

    /// The engine's segments cut to the words `owned` accepts, for a caller
    /// that decodes overlapping windows. Each keeps the engine's text between
    /// its first and last remaining word, and those words' outer times.
    ///
    /// Returns `None` when `units` no longer has the shape this plan describes.
    pub(crate) fn owned_phrases(
        &self,
        units: &[TranscriptionSegment],
        owned: impl Fn(&TranscriptionSegment) -> bool,
    ) -> Option<Vec<Phrase>> {
        if !self.describes(units) {
            return None;
        }
        let mut phrases = Vec::with_capacity(self.segments.len());
        for segment in &self.segments {
            let words = &units[segment.unit_start..segment.unit_end];
            let starts =
                word_byte_starts(&segment.text, words.iter().map(|word| word.text.as_str()))?;
            let (Some(first), Some(last)) = (
                words.iter().position(&owned),
                words.iter().rposition(&owned),
            ) else {
                continue;
            };
            let text = segment.text[starts[first]..starts[last + 1]].trim_end();
            let words = words[first..=last].to_vec();
            let confidences: Vec<f64> = words.iter().filter_map(|word| word.confidence).collect();
            phrases.push(Phrase {
                segment: TranscriptionSegment {
                    start_sec: words[0].start_sec,
                    end_sec: words[words.len() - 1].end_sec,
                    text: text.to_owned(),
                    speaker: None,
                    confidence: run_confidence(&confidences),
                },
                words,
            });
        }
        Some(phrases)
    }

    /// The word units of `segments`, and the plan that collapses them back,
    /// so that speakers can be assigned word by word. Words come from
    /// `phrases`, which are in the same order but may include some that are
    /// gone from `segments`. A segment without its words is its own unit.
    pub(crate) fn from_phrases(
        segments: &[TranscriptionSegment],
        phrases: &[Phrase],
    ) -> (Vec<TranscriptionSegment>, Self) {
        let mut units = Vec::new();
        let mut planned = Vec::with_capacity(segments.len());
        let mut remaining = phrases;
        for segment in segments {
            let unit_start = units.len();
            let found = remaining
                .iter()
                .enumerate()
                .find_map(|(index, phrase)| Some((index, phrase.words_of(segment)?)));
            if let Some((index, words)) = found {
                units.extend_from_slice(words);
                remaining = &remaining[index + 1..];
            } else {
                units.push(segment.clone());
            }
            planned.push(EngineSegmentUnits {
                unit_start,
                unit_end: units.len(),
                start_sec: segment.start_sec,
                end_sec: segment.end_sec,
                text: segment.text.clone(),
            });
        }
        let plan = Self {
            units: units.len(),
            segments: planned,
        };
        (units, plan)
    }
}

/// A segment and the word units it covers; no words when the backend gave none.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Phrase {
    pub(crate) segment: TranscriptionSegment,
    pub(crate) words: Vec<TranscriptionSegment>,
}

impl From<TranscriptionSegment> for Phrase {
    fn from(segment: TranscriptionSegment) -> Self {
        Self {
            segment,
            words: Vec::new(),
        }
    }
}

impl Phrase {
    /// The words of `segment` if it is this phrase, possibly without leading
    /// words that repeated the end of the previous window.
    fn words_of(&self, segment: &TranscriptionSegment) -> Option<&[TranscriptionSegment]> {
        if self.words.is_empty() || segment.end_sec != self.segment.end_sec {
            return None;
        }
        let removed = self.segment.text.strip_suffix(segment.text.as_str())?.len();
        let words = self.words.iter().map(|word| word.text.as_str());
        let first = word_byte_starts(&self.segment.text, words)?
            .iter()
            .position(|&start| start == removed)?;
        self.words.get(first..).filter(|words| !words.is_empty())
    }
}

/// The confidence of one regrouped run: the mean of its words' values, or
/// `None` when no word has one. Every word unit of an engine segment carries
/// that segment's value, so a uniform run returns the value itself: summing n
/// copies and dividing by n can drift by an ulp (`(0.1 + 0.1 + 0.1) / 3` is
/// `0.10000000000000002`), which made `acceleration.raw_confidences` differ
/// from the backend's own value after a diarization regroup.
fn run_confidence(confidences: &[f64]) -> Option<f64> {
    let (&first, rest) = confidences.split_first()?;
    if rest.iter().all(|value| value.to_bits() == first.to_bits()) {
        return Some(first);
    }
    Some(confidences.iter().sum::<f64>() / confidences.len() as f64)
}

/// Map the request's [`WordTimestampParams`] to a [`WordTimestampMode`].
///
/// Mirrors the historical control flow: `max_len` (when present) decides the
/// shape (`0` disables, `1` = per-word, `>1` = grouped), otherwise any of
/// `enabled` / `token_threshold` / `token_sum_threshold` enables per-word split.
pub(crate) fn word_timestamp_mode(params: Option<&WordTimestampParams>) -> WordTimestampMode {
    let Some(params) = params else {
        return WordTimestampMode::None;
    };

    if let Some(max_len) = params.max_len {
        return match max_len {
            0 => WordTimestampMode::None,
            1 => WordTimestampMode::Word,
            _ => WordTimestampMode::MaxLen(max_len),
        };
    }

    if params.enabled || params.token_threshold.is_some() || params.token_sum_threshold.is_some() {
        WordTimestampMode::Word
    } else {
        WordTimestampMode::None
    }
}

/// The word-timestamp mode a request asks for: its explicit
/// `word_timestamps` params, else whisper.cpp's `--max-segment-length`
/// (`-ml N`: 1 = one word per segment, N > 1 = segments of at most N
/// characters, regrouped at word boundaries like `-ml N -sow`).
pub(crate) fn request_word_timestamp_mode(request: &TranscribeRequest) -> WordTimestampMode {
    if let Some(params) = request.backend_params.word_timestamps.as_ref() {
        return word_timestamp_mode(Some(params));
    }
    let max_segment_length = request
        .backend_params
        .decoding
        .as_ref()
        .and_then(|decoding| decoding.max_segment_length);
    match max_segment_length {
        Some(max_len) => word_timestamp_mode(Some(&WordTimestampParams {
            max_len: Some(max_len),
            ..WordTimestampParams::default()
        })),
        // insanely-fast-whisper's `--timestamp-level word`: one segment per word.
        None if request.backend_params.timestamp_level == Some(TimestampLevel::Word) => {
            WordTimestampMode::Word
        }
        None => WordTimestampMode::None,
    }
}

/// Whether this native request needs the decoder's attention-DTW observations.
/// Every in-process diarizer projects an independent turn timeline onto ASR
/// words; explicit word output and subtitle length limits need the same data.
/// Speculative windows overlap, and only words can be assigned to one window:
/// merging whole phrases repeats whatever both windows decoded.
pub(crate) fn request_needs_dtw(request: &TranscribeRequest) -> bool {
    !request.backend_params.no_timestamps
        && (request_word_timestamp_mode(request) != WordTimestampMode::None
            || request.backend_params.split_on_word
            || request.backend_params.speculative.is_some()
            || native_acoustic_diarization_requested(request))
}

/// One shared projection result for all native backend routes. The metadata
/// travels with the segments so a caller cannot advertise interpolation as DTW
/// or lose the regroup plan needed after acoustic speaker attribution.
#[derive(Debug)]
pub(crate) struct NativeSegmentProjection {
    pub(crate) segments: Vec<TranscriptionSegment>,
    /// The original ASR text, independent of word/subtitle output geometry.
    /// Joining projected words would insert spaces into unspaced scripts.
    pub(crate) transcript: String,
    dtw_projection: Option<DtwProjectionReport>,
    word_unit_plan: Option<DiarizationWordUnitPlan>,
    word_timestamps: &'static str,
}

impl NativeSegmentProjection {
    pub(crate) fn annotate_raw_output(&self, raw_output: &mut Value) {
        if let Value::Object(map) = raw_output {
            map.insert("word_timestamps".to_owned(), json!(self.word_timestamps));
            if let Some(report) = &self.dtw_projection {
                map.insert("projection_timeline".to_owned(), report.to_json());
            }
            if let Some(plan) = &self.word_unit_plan {
                map.insert(DIARIZATION_WORD_UNITS_KEY.to_owned(), json!(plan));
            }
        }
    }
}

/// Shape decoder output using genuine DTW observations when present, and the
/// explicitly tagged interpolation fallback otherwise. Missing timing vectors
/// remain attached to their original segments; invalid timing geometry fails
/// closed through the canonical normalizer.
pub(crate) fn project_native_segments(
    request: &TranscribeRequest,
    engine_segments: &[TranscriptionSegment],
    word_timings: Option<&[Vec<WordTiming>]>,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<NativeSegmentProjection> {
    let word_mode = request_word_timestamp_mode(request);
    let split_on_word = request.backend_params.split_on_word;
    let no_timestamps = request.backend_params.no_timestamps;
    let transcript = engine_segments
        .iter()
        .map(|segment| segment.text.trim())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if let Some(timings) = word_timings
        && timings.len() > engine_segments.len()
    {
        return Err(FwError::InvalidRequest(format!(
            "dtw projection normalization [FW-DTW-PROJECTION-EXTRA-SEGMENTS]: received {} timing vectors for {} engine segments",
            timings.len(),
            engine_segments.len()
        )));
    }
    if let Some(timings) = word_timings.filter(|timings| timings.iter().any(|w| !w.is_empty())) {
        let outcome =
            build_segments_dtw(engine_segments, timings, word_mode, no_timestamps, token)?;
        let word_unit_plan = (word_mode == WordTimestampMode::None && !split_on_word)
            .then(|| DiarizationWordUnitPlan::new(engine_segments, &outcome.unit_source_segments))
            .flatten();
        Ok(NativeSegmentProjection {
            segments: outcome.segments,
            transcript,
            dtw_projection: Some(outcome.report),
            word_unit_plan,
            word_timestamps: "dtw",
        })
    } else {
        Ok(NativeSegmentProjection {
            segments: build_segments(
                engine_segments,
                word_mode,
                split_on_word,
                no_timestamps,
                token,
            )?,
            transcript,
            dtw_projection: None,
            word_unit_plan: None,
            word_timestamps: if word_mode != WordTimestampMode::None || split_on_word {
                "interpolated"
            } else {
                "none"
            },
        })
    }
}

/// Honestly report whether the native whisper.cpp engine can run.
///
/// Availability is probed **without a request context** (the router calls this
/// before dispatch), so the policy is:
///
/// 1. If `$FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL` is set, report the validity of
///    that exact operator choice. An invalid explicit default never falls
///    through to a different model.
/// 2. Otherwise, use the native engine's canonical resolver, which prefers the
///    hash-pinned release package and then considers valid local GGML files.
///
/// Never panics or performs any network access (header-only sniffing).
///
/// # Caching
///
/// The underlying probe ([`is_available_uncached`]) re-scans up to five model
/// directories and header-sniffs every `ggml-*.bin` it finds. That is cheap in
/// isolation but the router calls `is_available` on *every* routing decision and
/// the robot health endpoint iterates all three engines, so the same scan was
/// being repeated many times per second under load. We memoize the result
/// behind a process-global [`Mutex`] with a short [`AVAILABILITY_TTL`] so bursts
/// of probes collapse to one scan, while a freshly-provisioned model file still
/// becomes visible within the TTL window — important for tests that create a
/// model file mid-process and then probe availability. Tests that need the cache
/// cleared immediately can call [`reset_availability_cache`] (test-only).
#[must_use]
pub fn is_available() -> bool {
    let now = Instant::now();
    {
        let guard = availability_cache()
            .lock()
            .expect("availability cache lock");
        if let Some((stamped, value)) = *guard
            && now.duration_since(stamped) < AVAILABILITY_TTL
        {
            return value;
        }
    }
    let value = is_available_uncached();
    let mut guard = availability_cache()
        .lock()
        .expect("availability cache lock");
    *guard = Some((Instant::now(), value));
    value
}

/// Time-to-live for the [`is_available`] memoization. Two seconds is short
/// enough that a model file created mid-process (the worst case is a test that
/// drops a `ggml-*.bin` in a search dir and immediately re-probes) is observed
/// promptly, yet long enough that the per-routing-decision and per-health-check
/// probe bursts collapse to a single directory scan.
const AVAILABILITY_TTL: Duration = Duration::from_secs(2);

/// Process-global cache of the most recent availability probe: `(taken_at,
/// available)`. Lazily initialized; guarded by a [`Mutex`] because probes can
/// race across the async runtime's worker threads.
fn availability_cache() -> &'static Mutex<Option<(Instant, bool)>> {
    static CACHE: std::sync::OnceLock<Mutex<Option<(Instant, bool)>>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

/// Clear the [`is_available`] memoization so the next probe re-scans the model
/// search dirs. Test-only: in-process tests that toggle availability (e.g. by
/// creating or removing a model file) need a deterministic flip without waiting
/// for [`AVAILABILITY_TTL`].
#[cfg(test)]
pub(crate) fn reset_availability_cache() {
    *availability_cache()
        .lock()
        .expect("availability cache lock") = None;
}

/// The uncached availability probe. Performs the actual directory scan and
/// header sniffing; see [`is_available`] for the memoizing wrapper.
fn is_available_uncached() -> bool {
    native_engine::configured_or_release_model_available()
}

/// Number of leading bytes covering the ggml magic plus the eleven `i32`
/// hparams (`4 + 11 * 4`). Duplicated from the parser so availability sniffing
/// needs no private engine internals.
const HEADER_SNIFF_LEN: usize = 48;

/// ggml file magic (`"ggml"` as a little-endian `u32`).
const GGML_MAGIC: u32 = 0x6767_6d6c;

/// Sniff `path`'s 48-byte ggml header into [`WhisperHParams`], or `None` when the
/// file is unreadable, too short, carries the wrong magic, or declares an
/// unsupported `ftype`.
///
/// Header-only: 48 bytes, no weight load, no network, never panics. The eleven
/// `i32` hparams follow the magic in declaration order.
pub(super) fn header_hparams(path: &Path) -> Option<WhisperHParams> {
    use std::io::Read as _;
    let mut file = std::fs::File::open(path).ok()?;
    let mut buf = [0u8; HEADER_SNIFF_LEN];
    file.read_exact(&mut buf).ok()?;
    if u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) != GGML_MAGIC {
        return None;
    }
    let field = |i: usize| -> i32 {
        let o = 4 + i * 4;
        i32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
    };
    let ftype = field(10);
    if !native_engine::ggml::supports_model_ftype(ftype) {
        return None;
    }
    Some(WhisperHParams {
        n_vocab: field(0),
        n_audio_ctx: field(1),
        n_audio_state: field(2),
        n_audio_head: field(3),
        n_audio_layer: field(4),
        n_text_ctx: field(5),
        n_text_state: field(6),
        n_text_head: field(7),
        n_text_layer: field(8),
        n_mels: field(9),
        ftype,
    })
}

/// Machine-checked answers to "what can the native engine actually do right
/// now?" — the ground truth behind the three native engines' reported
/// [`EngineCapabilities`](crate::model::EngineCapabilities) (bd-0522).
///
/// Every field is a probe of this build, this machine, and the model the engine
/// would load if asked, rather than a hand-maintained constant that drifts from
/// reality. Cheap enough to call per health check: one 48-byte header read, no
/// weight load, no network, never panics.
///
/// Model *presence* is deliberately absent here: [`is_available`] already
/// answers it, and a capability probe that disagreed with it would be the very
/// drift this type exists to prevent. With no model both model-derived fields
/// are `false`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NativeProbe {
    /// The selected translation checkpoint can produce English output.
    pub translation: bool,
    /// DTW alignment heads resolve for the resolved model, so word timestamps
    /// come from real cross-attention alignment.
    pub word_timestamps: bool,
    /// A real GPU encoder path is compiled in and enabled on this machine.
    pub gpu: bool,
}

/// Probe what the native engine can actually do (see [`NativeProbe`]).
///
/// Selects the same model specification [`run`] would:
/// `$FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL` first, otherwise the default release
/// package. Discovery validates only the bounded header; execution separately
/// authenticates the complete release artifact before loading tensors.
pub(crate) fn capability_probe() -> NativeProbe {
    let gpu = native_engine::encoder::gpu_encoder_available();

    let configured = native_engine::default_model_spec();
    let asr = super::NativeAsrModel::select(None, configured.clone(), false);
    let translation = super::NativeAsrModel::select(None, configured, true);
    let header = |selection: &super::NativeAsrModel| header_hparams(&selection.probe_path()?);
    let word_timestamps = header(&asr).is_some_and(|params| {
        !native_engine::dtw::alignment_heads(&params, Some(asr.spec())).is_empty()
    });
    NativeProbe {
        translation: header(&translation).is_some_and(|params| params.supports_translation()),
        word_timestamps,
        gpu,
    }
}

/// Build the [`decode::DecodeParams`] for a request.
///
/// `want_dtw_words` enables cross-attention recording + DTW word-timestamp
/// computation in the engine (bd-rjsx); `spec` is passed through as the
/// alignment-head preset hint (e.g. `"tiny.en"`).
fn decode_params(
    request: &TranscribeRequest,
    want_dtw_words: bool,
    spec: &str,
) -> decode::DecodeParams {
    let n_threads = super::request_compute_threads(request);
    let mut params = decode::DecodeParams {
        language: request.language.clone(),
        translate: request.translate,
        // Initial prompt (whisper `--prompt`): the engine tokenizes it and seeds
        // the first window's carried context. Empty → no-op.
        initial_prompt: request
            .backend_params
            .prompt
            .clone()
            .filter(|p| !p.is_empty()),
        // whisper `--carry-initial-prompt`: the prompt prefixes every window.
        carry_initial_prompt: request.backend_params.carry_initial_prompt,
        // Beam width (whisper `--beam-size`): the engine beam-searches temp-0
        // windows when > 1; the decoder clamps to [1, 8]. None → greedy.
        beam_size: request
            .backend_params
            .decoding
            .as_ref()
            .and_then(|d| d.beam_size)
            .map(|n| n as usize),
        // Suppress non-speech tokens (whisper `--suppress-nst`) for cleaner text.
        suppress_nst: request.backend_params.suppress_nst,
        // Max carried context (whisper `--max-context`); 0 disables prompt carry.
        max_context: request
            .backend_params
            .decoding
            .as_ref()
            .and_then(|d| d.max_context),
        // Untimed decoding moves on 30 s at a time and loses whatever a window's
        // text did not reach (bd-ez5c), so `--no-timestamps` only hides the times.
        timestamps: true,
        n_threads,
        // No request field maps to whisper's text-context cap today; use the
        // decoder default (`n_text_ctx/2 - 4`). Plumbed here so a future knob
        // has an obvious home.
        max_text_ctx: None,
        word_timestamps: want_dtw_words,
        model_hint: if want_dtw_words {
            Some(spec.to_owned())
        } else {
            None
        },
        // Full encoder context unless the request passes `--audio-ctx`
        // (applied by `apply_native_decode_controls` below).
        audio_ctx: decode::AudioCtxPolicy::Full,
        bypass_transcript_cache: false,
        record_token_attn: false,
        ..decode::DecodeParams::default()
    };
    super::apply_native_decode_controls(&mut params, request);
    params
}

/// Bridge an optional orchestrator [`CancellationToken`] into the engine's
/// `checkpoint` closure shape (`Fn() -> FwResult<()>`).
fn checkpoint_for(
    token: Option<&crate::orchestrator::CancellationToken>,
) -> impl Fn() -> FwResult<()> + '_ {
    move || token.map_or(Ok(()), crate::orchestrator::CancellationToken::checkpoint)
}

/// Run real native whisper inference over `normalized_wav` (guaranteed 16 kHz
/// mono PCM16 by the pipeline) and return a [`TranscriptionResult`].
///
/// See the module docs for the model-resolution, silence pre-gate, and
/// word-timestamp policies.
///
/// # Errors
///
/// - [`FwError::BackendUnavailable`] when no model can be resolved.
/// - [`FwError::Io`] / [`FwError::InvalidRequest`] when the WAV cannot be read.
/// - [`FwError::Cancelled`] when the cancellation token's deadline expires.
/// - Whatever model-load or decode errors the native engine surfaces.
pub fn run(
    request: &TranscribeRequest,
    normalized_wav: &Path,
    work_dir: &Path,
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<TranscriptionResult> {
    // `--threads` bounds the model load and the decode alike
    // (bd-threads-flag-unbounded-f4pq).
    super::with_native_timeout(timeout, token, |token| {
        super::with_native_compute(request, super::request_compute_threads(request), || {
            run_in_compute_pool(
                request,
                normalized_wav,
                work_dir,
                timeout,
                Some(token),
                None,
            )
        })
    })
}

fn run_in_compute_pool(
    request: &TranscribeRequest,
    normalized_wav: &Path,
    _work_dir: &Path,
    _timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
    on_segment: Option<&(dyn Fn(TranscriptionSegment) + Sync)>,
) -> FwResult<TranscriptionResult> {
    let t_backend = std::time::Instant::now();
    if let Some(tok) = token {
        tok.checkpoint()?;
    }

    // Select the model spec up front. Package authentication stays below the
    // silence pre-gate so silent clips avoid hashing multi-GB weights.
    let selection = super::NativeAsrModel::for_request(BackendKind::WhisperCpp, request);
    selection.validate_task(request)?;
    let spec = selection.spec().to_owned();

    // Requested audio window (bd-vgod): `--offset-ms` / `--duration-ms` slice
    // the normalized PCM before decode, so wall-clock scales with the slice.
    let audio_window = requested_audio_window(request);

    // Silence pre-gate: the energy analyzer is cheap; loading a (potentially
    // multi-GB) model is not. Only exactly zero PCM skips the load; an empty
    // energy-VAD region list can also describe quiet or brief speech.
    // A windowed request skips the whole-file pre-gate: the analyzer scans
    // the full clip, so its verdict would not describe the requested slice.
    if audio_window.is_none() {
        let analysis =
            analyze_wav_with_token(normalized_wav, request.backend_params.duration_ms, token)?;
        if let Some(analysis) = analysis.as_ref()
            && analysis.is_digital_silence()
        {
            return Ok(silence_result(request, &spec, analysis.duration_ms));
        }
    }

    if let Some(tok) = token {
        tok.checkpoint()?;
    }

    // Resolve + load the model (cached). A resolution miss here is unavailable.
    let is_cancelled = || token.is_some_and(|token| token.checkpoint().is_err());
    let model_source = selection.resolve(&is_cancelled)
        .map_err(|error| match error {
            error @ FwError::Cancelled(_) => token
                .and_then(|token| token.checkpoint().err())
                .unwrap_or(error),
            error @ FwError::StageTimeout { .. } => error,
            other => FwError::BackendUnavailable(format!(
                "{other}; select a model with --model or FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL, or provision the default with `{}`", selection.install_hint()
            )),
        })?;
    let model_path = model_source.path().to_path_buf();
    let checkpoint = checkpoint_for(token);
    let model = model_source.load_with_checkpoint(&checkpoint)?;

    // Keep short clips resident for the transcript cache and stream bounded
    // PCM/mel windows for long recordings. Requested excerpts retain their
    // own frontend boundary; timestamps shift back to source time below.
    let Some((mut input, window_offset_ms)) =
        crate::audio::read_native_transcription_input_with_checkpoint(
            normalized_wav,
            audio_window,
            &checkpoint,
        )?
    else {
        // Offset at/past EOF: an empty-but-valid result, honestly tagged with
        // the requested (empty) window, beats a decode error for a region probe.
        let mut result = silence_result(request, &spec, 0);
        tag_audio_window(&mut result.raw_output, audio_window, true);
        return Ok(result);
    };

    if let Some(tok) = token {
        tok.checkpoint()?;
    }

    // `--detect-language-only` (whisper `--detect-language`): report the
    // detected language and its posterior without decoding any text.
    if request.backend_params.detect_language_only {
        let detection = match &mut input {
            crate::audio::NativeTranscriptionInput::Samples(samples) => {
                model.detect_language(samples, &checkpoint)?
            }
            #[cfg(not(target_arch = "wasm32"))]
            crate::audio::NativeTranscriptionInput::Source(source) => {
                decode::detect_language_source(model.loaded(), source, &checkpoint)?
            }
        };
        return Ok(super::native_language_detection_result(
            BackendKind::WhisperCpp,
            "whisper.cpp-native",
            &spec,
            &detection,
        ));
    }

    // Word-timestamp policy: decide whether to ask the engine for real
    // attention-DTW word times. DTW runs when per-word output is requested
    // (a word/maxlen split or `split_on_word`) — the engine then records
    // cross-attention and aligns each word to audio frames (bd-rjsx).
    let word_mode = request_word_timestamp_mode(request);
    let want_dtw = request_needs_dtw(request);

    let params = decode_params(request, want_dtw, &spec);
    let stream = on_segment.map(|callback| {
        Mutex::new(NativeStreamProjector::new(
            request,
            token,
            callback,
            window_offset_ms as f64 / 1000.0,
        ))
    });
    let window_hook = |segments: &[TranscriptionSegment], timings: Option<&[Vec<WordTiming>]>| {
        stream
            .as_ref()
            .expect("window hook requires a stream")
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_window(segments, timings)
    };
    let on_window = stream
        .as_ref()
        .map(|_| &window_hook as decode::WindowHook<'_>);
    let mut output = match &mut input {
        crate::audio::NativeTranscriptionInput::Samples(samples) => {
            decode::transcribe_samples_with_window_hook(
                model.loaded(),
                samples,
                &params,
                &checkpoint,
                on_window,
            )?
        }
        #[cfg(not(target_arch = "wasm32"))]
        crate::audio::NativeTranscriptionInput::Source(source) => {
            decode::transcribe_source_with_window_hook(
                model.loaded(),
                source,
                &params,
                &checkpoint,
                on_window,
            )?
        }
    };

    // Shift every emitted timestamp back into the source-file timebase so a
    // windowed run stays aligned with diarization, VAD, and alignment stages
    // that operate on the full normalized clip.
    if window_offset_ms > 0 {
        shift_decode_output(&mut output, window_offset_ms as f64 / 1000.0);
    }

    let projected = project_native_segments(
        request,
        &output.segments,
        output.word_timings.as_deref(),
        token,
    )?;

    let t_tag = std::time::Instant::now();
    let version_tag = model.version_tag_with_checkpoint(&checkpoint)?;
    crate::native_engine::perf_span("version_tag", t_tag.elapsed().as_secs_f64() * 1e3, "");
    crate::native_engine::perf_span("backend_run", t_backend.elapsed().as_secs_f64() * 1e3, "");
    let mut raw_output = raw_output_json(
        &spec,
        &model_path,
        version_tag,
        native_engine::encoder_int8_effective_policy_decision(&model.loaded().hparams),
        &output.windows,
        &output.dropped_windows,
        &output.work,
        word_mode,
        request.backend_params.split_on_word,
        false,
        projected.dtw_projection.as_ref(),
    );
    let language = super::native_transcript_language(
        model.loaded().tokenizer.is_multilingual(),
        output.language.as_deref(),
        !output.windows.is_empty(),
        &projected.transcript,
        request.language.as_deref(),
        &mut raw_output,
    );
    super::annotate_native_tiny_diarize(request, &mut raw_output, &output.speaker_turns_ms);
    tag_audio_window(&mut raw_output, audio_window, false);
    projected.annotate_raw_output(&mut raw_output);
    if let Some(stream) = stream {
        let emitted = stream
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .finish()?;
        if emitted != projected.segments.len() {
            return Err(FwError::ContractViolation(format!(
                "native streaming emitted {emitted} segments but finalized {}",
                projected.segments.len()
            )));
        }
        raw_output["streaming_emitted_segments"] = json!(emitted);
    }

    Ok(TranscriptionResult {
        backend: BackendKind::WhisperCpp,
        transcript: projected.transcript,
        language,
        segments: projected.segments,
        acceleration: None,
        diarization: None,
        raw_output,
        artifact_paths: Vec::new(),
    })
}

fn native_acoustic_diarization_requested(request: &TranscribeRequest) -> bool {
    request.diarize
        && request
            .backend_params
            .acoustic_diarization
            .as_ref()
            .is_none_or(|config| config.engine != DiarizationEngine::External)
}

/// Streaming entry point.
///
/// Emit each completed decoder window while inference is still running,
/// using the same DTW projection and subtitle grouping as [`run`]. A subtitle
/// group that can grow across a window boundary is retained until it closes.
/// Cache hits deliver their finalized output once through the same path.
/// The callback runs on the native compute thread, and cancellation is
/// checked before and after each delivery.
///
/// # Errors
///
/// Same as [`run`]; additionally aborts (before emitting all segments) if the
/// cancellation token expires during delivery. Segments already delivered
/// remain provisional if the request subsequently fails.
pub fn run_streaming(
    request: &TranscribeRequest,
    normalized_wav: &Path,
    work_dir: &Path,
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
    on_segment: &(dyn Fn(TranscriptionSegment) + Sync),
) -> FwResult<TranscriptionResult> {
    super::with_native_timeout(timeout, token, |token| {
        let mut result =
            super::with_native_compute(request, super::request_compute_threads(request), || {
                run_in_compute_pool(
                    request,
                    normalized_wav,
                    work_dir,
                    timeout,
                    Some(token),
                    Some(on_segment),
                )
            })?;
        // Silence and language-only results return before constructing a decoder.
        if result
            .raw_output
            .get("streaming_emitted_segments")
            .is_none()
        {
            result.raw_output["streaming_emitted_segments"] = json!(0);
        }
        Ok(result)
    })
}

/// Incremental counterpart of `project_native_segments`, shared by sequential
/// and parallel native decoders. Callers must supply windows in source order;
/// one projector spans the whole request, including parallel range boundaries.
/// Only the unfinished subtitle group and the previous parent boundary survive
/// a normal window.
/// Before the first usable DTW observation we retain the input: the final
/// projection deliberately chooses its interpolation fallback only when the
/// entire decode has no DTW observations.
pub(super) struct NativeStreamProjector<'a> {
    request: &'a TranscribeRequest,
    token: Option<&'a crate::orchestrator::CancellationToken>,
    on_segment: &'a (dyn Fn(TranscriptionSegment) + Sync),
    offset_sec: f64,
    pending_segments: Vec<TranscriptionSegment>,
    pending_timings: Vec<Vec<WordTiming>>,
    previous_parent: Option<TranscriptionSegment>,
    has_dtw: bool,
    grouper: Option<WordSegmentGrouper>,
    previous_timed_end: Option<f64>,
    emitted: usize,
}

impl<'a> NativeStreamProjector<'a> {
    pub(super) fn new(
        request: &'a TranscribeRequest,
        token: Option<&'a crate::orchestrator::CancellationToken>,
        on_segment: &'a (dyn Fn(TranscriptionSegment) + Sync),
        offset_sec: f64,
    ) -> Self {
        let grouper = match request_word_timestamp_mode(request) {
            WordTimestampMode::MaxLen(limit) if limit > 1 => Some(WordSegmentGrouper::new(limit)),
            _ => None,
        };
        Self {
            request,
            token,
            on_segment,
            offset_sec,
            pending_segments: Vec::new(),
            pending_timings: Vec::new(),
            previous_parent: None,
            has_dtw: false,
            grouper,
            previous_timed_end: None,
            emitted: 0,
        }
    }

    fn checkpoint(&self) -> FwResult<()> {
        self.token
            .map_or(Ok(()), crate::orchestrator::CancellationToken::checkpoint)
    }

    pub(super) fn push_window(
        &mut self,
        segments: &[TranscriptionSegment],
        timings: Option<&[Vec<WordTiming>]>,
    ) -> FwResult<()> {
        self.checkpoint()?;
        if timings.is_some_and(|values| values.len() > segments.len()) {
            return Err(FwError::ContractViolation(
                "native streaming received extra DTW timing vectors".to_owned(),
            ));
        }
        for (index, segment) in segments.iter().enumerate() {
            self.checkpoint()?;
            let mut segment = segment.clone();
            if self.offset_sec > 0.0 {
                if let Some(start) = segment.start_sec.as_mut() {
                    *start += self.offset_sec;
                }
                if let Some(end) = segment.end_sec.as_mut() {
                    *end += self.offset_sec;
                }
            }
            let mut words = timings
                .and_then(|values| values.get(index))
                .cloned()
                .unwrap_or_default();
            if self.offset_sec > 0.0 {
                for word in &mut words {
                    word.start_sec += self.offset_sec;
                    word.end_sec += self.offset_sec;
                }
            }
            self.has_dtw |= !words.is_empty();
            self.pending_segments.push(segment);
            self.pending_timings.push(words);
        }

        if self.has_dtw {
            self.project_dtw_window()?;
        } else if !request_needs_dtw(self.request) {
            self.project_fallback()?;
        }
        Ok(())
    }

    fn project_dtw_window(&mut self) -> FwResult<()> {
        if self.pending_segments.is_empty() {
            return Ok(());
        }
        // Reuse the canonical normalizer for the cross-window adjacency check.
        // The previous parent is context only and is never delivered again.
        let skip_parent = usize::from(self.previous_parent.is_some());
        let mut parents = Vec::with_capacity(self.pending_segments.len() + skip_parent);
        let mut timings = Vec::with_capacity(self.pending_timings.len() + skip_parent);
        if let Some(previous) = self.previous_parent.take() {
            parents.push(previous);
            timings.push(Vec::new());
        }
        parents.append(&mut self.pending_segments);
        timings.append(&mut self.pending_timings);
        let normalized = normalize_dtw_projection_units(&parents, &timings, || self.checkpoint())?;
        self.previous_parent = parents.last().cloned();
        let mut previous_source = None;
        let mut source_offset = 0;
        for (mut word, source) in normalized
            .segments
            .into_iter()
            .zip(normalized.unit_source_segments)
        {
            if source < skip_parent {
                continue;
            }
            word.speaker.clone_from(&parents[source].speaker);
            if previous_source != Some(source) {
                source_offset = 0;
                previous_source = Some(source);
            }
            let separator =
                source_word_separator(&parents[source].text, &word.text, &mut source_offset);
            self.push_projected(word, separator)?;
        }
        Ok(())
    }

    fn project_fallback(&mut self) -> FwResult<()> {
        let parents = std::mem::take(&mut self.pending_segments);
        self.pending_timings.clear();
        let segments = if request_word_timestamp_mode(self.request) == WordTimestampMode::None
            && !self.request.backend_params.split_on_word
        {
            parents
        } else {
            explode_segments_to_words(&parents, self.token)?
        };
        for segment in segments {
            self.push_projected(segment, " ")?;
        }
        Ok(())
    }

    fn push_projected(&mut self, segment: TranscriptionSegment, separator: &str) -> FwResult<()> {
        self.checkpoint()?;
        let ready = match self.grouper.as_mut() {
            Some(grouper) => grouper.push_with_separator(&segment, separator),
            None => Some(segment),
        };
        if let Some(segment) = ready {
            self.emit(segment)?;
        }
        Ok(())
    }

    fn emit(&mut self, segment: TranscriptionSegment) -> FwResult<()> {
        let finalized = finalize_segments(
            std::slice::from_ref(&segment),
            self.request.backend_params.no_timestamps,
            self.token,
        )?;
        // Use the same conformance policy as final pipeline acceptance. The
        // zero-duration boundary carries the last known end through untimed
        // segments without retaining the whole delivered transcript.
        let validation = [
            TranscriptionSegment {
                start_sec: self.previous_timed_end,
                end_sec: self.previous_timed_end,
                text: String::new(),
                speaker: None,
                confidence: None,
            },
            finalized.into_iter().next().expect("one input segment"),
        ];
        crate::conformance::validate_segment_invariants(&validation)
            .map_err(|error| FwError::ContractViolation(error.to_string()))?;
        let [_, segment] = validation;
        let end = segment.end_sec;
        self.checkpoint()?;
        (self.on_segment)(segment);
        if end.is_some() {
            self.previous_timed_end = end;
        }
        self.emitted += 1;
        self.checkpoint()
    }

    pub(super) fn finish(mut self) -> FwResult<usize> {
        self.checkpoint()?;
        self.project_fallback()?;
        if let Some(segment) = self.grouper.as_mut().and_then(WordSegmentGrouper::finish) {
            self.emit(segment)?;
        }
        Ok(self.emitted)
    }
}

/// Build the final [`TranscriptionSegment`] list from the engine's real
/// segments, applying word-timestamp splitting/grouping and the
/// `no_timestamps` policy.
///
/// `pub(crate)` so sibling native engines (e.g. `insanely_fast_native`) apply
/// the identical word-timestamp post-processing to their merged segments.
pub(crate) fn build_segments(
    engine_segments: &[TranscriptionSegment],
    word_mode: WordTimestampMode,
    split_on_word: bool,
    no_timestamps: bool,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<Vec<TranscriptionSegment>> {
    let segments = if word_mode == WordTimestampMode::None && !split_on_word {
        engine_segments.to_vec()
    } else {
        let words = explode_segments_to_words(engine_segments, token)?;
        match word_mode {
            WordTimestampMode::MaxLen(max_len) if max_len > 1 => {
                group_word_segments_by_len(&words, max_len, token, None)?
            }
            _ => words,
        }
    };

    finalize_segments(&segments, no_timestamps, token)
}

/// Build the final segment list from real **DTW-aligned** word timings.
///
/// Decoder-grid observations are not projection units: quantization can place
/// a terminal word at `[t, t]`. This adapter validates the raw geometry and
/// normalizes it exactly once into positive half-open intervals. A segment
/// without DTW words uses explicit interpolation. Geometry too short to retain
/// distinct millisecond word boundaries falls back conservatively to one
/// parent-segment unit.
fn build_segments_dtw(
    engine_segments: &[TranscriptionSegment],
    word_timings: &[Vec<WordTiming>],
    word_mode: WordTimestampMode,
    no_timestamps: bool,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<DtwSegmentsOutcome> {
    let normalized = normalize_dtw_projection_units(engine_segments, word_timings, || {
        token.map_or(Ok(()), crate::orchestrator::CancellationToken::checkpoint)
    })?;
    let mut report = DtwProjectionReport {
        input_engine_segments: engine_segments.len(),
        input_timed_segments: normalized.input_timed_segments,
        canonical_units: normalized.segments.len(),
        output_segments: 0,
        decoder_word_units: normalized.decoder_word_units,
        interpolated_fallback_units: normalized.interpolated_fallback_units,
        segment_geometry_fallback_units: normalized.segment_geometry_fallback_units,
        interpolated_fallback_segments: normalized.interpolated_fallback_segments,
        segment_geometry_fallback_segments: normalized.segment_geometry_fallback_segments,
        clamped_units: normalized.clamped_units,
        expanded_units: normalized.expanded_units,
        timestamps_suppressed: no_timestamps,
        word_aligned_safe: !no_timestamps && normalized.word_aligned_safe,
    };
    let mut words = normalized.segments;
    // The whisper-diarization adapter supplies explicitly provisional labels.
    // Preserve their source association through word shaping; the later native
    // diarization stage still owns waveform-backed speaker attribution.
    for (word, &source) in words.iter_mut().zip(&normalized.unit_source_segments) {
        word.speaker.clone_from(&engine_segments[source].speaker);
    }
    let segments = match word_mode {
        WordTimestampMode::MaxLen(max_len) if max_len > 1 => group_word_segments_by_len(
            &words,
            max_len,
            token,
            Some((engine_segments, &normalized.unit_source_segments)),
        )?,
        _ => words,
    };
    let segments = finalize_segments(&segments, no_timestamps, token)?;
    report.output_segments = segments.len();

    Ok(DtwSegmentsOutcome {
        segments,
        unit_source_segments: normalized.unit_source_segments,
        #[cfg(test)]
        canonical_units: normalized.canonical_units,
        report,
    })
}

/// Split each real segment's text into words, linearly interpolating each
/// word's `[start, end]` within the parent segment's time bounds.
///
/// Segments without timestamps (e.g. under `no_timestamps`) keep `None` bounds
/// for every produced word. Empty/whitespace-only segments are skipped.
fn explode_segments_to_words(
    segments: &[TranscriptionSegment],
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<Vec<TranscriptionSegment>> {
    let mut out = Vec::new();
    for segment in segments {
        if let Some(tok) = token {
            tok.checkpoint()?;
        }
        let words: Vec<&str> = segment.text.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        let n = words.len() as f64;
        for (index, word) in words.iter().enumerate() {
            let (start_sec, end_sec) = match (segment.start_sec, segment.end_sec) {
                (Some(start), Some(end)) => {
                    let span = (end - start).max(0.0);
                    let w_start = start + span * (index as f64) / n;
                    let w_end = if index + 1 == words.len() {
                        end
                    } else {
                        start + span * ((index + 1) as f64) / n
                    };
                    (Some(w_start), Some(w_end))
                }
                _ => (None, None),
            };
            out.push(TranscriptionSegment {
                start_sec,
                end_sec,
                text: (*word).to_owned(),
                speaker: segment.speaker.clone(),
                confidence: segment.confidence,
            });
        }
    }
    Ok(out)
}

/// Regroup per-word segments into runs of up to `max_len` characters, retaining
/// source separators when available and each group's first/last word bounds.
fn group_word_segments_by_len(
    segments: &[TranscriptionSegment],
    max_len: u32,
    token: Option<&crate::orchestrator::CancellationToken>,
    source_words: Option<(&[TranscriptionSegment], &[usize])>,
) -> FwResult<Vec<TranscriptionSegment>> {
    let mut grouped = Vec::new();
    let mut grouper = WordSegmentGrouper::new(max_len);
    let mut previous_source = None;
    let mut source_offset = 0;
    for (index, segment) in segments.iter().enumerate() {
        if let Some(tok) = token {
            tok.checkpoint()?;
        }
        let separator = source_words.map_or(" ", |(parents, indices)| {
            let source = indices[index];
            if previous_source != Some(source) {
                source_offset = 0;
                previous_source = Some(source);
            }
            source_word_separator(&parents[source].text, &segment.text, &mut source_offset)
        });
        if let Some(group) = grouper.push_with_separator(segment, separator) {
            grouped.push(group);
        }
    }
    if let Some(group) = grouper.finish() {
        grouped.push(group);
    }
    Ok(grouped)
}

/// Preserve the original sentence's whitespace and adjacent Unicode units.
/// Separate parent segments retain the established single-space separator.
fn source_word_separator<'a>(source: &'a str, word: &str, offset: &mut usize) -> &'a str {
    let remaining = &source[*offset..];
    let trimmed = remaining.trim_start();
    let separator = if *offset == 0 {
        " "
    } else {
        &remaining[..remaining.len() - trimmed.len()]
    };
    let Some(suffix) = trimmed.strip_prefix(word.trim()) else {
        // Preserve the previous grouping policy for inconsistent word metadata.
        *offset = source.len();
        return " ";
    };
    *offset = source.len() - suffix.len();
    separator
}

/// The same accumulation order serves batch projection and incremental
/// delivery, so subtitle boundaries and confidence bits cannot drift between
/// the two routes. Only the group still able to accept another word is held.
struct WordSegmentGrouper {
    limit: usize,
    text: String,
    start: Option<f64>,
    end: Option<f64>,
    speaker: Option<String>,
    confidence_sum: f64,
    confidence_count: u64,
}

impl WordSegmentGrouper {
    fn new(max_len: u32) -> Self {
        Self {
            limit: max_len as usize,
            text: String::new(),
            start: None,
            end: None,
            speaker: None,
            confidence_sum: 0.0,
            confidence_count: 0,
        }
    }

    fn push_with_separator(
        &mut self,
        segment: &TranscriptionSegment,
        separator: &str,
    ) -> Option<TranscriptionSegment> {
        let word = segment.text.trim();
        if word.is_empty() {
            return None;
        }
        let word_len = word.chars().count();
        let extra_len = if self.text.is_empty() {
            word_len
        } else {
            separator.chars().count() + word_len
        };
        let ready = if !self.text.is_empty()
            && (self.text.chars().count() + extra_len > self.limit
                || self.speaker != segment.speaker)
        {
            self.finish()
        } else {
            None
        };
        if self.text.is_empty() {
            self.start = segment.start_sec;
            self.speaker.clone_from(&segment.speaker);
        } else {
            self.text.push_str(separator);
        }
        self.text.push_str(word);
        self.end = segment.end_sec;
        if let Some(conf) = segment.confidence
            && conf.is_finite()
        {
            self.confidence_sum += conf;
            self.confidence_count += 1;
        }
        ready
    }

    fn finish(&mut self) -> Option<TranscriptionSegment> {
        if self.text.is_empty() {
            return None;
        }
        let confidence = if self.confidence_count > 0 {
            Some(self.confidence_sum / self.confidence_count as f64)
        } else {
            None
        };
        let segment = TranscriptionSegment {
            start_sec: self.start.take(),
            end_sec: self.end.take(),
            text: std::mem::take(&mut self.text),
            speaker: self.speaker.take(),
            confidence,
        };
        self.confidence_sum = 0.0;
        self.confidence_count = 0;
        Some(segment)
    }
}

/// Apply the final segment-shaping policy: trim text, clear timestamps under
/// `no_timestamps`, and clamp confidence to `[0, 1]`.
fn finalize_segments(
    segments: &[TranscriptionSegment],
    no_timestamps: bool,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<Vec<TranscriptionSegment>> {
    let mut out = Vec::with_capacity(segments.len());
    for seg in segments {
        if let Some(tok) = token {
            tok.checkpoint()?;
        }
        out.push(TranscriptionSegment {
            start_sec: if no_timestamps { None } else { seg.start_sec },
            end_sec: if no_timestamps { None } else { seg.end_sec },
            text: seg.text.trim().to_owned(),
            speaker: seg.speaker.clone(),
            confidence: seg.confidence.map(|c| {
                if c.is_finite() {
                    c.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }),
        });
    }
    Ok(out)
}

/// The honest raw-output metadata JSON for a real-inference run.
#[allow(clippy::too_many_arguments)]
fn raw_output_json(
    spec: &str,
    model_path: &Path,
    version_tag: String,
    encoder_policy: native_engine::EncoderInt8PolicyDecision,
    windows: &[decode::WindowStats],
    dropped_windows: &[decode::DroppedWindow],
    decode_work: &decode::DecodeWorkStats,
    word_mode: WordTimestampMode,
    split_on_word: bool,
    silence: bool,
    dtw_projection: Option<&DtwProjectionReport>,
) -> Value {
    let word_timestamps = if dtw_projection.is_some() {
        // Real cross-attention DTW alignment (bd-rjsx).
        "dtw"
    } else if word_mode != WordTimestampMode::None || split_on_word {
        "interpolated"
    } else {
        "none"
    };
    let windows_json: Vec<Value> = windows
        .iter()
        .map(|w| {
            json!({
                "window_offset_sec": w.window_offset_sec,
                "tokens": w.tokens,
                "avg_logprob": w.avg_logprob,
                "no_speech_prob": w.no_speech_prob,
            })
        })
        .collect();
    let mut output = json!({
        "engine": "whisper.cpp-native",
        "schema_version": SCHEMA_VERSION,
        "in_process": true,
        "implementation": "real-inference",
        "silence": silence,
        "model": spec,
        "model_path": model_path.display().to_string(),
        "model_version_tag": version_tag,
        "windows": windows_json,
        "word_timestamps": word_timestamps,
    });
    if let Value::Object(map) = &mut output {
        map.extend(super::native_decode_recovery_fields(
            dropped_windows,
            decode_work.prompt_reset_retries,
            decode_work.temperature_fallback_retries,
        ));
        map.extend(encoder_provenance_fields(
            encoder_policy,
            &decode_work.encoder_executions,
        ));
        if let Some(report) = dtw_projection {
            map.insert("projection_timeline".to_owned(), report.to_json());
        }
    }
    output
}

/// The per-run encoder provenance every native backend reports (bd-nt0d):
///
/// - `encoder_int8_policy`: the policy decision for the model (the arm the
///   calibration and `FW_ENC_ATTN_OUT_I8I32` select for the CPU encoder's
///   weights). It is a decision, not a record of what ran.
/// - `encoder_execution`: what this run's encoder forwards ran, as the
///   forwards returned it: one entry per distinct route and arithmetic, with
///   its forward count, the per-GEMM-family precision, and the gate that
///   chose it (`precision_source`). Empty when this request ran no forward (a
///   transcription-cache hit or an identical batch job's follower).
/// - `encoder_route`: the route every forward of this run took. Absent when
///   no forward ran or the forwards took different routes (`encoder_execution`
///   then lists each).
pub(crate) fn encoder_provenance_fields(
    policy: native_engine::EncoderInt8PolicyDecision,
    executions: &native_engine::encoder::EncoderExecutionTally,
) -> serde_json::Map<String, Value> {
    let execution_json: Vec<Value> = executions
        .entries()
        .iter()
        .map(|(execution, calls)| {
            let precision: serde_json::Map<String, Value> = execution
                .precision
                .families()
                .iter()
                .map(|(family, p)| ((*family).to_owned(), Value::from(p.as_str())))
                .collect();
            json!({
                "route": execution.route,
                "encoder_calls": calls,
                "precision": precision,
                "precision_source": execution.precision_source,
            })
        })
        .collect();
    let mut fields = serde_json::Map::new();
    fields.insert(
        "encoder_int8_policy".to_owned(),
        json!({
            "action": match policy.action {
                native_engine::EncoderInt8PolicyAction::F32Encoder => "f32",
                native_engine::EncoderInt8PolicyAction::QualitySafeInt8Encoder => "quality_safe_int8",
            },
            "reason": policy.reason,
            "calibration_id": policy.calibration_id,
            "corpus_wer_delta_budget": policy.corpus_wer_delta_budget,
            "measured_corpus_wer_delta": policy.measured_corpus_wer_delta,
            "quant_rel_rmse_budget": policy.quant_rel_rmse_budget,
        }),
    );
    fields.insert("encoder_execution".to_owned(), Value::Array(execution_json));
    if let Some(route) = executions.single_route() {
        fields.insert("encoder_route".to_owned(), Value::from(route));
    }
    fields
}

/// Build the empty-but-valid result for digital silence or an empty selected
/// window. The pre-gate admits only exactly zero PCM, saving a potentially
/// multi-GB model load without classifying quiet or brief audio as silence.
fn silence_result(
    request: &TranscribeRequest,
    spec: &str,
    duration_ms: u64,
) -> TranscriptionResult {
    let mut result = TranscriptionResult {
        backend: BackendKind::WhisperCpp,
        transcript: String::new(),
        language: request
            .language
            .clone()
            .filter(|language| language != "auto"),
        segments: Vec::new(),
        acceleration: None,
        diarization: None,
        raw_output: json!({
            "engine": "whisper.cpp-native",
            "schema_version": SCHEMA_VERSION,
            "in_process": true,
            "implementation": "real-inference",
            "silence": true,
            "model": spec,
            "model_loaded": false,
            "duration_ms": duration_ms,
            "windows": [],
            "word_timestamps": "none",
        }),
        artifact_paths: Vec::new(),
    };
    super::annotate_native_tiny_diarize(request, &mut result.raw_output, &[]);
    result
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::time::Duration;

    use crate::backend::{Engine, window_sample_bounds};
    use crate::model::{
        BackendKind, BackendParams, DiarizationEngine, DiarizationRequest, InputSource,
        TranscribeRequest, TranscriptionSegment, WordTimestampParams,
    };
    use crate::orchestrator::CancellationToken;

    use super::*;

    #[test]
    fn quantized_model_header_preserves_capability_hparams() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("ggml-capabilities.bin");
        for ftype in [0i32, 1, 2, 3, 7, 8, 9, 10, 11, 12, 13, 14, 2002, 2007, 2014] {
            let mut bytes = GGML_MAGIC.to_le_bytes().to_vec();
            for field in [51865i32, 1500, 384, 6, 4, 448, 384, 6, 4, 80, ftype] {
                bytes.extend_from_slice(&field.to_le_bytes());
            }
            std::fs::write(&path, &bytes).expect("write header");
            let hparams = header_hparams(&path).expect("supported header");
            assert_eq!(hparams.ftype, ftype);
            assert_eq!(hparams.n_vocab, 51865);
            assert_eq!(hparams.n_audio_layer, 4);
            assert_eq!(hparams.n_audio_head, 6);
        }
        for ftype in [4i32, 2015, -993, -1000, -1999] {
            let mut bytes = std::fs::read(&path).expect("read header");
            bytes[44..48].copy_from_slice(&ftype.to_le_bytes());
            std::fs::write(&path, bytes).expect("write invalid header");
            assert!(header_hparams(&path).is_none(), "ftype {ftype}");
        }
    }

    #[test]
    fn language_detection_result_reports_language_without_transcript() {
        let probabilities: Vec<(String, f32)> = (0..12)
            .map(|rank| (format!("l{rank}"), 0.5_f32 / (rank as f32 + 1.0)))
            .collect();
        let detection = native_engine::decode::LanguageDetection {
            language: "l0".to_owned(),
            probabilities,
            multilingual: true,
        };
        let result = crate::backend::native_language_detection_result(
            BackendKind::WhisperCpp,
            "whisper.cpp-native",
            "large-v3-turbo",
            &detection,
        );
        assert_eq!(result.backend, BackendKind::WhisperCpp);
        assert_eq!(result.raw_output["engine"], "whisper.cpp-native");
        assert_eq!(result.language.as_deref(), Some("l0"));
        assert!(result.transcript.is_empty());
        assert!(result.segments.is_empty());
        assert_eq!(result.raw_output["detect_language_only"], true);
        assert_eq!(result.raw_output["language"], "l0");
        assert_eq!(result.raw_output["multilingual_model"], true);
        let reported = result.raw_output["language_probabilities"]
            .as_array()
            .expect("posterior array");
        assert_eq!(reported.len(), 10, "top-10 only");
        assert_eq!(reported[0]["language"], "l0");
        assert_eq!(reported[0]["probability"], 0.5);
    }

    fn native_request() -> TranscribeRequest {
        TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("input.wav"),
            },
            backend: BackendKind::WhisperCpp,
            model: Some("tiny.en".to_owned()),
            language: Some("en".to_owned()),
            translate: false,
            diarize: false,
            persist: false,
            db_path: PathBuf::from("state.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        }
    }

    #[test]
    fn shared_projection_timing_constants_match_conformance() {
        assert!(
            (CANONICAL_PROJECTION_EPSILON_SEC
                - crate::conformance::CANONICAL_PROJECTION_EPSILON_SEC)
                .abs()
                == 0.0
        );
        assert!(
            (CANONICAL_PROJECTION_MIN_DURATION_SEC
                - crate::conformance::CANONICAL_PROJECTION_MIN_DURATION_SEC)
                .abs()
                == 0.0
        );
    }

    #[test]
    fn requested_audio_window_none_without_flags() {
        let request = native_request();
        assert!(requested_audio_window(&request).is_none());

        let mut zeroed = native_request();
        zeroed.backend_params.offset_ms = Some(0);
        zeroed.backend_params.duration_ms = Some(0);
        assert!(
            requested_audio_window(&zeroed).is_none(),
            "zero-effect flags must keep the unwindowed path byte-identical"
        );
    }

    #[test]
    fn requested_audio_window_captures_offset_and_duration() {
        let mut request = native_request();
        request.backend_params.offset_ms = Some(60_000);
        assert_eq!(requested_audio_window(&request), Some((60_000, None)));

        request.backend_params.duration_ms = Some(20_000);
        assert_eq!(
            requested_audio_window(&request),
            Some((60_000, Some(20_000)))
        );

        request.backend_params.offset_ms = None;
        assert_eq!(requested_audio_window(&request), Some((0, Some(20_000))));
    }

    #[test]
    fn window_sample_bounds_slices_and_clamps() {
        // 120 s of 16 kHz audio.
        let len = 120 * 16_000;
        assert_eq!(window_sample_bounds(len, 0, Some(20_000)), (0, 320_000));
        assert_eq!(
            window_sample_bounds(len, 60_000, None),
            (960_000, 1_920_000)
        );
        assert_eq!(
            window_sample_bounds(len, 60_000, Some(20_000)),
            (960_000, 1_280_000)
        );
        // Duration past EOF clamps to EOF.
        assert_eq!(
            window_sample_bounds(len, 110_000, Some(60_000)),
            (1_760_000, 1_920_000)
        );
        // Offset at/past EOF collapses to an empty slice.
        let (start, end) = window_sample_bounds(len, 120_000, Some(1_000));
        assert!(start >= end);
        let (start, end) = window_sample_bounds(len, u64::MAX, None);
        assert!(start >= end);
    }

    #[test]
    fn shift_decode_output_moves_all_timestamps_uniformly() {
        let mut output = decode::DecodeOutput {
            segments: vec![TranscriptionSegment {
                start_sec: Some(0.5),
                end_sec: Some(2.0),
                text: "hello".to_owned(),
                speaker: None,
                confidence: Some(0.9),
            }],
            language: Some("en".to_owned()),
            windows: vec![decode::WindowStats {
                avg_logprob: -0.1,
                no_speech_prob: 0.01,
                tokens: 3,
                window_offset_sec: 0.0,
                token_attn: Vec::new(),
            }],
            dropped_windows: vec![decode::DroppedWindow {
                start_sec: 30.0,
                end_sec: 60.0,
                reason: "window_closed_no_timestamp",
                no_speech_prob: 1e-9,
                avg_logprob: -0.1,
                retried: true,
            }],
            speaker_turns_ms: vec![1_500, 31_250],
            work: decode::DecodeWorkStats::default(),
            word_timings: Some(vec![vec![WordTiming {
                text: "hello".to_owned(),
                start_sec: 0.5,
                end_sec: 2.0,
            }]]),
        };
        shift_decode_output(&mut output, 60.0);
        assert_eq!(output.segments[0].start_sec, Some(60.5));
        assert_eq!(output.segments[0].end_sec, Some(62.0));
        let words = output.word_timings.as_ref().expect("word timings");
        assert!((words[0][0].start_sec - 60.5).abs() < 1e-9);
        assert!((words[0][0].end_sec - 62.0).abs() < 1e-9);
        assert!((output.windows[0].window_offset_sec - 60.0).abs() < 1e-9);
        assert!((output.dropped_windows[0].start_sec - 90.0).abs() < 1e-9);
        assert!((output.dropped_windows[0].end_sec - 120.0).abs() < 1e-9);
        assert_eq!(output.speaker_turns_ms, [61_500, 91_250]);
    }

    #[test]
    fn native_acoustic_diarization_forces_word_alignment_capture() {
        let mut request = native_request();
        assert!(!native_acoustic_diarization_requested(&request));
        assert!(!request_needs_dtw(&request));

        request.diarize = true;
        assert!(
            native_acoustic_diarization_requested(&request),
            "absent typed config defaults to native acoustic diarization"
        );

        for engine in [
            DiarizationEngine::Auto,
            DiarizationEngine::Sortformer,
            DiarizationEngine::Acoustic,
            DiarizationEngine::Ecapa,
            DiarizationEngine::EcapaFused,
        ] {
            request.backend_params.acoustic_diarization = Some(DiarizationRequest {
                engine,
                ..DiarizationRequest::default()
            });
            assert!(
                request_needs_dtw(&request),
                "{engine:?} needs word boundaries"
            );
        }

        request
            .backend_params
            .acoustic_diarization
            .as_mut()
            .expect("typed config")
            .engine = DiarizationEngine::External;
        assert!(!native_acoustic_diarization_requested(&request));
        assert!(!request_needs_dtw(&request));

        request.backend_params.speculative = Some(crate::model::SpeculativeRequest::default());
        assert!(
            request_needs_dtw(&request),
            "overlapping windows are joined word by word"
        );
        request.backend_params.speculative = None;

        request.backend_params.timestamp_level = Some(TimestampLevel::Word);
        assert!(
            request_needs_dtw(&request),
            "explicit word output still aligns"
        );
        request.backend_params.no_timestamps = true;
        assert!(!request_needs_dtw(&request), "timestamp suppression wins");
        assert!(
            decode_params(&request, false, "tiny.en").timestamps,
            "hidden times still steer the decoder"
        );
    }

    #[test]
    fn decode_params_maps_initial_prompt_from_request() {
        let mut request = native_request();
        // No prompt → the engine gets no initial prompt.
        assert_eq!(
            decode_params(&request, false, "tiny.en").initial_prompt,
            None
        );
        // A request prompt (whisper `--prompt`) flows through to the engine's
        // initial_prompt field, which the decoder tokenizes and seeds.
        request.backend_params.prompt = Some("medical terminology".to_owned());
        assert_eq!(
            decode_params(&request, false, "tiny.en")
                .initial_prompt
                .as_deref(),
            Some("medical terminology"),
        );
        // An empty prompt is treated as no prompt (byte-identical default).
        request.backend_params.prompt = Some(String::new());
        assert_eq!(
            decode_params(&request, false, "tiny.en").initial_prompt,
            None
        );
    }

    #[test]
    fn decode_params_maps_beam_size_from_request() {
        use crate::model::DecodingParams;
        let mut request = native_request();
        // No decoding params → None (the engine runs greedy = byte-identical).
        assert_eq!(decode_params(&request, false, "tiny.en").beam_size, None);
        // A request beam size (whisper `--beam-size`) flows to the engine.
        request.backend_params.decoding = Some(DecodingParams {
            beam_size: Some(5),
            ..DecodingParams::default()
        });
        assert_eq!(decode_params(&request, false, "tiny.en").beam_size, Some(5),);
    }

    #[test]
    fn decode_params_maps_suppress_nst_from_request() {
        let mut request = native_request();
        // Default off (whisper.cpp default = byte-identical).
        assert!(!decode_params(&request, false, "tiny.en").suppress_nst);
        // A --suppress-nst request reaches the engine's logit filter.
        request.backend_params.suppress_nst = true;
        assert!(decode_params(&request, false, "tiny.en").suppress_nst);
    }

    #[test]
    fn decode_params_maps_cpu_only_request() {
        let mut request = native_request();
        assert!(!decode_params(&request, false, "tiny.en").no_gpu);
        request.backend_params.no_gpu = true;
        assert!(decode_params(&request, false, "tiny.en").no_gpu);
    }

    #[test]
    fn tiny_diarize_request_reaches_native_decode_and_timestamp_only_metadata() {
        let mut request = native_request();
        assert!(!decode_params(&request, false, "tiny.en").tiny_diarize);
        let baseline = silence_result(&request, "small.en-tdrz", 5_000);
        assert!(baseline.raw_output.get("tiny_diarize").is_none());
        request.backend_params.tiny_diarize = true;
        assert!(decode_params(&request, false, "small.en-tdrz").tiny_diarize);
        let mut result = silence_result(&request, "small.en-tdrz", 5_000);
        assert_eq!(
            result.raw_output["tiny_diarize"]["boundaries_ms"],
            json!([])
        );
        super::super::annotate_native_tiny_diarize(
            &request,
            &mut result.raw_output,
            &[1_250, 4_000],
        );
        assert_eq!(
            result.raw_output["tiny_diarize"],
            json!({
                "schema_version": "1",
                "source": "native_whisper.token_solm",
                "boundaries_ms": [1_250, 4_000],
            })
        );
        assert!(
            result
                .segments
                .iter()
                .all(|segment| segment.speaker.is_none())
        );
    }

    #[test]
    fn decode_params_maps_max_context_from_request() {
        use crate::model::DecodingParams;
        let mut request = native_request();
        // No decoding params → None (engine uses its n_text_ctx/2 default).
        assert_eq!(decode_params(&request, false, "tiny.en").max_context, None);
        // --max-context 0 (disable prompt carry) reaches the engine.
        request.backend_params.decoding = Some(DecodingParams {
            max_context: Some(0),
            ..DecodingParams::default()
        });
        assert_eq!(
            decode_params(&request, false, "tiny.en").max_context,
            Some(0)
        );
    }

    /// A real-shaped engine segment (timed, with text), standing in for what
    /// the native decoder produces — NOT a canned phrase.
    fn seg(start: f64, end: f64, text: &str) -> TranscriptionSegment {
        TranscriptionSegment {
            start_sec: Some(start),
            end_sec: Some(end),
            text: text.to_owned(),
            speaker: None,
            confidence: Some(0.9),
        }
    }

    #[test]
    fn native_streaming_plain_windows_deliver_before_finish_with_source_offsets() {
        let request = native_request();
        let emitted = Mutex::new(Vec::new());
        let callback = |segment| emitted.lock().unwrap().push(segment);
        let mut stream = NativeStreamProjector::new(&request, None, &callback, 12.5);
        stream
            .push_window(&[seg(0.0, 1.0, " first ")], None)
            .unwrap();
        assert_eq!(emitted.lock().unwrap().len(), 1, "first window is live");
        stream
            .push_window(&[seg(1.0, 2.0, "second")], None)
            .unwrap();
        assert_eq!(emitted.lock().unwrap().len(), 2, "no completion replay");
        assert_eq!(stream.finish().unwrap(), 2);
        let emitted = emitted.lock().unwrap();
        assert_eq!(emitted[0].text, "first");
        assert_eq!(emitted[0].start_sec, Some(12.5));
        assert_eq!(emitted[1].end_sec, Some(14.5));
    }

    #[test]
    fn unicode_subtitle_projection_preserves_mixed_script_spacing_across_windows() {
        let parents = vec![
            seg(0.0, 2.0, "你好\t Rust世界。"),
            seg(2.0, 4.0, "また会う"),
        ];
        let timings = vec![
            native_engine::dtw::group_tokens_into_words_for_language(
                &[
                    "你".as_bytes(),
                    "好".as_bytes(),
                    b"\t Rust",
                    "世".as_bytes(),
                    "界".as_bytes(),
                    "。".as_bytes(),
                ],
                &[0.0, 0.2, 0.4, 0.8, 1.0, 1.5],
                2.0,
                Some("zh"),
            ),
            native_engine::dtw::group_tokens_into_words_for_language(
                &[
                    "ま".as_bytes(),
                    "た".as_bytes(),
                    "会".as_bytes(),
                    "う".as_bytes(),
                ],
                &[2.0, 2.5, 3.0, 3.5],
                4.0,
                Some("ja"),
            ),
        ];
        for max_len in [6, 100] {
            let mut request = native_request();
            request.backend_params.word_timestamps = Some(WordTimestampParams {
                max_len: Some(max_len),
                ..WordTimestampParams::default()
            });
            let expected =
                project_native_segments(&request, &parents, Some(&timings), None).unwrap();
            assert_eq!(expected.transcript, "你好\t Rust世界。 また会う");
            let emitted = Mutex::new(Vec::new());
            let callback = |segment| emitted.lock().unwrap().push(segment);
            let mut stream = NativeStreamProjector::new(&request, None, &callback, 0.0);
            stream
                .push_window(&parents[..1], Some(&timings[..1]))
                .unwrap();
            stream
                .push_window(&parents[1..], Some(&timings[1..]))
                .unwrap();
            stream.finish().unwrap();
            let emitted = emitted.into_inner().unwrap();
            assert_eq!(emitted, expected.segments);
            let actual = emitted
                .iter()
                .map(|segment| segment.text.as_str())
                .collect::<Vec<_>>();
            if max_len == 6 {
                assert_eq!(actual, vec!["你好", "Rust世", "界。 また会", "う"]);
                assert!(
                    emitted
                        .iter()
                        .all(|segment| segment.text.chars().count() <= 6)
                );
            } else {
                assert_eq!(actual, vec!["你好\t Rust世界。 また会う"]);
            }
        }
        let mut request = native_request();
        request.diarize = true;
        let mut projection =
            project_native_segments(&request, &parents, Some(&timings), None).unwrap();
        for (index, unit) in projection.segments.iter_mut().enumerate() {
            unit.speaker = Some(if index < 1 { "A" } else { "B" }.to_owned());
        }
        let regrouped = projection
            .word_unit_plan
            .unwrap()
            .regroup(&projection.segments)
            .unwrap();
        assert_eq!(
            regrouped
                .iter()
                .map(|segment| segment.text.as_str())
                .collect::<Vec<_>>(),
            vec!["你", "好\t Rust世界。", "また会う"]
        );
        assert_eq!(regrouped[1].speaker.as_deref(), Some("B"));
    }

    #[test]
    fn native_streaming_dtw_subtitles_keep_cross_window_tail() {
        let mut request = native_request();
        request.backend_params.word_timestamps = Some(WordTimestampParams {
            max_len: Some(8),
            ..WordTimestampParams::default()
        });
        let parents = vec![seg(0.0, 2.0, "alpha beta"), seg(2.0, 4.0, "g ccc")];
        let timings = vec![
            vec![
                WordTiming {
                    text: "alpha".into(),
                    start_sec: 0.2,
                    end_sec: 0.7,
                },
                WordTiming {
                    text: "beta".into(),
                    start_sec: 0.7,
                    end_sec: 1.9,
                },
            ],
            vec![
                WordTiming {
                    text: "g".into(),
                    start_sec: 2.1,
                    end_sec: 2.2,
                },
                WordTiming {
                    text: "ccc".into(),
                    start_sec: 2.3,
                    end_sec: 3.8,
                },
            ],
        ];
        let emitted = Mutex::new(Vec::new());
        let callback = |segment| emitted.lock().unwrap().push(segment);
        let mut stream = NativeStreamProjector::new(&request, None, &callback, 10.0);
        stream
            .push_window(&parents[..1], Some(&timings[..1]))
            .unwrap();
        assert_eq!(emitted.lock().unwrap()[0].text, "alpha");
        assert_eq!(emitted.lock().unwrap().len(), 1, "beta may still grow");
        stream
            .push_window(&parents[1..], Some(&timings[1..]))
            .unwrap();
        assert_eq!(emitted.lock().unwrap()[1].text, "beta g");
        assert_eq!(stream.finish().unwrap(), 3);

        let mut source = decode::DecodeOutput {
            segments: parents,
            language: None,
            windows: Vec::new(),
            dropped_windows: Vec::new(),
            speaker_turns_ms: Vec::new(),
            work: decode::DecodeWorkStats::default(),
            word_timings: Some(timings),
        };
        shift_decode_output(&mut source, 10.0);
        let batch = project_native_segments(
            &request,
            &source.segments,
            source.word_timings.as_deref(),
            None,
        )
        .unwrap();
        let emitted = emitted.lock().unwrap();
        assert_eq!(
            serde_json::to_value(&*emitted).unwrap(),
            serde_json::to_value(batch.segments).unwrap()
        );
        assert_eq!(
            emitted[0].start_sec,
            Some(10.2),
            "use DTW, not interpolation"
        );
        assert_eq!(emitted[1].end_sec, Some(12.2));
    }

    #[test]
    fn native_streaming_delayed_dtw_matches_whole_result_projection() {
        let mut request = native_request();
        request.diarize = true;
        let parents = vec![seg(0.0, 2.0, "one two"), seg(2.0, 4.0, "three")];
        for second_timings in [
            Vec::new(),
            vec![WordTiming {
                text: "three".into(),
                start_sec: 2.25,
                end_sec: 3.5,
            }],
        ] {
            let timings = vec![Vec::new(), second_timings];
            let emitted = Mutex::new(Vec::new());
            let callback = |segment| emitted.lock().unwrap().push(segment);
            let mut stream = NativeStreamProjector::new(&request, None, &callback, 0.0);
            stream
                .push_window(&parents[..1], Some(&timings[..1]))
                .unwrap();
            assert!(
                emitted.lock().unwrap().is_empty(),
                "DTW mode is not known yet"
            );
            stream
                .push_window(&parents[1..], Some(&timings[1..]))
                .unwrap();
            if !timings[1].is_empty() {
                assert_eq!(
                    emitted.lock().unwrap().len(),
                    3,
                    "release buffered words as soon as DTW exists"
                );
            }
            stream.finish().unwrap();
            let batch = project_native_segments(&request, &parents, Some(&timings), None).unwrap();
            assert_eq!(
                serde_json::to_value(&*emitted.lock().unwrap()).unwrap(),
                serde_json::to_value(batch.segments).unwrap()
            );
        }
    }

    #[test]
    fn native_streaming_untimed_unicode_subtitles_match_batch() {
        let mut request = native_request();
        request.backend_params.no_timestamps = true;
        request.backend_params.word_timestamps = Some(WordTimestampParams {
            max_len: Some(6),
            ..WordTimestampParams::default()
        });
        let mut parents = vec![seg(0.0, 2.0, "été ü"), seg(2.0, 4.0, "猫 fin")];
        parents[0].confidence = Some(0.1);
        parents[1].confidence = Some(0.3);
        let emitted = Mutex::new(Vec::new());
        let callback = |segment| emitted.lock().unwrap().push(segment);
        let mut stream = NativeStreamProjector::new(&request, None, &callback, 2.0);
        for parent in &parents {
            stream
                .push_window(std::slice::from_ref(parent), None)
                .unwrap();
        }
        assert!(
            !emitted.lock().unwrap().is_empty(),
            "closed group is streamed"
        );
        stream.finish().unwrap();
        let batch = project_native_segments(&request, &parents, None, None).unwrap();
        let emitted = emitted.lock().unwrap();
        assert_eq!(
            serde_json::to_value(&*emitted).unwrap(),
            serde_json::to_value(batch.segments).unwrap()
        );
        assert!(
            emitted
                .iter()
                .all(|s| s.start_sec.is_none() && s.end_sec.is_none())
        );
        assert_eq!(
            emitted.iter().map(|s| s.text.as_str()).collect::<Vec<_>>(),
            ["été ü", "猫 fin"]
        );
    }

    #[test]
    fn native_streaming_rejects_overlap_across_window_boundaries() {
        let mut request = native_request();
        request.backend_params.word_timestamps = Some(WordTimestampParams {
            enabled: true,
            ..WordTimestampParams::default()
        });
        let emitted = Mutex::new(Vec::new());
        let callback = |segment| emitted.lock().unwrap().push(segment);
        let mut stream = NativeStreamProjector::new(&request, None, &callback, 0.0);
        stream
            .push_window(
                &[seg(0.0, 2.0, "first")],
                Some(&[vec![WordTiming {
                    text: "first".into(),
                    start_sec: 0.1,
                    end_sec: 1.9,
                }]]),
            )
            .unwrap();
        let error = stream
            .push_window(
                &[seg(1.5, 3.0, "overlap")],
                Some(&[vec![WordTiming {
                    text: "overlap".into(),
                    start_sec: 1.5,
                    end_sec: 2.8,
                }]]),
            )
            .unwrap_err();
        assert!(error.to_string().contains("overlap"));
        assert_eq!(
            emitted.lock().unwrap().len(),
            1,
            "invalid window must never leak"
        );
    }

    #[test]
    fn native_streaming_plain_overlap_is_rejected_after_untimed_preview() {
        let request = native_request();
        let emitted = Mutex::new(Vec::new());
        let callback = |segment| emitted.lock().unwrap().push(segment);
        let mut stream = NativeStreamProjector::new(&request, None, &callback, 0.0);
        stream.push_window(&[seg(0.0, 2.0, "first")], None).unwrap();
        let mut untimed = seg(0.0, 1.0, "untimed");
        untimed.start_sec = None;
        untimed.end_sec = None;
        stream.push_window(&[untimed], None).unwrap();
        let error = stream
            .push_window(&[seg(1.5, 3.0, "overlap")], None)
            .unwrap_err();
        assert!(matches!(error, FwError::ContractViolation(_)));
        let emitted = emitted.lock().unwrap();
        assert_eq!(emitted.len(), 2, "invalid preview must never escape");
        assert_eq!(emitted[1].text, "untimed");
    }

    #[test]
    fn native_streaming_plain_malformed_timestamps_fail_before_delivery() {
        let request = native_request();
        for invalid in [
            seg(2.0, 1.0, "reversed"),
            seg(-1.0, 1.0, "negative"),
            seg(f64::NAN, 1.0, "nonfinite start"),
            seg(0.0, f64::INFINITY, "nonfinite end"),
        ] {
            let emitted = Mutex::new(Vec::new());
            let callback = |segment| emitted.lock().unwrap().push(segment);
            let mut stream = NativeStreamProjector::new(&request, None, &callback, 0.0);
            let error = stream.push_window(&[invalid], None).unwrap_err();
            assert!(matches!(error, FwError::ContractViolation(_)));
            assert!(emitted.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn native_streaming_cancellation_precedes_delivery() {
        let request = native_request();
        let token = CancellationToken::already_expired();
        let emitted = Mutex::new(Vec::new());
        let callback = |segment| emitted.lock().unwrap().push(segment);
        let mut stream = NativeStreamProjector::new(&request, Some(&token), &callback, 0.0);
        assert!(matches!(
            stream.push_window(&[seg(0.0, 1.0, "late")], None),
            Err(FwError::Cancelled(_))
        ));
        assert!(emitted.lock().unwrap().is_empty());
    }

    fn write_pcm16_mono_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
        let data_len = (samples.len() * 2) as u32;
        let mut bytes = Vec::with_capacity(44 + data_len as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36u32 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("write wav");
    }

    #[test]
    #[ignore = "requires FRANKEN_WHISPER_TEST_TINY_EN and FRANKEN_WHISPER_TEST_SPEECH_WAV"]
    fn english_only_speech_reports_the_working_language_on_all_native_backends() {
        let model =
            std::env::var("FRANKEN_WHISPER_TEST_TINY_EN").expect("path to ggml-tiny.en.bin");
        let wav = std::env::var("FRANKEN_WHISPER_TEST_SPEECH_WAV").expect("16 kHz mono speech WAV");
        let directory = tempfile::tempdir().unwrap();
        let engines: [&dyn crate::backend::Engine; 3] = [
            &crate::backend::WhisperCppNativeEngine,
            &crate::backend::InsanelyFastNativeEngine,
            &crate::backend::WhisperDiarizationNativeEngine,
        ];
        let mut request = native_request();
        request.model = Some(model);
        request.language = Some("fr".to_owned());
        for engine in engines {
            request.backend = engine.kind();
            let output = engine
                .run(
                    &request,
                    Path::new(&wav),
                    directory.path(),
                    Duration::from_secs(180),
                    None,
                )
                .expect("real native inference");
            assert!(
                !output.transcript.trim().is_empty(),
                "{:?}",
                request.backend
            );
            assert_eq!(output.language.as_deref(), Some("en"));
            assert_eq!(output.raw_output["language_from_inference"], true);
        }
    }

    #[test]
    fn native_silence_admission_is_conservative_at_every_engine_entry() {
        let engines: [&dyn crate::backend::StreamingEngine; 3] = [
            &crate::backend::WhisperCppNativeEngine,
            &crate::backend::InsanelyFastNativeEngine,
            &crate::backend::WhisperDiarizationNativeEngine,
        ];
        let directory = tempfile::tempdir().expect("temporary directory");
        let wav = directory.path().join("admission.wav");
        let mut request = native_request();
        // An explicit absent path makes reaching model resolution observable
        // without needing weights, inference, or process-global env mutation.
        request.model = Some(
            directory
                .path()
                .join("missing-model.bin")
                .to_string_lossy()
                .into_owned(),
        );
        request.backend_params.threads = Some(1);
        request.backend_params.no_gpu = true;
        request.backend_params.no_fallback = true;
        request.language = Some("auto".to_owned());
        request.backend_params.decoding = Some(crate::model::DecodingParams {
            no_speech_threshold: Some(1.0),
            ..crate::model::DecodingParams::default()
        });
        let quiet = (0..1_600)
            .map(|index| if index % 2 == 0 { 1_i16 } else { -1_i16 })
            .collect::<Vec<_>>();
        let brief = (0..160)
            .map(|index| {
                if index % 2 == 0 {
                    8_000_i16
                } else {
                    -8_000_i16
                }
            })
            .collect::<Vec<_>>();
        for (name, samples, digital_silence) in [
            ("quiet", quiet, false),
            ("brief", brief, false),
            ("exact-zero", vec![0_i16; 1_600], true),
            ("empty", Vec::new(), true),
        ] {
            write_pcm16_mono_wav(&wav, 16_000, &samples);
            for engine in engines {
                request.backend = engine.kind();
                let mut outcomes = vec![
                    (
                        "batch",
                        engine.run(
                            &request,
                            &wav,
                            directory.path(),
                            Duration::from_secs(60),
                            None,
                        ),
                    ),
                    (
                        "streaming",
                        engine.run_streaming(
                            &request,
                            &wav,
                            directory.path(),
                            Duration::from_secs(60),
                            None,
                            Box::new(|_| panic!("no model can publish a transcript")),
                        ),
                    ),
                ];
                if engine.kind() == BackendKind::WhisperDiarization {
                    outcomes.push((
                        "progress",
                        super::super::whisper_diarization_native::run_with_progress(
                            &request,
                            &wav,
                            directory.path(),
                            Duration::from_secs(60),
                            None,
                            &|_| panic!("no model can publish an ASR preview"),
                        ),
                    ));
                }
                for (entry, outcome) in outcomes {
                    if digital_silence {
                        let result = outcome.unwrap_or_else(|error| {
                            panic!("{} {entry} {name}: {error}", engine.name())
                        });
                        assert!(result.transcript.is_empty());
                        assert!(result.segments.is_empty());
                        assert_eq!(result.language, None, "auto is a policy, not a language");
                        assert_eq!(result.raw_output["silence"], true);
                        assert_eq!(result.raw_output["model_loaded"], false);
                    } else {
                        assert!(
                            matches!(outcome, Err(FwError::BackendUnavailable(_))),
                            "{} {entry} {name} must reach model resolution, got {outcome:?}",
                            engine.name()
                        );
                    }
                }
            }
        }
    }

    // ── Engine-trait shape ────────────────────────────────────────────────

    #[test]
    fn native_engine_name_follows_naming_convention() {
        let engine = super::super::WhisperCppNativeEngine;
        assert_eq!(engine.name(), "whisper.cpp-native");
    }

    #[test]
    fn native_engine_kind_matches_bridge_adapter() {
        let native = super::super::WhisperCppNativeEngine;
        let bridge = super::super::WhisperCppEngine;
        assert_eq!(native.kind(), bridge.kind());
        assert_eq!(native.kind(), BackendKind::WhisperCpp);
    }

    #[test]
    fn native_engine_name_distinct_from_bridge() {
        let native = super::super::WhisperCppNativeEngine;
        let bridge = super::super::WhisperCppEngine;
        assert_ne!(native.name(), bridge.name());
        assert!(native.name().contains("native"));
    }

    // ── Model resolution / availability ───────────────────────────────────

    #[test]
    fn run_without_any_configured_or_release_model_is_backend_unavailable() {
        let mut req = native_request();
        req.model = None;
        // This failure path exists only when neither an explicit default nor a
        // deterministically discoverable local model is present.
        if native_engine::configured_or_release_model_available() {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("a.wav");
        // A non-silent clip so we get past the silence pre-gate to the model
        // resolution error.
        let mut samples = vec![0i16; 1_600];
        samples.extend((0..16_000).map(|i| if i % 2 == 0 { 9_000i16 } else { -9_000 }));
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let err = run(&req, &wav, dir.path(), Duration::from_secs(1), None)
            .expect_err("no model => unavailable");
        assert!(matches!(err, FwError::BackendUnavailable(_)));
        let msg = err.to_string();
        assert!(
            msg.contains("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL"),
            "message names the env var: {msg}"
        );
    }

    #[test]
    fn run_nonexistent_model_spec_is_backend_unavailable_with_dirs() {
        let mut req = native_request();
        req.model = Some("definitely-not-a-real-model-zzz".to_owned());
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("a.wav");
        let mut samples = vec![0i16; 1_600];
        samples.extend((0..16_000).map(|i| if i % 2 == 0 { 9_000i16 } else { -9_000 }));
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let err = run(&req, &wav, dir.path(), Duration::from_secs(1), None)
            .expect_err("missing model => unavailable");
        assert!(matches!(err, FwError::BackendUnavailable(_)));
        let msg = err.to_string();
        assert!(
            msg.contains("ggml-definitely-not-a-real-model-zzz.bin"),
            "message names the searched filename: {msg}"
        );
    }

    #[test]
    fn is_available_is_memoized_within_ttl() {
        // The memoized and uncached probes must agree, and repeated calls within
        // the TTL must be served from the cache (proven by a populated cache
        // entry after the first call). We do not mutate env (forbidden under
        // edition 2024), so we assert consistency rather than a flip.
        reset_availability_cache();
        let direct = is_available_uncached();
        let memoized = is_available();
        assert_eq!(
            direct, memoized,
            "memoized availability must match the uncached probe"
        );
        // A cache entry now exists and a second call returns the same value.
        {
            let guard = availability_cache().lock().expect("lock");
            assert!(guard.is_some(), "first probe must populate the cache");
            assert_eq!(guard.expect("entry").1, memoized);
        }
        assert_eq!(
            is_available(),
            memoized,
            "second probe within TTL must return the cached value"
        );
        // The reset helper clears the cache for the next test.
        reset_availability_cache();
        assert!(
            availability_cache().lock().expect("lock").is_none(),
            "reset must clear the cache"
        );
    }

    // ── Silence pre-gate ──────────────────────────────────────────────────

    #[test]
    fn run_pure_silence_returns_empty_without_loading_model() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("silence.wav");
        write_pcm16_mono_wav(&wav, 16_000, &vec![0i16; 16_000]);

        let req = native_request();
        let start = std::time::Instant::now();
        let result = run(&req, &wav, dir.path(), Duration::from_secs(5), None)
            .expect("silence run should succeed");
        let elapsed = start.elapsed();

        assert!(result.segments.is_empty(), "silence => no segments");
        assert!(result.transcript.is_empty(), "silence => empty transcript");
        assert_eq!(result.raw_output["silence"].as_bool(), Some(true));
        assert_eq!(result.raw_output["model_loaded"].as_bool(), Some(false));
        assert_eq!(
            result.raw_output["schema_version"].as_str(),
            Some(SCHEMA_VERSION)
        );
        // The pre-gate must be cheap: no multi-GB model load happened.
        assert!(
            elapsed < Duration::from_secs(2),
            "silence pre-gate should return fast, took {elapsed:?}"
        );
    }

    // ── Cancellation ──────────────────────────────────────────────────────

    #[test]
    fn run_expired_token_is_cancelled_quickly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("tone.wav");
        let mut samples = vec![0i16; 1_600];
        samples.extend((0..16_000).map(|i| if i % 2 == 0 { 9_000i16 } else { -9_000 }));
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let req = native_request();
        let cancellation = CancellationToken::with_deadline_from_now(Duration::from_millis(0));
        std::thread::sleep(Duration::from_millis(5));

        let start = std::time::Instant::now();
        let result = run(
            &req,
            &wav,
            dir.path(),
            Duration::from_secs(1),
            Some(&cancellation),
        );
        assert!(result.is_err(), "expired token must cancel");
        assert!(
            matches!(result.unwrap_err(), FwError::Cancelled(_)),
            "expected FW-CANCELLED"
        );
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "cancellation should be fast"
        );
    }

    // ── Word-timestamp helpers operate on REAL-shaped segments ────────────

    #[test]
    fn explode_segments_to_words_interpolates_within_bounds() {
        let segments = vec![seg(0.0, 4.0, "and so my fellow")];
        let words = explode_segments_to_words(&segments, None).expect("explode");
        assert_eq!(words.len(), 4);
        assert!(words.iter().all(|w| !w.text.contains(' ')));
        // First word starts at the segment start, last ends at the segment end.
        assert_eq!(words[0].start_sec, Some(0.0));
        assert_eq!(words[3].end_sec, Some(4.0));
        // Linear interpolation: 4 words over 4s => 1s each.
        assert!((words[1].start_sec.unwrap() - 1.0).abs() < 1e-9);
        assert!((words[2].start_sec.unwrap() - 2.0).abs() < 1e-9);
    }

    #[test]
    fn explode_segments_without_bounds_keeps_none() {
        let segments = vec![TranscriptionSegment {
            start_sec: None,
            end_sec: None,
            text: "two words".to_owned(),
            speaker: None,
            confidence: Some(0.5),
        }];
        let words = explode_segments_to_words(&segments, None).expect("explode");
        assert_eq!(words.len(), 2);
        assert!(
            words
                .iter()
                .all(|w| w.start_sec.is_none() && w.end_sec.is_none())
        );
    }

    #[test]
    fn group_word_segments_by_len_groups_runs() {
        let words = explode_segments_to_words(
            &[seg(0.0, 8.0, "the quick brown fox jumps over the lazy dog")],
            None,
        )
        .expect("explode");
        let grouped = group_word_segments_by_len(&words, 10, None, None).expect("group");
        let texts: Vec<String> = grouped.iter().map(|s| s.text.clone()).collect();
        // max_len = 10 chars per group.
        assert_eq!(
            texts,
            vec!["the quick", "brown fox", "jumps over", "the lazy", "dog"]
        );
        // Group bounds span the constituent words.
        assert_eq!(grouped.first().unwrap().start_sec, Some(0.0));
        assert_eq!(grouped.last().unwrap().end_sec, Some(8.0));
    }

    #[test]
    fn group_word_segments_by_len_ignores_nan_confidence() {
        // One poisoned per-word confidence must not corrupt the grouped average:
        // the NaN is dropped from the mean, leaving a finite result.
        let words = vec![
            TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.0),
                text: "alpha".to_owned(),
                speaker: None,
                confidence: Some(0.8),
            },
            TranscriptionSegment {
                start_sec: Some(1.0),
                end_sec: Some(2.0),
                text: "beta".to_owned(),
                speaker: None,
                confidence: Some(f64::NAN),
            },
            TranscriptionSegment {
                start_sec: Some(2.0),
                end_sec: Some(3.0),
                text: "gamma".to_owned(),
                speaker: None,
                confidence: Some(0.6),
            },
        ];
        let grouped = group_word_segments_by_len(&words, 100, None, None).expect("group");
        assert_eq!(grouped.len(), 1);
        let conf = grouped[0].confidence.expect("finite confidence");
        assert!(
            conf.is_finite(),
            "grouped confidence must be finite: {conf}"
        );
        // Mean of the two finite confidences (0.8, 0.6), NaN excluded.
        assert!((conf - 0.7).abs() < 1e-9, "unexpected mean: {conf}");
    }

    #[test]
    fn build_segments_word_mode_splits_real_segments() {
        let engine_segments = vec![seg(0.0, 3.0, "hello there world")];
        let out = build_segments(
            &engine_segments,
            WordTimestampMode::Word,
            false,
            false,
            None,
        )
        .expect("build");
        assert_eq!(out.len(), 3);
        assert!(out.iter().all(|s| !s.text.contains(' ')));
    }

    #[test]
    fn finalize_segments_trims_clamps_and_clears_timestamps() {
        let segs = vec![
            TranscriptionSegment {
                start_sec: Some(0.5),
                end_sec: Some(1.5),
                text: "  hello world  ".to_owned(),
                speaker: None,
                confidence: Some(1.5),
            },
            TranscriptionSegment {
                start_sec: Some(2.0),
                end_sec: Some(3.0),
                text: "ok".to_owned(),
                speaker: None,
                confidence: Some(-0.2),
            },
        ];
        let kept = finalize_segments(&segs, false, None).expect("finalize");
        assert_eq!(kept[0].text, "hello world");
        assert_eq!(kept[0].confidence, Some(1.0));
        assert_eq!(kept[1].confidence, Some(0.0));

        let cleared = finalize_segments(&segs, true, None).expect("finalize");
        assert!(
            cleared
                .iter()
                .all(|s| s.start_sec.is_none() && s.end_sec.is_none())
        );
    }

    #[test]
    fn finalize_segments_sanitizes_nan_confidence() {
        // A NaN confidence must be sanitized to a safe finite value rather than
        // panicking under the nightly clamp-on-NaN behavior.
        let segs = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(1.0),
            text: "hello".to_owned(),
            speaker: None,
            confidence: Some(f64::NAN),
        }];
        let out = finalize_segments(&segs, false, None).expect("finalize");
        assert_eq!(out[0].confidence, Some(0.0));
    }

    #[test]
    fn finalize_segments_cancellation_propagates() {
        let segs = vec![seg(0.0, 1.0, "x")];
        let cancellation = CancellationToken::with_deadline_from_now(Duration::from_millis(0));
        std::thread::sleep(Duration::from_millis(5));
        let result = finalize_segments(&segs, false, Some(&cancellation));
        assert!(matches!(result.unwrap_err(), FwError::Cancelled(_)));
    }

    #[test]
    fn max_segment_length_drives_the_word_mode_when_no_word_params_are_given() {
        use crate::model::DecodingParams;

        let mut request = native_request();
        assert_eq!(
            request_word_timestamp_mode(&request),
            WordTimestampMode::None
        );
        let with_max = |max_len| {
            Some(DecodingParams {
                max_segment_length: Some(max_len),
                ..DecodingParams::default()
            })
        };
        request.backend_params.decoding = with_max(1);
        assert_eq!(
            request_word_timestamp_mode(&request),
            WordTimestampMode::Word
        );
        request.backend_params.decoding = with_max(42);
        assert_eq!(
            request_word_timestamp_mode(&request),
            WordTimestampMode::MaxLen(42)
        );
        request.backend_params.decoding = with_max(0);
        assert_eq!(
            request_word_timestamp_mode(&request),
            WordTimestampMode::None
        );
        // Explicit word-timestamp params win over --max-segment-length.
        request.backend_params.decoding = with_max(42);
        request.backend_params.word_timestamps = Some(WordTimestampParams {
            enabled: true,
            ..WordTimestampParams::default()
        });
        assert_eq!(
            request_word_timestamp_mode(&request),
            WordTimestampMode::Word
        );
    }

    #[test]
    fn timestamp_level_word_requests_one_segment_per_word() {
        use crate::model::DecodingParams;

        let mut request = native_request();
        request.backend_params.timestamp_level = Some(TimestampLevel::Chunk);
        assert_eq!(
            request_word_timestamp_mode(&request),
            WordTimestampMode::None
        );
        request.backend_params.timestamp_level = Some(TimestampLevel::Word);
        assert_eq!(
            request_word_timestamp_mode(&request),
            WordTimestampMode::Word
        );
        // An explicit --max-segment-length still decides the grouping.
        request.backend_params.decoding = Some(DecodingParams {
            max_segment_length: Some(30),
            ..DecodingParams::default()
        });
        assert_eq!(
            request_word_timestamp_mode(&request),
            WordTimestampMode::MaxLen(30)
        );
    }

    #[test]
    fn word_timestamp_mode_mapping() {
        assert_eq!(word_timestamp_mode(None), WordTimestampMode::None);
        assert_eq!(
            word_timestamp_mode(Some(&WordTimestampParams {
                enabled: true,
                ..Default::default()
            })),
            WordTimestampMode::Word
        );
        assert_eq!(
            word_timestamp_mode(Some(&WordTimestampParams {
                max_len: Some(0),
                ..Default::default()
            })),
            WordTimestampMode::None
        );
        assert_eq!(
            word_timestamp_mode(Some(&WordTimestampParams {
                max_len: Some(10),
                ..Default::default()
            })),
            WordTimestampMode::MaxLen(10)
        );
    }

    fn f32_encoder_policy_fixture() -> native_engine::EncoderInt8PolicyDecision {
        native_engine::EncoderInt8PolicyDecision {
            action: native_engine::EncoderInt8PolicyAction::F32Encoder,
            reason: "unit_test_fixture",
            calibration_id: native_engine::ENCODER_INT8_CALIBRATION_ID,
            corpus_wer_delta_budget: 0.0,
            measured_corpus_wer_delta: None,
            quant_rel_rmse_budget: 0.09,
        }
    }

    #[test]
    fn raw_output_word_flag_is_interpolated_when_requested() {
        let json = raw_output_json(
            "tiny.en",
            Path::new("/models/ggml-tiny.en.bin"),
            "fw-native-v1+sha256:abc".to_owned(),
            f32_encoder_policy_fixture(),
            &[],
            &[],
            &decode::DecodeWorkStats::default(),
            WordTimestampMode::Word,
            false,
            false,
            None,
        );
        assert_eq!(json["word_timestamps"].as_str(), Some("interpolated"));
        assert_eq!(json["implementation"].as_str(), Some("real-inference"));
        assert_eq!(json["schema_version"].as_str(), Some(SCHEMA_VERSION));
        assert_eq!(json["in_process"].as_bool(), Some(true));
        assert_eq!(json["dropped_windows"], json!([]));
        assert_eq!(json["decode_work"]["prompt_reset_retries"], json!(0));
    }

    /// bd-nt0d: `raw_output` reports what this run's forwards returned (the
    /// work record handed in), and keeps the policy decision separate: here
    /// the decision says quality-safe int8 while the run's encoder was the
    /// Metal one.
    #[test]
    fn raw_output_reports_the_runs_encoder_executions_not_the_policy_arm() {
        use native_engine::encoder::{
            EncoderExecution, METAL_PRECISION_SOURCE, metal_encoder_precision,
        };
        let metal = EncoderExecution {
            route: "gpu_fused_stem",
            precision: metal_encoder_precision(true, false, false, 64),
            precision_source: METAL_PRECISION_SOURCE,
        };
        let mut work = decode::DecodeWorkStats::default();
        work.encoder_executions.record(metal);
        work.encoder_executions.record(metal);
        let forced_int8 = native_engine::EncoderInt8PolicyDecision {
            action: native_engine::EncoderInt8PolicyAction::QualitySafeInt8Encoder,
            reason: "operator_forced_quality_safe_int8",
            ..f32_encoder_policy_fixture()
        };
        let json = raw_output_json(
            "large-v3-turbo",
            Path::new("/models/ggml-large-v3-turbo.bin"),
            "fw-native-v1+sha256:abc".to_owned(),
            forced_int8,
            &[],
            &[],
            &work,
            WordTimestampMode::None,
            false,
            false,
            None,
        );
        assert_eq!(json["encoder_int8_policy"]["action"], "quality_safe_int8");
        assert_eq!(
            json["encoder_int8_policy"]["reason"],
            "operator_forced_quality_safe_int8"
        );
        assert_eq!(json["encoder_route"], "gpu_fused_stem");
        assert_eq!(
            json["encoder_execution"],
            json!([{
                "route": "gpu_fused_stem",
                "encoder_calls": 2,
                "precision_source": "metal_encoder",
                "precision": {
                    "conv_stem": "f16",
                    "attn_qkv": "f16",
                    "attention": "f16_kv",
                    "attn_out": "f16",
                    "mlp_fc1": "f16",
                    "mlp_fc2": "f16",
                },
            }])
        );
    }

    /// bd-nt0d: `encoder_route` names a route only when the run's forwards
    /// all took it; with none (a cache hit) or two, only `encoder_execution`
    /// speaks.
    #[test]
    fn raw_output_encoder_route_is_absent_unless_one_route_ran() {
        use native_engine::encoder::{EncoderExecution, EncoderPrecision, GemmPrecision};
        let cpu = EncoderExecution {
            route: "cpu:gpu_forward_failed",
            precision: EncoderPrecision {
                conv_stem: GemmPrecision::F32,
                attn_qkv: GemmPrecision::F32,
                attention: GemmPrecision::F32,
                attn_out: GemmPrecision::F32,
                mlp_fc1: GemmPrecision::F32,
                mlp_fc2: GemmPrecision::F32,
            },
            precision_source: "encoder_int8_policy",
        };
        let metal = EncoderExecution {
            route: "gpu_fused_stem",
            ..cpu
        };
        let report = |work: &decode::DecodeWorkStats| {
            raw_output_json(
                "large-v3-turbo",
                Path::new("/models/ggml-large-v3-turbo.bin"),
                "fw-native-v1+sha256:abc".to_owned(),
                f32_encoder_policy_fixture(),
                &[],
                &[],
                work,
                WordTimestampMode::None,
                false,
                false,
                None,
            )
        };

        let none = report(&decode::DecodeWorkStats::default());
        assert!(none.get("encoder_route").is_none(), "{none}");
        assert_eq!(none["encoder_execution"], json!([]));
        assert_eq!(none["encoder_int8_policy"]["action"], "f32");

        let mut mixed = decode::DecodeWorkStats::default();
        mixed.encoder_executions.record(metal);
        mixed.encoder_executions.record(cpu);
        let mixed = report(&mixed);
        assert!(mixed.get("encoder_route").is_none(), "{mixed}");
        let routes: Vec<&str> = mixed["encoder_execution"]
            .as_array()
            .expect("array")
            .iter()
            .filter_map(|entry| entry["route"].as_str())
            .collect();
        assert_eq!(routes, ["gpu_fused_stem", "cpu:gpu_forward_failed"]);
    }

    #[test]
    fn raw_output_surfaces_dropped_windows_structurally() {
        let dropped = vec![decode::DroppedWindow {
            start_sec: 514.0,
            end_sec: 544.0,
            reason: "window_closed_no_timestamp",
            no_speech_prob: 5.6e-10,
            avg_logprob: -0.111,
            retried: true,
        }];
        let work = decode::DecodeWorkStats {
            prompt_reset_retries: 1,
            ..decode::DecodeWorkStats::default()
        };
        let json = raw_output_json(
            "large-v3-turbo",
            Path::new("/models/ggml-large-v3-turbo.bin"),
            "fw-native-v1+sha256:abc".to_owned(),
            f32_encoder_policy_fixture(),
            &[],
            &dropped,
            &work,
            WordTimestampMode::None,
            false,
            false,
            None,
        );
        let windows = json["dropped_windows"].as_array().expect("array");
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0]["start_sec"], json!(514.0));
        assert_eq!(windows[0]["end_sec"], json!(544.0));
        assert_eq!(windows[0]["reason"], json!("window_closed_no_timestamp"));
        assert_eq!(windows[0]["retried"], json!(true));
        assert_eq!(json["decode_work"]["prompt_reset_retries"], json!(1));
    }

    #[test]
    fn raw_output_word_flag_is_dtw_when_dtw_used() {
        let projection = DtwProjectionReport {
            input_engine_segments: 1,
            input_timed_segments: 1,
            canonical_units: 2,
            output_segments: 2,
            decoder_word_units: 2,
            interpolated_fallback_units: 0,
            segment_geometry_fallback_units: 0,
            interpolated_fallback_segments: 0,
            segment_geometry_fallback_segments: 0,
            clamped_units: 1,
            expanded_units: 1,
            timestamps_suppressed: false,
            word_aligned_safe: true,
        };
        let json = raw_output_json(
            "tiny.en",
            Path::new("/models/ggml-tiny.en.bin"),
            "fw-native-v1+sha256:abc".to_owned(),
            f32_encoder_policy_fixture(),
            &[],
            &[],
            &decode::DecodeWorkStats::default(),
            WordTimestampMode::Word,
            false,
            false,
            Some(&projection),
        );
        assert_eq!(json["word_timestamps"].as_str(), Some("dtw"));
        assert_eq!(
            json["projection_timeline"]["schema_version"].as_str(),
            Some(DTW_PROJECTION_SCHEMA_VERSION)
        );
        assert_eq!(
            json["projection_timeline"]["interval_semantics"].as_str(),
            Some("half_open")
        );
        assert_eq!(
            json["projection_timeline"]["word_aligned_safe"].as_bool(),
            Some(true)
        );
        assert_eq!(json["projection_timeline"]["fallback_reasons"], json!([]));
    }

    #[test]
    fn build_segments_dtw_uses_real_word_times() {
        let engine = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(2.0),
            text: " hello world".to_owned(),
            speaker: None,
            confidence: Some(0.9),
        }];
        let timings = vec![vec![
            WordTiming {
                text: "hello".to_owned(),
                start_sec: 0.3,
                end_sec: 0.9,
            },
            WordTiming {
                text: "world".to_owned(),
                start_sec: 0.9,
                end_sec: 1.8,
            },
        ]];
        let outcome =
            build_segments_dtw(&engine, &timings, WordTimestampMode::Word, false, None).unwrap();
        let out = outcome.segments;
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "hello");
        assert_eq!(out[0].start_sec, Some(0.3));
        assert_eq!(out[0].end_sec, Some(0.9));
        assert_eq!(out[1].text, "world");
        assert_eq!(out[1].start_sec, Some(0.9));
        // Strictly monotonic, non-overlapping.
        assert!(out[0].end_sec <= out[1].start_sec);
        assert_eq!(outcome.report.decoder_word_units, 2);
        assert!(outcome.report.word_aligned_safe);
    }

    fn timed_word(text: &str, start_sec: f64, end_sec: f64) -> WordTiming {
        WordTiming {
            text: text.to_owned(),
            start_sec,
            end_sec,
        }
    }

    #[test]
    fn shared_projection_preserves_real_word_times_and_source_speaker_boundaries() {
        let mut request = native_request();
        request.backend_params.timestamp_level = Some(TimestampLevel::Word);
        let mut engine = vec![seg(0.0, 3.0, "hello world"), seg(3.0, 5.0, "right now")];
        engine[0].speaker = Some("SPEAKER_00".to_owned());
        engine[1].speaker = Some("SPEAKER_01".to_owned());
        let timings = vec![
            vec![timed_word("hello", 0.2, 0.6), timed_word("world", 0.6, 2.8)],
            vec![timed_word("right", 3.2, 4.7), timed_word("now", 4.7, 4.9)],
        ];
        let projected = project_native_segments(&request, &engine, Some(&timings), None)
            .expect("shared real-word projection");
        assert_eq!(projected.segments.len(), 4);
        assert_eq!(projected.segments[0].start_sec, Some(0.2));
        assert_eq!(projected.segments[0].end_sec, Some(0.6));
        assert_eq!(projected.segments[2].start_sec, Some(3.2));
        assert_eq!(
            super::super::transcript_from_segments(&projected.segments),
            "hello world right now"
        );
        assert_eq!(projected.segments[1].speaker.as_deref(), Some("SPEAKER_00"));
        assert_eq!(projected.segments[2].speaker.as_deref(), Some("SPEAKER_01"));
        let mut metadata = json!({});
        projected.annotate_raw_output(&mut metadata);
        assert_eq!(metadata["word_timestamps"], "dtw");
        assert_eq!(metadata["projection_timeline"]["decoder_word_units"], 4);
        assert_eq!(metadata["projection_timeline"]["word_aligned_safe"], true);
        assert!(metadata.get(DIARIZATION_WORD_UNITS_KEY).is_none());

        // A subtitle limit must never join different speakers merely because
        // both speakers' words fit in the same character budget.
        request.backend_params.decoding = Some(crate::model::DecodingParams {
            max_segment_length: Some(80),
            ..crate::model::DecodingParams::default()
        });
        for timing_source in [Some(timings.as_slice()), None] {
            let grouped = project_native_segments(&request, &engine, timing_source, None)
                .expect("speaker-preserving grouping");
            assert_eq!(grouped.segments.len(), 2);
            assert_eq!(grouped.segments[0].text, "hello world");
            assert_eq!(grouped.segments[1].text, "right now");
            assert_eq!(grouped.segments[0].speaker, engine[0].speaker);
            assert_eq!(grouped.segments[1].speaker, engine[1].speaker);
        }
    }

    #[test]
    fn shared_projection_distinguishes_missing_partial_and_invalid_alignment() {
        let mut request = native_request();
        request.backend_params.timestamp_level = Some(TimestampLevel::Word);
        let engine = vec![seg(0.0, 2.0, "alpha beta"), seg(2.0, 4.0, "gamma delta")];
        let absent = vec![Vec::new(), Vec::new()];
        for timings in [None, Some(absent.as_slice())] {
            let projected = project_native_segments(&request, &engine, timings, None)
                .expect("honest interpolation fallback");
            let mut metadata = json!({});
            projected.annotate_raw_output(&mut metadata);
            assert_eq!(metadata["word_timestamps"], "interpolated");
            assert!(metadata.get("projection_timeline").is_none());
            assert_eq!(projected.segments[0].end_sec, Some(1.0));
            assert_eq!(
                super::super::transcript_from_segments(&projected.segments),
                "alpha beta gamma delta"
            );
        }
        let mut partial = vec![vec![
            timed_word("alpha", 0.1, 0.3),
            timed_word("beta", 0.3, 1.9),
        ]];
        let projected = project_native_segments(&request, &engine, Some(&partial), None)
            .expect("missing second-segment timing stays attached to that segment");
        let mut metadata = json!({});
        projected.annotate_raw_output(&mut metadata);
        assert_eq!(metadata["word_timestamps"], "dtw");
        assert_eq!(metadata["projection_timeline"]["decoder_word_units"], 2);
        assert_eq!(
            metadata["projection_timeline"]["interpolated_fallback_units"],
            2
        );
        assert_eq!(metadata["projection_timeline"]["word_aligned_safe"], false);
        assert_eq!(projected.segments[2].text, "gamma");
        assert_eq!(projected.segments[2].start_sec, Some(2.0));

        partial[0][0].start_sec = f64::NAN;
        let error = project_native_segments(&request, &engine, Some(&partial), None)
            .expect_err("malformed alignment must not silently become interpolation");
        assert!(
            error
                .to_string()
                .contains("FW-DTW-PROJECTION-WORD-NONFINITE")
        );
        let extra = vec![Vec::new(), Vec::new(), Vec::new()];
        let error = project_native_segments(&request, &engine, Some(&extra), None)
            .expect_err("even empty excess timing vectors violate the association");
        assert!(
            error
                .to_string()
                .contains("FW-DTW-PROJECTION-EXTRA-SEGMENTS")
        );
    }

    #[test]
    fn shared_projection_keeps_the_diarization_regroup_plan_and_cancellation() {
        let mut request = native_request();
        request.diarize = true;
        let engine = vec![seg(0.0, 3.0, "alpha beta gamma")];
        let timings = vec![vec![
            timed_word("alpha", 0.2, 0.8),
            timed_word("beta", 0.8, 1.5),
            timed_word("gamma", 1.5, 2.8),
        ]];
        let mut projected = project_native_segments(&request, &engine, Some(&timings), None)
            .expect("diarization word units");
        let mut metadata = json!({});
        projected.annotate_raw_output(&mut metadata);
        let plan: DiarizationWordUnitPlan =
            serde_json::from_value(metadata[DIARIZATION_WORD_UNITS_KEY].clone()).expect("plan");
        label(&mut projected.segments, &[Some("A"), Some("A"), Some("B")]);
        let regrouped = plan
            .regroup(&projected.segments)
            .expect("regroup attributed words");
        assert_eq!(regrouped.len(), 2);
        assert_eq!(regrouped[0].text, "alpha beta");
        assert_eq!(regrouped[0].start_sec, Some(0.0));
        assert_eq!(regrouped[0].end_sec, Some(1.5));
        assert_eq!(regrouped[1].text, "gamma");
        assert_eq!(regrouped[1].start_sec, Some(1.5));
        assert_eq!(regrouped[1].end_sec, Some(3.0));

        let cancelled = CancellationToken::with_deadline_from_now(Duration::ZERO);
        assert!(matches!(
            project_native_segments(&request, &engine, Some(&timings), Some(&cancelled)),
            Err(FwError::Cancelled(_))
        ));
    }

    #[test]
    fn shared_projection_keeps_asr_text_unchanged_for_unspaced_scripts() {
        let mut request = native_request();
        request.diarize = true;
        let engine = vec![seg(0.0, 2.0, "  日本語です。  ")];
        let timings = vec![vec![
            timed_word("日本語", 0.1, 1.2),
            timed_word("です。", 1.2, 1.9),
        ]];
        let projected = project_native_segments(&request, &engine, Some(&timings), None)
            .expect("unspaced-script projection");
        assert_eq!(projected.segments.len(), 2);
        assert_eq!(projected.transcript, "日本語です。");
        let plan = projected.word_unit_plan.expect("diarization regroup plan");
        let regrouped = plan.regroup(&projected.segments).expect("regroup");
        assert_eq!(regrouped[0].text, projected.transcript);
    }

    fn engine_segment(start: f64, end: f64, text: &str) -> TranscriptionSegment {
        TranscriptionSegment {
            start_sec: Some(start),
            end_sec: Some(end),
            text: text.to_owned(),
            speaker: None,
            confidence: Some(0.9),
        }
    }

    /// Diarization-only DTW units for two engine segments, with the plan the
    /// backend records for them.
    fn diarization_units() -> (Vec<TranscriptionSegment>, DiarizationWordUnitPlan) {
        let engine = vec![
            engine_segment(0.0, 3.0, " ask not what your country"),
            engine_segment(3.0, 5.0, " can do"),
        ];
        let timings = vec![
            vec![
                timed_word("ask", 0.1, 0.5),
                timed_word("not", 0.5, 1.0),
                timed_word("what", 1.2, 1.6),
                timed_word("your", 1.6, 2.0),
                timed_word("country", 2.0, 2.9),
            ],
            vec![timed_word("can", 3.1, 3.6), timed_word("do", 3.6, 4.8)],
        ];
        let outcome =
            build_segments_dtw(&engine, &timings, WordTimestampMode::None, false, None).unwrap();
        assert_eq!(outcome.unit_source_segments, vec![0, 0, 0, 0, 0, 1, 1]);
        let plan =
            DiarizationWordUnitPlan::new(&engine, &outcome.unit_source_segments).expect("plan");
        (outcome.segments, plan)
    }

    fn label(units: &mut [TranscriptionSegment], speakers: &[Option<&str>]) {
        for (unit, speaker) in units.iter_mut().zip(speakers) {
            unit.speaker = speaker.map(str::to_owned);
        }
    }

    #[test]
    fn diarization_word_units_collapse_back_into_engine_segments() {
        let (mut units, plan) = diarization_units();
        assert_eq!(plan.units, 7);
        assert_eq!(plan.segments.len(), 2);
        assert_eq!(plan.segments[0].text, "ask not what your country");

        let a = Some("SPEAKER_00");
        label(&mut units, &[a, a, a, a, a, a, a]);
        let regrouped = plan.regroup(&units).expect("regroup");
        // One speaker throughout: the engine's own segments, text and times.
        assert_eq!(regrouped.len(), 2);
        assert_eq!(regrouped[0].text, "ask not what your country");
        assert_eq!(
            (regrouped[0].start_sec, regrouped[0].end_sec),
            (Some(0.0), Some(3.0))
        );
        assert_eq!(regrouped[1].text, "can do");
        assert_eq!(
            (regrouped[1].start_sec, regrouped[1].end_sec),
            (Some(3.0), Some(5.0))
        );
        assert!(regrouped.iter().all(|s| s.speaker.as_deref() == a));
    }

    #[test]
    fn diarization_word_units_split_only_at_speaker_changes() {
        let (mut units, plan) = diarization_units();
        let (a, b) = (Some("SPEAKER_00"), Some("SPEAKER_01"));
        label(&mut units, &[a, a, b, b, b, b, None]);
        let regrouped = plan.regroup(&units).expect("regroup");
        let shape: Vec<_> = regrouped
            .iter()
            .map(|s| {
                (
                    s.start_sec.unwrap(),
                    s.end_sec.unwrap(),
                    s.speaker.as_deref(),
                    s.text.as_str(),
                )
            })
            .collect();
        assert_eq!(
            shape,
            vec![
                // Engine start, word-unit end at the speaker change.
                (0.0, 1.0, a, "ask not"),
                // Word-unit start at the change, engine end.
                (1.2, 3.0, b, "what your country"),
                (3.0, 3.6, b, "can"),
                // Unattributed words stay unknown rather than inheriting.
                (3.6, 5.0, None, "do"),
            ]
        );
    }

    #[test]
    fn diarization_word_units_keep_unspaced_scripts_unspaced() {
        let engine = vec![engine_segment(0.0, 2.0, "你好世界")];
        let timings = vec![vec![
            timed_word("你好", 0.1, 0.9),
            timed_word("世界", 0.9, 1.8),
        ]];
        let outcome =
            build_segments_dtw(&engine, &timings, WordTimestampMode::None, false, None).unwrap();
        let plan =
            DiarizationWordUnitPlan::new(&engine, &outcome.unit_source_segments).expect("plan");
        let mut units = outcome.segments;
        label(&mut units, &[Some("SPEAKER_00"), Some("SPEAKER_01")]);
        let regrouped = plan.regroup(&units).expect("regroup");
        assert_eq!(regrouped[0].text, "你好");
        assert_eq!(regrouped[1].text, "世界");
    }

    #[test]
    fn diarization_word_unit_plan_refuses_a_changed_unit_list() {
        let (units, plan) = diarization_units();
        assert!(plan.regroup(&units[..6]).is_none(), "a unit went missing");
        let mut torn = plan.clone();
        torn.segments[1].unit_start = 4;
        assert!(torn.regroup(&units).is_none(), "ranges must tile the units");
        // An index that names no engine segment cannot form a plan.
        assert!(DiarizationWordUnitPlan::new(&[], &[0]).is_none());
        assert!(plan.owned_phrases(&units[..6], |_| true).is_none());
    }

    #[test]
    fn phrases_cut_at_window_seams_keep_their_words_for_the_diarizer() {
        fn texts(segments: &[TranscriptionSegment]) -> Vec<&str> {
            segments.iter().map(|s| s.text.trim()).collect()
        }
        let (units, plan) = diarization_units();
        let phrases = plan
            .owned_phrases(&units, |word| {
                word.start_sec >= Some(0.5) && word.start_sec < Some(3.5)
            })
            .expect("phrases");
        let mut segments: Vec<_> = phrases.iter().map(|p| p.segment.clone()).collect();
        assert_eq!(texts(&segments), ["not what your country", "can"]);
        assert_eq!(
            (segments[0].start_sec, segments[0].end_sec),
            (units[1].start_sec, units[4].end_sec)
        );
        assert_eq!(plan.owned_phrases(&units, |_| false), Some(Vec::new()));

        // The merge dropped a word the previous window also heard, and added a
        // segment that never had words.
        segments[0].text = "what your country".to_owned();
        segments.push(engine_segment(3.6, 4.0, "again"));
        let (mut units, plan) = DiarizationWordUnitPlan::from_phrases(&segments, &phrases);
        assert_eq!(texts(&units), ["what", "your", "country", "can", "again"]);
        let (a, b) = (Some("SPEAKER_00"), Some("SPEAKER_01"));
        label(&mut units, &[a, b, b, b, b]);
        let regrouped = plan.regroup(&units).expect("regroup");
        assert_eq!(texts(&regrouped), ["what", "your country", "can", "again"]);

        // A whole segment the merge removed does not shift its neighbours' words.
        let (units, _) = DiarizationWordUnitPlan::from_phrases(&segments[1..2], &phrases);
        assert_eq!(texts(&units), ["can"]);
    }

    #[test]
    fn regroup_applies_the_recorded_plan_once_and_updates_provenance() {
        let (mut units, plan) = diarization_units();
        let a = Some("SPEAKER_00");
        label(&mut units, &[a, a, a, a, a, a, a]);
        let mut result = TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: "ask not what your country can do".to_owned(),
            language: Some("en".to_owned()),
            segments: units,
            acceleration: None,
            diarization: None,
            raw_output: json!({
                "projection_timeline": {"output_segments": 7},
                DIARIZATION_WORD_UNITS_KEY: plan,
            }),
            artifact_paths: Vec::new(),
        };
        assert_eq!(
            crate::backend::regroup_diarization_word_units(&mut result),
            Some(7)
        );
        assert_eq!(result.segments.len(), 2);
        assert_eq!(
            result.raw_output["projection_timeline"]["output_segments"],
            2
        );
        assert!(result.acceleration.is_none());
        assert_eq!(
            result
                .segments
                .iter()
                .map(|segment| segment.confidence)
                .collect::<Vec<_>>(),
            vec![Some(0.9), Some(0.9)],
            "a pipeline that skipped acceleration keeps backend confidence semantics"
        );
        // The unit list no longer matches the plan, so a second pass is a no-op.
        assert_eq!(
            crate::backend::regroup_diarization_word_units(&mut result),
            None
        );
        assert_eq!(result.segments.len(), 2);
    }

    #[test]
    fn regroup_keeps_raw_confidences_parallel_to_the_segments() {
        // bd-raw-segment-confidence-isdm: the raw per-unit confidences are
        // averaged over the final speaker runs before shares are normalized.
        let (mut units, plan) = diarization_units();
        let (a, b) = (Some("SPEAKER_00"), Some("SPEAKER_01"));
        label(&mut units, &[a, a, b, b, b, b, None]);
        let acceleration = |raw_confidences| crate::model::AccelerationReport {
            backend: crate::model::AccelerationBackend::None,
            input_values: 7,
            normalized_confidences: true,
            pre_mass: Some(4.0),
            post_mass: Some(1.0),
            notes: Vec::new(),
            raw_confidences,
        };
        let result_with = |raw_confidences| TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: "ask not what your country can do".to_owned(),
            language: Some("en".to_owned()),
            segments: units.clone(),
            acceleration: Some(acceleration(raw_confidences)),
            diarization: None,
            raw_output: json!({ DIARIZATION_WORD_UNITS_KEY: plan.clone() }),
            artifact_paths: Vec::new(),
        };

        let mut result = result_with(vec![
            Some(0.5),
            Some(0.5),
            Some(0.5),
            Some(0.75),
            Some(1.0),
            Some(0.25),
            None,
        ]);
        assert_eq!(
            crate::backend::regroup_diarization_word_units(&mut result),
            Some(7)
        );
        assert_eq!(result.segments.len(), 4);
        let report = result.acceleration.expect("acceleration");
        assert_eq!(
            report.raw_confidences,
            vec![Some(0.5), Some(0.75), Some(0.25), None],
            "a run of units averages their raw values; an all-None run stays None"
        );
        let weights = [0.5, 0.75, 0.25, 2.0_f64.ln_1p() + 1.0];
        let mass: f64 = weights.iter().sum();
        assert_eq!(report.input_values, 4);
        assert!(report.normalized_confidences);
        assert_eq!(report.pre_mass, Some(mass));
        for (segment, weight) in result.segments.iter().zip(weights) {
            assert_eq!(segment.confidence, Some(weight / mass));
        }
        let emitted_mass: f64 = result.segments.iter().filter_map(|s| s.confidence).sum();
        assert!((emitted_mass - 1.0).abs() < 1e-12);
        assert_eq!(report.post_mass, Some(emitted_mass));

        // A raw vector that no longer matches the units is dropped, never
        // misaligned or replaced with previously normalized word shares.
        let mut stale = result_with(vec![Some(0.5); 3]);
        assert_eq!(
            crate::backend::regroup_diarization_word_units(&mut stale),
            Some(7)
        );
        let report = stale.acceleration.expect("acceleration");
        assert!(report.raw_confidences.is_empty());
        assert!(!report.normalized_confidences);
        assert_eq!(report.input_values, stale.segments.len());
        assert_eq!(report.pre_mass, None);
        assert_eq!(report.post_mass, None);
        assert!(report.notes.iter().any(|note| note.contains("invalidated")));
    }

    #[test]
    fn regroup_returns_a_segments_own_confidence_exactly() {
        // Every word unit of an engine segment carries that segment's value.
        // Averaging n copies drifts by an ulp (five copies of 0.8123456789
        // average to 0.8123456789000001; three of 0.1 to 0.10000000000000002),
        // so raw_confidences stopped being the backend's own value whenever
        // diarization regrouped the units.
        let (mut units, plan) = diarization_units();
        let a = Some("SPEAKER_00");
        label(&mut units, &[a, a, a, a, a, a, a]);
        let (first, second) = (0.8123456789, 0.1);
        for (index, unit) in units.iter_mut().enumerate() {
            unit.confidence = Some(if index < 5 { first } else { second });
        }
        let mut result = TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: "ask not what your country can do".to_owned(),
            language: Some("en".to_owned()),
            segments: units,
            acceleration: None,
            diarization: None,
            raw_output: json!({ DIARIZATION_WORD_UNITS_KEY: plan }),
            artifact_paths: Vec::new(),
        };
        // Exercise the production order: the acceleration stage first sees
        // five copies of the first segment's confidence and two of the second.
        let unit_report = crate::accelerate::apply(&mut result);
        assert_eq!(unit_report.input_values, 7);
        assert_eq!(
            crate::backend::regroup_diarization_word_units(&mut result),
            Some(7)
        );
        let confidences: Vec<Option<f64>> = result
            .segments
            .iter()
            .map(|segment| segment.confidence)
            .collect();
        let mass = first + second;
        assert_eq!(
            confidences,
            vec![Some(first / mass), Some(second / mass)],
            "with no speaker split, final shares equal a run without diarization"
        );
        let report = result.acceleration.expect("acceleration");
        assert_eq!(
            report.raw_confidences,
            vec![Some(first), Some(second)],
            "the regrouped raw value is the engine segment's own value, bit for bit"
        );
        assert_eq!(report.input_values, 2);
        assert_eq!(report.pre_mass, Some(mass));
        let emitted_mass: f64 = result.segments.iter().filter_map(|s| s.confidence).sum();
        assert_eq!(report.post_mass, Some(emitted_mass));
        assert!((emitted_mass - 1.0).abs() < 1e-12);

        // A run that mixes values still averages them.
        assert_eq!(super::run_confidence(&[0.5, 1.0]), Some(0.75));
        assert_eq!(super::run_confidence(&[0.1, 0.1, 0.1]), Some(0.1));
        assert_eq!(super::run_confidence(&[]), None);
    }

    #[test]
    fn regroup_normalizes_missing_confidence_from_final_segment_text() {
        let (mut units, plan) = diarization_units();
        let (a, b) = (Some("SPEAKER_00"), Some("SPEAKER_01"));
        label(&mut units, &[a, a, b, b, b, b, None]);
        for (index, unit) in units.iter_mut().enumerate() {
            unit.confidence = (index >= 5).then_some(0.25);
        }
        let mut result = TranscriptionResult {
            backend: BackendKind::WhisperCpp,
            transcript: "ask not what your country can do".to_owned(),
            language: Some("en".to_owned()),
            segments: units,
            acceleration: None,
            diarization: None,
            raw_output: json!({ DIARIZATION_WORD_UNITS_KEY: plan }),
            artifact_paths: Vec::new(),
        };
        crate::accelerate::apply(&mut result);
        assert_eq!(
            crate::backend::regroup_diarization_word_units(&mut result),
            Some(7)
        );

        // The two missing values use the lengths of "ask not" (7) and
        // "what your country" (17), not the means of their words' weights.
        let weights = [7.0_f64.ln_1p() + 1.0, 17.0_f64.ln_1p() + 1.0, 0.25, 0.25];
        let mass: f64 = weights.iter().sum();
        assert_eq!(
            result
                .segments
                .iter()
                .map(|segment| segment.text.as_str())
                .collect::<Vec<_>>(),
            ["ask not", "what your country", "can", "do"]
        );
        for (segment, weight) in result.segments.iter().zip(weights) {
            assert!((segment.confidence.unwrap() - weight / mass).abs() < 1e-12);
        }
        let report = result.acceleration.expect("acceleration");
        assert_eq!(
            report.raw_confidences,
            vec![None, None, Some(0.25), Some(0.25)]
        );
        assert_eq!(report.input_values, 4);
        assert_eq!(report.pre_mass, Some(mass));
        assert!(report.normalized_confidences);
        let emitted_mass: f64 = result.segments.iter().filter_map(|s| s.confidence).sum();
        assert_eq!(report.post_mass, Some(emitted_mass));
        assert!((emitted_mass - 1.0).abs() < 1e-12);
    }

    #[test]
    fn dtw_adapter_normalizes_zero_width_terminal_word_for_acoustic_projection() {
        let engine = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(1.0),
            text: " alpha beta".to_owned(),
            speaker: None,
            confidence: Some(0.9),
        }];
        let timings = vec![vec![
            WordTiming {
                text: "alpha".to_owned(),
                start_sec: 0.0,
                end_sec: 1.0,
            },
            WordTiming {
                text: "beta".to_owned(),
                start_sec: 1.0,
                end_sec: 1.0,
            },
        ]];

        let outcome = build_segments_dtw(&engine, &timings, WordTimestampMode::Word, false, None)
            .expect("valid quantized DTW geometry must normalize");
        let adapted = outcome.segments;
        assert_eq!(adapted.len(), 2);
        assert_eq!(adapted[0].start_sec, Some(0.0));
        assert_eq!(adapted[0].end_sec, Some(0.999));
        assert_eq!(adapted[1].start_sec, Some(0.999));
        assert_eq!(adapted[1].end_sec, Some(1.0));
        assert_eq!(outcome.report.expanded_units, 1);
        assert_eq!(outcome.report.clamped_units, 2);
        assert!(outcome.report.word_aligned_safe);
        assert_eq!(
            outcome.canonical_units[1].provenance,
            ProjectionUnitProvenance::DecoderWordTimestamp
        );

        let turns = vec![crate::model::DiarizationTurn {
            start_ms: 0,
            end_ms: 1_000,
            speaker_ref: Some("speaker_a".to_owned()),
            speaker_confidence: Some(0.9),
            change_confidence: Some(0.8),
            overlap_suspected: false,
            hard_hint_attributed: false,
        }];
        let projection =
            crate::diarization::project_diarization_onto_segments(&adapted, &turns, true)
                .expect("canonical DTW units must satisfy acoustic projection");
        assert_eq!(projection.segments.len(), 2);
        assert!(
            projection
                .segments
                .iter()
                .all(|segment| segment.speaker.as_deref() == Some("speaker_a"))
        );
    }

    #[test]
    fn build_segments_dtw_falls_back_to_interpolation_for_untimed_segment() {
        // Segment 1 has DTW words; segment 0 has none (empty inner vec) → it is
        // interpolated, so no words are dropped.
        let engine = vec![
            TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.0),
                text: " a b".to_owned(),
                speaker: None,
                confidence: None,
            },
            TranscriptionSegment {
                start_sec: Some(1.0),
                end_sec: Some(2.0),
                text: " c".to_owned(),
                speaker: None,
                confidence: None,
            },
        ];
        let timings = vec![
            Vec::new(),
            vec![WordTiming {
                text: "c".to_owned(),
                start_sec: 1.2,
                end_sec: 1.9,
            }],
        ];
        let outcome =
            build_segments_dtw(&engine, &timings, WordTimestampMode::Word, false, None).unwrap();
        let out = outcome.segments;
        // "a", "b" (interpolated) + "c" (dtw) = 3 words.
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].text, "a");
        assert_eq!(out[1].text, "b");
        assert_eq!(out[2].text, "c");
        assert_eq!(out[2].start_sec, Some(1.2));
        assert_eq!(outcome.report.interpolated_fallback_segments, 1);
        assert_eq!(
            outcome.report.fallback_reasons(),
            vec!["missing_decoder_word_timestamps"]
        );
        assert!(!outcome.report.word_aligned_safe);
    }

    #[test]
    fn dtw_projection_clamps_to_parent_and_preserves_punctuation_content() {
        let engine = vec![seg(1.0, 2.0, "hello ...")];
        let timings = vec![vec![
            WordTiming {
                text: "hello".to_owned(),
                start_sec: 0.5,
                end_sec: 1.4,
            },
            WordTiming {
                text: "...".to_owned(),
                start_sec: 2.0,
                end_sec: 2.5,
            },
        ]];
        let outcome = build_segments_dtw(&engine, &timings, WordTimestampMode::Word, false, None)
            .expect("end-of-audio clamping is a supported normalization");
        assert_eq!(
            outcome
                .segments
                .iter()
                .map(|segment| segment.text.as_str())
                .collect::<Vec<_>>(),
            vec!["hello", "..."]
        );
        assert_eq!(outcome.segments[0].start_sec, Some(1.0));
        assert_eq!(outcome.segments[1].end_sec, Some(2.0));
        assert_eq!(outcome.report.clamped_units, 2);
        assert!(outcome.report.word_aligned_safe);
    }

    #[test]
    fn dtw_projection_normalizes_sub_epsilon_overlap_but_rejects_material_overlap() {
        let engine = vec![seg(0.0, 1.0, "one two")];
        let harmless = vec![vec![
            WordTiming {
                text: "one".to_owned(),
                start_sec: 0.0,
                end_sec: 0.5,
            },
            WordTiming {
                text: "two".to_owned(),
                start_sec: 0.5 - CANONICAL_PROJECTION_EPSILON_SEC / 2.0,
                end_sec: 1.0,
            },
        ]];
        let outcome = build_segments_dtw(&engine, &harmless, WordTimestampMode::Word, false, None)
            .expect("floating-point adjacency noise must normalize");
        assert_eq!(outcome.segments[0].end_sec, outcome.segments[1].start_sec);

        let material = vec![vec![
            WordTiming {
                text: "one".to_owned(),
                start_sec: 0.0,
                end_sec: 0.5,
            },
            WordTiming {
                text: "two".to_owned(),
                start_sec: 0.5 - CANONICAL_PROJECTION_EPSILON_SEC * 2.0,
                end_sec: 1.0,
            },
        ]];
        let error = build_segments_dtw(&engine, &material, WordTimestampMode::Word, false, None)
            .expect_err("material overlap must fail closed");
        assert!(
            error.to_string().contains("FW-DTW-PROJECTION-WORD-OVERLAP"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn dtw_projection_rejects_non_finite_negative_reversed_and_reordered_words() {
        let engine = vec![seg(0.0, 2.0, "one two")];
        let cases = [
            (
                vec![WordTiming {
                    text: "one".to_owned(),
                    start_sec: f64::NAN,
                    end_sec: 1.0,
                }],
                "FW-DTW-PROJECTION-WORD-NONFINITE",
            ),
            (
                vec![WordTiming {
                    text: "one".to_owned(),
                    start_sec: 0.0,
                    end_sec: f64::INFINITY,
                }],
                "FW-DTW-PROJECTION-WORD-NONFINITE",
            ),
            (
                vec![WordTiming {
                    text: "one".to_owned(),
                    start_sec: -0.1,
                    end_sec: 0.5,
                }],
                "FW-DTW-PROJECTION-WORD-NEGATIVE",
            ),
            (
                vec![WordTiming {
                    text: "one".to_owned(),
                    start_sec: 1.0,
                    end_sec: 0.5,
                }],
                "FW-DTW-PROJECTION-WORD-REVERSED",
            ),
            (
                vec![
                    WordTiming {
                        text: "one".to_owned(),
                        start_sec: 1.0,
                        end_sec: 1.0,
                    },
                    WordTiming {
                        text: "two".to_owned(),
                        start_sec: 0.5,
                        end_sec: 0.5,
                    },
                ],
                "FW-DTW-PROJECTION-WORD-ORDER",
            ),
        ];
        for (timed, expected_code) in cases {
            let error = build_segments_dtw(&engine, &[timed], WordTimestampMode::Word, false, None)
                .expect_err("invalid raw word geometry must fail closed");
            assert!(
                error.to_string().contains(expected_code),
                "expected {expected_code}, got {error}"
            );
        }
    }

    #[test]
    fn dtw_projection_rejects_invalid_parent_and_extra_timing_vectors() {
        let paired = vec![seg(0.0, 1.0, "one")];
        let extra = vec![
            vec![WordTiming {
                text: "one".to_owned(),
                start_sec: 0.0,
                end_sec: 1.0,
            }],
            Vec::new(),
        ];
        let error = build_segments_dtw(&paired, &extra, WordTimestampMode::Word, false, None)
            .expect_err("extra timing vectors must not be silently ignored");
        assert!(
            error
                .to_string()
                .contains("FW-DTW-PROJECTION-EXTRA-SEGMENTS")
        );

        let unpaired = vec![TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: None,
            text: "one".to_owned(),
            speaker: None,
            confidence: None,
        }];
        let error = build_segments_dtw(
            &unpaired,
            &[Vec::new()],
            WordTimestampMode::Word,
            false,
            None,
        )
        .expect_err("unpaired parent timestamps must fail closed");
        assert!(error.to_string().contains("FW-DTW-PROJECTION-PARENT-PAIR"));

        let overlapping = vec![seg(0.0, 1.1, "one"), seg(1.0, 2.0, "two")];
        let error = build_segments_dtw(
            &overlapping,
            &[Vec::new(), Vec::new()],
            WordTimestampMode::Word,
            false,
            None,
        )
        .expect_err("material parent overlap must fail closed");
        assert!(
            error
                .to_string()
                .contains("FW-DTW-PROJECTION-PARENT-OVERLAP")
        );

        let invalid_parents = [
            (
                TranscriptionSegment {
                    start_sec: Some(f64::NAN),
                    end_sec: Some(1.0),
                    text: "one".to_owned(),
                    speaker: None,
                    confidence: None,
                },
                "FW-DTW-PROJECTION-PARENT-NONFINITE",
            ),
            (seg(-0.1, 1.0, "one"), "FW-DTW-PROJECTION-PARENT-NEGATIVE"),
            (seg(2.0, 1.0, "one"), "FW-DTW-PROJECTION-PARENT-DURATION"),
        ];
        for (parent, expected_code) in invalid_parents {
            let error = build_segments_dtw(
                &[parent],
                &[Vec::new()],
                WordTimestampMode::Word,
                false,
                None,
            )
            .expect_err("invalid parent geometry must fail closed");
            assert!(
                error.to_string().contains(expected_code),
                "expected {expected_code}, got {error}"
            );
        }
    }

    /// Whisper can emit `<|2.00|> text <|2.00|>`, and text past the end of the
    /// audio collapses onto it. Neither may abort the run or lose a word.
    #[test]
    fn zero_length_segments_keep_their_words_and_bounds_through_diarization() {
        let word = |text: &str, start_sec: f64, end_sec: f64| WordTiming {
            text: text.to_owned(),
            start_sec,
            end_sec,
        };
        let turn = |start_ms, end_ms, speaker: &str| crate::model::DiarizationTurn {
            start_ms,
            end_ms,
            speaker_ref: Some(speaker.to_owned()),
            speaker_confidence: Some(0.9),
            change_confidence: None,
            overlap_suspected: false,
            hard_hint_attributed: false,
        };
        // One zero-length segment between neighbours, one alone in its
        // window, and one at the very end of the audio.
        let windows = [
            (
                vec![
                    seg(0.0, 2.0, "alpha beta"),
                    seg(2.0, 2.0, "soft music"),
                    seg(2.0, 4.0, "gamma"),
                ],
                vec![
                    vec![word("alpha", 0.1, 0.9), word("beta", 0.9, 2.0)],
                    vec![word("soft", 2.0, 2.3), word("music", 2.3, 2.3)],
                    vec![word("gamma", 2.3, 4.0)],
                ],
            ),
            (
                vec![seg(4.0, 4.0, "click")],
                vec![vec![word("click", 4.0, 4.0)]],
            ),
            (
                vec![seg(4.0, 6.0, "delta"), seg(6.0, 6.0, "bye")],
                vec![vec![word("delta", 4.2, 6.0)], vec![word("bye", 6.0, 6.0)]],
            ),
        ];
        let parents: Vec<_> = windows.iter().flat_map(|(p, _)| p.clone()).collect();
        let timings: Vec<_> = windows.iter().flat_map(|(_, t)| t.clone()).collect();

        let mut diarized = native_request();
        diarized.diarize = true;
        let mut words_only = native_request();
        words_only.backend_params.word_timestamps = Some(WordTimestampParams {
            max_len: Some(1),
            ..WordTimestampParams::default()
        });
        let mut subtitles = native_request();
        subtitles.backend_params.word_timestamps = Some(WordTimestampParams {
            max_len: Some(12),
            ..WordTimestampParams::default()
        });
        for request in [&diarized, &words_only, &subtitles] {
            let batch = project_native_segments(request, &parents, Some(&timings), None).unwrap();
            assert_eq!(
                batch
                    .segments
                    .iter()
                    .map(|segment| segment.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" "),
                "alpha beta soft music gamma click delta bye"
            );
            crate::conformance::validate_segment_invariants(&batch.segments).unwrap();
            assert!(
                batch
                    .segments
                    .iter()
                    .all(|segment| segment.end_sec <= Some(6.0)),
                "no word may move past the end of the audio"
            );
            let report = batch.dtw_projection.as_ref().unwrap();
            assert!(
                report.word_aligned_safe,
                "one instant must not cost the whole run its word alignment"
            );
            assert_eq!(report.decoder_word_units, 8);

            let emitted = Mutex::new(Vec::new());
            let callback = |segment| emitted.lock().unwrap().push(segment);
            let mut stream = NativeStreamProjector::new(request, None, &callback, 0.0);
            for (segments, words) in &windows {
                stream.push_window(segments, Some(words)).unwrap();
            }
            stream.finish().unwrap();
            assert_eq!(emitted.into_inner().unwrap(), batch.segments);
        }

        let batch = project_native_segments(&diarized, &parents, Some(&timings), None).unwrap();
        let turns = [turn(0, 2_000, "A"), turn(2_000, 6_000, "B")];
        let projected =
            crate::diarization::project_diarization_onto_segments(&batch.segments, &turns, true)
                .unwrap();
        let regrouped = batch
            .word_unit_plan
            .unwrap()
            .regroup(&projected.segments)
            .unwrap();
        crate::conformance::validate_segment_invariants(&regrouped).unwrap();
        assert_eq!(
            regrouped
                .iter()
                .map(|segment| (
                    segment.start_sec,
                    segment.end_sec,
                    segment.text.as_str(),
                    segment.speaker.as_deref()
                ))
                .collect::<Vec<_>>(),
            vec![
                (Some(0.0), Some(2.0), "alpha beta", Some("A")),
                (Some(2.0), Some(2.0), "soft music", None),
                (Some(2.0), Some(4.0), "gamma", Some("B")),
                (Some(4.0), Some(4.0), "click", None),
                (Some(4.0), Some(6.0), "delta", Some("B")),
                (Some(6.0), Some(6.0), "bye", None),
            ]
        );
        // `fw review` projects these stored segments again without word units.
        let reviewed =
            crate::diarization::project_diarization_onto_segments(&regrouped, &turns, false)
                .unwrap();
        assert_eq!(reviewed.segments, regrouped);
    }

    #[test]
    fn zero_length_segment_without_word_timings_keeps_its_words() {
        let parents = [seg(0.0, 1.0, "one"), seg(1.0, 1.0, "two three")];
        let timings = [vec![WordTiming {
            text: "one".to_owned(),
            start_sec: 0.0,
            end_sec: 1.0,
        }]];
        let outcome = build_segments_dtw(&parents, &timings, WordTimestampMode::Word, false, None)
            .expect("a zero-length segment without decoder words is still valid");
        assert_eq!(
            outcome
                .segments
                .iter()
                .map(|segment| (segment.text.as_str(), segment.start_sec, segment.end_sec))
                .collect::<Vec<_>>(),
            vec![
                ("one", Some(0.0), Some(1.0)),
                ("two", Some(1.0), Some(1.0)),
                ("three", Some(1.0), Some(1.0)),
            ]
        );
        assert_eq!(outcome.report.interpolated_fallback_segments, 1);
        assert!(!outcome.report.word_aligned_safe);
    }

    #[test]
    fn dtw_projection_uses_conservative_segment_fallback_when_milliseconds_are_insufficient() {
        let engine = vec![seg(0.0, 0.001, "one two")];
        let timings = vec![vec![
            WordTiming {
                text: "one".to_owned(),
                start_sec: 0.0,
                end_sec: 0.001,
            },
            WordTiming {
                text: "two".to_owned(),
                start_sec: 0.001,
                end_sec: 0.001,
            },
        ]];
        let outcome = build_segments_dtw(&engine, &timings, WordTimestampMode::Word, false, None)
            .expect("unsupported word geometry must use the documented segment fallback");
        assert_eq!(outcome.segments.len(), 1);
        assert_eq!(outcome.segments[0].text, "one two");
        assert_eq!(
            outcome.canonical_units[0].provenance,
            ProjectionUnitProvenance::SegmentGeometryFallback
        );
        assert_eq!(outcome.report.interpolated_fallback_segments, 0);
        assert_eq!(outcome.report.segment_geometry_fallback_segments, 1);
        assert_eq!(outcome.report.clamped_units, 0);
        assert_eq!(
            outcome.report.fallback_reasons(),
            vec!["insufficient_parent_duration_for_millisecond_word_units"]
        );
        assert!(!outcome.report.word_aligned_safe);
    }

    #[test]
    fn dtw_projection_maxlen_and_no_timestamp_policies_preserve_canonical_proof() {
        let engine = vec![seg(0.0, 2.0, "alpha beta")];
        let timings = vec![vec![
            WordTiming {
                text: "alpha".to_owned(),
                start_sec: 0.0,
                end_sec: 1.0,
            },
            WordTiming {
                text: "beta".to_owned(),
                start_sec: 1.0,
                end_sec: 2.0,
            },
        ]];
        let grouped = build_segments_dtw(
            &engine,
            &timings,
            WordTimestampMode::MaxLen(20),
            false,
            None,
        )
        .expect("grouped canonical units");
        assert_eq!(grouped.segments.len(), 1);
        assert_eq!(grouped.segments[0].text, "alpha beta");
        assert_eq!(grouped.report.canonical_units, 2);
        assert_eq!(grouped.report.output_segments, 1);
        assert!(grouped.report.word_aligned_safe);

        let untimed = build_segments_dtw(&engine, &timings, WordTimestampMode::Word, true, None)
            .expect("no-timestamp output shaping");
        assert!(
            untimed
                .segments
                .iter()
                .all(|segment| segment.start_sec.is_none() && segment.end_sec.is_none())
        );
        assert_eq!(
            untimed.report.fallback_reasons(),
            vec!["timestamps_suppressed_by_request"]
        );
        assert!(!untimed.report.word_aligned_safe);
    }

    #[test]
    fn dtw_projection_is_deterministic_for_many_monotonic_quantized_timelines() {
        for word_count in 1..=64 {
            let parent_end = word_count as f64 * 0.01;
            let engine = vec![seg(0.0, parent_end, "synthetic timeline")];
            let timed = (0..word_count)
                .map(|index| {
                    let start = index as f64 * 0.01;
                    let end = if index % 3 == 0 { start } else { start + 0.007 };
                    WordTiming {
                        text: format!("w{index}"),
                        start_sec: start,
                        end_sec: end,
                    }
                })
                .collect::<Vec<_>>();
            let first = build_segments_dtw(
                &engine,
                std::slice::from_ref(&timed),
                WordTimestampMode::Word,
                false,
                None,
            )
            .expect("arbitrary monotonic finite timeline");
            let second = build_segments_dtw(
                &engine,
                std::slice::from_ref(&timed),
                WordTimestampMode::Word,
                false,
                None,
            )
            .expect("deterministic replay");
            assert_eq!(first.canonical_units, second.canonical_units);
            assert_eq!(first.report, second.report);
            assert_eq!(
                serde_json::to_value(&first.segments).expect("serialize first projection"),
                serde_json::to_value(&second.segments).expect("serialize second projection")
            );
            assert_eq!(first.segments.len(), word_count);
            assert!(
                first
                    .segments
                    .iter()
                    .all(|segment| segment.end_sec > segment.start_sec)
            );
            assert!(
                first
                    .segments
                    .windows(2)
                    .all(|pair| pair[0].end_sec <= pair[1].start_sec)
            );
        }
    }

    #[test]
    fn dtw_projection_honors_cancellation_before_normalization() {
        let engine = vec![seg(0.0, 1.0, "one")];
        let timings = vec![vec![WordTiming {
            text: "one".to_owned(),
            start_sec: 0.0,
            end_sec: 1.0,
        }]];
        let cancellation = CancellationToken::with_deadline_from_now(Duration::from_millis(0));
        std::thread::sleep(Duration::from_millis(5));
        let error = build_segments_dtw(
            &engine,
            &timings,
            WordTimestampMode::Word,
            false,
            Some(&cancellation),
        )
        .expect_err("expired projection token must fail before normalization");
        assert!(matches!(error, FwError::Cancelled(_)));
    }

    // ── Gated end-to-end against the real tiny.en model + jfk.wav ─────────

    /// The exact reference transcript from
    /// `tests/fixtures/native/jfk_tiny_reference.json` (joined, trimmed).
    const JFK_REFERENCE: &str = "And so my fellow Americans ask not what your country can do for \
        you ask what you can do for your country.";

    fn tiny_en_available() -> bool {
        native_engine::find_model_file("tiny.en").is_some()
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_through_engine_trait() {
        if !tiny_en_available() {
            eprintln!("SKIP gated_e2e_jfk: tiny.en model missing");
            return;
        }
        let wav = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/native/jfk.wav");
        let mut req = native_request();
        req.model = Some("tiny.en".to_owned());
        req.language = None;

        let engine = super::super::WhisperCppNativeEngine;
        let result = crate::backend::Engine::run(
            &engine,
            &req,
            Path::new(wav),
            Path::new("."),
            Duration::from_secs(120),
            None,
        )
        .expect("e2e run");

        assert_eq!(result.transcript.trim(), JFK_REFERENCE);
        assert_eq!(
            result.raw_output["schema_version"].as_str(),
            Some(SCHEMA_VERSION)
        );
        assert_eq!(
            result.raw_output["implementation"].as_str(),
            Some("real-inference")
        );
        assert_eq!(result.raw_output["silence"].as_bool(), Some(false));
        assert!(
            result.raw_output["windows"]
                .as_array()
                .is_some_and(|w| !w.is_empty()),
            "windows stats populated"
        );
        assert!(result.segments.len() >= 2, "expected >= 2 segments");
    }

    #[test]
    fn gated_e2e_streaming_delivers_all_segments_once() {
        if !tiny_en_available() {
            eprintln!("SKIP gated_e2e_streaming: tiny.en model missing");
            return;
        }
        let wav = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/native/jfk.wav");
        let mut req = native_request();
        req.model = Some("tiny.en".to_owned());
        req.language = None;

        let emitted = Mutex::new(Vec::new());
        let result = run_streaming(
            &req,
            Path::new(wav),
            Path::new("."),
            Duration::from_secs(120),
            None,
            &|s| emitted.lock().expect("lock").push(s),
        )
        .expect("streaming e2e");

        let emitted = emitted.lock().expect("lock");
        assert_eq!(emitted.len(), result.segments.len());
        assert_eq!(
            serde_json::to_value(&*emitted).unwrap(),
            serde_json::to_value(&result.segments).unwrap()
        );
        assert_eq!(
            result.raw_output["streaming_emitted_segments"].as_u64(),
            Some(result.segments.len() as u64)
        );
    }
}
