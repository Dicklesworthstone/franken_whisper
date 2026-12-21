//! Shared incremental-transcript emission decisions.
//!
//! The CLI live driver and native Apple boundary both decode with the same
//! engine.  This module keeps the consequential part of that contract shared
//! too: an AlignAtt step may expose a mutable tail, but only an attention-safe
//! prefix becomes append-only committed text.  Platform hosts own capture and
//! session clocks; they do not reimplement this policy.

use crate::native_engine::decode::DecodeOutput;

/// Granularity of attention-gated live commits. Segment grain remains the
/// default; word grain additionally requires DTW timings and BPE text taps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlignAttGrain {
    #[default]
    Segment,
    Word,
}

impl AlignAttGrain {
    /// Apply this grain's live emission policy to the uncommitted audio slice.
    #[must_use]
    pub fn step(
        self,
        out: &DecodeOutput,
        slice_sec: f64,
        holdback_frames: u32,
    ) -> LivePolicyDecision {
        match self {
            Self::Segment => alignatt_step(out, slice_sec, holdback_frames),
            Self::Word => alignatt_word_step(out, slice_sec, holdback_frames),
        }
    }
}

/// One incremental decode's durable prefix and mutable tail.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct LivePolicyDecision {
    pub commit_text: String,
    pub commit_through_sec: Option<f64>,
    pub partial_tail: Option<String>,
    /// Policy work counter: BPE text taps for word-grain step commits;
    /// word count for word-grain LocalAgreement, or segment count for
    /// segment grain, its fallback, and finalization. `CommittedWords`
    /// replaces it with the number of words (or characters) it releases.
    pub commit_tokens: u64,
    pub commit_confidence: Option<f64>,
    pub holdback: bool,
    /// Exact source whitespace between this committed prefix and its held
    /// continuation. Some("") proves adjacency. Hosts retain this separator
    /// for the next nonempty commit from the same utterance, including its
    /// endpoint. None selects the ordinary segment separator.
    pub continuation_separator: Option<String>,
}

/// Commit the first `committable` segments; the rest is the mutable tail.
pub(crate) fn decision(out: &DecodeOutput, committable: usize) -> LivePolicyDecision {
    let mut result = LivePolicyDecision::default();
    let count = committable.min(out.segments.len());
    let fresh = &out.segments[..count];
    if !fresh.is_empty() {
        result.commit_text = fresh
            .iter()
            .map(|segment| segment.text.trim())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        let confidences: Vec<f64> = fresh
            .iter()
            .filter_map(|segment| segment.confidence)
            .collect();
        result.commit_confidence = if confidences.is_empty() {
            None
        } else {
            Some(confidences.iter().sum::<f64>() / confidences.len() as f64)
        };
        result.commit_through_sec = fresh
            .iter()
            .filter_map(|segment| segment.end_sec)
            .next_back();
        // Preserve the published v1 segment-grain accounting used by
        // `fw robot listen`. Token/word-grain commits are a separate contract.
        result.commit_tokens = fresh.len() as u64;
    }

    let tail = out.segments[count..]
        .iter()
        .map(|segment| segment.text.trim())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    result.partial_tail = (!tail.is_empty()).then_some(tail);
    result
}

fn holdback_limit_sec(slice_sec: f64, holdback_frames: u32) -> f64 {
    let slice_frames = (slice_sec.max(0.0) * 50.0) as u32;
    f64::from(slice_frames.saturating_sub(holdback_frames.max(1))) * 0.02
}

/// Traverse only the contiguous prefix for which the decoder accepted each
/// token and recorded a safe attention focus. A later window cannot fill a
/// missing tap in an earlier one.
fn visit_safe_attention(
    out: &DecodeOutput,
    limit_sec: f64,
    mut visit: impl FnMut(&crate::native_engine::decode::TokenAttn),
) -> Option<f64> {
    let mut safe_sec: Option<f64> = None;
    for window in &out.windows {
        if !window.window_offset_sec.is_finite() || window.window_offset_sec < 0.0 {
            break;
        }
        for (index, tap) in window.token_attn.iter().take(window.tokens).enumerate() {
            let focus_sec = window.window_offset_sec + f64::from(tap.attn_frame) * 0.02;
            if tap.token_index as usize != index || focus_sec > limit_sec {
                return safe_sec;
            }
            safe_sec = Some(safe_sec.map_or(focus_sec, |prev| prev.max(focus_sec)));
            visit(tap);
        }
        if window.token_attn.len() < window.tokens {
            break;
        }
    }
    safe_sec
}

/// Apply the production AlignAtt live-step contract to one uncommitted audio
/// slice. The final decoded segment is always mutable while audio continues.
///
/// The final-segment guard is intentional even when its attention appears
/// safe. A truncated campaign slice once decoded a confident sentence close
/// while the real audio continued; committing that close made the append-only
/// stream irreparable. A segment becomes durable only after the decoder has
/// started another segment behind it. Low-confidence/no-speech slices likewise
/// expose their text only as a mutable tail. A decode that omitted any audio
/// also stays provisional: advancing past the hole would make recovery
/// impossible for the next decode over the retained input.
#[must_use]
pub fn alignatt_step(
    out: &DecodeOutput,
    slice_sec: f64,
    holdback_frames: u32,
) -> LivePolicyDecision {
    if !out.dropped_windows.is_empty() {
        let mut held = decision(out, 0);
        held.holdback = true;
        return held;
    }
    let no_speech = out
        .windows
        .iter()
        .map(|window| window.no_speech_prob)
        .fold(0.0_f64, f64::max);
    let avg_logprob = out
        .windows
        .iter()
        .map(|window| window.avg_logprob)
        .fold(0.0_f64, f64::min);
    if no_speech > 0.6 || avg_logprob < -1.0 {
        let mut held = decision(out, 0);
        held.holdback = true;
        return held;
    }

    // The times around a repeated phrase cannot be trusted to cut the audio.
    if repeat_start(&finalize(out).commit_text, out.language.as_deref()).is_some() {
        return decision(out, 0);
    }
    let Some(safe) =
        visit_safe_attention(out, holdback_limit_sec(slice_sec, holdback_frames), |_| {})
    else {
        return decision(out, 0);
    };
    let committable = out
        .segments
        .iter()
        .take(out.segments.len().saturating_sub(1))
        .take_while(|segment| segment.end_sec.is_some_and(|end| end <= safe))
        .count();
    // An emitted prefix must advance the audio origin. A zero-duration
    // leading segment can go with a later safe segment or the final flush.
    match out.segments[..committable].last().and_then(|s| s.end_sec) {
        Some(end) if end > 0.0 => decision(out, committable),
        _ => decision(out, 0),
    }
}

struct AlignedWord<'a> {
    text: &'a str,
    text_end: usize,
    end_sec: f64,
    confidence: Option<f64>,
}

/// Bind every DTW word to an exact UTF-8 span of the emitted transcript.
/// Timings alone are insufficient authority to cut audio: stale/misaligned
/// word lists must not silently discard or duplicate transcript bytes.
fn aligned_words(out: &DecodeOutput) -> Option<(String, Vec<AlignedWord<'_>>)> {
    let timings = out.word_timings.as_ref()?;
    if timings.len() != out.segments.len() {
        return None;
    }
    let mut text = String::new();
    let mut words = Vec::new();
    let mut previous_end = 0.0_f64;
    let unicode_units = crate::native_engine::dtw::uses_unicode_word_units(out.language.as_deref());
    for (segment, timed) in out.segments.iter().zip(timings) {
        let source = segment.text.trim();
        if source.is_empty() {
            if !timed.is_empty() {
                return None;
            }
            continue;
        }
        let start_sec = segment.start_sec?;
        let end_sec = segment.end_sec?;
        if timed.is_empty()
            || !start_sec.is_finite()
            || !end_sec.is_finite()
            || start_sec < 0.0
            || end_sec < start_sec
        {
            return None;
        }
        if !text.is_empty() {
            text.push(' ');
        }
        let segment_start = text.len();
        text.push_str(source);
        let mut remaining = source;
        for (index, word) in timed.iter().enumerate() {
            let trimmed = remaining.trim_start();
            if word.text.is_empty()
                || word.text.trim() != word.text
                || (!unicode_units && index > 0 && trimmed.len() == remaining.len())
                || !word.start_sec.is_finite()
                || !word.end_sec.is_finite()
                || word.start_sec < start_sec
                || word.end_sec < word.start_sec
                || word.end_sec > end_sec
                || word.start_sec < previous_end
            {
                return None;
            }
            let suffix = trimmed.strip_prefix(word.text.as_str())?;
            if !unicode_units && suffix.chars().next().is_some_and(|ch| !ch.is_whitespace()) {
                return None;
            }
            words.push(AlignedWord {
                text: &word.text,
                text_end: segment_start + source.len() - suffix.len(),
                end_sec: word.end_sec,
                confidence: segment.confidence,
            });
            previous_end = word.end_sec;
            remaining = suffix;
        }
        if !remaining.trim().is_empty() {
            return None;
        }
    }
    Some((text, words))
}

/// Where a step's text starts to repeat itself: the byte offset after the first
/// of two copies of a phrase that stand back to back.
///
/// On the shortened encoder window of a step Whisper can write a phrase twice.
/// The next decode is often clean, but a commit is final, so the second copy has
/// to wait for it, or for the decode that closes the utterance. People repeat one
/// or two words all the time; three or more in a row are worth the delay, also
/// while the second copy is still incomplete. It can go on in other words: six
/// that agree are enough.
fn repeat_start(text: &str, language: Option<&str>) -> Option<usize> {
    const SHORTEST: usize = 3;
    const CONVINCING: usize = 6;
    let units = comparable_units(text, language);
    (SHORTEST..=units.len().saturating_sub(SHORTEST))
        .find(|&second| {
            (SHORTEST..=second).any(|phrase| {
                units[second - phrase..second]
                    .iter()
                    .zip(&units[second..])
                    .take(CONVINCING)
                    .all(|(first, copy)| first.0 == copy.0)
            })
        })
        .map(|second| units[second - 1].1)
}

/// How many leading words a step may commit: all but the last, and none from
/// [`repeat_start`] on.
fn settled_words(text: &str, words: &[AlignedWord<'_>], language: Option<&str>) -> usize {
    let limit = repeat_start(text, language).unwrap_or(text.len());
    words
        .iter()
        .take_while(|word| word.text_end <= limit)
        .count()
        .min(words.len().saturating_sub(1))
}

/// Text is copied only while every preceding accepted token has a safe tap.
/// A gap, missing final forward, or first unsafe token ends this prefix;
/// later attention peaks must never make text beyond that hole committable.
fn attended_text_prefix(out: &DecodeOutput, limit_sec: f64) -> (Vec<u8>, Vec<usize>) {
    let mut bytes = Vec::new();
    let mut token_starts = Vec::new();
    let _ = visit_safe_attention(out, limit_sec, |tap| {
        // A window starts a new segment, as do timestamp/special tokens.
        // The canonical transcript separates segments with a space.
        if (tap.token_index == 0 || tap.text_bytes.is_empty())
            && !bytes.is_empty()
            && bytes.last() != Some(&b' ')
        {
            bytes.push(b' ');
        }
        if !tap.text_bytes.is_empty() {
            token_starts.push(bytes.len());
            bytes.extend_from_slice(&tap.text_bytes);
        }
    });
    (bytes, token_starts)
}

/// Opt-in word-grain AlignAtt over the same uncommitted audio slice.
///
/// DTW supplies the audio cut boundary; attention argmaxes are only admission
/// evidence, never guessed word ends. Every BPE token in the committed prefix
/// must have a safe attention tap, and its joined bytes must match the emitted
/// words exactly. The last word remains mutable even when its attention is
/// safe, so an unfinished word or sentence close cannot become irreversible.
/// Missing/malformed word metadata falls back to the segment-grain contract.
///
/// Callers request `word_timestamps`, `record_token_attn`, and
/// `record_token_attn_text` together. The DTW recording pass adds compute;
/// exposing earlier word boundaries is not a measured latency guarantee.
#[must_use]
pub fn alignatt_word_step(
    out: &DecodeOutput,
    slice_sec: f64,
    holdback_frames: u32,
) -> LivePolicyDecision {
    let fallback = alignatt_step(out, slice_sec, holdback_frames);
    if fallback.holdback || !slice_sec.is_finite() || slice_sec <= 0.0 {
        return fallback;
    }
    let Some((text, words)) = aligned_words(out) else {
        return fallback;
    };
    if !out.windows.iter().any(|window| {
        window
            .token_attn
            .iter()
            .any(|tap| !tap.text_bytes.is_empty())
    }) {
        return fallback;
    }
    let limit_sec = holdback_limit_sec(slice_sec, holdback_frames);
    let (safe_bytes, token_starts) = attended_text_prefix(out, limit_sec);
    // A tap can end halfway through UTF-8. Retain only the valid byte prefix;
    // never fabricate replacement characters or split an emitted word.
    let valid_len =
        std::str::from_utf8(&safe_bytes).map_or_else(|error| error.valid_up_to(), str::len);
    let safe_text = std::str::from_utf8(&safe_bytes[..valid_len]).unwrap_or_default();
    let unicode_units = crate::native_engine::dtw::uses_unicode_word_units(out.language.as_deref());
    let mut remaining = safe_text;
    let mut count = 0usize;
    let mut consumed_bytes = 0usize;
    for word in &words[..settled_words(&text, &words, out.language.as_deref())] {
        let Some(suffix) = remaining.trim_start().strip_prefix(word.text) else {
            break;
        };
        // `language` can name Chinese source audio translated into English.
        // A space in the current transcript still marks a complete word boundary.
        let source_has_separator = text[word.text_end..]
            .chars()
            .next()
            .is_some_and(char::is_whitespace);
        if ((!unicode_units || source_has_separator)
            && suffix.chars().next().is_some_and(|ch| !ch.is_whitespace()))
            || word.end_sec > limit_sec
        {
            break;
        }
        count += 1;
        consumed_bytes = safe_text.len() - suffix.len();
        remaining = suffix;
    }
    let token_count = token_starts
        .iter()
        .take_while(|&&start| start < consumed_bytes)
        .count();
    word_prefix_decision(out, &text, &words[..count], token_count)
}

/// Agree lexical text independently of the decoder's segment breaks, then
/// cut only at a complete current segment's timestamp. This is the
/// model-agnostic LocalAgreement path: neither DTW nor an attention tap is
/// required. A common prefix that ends inside a current segment stays mutable
/// because text agreement alone cannot authorize an earlier audio cut.
///
/// Whitespace separates words for comparison, while emitted text retains the
/// current segments' exact internal bytes. Without word timing evidence an
/// unspaced token likewise stays whole; never infer word boundaries or timing
/// from character counts. `keep_last_segment_mutable` preserves the stricter
/// fallback contract of the optional word-grain policy.
pub(crate) fn local_agreement_segment_step(
    previous: &[String],
    out: &DecodeOutput,
    slice_sec: f64,
    keep_last_segment_mutable: bool,
) -> LivePolicyDecision {
    if !slice_sec.is_finite()
        || slice_sec <= 0.0
        || repeat_start(&finalize(out).commit_text, out.language.as_deref()).is_some()
    {
        return decision(out, 0);
    }

    // Check the whole timeline, including the disagreeing tail: committing
    // a segment whose end overlaps that tail would discard uncommitted audio.
    let mut previous_end = 0.0;
    for segment in out.segments.iter().filter(|s| !s.text.trim().is_empty()) {
        let (Some(start), Some(end)) = (segment.start_sec, segment.end_sec) else {
            return decision(out, 0);
        };
        if !start.is_finite() || !end.is_finite() || start < previous_end || end < start {
            return decision(out, 0);
        }
        previous_end = end;
    }

    let limit = if keep_last_segment_mutable {
        out.segments.len().saturating_sub(1)
    } else {
        out.segments.len()
    };
    let mut previous_words = previous
        .iter()
        .flat_map(|segment| segment.split_whitespace());
    let mut committable = 0;
    for (index, segment) in out.segments.iter().take(limit).enumerate() {
        if segment.text.trim().is_empty() {
            continue;
        }
        // A padded/rounded tail may extend beyond the actual input. It stays
        // provisional without withholding an earlier safe agreed segment.
        if segment.end_sec.is_some_and(|end| end > slice_sec) {
            break;
        }
        if !segment
            .text
            .split_whitespace()
            .all(|word| previous_words.next() == Some(word))
        {
            break;
        }
        // Zero-duration prefix text can accompany a later advancing segment,
        // but it cannot become an irreversible delta on its own.
        if segment.end_sec.is_some_and(|end| end > 0.0) {
            committable = index + 1;
        }
    }
    decision(out, committable)
}

/// Compare successive hypotheses across segment boundaries. The current
/// hypothesis owns the audio cut. Without valid DTW word boundaries the
/// caller can still agree lexical text at complete current segment cuts.
pub fn local_agreement_word_step(
    previous: &[String],
    out: &DecodeOutput,
    slice_sec: f64,
) -> Option<LivePolicyDecision> {
    let (text, words) = aligned_words(out)?;
    let unicode_units = crate::native_engine::dtw::uses_unicode_word_units(out.language.as_deref());
    let previous_text = previous
        .iter()
        .map(|segment| segment.trim())
        .filter(|segment| !segment.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let mut remaining = previous_text.as_str();
    let mut agreed = 0;
    for word in &words[..settled_words(&text, &words, out.language.as_deref())] {
        let Some(suffix) = remaining.trim_start().strip_prefix(word.text) else {
            break;
        };
        let source_has_separator = text[word.text_end..]
            .chars()
            .next()
            .is_some_and(char::is_whitespace);
        if ((!unicode_units || source_has_separator)
            && suffix.chars().next().is_some_and(|ch| !ch.is_whitespace()))
            || word.end_sec >= slice_sec
        {
            break;
        }
        agreed += 1;
        remaining = suffix;
    }
    Some(word_prefix_decision(out, &text, &words[..agreed], agreed))
}

fn word_prefix_decision(
    out: &DecodeOutput,
    text: &str,
    agreed: &[AlignedWord<'_>],
    units: usize,
) -> LivePolicyDecision {
    let Some(last) = agreed.last() else {
        return decision(out, 0);
    };
    if last.end_sec <= 0.0 {
        return decision(out, 0); // A commit must advance the next audio origin.
    }
    let confidences: Vec<f64> = agreed.iter().filter_map(|word| word.confidence).collect();
    let continuation = &text[last.text_end..];
    let tail = continuation.trim_start();
    LivePolicyDecision {
        commit_text: text[..last.text_end].to_owned(),
        commit_through_sec: Some(last.end_sec),
        partial_tail: (!tail.is_empty()).then(|| tail.to_owned()),
        commit_tokens: units as u64,
        commit_confidence: (!confidences.is_empty())
            .then(|| confidences.iter().sum::<f64>() / confidences.len() as f64),
        holdback: false,
        continuation_separator: (!tail.is_empty())
            .then(|| continuation[..continuation.len() - tail.len()].to_owned()),
    }
}

/// Audio has closed: commit every decoded segment and clear the mutable tail.
#[must_use]
pub fn finalize(out: &DecodeOutput) -> LivePolicyDecision {
    decision(out, out.segments.len())
}

/// What an open utterance has committed so far, for a host that decodes that
/// utterance from its start at every step.
///
/// Word commits cannot cut the audio they came from: the next decode would
/// hear a fraction of a second with nothing before it, and Whisper fills such
/// clips with invented words (bd-ncwi). Each decode is lined up with the
/// committed words instead, and only what follows them is released.
///
/// The Apple host keeps this between its C calls as opaque JSON.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommittedWords {
    /// The committed stretch as the latest committing decode spelled it.
    units: Vec<String>,
    /// Where that stretch ends, relative to the utterance start.
    through_sec: f64,
}

impl CommittedWords {
    /// Reduce a decision about the whole utterance to what is new in it.
    /// `decision` must come from `out`, with its commit a prefix of the text.
    #[must_use]
    pub fn release(
        &mut self,
        out: &DecodeOutput,
        mut decision: LivePolicyDecision,
    ) -> LivePolicyDecision {
        let mut text = String::new();
        let mut segments = Vec::new();
        for segment in &out.segments {
            let source = segment.text.trim();
            if !source.is_empty() {
                if !text.is_empty() {
                    text.push(' ');
                }
                let start = text.len();
                text.push_str(source);
                segments.push((start..text.len(), segment.confidence));
            }
        }
        let units = comparable_units(&text, out.language.as_deref());
        let words = aligned_words(out).map(|(_, words)| words);
        let restated = self.restated(&units, words.as_deref());
        let offset = |count: usize| count.checked_sub(1).map_or(0, |last| units[last].1);
        let committed_bytes = decision.commit_text.len();
        let released = restated
            + units[restated..]
                .iter()
                .take_while(|(_, end)| *end <= committed_bytes)
                .count();
        let start = offset(restated);
        // Punctuation that stands alone goes with the word after it, or with
        // the end of the utterance.
        let end = if committed_bytes == text.len() && released > restated {
            text.len()
        } else {
            offset(released)
        };
        let remaining = &text[end..];
        let tail = remaining.trim();
        decision.partial_tail = (!tail.is_empty()).then(|| tail.to_owned());
        decision.commit_text = text[start..end].trim().to_owned();
        decision.commit_tokens = (released - restated) as u64;
        if released == restated {
            decision.commit_through_sec = None;
            decision.commit_confidence = None;
            decision.continuation_separator = None;
            return decision;
        }
        let spoken_sec = words
            .as_deref()
            .and_then(|words| word_end_sec(words, end))
            .or(decision.commit_through_sec)
            .unwrap_or_default();
        self.through_sec = self.through_sec.max(spoken_sec);
        decision.commit_through_sec = Some(self.through_sec);
        if decision.continuation_separator.is_some() {
            decision.continuation_separator = (!tail.is_empty())
                .then(|| remaining[..remaining.len() - remaining.trim_start().len()].to_owned());
        }
        let confidences: Vec<f64> = segments
            .iter()
            .filter(|(span, _)| span.end > start && span.start < end)
            .filter_map(|(_, confidence)| *confidence)
            .collect();
        decision.commit_confidence = (!confidences.is_empty())
            .then(|| confidences.iter().sum::<f64>() / confidences.len() as f64);
        self.units = units
            .into_iter()
            .take(released)
            .map(|(unit, _)| unit)
            .collect();
        decision
    }

    /// How many leading units of a decode restate the committed ones: the
    /// prefix with the fewest word edits between the two. When several tie,
    /// take the one that ends nearest in time to the last commit, or without
    /// word times the one nearest in length.
    fn restated(&self, units: &[(String, usize)], words: Option<&[AlignedWord<'_>]>) -> usize {
        let mut edits: Vec<usize> = (0..=units.len()).collect();
        for committed in &self.units {
            let mut diagonal = edits[0];
            edits[0] += 1;
            for (index, (unit, _)) in units.iter().enumerate() {
                let substituted = diagonal + usize::from(unit != committed);
                diagonal = edits[index + 1];
                edits[index + 1] = substituted.min(diagonal + 1).min(edits[index] + 1);
            }
        }
        let distance = |count: usize| match words {
            Some(words) => {
                let end = count.checked_sub(1).map_or(0, |last| units[last].1);
                (word_end_sec(words, end).unwrap_or_default() - self.through_sec).abs()
            }
            None => count.abs_diff(self.units.len()) as f64,
        };
        (0..edits.len())
            .min_by(|&a, &b| {
                edits[a]
                    .cmp(&edits[b])
                    .then_with(|| distance(a).total_cmp(&distance(b)))
            })
            .unwrap_or_default()
    }
}

/// When the last word that ends within the first `end` bytes was spoken.
fn word_end_sec(words: &[AlignedWord<'_>], end: usize) -> Option<f64> {
    words
        .iter()
        .take_while(|word| word.text_end <= end)
        .last()
        .map(|word| word.end_sec)
}

/// The words of `text`, or its characters in a script written without spaces,
/// each with the byte offset where it ends. Case and punctuation are left out
/// because they change between decodes of the same speech; punctuation that
/// touches a unit's end is inside its offset.
fn comparable_units(text: &str, language: Option<&str>) -> Vec<(String, usize)> {
    let unspaced = crate::native_engine::dtw::uses_unicode_word_units(language);
    let mut units: Vec<(String, usize)> = Vec::new();
    // Whether the last unit still touches the current character.
    let mut open = false;
    for (index, ch) in text.char_indices() {
        let end = index + ch.len_utf8();
        if ch.is_whitespace() {
            open = false;
        } else if let Some((unit, unit_end)) = units.last_mut()
            && open
            && !(unspaced && ch.is_alphanumeric())
        {
            if ch.is_alphanumeric() {
                unit.extend(ch.to_lowercase());
            }
            *unit_end = end;
        } else if ch.is_alphanumeric() {
            units.push((ch.to_lowercase().collect(), end));
            open = true;
        }
    }
    units
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::TranscriptionSegment;
    use crate::native_engine::decode::{DecodeWorkStats, TokenAttn, WindowStats};

    fn output(segments: &[(f64, f64, &str)], windows: &[(f64, &[u32])]) -> DecodeOutput {
        DecodeOutput {
            segments: segments
                .iter()
                .map(|&(start, end, text)| TranscriptionSegment {
                    start_sec: Some(start),
                    end_sec: Some(end),
                    text: text.to_owned(),
                    speaker: None,
                    confidence: Some(0.9),
                })
                .collect(),
            language: Some("en".to_owned()),
            windows: windows
                .iter()
                .map(|&(offset, frames)| WindowStats {
                    avg_logprob: -0.1,
                    no_speech_prob: 0.01,
                    tokens: frames.len(),
                    window_offset_sec: offset,
                    token_attn: frames
                        .iter()
                        .enumerate()
                        .map(|(index, &frame)| TokenAttn {
                            token_index: index as u32,
                            attn_frame: frame,
                            text_bytes: Vec::new(),
                        })
                        .collect(),
                })
                .collect(),
            dropped_windows: Vec::new(),
            speaker_turns_ms: Vec::new(),
            work: DecodeWorkStats::default(),
            word_timings: None,
        }
    }

    #[test]
    fn long_utterance_commits_safe_segments_in_later_decoder_windows() {
        let out = output(
            &[
                (0.0, 20.0, "first window"),
                (30.0, 35.0, "second window"),
                (35.0, 39.0, "mutable tail"),
            ],
            &[(0.0, &[100, 1200]), (30.0, &[50, 300])],
        );

        let step = alignatt_step(&out, 40.0, 10);
        assert_eq!(step.commit_text, "first window second window");
        assert_eq!(step.commit_through_sec, Some(35.0));
        assert_eq!(step.commit_tokens, 2);
        assert_eq!(step.partial_tail.as_deref(), Some("mutable tail"));
    }

    #[test]
    fn segment_and_word_fallback_require_contiguous_accepted_attention() {
        let segments = &[
            (0.0, 0.5, "first"),
            (0.5, 1.5, "second"),
            (1.5, 2.0, "tail"),
        ];
        let mut discarded = output(segments, &[(0.0, &[30, 80])]);
        discarded.windows[0].tokens = 1;
        let mut skipped = output(segments, &[(0.0, &[30, 80])]);
        skipped.windows[0].token_attn[1].token_index = 2;
        let mut missing = output(segments, &[(0.0, &[30]), (1.0, &[30])]);
        missing.windows[0].tokens = 2;

        for out in [discarded, skipped, missing] {
            for grain in [AlignAttGrain::Segment, AlignAttGrain::Word] {
                let step = grain.step(&out, 2.0, 10);
                assert_eq!(step.commit_text, "first");
                assert_eq!(step.commit_through_sec, Some(0.5));
                assert_eq!(step.partial_tail.as_deref(), Some("second tail"));
            }
        }
    }

    #[test]
    fn zero_duration_prefix_needs_attention_and_an_advancing_audio_cut() {
        let segments = &[
            (0.0, 0.0, "first"),
            (0.0, 0.5, "second"),
            (0.5, 1.0, "tail"),
        ];
        for grain in [AlignAttGrain::Segment, AlignAttGrain::Word] {
            for frames in [&[][..], &[0][..], &[50][..]] {
                let out = output(segments, &[(0.0, frames)]);
                let step = grain.step(&out, 1.0, 10);
                assert!(step.commit_text.is_empty());
                assert_eq!(step.commit_through_sec, None);
                assert_eq!(step.partial_tail.as_deref(), Some("first second tail"));
            }
            let out = output(segments, &[(0.0, &[30])]);
            assert_eq!(grain.step(&out, 1.0, 10).commit_text, "first second");
        }
    }

    #[test]
    fn later_window_stops_at_the_first_focus_in_the_live_holdback_zone() {
        let out = output(
            &[
                (0.0, 20.0, "first"),
                (30.0, 33.0, "safe"),
                (33.0, 35.0, "unsafe"),
                (35.0, 39.0, "tail"),
            ],
            // At 40 s with 200 ms holdback, frame 495 of the second window
            // focuses at 39.9 s and stops the prefix. The later 36 s tap
            // must not make the preceding unsafe text durable.
            &[(0.0, &[1400]), (30.0, &[200, 495, 300])],
        );

        let step = alignatt_step(&out, 40.0, 10);
        assert_eq!(step.commit_text, "first safe");
        assert_eq!(step.commit_through_sec, Some(33.0));
        assert_eq!(step.partial_tail.as_deref(), Some("unsafe tail"));
    }

    #[test]
    fn overlapping_decoder_windows_do_not_move_the_safe_prefix_backwards() {
        let out = output(
            &[
                (0.0, 28.0, "complete"),
                (28.0, 29.0, "still safe"),
                (29.0, 31.0, "tail"),
            ],
            &[(0.0, &[1450]), (28.0, &[10])],
        );

        let step = alignatt_step(&out, 32.0, 10);
        assert_eq!(step.commit_text, "complete still safe");
        assert_eq!(step.commit_through_sec, Some(29.0));
        assert_eq!(step.partial_tail.as_deref(), Some("tail"));
    }

    #[test]
    fn later_window_keeps_final_segment_mutable_until_audio_closes() {
        let out = output(
            &[(0.0, 20.0, "stable"), (30.0, 34.0, "sentence close")],
            &[(0.0, &[1200]), (30.0, &[300])],
        );

        let step = alignatt_step(&out, 40.0, 10);
        assert_eq!(step.commit_text, "stable");
        assert_eq!(step.partial_tail.as_deref(), Some("sentence close"));

        let closed = finalize(&out);
        assert_eq!(closed.commit_text, "stable sentence close");
        assert!(closed.partial_tail.is_none());
    }

    fn word_output(text: &str, words: &[(f64, f64, &str)], taps: &[(&[u8], u32)]) -> DecodeOutput {
        let frames: Vec<u32> = taps.iter().map(|(_, frame)| *frame).collect();
        let end = words.last().map_or(0.0, |word| word.1);
        let mut out = output(&[(0.0, end, text)], &[(0.0, &frames)]);
        for (tap, (bytes, _)) in out.windows[0].token_attn.iter_mut().zip(taps) {
            tap.text_bytes = bytes.to_vec();
        }
        out.word_timings = Some(vec![
            words
                .iter()
                .map(
                    |&(start_sec, end_sec, text)| crate::native_engine::dtw::WordTiming {
                        text: text.to_owned(),
                        start_sec,
                        end_sec,
                    },
                )
                .collect(),
        ]);
        out
    }

    #[test]
    fn word_grain_commits_inside_a_segment_at_dtw_boundaries() {
        let out = word_output(
            "alpha beta gamma",
            &[(0.0, 1.0, "alpha"), (1.0, 2.0, "beta"), (2.0, 3.0, "gamma")],
            &[(b" alpha", 10), (b" beta", 35), (b" gamma", 60)],
        );
        assert!(alignatt_step(&out, 3.0, 10).commit_text.is_empty());
        let step = alignatt_word_step(&out, 3.0, 10);
        assert_eq!(step.commit_text, "alpha beta");
        assert_eq!(step.commit_through_sec, Some(2.0));
        assert_eq!(step.commit_tokens, 2);
        assert_eq!(step.partial_tail.as_deref(), Some("gamma"));
        assert_eq!(finalize(&out).commit_text, "alpha beta gamma");
    }

    #[test]
    fn a_phrase_repeats_once_three_of_its_words_come_back() {
        for (text, first_copy) in [
            (
                "we go to the bottom to the bottom",
                Some("we go to the bottom"),
            ),
            ("Why should one halt? Why should", None),
            (
                "Why should one halt? Why should one",
                Some("Why should one halt?"),
            ),
            // The second copy goes on in other words.
            (
                "The lamps would light up here and there. The lamps would light up here in",
                Some("The lamps would light up here and there."),
            ),
            (
                "we shall fight on the beaches we shall fight on the fields",
                None,
            ),
            // Not back to back, or too short to be more than a manner of speaking.
            ("one of the best things is one of the worst", None),
            ("no no no no", None),
            ("I think I think so", None),
            ("", None),
        ] {
            let start = repeat_start(text, Some("en"));
            assert_eq!(start.map(|end| &text[..end]), first_copy, "{text}");
        }
    }

    #[test]
    fn a_step_that_repeats_itself_leaves_the_second_copy_to_a_later_decode() {
        let once = "Pegre, for which read theft,";
        let decode = |text: &str| {
            let segments = [(0.0, 3.6, text), (3.6, 4.0, "and a hell")];
            output(&segments, &[(0.0, &[20, 100, 185])])
        };
        let (clean, twice) = (decode(once), decode(&format!("{once} {once}")));
        for (out, committed) in [(&twice, ""), (&clean, once)] {
            let agreed: Vec<_> = out.segments.iter().map(|s| s.text.clone()).collect();
            for step in [
                alignatt_step(out, 4.0, 10),
                local_agreement_segment_step(&agreed, out, 4.0, true),
            ] {
                assert_eq!(step.commit_text, committed);
            }
        }
        assert!(finalize(&twice).commit_text.ends_with("theft, and a hell"));
    }

    #[test]
    fn word_commits_stop_before_the_second_copy_of_a_sentence() {
        // The second copy attends to the audio of the first, which looks safe.
        let sentence = ["the", "lamps", "would", "light", "up", "here"];
        let text = format!("{0} {0} and", sentence.join(" "));
        let words: Vec<_> = text
            .split(' ')
            .enumerate()
            .map(|(index, word)| {
                let end = |count: usize| count.min(6) as f64 * 0.5 + count as f64 * 0.01;
                (end(index), end(index + 1), word)
            })
            .collect();
        let pieces: Vec<_> = words.iter().map(|word| format!(" {}", word.2)).collect();
        let taps: Vec<_> = pieces
            .iter()
            .enumerate()
            .map(|(index, piece)| (piece.as_bytes(), (index % 6) as u32 * 25 + 10))
            .collect();
        let out = word_output(&text, &words, &taps);
        let aligned = alignatt_word_step(&out, 4.0, 10);
        let agreed = local_agreement_word_step(std::slice::from_ref(&text), &out, 4.0).unwrap();
        for step in [aligned, agreed] {
            assert_eq!(step.commit_text, sentence.join(" "));
            assert_eq!(step.partial_tail, Some(text[30..].to_owned()));
        }
        // When the audio closes there is no later decode to wait for.
        assert_eq!(finalize(&out).commit_text, text);
    }

    /// Words half a second apart, without attention taps.
    fn spoken(text: &str, language: &str) -> DecodeOutput {
        let words: Vec<_> = text
            .split_whitespace()
            .enumerate()
            .map(|(index, word)| (index as f64 * 0.5, (index + 1) as f64 * 0.5, word))
            .collect();
        let mut out = word_output(text, &words, &[]);
        out.language = Some(language.to_owned());
        out
    }

    #[test]
    fn committed_words_never_come_back_however_a_later_decode_words_them() {
        for (later, fresh) in [
            // The same words, with other casing, punctuation or spacing.
            ("And so, my Fellow americans ask", "ask"),
            ("and so my fellow - Americans. Ask", "Ask"),
            // One word reworded, left out, or added.
            ("And so my dear Americans ask", "ask"),
            ("So my fellow Americans ask", "ask"),
            ("And so to my fellow Americans ask", "ask"),
            // Nothing new, or less than before.
            ("And so my fellow Americans", ""),
            ("And so my", ""),
            ("", ""),
        ] {
            for timed in [true, false] {
                let mut committed = CommittedWords::default();
                let first = spoken("And so my fellow Americans", "en");
                let all = committed.release(&first, finalize(&first));
                assert_eq!(all.commit_text, "And so my fellow Americans");
                assert_eq!(all.commit_tokens, 5);
                assert_eq!(all.commit_through_sec, Some(2.5));

                let mut out = spoken(later, "en");
                if !timed {
                    out.word_timings = None;
                }
                let held = committed.clone().release(&out, decision(&out, 0));
                assert!(held.commit_text.is_empty());
                assert_eq!(held.commit_through_sec, None);
                assert_eq!(held.partial_tail.as_deref().unwrap_or_default(), fresh);
                let last = committed.release(&out, finalize(&out));
                assert_eq!(last.commit_text, fresh, "{later:?}, timed: {timed}");
                assert_eq!(last.commit_tokens, u64::from(!fresh.is_empty()));
                assert_eq!(last.partial_tail, None);
                assert_eq!(last.commit_confidence.is_some(), !fresh.is_empty());
                let again = committed.release(&out, finalize(&out));
                assert!(again.commit_text.is_empty(), "{later:?} came back");
            }
        }
    }

    #[test]
    fn repeated_phrases_and_reworded_ends_are_placed_by_word_order_and_time() {
        let mut committed = CommittedWords::default();
        let first = spoken("go go go", "en");
        let _ = committed.release(&first, finalize(&first));
        let longer = spoken("go go go go go", "en");
        let more = committed.release(&longer, finalize(&longer));
        assert_eq!(more.commit_text, "go go");
        assert_eq!(more.commit_through_sec, Some(2.5));

        // "all", committed at 1.5 s, is gone from the later decode. Whether
        // it stood for "Americans" or for nothing costs one edit either way;
        // the time at which "Americans" was spoken decides.
        for (americans_end, rest) in [(1.5, "ask"), (2.4, "Americans ask")] {
            let mut committed = CommittedWords::default();
            let first = spoken("my fellow all", "en");
            let _ = committed.release(&first, finalize(&first));
            let later = word_output(
                "my fellow Americans ask",
                &[
                    (0.0, 0.5, "my"),
                    (0.5, 1.3, "fellow"),
                    (1.3, americans_end, "Americans"),
                    (americans_end, 3.0, "ask"),
                ],
                &[],
            );
            let last = committed.release(&later, finalize(&later));
            assert_eq!(last.commit_text, rest);
        }
    }

    #[test]
    fn unspaced_text_is_released_by_character_with_its_own_separators() {
        let groups = |words: &[&str]| {
            let timed: Vec<_> = words
                .iter()
                .enumerate()
                .map(|(index, word)| (index as f64 * 0.5, (index + 1) as f64 * 0.5, word.trim()))
                .collect();
            let mut out = word_output(&words.concat(), &timed, &[]);
            out.language = Some("zh".to_owned());
            out
        };
        let mut committed = CommittedWords::default();
        let first = groups(&["你好", "世界"]);
        let (text, words) = aligned_words(&first).expect("aligned groups");
        let start = committed.release(&first, word_prefix_decision(&first, &text, &words[..1], 1));
        assert_eq!(start.commit_text, "你好");
        assert_eq!(start.continuation_separator.as_deref(), Some(""));
        assert_eq!(start.partial_tail.as_deref(), Some("世界"));

        // The next decode groups the same characters differently.
        let second = groups(&["你", "好世", "界", "  Rust"]);
        let (text, words) = aligned_words(&second).expect("aligned groups");
        let next = committed.release(
            &second,
            word_prefix_decision(&second, &text, &words[..3], 3),
        );
        assert_eq!(next.commit_text, "世界");
        assert_eq!(next.commit_through_sec, Some(1.5));
        assert_eq!(next.continuation_separator.as_deref(), Some("  "));
        assert_eq!(next.partial_tail.as_deref(), Some("Rust"));
        let last = committed.release(&second, finalize(&second));
        assert_eq!(last.commit_text, "Rust");
    }

    #[test]
    fn a_commit_that_ends_before_the_committed_words_releases_nothing() {
        let mut committed = CommittedWords::default();
        let first = spoken("alpha beta gamma", "en");
        let _ = committed.release(&first, finalize(&first));
        let longer = spoken("alpha beta gamma delta", "en");
        let (text, words) = aligned_words(&longer).expect("aligned words");
        let held = committed.release(
            &longer,
            word_prefix_decision(&longer, &text, &words[..2], 2),
        );
        assert!(held.commit_text.is_empty());
        assert_eq!(held.commit_through_sec, None);
        assert_eq!(held.continuation_separator, None);
        assert_eq!(held.partial_tail.as_deref(), Some("delta"));
        let last = committed.release(&longer, finalize(&longer));
        assert_eq!(last.commit_text, "delta");
    }

    #[test]
    fn local_agreement_segment_cuts_survive_split_and_merged_hypotheses() {
        let split = output(&[(0.0, 0.5, "hello"), (0.5, 1.5, "world again")], &[]);
        let merged = output(&[(0.0, 0.8, "Au\t café"), (0.8, 1.5, "blanc")], &[]);
        for keep_last in [false, true] {
            let cut =
                local_agreement_segment_step(&["hello world".to_owned()], &split, 1.5, keep_last);
            assert_eq!(cut.commit_text, "hello");
            assert_eq!(cut.commit_through_sec, Some(0.5));
            assert_eq!(cut.partial_tail.as_deref(), Some("world again"));
            assert_eq!(cut.commit_tokens, 1);

            let cut = local_agreement_segment_step(
                &["Au".to_owned(), "café bleu".to_owned()],
                &merged,
                1.5,
                keep_last,
            );
            assert_eq!(cut.commit_text, "Au\t café");
            assert_eq!(cut.commit_through_sec, Some(0.8));
            assert_eq!(cut.partial_tail.as_deref(), Some("blanc"));
        }
    }

    #[test]
    fn local_agreement_segment_cuts_require_complete_words_and_current_segments() {
        for (previous, current) in [
            ("helloworld tail", "hello"),
            ("hello tail", "helloworld"),
            ("hello? tail", "hello!"),
            ("hello tail", "Hello"),
            ("你好世界", "你好"),
            ("日本語", "日本"),
            ("ภาษาไทย", "ภาษา"),
            ("ພາສາລາວ", "ພາສາ"),
            ("မြန်မာ", "မြန်"),
            ("廣東話", "廣東"),
        ] {
            let out = output(&[(0.0, 0.5, current), (0.5, 1.0, "new tail")], &[]);
            let cut = local_agreement_segment_step(&[previous.to_owned()], &out, 1.0, false);
            assert!(cut.commit_text.is_empty(), "{previous:?} vs {current:?}");
            assert_eq!(cut.commit_through_sec, None);
        }

        let inside_segment = output(&[(0.0, 1.0, "hello world")], &[]);
        let cut =
            local_agreement_segment_step(&["hello there".to_owned()], &inside_segment, 1.0, false);
        assert!(cut.commit_text.is_empty(), "no timing for the shared word");

        // Whitespace and empty segment placement are not lexical evidence.
        // The complete current Unicode token still has an authoritative end.
        let out = output(
            &[(0.0, 0.0, ""), (0.0, 0.5, "你好世界"), (0.5, 1.0, "新尾巴")],
            &[],
        );
        let cut = local_agreement_segment_step(
            &["  ".to_owned(), "你好世界\t 旧尾巴".to_owned()],
            &out,
            1.0,
            false,
        );
        assert_eq!(cut.commit_text, "你好世界");
        assert_eq!(cut.commit_through_sec, Some(0.5));
        assert_eq!(cut.partial_tail.as_deref(), Some("新尾巴"));
    }

    #[test]
    fn local_agreement_segment_cuts_reject_unsafe_audio_geometry() {
        let current = output(&[(0.0, 0.5, "hello"), (0.5, 1.0, "new tail")], &[]);
        let previous = ["hello old tail".to_owned()];
        for slice_sec in [0.0, -1.0, f64::NAN, f64::INFINITY, 0.4] {
            assert!(
                local_agreement_segment_step(&previous, &current, slice_sec, false)
                    .commit_text
                    .is_empty(),
                "invalid slice {slice_sec}"
            );
        }
        for (index, start, end) in [
            (0, None, Some(0.5)),
            (0, Some(0.0), None),
            (0, Some(f64::NAN), Some(0.5)),
            (0, Some(0.0), Some(f64::INFINITY)),
            (0, Some(-0.1), Some(0.5)),
            (0, Some(0.4), Some(0.3)),
            // Even the disagreeing tail must not overlap committed audio.
            (1, Some(0.4), Some(1.0)),
        ] {
            let mut malformed = current.clone();
            malformed.segments[index].start_sec = start;
            malformed.segments[index].end_sec = end;
            assert!(
                local_agreement_segment_step(&previous, &malformed, 1.0, false)
                    .commit_text
                    .is_empty(),
                "segment {index}: {start:?}..{end:?}"
            );
        }

        let zero = output(&[(0.0, 0.0, "hello"), (0.0, 1.0, "world")], &[]);
        assert!(
            local_agreement_segment_step(&["hello there".to_owned()], &zero, 1.0, false)
                .commit_text
                .is_empty()
        );
        let cut = local_agreement_segment_step(&["hello world".to_owned()], &zero, 1.0, false);
        assert_eq!(cut.commit_text, "hello world");
        assert_eq!(cut.commit_through_sec, Some(1.0));

        let padded = output(&[(0.0, 0.5, "hello"), (0.5, 1.1, "world")], &[]);
        for keep_last in [false, true] {
            let cut =
                local_agreement_segment_step(&["hello world".to_owned()], &padded, 1.0, keep_last);
            assert_eq!(cut.commit_text, "hello");
            assert_eq!(cut.commit_through_sec, Some(0.5));
            assert_eq!(cut.partial_tail.as_deref(), Some("world"));
        }
    }

    #[test]
    fn unicode_live_words_use_native_utf8_groups_for_all_unspaced_languages() {
        for (language, text) in [
            ("zh", "你好世界"),
            ("ja", "日本語"),
            ("th", "ภาษาไทย"),
            ("lo", "ພາສາລາວ"),
            ("my", "မြန်မာ"),
            ("yue", "廣東話"),
        ] {
            let bytes: Vec<&[u8]> = text.as_bytes().chunks(1).collect();
            let starts: Vec<f32> = (0..bytes.len()).map(|i| i as f32 * 0.02).collect();
            let groups = crate::native_engine::dtw::group_tokens_into_words_for_language(
                &bytes,
                &starts,
                2.0,
                Some(language),
            );
            let words: Vec<_> = groups
                .iter()
                .map(|word| (word.start_sec, word.end_sec, word.text.as_str()))
                .collect();
            let taps: Vec<_> = bytes
                .iter()
                .enumerate()
                .map(|(index, bytes)| (*bytes, index as u32))
                .collect();
            let mut out = word_output(text, &words, &taps);
            out.language = Some(language.to_owned());
            let expected = &text[..text.char_indices().next_back().unwrap().0];
            let step = AlignAttGrain::Word.step(&out, 2.5, 10);
            assert_eq!(step.commit_text, expected, "{language}");
            assert_eq!(step.continuation_separator.as_deref(), Some(""));
            assert_eq!(step.commit_through_sec, Some(words[words.len() - 2].1));
            assert_eq!(step.partial_tail.as_deref(), Some(words.last().unwrap().2));

            let agreement = local_agreement_word_step(&[text.to_owned()], &out, 2.5).unwrap();
            assert_eq!(agreement.commit_text, expected, "{language}");
            assert_eq!(agreement.continuation_separator.as_deref(), Some(""));
        }
    }

    #[test]
    fn unicode_live_words_hold_incomplete_utf8_and_attached_punctuation() {
        let mut out = word_output(
            "你好，世界",
            &[(0.0, 0.5, "你"), (0.5, 1.0, "好，"), (1.0, 1.5, "世界")],
            &[
                ("你".as_bytes(), 5),
                (&[0xe5, 0xa5], 10),
                (&[0xbd], 75),
                ("，".as_bytes(), 20),
                ("世界".as_bytes(), 30),
            ],
        );
        out.language = Some("zh".to_owned());
        let partial_scalar = alignatt_word_step(&out, 1.5, 10);
        assert_eq!(partial_scalar.commit_text, "你");
        assert_eq!(partial_scalar.partial_tail.as_deref(), Some("好，世界"));
        assert_eq!(partial_scalar.continuation_separator.as_deref(), Some(""));

        out.windows[0].token_attn[2].attn_frame = 15;
        out.windows[0].token_attn[3].attn_frame = 75;
        assert_eq!(alignatt_word_step(&out, 1.5, 10).commit_text, "你");
        out.windows[0].token_attn[3].attn_frame = 20;
        assert_eq!(alignatt_word_step(&out, 1.5, 10).commit_text, "你好，");

        out.word_timings.as_mut().unwrap()[0][1].text = "错误".to_owned();
        let malformed = alignatt_word_step(&out, 1.5, 10);
        assert!(malformed.commit_text.is_empty());
        assert_eq!(malformed.continuation_separator, None);
    }

    #[test]
    fn word_agreement_uses_current_units_and_preserves_the_source_separator() {
        let mut out = word_output(
            "你好\t Rust!  世界",
            &[(0.0, 0.5, "你好"), (0.5, 1.0, "Rust!"), (1.0, 1.5, "世界")],
            &[
                ("你好\t ".as_bytes(), 5),
                (b"Rust!  ", 20),
                ("世界".as_bytes(), 35),
            ],
        );
        out.language = Some("zh".to_owned());
        let agreed = local_agreement_word_step(&["你好 Rust? 世界".to_owned()], &out, 1.5).unwrap();
        assert_eq!(agreed.commit_text, "你好");
        assert_eq!(agreed.continuation_separator.as_deref(), Some("\t "));
        assert_eq!(agreed.commit_through_sec, Some(0.5));

        let changed_units =
            local_agreement_word_step(&["你好\t Rust! 新尾巴".to_owned()], &out, 1.5).unwrap();
        assert_eq!(changed_units.commit_text, "你好\t Rust!");
        assert_eq!(changed_units.continuation_separator.as_deref(), Some("  "));
        assert_eq!(changed_units.partial_tail.as_deref(), Some("世界"));

        out.language = Some("en".to_owned());
        out.segments[0].text = "hello world tail".to_owned();
        let words = out.word_timings.as_mut().unwrap();
        for (word, text) in words[0].iter_mut().zip(["hello", "world", "tail"]) {
            word.text = text.to_owned();
        }
        let english =
            local_agreement_word_step(&["hello worldwide tail".to_owned()], &out, 1.5).unwrap();
        assert_eq!(english.commit_text, "hello");
        assert_eq!(english.continuation_separator.as_deref(), Some(" "));
    }

    #[test]
    fn translated_unspaced_languages_still_require_complete_english_word_boundaries() {
        let mut out = word_output(
            "hello world tail",
            &[(0.0, 0.5, "hello"), (0.5, 1.0, "world"), (1.0, 1.5, "tail")],
            &[(b" helloworld", 5), (b" tail", 30)],
        );
        // DecodeOutput reports the detected source language during translation;
        // the target transcript and its DTW units use English boundaries.
        out.language = Some("zh".to_owned());
        assert!(alignatt_word_step(&out, 1.5, 10).commit_text.is_empty());
        let joined = local_agreement_word_step(&["helloworld tail".to_owned()], &out, 1.5).unwrap();
        assert!(joined.commit_text.is_empty());
        let changed =
            local_agreement_word_step(&["hello worldwide tail".to_owned()], &out, 1.5).unwrap();
        assert_eq!(changed.commit_text, "hello");
        assert_eq!(changed.continuation_separator.as_deref(), Some(" "));

        out.windows[0].token_attn[0].text_bytes = b" hello world".to_vec();
        assert_eq!(alignatt_word_step(&out, 1.5, 10).commit_text, "hello world");
    }

    #[test]
    fn dropped_audio_keeps_surviving_segments_provisional_until_a_complete_decode() {
        let mut out = output(
            &[
                (0.0, 1.0, "before"),
                (3.0, 4.0, "after"),
                (4.0, 5.0, "tail"),
            ],
            &[(0.0, &[220])],
        );
        out.dropped_windows
            .push(crate::native_engine::decode::DroppedWindow {
                start_sec: 1.0,
                end_sec: 3.0,
                reason: "no_timestamp",
                no_speech_prob: 0.01,
                avg_logprob: -0.1,
                retried: true,
            });
        let held = alignatt_step(&out, 5.0, 10);
        assert!(held.holdback);
        assert!(held.commit_text.is_empty());
        assert_eq!(held.commit_through_sec, None);
        assert_eq!(held.partial_tail.as_deref(), Some("before after tail"));
        // Audio closure retains surviving words; the caller must surface
        // the unresolved native loss records alongside that final result.
        assert_eq!(finalize(&out).commit_text, "before after tail");

        out.dropped_windows.clear();
        out.segments.insert(
            1,
            crate::model::TranscriptionSegment {
                start_sec: Some(1.0),
                end_sec: Some(3.0),
                text: "recovered".to_owned(),
                speaker: None,
                confidence: Some(0.9),
            },
        );
        let recovered = alignatt_step(&out, 5.0, 10);
        assert!(!recovered.holdback);
        assert_eq!(recovered.commit_text, "before recovered after");
        assert_eq!(recovered.commit_through_sec, Some(4.0));
    }

    #[test]
    fn dropped_audio_blocks_word_commits_even_with_matching_safe_dtw_taps() {
        let mut out = word_output(
            "alpha beta gamma",
            &[(0.0, 1.0, "alpha"), (2.0, 3.0, "beta"), (3.0, 4.0, "gamma")],
            &[(b" alpha", 10), (b" beta", 110), (b" gamma", 160)],
        );
        out.dropped_windows
            .push(crate::native_engine::decode::DroppedWindow {
                start_sec: 1.0,
                end_sec: 2.0,
                reason: "no_timestamp",
                no_speech_prob: 0.01,
                avg_logprob: -0.1,
                retried: true,
            });
        let held = alignatt_word_step(&out, 4.0, 10);
        assert!(held.holdback);
        assert!(held.commit_text.is_empty());
        assert_eq!(held.commit_through_sec, None);
        assert_eq!(held.partial_tail.as_deref(), Some("alpha beta gamma"));
    }

    #[test]
    fn word_grain_stops_at_unsafe_missing_and_discarded_tokens() {
        let out = word_output(
            "alpha beta gamma",
            &[(0.0, 1.0, "alpha"), (1.0, 2.0, "beta"), (2.0, 3.0, "gamma")],
            // The earlier safe focus lies beyond beta's DTW end. A mere
            // maximum safe-time check would wrongly admit beta after its
            // own tap enters the holdback zone.
            &[(b" alpha", 110), (b" beta", 145), (b" gamma", 40)],
        );
        let step = alignatt_word_step(&out, 3.0, 10);
        assert_eq!(step.commit_text, "alpha");
        assert_eq!(step.commit_through_sec, Some(1.0));

        let mut gap = out.clone();
        gap.windows[0].token_attn.remove(1);
        assert_eq!(alignatt_word_step(&gap, 3.0, 10).commit_text, "alpha");

        let mut discarded = out;
        discarded.windows[0].tokens = 1;
        discarded.windows[0].token_attn[1].attn_frame = 50;
        assert_eq!(alignatt_word_step(&discarded, 3.0, 10).commit_text, "alpha");
    }

    #[test]
    fn word_grain_never_commits_a_partial_bpe_word() {
        let mut out = word_output(
            "refrigerator ready",
            &[(0.0, 1.0, "refrigerator"), (1.0, 2.0, "ready")],
            &[
                (b" ref", 10),
                (b"riger", 20),
                (b"ator", 120),
                (b" ready", 50),
            ],
        );
        assert!(alignatt_word_step(&out, 2.5, 10).commit_text.is_empty());
        out.windows[0].token_attn[2].attn_frame = 30;
        let step = alignatt_word_step(&out, 2.5, 10);
        assert_eq!(step.commit_text, "refrigerator");
        assert_eq!(step.commit_tokens, 3);
        assert_eq!(step.partial_tail.as_deref(), Some("ready"));
    }

    #[test]
    fn word_grain_joins_utf8_bytes_before_deciding_a_word_is_complete() {
        let mut out = word_output(
            "café déjà 😊 ready",
            &[
                (0.0, 1.0, "café"),
                (1.0, 2.0, "déjà"),
                (2.0, 3.0, "😊"),
                (3.0, 4.0, "ready"),
            ],
            &[
                (b" caf", 10),
                (b"\xc3", 15),
                (b"\xa9", 20),
                (b" d\xc3", 55),
                (b"\xa9j\xc3\xa0", 65),
                (b" \xf0\x9f", 90),
                (b"\x98\x8a", 220),
                (b" ready", 160),
            ],
        );
        let held = alignatt_word_step(&out, 4.5, 10);
        assert_eq!(held.commit_text, "café déjà");
        assert_eq!(held.commit_tokens, 5);
        assert_eq!(held.partial_tail.as_deref(), Some("😊 ready"));
        assert!(!held.commit_text.contains('\u{fffd}'));

        out.windows[0].token_attn[6].attn_frame = 100;
        let complete = alignatt_word_step(&out, 4.5, 10);
        assert_eq!(complete.commit_text, "café déjà 😊");
        assert_eq!(complete.commit_tokens, 7);
        assert_eq!(complete.commit_through_sec, Some(3.0));
    }

    #[test]
    fn word_grain_preserves_internal_whitespace_and_punctuation() {
        let out = word_output(
            "  alpha,\t beta!  gamma?  ",
            &[
                (0.0, 1.0, "alpha,"),
                (1.0, 2.0, "beta!"),
                (2.0, 3.0, "gamma?"),
            ],
            &[(b" alpha,\t", 10), (b" beta! ", 60), (b" gamma?", 110)],
        );
        let step = alignatt_word_step(&out, 3.5, 10);
        assert_eq!(step.commit_text, "alpha,\t beta!");
        assert_eq!(step.commit_tokens, 2);
        assert_eq!(step.partial_tail.as_deref(), Some("gamma?"));
    }

    #[test]
    fn word_grain_rebases_each_windows_attention_before_the_holdback_test() {
        let mut out = output(
            &[(0.0, 1.0, "first"), (30.0, 31.0, "second third tail")],
            &[(0.0, &[25]), (30.0, &[35, 49, 10])],
        );
        out.windows[0].token_attn[0].text_bytes = b" first".to_vec();
        for (tap, bytes) in
            out.windows[1]
                .token_attn
                .iter_mut()
                .zip([b" second".as_slice(), b" third", b" tail"])
        {
            tap.text_bytes = bytes.to_vec();
        }
        out.word_timings = Some(vec![
            vec![crate::native_engine::dtw::WordTiming {
                text: "first".into(),
                start_sec: 0.0,
                end_sec: 1.0,
            }],
            [
                (30.0, 30.4, "second"),
                (30.4, 30.6, "third"),
                (30.6, 31.0, "tail"),
            ]
            .into_iter()
            .map(
                |(start_sec, end_sec, text)| crate::native_engine::dtw::WordTiming {
                    text: text.into(),
                    start_sec,
                    end_sec,
                },
            )
            .collect(),
        ]);
        let step = alignatt_word_step(&out, 31.0, 10);
        assert_eq!(step.commit_text, "first second");
        assert_eq!(step.commit_through_sec, Some(30.4));
        assert_eq!(step.partial_tail.as_deref(), Some("third tail"));

        // The previous window's final accepted token may never have been
        // forwarded. Even safe taps in the next window cannot bridge it.
        out.windows[0].tokens = 2;
        let missing_tail = alignatt_word_step(&out, 31.0, 10);
        assert_eq!(missing_tail.commit_text, "first");
        assert_eq!(missing_tail.commit_through_sec, Some(1.0));
        assert_eq!(
            missing_tail.partial_tail.as_deref(),
            Some("second third tail")
        );
    }

    #[test]
    fn word_grain_missing_or_invalid_alignment_uses_the_segment_fallback() {
        let mut out = output(
            &[(0.0, 1.0, "alpha"), (1.0, 2.0, "beta")],
            &[(0.0, &[70, 85])],
        );
        out.windows[0].token_attn[0].text_bytes = b" alpha".to_vec();
        out.windows[0].token_attn[1].text_bytes = b" beta".to_vec();
        let fallback = serde_json::to_value(alignatt_step(&out, 3.0, 10)).unwrap();
        assert_eq!(fallback["commit_text"], "alpha");
        let mut cases = vec![out.clone()];
        for (text, start_sec, end_sec) in [
            ("wrong", 0.0, 1.0),
            ("alpha", f64::NAN, 1.0),
            ("alpha", 1.0, 0.0),
        ] {
            let mut invalid = out.clone();
            invalid.word_timings = Some(vec![
                vec![crate::native_engine::dtw::WordTiming {
                    text: text.into(),
                    start_sec,
                    end_sec,
                }],
                vec![crate::native_engine::dtw::WordTiming {
                    text: "beta".into(),
                    start_sec: 1.0,
                    end_sec: 2.0,
                }],
            ]);
            cases.push(invalid);
        }
        for invalid in cases {
            assert_eq!(
                serde_json::to_value(alignatt_word_step(&invalid, 3.0, 10)).unwrap(),
                fallback
            );
        }
    }

    #[test]
    fn word_grain_keeps_the_final_word_and_low_confidence_text_mutable() {
        let one_word = word_output(
            "こんにちは世界",
            &[(0.0, 1.0, "こんにちは世界")],
            &[("こんにちは世界".as_bytes(), 20)],
        );
        assert!(
            alignatt_word_step(&one_word, 3.0, 10)
                .commit_text
                .is_empty()
        );
        assert_eq!(finalize(&one_word).commit_text, "こんにちは世界");

        let mut out = word_output(
            "alpha beta",
            &[(0.0, 1.0, "alpha"), (1.0, 2.0, "beta")],
            &[(b" alpha", 20), (b" beta", 60)],
        );
        out.windows[0].no_speech_prob = 0.9;
        assert!(alignatt_word_step(&out, 3.0, 10).holdback);
        assert!(alignatt_word_step(&out, 3.0, 10).commit_text.is_empty());
        out.windows[0].no_speech_prob = 0.01;
        out.windows[0].avg_logprob = -2.0;
        assert!(alignatt_word_step(&out, 3.0, 10).holdback);
        assert!(alignatt_word_step(&out, 3.0, 10).commit_text.is_empty());
    }

    #[test]
    fn word_grain_rejects_overlapping_and_out_of_segment_word_times() {
        let out = word_output(
            "alpha beta gamma",
            &[(0.0, 1.0, "alpha"), (1.0, 2.0, "beta"), (2.0, 3.0, "gamma")],
            &[(b" alpha", 10), (b" beta", 35), (b" gamma", 60)],
        );
        assert_eq!(alignatt_word_step(&out, 3.0, 10).commit_text, "alpha beta");
        let mut cases = Vec::new();
        for (index, start_sec, end_sec) in [
            (0, 0.0, 2.0), // Overlaps beta even though ends stay monotonic.
            (1, 0.5, 2.0), // A next word cannot begin before the cut boundary.
            (0, -0.1, 1.0),
            (2, 2.0, 3.1),
            (1, f64::NAN, 2.0),
            (2, 2.0, f64::INFINITY),
        ] {
            let mut invalid = out.clone();
            let word = &mut invalid.word_timings.as_mut().unwrap()[0][index];
            word.start_sec = start_sec;
            word.end_sec = end_sec;
            cases.push(invalid);
        }
        for (start, end) in [
            (None, Some(3.0)),
            (Some(0.0), None),
            (Some(f64::NAN), Some(3.0)),
            (Some(0.0), Some(f64::INFINITY)),
            (Some(-1.0), Some(3.0)),
            (Some(0.1), Some(3.0)), // First word predates its segment.
            (Some(0.0), Some(2.9)), // Last word extends beyond its segment.
            (Some(3.0), Some(0.0)),
        ] {
            let mut invalid = out.clone();
            invalid.segments[0].start_sec = start;
            invalid.segments[0].end_sec = end;
            cases.push(invalid);
        }
        for invalid in cases {
            let step = alignatt_word_step(&invalid, 3.0, 10);
            assert!(step.commit_text.is_empty());
            assert_eq!(step.commit_through_sec, None);
            assert_eq!(step.partial_tail.as_deref(), Some("alpha beta gamma"));
        }
    }
}
