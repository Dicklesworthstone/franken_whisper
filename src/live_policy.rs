//! Shared incremental-transcript emission decisions.
//!
//! The CLI live driver and native Apple boundary both decode with the same
//! engine.  This module keeps the consequential part of that contract shared
//! too: an AlignAtt step may expose a mutable tail, but only an attention-safe
//! prefix becomes append-only committed text.  Platform hosts own capture and
//! session clocks; they do not reimplement this policy.

use crate::native_engine::decode::DecodeOutput;

/// One incremental decode's durable prefix and mutable tail.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct LivePolicyDecision {
    pub commit_text: String,
    pub commit_through_sec: Option<f64>,
    pub partial_tail: Option<String>,
    pub commit_tokens: u64,
    pub commit_confidence: Option<f64>,
    pub holdback: bool,
}

fn decision(out: &DecodeOutput, committable: usize) -> LivePolicyDecision {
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

fn safe_time_sec(out: &DecodeOutput, slice_sec: f64, holdback_frames: u32) -> f64 {
    let slice_frames = (slice_sec.max(0.0) * 50.0) as u32;
    let limit = slice_frames.saturating_sub(holdback_frames.max(1));
    let limit_sec = f64::from(limit) * 0.02;
    let mut safe_sec = 0.0_f64;
    for window in &out.windows {
        for tap in &window.token_attn {
            // Attention frames are relative to their decoder window; segment
            // times and the live holdback boundary are relative to the whole
            // input slice. A long utterance can span several decoder windows.
            let focus_sec = window.window_offset_sec + f64::from(tap.attn_frame) * 0.02;
            if focus_sec > limit_sec {
                return safe_sec;
            }
            safe_sec = safe_sec.max(focus_sec);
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
/// expose their text only as a mutable tail.
#[must_use]
pub fn alignatt_step(
    out: &DecodeOutput,
    slice_sec: f64,
    holdback_frames: u32,
) -> LivePolicyDecision {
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

    let safe = safe_time_sec(out, slice_sec, holdback_frames);
    let committable = out
        .segments
        .iter()
        .take(out.segments.len().saturating_sub(1))
        .take_while(|segment| segment.end_sec.is_some_and(|end| end <= safe))
        .count();
    decision(out, committable)
}

/// Audio has closed: commit every decoded segment and clear the mutable tail.
#[must_use]
pub fn finalize(out: &DecodeOutput) -> LivePolicyDecision {
    decision(out, out.segments.len())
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
                        })
                        .collect(),
                })
                .collect(),
            dropped_windows: Vec::new(),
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
}
