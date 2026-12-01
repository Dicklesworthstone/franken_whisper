//! Speaker changes within decoder segments for display and export.
use super::{
    build_speaker_attributed_segments, normalize_dtw_projection_units,
    project_diarization_onto_segments,
};
use crate::error::FwResult;
use crate::model::{DiarizationTurn, SpeakerAttributedSegment, TranscriptionSegment};
use crate::native_engine::dtw::WordTiming;

/// Refine the display runs of a segment-level projection using the decoder's
/// grouped DTW timings and the same validated, sorted turn timeline. The
/// original segments remain the index space for words and mixed/overlap flags.
pub fn build_word_timed_speaker_runs(
    parents: &[TranscriptionSegment],
    timings: Option<&[Vec<WordTiming>]>,
    turns: &[DiarizationTurn],
    checkpoint: impl Fn() -> FwResult<()>,
) -> FwResult<Vec<SpeakerAttributedSegment>> {
    let Some(timings) = timings.filter(|groups| groups.len() == parents.len()) else {
        return Ok(build_speaker_attributed_segments(parents, turns));
    };
    let mut pieces = Vec::with_capacity(parents.len());
    let mut first_turn = 0;
    for (parent, words) in parents.iter().zip(timings) {
        checkpoint()?;
        let Some((start, end)) = parent.start_sec.zip(parent.end_sec) else {
            pieces.push(parent.clone());
            continue;
        };
        // Parent start times and turn start times are both monotonic. The end
        // times of simultaneous speaker turns need not be ordered.
        while first_turn < turns.len() && turns[first_turn].end_ms as f64 / 1000.0 <= start {
            first_turn += 1;
        }
        let remaining = &turns[first_turn..];
        let count = remaining.partition_point(|turn| (turn.start_ms as f64 / 1000.0) < end);
        let local = &remaining[..count];
        let mut labels = local
            .iter()
            .filter(|turn| turn.end_ms as f64 / 1000.0 > start)
            .filter_map(|turn| turn.speaker_ref.as_deref());
        let first = labels.next();
        if words.len() < 2 || !labels.any(|label| Some(label) != first) {
            pieces.push(parent.clone());
            continue;
        }
        // DTW can omit tokens or supply unusable geometry. Preserve that
        // sentence's original speaker attribution when it cannot be split.
        let Some(starts) = word_byte_starts(&parent.text, words) else {
            pieces.push(parent.clone());
            continue;
        };
        let Ok(units) = normalize_dtw_projection_units(
            std::slice::from_ref(parent),
            std::slice::from_ref(words),
            || Ok(()),
        ) else {
            pieces.push(parent.clone());
            continue;
        };
        if !units.word_aligned_safe || units.segments.len() != words.len() {
            pieces.push(parent.clone());
            continue;
        }
        let projected = project_diarization_onto_segments(&units.segments, local, true)?;
        let mut from = 0;
        for to in 1..=words.len() {
            let speaker = &projected.segments[from].speaker;
            if to < words.len() && projected.segments[to].speaker == *speaker {
                continue;
            }
            pieces.push(TranscriptionSegment {
                start_sec: if from == 0 {
                    parent.start_sec
                } else {
                    units.segments[from].start_sec
                },
                end_sec: if to == words.len() {
                    parent.end_sec
                } else {
                    units.segments[to - 1].end_sec
                },
                text: if from == 0 && to == words.len() {
                    parent.text.clone()
                } else {
                    parent.text[starts[from]..starts[to]].trim_end().to_owned()
                },
                speaker: speaker.clone(),
                confidence: parent.confidence,
            });
            from = to;
        }
    }
    checkpoint()?;
    Ok(build_speaker_attributed_segments(&pieces, turns))
}

// Slice the original sentence at verified UTF-8 boundaries. Joining DTW
// spellings with spaces would corrupt unspaced scripts and punctuation.
fn word_byte_starts(text: &str, words: &[WordTiming]) -> Option<Vec<usize>> {
    let mut rest = text;
    let mut starts = Vec::with_capacity(words.len() + 1);
    for word in words {
        rest = rest.trim_start();
        starts.push(text.len() - rest.len());
        let token = word.text.trim();
        if token.is_empty() {
            return None;
        }
        rest = rest.strip_prefix(token)?;
    }
    starts.push(text.len());
    rest.trim().is_empty().then_some(starts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parent(text: &str) -> TranscriptionSegment {
        TranscriptionSegment {
            start_sec: Some(0.0),
            end_sec: Some(2.0),
            text: text.to_owned(),
            confidence: Some(0.9),
            speaker: Some("A".to_owned()),
        }
    }

    fn turn(start_ms: u64, end_ms: u64, speaker: &str) -> DiarizationTurn {
        DiarizationTurn {
            start_ms,
            end_ms,
            speaker_ref: Some(speaker.to_owned()),
            speaker_confidence: Some(0.9),
            change_confidence: None,
            overlap_suspected: false,
            hard_hint_attributed: false,
        }
    }

    fn word(text: &str, start_sec: f64, end_sec: f64) -> WordTiming {
        WordTiming {
            text: text.to_owned(),
            start_sec,
            end_sec,
        }
    }

    #[test]
    fn timed_change_splits_one_decoder_segment_at_original_utf8_bytes() {
        let parents = [parent("甲乙丙")];
        let turns = [turn(0, 1000, "A"), turn(1000, 2000, "B")];
        let timings = [vec![
            word("甲", 0.1, 0.6),
            word("乙", 0.6, 1.0),
            word("丙", 1.0, 1.9),
        ]];
        let runs =
            build_word_timed_speaker_runs(&parents, Some(&timings), &turns, || Ok(())).unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(
            (&*runs[0].text, runs[0].speaker.as_deref()),
            ("甲乙", Some("A"))
        );
        assert_eq!(
            (&*runs[1].text, runs[1].speaker.as_deref()),
            ("丙", Some("B"))
        );
        assert_eq!((runs[0].start_sec, runs[0].end_sec), (Some(0.0), Some(1.0)));
        assert_eq!((runs[1].start_sec, runs[1].end_sec), (Some(1.0), Some(2.0)));
        assert_eq!(runs[0].segment_count, 1);
        assert_eq!(parents[0].text, "甲乙丙");
    }

    #[test]
    fn incomplete_text_and_invalid_timing_preserve_coarse_export() {
        let parents = [parent("first middle last")];
        let turns = [turn(0, 1000, "A"), turn(1000, 2000, "B")];
        let coarse = build_word_timed_speaker_runs(&parents, None, &turns, || Ok(())).unwrap();
        for words in [
            vec![word("first", 0.1, 0.6), word("last", 1.0, 1.9)],
            vec![
                word("first", 0.1, 0.6),
                word("middle", 0.4, 0.7),
                word("last", 1.0, 1.9),
            ],
        ] {
            let runs =
                build_word_timed_speaker_runs(&parents, Some(&[words]), &turns, || Ok(())).unwrap();
            assert_eq!(runs, coarse);
        }
    }
}
