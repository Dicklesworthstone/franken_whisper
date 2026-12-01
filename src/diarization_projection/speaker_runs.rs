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
    checkpoint()?;
    let Some(timings) = timings.filter(|groups| groups.len() == parents.len()) else {
        let runs = build_speaker_attributed_segments(parents, turns);
        checkpoint()?;
        return Ok(runs);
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
        // An explicitly unknown turn is an attribution state too. Dropping
        // it here would let one coarse parent label cover A -> UNKNOWN -> A
        // even when DTW locates every word inside its own acoustic turn. A
        // single word may also lie wholly in UNKNOWN while its wider parent
        // overlaps a labeled turn; its own timing can resolve that case.
        let mut attributions = local
            .iter()
            .filter(|turn| turn.end_ms as f64 / 1000.0 > start)
            .map(|turn| turn.speaker_ref.as_deref());
        let first = attributions.next();
        let needs_word_attribution = first == Some(None)
            || attributions.any(|speaker| speaker.is_none() || Some(speaker) != first);
        if words.is_empty() || !needs_word_attribution {
            pieces.push(parent.clone());
            continue;
        }
        // DTW can omit tokens or supply unusable geometry. Preserve that
        // sentence's original speaker attribution when it cannot be split.
        let Some(starts) = word_byte_starts(&parent.text, words) else {
            pieces.push(parent.clone());
            continue;
        };
        let normalization = normalize_dtw_projection_units(
            std::slice::from_ref(parent),
            std::slice::from_ref(words),
            || Ok(()),
        );
        checkpoint()?;
        let Ok(units) = normalization else {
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
    let runs = build_speaker_attributed_segments(&pieces, turns);
    checkpoint()?;
    Ok(runs)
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
    fn explicit_unknown_turn_splits_one_known_speaker_sentence() {
        let parents = [parent("known uncertain returning")];
        let mut unknown = turn(500, 1500, "unused");
        unknown.speaker_ref = None;
        unknown.speaker_confidence = None;
        let turns = [turn(0, 500, "A"), unknown, turn(1500, 2000, "A")];
        let timings = [vec![
            word("known", 0.0, 0.5),
            word("uncertain", 0.5, 1.5),
            word("returning", 1.5, 2.0),
        ]];

        let runs =
            build_word_timed_speaker_runs(&parents, Some(&timings), &turns, || Ok(())).unwrap();

        assert_eq!(runs.len(), 3);
        assert_eq!(
            runs.iter()
                .map(|run| run.speaker.as_deref())
                .collect::<Vec<_>>(),
            vec![Some("A"), None, Some("A")]
        );
        assert_eq!(
            runs.iter().map(|run| run.text.as_str()).collect::<Vec<_>>(),
            vec!["known", "uncertain", "returning"]
        );
        // Exact endpoints are half-open: neither neighboring A turn may
        // claim the word occupying the unknown interval.
        assert_eq!(
            runs.iter()
                .map(|run| (run.start_sec, run.end_sec))
                .collect::<Vec<_>>(),
            vec![
                (Some(0.0), Some(0.5)),
                (Some(0.5), Some(1.5)),
                (Some(1.5), Some(2.0)),
            ]
        );
        assert_eq!(runs[1].speaker_confidence, None);
        assert!(runs.iter().all(|run| run.segment_count == 1));
        assert_eq!(parents[0], parent("known uncertain returning"));
    }

    #[test]
    fn unknown_sentence_edges_remain_unattributed_at_adjacent_known_turns() {
        let parents = [parent("uncertain known uncertain")];
        let unknown = |start_ms, end_ms| DiarizationTurn {
            speaker_ref: None,
            speaker_confidence: None,
            ..turn(start_ms, end_ms, "unused")
        };
        let turns = [unknown(0, 500), turn(500, 1500, "A"), unknown(1500, 2000)];
        let timings = [vec![
            word("uncertain", 0.0, 0.5),
            word("known", 0.5, 1.5),
            word("uncertain", 1.5, 2.0),
        ]];

        let runs =
            build_word_timed_speaker_runs(&parents, Some(&timings), &turns, || Ok(())).unwrap();

        assert_eq!(
            runs.iter()
                .map(|run| run.speaker.as_deref())
                .collect::<Vec<_>>(),
            vec![None, Some("A"), None]
        );
        assert_eq!(runs[0].end_sec, Some(0.5));
        assert_eq!((runs[1].start_sec, runs[1].end_sec), (Some(0.5), Some(1.5)));
        assert_eq!(runs[2].start_sec, Some(1.5));
    }

    #[test]
    fn uniformly_unknown_turn_corrects_a_coarse_parent_label() {
        let parents = [parent("unidentified speech")];
        let turns = [DiarizationTurn {
            speaker_ref: None,
            speaker_confidence: None,
            ..turn(0, 2000, "unused")
        }];
        let timings = [vec![
            word("unidentified", 0.0, 1.0),
            word("speech", 1.0, 2.0),
        ]];

        let runs =
            build_word_timed_speaker_runs(&parents, Some(&timings), &turns, || Ok(())).unwrap();

        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].speaker, None);
        assert_eq!(runs[0].speaker_confidence, None);
        assert_eq!(runs[0].text, parents[0].text);
        assert_eq!((runs[0].start_sec, runs[0].end_sec), (Some(0.0), Some(2.0)));
    }

    #[test]
    fn single_word_uses_its_own_timing_without_inventing_a_text_boundary() {
        let parents = [parent("indivisible")];
        let turns = [
            turn(0, 1000, "A"),
            DiarizationTurn {
                speaker_ref: None,
                speaker_confidence: None,
                ..turn(1000, 2000, "unused")
            },
        ];
        for (start, end, expected_speaker) in [
            (1.0, 2.0, None),
            // If the word itself crosses the boundary, retain the ordinary
            // maximum labeled-overlap policy without splitting its text.
            (0.5, 1.5, Some("A")),
        ] {
            let timings = [vec![word("indivisible", start, end)]];
            let runs =
                build_word_timed_speaker_runs(&parents, Some(&timings), &turns, || Ok(())).unwrap();

            assert_eq!(runs.len(), 1);
            assert_eq!(runs[0].speaker.as_deref(), expected_speaker);
            assert_eq!(runs[0].text, parents[0].text);
            assert_eq!((runs[0].start_sec, runs[0].end_sec), (Some(0.0), Some(2.0)));
        }
    }

    #[test]
    fn overlapping_known_speakers_retain_deterministic_word_ownership() {
        let parents = [parent("early shared later")];
        let turns = [
            DiarizationTurn {
                overlap_suspected: true,
                ..turn(0, 1250, "A")
            },
            DiarizationTurn {
                overlap_suspected: true,
                ..turn(750, 2000, "B")
            },
        ];
        let timings = [vec![
            word("early", 0.0, 0.5),
            word("shared", 0.75, 1.25),
            word("later", 1.5, 2.0),
        ]];

        let runs =
            build_word_timed_speaker_runs(&parents, Some(&timings), &turns, || Ok(())).unwrap();

        assert_eq!(runs.len(), 2);
        // The shared word overlaps both turns equally; the existing
        // earliest-turn tie break still applies.
        assert_eq!(
            (runs[0].text.as_str(), runs[0].speaker.as_deref()),
            ("early shared", Some("A"))
        );
        assert_eq!(
            (runs[1].text.as_str(), runs[1].speaker.as_deref()),
            ("later", Some("B"))
        );
        assert_eq!(runs[0].end_sec, Some(1.25));
        assert_eq!(runs[1].start_sec, Some(1.5));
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

    #[test]
    fn coarse_fallback_observes_cancellation_before_and_after_building_runs() {
        use std::cell::Cell;

        use crate::error::FwError;

        let parents = [parent("retained sentence")];
        let turns = [turn(0, 2000, "A")];
        for cancel_at in [1, 2] {
            let checkpoints = Cell::new(0);
            let outcome = build_word_timed_speaker_runs(&parents, None, &turns, || {
                checkpoints.set(checkpoints.get() + 1);
                if checkpoints.get() == cancel_at {
                    Err(FwError::Cancelled("speaker run cancellation".to_owned()))
                } else {
                    Ok(())
                }
            });
            assert!(matches!(outcome, Err(FwError::Cancelled(_))));
            assert_eq!(checkpoints.get(), cancel_at);
        }
    }
}
