//! Attribute saved transcript segments against finalized activity on the listen sample clock.

use crate::listen_diarization::ListenDiarizationCoverage;
use crate::model::TranscriptionSegment;
use crate::sortformer_inference::{SORTFORMER_SAMPLE_RATE_HZ, SORTFORMER_SPEAKER_LANES};

struct Boundary {
    sample: u64,
    segment: usize,
    is_end: bool,
}

pub(super) struct LiveSpeakerLabels {
    boundaries: Vec<Boundary>,
    next: usize,
    /// Per lane, read the cumulative duration at the segment start and replace
    /// it with the difference at the end. Handles overlapping ASR segments too.
    durations: Vec<[u64; SORTFORMER_SPEAKER_LANES]>,
    preceding: [u64; SORTFORMER_SPEAKER_LANES],
}

fn sample_bounds(segment: &TranscriptionSegment) -> Option<(u64, u64)> {
    let sample = |time: f64| {
        let value = (time * SORTFORMER_SAMPLE_RATE_HZ as f64).round();
        (time >= 0.0 && value < u64::MAX as f64).then_some(value as u64)
    };
    let start = sample(segment.start_sec?)?;
    let end = sample(segment.end_sec?)?;
    (start < end).then_some((start, end))
}

impl LiveSpeakerLabels {
    pub(super) fn new(segments: &[TranscriptionSegment]) -> Self {
        let mut boundaries = Vec::new();
        for (index, segment) in segments.iter().enumerate() {
            if segment.speaker.is_none()
                && let Some((start, end)) = sample_bounds(segment)
            {
                boundaries.push(Boundary {
                    sample: start,
                    segment: index,
                    is_end: false,
                });
                boundaries.push(Boundary {
                    sample: end,
                    segment: index,
                    is_end: true,
                });
            }
        }
        boundaries.sort_unstable_by_key(|boundary| boundary.sample);
        Self {
            boundaries,
            next: 0,
            durations: vec![[0; SORTFORMER_SPEAKER_LANES]; segments.len()],
            preceding: [0; SORTFORMER_SPEAKER_LANES],
        }
    }

    /// Coverage has passed the producer's continuity and same-lane disjointness
    /// checks. Visit each ASR boundary once per lane without retaining turn history.
    pub(super) fn observe(&mut self, coverage: &ListenDiarizationCoverage) {
        let remaining = &self.boundaries[self.next..];
        let count = remaining.partition_point(|boundary| boundary.sample <= coverage.end_sample);
        for lane in 0..SORTFORMER_SPEAKER_LANES {
            let mut turns = coverage
                .turns
                .iter()
                .filter(|turn| turn.speaker == lane)
                .peekable();
            let mut completed = self.preceding[lane];
            for boundary in &remaining[..count] {
                while let Some(turn) = turns.next_if(|turn| turn.end_sample <= boundary.sample) {
                    completed += turn.end_sample - turn.start_sample;
                }
                let partial = turns
                    .peek()
                    .map_or(0, |turn| boundary.sample.saturating_sub(turn.start_sample));
                let total = completed + partial;
                let duration = &mut self.durations[boundary.segment][lane];
                *duration = if boundary.is_end {
                    total - *duration
                } else {
                    total
                };
            }
            self.preceding[lane] = completed
                + turns
                    .map(|turn| turn.end_sample - turn.start_sample)
                    .sum::<u64>();
        }
        self.next += count;
    }

    pub(super) fn apply(self, segments: &mut [TranscriptionSegment], finalized_end: u64) {
        for (segment, durations) in segments.iter_mut().zip(self.durations) {
            let Some((start, end)) = sample_bounds(segment) else {
                continue;
            };
            if segment.speaker.is_some() || end > finalized_end {
                continue;
            }
            let mut active = durations
                .into_iter()
                .enumerate()
                .filter(|(_, samples)| *samples > 0);
            let Some((lane, samples)) = active.next() else {
                continue;
            };
            // Same 70% minimum segment dominance as batch projection. The live
            // lane has no posterior or word alignment, so any rival vetoes attribution.
            if active.next().is_none() && u128::from(samples) * 10 >= u128::from(end - start) * 7 {
                segment.speaker = Some(format!("SPEAKER_{lane:02}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listen_diarization::ListenDiarizationTurn;

    fn segment(start: u64, end: u64) -> TranscriptionSegment {
        let rate = SORTFORMER_SAMPLE_RATE_HZ as f64;
        TranscriptionSegment {
            start_sec: Some(start as f64 / rate),
            end_sec: Some(end as f64 / rate),
            speaker: None,
            text: format!("unit {start}–{end}"),
            confidence: Some(0.8),
        }
    }

    fn coverage(
        revision: u64,
        start: u64,
        end: u64,
        turns: &[(u64, u64, usize)],
    ) -> ListenDiarizationCoverage {
        ListenDiarizationCoverage {
            revision,
            start_sample: start,
            end_sample: end,
            turns: turns
                .iter()
                .map(
                    |&(start_sample, end_sample, speaker)| ListenDiarizationTurn {
                        start_sample,
                        end_sample,
                        speaker,
                    },
                )
                .collect(),
        }
    }

    #[test]
    fn live_labels_use_only_final_unambiguous_evidence_across_updates() {
        let mut segments = vec![
            segment(10, 50),
            segment(0, 100),
            segment(50, 91),
            segment(125, 175),
            segment(125, 174),
            segment(230, 231),
            segment(228, 231),
            segment(201, 204),
            segment(229, 251),
            segment(5, 5),
            segment(15, 20),
            segment(10, 50),
        ];
        segments[10].start_sec = None;
        segments[11].speaker = Some("Reviewed".into());
        let original = segments.clone();
        let mut labels = LiveSpeakerLabels::new(&segments);
        for update in [
            coverage(1, 0, 50, &[(0, 50, 2)]),
            coverage(2, 50, 140, &[(50, 90, 2), (90, 91, 0), (125, 140, 1)]),
            coverage(3, 140, 250, &[(140, 159, 1), (220, 230, 1), (228, 231, 3)]),
        ] {
            labels.observe(&update);
        }
        labels.apply(&mut segments, 250);
        assert_eq!(
            segments
                .iter()
                .map(|s| s.speaker.as_deref())
                .collect::<Vec<_>>(),
            vec![
                Some("SPEAKER_02"),
                None,
                None,
                None,
                None,
                Some("SPEAKER_03"),
                None,
                None,
                None,
                None,
                None,
                Some("Reviewed"),
            ]
        );
        for (before, after) in original.iter().zip(segments.iter()) {
            assert_eq!(
                (
                    before.start_sec,
                    before.end_sec,
                    before.confidence,
                    &before.text
                ),
                (
                    after.start_sec,
                    after.end_sec,
                    after.confidence,
                    &after.text
                )
            );
        }
    }

    #[test]
    fn sample_sweep_matches_per_sample_oracle_for_every_subinterval() {
        let end = 64u64;
        let mut segments = Vec::new();
        // Deliberately enumerate ends first; stored ASR segments may overlap.
        for right in 1..=end + 1 {
            for left in 0..right {
                segments.push(segment(left, right));
            }
        }
        let mut labels = LiveSpeakerLabels::new(&segments);
        let mut activity = [[false; SORTFORMER_SPEAKER_LANES]; 64];
        for (revision, start) in (0..end).step_by(8).enumerate() {
            let mut turns = Vec::new();
            for t in start..start + 8 {
                for (lane, active) in activity[t as usize].iter_mut().enumerate() {
                    if match lane {
                        0 => t < 7 || (20..35).contains(&t),
                        1 => (25..27).contains(&t) || (42..59).contains(&t),
                        2 => t == 60,
                        _ => t == 61,
                    } {
                        turns.push((t, t + 1, lane));
                        *active = true;
                    }
                }
            }
            labels.observe(&coverage(revision as u64 + 1, start, start + 8, &turns));
        }
        labels.apply(&mut segments, end);
        for segment in segments {
            let (start, stop) = sample_bounds(&segment).unwrap();
            let mut expected = None;
            if stop <= end {
                let frames = &activity[start as usize..stop as usize];
                let mut active = (0..SORTFORMER_SPEAKER_LANES)
                    .filter(|&lane| frames.iter().any(|frame| frame[lane]));
                if let Some(lane) = active.next()
                    && active.next().is_none()
                    && 10 * frames.iter().filter(|frame| frame[lane]).count() >= 7 * frames.len()
                {
                    expected = Some(format!("SPEAKER_{lane:02}"));
                }
            }
            assert_eq!(segment.speaker, expected, "{start}..{stop}");
        }
    }
}
