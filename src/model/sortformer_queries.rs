//! Agent confirmations for two-speaker regions in the four-lane Sortformer timeline.
use super::{
    DiarizationTurn, KnownSpeakerPolicy, MAX_SPEAKER_QUERIES, SpeakerAttributionQuery,
    SpeakerAttributionQueryReason, speaker_attribution_query_sha256,
};

/// Sweep validated, time-ordered turns. Each candidate covers exactly two active
/// lanes, with both turns marked as overlapping. A third lane, an unmarked
/// interval or a gap ends the candidate. Adjacent subdivisions of the same
/// pair produce one question.
pub(crate) fn overlap_queries<E>(
    turns: &[DiarizationTurn],
    input_sha256: &str,
    checkpoint: impl Fn() -> Result<(), E>,
) -> Result<Vec<SpeakerAttributionQuery>, E> {
    let mut pending = turns.iter().peekable();
    let mut active: Vec<&DiarizationTurn> = Vec::with_capacity(4);
    let mut queries = Vec::<SpeakerAttributionQuery>::new();
    let mut start = pending.peek().map(|turn| turn.start_ms);
    let mut steps = 0usize;
    while let Some(start_ms) = start {
        if steps.is_multiple_of(1_024) {
            checkpoint()?;
        }
        steps += 1;
        active.retain(|turn| turn.end_ms > start_ms);
        while let Some(turn) = pending.next_if(|turn| turn.start_ms == start_ms) {
            active.push(turn);
        }
        start = active
            .iter()
            .map(|turn| turn.end_ms)
            .chain(pending.peek().map(|turn| turn.start_ms))
            .min();
        let Some(end_ms) = start else { break };
        let [a, b] = active.as_slice() else { continue };
        if !a.overlap_suspected
            || !b.overlap_suspected
            || a.hard_hint_attributed
            || b.hard_hint_attributed
        {
            continue;
        }
        let (Some(a), Some(b)) = (a.speaker_ref.as_deref(), b.speaker_ref.as_deref()) else {
            continue;
        };
        let pair = [a.min(b), a.max(b)];
        if let Some(last) = queries.last_mut()
            && last.end_ms == start_ms
            && last.candidate_speaker_refs == pair
        {
            last.end_ms = end_ms;
        } else if queries.len() < MAX_SPEAKER_QUERIES {
            queries.push(SpeakerAttributionQuery {
                query_id_sha256: String::new(),
                start_ms,
                end_ms,
                candidate_speaker_refs: pair.map(str::to_owned).into(),
                reason: SpeakerAttributionQueryReason::OverlapAmbiguity,
                suggested_policy: KnownSpeakerPolicy::SoftEnrollment,
            });
        } else {
            break;
        }
    }
    for query in &mut queries {
        query.query_id_sha256 = speaker_attribution_query_sha256(input_sha256, query);
    }
    Ok(queries)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lane(start_ms: u64, end_ms: u64, label: &str) -> DiarizationTurn {
        DiarizationTurn {
            start_ms,
            end_ms,
            speaker_ref: Some(label.to_owned()),
            speaker_confidence: Some(0.75),
            change_confidence: None,
            overlap_suspected: true,
            hard_hint_attributed: false,
        }
    }

    #[test]
    fn split_turns_merge_only_while_exactly_two_lanes_share_time() {
        let turns = [
            lane(0, 900, "b"),
            lane(100, 200, "a"),
            lane(200, 800, "a"),
            lane(300, 500, "c"),
            lane(800, 880, "d"),
            lane(900, 1_000, "a"),
        ];
        let digest = "1".repeat(64);
        let queries = overlap_queries(&turns, &digest, || Ok::<(), ()>(())).unwrap();
        let actual: Vec<_> = queries
            .iter()
            .map(|q| {
                (
                    q.start_ms,
                    q.end_ms,
                    q.candidate_speaker_refs[0].as_str(),
                    q.candidate_speaker_refs[1].as_str(),
                )
            })
            .collect();
        assert_eq!(
            actual,
            [
                (100, 300, "a", "b"),
                (500, 800, "a", "b"),
                (800, 880, "b", "d")
            ]
        );
        for query in &queries {
            assert_eq!(
                query.reason,
                SpeakerAttributionQueryReason::OverlapAmbiguity
            );
            assert_eq!(query.suggested_policy, KnownSpeakerPolicy::SoftEnrollment);
            assert_eq!(
                query.query_id_sha256,
                speaker_attribution_query_sha256(&digest, query)
            );
            assert_ne!(
                query.query_id_sha256,
                speaker_attribution_query_sha256(&"2".repeat(64), query)
            );
        }
    }

    #[test]
    fn touching_turns_and_an_isolated_overlap_marker_do_not_prompt() {
        let turns = [lane(100, 200, "a"), lane(200, 300, "b")];
        assert!(
            overlap_queries(&turns, "", || Ok::<(), ()>(()))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn budget_and_cancellation_apply_to_the_timeline_sweep() {
        let mut turns = vec![lane(0, 10_000, "a")];
        for i in 1..=34 {
            turns.push(lane(i * 100, i * 100 + 80, "b"));
        }
        let queries = overlap_queries(&turns, "", || Ok::<(), ()>(())).unwrap();
        assert_eq!(queries.len(), MAX_SPEAKER_QUERIES);
        assert_eq!(queries.last().unwrap().end_ms, 3_280);
        assert_eq!(
            overlap_queries(&turns, "", || Err("cancelled")),
            Err("cancelled")
        );
    }
}
