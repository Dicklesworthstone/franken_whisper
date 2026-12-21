//! Regenerate live speaker activity and attributed exports within one read snapshot.

use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::path::Path;

use fsqlite_types::value::SqliteValue;
use serde_json::Value;

use super::{RunStore, listen_projection_error, live_speaker_labels::LiveSpeakerLabels};
use crate::error::{FwError, FwResult};
use crate::model::TranscriptionSegment;

impl RunStore {
    /// Called inside the transcript's read snapshot. Spool before publication so
    /// an invalid late event cannot replace an existing artifact.
    pub(super) fn prepare_live_speaker_export(
        &self,
        run_id: &str,
        rttm_prefix: Option<&Path>,
        label_segments: Option<&mut [TranscriptionSegment]>,
    ) -> FwResult<Option<File>> {
        let mut rttm = match rttm_prefix {
            Some(prefix) => Some((
                crate::export::rttm_recording_id(prefix)?,
                BufWriter::new(tempfile::tempfile()?),
            )),
            None => None,
        };
        let mut labels = label_segments.as_deref().map(LiveSpeakerLabels::new);
        let mut cursor = -1_i64;
        let mut coverage_end = 0;
        let mut revision = 0;
        let mut enabled = false;
        loop {
            let rows = self.connection.query_with_params(
                "SELECT seq, code, payload_json, stage, ts_rfc3339 FROM events WHERE run_id = ?1 AND seq > ?2 \
                 AND code IN ('listen.session_start', 'diarization.update') ORDER BY seq LIMIT 16",
                &[SqliteValue::Text(run_id.to_owned().into()), SqliteValue::Integer(cursor)],
            ).map_err(|error| FwError::Storage(error.to_string()))?;
            if rows.is_empty() {
                break;
            }
            for row in rows {
                let seq = row
                    .get(0)
                    .and_then(SqliteValue::as_integer)
                    .filter(|seq| *seq > cursor)
                    .ok_or_else(|| {
                        listen_projection_error(cursor, "invalid speaker event sequence")
                    })?;
                let code = row
                    .get(1)
                    .and_then(SqliteValue::as_text)
                    .ok_or_else(|| listen_projection_error(seq, "missing speaker event code"))?;
                let payload = row
                    .get(2)
                    .and_then(SqliteValue::as_text)
                    .ok_or_else(|| listen_projection_error(seq, "missing speaker event payload"))?;
                let event: Value = serde_json::from_str(payload)
                    .map_err(|_| listen_projection_error(seq, "invalid speaker event payload"))?;
                if row.get(3).and_then(SqliteValue::as_text) != Some("listen")
                    || row.get(4).and_then(SqliteValue::as_text) != event["ts"].as_str()
                    || event["run_id"].as_str() != Some(run_id)
                    || event["event"].as_str() != Some(code)
                    || event["seq"].as_i64() != Some(seq)
                {
                    return Err(listen_projection_error(
                        seq,
                        "speaker event does not match its stored row",
                    ));
                }
                if code == "listen.session_start" {
                    if cursor >= 0 {
                        return Err(listen_projection_error(
                            seq,
                            "unexpected second listen session start",
                        ));
                    }
                    enabled = event["diarization"].is_object();
                } else {
                    if !enabled {
                        return Err(listen_projection_error(
                            seq,
                            "speaker update without an enabled session",
                        ));
                    }
                    let coverage = crate::robot::parse_listen_diarization_update(&event)
                        .map_err(|error| listen_projection_error(seq, &error))?;
                    coverage
                        .validate_after(coverage_end, revision)
                        .map_err(|error| listen_projection_error(seq, &error.to_string()))?;
                    if let Some(labels) = &mut labels {
                        labels.observe(&coverage);
                    }
                    if let Some((recording, writer)) = &mut rttm {
                        for turn in &coverage.turns {
                            writeln!(
                                writer,
                                "SPEAKER {recording} 1 {} {} <NA> <NA> SPEAKER_{:02} <NA> <NA>",
                                sample_seconds(turn.start_sample),
                                sample_seconds(turn.end_sample - turn.start_sample),
                                turn.speaker,
                            )?;
                        }
                    }
                    revision = coverage.revision;
                    coverage_end = coverage.end_sample;
                }
                cursor = seq;
            }
        }
        if revision == 0 {
            return Err(FwError::InvalidRequest(
                "live speaker export requires a finalized diarization.update from the saved session".into(),
            ));
        }
        if let (Some(labels), Some(segments)) = (labels, label_segments) {
            labels.apply(segments, coverage_end);
        }
        rttm.map(|(_, writer)| {
            let mut file = writer.into_inner().map_err(|error| error.into_error())?;
            file.rewind()?;
            Ok(file)
        })
        .transpose()
    }
}

/// At 16 kHz one sample is exactly 0.0000625 s. Keep integer arithmetic on
/// both sides of the decimal point, including for very long recordings.
fn sample_seconds(sample: u64) -> String {
    const RATE: u64 = crate::sortformer_inference::SORTFORMER_SAMPLE_RATE_HZ as u64;
    const { assert!(10_000_000 % RATE == 0) };
    format!(
        "{}.{:07}",
        sample / RATE,
        (sample % RATE) * (10_000_000 / RATE)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listen_diarization::{ListenDiarizationCoverage, ListenDiarizationTurn};
    use crate::model::OutputFormat;
    use crate::storage::{ListenEventRow, ListenRunOpen, ListenSegmentRow};
    use serde_json::json;

    #[test]
    fn persisted_live_rttm_exports_finalized_sample_clock_through_multiple_pages() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("live.sqlite3");
        let store = RunStore::open(&db).unwrap();
        let prefix = dir.path().join("session 1");
        let rttm = dir.path().join("session 1.rttm");
        let txt = dir.path().join("session 1.txt");
        let run = "test-live";
        let ts = "2026-08-27T12:00:00Z";
        store
            .listen_open_run(&ListenRunOpen {
                run_id: run,
                input_path: "stdin-pcm",
                started_at_rfc3339: ts,
                request_json: "{}",
            })
            .unwrap();
        let append = |seq: u64, event: Value| {
            let row = ListenEventRow {
                seq,
                ts_rfc3339: ts.to_owned(),
                code: event["event"].as_str().unwrap().to_owned(),
                payload_json: event.to_string(),
            };
            store
                .listen_flush_utterance(run, &[], &[row], "", ts)
                .unwrap();
        };
        let formats = [OutputFormat::Txt, OutputFormat::Rttm];
        std::fs::write(&txt, "existing").unwrap();
        std::fs::write(&rttm, "existing").unwrap();
        append(
            0,
            json!({"event":"listen.session_start","seq":0,"ts":ts,"run_id":run,"diarization":{}}),
        );
        assert!(store.export_run_artifacts(run, &formats, &prefix).is_err());
        assert_eq!(std::fs::read_to_string(&txt).unwrap(), "existing");
        let update = |seq: u64, revision: u64, turns| {
            crate::robot::listen_diarization_update_value(
                run,
                seq,
                ts,
                &ListenDiarizationCoverage {
                    revision,
                    start_sample: (revision - 1) * 16,
                    end_sample: revision * 16,
                    turns,
                },
            )
        };
        append(1, update(1, 1, vec![]));
        store
            .export_run_artifacts(run, &formats, &prefix)
            .unwrap()
            .unwrap();
        assert_eq!(std::fs::read(&rttm).unwrap(), b"");
        for seq in 2..=16 {
            append(seq, update(seq, seq, vec![]));
        }
        let turns = vec![
            ListenDiarizationTurn {
                start_sample: 256,
                end_sample: 265,
                speaker: 1,
            },
            ListenDiarizationTurn {
                start_sample: 257,
                end_sample: 258,
                speaker: 0,
            },
        ];
        append(17, update(17, 17, turns));
        let paths = store
            .export_run_artifacts(run, &formats, &prefix)
            .unwrap()
            .unwrap();
        assert_eq!(paths, vec![txt.clone(), rttm.clone()]);
        let expected = concat!(
            "SPEAKER session%201 1 0.0160000 0.0005625 <NA> <NA> SPEAKER_01 <NA> <NA>\n",
            "SPEAKER session%201 1 0.0160625 0.0000625 <NA> <NA> SPEAKER_00 <NA> <NA>\n",
        );
        assert_eq!(std::fs::read_to_string(&rttm).unwrap(), expected);
        let segment = ListenSegmentRow {
            idx: 0,
            start_sec: 258.0 / 16_000.0,
            end_sec: 265.0 / 16_000.0,
            text: "one voice".into(),
            confidence: Some(0.8),
        };
        store
            .listen_flush_utterance(run, &[segment], &[], "one voice", ts)
            .unwrap();
        let formats = [OutputFormat::Txt, OutputFormat::Vtt, OutputFormat::Rttm];
        store
            .export_run_artifacts_with_speakers(run, &formats, &prefix, true, &[])
            .unwrap()
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(&txt).unwrap(),
            "[SPEAKER_01] one voice\n"
        );
        assert!(
            std::fs::read_to_string(prefix.with_extension("vtt"))
                .unwrap()
                .contains("<v SPEAKER_01>one voice")
        );
        assert_eq!(std::fs::read_to_string(&rttm).unwrap(), expected);
        assert!(
            store.load_export_result(run).unwrap().unwrap().segments[0]
                .speaker
                .is_none()
        );
        let names = [("SPEAKER_01".to_owned(), "Ann".to_owned())];
        store
            .export_run_artifacts_with_speakers(run, &[OutputFormat::Txt], &prefix, true, &names)
            .unwrap()
            .unwrap();
        assert_eq!(std::fs::read_to_string(&txt).unwrap(), "[Ann] one voice\n");
        store
            .export_run_artifacts(run, &[OutputFormat::Txt], &prefix)
            .unwrap()
            .unwrap();
        assert_eq!(std::fs::read_to_string(&txt).unwrap(), "one voice\n");
        std::fs::write(&txt, "untouched").unwrap();
        // A skipped revision beyond page one must fail the entire artifact set.
        append(18, update(18, 19, vec![]));
        assert!(store.export_run_artifacts(run, &formats, &prefix).is_err());
        assert!(
            store
                .export_run_artifacts_with_speakers(run, &[OutputFormat::Txt], &prefix, true, &[])
                .is_err()
        );
        assert_eq!(std::fs::read_to_string(rttm).unwrap(), expected);
        assert_eq!(std::fs::read_to_string(txt).unwrap(), "untouched");
    }
}
