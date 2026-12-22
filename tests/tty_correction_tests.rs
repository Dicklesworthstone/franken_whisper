//! Tests for TTY transcript correction control frames (bd-qlt.16).
//!
//! These tests cover the wire-format serialization, conversion, and emission
//! of `TranscriptSegmentCompact` and the transcript-related `TtyControlFrame`
//! variants (`TranscriptPartial`, `TranscriptRetract`, `TranscriptCorrect`).
//! No TUI feature gate required.

#![forbid(unsafe_code)]

use franken_whisper::model::TranscriptionSegment;
use franken_whisper::speculation::CorrectionEvent;
use franken_whisper::tty_audio::{
    ListenFrameWriter, SessionCloseReason, TRANSCRIPT_PROTOCOL_VERSION, TranscriptSegmentCompact,
    TtyControlFrame, decode_listen_frames_to_writer, emit_tty_transcript_correct,
    emit_tty_transcript_partial, emit_tty_transcript_retract,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn make_seg(text: &str, start: f64, end: f64, conf: f64) -> TranscriptionSegment {
    TranscriptionSegment {
        start_sec: Some(start),
        end_sec: Some(end),
        text: text.to_owned(),
        speaker: None,
        confidence: Some(conf),
    }
}

fn make_compact(text: &str, start: f64, end: f64, conf: f64) -> TranscriptSegmentCompact {
    TranscriptSegmentCompact {
        s: Some(start),
        e: Some(end),
        t: text.to_owned(),
        sp: None,
        c: Some(conf),
    }
}

fn listen_relay_events() -> Vec<serde_json::Value> {
    use franken_whisper::robot::{self, ListenSessionInfo, ListenSessionStats, UtteranceEndReason};

    let info = ListenSessionInfo {
        source: "file-replay".to_owned(),
        capture_backend: "none".to_owned(),
        device: "fixture".to_owned(),
        sample_rate_hz: 16_000,
        fast_model: "tiny.en".to_owned(),
        quality_model: Some("quality".to_owned()),
        diarization: Some(franken_whisper::listen_diarization::ListenDiarizationInfo::default()),
        policy: "alignatt".to_owned(),
        step_ms: 300,
        partials: true,
        vad: serde_json::json!({"enabled": true}),
    };
    let text = "Hello, \"world\".\nÇa va?";
    let mut partial =
        robot::transcript_partial_value("relay-run", 2, "t2", &make_seg("Hello", 0.0, 0.5, 0.875));
    partial["utterance_id"] = serde_json::json!(1);
    vec![
        robot::listen_session_start_value("relay-run", 0, "t0", &info),
        robot::speech_started_value("relay-run", 1, "t1", 1, 0.0),
        partial,
        robot::transcript_delta_value(
            "relay-run",
            3,
            "t3",
            1,
            text,
            0.0,
            1.0,
            9,
            Some(0.9123456789012345),
        ),
        robot::utterance_end_value(
            "relay-run",
            4,
            "t4",
            1,
            UtteranceEndReason::Endpoint,
            0.0,
            1.0,
            text,
            1,
        ),
        robot::listen_transcript_confirm_value(
            "relay-run",
            5,
            "t5",
            1,
            "quality",
            0.0,
            0.01,
            0,
            100,
        ),
        robot::speech_started_value("relay-run", 6, "t6", 2, 1.0),
        robot::transcript_delta_value("relay-run", 7, "t7", 2, "Next word.", 1.0, 2.0, 3, None),
        robot::utterance_end_value(
            "relay-run",
            8,
            "t8",
            2,
            UtteranceEndReason::SessionEnd,
            1.0,
            2.0,
            "Next word.",
            1,
        ),
        robot::listen_transcript_correct_value(
            "relay-run",
            9,
            "t9",
            2,
            1,
            &[make_seg("Next words.", 1.0, 2.0, 0.875)],
            "quality",
            0.5,
            0.02,
            1,
            120,
        ),
        robot::listen_warning_value(
            "relay-run",
            10,
            "t10",
            "test_fixture",
            serde_json::json!({"extra": ["preserved", null]}),
        ),
        robot::listen_diarization_update_value(
            "relay-run",
            11,
            "t11",
            &franken_whisper::listen_diarization::ListenDiarizationCoverage {
                revision: 1,
                start_sample: 0,
                end_sample: 32_000,
                turns: vec![
                    franken_whisper::listen_diarization::ListenDiarizationTurn {
                        start_sample: 0,
                        end_sample: 24_000,
                        speaker: 0,
                    },
                    franken_whisper::listen_diarization::ListenDiarizationTurn {
                        start_sample: 16_000,
                        end_sample: 32_000,
                        speaker: 1,
                    },
                ],
            },
        ),
        robot::listen_session_stats_value(
            "relay-run",
            12,
            "t12",
            &ListenSessionStats {
                deltas: 2,
                utterances: 2,
                confirmations_emitted: 1,
                corrections_emitted: 1,
                ..ListenSessionStats::default()
            },
            true,
        ),
    ]
}

fn encode_listen_events(events: &[serde_json::Value], reason: SessionCloseReason) -> Vec<u8> {
    let mut wire = Vec::new();
    let mut encoder =
        ListenFrameWriter::new(&mut wire, TRANSCRIPT_PROTOCOL_VERSION).expect("open v2 relay");
    for event in events {
        encoder.emit_event(event.clone()).expect("write event");
    }
    encoder.finish(reason).expect("close relay");
    wire
}

fn wire_values(bytes: &[u8]) -> Vec<serde_json::Value> {
    std::str::from_utf8(bytes)
        .expect("UTF-8 NDJSON")
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSON frame"))
        .collect()
}

fn wire_bytes(frames: &[serde_json::Value]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for frame in frames {
        serde_json::to_writer(&mut bytes, frame).expect("frame");
        bytes.push(b'\n');
    }
    bytes
}

#[test]
fn listen_relay_round_trip_preserves_the_shared_stream_contract() {
    use franken_whisper::robot::{NdjsonStreamValidator, StreamOutcome};

    let events = listen_relay_events();
    NdjsonStreamValidator::new(StreamOutcome::Success)
        .validate(&events)
        .expect("source fixture must satisfy the real listen contract");
    let wire = encode_listen_events(&events, SessionCloseReason::Normal);
    let mut restored = Vec::new();
    assert_eq!(
        decode_listen_frames_to_writer(&mut wire.as_slice(), &mut restored).expect("decode relay"),
        SessionCloseReason::Normal
    );
    let restored = wire_values(&restored);
    assert_eq!(
        restored, events,
        "every payload, sequence and timestamp is lossless"
    );
    NdjsonStreamValidator::new(StreamOutcome::Success)
        .validate(&restored)
        .expect("restored commits, utterances and quality verdicts must validate");
}

#[test]
fn listen_relay_digest_uses_recursive_key_order_independent_of_serde_features() {
    use sha2::{Digest, Sha256};

    // The unsorted input also exercises receivers built with preserve_order.
    // This digest is specified independently of the sender implementation.
    let input = r#"{"schema_version":"1.1.0","event":"run_error","message":"error","code":"FW-INVALID-REQUEST","detail":{"z":2,"a":[{"z":true,"a":null}]}}"#;
    let canonical = r#"{"code":"FW-INVALID-REQUEST","detail":{"a":[{"a":null,"z":true}],"z":2},"event":"run_error","message":"error","schema_version":"1.1.0"}"#;
    let digest = franken_whisper::hex_lower(&Sha256::digest(canonical.as_bytes()));
    let event: serde_json::Value = serde_json::from_str(input).expect("unsorted event");
    let wire = encode_listen_events(std::slice::from_ref(&event), SessionCloseReason::Error);
    let mut frames = wire_values(&wire);
    assert_eq!(frames[1]["payload_sha256"], digest);

    frames[1]["event"] = event.clone();
    let wire = wire_bytes(&frames);
    let mut restored = Vec::new();
    decode_listen_frames_to_writer(&mut wire.as_slice(), &mut restored)
        .expect("receiver canonicalizes independently of input key order");
    assert_eq!(wire_values(&restored), [event]);
}

#[test]
fn listen_relay_rejects_loss_duplicates_corruption_and_incomplete_closure() {
    let wire = encode_listen_events(&listen_relay_events(), SessionCloseReason::Normal);
    let original = wire_values(&wire);
    let mut cases = Vec::new();

    let mut dropped = original.clone();
    dropped.remove(3);
    cases.push(("missing frame", dropped, "sequence mismatch"));

    let mut duplicate = original.clone();
    duplicate.insert(3, duplicate[3].clone());
    cases.push(("duplicate frame", duplicate, "sequence mismatch"));

    let mut corrupt = original.clone();
    corrupt[4]["event"]["text"] = serde_json::json!("changed in transit");
    cases.push(("corrupt payload", corrupt, "SHA-256 mismatch"));

    let mut no_close = original.clone();
    no_close.pop();
    cases.push(("truncated session", no_close, "without session_close"));

    let mut bad_close = original.clone();
    bad_close.last_mut().expect("close")["last_data_seq"] = serde_json::json!(999);
    cases.push(("incorrect close sequence", bad_close, "does not match"));

    let mut false_error = original.clone();
    false_error.last_mut().expect("close")["reason"] = serde_json::json!("error");
    cases.push((
        "incorrect close reason",
        false_error,
        "matching final stats or run_error",
    ));

    let mut post_close = original.clone();
    post_close.push(original[1].clone());
    cases.push(("post-close event", post_close, "after session_close"));

    let mut no_handshake = original.clone();
    no_handshake.remove(0);
    cases.push((
        "missing handshake",
        no_handshake,
        "negotiated tty protocol version 2",
    ));

    let mut v1 = original.clone();
    v1[0]["min_version"] = serde_json::json!(1);
    v1[0]["max_version"] = serde_json::json!(1);
    cases.push(("v1 transcript", v1, "negotiated tty protocol version 2"));

    let mut ack_mismatch = original;
    ack_mismatch.insert(
        1,
        serde_json::json!({
            "frame_type": "handshake_ack",
            "negotiated_version": 1,
            "negotiated_codec": "listen-events+json",
        }),
    );
    cases.push(("mismatched acknowledgment", ack_mismatch, "handshake_ack"));

    for (name, frames, expected) in cases {
        let bytes = wire_bytes(&frames);
        let error =
            decode_listen_frames_to_writer(&mut bytes.as_slice(), &mut Vec::new()).expect_err(name);
        assert!(error.to_string().contains(expected), "{name}: {error}");
    }
}

#[test]
fn listen_relay_preserves_remote_errors_cancellation_and_version_selection() {
    use franken_whisper::robot::ROBOT_SCHEMA_VERSION;
    use franken_whisper::tty_audio::negotiate_version;

    assert_eq!(negotiate_version(1, 2, 1, 1).expect("v1 peer"), 1);
    let mut untouched = Vec::new();
    assert!(ListenFrameWriter::new(&mut untouched, 1).is_err());
    assert!(untouched.is_empty(), "v1 refusal must precede all output");
    assert_eq!(negotiate_version(1, 2, 1, 2).expect("v2 peers"), 2);

    let error = serde_json::json!({
        "event": "run_error", "schema_version": ROBOT_SCHEMA_VERSION,
        "code": "FW-MISSING-ARTIFACT", "message": "model unavailable",
    });
    let wire = encode_listen_events(std::slice::from_ref(&error), SessionCloseReason::Error);
    let mut restored = Vec::new();
    assert_eq!(
        decode_listen_frames_to_writer(&mut wire.as_slice(), &mut restored)
            .expect("remote error frame"),
        SessionCloseReason::Error
    );
    assert_eq!(wire_values(&restored), [error]);

    let wire = encode_listen_events(&listen_relay_events(), SessionCloseReason::PeerRequested);
    assert_eq!(
        decode_listen_frames_to_writer(&mut wire.as_slice(), &mut Vec::new())
            .expect("cancelled session"),
        SessionCloseReason::PeerRequested
    );
}

#[test]
fn listen_relay_bounds_untrusted_frame_reads_and_never_closes_without_a_terminal() {
    let oversized = vec![b'x'; 1024 * 1024 + 1];
    let mut output = Vec::new();
    let error = decode_listen_frames_to_writer(&mut oversized.as_slice(), &mut output)
        .expect_err("untrusted line is bounded before parsing");
    assert!(error.to_string().contains("1 MiB"));
    assert!(output.is_empty());

    let mut wire = Vec::new();
    let mut encoder = ListenFrameWriter::new(&mut wire, 2).expect("encoder");
    encoder
        .emit_event(listen_relay_events()[0].clone())
        .expect("start");
    assert!(encoder.finish(SessionCloseReason::Normal).is_err());
}

#[test]
fn listen_relay_flushes_the_first_event_before_reading_the_rest_of_the_session() {
    use std::cell::Cell;
    use std::io::{Cursor, Read, Write};
    use std::rc::Rc;

    struct GatedInput {
        first: Cursor<Vec<u8>>,
        rest: Cursor<Vec<u8>>,
        event_flushed: Rc<Cell<bool>>,
    }
    impl Read for GatedInput {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let count = self.first.read(buf)?;
            if count != 0 {
                return Ok(count);
            }
            assert!(
                self.event_flushed.get(),
                "receiver buffered the live event until EOF"
            );
            self.rest.read(buf)
        }
    }
    struct ObservedOutput {
        bytes: Vec<u8>,
        event_flushed: Rc<Cell<bool>>,
    }
    impl Write for ObservedOutput {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.event_flushed.set(!self.bytes.is_empty());
            Ok(())
        }
    }

    let events = listen_relay_events();
    let frames = wire_values(&encode_listen_events(&events, SessionCloseReason::Normal));
    let event_flushed = Rc::new(Cell::new(false));
    let mut input = GatedInput {
        first: Cursor::new(wire_bytes(&frames[..2])),
        rest: Cursor::new(wire_bytes(&frames[2..])),
        event_flushed: Rc::clone(&event_flushed),
    };
    let mut output = ObservedOutput {
        bytes: Vec::new(),
        event_flushed,
    };
    decode_listen_frames_to_writer(&mut input, &mut output).expect("streaming relay");
    assert_eq!(wire_values(&output.bytes), events);
}

// ---------------------------------------------------------------------------
// 1-5: TranscriptSegmentCompact tests
// ---------------------------------------------------------------------------

#[test]
fn compact_segment_from_model_segment() {
    let seg = make_seg("hello world", 0.0, 1.0, 0.75);
    let compact = TranscriptSegmentCompact::from(&seg);
    assert_eq!(compact.t, "hello world");
    assert_eq!(compact.s, Some(0.0));
    assert_eq!(compact.e, Some(1.0));
    assert_eq!(compact.c, Some(0.75));
    assert_eq!(compact.sp, None);
}

#[test]
fn compact_segment_preserves_text() {
    let seg = TranscriptionSegment {
        start_sec: Some(0.25),
        end_sec: Some(0.5),
        text: "Le texte en fran\u{00e7}ais".to_owned(),
        speaker: Some("Alice".to_owned()),
        confidence: Some(0.875),
    };
    let compact = TranscriptSegmentCompact::from(&seg);
    assert_eq!(compact.t, "Le texte en fran\u{00e7}ais");
    assert_eq!(compact.sp, Some("Alice".to_owned()));
}

#[test]
fn compact_segment_preserves_timestamps() {
    let seg = make_seg("ts", 0.125, 2.5, 0.5);
    let compact = TranscriptSegmentCompact::from(&seg);
    assert_eq!(compact.s, Some(0.125));
    assert_eq!(compact.e, Some(2.5));
}

#[test]
fn compact_segment_preserves_confidence() {
    let seg = make_seg("conf", 0.0, 1.0, 0.25);
    let compact = TranscriptSegmentCompact::from(&seg);
    assert_eq!(compact.c, Some(0.25));
}

#[test]
fn compact_segment_serde_round_trip() {
    let original = make_compact("round trip", 0.5, 1.5, 0.75);
    let json = serde_json::to_string(&original).expect("serialize");
    let restored: TranscriptSegmentCompact = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(restored.t, original.t);
    assert_eq!(restored.s, original.s);
    assert_eq!(restored.e, original.e);
    assert_eq!(restored.c, original.c);
    assert_eq!(restored.sp, original.sp);
}

// ---------------------------------------------------------------------------
// 6-8: TtyControlFrame transcript variant serde round-trips
// ---------------------------------------------------------------------------

#[test]
fn transcript_partial_serde_round_trip() {
    let frame = TtyControlFrame::TranscriptPartial {
        seq: 42,
        window_id: 7,
        segments: vec![make_compact("partial", 0.0, 0.5, 0.75)],
        model_id: "fast-v1".to_owned(),
        speculative: true,
    };
    let json = serde_json::to_string(&frame).expect("serialize");
    let restored: TtyControlFrame = serde_json::from_str(&json).expect("deserialize");
    if let TtyControlFrame::TranscriptPartial {
        seq,
        window_id,
        segments,
        model_id,
        speculative,
    } = restored
    {
        assert_eq!(seq, 42);
        assert_eq!(window_id, 7);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].t, "partial");
        assert_eq!(model_id, "fast-v1");
        assert!(speculative);
    } else {
        panic!("expected TranscriptPartial variant");
    }
}

#[test]
fn transcript_retract_serde_round_trip() {
    let frame = TtyControlFrame::TranscriptRetract {
        retracted_seq: 42,
        window_id: 7,
        reason: "quality model disagreed".to_owned(),
    };
    let json = serde_json::to_string(&frame).expect("serialize");
    let restored: TtyControlFrame = serde_json::from_str(&json).expect("deserialize");
    if let TtyControlFrame::TranscriptRetract {
        retracted_seq,
        window_id,
        reason,
    } = restored
    {
        assert_eq!(retracted_seq, 42);
        assert_eq!(window_id, 7);
        assert_eq!(reason, "quality model disagreed");
    } else {
        panic!("expected TranscriptRetract variant");
    }
}

#[test]
fn transcript_correct_serde_round_trip() {
    let frame = TtyControlFrame::TranscriptCorrect {
        correction_id: 10,
        replaces_seq: 42,
        window_id: 7,
        segments: vec![make_compact("corrected text", 0.0, 1.0, 0.875)],
        model_id: "quality-v2".to_owned(),
        drift_wer: 0.25,
    };
    let json = serde_json::to_string(&frame).expect("serialize");
    let restored: TtyControlFrame = serde_json::from_str(&json).expect("deserialize");
    if let TtyControlFrame::TranscriptCorrect {
        correction_id,
        replaces_seq,
        window_id,
        segments,
        model_id,
        drift_wer,
    } = restored
    {
        assert_eq!(correction_id, 10);
        assert_eq!(replaces_seq, 42);
        assert_eq!(window_id, 7);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].t, "corrected text");
        assert_eq!(model_id, "quality-v2");
        assert_eq!(drift_wer, 0.25);
    } else {
        panic!("expected TranscriptCorrect variant");
    }
}

// ---------------------------------------------------------------------------
// 9-11: type field checks
// ---------------------------------------------------------------------------

#[test]
fn transcript_partial_has_type_field() {
    let frame = TtyControlFrame::TranscriptPartial {
        seq: 1,
        window_id: 0,
        segments: vec![],
        model_id: "m".to_owned(),
        speculative: false,
    };
    let val: serde_json::Value = serde_json::to_value(&frame).expect("to_value");
    assert_eq!(val["frame_type"], "transcript_partial");
}

#[test]
fn transcript_retract_has_type_field() {
    let frame = TtyControlFrame::TranscriptRetract {
        retracted_seq: 1,
        window_id: 0,
        reason: "r".to_owned(),
    };
    let val: serde_json::Value = serde_json::to_value(&frame).expect("to_value");
    assert_eq!(val["frame_type"], "transcript_retract");
}

#[test]
fn transcript_correct_has_type_field() {
    let frame = TtyControlFrame::TranscriptCorrect {
        correction_id: 1,
        replaces_seq: 0,
        window_id: 0,
        segments: vec![],
        model_id: "m".to_owned(),
        drift_wer: 0.0,
    };
    let val: serde_json::Value = serde_json::to_value(&frame).expect("to_value");
    assert_eq!(val["frame_type"], "transcript_correct");
}

// ---------------------------------------------------------------------------
// 12: wire format validity
// ---------------------------------------------------------------------------

#[test]
fn transcript_frames_are_valid_json() {
    let frames: Vec<TtyControlFrame> = vec![
        TtyControlFrame::TranscriptPartial {
            seq: 1,
            window_id: 0,
            segments: vec![make_compact("a", 0.0, 0.5, 0.75)],
            model_id: "fast".to_owned(),
            speculative: true,
        },
        TtyControlFrame::TranscriptRetract {
            retracted_seq: 1,
            window_id: 0,
            reason: "wer too high".to_owned(),
        },
        TtyControlFrame::TranscriptCorrect {
            correction_id: 1,
            replaces_seq: 1,
            window_id: 0,
            segments: vec![make_compact("b", 0.0, 0.5, 0.875)],
            model_id: "quality".to_owned(),
            drift_wer: 0.125,
        },
    ];
    for frame in &frames {
        let json_str = serde_json::to_string(frame).expect("serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
        assert!(parsed.is_object(), "frame should serialize as JSON object");
    }
}

// ---------------------------------------------------------------------------
// 13: compact segment uses short field names
// ---------------------------------------------------------------------------

#[test]
fn compact_segment_uses_short_field_names() {
    let seg = make_compact("test", 0.25, 0.75, 0.5);
    let val: serde_json::Value = serde_json::to_value(&seg).expect("to_value");
    let obj = val.as_object().expect("should be object");
    assert!(
        obj.contains_key("s"),
        "expected short field name 's' for start"
    );
    assert!(
        obj.contains_key("e"),
        "expected short field name 'e' for end"
    );
    assert!(
        obj.contains_key("t"),
        "expected short field name 't' for text"
    );
    assert!(
        obj.contains_key("c"),
        "expected short field name 'c' for confidence"
    );
    // Long names must NOT appear.
    assert!(
        !obj.contains_key("start"),
        "unexpected long field name 'start'"
    );
    assert!(!obj.contains_key("end"), "unexpected long field name 'end'");
    assert!(
        !obj.contains_key("text"),
        "unexpected long field name 'text'"
    );
    assert!(
        !obj.contains_key("confidence"),
        "unexpected long field name 'confidence'"
    );
}

// ---------------------------------------------------------------------------
// 14: protocol version
// ---------------------------------------------------------------------------

#[test]
fn protocol_version_is_2() {
    assert_eq!(TRANSCRIPT_PROTOCOL_VERSION, 2);
}

// ---------------------------------------------------------------------------
// 15-17: emission helpers produce valid NDJSON
// ---------------------------------------------------------------------------

#[test]
fn emit_transcript_partial_produces_ndjson() {
    let segments = vec![make_seg("hello", 0.0, 1.0, 0.75)];
    let mut buf: Vec<u8> = Vec::new();
    emit_tty_transcript_partial(&mut buf, 1, 0, &segments, "fast-v1", true)
        .expect("emit should succeed");
    let output = String::from_utf8(buf).expect("valid utf8");
    // NDJSON: exactly one trailing newline.
    assert!(output.ends_with('\n'), "NDJSON line must end with newline");
    let trimmed = output.trim_end();
    assert!(
        !trimmed.contains('\n'),
        "NDJSON should be a single line (no embedded newlines)"
    );
    let parsed: serde_json::Value = serde_json::from_str(trimmed).expect("valid JSON");
    assert_eq!(parsed["frame_type"], "transcript_partial");
    assert_eq!(parsed["seq"], 1);
    assert_eq!(parsed["speculative"], true);
}

#[test]
fn emit_transcript_retract_produces_ndjson() {
    let mut buf: Vec<u8> = Vec::new();
    emit_tty_transcript_retract(&mut buf, 42, 7, "wer exceeded threshold")
        .expect("emit should succeed");
    let output = String::from_utf8(buf).expect("valid utf8");
    assert!(output.ends_with('\n'));
    let trimmed = output.trim_end();
    assert!(!trimmed.contains('\n'));
    let parsed: serde_json::Value = serde_json::from_str(trimmed).expect("valid JSON");
    assert_eq!(parsed["frame_type"], "transcript_retract");
    assert_eq!(parsed["retracted_seq"], 42);
    assert_eq!(parsed["window_id"], 7);
    assert_eq!(parsed["reason"], "wer exceeded threshold");
}

#[test]
fn emit_transcript_correct_produces_ndjson() {
    let fast_segments = vec![make_seg("helo wrld", 0.0, 1.0, 0.5)];
    let corrected_segments = vec![make_seg("hello world", 0.0, 1.0, 0.875)];
    let correction = CorrectionEvent::new(
        10,
        42,
        7,
        "quality-v2".to_owned(),
        corrected_segments,
        250,
        "2026-02-22T12:00:00Z".to_owned(),
        &fast_segments,
    );
    let mut buf: Vec<u8> = Vec::new();
    emit_tty_transcript_correct(&mut buf, &correction).expect("emit should succeed");
    let output = String::from_utf8(buf).expect("valid utf8");
    assert!(output.ends_with('\n'));
    let trimmed = output.trim_end();
    assert!(!trimmed.contains('\n'));
    let parsed: serde_json::Value = serde_json::from_str(trimmed).expect("valid JSON");
    assert_eq!(parsed["frame_type"], "transcript_correct");
    assert_eq!(parsed["correction_id"], 10);
    assert_eq!(parsed["replaces_seq"], 42);
    assert_eq!(parsed["window_id"], 7);
    assert_eq!(parsed["model_id"], "quality-v2");
    // Segments should be present.
    let segs = parsed["segments"].as_array().expect("segments array");
    assert_eq!(segs.len(), 1);
    assert_eq!(segs[0]["t"], "hello world");
}

// ---------------------------------------------------------------------------
// 18-22: edge cases
// ---------------------------------------------------------------------------

#[test]
fn compact_segment_none_timestamps() {
    let seg = TranscriptionSegment {
        start_sec: None,
        end_sec: None,
        text: "no timestamps".to_owned(),
        speaker: None,
        confidence: Some(0.5),
    };
    let compact = TranscriptSegmentCompact::from(&seg);
    assert_eq!(compact.s, None);
    assert_eq!(compact.e, None);
    assert_eq!(compact.t, "no timestamps");
    // Round-trip through JSON.
    let json = serde_json::to_string(&compact).expect("serialize");
    let restored: TranscriptSegmentCompact = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(restored.s, None);
    assert_eq!(restored.e, None);
}

#[test]
fn compact_segment_none_confidence() {
    let seg = TranscriptionSegment {
        start_sec: Some(0.0),
        end_sec: Some(1.0),
        text: "no confidence".to_owned(),
        speaker: None,
        confidence: None,
    };
    let compact = TranscriptSegmentCompact::from(&seg);
    assert_eq!(compact.c, None);
    // When confidence is None, `c` should be absent from JSON (skip_serializing_if).
    let val: serde_json::Value = serde_json::to_value(&compact).expect("to_value");
    assert!(
        !val.as_object().unwrap().contains_key("c"),
        "None confidence should be omitted from JSON"
    );
}

#[test]
fn compact_segment_empty_text() {
    let seg = TranscriptionSegment {
        start_sec: Some(0.0),
        end_sec: Some(0.0),
        text: String::new(),
        speaker: None,
        confidence: Some(0.0),
    };
    let compact = TranscriptSegmentCompact::from(&seg);
    assert_eq!(compact.t, "");
    let json = serde_json::to_string(&compact).expect("serialize");
    let restored: TranscriptSegmentCompact = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(restored.t, "");
}

#[test]
fn transcript_partial_empty_segments() {
    let frame = TtyControlFrame::TranscriptPartial {
        seq: 99,
        window_id: 0,
        segments: vec![],
        model_id: "m".to_owned(),
        speculative: false,
    };
    let json = serde_json::to_string(&frame).expect("serialize");
    let restored: TtyControlFrame = serde_json::from_str(&json).expect("deserialize");
    if let TtyControlFrame::TranscriptPartial { segments, .. } = restored {
        assert!(segments.is_empty());
    } else {
        panic!("expected TranscriptPartial");
    }
}

#[test]
fn transcript_correct_multiple_segments() {
    let segments = vec![
        make_compact("first", 0.0, 0.5, 0.75),
        make_compact("second", 0.5, 1.0, 0.875),
        make_compact("third", 1.0, 1.5, 0.625),
    ];
    let frame = TtyControlFrame::TranscriptCorrect {
        correction_id: 5,
        replaces_seq: 3,
        window_id: 1,
        segments,
        model_id: "quality".to_owned(),
        drift_wer: 0.125,
    };
    let json = serde_json::to_string(&frame).expect("serialize");
    let restored: TtyControlFrame = serde_json::from_str(&json).expect("deserialize");
    if let TtyControlFrame::TranscriptCorrect {
        segments,
        drift_wer,
        ..
    } = restored
    {
        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0].t, "first");
        assert_eq!(segments[1].t, "second");
        assert_eq!(segments[2].t, "third");
        assert_eq!(drift_wer, 0.125);
    } else {
        panic!("expected TranscriptCorrect");
    }
}
