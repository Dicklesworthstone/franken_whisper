//! Incremental, bounded TTY audio reception for live capture.
//!
//! Audio frames keep their existing v1 mu-law wire format. The reader releases
//! each complete, checked frame as native signed-16-bit little-endian PCM, so a
//! capture consumer can start transcription while the sender is still running.
//! It never sorts or repairs already published audio: gaps, duplicates, corrupt
//! payloads, and remote failures terminate the stream after its verified prefix.

use std::io::{self, BufRead, Read};

use base64::Engine;
use base64::engine::general_purpose::STANDARD_NO_PAD;
use flate2::{Decompress, FlushDecompress, Status};

use super::{
    CODEC_MULAW_ZLIB_B64, MAX_DECOMPRESSED_FRAME_BYTES, MIN_PROTOCOL_VERSION, MicStreamEvent,
    SUPPORTED_PROTOCOL_VERSION, SessionCloseReason, TtyAudioFrame, TtyControlFrame, crc32_of,
    negotiate_version, next_sequence_number, sha256_hex, validate_audio_frame_metadata,
    validate_session_close,
};

/// Output sample rate. The capture pipeline can resample this to its ASR rate.
pub const PCM_SAMPLE_RATE_HZ: u32 = 8_000;
/// Output channel count; every PCM sample is one mono frame.
pub const PCM_CHANNELS: u16 = 1;
/// Includes the terminating newline; bounds JSON, base64, and control payloads.
const MAX_AUDIO_LINE_BYTES: usize = 1024 * 1024;

/// A pull-based v1 audio receiver whose [`Read`] output is mono s16le PCM.
///
/// Both bare [`TtyAudioFrame`] lines and the existing `mic_audio_chunk` robot
/// envelopes are accepted. All supplied CRC32/SHA-256 checksums are checked
/// before any sample from that frame is released. Legacy v1 frames may omit
/// checksums; those fields are not an authentication mechanism.
///
/// A successful read drains at most one frame and never waits for a subsequent
/// frame or EOF. Only one bounded NDJSON line and decoded frame are retained.
/// Normal transport EOF remains valid for existing v1 encoders, which did not
/// emit a close packet. Use [`Self::require_session_close`] with senders that
/// explicitly close their stream to detect a disconnected transport.
///
/// An explicit close must name exactly the last observed data sequence. Normal
/// and peer-requested closure immediately end this logical audio session, even
/// when the transport stays open. Later transport bytes belong to no part of
/// this session and are never decoded. Error/timeout closure is a read error.
pub struct TtyAudioPcmReader<R: BufRead> {
    reader: R,
    line: Vec<u8>,
    line_number: u64,
    pcm: Vec<u8>,
    pcm_offset: usize,
    next_seq: u64,
    handshake_seen: bool,
    ack_seen: bool,
    closed: Option<SessionCloseReason>,
    require_close: bool,
    ended: bool,
    failure: Option<(io::ErrorKind, String)>,
    checkpoint: Option<Box<dyn FnMut() -> io::Result<()> + Send>>,
}

impl<R: BufRead> TtyAudioPcmReader<R> {
    /// Open a receiver compatible with existing, EOF-terminated v1 senders.
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            line: Vec::new(),
            line_number: 0,
            pcm: Vec::new(),
            pcm_offset: 0,
            next_seq: 0,
            handshake_seen: false,
            ack_seen: false,
            closed: None,
            require_close: false,
            ended: false,
            failure: None,
            checkpoint: None,
        }
    }

    /// Require a valid close packet before transport EOF, including for an
    /// empty session. Enable this only when the sender emits session closure.
    #[must_use]
    pub fn require_session_close(mut self) -> Self {
        self.require_close = true;
        self
    }

    /// Check an owning capture worker's cancellation state between lines and
    /// before every buffered-reader fill. This also bounds work for a peer that
    /// continuously sends only control frames or whitespace. The callback does
    /// not interrupt a read that is already blocked in the underlying source;
    /// the source must provide that capability when bounded joining is needed.
    ///
    /// `Interrupted` and `WouldBlock` preserve a partially received line for a
    /// later retry. Other errors permanently fail the stream.
    #[must_use]
    pub fn with_checkpoint(
        mut self,
        checkpoint: impl FnMut() -> io::Result<()> + Send + 'static,
    ) -> Self {
        self.checkpoint = Some(Box::new(checkpoint));
        self
    }

    /// Fill one bounded line, retaining a partial line across transient errors.
    fn read_line(&mut self) -> io::Result<bool> {
        loop {
            if let Some(checkpoint) = self.checkpoint.as_mut() {
                checkpoint()?;
            }
            let available = match self.reader.fill_buf() {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                result => result?,
            };
            if available.is_empty() {
                return Ok(!self.line.is_empty());
            }
            let available = &available[..available
                .len()
                .min(MAX_AUDIO_LINE_BYTES + 1 - self.line.len())];
            let count = available
                .iter()
                .position(|byte| *byte == b'\n')
                .map_or(available.len(), |index| index + 1);
            let complete = available[count - 1] == b'\n';
            self.line.extend_from_slice(&available[..count]);
            self.reader.consume(count);
            if self.line.len() > MAX_AUDIO_LINE_BYTES {
                return Err(invalid_data("tty-audio frame exceeds the 1 MiB line limit"));
            }
            if complete {
                return Ok(true);
            }
        }
    }

    fn receive_frame(&mut self) -> io::Result<bool> {
        loop {
            if !self.read_line()? {
                if self.require_close && self.closed.is_none() {
                    return Err(invalid_data(
                        "tty-audio stream ended without the required session_close",
                    ));
                }
                if self.next_seq == 0 && self.closed.is_none() {
                    return Err(invalid_data("no tty-audio frames were provided"));
                }
                self.ended = true;
                return Ok(false);
            }
            self.line_number = self.line_number.saturating_add(1);
            if self.line.iter().all(u8::is_ascii_whitespace) {
                self.line.clear();
                continue;
            }
            let value: serde_json::Value = serde_json::from_slice(&self.line).map_err(|error| {
                invalid_data(format!(
                    "invalid tty-audio frame at line {}: {error}",
                    self.line_number
                ))
            })?;
            self.line.clear();
            // Inspect top-level keys, not substrings or untagged fallthrough:
            // a malformed control/envelope must never be accepted as raw audio.
            if value.get("frame_type").is_some() {
                let control: TtyControlFrame =
                    serde_json::from_value(value).map_err(invalid_data)?;
                self.receive_control(control)?;
                if self.closed.is_some() {
                    self.ended = true;
                    return Ok(false);
                }
                continue;
            }
            let frame = if value.get("event").is_some() {
                let event: MicStreamEvent = serde_json::from_value(value).map_err(invalid_data)?;
                if event.event != "mic_audio_chunk"
                    || event.schema_version != crate::robot::ROBOT_SCHEMA_VERSION
                {
                    return Err(invalid_data(
                        "unsupported tty-audio mic event type or schema_version",
                    ));
                }
                event.frame
            } else {
                serde_json::from_value(value).map_err(invalid_data)?
            };
            self.receive_audio(frame)?;
            return Ok(true);
        }
    }

    fn receive_audio(&mut self, frame: TtyAudioFrame) -> io::Result<()> {
        validate_audio_frame_metadata(&frame).map_err(invalid_data)?;
        if frame.seq != self.next_seq {
            return Err(invalid_data(format!(
                "tty-audio sequence mismatch: expected {}, got {}",
                self.next_seq, frame.seq
            )));
        }
        let next_seq = next_sequence_number(frame.seq).map_err(invalid_data)?;
        let compressed = STANDARD_NO_PAD
            .decode(&frame.payload_b64)
            .map_err(|error| invalid_data(format!("invalid tty-audio base64 payload: {error}")))?;
        let raw = decompress_complete_frame(&compressed)?;
        if raw.is_empty() {
            return Err(invalid_data("empty tty-audio frame payload"));
        }
        if let Some(expected_crc) = frame.crc32
            && crc32_of(&raw) != expected_crc
        {
            return Err(invalid_data(format!(
                "tty-audio CRC mismatch at seq {}",
                frame.seq
            )));
        }
        if let Some(expected_sha) = frame.payload_sha256.as_deref()
            && !sha256_hex(&raw).eq_ignore_ascii_case(expected_sha)
        {
            return Err(invalid_data(format!(
                "tty-audio SHA-256 mismatch at seq {}",
                frame.seq
            )));
        }
        self.pcm.clear();
        self.pcm.reserve(raw.len() * 2);
        for sample in raw {
            self.pcm
                .extend_from_slice(&mulaw_to_s16(sample).to_le_bytes());
        }
        self.pcm_offset = 0;
        self.next_seq = next_seq;
        Ok(())
    }

    fn receive_control(&mut self, frame: TtyControlFrame) -> io::Result<()> {
        match frame {
            TtyControlFrame::Handshake {
                min_version,
                max_version,
                supported_codecs,
            } => {
                if self.handshake_seen || self.next_seq != 0 {
                    return Err(invalid_data("duplicate or late tty-audio handshake"));
                }
                negotiate_version(
                    MIN_PROTOCOL_VERSION,
                    SUPPORTED_PROTOCOL_VERSION,
                    min_version,
                    max_version,
                )
                .map_err(invalid_data)?;
                if !supported_codecs
                    .iter()
                    .any(|codec| codec == CODEC_MULAW_ZLIB_B64)
                {
                    return Err(invalid_data("no compatible tty-audio codec in handshake"));
                }
                self.handshake_seen = true;
            }
            TtyControlFrame::HandshakeAck {
                negotiated_version,
                negotiated_codec,
            } => {
                if !self.handshake_seen
                    || self.ack_seen
                    || self.next_seq != 0
                    || negotiated_version != SUPPORTED_PROTOCOL_VERSION
                    || negotiated_codec != CODEC_MULAW_ZLIB_B64
                {
                    return Err(invalid_data(
                        "invalid or out-of-order tty-audio handshake_ack",
                    ));
                }
                self.ack_seen = true;
            }
            TtyControlFrame::SessionClose {
                reason,
                last_data_seq,
            } => {
                if !self.handshake_seen && self.next_seq == 0 {
                    return Err(invalid_data(
                        "tty-audio session_close received before handshake",
                    ));
                }
                let observed = self.next_seq.checked_sub(1);
                validate_session_close(
                    observed,
                    &TtyControlFrame::SessionClose {
                        reason,
                        last_data_seq,
                    },
                )
                .map_err(invalid_data)?;
                // The older batch validator allows omission of the last
                // sequence. Live closure must certify the entire prefix.
                if observed != last_data_seq {
                    return Err(invalid_data(format!(
                        "session_close last_data_seq mismatch: observed {observed:?}, claimed {last_data_seq:?}"
                    )));
                }
                self.closed = Some(reason);
                match reason {
                    SessionCloseReason::Normal | SessionCloseReason::PeerRequested => {}
                    SessionCloseReason::Error | SessionCloseReason::Timeout => {
                        return Err(invalid_data(format!(
                            "remote tty-audio session closed with {reason:?}"
                        )));
                    }
                }
            }
            TtyControlFrame::RetransmitRequest { .. }
            | TtyControlFrame::RetransmitResponse { .. }
            | TtyControlFrame::Ack { .. }
            | TtyControlFrame::Backpressure { .. } => {
                if !self.handshake_seen && self.next_seq == 0 {
                    return Err(invalid_data(
                        "tty-audio control frame received before handshake",
                    ));
                }
                // The one-way receiver has no reverse control channel. Data
                // still must arrive contiguously; no published sample is replayed.
            }
            TtyControlFrame::TranscriptPartial { .. }
            | TtyControlFrame::TranscriptRetract { .. }
            | TtyControlFrame::TranscriptCorrect { .. }
            | TtyControlFrame::ListenEvent { .. } => {
                return Err(invalid_data(
                    "transcript frames require tty protocol version 2; use tty-audio decode-transcript for live events",
                ));
            }
        }
        Ok(())
    }
}

impl<R: BufRead> Read for TtyAudioPcmReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if let Some((kind, message)) = &self.failure {
            return Err(io::Error::new(*kind, message.clone()));
        }
        if self.pcm_offset == self.pcm.len() {
            if self.ended {
                return Ok(0);
            }
            match self.receive_frame() {
                Ok(false) => return Ok(0),
                Ok(true) => {}
                Err(error) => {
                    if !matches!(
                        error.kind(),
                        io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                    ) {
                        self.failure = Some((error.kind(), error.to_string()));
                    }
                    return Err(error);
                }
            }
        }
        let count = out.len().min(self.pcm.len() - self.pcm_offset);
        out[..count].copy_from_slice(&self.pcm[self.pcm_offset..self.pcm_offset + count]);
        self.pcm_offset += count;
        Ok(count)
    }
}

fn invalid_data(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}

/// Require a complete, single zlib stream. A read-based inflater can reach
/// input EOF without having observed its final checksum; releasing such a
/// frame would make a truncated transport look successful. The extra output
/// byte distinguishes the existing frame-size bound from an incomplete stream.
fn decompress_complete_frame(compressed: &[u8]) -> io::Result<Vec<u8>> {
    let mut raw = vec![0; MAX_DECOMPRESSED_FRAME_BYTES + 1];
    let mut decoder = Decompress::new(true);
    let status = decoder
        .decompress(compressed, &mut raw, FlushDecompress::Finish)
        .map_err(|error| invalid_data(format!("invalid tty-audio zlib payload: {error}")))?;
    let size = decoder.total_out() as usize;
    if size > MAX_DECOMPRESSED_FRAME_BYTES {
        return Err(invalid_data(format!(
            "decompressed frame exceeds {MAX_DECOMPRESSED_FRAME_BYTES} byte limit"
        )));
    }
    if status != Status::StreamEnd || decoder.total_in() as usize != compressed.len() {
        return Err(invalid_data(
            "tty-audio zlib payload is truncated or has trailing data",
        ));
    }
    raw.truncate(size);
    Ok(raw)
}

/// ITU-T G.711 mu-law expansion; both signed zero encodings produce PCM zero.
fn mulaw_to_s16(value: u8) -> i16 {
    let code = !value;
    let magnitude = ((i32::from(code & 0x0f) << 3) + 0x84) << ((code & 0x70) >> 4);
    if code & 0x80 != 0 {
        (0x84 - magnitude) as i16
    } else {
        (magnitude - 0x84) as i16
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Cursor};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::super::{
        MicStreamConfig, SliceMicSource, compress_chunk, mic_stream_event_value,
        stream_mic_to_ndjson,
    };
    use super::*;

    fn frame(seq: u64, raw: &[u8]) -> TtyAudioFrame {
        TtyAudioFrame {
            protocol_version: 1,
            seq,
            codec: CODEC_MULAW_ZLIB_B64.to_owned(),
            sample_rate_hz: PCM_SAMPLE_RATE_HZ,
            channels: PCM_CHANNELS as u8,
            payload_b64: STANDARD_NO_PAD.encode(compress_chunk(raw).unwrap()),
            crc32: Some(crc32_of(raw)),
            payload_sha256: Some(sha256_hex(raw)),
        }
    }

    fn line(value: &impl serde::Serialize) -> Vec<u8> {
        let mut line = serde_json::to_vec(value).unwrap();
        line.push(b'\n');
        line
    }

    fn handshake(min_version: u32, max_version: u32) -> TtyControlFrame {
        TtyControlFrame::Handshake {
            min_version,
            max_version,
            supported_codecs: vec![CODEC_MULAW_ZLIB_B64.to_owned()],
        }
    }

    fn close(reason: SessionCloseReason, last_data_seq: Option<u64>) -> TtyControlFrame {
        TtyControlFrame::SessionClose {
            reason,
            last_data_seq,
        }
    }

    fn decode(wire: Vec<u8>) -> io::Result<Vec<u8>> {
        let mut reader = TtyAudioPcmReader::new(Cursor::new(wire));
        let mut pcm = Vec::new();
        reader.read_to_end(&mut pcm)?;
        Ok(pcm)
    }

    fn fails_after_verified_prefix(tail: &[u8], message: &str) {
        let mut wire = line(&frame(0, &[0xd5]));
        wire.extend_from_slice(tail);
        let mut reader = TtyAudioPcmReader::new(Cursor::new(wire));
        let mut pcm = Vec::new();
        let error = reader.read_to_end(&mut pcm).unwrap_err();
        assert_eq!(
            pcm,
            716i16.to_le_bytes(),
            "retain only verified prior audio"
        );
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains(message), "{error}");
        let retry = reader.read(&mut [0; 4]).unwrap_err();
        assert_eq!(
            error.to_string(),
            retry.to_string(),
            "failure must remain terminal"
        );
    }

    // The transport stays open after its currently available bytes. Reading
    // ahead would return WouldBlock instead of EOF, exposing hidden buffering.
    struct OpenTransport {
        available: Cursor<Vec<u8>>,
        reads_past_available: Arc<AtomicUsize>,
    }

    impl Read for OpenTransport {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            let count = self.available.read(out)?;
            if count == 0 && !out.is_empty() {
                self.reads_past_available.fetch_add(1, Ordering::SeqCst);
                return Err(io::ErrorKind::WouldBlock.into());
            }
            Ok(count)
        }
    }

    #[test]
    fn first_pcm_is_delivered_before_transport_eof_or_next_frame() {
        let reads = Arc::new(AtomicUsize::new(0));
        let transport = OpenTransport {
            available: Cursor::new(line(&frame(0, &[0xd5, 0x55]))),
            reads_past_available: Arc::clone(&reads),
        };
        let mut reader = TtyAudioPcmReader::new(BufReader::new(transport));
        let mut pcm = [0; 1024];
        assert_eq!(reader.read(&mut pcm).unwrap(), 4);
        assert_eq!(&pcm[..4], &[0xcc, 0x02, 0x34, 0xfd]);
        assert_eq!(reads.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn mulaw_golden_samples_and_arbitrarily_small_reads_are_exact() {
        let raw = [0x00, 0x80, 0x7f, 0xff, 0x55, 0xd5, 0x7e, 0xfe];
        let expected: Vec<u8> = [-32124i16, 32124, 0, 0, -716, 716, -8, 8]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let mut wire = line(&frame(0, &raw[..3]));
        wire.extend(line(&frame(1, &raw[3..])));
        let mut reader = TtyAudioPcmReader::new(BufReader::with_capacity(1, Cursor::new(wire)));
        let mut actual = Vec::new();
        let mut one = [0];
        assert_eq!(reader.read(&mut []).unwrap(), 0);
        while reader.read(&mut one).unwrap() != 0 {
            actual.push(one[0]);
        }
        assert_eq!(actual, expected);
        assert_eq!(reader.read(&mut one).unwrap(), 0);
    }

    #[test]
    fn existing_mic_sender_envelopes_stream_without_repacking() {
        let raw = vec![0xd5; 321];
        let mut source = SliceMicSource::new(&raw);
        let config = MicStreamConfig {
            chunk_ms: 20,
            ..MicStreamConfig::default()
        };
        let mut wire = Vec::new();
        assert_eq!(
            stream_mic_to_ndjson(&config, &mut source, &mut wire).unwrap(),
            3
        );
        assert_eq!(decode(wire).unwrap(), [0xcc, 0x02].repeat(321));
    }

    #[test]
    fn legacy_bare_frames_allow_missing_version_checksums_and_final_newline() {
        let mut value = serde_json::to_value(frame(0, &[0xff])).unwrap();
        let object = value.as_object_mut().unwrap();
        object.remove("protocol_version");
        object.remove("crc32");
        object.remove("payload_sha256");
        assert_eq!(decode(serde_json::to_vec(&value).unwrap()).unwrap(), [0, 0]);
    }

    #[test]
    fn sequence_gaps_duplicates_and_reordering_never_publish_later_audio() {
        for seq in [0, 2, u64::MAX] {
            fails_after_verified_prefix(&line(&frame(seq, &[0x80])), "sequence mismatch");
        }
        assert!(
            decode(line(&frame(1, &[0x80])))
                .unwrap_err()
                .to_string()
                .contains("expected 0")
        );
    }

    #[test]
    fn crc_and_sha_failures_do_not_release_any_samples_from_the_bad_frame() {
        let mut bad_crc = frame(1, &[0x80]);
        bad_crc.crc32 = Some(bad_crc.crc32.unwrap() ^ 1);
        fails_after_verified_prefix(&line(&bad_crc), "CRC mismatch");
        let mut bad_sha = frame(1, &[0x80]);
        bad_sha.payload_sha256 = Some("0".repeat(64));
        fails_after_verified_prefix(&line(&bad_sha), "SHA-256 mismatch");
        let mut uppercase = frame(0, &[0x80]);
        uppercase.payload_sha256 = uppercase.payload_sha256.map(|sha| sha.to_uppercase());
        assert_eq!(decode(line(&uppercase)).unwrap(), 32124i16.to_le_bytes());
    }

    #[test]
    fn base64_and_complete_single_zlib_stream_are_required() {
        let mut invalid_base64 = frame(1, &[0x80]);
        invalid_base64.payload_b64 = "!not-base64!".to_owned();
        fails_after_verified_prefix(&line(&invalid_base64), "base64");
        let compressed = compress_chunk(&[0x80]).unwrap();
        let mut trailing = compressed.clone();
        trailing.push(0);
        let mut concatenated = compressed.clone();
        concatenated.extend_from_slice(&compressed);
        for payload in [
            b"not zlib".to_vec(),
            compressed[..compressed.len() - 1].to_vec(),
            trailing,
            concatenated,
        ] {
            let mut bad = frame(1, &[0x80]);
            bad.payload_b64 = STANDARD_NO_PAD.encode(payload);
            fails_after_verified_prefix(&line(&bad), "zlib");
        }
    }

    #[test]
    fn empty_and_oversized_inflated_frames_fail_before_publication() {
        fails_after_verified_prefix(&line(&frame(1, &[])), "empty");
        fails_after_verified_prefix(
            &line(&frame(1, &vec![0xff; MAX_DECOMPRESSED_FRAME_BYTES + 1])),
            "byte limit",
        );
        assert_eq!(
            decode(line(&frame(0, &vec![0xff; MAX_DECOMPRESSED_FRAME_BYTES]))).unwrap(),
            vec![0; MAX_DECOMPRESSED_FRAME_BYTES * 2]
        );
    }

    #[test]
    fn frame_metadata_cannot_switch_audio_shape_codec_or_version() {
        let mut bad_rate = frame(1, &[0xff]);
        bad_rate.sample_rate_hz = 16_000;
        let mut bad_channels = frame(1, &[0xff]);
        bad_channels.channels = 2;
        let mut bad_codec = frame(1, &[0xff]);
        bad_codec.codec = "pcm".to_owned();
        let mut bad_version = frame(1, &[0xff]);
        bad_version.protocol_version = 2;
        for bad in [bad_rate, bad_channels, bad_codec, bad_version] {
            fails_after_verified_prefix(&line(&bad), "unsupported tty-audio");
        }
    }

    #[test]
    fn validated_close_finishes_a_live_session_while_transport_remains_open() {
        for reason in [
            SessionCloseReason::Normal,
            SessionCloseReason::PeerRequested,
        ] {
            let mut wire = line(&frame(0, &[0xd5]));
            wire.extend(line(&close(reason, Some(0))));
            let reads = Arc::new(AtomicUsize::new(0));
            let transport = OpenTransport {
                available: Cursor::new(wire),
                reads_past_available: Arc::clone(&reads),
            };
            let mut reader =
                TtyAudioPcmReader::new(BufReader::new(transport)).require_session_close();
            let mut pcm = Vec::new();
            reader.read_to_end(&mut pcm).unwrap();
            assert_eq!(pcm, 716i16.to_le_bytes());
            assert_eq!(reads.load(Ordering::SeqCst), 0);
        }
    }

    #[test]
    fn completed_session_does_not_consume_or_publish_another_sessions_bytes() {
        let mut wire = line(&frame(0, &[0xd5]));
        wire.extend(line(&close(SessionCloseReason::Normal, Some(0))));
        let session_bytes = wire.len();
        wire.extend(line(&frame(0, &[0x80])));
        let mut reader = TtyAudioPcmReader::new(Cursor::new(wire));
        let mut pcm = Vec::new();
        reader.read_to_end(&mut pcm).unwrap();
        assert_eq!(pcm, 716i16.to_le_bytes());
        assert_eq!(reader.reader.position(), session_bytes as u64);
    }

    #[test]
    fn explicit_close_requires_exact_last_sequence_even_when_omitted() {
        for claimed in [None, Some(1), Some(u64::MAX)] {
            fails_after_verified_prefix(
                &line(&close(SessionCloseReason::Normal, claimed)),
                "last_data_seq mismatch",
            );
        }
        let mut wire = line(&handshake(1, 1));
        wire.extend(line(&close(SessionCloseReason::Normal, Some(0))));
        assert!(
            decode(wire)
                .unwrap_err()
                .to_string()
                .contains("no data frames")
        );
        assert!(
            decode(line(&close(SessionCloseReason::Normal, None)))
                .unwrap_err()
                .to_string()
                .contains("before handshake")
        );
    }

    #[test]
    fn remote_error_and_timeout_preserve_audio_but_never_report_successful_eof() {
        for reason in [SessionCloseReason::Error, SessionCloseReason::Timeout] {
            fails_after_verified_prefix(&line(&close(reason, Some(0))), "remote tty-audio");
        }
    }

    #[test]
    fn required_close_detects_disconnect_after_verified_audio() {
        let mut reader =
            TtyAudioPcmReader::new(Cursor::new(line(&frame(0, &[0xd5])))).require_session_close();
        let mut pcm = Vec::new();
        let error = reader.read_to_end(&mut pcm).unwrap_err();
        assert_eq!(pcm, 716i16.to_le_bytes());
        assert!(
            error
                .to_string()
                .contains("without the required session_close")
        );
    }

    #[test]
    fn an_explicitly_closed_empty_session_succeeds_but_empty_transport_does_not() {
        let mut wire = line(&handshake(1, 1));
        wire.extend(line(&close(SessionCloseReason::Normal, None)));
        let mut reader = TtyAudioPcmReader::new(Cursor::new(wire)).require_session_close();
        assert_eq!(reader.read(&mut [0; 2]).unwrap(), 0);
        for wire in [Vec::new(), b" \r\n\t\n".to_vec(), line(&handshake(1, 1))] {
            assert!(
                decode(wire)
                    .unwrap_err()
                    .to_string()
                    .contains("no tty-audio frames")
            );
        }
    }

    #[test]
    fn optional_v1_handshake_ack_and_advisory_controls_preserve_audio() {
        // A v1/v2-capable peer may negotiate v1 for audio. Protocol v2
        // transcript payloads are still not audio frames.
        let mut wire = line(&handshake(1, 2));
        wire.extend(line(&TtyControlFrame::HandshakeAck {
            negotiated_version: 1,
            negotiated_codec: CODEC_MULAW_ZLIB_B64.to_owned(),
        }));
        for control in [
            TtyControlFrame::Ack { up_to_seq: 0 },
            TtyControlFrame::Backpressure {
                remaining_capacity: 1,
            },
            TtyControlFrame::RetransmitRequest { sequences: vec![0] },
            TtyControlFrame::RetransmitResponse { sequences: vec![0] },
        ] {
            wire.extend(line(&control));
        }
        wire.extend(line(&frame(0, &[0xd5])));
        assert_eq!(decode(wire).unwrap(), 716i16.to_le_bytes());
    }

    #[test]
    fn incompatible_duplicate_or_late_negotiation_fails_closed() {
        let ack = TtyControlFrame::HandshakeAck {
            negotiated_version: 1,
            negotiated_codec: CODEC_MULAW_ZLIB_B64.to_owned(),
        };
        let wrong_version_ack = TtyControlFrame::HandshakeAck {
            negotiated_version: 2,
            negotiated_codec: CODEC_MULAW_ZLIB_B64.to_owned(),
        };
        let wrong_codec = TtyControlFrame::Handshake {
            min_version: 1,
            max_version: 1,
            supported_codecs: vec!["listen-events+json".to_owned()],
        };
        for controls in [
            vec![handshake(2, 2)],
            vec![handshake(2, 1)],
            vec![wrong_codec],
            vec![ack.clone()],
            vec![TtyControlFrame::Backpressure {
                remaining_capacity: 1,
            }],
            vec![handshake(1, 1), handshake(1, 1)],
            vec![handshake(1, 1), ack.clone(), ack.clone()],
            vec![handshake(1, 1), wrong_version_ack],
        ] {
            let mut wire: Vec<u8> = controls.iter().flat_map(line).collect();
            wire.extend(line(&frame(0, &[0xd5])));
            assert!(decode(wire).is_err());
        }
        fails_after_verified_prefix(&line(&handshake(1, 1)), "late tty-audio handshake");
        fails_after_verified_prefix(&line(&ack), "handshake_ack");
    }

    #[test]
    fn transcript_v2_controls_are_not_silently_discarded_as_audio() {
        for control in [
            TtyControlFrame::TranscriptPartial {
                seq: 0,
                window_id: 0,
                segments: Vec::new(),
                model_id: "tiny".to_owned(),
                speculative: true,
            },
            TtyControlFrame::TranscriptRetract {
                retracted_seq: 0,
                window_id: 0,
                reason: "correction".to_owned(),
            },
            TtyControlFrame::TranscriptCorrect {
                correction_id: 0,
                replaces_seq: 0,
                window_id: 0,
                segments: Vec::new(),
                model_id: "base".to_owned(),
                drift_wer: 1.0,
            },
            TtyControlFrame::ListenEvent {
                seq: 0,
                event: serde_json::json!({}),
                payload_sha256: "0".repeat(64),
            },
        ] {
            fails_after_verified_prefix(&line(&control), "transcript frames require");
        }
    }

    #[test]
    fn malformed_json_utf8_and_mic_envelopes_fail_closed() {
        for tail in [b"{broken\n".as_slice(), b"{\"seq\":1", &[0xff, b'\n']] {
            fails_after_verified_prefix(tail, "invalid tty-audio frame");
        }
        let good_event = mic_stream_event_value(&frame(1, &[0xff]));
        let mut wrong_event = good_event.clone();
        wrong_event.event = "transcript.delta".to_owned();
        let mut wrong_schema = good_event;
        wrong_schema.schema_version = "unsupported".to_owned();
        for event in [wrong_event, wrong_schema] {
            fails_after_verified_prefix(&line(&event), "event type or schema_version");
        }
        let mut ambiguous = serde_json::to_value(frame(1, &[0xff])).unwrap();
        ambiguous["frame_type"] = serde_json::json!("unknown_control");
        fails_after_verified_prefix(&line(&ambiguous), "unknown variant");
    }

    #[test]
    fn line_bound_applies_to_audio_controls_and_unterminated_whitespace() {
        fails_after_verified_prefix(&vec![b' '; MAX_AUDIO_LINE_BYTES + 1], "1 MiB line limit");
        let oversized_control = serde_json::json!({
            "frame_type": "handshake",
            "min_version": 1,
            "max_version": 1,
            "supported_codecs": ["x".repeat(MAX_AUDIO_LINE_BYTES)],
        });
        fails_after_verified_prefix(&line(&oversized_control), "1 MiB line limit");
        let mut oversized_audio = frame(1, &[0xff]);
        oversized_audio.payload_b64 = "A".repeat(MAX_AUDIO_LINE_BYTES);
        fails_after_verified_prefix(&line(&oversized_audio), "1 MiB line limit");
    }

    #[test]
    fn checkpoint_interrupts_continuous_controls_and_blank_lines() {
        let mut controls = line(&handshake(1, 1));
        for _ in 0..100 {
            controls.extend(line(&TtyControlFrame::Backpressure {
                remaining_capacity: 1,
            }));
        }
        for wire in [controls, vec![b'\n'; 100]] {
            let calls = Arc::new(AtomicUsize::new(0));
            let checkpoint_calls = Arc::clone(&calls);
            let mut reader = TtyAudioPcmReader::new(Cursor::new(wire)).with_checkpoint(move || {
                if checkpoint_calls.fetch_add(1, Ordering::SeqCst) >= 5 {
                    Err(io::ErrorKind::Interrupted.into())
                } else {
                    Ok(())
                }
            });
            assert_eq!(
                reader.read(&mut [0; 4]).unwrap_err().kind(),
                io::ErrorKind::Interrupted
            );
            assert_eq!(calls.load(Ordering::SeqCst), 6);
        }
    }

    #[test]
    fn transient_checkpoint_errors_preserve_partially_received_json() {
        for kind in [io::ErrorKind::Interrupted, io::ErrorKind::WouldBlock] {
            let mut calls = 0;
            let source = BufReader::with_capacity(3, Cursor::new(line(&frame(0, &[0xd5]))));
            let mut reader = TtyAudioPcmReader::new(source).with_checkpoint(move || {
                calls += 1;
                if calls == 3 { Err(kind.into()) } else { Ok(()) }
            });
            assert_eq!(reader.read(&mut [0; 2]).unwrap_err().kind(), kind);
            let mut pcm = Vec::new();
            reader.read_to_end(&mut pcm).unwrap();
            assert_eq!(pcm, 716i16.to_le_bytes());
        }
    }
}
