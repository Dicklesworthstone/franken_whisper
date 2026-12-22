//! Verified, incremental TTY audio input for the ordinary live capture driver.

use std::io::{self, BufReader, Read};
use std::sync::Arc;
use std::time::Duration;

use super::{CaptureRead, CaptureSource, PcmFormat, PipeInput, PipePcmSource, SharedState};
use crate::error::FwResult;
use crate::tty_audio::stream::{PCM_CHANNELS, PCM_SAMPLE_RATE_HZ, TtyAudioPcmReader};

/// A bounded v1 TTY audio stream decoded to its native 8 kHz mono PCM.
///
/// The normal listen resampler converts this to the model's sample rate. Ring
/// backpressure pauses the sender instead of dropping recording frames. Frames
/// with invalid metadata, integrity checks, or sequence numbers never publish
/// PCM; already verified audio drains before the terminal error is reported.
pub struct TtyAudioSource {
    inner: PipePcmSource,
}

fn checkpoint(shared: &SharedState) -> io::Result<()> {
    if shared.is_closing() {
        Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "TTY audio capture stopped",
        ))
    } else {
        Ok(())
    }
}

fn framed_reader<R: Read>(
    reader: R,
    shared: Arc<SharedState>,
    require_session_close: bool,
) -> TtyAudioPcmReader<BufReader<R>> {
    let reader =
        TtyAudioPcmReader::new(BufReader::new(reader)).with_checkpoint(move || checkpoint(&shared));
    if require_session_close {
        reader.require_session_close()
    } else {
        reader
    }
}

impl TtyAudioSource {
    /// Open framed stdin, including a terminal carrying newline-delimited JSON.
    /// On Linux, Android, and Apple platforms, idle reads are polled so stopping
    /// the session joins its worker even if the sender keeps the pipe open.
    pub fn open(ring_capacity_sec: f64, require_session_close: bool) -> FwResult<Self> {
        #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
        {
            Self::from_pollable_reader(std::io::stdin(), ring_capacity_sec, require_session_close)
        }
        #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
        {
            Self::from_reader(std::io::stdin(), ring_capacity_sec, require_session_close)
        }
    }

    /// Decode an externally owned stream. Like `PipePcmSource::from_reader`,
    /// stop detaches an arbitrary reader that may block indefinitely; the
    /// reader exits at its next read/checkpoint and cannot publish after stop.
    pub fn from_reader<R: Read + Send + 'static>(
        reader: R,
        ring_capacity_sec: f64,
        require_session_close: bool,
    ) -> FwResult<Self> {
        let inner = PipePcmSource::open_reader_with_factory(
            move |shared| Ok(framed_reader(reader, shared, require_session_close)),
            PcmFormat::S16le,
            PCM_SAMPLE_RATE_HZ,
            PCM_CHANNELS,
            ring_capacity_sec,
            PipeInput::Recording,
        )?;
        Ok(Self { inner })
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    fn from_pollable_reader<R: std::os::fd::AsFd + Send + 'static>(
        descriptor: R,
        ring_capacity_sec: f64,
        require_session_close: bool,
    ) -> FwResult<Self> {
        let mut inner = PipePcmSource::open_reader_with_factory(
            move |shared| {
                let reader = PollableReader {
                    descriptor,
                    shared: Arc::clone(&shared),
                };
                Ok(framed_reader(reader, shared, require_session_close))
            },
            PcmFormat::S16le,
            PCM_SAMPLE_RATE_HZ,
            PCM_CHANNELS,
            ring_capacity_sec,
            PipeInput::Recording,
        )?;
        inner.join_reader_on_stop = true;
        Ok(Self { inner })
    }
}

impl CaptureSource for TtyAudioSource {
    fn sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }

    fn channels(&self) -> u16 {
        self.inner.channels()
    }

    fn read(&mut self, out: &mut [f32], max_wait: Duration) -> FwResult<CaptureRead> {
        self.inner.read(out, max_wait)
    }

    fn stop(&mut self) -> FwResult<()> {
        self.inner.stop()
    }
}

/// Owns the session's input descriptor without modifying its shared file flags.
/// The live source is the sole reader of stdin during a session.
#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
struct PollableReader<R> {
    descriptor: R,
    shared: Arc<SharedState>,
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
impl<R: std::os::fd::AsFd> Read for PollableReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        use rustix::event::{PollFd, PollFlags, Timespec, poll};

        if out.is_empty() {
            return Ok(0);
        }
        let timeout = Timespec {
            tv_sec: 0,
            tv_nsec: 25_000_000,
        };
        loop {
            checkpoint(&self.shared)?;
            let mut descriptors = [PollFd::new(&self.descriptor, PollFlags::IN)];
            match poll(&mut descriptors, Some(&timeout)) {
                Ok(0) | Err(rustix::io::Errno::INTR) => continue,
                Ok(_) if descriptors[0].revents().contains(PollFlags::NVAL) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "TTY audio input descriptor is invalid",
                    ));
                }
                // HUP/ERR may still carry a final partial frame. Read those
                // bytes before reporting the precise framing/transport error.
                Ok(_) => {
                    checkpoint(&self.shared)?;
                    match rustix::io::read(&self.descriptor, &mut *out) {
                        Err(rustix::io::Errno::INTR | rustix::io::Errno::AGAIN) => continue,
                        result => return result.map_err(io::Error::from),
                    }
                }
                Err(error) => return Err(io::Error::from(error)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write};
    use std::time::Instant;

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD_NO_PAD;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;

    use super::*;
    use crate::tty_audio::TtyAudioFrame;

    fn frame(seq: u64, raw: &[u8]) -> TtyAudioFrame {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(raw).unwrap();
        TtyAudioFrame {
            protocol_version: 1,
            seq,
            codec: "mulaw+zlib+b64".to_owned(),
            sample_rate_hz: 8_000,
            channels: 1,
            payload_b64: STANDARD_NO_PAD.encode(encoder.finish().unwrap()),
            crc32: Some(crc32fast::hash(raw)),
            payload_sha256: None,
        }
    }

    fn line(value: &impl serde::Serialize) -> Vec<u8> {
        let mut bytes = serde_json::to_vec(value).unwrap();
        bytes.push(b'\n');
        bytes
    }

    #[test]
    fn tty_capture_backpressure_preserves_every_verified_sample() {
        let raw: Vec<_> = [0xff, 0x00, 0x80, 0x7f].repeat(2_000);
        let mut source =
            TtyAudioSource::from_reader(Cursor::new(line(&frame(0, &raw))), 0.02, false).unwrap();
        assert_eq!((source.sample_rate(), source.channels()), (8_000, 1));
        let mut decoded = Vec::new();
        let mut buffer = [0.0; 37];
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let read = source.read(&mut buffer, Duration::from_millis(25)).unwrap();
            decoded.extend_from_slice(&buffer[..read.frames]);
            assert_eq!(read.overrun_frames_dropped, 0);
            assert!(read.discontinuity.is_none());
            if read.ended {
                break;
            }
            assert!(Instant::now() < deadline, "TTY capture did not drain");
        }
        assert_eq!(
            decoded,
            [0.0, -32_124.0 / 32_768.0, 32_124.0 / 32_768.0, 0.0].repeat(2_000)
        );
        source.stop().unwrap();
    }

    #[test]
    fn tty_capture_drains_verified_prefix_before_integrity_or_sequence_error() {
        let mut corrupt = frame(1, &[0x80]);
        corrupt.crc32 = Some(corrupt.crc32.unwrap() ^ 1);
        for invalid in [corrupt, frame(2, &[0x80])] {
            let wire = [line(&frame(0, &[0xff, 0x00])), line(&invalid)].concat();
            let mut source = TtyAudioSource::from_reader(Cursor::new(wire), 0.02, false).unwrap();
            let mut buffer = [0.0; 16];
            let prefix = source.read(&mut buffer, Duration::from_secs(5)).unwrap();
            assert_eq!(prefix.frames, 2);
            assert!(!prefix.ended);
            assert_eq!(&buffer[..2], &[0.0, -32_124.0 / 32_768.0]);
            let error = source
                .read(&mut buffer, Duration::from_secs(5))
                .unwrap_err();
            assert!(error.to_string().contains("tty-audio"));
            source.stop().unwrap();
        }
    }

    #[test]
    fn tty_capture_strict_close_detects_transport_truncation_after_audio() {
        let mut source =
            TtyAudioSource::from_reader(Cursor::new(line(&frame(0, &[0xff]))), 0.02, true).unwrap();
        let mut buffer = [0.0; 8];
        assert_eq!(
            source
                .read(&mut buffer, Duration::from_secs(5))
                .unwrap()
                .frames,
            1
        );
        assert!(source.read(&mut buffer, Duration::from_secs(5)).is_err());
        source.stop().unwrap();
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn tty_capture_publishes_and_closes_without_transport_eof() {
        use crate::tty_audio::{SessionCloseReason, TtyControlFrame};

        let (reader, mut peer) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut source = TtyAudioSource::from_pollable_reader(reader, 0.02, true).unwrap();
        peer.write_all(&line(&frame(0, &[0xff, 0x80]))).unwrap();
        let mut buffer = [0.0; 16];
        let read = source.read(&mut buffer, Duration::from_secs(5)).unwrap();
        assert_eq!(
            read.frames, 2,
            "verified frame must arrive while peer is open"
        );
        assert!(!read.ended);
        peer.write_all(&line(&TtyControlFrame::SessionClose {
            reason: SessionCloseReason::Normal,
            last_data_seq: Some(0),
        }))
        .unwrap();
        let read = source.read(&mut buffer, Duration::from_secs(5)).unwrap();
        assert!(read.ended, "session close must not wait for transport EOF");
        assert_eq!(read.frames, 0);
        source.stop().unwrap();
        assert!(source.inner.join.is_none());
        drop(peer);
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn tty_capture_stop_joins_idle_or_partially_framed_input() {
        for partial in [&b""[..], &b"{\"protocol_version\":1,"[..]] {
            let (reader, mut peer) = std::os::unix::net::UnixStream::pair().unwrap();
            let mut source = TtyAudioSource::from_pollable_reader(reader, 0.02, true).unwrap();
            peer.write_all(partial).unwrap();
            // Let the consumer time out with the producer still waiting for
            // data or the remainder of the NDJSON line.
            assert_eq!(
                source
                    .read(&mut [0.0; 8], Duration::from_millis(50))
                    .unwrap()
                    .frames,
                0
            );
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let worker = std::thread::spawn(move || {
                source.stop().unwrap();
                assert!(source.inner.join.is_none());
                done_tx.send(()).unwrap();
            });
            done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("stop must join without waiting for the sender");
            worker.join().unwrap();
            drop(peer);
        }
    }
}
