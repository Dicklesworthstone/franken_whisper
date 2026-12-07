//! Packet-at-a-time replay of compressed recordings through the live driver.

use std::io::{Read, Seek};
use std::path::Path;
use std::time::{Duration, Instant};

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_FLAC, Decoder, DecoderOptions};
use symphonia::core::errors::Error as DecodeError;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use super::{CaptureRead, CaptureSource, StreamingResampler, WavCaptureSource};
use crate::error::{FwError, FwResult};

/// Open local audio for bounded paced or deterministic unpaced live replay.
/// WAV uses the existing PCM reader. Other supported containers are decoded
/// one packet at a time at their native rate and channel layout, then the
/// listen driver's existing streaming resampler performs normalization.
pub fn open_file_capture(
    path: &Path,
    realtime_pace: bool,
    chunk_duration: Duration,
) -> FwResult<Box<dyn CaptureSource>> {
    let mut file = super::open_replay_file(path)?;
    let mut header = [0_u8; 12];
    let has_header = match file.read_exact(&mut header) {
        Ok(()) => true,
        Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => false,
        Err(error) => return Err(error.into()),
    };
    file.rewind()?;
    if has_header && &header[..4] == b"RIFF" && &header[8..] == b"WAVE" {
        return Ok(Box::new(WavCaptureSource::from_reader(
            std::io::BufReader::new(file),
            realtime_pace,
            chunk_duration,
        )?));
    }
    Ok(Box::new(FileCaptureSource::from_media(
        Box::new(file),
        path.extension().and_then(|ext| ext.to_str()).unwrap_or(""),
        realtime_pace,
        chunk_duration,
    )?))
}

// FLAC's maximum block is 65,535 frames, and the supported lossy audio codecs
// use smaller packets. Decoded PCM retention is bounded by one codec block.
const MAX_PACKET_FRAMES: usize = 65_536;

struct FileCaptureSource {
    format: Option<Box<dyn FormatReader>>,
    decoder: Box<dyn Decoder>,
    track_id: u32,
    sample_rate: u32,
    channels: u16,
    samples: Option<SampleBuffer<f32>>,
    consumed: usize,
    delivered_frames: u64,
    expected_frames: Option<u64>,
    chunk_frames: usize,
    paced: bool,
    pace_start: Option<Instant>,
}

fn invalid(error: impl std::fmt::Display) -> FwError {
    FwError::InvalidRequest(format!("file-replay audio decode failed: {error}"))
}

impl FileCaptureSource {
    fn from_media(
        media: Box<dyn MediaSource>,
        extension: &str,
        paced: bool,
        chunk_duration: Duration,
    ) -> FwResult<Self> {
        let mut hint = Hint::new();
        if !extension.is_empty() {
            hint.with_extension(extension);
        }
        let format = symphonia::default::get_probe()
            .format(
                &hint,
                MediaSourceStream::new(media, Default::default()),
                // Match batch decoding. Gapless MPEG trimming can use an
                // estimated duration in files without a Xing/Info header,
                // which can discard valid speech at the end of a VBR file.
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .map_err(invalid)?
            .format;
        // A media container may have video before its audio. Try its preferred
        // track first and then the remaining tracks the audio registry can read.
        let (track, decoder) = format
            .default_track()
            .into_iter()
            .chain(format.tracks())
            .find_map(|track| {
                symphonia::default::get_codecs()
                    .make(&track.codec_params, &DecoderOptions::default())
                    .ok()
                    .map(|decoder| (track, decoder))
            })
            .ok_or_else(|| {
                invalid("no supported audio track. Use WAV, MP3, M4A/AAC, FLAC, or Ogg")
            })?;
        // AAC's channel configuration can live in AudioSpecificConfig instead
        // of the container metadata. The decoder has already parsed that
        // configuration into its output buffer when it is constructed.
        let sample_rate = track
            .codec_params
            .sample_rate
            .unwrap_or_else(|| decoder.last_decoded().spec().rate);
        let channels = track
            .codec_params
            .channels
            .or_else(|| {
                track
                    .codec_params
                    .channel_layout
                    .map(|layout| layout.into_channels())
            })
            .unwrap_or_else(|| decoder.last_decoded().spec().channels)
            .count();
        let channels = u16::try_from(channels).map_err(invalid)?;
        StreamingResampler::validate_config(sample_rate, channels, 16_000)?;
        let track_id = track.id;
        // FLAC's STREAMINFO count is exact. Other demuxers may estimate their
        // duration, so those counts cannot establish that input was truncated.
        let expected_frames = track
            .codec_params
            .n_frames
            .filter(|_| track.codec_params.codec == CODEC_TYPE_FLAC)
            .map(|frames| {
                // Container duration uses its time base, which can differ from
                // the decoded sample rate (for example in MP4 recordings).
                track.codec_params.time_base.map_or(frames, |base| {
                    (u128::from(frames) * u128::from(base.numer) * u128::from(sample_rate)
                        / u128::from(base.denom))
                    .min(u128::from(u64::MAX)) as u64
                })
            });
        let chunk_frames = (u128::from(sample_rate) * chunk_duration.as_nanos() / 1_000_000_000)
            .clamp(1, usize::MAX as u128) as usize;
        Ok(Self {
            format: Some(format),
            decoder,
            track_id,
            sample_rate,
            channels,
            samples: None,
            consumed: 0,
            delivered_frames: 0,
            expected_frames,
            chunk_frames,
            paced,
            pace_start: None,
        })
    }

    fn next_audio_packet(&mut self, max_wait: Duration) -> FwResult<()> {
        let started = Instant::now();
        loop {
            let Some(format) = self.format.as_mut() else {
                return Ok(());
            };
            let packet = match format.next_packet() {
                Ok(packet) => packet,
                Err(DecodeError::IoError(error))
                    if error.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    self.format = None;
                    if self
                        .expected_frames
                        .is_some_and(|frames| self.delivered_frames < frames)
                    {
                        return Err(invalid("recording ended before its declared audio length"));
                    }
                    return Ok(());
                }
                Err(error) => return Err(invalid(error)),
            };
            if packet.track_id() == self.track_id {
                // A decoder failure ends the stream with an error. Skipping a
                // corrupt packet would silently move later words on the clock.
                let decoded = self.decoder.decode(&packet).map_err(invalid)?;
                let spec = *decoded.spec();
                if spec.rate != self.sample_rate
                    || spec.channels.count() != usize::from(self.channels)
                {
                    return Err(invalid(
                        "sample rate or channel layout changed during replay",
                    ));
                }
                if decoded.capacity() > MAX_PACKET_FRAMES {
                    return Err(invalid("decoded audio packet exceeds the frame limit"));
                }
                let capacity = decoded.capacity() * usize::from(self.channels);
                if self
                    .samples
                    .as_ref()
                    .is_none_or(|buffer| buffer.capacity() < capacity)
                {
                    self.samples = Some(SampleBuffer::new(decoded.capacity() as u64, spec));
                }
                let buffer = self.samples.as_mut().expect("packet buffer allocated");
                buffer.copy_interleaved_ref(decoded);
                self.consumed = 0;
                if !buffer.samples().iter().all(|sample| sample.is_finite()) {
                    return Err(invalid("non-finite sample"));
                }
                if !buffer.samples().is_empty() {
                    return Ok(());
                }
            }
            // Keep cancellation responsive when a container contains many
            // non-audio packets. The driver regains control between polls.
            if started.elapsed() >= max_wait {
                return Ok(());
            }
        }
    }

    fn available_frames(&mut self, max_wait: Duration) -> usize {
        if !self.paced {
            return self.chunk_frames;
        }
        let start = *self.pace_start.get_or_insert_with(Instant::now);
        let poll_start = Instant::now();
        loop {
            let due = (start.elapsed().as_secs_f64() * f64::from(self.sample_rate)) as u64;
            let available = due.saturating_sub(self.delivered_frames);
            if available > 0 {
                return available.min(usize::MAX as u64) as usize;
            }
            let remaining = max_wait.saturating_sub(poll_start.elapsed());
            if remaining.is_zero() {
                return 0;
            }
            std::thread::sleep(super::READ_POLL.min(remaining));
        }
    }
}

impl CaptureSource for FileCaptureSource {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
    fn channels(&self) -> u16 {
        self.channels
    }

    fn read(&mut self, out: &mut [f32], max_wait: Duration) -> FwResult<CaptureRead> {
        if self.format.is_none()
            && self
                .samples
                .as_ref()
                .is_none_or(|buffer| self.consumed == buffer.len())
        {
            return Ok(CaptureRead {
                frames: 0,
                ended: true,
                overrun_frames_dropped: 0,
                discontinuity: None,
            });
        }
        let channels = usize::from(self.channels);
        if out.len() < channels {
            return Err(invalid("read buffer cannot hold a complete frame"));
        }
        let started = Instant::now();
        let allowed = self.available_frames(max_wait).min(out.len() / channels);
        if allowed > 0
            && self
                .samples
                .as_ref()
                .is_none_or(|buffer| self.consumed == buffer.len())
        {
            if let Err(error) = self.next_audio_packet(max_wait.saturating_sub(started.elapsed())) {
                self.stop()?;
                return Err(error);
            }
        }
        let samples = self.samples.as_ref().map_or(&[][..], SampleBuffer::samples);
        let frames = allowed.min((samples.len() - self.consumed) / channels);
        let count = frames * channels;
        out[..count].copy_from_slice(&samples[self.consumed..self.consumed + count]);
        self.consumed += count;
        self.delivered_frames += frames as u64;
        Ok(CaptureRead {
            frames,
            ended: self.format.is_none() && self.consumed == samples.len(),
            overrun_frames_dropped: 0,
            discontinuity: None,
        })
    }

    fn stop(&mut self) -> FwResult<()> {
        self.format = None;
        self.samples = None;
        self.consumed = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::process::Command;
    use std::sync::OnceLock;

    /// Generate synthetic PCM locally and encode it with the required ffmpeg
    /// test dependency. Audio fixtures never enter the repository.
    fn encoded_fixture(
        extension: &str,
        encoder_args: &[&str],
        frames: usize,
        mut sample: impl FnMut(usize) -> i16,
    ) -> Vec<u8> {
        let directory = tempfile::tempdir().unwrap();
        let input = directory.path().join("synthetic.wav");
        let output = directory.path().join(format!("synthetic.{extension}"));
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&input, spec).unwrap();
        for index in 0..frames {
            let value = sample(index);
            writer.write_sample(value).unwrap();
            writer.write_sample(-value).unwrap();
        }
        writer.finalize().unwrap();
        let encoded = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i"])
            .arg(&input)
            .args(encoder_args)
            .args(["-map_metadata", "-1", "-threads", "1"])
            .arg(&output)
            .output()
            .expect("ffmpeg is required for compressed-audio replay tests");
        assert!(
            encoded.status.success(),
            "ffmpeg could not create the {extension} fixture: {}",
            String::from_utf8_lossy(&encoded.stderr)
        );
        std::fs::read(output).unwrap()
    }

    fn sawtooth_sample(index: usize) -> i16 {
        (((index % 129) as i32 - 64) * 300) as i16
    }

    fn flac_fixture() -> &'static [u8] {
        static FLAC: OnceLock<Vec<u8>> = OnceLock::new();
        FLAC.get_or_init(|| encoded_fixture("flac", &["-c:a", "flac"], 5_000, sawtooth_sample))
    }

    fn vbr_fixture(overestimated: bool) -> Vec<u8> {
        let mut noise = 4192_u32;
        encoded_fixture(
            "mp3",
            &[
                "-c:a",
                "libmp3lame",
                "-q:a",
                "2",
                "-write_xing",
                "0",
                "-id3v2_version",
                "0",
            ],
            80_000,
            |index| {
                let noisy = if overestimated {
                    index >= 16_000
                } else {
                    index < 16_000
                };
                if noisy {
                    noise ^= noise << 13;
                    noise ^= noise >> 17;
                    noise ^= noise << 5;
                    (((noise >> 16) as i32 - 32_768) * 24_000 / 32_768) as i16
                } else if overestimated {
                    0
                } else {
                    (15_000.0 * (std::f64::consts::TAU * 440.0 * index as f64 / 16_000.0).sin())
                        as i16
                }
            },
        )
    }

    fn source(bytes: &[u8], extension: &str, paced: bool) -> FileCaptureSource {
        FileCaptureSource::from_media(
            Box::new(std::io::Cursor::new(bytes.to_vec())),
            extension,
            paced,
            Duration::from_millis(11),
        )
        .unwrap_or_else(|error| panic!("{extension} fixture failed to open: {error}"))
    }

    fn collect(source: &mut dyn CaptureSource) -> Vec<f32> {
        let channels = usize::from(source.channels());
        let mut output = Vec::new();
        let mut buffer = [f32::NAN; 257];
        for _ in 0..10_000 {
            let read = source.read(&mut buffer, Duration::ZERO).expect("decode");
            assert_eq!(read.overrun_frames_dropped, 0);
            assert_eq!(read.discontinuity, None);
            assert!(read.frames <= buffer.len() / channels);
            output.extend_from_slice(&buffer[..read.frames * channels]);
            if read.ended {
                assert!(source.read(&mut buffer, Duration::ZERO).unwrap().ended);
                return output;
            }
        }
        panic!("fixture did not terminate");
    }

    #[test]
    fn flac_preserves_every_stereo_sample_across_partial_packet_reads() {
        let mut source = source(flac_fixture(), "flac", false);
        assert_eq!(source.sample_rate(), 16_000);
        assert_eq!(source.channels(), 2);
        let samples = collect(&mut source);
        assert_eq!(samples.len(), 10_000);
        for (index, pair) in samples.chunks_exact(2).enumerate() {
            let value = ((index % 129) as i32 - 64) * 300;
            assert_eq!(pair[0], value as f32 / 32_768.0);
            assert_eq!(pair[1], -value as f32 / 32_768.0);
        }
        assert!(source.samples.as_ref().unwrap().capacity() <= MAX_PACKET_FRAMES * 2);
    }

    #[test]
    fn compressed_formats_decode_finite_native_stereo_audio() {
        for (extension, encoder) in [("mp3", "libmp3lame"), ("ogg", "libvorbis"), ("m4a", "aac")] {
            let bytes = encoded_fixture(extension, &["-c:a", encoder], 5_000, sawtooth_sample);
            let mut source = source(&bytes, extension, false);
            assert_eq!(source.sample_rate(), 16_000, "{extension}");
            assert_eq!(source.channels(), 2, "{extension}");
            let samples = collect(&mut source);
            assert!(
                samples.len() >= 9_000 && samples.len() <= 14_000,
                "{extension}: {} samples",
                samples.len()
            );
            assert!(
                samples.iter().all(|sample| sample.is_finite()),
                "{extension}"
            );
            assert!(
                samples.iter().any(|sample| sample.abs() > 0.1),
                "{extension}"
            );
        }
    }

    #[test]
    fn open_file_capture_uses_content_and_preserves_the_wav_reader() {
        let flac = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
        std::fs::write(flac.path(), flac_fixture()).unwrap();
        let mut decoded = open_file_capture(flac.path(), false, Duration::from_millis(11)).unwrap();
        assert_eq!(collect(&mut *decoded).len(), 10_000);

        let wav = tempfile::Builder::new().suffix(".mp3").tempfile().unwrap();
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(wav.path(), spec).unwrap();
        for value in [-1234_i16, 0, 1234] {
            writer.write_sample(value).unwrap();
        }
        writer.finalize().unwrap();
        let mut decoded = open_file_capture(wav.path(), false, Duration::ZERO).unwrap();
        assert_eq!(
            collect(&mut *decoded),
            vec![-1234.0 / 32768.0, 0.0, 1234.0 / 32768.0]
        );
    }

    #[test]
    fn unpaced_replay_caps_chunks_and_rejects_incomplete_frame_buffers() {
        let mut source = source(flac_fixture(), "flac", false);
        assert!(source.read(&mut [0.0], Duration::ZERO).is_err());
        let mut buffer = [f32::NAN; 1025];
        let read = source.read(&mut buffer, Duration::ZERO).unwrap();
        assert_eq!(read.frames, 176);
        assert!(buffer[read.frames * 2..].iter().all(|value| value.is_nan()));
        assert!(!read.ended);
    }

    #[test]
    fn paced_zero_wait_returns_control_and_stop_is_idempotent() {
        let mut source = source(flac_fixture(), "flac", true);
        source.pace_start = Some(Instant::now());
        source.delivered_frames = 16_000 * 100;
        let read = source.read(&mut [0.0; 16], Duration::ZERO).unwrap();
        assert_eq!(read.frames, 0);
        assert!(!read.ended);
        assert!(source.samples.is_none());
        source.stop().unwrap();
        source.stop().unwrap();
        let read = source.read(&mut [0.0; 16], Duration::ZERO).unwrap();
        assert_eq!(read.frames, 0);
        assert!(read.ended);
    }

    #[test]
    fn invalid_media_and_missing_files_return_errors() {
        assert!(
            FileCaptureSource::from_media(
                Box::new(std::io::Cursor::new(b"not an audio recording".to_vec())),
                "mp3",
                false,
                Duration::ZERO,
            )
            .is_err()
        );
        let directory = tempfile::tempdir().unwrap();
        assert!(
            open_file_capture(
                &directory.path().join("missing.flac"),
                false,
                Duration::ZERO
            )
            .is_err()
        );
        assert!(open_file_capture(directory.path(), false, Duration::ZERO).is_err());
    }

    #[test]
    fn vbr_without_xing_replays_complete_audio_despite_estimated_duration() {
        // The generated no-Xing streams contain five seconds of 16 kHz
        // stereo plus MP3 encoder padding. Noise followed by a 440 Hz tone
        // makes the initial-frame duration estimate too short. Silence
        // followed by noise makes it too long.
        for overestimated in [false, true] {
            let bytes = vbr_fixture(overestimated);
            let mut source = source(&bytes, "mp3", false);
            let estimated = source
                .format
                .as_ref()
                .unwrap()
                .default_track()
                .unwrap()
                .codec_params
                .n_frames
                .unwrap();
            assert_ne!(estimated, 81_216);
            assert_eq!(estimated > 81_216, overestimated);
            let samples = collect(&mut source);
            assert_eq!(samples.len(), 81_216 * 2);
            assert!(samples[128_000..].iter().any(|sample| sample.abs() > 0.1));
        }
    }

    #[test]
    fn truncated_flac_does_not_report_a_complete_recording() {
        let flac = flac_fixture();
        let mut source = source(&flac[..flac.len() - 41], "flac", false);
        for _ in 0..1000 {
            match source.read(&mut [0.0; 256], Duration::ZERO) {
                Err(_) => return,
                Ok(read) => assert!(!read.ended, "truncated FLAC reported success"),
            }
        }
        panic!("truncated stream did not terminate with an error");
    }
}
