//! Packet-at-a-time replay of compressed recordings through the live driver.

use std::io::{Read, Seek, SeekFrom};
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
/// PCM and float WAV use the existing strict reader. Encoded WAV and other
/// supported containers are decoded one packet at a time at their native rate
/// and channel layout, then the listen driver's resampler normalizes them.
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
    let is_wave = has_header && &header[..4] == b"RIFF" && &header[8..] == b"WAVE";
    let use_pcm_reader = is_wave && wav_uses_pcm_reader(&mut file)?;
    file.rewind()?;
    if use_pcm_reader {
        return Ok(Box::new(WavCaptureSource::from_reader(
            std::io::BufReader::new(file),
            realtime_pace,
            chunk_duration,
        )?));
    }
    let extension = if is_wave {
        "wav"
    } else {
        path.extension().and_then(|ext| ext.to_str()).unwrap_or("")
    };
    Ok(Box::new(FileCaptureSource::from_media(
        Box::new(file),
        extension,
        realtime_pace,
        chunk_duration,
        is_wave,
    )?))
}

/// Inspect WAV headers without reopening the path or buffering audio.
/// Hound validates PCM byte rates and sample widths before checking that tag;
/// valid compressed WAV can therefore fail with a format error, not merely
/// `Unsupported`. Select the decoder before applying PCM-specific validation.
fn wav_uses_pcm_reader(file: &mut std::fs::File) -> FwResult<bool> {
    let file_len = file.metadata()?.len();
    let mut offset = 12_u64;
    let mut use_pcm_reader = None;
    let mut encoded_block_align = None;
    while offset.checked_add(8).is_some_and(|end| end <= file_len) {
        file.seek(SeekFrom::Start(offset))?;
        let mut header = [0_u8; 8];
        file.read_exact(&mut header)?;
        let size = u64::from(u32::from_le_bytes(header[4..].try_into().unwrap()));
        if &header[..4] == b"data" {
            let use_pcm_reader =
                use_pcm_reader.ok_or_else(|| invalid("WAV audio data precedes its format"))?;
            if encoded_block_align.is_some_and(|align| !size.is_multiple_of(u64::from(align))) {
                return Err(invalid("encoded WAV ends with an incomplete audio block"));
            }
            // Leave audio-length validation to the reader so a damaged tail
            // can still deliver its complete prefix before reporting failure.
            return Ok(use_pcm_reader);
        }
        let end = offset
            .checked_add(8)
            .and_then(|start| start.checked_add(size))
            .ok_or_else(|| invalid("WAV chunk length overflow"))?;
        if end > file_len {
            return Err(invalid("truncated WAV chunk before audio format"));
        }
        if &header[..4] == b"fmt " {
            if use_pcm_reader.is_some() {
                return Err(invalid("WAV contains multiple format chunks before audio"));
            }
            if size < 16 {
                return Err(invalid("incomplete WAV format chunk"));
            }
            let mut format = [0_u8; 16];
            file.read_exact(&mut format)?;
            let tag = u16::from_le_bytes([format[0], format[1]]);
            let channels = u16::from_le_bytes([format[2], format[3]]);
            let block_align = u16::from_le_bytes([format[12], format[13]]);
            let bits = u16::from_le_bytes([format[14], format[15]]);
            if matches!(tag, 2 | 6 | 7 | 0x11) {
                let sample_rate = u32::from_le_bytes(format[4..8].try_into().unwrap());
                // Symphonia builds its time base before decoder construction;
                // reject a zero/unsupported rate before that can panic.
                StreamingResampler::validate_config(sample_rate, channels, 16_000)
                    .map_err(invalid)?;
                if size < 18 {
                    return Err(invalid(
                        "encoded WAV is missing its format extension length",
                    ));
                }
                let mut extra = [0_u8; 2];
                file.read_exact(&mut extra)?;
                let extra_size = u16::from_le_bytes(extra);
                // The packet reader consumes the extension length, not an
                // arbitrary fmt tail. Both parsers must see the same boundary.
                if size != 18 + u64::from(extra_size)
                    || (tag == 0x11 && extra_size != 2)
                    || (tag == 2 && extra_size < 32)
                    || (matches!(tag, 6 | 7) && extra_size != 0)
                {
                    return Err(invalid("inconsistent encoded WAV format extension"));
                }
            }
            if matches!(tag, 2 | 0x11) {
                if !matches!(channels, 1 | 2) || bits != 4 {
                    return Err(invalid("ADPCM WAV requires mono/stereo 4-bit blocks"));
                }
                let header_per_channel = if tag == 2 { 7_u16 } else { 4 };
                let preamble = header_per_channel * channels;
                let payload = block_align.checked_sub(preamble);
                // The pinned decoder calculates block dimensions in u16 and
                // interleaves stereo IMA data in complete eight-byte groups.
                if payload.and_then(|bytes| bytes.checked_mul(8)).is_none()
                    || (tag == 0x11 && channels == 2 && !payload.unwrap().is_multiple_of(8))
                {
                    return Err(invalid("unsupported ADPCM WAV block layout"));
                }
                encoded_block_align = Some(block_align);
            } else if matches!(tag, 6 | 7) {
                if channels == 0 || block_align != channels || bits != 8 {
                    return Err(invalid("G.711 WAV requires one encoded byte per channel"));
                }
                encoded_block_align = Some(block_align);
            }
            // Keep the existing PCM, IEEE float, and extensible PCM/float
            // validation. Other format tags require the packet decoder.
            use_pcm_reader = Some(matches!(tag, 1 | 3 | 0xfffe));
        }
        offset = end
            .checked_add(size & 1)
            .ok_or_else(|| invalid("WAV chunk padding overflow"))?;
    }
    Err(invalid("WAV has no complete format and data headers"))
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
        exact_duration: bool,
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
        // WAV data lengths and FLAC's STREAMINFO count are exact. Other
        // demuxers may estimate duration, so their counts cannot establish
        // truncation. The WAV flag comes from validated content, not a suffix.
        let expected_frames = track
            .codec_params
            .n_frames
            .filter(|_| exact_duration || track.codec_params.codec == CODEC_TYPE_FLAC)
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
            && let Err(error) = self.next_audio_packet(max_wait.saturating_sub(started.elapsed()))
        {
            self.stop()?;
            return Err(error);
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
            false,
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
        for (index, &[left, right]) in samples.as_chunks().0.iter().enumerate() {
            let value = ((index % 129) as i32 - 64) * 300;
            assert_eq!(left, value as f32 / 32_768.0);
            assert_eq!(right, -value as f32 / 32_768.0);
        }
        assert!(source.samples.as_ref().unwrap().capacity() <= MAX_PACKET_FRAMES * 2);
    }

    #[test]
    fn compressed_formats_decode_finite_native_stereo_audio() {
        // ffmpeg's own Vorbis encoder is in every build; libvorbis often is not.
        for (extension, encoder_args) in [
            ("mp3", &["-c:a", "libmp3lame"][..]),
            ("ogg", &["-c:a", "vorbis", "-strict", "-2"]),
            ("m4a", &["-c:a", "aac"]),
        ] {
            let bytes = encoded_fixture(extension, encoder_args, 5_000, sawtooth_sample);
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

    /// Two independently decodable mono IMA blocks with constant predictors.
    /// A zero nibble at step index zero leaves each predictor unchanged.
    fn ima_wav_fixture() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&20_u32.to_le_bytes());
        bytes.extend_from_slice(&0x11_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&16_000_u32.to_le_bytes());
        bytes.extend_from_slice(&(16_000_u32 * 1024 / 2041).to_le_bytes());
        bytes.extend_from_slice(&1024_u16.to_le_bytes());
        bytes.extend_from_slice(&4_u16.to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&2041_u16.to_le_bytes());
        bytes.extend_from_slice(b"fact");
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&4082_u32.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&2048_u32.to_le_bytes());
        for predictor in [1000_i16, -2000] {
            bytes.extend_from_slice(&predictor.to_le_bytes());
            bytes.resize(bytes.len() + 1022, 0);
        }
        let riff_size = u32::try_from(bytes.len() - 8).unwrap();
        bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
        bytes
    }

    #[test]
    fn open_file_capture_replays_encoded_wav_with_bounded_reads() {
        for extension in [".wav", ".mp3"] {
            let file = tempfile::Builder::new()
                .suffix(extension)
                .tempfile()
                .unwrap();
            let mut bytes = ima_wav_fixture();
            // Unknown odd-sized chunks must be skipped with their RIFF padding.
            drop(bytes.splice(12..12, *b"JUNK\x01\x00\x00\x00\x7f\x00"));
            let riff_size = u32::try_from(bytes.len() - 8).unwrap();
            bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
            std::fs::write(file.path(), bytes).unwrap();
            let mut source =
                open_file_capture(file.path(), false, Duration::from_millis(11)).unwrap();
            assert_eq!(source.sample_rate(), 16_000);
            assert_eq!(source.channels(), 1);
            let mut buffer = [f32::NAN; 8192];
            let read = source.read(&mut buffer, Duration::ZERO).unwrap();
            assert_eq!(read.frames, 176);
            assert!(!read.ended);
            assert!(buffer[read.frames..].iter().all(|sample| sample.is_nan()));
            let mut samples = buffer[..read.frames].to_vec();
            samples.extend(collect(&mut *source));
            assert_eq!(samples.len(), 4082);
            assert!(
                samples[..2041]
                    .iter()
                    .all(|sample| *sample == 1000.0 / 32768.0)
            );
            assert!(
                samples[2041..]
                    .iter()
                    .all(|sample| *sample == -2000.0 / 32768.0)
            );
        }
    }

    #[test]
    fn open_file_capture_surfaces_a_damaged_later_encoded_wav_block() {
        for damage in ["step_index", "partial_block", "missing_block"] {
            let file = tempfile::NamedTempFile::new().unwrap();
            let mut bytes = ima_wav_fixture();
            match damage {
                "partial_block" => bytes.truncate(bytes.len() - 511),
                "missing_block" => bytes.truncate(bytes.len() - 1024),
                _ => {
                    // The second block's step index must be in 0..=88.
                    bytes[60 + 1024 + 2] = 89;
                }
            }
            std::fs::write(file.path(), bytes).unwrap();
            let mut source =
                open_file_capture(file.path(), false, Duration::from_millis(11)).unwrap();
            let mut delivered = Vec::new();
            let mut buffer = [0.0; 256];
            let mut failure = None;
            for _ in 0..100 {
                match source.read(&mut buffer, Duration::ZERO) {
                    Ok(read) => {
                        assert!(!read.ended, "damaged WAV must not end successfully");
                        delivered.extend_from_slice(&buffer[..read.frames]);
                        assert!(delivered.len() <= 2041, "damaged block must not be emitted");
                    }
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                }
            }
            let error = failure.expect("damaged block must report an error");
            assert!(
                error
                    .to_string()
                    .contains("file-replay audio decode failed")
            );
            assert_eq!(delivered, vec![1000.0 / 32768.0; 2041]);
            assert!(source.read(&mut buffer, Duration::ZERO).unwrap().ended);
        }
    }

    #[test]
    fn open_file_capture_rejects_unsupported_adpcm_block_layouts() {
        // Reject layouts that the pinned decoder cannot size or deinterleave
        // safely, before constructing that decoder.
        for (channels, block_align, bits) in [
            (0_u16, 1024_u16, 4_u16),
            (3, 1024, 4),
            (1, 0, 4),
            (1, u16::MAX, 4),
            (2, 10, 4),
            (1, 1024, 0),
        ] {
            let file = tempfile::NamedTempFile::new().unwrap();
            let mut bytes = ima_wav_fixture();
            bytes[22..24].copy_from_slice(&channels.to_le_bytes());
            bytes[32..34].copy_from_slice(&block_align.to_le_bytes());
            bytes[34..36].copy_from_slice(&bits.to_le_bytes());
            std::fs::write(file.path(), bytes).unwrap();
            assert!(open_file_capture(file.path(), false, Duration::ZERO).is_err());
        }

        let file = tempfile::NamedTempFile::new().unwrap();
        let mut bytes = ima_wav_fixture();
        bytes[24..28].copy_from_slice(&0_u32.to_le_bytes());
        std::fs::write(file.path(), bytes).unwrap();
        assert!(open_file_capture(file.path(), false, Duration::ZERO).is_err());
    }

    #[test]
    fn open_file_capture_rejects_redefined_or_incomplete_adpcm_layouts() {
        for (channels, block_align) in [(1_u16, 2_u16), (3, 1024), (1, 1024)] {
            let file = tempfile::NamedTempFile::new().unwrap();
            let mut bytes = ima_wav_fixture();
            let mut duplicate_format = bytes[12..40].to_vec();
            duplicate_format[10..12].copy_from_slice(&channels.to_le_bytes());
            duplicate_format[20..22].copy_from_slice(&block_align.to_le_bytes());
            drop(bytes.splice(40..40, duplicate_format));
            let riff_size = u32::try_from(bytes.len() - 8).unwrap();
            bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
            std::fs::write(file.path(), bytes).unwrap();
            assert!(open_file_capture(file.path(), false, Duration::ZERO).is_err());
        }

        let file = tempfile::NamedTempFile::new().unwrap();
        let mut bytes = ima_wav_fixture();
        bytes.pop();
        bytes[56..60].copy_from_slice(&2047_u32.to_le_bytes());
        let riff_size = u32::try_from(bytes.len() - 8).unwrap();
        bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
        std::fs::write(file.path(), bytes).unwrap();
        assert!(
            open_file_capture(file.path(), false, Duration::ZERO).is_err(),
            "a partial final block must not be silently rounded down to EOF"
        );
    }

    #[test]
    fn open_file_capture_rejects_encoded_wav_extension_framing() {
        for tag in [0x11_u16, 6, 7] {
            let original = ima_wav_fixture();
            let mut hidden_format = original[12..40].to_vec();
            hidden_format[20..22].copy_from_slice(&2_u16.to_le_bytes());
            let mut bytes = if tag == 0x11 {
                let mut bytes = original[..40].to_vec();
                // The extra declared fmt bytes hide another fmt from a
                // structural scanner, but the decoder only consumes cbSize.
                bytes[16..20].copy_from_slice(&48_u32.to_le_bytes());
                bytes
            } else {
                let mut bytes = original[..38].to_vec();
                bytes[16..20].copy_from_slice(&18_u32.to_le_bytes());
                bytes[20..22].copy_from_slice(&tag.to_le_bytes());
                bytes[32..34].copy_from_slice(&1_u16.to_le_bytes());
                bytes[34..36].copy_from_slice(&8_u16.to_le_bytes());
                // A forged G.711 extension skips the JUNK header and exposes
                // its hidden fmt payload to the decoder's chunk parser.
                bytes[36..38].copy_from_slice(&8_u16.to_le_bytes());
                bytes.extend_from_slice(b"JUNK");
                bytes.extend_from_slice(&28_u32.to_le_bytes());
                bytes
            };
            bytes.extend_from_slice(&hidden_format);
            bytes.extend_from_slice(&original[40..]);
            let riff_size = u32::try_from(bytes.len() - 8).unwrap();
            bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), bytes).unwrap();
            assert!(
                open_file_capture(file.path(), false, Duration::ZERO).is_err(),
                "format probe and decoder must agree on chunk boundaries"
            );
        }
    }

    #[test]
    fn open_file_capture_keeps_strict_pcm_header_and_tail_validation() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(file.path(), spec).unwrap();
        for sample in [1000_i16, -2000, 3000] {
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();
        let bytes = std::fs::read(file.path()).unwrap();
        let mut bad_header = bytes.clone();
        bad_header[28..32].copy_from_slice(&0_u32.to_le_bytes());
        std::fs::write(file.path(), bad_header).unwrap();
        assert!(open_file_capture(file.path(), false, Duration::ZERO).is_err());

        std::fs::write(file.path(), &bytes[..bytes.len() - 1]).unwrap();
        let mut source = open_file_capture(file.path(), false, Duration::from_millis(11)).unwrap();
        let mut buffer = [0.0; 16];
        let read = source.read(&mut buffer, Duration::ZERO).unwrap();
        assert_eq!(read.frames, 2);
        assert!(!read.ended);
        assert_eq!(&buffer[..2], &[1000.0 / 32768.0, -2000.0 / 32768.0]);
        assert!(source.read(&mut buffer, Duration::ZERO).is_err());
        assert!(source.read(&mut buffer, Duration::ZERO).unwrap().ended);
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
                false,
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
