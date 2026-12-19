//! In-memory audio decode for browser and Apple imports: MP3, M4A/AAC, WAV,
//! FLAC, and Ogg/Vorbis bytes → 16 kHz mono f32 via symphonia.
//!
//! STREAMING by construction: each decoded packet is downmixed to mono and
//! fed through an incremental linear resampler immediately, so the only
//! buffer that grows with duration is the 16 kHz mono OUTPUT (~230 MB/hour).
//! The first cut accumulated the full interleaved source stream (~1.3
//! GB/hour for 44.1 kHz stereo), which pushed a tab holding 2.4 GB of model
//! weights past the 4 GB wasm ceiling — the allocator aborts with an opaque
//! `unreachable`, which is exactly the trap doctrine says to never ship.
//!
//! The resampler emits bit-identical output to the parent's whole-buffer
//! `audio::resample_mono_linear` reference: the same `idx * src/dst` f64
//! position, the same `floor`/f32-frac interpolation, the same end clamps —
//! only the availability of source samples is chunked, and an output index
//! is emitted only once its right neighbor exists (or the stream has ended,
//! which is when the reference clamps too).
//!
//! The parent's `src/audio.rs` covers file-based decode for the CLI; the
//! downmix here mirrors its reference semantics (mean over channels).

// Also mounted by fw-ios (the phone app's FFI crate), which needs the same
// streaming bytes→PCM decode for imported audio files.
#![cfg(any(target_arch = "wasm32", target_os = "ios", test))]

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_FLAC, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use symphonia::default::{get_codecs, get_probe};

use crate::error::{FwError, FwResult};

pub const TARGET_RATE: u32 = 16_000;

/// Hard duration cap for the browser build, enforced on DECODED samples with
/// a named error (never an allocator abort). Two hours of 16 kHz mono f32 is
/// ~460 MB next to ~2.4 GB of resident model weights.
pub const MAX_OUTPUT_SAMPLES: usize = 2 * 60 * 60 * TARGET_RATE as usize;

// FLAC's maximum block is 65,535 frames; the other supported codecs use
// smaller packets. Bound the additional interleaved and downmix buffers
// independently of recording duration, including malformed packet metadata.
const MAX_PACKET_FRAMES: usize = 65_536;

/// Incremental twin of `audio::resample_mono_linear` (bit-identical output;
/// see module docs). Feed mono source chunks with [`Self::push`], then call
/// [`Self::finish`] once for the clamped tail.
struct StreamingResampler {
    ratio: f64,
    dst_rate: u32,
    src_rate: u32,
    /// Next output index to emit (global, so positions match the reference).
    next_out: usize,
    /// Total source samples pushed so far.
    src_len: usize,
    /// Retained source tail; `tail[0]` is global source index `tail_start`.
    tail: Vec<f32>,
    tail_start: usize,
    out: Vec<f32>,
}

impl StreamingResampler {
    fn new(src_rate: u32, dst_rate: u32) -> Self {
        Self {
            ratio: f64::from(src_rate) / f64::from(dst_rate),
            dst_rate,
            src_rate,
            next_out: 0,
            src_len: 0,
            tail: Vec::new(),
            tail_start: 0,
            out: Vec::new(),
        }
    }

    fn src(&self, global: usize) -> f32 {
        self.tail[global - self.tail_start]
    }

    /// Emit every output whose interpolation window is fully available:
    /// `left + 1 <= src_len - 1`, i.e. the right neighbor exists. End-of-file
    /// clamping belongs to [`Self::finish`], exactly like the reference.
    fn emit_ready(&mut self) -> FwResult<()> {
        if self.src_len < 2 {
            return Ok(());
        }
        let last_full = self.src_len - 1;
        loop {
            let src_pos = self.next_out as f64 * self.ratio;
            let left = src_pos.floor() as usize;
            if left + 1 > last_full {
                break;
            }
            let frac = (src_pos - src_pos.floor()) as f32;
            let l = self.src(left);
            let r = self.src(left + 1);
            self.out.push(l + (r - l) * frac);
            if self.out.len() > MAX_OUTPUT_SAMPLES {
                return Err(FwError::InvalidRequest(format!(
                    "audio exceeds the browser build's {}-hour cap; trim the file or use the CLI",
                    MAX_OUTPUT_SAMPLES / (3600 * TARGET_RATE as usize),
                )));
            }
            self.next_out += 1;
        }
        // Drop the consumed prefix; keep from the next output's left index.
        let keep_from = (self.next_out as f64 * self.ratio).floor() as usize;
        let keep_from = keep_from.min(self.src_len.saturating_sub(1));
        if keep_from > self.tail_start {
            self.tail.drain(..keep_from - self.tail_start);
            self.tail_start = keep_from;
        }
        Ok(())
    }

    fn push(&mut self, mono: &[f32]) -> FwResult<()> {
        self.tail.extend_from_slice(mono);
        self.src_len = self.src_len.checked_add(mono.len()).ok_or_else(|| {
            FwError::InvalidRequest("audio source frame count overflowed".to_string())
        })?;
        self.emit_ready()
    }

    /// Clamped tail + exact output length, mirroring the reference: output
    /// length is `ceil(src_len * dst/src)` (min 1 for non-empty input), and
    /// past-the-end interpolation clamps both neighbors to the last sample.
    fn finish(mut self) -> FwResult<Vec<f32>> {
        if self.src_len == 0 {
            return Ok(Vec::new());
        }
        // Equal rates need no special case: ratio 1.0 already emitted
        // idx→idx copies in `push`; only the final sample (which has no
        // right neighbor until EOF) lands here — same values as the
        // reference's `to_vec` short-circuit.
        let output_len = (((self.src_len as f64) * f64::from(self.dst_rate))
            / f64::from(self.src_rate))
        .ceil() as usize;
        let total = output_len.max(1);
        if total > MAX_OUTPUT_SAMPLES {
            return Err(FwError::InvalidRequest(format!(
                "audio exceeds the browser build's {}-hour cap; trim the file or use the CLI",
                MAX_OUTPUT_SAMPLES / (3600 * TARGET_RATE as usize),
            )));
        }
        // Every remaining output's `left` is >= the retained tail's start:
        // `emit_ready` keeps the tail from `floor(next_out * ratio)` onward,
        // which is exactly the smallest index `finish` can touch.
        let last = self.src_len - 1;
        while self.next_out < total {
            let src_pos = self.next_out as f64 * self.ratio;
            let left = (src_pos.floor() as usize).min(last);
            let right = (left + 1).min(last);
            let frac = (src_pos - src_pos.floor()) as f32;
            let l = self.src(left);
            let r = self.src(right);
            self.out.push(l + (r - l) * frac);
            self.next_out += 1;
        }
        Ok(self.out)
    }
}

/// Decode an audio container held in memory to 16 kHz mono f32 samples,
/// streaming packet-by-packet (see module docs). `ext` is a lowercase
/// extension hint from the picked file's name; empty lets symphonia probe.
pub fn decode_to_16k_mono(bytes: Vec<u8>, ext: &str) -> FwResult<Vec<f32>> {
    decode_to_16k_mono_with_checkpoint(bytes, ext, || Ok(()))
}

/// Decode with a host cancellation checkpoint before probing and between
/// packets, including packets belonging to another track.
pub fn decode_to_16k_mono_with_checkpoint(
    bytes: Vec<u8>,
    ext: &str,
    checkpoint: impl FnMut() -> FwResult<()>,
) -> FwResult<Vec<f32>> {
    decode_source_with_checkpoint(Box::new(std::io::Cursor::new(bytes)), ext, checkpoint)
}

pub(crate) fn decode_source_with_checkpoint(
    mut source: Box<dyn MediaSource>,
    ext: &str,
    mut checkpoint: impl FnMut() -> FwResult<()>,
) -> FwResult<Vec<f32>> {
    use std::io::{Read, Seek};

    checkpoint()?;
    // WAV data lengths are exact, unlike duration estimates in unindexed
    // VBR MP3 files. Identify WAV by its container, not a filename hint.
    let mut header = [0; 12];
    let is_wave = match source.read_exact(&mut header) {
        Ok(()) => &header[..4] == b"RIFF" && &header[8..] == b"WAVE",
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => false,
        Err(e) => {
            return Err(FwError::InvalidRequest(format!(
                "audio header read failed: {e}"
            )));
        }
    };
    source
        .rewind()
        .map_err(|e| FwError::InvalidRequest(format!("audio rewind failed: {e}")))?;
    let mss = MediaSourceStream::new(source, Default::default());
    let mut hint = Hint::new();
    if !ext.is_empty() {
        hint.with_extension(ext);
    }
    let probed = get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| FwError::InvalidRequest(format!("audio probe failed: {e}")))?;
    let mut format = probed.format;

    // A container may put an unsupported track before usable audio. Prefer
    // its default track, then try the remaining tracks with the audio registry.
    let (track, mut decoder) = format
        .default_track()
        .into_iter()
        .chain(format.tracks())
        .find_map(|track| {
            get_codecs()
                .make(&track.codec_params, &DecoderOptions::default())
                .ok()
                .map(|decoder| (track, decoder))
        })
        .ok_or_else(|| {
            FwError::InvalidRequest(
                "no supported audio track; use MP3, M4A/AAC, WAV, FLAC, or Ogg/Vorbis".to_string(),
            )
        })?;
    let track_id = track.id;
    // FLAC STREAMINFO and WAV data lengths describe the full stream. Other
    // formats can estimate duration from early packets, so they cannot prove
    // truncation. Keep default non-gapless decoding for the same reason:
    // MPEG gapless trimming can discard the valid tail of an unindexed VBR.
    let declared_frames = track
        .codec_params
        .n_frames
        .filter(|frames| *frames > 0 && (is_wave || track.codec_params.codec == CODEC_TYPE_FLAC));
    let time_base = track.codec_params.time_base;

    let mut resampler: Option<StreamingResampler> = None;
    let mut sample_buf: Option<SampleBuffer<f32>> = None;
    let mut mono_chunk: Vec<f32> = Vec::new();
    let mut source_format = None;
    loop {
        checkpoint()?;
        let packet = match format.next_packet() {
            Ok(p) => p,
            // Only EOF completes a stream. A reset (for example chained Ogg)
            // must not turn a decoded prefix into a successful full import.
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                return Err(FwError::InvalidRequest(
                    "audio stream changed; chained recordings are not supported".to_string(),
                ));
            }
            Err(e) => {
                return Err(FwError::InvalidRequest(format!("demux failed: {e}")));
            }
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(audio_buf) => {
                let spec = *audio_buf.spec();
                let channels = spec.channels.count();
                if channels == 0 || spec.rate == 0 {
                    return Err(FwError::InvalidRequest(
                        "decoded audio has an invalid sample rate or channel layout".to_string(),
                    ));
                }
                if audio_buf.capacity() > MAX_PACKET_FRAMES {
                    return Err(FwError::InvalidRequest(
                        "decoded audio packet exceeds the frame limit".to_string(),
                    ));
                }
                if let Some((rate, layout)) = source_format {
                    if spec.rate != rate || spec.channels != layout {
                        return Err(FwError::InvalidRequest(
                            "sample rate or channel layout changed during audio import".to_string(),
                        ));
                    }
                } else {
                    // Read the decoded specification: AAC may carry its
                    // channels only in codec configuration, not track metadata.
                    source_format = Some((spec.rate, spec.channels));
                    resampler = Some(StreamingResampler::new(spec.rate, TARGET_RATE));
                }
                let buf = sample_buf.get_or_insert_with(|| {
                    SampleBuffer::<f32>::new(audio_buf.capacity() as u64, spec)
                });
                if buf.capacity() < audio_buf.capacity() * channels {
                    *buf = SampleBuffer::<f32>::new(audio_buf.capacity() as u64, spec);
                }
                buf.copy_interleaved_ref(audio_buf);
                let interleaved = buf.samples();
                if !interleaved.iter().all(|sample| sample.is_finite()) {
                    return Err(FwError::InvalidRequest(
                        "decoded audio contains a non-finite sample".to_string(),
                    ));
                }
                // Downmix THIS PACKET to mono (mean over channels — the
                // parent `audio::downmix_to_mono` reference semantics).
                let frames = interleaved.len() / channels;
                mono_chunk.clear();
                mono_chunk.reserve(frames);
                if channels == 1 {
                    mono_chunk.extend_from_slice(interleaved);
                } else if channels == 2 {
                    for f in 0..frames {
                        mono_chunk.push((interleaved[2 * f] + interleaved[2 * f + 1]) * 0.5);
                    }
                } else {
                    for f in 0..frames {
                        let frame = &interleaved[f * channels..(f + 1) * channels];
                        let sum: f32 = frame.iter().copied().sum();
                        mono_chunk.push(sum / channels as f32);
                    }
                }
                if !mono_chunk.iter().all(|sample| sample.is_finite()) {
                    return Err(FwError::InvalidRequest(
                        "audio downmix produced a non-finite sample".to_string(),
                    ));
                }
                if let Some(rs) = resampler.as_mut() {
                    rs.push(&mono_chunk)?;
                }
            }
            // Skipping corrupt packets silently shortens the source clock,
            // moving every later word/caption before its actual audio time.
            Err(e) => {
                return Err(FwError::InvalidRequest(format!("decode failed: {e}")));
            }
        }
    }
    let Some(rs) = resampler else {
        return Err(FwError::InvalidRequest(
            "decoded zero audio samples".to_string(),
        ));
    };
    if let Some(frames) = declared_frames {
        let expected = match time_base {
            Some(base) if base.denom != 0 => {
                u128::from(frames) * u128::from(base.numer) * u128::from(rs.src_rate)
                    / u128::from(base.denom)
            }
            Some(_) => {
                return Err(FwError::InvalidRequest(
                    "invalid audio time base".to_string(),
                ));
            }
            None => u128::from(frames),
        };
        if (rs.src_len as u128) < expected {
            return Err(FwError::InvalidRequest(
                "recording ended before its declared audio length".to_string(),
            ));
        }
    }
    let out = rs.finish()?;
    checkpoint()?;
    if out.is_empty() {
        return Err(FwError::InvalidRequest(
            "decoded zero audio samples".to_string(),
        ));
    }
    Ok(out)
}

/// Leading-silence detection (bd-m2jm): whisper hallucinates on silence (a
/// silent first window free-runs the decoder, often in a random language), so
/// the playground trims leading silence BEFORE the model hears anything and
/// adds the trimmed offset back to every emitted timestamp.
///
/// Energy-based and conservative: 100 ms RMS frames; a frame counts as sound
/// above max(-60 dBFS, 2% of the loudest frame); half a second of pre-roll is
/// kept before the first sound so onsets are never clipped; nothing is
/// trimmed unless there is more than a second to skip.
pub fn leading_silence_samples(samples: &[f32]) -> usize {
    const FRAME: usize = 1_600; // 100 ms at 16 kHz
    const PRE_ROLL: usize = 8_000; // 0.5 s
    const MIN_TRIM: usize = 16_000; // only bother past 1 s
    if samples.len() < 2 * FRAME {
        return 0;
    }
    let mut rms = Vec::with_capacity(samples.len() / FRAME);
    for frame in samples.chunks(FRAME) {
        let energy: f64 = frame.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        rms.push((energy / frame.len() as f64).sqrt());
    }
    let peak = rms.iter().copied().fold(0.0f64, f64::max);
    let threshold = (peak * 0.02).max(1e-3); // 1e-3 ≈ -60 dBFS
    let first_sound = match rms.iter().position(|&v| v >= threshold) {
        Some(i) => i,
        None => return 0, // all silence: trim nothing, let the engine see it
    };
    let start = (first_sound * FRAME).saturating_sub(PRE_ROLL);
    if start < MIN_TRIM { 0 } else { start }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::Cursor;
    use std::process::Command;

    fn pcm_wav(
        rate: u32,
        channels: u16,
        frames: usize,
        mut sample: impl FnMut(usize, u16) -> i16,
    ) -> Vec<u8> {
        let mut bytes = Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(&mut bytes, spec).unwrap();
        for frame in 0..frames {
            for channel in 0..channels {
                writer.write_sample(sample(frame, channel)).unwrap();
            }
        }
        writer.finalize().unwrap();
        bytes.into_inner()
    }

    /// ffmpeg's own Vorbis encoder is in every build, libvorbis often is not.
    /// It writes stereo only.
    const VORBIS: &[&str] = &["-c:a", "vorbis", "-strict", "-2"];

    /// FFmpeg is a required test dependency. Fixtures are synthesized locally
    /// from deterministic PCM and never stored as repository audio assets.
    fn encode(wav: &[u8], extension: &str, encoder_args: &[&str]) -> Vec<u8> {
        let directory = tempfile::tempdir().unwrap();
        let input = directory.path().join("synthetic.wav");
        let output = directory.path().join(format!("encoded.{extension}"));
        std::fs::write(&input, wav).unwrap();
        let encoded = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i"])
            .arg(input)
            .args(encoder_args)
            .args(["-map_metadata", "-1", "-threads", "1"])
            .arg(&output)
            .output()
            .expect("ffmpeg is required for portable audio import tests");
        assert!(
            encoded.status.success(),
            "ffmpeg could not create the {extension} fixture: {}",
            String::from_utf8_lossy(&encoded.stderr)
        );
        std::fs::read(output).unwrap()
    }

    fn sample(frame: usize, channel: u16) -> i16 {
        let value = (((frame % 129) as i32 - 64) * 300) as i16;
        if channel == 0 { value } else { value / 2 }
    }

    fn reference_resample(mono: &[f32], rate: u32) -> Vec<f32> {
        let length = (mono.len() as f64 * f64::from(TARGET_RATE) / f64::from(rate)).ceil();
        (0..length as usize)
            .map(|index| {
                let position = index as f64 * f64::from(rate) / f64::from(TARGET_RATE);
                let left = (position.floor() as usize).min(mono.len() - 1);
                let right = (left + 1).min(mono.len() - 1);
                let fraction = (position - position.floor()) as f32;
                mono[left] + (mono[right] - mono[left]) * fraction
            })
            .collect()
    }

    #[test]
    fn flac_preserves_downmixed_samples_and_source_duration() {
        let frames = 9_607;
        let wav = pcm_wav(44_100, 2, frames, sample);
        let flac = encode(&wav, "flac", &["-c:a", "flac"]);
        // The misleading filename hint must not defeat container probing.
        let actual = decode_to_16k_mono(flac, "wav").unwrap();
        let mono: Vec<_> = (0..frames)
            .map(|frame| {
                (f32::from(sample(frame, 0)) / 32_768.0 + f32::from(sample(frame, 1)) / 32_768.0)
                    * 0.5
            })
            .collect();
        assert_eq!(actual, reference_resample(&mono, 44_100));
    }

    #[test]
    fn common_formats_decode_stereo_at_native_rate() {
        let wav = pcm_wav(44_100, 2, 44_100, sample);
        for (extension, encoder_args) in [
            ("wav", &["-c:a", "pcm_s16le"][..]),
            ("flac", &["-c:a", "flac"]),
            ("ogg", VORBIS),
            ("mp3", &["-c:a", "libmp3lame"]),
            ("aac", &["-c:a", "aac"]),
            ("m4a", &["-c:a", "aac"]),
        ] {
            let bytes = encode(&wav, extension, encoder_args);
            let samples = decode_to_16k_mono(bytes, extension)
                .unwrap_or_else(|error| panic!("{extension}: {error}"));
            assert!(
                (14_000..18_000).contains(&samples.len()),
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
    fn usable_audio_track_after_an_unsupported_track_is_selected() {
        let wav = pcm_wav(44_100, 2, 44_100, sample);
        let bytes = encode(
            &wav,
            "mp4",
            &[
                "-map", "0:a", "-map", "0:a", "-c:a:0", "libopus", "-c:a:1", "aac",
            ],
        );
        let format = get_probe()
            .format(
                &Hint::new(),
                MediaSourceStream::new(Box::new(Cursor::new(bytes.clone())), Default::default()),
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .unwrap()
            .format;
        assert_eq!(format.tracks().len(), 2);
        assert!(
            get_codecs()
                .make(&format.tracks()[0].codec_params, &DecoderOptions::default())
                .is_err()
        );
        let samples = decode_to_16k_mono(bytes, "mp4").unwrap();
        assert!((14_000..18_000).contains(&samples.len()));
        assert!(samples.iter().any(|sample| sample.abs() > 0.1));
    }

    #[test]
    fn corrupt_aac_packet_cannot_shorten_the_recording_silently() {
        let wav = pcm_wav(44_100, 2, 44_100, sample);
        let mut bytes = encode(&wav, "m4a", &["-c:a", "aac"]);
        assert!(decode_to_16k_mono(bytes.clone(), "m4a").is_ok());
        let mut format = get_probe()
            .format(
                &Hint::new(),
                MediaSourceStream::new(Box::new(Cursor::new(bytes.clone())), Default::default()),
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .unwrap()
            .format;
        format.next_packet().unwrap();
        let packet = format.next_packet().unwrap();
        // The second stereo AAC packet starts with a channel-pair element.
        // Change it to a single-channel element while retaining its payload
        // and container duration; the decoder must reject that inconsistency.
        assert_eq!(packet.buf()[0] >> 5, 1);
        let offset = bytes
            .windows(packet.buf().len())
            .position(|data| data == packet.buf())
            .unwrap();
        bytes[offset] &= 0x1f;
        let Err(error) = decode_to_16k_mono(bytes, "m4a") else {
            panic!("corrupt AAC packet was silently skipped");
        };
        assert!(error.to_string().contains("decode failed"), "{error}");
    }

    #[test]
    fn truncated_lossless_recordings_are_not_successful_imports() {
        let wav = pcm_wav(16_000, 2, 5_000, sample);
        for (extension, bytes) in [
            ("wav", wav.clone()),
            ("flac", encode(&wav, "flac", &["-c:a", "flac"])),
        ] {
            assert_eq!(
                decode_to_16k_mono(bytes.clone(), extension).unwrap().len(),
                5_000
            );
            let truncated = bytes[..bytes.len() - 41].to_vec();
            assert!(
                decode_to_16k_mono(truncated, extension).is_err(),
                "{extension}: truncated recording was accepted"
            );
        }
    }

    #[test]
    fn chained_ogg_is_not_silently_truncated_at_the_first_stream() {
        let first = pcm_wav(16_000, 2, 8_000, sample);
        let second = pcm_wav(44_100, 2, 22_050, sample);
        let mut chained = encode(&first, "ogg", VORBIS);
        chained.extend(encode(&second, "ogg", VORBIS));
        let error = decode_to_16k_mono(chained, "ogg").unwrap_err();
        assert!(error.to_string().contains("changed"), "{error}");
    }

    #[test]
    fn non_finite_float_wav_samples_are_rejected() {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bytes = Cursor::new(Vec::new());
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut writer = hound::WavWriter::new(&mut bytes, spec).unwrap();
            for value in [0.25, invalid, -0.25] {
                writer.write_sample(value).unwrap();
            }
            writer.finalize().unwrap();
            let error = decode_to_16k_mono(bytes.into_inner(), "wav").unwrap_err();
            assert!(error.to_string().contains("non-finite"), "{error}");
        }
    }

    #[test]
    fn cancellation_is_checked_before_probe_and_between_packets() {
        let cancelled = || FwError::InvalidRequest("cancelled by test".to_string());
        let error =
            decode_to_16k_mono_with_checkpoint(Vec::new(), "", || Err(cancelled())).unwrap_err();
        assert!(error.to_string().contains("cancelled by test"));

        let wav = pcm_wav(16_000, 2, 20_000, sample);
        let flac = encode(&wav, "flac", &["-c:a", "flac"]);
        let mut checks = 0;
        let error = decode_to_16k_mono_with_checkpoint(flac, "flac", || {
            checks += 1;
            if checks == 3 {
                Err(cancelled())
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!(checks, 3);
        assert!(error.to_string().contains("cancelled by test"));
    }

    #[test]
    fn unindexed_vbr_duration_estimates_do_not_drop_or_reject_audio() {
        for overestimated in [false, true] {
            let mut noise = 4192_u32;
            let mut value = 0_i16;
            let wav = pcm_wav(16_000, 2, 80_000, |frame, channel| {
                if channel == 0 {
                    let noisy = if overestimated {
                        frame >= 16_000
                    } else {
                        frame < 16_000
                    };
                    value = if noisy {
                        noise ^= noise << 13;
                        noise ^= noise >> 17;
                        noise ^= noise << 5;
                        (((noise >> 16) as i32 - 32_768) * 24_000 / 32_768) as i16
                    } else if overestimated {
                        0
                    } else {
                        (15_000.0 * (std::f64::consts::TAU * 440.0 * frame as f64 / 16_000.0).sin())
                            as i16
                    };
                }
                if channel == 0 { value } else { value / 2 }
            });
            let mp3 = encode(
                &wav,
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
            );
            let format = get_probe()
                .format(
                    &Hint::new(),
                    MediaSourceStream::new(Box::new(Cursor::new(mp3.clone())), Default::default()),
                    &FormatOptions::default(),
                    &MetadataOptions::default(),
                )
                .unwrap()
                .format;
            let estimated = format
                .default_track()
                .unwrap()
                .codec_params
                .n_frames
                .unwrap();
            assert_ne!(estimated, 81_216);
            assert_eq!(estimated > 81_216, overestimated);
            let samples = decode_to_16k_mono(mp3, "mp3").unwrap();
            assert_eq!(samples.len(), 81_216);
            assert!(samples[64_000..].iter().any(|sample| sample.abs() > 0.1));
        }
    }

    #[test]
    fn resampling_is_independent_of_packet_boundaries() {
        let mono: Vec<_> = (0..11_111)
            .map(|frame| f32::from(sample(frame, 0)) / 32_768.0)
            .collect();
        for rate in [8_000, 16_000, 22_050, 44_100, 48_000, 96_000] {
            let expected = reference_resample(&mono, rate);
            for chunk in [1, 7, 257, 4_096] {
                let mut stream = StreamingResampler::new(rate, TARGET_RATE);
                for samples in mono.chunks(chunk) {
                    stream.push(samples).unwrap();
                    assert!(stream.tail.len() <= chunk + 1);
                }
                assert_eq!(
                    stream.finish().unwrap(),
                    expected,
                    "rate={rate}, chunk={chunk}"
                );
            }
        }
    }

    #[test]
    fn leading_silence_remains_on_the_original_recording_clock() {
        let wav = pcm_wav(16_000, 1, 40_000, |frame, channel| {
            if frame < 32_000 {
                0
            } else {
                sample(frame, channel)
            }
        });
        let flac = encode(&wav, "flac", &["-c:a", "flac"]);
        let samples = decode_to_16k_mono(flac, "flac").unwrap();
        assert_eq!(samples.len(), 40_000);
        assert_eq!(leading_silence_samples(&samples), 24_000);
    }
}
