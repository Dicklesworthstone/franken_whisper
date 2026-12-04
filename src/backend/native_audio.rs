//! Shared waveform-aware audio analysis for native backend adapters.
//!
//! This module provides deterministic, allocation-safe WAV parsing and
//! energy-based speech-region extraction used by native backend runtimes.

use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde_json::{Value, json};

use crate::error::{FwError, FwResult};
use crate::orchestrator::CancellationToken;

const FRAME_MS: u32 = 20;
const MIN_THRESHOLD: f32 = 0.003;
const GAP_BRIDGE_MAX_FRAMES: usize = 2;
const MIN_REGION_FRAMES: usize = 2;
/// PCM scratch stays fixed even for a high sample rate or a long recording.
/// Only one RMS value per analysis frame is retained after each read.
const PCM_ANALYSIS_READ_BYTES: usize = 8 * 1024;
/// Hard bound on private valley candidates retained for one alignment stage.
///
/// The inclusive local-minimum predicate admits every interior frame of a
/// flat low-energy plateau, so the true worst case is one candidate per 20 ms.
/// A 90-minute call therefore needs up to 270,000 candidates. This 2^19 bound
/// covers more than 2.9 hours at that density while retaining a bounded
/// roughly 8 MiB `EnergyValley` vector on 64-bit targets.
const MAX_ENERGY_VALLEY_CANDIDATES: usize = 524_288;
/// Fixed number of frame windows between cooperative cancellation checks.
const ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE: usize = 256;

/// A local minimum in the private frame-RMS trace.  This is transient
/// waveform evidence for timestamp refinement; callers must not serialize it
/// into run output or speaker profiles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct EnergyValley {
    pub timestamp_ms: u64,
    pub rms: f32,
}

/// Private, bounded, timestamp-sorted frame-energy evidence used by alignment.
/// The full RMS trace is intentionally discarded after valley candidates are
/// derived.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EnergyValleyProfile {
    pub frame_ms: u32,
    pub activity_threshold: f32,
    pub valleys: Vec<EnergyValley>,
}

#[derive(Debug, Clone)]
pub(crate) struct AudioRegion {
    pub start_ms: u64,
    pub end_ms: u64,
    pub avg_rms: f32,
}

#[derive(Debug, Clone)]
pub(crate) struct NativeAudioAnalysis {
    pub duration_ms: u64,
    pub sample_rate_hz: u32,
    pub frame_ms: u32,
    pub frame_count: usize,
    pub avg_rms: f32,
    pub max_rms: f32,
    pub activity_threshold: f32,
    pub active_regions: Vec<AudioRegion>,
}

impl NativeAudioAnalysis {
    /// Whether every decoded PCM16 sample is exactly zero (including empty
    /// audio). A nonzero integer sample always contributes positive energy to
    /// its frame, so this test does not impose a gain or duration threshold.
    ///
    /// An empty `active_regions` list is only an energy-VAD estimate: quiet
    /// speech can fall below its floor, and brief speech can fail its minimum
    /// region length. Backends may skip ASR only for digital silence; the
    /// caller's explicit VAD and the model's no-speech policy decide the rest.
    pub(crate) fn is_digital_silence(&self) -> bool {
        self.max_rms == 0.0
    }

    pub(crate) fn as_json(&self) -> Value {
        json!({
            "sample_rate_hz": self.sample_rate_hz,
            "duration_ms": self.duration_ms,
            "frame_ms": self.frame_ms,
            "frame_count": self.frame_count,
            "avg_rms": self.avg_rms,
            "max_rms": self.max_rms,
            "activity_threshold": self.activity_threshold,
            "active_region_count": self.active_regions.len(),
            "active_regions": self.active_regions.iter().map(|r| {
                json!({
                    "start_ms": r.start_ms,
                    "end_ms": r.end_ms,
                    "avg_rms": r.avg_rms,
                })
            }).collect::<Vec<_>>(),
        })
    }
}

#[derive(Debug, Clone)]
struct WavFrameRms {
    sample_rate_hz: u32,
    sample_count: usize,
    frame_rms: Vec<f32>,
}

#[cfg(test)]
pub(crate) fn analyze_wav(
    path: &Path,
    duration_override_ms: Option<u64>,
) -> Result<NativeAudioAnalysis, String> {
    analyze_wav_with_checkpoint(path, duration_override_ms, &mut || Ok(()))
        .map_err(|error| error.to_string())
}

/// Best-effort silence analysis for a native backend. Unsupported audio can
/// bypass this optimization, but an expired stage or cancelled run cannot.
pub(crate) fn analyze_wav_with_token(
    path: &Path,
    duration_override_ms: Option<u64>,
    token: Option<&CancellationToken>,
) -> FwResult<Option<NativeAudioAnalysis>> {
    match analyze_wav_with_checkpoint(path, duration_override_ms, &mut || {
        token.map_or(Ok(()), CancellationToken::checkpoint)
    }) {
        Ok(analysis) => Ok(Some(analysis)),
        Err(error @ (FwError::Cancelled(_) | FwError::StageTimeout { .. })) => Err(error),
        Err(_) => Ok(None),
    }
}

pub(crate) fn analyze_wav_with_checkpoint(
    path: &Path,
    duration_override_ms: Option<u64>,
    checkpoint: &mut impl FnMut() -> FwResult<()>,
) -> FwResult<NativeAudioAnalysis> {
    let wav = parse_pcm16_mono_wav_with_checkpoint(path, checkpoint)?;

    if wav.sample_count == 0 {
        return Ok(NativeAudioAnalysis {
            duration_ms: duration_override_ms.unwrap_or(0),
            sample_rate_hz: wav.sample_rate_hz,
            frame_ms: FRAME_MS,
            frame_count: 0,
            avg_rms: 0.0,
            max_rms: 0.0,
            activity_threshold: MIN_THRESHOLD,
            active_regions: Vec::new(),
        });
    }

    let frame_rms = wav.frame_rms;
    let frame_count = frame_rms.len();
    let (avg_rms, max_rms) = summarize_frame_rms_with_checkpoint(&frame_rms, |_| checkpoint())?;

    // Deterministic adaptive threshold: scales with corpus energy while
    // preserving a conservative floor for quiet speech.
    let activity_threshold =
        ((avg_rms * 1.5).max(MIN_THRESHOLD)).min((max_rms * 0.8).max(MIN_THRESHOLD));

    let mut active = Vec::new();
    active
        .try_reserve_exact(frame_count)
        .map_err(|_| FwError::InvalidRequest("wav activity buffer allocation failed".to_owned()))?;
    for (index, rms) in frame_rms.iter().enumerate() {
        if index % ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE == 0 {
            checkpoint()?;
        }
        active.push(*rms >= activity_threshold);
    }

    let computed_duration_ms = (((wav.sample_count as f64) / (wav.sample_rate_hz as f64)) * 1_000.0)
        .round()
        .max(0.0) as u64;
    bridge_short_gaps_with_checkpoint(&mut active, GAP_BRIDGE_MAX_FRAMES, checkpoint)?;
    let active_regions = active_regions_from_frames_with_checkpoint(
        &frame_rms,
        &active,
        FRAME_MS,
        MIN_REGION_FRAMES,
        computed_duration_ms,
        checkpoint,
    )?;
    checkpoint()?;

    Ok(NativeAudioAnalysis {
        duration_ms: duration_override_ms
            .filter(|value| *value > 0)
            .unwrap_or(computed_duration_ms),
        sample_rate_hz: wav.sample_rate_hz,
        frame_ms: FRAME_MS,
        frame_count,
        avg_rms,
        max_rms,
        activity_threshold,
        active_regions,
    })
}

/// Derive conservative low-energy valley candidates from normalized PCM.
///
/// The helper deliberately returns only local minima below the same adaptive
/// activity threshold used by native audio analysis.  It keeps no waveform or
/// frame-RMS trace after returning, so alignment can refine timestamps without
/// creating a new persisted audio-derived artifact.
pub(crate) fn energy_valleys_from_wav(
    path: &Path,
    token: &CancellationToken,
) -> FwResult<EnergyValleyProfile> {
    token.checkpoint()?;
    let wav = parse_pcm16_mono_wav_with_checkpoint(path, &mut || token.checkpoint())?;
    let frame_rms = wav.frame_rms;
    if frame_rms.len() < 3 {
        return Ok(EnergyValleyProfile {
            frame_ms: FRAME_MS,
            activity_threshold: MIN_THRESHOLD,
            valleys: Vec::new(),
        });
    }

    let (avg_rms, max_rms) =
        summarize_frame_rms_with_checkpoint(&frame_rms, |_| token.checkpoint())?;
    let activity_threshold =
        ((avg_rms * 1.5).max(MIN_THRESHOLD)).min((max_rms * 0.8).max(MIN_THRESHOLD));

    let valleys = collect_energy_valleys(&frame_rms, activity_threshold, token)?;

    Ok(EnergyValleyProfile {
        frame_ms: FRAME_MS,
        activity_threshold,
        valleys,
    })
}

fn summarize_frame_rms_with_checkpoint<F>(
    frame_rms: &[f32],
    mut checkpoint: F,
) -> FwResult<(f32, f32)>
where
    F: FnMut(usize) -> FwResult<()>,
{
    let mut sum = 0.0_f32;
    let mut max = 0.0_f32;
    for (offset, rms) in frame_rms.iter().copied().enumerate() {
        if offset % ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE == 0 {
            checkpoint(offset)?;
        }
        sum += rms;
        max = max.max(rms);
    }
    checkpoint(frame_rms.len())?;
    let average = if frame_rms.is_empty() {
        0.0
    } else {
        sum / frame_rms.len() as f32
    };
    Ok((average, max))
}

fn collect_energy_valleys(
    frame_rms: &[f32],
    activity_threshold: f32,
    token: &CancellationToken,
) -> FwResult<Vec<EnergyValley>> {
    collect_energy_valleys_with_checkpoint(frame_rms, activity_threshold, |_| token.checkpoint())
}

fn collect_energy_valleys_with_checkpoint<F>(
    frame_rms: &[f32],
    activity_threshold: f32,
    mut checkpoint: F,
) -> FwResult<Vec<EnergyValley>>
where
    F: FnMut(usize) -> FwResult<()>,
{
    let mut valleys = Vec::new();
    for (offset, window) in frame_rms.windows(3).enumerate() {
        if offset % ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE == 0 {
            checkpoint(offset)?;
        }
        let rms = window[1];
        if !(rms.is_finite() && rms < activity_threshold && rms <= window[0] && rms <= window[2]) {
            continue;
        }
        if valleys.len() == MAX_ENERGY_VALLEY_CANDIDATES {
            return Err(FwError::InvalidRequest(format!(
                "energy-valley evidence exceeds retained-candidate cap of {MAX_ENERGY_VALLEY_CANDIDATES}; snapping failed closed"
            )));
        }
        valleys.push(EnergyValley {
            timestamp_ms: (offset as u64 + 1).saturating_mul(u64::from(FRAME_MS)),
            rms,
        });
    }
    checkpoint(frame_rms.len().saturating_sub(2))?;
    Ok(valleys)
}

fn parse_pcm16_mono_wav_with_checkpoint(
    path: &Path,
    checkpoint: &mut impl FnMut() -> FwResult<()>,
) -> FwResult<WavFrameRms> {
    checkpoint()?;
    let file = crate::audio::open_regular_wav(path)?;
    let file_len = file.metadata().map_err(FwError::Io)?.len();
    if file_len < 44 {
        return Err(FwError::InvalidRequest(format!(
            "wav too small: {file_len} bytes"
        )));
    }

    let mut reader = BufReader::with_capacity(PCM_ANALYSIS_READ_BYTES, file);

    let mut header = [0u8; 12];
    reader.read_exact(&mut header).map_err(FwError::Io)?;
    if header.get(0..4) != Some(b"RIFF") || header.get(8..12) != Some(b"WAVE") {
        return Err(FwError::InvalidRequest(
            "unsupported wav container; expected RIFF/WAVE".to_owned(),
        ));
    }

    let mut sample_rate_hz: Option<u32> = None;
    let mut channels: Option<u16> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut audio_format: Option<u16> = None;
    let mut data_offset: Option<u64> = None;
    let mut data_len: Option<u32> = None;

    loop {
        checkpoint()?;
        let chunk_start = reader.stream_position().map_err(FwError::Io)?;
        if chunk_start == file_len {
            break;
        }
        if chunk_start > file_len || file_len - chunk_start < 8 {
            return Err(FwError::InvalidRequest(
                "truncated wav chunk header".to_owned(),
            ));
        }

        let mut chunk_header = [0u8; 8];
        match reader.read_exact(&mut chunk_header) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Err(FwError::InvalidRequest(
                    "truncated wav chunk header".to_owned(),
                ));
            }
            Err(error) => {
                return Err(FwError::Io(error));
            }
        }

        let chunk_id = &chunk_header[0..4];
        let chunk_size = u32::from_le_bytes([
            chunk_header[4],
            chunk_header[5],
            chunk_header[6],
            chunk_header[7],
        ]);
        let data_start = reader.stream_position().map_err(FwError::Io)?;
        let data_end = data_start
            .checked_add(u64::from(chunk_size))
            .ok_or_else(|| FwError::InvalidRequest("wav chunk end overflows".to_owned()))?;
        if data_end > file_len {
            return Err(FwError::InvalidRequest(
                "truncated wav chunk body".to_owned(),
            ));
        }
        let padded_end = data_end
            .checked_add(u64::from(chunk_size & 1))
            .ok_or_else(|| FwError::InvalidRequest("wav chunk padding overflows".to_owned()))?;
        if padded_end > file_len {
            return Err(FwError::InvalidRequest(
                "truncated wav chunk padding".to_owned(),
            ));
        }

        if chunk_id == b"fmt " {
            if chunk_size < 16 {
                return Err(FwError::InvalidRequest("invalid wav fmt chunk".to_owned()));
            }
            let mut fmt = [0u8; 16];
            reader.read_exact(&mut fmt).map_err(FwError::Io)?;
            audio_format = Some(u16::from_le_bytes([fmt[0], fmt[1]]));
            channels = Some(u16::from_le_bytes([fmt[2], fmt[3]]));
            sample_rate_hz = Some(u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]));
            bits_per_sample = Some(u16::from_le_bytes([fmt[14], fmt[15]]));
            if chunk_size > 16 {
                reader
                    .seek(SeekFrom::Current((chunk_size - 16) as i64))
                    .map_err(FwError::Io)?;
            }
        } else if chunk_id == b"data" {
            data_offset = Some(data_start);
            data_len = Some(chunk_size);
            reader
                .seek(SeekFrom::Current(chunk_size as i64))
                .map_err(FwError::Io)?;
        } else {
            reader
                .seek(SeekFrom::Current(chunk_size as i64))
                .map_err(FwError::Io)?;
        }

        // Chunks are word-aligned.
        if chunk_size % 2 == 1 {
            reader.seek(SeekFrom::Current(1)).map_err(FwError::Io)?;
        }
    }

    let sample_rate_hz = sample_rate_hz
        .ok_or_else(|| FwError::InvalidRequest("missing wav fmt sample_rate".to_owned()))?;
    let channels =
        channels.ok_or_else(|| FwError::InvalidRequest("missing wav fmt channels".to_owned()))?;
    let bits_per_sample = bits_per_sample
        .ok_or_else(|| FwError::InvalidRequest("missing wav fmt bits_per_sample".to_owned()))?;
    let audio_format = audio_format
        .ok_or_else(|| FwError::InvalidRequest("missing wav fmt audio_format".to_owned()))?;
    let data_offset =
        data_offset.ok_or_else(|| FwError::InvalidRequest("missing wav data chunk".to_owned()))?;
    let data_len =
        data_len.ok_or_else(|| FwError::InvalidRequest("missing wav data chunk".to_owned()))?;

    if audio_format != 1 {
        return Err(FwError::InvalidRequest(format!(
            "unsupported wav audio_format={audio_format}; expected PCM (1)"
        )));
    }
    if channels != 1 {
        return Err(FwError::InvalidRequest(format!(
            "unsupported wav channels={channels}; expected mono (1)"
        )));
    }
    if bits_per_sample != 16 {
        return Err(FwError::InvalidRequest(format!(
            "unsupported wav bits_per_sample={bits_per_sample}; expected 16"
        )));
    }
    if sample_rate_hz == 0 {
        return Err(FwError::InvalidRequest(
            "invalid wav sample_rate 0".to_owned(),
        ));
    }

    if data_len % 2 != 0 {
        return Err(FwError::InvalidRequest(
            "wav data chunk ends inside a PCM frame".to_owned(),
        ));
    }

    reader
        .seek(SeekFrom::Start(data_offset))
        .map_err(FwError::Io)?;

    let data_len_usize = usize::try_from(data_len)
        .map_err(|_| FwError::InvalidRequest("wav data length exceeds usize".to_owned()))?;
    let frame_samples = (((sample_rate_hz as u64) * (FRAME_MS as u64)) / 1_000)
        .max(1)
        .try_into()
        .unwrap_or(1usize);
    let frame_rms = read_pcm16_frame_rms_with_checkpoint(
        &mut reader,
        data_len_usize,
        frame_samples,
        checkpoint,
    )?;
    let final_file_len = reader.get_ref().metadata().map_err(FwError::Io)?.len();
    if final_file_len != file_len {
        return Err(FwError::InvalidRequest(
            "wav size changed during parse".to_owned(),
        ));
    }

    Ok(WavFrameRms {
        sample_rate_hz,
        sample_count: data_len_usize / 2,
        frame_rms,
    })
}

/// Decode directly into the original scalar RMS accumulation order. Read and
/// frame boundaries are independent: odd short reads carry one PCM byte, and
/// a frame can span any number of fixed-size buffers without retaining PCM.
fn read_pcm16_frame_rms_with_checkpoint(
    reader: &mut impl Read,
    data_len: usize,
    frame_samples: usize,
    checkpoint: &mut impl FnMut() -> FwResult<()>,
) -> FwResult<Vec<f32>> {
    if !data_len.is_multiple_of(2) {
        return Err(FwError::InvalidRequest(
            "wav data chunk ends inside a PCM frame".to_owned(),
        ));
    }
    let frame_samples = frame_samples.max(1);
    let mut frame_rms = Vec::new();
    frame_rms
        .try_reserve_exact((data_len / 2).div_ceil(frame_samples))
        .map_err(|_| {
            FwError::InvalidRequest("wav frame RMS buffer allocation failed".to_owned())
        })?;
    let mut frame_len = 0usize;
    let mut sum_sq = 0.0_f64;
    let mut accumulate = |sample: i16| {
        let normalized = f64::from(sample) / 32768.0;
        sum_sq += normalized * normalized;
        frame_len += 1;
        if frame_len == frame_samples {
            frame_rms.push((sum_sq / frame_len as f64).sqrt() as f32);
            frame_len = 0;
            sum_sq = 0.0;
        }
    };
    let mut remaining = data_len;
    let mut buf = [0u8; PCM_ANALYSIS_READ_BYTES];
    let mut leftover: Option<u8> = None;

    while remaining > 0 {
        checkpoint()?;
        let to_read = buf.len().min(remaining);
        let read = reader.read(&mut buf[..to_read]).map_err(FwError::Io)?;
        if read == 0 {
            return Err(FwError::InvalidRequest(
                "wav data chunk truncated during read".to_owned(),
            ));
        }
        remaining = remaining.saturating_sub(read);

        let mut start = 0usize;
        if let Some(prev) = leftover.take() {
            accumulate(i16::from_le_bytes([prev, buf[0]]));
            start = 1;
        }

        let chunk = &buf[start..read];
        let (pairs, remainder) = chunk.as_chunks::<2>();
        for pair in pairs {
            accumulate(i16::from_le_bytes(*pair));
        }
        if let Some(remainder) = remainder.first() {
            leftover = Some(*remainder);
        }
    }

    if leftover.is_some() {
        return Err(FwError::InvalidRequest(
            "wav data chunk ends inside a PCM frame".to_owned(),
        ));
    }
    if frame_len > 0 {
        frame_rms.push((sum_sq / frame_len as f64).sqrt() as f32);
    }
    checkpoint()?;

    Ok(frame_rms)
}

/// Retained scalar reference for exact streaming-equivalence tests.
#[cfg(test)]
fn compute_frame_rms_with_checkpoint(
    samples: &[i16],
    frame_samples: usize,
    checkpoint: &mut impl FnMut() -> FwResult<()>,
) -> FwResult<Vec<f32>> {
    let mut out = Vec::new();
    for (index, chunk) in samples.chunks(frame_samples.max(1)).enumerate() {
        if index % 64 == 0 {
            checkpoint()?;
        }
        if chunk.is_empty() {
            continue;
        }
        let mut sum_sq = 0.0_f64;
        for (batch_index, batch) in chunk.chunks(16 * 1024).enumerate() {
            if batch_index > 0 {
                checkpoint()?;
            }
            sum_sq = batch.iter().fold(sum_sq, |acc, value| {
                let normalized = (*value as f64) / 32768.0;
                acc + (normalized * normalized)
            });
        }
        let rms = (sum_sq / (chunk.len() as f64)).sqrt() as f32;
        out.push(rms);
    }
    checkpoint()?;
    Ok(out)
}

fn bridge_short_gaps_with_checkpoint(
    active: &mut [bool],
    max_gap_frames: usize,
    checkpoint: &mut impl FnMut() -> FwResult<()>,
) -> FwResult<()> {
    checkpoint()?;
    if active.is_empty() {
        return Ok(());
    }

    let mut idx = 0usize;
    while idx < active.len() {
        if idx.is_multiple_of(ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE) {
            checkpoint()?;
        }
        if active[idx] {
            idx += 1;
            continue;
        }

        let gap_start = idx;
        while idx < active.len() && !active[idx] {
            if idx.is_multiple_of(ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE) {
                checkpoint()?;
            }
            idx += 1;
        }
        let gap_end = idx;
        let gap_len = gap_end.saturating_sub(gap_start);

        if gap_start > 0 && gap_end < active.len() && gap_len <= max_gap_frames {
            for (index, frame) in active[gap_start..gap_end].iter_mut().enumerate() {
                if index % ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE == 0 {
                    checkpoint()?;
                }
                *frame = true;
            }
        }
    }
    checkpoint()
}

fn active_regions_from_frames_with_checkpoint(
    frame_rms: &[f32],
    active: &[bool],
    frame_ms: u32,
    min_region_frames: usize,
    duration_ms: u64,
    checkpoint: &mut impl FnMut() -> FwResult<()>,
) -> FwResult<Vec<AudioRegion>> {
    let mut regions = Vec::new();
    let mut idx = 0usize;

    while idx < active.len() {
        if idx.is_multiple_of(ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE) {
            checkpoint()?;
        }
        if !active[idx] {
            idx += 1;
            continue;
        }

        let start = idx;
        while idx < active.len() && active[idx] {
            if idx.is_multiple_of(ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE) {
                checkpoint()?;
            }
            idx += 1;
        }
        let end = idx;

        if end.saturating_sub(start) < min_region_frames {
            continue;
        }

        let avg_rms = if end > start {
            let mut sum = 0.0_f32;
            for (index, rms) in frame_rms[start..end].iter().copied().enumerate() {
                if index % ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE == 0 {
                    checkpoint()?;
                }
                sum += rms;
            }
            sum / (end - start) as f32
        } else {
            0.0
        };

        let start_ms = ((start as u64) * (frame_ms as u64)).min(duration_ms);
        let end_ms = ((end as u64) * (frame_ms as u64)).min(duration_ms);
        if end_ms <= start_ms {
            continue;
        }

        regions.push(AudioRegion {
            start_ms,
            end_ms,
            avg_rms,
        });
    }

    checkpoint()?;
    Ok(regions)
}

#[cfg(test)]
fn compute_frame_rms(samples: &[i16], frame_samples: usize) -> Vec<f32> {
    compute_frame_rms_with_checkpoint(samples, frame_samples, &mut || Ok(()))
        .expect("unbounded frame RMS")
}

#[cfg(test)]
fn bridge_short_gaps(active: &mut [bool], max_gap_frames: usize) {
    bridge_short_gaps_with_checkpoint(active, max_gap_frames, &mut || Ok(()))
        .expect("unbounded gap bridging");
}

#[cfg(test)]
fn active_regions_from_frames(
    frame_rms: &[f32],
    active: &[bool],
    frame_ms: u32,
    min_region_frames: usize,
    duration_ms: u64,
) -> Vec<AudioRegion> {
    active_regions_from_frames_with_checkpoint(
        frame_rms,
        active,
        frame_ms,
        min_region_frames,
        duration_ms,
        &mut || Ok(()),
    )
    .expect("unbounded active regions")
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use tempfile::tempdir;

    use crate::error::FwError;

    use super::{
        ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE, MAX_ENERGY_VALLEY_CANDIDATES, analyze_wav,
        collect_energy_valleys, collect_energy_valleys_with_checkpoint, energy_valleys_from_wav,
        parse_pcm16_mono_wav_with_checkpoint, summarize_frame_rms_with_checkpoint,
    };

    fn write_pcm16_mono_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
        let data_len = (samples.len() * 2) as u32;
        let mut bytes = Vec::with_capacity(44 + data_len as usize);

        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36u32 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");

        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        let byte_rate = sample_rate * 2;
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes()); // block align
        bytes.extend_from_slice(&16u16.to_le_bytes());

        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }

        std::fs::write(path, bytes).expect("write wav");
    }

    struct MeteredReader<R> {
        inner: R,
        max_chunk: usize,
        max_requested: usize,
        bytes_read: usize,
        calls: usize,
        fail_on_call: Option<usize>,
    }

    impl<R: std::io::Read> std::io::Read for MeteredReader<R> {
        fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
            self.calls += 1;
            self.max_requested = self.max_requested.max(bytes.len());
            assert!(bytes.len() <= super::PCM_ANALYSIS_READ_BYTES);
            if self.fail_on_call == Some(self.calls) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "injected PCM read failure",
                ));
            }
            let limit = bytes.len().min(self.max_chunk);
            let read = self.inner.read(&mut bytes[..limit])?;
            self.bytes_read += read;
            Ok(read)
        }
    }

    fn metered_reader<R: std::io::Read>(inner: R, max_chunk: usize) -> MeteredReader<R> {
        MeteredReader {
            inner,
            max_chunk,
            max_requested: 0,
            bytes_read: 0,
            calls: 0,
            fail_on_call: None,
        }
    }

    #[test]
    fn streamed_frame_rms_is_bit_exact_across_read_and_frame_boundaries() {
        let mut samples = (i16::MIN..=i16::MAX).collect::<Vec<_>>();
        samples.extend([0, -1, 1]);
        let bytes = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect::<Vec<_>>();

        for frame_samples in [1, 3, 319, 320, 441, 4096, 16 * 1024 + 3] {
            let expected = super::compute_frame_rms(&samples, frame_samples)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>();
            for max_chunk in [1, 3, 1023, 8191, 8192] {
                let mut reader = metered_reader(std::io::Cursor::new(&bytes), max_chunk);
                let actual = super::read_pcm16_frame_rms_with_checkpoint(
                    &mut reader,
                    bytes.len(),
                    frame_samples,
                    &mut || Ok(()),
                )
                .expect("streamed frame energies");
                assert_eq!(
                    actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                    expected,
                    "frame_samples={frame_samples}, max_chunk={max_chunk}"
                );
                assert_eq!(reader.bytes_read, bytes.len());
                assert!(reader.max_requested <= super::PCM_ANALYSIS_READ_BYTES);
            }
        }
    }

    #[test]
    fn streamed_frame_rms_bounds_reads_without_recording_sized_pcm_storage() {
        // Generate a long recording at the Read boundary without allocating
        // its PCM in the fixture. Every read must fit the fixed scratch buffer,
        // and only the compact per-frame energies are returned.
        let data_len = 16 * 1024 * 1024 + 2;
        let mut reader = metered_reader(std::io::repeat(0), usize::MAX);
        let rms =
            super::read_pcm16_frame_rms_with_checkpoint(&mut reader, data_len, 320, &mut || Ok(()))
                .expect("bounded streaming analysis");
        assert_eq!(reader.max_requested, super::PCM_ANALYSIS_READ_BYTES);
        assert_eq!(reader.bytes_read, data_len);
        assert_eq!(
            reader.calls,
            data_len.div_ceil(super::PCM_ANALYSIS_READ_BYTES)
        );
        assert_eq!(rms.len(), (data_len / 2).div_ceil(320));
        assert!(rms.iter().all(|value| value.to_bits() == 0));
    }

    #[test]
    fn streamed_frame_rms_checks_cancellation_before_reads_and_after_tail() {
        let data_len = 2 * super::PCM_ANALYSIS_READ_BYTES + 2;
        for (cancel_at, expected_bytes) in
            [(1, 0), (2, super::PCM_ANALYSIS_READ_BYTES), (4, data_len)]
        {
            let mut reader = metered_reader(std::io::repeat(1), usize::MAX);
            let mut checkpoints = 0;
            let error = super::read_pcm16_frame_rms_with_checkpoint(
                &mut reader,
                data_len,
                // Even one unusually large frame must check between reads.
                usize::MAX,
                &mut || {
                    checkpoints += 1;
                    if checkpoints == cancel_at {
                        if cancel_at == 2 {
                            return Err(FwError::StageTimeout {
                                stage: "backend".to_owned(),
                                budget_ms: 19,
                            });
                        }
                        return Err(FwError::Cancelled("stream stopped".to_owned()));
                    }
                    Ok(())
                },
            )
            .expect_err("cancellation must not return partial or completed energy evidence");
            if cancel_at == 2 {
                assert!(matches!(
                    error,
                    FwError::StageTimeout { stage, budget_ms: 19 } if stage == "backend"
                ));
            } else {
                assert!(matches!(
                    error,
                    FwError::Cancelled(message) if message == "stream stopped"
                ));
            }
            assert_eq!(reader.bytes_read, expected_bytes);
            assert_eq!(checkpoints, cancel_at);
        }
    }

    #[test]
    fn streamed_frame_rms_rejects_truncated_data_and_preserves_io_errors() {
        let mut truncated = metered_reader(std::io::Cursor::new([0_u8]), 1);
        let error =
            super::read_pcm16_frame_rms_with_checkpoint(&mut truncated, 2, 320, &mut || Ok(()))
                .expect_err("a final unmatched PCM byte cannot become silence");
        assert!(matches!(
            error,
            FwError::InvalidRequest(message) if message == "wav data chunk truncated during read"
        ));

        let mut failed = metered_reader(std::io::repeat(0), 3);
        failed.fail_on_call = Some(2);
        let error =
            super::read_pcm16_frame_rms_with_checkpoint(&mut failed, 20, 320, &mut || Ok(()))
                .expect_err("I/O failures must remain I/O failures");
        assert!(matches!(
            error,
            FwError::Io(error) if error.kind() == std::io::ErrorKind::PermissionDenied
        ));
        assert_eq!(failed.bytes_read, 3);

        let mut odd = metered_reader(std::io::repeat(0), 1);
        let error = super::read_pcm16_frame_rms_with_checkpoint(&mut odd, 1, 320, &mut || Ok(()))
            .expect_err("an odd data length is not PCM16");
        assert!(matches!(
            error,
            FwError::InvalidRequest(message) if message == "wav data chunk ends inside a PCM frame"
        ));
        assert_eq!(odd.bytes_read, 0);
    }

    #[test]
    fn streamed_wav_analysis_preserves_regions_valleys_and_duration_at_all_rates() {
        let directory = tempdir().expect("temporary directory");
        let path = directory.path().join("streamed-analysis.wav");
        let token = crate::orchestrator::CancellationToken::no_deadline();
        // Low rates exercise the one-sample frame floor, 44.1 kHz exercises
        // frames crossing input buffers, and the final rate puts one frame
        // across multiple reads. Include one- and two-frame bridged gaps and
        // a longer gap that must remain separate.
        for sample_rate in [
            1_u32, 49, 50, 100, 8_000, 16_000, 22_050, 44_100, 192_000, 1_000_000,
        ] {
            let frame_samples = ((u64::from(sample_rate) * 20) / 1_000).max(1) as usize;
            let mut samples = Vec::new();
            for amplitude in [0, 0, 8192, -8192, 0, 8192, 0, 0, -16384, 0, 0, 0, 16384, 0] {
                samples.extend(std::iter::repeat_n(amplitude, frame_samples));
            }
            samples.push(-1);
            write_pcm16_mono_wav(&path, sample_rate, &samples);

            // The previous in-memory scalar reducer is the independent
            // numerical reference; the VAD/valley algorithms are unchanged.
            let rms = super::compute_frame_rms(&samples, frame_samples);
            let mean = rms.iter().copied().sum::<f32>() / rms.len() as f32;
            let max = rms.iter().copied().fold(0.0_f32, f32::max);
            let threshold =
                ((mean * 1.5).max(super::MIN_THRESHOLD)).min((max * 0.8).max(super::MIN_THRESHOLD));
            let duration_ms =
                (samples.len() as f64 / f64::from(sample_rate) * 1_000.0).round() as u64;
            let mut active = rms
                .iter()
                .map(|&value| value >= threshold)
                .collect::<Vec<_>>();
            super::bridge_short_gaps(&mut active, super::GAP_BRIDGE_MAX_FRAMES);
            let regions = super::active_regions_from_frames(
                &rms,
                &active,
                super::FRAME_MS,
                super::MIN_REGION_FRAMES,
                duration_ms,
            );
            for duration_override in [None, Some(0), Some(9)] {
                let expected = super::NativeAudioAnalysis {
                    duration_ms: duration_override
                        .filter(|&value| value > 0)
                        .unwrap_or(duration_ms),
                    sample_rate_hz: sample_rate,
                    frame_ms: super::FRAME_MS,
                    frame_count: rms.len(),
                    avg_rms: mean,
                    max_rms: max,
                    activity_threshold: threshold,
                    active_regions: regions.clone(),
                };
                let actual =
                    super::analyze_wav_with_checkpoint(&path, duration_override, &mut || Ok(()))
                        .expect("streamed WAV analysis");
                assert_eq!(
                    actual.as_json(),
                    expected.as_json(),
                    "sample_rate={sample_rate}"
                );
                assert_eq!(actual.avg_rms.to_bits(), mean.to_bits());
                assert_eq!(actual.max_rms.to_bits(), max.to_bits());
                assert!(!actual.is_digital_silence());
            }
            let valleys = energy_valleys_from_wav(&path, &token).expect("streamed valleys");
            assert_eq!(valleys.activity_threshold.to_bits(), threshold.to_bits());
            assert_eq!(
                valleys.valleys,
                collect_energy_valleys(&rms, threshold, &token).expect("scalar valleys")
            );
        }
    }

    #[test]
    fn native_analysis_preserves_scalar_energy_bits_and_regions() {
        let directory = tempdir().expect("temporary directory");
        let path = directory.path().join("analysis.wav");
        let samples = (i16::MIN..=i16::MAX).collect::<Vec<_>>();
        write_pcm16_mono_wav(&path, 16_000, &samples);
        let analysis = super::analyze_wav_with_checkpoint(&path, None, &mut || Ok(()))
            .expect("checkpointed analysis");

        // Independent scalar reference: retain the pre-change accumulation
        // order so adding cancellation cannot perturb the silence decision.
        let rms = samples
            .chunks(320)
            .map(|frame| {
                let sum = frame.iter().fold(0.0_f64, |sum, &sample| {
                    let value = f64::from(sample) / 32768.0;
                    sum + value * value
                });
                (sum / frame.len() as f64).sqrt() as f32
            })
            .collect::<Vec<_>>();
        let mean = rms.iter().copied().sum::<f32>() / rms.len() as f32;
        let max = rms.iter().copied().fold(0.0_f32, f32::max);
        let threshold =
            ((mean * 1.5).max(super::MIN_THRESHOLD)).min((max * 0.8).max(super::MIN_THRESHOLD));
        assert_eq!(analysis.avg_rms.to_bits(), mean.to_bits());
        assert_eq!(analysis.max_rms.to_bits(), max.to_bits());
        assert_eq!(analysis.activity_threshold.to_bits(), threshold.to_bits());
        assert_eq!(analysis.frame_count, rms.len());
        assert_eq!(analysis.active_regions.len(), 2);
        for region in &analysis.active_regions {
            let start = region.start_ms as usize / super::FRAME_MS as usize;
            let end = (region.end_ms as usize).div_ceil(super::FRAME_MS as usize);
            let expected = rms[start..end].iter().copied().sum::<f32>() / (end - start) as f32;
            assert_eq!(region.avg_rms.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn native_analysis_does_not_swallow_cancellation_as_unavailable_evidence() {
        let directory = tempdir().expect("temporary directory");
        let absent = directory.path().join("absent.wav");
        let token = crate::orchestrator::CancellationToken::already_expired();
        let error = super::analyze_wav_with_token(&absent, None, Some(&token))
            .expect_err("cancellation cannot bypass the silence pre-gate");
        assert!(matches!(error, FwError::Cancelled(_)));
        assert!(
            super::analyze_wav_with_token(&absent, None, None)
                .expect("unavailable optional analysis")
                .is_none()
        );
        let error = super::analyze_wav_with_checkpoint(&absent, None, &mut || {
            Err(FwError::StageTimeout {
                stage: "backend".to_owned(),
                budget_ms: 19,
            })
        })
        .expect_err("the stage deadline must retain its error type");
        assert!(
            matches!(error, FwError::StageTimeout { stage, budget_ms: 19 } if stage == "backend")
        );
    }

    #[test]
    fn native_analysis_scans_remain_cancellable_inside_long_runs() {
        let mut checkpoints = 0;
        let error = super::compute_frame_rms_with_checkpoint(
            &[i16::MAX; 32 * 1024],
            32 * 1024,
            &mut || {
                checkpoints += 1;
                if checkpoints == 2 {
                    Err(FwError::Cancelled("RMS cancelled".to_owned()))
                } else {
                    Ok(())
                }
            },
        )
        .expect_err("even a single large PCM frame must checkpoint between sample batches");
        assert!(matches!(error, FwError::Cancelled(message) if message == "RMS cancelled"));
        assert_eq!(checkpoints, 2);

        let mut active = vec![false; 4 * ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE];
        let mut checkpoints = 0;
        let error = super::bridge_short_gaps_with_checkpoint(&mut active, 2, &mut || {
            checkpoints += 1;
            if checkpoints == 4 {
                Err(FwError::Cancelled("gap scan cancelled".to_owned()))
            } else {
                Ok(())
            }
        })
        .expect_err("one long silent span must not hide cancellation");
        assert!(matches!(error, FwError::Cancelled(message) if message == "gap scan cancelled"));
        assert_eq!(checkpoints, 4);

        active.fill(true);
        let rms = vec![0.25; active.len()];
        let mut checkpoints = 0;
        let error = super::active_regions_from_frames_with_checkpoint(
            &rms,
            &active,
            20,
            2,
            30_000,
            &mut || {
                checkpoints += 1;
                if checkpoints == 3 {
                    Err(FwError::Cancelled("region scan cancelled".to_owned()))
                } else {
                    Ok(())
                }
            },
        )
        .expect_err("one long speech span must not hide cancellation");
        assert!(matches!(error, FwError::Cancelled(message) if message == "region scan cancelled"));
        assert_eq!(checkpoints, 3);
    }

    #[test]
    fn silence_has_no_active_regions() {
        let dir = tempdir().expect("tempdir");
        let wav = dir.path().join("silence.wav");
        let samples = vec![0i16; 16_000];
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let analysis = analyze_wav(&wav, None).expect("analysis should succeed");
        assert!(analysis.active_regions.is_empty());
        assert_eq!(analysis.duration_ms, 1_000);
    }

    #[test]
    fn native_silence_admission_preserves_quiet_and_brief_nonzero_pcm() {
        let directory = tempdir().expect("temporary directory");
        let wav = directory.path().join("silence-admission.wav");
        let quiet = (0..16_000)
            .map(|index| if index % 2 == 0 { 1_i16 } else { -1_i16 })
            .collect::<Vec<_>>();
        let mut brief = vec![0_i16; 16_000];
        // Ten milliseconds of full-scale bipolar audio occupies only one
        // 20 ms activity frame, below the two-frame minimum region length.
        for (index, sample) in brief[8_000..8_160].iter_mut().enumerate() {
            *sample = if index % 2 == 0 { i16::MAX } else { i16::MIN };
        }
        let mut final_sample = vec![0_i16; 16_001];
        final_sample[16_000] = -1;

        for samples in [quiet, brief, final_sample] {
            write_pcm16_mono_wav(&wav, 16_000, &samples);
            let analysis = analyze_wav(&wav, None).expect("valid PCM analysis");
            assert!(
                analysis.active_regions.is_empty(),
                "the fixture must exercise the previous false-silence decision"
            );
            assert!(analysis.max_rms > 0.0);
            assert!(
                !analysis.is_digital_silence(),
                "nonzero PCM must reach the ASR model despite energy-VAD filtering"
            );
        }
    }

    #[test]
    fn native_silence_admission_accepts_empty_and_exact_zero_pcm() {
        let directory = tempdir().expect("temporary directory");
        let wav = directory.path().join("digital-silence.wav");
        for samples in [Vec::new(), vec![0_i16], vec![0_i16; 16_001]] {
            write_pcm16_mono_wav(&wav, 16_000, &samples);
            let analysis = analyze_wav(&wav, None).expect("valid PCM analysis");
            assert!(analysis.is_digital_silence());
            assert_eq!(analysis.max_rms, 0.0);
            assert!(analysis.active_regions.is_empty());
        }
    }

    #[test]
    fn tone_has_detectable_active_region() {
        let dir = tempdir().expect("tempdir");
        let wav = dir.path().join("tone.wav");

        let mut samples = vec![0i16; 16_000];
        // 1s of moderate-amplitude pulse train.
        for i in 0..16_000usize {
            if (i / 40) % 2 == 0 {
                samples.push(8_000);
            } else {
                samples.push(-8_000);
            }
        }
        samples.extend(vec![0i16; 16_000]);

        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let analysis = analyze_wav(&wav, None).expect("analysis should succeed");
        assert!(!analysis.active_regions.is_empty());
        assert!(analysis.active_regions[0].start_ms <= 1_100);
        assert!(analysis.active_regions[0].end_ms >= 1_900);
    }

    #[test]
    fn analysis_is_deterministic_for_same_input() {
        let dir = tempdir().expect("tempdir");
        let wav = dir.path().join("deterministic.wav");

        let mut samples = Vec::new();
        samples.extend(vec![0i16; 4_000]);
        samples.extend(vec![7_000i16; 8_000]);
        samples.extend(vec![0i16; 4_000]);
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let first = analyze_wav(&wav, None).expect("first analysis");
        let second = analyze_wav(&wav, None).expect("second analysis");

        assert_eq!(first.duration_ms, second.duration_ms);
        assert_eq!(first.frame_count, second.frame_count);
        assert_eq!(first.active_regions.len(), second.active_regions.len());
        for (a, b) in first
            .active_regions
            .iter()
            .zip(second.active_regions.iter())
        {
            assert_eq!(a.start_ms, b.start_ms);
            assert_eq!(a.end_ms, b.end_ms);
            assert!((a.avg_rms - b.avg_rms).abs() < 1e-9);
        }
    }

    #[test]
    fn energy_valleys_keep_only_low_energy_local_minima() {
        let dir = tempdir().expect("tempdir");
        let wav = dir.path().join("valley.wav");
        let mut samples = Vec::new();
        samples.extend(vec![8_000i16; 320]);
        samples.extend(vec![0i16; 320]);
        samples.extend(vec![8_000i16; 320]);
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let profile =
            energy_valleys_from_wav(&wav, &crate::orchestrator::CancellationToken::no_deadline())
                .expect("derive energy valleys");

        assert_eq!(profile.frame_ms, 20);
        assert!(profile.activity_threshold > 0.0);
        assert!(
            profile
                .valleys
                .iter()
                .any(|valley| valley.timestamp_ms == 20 && valley.rms == 0.0)
        );
    }

    #[test]
    fn energy_valley_candidate_cap_fails_closed_without_partial_profile() {
        assert_eq!(MAX_ENERGY_VALLEY_CANDIDATES, 524_288);
        // A flat low-energy plateau qualifies every interior frame under the
        // inclusive local-minimum predicate, not merely alternating frames.
        let frame_rms = vec![0.0; MAX_ENERGY_VALLEY_CANDIDATES + 3];

        let error = collect_energy_valleys(
            &frame_rms,
            0.05,
            &crate::orchestrator::CancellationToken::no_deadline(),
        )
        .expect_err("candidate cap must reject rather than return a partial profile");
        assert!(error.to_string().contains("retained-candidate cap"));
        assert!(error.to_string().contains("failed closed"));
    }

    #[test]
    fn energy_valley_collection_checks_cancellation_at_fixed_stride() {
        let mut offsets = Vec::new();
        let error = collect_energy_valleys_with_checkpoint(
            &vec![0.0; ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE + 3],
            0.05,
            |offset| {
                offsets.push(offset);
                if offset == ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE {
                    return Err(FwError::Cancelled(
                        "deterministic test cancellation".to_owned(),
                    ));
                }
                Ok(())
            },
        )
        .expect_err("cancellation at the stride checkpoint must prevent a partial profile");
        assert!(matches!(error, FwError::Cancelled(_)));
        assert_eq!(offsets, [0, ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE]);
    }

    #[test]
    fn energy_valley_collection_checks_cancellation_after_partial_tail() {
        let mut offsets = Vec::new();
        let error = collect_energy_valleys_with_checkpoint(
            &vec![0.0; ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE + 3],
            0.05,
            |offset| {
                offsets.push(offset);
                if offset == ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE + 1 {
                    return Err(FwError::Cancelled(
                        "deterministic tail cancellation".to_owned(),
                    ));
                }
                Ok(())
            },
        )
        .expect_err("cancellation after the final partial stride must prevent a stale profile");
        assert!(matches!(error, FwError::Cancelled(_)));
        assert_eq!(
            offsets,
            [
                0,
                ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE,
                ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE + 1,
            ]
        );
    }

    #[test]
    fn energy_valley_rms_summary_checks_cancellation_after_partial_tail() {
        let mut offsets = Vec::new();
        let error = summarize_frame_rms_with_checkpoint(
            &vec![0.25; ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE + 1],
            |offset| {
                offsets.push(offset);
                if offset == ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE + 1 {
                    return Err(FwError::Cancelled(
                        "deterministic summary-tail cancellation".to_owned(),
                    ));
                }
                Ok(())
            },
        )
        .expect_err("cancellation after the RMS-summary tail must prevent stale thresholds");
        assert!(matches!(error, FwError::Cancelled(_)));
        assert_eq!(
            offsets,
            [
                0,
                ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE,
                ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE + 1,
            ]
        );
    }

    #[test]
    fn energy_valley_checkpointed_helpers_check_exact_stride_tail() {
        let mut summary_offsets = Vec::new();
        let summary_error = summarize_frame_rms_with_checkpoint(
            &vec![0.25; ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE],
            |offset| {
                summary_offsets.push(offset);
                if offset == ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE {
                    return Err(FwError::Cancelled(
                        "deterministic exact summary-tail cancellation".to_owned(),
                    ));
                }
                Ok(())
            },
        )
        .expect_err("an exact-stride RMS tail must receive its terminal checkpoint");
        assert!(matches!(summary_error, FwError::Cancelled(_)));
        assert_eq!(summary_offsets, [0, ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE]);

        let mut valley_offsets = Vec::new();
        let valley_error = collect_energy_valleys_with_checkpoint(
            &vec![0.0; ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE + 2],
            0.05,
            |offset| {
                valley_offsets.push(offset);
                if offset == ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE {
                    return Err(FwError::Cancelled(
                        "deterministic exact valley-tail cancellation".to_owned(),
                    ));
                }
                Ok(())
            },
        )
        .expect_err("an exact-stride valley tail must receive its terminal checkpoint");
        assert!(matches!(valley_error, FwError::Cancelled(_)));
        assert_eq!(valley_offsets, [0, ENERGY_VALLEY_SCAN_CHECKPOINT_STRIDE]);
    }

    #[test]
    fn energy_valley_checkpointed_helpers_cover_empty_input() {
        let mut summary_offsets = Vec::new();
        let summary = summarize_frame_rms_with_checkpoint(&[], |offset| {
            summary_offsets.push(offset);
            Ok(())
        })
        .expect("empty RMS summary must remain valid");
        assert_eq!(summary, (0.0, 0.0));
        assert_eq!(summary_offsets, [0]);

        let mut valley_offsets = Vec::new();
        let valleys = collect_energy_valleys_with_checkpoint(&[], 0.05, |offset| {
            valley_offsets.push(offset);
            Ok(())
        })
        .expect("empty valley evidence must remain valid");
        assert!(valleys.is_empty());
        assert_eq!(valley_offsets, [0]);
    }

    #[test]
    fn invalid_header_is_rejected() {
        let dir = tempdir().expect("tempdir");
        let file = dir.path().join("invalid.wav");
        std::fs::write(&file, b"not-a-wav").expect("write invalid data");

        let error = analyze_wav(&file, None).expect_err("invalid wav should fail");
        assert!(
            error.contains("unsupported wav") || error.contains("too small"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn minimal_wav_with_no_samples_is_valid_and_empty() {
        let dir = tempdir().expect("tempdir");
        let wav = dir.path().join("minimal.wav");
        write_pcm16_mono_wav(&wav, 16_000, &[]);

        let analysis = analyze_wav(&wav, None).expect("minimal wav should parse");
        assert_eq!(analysis.duration_ms, 0);
        assert_eq!(analysis.frame_count, 0);
        assert!(analysis.active_regions.is_empty());
    }

    #[test]
    fn corrupt_fmt_chunk_is_rejected() {
        let dir = tempdir().expect("tempdir");
        let wav = dir.path().join("corrupt_fmt.wav");

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36u32).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&(8u32).to_le_bytes()); // invalid (<16 bytes)
        bytes.extend_from_slice(&[0u8; 8]);
        std::fs::write(&wav, bytes).expect("write corrupt wav");

        let error = analyze_wav(&wav, None).expect_err("corrupt fmt should fail");
        assert!(
            error.contains("invalid wav fmt chunk")
                || error.contains("missing wav")
                || error.contains("unsupported")
                || error.contains("too small"),
            "unexpected corrupt fmt error: {error}"
        );
    }

    #[test]
    fn as_json_contains_expected_fields() {
        use super::{AudioRegion, NativeAudioAnalysis};
        let analysis = NativeAudioAnalysis {
            duration_ms: 5000,
            sample_rate_hz: 16_000,
            frame_ms: 20,
            frame_count: 250,
            avg_rms: 0.05,
            max_rms: 0.3,
            activity_threshold: 0.075,
            active_regions: vec![AudioRegion {
                start_ms: 100,
                end_ms: 500,
                avg_rms: 0.1,
            }],
        };
        let json = analysis.as_json();
        assert_eq!(json["sample_rate_hz"], 16_000);
        assert_eq!(json["duration_ms"], 5000);
        assert_eq!(json["frame_count"], 250);
        assert_eq!(json["active_region_count"], 1);
        let regions = json["active_regions"].as_array().expect("array");
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0]["start_ms"], 100);
        assert_eq!(regions[0]["end_ms"], 500);
    }

    #[test]
    fn bridge_short_gaps_fills_short_preserves_long() {
        use super::bridge_short_gaps;
        // Gap of 2 frames (= GAP_BRIDGE_MAX_FRAMES) between two active runs → bridged.
        let mut active = vec![true, true, false, false, true, true];
        bridge_short_gaps(&mut active, 2);
        assert!(active.iter().all(|&v| v), "gap of 2 should be bridged");

        // Gap of 3 frames (> max 2) → NOT bridged.
        let mut active2 = vec![true, false, false, false, true];
        bridge_short_gaps(&mut active2, 2);
        assert!(!active2[1]);
        assert!(!active2[2]);
        assert!(!active2[3]);

        // Empty input → no panic.
        let mut empty: Vec<bool> = vec![];
        bridge_short_gaps(&mut empty, 2);
        assert!(empty.is_empty());
    }

    #[test]
    fn active_regions_filters_short_regions() {
        use super::active_regions_from_frames;
        // Active run of 1 frame with min_region_frames=2 → filtered out.
        let rms = vec![0.1, 0.0, 0.1, 0.1, 0.0];
        let active = vec![true, false, true, true, false];
        let regions = active_regions_from_frames(&rms, &active, 20, 2, 100);
        // Only the 2-frame run at index 2-3 should survive.
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].start_ms, 40);
        assert_eq!(regions[0].end_ms, 80);
    }

    #[test]
    fn compute_frame_rms_max_amplitude() {
        use super::compute_frame_rms;
        // Max amplitude 16-bit: 32767/32768 ≈ 1.0 per sample → RMS ≈ 1.0.
        let samples = vec![i16::MAX; 160]; // one 10ms frame at 16kHz
        let rms = compute_frame_rms(&samples, 160);
        assert_eq!(rms.len(), 1);
        assert!(
            (rms[0] - 1.0).abs() < 0.001,
            "max amplitude RMS ≈ 1.0, got {}",
            rms[0]
        );

        // Silence → RMS 0.
        let silence = vec![0i16; 160];
        let rms_silent = compute_frame_rms(&silence, 160);
        assert!((rms_silent[0] - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn duration_override_zero_falls_back_to_computed() {
        let dir = tempdir().expect("tempdir");
        let wav = dir.path().join("override_zero.wav");
        let samples = vec![0i16; 16_000]; // 1 second at 16kHz
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        // Some(0) is filtered out by `.filter(|value| *value > 0)`.
        let analysis = analyze_wav(&wav, Some(0)).expect("analysis should succeed");
        assert_eq!(
            analysis.duration_ms, 1_000,
            "Some(0) should fall back to computed duration"
        );
    }

    #[test]
    fn duration_override_is_honored_when_positive() {
        let dir = tempdir().expect("tempdir");
        let wav = dir.path().join("override.wav");
        let samples = vec![0i16; 16_000];
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let analysis = analyze_wav(&wav, Some(2_500)).expect("analysis should succeed");
        assert_eq!(analysis.duration_ms, 2_500);
    }

    // ── Task #217 — native_audio.rs edge-case tests ────────────────

    /// Build a custom WAV file with configurable fmt fields.
    fn custom_wav(
        audio_format: u16,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        data_bytes: &[u8],
    ) -> Vec<u8> {
        let data_len = data_bytes.len() as u32;
        let mut bytes = Vec::with_capacity(44 + data_len as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36u32 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");

        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&audio_format.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        let byte_rate = sample_rate * (channels as u32) * (bits_per_sample as u32 / 8);
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        let block_align = channels * (bits_per_sample / 8);
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&bits_per_sample.to_le_bytes());

        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        bytes.extend_from_slice(data_bytes);

        bytes
    }

    #[test]
    fn non_pcm_audio_format_rejected() {
        let dir = tempdir().unwrap();
        let wav_path = dir.path().join("float.wav");
        // audio_format=3 (IEEE float), otherwise valid mono 16-bit.
        let bytes = custom_wav(3, 1, 16_000, 16, &[0u8; 320]);
        std::fs::write(&wav_path, bytes).unwrap();

        let err = analyze_wav(&wav_path, None).unwrap_err();
        let msg = err.clone();
        assert!(
            msg.contains("audio_format=3"),
            "should reject non-PCM format: {msg}"
        );
    }

    #[test]
    fn stereo_and_non_16bit_rejected() {
        let dir = tempdir().unwrap();

        // Stereo file.
        let stereo_path = dir.path().join("stereo.wav");
        let bytes = custom_wav(1, 2, 16_000, 16, &[0u8; 640]);
        std::fs::write(&stereo_path, bytes).unwrap();
        let err = analyze_wav(&stereo_path, None).unwrap_err();
        assert!(err.contains("channels=2"), "should reject stereo: {}", err);

        // 8-bit file.
        let eight_bit_path = dir.path().join("8bit.wav");
        let bytes = custom_wav(1, 1, 16_000, 8, &[0u8; 320]);
        std::fs::write(&eight_bit_path, bytes).unwrap();
        let err = analyze_wav(&eight_bit_path, None).unwrap_err();
        assert!(
            err.contains("bits_per_sample=8"),
            "should reject 8-bit: {}",
            err
        );
    }

    #[test]
    fn missing_data_chunk_rejected() {
        let dir = tempdir().unwrap();
        let wav_path = dir.path().join("no_data.wav");
        // Valid RIFF/WAVE with fmt chunk + unknown filler chunk but no data chunk.
        // Must be ≥ 44 bytes to pass the early size check.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&44u32.to_le_bytes()); // file size - 8
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
        bytes.extend_from_slice(&16_000u32.to_le_bytes());
        bytes.extend_from_slice(&32_000u32.to_le_bytes()); // byte_rate
        bytes.extend_from_slice(&2u16.to_le_bytes()); // block_align
        bytes.extend_from_slice(&16u16.to_le_bytes()); // bits
        // Filler unknown chunk to pad to ≥ 44 bytes.
        bytes.extend_from_slice(b"JUNK");
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 4]);
        std::fs::write(&wav_path, bytes).unwrap();

        let err = analyze_wav(&wav_path, None).unwrap_err();
        assert!(
            err.contains("data chunk"),
            "should reject missing data chunk: {}",
            err
        );
    }

    #[test]
    fn bridge_short_gaps_leading_and_trailing_gaps_not_filled() {
        use super::bridge_short_gaps;

        // Leading gap: should NOT be bridged.
        let mut leading = vec![false, false, true, true];
        bridge_short_gaps(&mut leading, 2);
        assert_eq!(leading, vec![false, false, true, true]);

        // Trailing gap: should NOT be bridged.
        let mut trailing = vec![true, true, false, false];
        bridge_short_gaps(&mut trailing, 2);
        assert_eq!(trailing, vec![true, true, false, false]);
    }

    #[test]
    fn compute_frame_rms_partial_last_frame() {
        use super::compute_frame_rms;

        // 5 samples with frame_size=3 → 2 frames: [s0,s1,s2] and [s3,s4].
        // Values normalized by /32768.0 internally.
        let samples: Vec<i16> = vec![16384, 16384, 16384, 32767, 32767];
        let rms = compute_frame_rms(&samples, 3);
        assert_eq!(rms.len(), 2, "should produce 2 frames (one partial)");

        // Frame 1: RMS of [0.5, 0.5, 0.5] = 0.5
        assert!((rms[0] - 0.5).abs() < 0.01, "frame 0 rms={}", rms[0]);
        // Frame 2: RMS of [~1.0, ~1.0] ≈ 1.0 (partial frame, only 2 samples)
        assert!(rms[1] > 0.99, "frame 1 should be ~1.0, got {}", rms[1]);
    }

    // ── Task #222 — native_audio pass 2 edge-case tests ────────────────

    #[test]
    fn zero_sample_rate_is_rejected() {
        let dir = tempdir().unwrap();
        let wav_path = dir.path().join("zero_rate.wav");
        let bytes = custom_wav(1, 1, 0, 16, &[0u8; 4]);
        std::fs::write(&wav_path, bytes).unwrap();

        let err = analyze_wav(&wav_path, None).unwrap_err();
        assert!(
            err.contains("sample_rate 0"),
            "expected sample_rate error, got: {err}"
        );
    }

    #[test]
    fn odd_sized_chunk_word_aligned_parser_continues() {
        let dir = tempdir().unwrap();
        let wav_path = dir.path().join("odd_chunk.wav");

        // RIFF/WAVE + fmt(16) + unknown "INFO" chunk (3 bytes, odd) + pad + data(4)
        let riff_content_size: u32 = 4 + 24 + 12 + 12;

        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_content_size.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");

        // fmt chunk: PCM, mono, 16kHz, 16-bit
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&16_000u32.to_le_bytes());
        bytes.extend_from_slice(&32_000u32.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());

        // Unknown chunk "INFO" with odd size = 3 bytes + 1 padding byte
        bytes.extend_from_slice(b"INFO");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(b"abc");
        bytes.push(0x00); // word-alignment padding

        // data chunk: 4 bytes = 2 i16 samples
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&[0x00, 0x10, 0x00, 0x20]);

        std::fs::write(&wav_path, bytes).unwrap();

        let analysis = analyze_wav(&wav_path, None).expect("should find data past odd chunk");
        assert!(
            analysis.frame_count >= 1,
            "should parse samples from data chunk after odd-sized INFO chunk"
        );
    }

    #[test]
    fn active_regions_from_frames_avg_rms_computed_correctly() {
        use super::active_regions_from_frames;

        let rms = vec![0.2f32, 0.4f32, 0.0f32];
        let active = vec![true, true, false];
        // frame_ms=20, min_region_frames=1 (so 2-frame region qualifies)
        let regions = active_regions_from_frames(&rms, &active, 20, 1, 60);

        assert_eq!(regions.len(), 1);
        // avg_rms = (0.2 + 0.4) / 2 = 0.3
        assert!(
            (regions[0].avg_rms - 0.3).abs() < 1e-6,
            "expected avg_rms ~0.3, got {}",
            regions[0].avg_rms
        );
        assert_eq!(regions[0].start_ms, 0);
        assert_eq!(regions[0].end_ms, 40); // 2 frames * 20ms
    }

    #[test]
    fn duration_override_on_empty_samples_file() {
        let dir = tempdir().unwrap();
        let wav = dir.path().join("empty_override.wav");
        write_pcm16_mono_wav(&wav, 16_000, &[]);

        // Positive override on empty file — used verbatim.
        let analysis = analyze_wav(&wav, Some(3_000)).expect("should succeed");
        assert_eq!(
            analysis.duration_ms, 3_000,
            "positive override on empty file should be honoured"
        );

        // Some(0) on empty file — unwrap_or(0) path.
        let analysis_zero = analyze_wav(&wav, Some(0)).expect("should succeed");
        assert_eq!(
            analysis_zero.duration_ms, 0,
            "Some(0) on empty file should remain 0"
        );
    }

    #[test]
    fn bridge_short_gaps_boundary_at_max_gap_frames() {
        use super::bridge_short_gaps;

        // Gap of exactly 1 (== max) → bridged.
        let mut exactly_max = vec![true, false, true];
        bridge_short_gaps(&mut exactly_max, 1);
        assert_eq!(
            exactly_max,
            vec![true, true, true],
            "gap of 1 with max=1 should be bridged"
        );

        // Gap of 2 (== max + 1) → NOT bridged.
        let mut over_max = vec![true, false, false, true];
        bridge_short_gaps(&mut over_max, 1);
        assert_eq!(
            over_max,
            vec![true, false, false, true],
            "gap of 2 with max=1 should NOT be bridged"
        );
    }

    // ── Task #227 — native_audio pass 3 edge-case tests ────────────────

    #[test]
    fn parse_wav_rejects_truncated_declared_data() {
        let dir = tempdir().unwrap();
        let wav_path = dir.path().join("maxchunk.wav");

        // Build a WAV where the data chunk has chunk_size = u32::MAX.
        // A torn or malicious declaration must fail closed instead of being
        // clamped into a different logical waveform.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&100u32.to_le_bytes()); // file size (irrelevant)
        bytes.extend_from_slice(b"WAVE");

        // fmt chunk (16 bytes): PCM, mono, 16kHz, 16-bit
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
        bytes.extend_from_slice(&16000u32.to_le_bytes()); // sample rate
        bytes.extend_from_slice(&32000u32.to_le_bytes()); // byte rate
        bytes.extend_from_slice(&2u16.to_le_bytes()); // block align
        bytes.extend_from_slice(&16u16.to_le_bytes()); // bits per sample

        // data chunk with u32::MAX size but only 4 real bytes
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 4]); // 2 samples

        std::fs::write(&wav_path, &bytes).unwrap();
        let error = analyze_wav(&wav_path, None).expect_err("truncated chunk must fail");
        assert!(
            error.contains("truncated wav chunk body"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn parse_wav_rejects_every_partial_chunk_header_length() {
        let dir = tempdir().expect("tempdir");
        let wav_path = dir.path().join("partial-chunk-header.wav");
        write_pcm16_mono_wav(&wav_path, 16_000, &[0_i16; 640]);
        let valid_bytes = std::fs::read(&wav_path).expect("read valid WAV");

        analyze_wav(&wav_path, None).expect("exact EOF after a complete chunk must parse");

        for trailing_len in 1..8 {
            let mut torn_bytes = valid_bytes.clone();
            torn_bytes.extend(std::iter::repeat_n(0_u8, trailing_len));
            let riff_len = u32::try_from(torn_bytes.len() - 8).expect("small fixture length");
            torn_bytes[4..8].copy_from_slice(&riff_len.to_le_bytes());
            std::fs::write(&wav_path, torn_bytes).expect("write torn WAV");

            let error = analyze_wav(&wav_path, None)
                .expect_err("an incomplete RIFF chunk header must fail closed");
            assert!(
                error.contains("truncated wav chunk header"),
                "unexpected error for {trailing_len} trailing bytes: {error}"
            );
        }
    }

    #[test]
    fn odd_byte_data_chunk_is_rejected_as_partial_pcm_frame() {
        let dir = tempdir().unwrap();
        let wav_path = dir.path().join("odd_data.wav");

        // Five data bytes followed by the required RIFF pad byte still contain
        // only two complete PCM16 frames plus one invalid partial frame.
        let data_bytes: &[u8] = &[0x00, 0x40, 0x00, 0x40, 0xFF]; // 2 valid samples + 1 stray byte
        let mut bytes = custom_wav(1, 1, 16000, 16, data_bytes);
        bytes[4..8].copy_from_slice(&42u32.to_le_bytes());
        bytes.push(0);
        std::fs::write(&wav_path, &bytes).unwrap();

        let error = analyze_wav(&wav_path, None).expect_err("partial PCM frame must fail");
        assert!(
            error.contains("ends inside a PCM frame"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn truncated_silence_cannot_satisfy_native_silence_pre_gate() {
        let dir = tempdir().expect("tempdir");
        let wav_path = dir.path().join("torn-silence.wav");
        write_pcm16_mono_wav(&wav_path, 16_000, &[0_i16; 640]);

        let mut bytes = std::fs::read(&wav_path).expect("read fixture");
        bytes.truncate(bytes.len() - 2);
        std::fs::write(&wav_path, bytes).expect("write torn fixture");

        let error = analyze_wav(&wav_path, None)
            .expect_err("torn silence must reach the strict decoder as an error");
        assert!(
            error.contains("truncated wav chunk body"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn silence_truncated_after_sample_read_is_rejected() {
        let dir = tempdir().expect("tempdir");
        let wav_path = dir.path().join("concurrently-torn-silence.wav");
        write_pcm16_mono_wav(&wav_path, 16_000, &[0_i16; 640]);

        // This fixture has exactly two chunks and one data-buffer read. The
        // sixth checkpoint runs after the sample read and immediately before
        // the parser's same-handle stability check.
        let mut checkpoints = 0usize;
        let mut checkpoint = || {
            checkpoints += 1;
            if checkpoints == 6 {
                let file = std::fs::OpenOptions::new()
                    .write(true)
                    .open(&wav_path)
                    .map_err(FwError::Io)?;
                file.set_len(file.metadata().map_err(FwError::Io)?.len() - 2)
                    .map_err(FwError::Io)?;
            }
            Ok(())
        };

        let error = parse_pcm16_mono_wav_with_checkpoint(&wav_path, &mut checkpoint)
            .expect_err("concurrently truncated silence must fail closed");
        assert_eq!(
            checkpoints, 6,
            "fixture must reach the final stability check"
        );
        assert!(
            error.to_string().contains("wav size changed during parse"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn bridge_short_gaps_all_inactive_frames_unchanged() {
        use super::bridge_short_gaps;

        // All false → no mutation, no panic.
        let mut all_inactive = vec![false, false, false, false, false];
        let original = all_inactive.clone();
        bridge_short_gaps(&mut all_inactive, 2);
        assert_eq!(
            all_inactive, original,
            "all-inactive frames should remain unchanged"
        );
    }

    #[test]
    fn active_regions_from_frames_min_region_zero_accepts_all_runs() {
        use super::active_regions_from_frames;

        // With min_region_frames=0, even single-frame active runs should be kept.
        let rms = vec![0.1f32, 0.0, 0.2, 0.0, 0.3];
        let active = vec![true, false, true, false, true];
        let regions = active_regions_from_frames(&rms, &active, 20, 0, 100);
        assert_eq!(
            regions.len(),
            3,
            "min_region_frames=0 should accept all 3 single-frame runs"
        );
        assert_eq!(regions[0].start_ms, 0);
        assert_eq!(regions[0].end_ms, 20);
        assert_eq!(regions[1].start_ms, 40);
        assert_eq!(regions[1].end_ms, 60);
        assert_eq!(regions[2].start_ms, 80);
        assert_eq!(regions[2].end_ms, 100);
    }

    #[test]
    fn compute_frame_rms_empty_samples_returns_empty() {
        use super::compute_frame_rms;

        let rms = compute_frame_rms(&[], 160);
        assert!(
            rms.is_empty(),
            "empty samples should produce no frames, got {} frames",
            rms.len()
        );
    }

    // -- bd-246: native_audio.rs edge-case tests pass 2 --

    #[test]
    fn missing_fmt_chunk_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("no_fmt.wav");
        // Construct a RIFF/WAVE with only a data chunk, no fmt chunk.
        let mut bytes = Vec::new();
        let data_payload = vec![0u8; 100];
        let data_chunk_size = data_payload.len() as u32;
        let file_size = 4 + 8 + data_chunk_size; // "WAVE" + data chunk header + data

        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&file_size.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_chunk_size.to_le_bytes());
        bytes.extend_from_slice(&data_payload);

        std::fs::write(&wav, bytes).unwrap();
        let result = analyze_wav(&wav, None);
        assert!(result.is_err(), "missing fmt chunk should cause error");
        let err = result.unwrap_err();
        assert!(
            err.contains("missing wav fmt"),
            "error should mention missing fmt, got: {err}"
        );
    }

    #[test]
    fn bridge_short_gaps_all_active_no_mutation() {
        use super::bridge_short_gaps;

        let mut active = vec![true, true, true, true, true];
        let original = active.clone();
        bridge_short_gaps(&mut active, 2);
        assert_eq!(active, original, "all-true input should not be mutated");
    }

    #[test]
    fn as_json_with_zero_active_regions() {
        use super::NativeAudioAnalysis;
        let analysis = NativeAudioAnalysis {
            duration_ms: 1000,
            sample_rate_hz: 16000,
            frame_ms: 20,
            frame_count: 50,
            avg_rms: 0.001,
            max_rms: 0.002,
            activity_threshold: 0.003,
            active_regions: vec![],
        };
        let json = analysis.as_json();
        assert_eq!(json["active_region_count"], 0);
        assert!(json["active_regions"].is_array());
        assert_eq!(json["active_regions"].as_array().unwrap().len(), 0);
        assert_eq!(json["duration_ms"], 1000);
    }

    #[test]
    fn negative_amplitude_samples_rms_is_positive() {
        use super::compute_frame_rms;

        // All negative samples including i16::MIN.
        let samples = vec![i16::MIN, -16384, -8192, -4096];
        let rms = compute_frame_rms(&samples, 4);
        assert_eq!(rms.len(), 1, "one frame expected");
        assert!(rms[0] > 0.0, "RMS should be positive for negative samples");
        // i16::MIN = -32768, normalized = -32768/32768 ≈ -1.0
        // RMS should be fairly large (close to 0.6-0.7 range).
        assert!(
            rms[0] > 0.3,
            "RMS of large negative samples should be substantial, got {}",
            rms[0]
        );
    }

    #[test]
    fn analyze_wav_silence_yields_no_active_regions() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("silence.wav");
        // Pure silence: all zero samples, 16kHz, 1 second.
        let samples = vec![0i16; 16_000];
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let analysis = analyze_wav(&wav, None).expect("should parse");
        assert!(
            analysis.active_regions.is_empty(),
            "pure silence should have no active regions, got {}",
            analysis.active_regions.len()
        );
        assert!((analysis.avg_rms - 0.0).abs() < 1e-6);
    }

    // ── Task #260 — native_audio pass 5 edge-case tests ──

    #[test]
    fn analyze_wav_low_sample_rate_exercises_frame_samples_max_guard() {
        // Sample rate of 100 Hz → frame_samples = (100 * 20) / 1000 = 2.
        // Very small frame size, exercises edge of frame computation.
        // All existing tests use 16 kHz (frame_samples = 320).
        let dir = tempdir().unwrap();
        let wav = dir.path().join("low_rate.wav");
        // 100 samples at 100 Hz = 1 second.
        let samples: Vec<i16> = (0..100)
            .map(|i| if i % 2 == 0 { 10_000 } else { -10_000 })
            .collect();
        write_pcm16_mono_wav(&wav, 100, &samples);

        let analysis = analyze_wav(&wav, None).expect("low sample rate should parse");
        assert_eq!(analysis.sample_rate_hz, 100);
        assert_eq!(analysis.duration_ms, 1_000);
        // frame_samples = 2, 100 samples → 50 frames
        assert_eq!(
            analysis.frame_count, 50,
            "100 samples / 2 per frame = 50 frames"
        );
    }

    #[test]
    fn active_regions_from_frames_all_active_single_region() {
        use super::active_regions_from_frames;

        // All frames active → single region spanning the full range.
        // Existing tests always have mixed active/inactive; none test all-active.
        let rms = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let active = vec![true, true, true, true, true];
        let regions = active_regions_from_frames(&rms, &active, 20, 1, 100);
        assert_eq!(regions.len(), 1, "all-active should produce single region");
        assert_eq!(regions[0].start_ms, 0);
        assert_eq!(regions[0].end_ms, 100); // 5 frames * 20ms
        // avg_rms = (0.1 + 0.2 + 0.3 + 0.4 + 0.5) / 5 = 0.3
        assert!(
            (regions[0].avg_rms - 0.3).abs() < 1e-6,
            "avg_rms should be 0.3, got {}",
            regions[0].avg_rms
        );
    }

    #[test]
    fn analyze_wav_activity_threshold_matches_formula() {
        // Verify that activity_threshold is computed as:
        //   ((avg_rms * 1.5).max(MIN_THRESHOLD)).min((max_rms * 0.8).max(MIN_THRESHOLD))
        // No existing test asserts the specific threshold value.
        let dir = tempdir().unwrap();
        let wav = dir.path().join("threshold.wav");
        // Constant amplitude (not silence) so we get predictable RMS.
        let samples = vec![4096i16; 16_000]; // ~0.125 normalized amplitude, 1 second
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let analysis = analyze_wav(&wav, None).expect("should parse");
        // All frames have same RMS → avg_rms == max_rms ≈ 0.125.
        let expected_rms = 4096.0 / 32768.0; // 0.125
        assert!(
            (analysis.avg_rms - expected_rms as f32).abs() < 0.01,
            "avg_rms should be ~{}, got {}",
            expected_rms,
            analysis.avg_rms
        );
        // activity_threshold = min(max(avg*1.5, 0.003), max(max_rms*0.8, 0.003))
        //                    = min(max(0.1875, 0.003), max(0.100, 0.003))
        //                    = min(0.1875, 0.100) = 0.100
        let expected_threshold = (analysis.max_rms * 0.8).max(super::MIN_THRESHOLD);
        assert!(
            (analysis.activity_threshold - expected_threshold).abs() < 0.01,
            "activity_threshold should match formula: expected ~{}, got {}",
            expected_threshold,
            analysis.activity_threshold
        );
    }

    #[test]
    fn compute_frame_rms_single_sample_frames() {
        use super::compute_frame_rms;

        // frame_samples=1 → each sample is its own frame.
        // No existing test uses frame_samples=1.
        let samples: Vec<i16> = vec![0, 16384, -16384, 32767];
        let rms = compute_frame_rms(&samples, 1);
        assert_eq!(rms.len(), 4, "4 samples with frame_size=1 → 4 frames");
        // Frame 0: 0/32768 = 0.0 → RMS = 0.0
        assert!(
            (rms[0] - 0.0).abs() < 1e-6,
            "silence sample RMS should be 0"
        );
        // Frame 1: 16384/32768 = 0.5 → RMS = 0.5
        assert!(
            (rms[1] - 0.5).abs() < 0.01,
            "half-amplitude RMS should be ~0.5, got {}",
            rms[1]
        );
        // Frame 2: -16384/32768 = -0.5 → RMS = 0.5 (squared then sqrt)
        assert!(
            (rms[2] - 0.5).abs() < 0.01,
            "negative half-amplitude RMS should be ~0.5"
        );
        // Frame 3: 32767/32768 ≈ 1.0 → RMS ≈ 1.0
        assert!(
            rms[3] > 0.99,
            "max amplitude RMS should be ~1.0, got {}",
            rms[3]
        );
    }

    #[test]
    fn active_regions_clamp_partial_trailing_frame_to_audio_duration() {
        use super::active_regions_from_frames;

        let rms = vec![0.2f32];
        let active = vec![true];
        let regions = active_regions_from_frames(&rms, &active, 20, 1, 10);

        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].start_ms, 0);
        assert_eq!(regions[0].end_ms, 10);
    }

    #[test]
    fn as_json_multiple_active_regions_serialized() {
        use super::{AudioRegion, NativeAudioAnalysis};

        // Existing tests have 0 or 1 region; none test multiple.
        let analysis = NativeAudioAnalysis {
            duration_ms: 10_000,
            sample_rate_hz: 16_000,
            frame_ms: 20,
            frame_count: 500,
            avg_rms: 0.1,
            max_rms: 0.4,
            activity_threshold: 0.05,
            active_regions: vec![
                AudioRegion {
                    start_ms: 0,
                    end_ms: 2000,
                    avg_rms: 0.2,
                },
                AudioRegion {
                    start_ms: 4000,
                    end_ms: 6000,
                    avg_rms: 0.3,
                },
                AudioRegion {
                    start_ms: 8000,
                    end_ms: 10_000,
                    avg_rms: 0.15,
                },
            ],
        };
        let json = analysis.as_json();
        assert_eq!(json["active_region_count"], 3);
        let regions = json["active_regions"].as_array().expect("array");
        assert_eq!(regions.len(), 3);
        assert_eq!(regions[0]["start_ms"], 0);
        assert_eq!(regions[0]["end_ms"], 2000);
        assert_eq!(regions[1]["start_ms"], 4000);
        assert_eq!(regions[2]["start_ms"], 8000);
        assert_eq!(regions[2]["end_ms"], 10_000);
    }
}
