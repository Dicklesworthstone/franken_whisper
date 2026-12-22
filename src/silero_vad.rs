//! Native Silero VAD for the official 16 kHz safetensors checkpoint.
//!
//! The graph follows `snakers4/silero-vad`'s `TinySileroVAD` at commit
//! `446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4`: learned STFT, four convolutions,
//! a 128-unit LSTM, and a sigmoid speech posterior. Every 512-sample frame
//! carries the preceding 64 samples and recurrent state. PCM stays bounded;
//! only the resulting speech intervals grow with recording duration.
//!
//! This accepts the upstream **safetensors** tensor census, not an ONNX or
//! whisper.cpp GGML file. Model acquisition is explicit; loading never downloads.
//!
//! Model architecture and segmentation behavior are adapted from Silero VAD:
//! Copyright (c) 2020-present Silero Team.
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in
//! all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.

use std::io::Read;
use std::path::Path;

use sha2::{Digest as _, Sha256};

use crate::error::{FwError, FwResult};
use crate::model::VadParams;
use crate::native_engine::Mat;
use crate::native_engine::mel::PcmSource;
use crate::native_engine::nn::{self, LstmRecurrentActivation, LstmState, LstmWeights};
use crate::native_engine::weights::{SafetensorsFile, WeightsManifest, validate};

pub(crate) const SILERO_FRAME_SAMPLES: usize = 512;
const CONTEXT_SAMPLES: usize = 64;
const SAMPLE_RATE: usize = 16_000;
const MAX_MODEL_BYTES: usize = 8 * 1024 * 1024;
type Checkpoint<'a> = &'a (dyn Fn() -> FwResult<()> + Sync);

#[derive(Debug)]
struct Convolution {
    transposed: Mat,
    bias: Vec<f32>,
    input_channels: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
}

impl Convolution {
    fn load(
        file: &SafetensorsFile,
        name: &str,
        stride: usize,
        padding: usize,
        checkpoint: Checkpoint<'_>,
    ) -> FwResult<Self> {
        let weight_name = format!("{name}.weight");
        let (shape, values) = finite_tensor(file, &weight_name, checkpoint)?;
        let [output_channels, input_channels, kernel] = shape.as_slice() else {
            return Err(invalid("convolution weight must have three dimensions"));
        };
        let patch = input_channels * kernel;
        let mut transposed = Mat::zeros(patch, *output_channels);
        for output in 0..*output_channels {
            checkpoint()?;
            for offset in 0..patch {
                transposed.data[offset * output_channels + output] =
                    values[output * patch + offset];
            }
        }
        let bias = if name == "stft_conv" {
            vec![0.0; *output_channels]
        } else {
            finite_tensor(file, &format!("{name}.bias"), checkpoint)?.1
        };
        Ok(Self {
            transposed,
            bias,
            input_channels: *input_channels,
            kernel: *kernel,
            stride,
            padding,
        })
    }

    fn forward(&self, input: &Mat, checkpoint: Checkpoint<'_>) -> FwResult<Mat> {
        checkpoint()?;
        let output = nn::conv1d_wt(
            input,
            &self.transposed,
            self.input_channels,
            self.kernel,
            &self.bias,
            self.stride,
            self.padding,
        )?;
        require_finite(&output.data, "convolution output")?;
        checkpoint()?;
        Ok(output)
    }
}

/// Immutable trained weights. Recurrent state is owned by one detector run.
#[derive(Debug)]
pub(crate) struct SileroVadModel {
    stft: Convolution,
    encoder: [Convolution; 4],
    recurrent: LstmWeights,
    final_conv: Convolution,
    sha256: String,
}

/// A single stream's state; failed or cancelled frames do not advance it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SileroVadState {
    context: [f32; CONTEXT_SAMPLES],
    recurrent: LstmState,
}

impl Default for SileroVadState {
    fn default() -> Self {
        Self {
            context: [0.0; CONTEXT_SAMPLES],
            recurrent: LstmState::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SileroVadReport {
    pub(crate) regions_ms: Vec<(u64, u64)>,
    pub(crate) frames_total: usize,
    /// Frames whose learned posterior meets the requested speech threshold.
    pub(crate) frames_voiced: usize,
    pub(crate) threshold: f32,
    pub(crate) model_sha256: String,
    pub(crate) duration_samples: usize,
    pub(crate) probability_min: Option<f32>,
    pub(crate) probability_max: Option<f32>,
    pub(crate) probability_mean: Option<f64>,
}

impl SileroVadModel {
    /// Load exactly the upstream tensor census, with bounded I/O and checked
    /// shapes/dtypes/finite weights before any inference can run.
    pub(crate) fn load_with_checkpoint(path: &Path, checkpoint: Checkpoint<'_>) -> FwResult<Self> {
        checkpoint()?;
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.custom_flags(rustix::fs::OFlags::NONBLOCK.bits() as i32);
        }
        // Reject a special file on other targets before opening; on Unix the
        // nonblocking open also closes the check/open race for FIFOs.
        let named = |error: std::io::Error| {
            FwError::Io(std::io::Error::new(
                error.kind(),
                format!("speech detector model `{}`: {error}", path.display()),
            ))
        };
        if !std::fs::metadata(path).map_err(named)?.is_file() {
            return Err(invalid("model must be a regular safetensors file"));
        }
        let mut file = options.open(path).map_err(named)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.len() > MAX_MODEL_BYTES as u64 {
            return Err(invalid(
                "model must be a regular safetensors file of at most 8 MiB",
            ));
        }
        let mut bytes = Vec::new();
        let mut chunk = [0_u8; 64 * 1024];
        loop {
            checkpoint()?;
            let count = match file.read(&mut chunk) {
                Ok(count) => count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error.into()),
            };
            if count == 0 {
                break;
            }
            if bytes.len() + count > MAX_MODEL_BYTES {
                return Err(invalid("model exceeds the 8 MiB admission limit"));
            }
            bytes.extend_from_slice(&chunk[..count]);
        }
        let after = file.metadata()?;
        if bytes.len() as u64 != metadata.len()
            || after.len() != metadata.len()
            || (metadata.modified().is_ok() && after.modified().ok() != metadata.modified().ok())
        {
            return Err(invalid("model changed while being loaded"));
        }
        Self::from_bytes_with_checkpoint(bytes, checkpoint)
    }

    fn from_bytes_with_checkpoint(bytes: Vec<u8>, checkpoint: Checkpoint<'_>) -> FwResult<Self> {
        checkpoint()?;
        if bytes.len() > MAX_MODEL_BYTES {
            return Err(invalid("model exceeds the 8 MiB admission limit"));
        }
        let sha256 = crate::hex_lower(&Sha256::digest(&bytes));
        let file = SafetensorsFile::from_owned_bytes(bytes).map_err(|error| {
            invalid(&format!(
                "expected the official 16 kHz safetensors model; ONNX/GGML require their own backend: {error}"
            ))
        })?;
        validate(&file, &manifest())?;
        for name in file.names() {
            checkpoint()?;
            if file.dtype_name(name)? != "F32" {
                return Err(invalid(&format!("tensor `{name}` must be F32")));
            }
        }
        let matrix = |name: &str| -> FwResult<Mat> {
            let (shape, values) = finite_tensor(&file, name, checkpoint)?;
            Ok(Mat::from_vec(shape[0], shape[1], values))
        };
        let recurrent = LstmWeights::new(
            matrix("lstm_cell.weight_ih")?,
            matrix("lstm_cell.weight_hh")?,
            finite_tensor(&file, "lstm_cell.bias_ih", checkpoint)?.1,
            finite_tensor(&file, "lstm_cell.bias_hh", checkpoint)?.1,
            LstmRecurrentActivation::LogisticSigmoid,
        )?;
        let model = Self {
            stft: Convolution::load(&file, "stft_conv", 128, 0, checkpoint)?,
            encoder: [
                Convolution::load(&file, "conv1", 1, 1, checkpoint)?,
                Convolution::load(&file, "conv2", 2, 1, checkpoint)?,
                Convolution::load(&file, "conv3", 2, 1, checkpoint)?,
                Convolution::load(&file, "conv4", 1, 1, checkpoint)?,
            ],
            recurrent,
            final_conv: Convolution::load(&file, "final_conv", 1, 0, checkpoint)?,
            sha256,
        };
        checkpoint()?;
        Ok(model)
    }

    /// One learned speech probability. The 64-sample lookback and h/c state
    /// advance only after all operations and cancellation checkpoints succeed.
    pub(crate) fn probability_for_chunk(
        &self,
        state: &mut SileroVadState,
        samples: &[f32; SILERO_FRAME_SAMPLES],
        checkpoint: Checkpoint<'_>,
    ) -> FwResult<f32> {
        checkpoint()?;
        require_finite(samples, "input PCM")?;
        const INPUT: usize = CONTEXT_SAMPLES + SILERO_FRAME_SAMPLES;
        let mut input = Mat::zeros(INPUT + CONTEXT_SAMPLES, 1);
        input.data[..CONTEXT_SAMPLES].copy_from_slice(&state.context);
        input.data[CONTEXT_SAMPLES..INPUT].copy_from_slice(samples);
        // PyTorch/tinygrad reflect excludes the edge sample. The model expects
        // right reflection only; a symmetric pad shifts its learned STFT.
        for offset in 0..CONTEXT_SAMPLES {
            input.data[INPUT + offset] = input.data[INPUT - 2 - offset];
        }
        let stft = self.stft.forward(&input, checkpoint)?;
        let mut features = Mat::zeros(4, 129);
        for frame in 0..4 {
            for frequency in 0..129 {
                let real = stft.data[frame * 258 + frequency];
                let imaginary = stft.data[frame * 258 + 129 + frequency];
                features.data[frame * 129 + frequency] =
                    (real * real + imaginary * imaginary).sqrt();
            }
        }
        require_finite(&features.data, "STFT magnitudes")?;
        for convolution in &self.encoder {
            features = convolution.forward(&features, checkpoint)?;
            for value in &mut features.data {
                *value = value.max(0.0);
            }
        }
        debug_assert_eq!((features.rows, features.cols), (1, 128));
        checkpoint()?;
        let mut recurrent = state.recurrent.clone();
        let mut hidden = self.recurrent.lstm_forward(&features, &mut recurrent)?;
        require_finite(&hidden.data, "LSTM output")?;
        require_finite(&recurrent.c, "LSTM cell state")?;
        for value in &mut hidden.data {
            *value = value.max(0.0);
        }
        let logits = self.final_conv.forward(&hidden, checkpoint)?;
        let probability = 1.0 / (1.0 + (-logits.data[0]).exp());
        checkpoint()?;
        state.recurrent = recurrent;
        state
            .context
            .copy_from_slice(&samples[SILERO_FRAME_SAMPLES - CONTEXT_SAMPLES..]);
        Ok(probability)
    }

    /// Evaluate a complete normalized source without retaining PCM or a
    /// recording-sized posterior vector. A fresh recurrent state per call
    /// prevents one file from conditioning the next file's VAD decisions.
    pub(crate) fn detect_source_with_checkpoint(
        &self,
        source: &mut impl PcmSource,
        params: &VadParams,
        checkpoint: Checkpoint<'_>,
    ) -> FwResult<SileroVadReport> {
        checkpoint()?;
        let settings = Settings::from_params(params)?;
        let mut segmenter = Segmenter::new(settings);
        let mut state = SileroVadState::default();
        let mut chunk = [0.0_f32; SILERO_FRAME_SAMPLES];
        let duration_samples = source.n_samples();
        let mut frames_total = 0;
        let mut frames_voiced = 0;
        let mut minimum = f32::INFINITY;
        let mut maximum = f32::NEG_INFINITY;
        let mut sum = 0.0_f64;
        for position in (0..duration_samples).step_by(SILERO_FRAME_SAMPLES) {
            checkpoint()?;
            chunk.fill(0.0);
            let count = SILERO_FRAME_SAMPLES.min(duration_samples - position);
            source.read_samples(position, &mut chunk[..count], checkpoint)?;
            let probability = self.probability_for_chunk(&mut state, &chunk, checkpoint)?;
            frames_total += 1;
            frames_voiced += usize::from(probability >= settings.threshold);
            minimum = minimum.min(probability);
            maximum = maximum.max(probability);
            sum += f64::from(probability);
            segmenter.push(position, probability);
        }
        checkpoint()?;
        let regions = segmenter.finish(duration_samples, checkpoint)?;
        let mut regions_ms = Vec::with_capacity(regions.len());
        for (index, (start, end)) in regions.into_iter().enumerate() {
            if index.is_multiple_of(1_024) {
                checkpoint()?;
            }
            let interval = (samples_to_ms(start), samples_to_ms(end));
            if interval.1 > interval.0 {
                regions_ms.push(interval);
            }
        }
        // Source implementations use even an empty read as a final snapshot
        // fence. Include region postprocessing in that snapshot: a file changed
        // after its last frame must not get a report for the old contents.
        source.read_samples(duration_samples, &mut [], checkpoint)?;
        checkpoint()?;
        Ok(SileroVadReport {
            regions_ms,
            frames_total,
            frames_voiced,
            threshold: settings.threshold,
            model_sha256: self.sha256.clone(),
            duration_samples,
            probability_min: (frames_total > 0).then_some(minimum),
            probability_max: (frames_total > 0).then_some(maximum),
            probability_mean: (frames_total > 0).then(|| sum / frames_total as f64),
        })
    }
}

fn invalid(message: &str) -> FwError {
    FwError::InvalidRequest(format!("native Silero VAD: {message}"))
}

fn require_finite(values: &[f32], label: &str) -> FwResult<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(invalid(&format!("{label} contains non-finite values")));
    }
    Ok(())
}

fn finite_tensor(
    file: &SafetensorsFile,
    name: &str,
    checkpoint: Checkpoint<'_>,
) -> FwResult<(Vec<usize>, Vec<f32>)> {
    checkpoint()?;
    let (shape, values) = file.tensor_f32(name)?;
    for part in values.chunks(8_192) {
        checkpoint()?;
        require_finite(part, name)?;
    }
    Ok((shape, values))
}

fn manifest() -> WeightsManifest {
    WeightsManifest::new([
        ("stft_conv.weight", vec![258, 1, 256]),
        ("conv1.weight", vec![128, 129, 3]),
        ("conv1.bias", vec![128]),
        ("conv2.weight", vec![64, 128, 3]),
        ("conv2.bias", vec![64]),
        ("conv3.weight", vec![64, 64, 3]),
        ("conv3.bias", vec![64]),
        ("conv4.weight", vec![128, 64, 3]),
        ("conv4.bias", vec![128]),
        ("lstm_cell.weight_ih", vec![512, 128]),
        ("lstm_cell.weight_hh", vec![512, 128]),
        ("lstm_cell.bias_ih", vec![512]),
        ("lstm_cell.bias_hh", vec![512]),
        ("final_conv.weight", vec![1, 128, 1]),
        ("final_conv.bias", vec![1]),
    ])
}

// Upstream `get_speech_timestamps` defaults, except for the pause that ends an
// interval. Upstream's 100 ms cuts sentences apart, and each interval is decoded
// alone: Whisper mishears clips that short (bd-ufjo, NEGATIVE_EVIDENCE
// 2026-12-19).
pub(crate) const DEFAULT_MIN_SPEECH_MS: u32 = 250;
pub(crate) const DEFAULT_MIN_SILENCE_MS: u32 = 2_000;
pub(crate) const DEFAULT_SPEECH_PAD_MS: u32 = 30;

#[derive(Clone, Copy)]
struct Settings {
    threshold: f32,
    negative_threshold: f32,
    min_speech: usize,
    min_silence: usize,
    max_speech: Option<usize>,
    padding: usize,
}

impl Settings {
    fn from_params(params: &VadParams) -> FwResult<Self> {
        let threshold = params.threshold.unwrap_or(0.5);
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(invalid(
                "speech probability threshold must be finite and within [0, 1]",
            ));
        }
        if params.samples_overlap.is_some_and(|value| value != 0.0) {
            return Err(invalid(
                "--vad-samples-overlap is an external ASR concatenation control; it is not supported by the native model detector",
            ));
        }
        let from_ms = |milliseconds: u32| -> FwResult<usize> {
            usize::try_from(u64::from(milliseconds) * 16)
                .map_err(|_| invalid("VAD duration exceeds this platform's sample address range"))
        };
        let padding = from_ms(params.speech_pad_ms.unwrap_or(DEFAULT_SPEECH_PAD_MS))?;
        let max_speech = params.max_speech_duration_s.map(|seconds| {
            let samples = f64::from(seconds) * SAMPLE_RATE as f64;
            if !seconds.is_finite() || seconds <= 0.0 || samples >= usize::MAX as f64 {
                return Err(invalid("maximum speech duration must be finite, positive, and addressable"));
            }
            let overhead = padding.checked_mul(2)
                .and_then(|value| value.checked_add(SILERO_FRAME_SAMPLES))
                .ok_or_else(|| invalid("speech padding exceeds the sample address range"))?;
            (samples.floor() as usize).checked_sub(overhead).filter(|samples| *samples > 0)
                .ok_or_else(|| invalid("maximum speech duration must exceed one 32 ms frame plus both padding margins"))
        }).transpose()?;
        Ok(Self {
            threshold,
            negative_threshold: (threshold - 0.15).max(0.01),
            min_speech: from_ms(
                params
                    .min_speech_duration_ms
                    .unwrap_or(DEFAULT_MIN_SPEECH_MS),
            )?,
            min_silence: from_ms(
                params
                    .min_silence_duration_ms
                    .unwrap_or(DEFAULT_MIN_SILENCE_MS),
            )?,
            max_speech,
            padding,
        })
    }
}

/// Online equivalent of upstream `get_speech_timestamps_from_probs` with its
/// default longest-silence split policy. Only the best candidate is retained,
/// instead of a vector of all candidate pauses in an arbitrarily long turn.
struct Segmenter {
    settings: Settings,
    start: Option<usize>,
    temporary_end: Option<usize>,
    best_silence: Option<(usize, usize)>,
    regions: Vec<(usize, usize)>,
}

impl Segmenter {
    fn new(settings: Settings) -> Self {
        Self {
            settings,
            start: None,
            temporary_end: None,
            best_silence: None,
            regions: Vec::new(),
        }
    }

    fn reset_pause(&mut self) {
        self.temporary_end = None;
        self.best_silence = None;
    }

    fn push(&mut self, position: usize, probability: f32) {
        if probability >= self.settings.threshold {
            if let Some(end) = self.temporary_end.take() {
                let duration = position - end;
                if duration > 98 * 16
                    && self
                        .best_silence
                        .is_none_or(|(_, longest)| duration > longest)
                {
                    self.best_silence = Some((end, duration));
                }
            }
            if self.start.is_none() {
                self.start = Some(position);
                return;
            }
        }
        if let Some(start) = self.start
            && self
                .settings
                .max_speech
                .is_some_and(|maximum| position - start > maximum)
        {
            if let Some((end, duration)) = self.best_silence {
                self.regions.push((start, end));
                self.start = Some(end + duration);
                self.reset_pause();
            } else {
                self.regions.push((start, position));
                self.start = if self.temporary_end.is_some()
                    || probability < self.settings.negative_threshold
                {
                    None
                } else {
                    Some(position)
                };
                self.reset_pause();
                return;
            }
        }
        if probability < self.settings.negative_threshold
            && let Some(start) = self.start
        {
            let end = *self.temporary_end.get_or_insert(position);
            if position - end >= self.settings.min_silence {
                if end - start > self.settings.min_speech {
                    self.regions.push((start, end));
                }
                self.start = None;
                self.reset_pause();
            }
        }
    }

    fn finish(mut self, total: usize, checkpoint: Checkpoint<'_>) -> FwResult<Vec<(usize, usize)>> {
        checkpoint()?;
        if let Some(start) = self.start
            && total.saturating_sub(start) > self.settings.min_speech
        {
            self.regions.push((start, total));
        }
        if let Some(first) = self.regions.first_mut() {
            first.0 = first.0.saturating_sub(self.settings.padding);
        }
        for index in 0..self.regions.len() {
            if index.is_multiple_of(1_024) {
                checkpoint()?;
            }
            if index + 1 < self.regions.len() {
                let gap = self.regions[index + 1]
                    .0
                    .saturating_sub(self.regions[index].1);
                if gap / 2 < self.settings.padding {
                    self.regions[index].1 =
                        self.regions[index].1.saturating_add(gap / 2).min(total);
                    self.regions[index + 1].0 = self.regions[index + 1].0.saturating_sub(gap / 2);
                } else {
                    self.regions[index].1 = self.regions[index]
                        .1
                        .saturating_add(self.settings.padding)
                        .min(total);
                    self.regions[index + 1].0 = self.regions[index + 1]
                        .0
                        .saturating_sub(self.settings.padding);
                }
            } else {
                self.regions[index].1 = self.regions[index]
                    .1
                    .saturating_add(self.settings.padding)
                    .min(total);
            }
        }
        checkpoint()?;
        Ok(self.regions)
    }
}

fn samples_to_ms(samples: usize) -> u64 {
    ((samples as u128 * 1_000 + (SAMPLE_RATE / 2) as u128) / SAMPLE_RATE as u128) as u64
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn fixture_bytes(
        change: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>, &mut Vec<u8>),
    ) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape) in manifest().entries {
            let begin = data.len();
            let count = shape.iter().product::<usize>();
            for _ in 0..count {
                data.extend_from_slice(&0.0_f32.to_le_bytes());
            }
            header.insert(
                name,
                serde_json::json!({
                    "dtype": "F32", "shape": shape, "data_offsets": [begin, data.len()]
                }),
            );
        }
        change(&mut header, &mut data);
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(data);
        bytes
    }

    fn zero_model() -> SileroVadModel {
        SileroVadModel::from_bytes_with_checkpoint(fixture_bytes(|_, _| {}), &|| Ok(())).unwrap()
    }

    struct CheckedSource {
        samples: Vec<f32>,
        largest_read: usize,
        final_fences: usize,
        fail_final_fence: bool,
    }

    impl CheckedSource {
        fn new(samples: Vec<f32>) -> Self {
            Self {
                samples,
                largest_read: 0,
                final_fences: 0,
                fail_final_fence: false,
            }
        }
    }

    impl PcmSource for CheckedSource {
        fn n_samples(&self) -> usize {
            self.samples.len()
        }

        fn read_samples(
            &mut self,
            start: usize,
            output: &mut [f32],
            checkpoint: Checkpoint<'_>,
        ) -> FwResult<()> {
            checkpoint()?;
            self.largest_read = self.largest_read.max(output.len());
            if output.is_empty() && start == self.samples.len() {
                self.final_fences += 1;
                if self.fail_final_fence {
                    return Err(invalid("test source changed"));
                }
            }
            output.copy_from_slice(&self.samples[start..start + output.len()]);
            Ok(())
        }
    }

    fn intervals(
        scores: &[f32],
        params: VadParams,
        tail_samples: Option<usize>,
    ) -> Vec<(usize, usize)> {
        let mut segmenter = Segmenter::new(Settings::from_params(&params).unwrap());
        for (frame, &score) in scores.iter().enumerate() {
            segmenter.push(frame * SILERO_FRAME_SAMPLES, score);
        }
        segmenter
            .finish(
                tail_samples.unwrap_or(scores.len() * SILERO_FRAME_SAMPLES),
                &|| Ok(()),
            )
            .unwrap()
    }

    #[test]
    fn silero_model_rejects_wrong_census_dtype_and_nonfinite_weights() {
        for defect in ["missing", "extra", "shape", "dtype", "nan", "infinity"] {
            let bytes = fixture_bytes(|header, data| match defect {
                "missing" => {
                    header.remove("conv1.bias");
                }
                "extra" => {
                    header.insert(
                        "unexpected".into(),
                        serde_json::json!({"dtype":"F32", "shape":[0], "data_offsets":[0,0]}),
                    );
                }
                "shape" => {
                    header["conv1.weight"]["shape"] = serde_json::json!([129, 128, 3]);
                }
                "dtype" => {
                    let begin = header["final_conv.weight"]["data_offsets"][0]
                        .as_u64()
                        .unwrap();
                    header["final_conv.weight"]["dtype"] = serde_json::json!("F16");
                    header["final_conv.weight"]["data_offsets"][1] =
                        serde_json::json!(begin + 128 * 2);
                }
                "nan" | "infinity" => {
                    let begin =
                        header["conv1.weight"]["data_offsets"][0].as_u64().unwrap() as usize;
                    let invalid = if defect == "nan" {
                        f32::NAN
                    } else {
                        f32::INFINITY
                    };
                    data[begin..begin + 4].copy_from_slice(&invalid.to_le_bytes());
                }
                _ => unreachable!(),
            });
            assert!(
                SileroVadModel::from_bytes_with_checkpoint(bytes, &|| Ok(())).is_err(),
                "{defect}"
            );
        }
    }

    #[test]
    fn silero_probability_is_learned_sigmoid_and_failed_frames_keep_state() {
        let model = zero_model();
        let mut state = SileroVadState::default();
        assert_eq!(
            model
                .probability_for_chunk(&mut state, &[0.2; SILERO_FRAME_SAMPLES], &|| Ok(()))
                .unwrap(),
            0.5
        );
        assert_eq!(state.context, [0.2; CONTEXT_SAMPLES]);
        let previous = state.clone();
        let calls = AtomicUsize::new(0);
        let error = model
            .probability_for_chunk(&mut state, &[0.7; SILERO_FRAME_SAMPLES], &|| {
                if calls.fetch_add(1, Ordering::Relaxed) == 10 {
                    Err(FwError::Cancelled("during neural VAD".into()))
                } else {
                    Ok(())
                }
            })
            .unwrap_err();
        assert!(matches!(error, FwError::Cancelled(_)));
        assert_eq!(state, previous);
        let mut nonfinite = [0.0; SILERO_FRAME_SAMPLES];
        nonfinite[42] = f32::NAN;
        assert!(
            model
                .probability_for_chunk(&mut state, &nonfinite, &|| Ok(()))
                .is_err()
        );
        assert_eq!(state, previous);
    }

    #[test]
    fn silero_detector_bounds_reads_pads_tail_and_resets_between_recordings() {
        let model = zero_model();
        let params = VadParams {
            min_speech_duration_ms: Some(0),
            speech_pad_ms: Some(0),
            ..VadParams::default()
        };
        let mut source = CheckedSource::new(vec![0.1; 5 * SILERO_FRAME_SAMPLES + 13]);
        let report = model
            .detect_source_with_checkpoint(&mut source, &params, &|| Ok(()))
            .unwrap();
        assert_eq!(report.frames_total, 6);
        assert_eq!(report.frames_voiced, 6);
        assert_eq!(report.regions_ms, [(0, 161)]);
        assert_eq!(report.probability_min, Some(0.5));
        assert_eq!(report.probability_mean, Some(0.5));
        assert_eq!(source.largest_read, SILERO_FRAME_SAMPLES);
        assert_eq!(source.final_fences, 1);
        assert_eq!(
            model
                .detect_source_with_checkpoint(&mut source, &params, &|| Ok(()))
                .unwrap(),
            report
        );
        source.fail_final_fence = true;
        assert!(
            model
                .detect_source_with_checkpoint(&mut source, &params, &|| Ok(()))
                .is_err()
        );
    }

    #[test]
    fn silero_detector_empty_source_has_no_probability_or_interval() {
        let mut source = CheckedSource::new(Vec::new());
        let report = zero_model()
            .detect_source_with_checkpoint(&mut source, &VadParams::default(), &|| Ok(()))
            .unwrap();
        assert_eq!(report.frames_total, 0);
        assert!(report.regions_ms.is_empty());
        assert!(report.probability_mean.is_none());
        assert!(report.probability_min.is_none());
        assert_eq!(source.final_fences, 1);
    }

    #[test]
    fn silero_duration_policy_keeps_hysteresis_and_splits_padding_without_overlap() {
        let params = VadParams {
            min_speech_duration_ms: Some(32),
            min_silence_duration_ms: Some(32),
            speech_pad_ms: Some(64),
            ..VadParams::default()
        };
        // 0.4 lies between the entry/exit thresholds and must not close speech.
        let scores = [0.0, 0.9, 0.4, 0.8, 0.0, 0.0, 0.9, 0.9, 0.0, 0.0];
        assert_eq!(
            intervals(&scores, params, None),
            [(0, 2_560), (2_560, 5_120)]
        );
        let too_short = VadParams {
            min_speech_duration_ms: Some(64),
            speech_pad_ms: Some(0),
            min_silence_duration_ms: Some(0),
            ..VadParams::default()
        };
        assert!(intervals(&[0.9, 0.9, 0.0], too_short, None).is_empty());
    }

    #[test]
    fn silero_maximum_duration_prefers_a_valid_pause_and_bounds_continuous_speech() {
        let params = VadParams {
            max_speech_duration_s: Some(0.5),
            min_silence_duration_ms: Some(500),
            min_speech_duration_ms: Some(0),
            speech_pad_ms: Some(0),
            ..VadParams::default()
        };
        let mut scores = vec![0.9; 8];
        scores.extend([0.0; 4]);
        scores.extend([0.9; 20]);
        let regions = intervals(&scores, params.clone(), None);
        assert_eq!(regions[0], (0, 8 * SILERO_FRAME_SAMPLES));
        assert_eq!(regions[1].0, 12 * SILERO_FRAME_SAMPLES);
        assert!(regions.iter().all(|(start, end)| end - start <= 8_000));
        let continuous = intervals(&[0.9; 40], params, Some(40 * SILERO_FRAME_SAMPLES - 31));
        assert!(continuous.len() > 1);
        assert!(continuous.iter().all(|(start, end)| end - start <= 8_000));
        assert_eq!(continuous.last().unwrap().1, 40 * SILERO_FRAME_SAMPLES - 31);
    }

    #[test]
    fn silero_rejects_invalid_probability_and_unsupported_overlap_controls() {
        for threshold in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
            assert!(
                Settings::from_params(&VadParams {
                    threshold: Some(threshold),
                    ..VadParams::default()
                })
                .is_err()
            );
        }
        for overlap in [f32::NAN, -1.0, 0.1] {
            assert!(
                Settings::from_params(&VadParams {
                    samples_overlap: Some(overlap),
                    ..VadParams::default()
                })
                .is_err()
            );
        }
        for duration in [f32::NAN, f32::INFINITY, -1.0, 0.0, 0.01] {
            assert!(
                Settings::from_params(&VadParams {
                    max_speech_duration_s: Some(duration),
                    ..VadParams::default()
                })
                .is_err()
            );
        }
        assert!(
            Settings::from_params(&VadParams {
                threshold: Some(0.0),
                samples_overlap: Some(0.0),
                ..VadParams::default()
            })
            .is_ok()
        );
    }

    #[test]
    fn silero_model_load_checks_cancellation_before_access_and_refuses_special_files() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("absent.safetensors");
        assert!(matches!(
            SileroVadModel::load_with_checkpoint(&missing, &|| Err(FwError::Cancelled(
                "before open".into()
            ))),
            Err(FwError::Cancelled(_))
        ));
        let absent = SileroVadModel::load_with_checkpoint(&missing, &|| Ok(())).unwrap_err();
        assert_eq!(absent.error_code(), "FW-IO");
        assert!(
            absent.to_string().contains("absent.safetensors"),
            "{absent}"
        );
        assert!(SileroVadModel::load_with_checkpoint(directory.path(), &|| Ok(())).is_err());
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let path = directory.path().join("fifo.safetensors");
            rustix::fs::mknodat(
                rustix::fs::CWD,
                &path,
                rustix::fs::FileType::Fifo,
                rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
                0,
            )
            .unwrap();
            assert!(SileroVadModel::load_with_checkpoint(&path, &|| Ok(())).is_err());
        }
    }

    #[test]
    fn silero_loading_and_long_region_postprocessing_preserve_stage_timeout() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("model.safetensors");
        std::fs::write(&path, fixture_bytes(|_, _| {})).unwrap();
        let checks = AtomicUsize::new(0);
        let error = SileroVadModel::load_with_checkpoint(&path, &|| {
            if checks.fetch_add(1, Ordering::Relaxed) == 3 {
                Err(FwError::StageTimeout {
                    stage: "vad".into(),
                    budget_ms: 5,
                })
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert!(matches!(error, FwError::StageTimeout { budget_ms: 5, .. }));
        assert_eq!(checks.load(Ordering::Relaxed), 4);

        let settings = Settings::from_params(&VadParams::default()).unwrap();
        let mut segmenter = Segmenter::new(settings);
        segmenter.regions = (0..4_096)
            .map(|index| (index * 32_000, index * 32_000 + 16_000))
            .collect();
        let checks = AtomicUsize::new(0);
        let error = segmenter
            .finish(4_096 * 32_000, &|| {
                if checks.fetch_add(1, Ordering::Relaxed) == 3 {
                    Err(FwError::StageTimeout {
                        stage: "vad".into(),
                        budget_ms: 5,
                    })
                } else {
                    Ok(())
                }
            })
            .unwrap_err();
        assert!(matches!(error, FwError::StageTimeout { budget_ms: 5, .. }));
        assert_eq!(checks.load(Ordering::Relaxed), 4);
    }

    fn reference_samples(name: &str) -> Vec<f32> {
        let wav = include_bytes!("../tests/fixtures/native/jfk_cut8.bin");
        let speech = wav[44..]
            .as_chunks()
            .0
            .iter()
            .map(|bytes| f32::from(i16::from_le_bytes(*bytes)) / 32768.0)
            .collect::<Vec<_>>();
        match name {
            "silence_uneven" => vec![0.0; 1_025],
            "jfk_cut8" => speech,
            "silence_speech_noise_tail" => {
                let mut samples = vec![0.0; 1_000];
                samples.extend(speech);
                let mut state = 0x1234_5678_u32;
                for _ in 0..2_048 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    samples.push(f32::from((state >> 16) as i16) / 262_144.0);
                }
                samples.extend([0.0; 777]);
                samples
            }
            other => panic!("unknown reference case {other}"),
        }
    }

    #[test]
    #[ignore = "requires pinned official model; set FW_TEST_SILERO_VAD_WEIGHTS"]
    fn silero_official_weights_match_onnx_probabilities_states_and_segmentation() {
        let path = std::env::var_os("FW_TEST_SILERO_VAD_WEIGHTS")
            .expect("FW_TEST_SILERO_VAD_WEIGHTS must point to the official safetensors checkpoint");
        let model = SileroVadModel::load_with_checkpoint(Path::new(&path), &|| Ok(())).unwrap();
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/native/silero_vad_16k_reference.json"
        ))
        .unwrap();
        assert_eq!(model.sha256, reference["model_sha256"].as_str().unwrap());
        let tolerance = reference["probability_absolute_tolerance"]
            .as_f64()
            .unwrap();
        let state_tolerance = reference["state_absolute_tolerance"].as_f64().unwrap();
        let mut max_probability_error = 0.0_f64;
        let mut max_state_error = 0.0_f64;
        for case in reference["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let samples = reference_samples(name);
            let mut state = SileroVadState::default();
            let mut actual_scores = Vec::new();
            for (index, frame) in samples.chunks(SILERO_FRAME_SAMPLES).enumerate() {
                let mut padded = [0.0; SILERO_FRAME_SAMPLES];
                padded[..frame.len()].copy_from_slice(frame);
                let actual = model
                    .probability_for_chunk(&mut state, &padded, &|| Ok(()))
                    .unwrap();
                let expected = case["probabilities"][index].as_f64().unwrap();
                let error = (f64::from(actual) - expected).abs();
                max_probability_error = max_probability_error.max(error);
                assert!(
                    error <= tolerance,
                    "{name} frame {index}: {actual} != {expected} (error {error})"
                );
                actual_scores.push(actual);
            }
            assert_eq!(
                actual_scores.len(),
                case["probabilities"].as_array().unwrap().len()
            );
            for (label, values) in [
                ("final_h", &state.recurrent.h),
                ("final_c", &state.recurrent.c),
            ] {
                for (index, actual) in values.iter().enumerate() {
                    let expected = case[label][index].as_f64().unwrap();
                    let error = (f64::from(*actual) - expected).abs();
                    max_state_error = max_state_error.max(error);
                    assert!(
                        error <= state_tolerance,
                        "{name} {label}[{index}]: {actual} != {expected}"
                    );
                }
            }
            for policy in case["segmentation"].as_array().unwrap() {
                let mut params: VadParams =
                    serde_json::from_value(policy["params"].clone()).unwrap();
                // A policy that names no pause used upstream's default.
                params.min_silence_duration_ms.get_or_insert(100);
                let expected = policy["regions_samples"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|pair| {
                        (
                            pair[0].as_u64().unwrap() as usize,
                            pair[1].as_u64().unwrap() as usize,
                        )
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    intervals(&actual_scores, params.clone(), Some(samples.len())),
                    expected,
                    "{name} policy {}",
                    policy["name"]
                );
                let report = model
                    .detect_source_with_checkpoint(
                        &mut CheckedSource::new(samples.clone()),
                        &params,
                        &|| Ok(()),
                    )
                    .unwrap();
                assert_eq!(
                    report.regions_ms,
                    expected
                        .into_iter()
                        .map(|(start, end)| (samples_to_ms(start), samples_to_ms(end)))
                        .filter(|(start, end)| end > start)
                        .collect::<Vec<_>>()
                );
            }
        }
        eprintln!(
            "Silero/ONNX maximum errors: posterior={max_probability_error:.9}, recurrent_state={max_state_error:.9}"
        );
    }
}
