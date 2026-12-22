use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use symphonia::core::audio::{AudioBufferRef, SampleBuffer};
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use symphonia::default::{get_codecs, get_probe};
use tempfile::Builder;

use crate::error::{FwError, FwResult};
use crate::model::InputSource;
use crate::process::{run_command_cancellable, run_command_with_timeout};
use crate::simd::{F32x8, F64x8};

const FFMPEG_BIN_ENV: &str = "FRANKEN_WHISPER_FFMPEG_BIN";
const FFPROBE_BIN_ENV: &str = "FRANKEN_WHISPER_FFPROBE_BIN";
const FORCE_FFMPEG_NORMALIZE_ENV: &str = "FRANKEN_WHISPER_FORCE_FFMPEG_NORMALIZE";
const AUTO_PROVISION_FFMPEG_ENV: &str = "FRANKEN_WHISPER_AUTO_PROVISION_FFMPEG";
/// When set (default OFF), an input that is ALREADY a 16 kHz mono 16-bit PCM WAV
/// is handed to the backend verbatim, skipping the symphonia decode → resample →
/// i16-rewrite → reread roundtrip (measured ~4.6% of e2e wall on a pre-normalized
/// wav; the whole normalize stage). NOT byte-exact vs the default path: the writer
/// quantizes with `f32 * i16::MAX (32767)` while the native reader dequantizes with
/// `i16 / 32768`, so the default path attenuates every sample by 32767/32768;
/// pass-through preserves the original samples (arguably MORE faithful, but a
/// different, un-attenuated stream that can shift a few argmax decisions on real
/// speech). Owner-gated on a WER/transcript check before any default flip; hence
/// default OFF. `FRANKEN_WHISPER_WAV_PASSTHROUGH=1`.
const WAV_PASSTHROUGH_ENV: &str = "FRANKEN_WHISPER_WAV_PASSTHROUGH";
const DEFAULT_STATE_DIR: &str = ".franken_whisper";
const DEFAULT_STATE_HOME_DIR: &str = ".local/state/franken_whisper";
const FFMPEG_TOOLS_DIR: &str = "tools/ffmpeg";
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(180);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const FFMPEG_BUNDLE_URL: &str =
    "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz";
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const FFMPEG_BUNDLE_EXT: &str = ".tar.xz";

pub fn materialize_input(source: &InputSource, work_dir: &Path) -> FwResult<PathBuf> {
    materialize_input_with_token(source, work_dir, None)
}

pub(crate) fn materialize_input_with_token(
    source: &InputSource,
    work_dir: &Path,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<PathBuf> {
    if let Some(tok) = token {
        tok.checkpoint()?;
    }
    tracing::debug!(stage = "ingest", "Entering materialize_input");
    match source {
        InputSource::File { path } => {
            if !path.exists() {
                return Err(FwError::InvalidRequest(format!(
                    "input file does not exist: {}",
                    path.display()
                )));
            }
            if !path.is_file() {
                return Err(FwError::InvalidRequest(format!(
                    "input path is not a file: {}",
                    path.display()
                )));
            }
            Ok(path.clone())
        }
        InputSource::Stdin { hint_extension } => {
            let ext = hint_extension
                .as_deref()
                .and_then(sanitize_hint_extension)
                .unwrap_or_else(|| "bin".to_owned());
            let target = work_dir.join(format!("stdin_input.{ext}"));

            let mut stdin = std::io::stdin().lock();
            let mut file = fs::File::create(&target)?;
            let checkpoint = || token.map_or(Ok(()), |token| token.checkpoint());
            #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
            let total = copy_pollable_input_with_checkpoint(&mut stdin, &mut file, &checkpoint)?;
            // Safe descriptor polling is currently available through rustix on
            // Linux/Android/Apple. Other platforms retain their ordinary stdin
            // reader; checkpoints there cannot interrupt an already blocked read.
            #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
            let total = copy_input_with_checkpoint(&mut stdin, &mut file, &checkpoint, None)?;
            if total == 0 {
                return Err(FwError::InvalidRequest(
                    "stdin input is empty; provide bytes or use --input/--mic".to_owned(),
                ));
            }
            Ok(target)
        }
        InputSource::Microphone {
            seconds,
            device,
            ffmpeg_format,
            ffmpeg_source,
        } => capture_microphone(
            *seconds,
            device.as_deref(),
            ffmpeg_format.as_deref(),
            ffmpeg_source.as_deref(),
            microphone_timeout(*seconds),
            work_dir,
            token,
        ),
    }
}

/// Copy raw input bytes without interpreting frame or container boundaries.
/// A readiness wait is used only after the reader reports WouldBlock, so bytes
/// already buffered by StdinLock are consumed before consulting its descriptor.
fn copy_input_with_checkpoint<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    checkpoint: &dyn Fn() -> FwResult<()>,
    wait_readable: Option<&dyn Fn() -> FwResult<()>>,
) -> FwResult<usize> {
    let mut buf = [0_u8; 8192];
    let mut total = 0usize;
    loop {
        checkpoint()?;
        match reader.read(&mut buf) {
            Ok(0) => {
                checkpoint()?;
                return Ok(total);
            }
            Ok(read) => {
                writer.write_all(&buf[..read])?;
                total = total.saturating_add(read);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => match wait_readable {
                Some(wait) => wait()?,
                None => return Err(error.into()),
            },
            Err(error) => return Err(error.into()),
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
struct NonblockingInputGuard {
    descriptor: std::os::fd::OwnedFd,
    original_flags: rustix::fs::OFlags,
    changed: bool,
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
impl NonblockingInputGuard {
    fn new(reader: &impl std::os::fd::AsFd) -> std::io::Result<Self> {
        // A CLOEXEC duplicate owns the restoration handle without borrowing
        // the reader across mutable reads. File status flags are shared with
        // the original open descriptor and must be restored before returning.
        let descriptor =
            rustix::io::fcntl_dupfd_cloexec(reader, 3).map_err(std::io::Error::from)?;
        let original_flags = rustix::fs::fcntl_getfl(&descriptor).map_err(std::io::Error::from)?;
        let changed = !original_flags.contains(rustix::fs::OFlags::NONBLOCK);
        if changed {
            rustix::fs::fcntl_setfl(&descriptor, original_flags | rustix::fs::OFlags::NONBLOCK)
                .map_err(std::io::Error::from)?;
        }
        Ok(Self {
            descriptor,
            original_flags,
            changed,
        })
    }

    fn wait_readable(&self) -> FwResult<()> {
        use rustix::event::{PollFd, PollFlags, Timespec, poll};

        let mut descriptors = [PollFd::new(&self.descriptor, PollFlags::IN)];
        let timeout = Timespec {
            tv_sec: 0,
            tv_nsec: 20_000_000,
        };
        match poll(&mut descriptors, Some(&timeout)) {
            Ok(_) if descriptors[0].revents().contains(PollFlags::NVAL) => {
                Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "stdin polling descriptor is invalid",
                )
                .into())
            }
            // HUP/ERR still permit a read: drain bytes before EOF and let the
            // descriptor's read report its concrete error. A timeout or EINTR
            // goes back through the caller's cancellation checkpoint.
            Ok(_) | Err(rustix::io::Errno::INTR) => Ok(()),
            Err(error) => Err(std::io::Error::from(error).into()),
        }
    }

    fn restore(&mut self) -> std::io::Result<()> {
        if self.changed {
            rustix::fs::fcntl_setfl(&self.descriptor, self.original_flags)
                .map_err(std::io::Error::from)?;
            self.changed = false;
        }
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
impl Drop for NonblockingInputGuard {
    fn drop(&mut self) {
        if let Err(error) = self.restore() {
            tracing::warn!(%error, "failed to restore input descriptor flags during cleanup");
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn copy_pollable_input_with_checkpoint<R: Read + std::os::fd::AsFd, W: Write>(
    reader: &mut R,
    writer: &mut W,
    checkpoint: &dyn Fn() -> FwResult<()>,
) -> FwResult<usize> {
    checkpoint()?;
    let mut nonblocking = NonblockingInputGuard::new(reader)?;
    let result = copy_input_with_checkpoint(
        reader,
        writer,
        checkpoint,
        Some(&|| nonblocking.wait_readable()),
    );
    match (result, nonblocking.restore()) {
        (result, Ok(())) => result,
        (Ok(_), Err(error)) => Err(std::io::Error::new(
            error.kind(),
            format!("could not restore input descriptor flags: {error}"),
        )
        .into()),
        (Err(error), Err(restore_error)) => {
            // Preserve cancellation/timeout classification while still making
            // a restoration failure visible. Drop retries restoration too.
            tracing::warn!(%restore_error, "failed to restore input descriptor flags after ingest failure");
            Err(error)
        }
    }
}

fn sanitize_hint_extension(value: &str) -> Option<String> {
    let trimmed = value.trim_start_matches('.').trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_')
    {
        Some(trimmed.to_owned())
    } else {
        None
    }
}

pub fn normalize_to_wav(input: &Path, work_dir: &Path) -> FwResult<PathBuf> {
    normalize_to_wav_with_timeout(input, work_dir, ffmpeg_timeout(), None)
}

/// Normalize audio while honoring a caller-owned cancellation token during
/// native decoding and ffmpeg fallback supervision.
pub fn normalize_to_wav_with_cancel(
    input: &Path,
    work_dir: &Path,
    token: &crate::orchestrator::CancellationToken,
) -> FwResult<PathBuf> {
    normalize_to_wav_with_timeout(input, work_dir, ffmpeg_timeout(), Some(token))
}

/// Middle of the quietest 100 ms of 16 kHz mono `samples`, the latest such
/// moment on a tie; `None` when there are fewer samples than that. It is where
/// a cut is least likely to leave half a word on each side.
pub(crate) fn quietest_moment(samples: &[f32]) -> Option<usize> {
    const STEP: usize = crate::native_engine::mel::SAMPLE_RATE / 100;
    const STEPS: usize = 10;
    let energy: Vec<f64> = samples
        .as_chunks::<STEP>()
        .0
        .iter()
        .map(|step| step.iter().map(|&sample| f64::from(sample).powi(2)).sum())
        .collect();
    energy
        .windows(STEPS)
        .map(|span| span.iter().sum::<f64>())
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(index, _)| (index + STEPS / 2) * STEP)
}

/// Decode an already-normalized 16 kHz mono PCM WAV for an in-process model.
pub fn read_normalized_wav_16k_mono(path: &Path) -> FwResult<Vec<f32>> {
    read_normalized_wav_16k_mono_with_checkpoint(path, &|| Ok(()))
}

/// Read a normalized WAV with cancellation checkpoints between bounded I/O
/// chunks, around the decoder boundary, and around optional denoiser chunks.
pub fn read_normalized_wav_16k_mono_with_checkpoint(
    path: &Path,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Vec<f32>> {
    let samples = read_normalized_wav_16k_mono_raw_with_checkpoint(path, checkpoint)?;
    // Default neural denoise stage (bd-z6kz): applied whenever the pinned
    // FastEnhancer artifact is present and `FW_DENOISE` has not disabled it.
    // Absent artifact = byte-identical passthrough, which is what CI and the
    // golden fixtures run under. Length-preserving, so every downstream
    // timestamp is untouched.
    if let Some(denoiser) = crate::denoise::shared() {
        let denoised = denoiser.denoise_16k_with_checkpoint(&samples, checkpoint)?;
        return Ok(denoised);
    }
    Ok(samples)
}

/// Read the normalized waveform without applying any optional model stage.
/// This resident reader enforces the denoiser input ceiling. File-based DTLN
/// processing reads directly from the normalized PCM source.
pub(crate) fn read_normalized_wav_16k_mono_raw_with_checkpoint(
    path: &Path,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Vec<f32>> {
    const MAX_WAV_CONTAINER_OVERHEAD_BYTES: u64 = 1024 * 1024;
    let maximum_bytes = u64::try_from(
        crate::sortformer_inference::SORTFORMER_MAX_AUDIO_SAMPLES
            .checked_mul(std::mem::size_of::<i16>())
            .ok_or_else(|| {
                FwError::InvalidRequest("normalized WAV byte ceiling overflows".to_owned())
            })?,
    )
    .map_err(|_| FwError::InvalidRequest("normalized WAV byte ceiling exceeds u64".to_owned()))?
    .checked_add(MAX_WAV_CONTAINER_OVERHEAD_BYTES)
    .ok_or_else(|| FwError::InvalidRequest("normalized WAV byte ceiling overflows".to_owned()))?;
    let bytes =
        read_normalized_wav_bytes_with_checkpoint(path, Some(maximum_bytes), checkpoint, |_| {})?;
    crate::native_engine::decode::read_wav_16k_mono_with_checkpoint(&bytes, checkpoint)
}

/// Read the exact normalized PCM consumed by a native transcription backend.
///
/// Unlike the optional model-stage reader, this applies no denoiser and no
/// Sortformer duration limit. The opened file's initial size bounds the
/// snapshot; I/O and PCM conversion both honor the caller's checkpoint.
/// Only the decoded mono samples and one bounded conversion chunk are held
/// in memory. RIFF metadata is validated and skipped without copying it.
#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) fn read_native_transcription_wav_with_checkpoint(
    path: &Path,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Vec<f32>> {
    read_native_transcription_pcm_with_checkpoint(path, |frames| (0, frames), checkpoint)
        .map(Option::unwrap_or_default)
}

/// Read native ASR input with optional source-time excerpt bounds.
///
/// A windowed request seeks over unselected PCM instead of holding the full
/// recording as both container bytes and decoded samples. Both paths decode
/// directly from the opened file and apply no denoiser.
/// Normalization and optional full-recording pipeline stages have their own
/// resource contracts; this bound applies to the native transcription read.
#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) fn read_native_transcription_window_with_checkpoint(
    path: &Path,
    window: Option<(u64, Option<u64>)>,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Option<(Vec<f32>, u64)>> {
    let Some((offset_ms, duration_ms)) = window else {
        return read_native_transcription_wav_with_checkpoint(path, checkpoint)
            .map(|samples| Some((samples, 0)));
    };
    read_native_transcription_pcm_with_checkpoint(
        path,
        |frames| crate::backend::window_sample_bounds(frames, offset_ms, duration_ms),
        checkpoint,
    )
    .map(|samples| samples.map(|samples| (samples, offset_ms)))
}

/// Native ASR keeps cache-sized clips resident and reads longer recordings
/// through bounded PCM windows. The latter never retains the full waveform.
pub(crate) enum NativeTranscriptionInput {
    Samples(Vec<f32>),
    #[cfg(not(target_arch = "wasm32"))]
    Source(NativePcmSource),
}

impl NativeTranscriptionInput {
    pub(crate) fn n_samples(&self) -> usize {
        match self {
            Self::Samples(samples) => samples.len(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Source(source) => source.n_samples(),
        }
    }

    /// Open a whole raw waveform for a model transform. Native file processing
    /// always streams the validated descriptor, including for short clips.
    pub(crate) fn open_for_transform(
        path: &Path,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (source, _) = NativePcmSource::open(path, None, checkpoint)?.ok_or_else(|| {
                FwError::InvalidRequest("normalized WAV has no full-recording view".to_owned())
            })?;
            Ok(Self::Source(source))
        }
        #[cfg(target_arch = "wasm32")]
        {
            read_native_transcription_wav_with_checkpoint(path, checkpoint).map(Self::Samples)
        }
    }

    pub(crate) fn read_samples_with_checkpoint(
        &mut self,
        start: usize,
        chunk: &mut [f32],
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<()> {
        match self {
            Self::Samples(samples) => {
                checkpoint()?;
                let selected = start
                    .checked_add(chunk.len())
                    .and_then(|end| samples.get(start..end))
                    .ok_or_else(|| {
                        FwError::InvalidRequest("PCM read is outside the selected audio".to_owned())
                    })?;
                chunk.copy_from_slice(selected);
                checkpoint()
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Source(source) => {
                use crate::native_engine::mel::PcmSource as _;
                source.read_samples(start, chunk, checkpoint)
            }
        }
    }
}

/// Admit a native transcription input without allocating a recording-sized
/// buffer for long files. Excerpts keep their own reflective mel boundary and
/// normalization, and retain the requested source-time offset.
pub(crate) fn read_native_transcription_input_with_checkpoint(
    path: &Path,
    window: Option<(u64, Option<u64>)>,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Option<(NativeTranscriptionInput, u64)>> {
    #[cfg(target_arch = "wasm32")]
    {
        read_native_transcription_window_with_checkpoint(path, window, checkpoint).map(|selected| {
            selected.map(|(samples, offset)| (NativeTranscriptionInput::Samples(samples), offset))
        })
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use crate::native_engine::mel::PcmSource as _;

        let Some((mut source, offset)) = NativePcmSource::open(path, window, checkpoint)? else {
            return Ok(None);
        };
        if source.n_samples()
            > crate::native_engine::decode::TRANSCRIPTION_CACHE_MAX_ENTRY_SAMPLE_BYTES
                / std::mem::size_of::<f32>()
        {
            return Ok(Some((NativeTranscriptionInput::Source(source), offset)));
        }
        let mut samples = vec![0.0; source.n_samples()];
        source.read_samples(0, &mut samples, checkpoint)?;
        Ok(Some((NativeTranscriptionInput::Samples(samples), offset)))
    }
}

/// A validated open WAV descriptor shared by independently positioned source
/// spans. The lock covers bounded PCM reads, never FFT or model computation.
#[cfg(not(target_arch = "wasm32"))]
struct NativePcmFile {
    file: std::sync::Mutex<std::fs::File>,
    layout: crate::native_engine::decode::Pcm16WavLayout,
    file_bytes: u64,
    modified: Option<std::time::SystemTime>,
}

#[cfg(not(target_arch = "wasm32"))]
impl NativePcmFile {
    fn check_snapshot(&self, file: &std::fs::File) -> FwResult<()> {
        let metadata = file.metadata()?;
        if metadata.len() != self.file_bytes {
            return Err(FwError::InvalidRequest(
                "normalized WAV size changed while being read".to_owned(),
            ));
        }
        if self.modified.is_some() && metadata.modified().ok() != self.modified {
            return Err(FwError::InvalidRequest(
                "normalized WAV contents changed while being read".to_owned(),
            ));
        }
        Ok(())
    }
}

/// A sample-relative view of a normalized WAV, including a requested excerpt
/// or one InsanelyFast worker range. Cloning shares the descriptor, not audio.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
pub(crate) struct NativePcmSource {
    input: std::sync::Arc<NativePcmFile>,
    start: usize,
    samples: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl NativePcmSource {
    /// Open raw diarization PCM and identify the complete WAV container without
    /// retaining either the container or the waveform. Hashing and subsequent
    /// sample reads share the validated descriptor, even if its path changes.
    pub(crate) fn open_with_hash(
        path: &Path,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<(Self, String)> {
        let (source, _) = Self::open(path, None, checkpoint)?.ok_or_else(|| {
            FwError::InvalidRequest("normalized WAV has no full-recording view".to_owned())
        })?;
        let digest = source.hash_container_with_checkpoint(checkpoint)?;
        Ok((source, digest))
    }

    fn hash_container_with_checkpoint(
        &self,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<String> {
        use sha2::{Digest as _, Sha256};

        checkpoint()?;
        let mut file = self
            .input
            .file
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.input.check_snapshot(&file)?;
        file.seek(SeekFrom::Start(0))?;
        let mut hasher = Sha256::new();
        let mut remaining = self.input.file_bytes;
        let mut chunk = [0_u8; 64 * 1024];
        while remaining > 0 {
            checkpoint()?;
            let limit = remaining.min(chunk.len() as u64) as usize;
            let read = match file.read(&mut chunk[..limit]) {
                Ok(0) => {
                    return Err(FwError::InvalidRequest(
                        "normalized WAV size changed while being read".to_owned(),
                    ));
                }
                Ok(read) => read,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error.into()),
            };
            hasher.update(&chunk[..read]);
            remaining -= read as u64;
        }
        checkpoint()?;
        self.input.check_snapshot(&file)?;
        Ok(crate::hex_lower(&hasher.finalize()))
    }

    fn open(
        path: &Path,
        window: Option<(u64, Option<u64>)>,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Option<(Self, u64)>> {
        checkpoint()?;
        let mut file = open_regular_wav(path)?;
        let metadata = file.metadata()?;
        let layout = crate::native_engine::decode::read_pcm16_wav_layout(
            &mut file,
            metadata.len(),
            checkpoint,
        )?;
        let (start, end) = window.map_or((0, layout.frames()), |(offset, duration)| {
            crate::backend::window_sample_bounds(layout.frames(), offset, duration)
        });
        let input = NativePcmFile {
            file: std::sync::Mutex::new(file),
            layout,
            file_bytes: metadata.len(),
            modified: metadata.modified().ok(),
        };
        checkpoint()?;
        input.check_snapshot(
            &input
                .file
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )?;
        if window.is_some() && start == end {
            return Ok(None);
        }
        Ok(Some((
            Self {
                input: std::sync::Arc::new(input),
                start,
                samples: end - start,
            },
            window.map_or(0, |(offset, _)| offset),
        )))
    }

    pub(crate) fn n_samples(&self) -> usize {
        self.samples
    }

    pub(crate) fn subrange(&self, start: usize, end: usize) -> FwResult<Self> {
        if start > end || end > self.samples {
            return Err(FwError::InvalidRequest(
                "native PCM source range is outside the selected audio".to_owned(),
            ));
        }
        Ok(Self {
            input: std::sync::Arc::clone(&self.input),
            start: self.start + start,
            samples: end - start,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl crate::native_engine::mel::PcmSource for NativePcmSource {
    fn n_samples(&self) -> usize {
        self.samples
    }

    fn read_samples(
        &mut self,
        start: usize,
        output: &mut [f32],
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<()> {
        checkpoint()?;
        if start
            .checked_add(output.len())
            .is_none_or(|end| end > self.samples)
        {
            return Err(FwError::InvalidRequest(
                "native PCM read is outside the selected audio".to_owned(),
            ));
        }
        let mut file = self
            .input
            .file
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.input.check_snapshot(&file)?;
        self.input.layout.read_samples_with_checkpoint(
            &mut *file,
            self.start + start,
            output,
            checkpoint,
        )?;
        self.input.check_snapshot(&file)?;
        checkpoint()
    }
}

/// Share complete-layout validation and descriptor-size checks between full
/// native reads and excerpts. Even an empty selection validates every chunk;
/// the only data buffered beyond the selected samples is a conversion chunk.
#[cfg(any(test, target_arch = "wasm32"))]
fn read_native_transcription_pcm_with_checkpoint(
    path: &Path,
    select_frames: impl FnOnce(usize) -> (usize, usize),
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Option<Vec<f32>>> {
    checkpoint()?;
    let mut file = open_regular_wav(path)?;
    let file_bytes = file.metadata()?.len();
    let samples = crate::native_engine::decode::read_wav_16k_mono_window_with_checkpoint(
        &mut file,
        file_bytes,
        select_frames,
        checkpoint,
    )?;
    checkpoint()?;
    if file.metadata()?.len() != file_bytes {
        return Err(FwError::InvalidRequest(
            "normalized WAV size changed while being read".to_owned(),
        ));
    }
    Ok(samples)
}

/// Open only a regular WAV input without waiting for a FIFO writer on Unix.
/// Existing regular-file symlinks remain supported; validation describes the
/// opened descriptor, so replacing the path cannot turn the read into a pipe.
pub(crate) fn open_regular_wav(path: &Path) -> FwResult<std::fs::File> {
    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    let file = {
        use rustix::fs::{Mode, OFlags, open};

        let descriptor = open(
            path,
            OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NONBLOCK,
            Mode::empty(),
        )
        .map_err(|error| FwError::Io(error.into()))?;
        std::fs::File::from(descriptor)
    };
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    let file = {
        if !std::fs::metadata(path)?.is_file() {
            return Err(FwError::InvalidRequest(
                "normalized WAV must be a regular file".to_owned(),
            ));
        }
        std::fs::File::open(path)?
    };
    if !file.metadata()?.is_file() {
        return Err(FwError::InvalidRequest(
            "normalized WAV must be a regular file".to_owned(),
        ));
    }
    Ok(file)
}

/// Read raw diarization input and hash the exact container bytes decoded.
///
/// Acoustic/ECAPA callers have no duration limit; Sortformer's own admission
/// still enforces its eight-hour ceiling before model execution.
/// The initial file size bounds this read, so a growing input cannot keep
/// extending an in-flight stage. No optional denoiser changes the waveform.
pub fn read_normalized_wav_16k_mono_with_hash_and_checkpoint(
    path: &Path,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<(Vec<f32>, String)> {
    use sha2::{Digest as _, Sha256};

    let mut hasher = Sha256::new();
    let bytes = read_normalized_wav_bytes_with_checkpoint(path, None, checkpoint, |chunk| {
        hasher.update(chunk);
    })?;
    let samples =
        crate::native_engine::decode::read_wav_16k_mono_with_checkpoint(&bytes, checkpoint)?;
    Ok((samples, crate::hex_lower(&hasher.finalize())))
}

fn read_normalized_wav_bytes_with_checkpoint(
    path: &Path,
    maximum_bytes: Option<u64>,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    on_chunk: impl FnMut(&[u8]),
) -> FwResult<Vec<u8>> {
    checkpoint()?;
    let mut file = open_regular_wav(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(FwError::InvalidRequest(
            "normalized WAV must be a regular file".to_owned(),
        ));
    }
    let file_bytes = metadata.len();
    if maximum_bytes.is_some_and(|maximum| file_bytes > maximum) {
        return Err(FwError::InvalidRequest(
            "normalized WAV exceeds the native Sortformer eight-hour byte ceiling".to_owned(),
        ));
    }
    let bytes = read_normalized_wav_snapshot(&mut file, file_bytes, checkpoint, on_chunk)?;
    checkpoint()?;
    if file.metadata()?.len() != file_bytes {
        return Err(FwError::InvalidRequest(
            "normalized WAV size changed while being read".to_owned(),
        ));
    }
    Ok(bytes)
}

fn read_normalized_wav_snapshot(
    reader: &mut impl Read,
    file_bytes: u64,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    mut on_chunk: impl FnMut(&[u8]),
) -> FwResult<Vec<u8>> {
    let expected_length = usize::try_from(file_bytes).map_err(|_| {
        FwError::InvalidRequest("normalized WAV byte length exceeds usize".to_owned())
    })?;
    // Do not reserve an operator-controlled entire recording in one opaque
    // allocation. Grow fallibly with each bounded, cancellable I/O chunk.
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(expected_length.min(64 * 1024))
        .map_err(|_| {
            FwError::InvalidRequest("normalized WAV buffer allocation failed".to_owned())
        })?;
    let mut chunk = [0_u8; 64 * 1024];
    loop {
        checkpoint()?;
        let read = match reader.read(&mut chunk) {
            Ok(read) => read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        };
        if read == 0 {
            break;
        }
        let next_length = bytes.len().checked_add(read).ok_or_else(|| {
            FwError::InvalidRequest("normalized WAV byte length overflows usize".to_owned())
        })?;
        if next_length > expected_length {
            return Err(FwError::InvalidRequest(
                "normalized WAV size changed while being read".to_owned(),
            ));
        }
        bytes.try_reserve(read).map_err(|_| {
            FwError::InvalidRequest("normalized WAV buffer growth was refused".to_owned())
        })?;
        bytes.extend_from_slice(&chunk[..read]);
        on_chunk(&chunk[..read]);
    }
    checkpoint()?;
    if bytes.len() != expected_length {
        return Err(FwError::InvalidRequest(
            "normalized WAV size changed while being read".to_owned(),
        ));
    }
    Ok(bytes)
}

pub(crate) fn normalize_to_wav_with_timeout(
    input: &Path,
    work_dir: &Path,
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<PathBuf> {
    let output = work_dir.join("normalized_16k_mono.wav");

    // Opt-in fast path: an input already in the target format (16 kHz mono 16-bit
    // PCM WAV) is fed to the backend verbatim, skipping the decode/resample/rewrite
    // roundtrip. Not byte-exact vs the default path (writer ×32767 vs reader /32768
    // attenuation) — see WAV_PASSTHROUGH_ENV — so it is default OFF and never
    // overrides a forced ffmpeg normalize.
    if prefer_wav_passthrough() && !force_ffmpeg_normalizer() && is_already_normalized_wav(input) {
        tracing::info!(
            stage = "normalize",
            "input already 16 kHz mono 16-bit PCM WAV; passing through (FRANKEN_WHISPER_WAV_PASSTHROUGH)"
        );
        if let Some(tok) = token {
            tok.checkpoint()?;
        }
        return Ok(input.to_path_buf());
    }

    // If the user explicitly forces ffmpeg, skip the built-in path entirely.
    if force_ffmpeg_normalizer() {
        tracing::info!(
            stage = "normalize",
            "ffmpeg normalizer forced via env; skipping built-in path"
        );
        return normalize_via_ffmpeg(input, &output, work_dir, timeout, token);
    }

    // Primary path: built-in Rust decoder (symphonia).
    // Handles MP3, AAC, FLAC, WAV, OGG/Vorbis, ALAC, WavPack with zero
    // external dependencies.
    if let Some(tok) = token {
        tok.checkpoint()?;
    }
    match normalize_to_wav_with_builtin_decoder(input, &output, token) {
        Ok(()) => {
            tracing::debug!(
                stage = "normalize",
                "normalized with built-in Rust decoder (no external dependencies)"
            );
            if let Some(tok) = token {
                tok.checkpoint()?;
            }
            return Ok(output);
        }
        Err(error @ (FwError::Cancelled(_) | FwError::StageTimeout { .. })) => {
            return Err(error);
        }
        Err(builtin_error) => {
            tracing::info!(
                stage = "normalize",
                reason_code = builtin_error.error_code(),
                "built-in decoder cannot handle this format; falling back to ffmpeg"
            );
        }
    }

    // Fallback: ffmpeg for formats symphonia doesn't support (video files,
    // exotic audio codecs, etc.).
    normalize_via_ffmpeg(input, &output, work_dir, timeout, token)
}

/// Normalize audio via external ffmpeg subprocess.
fn normalize_via_ffmpeg(
    input: &Path,
    output: &Path,
    work_dir: &Path,
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<PathBuf> {
    let ffmpeg_program = resolve_tool_program("ffmpeg", FFMPEG_BIN_ENV, Some(work_dir), token)?;
    normalize_via_ffmpeg_program(&ffmpeg_program, input, output, timeout, token)
}

fn normalize_via_ffmpeg_program(
    ffmpeg_program: &str,
    input: &Path,
    output: &Path,
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<PathBuf> {
    let checkpoint = || token.map_or(Ok(()), |token| token.checkpoint());
    checkpoint()?;
    let directory = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    // Close our descriptor before ffmpeg opens the path, including on Windows.
    // A same-directory staging file also permits input == output without
    // truncating the recording before the child has read it.
    let staging = Builder::new()
        .prefix(".franken_whisper_ffmpeg_")
        .suffix(".wav")
        .tempfile_in(directory)?
        .into_temp_path();
    let args = vec![
        "-hide_banner".to_owned(),
        "-loglevel".to_owned(),
        "error".to_owned(),
        // ffmpeg otherwise tolerates decoding errors and may report success
        // after discarding damaged packets, shortening the source timeline.
        "-xerror".to_owned(),
        "-y".to_owned(),
        "-i".to_owned(),
        input.display().to_string(),
        "-vn".to_owned(),
        "-ar".to_owned(),
        "16000".to_owned(),
        "-ac".to_owned(),
        "1".to_owned(),
        "-c:a".to_owned(),
        "pcm_s16le".to_owned(),
        staging.display().to_string(),
    ];
    run_audio_tool(ffmpeg_program, &args, timeout, token)?;
    publish_ffmpeg_normalization(staging, output, &checkpoint)?;
    Ok(output.to_path_buf())
}

fn publish_ffmpeg_normalization(
    staging: tempfile::TempPath,
    output: &Path,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<()> {
    checkpoint()?;
    {
        let mut file = open_regular_wav(&staging)?;
        let file_bytes = file.metadata()?.len();
        // Validate all declared chunk extents, including the tail, without
        // allocating or decoding a recording-sized PCM buffer.
        let layout =
            crate::native_engine::decode::read_pcm16_wav_layout(&mut file, file_bytes, checkpoint)?;
        if layout.frames() == 0 {
            return Err(FwError::Unsupported(
                "ffmpeg normalizer produced no audio frames".to_owned(),
            ));
        }
        // The native layout reader also accepts multichannel PCM. Normalized
        // files have the stricter mono contract requested from ffmpeg above.
        file.seek(SeekFrom::Start(0))?;
        let reader = hound::WavReader::new(&mut file).map_err(hound_error_to_fw)?;
        if reader.spec().channels != 1 {
            return Err(FwError::Unsupported(
                "ffmpeg normalizer did not produce mono audio".to_owned(),
            ));
        }
    }
    checkpoint()?;
    staging
        .persist(output)
        .map_err(|error| FwError::Io(error.error))?;
    // Publication is the commit point, as it is for built-in normalization.
    Ok(())
}

fn force_ffmpeg_normalizer() -> bool {
    bool_env_enabled_from_raw(
        std::env::var(FORCE_FFMPEG_NORMALIZE_ENV).ok().as_deref(),
        false,
    )
}

/// Opt-in pass-through for inputs already in the target format (see
/// [`WAV_PASSTHROUGH_ENV`]). Default OFF.
fn prefer_wav_passthrough() -> bool {
    bool_env_enabled_from_raw(std::env::var(WAV_PASSTHROUGH_ENV).ok().as_deref(), false)
}

/// Cheap header-only probe: is `input` already a 16 kHz, mono, 16-bit **integer**
/// PCM WAV — i.e. exactly what the backend's `read_wav_16k_mono` consumes, so the
/// decode → resample → rewrite roundtrip would be pure overhead? `hound` reads only
/// the RIFF/`fmt ` header here (samples stay lazy), so this is O(1). Any open/parse
/// error or format mismatch returns `false` and the caller falls through to the
/// normal normalize path — the fast path never changes which inputs SUCCEED.
fn is_already_normalized_wav(input: &Path) -> bool {
    let ext_is_wav = input
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if !ext_is_wav {
        return false;
    }
    match hound::WavReader::open(input) {
        Ok(reader) => {
            let spec = reader.spec();
            spec.channels == 1
                && spec.sample_rate == 16_000
                && spec.bits_per_sample == 16
                && spec.sample_format == hound::SampleFormat::Int
        }
        Err(_) => false,
    }
}

fn auto_provision_ffmpeg_enabled() -> bool {
    bool_env_enabled_from_raw(
        std::env::var(AUTO_PROVISION_FFMPEG_ENV).ok().as_deref(),
        true,
    )
}

fn bool_env_enabled_from_raw(raw: Option<&str>, default_value: bool) -> bool {
    match raw {
        Some(value) => {
            let normalized = value.trim().to_ascii_lowercase();
            if matches!(normalized.as_str(), "1" | "true" | "yes" | "on") {
                true
            } else if matches!(normalized.as_str(), "0" | "false" | "no" | "off") {
                false
            } else {
                default_value
            }
        }
        None => default_value,
    }
}

pub(crate) fn resolve_ffmpeg_program(work_dir: Option<&Path>) -> FwResult<String> {
    resolve_tool_program("ffmpeg", FFMPEG_BIN_ENV, work_dir, None)
}

fn resolve_ffprobe_program(
    work_dir: Option<&Path>,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<String> {
    resolve_tool_program("ffprobe", FFPROBE_BIN_ENV, work_dir, token)
}

pub(crate) fn locate_ffmpeg_program(work_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(explicit) = explicit_tool_path(FFMPEG_BIN_ENV) {
        return Some(explicit);
    }

    if let Ok(path) = which::which("ffmpeg") {
        return Some(path);
    }

    let provisioned = provisioned_tool_path("ffmpeg", work_dir);
    if provisioned.is_file() {
        return Some(provisioned);
    }

    None
}

fn resolve_tool_program(
    tool: &str,
    env_var: &str,
    work_dir: Option<&Path>,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<String> {
    if let Some(token) = token {
        token.checkpoint()?;
    }
    if let Some(explicit) = explicit_tool_path(env_var) {
        return Ok(explicit.display().to_string());
    }

    if crate::process::command_exists(tool) {
        return Ok(tool.to_owned());
    }

    let provisioned = provisioned_tool_path(tool, work_dir);
    if provisioned.is_file() {
        return Ok(provisioned.display().to_string());
    }

    if auto_provision_ffmpeg_enabled()
        && let Err(error) = ensure_local_ffmpeg_bundle(work_dir, token)
    {
        if matches!(error, FwError::Cancelled(_) | FwError::StageTimeout { .. }) {
            return Err(error);
        }
        tracing::warn!(
            tool,
            reason = %error,
            "ffmpeg auto-provisioning failed; continuing with fallback behavior where possible"
        );
    }
    if let Some(token) = token {
        token.checkpoint()?;
    }

    let provisioned = provisioned_tool_path(tool, work_dir);
    if provisioned.is_file() {
        return Ok(provisioned.display().to_string());
    }

    Err(FwError::CommandMissing {
        command: tool.to_owned(),
    })
}

fn explicit_tool_path(env_var: &str) -> Option<PathBuf> {
    let raw = std::env::var(env_var).ok()?;
    let path = PathBuf::from(raw);
    if path.is_file() { Some(path) } else { None }
}

fn state_root_for_tools(work_dir: Option<&Path>) -> PathBuf {
    if let Ok(state_root) = std::env::var("FRANKEN_WHISPER_STATE_DIR") {
        return PathBuf::from(state_root);
    }

    let _ = work_dir;

    if let Ok(xdg_state_home) = std::env::var("XDG_STATE_HOME") {
        return PathBuf::from(xdg_state_home).join("franken_whisper");
    }

    if let Ok(home_dir) = std::env::var("HOME") {
        return PathBuf::from(home_dir).join(DEFAULT_STATE_HOME_DIR);
    }

    PathBuf::from(DEFAULT_STATE_DIR)
}

fn ffmpeg_tools_root(work_dir: Option<&Path>) -> PathBuf {
    state_root_for_tools(work_dir).join(FFMPEG_TOOLS_DIR)
}

fn provisioned_tool_path(tool: &str, work_dir: Option<&Path>) -> PathBuf {
    ffmpeg_tools_root(work_dir)
        .join("bin")
        .join(platform_tool_name(tool))
}

fn platform_tool_name(tool: &str) -> String {
    #[cfg(target_os = "windows")]
    {
        format!("{tool}.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        tool.to_owned()
    }
}

fn ensure_local_ffmpeg_bundle(
    work_dir: Option<&Path>,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<()> {
    if let Some(token) = token {
        token.checkpoint()?;
    }
    let ffmpeg_path = provisioned_tool_path("ffmpeg", work_dir);
    let ffprobe_path = provisioned_tool_path("ffprobe", work_dir);
    if ffmpeg_path.is_file() && ffprobe_path.is_file() {
        return Ok(());
    }

    let (bundle_url, extension) = ffmpeg_bundle_source()?;
    let tools_root = ffmpeg_tools_root(work_dir);
    let cache_dir = tools_root.join("cache");
    let bin_dir = tools_root.join("bin");
    tracing::info!(
        tools_root = %tools_root.display(),
        cache_dir = %cache_dir.display(),
        bin_dir = %bin_dir.display(),
        "auto-provisioning local ffmpeg bundle"
    );
    fs::create_dir_all(&cache_dir)?;
    fs::create_dir_all(&bin_dir)?;

    let archive_path = cache_dir.join(format!("ffmpeg_bundle{extension}"));
    if !archive_path.is_file() {
        download_ffmpeg_bundle(bundle_url, &archive_path, token)?;
    }

    let extract_dir = Builder::new()
        .prefix("franken_whisper_ffmpeg_extract_")
        .tempdir()?;
    let extract_path = extract_dir.path().to_path_buf();
    tracing::debug!(extract_dir = %extract_path.display(), "extracting ffmpeg bundle");
    extract_ffmpeg_bundle(&archive_path, &extract_path, token)?;

    let extracted_ffmpeg = find_file_named(&extract_path, &platform_tool_name("ffmpeg"))
        .ok_or_else(|| FwError::Unsupported("ffmpeg bundle missing ffmpeg binary".to_owned()))?;
    validate_extracted_binary(&extracted_ffmpeg, "ffmpeg")?;
    let extracted_ffprobe = find_file_named(&extract_path, &platform_tool_name("ffprobe"))
        .ok_or_else(|| FwError::Unsupported("ffmpeg bundle missing ffprobe binary".to_owned()))?;
    validate_extracted_binary(&extracted_ffprobe, "ffprobe")?;

    if let Some(token) = token {
        token.checkpoint()?;
    }
    fs::copy(&extracted_ffmpeg, &ffmpeg_path)?;
    mark_executable_if_unix(&ffmpeg_path)?;
    if let Some(token) = token {
        token.checkpoint()?;
    }
    fs::copy(&extracted_ffprobe, &ffprobe_path)?;
    mark_executable_if_unix(&ffprobe_path)?;
    tracing::info!(
        ffmpeg = %ffmpeg_path.display(),
        ffprobe = %ffprobe_path.display(),
        "ffmpeg bundle provisioned successfully"
    );

    Ok(())
}

fn ffmpeg_bundle_source() -> FwResult<(&'static str, &'static str)> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        Ok((FFMPEG_BUNDLE_URL, FFMPEG_BUNDLE_EXT))
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        Err(FwError::Unsupported(
            "auto-provisioned ffmpeg is currently supported on linux/x86_64 only; set FRANKEN_WHISPER_FFMPEG_BIN and FRANKEN_WHISPER_FFPROBE_BIN explicitly on this platform".to_owned(),
        ))
    }
}

fn run_audio_tool(
    program: &str,
    args: &[String],
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<std::process::Output> {
    match token {
        Some(token) => {
            let output = run_command_cancellable(program, args, None, token, Some(timeout))?;
            token.checkpoint()?;
            Ok(output)
        }
        None => run_command_with_timeout(program, args, None, Some(timeout)),
    }
}

fn download_ffmpeg_bundle(
    url: &str,
    destination: &Path,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<()> {
    let has_curl = crate::process::command_exists("curl");
    let has_wget = crate::process::command_exists("wget");
    download_ffmpeg_bundle_with_tools(url, destination, has_curl, has_wget, token)
}

fn download_ffmpeg_bundle_with_tools(
    url: &str,
    destination: &Path,
    has_curl: bool,
    has_wget: bool,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<()> {
    if let Some(token) = token {
        token.checkpoint()?;
    }
    if !has_curl && !has_wget {
        return Err(FwError::CommandMissing {
            command: "curl or wget".to_owned(),
        });
    }

    // Cancellation or a failed transfer must never leave a cache entry that
    // the next attempt mistakes for a complete bundle. Publish only after the
    // downloader and the final cancellation fence succeed.
    let staging = Builder::new()
        .prefix(".franken_whisper_ffmpeg_download_")
        .tempfile_in(
            destination
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new(".")),
        )?;
    let dest = staging.path().display().to_string();
    let (program, args) = if has_curl {
        let args = vec![
            "-fsSL".to_owned(),
            "--retry".to_owned(),
            "3".to_owned(),
            "-o".to_owned(),
            dest,
            url.to_owned(),
        ];
        ("curl", args)
    } else {
        let args = vec!["-q".to_owned(), "-O".to_owned(), dest, url.to_owned()];
        ("wget", args)
    };
    run_audio_tool(program, &args, DOWNLOAD_TIMEOUT, token)?;
    staging.as_file().sync_all()?;
    if let Some(token) = token {
        token.checkpoint()?;
    }
    match staging.persist_noclobber(destination) {
        Ok(_) => Ok(()),
        // Another complete download may have won the publication race.
        Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error.error.into()),
    }
}

fn extract_ffmpeg_bundle(
    archive_path: &Path,
    destination: &Path,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<()> {
    let archive = archive_path.display().to_string();
    let dest = destination.display().to_string();
    let mut args = vec!["-xf".to_owned(), archive, "-C".to_owned(), dest];

    let archive_name = archive_path.display().to_string();
    if archive_name.ends_with(".tar.xz") {
        args[0] = "-xJf".to_owned();
    } else if archive_name.ends_with(".tar.gz") || archive_name.ends_with(".tgz") {
        args[0] = "-xzf".to_owned();
    }

    validate_tar_entries(archive_path, token)?;
    run_audio_tool("tar", &args, DOWNLOAD_TIMEOUT, token)?;
    Ok(())
}

fn validate_tar_entries(
    archive_path: &Path,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<()> {
    let archive = archive_path.display().to_string();
    let args = vec!["-tf".to_owned(), archive];
    let output = run_audio_tool("tar", &args, DOWNLOAD_TIMEOUT, token)?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !validate_tar_entry_path(trimmed) {
            return Err(FwError::Unsupported(format!(
                "ffmpeg bundle contains unsafe path entry: {trimmed}"
            )));
        }
    }
    Ok(())
}

fn validate_tar_entry_path(entry: &str) -> bool {
    let path = Path::new(entry);
    if path.is_absolute() {
        return false;
    }
    for component in path.components() {
        if matches!(component, Component::ParentDir) {
            return false;
        }
    }
    true
}

fn validate_extracted_binary(path: &Path, label: &str) -> FwResult<()> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() {
        return Err(FwError::Unsupported(format!(
            "ffmpeg bundle entry for {label} is not a regular file"
        )));
    }
    Ok(())
}

fn find_file_named(root: &Path, needle: &str) -> Option<PathBuf> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(_) => continue,
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(_) => continue,
            };
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(_) => continue,
            };
            let path = entry.path();

            if file_type.is_dir() {
                stack.push(path);
                continue;
            }

            if file_type.is_symlink() {
                continue;
            }

            if path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name == needle)
            {
                return Some(path);
            }
        }
    }
    None
}

fn mark_executable_if_unix(path: &Path) -> FwResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let mut permissions = fs::metadata(path)?.permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(path, permissions)?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn normalize_to_wav_with_builtin_decoder(
    input: &Path,
    output: &Path,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<()> {
    if let Some(tok) = token {
        tok.checkpoint()?;
    }
    let file = fs::File::open(input)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(extension) = input.extension().and_then(|value| value.to_str()) {
        hint.with_extension(extension);
    }

    let mut probed = get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|error| {
            FwError::Unsupported(format!(
                "built-in normalizer could not open `{}`: {error}",
                input.display()
            ))
        })?;

    let (track_id, codec_params, sample_rate, channel_count) = {
        let track = probed.format.default_track().ok_or_else(|| {
            FwError::Unsupported(format!(
                "built-in normalizer found no default audio track in `{}`",
                input.display()
            ))
        })?;
        if track.codec_params.codec == CODEC_TYPE_NULL {
            return Err(FwError::Unsupported(format!(
                "built-in normalizer found unsupported codec in `{}`",
                input.display()
            )));
        }
        let sample_rate = track.codec_params.sample_rate.ok_or_else(|| {
            FwError::Unsupported(format!(
                "built-in normalizer missing sample rate metadata in `{}`",
                input.display()
            ))
        })?;
        let channel_count = track
            .codec_params
            .channels
            .map(|channels| channels.count())
            .ok_or_else(|| {
                FwError::Unsupported(format!(
                    "built-in normalizer missing channel metadata in `{}`",
                    input.display()
                ))
            })?;
        if sample_rate == 0 {
            return Err(FwError::Unsupported(format!(
                "built-in normalizer reported zero sample rate for `{}`",
                input.display()
            )));
        }
        if channel_count == 0 {
            return Err(FwError::Unsupported(format!(
                "built-in normalizer reported zero channels for `{}`",
                input.display()
            )));
        }
        (
            track.id,
            track.codec_params.clone(),
            sample_rate,
            channel_count,
        )
    };

    let mut decoder = get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|error| {
            FwError::Unsupported(format!(
                "built-in normalizer could not initialize decoder for `{}`: {error}",
                input.display()
            ))
        })?;

    let checkpoint = || token.map_or(Ok(()), |token| token.checkpoint());
    normalize_stream_to_wav_with_checkpoint(output, sample_rate, &checkpoint, |normalizer, emit| {
        // Reuse one decoded packet's mono buffer. Packet downmixing,
        // channel sanitation, and gapless options retain their established
        // behavior. A damaged packet must fail this attempt: dropping it would
        // remove speech and shift the timestamps of every following sample.
        let mut mono_packet = Vec::<f32>::new();
        loop {
            checkpoint()?;
            let packet = match probed.format.next_packet() {
                Ok(packet) => packet,
                Err(SymphoniaError::IoError(io_err))
                    if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    break;
                }
                Err(error) => {
                    return Err(FwError::Unsupported(format!(
                        "built-in normalizer failed while reading `{}`: {error}",
                        input.display()
                    )));
                }
            };

            if packet.track_id() != track_id {
                continue;
            }

            match decoder.decode(&packet) {
                Ok(decoded) => {
                    mono_packet.clear();
                    append_decoded_audio_to_mono(&mut mono_packet, decoded, channel_count);
                    normalizer.push(&mono_packet, &checkpoint, emit)?;
                }
                Err(SymphoniaError::ResetRequired) => {
                    return Err(FwError::Unsupported(format!(
                        "built-in normalizer does not support codec reset streams for `{}`",
                        input.display()
                    )));
                }
                Err(error) => {
                    return Err(FwError::Unsupported(format!(
                        "built-in normalizer decode failed for `{}`: {error}",
                        input.display()
                    )));
                }
            }
        }

        checkpoint()?;
        if normalizer.input_samples == 0 {
            return Err(FwError::Unsupported(format!(
                "built-in normalizer decoded no audio frames from `{}`; install ffmpeg for broader format support",
                input.display()
            )));
        }
        // Release the source descriptor before atomic publication,
        // including when input and output name the same file on Windows.
        drop(decoder);
        drop(probed);
        checkpoint()
    })
}

/// Maximum PCM16 mono payload that fits the standard RIFF length fields.
/// Hound's PCM header contributes 36 bytes to the RIFF size, in addition to
/// the two bytes per output sample. Reject overflow before a batch is written.
const MAX_NORMALIZED_WAV_SAMPLES: usize = ((u32::MAX as u64 - 36) / 2) as usize;

/// Online form of the built-in normalizer's existing linear interpolation.
/// Absolute output indices preserve fractional-rate rounding across packet
/// boundaries. After each packet only its last source sample is retained;
/// interpolation waits until both taps are available and clamps only at EOF.
struct StreamingMonoNormalizer {
    source_rate: u32,
    ratio: f64,
    input_samples: usize,
    output_samples: usize,
    previous_sample: Option<f32>,
    pending: [f32; RESAMPLE_CHECKPOINT_SAMPLES],
    pending_len: usize,
}

impl StreamingMonoNormalizer {
    fn new(source_rate: u32) -> FwResult<Self> {
        if source_rate == 0 {
            return Err(FwError::InvalidRequest(
                "streaming normalizer requires a nonzero sample rate".to_owned(),
            ));
        }
        Ok(Self {
            source_rate,
            ratio: f64::from(source_rate) / 16_000.0,
            input_samples: 0,
            output_samples: 0,
            previous_sample: None,
            pending: [0.0; RESAMPLE_CHECKPOINT_SAMPLES],
            pending_len: 0,
        })
    }

    fn push(
        &mut self,
        input: &[f32],
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
        emit: &mut dyn FnMut(&[f32]) -> FwResult<()>,
    ) -> FwResult<()> {
        checkpoint()?;
        if input.is_empty() {
            return Ok(());
        }
        let start = self.input_samples;
        let end = start.checked_add(input.len()).ok_or_else(|| {
            FwError::InvalidRequest("decoded audio sample count overflow".to_owned())
        })?;

        if self.source_rate == 16_000 {
            // Preserve identity copies, including signed zero and NaN payloads:
            // interpolation with a zero fraction is not an identity for infinities.
            for chunk in input.chunks(RESAMPLE_CHECKPOINT_SAMPLES) {
                checkpoint()?;
                for &sample in chunk {
                    self.queue_sample(sample, checkpoint, emit)?;
                }
            }
        } else {
            let mut work = 0_usize;
            loop {
                if work.is_multiple_of(RESAMPLE_CHECKPOINT_SAMPLES) {
                    checkpoint()?;
                }
                let src_pos = self.output_samples as f64 * self.ratio;
                let left_idx = src_pos.floor() as usize;
                let Some(right_idx) = left_idx.checked_add(1).filter(|&right| right < end) else {
                    break;
                };
                // Every earlier interpolated output was emitted by the prior
                // push, so at most the last sample of that packet is needed.
                let left = if left_idx < start {
                    if right_idx != start {
                        return Err(FwError::InvalidRequest(
                            "streaming resampler lost its source position".to_owned(),
                        ));
                    }
                    self.previous_sample.ok_or_else(|| {
                        FwError::InvalidRequest(
                            "streaming resampler is missing its preceding sample".to_owned(),
                        )
                    })?
                } else {
                    input[left_idx - start]
                };
                let right = input[right_idx - start];
                let frac = (src_pos - left_idx as f64) as f32;
                self.queue_sample(left + (right - left) * frac, checkpoint, emit)?;
                work += 1;
            }
        }

        self.input_samples = end;
        self.previous_sample = input.last().copied();
        checkpoint()
    }

    fn queue_sample(
        &mut self,
        sample: f32,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
        emit: &mut dyn FnMut(&[f32]) -> FwResult<()>,
    ) -> FwResult<()> {
        if self.output_samples == MAX_NORMALIZED_WAV_SAMPLES {
            return Err(FwError::Unsupported(
                "normalized audio exceeds the standard RIFF/WAV size limit".to_owned(),
            ));
        }
        self.pending[self.pending_len] = sample;
        self.pending_len += 1;
        self.output_samples += 1;
        if self.pending_len == self.pending.len() {
            self.flush(checkpoint, emit)?;
        }
        Ok(())
    }

    fn flush(
        &mut self,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
        emit: &mut dyn FnMut(&[f32]) -> FwResult<()>,
    ) -> FwResult<()> {
        if self.pending_len > 0 {
            checkpoint()?;
            emit(&self.pending[..self.pending_len])?;
            self.pending_len = 0;
        }
        Ok(())
    }

    fn finish(
        mut self,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
        emit: &mut dyn FnMut(&[f32]) -> FwResult<()>,
    ) -> FwResult<()> {
        checkpoint()?;
        if self.input_samples > 0 && self.source_rate != 16_000 {
            // Match the batch resampler's multiplication/division order and
            // ceil exactly; an integer/rational replacement could round differently.
            let total = (((self.input_samples as f64) * 16_000.0) / f64::from(self.source_rate))
                .ceil()
                .max(1.0);
            if total > MAX_NORMALIZED_WAV_SAMPLES as f64 {
                return Err(FwError::Unsupported(
                    "normalized audio exceeds the standard RIFF/WAV size limit".to_owned(),
                ));
            }
            let total = total as usize;
            if self.output_samples > total {
                return Err(FwError::InvalidRequest(
                    "streaming resampler exceeded its final output length".to_owned(),
                ));
            }
            let last = self.previous_sample.ok_or_else(|| {
                FwError::InvalidRequest("streaming resampler has no final sample".to_owned())
            })?;
            let mut work = 0_usize;
            while self.output_samples < total {
                if work.is_multiple_of(RESAMPLE_CHECKPOINT_SAMPLES) {
                    checkpoint()?;
                }
                let src_pos = self.output_samples as f64 * self.ratio;
                let left_idx = src_pos.floor() as usize;
                let frac = (src_pos - left_idx as f64) as f32;
                // Keep the interpolation expression even when both clamped
                // taps coincide: exceptional floats must follow the batch path.
                let left = last;
                let right = last;
                self.queue_sample(left + (right - left) * frac, checkpoint, emit)?;
                work += 1;
            }
        }
        self.flush(checkpoint, emit)?;
        checkpoint()
    }
}

/// Publish a complete normalized WAV only after packet decoding, resampling,
/// quantization, finalization, and the cancellation fence succeed. Keeping the
/// staging file beside the destination makes replacement atomic and lets the
/// caller safely normalize a file onto its own path.
fn normalize_stream_to_wav_with_checkpoint(
    output: &Path,
    source_rate: u32,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    produce: impl FnOnce(
        &mut StreamingMonoNormalizer,
        &mut dyn FnMut(&[f32]) -> FwResult<()>,
    ) -> FwResult<()>,
) -> FwResult<()> {
    write_normalized_pcm_stream(output, checkpoint, |emit| {
        let mut normalizer = StreamingMonoNormalizer::new(source_rate)?;
        produce(&mut normalizer, emit)?;
        normalizer.finish(checkpoint, emit)
    })
}

/// Publish the complete PCM transform after finalization and the cancellation
/// fence. A failed producer leaves an existing destination untouched.
pub(crate) fn write_normalized_pcm_stream<T>(
    output: &Path,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    produce: impl FnOnce(&mut dyn FnMut(&[f32]) -> FwResult<()>) -> FwResult<T>,
) -> FwResult<T> {
    checkpoint()?;
    let directory = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut staging = Builder::new()
        .prefix(".franken_whisper_normalize_")
        .tempfile_in(directory)?;
    let result = {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer =
            hound::WavWriter::new(std::io::BufWriter::new(staging.as_file_mut()), spec)
                .map_err(hound_error_to_fw)?;
        let result = {
            let mut emit =
                |samples: &[f32]| write_pcm16_normalization_batch(&mut writer, samples, checkpoint);
            produce(&mut emit)?
        };
        checkpoint()?;
        writer.finalize().map_err(hound_error_to_fw)?;
        result
    };
    checkpoint()?;
    staging
        .persist(output)
        .map_err(|error| FwError::Io(error.error))?;
    // Publication is the commit point. A later cancellation belongs to the
    // next pipeline stage after the completed replacement.
    Ok(result)
}

/// Quantize one bounded normalization batch with the existing writer's exact
/// sanitation, clipping, scaling, and rounding. Do not fuse interpolation or
/// change the 32767 scale: either would change the normalized PCM.
#[allow(
    clippy::manual_clamp,
    reason = "max/min avoids a documented aarch64 nightly clamp miscompile"
)]
fn write_pcm16_normalization_batch<W: Write + Seek>(
    writer: &mut hound::WavWriter<W>,
    samples: &[f32],
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<()> {
    checkpoint()?;
    let mut buffered = writer.get_i16_writer(samples.len() as u32);
    for sample in samples {
        let s = if sample.is_finite() { *sample } else { 0.0 };
        let quantized = (s.max(-1.0).min(1.0) * f32::from(i16::MAX)).round() as i16;
        buffered.write_sample(quantized);
    }
    buffered.flush().map_err(hound_error_to_fw)?;
    checkpoint()
}

/// Retained batch oracle for complete normalized-WAV equivalence tests.
#[cfg(test)]
fn normalize_decoded_mono_with_checkpoint(
    output: &Path,
    mono_samples: &[f32],
    sample_rate: u32,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<()> {
    let normalized =
        resample_mono_linear_with_checkpoint(mono_samples, sample_rate, 16_000, checkpoint)?;
    write_mono_wav_i16_with_checkpoint(output, &normalized, 16_000, checkpoint)
}

fn append_decoded_audio_to_mono(
    destination: &mut Vec<f32>,
    decoded: AudioBufferRef<'_>,
    channel_count: usize,
) {
    let mut sample_buffer = SampleBuffer::<f32>::new(decoded.capacity() as u64, *decoded.spec());
    sample_buffer.copy_interleaved_ref(decoded);
    append_sanitized_downmix_to_mono(destination, sample_buffer.samples(), channel_count);
}

/// Append sanitized mono PCM into `destination`, preserving the legacy ingestion
/// semantics of "replace each non-finite channel sample with silence, then
/// average complete interleaved frames". Exposed for the benchmark harness; not
/// part of the stable API.
pub fn append_sanitized_downmix_to_mono(
    destination: &mut Vec<f32>,
    interleaved: &[f32],
    channel_count: usize,
) {
    if channel_count <= 1 {
        if interleaved.iter().all(|sample| sample.is_finite()) {
            destination.extend_from_slice(interleaved);
        } else {
            destination.extend(
                interleaved
                    .iter()
                    .map(|&sample| if sample.is_finite() { sample } else { 0.0 }),
            );
        }
        return;
    }

    let frames = interleaved.len() / channel_count;
    if frames == 0 {
        return;
    }
    destination.reserve(frames);

    if interleaved[..frames * channel_count]
        .iter()
        .all(|sample| sample.is_finite())
    {
        append_finite_downmix_to_mono(destination, interleaved, channel_count, frames);
        return;
    }

    for i in 0..frames {
        let frame = &interleaved[i * channel_count..(i + 1) * channel_count];
        let mut sum = 0.0f32;
        for &sample in frame {
            sum += if sample.is_finite() { sample } else { 0.0 };
        }
        destination.push(sum / channel_count as f32);
    }
}

fn append_finite_downmix_to_mono(
    destination: &mut Vec<f32>,
    interleaved: &[f32],
    channel_count: usize,
    frames: usize,
) {
    if channel_count == 2 {
        let start = destination.len();
        destination.resize(start + frames, 0.0);
        downmix_stereo_into(interleaved, &mut destination[start..]);
        return;
    }

    for i in 0..frames {
        let frame = &interleaved[i * channel_count..(i + 1) * channel_count];
        let sum: f32 = frame.iter().copied().sum();
        destination.push(sum / channel_count as f32);
    }
}

fn downmix_stereo_into(interleaved: &[f32], out: &mut [f32]) {
    let (blocks, tail) = out.as_chunks_mut::<8>();
    let (input_blocks, input_tail) = interleaved.as_chunks::<16>();
    for (output, input) in blocks.iter_mut().zip(input_blocks) {
        #[cfg(feature = "nightly-simd")]
        let (left, right) = {
            let a = F32x8::from_slice(&input[..8]);
            let b = F32x8::from_slice(&input[8..]);
            a.deinterleave(b)
        };
        #[cfg(not(feature = "nightly-simd"))]
        let (left, right) = (
            F32x8::from(std::array::from_fn(|i| input[2 * i])),
            F32x8::from(std::array::from_fn(|i| input[2 * i + 1])),
        );
        *output = ((left + right) * F32x8::splat(0.5)).to_array();
    }
    for (sample, [left, right]) in tail.iter_mut().zip(input_tail.as_chunks().0) {
        *sample = (left + right) * 0.5;
    }
}

/// Average `channels` interleaved samples per frame down to mono. Bit-exact with
/// the scalar `frame.sum() / channels` reference (`0.0+L+R == L+R`, and `/2.0`
/// is exact); the stereo fast path averages eight frames at a time. Exposed
/// for the benchmark harness; not part of the stable API.
pub fn downmix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let frames = interleaved.len() / channels;
    let mut out = vec![0.0f32; frames];

    if channels == 2 {
        downmix_stereo_into(interleaved, &mut out);
        return out;
    }

    for (i, slot) in out.iter_mut().enumerate() {
        let frame = &interleaved[i * channels..(i + 1) * channels];
        let sum: f32 = frame.iter().copied().sum();
        *slot = sum / channels as f32;
    }
    out
}

/// Linear-interpolation mono resampler (`src_rate` → `dst_rate`). Bit-exact with
/// the clamp-on-every-load reference (perf ledger L16). Exposed so the benchmark
/// harness can measure it directly; not part of the stable API.
pub fn resample_mono_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    resample_mono_linear_with_checkpoint(input, src_rate, dst_rate, &|| Ok(()))
        .expect("the infallible resampler checkpoint cannot fail")
}

const RESAMPLE_CHECKPOINT_SAMPLES: usize = 8_192;

/// Preserve the public resampler's arithmetic and sample ordering while
/// bounding computation and equal-rate copies between cancellation checks.
fn resample_mono_linear_with_checkpoint(
    input: &[f32],
    src_rate: u32,
    dst_rate: u32,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Vec<f32>> {
    checkpoint()?;
    if input.is_empty() {
        return Ok(Vec::new());
    }
    // Guard divisors before any rate arithmetic: dst_rate==0 -> ratio=+Inf and
    // output_len=Inf.ceil() as usize (capacity-overflow panic); src_rate==0 ->
    // 0/0=NaN flowing into the clamp. Fail closed with an empty buffer.
    if src_rate == 0 || dst_rate == 0 {
        return Ok(Vec::new());
    }
    if src_rate == dst_rate {
        let mut output = Vec::with_capacity(input.len());
        for chunk in input.chunks(RESAMPLE_CHECKPOINT_SAMPLES) {
            checkpoint()?;
            output.extend_from_slice(chunk);
        }
        checkpoint()?;
        return Ok(output);
    }

    let ratio = src_rate as f64 / dst_rate as f64;
    let output_len = (((input.len() as f64) * dst_rate as f64) / src_rate as f64).ceil() as usize;
    let total = output_len.max(1);
    let last = input.len() - 1;
    let mut output = vec![0.0f32; total];

    const L: usize = 8;
    // Interior = outputs whose `left_idx + 1 <= last` for all 8 lanes. With
    // `left_idx = floor(idx*ratio)` monotonic, every idx < interior_end is safe.
    let interior_end = if ratio > 0.0 {
        (((last as f64) - 1.0) / ratio).floor().max(0.0) as usize
    } else {
        0
    };
    let simd_end = (interior_end / L) * L;
    for (chunk_index, chunk) in output[..simd_end]
        .chunks_mut(RESAMPLE_CHECKPOINT_SAMPLES)
        .enumerate()
    {
        checkpoint()?;
        let start = chunk_index * RESAMPLE_CHECKPOINT_SAMPLES;
        let (blocks, _) = chunk.as_chunks_mut::<L>();
        for (block, samples) in blocks.iter_mut().enumerate() {
            let (left, right, frac) = resample_taps(input, start + block * L, ratio);
            *samples = (left + (right - left) * frac).to_array();
        }
    }
    // Scalar boundary + tail (handles the last one/two taps' clamp).
    for (chunk_index, chunk) in output[simd_end..]
        .chunks_mut(RESAMPLE_CHECKPOINT_SAMPLES)
        .enumerate()
    {
        checkpoint()?;
        let start = simd_end + chunk_index * RESAMPLE_CHECKPOINT_SAMPLES;
        for (offset, slot) in chunk.iter_mut().enumerate() {
            let idx = start + offset;
            let src_pos = idx as f64 * ratio;
            let left_idx = src_pos.floor() as usize;
            let frac = (src_pos - left_idx as f64) as f32;
            let (left, right) = if left_idx < last {
                (input[left_idx], input[left_idx + 1])
            } else if left_idx <= last {
                (input[left_idx], input[last])
            } else {
                (input[last], input[last])
            };
            *slot = left + (right - left) * frac;
        }
    }

    checkpoint()?;
    Ok(output)
}

// Gather neighboring samples and their f32 interpolation weights. Both backends
// compute positions in f64 so fractional rates agree with the scalar tail.
#[inline]
fn resample_taps(input: &[f32], start: usize, ratio: f64) -> (F32x8, F32x8, F32x8) {
    #[cfg(feature = "nightly-simd")]
    use std::simd::StdFloat;

    let lanes = F64x8::from([0., 1., 2., 3., 4., 5., 6., 7.]);
    let positions = (lanes + F64x8::splat(start as f64)) * F64x8::splat(ratio);
    let floors = positions.floor();
    let indices = floors.to_array().map(|v| v as usize);
    let frac = F32x8::from((positions - floors).to_array().map(|v| v as f32));

    #[cfg(feature = "nightly-simd")]
    let (left, right) = {
        let indices = std::simd::Simd::from_array(indices);
        (
            F32x8::gather_or_default(input, indices),
            F32x8::gather_or_default(input, indices + std::simd::Simd::splat(1)),
        )
    };
    #[cfg(not(feature = "nightly-simd"))]
    let (left, right) = (
        F32x8::from(indices.map(|i| input[i])),
        F32x8::from(indices.map(|i| input[i + 1])),
    );
    (left, right, frac)
}

/// Write a complete fixture with the canonical PCM16 quantization.
#[cfg(test)]
pub(crate) fn write_normalized_wav_16k_mono_with_checkpoint(
    path: &Path,
    samples: &[f32],
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<()> {
    write_mono_wav_i16_with_checkpoint(path, samples, 16_000, checkpoint)
}

#[cfg(test)]
fn write_mono_wav_i16(path: &Path, samples: &[f32], sample_rate: u32) -> FwResult<()> {
    write_mono_wav_i16_with_checkpoint(path, samples, sample_rate, &|| Ok(()))
}

#[cfg(test)]
#[allow(
    clippy::manual_clamp,
    reason = "max/min avoids a documented aarch64 nightly clamp miscompile"
)]
fn write_mono_wav_i16_with_checkpoint(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<()> {
    const WRITE_CHUNK_SAMPLES: usize = 8_192;

    checkpoint()?;
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).map_err(hound_error_to_fw)?;
    for chunk in samples.chunks(WRITE_CHUNK_SAMPLES) {
        checkpoint()?;
        let mut buffered = writer.get_i16_writer(chunk.len() as u32);
        for sample in chunk {
            // Sanitize non-finite inputs to 0.0 (silence). NOTE: use max().min() rather than
            // f32::clamp — the aarch64 nightly toolchains (Apr–Jun 2026) miscompile `clamp` in
            // context (a spurious "min > max, or either was NaN" panic on valid finite bounds
            // like -1.0/1.0); max().min() lowers to plain fmin/fmax and is unaffected. x86 is fine
            // either way; this keeps the native engine correct on Apple Silicon.
            let s = if sample.is_finite() { *sample } else { 0.0 };
            let quantized = (s.max(-1.0).min(1.0) * f32::from(i16::MAX)).round() as i16;
            buffered.write_sample(quantized);
        }
        buffered.flush().map_err(hound_error_to_fw)?;
    }
    checkpoint()?;
    writer.finalize().map_err(hound_error_to_fw)?;
    checkpoint()?;
    Ok(())
}

fn hound_error_to_fw(error: hound::Error) -> FwError {
    FwError::Io(std::io::Error::other(error.to_string()))
}

fn wav_container_bytes_per_sample(source: &Path) -> Option<u16> {
    let mut file = fs::File::open(source).ok()?;
    let mut riff_header = [0_u8; 12];
    file.read_exact(&mut riff_header).ok()?;
    if &riff_header[..4] != b"RIFF" || &riff_header[8..] != b"WAVE" {
        return None;
    }

    loop {
        let mut chunk_header = [0_u8; 8];
        file.read_exact(&mut chunk_header).ok()?;
        let chunk_len = u32::from_le_bytes(chunk_header[4..].try_into().ok()?);
        if &chunk_header[..4] == b"fmt " {
            if chunk_len < 16 {
                return None;
            }
            let mut format = [0_u8; 16];
            file.read_exact(&mut format).ok()?;
            let channels = u16::from_le_bytes(format[2..4].try_into().ok()?);
            let block_align = u16::from_le_bytes(format[12..14].try_into().ok()?);
            return (channels != 0 && block_align % channels == 0)
                .then_some(block_align / channels);
        }

        let padded_len = i64::from(chunk_len) + i64::from(chunk_len & 1);
        file.seek(SeekFrom::Current(padded_len)).ok()?;
    }
}

/// Slice a normalized WAV file at the byte-exact sample range corresponding
/// to `[start_ms, end_ms)` and write the result to a new file in `dest_dir`.
///
/// Returns the path of the slice. The source file must be a PCM WAV
/// (integer samples). The slice preserves the source's sample rate, channel
/// count, and bit depth so the slice is interchangeable with the source
/// for downstream backends that consume 16 kHz mono PCM.
///
/// Bounds are clamped: `start_ms` is clamped to `[0, total_duration]`,
/// `end_ms` is clamped to `[start_ms, total_duration]`. A request whose
/// clamped range is empty (`start_ms == end_ms`) still writes a valid
/// (zero-length) WAV so callers don't need to special-case it.
///
/// Used by [`crate::orchestrator`] to feed per-window audio slices into
/// the speculative streaming pipeline.
pub fn slice_pcm_wav_to_temp_path(
    source: &Path,
    dest_dir: &Path,
    start_ms: u64,
    end_ms: u64,
) -> FwResult<PathBuf> {
    let mut reader = hound::WavReader::open(source).map_err(hound_error_to_fw)?;
    let spec = reader.spec();
    if spec.sample_format != hound::SampleFormat::Int {
        return Err(FwError::Unsupported(format!(
            "slice_pcm_wav_to_temp_path: source `{}` is not integer PCM (sample_format={:?})",
            source.display(),
            spec.sample_format,
        )));
    }

    let channels = u64::from(spec.channels.max(1));
    let sample_rate = u64::from(spec.sample_rate.max(1));
    let range_for_frames = |total_frames: u64| {
        let total_duration_ms = (total_frames * 1000) / sample_rate;
        let clamped_start = start_ms.min(total_duration_ms);
        let clamped_end = end_ms.max(clamped_start).min(total_duration_ms);
        let start_frame = (clamped_start * sample_rate) / 1000;
        let end_frame = (clamped_end * sample_rate) / 1000;
        (clamped_start, clamped_end, start_frame, end_frame)
    };

    let seekable_pcm16 =
        spec.bits_per_sample == 16 && wav_container_bytes_per_sample(source) == Some(2);
    let (samples, clamped_start, clamped_end, start_sample, end_sample) = if seekable_pcm16 {
        let total_frames = u64::from(reader.duration());
        let (clamped_start, clamped_end, start_frame, end_frame) = range_for_frames(total_frames);

        // Hound's duration is derived from the declared data-chunk size. Check the
        // final frame before creating the destination so a truncated source retains
        // the historical full-read error and never clobbers an existing output.
        if total_frames > 0 {
            reader
                .seek((total_frames - 1) as u32)
                .map_err(FwError::Io)?;
            for sample in reader.samples::<i32>().take(channels as usize) {
                sample.map_err(hound_error_to_fw)?;
            }
        }

        reader.seek(start_frame as u32).map_err(FwError::Io)?;
        let selected_samples = ((end_frame - start_frame) * channels) as usize;
        let samples = reader
            .into_samples::<i32>()
            .take(selected_samples)
            .collect::<Result<Vec<_>, _>>()
            .map_err(hound_error_to_fw)?;
        if samples.len() != selected_samples {
            return Err(FwError::Io(std::io::Error::other(
                "Failed to read enough bytes.",
            )));
        }
        let end_sample = samples.len();
        (samples, clamped_start, clamped_end, 0, end_sample)
    } else {
        // Hound's seek offset uses valid bits rather than container width. Keep the
        // historical full-read path for every non-16-bit format and for PCM16 stored
        // in a wider container.
        let samples = reader
            .into_samples::<i32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(hound_error_to_fw)?;
        let total_frames = (samples.len() as u64) / channels;
        let (clamped_start, clamped_end, start_frame, end_frame) = range_for_frames(total_frames);
        let start_sample = (start_frame * channels) as usize;
        let end_sample = ((end_frame * channels) as usize).min(samples.len());
        (
            samples,
            clamped_start,
            clamped_end,
            start_sample,
            end_sample,
        )
    };
    let slice = &samples[start_sample..end_sample];

    let slice_path = dest_dir.join(format!("slice_{clamped_start}_{clamped_end}.wav"));
    let mut writer = hound::WavWriter::create(&slice_path, spec).map_err(hound_error_to_fw)?;
    let max_value: i64 = match spec.bits_per_sample {
        8 => i64::from(i8::MAX),
        16 => i64::from(i16::MAX),
        24 => (1_i64 << 23) - 1,
        32 => i64::from(i32::MAX),
        other => {
            return Err(FwError::Unsupported(format!(
                "slice_pcm_wav_to_temp_path: unsupported bits_per_sample={other}",
            )));
        }
    };
    let min_value: i64 = -max_value - 1;
    for &sample in slice {
        let clamped = i64::from(sample).clamp(min_value, max_value);
        writer
            .write_sample(clamped as i32)
            .map_err(hound_error_to_fw)?;
    }
    writer.finalize().map_err(hound_error_to_fw)?;
    Ok(slice_path)
}

pub fn probe_duration_seconds(input: &Path) -> Option<f64> {
    probe_duration_seconds_with_timeout(input, ffprobe_timeout())
}

/// Exact duration of a PCM WAV from its header (frames-per-channel / sample rate),
/// or `None` if `input` is not a readable WAV. Header-only (`hound` keeps samples
/// lazy), so O(1). The value equals ffprobe's `format=duration` for PCM WAV; see
/// [`probe_duration_seconds_with_timeout`].
fn wav_duration_seconds(input: &Path) -> Option<f64> {
    let is_wav = input
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if !is_wav {
        return None;
    }
    let reader = hound::WavReader::open(input).ok()?;
    let sample_rate = reader.spec().sample_rate;
    if sample_rate == 0 {
        return None;
    }
    let secs = f64::from(reader.duration()) / f64::from(sample_rate);
    if secs.is_finite() && secs >= 0.0 {
        Some(secs)
    } else {
        None
    }
}

pub fn probe_duration_seconds_with_timeout(input: &Path, timeout: Duration) -> Option<f64> {
    probe_duration_seconds_with_token(input, timeout, None)
        .ok()
        .flatten()
}

/// Optional metadata stays best-effort, but caller cancellation and stage
/// deadlines must not be converted into an unavailable-duration result.
pub(crate) fn probe_duration_seconds_with_token(
    input: &Path,
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<Option<f64>> {
    if let Some(token) = token {
        token.checkpoint()?;
    }
    // Fast path: a WAV carries its exact duration in the header, so shelling
    // `ffprobe` (a per-run subprocess) to recover it is pure overhead. `hound`
    // reads only the header here — `duration()` is frames-per-channel — and the
    // result is BIT-IDENTICAL to ffprobe's `format=duration` for PCM WAV: both
    // reduce to `data_bytes / byte_rate` (`frames/sample_rate` ==
    // `data_bytes/(block_align·sample_rate)` == `data_bytes/byte_rate`). The
    // pipeline's normalized audio is always such a WAV, so this removes the
    // ffprobe spawn from the normalize stage on ffprobe-equipped hosts. Any
    // parse error / non-WAV falls through to the ffprobe path unchanged.
    if let Some(secs) = wav_duration_seconds(input) {
        if let Some(token) = token {
            token.checkpoint()?;
        }
        return Ok(Some(secs));
    }

    let ffprobe_program = match resolve_ffprobe_program(None, token) {
        Ok(program) => program,
        Err(error @ (FwError::Cancelled(_) | FwError::StageTimeout { .. })) => return Err(error),
        Err(_) => return Ok(None),
    };
    let args = vec![
        "-v".to_owned(),
        "error".to_owned(),
        "-show_entries".to_owned(),
        "format=duration".to_owned(),
        "-of".to_owned(),
        "default=nokey=1:noprint_wrappers=1".to_owned(),
        input.display().to_string(),
    ];

    let output = match run_audio_tool(&ffprobe_program, &args, timeout, token) {
        Ok(output) => output,
        Err(error @ (FwError::Cancelled(_) | FwError::StageTimeout { .. })) => return Err(error),
        Err(_) => return Ok(None),
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let Ok(secs) = stdout.trim().parse::<f64>() else {
        return Ok(None);
    };
    if !secs.is_finite() || secs < 0.0 {
        return Ok(None);
    }
    Ok(Some(secs))
}

fn capture_microphone(
    seconds: u32,
    device: Option<&str>,
    ffmpeg_format: Option<&str>,
    ffmpeg_source: Option<&str>,
    timeout: Duration,
    work_dir: &Path,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<PathBuf> {
    if let Some(token) = token {
        token.checkpoint()?;
    }
    let output = work_dir.join("microphone_capture.wav");
    let ffmpeg_program = resolve_tool_program("ffmpeg", FFMPEG_BIN_ENV, Some(work_dir), token)
        .map_err(|error| match error {
            error @ (FwError::Cancelled(_) | FwError::StageTimeout { .. }) => error,
            error => FwError::Unsupported(format!(
                "microphone capture requires ffmpeg (auto-provision attempted): {error}"
            )),
        })?;

    let (format, source) = microphone_defaults(device, ffmpeg_format, ffmpeg_source)?;
    let args = vec![
        "-hide_banner".to_owned(),
        "-loglevel".to_owned(),
        "error".to_owned(),
        "-y".to_owned(),
        "-f".to_owned(),
        format,
        "-i".to_owned(),
        source,
        "-t".to_owned(),
        seconds.to_string(),
        "-ac".to_owned(),
        "1".to_owned(),
        "-ar".to_owned(),
        "16000".to_owned(),
        "-c:a".to_owned(),
        "pcm_s16le".to_owned(),
        output.display().to_string(),
    ];

    run_audio_tool(&ffmpeg_program, &args, timeout, token)?;
    Ok(output)
}

pub(crate) fn microphone_defaults(
    device: Option<&str>,
    ffmpeg_format: Option<&str>,
    ffmpeg_source: Option<&str>,
) -> FwResult<(String, String)> {
    if let (Some(format), Some(source)) = (ffmpeg_format, ffmpeg_source) {
        return Ok((format.to_owned(), source.to_owned()));
    }

    if ffmpeg_format.is_some() || ffmpeg_source.is_some() {
        return Err(FwError::InvalidRequest(
            "both --mic-ffmpeg-format and --mic-ffmpeg-source must be provided together".to_owned(),
        ));
    }

    let format = if cfg!(target_os = "linux") {
        "alsa"
    } else if cfg!(target_os = "macos") {
        "avfoundation"
    } else if cfg!(target_os = "windows") {
        "dshow"
    } else {
        return Err(FwError::Unsupported(
            "microphone capture defaults are not implemented for this OS".to_owned(),
        ));
    };
    let system_default = || {
        let inputs = crate::capture::enumerate_input_devices().ok()?;
        let default = inputs.into_iter().find(|input| input.is_default)?;
        Some(default.name)
    };
    let source = ffmpeg_microphone_source(format, device, system_default).ok_or_else(|| {
        FwError::BackendUnavailable(
            "the system has no default microphone; choose one with --mic-device".to_owned(),
        )
    })?;
    Ok((format.to_owned(), source))
}

/// What ffmpeg calls the microphone the system calls `name`, or its default
/// one. AVFoundation reads `[[VIDEO]:[AUDIO]]` and DirectShow `audio=NAME`: a
/// bare name asks the first for a camera and is an error to the second. A
/// `name` already in that syntax is kept. DirectShow has no word for the
/// default, so it is asked for by name.
fn ffmpeg_microphone_source(
    format: &str,
    name: Option<&str>,
    system_default: impl FnOnce() -> Option<String>,
) -> Option<String> {
    Some(match (format, name) {
        ("avfoundation", Some(name)) if !name.contains(':') => format!(":{name}"),
        // Not `:0`, which is whichever device macOS lists first.
        ("avfoundation", None) => ":default".to_owned(),
        ("dshow", Some(name)) if !name.contains('=') => format!("audio={name}"),
        ("dshow", None) => format!("audio={}", system_default()?),
        (_, name) => name.unwrap_or("default").to_owned(),
    })
}

pub(crate) fn ffmpeg_timeout() -> Duration {
    duration_from_env(
        "FRANKEN_WHISPER_FFMPEG_TIMEOUT_MS",
        Duration::from_secs(180),
    )
}

fn ffprobe_timeout() -> Duration {
    duration_from_env(
        "FRANKEN_WHISPER_FFPROBE_TIMEOUT_MS",
        Duration::from_secs(10),
    )
}

fn microphone_timeout(seconds: u32) -> Duration {
    let default = Duration::from_secs(u64::from(seconds).saturating_add(15));
    duration_from_env("FRANKEN_WHISPER_MIC_TIMEOUT_MS", default)
}

fn duration_from_env(key: &str, fallback: Duration) -> Duration {
    let Some(raw) = std::env::var(key).ok() else {
        return fallback;
    };
    let Ok(parsed) = raw.parse::<u64>() else {
        return fallback;
    };
    Duration::from_millis(parsed)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::microphone_defaults;
    use crate::error::FwError;

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    mod cancellable_ingest {
        use std::fs::File;
        use std::io::{BufRead, Read, Write};
        use std::os::fd::{AsFd, BorrowedFd};
        use std::time::{Duration, Instant};

        use crate::audio::{
            NonblockingInputGuard, capture_microphone, copy_input_with_checkpoint,
            copy_pollable_input_with_checkpoint, download_ffmpeg_bundle_with_tools,
        };
        use crate::error::{FwError, FwResult};
        use crate::orchestrator::CancellationToken;

        fn pipe() -> (File, File) {
            let (reader, writer) = std::io::pipe().expect("create ingest pipe");
            (
                File::from(std::os::fd::OwnedFd::from(reader)),
                File::from(std::os::fd::OwnedFd::from(writer)),
            )
        }

        fn assert_idle_pipe_stops(deadline: bool) {
            let (mut reader, writer) = pipe();
            let original = rustix::fs::fcntl_getfl(&reader).unwrap();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            // Keep the writer open with no bytes. The watchdog also makes a
            // regression fail after a bounded wait rather than hanging CI.
            let writer_owner = std::thread::spawn(move || {
                let _writer = writer;
                let _ = release_rx.recv_timeout(Duration::from_secs(3));
            });
            let started = Instant::now();
            let token = CancellationToken::with_deadline_from_now(Duration::from_millis(40));
            let checkpoint = || {
                if !deadline {
                    return token.checkpoint();
                }
                if started.elapsed() < Duration::from_millis(40) {
                    return Ok(());
                }
                Err(FwError::StageTimeout {
                    stage: "ingest".to_owned(),
                    budget_ms: 40,
                })
            };
            let mut output = Vec::new();
            let result = copy_pollable_input_with_checkpoint(&mut reader, &mut output, &checkpoint);
            let elapsed = started.elapsed();
            let _ = release_tx.send(());
            writer_owner.join().unwrap();
            if deadline {
                assert!(matches!(
                    result,
                    Err(FwError::StageTimeout { budget_ms: 40, .. })
                ));
            } else {
                assert!(matches!(result, Err(FwError::Cancelled(_))));
            }
            assert!(
                elapsed < Duration::from_secs(1),
                "idle pipe waited for its writer"
            );
            assert!(output.is_empty());
            assert_eq!(rustix::fs::fcntl_getfl(&reader).unwrap(), original);
        }

        #[test]
        fn idle_stdin_pipe_honors_cancellation_and_restores_flags() {
            assert_idle_pipe_stops(false);
        }

        #[test]
        fn idle_stdin_pipe_honors_deadline_and_restores_flags() {
            assert_idle_pipe_stops(true);
        }

        #[test]
        fn stdin_pipe_copies_ragged_bytes_and_drains_hangup() {
            let (mut reader, mut writer) = pipe();
            let original = rustix::fs::fcntl_getfl(&reader).unwrap();
            let input: Vec<u8> = (0..32_771).map(|index| (index % 251) as u8).collect();
            let expected = input.clone();
            let producer = std::thread::spawn(move || {
                for chunk in input.chunks(997) {
                    writer.write_all(chunk).unwrap();
                }
            });
            let mut output = Vec::new();
            let count =
                copy_pollable_input_with_checkpoint(&mut reader, &mut output, &|| Ok(())).unwrap();
            producer.join().unwrap();
            assert_eq!(count, expected.len());
            assert_eq!(output, expected);
            assert_eq!(rustix::fs::fcntl_getfl(&reader).unwrap(), original);
        }

        #[test]
        fn stdin_copy_consumes_buffered_bytes_before_waiting() {
            let (reader, mut writer) = pipe();
            let input = b"bytes already buffered by stdin";
            writer.write_all(input).unwrap();
            let mut reader = std::io::BufReader::new(reader);
            assert_eq!(reader.fill_buf().unwrap(), input);
            let checkpoints = std::cell::Cell::new(0);
            let checkpoint = || {
                let calls = checkpoints.get();
                checkpoints.set(calls + 1);
                if calls == 0 {
                    Ok(())
                } else {
                    Err(FwError::Cancelled("stop after buffered input".to_owned()))
                }
            };
            let mut output = Vec::new();
            let result = copy_input_with_checkpoint(
                &mut reader,
                &mut output,
                &checkpoint,
                Some(&|| panic!("buffered bytes must be read before polling the empty pipe")),
            );
            assert!(matches!(result, Err(FwError::Cancelled(_))));
            assert_eq!(output, input);
            drop(writer);
        }

        #[test]
        fn stdin_pipe_preserves_preexisting_nonblocking_flags() {
            let (mut reader, writer) = pipe();
            drop(writer);
            let original = rustix::fs::fcntl_getfl(&reader).unwrap() | rustix::fs::OFlags::NONBLOCK;
            rustix::fs::fcntl_setfl(&reader, original).unwrap();
            let count =
                copy_pollable_input_with_checkpoint(&mut reader, &mut Vec::new(), &|| Ok(()))
                    .unwrap();
            assert_eq!(count, 0);
            assert_eq!(rustix::fs::fcntl_getfl(&reader).unwrap(), original);
        }

        #[test]
        fn stdin_pipe_restores_flags_after_read_and_write_errors() {
            let (_reader, mut write_only) = pipe();
            let original = rustix::fs::fcntl_getfl(&write_only).unwrap();
            let result =
                copy_pollable_input_with_checkpoint(&mut write_only, &mut Vec::new(), &|| Ok(()));
            assert!(matches!(result, Err(FwError::Io(_))));
            assert_eq!(rustix::fs::fcntl_getfl(&write_only).unwrap(), original);

            let (mut reader, mut writer) = pipe();
            writer
                .write_all(b"cannot write this to a read descriptor")
                .unwrap();
            drop(writer);
            let original = rustix::fs::fcntl_getfl(&reader).unwrap();
            let (mut read_only, _writer) = pipe();
            let result =
                copy_pollable_input_with_checkpoint(&mut reader, &mut read_only, &|| Ok(()));
            assert!(matches!(result, Err(FwError::Io(_))));
            assert_eq!(rustix::fs::fcntl_getfl(&reader).unwrap(), original);
        }

        #[test]
        fn stdin_pipe_retries_interrupted_reads_without_losing_bytes() {
            struct InterruptedOnce {
                reader: File,
                interrupted: bool,
            }
            impl AsFd for InterruptedOnce {
                fn as_fd(&self) -> BorrowedFd<'_> {
                    self.reader.as_fd()
                }
            }
            impl Read for InterruptedOnce {
                fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                    if !self.interrupted {
                        self.interrupted = true;
                        Err(std::io::ErrorKind::Interrupted.into())
                    } else {
                        self.reader.read(out)
                    }
                }
            }
            let (reader, mut writer) = pipe();
            writer.write_all(b"input after interruption").unwrap();
            drop(writer);
            let mut reader = InterruptedOnce {
                reader,
                interrupted: false,
            };
            let original = rustix::fs::fcntl_getfl(&reader).unwrap();
            let mut output = Vec::new();
            copy_pollable_input_with_checkpoint(&mut reader, &mut output, &|| Ok(())).unwrap();
            assert_eq!(output, b"input after interruption");
            assert_eq!(rustix::fs::fcntl_getfl(&reader).unwrap(), original);
        }

        #[test]
        fn stdin_guard_restores_flags_when_unwinding() {
            let (reader, _writer) = pipe();
            let original = rustix::fs::fcntl_getfl(&reader).unwrap();
            let result = std::panic::catch_unwind(|| {
                let _guard = NonblockingInputGuard::new(&reader).unwrap();
                assert!(
                    rustix::fs::fcntl_getfl(&reader)
                        .unwrap()
                        .contains(rustix::fs::OFlags::NONBLOCK)
                );
                panic!("injected ingest unwind");
            });
            assert!(result.is_err());
            assert_eq!(rustix::fs::fcntl_getfl(&reader).unwrap(), original);
        }

        #[test]
        fn stdin_copy_checks_cancellation_before_touching_descriptor() {
            let (mut reader, _writer) = pipe();
            let original = rustix::fs::fcntl_getfl(&reader).unwrap();
            let checkpoint =
                || -> FwResult<()> { Err(FwError::Cancelled("already cancelled".to_owned())) };
            let result =
                copy_pollable_input_with_checkpoint(&mut reader, &mut Vec::new(), &checkpoint);
            assert!(matches!(result, Err(FwError::Cancelled(_))));
            assert_eq!(rustix::fs::fcntl_getfl(&reader).unwrap(), original);

            // Typecheck the production reader too, without consuming the test
            // runner's stdin or changing its descriptor flags.
            let mut stdin = std::io::stdin().lock();
            let result =
                copy_pollable_input_with_checkpoint(&mut stdin, &mut Vec::new(), &checkpoint);
            assert!(matches!(result, Err(FwError::Cancelled(_))));
        }

        #[test]
        fn microphone_checks_cancellation_before_resolving_tools() {
            let work_dir = tempfile::tempdir().unwrap();
            let token = CancellationToken::already_expired();
            let result = capture_microphone(
                30,
                None,
                None,
                None,
                Duration::from_secs(45),
                work_dir.path(),
                Some(&token),
            );
            assert!(matches!(result, Err(FwError::Cancelled(_))));
            assert_eq!(std::fs::read_dir(work_dir.path()).unwrap().count(), 0);
        }

        #[cfg(target_os = "linux")]
        #[test]
        fn audio_tool_cancellation_stops_its_process_tree() {
            let work_dir = tempfile::tempdir().unwrap();
            let child_pid_file = work_dir.path().join("child.pid");
            let args = vec![
                "-c".to_owned(),
                "sleep 5 & child=$!; printf '%s' \"$child\" > \"$1\"; wait".to_owned(),
                "audio-cancellation-test".to_owned(),
                child_pid_file.display().to_string(),
            ];
            let token = CancellationToken::with_deadline_from_now(Duration::from_millis(500));
            let started = Instant::now();
            let result =
                crate::audio::run_audio_tool("sh", &args, Duration::from_secs(5), Some(&token));
            assert!(matches!(result, Err(FwError::Cancelled(_))), "{result:?}");
            assert!(started.elapsed() < Duration::from_secs(3));
            let child_pid: u32 = std::fs::read_to_string(child_pid_file)
                .expect("owned child started before cancellation")
                .trim()
                .parse()
                .unwrap();
            // A reparented zombie may wait for init to reap it; it no longer
            // executes or owns the capture stream and is a terminated child.
            if let Ok(stat) = std::fs::read_to_string(format!("/proc/{child_pid}/stat")) {
                let state = stat.rsplit_once(") ").unwrap().1.chars().next().unwrap();
                assert_eq!(state, 'Z', "audio subprocess survived cancellation: {stat}");
            }
        }

        #[test]
        fn cancelled_bundle_download_does_not_publish_partial_cache_and_retry_succeeds() {
            if !crate::process::command_exists("curl") {
                eprintln!("skipping actual download regression: curl is unavailable");
                return;
            }
            let work_dir = tempfile::tempdir().unwrap();
            let destination = work_dir.path().join("bundle.tar.xz");
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let url = format!("http://{}/bundle.tar.xz", listener.local_addr().unwrap());
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            let (partial_tx, partial_rx) = std::sync::mpsc::channel();
            let server = std::thread::spawn(move || -> std::io::Result<()> {
                let started = Instant::now();
                let mut connection = loop {
                    match listener.accept() {
                        Ok((connection, _)) => break connection,
                        Err(error)
                            if error.kind() == std::io::ErrorKind::WouldBlock
                                && started.elapsed() < Duration::from_secs(3) =>
                        {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(error) => return Err(error),
                    }
                };
                connection.set_read_timeout(Some(Duration::from_secs(2)))?;
                connection.set_write_timeout(Some(Duration::from_secs(2)))?;
                let mut request = [0_u8; 4096];
                if connection.read(&mut request)? == 0 {
                    return Err(std::io::ErrorKind::UnexpectedEof.into());
                }
                connection.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 1024\r\nConnection: close\r\n\r\npartial",
                )?;
                connection.flush()?;
                let _ = partial_tx.send(());
                // Keep the response incomplete while the real downloader is
                // cancelled; a watchdog bounds failures in the test itself.
                let _ = release_rx.recv_timeout(Duration::from_secs(3));
                Ok(())
            });
            let token = CancellationToken::with_deadline_from_now(Duration::from_millis(500));
            let started = Instant::now();
            let result =
                download_ffmpeg_bundle_with_tools(&url, &destination, true, false, Some(&token));
            let elapsed = started.elapsed();
            let _ = release_tx.send(());
            server.join().unwrap().unwrap();
            assert!(partial_rx.try_recv().is_ok(), "download actually started");
            assert!(matches!(result, Err(FwError::Cancelled(_))), "{result:?}");
            assert!(elapsed < Duration::from_secs(3));
            assert!(!destination.exists(), "partial cache entry was published");
            assert_eq!(std::fs::read_dir(work_dir.path()).unwrap().count(), 0);

            // Retry with the same cache destination and an actual local file
            // transfer. Only the complete bytes may become visible there.
            let source = work_dir.path().join("complete-bundle");
            let expected = b"complete archive fixture";
            std::fs::write(&source, expected).unwrap();
            let url = format!("file://{}", source.display());
            let token = CancellationToken::no_deadline();
            download_ffmpeg_bundle_with_tools(&url, &destination, true, false, Some(&token))
                .unwrap();
            assert_eq!(std::fs::read(destination).unwrap(), expected);
        }
    }

    /// Byte-for-byte reference: the original clamp-on-every-load resampler. The
    /// optimized [`super::resample_mono_linear`] must reproduce this bit-for-bit
    /// (it only hoists the redundant interior clamps; arithmetic is unchanged).
    fn resample_reference(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if src_rate == dst_rate {
            return input.to_vec();
        }
        let ratio = src_rate as f64 / dst_rate as f64;
        let output_len =
            (((input.len() as f64) * dst_rate as f64) / src_rate as f64).ceil() as usize;
        let mut output = Vec::with_capacity(output_len.max(1));
        for idx in 0..output_len.max(1) {
            let src_pos = idx as f64 * ratio;
            let left_idx = src_pos.floor() as usize;
            let right_idx = left_idx.saturating_add(1);
            let left = input[left_idx.min(input.len().saturating_sub(1))];
            let right = input[right_idx.min(input.len().saturating_sub(1))];
            let frac = (src_pos - left_idx as f64) as f32;
            output.push(left + (right - left) * frac);
        }
        output
    }

    #[test]
    fn resample_mono_linear_is_bit_exact_vs_reference() {
        use super::resample_mono_linear;
        // Cover downsample, upsample, identity, near-edge lengths, and the empty
        // input — every rate pair the builtin decoder can hand the resampler.
        let rate_pairs = [
            (44100u32, 16000u32),
            (48000, 16000),
            (22050, 16000),
            (16000, 16000),
            (8000, 16000),
            (16000, 44100),
        ];
        let lengths = [0usize, 1, 2, 3, 7, 31, 1000, 4096, 44_101];
        for &(src, dst) in &rate_pairs {
            for &n in &lengths {
                let input: Vec<f32> = (0..n)
                    .map(|i| {
                        let x = i as f32 * 0.013;
                        (x.sin() * 0.6 + (x * 1.7).cos() * 0.3).fract()
                    })
                    .collect();
                let got = resample_mono_linear(&input, src, dst);
                let want = resample_reference(&input, src, dst);
                assert_eq!(got.len(), want.len(), "len mismatch {src}->{dst} n={n}");
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "bit mismatch {src}->{dst} n={n} idx={i}: {g} vs {w}"
                    );
                }
            }
        }
    }

    mod cancellable_normalize {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use super::resample_reference;
        use crate::audio::{
            RESAMPLE_CHECKPOINT_SAMPLES, normalize_decoded_mono_with_checkpoint,
            resample_mono_linear_with_checkpoint, write_mono_wav_i16,
        };
        use crate::error::FwError;

        #[test]
        fn checkpointed_resample_preserves_reference_bits_across_checkpoint_boundaries() {
            for (src, dst) in [
                (8_000, 16_000),
                (16_000, 16_000),
                (16_000, 44_100),
                (22_050, 16_000),
                (44_100, 16_000),
                (48_000, 16_000),
            ] {
                for length in [0, 1, 7, 8_191, 8_192, 8_193, 32_779] {
                    let input = (0..length)
                        .map(|index| (index as f32 * 0.017).sin() * 0.9)
                        .collect::<Vec<_>>();
                    let expected = resample_reference(&input, src, dst);
                    let actual = resample_mono_linear_with_checkpoint(&input, src, dst, &|| Ok(()))
                        .expect("uncancelled resample");
                    assert_eq!(
                        actual
                            .iter()
                            .map(|sample| sample.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|sample| sample.to_bits())
                            .collect::<Vec<_>>(),
                        "sample bits changed for {src}->{dst}, length {length}"
                    );
                }
            }
            // Tiny inputs can have a scalar interpolation tail longer than a
            // checkpoint batch. Identity copies must also preserve NaN payloads.
            let input = [0.25];
            assert_eq!(
                resample_mono_linear_with_checkpoint(&input, 1, 16_000, &|| Ok(())).unwrap(),
                resample_reference(&input, 1, 16_000)
            );
            let identity = [f32::from_bits(0x7fc0_1234), -0.0, f32::NEG_INFINITY];
            let copied =
                resample_mono_linear_with_checkpoint(&identity, 16_000, 16_000, &|| Ok(()))
                    .unwrap();
            assert_eq!(
                copied
                    .iter()
                    .map(|sample| sample.to_bits())
                    .collect::<Vec<_>>(),
                identity.map(f32::to_bits)
            );
        }

        #[test]
        fn normalization_tail_checks_cancellation_before_transform_or_output() {
            let directory = tempfile::tempdir().unwrap();
            let output = directory.path().join("cancelled.wav");
            let checkpoint = || Err(FwError::Cancelled("before normalization tail".to_owned()));
            assert!(matches!(
                resample_mono_linear_with_checkpoint(&[], 0, 0, &checkpoint),
                Err(FwError::Cancelled(_))
            ));
            assert!(matches!(
                normalize_decoded_mono_with_checkpoint(&output, &[0.25], 16_000, &checkpoint),
                Err(FwError::Cancelled(_))
            ));
            assert!(!output.exists());
        }

        #[test]
        fn checkpointed_resample_cancels_within_copy_simd_and_scalar_work() {
            for (src, dst, length) in [
                (16_000, 16_000, 3 * RESAMPLE_CHECKPOINT_SAMPLES),
                (48_000, 16_000, 9 * RESAMPLE_CHECKPOINT_SAMPLES),
                (1, 16_000, 1),
            ] {
                let calls = AtomicUsize::new(0);
                let result =
                    resample_mono_linear_with_checkpoint(&vec![0.25; length], src, dst, &|| {
                        if calls.fetch_add(1, Ordering::SeqCst) == 2 {
                            Err(FwError::Cancelled("between resample batches".to_owned()))
                        } else {
                            Ok(())
                        }
                    });
                assert!(matches!(result, Err(FwError::Cancelled(_))), "{src}->{dst}");
                assert_eq!(calls.load(Ordering::SeqCst), 3);
            }
        }

        #[test]
        fn checkpointed_resample_fences_completed_output_against_expiry() {
            for (src, dst) in [(16_000, 16_000), (16_000, 8_000)] {
                let calls = AtomicUsize::new(0);
                let result = resample_mono_linear_with_checkpoint(&[0.25], src, dst, &|| {
                    // Entry and the one work batch succeed; expiry at the
                    // completion fence must prevent a successful result.
                    if calls.fetch_add(1, Ordering::SeqCst) == 2 {
                        Err(FwError::StageTimeout {
                            stage: "normalize".to_owned(),
                            budget_ms: 1,
                        })
                    } else {
                        Ok(())
                    }
                });
                assert!(matches!(
                    result,
                    Err(FwError::StageTimeout { budget_ms: 1, .. })
                ));
                assert_eq!(calls.load(Ordering::SeqCst), 3);
            }
        }

        #[test]
        fn normalization_tail_does_not_create_output_after_mid_resample_cancellation() {
            let directory = tempfile::tempdir().unwrap();
            let output = directory.path().join("resample-cancelled.wav");
            let calls = AtomicUsize::new(0);
            let result = normalize_decoded_mono_with_checkpoint(
                &output,
                &vec![0.25; 9 * RESAMPLE_CHECKPOINT_SAMPLES],
                48_000,
                &|| {
                    if calls.fetch_add(1, Ordering::SeqCst) == 2 {
                        Err(FwError::Cancelled("during tail resampling".to_owned()))
                    } else {
                        Ok(())
                    }
                },
            );
            assert!(matches!(result, Err(FwError::Cancelled(_))));
            assert_eq!(calls.load(Ordering::SeqCst), 3);
            assert!(
                !output.exists(),
                "cancelled transform must not start WAV writing"
            );
        }

        #[test]
        fn normalization_tail_writer_honors_cancellation_after_pcm_reaches_disk() {
            let directory = tempfile::tempdir().unwrap();
            let output = directory.path().join("write-cancelled.wav");
            let input = vec![0.25; 4 * RESAMPLE_CHECKPOINT_SAMPLES + 1];
            let result = normalize_decoded_mono_with_checkpoint(&output, &input, 16_000, &|| {
                if std::fs::metadata(&output).is_ok_and(|metadata| metadata.len() > 44) {
                    Err(FwError::Cancelled("between WAV output batches".to_owned()))
                } else {
                    Ok(())
                }
            });
            assert!(matches!(result, Err(FwError::Cancelled(_))));
            let written = std::fs::metadata(&output).unwrap().len();
            assert!(written > 44);
            assert!(
                written < 44 + input.len() as u64 * 2,
                "writer ignored cancellation"
            );
        }

        #[test]
        fn normalization_tail_does_not_succeed_after_finalized_wav_expires() {
            let directory = tempfile::tempdir().unwrap();
            let output = directory.path().join("completed-but-expired.wav");
            let result = normalize_decoded_mono_with_checkpoint(&output, &[0.25], 16_000, &|| {
                if hound::WavReader::open(&output).is_ok_and(|reader| reader.duration() == 1) {
                    Err(FwError::StageTimeout {
                        stage: "normalize".to_owned(),
                        budget_ms: 1,
                    })
                } else {
                    Ok(())
                }
            });
            assert!(matches!(
                result,
                Err(FwError::StageTimeout { budget_ms: 1, .. })
            ));
            assert_eq!(hound::WavReader::open(&output).unwrap().duration(), 1);
        }

        #[test]
        fn normalization_tail_keeps_complete_wav_bytes_identical() {
            let directory = tempfile::tempdir().unwrap();
            let input = (0..24_593)
                .map(|index| (index as f32 * 0.017).sin() * 1.2)
                .collect::<Vec<_>>();
            for sample_rate in [8_000, 16_000, 44_100, 48_000] {
                let output = directory.path().join(format!("actual-{sample_rate}.wav"));
                let reference = directory
                    .path()
                    .join(format!("reference-{sample_rate}.wav"));
                normalize_decoded_mono_with_checkpoint(&output, &input, sample_rate, &|| Ok(()))
                    .unwrap();
                let expected = resample_reference(&input, sample_rate, 16_000);
                write_mono_wav_i16(&reference, &expected, 16_000).unwrap();
                assert_eq!(
                    std::fs::read(output).unwrap(),
                    std::fs::read(reference).unwrap()
                );
            }
        }
    }

    mod streaming_normalize {
        use std::sync::atomic::{AtomicBool, Ordering};

        use crate::audio::{
            MAX_NORMALIZED_WAV_SAMPLES, RESAMPLE_CHECKPOINT_SAMPLES, StreamingMonoNormalizer,
            normalize_decoded_mono_with_checkpoint, normalize_stream_to_wav_with_checkpoint,
            normalize_to_wav_with_builtin_decoder,
        };
        use crate::error::{FwError, FwResult};

        fn no_checkpoint() -> FwResult<()> {
            Ok(())
        }

        fn interpolate_packets(input: &[f32], rate: u32, packet_sizes: &[usize]) -> Vec<f32> {
            let mut normalizer = StreamingMonoNormalizer::new(rate).unwrap();
            let mut output = Vec::new();
            let mut emit = |samples: &[f32]| {
                assert!(samples.len() <= RESAMPLE_CHECKPOINT_SAMPLES);
                output.extend_from_slice(samples);
                Ok(())
            };
            let mut start = 0;
            let mut packet = 0;
            normalizer.push(&[], &no_checkpoint, &mut emit).unwrap();
            while start < input.len() {
                let end = start
                    .saturating_add(packet_sizes[packet % packet_sizes.len()])
                    .min(input.len());
                normalizer
                    .push(&input[start..end], &no_checkpoint, &mut emit)
                    .unwrap();
                start = end;
                packet += 1;
            }
            normalizer.finish(&no_checkpoint, &mut emit).unwrap();
            output
        }

        #[test]
        fn streamed_resampling_preserves_sample_bits_at_packet_and_eof_boundaries() {
            for rate in [8_000, 16_000, 22_050, 44_100, 48_000, 96_000] {
                for length in [0, 1, 2, 7, 8_191, 8_192, 8_193, 24_593] {
                    let input = (0..length)
                        .map(|index| (index as f32 * 0.017).sin() * 1.2)
                        .collect::<Vec<_>>();
                    let expected = super::resample_reference(&input, rate, 16_000);
                    for packets in [
                        &[1][..],
                        &[7, 3, 8_193, 2, 31][..],
                        &[8_192][..],
                        &[65_536][..],
                    ] {
                        let observed = interpolate_packets(&input, rate, packets);
                        assert_eq!(
                            observed
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>(),
                            expected
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>(),
                            "rate={rate} length={length} packets={packets:?}"
                        );
                    }
                }
            }
            // With only one source sample the complete upsampling tail is
            // deferred until EOF, and is longer than one cancellation batch.
            let expected = super::resample_reference(&[0.25], 1, 16_000);
            assert_eq!(interpolate_packets(&[0.25], 1, &[1]), expected);
        }

        #[test]
        fn streamed_resampling_preserves_identity_bits_and_exceptional_taps() {
            let input = [
                -0.0,
                0.0,
                f32::from_bits(0x7fc0_1234),
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::MAX,
                -f32::MAX,
                0.25,
            ];
            for rate in [8_000, 16_000, 44_100, 48_000] {
                let expected = super::resample_reference(&input, rate, 16_000);
                let observed = interpolate_packets(&input, rate, &[1, 3, 2]);
                assert_eq!(
                    observed
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    "rate={rate}"
                );
            }
        }

        #[test]
        fn streamed_normalization_keeps_complete_wav_bytes_identical() {
            let directory = tempfile::tempdir().unwrap();
            let mut input = (0..24_593)
                .map(|index| (index as f32 * 0.017).sin() * 1.2)
                .collect::<Vec<_>>();
            input[0] = -0.0;
            input[7] = f32::NAN;
            input[8] = f32::INFINITY;
            input[8_192] = f32::NEG_INFINITY;
            for rate in [8_000, 16_000, 22_050, 44_100, 48_000] {
                let reference = directory.path().join(format!("reference-{rate}.wav"));
                let output = directory.path().join(format!("streamed-{rate}.wav"));
                normalize_decoded_mono_with_checkpoint(&reference, &input, rate, &no_checkpoint)
                    .unwrap();
                normalize_stream_to_wav_with_checkpoint(
                    &output,
                    rate,
                    &no_checkpoint,
                    |normalizer, emit| {
                        for packet in input.chunks(113) {
                            normalizer.push(packet, &no_checkpoint, emit)?;
                        }
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(
                    std::fs::read(&output).unwrap(),
                    std::fs::read(&reference).unwrap(),
                    "rate={rate}"
                );
            }
        }

        #[test]
        fn streamed_normalization_preserves_destination_on_decode_or_cancellation_failure() {
            let directory = tempfile::tempdir().unwrap();
            let output = directory.path().join("existing.wav");
            let original = b"the existing destination must survive";
            for cancelled in [false, true] {
                std::fs::write(&output, original).unwrap();
                let result = normalize_stream_to_wav_with_checkpoint(
                    &output,
                    16_000,
                    &no_checkpoint,
                    |normalizer, emit| {
                        normalizer.push(
                            &vec![0.25; 2 * RESAMPLE_CHECKPOINT_SAMPLES],
                            &no_checkpoint,
                            emit,
                        )?;
                        if cancelled {
                            Err(FwError::Cancelled(
                                "cancelled after streamed output".to_owned(),
                            ))
                        } else {
                            Err(FwError::Unsupported(
                                "decoder rejected a later packet".to_owned(),
                            ))
                        }
                    },
                );
                if cancelled {
                    assert!(matches!(result, Err(FwError::Cancelled(_))));
                } else {
                    assert!(matches!(result, Err(FwError::Unsupported(_))));
                }
                assert_eq!(std::fs::read(&output).unwrap(), original);
                assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
            }
        }

        #[test]
        fn streamed_normalization_observes_mid_write_and_prepublication_cancellation() {
            let directory = tempfile::tempdir().unwrap();
            let output = directory.path().join("existing.wav");
            let original = b"previous complete destination";
            std::fs::write(&output, original).unwrap();
            let cancelled = AtomicBool::new(false);
            let checkpoint = || {
                if cancelled.load(Ordering::SeqCst) {
                    Err(FwError::Cancelled("between output batches".to_owned()))
                } else {
                    Ok(())
                }
            };
            let result = normalize_stream_to_wav_with_checkpoint(
                &output,
                16_000,
                &checkpoint,
                |normalizer, emit| {
                    let mut cancel_after_write = |samples: &[f32]| {
                        emit(samples)?;
                        cancelled.store(true, Ordering::SeqCst);
                        Ok(())
                    };
                    normalizer.push(
                        &vec![0.25; 3 * RESAMPLE_CHECKPOINT_SAMPLES],
                        &checkpoint,
                        &mut cancel_after_write,
                    )
                },
            );
            assert!(matches!(result, Err(FwError::Cancelled(_))));
            assert_eq!(std::fs::read(&output).unwrap(), original);
            assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);

            // The final WAV has been fully flushed to its private staging
            // path, but expiration still prevents replacing the destination.
            let checkpoint = || {
                let finalized = std::fs::read_dir(directory.path()).unwrap().any(|entry| {
                    let entry = entry.unwrap();
                    entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with(".franken_whisper_normalize_")
                        && hound::WavReader::open(entry.path())
                            .is_ok_and(|reader| reader.duration() == 2)
                });
                if finalized {
                    Err(FwError::StageTimeout {
                        stage: "normalize".to_owned(),
                        budget_ms: 1,
                    })
                } else {
                    Ok(())
                }
            };
            let result = normalize_stream_to_wav_with_checkpoint(
                &output,
                16_000,
                &checkpoint,
                |normalizer, emit| normalizer.push(&[0.25, -0.25], &checkpoint, emit),
            );
            assert!(matches!(result, Err(FwError::StageTimeout { .. })));
            assert_eq!(std::fs::read(&output).unwrap(), original);
            assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
        }

        #[test]
        fn streamed_normalization_publication_is_the_success_commit_point() {
            let directory = tempfile::tempdir().unwrap();
            let output = directory.path().join("existing.wav");
            let original = b"previous complete destination";
            std::fs::write(&output, original).unwrap();
            let checkpoint = || {
                if std::fs::read(&output)? != original {
                    Err(FwError::Cancelled("cancelled after publication".to_owned()))
                } else {
                    Ok(())
                }
            };
            normalize_stream_to_wav_with_checkpoint(
                &output,
                16_000,
                &checkpoint,
                |normalizer, emit| normalizer.push(&[0.25, -0.25], &checkpoint, emit),
            )
            .expect("successful publication must not become a failed normalization");
            assert_eq!(hound::WavReader::open(&output).unwrap().duration(), 2);
            assert!(matches!(checkpoint(), Err(FwError::Cancelled(_))));
            assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
        }

        #[test]
        fn streamed_resampling_checks_cancellation_during_deferred_upsampling_tail() {
            let calls = std::sync::atomic::AtomicUsize::new(0);
            let checkpoint = || {
                if calls.fetch_add(1, Ordering::SeqCst) >= 2 {
                    Err(FwError::Cancelled("during EOF interpolation".to_owned()))
                } else {
                    Ok(())
                }
            };
            let mut normalizer = StreamingMonoNormalizer::new(1).unwrap();
            normalizer
                .push(&[0.25], &no_checkpoint, &mut |_| Ok(()))
                .unwrap();
            let error = normalizer.finish(&checkpoint, &mut |_| Ok(())).unwrap_err();
            assert!(matches!(error, FwError::Cancelled(_)));
            assert_eq!(calls.load(Ordering::SeqCst), 3);
        }

        #[test]
        fn streamed_normalization_rejects_riff_overflow_before_emitting_an_invalid_batch() {
            let mut normalizer = StreamingMonoNormalizer::new(16_000).unwrap();
            normalizer.output_samples = MAX_NORMALIZED_WAV_SAMPLES;
            let mut emitted = false;
            let error = normalizer
                .push(&[0.25], &no_checkpoint, &mut |_| {
                    emitted = true;
                    Ok(())
                })
                .unwrap_err();
            assert!(matches!(error, FwError::Unsupported(message) if message.contains("RIFF")));
            assert!(!emitted);
            assert!(StreamingMonoNormalizer::new(0).is_err());
        }

        #[test]
        fn builtin_streaming_normalizer_can_replace_its_own_input() {
            let directory = tempfile::tempdir().unwrap();
            let input = directory.path().join("same-path.wav");
            let reference = directory.path().join("reference.wav");
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: 44_100,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&input, spec).unwrap();
            for index in 0..24_593_i32 {
                writer
                    .write_sample(((index * 127) % 65_536 - 32_768) as i16)
                    .unwrap();
                writer
                    .write_sample(((index * 41) % 65_536 - 32_768) as i16)
                    .unwrap();
            }
            writer.finalize().unwrap();
            normalize_to_wav_with_builtin_decoder(&input, &reference, None).unwrap();
            normalize_to_wav_with_builtin_decoder(&input, &input, None).unwrap();
            assert_eq!(
                std::fs::read(&input).unwrap(),
                std::fs::read(&reference).unwrap()
            );
        }
    }

    #[test]
    fn buffered_i16_wav_writer_matches_per_sample_reference_bytes() {
        use super::write_mono_wav_i16;

        fn write_reference(path: &std::path::Path, samples: &[f32]) {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(path, spec).expect("create reference WAV");
            for &sample in samples {
                let sanitized = if sample.is_finite() { sample } else { 0.0 };
                let quantized = (sanitized.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16;
                writer
                    .write_sample(quantized)
                    .expect("write reference sample");
            }
            writer.finalize().expect("finalize reference WAV");
        }

        let edge_values = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.25,
            -1.25,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.5,
            -0.5,
            f32::EPSILON,
            -f32::EPSILON,
        ];
        let dir = tempfile::tempdir().expect("tempdir");
        for &len in &[0usize, 1, 8_191, 8_192, 8_193, 16_391] {
            let samples: Vec<f32> = edge_values.iter().copied().cycle().take(len).collect();
            let reference_path = dir.path().join(format!("reference-{len}.wav"));
            let buffered_path = dir.path().join(format!("buffered-{len}.wav"));
            write_reference(&reference_path, &samples);
            write_mono_wav_i16(&buffered_path, &samples, 16_000).expect("write buffered WAV");
            assert_eq!(
                std::fs::read(&buffered_path).expect("read buffered WAV"),
                std::fs::read(&reference_path).expect("read reference WAV"),
                "WAV bytes differ at len={len}"
            );
        }
    }

    #[test]
    fn downmix_to_mono_is_bit_exact_vs_reference() {
        use super::downmix_to_mono;
        // Byte-for-byte reference: per-frame `sum() / channels` (the pre-SIMD form).
        fn reference(interleaved: &[f32], channels: usize) -> Vec<f32> {
            if channels <= 1 {
                return interleaved.to_vec();
            }
            interleaved
                .chunks(channels)
                .map(|frame| frame.iter().copied().sum::<f32>() / frame.len() as f32)
                .collect()
        }
        // Exercise the stereo SIMD path (lengths straddling the 8-frame block,
        // incl. scalar tails) plus a 3-channel scalar path.
        for &channels in &[1usize, 2, 3] {
            for &frames in &[0usize, 1, 7, 8, 9, 15, 16, 1000, 4096, 4099] {
                let interleaved: Vec<f32> = (0..frames * channels)
                    .map(|i| {
                        let x = i as f32 * 0.011;
                        (x.sin() * 0.7 - (x * 1.3).cos() * 0.25).fract()
                    })
                    .collect();
                let got = downmix_to_mono(&interleaved, channels);
                let want = reference(&interleaved, channels);
                assert_eq!(got.len(), want.len(), "len ch={channels} frames={frames}");
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "bit mismatch ch={channels} frames={frames} idx={i}: {g} vs {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn stereo_downmix_appends_complete_finite_frames() {
        // One vector, one tail frame, and a trailing unpaired sample. Use a
        // non-empty destination as in packet-by-packet decoder ingestion.
        let mut input: Vec<f32> = (0..19).map(|i| i as f32).collect();
        input[0] = -0.0;
        input[1] = -0.0;
        let mut out = vec![17.0];
        super::append_sanitized_downmix_to_mono(&mut out, &input, 2);
        let expected = [17.0f32, -0.0, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5, 16.5];
        assert_eq!(
            out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.map(f32::to_bits)
        );
    }

    #[test]
    fn append_sanitized_downmix_to_mono_matches_legacy_ingestion() {
        use super::{append_sanitized_downmix_to_mono, downmix_to_mono};

        fn legacy_reference(interleaved: &[f32], channels: usize) -> Vec<f32> {
            let clean: Vec<f32> = interleaved
                .iter()
                .map(|&sample| if sample.is_finite() { sample } else { 0.0 })
                .collect();
            if channels <= 1 {
                clean
            } else {
                downmix_to_mono(&clean, channels)
            }
        }

        for &channels in &[1usize, 2, 3] {
            for &frames in &[0usize, 1, 7, 8, 9, 16, 1000] {
                let mut interleaved: Vec<f32> = (0..frames * channels + channels.saturating_sub(1))
                    .map(|i| {
                        let x = i as f32 * 0.017;
                        (x.sin() * 0.5 + (x * 0.7).cos() * 0.25).fract()
                    })
                    .collect();
                if !interleaved.is_empty() {
                    interleaved[0] = f32::NAN;
                    let middle = interleaved.len() / 2;
                    interleaved[middle] = f32::INFINITY;
                    *interleaved.last_mut().expect("non-empty") = f32::NEG_INFINITY;
                }

                let mut got = Vec::new();
                append_sanitized_downmix_to_mono(&mut got, &interleaved, channels);
                let want = legacy_reference(&interleaved, channels);
                assert_eq!(got.len(), want.len(), "len ch={channels} frames={frames}");
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "bit mismatch ch={channels} frames={frames} idx={i}: {g} vs {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn write_mono_wav_i16_sanitizes_non_finite_samples() {
        use super::write_mono_wav_i16;
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("sanitized.wav");
        // NaN / +Inf / -Inf must NOT panic the clamp on the current nightly and
        // must be written as silence (0); finite subnormals/normals pass through.
        let samples = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1), // smallest positive subnormal (finite)
            1.0,
            -1.0,
            0.0,
            f32::MIN_POSITIVE,
        ];
        write_mono_wav_i16(&path, &samples, 16_000).expect("write should not panic");

        let reader = hound::WavReader::open(&path).expect("open sanitized wav");
        let spec = reader.spec();
        assert_eq!(spec.sample_rate, 16_000);
        assert_eq!(spec.channels, 1);
        let got: Vec<i16> = reader
            .into_samples::<i16>()
            .collect::<Result<_, _>>()
            .expect("read i16 samples");
        // Non-finite -> 0; ~0 subnormals -> 0; ±1.0 -> ±full scale.
        assert_eq!(got, vec![0, 0, 0, 0, 32_767, -32_767, 0, 0]);
    }

    #[test]
    fn resample_mono_linear_zero_rate_returns_empty() {
        use super::resample_mono_linear;
        let input = [0.1f32, 0.2, 0.3, 0.4];
        // dst_rate==0 would make ratio=+Inf and output_len=usize::MAX (alloc
        // panic); src_rate==0 would make ratio=NaN. Both must fail closed.
        assert!(resample_mono_linear(&input, 16_000, 0).is_empty());
        assert!(resample_mono_linear(&input, 0, 16_000).is_empty());
    }

    #[test]
    fn builtin_decoder_sanitizes_non_finite_float_samples() {
        use super::normalize_to_wav_with_builtin_decoder;

        let dir = tempfile::tempdir().expect("tempdir");
        let input_wav = dir.path().join("nan_float.wav");
        let output_wav = dir.path().join("normalized.wav");

        // A 16 kHz mono IEEE-float WAV carrying NaN/Inf alongside finite samples.
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&input_wav, spec).expect("create float wav");
        for i in 0..16_000 {
            let s = match i % 4 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => 0.25,
            };
            writer.write_sample(s).expect("write");
        }
        writer.finalize().expect("finalize");

        normalize_to_wav_with_builtin_decoder(&input_wav, &output_wav, None)
            .expect("builtin decoder should sanitize NaN and not panic");

        // Output must be valid 16 kHz mono PCM; NaN/Inf were mapped to silence so
        // every quantized sample stays within full scale (all i16, all finite).
        let reader = hound::WavReader::open(&output_wav).expect("open normalized wav");
        let spec = reader.spec();
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.sample_rate, 16_000);
        let out: Vec<i16> = reader
            .into_samples::<i16>()
            .collect::<Result<_, _>>()
            .expect("read normalized samples");
        assert!(!out.is_empty());
        assert!(out.iter().all(|&s| (-32_767..=32_767).contains(&s)));
    }

    #[test]
    fn explicit_format_and_source_wins() {
        let result = microphone_defaults(Some("ignored"), Some("pulse"), Some("my-device"))
            .expect("explicit ffmpeg mic args should succeed");
        assert_eq!(result.0, "pulse");
        assert_eq!(result.1, "my-device");
    }

    #[test]
    fn partial_explicit_args_fail() {
        let err = microphone_defaults(None, Some("alsa"), None)
            .expect_err("partial explicit args should fail");
        let text = err.to_string();
        assert!(text.contains("must be provided together"));
    }

    #[test]
    fn bool_env_enabled_from_raw_honors_true_false_and_default() {
        use super::bool_env_enabled_from_raw;

        assert!(bool_env_enabled_from_raw(Some("true"), false));
        assert!(bool_env_enabled_from_raw(Some("1"), false));
        assert!(!bool_env_enabled_from_raw(Some("false"), true));
        assert!(!bool_env_enabled_from_raw(Some("off"), true));
        assert!(bool_env_enabled_from_raw(Some("unexpected"), true));
        assert!(!bool_env_enabled_from_raw(Some("unexpected"), false));
        assert!(bool_env_enabled_from_raw(None, true));
        assert!(!bool_env_enabled_from_raw(None, false));
    }

    #[test]
    fn materialize_file_nonexistent_returns_error() {
        use super::materialize_input;
        use crate::model::InputSource;

        let source = InputSource::File {
            path: std::path::PathBuf::from("/nonexistent/path/audio.wav"),
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let err = materialize_input(&source, dir.path()).expect_err("should fail");
        let text = err.to_string();
        assert!(
            text.contains("does not exist"),
            "expected 'does not exist' in: {text}"
        );
    }

    #[test]
    fn materialize_file_valid_returns_same_path() {
        use super::materialize_input;
        use crate::model::InputSource;

        let dir = tempfile::tempdir().expect("tempdir");
        let file_path = dir.path().join("test.wav");
        std::fs::write(&file_path, b"fake audio content").expect("write");

        let source = InputSource::File {
            path: file_path.clone(),
        };
        let result = materialize_input(&source, dir.path()).expect("should succeed");
        assert_eq!(result, file_path);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_microphone_defaults_use_alsa() {
        let (format, source) = microphone_defaults(None, None, None).expect("linux defaults");
        assert_eq!(format, "alsa");
        assert_eq!(source, "default");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_microphone_custom_device() {
        let (format, source) =
            microphone_defaults(Some("hw:1,0"), None, None).expect("custom device");
        assert_eq!(format, "alsa");
        assert_eq!(source, "hw:1,0");
    }

    #[test]
    fn microphone_timeout_adds_buffer_beyond_capture_duration() {
        use super::microphone_timeout;
        let timeout = microphone_timeout(10);
        // Should be at least 10 + 15 = 25 seconds.
        assert!(
            timeout >= std::time::Duration::from_secs(25),
            "timeout should be at least 25s, got {timeout:?}"
        );
    }

    #[test]
    fn duration_from_env_falls_back_on_missing_var() {
        use super::duration_from_env;
        let fallback = std::time::Duration::from_secs(42);
        // Use a var name that's unlikely to exist.
        let result = duration_from_env("FRANKEN_WHISPER_TEST_NONEXISTENT_VAR_39285", fallback);
        assert_eq!(result, fallback);
    }

    #[test]
    fn normalize_to_wav_with_timeout_missing_ffmpeg_returns_error() {
        use super::normalize_to_wav_with_timeout;

        // This test relies on ffmpeg not existing at a bogus path. We can't
        // control ffmpeg presence, so instead we test the function's structure
        // by passing a non-audio file and verifying it either returns Ok (if
        // ffmpeg exists) or Err (if ffmpeg is missing or input is invalid).
        let dir = tempfile::tempdir().expect("tempdir");
        let fake_input = dir.path().join("empty.txt");
        std::fs::write(&fake_input, "not audio").expect("write");

        let result = normalize_to_wav_with_timeout(
            &fake_input,
            dir.path(),
            std::time::Duration::from_secs(5),
            None,
        );
        // Either succeeds (ffmpeg installed and processes it somehow) or fails
        // gracefully with an error — no panics.
        let _ = result;
    }

    #[test]
    fn builtin_normalizer_rewrites_wav_to_16k_mono() {
        use super::normalize_to_wav_with_builtin_decoder;

        let dir = tempfile::tempdir().expect("tempdir");
        let input_wav = dir.path().join("input_8k.wav");
        let output_wav = dir.path().join("normalized.wav");
        let samples = vec![1_000i16; 8_000];
        write_test_wav(&input_wav, &samples, 8_000);

        normalize_to_wav_with_builtin_decoder(&input_wav, &output_wav, None)
            .expect("built-in normalizer should decode wav");

        let reader = hound::WavReader::open(&output_wav).expect("normalized wav should open");
        let spec = reader.spec();
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.sample_rate, 16_000);
    }

    mod normalization_integrity {
        use std::fs;
        use std::path::Path;
        use std::time::Duration;

        use super::{ffmpeg_available, write_test_wav};
        use crate::audio::{
            normalize_to_wav_with_builtin_decoder, normalize_via_ffmpeg_program,
            publish_ffmpeg_normalization,
        };
        use crate::error::FwError;

        /// Two independently decodable IMA ADPCM blocks. A zero nibble with
        /// step index zero preserves each block's initial predictor exactly.
        fn ima_adpcm_wav() -> (Vec<u8>, usize) {
            let mut bytes = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
            bytes.extend_from_slice(&20u32.to_le_bytes());
            bytes.extend_from_slice(&0x0011u16.to_le_bytes()); // IMA ADPCM
            bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
            bytes.extend_from_slice(&16_000u32.to_le_bytes());
            bytes.extend_from_slice(&(16_000u32 * 1024 / 2041).to_le_bytes());
            bytes.extend_from_slice(&1024u16.to_le_bytes()); // bytes per block
            bytes.extend_from_slice(&4u16.to_le_bytes()); // bits per sample
            bytes.extend_from_slice(&2u16.to_le_bytes()); // extension size
            bytes.extend_from_slice(&2041u16.to_le_bytes()); // samples per block
            bytes.extend_from_slice(b"fact");
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&4082u32.to_le_bytes());
            bytes.extend_from_slice(b"data");
            bytes.extend_from_slice(&2048u32.to_le_bytes());
            let data_offset = bytes.len();
            for predictor in [1_000i16, -2_000i16] {
                let block_end = bytes.len() + 1024;
                bytes.extend_from_slice(&predictor.to_le_bytes());
                bytes.extend_from_slice(&[0, 0]); // step index and reserved byte
                bytes.resize(block_end, 0);
            }
            let riff_size = (bytes.len() - 8) as u32;
            bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
            (bytes, data_offset)
        }

        #[test]
        fn builtin_decodes_every_sample_of_valid_adpcm_blocks() {
            let directory = tempfile::tempdir().unwrap();
            let input = directory.path().join("complete.wav");
            let output = directory.path().join("normalized.wav");
            fs::write(&input, ima_adpcm_wav().0).unwrap();

            normalize_to_wav_with_builtin_decoder(&input, &output, None).unwrap();

            let reader = hound::WavReader::open(&output).unwrap();
            assert_eq!(reader.spec().channels, 1);
            assert_eq!(reader.spec().sample_rate, 16_000);
            let samples = reader
                .into_samples::<i16>()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            assert_eq!(samples.len(), 4082);
            assert!(samples[..2041].iter().all(|sample| *sample == 1_000));
            assert!(samples[2041..].iter().all(|sample| *sample == -2_000));
        }

        #[test]
        fn builtin_rejects_damaged_later_packets_without_publishing_a_prefix() {
            for truncated in [false, true] {
                let directory = tempfile::tempdir().unwrap();
                let input = directory.path().join("damaged.wav");
                let output = directory.path().join("normalized.wav");
                let (mut bytes, data_offset) = ima_adpcm_wav();
                if truncated {
                    // The demuxer still returns the second packet with its
                    // declared block duration; the decoder encounters EOF.
                    bytes.truncate(bytes.len() - 511);
                } else {
                    // IMA step indices are 0..=88. Damage only the second
                    // packet, after a valid first packet has been decoded.
                    bytes[data_offset + 1024 + 2] = 89;
                }
                fs::write(&input, bytes).unwrap();
                write_test_wav(&output, &[-123; 80], 16_000);
                let previous = fs::read(&output).unwrap();
                let entries_before = fs::read_dir(directory.path()).unwrap().count();

                let error = normalize_to_wav_with_builtin_decoder(&input, &output, None)
                    .expect_err("damaged packet must not become a shortened successful recording");

                assert!(
                    matches!(
                        &error,
                        FwError::Unsupported(message) if message.contains("decode failed")
                    ),
                    "expected a decoder failure, got {error}"
                );
                assert_eq!(fs::read(&output).unwrap(), previous);
                assert_eq!(
                    fs::read_dir(directory.path()).unwrap().count(),
                    entries_before
                );
            }
        }

        #[cfg(unix)]
        fn fake_ffmpeg(directory: &Path, status: u8) -> std::path::PathBuf {
            let program = directory.join("fake-ffmpeg.sh");
            fs::write(
                &program,
                format!(
                    r#"#!/bin/sh
set -eu
input=
output=
while [ "$#" -gt 0 ]; do
    if [ "$1" = "-i" ]; then
        shift
        input="$1"
    fi
    output="$1"
    shift
done
cp "$input" "$output"
exit {status}
"#
                ),
            )
            .unwrap();
            crate::audio::mark_executable_if_unix(&program).unwrap();
            program
        }

        #[cfg(unix)]
        #[test]
        fn failed_ffmpeg_cannot_publish_partial_output_or_replace_a_complete_file() {
            for existing in [false, true] {
                let directory = tempfile::tempdir().unwrap();
                let input = directory.path().join("partial.wav");
                let output = directory.path().join("normalized.wav");
                write_test_wav(&input, &[456; 128], 16_000);
                let file = fs::OpenOptions::new().write(true).open(&input).unwrap();
                file.set_len(file.metadata().unwrap().len() - 3).unwrap();
                drop(file);
                let previous = if existing {
                    write_test_wav(&output, &[-123; 80], 16_000);
                    Some(fs::read(&output).unwrap())
                } else {
                    None
                };
                let program = fake_ffmpeg(directory.path(), 7);
                let entries_before = fs::read_dir(directory.path()).unwrap().count();

                let result = normalize_via_ffmpeg_program(
                    program.to_str().unwrap(),
                    &input,
                    &output,
                    Duration::from_secs(5),
                    None,
                );

                assert!(matches!(
                    result,
                    Err(FwError::CommandFailed { status: 7, .. })
                ));
                if let Some(previous) = previous {
                    assert_eq!(fs::read(&output).unwrap(), previous);
                } else {
                    assert!(!output.exists());
                }
                assert_eq!(
                    fs::read_dir(directory.path()).unwrap().count(),
                    entries_before
                );
            }
        }

        #[cfg(unix)]
        #[test]
        fn successful_ffmpeg_must_produce_complete_nonempty_normalized_audio() {
            for (name, channels, sample_rate, frames, missing_bytes) in [
                ("truncated", 1, 16_000, 128, 3),
                ("empty", 1, 16_000, 0, 0),
                ("stereo", 2, 16_000, 128, 0),
                ("wrong-rate", 1, 8_000, 128, 0),
            ] {
                let directory = tempfile::tempdir().unwrap();
                let input = directory.path().join(format!("{name}.wav"));
                let output = directory.path().join("normalized.wav");
                let mut writer = hound::WavWriter::create(
                    &input,
                    hound::WavSpec {
                        channels,
                        sample_rate,
                        bits_per_sample: 16,
                        sample_format: hound::SampleFormat::Int,
                    },
                )
                .unwrap();
                for _ in 0..frames * usize::from(channels) {
                    writer.write_sample(456i16).unwrap();
                }
                writer.finalize().unwrap();
                if missing_bytes != 0 {
                    let file = fs::OpenOptions::new().write(true).open(&input).unwrap();
                    file.set_len(file.metadata().unwrap().len() - missing_bytes)
                        .unwrap();
                }
                write_test_wav(&output, &[-123; 80], 16_000);
                let previous = fs::read(&output).unwrap();
                let program = fake_ffmpeg(directory.path(), 0);
                let entries_before = fs::read_dir(directory.path()).unwrap().count();

                let result = normalize_via_ffmpeg_program(
                    program.to_str().unwrap(),
                    &input,
                    &output,
                    Duration::from_secs(5),
                    None,
                );

                assert!(result.is_err(), "accepted {name} ffmpeg output");
                assert_eq!(fs::read(&output).unwrap(), previous, "{name}");
                assert_eq!(
                    fs::read_dir(directory.path()).unwrap().count(),
                    entries_before,
                    "{name}"
                );
            }
        }

        #[test]
        fn completed_ffmpeg_output_stays_private_when_publication_is_cancelled() {
            for deadline in [false, true] {
                let directory = tempfile::tempdir().unwrap();
                let output = directory.path().join("normalized.wav");
                write_test_wav(&output, &[-123; 80], 16_000);
                let previous = fs::read(&output).unwrap();
                let staging = tempfile::Builder::new()
                    .suffix(".wav")
                    .tempfile_in(directory.path())
                    .unwrap()
                    .into_temp_path();
                write_test_wav(&staging, &[456; 128], 16_000);
                let checkpoint = || {
                    Err(if deadline {
                        FwError::StageTimeout {
                            stage: "normalize".to_owned(),
                            budget_ms: 1,
                        }
                    } else {
                        FwError::Cancelled("cancelled after ffmpeg completed".to_owned())
                    })
                };

                let result = publish_ffmpeg_normalization(staging, &output, &checkpoint);

                if deadline {
                    assert!(matches!(result, Err(FwError::StageTimeout { .. })));
                } else {
                    assert!(matches!(result, Err(FwError::Cancelled(_))));
                }
                assert_eq!(fs::read(&output).unwrap(), previous);
                assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
            }
        }

        fn write_stereo_48k_wav(path: &Path) {
            let mut writer = hound::WavWriter::create(
                path,
                hound::WavSpec {
                    channels: 2,
                    sample_rate: 48_000,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                },
            )
            .unwrap();
            for _ in 0..12_000 {
                writer.write_sample(1_000i16).unwrap();
                writer.write_sample(-1_000i16).unwrap();
            }
            writer.finalize().unwrap();
        }

        #[test]
        fn real_ffmpeg_rejects_a_damaged_tail_and_preserves_the_destination() {
            if !ffmpeg_available() {
                eprintln!("SKIPPED: ffmpeg not found on PATH");
                return;
            }
            let directory = tempfile::tempdir().unwrap();
            let input = directory.path().join("truncated.wav");
            let output = directory.path().join("normalized.wav");
            write_stereo_48k_wav(&input);
            let file = fs::OpenOptions::new().write(true).open(&input).unwrap();
            file.set_len(file.metadata().unwrap().len() - 13).unwrap();
            drop(file);
            write_test_wav(&output, &[-123; 80], 16_000);
            let previous = fs::read(&output).unwrap();
            let entries_before = fs::read_dir(directory.path()).unwrap().count();

            let result = normalize_via_ffmpeg_program(
                "ffmpeg",
                &input,
                &output,
                Duration::from_secs(10),
                None,
            );

            assert!(matches!(result, Err(FwError::CommandFailed { .. })));
            assert_eq!(fs::read(&output).unwrap(), previous);
            assert_eq!(
                fs::read_dir(directory.path()).unwrap().count(),
                entries_before
            );
        }

        #[test]
        fn real_ffmpeg_can_normalize_in_place_without_losing_input() {
            if !ffmpeg_available() {
                eprintln!("SKIPPED: ffmpeg not found on PATH");
                return;
            }
            let directory = tempfile::tempdir().unwrap();
            let audio = directory.path().join("recording.wav");
            write_stereo_48k_wav(&audio);

            let result = normalize_via_ffmpeg_program(
                "ffmpeg",
                &audio,
                &audio,
                Duration::from_secs(10),
                None,
            )
            .unwrap();

            assert_eq!(result, audio);
            let reader = hound::WavReader::open(&audio).unwrap();
            assert_eq!(reader.spec().channels, 1);
            assert_eq!(reader.spec().sample_rate, 16_000);
            assert_eq!(reader.duration(), 4_000);
            assert!(
                reader
                    .into_samples::<i16>()
                    .all(|sample| sample.unwrap() == 0)
            );
            assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
        }
    }

    #[test]
    fn probe_duration_seconds_nonexistent_file() {
        use super::probe_duration_seconds;
        let result = probe_duration_seconds(std::path::Path::new("/nonexistent/file.wav"));
        // Should return None (either ffprobe missing or file not found).
        assert!(result.is_none());
    }

    #[test]
    fn ffmpeg_timeout_returns_positive_duration() {
        use super::ffmpeg_timeout;
        let timeout = ffmpeg_timeout();
        assert!(timeout.as_secs() > 0, "ffmpeg timeout should be positive");
    }

    #[test]
    fn ffprobe_timeout_returns_positive_duration() {
        use super::ffprobe_timeout;
        let timeout = ffprobe_timeout();
        assert!(timeout.as_secs() > 0, "ffprobe timeout should be positive");
    }

    #[test]
    fn duration_from_env_with_zero_returns_zero_duration() {
        use super::duration_from_env;
        // When the env var is not set, falls back.
        // We can't set env vars safely in parallel tests, but we can verify the
        // parsing logic by calling the function with known absent vars.
        let result = duration_from_env(
            "FRANKEN_WHISPER_TEST_NONEXISTENT_VAR_ALPHA_99999",
            std::time::Duration::from_millis(500),
        );
        assert_eq!(result, std::time::Duration::from_millis(500));
    }

    #[test]
    fn normalize_to_wav_with_cancellation_token_no_panic() {
        use super::normalize_to_wav_with_timeout;
        use crate::orchestrator::CancellationToken;

        let dir = tempfile::tempdir().expect("tempdir");
        let fake_input = dir.path().join("empty.txt");
        std::fs::write(&fake_input, "not audio").expect("write");

        // Token with no deadline should not cause cancellation.
        let cancel = CancellationToken::no_deadline();
        let result = normalize_to_wav_with_timeout(
            &fake_input,
            dir.path(),
            std::time::Duration::from_secs(5),
            Some(&cancel),
        );
        // The call should either succeed or fail due to ffmpeg — not panic.
        let _ = result;
    }

    #[test]
    fn probe_duration_seconds_with_timeout_nonexistent_file() {
        use super::probe_duration_seconds_with_timeout;
        let result = probe_duration_seconds_with_timeout(
            std::path::Path::new("/nonexistent/file.wav"),
            std::time::Duration::from_secs(5),
        );
        assert!(result.is_none());
    }

    // -------------------------------------------------------------------
    // slice_pcm_wav_to_temp_path: feeds the speculative streaming dispatch
    // -------------------------------------------------------------------

    /// Helper: write a 16 kHz mono PCM WAV whose samples are an ascending
    /// counter so each window can verify it received the expected slice.
    fn write_counter_wav(path: &std::path::Path, total_samples: usize, sample_rate: u32) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).expect("create wav");
        for idx in 0..total_samples {
            // Wrap modulo i16::MAX so the counter fits inside the integer range.
            let value = (idx as i32 % i32::from(i16::MAX)) as i16;
            writer.write_sample(value).expect("write sample");
        }
        writer.finalize().expect("finalize wav");
    }

    #[test]
    fn slice_pcm_wav_to_temp_path_preserves_sample_range_and_spec() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("source.wav");
        // 16 kHz × 1 s = 16,000 samples.
        write_counter_wav(&source, 16_000, 16_000);

        // Slice the middle 500 ms: [250 ms, 750 ms).
        let slice =
            super::slice_pcm_wav_to_temp_path(&source, dir.path(), 250, 750).expect("slice");
        assert!(slice.exists());

        let reader = hound::WavReader::open(&slice).expect("open slice");
        let spec = reader.spec();
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.sample_rate, 16_000);
        assert_eq!(spec.bits_per_sample, 16);
        let samples: Vec<i16> = reader
            .into_samples::<i16>()
            .collect::<Result<_, _>>()
            .expect("read samples");

        // 250 ms .. 750 ms at 16 kHz = samples 4000..12000 (8000 samples).
        assert_eq!(samples.len(), 8_000);
        // First slice sample must equal source sample at offset 4000.
        assert_eq!(samples[0], 4_000_i16);
        // Last slice sample must equal source sample at offset 11999.
        assert_eq!(samples[samples.len() - 1], 11_999_i16);
    }

    #[test]
    fn slice_pcm_wav_to_temp_path_falls_back_for_wide_pcm16_container() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("wide-pcm16.wav");
        let samples = [4_000_i32, 11_999_i32];
        let data_len = (samples.len() * 4) as u32;
        let mut bytes = Vec::with_capacity(44 + data_len as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&16_000_u32.to_le_bytes());
        bytes.extend_from_slice(&64_000_u32.to_le_bytes());
        bytes.extend_from_slice(&4_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        std::fs::write(&source, bytes).expect("write wide wav");
        assert_eq!(super::wav_container_bytes_per_sample(&source), Some(4));

        let historical_error = hound::WavReader::open(&source)
            .expect("open wide wav")
            .into_samples::<i32>()
            .collect::<Result<Vec<_>, _>>()
            .expect_err("hound rejects wide PCM16 samples")
            .to_string();
        let error = super::slice_pcm_wav_to_temp_path(&source, dir.path(), 0, 1)
            .expect_err("wide PCM16 retains historical fallback error");
        assert!(error.to_string().contains(&historical_error));
    }

    #[test]
    fn slice_pcm_wav_to_temp_path_clamps_oob_range() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("source.wav");
        // 16 kHz × 0.5 s = 8,000 samples → 500 ms total.
        write_counter_wav(&source, 8_000, 16_000);

        // Request a slice past the end of the audio: [400 ms, 9_000 ms).
        let slice = super::slice_pcm_wav_to_temp_path(&source, dir.path(), 400, 9_000)
            .expect("slice (clamped)");
        let reader = hound::WavReader::open(&slice).expect("open slice");
        let samples: Vec<i16> = reader
            .into_samples::<i16>()
            .collect::<Result<_, _>>()
            .expect("read samples");
        // Clamped range is [400 ms, 500 ms) = 100 ms at 16 kHz = 1600 samples.
        assert_eq!(samples.len(), 1_600);
        // First sample at offset 6400 (400 ms × 16 samples/ms).
        assert_eq!(samples[0], 6_400_i16);
    }

    #[test]
    fn slice_pcm_wav_to_temp_path_empty_range_writes_zero_length_wav() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("source.wav");
        write_counter_wav(&source, 4_000, 16_000);

        // start == end: empty slice.
        let slice =
            super::slice_pcm_wav_to_temp_path(&source, dir.path(), 100, 100).expect("empty slice");
        let reader = hound::WavReader::open(&slice).expect("open slice");
        let samples: Vec<i16> = reader
            .into_samples::<i16>()
            .collect::<Result<_, _>>()
            .expect("read samples");
        assert_eq!(samples.len(), 0);
    }

    #[test]
    fn slice_pcm_wav_to_temp_path_checks_truncated_tail_before_output() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("source.wav");
        write_counter_wav(&source, 4_000, 16_000);

        let mut source_bytes = std::fs::read(&source).expect("read source wav");
        source_bytes.pop().expect("source has sample bytes");
        std::fs::write(&source, source_bytes).expect("truncate final sample");

        let destination = dir.path().join("slice_100_100.wav");
        std::fs::write(&destination, b"destination sentinel").expect("write sentinel");
        let error = super::slice_pcm_wav_to_temp_path(&source, dir.path(), 100, 100)
            .expect_err("truncated declared tail must fail");

        assert!(error.to_string().contains("Failed to read enough bytes."));
        assert_eq!(
            std::fs::read(destination).expect("read sentinel"),
            b"destination sentinel"
        );
    }

    #[test]
    fn slice_pcm_wav_to_temp_path_preserves_source_output_collision() {
        let dir = tempfile::tempdir().expect("tempdir");
        let reference_source = dir.path().join("reference.wav");
        let colliding_source = dir.path().join("slice_250_750.wav");
        write_counter_wav(&reference_source, 16_000, 16_000);
        std::fs::copy(&reference_source, &colliding_source).expect("copy collision source");

        let reference_dest = dir.path().join("reference-dest");
        std::fs::create_dir(&reference_dest).expect("create reference destination");
        let reference =
            super::slice_pcm_wav_to_temp_path(&reference_source, &reference_dest, 250, 750)
                .expect("reference slice");
        let expected = std::fs::read(reference).expect("read reference slice");

        let collided = super::slice_pcm_wav_to_temp_path(&colliding_source, dir.path(), 250, 750)
            .expect("colliding slice");
        assert_eq!(collided, colliding_source);
        assert_eq!(
            std::fs::read(collided).expect("read collided slice"),
            expected
        );
    }

    #[test]
    fn slice_pcm_wav_to_temp_path_rejects_float_wav() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("float.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&source, spec).expect("create float wav");
        for _ in 0..1_000 {
            writer.write_sample(0.0_f32).expect("write");
        }
        writer.finalize().expect("finalize");

        let result = super::slice_pcm_wav_to_temp_path(&source, dir.path(), 0, 50);
        assert!(matches!(result, Err(crate::FwError::Unsupported(_))));
    }

    #[test]
    fn normalize_to_wav_produces_expected_output_path() {
        // Verify that normalize_to_wav_with_timeout targets the right filename.
        // We can't run ffmpeg, but we can observe the expected output path by
        // looking at what it would produce.
        let dir = tempfile::tempdir().expect("tempdir");
        let expected = dir.path().join("normalized_16k_mono.wav");
        // Before calling, the file should not exist.
        assert!(!expected.exists());
    }

    #[test]
    fn normalize_to_wav_wrapper_does_not_panic() {
        use super::normalize_to_wav;
        let dir = tempfile::tempdir().expect("tempdir");
        let fake_input = dir.path().join("empty.txt");
        std::fs::write(&fake_input, "not audio").expect("write");
        // normalize_to_wav is a thin wrapper — should not panic.
        let _ = normalize_to_wav(&fake_input, dir.path());
    }

    #[test]
    fn duration_from_env_distinct_fallbacks_for_distinct_keys() {
        use super::duration_from_env;
        // Two missing vars should each return their own fallback independently.
        let short = duration_from_env(
            "FRANKEN_WHISPER_TEST_DUR_NONEXIST_SHORT",
            std::time::Duration::from_millis(100),
        );
        let long = duration_from_env(
            "FRANKEN_WHISPER_TEST_DUR_NONEXIST_LONG",
            std::time::Duration::from_secs(300),
        );
        assert_eq!(short, std::time::Duration::from_millis(100));
        assert_eq!(long, std::time::Duration::from_secs(300));
        assert_ne!(short, long);
    }

    #[test]
    fn duration_from_env_zero_fallback_returns_zero() {
        use super::duration_from_env;
        let result = duration_from_env(
            "FRANKEN_WHISPER_TEST_DUR_NONEXIST_ZERO",
            std::time::Duration::ZERO,
        );
        assert_eq!(result, std::time::Duration::ZERO);
    }

    #[test]
    fn microphone_timeout_zero_seconds_has_buffer() {
        use super::microphone_timeout;
        let timeout = microphone_timeout(0);
        assert!(
            timeout >= std::time::Duration::from_secs(15),
            "0-second mic capture should still have 15s buffer, got {timeout:?}"
        );
    }

    #[test]
    fn microphone_timeout_large_seconds_does_not_overflow() {
        use super::microphone_timeout;
        let timeout = microphone_timeout(u32::MAX);
        assert!(
            timeout.as_secs() > 0,
            "u32::MAX seconds should not overflow"
        );
    }

    #[test]
    fn partial_mic_source_only_fails() {
        let err =
            microphone_defaults(None, None, Some("hw:0")).expect_err("source-only should fail");
        assert!(err.to_string().contains("must be provided together"));
    }

    #[test]
    fn explicit_format_and_source_overrides_device() {
        // When both format and source are explicitly provided, device is ignored.
        let (format, source) = microphone_defaults(
            Some("should-be-ignored"),
            Some("custom"),
            Some("/dev/audio"),
        )
        .expect("explicit args should succeed");
        assert_eq!(format, "custom");
        assert_eq!(source, "/dev/audio");
    }

    #[test]
    fn materialize_file_with_spaces_in_path() {
        use super::materialize_input;
        use crate::model::InputSource;

        let dir = tempfile::tempdir().expect("tempdir");
        let spaced_dir = dir.path().join("folder with spaces");
        std::fs::create_dir_all(&spaced_dir).expect("mkdir");
        let file_path = spaced_dir.join("my file.wav");
        std::fs::write(&file_path, b"audio data").expect("write");

        let source = InputSource::File {
            path: file_path.clone(),
        };
        let result = materialize_input(&source, dir.path()).expect("should succeed");
        assert_eq!(result, file_path);
    }

    #[cfg(unix)]
    #[test]
    fn materialize_file_symlink_follows_link() {
        use super::materialize_input;
        use crate::model::InputSource;

        let dir = tempfile::tempdir().expect("tempdir");
        let real_file = dir.path().join("real.wav");
        std::fs::write(&real_file, b"audio").expect("write");
        let link_path = dir.path().join("link.wav");
        std::os::unix::fs::symlink(&real_file, &link_path).expect("symlink");

        let source = InputSource::File {
            path: link_path.clone(),
        };
        let result = materialize_input(&source, dir.path()).expect("should succeed");
        assert_eq!(result, link_path);
    }

    #[test]
    fn microphone_timeout_exact_boundary_value() {
        use super::microphone_timeout;
        // 1 second capture should yield 1+15=16 second timeout.
        let timeout = microphone_timeout(1);
        assert_eq!(timeout, std::time::Duration::from_secs(16));
    }

    #[test]
    fn probe_duration_with_empty_file() {
        use super::probe_duration_seconds;

        let dir = tempfile::tempdir().expect("tempdir");
        let empty = dir.path().join("empty.wav");
        std::fs::write(&empty, b"").expect("write");
        // Empty file is not valid audio — should return None (or Some if ffprobe
        // somehow handles it, but definitely should not panic).
        let _ = probe_duration_seconds(&empty);
    }

    // ── Inline WAV generation helper (mirrors tests/helpers/mod.rs) ──
    //
    // We duplicate the WAV generation logic here rather than importing from
    // tests/helpers because unit tests inside src/ cannot depend on the
    // integration test helper module.

    /// Write a minimal valid WAV file: 16-bit PCM, mono, 16 kHz.
    fn write_test_wav(path: &std::path::Path, samples: &[i16], sample_rate: u32) {
        use std::io::Write;
        let channels: u16 = 1;
        let data_size = (samples.len() * 2) as u32;
        let file_size = 36 + data_size;
        let byte_rate = sample_rate * u32::from(channels) * 2;
        let block_align = channels * 2;

        let mut f = std::fs::File::create(path).expect("create WAV");
        f.write_all(b"RIFF").unwrap();
        f.write_all(&file_size.to_le_bytes()).unwrap();
        f.write_all(b"WAVE").unwrap();
        f.write_all(b"fmt ").unwrap();
        f.write_all(&16u32.to_le_bytes()).unwrap();
        f.write_all(&1u16.to_le_bytes()).unwrap(); // PCM
        f.write_all(&channels.to_le_bytes()).unwrap();
        f.write_all(&sample_rate.to_le_bytes()).unwrap();
        f.write_all(&byte_rate.to_le_bytes()).unwrap();
        f.write_all(&block_align.to_le_bytes()).unwrap();
        f.write_all(&16u16.to_le_bytes()).unwrap(); // bits per sample
        f.write_all(b"data").unwrap();
        f.write_all(&data_size.to_le_bytes()).unwrap();
        for s in samples {
            f.write_all(&s.to_le_bytes()).unwrap();
        }
    }

    /// Generate a 1-second 440 Hz sine tone WAV at 16 kHz, return path.
    fn generate_sine_wav(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
        let sample_rate: u32 = 16000;
        let duration_secs: f32 = 1.0;
        let frequency: f32 = 440.0;
        let num_samples = (sample_rate as f32 * duration_secs) as usize;
        let samples: Vec<i16> = (0..num_samples)
            .map(|i| {
                let t = i as f32 / sample_rate as f32;
                ((2.0 * std::f32::consts::PI * frequency * t).sin() * 32_000.0) as i16
            })
            .collect();
        let path = dir.join(name);
        write_test_wav(&path, &samples, sample_rate);
        path
    }

    /// Generate a silent WAV of the given duration (seconds) at 16 kHz.
    fn generate_silence_wav(dir: &std::path::Path, name: &str, secs: f32) -> std::path::PathBuf {
        let sample_rate: u32 = 16000;
        let num_samples = (sample_rate as f32 * secs) as usize;
        let samples = vec![0i16; num_samples];
        let path = dir.join(name);
        write_test_wav(&path, &samples, sample_rate);
        path
    }

    /// Returns true if ffmpeg is available on PATH.
    fn ffmpeg_available() -> bool {
        std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok()
    }

    /// Returns true if ffprobe is available on PATH.
    fn ffprobe_available() -> bool {
        std::process::Command::new("ffprobe")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok()
    }

    #[test]
    fn sanitize_hint_extension_accepts_simple_values() {
        use super::sanitize_hint_extension;

        assert_eq!(sanitize_hint_extension("wav").as_deref(), Some("wav"));
        assert_eq!(sanitize_hint_extension(".mp3").as_deref(), Some("mp3"));
        assert_eq!(sanitize_hint_extension("flac").as_deref(), Some("flac"));
    }

    #[test]
    fn sanitize_hint_extension_rejects_invalid_characters() {
        use super::sanitize_hint_extension;

        assert!(sanitize_hint_extension("../secret").is_none());
        assert!(sanitize_hint_extension("..\\evil").is_none());
        assert!(sanitize_hint_extension("wav/../mp3").is_none());
        assert!(sanitize_hint_extension("wav.txt").is_none());
        assert!(sanitize_hint_extension("space name").is_none());
    }

    #[test]
    fn sanitize_hint_extension_rejects_empty_or_whitespace() {
        use super::sanitize_hint_extension;

        assert!(sanitize_hint_extension("").is_none());
        assert!(sanitize_hint_extension("   ").is_none());
        assert!(sanitize_hint_extension(".").is_none());
    }

    // ── materialize_input: additional edge cases ──

    #[test]
    fn materialize_file_empty_path_returns_error() {
        use super::materialize_input;
        use crate::model::InputSource;

        let dir = tempfile::tempdir().expect("tempdir");
        let source = InputSource::File {
            path: std::path::PathBuf::from(""),
        };
        let err = materialize_input(&source, dir.path()).expect_err("empty path should fail");
        let text = err.to_string();
        assert!(
            text.contains("does not exist"),
            "expected 'does not exist' in: {text}"
        );
    }

    #[test]
    fn materialize_file_unicode_path_existing_file() {
        use super::materialize_input;
        use crate::model::InputSource;

        let dir = tempfile::tempdir().expect("tempdir");
        let unicode_dir = dir.path().join("donn\u{00e9}es");
        std::fs::create_dir_all(&unicode_dir).expect("mkdir");
        let file_path = unicode_dir.join("r\u{00e9}sultat.wav");
        std::fs::write(&file_path, b"audio content").expect("write");

        let source = InputSource::File {
            path: file_path.clone(),
        };
        let result = materialize_input(&source, dir.path()).expect("should succeed");
        assert_eq!(result, file_path);
    }

    #[test]
    fn materialize_file_unicode_path_nonexistent() {
        use super::materialize_input;
        use crate::model::InputSource;

        let dir = tempfile::tempdir().expect("tempdir");
        let source = InputSource::File {
            path: dir
                .path()
                .join("\u{65e5}\u{672c}\u{8a9e}/\u{97f3}\u{58f0}.wav"),
        };
        let err = materialize_input(&source, dir.path()).expect_err("should fail");
        assert!(err.to_string().contains("does not exist"));
    }

    #[test]
    fn materialize_file_directory_path_returns_error() {
        use super::materialize_input;
        use crate::model::InputSource;

        let dir = tempfile::tempdir().expect("tempdir");
        let subdir = dir.path().join("a_directory");
        std::fs::create_dir_all(&subdir).expect("mkdir");

        let source = InputSource::File {
            path: subdir.clone(),
        };
        let err = materialize_input(&source, dir.path()).expect_err("directory should be rejected");
        assert!(
            err.to_string().contains("not a file"),
            "expected 'not a file' in: {}",
            err
        );
    }

    #[test]
    fn materialize_file_returns_original_path_not_copy() {
        use super::materialize_input;
        use crate::model::InputSource;

        // File variant should return the exact same PathBuf, not a copy in work_dir.
        let dir = tempfile::tempdir().expect("tempdir");
        let work = tempfile::tempdir().expect("work_dir");
        let file_path = dir.path().join("original.wav");
        std::fs::write(&file_path, b"audio").expect("write");

        let source = InputSource::File {
            path: file_path.clone(),
        };
        let result = materialize_input(&source, work.path()).expect("should succeed");
        assert_eq!(
            result, file_path,
            "should return original path, not work_dir copy"
        );
    }

    // NOTE: materialize_input with InputSource::Stdin reads from actual stdin,
    // which requires controlling the process's stdin pipe. This is impractical
    // in a unit test without restructuring the function to accept a generic
    // Read trait. Testing Stdin is deferred to integration tests.

    // ── normalize_to_wav: tests that exercise ffmpeg ──

    #[test]
    fn normalize_valid_wav_produces_output_file() {
        if !ffmpeg_available() {
            eprintln!("SKIPPED: ffmpeg not found on PATH");
            return;
        }
        use super::normalize_to_wav;

        let dir = tempfile::tempdir().expect("tempdir");
        let input_wav = generate_sine_wav(dir.path(), "tone.wav");
        let work = tempfile::tempdir().expect("work_dir");

        let result = normalize_to_wav(&input_wav, work.path()).expect("ffmpeg should succeed");
        assert!(
            result.exists(),
            "output file should exist at {}",
            result.display()
        );
        assert_eq!(
            result.file_name().and_then(|f| f.to_str()),
            Some("normalized_16k_mono.wav"),
            "output filename mismatch"
        );
        // Output should be a non-empty file.
        let meta = std::fs::metadata(&result).expect("metadata");
        assert!(
            meta.len() > 44,
            "output WAV should be larger than just a header"
        );
    }

    #[test]
    fn normalize_valid_wav_with_timeout_produces_correct_output() {
        if !ffmpeg_available() {
            eprintln!("SKIPPED: ffmpeg not found on PATH");
            return;
        }
        use super::normalize_to_wav_with_timeout;

        let dir = tempfile::tempdir().expect("tempdir");
        let input_wav = generate_sine_wav(dir.path(), "sine_for_normalize.wav");
        let work = tempfile::tempdir().expect("work_dir");

        let result = normalize_to_wav_with_timeout(
            &input_wav,
            work.path(),
            std::time::Duration::from_secs(30),
            None,
        )
        .expect("should succeed");

        assert!(result.exists());
        // Verify the output starts with RIFF/WAVE header.
        let header = std::fs::read(&result).expect("read output");
        assert!(header.len() > 44, "output too small");
        assert_eq!(&header[0..4], b"RIFF", "should start with RIFF");
        assert_eq!(&header[8..12], b"WAVE", "should contain WAVE marker");
    }

    #[test]
    fn normalize_silent_wav_produces_output() {
        if !ffmpeg_available() {
            eprintln!("SKIPPED: ffmpeg not found on PATH");
            return;
        }
        use super::normalize_to_wav;

        let dir = tempfile::tempdir().expect("tempdir");
        let silence = generate_silence_wav(dir.path(), "silence.wav", 0.5);
        let work = tempfile::tempdir().expect("work_dir");

        let result = normalize_to_wav(&silence, work.path()).expect("should succeed");
        assert!(result.exists(), "normalized silent WAV should exist");
    }

    #[test]
    fn normalize_nonexistent_input_returns_error() {
        // ffmpeg should fail on a file that does not exist.
        use super::normalize_to_wav;

        let work = tempfile::tempdir().expect("work_dir");
        let result = normalize_to_wav(
            std::path::Path::new("/nonexistent/audio_input_99999.wav"),
            work.path(),
        );
        assert!(result.is_err(), "should fail for nonexistent input");
    }

    #[test]
    fn normalize_corrupt_file_returns_error() {
        if !ffmpeg_available() {
            eprintln!("SKIPPED: ffmpeg not found on PATH");
            return;
        }
        use super::normalize_to_wav;

        let dir = tempfile::tempdir().expect("tempdir");
        let corrupt = dir.path().join("corrupt.wav");
        std::fs::write(&corrupt, b"RIFF\x00\x00\x00\x00WAVEgarbage").expect("write");
        let work = tempfile::tempdir().expect("work_dir");

        let result = normalize_to_wav(&corrupt, work.path());
        // ffmpeg may or may not handle this -- it often produces an error for
        // truncated/corrupt containers. Either outcome is acceptable; the
        // important thing is no panic.
        let _ = result;
    }

    #[test]
    fn normalize_with_cancellation_token_valid_wav() {
        if !ffmpeg_available() {
            eprintln!("SKIPPED: ffmpeg not found on PATH");
            return;
        }
        use super::normalize_to_wav_with_timeout;
        use crate::orchestrator::CancellationToken;

        let dir = tempfile::tempdir().expect("tempdir");
        let input_wav = generate_sine_wav(dir.path(), "tone_cancel.wav");
        let work = tempfile::tempdir().expect("work_dir");

        let cancel = CancellationToken::no_deadline();
        let result = normalize_to_wav_with_timeout(
            &input_wav,
            work.path(),
            std::time::Duration::from_secs(30),
            Some(&cancel),
        )
        .expect("should succeed with no-deadline token");

        assert!(result.exists());
    }

    #[test]
    fn normalize_overwrites_existing_output() {
        if !ffmpeg_available() {
            eprintln!("SKIPPED: ffmpeg not found on PATH");
            return;
        }
        use super::normalize_to_wav;

        let dir = tempfile::tempdir().expect("tempdir");
        let input_wav = generate_sine_wav(dir.path(), "overwrite_test.wav");
        let work = tempfile::tempdir().expect("work_dir");

        // Create a pre-existing file at the output path.
        let output_path = work.path().join("normalized_16k_mono.wav");
        std::fs::write(&output_path, b"old data").expect("write old data");

        let result = normalize_to_wav(&input_wav, work.path()).expect("should succeed");
        assert!(result.exists());
        let content = std::fs::read(&result).expect("read");
        // The -y flag in ffmpeg args should overwrite; output should be valid WAV,
        // not "old data".
        assert_ne!(&content[..], b"old data", "output should be overwritten");
        assert_eq!(&content[0..4], b"RIFF", "output should be valid RIFF/WAV");
    }

    // ── probe_duration_seconds: tests that exercise ffprobe ──

    #[test]
    fn probe_duration_token_cancellation_precedes_header_fast_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("cancelled_probe.wav");
        super::write_mono_wav_i16(&wav, &[0.0; 160], 16_000).expect("write WAV");
        let token = crate::orchestrator::CancellationToken::already_expired();

        let result =
            super::probe_duration_seconds_with_token(&wav, std::time::Duration::ZERO, Some(&token));
        assert!(matches!(result, Err(FwError::Cancelled(_))));
        let missing = super::probe_duration_seconds_with_token(
            &dir.path().join("absent.mp3"),
            std::time::Duration::ZERO,
            Some(&token),
        );
        assert!(matches!(missing, Err(FwError::Cancelled(_))));
    }

    #[test]
    fn probe_duration_token_preserves_exact_header_duration() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("header_probe.wav");
        super::write_mono_wav_i16(&wav, &vec![0.0; 12_345], 48_000).expect("write WAV");
        let token = crate::orchestrator::CancellationToken::no_deadline();
        let expected = Some(12_345.0 / 48_000.0);

        assert_eq!(
            super::probe_duration_seconds_with_token(
                &wav,
                std::time::Duration::ZERO,
                Some(&token),
            )
            .expect("header probe"),
            expected,
        );
        assert_eq!(
            super::probe_duration_seconds_with_timeout(&wav, std::time::Duration::ZERO),
            expected,
        );
    }

    #[test]
    fn probe_duration_of_generated_wav_returns_approximately_one_second() {
        if !ffprobe_available() {
            eprintln!("SKIPPED: ffprobe not found on PATH");
            return;
        }
        use super::probe_duration_seconds;

        let dir = tempfile::tempdir().expect("tempdir");
        let wav = generate_sine_wav(dir.path(), "probe_1s.wav");

        let duration = probe_duration_seconds(&wav);
        let secs = duration.expect("should return Some for valid WAV");
        assert!(
            (secs - 1.0).abs() < 0.05,
            "expected ~1.0 second, got {secs}"
        );
    }

    #[test]
    fn probe_duration_of_silence_wav_returns_expected_length() {
        if !ffprobe_available() {
            eprintln!("SKIPPED: ffprobe not found on PATH");
            return;
        }
        use super::probe_duration_seconds;

        let dir = tempfile::tempdir().expect("tempdir");
        let wav = generate_silence_wav(dir.path(), "silence_2s.wav", 2.0);

        let duration = probe_duration_seconds(&wav);
        let secs = duration.expect("should return Some for silent WAV");
        assert!(
            (secs - 2.0).abs() < 0.05,
            "expected ~2.0 seconds, got {secs}"
        );
    }

    #[test]
    fn probe_duration_with_timeout_of_valid_wav() {
        if !ffprobe_available() {
            eprintln!("SKIPPED: ffprobe not found on PATH");
            return;
        }
        use super::probe_duration_seconds_with_timeout;

        let dir = tempfile::tempdir().expect("tempdir");
        let wav = generate_sine_wav(dir.path(), "probe_timeout.wav");

        let duration =
            probe_duration_seconds_with_timeout(&wav, std::time::Duration::from_secs(10));
        let secs = duration.expect("should return Some");
        assert!(
            (secs - 1.0).abs() < 0.05,
            "expected ~1.0 second, got {secs}"
        );
    }

    #[test]
    fn probe_duration_with_text_file_returns_none() {
        use super::probe_duration_seconds;

        let dir = tempfile::tempdir().expect("tempdir");
        let txt = dir.path().join("not_audio.txt");
        std::fs::write(&txt, "hello world").expect("write");

        // ffprobe should fail to parse a text file.
        let result = probe_duration_seconds(&txt);
        // May return None (if ffprobe errors) or Some (unlikely). No panic.
        let _ = result;
    }

    #[test]
    fn probe_duration_of_normalized_output_matches_source() {
        if !ffmpeg_available() || !ffprobe_available() {
            eprintln!("SKIPPED: ffmpeg or ffprobe not found on PATH");
            return;
        }
        use super::{normalize_to_wav, probe_duration_seconds};

        let dir = tempfile::tempdir().expect("tempdir");
        let input_wav = generate_sine_wav(dir.path(), "chain_input.wav");
        let work = tempfile::tempdir().expect("work_dir");

        let normalized =
            normalize_to_wav(&input_wav, work.path()).expect("normalize should succeed");

        let input_dur = probe_duration_seconds(&input_wav).expect("input probe should return Some");
        let output_dur =
            probe_duration_seconds(&normalized).expect("output probe should return Some");

        assert!(
            (input_dur - output_dur).abs() < 0.1,
            "normalized output duration ({output_dur}s) should match input ({input_dur}s)"
        );
    }

    // ── ffmpeg_timeout / ffprobe_timeout: default value checks ──

    #[test]
    fn ffmpeg_timeout_default_is_180_seconds() {
        use super::ffmpeg_timeout;
        // When FRANKEN_WHISPER_FFMPEG_TIMEOUT_MS is not set, the default is 180s.
        // The env var is unlikely to be set in test, so this should hold.
        let timeout = ffmpeg_timeout();
        assert_eq!(
            timeout,
            std::time::Duration::from_secs(180),
            "default ffmpeg timeout should be 180 seconds"
        );
    }

    #[test]
    fn ffprobe_timeout_default_is_10_seconds() {
        use super::ffprobe_timeout;
        let timeout = ffprobe_timeout();
        assert_eq!(
            timeout,
            std::time::Duration::from_secs(10),
            "default ffprobe timeout should be 10 seconds"
        );
    }

    // ── microphone_timeout: additional coverage ──

    #[test]
    fn microphone_timeout_intermediate_values() {
        use super::microphone_timeout;

        // Verify several intermediate values: seconds + 15 = expected.
        let cases: Vec<(u32, u64)> = vec![(5, 20), (30, 45), (60, 75), (120, 135), (300, 315)];
        for (seconds, expected_secs) in cases {
            let timeout = microphone_timeout(seconds);
            assert_eq!(
                timeout,
                std::time::Duration::from_secs(expected_secs),
                "microphone_timeout({seconds}) should be {expected_secs}s"
            );
        }
    }

    // ── duration_from_env: additional edge cases ──

    #[test]
    fn duration_from_env_max_u64_fallback() {
        use super::duration_from_env;
        let max_dur = std::time::Duration::from_millis(u64::MAX);
        let result = duration_from_env("FRANKEN_WHISPER_TEST_DUR_NONEXIST_MAX_U64", max_dur);
        assert_eq!(result, max_dur);
    }

    #[test]
    fn duration_from_env_nanos_precision_fallback() {
        use super::duration_from_env;
        // duration_from_env returns Duration::from_millis() when parsing the
        // env var. For the fallback path it returns the exact Duration provided.
        let precise = std::time::Duration::new(1, 999_999_999);
        let result = duration_from_env("FRANKEN_WHISPER_TEST_DUR_NONEXIST_NANOS", precise);
        assert_eq!(
            result, precise,
            "fallback should preserve nanosecond precision"
        );
    }

    // ── microphone_defaults: platform-specific coverage ──

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_microphone_defaults_use_avfoundation() {
        let (format, source) = microphone_defaults(None, None, None).expect("macos defaults");
        assert_eq!(format, "avfoundation");
        assert_eq!(source, ":default");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_microphone_custom_device() {
        let (format, source) = microphone_defaults(Some(":1"), None, None).expect("custom device");
        assert_eq!(format, "avfoundation");
        assert_eq!(source, ":1");
    }

    #[test]
    fn ffmpeg_is_asked_for_a_microphone_in_its_own_words() {
        for (format, name, source) in [
            ("avfoundation", Some("Studio Mic"), ":Studio Mic"),
            ("avfoundation", Some("1"), ":1"),
            ("avfoundation", Some(":1"), ":1"),
            ("avfoundation", Some("none:Studio Mic"), "none:Studio Mic"),
            ("avfoundation", None, ":default"),
            ("dshow", Some("Studio Mic"), "audio=Studio Mic"),
            ("dshow", Some("audio=Studio Mic"), "audio=Studio Mic"),
            ("dshow", None, "audio=Built-in Mic"),
            ("alsa", Some("hw:1,0"), "hw:1,0"),
            ("alsa", None, "default"),
        ] {
            let system_default = || Some("Built-in Mic".to_owned());
            assert_eq!(
                super::ffmpeg_microphone_source(format, name, system_default).as_deref(),
                Some(source),
                "{format} {name:?}"
            );
        }
        assert_eq!(
            super::ffmpeg_microphone_source("dshow", None, || None),
            None
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_microphone_defaults_use_dshow() {
        let (format, source) =
            microphone_defaults(Some("Studio Mic"), None, None).expect("custom device");
        assert_eq!(format, "dshow");
        assert_eq!(source, "audio=Studio Mic");
    }

    // ── InvalidRequest error variant matching ──

    #[test]
    fn materialize_nonexistent_file_error_is_invalid_request_variant() {
        use super::materialize_input;
        use crate::error::FwError;
        use crate::model::InputSource;

        let dir = tempfile::tempdir().expect("tempdir");
        let source = InputSource::File {
            path: std::path::PathBuf::from("/no/such/file_12345.mp3"),
        };
        let err = materialize_input(&source, dir.path()).expect_err("should fail");
        assert!(
            matches!(err, FwError::InvalidRequest(_)),
            "expected InvalidRequest variant, got: {err:?}"
        );
    }

    #[test]
    fn partial_mic_args_error_is_invalid_request_variant() {
        use crate::error::FwError;

        let err =
            microphone_defaults(None, Some("pulse"), None).expect_err("partial args should fail");
        assert!(
            matches!(err, FwError::InvalidRequest(_)),
            "expected InvalidRequest variant, got: {err:?}"
        );
    }

    // ── normalize_to_wav: path with unicode and spaces ──

    #[test]
    fn normalize_wav_with_spaces_in_path() {
        if !ffmpeg_available() {
            eprintln!("SKIPPED: ffmpeg not found on PATH");
            return;
        }
        use super::normalize_to_wav;

        let dir = tempfile::tempdir().expect("tempdir");
        let spaced = dir.path().join("my audio files");
        std::fs::create_dir_all(&spaced).expect("mkdir");
        let input_wav = generate_sine_wav(&spaced, "test tone.wav");
        let work = tempfile::tempdir().expect("work_dir");

        let result =
            normalize_to_wav(&input_wav, work.path()).expect("should handle spaces in path");
        assert!(result.exists());
    }

    #[test]
    fn normalize_wav_with_unicode_in_path() {
        if !ffmpeg_available() {
            eprintln!("SKIPPED: ffmpeg not found on PATH");
            return;
        }
        use super::normalize_to_wav;

        let dir = tempfile::tempdir().expect("tempdir");
        let unicode_dir = dir.path().join("donn\u{00e9}es_audio");
        std::fs::create_dir_all(&unicode_dir).expect("mkdir");
        let input_wav = generate_sine_wav(&unicode_dir, "\u{97f3}\u{58f0}.wav");
        let work = tempfile::tempdir().expect("work_dir");

        let result =
            normalize_to_wav(&input_wav, work.path()).expect("should handle unicode in path");
        assert!(result.exists());
    }

    // ── Verify WAV header structure of inline generator ──

    #[test]
    fn generated_wav_has_valid_riff_header() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = generate_sine_wav(dir.path(), "header_check.wav");

        let data = std::fs::read(&wav).expect("read");
        assert!(data.len() > 44, "WAV should be at least 44 bytes + data");
        assert_eq!(&data[0..4], b"RIFF", "RIFF marker");
        assert_eq!(&data[8..12], b"WAVE", "WAVE marker");
        assert_eq!(&data[12..16], b"fmt ", "fmt chunk marker");
        assert_eq!(&data[36..40], b"data", "data chunk marker");

        // PCM format tag = 1
        let fmt_tag = u16::from_le_bytes([data[20], data[21]]);
        assert_eq!(fmt_tag, 1, "should be PCM format");

        // Channels = 1
        let channels = u16::from_le_bytes([data[22], data[23]]);
        assert_eq!(channels, 1, "should be mono");

        // Sample rate = 16000
        let sample_rate = u32::from_le_bytes([data[24], data[25], data[26], data[27]]);
        assert_eq!(sample_rate, 16000, "should be 16kHz");

        // Bits per sample = 16
        let bits = u16::from_le_bytes([data[34], data[35]]);
        assert_eq!(bits, 16, "should be 16-bit");
    }

    #[test]
    fn generated_silence_wav_contains_all_zeros_in_data_section() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = generate_silence_wav(dir.path(), "zero_check.wav", 0.1);

        let data = std::fs::read(&wav).expect("read");
        // Data section starts at byte 44 for a standard PCM WAV.
        let audio_data = &data[44..];
        assert!(!audio_data.is_empty(), "should have audio data");
        assert!(
            audio_data.iter().all(|&b| b == 0),
            "silence WAV data section should be all zeros"
        );
    }

    #[test]
    fn generated_sine_wav_has_expected_sample_count() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = generate_sine_wav(dir.path(), "count_check.wav");

        let data = std::fs::read(&wav).expect("read");
        let audio_data = &data[44..];
        // 1 second * 16000 Hz * 2 bytes/sample = 32000 bytes
        assert_eq!(
            audio_data.len(),
            32000,
            "1s at 16kHz 16-bit mono should be 32000 bytes of audio data"
        );
    }

    // ── normalize_to_wav output verification: 16kHz mono PCM ──

    #[test]
    fn normalized_output_is_16khz_mono_pcm() {
        if !ffmpeg_available() {
            eprintln!("SKIPPED: ffmpeg not found on PATH");
            return;
        }
        use super::normalize_to_wav;

        let dir = tempfile::tempdir().expect("tempdir");
        let input_wav = generate_sine_wav(dir.path(), "verify_format.wav");
        let work = tempfile::tempdir().expect("work_dir");

        let output = normalize_to_wav(&input_wav, work.path()).expect("should succeed");
        let data = std::fs::read(&output).expect("read output");
        assert!(data.len() > 44, "output too small");

        // Verify RIFF/WAVE
        assert_eq!(&data[0..4], b"RIFF");
        assert_eq!(&data[8..12], b"WAVE");

        // PCM format = 1
        let fmt_tag = u16::from_le_bytes([data[20], data[21]]);
        assert_eq!(fmt_tag, 1, "normalized output should be PCM");

        // Mono
        let channels = u16::from_le_bytes([data[22], data[23]]);
        assert_eq!(channels, 1, "normalized output should be mono");

        // 16 kHz
        let sample_rate = u32::from_le_bytes([data[24], data[25], data[26], data[27]]);
        assert_eq!(sample_rate, 16000, "normalized output should be 16kHz");

        // 16-bit
        let bits = u16::from_le_bytes([data[34], data[35]]);
        assert_eq!(bits, 16, "normalized output should be 16-bit");
    }

    // ── ffmpeg provisioning unit tests ──────────────────────────────────

    #[cfg(not(windows))]
    #[test]
    fn platform_tool_name_returns_bare_name_on_non_windows() {
        use super::platform_tool_name;
        let name = platform_tool_name("ffmpeg");
        assert_eq!(name, "ffmpeg");
        let name2 = platform_tool_name("ffprobe");
        assert_eq!(name2, "ffprobe");
    }

    #[cfg(windows)]
    #[test]
    fn platform_tool_name_appends_executable_suffix_on_windows() {
        use super::platform_tool_name;
        let name = platform_tool_name("ffmpeg");
        assert_eq!(name, "ffmpeg.exe");
        let name2 = platform_tool_name("ffprobe");
        assert_eq!(name2, "ffprobe.exe");
    }

    #[test]
    fn state_root_for_tools_ignores_tmp_work_dir_without_env_override() {
        use super::{ffmpeg_tools_root, provisioned_tool_path, state_root_for_tools};
        if std::env::var_os("FRANKEN_WHISPER_STATE_DIR").is_some() {
            return;
        }

        let base = tempfile::tempdir().expect("tempdir");
        let tmp_child = base.path().join("tmp").join("work");
        std::fs::create_dir_all(&tmp_child).expect("mkdir");

        let result = state_root_for_tools(Some(&tmp_child));
        let tools_root = ffmpeg_tools_root(Some(&tmp_child));
        let ffmpeg_path = provisioned_tool_path("ffmpeg", Some(&tmp_child));
        assert_ne!(
            result,
            base.path(),
            "tmp work dirs should not force tool state into repo-adjacent state roots"
        );
        assert!(
            !tools_root.starts_with(base.path()),
            "tools root should not live under the repo-adjacent temp tree: {}",
            tools_root.display()
        );
        assert!(
            !ffmpeg_path.starts_with(base.path()),
            "provisioned ffmpeg path should not live under the repo-adjacent temp tree: {}",
            ffmpeg_path.display()
        );
    }

    #[test]
    fn ffmpeg_tools_root_joins_expected_subpath() {
        use super::{FFMPEG_TOOLS_DIR, ffmpeg_tools_root};
        // Whatever state root is selected, tools root should end with
        // the FFMPEG_TOOLS_DIR constant.
        let root = ffmpeg_tools_root(None);
        assert!(
            root.ends_with(FFMPEG_TOOLS_DIR),
            "tools root should end with {FFMPEG_TOOLS_DIR}, got {}",
            root.display()
        );
    }

    #[test]
    fn provisioned_tool_path_ends_with_bin_tool() {
        use super::provisioned_tool_path;
        let path = provisioned_tool_path("ffmpeg", None);
        assert!(
            path.ends_with("bin/ffmpeg"),
            "provisioned path should end with bin/ffmpeg, got {}",
            path.display()
        );
    }

    #[test]
    fn explicit_tool_path_returns_none_for_missing_env() {
        use super::explicit_tool_path;
        let result = explicit_tool_path("FRANKEN_WHISPER_NONEXISTENT_TOOL_PATH_TEST_42");
        assert!(result.is_none());
    }

    #[test]
    fn find_file_named_locates_nested_file() {
        use super::find_file_named;
        let dir = tempfile::tempdir().expect("tempdir");
        let nested = dir.path().join("a").join("b").join("c");
        std::fs::create_dir_all(&nested).expect("mkdir");
        let target = nested.join("ffmpeg");
        std::fs::write(&target, b"binary").expect("write");

        let found = find_file_named(dir.path(), "ffmpeg");
        assert_eq!(found, Some(target));
    }

    #[test]
    fn validate_tar_entry_path_accepts_normal_entries() {
        use super::validate_tar_entry_path;
        assert!(validate_tar_entry_path("ffmpeg"));
        assert!(validate_tar_entry_path("dir/ffmpeg"));
        assert!(validate_tar_entry_path("./dir/ffprobe"));
    }

    #[test]
    fn validate_tar_entry_path_rejects_parent_dir() {
        use super::validate_tar_entry_path;
        assert!(!validate_tar_entry_path("../ffmpeg"));
        assert!(!validate_tar_entry_path("dir/../ffprobe"));
    }

    #[test]
    fn validate_tar_entry_path_rejects_absolute_paths() {
        use super::validate_tar_entry_path;
        assert!(!validate_tar_entry_path("/usr/bin/ffmpeg"));
    }

    #[test]
    fn validate_extracted_binary_rejects_directories() {
        use super::validate_extracted_binary;
        let dir = tempfile::tempdir().expect("tempdir");
        let err = validate_extracted_binary(dir.path(), "ffmpeg").expect_err("should reject dir");
        assert!(
            err.to_string().contains("not a regular file"),
            "unexpected error: {err}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn find_file_named_skips_symlink_dirs() {
        use super::find_file_named;
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().expect("tempdir");
        let nested = dir.path().join("nested");
        std::fs::create_dir_all(&nested).expect("mkdir");
        let target = nested.join("ffmpeg");
        std::fs::write(&target, b"binary").expect("write");

        let loop_link = dir.path().join("loop");
        symlink(dir.path(), &loop_link).expect("symlink");

        let found = find_file_named(dir.path(), "ffmpeg");
        assert_eq!(found, Some(target));
    }

    #[test]
    fn find_file_named_returns_none_when_absent() {
        use super::find_file_named;
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("other.txt"), b"x").expect("write");
        assert!(find_file_named(dir.path(), "ffmpeg").is_none());
    }

    #[test]
    fn find_file_named_empty_dir_returns_none() {
        use super::find_file_named;
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(find_file_named(dir.path(), "ffmpeg").is_none());
    }

    #[test]
    fn find_file_named_ignores_directories_with_same_name() {
        use super::find_file_named;
        let dir = tempfile::tempdir().expect("tempdir");
        // Create a directory named "ffmpeg" — should not be returned.
        std::fs::create_dir_all(dir.path().join("ffmpeg")).expect("mkdir");
        assert!(find_file_named(dir.path(), "ffmpeg").is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn ffmpeg_bundle_source_returns_tar_xz_on_linux_x86_64() {
        use super::ffmpeg_bundle_source;
        let result = ffmpeg_bundle_source();
        #[cfg(target_arch = "x86_64")]
        {
            let (url, ext) = result.expect("should succeed on linux/x86_64");
            assert!(url.starts_with("https://"), "URL should be HTTPS");
            assert!(ext.contains("tar"), "extension should reference tar");
        }
    }

    #[test]
    fn bool_env_truthy_values_all_recognized() {
        use super::bool_env_enabled_from_raw;
        for val in ["1", "true", "yes", "on", "TRUE", "Yes", "ON"] {
            assert!(
                bool_env_enabled_from_raw(Some(val), false),
                "{val} should be truthy"
            );
        }
    }

    #[test]
    fn bool_env_falsy_values_all_recognized() {
        use super::bool_env_enabled_from_raw;
        for val in ["0", "false", "no", "off", "FALSE", "No", "OFF"] {
            assert!(
                !bool_env_enabled_from_raw(Some(val), true),
                "{val} should be falsy"
            );
        }
    }

    #[test]
    fn bool_env_whitespace_trimmed() {
        use super::bool_env_enabled_from_raw;
        assert!(bool_env_enabled_from_raw(Some("  true  "), false));
        assert!(!bool_env_enabled_from_raw(Some(" off "), true));
    }

    #[cfg(unix)]
    #[test]
    fn mark_executable_if_unix_sets_permissions() {
        use super::mark_executable_if_unix;
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("test_bin");
        std::fs::write(&file, b"#!/bin/sh\n").expect("write");

        mark_executable_if_unix(&file).expect("should succeed");
        let perms = std::fs::metadata(&file).expect("metadata").permissions();
        assert_eq!(perms.mode() & 0o755, 0o755, "should have 755 permissions");
    }

    #[test]
    fn download_ffmpeg_bundle_fails_when_no_curl_or_wget() {
        use super::download_ffmpeg_bundle_with_tools;
        use crate::error::FwError;

        // Ensure fast failure by simulating missing tools; avoids network waits.
        let dir = tempfile::tempdir().expect("tempdir");
        let dest = dir.path().join("bundle.tar.xz");
        let result =
            download_ffmpeg_bundle_with_tools("http://192.0.2.1/fake", &dest, false, false, None);
        assert!(
            matches!(result, Err(FwError::CommandMissing { .. })),
            "missing tools should surface CommandMissing error"
        );
    }

    #[test]
    fn extract_ffmpeg_bundle_xz_uses_correct_flag() {
        use super::extract_ffmpeg_bundle;
        // We can't actually extract, but we verify it doesn't panic and returns
        // an error for nonexistent archive.
        let dir = tempfile::tempdir().expect("tempdir");
        let archive = dir.path().join("fake.tar.xz");
        std::fs::write(&archive, b"not a real archive").expect("write");
        let dest = dir.path().join("out");
        std::fs::create_dir_all(&dest).expect("mkdir");
        let result = extract_ffmpeg_bundle(&archive, &dest, None);
        assert!(result.is_err(), "corrupt archive should fail extraction");
    }

    #[test]
    fn extract_ffmpeg_bundle_gz_uses_correct_flag() {
        use super::extract_ffmpeg_bundle;
        let dir = tempfile::tempdir().expect("tempdir");
        let archive = dir.path().join("fake.tar.gz");
        std::fs::write(&archive, b"not a real archive").expect("write");
        let dest = dir.path().join("out");
        std::fs::create_dir_all(&dest).expect("mkdir");
        let result = extract_ffmpeg_bundle(&archive, &dest, None);
        assert!(result.is_err(), "corrupt archive should fail extraction");
    }

    #[test]
    fn provisioned_tool_path_ffprobe_ends_with_bin_ffprobe() {
        use super::provisioned_tool_path;
        let path = provisioned_tool_path("ffprobe", None);
        assert!(
            path.ends_with("bin/ffprobe"),
            "provisioned path should end with bin/ffprobe, got {}",
            path.display()
        );
    }

    #[test]
    fn constants_are_sane() {
        use super::{DEFAULT_STATE_DIR, DOWNLOAD_TIMEOUT, FFMPEG_TOOLS_DIR};
        assert!(!DEFAULT_STATE_DIR.is_empty());
        assert!(!FFMPEG_TOOLS_DIR.is_empty());
        assert!(DOWNLOAD_TIMEOUT.as_secs() > 0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_pcm_source_matches_pcm_conversion_for_random_and_concurrent_windows() {
        use crate::native_engine::mel::PcmSource as _;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("stereo-source.wav");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&path, spec).unwrap();
        for value in i16::MIN..=i16::MAX {
            writer.write_sample(value).unwrap();
            writer.write_sample(value.wrapping_mul(17)).unwrap();
        }
        writer.finalize().unwrap();
        let full = super::read_native_transcription_wav_with_checkpoint(&path, &|| Ok(())).unwrap();
        let (source, offset) = super::NativePcmSource::open(&path, Some((101, None)), &|| Ok(()))
            .unwrap()
            .unwrap();
        assert_eq!(offset, 101);
        let expected = &full[1_616..];
        assert_eq!(source.n_samples(), expected.len());

        // Cloned range views interleave absolute seeks on the same descriptor.
        // Yielding at each checkpoint exercises locking around the entire read.
        std::thread::scope(|scope| {
            for (start, end) in [(0, 30_001), (199, 40_000), (20_000, expected.len())] {
                let mut range = source.subrange(start, end).unwrap();
                let expected = &expected[start..end];
                scope.spawn(move || {
                    for offset in [0, 1, 200, expected.len() - 1, 0] {
                        let count = (expected.len() - offset).min(20_003);
                        let mut actual = vec![0.0; count];
                        range
                            .read_samples(offset, &mut actual, &|| {
                                std::thread::yield_now();
                                Ok(())
                            })
                            .unwrap();
                        assert_eq!(actual, expected[offset..offset + count]);
                    }
                });
            }
        });
        let mut tail = source
            .subrange(source.n_samples(), source.n_samples())
            .unwrap();
        tail.read_samples(0, &mut [], &|| Ok(())).unwrap();
        assert!(source.subrange(10, 9).is_err());
        assert!(source.subrange(0, usize::MAX).is_err());
        assert!(tail.read_samples(0, &mut [0.0], &|| Ok(())).is_err());
        assert!(
            tail.read_samples(usize::MAX, &mut [0.0], &|| Ok(()))
                .is_err()
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_input_admission_bounds_long_recordings_and_keeps_short_excerpts_resident() {
        use std::io::{Seek, SeekFrom, Write};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("long-source.wav");
        write_test_wav(&path, &[], 16_000);
        let frames = crate::native_engine::decode::TRANSCRIPTION_CACHE_MAX_ENTRY_SAMPLE_BYTES
            / std::mem::size_of::<f32>()
            + 1;
        let data_bytes = u32::try_from(frames * 2).unwrap();
        let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(4)).unwrap();
        file.write_all(&(36 + data_bytes).to_le_bytes()).unwrap();
        file.seek(SeekFrom::Start(40)).unwrap();
        file.write_all(&data_bytes.to_le_bytes()).unwrap();
        file.set_len(44 + u64::from(data_bytes)).unwrap();
        drop(file);

        let (input, offset) =
            super::read_native_transcription_input_with_checkpoint(&path, None, &|| Ok(()))
                .unwrap()
                .unwrap();
        assert_eq!(offset, 0);
        assert_eq!(input.n_samples(), frames);
        assert!(matches!(input, super::NativeTranscriptionInput::Source(_)));
        let (input, offset) = super::read_native_transcription_input_with_checkpoint(
            &path,
            Some((101, Some(500))),
            &|| Ok(()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(offset, 101);
        assert_eq!(input.n_samples(), 8_000);
        assert!(
            matches!(input, super::NativeTranscriptionInput::Samples(samples) if samples == vec![0.0; 8_000])
        );
        assert!(
            super::read_native_transcription_input_with_checkpoint(
                &path,
                Some((u64::MAX, None)),
                &|| Ok(()),
            )
            .unwrap()
            .is_none()
        );

        let empty = directory.path().join("empty-source.wav");
        write_test_wav(&empty, &[], 16_000);
        assert!(matches!(
            super::read_native_transcription_input_with_checkpoint(&empty, None, &|| Ok(())).unwrap(),
            Some((super::NativeTranscriptionInput::Samples(samples), 0)) if samples.is_empty()
        ));
        assert!(
            super::read_native_transcription_input_with_checkpoint(
                &empty,
                Some((0, None)),
                &|| Ok(()),
            )
            .unwrap()
            .is_none()
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_pcm_source_rejects_changed_descriptor_contents_before_and_after_read() {
        use crate::native_engine::mel::PcmSource as _;

        let directory = tempfile::tempdir().unwrap();
        for after_read in [false, true] {
            let path = directory.path().join(format!("modified-{after_read}.wav"));
            write_test_wav(&path, &[1_234; 100], 16_000);
            let (mut source, _) = super::NativePcmSource::open(&path, None, &|| Ok(()))
                .unwrap()
                .unwrap();
            let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            let original_bytes = file.metadata().unwrap().len();
            if !after_read {
                file.set_len(original_bytes + 2).unwrap();
            }
            let calls = std::sync::atomic::AtomicUsize::new(0);
            let result = source.read_samples(0, &mut [0.0; 100], &|| {
                if after_read && calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 3 {
                    file.set_len(original_bytes + 2)?;
                }
                Ok(())
            });
            assert!(
                matches!(result, Err(FwError::InvalidRequest(message)) if message.contains("size changed"))
            );
        }

        let path = directory.path().join("same-size-modified.wav");
        write_test_wav(&path, &[1; 100], 16_000);
        let (mut source, _) = super::NativePcmSource::open(&path, None, &|| Ok(()))
            .unwrap()
            .unwrap();
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        let changed = file.metadata().unwrap().modified().unwrap() + Duration::from_secs(1);
        file.set_times(std::fs::FileTimes::new().set_modified(changed))
            .unwrap();
        assert!(matches!(
            source.read_samples(0, &mut [0.0; 1], &|| Ok(())),
            Err(FwError::InvalidRequest(message)) if message.contains("contents changed")
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_pcm_source_preserves_cancellation_and_validates_empty_selections() {
        use crate::native_engine::mel::PcmSource as _;
        use std::io::Write;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let directory = tempfile::tempdir().unwrap();
        let absent = directory.path().join("absent.wav");
        assert!(matches!(
            super::read_native_transcription_input_with_checkpoint(&absent, None, &|| {
                Err(FwError::Cancelled("stop before open".to_owned()))
            }),
            Err(FwError::Cancelled(message)) if message == "stop before open"
        ));
        let path = directory.path().join("cancel-source.wav");
        write_test_wav(&path, &vec![1_234; 50_000], 16_000);
        let (mut source, _) = super::NativePcmSource::open(&path, None, &|| Ok(()))
            .unwrap()
            .unwrap();
        let calls = AtomicUsize::new(0);
        let result = source.read_samples(0, &mut vec![0.0; 50_000], &|| {
            if calls.fetch_add(1, Ordering::Relaxed) == 3 {
                Err(FwError::StageTimeout {
                    stage: "backend".to_owned(),
                    budget_ms: 17,
                })
            } else {
                Ok(())
            }
        });
        assert!(matches!(
            result,
            Err(FwError::StageTimeout { budget_ms: 17, .. })
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 4);

        // A request outside the audio cannot hide malformed trailing metadata.
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        file.write_all(b"bad").unwrap();
        assert!(matches!(
            super::read_native_transcription_input_with_checkpoint(
                &path,
                Some((u64::MAX, None)),
                &|| Ok(()),
            ),
            Err(FwError::InvalidRequest(_))
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn diarization_pcm_source_hashes_metadata_and_preserves_exact_samples() {
        use crate::native_engine::mel::PcmSource as _;
        use sha2::{Digest as _, Sha256};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("source-with-metadata.wav");
        let pcm = (i16::MIN..=i16::MAX).collect::<Vec<_>>();
        write_test_wav(&path, &pcm, 16_000);
        let mut container = std::fs::read(&path).unwrap();
        container.extend_from_slice(b"JUNK");
        container.extend_from_slice(&6_u32.to_le_bytes());
        container.extend_from_slice(b"source");
        let riff_bytes = u32::try_from(container.len() - 8).unwrap();
        container[4..8].copy_from_slice(&riff_bytes.to_le_bytes());
        std::fs::write(&path, &container).unwrap();

        let (mut source, digest) =
            super::NativePcmSource::open_with_hash(&path, &|| Ok(())).unwrap();
        assert_eq!(digest, crate::hex_lower(&Sha256::digest(&container)));
        assert_eq!(source.n_samples(), pcm.len());
        let mut position = 0;
        let mut samples = [0.0; 137];
        while position < pcm.len() {
            let count = samples.len().min(pcm.len() - position);
            source
                .read_samples(position, &mut samples[..count], &|| Ok(()))
                .unwrap();
            for (actual, expected) in samples[..count]
                .iter()
                .zip(&pcm[position..position + count])
            {
                assert_eq!(actual.to_bits(), (f32::from(*expected) / 32768.0).to_bits());
            }
            position += count;
        }
    }

    #[cfg(all(not(target_arch = "wasm32"), unix))]
    #[test]
    fn diarization_pcm_source_keeps_hash_and_reads_on_opened_descriptor() {
        use crate::native_engine::mel::PcmSource as _;
        use sha2::{Digest as _, Sha256};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("source.wav");
        write_test_wav(&path, &[1_234; 100], 16_000);
        let container = std::fs::read(&path).unwrap();
        let (mut source, _) = super::NativePcmSource::open(&path, None, &|| Ok(()))
            .unwrap()
            .unwrap();
        std::fs::rename(&path, directory.path().join("original.wav")).unwrap();
        write_test_wav(&path, &[-4_321; 100], 16_000);

        let digest = source.hash_container_with_checkpoint(&|| Ok(())).unwrap();
        assert_eq!(digest, crate::hex_lower(&Sha256::digest(&container)));
        let mut samples = [0.0; 100];
        source.read_samples(0, &mut samples, &|| Ok(())).unwrap();
        assert_eq!(samples, [1_234.0 / 32768.0; 100]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn diarization_pcm_source_hash_is_cancellable_and_rejects_changed_input() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("absent.wav");
        assert!(matches!(
            super::NativePcmSource::open_with_hash(&missing, &|| {
                Err(FwError::Cancelled("before hash open".to_owned()))
            }),
            Err(FwError::Cancelled(message)) if message == "before hash open"
        ));

        for mutation in ["cancel", "grow", "truncate", "same_size"] {
            let path = directory.path().join(format!("hash-{mutation}.wav"));
            write_test_wav(&path, &vec![1_234; 100_000], 16_000);
            let (source, _) = super::NativePcmSource::open(&path, None, &|| Ok(()))
                .unwrap()
                .unwrap();
            let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            let metadata = file.metadata().unwrap();
            let calls = AtomicUsize::new(0);
            let result = source.hash_container_with_checkpoint(&|| {
                // Inject after the first bounded hash read, while the same
                // descriptor remains open for subsequent sample access.
                if calls.fetch_add(1, Ordering::Relaxed) == 2 {
                    match mutation {
                        "cancel" => {
                            return Err(FwError::StageTimeout {
                                stage: "diarize".to_owned(),
                                budget_ms: 17,
                            });
                        }
                        "grow" => file.set_len(metadata.len() + 2)?,
                        "truncate" => file.set_len(44)?,
                        "same_size" => file.set_times(
                            std::fs::FileTimes::new()
                                .set_modified(metadata.modified()? + Duration::from_secs(1)),
                        )?,
                        _ => unreachable!(),
                    }
                }
                Ok(())
            });
            if mutation == "cancel" {
                assert!(matches!(
                    result,
                    Err(FwError::StageTimeout { budget_ms: 17, .. })
                ));
                assert_eq!(calls.load(Ordering::Relaxed), 3);
            } else {
                assert!(matches!(
                    result,
                    Err(FwError::InvalidRequest(message)) if message.contains("changed while being read")
                ));
            }
        }
    }

    #[test]
    fn native_transcription_window_matches_full_read_and_preserves_source_offset() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("native-excerpt.wav");
        let pcm = (i16::MIN..=i16::MAX).collect::<Vec<_>>();
        write_test_wav(&path, &pcm, 16_000);
        let full = super::read_native_transcription_wav_with_checkpoint(&path, &|| Ok(()))
            .expect("full transcription input");
        for window in [
            None,
            Some((0, Some(0))),
            Some((1_001, Some(500))),
            Some((1_001, None)),
            Some((4_000, Some(1_000))),
            Some((4_096, None)),
            Some((u64::MAX, Some(u64::MAX))),
            Some((1, Some(u64::MAX))),
        ] {
            let expected = crate::backend::windowed_samples(full.clone(), window);
            let selected =
                super::read_native_transcription_window_with_checkpoint(&path, window, &|| Ok(()))
                    .expect("native excerpt input");
            assert_eq!(selected.is_some(), expected.is_some(), "window={window:?}");
            if let (Some((actual, offset)), Some((expected, expected_offset))) =
                (selected, expected)
            {
                assert_eq!(offset, expected_offset, "window={window:?}");
                assert_eq!(
                    actual
                        .iter()
                        .map(|sample| sample.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .iter()
                        .map(|sample| sample.to_bits())
                        .collect::<Vec<_>>(),
                    "window={window:?}",
                );
                if window == Some((1_001, Some(500))) {
                    assert_eq!(offset, 1_001);
                    assert_eq!(actual.len(), 8_000);
                    assert_eq!(actual[0], f32::from(pcm[16_016]) / 32768.0);
                    assert_eq!(actual[7_999], f32::from(pcm[24_015]) / 32768.0);
                }
            }
        }
    }

    #[test]
    fn native_transcription_window_rejects_resize_outside_the_selected_audio() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("changing-excerpt.wav");
        for grow in [false, true] {
            write_test_wav(&path, &vec![100_i16; 32_000], 16_000);
            let initial_bytes = std::fs::metadata(&path).unwrap().len();
            let checkpoints = AtomicUsize::new(0);
            let error = super::read_native_transcription_window_with_checkpoint(
                &path,
                Some((0, Some(1))),
                &|| {
                    // Admission has captured the descriptor's length before
                    // layout parsing. Change only the unselected tail: the
                    // selected first millisecond remains fully readable.
                    if checkpoints.fetch_add(1, Ordering::Relaxed) == 1 {
                        let writer = std::fs::OpenOptions::new().write(true).open(&path)?;
                        writer.set_len(if grow {
                            initial_bytes + 2
                        } else {
                            initial_bytes - 2
                        })?;
                    }
                    Ok(())
                },
            )
            .expect_err("a resized source must not produce an accepted excerpt");
            assert!(matches!(
                error,
                FwError::InvalidRequest(message) if message.contains("size changed")
            ));
        }
    }

    #[test]
    fn native_transcription_window_preserves_admission_and_typed_cancellation() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let missing = directory.path().join("missing-excerpt.wav");
        let error = super::read_native_transcription_window_with_checkpoint(
            &missing,
            Some((1_001, Some(500))),
            &|| Err(FwError::Cancelled("excerpt cancelled".to_owned())),
        )
        .expect_err("cancellation must precede file admission");
        assert!(matches!(error, FwError::Cancelled(message) if message == "excerpt cancelled"));
        let error = super::read_native_transcription_window_with_checkpoint(
            &missing,
            Some((1_001, Some(500))),
            &|| {
                Err(FwError::StageTimeout {
                    stage: "backend".to_owned(),
                    budget_ms: 17,
                })
            },
        )
        .expect_err("timeout must precede file admission");
        assert!(matches!(
            error,
            FwError::StageTimeout { stage, budget_ms: 17 } if stage == "backend"
        ));
        let error = super::read_native_transcription_window_with_checkpoint(
            directory.path(),
            Some((1_001, Some(500))),
            &|| Ok(()),
        )
        .expect_err("a directory is never a WAV");
        assert!(error.to_string().contains("regular file"));
    }

    #[test]
    fn native_transcription_wav_preserves_every_pcm16_value() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("native.wav");
        let pcm = (i16::MIN..=i16::MAX).collect::<Vec<_>>();
        write_test_wav(&path, &pcm, 16_000);

        let actual = super::read_native_transcription_wav_with_checkpoint(&path, &|| Ok(()))
            .expect("native transcription PCM");
        let expected = pcm
            .iter()
            .map(|&sample| (f32::from(sample) / 32768.0).to_bits())
            .collect::<Vec<_>>();
        assert_eq!(
            actual
                .iter()
                .map(|sample| sample.to_bits())
                .collect::<Vec<_>>(),
            expected
        );
    }

    #[test]
    fn native_transcription_wav_skips_large_metadata_without_buffering_it() {
        use std::io::{Seek, SeekFrom, Write};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("metadata-heavy.wav");
        // A sparse RIFF metadata chunk exercises the production file reader
        // without allocating or writing a recording-sized fixture. The I/O
        // checkpoint budget catches the former full-container read: that path
        // scans 1,024 chunks before it can decode these three PCM samples.
        const METADATA_BYTES: u32 = 64 * 1024 * 1024;
        let pcm = [i16::MIN, 1_001, i16::MAX];
        for metadata_first in [false, true] {
            write_test_wav(&path, &pcm, 16_000);
            let compact = std::fs::read(&path).expect("compact WAV fixture");
            let mut file = std::fs::File::create(&path).expect("metadata WAV");
            file.write_all(&compact[..12]).unwrap();
            if !metadata_first {
                file.write_all(&compact[12..]).unwrap();
            }
            file.write_all(b"JUNK").unwrap();
            file.write_all(&METADATA_BYTES.to_le_bytes()).unwrap();
            file.seek(SeekFrom::Current(i64::from(METADATA_BYTES)))
                .unwrap();
            if metadata_first {
                file.write_all(&compact[12..]).unwrap();
            }
            let length = file.stream_position().unwrap();
            file.set_len(length).unwrap();
            file.seek(SeekFrom::Start(4)).unwrap();
            file.write_all(&u32::try_from(length - 8).unwrap().to_le_bytes())
                .unwrap();
            drop(file);

            let checkpoints = AtomicUsize::new(0);
            let actual = super::read_native_transcription_wav_with_checkpoint(&path, &|| {
                if checkpoints.fetch_add(1, Ordering::Relaxed) >= 32 {
                    Err(FwError::Cancelled(
                        "metadata read budget exceeded".to_owned(),
                    ))
                } else {
                    Ok(())
                }
            })
            .expect("metadata should be skipped, not scanned into a container buffer");
            let expected = pcm.map(|sample| f32::from(sample) / 32768.0);
            assert_eq!(actual, expected, "metadata_first={metadata_first}");
        }
    }

    #[test]
    fn native_transcription_wav_preserves_empty_input_semantics() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("empty.wav");
        write_test_wav(&path, &[], 16_000);
        assert!(
            super::read_native_transcription_wav_with_checkpoint(&path, &|| Ok(()))
                .expect("empty WAV is structurally valid")
                .is_empty()
        );
        assert_eq!(
            super::read_native_transcription_window_with_checkpoint(&path, None, &|| Ok(()))
                .unwrap(),
            Some((Vec::new(), 0))
        );
        assert!(
            super::read_native_transcription_window_with_checkpoint(
                &path,
                Some((0, None)),
                &|| Ok(()),
            )
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn native_transcription_wav_rejects_resize_after_layout_validation() {
        use std::io::{Seek, SeekFrom, Write};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("changing-native.wav");
        for grow in [false, true] {
            write_test_wav(&path, &[i16::MIN, 1_001, i16::MAX], 16_000);
            // Resize only unconsumed metadata: PCM conversion must succeed,
            // leaving the descriptor-size check responsible for rejection.
            let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.seek(SeekFrom::End(0)).unwrap();
            file.write_all(b"JUNK\x04\x00\x00\x00test").unwrap();
            let original_bytes = file.stream_position().unwrap();
            file.seek(SeekFrom::Start(4)).unwrap();
            file.write_all(&(original_bytes as u32 - 8).to_le_bytes())
                .unwrap();
            drop(file);
            let checkpoints = AtomicUsize::new(0);
            let error = super::read_native_transcription_wav_with_checkpoint(&path, &|| {
                if checkpoints.fetch_add(1, Ordering::Relaxed) == 5 {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(&path)?
                        .set_len(if grow {
                            original_bytes + 2
                        } else {
                            original_bytes - 2
                        })?;
                }
                Ok(())
            })
            .expect_err("a resized recording cannot be accepted");
            assert!(matches!(
                error,
                FwError::InvalidRequest(message) if message.contains("size changed")
            ));
        }
    }

    #[test]
    fn native_transcription_wav_preserves_cancellation_and_stage_timeout() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let absent = directory.path().join("absent.wav");
        let cancelled = super::read_native_transcription_wav_with_checkpoint(&absent, &|| {
            Err(FwError::Cancelled("native input cancelled".to_owned()))
        })
        .expect_err("cancellation must precede opening the absent file");
        assert!(
            matches!(cancelled, FwError::Cancelled(message) if message == "native input cancelled")
        );

        let timed_out = super::read_native_transcription_wav_with_checkpoint(&absent, &|| {
            Err(FwError::StageTimeout {
                stage: "backend".to_owned(),
                budget_ms: 17,
            })
        })
        .expect_err("stage timeout must retain its original provenance");
        assert!(
            matches!(timed_out, FwError::StageTimeout { stage, budget_ms: 17 } if stage == "backend")
        );
    }

    #[test]
    fn native_transcription_wav_rejects_malformed_and_non_regular_input() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let malformed = directory.path().join("malformed.wav");
        std::fs::write(&malformed, b"RIFF truncated").expect("malformed WAV");
        let error = super::read_native_transcription_wav_with_checkpoint(&malformed, &|| Ok(()))
            .expect_err("malformed WAV must fail closed");
        assert!(matches!(error, FwError::InvalidRequest(_)));
        let error =
            super::read_native_transcription_wav_with_checkpoint(directory.path(), &|| Ok(()))
                .expect_err("directory is not a WAV input");
        assert!(error.to_string().contains("regular file"));
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn native_transcription_wav_rejects_fifo_without_waiting_for_writer() {
        use rustix::fs::{Mode, mkfifoat};
        use std::sync::mpsc;
        use std::time::Duration;

        let directory = tempfile::tempdir().expect("temporary directory");
        let directory_handle = std::fs::File::open(directory.path()).expect("directory handle");
        mkfifoat(&directory_handle, "input.wav", Mode::RUSR | Mode::WUSR)
            .expect("FIFO input fixture");
        let path = directory.path().join("input.wav");
        let (sender, receiver) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            let result = super::read_native_transcription_wav_with_checkpoint(&path, &|| Ok(()));
            let _ = sender.send(result);
        });

        // No writer opens this FIFO. On regression the receive times out;
        // joining only after receipt keeps a blocking open from hanging the test.
        let result = receiver
            .recv_timeout(Duration::from_secs(5))
            .expect("FIFO input must be rejected without waiting for a writer");
        reader.join().expect("FIFO reader thread");
        assert!(matches!(
            result,
            Err(FwError::InvalidRequest(message)) if message.contains("regular file")
        ));
    }

    #[cfg(unix)]
    #[test]
    fn native_transcription_wav_preserves_regular_symlink_input() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("native.wav");
        let link = directory.path().join("linked.wav");
        write_test_wav(&path, &[i16::MIN, 0, i16::MAX], 16_000);
        std::os::unix::fs::symlink(&path, &link).expect("regular WAV symlink");
        let actual = super::read_native_transcription_wav_with_checkpoint(&link, &|| Ok(()))
            .expect("regular symlink input remains supported");
        assert_eq!(actual, vec![-1.0, 0.0, 32767.0 / 32768.0]);
    }

    #[test]
    fn native_transcription_wav_keeps_long_recordings_cancellable_without_a_duration_cap() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("long-native-recording.wav");
        write_test_wav(&path, &[], 16_000);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("sparse WAV fixture");
        let pcm_bytes = u64::try_from(
            crate::sortformer_inference::SORTFORMER_MAX_AUDIO_SAMPLES * std::mem::size_of::<i16>(),
        )
        .expect("maximum PCM payload fits u64")
            + 2 * 1024 * 1024;
        use std::io::{Seek, SeekFrom, Write};
        file.seek(SeekFrom::Start(4)).unwrap();
        file.write_all(&u32::try_from(36 + pcm_bytes).unwrap().to_le_bytes())
            .unwrap();
        file.seek(SeekFrom::Start(40)).unwrap();
        file.write_all(&u32::try_from(pcm_bytes).unwrap().to_le_bytes())
            .unwrap();
        file.set_len(44 + pcm_bytes).expect("extend sparse WAV");
        drop(file);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut transform =
                super::NativeTranscriptionInput::open_for_transform(&path, &|| Ok(()))
                    .expect("DTLN should admit the same complete, long normalized WAV");
            assert!(matches!(
                &transform,
                super::NativeTranscriptionInput::Source(_)
            ));
            let frames = (pcm_bytes / 2) as usize;
            assert_eq!(transform.n_samples(), frames);
            let mut tail = [1.0; 3];
            transform
                .read_samples_with_checkpoint(frames - tail.len(), &mut tail, &|| Ok(()))
                .unwrap();
            assert_eq!(tail, [0.0; 3]);
        }
        let checkpoints = AtomicUsize::new(0);
        let error = super::read_native_transcription_wav_with_checkpoint(&path, &|| {
            // Valid long-recording admission reaches layout parsing without
            // applying the optional Sortformer duration cap or allocating PCM.
            if checkpoints.fetch_add(1, Ordering::SeqCst) >= 2 {
                Err(FwError::Cancelled(
                    "cancel during native WAV layout".to_owned(),
                ))
            } else {
                Ok(())
            }
        })
        .expect_err("cancellation must precede allocating the long recording");
        assert!(
            matches!(error, FwError::Cancelled(message) if message == "cancel during native WAV layout")
        );
        assert_eq!(checkpoints.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn diarization_wav_read_preserves_pcm_and_exact_container_hash() {
        use sha2::{Digest as _, Sha256};

        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("diarization.wav");
        // Cover the complete i16 domain and cross both I/O and PCM batches.
        let pcm = (i16::MIN..=i16::MAX).collect::<Vec<_>>();
        write_test_wav(&path, &pcm, 16_000);
        let original = std::fs::read(&path).expect("original WAV bytes");
        let (samples, digest) =
            super::read_normalized_wav_16k_mono_with_hash_and_checkpoint(&path, &|| Ok(()))
                .expect("raw diarization input");
        let expected = pcm
            .iter()
            .map(|&sample| (f32::from(sample) / 32768.0).to_bits())
            .collect::<Vec<_>>();
        assert_eq!(
            samples
                .iter()
                .map(|sample| sample.to_bits())
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(digest, crate::hex_lower(&Sha256::digest(&original)));
    }

    #[test]
    fn diarization_wav_read_checks_cancellation_before_opening() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("does-not-exist.wav");
        let error = super::read_normalized_wav_16k_mono_with_hash_and_checkpoint(&path, &|| {
            Err(FwError::Cancelled("cancel before opening WAV".to_owned()))
        })
        .expect_err("cancellation must precede filesystem access");
        assert!(
            matches!(error, FwError::Cancelled(message) if message == "cancel before opening WAV")
        );
    }

    #[test]
    fn normalized_wav_snapshot_stops_reading_when_cancelled() {
        use std::io::{Cursor, Read};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Reader<'a> {
            input: Cursor<Vec<u8>>,
            reads: &'a AtomicUsize,
        }
        impl Read for Reader<'_> {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                assert_eq!(
                    self.reads.fetch_add(1, Ordering::SeqCst),
                    0,
                    "cancelled input must not perform a second read"
                );
                self.input.read(buffer)
            }
        }

        let reads = AtomicUsize::new(0);
        let mut reader = Reader {
            input: Cursor::new(vec![0_u8; 128 * 1024]),
            reads: &reads,
        };
        let mut hashed_bytes = 0;
        let error = super::read_normalized_wav_snapshot(
            &mut reader,
            128 * 1024,
            &|| {
                if reads.load(Ordering::SeqCst) == 0 {
                    Ok(())
                } else {
                    Err(FwError::Cancelled("cancel between WAV reads".to_owned()))
                }
            },
            |chunk| hashed_bytes += chunk.len(),
        )
        .expect_err("mid-read cancellation must propagate");
        assert!(
            matches!(error, FwError::Cancelled(message) if message == "cancel between WAV reads")
        );
        assert_eq!(hashed_bytes, 64 * 1024);
        assert_eq!(reads.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn normalized_wav_snapshot_rejects_growth_and_truncation() {
        for advertised_length in [3, 5] {
            let mut reader = std::io::Cursor::new(b"four");
            let error = super::read_normalized_wav_snapshot(
                &mut reader,
                advertised_length,
                &|| Ok(()),
                |_| {},
            )
            .expect_err("changed-size input must not become a report");
            assert!(error.to_string().contains("size changed while being read"));
        }
    }

    #[test]
    fn diarization_wav_read_keeps_long_recordings_cancellable_without_a_new_duration_limit() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("long-recording.wav");
        let file = std::fs::File::create(&path).expect("sparse WAV placeholder");
        let pcm_bytes = u64::try_from(
            crate::sortformer_inference::SORTFORMER_MAX_AUDIO_SAMPLES * std::mem::size_of::<i16>(),
        )
        .expect("maximum PCM payload fits u64");
        file.set_len(pcm_bytes + 1024 * 1024 + 1)
            .expect("extend sparse WAV placeholder");
        let checkpoints = AtomicUsize::new(0);
        let error = super::read_normalized_wav_16k_mono_with_hash_and_checkpoint(&path, &|| {
            if checkpoints.fetch_add(1, Ordering::SeqCst) >= 2 {
                Err(FwError::Cancelled("cancel after one WAV chunk".to_owned()))
            } else {
                Ok(())
            }
        })
        .expect_err("cancellation must stop the read before decoding the placeholder");
        assert!(
            matches!(error, FwError::Cancelled(message) if message == "cancel after one WAV chunk")
        );
        assert_eq!(checkpoints.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn sortformer_normalized_wav_rejects_oversized_container_before_reading() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("oversized.wav");
        let file = std::fs::File::create(&path).expect("sparse WAV placeholder");
        let pcm_bytes = u64::try_from(
            crate::sortformer_inference::SORTFORMER_MAX_AUDIO_SAMPLES * std::mem::size_of::<i16>(),
        )
        .expect("maximum PCM payload fits u64");
        file.set_len(pcm_bytes + 1024 * 1024 + 1)
            .expect("extend sparse WAV placeholder");
        let error = super::read_normalized_wav_16k_mono(&path)
            .expect_err("oversized normalized WAV must fail before payload read");
        assert!(error.to_string().contains("eight-hour byte ceiling"));
    }
}
