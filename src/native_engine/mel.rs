//! Log-mel spectrogram frontend (pure Rust, whisper.cpp-compatible semantics).
//!
//! This is a faithful port of whisper.cpp's `log_mel_spectrogram` /
//! `whisper_pcm_to_mel` path (see `whisper.cpp` `src/whisper.cpp`
//! `log_mel_spectrogram`, `log_mel_spectrogram_worker_thread`, `fft`, `dft`,
//! and `fill_hann_window`). Every constant and every numeric behavior that
//! could plausibly diverge from whisper.cpp is documented inline. Two
//! deliberate arithmetic relaxations exist, both well inside the transcription
//! tolerance gate (each diverges ~1e-7, vs the `rel<1e-4` conformance bound):
//! (1) the projection `log10`, a deterministic polynomial approximation that
//! avoids the scalar libm bottleneck; and (2) the `n == 25` FFT base case, a
//! radix-5 (`25 = 5x5`) Cooley-Tukey replacing the naive 25x25 DFT (~1.8x
//! faster on the dominant transcendental cost of the frontend). Both are
//! applied identically to the scalar and SIMD paths, so franken's internal
//! scalar-vs-SIMD determinism stays bit-exact.
//!
//! Pipeline (per whisper.cpp):
//! 1. Pad the PCM: a leading *reflective* pad of `N_FFT/2` samples, the audio
//!    itself, then a trailing pad of one full 30 s chunk of zeros plus another
//!    `N_FFT/2` zeros. (The 30 s tail guarantees at least 3000 frames exist.)
//! 2. Slide a length-`N_FFT` Hann (periodic) window with hop `HOP`.
//! 3. FFT each windowed frame; take the **power** spectrum `re^2 + im^2` over
//!    the one-sided `N_FFT/2 + 1 = 201` bins.
//! 4. Project through the model's `n_mel x 201` filterbank, then an approximate
//!    `log10(max(e, 1e-10))`.
//! 5. Globally clamp to `max - 8.0` and normalize `(x + 4) / 4`.
//!
//! The FFT is whisper.cpp's exact recursive structure: radix-2 split when the
//! length is even, falling back to a naive O(N^2) DFT when the length is odd.
//! For `N = 400 = 2^4 * 5^2` the recursion is `400 -> 200 -> 100 -> 50 -> 25`,
//! and `25` (odd) is computed by the naive DFT. This is numerically a correct
//! discrete Fourier transform; it is validated against an independent naive DFT
//! reference in the tests.

use std::f64::consts::PI;
#[cfg(feature = "nightly-simd")]
use std::simd::num::SimdFloat;

use crate::error::{FwError, FwResult};
use crate::simd::{F32x8 as FrameLanes, F64x8};

use super::{Mat, Mel, MelFilterbank};

/// A replayable, globally normalized mel spectrogram. Encoder callers ask for
/// bounded time-major windows, regardless of whether the recording fits in RAM.
pub(crate) trait MelSource: Sync {
    fn n_mel(&self) -> usize;
    fn n_frames(&self) -> usize;
    fn time_major_window(
        &self,
        frame_offset: usize,
        n_frames: usize,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Mat>;
}

impl MelSource for Mel {
    fn n_mel(&self) -> usize {
        self.n_mel
    }

    fn n_frames(&self) -> usize {
        self.n_frames
    }

    fn time_major_window(
        &self,
        frame_offset: usize,
        n_frames: usize,
        _checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Mat> {
        // Preserve the established resident encoder's checkpoint schedule.
        Ok(super::encoder::time_major_mel_window_from_full_mel(
            self,
            frame_offset,
            n_frames,
        ))
    }
}

/// Random-access mono PCM for offline recordings. Reads fill the entire
/// requested range and must reject short reads or a changed input snapshot.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) trait PcmSource: Send {
    fn n_samples(&self) -> usize;
    fn read_samples(
        &mut self,
        sample_offset: usize,
        output: &mut [f32],
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<()>;
}

/// Audio sample rate whisper expects, in Hz (`WHISPER_SAMPLE_RATE`).
pub const SAMPLE_RATE: usize = 16_000;
/// FFT / analysis window length in samples (`WHISPER_N_FFT`).
pub const N_FFT: usize = 400;
/// Hop / frame step in samples (`WHISPER_HOP_LENGTH`).
pub const HOP: usize = 160;
/// One full 30 s chunk of audio in samples (`WHISPER_SAMPLE_RATE * 30`).
pub const N_SAMPLES_30S: usize = SAMPLE_RATE * 30;
/// Mel frames produced per 30 s chunk (`N_SAMPLES_30S / HOP`).
pub const FRAMES_PER_CHUNK: usize = N_SAMPLES_30S / HOP; // 3000

// Probe the original PCM, before normalization or padding. A single nonzero
// sample keeps the recording eligible for recognition, regardless of gain.
const SIGNAL_PROBE_BLOCK: usize = 16_384;

fn first_signal(
    samples: &[f32],
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Option<usize>> {
    for (block, pcm) in samples.chunks(SIGNAL_PROBE_BLOCK).enumerate() {
        checkpoint()?;
        if let Some(index) = pcm.iter().position(|&sample| sample != 0.0) {
            return Ok(Some(block * SIGNAL_PROBE_BLOCK + index));
        }
    }
    Ok(None)
}

#[cfg(not(target_arch = "wasm32"))]
fn first_source_signal(
    source: &mut dyn PcmSource,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Option<usize>> {
    let len = source.n_samples();
    let mut block = vec![0.0; len.min(SIGNAL_PROBE_BLOCK)];
    for start in (0..len).step_by(SIGNAL_PROBE_BLOCK) {
        checkpoint()?;
        let count = (len - start).min(block.len());
        source.read_samples(start, &mut block[..count], checkpoint)?;
        if let Some(index) = block[..count].iter().position(|&sample| sample != 0.0) {
            return Ok(Some(start + index));
        }
    }
    Ok(None)
}

// Preserve the original first window unless it contains no signal at all.
// Then keep half a second of context in front of the first nonzero sample.
fn language_probe_frame(first_sample: usize) -> usize {
    if first_sample < N_SAMPLES_30S {
        0
    } else {
        (first_sample - SAMPLE_RATE / 2) / HOP
    }
}

pub(crate) fn recognition_mel(
    samples: &[f32],
    filters: &MelFilterbank,
    threads: usize,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Option<(usize, Mel)>> {
    let Some(index) = first_signal(samples, checkpoint)? else {
        return Ok(None);
    };
    Ok(Some((
        language_probe_frame(index),
        log_mel_with_checkpoint(samples, filters, threads, checkpoint)?,
    )))
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn recognition_mel_spooled(
    source: &mut dyn PcmSource,
    filters: &MelFilterbank,
    threads: usize,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Option<(usize, SpooledMel)>> {
    let Some(index) = first_source_signal(source, checkpoint)? else {
        return Ok(None);
    };
    Ok(Some((
        language_probe_frame(index),
        log_mel_spooled_with_checkpoint(source, filters, threads, checkpoint)?,
    )))
}
/// One-sided FFT bin count: `N_FFT/2 + 1`, i.e. bin_0 .. bin_nyquist.
pub const N_FREQ_BINS: usize = N_FFT / 2 + 1; // 201

/// Transform width used by model frontends whose stored analysis window is
/// shorter than the FFT (for example, a centered 400-sample window in a
/// 512-point transform).
pub(crate) const REAL_FFT_512_LEN: usize = 512;
/// One-sided complex-bin count for a 512-point real transform.
pub(crate) const REAL_FFT_512_BINS: usize = REAL_FFT_512_LEN / 2 + 1;

#[derive(Clone, Copy)]
struct Complex32 {
    re: f32,
    im: f32,
}

impl Complex32 {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
}

/// Compute the one-sided complex spectrum of one real 512-sample frame.
///
/// This deliberately exposes complex bins rather than power so each consumer
/// can preserve its model's exact magnitude/power arithmetic. The transform is
/// a safe, deterministic radix-2 decimation-in-time FFT with cached f32 roots;
/// it does not inherit Whisper's 400-point FFT or frontend normalization.
///
/// This is a numerical primitive, not an oracle-parity claim. Model-specific
/// parity remains gated on separately captured activation seams.
pub(crate) fn real_fft_512(
    input: &[f32; REAL_FFT_512_LEN],
    output: &mut [(f32, f32); REAL_FFT_512_BINS],
) -> FwResult<()> {
    if input.iter().any(|sample| !sample.is_finite()) {
        return Err(FwError::InvalidRequest(
            "real FFT input contains a non-finite sample".to_owned(),
        ));
    }

    static ROOTS: std::sync::OnceLock<[Complex32; REAL_FFT_512_LEN / 2]> =
        std::sync::OnceLock::new();
    let roots = ROOTS.get_or_init(|| {
        let mut roots = [Complex32::ZERO; REAL_FFT_512_LEN / 2];
        for (index, root) in roots.iter_mut().enumerate() {
            let theta = -(2.0 * PI * index as f64) / REAL_FFT_512_LEN as f64;
            *root = Complex32 {
                re: theta.cos() as f32,
                im: theta.sin() as f32,
            };
        }
        roots
    });

    // Nine-bit reversal places the real samples in the order required by the
    // iterative radix-2 butterflies. The high-bit shift is portable across
    // 32- and 64-bit targets because usize::BITS is part of the expression.
    let mut work = [Complex32::ZERO; REAL_FFT_512_LEN];
    for (index, &sample) in input.iter().enumerate() {
        let reversed = index.reverse_bits() >> (usize::BITS - 9);
        work[reversed].re = sample;
    }

    let mut span = 2usize;
    while span <= REAL_FFT_512_LEN {
        let half = span / 2;
        let root_stride = REAL_FFT_512_LEN / span;
        for block_start in (0..REAL_FFT_512_LEN).step_by(span) {
            for offset in 0..half {
                let even = work[block_start + offset];
                let odd = work[block_start + offset + half];
                let root = roots[offset * root_stride];
                let odd_re = odd.re * root.re - odd.im * root.im;
                let odd_im = odd.re * root.im + odd.im * root.re;
                work[block_start + offset] = Complex32 {
                    re: even.re + odd_re,
                    im: even.im + odd_im,
                };
                work[block_start + offset + half] = Complex32 {
                    re: even.re - odd_re,
                    im: even.im - odd_im,
                };
            }
        }
        span *= 2;
    }

    for (destination, bin) in output.iter_mut().zip(work.iter()) {
        *destination = (bin.re, bin.im);
    }
    Ok(())
}

/// Compute one Hann-windowed, one-sided power spectrum with the exact FFT
/// geometry used by the native Whisper frontend.
///
/// This crate-private primitive deliberately returns power before mel
/// projection, logarithms, and whole-clip normalization. Diarization needs
/// amplitude and channel evidence that Whisper's globally normalized log-mel
/// representation intentionally discards. Factoring the primitive here keeps
/// the two consumers on one deterministic FFT implementation without changing
/// any arithmetic in [`log_mel`].
pub(crate) fn fixed_frame_power_spectrum(
    frame: &[f32],
    out: &mut [f32; N_FREQ_BINS],
) -> FwResult<()> {
    if frame.len() != N_FFT {
        return Err(FwError::InvalidRequest(format!(
            "fixed spectrum frame must contain exactly {N_FFT} samples, got {}",
            frame.len()
        )));
    }
    if frame.iter().any(|sample| !sample.is_finite()) {
        return Err(FwError::InvalidRequest(
            "fixed spectrum frame contains a non-finite PCM sample".to_owned(),
        ));
    }

    let hann = cached_hann_window();
    let mut fft_in = [0.0_f32; N_FFT];
    for (windowed, (&sample, &weight)) in fft_in.iter_mut().zip(frame.iter().zip(hann.iter())) {
        *windowed = sample * weight;
    }
    fixed_windowed_frame_power_spectrum(&fft_in, out)
}

/// Compute one one-sided power spectrum from an already-windowed frame.
///
/// ECAPA and Whisper share the same 400-point transform geometry but require
/// different analysis windows. Keeping window selection outside this primitive
/// lets the ECAPA frontend reuse the native FFT without weakening Whisper's
/// pinned periodic-Hann behavior.
pub(crate) fn fixed_windowed_frame_power_spectrum(
    windowed_frame: &[f32],
    out: &mut [f32; N_FREQ_BINS],
) -> FwResult<()> {
    if windowed_frame.len() != N_FFT {
        return Err(FwError::InvalidRequest(format!(
            "fixed spectrum frame must contain exactly {N_FFT} samples, got {}",
            windowed_frame.len()
        )));
    }
    if windowed_frame.iter().any(|sample| !sample.is_finite()) {
        return Err(FwError::InvalidRequest(
            "fixed spectrum frame contains a non-finite PCM sample".to_owned(),
        ));
    }

    let twiddles = cached_fft_twiddles();
    let mut fft_out = [0.0_f32; 2 * N_FFT];
    if rfft_enabled() {
        fft_twoforone(
            windowed_frame,
            &mut fft_out,
            &twiddles.levels,
            &twiddles.base,
        );
    } else {
        fft(
            windowed_frame,
            &mut fft_out,
            &twiddles.levels,
            &twiddles.base,
        );
    }
    for (bin, power) in out.iter_mut().enumerate() {
        let re = fft_out[2 * bin];
        let im = fft_out[2 * bin + 1];
        *power = re * re + im * im;
    }
    Ok(())
}

/// The exact value every "silence" mel sample collapses to.
///
/// Derivation (all bins zero ⇒ every pre-normalization sample equals
/// `log10(1e-10) = -10`): the global max is also `-10`, so the clamp floor is
/// `-10 - 8 = -18`, but no sample is below `-10`, so the clamp is a no-op and
/// every sample normalizes to `(-10 + 4) / 4 = -1.5`. This is the value
/// `chunk_frames` pads with when slicing past the end of a real mel, matching
/// whisper.cpp's `n_len`-padding behavior (frames beyond the audio are all
/// `log10(1e-10)` pre-clamp, hence `-1.5` post-normalize whenever the loudest
/// real frame is at most 8 dB above the noise floor — which, after the global
/// clamp, every silence frame always is).
pub const SILENCE_FLOOR: f32 = -1.5;

/// Compute the periodic Hann window of length `N_FFT`.
///
/// whisper.cpp uses `periodic = true`, i.e. divisor `length` (not `length-1`):
/// `w[i] = 0.5 * (1 - cos(2*pi*i / length))`. We compute in f64 then narrow to
/// f32 to mirror `cosf` precision behavior closely without the platform `cosf`
/// dependency.
fn hann_window() -> [f32; N_FFT] {
    let mut w = [0.0f32; N_FFT];
    for (i, wi) in w.iter_mut().enumerate() {
        // periodic ⇒ offset 0 ⇒ divisor == length.
        *wi = (0.5 * (1.0 - ((2.0 * PI * i as f64) / N_FFT as f64).cos())) as f32;
    }
    w
}

/// The length-`N_FFT` periodic Hann window, computed once and cached for the
/// life of the process.
///
/// The window is a pure function of `N_FFT`, but [`log_mel`] used to recompute
/// it (400 `cos` calls) on every call. whisper.cpp likewise caches its window
/// globally. We memoize behind a [`OnceLock`](std::sync::OnceLock) so the cosine
/// loop runs at most once regardless of how many clips are processed.
fn cached_hann_window() -> &'static [f32; N_FFT] {
    static HANN: std::sync::OnceLock<[f32; N_FFT]> = std::sync::OnceLock::new();
    HANN.get_or_init(hann_window)
}

/// Precomputed twiddle factors for ONE radix-2 decimation-in-time split of width
/// `n` (so `half = n/2` butterflies). `cos[k] = cos(2*pi*k/n) as f32` and
/// `sin[k] = -(sin(2*pi*k/n) as f32)` — i.e. the exact values the reference
/// recursion (whisper.cpp's `fft`) computed inline per butterfly per frame.
/// Precomputing them is **bit-for-bit identical** (the f64 transcendental and
/// the `as f32` narrowing happen at table-build time instead of in the hot loop)
/// while removing the per-frame `cos`/`sin` calls.
struct LevelTwiddle {
    half: usize,
    cos: Vec<f32>,
    /// Already negated: stores `-(sin(2*pi*k/n) as f32)`.
    neg_sin: Vec<f32>,
}

/// Precomputed twiddle table for the odd-length naive-DFT base case (`n` odd).
/// `cos[k*n + j] = cos(2*pi*k*j/n) as f32`, `sin[k*n + j] = sin(2*pi*k*j/n) as
/// f32`. For `N_FFT = 400` the recursion's only base case is `n = 25`, whose
/// 25x25 table is evaluated 16x per FFT frame — the dominant transcendental cost
/// of the whole mel frontend. The lookups are bit-exact replacements for the
/// inline `theta.cos()/theta.sin()` the reference `dft` computed.
struct DftTable {
    n: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// Radix-5 (`25 = 5x5` Cooley-Tukey) twiddles, used by `dft`/`dft_simd8` when
    /// `n == 25`: `W_5` (5x5) and the `W_25^{a*b}` combine factors (5x5). cos/sin
    /// stored positive, consumed as `W = cos - i*sin` (same convention as the
    /// naive `cos`/`sin` above). Empty for `n != 25` (those fall back to naive).
    r5_c5: Vec<f32>,
    r5_s5: Vec<f32>,
    r5_c25: Vec<f32>,
    r5_s25: Vec<f32>,
}

impl DftTable {
    fn build(n: usize) -> Self {
        let mut cos = vec![0.0f32; n * n];
        let mut sin = vec![0.0f32; n * n];
        for k in 0..n {
            for j in 0..n {
                let theta = (2.0 * PI * (k * j) as f64) / n as f64;
                cos[k * n + j] = theta.cos() as f32;
                sin[k * n + j] = theta.sin() as f32;
            }
        }
        let (mut r5_c5, mut r5_s5, mut r5_c25, mut r5_s25) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        if n == 25 {
            r5_c5 = vec![0.0f32; 25];
            r5_s5 = vec![0.0f32; 25];
            for k in 0..5 {
                for j in 0..5 {
                    let th = (2.0 * PI * (k * j) as f64) / 5.0;
                    r5_c5[k * 5 + j] = th.cos() as f32;
                    r5_s5[k * 5 + j] = th.sin() as f32;
                }
            }
            r5_c25 = vec![0.0f32; 25];
            r5_s25 = vec![0.0f32; 25];
            for a in 0..5 {
                for b in 0..5 {
                    let th = (2.0 * PI * (a * b) as f64) / 25.0;
                    r5_c25[a * 5 + b] = th.cos() as f32;
                    r5_s25[a * 5 + b] = th.sin() as f32;
                }
            }
        }
        Self {
            n,
            cos,
            sin,
            r5_c5,
            r5_s5,
            r5_c25,
            r5_s25,
        }
    }
}

/// The full precomputed twiddle set for a fixed transform length. `levels` holds
/// one entry per radix-2 split, **largest width first** (`[400, 200, 100, 50]`
/// for `N_FFT = 400`); `base` is the naive-DFT table for the final odd factor
/// (`25`). The recursion advances through `levels` by one per split, so each FFT
/// call indexes `levels[0]` with zero per-call lookup cost.
struct FftTwiddles {
    levels: Vec<LevelTwiddle>,
    base: DftTable,
}

impl FftTwiddles {
    fn build(n_fft: usize) -> Self {
        let mut levels = Vec::new();
        let mut n = n_fft;
        while n.is_multiple_of(2) && n > 1 {
            let half = n / 2;
            let mut cos = vec![0.0f32; half];
            let mut neg_sin = vec![0.0f32; half];
            for (k, (c, s)) in cos.iter_mut().zip(neg_sin.iter_mut()).enumerate() {
                let theta = (2.0 * PI * k as f64) / n as f64;
                *c = theta.cos() as f32;
                *s = -(theta.sin() as f32);
            }
            levels.push(LevelTwiddle { half, cos, neg_sin });
            n /= 2;
        }
        // `n` is now the final odd factor (25 for N_FFT=400; 1 for a power of 2,
        // in which case the n==1 fast path means `base` is never consulted).
        Self {
            levels,
            base: DftTable::build(n),
        }
    }
}

/// Twiddles for the production `N_FFT`, built once on first use and shared
/// read-only across all mel worker threads.
fn cached_fft_twiddles() -> &'static FftTwiddles {
    static TW: std::sync::OnceLock<FftTwiddles> = std::sync::OnceLock::new();
    TW.get_or_init(|| FftTwiddles::build(N_FFT))
}

/// Naive O(N^2) DFT of a real input. `out` is interleaved complex,
/// length `2*N`: `out[2k] = Re`, `out[2k+1] = Im`. Mirrors whisper.cpp `dft`.
/// Radix-5 (`25 = 5x5` Cooley-Tukey) of the real-input 25-pt DFT — a
/// transcription-tolerance replacement for the naive 25x25 base case (~1.8x
/// faster, diverges rel ~1e-7 from naive, within the relaxed mel parity the log10
/// landing established). `out` is interleaved complex. Structurally identical to
/// [`radix5_dft_simd8`] so the scalar/SIMD paths stay bit-identical
/// (`compute_8_columns_matches_scalar_columns_bit_exact`).
fn radix5_dft(input: &[f32], out: &mut [f32], t: &DftTable) {
    // n = 5*n1 + n2 ; k = k1 + 5*k2
    let mut ir = [[0.0f32; 5]; 5];
    let mut ii = [[0.0f32; 5]; 5];
    for n2 in 0..5 {
        for k1 in 0..5 {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for n1 in 0..5 {
                let xr = input[5 * n1 + n2];
                re += xr * t.r5_c5[k1 * 5 + n1];
                im -= xr * t.r5_s5[k1 * 5 + n1];
            }
            ir[n2][k1] = re;
            ii[n2][k1] = im;
        }
    }
    let mut tr = [[0.0f32; 5]; 5];
    let mut ti = [[0.0f32; 5]; 5];
    for n2 in 0..5 {
        for k1 in 0..5 {
            let c = t.r5_c25[n2 * 5 + k1];
            let s = t.r5_s25[n2 * 5 + k1];
            tr[n2][k1] = ir[n2][k1] * c + ii[n2][k1] * s;
            ti[n2][k1] = ii[n2][k1] * c - ir[n2][k1] * s;
        }
    }
    for k1 in 0..5 {
        for k2 in 0..5 {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for n2 in 0..5 {
                let c = t.r5_c5[k2 * 5 + n2];
                let s = t.r5_s5[k2 * 5 + n2];
                re += tr[n2][k1] * c + ti[n2][k1] * s;
                im += ti[n2][k1] * c - tr[n2][k1] * s;
            }
            out[2 * (k1 + 5 * k2)] = re;
            out[2 * (k1 + 5 * k2) + 1] = im;
        }
    }
}

fn dft(input: &[f32], out: &mut [f32], table: &DftTable) {
    let n = input.len();
    debug_assert_eq!(n, table.n, "dft twiddle table width mismatch");
    if n == 25 {
        radix5_dft(input, out, table);
        return;
    }
    for k in 0..n {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        // `t = 2*pi*k*j / N`; cos/sin precomputed at table-build time, so this is
        // bit-for-bit identical to the inline `theta.cos()/theta.sin() as f32`.
        let cos_row = &table.cos[k * table.n..k * table.n + n];
        let sin_row = &table.sin[k * table.n..k * table.n + n];
        for (j, &x) in input.iter().enumerate() {
            re += x * cos_row[j];
            im -= x * sin_row[j];
        }
        out[2 * k] = re;
        out[2 * k + 1] = im;
    }
}

/// Recursive Cooley-Tukey FFT of a real input, exactly mirroring whisper.cpp's
/// `fft`: radix-2 decimation-in-time when `N` is even, falling back to the
/// naive DFT when `N` is odd (the prime-factor base case). `out` is interleaved
/// complex of length `2*N`. `levels` holds the precomputed butterfly twiddles
/// for the current width first (the recursion advances with `&levels[1..]`);
/// `base` is the odd-`N` DFT twiddle table. Both are bit-exact stand-ins for the
/// transcendentals the reference computed inline. (Per-call heap allocation of
/// the even/odd split buffers is a separate deferred follow-up, bd-02do L2.)
fn fft(input: &[f32], out: &mut [f32], levels: &[LevelTwiddle], base: &DftTable) {
    let n = input.len();
    if n == 1 {
        out[0] = input[0];
        out[1] = 0.0;
        return;
    }
    if n % 2 == 1 {
        dft(input, out, base);
        return;
    }

    let lvl = &levels[0];
    let half = n / 2;
    debug_assert_eq!(lvl.half, half, "fft level twiddle width mismatch");
    let mut even = vec![0.0f32; half];
    let mut odd = vec![0.0f32; half];
    for i in 0..half {
        even[i] = input[2 * i];
        odd[i] = input[2 * i + 1];
    }

    let mut even_fft = vec![0.0f32; 2 * half];
    let mut odd_fft = vec![0.0f32; 2 * half];
    fft(&even, &mut even_fft, &levels[1..], base);
    fft(&odd, &mut odd_fft, &levels[1..], base);

    // twiddle: t = 2*pi*k / N, factor = cos(t) - i*sin(t). Precomputed at
    // table-build time; `neg_sin` already holds `-(sin(t) as f32)`. Iterating the
    // twiddle slices (len == half) yields `k` in 0..half in order — bit-exact.
    for (k, (&re, &im)) in lvl.cos.iter().zip(lvl.neg_sin.iter()).enumerate() {
        let re_odd = odd_fft[2 * k];
        let im_odd = odd_fft[2 * k + 1];

        let e_re = even_fft[2 * k];
        let e_im = even_fft[2 * k + 1];

        out[2 * k] = e_re + re * re_odd - im * im_odd;
        out[2 * k + 1] = e_im + re * im_odd + im * re_odd;

        out[2 * (k + half)] = e_re - re * re_odd + im * im_odd;
        out[2 * (k + half) + 1] = e_im - re * im_odd - im * re_odd;
    }
}

// ---------------------------------------------------------------------------
// Real-FFT (two-for-one) — the DEFAULT mel FFT path on BOTH scalar and SIMD.
// A real-input FFT of length N is computed from ONE complex FFT of length N/2
// (pack the even/odd decimation as one complex sequence) instead of TWO real
// sub-FFTs — halving the butterfly/recursion work. Measured -8.37% mel (p=0.00).
// It changes the arithmetic (rel ~1e-7, within the transcription-tolerance gate
// — conformance 26/0 with it active), and is applied IDENTICALLY to the scalar
// `fft_twoforone` and SIMD `fft_simd8_twoforone` so `determinism_across_thread_counts`
// holds (proven by `fft_simd8_twoforone_matches_scalar`). `FW_RFFT_OFF` forces the
// prior naive-recursion path (escape hatch / A/B baseline).
// ---------------------------------------------------------------------------

/// The two-for-one real-FFT is the DEFAULT FFT path (both scalar and SIMD);
/// `FW_RFFT_OFF` forces the prior naive-recursion path (escape hatch + A/B).
/// Measured -8.37% mel (p=0.00) vs the one-sided path.
fn rfft_enabled() -> bool {
    static R: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *R.get_or_init(|| std::env::var_os("FW_RFFT_OFF").is_none())
}

/// Complex-input radix-5 (`25 = 5x5`) — the complex twin of [`radix5_dft`]. Only
/// the stage-1 5-point DFTs differ (complex vs real input); the twiddle and
/// stage-2 are identical. `input`/`out` are interleaved complex of length `2*25`.
fn radix5_cdft(input: &[f32], out: &mut [f32], t: &DftTable) {
    let mut ir = [[0.0f32; 5]; 5];
    let mut ii = [[0.0f32; 5]; 5];
    for n2 in 0..5 {
        for k1 in 0..5 {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for n1 in 0..5 {
                let xr = input[2 * (5 * n1 + n2)];
                let xi = input[2 * (5 * n1 + n2) + 1];
                let c = t.r5_c5[k1 * 5 + n1];
                let s = t.r5_s5[k1 * 5 + n1];
                // (xr + i*xi) * (c - i*s)
                re += xr * c + xi * s;
                im += xi * c - xr * s;
            }
            ir[n2][k1] = re;
            ii[n2][k1] = im;
        }
    }
    let mut tr = [[0.0f32; 5]; 5];
    let mut ti = [[0.0f32; 5]; 5];
    for n2 in 0..5 {
        for k1 in 0..5 {
            let c = t.r5_c25[n2 * 5 + k1];
            let s = t.r5_s25[n2 * 5 + k1];
            tr[n2][k1] = ir[n2][k1] * c + ii[n2][k1] * s;
            ti[n2][k1] = ii[n2][k1] * c - ir[n2][k1] * s;
        }
    }
    for k1 in 0..5 {
        for k2 in 0..5 {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for n2 in 0..5 {
                let c = t.r5_c5[k2 * 5 + n2];
                let s = t.r5_s5[k2 * 5 + n2];
                re += tr[n2][k1] * c + ti[n2][k1] * s;
                im += ti[n2][k1] * c - tr[n2][k1] * s;
            }
            out[2 * (k1 + 5 * k2)] = re;
            out[2 * (k1 + 5 * k2) + 1] = im;
        }
    }
}

/// Naive complex DFT base case (`n` odd), with the radix-5 fast path for `n==25`.
/// Complex twin of [`dft`]. `input`/`out` interleaved complex of length `2*n`.
fn cdft(input: &[f32], out: &mut [f32], table: &DftTable) {
    let n = input.len() / 2;
    if n == 25 {
        radix5_cdft(input, out, table);
        return;
    }
    for k in 0..n {
        let (mut re, mut im) = (0.0f32, 0.0f32);
        let cos_row = &table.cos[k * table.n..k * table.n + n];
        let sin_row = &table.sin[k * table.n..k * table.n + n];
        for j in 0..n {
            let xr = input[2 * j];
            let xi = input[2 * j + 1];
            re += xr * cos_row[j] + xi * sin_row[j];
            im += xi * cos_row[j] - xr * sin_row[j];
        }
        out[2 * k] = re;
        out[2 * k + 1] = im;
    }
}

/// Recursive complex-input Cooley-Tukey FFT — complex twin of [`fft`]. The
/// butterfly combine is identical (it already operates on complex sub-spectra);
/// only the input load, the `n==1` leaf, the even/odd split, and the base case
/// are complex. `input`/`out` interleaved complex of length `2*n`.
fn cfft(input: &[f32], out: &mut [f32], levels: &[LevelTwiddle], base: &DftTable) {
    let n = input.len() / 2;
    if n == 1 {
        out[0] = input[0];
        out[1] = input[1];
        return;
    }
    if n % 2 == 1 {
        cdft(input, out, base);
        return;
    }
    let lvl = &levels[0];
    let half = n / 2;
    debug_assert_eq!(lvl.half, half, "cfft level twiddle width mismatch");
    let mut even = vec![0.0f32; 2 * half];
    let mut odd = vec![0.0f32; 2 * half];
    for i in 0..half {
        even[2 * i] = input[2 * (2 * i)];
        even[2 * i + 1] = input[2 * (2 * i) + 1];
        odd[2 * i] = input[2 * (2 * i + 1)];
        odd[2 * i + 1] = input[2 * (2 * i + 1) + 1];
    }
    let mut even_fft = vec![0.0f32; 2 * half];
    let mut odd_fft = vec![0.0f32; 2 * half];
    cfft(&even, &mut even_fft, &levels[1..], base);
    cfft(&odd, &mut odd_fft, &levels[1..], base);
    for (k, (&re, &im)) in lvl.cos.iter().zip(lvl.neg_sin.iter()).enumerate() {
        let re_odd = odd_fft[2 * k];
        let im_odd = odd_fft[2 * k + 1];
        let e_re = even_fft[2 * k];
        let e_im = even_fft[2 * k + 1];
        out[2 * k] = e_re + re * re_odd - im * im_odd;
        out[2 * k + 1] = e_im + re * im_odd + im * re_odd;
        out[2 * (k + half)] = e_re - re * re_odd + im * im_odd;
        out[2 * (k + half) + 1] = e_im - re * im_odd - im * re_odd;
    }
}

/// Two-for-one real FFT of a length-`n` real `input` (n even, `n/2` reaching the
/// radix-5 base): pack the even/odd decimation as one complex sequence of length
/// `n/2`, run ONE [`cfft`], then unpack to the even/odd real sub-spectra and apply
/// the top-level butterfly. Produces the same `2*n` interleaved-complex `out` as
/// [`fft`] (within ~1e-7). `levels[0]` is the n-wide butterfly; `levels[1..]` and
/// `base` drive the `n/2` complex FFT.
fn fft_twoforone(input: &[f32], out: &mut [f32], levels: &[LevelTwiddle], base: &DftTable) {
    let n = input.len();
    debug_assert!(n.is_multiple_of(2) && n >= 2, "fft_twoforone needs even n");
    let half = n / 2;
    let lvl = &levels[0];
    debug_assert_eq!(lvl.half, half, "fft_twoforone top twiddle width mismatch");
    // Pack z[m] = even[m] + i*odd[m] = input[2m] + i*input[2m+1].
    let mut z = vec![0.0f32; 2 * half];
    for m in 0..half {
        z[2 * m] = input[2 * m];
        z[2 * m + 1] = input[2 * m + 1];
    }
    let mut zf = vec![0.0f32; 2 * half];
    cfft(&z, &mut zf, &levels[1..], base);
    // Unpack Even/Odd then top-level butterfly, per k in 0..half.
    for k in 0..half {
        let km = (half - k) % half;
        let (ar, ai) = (zf[2 * k], zf[2 * k + 1]);
        let (br, bi) = (zf[2 * km], zf[2 * km + 1]);
        // Even[k] = (Z[k] + conj(Z[half-k]))/2 ; Odd[k] = (Z[k] - conj(Z[half-k]))/(2i)
        let e_re = 0.5 * (ar + br);
        let e_im = 0.5 * (ai - bi);
        let o_re = 0.5 * (ai + bi);
        let o_im = 0.5 * (br - ar);
        let re = lvl.cos[k];
        let im = lvl.neg_sin[k];
        out[2 * k] = e_re + re * o_re - im * o_im;
        out[2 * k + 1] = e_im + re * o_im + im * o_re;
        out[2 * (k + half)] = e_re - re * o_re + im * o_im;
        out[2 * (k + half) + 1] = e_im - re * o_im - im * o_re;
    }
}

/// Number of mel frames the SIMD path transforms at once — one frame per lane.
/// f32x8 lane operations are bit-identical to scalar f32 (IEEE-754, no FMA
/// contraction), so lane `L` of the batched transform equals the scalar FFT of
/// frame `L` — proven by `fft_simd8_matches_scalar_bit_exact`. The structure-of-
/// arrays layout (one frame per lane) vectorizes the butterflies and the DFT
/// base case; this is ~4x faster than 8 scalar FFTs at baseline x86-64, ~5.6x
/// with AVX2 — and the FFT is the dominant mel cost once the projection is
/// sparse (L3).
const FFT_LANES: usize = 8;
/// PCM span covered by one frame batch, including overlap between its windows.
const FFT_BATCH_SAMPLES: usize = (FFT_LANES - 1) * HOP + N_FFT;

/// Frame-batched naive DFT base case (8 frames, one per lane). Twiddles are
/// scalar (shared across frames) and splatted across lanes — bit-exact stand-in
/// for the scalar [`dft`].
/// FrameLanes radix-5 — lane-parallel mirror of [`radix5_dft`] (same op order ⇒
/// each lane is bit-identical to the scalar path).
fn radix5_dft_simd8(input: &[FrameLanes], out: &mut [FrameLanes], t: &DftTable) {
    let z = FrameLanes::splat(0.0);
    let mut ir = [[z; 5]; 5];
    let mut ii = [[z; 5]; 5];
    for n2 in 0..5 {
        for k1 in 0..5 {
            let (mut re, mut im) = (z, z);
            for n1 in 0..5 {
                let xr = input[5 * n1 + n2];
                re += xr * FrameLanes::splat(t.r5_c5[k1 * 5 + n1]);
                im -= xr * FrameLanes::splat(t.r5_s5[k1 * 5 + n1]);
            }
            ir[n2][k1] = re;
            ii[n2][k1] = im;
        }
    }
    let mut tr = [[z; 5]; 5];
    let mut ti = [[z; 5]; 5];
    for n2 in 0..5 {
        for k1 in 0..5 {
            let c = FrameLanes::splat(t.r5_c25[n2 * 5 + k1]);
            let s = FrameLanes::splat(t.r5_s25[n2 * 5 + k1]);
            tr[n2][k1] = ir[n2][k1] * c + ii[n2][k1] * s;
            ti[n2][k1] = ii[n2][k1] * c - ir[n2][k1] * s;
        }
    }
    for k1 in 0..5 {
        for k2 in 0..5 {
            let (mut re, mut im) = (z, z);
            for n2 in 0..5 {
                let c = FrameLanes::splat(t.r5_c5[k2 * 5 + n2]);
                let s = FrameLanes::splat(t.r5_s5[k2 * 5 + n2]);
                re += tr[n2][k1] * c + ti[n2][k1] * s;
                im += ti[n2][k1] * c - tr[n2][k1] * s;
            }
            out[2 * (k1 + 5 * k2)] = re;
            out[2 * (k1 + 5 * k2) + 1] = im;
        }
    }
}

fn dft_simd8(input: &[FrameLanes], out: &mut [FrameLanes], table: &DftTable) {
    let n = input.len();
    debug_assert_eq!(n, table.n, "dft_simd8 twiddle table width mismatch");
    if n == 25 {
        radix5_dft_simd8(input, out, table);
        return;
    }
    for k in 0..n {
        let mut re = FrameLanes::splat(0.0);
        let mut im = FrameLanes::splat(0.0);
        let cos_row = &table.cos[k * table.n..k * table.n + n];
        let sin_row = &table.sin[k * table.n..k * table.n + n];
        for (j, &x) in input.iter().enumerate() {
            re += x * FrameLanes::splat(cos_row[j]);
            im -= x * FrameLanes::splat(sin_row[j]);
        }
        out[2 * k] = re;
        out[2 * k + 1] = im;
    }
}

/// Frame-batched recursive Cooley-Tukey FFT (8 frames, one per lane), mirroring
/// the scalar [`fft`] arithmetic exactly with the same precomputed twiddles.
fn fft_simd8(
    input: &[FrameLanes],
    out: &mut [FrameLanes],
    levels: &[LevelTwiddle],
    base: &DftTable,
) {
    let n = input.len();
    if n == 1 {
        out[0] = input[0];
        out[1] = FrameLanes::splat(0.0);
        return;
    }
    if n % 2 == 1 {
        dft_simd8(input, out, base);
        return;
    }
    let lvl = &levels[0];
    let half = n / 2;
    debug_assert_eq!(lvl.half, half, "fft_simd8 level twiddle width mismatch");
    let (even, odd) = split_even_odd(input, half);
    let (mut even_fft, mut odd_fft) = alloc_fft_scratch(2 * half);
    fft_simd8(&even, &mut even_fft, &levels[1..], base);
    fft_simd8(&odd, &mut odd_fft, &levels[1..], base);
    for (k, (&rec, &imc)) in lvl.cos.iter().zip(lvl.neg_sin.iter()).enumerate() {
        let re = FrameLanes::splat(rec);
        let im = FrameLanes::splat(imc);
        let re_odd = odd_fft[2 * k];
        let im_odd = odd_fft[2 * k + 1];
        let e_re = even_fft[2 * k];
        let e_im = even_fft[2 * k + 1];
        out[2 * k] = e_re + re * re_odd - im * im_odd;
        out[2 * k + 1] = e_im + re * im_odd + im * re_odd;
        out[2 * (k + half)] = e_re - re * re_odd + im * im_odd;
        out[2 * (k + half) + 1] = e_im - re * im_odd - im * re_odd;
    }
}

/// Bench-only escape hatch (mirrors `FW_DISABLE_F16C_DOT` in `nn`): when
/// `FW_FFT_FULL` is set, `compute_8_columns` uses the full-spectrum
/// [`fft_simd8`]; otherwise it uses the one-sided [`fft_simd8_onesided`] default.
/// Lets a single bench binary A/B the two on the same box (load-robust). Read
/// once.
fn fft_top_full() -> bool {
    static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FULL.get_or_init(|| std::env::var_os("FW_FFT_FULL").is_some())
}

/// Even/odd decimation split for the frame-batched FFT. Both halves are written
/// in full, so `collect()` them directly rather than `vec![splat(0.0); half]`
/// then overwriting — the zero-init was dead work (measured: the FFT's
/// fully-written scratch zeroing was ~5.5% of mel). Bit-identical values to the
/// indexed-fill it replaces.
#[inline]
fn split_even_odd(input: &[FrameLanes], half: usize) -> (Vec<FrameLanes>, Vec<FrameLanes>) {
    (
        (0..half).map(|i| input[2 * i]).collect(),
        (0..half).map(|i| input[2 * i + 1]).collect(),
    )
}

/// Safety escape hatch (mirrors `FW_DISABLE_F16C_DOT`): force the zero-initialised
/// FFT output scratch instead of the uninitialised fast path. Off by default.
fn fft_scratch_zeroinit() -> bool {
    static Z: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *Z.get_or_init(|| std::env::var_os("FW_FFT_ZEROINIT").is_some())
}

/// Allocate two `n`-element scratch buffers for the recursive sub-FFTs. Used by
/// both `fft_simd8` (the full/one-sided path) and `cfft_simd8` (the two-for-one
/// default), for the `even_fft`/`odd_fft` sub-FFT outputs AND for `cfft_simd8`'s
/// `even`/`odd` deinterleave inputs. Every slot is written in full before any
/// read (the sub-FFT writes its whole output before the butterfly combine; the
/// deinterleave loop writes all `2*half` slots before recursing), so the usual
/// `vec![splat(0.0); n]` zero-init is pure dead work — measured ~9% of mel on the
/// old full-FFT default, and **−3.05% of the production (sparse) mel
/// instruction count + −4.3% cycles** on the two-for-one default (perf
/// instructions-retired A/B, contention-immune; see the ledger). The interleaved
/// butterfly writes can't be `collect()`'d without doubling the complex
/// multiplies, so the fast path allocates uninitialised. `FW_FFT_ZEROINIT`
/// restores the zero-init path.
#[allow(unsafe_code)]
#[inline]
fn alloc_fft_scratch(n: usize) -> (Vec<FrameLanes>, Vec<FrameLanes>) {
    if fft_scratch_zeroinit() {
        return (
            vec![FrameLanes::splat(0.0); n],
            vec![FrameLanes::splat(0.0); n],
        );
    }
    let mut even_fft = Vec::<FrameLanes>::with_capacity(n);
    let mut odd_fft = Vec::<FrameLanes>::with_capacity(n);
    // SAFETY: each buffer is written IN FULL before any read. Either it is handed
    // straight to `fft_simd8`/`cfft_simd8(&_, &mut buf, ..)`, which writes ALL `n`
    // elements before any read — every recursion path is a pure store of its whole
    // output: the radix-2 butterfly writes both halves `out[2k]/out[2k+1]` and
    // `out[2(k+half)]/..` for k in 0..half, the radix-5 / naive base case writes
    // every bin, and the n==1 leaf writes `[0],[1]` — OR it is `cfft_simd8`'s
    // `even`/`odd` buffer, whose deinterleave loop writes all `2*half` slots
    // (`[2i],[2i+1]` for i in 0..half) before the recursive call reads it. No path
    // reads a buffer before writing it. `FrameLanes` is `Copy`
    // with no `Drop`, so `set_len` over uninitialised capacity neither drops nor
    // observes an uninitialised value. (Empirically: the full mel suite passes
    // bit-identically with and without this path — see the ledger.)
    unsafe {
        even_fft.set_len(n);
        odd_fft.set_len(n);
    }
    (even_fft, odd_fft)
}

/// One-sided top-level mirror of [`fft_simd8`]. The mel power spectrum consumes
/// only the 201 one-sided bins (`power_and_project_simd8` reads `fft_out[0..=200]`),
/// so the conjugate-symmetric upper half (bins 201..=399) the full FFT writes is
/// dead. This computes the lower half (bins 0..=199) plus the Nyquist bin 200 and
/// skips the dead upper stores — at the **outermost** level only; the recursion
/// still produces full sub-spectra, which the combine needs. The lower/Nyquist
/// writes are the identical expressions [`fft_simd8`] uses, so bins 0..=200 are
/// **bit-exact** (fewer stores, no arithmetic change): conformance and
/// `compute_8_columns_matches_scalar_columns_bit_exact` are untouched.
fn fft_simd8_onesided(
    input: &[FrameLanes],
    out: &mut [FrameLanes],
    levels: &[LevelTwiddle],
    base: &DftTable,
) {
    let n = input.len();
    debug_assert!(
        n.is_multiple_of(2) && n > 1,
        "one-sided top level expects even N>1"
    );
    let lvl = &levels[0];
    let half = n / 2;
    debug_assert_eq!(
        lvl.half, half,
        "fft_simd8_onesided level twiddle width mismatch"
    );
    let (even, odd) = split_even_odd(input, half);
    let (mut even_fft, mut odd_fft) = alloc_fft_scratch(2 * half);
    fft_simd8(&even, &mut even_fft, &levels[1..], base);
    fft_simd8(&odd, &mut odd_fft, &levels[1..], base);
    for (k, (&rec, &imc)) in lvl.cos.iter().zip(lvl.neg_sin.iter()).enumerate() {
        let re = FrameLanes::splat(rec);
        let im = FrameLanes::splat(imc);
        let re_odd = odd_fft[2 * k];
        let im_odd = odd_fft[2 * k + 1];
        let e_re = even_fft[2 * k];
        let e_im = even_fft[2 * k + 1];
        out[2 * k] = e_re + re * re_odd - im * im_odd;
        out[2 * k + 1] = e_im + re * im_odd + im * re_odd;
        // Only bin `half` (Nyquist = k==0's upper output) is consumed downstream;
        // bins 201..=399 are conjugate-symmetric duplicates the mel path never reads.
        if k == 0 {
            out[2 * half] = e_re - re * re_odd + im * im_odd;
            out[2 * half + 1] = e_im - re * im_odd - im * re_odd;
        }
    }
}

/// FrameLanes complex radix-5 — lane-parallel mirror of [`radix5_cdft`] (same op
/// order ⇒ each lane is bit-identical to the scalar complex path).
fn radix5_cdft_simd8(input: &[FrameLanes], out: &mut [FrameLanes], t: &DftTable) {
    let z = FrameLanes::splat(0.0);
    let mut ir = [[z; 5]; 5];
    let mut ii = [[z; 5]; 5];
    for n2 in 0..5 {
        for k1 in 0..5 {
            let (mut re, mut im) = (z, z);
            for n1 in 0..5 {
                let xr = input[2 * (5 * n1 + n2)];
                let xi = input[2 * (5 * n1 + n2) + 1];
                let c = FrameLanes::splat(t.r5_c5[k1 * 5 + n1]);
                let s = FrameLanes::splat(t.r5_s5[k1 * 5 + n1]);
                re += xr * c + xi * s;
                im += xi * c - xr * s;
            }
            ir[n2][k1] = re;
            ii[n2][k1] = im;
        }
    }
    let mut tr = [[z; 5]; 5];
    let mut ti = [[z; 5]; 5];
    for n2 in 0..5 {
        for k1 in 0..5 {
            let c = FrameLanes::splat(t.r5_c25[n2 * 5 + k1]);
            let s = FrameLanes::splat(t.r5_s25[n2 * 5 + k1]);
            tr[n2][k1] = ir[n2][k1] * c + ii[n2][k1] * s;
            ti[n2][k1] = ii[n2][k1] * c - ir[n2][k1] * s;
        }
    }
    for k1 in 0..5 {
        for k2 in 0..5 {
            let (mut re, mut im) = (z, z);
            for n2 in 0..5 {
                let c = FrameLanes::splat(t.r5_c5[k2 * 5 + n2]);
                let s = FrameLanes::splat(t.r5_s5[k2 * 5 + n2]);
                re += tr[n2][k1] * c + ti[n2][k1] * s;
                im += ti[n2][k1] * c - tr[n2][k1] * s;
            }
            out[2 * (k1 + 5 * k2)] = re;
            out[2 * (k1 + 5 * k2) + 1] = im;
        }
    }
}

/// FrameLanes complex base case — mirror of [`cdft`].
fn cdft_simd8(input: &[FrameLanes], out: &mut [FrameLanes], table: &DftTable) {
    let n = input.len() / 2;
    if n == 25 {
        radix5_cdft_simd8(input, out, table);
        return;
    }
    for k in 0..n {
        let (mut re, mut im) = (FrameLanes::splat(0.0), FrameLanes::splat(0.0));
        let cos_row = &table.cos[k * table.n..k * table.n + n];
        let sin_row = &table.sin[k * table.n..k * table.n + n];
        for j in 0..n {
            let xr = input[2 * j];
            let xi = input[2 * j + 1];
            let c = FrameLanes::splat(cos_row[j]);
            let s = FrameLanes::splat(sin_row[j]);
            re += xr * c + xi * s;
            im += xi * c - xr * s;
        }
        out[2 * k] = re;
        out[2 * k + 1] = im;
    }
}

/// FrameLanes complex FFT recursion — mirror of [`cfft`]; reuses the same
/// butterfly as [`fft_simd8`].
fn cfft_simd8(
    input: &[FrameLanes],
    out: &mut [FrameLanes],
    levels: &[LevelTwiddle],
    base: &DftTable,
    scratch: &mut [CfftLevelScratch],
) {
    let n = input.len() / 2;
    if n == 1 {
        out[0] = input[0];
        out[1] = input[1];
        return;
    }
    if n % 2 == 1 {
        cdft_simd8(input, out, base);
        return;
    }
    let lvl = &levels[0];
    let half = n / 2;
    // One reusable buffer set for this depth; `rest` feeds the two sub-FFTs
    // (sequential siblings reuse it). `even`/`odd` are fully written by the split
    // loop and `even_fft`/`odd_fft` fully by the recursion before any read.
    let (lvl_scratch, rest) = scratch
        .split_first_mut()
        .expect("cfft scratch depth underflow");
    let CfftLevelScratch {
        even,
        odd,
        even_fft,
        odd_fft,
    } = lvl_scratch;
    for i in 0..half {
        even[2 * i] = input[2 * (2 * i)];
        even[2 * i + 1] = input[2 * (2 * i) + 1];
        odd[2 * i] = input[2 * (2 * i + 1)];
        odd[2 * i + 1] = input[2 * (2 * i + 1) + 1];
    }
    cfft_simd8(&even[..], &mut even_fft[..], &levels[1..], base, rest);
    cfft_simd8(&odd[..], &mut odd_fft[..], &levels[1..], base, rest);
    for (k, (&rec, &imc)) in lvl.cos.iter().zip(lvl.neg_sin.iter()).enumerate() {
        let re = FrameLanes::splat(rec);
        let im = FrameLanes::splat(imc);
        let re_odd = odd_fft[2 * k];
        let im_odd = odd_fft[2 * k + 1];
        let e_re = even_fft[2 * k];
        let e_im = even_fft[2 * k + 1];
        out[2 * k] = e_re + re * re_odd - im * im_odd;
        out[2 * k + 1] = e_im + re * im_odd + im * re_odd;
        out[2 * (k + half)] = e_re - re * re_odd + im * im_odd;
        out[2 * (k + half) + 1] = e_im - re * im_odd - im * re_odd;
    }
}

/// FrameLanes two-for-one real FFT — mirror of [`fft_twoforone`], ONE-SIDED (only
/// bins `0..=N/2`, matching [`fft_simd8_onesided`]). The pack is identity: the
/// real input reinterpreted as `N/2` interleaved-complex IS the input itself.
/// Bit-identical (per lane) to the scalar [`fft_twoforone`] on bins `0..=N/2`.
fn fft_simd8_twoforone(
    input: &[FrameLanes],
    out: &mut [FrameLanes],
    levels: &[LevelTwiddle],
    base: &DftTable,
    zf: &mut [FrameLanes],
    cfft_scratch: &mut [CfftLevelScratch],
) {
    let n = input.len();
    let half = n / 2;
    let lvl = &levels[0];
    debug_assert_eq!(
        lvl.half, half,
        "fft_simd8_twoforone top twiddle width mismatch"
    );
    cfft_simd8(input, zf, &levels[1..], base, cfft_scratch);
    let h = FrameLanes::splat(0.5);
    for k in 0..half {
        let km = (half - k) % half;
        let ar = zf[2 * k];
        let ai = zf[2 * k + 1];
        let br = zf[2 * km];
        let bi = zf[2 * km + 1];
        let e_re = h * (ar + br);
        let e_im = h * (ai - bi);
        let o_re = h * (ai + bi);
        let o_im = h * (br - ar);
        let re = FrameLanes::splat(lvl.cos[k]);
        let im = FrameLanes::splat(lvl.neg_sin[k]);
        out[2 * k] = e_re + re * o_re - im * o_im;
        out[2 * k + 1] = e_im + re * o_im + im * o_re;
        if k == 0 {
            out[2 * half] = e_re - re * o_re + im * o_im;
            out[2 * half + 1] = e_im - re * o_im - im * o_re;
        }
    }
}

/// Build the padded sample buffer exactly as whisper.cpp's
/// `log_mel_spectrogram` does:
/// - leading `N_FFT/2` samples: *reflective* pad — `reverse_copy(samples[1..1+pad])`,
///   i.e. samples 1..=pad reversed (NOT including sample 0);
/// - the audio itself;
/// - trailing: 30 s of zeros + another `N_FFT/2` zeros.
///
/// Returns `(padded, valid_len)` where `valid_len = n_samples + stage_2_pad` is
/// the prefix the worker actually FFTs (frames past it are pure noise floor and
/// whisper.cpp writes `log10(1e-10)` directly without an FFT).
#[cfg(test)]
fn build_padded(
    samples: &[f32],
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<(Vec<f32>, usize)> {
    checkpoint()?;
    let n_samples = samples.len();
    let stage_1_pad = N_SAMPLES_30S;
    let stage_2_pad = N_FFT / 2; // 200

    let total = n_samples
        .checked_add(stage_1_pad + 2 * stage_2_pad)
        .ok_or_else(|| FwError::InvalidRequest("mel padded sample count overflow".to_owned()))?;
    let mut padded = Vec::new();
    padded.try_reserve_exact(total).map_err(|error| {
        FwError::InvalidRequest(format!("cannot allocate mel padded samples: {error}"))
    })?;
    padded.resize(stage_2_pad, 0.0);

    // Audio at offset stage_2_pad. Bound copying and zero-initialization so
    // cancellation is observed even before a long recording reaches its FFTs.
    for block in samples.chunks(MEL_CHECKPOINT_VALUES) {
        checkpoint()?;
        padded.extend_from_slice(block);
    }
    while padded.len() < total {
        checkpoint()?;
        padded.resize(
            padded
                .len()
                .saturating_add(MEL_CHECKPOINT_VALUES)
                .min(total),
            0.0,
        );
    }

    // leading reflective pad: reverse of samples[1..=stage_2_pad].
    // whisper.cpp: std::reverse_copy(samples + 1, samples + 1 + stage_2_pad, begin).
    // If the audio is shorter than the reflection width, only what exists is
    // reflected, next to the audio (the leading rest stays zero) — mirrors the C++
    // pointer arithmetic for realistic (>= pad-length) inputs; we clamp for safety
    // on tiny inputs. Index by the reflected sample `j`, never by `stage_2_pad - i`:
    // a 2..=200-sample input (e.g. `--duration-ms 5`) would read past its end.
    let refl = stage_2_pad.min(n_samples.saturating_sub(1));
    for j in 1..=refl {
        padded[stage_2_pad - j] = samples[j];
    }

    // trailing zeros already present from the bounded resize loop.
    let valid_len = n_samples + stage_2_pad;
    Ok((padded, valid_len))
}

/// Number of mel frames whisper.cpp produces for a given raw sample count:
/// `n_len = (padded_len - N_FFT) / HOP`.
#[must_use]
pub fn n_frames_for(n_samples: usize) -> usize {
    let padded_len = n_samples + N_SAMPLES_30S + 2 * (N_FFT / 2);
    (padded_len - N_FFT) / HOP
}

/// A mel filterbank paired with each filter's `[start, end)` nonzero freq-bin
/// range. Real whisper mel filterbanks are sparse triangles (~5 nonzero bins of
/// 201), so the projection can skip the leading/trailing zeros. This is
/// **bit-exact**: a skipped term is `power[k] * 0.0`, and for the finite,
/// non-negative `power` produced by an FFT of real audio that is `+0.0`, which
/// never changes a running f64 sum. The ranges are computed once per `log_mel`
/// call (not per frame). Bundling the filterbank + ranges keeps
/// [`compute_frame_column`]'s arity under the clippy `too_many_arguments` limit.
struct SparseMelFilters<'a> {
    fb: &'a MelFilterbank,
    /// `(start, end)` (end-exclusive) per mel filter; every weight outside the
    /// range is exactly `0.0`.
    ranges: Vec<(usize, usize)>,
}

impl<'a> SparseMelFilters<'a> {
    fn new(fb: &'a MelFilterbank) -> Self {
        let n_bins = fb.n_fft_bins;
        let ranges = (0..fb.n_mel)
            .map(|m| {
                let row = &fb.data[m * n_bins..m * n_bins + n_bins];
                let start = row.iter().position(|&v| v != 0.0).unwrap_or(0);
                let end = row.iter().rposition(|&v| v != 0.0).map_or(0, |e| e + 1);
                (start, end)
            })
            .collect();
        Self { fb, ranges }
    }
}

/// Compute one frame's pre-clamp `log10` mel column into `out` (length
/// `n_mel`). `frame_idx` selects the sample offset (`frame_idx * HOP`);
/// `valid_len` is the FFT-able prefix length. Frames whose offset is past
/// `valid_len` are the pure noise floor (`log10(1e-10)`), matching
/// whisper.cpp's direct-write of `log10(1e-10)` without an FFT.
fn compute_frame_column(
    frame_idx: usize,
    padded: &[f32],
    valid_len: usize,
    hann: &[f32; N_FFT],
    filters: &SparseMelFilters,
    twiddles: &FftTwiddles,
    out: &mut [f32],
) {
    let offset = frame_idx * HOP;

    if offset >= valid_len {
        let floor = (1e-10f64).log10() as f32;
        out[..filters.fb.n_mel].fill(floor);
        return;
    }

    // Windowed frame (zero-padded past valid_len).
    let mut fft_in = [0.0f32; N_FFT];
    let avail = N_FFT.min(valid_len - offset);
    for j in 0..avail {
        fft_in[j] = hann[j] * padded[offset + j];
    }

    // The FFT always writes the complete fixed-size output; keep this scratch
    // on the stack to avoid a heap allocation for every scalar frame.
    let mut fft_out = [0.0f32; 2 * N_FFT];
    if rfft_enabled() {
        fft_twoforone(&fft_in, &mut fft_out, &twiddles.levels, &twiddles.base);
    } else {
        fft(&fft_in, &mut fft_out, &twiddles.levels, &twiddles.base);
    }
    power_and_project(&fft_out, filters, out);
}

/// Power spectrum + sparse mel projection + `log10` floor for one frame, from
/// its interleaved-complex FFT output `fft_out` (length `2*N_FFT`). Shared by the
/// scalar [`compute_frame_column`] and the SIMD batched [`compute_8_columns`]
/// paths so both produce bit-identical columns.
fn power_and_project(fft_out: &[f32], filters: &SparseMelFilters, out: &mut [f32]) {
    let n_fft_bins = filters.fb.n_fft_bins; // 201

    // Power spectrum over one-sided bins: re^2 + im^2 (NOT sqrt magnitude).
    let mut power = [0.0f32; N_FREQ_BINS];
    for (j, p) in power.iter_mut().enumerate() {
        let re = fft_out[2 * j];
        let im = fft_out[2 * j + 1];
        *p = re * re + im * im;
    }

    // Mel projection + log10 floor. Accumulate in f64 like whisper.cpp, but only
    // over each filter's nonzero freq-bin range: the skipped weights are exactly
    // 0.0 and `power` is finite, so `power[k] * 0.0 == +0.0` contributes nothing
    // to the f64 sum — bit-for-bit identical to the dense loop, but ~13x fewer
    // multiply-adds on a real (sparse-triangular) mel filterbank.
    for (j, o) in out.iter_mut().enumerate().take(filters.fb.n_mel) {
        let (start, end) = filters.ranges[j];
        let row = &filters.fb.data[j * n_fft_bins..j * n_fft_bins + n_fft_bins];
        let mut sum = 0.0f64;
        for (&pk, &rk) in power[start..end].iter().zip(row[start..end].iter()) {
            sum += f64::from(pk) * f64::from(rk);
        }
        *o = log10_floor_approx(sum);
    }
}

/// Approximate `log10(max(x, 1e-10))` for the mel projection.
///
/// This deliberately relaxes whisper.cpp's scalar `double log10` by about one
/// f32 ULP on the measured mel range. It is shared by the scalar and SIMD
/// projection paths so internal thread-count and scalar-vs-batched determinism
/// stay exact even though the result is no longer bit-for-bit libm output.
fn log10_floor_approx(x: f64) -> f32 {
    let x = x.max(1e-10);
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let t = (mantissa - 1.0) / (mantissa + 1.0);
    let t2 = t * t;
    let series = 1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0))));
    let ln_m = 2.0 * t * series;
    ((exp as f64 * std::f64::consts::LN_2 + ln_m) * (1.0 / std::f64::consts::LN_10)) as f32
}

fn log10_floor_approx_simd8(x: F64x8) -> FrameLanes {
    use F64x8 as Vf;
    #[cfg(feature = "nightly-simd")]
    use std::simd::num::{SimdInt, SimdUint};
    #[cfg(feature = "nightly-simd")]
    type Vu = std::simd::Simd<u64, FFT_LANES>;
    #[cfg(not(feature = "nightly-simd"))]
    use wide::u64x8 as Vu;

    #[cfg(feature = "nightly-simd")]
    let x = x.simd_max(Vf::splat(1e-10));
    #[cfg(not(feature = "nightly-simd"))]
    let x = x.max(Vf::splat(1e-10));
    let bits: Vu = x.to_bits();
    let biased = (bits >> 52_u64) & Vu::splat(0x7ff);
    #[cfg(feature = "nightly-simd")]
    let exp = (biased.cast::<i64>() - std::simd::Simd::splat(1023)).cast::<f64>();
    #[cfg(not(feature = "nightly-simd"))]
    let exp = (biased.cast_signed() - wide::i64x8::splat(1023)).round_float();
    let mantissa =
        Vf::from_bits((bits & Vu::splat(0x000f_ffff_ffff_ffff)) | Vu::splat(0x3ff0_0000_0000_0000));
    let t = (mantissa - Vf::splat(1.0)) / (mantissa + Vf::splat(1.0));
    let t2 = t * t;
    let series = Vf::splat(1.0)
        + t2 * (Vf::splat(1.0 / 3.0)
            + t2 * (Vf::splat(1.0 / 5.0)
                + t2 * (Vf::splat(1.0 / 7.0) + t2 * Vf::splat(1.0 / 9.0))));
    let ln_m = Vf::splat(2.0) * t * series;
    let log =
        (exp * Vf::splat(std::f64::consts::LN_2) + ln_m) * Vf::splat(1.0 / std::f64::consts::LN_10);
    FrameLanes::from(log.to_array().map(|v| v as f32))
}

/// SIMD-batch equivalent of [`power_and_project`]. Each lane is still
/// accumulated over mel-bin weights in the same `k` order as the scalar helper;
/// this only avoids transposing the whole complex FFT result back into eight
/// scalar spectra before projection.
/// Perf escape hatch (mirrors `FW_FFT_ZEROINIT`): force the scalar per-lane
/// projection accumulator instead of the SIMD f64x8 one. The two are
/// bit-identical (same per-lane `k` order, `+`/`*` unfused), so this is a pure
/// A/B + safety toggle. Off by default.
fn proj_scalar() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("FW_PROJ_SCALAR").is_some())
}

fn power_and_project_simd8(fft_out: &[FrameLanes], filters: &SparseMelFilters, out8: &mut [f32]) {
    let n_fft_bins = filters.fb.n_fft_bins;
    let n_mel = filters.fb.n_mel;
    let scalar = proj_scalar();

    let mut power = [FrameLanes::splat(0.0); N_FREQ_BINS];
    for (j, p) in power.iter_mut().enumerate() {
        let re = fft_out[2 * j];
        let im = fft_out[2 * j + 1];
        *p = re * re + im * im;
    }

    for m in 0..n_mel {
        let (start, end) = filters.ranges[m];
        let row = &filters.fb.data[m * n_fft_bins..m * n_fft_bins + n_fft_bins];
        // Per-lane f64 reduction. Each lane sums over the same mel-bin `k` order
        // (start..end) with `+`/`*` unfused, so both paths are bit-identical to the
        // scalar `power_and_project`. The SIMD path replaces the per-bin `to_array`
        // unpack + 8-wide scalar widen/mul/add with one f64x8 widen+mul+add.
        let acc = if scalar {
            let mut sums = [0.0f64; FFT_LANES];
            for (&pk, &rk) in power[start..end].iter().zip(row[start..end].iter()) {
                let lanes = pk.to_array();
                let weight = f64::from(rk);
                for lane in 0..FFT_LANES {
                    sums[lane] += f64::from(lanes[lane]) * weight;
                }
            }
            F64x8::from(sums)
        } else {
            let mut acc = F64x8::splat(0.0);
            for (&pk, &rk) in power[start..end].iter().zip(row[start..end].iter()) {
                acc += F64x8::from(pk.to_array().map(f64::from)) * F64x8::splat(f64::from(rk));
            }
            acc
        };
        let logs = log10_floor_approx_simd8(acc).to_array();
        for lane in 0..FFT_LANES {
            out8[lane * n_mel + m] = logs[lane];
        }
    }
}

/// Perf escape hatch: allocate the FFT scratch fresh per 8-frame batch (the old
/// behaviour) instead of reusing one buffer across a worker's batches. Off by
/// default — reuse is the win (perf profile: per-batch alloc spent ~17% of mel in
/// `memset` + ~8% in malloc/free). For A/B.
fn mel_scratch_noreuse() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("FW_MEL_NOREUSE").is_some())
}

/// Reusable per-worker FFT scratch — `fft_in` (windowed SoA input) and `fft_out`
/// (the one-sided spectrum). Allocated once per worker and reused across all its
/// 8-frame batches. `fft_out` is zero-initialised ONCE; the FFT overwrites the
/// SAME fixed set of output slots every batch (the butterfly pattern is
/// data-independent), so any never-written slot keeps its initial zero —
/// bit-identical to per-batch zero-init, but without the per-batch memset+alloc.
/// Reuse also keeps the pages warm, sidestepping the first-touch page-fault cost
/// that made an *uninit* `fft_out` a regression (NEGATIVE_EVIDENCE `894cf1f`).
struct MelFftScratch {
    fft_in: Vec<FrameLanes>,
    fft_out: Vec<FrameLanes>,
    zf: Vec<FrameLanes>,
    cfft: Vec<CfftLevelScratch>,
}

/// One radix-2 recursion level's reusable buffers for [`cfft_simd8`]: the
/// even/odd deinterleave inputs and their sub-FFT outputs. The recursion's
/// siblings are sequential and its buffer sizes are data-independent, so ONE
/// buffer set per depth is reused across all sibling calls AND all batches —
/// replacing ~28 `Vec` alloc/free per 8-frame batch (the per-batch malloc churn
/// the perf profile attributed to `_int_malloc`/`_int_free`).
struct CfftLevelScratch {
    even: Vec<FrameLanes>,
    odd: Vec<FrameLanes>,
    even_fft: Vec<FrameLanes>,
    odd_fft: Vec<FrameLanes>,
}

impl MelFftScratch {
    fn new() -> Self {
        let out_len = if fft_top_full() {
            2 * N_FFT
        } else {
            2 * N_FREQ_BINS
        };
        // The two-for-one `cfft_simd8` recursion starts at `n = N_FFT/2` and
        // halves while even; each level's four buffers are size `2*half == n`.
        let mut cfft = Vec::new();
        let mut m = N_FFT / 2;
        while m > 1 && m.is_multiple_of(2) {
            cfft.push(CfftLevelScratch {
                even: vec![FrameLanes::splat(0.0); m],
                odd: vec![FrameLanes::splat(0.0); m],
                even_fft: vec![FrameLanes::splat(0.0); m],
                odd_fft: vec![FrameLanes::splat(0.0); m],
            });
            m /= 2;
        }
        Self {
            fft_in: vec![FrameLanes::splat(0.0); N_FFT],
            fft_out: vec![FrameLanes::splat(0.0); out_len],
            zf: vec![FrameLanes::splat(0.0); N_FFT],
            cfft,
        }
    }
}

/// Compute 8 FULLY-VALID frames' mel columns at once via the frame-batched FFT.
/// Frames `frame_base .. frame_base + FFT_LANES` must each be fully inside
/// `valid_len` (`offset + N_FFT <= valid_len`), so every window is a complete,
/// unpadded `N_FFT` frame. Output is frame-major: `out8[lane * n_mel + mel]`.
/// Bit-identical to `FFT_LANES` scalar [`compute_frame_column`] calls.
fn compute_8_columns(
    frame_base: usize,
    padded: &[f32],
    hann: &[f32; N_FFT],
    filters: &SparseMelFilters,
    twiddles: &FftTwiddles,
    out8: &mut [f32],
    scratch: &mut MelFftScratch,
) {
    // Structure-of-arrays windowed input: lane L holds frame (frame_base + L).
    // Overwritten in place (every slot is written) — no dead zero-init.
    for (j, slot) in scratch.fft_in.iter_mut().enumerate() {
        let mut lanes = [0.0f32; FFT_LANES];
        for (lane, l) in lanes.iter_mut().enumerate() {
            let offset = (frame_base + lane) * HOP;
            *l = hann[j] * padded[offset + j];
        }
        *slot = FrameLanes::from(lanes);
    }

    // `fft_out` is reused (zeroed once at construction); disjoint field borrows
    // let the FFT read `fft_in` and write `fft_out` from the same scratch.
    if rfft_enabled() {
        fft_simd8_twoforone(
            &scratch.fft_in,
            &mut scratch.fft_out,
            &twiddles.levels,
            &twiddles.base,
            &mut scratch.zf,
            &mut scratch.cfft,
        );
    } else if fft_top_full() {
        fft_simd8(
            &scratch.fft_in,
            &mut scratch.fft_out,
            &twiddles.levels,
            &twiddles.base,
        );
    } else {
        fft_simd8_onesided(
            &scratch.fft_in,
            &mut scratch.fft_out,
            &twiddles.levels,
            &twiddles.base,
        );
    }
    power_and_project_simd8(&scratch.fft_out, filters, out8);
}

/// Optional `FW_MEL_THREADS` override for the mel worker count (A/B sweep).
fn mel_threads_override() -> Option<usize> {
    use std::sync::OnceLock;
    static V: OnceLock<Option<usize>> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("FW_MEL_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
    })
}

/// At most 64 KiB of copying, initialization, or normalization between
/// cancellation checks. FFT workers check once per eight-frame SIMD batch.
const MEL_CHECKPOINT_VALUES: usize = 16_384;

fn zeroed_mel_buffer(
    len: usize,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Vec<f32>> {
    checkpoint()?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|error| FwError::InvalidRequest(format!("cannot allocate mel values: {error}")))?;
    while data.len() < len {
        checkpoint()?;
        data.resize(
            data.len().saturating_add(MEL_CHECKPOINT_VALUES).min(len),
            0.0,
        );
    }
    Ok(data)
}

/// Borrow a window of the conceptual padded signal. Interior spans use the
/// caller's PCM directly; only the leading reflection and trailing zeros need
/// the fixed-size scratch. Absolute padded offsets preserve the original
/// 200-sample reflection even when a worker begins between FFT batch boundaries.
fn padded_sample_window<'a>(
    samples: &'a [f32],
    offset: usize,
    length: usize,
    scratch: &'a mut [f32; FFT_BATCH_SAMPLES],
) -> &'a [f32] {
    const PAD: usize = N_FFT / 2;
    if let Some(start) = offset.checked_sub(PAD)
        && let Some(end) = start.checked_add(length)
        && let Some(window) = samples.get(start..end)
    {
        return window;
    }

    let window = &mut scratch[..length];
    window.fill(0.0);
    let leading = PAD.saturating_sub(offset).min(length);
    for (index, slot) in window[..leading].iter_mut().enumerate() {
        // The legacy pad is samples[1..=200] reversed, shortened on tiny
        // signals. Reflection excludes sample zero and abuts the real audio.
        if let Some(&sample) = samples.get(PAD - offset - index) {
            *slot = sample;
        }
    }
    let start = offset.saturating_sub(PAD);
    let count = samples.len().saturating_sub(start).min(length - leading);
    if count > 0 {
        window[leading..leading + count].copy_from_slice(&samples[start..start + count]);
    }
    window
}

/// Both paths address the same conceptual reflected-and-zero-padded signal.
/// A spooled frontend retains just one already-padded block; resident callers
/// keep borrowing their PCM and synthesize only FFT boundary windows.
#[derive(Clone, Copy)]
enum MelPcm<'a> {
    Resident(&'a [f32]),
    #[cfg(not(target_arch = "wasm32"))]
    Block {
        samples: &'a [f32],
        padded_offset: usize,
        total_samples: usize,
    },
}

impl MelPcm<'_> {
    fn n_samples(self) -> usize {
        match self {
            Self::Resident(samples) => samples.len(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Block { total_samples, .. } => total_samples,
        }
    }

    fn window<'a>(
        &'a self,
        offset: usize,
        length: usize,
        scratch: &'a mut [f32; FFT_BATCH_SAMPLES],
    ) -> &'a [f32] {
        match *self {
            Self::Resident(samples) => padded_sample_window(samples, offset, length, scratch),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Block {
                samples,
                padded_offset,
                ..
            } => {
                let local = offset - padded_offset;
                &samples[local..local + length]
            }
        }
    }
}

/// Scratch depends on the model's mel width, never on the recording length or
/// the number of frames assigned to this worker. The final mel-major buffer is
/// partitioned into disjoint row slices, so no second full spectrogram is kept.
struct MelFrameScratch {
    columns: Vec<f32>,
    padding: [f32; FFT_BATCH_SAMPLES],
    fft: Option<MelFftScratch>,
}

impl MelFrameScratch {
    fn new(n_mel: usize, checkpoint: &(dyn Fn() -> FwResult<()> + Sync)) -> FwResult<Self> {
        let values = n_mel.checked_mul(FFT_LANES).ok_or_else(|| {
            FwError::InvalidRequest("mel worker scratch size overflow".to_owned())
        })?;
        Ok(Self {
            columns: zeroed_mel_buffer(values, checkpoint)?,
            padding: [0.0; FFT_BATCH_SAMPLES],
            fft: (!mel_scratch_noreuse()).then(MelFftScratch::new),
        })
    }
}

/// Fill one worker's frame range directly into its disjoint portion of each
/// output row. FFT arithmetic and the scalar partial-frame tail are identical
/// to the full-padded frontend; normalization remains a single whole-clip pass.
fn compute_mel_frames(
    samples: MelPcm<'_>,
    filters: &SparseMelFilters<'_>,
    frame_start: usize,
    rows: &mut [&mut [f32]],
    scratch: &mut MelFrameScratch,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<()> {
    checkpoint()?;
    let n_mel = filters.fb.n_mel;
    let frames = rows[0].len();
    debug_assert_eq!(rows.len(), n_mel);
    debug_assert!(rows.iter().all(|row| row.len() == frames));
    let frame_end = frame_start + frames;
    let valid_len = samples.n_samples() + N_FFT / 2;
    let n_full = if valid_len >= N_FFT {
        (valid_len - N_FFT) / HOP + 1
    } else {
        0
    };
    let full_end = frame_end.min(n_full);
    let hann = cached_hann_window();
    let twiddles = cached_fft_twiddles();
    let mut frame = frame_start;
    while frame + FFT_LANES <= full_end {
        checkpoint()?;
        let pcm = samples.window(frame * HOP, FFT_BATCH_SAMPLES, &mut scratch.padding);
        let mut per_batch;
        let fft = match scratch.fft.as_mut() {
            Some(fft) => fft,
            None => {
                per_batch = MelFftScratch::new();
                &mut per_batch
            }
        };
        compute_8_columns(0, pcm, hann, filters, twiddles, &mut scratch.columns, fft);
        let local = frame - frame_start;
        for (mel, row) in rows.iter_mut().enumerate() {
            for (lane, value) in row[local..local + FFT_LANES].iter_mut().enumerate() {
                *value = scratch.columns[lane * n_mel + mel];
            }
        }
        frame += FFT_LANES;
    }
    while frame < frame_end {
        let local = frame - frame_start;
        if local.is_multiple_of(FFT_LANES) {
            checkpoint()?;
        }
        let offset = frame * HOP;
        let pcm = samples.window(offset, N_FFT, &mut scratch.padding);
        compute_frame_column(
            0,
            pcm,
            valid_len.saturating_sub(offset),
            hann,
            filters,
            twiddles,
            &mut scratch.columns[..n_mel],
        );
        for (mel, row) in rows.iter_mut().enumerate() {
            row[local] = scratch.columns[mel];
        }
        frame += 1;
    }
    checkpoint()
}

fn compute_mel_block(
    samples: MelPcm<'_>,
    filters: &SparseMelFilters<'_>,
    frame_start: usize,
    data: &mut [f32],
    n_threads: usize,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<()> {
    checkpoint()?;
    let n_mel = filters.fb.n_mel;
    let n_frames = data.len() / n_mel;

    // mel is compute-bound FFT-per-frame (embarrassingly parallel) and the output
    // is bit-identical for any thread count, so it can use more workers than the
    // decode's `n_threads` hint. `FW_MEL_THREADS` overrides for the A/B sweep.
    let n_threads = mel_threads_override()
        .unwrap_or(n_threads)
        .max(1)
        .min(n_frames.max(1));

    // Split every mel-major row by the same frame partition. Each worker owns
    // one disjoint slice of every row and can scatter its eight-frame scratch
    // directly into the final output without synchronization or a second full
    // spectrogram. Ownership of the row slices proves writes cannot overlap.
    let frames_per_thread = n_frames.div_ceil(n_threads);
    let worker_count = n_frames.div_ceil(frames_per_thread);
    let mut worker_rows: Vec<Vec<&mut [f32]>> = (0..worker_count)
        .map(|_| Vec::with_capacity(n_mel))
        .collect();
    for row in data.chunks_exact_mut(n_frames) {
        checkpoint()?;
        for (worker, slice) in worker_rows
            .iter_mut()
            .zip(row.chunks_mut(frames_per_thread))
        {
            worker.push(slice);
        }
    }

    let worker_results: Vec<FwResult<()>> = crate::native_engine::plat::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for (worker, mut rows) in worker_rows.into_iter().enumerate() {
            let filters_ref = filters;
            handles.push(scope.spawn(move || {
                let mut scratch = MelFrameScratch::new(n_mel, checkpoint)?;
                compute_mel_frames(
                    samples,
                    filters_ref,
                    frame_start + worker * frames_per_thread,
                    &mut rows,
                    &mut scratch,
                    checkpoint,
                )
            }));
        }
        handles
            .into_iter()
            .map(|handle| match handle.join() {
                Ok(result) => result,
                // Preserve a callback or kernel panic on the owning thread
                // rather than silently dropping frames.
                Err(payload) => std::panic::resume_unwind(payload),
            })
            .collect()
    });
    // Join every handle before propagating any error. In particular, an early
    // failed worker must not leave sibling work running after the caller sees
    // cancellation (including the platform's deferred-scope implementation).
    for result in worker_results {
        result?;
    }

    checkpoint()
}

fn mel_geometry(samples: usize, filters: &MelFilterbank) -> FwResult<(usize, usize)> {
    if filters.n_fft_bins != N_FREQ_BINS {
        return Err(FwError::InvalidRequest(format!(
            "mel filterbank has {} bins, expected {N_FREQ_BINS} (N_FFT/2+1)",
            filters.n_fft_bins
        )));
    }
    if filters.n_mel == 0 {
        return Err(FwError::InvalidRequest(
            "mel filterbank has zero mel bins".to_string(),
        ));
    }
    let padded_len = samples
        .checked_add(N_SAMPLES_30S + N_FFT)
        .ok_or_else(|| FwError::InvalidRequest("mel padded sample count overflow".to_owned()))?;
    let n_frames = (padded_len - N_FFT) / HOP;
    let values = filters
        .n_mel
        .checked_mul(n_frames)
        .ok_or_else(|| FwError::InvalidRequest("mel value count overflow".to_owned()))?;
    Ok((n_frames, values))
}

/// Compute the log-mel spectrogram for the full padded input.
///
/// `samples` is raw 16 kHz mono f32 PCM. The returned [`Mel`] covers the
/// full padded signal (`n_frames = (padded_len - N_FFT) / HOP`); callers slice
/// 30 s windows (3000 frames) out of it with [`chunk_frames`]. Frames are
/// partitioned across the scoped compute pool, with identical results for
/// every thread count. Use [`log_mel_with_checkpoint`] for cancellable work.
/// The PCM remains borrowed and each worker retains only eight mel columns,
/// boundary padding, and fixed FFT scratch in addition to the final output.
///
/// # Errors
/// Returns [`FwError::InvalidRequest`] for invalid filterbank dimensions or
/// an input whose buffers cannot be allocated.
pub fn log_mel(samples: &[f32], filters: &MelFilterbank, n_threads: usize) -> FwResult<Mel> {
    log_mel_with_checkpoint(samples, filters, n_threads, &|| Ok(()))
}

/// Compute the same spectrogram while observing cancellation throughout PCM
/// preparation, FFT work, output assembly, and normalization. The callback
/// may run concurrently on scoped workers; all workers are joined before an
/// error returns, and no partial spectrogram is published.
///
/// # Errors
/// Returns the errors from [`log_mel`] or the caller's checkpoint unchanged.
pub fn log_mel_with_checkpoint(
    samples: &[f32],
    filters: &MelFilterbank,
    n_threads: usize,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Mel> {
    checkpoint()?;
    let (n_frames, values) = mel_geometry(samples.len(), filters)?;
    let n_mel = filters.n_mel;
    // Precompute each mel filter's nonzero range once (real banks are sparse).
    let sparse_filters = SparseMelFilters::new(filters);
    let mut data = zeroed_mel_buffer(values, checkpoint)?;
    compute_mel_block(
        MelPcm::Resident(samples),
        &sparse_filters,
        0,
        &mut data,
        n_threads,
        checkpoint,
    )?;

    normalize_mel(&mut data, checkpoint)?;
    checkpoint()?;
    Ok(Mel {
        n_mel,
        n_frames,
        data,
    })
}

/// About five seconds of frames per disk write batch. Both PCM and unnormalized mel
/// scratch are independent of recording duration; the 240 overlapping PCM
/// samples between adjacent batches preserve the exact FFT windows.
#[cfg(not(target_arch = "wasm32"))]
const SPOOL_BLOCK_FRAMES: usize = 512;
#[cfg(not(target_arch = "wasm32"))]
const SPOOL_PCM_SAMPLES: usize = (SPOOL_BLOCK_FRAMES - 1) * HOP + N_FFT;

/// Raw log-mel values are stored in time-major order. Keeping the whole-clip
/// maximum separately permits exact global normalization during random reads,
/// without a second disk pass or retaining the full spectrogram in memory.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct SpooledMel {
    n_mel: usize,
    n_frames: usize,
    clamp_floor: f32,
    file: std::sync::Mutex<std::fs::File>,
}

#[cfg(not(target_arch = "wasm32"))]
impl MelSource for SpooledMel {
    fn n_mel(&self) -> usize {
        self.n_mel
    }

    fn n_frames(&self) -> usize {
        self.n_frames
    }

    fn time_major_window(
        &self,
        frame_offset: usize,
        n_frames: usize,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Mat> {
        use std::io::{Read, Seek, SeekFrom};

        checkpoint()?;
        let values = n_frames
            .checked_mul(self.n_mel)
            .ok_or_else(|| FwError::InvalidRequest("mel window size overflow".to_owned()))?;
        let mut data = zeroed_mel_buffer(values, checkpoint)?;
        let copy_frames = self.n_frames.saturating_sub(frame_offset).min(n_frames);
        let copy_values = copy_frames * self.n_mel;
        if copy_values > 0 {
            let offset = frame_offset
                .checked_mul(self.n_mel)
                .and_then(|value| u64::try_from(value).ok())
                .and_then(|value| value.checked_mul(4))
                .ok_or_else(|| FwError::InvalidRequest("mel disk offset overflow".to_owned()))?;
            let mut bytes = [0_u8; MEL_CHECKPOINT_VALUES * 4];
            // Hold the lock only while reading, never during encoder work.
            // Every request seeks independently, including overlapping reads
            // from the background prefetch and independent-window workers.
            let mut file = self
                .file
                .lock()
                .map_err(|_| FwError::InvalidRequest("mel spool lock poisoned".to_owned()))?;
            checkpoint()?;
            file.seek(SeekFrom::Start(offset))?;
            for output in data[..copy_values].chunks_mut(MEL_CHECKPOINT_VALUES) {
                checkpoint()?;
                let input = &mut bytes[..output.len() * 4];
                file.read_exact(input)?;
                for (value, encoded) in output.iter_mut().zip(input.chunks_exact(4)) {
                    let mut raw =
                        f32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
                    if raw < self.clamp_floor {
                        raw = self.clamp_floor;
                    }
                    *value = (raw + 4.0) / 4.0;
                }
            }
        }
        for padding in data[copy_values..].chunks_mut(MEL_CHECKPOINT_VALUES) {
            checkpoint()?;
            padding.fill(SILENCE_FLOOR);
        }
        checkpoint()?;
        Ok(Mat::from_vec(n_frames, self.n_mel, data))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_padded_pcm_block(
    source: &mut dyn PcmSource,
    padded_offset: usize,
    output: &mut [f32],
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<()> {
    const PAD: usize = N_FFT / 2;
    for chunk in output.chunks_mut(MEL_CHECKPOINT_VALUES) {
        checkpoint()?;
        chunk.fill(0.0);
    }
    let leading = PAD.saturating_sub(padded_offset).min(output.len());
    let source_start = padded_offset.saturating_sub(PAD);
    let copy_samples = source
        .n_samples()
        .saturating_sub(source_start)
        .min(output.len() - leading);
    if copy_samples > 0 {
        source.read_samples(
            source_start,
            &mut output[leading..leading + copy_samples],
            checkpoint,
        )?;
    }
    if leading > 0 {
        let count = PAD.min(source.n_samples().saturating_sub(1));
        if count > 0 {
            let mut reflection = [0.0; PAD];
            source.read_samples(1, &mut reflection[..count], checkpoint)?;
            for (index, value) in output[..leading].iter_mut().enumerate() {
                let sample_index = PAD - padded_offset - index;
                if sample_index <= count {
                    *value = reflection[sample_index - 1];
                }
            }
        }
    }
    checkpoint()
}

/// Build replayable mel with fixed-size PCM and mel buffers. The temporary
/// file is private and removed when its last owner drops, including error and
/// cancellation paths. I/O failures propagate; they never trigger a fallback
/// allocation proportional to the recording length.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn log_mel_spooled_with_checkpoint(
    source: &mut dyn PcmSource,
    filters: &MelFilterbank,
    n_threads: usize,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<SpooledMel> {
    use std::io::Write;

    checkpoint()?;
    let n_samples = source.n_samples();
    let (n_frames, values) = mel_geometry(n_samples, filters)?;
    let n_mel = filters.n_mel;
    u64::try_from(values)
        .ok()
        .and_then(|count| count.checked_mul(4))
        .ok_or_else(|| FwError::InvalidRequest("mel spool byte count overflow".to_owned()))?;
    let sparse_filters = SparseMelFilters::new(filters);
    let mut pcm = zeroed_mel_buffer(SPOOL_PCM_SAMPLES, checkpoint)?;
    let mut raw_mel = zeroed_mel_buffer(SPOOL_BLOCK_FRAMES * n_mel, checkpoint)?;
    let mut bytes = [0_u8; MEL_CHECKPOINT_VALUES * 4];
    let mut file = tempfile::tempfile()?;
    let mut maximum = f32::NEG_INFINITY;
    for frame_start in (0..n_frames).step_by(SPOOL_BLOCK_FRAMES) {
        checkpoint()?;
        let block_frames = SPOOL_BLOCK_FRAMES.min(n_frames - frame_start);
        let block_samples = (block_frames - 1) * HOP + N_FFT;
        let pcm = &mut pcm[..block_samples];
        let padded_offset = frame_start * HOP;
        read_padded_pcm_block(source, padded_offset, pcm, checkpoint)?;
        let raw_mel = &mut raw_mel[..block_frames * n_mel];
        compute_mel_block(
            MelPcm::Block {
                samples: pcm,
                padded_offset,
                total_samples: n_samples,
            },
            &sparse_filters,
            frame_start,
            raw_mel,
            n_threads,
            checkpoint,
        )?;
        // The worker output stays mel-major; serialize it in encoder order so
        // each future window needs one contiguous read, even across blocks.
        for first in (0..raw_mel.len()).step_by(MEL_CHECKPOINT_VALUES) {
            checkpoint()?;
            let count = MEL_CHECKPOINT_VALUES.min(raw_mel.len() - first);
            for (index, encoded) in bytes[..count * 4].chunks_exact_mut(4).enumerate() {
                let position = first + index;
                let value = raw_mel[(position % n_mel) * block_frames + position / n_mel];
                maximum = maximum.max(value);
                encoded.copy_from_slice(&value.to_le_bytes());
            }
            file.write_all(&bytes[..count * 4])?;
        }
    }
    checkpoint()?;
    file.flush()?;
    checkpoint()?;
    Ok(SpooledMel {
        n_mel,
        n_frames,
        clamp_floor: maximum - 8.0,
        file: std::sync::Mutex::new(file),
    })
}

#[inline]
fn max_lanes(a: FrameLanes, b: FrameLanes) -> FrameLanes {
    #[cfg(feature = "nightly-simd")]
    {
        a.simd_max(b)
    }
    #[cfg(not(feature = "nightly-simd"))]
    {
        a.max(b)
    }
}

fn normalize_mel(data: &mut [f32], checkpoint: &(dyn Fn() -> FwResult<()> + Sync)) -> FwResult<()> {
    // Global clamp + normalize: log_spec = max(log_spec, max - 8); (x + 4) / 4.
    // SIMD over ~240k finite mel values: max-reduction is order-independent, and
    // `simd_max` matches the scalar clamp for finite data, so this is bit-exact.
    {
        let (groups, tail) = data.as_chunks_mut::<FFT_LANES>();
        const GROUPS_PER_CHECK: usize = MEL_CHECKPOINT_VALUES / FFT_LANES;
        let mut acc = FrameLanes::splat(f32::NEG_INFINITY);
        for block in groups.chunks(GROUPS_PER_CHECK) {
            checkpoint()?;
            for &values in block {
                acc = max_lanes(acc, FrameLanes::from(values));
            }
        }
        let mut mmax = acc.to_array().into_iter().fold(f32::NEG_INFINITY, f32::max);
        for &v in tail.iter() {
            if v > mmax {
                mmax = v;
            }
        }

        let floor = mmax - 8.0;
        let floor_v = FrameLanes::splat(floor);
        let four = FrameLanes::splat(4.0);
        for block in groups.chunks_mut(GROUPS_PER_CHECK) {
            checkpoint()?;
            for values in block {
                let v = FrameLanes::from(*values);
                *values = ((max_lanes(v, floor_v) + four) / four).to_array();
            }
        }
        for v in tail {
            if *v < floor {
                *v = floor;
            }
            *v = (*v + 4.0) / 4.0;
        }
    }

    checkpoint()
}

/// Slice a window of `n_frames` frames from `mel` starting at `frame_offset`,
/// zero-padding (with the post-normalization [`SILENCE_FLOOR`]) past the end.
///
/// whisper.cpp pads the *encoder input* mel with the noise-floor value (the
/// normalized `log10(1e-10)` ⇒ `-1.5`), NOT raw zeros — because the entire mel
/// has already been clamped and normalized before it reaches the encoder. This
/// helper reproduces that: a window extending past the real data is filled with
/// [`SILENCE_FLOOR`].
#[must_use]
pub fn chunk_frames(mel: &Mel, frame_offset: usize, n_frames: usize) -> Mel {
    let copy_frames = mel.n_frames.saturating_sub(frame_offset).min(n_frames);
    let pad_frames = n_frames - copy_frames;
    let mut data = Vec::with_capacity(mel.n_mel * n_frames);
    for m in 0..mel.n_mel {
        if copy_frames > 0 {
            let src = m * mel.n_frames + frame_offset;
            data.extend_from_slice(&mel.data[src..src + copy_frames]);
        }
        if pad_frames > 0 {
            data.resize(data.len() + pad_frames, SILENCE_FLOOR);
        }
    }
    Mel {
        n_mel: mel.n_mel,
        n_frames,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// bd-4ep1: the Hann window and FFT twiddle tables are built at runtime
    /// from f64 `cos`/`sin`. If the platform libm differs anywhere by 1 ulp,
    /// these constants differ, and the epsilon enters at the very head of
    /// the mel pipeline. Fingerprints must be IDENTICAL on every target.
    #[test]
    fn transcendental_tables_are_cross_platform_identical() {
        let fp32 = |slice: &[f32]| {
            slice.iter().fold(0xC0FFEEu64, |h, v| {
                h.rotate_left(7) ^ (v.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            })
        };
        let hann = cached_hann_window();
        eprintln!("FP-HANN {:016x}", fp32(hann));

        let tw = cached_fft_twiddles();
        // Fingerprint every level's cos/sin tables plus the odd base table.
        for (li, lvl) in tw.levels.iter().enumerate() {
            eprintln!(
                "FP-TWIDDLE level={li} half={} cos={:016x} neg_sin={:016x}",
                lvl.half,
                fp32(&lvl.cos),
                fp32(&lvl.neg_sin)
            );
        }
        eprintln!(
            "FP-DFT-BASE n={} cos={:016x} sin={:016x} r5_c5={:016x} r5_s5={:016x} r5_c25={:016x} r5_s25={:016x}",
            tw.base.n,
            fp32(&tw.base.cos),
            fp32(&tw.base.sin),
            fp32(&tw.base.r5_c5),
            fp32(&tw.base.r5_s5),
            fp32(&tw.base.r5_c25),
            fp32(&tw.base.r5_s25)
        );
    }

    /// Deterministic LCG (no `rand` dependency). glibc constants.
    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_f32(&mut self) -> f32 {
            // x_{n+1} = (a*x + c) mod 2^31
            self.0 = self.0.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
            // map to [-1, 1)
            (self.0 as f32 / (1u32 << 30) as f32) - 1.0
        }
    }

    /// Independent naive DFT reference (computed fully in f64 then narrowed).
    fn naive_dft(input: &[f32]) -> Vec<(f64, f64)> {
        let n = input.len();
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (j, &x) in input.iter().enumerate() {
                let theta = (2.0 * PI * (k * j) as f64) / n as f64;
                re += f64::from(x) * theta.cos();
                im -= f64::from(x) * theta.sin();
            }
            out.push((re, im));
        }
        out
    }

    fn fft_to_complex(input: &[f32]) -> Vec<(f64, f64)> {
        let tw = FftTwiddles::build(input.len());
        let mut out = vec![0.0f32; 2 * input.len()];
        fft(input, &mut out, &tw.levels, &tw.base);
        (0..input.len())
            .map(|k| (f64::from(out[2 * k]), f64::from(out[2 * k + 1])))
            .collect()
    }

    #[test]
    fn real_fft_512_matches_independent_naive_dft() {
        // `naive_dft` is an independent O(N^2), f64 reference. This establishes
        // mathematical correctness of the reusable primitive; it intentionally
        // does not borrow a tolerance from any model-oracle pilot.
        for seed in [0x0512_FF71_u64, 0xDEAD_BEEF, 0x1234_5678] {
            let mut lcg = Lcg::new(seed);
            let mut input = [0.0_f32; REAL_FFT_512_LEN];
            for sample in &mut input {
                *sample = lcg.next_f32();
            }

            let mut got = [(0.0_f32, 0.0_f32); REAL_FFT_512_BINS];
            real_fft_512(&input, &mut got).expect("512-point FFT");
            let want = naive_dft(&input);
            for (bin, (&(got_re, got_im), &(want_re, want_im))) in
                got.iter().zip(want[..REAL_FFT_512_BINS].iter()).enumerate()
            {
                let error = (f64::from(got_re) - want_re)
                    .abs()
                    .max((f64::from(got_im) - want_im).abs());
                let bin_scale = want_re.abs().max(want_im.abs());
                let tolerance = 2e-5 + 5e-6 * bin_scale;
                assert!(
                    error <= tolerance,
                    "512-point FFT bin {bin} error {error} exceeds per-bin tolerance {tolerance}"
                );
            }
        }
    }

    #[test]
    fn real_fft_512_resolves_dc_nyquist_tone_and_near_cancellation() {
        let mut spectrum = [(0.0_f32, 0.0_f32); REAL_FFT_512_BINS];

        let dc = [0.25_f32; REAL_FFT_512_LEN];
        real_fft_512(&dc, &mut spectrum).expect("DC FFT");
        assert_eq!(spectrum[0], (128.0, 0.0));
        assert!(spectrum[1..].iter().all(|&(re, im)| re == 0.0 && im == 0.0));

        let nyquist = std::array::from_fn(|index| if index % 2 == 0 { 0.25 } else { -0.25 });
        real_fft_512(&nyquist, &mut spectrum).expect("Nyquist FFT");
        assert_eq!(spectrum[REAL_FFT_512_BINS - 1], (128.0, 0.0));
        assert!(
            spectrum[..REAL_FFT_512_BINS - 1]
                .iter()
                .all(|&(re, im)| re == 0.0 && im == 0.0)
        );

        const TONE_BIN: usize = 37;
        let tone = std::array::from_fn(|sample| {
            (2.0 * PI * TONE_BIN as f64 * sample as f64 / REAL_FFT_512_LEN as f64).cos() as f32
        });
        real_fft_512(&tone, &mut spectrum).expect("single-bin tone FFT");
        let reference = naive_dft(&tone);
        for (bin, (&(got_re, got_im), &(want_re, want_im))) in spectrum
            .iter()
            .zip(reference[..REAL_FFT_512_BINS].iter())
            .enumerate()
        {
            let error = (f64::from(got_re) - want_re)
                .abs()
                .max((f64::from(got_im) - want_im).abs());
            let tolerance = if bin == TONE_BIN { 1.5e-3 } else { 3e-5 };
            assert!(
                error <= tolerance,
                "single-tone bin {bin} error {error} exceeds absolute tolerance {tolerance}"
            );
        }

        let mut cancellation = [0.0_f32; REAL_FFT_512_LEN];
        for (index, sample) in cancellation.iter_mut().enumerate() {
            *sample = if index.is_multiple_of(2) {
                1.0
            } else {
                -1.0 + f32::EPSILON
            };
        }
        real_fft_512(&cancellation, &mut spectrum).expect("near-cancelling FFT");
        let reference = naive_dft(&cancellation);
        for bin in [0, 1, 127, 255] {
            let error = (f64::from(spectrum[bin].0) - reference[bin].0)
                .abs()
                .max((f64::from(spectrum[bin].1) - reference[bin].1).abs());
            assert!(
                error <= 3e-5,
                "near-cancellation bin {bin} absolute error {error}"
            );
        }
    }

    #[test]
    fn real_fft_512_handles_impulse_and_rejects_nonfinite_input() {
        let mut impulse = [0.0_f32; REAL_FFT_512_LEN];
        impulse[0] = 1.0;
        let mut spectrum = [(0.0_f32, 0.0_f32); REAL_FFT_512_BINS];
        real_fft_512(&impulse, &mut spectrum).expect("impulse FFT");
        assert!(spectrum.iter().all(|&(re, im)| re == 1.0 && im == 0.0));

        impulse[17] = f32::NAN;
        let error = real_fft_512(&impulse, &mut spectrum)
            .expect_err("non-finite FFT input must fail closed");
        assert!(error.to_string().contains("non-finite"));
    }

    /// Inline-transcendental copy of the PRE-optimization recursive FFT/DFT,
    /// exactly as whisper.cpp's `fft`/`dft`. Retained only to prove the
    /// twiddle-table rewrite is bit-for-bit identical (the conformance contract).
    fn dft_reference(input: &[f32], out: &mut [f32]) {
        let n = input.len();
        for k in 0..n {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for (j, &x) in input.iter().enumerate() {
                let theta = (2.0 * PI * (k * j) as f64) / n as f64;
                re += x * theta.cos() as f32;
                im -= x * theta.sin() as f32;
            }
            out[2 * k] = re;
            out[2 * k + 1] = im;
        }
    }

    fn fft_reference(input: &[f32], out: &mut [f32]) {
        let n = input.len();
        if n == 1 {
            out[0] = input[0];
            out[1] = 0.0;
            return;
        }
        if n % 2 == 1 {
            dft_reference(input, out);
            return;
        }
        let half = n / 2;
        let mut even = vec![0.0f32; half];
        let mut odd = vec![0.0f32; half];
        for i in 0..half {
            even[i] = input[2 * i];
            odd[i] = input[2 * i + 1];
        }
        let mut even_fft = vec![0.0f32; 2 * half];
        let mut odd_fft = vec![0.0f32; 2 * half];
        fft_reference(&even, &mut even_fft);
        fft_reference(&odd, &mut odd_fft);
        for k in 0..half {
            let theta = (2.0 * PI * k as f64) / n as f64;
            let re = theta.cos() as f32;
            let im = -(theta.sin() as f32);
            let re_odd = odd_fft[2 * k];
            let im_odd = odd_fft[2 * k + 1];
            let e_re = even_fft[2 * k];
            let e_im = even_fft[2 * k + 1];
            out[2 * k] = e_re + re * re_odd - im * im_odd;
            out[2 * k + 1] = e_im + re * im_odd + im * re_odd;
            out[2 * (k + half)] = e_re - re * re_odd + im * im_odd;
            out[2 * (k + half) + 1] = e_im - re * im_odd - im * re_odd;
        }
    }

    #[test]
    fn fft_twiddle_table_matches_inline_reference() {
        // Compare the table-driven FFT against the inline-transcendental
        // reference over many random frames at the production width (400) plus a
        // spread of even/odd/power-of-two sizes that exercise every recursion
        // and base-case path.
        //
        // For widths whose odd base factor is NOT 25 the FFT MUST stay bit-exact
        // vs the reference (the twiddle table is a pure precompute of the same
        // arithmetic). Widths whose base case IS the n==25 factor use the
        // deliberate radix-5 relaxation (documented in the module header): a
        // *different*, more-accurate algorithm that diverges from the naive
        // inline DFT by ~1e-7. Those are checked at the same `rel<1e-4` bound as
        // `fft_matches_naive_dft` and the conformance gate — tight enough that a
        // real radix-5 bug (which diverges ~0.1) still fails loudly.
        for &n in &[N_FFT, 200usize, 100, 50, 25, 256, 8, 5, 2, 1] {
            // The FFT peels factors of 2 until the remaining odd factor is the
            // DFT base case; radix-5 fires iff that factor is 25.
            let mut odd = n;
            while odd.is_multiple_of(2) && odd > 1 {
                odd /= 2;
            }
            let uses_radix5 = odd == 25;
            let tw = FftTwiddles::build(n);
            for seed in 0..64u64 {
                let mut lcg = Lcg::new(
                    0x9E37_79B9 ^ (n as u64).wrapping_mul(2_654_435_761).wrapping_add(seed),
                );
                let input: Vec<f32> = (0..n).map(|_| lcg.next_f32()).collect();
                let mut got = vec![0.0f32; 2 * n];
                let mut want = vec![0.0f32; 2 * n];
                fft(&input, &mut got, &tw.levels, &tw.base);
                fft_reference(&input, &mut want);
                if uses_radix5 {
                    let scale: f64 = want
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| (f64::from(c[0]).powi(2) + f64::from(c[1]).powi(2)).sqrt())
                        .fold(0.0f64, f64::max)
                        .max(1e-9);
                    for (g, w) in got.iter().zip(want.iter()) {
                        let rel = (f64::from(*g) - f64::from(*w)).abs() / scale;
                        assert!(
                            rel < 1e-4,
                            "radix-5 FFT diverged from naive reference beyond \
                             transcription tolerance at N={n} seed={seed}: rel={rel}"
                        );
                    }
                } else {
                    assert_eq!(
                        got, want,
                        "twiddle FFT diverged from inline reference at N={n} seed={seed}"
                    );
                }
            }
        }
    }

    #[test]
    fn fft_twoforone_matches_fft() {
        // The two-for-one real FFT must match the production `fft` over ALL bins
        // at the mel width within transcription tolerance (it changes float op
        // order, diverging ~1e-7). N=400 is the only production width; N/2=200
        // bottoms at the radix-5 base (200 = 8*25). A real bug diverges ~0.1.
        let tw = FftTwiddles::build(N_FFT);
        for seed in 0..48u64 {
            let mut lcg = Lcg::new(0x2F01_BEEF ^ seed.wrapping_mul(2_654_435_761));
            let input: Vec<f32> = (0..N_FFT).map(|_| lcg.next_f32()).collect();
            let mut got = vec![0.0f32; 2 * N_FFT];
            let mut want = vec![0.0f32; 2 * N_FFT];
            fft_twoforone(&input, &mut got, &tw.levels, &tw.base);
            fft(&input, &mut want, &tw.levels, &tw.base);
            let scale: f64 = want
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| (f64::from(c[0]).powi(2) + f64::from(c[1]).powi(2)).sqrt())
                .fold(0.0f64, f64::max)
                .max(1e-9);
            for b in 0..2 * N_FFT {
                let rel = (f64::from(got[b]) - f64::from(want[b])).abs() / scale;
                assert!(
                    rel < 1e-5,
                    "two-for-one diverged from fft at seed={seed} idx={b}: rel={rel}"
                );
            }
        }
    }

    #[test]
    fn fft_matches_naive_dft() {
        for &n in &[400usize, 256, 200, 5] {
            let mut lcg = Lcg::new(0xDEAD_BEEF ^ n as u64);
            let input: Vec<f32> = (0..n).map(|_| lcg.next_f32()).collect();

            let got = fft_to_complex(&input);
            let want = naive_dft(&input);

            // reference energy scale for relative error
            let scale: f64 = want
                .iter()
                .map(|(re, im)| (re * re + im * im).sqrt())
                .fold(0.0f64, f64::max)
                .max(1e-9);

            for k in 0..n {
                let dre = (got[k].0 - want[k].0).abs();
                let dim = (got[k].1 - want[k].1).abs();
                let rel = (dre.max(dim)) / scale;
                assert!(
                    rel < 1e-4,
                    "N={n} k={k} rel={rel} got={:?} want={:?}",
                    got[k],
                    want[k]
                );
            }
        }
    }

    #[test]
    fn fft_parseval() {
        // sum |x|^2 == (1/N) sum |X|^2
        for &n in &[400usize, 200, 256] {
            let mut lcg = Lcg::new(0x1234_5678 ^ n as u64);
            let input: Vec<f32> = (0..n).map(|_| lcg.next_f32()).collect();
            let time_energy: f64 = input.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let spec = fft_to_complex(&input);
            let freq_energy: f64 =
                spec.iter().map(|(re, im)| re * re + im * im).sum::<f64>() / n as f64;
            let rel = (time_energy - freq_energy).abs() / time_energy.max(1e-9);
            assert!(rel < 1e-4, "Parseval N={n} rel={rel}");
        }
    }

    #[test]
    fn log10_floor_simd8_matches_scalar_at_exponent_and_floor_boundaries() {
        let floor = 1e-10_f64;
        let values = [
            0.0,
            floor.next_down(),
            floor,
            floor.next_up(),
            1.0_f64.next_down(),
            1.0,
            2.0_f64.next_up(),
            f64::MAX,
        ];
        let actual = log10_floor_approx_simd8(F64x8::from(values)).to_array();
        assert_eq!(
            actual.map(f32::to_bits),
            values.map(|value| log10_floor_approx(value).to_bits())
        );
    }

    #[test]
    fn fft_simd8_twoforone_matches_scalar() {
        // The SIMD two-for-one (one-sided) must be byte-identical PER LANE to the
        // scalar `fft_twoforone` over the bins mel reads (`0..=N_FFT/2`). This is
        // what preserves `determinism_across_thread_counts` once FW_RFFT flips on:
        // the SIMD-batch path and the scalar-remainder path produce identical mel.
        let tw = FftTwiddles::build(N_FFT);
        let mut lcg = Lcg::new(0x7F0F_2F01);
        let used = 2 * (N_FFT / 2) + 2; // re+im of bins 0..=N_FFT/2
        for _round in 0..32 {
            let frames: Vec<[f32; N_FFT]> = (0..FFT_LANES)
                .map(|_| {
                    let mut f = [0.0f32; N_FFT];
                    for x in &mut f {
                        *x = lcg.next_f32();
                    }
                    f
                })
                .collect();
            let mut vin = vec![FrameLanes::splat(0.0); N_FFT];
            for (j, slot) in vin.iter_mut().enumerate() {
                let mut a = [0.0f32; FFT_LANES];
                for (lane, al) in a.iter_mut().enumerate() {
                    *al = frames[lane][j];
                }
                *slot = FrameLanes::from(a);
            }
            let mut vout = vec![FrameLanes::splat(0.0); 2 * N_FFT];
            let mut scratch = MelFftScratch::new();
            fft_simd8_twoforone(
                &vin,
                &mut vout,
                &tw.levels,
                &tw.base,
                &mut scratch.zf,
                &mut scratch.cfft,
            );
            for (lane, frame) in frames.iter().enumerate() {
                let mut sout = vec![0.0f32; 2 * N_FFT];
                fft_twoforone(frame, &mut sout, &tw.levels, &tw.base);
                for b in 0..used {
                    assert_eq!(
                        vout[b].to_array()[lane].to_bits(),
                        sout[b].to_bits(),
                        "lane {lane} bin-idx {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn fft_simd8_matches_scalar_bit_exact() {
        // Frame-batched f32x8 FFT must be byte-identical to the scalar FFT per
        // lane (frame): IEEE f32 SIMD lanes == scalar f32, no FMA contraction.
        // Guards the whole SIMD mel fast path (the only new arithmetic;
        // power+projection is the shared, separately-tested helper).
        let tw = FftTwiddles::build(N_FFT);
        let mut lcg = Lcg::new(0x0051_1D80);
        for _round in 0..32 {
            let frames: Vec<[f32; N_FFT]> = (0..FFT_LANES)
                .map(|_| {
                    let mut f = [0.0f32; N_FFT];
                    for x in &mut f {
                        *x = lcg.next_f32();
                    }
                    f
                })
                .collect();
            let mut vin = vec![FrameLanes::splat(0.0); N_FFT];
            for (j, slot) in vin.iter_mut().enumerate() {
                let mut a = [0.0f32; FFT_LANES];
                for (lane, al) in a.iter_mut().enumerate() {
                    *al = frames[lane][j];
                }
                *slot = FrameLanes::from(a);
            }
            let mut vout = vec![FrameLanes::splat(0.0); 2 * N_FFT];
            fft_simd8(&vin, &mut vout, &tw.levels, &tw.base);
            for (lane, frame) in frames.iter().enumerate() {
                let mut sout = vec![0.0f32; 2 * N_FFT];
                fft(frame, &mut sout, &tw.levels, &tw.base);
                for (b, &sv) in sout.iter().enumerate() {
                    assert_eq!(
                        vout[b].to_array()[lane].to_bits(),
                        sv.to_bits(),
                        "lane {lane} bin {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn fft_simd8_onesided_matches_full_on_used_bins() {
        // The one-sided top-level FFT must be byte-identical to the full
        // `fft_simd8` over exactly the bins the mel power spectrum reads
        // (`0..=N_FFT/2` = 0..=200, i.e. interleaved indices `0..2*(N_FFT/2)+2`).
        // The upper bins it skips are unread, so they are intentionally NOT
        // compared. This is what makes skipping them safe.
        let tw = FftTwiddles::build(N_FFT);
        let mut lcg = Lcg::new(0x07E5_1DED);
        let used = 2 * (N_FFT / 2) + 2; // re+im of bins 0..=200
        for _round in 0..32 {
            let mut vin = vec![FrameLanes::splat(0.0); N_FFT];
            for slot in &mut vin {
                let mut a = [0.0f32; FFT_LANES];
                for al in &mut a {
                    *al = lcg.next_f32();
                }
                *slot = FrameLanes::from(a);
            }
            let mut full = vec![FrameLanes::splat(0.0); 2 * N_FFT];
            let mut one = vec![FrameLanes::splat(0.0); 2 * N_FFT];
            fft_simd8(&vin, &mut full, &tw.levels, &tw.base);
            fft_simd8_onesided(&vin, &mut one, &tw.levels, &tw.base);
            for b in 0..used {
                assert_eq!(
                    full[b].to_array().map(f32::to_bits),
                    one[b].to_array().map(f32::to_bits),
                    "one-sided diverged from full at used interleaved index {b}"
                );
            }
        }
    }

    #[test]
    fn compute_8_columns_matches_scalar_columns_bit_exact() {
        let filters = dummy_filters(24);
        let sparse = SparseMelFilters::new(&filters);
        let hann = cached_hann_window();
        let tw = cached_fft_twiddles();

        let mut lcg = Lcg::new(0xC011_EC70);
        let samples: Vec<f32> = (0..SAMPLE_RATE * 2)
            .map(|_| lcg.next_f32() * 0.75)
            .collect();
        let (padded, valid_len) = build_padded(&samples, &|| Ok(())).expect("padded samples");
        assert!(FFT_LANES * HOP + N_FFT <= valid_len);

        let mut got = vec![0.0f32; FFT_LANES * filters.n_mel];
        let mut scratch = MelFftScratch::new();
        // Reuse fidelity: dirty the scratch on a different valid batch first, then
        // recompute frame 0 with the SAME scratch — stale FFT/window state must not
        // leak through (the FFT overwrites every slot the projection reads).
        if 2 * FFT_LANES * HOP + N_FFT <= valid_len {
            let mut warm = vec![0.0f32; FFT_LANES * filters.n_mel];
            compute_8_columns(
                FFT_LANES,
                &padded,
                hann,
                &sparse,
                tw,
                &mut warm,
                &mut scratch,
            );
        }
        compute_8_columns(0, &padded, hann, &sparse, tw, &mut got, &mut scratch);

        let mut want = vec![0.0f32; FFT_LANES * filters.n_mel];
        for lane in 0..FFT_LANES {
            let col = &mut want[lane * filters.n_mel..(lane + 1) * filters.n_mel];
            compute_frame_column(lane, &padded, valid_len, hann, &sparse, tw, col);
        }

        for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "column value {idx}");
        }
    }

    #[test]
    fn sparse_projection_matches_dense_bit_exact() {
        // Real mel banks are sparse triangles; SparseMelFilters skips leading/
        // trailing zeros. Verify the range-restricted f64 projection is
        // bit-identical to the dense sum over all 201 bins, for every filter.
        let n_bins = N_FREQ_BINS;
        let n_mel = 16;
        let mut data = vec![0.0f32; n_mel * n_bins];
        for m in 0..n_mel {
            let lo = (m * 7) % (n_bins - 12);
            for k in lo..lo + 9 {
                let w = 1.0 - ((k as f32 - (lo as f32 + 4.0)).abs() / 5.0);
                data[m * n_bins + k] = w.max(0.0);
            }
        }
        let fb = MelFilterbank {
            n_mel,
            n_fft_bins: n_bins,
            data,
        };
        let sparse = SparseMelFilters::new(&fb);
        let mut lcg = Lcg::new(0x000F_17E5);
        for _ in 0..64 {
            let power: Vec<f32> = (0..n_bins).map(|_| (lcg.next_f32() + 1.0) * 50.0).collect();
            for m in 0..n_mel {
                let row = &fb.data[m * n_bins..m * n_bins + n_bins];
                let mut dense = 0.0f64;
                for (k, &fk) in power.iter().enumerate() {
                    dense += f64::from(fk) * f64::from(row[k]);
                }
                let (s, e) = sparse.ranges[m];
                let mut sp = 0.0f64;
                for (&pk, &rk) in power[s..e].iter().zip(row[s..e].iter()) {
                    sp += f64::from(pk) * f64::from(rk);
                }
                assert_eq!(dense.to_bits(), sp.to_bits(), "mel {m}: sparse != dense");
            }
        }
    }

    fn dummy_filters(n_mel: usize) -> MelFilterbank {
        // Identity-ish: each mel bin sums a disjoint contiguous slice of freq
        // bins. Sufficient for silence/determinism tests (exact weights don't
        // matter — silence yields zero power regardless).
        let mut data = vec![0.0f32; n_mel * N_FREQ_BINS];
        for m in 0..n_mel {
            let bin = (m * N_FREQ_BINS / n_mel).min(N_FREQ_BINS - 1);
            data[m * N_FREQ_BINS + bin] = 1.0;
        }
        MelFilterbank {
            n_mel,
            n_fft_bins: N_FREQ_BINS,
            data,
        }
    }

    #[test]
    fn silence_collapses_to_floor() {
        let filters = dummy_filters(80);
        let samples = vec![0.0f32; SAMPLE_RATE]; // 1s of silence
        let mel = log_mel(&samples, &filters, 4).expect("log_mel");
        for &v in &mel.data {
            assert!(
                (v - SILENCE_FLOOR).abs() < 1e-6,
                "silence sample {v} != {SILENCE_FLOOR}"
            );
        }
        // Sanity: analytic floor derivation.
        let pre = (1e-10f64).log10() as f32; // -10
        assert_eq!((pre + 4.0) / 4.0, SILENCE_FLOOR);
    }

    #[test]
    fn determinism_across_thread_counts() {
        let filters = dummy_filters(80);
        let mut lcg = Lcg::new(0xABCD_1234);
        let samples: Vec<f32> = (0..SAMPLE_RATE / 2).map(|_| lcg.next_f32() * 0.3).collect();

        let a = log_mel(&samples, &filters, 1).expect("t1");
        let b = log_mel(&samples, &filters, 4).expect("t4");
        assert_eq!(a.n_frames, b.n_frames);
        assert_eq!(a.n_mel, b.n_mel);
        assert_eq!(a.data, b.data, "thread-count nondeterminism");
    }

    /// Scalar frame assembly and scalar normalization deliberately materialize
    /// the former full padded PCM and bypass borrowed windows, direct worker
    /// writes, and SIMD normalization.
    fn scalar_mel_reference(samples: &[f32], filters: &MelFilterbank) -> Mel {
        let pad = N_FFT / 2;
        let mut padded = vec![0.0; samples.len() + N_SAMPLES_30S + 2 * pad];
        padded[pad..pad + samples.len()].copy_from_slice(samples);
        for j in 1..=pad.min(samples.len().saturating_sub(1)) {
            padded[pad - j] = samples[j];
        }
        let n_frames = (padded.len() - N_FFT) / HOP;
        let sparse_filters = SparseMelFilters::new(filters);
        let mut data = vec![0.0; filters.n_mel * n_frames];
        let mut column = vec![0.0; filters.n_mel];
        for frame in 0..n_frames {
            compute_frame_column(
                frame,
                &padded,
                samples.len() + pad,
                cached_hann_window(),
                &sparse_filters,
                cached_fft_twiddles(),
                &mut column,
            );
            for m in 0..filters.n_mel {
                data[m * n_frames + frame] = column[m];
            }
        }
        let maximum = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for value in &mut data {
            if *value < maximum - 8.0 {
                *value = maximum - 8.0;
            }
            *value = (*value + 4.0) / 4.0;
        }
        Mel {
            n_mel: filters.n_mel,
            n_frames,
            data,
        }
    }

    #[test]
    fn checkpointed_mel_preserves_scalar_reference_bits() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut lcg = Lcg::new(0xABCD_1234);
        let noise: Vec<f32> = (0..SAMPLE_RATE / 2).map(|_| lcg.next_f32() * 0.3).collect();
        let tone: Vec<f32> = (0..SAMPLE_RATE)
            .map(|n| (2.0 * PI * 440.0 * n as f64 / SAMPLE_RATE as f64).sin() as f32)
            .collect();
        let inputs = [
            Vec::new(),
            vec![0.25; 1],
            vec![0.25; 2],
            vec![0.0; 80],
            vec![0.25; 199],
            vec![0.25; 200],
            vec![0.25; 201],
            noise,
            tone,
        ];
        for n_mel in [80, 128] {
            let filters = dummy_filters(n_mel);
            for samples in &inputs {
                let reference = scalar_mel_reference(samples, &filters);
                for threads in [1, 3, 16] {
                    let calls = AtomicUsize::new(0);
                    let actual = log_mel_with_checkpoint(samples, &filters, threads, &|| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    })
                    .expect("cancellable mel");
                    assert!(calls.load(Ordering::Relaxed) > 1);
                    assert_eq!(actual.n_mel, reference.n_mel);
                    assert_eq!(actual.n_frames, reference.n_frames);
                    assert_eq!(
                        actual.data.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        reference
                            .data
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                        "samples={}, mel={n_mel}, threads={threads}",
                        samples.len(),
                    );
                }
            }
        }
    }

    #[test]
    fn borrowed_pcm_windows_match_legacy_padding_at_every_boundary() {
        const PAD: usize = N_FFT / 2;
        for length in [0, 1, 2, 80, PAD - 1, PAD, PAD + 1, 1537, 5283] {
            let samples: Vec<f32> = (0..length).map(|i| i as f32 + 0.25).collect();
            let (reference, _) = build_padded(&samples, &|| Ok(())).expect("legacy padding");
            let offsets = [
                0,
                1,
                HOP - 1,
                HOP,
                PAD - 1,
                PAD,
                PAD + 1,
                PAD + length / 2,
                PAD + length - 1,
                PAD + length,
                PAD + length + 1,
            ];
            let mut scratch = [f32::NAN; FFT_BATCH_SAMPLES];
            for offset in offsets {
                for span in [N_FFT, FFT_BATCH_SAMPLES] {
                    let actual = padded_sample_window(&samples, offset, span, &mut scratch);
                    assert_eq!(
                        actual
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        reference[offset..offset + span]
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        "samples={length}, padded offset={offset}, span={span}",
                    );
                    if offset >= PAD && offset - PAD + span <= samples.len() {
                        assert_eq!(
                            actual.as_ptr(),
                            samples[offset - PAD..].as_ptr(),
                            "interior FFT windows must borrow the original PCM"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_mel_workers_preserve_the_whole_recording_normalization_peak() {
        let filters = dummy_filters(8);
        let mut lcg = Lcg::new(0xB01D_AA31);
        let samples: Vec<f32> = (0..SAMPLE_RATE * 4 + 17)
            .map(|index| {
                let scale = if index < SAMPLE_RATE * 3 { 1e-5 } else { 0.75 };
                lcg.next_f32() * scale
            })
            .collect();
        let reference = scalar_mel_reference(&samples, &filters);
        for threads in [1, 3, 16] {
            let actual = log_mel(&samples, &filters, threads).expect("bounded mel");
            assert_eq!(
                actual
                    .data
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                reference
                    .data
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "late loud frames must set the clamp for every worker; threads={threads}",
            );
        }
        let quiet_only = scalar_mel_reference(&samples[..SAMPLE_RATE * 2], &filters);
        assert!(
            (0..filters.n_mel).any(|mel| {
                reference.data[mel * reference.n_frames + 30]
                    != quiet_only.data[mel * quiet_only.n_frames + 30]
            }),
            "fixture must detect a mistaken per-worker normalization floor"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    struct TestPcmSource<'a> {
        samples: &'a [f32],
        reads: Vec<(usize, usize)>,
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl PcmSource for TestPcmSource<'_> {
        fn n_samples(&self) -> usize {
            self.samples.len()
        }

        fn read_samples(
            &mut self,
            sample_offset: usize,
            output: &mut [f32],
            checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
        ) -> FwResult<()> {
            checkpoint()?;
            assert!(output.len() <= SPOOL_PCM_SAMPLES);
            self.reads.push((sample_offset, output.len()));
            output.copy_from_slice(&self.samples[sample_offset..sample_offset + output.len()]);
            checkpoint()
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn source_and_resident_language_probes_preserve_even_a_single_quiet_sample() {
        let mut samples = vec![-0.0; N_SAMPLES_30S + SIGNAL_PROBE_BLOCK];
        let run = |samples: &[f32]| {
            let mut source = TestPcmSource {
                samples,
                reads: Vec::new(),
            };
            let index = first_signal(samples, &|| Ok(())).unwrap();
            assert_eq!(first_source_signal(&mut source, &|| Ok(())).unwrap(), index);
            assert!(
                source
                    .reads
                    .iter()
                    .all(|(_, len)| *len <= SIGNAL_PROBE_BLOCK)
            );
            index.map(language_probe_frame)
        };
        assert_eq!(run(&samples), None);
        for (index, frame) in [
            (0, 0),
            (SIGNAL_PROBE_BLOCK, 0),
            (N_SAMPLES_30S - 1, 0),
            (N_SAMPLES_30S, FRAMES_PER_CHUNK - 50),
            (N_SAMPLES_30S + HOP, FRAMES_PER_CHUNK - 49),
        ] {
            samples[index] = f32::from_bits(1);
            assert_eq!(run(&samples), Some(frame));
            samples[index] = 0.0;
        }
        let cancel = || Err(FwError::Cancelled("probe cancelled".into()));
        assert!(matches!(
            first_signal(&samples, &cancel),
            Err(FwError::Cancelled(_))
        ));
        let mut source = TestPcmSource {
            samples: &samples,
            reads: Vec::new(),
        };
        assert!(matches!(
            first_source_signal(&mut source, &cancel),
            Err(FwError::Cancelled(_))
        ));
        assert!(source.reads.is_empty());
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn spooled_mel_matches_resident_bits_at_padding_batch_and_block_boundaries() {
        let lengths = [
            0,
            1,
            2,
            80,
            199,
            200,
            201,
            FFT_BATCH_SAMPLES + 1,
            SPOOL_BLOCK_FRAMES * HOP - N_FFT / 2 - 1,
            (SPOOL_BLOCK_FRAMES + FFT_LANES) * HOP + 17,
        ];
        for n_mel in [80, 128] {
            let filters = dummy_filters(n_mel);
            for length in lengths {
                let mut lcg = Lcg::new(0x5F00_1ED0 ^ length as u64);
                let samples: Vec<_> = (0..length).map(|_| lcg.next_f32() * 0.3).collect();
                let reference = log_mel(&samples, &filters, 1).expect("resident mel");
                let expected = reference
                    .time_major_window(0, reference.n_frames, &|| Ok(()))
                    .expect("reference window");
                for threads in [1, 3, 16] {
                    let mut source = TestPcmSource {
                        samples: &samples,
                        reads: Vec::new(),
                    };
                    let spooled =
                        log_mel_spooled_with_checkpoint(&mut source, &filters, threads, &|| Ok(()))
                            .expect("spooled mel");
                    assert_eq!(spooled.n_frames(), reference.n_frames);
                    assert_eq!(spooled.n_mel(), n_mel);
                    assert_eq!(
                        spooled.file.lock().unwrap().metadata().unwrap().len(),
                        (reference.n_frames * n_mel * 4) as u64,
                    );
                    let actual = spooled
                        .time_major_window(0, reference.n_frames, &|| Ok(()))
                        .expect("complete spooled window");
                    assert_eq!(
                        actual
                            .data
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .data
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        "samples={length}, mel={n_mel}, threads={threads}",
                    );
                    assert!(
                        source
                            .reads
                            .iter()
                            .all(|&(start, count)| start + count <= length)
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn spooled_windows_preserve_global_late_peak_and_concurrent_random_reads() {
        let filters = dummy_filters(80);
        let mut lcg = Lcg::new(0x1A7E_5F00);
        let samples: Vec<_> = (0..SPOOL_BLOCK_FRAMES * HOP * 3 + 17)
            .map(|index| {
                let scale = if index < SPOOL_BLOCK_FRAMES * HOP * 2 {
                    1e-5
                } else {
                    0.75
                };
                lcg.next_f32() * scale
            })
            .collect();
        let resident = log_mel(&samples, &filters, 3).expect("resident mel");
        let mut source = TestPcmSource {
            samples: &samples,
            reads: Vec::new(),
        };
        let spooled = log_mel_spooled_with_checkpoint(&mut source, &filters, 4, &|| Ok(()))
            .expect("spooled mel");
        let windows = [
            (0, FRAMES_PER_CHUNK),
            (7, 9),
            (SPOOL_BLOCK_FRAMES - 1, FRAMES_PER_CHUNK),
            (SPOOL_BLOCK_FRAMES, 17),
            (resident.n_frames - 9, 17),
            (resident.n_frames, 8),
            (usize::MAX, 2),
            (0, 0),
        ];
        std::thread::scope(|scope| {
            for (offset, frames) in windows {
                let resident = &resident;
                let spooled = &spooled;
                scope.spawn(move || {
                    let expected = resident
                        .time_major_window(offset, frames, &|| Ok(()))
                        .expect("resident window");
                    for _ in 0..3 {
                        let actual = spooled
                            .time_major_window(offset, frames, &|| Ok(()))
                            .expect("concurrent spooled window");
                        assert_eq!((actual.rows, actual.cols), (frames, resident.n_mel));
                        assert_eq!(
                            actual
                                .data
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>(),
                            expected
                                .data
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>(),
                            "offset={offset}, frames={frames}",
                        );
                    }
                });
            }
        });
        let quiet =
            log_mel(&samples[..SPOOL_BLOCK_FRAMES * HOP], &filters, 1).expect("quiet-only mel");
        assert!(
            (0..filters.n_mel).any(|bin| {
                quiet.data[bin * quiet.n_frames + 30] != resident.data[bin * resident.n_frames + 30]
            }),
            "fixture must catch per-block normalization"
        );
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn spooled_frontend_bounds_pcm_reads_for_multi_hour_sources_and_propagates_errors() {
        struct GeneratedSource {
            reads: usize,
            maximum_read: usize,
        }
        impl PcmSource for GeneratedSource {
            fn n_samples(&self) -> usize {
                SAMPLE_RATE * 60 * 60 * 3
            }

            fn read_samples(
                &mut self,
                _: usize,
                output: &mut [f32],
                _: &(dyn Fn() -> FwResult<()> + Sync),
            ) -> FwResult<()> {
                self.reads += 1;
                self.maximum_read = self.maximum_read.max(output.len());
                assert!(output.len() <= SPOOL_PCM_SAMPLES);
                if self.reads == 4 {
                    return Err(FwError::StageTimeout {
                        stage: "backend".to_owned(),
                        budget_ms: 321,
                    });
                }
                output.fill(0.25);
                Ok(())
            }
        }
        let mut source = GeneratedSource {
            reads: 0,
            maximum_read: 0,
        };
        let result =
            log_mel_spooled_with_checkpoint(&mut source, &dummy_filters(128), 3, &|| Ok(()));
        assert!(matches!(
            result,
            Err(FwError::StageTimeout { stage, budget_ms: 321 }) if stage == "backend"
        ));
        assert_eq!(source.reads, 4);
        assert_eq!(source.maximum_read, SPOOL_PCM_SAMPLES);
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn spooled_window_returns_cancellation_and_truncated_file_errors() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut source = TestPcmSource {
            samples: &[0.25; 80],
            reads: Vec::new(),
        };
        let spooled =
            log_mel_spooled_with_checkpoint(&mut source, &dummy_filters(80), 2, &|| Ok(()))
                .expect("spooled mel");
        let checks = AtomicUsize::new(0);
        let result = spooled.time_major_window(0, FRAMES_PER_CHUNK, &|| {
            if checks.fetch_add(1, Ordering::Relaxed) == 20 {
                Err(FwError::Cancelled("window read cancelled".to_owned()))
            } else {
                Ok(())
            }
        });
        assert!(matches!(
            result,
            Err(FwError::Cancelled(message)) if message == "window read cancelled"
        ));
        assert_eq!(checks.load(Ordering::Relaxed), 21);
        // A cancelled read must release the mutex and leave the source usable.
        spooled.time_major_window(7, 3, &|| Ok(())).expect("retry");
        spooled
            .file
            .lock()
            .unwrap()
            .set_len(4)
            .expect("truncate test spool");
        assert!(matches!(
            spooled.time_major_window(0, 2, &|| Ok(())),
            Err(FwError::Io(error)) if error.kind() == std::io::ErrorKind::UnexpectedEof
        ));
    }

    #[test]
    fn mel_worker_retained_scratch_is_independent_of_assigned_frame_count() {
        fn fft_capacities(scratch: &MelFrameScratch) -> Vec<usize> {
            let Some(fft) = &scratch.fft else {
                return Vec::new();
            };
            let mut capacities = vec![
                fft.fft_in.capacity(),
                fft.fft_out.capacity(),
                fft.zf.capacity(),
            ];
            for level in &fft.cfft {
                capacities.extend([
                    level.even.capacity(),
                    level.odd.capacity(),
                    level.even_fft.capacity(),
                    level.odd_fft.capacity(),
                ]);
            }
            capacities
        }

        let filters = dummy_filters(80);
        let sparse = SparseMelFilters::new(&filters);
        let samples = vec![0.25; HOP * (FFT_LANES * 129 + 3) + 73];
        let mut scratch = MelFrameScratch::new(filters.n_mel, &|| Ok(())).expect("worker scratch");
        let column_capacity = scratch.columns.capacity();
        let column_pointer = scratch.columns.as_ptr();
        let fft_capacity = fft_capacities(&scratch);
        assert_eq!(scratch.columns.len(), FFT_LANES * filters.n_mel);
        assert_eq!(scratch.padding.len(), 1520);
        for frames in [FFT_LANES + 1, n_frames_for(samples.len())] {
            let mut output = vec![f32::NAN; frames * filters.n_mel];
            let mut rows: Vec<_> = output.chunks_exact_mut(frames).collect();
            compute_mel_frames(
                MelPcm::Resident(&samples),
                &sparse,
                0,
                &mut rows,
                &mut scratch,
                &|| Ok(()),
            )
            .expect("compute the assigned frame range");
            assert!(output.iter().all(|value| value.is_finite()));
            assert_eq!(scratch.columns.capacity(), column_capacity);
            assert_eq!(scratch.columns.as_ptr(), column_pointer);
            assert_eq!(fft_capacities(&scratch), fft_capacity);
        }
    }

    #[test]
    fn checkpointed_mel_checks_before_accessing_filter_data() {
        // This deliberately unusable filter payload would panic in sparse
        // filter preparation if pre-cancellation failed to take precedence.
        let filters = MelFilterbank {
            n_mel: 80,
            n_fft_bins: N_FREQ_BINS,
            data: Vec::new(),
        };
        let result = log_mel_with_checkpoint(&[0.0; 80], &filters, 4, &|| {
            Err(FwError::StageTimeout {
                stage: "backend".to_owned(),
                budget_ms: 17,
            })
        });
        assert!(matches!(
            result,
            Err(FwError::StageTimeout { stage, budget_ms: 17 }) if stage == "backend"
        ));
    }

    #[test]
    fn mel_frame_worker_cancellation_stops_before_the_next_fft_batch() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let filters = dummy_filters(4);
        let sparse = SparseMelFilters::new(&filters);
        let frames = FFT_LANES * 4;
        let samples = vec![0.25; frames * HOP + N_FFT];
        let mut output = vec![f32::NAN; frames * filters.n_mel];
        let mut rows: Vec<_> = output.chunks_exact_mut(frames).collect();
        let mut scratch = MelFrameScratch::new(filters.n_mel, &|| Ok(())).expect("worker scratch");
        let calls = AtomicUsize::new(0);
        let result = compute_mel_frames(
            MelPcm::Resident(&samples),
            &sparse,
            0,
            &mut rows,
            &mut scratch,
            &|| {
                if calls.fetch_add(1, Ordering::Relaxed) == 2 {
                    Err(FwError::Cancelled("mel worker stopped".to_owned()))
                } else {
                    Ok(())
                }
            },
        );
        assert!(matches!(
            result,
            Err(FwError::Cancelled(message)) if message == "mel worker stopped"
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        for row in output.chunks_exact(frames) {
            assert!(row[..FFT_LANES].iter().all(|value| value.is_finite()));
            assert!(row[FFT_LANES..].iter().all(|value| value.is_nan()));
        }
    }

    #[test]
    fn mel_normalization_cancels_during_both_full_buffer_passes() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        for stop_at in [2, 4] {
            let mut data = vec![-2.0; MEL_CHECKPOINT_VALUES * 2 + 3];
            let calls = AtomicUsize::new(0);
            let result = normalize_mel(&mut data, &|| {
                if calls.fetch_add(1, Ordering::Relaxed) + 1 == stop_at {
                    Err(FwError::Cancelled("normalization stopped".to_owned()))
                } else {
                    Ok(())
                }
            });
            assert!(matches!(
                result,
                Err(FwError::Cancelled(message)) if message == "normalization stopped"
            ));
            assert_eq!(calls.load(Ordering::Relaxed), stop_at);
            if stop_at == 2 {
                assert!(data.iter().all(|&value| value == -2.0));
            } else {
                assert!(
                    data[..MEL_CHECKPOINT_VALUES]
                        .iter()
                        .all(|&value| value == 0.5)
                );
                assert!(
                    data[MEL_CHECKPOINT_VALUES..]
                        .iter()
                        .all(|&value| value == -2.0)
                );
            }
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn checkpointed_mel_cancels_parallel_long_recordings_without_orphans() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let filters = dummy_filters(8);
        let samples = vec![0.25; 120 * SAMPLE_RATE];
        let worker_calls = AtomicUsize::new(0);
        let all_calls = AtomicUsize::new(0);
        let returned = AtomicBool::new(false);
        let late_calls = AtomicUsize::new(0);
        let cancelled = AtomicBool::new(false);
        // Call from the libtest thread, outside every Rayon pool. The actual
        // plat::scope implementation runs its jobs on pool workers while this
        // caller waits; no scheduling choice can run all jobs on `owner`.
        let owner = std::thread::current().id();
        let result = log_mel_with_checkpoint(&samples, &filters, 4, &|| {
            all_calls.fetch_add(1, Ordering::Relaxed);
            if returned.load(Ordering::Acquire) {
                late_calls.fetch_add(1, Ordering::Relaxed);
            }
            if std::thread::current().id() != owner
                && worker_calls.fetch_add(1, Ordering::Relaxed) >= 63
            {
                cancelled.store(true, Ordering::Release);
            }
            if cancelled.load(Ordering::Acquire) {
                Err(FwError::StageTimeout {
                    stage: "backend".to_owned(),
                    budget_ms: 123,
                })
            } else {
                Ok(())
            }
        });
        assert!(matches!(
            result,
            Err(FwError::StageTimeout { stage, budget_ms: 123 }) if stage == "backend"
        ));
        // Worker-buffer initialization needs fewer than 64 checks here, so
        // cancellation occurs during frame processing, after work has started.
        assert!(worker_calls.load(Ordering::Relaxed) >= 64);
        returned.store(true, Ordering::Release);
        let checks_at_return = all_calls.load(Ordering::Relaxed);
        // Re-enter every pool thread without a timing/sleep assertion. Work
        // from the cancelled scope must have finished before this new work.
        rayon::broadcast(|_| std::thread::yield_now());
        assert_eq!(late_calls.load(Ordering::Relaxed), 0);
        assert_eq!(all_calls.load(Ordering::Relaxed), checks_at_return);
    }

    #[test]
    fn chunk_frames_pads_with_silence_floor() {
        let filters = dummy_filters(4);
        let samples = vec![0.0f32; 1000];
        let mel = log_mel(&samples, &filters, 1).expect("log_mel");
        // Slice well past the end.
        let big = mel.n_frames + 50;
        let win = chunk_frames(&mel, mel.n_frames - 10, big);
        assert_eq!(win.n_frames, big);
        // The trailing slots (past real data) must be SILENCE_FLOOR.
        for m in 0..win.n_mel {
            for f in 11..big {
                assert!(
                    (win.data[m * big + f] - SILENCE_FLOOR).abs() < 1e-6,
                    "pad slot ({m},{f}) not floor"
                );
            }
        }
    }

    #[test]
    fn chunk_frames_matches_scalar_reference() {
        fn reference_chunk_frames(mel: &Mel, frame_offset: usize, n_frames: usize) -> Mel {
            let mut data = vec![SILENCE_FLOOR; mel.n_mel * n_frames];
            for m in 0..mel.n_mel {
                for f in 0..n_frames {
                    let src = frame_offset + f;
                    if src < mel.n_frames {
                        data[m * n_frames + f] = mel.data[m * mel.n_frames + src];
                    }
                }
            }
            Mel {
                n_mel: mel.n_mel,
                n_frames,
                data,
            }
        }

        let mel = Mel {
            n_mel: 3,
            n_frames: 7,
            data: (0..21).map(|i| i as f32 + 0.25).collect(),
        };
        for &(offset, frames) in &[(0, 7), (2, 3), (5, 5), (7, 4), (9, 4), (3, 0)] {
            let got = chunk_frames(&mel, offset, frames);
            let want = reference_chunk_frames(&mel, offset, frames);
            assert_eq!(got.n_mel, want.n_mel);
            assert_eq!(got.n_frames, want.n_frames);
            assert_eq!(got.data, want.data, "offset={offset} frames={frames}");
        }
    }

    /// Read the 80x201 filterbank directly from a ggml model file using the
    /// known header layout: magic(4) + 11 hparams i32 (44) + n_mel i32 +
    /// n_fft i32 + n_mel*n_fft f32 (little-endian). Avoids depending on the
    /// `ggml` module (which may not compile yet).
    fn read_filters_from_model(path: &std::path::Path) -> Option<MelFilterbank> {
        let bytes = std::fs::read(path).ok()?;
        let rd_i32 = |b: &[u8], off: usize| -> i32 {
            i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
        };
        if bytes.len() < 4 + 44 + 8 {
            return None;
        }
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic != 0x6767_6d6c {
            return None;
        }
        let after_hparams = 4 + 44; // 48
        let n_mel = rd_i32(&bytes, after_hparams) as usize;
        let n_fft = rd_i32(&bytes, after_hparams + 4) as usize;
        let data_off = after_hparams + 8;
        let count = n_mel * n_fft;
        if bytes.len() < data_off + count * 4 {
            return None;
        }
        let mut data = Vec::with_capacity(count);
        for i in 0..count {
            let o = data_off + i * 4;
            data.push(f32::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
            ]));
        }
        Some(MelFilterbank {
            n_mel,
            n_fft_bins: n_fft,
            data,
        })
    }

    #[test]
    fn sine_440_argmax_matches_analytic_filter_projection() {
        let Some(path) = super::super::find_model_file("tiny.en") else {
            eprintln!("skipping: tiny.en model not found");
            return;
        };
        let Some(filters) = read_filters_from_model(&path) else {
            eprintln!("skipping: could not parse filterbank from {path:?}");
            return;
        };
        assert_eq!(filters.n_fft_bins, N_FREQ_BINS);

        // 440 Hz sine at 16 kHz, 1 second.
        let freq = 440.0f64;
        let samples: Vec<f32> = (0..SAMPLE_RATE)
            .map(|n| (2.0 * PI * freq * n as f64 / SAMPLE_RATE as f64).sin() as f32)
            .collect();

        let mel = log_mel(&samples, &filters, 4).expect("log_mel");

        // Empirical argmax over mel bins, averaged across a band of mid frames
        // (well inside the audio, away from edges and the 30s zero tail).
        let mid = (SAMPLE_RATE / HOP) / 2; // ~50
        let mut acc = vec![0.0f64; filters.n_mel];
        let mut cnt = 0;
        for f in mid.saturating_sub(5)..(mid + 5) {
            if f >= mel.n_frames {
                break;
            }
            for (m, a) in acc.iter_mut().enumerate() {
                *a += f64::from(mel.data[m * mel.n_frames + f]);
            }
            cnt += 1;
        }
        assert!(cnt > 0);
        let emp_argmax = acc
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();

        // Analytic expectation: a pure 440 Hz tone concentrates power at the
        // nearest FFT bin = round(440 * N_FFT / SAMPLE_RATE) = round(11) = 11.
        // Project a unit-power spectrum at that bin through the filterbank and
        // take the strongest mel bin.
        let bin = (freq * N_FFT as f64 / SAMPLE_RATE as f64).round() as usize;
        let mut proj = vec![0.0f64; filters.n_mel];
        for (m, p) in proj.iter_mut().enumerate() {
            *p = f64::from(filters.data[m * filters.n_fft_bins + bin]);
        }
        let ana_argmax = proj
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();

        assert_eq!(
            emp_argmax, ana_argmax,
            "empirical mel argmax {emp_argmax} != analytic {ana_argmax} for 440Hz"
        );
    }

    /// A requested window can be shorter than the 200-sample reflection width
    /// (`--duration-ms 5` is 80 samples at 16 kHz). The leading pad reflects only
    /// the samples that exist, next to the audio, and must never index past it.
    #[test]
    fn tiny_inputs_reflect_only_existing_samples() {
        let pad = N_FFT / 2;
        for n in [0_usize, 1, 2, 80, pad, pad + 1, pad + 7] {
            let samples: Vec<f32> = (0..n).map(|k| k as f32 + 1.0).collect();
            let (padded, valid_len) = build_padded(&samples, &|| Ok(())).expect("padded samples");
            assert_eq!(valid_len, n + pad, "n={n}");
            assert_eq!(&padded[pad..pad + n], samples.as_slice(), "n={n}");
            let refl = pad.min(n.saturating_sub(1));
            for j in 1..=refl {
                assert_eq!(padded[pad - j], samples[j], "n={n} j={j}");
            }
            assert!(
                padded[..pad - refl].iter().all(|&v| v == 0.0),
                "n={n}: unreflected lead must stay zero"
            );
        }
    }

    #[test]
    fn log_mel_accepts_a_five_millisecond_window() {
        let filters = dummy_filters(80);
        let samples = vec![0.25f32; 80];
        let mel = log_mel(&samples, &filters, 2).expect("log_mel on 80 samples");
        assert!(mel.data.iter().all(|v| v.is_finite()));
    }
}
