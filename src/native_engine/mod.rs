//! Real in-process Whisper inference engine (pure Rust, no FFI).
//!
//! This module replaces the former mock "pilot" engines with genuine ASR:
//! it parses whisper.cpp ggml `.bin` model files, computes the log-mel
//! frontend, runs the encoder/decoder transformer forward passes on
//! `ft-kernel-cpu` (FrankenTorch) compute kernels, and decodes tokens with
//! whisper's timestamp rules.
//!
//! Module map (one bead per module; see `.beads/`):
//! - [`ggml`]      — model file parser (bd-s3y6)
//! - [`mel`]       — log-mel spectrogram frontend (bd-1eof)
//! - [`tokenizer`] — BPE decode + special-token map (bd-zpfy)
//! - [`nn`]        — inference kernels facade + KV-cache attention (bd-g3h4)
//! - [`encoder`]   — audio encoder forward (bd-9ycw)
//! - [`decoder`]   — text decoder forward (bd-hlpk)
//! - [`decode`]    — greedy decode loop / windowing (bd-szkq)
//!
//! This file (the module root, bd-hsbx) also hosts the **public engine API**:
//! [`NativeWhisperModel`] (a cached, reference-counted loaded model),
//! [`resolve_model`] / [`native_model_available`] (model-spec resolution and
//! honest, header-only availability sniffing — never any network access), and
//! the threading/default helpers [`default_threads`] / [`default_model_spec`].
//! Actual inference is delegated to [`decode::transcribe_samples`] against the
//! frozen [`decode::DecodeParams`] / [`decode::DecodeOutput`] contract.
//!
//! Numerical conventions shared by every submodule:
//! - All matrices are **row-major** `Mat { rows, cols, data }`.
//! - Mel spectrograms are mel-major: `data[mel_bin * n_frames + frame]`,
//!   mirroring whisper.cpp's `whisper_mel` layout.
//! - All forward passes are f32; f16 model weights are converted at load.

pub mod decode;
pub mod decoder;
pub mod dtw;
pub mod encoder;
#[cfg(not(target_arch = "wasm32"))]
pub mod encoder_state;
pub mod ggml;
pub mod mel;
#[cfg(not(target_arch = "wasm32"))]
pub mod model_store;
pub mod nn;
pub mod plat;
pub mod tokenizer;
pub mod weights;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use sha2::{Digest, Sha256};

use crate::error::{FwError, FwResult};

/// Decoder omissions in the caller's audio timeline. Staged mobile and browser
/// audio can start after a trimmed prefix; CLI outputs are already rebased.
pub(crate) fn dropped_window_details(
    windows: &[decode::DroppedWindow],
    offset_sec: f64,
) -> Vec<serde_json::Value> {
    windows
        .iter()
        .map(|window| {
            serde_json::json!({
                "start_sec": window.start_sec + offset_sec,
                "end_sec": window.end_sec + offset_sec,
                "reason": window.reason,
                "no_speech_prob": window.no_speech_prob,
                "avg_logprob": window.avg_logprob,
                "retried": window.retried,
            })
        })
        .collect()
}

/// Whisper model hyper-parameters, in the exact order they appear in the
/// ggml `.bin` header (11 consecutive little-endian `i32` values following
/// the `0x67676d6c` magic).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WhisperHParams {
    pub n_vocab: i32,
    pub n_audio_ctx: i32,
    pub n_audio_state: i32,
    pub n_audio_head: i32,
    pub n_audio_layer: i32,
    pub n_text_ctx: i32,
    pub n_text_state: i32,
    pub n_text_head: i32,
    pub n_text_layer: i32,
    pub n_mels: i32,
    pub ftype: i32,
}

impl WhisperHParams {
    /// whisper.cpp convention: a vocab of >= 51865 entries marks a
    /// multilingual model (tiny.en etc. have 51864).
    #[must_use]
    pub fn is_multilingual(&self) -> bool {
        self.n_vocab >= 51865
    }

    /// Turbo has a multilingual tokenizer, but its pruned four-layer decoder
    /// was trained for transcription. Use architecture rather than the filename
    /// so renamed paths and quantized versions follow the same task contract.
    #[must_use]
    pub fn supports_translation(&self) -> bool {
        self.is_multilingual() && !(self.n_audio_layer == 32 && self.n_text_layer == 4)
    }

    pub fn require_translation(&self) -> FwResult<()> {
        if self.supports_translation() {
            Ok(())
        } else {
            Err(FwError::Unsupported(
                "English translation requires a multilingual non-turbo Whisper model; use `fw pull tiny` or select a compatible checkpoint".to_owned(),
            ))
        }
    }
}

/// Tensor element type found in a ggml tensor directory entry.
// Variant names mirror ggml's `GGML_TYPE_*` C enum verbatim (Q8_0, Q6_K, ...).
// `non_camel_case_types` accepts `_` only between two digits (so `Q8_0` is fine)
// but rejects the k-quant `_K` suffix; keep the canonical ggml spelling.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlDType {
    F32,
    F16,
    /// ggml `Q8_0` (per-tensor GGML_TYPE 8): blocks of 32 `int8` quants with one
    /// `f16` scale each (34 bytes/block, `x = q * scale`). Dequantized to f32 at
    /// load — lets the engine run whisper.cpp-quantized `q8_0` models on the
    /// existing f32 path.
    Q8_0,
    /// ggml `Q5_0` (per-tensor GGML_TYPE 6): blocks of 32 5-bit quants with one
    /// `f16` scale each (22 bytes/block: scale + 4-byte high-bit field + 16-byte
    /// nibbles; `x = ((nibble | hi<<4) - 16) * scale`). Dequantized to f32 at
    /// load, like [`Self::Q8_0`].
    Q5_0,
    /// ggml `Q4_0` (per-tensor GGML_TYPE 2): blocks of 32 4-bit quants with one
    /// `f16` scale each (18 bytes/block: scale + 16-byte nibbles; `x = (nibble -
    /// 8) * scale`). Dequantized to f32 at load, like [`Self::Q8_0`].
    Q4_0,
    /// ggml `Q4_1` (per-tensor GGML_TYPE 3): 4-bit quants with a per-block scale
    /// AND min (20 bytes/block: scale + min + 16-byte nibbles; `x = nibble *
    /// scale + min`). Dequantized to f32 at load.
    Q4_1,
    /// ggml `Q5_1` (per-tensor GGML_TYPE 7): 5-bit quants with a per-block scale
    /// AND min (24 bytes/block: scale + min + 4-byte high-bit field + 16-byte
    /// nibbles; `x = (nibble | hi<<4) * scale + min`). Dequantized to f32 at load.
    Q5_1,
    /// ggml `Q6_K` (per-tensor GGML_TYPE 14): k-quant 6-bit, 256-value
    /// super-blocks (210 bytes: 128-byte low-nibbles + 64-byte high-2-bits +
    /// 16-byte int8 sub-scales + `f16` super-scale; `x = d * sub_scale * (6bit −
    /// 32)`). Dequantized to f32 at load.
    Q6_K,
    /// ggml `Q4_K` (per-tensor GGML_TYPE 12): k-quant 4-bit, 256-value
    /// super-blocks (144 bytes: `f16 d, f16 dmin, scales[12] (8×6-bit packed
    /// scale+min), qs[128] (4-bit)`; per 32-value sub-block `x = d*sc*nibble −
    /// dmin*min`, sub-scales unpacked via `get_scale_min_k4`). Dequantized to f32
    /// at load.
    Q4_K,
    /// ggml `Q5_K` (per-tensor GGML_TYPE 13): k-quant 5-bit, 256-value
    /// super-blocks (176 bytes: `f16 d, f16 dmin, scales[12], qh[32] (high bit),
    /// qs[128] (low 4-bit)`; `x = d*sc*((nibble)+(high-bit?16:0)) − dmin*min`,
    /// same `get_scale_min_k4` sub-scales as `Q4_K` plus a per-group high-bit
    /// plane). Dequantized to f32 at load.
    Q5_K,
    /// ggml `Q3_K` (per-tensor GGML_TYPE 11): k-quant 3-bit, 256-value
    /// super-blocks (110 bytes: `hmask[32] (high bit), qs[64] (2-bit), scales[12]
    /// (bit-shuffled 6-bit), f16 d`; no per-block min — `x = d*(scale−32)*(2bit −
    /// (hmask-bit?0:4))`). Dequantized to f32 at load.
    Q3_K,
    /// ggml `Q2_K` (per-tensor GGML_TYPE 10): k-quant 2-bit, 256-value
    /// super-blocks (84 bytes: `scales[16] (4-bit scale | 4-bit min), qs[64]
    /// (2-bit), f16 d, f16 dmin`; `x = d*(sc&0xF)*2bit − dmin*(sc>>4)`).
    /// Dequantized to f32 at load — the coarsest quant native decodes.
    Q2_K,
}

/// Mel filterbank embedded in the ggml model file (`n_mel x n_fft_bins`,
/// row-major: `data[mel * n_fft_bins + bin]`). Using the file's own filters
/// guarantees our frontend matches whisper.cpp's bin weights exactly.
#[derive(Debug, Clone)]
pub struct MelFilterbank {
    pub n_mel: usize,
    pub n_fft_bins: usize,
    pub data: Vec<f32>,
}

/// Log-mel spectrogram, mel-major (`data[mel * n_frames + frame]`).
#[derive(Debug, Clone)]
pub struct Mel {
    pub n_mel: usize,
    pub n_frames: usize,
    pub data: Vec<f32>,
}

/// Row-major f32 matrix: `data[row * cols + col]`. The single tensor
/// currency of the inference path; weights are pre-transposed at load time
/// so every matmul is a contiguous `[m,k] x [k,n]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    #[must_use]
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(rows * cols, data.len(), "Mat shape/data mismatch");
        Self { rows, cols, data }
    }

    #[must_use]
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

/// The ordered list of directories searched for ggml model files by short
/// name, derived from the current process environment.
///
/// Precedence (highest first):
/// 1. The FrankenWhisper release-package directory beneath
///    `$FRANKEN_WHISPER_MODEL_DIR`, when configured.
/// 2. `$FRANKEN_WHISPER_MODEL_DIR` — operator-chosen production model dir.
/// 3. `$FRANKEN_WHISPER_TEST_MODEL_DIR` — CI / dev fixtures.
/// 4. The verified FrankenWhisper release-package directory beneath the default
///    production cache.
/// 5. `~/.cache/franken_whisper/models` — default production cache.
/// 6. `~/.cache/franken_whisper/test-models` — default test cache.
/// 7. `~/models/whisper` — the conventional whisper.cpp download location.
///
/// Empty env vars are skipped. The home-relative entries are omitted entirely
/// when `$HOME` is unset (rather than rooting at the filesystem root). Unit
/// tests also omit those implicit caches unless
/// `FRANKEN_WHISPER_ULTRA_STRESS=1`; an explicit model/test-model directory is
/// still honored. This keeps an ordinary `cargo test` bounded on developer
/// machines that happen to have multi-gigabyte models installed. This is the
/// single source of truth shared by [`find_model_file`], [`resolve_model`], and
/// [`native_model_available`], so the search order can never drift between
/// them.
#[must_use]
fn model_search_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("FRANKEN_WHISPER_MODEL_DIR")
        && !dir.is_empty()
    {
        let root = PathBuf::from(dir);
        dirs.push(
            root.join("whisper")
                .join(crate::model_distribution::WHISPER_ARTIFACT_VERSION),
        );
        dirs.push(
            root.join("whisper")
                .join(crate::model_distribution::TINY_EN_ARTIFACT_VERSION),
        );
        dirs.push(
            root.join("whisper")
                .join(crate::model_distribution::TINY_ARTIFACT_VERSION),
        );
        dirs.push(root);
    }
    if let Ok(dir) = std::env::var("FRANKEN_WHISPER_TEST_MODEL_DIR")
        && !dir.is_empty()
    {
        dirs.push(PathBuf::from(dir));
    }
    if implicit_home_models_enabled()
        && let Some(home) = std::env::var_os("HOME")
    {
        let home = PathBuf::from(home);
        let cache_root = home.join(".cache").join("franken_whisper").join("models");
        dirs.push(
            cache_root
                .join("whisper")
                .join(crate::model_distribution::WHISPER_ARTIFACT_VERSION),
        );
        dirs.push(
            cache_root
                .join("whisper")
                .join(crate::model_distribution::TINY_EN_ARTIFACT_VERSION),
        );
        dirs.push(
            cache_root
                .join("whisper")
                .join(crate::model_distribution::TINY_ARTIFACT_VERSION),
        );
        dirs.push(cache_root);
        dirs.push(
            home.join(".cache")
                .join("franken_whisper")
                .join("test-models"),
        );
        dirs.push(home.join("models").join("whisper"));
    }
    dirs
}

fn implicit_home_models_enabled() -> bool {
    !cfg!(test) || std::env::var("FRANKEN_WHISPER_ULTRA_STRESS").is_ok_and(|value| value == "1")
}

/// The on-disk filename a short model name maps to (`tiny.en` → `ggml-tiny.en.bin`).
#[must_use]
fn model_file_name(short_name: &str) -> String {
    format!("ggml-{short_name}.bin")
}

/// Measurement-only span emission for the profiling workflow
/// (`profiling-software-performance`). When `FRANKEN_WHISPER_PERF_SPANS=1`,
/// stage timings are written to stderr as one JSON object per line with the
/// `perf.profile.span_summary` event name. Never enabled by default; adds two
/// atomic loads when off. Do NOT use for production telemetry (events go
/// through the orchestrator's NDJSON stream instead).
pub(crate) fn perf_spans_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FRANKEN_WHISPER_PERF_SPANS").is_ok_and(|v| v == "1"))
}

/// Whether the f16-resident decoder compute path is enabled.
///
/// This is the runtime kill-switch for the f16-GEMV lever
/// (`FRANKEN_WHISPER_NATIVE_F16_COMPUTE`): when ON, decoder linear/logits
/// weights that are stored as f16 in the ggml file are kept f16-resident and
/// dequantized inside a fused GEMV (`out[o] = dot(W[o,:], x)` over natural
/// `[out, in]` rows) instead of being dequantized to a full f32 `Mat` and
/// pre-transposed at load. This halves the decoder weights' resident footprint
/// AND skips the load-time transpose; the value of every weight is **exact**
/// (the f16→f32 dequant changes nothing), only the dot-product accumulation
/// order differs from `matrixmultiply`'s blocked f32 sgemm — so it is a
/// **numerics-affecting** lever.
///
/// # Default is ON — vectorized dequant flips the pass-2 regression to a win
///
/// Pass 2 shipped this path **default OFF** because, although its conformance
/// gate passed, the interleaved e2e wall A/B *regressed* (+27% tiny / +12%
/// large): the per-element `half`→f32 dequant was interleaved with the FMA
/// inside the dot loop, which serialized BOTH the half widen and the multiply-
/// add and blocked autovectorization. Pass 3 fixed the kernel
/// ([`super::nn::gemv_f16`]): each weight row is now bulk-dequantized via the
/// SIMD `HalfFloatSliceExt::convert_to_f32_slice` (4-wide aarch64 `fp16` /
/// 8-wide x86 `f16c`) into a reused f32 scratch buffer, then dotted with the
/// vectorizable 8-lane [`super::nn::dot8`]. Measured on M4 Pro:
///
/// * isolated GEMV (`f16_gemv_dequant_1280x1280`): ~1080 µs → ~205 µs (≈5.3×;
///   3.0 → ~16 GFLOP/s),
/// * criterion vs round2-pre (f32): `decoder_token_step_large` −56.5%,
///   `logits_gemv_large` −19.3%, `decoder_token_step_tiny` −7.9%,
/// * interleaved e2e wall A/B (same binary, env toggled, jfk, ≥8 pairs,
///   min/p25): **large-v3-turbo min −11.5% / p25 −8.6%** (was +12% in pass 2),
///   **tiny.en min −0.3% / p25 −1.6%** (was +27%) — i.e. a clear win on large
///   and within noise (slightly better) on tiny.
///
/// The conformance gate passed again: f16-ON transcripts are
/// `ON == OFF == golden` (text and every segment timestamp identical) on BOTH
/// tiny.en and large-v3-turbo, and the native-engine lib tests are 195/195
/// green with the switch ON and OFF. The decision gate (e2e min improves on
/// both, or improves on one and within noise on the other) is satisfied, so the
/// lever is now shipped **default ON**. The env var remains as an opt-OUT kill
/// switch.
///
/// Read once via [`OnceLock`]; costs one atomic load. Accepts the usual
/// truthy spellings (`1`/`true`/`on`/`yes`) and falsy ones (`0`/`false`/`off`/
/// `no`); an unset or unrecognized value falls back to the compiled-in default.
pub(crate) fn f16_compute_enabled() -> bool {
    /// Compiled-in default when the env var is unset/unrecognized.
    ///
    /// **ON**: pass 3 vectorized the dequant (bulk SIMD `convert_to_f32_slice`
    /// then an 8-lane `dot8`), flipping the pass-2 e2e regression to a win
    /// (large-v3-turbo e2e min −11.5%, tiny.en within noise) while the
    /// conformance gate stayed clean (ON==OFF==golden, 195/195 lib tests green
    /// both states). See the function docs for the full evidence.
    const DEFAULT_ON: bool = true;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("FRANKEN_WHISPER_NATIVE_F16_COMPUTE") {
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => true,
                "0" | "false" | "off" | "no" => false,
                _ => DEFAULT_ON,
            },
            Err(_) => DEFAULT_ON,
        },
    )
}

/// Whether to run the tied-output (logits) projection through the int8/Q8
/// weight-quantized GEMV ([`nn::gemv_i8`]) instead of the f16 fused GEMV.
///
/// The logits stream is the model's largest tensor (`[n_vocab, n_state]`, 132 MB
/// f16 for large-v3-turbo) and is DRAM-bandwidth-bound in decode; int8 halves the
/// bytes (measured 1.86× single-thread, 3.5× tight-loop vs f16). It is a
/// NUMERICS-AFFECTING approximation (int8 ≈ 256 levels vs f16 ≈ 1000s), but the
/// logits are the FINAL projection — argmax-robust, and quantizing here leaves the
/// hidden state untouched. Validated transcript-identical to both the f16 path and
/// the whisper-cli golden reference on jfk for tiny.en AND large-v3-turbo across
/// every dispatch path (the whisper.cpp reference itself runs `MATMUL_INT8`), so it
/// is **ON by default**. Set `FRANKEN_WHISPER_INT8_LOGITS=0` to force the exact f16
/// path (bit-level A/B, or a hypothetical regressing input).
pub(crate) fn int8_logits_enabled() -> bool {
    const DEFAULT_ON: bool = true;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FRANKEN_WHISPER_INT8_LOGITS") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => DEFAULT_ON,
    })
}

/// Whether to run the decoder MLP up-projection (fc1 `[4·n_state, n_state]`,
/// `mlp_0`, feeding GELU) through the int8/Q8 GEMV ([`nn::gemv_i8`]) on the
/// per-token decode path (`tq == 1`). The down-projection (`mlp_2`) stays f16.
///
/// The MLP is ~28% of decode. In real per-token decode the working set (4×26 MB
/// MLP + 132 MB logits ≈ 250 MB) ≫ 128 MB L3, so the MLP weights are DRAM-resident
/// and int8 (half the bytes) is MEASURED 1.65–1.76× per linear (cache-cold probe).
///
/// **fc1-only** is the safe subset: `mlp_2` writes DIRECTLY into the residual
/// stream, so its per-token int8 rounding compounds across layers/tokens and was
/// the source of a turbo trailing-artifact under the both-quant variant (6c4b53d).
/// `mlp_0`'s error is instead absorbed by GELU saturation before it reaches the
/// residual, so quantizing ONLY it is transcript byte-exact vs the f16 baseline on
/// both tiny.en and large-v3-turbo (jfk golden) — hence **ON by default**. It still
/// captures ~1.20× on the MLP-GEMV span (~4.6% e2e decode). whisper.cpp's Q8_0
/// models quantize the whole MLP, so int8 here is a proven-safe class of target.
/// Disable with `FRANKEN_WHISPER_INT8_MLP=0`. Prefill (`tq > 1`) keeps the f16 path.
pub(crate) fn int8_mlp_enabled() -> bool {
    const DEFAULT_ON: bool = true;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FRANKEN_WHISPER_INT8_MLP") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => DEFAULT_ON,
    })
}

/// Whether to run the ENCODER linear GEMMs (attn q/k/v/out + mlp fc1/fc2) through
/// the maddubs 7-bit-weight int8 path ([`nn::matmul_bias_i7`]) instead of f32
/// sgemm. **DEFAULT OFF = f32 = byte-identical.** When on, each linear weight is
/// quantized to i7 ONCE at load; the per-window activation is quantized to u8 and
/// the GEMM runs `_mm256_maddubs_epi16` (measured 1.56-1.58x f32 on the MLP GEMMs,
/// integer-EXACT/non-saturating for i7, docs/NEGATIVE_EVIDENCE d8b8df6). NON-byte-
/// exact vs f32 sgemm (int8 quantization) -> owner-gated on a transcript A/B, hence
/// default off. Env: `FRANKEN_WHISPER_ENC_INT8=1`.
///
/// **e2e REALITY CHECK (turbo, 2026-07-13, `NEGATIVE_EVIDENCE` tick 13g): the
/// 1.56-1.58x is a per-GEMM MICROBENCH; it does NOT translate to e2e.** Measured on
/// real large-v3-turbo (jfk, 6 reps, alternating): `encoder_window` +3-4%,
/// `backend_run` +2.2% only — because attn_sdpa (42.9% of encoder) is external and
/// UNCHANGED, `attn_out` is already i8i32 by default, and the external f32 sgemm is
/// already fast (int8 barely wins on CPU without VNNI on this Zen3 box).
/// And it's non-byte-exact on real speech (track01: 2 word-diffs). ~2% e2e for a WER
/// risk is not worth a default flip — keep OFF. Do not cite "1.5x" as an e2e figure.
pub(crate) fn enc_int8_enabled() -> bool {
    const DEFAULT_ON: bool = false;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FRANKEN_WHISPER_ENC_INT8") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => DEFAULT_ON,
    })
}

/// Whether to FREE the f32 encoder weight copies (`attn_{q,k,v,out}_w`,
/// `mlp_{fc,proj}_w`) after they have been quantized to i7/i8 at load. In the
/// default full-int8 config every encoder linear runs through its i7/i8 quant
/// ([`encoder::enc_linear`] reads the f32 `w_t` **only** when the i7 field is
/// `None`), so once a linear is quantized its f32 copy is dead weight — ~2.5 GB
/// of steady-state RSS on turbo (78 MiB/layer × 32). Freeing it is **byte-exact**
/// (the forward never reads a freed weight) and load-time frees the f32 quant
/// source too, so the ~2.5 GB is never first-touched: MEASURED on turbo/jfk
/// −46% peak RSS (5.29→2.83 GB) AND **−12% single-shot wall** (2.77→2.43 s) via
/// −610 k page faults (1.77→1.16 M) — the retained f32 was pure page-fault tax.
/// `FW_ENC_FREE_F32`, **default ON** (kill-switch: `FW_ENC_FREE_F32=0` restores the
/// retained-f32 behavior byte-for-byte). Freeing is per-linear conditional on that
/// linear having an i7/i8 copy (an un-quantized linear keeps its f32 regardless),
/// and is NOT applied when the weight-roundtrip harness is active (it rewrites the
/// f32 in place) nor on macOS (the GPU encode stack reads the f32) — see the
/// `from_ggml` guard. Transcript verified byte-identical off-vs-on (turbo/jfk).
#[cfg(not(target_os = "macos"))]
pub(crate) fn enc_free_f32() -> bool {
    const DEFAULT_ON: bool = true;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FW_ENC_FREE_F32") {
        // Kill-switch: explicit 0/off/false/no restores the retained-f32 behavior.
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
        Err(_) => DEFAULT_ON,
    })
}

/// Optional cap on how many model-weight tensors load+quantize concurrently
/// across the whole (encoder ∥ decoder) weight build, below the run's own
/// compute width. When set and smaller than the run's pool, the `rayon::join`
/// in [`decode::LoadedModel::from_ggml`] runs in a capped native pool of that
/// many workers (both builds' layer `into_par_iter`s share it), inheriting the
/// run's device permission; otherwise the build runs in the run's pool.
///
/// **Default = none: the load uses the run's `--threads` pool**
/// (bd-threads-flag-unbounded-f4pq). The old default built a fresh
/// `host∧32`-worker pool per load on top of the ambient pool, because the
/// per-weight `thread::scope` workers piled onto the 64-way ambient pool and
/// oversubscribed it (`model_weights` ~441 → ~394 ms with the cap, 64-core
/// box). Those band splits now run as pool jobs (`plat::scope`), so that
/// oversubscription is gone, and a second pool would put the run over its
/// `--threads` bound. Byte-exact either way (thread count never changes the
/// quantized output).
///
/// `FW_LOAD_WORKERS=<N>` sets the cap: a smaller `N` further bounds the
/// transient per-tensor buffers (with [`ggml`]'s streaming loader, bd-A14,
/// default on, each in-flight tensor holds a pooled read buffer, one of them
/// sized for the ~133 MB token embedding — lower peak RSS, traded against a
/// longer load).
/// It is an explicit opt-in that uses those `N` workers during the load, then
/// returns them to the same bounded idle cache as other native pools.
/// `0` / non-numeric = no cap.
pub(crate) fn load_worker_cap() -> Option<usize> {
    static CAP: OnceLock<Option<usize>> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("FW_LOAD_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
    })
}

/// Whether to run ONLY the ENCODER MLP up-projection (`mlp.0`/fc1, feeding GELU) through the
/// maddubs i7 int8 GEMM, leaving attention (q/k/v/out) and fc2/`mlp.2` on f32 sgemm.
/// `FW_ENC_INT8_FC1`, **default OFF = f32 = byte-identical**.
///
/// This applies the PROVEN decode `mlp_0`/fc1-only recipe ([`int8_mlp_enabled`],
/// [[project_int8_mlp_fc1_default_on]]) to the encoder: only fc1 feeds GELU, whose saturation
/// absorbs the weight-quant error before it reaches the residual, so decode fc1-only int8 is
/// transcript byte-exact while both-quant / attention-quant is not. The prior encoder-int8 digs
/// quantized the WHOLE encoder (incl. attention) and hit intrinsic proper-noun errors from the
/// cross-attention alignment ([[project_turbo_encoder_dominates]]); fc1-only keeps attention f32
/// so that alignment is preserved. Open question this tests: whether GELU-absorption survives the
/// encoder's 32 stacked layers (vs the decoder's 4). Load-time i7 quantize only; the maddubs GEMV
/// kernel is unchanged. NON-byte-exact when ON (int8 quantization) ⇒ owner-gated on a transcript
/// A/B; hence default off. Mutually exclusive with the full [`enc_int8_enabled`] (that wins).
pub(crate) fn enc_int8_fc1_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("FW_ENC_INT8_FC1")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "on" | "true" | "yes")
        )
    })
}

/// Whether to int8 the encoder attention INPUT projections (q/k/v) IN ADDITION to
/// `mlp.0`/fc1, keeping `attn.out` + `mlp.2`/fc2 on f32. `FW_ENC_INT8_ATTN_IN`,
/// **default OFF = byte-identical**. Q/K/V feed the attention SCORES → softmax
/// (error-robust; the DECODE runs qkv int8 default-on), while out/fc2 feed the
/// RESIDUAL (not GELU/softmax-absorbed — the [`enc_int8_fc1_only`] culprit class).
/// A faithfulness probe: does the prior whole-attention int8 proper-noun failure
/// ([[project_turbo_encoder_dominates]]) come from the in-projections or from the
/// residual-feeding out/fc2? NON-byte-exact when ON ⇒ owner-gated. Takes precedence
/// over [`enc_int8_fc1_only`]; subordinate to full [`enc_int8_enabled`].
pub(crate) fn enc_int8_attn_in() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("FW_ENC_INT8_ATTN_IN")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "on" | "true" | "yes")
        )
    })
}

/// FULL quality-safe encoder int8: q/k/v/fc1/fc2 through the fast i7 maddubs
/// GEMM AND the residual-feeding `attn.out` through a **full i8**
/// (per-output-channel amax/127, 8 bits) i32-accumulate GEMM
/// ([`encoder::matmul_bias_i8`]) instead of the i7 maddubs.
///
/// Selected per model by [`encoder_int8_effective_policy_decision`]:
/// `FW_ENC_ATTN_OUT_I8I32=1` forces it, `=0` forces f32, and unset follows
/// [`encoder_int8_policy_decision`], which since calibration
/// [`ENCODER_INT8_CALIBRATION_ID`] picks **f32 for every model**: both
/// calibrated shapes measured a positive corpus WER delta against the 0.0
/// budget (`docs/planning/DISCREPANCIES.md` DISC-010). The int8 arm stays a
/// supported operator opt-in for throughput-bound work.
///
/// The decision picks the weights the CPU encoder runs. The macOS Metal
/// encoder (models with `n_state` ≥ 1024 while
/// [`encoder::gpu_encoder_available`]) never runs the int8 kernels under
/// either arm: its GEMMs take f16 weights and f32 activations
/// ([`encoder::metal_encoder_precision`]). Without AVX2 the
/// int8 arm runs the portable scalar kernels. The older owner gates
/// `FRANKEN_WHISPER_ENC_INT8` and `FW_ENC_INT8_ATTN_IN` take precedence over
/// the decision, and `FW_ENC_INT8_FC1` applies when it selects f32. Each run
/// records what its encoder forwards actually ran, per GEMM family and with
/// the gate that chose it, in `raw_output.encoder_execution`.
///
/// History. Prior digs proved full-encoder int8 mangles proper nouns ONLY through the
/// residual-feeding `attn.out` ("Frank at"; [[project_turbo_encoder_dominates]]),
/// and attributed it to "the maddubs arithmetic." But franken's maddubs is
/// already i32-accumulate and non-saturating (i7 weight chosen so
/// `_mm256_maddubs_epi16` cannot i16-saturate) — so the untested variable is the
/// **1 bit of weight precision** (i7 vs i8). MEASURED (track01): the full config
/// PRESERVES `Franco`/`Franken`/`FrankenSearch` (45 benign word-diffs, NO
/// "Frank at"), where i7-maddubs `attn.out` mangles them (60 diffs → "Frank at").
/// This lifts the quality-fatal blocker on full-encoder int8: all 6 GEMMs are now
/// int8 ⇒ 0 f32 GEMMs/layer ⇒ the fast non-monotonic-mix state (the f32-mix
/// pessimum only bites at exactly 1 f32 GEMM) ⇒ **1.47× encoder_window** (jfk×3
/// window-1, min-of-5) vs f32, beating the prior quality-safe max `attn_in` (1.23×)
/// by ~20% at equal proper-noun fidelity. It was the default for `tiny.en` and
/// `large-v3-turbo` from calibration `encoder-int8-calibration-2026-07-10`, whose
/// only live transcript gate was the 11 s JFK clip (its "9/9 paired fixture
/// corpus" compares committed JSON files and never runs the encoder).
///
/// The calibration record that sets the default encoder precision. Its corpus,
/// commands and per-model results are in `docs/PERF_LEDGER.md` under this id.
pub(crate) const ENCODER_INT8_CALIBRATION_ID: &str = "encoder-int8-calibration-2026-10-08";

/// Largest corpus WER delta (int8 minus f32) that admits the int8 default.
pub(crate) const ENCODER_INT8_WER_DELTA_BUDGET: f64 = 0.0;

/// Per-layer relative-RMSE budget for the quantized encoder weights.
const ENCODER_INT8_QUANT_REL_RMSE_BUDGET: f64 = 0.09;

/// One model's row in calibration [`ENCODER_INT8_CALIBRATION_ID`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct EncoderInt8Calibration {
    /// Pooled corpus WER of the quality-safe int8 encoder minus the f32 encoder:
    /// same binary, both arms forced by `FW_ENC_ATTN_OUT_I8I32`, greedy decode,
    /// `--language en`, scored against the human references.
    pub corpus_wer_delta: f64,
}

/// `tiny.en`: 395 vs 389 word errors (int8 vs f32) over 7,659 reference words
/// (61 TTS narration lines + 328 LibriSpeech test-clean utterances).
const TINY_EN_ENCODER_INT8_CALIBRATION: EncoderInt8Calibration = EncoderInt8Calibration {
    corpus_wer_delta: 6.0 / 7_659.0,
};

/// `large-v3-turbo`: 195 vs 187 word errors over the same 7,659 words.
const LARGE_V3_TURBO_ENCODER_INT8_CALIBRATION: EncoderInt8Calibration = EncoderInt8Calibration {
    corpus_wer_delta: 8.0 / 7_659.0,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EncoderInt8PolicyAction {
    F32Encoder,
    QualitySafeInt8Encoder,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct EncoderInt8PolicyDecision {
    pub action: EncoderInt8PolicyAction,
    pub reason: &'static str,
    pub calibration_id: &'static str,
    pub corpus_wer_delta_budget: f64,
    /// The calibration's measured corpus WER delta for this model, or `None`
    /// when the model shape has no calibration row.
    pub measured_corpus_wer_delta: Option<f64>,
    pub quant_rel_rmse_budget: f64,
}

impl EncoderInt8PolicyDecision {
    #[must_use]
    pub fn enabled(self) -> bool {
        self.action == EncoderInt8PolicyAction::QualitySafeInt8Encoder
    }
}

/// Expected-loss default policy for the quality-safe encoder int8 arm.
///
/// State: compiled CPU feature class, the model's row in calibration
/// [`ENCODER_INT8_CALIBRATION_ID`] (measured corpus WER delta), and the
/// operator override (applied by [`encoder_int8_effective_policy_decision`]).
/// Actions: f32 encoder or quality-safe int8. Loss: false-accepting int8 with
/// word errors is high loss; falling back to f32 only pays speed. Admission:
/// int8 needs a calibration row whose measured delta is inside
/// [`ENCODER_INT8_WER_DELTA_BUDGET`]. Deterministic fallback: f32 for non-AVX2
/// builds, unknown shapes, and every row over budget (currently both rows).
#[must_use]
pub(crate) fn encoder_int8_policy_decision(hparams: &WhisperHParams) -> EncoderInt8PolicyDecision {
    encoder_int8_policy_from_calibration(
        encoder_i8_kernel_supported(),
        encoder_int8_calibration(hparams),
    )
}

/// The admission rule behind [`encoder_int8_policy_decision`], separated from
/// the compile-time CPU check so every branch is testable on every target.
#[must_use]
fn encoder_int8_policy_from_calibration(
    kernel_supported: bool,
    calibration: Option<EncoderInt8Calibration>,
) -> EncoderInt8PolicyDecision {
    let (action, reason) = match calibration {
        _ if !kernel_supported => (EncoderInt8PolicyAction::F32Encoder, "cpu_feature_fallback"),
        None => (
            EncoderInt8PolicyAction::F32Encoder,
            "uncalibrated_model_fallback",
        ),
        Some(row) if row.corpus_wer_delta > ENCODER_INT8_WER_DELTA_BUDGET => (
            EncoderInt8PolicyAction::F32Encoder,
            "calibration_wer_budget_exceeded",
        ),
        Some(_) => (
            EncoderInt8PolicyAction::QualitySafeInt8Encoder,
            "calibrated_model_budget_pass",
        ),
    };
    EncoderInt8PolicyDecision {
        action,
        reason,
        calibration_id: ENCODER_INT8_CALIBRATION_ID,
        corpus_wer_delta_budget: ENCODER_INT8_WER_DELTA_BUDGET,
        measured_corpus_wer_delta: calibration.map(|row| row.corpus_wer_delta),
        quant_rel_rmse_budget: ENCODER_INT8_QUANT_REL_RMSE_BUDGET,
    }
}

/// Whether `hparams` is the `large-v3-turbo` checkpoint (as opposed to `tiny.en` or an
/// unknown model). Used both for the encoder int8 calibration set and for the poly-softmax
/// enablement, which is proven WER-neutral on this model but NOT on `tiny.en`.
#[must_use]
pub(crate) fn is_large_v3_turbo(hparams: &WhisperHParams) -> bool {
    hparams.n_vocab == 51_866
        && hparams.n_audio_ctx == 1_500
        && hparams.n_audio_state == 1_280
        && hparams.n_audio_head == 20
        && hparams.n_audio_layer == 32
        && hparams.n_text_state == 1_280
        && hparams.n_text_layer == 4
        && hparams.n_mels == 128
        && hparams.ftype == 1
}

/// The model's row in calibration [`ENCODER_INT8_CALIBRATION_ID`], or `None`
/// for a shape the int8 encoder was never calibrated on.
#[must_use]
fn encoder_int8_calibration(hparams: &WhisperHParams) -> Option<EncoderInt8Calibration> {
    let tiny_en = hparams.n_vocab == 51_864
        && hparams.n_audio_ctx == 1_500
        && hparams.n_audio_state == 384
        && hparams.n_audio_head == 6
        && hparams.n_audio_layer == 4
        && hparams.n_text_state == 384
        && hparams.n_text_layer == 4
        && hparams.n_mels == 80
        && hparams.ftype == 1;
    if tiny_en {
        Some(TINY_EN_ENCODER_INT8_CALIBRATION)
    } else if is_large_v3_turbo(hparams) {
        Some(LARGE_V3_TURBO_ENCODER_INT8_CALIBRATION)
    } else {
        None
    }
}

/// Decide whether `ft_kernel_cpu`'s 8-lane poly softmax is admitted for a model.
///
/// **`large-v3-turbo` only.** Evidence (bd-bcm7, `docs/PROPOSAL_ft_sdpa_poly_exp_default_on.md`):
/// transcript **byte-identical** on jfk ×1/×3/×8, WER vs whisper.cpp **Δ 0.000**, e2e **1.0722×**
/// (cv 0.8%, 5/5 paired). `tiny.en` is **uncertified** (regressed on track01) and stays OFF.
/// The decision is stored on the loaded encoder and applied for the complete CPU
/// encoder forward. It must not be installed here as process-global state: two
/// different models can load or run concurrently in one embedding process.
///
/// Controls: `FW_SDPA_POLY_EXP=0` kills it even on turbo; `FT_SDPA_POLY_EXP=1` forces it on for any
/// model (operator override, e.g. for a certified fine-tune).
pub(crate) fn sdpa_poly_exp_for(hparams: &WhisperHParams) -> bool {
    let killed = std::env::var("FW_SDPA_POLY_EXP").as_deref() == Ok("0");
    let forced = std::env::var("FT_SDPA_POLY_EXP").as_deref() == Ok("1");
    forced || (is_large_v3_turbo(hparams) && !killed)
}

#[must_use]
pub(crate) fn encoder_i8_kernel_supported() -> bool {
    cfg!(all(target_arch = "x86_64", target_feature = "avx2"))
}

/// Each calibrated model with the default its calibration row selects on this
/// build, before any operator override (for `fw capabilities --json`).
#[must_use]
pub(crate) fn encoder_int8_calibrated_defaults() -> [(&'static str, EncoderInt8PolicyDecision); 2] {
    let decide =
        |row| encoder_int8_policy_from_calibration(encoder_i8_kernel_supported(), Some(row));
    [
        ("tiny.en", decide(TINY_EN_ENCODER_INT8_CALIBRATION)),
        (
            "large-v3-turbo",
            decide(LARGE_V3_TURBO_ENCODER_INT8_CALIBRATION),
        ),
    ]
}

/// The process-wide `FW_ENC_ATTN_OUT_I8I32` override: `Some(true)` forces the
/// quality-safe int8 encoder, `Some(false)` forces f32, `None` (unset or
/// unrecognized) keeps the calibrated default.
pub(crate) fn enc_attn_out_i8i32_override() -> Option<bool> {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| match std::env::var("FW_ENC_ATTN_OUT_I8I32") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => Some(true),
            "0" | "off" | "false" | "no" => Some(false),
            _ => None,
        },
        Err(_) => None,
    })
}

pub(crate) fn enc_attn_out_i8i32_for(hparams: &WhisperHParams) -> bool {
    encoder_int8_effective_policy_decision(hparams).enabled()
}

/// The encoder precision a load actually uses: the calibrated default
/// ([`encoder_int8_policy_decision`]) unless `FW_ENC_ATTN_OUT_I8I32` overrides it.
#[must_use]
pub(crate) fn encoder_int8_effective_policy_decision(
    hparams: &WhisperHParams,
) -> EncoderInt8PolicyDecision {
    apply_encoder_int8_override(
        enc_attn_out_i8i32_override(),
        encoder_int8_policy_decision(hparams),
    )
}

/// `Some(true)` forces the quality-safe int8 arm and `Some(false)` forces f32,
/// on any model and target (for the CPU encoder; see
/// [`ENCODER_INT8_CALIBRATION_ID`] for the Metal encoder); `None` keeps the
/// calibrated default. The forced decisions keep the default's calibration
/// fields, so a report still shows what the calibration measured for the
/// model.
#[must_use]
fn apply_encoder_int8_override(
    operator_override: Option<bool>,
    default: EncoderInt8PolicyDecision,
) -> EncoderInt8PolicyDecision {
    match operator_override {
        Some(true) => EncoderInt8PolicyDecision {
            action: EncoderInt8PolicyAction::QualitySafeInt8Encoder,
            reason: "operator_forced_quality_safe_int8",
            ..default
        },
        Some(false) => EncoderInt8PolicyDecision {
            action: EncoderInt8PolicyAction::F32Encoder,
            reason: "operator_f32_kill_switch",
            ..default
        },
        None => default,
    }
}

/// When the int8 encoder attention-input path is active (q/k/v are i7), fuse the
/// SDPA gather into the maddubs GEMM: q/k/v are written DIRECTLY in head-major
/// layout ([`nn::attention_from_i7_qkv`]), skipping the separate
/// `sdpa_gather_head_major` transpose (a DRAM-latency floor, ledger 2026-07-04).
/// `FW_ENC_QKV_FUSED`, **default ON** (kill-switch `=0`). BYTE-IDENTICAL to the
/// two-step path (same maddubs dots + same head-major permutation ⇒ identical SDPA
/// inputs ⇒ identical transcript, verified on track01 + jfk×3) — a pure
/// speed/scheduling change WITHIN the already-gated int8 path, so default-on adds
/// zero risk to the default (int8-off) engine: the fused path only fires when
/// q/k/v are i7 (i.e. an encoder int8 gate is also on). MEASURED 1.082× on the int8
/// encoder_window (133 ms/window saved by dropping `sdpa_gather_head_major`),
/// lifting the full quality-safe int8 config to ~1.67× vs f32.
pub(crate) fn enc_qkv_fused() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("FW_ENC_QKV_FUSED")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Fold the encoder MLP GELU into fc2's int8 activation-quantize
/// (`nn::matmul_bias_i7_gelu`). `FW_ENC_GELU_FUSED`, **default ON** (kill-switch
/// `=0`). BYTE-IDENTICAL to the separate `nn::gelu` + `matmul_bias_i7` (same
/// GGML_GELU_FP16 table+clamp per element, same per-row quant), a pure
/// memory-traffic change WITHIN the already-gated int8 MLP: the classic form
/// writes a full `[1500, 5120]` GELU'd buffer and re-reads it to quantize; the
/// fused form GELUs each row into a per-worker L1 scratch during the quant,
/// eliminating that ~30 MiB (partly DRAM-resident) fc1-output round-trip. Only
/// fires when `mlp_proj` is i7 (an encoder int8 gate is on), so default-on adds
/// zero risk to the default (int8-off) engine. Kill-switch restores the separate
/// `gelu` + `enc_linear` path.
pub(crate) fn enc_gelu_fused() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("FW_ENC_GELU_FUSED")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Error-feedback weight quant for the DECODER per-row int8 weights (`nn::quantize_f16_to_i8`,
/// used by the default-ON `gemv_i8` path: logits, mlp_0, qkv, cross_q, self_out, cross_out).
/// `FW_DEC_EF`, default OFF = byte-identical. The decoder int8 is DEFAULT-ON and diverges from
/// the f32 decoder by a MEASURED ~32 word-diffs on track01 (the f32 decoder ≈ whisper.cpp's f16
/// reference), so this gap is a faithfulness cost paid for int8 speed. Error-feedback (the same
/// scheme validated strictly ≥ plain int8 for the ENCODER weights, [`enc_ef_quant`]) carries each
/// weight's rounding residual forward along the contraction dim, reducing accumulated dot bias —
/// STABLE here because the weight is a STATIC operand (the encoder lesson: EF only on static
/// operands; EF-activations was dynamic and regressed). Load-time only ⇒ ZERO runtime cost; the
/// int8 GEMV kernel is unchanged. If it reduces the decoder int8 gap it improves the DEFAULT
/// path's faithfulness for free (owner-gated to flip default since it changes the transcript).
pub(crate) fn dec_ef_quant() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("FW_DEC_EF").ok().as_deref().map(str::trim),
            Some("1" | "on" | "true" | "yes")
        )
    })
}

/// Feasibility harness (default OFF): `FW_ENC_WEIGHT_ROUNDTRIP` replaces every f32 encoder
/// GEMM weight with its i7 quantize→dequantize roundtrip at load, so the EXISTING f32 encoder
/// measures the WEIGHT-quant-granularity effect on the transcript (does block-wise recover the
/// int8 encoder's proper-noun errors?) without the block-wise maddubs kernel. Returns
/// `Some(None)` for `row` (per-output-column scale = current int8 granularity), `Some(Some(n))`
/// for a positive `n` (block size along the contraction dim, e.g. 32), `None` when unset/off.
pub(crate) fn enc_weight_roundtrip() -> Option<Option<usize>> {
    static V: OnceLock<Option<Option<usize>>> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("FW_ENC_WEIGHT_ROUNDTRIP") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" => None,
            "row" | "col" | "percol" | "perrow" => Some(None),
            other => other.parse::<usize>().ok().filter(|&n| n > 0).map(Some),
        },
        Err(_) => None,
    })
}

/// Feasibility harness (default OFF): `FW_ENC_ACT_ROUNDTRIP` roundtrips every f32 encoder GEMM's
/// ACTIVATION input through the int8 path's u8 quant (symmetric `amax/127`) before the f32 matmul,
/// isolating the ACTIVATION-quant effect on the transcript (does block-wise activation granularity
/// recover the int8 encoder's proper-noun errors, or is it the u8 8-bit precision itself?).
/// `Some(None)` = `row` (per-row scale = current int8), `Some(Some(n))` = n-channel block, `None` = off.
pub(crate) fn enc_act_roundtrip() -> Option<Option<usize>> {
    static V: OnceLock<Option<Option<usize>>> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("FW_ENC_ACT_ROUNDTRIP") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" => None,
            "row" | "col" | "percol" | "perrow" => Some(None),
            other => other.parse::<usize>().ok().filter(|&n| n > 0).map(Some),
        },
        Err(_) => None,
    })
}

/// Error-feedback WEIGHT quantization for the int8 encoder — now the DEFAULT within the (gated,
/// default-off) int8 path, kill-switch `FW_ENC_EF_QUANT=0`. Switches `nn::quantize_mat_to_i7` from
/// independent round-to-nearest to ERROR-FEEDBACK (error-diffusion / sigma-delta) rounding along the
/// contraction dim — each weight's rounding residual is carried into the next element, so the
/// per-output-column DOT `Σ q_i·a_i` has less accumulated quantization bias. Only affects the
/// load-time i7 weight table; the maddubs kernel (i7 format, per-col scale, colsum) is unchanged, so
/// this is ZERO e2e speed cost (the ~1.5× int8 encoder speedup is intact). MEASURED strictly ≥ plain
/// int8 on 4 clips: jfk/jfk_x3 BYTE-IDENTICAL to f32 golden, track01 44→41 diffs (+recovers
/// "Frank at"→"FrankenSearch"), sjobs_16k (13-min) 179→125 = 30% fewer errors (see
/// docs/NEGATIVE_EVIDENCE.md). Default-ON-within-int8 because it is validated strictly better; the
/// f32 default path (enc_int8 off) is UNAFFECTED. `FW_ENC_EF_QUANT=0` restores plain round-to-nearest.
pub(crate) fn enc_ef_quant() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FW_ENC_EF_QUANT") {
        // Kill-switch: explicit 0/off/false/no restores plain round-to-nearest int8.
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
        Err(_) => true, // default: EF on (validated strictly ≥ plain int8, zero speed cost)
    })
}

/// Whether to run the decoder **attention** input projections (fused self `qkv`
/// and `cross_attn_q`) through the int8/Q8 GEMV on the per-token decode path
/// (`tq == 1`). The output projections (`self_out`, `cross_out`) stay f16.
///
/// Same DRAM-resident-bandwidth rationale as [`int8_mlp_enabled`]: in real decode
/// the 4-layer weight set ≫ L3, so these projection weights are streamed from DRAM
/// each token and int8 halves the bytes. Safety mirrors the fc1-only MLP finding —
/// the input projections feed attention SCORES → softmax (error-robust, like
/// `mlp_0`→GELU), whereas the output projections write the residual directly (the
/// `mlp_2` failure mode) and are excluded. The fused `qkv` also carries V (which
/// reaches the attention output), but softmax-weighted averaging bounds that error;
/// the byte-exact-vs-f16 golden gate is what validates the default flip. Disable
/// with `FRANKEN_WHISPER_INT8_ATTN=0`. Prefill (`tq > 1`) keeps the f16 path.
pub(crate) fn int8_attn_enabled() -> bool {
    const DEFAULT_ON: bool = true;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FRANKEN_WHISPER_INT8_ATTN") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => DEFAULT_ON,
    })
}

/// Route the per-window cross-K/V PROJECTIONS (encoder_out @ Wk/Wv, tq=1500)
/// through dequant-once f32 tiled sgemm instead of the f16 batched GEMV
/// ([`gemv_f16_batch`]). MEASURED 2.25× faster on the turbo cross shape
/// (233.96 → 103.95 ms for the 8 GEMMs, `cross_f16path_probe`) — the same reason
/// the ENCODER dequants-once to f32. NOT bit-exact (different accumulation order,
/// max|Δ| ~6.9e-6), so it is gated and was proven transcript-neutral before
/// defaulting on: jfk+tiny.en (the `ln.json` byte-exact gate asset) AND jfk×6
/// large-v3-turbo both produce a BYTE-IDENTICAL transcript gate-ON vs gate-OFF
/// (the 6.9e-6 divergence is fully absorbed). `=0` restores the f16 GEMV path.
pub(crate) fn cross_proj_f32_enabled() -> bool {
    const DEFAULT_ON: bool = true;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FRANKEN_WHISPER_CROSS_PROJ_F32") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => true,
            "0" | "false" | "off" | "no" => false,
            _ => DEFAULT_ON,
        },
        Err(_) => DEFAULT_ON,
    })
}

/// Route the prefill / multi-token (`tq > 1`) per-row-int8 projections through
/// the int8 BATCHED GEMV ([`nn::gemv_i8_batch`]) instead of the f16 batched GEMV
/// ([`nn::gemv_f16_batch`]). Reads HALF the weight bytes of the f16 path and is
/// BIT-IDENTICAL to running the prompt batch as `tq` separate per-token
/// [`nn::gemv_i8`] calls (same per-row activation quant + per-row weight scale).
/// Applies only to linears whose `tq == 1` path is already `gemv_i8` (qkv /
/// cross_q / self_out / cross_out, and mlp_0 when int4 is off) — i.e. those with
/// a `w_i8` copy and neither a block nor int4 copy — so prefill uses the SAME
/// quantization those linears already use per token. It also raises the
/// draft-decoding amortization ceiling (`examples/draft_amortization_probe.rs`).
/// Changes prefill numerics f16→int8, so gated + transcript-checked before any
/// default flip. Proven transcript BYTE-IDENTICAL gate-on vs gate-off (turbo
/// jfk×6, timestamp mode) AND bit-identical to per-token `gemv_i8` (0/15360
/// entries differ, `examples/gemv_i8_batch_probe.rs`), so defaulted ON. MEASURED
/// 3–12% faster on the cold-weight `tq>1` path (`examples/draft_amortization_probe.rs`,
/// best-of-60: K=2 +12%, K=4 +2.9%, K=8 +5.0%). `FRANKEN_WHISPER_INT8_BATCH=0` restores f16.
pub(crate) fn i8_batch_enabled() -> bool {
    const DEFAULT_ON: bool = true;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FRANKEN_WHISPER_INT8_BATCH") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => true,
            "0" | "false" | "off" | "no" => false,
            _ => DEFAULT_ON,
        },
        Err(_) => DEFAULT_ON,
    })
}

/// DEAD PROBE (default off) — kept as a gated scaffold; do NOT re-attempt. int4
/// (block-wise, 4-bit weight × f32 activation) for `mlp_0`/fc1. fc1 feeds GELU,
/// whose saturation absorbs int8 weight error to byte-exactness (fc1-only int8,
/// default-on); 4-bit was the natural next byte-cut. Measured DEAD on BOTH axes:
///
/// 1. **NOT byte-exact on realistic audio.** `8ca4378` reported "byte-exact (GELU
///    absorbs 4-bit)" — but that was jfk single-window ONLY. Re-measured 2026-07-13
///    on track01 (124 s / 5-window real speech, tiny.en, no_ts): the transcript
///    DRIFTS materially vs int4-off (both deterministic; A/A null-control clean) —
///    e.g. "ranking this stuff" → "ranking and stuff like the video ranker". The
///    4-bit error escapes GELU absorption on ambiguous speech and compounds across
///    windows via the carried prompt (jfk-identical ≠ corpus-neutral).
/// 2. **Perf REGRESSION, not just the `60eb294` microbench wash.** Re-measured e2e
///    on that same decode-dominated clip: `decode_loop` +6% SLOWER int4-on vs off
///    (AVX2 nibble-unpack cost > the halved-bandwidth benefit — decode is dispatch/
///    latency-bound, not bandwidth-bound). See NEGATIVE_EVIDENCE 2026-07-13.
///
/// Stays default-off permanently. `FRANKEN_WHISPER_INT4_MLP0=1` to reproduce.
pub(crate) fn int4_mlp0_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("FRANKEN_WHISPER_INT4_MLP0")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "on" | "yes"
        )
    })
}

/// Whether to run `mlp_2` (fc2, the MLP down-projection) through the MIXED
/// BLOCK-WISE int8-weight × f32-activation GEMV ([`nn::gemv_i8w_f32a_blocked`]) on
/// the per-token decode path. fc2's weight is the bandwidth-bound operand (13 MB
/// f16 → 6.5 MB int8 per token), so quantizing ONLY the weight captures that win;
/// the activation stays f32. A per-ROW int8 weight scale was too coarse and broke
/// turbo (the trailing artifact, like full-int8 `mlp_2` at 6c4b53d), but per-BLOCK
/// scales (32-elt, whisper.cpp-Q8_0-class) are transcript BYTE-EXACT vs f16 on both
/// tiny.en and large-v3-turbo — hence **ON by default**. ~1.25× on the MLP-GEMV
/// span (~7% e2e decode). Disable with `FRANKEN_WHISPER_INT8_MLP_FC2=0`.
pub(crate) fn int8_mlp_fc2_enabled() -> bool {
    const DEFAULT_ON: bool = true;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FRANKEN_WHISPER_INT8_MLP_FC2") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => DEFAULT_ON,
    })
}

/// Whether to int8-quantize the attention **output** projections (`self_out`,
/// `cross_out`) on the per-token decode path. These write DIRECTLY into the
/// residual stream — the `mlp_2` failure mode — so they were expected to break
/// exactness. Empirically they do NOT: transcript is byte-exact vs f16 on both
/// tiny.en and large-v3-turbo (jfk), INCLUDING the exact turbo clip where the
/// both-quant MLP produced a trailing artifact. The difference is magnitude — the
/// attention output is a softmax-weighted average of value vectors (bounded, 1280-d),
/// so its per-token int8 rounding is far smaller than `mlp_2`'s 5120-d GELU-hidden
/// input and stays under the argmax margin. Hence **ON by default**; ~1.15× on the
/// two output-proj spans (~2.3% e2e decode). Disable with
/// `FRANKEN_WHISPER_INT8_ATTN_OUT=0`. Prefill (`tq > 1`) keeps the f16 path.
pub(crate) fn int8_attn_out_enabled() -> bool {
    const DEFAULT_ON: bool = true;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FRANKEN_WHISPER_INT8_ATTN_OUT") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => DEFAULT_ON,
    })
}

/// Emit one measurement-only span line (see [`perf_spans_enabled`]).
pub(crate) fn perf_span(span: &str, ms: f64, extra: &str) {
    // wasm32 (bd-m2jm) + iOS (bd-n6wl): spans double as the engine's progress
    // heartbeat — the host registers a hook (`plat::set_span_hook`) and the
    // page/app derives its window-counted progress bar and remaining-time
    // estimate from `encoder_window` events. Desktop builds compile this away
    // entirely.
    #[cfg(any(target_arch = "wasm32", target_os = "ios"))]
    crate::native_engine::plat::emit_span(span, ms);
    if perf_spans_enabled() {
        static T0: std::sync::OnceLock<crate::native_engine::plat::Instant> =
            std::sync::OnceLock::new();
        let at_ms = T0
            .get_or_init(crate::native_engine::plat::Instant::now)
            .elapsed()
            .as_secs_f64()
            * 1e3;
        let comma = if extra.is_empty() { "" } else { "," };
        eprintln!(
            "{{\"event\":\"perf.profile.span_summary\",\"span\":\"{span}\",\"cumulative_ms\":{ms:.2},\"at_ms\":{at_ms:.0}{comma}{extra}}}"
        );
    }
}

/// Locate a test/dev model file by short name (e.g. `"tiny.en"`), checking the
/// shared [`model_search_dirs`] in precedence order. Returns `None` when absent
/// so gated tests can skip rather than fail (see bead bd-4slu).
///
/// This is the historical signature relied on by sibling tests; it now shares
/// the exact search-dir list used by [`resolve_model`].
#[must_use]
pub fn find_model_file(short_name: &str) -> Option<PathBuf> {
    if short_name.eq_ignore_ascii_case("large-v3-turbo") {
        // Availability is intentionally a header-only probe. Authentication
        // remains mandatory in `resolve_model` immediately before execution;
        // hashing 1.6 GB here made Auto routing hash the same package once per
        // native backend family before the authenticated execution lookup. The
        // canonical default must not fall through to an arbitrary same-named
        // file in a legacy/test search directory when the release package is
        // absent or malformed.
        let directory = crate::model_distribution::whisper_cache_dir().ok()?;
        let candidate = directory.join(crate::model_distribution::WHISPER_WEIGHTS_FILENAME);
        return (candidate.is_file() && header_ftype_ok(&candidate))
            .then(|| candidate.canonicalize().ok())
            .flatten();
    }
    let file_name = model_file_name(short_name);
    model_search_dirs()
        .into_iter()
        .map(|dir| dir.join(&file_name))
        .find(|path| path.is_file() && header_ftype_ok(path))
}

// ─────────────────────────────────────────────────────────────────────────
// Model resolution
// ─────────────────────────────────────────────────────────────────────────

/// A model selected for inference, preserving whether its bytes crossed the
/// compiled package-authentication boundary.
#[derive(Debug, Clone)]
pub enum ResolvedWhisperModel {
    /// User-selected path or short name. These bytes are intentionally outside
    /// the release-package trust root and occupy a distinct cache generation.
    Path(PathBuf),
    /// Release package plus its open descriptor. Unless its SHA-256 has been
    /// checked already, the load checks it.
    Release(crate::model_distribution::CachedWhisperPackage),
}

impl ResolvedWhisperModel {
    /// Display/provenance path associated with this source.
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            Self::Path(path) => path,
            Self::Release(package) => &package.weights_path,
        }
    }

    /// Load this exact source through the native model cache.
    pub fn load(&self) -> FwResult<Arc<NativeWhisperModel>> {
        match self {
            Self::Path(path) => NativeWhisperModel::load(path),
            Self::Release(package) => NativeWhisperModel::load_authenticated(package),
        }
    }

    /// Load this exact source while polling the caller's cancellation fence
    /// between cold-load phases.
    pub fn load_with_checkpoint(
        &self,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Arc<NativeWhisperModel>> {
        match self {
            Self::Path(path) => NativeWhisperModel::load_with_checkpoint(path, checkpoint),
            Self::Release(package) => {
                NativeWhisperModel::load_authenticated_with_checkpoint(package, checkpoint)
            }
        }
    }

    /// [`Self::load_with_checkpoint`] for a caller who can start on the audio
    /// before a release package has passed its check. The model gives no text
    /// and no version tag until then, and [`FwError::MissingArtifact`] if the
    /// check fails.
    pub(crate) fn load_ahead_of_check(
        &self,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Arc<NativeWhisperModel>> {
        match self {
            Self::Path(path) => NativeWhisperModel::load_with_checkpoint(path, checkpoint),
            Self::Release(package) => {
                NativeWhisperModel::load_authenticated_inner(package, checkpoint)
            }
        }
    }
}

/// Whether `spec` is a bare sentinel for the authenticated release package.
/// Path-bearing spellings are deliberately excluded even when their basename
/// is `default` or `large-v3-turbo`.
#[must_use]
pub(crate) fn is_release_package_spec(spec: &str) -> bool {
    let spec = spec.trim();
    spec.is_empty()
        || spec.eq_ignore_ascii_case("default")
        || spec.eq_ignore_ascii_case("large-v3-turbo")
}

/// Resolve a user-supplied model `spec` to a concrete, canonicalized path to a
/// ggml `.bin` file.
///
/// Three forms are accepted:
/// 1. **A release-package sentinel** (`default`, `large-v3-turbo`, or blank) —
///    resolved only through the authenticated package installed by `fw pull`.
/// 2. **A filesystem path** (absolute or relative) that already exists — it is
///    canonicalized and returned verbatim. This lets callers point at any
///    `.bin` anywhere on disk.
/// 3. **A short model name** such as `"tiny.en"` or `"base"` — searched as
///    `ggml-{name}.bin` across [`model_search_dirs`] in precedence order. The
///    canonical `"large-v3-turbo"` name and an unspecified/default request are
///    reserved for the authenticated release package installed by `fw pull`.
///
/// # No network access during inference
///
/// This resolver never downloads anything. Model provisioning is performed by
/// the separate, explicit `fw pull` command (normally invoked by the installer),
/// so transcription remains offline and a missing model is a hard, actionable
/// error rather than a silent network operation.
///
/// # Errors
///
/// Returns [`FwError::InvalidRequest`] when the spec resolves to nothing. The
/// message is written for end users: it lists the expected filename and every
/// directory that was searched, so the fix (drop the file in one of them, or
/// set `$FRANKEN_WHISPER_MODEL_DIR`) is obvious. A canonicalization failure on
/// an existing path surfaces as [`FwError::Io`].
pub fn resolve_model(spec: &str) -> FwResult<PathBuf> {
    match resolve_model_source_with_cancel(spec, &|| false)? {
        ResolvedWhisperModel::Path(path) => Ok(path),
        ResolvedWhisperModel::Release(package) => {
            package.weights_path.canonicalize().map_err(Into::into)
        }
    }
}

/// Resolve a model for execution without discarding an authenticated package's
/// verified descriptor. Hashing package bytes polls `is_cancelled`; custom
/// paths retain the historical canonical path behavior.
pub fn resolve_model_source_with_cancel(
    spec: &str,
    is_cancelled: &(dyn Fn() -> bool + Sync),
) -> FwResult<ResolvedWhisperModel> {
    let source = open_model_source(spec)?;
    if let ResolvedWhisperModel::Release(package) = &source {
        package.authenticate(compute_width(), is_cancelled)?;
    }
    Ok(source)
}

/// As [`resolve_model_source_with_cancel`], but a release package is only
/// opened. A caller that loads the model next leaves the SHA-256 to the load,
/// which computes it while it builds the weights.
pub(crate) fn open_model_source(spec: &str) -> FwResult<ResolvedWhisperModel> {
    // Tolerate blank/whitespace specs — a common "dumb error" is `--model ""`
    // from an empty shell variable. Treat those as "no model specified" rather
    // than trying to open a file literally named "" (which fails obscurely).
    let spec = spec.trim();

    // Bare release names are trust-boundary sentinels, never CWD-relative
    // paths. A custom file with the same basename remains selectable through
    // an explicit path spelling such as `./default` or `/models/default`.
    if is_release_package_spec(spec) {
        // A batch residency authenticates the package once (see
        // [`ModelResidency`]); single runs always hash.
        if let Some(package) = resident_release_package() {
            return Ok(ResolvedWhisperModel::Release(package));
        }
        let package = crate::model_distribution::open_cached_whisper()?;
        remember_release_package(&package);
        return Ok(ResolvedWhisperModel::Release(package));
    }

    // Form 2: an existing explicit path wins over short-name lookup.
    if !spec.is_empty() {
        let as_path = Path::new(spec);
        if as_path.is_file() {
            if header_ftype_ok(as_path) {
                return Ok(ResolvedWhisperModel::Path(as_path.canonicalize()?));
            }
            return Err(FwError::InvalidRequest(format!(
                "Whisper model `{spec}` does not have a supported ggml header"
            )));
        }
    }

    let dirs = model_search_dirs();

    // Form 3: explicit short-name lookup across the shared search dirs.
    resolve_model_in_dirs(spec, &dirs).map(ResolvedWhisperModel::Path)
}

/// Resolve a short-name `spec` against an explicit, ordered list of search
/// `dirs` (first match wins). Factored out of [`resolve_model`] so the
/// precedence logic is unit-testable without mutating process environment
/// variables (which is `unsafe` and crate-forbidden under edition 2024).
fn resolve_model_in_dirs(spec: &str, dirs: &[PathBuf]) -> FwResult<PathBuf> {
    let file_name = model_file_name(spec);
    for dir in dirs {
        let candidate = dir.join(&file_name);
        if candidate.is_file() && header_ftype_ok(&candidate) {
            return Ok(candidate.canonicalize()?);
        }
    }
    Err(FwError::InvalidRequest(model_resolution_error(
        spec, &file_name, dirs,
    )))
}

/// Build the actionable "model not found" message for [`resolve_model`].
#[must_use]
fn model_resolution_error(spec: &str, file_name: &str, dirs: &[PathBuf]) -> String {
    use std::fmt::Write as _;
    let mut msg = format!(
        "no whisper model found for `{spec}`: it is neither an existing file path \
         nor a short name resolvable to `{file_name}`.\n\
         Searched directories (in order):"
    );
    if dirs.is_empty() {
        msg.push_str(
            "\n  (none — set $FRANKEN_WHISPER_MODEL_DIR or $HOME to enable short-name lookup)",
        );
    } else {
        for dir in dirs {
            let _ = write!(msg, "\n  - {}", dir.join(file_name).display());
        }
    }
    // Only the two pinned fast models can be installed under the name asked
    // for; for any other name the way out is the default model.
    let install = match spec {
        "tiny" => "`fw pull tiny`",
        "tiny.en" => "`fw pull tiny-en`",
        _ => "`fw pull whisper` and use the default model",
    };
    let _ = write!(
        msg,
        "\nFix: place the model file in one of the above directories, set \
         $FRANKEN_WHISPER_MODEL_DIR to its directory, pass an explicit path, or run \
         {install}. Transcription itself never accesses the network."
    );
    msg
}

/// The explicitly configured default native model spec, or `None` when the
/// operator has not chosen one.
///
/// Reads `$FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL` if set and non-empty. When
/// unset this returns `None`. Call [`configured_or_release_model_spec`] when
/// execution should select the authenticated release package by default.
#[must_use]
pub fn default_model_spec() -> Option<String> {
    match std::env::var("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL") {
        Ok(s) if !s.is_empty() => Some(s),
        _ => None,
    }
}

/// Select the native Whisper model spec used when a request did not provide
/// one. An explicit `$FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL` wins; otherwise the
/// `default` sentinel is preserved so the execution resolver can retain the
/// authenticated package descriptor instead of collapsing it to a path.
#[must_use]
pub fn configured_or_release_model_spec() -> String {
    if let Some(spec) = default_model_spec() {
        return spec;
    }
    "default".to_owned()
}

// ─────────────────────────────────────────────────────────────────────────
// Real availability (header sniff, no tensor load)
// ─────────────────────────────────────────────────────────────────────────

/// Number of leading bytes that fully cover the ggml magic plus the eleven
/// `i32` hparams: `4 + 11 * 4 = 48`.
const HEADER_SNIFF_LEN: usize = 48;

/// ggml file magic (`"ggml"` as a little-endian `u32`), duplicated here from
/// the parser so availability sniffing needs no access to private parser
/// internals.
const GGML_MAGIC: u32 = 0x6767_6d6c;

/// Honestly report whether a native model is usable for `spec` **without
/// loading any tensors**.
///
/// This locates the explicit path or short-name candidate (no network) and
/// reads only the first [`HEADER_SNIFF_LEN`] bytes, checking the magic and that
/// `hparams.ftype` is a supported dense or quantized type, matching the parser.
/// This does not validate the tensor directory or payloads. The execution resolver
/// separately authenticates the pinned release package before loading it. This
/// function returns `false`—never panics or errors—for a miss, I/O failure, or
/// unsupported header.
///
/// This is the function the backend rollout machinery (bead bd-jryr) calls to
/// replace the previously dishonest `always true` availability constant: with
/// no resolvable, well-formed model the native engine reports itself
/// unavailable, so the router stays bridge-only instead of advertising a fake
/// recovery path.
#[must_use]
pub fn native_model_available(spec: &str) -> bool {
    model_probe_path(spec).is_some()
}

/// Resolve only enough of a model specification for route and capability
/// discovery.
///
/// This helper validates the 48-byte GGML header but deliberately does
/// not authenticate the complete release artifact. The execution resolver
/// remains responsible for the compiled size and SHA-256 check immediately
/// before loading tensors. Keeping those authority levels separate prevents a
/// health or routing probe from hashing the 1.62 GB default package repeatedly.
#[must_use]
pub(crate) fn model_probe_path(spec: &str) -> Option<PathBuf> {
    let spec = spec.trim();
    if is_release_package_spec(spec) {
        return find_model_file("large-v3-turbo");
    }
    let explicit_path = Path::new(spec);
    if explicit_path.is_file() {
        return header_ftype_ok(explicit_path)
            .then(|| explicit_path.canonicalize().ok())
            .flatten();
    }
    find_model_file(spec)
}

/// Cheap availability check for the exact default model selection policy.
///
/// An explicit configured model wins. With no override, only the header of the
/// pinned release-package path is inspected; arbitrary legacy search entries
/// cannot make the default route appear available.
#[must_use]
pub(crate) fn configured_or_release_model_available() -> bool {
    let spec = default_model_spec().unwrap_or_else(|| "large-v3-turbo".to_owned());
    native_model_available(&spec)
}

/// Read the first 48 bytes of `path` and validate magic + ftype. Any failure
/// (short read, bad magic, unsupported ftype) yields `false`.
#[must_use]
fn header_ftype_ok(path: &Path) -> bool {
    use std::io::Read as _;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; HEADER_SNIFF_LEN];
    if file.read_exact(&mut buf).is_err() {
        return false;
    }
    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if magic != GGML_MAGIC {
        return false;
    }
    // ftype is the 11th i32 after the magic: bytes [44..48).
    let ftype = i32::from_le_bytes([buf[44], buf[45], buf[46], buf[47]]);
    ggml::supports_model_ftype(ftype)
}

// ─────────────────────────────────────────────────────────────────────────
// Threading
// ─────────────────────────────────────────────────────────────────────────

/// The default inference thread count: the host's available parallelism on
/// hosts with at most 32 logical CPUs; above that, the host's PHYSICAL core
/// count, never below 32 (see the high-core NOTE below). It never exceeds the
/// host's available parallelism.
///
/// History: the cap was 16, then 32. 16 MEASURED as far too low for the large-v3-turbo
/// encoder (the dominant ~82% cost, big `[1500,1280]×[1280,K]` sgemms). Fresh
/// sweep on a 64-core box (`examples/encoder_scale_probe.rs`, min-of-N):
/// encoder::forward best 4100 ms/win @16 → **3022 ms/win @32 (1.34×)**, then
/// regresses (48 → 3304, 64 → 3991 ms; cross-CCD sync — same wall whisper.cpp
/// `-t64` hits). matmul thread-count does not change per-element k-accumulation
/// order, so this is BYTE-EXACT: turbo transcript IDENTICAL @16 vs @32 (jfk×3
/// and jfk×6, `e2e_probe`), e2e **~1.23–1.28×** (jfk×6 14.56 s → 11.3–12.3 s).
/// 32 is the perf optimum AND still leaves half a 64-core host free (48/64
/// regress anyway), preserving the "don't fully monopolize" intent. Falls back
/// to `1` when parallelism cannot be queried. This is only the fallback width:
/// [`effective_compute_threads`] prefers `BackendParams.threads` (`--threads`),
/// then `RAYON_NUM_THREADS`, and [`with_compute_threads`] sizes the run's pool
/// to the result.
///
/// NOTE (Threadripper / high-core hosts): the `min(32)` above was the ENCODER
/// optimum (encoder_scale_probe, sequential). But the e2e is decoder-dominated
/// (~87%) and, with **window pipelining** on by default (no_timestamps — the
/// prefetch encoder of window N+1 runs CONCURRENTLY with the decode of window N
/// on this shared pool), 32 threads makes the compute-bound encoder and the
/// bandwidth-bound decoder contend and serialize. Sizing the pool to the host's
/// PHYSICAL core count lets both phases overlap — measured consistently ~15–23%
/// faster e2e on a 64-core Threadripper 5995WX (large-v3-turbo), and the
/// concurrent_pipeline_probe confirms ~54% reclaim of the smaller phase. SMT
/// siblings only add bandwidth/scheduling contention on this memory-bound work,
/// so we count physical cores, not logical. Hosts ≤32 logical are unchanged;
/// `RAYON_NUM_THREADS` / `BackendParams.threads` still choose the width, bounded
/// by the CPUs available to this process.
#[must_use]
pub fn default_threads() -> usize {
    default_threads_for(host_parallelism(), physical_cores)
}

/// [`default_threads`] as a function of the host's shape: `host` logical CPUs
/// and its physical core count (`None` when undetectable), queried only when
/// the host has more than 32 logical CPUs.
fn default_threads_for(host: usize, physical_cores: impl FnOnce() -> Option<usize>) -> usize {
    let host = host.max(1);
    if host <= 32 {
        return host;
    }
    physical_cores().unwrap_or(host).max(32).min(host)
}

/// Physical core count (SMT-aware), or `None` if it can't be determined.
///
/// On Linux, `cpu0`'s `thread_siblings_list` gives threads-per-core directly, so
/// `physical = logical / threads_per_core`. On other targets (and if the sysfs
/// read fails) returns `None`; the caller then uses logical parallelism, which is
/// correct on a non-SMT host. Queried once via [`host_parallelism`]'s cache path.
fn physical_cores() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let sibs =
            std::fs::read_to_string("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list")
                .ok()?;
        let tpc = sibs
            .trim()
            .split([',', '-'])
            .filter(|s| !s.is_empty())
            .count();
        if tpc >= 1 {
            return Some((host_parallelism() / tpc).max(1));
        }
    }
    None
}

/// Host parallelism, queried ONCE and cached for the process.
///
/// `std::thread::available_parallelism()` is NOT cached by std and, on Linux,
/// walks the cgroup CPU-quota hierarchy on every call — `/proc/self/cgroup` plus
/// a `cpu.max` open+read at each level (~8 file opens) on top of a
/// `sched_getaffinity` syscall. That cost was paid per worker-count decision in
/// the per-tensor load path (`ggml`) and per mel/decode setup; the value is a
/// process constant, so caching it is behavior-identical (worker counts, and
/// thus every band split, are unchanged) and removes the repeated cgroup I/O.
pub(crate) fn host_parallelism() -> usize {
    use std::sync::OnceLock;
    static P: OnceLock<usize> = OnceLock::new();
    *P.get_or_init(|| {
        crate::native_engine::plat::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    })
}

/// The CPUs this process may run on: std's `available_parallelism`, which
/// honors the scheduler affinity mask and, on Linux, the cgroup `cpu.max`
/// quota (queried once, see [`host_parallelism`]).
#[must_use]
pub fn usable_cpus() -> usize {
    host_parallelism()
}

/// A requested compute width larger than the CPUs this process may use
/// (bd-threads-unclamped-pools-never-retired-7kuk).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeThreadsClamp {
    /// The width asked for (`--threads`, `BackendParams.threads`).
    pub requested: usize,
    /// The width used: [`usable_cpus`].
    pub effective: usize,
}

impl ComputeThreadsClamp {
    /// `Some` when `requested` exceeds `usable` CPUs.
    #[must_use]
    pub fn for_request(requested: usize, usable: usize) -> Option<Self> {
        (requested > usable).then_some(Self {
            requested,
            effective: usable.max(1),
        })
    }

    /// One-line human/robot warning text.
    #[must_use]
    pub fn warning(&self) -> String {
        format!(
            "--threads {} exceeds the {} CPUs this process may use; computing on {} threads",
            self.requested, self.effective, self.effective
        )
    }
}

/// The compute-thread count for a run: the caller's request (`--threads`,
/// `BackendParams.threads`, `DecodeParams.n_threads`) when it is at least 1,
/// clamped to [`usable_cpus`] (a pool wider than the CPUs the process may run
/// on only oversubscribes them and reserves a worker stack per thread);
/// otherwise `RAYON_NUM_THREADS` when it parses to at least 1 (the
/// long-standing environment override of the engine's pool);
/// otherwise [`default_threads`]. Every source is bounded to the CPUs this
/// process may use, including the environment override.
#[must_use]
pub fn effective_compute_threads(requested: Option<usize>) -> usize {
    resolve_compute_threads(
        requested,
        std::env::var("RAYON_NUM_THREADS").ok().as_deref(),
        usable_cpus(),
        default_threads,
    )
}

fn resolve_compute_threads(
    requested: Option<usize>,
    environment: Option<&str>,
    usable: usize,
    default: impl FnOnce() -> usize,
) -> usize {
    let width = requested
        .filter(|&n| n >= 1)
        .or_else(|| {
            environment
                .and_then(|value| value.trim().parse::<usize>().ok())
                .filter(|&n| n >= 1)
        })
        .unwrap_or_else(default);
    bounded_compute_threads(width, usable)
}

fn bounded_compute_threads(requested: usize, usable: usize) -> usize {
    requested.max(1).min(usable.max(1))
}

/// The threads native work started here gets: the enclosing run's, or the
/// default outside a run.
pub(crate) fn compute_width() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    if COMPUTE_POOL_ID.with(std::cell::Cell::get) != 0 {
        return rayon::current_num_threads();
    }
    effective_compute_threads(None)
}

/// Device permission for one native compute run. `Auto` preserves the
/// existing platform and environment gates; `CpuOnly` declines every GPU
/// route before probing a device or uploading weights for that run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ComputeDevicePolicy {
    /// Permit the engine's existing automatic CPU/GPU dispatch.
    #[default]
    Auto,
    /// Execute this run and its nested native work on the CPU.
    CpuOnly,
}

impl ComputeDevicePolicy {
    /// Map the CLI/library `no_gpu` flag without changing process state.
    #[must_use]
    pub const fn from_no_gpu(no_gpu: bool) -> Self {
        if no_gpu { Self::CpuOnly } else { Self::Auto }
    }

    /// Whether this permission allows a GPU route to be considered.
    #[must_use]
    pub const fn allows_gpu(self) -> bool {
        matches!(self, Self::Auto)
    }

    /// A nested run cannot relax its enclosing run's CPU-only permission.
    const fn inherit(self, enclosing: Self) -> Self {
        if self.allows_gpu() && enclosing.allows_gpu() {
            Self::Auto
        } else {
            Self::CpuOnly
        }
    }
}

thread_local! {
    /// Immutable for the lifetime of each native pool worker. A policy never
    /// changes under work stealing or between simultaneous requests.
    static COMPUTE_DEVICE_POLICY: std::cell::Cell<ComputeDevicePolicy> =
        const { std::cell::Cell::new(ComputeDevicePolicy::Auto) };
}

/// Device permission of the current native run. Threads outside a run retain
/// automatic dispatch; worker threads inherit the pool's immutable policy.
#[must_use]
pub fn current_compute_device_policy() -> ComputeDevicePolicy {
    COMPUTE_DEVICE_POLICY.with(std::cell::Cell::get)
}

/// Apply the request permission before any device discovery or initialization.
/// The probe may cache platform capability, but the permission is never cached.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn gpu_available_for_run(probe: impl FnOnce() -> bool) -> bool {
    current_compute_device_policy().allows_gpu() && probe()
}

/// Worker stack size for the compute pools fw builds. A run's stage body
/// (decode loop, model load) executes on a pool worker, and a waiting worker
/// runs stolen jobs on top of its own frames, so workers get more than the
/// 2 MiB the release stage threads ran this code on: 8 MiB in release, the
/// stage threads' 64 MiB in debug builds (see
/// `orchestrator::stage_thread_stack_bytes`). The reservation is virtual and
/// committed lazily.
#[cfg(not(target_arch = "wasm32"))]
const COMPUTE_WORKER_STACK_BYTES: usize = if cfg!(debug_assertions) {
    64 * 1024 * 1024
} else {
    8 * 1024 * 1024
};

/// Most distinct compute-pool widths kept alive
/// (bd-threads-unclamped-pools-never-retired-7kuk). An idle pool waits for
/// the next run of its width, so a batch of inputs (or any repeated call)
/// reuses the same workers instead of recreating them; but a long-lived
/// process serving runs of many widths (an embedding server, varied
/// `BackendParams.threads`) used to keep one pool per width, and per
/// concurrently live run of it, for its lifetime. When a run needs a width no
/// live pool has and this many widths are live, the least recently used width
/// whose pools are all idle is retired (its pools dropped, so their workers
/// exit). Releases also enforce this limit so a burst of concurrent widths
/// shrinks without needing another request. A leased pool is never retired:
/// runs in flight can still hold more widths than this until they end.
#[cfg(not(target_arch = "wasm32"))]
const MAX_LIVE_COMPUTE_POOL_WIDTHS: usize = 4;

/// At most one idle pool per width, and this many idle pools in total, are
/// retained after a run. Concurrent runs of one width still get distinct
/// workers, but a completed burst must not retain every peak-concurrency pool.
/// The global limit also applies when an idle pool's width has other leases.
/// Different device permissions do not multiply either idle limit.
#[cfg(not(target_arch = "wasm32"))]
const MAX_IDLE_COMPUTE_POOLS: usize = 4;

/// The compute pools fw has built and not retired.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct ComputePoolCache {
    /// Every live pool, leased or idle, by id: width, immutable device policy,
    /// and the pool. Idle reuse must match both width and policy.
    pools: HashMap<usize, (usize, ComputeDevicePolicy, Arc<rayon::ThreadPool>)>,
    /// Ids of the pools no run currently holds, by width.
    idle: HashMap<usize, Vec<usize>>,
    /// Each live width's last lease or release, in cache ticks.
    last_used: HashMap<usize, u64>,
    /// Pools retired so far, by width.
    retired: HashMap<usize, u64>,
    tick: u64,
    last_id: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl ComputePoolCache {
    /// Hold an idle pool of `width` workers, or build one with
    /// `build(id, width, policy)` after retiring least-recently-used fully idle
    /// widths so that at most [`MAX_LIVE_COMPUTE_POOL_WIDTHS`] stay live.
    fn lease(
        &mut self,
        width: usize,
        policy: ComputeDevicePolicy,
        build: impl FnOnce(usize, usize, ComputeDevicePolicy) -> FwResult<rayon::ThreadPool>,
    ) -> FwResult<(usize, Arc<rayon::ThreadPool>)> {
        self.tick += 1;
        let idle = self
            .idle
            .get(&width)
            .and_then(|ids| ids.iter().rposition(|id| self.pools[id].1 == policy));
        if let Some(index) = idle {
            let id = self
                .idle
                .get_mut(&width)
                .expect("idle width")
                .swap_remove(index);
            if self.idle.get(&width).is_some_and(Vec::is_empty) {
                self.idle.remove(&width);
            }
            self.last_used.insert(width, self.tick);
            return Ok((id, Arc::clone(&self.pools[&id].2)));
        }
        if !self.last_used.contains_key(&width) {
            self.retire_idle_widths_beyond(MAX_LIVE_COMPUTE_POOL_WIDTHS - 1);
        }
        let id = self.last_id + 1;
        let pool = Arc::new(build(id, width, policy)?);
        self.last_id = id;
        self.pools.insert(id, (width, policy, Arc::clone(&pool)));
        self.last_used.insert(width, self.tick);
        Ok((id, pool))
    }

    /// Return a leased pool, keeping only its width's most recently released
    /// pool and enforcing both global idle bounds immediately.
    fn release(&mut self, id: usize, width: usize) {
        self.tick += 1;
        if self.pools.contains_key(&id) {
            while self.idle.get(&width).is_some_and(|ids| !ids.is_empty()) {
                self.retire_idle_pool(width);
            }
            self.idle.entry(width).or_default().push(id);
            self.last_used.insert(width, self.tick);
            self.retire_idle_widths_beyond(MAX_LIVE_COMPUTE_POOL_WIDTHS);
            self.retire_idle_pools_beyond(MAX_IDLE_COMPUTE_POOLS);
        }
    }

    /// Drop one idle pool without affecting another lease of the same width.
    fn retire_idle_pool(&mut self, width: usize) {
        let Some(id) = self.idle.get_mut(&width).and_then(Vec::pop) else {
            return;
        };
        if self.idle.get(&width).is_some_and(Vec::is_empty) {
            self.idle.remove(&width);
        }
        self.pools.remove(&id);
        *self.retired.entry(width).or_default() += 1;
        if !self
            .pools
            .values()
            .any(|(live_width, _, _)| *live_width == width)
        {
            self.last_used.remove(&width);
        }
    }

    /// Retire least-recently-used widths whose pools are all idle until at
    /// most `keep` widths are live or no live width is fully idle.
    fn retire_idle_widths_beyond(&mut self, keep: usize) {
        while self.last_used.len() > keep {
            let Some(width) = self
                .last_used
                .iter()
                .filter(|&(&width, _)| self.width_is_fully_idle(width))
                .min_by_key(|&(&width, &tick)| (tick, width))
                .map(|(&width, _)| width)
            else {
                return;
            };
            while self.idle.get(&width).is_some_and(|ids| !ids.is_empty()) {
                self.retire_idle_pool(width);
            }
        }
    }

    /// Retire the least recently used idle pools even if their width also
    /// has an in-flight run; only the idle pool is removed in that case.
    fn retire_idle_pools_beyond(&mut self, keep: usize) {
        while self.idle.values().map(Vec::len).sum::<usize>() > keep {
            let Some(width) = self
                .idle
                .iter()
                .filter(|(_, ids)| !ids.is_empty())
                .min_by_key(|&(&width, _)| (self.last_used[&width], width))
                .map(|(&width, _)| width)
            else {
                return;
            };
            self.retire_idle_pool(width);
        }
    }

    fn width_is_fully_idle(&self, width: usize) -> bool {
        let idle = self.idle.get(&width).map_or(0, Vec::len);
        let live = self.pools.values().filter(|(w, _, _)| *w == width).count();
        idle == live
    }

    fn pool(&self, id: usize) -> Option<Arc<rayon::ThreadPool>> {
        self.pools.get(&id).map(|(_, _, pool)| Arc::clone(pool))
    }
}

/// The process's compute pools (see [`ComputePoolCache`]).
#[cfg(not(target_arch = "wasm32"))]
fn compute_pools() -> std::sync::MutexGuard<'static, ComputePoolCache> {
    static POOLS: OnceLock<Mutex<ComputePoolCache>> = OnceLock::new();
    POOLS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    /// Id of the fw compute pool this thread is a worker of (0 = none).
    static COMPUTE_POOL_ID: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One run's exclusive hold on a compute pool; the pool goes back to the idle
/// list when the run ends (also on unwind).
#[cfg(not(target_arch = "wasm32"))]
struct ComputePoolLease {
    id: usize,
    width: usize,
    pool: Arc<rayon::ThreadPool>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for ComputePoolLease {
    fn drop(&mut self) {
        compute_pools().release(self.id, self.width);
    }
}

/// Build compute pool `id` of `width` workers.
#[cfg(not(target_arch = "wasm32"))]
fn build_compute_pool(
    id: usize,
    width: usize,
    policy: ComputeDevicePolicy,
) -> FwResult<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(width)
        .stack_size(COMPUTE_WORKER_STACK_BYTES)
        .thread_name(|i| format!("fw-compute-{i}"))
        .start_handler(move |_| {
            COMPUTE_POOL_ID.with(|cell| cell.set(id));
            COMPUTE_DEVICE_POLICY.with(|cell| cell.set(policy));
        })
        .build()
        .map_err(|e| FwError::Io(std::io::Error::other(format!("compute pool: {e}"))))
}

/// Take an idle pool of exactly `threads` workers, or build one.
///
/// A pool serves one run at a time. Two concurrent runs never share workers,
/// so a worker can never steal another run's job onto its stack — the engine
/// holds per-forward locks (the encoder's SDPA policy pin) that a different
/// model's run on the same worker could never acquire.
#[cfg(not(target_arch = "wasm32"))]
fn lease_compute_pool(threads: usize, policy: ComputeDevicePolicy) -> FwResult<ComputePoolLease> {
    let (id, pool) = compute_pools().lease(threads, policy, build_compute_pool)?;
    Ok(ComputePoolLease {
        id,
        width: threads,
        pool,
    })
}

/// The fw compute pool the current thread is a worker of, if any — the pool
/// of the run executing here. A helper OS thread of that run (the pipelining
/// encoder) installs its compute into it.
pub(crate) fn current_compute_pool() -> Option<Arc<rayon::ThreadPool>> {
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let id = COMPUTE_POOL_ID.with(std::cell::Cell::get);
        if id == 0 {
            return None;
        }
        compute_pools().pool(id)
    }
}

/// Run `f` with every rayon pool and engine band split it reaches bounded to
/// `threads` workers (bd-threads-flag-unbounded-f4pq).
///
/// `--threads N` used to reach only a discarded encoder hint, while the
/// rayon global pool was sized by [`default_threads`] and every kernel band
/// split spawned fresh OS threads (~1,380 thread creations per short clip at
/// any `--threads`). Now:
///
/// - Called from a worker of an fw compute pool, `f` runs inline: the
///   enclosing pool already is the run's pool (a nested engine call such as
///   the model load inside a backend run, or a parallel range/lane), so its
///   width is not second-guessed.
/// - Otherwise `threads` is bounded to `1..=usable_cpus()` and the run leases
///   a pool of that many workers for its
///   duration (an idle one of that width, or a new one) and executes `f` on
///   it, so every rayon call `f` makes — FrankenTorch's kernels, the pooled
///   [`plat::scope`] band splits, the weight build — lands on those workers.
///   The caller only waits. Sequential runs of one width (each input of a
///   batch, each stage of a run) reuse the same workers; concurrent runs get
///   separate pools and never share workers (see `lease_compute_pool`).
///
/// The rayon global pool is not used by runs at all. Thread count never
/// changes a kernel's band partition or reduction order, so outputs are
/// byte-identical at every width. On wasm32 the host owns the workers and
/// this is `f()`.
///
/// # Errors
/// [`FwError::Io`] when a compute pool cannot be built.
/// [`FwError::Unsupported`] if entering a different pool from a directly
/// invoked encoder forward would lose its active SDPA policy pin.
pub fn with_compute_threads<R, F>(threads: usize, f: F) -> FwResult<R>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    with_compute_policy(threads, ComputeDevicePolicy::Auto, f)
}

/// Run native work with a per-request device permission and bounded workers.
///
/// Every pool worker receives the same immutable policy, including workers
/// reached by nested Rayon kernels and the pipelined encoder. An idle pool is
/// reused only for its policy; concurrent requests cannot change each other's
/// dispatch. CPU-only calls never mutate process environment variables.
///
/// Nested calls inherit the enclosing width and cannot relax CPU-only mode.
/// A stricter nested call uses a separate pool of that width, leaving siblings
/// in the original pool unchanged. Batch callers with mixed device policies
/// schedule those policies separately to keep their total worker budget.
/// Switching pools while this run has an active encoder policy pin fails
/// promptly; same-pool nesting keeps its existing reentrancy behavior.
///
/// # Errors
/// [`FwError::Io`] when a compute pool cannot be built.
/// [`FwError::Unsupported`] if a pool switch could deadlock an active encoder
/// forward's process-wide SDPA policy pin.
pub fn with_compute_policy<R, F>(threads: usize, policy: ComputeDevicePolicy, f: F) -> FwResult<R>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    let enclosing = current_compute_device_policy();
    let policy = policy.inherit(enclosing);
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        struct RestorePolicy(ComputeDevicePolicy);
        impl Drop for RestorePolicy {
            fn drop(&mut self) {
                COMPUTE_DEVICE_POLICY.with(|cell| cell.set(self.0));
            }
        }
        let _restore = RestorePolicy(enclosing);
        COMPUTE_DEVICE_POLICY.with(|cell| cell.set(policy));
        Ok(f())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let nested = COMPUTE_POOL_ID.with(std::cell::Cell::get) != 0;
        if nested && policy == enclosing {
            return Ok(f());
        }
        let threads = if nested {
            rayon::current_num_threads()
        } else {
            bounded_compute_threads(threads, usable_cpus())
        };
        encoder::ensure_compute_pool_switch_safe()?;
        let lease = lease_compute_pool(threads, policy)?;
        Ok(lease.pool.install(f))
    }
}

/// Temporarily narrow a native run's workers, preserving its device permission
/// and pool identity for nested work. Used by the opt-in model-load memory cap.
/// Unlike a normal nested call, this deliberately allows a smaller width, but
/// never expands the enclosing width or the process's usable CPU budget.
pub(crate) fn with_compute_worker_cap<R, F>(cap: usize, f: F) -> FwResult<R>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    #[cfg(target_arch = "wasm32")]
    {
        let _ = cap;
        Ok(f())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let width = bounded_compute_threads(cap, usable_cpus()).min(rayon::current_num_threads());
        if COMPUTE_POOL_ID.with(std::cell::Cell::get) != 0 && width == rayon::current_num_threads()
        {
            return Ok(f());
        }
        encoder::ensure_compute_pool_switch_safe()?;
        let lease = lease_compute_pool(width, current_compute_device_policy())?;
        Ok(lease.pool.install(f))
    }
}

/// Receive from `rx` without starving the pool the caller may be a worker
/// of: while nothing has arrived, a pool worker executes pending pool jobs
/// (the sender may be waiting on exactly such a job — e.g. the pipelined
/// encoder's work queued behind this worker on a 1-thread pool); any other
/// thread simply blocks.
pub(crate) fn recv_helping_pool<T>(
    rx: &std::sync::mpsc::Receiver<T>,
) -> Result<T, std::sync::mpsc::RecvError> {
    use std::sync::mpsc::{RecvTimeoutError, TryRecvError};
    loop {
        match rx.try_recv() {
            Ok(value) => return Ok(value),
            Err(TryRecvError::Disconnected) => return Err(std::sync::mpsc::RecvError),
            Err(TryRecvError::Empty) => {}
        }
        match rayon::yield_now() {
            Some(rayon::Yield::Executed) => {}
            Some(rayon::Yield::Idle) => {
                match rx.recv_timeout(std::time::Duration::from_micros(200)) {
                    Ok(value) => return Ok(value),
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err(std::sync::mpsc::RecvError);
                    }
                }
            }
            None => return rx.recv(),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────
// Loaded-model cache
// ─────────────────────────────────────────────────────────────────────────

/// A fully loaded, ready-to-run native Whisper model.
///
/// Holds the parsed weights (pre-transposed for inference), tokenizer, mel
/// filterbank, and hyper-parameters via [`decode::LoadedModel`]. Construct one
/// through [`NativeWhisperModel::load`], which deduplicates via a global cache
/// so repeated runs — and all three native engines (transcribe / shadow /
/// replay) — share a single in-memory copy.
///
/// # Memory model
///
/// A loaded large-v3 model is roughly **3 GB of f32 weights**; even
/// `large-v3-turbo` is well over 1 GB. The normal global cache holds [`Weak`]
/// references, so the weights live exactly as long as some caller holds an
/// `Arc<NativeWhisperModel>`. [`load_resident`](Self::load_resident) is the
/// explicit exception: it keeps one strong process-wide slot alive for API
/// servers that want loaded-model residency. When the last non-resident `Arc`
/// drops, the memory is freed immediately and the cache slot becomes a dangling
/// `Weak`. Every
/// [`load`](Self::load) that inserts a new entry also prunes **all** dead
/// `Weak`s from the cache (not just the slot being re-loaded), so the
/// `HashMap` cannot accumulate entries for models that have all been dropped —
/// even when those models are never loaded again. Hold an `Arc` for the
/// duration of a run (or longer to keep the model warm); drop it to reclaim the
/// RAM.
pub struct NativeWhisperModel {
    /// Parsed, inference-ready weights + tokenizer + filters + hparams.
    inner: decode::LoadedModel,
    /// The canonical path this model was loaded from (cache key).
    pub model_path: PathBuf,
    /// The engine version tag once it is known (see [`Self::version_tag`]).
    version_tag: Arc<OnceLock<String>>,
    /// The thread that finds out `version_tag`, if one was started.
    version_hash: Option<ModelFileReader<()>>,
}

/// The SHA-256 check of a release package on a thread of its own, while a model
/// made from the same bytes loads and encodes its first window (bd-d2k7).
///
/// The model's decoder holds it, and no decoder state is made before it has
/// passed, so wrong bytes never become text. Dropping it stops the check.
#[derive(Debug)]
pub(crate) struct PackageCheck {
    package: crate::model_distribution::CachedWhisperPackage,
    reader: ModelFileReader<FwResult<()>>,
}

/// A thread that reads a whole model file while the model already works.
/// Dropping it stops the thread and waits for its end.
#[derive(Debug)]
struct ModelFileReader<T> {
    /// `None` once somebody has taken the result.
    running: Mutex<Option<std::thread::JoinHandle<T>>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
}

impl<T> ModelFileReader<T> {
    /// `read` gets a function that says whether to stop.
    fn start(
        name: &str,
        read: impl FnOnce(&(dyn Fn() -> bool + Sync)) -> T + Send + 'static,
    ) -> std::io::Result<Self>
    where
        T: Send + 'static,
    {
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let running = std::thread::Builder::new().name(name.to_owned()).spawn({
            let stop = Arc::clone(&stop);
            move || read(&|| stop.load(std::sync::atomic::Ordering::Relaxed))
        })?;
        Ok(Self {
            running: Mutex::new(Some(running)),
            stop,
        })
    }

    fn running(&self) -> std::sync::MutexGuard<'_, Option<std::thread::JoinHandle<T>>> {
        self.running
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn is_running(&self) -> bool {
        self.running()
            .as_ref()
            .is_some_and(|thread| !thread.is_finished())
    }
}

impl<T> Drop for ModelFileReader<T> {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let running = self
            .running
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(thread) = running.take() {
            let _ = thread.join();
        }
    }
}

/// Wait a moment for a [`ModelFileReader`]. A pool worker has the next window
/// to encode meanwhile.
fn wait_beside_the_pool() {
    if rayon::yield_now() != Some(rayon::Yield::Executed) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Whether a thread of its own may read a model's file while the model loads. A
/// run bounded to one thread has none to spare, and on a target without
/// positioned reads both would share the descriptor's position.
fn may_read_beside_the_load() -> bool {
    cfg!(any(unix, windows)) && compute_width() > 1
}

impl PackageCheck {
    /// Start the check on a thread of its own. It may use as many threads as
    /// the run that starts it (bd-d2k7).
    fn start(package: &crate::model_distribution::CachedWhisperPackage) -> FwResult<Self> {
        let threads = compute_width();
        let reader = ModelFileReader::start("fw-model-check", {
            let package = package.clone();
            move |is_stopped| check_package(&package, threads, is_stopped)
        })?;
        Ok(Self {
            package: package.clone(),
            reader,
        })
    }

    /// Wait until the bytes have passed. The first caller learns why they did
    /// not, every other one that they are not the package's. `checkpoint` is
    /// asked meanwhile, and its error wins.
    pub(crate) fn wait(&self, checkpoint: &(dyn Fn() -> FwResult<()> + Sync)) -> FwResult<()> {
        loop {
            checkpoint()?;
            if let Some(checked) = self.result() {
                return checked;
            }
            wait_beside_the_pool();
        }
    }

    /// The check's result, or `None` while it is running.
    fn result(&self) -> Option<FwResult<()>> {
        if self.package.is_authenticated() {
            return Some(Ok(()));
        }
        let mut running = self.reader.running();
        if let Some(ended) = running.take_if(|check| check.is_finished()) {
            return Some(
                ended
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
            );
        }
        running.is_none().then(|| {
            if self.package.is_authenticated() {
                Ok(())
            } else {
                Err(FwError::MissingArtifact(self.package.weights_path.clone()))
            }
        })
    }

    pub(crate) fn failed(&self) -> bool {
        matches!(self.result(), Some(Err(_)))
    }
}

fn check_package(
    package: &crate::model_distribution::CachedWhisperPackage,
    threads: usize,
    is_cancelled: &(dyn Fn() -> bool + Sync),
) -> FwResult<()> {
    let started = plat::Instant::now();
    let checked = package.authenticate(threads, is_cancelled);
    perf_span("model_check", started.elapsed().as_secs_f64() * 1e3, "");
    checked
}

/// Run `load`, which reads `package`'s weights, and check their SHA-256 on
/// another thread. What `load` made comes back with the check, which may still
/// be running. If `load` fails, a failed check wins: it explains the failure
/// (bd-iej1).
///
/// Without a thread to spare ([`may_read_beside_the_load`]) the check comes
/// first and the load then.
fn load_beside_check<T>(
    package: &crate::model_distribution::CachedWhisperPackage,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    load: impl FnOnce() -> FwResult<T>,
) -> FwResult<(T, Option<PackageCheck>)> {
    if may_read_beside_the_load() {
        let check = PackageCheck::start(package)?;
        match load() {
            Ok(loaded) => Ok((loaded, Some(check))),
            Err(error) => {
                check.wait(checkpoint)?;
                Err(error)
            }
        }
    } else {
        let checked = check_package(package, compute_width(), &|| checkpoint().is_err());
        // A cancelled check only knows that it was cancelled; the caller's
        // checkpoint knows why.
        if matches!(checked, Err(FwError::Cancelled(_))) {
            checkpoint()?;
        }
        checked?;
        Ok((load()?, None))
    }
}

/// One model cache generation. Authenticated and unverified loads never share
/// a key, and replacing a package at the same path produces a new digest key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ModelCacheKey {
    path: PathBuf,
    authenticated_sha256: Option<String>,
}

impl ModelCacheKey {
    fn unverified(path: PathBuf) -> Self {
        Self {
            path,
            authenticated_sha256: None,
        }
    }

    fn authenticated(path: PathBuf, sha256: String) -> Self {
        Self {
            path,
            authenticated_sha256: Some(sha256),
        }
    }
}

/// Global, process-wide model cache keyed by source path and authentication
/// generation.
///
/// `Weak` values mean normal [`load`](NativeWhisperModel::load) never keeps a
/// model alive on its own. [`load_resident`](NativeWhisperModel::load_resident)
/// adds one bounded strong slot for in-process API users who explicitly want
/// OpenAI-style loaded-model residency without mmap/unsafe.
#[derive(Default)]
struct ModelCache {
    weak: HashMap<ModelCacheKey, Weak<NativeWhisperModel>>,
    resident: Option<(ModelCacheKey, Arc<NativeWhisperModel>)>,
    /// In-flight cold loads keyed by canonical path (`FW_LOAD_DEDUP`). A peer parsing
    /// the same model holds this per-path lock so concurrent cold loads serialize on
    /// the parse rather than all parsing (the default path re-checks + discards the
    /// redundant parse — correct but N× parse work + peak RSS on a cold burst). Empty
    /// unless the flag is set.
    loading: HashMap<ModelCacheKey, Arc<Mutex<()>>>,
}

static MODEL_CACHE: Mutex<Option<ModelCache>> = Mutex::new(None);

/// `FW_LOAD_DEDUP=1` — serialize concurrent COLD loads of the same model on a per-path
/// lock so only one thread parses (peers wait then hit the cache), avoiding the default
/// double-parse race (both parse, one discarded). Byte-exact; default OFF (a server that
/// loads a model resident-once never races, so it is opt-in for lazy/burst deployments).
fn load_dedup_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("FW_LOAD_DEDUP").ok().as_deref() == Some("1"))
}

// ─────────────────────────────────────────────────────────────────────────
// Batch model residency (bd-batch-transcribe-rraf)
// ─────────────────────────────────────────────────────────────────────────

/// Process-wide state behind [`ModelResidency`]: the number of live guards
/// and everything they retain. Empty whenever no guard is alive.
struct ResidencyState {
    guards: usize,
    models: Vec<Arc<NativeWhisperModel>>,
    release_package: Option<crate::model_distribution::CachedWhisperPackage>,
    components: Vec<(&'static str, Arc<dyn std::any::Any + Send + Sync>)>,
}

static RESIDENCY: Mutex<ResidencyState> = Mutex::new(ResidencyState {
    guards: 0,
    models: Vec::new(),
    release_package: None,
    components: Vec::new(),
});

fn lock_residency() -> std::sync::MutexGuard<'static, ResidencyState> {
    RESIDENCY
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Keeps native models resident across the runs of one batch, or across the
/// speech intervals or speculative windows of one run.
///
/// While at least one guard is alive:
/// - every native Whisper model a run loads stays resident (the guard holds a
///   strong `Arc`, so the [`Weak`] model cache keeps returning it instead of
///   re-parsing the file);
/// - the release package's SHA-256 authentication runs once, and later
///   resolutions reuse the verified descriptor;
/// - components registered through [`retain_resident_component`] (the native
///   Sortformer session) are reused.
///
/// A batch of N inputs therefore pays the multi-GB hash and parse once instead
/// of N times. Each run still executes the normal pipeline against the same
/// in-memory weights a single-input run would load, so per-input results are
/// unchanged. Reusing the authenticated descriptor is sound because inference
/// reads only the in-memory weights parsed from the verified bytes; every load
/// still re-checks the descriptor's `fstat` fingerprint and fails closed if the
/// file was rewritten in place after authentication. Dropping the last guard
/// releases everything it retained.
#[must_use = "dropping the guard ends model residency immediately"]
pub struct ModelResidency {
    _private: (),
}

impl ModelResidency {
    /// Begin batch residency (guards nest; the last drop releases).
    pub fn begin() -> Self {
        lock_residency().guards += 1;
        Self { _private: () }
    }
}

impl Drop for ModelResidency {
    fn drop(&mut self) {
        let released = {
            let mut state = lock_residency();
            state.guards = state.guards.saturating_sub(1);
            (state.guards == 0).then(|| {
                (
                    std::mem::take(&mut state.models),
                    state.release_package.take(),
                    std::mem::take(&mut state.components),
                )
            })
        };
        // Free the (multi-GB) weights outside the lock.
        drop(released);
    }
}

/// Whether a [`ModelResidency`] guard is currently alive.
#[must_use]
pub fn residency_active() -> bool {
    lock_residency().guards > 0
}

/// Retain `model` for the active residency; a no-op without a guard, so a
/// single run keeps the load-per-run lifetime of the [`Weak`] cache.
fn retain_resident_model(model: &Arc<NativeWhisperModel>) {
    let mut state = lock_residency();
    // The next input loads the package again after a failed check.
    state.models.retain(|kept| !kept.failed_its_check());
    if state.guards > 0 && !state.models.iter().any(|kept| Arc::ptr_eq(kept, model)) {
        state.models.push(Arc::clone(model));
    }
}

/// The release package this residency already authenticated, if any.
fn resident_release_package() -> Option<crate::model_distribution::CachedWhisperPackage> {
    let state = lock_residency();
    if state.guards > 0 {
        state
            .release_package
            .clone()
            .filter(|package| package.is_authenticated())
    } else {
        None
    }
}

/// Remember a release package for the active residency. It is handed out again
/// once it, or a clone of it, has been authenticated.
fn remember_release_package(package: &crate::model_distribution::CachedWhisperPackage) {
    let mut state = lock_residency();
    if state.guards > 0
        && !state
            .release_package
            .as_ref()
            .is_some_and(|kept| kept.is_authenticated())
    {
        state.release_package = Some(package.clone());
    }
}

/// Fetch the component the active residency retained under `key`, if any.
#[must_use]
pub fn resident_component<T: std::any::Any + Send + Sync>(key: &'static str) -> Option<Arc<T>> {
    let state = lock_residency();
    if state.guards == 0 {
        return None;
    }
    state
        .components
        .iter()
        .find(|(kept, _)| *kept == key)
        .and_then(|(_, value)| Arc::clone(value).downcast::<T>().ok())
}

/// Retain `value` under `key` until the active residency ends; a no-op without
/// a guard. The first value retained under a key wins.
pub fn retain_resident_component<T: std::any::Any + Send + Sync>(
    key: &'static str,
    value: &Arc<T>,
) {
    let mut state = lock_residency();
    if state.guards > 0 && !state.components.iter().any(|(kept, _)| *kept == key) {
        let erased: Arc<dyn std::any::Any + Send + Sync> = value.clone();
        state.components.push((key, erased));
    }
}

impl NativeWhisperModel {
    /// Load (or fetch from the global cache) the model at `path`.
    ///
    /// `path` is canonicalized to form the cache key, so two specs pointing at
    /// the same file via different relative/symlinked paths share one instance.
    /// If a live `Arc` already exists for that canonical path it is returned
    /// directly (no re-parse, no extra RAM). Otherwise the file is parsed once
    /// and the resulting `Arc` is both returned and stashed as a `Weak` in the
    /// cache.
    ///
    /// # Errors
    ///
    /// - [`FwError::Io`] if `path` cannot be canonicalized or read.
    /// - Whatever [`ggml::GgmlModel::load`] / [`decode::LoadedModel::from_ggml`]
    ///   return for a malformed or unsupported model.
    pub fn load(path: &Path) -> FwResult<Arc<Self>> {
        Self::load_with_checkpoint(path, &|| Ok(()))
    }

    /// Load a path while polling cancellation between cold-load phases.
    pub fn load_with_checkpoint(
        path: &Path,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Arc<Self>> {
        Self::load_inner(path, false, checkpoint)
    }

    /// Load a release package from the exact descriptor that passes its
    /// compiled SHA-256 check, here or before. The pathname is provenance only:
    /// it is not reopened, and the digest is part of the cache generation.
    pub fn load_authenticated(
        package: &crate::model_distribution::CachedWhisperPackage,
    ) -> FwResult<Arc<Self>> {
        Self::load_authenticated_with_checkpoint(package, &|| Ok(()))
    }

    /// Load an authenticated package while polling cancellation between
    /// descriptor I/O, parse, and inference-weight construction phases.
    pub fn load_authenticated_with_checkpoint(
        package: &crate::model_distribution::CachedWhisperPackage,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Arc<Self>> {
        let model = Self::load_authenticated_inner(package, checkpoint)?;
        model.wait_for_check(checkpoint)?;
        Ok(model)
    }

    /// Wait until the release package this model came from has passed its
    /// SHA-256 check. A model from any other file has none.
    fn wait_for_check(&self, checkpoint: &(dyn Fn() -> FwResult<()> + Sync)) -> FwResult<()> {
        match &self.inner.decoder.package_check {
            Some(check) => check.wait(checkpoint),
            None => Ok(()),
        }
    }

    fn failed_its_check(&self) -> bool {
        let check = self.inner.decoder.package_check.as_ref();
        check.is_some_and(|check| check.failed())
    }

    /// The model may come back before `package` has passed its check, see
    /// [`Self::wait_for_check`].
    fn load_authenticated_inner(
        package: &crate::model_distribution::CachedWhisperPackage,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Arc<Self>> {
        checkpoint()?;
        let key = ModelCacheKey::authenticated(
            package.weights_path.clone(),
            package.weights_sha256.clone(),
        );
        // bd-iej1: the descriptor must still be the generation that was hashed
        // (checked again after parsing, before the model is published).
        package.verify_unchanged()?;
        Self::load_key(key, false, Some(package), checkpoint)
    }

    /// Load a model and keep one process-wide strong resident slot alive.
    ///
    /// This is the safe, bounded residency path for reusable in-process API
    /// servers: repeated calls for the same canonical path return an `Arc` clone
    /// even if the previous caller dropped its handle. Loading a different path
    /// replaces the resident slot, so memory retention is capped to one model.
    /// Plain [`load`](Self::load) keeps the original Weak-only semantics.
    pub fn load_resident(path: &Path) -> FwResult<Arc<Self>> {
        Self::load_inner(path, true, &|| Ok(()))
    }

    /// Load a resident model from an already-canonicalized absolute path.
    ///
    /// This is the hot-path companion to [`load_resident`](Self::load_resident)
    /// for servers/model registries that resolve a model once and then acquire
    /// it repeatedly. It deliberately skips the filesystem `canonicalize()` on
    /// every acquire; callers are responsible for passing the canonical path
    /// returned by [`resolve_model`] or `Path::canonicalize`. If a merely
    /// absolute but non-canonical path is passed, correctness is unchanged but
    /// it may occupy a separate cache slot from the file's canonical spelling.
    ///
    /// # Errors
    ///
    /// - [`FwError::InvalidRequest`] when `canonical_path` is relative.
    /// - Whatever [`ggml::GgmlModel::load`] / [`decode::LoadedModel::from_ggml`]
    ///   return for an unreadable, malformed, or unsupported model file.
    pub fn load_resident_canonical(canonical_path: &Path) -> FwResult<Arc<Self>> {
        if !canonical_path.is_absolute() {
            return Err(FwError::InvalidRequest(
                "resident canonical model path must be absolute".to_owned(),
            ));
        }
        Self::load_canonical(canonical_path.to_path_buf(), true, &|| Ok(()))
    }

    fn load_inner(
        path: &Path,
        keep_resident: bool,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Arc<Self>> {
        checkpoint()?;
        let canonical = path.canonicalize()?;
        checkpoint()?;
        Self::load_canonical(canonical, keep_resident, checkpoint)
    }

    fn load_canonical(
        canonical: PathBuf,
        keep_resident: bool,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Arc<Self>> {
        Self::load_key(
            ModelCacheKey::unverified(canonical),
            keep_resident,
            None,
            checkpoint,
        )
    }

    fn load_key(
        key: ModelCacheKey,
        keep_resident: bool,
        authenticated: Option<&crate::model_distribution::CachedWhisperPackage>,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Arc<Self>> {
        let model = Self::load_key_cached(key, keep_resident, authenticated, checkpoint)?;
        retain_resident_model(&model);
        Ok(model)
    }

    fn load_key_cached(
        key: ModelCacheKey,
        keep_resident: bool,
        authenticated: Option<&crate::model_distribution::CachedWhisperPackage>,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Arc<Self>> {
        checkpoint()?;
        // Fast path: a live cached instance.
        {
            let mut guard = lock_cache();
            let cache = guard.get_or_insert_with(ModelCache::default);
            if let Some((resident_key, resident)) = &cache.resident
                && resident_key == &key
            {
                return Ok(Arc::clone(resident));
            }
            if let Some(weak) = cache.weak.get(&key)
                && let Some(existing) = weak.upgrade()
                && !existing.failed_its_check()
            {
                if keep_resident {
                    cache.resident = Some((key.clone(), Arc::clone(&existing)));
                }
                return Ok(existing);
            }
        }

        // Serialize concurrent COLD loads of the same model (FW_LOAD_DEDUP): peers
        // wait on a per-path lock and then hit the freshly-published cache, instead
        // of all parsing. The default path below re-checks + discards the redundant
        // parse (correct, but pays N× parse work + peak RSS on a cold burst).
        if load_dedup_enabled() {
            let plock = {
                let mut guard = lock_cache();
                let cache = guard.get_or_insert_with(ModelCache::default);
                Arc::clone(
                    cache
                        .loading
                        .entry(key.clone())
                        .or_insert_with(|| Arc::new(Mutex::new(()))),
                )
            };
            // Held across the parse below — `plock` and `_held` are both locals of
            // this block (no self-referential borrow); dropped on return. Lock order
            // is always per-path THEN cache (cache is only taken briefly), no deadlock.
            let _held = loop {
                checkpoint()?;
                match plock.try_lock() {
                    Ok(guard) => break guard,
                    Err(std::sync::TryLockError::WouldBlock) => std::thread::yield_now(),
                    Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                        break poisoned.into_inner();
                    }
                }
            };
            checkpoint()?;
            // A peer may have published while we waited on the per-path lock.
            {
                let mut guard = lock_cache();
                let cache = guard.get_or_insert_with(ModelCache::default);
                if let Some((resident_key, resident)) = &cache.resident
                    && resident_key == &key
                {
                    return Ok(Arc::clone(resident));
                }
                if let Some(weak) = cache.weak.get(&key)
                    && let Some(existing) = weak.upgrade()
                    && !existing.failed_its_check()
                {
                    if keep_resident {
                        cache.resident = Some((key.clone(), Arc::clone(&existing)));
                    }
                    return Ok(existing);
                }
            }
            let result =
                Self::do_parse_and_publish(key.clone(), keep_resident, authenticated, checkpoint);
            // Drop our in-flight marker (waiting peers hold their own `Arc` clone).
            if let Some(cache) = lock_cache().as_mut() {
                cache.loading.remove(&key);
            }
            return result;
        }
        Self::do_parse_and_publish(key, keep_resident, authenticated, checkpoint)
    }

    /// Parse the ggml model, quantize weights, and publish to the cache, with the
    /// file's hash computed beside it. Shared by the plain and `FW_LOAD_DEDUP`
    /// load paths; its own re-check-under-lock still handles a racing publisher on the
    /// plain (non-deduped) path.
    fn do_parse_and_publish(
        key: ModelCacheKey,
        keep_resident: bool,
        authenticated: Option<&crate::model_distribution::CachedWhisperPackage>,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Arc<Self>> {
        checkpoint()?;
        let version_tag = Arc::new(OnceLock::new());
        let version_hash = match &key.authenticated_sha256 {
            Some(digest) => {
                let _ = version_tag.set(version_tag_from(digest));
                None
            }
            // Every run records the tag, and hashing a file of several GB
            // takes seconds (bd-uuqu). Without the thread the first caller of
            // `version_tag` does it.
            None if may_read_beside_the_load() => ModelFileReader::start("fw-model-hash", {
                let path = key.path.clone();
                let version_tag = Arc::clone(&version_tag);
                move |is_stopped| {
                    let started = plat::Instant::now();
                    let checkpoint = || {
                        if is_stopped() {
                            Err(FwError::Cancelled("the model is gone".to_owned()))
                        } else {
                            Ok(())
                        }
                    };
                    if let Ok(tag) = version_tag_of_file(&path, &checkpoint) {
                        let _ = version_tag.set(tag);
                        perf_span("model_hash", started.elapsed().as_secs_f64() * 1e3, "");
                    }
                }
            })
            .ok(),
            None => None,
        };
        // Parse outside the lock so a slow load doesn't block other paths. The
        // parallel blob read and the weight build run in the caller's compute
        // pool (a backend run's `--threads` pool), or at the default width for
        // a direct load (bd-threads-flag-unbounded-f4pq).
        let load = || {
            with_compute_threads(effective_compute_threads(None), || -> FwResult<_> {
                let t_parse = crate::native_engine::plat::Instant::now();
                let ggml = match authenticated {
                    Some(package) => ggml::GgmlModel::load_from_file_with_checkpoint(
                        package.try_clone_weights_file()?,
                        checkpoint,
                    )?,
                    None => ggml::GgmlModel::load_with_checkpoint(&key.path, checkpoint)?,
                };
                perf_span("model_parse", t_parse.elapsed().as_secs_f64() * 1e3, "");
                let t_weights = crate::native_engine::plat::Instant::now();
                let inner = decode::LoadedModel::from_ggml_with_checkpoint(ggml, checkpoint)?;
                perf_span("model_weights", t_weights.elapsed().as_secs_f64() * 1e3, "");
                Ok(inner)
            })?
        };
        let (mut inner, check) = match authenticated {
            Some(package) if !package.is_authenticated() => {
                load_beside_check(package, checkpoint, load)?
            }
            _ => (load()?, None),
        };
        // bd-iej1: every weight byte has now been read (resident or streamed).
        // Refuse to publish under the authenticated digest if the descriptor
        // was rewritten in place at any point since it was opened. A check that
        // is still running compares again when it ends.
        if let Some(package) = authenticated {
            package.verify_unchanged()?;
        }
        inner.decoder.package_check = check.map(Arc::new);
        let model = Arc::new(Self {
            inner,
            model_path: key.path.clone(),
            version_tag,
            version_hash,
        });
        checkpoint()?;

        // Re-check under the lock: a racing thread may have populated the slot
        // while we were parsing. If so, prefer the already-published instance.
        let mut guard = lock_cache();
        let cache = guard.get_or_insert_with(ModelCache::default);
        if let Some((resident_key, resident)) = &cache.resident
            && resident_key == &key
        {
            return Ok(Arc::clone(resident));
        }
        if let Some(weak) = cache.weak.get(&key)
            && let Some(existing) = weak.upgrade()
            && !existing.failed_its_check()
        {
            if keep_resident {
                cache.resident = Some((key.clone(), Arc::clone(&existing)));
            }
            return Ok(existing);
        }
        // Prune every dead `Weak` (models whose last `Arc` has dropped), not
        // just the slot we are about to overwrite, so the cache cannot grow
        // unbounded with stale entries for models that are never reloaded.
        cache.weak.retain(|_, w| w.strong_count() > 0);
        cache.weak.insert(key.clone(), Arc::downgrade(&model));
        if keep_resident {
            cache.resident = Some((key, Arc::clone(&model)));
        }
        drop(guard);
        checkpoint()?;
        Ok(model)
    }

    /// Run transcription over mono 16 kHz f32 `samples`, delegating to the
    /// frozen [`decode::transcribe_samples`] contract.
    ///
    /// `checkpoint` is invoked periodically by the decode loop for cooperative
    /// cancellation / deadline enforcement; an `Err` from it aborts the run.
    ///
    /// # Errors
    ///
    /// Propagates any error from the decode loop, including a `checkpoint`
    /// cancellation.
    pub fn transcribe(
        &self,
        samples: &[f32],
        params: &decode::DecodeParams,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<decode::DecodeOutput> {
        decode::transcribe_samples(&self.inner, samples, params, checkpoint)
    }

    /// Detect the spoken language of 16 kHz mono `samples` without decoding
    /// any text (whisper `--detect-language`); see
    /// [`decode::detect_language_samples`].
    ///
    /// # Errors
    ///
    /// Propagates encoder/decoder failures and `checkpoint` cancellation.
    pub fn detect_language(
        &self,
        samples: &[f32],
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<decode::LanguageDetection> {
        decode::detect_language_samples(&self.inner, samples, checkpoint)
    }

    /// A stable identity string for this model's weights, of the form
    /// `"fw-native-v1+sha256:{first 12 hex of the model file's sha256}"`.
    ///
    /// Computed beside the load or, for a run bounded to one thread, on the
    /// first call (streaming the file through SHA-256), and cached for the life
    /// of the `Arc`, so it is cheap on repeat calls. This
    /// feeds [`ReplayEnvelope`](crate::conformance) `backend_identity`, letting
    /// conformance drift detection distinguish runs across model file changes
    /// while remaining stable for an unchanged file.
    #[must_use]
    pub fn version_tag(&self) -> String {
        self.version_tag_with_checkpoint(&|| Ok(()))
            .unwrap_or_else(|_| version_tag_from("unavailable"))
    }

    /// Return this model's stable identity while honoring stage cancellation.
    ///
    /// The first call may have to wait until the whole file is hashed, or hash
    /// it. Checking meanwhile prevents a timed-out native stage from
    /// remaining live solely to finish that diagnostic hash.
    ///
    /// # Errors
    ///
    /// Returns the first cancellation or deadline error reported by
    /// `checkpoint`, and [`FwError::MissingArtifact`] if the model's release
    /// package failed its check.
    pub fn version_tag_with_checkpoint(
        &self,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<String> {
        self.wait_for_check(checkpoint)?;
        loop {
            checkpoint()?;
            // Asked first: the thread leaves the tag before it ends.
            let hashing = self
                .version_hash
                .as_ref()
                .is_some_and(ModelFileReader::is_running);
            if let Some(version_tag) = self.version_tag.get() {
                return Ok(version_tag.clone());
            }
            if !hashing {
                break;
            }
            wait_beside_the_pool();
        }
        let version_tag = version_tag_of_file(&self.model_path, checkpoint)?;
        Ok(self.version_tag.get_or_init(|| version_tag).clone())
    }

    /// Borrow the underlying loaded model (parsed weights / tokenizer / etc.).
    #[must_use]
    pub fn loaded(&self) -> &decode::LoadedModel {
        &self.inner
    }
}

/// Lock the global cache, recovering from a poisoned mutex (a panic in another
/// thread while holding the lock must not wedge the whole engine — the cache is
/// pure dedup state and safe to keep using).
fn lock_cache() -> std::sync::MutexGuard<'static, Option<ModelCache>> {
    MODEL_CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The version tag of a model file with this SHA-256.
fn version_tag_from(sha256: &str) -> String {
    let prefix = sha256.get(..12).unwrap_or(sha256);
    format!("fw-native-v1+sha256:{prefix}")
}

/// Stream the model file at `path` through SHA-256 for its version tag, which
/// is `unavailable` if the file cannot be read.
fn version_tag_of_file(
    path: &Path,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<String> {
    use std::io::Read as _;
    checkpoint()?;
    let Ok(mut file) = std::fs::File::open(path) else {
        return Ok(version_tag_from("unavailable"));
    };
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        checkpoint()?;
        let Ok(n) = file.read(&mut buf) else {
            return Ok(version_tag_from("unavailable"));
        };
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    checkpoint()?;
    Ok(version_tag_from(&encoder_state::hex_lower(
        &hasher.finalize(),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropped_window_details_restore_trimmed_time_and_preserve_evidence() {
        let gap = decode::DroppedWindow {
            start_sec: 0.25,
            end_sec: 6.5,
            reason: "window_emitted_no_text",
            no_speech_prob: 0.125,
            avg_logprob: -1.5,
            retried: true,
        };
        let details = dropped_window_details(std::slice::from_ref(&gap), 30.0);
        assert_eq!(
            details,
            [serde_json::json!({
                "start_sec": 30.25, "end_sec": 36.5, "reason": "window_emitted_no_text",
                "no_speech_prob": 0.125, "avg_logprob": -1.5, "retried": true,
            })]
        );
        assert_eq!(dropped_window_details(&[gap], 0.0)[0]["start_sec"], 0.25);
        assert!(dropped_window_details(&[], 4.0).is_empty());
    }

    #[test]
    fn multilingual_threshold_matches_whisper_cpp() {
        let mut hp = WhisperHParams {
            n_vocab: 51864,
            n_audio_ctx: 1500,
            n_audio_state: 384,
            n_audio_head: 6,
            n_audio_layer: 4,
            n_text_ctx: 448,
            n_text_state: 384,
            n_text_head: 6,
            n_text_layer: 4,
            n_mels: 80,
            ftype: 1,
        };
        assert!(!hp.is_multilingual(), "tiny.en (51864) is English-only");
        hp.n_vocab = 51865;
        assert!(hp.is_multilingual());
        hp.n_vocab = 51866;
        assert!(hp.is_multilingual(), "large-v3 family (51866)");
    }

    /// bd-int8-encoder-mishears-m1q9: both calibrated shapes measured a positive
    /// corpus WER delta, so the default is f32 on every target. On an AVX2 build
    /// the old policy returned the int8 arm here.
    #[test]
    fn encoder_int8_policy_defaults_calibrated_models_to_f32() {
        let tiny = WhisperHParams {
            n_vocab: 51_864,
            n_audio_ctx: 1_500,
            n_audio_state: 384,
            n_audio_head: 6,
            n_audio_layer: 4,
            n_text_ctx: 448,
            n_text_state: 384,
            n_text_head: 6,
            n_text_layer: 4,
            n_mels: 80,
            ftype: 1,
        };
        let large_turbo = WhisperHParams {
            n_vocab: 51_866,
            n_audio_ctx: 1_500,
            n_audio_state: 1_280,
            n_audio_head: 20,
            n_audio_layer: 32,
            n_text_ctx: 448,
            n_text_state: 1_280,
            n_text_head: 20,
            n_text_layer: 4,
            n_mels: 128,
            ftype: 1,
        };

        for hp in [tiny, large_turbo] {
            let row = encoder_int8_calibration(&hp).expect("calibrated shape has a row");
            assert!(
                row.corpus_wer_delta > ENCODER_INT8_WER_DELTA_BUDGET,
                "calibration row {row:?} must record the measured over-budget delta"
            );

            // The admission rule on an int8-capable target, on every platform.
            let avx2 = encoder_int8_policy_from_calibration(true, Some(row));
            assert_eq!(avx2.action, EncoderInt8PolicyAction::F32Encoder);
            assert_eq!(avx2.reason, "calibration_wer_budget_exceeded");
            assert_eq!(avx2.measured_corpus_wer_delta, Some(row.corpus_wer_delta));

            // The compiled default.
            let decision = encoder_int8_policy_decision(&hp);
            assert_eq!(decision.action, EncoderInt8PolicyAction::F32Encoder);
            assert!(!decision.enabled());
            if encoder_i8_kernel_supported() {
                assert_eq!(decision, avx2);
            } else {
                assert_eq!(decision.reason, "cpu_feature_fallback");
            }
            assert_eq!(decision.calibration_id, ENCODER_INT8_CALIBRATION_ID);
            assert_eq!(decision.corpus_wer_delta_budget, 0.0);
            assert_eq!(decision.quant_rel_rmse_budget, 0.09);
        }
    }

    #[test]
    fn encoder_int8_policy_admits_int8_only_inside_the_wer_budget() {
        let row = |corpus_wer_delta| Some(EncoderInt8Calibration { corpus_wer_delta });

        let pass = encoder_int8_policy_from_calibration(true, row(0.0));
        assert_eq!(pass.action, EncoderInt8PolicyAction::QualitySafeInt8Encoder);
        assert_eq!(pass.reason, "calibrated_model_budget_pass");
        let better = encoder_int8_policy_from_calibration(true, row(-0.001));
        assert!(better.enabled(), "a negative delta is inside a 0.0 budget");

        // One extra word error per million reference words is over a 0.0 budget.
        let over = encoder_int8_policy_from_calibration(true, row(1e-6));
        assert!(!over.enabled());
        assert_eq!(over.reason, "calibration_wer_budget_exceeded");

        let no_kernel = encoder_int8_policy_from_calibration(false, row(0.0));
        assert!(!no_kernel.enabled());
        assert_eq!(no_kernel.reason, "cpu_feature_fallback");

        let unknown = encoder_int8_policy_from_calibration(true, None);
        assert!(!unknown.enabled());
        assert_eq!(unknown.reason, "uncalibrated_model_fallback");
        assert_eq!(unknown.measured_corpus_wer_delta, None);
    }

    #[test]
    fn encoder_int8_override_forces_either_arm_over_the_default() {
        let row = EncoderInt8Calibration {
            corpus_wer_delta: 0.004,
        };
        let f32_default = encoder_int8_policy_from_calibration(true, Some(row));
        assert!(!f32_default.enabled());

        let forced = apply_encoder_int8_override(Some(true), f32_default);
        assert!(
            forced.enabled(),
            "FW_ENC_ATTN_OUT_I8I32=1 must still opt in"
        );
        assert_eq!(forced.reason, "operator_forced_quality_safe_int8");
        assert_eq!(forced.measured_corpus_wer_delta, Some(0.004));

        // A non-AVX2 target or an uncalibrated shape can still be forced.
        let forced_anywhere = apply_encoder_int8_override(
            Some(true),
            encoder_int8_policy_from_calibration(false, None),
        );
        assert!(forced_anywhere.enabled());

        let int8_default = encoder_int8_policy_from_calibration(
            true,
            Some(EncoderInt8Calibration {
                corpus_wer_delta: 0.0,
            }),
        );
        let killed = apply_encoder_int8_override(Some(false), int8_default);
        assert!(!killed.enabled());
        assert_eq!(killed.reason, "operator_f32_kill_switch");

        assert_eq!(apply_encoder_int8_override(None, f32_default), f32_default);
        assert_eq!(
            apply_encoder_int8_override(None, int8_default),
            int8_default
        );
    }

    #[test]
    fn is_large_v3_turbo_discriminates_models_for_poly_exp() {
        // bd-bcm7: poly softmax is admitted for turbo only. Verify the model
        // discriminator: turbo -> true, tiny.en -> false (uncertified), unknown -> false.
        let turbo = WhisperHParams {
            n_vocab: 51_866,
            n_audio_ctx: 1_500,
            n_audio_state: 1_280,
            n_audio_head: 20,
            n_audio_layer: 32,
            n_text_ctx: 448,
            n_text_state: 1_280,
            n_text_head: 20,
            n_text_layer: 4,
            n_mels: 128,
            ftype: 1,
        };
        assert!(is_large_v3_turbo(&turbo));
        let mut tiny = turbo;
        tiny.n_vocab = 51_864;
        tiny.n_audio_state = 384;
        tiny.n_audio_head = 6;
        tiny.n_audio_layer = 4;
        tiny.n_text_state = 384;
        tiny.n_text_head = 6;
        tiny.n_mels = 80;
        assert!(
            !is_large_v3_turbo(&tiny),
            "tiny.en must NOT enable poly (uncertified)"
        );
        let mut unknown = turbo;
        unknown.n_audio_state = 1_024;
        assert!(
            !is_large_v3_turbo(&unknown),
            "unknown model must NOT enable poly"
        );
    }

    #[test]
    fn encoder_int8_policy_falls_back_for_uncalibrated_shape() {
        let unknown = WhisperHParams {
            n_vocab: 51_866,
            n_audio_ctx: 1_500,
            n_audio_state: 768,
            n_audio_head: 12,
            n_audio_layer: 12,
            n_text_ctx: 448,
            n_text_state: 768,
            n_text_head: 12,
            n_text_layer: 12,
            n_mels: 80,
            ftype: 1,
        };
        assert_eq!(encoder_int8_calibration(&unknown), None);
        let decision = encoder_int8_policy_decision(&unknown);
        assert_eq!(decision.action, EncoderInt8PolicyAction::F32Encoder);
        assert_eq!(decision.measured_corpus_wer_delta, None);
        if encoder_i8_kernel_supported() {
            assert_eq!(decision.reason, "uncalibrated_model_fallback");
        } else {
            assert_eq!(decision.reason, "cpu_feature_fallback");
        }
    }

    #[test]
    fn mat_row_access() {
        let m = Mat::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(m.row(0), &[1.0, 2.0, 3.0]);
        assert_eq!(m.row(1), &[4.0, 5.0, 6.0]);
    }

    // ─────────────────────────────────────────────────────────────────────
    // Test helpers
    // ─────────────────────────────────────────────────────────────────────

    use std::io::Write as _;
    use std::sync::Mutex as StdMutex;

    /// Serializes any test that reads or depends on process-wide environment
    /// state. We never *mutate* env vars (that is `unsafe`/forbidden under
    /// edition 2024 — see [`tests/e2e_pipeline_tests.rs`]); this guard simply
    /// keeps env-reading tests from interleaving with each other in case the
    /// surrounding process env is changed by an outer harness.
    static ENV_TEST_MUTEX: StdMutex<()> = StdMutex::new(());

    /// A unique temp dir under the system temp root, created fresh.
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("fw_native_{tag}_{pid}_{n}"));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Write a 48-byte ggml-style header into `bytes`: magic followed by the
    /// eleven hparams, with `ftype` controllable.
    fn push_valid_header(bytes: &mut Vec<u8>, ftype: i32) {
        bytes.extend_from_slice(&GGML_MAGIC.to_le_bytes());
        // n_vocab .. n_mels (ten i32), then ftype.
        for v in [51865i32, 1500, 384, 6, 4, 448, 384, 6, 4, 80] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&ftype.to_le_bytes());
    }

    /// Tiny hyper-parameters for the full synthetic model. These are the exact
    /// dimensions every emitted tensor is sized against in
    /// [`full_synthetic_model_bytes`]; keeping them as named constants lets the
    /// builder and any future assertion stay in lock-step.
    ///
    /// `N_VOCAB` is the real tiny.en value (51864) so the tokenizer is built as
    /// an English-only model exactly as production does; everything else is
    /// shrunk to the smallest sizes the encoder/decoder loaders accept.
    const SYN_N_VOCAB: i32 = 51864;
    const SYN_N_AUDIO_CTX: i32 = 4;
    const SYN_N_AUDIO_STATE: i32 = 8;
    const SYN_N_AUDIO_HEAD: i32 = 2;
    const SYN_N_AUDIO_LAYER: i32 = 1;
    const SYN_N_TEXT_CTX: i32 = 4;
    const SYN_N_TEXT_STATE: i32 = 8;
    const SYN_N_TEXT_HEAD: i32 = 2;
    const SYN_N_TEXT_LAYER: i32 = 1;
    const SYN_N_MELS: i32 = 4;
    /// Filterbank FFT-bin count (whisper.cpp uses 201; the mel module doesn't
    /// validate it against hparams here, but we keep the real value for realism).
    const SYN_N_FFT_BINS: i32 = 201;

    /// Number of byte-level vocab tokens stored *in the file*. Smaller than
    /// `SYN_N_VOCAB`; the gap becomes synthetic special tokens, exactly as in a
    /// real model. The tokenizer/loader never validate this count against
    /// `n_vocab`, so a small set keeps the blob tiny.
    const SYN_FILE_VOCAB: usize = 16;

    /// Build a **complete, fully valid** ggml model blob that
    /// `decode::LoadedModel::from_ggml` accepts: it emits every tensor the
    /// encoder and decoder loaders require, at shapes consistent with the tiny
    /// synthetic hyper-parameters above.
    ///
    /// Layout, in file order (all little-endian):
    /// - 48-byte header: magic + 11 `i32` hparams (`ftype = 0`, f32 tensors).
    /// - mel filterbank `n_mel x n_fft_bins` (`4 x 201`) of zeros.
    /// - vocab: `SYN_FILE_VOCAB` single-byte tokens.
    /// - encoder tensors: conv1/conv2 (+biases), positional embedding,
    ///   one transformer block (attn q/k/v/out, MLP, layer norms), `ln_post`.
    /// - decoder tensors: token embedding `[51864, 8]`, positional embedding,
    ///   one block (self-attn, cross-attn, MLP, layer norms), final `ln`.
    ///
    /// All weights are zeros — `from_ggml` only validates *names and shapes*,
    /// never values, so zero data is sufficient for a successful load. Linear
    /// weights are written in ggml `ne` order (the reverse of the logical
    /// `[out, in]` row-major shape the loaders assert), since the parser
    /// reverses dims on read. The result is ~1.7 MB (dominated by the token
    /// embedding); it is built once and memoised in [`synthetic_model_bytes`].
    fn build_full_synthetic_model() -> Vec<u8> {
        let n_state = SYN_N_AUDIO_STATE as usize; // == n_text_state == 8
        let n_mels = SYN_N_MELS as usize;
        let n_audio_ctx = SYN_N_AUDIO_CTX as usize;
        let n_text_ctx = SYN_N_TEXT_CTX as usize;
        let n_vocab = SYN_N_VOCAB as usize;
        let mlp_hidden = 4 * n_state;
        let conv_k = 3usize;

        let mut b = Vec::new();
        // ── header (ftype = 0 => all "big" tensors are f32) ──
        b.extend_from_slice(&GGML_MAGIC.to_le_bytes());
        for v in [
            SYN_N_VOCAB,
            SYN_N_AUDIO_CTX,
            SYN_N_AUDIO_STATE,
            SYN_N_AUDIO_HEAD,
            SYN_N_AUDIO_LAYER,
            SYN_N_TEXT_CTX,
            SYN_N_TEXT_STATE,
            SYN_N_TEXT_HEAD,
            SYN_N_TEXT_LAYER,
            SYN_N_MELS,
            0, // ftype = f32
        ] {
            b.extend_from_slice(&v.to_le_bytes());
        }

        // ── mel filterbank: n_mel x n_fft_bins, zeros ──
        b.extend_from_slice(&SYN_N_MELS.to_le_bytes());
        b.extend_from_slice(&SYN_N_FFT_BINS.to_le_bytes());
        for _ in 0..(n_mels * SYN_N_FFT_BINS as usize) {
            b.extend_from_slice(&0.0f32.to_le_bytes());
        }

        // ── vocab: SYN_FILE_VOCAB single-byte tokens ──
        b.extend_from_slice(&(SYN_FILE_VOCAB as i32).to_le_bytes());
        for i in 0..SYN_FILE_VOCAB {
            let tok = [b'!'.wrapping_add(i as u8)];
            b.extend_from_slice(&(tok.len() as u32).to_le_bytes());
            b.extend_from_slice(&tok);
        }

        // ── encoder tensors ──
        // Conv weights are flat [Cout, Cin, K] (logical, row-major) — the loader
        // asserts that exact 3-D shape, so write ggml ne = reverse = [K, Cin, Cout].
        push_tensor_f32_logical(&mut b, "encoder.conv1.weight", &[n_state, n_mels, conv_k]);
        push_tensor_f32_logical(&mut b, "encoder.conv1.bias", &[n_state]);
        push_tensor_f32_logical(&mut b, "encoder.conv2.weight", &[n_state, n_state, conv_k]);
        push_tensor_f32_logical(&mut b, "encoder.conv2.bias", &[n_state]);
        push_tensor_f32_logical(
            &mut b,
            "encoder.positional_embedding",
            &[n_audio_ctx, n_state],
        );
        for i in 0..SYN_N_AUDIO_LAYER {
            let p = |s: &str| format!("encoder.blocks.{i}.{s}");
            push_tensor_f32_logical(&mut b, &p("attn_ln.weight"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("attn_ln.bias"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.query.weight"), &[n_state, n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.query.bias"), &[n_state]);
            // whisper key projection has NO bias.
            push_tensor_f32_logical(&mut b, &p("attn.key.weight"), &[n_state, n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.value.weight"), &[n_state, n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.value.bias"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.out.weight"), &[n_state, n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.out.bias"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("mlp_ln.weight"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("mlp_ln.bias"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("mlp.0.weight"), &[mlp_hidden, n_state]);
            push_tensor_f32_logical(&mut b, &p("mlp.0.bias"), &[mlp_hidden]);
            push_tensor_f32_logical(&mut b, &p("mlp.2.weight"), &[n_state, mlp_hidden]);
            push_tensor_f32_logical(&mut b, &p("mlp.2.bias"), &[n_state]);
        }
        push_tensor_f32_logical(&mut b, "encoder.ln_post.weight", &[n_state]);
        push_tensor_f32_logical(&mut b, "encoder.ln_post.bias", &[n_state]);

        // ── decoder tensors ──
        push_tensor_f32_logical(
            &mut b,
            "decoder.token_embedding.weight",
            &[n_vocab, n_state],
        );
        push_tensor_f32_logical(
            &mut b,
            "decoder.positional_embedding",
            &[n_text_ctx, n_state],
        );
        push_tensor_f32_logical(&mut b, "decoder.ln.weight", &[n_state]);
        push_tensor_f32_logical(&mut b, "decoder.ln.bias", &[n_state]);
        for i in 0..SYN_N_TEXT_LAYER {
            let p = |s: &str| format!("decoder.blocks.{i}.{s}");
            // self-attention
            push_tensor_f32_logical(&mut b, &p("attn_ln.weight"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("attn_ln.bias"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.query.weight"), &[n_state, n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.query.bias"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.key.weight"), &[n_state, n_state]); // no bias
            push_tensor_f32_logical(&mut b, &p("attn.value.weight"), &[n_state, n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.value.bias"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.out.weight"), &[n_state, n_state]);
            push_tensor_f32_logical(&mut b, &p("attn.out.bias"), &[n_state]);
            // cross-attention
            push_tensor_f32_logical(&mut b, &p("cross_attn_ln.weight"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("cross_attn_ln.bias"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("cross_attn.query.weight"), &[n_state, n_state]);
            push_tensor_f32_logical(&mut b, &p("cross_attn.query.bias"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("cross_attn.key.weight"), &[n_state, n_state]); // no bias
            push_tensor_f32_logical(&mut b, &p("cross_attn.value.weight"), &[n_state, n_state]);
            push_tensor_f32_logical(&mut b, &p("cross_attn.value.bias"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("cross_attn.out.weight"), &[n_state, n_state]);
            push_tensor_f32_logical(&mut b, &p("cross_attn.out.bias"), &[n_state]);
            // MLP
            push_tensor_f32_logical(&mut b, &p("mlp_ln.weight"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("mlp_ln.bias"), &[n_state]);
            push_tensor_f32_logical(&mut b, &p("mlp.0.weight"), &[mlp_hidden, n_state]);
            push_tensor_f32_logical(&mut b, &p("mlp.0.bias"), &[mlp_hidden]);
            push_tensor_f32_logical(&mut b, &p("mlp.2.weight"), &[n_state, mlp_hidden]);
            push_tensor_f32_logical(&mut b, &p("mlp.2.bias"), &[n_state]);
        }

        b
    }

    /// Memoised `~1.7 MB` synthetic model blob (built once, shared by every
    /// test that needs a loadable model — see [`build_full_synthetic_model`]).
    pub(super) fn synthetic_model_bytes() -> &'static [u8] {
        static BLOB: OnceLock<Vec<u8>> = OnceLock::new();
        BLOB.get_or_init(build_full_synthetic_model)
    }

    /// Emit one f32 tensor whose **logical** (row-major / PyTorch) shape is
    /// `logical_shape`, with all-zero data. The ggml file stores dims in
    /// reversed (`ne[0]` = fastest axis) order and the parser reverses them on
    /// read, so we write `logical_shape` reversed; the parser then recovers
    /// exactly `logical_shape`, which is what the encoder/decoder loaders
    /// assert against.
    fn push_tensor_f32_logical(bytes: &mut Vec<u8>, name: &str, logical_shape: &[usize]) {
        let n_dims = logical_shape.len();
        bytes.extend_from_slice(&(n_dims as i32).to_le_bytes());
        bytes.extend_from_slice(&(name.len() as i32).to_le_bytes());
        bytes.extend_from_slice(&0i32.to_le_bytes()); // ttype = f32
        // ggml ne order = reverse of logical row-major shape.
        for &d in logical_shape.iter().rev() {
            bytes.extend_from_slice(&(d as i32).to_le_bytes());
        }
        bytes.extend_from_slice(name.as_bytes());
        let n_elements: usize = logical_shape.iter().product();
        bytes.extend(std::iter::repeat_n(0u8, n_elements * 4));
    }

    fn write_file(dir: &Path, name: &str, contents: &[u8]) -> PathBuf {
        let path = dir.join(name);
        let mut f = std::fs::File::create(&path).expect("create file");
        f.write_all(contents).expect("write file");
        path
    }

    // ─────────────────────────────────────────────────────────────────────
    // resolve_model
    // ─────────────────────────────────────────────────────────────────────

    #[test]
    fn release_package_specs_are_only_bare_sentinels() {
        for spec in ["", "   ", "default", "DEFAULT", "large-v3-turbo"] {
            assert!(is_release_package_spec(spec), "expected sentinel: {spec:?}");
        }
        for spec in [
            "./default",
            "/models/default",
            "ggml-large-v3-turbo.bin",
            "tiny.en",
        ] {
            assert!(
                !is_release_package_spec(spec),
                "explicit path or custom name must not be a sentinel: {spec:?}"
            );
        }
    }

    #[test]
    fn resolve_model_existing_path_is_canonicalized() {
        let dir = TempDir::new("path");
        let mut valid = Vec::new();
        push_valid_header(&mut valid, 1);
        let path = write_file(dir.path(), "default", &valid);
        // Even a release-sentinel basename remains a custom model when the
        // caller supplies an explicit absolute path.
        let resolved = resolve_model(path.to_str().expect("utf8")).expect("resolve");
        assert_eq!(resolved, path.canonicalize().expect("canon"));
        assert!(native_model_available(path.to_str().expect("utf8")));
    }

    #[test]
    fn resolve_in_dirs_precedence_first_match_wins() {
        let high = TempDir::new("hi");
        let low = TempDir::new("lo");
        let mut valid = Vec::new();
        push_valid_header(&mut valid, 1);
        // Same short name present in both dirs; the first dir must win.
        let hi_path = write_file(high.path(), "ggml-base.bin", &valid);
        let _lo_path = write_file(low.path(), "ggml-base.bin", &valid);

        let dirs = vec![high.path().to_path_buf(), low.path().to_path_buf()];
        let resolved = resolve_model_in_dirs("base", &dirs).expect("resolve");
        assert_eq!(resolved, hi_path.canonicalize().expect("canon"));

        // Reversed order resolves to the other dir.
        let dirs_rev = vec![low.path().to_path_buf(), high.path().to_path_buf()];
        let resolved_rev = resolve_model_in_dirs("base", &dirs_rev).expect("resolve");
        assert_eq!(resolved_rev, _lo_path.canonicalize().expect("canon"));
    }

    #[test]
    fn resolve_in_dirs_falls_through_to_later_dir() {
        let empty = TempDir::new("empty");
        let real = TempDir::new("real");
        let mut valid = Vec::new();
        push_valid_header(&mut valid, 1);
        let path = write_file(real.path(), "ggml-small.bin", &valid);
        let dirs = vec![empty.path().to_path_buf(), real.path().to_path_buf()];
        let resolved = resolve_model_in_dirs("small", &dirs).expect("resolve");
        assert_eq!(resolved, path.canonicalize().expect("canon"));
    }

    #[test]
    fn resolve_in_dirs_skips_corrupt_higher_precedence_candidate() {
        let corrupt = TempDir::new("corrupt");
        let valid_dir = TempDir::new("valid");
        write_file(corrupt.path(), "ggml-small.bin", b"not a ggml model");
        let mut valid = Vec::new();
        push_valid_header(&mut valid, 1);
        let expected = write_file(valid_dir.path(), "ggml-small.bin", &valid);

        let dirs = vec![corrupt.path().to_path_buf(), valid_dir.path().to_path_buf()];
        let resolved = resolve_model_in_dirs("small", &dirs).expect("resolve valid fallback");
        assert_eq!(resolved, expected.canonicalize().expect("canon"));
    }

    #[test]
    fn resolve_model_rejects_explicit_corrupt_file() {
        let dir = TempDir::new("explicit_corrupt");
        let path = write_file(dir.path(), "ggml-tiny.en.bin", b"not a ggml model");
        let error = resolve_model(path.to_str().expect("utf8")).expect_err("reject corrupt model");
        assert!(matches!(error, FwError::InvalidRequest(_)));
    }

    #[test]
    fn resolve_miss_error_lists_dirs_and_filename() {
        let a = TempDir::new("a");
        let b = TempDir::new("b");
        let dirs = vec![a.path().to_path_buf(), b.path().to_path_buf()];
        let err = resolve_model_in_dirs("large-v3-turbo", &dirs).expect_err("should miss");
        let msg = err.to_string();
        assert!(
            msg.contains("ggml-large-v3-turbo.bin"),
            "names expected file: {msg}"
        );
        assert!(
            msg.contains(&a.path().display().to_string()),
            "lists first dir: {msg}"
        );
        assert!(
            msg.contains(&b.path().display().to_string()),
            "lists second dir: {msg}"
        );
        assert!(matches!(err, FwError::InvalidRequest(_)));

        // The command offered installs the model that was asked for.
        for (spec, command) in [
            ("tiny", "`fw pull tiny`."),
            ("tiny.en", "`fw pull tiny-en`."),
            ("base", "`fw pull whisper` and use the default model."),
        ] {
            let err = resolve_model_in_dirs(spec, &dirs).expect_err("should miss");
            assert!(err.to_string().contains(command), "{spec}: {err}");
        }
    }

    #[test]
    fn resolve_model_uses_env_search_dirs() {
        // Reads process env via model_search_dirs(); serialize against other
        // env-sensitive tests. We don't mutate env, so we just assert behavior
        // is consistent with find_model_file (same search list).
        let _guard = ENV_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        // A name almost certainly absent everywhere resolves to an error, not
        // a panic, and the error enumerates the live search dirs.
        let err = resolve_model("definitely-not-a-real-model-xyz").expect_err("miss");
        let msg = err.to_string();
        assert!(msg.contains("ggml-definitely-not-a-real-model-xyz.bin"));
    }

    // ─────────────────────────────────────────────────────────────────────
    // native_model_available  (header sniff)
    // ─────────────────────────────────────────────────────────────────────

    #[test]
    fn available_false_for_missing_model() {
        let _guard = ENV_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!native_model_available("no-such-model-zzz"));
    }

    #[test]
    fn available_false_for_bad_magic() {
        let dir = TempDir::new("badmagic");
        // 48 bytes but wrong magic.
        let mut bytes = vec![0u8; HEADER_SNIFF_LEN];
        bytes[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        let path = write_file(dir.path(), "ggml-x.bin", &bytes);
        assert!(!native_model_available(path.to_str().expect("utf8")));
    }

    #[test]
    fn available_false_for_short_file() {
        let dir = TempDir::new("short");
        // Fewer than 48 bytes => read_exact fails.
        let path = write_file(dir.path(), "ggml-x.bin", b"ggml-too-short");
        assert!(!native_model_available(path.to_str().expect("utf8")));
    }

    #[test]
    fn quantized_headers_are_available_and_resolve_by_path_and_short_name() {
        let dir = TempDir::new("quant");
        let dirs = vec![dir.path().to_path_buf()];
        for version in [0, 1, 2] {
            for base in [2, 3, 7, 8, 9, 10, 11, 12, 13, 14] {
                let ftype = version * 1000 + base;
                let mut bytes = Vec::new();
                push_valid_header(&mut bytes, ftype);
                let path = write_file(dir.path(), "ggml-x.bin", &bytes);
                let expected = path.canonicalize().expect("canonical path");
                let spec = path.to_str().expect("utf8");
                assert!(native_model_available(spec), "ftype {ftype}");
                assert_eq!(
                    resolve_model(spec).expect("explicit quantized path"),
                    expected
                );
                assert_eq!(
                    resolve_model_in_dirs("x", &dirs).expect("quantized short name"),
                    expected
                );
            }
        }
    }

    #[test]
    fn unsupported_model_headers_are_unavailable_and_never_resolve() {
        let dir = TempDir::new("unsupported_quant");
        let dirs = vec![dir.path().to_path_buf()];
        for ftype in [4, 5, 6, 15, 2015, -993, -1000, -1999, i32::MIN, i32::MAX] {
            let mut bytes = Vec::new();
            push_valid_header(&mut bytes, ftype);
            let path = write_file(dir.path(), "ggml-x.bin", &bytes);
            let spec = path.to_str().expect("utf8");
            assert!(!native_model_available(spec), "ftype {ftype}");
            assert!(matches!(
                resolve_model(spec),
                Err(FwError::InvalidRequest(_))
            ));
            assert!(matches!(
                resolve_model_in_dirs("x", &dirs),
                Err(FwError::InvalidRequest(_))
            ));
        }
    }

    #[test]
    fn available_true_for_crafted_valid_header() {
        let dir = TempDir::new("valid");
        let mut bytes = Vec::new();
        push_valid_header(&mut bytes, 1); // ftype 1 = f16, supported.
        // Pad past 48 bytes to be realistic; only the header is sniffed.
        bytes.extend_from_slice(&[0u8; 16]);
        let path = write_file(dir.path(), "ggml-x.bin", &bytes);
        assert!(native_model_available(path.to_str().expect("utf8")));

        // ftype 0 (f32) is also valid.
        let mut bytes0 = Vec::new();
        push_valid_header(&mut bytes0, 0);
        let path0 = write_file(dir.path(), "ggml-y.bin", &bytes0);
        assert!(native_model_available(path0.to_str().expect("utf8")));
    }

    // ─────────────────────────────────────────────────────────────────────
    // default_model_spec / default_threads
    // ─────────────────────────────────────────────────────────────────────

    #[test]
    fn default_model_spec_reflects_env() {
        let _guard = ENV_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        // We can't mutate env (forbidden unsafe under edition 2024), so assert
        // the documented mapping for the ambient value: Some(non-empty) or None.
        match std::env::var("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL") {
            Ok(v) if !v.is_empty() => assert_eq!(default_model_spec(), Some(v)),
            _ => assert_eq!(default_model_spec(), None),
        }
    }

    #[test]
    fn default_threads_in_bounds() {
        // The width of the pool a run leases when neither `--threads` nor
        // RAYON_NUM_THREADS is set: at least one worker, never more workers
        // than the host can run. The old `1..=32` bound predated sizing
        // high-core hosts by physical cores (64 on a 64-core/128-thread host,
        // the width the --threads ledger row records for an unset flag).
        let host = host_parallelism();
        let n = default_threads();
        assert!((1..=host).contains(&n), "threads {n} must be 1..={host}");
    }

    #[test]
    fn default_threads_follow_the_documented_host_shapes() {
        // (logical CPUs, physical cores, pool width). Pure function of the
        // shape, so every host checks the high-core rows, not just big ones.
        let shapes: [(usize, Option<usize>, usize); 12] = [
            (0, None, 1),
            (1, Some(1), 1),
            (8, Some(4), 8),
            (32, Some(16), 32),
            (32, None, 32),
            // Above 32 logical: physical cores, never below 32.
            (48, Some(24), 32),
            (64, Some(32), 32),
            (96, Some(96), 96),
            (128, Some(64), 64),
            (256, Some(128), 128),
            // SMT layout unreadable: logical parallelism.
            (128, None, 128),
            // A stale physical-core count cannot exceed current capacity.
            (48, Some(128), 48),
        ];
        for (host, physical, want) in shapes {
            assert_eq!(
                default_threads_for(host, || physical),
                want,
                "default threads for {host} logical / {physical:?} physical"
            );
        }
        let queried = std::cell::Cell::new(false);
        let _ = default_threads_for(16, || {
            queried.set(true);
            Some(8)
        });
        assert!(
            !queried.get(),
            "hosts with at most 32 logical CPUs must not read the SMT layout"
        );
    }

    // ─────────────────────────────────────────────────────────────────────
    // Compute pool bound (bd-threads-flag-unbounded-f4pq)
    // ─────────────────────────────────────────────────────────────────────

    #[test]
    fn effective_compute_threads_prefers_the_request() {
        assert_eq!(effective_compute_threads(Some(3)), 3.min(usable_cpus()));
        assert_eq!(effective_compute_threads(Some(1)), 1);
        // 0 is not a pool: it falls back like an absent request.
        assert!(effective_compute_threads(Some(0)) >= 1);
        assert!(effective_compute_threads(None) >= 1);
    }

    /// bd-threads-unclamped-pools-never-retired-7kuk: a request wider than
    /// the CPUs this process may use computes on that many CPUs.
    #[test]
    fn a_requested_width_beyond_the_usable_cpus_is_clamped_to_them() {
        let usable = usable_cpus();
        assert_eq!(effective_compute_threads(Some(usable + 5)), usable);
        assert_eq!(effective_compute_threads(Some(512 * 1024)), usable);
        assert_eq!(effective_compute_threads(Some(usable)), usable);
        assert_eq!(
            ComputeThreadsClamp::for_request(512, 14),
            Some(ComputeThreadsClamp {
                requested: 512,
                effective: 14
            })
        );
        assert_eq!(ComputeThreadsClamp::for_request(14, 14), None);
        assert_eq!(ComputeThreadsClamp::for_request(3, 14), None);
        assert_eq!(
            ComputeThreadsClamp::for_request(512, 14).map(|clamp| clamp.warning()),
            Some(
                "--threads 512 exceeds the 14 CPUs this process may use; computing on 14 threads"
                    .to_owned()
            )
        );
    }

    #[test]
    fn compute_width_resolution_bounds_environment_and_default_sources() {
        let largest = usize::MAX.to_string();
        for (requested, environment, default, expected) in [
            (Some(2), Some("99"), 5, 2),
            (Some(usize::MAX), Some("1"), 5, 8),
            (None, Some(largest.as_str()), 5, 8),
            (None, Some(" 12 "), 5, 8),
            (Some(0), Some("3"), 5, 3),
            (None, Some("0"), 5, 5),
            (None, Some("invalid"), 5, 5),
            (None, None, usize::MAX, 8),
            (None, None, 0, 1),
        ] {
            assert_eq!(
                resolve_compute_threads(requested, environment, 8, || default),
                expected,
                "request={requested:?}, environment={environment:?}, default={default}",
            );
        }
        assert_eq!(bounded_compute_threads(usize::MAX, 0), 1);
        assert_eq!(bounded_compute_threads(0, 8), 1);
        assert_eq!(
            resolve_compute_threads(Some(3), Some("4"), 8, || {
                panic!("an explicit width must not probe the default")
            }),
            3,
        );
    }

    #[test]
    fn direct_compute_pool_entry_clamps_before_building_workers() {
        let width = with_compute_threads(usize::MAX, rayon::current_num_threads)
            .expect("an oversized direct request must use available CPUs");
        assert_eq!(width, usable_cpus());
        let width = with_compute_threads(0, rayon::current_num_threads)
            .expect("zero keeps the direct entry's single-worker behavior");
        assert_eq!(width, 1);
    }

    /// Distinct OS threads that ran the items of a parallel loop.
    fn worker_threads_of_a_parallel_loop() -> std::collections::BTreeSet<String> {
        use rayon::prelude::*;
        (0..256)
            .into_par_iter()
            .map(|_| {
                std::thread::sleep(std::time::Duration::from_micros(200));
                format!("{:?}", std::thread::current().id())
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect()
    }

    /// Inside a sized run every rayon pool the engine reaches — the rayon
    /// calls themselves, FrankenTorch-style `current_num_threads` sizing and
    /// the pooled band splits — is exactly `threads` wide.
    #[test]
    fn with_compute_threads_sizes_every_pool_the_run_reaches() {
        let expected = 3.min(usable_cpus());
        let (width, loop_threads, band_threads) = with_compute_threads(3, || {
            let band_threads: std::collections::BTreeSet<String> = plat::scope(|s| {
                let handles: Vec<_> = (0..12)
                    .map(|_| {
                        s.spawn(|| {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                            format!("{:?}", std::thread::current().id())
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            (
                rayon::current_num_threads(),
                worker_threads_of_a_parallel_loop(),
                band_threads,
            )
        })
        .expect("compute pool");
        assert_eq!(width, expected);
        assert!(
            loop_threads.len() <= expected,
            "loop ran on {} threads",
            loop_threads.len()
        );
        assert!(
            band_threads.len() <= expected,
            "bands ran on {} threads",
            band_threads.len()
        );
    }

    /// A nested engine call (the model load inside a backend run, a parallel
    /// range) inherits the enclosing run's pool instead of picking its own.
    #[test]
    fn nested_with_compute_threads_inherits_the_enclosing_run() {
        let inner = with_compute_threads(2, || {
            with_compute_threads(7, rayon::current_num_threads).expect("nested")
        })
        .expect("outer");
        assert_eq!(inner, 2.min(usable_cpus()));
    }

    #[test]
    fn compute_device_policy_reaches_every_worker_and_pooled_band() {
        let width = 3.min(usable_cpus());
        let (workers, bands) = with_compute_policy(width, ComputeDevicePolicy::CpuOnly, || {
            let workers = rayon::broadcast(|_| current_compute_device_policy());
            let bands = plat::scope(|scope| {
                let handles: Vec<_> = (0..8)
                    .map(|_| scope.spawn(current_compute_device_policy))
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().unwrap())
                    .collect::<Vec<_>>()
            });
            (workers, bands)
        })
        .unwrap();
        assert_eq!(workers.len(), width);
        assert_eq!(workers, vec![ComputeDevicePolicy::CpuOnly; width]);
        assert_eq!(bands, vec![ComputeDevicePolicy::CpuOnly; 8]);
        assert_eq!(current_compute_device_policy(), ComputeDevicePolicy::Auto);
    }

    #[test]
    fn pipelined_helper_inherits_cpu_only_through_the_runs_pool() {
        let observed = with_compute_policy(1, ComputeDevicePolicy::CpuOnly, || {
            let pool = current_compute_pool().expect("current pool");
            let (send, receive) = std::sync::mpsc::channel();
            let helper = std::thread::spawn(move || {
                send.send(pool.install(current_compute_device_policy))
                    .unwrap();
            });
            let observed = recv_helping_pool(&receive).unwrap();
            helper.join().unwrap();
            observed
        })
        .unwrap();
        assert_eq!(observed, ComputeDevicePolicy::CpuOnly);
    }

    #[test]
    fn capped_load_pool_preserves_permission_and_nested_worker_budget() {
        for policy in [ComputeDevicePolicy::Auto, ComputeDevicePolicy::CpuOnly] {
            with_compute_policy(2, policy, || {
                let outer_width = rayon::current_num_threads();
                with_compute_worker_cap(1, || {
                    assert!(current_compute_pool().is_some());
                    assert_eq!(rayon::current_num_threads(), 1);
                    assert_eq!(current_compute_device_policy(), policy);
                    with_compute_threads(usize::MAX, || {
                        assert_eq!(rayon::current_num_threads(), 1);
                        assert_eq!(current_compute_device_policy(), policy);
                    })
                    .unwrap();
                })
                .unwrap();
                with_compute_worker_cap(usize::MAX, || {
                    assert_eq!(rayon::current_num_threads(), outer_width);
                    assert_eq!(current_compute_device_policy(), policy);
                })
                .unwrap();
                assert_eq!(rayon::current_num_threads(), outer_width);
                assert_eq!(current_compute_device_policy(), policy);
            })
            .unwrap();
        }
    }

    #[test]
    fn nested_compute_policy_can_tighten_without_relaxing_or_leaking() {
        with_compute_policy(2, ComputeDevicePolicy::Auto, || {
            let outer_id = COMPUTE_POOL_ID.with(std::cell::Cell::get);
            let outer_width = rayon::current_num_threads();
            with_compute_policy(usize::MAX, ComputeDevicePolicy::CpuOnly, || {
                let inner_id = COMPUTE_POOL_ID.with(std::cell::Cell::get);
                assert_ne!(inner_id, outer_id);
                assert_eq!(rayon::current_num_threads(), outer_width);
                assert_eq!(
                    current_compute_device_policy(),
                    ComputeDevicePolicy::CpuOnly
                );
                with_compute_threads(1, || {
                    assert_eq!(COMPUTE_POOL_ID.with(std::cell::Cell::get), inner_id);
                    assert_eq!(
                        current_compute_device_policy(),
                        ComputeDevicePolicy::CpuOnly
                    );
                    assert!(
                        rayon::broadcast(|_| !current_compute_device_policy().allows_gpu())
                            .into_iter()
                            .all(|cpu_only| cpu_only)
                    );
                })
                .unwrap();
            })
            .unwrap();
            assert_eq!(COMPUTE_POOL_ID.with(std::cell::Cell::get), outer_id);
            assert_eq!(current_compute_device_policy(), ComputeDevicePolicy::Auto);
        })
        .unwrap();
        assert_eq!(current_compute_device_policy(), ComputeDevicePolicy::Auto);
    }

    #[test]
    fn concurrent_device_policies_keep_disjoint_immutable_workers() {
        let barrier = std::sync::Barrier::new(2);
        let run = |policy| {
            with_compute_policy(2, policy, || {
                barrier.wait();
                let workers = rayon::broadcast(|_| {
                    (std::thread::current().id(), current_compute_device_policy())
                });
                barrier.wait();
                workers
            })
            .unwrap()
        };
        let (auto, cpu) = std::thread::scope(|scope| {
            let auto = scope.spawn(|| run(ComputeDevicePolicy::Auto));
            let cpu = scope.spawn(|| run(ComputeDevicePolicy::CpuOnly));
            (auto.join().unwrap(), cpu.join().unwrap())
        });
        assert!(
            auto.iter()
                .all(|(_, policy)| *policy == ComputeDevicePolicy::Auto)
        );
        assert!(
            cpu.iter()
                .all(|(_, policy)| *policy == ComputeDevicePolicy::CpuOnly)
        );
        assert!(
            auto.iter()
                .all(|(id, _)| cpu.iter().all(|(other, _)| id != other))
        );
    }

    #[test]
    fn cpu_only_declines_gpu_before_running_a_device_probe() {
        let probes = std::sync::atomic::AtomicUsize::new(0);
        let probe = || {
            probes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        };
        let allowed = with_compute_policy(2, ComputeDevicePolicy::CpuOnly, || {
            rayon::broadcast(|_| gpu_available_for_run(probe))
        })
        .unwrap();
        assert!(allowed.into_iter().all(|allowed| !allowed));
        assert_eq!(probes.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert!(
            with_compute_policy(1, ComputeDevicePolicy::Auto, || {
                gpu_available_for_run(probe)
            })
            .unwrap()
        );
        assert_eq!(probes.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn panicking_cpu_only_run_does_not_change_the_next_runs_policy() {
        let failed = std::panic::catch_unwind(|| {
            let _ = with_compute_policy(1, ComputeDevicePolicy::CpuOnly, || {
                panic!("abort a CPU-only run")
            });
        });
        assert!(failed.is_err());
        assert_eq!(current_compute_device_policy(), ComputeDevicePolicy::Auto);
        let next = with_compute_policy(1, ComputeDevicePolicy::Auto, current_compute_device_policy)
            .unwrap();
        assert_eq!(next, ComputeDevicePolicy::Auto);
    }

    #[test]
    fn compute_pool_reuse_matches_policy_without_expanding_idle_retention() {
        let mut cache = ComputePoolCache::default();
        let (auto, pool) = cache
            .lease(1, ComputeDevicePolicy::Auto, build_test_pool)
            .unwrap();
        assert_eq!(
            pool.install(current_compute_device_policy),
            ComputeDevicePolicy::Auto
        );
        drop(pool);
        cache.release(auto, 1);
        let (cpu, pool) = cache
            .lease(1, ComputeDevicePolicy::CpuOnly, build_test_pool)
            .unwrap();
        assert_ne!(cpu, auto, "a pool cannot change its workers' policy");
        assert_eq!(
            pool.install(current_compute_device_policy),
            ComputeDevicePolicy::CpuOnly
        );
        drop(pool);
        cache.release(cpu, 1);
        assert!(cache.pool(auto).is_none());
        assert_eq!(cache.pools.len(), 1);
        let (same_cpu, pool) = cache
            .lease(1, ComputeDevicePolicy::CpuOnly, |_, _, _| {
                panic!("matching policy must reuse its idle pool")
            })
            .unwrap();
        assert_eq!(same_cpu, cpu);
        drop(pool);
        let (auto, pool) = cache
            .lease(1, ComputeDevicePolicy::Auto, build_test_pool)
            .unwrap();
        assert_ne!(auto, cpu);
        drop(pool);
        cache.release(auto, 1);
        assert!(
            cache.pool(cpu).is_some(),
            "the CPU-only pool is still leased"
        );
        cache.release(cpu, 1);
        assert_eq!(cache.idle[&1], [cpu]);
        assert_eq!(cache.pools.len(), 1);
    }

    /// Repeated runs of one width (a batch's inputs) reuse the same workers
    /// rather than building a pool per run. A local cache makes the identity
    /// assertion independent of other tests' retirement and host CPU clamps.
    #[test]
    fn repeated_runs_of_one_width_reuse_the_same_workers() {
        let mut cache = ComputePoolCache::default();
        let mut all = std::collections::BTreeSet::new();
        let mut first_id = None;
        for _ in 0..4 {
            let (id, pool) = cache
                .lease(2, ComputeDevicePolicy::Auto, build_test_pool)
                .expect("compute pool");
            assert_eq!(id, *first_id.get_or_insert(id));
            let threads = pool.install(worker_threads_of_a_parallel_loop);
            assert!(threads.len() <= 2);
            all.extend(threads);
            drop(pool);
            cache.release(id, 2);
        }
        assert!(all.len() <= 2, "four runs used {} workers", all.len());
        assert!(cache.retired.is_empty());
    }

    fn build_test_pool(
        _id: usize,
        width: usize,
        policy: ComputeDevicePolicy,
    ) -> FwResult<rayon::ThreadPool> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(width)
            .start_handler(move |_| COMPUTE_DEVICE_POLICY.with(|cell| cell.set(policy)))
            .build()
            .map_err(|e| FwError::Io(std::io::Error::other(e.to_string())))
    }

    /// bd-threads-unclamped-pools-never-retired-7kuk: runs of more widths
    /// than `MAX_LIVE_COMPUTE_POOL_WIDTHS` retire the least recently used
    /// idle widths (their pools are dropped), never a leased pool, and a
    /// width still cached is reused rather than rebuilt.
    #[test]
    fn compute_pool_cache_retires_least_recently_used_idle_widths_never_a_leased_pool() {
        let mut cache = ComputePoolCache::default();
        let (held, held_pool) = cache
            .lease(1, ComputeDevicePolicy::Auto, build_test_pool)
            .expect("lease width 1");
        let mut dropped = std::collections::BTreeMap::new();
        for width in 2..=7 {
            let (id, pool) = cache
                .lease(width, ComputeDevicePolicy::Auto, build_test_pool)
                .expect("lease");
            dropped.insert(width, Arc::downgrade(&pool));
            drop(pool);
            cache.release(id, width);
            assert!(
                cache.last_used.len() <= MAX_LIVE_COMPUTE_POOL_WIDTHS,
                "{} live widths after width {width}",
                cache.last_used.len()
            );
        }
        // The held width plus the three most recently used idle widths.
        let live: std::collections::BTreeSet<usize> = cache.last_used.keys().copied().collect();
        assert_eq!(live, [1, 5, 6, 7].into_iter().collect());
        for width in 2..=4 {
            assert!(
                dropped[&width].upgrade().is_none(),
                "retired width {width} still has a pool"
            );
            assert_eq!(cache.retired.get(&width), Some(&1));
        }
        for width in 5..=7 {
            assert!(
                dropped[&width].upgrade().is_some(),
                "width {width} was retired"
            );
        }
        // The leased pool, the least recently used of all, was never retired
        // and still computes.
        assert!(cache.pool(held).is_some());
        assert_eq!(held_pool.install(rayon::current_num_threads), 1);
        // A cached width is reused, not rebuilt.
        let never_build =
            |_: usize, width: usize, _: ComputeDevicePolicy| -> FwResult<rayon::ThreadPool> {
                panic!("width {width} must come from the cache")
            };
        let (six, _) = cache
            .lease(6, ComputeDevicePolicy::Auto, never_build)
            .expect("cached width 6");
        cache.release(six, 6);
        // Released, the held pool is idle and the next run of its width gets it.
        cache.release(held, 1);
        let (again, _) = cache
            .lease(1, ComputeDevicePolicy::Auto, never_build)
            .expect("cached width 1");
        assert_eq!(again, held);
    }

    #[test]
    fn compute_pool_cache_releases_a_same_width_burst_to_one_idle_pool() {
        let mut cache = ComputePoolCache::default();
        let burst: Vec<_> = (0..6)
            .map(|_| {
                cache
                    .lease(2, ComputeDevicePolicy::Auto, build_test_pool)
                    .expect("concurrent lease")
            })
            .collect();
        let weak: Vec<_> = burst.iter().map(|(_, pool)| Arc::downgrade(pool)).collect();
        let last_id = burst.last().unwrap().0;
        for (index, (id, pool)) in burst.into_iter().enumerate() {
            assert_eq!(pool.install(rayon::current_num_threads), 2);
            drop(pool);
            cache.release(id, 2);
            assert_eq!(cache.idle[&2], [id]);
            assert_eq!(cache.pools.len(), 6 - index);
            assert!(weak[..index].iter().all(|pool| pool.upgrade().is_none()));
            assert!(weak[index..].iter().all(|pool| pool.upgrade().is_some()));
        }
        assert_eq!(cache.retired.get(&2), Some(&5));
        let (reused, pool) = cache
            .lease(2, ComputeDevicePolicy::Auto, |_, _, _| {
                panic!("the retained pool must be reused")
            })
            .unwrap();
        assert_eq!(reused, last_id);
        assert_eq!(pool.install(|| 17), 17);
    }

    #[test]
    fn compute_pool_cache_contracts_after_concurrent_widths_finish() {
        let mut cache = ComputePoolCache::default();
        let leases: Vec<_> = (1..=6)
            .map(|width| {
                let (id, pool) = cache
                    .lease(width, ComputeDevicePolicy::Auto, build_test_pool)
                    .unwrap();
                (width, id, pool)
            })
            .collect();
        assert_eq!(cache.last_used.len(), 6, "leased widths cannot be evicted");
        for (width, id, pool) in leases {
            assert_eq!(pool.install(rayon::current_num_threads), width);
            drop(pool);
            cache.release(id, width);
        }
        assert_eq!(cache.last_used.len(), MAX_LIVE_COMPUTE_POOL_WIDTHS);
        assert_eq!(cache.pools.len(), MAX_IDLE_COMPUTE_POOLS);
        assert_eq!(
            cache
                .last_used
                .keys()
                .copied()
                .collect::<std::collections::BTreeSet<_>>(),
            [3, 4, 5, 6].into_iter().collect(),
            "finished bursts shrink without waiting for another request",
        );
    }

    #[test]
    fn compute_pool_cache_bounds_idle_pools_even_while_each_width_is_busy() {
        let mut cache = ComputePoolCache::default();
        let mut busy = Vec::new();
        let mut idle = Vec::new();
        for width in 1..=MAX_IDLE_COMPUTE_POOLS + 1 {
            let (held, held_pool) = cache
                .lease(width, ComputeDevicePolicy::Auto, build_test_pool)
                .unwrap();
            let (released, released_pool) = cache
                .lease(width, ComputeDevicePolicy::Auto, build_test_pool)
                .unwrap();
            idle.push(Arc::downgrade(&released_pool));
            drop(released_pool);
            cache.release(released, width);
            busy.push((width, held, held_pool));
        }
        assert_eq!(
            cache.idle.values().map(Vec::len).sum::<usize>(),
            MAX_IDLE_COMPUTE_POOLS
        );
        assert!(
            idle[0].upgrade().is_none(),
            "the oldest idle sibling is retired"
        );
        assert!(idle[1..].iter().all(|pool| pool.upgrade().is_some()));
        for (width, id, pool) in busy {
            assert!(
                cache.pool(id).is_some(),
                "a busy width-{width} lease was evicted"
            );
            assert_eq!(pool.install(rayon::current_num_threads), width);
            drop(pool);
            cache.release(id, width);
        }
        assert!(cache.pools.len() <= MAX_IDLE_COMPUTE_POOLS);
        assert!(cache.last_used.len() <= MAX_LIVE_COMPUTE_POOL_WIDTHS);
    }

    #[test]
    fn retiring_an_idle_compute_pool_stops_its_workers() {
        let (exited, exits) = std::sync::mpsc::channel();
        let build = |id, width, _policy| {
            let exited = exited.clone();
            rayon::ThreadPoolBuilder::new()
                .num_threads(width)
                .exit_handler(move |_| {
                    let _ = exited.send(id);
                })
                .build()
                .map_err(|error| FwError::Io(std::io::Error::other(error.to_string())))
        };
        let mut cache = ComputePoolCache::default();
        let (first, first_pool) = cache.lease(1, ComputeDevicePolicy::Auto, build).unwrap();
        let (second, second_pool) = cache.lease(1, ComputeDevicePolicy::Auto, build).unwrap();
        assert_eq!(first_pool.install(|| 1), 1);
        assert_eq!(second_pool.install(|| 2), 2);
        drop(first_pool);
        cache.release(first, 1);
        drop(second_pool);
        cache.release(second, 1);
        assert_eq!(
            exits
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap(),
            first,
            "retirement must stop the old worker, not just hide its cache entry",
        );
        assert_eq!(cache.pool(second).unwrap().install(|| 3), 3);
    }

    /// Two runs in flight at once never share workers, so neither can steal
    /// the other's job onto its stack (where a per-forward lock such as the
    /// encoder's SDPA policy pin, held by the outer frame for a different
    /// model, could never be acquired).
    #[test]
    fn concurrent_runs_of_one_width_get_disjoint_workers() {
        let both_inside = std::sync::Barrier::new(2);
        let run = || {
            with_compute_threads(6, || {
                both_inside.wait();
                let threads = worker_threads_of_a_parallel_loop();
                both_inside.wait();
                threads
            })
            .expect("compute pool")
        };
        let (a, b) = std::thread::scope(|s| {
            let a = s.spawn(run);
            let b = s.spawn(run);
            (a.join().unwrap(), b.join().unwrap())
        });
        assert!(
            a.is_disjoint(&b),
            "concurrent runs shared workers: {a:?} vs {b:?}"
        );
    }

    // ─────────────────────────────────────────────────────────────────────
    // NativeWhisperModel cache identity + version_tag
    // ─────────────────────────────────────────────────────────────────────

    #[test]
    fn cache_returns_same_arc_then_reloads_after_drop() {
        // A concurrently running residency test would retain this model and
        // keep its `Weak` alive; serialize on the shared lifetime lock.
        let _slot = RESIDENT_SLOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = TempDir::new("cache");
        let path = write_file(dir.path(), "ggml-cache.bin", synthetic_model_bytes());

        let a = NativeWhisperModel::load(&path).expect("load a");
        let b = NativeWhisperModel::load(&path).expect("load b");
        assert!(
            Arc::ptr_eq(&a, &b),
            "two loads of the same path must share one Arc"
        );

        // The thread that hashes the file may still run: it must not keep the
        // model.
        let weak = Arc::downgrade(&a);
        drop(a);
        drop(b);
        assert!(
            weak.upgrade().is_none(),
            "all strong refs dropped => Weak must expire (memory freed)"
        );

        let c = NativeWhisperModel::load(&path).expect("reload c");
        // Fresh instance after the cache slot's Weak expired.
        assert!(weak.upgrade().is_none());
        assert_eq!(c.model_path, path.canonicalize().expect("canon"));
    }

    /// The resident cache is deliberately a SINGLE global slot
    /// (`ModelCache::resident`), so the two resident tests below evict each
    /// other's slot when the harness schedules them on concurrent threads —
    /// the bd-0ivd secondary flap (remote workers, 2026-07-22: `drop(a)` →
    /// sibling's resident load lands → `weak.upgrade()` finds the slot gone).
    /// The engine is behaving as designed; the tests assume slot exclusivity,
    /// so they serialize on this lock.
    static RESIDENT_SLOT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn resident_cache_keeps_one_model_alive_after_drop() {
        let _slot = RESIDENT_SLOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = TempDir::new("resident_cache");
        let path = write_file(dir.path(), "ggml-resident.bin", synthetic_model_bytes());

        let a = NativeWhisperModel::load_resident(&path).expect("resident load a");
        let weak = Arc::downgrade(&a);
        drop(a);

        let retained = weak
            .upgrade()
            .expect("resident cache must keep the model alive after caller drop");
        let b = NativeWhisperModel::load_resident(&path).expect("resident load b");
        assert!(
            Arc::ptr_eq(&retained, &b),
            "resident reload must return the retained Arc"
        );
    }

    #[test]
    fn batch_residency_retains_loaded_models_until_the_last_guard_drops() {
        let _slot = RESIDENT_SLOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = TempDir::new("batch_residency");
        let path = write_file(dir.path(), "ggml-batch.bin", synthetic_model_bytes());

        let outer = ModelResidency::begin();
        let inner = ModelResidency::begin();
        assert!(residency_active());
        // The only strong references are this test's and the residency's.
        let first = NativeWhisperModel::load_with_checkpoint(&path, &|| Ok(())).expect("load");
        let weak = Arc::downgrade(&first);
        drop(first);
        let second =
            NativeWhisperModel::load_with_checkpoint(&path, &|| Ok(())).expect("second load");
        assert!(
            weak.upgrade()
                .is_some_and(|kept| Arc::ptr_eq(&kept, &second)),
            "a batch reuses the resident model instead of re-parsing the file"
        );
        drop(second);
        drop(inner);
        assert!(
            weak.upgrade().is_some(),
            "a nested guard's drop must not end the outer residency"
        );
        drop(outer);
        assert!(!residency_active());
        assert!(
            weak.upgrade().is_none(),
            "the last guard releases every retained model"
        );
    }

    // This test and four more further down build packages with
    // franken_whisper's test constructors, which the embeddings' model cache
    // does not have (bd-jg7s).
    #[test]
    #[cfg(not(fw_embedding))]
    fn batch_residency_reuses_the_authenticated_release_package() {
        let _slot = RESIDENT_SLOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = TempDir::new("batch_release_package");
        let bytes = synthetic_model_bytes();
        let path = write_file(dir.path(), "ggml-batch-package.bin", bytes);
        let digest = encoder_state::hex_lower(&Sha256::digest(bytes));
        let package = crate::model_distribution::CachedWhisperPackage::from_authenticated_test_file(
            path.clone(),
            digest,
            std::fs::File::open(&path).expect("open verified generation"),
        );

        remember_release_package(&package);
        assert!(
            resident_release_package().is_none(),
            "without a guard every resolution re-authenticates"
        );
        // Control: without a guard, a run's dropped handle frees the parse
        // (the cache holds only a `Weak`), so the next run parses again.
        let unguarded =
            NativeWhisperModel::load_authenticated_with_checkpoint(&package, &|| Ok(()))
                .expect("unguarded authenticated load");
        let unguarded_weak = Arc::downgrade(&unguarded);
        drop(unguarded);
        assert!(
            unguarded_weak.upgrade().is_none(),
            "without a residency nothing keeps the authenticated model"
        );

        let residency = ModelResidency::begin();
        // A run opens the package before its load checks the bytes; the next
        // run may reuse it only after that.
        let unchecked = crate::model_distribution::CachedWhisperPackage::from_unchecked_test_file(
            path.clone(),
            "0".repeat(64),
            std::fs::File::open(&path).expect("open unverified generation"),
        );
        remember_release_package(&unchecked);
        assert!(resident_release_package().is_none());
        remember_release_package(&package);
        let reused = resident_release_package().expect("the residency keeps the package");
        assert_eq!(reused, package);
        // Each batch input drops its handle when its run ends; only the
        // residency can keep the parsed model for the next input. (Holding
        // the first handle while loading the second would get the same `Arc`
        // from the `Weak` cache with or without a residency.)
        let first = NativeWhisperModel::load_authenticated_with_checkpoint(&reused, &|| Ok(()))
            .expect("first authenticated load");
        let weak = Arc::downgrade(&first);
        drop(first);
        let second = NativeWhisperModel::load_authenticated_with_checkpoint(&reused, &|| Ok(()))
            .expect("second authenticated load");
        assert!(
            weak.upgrade()
                .is_some_and(|kept| Arc::ptr_eq(&kept, &second)),
            "one parse per batch: the residency kept the authenticated model"
        );
        drop(second);
        drop(residency);
        assert!(resident_release_package().is_none());
        assert!(
            weak.upgrade().is_none(),
            "the last guard releases the authenticated model"
        );
    }

    #[test]
    fn batch_residency_components_live_only_inside_a_residency() {
        let _slot = RESIDENT_SLOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let value = Arc::new(7_u32);
        retain_resident_component("test.batch_component", &value);
        assert!(resident_component::<u32>("test.batch_component").is_none());

        let residency = ModelResidency::begin();
        retain_resident_component("test.batch_component", &value);
        retain_resident_component("test.batch_component", &Arc::new(9_u32));
        assert_eq!(
            resident_component::<u32>("test.batch_component").as_deref(),
            Some(&7),
            "the first retained value wins"
        );
        assert!(
            resident_component::<String>("test.batch_component").is_none(),
            "a type mismatch is a miss, not a panic"
        );
        drop(residency);
        assert!(resident_component::<u32>("test.batch_component").is_none());
        assert_eq!(Arc::strong_count(&value), 1, "the residency released it");
    }

    #[test]
    fn resident_canonical_path_reuses_resident_slot_without_recanonicalizing() {
        let _slot = RESIDENT_SLOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = TempDir::new("resident_canonical");
        let path = write_file(
            dir.path(),
            "ggml-resident-canonical.bin",
            synthetic_model_bytes(),
        );
        let canonical = path.canonicalize().expect("canon");

        let a = NativeWhisperModel::load_resident(&path).expect("resident load");
        let b = NativeWhisperModel::load_resident_canonical(&canonical)
            .expect("canonical resident load");
        assert!(
            Arc::ptr_eq(&a, &b),
            "canonical resident acquire must return the existing resident Arc"
        );
        assert_eq!(b.model_path, canonical);
    }

    #[test]
    fn resident_canonical_path_rejects_relative_path() {
        assert!(
            matches!(
                NativeWhisperModel::load_resident_canonical(Path::new("ggml-relative.bin")),
                Err(FwError::InvalidRequest(_))
            ),
            "relative canonical path must be rejected as invalid request"
        );
    }

    #[test]
    fn version_tag_is_stable_and_well_formed() {
        let dir = TempDir::new("vtag");
        let path = write_file(dir.path(), "ggml-vtag.bin", synthetic_model_bytes());
        let model = NativeWhisperModel::load(&path).expect("load");

        let t1 = model.version_tag();
        let t2 = model.version_tag();
        assert_eq!(t1, t2, "version_tag must be stable across calls");

        let prefix = "fw-native-v1+sha256:";
        assert!(t1.starts_with(prefix), "got {t1}");
        let hex = &t1[prefix.len()..];
        assert_eq!(hex.len(), 12, "sha prefix must be 12 hex chars: {hex}");
        assert!(
            hex.chars().all(|c| c.is_ascii_hexdigit()),
            "non-hex in {hex}"
        );
    }

    /// bd-uuqu: a run does not wait for the hash after its last window, one
    /// bounded to a single thread starts no other, and both get the same tag.
    #[test]
    fn a_model_file_is_hashed_beside_its_load_if_a_thread_is_free() {
        let dir = TempDir::new("vtag_beside");
        let bytes = synthetic_model_bytes();
        let digest = encoder_state::hex_lower(&Sha256::digest(bytes));
        for threads in [1, 2] {
            let path = write_file(dir.path(), &format!("ggml-{threads}.bin"), bytes);
            let (has_thread, tag) = with_compute_threads(threads, || {
                let model =
                    NativeWhisperModel::load_with_checkpoint(&path, &|| Ok(())).expect("load");
                let tag = model.version_tag_with_checkpoint(&|| Ok(()));
                (model.version_hash.is_some(), tag.expect("tag"))
            })
            .expect("compute pool");
            assert_eq!(
                has_thread,
                threads > 1 && cfg!(any(unix, windows)),
                "{threads} threads"
            );
            assert_eq!(tag, format!("fw-native-v1+sha256:{}", &digest[..12]));
        }
    }

    #[test]
    fn a_dropped_model_file_reader_has_stopped_its_thread() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let ended = Arc::new(AtomicBool::new(false));
        let reader = ModelFileReader::start("fw-test-reader", {
            let ended = Arc::clone(&ended);
            move |is_stopped| {
                while !is_stopped() {
                    std::thread::yield_now();
                }
                ended.store(true, Ordering::SeqCst);
            }
        })
        .expect("thread");
        assert!(reader.is_running());
        assert!(!ended.load(Ordering::SeqCst));
        drop(reader);
        assert!(ended.load(Ordering::SeqCst));
    }

    #[test]
    fn version_tag_changes_with_file_contents() {
        let dir = TempDir::new("vtag2");
        let bytes = synthetic_model_bytes();
        let p1 = write_file(dir.path(), "ggml-one.bin", bytes);
        // A different but still-parseable model: flip one byte INSIDE the tensor
        // data. The final bytes belong to the last decoder tensor's all-zero
        // f32 payload, so mutating them keeps every name/shape valid (the parser
        // never inspects values) while changing the file's SHA-256.
        let mut mutated = bytes.to_vec();
        let len = mutated.len();
        mutated[len - 4..].copy_from_slice(&9.0f32.to_le_bytes());
        let p2 = write_file(dir.path(), "ggml-two.bin", &mutated);

        let m1 = NativeWhisperModel::load(&p1).expect("load 1");
        let m2 = NativeWhisperModel::load(&p2).expect("load 2");
        assert_ne!(
            m1.version_tag(),
            m2.version_tag(),
            "distinct file contents must hash differently"
        );
    }

    #[test]
    fn version_hash_honors_checkpoint_between_file_reads() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = TempDir::new("vtag_cancel");
        let bytes = vec![0u8; 3 * 64 * 1024];
        let path = write_file(dir.path(), "ggml-vtag-cancel.bin", &bytes);
        let checks = AtomicUsize::new(0);

        let result = version_tag_of_file(&path, &|| {
            let check = checks.fetch_add(1, Ordering::SeqCst);
            if check >= 2 {
                Err(FwError::StageTimeout {
                    stage: "backend".to_owned(),
                    budget_ms: 20,
                })
            } else {
                Ok(())
            }
        });

        assert!(matches!(result, Err(FwError::StageTimeout { .. })));
        assert_eq!(
            checks.load(Ordering::SeqCst),
            3,
            "hashing must poll again after its first 64 KiB read"
        );
    }

    #[cfg(all(unix, not(fw_embedding)))]
    #[test]
    fn authenticated_load_survives_path_replacement_without_cache_aliasing() {
        let dir = TempDir::new("authenticated_replacement");
        let original = synthetic_model_bytes();
        let path = write_file(dir.path(), "ggml-authenticated.bin", original);
        let verified_file = std::fs::File::open(&path).expect("open verified generation");
        let digest = encoder_state::hex_lower(&Sha256::digest(original));
        let package = crate::model_distribution::CachedWhisperPackage::from_authenticated_test_file(
            path.clone(),
            digest.clone(),
            verified_file,
        );

        // Replace the directory entry after authentication with another valid
        // same-sized model generation whose first mel-filter value differs.
        let mut replacement = original.to_vec();
        replacement[56..60].copy_from_slice(&1.25_f32.to_le_bytes());
        let replacement_path = write_file(dir.path(), "ggml-replacement.bin", &replacement);
        std::fs::rename(&replacement_path, &path).expect("replace cache pathname");

        let authenticated = NativeWhisperModel::load_authenticated(&package)
            .expect("load verified descriptor generation");
        let unverified = NativeWhisperModel::load(&path).expect("load replacement pathname");

        assert_eq!(authenticated.loaded().filters.data[0], 0.0);
        assert_eq!(unverified.loaded().filters.data[0], 1.25);
        assert!(!Arc::ptr_eq(&authenticated, &unverified));
        assert_eq!(
            authenticated.version_tag(),
            format!("fw-native-v1+sha256:{}", &digest[..12])
        );
        assert_ne!(authenticated.version_tag(), unverified.version_tag());
    }

    /// A release package reaches the loader unchecked, and the load checks it
    /// (bd-iej1): wrong bytes never come back as a model, even when they parse,
    /// and are named as such even when they do not.
    #[test]
    #[cfg(not(fw_embedding))]
    fn the_load_checks_a_release_package_it_gets_unchecked() {
        use crate::model_distribution::CachedWhisperPackage;

        let dir = TempDir::new("checked_by_the_load");
        let original = synthetic_model_bytes();
        let digest = encoder_state::hex_lower(&Sha256::digest(original));
        let mut other_weights = original.to_vec();
        other_weights[56..60].copy_from_slice(&1.25_f32.to_le_bytes());
        let mut no_model = original.to_vec();
        no_model[0] ^= 0xff;
        let unchecked = |name: &str, bytes: &[u8]| {
            let path = write_file(dir.path(), name, bytes);
            let file = std::fs::File::open(&path).expect("open package");
            CachedWhisperPackage::from_unchecked_test_file(path, digest.clone(), file)
        };
        let load = |package: &CachedWhisperPackage| {
            NativeWhisperModel::load_authenticated_with_checkpoint(package, &|| Ok(()))
        };

        for threads in [1, 2] {
            let run = |name: &str, bytes: &[u8]| {
                let package = unchecked(&format!("{threads}-{name}"), bytes);
                with_compute_threads(threads, || {
                    let loaded = load(&package).map(|model| model.version_tag());
                    (loaded, package.is_authenticated())
                })
                .expect("compute pool")
            };
            let (tag, checked) = run("good.bin", original);
            assert_eq!(
                tag.expect("the package's own bytes load"),
                format!("fw-native-v1+sha256:{}", &digest[..12])
            );
            assert!(checked);
            for (name, bytes) in [("weights.bin", &other_weights), ("header.bin", &no_model)] {
                let (loaded, checked) = run(name, bytes);
                assert!(
                    matches!(loaded, Err(FwError::MissingArtifact(_))),
                    "{threads} threads, {name}: {loaded:?}"
                );
                assert!(!checked);
            }
        }

        // The caller's reason for stopping comes back, not the check's.
        let package = unchecked("stopped.bin", original);
        let timeout = || {
            Err(FwError::StageTimeout {
                stage: "backend".to_owned(),
                budget_ms: 20,
            })
        };
        let checked_first =
            with_compute_threads(1, || load_beside_check(&package, &timeout, || Ok(())))
                .expect("compute pool");
        assert!(matches!(checked_first, Err(FwError::StageTimeout { .. })));
        let beside = PackageCheck::start(&package).expect("check thread");
        assert!(matches!(
            beside.wait(&timeout),
            Err(FwError::StageTimeout { .. })
        ));
    }

    /// A run starts before its release package has passed the check (bd-d2k7),
    /// but wrong bytes give it neither text nor a version tag, and the next
    /// load does not get the same model.
    #[test]
    #[cfg(not(fw_embedding))]
    fn a_run_ahead_of_the_check_gets_no_text_from_a_refused_package() {
        use crate::model_distribution::CachedWhisperPackage;

        let dir = TempDir::new("ahead_of_the_check");
        let original = synthetic_model_bytes();
        let digest = encoder_state::hex_lower(&Sha256::digest(original));
        let mut other_weights = original.to_vec();
        other_weights[56..60].copy_from_slice(&1.25_f32.to_le_bytes());
        let release = |name: &str, bytes: &[u8]| {
            let path = write_file(dir.path(), name, bytes);
            let file = std::fs::File::open(&path).expect("open package");
            let package =
                CachedWhisperPackage::from_unchecked_test_file(path, digest.clone(), file);
            ResolvedWhisperModel::Release(package)
        };
        let load = |source: &ResolvedWhisperModel| {
            source
                .load_ahead_of_check(&|| Ok(()))
                .expect("both files parse")
        };
        let decoder_state = |model: &NativeWhisperModel| {
            let width = usize::try_from(model.loaded().hparams.n_text_state).expect("width");
            decoder::DecoderState::new(&model.loaded().decoder, &Mat::zeros(4, width))
        };

        with_compute_threads(2, || {
            let model = load(&release("good.bin", original));
            decoder_state(&model).expect("the package's own bytes");
            assert_eq!(
                model.version_tag(),
                format!("fw-native-v1+sha256:{}", &digest[..12])
            );

            let refused = release("weights.bin", &other_weights);
            let model = load(&refused);
            // Everybody who asks is refused, not only the first.
            for _ in 0..2 {
                let state = decoder_state(&model);
                assert!(matches!(state, Err(FwError::MissingArtifact(_))));
            }
            assert!(matches!(
                model.version_tag_with_checkpoint(&|| Ok(())),
                Err(FwError::MissingArtifact(_))
            ));
            assert_eq!(model.version_tag(), "fw-native-v1+sha256:unavailable");
            assert!(!Arc::ptr_eq(&model, &load(&refused)));
        })
        .expect("compute pool");
    }

    #[test]
    #[cfg(not(fw_embedding))]
    fn authenticated_load_rejects_an_in_place_rewrite_after_verification() {
        use std::io::{Seek as _, SeekFrom, Write as _};

        // bd-iej1: rewriting the SAME inode after authentication (no rename)
        // must not reach inference under the authenticated digest.
        let dir = TempDir::new("authenticated_in_place");
        let original = synthetic_model_bytes();
        let path = write_file(dir.path(), "ggml-in-place.bin", original);
        let verified_file = std::fs::File::open(&path).expect("open verified generation");
        let digest = encoder_state::hex_lower(&Sha256::digest(original));
        let package = crate::model_distribution::CachedWhisperPackage::from_authenticated_test_file(
            path.clone(),
            digest,
            verified_file,
        );

        // Ensure the rewrite lands on a later timestamp tick on coarse clocks.
        std::thread::sleep(std::time::Duration::from_millis(20));
        let mut writer = std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("open for in-place rewrite");
        writer.seek(SeekFrom::Start(56)).expect("seek");
        writer
            .write_all(&1.25_f32.to_le_bytes())
            .expect("rewrite filter bytes");
        writer.sync_all().expect("sync rewrite");

        let Err(error) = NativeWhisperModel::load_authenticated(&package) else {
            panic!("an in-place rewrite after authentication must fail closed");
        };
        assert!(
            error.to_string().contains("changed after verification"),
            "{error}"
        );
    }

    #[test]
    fn find_model_file_shares_resolve_search_dirs() {
        // find_model_file and resolve_model must agree for a present file.
        // Use an explicit dir via resolve_model_in_dirs to confirm the shared
        // filename mapping (ggml-{name}.bin).
        let dir = TempDir::new("share");
        let path = write_file(dir.path(), "ggml-base.bin", synthetic_model_bytes());
        let dirs = vec![dir.path().to_path_buf()];
        let resolved = resolve_model_in_dirs("base", &dirs).expect("resolve");
        assert_eq!(resolved, path.canonicalize().expect("canon"));
        assert_eq!(model_file_name("base"), "ggml-base.bin");
    }
}
