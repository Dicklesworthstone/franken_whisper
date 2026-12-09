//! Whisper text decoder forward pass with an incremental KV cache.
//!
//! This module ports whisper.cpp's `whisper_build_graph_decoder()` (see
//! `src/whisper.cpp`, the `cur = d_te[token] + d_pe[pos]` token/position
//! embedding through the final `ggml_mul_mat(d_te, cur)` logits product). It
//! computes, for a batch of one or more newly-decoded tokens appended to a
//! running self-attention KV cache, the next-token logits for the **last**
//! position only.
//!
//! # Block structure (per decoder layer)
//!
//! Mirroring whisper exactly:
//!
//! ```text
//! x = token_emb[token] + pos_emb[cache_len + i]            (input embedding)
//! for each layer:
//!     x = x + self_out( self_attn( attn_ln(x) ) )          (causal, KV cache)
//!     x = x + cross_out( cross_attn( cross_attn_ln(x) ) )  (encoder K/V, no mask)
//!     x = x + mlp( mlp_ln(x) )
//! x = decoder.ln(x)
//! logits = x[last] @ token_embedding^T                     (weight tying)
//! ```
//!
//! Self-attention: query `w+b`, key `w` (**no bias**), value `w+b`, out
//! `w+b`; Q and K are each scaled by `d_head^-0.25` (handled inside
//! [`nn::attention`]); causal over the whole cache. Cross-attention: query
//! `w+b`, key `w` (no bias), value `w+b`, out `w+b`; the cross K/V are
//! **precomputed once per audio window** from the encoder output and reused
//! across every decode step. Cross-attention is **unmasked**.
//!
//! # Logits product / weight tying — memory rationale
//!
//! The output projection ties weights with the token embedding:
//! `logits = x @ token_embedding^T`. The embedding is stored naturally as
//! `[n_vocab, n_state]` (its ggml on-disk logical shape). Pre-transposing it
//! to `[n_state, n_vocab]` for a `matmul_bias`-style `x @ w_t` would store a
//! **second** full copy of the largest tensor in the model
//! (`51864 * 384 * 4 B ≈ 80 MB` for tiny, `≈ 265 MB` for large) — pure
//! waste. Instead we keep the single `[n_vocab, n_state]` copy and compute
//! the last row's logits as
//! `logits^T = token_emb @ x_last^T` → `[n_vocab, 1]` via one
//! [`nn::matmul`], then read off the column. This is exactly whisper.cpp's
//! `ggml_mul_mat(d_te, cur)` (`d_te` is `[n_state, n_vocab]` in ggml's
//! column-fastest convention, i.e. our `[n_vocab, n_state]`), and we only
//! ever materialize logits for the **last** position, not the whole batch.
//!
//! # Cross-attention weight recording (DTW word timestamps)
//!
//! Word-level timestamps (bead bd-rjsx) align text to audio via DTW over the
//! softmaxed cross-attention weights of selected heads. [`nn::attention`]
//! does not surface those intermediate weights, so the cross path is
//! implemented **locally** in this file (`q·k^T → softmax → @v`) rather than
//! by calling [`nn::attention`]: that lets us capture the per-head
//! `[tokens, enc_frames]` softmax matrices when recording is enabled. The
//! recording is opt-in ([`DecoderState::record_cross_attn`]) and off by
//! default, so the steady-state decode path pays nothing.

#![allow(clippy::module_name_repetitions)]

use std::sync::Arc;

use rayon::prelude::*;

use ft_core::Float16;

use super::nn::{self, KvCache, WeightMat};
use super::{Mat, WhisperHParams};
use crate::error::{FwError, FwResult};

/// Layer-norm epsilon used throughout whisper (`hparams.eps = 1e-5f`).
const LN_EPS: f32 = 1e-5;

// ─────────────────────────────────────────────────────────────────────────
// Per-sub-part attribution (measurement-only; OFF unless perf spans enabled)
// ─────────────────────────────────────────────────────────────────────────

/// The decoder-step sub-parts attributed by [`forward_step`] when perf-span
/// measurement is enabled. Index order is fixed so the accumulator is a flat
/// array (no hashing on the hot path). Kept in declaration order of the step.
#[derive(Clone, Copy)]
pub enum Sub {
    /// `token_emb[token] + pos_emb` lookup/add.
    Embed = 0,
    /// Self-attention input layer-norm + the residual `x.clone()`.
    SelfLn = 1,
    /// Self-attention Q/K/V projections (the threaded `project_qkv`).
    SelfQkv = 2,
    /// Causal cache-append + scaled-dot-product self-attention.
    SelfAttn = 3,
    /// Self-attention output projection + residual add.
    SelfOut = 4,
    /// Cross-attention input layer-norm + the residual `x.clone()`.
    CrossLn = 5,
    /// Cross-attention query projection.
    CrossQ = 6,
    /// Cross-attention (q·k^T over enc_frames → softmax → @v).
    CrossAttn = 7,
    /// Cross-attention output projection + residual add.
    CrossOut = 8,
    /// MLP input layer-norm + residual `x.clone()`.
    MlpLn = 9,
    /// MLP fc + gelu + proj.
    Mlp = 10,
    /// Final pre-logits layer-norm.
    FinalLn = 11,
    /// Tied output projection (the `[n_vocab, n_state]` logits GEMV).
    Logits = 12,
}

/// Number of attributed sub-parts (= `Sub` variant count).
pub const SUB_COUNT: usize = 13;

/// Human-readable labels for [`Sub`], in index order (for report tables).
pub const SUB_LABELS: [&str; SUB_COUNT] = [
    "embed+pos",
    "self_ln+clone",
    "self_qkv_proj",
    "self_attn",
    "self_out_proj",
    "cross_ln+clone",
    "cross_q_proj",
    "cross_attn",
    "cross_out_proj",
    "mlp_ln+clone",
    "mlp_fc_gelu_proj",
    "final_ln",
    "logits_gemv",
];

thread_local! {
    /// Per-sub-part cumulative nanoseconds, summed across every [`forward_step`]
    /// call on this thread. Only written when [`super::perf_spans_enabled`] is
    /// set; otherwise the instrumentation is skipped entirely (no `Instant`).
    static SUB_NS: std::cell::RefCell<[u128; SUB_COUNT]> =
        const { std::cell::RefCell::new([0u128; SUB_COUNT]) };
}

/// Add `dt` nanoseconds to sub-part `s`'s thread-local accumulator.
#[inline]
fn sub_add(s: Sub, dt: u128) {
    SUB_NS.with(|c| c.borrow_mut()[s as usize] += dt);
}

/// Drain and return this thread's per-sub-part cumulative nanoseconds, zeroing
/// the accumulator. Measurement-only: pairs with [`forward_step`]'s perf-span
/// instrumentation so an attribution harness can read the split for a batch of
/// steps then reset between phases. Returns all-zero when measurement was off.
#[must_use]
pub fn take_sub_ns() -> [u128; SUB_COUNT] {
    SUB_NS.with(|c| {
        let mut b = c.borrow_mut();
        let out = *b;
        *b = [0u128; SUB_COUNT];
        out
    })
}

/// One worker band's cross-K/V precompute result: the band's starting layer
/// index plus its layers' `(Kcross, Vcross)` pairs, in layer order. Used to
/// reassemble [`DecoderState::new`]'s parallel layer fan-out deterministically.
type CrossKvBand = FwResult<(usize, Vec<(Mat, Mat)>)>;

/// Linear weight (in one of two representations) plus its optional bias `[out]`.
///
/// Whisper linear layers are `y = x @ W^T + b` with `W` shaped `[out, in]`.
/// Two storage strategies, chosen once at load time (see [`load_linear`]):
///
/// * **f32 path** ([`WeightMat::F32`]): the weight is pre-transposed to
///   `[in, out]` so the forward is a contiguous `x @ w_t` ([`nn::matmul_bias`]).
/// * **f16 path** ([`WeightMat::F16`]): the weight is kept f16-resident in its
///   NATURAL `[out, in]` row-major layout (the transpose is skipped entirely),
///   and the forward is a fused dequant-in-GEMV
///   ([`nn::gemv_f16_batch`]: `out[t,o] = dot(W[o,:], x[t,:]) + b[o]`). Half the
///   resident bytes and half the weight-memory traffic per token.
#[derive(Debug, Clone)]
struct Linear {
    /// Weight in f32-transposed or f16-natural form.
    w: WeightMat,
    /// Optional bias, length `out`.
    bias: Option<Vec<f32>>,
    /// Optional int8/Q8 copy of an f16 `w` (built by [`Linear::quantized`] when
    /// [`super::int8_mlp_enabled`] is on). Present ⇒ the per-token decode forward
    /// (`tq == 1`) takes the memory-halved [`nn::gemv_i8`]; `None` ⇒ f16/f32 path
    /// unchanged (bit-identical). Only the MLP up-projection (`mlp_0`) carries it;
    /// `mlp_2` stays f16 to keep the residual stream exact (see `int8_mlp_enabled`).
    w_i8: Option<nn::I8Mat>,
    /// Block-wise int8 weight for the MIXED decode GEMV ([`nn::gemv_i8w_f32a_blocked`]:
    /// block-int8 weight × f32 activation). Set for `mlp_2` (fc2): its GELU-hidden
    /// input has outliers, and even a per-row int8 WEIGHT scale (`w_i8`) is too coarse
    /// (breaks turbo); block scales (Q8_0-style) are fine enough to stay exact while
    /// still halving the bandwidth-bound weight read. Takes priority over `w_i8` in
    /// `forward`. See [`super::int8_mlp_fc2_enabled`].
    w_i8_block: Option<nn::I8BlockMat>,
    /// PACKED int4 weight (Q4_0, two nibbles/byte) for the mixed 4-bit-weight ×
    /// f32-activation GEMV ([`nn::gemv_i4_packed_f32a`]). Set only for `mlp_0`/fc1,
    /// whose GELU output absorbs the 4-bit error byte-exactly (see
    /// [`super::int4_mlp0_enabled`]); reads HALF the fc1 weight bytes of `w_i8`.
    /// Takes priority over `w_i8_block`/`w_i8` in `forward`.
    w_i4_pack: Option<nn::I4BlockMat>,
}

impl Linear {
    /// Attach an int8-quantized copy of an f16 weight for the memory-halved decode
    /// GEMV, when [`super::int8_mlp_enabled`] is on. No-op on f32/gate-off (so the
    /// forward stays bit-identical to f16). Applied only to the bandwidth-bound MLP
    /// up-projection (`mlp_0`), never `mlp_2` or the small attention projections.
    fn quantized(self) -> Self {
        self.quantize_if(super::int8_mlp_enabled())
    }

    /// Attach the int8 copy iff `enabled`. Lets attention projections gate on
    /// [`super::int8_attn_enabled`] while the MLP gates on [`super::int8_mlp_enabled`].
    fn quantize_if(mut self, enabled: bool) -> Self {
        if enabled && let WeightMat::F16 { data, out, inp } = &self.w {
            self.w_i8 = Some(nn::quantize_f16_to_i8(data, *out, *inp));
        }
        self
    }

    /// Attach a BLOCK-WISE int8 weight copy for the mixed block-int8-weight ×
    /// f32-activation GEMV, iff `enabled`. For `mlp_2`/fc2 (see `int8_mlp_fc2_enabled`).
    /// Block size 32 matches whisper.cpp's Q8_0.
    fn quantize_i8w_f32a_blocked_if(mut self, enabled: bool) -> Self {
        const BLOCK: usize = 32;
        if enabled && let WeightMat::F16 { data, out, inp } = &self.w {
            self.w_i8_block = Some(nn::quantize_f16_to_i8_blocked(data, *out, *inp, BLOCK));
        }
        self
    }

    /// Attach a PACKED int4 weight copy (Q4_0, two nibbles/byte) for the mixed
    /// 4-bit-weight × f32-activation GEMV, iff `enabled`. Reads HALF the fc1 weight
    /// bytes of the int8 path and is byte-identical to the int4 probe (the probe
    /// proved mlp_0/fc1 is 4-bit exact under GELU; this is the bandwidth win). Takes
    /// priority over `w_i8_block`/`w_i8` in `forward`. For `mlp_0`/fc1 only — its
    /// GELU output absorbs the 4-bit error (see `int4_mlp0_enabled`).
    fn quantize_i4_packed_if(mut self, enabled: bool) -> Self {
        if enabled && let WeightMat::F16 { data, out, inp } = &self.w {
            self.w_i4_pack = Some(nn::quantize_f16_to_i4_packed(data, *out, *inp));
        }
        self
    }

    /// Dequantize an f16 weight to f32 and pre-transpose to `[in, out]`, so
    /// `forward` runs the tiled f32 sgemm ([`nn::matmul_bias`]) instead of the f16
    /// batched GEMV ([`nn::gemv_f16_batch`]), iff `enabled`. For the per-window
    /// cross-K/V projections (encoder_out @ Wk/Wv, tq=1500): MEASURED 2.25× faster
    /// on turbo (`examples/cross_f16path_probe.rs`), the same win the ENCODER gets
    /// from dequant-once-to-f32. NOT bit-exact (different accumulation, max|Δ|
    /// ~6.9e-6), so gated by [`super::cross_proj_f32_enabled`] + golden-checked.
    fn dequant_to_f32_if(mut self, enabled: bool) -> Self {
        if enabled && let WeightMat::F16 { data, out, inp } = &self.w {
            let natural: Vec<f32> = data.iter().map(|h| h.to_f32()).collect();
            self.w = WeightMat::F32(transpose(&Mat::from_vec(*out, *inp, natural)));
        }
        self
    }

    /// Apply `y = x @ W^T + b` over `x` (`[tq, in]`), returning `[tq, out]`.
    fn forward(&self, x: &Mat) -> FwResult<Mat> {
        // Per-token decode (tq==1) with an int8 copy present: the memory-halved int8
        // GEMV (weights are DRAM-resident at decode time → int8 ~1.7×). Bias fuses in
        // as the f16 path adds it. Prefill (tq>1) falls through to the f16 batch.
        if x.rows == 1 {
            // mlp_0/fc1 packed-int4 mixed path (4-bit weight × f32 activation): half
            // the fc1 weight read, byte-identical to the int4 probe. Highest priority.
            if let Some(w4) = &self.w_i4_pack {
                if x.cols != w4.inp {
                    return Err(FwError::InvalidRequest(format!(
                        "Linear(i4-pack) forward: x.cols {} != in {}",
                        x.cols, w4.inp
                    )));
                }
                let mut y = nn::gemv_out_buf(w4.out);
                nn::gemv_i4_packed_f32a(w4, &x.data, self.bias.as_deref(), &mut y);
                return Ok(Mat::from_vec(1, w4.out, y));
            }
            // fc2 block-wise mixed path (int8 weight × f32 activation) takes priority.
            if let Some(wb) = &self.w_i8_block {
                if x.cols != wb.inp {
                    return Err(FwError::InvalidRequest(format!(
                        "Linear(i8-block) forward: x.cols {} != in {}",
                        x.cols, wb.inp
                    )));
                }
                let mut y = nn::gemv_out_buf(wb.out);
                nn::gemv_i8w_f32a_blocked(wb, &x.data, self.bias.as_deref(), &mut y);
                return Ok(Mat::from_vec(1, wb.out, y));
            }
            if let Some(w_i8) = &self.w_i8 {
                if x.cols != w_i8.inp {
                    return Err(FwError::InvalidRequest(format!(
                        "Linear(i8) forward: x.cols {} != in {}",
                        x.cols, w_i8.inp
                    )));
                }
                let mut y = nn::gemv_out_buf(w_i8.out);
                nn::gemv_i8(w_i8, &x.data, self.bias.as_deref(), &mut y);
                return Ok(Mat::from_vec(1, w_i8.out, y));
            }
        }
        // Prefill / multi-token (tq>1): int8 BATCHED GEMV for the pure-int8
        // linears (qkv / cross_q / self_out / cross_out, and mlp_0 when int4 is
        // off) — half the f16 batch's weight bytes, and BIT-IDENTICAL to running
        // the batch as `tq` per-token `gemv_i8` calls (same quant those linears
        // use at tq==1). Skipped when a block (`w_i8_block`) or int4 (`w_i4_pack`)
        // copy is present: fc2's BLOCK-batch was MEASURED to REGRESS the tq>1 path
        // (batching already amortizes the weight read, so int8's half-bytes edge
        // vanishes and the per-block-scale + int8→f32 overhead loses to the f16c
        // fused dot — see NEGATIVE_EVIDENCE), so those stay on the f16 batch path.
        if x.rows > 1
            && super::i8_batch_enabled()
            && self.w_i4_pack.is_none()
            && self.w_i8_block.is_none()
            && let Some(w_i8) = &self.w_i8
        {
            if x.cols != w_i8.inp {
                return Err(FwError::InvalidRequest(format!(
                    "Linear(i8-batch) forward: x.cols {} != in {}",
                    x.cols, w_i8.inp
                )));
            }
            let mut y = nn::gemv_out_buf(x.rows * w_i8.out);
            nn::gemv_i8_batch(w_i8, &x.data, x.rows, self.bias.as_deref(), &mut y);
            return Ok(Mat::from_vec(x.rows, w_i8.out, y));
        }
        match &self.w {
            WeightMat::F32(w_t) => nn::matmul_bias(x, w_t, self.bias.as_deref()),
            WeightMat::F16 { data, out, inp } => {
                if x.cols != *inp {
                    return Err(FwError::InvalidRequest(format!(
                        "Linear(f16) forward: x.cols {} != in {inp}",
                        x.cols
                    )));
                }
                let tq = x.rows;
                let mut y = nn::gemv_out_buf(tq * out);
                nn::gemv_f16_batch(data, *out, *inp, &x.data, tq, self.bias.as_deref(), &mut y);
                Ok(Mat::from_vec(tq, *out, y))
            }
            // wasm32 q8_0 lane (bd-3be3): block-resident, row-dequant
            // in-kernel; handles every tq including the single-token step
            // (the fused f16 fast paths above simply don't match this arm).
            WeightMat::Q8_0 { raw, out, inp } => {
                if x.cols != *inp {
                    return Err(FwError::InvalidRequest(format!(
                        "Linear(q8_0) forward: x.cols {} != in {inp}",
                        x.cols
                    )));
                }
                let tq = x.rows;
                let mut y = nn::gemv_out_buf(tq * out);
                let workers = nn::q8_batch_workers(*out, *inp, tq);
                nn::gemv_q8_batch_twopass(
                    raw,
                    *out,
                    *inp,
                    &x.data,
                    tq,
                    self.bias.as_deref(),
                    &mut y,
                    workers,
                );
                Ok(Mat::from_vec(tq, *out, y))
            }
        }
    }

    /// Decoder-cohort projection.  Unlike ordinary multi-token prefill, these
    /// rows are independent single-token streams and must retain the scalar
    /// decode's packed-int4 / block-int8 representation.  The batched kernels
    /// reuse each weight row across streams without changing any row's math.
    fn forward_cohort(&self, x: &Mat) -> FwResult<Mat> {
        if x.rows > 1 {
            if let Some(w4) = &self.w_i4_pack {
                if x.cols != w4.inp {
                    return Err(FwError::InvalidRequest(format!(
                        "Linear(i4-cohort) forward: x.cols {} != in {}",
                        x.cols, w4.inp
                    )));
                }
                let mut y = nn::gemv_out_buf(x.rows * w4.out);
                nn::gemv_i4_packed_f32a_batch(w4, &x.data, x.rows, self.bias.as_deref(), &mut y);
                return Ok(Mat::from_vec(x.rows, w4.out, y));
            }
            if let Some(wb) = &self.w_i8_block {
                if x.cols != wb.inp {
                    return Err(FwError::InvalidRequest(format!(
                        "Linear(i8-block-cohort) forward: x.cols {} != in {}",
                        x.cols, wb.inp
                    )));
                }
                let mut y = nn::gemv_out_buf(x.rows * wb.out);
                nn::gemv_i8w_f32a_blocked_batch(wb, &x.data, x.rows, self.bias.as_deref(), &mut y);
                return Ok(Mat::from_vec(x.rows, wb.out, y));
            }
            if let Some(w_i8) = &self.w_i8 {
                if x.cols != w_i8.inp {
                    return Err(FwError::InvalidRequest(format!(
                        "Linear(i8-cohort) forward: x.cols {} != in {}",
                        x.cols, w_i8.inp
                    )));
                }
                let mut y = nn::gemv_out_buf(x.rows * w_i8.out);
                nn::gemv_i8_cohort(w_i8, &x.data, x.rows, self.bias.as_deref(), &mut y);
                return Ok(Mat::from_vec(x.rows, w_i8.out, y));
            }
            if let WeightMat::F16 { data, out, inp } = &self.w {
                if x.cols != *inp {
                    return Err(FwError::InvalidRequest(format!(
                        "Linear(f16-cohort) forward: x.cols {} != in {inp}",
                        x.cols
                    )));
                }
                let mut y = nn::gemv_out_buf(x.rows * out);
                nn::gemv_f16_cohort(
                    data,
                    *out,
                    *inp,
                    &x.data,
                    x.rows,
                    self.bias.as_deref(),
                    &mut y,
                );
                return Ok(Mat::from_vec(x.rows, *out, y));
            }
        }
        if x.rows <= 1 {
            return self.forward(x);
        }
        let out = match &self.w {
            WeightMat::F32(w_t) => w_t.cols,
            WeightMat::F16 { out, .. } => *out,
            WeightMat::Q8_0 { out, .. } => *out,
        };
        let mut rows = Vec::with_capacity(x.rows * out);
        for row in 0..x.rows {
            let one = Mat::from_vec(1, x.cols, x.row(row).to_vec());
            rows.extend_from_slice(&self.forward(&one)?.data);
        }
        Ok(Mat::from_vec(x.rows, out, rows))
    }
}

/// Affine layer-norm parameters (`weight`, `bias`), each length `n_state`.
#[derive(Debug, Clone)]
struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

/// Default-ON gate for the fused decoder `layer_norm`-into-uninit path (kill switch
/// `FW_DECODER_FUSED_LN=0` restores `x.clone()` + in-place `layer_norm`). Mirrors the
/// encoder's `FW_ENCODER_FUSED_LN` — the per-token self/cross/mlp pre-norms each cloned
/// `x` only to overwrite every element, a redundant memcpy on the hot decode path.
fn decoder_fused_ln_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("FW_DECODER_FUSED_LN").as_deref() != Ok("0"))
}

impl LayerNorm {
    /// In-place normalize each row of `x` then apply the affine transform.
    fn apply(&self, x: &mut Mat) {
        nn::layer_norm(x, &self.w, &self.b, LN_EPS);
    }

    /// Normalize `src` into a FRESH `Mat` (affine applied), **byte-identical** to
    /// `{ let mut h = src.clone(); self.apply(&mut h); h }` but without the clone's
    /// redundant memcpy — `layer_norm_into` writes every output element from `src`
    /// into an uninit buffer (same proven kernel the encoder's `ln_into` uses).
    fn apply_into(&self, src: &Mat) -> Mat {
        if decoder_fused_ln_enabled() {
            let mut data = nn::gemv_out_buf(src.rows * src.cols);
            nn::layer_norm_into(src, &mut data, &self.w, &self.b, LN_EPS);
            Mat::from_vec(src.rows, src.cols, data)
        } else {
            let mut h = src.clone();
            nn::layer_norm(&mut h, &self.w, &self.b, LN_EPS);
            h
        }
    }
}

/// All weights of a single decoder block.
#[derive(Debug, Clone)]
struct DecoderLayer {
    attn_ln: LayerNorm,
    attn_q: Linear,
    /// Self-attention key projection — **no bias** in whisper.
    attn_k: Linear,
    attn_v: Linear,
    /// Fused `[3*n_state, n_state]` Q|K|V projection (f16 path only): lets a
    /// per-token step issue ONE GEMV instead of three. `None` on the f32 path or
    /// any shape mismatch, in which case `project_qkv` falls back to the separate
    /// concurrent projections. Built by [`fuse_qkv`]. bd-b4hp.
    attn_qkv: Option<Linear>,
    attn_out: Linear,

    cross_attn_ln: LayerNorm,
    cross_attn_q: Linear,
    /// Cross-attention key projection — **no bias** in whisper.
    cross_attn_k: Linear,
    cross_attn_v: Linear,
    cross_attn_out: Linear,

    mlp_ln: LayerNorm,
    mlp_0: Linear,
    mlp_2: Linear,
}

/// Fully-loaded decoder weights, ready for [`forward_step`].
#[derive(Debug, Clone)]
pub struct DecoderWeights {
    /// Token embedding, kept in its natural `[n_vocab, n_state]` orientation
    /// and reused for both the per-token embedding lookup and the tied output
    /// projection (the logits GEMV). See the module-level "Logits product" note
    /// for the memory rationale.
    ///
    /// Under the f16-compute switch (and an f16-stored embedding) this is held
    /// as raw f16 bits ([`WeightMat::F16`], natural `[n_vocab, n_state]`),
    /// halving the resident footprint of the model's single largest tensor:
    /// the per-token `embed_tokens` lookup dequantizes just the one row it
    /// reads, and `logits_last` runs the fused dequant-GEMV directly over the
    /// natural rows. Otherwise it is a plain f32 [`WeightMat::F32`] in the same
    /// `[n_vocab, n_state]` orientation.
    token_embedding: WeightMat,
    /// Optional int8/Q8 copy of the tied output (logits) projection, built at
    /// load only when [`super::int8_logits_enabled`] is set and the embedding is
    /// f16. When present, [`logits_last`] runs the memory-halved [`nn::gemv_i8`]
    /// instead of the f16 GEMV. `None` (the default) leaves the f16 path exactly
    /// as-is (bit-identical, conformance unchanged).
    token_embedding_i8: Option<nn::I8Mat>,
    /// Learned positional embedding `[n_text_ctx, n_state]`.
    positional_embedding: Mat,
    layers: Vec<DecoderLayer>,
    /// Final pre-logits layer norm (`decoder.ln`).
    ln: LayerNorm,

    n_state: usize,
    n_head: usize,
    n_vocab: usize,
    n_text_ctx: usize,
}

/// Pull a tensor and assert its logical shape, returning the flat f32 values.
fn tensor_shaped(
    model: &crate::native_engine::ggml::GgmlModel,
    name: &str,
    expected: &[usize],
) -> FwResult<Vec<f32>> {
    let (shape, values) = model.tensor_f32(name)?;
    if shape != expected {
        return Err(FwError::InvalidRequest(format!(
            "decoder tensor '{name}' shape {shape:?} != expected {expected:?}"
        )));
    }
    Ok(values)
}

/// Load a `[rows, cols]` matrix tensor with shape validation.
fn load_mat(
    model: &crate::native_engine::ggml::GgmlModel,
    name: &str,
    rows: usize,
    cols: usize,
) -> FwResult<Mat> {
    let values = tensor_shaped(model, name, &[rows, cols])?;
    Ok(Mat::from_vec(rows, cols, values))
}

/// Load a 1-D vector tensor (e.g. a bias) with length validation.
fn load_vec(
    model: &crate::native_engine::ggml::GgmlModel,
    name: &str,
    len: usize,
) -> FwResult<Vec<f32>> {
    tensor_shaped(model, name, &[len])
}

/// Transpose a `[rows, cols]` matrix into a fresh `[cols, rows]` matrix.
fn transpose(m: &Mat) -> Mat {
    Mat::from_vec(
        m.cols,
        m.rows,
        nn::transpose_parallel(&m.data, m.rows, m.cols),
    )
}

/// Load a whisper linear layer (`[out, in]` weight) plus an optional `[out]`
/// bias.
///
/// When the f16-compute switch ([`crate::native_engine::f16_compute_enabled`])
/// is on AND the weight tensor is stored as f16 in the file, the weight is kept
/// f16-resident in its NATURAL `[out, in]` layout (no transpose, no f32
/// materialization) for the fused dequant-GEMV path. Otherwise — switch off, or
/// an f32-stored tensor — it is dequantized/loaded and pre-transposed to
/// `[in, out]` for the contiguous-sgemm f32 path, exactly as before.
fn load_linear(
    model: &crate::native_engine::ggml::GgmlModel,
    weight_name: &str,
    bias_name: Option<&str>,
    out_dim: usize,
    in_dim: usize,
) -> FwResult<Linear> {
    let want_f16 = crate::native_engine::f16_compute_enabled()
        && model
            .tensor(weight_name)
            .is_some_and(|t| t.dtype == crate::native_engine::GgmlDType::F16);

    // wasm32 q8_0 lane (bd-3be3) + iOS (bd-n6wl): quantized decoder linears
    // stay block-resident; the general forward match dequantizes rows
    // in-kernel.
    #[cfg(any(target_arch = "wasm32", target_os = "ios"))]
    let want_q8 = in_dim.is_multiple_of(32)
        && model
            .tensor(weight_name)
            .is_some_and(|t| t.dtype == crate::native_engine::GgmlDType::Q8_0);
    #[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
    let want_q8 = false;

    let w = if want_f16 {
        // Natural [out, in] f16 bits — skip the transpose entirely. Decode the
        // raw bytes straight to f16-resident `Vec<Float16>` in one parallel pass.
        let (shape, data) = model.tensor_f16_halves(weight_name)?;
        if shape != [out_dim, in_dim] {
            return Err(FwError::InvalidRequest(format!(
                "decoder f16 tensor '{weight_name}' shape {shape:?} != expected [{out_dim}, {in_dim}]"
            )));
        }
        WeightMat::F16 {
            data,
            out: out_dim,
            inp: in_dim,
        }
    } else if want_q8 {
        let (shape, raw) = model.tensor_q8_0_raw(weight_name)?;
        if shape != [out_dim, in_dim] {
            return Err(FwError::InvalidRequest(format!(
                "decoder q8_0 tensor '{weight_name}' shape {shape:?} != expected [{out_dim}, {in_dim}]"
            )));
        }
        WeightMat::Q8_0 {
            raw,
            out: out_dim,
            inp: in_dim,
        }
    } else {
        let w = load_mat(model, weight_name, out_dim, in_dim)?; // [out, in]
        WeightMat::F32(transpose(&w)) // [in, out]
    };

    let bias = match bias_name {
        Some(name) => Some(load_vec(model, name, out_dim)?),
        None => None,
    };
    Ok(Linear {
        w,
        bias,
        w_i8: None,
        w_i8_block: None,
        w_i4_pack: None,
    })
}

/// Load the token embedding `[n_vocab, n_state]` in its NATURAL orientation
/// (no transpose — it is reused as-is for both the per-token lookup and the
/// tied logits GEMV).
///
/// Under the f16-compute switch and an f16-stored embedding, it is kept as raw
/// f16 bits ([`WeightMat::F16`]); otherwise a plain f32 [`WeightMat::F32`].
fn load_embedding(
    model: &crate::native_engine::ggml::GgmlModel,
    name: &str,
    n_vocab: usize,
    n_state: usize,
) -> FwResult<WeightMat> {
    let want_f16 = crate::native_engine::f16_compute_enabled()
        && model
            .tensor(name)
            .is_some_and(|t| t.dtype == crate::native_engine::GgmlDType::F16);
    if want_f16 {
        let (shape, data) = model.tensor_f16_halves(name)?;
        if shape != [n_vocab, n_state] {
            return Err(FwError::InvalidRequest(format!(
                "decoder f16 tensor '{name}' shape {shape:?} != expected [{n_vocab}, {n_state}]"
            )));
        }
        return Ok(WeightMat::F16 {
            data,
            out: n_vocab,
            inp: n_state,
        });
    }
    // wasm32 q8_0 lane (bd-3be3) + iOS (bd-n6wl): the tied embedding
    // dequantizes to f16 AT LOAD (one spot) so every existing lookup/logits
    // path — including the int8 head — runs unchanged. A full-f32 dequant
    // would cost 265 MB against the 4 GB ceiling; f16 halves that. The
    // q8→f16 double rounding is a numerics change owned by the lane's
    // transcript gate.
    #[cfg(any(target_arch = "wasm32", target_os = "ios"))]
    if crate::native_engine::f16_compute_enabled()
        && n_state.is_multiple_of(32)
        && model
            .tensor(name)
            .is_some_and(|t| t.dtype == crate::native_engine::GgmlDType::Q8_0)
    {
        let (shape, raw) = model.tensor_q8_0_raw(name)?;
        if shape != [n_vocab, n_state] {
            return Err(FwError::InvalidRequest(format!(
                "decoder q8_0 tensor '{name}' shape {shape:?} != expected [{n_vocab}, {n_state}]"
            )));
        }
        let mut data = Vec::with_capacity(n_vocab * n_state);
        let mut scratch = vec![0.0f32; n_state];
        for row in 0..n_vocab {
            nn::dequant_q8_row(&raw, row, n_state, &mut scratch);
            data.extend(scratch.iter().map(|&v| ft_core::Float16::from_f32(v)));
        }
        return Ok(WeightMat::F16 {
            data,
            out: n_vocab,
            inp: n_state,
        });
    }
    Ok(WeightMat::F32(load_mat(model, name, n_vocab, n_state)?))
}

/// Load a layer-norm (`weight`, `bias`), each length `n_state`.
fn load_layer_norm(
    model: &crate::native_engine::ggml::GgmlModel,
    prefix: &str,
    n_state: usize,
) -> FwResult<LayerNorm> {
    let w = load_vec(model, &format!("{prefix}.weight"), n_state)?;
    let b = load_vec(model, &format!("{prefix}.bias"), n_state)?;
    Ok(LayerNorm { w, b })
}

impl DecoderWeights {
    /// Load and pre-transpose every decoder weight from a parsed ggml model.
    ///
    /// All linear weights are transposed to `[in, out]`; the token embedding
    /// is kept `[n_vocab, n_state]`. Shapes are validated against the model's
    /// hyper-parameters, so a malformed/mismatched file is rejected here
    /// rather than corrupting the forward pass.
    ///
    /// # Errors
    /// [`FwError::InvalidRequest`] if any expected tensor is missing or has an
    /// unexpected shape; propagates [`ggml::GgmlModel::tensor_f32`] decode
    /// errors.
    pub fn from_ggml(model: &crate::native_engine::ggml::GgmlModel) -> FwResult<Self> {
        Self::from_ggml_with_checkpoint(model, &|| Ok(()))
    }

    pub(super) fn from_ggml_with_checkpoint(
        model: &crate::native_engine::ggml::GgmlModel,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Self> {
        checkpoint()?;
        let hp: WhisperHParams = model.hparams;
        let n_state = usize::try_from(hp.n_text_state)
            .map_err(|_| FwError::InvalidRequest("negative n_text_state".into()))?;
        let n_head = usize::try_from(hp.n_text_head)
            .map_err(|_| FwError::InvalidRequest("negative n_text_head".into()))?;
        let n_layer = usize::try_from(hp.n_text_layer)
            .map_err(|_| FwError::InvalidRequest("negative n_text_layer".into()))?;
        let n_vocab = usize::try_from(hp.n_vocab)
            .map_err(|_| FwError::InvalidRequest("negative n_vocab".into()))?;
        let n_text_ctx = usize::try_from(hp.n_text_ctx)
            .map_err(|_| FwError::InvalidRequest("negative n_text_ctx".into()))?;
        if n_head == 0 || !n_state.is_multiple_of(n_head) {
            return Err(FwError::InvalidRequest(format!(
                "n_text_head {n_head} must divide n_text_state {n_state}"
            )));
        }

        let token_embedding =
            load_embedding(model, "decoder.token_embedding.weight", n_vocab, n_state)?;
        // Optional int8 copy of the tied logits projection (the model's largest,
        // DRAM-bandwidth-bound tensor). Built once at load; int8_logits_enabled is
        // DEFAULT-ON (measured ~6% e2e faster than f16, transcript-identical on
        // large-v3-turbo). `FRANKEN_WHISPER_INT8_LOGITS=0` forces the exact f16 path.
        checkpoint()?;
        let token_embedding_i8 = match (&token_embedding, super::int8_logits_enabled()) {
            (WeightMat::F16 { data, out, inp }, true) => {
                Some(nn::quantize_f16_to_i8(data, *out, *inp))
            }
            _ => None,
        };
        let positional_embedding =
            load_mat(model, "decoder.positional_embedding", n_text_ctx, n_state)?;
        let ln = load_layer_norm(model, "decoder.ln", n_state)?;

        let mlp_hidden = 4 * n_state; // whisper MLP expansion factor is 4.
        // PARALLEL layer load (cc, 2026-06-29): the old serial layer loop loaded
        // each layer's weights one after another (each weight using ≤16
        // within-weight workers), leaving most cores idle — DecoderWeights::
        // from_ggml ran at ~1.5 GB/s, ~9× under the ~13.5 GB/s the parallel read
        // achieves. Spreading few layers across rayon (see the gate below) recovers
        // it (measured 1.27× on large-v3-turbo). Each layer is independent.
        let build_layer = |i: usize| -> FwResult<DecoderLayer> {
            checkpoint()?;
            let p = format!("decoder.blocks.{i}");
            let mut layer = DecoderLayer {
                attn_ln: load_layer_norm(model, &format!("{p}.attn_ln"), n_state)?,
                attn_q: load_linear(
                    model,
                    &format!("{p}.attn.query.weight"),
                    Some(&format!("{p}.attn.query.bias")),
                    n_state,
                    n_state,
                )?,
                attn_k: load_linear(
                    model,
                    &format!("{p}.attn.key.weight"),
                    None, // key has no bias
                    n_state,
                    n_state,
                )?,
                attn_v: load_linear(
                    model,
                    &format!("{p}.attn.value.weight"),
                    Some(&format!("{p}.attn.value.bias")),
                    n_state,
                    n_state,
                )?,
                attn_qkv: None, // populated below once q/k/v exist
                attn_out: load_linear(
                    model,
                    &format!("{p}.attn.out.weight"),
                    Some(&format!("{p}.attn.out.bias")),
                    n_state,
                    n_state,
                )?
                .quantize_if(super::int8_attn_out_enabled()),
                cross_attn_ln: load_layer_norm(model, &format!("{p}.cross_attn_ln"), n_state)?,
                // Cross-attn query feeds only the attention scores (softmax), never
                // the residual — safe to int8 (see `int8_attn_enabled`).
                cross_attn_q: load_linear(
                    model,
                    &format!("{p}.cross_attn.query.weight"),
                    Some(&format!("{p}.cross_attn.query.bias")),
                    n_state,
                    n_state,
                )?
                .quantize_if(super::int8_attn_enabled()),
                cross_attn_k: load_linear(
                    model,
                    &format!("{p}.cross_attn.key.weight"),
                    None, // key has no bias
                    n_state,
                    n_state,
                )?
                .dequant_to_f32_if(super::cross_proj_f32_enabled()),
                cross_attn_v: load_linear(
                    model,
                    &format!("{p}.cross_attn.value.weight"),
                    Some(&format!("{p}.cross_attn.value.bias")),
                    n_state,
                    n_state,
                )?
                .dequant_to_f32_if(super::cross_proj_f32_enabled()),
                cross_attn_out: load_linear(
                    model,
                    &format!("{p}.cross_attn.out.weight"),
                    Some(&format!("{p}.cross_attn.out.bias")),
                    n_state,
                    n_state,
                )?
                .quantize_if(super::int8_attn_out_enabled()),
                mlp_ln: load_layer_norm(model, &format!("{p}.mlp_ln"), n_state)?,
                mlp_0: load_linear(
                    model,
                    &format!("{p}.mlp.0.weight"),
                    Some(&format!("{p}.mlp.0.bias")),
                    mlp_hidden,
                    n_state,
                )?
                .quantized()
                // int4 PACKED: GELU absorbs mlp_0 error byte-exactly (proven by the
                // probe), so fc1 goes to 4-bit at HALF the int8 weight read. Overrides
                // the full-int8 path above when enabled (forward prefers w_i4_pack).
                .quantize_i4_packed_if(super::int4_mlp0_enabled()),
                // mlp_2 (down-proj) writes DIRECTLY into the residual stream. Full
                // int8 (weight+activation) broke turbo (6c4b53d) — the per-vector
                // activation scale crushed the GELU-hidden outliers. The MIXED
                // int8-weight × f32-activation path (`quantize_i8w_f32a_if`) keeps
                // the activation full-precision while still halving the (bandwidth-
                // bound) weight read; gated on `int8_mlp_fc2_enabled` (default off
                // until the golden gate clears). Off ⇒ f16, bit-identical.
                mlp_2: load_linear(
                    model,
                    &format!("{p}.mlp.2.weight"),
                    Some(&format!("{p}.mlp.2.bias")),
                    n_state,
                    mlp_hidden,
                )?
                .quantize_i8w_f32a_blocked_if(super::int8_mlp_fc2_enabled()),
            };
            layer.attn_qkv = fuse_qkv(&layer.attn_q, &layer.attn_k, &layer.attn_v)
                .map(|l| l.quantize_if(super::int8_attn_enabled()));
            Ok(layer)
        };
        // Spread the layers across rayon when there are FEW of them: each
        // `build_layer` still uses ≤16 within-weight workers (`thread::scope`), so
        // the product (n_layer × 16) must stay near the core count to avoid
        // oversubscription. ≤8 layers (turbo/tiny/base = 4) → ~64 threads, the
        // measured 1.27× win; >8 (medium 24 / large-v3 32) keeps the serial loop
        // (32×16 = 512 would thrash). Output is identical (layers independent;
        // `collect` preserves order).
        const MAX_PAR_LAYERS: usize = 8;
        // wasm32 always takes the serial arm: tensor payloads arrive through
        // a thread-confined host JS hook (see encoder::from_ggml's note), so
        // load work must not hop to rayon's Web Workers.
        let layers: Vec<DecoderLayer> =
            if n_layer <= MAX_PAR_LAYERS && cfg!(not(target_arch = "wasm32")) {
                use rayon::prelude::*;
                (0..n_layer)
                    .into_par_iter()
                    .map(build_layer)
                    .collect::<FwResult<Vec<_>>>()?
            } else {
                (0..n_layer)
                    .map(build_layer)
                    .collect::<FwResult<Vec<_>>>()?
            };

        Ok(Self {
            token_embedding,
            token_embedding_i8,
            positional_embedding,
            layers,
            ln,
            n_state,
            n_head,
            n_vocab,
            n_text_ctx,
        })
    }

    /// Number of decoder layers.
    #[must_use]
    pub fn n_layer(&self) -> usize {
        self.layers.len()
    }

    /// Number of attention heads.
    #[must_use]
    pub fn n_head(&self) -> usize {
        self.n_head
    }

    /// Hidden width.
    #[must_use]
    pub fn n_state(&self) -> usize {
        self.n_state
    }

    /// Vocabulary size (logits length).
    #[must_use]
    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    /// Maximum decode context length (KV-cache capacity).
    #[must_use]
    pub fn n_text_ctx(&self) -> usize {
        self.n_text_ctx
    }
}

/// Per-window decoder state: self-attention KV cache, precomputed cross K/V,
/// and an optional cross-attention weight recording buffer.
///
/// One [`DecoderState`] is built per audio window from that window's encoder
/// output (which fixes the cross-attention keys/values for the whole window)
/// and is then advanced token-by-token via [`forward_step`].
///
/// `Clone` is the beam-search hypothesis-fork primitive (bd-6goy): a surviving
/// beam that expands into several children needs its self-attention KV state
/// duplicated. A clone is a faithful fork — a cloned state forwards the same
/// token to bit-identical logits (pinned by `clone_forwards_identically`).
/// The window-constant cross-K/V fields are `Arc`-shared (immutable after
/// `new`), so a beam fork bumps a refcount instead of deep-copying ~18 MB of
/// cross-K/V per hypothesis — only the growing self-attention `kv` is deep-cloned
/// (bd-6goy beam perf; NEGATIVE_EVIDENCE 2026-07-23). Greedy never clones, so its
/// behavior is byte-identical (`Arc<Vec<T>>` derefs to `[T]` exactly like `Vec`).
#[derive(Debug, Clone)]
pub struct DecoderState {
    /// One self-attention KV cache per layer.
    kv: Vec<KvCache>,
    /// Per-`(layer, head)` pre-transposed cross-key head `[d_head, enc_frames]`
    /// (in `layer * n_head + head` order). The cross K/V are fixed for the
    /// whole window, so the per-step cross path's key transpose and value
    /// gather are hoisted here once at construction instead of being rebuilt
    /// every decode step (a large per-step scatter on wide models — `enc_frames`
    /// is ~1500). Byte-for-byte the per-step gather the old path produced.
    cross_kh_t: Arc<Vec<Mat>>,
    /// Per-`(layer, head)` gathered cross-value head `[enc_frames, d_head]`
    /// (in `layer * n_head + head` order). See [`Self::cross_kh_t`].
    cross_vh: Arc<Vec<Mat>>,
    /// f16 cross-attention K/V (bd-b4hp): natural cross-key `[enc_frames, d_head]`
    /// and transposed cross-value `[d_head, enc_frames]`, per `(layer, head)`.
    /// These layouts let the per-step cross path run the existing `nn::gemv_f16`
    /// (f16c fused dot) for BOTH matmuls — half the per-token K/V bandwidth of the
    /// f32 `nn::matmul` path AND no dead scores zero-init (the f32 m=1 matmul
    /// `vec![0.0; enc_frames]`s a ~1500-elt buffer per head/token). Default path;
    /// `FW_CROSS_F16=0` falls back to the f32 `cross_kh_t`/`cross_vh` above.
    cross_kh_f16: Arc<Vec<Vec<Float16>>>,
    cross_vh_f16: Arc<Vec<Vec<Float16>>>,
    /// int8/Q8 copies of `cross_kh_f16`/`cross_vh_f16` (same layout, per head),
    /// built when [`int8_cross_kv_enabled`] is on. Empty ⇒ f16 path. Halves the
    /// per-token DRAM read of the encoder K/V. See [`int8_cross_kv_enabled`].
    cross_kh_i8: Arc<Vec<nn::I8Mat>>,
    cross_vh_i8: Arc<Vec<nn::I8Mat>>,
    /// BLOCK-WISE int8 copy of `cross_vh_f16` (per head), built when
    /// [`cross_v_block_enabled`] is on. Empty ⇒ the per-row `cross_vh_i8` (or f16)
    /// V path runs. Finer enc-frames scales than `cross_vh_i8` + f32 activation via
    /// [`nn::gemv_i8w_f32a_blocked`]. See [`cross_v_block_enabled`].
    cross_vh_i8_block: Arc<Vec<nn::I8BlockMat>>,
    /// Number of tokens currently in the self-attention cache.
    len: usize,
    /// Number of encoder frames (cross-attention key/value length).
    enc_frames: usize,
    n_state: usize,
    n_head: usize,
    /// When set, [`forward_step`] records the softmaxed cross-attention
    /// weights of the most recent call into [`Self::cross_attn_weights`].
    pub record_cross_attn: bool,
    /// Optional alignment-head selection, indexed like `cross_attn_weights`.
    /// New states record every head when recording is explicitly enabled.
    recording_heads: Option<Arc<[bool]>>,
    /// Recorded cross-attention weights from the last [`forward_step`], one
    /// `[tokens, enc_frames]` matrix per `(layer, head)` in
    /// `layer * n_head + head` order. Empty unless [`Self::record_cross_attn`]
    /// was set for that call.
    cross_attn_weights: Vec<Mat>,
}

impl DecoderState {
    /// Build per-window state, precomputing cross-attention K/V for every
    /// layer from `encoder_out` (`[enc_frames, n_state]`).
    ///
    /// The cross keys are scaled by `d_head^-0.25` here (matching whisper's
    /// `whisper_build_graph_cross`, which scales `Kcross` once at precompute
    /// time); the query is scaled by the same factor at decode time, so the
    /// `q·k` product carries the full `d_head^-0.5` factor.
    ///
    /// # Errors
    /// [`FwError::InvalidRequest`] if `encoder_out` width != `n_state`;
    /// propagates projection matmul errors.
    pub fn new(w: &DecoderWeights, encoder_out: &Mat) -> FwResult<Self> {
        if encoder_out.cols != w.n_state {
            return Err(FwError::InvalidRequest(format!(
                "encoder_out width {} != decoder n_state {}",
                encoder_out.cols, w.n_state
            )));
        }
        let enc_frames = encoder_out.rows;
        let d_head = w.n_state / w.n_head;
        let k_scale = (d_head as f32).powf(-0.25);

        // Per-layer cross K/V precompute. Each layer's K/V is an independent
        // pair of `[enc_frames, n_state]` projections of the same encoder_out;
        // the per-layer arithmetic is identical to the serial loop (same
        // forward → same scale), only fanned out across layer bands. The
        // results are reassembled in layer order, so `cross_k[li]`/`cross_v[li]`
        // are bit-identical to the serial build. Threshold keeps tiny shapes
        // (and the unit-test synthetic models) serial.
        let n_layer = w.layers.len();
        let compute_layer = |li: usize| -> FwResult<(Mat, Mat)> {
            let layer = &w.layers[li];
            // Kcross = (encoder_out @ Wk^T) * d_head^-0.25  (no bias).
            let mut k = layer.cross_attn_k.forward(encoder_out)?;
            for val in &mut k.data {
                *val *= k_scale;
            }
            // Vcross = encoder_out @ Wv^T + bv.
            let v = layer.cross_attn_v.forward(encoder_out)?;
            Ok((k, v))
        };

        const PAR_THRESHOLD: usize = 1 << 16; // enc_frames*n_state per projection
        let work = enc_frames.saturating_mul(w.n_state);
        let workers = nn::worker_count();
        let mut cross_k: Vec<Mat> = Vec::with_capacity(n_layer);
        let mut cross_v: Vec<Mat> = Vec::with_capacity(n_layer);
        if n_layer < 2 || work < PAR_THRESHOLD || workers < 2 {
            for li in 0..n_layer {
                let (k, v) = compute_layer(li)?;
                cross_k.push(k);
                cross_v.push(v);
            }
        } else {
            let workers = workers.min(n_layer);
            let band = n_layer.div_ceil(workers).max(1);
            let bands: Vec<CrossKvBand> = crate::native_engine::plat::scope(|s| {
                let compute_layer = &compute_layer;
                let mut handles = Vec::new();
                let mut l0 = 0;
                while l0 < n_layer {
                    let l1 = (l0 + band).min(n_layer);
                    handles.push(s.spawn(move || -> CrossKvBand {
                        let mut local = Vec::with_capacity(l1 - l0);
                        for li in l0..l1 {
                            local.push(compute_layer(li)?);
                        }
                        Ok((l0, local))
                    }));
                    l0 = l1;
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            // Reassemble in layer order.
            let mut ordered: Vec<Option<(Mat, Mat)>> = (0..n_layer).map(|_| None).collect();
            for b in bands {
                let (l0, local) = b?;
                for (off, kv) in local.into_iter().enumerate() {
                    ordered[l0 + off] = Some(kv);
                }
            }
            for kv in ordered {
                let (k, v) = kv.expect("every layer computed");
                cross_k.push(k);
                cross_v.push(v);
            }
        }

        let kv = (0..w.layers.len())
            .map(|_| KvCache::new(w.n_text_ctx, w.n_state))
            .collect();

        // Hoist the per-head cross-key transpose ([d_head, enc_frames]) and
        // cross-value gather ([enc_frames, d_head]) out of the per-step loop:
        // the cross K/V are constant for the whole window, so building these
        // once here makes the per-step cross path a pure matmul→softmax→matmul
        // with no scatter. The gathers reproduce exactly the bytes the old
        // per-step path computed (same indexing, same order → bit-identical).
        let n_head = w.n_head;
        let d_head = w.n_state / n_head;
        let mut cross_kh_t: Vec<Mat> = Vec::with_capacity(n_layer * n_head);
        let mut cross_vh: Vec<Mat> = Vec::with_capacity(n_layer * n_head);
        // bd-b4hp f16 layouts: natural K [enc_frames, d_head] (rows = key positions,
        // for `scores = gemv_f16(K, qh)`) and transposed V [d_head, enc_frames]
        // (rows = output dims, for `out = gemv_f16(Vt, scores)`).
        let mut cross_kh_f16: Vec<Vec<Float16>> = Vec::with_capacity(n_layer * n_head);
        let mut cross_vh_f16: Vec<Vec<Float16>> = Vec::with_capacity(n_layer * n_head);
        // PARALLEL per-head build (BlackThrush, 2026-07-02): the n_layer×n_head
        // (layer,head) pairs are independent; the serial nested loop ran ~63 ms/
        // window on turbo (4×20 pairs, each 4 buffer builds with f16 conversions
        // over enc×d_head = 96 K elems). Fanning the OUTER loop across rayon is
        // MEASURED 4.99× (63.1→12.7 ms, `examples/cross_build_probe.rs`) and
        // BYTE-IDENTICAL — the indexed `collect` preserves the li-major/h-minor
        // push order and each pair's per-element arithmetic is unchanged (probe:
        // parallel == serial for all four buffers). Same granularity-flip as the
        // sibling cross-cache quantize below (b22f8ae).
        // The f32 kh_t/vh buffers are consumed ONLY by the `FW_CROSS_F16=0` escape-hatch
        // cross path (`cross_step`'s `!use_f16` branch); the default f16/i8 path uses only
        // k_nat/v_t (+ DTW `scores_all`, built in the f16 path too). So when the f16 path is
        // active (default), skip building kh_t (a large-stride transpose) + vh entirely —
        // MEASURED 1.95× on the cross-build (`examples/cross_f32skip_probe`), the f16 buffers
        // bit-identical. `need_f32` mirrors the exact `use_f16` gate in `cross_step`, so the
        // (empty) kh_t/vh are never read.
        let need_f32 = !cross_f16_enabled();
        type CrossHeadBuffers = (Vec<f32>, Vec<Float16>, Vec<f32>, Vec<Float16>);
        let built: Vec<CrossHeadBuffers> = (0..n_layer * n_head)
            .into_par_iter()
            .map(|idx| {
                let (li, h) = (idx / n_head, idx % n_head);
                let ck = &cross_k[li];
                let cv = &cross_v[li];
                let base = h * d_head;
                // kh_t [d_head, enc_frames]: kh_t[d][j] = ck.row(j)[base + d] (f32 path only).
                let mut kh_t = if need_f32 {
                    vec![0.0f32; d_head * enc_frames]
                } else {
                    Vec::new()
                };
                // k_nat [enc_frames, d_head] f16: row j = ck.row(j)[base..base+d_head].
                let mut k_nat = Vec::<Float16>::with_capacity(enc_frames * d_head);
                if need_f32 {
                    for j in 0..enc_frames {
                        let src = &ck.row(j)[base..base + d_head];
                        for (d, &s) in src.iter().enumerate() {
                            kh_t[d * enc_frames + j] = s;
                            k_nat.push(Float16::from_f32(s));
                        }
                    }
                } else {
                    for j in 0..enc_frames {
                        let src = &ck.row(j)[base..base + d_head];
                        for &s in src {
                            k_nat.push(Float16::from_f32(s));
                        }
                    }
                }
                // vh [enc_frames, d_head] (f32 path only); v_t [d_head, enc_frames] f16.
                let mut vh = if need_f32 {
                    vec![0.0f32; enc_frames * d_head]
                } else {
                    Vec::new()
                };
                let mut v_t = vec![Float16::from_bits(0); d_head * enc_frames];
                for j in 0..enc_frames {
                    let src = &cv.row(j)[base..base + d_head];
                    if need_f32 {
                        vh[j * d_head..(j + 1) * d_head].copy_from_slice(src);
                    }
                    for (d, &s) in src.iter().enumerate() {
                        v_t[d * enc_frames + j] = Float16::from_f32(s);
                    }
                }
                (kh_t, k_nat, vh, v_t)
            })
            .collect();
        for (kh_t, k_nat, vh, v_t) in built {
            // Empty (0×0) placeholders when the f32 path is inactive — never indexed.
            cross_kh_t.push(if need_f32 {
                Mat::from_vec(d_head, enc_frames, kh_t)
            } else {
                Mat::from_vec(0, 0, Vec::new())
            });
            cross_kh_f16.push(k_nat);
            cross_vh.push(if need_f32 {
                Mat::from_vec(enc_frames, d_head, vh)
            } else {
                Mat::from_vec(0, 0, Vec::new())
            });
            cross_vh_f16.push(v_t);
        }

        // int8/Q8 the window-constant cross K/V once (gated). K is [enc_frames,
        // d_head] (per-key-row scale), V is [d_head, enc_frames] (per-output-dim
        // scale) — the exact `out×inp` layouts `gemv_i8` consumes. Only when the
        // f16 cross path is active (the i8 GEMV replaces the f16 one there).
        let (cross_kh_i8, cross_vh_i8) = if int8_cross_kv_enabled() && cross_f16_enabled() {
            (
                // PARALLEL outer loop over the ~n_layer×n_head small per-head mats
                // (BlackThrush, 2026-07-02): the serial `.iter()` quantized each mat
                // one-at-a-time, and for the K mats `quantize_f16_to_i8`'s inner
                // `par_chunks` is over 1500 tiny 64-elem rows (rayon-overhead-bound),
                // so the whole pass ran at ~half speed. Fanning the OUTER loop across
                // rayon (each mat then quantized on one worker) is MEASURED 1.87× on
                // the cross-cache quantize (7.15→3.82 ms, cross_quant_probe) and
                // BYTE-IDENTICAL — `collect` from an indexed parallel iterator
                // preserves layer/head order, and each mat's per-row arithmetic is
                // unchanged (probe: i8 data + scales bit-equal to the serial form).
                cross_kh_f16
                    .par_iter()
                    .map(|k| nn::quantize_f16_to_i8(k, enc_frames, d_head))
                    .collect(),
                cross_vh_f16
                    .par_iter()
                    .map(|v| nn::quantize_f16_to_i8(v, d_head, enc_frames))
                    .collect(),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        // Block-wise int8 V (FW_CROSS_V_BLOCK): finer enc-frames scales than the
        // per-row `cross_vh_i8` (which uses ONE scale per output-dim over all
        // enc_frames — coarse). Block=32 matches whisper.cpp Q8_0. Only when the
        // int8 f16 cross path is active; the per-token GEMV keeps softmax weights f32.
        const CROSS_V_BLOCK: usize = 32;
        let cross_vh_i8_block: Vec<nn::I8BlockMat> =
            if cross_v_block_enabled() && int8_cross_kv_enabled() && cross_f16_enabled() {
                cross_vh_f16
                    .par_iter()
                    .map(|v| nn::quantize_f16_to_i8_blocked(v, d_head, enc_frames, CROSS_V_BLOCK))
                    .collect()
            } else {
                Vec::new()
            };

        Ok(Self {
            kv,
            // Window-constant + immutable after construction ⇒ Arc-shared so beam
            // forks bump a refcount instead of deep-copying the cross-K/V.
            cross_kh_t: Arc::new(cross_kh_t),
            cross_vh: Arc::new(cross_vh),
            cross_kh_f16: Arc::new(cross_kh_f16),
            cross_vh_f16: Arc::new(cross_vh_f16),
            cross_kh_i8: Arc::new(cross_kh_i8),
            cross_vh_i8: Arc::new(cross_vh_i8),
            cross_vh_i8_block: Arc::new(cross_vh_i8_block),
            len: 0,
            enc_frames,
            n_state: w.n_state,
            n_head: w.n_head,
            record_cross_attn: false,
            recording_heads: None,
            cross_attn_weights: Vec::new(),
        })
    }

    /// Reset the self-attention cache (and recorded weights) for reuse within
    /// the same window. The precomputed cross K/V are retained.
    pub fn reset(&mut self) {
        self.rewind_to_prompt(0);
    }

    /// Start another candidate at an already-prefilled prefix of this window.
    pub(super) fn rewind_to_prompt(&mut self, len: usize) {
        assert!(len <= self.len);
        for c in &mut self.kv {
            c.truncate(len);
        }
        self.len = len;
        self.cross_attn_weights.clear();
    }

    /// Number of tokens currently in the self-attention cache.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no tokens have been decoded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of encoder frames the cross-attention attends over.
    #[must_use]
    pub fn enc_frames(&self) -> usize {
        self.enc_frames
    }

    /// Recorded cross-attention weights from the most recent [`forward_step`]
    /// (when [`Self::record_cross_attn`] was set): one `[tokens, enc_frames]`
    /// matrix per `(layer, head)` in `layer * n_head + head` order.
    #[must_use]
    pub fn cross_attn_weights(&self) -> &[Mat] {
        &self.cross_attn_weights
    }

    /// Limit retained softmax matrices to the heads used by this request.
    /// Other slots stay empty so consumers keep their model layer/head indices.
    pub(crate) fn select_recording_heads(&mut self, heads: &[(usize, usize)]) {
        let mut mask = vec![false; self.kv.len() * self.n_head];
        for &(layer, head) in heads {
            if layer < self.kv.len() && head < self.n_head {
                mask[layer * self.n_head + head] = true;
            }
        }
        self.recording_heads = Some(mask.into());
    }
}

/// Build the per-step input embedding `token_emb[token] + pos_emb[cache_len+i]`
/// for every token in the batch, returning a `[tokens, n_state]` matrix.
fn embed_tokens(w: &DecoderWeights, tokens: &[i32], cache_len: usize) -> FwResult<Mat> {
    let n_state = w.n_state;
    let mut x = vec![0.0f32; tokens.len() * n_state];
    for (i, &tok) in tokens.iter().enumerate() {
        let tok_idx = usize::try_from(tok)
            .map_err(|_| FwError::InvalidRequest(format!("negative token id {tok}")))?;
        if tok_idx >= w.n_vocab {
            return Err(FwError::InvalidRequest(format!(
                "token id {tok_idx} >= n_vocab {}",
                w.n_vocab
            )));
        }
        let pos = cache_len + i;
        if pos >= w.n_text_ctx {
            return Err(FwError::InvalidRequest(format!(
                "decode position {pos} >= n_text_ctx {}",
                w.n_text_ctx
            )));
        }
        let dst = &mut x[i * n_state..(i + 1) * n_state];
        let pe = w.positional_embedding.row(pos);
        // Token embedding row + positional embedding row. For the f16-resident
        // embedding we dequantize just this one row on the fly (one row per
        // token — cheap); the f32 arm borrows the row directly. Either way the
        // value added is the exact stored embedding value.
        match &w.token_embedding {
            WeightMat::F32(emb) => {
                let te = emb.row(tok_idx);
                for ((d, &t), &p) in dst.iter_mut().zip(te).zip(pe) {
                    *d = t + p;
                }
            }
            WeightMat::F16 { data, inp, .. } => {
                let row = &data[tok_idx * inp..(tok_idx + 1) * inp];
                for ((d, &tb), &p) in dst.iter_mut().zip(row).zip(pe) {
                    *d = tb.to_f32() + p;
                }
            }
            // The embedding is never stored Q8_0-resident: the q8_0 lane
            // dequantizes it to f16 AT LOAD (see `load_embedding`) precisely
            // so lookup/logits paths stay on the arms above.
            WeightMat::Q8_0 { .. } => {
                return Err(FwError::ContractViolation(
                    "token embedding must not be q8_0-resident".to_owned(),
                ));
            }
        }
    }
    Ok(Mat::from_vec(tokens.len(), n_state, x))
}

/// Local multi-head cross-attention with optional weight capture.
///
/// `q` is `[tokens, n_state]`; `cross_k`/`cross_v` are
/// `[enc_frames, n_state]` (the keys already pre-scaled by `d_head^-0.25`).
/// The query is scaled by `d_head^-0.25` so the `q·k` scores carry the full
/// `d_head^-0.5` factor — identical to [`nn::attention`]'s convention but
/// implemented here so the softmaxed `[tokens, enc_frames]` per-head weights
/// can be recorded. There is **no mask** (cross-attention is bidirectional
/// over the encoder frames).
///
/// When `record` is set, `recorded` is populated with one
/// `[tokens, enc_frames]` matrix per head (in head order).
/// Escape hatch `FW_CROSS_F16=0` restores the f32 `nn::matmul` cross-attention.
fn cross_f16_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("FW_CROSS_F16").as_deref() != Ok("0"))
}

/// Kill-switch (default OFF) that forces `cross_attention` to accumulate the full
/// `[tq, tk]` softmax scores even when NOT recording DTW word timestamps — i.e.
/// the pre-optimization behavior. Default (unset) skips that pure-waste alloc on
/// the steady-state decode path (see `cross_attention`). Set `FW_CROSS_SCORES_KEEP=1`
/// to restore the old behavior for A/B timing; it does not affect numerics.
fn cross_scores_keep_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FW_CROSS_SCORES_KEEP").is_some())
}

// ── Layer-skip self-draft ACCEPT-RATE probe (BlackThrush, measurement-only) ──
// `FW_DRAFT_ACCEPT_LAYERS=k` (default UNSET = OFF, zero overhead, byte-identical):
// on single-token decode steps, compute the k-layer EARLY-EXIT argmax (apply the
// final LN + tied logits head to the hidden state after k of the 4 decoder layers)
// and compare it to the FULL-model argmax. The match fraction = the layer-skip
// self-draft ACCEPT RATE — the last un-measured input to draft-model-FREE
// speculative decode ([[project_draft_decoding_amortization]]: cost floor 0.47× at
// k=1, break-even ~47% accept; 2-layer 0.65×/65%; 3-layer 0.82×/82%). Speculative
// decode is BYTE-EXACT (the target verifies every proposed token), so accept >
// break-even ⇒ a real byte-exact decode win worth building. Raw-argmax proxy
// (ignores `process_logits` masking, which almost never changes a text-token argmax).
static DRAFT_ACCEPT_MATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DRAFT_ACCEPT_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn draft_accept_layers() -> Option<usize> {
    use std::sync::OnceLock;
    static K: OnceLock<Option<usize>> = OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("FW_DRAFT_ACCEPT_LAYERS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&k| k >= 1)
    })
}
/// Read + reset the `(matches, total)` layer-skip self-draft accept counters
/// accumulated by [`forward_step`] when `FW_DRAFT_ACCEPT_LAYERS` is set.
pub fn drain_draft_accept() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        DRAFT_ACCEPT_MATCH.swap(0, Relaxed),
        DRAFT_ACCEPT_TOTAL.swap(0, Relaxed),
    )
}
/// First-index-of-max over raw logits (matches the greedy sampler's tie-break).
fn logits_argmax_u32(l: &[f32]) -> u32 {
    let mut bi = 0u32;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in l.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i as u32;
        }
    }
    bi
}

/// Per-layer head slice of the (optionally empty) int8 cross K/V. Empty vec (gate
/// off) ⇒ `&[]`, which `cross_attention` reads as "use the f16 path".
fn cross_kv_i8_slice(all: &[nn::I8Mat], h0: usize, n_head: usize) -> &[nn::I8Mat] {
    if all.is_empty() {
        &[]
    } else {
        &all[h0..h0 + n_head]
    }
}

/// Band slice for the block-wise cross-V cache (empty ⇒ empty). See
/// [`cross_v_block_enabled`].
fn cross_vblock_slice(all: &[nn::I8BlockMat], h0: usize, n_head: usize) -> &[nn::I8BlockMat] {
    if all.is_empty() {
        &[]
    } else {
        &all[h0..h0 + n_head]
    }
}

/// Whether to int8/Q8 the window-constant cross-attention K/V (encoder keys and
/// values) on the per-token decode path. The encoder K/V (~30 MB f16 for turbo)
/// are read in full every decode token, so they are DRAM-resident and int8 halves
/// that bandwidth — the same lever as the weight GEMVs, applied to the largest
/// per-token-resident *activation* cache. Built once per window in
/// [`DecoderState::new`]. Numerics: K feeds the cross scores → softmax
/// (error-robust); V feeds the cross output → `cross_out` → residual, but the
/// encoder values are bounded and the softmax weights sum to 1, so the byte-exact
/// golden gate validates safety. Requires the f16 cross path (`FW_CROSS_F16` != 0).
/// Disable with `FRANKEN_WHISPER_INT8_CROSS_KV=0`. Prefill (`tq > 1`) is unaffected
/// (the same per-row GEMVs run for each query row).
fn int8_cross_kv_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    // Default ON: measured 1.31× on the cross_attn span and transcript byte-exact
    // vs f16 on tiny.en + large-v3-turbo (e2e golden 6/6). `=0` restores f16.
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("FRANKEN_WHISPER_INT8_CROSS_KV")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "off" | "no"
        )
    })
}

/// Whether to quantize the window-constant cross-attention **V** cache BLOCK-WISE
/// (`nn::quantize_f16_to_i8_blocked` along the enc-frames contraction) and run its
/// per-token GEMV via [`nn::gemv_i8w_f32a_blocked`] (block-int8 weight × **f32**
/// softmax activation) instead of the per-row [`nn::gemv_i8`]. `FW_CROSS_V_BLOCK`,
/// default OFF = byte-identical (the block cache is empty ⇒ the existing int8/f16
/// V path runs). WHY: the plain int8 V uses ONE scale per output-dim spanning ALL
/// ~1500 encoder frames (`quantize_f16_to_i8(v, d_head, enc_frames)`), so a single
/// outlier frame wrecks the resolution of every calm frame — MEASURED as the
/// dominant decoder int8 faithfulness cost (sjobs int8-vs-f16 gap 312→43 when the
/// whole cross-KV is f16; K is already fine at per-row-64). Block scales along
/// enc-frames + keeping the softmax weights f32 recovers that precision at ~int8
/// DRAM bandwidth (the int8 V bytes are unchanged; only a few % more scale floats).
fn cross_v_block_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("FW_CROSS_V_BLOCK")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "on" | "true" | "yes")
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn cross_attention(
    q: &Mat,
    cross_kh_t: &[Mat],
    cross_vh: &[Mat],
    cross_kh_f16: &[Vec<Float16>],
    cross_vh_f16: &[Vec<Float16>],
    cross_kh_i8: &[nn::I8Mat],
    cross_vh_i8: &[nn::I8Mat],
    cross_vh_i8_block: &[nn::I8BlockMat],
    tk: usize,
    n_head: usize,
    record: bool,
    recording_heads: Option<&[bool]>,
    recorded: &mut Vec<Mat>,
) -> FwResult<Mat> {
    let n_state = q.cols;
    if !n_state.is_multiple_of(n_head) || n_head == 0 {
        return Err(FwError::InvalidRequest(format!(
            "cross_attention: n_head {n_head} must divide n_state {n_state}"
        )));
    }
    let tq = q.rows;
    let d_head = n_state / n_head;
    let q_scale = (d_head as f32).powf(-0.25);
    let use_f16 = cross_f16_enabled();
    // Build the full softmax-scores matrix only when a consumer exists: DTW
    // recording (`record`), or the A/B kill-switch. Otherwise it is discarded.
    let force_scores = cross_scores_keep_enabled();

    // Compute one head's scores [tq, tk] and output [tq, d_head]. Per-head
    // math (scaled q·k^T → softmax → @v) is byte-for-byte the serial path;
    // returned so the caller can either record `scores` (serial path) or
    // scatter `out_h` (parallel path) deterministically. The key transpose
    // ([d_head, tk]) and value gather ([tk, d_head]) are precomputed once per
    // window in `DecoderState::new` (cross K/V are window-constant) and passed
    // in as `cross_kh_t[h]` / `cross_vh[h]`, so the per-step path only scales
    // the query and runs the two matmuls + softmax.
    let compute_head = |h: usize| -> FwResult<(Mat, Mat)> {
        let base = h * d_head;
        let retain_scores = record && recording_heads.is_none_or(|mask| mask[h]);

        if use_f16 {
            // f16 path (bd-b4hp): both matmuls via the existing f16c `gemv_f16`
            // over natural-K `[tk, d_head]` and transposed-V `[d_head, tk]`. Per
            // query row this is `scores = gemv_f16(K, qh)` → softmax → `out =
            // gemv_f16(Vt, scores)`; no dead scores zero-init (gemv_out_buf is
            // uninit), half the K/V bandwidth (f16). Numerics-affecting (f16
            // dequant + dot8 order) — transcription-tolerance, like the rest of
            // the f16 decode path.
            // int8/Q8 the two GEMVs when the quantized K/V are present (gated in
            // `DecoderState::new`); `gemv_i8` quantizes the query/softmax-weight
            // input vector internally, so the DRAM read of the encoder K/V is
            // halved. Otherwise the f16c `gemv_f16` path.
            let use_i8 = !cross_kh_i8.is_empty();
            // `scores_all` (the full `[tq, tk]` softmax weights) is ONLY consumed
            // when recording DTW word-timestamp attention (`record`). In the
            // steady-state decode path (`record == false`, the default) the caller
            // takes `(_, out_h)` and drops the scores, so accumulating them is pure
            // waste — at tq=1 a tk≈1500-float alloc + memcpy per head, i.e. per
            // token 32 layers × 20 heads = 640 discarded ~6 KB vecs. Skip it when
            // not recording; the numeric path (scale → gemv → softmax → gemv) is
            // untouched, so `out_h` and the transcript are BIT-IDENTICAL.
            let build_scores = retain_scores || force_scores;
            let mut scores_all = if build_scores {
                Vec::with_capacity(tq * tk)
            } else {
                Vec::new()
            };
            let mut out_all = Vec::with_capacity(tq * d_head);
            let mut qh = vec![0.0f32; d_head];
            for i in 0..tq {
                let src = &q.row(i)[base..base + d_head];
                for (d, &s) in qh.iter_mut().zip(src) {
                    *d = s * q_scale;
                }
                let mut srow = nn::gemv_out_buf(tk);
                if use_i8 {
                    nn::gemv_i8(&cross_kh_i8[h], &qh, None, &mut srow);
                } else {
                    nn::gemv_f16(&cross_kh_f16[h], tk, d_head, &qh, None, &mut srow);
                }
                let mut sm = Mat::from_vec(1, tk, srow);
                nn::softmax_rows(&mut sm);
                let mut oh = nn::gemv_out_buf(d_head);
                if !cross_vh_i8_block.is_empty() {
                    // Block-int8 V weight × f32 softmax weights (FW_CROSS_V_BLOCK):
                    // finer enc-frames scales + no activation quant. K stays int8.
                    nn::gemv_i8w_f32a_blocked(&cross_vh_i8_block[h], &sm.data, None, &mut oh);
                } else if use_i8 {
                    nn::gemv_i8(&cross_vh_i8[h], &sm.data, None, &mut oh);
                } else {
                    nn::gemv_f16(&cross_vh_f16[h], d_head, tk, &sm.data, None, &mut oh);
                }
                if build_scores {
                    scores_all.extend_from_slice(&sm.data);
                }
                out_all.extend_from_slice(&oh);
            }
            return Ok((
                if retain_scores {
                    Mat::from_vec(tq, tk, scores_all)
                } else {
                    Mat::zeros(0, 0)
                },
                Mat::from_vec(tq, d_head, out_all),
            ));
        }

        // f32 path (escape hatch FW_CROSS_F16=0). Scaled query head [tq, d_head].
        let mut qh = vec![0.0f32; tq * d_head];
        for i in 0..tq {
            let src = &q.row(i)[base..base + d_head];
            let dst = &mut qh[i * d_head..(i + 1) * d_head];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s * q_scale;
            }
        }
        let qh = Mat::from_vec(tq, d_head, qh);

        // scores = qh @ kh^T -> [tq, tk], softmax per query row (no mask).
        let mut scores = nn::matmul(&qh, &cross_kh_t[h])?;
        nn::softmax_rows(&mut scores);

        // out_h = scores @ vh  ([tk, d_head] precomputed).
        let out_h = nn::matmul(&scores, &cross_vh[h])?; // [tq, d_head]
        Ok((if retain_scores { scores } else { Mat::zeros(0, 0) }, out_h))
    };

    let scatter = |out: &mut [f32], h: usize, out_h: &Mat| {
        let base = h * d_head;
        for i in 0..tq {
            let src = &out_h.data[i * d_head..(i + 1) * d_head];
            out[i * n_state + base..i * n_state + base + d_head].copy_from_slice(src);
        }
    };

    let mut out = vec![0.0f32; tq * n_state];

    // When recording (DTW word timestamps), the per-head softmax `scores` must
    // land in `recorded` in head order. We still parallelize the per-head COMPUTE
    // via rayon's persistent pool (L12: the per-token spawn, not the compute, was
    // the cost — timestamps are the realistic default, so this path matters), then
    // push scores + scatter SERIALLY in head order. `compute_head` captures only
    // shared refs (it does not touch `recorded`), so it's Sync; ordering and the
    // disjoint scatter are unchanged → bit-identical to the serial loop.
    if record {
        if n_head < 2 || nn::worker_count() < 2 {
            for h in 0..n_head {
                let (scores, out_h) = compute_head(h)?;
                recorded.push(scores);
                scatter(&mut out, h, &out_h);
            }
        } else {
            let heads: Vec<(Mat, Mat)> = (0..n_head)
                .into_par_iter()
                .map(&compute_head)
                .collect::<FwResult<Vec<(Mat, Mat)>>>()?;
            for (h, (scores, out_h)) in heads.into_iter().enumerate() {
                recorded.push(scores);
                scatter(&mut out, h, &out_h);
            }
        }
        return Ok(Mat::from_vec(tq, n_state, out));
    }

    // Steady-state decode path (recording off): parallelize over heads. Each
    // head owns a disjoint column band of `out`; like nn::attention, the
    // merged output is strided per head, so workers scatter into private
    // buffers which we then disjoint-merge (every position written by exactly
    // one head, so `0.0 + x == x` exactly — bit-identical). The work metric is
    // `tq*tk*n_head`; at decode time (tq=1) the wide cross frames (tk≈1500) on
    // many-head models (n_head≈20) still make per-step head parallelism worth
    // the spawn, so the threshold is tuned to engage there while keeping the
    // cheap few-head cases (e.g. tiny's 6 heads) serial.
    // NB (bd-6qih, BlackThrush): raising this to 1<<14 (tiny's 6-head cross-attn
    // serial) REGRESSED the no-timestamps e2e +2.7% (p<0.05) — the parallel path
    // is genuinely faster here. `decoder_attrib`'s tight 400-step loop over-states
    // this sub's spawn cost vs the real e2e (decode interspersed with mel/encode).
    // Kept at 1<<13. (Only the MLP GEMV threshold, L9, was a real e2e spawn win.)
    const PAR_THRESHOLD: usize = 1 << 13; // tq*tk*n_head MACs
    let work = tq.saturating_mul(tk).saturating_mul(n_head);
    let workers = nn::worker_count();
    if n_head < 2 || work < PAR_THRESHOLD || workers < 2 {
        for h in 0..n_head {
            let (_, out_h) = compute_head(h)?;
            scatter(&mut out, h, &out_h);
        }
        return Ok(Mat::from_vec(tq, n_state, out));
    }

    // Dispatch heads via rayon's persistent pool (no per-token spawn — the L11
    // lever, applied to the cross-attn wrapper).  Return only each head's owned
    // `tq*d_head` output.  The old band implementation allocated a zeroed
    // `tq*n_state` row per band and then added every full row into the result;
    // at large-v3-turbo's 20 heads that turned 64 useful output floats into a
    // 1,280-float allocation and merge for every task, layer, token, and window.
    // Ordered collection plus the existing serial scatter writes each position
    // exactly once and keeps the per-head arithmetic unchanged.
    let results: Vec<FwResult<Mat>> = (0..n_head)
        .into_par_iter()
        .map(|h| -> FwResult<Mat> {
            let (_, out_h) = compute_head(h)?;
            Ok(out_h)
        })
        .collect();
    for (h, result) in results.into_iter().enumerate() {
        scatter(&mut out, h, &result?);
    }
    Ok(Mat::from_vec(tq, n_state, out))
}

/// Run one decoder forward step over `tokens`, returning the next-token
/// logits for the **last** token only (length `n_vocab`).
///
/// `tokens` is the newly-decoded batch: typically a single token for an
/// incremental step, or the whole prompt for the initial prefill. Each
/// token's self-attention key/value is appended to `st`'s per-layer KV cache,
/// and positional embeddings are indexed at `st.len() + i`. The checkpoint
/// closure is invoked **between** layers so a caller can cancel a long
/// decode; [`nn`] kernels themselves are uncancellable (see that module's
/// cancellation contract).
///
/// When [`DecoderState::record_cross_attn`] is set, the softmaxed
/// cross-attention weights of this call are captured into
/// [`DecoderState::cross_attn_weights`] (one `[tokens, enc_frames]` per
/// `(layer, head)`), for downstream DTW word-timestamp alignment.
///
/// # Errors
/// [`FwError::InvalidRequest`] on an empty batch, an out-of-range token id,
/// a decode position past `n_text_ctx`, or a width mismatch; propagates the
/// checkpoint closure's error and any kernel error.
/// The transformer forward for one decode step, returning the final-LN'd
/// last-position hidden state `[1, n_state]` (and the self-draft accept probe
/// argmax when `FW_DRAFT_ACCEPT_LAYERS` is set) WITHOUT the tied logits
/// projection. [`forward_step`] appends `logits_last`; beam search collects
/// these hidden states across hypotheses and projects them in one batched
/// `logits_all` (one tied-output weight read instead of per-hypothesis).
pub fn forward_step_hidden(
    w: &DecoderWeights,
    st: &mut DecoderState,
    tokens: &[i32],
    checkpoint: &dyn Fn() -> FwResult<()>,
) -> FwResult<(Mat, Option<u32>)> {
    let (rows, draft_arg) = forward_hidden_rows(w, st, tokens, checkpoint)?;
    let last = Mat::from_vec(1, w.n_state, rows.row(rows.rows - 1).to_vec());
    Ok((last, draft_arg))
}

// Prefill can also read the hidden state at SOT, where Whisper predicts no-speech.
fn forward_hidden_rows(
    w: &DecoderWeights,
    st: &mut DecoderState,
    tokens: &[i32],
    checkpoint: &dyn Fn() -> FwResult<()>,
) -> FwResult<(Mat, Option<u32>)> {
    if tokens.is_empty() {
        return Err(FwError::InvalidRequest(
            "forward_step: empty token batch".into(),
        ));
    }
    if st.n_state != w.n_state || st.n_head != w.n_head {
        return Err(FwError::InvalidRequest(
            "forward_step: state/weights shape mismatch".into(),
        ));
    }

    // Per-sub-part attribution is measurement-only: when perf spans are off
    // (the default) this is `false` and not a single `Instant` is taken, so the
    // production hot path is byte-for-byte the un-instrumented step. When on, a
    // small `timed` helper accumulates each sub-part's wall time into a
    // thread-local (drained by `take_sub_ns`).
    let measure = super::perf_spans_enabled();
    macro_rules! timed {
        ($sub:expr, $body:expr) => {{
            if measure {
                let __t = crate::native_engine::plat::Instant::now();
                let __r = $body;
                sub_add($sub, __t.elapsed().as_nanos());
                __r
            } else {
                $body
            }
        }};
    }

    let cache_len = st.len;
    let mut x = timed!(Sub::Embed, embed_tokens(w, tokens, cache_len)?);

    // Layer-skip self-draft accept probe (off unless FW_DRAFT_ACCEPT_LAYERS set).
    let draft_k = draft_accept_layers();
    let mut draft_arg: Option<u32> = None;

    if st.record_cross_attn {
        st.cross_attn_weights.clear();
    }

    for (li, layer) in w.layers.iter().enumerate() {
        // ── self-attention (causal, over the KV cache) ──
        let h = timed!(Sub::SelfLn, layer.attn_ln.apply_into(&x));
        // Q/K/V are three independent projections of the same `h`. On wide
        // models each is a serial GEMV (`[1,n_state] x [n_state,n_state]`, below
        // the kernel's parallel threshold), so running them on separate threads
        // turns three sequential single-core matmuls into one concurrent pass.
        // Each `forward` is unchanged, so the outputs are bit-identical.
        let (q, k, v) = timed!(
            Sub::SelfQkv,
            project_qkv(
                layer.attn_qkv.as_ref(),
                &layer.attn_q,
                &layer.attn_k,
                &layer.attn_v,
                w.n_state,
                &h,
                false,
            )?
        );
        let attn = timed!(
            Sub::SelfAttn,
            nn::attention_with_cache(&q, &k, &v, w.n_head, &mut st.kv[li])?
        );
        timed!(Sub::SelfOut, {
            let attn_out = layer.attn_out.forward(&attn)?;
            add_into(&mut x, &attn_out);
        });

        // ── cross-attention (encoder K/V, no mask, optional recording) ──
        let hc = timed!(Sub::CrossLn, layer.cross_attn_ln.apply_into(&x));
        let qc = timed!(Sub::CrossQ, layer.cross_attn_q.forward(&hc)?);
        let h0 = li * w.n_head;
        let cross = timed!(
            Sub::CrossAttn,
            cross_attention(
                &qc,
                &st.cross_kh_t[h0..h0 + w.n_head],
                &st.cross_vh[h0..h0 + w.n_head],
                &st.cross_kh_f16[h0..h0 + w.n_head],
                &st.cross_vh_f16[h0..h0 + w.n_head],
                cross_kv_i8_slice(&st.cross_kh_i8, h0, w.n_head),
                cross_kv_i8_slice(&st.cross_vh_i8, h0, w.n_head),
                cross_vblock_slice(&st.cross_vh_i8_block, h0, w.n_head),
                st.enc_frames,
                w.n_head,
                st.record_cross_attn,
                st.recording_heads.as_ref().map(|mask| &mask[h0..h0 + w.n_head]),
                &mut st.cross_attn_weights,
            )?
        );
        timed!(Sub::CrossOut, {
            let cross_out = layer.cross_attn_out.forward(&cross)?;
            add_into(&mut x, &cross_out);
        });

        // ── MLP ──
        let hm = timed!(Sub::MlpLn, layer.mlp_ln.apply_into(&x));
        timed!(Sub::Mlp, {
            let mut ff = layer.mlp_0.forward(&hm)?;
            nn::gelu(&mut ff);
            let ff = layer.mlp_2.forward(&ff)?;
            add_into(&mut x, &ff);
        });

        // Early-exit self-draft argmax after k layers (measurement-only; single-
        // token decode steps only, so prefill is excluded).
        if tokens.len() == 1 && draft_k == Some(li + 1) {
            let mut xd = x.clone();
            w.ln.apply(&mut xd);
            let last = xd.rows - 1;
            let xd_last = Mat::from_vec(1, w.n_state, xd.row(last).to_vec());
            draft_arg = Some(logits_argmax_u32(&logits_last(w, &xd_last)?));
        }

        // Per-layer cancellation point (nn kernels are uncancellable).
        if li + 1 < w.layers.len() {
            checkpoint()?;
        }
    }

    // Advance the logical cache length once (all layers appended in lockstep).
    st.len += tokens.len();

    timed!(Sub::FinalLn, w.ln.apply(&mut x));
    Ok((x, draft_arg))
}

/// Advance one token in each of several independent decoder states as a single
/// weight-amortized cohort.
///
/// Every state keeps its own self-attention cache and window-specific cross K/V,
/// but the transformer weights are shared.  Gathering the states' hidden rows
/// before each projection turns `N` bandwidth-bound GEMVs into one `N`-row
/// batched projection: QKV, attention outputs, both MLP projections, and the
/// tied vocabulary head each stream their weights once per cohort.  Attention
/// itself remains state-local, so no token can observe another window's cache.
///
/// The batched kernels preserve each row's established accumulation order.  A
/// single-state cohort and the optional draft diagnostic use [`forward_step`]
/// directly, keeping those paths mechanically identical to the scalar entry
/// point.
pub fn forward_step_batch(
    w: &DecoderWeights,
    states: &mut [&mut DecoderState],
    tokens: &[i32],
    checkpoint: &dyn Fn() -> FwResult<()>,
) -> FwResult<Vec<Vec<f32>>> {
    if states.is_empty() {
        return Err(FwError::InvalidRequest(
            "forward_step_batch: empty state cohort".into(),
        ));
    }
    if states.len() != tokens.len() {
        return Err(FwError::InvalidRequest(format!(
            "forward_step_batch: {} states != {} tokens",
            states.len(),
            tokens.len()
        )));
    }
    if states.len() == 1 || draft_accept_layers().is_some() {
        return states
            .iter_mut()
            .zip(tokens)
            .map(|(st, &token)| forward_step(w, st, &[token], checkpoint))
            .collect();
    }
    for st in states.iter() {
        if st.n_state != w.n_state || st.n_head != w.n_head {
            return Err(FwError::InvalidRequest(
                "forward_step_batch: state/weights shape mismatch".into(),
            ));
        }
    }

    let cohort = states.len();
    let mut embedded = Vec::with_capacity(cohort * w.n_state);
    for (st, &token) in states.iter().zip(tokens) {
        let row = embed_tokens(w, &[token], st.len)?;
        embedded.extend_from_slice(&row.data);
    }
    let mut x = Mat::from_vec(cohort, w.n_state, embedded);

    for st in states.iter_mut() {
        if st.record_cross_attn {
            st.cross_attn_weights.clear();
        }
    }

    for (li, layer) in w.layers.iter().enumerate() {
        let h = layer.attn_ln.apply_into(&x);
        let (q, k, v) = project_qkv(
            layer.attn_qkv.as_ref(),
            &layer.attn_q,
            &layer.attn_k,
            &layer.attn_v,
            w.n_state,
            &h,
            true,
        )?;

        // Every stream owns a private KV cache.  Fan the state-local attention
        // calls out together so their nested head bands can fill the same
        // persistent pool instead of leaving the other cohorts idle while one
        // stream advances.
        let attn_results: Vec<FwResult<Vec<f32>>> = states
            .par_iter_mut()
            .enumerate()
            .map(|(row, st)| {
                let q_row = Mat::from_vec(1, w.n_state, q.row(row).to_vec());
                let k_row = Mat::from_vec(1, w.n_state, k.row(row).to_vec());
                let v_row = Mat::from_vec(1, w.n_state, v.row(row).to_vec());
                let out =
                    nn::attention_with_cache(&q_row, &k_row, &v_row, w.n_head, &mut st.kv[li])?;
                Ok(out.data)
            })
            .collect();
        let mut attn_rows = Vec::with_capacity(cohort * w.n_state);
        for row in attn_results {
            attn_rows.extend_from_slice(&row?);
        }
        let attn = Mat::from_vec(cohort, w.n_state, attn_rows);
        let attn_out = layer.attn_out.forward_cohort(&attn)?;
        add_into(&mut x, &attn_out);

        let hc = layer.cross_attn_ln.apply_into(&x);
        let qc = layer.cross_attn_q.forward_cohort(&hc)?;
        let cross_results: Vec<FwResult<Vec<f32>>> = states
            .par_iter_mut()
            .enumerate()
            .map(|(row, st)| {
                let q_row = Mat::from_vec(1, w.n_state, qc.row(row).to_vec());
                let h0 = li * w.n_head;
                let cross = cross_attention(
                    &q_row,
                    &st.cross_kh_t[h0..h0 + w.n_head],
                    &st.cross_vh[h0..h0 + w.n_head],
                    &st.cross_kh_f16[h0..h0 + w.n_head],
                    &st.cross_vh_f16[h0..h0 + w.n_head],
                    cross_kv_i8_slice(&st.cross_kh_i8, h0, w.n_head),
                    cross_kv_i8_slice(&st.cross_vh_i8, h0, w.n_head),
                    cross_vblock_slice(&st.cross_vh_i8_block, h0, w.n_head),
                    st.enc_frames,
                    w.n_head,
                    st.record_cross_attn,
                    st.recording_heads.as_ref().map(|mask| &mask[h0..h0 + w.n_head]),
                    &mut st.cross_attn_weights,
                )?;
                Ok(cross.data)
            })
            .collect();
        let mut cross_rows = Vec::with_capacity(cohort * w.n_state);
        for row in cross_results {
            cross_rows.extend_from_slice(&row?);
        }
        let cross = Mat::from_vec(cohort, w.n_state, cross_rows);
        let cross_out = layer.cross_attn_out.forward_cohort(&cross)?;
        add_into(&mut x, &cross_out);

        let hm = layer.mlp_ln.apply_into(&x);
        let mut ff = layer.mlp_0.forward_cohort(&hm)?;
        nn::gelu(&mut ff);
        let ff = layer.mlp_2.forward_cohort(&ff)?;
        add_into(&mut x, &ff);

        if li + 1 < w.layers.len() {
            checkpoint()?;
        }
    }

    for st in states.iter_mut() {
        st.len += 1;
    }
    w.ln.apply(&mut x);
    let flat = logits_all_cohort(w, &x)?;
    Ok(flat.chunks_exact(w.n_vocab).map(<[f32]>::to_vec).collect())
}

/// Single decode step: the transformer forward ([`forward_step_hidden`]) plus the
/// tied logits projection for the last position and the self-draft accept
/// diagnostic. Byte-identical to the pre-split monolithic step (the jfk golden
/// pins it). Beam search calls `forward_step_hidden` directly and batches the
/// per-hypothesis logits through one `logits_all` (reads the tied-output weight
/// once instead of once per hypothesis).
pub fn forward_step(
    w: &DecoderWeights,
    st: &mut DecoderState,
    tokens: &[i32],
    checkpoint: &dyn Fn() -> FwResult<()>,
) -> FwResult<Vec<f32>> {
    let (x_last, draft_arg) = forward_step_hidden(w, st, tokens, checkpoint)?;
    // Logits timing (measurement-only; `timed!` is local to `forward_step_hidden`,
    // so inline the same span here). Default-off ⇒ a direct `logits_last` call.
    let logits = if super::perf_spans_enabled() {
        let t = crate::native_engine::plat::Instant::now();
        let r = logits_last(w, &x_last)?;
        sub_add(Sub::Logits, t.elapsed().as_nanos());
        r
    } else {
        logits_last(w, &x_last)?
    };
    // Record the self-draft accept comparison (early-exit vs full argmax).
    if let Some(da) = draft_arg {
        use std::sync::atomic::Ordering::Relaxed;
        DRAFT_ACCEPT_TOTAL.fetch_add(1, Relaxed);
        if da == logits_argmax_u32(&logits) {
            DRAFT_ACCEPT_MATCH.fetch_add(1, Relaxed);
        }
    }
    Ok(logits)
}

/// Project the last prompt row for generation and, when it differs, the SOT
/// row for no-speech evidence. Both rows share one transformer prefill.
pub(super) fn forward_prefill(
    w: &DecoderWeights,
    st: &mut DecoderState,
    tokens: &[i32],
    sot_position: usize,
    checkpoint: &dyn Fn() -> FwResult<()>,
) -> FwResult<(Vec<f32>, Option<Vec<f32>>)> {
    let sot = sot_position;
    if sot >= tokens.len() {
        return Err(FwError::InvalidRequest(
            "prefill SOT position is outside the prompt".into(),
        ));
    }
    if sot + 1 == tokens.len() {
        return Ok((forward_step(w, st, tokens, checkpoint)?, None));
    }
    let (rows, _) = forward_hidden_rows(w, st, tokens, checkpoint)?;
    let mut selected = Vec::with_capacity(2 * w.n_state);
    selected.extend_from_slice(rows.row(sot));
    selected.extend_from_slice(rows.row(rows.rows - 1));
    let selected = Mat::from_vec(2, w.n_state, selected);
    let mut sot_logits = if super::perf_spans_enabled() {
        let t = crate::native_engine::plat::Instant::now();
        let r = logits_all(w, &selected)?;
        sub_add(Sub::Logits, t.elapsed().as_nanos());
        r
    } else {
        logits_all(w, &selected)?
    };
    let next_logits = sot_logits.split_off(w.n_vocab);
    Ok((next_logits, Some(sot_logits)))
}

/// Tied output projection for a single position.
///
/// Computes `logits^T = token_emb @ x_last^T` → `[n_vocab, 1]` from the
/// `[n_vocab, n_state]` embedding and the `[1, n_state]` last hidden row,
/// avoiding a second transposed embedding copy (see the module-level memory
/// note). Returns the flat `[n_vocab]` logits.
///
/// Exposed `pub` (bd-2th6, round-2 bench pass) so the criterion
/// `logits_gemv_large` bench can isolate this `[n_vocab, n_state]` tied product
/// — the direct instrument for the upcoming f16-compute GEMV lever — against a
/// fixed hidden vector. Visibility-only: behavior is unchanged.
pub fn logits_last(w: &DecoderWeights, x_last: &Mat) -> FwResult<Vec<f32>> {
    let n_vocab = w.n_vocab;
    let n_state = w.n_state;

    // int8 tied-output path (opt-in, `int8_logits_enabled`): the memory-halved
    // GEMV over the per-row-quantized embedding. Numerics-affecting approximation
    // of the f16 arm; present only when the gate was on at load.
    if let Some(i8) = &w.token_embedding_i8 {
        debug_assert_eq!((i8.out, i8.inp), (n_vocab, n_state));
        let mut logits = nn::gemv_out_buf(i8.out);
        nn::gemv_i8(i8, &x_last.data, None, &mut logits);
        return Ok(logits);
    }

    // f16-resident embedding: fused dequant-GEMV directly over the natural
    // `[n_vocab, n_state]` rows. `out[o] = dot(emb[o, :], x_last)`, contiguous
    // rows, dequant-in-loop — half the weight-memory traffic of the f32 path,
    // and it skips the `x^T` / band-copy bookkeeping entirely (gemv_f16 already
    // parallelizes over output-row bands with the same worker count). This is
    // the numerics-affecting arm gated by `f16_compute_enabled`.
    if let WeightMat::F16 { data, out, inp } = &w.token_embedding {
        debug_assert_eq!((*out, *inp), (n_vocab, n_state));
        let mut logits = nn::gemv_out_buf(*out);
        nn::gemv_f16(data, *out, *inp, &x_last.data, None, &mut logits);
        return Ok(logits);
    }
    let WeightMat::F32(emb_mat) = &w.token_embedding else {
        unreachable!("token_embedding is F32 or F16");
    };

    // x_last^T is [n_state, 1].
    let x_t = Mat::from_vec(w.n_state, 1, x_last.data.clone());

    // This `[n_vocab, n_state] @ [n_state, 1]` GEMV is ~57% of tiny's
    // per-token MACs (51864×384). Each output logit is an independent dot
    // product over the n_state contraction; splitting the *vocab* dimension
    // into row bands and running each band through the SAME `nn::matmul`
    // (ft sgemm) leaves every output element's accumulation order untouched
    // — bit-identical to the single full call — while distributing the rows
    // across worker threads (the GEMV's n=1 inner shape barely rayon-splits
    // on its own, hence the explicit row-band fan-out). Small n_vocab stays
    // serial via the threshold.
    const PAR_THRESHOLD: usize = 1 << 14; // n_vocab*n_state MACs
    let workers = nn::worker_count();
    if n_vocab.saturating_mul(n_state) < PAR_THRESHOLD || workers < 2 {
        let logits = nn::matmul(emb_mat, &x_t)?; // [n_vocab, 1]
        return Ok(logits.data);
    }

    let band = n_vocab.div_ceil(workers).max(1);
    let emb = &emb_mat.data; // [n_vocab, n_state], row-major
    let bands: Vec<FwResult<(usize, Vec<f32>)>> = crate::native_engine::plat::scope(|s| {
        let mut handles = Vec::new();
        let mut r0 = 0;
        while r0 < n_vocab {
            let r1 = (r0 + band).min(n_vocab);
            let x_t = &x_t;
            handles.push(s.spawn(move || -> FwResult<(usize, Vec<f32>)> {
                // Multiply the embedding row band in place (no per-token copy of
                // the band — the embedding is the model's largest tensor, so
                // copying each band out per step dominated the step's memmove).
                let sub = &emb[r0 * n_state..r1 * n_state];
                let part = nn::matmul_raw_lhs(sub, r1 - r0, x_t)?; // [(r1-r0), 1]
                Ok((r0, part.data))
            }));
            r0 = r1;
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut logits = vec![0.0f32; n_vocab];
    for b in bands {
        let (r0, part) = b?;
        logits[r0..r0 + part.len()].copy_from_slice(&part);
    }
    Ok(logits)
}

/// Batched tied-output logits for ALL `tq` positions of `x` (`[tq, n_state]`),
/// returned row-major as `tq × [n_vocab]` (position `t`'s logits at `[t*n_vocab ..]`).
///
/// **Byte-identical to calling [`logits_last`] on each row** — `gemv_f16_batch` /
/// `gemv_i8_batch` reduce each output exactly as the per-token `gemv_f16` / `gemv_i8`
/// (they document this bit-for-bit equivalence), and the f32 arm literally calls
/// `logits_last` per row. The point is that the batched GEMV reads the ~133 MB tied
/// embedding ONCE for the whole batch instead of `tq` times — this is the
/// weight-stream amortization at the heart of speculative-decode VERIFY (Phase 1 of
/// `FW_SPEC_DECODE` / bd-wzgh; see `docs/SPEC_DECODE_PLAN.md`). Not yet wired to any
/// production path — the verify/draft loop (Phase 2) is the next increment.
pub fn logits_all(w: &DecoderWeights, x: &Mat) -> FwResult<Vec<f32>> {
    let tq = x.rows;
    let n_state = w.n_state;
    debug_assert_eq!(x.cols, n_state, "logits_all: x.cols != n_state");
    // int8 tied-output (opt-in): batched memory-halved GEMV.
    if let Some(i8) = &w.token_embedding_i8 {
        let mut logits = nn::gemv_out_buf(tq * i8.out);
        nn::gemv_i8_batch(i8, &x.data, tq, None, &mut logits);
        return Ok(logits);
    }
    // f16-resident (default f16-compute path): batched fused dequant-GEMV, one read.
    if let WeightMat::F16 { data, out, inp } = &w.token_embedding {
        let mut logits = nn::gemv_out_buf(tq * *out);
        nn::gemv_f16_batch(data, *out, *inp, &x.data, tq, None, &mut logits);
        return Ok(logits);
    }
    // f32 (non-default): per-position via `logits_last` — byte-identical by construction.
    let n_vocab = w.n_vocab;
    let mut logits = Vec::with_capacity(tq * n_vocab);
    for t in 0..tq {
        let row = Mat::from_vec(1, n_state, x.data[t * n_state..(t + 1) * n_state].to_vec());
        logits.extend_from_slice(&logits_last(w, &row)?);
    }
    Ok(logits)
}

/// Tied-output projection for independent decoder streams advanced in lockstep.
/// Uses the persistent-pool cohort GEMVs rather than the long-prefill scheduler,
/// so the five-window whole-job fixture fans the vocabulary head across all 64
/// physical cores without creating worker threads on every token.
fn logits_all_cohort(w: &DecoderWeights, x: &Mat) -> FwResult<Vec<f32>> {
    let tq = x.rows;
    let n_state = w.n_state;
    debug_assert_eq!(x.cols, n_state, "logits_all_cohort: x.cols != n_state");
    if let Some(i8) = &w.token_embedding_i8 {
        let mut logits = nn::gemv_out_buf(tq * i8.out);
        nn::gemv_i8_cohort(i8, &x.data, tq, None, &mut logits);
        return Ok(logits);
    }
    if let WeightMat::F16 { data, out, inp } = &w.token_embedding {
        let mut logits = nn::gemv_out_buf(tq * *out);
        nn::gemv_f16_cohort(data, *out, *inp, &x.data, tq, None, &mut logits);
        return Ok(logits);
    }
    let n_vocab = w.n_vocab;
    let mut logits = Vec::with_capacity(tq * n_vocab);
    for t in 0..tq {
        let row = Mat::from_vec(1, n_state, x.row(t).to_vec());
        logits.extend_from_slice(&logits_last(w, &row)?);
    }
    Ok(logits)
}

/// Project `h` through three independent linears (`q`, `k`, `v`) concurrently.
///
/// The self-attention Q/K/V projections share the same input `h` and have no
/// data dependency on each other, so they run on three threads instead of
/// serially. Each [`Linear::forward`] is the unchanged matmul, so the results
/// are bit-identical to computing them in sequence. `k` returns first in the
/// tuple-build order but ordering is irrelevant (disjoint outputs).
/// Concatenate the three self-attention Q/K/V f16 projections into one
/// `[3*n_state, n_state]` weight (+ fused bias `[q_b | 0 | v_b]`), so a per-token
/// step issues ONE GEMV instead of three calls plus two OS-thread spawns.
///
/// Returns `None` unless all three are F16-resident with matching `inp`/`out`
/// (the f32 path keeps the separate matmuls). Bit-identical: each fused output
/// row is the same `dot(W_row, x) + bias` as the matching separate projection —
/// concatenation changes neither the per-row [`dot8`] order nor the bias.
/// bd-b4hp (BlackThrush, 2026-06-29).
fn fuse_qkv(q: &Linear, k: &Linear, v: &Linear) -> Option<Linear> {
    // BORROW each projection's f16 data (a `&[Float16]`) rather than cloning it: the
    // three slices are used only to size + `extend_from_slice` the concatenated
    // weight, so cloning them first (~3·n_state² f16/layer ≈ 10 MB/layer on turbo)
    // was pure waste. Byte-identical concat. Inlined per-weight matches (a closure
    // returning a borrow tied to its `&WeightMat` arg won't infer the lifetime).
    let (qd, qo, qi) = match &q.w {
        WeightMat::F16 { data, out, inp } => (data.as_slice(), *out, *inp),
        WeightMat::F32(_) | WeightMat::Q8_0 { .. } => return None,
    };
    let (kd, ko, ki) = match &k.w {
        WeightMat::F16 { data, out, inp } => (data.as_slice(), *out, *inp),
        WeightMat::F32(_) | WeightMat::Q8_0 { .. } => return None,
    };
    let (vd, vo, vi) = match &v.w {
        WeightMat::F16 { data, out, inp } => (data.as_slice(), *out, *inp),
        WeightMat::F32(_) | WeightMat::Q8_0 { .. } => return None,
    };
    if qi != ki || qi != vi || qo != ko || qo != vo {
        return None;
    }
    let (inp, out) = (qi, qo + ko + vo);
    let mut data = Vec::with_capacity(qd.len() + kd.len() + vd.len());
    data.extend_from_slice(qd);
    data.extend_from_slice(kd);
    data.extend_from_slice(vd);
    let mut bias = vec![0.0f32; out];
    if let Some(b) = &q.bias {
        bias[..qo].copy_from_slice(b);
    }
    if let Some(b) = &k.bias {
        bias[qo..qo + ko].copy_from_slice(b);
    }
    if let Some(b) = &v.bias {
        bias[qo + ko..].copy_from_slice(b);
    }
    Some(Linear {
        w: WeightMat::F16 { data, out, inp },
        bias: Some(bias),
        w_i8: None,
        w_i8_block: None,
        w_i4_pack: None,
    })
}

/// Escape hatch `FW_NO_QKV_FUSE=1` forces the legacy separate-projection path.
fn qkv_fuse_disabled() -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("FW_NO_QKV_FUSE").is_some())
}

fn project_qkv(
    fused: Option<&Linear>,
    q_lin: &Linear,
    k_lin: &Linear,
    v_lin: &Linear,
    n_state: usize,
    h: &Mat,
    cohort: bool,
) -> FwResult<(Mat, Mat, Mat)> {
    // Fused path: one GEMV over the `[3*n_state, n_state]` weight, then split
    // each output row's `[3*n_state]` into q|k|v `[n_state]`. The GEMV runs
    // through `Linear::forward`, so at tq==1 with `int8_attn_enabled()` (the
    // DEFAULT) it takes the int8 `gemv_i8` over the fused matrix's `w_i8` (built
    // by `quantize_if` at construction, decoder.rs ~712) — i.e. fusion and int8
    // COMPOSE; it is NOT an f16-only path. Only when int8_attn is off (or tq>1
    // prefill) does it use the fused f16 weight. Concatenate-then-quantize is
    // byte-identical to quantize-then-concatenate because `I8Mat` scales are
    // per-output-row. Bit-identical to the separate projections (same per-row dot
    // + bias), and no per-call OS-thread spawn. bd-b4hp.
    if let Some(qkv) = fused
        && !qkv_fuse_disabled()
    {
        let out = if cohort {
            qkv.forward_cohort(h)?
        } else {
            qkv.forward(h)?
        }; // [tq, 3*n_state]
        let tq = out.rows;
        let mut qd = Vec::with_capacity(tq * n_state);
        let mut kd = Vec::with_capacity(tq * n_state);
        let mut vd = Vec::with_capacity(tq * n_state);
        for r in 0..tq {
            let base = r * 3 * n_state;
            qd.extend_from_slice(&out.data[base..base + n_state]);
            kd.extend_from_slice(&out.data[base + n_state..base + 2 * n_state]);
            vd.extend_from_slice(&out.data[base + 2 * n_state..base + 3 * n_state]);
        }
        return Ok((
            Mat::from_vec(tq, n_state, qd),
            Mat::from_vec(tq, n_state, kd),
            Mat::from_vec(tq, n_state, vd),
        ));
    }

    // Fallback (f32 path / fusion disabled): k and v on spawned threads while q
    // computes here, so all three run concurrently. Kept for the f32 path and as
    // the `FW_NO_QKV_FUSE` escape hatch.
    crate::native_engine::plat::scope(|s| {
        let kh = s.spawn(move || {
            if cohort {
                k_lin.forward_cohort(h)
            } else {
                k_lin.forward(h)
            }
        });
        let vh = s.spawn(move || {
            if cohort {
                v_lin.forward_cohort(h)
            } else {
                v_lin.forward(h)
            }
        });
        let q = if cohort {
            q_lin.forward_cohort(h)?
        } else {
            q_lin.forward(h)?
        };
        Ok((q, kh.join().unwrap()?, vh.join().unwrap()?))
    })
}

/// In-place `dst += src` (same shape assumed; residual add).
fn add_into(dst: &mut Mat, src: &Mat) {
    for (d, &s) in dst.data.iter_mut().zip(src.data.iter()) {
        *d += s;
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::native_engine::find_model_file;
    use crate::native_engine::ggml::GgmlModel;

    /// Deterministic LCG -> f32 in [-1, 1), matching nn.rs's generator style.
    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 32) as u32
        }
        fn next_f32(&mut self) -> f32 {
            (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
        fn mat(&mut self, rows: usize, cols: usize) -> Mat {
            let data = (0..rows * cols).map(|_| self.next_f32() * 0.2).collect();
            Mat::from_vec(rows, cols, data)
        }
        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next_f32() * 0.2).collect()
        }
    }

    /// Synthetic decoder hyper-parameters for hermetic tests.
    const N_STATE: usize = 8;
    const N_HEAD: usize = 2;
    const N_LAYER: usize = 2;
    const N_VOCAB: usize = 16;
    const N_CTX: usize = 32;

    /// Build a small but structurally complete [`DecoderWeights`] in memory.
    pub(in crate::native_engine) fn synthetic_weights(seed: u64) -> DecoderWeights {
        let mut rng = Lcg::new(seed);
        let lin = |rng: &mut Lcg, out: usize, inp: usize, bias: bool| {
            // Store pre-transposed [in, out] directly (the f32 arm).
            Linear {
                w: WeightMat::F32(rng.mat(inp, out)),
                bias: if bias { Some(rng.vec(out)) } else { None },
                w_i8: None,
                w_i8_block: None,
                w_i4_pack: None,
            }
        };
        let ln = |rng: &mut Lcg| LayerNorm {
            w: {
                let mut v = rng.vec(N_STATE);
                for x in &mut v {
                    *x += 1.0; // keep scales near 1 for sane activations
                }
                v
            },
            b: rng.vec(N_STATE),
        };
        let mlp_hidden = 4 * N_STATE;
        let mut layers = Vec::new();
        for _ in 0..N_LAYER {
            layers.push(DecoderLayer {
                attn_ln: ln(&mut rng),
                attn_q: lin(&mut rng, N_STATE, N_STATE, true),
                attn_k: lin(&mut rng, N_STATE, N_STATE, false),
                attn_v: lin(&mut rng, N_STATE, N_STATE, true),
                attn_qkv: None,
                attn_out: lin(&mut rng, N_STATE, N_STATE, true),
                cross_attn_ln: ln(&mut rng),
                cross_attn_q: lin(&mut rng, N_STATE, N_STATE, true),
                cross_attn_k: lin(&mut rng, N_STATE, N_STATE, false),
                cross_attn_v: lin(&mut rng, N_STATE, N_STATE, true),
                cross_attn_out: lin(&mut rng, N_STATE, N_STATE, true),
                mlp_ln: ln(&mut rng),
                mlp_0: lin(&mut rng, mlp_hidden, N_STATE, true),
                mlp_2: lin(&mut rng, N_STATE, mlp_hidden, true),
            });
        }
        DecoderWeights {
            token_embedding: WeightMat::F32(rng.mat(N_VOCAB, N_STATE)),
            token_embedding_i8: None,
            positional_embedding: rng.mat(N_CTX, N_STATE),
            layers,
            ln: ln(&mut rng),
            n_state: N_STATE,
            n_head: N_HEAD,
            n_vocab: N_VOCAB,
            n_text_ctx: N_CTX,
        }
    }

    /// Convert the tiny f32 fixture to the production decode representations:
    /// natural f16 weights plus the same int8/block-int8 priorities used by the
    /// default single-token path.  (The fixture's width is 8, so packed int4's
    /// required 32-channel block is covered separately by the NN kernel test.)
    fn synthetic_quantized_weights(seed: u64) -> DecoderWeights {
        fn to_f16(linear: &mut Linear) {
            let converted = match &linear.w {
                WeightMat::F32(transposed) => {
                    let natural = transpose(transposed);
                    Some((
                        natural
                            .data
                            .iter()
                            .map(|&value| Float16::from_f32(value))
                            .collect::<Vec<_>>(),
                        natural.rows,
                        natural.cols,
                    ))
                }
                // The fixture is f32/f16-only; the wasm-only q8_0 arm never
                // appears here.
                WeightMat::F16 { .. } | WeightMat::Q8_0 { .. } => None,
            };
            if let Some((data, out, inp)) = converted {
                linear.w = WeightMat::F16 { data, out, inp };
            }
        }
        fn attach_i8(linear: &mut Linear) {
            if let WeightMat::F16 { data, out, inp } = &linear.w {
                linear.w_i8 = Some(nn::quantize_f16_to_i8(data, *out, *inp));
            }
        }
        fn attach_block_i8(linear: &mut Linear) {
            if let WeightMat::F16 { data, out, inp } = &linear.w {
                linear.w_i8_block = Some(nn::quantize_f16_to_i8_blocked(data, *out, *inp, N_STATE));
            }
        }

        let mut w = synthetic_weights(seed);
        for layer in &mut w.layers {
            for linear in [
                &mut layer.attn_q,
                &mut layer.attn_k,
                &mut layer.attn_v,
                &mut layer.attn_out,
                &mut layer.cross_attn_q,
                &mut layer.cross_attn_k,
                &mut layer.cross_attn_v,
                &mut layer.cross_attn_out,
                &mut layer.mlp_0,
                &mut layer.mlp_2,
            ] {
                to_f16(linear);
            }
            layer.attn_qkv = fuse_qkv(&layer.attn_q, &layer.attn_k, &layer.attn_v);
            if let Some(qkv) = &mut layer.attn_qkv {
                attach_i8(qkv);
            }
            attach_i8(&mut layer.attn_out);
            attach_i8(&mut layer.cross_attn_q);
            attach_i8(&mut layer.cross_attn_out);
            attach_i8(&mut layer.mlp_0);
            attach_block_i8(&mut layer.mlp_2);
        }
        if let WeightMat::F32(embedding) = &w.token_embedding {
            let data: Vec<Float16> = embedding
                .data
                .iter()
                .map(|&value| Float16::from_f32(value))
                .collect();
            w.token_embedding = WeightMat::F16 {
                data,
                out: N_VOCAB,
                inp: N_STATE,
            };
        }
        if let WeightMat::F16 { data, out, inp } = &w.token_embedding {
            w.token_embedding_i8 = Some(nn::quantize_f16_to_i8(data, *out, *inp));
        }
        w
    }

    fn noop_checkpoint() -> FwResult<()> {
        Ok(())
    }

    #[test]
    fn logits_all_matches_logits_last_per_position() {
        // Spec-decode Phase 1: batched verify logits MUST be byte-identical to calling
        // logits_last on each row — for BOTH the default f16 embedding path and the f32
        // path. (This is the byte-exactness the whole speculative-decode scheme rests on:
        // the verify's argmax per position must equal greedy's.)
        let mut w = synthetic_weights(0x0001_0617_5A11);
        let mut rng = Lcg::new(0x05EE_D106);
        let tq = 5;
        let x = rng.mat(tq, N_STATE);
        let check = |w: &DecoderWeights, tag: &str| {
            let all = logits_all(w, &x).unwrap();
            for t in 0..tq {
                let row =
                    Mat::from_vec(1, N_STATE, x.data[t * N_STATE..(t + 1) * N_STATE].to_vec());
                let one = logits_last(w, &row).unwrap();
                assert_eq!(
                    all[t * N_VOCAB..(t + 1) * N_VOCAB]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{tag} position {t}"
                );
            }
        };
        check(&w, "f32"); // synthetic default
        // Convert the embedding to f16 (the DEFAULT production form) and re-check.
        if let WeightMat::F32(emb) = &w.token_embedding {
            let data: Vec<Float16> = emb.data.iter().map(|&v| Float16::from_f32(v)).collect();
            w.token_embedding = WeightMat::F16 {
                data,
                out: N_VOCAB,
                inp: N_STATE,
            };
        }
        check(&w, "f16");
    }

    // Spec-decode Phase 1 amortization microbench: the verify reads the ~133 MB tied
    // embedding ONCE for K positions (gemv_f16_batch) vs K× (per-position gemv_f16).
    // cargo test --release --lib logits_all_amortization_perf -- --ignored --nocapture
    #[test]
    #[ignore = "perf microbench, not a correctness gate"]
    fn logits_all_amortization_perf() {
        use crate::native_engine::plat::Instant;
        let (n_vocab, n_state, k) = (51865usize, 1280usize, 8usize); // turbo vocab, K=8 verify batch
        let mut rng = Lcg::new(0x1061_75BE);
        let emb: Vec<Float16> = (0..n_vocab * n_state)
            .map(|_| Float16::from_f32((rng.next_f32() - 0.5) * 0.1))
            .collect();
        let x: Vec<f32> = (0..k * n_state).map(|_| rng.next_f32() - 0.5).collect();
        let mut sep = vec![0.0f32; k * n_vocab];
        let mut bat = vec![0.0f32; k * n_vocab];
        let (mut best_sep, mut best_bat) = (f64::MAX, f64::MAX);
        for _ in 0..20 {
            let t = Instant::now();
            for i in 0..k {
                nn::gemv_f16(
                    &emb,
                    n_vocab,
                    n_state,
                    &x[i * n_state..(i + 1) * n_state],
                    None,
                    &mut sep[i * n_vocab..(i + 1) * n_vocab],
                );
            }
            best_sep = best_sep.min(t.elapsed().as_secs_f64());
            let t = Instant::now();
            nn::gemv_f16_batch(&emb, n_vocab, n_state, &x, k, None, &mut bat);
            best_bat = best_bat.min(t.elapsed().as_secs_f64());
        }
        eprintln!(
            "logits verify amortization [vocab={n_vocab} K={k}]: {k}x-separate={:.1}ms batched={:.1}ms speedup={:.2}x",
            best_sep * 1e3,
            best_bat * 1e3,
            best_sep / best_bat
        );
    }

    #[test]
    fn layernorm_apply_into_matches_clone_apply() {
        // apply_into (the fused decode pre-norm) must be BYTE-identical to the
        // reference `{ let mut h = x.clone(); ln.apply(&mut h); h }`.
        let ln = LayerNorm {
            w: vec![0.9f32, 1.1, 1.0, 1.2, 0.8, 1.05, 0.95, 1.3],
            b: vec![0.01f32, -0.02, 0.0, 0.03, -0.01, 0.02, -0.03, 0.04],
        };
        // Decode uses [1, n_state]; also exercise multi-row for generality.
        for rows in [1usize, 3] {
            let data: Vec<f32> = (0..rows * 8)
                .map(|i| ((i as f32) * 0.37).sin() * 3.0 - 1.0)
                .collect();
            let x = Mat::from_vec(rows, 8, data);
            let mut reference = x.clone();
            ln.apply(&mut reference);
            let got = ln.apply_into(&x);
            assert_eq!((got.rows, got.cols), (reference.rows, reference.cols));
            assert_eq!(
                got.data, reference.data,
                "apply_into must be byte-identical to clone+apply (rows={rows})"
            );
        }
    }

    #[test]
    fn forward_step_shapes() {
        let w = synthetic_weights(1);
        let mut rng = Lcg::new(99);
        let enc = rng.mat(6, N_STATE);
        let mut st = DecoderState::new(&w, &enc).unwrap();
        assert_eq!(st.enc_frames(), 6);
        assert!(st.is_empty());

        let logits = forward_step(&w, &mut st, &[1], &noop_checkpoint).unwrap();
        assert_eq!(logits.len(), N_VOCAB);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert_eq!(st.len(), 1);

        let logits2 = forward_step(&w, &mut st, &[2], &noop_checkpoint).unwrap();
        assert_eq!(logits2.len(), N_VOCAB);
        assert_eq!(st.len(), 2);
    }

    #[test]
    fn vocabulary_prefill_uses_sot_after_carried_text_and_preserves_next_logits() {
        let mut quantized = synthetic_quantized_weights(21);
        // Compare full-prompt SOT rows with independent prefix forwards using
        // the same transformer arithmetic. Single-token int8 linear overrides
        // intentionally differ from multi-token f16 forwards; keep the f16
        // transformer and int8 tied-output projection for this fixture.
        for layer in &mut quantized.layers {
            for linear in [
                &mut layer.attn_out,
                &mut layer.cross_attn_q,
                &mut layer.cross_attn_out,
                &mut layer.mlp_0,
                &mut layer.mlp_2,
            ] {
                linear.w_i8 = None;
                linear.w_i8_block = None;
            }
            if let Some(qkv) = &mut layer.attn_qkv {
                qkv.w_i8 = None;
            }
        }
        let enc = Lcg::new(12).mat(6, N_STATE);
        for w in [synthetic_weights(21), quantized] {
            for (prompt, sot) in [
                (vec![1], 0),
                (vec![1, 2], 0),
                (vec![1, 2, 3], 0),
                (vec![5, 6, 1, 2, 3], 2),
            ] {
                let state = || DecoderState::new(&w, &enc).unwrap();
                let mut baseline = state();
                let next_ref = forward_step(&w, &mut baseline, &prompt, &noop_checkpoint).unwrap();
                let sot_ref =
                    forward_step(&w, &mut state(), &prompt[..=sot], &noop_checkpoint).unwrap();
                let mut st = state();
                let (next, separate) =
                    forward_prefill(&w, &mut st, &prompt, sot, &noop_checkpoint).unwrap();
                assert_eq!(st.len(), prompt.len());
                assert_eq!(next, next_ref);
                assert_eq!(separate.is_some(), sot + 1 < prompt.len());
                let observed = separate.as_deref().unwrap_or(&next);
                assert_eq!(observed.len(), sot_ref.len());
                for (actual, expected) in observed.iter().zip(sot_ref) {
                    assert!((actual - expected).abs() < 1e-4);
                }
                if separate.is_some() {
                    assert_ne!(observed, next.as_slice());
                }

                // Projecting SOT must not alter the KV continuation.
                let expected = forward_step(&w, &mut baseline, &[4], &noop_checkpoint).unwrap();
                let actual = forward_step(&w, &mut st, &[4], &noop_checkpoint).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn vocabulary_prefill_uses_sot_and_rejects_invalid_positions_without_advancing_state() {
        let w = synthetic_weights(21);
        let enc = Lcg::new(12).mat(6, N_STATE);
        for (prompt, sot) in [(vec![], 0), (vec![1, 2], 2), (vec![1, 2], usize::MAX)] {
            let mut st = DecoderState::new(&w, &enc).unwrap();
            assert!(matches!(
                forward_prefill(&w, &mut st, &prompt, sot, &noop_checkpoint),
                Err(FwError::InvalidRequest(_))
            ));
            assert!(st.is_empty());
        }
    }

    #[test]
    fn forward_step_batch_matches_independent_states() {
        let w = synthetic_quantized_weights(0x0BA7_C410);
        let mut rng = Lcg::new(0x00C0_4027);
        let encoders = [
            rng.mat(6, N_STATE),
            rng.mat(6, N_STATE),
            rng.mat(6, N_STATE),
        ];
        let mut scalar: Vec<DecoderState> = encoders
            .iter()
            .map(|enc| DecoderState::new(&w, enc).unwrap())
            .collect();
        let mut batched = scalar.clone();
        let tokens = [3, 5, 7];

        let expected: Vec<Vec<f32>> = scalar
            .iter_mut()
            .zip(tokens)
            .map(|(st, token)| forward_step(&w, st, &[token], &noop_checkpoint).unwrap())
            .collect();
        let actual = {
            let mut refs: Vec<&mut DecoderState> = batched.iter_mut().collect();
            forward_step_batch(&w, &mut refs, &tokens, &noop_checkpoint).unwrap()
        };
        for (stream, (expected, actual)) in expected.iter().zip(&actual).enumerate() {
            assert_eq!(
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "cohort stream {stream} changed logits"
            );
        }

        // The private KV caches must also be identical: a second scalar step
        // from each state produces the same logits after the batched advance.
        for (stream, (scalar, batched)) in scalar.iter_mut().zip(&mut batched).enumerate() {
            let expected = forward_step(&w, scalar, &[11], &noop_checkpoint).unwrap();
            let actual = forward_step(&w, batched, &[11], &noop_checkpoint).unwrap();
            assert_eq!(
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "cohort stream {stream} changed its KV continuation"
            );
        }
    }

    #[test]
    fn incremental_equals_batch_for_last_logits() {
        let w = synthetic_weights(2);
        let mut rng = Lcg::new(7);
        let enc = rng.mat(6, N_STATE);
        let (a, b) = (3i32, 5i32);

        // Incremental: feed [a] then [b]; keep the b-logits.
        let mut st_inc = DecoderState::new(&w, &enc).unwrap();
        let _ = forward_step(&w, &mut st_inc, &[a], &noop_checkpoint).unwrap();
        let inc_b = forward_step(&w, &mut st_inc, &[b], &noop_checkpoint).unwrap();

        // Batch: feed [a, b] in one shot; logits are for the last token (b).
        let mut st_batch = DecoderState::new(&w, &enc).unwrap();
        let batch_b = forward_step(&w, &mut st_batch, &[a, b], &noop_checkpoint).unwrap();

        let max = inc_b
            .iter()
            .zip(&batch_b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max < 1e-4, "incremental vs batch last-logit diff {max}");
    }

    #[test]
    fn retry_prefill_retains_exact_logits_across_competing_continuations() {
        let w = synthetic_weights(2026);
        let enc = Lcg::new(17).mat(6, N_STATE);
        let prompt = [1, 5, 2];
        let mut reused = DecoderState::new(&w, &enc).unwrap();
        let saved = forward_prefill(&w, &mut reused, &prompt, 1, &noop_checkpoint).unwrap();
        assert!(saved.1.is_some());

        for choice in [[2, 7], [3, 6], [5, 1]] {
            let mut fresh = DecoderState::new(&w, &enc).unwrap();
            let output = forward_prefill(&w, &mut fresh, &prompt, 1, &noop_checkpoint).unwrap();
            assert_eq!(saved, output);
            reused.rewind_to_prompt(prompt.len());
            assert!(reused.cross_attn_weights().is_empty());
            reused.record_cross_attn = true;
            fresh.record_cross_attn = true;
            for token in choice {
                let actual = forward_step(&w, &mut reused, &[token], &noop_checkpoint).unwrap();
                let expected = forward_step(&w, &mut fresh, &[token], &noop_checkpoint).unwrap();
                assert_eq!(actual, expected, "stale candidate K/V for token {token}");
            }
            reused.record_cross_attn = false;
        }

        // A prompt reset (or a hotter rung that omits carried history) must
        // discard every prior text row but can still reuse the acoustic K/V.
        let mut fresh = DecoderState::new(&w, &enc).unwrap();
        reused.reset();
        let bare_sot = [1];
        assert_eq!(
            forward_prefill(&w, &mut reused, &bare_sot, 0, &noop_checkpoint).unwrap(),
            forward_prefill(&w, &mut fresh, &bare_sot, 0, &noop_checkpoint).unwrap(),
        );
    }

    #[test]
    fn clone_forwards_identically() {
        // Beam-search fork primitive (bd-6goy): a cloned DecoderState must be a
        // faithful copy — forwarding the same continuation through the original
        // and its clone yields BIT-IDENTICAL logits, and the clone advancing does
        // not disturb the original (independent KV caches). This is the exact
        // invariant per-hypothesis KV forking depends on.
        let w = synthetic_weights(3);
        let mut rng = Lcg::new(2024);
        let enc = rng.mat(6, N_STATE);

        // Prefill a shared prefix, then fork.
        let mut original = DecoderState::new(&w, &enc).unwrap();
        let _ = forward_step(&w, &mut original, &[1, 2, 3], &noop_checkpoint).unwrap();
        let mut forked = original.clone();
        assert_eq!(forked.len(), original.len());
        assert_eq!(forked.enc_frames(), original.enc_frames());

        // Same continuation token → bit-identical logits from both.
        let a = forward_step(&w, &mut original, &[4], &noop_checkpoint).unwrap();
        let b = forward_step(&w, &mut forked, &[4], &noop_checkpoint).unwrap();
        assert_eq!(
            a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "cloned state must forward bit-identically"
        );

        // Clone independence: clones are DEEP (independent KV caches), so a third
        // clone diverging on a different token must not perturb two sibling
        // clones that take the same step. Fork the shared len-3 prefix three ways;
        // diverge one; the other two, fed the same token, stay bit-identical.
        let mut base = DecoderState::new(&w, &enc).unwrap();
        let _ = forward_step(&w, &mut base, &[1, 2, 3], &noop_checkpoint).unwrap();
        let mut sib1 = base.clone();
        let mut sib2 = base.clone();
        let mut diverge = base.clone();
        let _ = forward_step(&w, &mut diverge, &[7], &noop_checkpoint).unwrap();
        let s1 = forward_step(&w, &mut sib1, &[5], &noop_checkpoint).unwrap();
        let s2 = forward_step(&w, &mut sib2, &[5], &noop_checkpoint).unwrap();
        assert_eq!(
            s1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            s2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "a diverging sibling clone must not corrupt the others (deep KV copy)"
        );
    }

    #[test]
    fn causality_earlier_logits_independent_of_future() {
        // Batch [a, b1] vs [a, b2]: the logits *for position a* (recomputed by
        // taking the first row) must be identical regardless of the later
        // token, since self-attention is causal. We verify by comparing the
        // a-logits obtained from two separate single-token incremental decodes
        // that share the same prefix but diverge afterward.
        let w = synthetic_weights(3);
        let mut rng = Lcg::new(11);
        let enc = rng.mat(6, N_STATE);
        let a = 4i32;

        let mut st1 = DecoderState::new(&w, &enc).unwrap();
        let a_logits_1 = forward_step(&w, &mut st1, &[a], &noop_checkpoint).unwrap();
        // Alter a LATER token in st1.
        let _ = forward_step(&w, &mut st1, &[7], &noop_checkpoint).unwrap();

        let mut st2 = DecoderState::new(&w, &enc).unwrap();
        let a_logits_2 = forward_step(&w, &mut st2, &[a], &noop_checkpoint).unwrap();
        let _ = forward_step(&w, &mut st2, &[9], &noop_checkpoint).unwrap();

        // The a-logits captured *before* the divergent token are identical.
        for (x, y) in a_logits_1.iter().zip(&a_logits_2) {
            assert!((x - y).abs() < 1e-6, "a-logits changed: {x} vs {y}");
        }
    }

    #[test]
    fn cross_attn_dependence_on_encoder_out() {
        let w = synthetic_weights(4);
        let mut rng = Lcg::new(13);
        let enc_a = rng.mat(6, N_STATE);
        let mut enc_b = enc_a.clone();
        for v in &mut enc_b.data {
            *v += 0.5; // perturb the encoder output
        }

        let mut st_a = DecoderState::new(&w, &enc_a).unwrap();
        let la = forward_step(&w, &mut st_a, &[1], &noop_checkpoint).unwrap();

        let mut st_b = DecoderState::new(&w, &enc_b).unwrap();
        let lb = forward_step(&w, &mut st_b, &[1], &noop_checkpoint).unwrap();

        let changed = la.iter().zip(&lb).any(|(x, y)| (x - y).abs() > 1e-4);
        assert!(changed, "logits should depend on encoder_out");
    }

    #[test]
    fn cross_attn_recording_shape_and_normalization() {
        let w = synthetic_weights(5);
        let mut rng = Lcg::new(17);
        let enc_frames = 6;
        let enc = rng.mat(enc_frames, N_STATE);
        let mut st = DecoderState::new(&w, &enc).unwrap();
        st.record_cross_attn = true;

        let n_tokens = 3;
        let toks = [1i32, 2, 3];
        let _ = forward_step(&w, &mut st, &toks, &noop_checkpoint).unwrap();

        let rec = st.cross_attn_weights();
        // One [tokens, enc_frames] matrix per (layer, head).
        assert_eq!(rec.len(), N_LAYER * N_HEAD);
        for m in rec {
            assert_eq!(m.rows, n_tokens);
            assert_eq!(m.cols, enc_frames);
            // Each query row is a softmax distribution: sums to ~1.
            for r in 0..m.rows {
                let s: f32 = m.row(r).iter().sum();
                assert!((s - 1.0).abs() < 1e-4, "cross-attn row sum {s} != 1");
                assert!(m.row(r).iter().all(|&v| v >= 0.0));
            }
        }
    }

    #[test]
    fn selected_heads_preserve_decoder_logits_and_dtw_without_retaining_other_scores() {
        let weights = synthetic_weights(5);
        let enc = Lcg::new(17).mat(12, N_STATE);
        let mut dense = DecoderState::new(&weights, &enc).unwrap();
        dense.record_cross_attn = true;
        let mut sparse = dense.clone();
        let heads = [(1, 1)];
        sparse.select_recording_heads(&heads);
        let tokens = [1, 2, 3, 4, 5];
        let reference = forward_step(&weights, &mut dense, &tokens, &noop_checkpoint).unwrap();
        let actual = forward_step(&weights, &mut sparse, &tokens, &noop_checkpoint).unwrap();
        assert_eq!(actual, reference);
        let recorded = sparse.cross_attn_weights();
        assert_eq!(recorded.len(), N_LAYER * N_HEAD);
        assert_eq!(
            recorded.iter().map(|head| head.data.len()).sum::<usize>(),
            heads.len() * tokens.len() * enc.rows,
        );
        for (slot, head) in recorded.iter().enumerate() {
            if heads.contains(&(slot / N_HEAD, slot % N_HEAD)) {
                assert_eq!(head.data, dense.cross_attn_weights()[slot].data);
            } else {
                assert!(head.data.is_empty());
            }
        }
        let align = |state: &DecoderState| {
            super::super::dtw::token_timestamps(
                state.cross_attn_weights(), N_HEAD, &heads, 1, 2, enc.rows, 7,
            )
        };
        let expected = align(&dense);
        assert_eq!(expected.len(), 2);
        assert_eq!(align(&sparse), expected);
    }

    #[test]
    fn recording_off_by_default() {
        let w = synthetic_weights(6);
        let mut rng = Lcg::new(19);
        let enc = rng.mat(6, N_STATE);
        let mut st = DecoderState::new(&w, &enc).unwrap();
        let _ = forward_step(&w, &mut st, &[1, 2], &noop_checkpoint).unwrap();
        assert!(st.cross_attn_weights().is_empty());
    }

    #[test]
    fn reset_clears_cache() {
        let w = synthetic_weights(7);
        let mut rng = Lcg::new(23);
        let enc = rng.mat(6, N_STATE);
        let mut st = DecoderState::new(&w, &enc).unwrap();
        let l1 = forward_step(&w, &mut st, &[3], &noop_checkpoint).unwrap();
        let _ = forward_step(&w, &mut st, &[4], &noop_checkpoint).unwrap();
        assert_eq!(st.len(), 2);
        st.reset();
        assert!(st.is_empty());
        // After reset, decoding the same first token reproduces its logits.
        let l1b = forward_step(&w, &mut st, &[3], &noop_checkpoint).unwrap();
        for (x, y) in l1.iter().zip(&l1b) {
            assert!((x - y).abs() < 1e-6, "reset should restore initial state");
        }
    }

    #[test]
    fn checkpoint_cancellation_propagates() {
        let w = synthetic_weights(8);
        let mut rng = Lcg::new(29);
        let enc = rng.mat(6, N_STATE);
        let mut st = DecoderState::new(&w, &enc).unwrap();
        let cancel = || -> FwResult<()> { Err(FwError::Cancelled("stop".into())) };
        let err = forward_step(&w, &mut st, &[1], &cancel);
        // With N_LAYER=2, the checkpoint fires once (between layer 0 and 1).
        assert!(matches!(err, Err(FwError::Cancelled(_))));
    }

    #[test]
    fn rejects_bad_inputs() {
        let w = synthetic_weights(9);
        let mut rng = Lcg::new(31);
        let enc = rng.mat(6, N_STATE);
        let mut st = DecoderState::new(&w, &enc).unwrap();
        // Empty batch.
        assert!(forward_step(&w, &mut st, &[], &noop_checkpoint).is_err());
        // Out-of-range token id.
        assert!(forward_step(&w, &mut st, &[N_VOCAB as i32], &noop_checkpoint).is_err());
        // Negative token id.
        assert!(forward_step(&w, &mut st, &[-1], &noop_checkpoint).is_err());
        // Encoder width mismatch.
        let bad_enc = Mat::zeros(6, N_STATE + 1);
        assert!(DecoderState::new(&w, &bad_enc).is_err());
    }

    /// Gated: validate `from_ggml` against the real tiny.en model and run a
    /// zero-encoder forward, asserting a finite, valid-id logits vector.
    #[test]
    fn real_tiny_en_from_ggml_and_forward() {
        let Some(path) = find_model_file("tiny.en") else {
            eprintln!("SKIP real_tiny_en_from_ggml_and_forward: ggml-tiny.en.bin not found");
            return;
        };
        let model = GgmlModel::load(&path).expect("load tiny.en");
        let w = DecoderWeights::from_ggml(&model).expect("from_ggml");
        assert_eq!(w.n_vocab(), 51864);
        assert_eq!(w.n_state(), 384);
        assert_eq!(w.n_head(), 6);
        assert_eq!(w.n_layer(), 4);
        assert_eq!(w.n_text_ctx(), 448);

        // Zero encoder output [1500, 384]; build state and forward the SOT
        // token (50257 is whisper's <|startoftranscript|> for tiny.en).
        let enc = Mat::zeros(1500, 384);
        let mut st = DecoderState::new(&w, &enc).expect("decoder state");
        let sot = 50257i32;
        let logits = forward_step(&w, &mut st, &[sot], &noop_checkpoint).expect("forward");
        assert_eq!(logits.len(), 51864);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "logits must be finite"
        );
        let argmax = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert!(argmax < 51864, "argmax {argmax} must be a valid id");
    }

    /// bd-4ep1 probe: `project_qkv`'s fused path documents itself as
    /// bit-identical to the three separate projections ("concat-then-quantize
    /// is byte-identical … same per-row dot + bias"), yet `FW_NO_QKV_FUSE=1`
    /// flips the tiled-jfk pin on Linux x86_64. This settles the claim at
    /// unit level on the production int8 path (default-on) and the f16
    /// prefill path, at tq=1 (decode) and tq>1 (prefill).
    fn qkv_probe_linear(tag: u64) -> Linear {
        const N: usize = 64;
        let mut s = 0xDEAD_BEEF_CAFE_BABE_u64 ^ tag;
        let next = |s: &mut u64| {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            ((*s >> 40) as f32 / 8_388_608.0 - 1.0) * 0.05_f32
        };
        let mut data = Vec::with_capacity(N * N);
        for _ in 0..N * N {
            data.push(ft_core::Float16::from_f32(next(&mut s)));
        }
        let bias = (0..N).map(|_| next(&mut s)).collect();
        Linear {
            w: WeightMat::F16 {
                data,
                out: N,
                inp: N,
            },
            bias: Some(bias),
            w_i8: None,
            w_i8_block: None,
            w_i4_pack: None,
        }
    }

    #[test]
    fn qkv_fusion_bit_identity_int8_decode_and_f16_prefill() {
        let q = qkv_probe_linear(1);
        let k = qkv_probe_linear(2);
        let v = qkv_probe_linear(3);
        let gate = crate::native_engine::int8_attn_enabled();
        let fused = fuse_qkv(&q, &k, &v).map(|l| l.quantize_if(gate));
        let qs = q.clone().quantize_if(gate);
        let ks = k.clone().quantize_if(gate);
        let vs = v.clone().quantize_if(gate);
        assert!(fused.as_ref().is_some_and(|l| l.w_i8.is_some()) || !gate);

        let bits = |m: &Mat| m.data.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for tq in [1_usize, 3] {
            let mut s = 0xF00Du64 ^ tq as u64;
            let mut hd = Vec::with_capacity(tq * 64);
            for _ in 0..tq * 64 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                hd.push(((s >> 40) as f32 / 8_388_608.0 - 1.0) * 0.5);
            }
            let h = Mat::from_vec(tq, 64, hd);
            let (fq, fk, fv) = project_qkv(fused.as_ref(), &qs, &ks, &vs, 64, &h, false).unwrap();
            let (sq, sk, sv) = project_qkv(None, &qs, &ks, &vs, 64, &h, false).unwrap();
            assert_eq!(bits(&fq), bits(&sq), "q diverged at tq={tq}");
            assert_eq!(bits(&fk), bits(&sk), "k diverged at tq={tq}");
            assert_eq!(bits(&fv), bits(&sv), "v diverged at tq={tq}");
            eprintln!("qkv fusion bit-identity holds at tq={tq} (int8 gate on: {gate})");
        }

        const NS: usize = 384;
        let mk = |tag: u64| -> Linear {
            let mut s = 0xABCDEF_u64 ^ tag;
            let mut data = Vec::with_capacity(NS * NS);
            for _ in 0..NS * NS {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                data.push(Float16::from_f32(
                    ((s >> 40) as f32 / 8_388_608.0 - 1.0) * 0.05,
                ));
            }
            let bias = (0..NS)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s >> 40) as f32 / 8_388_608.0 - 1.0) * 0.05
                })
                .collect();
            Linear {
                w: WeightMat::F16 {
                    data,
                    out: NS,
                    inp: NS,
                },
                bias: Some(bias),
                w_i8: None,
                w_i8_block: None,
                w_i4_pack: None,
            }
        };
        let q2 = mk(11);
        let k2 = mk(12);
        let v2 = mk(13);
        let fused2 = fuse_qkv(&q2, &k2, &v2).map(|l| l.quantize_if(gate));
        let qs2 = q2.clone().quantize_if(gate);
        let ks2 = k2.clone().quantize_if(gate);
        let vs2 = v2.clone().quantize_if(gate);
        let mut s = 0xBEEFu64;
        let mut hd = Vec::with_capacity(2 * NS);
        for _ in 0..2 * NS {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            hd.push(((s >> 40) as f32 / 8_388_608.0 - 1.0) * 0.5);
        }
        let h2 = Mat::from_vec(2, NS, hd);
        for cohort in [false, true] {
            let (fq, fk, fv) =
                project_qkv(fused2.as_ref(), &qs2, &ks2, &vs2, NS, &h2, cohort).unwrap();
            let (sq, sk, sv) = project_qkv(None, &qs2, &ks2, &vs2, NS, &h2, cohort).unwrap();
            assert_eq!(bits(&fq), bits(&sq), "q diverged n=384 cohort={cohort}");
            assert_eq!(bits(&fk), bits(&sk), "k diverged n=384 cohort={cohort}");
            assert_eq!(bits(&fv), bits(&sv), "v diverged n=384 cohort={cohort}");
            eprintln!("qkv fusion bit-identity holds at n=384 cohort={cohort}");
        }

        // bd-4ep1 cross-platform fingerprints: identical inputs through the
        // production paths must produce identical BITS on every target if
        // our own kernels are platform-consistent. Any aarch64/x86_64
        // difference below localizes the divergence to a specific stage.
        let fp = |m: &Mat| {
            m.data.iter().fold(0xC0FFEEu64, |h, f| {
                h.rotate_left(7) ^ (f.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            })
        };
        let (fq1, fk1, fv1) =
            project_qkv(fused2.as_ref(), &qs2, &ks2, &vs2, NS, &h2, false).unwrap();
        eprintln!(
            "FP384-prefill q={:016x} k={:016x} v={:016x}",
            fp(&fq1),
            fp(&fk1),
            fp(&fv1)
        );
    }
}
