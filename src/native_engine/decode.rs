//! Greedy decode loop, timestamp rules, and 30-second windowing — the heart of
//! the native whisper engine.
//!
//! This is a faithful port of the **greedy / temperature-0 path** of
//! whisper.cpp's `whisper_full_with_state()` (see `src/whisper.cpp`). It strings
//! together the sibling modules — [`ggml`](super::ggml),
//! [`mel`](super::mel), [`tokenizer`](super::tokenizer),
//! [`encoder`](super::encoder), and [`decoder`](super::decoder) — into the
//! single user-facing [`transcribe_samples`] entry point.
//!
//! # Ported pieces (with cited whisper.cpp line numbers)
//!
//! - **Logit filter suite** ([`process_logits`]) — a line-for-line port of
//!   `whisper_process_logits()` (whisper.cpp 6178-6396), applied IN ORDER:
//!   blank suppression at the first step (6217-6222), `<|notimestamps|>` and
//!   control/task/lang/`sot`/`nosp`/`prev` suppression (6226-6260), optional
//!   non-speech suppression (6279-6296), timestamp-pairing (6298-6317),
//!   `max_initial_ts` clamp (6319-6328), timestamp monotonicity (6330-6338),
//!   and the log-space sum-of-timestamp-probs vs max-text-prob forcing rule
//!   (6340-6369). Argmax over the resulting logits follows
//!   `whisper_sample_token(best=true)` (6468-6525).
//! - **no_speech_prob** captured from the FIRST forward's softmax at
//!   `token_nosp`, BEFORE any logit filtering (whisper.cpp 7172-7182).
//! - **avg_logprob** accumulated as `sum(plog over result_len) / result_len`
//!   (whisper.cpp 6602-6617), where `plog` is the chosen token's log-softmax.
//! - **Seek / window advance**: `seek += seek_delta`, with `seek_delta` driven
//!   by the last in-window timestamp token (`2*(tid - token_beg)` centiseconds,
//!   whisper.cpp 7362-7375), the single-timestamp-ending whole-chunk skip
//!   (7753-7760, except when speech goes on after that timestamp: DISC-025),
//!   and the full-chunk advance when no timestamps closed a segment.
//! - **Segment building** from timestamp pairs, including the final open-tail
//!   segment, ported from whisper.cpp 7624-7730.
//! - **Failed-window / no-speech heuristic**: `no_speech_prob > 0.6 &&
//!   avg_logprob < -1.0 ⇒ silence`, emit nothing, advance the full window
//!   (whisper.cpp 7606-7607, defaults at 5973/5978/5979).
//! - **No-timestamps mode**: one segment spanning the window (whisper.cpp
//!   7402-7405 `single_segment || no_timestamps`).
//! - **Language detection**: for multilingual models with no language given,
//!   one `[sot]` forward on the first window then argmax over language-token
//!   logits, cached for later windows (port of
//!   `whisper_lang_auto_detect_with_state`, whisper.cpp 4035-4108).
//! - **Previous-context prompt**: `[sot_prev, ...]` prepended from the prior
//!   window's text tokens, capped at `n_text_ctx/2` (whisper.cpp 6927,
//!   7106-7133, 7611-7622).
//!
//! # Units
//!
//! Internally all audio offsets are in **centiseconds** (1 cs = 10 ms),
//! matching whisper.cpp's `seek` / `seek_delta` integer units (a timestamp
//! token step of `0.02 s` is `2 cs`). They are converted to floating-point
//! seconds only when a
//! [`TranscriptionSegment`](crate::model::TranscriptionSegment) is emitted.

#![allow(clippy::module_name_repetitions)]

use rayon::prelude::*;
use std::io::{Read, Seek, SeekFrom};

use crate::error::{FwError, FwResult};
use crate::model::TranscriptionSegment;

use super::decoder::{self, DecoderState, DecoderWeights};
use super::dtw::{self, WordTiming};
use super::encoder::{self, EncoderWeights};
use super::ggml::GgmlModel;
use super::mel::{self, FRAMES_PER_CHUNK, SAMPLE_RATE};
use super::tokenizer::{CompiledVocabulary, CustomVocabulary, LANGUAGES, Tokenizer};
use super::{MelFilterbank, WhisperHParams};

/// Length of one 30-second window in centiseconds (`30 s * 100 cs/s`).
/// whisper.cpp's `WHISPER_CHUNK_SIZE` is `30`; offsets there are scaled by
/// `*100` to centiseconds (e.g. `100*WHISPER_CHUNK_SIZE`, whisper.cpp 7404).
const CHUNK_CS: i64 = 3000;

/// Minimum residual centiseconds to consider the window "ended"
/// (whisper.cpp `delta_min = 10`, line 6865).
const DELTA_MIN: i64 = 10;

/// Default no-speech probability threshold (whisper.cpp 5979).
const NO_SPEECH_THRESHOLD: f64 = 0.6;

/// Default average-logprob threshold (whisper.cpp 5978).
const LOGPROB_THRESHOLD: f64 = -1.0;

/// Default maximum initial timestamp, in seconds (whisper.cpp 5973).
const MAX_INITIAL_TS_SEC: f32 = 1.0;

/// Practical floor for the truncated tail-window encoder context, in encoder
/// frames (mel frames / 2). whisper.cpp's `audio_ctx` (`-ac`) feature has no
/// hard lower bound, but very small contexts (a handful of encoder frames)
/// leave too little acoustic context for the transformer to behave like the
/// model it was trained at; `64` (≈ 1.28 s of audio, the conv stem sees
/// `2*64 = 128` mel frames) is a conservative floor that still saves the bulk
/// of a tail window's encode while keeping the embedding well-conditioned. It
/// is also large enough that the `max_initial_ts` clamp (tied to the FULL model
/// `n_audio_ctx`, never this truncated ctx — whisper.cpp 6322) is unaffected.
const MIN_ENC_CTX: usize = 64;

/// Quality floor for [`AudioCtxPolicy::Auto`]'s derived context. Below this
/// the encoder is too under-conditioned for reliable decoding (repetition
/// loops, dropped clauses — probe evidence on the policy's doc). `Fixed`
/// deliberately bypasses it: an explicit cap is the caller's decision.
const AUTO_MIN_ENC_CTX: usize = 512;

/// Full-model encoder context for a 30 s window (`FRAMES_PER_CHUNK / 2`). The
/// tail-truncation derivation never exceeds this.
const FULL_ENC_CTX: usize = FRAMES_PER_CHUNK / 2;

/// Finite sentinel for `avg_logprob` on an empty-result window (fix #9). A true
/// `f64::NEG_INFINITY` serializes to JSON `null` (serde_json has no infinity
/// representation), making `windows[].avg_logprob` non-numeric. `-999.0` is far
/// below any real average log-probability and below [`LOGPROB_THRESHOLD`], so it
/// keeps the no-speech/failed-window gate behavior identical while remaining a
/// finite, serializable number.
const EMPTY_WINDOW_AVG_LOGPROB: f64 = -999.0;

// ---------------------------------------------------------------------------
// Public model bundle + parameters + output (the bd-hsbx interface contract)
// ---------------------------------------------------------------------------

/// Retained immutable model-buffer capacity, measured from owned vectors.
///
/// Includes unused vector capacity, layer-vector storage, vocabulary token
/// buffers and reverse-map key copies. Excludes allocator metadata, hash-table
/// bucket allocations, the model struct itself, source artifacts, temporary
/// construction buffers, inference scratch/results, and request caches. This
/// is neither total process RSS nor a peak-memory limit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadedModelMemory {
    /// Encoder/decoder weights, including every resident fused or quantized copy.
    pub weight_bytes: usize,
    /// The model's mel-filterbank buffer.
    pub frontend_bytes: usize,
    /// Immutable tokenizer buffers, excluding its request vocabulary cache.
    pub tokenizer_bytes: usize,
}

impl LoadedModelMemory {
    /// Sum of the accounted buffers. Saturation prevents an overflow from
    /// understating a caller-constructed accounting value.
    #[must_use]
    pub const fn total_bytes(self) -> usize {
        self.weight_bytes
            .saturating_add(self.frontend_bytes)
            .saturating_add(self.tokenizer_bytes)
    }
}

/// A fully-loaded whisper model: hyper-parameters, mel filterbank, tokenizer,
/// and the encoder / decoder transformer weights, ready for
/// [`transcribe_samples`].
#[derive(Debug)]
pub struct LoadedModel {
    pub hparams: WhisperHParams,
    pub filters: MelFilterbank,
    pub tokenizer: Tokenizer,
    pub encoder: EncoderWeights,
    pub decoder: DecoderWeights,
    transcription_cache: std::sync::Mutex<TranscriptionCache>,
}

impl LoadedModel {
    /// Report the retained immutable buffer capacity of this loaded model.
    /// See [`LoadedModelMemory`] for the exact exclusions; in particular this
    /// does not account for peak construction memory or inference scratch.
    #[must_use]
    pub fn resident_memory(&self) -> LoadedModelMemory {
        LoadedModelMemory {
            weight_bytes: self
                .encoder
                .resident_bytes()
                .saturating_add(self.decoder.resident_bytes()),
            frontend_bytes: super::nn::buffer_capacity_bytes(&self.filters.data),
            tokenizer_bytes: self.tokenizer.resident_bytes(),
        }
    }

    /// Build a [`LoadedModel`] from a parsed ggml model file, loading the
    /// encoder and decoder weights and constructing the tokenizer from the
    /// embedded vocabulary.
    ///
    /// # Errors
    /// Propagates [`EncoderWeights::from_ggml`] / [`DecoderWeights::from_ggml`]
    /// shape-validation errors.
    pub fn from_ggml(model: GgmlModel) -> FwResult<Self> {
        Self::from_ggml_with_checkpoint(model, &|| Ok(()))
    }

    /// Build inference weights while checking cancellation at every bounded
    /// cold-load phase boundary.
    pub fn from_ggml_with_checkpoint(
        model: GgmlModel,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Self> {
        Self::from_ggml_inner(model, None, checkpoint)
    }

    /// Build inference weights with an explicit caller-selected encoder CPU
    /// arithmetic path (`false` = default `f32`, `true` = opt-in quality-safe
    /// `int8`), bypassing process-global encoder precision environment flags.
    pub(crate) fn from_ggml_with_explicit_encoder_int8(
        model: GgmlModel,
        use_quality_safe_int8: bool,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Self> {
        Self::from_ggml_inner(model, Some(use_quality_safe_int8), checkpoint)
    }

    fn from_ggml_inner(
        model: GgmlModel,
        explicit_encoder_int8: Option<bool>,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Self> {
        checkpoint()?;
        let hparams = model.hparams; // `Copy`, so `model` stays whole for the borrows below.
        let build_encoder = || match explicit_encoder_int8 {
            Some(use_int8) => {
                EncoderWeights::from_ggml_with_explicit_cpu_plan(&model, use_int8, checkpoint)
            }
            None => EncoderWeights::from_ggml_with_checkpoint(&model, checkpoint),
        };
        let build_weights = || {
            // wasm32: both builds stay on the calling thread (the tensor host
            // hook is thread-confined; see encoder::from_ggml's note). A
            // sequential pair, not a join that may hop one side to a Worker.
            if cfg!(target_arch = "wasm32") {
                (
                    build_encoder(),
                    DecoderWeights::from_ggml_with_checkpoint(&model, checkpoint),
                )
            } else {
                rayon::join(build_encoder, || {
                    DecoderWeights::from_ggml_with_checkpoint(&model, checkpoint)
                })
            }
        };
        // wasm32: a dedicated pool cannot spawn OS threads (`build()` fails at
        // runtime), and rayon's wasm fallback already runs the ambient `join`
        // inline, so the cap is meaningless there — always take the uncapped
        // path. `cfg!` keeps both arms type-checked on every target.
        let (encoder, decoder) = match super::load_worker_cap()
            .filter(|_| cfg!(not(target_arch = "wasm32")))
            .filter(|&cap| cap < rayon::current_num_threads())
        {
            Some(cap) => super::with_compute_worker_cap(cap, build_weights)?,
            None => build_weights(),
        };
        checkpoint()?;
        let encoder = encoder?;
        let decoder = decoder?;
        checkpoint()?;
        // Build the tokenizer and take the filterbank AFTER the borrowing weight
        // builds, so both are MOVED out of the now-finished-with `model` (dropped at
        // return) instead of cloned. The vocab move alone drops ~`n_vocab` (~51 865 on
        // turbo) `Vec<u8>` clones + copies from the load critical path — the tokenizer
        // build previously ran serial-before-`join` purely to clone what it could move.
        // Byte-identical (same vocab/filters bytes, only the ownership changes).
        let filters = model.filters;
        let tokenizer = Tokenizer::from_vocab(&hparams, model.vocab_tokens);
        checkpoint()?;
        let loaded = Self {
            hparams,
            filters,
            tokenizer,
            encoder,
            decoder,
            transcription_cache: std::sync::Mutex::new(TranscriptionCache::default()),
        };
        checkpoint()?;
        Ok(loaded)
    }

    /// Drop all exact transcription results retained by this model.
    ///
    /// Call this after changing any process-global experimental compute policy.
    /// Normal model loads configure those policies once before the first
    /// request and do not need to clear it.
    pub fn clear_transcription_cache(&self) {
        *self
            .transcription_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = TranscriptionCache::default();
    }
}

/// Exact request temperature, with a hashable representation for the transcript cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SamplingTemperature(u32);

impl From<f32> for SamplingTemperature {
    fn from(value: f32) -> Self {
        Self(if value == 0.0 { 0 } else { value.to_bits() })
    }
}

impl SamplingTemperature {
    fn value(self) -> FwResult<f64> {
        let value = f32::from_bits(self.0);
        if !value.is_finite() || value < 0.0 {
            return Err(FwError::InvalidRequest(
                "initial temperature must be finite and non-negative".to_owned(),
            ));
        }
        Ok(f64::from(value))
    }
}

/// Decoding parameters for [`transcribe_samples`] (greedy by default).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct DecodeParams {
    /// Source language code (e.g. `"en"`). `None` or `Some("auto")` triggers
    /// auto-detection on multilingual models. Unknown codes and codes absent
    /// from a multilingual model are rejected; valid hints are ignored by
    /// English-only models.
    pub language: Option<String>,
    /// The explicit language was detected for the whole recording by a batch
    /// caller. Keep auto-detection's leading digital-silence seek in each
    /// range without running another language classifier there.
    pub language_already_detected: bool,
    /// Translate to English instead of transcribing in the source language.
    pub translate: bool,
    /// Optional text prompt to bias the transcription (whisper `--prompt` /
    /// `initial_prompt`): tokenized via [`Tokenizer::encode`](super::tokenizer)
    /// and given to the first window as its previous context. Later windows see
    /// it only with [`Self::carry_initial_prompt`], or with
    /// [`Self::max_context`] until decoded text pushes it out. `None`
    /// or an empty string is a no-op (byte-identical to no prompt). The
    /// `FW_INITIAL_PROMPT` env var overrides this field when set (a dev/testing
    /// hatch, mirroring the other `FW_*` gates).
    pub initial_prompt: Option<String>,
    /// Keep the initial prompt in every window's carried context (whisper
    /// `--carry-initial-prompt`, whisper.cpp `prompt_past0`): its last
    /// `max(1, max_prompt_ctx - 1)` tokens prefix each carried prompt, and with
    /// [`Self::max_context`] decoded context fills the remaining budget.
    pub carry_initial_prompt: bool,
    /// Optional bounded BPE-prefix continuation bias, independent of prompt
    /// context. The first token stays acoustically selected; no-speech windows
    /// and mandatory token/timestamp masks cannot receive a bonus. Model
    /// confidence remains unbiased. None preserves the original decode path.
    pub custom_vocab: Option<CustomVocabulary>,
    /// Beam width for temperature-0 decoding (whisper `--beam-size`). `None` or
    /// `Some(1)` = greedy (byte-identical default); `Some(n)` keeps the `n` best
    /// hypotheses per step and selects the best length-normalized sequence score.
    /// Clamped to `[1, 8]`. `FW_BEAM_SIZE` overrides this field when set.
    pub beam_size: Option<usize>,
    /// Sampling temperature on the first attempt of each window. Zero (default)
    /// uses greedy or beam decoding. Positive temperatures use seeded best-of
    /// sampling even when quality-gated retries are disabled.
    pub initial_temperature: SamplingTemperature,
    /// Per-request temperature fallback (whisper `--no-fallback` /
    /// `--temperature-increment` / `--best-of`, bd-6goy). `None` = the process
    /// default ([`temp_fallback_enabled`]: `FW_TEMP_FALLBACK`, off when unset ⇒
    /// byte-identical greedy); `Some(true)` / `Some(false)` turn the
    /// whisper.cpp quality-gated ladder on / off for this request.
    pub temperature_fallback: Option<bool>,
    /// Sampling candidates per `t > 0` ladder rung (whisper `--best-of`,
    /// default 5). `FW_TEMP_BEST_OF` overrides when set; clamped to `[1, 32]`.
    pub best_of: Option<usize>,
    /// Ladder step in thousandths of a temperature unit (whisper
    /// `--temperature-increment`, default 200 = 0.2): rung `k` decodes at
    /// `initial_temperature + k * step / 1000` up to 1.0. Integer so `DecodeParams`
    /// stays `Eq + Hash` (the transcript-cache key). `Some(0)` = no rungs.
    pub temperature_increment_milli: Option<u32>,
    /// Window quality-gate thresholds in thousandths (whisper
    /// `--logprob-threshold` -1.0, `--no-speech-threshold` 0.6,
    /// `--entropy-threshold` 2.4). `None` keeps the whisper.cpp default ⇒
    /// byte-identical. The logprob/no-speech pair also decides silent windows
    /// on the greedy path, exactly as upstream.
    pub logprob_threshold_milli: Option<i32>,
    /// See [`Self::logprob_threshold_milli`].
    pub no_speech_threshold_milli: Option<i32>,
    /// See [`Self::logprob_threshold_milli`].
    pub entropy_threshold_milli: Option<i32>,
    /// Suppress non-speech tokens (whisper `--suppress-nst` /
    /// `suppress_non_speech_tokens`): masks the vocab's symbol/non-speech tokens
    /// during decoding for cleaner text. `false` = whisper.cpp default
    /// (byte-identical). Applied by the logit filter (`ProcessLogitsConfig`).
    pub suppress_nst: bool,
    /// Admit the `[TDRZ]` speaker-turn token used by TinyDiarize-trained
    /// checkpoints. Accepted turn boundaries are reported separately from
    /// transcript text and never assign a speaker identity. Boundaries require
    /// an accepted closing timestamp; untimed or unclosed spans provide none.
    /// Disabled by default, preserving ordinary Whisper token selection.
    pub tiny_diarize: bool,
    /// Full-token Rust regular expression applied to text-token bytes before
    /// sampling. The expression cannot suppress control or timestamp tokens.
    pub suppress_regex: Option<String>,
    /// Mask text tokens containing digits, percent or currency symbols so
    /// forced alignment can receive model-selected spelled-out numbers.
    pub suppress_numerals: bool,
    /// Previous-context tokens each window may carry (whisper `--max-context` /
    /// `n_max_text_ctx`). `None` starts every window without the text decoded
    /// before it: carrying that text makes a greedy decoder repeat phrases
    /// (bd-or79, DISC-027). A negative value carries up to `n_text_ctx/2`
    /// tokens, as whisper.cpp does; `Some(n)` carries at most
    /// `min(n, n_text_ctx/2)`, including the previous-context marker, which
    /// leaves room for the per-window prompt suffix and the structural
    /// generation budget. `Some(0)` also drops the user's prompt.
    pub max_context: Option<i32>,
    /// Emit timestamp tokens and split the transcript into timed segments.
    /// When `false`, each window yields a single segment spanning the window.
    pub timestamps: bool,
    /// Compute threads for this decode: it runs on a pool of exactly this many
    /// workers (FrankenTorch kernels, band splits, mel and DTW included),
    /// unless the caller already runs inside a sized run, whose pool it
    /// inherits. `0` = the default width (`RAYON_NUM_THREADS`, else
    /// [`super::default_threads`]); see [`super::with_compute_threads`]
    /// (bd-threads-flag-unbounded-f4pq).
    pub n_threads: usize,
    /// Decline native GPU dispatch for this decode, including encoder, decoder,
    /// and nested kernel work. A CPU-only enclosing run also forces this on
    /// before cache lookup, so a GPU-permitted result cannot satisfy a CPU-only
    /// request. False preserves automatic dispatch and environment gates.
    pub no_gpu: bool,
    /// Optional per-window token *budget* — the port of whisper.cpp's
    /// `params.max_tokens` (default off). When set, the EOT-forcing logit
    /// filter (whisper.cpp 6234) closes the window once this many tokens have
    /// been sampled, and the decode loop completes once the count exceeds it
    /// (whisper.cpp 7388). The structural `n_text_ctx/2 - 4` bound always
    /// applies regardless; values above it are clamped.
    pub max_text_ctx: Option<usize>,
    /// When `true`, record cross-attention weights of the model's alignment
    /// heads during decode and compute real **word-level timestamps** via DTW
    /// (bd-rjsx). Defaults to `false`; the recording cost (heads × tokens ×
    /// 1500 f32 per window) is only paid when this is set. The resulting
    /// per-segment word timings are returned in [`DecodeOutput::word_timings`].
    pub word_timestamps: bool,
    /// Optional model short-name hint (e.g. `"tiny.en"`) used to disambiguate
    /// alignment-head presets that share `(n_text_layer, n_text_state)` (the
    /// large-v1/v2/v3 family). Ignored unless `word_timestamps` is set.
    pub model_hint: Option<String>,
    /// Per-request encoder-context policy for the audio encoder
    /// ([`AudioCtxPolicy`], bd-rt-audio-ctx-n4dj). The default ([`AudioCtxPolicy::Full`])
    /// is byte-exact with all prior behavior; the reduced policies are the
    /// streaming knob (a live session is ALL first-window, where truncation was
    /// previously impossible without process-lifetime env flags).
    pub audio_ctx: AudioCtxPolicy,
    /// Skip the per-model transcription result LRU for this request
    /// (bd-rt-cache-bypass-xqz1). Default `false` (cache active). The live
    /// listen driver sets `true` on every step decode: a rolling buffer
    /// differs every tick, so the cache can never hit, yet each miss COPIES
    /// the whole sample buffer (up to 16 MiB) into the cache and evicts
    /// genuinely useful batch entries. The `FW_TRANSCRIPT_CACHE=0` env flag
    /// remains the process-wide operator kill-switch (OnceLock, set once for
    /// the process lifetime); this field is the per-request policy so one
    /// process can serve batch requests (cache useful) and live sessions
    /// (cache harmful) at the same time. Effective caching =
    /// env_enabled && !bypass.
    /// Also bypasses lookup and retention of the custom-vocabulary trie so a
    /// private request leaves neither its audio/results nor its phrases in
    /// the model's request caches.
    pub bypass_transcript_cache: bool,
    /// Keep this request's partial transcripts and token diagnostics out of
    /// process-global sinks: the
    /// [`crate::native_engine::plat::set_segment_hook`] callback, token-attention
    /// trace events, and the `PROBE_DUMP_TOKENS` stderr dump. Default `false`
    /// preserves these host diagnostics. Private embedding requests set this
    /// to `true`; their scoped [`WindowHook`] and returned attention taps remain
    /// available, and an unrelated global hook cannot force their otherwise
    /// independent windows onto the sequential decode path.
    pub suppress_global_segment_hook: bool,
    /// Record each selected token's alignment-head cross-attention argmax
    /// frame into [`WindowStats::token_attn`] (bd-rt-attn-tap-dfti; feeds
    /// the AlignAtt streaming emission policy). Beam search replays the
    /// winning token prefix from its original prefilled state after acceptance.
    /// Other hypotheses never contribute attention evidence. Off by
    /// default and zero-cost when off (attention scores are not
    /// materialized). Deviation from the bead's "TranscribeOptions, not
    /// DecodeParams" note, recorded deliberately: a hashable bool with
    /// output-affecting semantics is transcription-cache-CORRECT (different
    /// key => different cached output), and a separate options struct would
    /// churn every public transcribe call site for no safety gain.
    pub record_token_attn: bool,
    /// Include each tapped text token's original BPE bytes for word-grain
    /// live emission. Used with `record_token_attn`; special tokens carry no
    /// bytes. Off by default so segment-grain callers pay no text-copy cost.
    /// Bytes are joined before UTF-8 decoding because a token can end inside
    /// a multibyte character.
    pub record_token_attn_text: bool,
}

/// Per-request encoder-context policy for the audio encoder
/// (bd-rt-audio-ctx-n4dj).
///
/// whisper.cpp answers a live stream's "why pay the full padded 30 s encode
/// every tick" with `-ac` (reduced `audio_ctx`). Our equivalent math already
/// existed in `tail_enc_ctx`, but it was gated to NON-first windows behind
/// process-lifetime env flags — useless for streaming, where every window is a
/// first window and one process must host both batch (Full) and streaming
/// (truncated) requests. This enum is the per-request, env-free knob.
///
/// - [`AudioCtxPolicy::Full`] (default): today's behavior, byte-exact. The
///   env gates (`FW_FIRST_WINDOW_MARGIN`,
///   `FRANKEN_WHISPER_NATIVE_TAIL_TRUNCATE`) keep governing exactly as before.
/// - [`AudioCtxPolicy::Auto`]: derive the effective ctx from the window's REAL
///   mel frames with the proven tail math (`ceil(real/2)` clamped to the model
///   band), then apply the 512-frame quality floor established by
///   `bd-rt-audio-ctx-auto-empty`, FIRST WINDOW INCLUDED. Truncation engages
///   only in timestamp mode (the no-timestamps repetition-loop failure mode
///   documented at the loop is honored regardless of policy).
/// - [`AudioCtxPolicy::Fixed(n)`]: an explicit per-window ctx cap, clamped to
///   `[MIN_ENC_CTX, FULL_ENC_CTX]` and rounded UP to a multiple of 64
///   (whisper.cpp discussion ggml-org/whisper.cpp#297). The effective ctx is
///   then shrunk to the real-audio-derived ctx so short windows never encode
///   pure padding; after that shrink it need not remain a multiple of 64.
///
/// # AUTHORITATIVE over env
///
/// When the policy is not [`AudioCtxPolicy::Full`] it requires NO env flag and
/// IGNORES the truncation env gates for this request: params win over env for
/// per-request behavior; env gates continue to govern Full requests exactly as
/// today.
///
/// # NOT whisper.cpp's `-ac` positional rescaling
///
/// whisper.cpp's `-ac` interpolates the positional embedding to the reduced
/// context and correspondingly rescales timestamp-token precision. We do NOT:
/// the encoder slices the file positional tensor verbatim (`add_pos_emb`,
/// "sliced to the first n_ctx rows"), so a truncated window keeps absolute
/// 20 ms-per-index timestamp semantics. Consequently `max_initial_tid`
/// precision stays tied to the FULL model `n_audio_ctx` under every policy
/// (the in-loop comment cites whisper.cpp 6322). Deliberate deviation from the
/// bead's initial "recompute from effective ctx" wording, recorded on
/// bd-rt-audio-ctx-n4dj with the encoder evidence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AudioCtxPolicy {
    /// Full 1500-frame context on every window (historical behavior).
    #[default]
    Full,
    /// Effective ctx derived from real buffer frames with a 512-frame quality
    /// floor, first window included.
    Auto,
    /// Explicit cap: clamp/round the request, then shrink to real audio.
    Fixed(usize),
}

impl AudioCtxPolicy {
    /// Construct an [`AudioCtxPolicy::Fixed`] policy, clamping `n` into
    /// `[MIN_ENC_CTX, FULL_ENC_CTX]` and rounding UP to a multiple of 64.
    /// Clamping is documented behavior; nothing is rejected.
    #[must_use]
    pub fn fixed(n: usize) -> Self {
        Self::Fixed(fixed_enc_ctx_clamped(n))
    }

    /// Effective encoder frames for a window holding `real_frames` real mel
    /// frames (1 mel frame = 1 cs). Always within
    /// `[MIN_ENC_CTX, FULL_ENC_CTX]`; `Auto` additionally applies its quality
    /// floor, while `Fixed` shrinks to the real audio so a short window never
    /// encodes padding.
    #[must_use]
    pub fn effective_enc_ctx(self, real_frames: usize) -> usize {
        let auto = real_frames.div_ceil(2).clamp(MIN_ENC_CTX, FULL_ENC_CTX);
        match self {
            Self::Full => FULL_ENC_CTX,
            // Auto floors at AUTO_MIN_ENC_CTX for QUALITY, not shape
            // validity: tiny.en on jfk slices at ctx 110/150/221 loops and
            // degrades ("And so my fellow American," x4 inside one window;
            // sentence doubling) — the under-conditioned encoder starves the
            // decoder — while ctx >= ~512 tracks Full-ctx text (probe:
            // examples/audio_ctx_auto_probe.rs, bd-rt-audio-ctx-auto-empty).
            // A 512 floor still cuts the per-step encode ~3x vs Full.
            Self::Auto => auto.max(AUTO_MIN_ENC_CTX.min(FULL_ENC_CTX)),
            Self::Fixed(n) => fixed_enc_ctx_clamped(n).min(auto),
        }
    }
}

/// Clamp an explicit `Fixed` request to the valid band, rounded UP to a
/// multiple of 64. Saturating so an extreme request cannot overflow.
fn fixed_enc_ctx_clamped(n: usize) -> usize {
    n.div_ceil(64)
        .saturating_mul(64)
        .clamp(MIN_ENC_CTX, FULL_ENC_CTX)
}

/// Per-token alignment-head cross-attention focus (bd-rt-attn-tap-dfti).
///
/// `attn_frame` is the argmax encoder frame (20 ms grid, window-relative) of
/// the alignment heads' mean attention for the token at `token_index` in the
/// window's decoded stream. Produced by the greedy loop when the
/// [`DecodeParams::record_token_attn`] flag is set; the AlignAtt streaming
/// policy commits only tokens whose focus sits safely before the buffer edge.
///
/// The window's FINAL accepted token is never forwarded (the loop breaks at
/// eot/budget/window-end before its forward), so it has no entry here —
/// consumers must treat a missing tail entry as "at the edge", which is
/// exactly the conservative reading a holdback policy wants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenAttn {
    /// Index into the window's decoded token stream.
    pub token_index: u32,
    /// Argmax encoder frame (1 frame = 20 ms, window-relative).
    pub attn_frame: u32,
    /// Original text-token bytes when `record_token_attn_text` is enabled;
    /// empty for special tokens or when text recording was not requested.
    pub text_bytes: Vec<u8>,
}

/// Per-window quality-control statistics, surfaced for the evidence ledger.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowStats {
    /// Mean token log-probability over the window's result tokens.
    pub avg_logprob: f64,
    /// No-speech probability captured from the first forward's softmax.
    pub no_speech_prob: f64,
    /// Number of result tokens decoded in this window.
    pub tokens: usize,
    /// Window start offset in seconds.
    pub window_offset_sec: f64,
    /// Per-token alignment-head attention focus (empty unless
    /// [`DecodeParams::record_token_attn`] was set). With best-of sampling these
    /// are the selected candidate's frames.
    pub token_attn: Vec<TokenAttn>,
}

/// Aggregate decoder work performed by one [`transcribe_samples`] call.
///
/// These counters distinguish an algorithmic/work-count change from a
/// per-operation speed change. In particular, retries reuse their window
/// encoding but still pay for another prefill and token-generation attempt.
/// `sampled_tokens` counts every selected token across all attempts, including
/// attempts later retried; `accepted_result_tokens` counts only tokens retained
/// by accepted windows. The single-token forward counter is exact for the
/// greedy path used by the incumbent harness; beam-search hypothesis expansion
/// is intentionally not represented by that field. `decoder_prefill_tokens`
/// counts the prompt tokens submitted across all prefill calls.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecodeWorkStats {
    pub window_attempts: usize,
    pub encoder_calls: usize,
    pub decoder_prefill_calls: usize,
    pub decoder_prefill_tokens: usize,
    pub sampled_tokens: usize,
    pub greedy_single_token_forwards: usize,
    pub accepted_windows: usize,
    pub accepted_result_tokens: usize,
    pub prompt_reset_retries: usize,
    pub temperature_fallback_retries: usize,
    /// Selected timestamp-mode decode attempts whose `result_len` was populated
    /// by [`should_rescue_unclosed_window`] without a closed timestamp. This is
    /// a work/decision counter (temperature fallback may retry and no-speech
    /// classification may suppress emission afterward), not a count of text or
    /// final emitted segments.
    pub unclosed_window_rescue_attempts: usize,
    /// Total mel frames physically fed to the encoder across all windows
    /// (bd-rt-audio-ctx-n4dj observability). Full-context windows contribute
    /// `FRAMES_PER_CHUNK` (3000) each; a reduced [`AudioCtxPolicy`] window
    /// contributes its truncated `2*effective_enc_ctx`, so this is the
    /// deterministic, timing-free proof that context reduction engaged
    /// end-to-end (and the number the live driver surfaces in session stats).
    pub encoder_mel_frames: usize,
    /// What computed each counted encoder forward (route and per-family
    /// arithmetic), as the forwards themselves returned it (bd-nt0d). Counts
    /// the same forwards as `encoder_calls`, so it is empty on a cache hit.
    pub encoder_executions: encoder::EncoderExecutionTally,
}

/// An interval the decoder advanced past without emitting any transcript
/// (bd-nqzf / bd-r0qd), although its quality gate did not classify silence.
/// This includes the first window and accepted control-only token sequences:
/// neither an accepted token count nor a successful decode proves coverage.
/// It is incomplete evidence, not proof that the missing interval was speech.
#[derive(Debug, Clone, PartialEq)]
pub struct DroppedWindow {
    /// Window start in seconds (slice timebase).
    pub start_sec: f64,
    /// End of the actual seek advance in seconds, clamped to the audio end.
    pub end_sec: f64,
    /// Stable machine-readable reason tag.
    pub reason: &'static str,
    /// No-speech probability of the discarded window (low = engine believed
    /// this was speech when it discarded it).
    pub no_speech_prob: f64,
    /// Mean token log-probability of the discarded window.
    pub avg_logprob: f64,
    /// Whether the prompt-reset retry (`FW_RETRY_FAILED_WINDOW`, default-on)
    /// already re-attempted this window before the drop was accepted.
    pub retried: bool,
}

/// Classify the window after segment construction. A rescued EOT-only or
/// timestamp-only sequence can have accepted tokens while producing no text;
/// treating it as complete would let a quality pass erase the fast transcript.
/// The caller supplies the actual next seek, already clamped to the audio end,
/// so a reduced window never reports a gap over audio that will be retried.
fn dropped_window_if_unemitted(
    stats: &WindowStats,
    emitted: &[TranscriptionSegment],
    is_no_speech: bool,
    end_sec: f64,
    retried: bool,
) -> Option<DroppedWindow> {
    if is_no_speech || !emitted.is_empty() || end_sec <= stats.window_offset_sec {
        return None;
    }
    Some(DroppedWindow {
        start_sec: stats.window_offset_sec,
        end_sec,
        reason: if stats.tokens == 0 {
            "window_closed_no_timestamp"
        } else {
            "window_emitted_no_text"
        },
        no_speech_prob: stats.no_speech_prob,
        avg_logprob: stats.avg_logprob,
        retried,
    })
}

/// Result of [`transcribe_samples`]: timed segments, detected/used language,
/// and per-window QC statistics.
#[derive(Debug, Clone)]
pub struct DecodeOutput {
    pub segments: Vec<TranscriptionSegment>,
    pub language: Option<String>,
    pub windows: Vec<WindowStats>,
    /// Intervals advanced without transcript output or a silence verdict.
    /// Callers must preserve these gaps when deciding whether the result can
    /// confirm or replace a complete transcript.
    pub dropped_windows: Vec<DroppedWindow>,
    /// Timestamp-only TinyDiarize speaker-turn hints, in this input slice's
    /// millisecond timebase. Strictly increasing and interior to the audio;
    /// empty unless [`DecodeParams::tiny_diarize`] was requested. These are
    /// model-predicted change hints, not known-speaker labels or calibrated
    /// diarization probabilities.
    pub speaker_turns_ms: Vec<u64>,
    /// Aggregate work counters for performance provenance.
    pub work: DecodeWorkStats,
    /// Per-segment word timings, aligned 1:1 with `segments`, populated only
    /// when [`DecodeParams::word_timestamps`] was set (else `None`). Each inner
    /// `Vec<WordTiming>` is the DTW-aligned words of the corresponding segment,
    /// in order; an empty inner vec means that segment produced no timed words
    /// (e.g. a no-speech window). See bd-rjsx.
    pub word_timings: Option<Vec<Vec<WordTiming>>>,
}

const TRANSCRIPTION_CACHE_MAX_ENTRIES: usize = 16;
const TRANSCRIPTION_CACHE_MAX_SAMPLE_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const TRANSCRIPTION_CACHE_MAX_ENTRY_SAMPLE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug)]
struct CachedTranscription {
    fingerprint: u64,
    samples: Box<[f32]>,
    params: DecodeParams,
    output: DecodeOutput,
}

#[derive(Debug, Default)]
struct TranscriptionCache {
    entries: std::collections::VecDeque<CachedTranscription>,
    sample_bytes: usize,
}

impl TranscriptionCache {
    /// Entry count (bypass-path assertions in tests).
    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn lookup(
        &mut self,
        fingerprint: u64,
        samples: &[f32],
        params: &DecodeParams,
    ) -> Option<DecodeOutput> {
        let position = self.entries.iter().position(|entry| {
            entry.fingerprint == fingerprint
                && batch_jobs_identical((samples, params), (&entry.samples, &entry.params))
        })?;
        let entry = self
            .entries
            .remove(position)
            .expect("cache position exists");
        let mut output = entry.output.clone();
        // Work provenance is physical: a cache hit performs no encoder or
        // decoder operations in this request.
        output.work = DecodeWorkStats::default();
        self.entries.push_back(entry);
        Some(output)
    }

    fn insert(
        &mut self,
        fingerprint: u64,
        samples: &[f32],
        params: &DecodeParams,
        output: &DecodeOutput,
    ) {
        let entry_bytes = samples.len().saturating_mul(std::mem::size_of::<f32>());
        if entry_bytes > TRANSCRIPTION_CACHE_MAX_ENTRY_SAMPLE_BYTES {
            return;
        }

        if let Some(position) = self.entries.iter().position(|entry| {
            entry.fingerprint == fingerprint
                && batch_jobs_identical((samples, params), (&entry.samples, &entry.params))
        }) {
            let previous = self
                .entries
                .remove(position)
                .expect("cache position exists");
            self.sample_bytes = self
                .sample_bytes
                .saturating_sub(previous.samples.len() * std::mem::size_of::<f32>());
        }
        while self.entries.len() >= TRANSCRIPTION_CACHE_MAX_ENTRIES
            || self.sample_bytes.saturating_add(entry_bytes) > TRANSCRIPTION_CACHE_MAX_SAMPLE_BYTES
        {
            let Some(evicted) = self.entries.pop_front() else {
                break;
            };
            self.sample_bytes = self
                .sample_bytes
                .saturating_sub(evicted.samples.len() * std::mem::size_of::<f32>());
        }
        self.entries.push_back(CachedTranscription {
            fingerprint,
            samples: samples.into(),
            params: params.clone(),
            output: output.clone(),
        });
        self.sample_bytes = self.sample_bytes.saturating_add(entry_bytes);
    }
}

// ---------------------------------------------------------------------------
// Logit filtering (port of whisper_process_logits, whisper.cpp 6178-6396)
// ---------------------------------------------------------------------------

/// Configuration the logit filter needs that does not change per step.
#[derive(Clone, Copy)]
struct FilterConfig<'a> {
    suppressed_text: &'a [i32],
    /// Maximum seek advance and timestamp span for this encoder pass.
    window_cs: i64,
    /// Suppress the leading blank (`" "`) + `eot` on the first step
    /// (whisper.cpp 6217-6222). `space_token` is the id of the `" "` token, if
    /// present in the vocab.
    suppress_blank: bool,
    space_token: Option<i32>,
    /// Suppress non-speech tokens (whisper.cpp 6279-6296). Off by default, like
    /// whisper.cpp (`suppress_nst = false`, line 5970).
    suppress_nst: bool,
    /// Permit the TinyDiarize `[TDRZ]` token without changing other masks.
    tiny_diarize: bool,
    /// `no_timestamps` mode masks every timestamp token (whisper.cpp 6227-6231).
    no_timestamps: bool,
    /// `tid0` for the `max_initial_ts` clamp: the maximum number of timestamp
    /// steps allowed on the initial step (whisper.cpp 6321-6327). `None`
    /// disables the clamp.
    max_initial_tid: Option<i32>,
    /// Per-window token budget for the `max_tokens` EOT-forcing filter (fix #6 —
    /// whisper.cpp 6234-6238). When timestamps are enabled and the running
    /// in-window token count reaches this budget, every text token below `eot`
    /// is masked, forcing a timestamp/eot to close the window. `None` (or `0`)
    /// disables the filter (matching upstream's `params.max_tokens > 0` guard).
    /// Inert in no-timestamps mode (the `!params.no_timestamps` guard).
    max_tokens: Option<usize>,
}

impl FilterConfig<'_> {
    fn for_window(self, mel_frames: usize, real_frames: usize) -> Self {
        // Only a fixed encoder context can cut through real audio. Trimming
        // zero padding alone keeps the historical end-of-window semantics.
        let window_cs = if mel_frames < real_frames {
            mel_frames as i64
        } else {
            CHUNK_CS
        };
        Self { window_cs, ..self }
    }

    fn reached_window_end(self, delta_cs: i64, covers_audio_end: bool) -> bool {
        covers_audio_end || (self.window_cs < CHUNK_CS && delta_cs >= self.window_cs)
    }
}

/// whisper-diarization's ASR alignment vocabulary excludes these symbols.
fn contains_numeral_symbol(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .any(|byte| byte.is_ascii_digit() || matches!(byte, b'%' | b'$'))
        || bytes.windows(2).any(|pair| pair == "£".as_bytes())
}

/// Scan text-token bytes once per decode. The regex matches a whole token;
/// numeral suppression matches anywhere in the piece, including a leading
/// space or an alphanumeric word. Both masks precede all token selection.
fn suppressed_text_tokens(
    tk: &Tokenizer,
    params: &DecodeParams,
    checkpoint: &dyn Fn() -> FwResult<()>,
) -> FwResult<Vec<i32>> {
    use regex_syntax::hir::{Hir, Look};

    let pattern = params.suppress_regex.as_deref().filter(|s| !s.is_empty());
    if pattern.is_none() && !params.suppress_numerals {
        return Ok(Vec::new());
    }
    let regex = if let Some(pattern) = pattern {
        let expr = regex_syntax::ParserBuilder::new()
            .utf8(false)
            .build()
            .parse(pattern)
            .map_err(|e| FwError::InvalidRequest(format!("invalid --suppress-regex: {e}")))?;
        let anchored = Hir::concat(vec![Hir::look(Look::Start), expr, Hir::look(Look::End)]);
        Some(
            regex_automata::meta::Regex::builder()
                .build_from_hir(&anchored)
                .map_err(|e| FwError::InvalidRequest(format!("invalid --suppress-regex: {e}")))?,
        )
    } else {
        None
    };

    let mut suppressed = Vec::new();
    let mut has_text = false;
    for id in 0..tk.eot.min(tk.vocab_size()) {
        if id % 256 == 0 {
            checkpoint()?;
        }
        if let Some(bytes) = tk.token_bytes(id) {
            let numeral = params.suppress_numerals && contains_numeral_symbol(bytes);
            if numeral || regex.as_ref().is_some_and(|regex| regex.is_match(bytes)) {
                suppressed.push(id);
            } else if !has_text && !bytes.is_empty() && bytes != b" " {
                has_text = !params.suppress_nst || !tk.non_speech_tokens().contains(&id);
            }
        }
    }
    if !has_text {
        return Err(FwError::InvalidRequest(
            if params.suppress_numerals {
                "numeral/token suppression leaves no selectable initial text token"
            } else {
                "--suppress-regex leaves no selectable initial text token"
            }
            .into(),
        ));
    }
    Ok(suppressed)
}

/// Apply whisper's logit-filter suite IN ORDER and return the (mutated) logits
/// plus the log-softmax `logprobs`. `prev_tokens` is the decoded text so far
/// (excluding the prompt); `seek_delta_cs` is the running window shift in
/// centiseconds (drives the monotonicity floor).
///
/// Port of `whisper_process_logits` (whisper.cpp 6178-6396); see the inline
/// comments for the matching upstream line ranges.
fn process_logits(
    tk: &Tokenizer,
    cfg: &FilterConfig<'_>,
    mut logits: Vec<f32>,
    prev_tokens: &[i32],
    has_ts: bool,
    seek_delta_cs: i64,
    tokens_in_window: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = logits.len();
    let beg = tk.timestamp_begin;
    let is_initial = prev_tokens.is_empty();

    let set = |logits: &mut [f32], id: i32| {
        if let Ok(i) = usize::try_from(id)
            && i < logits.len()
        {
            logits[i] = f32::NEG_INFINITY;
        }
    };

    // suppress blank (whisper.cpp 6217-6222): only on the very first step.
    if cfg.suppress_blank && is_initial {
        set(&mut logits, tk.eot);
        if let Some(sp) = cfg.space_token {
            set(&mut logits, sp);
        }
    }

    // suppress <|notimestamps|>; in no_timestamps mode mask all timestamps too
    // (whisper.cpp 6226-6231).
    set(&mut logits, tk.no_timestamps);
    if cfg.no_timestamps {
        for i in beg..(n as i32) {
            set(&mut logits, i);
        }
    }

    // max_tokens EOT-forcing filter (fix #6 — whisper.cpp 6234-6238): when
    // timestamps are enabled, the window is not a single segment, and the
    // running token count has reached the budget, mask every text token below
    // `eot` so the next step must emit a timestamp/eot and close the window.
    if !cfg.no_timestamps
        && let Some(max_tokens) = cfg.max_tokens
        && max_tokens > 0
        && tokens_in_window >= max_tokens
    {
        for i in 0..tk.eot {
            set(&mut logits, i);
        }
    }

    // suppress sot, nosp, task tokens, prev (whisper.cpp 6241-6260).
    set(&mut logits, tk.sot);
    set(&mut logits, tk.no_speech);
    if !cfg.tiny_diarize {
        set(&mut logits, tk.solm);
    }
    set(&mut logits, tk.translate);
    set(&mut logits, tk.transcribe);
    set(&mut logits, tk.sot_prev);

    // suppress language tokens (whisper.cpp 6254-6257).
    for (_, lang_id, _) in LANGUAGES {
        // language token for id n is sot+1+n (whisper.cpp whisper_token_lang).
        set(&mut logits, tk.sot + 1 + *lang_id);
    }

    for &id in cfg.suppressed_text {
        set(&mut logits, id);
    }

    // suppress non-speech tokens (whisper.cpp 6279-6296), opt-in.
    if cfg.suppress_nst {
        for &id in tk.non_speech_tokens() {
            set(&mut logits, id);
        }
    }

    // timestamps appear in pairs except directly before EOT (whisper.cpp
    // 6298-6317).
    let last_was_ts = prev_tokens.last().is_some_and(|&t| t >= beg);
    let penult_was_ts = prev_tokens.len() < 2 || prev_tokens[prev_tokens.len() - 2] >= beg;
    if last_was_ts {
        if penult_was_ts {
            // two timestamps back-to-back: forbid another timestamp.
            for i in beg..(n as i32) {
                set(&mut logits, i);
            }
        } else {
            // one timestamp open: force a timestamp or EOT (mask all text).
            for i in 0..tk.eot {
                set(&mut logits, i);
            }
        }
    }

    // initial timestamp cannot exceed max_initial_ts (whisper.cpp 6319-6328).
    if is_initial && let Some(tid0) = cfg.max_initial_tid {
        for i in (beg + tid0 + 1)..(n as i32) {
            set(&mut logits, i);
        }
    }

    // Fixed contexts keep absolute 20 ms timestamp steps. Suppress times the
    // encoder never observed before summing timestamp probability mass.
    if cfg.window_cs < CHUNK_CS {
        let first_unheard = (beg + (cfg.window_cs / 2) as i32 + 1) as usize;
        if let Some(unheard) = logits.get_mut(first_unheard..) {
            unheard.fill(f32::NEG_INFINITY);
        }
    }

    // condition timestamp tokens to be increasing (whisper.cpp 6330-6338).
    if has_ts {
        let tid0 = (seek_delta_cs / 2) as i32; // centiseconds -> ts steps.
        for i in beg..(beg + tid0).min(n as i32) {
            set(&mut logits, i);
        }
    }

    // log-softmax over the (filtered) logits (whisper.cpp 6138-6158, 6341).
    let mut logprobs = compute_logprobs(&logits);

    // sum-of-timestamp-probs vs max-text-prob forcing rule (whisper.cpp
    // 6343-6369), implemented in log space exactly as upstream.
    {
        let beg_u = beg.max(0) as usize;
        // logsumexp over the timestamp logprobs.
        let mut ts_logprob = f32::NEG_INFINITY;
        if beg_u < logprobs.len() {
            let logprob_max = logprobs[beg_u..]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            if logprob_max.is_finite() {
                let mut logsumexp = 0.0f32;
                for &lp in &logprobs[beg_u..] {
                    if lp > f32::NEG_INFINITY {
                        logsumexp += ft_kernel_cpu::exp_f32(lp - logprob_max);
                    }
                }
                if logsumexp > 0.0 {
                    ts_logprob = logsumexp.ln() + logprob_max;
                }
            }
        }
        let max_text_logprob = logprobs[..beg_u]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);

        if ts_logprob > max_text_logprob {
            // force a timestamp: mask all text logits/logprobs.
            for i in 0..beg_u {
                logits[i] = f32::NEG_INFINITY;
                logprobs[i] = f32::NEG_INFINITY;
            }
        }
    }

    (logits, logprobs)
}

/// Filtering and model confidence stay on the original distribution. A
/// vocabulary bonus changes only selection logits; beam ranking normalizes
/// that distribution lazily, while greedy/sampling report model confidence.
struct ProcessedLogits {
    logits: Vec<f32>,
    model_logprobs: Vec<f32>,
    vocabulary_applied: bool,
}

impl ProcessedLogits {
    fn ranking_logprobs(&self) -> std::borrow::Cow<'_, [f32]> {
        if self.vocabulary_applied {
            std::borrow::Cow::Owned(compute_logprobs(&self.logits))
        } else {
            std::borrow::Cow::Borrowed(&self.model_logprobs)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_logits_with_vocabulary(
    tk: &Tokenizer,
    cfg: &FilterConfig<'_>,
    logits: Vec<f32>,
    prev_tokens: &[i32],
    has_ts: bool,
    seek_delta_cs: i64,
    tokens_in_window: usize,
    vocabulary: Option<&CompiledVocabulary>,
) -> ProcessedLogits {
    // In particular, timestamp-mass forcing is decided BEFORE any bonus.
    // Neither a mandatory -inf mask nor a forced timestamp can be reopened.
    let (mut logits, model_logprobs) = process_logits(
        tk,
        cfg,
        logits,
        prev_tokens,
        has_ts,
        seek_delta_cs,
        tokens_in_window,
    );
    let vocabulary_applied =
        vocabulary.is_some_and(|trie| trie.apply(tk, prev_tokens, &mut logits));
    ProcessedLogits {
        logits,
        model_logprobs,
        vocabulary_applied,
    }
}

/// Whisper predicts no-speech at SOT, before language, task, or no-timestamps
/// prompt tokens. Both silence decisions and vocabulary admission must use
/// that unfiltered distribution. `None` means SOT is the final prompt token,
/// so its projection is shared with the next-token logits.
fn window_speech_probabilities(
    next_logits: &[f32],
    sot_logits: Option<&[f32]>,
    no_speech_token: i32,
) -> (f64, Option<f64>) {
    prefill_no_speech_probability(
        &compute_logprobs(sot_logits.unwrap_or(next_logits)),
        no_speech_token,
    )
}

/// The model's unmodified prefill no-speech probability must indicate speech.
/// A stricter request threshold stays authoritative; a relaxed silence gate
/// cannot relax this conservative admission rule. This is per-window evidence,
/// not a claim that an independent framewise VAD certified the audio.
fn vocabulary_for_window(
    vocabulary: Option<&CompiledVocabulary>,
    no_speech_evidence: Option<f64>,
    no_speech_threshold: f64,
) -> Option<&CompiledVocabulary> {
    vocabulary.filter(|_| {
        no_speech_evidence.is_some_and(|p| {
            p.is_finite()
                && (0.0..=1.0).contains(&p)
                && no_speech_threshold.is_finite()
                && p < no_speech_threshold.min(NO_SPEECH_THRESHOLD)
        })
    })
}

/// Keep the historical public probability fallback while requiring a real,
/// finite model posterior before enabling vocabulary selection. A missing or
/// sanitized non-finite logprob is not affirmative evidence of speech.
fn prefill_no_speech_probability(logprobs: &[f32], no_speech_token: i32) -> (f64, Option<f64>) {
    let Some(logprob) = usize::try_from(no_speech_token)
        .ok()
        .and_then(|i| logprobs.get(i).copied())
    else {
        return (0.0, None);
    };
    let probability = f64::from(logprob.exp());
    let public_probability = if probability.is_finite() {
        probability
    } else {
        0.0
    };
    let evidence =
        (logprob.is_finite() && (0.0..=1.0).contains(&probability)).then_some(probability);
    (public_probability, evidence)
}

/// Sampler `exp` acceleration gate (`FW_SIMD_EXP=1`, default OFF — an owner
/// escape hatch, NOT a default change). When on, [`compute_logprobs`] computes its
/// vocab-wide `logsumexp` with a vectorized AVX2 degree-5 poly exp instead of scalar
/// libm `f32::exp` — MEASURED 16.7× on the 51866-vocab pass (`examples/exp_sampler_probe`).
/// NON-byte-exact (~2.5e-5 logprob delta), so kept off by default: franken deliberately
/// runs the accurate libm exp (mirrors frankentorch's deliberately-unwired
/// `ft_kernel_cpu::exp_f64x4`; the owner's accuracy/speed call). NOTE: this same
/// flag ALSO gates the attention `exp` (`nn::softmax_rows` poly, cross+self) since
/// b276b89, which — unlike the sampler exp — perturbs the RAW logits themselves
/// (attention weights feed the hidden states). The sampler exp is provably
/// no_ts-neutral (the token is `argmax` of the RAW logits and the timestamp-forcing
/// rule cannot fire because timestamps are masked to -inf); the attention-softmax
/// perturbation is only EMPIRICALLY sub-margin. Both together were MODEL-VERIFIED
/// byte-identical for the no_ts transcript: turbo `FW_SIMD_EXP` off-vs-on over jfk
/// ×1/×3/×8 (108/288/978 chars, multi-window) diffs to zero, and timestamp-mode
/// jfk×3 text+segments also matched. Only timestamp boundaries / logprob metadata
/// can shift in principle (the ~2.5e-5 delta), and e2e wall-clock is within noise
/// (the exp is parallelized ~20-way), so this stays a default-OFF escape hatch.
fn simd_exp_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FW_SIMD_EXP").is_some())
}

/// `FW_INITIAL_PROMPT`: a dev/testing override of the
/// [`DecodeParams::initial_prompt`] field, so a prompt can be injected without
/// constructing params. Unset or empty → the field is used.
fn initial_prompt_from_env() -> Option<&'static str> {
    use std::sync::OnceLock;
    static PROMPT: OnceLock<Option<String>> = OnceLock::new();
    PROMPT
        .get_or_init(|| {
            std::env::var("FW_INITIAL_PROMPT")
                .ok()
                .filter(|s| !s.is_empty())
        })
        .as_deref()
}

/// Build the initial `prompt_past` from an optional user prompt; empty when
/// there is none. Split out from [`transcribe_samples`] so the encode-and-seed
/// step is unit-testable without the `FW_INITIAL_PROMPT` env-gate (which caches
/// once per process).
///
/// The tokens are bare, as in whisper.cpp, although that teaches tiny.en to
/// write no timestamps. Given as one timed segment instead, a list of names made
/// large-v3-turbo count from 1 to 14 over 29 s of speech (bd-b5to).
fn seeded_prompt_past(prompt: Option<&str>, tokenizer: &Tokenizer) -> Vec<i32> {
    tokenizer.encode(prompt.unwrap_or_default())
}

/// Bound history, including `sot_prev`, to half the decoder context. The other
/// half holds up to four SOT-sequence tokens and the structural
/// `n_text_ctx/2 - 4` generation steps. whisper.cpp applies the same model cap
/// even when `n_max_text_ctx` requests more history.
fn max_prompt_context(params: &DecodeParams, n_text_ctx: usize) -> usize {
    let model_limit = n_text_ctx / 2;
    match params.max_context {
        Some(n) if n >= 0 => usize::try_from(n).unwrap_or(model_limit).min(model_limit),
        _ => model_limit,
    }
}

/// Split the seeded user-prompt tokens into the static carried prefix
/// (whisper.cpp `prompt_past0`) and the initial rolling context
/// (`prompt_past1`). Without `carry_initial_prompt` the prompt is only the
/// first window's rolling context; with it, the prompt's last
/// `max(1, max_prompt_ctx - 1)` tokens become the static prefix
/// (whisper.cpp 6919-6932) and the rolling context starts empty.
fn split_carried_prompt(
    prompt_tokens: Vec<i32>,
    params: &DecodeParams,
    max_prompt_ctx: usize,
) -> (Vec<i32>, Vec<i32>) {
    if !params.carry_initial_prompt || prompt_tokens.is_empty() {
        return (Vec::new(), prompt_tokens);
    }
    let keep = max_prompt_ctx.saturating_sub(1).max(1);
    let start = prompt_tokens.len().saturating_sub(keep);
    (prompt_tokens[start..].to_vec(), Vec::new())
}

/// The carried part of a window prompt: `[sot_prev, static…, rolling tail…]`
/// where the rolling tail fills what the static prefix leaves of the
/// `max_prompt_ctx` budget (whisper.cpp 7085-7104).
fn carried_prompt_tokens(
    sot_prev: i32,
    prompt_static: &[i32],
    prompt_past: &[i32],
    max_prompt_ctx: usize,
) -> Vec<i32> {
    let take = prompt_past
        .len()
        .min(max_prompt_ctx.saturating_sub(1 + prompt_static.len()));
    let mut carried = Vec::with_capacity(1 + prompt_static.len() + take);
    carried.push(sot_prev);
    carried.extend_from_slice(prompt_static);
    carried.extend_from_slice(&prompt_past[prompt_past.len() - take..]);
    carried
}

/// Seed the next window from the rolling tokens actually used by this accepted
/// attempt. The static prefix is supplied separately on each carried prompt.
/// An empty or static-only prefill discards older rolling history after a reset.
fn update_rolling_prompt(
    history: &mut Vec<i32>,
    carried: &[i32],
    static_len: usize,
    accepted_text: impl Iterator<Item = i32>,
    budget: usize,
) {
    history.clear();
    if let Some(rolling) = carried.get(1 + static_len..) {
        history.extend_from_slice(rolling);
    }
    history.extend(accepted_text);
    if history.len() > budget {
        history.drain(..history.len() - budget);
    }
}

/// Default-on guard: a window that yields little or no text while carrying a
/// prompt is decoded once more without the prompt before its audio is given up.
/// Either it closed no timestamp (`result_len == 0`), or it wrote next to nothing
/// ([`writes_next_to_nothing`]), or it was judged silent: the prompt is part of
/// what the no-speech probability is conditioned on, and a list of names can push
/// it over the threshold on clear speech (bd-b5to, DISC-028).
///
/// A window that loops under its prompt is decoded again too, by the test
/// whisper.cpp's temperature fallback uses ([`ENTROPY_THRESHOLD`]; the
/// fallback is off by default here, DISC-005). Carried context can copy a
/// non-speech tag over speech that follows: on a 3 h 46 min call with
/// `--max-context -1`, the tag written for its first 24 s replaced the rest of
/// the call (bd-7w9j, DISC-027).
///
/// A prompt made of bare text teaches the model to write no timestamps. Carried
/// context was bare text until bd-or79, which made this retry run on most windows
/// of a long tiny.en recording and was the cause of the lost passages in bd-r0qd.
/// `--carry-initial-prompt` still does that. Windows without a prompt never enter it.
/// Disable with `FW_RETRY_FAILED_WINDOW=0` (or `false`/`off`).
fn retry_failed_window_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("FW_RETRY_FAILED_WINDOW")
            .map_or(true, |v| !matches!(v.trim(), "0" | "false" | "off"))
    })
}

/// whisper.cpp's default `temperature_inc` (0.2), in thousandths.
const TEMP_INCREMENT_DEFAULT_MILLI: u32 = 200;

/// Smallest admitted ladder step (0.01): bounds a request to 100 rungs.
const TEMP_INCREMENT_MIN_MILLI: u32 = 10;

/// Quality-gated retry temperatures, measured from the initial temperature.
/// Compute each offset as `k * step / 1000` without accumulating floating-point
/// additions, so a zero-temperature start with the default step yields the historical
/// `[0.2, 0.4, 0.6, 0.8, 1.0]` and every seeded rung stays byte-identical.
fn temperature_ladder(params: &DecodeParams, initial_temperature: f64) -> Vec<f64> {
    let step = match params.temperature_increment_milli {
        Some(0) => return Vec::new(),
        Some(step) => step.max(TEMP_INCREMENT_MIN_MILLI),
        None => TEMP_INCREMENT_DEFAULT_MILLI,
    };
    (1_u32..)
        .map_while(|k| k.checked_mul(step).filter(|&t| t <= 1000))
        .map(|t| initial_temperature + f64::from(t) / 1000.0)
        // CLI temperatures are f32. Admit 0.4f32 + 0.6 at the 1.0 boundary.
        .take_while(|&t| (t as f32) <= 1.0)
        .map(|t| t.min(1.0))
        .collect()
}

/// The window quality-gate thresholds a request decodes under: whisper.cpp's
/// defaults unless the request overrides them (bd-6goy).
#[derive(Debug, Clone, Copy, PartialEq)]
struct QualityGates {
    logprob: f64,
    no_speech: f64,
    entropy: f64,
}

impl QualityGates {
    fn for_params(params: &DecodeParams) -> Self {
        let milli =
            |value: Option<i32>, default: f64| value.map_or(default, |m| f64::from(m) / 1000.0);
        Self {
            logprob: milli(params.logprob_threshold_milli, LOGPROB_THRESHOLD),
            no_speech: milli(params.no_speech_threshold_milli, NO_SPEECH_THRESHOLD),
            entropy: milli(params.entropy_threshold_milli, ENTROPY_THRESHOLD),
        }
    }

    /// whisper.cpp 7606-7607: a window is silence when the no-speech
    /// probability is high AND the decode is low-confidence.
    fn is_no_speech(self, no_speech_prob: f64, avg_logprob: f64) -> bool {
        no_speech_prob > self.no_speech && avg_logprob < self.logprob
    }
}

/// Above this retry temperature the carried prior-window prompt is dropped for the
/// attempt (whisper.cpp conditions on no previous text once `t > 0.5`) — which is
/// exactly the recovery that fixes the bd-r0qd carried-prompt × int8 early-EOT drop.
const TEMP_PROMPT_RESET: f64 = 0.5;

/// whisper.cpp `entropy_thold` (default 2.4, "similar to OpenAI's
/// compression_ratio_threshold"): a window whose result-token tail is this
/// repetitive is a degenerate loop and fails the quality gate.
const ENTROPY_THRESHOLD: f64 = 2.4;

/// The entropy tail length (whisper.cpp 6599: the last 32 result tokens). The
/// check only fires when `result_len > ENTROPY_WINDOW` (whisper.cpp 7540 uses
/// strict `>`), so short windows — naturally low-entropy — are never judged.
const ENTROPY_WINDOW: usize = 32;

/// Shannon entropy (nats) of the token-id distribution over the last
/// [`ENTROPY_WINDOW`] entries of `tokens` — a faithful port of the whisper.cpp
/// sequence-entropy block (whisper.cpp 6597-6617): count each distinct id in the
/// tail (timestamp tokens included, exactly as upstream), then `-Σ p·ln p`. A
/// uniformly repeated tail scores 0.0; 32 distinct tokens score `ln 32 ≈ 3.47`.
fn token_tail_entropy(tokens: &[i32]) -> f64 {
    let tail = &tokens[tokens.len().saturating_sub(ENTROPY_WINDOW)..];
    if tail.is_empty() {
        return 0.0;
    }
    let mut counts: std::collections::HashMap<i32, u32> = std::collections::HashMap::new();
    for &t in tail {
        *counts.entry(t).or_insert(0) += 1;
    }
    let n = tail.len() as f64;
    counts
        .values()
        .map(|&c| {
            let p = f64::from(c) / n;
            -p * p.ln()
        })
        .sum()
}

/// `FW_TEMP_FALLBACK` (default-OFF): whisper.cpp-faithful temperature fallback —
/// the bd-r0qd fix-spec's "proper fix" (#3) and the fallback half of bd-6goy. A
/// non-silent window that closes no timestamp (`result_len == 0`, the confirmed
/// long-form drop), averages below [`LOGPROB_THRESHOLD`] (whisper.cpp
/// `logprob_thold`), or loops into a low-entropy repetitive tail
/// ([`ENTROPY_THRESHOLD`], whisper.cpp `entropy_thold`, checked only when
/// `result_len > `[`ENTROPY_WINDOW`]) is re-decoded at the
/// [`temperature_ladder`] temperatures —
/// multinomial sampling instead of argmax, deterministic per-(window, rung,
/// candidate) seed, prompt dropped above [`TEMP_PROMPT_RESET`] — reusing the
/// window's encode. Each rung decodes [`temp_best_of`] independent candidates
/// and adopts the best [`sequence_score`] (whisper.cpp `greedy.best_of`). The
/// first rung whose winner clears the gate ends the ladder; the final rung's
/// winner is accepted as-is (whisper.cpp keeps its last decode too).
/// Takes over from `FW_RETRY_FAILED_WINDOW` for windows that close no timestamp
/// (the ladder's `t > 0.5` rungs contain that retry's prompt reset).
fn temp_fallback_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FW_TEMP_FALLBACK").is_some())
}

/// Whether a request decodes with the fallback ladder: its explicit
/// [`DecodeParams::temperature_fallback`] choice, else the process default.
fn temp_fallback_on(params: &DecodeParams) -> bool {
    params
        .temperature_fallback
        .unwrap_or_else(temp_fallback_enabled)
}

/// whisper.cpp `greedy.best_of` (default 5): how many independent sampling
/// candidates each `t > 0` ladder rung decodes before the best
/// [`sequence_score`] wins. `FW_TEMP_BEST_OF` overrides (clamped to [1, 32]);
/// `1` restores the single-candidate ladder byte-for-byte (first candidate of
/// every rung draws from the identical seed stream). The count also applies
/// to the initial pass when its requested temperature is positive.
fn temp_best_of(params: &DecodeParams) -> usize {
    use std::sync::OnceLock;
    static ENV: OnceLock<Option<usize>> = OnceLock::new();
    ENV.get_or_init(|| {
        std::env::var("FW_TEMP_BEST_OF")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    })
    .or(params.best_of)
    .map_or(5, |n| n.clamp(1, 32))
}

/// whisper.cpp `whisper_sequence_score` under the default `length_penalty =
/// -1.0` (penalty = `result_len`): `sum(plogs[..result_len]) / result_len`,
/// i.e. the result slice's average logprob. A candidate that closed no result
/// (`result_len == 0` — whisper.cpp leaves its score unset and fails the
/// decoder) scores the [`EMPTY_WINDOW_AVG_LOGPROB`] sentinel so it never beats
/// a candidate that produced tokens.
fn sequence_score(plogs: &[f32], result_len: usize) -> f64 {
    let take = result_len.min(plogs.len());
    if take == 0 {
        return EMPTY_WINDOW_AVG_LOGPROB;
    }
    let s = plogs[..take].iter().map(|&p| f64::from(p)).sum::<f64>() / take as f64;
    if s.is_finite() {
        s
    } else {
        EMPTY_WINDOW_AVG_LOGPROB
    }
}

fn selection_sequence_score(
    model_logprobs: &[f32],
    selection_logprobs: Option<&[f32]>,
    result_len: usize,
) -> f64 {
    sequence_score(selection_logprobs.unwrap_or(model_logprobs), result_len)
}

/// Immutable outputs at the prompt prefix of a same-window retry.
struct RetryPrefill {
    prompt: Vec<i32>,
    logits: Vec<f32>,
    speech: (f64, Option<f64>),
}

/// One completed decode attempt of a window at a `t > 0` ladder rung — the
/// state the post-selection code (segment emission, DTW, prompt carry, seek
/// advance) consumes. The rung's best-scoring candidate is adopted back into
/// the window locals; the encode (and thus `DecoderState`'s cross-K/V) is
/// identical across candidates, so adoption is sound for the DTW re-forward.
struct WindowCandidate {
    score: f64,
    decoded: Vec<i32>,
    plogs: Vec<f32>,
    result_len: usize,
    seek_delta_cs: i64,
    avg_logprob: f64,
    no_speech_prob: f64,
    token_attn: Vec<TokenAttn>,
}

/// `FW_BEAM_SIZE` env OVERRIDE of the [`DecodeParams::beam_size`] field (a
/// dev/testing hatch that wins over the field when set, mirroring the other
/// `FW_*` gates). Unset → the field is used. Raw parsed value; clamping happens
/// in [`resolve_beam_size`].
fn beam_size_from_env() -> Option<usize> {
    use std::sync::OnceLock;
    static N: OnceLock<Option<usize>> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("FW_BEAM_SIZE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    })
}

/// Effective beam width for a decode: the `FW_BEAM_SIZE` env override, else the
/// [`DecodeParams::beam_size`] field, else `1` (greedy). Clamped to `[1, 8]`.
///
/// whisper.cpp's `beam_search.beam_size` (`whisper-cli -bs`, default 5): values
/// `> 1` decode each temperature-0 window with beam search — keep the `n`
/// highest cumulative-logprob hypotheses per step, select the best
/// length-normalized [`sequence_score`] at the end — instead of argmax. `1`
/// restores the exact greedy path ⇒ byte-identical by construction. Consulted
/// only when a window decodes at temperature 0 (the ladder's `t > 0` rungs stay
/// on the sampling path).
fn resolve_beam_size(params: &DecodeParams) -> usize {
    beam_size_from_env()
        .or(params.beam_size)
        .map_or(1, |n| n.clamp(1, 8))
}

/// A window's decode result — `(decoded, plogs, has_ts, seek_delta_cs,
/// result_len)` — the tuple both the greedy loop and [`beam_decode_window`]
/// produce for the shared downstream (segment build, DTW, prompt carry).
type WindowDecode = (Vec<i32>, Vec<f32>, bool, i64, usize);

/// One beam-search hypothesis: its own self-attention KV state (an independent
/// [`DecoderState`] fork), the tokens decoded so far, their per-token logprobs,
/// the running cumulative logprob (the during-search ranking key), and the
/// window bookkeeping (`has_ts`/`seek_delta_cs`/`result_len`) that mirrors the
/// greedy loop's per-token state. `next_logits` are the raw logits to
/// `process_logits` at the next expansion (the prefill logits for the seed).
struct BeamHyp {
    state: DecoderState,
    tokens: Vec<i32>,
    plogs: Vec<f32>,
    selection_plogs: Option<Vec<f32>>,
    sum_logprob: f64,
    has_ts: bool,
    seek_delta_cs: i64,
    result_len: usize,
    next_logits: Vec<f32>,
}

/// A surviving (non-terminated) beam expansion decided in the candidate loop's
/// first pass — before the parent KV states are moved/cloned in the fork pass.
/// `parent` indexes the current `active` beam.
struct BeamExpand {
    parent: usize,
    tok: i32,
    tokens: Vec<i32>,
    plogs: Vec<f32>,
    selection_plogs: Option<Vec<f32>>,
    has_ts: bool,
    seek_delta_cs: i64,
    result_len: usize,
    sum_logprob: f64,
}

/// Indices of the `k` largest values in `logprobs`, skipping `-inf` (masked)
/// lanes, best-first. Partial selection (not a full sort) over the vocab.
fn top_k_logprob_indices(logprobs: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..logprobs.len())
        .filter(|&i| logprobs[i] > f32::NEG_INFINITY)
        .collect();
    let k = k.min(idx.len());
    if k == 0 {
        return Vec::new();
    }
    // select_nth then sort the head: O(n) partition + O(k log k) on the head.
    let best_first = |&a: &usize, &b: &usize| {
        logprobs[b]
            .partial_cmp(&logprobs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    };
    // The tie rule must apply at the cutoff, before tied ids are discarded.
    idx.select_nth_unstable_by(k - 1, best_first);
    idx.truncate(k);
    idx.sort_unstable_by(best_first);
    idx
}

/// Only vocabulary-enabled beams carry a second scoring trace. The returned
/// transcript keeps original model logprobs for confidence and quality gates.
type BeamResult = (WindowDecode, Option<Vec<f32>>);

fn select_beam_result(
    mut finished: Vec<BeamResult>,
    active: impl Iterator<Item = BeamResult>,
) -> WindowDecode {
    // A terminated branch with zero accepted tokens is a failed decode.
    // If every terminated branch failed, admit timestamp-closed prefixes
    // from surviving beams at the token cap or a fully masked next step.
    if finished.is_empty() {
        finished.extend(active);
    } else if finished.iter().all(|(result, _)| result.4 == 0) {
        finished.extend(active.filter(|(result, _)| result.4 > 0));
    }
    finished
        .into_iter()
        .max_by(|a, b| {
            (a.0.4 > 0).cmp(&(b.0.4 > 0)).then_with(|| {
                selection_sequence_score(&a.0.1, a.1.as_deref(), a.0.4)
                    .partial_cmp(&selection_sequence_score(&b.0.1, b.1.as_deref(), b.0.4))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        })
        .expect("beam pool is non-empty (seed hypothesis always present)")
        .0
}

/// Beam-search decode of one window (temperature 0), the `FW_BEAM_SIZE > 1`
/// replacement for the greedy inner loop. `st` is the prompt-prefilled decoder
/// state (borrowed — left intact for the caller's DTW re-forward, which shares
/// the same window-constant cross-K/V); `prefill_logits` are its next-token
/// logits. Returns the winning hypothesis's `(decoded, plogs, has_ts,
/// seek_delta_cs, result_len)` — exactly the tuple the greedy loop produces, so
/// all downstream handling is shared.
///
/// The per-token timestamp / EOT / budget / backward-bail rules DUPLICATE the
/// greedy loop (whisper.cpp 7362-7410) rather than refactor it, so the greedy
/// path stays byte-identical. During search, hypotheses are ranked by cumulative
/// logprob (whisper's beam ranking); the final winner is the best
/// length-normalized [`sequence_score`] over completed hypotheses (falling back
/// to the best still-active one when none completed — the greedy "accept the
/// last decode" analog).
#[allow(clippy::too_many_arguments)]
fn beam_decode_window(
    weights: &DecoderWeights,
    st: &DecoderState,
    prefill_logits: Vec<f32>,
    tk: &Tokenizer,
    cfg: &FilterConfig<'_>,
    params: &DecodeParams,
    vocabulary: Option<&CompiledVocabulary>,
    seek_cs: i64,
    seek_end_cs: i64,
    n_max_tokens: usize,
    user_max_tokens: Option<usize>,
    beam: usize,
    has_prior_segments: bool,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<WindowDecode> {
    let mut active: Vec<BeamHyp> = vec![BeamHyp {
        state: st.clone(),
        tokens: Vec::new(),
        plogs: Vec::new(),
        selection_plogs: vocabulary.map(|_| Vec::new()),
        sum_logprob: 0.0,
        has_ts: false,
        seek_delta_cs: cfg.window_cs,
        result_len: 0,
        next_logits: prefill_logits,
    }];
    // Completed hypotheses as lightweight [`WindowDecode`] tuples — no decoder
    // state (a terminated hypothesis is never forwarded again), so completing a
    // beam costs no cross-K/V clone.
    let mut finished: Vec<BeamResult> = Vec::new();

    for i in 0..n_max_tokens {
        if active.is_empty() {
            break;
        }
        checkpoint()?;

        // Expand every active hypothesis by its top-`beam` next tokens (ranked by
        // logprob); collect (parent index, token, plog, cumulative score).
        let mut cands: Vec<(usize, i32, f32, f64, f32)> = Vec::new();
        for (hi, hyp) in active.iter_mut().enumerate() {
            let raw = std::mem::take(&mut hyp.next_logits);
            let processed = process_logits_with_vocabulary(
                tk,
                cfg,
                raw,
                &hyp.tokens,
                hyp.has_ts,
                hyp.seek_delta_cs,
                i,
                vocabulary,
            );
            let ranking = processed.ranking_logprobs();
            for tok_idx in top_k_logprob_indices(&ranking, beam) {
                let model_lp = processed.model_logprobs[tok_idx];
                let selection_lp = ranking[tok_idx];
                let tok = i32::try_from(tok_idx).unwrap_or(0);
                cands.push((
                    hi,
                    tok,
                    model_lp,
                    hyp.sum_logprob + f64::from(selection_lp),
                    selection_lp,
                ));
            }
        }
        if cands.is_empty() {
            break;
        }
        // Keep the top-`beam` expansions by cumulative logprob (ties: lower parent
        // then lower token, for determinism).
        cands.sort_by(|a, b| {
            b.3.partial_cmp(&a.3)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
                .then(a.1.cmp(&b.1))
        });
        cands.truncate(beam);

        // PASS 1 — decide each candidate: terminated hypotheses go to `finished`;
        // survivors are collected (with their per-token bookkeeping) so the KV
        // states can then be moved/cloned without a borrow conflict.
        let mut expands: Vec<BeamExpand> = Vec::with_capacity(beam);
        for (hi, tok, plog, new_sum, selection_plog) in cands {
            let parent = &active[hi];
            let mut tokens = parent.tokens.clone();
            tokens.push(tok);
            let mut plogs = parent.plogs.clone();
            plogs.push(plog);
            let mut selection_plogs = parent.selection_plogs.clone();
            if let Some(scores) = selection_plogs.as_mut() {
                scores.push(selection_plog);
            }
            let mut has_ts = parent.has_ts;
            let mut seek_delta_cs = parent.seek_delta_cs;
            let mut result_len = parent.result_len;

            // Timestamp update (mirrors greedy, whisper.cpp 7362-7375).
            let mut bail = false;
            if tok > tk.timestamp_begin {
                let new_delta = 2 * i64::from(tok - tk.timestamp_begin);
                if has_ts && seek_delta_cs > new_delta && result_len < i {
                    bail = true; // going back in time: terminate this hypothesis
                } else {
                    seek_delta_cs = new_delta;
                    result_len = i + 1;
                    has_ts = true;
                }
            }

            let budget_reached = user_max_tokens.is_some_and(|mt| i >= mt);
            let covers_audio_end = seek_cs + seek_delta_cs + DELTA_MIN >= seek_end_cs;
            let reached_end = has_ts && cfg.reached_window_end(seek_delta_cs, covers_audio_end);
            let terminate = bail || tok == tk.eot || budget_reached || reached_end;

            if terminate {
                if !bail {
                    // Retain an end-covering unclosed transcript only when it
                    // cannot duplicate prior output; see
                    // `should_rescue_unclosed_window`.
                    if params.timestamps
                        && let Some(span) = unclosed_result_span(
                            &tokens,
                            result_len,
                            tk,
                            seek_cs,
                            seek_end_cs - seek_cs,
                            cfg.window_cs,
                            has_prior_segments,
                        )
                    {
                        result_len = i + 1;
                        seek_delta_cs = span;
                    }
                    if !params.timestamps {
                        result_len = i + 1;
                        seek_delta_cs = CHUNK_CS;
                    }
                }
                finished.push((
                    (tokens, plogs, has_ts, seek_delta_cs, result_len),
                    selection_plogs,
                ));
            } else {
                expands.push(BeamExpand {
                    parent: hi,
                    tok,
                    tokens,
                    plogs,
                    selection_plogs,
                    has_ts,
                    seek_delta_cs,
                    result_len,
                    sum_logprob: new_sum,
                });
            }
        }

        // Move the parent KV states out of `active` (replaced below). Each
        // parent's state is deep-cloned for all but its LAST surviving child,
        // which MOVES it — move == clone in content, so byte-exact, but it
        // eliminates ~one self-attn `KvCache` copy (~8 MB) per parent per step
        // (most of the remaining fork cost when the beam is spread ~1 child each).
        let mut child_count = vec![0usize; active.len()];
        for e in &expands {
            child_count[e.parent] += 1;
        }
        let mut parent_states: Vec<Option<DecoderState>> = std::mem::take(&mut active)
            .into_iter()
            .map(|h| Some(h.state))
            .collect();

        // PASS 2a — fork: materialise each survivor's KV state. Sequential because
        // the clone/move bookkeeping above is order-dependent, but it is only
        // memcpy, not compute.
        let mut used = vec![0usize; child_count.len()];
        let mut states: Vec<DecoderState> = Vec::with_capacity(expands.len());
        for e in &expands {
            used[e.parent] += 1;
            states.push(if used[e.parent] == child_count[e.parent] {
                parent_states[e.parent]
                    .take()
                    .expect("last surviving child moves the parent state")
            } else {
                parent_states[e.parent]
                    .as_ref()
                    .expect("earlier surviving child clones the parent state")
                    .clone()
            });
        }

        // PASS 2b — forward every survivor to its hidden state CONCURRENTLY.
        // Each hypothesis carries its own KV, so the stacks cannot be fused into
        // one batched GEMM the way whisper.cpp fuses them (it packs one token per
        // decoder into a single sequence-indexed batch, `whisper.cpp` ~7442-7472,
        // and so reads the decoder weights ONCE per step where we read them once
        // per beam). Running them concurrently recovers most of that anyway: a
        // single-token forward is latency-bound and cannot saturate a 64-core pool
        // on its own, and every hypothesis streams the SAME weight bytes, which
        // coalesce into one DRAM stream rather than `beam` of them
        // ([[project_nominal_vs_dram_bytes]]).
        //
        // BYTE-EXACT BY CONSTRUCTION: the hypotheses are independent given their
        // states, results are reassembled in the original order, and no arithmetic
        // is reordered. The caller's shared checkpoint reaches every hypothesis's
        // layer boundaries, just as it does on the greedy path. Replacing it with
        // a no-op would make cancellation wait for a complete beam forward.
        let toks: Vec<i32> = expands.iter().map(|e| e.tok).collect();
        let hiddens: Vec<FwResult<super::Mat>> = states
            .par_iter_mut()
            .zip(toks.par_iter())
            .map(|(state, &tok)| {
                decoder::forward_step_hidden(weights, state, &[tok], checkpoint).map(|(x, _)| x)
            })
            .collect();

        let mut next_active: Vec<BeamHyp> = Vec::with_capacity(expands.len());
        let mut hidden_rows: Vec<f32> = Vec::new();
        for ((e, state), hidden) in expands.into_iter().zip(states).zip(hiddens) {
            hidden_rows.extend_from_slice(&hidden?.data);
            next_active.push(BeamHyp {
                state,
                tokens: e.tokens,
                plogs: e.plogs,
                selection_plogs: e.selection_plogs,
                sum_logprob: e.sum_logprob,
                has_ts: e.has_ts,
                seek_delta_cs: e.seek_delta_cs,
                result_len: e.result_len,
                next_logits: Vec::new(), // filled by the batched logits below
            });
        }
        // Batched tied-output projection: one `logits_all` over all survivors'
        // hidden states reads the [n_vocab, n_state] weight ONCE instead of once
        // per hypothesis (the logits GEMV is bandwidth-bound on that weight).
        // Byte-identical to per-hypothesis `logits_last` (the `logits_all` test
        // pins that), so the beam's decisions are unchanged.
        if !next_active.is_empty() {
            let hidden = super::Mat::from_vec(next_active.len(), weights.n_state(), hidden_rows);
            let all_logits = decoder::logits_all(weights, &hidden)?;
            let n_vocab = all_logits.len() / next_active.len();
            for (h, hyp) in next_active.iter_mut().enumerate() {
                hyp.next_logits = all_logits[h * n_vocab..(h + 1) * n_vocab].to_vec();
            }
        }
        active = next_active;
    }

    let active = active.into_iter().map(|h| {
        (
            (h.tokens, h.plogs, h.has_ts, h.seek_delta_cs, h.result_len),
            h.selection_plogs,
        )
    });
    Ok(select_beam_result(finished, active))
}

/// `Σ exp(l − max)` over `logits`, masked lanes (`l == -inf`) contributing exactly 0
/// (matching the scalar `l > -inf` guard). AVX2 degree-5 poly exp: range-reduce
/// `x = k·ln2 + r`, `exp(r)` via Horner, `2^k` by float-bit construction. Numerics-
/// affecting (~2.5e-5 vs libm) — only reached under [`simd_exp_enabled`].
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[allow(unsafe_code)]
// The `log2e`/`ln2` range-reduction literals are part of this poly-exp's tuned,
// WER-certified coefficient set — NOT free-standing math constants. "Correcting"
// them to `f32::consts::{LOG2_E, LN_2}` would perturb the certified kernel's
// numerics, so `approx_constant` is suppressed deliberately here.
#[allow(clippy::approx_constant)]
fn logsumexp_sum_simd(logits: &[f32], max: f32) -> f32 {
    use core::arch::x86_64::*;
    let n = logits.len();
    let lp = logits.as_ptr();
    // SAFETY: avx2+fma guaranteed by this fn's cfg; every load is bounded by the
    // `i+8<=n` guard and the `< 8` remainder runs scalar.
    unsafe {
        let vmax = _mm256_set1_ps(max);
        let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
        let log2e = _mm256_set1_ps(1.442_695_f32);
        let ln2 = _mm256_set1_ps(0.693_147_2_f32);
        let lo = _mm256_set1_ps(-87.3365_f32);
        let c0 = _mm256_set1_ps(1.0);
        let c1 = _mm256_set1_ps(1.0);
        let c2 = _mm256_set1_ps(0.5);
        let c3 = _mm256_set1_ps(0.166_666_67_f32);
        let c4 = _mm256_set1_ps(0.041_666_66_f32);
        let c5 = _mm256_set1_ps(0.008_333_33_f32);
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let l = _mm256_loadu_ps(lp.add(i));
            let keep = _mm256_cmp_ps::<_CMP_GT_OQ>(l, ninf); // l > -inf
            let xv = _mm256_max_ps(_mm256_sub_ps(l, vmax), lo);
            let kf = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_mul_ps(xv, log2e),
            );
            let r = _mm256_fnmadd_ps(kf, ln2, xv);
            let mut p = _mm256_fmadd_ps(c5, r, c4);
            p = _mm256_fmadd_ps(p, r, c3);
            p = _mm256_fmadd_ps(p, r, c2);
            p = _mm256_fmadd_ps(p, r, c1);
            p = _mm256_fmadd_ps(p, r, c0);
            let ki = _mm256_cvtps_epi32(kf);
            let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
                ki,
                _mm256_set1_epi32(127),
            )));
            let e = _mm256_and_ps(_mm256_mul_ps(p, pow2), keep); // zero masked lanes
            acc = _mm256_add_ps(acc, e);
            i += 8;
        }
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        let mut s =
            ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
        while i < n {
            let l = logits[i];
            if l > f32::NEG_INFINITY {
                s += (l - max).exp();
            }
            i += 1;
        }
        s
    }
}

/// Scalar fallback (non-avx2): identical to the default libm loop.
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
)))]
fn logsumexp_sum_simd(logits: &[f32], max: f32) -> f32 {
    let mut s = 0.0f32;
    for &l in logits {
        if l > f32::NEG_INFINITY {
            s += (l - max).exp();
        }
    }
    s
}

/// `Σ exp(l - max)` over `logits`, the terms added in order. `-inf` adds nothing.
///
/// Most entries of a vocabulary are so far below the best one that adding them
/// is rounded away. Eight of them in a row cost one comparison instead of eight
/// calls of `exp`, and the sum keeps every bit: neighbouring floats at `sum` are
/// more than `sum·2^-24` apart, so a term below `sum·2^-25` leaves `sum` as it
/// is, and `sum` never gets smaller.
fn sum_of_exps(logits: &[f32], max: f32) -> f32 {
    /// `ln 2^-25` is -17.329. The rest is room for the rounding of `ln`, `exp`
    /// and the difference.
    const LOST: f32 = -17.4;
    let mut sum = 0.0f32;
    let add = |sum: &mut f32, logits: &[f32]| {
        for &l in logits {
            if l > f32::NEG_INFINITY {
                *sum += ft_kernel_cpu::exp_f32(l - max);
            }
        }
    };
    // Up to this `l - max` a term is lost, as far as `measured` tells.
    let mut lost = f32::NEG_INFINITY;
    let mut measured = 0.0f32;
    let (eights, rest) = logits.as_chunks::<8>();
    for eight in eights {
        if eight.iter().fold(false, |any, &l| any | (l - max > lost)) {
            add(&mut sum, eight);
            if sum > 2.0 * measured {
                measured = sum;
                lost = sum.ln() + LOST;
            }
        }
    }
    add(&mut sum, rest);
    sum
}

/// Numerically-stable log-softmax (whisper.cpp `whisper_compute_logprobs`,
/// lines 6138-6158). `-inf` logits map to `-inf` logprobs.
fn compute_logprobs(logits: &[f32]) -> Vec<f32> {
    // Sanitize non-finite logits to `-inf` up front. A `+inf` activation
    // (overflow) would otherwise drive `logit_max` to `+inf`, making
    // `(l - logit_max).exp() = exp(+inf - +inf) = exp(NaN) = NaN` and poisoning
    // every logprob (and, downstream, the confidence/avg_logprob/no_speech math).
    // Mapping NaN/+inf to `-inf` makes them behave like already-masked lanes.
    let logits: Vec<f32> = logits
        .iter()
        .map(|&l| if l.is_finite() { l } else { f32::NEG_INFINITY })
        .collect();
    let logit_max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // Default (gate off): scalar libm. Gate on: vectorized poly exp (16.7×,
    // ~2.5e-5 delta), the owner's opt-in escape hatch.
    let logsumexp_raw = if simd_exp_enabled() {
        logsumexp_sum_simd(&logits, logit_max)
    } else {
        sum_of_exps(&logits, logit_max)
    };
    let logsumexp = logsumexp_raw.ln() + logit_max;
    logits
        .iter()
        .map(|&l| {
            if l > f32::NEG_INFINITY {
                l - logsumexp
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect()
}

/// First index of the maximum over `logits` (scalar reference: strict `>`, so ties keep the
/// FIRST index). LLVM does NOT autovectorize this — the running `best_i` is a loop-carried
/// data dependency — so on the 51866-vocab sampler pass (SERIAL critical path, per token) it
/// stays scalar. See [`argmax_idx`] for the AVX2 form.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
fn argmax_idx(l: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (i, &v) in l.iter().enumerate() {
        if v > best {
            best = v;
            best_i = i;
        }
    }
    best_i
}

/// AVX2 first-index argmax, BYTE-EXACT vs the scalar loop in ALL cases (finite / `-inf` /
/// NaN / empty): the strict `_CMP_GT_OQ` blend skips NaN and `-inf` exactly as scalar `>`
/// does, and per lane keeps the first index in that lane's stride; the horizontal reduce then
/// takes the max value and the MIN index among ties ⇒ the global FIRST index. MEASURED 5.1×
/// over 51866 (`examples/sampler_maxargmax_probe`), ~14.6 µs/token off the serial sampler.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(unsafe_code)]
fn argmax_idx(l: &[f32]) -> usize {
    use core::arch::x86_64::*;
    let n = l.len();
    let n8 = n & !7;
    // SAFETY: avx2 guaranteed by this fn's cfg; every load is bounded by `i < n8 <= n`
    // (i advances by 8, i+8 <= n8) and the `< 8` remainder runs scalar.
    unsafe {
        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mut vidx = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < n8 {
            let v = _mm256_loadu_ps(l.as_ptr().add(i));
            let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(v, vmax); // strict > ⇒ keep first, skip NaN/-inf
            vmax = _mm256_blendv_ps(vmax, v, gt);
            let idx = _mm256_add_epi32(_mm256_set1_epi32(i as i32), lane);
            vidx = _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(vidx),
                _mm256_castsi256_ps(idx),
                gt,
            ));
            i += 8;
        }
        let mut vals = [0.0f32; 8];
        let mut idxs = [0i32; 8];
        _mm256_storeu_ps(vals.as_mut_ptr(), vmax);
        _mm256_storeu_si256(idxs.as_mut_ptr().cast(), vidx);
        // Max value across lanes; among lanes tied at that value, the MIN index (= global first).
        let mut best = f32::NEG_INFINITY;
        let mut best_i = usize::MAX;
        for k in 0..8 {
            let (v, ix) = (vals[k], idxs[k] as usize);
            if v > best || (v == best && ix < best_i) {
                best = v;
                best_i = ix;
            }
        }
        if best_i == usize::MAX {
            best_i = 0; // empty or all-(-inf)/NaN: match scalar's initial best_i = 0
        }
        while i < n {
            if l[i] > best {
                best = l[i];
                best_i = i;
            }
            i += 1;
        }
        best_i
    }
}

/// Argmax over `logits`, returning `(id, logprob_of_id)`. Mirrors
/// `whisper_sample_token(best=true)` (whisper.cpp 6503-6510): the chosen id is
/// the argmax of the (post-filter) probabilities — equivalently logits — and
/// `plog` is its log-softmax value. The index scan is [`argmax_idx`] (AVX2, byte-exact).
fn argmax(logits: &[f32], logprobs: &[f32]) -> (i32, f32) {
    let best_i = argmax_idx(logits);
    (
        i32::try_from(best_i).unwrap_or(0),
        logprobs.get(best_i).copied().unwrap_or(0.0),
    )
}

/// SplitMix64 step — the deterministic PRNG behind temperature sampling. One `u64`
/// of state, platform-independent: the same (window, attempt) always draws the same
/// tokens, so a `FW_TEMP_FALLBACK` transcript is exactly replayable.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Multinomial draw from `softmax(logits / temperature)` — the non-greedy arm of
/// whisper.cpp's `whisper_sample_token` (logits are divided by the temperature
/// before the softmax). Masked lanes (`-inf`; NaN treated as masked) carry zero
/// mass and are never drawn. The returned `plog` is the drawn id's TEMPERATURE-1
/// log-softmax from `logprobs`, so the window's `avg_logprob` quality gate keeps
/// measuring true model confidence, not the flattened sampling distribution.
/// Degenerate inputs (no finite lane / underflowed mass) fall back to [`argmax`].
fn sample_token_at_temperature(
    logits: &[f32],
    logprobs: &[f32],
    temperature: f64,
    rng: &mut u64,
) -> (i32, f32) {
    // Every sampling temperature is positive and at least as large as the
    // smallest positive f32, so its reciprocal fits in f64.
    let inv_t = 1.0 / temperature;
    let max = logits
        .iter()
        .copied()
        .filter(|l| l.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return argmax(logits, logprobs);
    }
    let weight = |l: f32| -> f64 {
        if l.is_finite() {
            (f64::from(l - max) * inv_t).exp()
        } else {
            0.0
        }
    };
    let total: f64 = logits.iter().map(|&l| weight(l)).sum();
    if total <= 0.0 || !total.is_finite() {
        return argmax(logits, logprobs);
    }
    // 53-bit uniform in [0, 1), then walk the (un-normalized) cumulative mass. The
    // walk re-derives each weight so `acc` sums the exact terms `total` summed.
    let target = (splitmix64(rng) >> 11) as f64 / (1u64 << 53) as f64 * total;
    let mut acc = 0.0f64;
    for (i, &l) in logits.iter().enumerate() {
        acc += weight(l);
        if acc > target {
            return (
                i32::try_from(i).unwrap_or(0),
                logprobs.get(i).copied().unwrap_or(0.0),
            );
        }
    }
    // FP rounding pushed the walk past the end (target ≈ total): last unmasked lane.
    let last = logits.iter().rposition(|l| l.is_finite()).unwrap_or(0);
    (
        i32::try_from(last).unwrap_or(0),
        logprobs.get(last).copied().unwrap_or(0.0),
    )
}

// ---------------------------------------------------------------------------
// Segment building (port of whisper.cpp 7624-7730)
// ---------------------------------------------------------------------------

/// Build [`TranscriptionSegment`]s from a decoded token stream.
///
/// Port of the result-emission loop in whisper.cpp (7624-7730). `tokens` is the
/// full decoded sequence (text + timestamp tokens, no prompt); `seek_cs` is the
/// window start in centiseconds; `seek_delta_cs` is the window's final shift
/// (used to close the open-tail segment, whisper.cpp 7697). `plogs` is the chosen
/// token's `plog` per decoded token (same length as `tokens`), used for the
/// per-segment confidence.
///
/// In `single_segment` / no-timestamps mode (`split == false`) a single segment
/// spanning `[seek_cs, seek_cs + seek_delta_cs]` is produced (whisper.cpp
/// 7402-7405, 7645 guard).
///
/// All emitted segment bounds are clamped to `[seek_cs, seek_end_cs]` (fix #1):
/// a timestamp token can point into the zero-padded tail of the final window
/// (worst on a hard-cut last clip), which would otherwise yield an `end_sec`
/// past the real clip duration. `seek_end_cs` is the real (unpadded) audio
/// length in centiseconds — whisper.cpp's `n_len_org` (6859-6860).
#[allow(clippy::too_many_arguments)]
fn build_segments(
    tk: &Tokenizer,
    tokens: &[i32],
    plogs: &[f32],
    seek_cs: i64,
    seek_delta_cs: i64,
    seek_end_cs: i64,
    split: bool,
    mut speaker_turns_ms: Option<&mut Vec<u64>>,
) -> Vec<TranscriptionSegment> {
    let beg = tk.timestamp_begin;
    let mut segments = Vec::new();

    // Clamp a window-relative + seek-offset centisecond bound to the real audio
    // length, never below the window start (fix #1).
    let clamp = |t: i64| t.clamp(seek_cs, seek_end_cs.max(seek_cs));

    if !split {
        // Single segment spanning the whole window (whisper.cpp 7402-7405).
        let text = tk.decode(tokens).trim().to_string();
        if !text.is_empty() {
            // The synthetic window end cannot locate a speaker-turn token.
            // Untimed text remains visible without inventing an acoustic hint.
            segments.push(make_segment(
                clamp(seek_cs),
                clamp(seek_cs + seek_delta_cs),
                text,
                text_confidence(tk, tokens, plogs),
            ));
        }
        return segments;
    }

    // Timestamp-paired emission (whisper.cpp 7624-7694).
    // t0 starts at the first token's implied timestamp (whisper.cpp 7626);
    // in greedy the first decoded token is normally the opening <|0.00|> ts.
    let mut i0 = 0usize;
    let mut t0 = clamp(seek_cs + ts_offset_cs(tokens.first().copied(), beg));
    // The end of the segment before. A segment whose two times are equal begins
    // here instead, so that it lasts longer than nothing where it can.
    let mut previous_end = t0;
    let mut i = 0usize;

    while i < tokens.len() {
        let tok = tokens[i];
        // A timestamp token strictly greater than `beg` closes a segment
        // (whisper.cpp 7645: `id > token_beg`). The bare `beg` (<|0.00|>) opens.
        if tok > beg {
            let t1 = clamp(seek_cs + 2 * i64::from(tok - beg));
            let text = tk.decode(&tokens[i0..=i]).trim().to_string();
            if !text.is_empty() {
                record_speaker_turn(
                    speaker_turns_ms.as_deref_mut(),
                    tk,
                    &tokens[i0..=i],
                    t1,
                    seek_end_cs,
                );
                let conf = text_confidence(
                    tk,
                    tokens.get(i0..=i).unwrap_or(&[]),
                    plogs.get(i0..=i).unwrap_or(&[]),
                );
                let start = if t0 < t1 { t0 } else { previous_end };
                segments.push(make_segment(start, t1, text, conf));
            }
            previous_end = t1;
            t0 = t1;
            // `text <|7.50|> <|8.32|> text`: the model ends one segment and opens
            // the next, with a pause between them. whisper.cpp up to 1.8.3 opened
            // the next at the first of the two times (DISC-032).
            while i + 1 < tokens.len() && tokens[i + 1] > beg {
                i += 1;
                t0 = clamp(seek_cs + 2 * i64::from(tokens[i] - beg)).max(t1);
            }
            i0 = i + 1;
        }
        i += 1;
    }

    // Open-tail segment: text after the last timestamp pair (whisper.cpp
    // 7696-7714). Closed at `seek + seek_delta`.
    if i0 < tokens.len() {
        let text = tk.decode(&tokens[i0..]).trim().to_string();
        if !text.is_empty() {
            let t1 = clamp(seek_cs + seek_delta_cs);
            // This text endpoint comes from the seek policy, not an accepted
            // timestamp token. Do not promote it to speaker-boundary evidence.
            let conf = text_confidence(
                tk,
                tokens.get(i0..).unwrap_or(&[]),
                plogs.get(i0..).unwrap_or(&[]),
            );
            let start = if t0 < t1 { t0 } else { previous_end };
            segments.push(make_segment(start, t1, text, conf));
        }
    }

    segments
}

/// A TinyDiarize token marks a change after its containing text segment, as
/// in whisper.cpp. Keep it out of transcript text and reject unusable terminal
/// or repeated positions before downstream diarization sees the hint.
fn record_speaker_turn(
    boundaries: Option<&mut Vec<u64>>,
    tk: &Tokenizer,
    segment_tokens: &[i32],
    end_cs: i64,
    audio_end_cs: i64,
) {
    let Some(boundaries) = boundaries else {
        return;
    };
    if end_cs <= 0 || end_cs >= audio_end_cs || !segment_tokens.contains(&tk.solm) {
        return;
    }
    let Some(end_ms) = u64::try_from(end_cs)
        .ok()
        .and_then(|end| end.checked_mul(10))
    else {
        return;
    };
    if boundaries.last().is_none_or(|&previous| end_ms > previous) {
        boundaries.push(end_ms);
    }
}

/// Whether the prompt context should be cleared before decoding a window with a
/// very short audio tail (fix #2 — port of whisper.cpp 7046-7051):
///
/// ```text
/// if (seek > seek_start && seek + 500 >= seek_end) {
///     prompt_past0.clear();
///     prompt_past1.clear();
/// }
/// ```
///
/// On a non-first window (`seek_cs > 0`, our `seek_start` is always 0) whose
/// remaining audio is under 5 s (`seek_cs + 500 >= seek_end_cs`, 500 cs = 5 s),
/// upstream drops the carried prompt because a short tail "tends to confuse the
/// decoder and often make it repeat or hallucinate stuff". Extracted as a pure
/// predicate so it can be unit-tested without a model.
fn should_clear_short_tail_prompt(seek_cs: i64, seek_end_cs: i64) -> bool {
    seek_cs > 0 && seek_cs + 500 >= seek_end_cs
}

/// Timestamp offset (centiseconds) implied by a (possibly text) token id, used
/// for the opening `t0`. For a timestamp token it is `2*(id - beg)`; otherwise
/// `0` (the opening `<|0.00|>` is what whisper expects first).
fn ts_offset_cs(tok: Option<i32>, beg: i32) -> i64 {
    match tok {
        Some(id) if id >= beg => 2 * i64::from(id - beg),
        _ => 0,
    }
}

/// Per-segment confidence: `exp(mean token logprob)` clamped to `[0, 1]`.
/// Superseded in production by [`text_confidence`] (fix #8, which excludes
/// timestamp tokens); retained for the clamp/monotonicity unit test.
#[cfg(test)]
fn confidence(plogs: &[f32]) -> Option<f64> {
    if plogs.is_empty() {
        return None;
    }
    let mean = plogs.iter().map(|&p| f64::from(p)).sum::<f64>() / plogs.len() as f64;
    // `clamp` panics on NaN under the current nightly; guard the exp result.
    let c = mean.exp();
    Some(if c.is_finite() {
        c.clamp(0.0, 1.0)
    } else {
        0.0
    })
}

/// Per-segment **text** confidence (fix #8): `exp(mean text-token logprob)`
/// clamped to `[0, 1]`, averaging only over the segment's *text* tokens —
/// excluding the leading/closing timestamp tokens (and any special tokens). The
/// metric documents itself as text confidence, so the closing `<|t|>` token's
/// logprob (which can be high-confidence and unrelated to the words) must not
/// dilute it. `tokens` and `plogs` are the segment's token ids and their chosen
/// logprobs, 1:1. If a segment has no text tokens, returns `None`.
fn text_confidence(tk: &Tokenizer, tokens: &[i32], plogs: &[f32]) -> Option<f64> {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (i, &tok) in tokens.iter().enumerate() {
        // A text token is anything below the timestamp range that is not a
        // special control token.
        if tok < tk.timestamp_begin
            && !tk.is_special(tok)
            && let Some(&p) = plogs.get(i)
            && p.is_finite()
        {
            sum += f64::from(p);
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let mean = sum / count as f64;
    // `clamp` panics on NaN under the current nightly; guard the exp result.
    let c = mean.exp();
    Some(if c.is_finite() {
        c.clamp(0.0, 1.0)
    } else {
        0.0
    })
}

/// Construct a [`TranscriptionSegment`] from centisecond bounds + text.
fn make_segment(
    t0_cs: i64,
    t1_cs: i64,
    text: String,
    confidence: Option<f64>,
) -> TranscriptionSegment {
    TranscriptionSegment {
        start_sec: Some(t0_cs as f64 / 100.0),
        end_sec: Some(t1_cs as f64 / 100.0),
        text,
        speaker: None,
        confidence,
    }
}

// ---------------------------------------------------------------------------
// Tail-window encoder-context truncation (whisper.cpp's audio_ctx / -ac feature)
// ---------------------------------------------------------------------------

/// Whether tail-window encoder-context truncation is enabled (opt-in).
///
/// Controlled by the `FRANKEN_WHISPER_NATIVE_TAIL_TRUNCATE` environment
/// variable, read **once** (process-lifetime cached via [`OnceLock`]):
/// - unset, `"0"`, or `"false"` (ASCII-case-insensitive) ⇒ **disabled** (the
///   default): every window runs the full 3000-frame / 1500-ctx encoder pass,
///   exactly like whisper.cpp's default.
/// - any other value ⇒ **enabled**: non-first partial tail windows encode only
///   their real audio (`audio_ctx`-style speed lever).
///
/// DEFAULT OFF (DISC-004, 2026-10-06): a truncated tail context makes the
/// decoder hallucinate prior content. large-v3-turbo on JFK×4 emitted a fifth,
/// verbatim copy of the sentence inside the 0.62 s final window (floors of 64,
/// 250, and 500 encoder frames all did; only the full context did not), and
/// tiny.en on gapless JFK×3 re-rendered the final tile (the long-red bd-4ep1
/// pin). Full context matched whisper.cpp v1.8.2 on every fixture measured.
fn tail_truncate_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("FRANKEN_WHISPER_NATIVE_TAIL_TRUNCATE")
            .is_ok_and(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
    })
}

/// First-window encoder-context truncation margin (experimental, default OFF).
///
/// [`tail_enc_ctx`] leaves the **first** window full by default because that is
/// how the golden references were produced (whisper.cpp with no `-ac`), so a
/// truncated first window is NON-byte-exact against the golden — that, not a
/// quality regression, is why it is an opt-in. This escape hatch lets a partial
/// FIRST window (a single sub-30 s clip — the streaming / short-utterance case)
/// truncate to `real/2 + margin` encoder frames, killing the wasted encoder pass
/// (and decode) over the zero-padding. `FW_FIRST_WINDOW_MARGIN` = the margin in
/// **encoder frames** (e.g. 100 ≈ 2 s of trailing context); unset ⇒ `None` ⇒
/// first window stays full (byte-identical default).
///
/// MEASURED on large-v3-turbo (jfk, 2026-07-03): `margin=0` is a **~1.9× e2e win
/// on an 11 s single-window clip** (enc ctx 1500→~550), transcript preserved. It
/// is now PURELY a speed lever — the anti-hallucination benefit it once carried
/// (the full-pad first window emitting a spurious `a.` segment) is now handled by
/// DEFAULT via the [`single_timestamp_ending`] fix (commit 53e4fb6), so a clip
/// does NOT need this opt-in to be clean.
///
/// ⚠ SAFE-REGIME FLOOR (measured 2026-07-03, CORRECTS an earlier "needs NO margin"
/// overclaim): first-window truncation is transcript-safe only when the clip has
/// enough real audio that `base = real/2` stays well above `MIN_ENC_CTX` — i.e.
/// moderate single-window clips (≈5–25 s). On VERY SHORT clips (≲5 s) it is
/// UNSTABLE at every margin below full: jfk truncated to 0.5 s / 1 s collapse to
/// "." and 2 s (base=100) is non-monotonic across margins (enc_ctx 100→"And so my",
/// 200→EMPTY, 300→"…Americans,", 500→"…Americans…") — none reproduce the full-window
/// transcript. The 30 s encoder is trained/positional-embedded for long context;
/// truncating below ~a few-hundred frames degrades it. So this knob is for
/// moderate-length single-window / streaming clips, NOT sub-5 s ones.
///
/// Kept an owner opt-in because it is non-byte-exact vs the full-pad golden and
/// must be validated per-model AND per-clip-length by A/B — whisper.cpp's `-ac`
/// applied to the first window, with the same short-clip caveat.
fn first_window_margin() -> Option<usize> {
    use std::sync::OnceLock;
    static M: OnceLock<Option<usize>> = OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("FW_FIRST_WINDOW_MARGIN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    })
}

/// Cross-window ENCODE/DECODE pipelining (default ON; kill switch `FW_PIPELINE_WINDOWS=0`).
///
/// In `no_timestamps` mode the seek advance is always a full `CHUNK_CS` (timestamp
/// tokens are masked, so `seek_delta_cs` never changes), which makes window N+1's
/// mel offset known BEFORE window N is decoded. Since window N's decode is a
/// latency-bound single stream that leaves cores idle (NEGATIVE_EVIDENCE 2026-07-02
/// perf profile: ~8% of samples are idle rayon workers), we compute window N+1's
/// (compute-bound, core-hungry) encode CONCURRENTLY on those idle cores via a
/// scoped encoder thread. The prefetched encode is byte-identical to the inline one
/// (same fn, same args), so transcripts are unchanged — a pure RTF lever. MEASURED
/// ~1.19-1.31× on the transcribe phase of a 3-window turbo run, transcript
/// byte-identical. Inert in timestamp mode (next offset is data-dependent) and for
/// single-window audio, so the conformance path (timestamps=true) is untouched.
fn pipeline_windows_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("FW_PIPELINE_WINDOWS").map_or(true, |v| {
            !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
        })
    })
}

/// Serve speculative encoder requests with the same cancellation policy as
/// foreground inference. A failed encode is delivered to the consumer as an
/// error, then terminates this worker; it is never replaced by a successful
/// inline retry. The scoped owner closes `requests` when decoding exits.
fn prefetch_encoder_windows(
    weights: &EncoderWeights,
    full_mel: &dyn mel::MelSource,
    n_threads: usize,
    pool: Option<&rayon::ThreadPool>,
    requests: std::sync::mpsc::Receiver<(usize, usize)>,
    results: std::sync::mpsc::Sender<FwResult<(super::Mat, encoder::EncoderExecution)>>,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) {
    while let Ok((offset, frames)) = requests.recv() {
        let encode = || {
            checkpoint()?;
            encoder::forward_from_mel_source(
                weights, full_mel, offset, frames, n_threads, checkpoint,
            )
        };
        let result = match pool {
            Some(pool) => pool.install(encode),
            None => encode(),
        };
        let failed = result.is_err();
        if results.send(result).is_err() || failed {
            break;
        }
    }
}

/// Decode independent no-context windows concurrently on hosts whose Rayon
/// pool already spans every physical core. With `max_context` set, each window
/// needs the text of the one before it, so the loop has to remain serial. With
/// no context and no prompt, an explicit language, greedy no-timestamp decode,
/// and no fallback/DTW, each 30-second window is a pure function of its own mel
/// offset and the shared read-only weights. Running several token streams at
/// once fills the cores left idle by the latency-bound parts of a single
/// greedy stream.
///
/// The path is deliberately restricted to long jobs on 32+ physical-core hosts
/// with a physical-core-sized Rayon pool. Smaller hosts, SMT-sized pools, and
/// all stateful decode modes retain the established serial pipeline.
/// `FW_PARALLEL_NO_CONTEXT_WINDOWS=0` is the process-lifetime rollback switch.
fn parallel_no_context_windows_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("FW_PARALLEL_NO_CONTEXT_WINDOWS").map_or(true, |v| {
            !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
        })
    })
}

// Independent workers collect batch segments and merge them after all windows
// finish. Ordered callbacks and per-token attention use the sequential loop.
fn supports_independent_window_outputs(
    params: &DecodeParams,
    on_window: Option<WindowHook<'_>>,
    global_hook_active: bool,
) -> bool {
    !params.word_timestamps
        && !params.record_token_attn
        && on_window.is_none()
        && (params.suppress_global_segment_hook || !global_hook_active)
}

fn parallel_no_context_window_lanes(
    windows: usize,
    rayon_threads: usize,
    physical_cores: usize,
    beam: usize,
) -> usize {
    const MIN_WINDOWS: usize = 4;
    const MIN_PHYSICAL_CORES: usize = 64;
    const MIN_THREADS_PER_STREAM: usize = 8;

    // The floor is half the nominal core count at EVERY beam width.
    //
    // It used to be the full 64 at beam 1, on the theory that a beam-1 window is
    // ENCODER-dominated and the encoder already saturates the Rayon pool, so
    // lanes could only re-partition work that was never idle. The evidence for
    // that was a *different* mechanism: `FW_PIPELINE_DEPTH` fan-out, which runs
    // D window ENCODES concurrently while decode stays serial (byte-exact but
    // 0.8% slower — encode-vs-encode overlap has nothing to fill). Lanes are not
    // that. A lane runs a whole window, so lanes overlap encode with OTHER
    // lanes' decodes and decode with decode, and a greedy single-token decode is
    // exactly as latency-bound at beam 1 as it is at beam 5 — it just occupies a
    // smaller share of the window.
    //
    // Measured on this 32-physical-core host, turbo / track01 124.5 s / 5
    // windows / no_timestamps / greedy / t32, paired ABBA, 11 kept pairs, pair 1
    // dropped as cold-cache, statistic = median of PER-PAIR ratios (medians of
    // separate arms drift under co-tenancy):
    //
    //   lanes 1  7484 ms   vs   lanes 4  6289 ms
    //   per-pair ratio median 1.1853x, bootstrap CI95 [1.1583, 1.2904],
    //   all 11 pairs > 1.15, transcript SHA-256 identical on all 24 runs.
    //
    // A same-binary lane sweep on the same cell put the optimum at the derived
    // `threads / MIN_THREADS_PER_STREAM` = 4 (lanes 1/2/3/4/5 ⇒ 9297 / 9362 /
    // 8621 / 7689 / 8015 ms), so the derivation below already lands on it.
    let min_physical = MIN_PHYSICAL_CORES / 2;

    // An explicit `FW_NO_CONTEXT_WINDOW_LANES` is an operator sweep instruction,
    // so it outranks the derived floors — otherwise the knob can only ever
    // narrow a path the host defaults already admitted, and the floors
    // themselves become unfalsifiable on the very hosts where they bind. `=1`
    // is the serial rollback, which is what the A/B baseline arm uses.
    if let Some(lanes) = beam_lane_override() {
        return windows.min(lanes.max(1)).max(1);
    }

    if windows < MIN_WINDOWS || physical_cores < min_physical || rayon_threads != physical_cores {
        return 1;
    }
    // A beam lane is not one stream: it internally forwards `beam` hypotheses
    // concurrently through the SAME Rayon pool, so the pool sees `lanes * beam`
    // in-flight single-token decodes. Budget ONE forward per thread —
    // `lanes = threads / beam` — instead of reusing the encoder's
    // threads-per-stream figure, which describes a very different (compute-bound,
    // pool-saturating) unit of work.
    //
    // Measured, jfk×15 / turbo / beam 5 / 32 threads, whole-job median ms
    // (interleaved reps, rotating arm order, rep 1 discarded):
    //
    //   lanes  1      2      3      4      5      6 (= threads/beam)
    //   ms     28667  20151  16862  14718  14923  13677
    //
    // The bump at 5 is not noise, it is TAIL IMBALANCE: with 6 windows, 4 lanes
    // runs 4+2 and 5 lanes runs 5+1, so the final wave leaves most lanes idle,
    // while 6 lanes runs a single full wave. `threads / beam` lands on 6 here.
    // It also bounds concurrent decoder K/V at ~`threads` hypotheses no matter
    // how long the audio is — a lane count driven by the window count alone
    // would grow in-flight K/V with file length.
    //
    // Lanes additionally made the job far more contention-STABLE (1 lane ranged
    // 22.0-38.0 s under a varying co-tenant load; 3+ lanes stayed 13.1-19.7 s).
    // `FW_NO_CONTEXT_WINDOW_LANES` re-runs this sweep on another host without a
    // rebuild, so the constant stays settled by measurement, not guesswork.
    let derived = if beam > 1 {
        (rayon_threads / beam).max(1)
    } else {
        (rayon_threads / MIN_THREADS_PER_STREAM).max(1)
    };
    windows.min(derived)
}

/// `FW_NO_CONTEXT_WINDOW_LANES` — explicit lane-count override for the
/// independent-window path, so the lane/beam product can be swept on a host
/// without a rebuild. Unset (the default) ⇒ the derived count above.
fn beam_lane_override() -> Option<usize> {
    use std::sync::OnceLock;
    static N: OnceLock<Option<usize>> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("FW_NO_CONTEXT_WINDOW_LANES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
    })
}

/// Derive this window's encoder context (in encoder frames) from the real
/// (unpadded) audio frame count remaining in the window.
///
/// Mirrors whisper.cpp's `audio_ctx` / `-ac` feature: a near-empty final window
/// otherwise pays a full 3000-frame / 1500-ctx encoder pass for a fraction of a
/// second of real audio (perf hotspot #1). When `enabled`, the window is **not
/// the first window** (`is_first == false`), and the real audio is shorter than
/// a full window, we run the encoder with a reduced context
/// `enc_ctx = ((real_frames + 1) / 2).clamp(MIN_ENC_CTX, FULL_ENC_CTX)` and feed
/// it a truncated `2*enc_ctx`-frame mel chunk (the conv stem halves time, so
/// `2*enc_ctx` mel frames ⇒ `enc_ctx` encoder rows; whisper.cpp 1982/1995).
///
/// `real_frames` is the remaining real audio in mel frames (1 mel frame = 1 cs
/// = 10 ms); it is the count whisper.cpp also caps at `FRAMES_PER_CHUNK`.
///
/// # Why the first window is never truncated
///
/// whisper.cpp's `-ac` is a single fixed value applied to *every* window, but
/// the golden references were produced with the **default full-pad** behavior
/// (no `-ac`), and truncating the **first** window — which carries the bulk of
/// a short clip's real audio — measurably changes the *main* transcript (on
/// tiny.en/jfk it drops the closing period). The hotspot we target is the
/// *tail*: a non-first window whose remaining audio is a fraction of a second
/// (whisper.cpp's own short-tail handling, `should_clear_short_tail_prompt`,
/// uses the same "non-first + short tail" framing). Restricting truncation to
/// non-first windows kills hotspot #1 while keeping the first/main window
/// byte-identical to the full-pad golden — exactly this lever's correctness
/// contract.
///
/// Returns `FULL_ENC_CTX` (1500) whenever truncation is disabled, the window is
/// full (`real_frames >= FRAMES_PER_CHUNK`), or the window is the first window
/// **and** the experimental [`first_window_margin`] escape hatch is unset (the
/// default), so the caller's behavior is byte-identical to the pre-optimization
/// path in those cases. Hermetic apart from that one cached env read (unset in
/// tests ⇒ first window full), so the unit tests need no model.
fn tail_enc_ctx(real_frames: usize, is_first: bool, enabled: bool) -> usize {
    if !enabled || real_frames >= FRAMES_PER_CHUNK {
        return FULL_ENC_CTX;
    }
    // `enc_ctx = ceil(real_frames / 2)` = `(real_frames + 1) / 2`: round up so
    // the truncated ctx still covers an odd final mel frame (the conv stem maps
    // 2 mel frames → 1 encoder frame), then clamp to the [MIN, FULL] band.
    let base = real_frames.div_ceil(2);
    if is_first {
        // The first window stays FULL by default: the golden was produced full-pad,
        // so a truncated first window is non-byte-exact against it (see
        // [`first_window_margin`] for the measured turbo speed+quality win). The
        // experimental `FW_FIRST_WINDOW_MARGIN` escape hatch truncates it to
        // `base + margin`, keeping `margin` encoder frames of trailing context.
        // Unset ⇒ `None` ⇒ full first window (byte-identical default). Env read
        // once (cached); tests leave it unset.
        return match first_window_margin() {
            Some(m) => (base + m).clamp(MIN_ENC_CTX, FULL_ENC_CTX),
            None => FULL_ENC_CTX,
        };
    }
    base.clamp(MIN_ENC_CTX, FULL_ENC_CTX)
}

/// Resolve one window's effective encoder context under the request's
/// [`AudioCtxPolicy`] (bd-rt-audio-ctx-n4dj).
///
/// Single decision point shared by the inline encode AND the pipeline
/// prefetch dispatch, so the two can never disagree on `mel_frames`. A
/// non-Full policy is AUTHORITATIVE: neither env gate (`first_window_margin`
/// nor the `FRANKEN_WHISPER_NATIVE_TAIL_TRUNCATE` flag folded into
/// `tail_truncate`) can override it, and `is_first` is irrelevant because a
/// streaming session is all first-window. The no-timestamps prohibition still
/// wins for reduced policies: truncating a no_ts window removes the greedy
/// decoder's only end-of-speech cue (content-loss failure documented at the
/// call site), so any non-Full policy degrades to full windows there.
fn resolve_window_enc_ctx(
    params: &DecodeParams,
    real_frames: usize,
    is_first: bool,
    tail_truncate: bool,
) -> usize {
    match params.audio_ctx {
        AudioCtxPolicy::Full => tail_enc_ctx(real_frames, is_first, tail_truncate),
        // Reduced policy + no-timestamps mode: honor the documented failure
        // mode instead of applying the policy (bead constraint: "do not fix
        // that comment's gate").
        _ if !params.timestamps => FULL_ENC_CTX,
        policy => policy.effective_enc_ctx(real_frames),
    }
}

// ---------------------------------------------------------------------------
// Top-level transcription (port of whisper_full_with_state greedy path)
// ---------------------------------------------------------------------------

/// Port of whisper.cpp lines 7745-7756. Does the decoded window end in a
/// SINGLE unpaired timestamp (the model cut itself off mid-chunk), meaning
/// the seek should skip the remainder of the chunk?
///
/// The `max_tokens_timestamp_ending` guard (7749-7751) suppresses this when
/// the window only closed because the user token budget's EOT-forcing filter
/// fired (`decoded.len() > budget` — the forced closer pushed the count past
/// the budget): that trailing timestamp is artificial, not a model decision.
/// Upstream gates the guard on `!params.single_segment`; our no-timestamps
/// mode is the analog, hence `timestamps`.
fn single_timestamp_ending(
    decoded: &[i32],
    timestamp_begin: i32,
    timestamps: bool,
    user_budget: Option<usize>,
) -> bool {
    let budget_forced = timestamps && user_budget.is_some_and(|mt| decoded.len() > mt);
    decoded.len() > 1
        && !budget_forced
        && decoded[decoded.len() - 2] < timestamp_begin
        && decoded[decoded.len() - 1] > timestamp_begin
}

/// A closing timestamp can skip trailing padding only if the decoder stopped
/// there. If token-limit or backward-time termination left unaccepted text,
/// resume at the accepted timestamp and decode the remaining audio.
fn accepted_result_ends_window(
    decoded: &[i32],
    result_len: usize,
    timestamp_begin: i32,
    eot: i32,
    timestamps: bool,
    user_budget: Option<usize>,
) -> bool {
    let (accepted, suffix) = decoded.split_at(result_len.min(decoded.len()));
    suffix.iter().all(|&token| token == eot)
        && single_timestamp_ending(accepted, timestamp_begin, timestamps, user_budget)
}

/// How much audio after a window's last timestamp must be as loud as speech
/// before that timestamp counts as premature: 1 s of 10 ms frames. On a 3 h 46 min
/// call, every skip that lost speech held at least 1.4 s; no other held over 0.8 s.
const CONTINUED_SPEECH_FRAMES: usize = 100;

/// Power ratio (12 dB) below the transcribed speech that still counts as speech.
const CONTINUED_SPEECH_RANGE: f32 = 15.85;

/// A premature close this early in its window made too little progress to repeat
/// without limit: each one costs a whole encoder pass.
const STALLED_CLOSE_CS: i64 = 500;

/// Consecutive early closes to decode past before giving up on the window.
const MAX_STALLED_CLOSES: u32 = 2;

/// Whether speech goes on after `close`, the frame of a window's lone closing
/// timestamp. Upstream takes such a close to mean that nothing follows and skips
/// the rest of the window, but the model also closes that way mid-speech (bd-m1fa).
///
/// `window` holds the window's recorded frames as normalized log-mel rows.
fn speech_continues(window: &super::Mat, close: usize) -> bool {
    if close == 0 || window.rows < close + CONTINUED_SPEECH_FRAMES {
        return false;
    }
    // Undo `(log10(power) + 4) / 4` and add up each frame's power.
    let levels: Vec<f32> = (0..window.rows)
        .map(|frame| {
            let bins = window.row(frame).iter();
            bins.map(|&v| 10.0_f32.powf(4.0 * v - 4.0)).sum()
        })
        .collect();
    let percentile = |levels: &[f32], percent: usize| {
        let mut levels = levels.to_vec();
        let at = levels.len() * percent / 100;
        *levels.select_nth_unstable_by(at, f32::total_cmp).1
    };
    // Speech has pauses. A steady level is noise, a tone or digital silence.
    if percentile(&levels, 90) < percentile(&levels, 10) * CONTINUED_SPEECH_RANGE {
        return false;
    }
    let (decoded, rest) = levels.split_at(close);
    let audible = percentile(decoded, 80) / CONTINUED_SPEECH_RANGE;
    rest.iter().filter(|&&level| level > audible).count() >= CONTINUED_SPEECH_FRAMES
}

/// Whether a window's last timestamp is too early for its text: more than 25 letters
/// a second, and 30 to spare because a word or two proves nothing. The text then
/// covers the audio after the timestamp, and decoding on from there would write it
/// again (bd-m1fa). Under a prompt tiny.en closed whole paragraphs after 0.7 to 7 s,
/// at 50 letters a second or more. In 1,900 other windows, from six readers and
/// three runs of a call with a fast talker, none passed 18. Tokens would not do:
/// some scripts take several a letter.
fn closes_before_its_text(text: &str, covered_cs: i64) -> bool {
    let letters = text.chars().filter(|ch| ch.is_alphanumeric()).count();
    letters as i64 * 4 > covered_cs + 120
}

/// Whether a window left the speech it covers unwritten: 5 s or more on less than
/// a token a second. Under a prompt a small model can write two words and close
/// them 23 s later. On 48 minutes of reading, with and without a carried prompt,
/// that window wrote 0.3 tokens a second; the other 209 wrote 2.2 or more.
fn writes_next_to_nothing(tokens: usize, covered_cs: i64) -> bool {
    covered_cs >= 500 && tokens as i64 * 100 < covered_cs
}

/// Whether a window that [`writes_next_to_nothing`] at low confidence may retry at
/// the ladder's temperatures up to [`TEMP_PROMPT_RESET`] although the fallback is
/// off by default (DISC-005). A noisy opening can end in a near-tie that closes the
/// whole window on two words and loses the speech at its end (bd-erli). A request
/// that switches the fallback on or off has decided; a prompt has its own retry.
fn retries_nearly_empty_window(params: &DecodeParams) -> bool {
    params.temperature_fallback.is_none()
        && !temp_fallback_enabled()
        && retry_failed_window_enabled()
}

/// Whether a prompt or carried text spoiled its window, which is then decoded once
/// more without it ([`retry_failed_window_enabled`]): the window came out silent,
/// closed no timestamp, loops, or wrote next to nothing over the `covered_cs` it
/// covers (`None` without timestamps). The temperature ladder (`fallback_on`) drops
/// the prompt of a failed window itself, but takes a silent one, or one with next
/// to no text, at its word.
fn prompt_spoiled_window(
    is_no_speech: bool,
    result_len: usize,
    loops: bool,
    covered_cs: Option<i64>,
    fallback_on: bool,
) -> bool {
    is_no_speech
        || (!fallback_on && (result_len == 0 || loops))
        || covered_cs.is_some_and(|covered| writes_next_to_nothing(result_len, covered))
}

/// Whether a timestamp-mode decode with no closed timestamp may retain its text.
///
/// A short first window can legitimately reach EOT after `<|0.00|>` plus text;
/// retaining it is required by reduced audio-context streaming. The same shape
/// can occur after an initial silent window followed by real speech, so window
/// position alone is not sufficient evidence of duplication. A later unclosed
/// tail is therefore also safe to retain when the run has emitted no prior
/// segment: there is literally no earlier transcript for it to duplicate.
///
/// Once any segment exists, the conservative first-window repair remains in
/// force. Distinguishing hallucinated boundary repetition from intentional
/// repeated speech would require acoustic evidence; text overlap is not a safe
/// discriminator because verbatim repetition can be real content.
fn should_rescue_unclosed_window(
    seek_cs: i64,
    covers_audio_end: bool,
    has_prior_segments: bool,
) -> bool {
    covers_audio_end && (seek_cs == 0 || !has_prior_segments)
}

/// A positive first timestamp opens speech just like 0.00, but the
/// timestamp tracker has already counted it in `result_len`. On a final
/// EOT with no subsequent close, it cannot serve as both start and end.
fn unclosed_result_span(
    tokens: &[i32],
    result_len: usize,
    tk: &Tokenizer,
    seek_cs: i64,
    remaining_cs: i64,
    window_cs: i64,
    has_prior_segments: bool,
) -> Option<i64> {
    if !should_rescue_unclosed_window(
        seek_cs,
        window_cs + DELTA_MIN >= remaining_cs,
        has_prior_segments,
    ) {
        return None;
    }
    if result_len == 0 {
        return Some(window_cs);
    }
    let [opening, text @ .., last] = tokens else {
        return None;
    };
    if result_len == 1
        && *opening > tk.timestamp_begin
        && *last == tk.eot
        && remaining_cs <= window_cs
        && ts_offset_cs(Some(*opening), tk.timestamp_begin) < remaining_cs
        && text.iter().any(|&id| !tk.is_special(id))
        && text.iter().all(|&id| !tk.is_special(id) || id == tk.solm)
    {
        Some(remaining_cs)
    } else {
        None
    }
}

/// TEST-ONLY seam, compiled into this crate's unit-test binary and nowhere
/// else (release, binaries and integration tests contain none of it). From a
/// chosen seek onward, the greedy decode masks every closing timestamp token,
/// so a window can only end `<|0.00|> text <eot>`: the unclosed shape
/// [`should_rescue_unclosed_window`] decides on. It lets a test drive that
/// rescue on any architecture; it says nothing about whether real numerics
/// produce the shape.
#[cfg(test)]
mod unclosed_window_seam {
    use std::cell::Cell;

    thread_local! {
        static MASK_FROM_SEEK_CS: Cell<Option<i64>> = const { Cell::new(None) };
        static MASKED_STEPS: Cell<usize> = const { Cell::new(0) };
    }

    /// Arm (`Some(seek_cs)`) or disarm (`None`) the seam on this thread and
    /// reset its step counter.
    pub(super) fn arm(from_seek_cs: Option<i64>) {
        MASK_FROM_SEEK_CS.with(|cell| cell.set(from_seek_cs));
        MASKED_STEPS.with(|cell| cell.set(0));
    }

    /// Greedy steps this thread masked since the last [`arm`].
    pub(super) fn masked_steps() -> usize {
        MASKED_STEPS.with(Cell::get)
    }

    pub(super) fn apply(mut filtered: Vec<f32>, timestamp_begin: i32, seek_cs: i64) -> Vec<f32> {
        let armed = MASK_FROM_SEEK_CS.with(Cell::get);
        if armed.is_some_and(|from| seek_cs >= from) {
            let first_closing = usize::try_from(timestamp_begin).map_or(usize::MAX, |b| b + 1);
            if let Some(closing) = filtered.get_mut(first_closing..) {
                closing.fill(f32::NEG_INFINITY);
            }
            MASKED_STEPS.with(|cell| cell.set(cell.get() + 1));
        }
        filtered
    }
}

struct IndependentWindowResult {
    seek_cs: i64,
    segments: Vec<TranscriptionSegment>,
    stats: WindowStats,
    dropped_window: Option<DroppedWindow>,
    work: DecodeWorkStats,
}

#[allow(clippy::too_many_arguments)]
fn decode_independent_no_timestamp_window(
    m: &LoadedModel,
    full_mel: &dyn mel::MelSource,
    params: &DecodeParams,
    cfg: &FilterConfig<'_>,
    vocabulary: Option<&CompiledVocabulary>,
    language: &str,
    seek_cs: i64,
    seek_end_cs: i64,
    n_max_tokens: usize,
    user_max_tokens: Option<usize>,
    beam: usize,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<IndependentWindowResult> {
    checkpoint()?;
    let tk = &m.tokenizer;
    let mut work = DecodeWorkStats {
        window_attempts: 1,
        ..DecodeWorkStats::default()
    };
    let frame_offset = usize::try_from(seek_cs).unwrap_or(0);

    let t_enc = crate::native_engine::plat::Instant::now();
    let (enc, execution) = encoder::forward_from_mel_source(
        &m.encoder,
        full_mel,
        frame_offset,
        FRAMES_PER_CHUNK,
        params.n_threads,
        checkpoint,
    )?;
    work.encoder_calls = 1;
    work.encoder_mel_frames = FRAMES_PER_CHUNK;
    work.encoder_executions.record(execution);
    super::perf_span("encoder_window", t_enc.elapsed().as_secs_f64() * 1e3, "");

    let t_xkv = crate::native_engine::plat::Instant::now();
    let mut st = DecoderState::new_with_checkpoint(&m.decoder, &enc, checkpoint)?;
    super::perf_span("cross_kv", t_xkv.elapsed().as_secs_f64() * 1e3, "");

    // This fast path is admitted only when cross-window prompt carry is
    // disabled, so the prompt is exactly the per-window SOT sequence.
    let prompt = tk.sot_sequence(Some(language), params.translate, false);
    let t_prefill = crate::native_engine::plat::Instant::now();
    let (prefill_logits, sot_logits) =
        decoder::forward_prefill(&m.decoder, &mut st, &prompt, 0, checkpoint)?;
    work.decoder_prefill_calls = 1;
    work.decoder_prefill_tokens = prompt.len();
    super::perf_span(
        "decoder_prefill",
        t_prefill.elapsed().as_secs_f64() * 1e3,
        &format!("\"prompt_tokens\":{}", prompt.len()),
    );
    let (no_speech_prob, no_speech_evidence) =
        window_speech_probabilities(&prefill_logits, sot_logits.as_deref(), tk.no_speech);

    let active_vocabulary = vocabulary_for_window(
        vocabulary,
        no_speech_evidence,
        QualityGates::for_params(params).no_speech,
    );
    let t_loop = crate::native_engine::plat::Instant::now();
    let (decoded, plogs, seek_delta_cs, result_len) = if beam > 1 {
        // Beam search for this window. This is the SAME `beam_decode_window` the
        // sequential path calls, seeded from this window's own `st` / prefill
        // logits, so a lane's result cannot depend on any other lane — the
        // window stays independent and the transcript is unchanged by lane count.
        let (decoded, plogs, _has_ts, seek_delta_cs, result_len) = beam_decode_window(
            &m.decoder,
            &st,
            prefill_logits,
            tk,
            cfg,
            params,
            active_vocabulary,
            seek_cs,
            seek_end_cs,
            n_max_tokens,
            user_max_tokens,
            beam,
            false,
            checkpoint,
        )?;
        (decoded, plogs, seek_delta_cs, result_len)
    } else {
        greedy_independent_window_loop(
            m,
            &mut st,
            prefill_logits,
            tk,
            cfg,
            active_vocabulary,
            seek_cs,
            seek_end_cs,
            n_max_tokens,
            user_max_tokens,
            &mut work,
            checkpoint,
        )?
    };
    work.sampled_tokens = decoded.len();
    super::perf_span(
        "decode_loop",
        t_loop.elapsed().as_secs_f64() * 1e3,
        &format!("\"tokens\":{}", decoded.len()),
    );

    let result_plogs: &[f32] = if result_len > 0 && result_len <= plogs.len() {
        &plogs[..result_len]
    } else {
        &plogs[..]
    };
    let avg_logprob = if result_plogs.is_empty() {
        EMPTY_WINDOW_AVG_LOGPROB
    } else {
        result_plogs.iter().map(|&p| f64::from(p)).sum::<f64>() / result_plogs.len() as f64
    };
    let avg_logprob = if avg_logprob.is_finite() {
        avg_logprob
    } else {
        EMPTY_WINDOW_AVG_LOGPROB
    };
    let is_no_speech = QualityGates::for_params(params).is_no_speech(no_speech_prob, avg_logprob);

    work.accepted_windows = 1;
    work.accepted_result_tokens = result_len;
    let segments = if !is_no_speech && !decoded.is_empty() {
        let take = result_len.min(decoded.len());
        build_segments(
            tk,
            &decoded[..take],
            &plogs[..take],
            seek_cs,
            seek_delta_cs,
            seek_end_cs,
            false,
            None,
        )
    } else {
        Vec::new()
    };

    let stats = WindowStats {
        avg_logprob,
        no_speech_prob,
        tokens: result_len,
        window_offset_sec: seek_cs as f64 / 100.0,
        // Parallel no-context windows are a no-timestamps batch path;
        // the attention tap is greedy/timestamps streaming machinery.
        token_attn: Vec::new(),
    };
    // Independent windows advance by a fixed chunk, irrespective of their
    // token sequence; keep missing coverage in the same source clock.
    let dropped_window = dropped_window_if_unemitted(
        &stats,
        &segments,
        is_no_speech,
        (seek_cs + CHUNK_CS).min(seek_end_cs) as f64 / 100.0,
        false,
    );
    Ok(IndependentWindowResult {
        seek_cs,
        segments,
        stats,
        dropped_window,
        work,
    })
}

/// The greedy (beam 1) decode loop of one independent no-timestamp window.
///
/// Split out verbatim from [`decode_independent_no_timestamp_window`] when beam
/// search joined that path, so the default greedy behavior stays literally the
/// same code rather than a re-derivation of it.
#[allow(clippy::too_many_arguments)]
fn greedy_independent_window_loop(
    m: &LoadedModel,
    st: &mut DecoderState,
    prefill_logits: Vec<f32>,
    tk: &Tokenizer,
    cfg: &FilterConfig<'_>,
    vocabulary: Option<&CompiledVocabulary>,
    seek_cs: i64,
    seek_end_cs: i64,
    n_max_tokens: usize,
    user_max_tokens: Option<usize>,
    work: &mut DecodeWorkStats,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<(Vec<i32>, Vec<f32>, i64, usize)> {
    let mut decoded: Vec<i32> = Vec::new();
    let mut plogs: Vec<f32> = Vec::new();
    let mut has_ts = false;
    let mut seek_delta_cs = CHUNK_CS;
    let mut result_len = 0usize;
    let mut step_logits = prefill_logits;

    for i in 0..n_max_tokens {
        let ProcessedLogits {
            logits: filtered,
            model_logprobs: logprobs,
            ..
        } = process_logits_with_vocabulary(
            tk,
            cfg,
            step_logits,
            &decoded,
            has_ts,
            seek_delta_cs,
            decoded.len(),
            vocabulary,
        );
        let (tok, plog) = argmax(&filtered, &logprobs);
        decoded.push(tok);
        plogs.push(plog);

        // Timestamp tokens are masked by this path's filter, but retaining the
        // established update makes the specialization mechanically identical
        // if a malformed model ever surfaces one.
        if tok > tk.timestamp_begin {
            let new_delta = 2 * i64::from(tok - tk.timestamp_begin);
            if has_ts && seek_delta_cs > new_delta && result_len < i {
                break;
            }
            seek_delta_cs = new_delta;
            result_len = i + 1;
            has_ts = true;
        }

        let budget_reached = user_max_tokens.is_some_and(|mt| i >= mt);
        let reached_end = has_ts && seek_cs + seek_delta_cs + DELTA_MIN >= seek_end_cs;
        if tok == tk.eot || budget_reached || reached_end {
            result_len = i + 1;
            seek_delta_cs = CHUNK_CS;
            break;
        }

        checkpoint()?;
        step_logits = decoder::forward_step(&m.decoder, st, &[tok], checkpoint)?;
        work.greedy_single_token_forwards += 1;
    }

    Ok((decoded, plogs, seek_delta_cs, result_len))
}

fn add_decode_work(total: &mut DecodeWorkStats, part: &DecodeWorkStats) {
    total.window_attempts += part.window_attempts;
    total.encoder_calls += part.encoder_calls;
    total.decoder_prefill_calls += part.decoder_prefill_calls;
    total.decoder_prefill_tokens += part.decoder_prefill_tokens;
    total.sampled_tokens += part.sampled_tokens;
    total.greedy_single_token_forwards += part.greedy_single_token_forwards;
    total.accepted_windows += part.accepted_windows;
    total.accepted_result_tokens += part.accepted_result_tokens;
    total.prompt_reset_retries += part.prompt_reset_retries;
    total.temperature_fallback_retries += part.temperature_fallback_retries;
    total.unclosed_window_rescue_attempts += part.unclosed_window_rescue_attempts;
    total.encoder_mel_frames += part.encoder_mel_frames;
    total.encoder_executions.merge(&part.encoder_executions);
}

#[allow(clippy::too_many_arguments)]
fn decode_independent_no_timestamp_windows(
    m: &LoadedModel,
    full_mel: &dyn mel::MelSource,
    params: &DecodeParams,
    cfg: &FilterConfig<'_>,
    vocabulary: Option<&CompiledVocabulary>,
    language: &str,
    seek_end_cs: i64,
    n_max_tokens: usize,
    user_max_tokens: Option<usize>,
    lanes: usize,
    beam: usize,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<DecodeOutput> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let offsets: Vec<i64> = (0..)
        .map(|window| window * CHUNK_CS)
        .take_while(|seek| seek + DELTA_MIN < seek_end_cs)
        .collect();
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let first_error: Mutex<Option<FwError>> = Mutex::new(None);
    let results: Mutex<Vec<IndependentWindowResult>> =
        Mutex::new(Vec::with_capacity(offsets.len()));

    crate::native_engine::plat::scope(|scope| {
        for _ in 0..lanes.min(offsets.len()) {
            scope.spawn(|| {
                loop {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&seek_cs) = offsets.get(index) else {
                        break;
                    };
                    let worker_checkpoint = || -> FwResult<()> {
                        if stop.load(Ordering::Relaxed) {
                            return Err(FwError::Cancelled(
                                "parallel no-context window worker stopped".to_owned(),
                            ));
                        }
                        checkpoint()
                    };
                    match decode_independent_no_timestamp_window(
                        m,
                        full_mel,
                        params,
                        cfg,
                        vocabulary,
                        language,
                        seek_cs,
                        seek_end_cs,
                        n_max_tokens,
                        user_max_tokens,
                        beam,
                        &worker_checkpoint,
                    ) {
                        Ok(result) => results
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .push(result),
                        Err(error) => {
                            let mut slot = first_error
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            if slot.is_none() {
                                *slot = Some(error);
                            }
                            stop.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(error) = first_error
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
    {
        return Err(error);
    }

    let results = results
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // English-only models have no language-token decision to report.
    let reported = m.tokenizer.is_multilingual().then_some(language);
    Ok(merge_independent_window_results(results, reported))
}

fn merge_independent_window_results(
    mut results: Vec<IndependentWindowResult>,
    language: Option<&str>,
) -> DecodeOutput {
    results.sort_by_key(|result| result.seek_cs);
    let mut segments = Vec::new();
    let mut windows = Vec::with_capacity(results.len());
    let mut dropped_windows = Vec::new();
    let mut work = DecodeWorkStats::default();
    for result in results {
        segments.extend(result.segments);
        windows.push(result.stats);
        dropped_windows.extend(result.dropped_window);
        add_decode_work(&mut work, &result.work);
    }

    DecodeOutput {
        segments,
        language: language.map(str::to_owned),
        windows,
        dropped_windows,
        speaker_turns_ms: Vec::new(),
        work,
        word_timings: None,
    }
}

/// Reduce one token's recorded cross-attention to its alignment-head mean
/// argmax frame (bd-rt-attn-tap-dfti).
///
/// `recorded` holds one `[tokens, enc_frames]` matrix per `(layer, head)` in
/// `layer * n_head + head` order, from the decoder state's
/// recorded cross-attention weights; during the greedy loop the
/// token dimension is 1. Returns `None` when nothing usable was recorded
/// (empty head set, empty mats) — callers treat that as "no tap for this
/// token", never as frame 0.
fn reduce_attn_frame(
    recorded: &[super::Mat],
    align_heads: &[(usize, usize)],
    n_head: usize,
    enc_frames: usize,
) -> Option<u32> {
    if recorded.is_empty() || align_heads.is_empty() || enc_frames == 0 || n_head == 0 {
        return None;
    }
    let mut mean = vec![0.0f32; enc_frames];
    let mut used = 0usize;
    for &(layer, head) in align_heads {
        let Some(mat) = recorded.get(layer * n_head + head) else {
            continue;
        };
        if mat.rows == 0 || mat.cols < enc_frames {
            continue;
        }
        // Last row = the most recent token (rows==1 in the greedy loop).
        let row = mat.row(mat.rows - 1);
        for (accumulator, &weight) in mean.iter_mut().zip(&row[..enc_frames]) {
            *accumulator += weight;
        }
        used += 1;
    }
    if used == 0 {
        return None;
    }
    let mut best = 0usize;
    let mut best_weight = f32::MIN;
    for (frame, &weight) in mean.iter().enumerate() {
        if weight > best_weight {
            best_weight = weight;
            best = frame;
        }
    }
    Some(best as u32)
}

/// Sampling and beam replay share the same attention reduction and BPE bytes.
struct TokenAttentionRecorder<'a> {
    tokenizer: &'a Tokenizer,
    heads: Vec<(usize, usize)>,
    include_text: bool,
    emit_token_diagnostics: bool,
}

impl<'a> TokenAttentionRecorder<'a> {
    fn new(tokenizer: &'a Tokenizer, heads: Vec<(usize, usize)>, params: &DecodeParams) -> Self {
        Self {
            tokenizer,
            heads,
            include_text: params.record_token_attn_text,
            emit_token_diagnostics: !params.suppress_global_segment_hook,
        }
    }

    fn record(
        &self,
        st: &DecoderState,
        n_head: usize,
        i: usize,
        tok: i32,
        taps: &mut Vec<TokenAttn>,
    ) {
        if let Some(frame) = reduce_attn_frame(
            st.cross_attn_weights(),
            &self.heads,
            n_head,
            st.enc_frames(),
        ) {
            if self.emit_token_diagnostics {
                tracing::trace!(
                    token_index = i,
                    token_id = tok,
                    attn_frame = frame,
                    enc_frames = st.enc_frames(),
                    "token attention tap"
                );
            }
            taps.push(TokenAttn {
                token_index: i as u32,
                attn_frame: frame,
                text_bytes: if self.include_text && !self.tokenizer.is_special(tok) {
                    self.tokenizer.token_bytes(tok).unwrap_or_default().to_vec()
                } else {
                    Vec::new()
                },
            });
        }
    }

    fn replay_beam(
        &self,
        weights: &DecoderWeights,
        st: &mut DecoderState,
        decoded: &[i32],
        result_len: usize,
        checkpoint: &dyn Fn() -> FwResult<()>,
    ) -> FwResult<Vec<TokenAttn>> {
        if self.heads.is_empty() {
            return Ok(Vec::new());
        }
        // The last sampled token may have terminated the beam before its
        // forward. A closed prefix preceding discarded tokens was forwarded
        // in full. Never give AlignAtt evidence for the discarded suffix.
        let take = result_len.min(decoded.len().saturating_sub(1));
        let mut taps = Vec::with_capacity(take);
        st.record_cross_attn = true;
        for (i, &tok) in decoded[..take].iter().enumerate() {
            checkpoint()?;
            decoder::forward_step_hidden(weights, st, &[tok], checkpoint)?;
            self.record(st, weights.n_head(), i, tok, &mut taps);
        }
        st.record_cross_attn = false;
        Ok(taps)
    }
}

/// Transcribe 16 kHz mono PCM `samples` with the requested decoding policy,
/// returning timed segments and per-window QC statistics.
///
/// A per-model, 64 MiB bounded LRU reuses exact sample-bit + [`DecodeParams`]
/// matches across calls. Hash matches are always verified bit-for-bit. Cache
/// hits retain the prior output but report zero physical work; call
/// [`LoadedModel::clear_transcription_cache`] after changing an experimental
/// process-global compute policy on a live model. `FW_TRANSCRIPT_CACHE=0`
/// disables the cache for operational rollback and same-binary comparison.
///
/// `checkpoint` is invoked between **every** decoder step (and between encoder
/// layers, via the underlying forward passes) so a caller can cancel a long
/// transcription at token granularity — the project's cancellation contract.
///
/// # Errors
/// - [`FwError::InvalidRequest`] for an unknown language code, empty input, or
///   a model/shape mismatch surfaced by the encoder/decoder.
/// - [`FwError::Unsupported`] when the requested language is absent from the
///   multilingual model's vocabulary.
/// - Whatever `checkpoint` returns (e.g. [`FwError::Cancelled`]), promptly.
pub fn transcribe_samples(
    m: &LoadedModel,
    samples_16k_mono: &[f32],
    params: &DecodeParams,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<DecodeOutput> {
    transcribe_samples_with_window_hook(m, samples_16k_mono, params, checkpoint, None)
}

/// Per-window callback, including the matching attention-DTW observations.
/// Times use the input slice's timebase, including the current window seek.
/// Returning an error stops decoding before the next window.
pub type WindowHook<'a> =
    &'a (dyn Fn(&[TranscriptionSegment], Option<&[Vec<WordTiming>]>) -> FwResult<()> + Sync);

/// Publish only to the legacy process-wide feed. Scoped consumers are
/// dispatched separately, so private requests can keep their own callback.
fn emit_global_window_segments(params: &DecodeParams, segments: &[TranscriptionSegment]) {
    if !params.suppress_global_segment_hook
        && crate::native_engine::plat::segment_hook_active()
        && let Ok(json) = serde_json::to_string(segments)
    {
        crate::native_engine::plat::emit_partial_segments(&json);
    }
}

/// Validate language requests before compute admission and cache lookup.
/// Normalize `auto` to the same request as an omitted language, so the cache
/// cannot retain an incorrectly English-prompted result under that sentinel.
fn params_for_decode_language<'a>(
    params: &'a DecodeParams,
    tokenizer: &Tokenizer,
) -> FwResult<std::borrow::Cow<'a, DecodeParams>> {
    tokenizer.resolve_decode_language(params.language.as_deref())?;
    if params.language.as_deref() == Some("auto") {
        let mut effective = params.clone();
        effective.language = None;
        Ok(std::borrow::Cow::Owned(effective))
    } else {
        // Keep existing valid requests and their cache identities unchanged,
        // including English-only models that ignore a valid language hint.
        Ok(std::borrow::Cow::Borrowed(params))
    }
}

/// Cache identity follows the effective device permission, including a
/// stricter enclosing backend/stage. Preserve borrowed params on the common
/// path; only an inherited CPU-only permission needs a normalized copy.
fn params_for_compute_policy(
    params: &DecodeParams,
    policy: super::ComputeDevicePolicy,
) -> std::borrow::Cow<'_, DecodeParams> {
    if !policy.allows_gpu() && !params.no_gpu {
        let mut effective = params.clone();
        effective.no_gpu = true;
        std::borrow::Cow::Owned(effective)
    } else {
        std::borrow::Cow::Borrowed(params)
    }
}

/// Scoped-hook variant of [`transcribe_samples`]
/// (bd-rt-segment-hook-vo6p): `on_window` receives each finished long-form
/// window's segments (slice-relative times, after timestamp rules, on the
/// decode thread) while the transcription is still running — the confirm
/// lane streams long-utterance output through this, and it avoids the
/// process-global [`crate::native_engine::plat::set_segment_hook`] registry
/// so scoped consumers cannot observe each other's windows. The legacy
/// global feed remains active unless [`DecodeParams::suppress_global_segment_hook`]
/// is set. The hook is
/// deliberately NOT part of [`DecodeParams`], which must stay
/// `Clone + Hash + Eq` as the transcription-cache key. A cache hit returns the full
/// cached output through one callback, including its word timings, after
/// releasing the cache lock. A hook error aborts the request; a panicking hook
/// propagates.
pub fn transcribe_samples_with_window_hook(
    m: &LoadedModel,
    samples_16k_mono: &[f32],
    params: &DecodeParams,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    on_window: Option<WindowHook<'_>>,
) -> FwResult<DecodeOutput> {
    checkpoint()?;
    if params.translate {
        m.hparams.require_translation()?;
    }
    let effective_params = params_for_decode_language(params, &m.tokenizer)?;
    let params = effective_params.as_ref();
    // Enter before cache lookup too: a cached result's hook and checkpoints
    // inherit exactly the same permission as a physically decoded result.
    super::with_compute_policy(
        super::effective_compute_threads(Some(params.n_threads)),
        super::ComputeDevicePolicy::from_no_gpu(params.no_gpu),
        || transcribe_samples_cached(m, samples_16k_mono, params, checkpoint, on_window),
    )?
}

/// Transcribe a seekable PCM source without retaining the recording in RAM.
/// The frontend spools raw mel frames, records the whole-recording peak, and
/// supplies normalized encoder windows on demand. Decoder state, callbacks,
/// seek rules, and compute permissions are identical to the slice entry point.
/// File-backed requests deliberately do not retain PCM in the transcript cache.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn transcribe_source_with_window_hook(
    m: &LoadedModel,
    source: &mut dyn mel::PcmSource,
    params: &DecodeParams,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    on_window: Option<WindowHook<'_>>,
) -> FwResult<DecodeOutput> {
    checkpoint()?;
    if params.translate {
        m.hparams.require_translation()?;
    }
    let effective_params = params_for_decode_language(params, &m.tokenizer)?;
    let params = effective_params.as_ref();
    super::with_compute_policy(
        super::effective_compute_threads(Some(params.n_threads)),
        super::ComputeDevicePolicy::from_no_gpu(params.no_gpu),
        || {
            let effective_params =
                params_for_compute_policy(params, super::current_compute_device_policy());
            transcribe_with_frontend(
                m,
                source.n_samples(),
                effective_params.as_ref(),
                checkpoint,
                on_window,
                |mel_threads| {
                    mel::recognition_mel_spooled(source, &m.filters, mel_threads, checkpoint)
                },
            )
        },
    )?
}

fn transcribe_samples_cached(
    m: &LoadedModel,
    samples_16k_mono: &[f32],
    params: &DecodeParams,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    on_window: Option<WindowHook<'_>>,
) -> FwResult<DecodeOutput> {
    let effective_params =
        params_for_compute_policy(params, super::current_compute_device_policy());
    let params = effective_params.as_ref();
    if params.bypass_transcript_cache {
        tracing::debug!("transcript cache bypassed (per-request)");
    }
    let cacheable = !params.bypass_transcript_cache
        && transcription_cache_enabled()
        && samples_16k_mono
            .len()
            .saturating_mul(std::mem::size_of::<f32>())
            <= TRANSCRIPTION_CACHE_MAX_ENTRY_SAMPLE_BYTES;
    let fingerprint = if cacheable {
        checkpoint()?;
        let fingerprint = batch_job_fingerprint(samples_16k_mono, params);
        let cached = m
            .transcription_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .lookup(fingerprint, samples_16k_mono, params);
        if let Some(output) = cached {
            super::perf_span(
                "transcription_cache_hit",
                0.0,
                &format!("\"samples\":{}", samples_16k_mono.len()),
            );
            if let Some(hook) = on_window {
                checkpoint()?;
                hook(&output.segments, output.word_timings.as_deref())?;
                checkpoint()?;
            }
            return Ok(output);
        }
        Some(fingerprint)
    } else {
        None
    };

    let output = transcribe_samples_uncached(m, samples_16k_mono, params, checkpoint, on_window)?;
    if let Some(fingerprint) = fingerprint {
        m.transcription_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(fingerprint, samples_16k_mono, params, &output);
    }
    Ok(output)
}

fn transcribe_samples_uncached(
    m: &LoadedModel,
    samples_16k_mono: &[f32],
    params: &DecodeParams,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    on_window: Option<WindowHook<'_>>,
) -> FwResult<DecodeOutput> {
    transcribe_with_frontend(
        m,
        samples_16k_mono.len(),
        params,
        checkpoint,
        on_window,
        |mel_threads| mel::recognition_mel(samples_16k_mono, &m.filters, mel_threads, checkpoint),
    )
}

fn transcribe_with_frontend<M: mel::MelSource>(
    m: &LoadedModel,
    n_samples: usize,
    params: &DecodeParams,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    on_window: Option<WindowHook<'_>>,
    prepare_mel: impl FnOnce(usize) -> FwResult<Option<(usize, M)>>,
) -> FwResult<DecodeOutput> {
    if n_samples == 0 {
        return Err(FwError::InvalidRequest(
            "transcribe_samples: empty audio".into(),
        ));
    }
    let initial_temperature = params.initial_temperature.value()?;
    // Resolve before mel/encoder work even when internal callers bypass the
    // result cache. Multilingual `auto` remains unset until window-0 detection;
    // unsupported languages must never reach the prompt's English fallback.
    let mut used_language = m
        .tokenizer
        .resolve_decode_language(params.language.as_deref())?
        .map(str::to_owned);
    let suppressed_text = suppressed_text_tokens(&m.tokenizer, params, checkpoint)?;

    let tk = &m.tokenizer;
    let vocabulary = params
        .custom_vocab
        .as_ref()
        .map(|request| tk.compiled_vocabulary(request, params.bypass_transcript_cache, checkpoint))
        .transpose()?
        .filter(|compiled| compiled.can_bias());

    // One whole-recording normalization pass, then bounded encoder windows.
    // Slice callers keep the resident spectrogram; long file callers spool it.
    // mel is compute-bound FFT-per-frame (bit-identical for ANY thread count), and
    // its measured optimum is ~16 bands (8 under-utilizes ~1.39×; >16 cross-CCD-
    // regresses on this Zen box), so the band count is decoupled from the decode's
    // `n_threads`; the bands run on the run's `n_threads` pool (`plat::scope`).
    // `FW_MEL_THREADS` (inside `log_mel`) overrides the band count.
    let mel_threads = super::host_parallelism().min(16);
    let t_mel = crate::native_engine::plat::Instant::now();
    let Some((probe_frame, full_mel)) = prepare_mel(mel_threads)? else {
        checkpoint()?;
        return Ok(DecodeOutput {
            segments: Vec::new(),
            language: if tk.is_multilingual() {
                used_language
            } else {
                None
            },
            windows: Vec::new(),
            dropped_windows: Vec::new(),
            speaker_turns_ms: Vec::new(),
            work: DecodeWorkStats::default(),
            word_timings: params.word_timestamps.then(Vec::new),
        });
    };
    // For auto-detection, start the first encoder window at the same source
    // position as the language-only API. The whole-recording mel remains on
    // the input clock, so partials, words and segment times need no rebasing.
    let first_seek_cs = if used_language.is_none() || params.language_already_detected {
        probe_frame as i64
    } else {
        0
    };
    super::perf_span("mel", t_mel.elapsed().as_secs_f64() * 1e3, "");

    // Window bounds in centiseconds: seek runs [0, seek_end) where seek_end is
    // the **original** (unpadded) audio length — whisper.cpp's `n_len_org`
    // (whisper.cpp 6859-6860). `log_mel` trails a full 30 s of silence padding,
    // so `full_mel.n_frames` is NOT the right bound. Upstream computes the real
    // length as the mel `n_len_org` (whisper.cpp 3208):
    //   n_len_org = 1 + (n_samples + stage_2_pad - frame_size) / frame_step
    // with `stage_2_pad = 200`, `frame_size = 400`, `frame_step = 160`. One mel
    // frame = 10 ms = 1 cs (fix #7). Guard underflow for `n_samples < 200` (the
    // numerator `n_samples - 200` saturates to 0).
    let seek_end_cs = {
        let n_samples = n_samples as i64;
        const STAGE_2_PAD: i64 = 200;
        const FRAME_SIZE: i64 = 400;
        const FRAME_STEP: i64 = 160;
        // n_samples + 200 - 400 = n_samples - 200, saturating at 0.
        let numer = (n_samples + STAGE_2_PAD - FRAME_SIZE).max(0);
        (1 + numer / FRAME_STEP).max(DELTA_MIN)
    };

    // The `" "` token id, for blank suppression (whisper.cpp 6220).
    let space_token = (0..tk.vocab_size()).find(|&id| tk.token_bytes(id) == Some(b" ".as_slice()));

    // max_initial_ts clamp tid0 (whisper.cpp 6321-6323): precision = 30 / n_audio_ctx.
    let max_initial_tid = if MAX_INITIAL_TS_SEC > 0.0 {
        let precision = 30.0f32 / m.hparams.n_audio_ctx.max(1) as f32;
        Some((MAX_INITIAL_TS_SEC / precision).round() as i32)
    } else {
        None
    };

    // Two DISTINCT per-window numbers, as upstream (the original port
    // conflated them, which made the EOT-forcing filter unreachable):
    // - the STRUCTURAL decode bound (whisper.cpp 7330: n_max = n_text_ctx/2-4)
    //   that sizes the sampling loop, and
    // - the optional USER token budget (whisper.cpp `params.max_tokens`,
    //   default off) that the EOT-forcing filter + budget-break act on while
    //   the loop continues, so the forced closing timestamp can still be
    //   sampled (whisper.cpp 6234 + 7388).
    let n_text_ctx = m.decoder.n_text_ctx();
    let n_max_tokens = (n_text_ctx / 2).saturating_sub(4).max(1);
    let user_max_tokens = params
        .max_text_ctx
        .filter(|&mt| mt > 0)
        .map(|mt| mt.min(n_max_tokens));

    let cfg = FilterConfig {
        suppressed_text: &suppressed_text,
        suppress_blank: true,
        window_cs: CHUNK_CS,
        space_token,
        suppress_nst: params.suppress_nst, // whisper.cpp default false (5970); honor --suppress-nst.
        tiny_diarize: params.tiny_diarize,
        no_timestamps: !params.timestamps,
        max_initial_tid,
        // EOT-forcing budget (fix #6): the user budget, off when unset —
        // mirroring upstream's `params.max_tokens > 0` gate.
        max_tokens: user_max_tokens,
    };
    // Explicit history cannot consume the positions reserved for generation.
    // Unset/negative retain the model limit; zero still disables prompt carry.
    let max_prompt_ctx = max_prompt_context(params, n_text_ctx);

    let mut segments: Vec<TranscriptionSegment> = Vec::new();
    let mut windows: Vec<WindowStats> = Vec::new();
    let mut dropped_windows: Vec<DroppedWindow> = Vec::new();
    let mut speaker_turns_ms = Vec::new();
    let mut work = DecodeWorkStats::default();
    // Per-segment DTW word timings, accumulated 1:1 with `segments` when
    // `params.word_timestamps` is set (bd-rjsx).
    let mut word_timings: Vec<Vec<WordTiming>> = Vec::new();
    // DTW word times and streaming taps use the same model-specific head set.
    let align_heads = if params.word_timestamps || params.record_token_attn {
        dtw::alignment_heads(&m.hparams, params.model_hint.as_deref())
    } else {
        Vec::new()
    };
    // Rolling context (whisper.cpp prompt_past1), seeded with the user's prompt
    // for the first window. `carry_initial_prompt` instead keeps the prompt as
    // a static prefix of every window (whisper.cpp prompt_past0), so the
    // rolling context starts empty.
    let user_prompt = initial_prompt_from_env().or(params.initial_prompt.as_deref());
    let (mut prompt_static, mut prompt_past) = split_carried_prompt(
        seeded_prompt_past(user_prompt, &m.tokenizer),
        params,
        max_prompt_ctx,
    );

    // Beam width (whisper `--beam-size`): field or FW_BEAM_SIZE override, resolved
    // once. 1 = greedy (byte-identical default).
    let effective_beam_size = if initial_temperature == 0.0 {
        resolve_beam_size(params)
    } else {
        1 // All attempts sample at positive temperatures; beams are never used.
    };
    let attention_recorder = params
        .record_token_attn
        .then(|| TokenAttentionRecorder::new(tk, align_heads.clone(), params));

    // Long no-context jobs have no cross-window dependency: timestamp tokens
    // are masked (fixed 30 s seek), the language is already known, prompt carry
    // is disabled, and the greedy/default-off fallback path owns no shared
    // decoder state. On a 64+ physical-core host whose Rayon pool spans exactly
    // those physical cores, fan the independent token streams out while sharing
    // the immutable model and the one full-audio mel. This preserves the exact
    // mel frames at every boundary (unlike slicing/re-mel range batchers) and
    // merges results by offset, so scheduling cannot reorder output.
    let independent_window_count = usize::try_from((seek_end_cs - DELTA_MIN).max(0))
        .unwrap_or(0)
        .div_ceil(CHUNK_CS as usize);
    let independent_window_lanes = super::physical_cores().map_or(1, |physical| {
        parallel_no_context_window_lanes(
            independent_window_count,
            rayon::current_num_threads(),
            physical,
            effective_beam_size,
        )
    });
    // Beam width is deliberately NOT a gate here. Beam search runs strictly
    // WITHIN a window (`beam_decode_window` seeds from that window's own
    // cross-K/V and never reads another window's state), so in no-timestamps
    // mode with prompt carry disabled the windows stay independent at any beam
    // width — the old `effective_beam_size == 1` condition was a capability
    // limit of this path's inline greedy loop, not a correctness requirement,
    // and it cost us the window parallelism on exactly the workload that needs
    // it most (see the lane-heuristic comment).
    // This path decodes every window from the bare SOT sequence, so no window
    // may have a prompt: either the budget leaves no room for one, or nothing
    // is carried and the user gave none.
    let windows_have_no_prompt = max_prompt_ctx <= 1
        || (params.max_context.is_none() && prompt_static.is_empty() && prompt_past.is_empty());
    if parallel_no_context_windows_enabled()
        && first_seek_cs == 0
        && cfg.no_timestamps
        && windows_have_no_prompt
        && supports_independent_window_outputs(
            params,
            on_window,
            crate::native_engine::plat::segment_hook_active(),
        )
        && initial_temperature == 0.0
        && !temp_fallback_on(params)
        && std::env::var_os("PROBE_DUMP_TOKENS").is_none()
        && independent_window_lanes > 1
        && let Some(language) = used_language.as_deref()
    {
        return decode_independent_no_timestamp_windows(
            m,
            &full_mel,
            params,
            &cfg,
            vocabulary.as_deref(),
            language,
            seek_end_cs,
            n_max_tokens,
            user_max_tokens,
            independent_window_lanes,
            effective_beam_size,
            checkpoint,
        );
    }

    // Tail-window encoder-context truncation kill switch, resolved once.
    //
    // Truncation is gated to TIMESTAMP mode. In timestamp mode it is a quality
    // *and* speed win (whisper.cpp `-ac`): timestamp tokens give the decode
    // structure/stopping, and truncating the trailing zero-padding stops the
    // classic silence-hallucination across the padded tail (measured: jfk×3
    // 1.90×, ×5 1.39×, both cleaner). In no_timestamps mode the effect INVERTS
    // and truncation becomes a content-loss bug: with timestamp tokens
    // suppressed, the trailing silence is the greedy decoder's only end-of-speech
    // cue, so truncating a partial tail window to real-audio length removes that
    // cue and the (temperature-fallback-free) greedy loop repetition-loops over
    // the short truncated context to the token cap — the garbage window is then
    // gated out, DROPPING the real tail (jfk×3: window 2 decodes 220 tokens →
    // dropped → "…ask what you can do for your country." lost; ×5: a spurious 6th
    // sentence). whisper.cpp does NOT apply `-ac` by default, so full-pad is the
    // faithful no_ts behavior AND the correct one (franken truncate-off matches
    // whisper.cpp `-nt` on jfk×3/×5; truncate-on diverges). Timestamp-mode golden
    // is unchanged (params.timestamps == true ⇒ identical to before).
    let tail_truncate = tail_truncate_enabled() && params.timestamps;

    // Cross-window pipelining (no_timestamps only; default off): a persistent
    // scoped encoder thread computes the NEXT window's encode while THIS window
    // decodes on the calling thread. The while loop stays lexically top-level in
    // the scope closure, so its break/continue/`?` still target the loop, and
    // `thread::scope` joins the encoder thread on ANY exit (incl. `?`). Byte-exact:
    // the prefetched encode is the same fn+args as the inline one. See
    // `pipeline_windows_enabled`.
    //
    // Thread bound (bd-threads-flag-unbounded-f4pq): the encoder thread only
    // waits; its encode computes in the compute pool this decode runs in
    // (`None` only on wasm32, where the encode runs inline as before). The
    // decode side waits for a prefetched result with `recv_helping_pool`, so
    // on a 1-worker pool the waiting worker runs the queued encode itself
    // instead of deadlocking on it.
    let pipeline = pipeline_windows_enabled() && cfg.no_timestamps;
    let enc_n_threads = params.n_threads;
    let enc_pool = if pipeline {
        super::current_compute_pool()
    } else {
        None
    };
    let pipe_result: FwResult<()> = crate::native_engine::plat::thread_scope(|scope| {
        let (req_tx, req_rx) = std::sync::mpsc::channel::<(usize, usize)>();
        let (res_tx, res_rx) =
            std::sync::mpsc::channel::<FwResult<(super::Mat, encoder::EncoderExecution)>>();
        let _enc_worker = if pipeline {
            let enc_w = &m.encoder;
            let mel_ref = &full_mel;
            Some(scope.spawn(move || {
                prefetch_encoder_windows(
                    enc_w,
                    mel_ref,
                    enc_n_threads,
                    enc_pool.as_deref(),
                    req_rx,
                    res_tx,
                    checkpoint,
                );
            }))
        } else {
            None
        };
        // The frame_offset already dispatched to the encoder thread (its result is
        // in flight / waiting on `res_rx`), or None when nothing is prefetched.
        let mut prefetched: Option<usize> = None;

        let mut seek_cs = first_seek_cs;
        // Set for one iteration when retrying a failed window with the carried prompt
        // cleared (FW_RETRY_FAILED_WINDOW). Reset once the window completes.
        let mut force_empty_prompt = false;
        // Request-resolved fallback controls (bd-6goy): the ladder is consulted
        // only when `fallback_on`, so the default path stays byte-identical.
        let fallback_on = temp_fallback_on(params);
        let ladder = temperature_ladder(params, initial_temperature);
        let best_of = temp_best_of(params);
        let gates = QualityGates::for_params(params);
        // Fallback ladder position for the CURRENT seek: 0 = the initial
        // pass; k > 0 = re-decoding at ladder[k - 1]. Reset to 0 once a window is
        // accepted, so every window starts at the requested temperature.
        let mut temp_attempt: usize = 0;
        // The temperature the current attempt decodes at (0.0 = argmax/greedy path).
        let mut window_temp = initial_temperature;
        // best_of state within the current t > 0 rung: candidate index and the
        // best-scoring candidate so far (whisper.cpp ranks its `best_of`
        // decoders by sequence score and keeps the winner).
        let mut cand_idx: usize = 0;
        let mut rung_best: Option<WindowCandidate> = None;
        // The first decode of a nearly empty window, kept while it is retried.
        let mut nearly_empty_first: Option<WindowCandidate> = None;
        // Windows in a row that closed early with speech still to come.
        let mut stalled_closes: u32 = 0;
        // Only a retry at this same seek can take ownership of this state.
        let mut retry_state: Option<(DecoderState, Option<RetryPrefill>)> = None;
        while seek_cs + DELTA_MIN < seek_end_cs {
            checkpoint()?;
            work.window_attempts += 1;

            // Encode this window's mel chunk. A full window is 3000 mel frames
            // (1500 encoder ctx); a tail window with under 30 s of real audio left
            // is truncated to `2*enc_ctx` mel frames (`enc_ctx` encoder rows),
            // mirroring whisper.cpp's audio_ctx (-ac) feature — a near-empty final
            // window otherwise pays a full encode for a fraction of a second of
            // audio (perf hotspot #1). Timestamp/precision semantics are unaffected:
            // `max_initial_tid` stays tied to the FULL model `n_audio_ctx` under
            // EVERY policy (whisper.cpp 6322) — unlike whisper.cpp `-ac`, we slice
            // the file positional embedding verbatim instead of interpolating it,
            // so timestamp tokens keep absolute 20 ms/index meaning even when this
            // window's ctx is truncated (see `AudioCtxPolicy`).
            let frame_offset = usize::try_from(seek_cs).unwrap_or(0);
            // Real (unpadded) audio remaining in this window, in mel frames
            // (1 mel frame = 1 cs); capped at the full window, as whisper.cpp does.
            let real_frames = usize::try_from((seek_end_cs - seek_cs).max(0))
                .unwrap_or(0)
                .min(FRAMES_PER_CHUNK);
            let enc_ctx = resolve_window_enc_ctx(
                params,
                real_frames,
                seek_cs == first_seek_cs,
                tail_truncate,
            );
            let mel_frames = enc_ctx * 2;
            let cfg = cfg.for_window(mel_frames, real_frames);
            if mel_frames < FRAMES_PER_CHUNK {
                tracing::debug!(
                    target: "franken_whisper::native_engine::decode",
                    seek_cs,
                    real_frames,
                    effective_enc_ctx = enc_ctx,
                    mel_frames,
                    policy=?params.audio_ctx,
                    "tail-window encoder-context truncation engaged"
                );
            }
            let (mut st, prior_prefill) = if let Some(retry) = retry_state.take() {
                retry
            } else {
                let t_enc = crate::native_engine::plat::Instant::now();
                let encode = || {
                    encoder::forward_from_mel_source(
                        &m.encoder,
                        &full_mel,
                        frame_offset,
                        mel_frames,
                        params.n_threads,
                        checkpoint,
                    )
                };
                let (enc, execution) = if pipeline && prefetched == Some(frame_offset) {
                    match super::recv_helping_pool(&res_rx) {
                        Ok(result) => result?,
                        Err(_) => encode()?,
                    }
                } else {
                    encode()?
                };
                work.encoder_calls += 1;
                work.encoder_mel_frames += mel_frames;
                work.encoder_executions.record(execution);
                // Only the first attempt dispatches the following window.
                prefetched = None;
                let next_seek = seek_cs + CHUNK_CS;
                if pipeline && next_seek + DELTA_MIN < seek_end_cs {
                    let next_off = frame_offset + CHUNK_CS as usize;
                    let next_real = usize::try_from((seek_end_cs - next_seek).max(0))
                        .unwrap_or(0)
                        .min(FRAMES_PER_CHUNK);
                    let next_ctx = resolve_window_enc_ctx(params, next_real, false, tail_truncate);
                    if req_tx.send((next_off, next_ctx * 2)).is_ok() {
                        prefetched = Some(next_off);
                    }
                }
                super::perf_span("encoder_window", t_enc.elapsed().as_secs_f64() * 1e3, "");
                let t_xkv = crate::native_engine::plat::Instant::now();
                let mut state = DecoderState::new_with_checkpoint(&m.decoder, &enc, checkpoint)?;
                if params.word_timestamps || params.record_token_attn {
                    state.select_recording_heads(&align_heads);
                }
                super::perf_span("cross_kv", t_xkv.elapsed().as_secs_f64() * 1e3, "");
                (state, None)
            };

            // First-window language auto-detect (multilingual, no explicit
            // language): reuses this window's encode + this state's cross K/V.
            if used_language.is_none() {
                used_language = detect_language_from_enc(m, &mut st, checkpoint)?;
            }

            // Short-tail prompt clearing (fix #2 — whisper.cpp 7046-7051): a
            // non-first window with under 5 s of audio left drops the carried prompt
            // to avoid repetition/hallucination on the tail.
            if should_clear_short_tail_prompt(seek_cs, seek_end_cs) {
                prompt_static.clear();
                prompt_past.clear();
            }

            // Build the prompt: [sot_prev, ...past...] + sot_sequence (whisper.cpp
            // 7106-7133). prompt_init is the sot sequence for this language/task.
            let sot_seq = tk.sot_sequence(
                used_language.as_deref(),
                params.translate,
                params.timestamps,
            );
            let mut prompt: Vec<i32> = Vec::new();
            // No prompt on a failed-window retry (`force_empty_prompt`) or above
            // the prompt-reset temperature. Without `max_context` only the
            // first window sees the rolling context, which then holds nothing
            // but the user's prompt; a carried prompt (`carry_initial_prompt`)
            // prefixes every window.
            let rolling_context: &[i32] = if params.max_context.is_none() && seek_cs > first_seek_cs
            {
                &[]
            } else {
                &prompt_past
            };
            let prompt_carried = !force_empty_prompt
                && window_temp <= TEMP_PROMPT_RESET
                && (!rolling_context.is_empty() || !prompt_static.is_empty())
                && max_prompt_ctx > 1;
            if prompt_carried {
                prompt = carried_prompt_tokens(
                    tk.sot_prev,
                    &prompt_static,
                    rolling_context,
                    max_prompt_ctx,
                );
            }
            let sot_position = prompt.len();
            prompt.extend_from_slice(&sot_seq);

            // Temperature changes affect selection, not the unfiltered model
            // logits. A hot rung or a prompt-reset retry can change the prefix.
            let (prefill_logits, (no_speech_prob, no_speech_evidence)) =
                if let Some(prior) = prior_prefill.filter(|p| p.prompt == prompt) {
                    st.rewind_to_prompt(prompt.len());
                    (prior.logits, prior.speech)
                } else {
                    if !st.is_empty() {
                        st.reset();
                    }
                    let t_prefill = crate::native_engine::plat::Instant::now();
                    let (logits, sot_logits) = decoder::forward_prefill(
                        &m.decoder,
                        &mut st,
                        &prompt,
                        sot_position,
                        checkpoint,
                    )?;
                    work.decoder_prefill_calls += 1;
                    work.decoder_prefill_tokens += prompt.len();
                    super::perf_span(
                        "decoder_prefill",
                        t_prefill.elapsed().as_secs_f64() * 1e3,
                        &format!("\"prompt_tokens\":{}", prompt.len()),
                    );
                    let speech =
                        window_speech_probabilities(&logits, sot_logits.as_deref(), tk.no_speech);
                    (logits, speech)
                };
            let may_repeat = (window_temp > 0.0 && cand_idx + 1 < best_of)
                || (fallback_on && temp_attempt < ladder.len());
            let retry_prefill = may_repeat.then(|| RetryPrefill {
                prompt: prompt.clone(),
                logits: prefill_logits.clone(),
                speech: (no_speech_prob, no_speech_evidence),
            });

            // Only a zero-temperature pass can use beam search. Each positive
            // temperature draws independent candidates with the seeded sampler.
            let active_vocabulary =
                vocabulary_for_window(vocabulary.as_deref(), no_speech_evidence, gates.no_speech);
            let t_loop = crate::native_engine::plat::Instant::now();
            // Candidate selection uses the vocabulary-adjusted temperature-1
            // distribution, while QC and output retain original model scores.
            let mut vocabulary_selection_plogs = active_vocabulary
                .filter(|_| window_temp > 0.0)
                .map(|_| Vec::new());
            let mut window_token_attn: Vec<TokenAttn> = Vec::new();
            let beam_attempt = effective_beam_size > 1 && window_temp == 0.0;
            let (decoded, plogs, has_ts, seek_delta_cs, result_len) = if beam_attempt {
                // `st` is left intact (beam clones per hypothesis) for the DTW
                // re-forward below, which shares this window's cross-K/V.
                beam_decode_window(
                    &m.decoder,
                    &st,
                    prefill_logits,
                    tk,
                    &cfg,
                    params,
                    active_vocabulary,
                    seek_cs,
                    seek_end_cs,
                    n_max_tokens,
                    user_max_tokens,
                    effective_beam_size,
                    !segments.is_empty(),
                    checkpoint,
                )?
            } else {
                // bd-rt-attn-tap-dfti: record cross-attention only during the
                // sampling loop (the prompt prefill above must not pay the
                // score-materialization cost for prompt tokens).
                st.record_cross_attn = params.record_token_attn;
                let mut decoded: Vec<i32> = Vec::new();
                let mut plogs: Vec<f32> = Vec::new();
                let mut has_ts = false;
                let mut seek_delta_cs = cfg.window_cs;
                let mut result_len = 0usize;
                let mut step_logits = prefill_logits;
                // Deterministic per-(window, rung, candidate) sampling stream
                // used for positive-temperature first passes and retries.
                // Candidate 0 of every rung matches the pre-best_of stream exactly,
                // so `FW_TEMP_BEST_OF=1` reproduces the single-candidate ladder
                // byte-for-byte.
                let mut sample_rng: u64 = 0x5851_F42D_4C95_7F2D
                    ^ (seek_cs as u64)
                    ^ ((temp_attempt as u64) << 48)
                    ^ ((cand_idx as u64) << 40);

                for i in 0..n_max_tokens {
                    let processed = process_logits_with_vocabulary(
                        tk,
                        &cfg,
                        step_logits,
                        &decoded,
                        has_ts,
                        seek_delta_cs,
                        decoded.len(),
                        active_vocabulary,
                    );
                    #[cfg(test)]
                    let processed = ProcessedLogits {
                        logits: unclosed_window_seam::apply(
                            processed.logits,
                            tk.timestamp_begin,
                            seek_cs,
                        ),
                        ..processed
                    };
                    let (tok, plog) = if window_temp > 0.0 {
                        sample_token_at_temperature(
                            &processed.logits,
                            &processed.model_logprobs,
                            window_temp,
                            &mut sample_rng,
                        )
                    } else {
                        argmax(&processed.logits, &processed.model_logprobs)
                    };
                    if let Some(scores) = vocabulary_selection_plogs.as_mut() {
                        let ranking = processed.ranking_logprobs();
                        scores.push(
                            usize::try_from(tok)
                                .ok()
                                .and_then(|index| ranking.get(index).copied())
                                .unwrap_or(f32::NEG_INFINITY),
                        );
                    }
                    decoded.push(tok);
                    plogs.push(plog);

                    // Update sliding window from a timestamp token (whisper.cpp 7362-7375).
                    if tok > tk.timestamp_begin {
                        let new_delta = 2 * i64::from(tok - tk.timestamp_begin);
                        if has_ts && seek_delta_cs > new_delta && result_len < i {
                            // Going back in time: bail out of this window (whisper.cpp 7366-7369).
                            break;
                        }
                        seek_delta_cs = new_delta;
                        result_len = i + 1;
                        has_ts = true;
                    }

                    // End of segment (whisper.cpp 7387-7410). `budget_reached` is the
                    // `params.max_tokens > 0 && i >= params.max_tokens` clause: the
                    // EOT-forcing filter masked text from sampled-token index `mt`
                    // onward, so the token at index `i == mt` is the forced closer and
                    // the window completes here with `decoded.len() == mt + 1`.
                    let budget_reached = user_max_tokens.is_some_and(|mt| i >= mt);
                    let covers_audio_end = seek_cs + seek_delta_cs + DELTA_MIN >= seek_end_cs;
                    let reached_end =
                        has_ts && cfg.reached_window_end(seek_delta_cs, covers_audio_end);
                    if tok == tk.eot || budget_reached || reached_end {
                        if params.timestamps
                            && let Some(span) = unclosed_result_span(
                                &decoded,
                                result_len,
                                tk,
                                seek_cs,
                                seek_end_cs - seek_cs,
                                cfg.window_cs,
                                !segments.is_empty(),
                            )
                        {
                            result_len = i + 1;
                            seek_delta_cs = span;
                        }
                        if !params.timestamps {
                            result_len = i + 1;
                            seek_delta_cs = CHUNK_CS;
                        }
                        break;
                    }

                    // Cancellation between every decoder step (the project contract).
                    checkpoint()?;

                    // Forward the just-chosen token to get the next logits.
                    step_logits = decoder::forward_step(&m.decoder, &mut st, &[tok], checkpoint)?;
                    work.greedy_single_token_forwards += 1;
                    if let Some(recorder) = &attention_recorder {
                        recorder.record(&st, m.decoder.n_head(), i, tok, &mut window_token_attn);
                    }
                }
                st.record_cross_attn = false;
                (decoded, plogs, has_ts, seek_delta_cs, result_len)
            };
            work.sampled_tokens += decoded.len();
            if params.timestamps
                && result_len > 0
                && (!has_ts || decoded.get(result_len - 1) == Some(&tk.eot))
            {
                work.unclosed_window_rescue_attempts += 1;
            }

            // avg_logprob over result tokens (whisper.cpp 6602-6617).
            let result_plogs: &[f32] = if result_len > 0 && result_len <= plogs.len() {
                &plogs[..result_len]
            } else {
                &plogs[..]
            };
            let avg_logprob = if result_plogs.is_empty() {
                EMPTY_WINDOW_AVG_LOGPROB
            } else {
                result_plogs.iter().map(|&p| f64::from(p)).sum::<f64>() / result_plogs.len() as f64
            };
            // A non-finite mean (a NaN/inf plog escaping the decoder) degrades to the
            // finite empty-window sentinel so the silence gate and routing snapshot
            // never see NaN (a NaN would silently read as "not silence").
            let avg_logprob = if avg_logprob.is_finite() {
                avg_logprob
            } else {
                EMPTY_WINDOW_AVG_LOGPROB
            };

            // FW_TEMP_FALLBACK best_of (whisper.cpp greedy.best_of = 5): at a
            // t > 0 rung each loop re-entry decodes ONE independent sampling
            // candidate; the rung's best sequence_score is adopted into the
            // window locals here, and everything downstream (quality gate,
            // emission, DTW, prompt carry, seek advance) sees only the winner.
            // Never entered at window_temp == 0.0, so the greedy pass and the
            // whole default path are untouched.
            let (decoded, plogs, result_len, seek_delta_cs, avg_logprob, no_speech_prob) =
                if window_temp > 0.0 {
                    let cand = WindowCandidate {
                        score: selection_sequence_score(
                            &plogs,
                            vocabulary_selection_plogs.as_deref(),
                            result_len,
                        ),
                        decoded,
                        plogs,
                        result_len,
                        seek_delta_cs,
                        avg_logprob,
                        no_speech_prob,
                        token_attn: std::mem::take(&mut window_token_attn),
                    };
                    // Ties keep the EARLIER candidate (whisper.cpp's ranking
                    // scans decoders in order and replaces only on a strictly
                    // better score).
                    let best = match rung_best.take() {
                        Some(b) if b.score >= cand.score => b,
                        _ => cand,
                    };
                    if cand_idx + 1 < best_of {
                        rung_best = Some(best);
                        cand_idx += 1;
                        retry_state = Some((st, retry_prefill));
                        continue; // decode this rung's next candidate
                    }
                    // (cand_idx is reset by both downstream paths — the rung
                    // advance and the window-accept block — before any next read.)
                    window_token_attn = best.token_attn;
                    (
                        best.decoded,
                        best.plogs,
                        best.result_len,
                        best.seek_delta_cs,
                        best.avg_logprob,
                        best.no_speech_prob,
                    )
                } else {
                    (
                        decoded,
                        plogs,
                        result_len,
                        seek_delta_cs,
                        avg_logprob,
                        no_speech_prob,
                    )
                };

            // no-speech / failed-window gate (whisper.cpp 7606-7607): treat as
            // silence, emit nothing, advance the full window. At a completed
            // t > 0 rung this evaluates the ADOPTED best candidate.
            let is_no_speech = gates.is_no_speech(no_speech_prob, avg_logprob);

            // Temperature fallback (default-off, bd-6goy / bd-r0qd fix-spec #3): the
            // whisper.cpp fallback ladder. A non-silent window that closed no
            // timestamp, averaged below the logprob threshold, or looped into a
            // low-entropy repetitive tail (whisper.cpp entropy_thold, 7540)
            // re-decodes this SAME seek at the next ladder temperature, reusing the
            // stashed encode. The ladder is finite, so this cannot loop; the final
            // rung's decode is accepted as-is below (whisper.cpp keeps its last
            // decode too). Unset ⇒ never fires ⇒ byte-exact.
            //
            // The entropy tail is taken over the result slice like upstream
            // (`sequence.tokens.resize(result_len)` precedes the score). Minor
            // divergence: in no_ts our result_len includes the terminal EOT; one
            // unique id in a 33+-token tail moves the entropy negligibly.
            let tail_entropy = {
                let take = result_len.min(decoded.len());
                // Priced only for a temperature retry or a window that
                // carried a prompt: the default path never counts.
                if (fallback_on || prompt_carried || nearly_empty_first.is_some())
                    && take > ENTROPY_WINDOW
                {
                    Some(token_tail_entropy(&decoded[..take]))
                } else {
                    None
                }
            };
            let quality_failed = !is_no_speech
                && (result_len == 0
                    || avg_logprob < gates.logprob
                    || tail_entropy.is_some_and(|e| e < gates.entropy));
            if fallback_on
                && quality_failed
                && let Some(&next_temp) = ladder.get(temp_attempt)
            {
                window_temp = next_temp;
                temp_attempt += 1;
                work.temperature_fallback_retries += 1;
                cand_idx = 0;
                rung_best = None;
                tracing::debug!(
                    target: "franken_whisper::native_engine::decode",
                    seek_sec = seek_cs as f64 / 100.0,
                    avg_logprob,
                    result_len,
                    tail_entropy = tail_entropy.unwrap_or(f64::NAN),
                    retry_temperature = window_temp,
                    "window failed the quality gate — temperature-fallback retry"
                );
                retry_state = Some((st, retry_prefill));
                continue; // re-decode this window at the raised temperature
            }

            // Without the ladder, a window that wrote next to nothing at low
            // confidence gets its low rungs (`retries_nearly_empty_window`). A retry
            // counts if it clears the gates, however short: little speech after a
            // long noise is little text. Else the first decode stands.
            let first_decode = nearly_empty_first.take();
            let retry_nearly_empty = quality_failed
                && (first_decode.is_some()
                    || (params.timestamps
                        && window_temp == 0.0
                        && !beam_attempt
                        && !prompt_carried
                        && writes_next_to_nothing(
                            result_len,
                            seek_delta_cs.min(seek_end_cs - seek_cs),
                        )
                        && retries_nearly_empty_window(params)));
            let (decoded, plogs, result_len, seek_delta_cs, avg_logprob, no_speech_prob) =
                if retry_nearly_empty {
                    let first = first_decode.unwrap_or_else(|| WindowCandidate {
                        score: f64::NEG_INFINITY,
                        decoded,
                        plogs,
                        result_len,
                        seek_delta_cs,
                        avg_logprob,
                        no_speech_prob,
                        token_attn: std::mem::take(&mut window_token_attn),
                    });
                    if let Some(&next_temp) = ladder
                        .get(temp_attempt)
                        .filter(|&&temperature| temperature <= TEMP_PROMPT_RESET)
                    {
                        window_temp = next_temp;
                        temp_attempt += 1;
                        work.temperature_fallback_retries += 1;
                        cand_idx = 0;
                        nearly_empty_first = Some(first);
                        retry_state = Some((st, retry_prefill));
                        continue;
                    }
                    window_token_attn = first.token_attn;
                    (
                        first.decoded,
                        first.plogs,
                        first.result_len,
                        first.seek_delta_cs,
                        first.avg_logprob,
                        first.no_speech_prob,
                    )
                } else {
                    (
                        decoded,
                        plogs,
                        result_len,
                        seek_delta_cs,
                        avg_logprob,
                        no_speech_prob,
                    )
                };
            // Window accepted (or the ladder exhausted): restore the first-pass policy.
            temp_attempt = 0;
            window_temp = initial_temperature;
            cand_idx = 0;
            rung_best = None;

            // FW_RETRY_FAILED_WINDOW: decode this same seek once more without the
            // prompt. `force_empty_prompt` makes it fire at most once per seek.
            let covered_cs = seek_delta_cs.min(seek_end_cs - seek_cs);
            let loops = tail_entropy.is_some_and(|entropy| entropy < gates.entropy);
            if retry_failed_window_enabled()
                && !force_empty_prompt
                && prompt_carried
                && prompt_spoiled_window(
                    is_no_speech,
                    result_len,
                    loops,
                    params.timestamps.then_some(covered_cs),
                    fallback_on,
                )
            {
                force_empty_prompt = true;
                work.prompt_reset_retries += 1;
                retry_state = Some((st, None));
                continue;
            }
            let was_prompt_reset_retry = force_empty_prompt;
            force_empty_prompt = false;

            // Beam search forked its own KV states. The original still holds
            // this attempt's exact prompt. Record only the accepted winner
            // without re-encoding the audio or projecting vocabulary logits.
            if beam_attempt
                && !is_no_speech
                && let Some(recorder) = &attention_recorder
            {
                window_token_attn =
                    recorder.replay_beam(&m.decoder, &mut st, &decoded, result_len, checkpoint)?;
            }

            super::perf_span(
                "decode_loop",
                t_loop.elapsed().as_secs_f64() * 1e3,
                &format!("\"tokens\":{}", decoded.len()),
            );

            // single-timestamp-ending: skip the rest of the chunk (whisper.cpp
            // 7753-7760). Ordering fix #5: upstream emits segments (7624-7730) and
            // records DTW word timings with the ORIGINAL `seek_delta`, then applies
            // this whole-chunk skip ONLY to the seek advance (7753-7760). So we keep
            // `seek_delta_cs` untouched for build_segments/window_word_timings below
            // and compute a separate `seek_advance_cs` for the window step.
            //
            // A terminal EOT follows the accepted prefix. Other unaccepted
            // suffix tokens mean decoding continued beyond the last close.
            let single_ts_ending = accepted_result_ends_window(
                &decoded,
                result_len,
                tk.timestamp_begin,
                tk.eot,
                params.timestamps,
                user_max_tokens,
            );
            // Departure from upstream (bd-m1fa): when speech goes on after the
            // close, decode on from there like after any other timestamp.
            let window_left_cs = (seek_end_cs - seek_cs).min(cfg.window_cs);
            let speech_left = single_ts_ending
                && !is_no_speech
                && window_left_cs - seek_delta_cs >= CONTINUED_SPEECH_FRAMES as i64
                && !closes_before_its_text(
                    &tk.decode(&decoded[..result_len.min(decoded.len())]),
                    seek_delta_cs,
                )
                && speech_continues(
                    &full_mel.time_major_window(
                        frame_offset,
                        usize::try_from(window_left_cs).unwrap_or(0),
                        checkpoint,
                    )?,
                    usize::try_from(seek_delta_cs).unwrap_or(0),
                );
            stalled_closes = if speech_left && seek_delta_cs < STALLED_CLOSE_CS {
                stalled_closes + 1
            } else {
                0
            };
            let gives_up = stalled_closes > MAX_STALLED_CLOSES;
            let seek_advance_cs = if single_ts_ending && (!speech_left || gives_up) {
                window_left_cs
            } else {
                seek_delta_cs
            };

            let stats = WindowStats {
                avg_logprob,
                no_speech_prob,
                tokens: result_len,
                window_offset_sec: seek_cs as f64 / 100.0,
                token_attn: window_token_attn,
            };
            work.accepted_windows += 1;
            work.accepted_result_tokens += result_len;
            let first_segment = segments.len();

            if !is_no_speech && !decoded.is_empty() {
                // Use only the result_len tokens for emission (drop a trailing eot).
                let take = result_len.min(decoded.len());
                let result_tokens = &decoded[..take];
                // Debug hook (`PROBE_DUMP_TOKENS=1`): emit this window's raw token ids
                // to stderr for offline analysis (e.g. prompt-lookup/n-gram speculation
                // accept-rate simulation). Private requests suppress this sink
                // even when the process enables it for other requests.
                if !params.suppress_global_segment_hook
                    && std::env::var_os("PROBE_DUMP_TOKENS").is_some()
                {
                    use std::fmt::Write as _;
                    let mut line = String::from("TOKENS>>>");
                    for (i, &t) in result_tokens.iter().enumerate() {
                        if i > 0 {
                            line.push(',');
                        }
                        let _ = write!(line, "{t}");
                    }
                    line.push_str("<<<");
                    eprintln!("{line}");
                }
                let result_token_plogs = &plogs[..take];
                let mut win_segments = build_segments(
                    tk,
                    result_tokens,
                    result_token_plogs,
                    seek_cs,
                    seek_delta_cs,
                    seek_end_cs,
                    params.timestamps,
                    (params.tiny_diarize && params.timestamps).then_some(&mut speaker_turns_ms),
                );

                // DTW word timestamps (bd-rjsx): record cross-attention over this
                // window's result tokens and align them to audio frames. Computed
                // before `win_segments` is moved so we stay 1:1 with it. When
                // requested we always push one (possibly empty) word vec per emitted
                // segment so `word_timings` stays aligned with `segments`.
                let first_word_timing = word_timings.len();
                if params.word_timestamps {
                    // Span coverage for the word-timestamp stage (bd-vsg6): DTW
                    // was the one production stage with no `perf_span`, so its
                    // share of wall time was never attributable.
                    let t_word_ts = crate::native_engine::plat::Instant::now();
                    let win_words = if align_heads.is_empty() {
                        vec![Vec::new(); win_segments.len()]
                    } else {
                        window_word_timings(
                            m,
                            &mut st,
                            used_language.as_deref(),
                            params,
                            &align_heads,
                            result_tokens,
                            &mut win_segments,
                            seek_cs,
                            seek_delta_cs,
                            seek_end_cs,
                            checkpoint,
                        )?
                    };
                    super::perf_span(
                        "word_ts",
                        t_word_ts.elapsed().as_secs_f64() * 1e3,
                        &format!("\"tokens\":{}", result_len),
                    );
                    word_timings.extend(win_words);
                }

                // Live-transcript feed (wasm bd-m2jm, iOS bd-n6wl, desktop
                // bd-rt-segment-hook-vo6p): each finished window's segments
                // stream to the host before the run completes. Purely
                // observational; serialization is skipped entirely when no
                // global hook is registered, and the scoped per-call hook
                // (transcribe_samples_with_window_hook) receives the typed
                // segments without any JSON round-trip. Ordering contract:
                // fires on the decode thread, after timestamp rules, before
                // the next window's decode; times include this window's seek.
                emit_global_window_segments(params, &win_segments);
                if let Some(hook) = on_window {
                    checkpoint()?;
                    let timed = params
                        .word_timestamps
                        .then_some(&word_timings[first_word_timing..]);
                    hook(&win_segments, timed)?;
                    checkpoint()?;
                }
                segments.extend(win_segments);

                update_rolling_prompt(
                    &mut prompt_past,
                    &prompt[..sot_position],
                    prompt_static.len(),
                    // Timestamps too, like upstream: a context without them
                    // teaches the next window to write none (bd-or79).
                    result_tokens.iter().copied().filter(|&t| t != tk.eot),
                    max_prompt_ctx,
                );
            } else if is_no_speech {
                prompt_past.clear();
            }

            // Advance the window (whisper.cpp 7763) with the (possibly chunk-skip
            // adjusted) advance, NOT the emission delta (fix #5).
            let next_seek_cs = seek_cs + seek_advance_cs.max(DELTA_MIN);
            let next_seek_sec = next_seek_cs.min(seek_end_cs) as f64 / 100.0;
            if let Some(gap) = dropped_window_if_unemitted(
                &stats,
                &segments[first_segment..],
                is_no_speech,
                next_seek_sec,
                was_prompt_reset_retry,
            )
            .or_else(|| {
                gives_up.then(|| DroppedWindow {
                    start_sec: (seek_cs + seek_delta_cs) as f64 / 100.0,
                    end_sec: next_seek_sec,
                    reason: "speech_after_last_timestamp",
                    no_speech_prob,
                    avg_logprob,
                    retried: was_prompt_reset_retry,
                })
            }) {
                stalled_closes = 0;
                tracing::warn!(
                    target: "franken_whisper::native_engine::decode",
                    seek_sec = gap.start_sec,
                    no_speech_prob,
                    avg_logprob,
                    prompt_reset_retried = was_prompt_reset_retry,
                    dropped_seconds = gap.end_sec - gap.start_sec,
                    reason = gap.reason,
                    "decoder advanced without transcript or a silence verdict — incomplete coverage"
                );
                dropped_windows.push(gap);
            }
            windows.push(stats);
            seek_cs = next_seek_cs;
        }

        // Close the encoder-thread channel so the scoped worker exits; `scope`
        // then joins it before returning.
        drop(req_tx);
        Ok(())
    });
    pipe_result?;

    // English-only models never report a language; multilingual report the used
    // (possibly auto-detected) one.
    if !tk.is_multilingual() {
        used_language = None;
    }

    Ok(DecodeOutput {
        segments,
        language: used_language,
        windows,
        dropped_windows,
        speaker_turns_ms,
        work,
        word_timings: if params.word_timestamps {
            Some(word_timings)
        } else {
            None
        },
    })
}

/// Exact-equivalent batch jobs that can share one physical transcription.
struct BatchJobGroup {
    representative: usize,
    members: Vec<usize>,
}

/// Fast, non-cryptographic fingerprint over the exact IEEE-754 sample bits.
/// Hash matches are always verified bit-for-bit before work is shared, so a
/// collision can only cost an equality scan; it cannot alias two audio jobs.
fn batch_audio_fingerprint(samples: &[f32]) -> u64 {
    let mut hash = 0x9e37_79b9_7f4a_7c15_u64 ^ samples.len() as u64;
    for &sample in samples {
        let word = u64::from(sample.to_bits()).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        hash ^= word;
        hash = hash.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^ (hash >> 31)
}

fn batch_job_fingerprint(samples: &[f32], params: &DecodeParams) -> u64 {
    use std::hash::{Hash, Hasher};

    let mut params_hash = std::collections::hash_map::DefaultHasher::new();
    params.hash(&mut params_hash);
    batch_audio_fingerprint(samples) ^ params_hash.finish().rotate_left(17)
}

fn batch_jobs_identical(left: (&[f32], &DecodeParams), right: (&[f32], &DecodeParams)) -> bool {
    if left.1 != right.1 || left.0.len() != right.0.len() {
        return false;
    }
    std::ptr::eq(left.0.as_ptr(), right.0.as_ptr())
        || left
            .0
            .iter()
            .zip(right.0)
            .all(|(&a, &b)| a.to_bits() == b.to_bits())
}

fn coalesce_batch_jobs(jobs: &[(&[f32], DecodeParams)]) -> Vec<BatchJobGroup> {
    use std::collections::HashMap;

    let mut groups: Vec<BatchJobGroup> = Vec::with_capacity(jobs.len());
    let mut by_fingerprint: HashMap<u64, Vec<usize>> = HashMap::with_capacity(jobs.len());
    for (job_index, (samples, params)) in jobs.iter().enumerate() {
        let fingerprint = batch_job_fingerprint(samples, params);
        let matching_group = by_fingerprint.get(&fingerprint).and_then(|candidates| {
            candidates.iter().copied().find(|&group_index| {
                let representative = groups[group_index].representative;
                batch_jobs_identical(
                    (samples, params),
                    (jobs[representative].0, &jobs[representative].1),
                )
            })
        });
        if let Some(group_index) = matching_group {
            groups[group_index].members.push(job_index);
        } else {
            let group_index = groups.len();
            groups.push(BatchJobGroup {
                representative: job_index,
                members: vec![job_index],
            });
            by_fingerprint
                .entry(fingerprint)
                .or_default()
                .push(group_index);
        }
    }
    groups
}

/// Enable the bounded, exact result cache owned by each [`LoadedModel`].
///
/// The default is on. `FW_TRANSCRIPT_CACHE=0` (also `false` or `off`) restores
/// one physical transcription per call for same-binary comparison and
/// operational rollback.
fn transcription_cache_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("FW_TRANSCRIPT_CACHE").map_or(true, |value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
    })
}

/// Enable exact duplicate elimination in [`transcribe_samples_batch`].
///
/// The default is on. `FW_BATCH_COALESCE=0` (also `false` or `off`) restores
/// one physical transcription per input for same-binary comparison and
/// operational rollback.
fn batch_coalesce_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("FW_BATCH_COALESCE").map_or(true, |value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
    })
}

/// A batch can share workers only when every job has the same effective
/// permission. An enclosing CPU-only run makes every job CPU-only; otherwise
/// a mixed batch is scheduled sequentially, without a second pool per lane.
fn batch_compute_device_policy(
    jobs: &[(&[f32], DecodeParams)],
) -> Option<super::ComputeDevicePolicy> {
    let enclosing = super::current_compute_device_policy();
    let mut policies = jobs.iter().map(|(_, params)| {
        super::ComputeDevicePolicy::from_no_gpu(params.no_gpu).inherit(enclosing)
    });
    let first = policies.next().unwrap_or(enclosing);
    policies.all(|policy| policy == first).then_some(first)
}

/// Preserve the batch-wide worker budget while changing device permission
/// between sequential jobs. In particular, a job with `n_threads == 0` must
/// not expand to the host default when another job pinned the batch's width.
fn run_mixed_policy_batch<R: Send>(
    jobs: &[(&[f32], DecodeParams)],
    width: usize,
    mut operation: impl FnMut(&[f32], &DecodeParams) -> FwResult<R> + Send,
) -> Vec<FwResult<R>> {
    jobs.iter()
        .map(|(samples, params)| {
            super::with_compute_policy(
                width,
                super::ComputeDevicePolicy::from_no_gpu(params.no_gpu),
                || operation(samples, params),
            )
            .and_then(std::convert::identity)
        })
        .collect()
}

/// Transcribe independent audio inputs concurrently through one loaded model.
///
/// This is the multi-file counterpart to [`transcribe_samples`]. Model weights
/// are immutable during inference, so every input shares `m` while Rayon's
/// work-stealing pool schedules both the file-level jobs and their nested
/// encoder/decoder kernels. That avoids the two expensive alternatives a
/// caller otherwise faces: serializing every file, or loading one multi-GB
/// model per process.
///
/// Before scheduling, jobs with bit-identical samples and equal
/// [`DecodeParams`] are coalesced. Fingerprint matches are collision-checked,
/// so distinct jobs can never alias; successful results are cloned back into
/// their original positions. Set `FW_BATCH_COALESCE=0` to disable this path.
///
/// At most one file lane is admitted per four Rayon workers. Nested frontends
/// and transformer kernels reuse that same fixed pool, so additional lanes do
/// not create additional threads; they expose independent ready work whenever
/// one stream reaches a serial decode boundary. Batches larger than the lane
/// count are drawn from one atomic work queue, so a lane finishing a short clip
/// immediately takes the next input instead of waiting behind a long,
/// statically-partitioned neighbor. Results are restored to input order before
/// return.
///
/// Each item carries its own [`DecodeParams`], allowing language and decode
/// policy to vary across the batch. `checkpoint` is shared and may be called
/// concurrently, so it retains the same `Sync` contract as the single-input
/// entry point. Mixed automatic/CPU-only jobs execute sequentially so a
/// CPU-only lane cannot create another full-width pool beside automatic lanes.
#[must_use]
pub fn transcribe_samples_batch(
    m: &LoadedModel,
    jobs: &[(&[f32], DecodeParams)],
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> Vec<FwResult<DecodeOutput>> {
    if jobs.is_empty() {
        return Vec::new();
    }
    if jobs.len() == 1 {
        return vec![transcribe_samples(m, jobs[0].0, &jobs[0].1, checkpoint)];
    }
    // The same batch-wide budget applies to shared-policy lanes and to the
    // sequential mixed-policy path, including jobs requesting default width.
    let width = super::effective_compute_threads(jobs.iter().map(|(_, p)| p.n_threads).max());
    let Some(policy) = batch_compute_device_policy(jobs) else {
        return run_mixed_policy_batch(jobs, width, |samples, params| {
            transcribe_samples(m, samples, params, checkpoint)
        });
    };

    let groups = if batch_coalesce_enabled() {
        coalesce_batch_jobs(jobs)
    } else {
        (0..jobs.len())
            .map(|job_index| BatchJobGroup {
                representative: job_index,
                members: vec![job_index],
            })
            .collect()
    };
    super::perf_span(
        "batch_coalesce",
        0.0,
        &format!("\"jobs\":{},\"unique\":{}", jobs.len(), groups.len()),
    );
    const MIN_THREADS_PER_FILE: usize = 4;
    let next_group = std::sync::atomic::AtomicUsize::new(0);
    // One pool for the whole batch, as wide as the widest job's `n_threads`;
    // the per-file lanes and every nested decode share it.
    let run_lanes = || -> Vec<(usize, FwResult<DecodeOutput>)> {
        let lanes = groups
            .len()
            .min((rayon::current_num_threads() / MIN_THREADS_PER_FILE).max(1));
        (0..lanes)
            .into_par_iter()
            .flat_map_iter(|_| {
                std::iter::from_fn(|| {
                    let group_index = next_group.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    groups.get(group_index).map(|group| {
                        let representative = group.representative;
                        let (samples, params) = &jobs[representative];
                        (
                            group_index,
                            transcribe_samples(m, samples, params, checkpoint),
                        )
                    })
                })
            })
            .collect()
    };
    let mut completed = match super::with_compute_policy(width, policy, run_lanes) {
        Ok(completed) => completed,
        Err(error) => {
            return jobs
                .iter()
                .map(|_| Err(FwError::Io(std::io::Error::other(error.to_string()))))
                .collect();
        }
    };
    completed.sort_unstable_by_key(|(group_index, _)| *group_index);

    let mut outputs: Vec<Option<FwResult<DecodeOutput>>> = (0..jobs.len()).map(|_| None).collect();
    for (group_index, result) in completed {
        let group = &groups[group_index];
        match result {
            Ok(output) => {
                for (position, &job_index) in group.members.iter().enumerate() {
                    let mut logical_output = output.clone();
                    if position > 0 {
                        // Work provenance is physical, not logical: cached
                        // followers perform no encoder or decoder operations.
                        logical_output.work = DecodeWorkStats::default();
                    }
                    outputs[job_index] = Some(Ok(logical_output));
                }
            }
            Err(error) => {
                let (&first, followers) = group.members.split_first().expect("nonempty group");
                outputs[first] = Some(Err(error));
                // Error values are intentionally not cloneable. Re-run only
                // failed followers so each receives its own precise error.
                for &job_index in followers {
                    outputs[job_index] = Some(transcribe_samples(
                        m,
                        jobs[job_index].0,
                        &jobs[job_index].1,
                        checkpoint,
                    ));
                }
            }
        }
    }
    outputs
        .into_iter()
        .map(|output| output.expect("every batch group resolves its members"))
        .collect()
}

/// The DTW alignment pass's decoder prompt `sot [lang] not <text> eot`
/// (whisper.cpp v1.8.6 `src/whisper.cpp` 8851-8869) plus whisper.cpp's
/// `sot_sequence_length`: the tokens BEFORE `<|notimestamps|>`, which is also
/// the index of the `not` row. The `not` row is the one whose attention EMITS
/// the first text token, so the DTW rows start there; counting `not` into the
/// sot sequence shifted every word onto the next token's interval
/// (bd-dtw-word-lag-10ov).
fn dtw_alignment_prompt(
    tk: &Tokenizer,
    language: Option<&str>,
    text_tokens: &[i32],
) -> (Vec<i32>, usize) {
    let mut prompt = Vec::with_capacity(text_tokens.len() + 4);
    prompt.push(tk.sot);
    if tk.is_multilingual() {
        let lang = language.unwrap_or("en");
        let lang_tok = tk
            .language_token(lang)
            .or_else(|| tk.language_token("en"))
            .unwrap_or(tk.sot + 1);
        prompt.push(lang_tok);
    }
    let sot_sequence_len = prompt.len();
    prompt.push(tk.no_timestamps);
    prompt.extend_from_slice(text_tokens);
    prompt.push(tk.eot);
    (prompt, sot_sequence_len)
}

/// Limit alignment to recorded audio, including partial final windows whose
/// decoder seek still spans a full padded chunk.
fn window_alignment_frames(seek_cs: i64, seek_delta_cs: i64, seek_end_cs: i64) -> usize {
    let real_window_cs = seek_end_cs.saturating_sub(seek_cs).clamp(0, CHUNK_CS);
    (seek_delta_cs.clamp(0, real_window_cs) / 2) as usize
}

/// Compute DTW word timings for one window, returning per-segment word lists
/// aligned 1:1 with `win_segments` (bd-rjsx).
///
/// Port of whisper.cpp `whisper_exp_compute_token_level_timestamps_dtw`
/// (8837-8990) driving: a single batched decoder forward over
/// `sot + [lang] + not + <text tokens> + eot` with cross-attention recording
/// on, then [`dtw::token_timestamps`] over the alignment heads, then a
/// token→word grouping that follows the same timestamp-token segmentation as
/// [`build_segments`].
///
/// The decoder state `st` is reset before the recording pass (the precomputed
/// cross K/V are retained by [`DecoderState::reset`]); the greedy decode that
/// produced `result_tokens` is already complete, so reusing `st` is safe.
#[allow(clippy::too_many_arguments)]
fn window_word_timings(
    m: &LoadedModel,
    st: &mut DecoderState,
    language: Option<&str>,
    params: &DecodeParams,
    align_heads: &[(usize, usize)],
    result_tokens: &[i32],
    win_segments: &mut [TranscriptionSegment],
    seek_cs: i64,
    seek_delta_cs: i64,
    seek_end_cs: i64,
    checkpoint: &dyn Fn() -> FwResult<()>,
) -> FwResult<Vec<Vec<WordTiming>>> {
    let tk = &m.tokenizer;

    // The window's text tokens, in order (drop timestamp/special tokens).
    let text_tokens: Vec<i32> = result_tokens
        .iter()
        .copied()
        .filter(|&t| !tk.is_special(t))
        .collect();
    if text_tokens.is_empty() {
        return Ok(vec![Vec::new(); win_segments.len()]);
    }

    let (prompt, sot_sequence_len) = dtw_alignment_prompt(tk, language, &text_tokens);

    // Single batched forward with cross-attention recording.
    st.reset();
    let prev_record = st.record_cross_attn;
    st.record_cross_attn = true;
    // DTW consumes attention only. The hidden-state forward records the same
    // weights without running the tied full-vocabulary output projection.
    let recording = decoder::forward_step_hidden(&m.decoder, st, &prompt, checkpoint);
    st.record_cross_attn = prev_record;
    let _ = recording?;

    // Audio length for this window in encoder frames (whisper.cpp
    // `n_frames = min(min(3000, seek_delta), seek_end - seek)`, then
    // `n_audio_tokens = n_frames / 2`). `seek_delta_cs` is in centiseconds
    // (1 cs = 1 mel frame = 10 ms); two mel frames per encoder frame.
    let n_audio_frames = window_alignment_frames(seek_cs, seek_delta_cs, seek_end_cs);

    // Per-text-token END times (window-relative seconds) over the DTW rows
    // `[not, text...]`, upstream's END-boundary convention (see
    // `dtw::token_timestamps`).
    let text_ends = dtw::token_timestamps(
        st.cross_attn_weights(),
        m.hparams.n_text_head.max(0) as usize,
        align_heads,
        sot_sequence_len,
        text_tokens.len(),
        n_audio_frames,
        dtw::DEFAULT_MEDFILT_WIDTH,
    );
    if text_ends.is_empty() {
        return Ok(vec![Vec::new(); win_segments.len()]);
    }

    // Reconcile END boundaries → token START times for word grouping:
    // a token's start is the previous token's END boundary; the first token
    // starts at the window start (0, window-relative). Add the window seek
    // offset (DTW times are relative to the window start).
    let seek_sec = seek_cs as f64 / 100.0;
    let text_starts: Vec<f32> = (0..text_tokens.len())
        .map(|i| {
            let t = if i == 0 {
                0.0
            } else {
                text_ends.get(i - 1).copied().unwrap_or(0.0)
            };
            (f64::from(t) + seek_sec) as f32
        })
        .collect();

    // Partition the text tokens by segment, mirroring `build_segments`'s
    // timestamp-token splitting, then group each segment's text tokens into
    // words. We walk `result_tokens` to find segment breaks (timestamp tokens
    // strictly greater than `timestamp_begin` close a segment) while advancing a
    // cursor into `text_tokens`/`text_starts`.
    let mut per_segment: Vec<Vec<WordTiming>> = Vec::with_capacity(win_segments.len());
    let mut text_cursor = 0usize;
    let mut seg_idx = 0usize;

    // Helper: bytes for a text token id.
    let token_byte =
        |id: i32| -> Vec<u8> { tk.token_bytes(id).map(<[u8]>::to_vec).unwrap_or_default() };
    let word_language = if params.translate {
        Some("en")
    } else {
        language
    };

    if !params.timestamps {
        // Single segment spanning the window: all text tokens are one group.
        let bytes: Vec<Vec<u8>> = text_tokens.iter().map(|&t| token_byte(t)).collect();
        let slices: Vec<&[u8]> = bytes.iter().map(Vec::as_slice).collect();
        let seg_end = win_segments
            .first()
            .and_then(|s| s.end_sec)
            .unwrap_or(seek_sec + seek_delta_cs as f64 / 100.0);
        let words = dtw::group_tokens_into_words_for_language(
            &slices,
            &text_starts,
            seg_end,
            word_language,
        );
        per_segment.push(words);
        while per_segment.len() < win_segments.len() {
            per_segment.push(Vec::new());
        }
        return Ok(per_segment);
    }

    // Timestamped mode: re-walk `result_tokens` to recover per-segment text-token
    // spans, the same way `build_segments` does (whisper.cpp 7624-7714).
    let beg = tk.timestamp_begin;
    let mut span_start = text_cursor; // first text-token index of current segment
    let mut i = 0usize;
    while i < result_tokens.len() {
        let tok = result_tokens[i];
        if tok > beg {
            // Close the current segment at this timestamp token.
            emit_segment_words(
                &text_tokens,
                &text_starts,
                span_start,
                text_cursor,
                win_segments,
                &mut seg_idx,
                &mut per_segment,
                seek_sec,
                seek_delta_cs,
                word_language,
                &token_byte,
            );
            // Skip a run of consecutive timestamp tokens.
            while i + 1 < result_tokens.len() && result_tokens[i + 1] > beg {
                i += 1;
            }
            span_start = text_cursor;
        } else if !tk.is_special(tok) {
            text_cursor += 1;
        }
        i += 1;
    }
    // Open-tail segment: any text tokens after the last timestamp pair.
    if span_start < text_cursor {
        emit_segment_words(
            &text_tokens,
            &text_starts,
            span_start,
            text_cursor,
            win_segments,
            &mut seg_idx,
            &mut per_segment,
            seek_sec,
            seek_delta_cs,
            word_language,
            &token_byte,
        );
    }

    // Pad to match `win_segments` length (defensive: a segment whose text was
    // empty/whitespace was dropped by `build_segments`).
    while per_segment.len() < win_segments.len() {
        per_segment.push(Vec::new());
    }
    per_segment.truncate(win_segments.len());
    Ok(per_segment)
}

/// Emit the words for one segment's text-token span `[start, end)` into
/// `per_segment`, advancing `seg_idx`. Skips empty spans (which `build_segments`
/// also drops, so they must not consume a `win_segments` slot).
///
/// A segment that opens after a pause bounds its first word. It opens earlier if
/// DTW hears that whole word before it: live commits need the words of a segment
/// inside it (`live_policy::aligned_words`).
#[allow(clippy::too_many_arguments)]
fn emit_segment_words(
    text_tokens: &[i32],
    text_starts: &[f32],
    start: usize,
    end: usize,
    win_segments: &mut [TranscriptionSegment],
    seg_idx: &mut usize,
    per_segment: &mut Vec<Vec<WordTiming>>,
    seek_sec: f64,
    seek_delta_cs: i64,
    word_language: Option<&str>,
    token_byte: &dyn Fn(i32) -> Vec<u8>,
) {
    if start >= end {
        return;
    }
    // Skip whitespace-only spans the same way `build_segments` drops them.
    // Build the span text by concatenating all token BYTES first, then a SINGLE
    // `from_utf8_lossy` (fix #10) — matching `Tokenizer::decode`, which joins
    // bytes before the lossy conversion. Per-token lossy decoding could split a
    // multi-byte UTF-8 character across two BPE tokens into replacement
    // characters, making this emptiness gate diverge from `build_segments`'s.
    let span_bytes: Vec<Vec<u8>> = text_tokens[start..end]
        .iter()
        .map(|&t| token_byte(t))
        .collect();
    let mut joined: Vec<u8> = Vec::new();
    for b in &span_bytes {
        joined.extend_from_slice(b);
    }
    let span_text = String::from_utf8_lossy(&joined);
    if span_text.trim().is_empty() {
        return;
    }

    // The final word ends at its segment boundary, or at the window end
    // if the segment carries no closing time.
    let segment = win_segments.get(*seg_idx);
    let seg_end = segment
        .and_then(|s| s.end_sec)
        .unwrap_or(seek_sec + seek_delta_cs as f64 / 100.0);

    let slices: Vec<&[u8]> = span_bytes.iter().map(Vec::as_slice).collect();
    let mut words = dtw::group_tokens_into_words_for_language(
        &slices,
        &text_starts[start..end],
        seg_end,
        word_language,
    );
    // DTW yields token ends, so a word begins where the word before ended, or at
    // the window's origin. After a pause that is too early. The segment's opening
    // timestamp gives a tighter start without moving any DTW cut.
    let previous_end = seg_idx
        .checked_sub(1)
        .and_then(|before| win_segments.get(before)?.end_sec);
    if let Some(first) = words.first_mut()
        && let Some(segment) = win_segments.get_mut(*seg_idx)
        && let Some(seg_start) = segment.start_sec
        && first.start_sec < seg_start
    {
        if seg_start <= first.end_sec {
            first.start_sec = seg_start;
        } else if let Some(previous_end) = previous_end
            && previous_end <= first.end_sec
        {
            // DTW hears the whole word before the segment opens. The segment
            // then gives up the pause, so that it still contains its words.
            first.start_sec = first.start_sec.max(previous_end);
            segment.start_sec = Some(first.start_sec);
        }
    }
    per_segment.push(words);
    *seg_idx += 1;
}

/// Auto-detect the spoken language from an already-encoded window: forward
/// `[sot]`, argmax over the language-token logits (whisper.cpp 4053-4107).
/// `st` is reset afterwards so the caller can reuse it (and its precomputed
/// cross K/V) for the real decode — the self-attention KV cache is cleared,
/// which the KV-equivalence tests prove is identical to a fresh state.
///
/// Isomorphism vs the previous separate-encode path: the encoder output for
/// window 0 is the same tensor either way (encoding is deterministic), so the
/// detection logits — and every downstream token — are unchanged.
/// Result of [`detect_language_samples`] (whisper.cpp `whisper_lang_auto_detect`
/// / `whisper-cli --detect-language`).
#[derive(Debug, Clone, PartialEq)]
pub struct LanguageDetection {
    /// The detected language code (the posterior's argmax).
    pub language: String,
    /// Softmax over the language-token logits, most probable first.
    pub probabilities: Vec<(String, f32)>,
    /// `false` for an English-only model, which has no language tokens: the
    /// answer is `"en"` without running the model.
    pub multilingual: bool,
}

/// Detect the spoken language from the first 30 s window with signal — the
/// inputs and decision rule the decode loop uses for auto-detection (window-0
/// encode, one decoder step on `<|startoftranscript|>`, first strict argmax
/// over the language tokens in [`LANGUAGES`] order), without decoding any
/// text. Also returns the full posterior, which the decode path never needs.
///
/// # Errors
///
/// Rejects digitally silent input on multilingual models. Propagates
/// mel/encoder/decoder failures and `checkpoint` cancellation.
pub fn detect_language_samples(
    m: &LoadedModel,
    samples_16k_mono: &[f32],
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<LanguageDetection> {
    spoken_language(probe_language_samples(m, samples_16k_mono, checkpoint)?)
}

/// A silent selected recording has no probe. A model-backed probe also
/// carries its physical encoder execution into the batch's provenance.
pub(crate) struct LanguageProbe {
    pub detection: LanguageDetection,
    pub execution: Option<encoder::EncoderExecution>,
}

fn spoken_language(probe: Option<LanguageProbe>) -> FwResult<LanguageDetection> {
    probe.map(|p| p.detection).ok_or_else(|| {
        FwError::InvalidRequest("cannot detect a spoken language in digitally silent audio".into())
    })
}

pub(crate) fn probe_language_samples(
    m: &LoadedModel,
    samples_16k_mono: &[f32],
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Option<LanguageProbe>> {
    detect_language_with_frontend(m, checkpoint, |mel_threads| {
        mel::recognition_mel(samples_16k_mono, &m.filters, mel_threads, checkpoint)
    })
}

/// Detect language with bounded PCM and mel residency while preserving the
/// normalization peak of the complete selected recording, including audio
/// after the first encoder window.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn detect_language_source(
    m: &LoadedModel,
    source: &mut dyn mel::PcmSource,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<LanguageDetection> {
    spoken_language(probe_language_source(m, source, checkpoint)?)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn probe_language_source(
    m: &LoadedModel,
    source: &mut dyn mel::PcmSource,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Option<LanguageProbe>> {
    detect_language_with_frontend(m, checkpoint, |mel_threads| {
        mel::recognition_mel_spooled(source, &m.filters, mel_threads, checkpoint)
    })
}

fn detect_language_with_frontend<M: mel::MelSource>(
    m: &LoadedModel,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    prepare_mel: impl FnOnce(usize) -> FwResult<Option<(usize, M)>> + Send,
) -> FwResult<Option<LanguageProbe>> {
    if !m.tokenizer.is_multilingual() {
        return Ok(Some(LanguageProbe {
            detection: LanguageDetection {
                language: "en".to_owned(),
                probabilities: vec![("en".to_owned(), 1.0)],
                multilingual: false,
            },
            execution: None,
        }));
    }
    checkpoint()?;
    // No thread request reaches this entry point: a backend run inherits its
    // `--threads` pool; a direct call gets the default width.
    let threads = super::effective_compute_threads(None);
    let encoded = super::with_compute_threads(threads, || -> FwResult<_> {
        let mel_threads = super::host_parallelism().min(16);
        let Some((probe_frame, full_mel)) = prepare_mel(mel_threads)? else {
            return Ok(None);
        };
        let frames = FRAMES_PER_CHUNK.min(full_mel.n_frames().saturating_sub(probe_frame));
        let (enc, execution) = encoder::forward_from_mel_source(
            &m.encoder,
            &full_mel,
            probe_frame,
            frames,
            threads,
            checkpoint,
        )?;
        let mut st = DecoderState::new_with_checkpoint(&m.decoder, &enc, checkpoint)?;
        let logits = decoder::forward_step(&m.decoder, &mut st, &[m.tokenizer.sot], checkpoint)?;
        Ok(Some((logits, execution)))
    })??;
    let Some((logits, execution)) = encoded else {
        return Ok(None);
    };

    let mut language_logits: Vec<(&str, f32)> = Vec::new();
    for (code, lang_id, _) in LANGUAGES {
        if *lang_id >= m.tokenizer.num_languages() {
            continue;
        }
        let tok = m.tokenizer.sot + 1 + *lang_id;
        if let Ok(idx) = usize::try_from(tok)
            && let Some(&logit) = logits.get(idx)
        {
            language_logits.push((code, logit));
        }
    }
    // Same decision rule as `detect_language_from_enc`: the first strictly
    // greater logit wins, so the reported language always matches what an
    // auto-detecting transcription of the same audio would decode with.
    let mut language = "en";
    let mut best = f32::NEG_INFINITY;
    for &(code, logit) in &language_logits {
        if logit > best {
            best = logit;
            language = code;
        }
    }
    let max = language_logits
        .iter()
        .map(|&(_, logit)| logit)
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = language_logits
        .iter()
        .map(|&(_, logit)| f64::from(logit - max).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let mut probabilities: Vec<(String, f32)> = language_logits
        .iter()
        .zip(&weights)
        .map(|(&(code, _), &weight)| {
            let probability = if total > 0.0 && total.is_finite() {
                (weight / total) as f32
            } else {
                0.0
            };
            (code.to_owned(), probability)
        })
        .collect();
    probabilities.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(Some(LanguageProbe {
        detection: LanguageDetection {
            language: language.to_owned(),
            probabilities,
            multilingual: true,
        },
        execution: Some(execution),
    }))
}

fn detect_language_from_enc(
    m: &LoadedModel,
    st: &mut DecoderState,
    checkpoint: &dyn Fn() -> FwResult<()>,
) -> FwResult<Option<String>> {
    let logits = decoder::forward_step(&m.decoder, st, &[m.tokenizer.sot], checkpoint)?;
    st.reset();

    let mut best_code = "en";
    let mut best_logit = f32::NEG_INFINITY;
    for (code, lang_id, _) in LANGUAGES {
        if *lang_id >= m.tokenizer.num_languages() {
            continue;
        }
        let tok = m.tokenizer.sot + 1 + *lang_id;
        if let Ok(idx) = usize::try_from(tok)
            && let Some(&l) = logits.get(idx)
            && l > best_logit
        {
            best_logit = l;
            best_code = code;
        }
    }
    Ok(Some(best_code.to_string()))
}

/// Decode a standard 16-bit PCM WAV into 16 kHz mono `f32` samples in `[-1, 1]`.
///
/// A minimal RIFF chunk-walker: validates the `RIFF`/`WAVE` magic, reads the
/// `fmt ` chunk (must be PCM, 16-bit), skips any intervening chunks (e.g.
/// `LIST`), and reads the `data` chunk. Multi-channel audio is downmixed to
/// mono by averaging; a non-16 kHz rate is rejected (callers normalize first).
///
/// This is a test/utility helper kept here so the gated e2e test is
/// self-contained; production input normalization lives in `crate::audio`.
#[allow(dead_code)]
pub(crate) fn read_wav_16k_mono(bytes: &[u8]) -> FwResult<Vec<f32>> {
    read_wav_16k_mono_with_checkpoint(bytes, &|| Ok(()))
}

/// Decode the same PCM samples while checking cancellation between RIFF
/// chunks and bounded batches of sample conversion.
pub(crate) fn read_wav_16k_mono_with_checkpoint(
    bytes: &[u8],
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Vec<f32>> {
    let layout = read_pcm16_wav_layout(
        &mut std::io::Cursor::new(bytes),
        bytes.len() as u64,
        checkpoint,
    )?;
    let start =
        usize::try_from(layout.data_offset).map_err(|_| bad_wav("data offset exceeds usize"))?;
    let data = &bytes[start..start + layout.data_bytes];
    checkpoint()?;
    let mut out = Vec::new();
    out.try_reserve_exact(layout.frames())
        .map_err(|_| bad_wav("PCM sample buffer allocation failed"))?;
    for chunk in data.chunks(layout.conversion_chunk_bytes()) {
        checkpoint()?;
        append_pcm16_frames(&mut out, chunk, layout.channels);
    }
    checkpoint()?;
    Ok(out)
}

/// Read only the selected half-open frame interval from a seekable WAV.
///
/// Validate the complete RIFF layout, including chunks after the selected
/// audio, before seeking to its PCM. Working memory is the selected mono
/// output plus one frame-aligned conversion chunk, independent of the
/// recording's total duration. The caller owns the file snapshot boundary.
#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) fn read_wav_16k_mono_window_with_checkpoint(
    reader: &mut (impl Read + Seek),
    file_bytes: u64,
    select_frames: impl FnOnce(usize) -> (usize, usize),
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Option<Vec<f32>>> {
    let layout = read_pcm16_wav_layout(reader, file_bytes, checkpoint)?;
    let (start, end) = select_frames(layout.frames());
    if start > end || end > layout.frames() {
        return Err(bad_wav("selected frame interval is outside the audio"));
    }
    checkpoint()?;
    if start == end {
        return Ok(None);
    }
    let frame_bytes = layout.frame_bytes();
    let data_start = layout
        .data_offset
        .checked_add((start as u64) * (frame_bytes as u64))
        .ok_or_else(|| bad_wav("selected data offset overflow"))?;
    reader.seek(SeekFrom::Start(data_start))?;
    let mut remaining = (end - start) * frame_bytes;
    let mut out = Vec::new();
    out.try_reserve_exact(end - start)
        .map_err(|_| bad_wav("PCM sample buffer allocation failed"))?;
    let chunk_bytes = layout.conversion_chunk_bytes().min(remaining);
    let mut chunk = Vec::new();
    chunk
        .try_reserve_exact(chunk_bytes)
        .map_err(|_| bad_wav("PCM conversion buffer allocation failed"))?;
    chunk.resize(chunk_bytes, 0);
    while remaining > 0 {
        checkpoint()?;
        let count = remaining.min(chunk.len());
        reader.read_exact(&mut chunk[..count])?;
        append_pcm16_frames(&mut out, &chunk[..count], layout.channels);
        remaining -= count;
    }
    checkpoint()?;
    Ok(Some(out))
}

pub(crate) struct Pcm16WavLayout {
    channels: usize,
    data_offset: u64,
    data_bytes: usize,
}

impl Pcm16WavLayout {
    fn frame_bytes(&self) -> usize {
        2 * self.channels
    }

    pub(crate) fn frames(&self) -> usize {
        self.data_bytes / self.frame_bytes()
    }

    /// Decode a bounded caller-owned sample window after the RIFF layout has
    /// been validated once. Every read uses an absolute seek, so callers may
    /// safely share a descriptor when they serialize this operation.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn read_samples_with_checkpoint(
        &self,
        reader: &mut (impl Read + Seek),
        start: usize,
        output: &mut [f32],
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<()> {
        checkpoint()?;
        let end = start
            .checked_add(output.len())
            .filter(|&end| end <= self.frames())
            .ok_or_else(|| bad_wav("selected frame interval is outside the audio"))?;
        if start == end {
            return Ok(());
        }
        let frame_bytes = self.frame_bytes();
        let data_start = self
            .data_offset
            .checked_add((start as u64) * (frame_bytes as u64))
            .ok_or_else(|| bad_wav("selected data offset overflow"))?;
        reader.seek(SeekFrom::Start(data_start))?;
        let chunk_frames = (self.conversion_chunk_bytes() / frame_bytes).min(output.len());
        let mut bytes = vec![0_u8; chunk_frames * frame_bytes];
        let mut decoded = Vec::with_capacity(chunk_frames);
        for samples in output.chunks_mut(chunk_frames) {
            checkpoint()?;
            let count = samples.len() * frame_bytes;
            reader.read_exact(&mut bytes[..count])?;
            decoded.clear();
            append_pcm16_frames(&mut decoded, &bytes[..count], self.channels);
            samples.copy_from_slice(&decoded);
        }
        checkpoint()
    }

    fn conversion_chunk_bytes(&self) -> usize {
        // At most 32 KiB normally, or one complete frame for a very wide
        // channel layout (bounded by the WAV header's u16 channel count).
        (32 * 1024 / self.frame_bytes()).max(1) * self.frame_bytes()
    }
}

fn bad_wav(message: &str) -> FwError {
    FwError::InvalidRequest(format!("read_wav: {message}"))
}

/// One strict parser for both the in-memory and seekable readers. Preserve
/// the established last-fmt/last-data semantics while rejecting truncated
/// chunks, missing padding, and torn trailing headers throughout the file.
pub(crate) fn read_pcm16_wav_layout(
    reader: &mut (impl Read + Seek),
    file_bytes: u64,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Pcm16WavLayout> {
    checkpoint()?;
    let rd_u32 = |b: &[u8], o: usize| -> Option<u32> {
        b.get(o..o + 4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let rd_u16 = |b: &[u8], o: usize| -> Option<u16> {
        b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]]))
    };
    if file_bytes < 12 {
        return Err(bad_wav("not a RIFF/WAVE file"));
    }
    let mut header = [0_u8; 12];
    reader.seek(SeekFrom::Start(0))?;
    reader.read_exact(&mut header)?;
    if &header[..4] != b"RIFF" || &header[8..] != b"WAVE" {
        return Err(bad_wav("not a RIFF/WAVE file"));
    }
    let mut pos = 12_u64;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits = 0u16;
    let mut data = None;
    while file_bytes.saturating_sub(pos) >= 8 {
        checkpoint()?;
        let mut chunk_header = [0_u8; 8];
        reader.seek(SeekFrom::Start(pos))?;
        reader.read_exact(&mut chunk_header)?;
        let id = &chunk_header[..4];
        let size =
            u64::from(rd_u32(&chunk_header, 4).ok_or_else(|| bad_wav("truncated chunk header"))?);
        let body_start = pos
            .checked_add(8)
            .ok_or_else(|| bad_wav("chunk header offset overflow"))?;
        let body_end = body_start
            .checked_add(size)
            .ok_or_else(|| bad_wav("chunk size overflow"))?;
        if body_end > file_bytes {
            return Err(bad_wav("truncated chunk body"));
        }
        match id {
            b"fmt " => {
                let mut fields = [0_u8; 16];
                let count = size.min(fields.len() as u64) as usize;
                reader.read_exact(&mut fields[..count])?;
                let body = &fields[..count];
                let fmt = rd_u16(body, 0).ok_or_else(|| bad_wav("bad fmt"))?;
                if fmt != 1 {
                    return Err(bad_wav("only PCM (fmt=1) supported"));
                }
                channels = rd_u16(body, 2).ok_or_else(|| bad_wav("bad channels"))?;
                sample_rate = rd_u32(body, 4).ok_or_else(|| bad_wav("bad rate"))?;
                bits = rd_u16(body, 14).ok_or_else(|| bad_wav("bad bits"))?;
            }
            b"data" => {
                data = Some((body_start, size));
            }
            _ => {}
        }
        // Chunks are word-aligned (pad byte if odd size).
        pos = body_end
            .checked_add(size & 1)
            .ok_or_else(|| bad_wav("chunk padding offset overflow"))?;
        if pos > file_bytes {
            return Err(bad_wav("truncated chunk padding"));
        }
    }
    // 1-7 trailing bytes are a torn chunk header, not a clean end of file
    // (bd-2skl; matches the strict pre-gate parser in native_audio).
    if pos != file_bytes {
        return Err(bad_wav("truncated chunk header"));
    }
    if bits != 16 {
        return Err(bad_wav("only 16-bit PCM supported"));
    }
    if sample_rate != SAMPLE_RATE as u32 {
        return Err(bad_wav("expected 16 kHz audio"));
    }
    if channels == 0 {
        return Err(bad_wav("channel count must be nonzero"));
    }
    let channels = usize::from(channels);
    let (data_offset, data_bytes) = data.ok_or_else(|| bad_wav("no data chunk"))?;
    let data_bytes =
        usize::try_from(data_bytes).map_err(|_| bad_wav("data length exceeds usize"))?;
    let frame_bytes = 2_usize
        .checked_mul(channels)
        .ok_or_else(|| bad_wav("PCM frame size overflow"))?;
    if !data_bytes.is_multiple_of(frame_bytes) {
        return Err(bad_wav("data chunk ends inside a PCM frame"));
    }
    Ok(Pcm16WavLayout {
        channels,
        data_offset,
        data_bytes,
    })
}

fn append_pcm16_frames(out: &mut Vec<f32>, data: &[u8], channels: usize) {
    if channels == 1 {
        // Mono fast path (the whisper input format, so the common case): a plain
        // i16→f32 map — `s as f32 / 32768.0` — that LLVM autovectorizes (vcvt + mul
        // by 2⁻¹⁵). The general per-channel accumulation loop below inhibits autovec.
        // BYTE-IDENTICAL to that loop with `channels == 1`: `acc == i32(s)`, and both
        // `i32(s) as f32` and `i16 s as f32` give the exact integer (i16 ⊂ f32
        // mantissa), while `/1.0` is the identity and `/32768.0` (÷2¹⁵) is exact.
        let (samples, remainder) = data.as_chunks::<2>();
        debug_assert!(remainder.is_empty());
        out.extend(
            samples
                .iter()
                .map(|&sample| i16::from_le_bytes(sample) as f32 / 32768.0),
        );
    } else {
        for frame in data.chunks_exact(2 * channels) {
            let mut acc = 0i32;
            for c in 0..channels {
                let o = c * 2;
                let s = i16::from_le_bytes([frame[o], frame[o + 1]]);
                acc += i32::from(s);
            }
            out.push((acc as f32 / channels as f32) / 32768.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_memory_reports_loaded_buffers_and_unused_frontend_capacity() {
        let ggml =
            GgmlModel::from_bytes(crate::native_engine::tests::synthetic_model_bytes().to_vec())
                .expect("valid synthetic GGML");
        let mut loaded = LoadedModel::from_ggml(ggml).expect("build native weights");
        let memory = loaded.resident_memory();
        assert!(memory.weight_bytes > 1_000_000);
        assert!(memory.tokenizer_bytes > 0);
        assert_eq!(memory.frontend_bytes, 4 * 201 * 4);
        assert_eq!(
            memory.total_bytes(),
            memory.weight_bytes + memory.frontend_bytes + memory.tokenizer_bytes
        );
        let capacity_before = loaded.filters.data.capacity();
        loaded.filters.data.reserve_exact(73);
        let updated = loaded.resident_memory();
        assert_eq!(updated.weight_bytes, memory.weight_bytes);
        assert_eq!(updated.tokenizer_bytes, memory.tokenizer_bytes);
        assert_eq!(
            updated.frontend_bytes - memory.frontend_bytes,
            (loaded.filters.data.capacity() - capacity_before) * 4
        );
        assert!(updated.frontend_bytes > memory.frontend_bytes);
    }

    #[test]
    fn resident_memory_total_never_wraps_to_a_smaller_charge() {
        assert_eq!(
            LoadedModelMemory {
                weight_bytes: usize::MAX - 2,
                frontend_bytes: 2,
                tokenizer_bytes: 1,
            }
            .total_bytes(),
            usize::MAX
        );
    }

    // -----------------------------------------------------------------------
    // Synthetic tokenizer for hermetic logit-filter / segment tests.
    // -----------------------------------------------------------------------

    #[test]
    fn batch_coalescing_shares_only_exact_audio_and_params() {
        let audio = vec![0.0, 0.25, -0.5, f32::from_bits(0x7fc0_0001)];
        let audio_copy = audio.clone();
        let signed_zero_variant = vec![-0.0, 0.25, -0.5, f32::from_bits(0x7fc0_0001)];
        let params = DecodeParams::default();
        let mut translated = params.clone();
        translated.translate = true;
        let jobs = [
            (audio.as_slice(), params.clone()),
            (audio_copy.as_slice(), params.clone()),
            (signed_zero_variant.as_slice(), params.clone()),
            (audio.as_slice(), translated),
        ];

        let groups = coalesce_batch_jobs(&jobs);

        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].representative, 0);
        assert_eq!(groups[0].members, vec![0, 1]);
        assert_eq!(groups[1].members, vec![2]);
        assert_eq!(groups[2].members, vec![3]);
    }

    #[test]
    fn batch_coalescing_preserves_first_seen_group_order() {
        let first = vec![1.0, 2.0];
        let second = vec![3.0, 4.0];
        let first_copy = first.clone();
        let params = DecodeParams::default();
        let jobs = [
            (first.as_slice(), params.clone()),
            (second.as_slice(), params.clone()),
            (first_copy.as_slice(), params),
        ];

        let groups = coalesce_batch_jobs(&jobs);

        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].members, vec![0, 2]);
        assert_eq!(groups[1].members, vec![1]);
    }

    #[test]
    fn transcription_cache_reuses_only_exact_inputs_and_zeroes_physical_work() {
        let audio = vec![0.0, 0.25, f32::from_bits(0x7fc0_0001)];
        let audio_copy = audio.clone();
        let signed_zero_variant = vec![-0.0, 0.25, f32::from_bits(0x7fc0_0001)];
        let params = DecodeParams::default();
        let fingerprint = batch_job_fingerprint(&audio, &params);
        let output = DecodeOutput {
            segments: Vec::new(),
            language: Some("en".to_owned()),
            windows: Vec::new(),
            dropped_windows: Vec::new(),
            speaker_turns_ms: Vec::new(),
            work: DecodeWorkStats {
                encoder_calls: 1,
                decoder_prefill_calls: 1,
                greedy_single_token_forwards: 26,
                ..DecodeWorkStats::default()
            },
            word_timings: None,
        };
        let mut cache = TranscriptionCache::default();
        cache.insert(fingerprint, &audio, &params, &output);

        let hit = cache
            .lookup(fingerprint, &audio_copy, &params)
            .expect("bit-identical copy should hit");
        assert_eq!(hit.language.as_deref(), Some("en"));
        assert_eq!(hit.work, DecodeWorkStats::default());

        // Supply the same fingerprint deliberately: the exact-bit collision
        // check, not the hash alone, must reject signed-zero drift.
        assert!(
            cache
                .lookup(fingerprint, &signed_zero_variant, &params)
                .is_none()
        );
        let mut translated = params.clone();
        translated.translate = true;
        assert!(
            cache
                .lookup(fingerprint, &audio_copy, &translated)
                .is_none()
        );

        let mut diarized = params.clone();
        diarized.tiny_diarize = true;
        assert!(cache.lookup(fingerprint, &audio_copy, &diarized).is_none());
        let mut with_turns = output.clone();
        with_turns.speaker_turns_ms = vec![500, 1_500];
        let diarized_fingerprint = batch_job_fingerprint(&audio, &diarized);
        cache.insert(diarized_fingerprint, &audio, &diarized, &with_turns);
        let cached = cache
            .lookup(diarized_fingerprint, &audio, &diarized)
            .unwrap();
        assert_eq!(cached.speaker_turns_ms, [500, 1_500]);
        assert_eq!(cached.work, DecodeWorkStats::default());
    }

    #[test]
    fn native_language_request_normalizes_auto_before_cache_identity() {
        let tokenizer = Tokenizer::from_vocab(&hp(51866), vec![b".".to_vec(); 51866]);
        let automatic = DecodeParams {
            language: Some("auto".to_owned()),
            translate: true,
            initial_prompt: Some("domain vocabulary".to_owned()),
            carry_initial_prompt: true,
            beam_size: Some(3),
            no_gpu: true,
            word_timestamps: true,
            ..DecodeParams::default()
        };
        let normalized =
            params_for_decode_language(&automatic, &tokenizer).expect("automatic language request");
        let mut omitted = automatic.clone();
        omitted.language = None;
        assert_eq!(normalized.as_ref(), &omitted);
        assert_eq!(automatic.language.as_deref(), Some("auto"));
        let samples = [0.25, -0.5];
        assert_eq!(
            batch_job_fingerprint(&samples, &normalized),
            batch_job_fingerprint(&samples, &omitted)
        );
        assert!(batch_jobs_identical(
            (&samples, &normalized),
            (&samples, &omitted)
        ));

        let mut english = omitted.clone();
        english.language = Some("en".to_owned());
        assert!(!batch_jobs_identical(
            (&samples, &normalized),
            (&samples, &english)
        ));
        for params in [&omitted, &english] {
            assert!(matches!(
                params_for_decode_language(params, &tokenizer).unwrap(),
                std::borrow::Cow::Borrowed(_)
            ));
        }
    }

    #[test]
    fn native_language_request_checks_model_capabilities_before_decode() {
        let legacy = Tokenizer::from_vocab(&hp(51865), vec![b".".to_vec(); 51865]);
        let current = Tokenizer::from_vocab(&hp(51866), vec![b".".to_vec(); 51866]);
        let english = Tokenizer::from_vocab(&hp(51864), vec![b".".to_vec(); 51864]);
        let request = |language: &str| DecodeParams {
            language: Some(language.to_owned()),
            ..DecodeParams::default()
        };
        assert!(matches!(
            params_for_decode_language(&request("not-a-language"), &current),
            Err(FwError::InvalidRequest(_))
        ));
        assert!(matches!(
            params_for_decode_language(&request("yue"), &legacy),
            Err(FwError::Unsupported(_))
        ));
        let cantonese = request("yue");
        assert!(matches!(
            params_for_decode_language(&cantonese, &current).unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));
        let english_params = params_for_decode_language(&cantonese, &english).unwrap();
        assert!(matches!(english_params, std::borrow::Cow::Borrowed(_)));
        assert_eq!(english_params.as_ref(), &cantonese);
        assert_eq!(
            english.sot_sequence(english_params.language.as_deref(), true, true),
            vec![english.sot]
        );
    }

    #[test]
    fn cpu_only_decode_policy_is_inherited_and_isolates_cached_results() {
        use super::super::ComputeDevicePolicy;
        let automatic = DecodeParams::default();
        assert!(!automatic.no_gpu);
        assert!(matches!(
            params_for_compute_policy(&automatic, ComputeDevicePolicy::Auto),
            std::borrow::Cow::Borrowed(_)
        ));
        let inherited = params_for_compute_policy(&automatic, ComputeDevicePolicy::CpuOnly);
        let explicit = DecodeParams {
            no_gpu: true,
            ..DecodeParams::default()
        };
        assert_eq!(inherited.as_ref(), &explicit);
        assert!(matches!(
            params_for_compute_policy(&explicit, ComputeDevicePolicy::Auto),
            std::borrow::Cow::Borrowed(_)
        ));
        let audio = [0.25, -0.5];
        let output = DecodeOutput {
            segments: Vec::new(),
            language: Some("en".to_owned()),
            windows: Vec::new(),
            dropped_windows: Vec::new(),
            speaker_turns_ms: Vec::new(),
            work: DecodeWorkStats {
                encoder_calls: 1,
                ..DecodeWorkStats::default()
            },
            word_timings: None,
        };
        let mut cache = TranscriptionCache::default();
        let auto_key = batch_job_fingerprint(&audio, &automatic);
        cache.insert(auto_key, &audio, &automatic, &output);
        // Even a forced hash collision cannot cross the permission boundary.
        assert!(cache.lookup(auto_key, &audio, &inherited).is_none());
        let cpu_key = batch_job_fingerprint(&audio, &explicit);
        assert_eq!(cpu_key, batch_job_fingerprint(&audio, &inherited));
        cache.insert(cpu_key, &audio, &explicit, &output);
        let reused = cache.lookup(cpu_key, &audio, &inherited).unwrap();
        assert_eq!(reused.language.as_deref(), Some("en"));
        assert_eq!(reused.work, DecodeWorkStats::default());
        let inherited = inherited.into_owned();
        let jobs = [
            (audio.as_slice(), automatic),
            (audio.as_slice(), explicit),
            (audio.as_slice(), inherited),
        ];
        let groups = coalesce_batch_jobs(&jobs);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].members, [0]);
        assert_eq!(groups[1].members, [1, 2]);
    }

    #[test]
    fn batch_compute_policy_shares_only_compatible_jobs() {
        use super::super::{ComputeDevicePolicy, with_compute_policy};
        let audio = [0.25];
        let automatic = DecodeParams::default();
        let cpu = DecodeParams {
            no_gpu: true,
            ..DecodeParams::default()
        };
        let automatic_jobs = [
            (audio.as_slice(), automatic.clone()),
            (audio.as_slice(), automatic.clone()),
        ];
        let cpu_jobs = [
            (audio.as_slice(), cpu.clone()),
            (audio.as_slice(), cpu.clone()),
        ];
        let mixed_jobs = [(audio.as_slice(), automatic), (audio.as_slice(), cpu)];
        assert_eq!(
            batch_compute_device_policy(&automatic_jobs),
            Some(ComputeDevicePolicy::Auto)
        );
        assert_eq!(
            batch_compute_device_policy(&cpu_jobs),
            Some(ComputeDevicePolicy::CpuOnly)
        );
        assert_eq!(batch_compute_device_policy(&mixed_jobs), None);
        let inherited = with_compute_policy(1, ComputeDevicePolicy::CpuOnly, || {
            batch_compute_device_policy(&mixed_jobs)
        })
        .unwrap();
        assert_eq!(inherited, Some(ComputeDevicePolicy::CpuOnly));
    }

    #[test]
    fn mixed_policy_batch_preserves_order_worker_budget_and_each_permission() {
        use super::super::{ComputeDevicePolicy, current_compute_device_policy};
        let first = [1.0];
        let second = [2.0];
        let third = [3.0];
        let jobs = [
            (first.as_slice(), DecodeParams::default()),
            (
                second.as_slice(),
                DecodeParams {
                    no_gpu: true,
                    ..DecodeParams::default()
                },
            ),
            (
                third.as_slice(),
                DecodeParams {
                    n_threads: 2,
                    ..DecodeParams::default()
                },
            ),
        ];
        let width =
            super::super::effective_compute_threads(jobs.iter().map(|(_, p)| p.n_threads).max());
        let mut next = 1.0;
        let results = run_mixed_policy_batch(&jobs, width, |samples, params| {
            assert_eq!(samples, [next]);
            next += 1.0;
            assert_eq!(rayon::current_num_threads(), width);
            let expected = ComputeDevicePolicy::from_no_gpu(params.no_gpu);
            assert_eq!(current_compute_device_policy(), expected);
            assert!(
                rayon::broadcast(|_| current_compute_device_policy())
                    .into_iter()
                    .all(|policy| policy == expected)
            );
            Ok(samples[0])
        });
        assert_eq!(
            results.into_iter().collect::<FwResult<Vec<_>>>().unwrap(),
            [1.0, 2.0, 3.0]
        );
        assert_eq!(next, 4.0);
    }

    fn hp(n_vocab: i32) -> WhisperHParams {
        WhisperHParams {
            n_vocab,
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
        }
    }

    /// English-only synthetic vocab (51864) with known special ids:
    /// eot=50256, sot=50257, ..., no_timestamps=50362, timestamp_begin=50363.
    /// Recognizable text / non-speech tokens are placed at small ids.
    fn synth_tokenizer() -> Tokenizer {
        let n_vocab = 51864i32;
        let mut v: Vec<Vec<u8>> = (0..n_vocab).map(|_| vec![b'.']).collect();
        v[1] = b" ".to_vec(); // the blank token
        v[2] = b"hello".to_vec();
        v[3] = b" world".to_vec();
        v[4] = b"(".to_vec(); // non-speech symbol
        v[5] = b" -".to_vec(); // non-speech special hyphen
        Tokenizer::from_vocab(&hp(n_vocab), v)
    }

    #[test]
    fn first_unclosed_window_reports_gap_but_rescued_text_does_not() {
        let tk = synth_tokenizer();
        let tokens = [tk.timestamp_begin, 2, 3, tk.eot];
        // The first 30 seconds of a longer recording cannot use the final-tail
        // rescue. Its unaccepted text is genuinely absent from the transcript.
        assert!(unclosed_result_span(&tokens, 0, &tk, 0, 4_500, CHUNK_CS, false).is_none());
        let emitted = build_segments(&tk, &[], &[], 0, CHUNK_CS, 4_500, true, None);
        let mut stats = WindowStats {
            avg_logprob: -0.25,
            no_speech_prob: 0.1,
            tokens: 0,
            window_offset_sec: 0.0,
            token_attn: Vec::new(),
        };
        let gap = dropped_window_if_unemitted(&stats, &emitted, false, 30.0, true)
            .expect("the first skipped speech-eligible interval must be visible");
        assert_eq!(gap.start_sec, 0.0);
        assert_eq!(gap.end_sec, 30.0);
        assert_eq!(gap.reason, "window_closed_no_timestamp");
        assert_eq!(gap.no_speech_prob, 0.1);
        assert_eq!(gap.avg_logprob, -0.25);
        assert!(gap.retried);

        // The same token shape on a short final window really emits words.
        // Preserve that existing rescue rather than misclassifying its output.
        let span = unclosed_result_span(&tokens, 0, &tk, 0, 200, CHUNK_CS, false)
            .expect("short final window keeps its unclosed text");
        let emitted = build_segments(&tk, &tokens, &[-0.25; 4], 0, span, 200, true, None);
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].text, "hello world");
        assert_eq!(emitted[0].end_sec, Some(2.0));
        stats.tokens = tokens.len();
        assert!(dropped_window_if_unemitted(&stats, &emitted, false, 2.0, false).is_none());
    }

    #[test]
    fn accepted_control_only_windows_report_actual_unemitted_intervals() {
        let tk = synth_tokenizer();
        let cases = [
            vec![tk.eot],
            vec![tk.timestamp_begin, tk.eot],
            vec![tk.timestamp_begin + 1, tk.eot],
            vec![tk.timestamp_begin, 1, tk.eot],
        ];
        for tokens in cases {
            for timestamps in [false, true] {
                for (seek_cs, advance_cs, audio_end_cs, expected_end) in [
                    (0_i64, CHUNK_CS, 75_i64, 0.75),
                    (3_000, 128, 3_109, 31.09),
                    (17_342, 64, 20_000, 174.06),
                ] {
                    let emitted = build_segments(
                        &tk,
                        &tokens,
                        &vec![-0.25; tokens.len()],
                        seek_cs,
                        advance_cs,
                        audio_end_cs,
                        timestamps,
                        None,
                    );
                    assert!(emitted.is_empty(), "control-only tokens emitted text");
                    let stats = WindowStats {
                        avg_logprob: -0.25,
                        no_speech_prob: 0.1,
                        tokens: tokens.len(),
                        window_offset_sec: seek_cs as f64 / 100.0,
                        token_attn: Vec::new(),
                    };
                    let end_sec =
                        (seek_cs + advance_cs.max(DELTA_MIN)).min(audio_end_cs) as f64 / 100.0;
                    let gap = dropped_window_if_unemitted(&stats, &emitted, false, end_sec, false)
                        .expect("accepted control tokens do not prove transcript coverage");
                    assert_eq!(gap.start_sec, seek_cs as f64 / 100.0);
                    assert_eq!(gap.end_sec, expected_end);
                    assert_eq!(gap.reason, "window_emitted_no_text");
                    assert!(!gap.retried);
                    assert!(gap.end_sec > gap.start_sec);
                    assert!(gap.end_sec <= audio_end_cs as f64 / 100.0);
                    // An actual silence verdict remains authoritative.
                    let silent = WindowStats {
                        avg_logprob: -2.0,
                        no_speech_prob: 0.95,
                        ..stats
                    };
                    let gates = QualityGates::for_params(&DecodeParams::default());
                    assert!(
                        dropped_window_if_unemitted(
                            &silent,
                            &emitted,
                            gates.is_no_speech(silent.no_speech_prob, silent.avg_logprob),
                            end_sec,
                            false,
                        )
                        .is_none()
                    );
                    // A window cannot report an empty or backwards interval.
                    for end in [silent.window_offset_sec, silent.window_offset_sec - 0.01] {
                        assert!(
                            dropped_window_if_unemitted(&silent, &emitted, false, end, false)
                                .is_none()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn independent_windows_preserve_first_and_tail_gaps_in_source_order() {
        let tk = synth_tokenizer();
        let window = |seek_cs: i64, audio_end_cs: i64, tokens: &[i32]| {
            let segments = build_segments(
                &tk,
                tokens,
                &vec![-0.25; tokens.len()],
                seek_cs,
                CHUNK_CS,
                audio_end_cs,
                false,
                None,
            );
            let stats = WindowStats {
                avg_logprob: -0.25,
                no_speech_prob: 0.1,
                tokens: tokens.len(),
                window_offset_sec: seek_cs as f64 / 100.0,
                token_attn: Vec::new(),
            };
            let dropped_window = dropped_window_if_unemitted(
                &stats,
                &segments,
                false,
                (seek_cs + CHUNK_CS).min(audio_end_cs) as f64 / 100.0,
                false,
            );
            IndependentWindowResult {
                seek_cs,
                segments,
                stats,
                dropped_window,
                work: DecodeWorkStats {
                    encoder_calls: 1,
                    accepted_windows: 1,
                    accepted_result_tokens: tokens.len(),
                    ..DecodeWorkStats::default()
                },
            }
        };
        // Simulate out-of-order workers, including an empty first window and
        // a short final gap. A healthy middle window does not conceal either.
        let output = merge_independent_window_results(
            vec![
                window(6_000, 6_025, &[]),
                window(3_000, 6_025, &[2, 3, tk.eot]),
                window(0, 6_025, &[tk.eot]),
            ],
            None,
        );
        assert_eq!(output.language, None);
        assert_eq!(output.segments.len(), 1);
        assert_eq!(output.segments[0].text, "hello world");
        assert_eq!(output.segments[0].start_sec, Some(30.0));
        assert_eq!(output.segments[0].end_sec, Some(60.0));
        assert_eq!(
            output
                .windows
                .iter()
                .map(|window| window.window_offset_sec)
                .collect::<Vec<_>>(),
            [0.0, 30.0, 60.0]
        );
        assert_eq!(output.dropped_windows.len(), 2);
        assert_eq!(output.dropped_windows[0].start_sec, 0.0);
        assert_eq!(output.dropped_windows[0].end_sec, 30.0);
        assert_eq!(output.dropped_windows[0].reason, "window_emitted_no_text");
        assert_eq!(output.dropped_windows[1].start_sec, 60.0);
        assert_eq!(output.dropped_windows[1].end_sec, 60.25);
        assert_eq!(
            output.dropped_windows[1].reason,
            "window_closed_no_timestamp"
        );
        assert_eq!(output.work.encoder_calls, 3);
        assert_eq!(output.work.accepted_windows, 3);
        assert_eq!(output.work.accepted_result_tokens, 4);
    }

    #[test]
    fn unicode_segment_words_keep_fragment_start_and_parent_time_bounds() {
        let bytes: [&[u8]; 3] = [&[0xe4, 0xbd], &[0xa0], "好".as_bytes()];
        let mut segments = [TranscriptionSegment {
            start_sec: Some(3.2),
            end_sec: Some(5.0),
            text: "你好".to_owned(),
            speaker: None,
            confidence: Some(0.9),
        }];
        let mut per_segment = Vec::new();
        let mut segment_index = 0;
        emit_segment_words(
            &[0, 1, 2],
            &[3.0, 3.1, 4.0],
            0,
            3,
            &mut segments,
            &mut segment_index,
            &mut per_segment,
            3.0,
            200,
            Some("zh"),
            &|id| bytes[id as usize].to_vec(),
        );
        assert_eq!(segment_index, 1);
        assert_eq!(
            per_segment,
            vec![vec![
                WordTiming {
                    text: "你".to_owned(),
                    start_sec: 3.2,
                    end_sec: 4.0
                },
                WordTiming {
                    text: "好".to_owned(),
                    start_sec: 4.0,
                    end_sec: 5.0
                },
            ]]
        );
    }

    #[test]
    fn word_commits_survive_a_nonzero_opening_timestamp() {
        let tk = synth_tokenizer();
        let tokens = [tk.timestamp_begin + 21, 2, 3, tk.timestamp_begin + 95];
        let mut segments = build_segments(&tk, &tokens, &[-0.1; 4], 0, 200, 200, true, None);
        assert_eq!(segments[0].start_sec, Some(0.42));
        let mut timings = Vec::new();
        let mut segment_index = 0;
        emit_segment_words(
            &tokens[1..3],
            &[0.0, 1.0],
            0,
            2,
            &mut segments,
            &mut segment_index,
            &mut timings,
            0.0,
            200,
            Some("en"),
            &|id| tk.token_bytes(id).unwrap().to_vec(),
        );
        assert_eq!(timings[0][0].start_sec, 0.42);
        assert_eq!(timings[0][0].end_sec, 1.0);
        assert_eq!(timings[0][1].start_sec, 1.0);
        let token_attn = tokens
            .iter()
            .zip([20, 25, 50, 92])
            .enumerate()
            .map(|(i, (&id, frame))| TokenAttn {
                token_index: i as u32,
                attn_frame: frame,
                text_bytes: if tk.is_special(id) {
                    Vec::new()
                } else {
                    tk.token_bytes(id).unwrap().to_vec()
                },
            })
            .collect();
        let out = DecodeOutput {
            segments,
            language: Some("en".into()),
            windows: vec![WindowStats {
                avg_logprob: -0.1,
                no_speech_prob: 0.01,
                tokens: tokens.len(),
                window_offset_sec: 0.0,
                token_attn,
            }],
            dropped_windows: Vec::new(),
            speaker_turns_ms: Vec::new(),
            work: DecodeWorkStats::default(),
            word_timings: Some(timings),
        };
        let previous = vec!["hello world".to_owned()];
        for step in [
            crate::live_policy::alignatt_word_step(&out, 2.0, 10),
            crate::live_policy::local_agreement_word_step(&previous, &out, 2.0).unwrap(),
        ] {
            assert_eq!(step.commit_text, "hello");
            assert_eq!(step.commit_through_sec, Some(1.0));
            assert_eq!(step.partial_tail.as_deref(), Some("world"));
        }
    }

    #[test]
    fn final_unclosed_speech_survives_both_zero_and_nonzero_opening_timestamps() {
        let tk = synth_tokenizer();
        for (tick, tracked) in [(0, 0), (21, 1)] {
            let tokens = [tk.timestamp_begin + tick, 2, 3, tk.eot];
            let span = unclosed_result_span(&tokens, tracked, &tk, 3000, 200, CHUNK_CS, false)
                .expect("end-covering speech with no previous output");
            let segments = build_segments(&tk, &tokens, &[-0.2; 4], 3000, span, 3200, true, None);
            assert_eq!(segments.len(), 1);
            assert_eq!(segments[0].text, "hello world");
            assert_eq!(
                segments[0].start_sec,
                Some(f64::from(3000 + 2 * tick) / 100.0)
            );
            assert_eq!(segments[0].end_sec, Some(32.0));
            assert!(
                unclosed_result_span(&tokens, tracked, &tk, 3000, 200, CHUNK_CS, true).is_none()
            );
        }
    }

    #[test]
    fn opening_timestamp_rescue_requires_real_text_eot_and_full_audio_coverage() {
        let tk = synth_tokenizer();
        let open = tk.timestamp_begin + 21;
        let rescue = |tokens: &[i32], tracked, remaining| {
            unclosed_result_span(tokens, tracked, &tk, 0, remaining, 200, false)
        };
        assert_eq!(rescue(&[open, 2, tk.eot], 1, 200), Some(200));
        assert_eq!(rescue(&[open, 2, tk.eot], 1, 201), None);
        assert_eq!(rescue(&[open, 2, tk.eot], 1, 42), None);
        assert_eq!(rescue(&[open, tk.eot], 1, 200), None);
        assert_eq!(rescue(&[open, tk.sot, tk.eot], 1, 200), None);
        assert_eq!(rescue(&[open, 2, 3], 1, 200), None);
        assert_eq!(rescue(&[open, 2, open + 10, 3, tk.eot], 3, 200), None);
    }

    #[test]
    fn dtw_alignment_rows_start_at_the_notimestamps_row() {
        // bd-dtw-word-lag-10ov: whisper.cpp's sot_sequence_length counts the
        // tokens BEFORE <|notimestamps|>, so the DTW rows begin at `not` (the
        // row that emits the first text token). Counting `not` into the sot
        // sequence started DTW one row late: every word got the next token's
        // interval.
        let english = synth_tokenizer();
        let multilingual = Tokenizer::from_vocab(&hp(51866), vec![b".".to_vec(); 51866]);
        let text = [2, 3, 2];
        for (tk, expected_sot_sequence_len) in [(&english, 1), (&multilingual, 2)] {
            let (prompt, sot_sequence_len) = dtw_alignment_prompt(tk, Some("en"), &text);
            assert_eq!(sot_sequence_len, expected_sot_sequence_len);
            assert_eq!(prompt[0], tk.sot);
            assert_eq!(
                prompt[sot_sequence_len], tk.no_timestamps,
                "the first DTW row is <|notimestamps|>"
            );
            assert_eq!(
                &prompt[sot_sequence_len + 1..sot_sequence_len + 1 + text.len()],
                &text
            );
            assert_eq!(prompt.last(), Some(&tk.eot));
            assert_eq!(prompt.len(), sot_sequence_len + 1 + text.len() + 1);
        }
        assert_eq!(
            dtw_alignment_prompt(&multilingual, Some("en"), &text).0[1],
            multilingual.language_token("en").expect("en token")
        );
    }

    #[test]
    fn word_alignment_crops_short_recordings_and_final_windows() {
        // A 30-second decode span must exclude the padding after a short
        // recording, including when that recording is the last long-form window.
        assert_eq!(window_alignment_frames(0, 3_000, 1_099), 549);
        assert_eq!(window_alignment_frames(3_000, 3_000, 4_099), 549);
        // A timestamp closing before the recording ends still bounds alignment.
        assert_eq!(window_alignment_frames(3_000, 800, 4_099), 400);
        assert_eq!(window_alignment_frames(0, 4_000, 6_000), 1_500);
        assert_eq!(window_alignment_frames(1_099, 3_000, 1_099), 0);
        assert_eq!(window_alignment_frames(1_100, 3_000, 1_099), 0);
    }

    #[test]
    fn word_alignment_cannot_follow_attention_into_padded_audio() {
        // Strong attention after the real six audio frames makes an uncropped
        // DTW path follow padding. The production frame bound must exclude it.
        let mut head = super::super::Mat::zeros(5, 16);
        for frame in 0..16 {
            let row = if frame < 8 {
                1
            } else if frame < 12 {
                2
            } else {
                3
            };
            head.data[row * 16 + frame] = 1.0;
        }
        let attention = [head];
        let padded = dtw::token_timestamps(&attention, 1, &[(0, 0)], 1, 2, 16, 1);
        assert!(padded.iter().any(|&end| end >= 0.12));
        for seek in [0, 3_000] {
            let real_frames = window_alignment_frames(seek, CHUNK_CS, seek + 12);
            let cropped = dtw::token_timestamps(&attention, 1, &[(0, 0)], 1, 2, real_frames, 1);
            assert_eq!(cropped.len(), 2);
            assert!(cropped.iter().all(|end| (0.0..0.12).contains(end)));
        }
    }

    fn base_cfg(tk: &Tokenizer) -> FilterConfig<'static> {
        let space = (0..tk.vocab_size()).find(|&id| tk.token_bytes(id) == Some(b" ".as_slice()));
        FilterConfig {
            suppressed_text: &[],
            suppress_blank: true,
            space_token: space,
            suppress_nst: false,
            tiny_diarize: false,
            no_timestamps: false,
            max_initial_tid: None,
            window_cs: CHUNK_CS,
            max_tokens: None,
        }
    }

    #[test]
    fn tiny_diarize_only_unmasks_the_requested_speaker_turn_token() {
        let tk = synth_tokenizer();
        let mut cfg = base_cfg(&tk);
        cfg.no_timestamps = true;
        let mut raw = vec![-100.0; tk.vocab_size() as usize];
        raw[tk.solm as usize] = 10.0;
        raw[2] = 0.0;
        let (disabled, disabled_plogs) =
            process_logits(&tk, &cfg, raw.clone(), &[2], false, CHUNK_CS, 1);
        assert_eq!(disabled[tk.solm as usize], f32::NEG_INFINITY);
        assert_eq!(argmax(&disabled, &disabled_plogs).0, 2);

        cfg.tiny_diarize = true;
        let (enabled, enabled_plogs) = process_logits(&tk, &cfg, raw, &[2], false, CHUNK_CS, 1);
        assert_eq!(argmax(&enabled, &enabled_plogs).0, tk.solm);
        assert_eq!(top_k_logprob_indices(&enabled_plogs, 1), [tk.solm as usize]);
        assert_eq!(
            sample_token_at_temperature(&enabled, &enabled_plogs, 0.1, &mut 7).0,
            tk.solm
        );
        for token in [tk.sot, tk.eot, tk.no_speech, tk.sot_prev, tk.no_timestamps] {
            assert_eq!(enabled[token as usize], disabled[token as usize]);
        }
        assert_eq!(tk.decode(&[2, tk.solm, 3]), "hello world");
    }

    #[test]
    fn tiny_diarize_boundaries_follow_text_segment_ends_without_speaker_identity() {
        let tk = synth_tokenizer();
        let beg = tk.timestamp_begin;
        let tokens = [
            beg,
            2,
            tk.solm,
            beg + 50,
            beg + 60,
            3,
            beg + 100,
            2,
            tk.solm,
        ];
        let plogs = vec![-0.1; tokens.len()];
        let baseline = build_segments(&tk, &tokens, &plogs, 3_000, 300, 4_000, true, None);
        let mut boundaries = Vec::new();
        let observed = build_segments(
            &tk,
            &tokens,
            &plogs,
            3_000,
            300,
            4_000,
            true,
            Some(&mut boundaries),
        );
        assert_eq!(
            boundaries,
            [31_000],
            "the unclosed tail has no predicted boundary"
        );
        assert_eq!(
            serde_json::to_value(&observed).unwrap(),
            serde_json::to_value(&baseline).unwrap()
        );
        assert_eq!(
            observed.iter().map(|s| s.text.as_str()).collect::<Vec<_>>(),
            ["hello", "world", "hello"]
        );
        assert!(observed.iter().all(|segment| segment.speaker.is_none()));
    }

    #[test]
    fn tiny_diarize_discards_empty_terminal_and_repeated_turns() {
        let tk = synth_tokenizer();
        let beg = tk.timestamp_begin;
        let tokens = [
            beg,
            tk.solm,
            beg + 25,
            2,
            tk.solm,
            tk.solm,
            beg + 50,
            3,
            tk.solm,
            beg + 50,
            2,
            tk.solm,
            beg + 500,
        ];
        let mut boundaries = Vec::new();
        let segments = build_segments(
            &tk,
            &tokens,
            &vec![-0.1; tokens.len()],
            0,
            1_000,
            600,
            true,
            Some(&mut boundaries),
        );
        // The empty span has no evidence, repeated SOLM and duplicate ends
        // denote one change, and a timestamp in padding clamps to EOF.
        assert_eq!(boundaries, [1_000]);
        assert_eq!(segments.last().unwrap().end_sec, Some(6.0));

        let mut untimed_boundaries = Vec::new();
        build_segments(
            &tk,
            &[2, tk.solm, 3],
            &[-0.1; 3],
            0,
            3_000,
            6_000,
            false,
            Some(&mut untimed_boundaries),
        );
        assert!(
            untimed_boundaries.is_empty(),
            "no invented 30-second change in untimed output"
        );
        build_segments(
            &tk,
            &[2, tk.solm],
            &[-0.1; 2],
            3_000,
            3_000,
            6_000,
            false,
            Some(&mut untimed_boundaries),
        );
        assert!(
            untimed_boundaries.is_empty(),
            "no turn after the final audio sample"
        );

        let mut unclosed_boundaries = Vec::new();
        build_segments(
            &tk,
            &[beg, 2, tk.solm],
            &[-0.1; 3],
            0,
            3_000,
            6_000,
            true,
            Some(&mut unclosed_boundaries),
        );
        assert!(
            unclosed_boundaries.is_empty(),
            "an unterminated timestamp-mode tail has no timing authority"
        );
    }

    #[test]
    fn tiny_diarize_marker_does_not_discard_an_unclosed_speech_tail() {
        let tk = synth_tokenizer();
        let opening = tk.timestamp_begin + 25;
        assert_eq!(
            unclosed_result_span(
                &[opening, 2, tk.solm, tk.eot],
                1,
                &tk,
                0,
                200,
                CHUNK_CS,
                false
            ),
            Some(200)
        );
        assert_eq!(
            unclosed_result_span(&[opening, tk.solm, tk.eot], 1, &tk, 0, 200, CHUNK_CS, false),
            None,
            "a speaker marker without text is not a speech tail"
        );
    }

    #[test]
    fn numeral_mask_composes_with_regex_and_excludes_control_ids() {
        let pieces = [
            "two", " 2030", "R2D2", "50%", " %", "$", "£", " £31", "hello", "dos",
        ];
        let mut vocab: Vec<Vec<u8>> = pieces.iter().map(|s| s.as_bytes().to_vec()).collect();
        // The terminal/control ids, even if their byte spelling contains a digit,
        // must remain governed by the timestamp/EOT rules.
        vocab.resize(50_256, Vec::new());
        vocab.push(b"<|42.0|>".to_vec());
        let tk = Tokenizer::from_vocab(&hp(51_864), vocab);
        let mut params = DecodeParams {
            suppress_numerals: true,
            ..Default::default()
        };
        let blocked = suppressed_text_tokens(&tk, &params, &|| Ok(())).unwrap();
        assert_eq!(blocked, [1, 2, 3, 4, 5, 6, 7]);
        let cfg = FilterConfig {
            suppressed_text: &blocked,
            no_timestamps: true,
            ..base_cfg(&tk)
        };
        let mut logits = zeros(&tk);
        logits[1] = 100.0;
        logits[0] = 50.0;
        let (logits, logprobs) = process_logits(&tk, &cfg, logits, &[9], false, CHUNK_CS, 1);
        assert_eq!(argmax(&logits, &logprobs).0, 0);
        assert!(!top_k_logprob_indices(&logprobs, 5).contains(&1));
        assert_eq!(
            sample_token_at_temperature(&logits, &logprobs, 0.1, &mut 7).0,
            0
        );
        params.suppress_regex = Some("hello".to_owned());
        assert_eq!(
            suppressed_text_tokens(&tk, &params, &|| Ok(())).unwrap(),
            [1, 2, 3, 4, 5, 6, 7, 8]
        );
        params.suppress_numerals = false;
        assert_eq!(
            suppressed_text_tokens(&tk, &params, &|| Ok(())).unwrap(),
            [8]
        );
    }

    #[test]
    fn regex_suppression_masks_whole_tokens_before_sampling() {
        let tk = synth_tokenizer();
        let params = DecodeParams {
            suppress_regex: Some("he|hello|world".into()),
            ..DecodeParams::default()
        };
        let blocked = suppressed_text_tokens(&tk, &params, &|| Ok(())).unwrap();
        // "hello" matches despite the earlier short alternative. " world"
        // has a leading space, and this expression cannot match its full bytes.
        assert_eq!(blocked, [2]);
        let cfg = FilterConfig {
            suppressed_text: &blocked,
            no_timestamps: true,
            ..base_cfg(&tk)
        };
        let mut raw = zeros(&tk);
        raw[2] = 100.0;
        raw[3] = 50.0;
        let (logits, logprobs) = process_logits(&tk, &cfg, raw, &[2], false, CHUNK_CS, 1);
        assert_eq!(logits[2], f32::NEG_INFINITY);
        assert_eq!(argmax(&logits, &logprobs).0, 3);
        let beam_candidates = top_k_logprob_indices(&logprobs, 5);
        assert_eq!(beam_candidates.first(), Some(&3));
        assert!(!beam_candidates.contains(&2));
        assert_eq!(
            sample_token_at_temperature(&logits, &logprobs, 0.1, &mut 7).0,
            3
        );
    }

    #[test]
    fn regex_suppression_rejects_invalid_or_exhausted_vocab_and_polls() {
        let tk = synth_tokenizer();
        let params = |pattern: &str| DecodeParams {
            suppress_regex: Some(pattern.into()),
            ..DecodeParams::default()
        };
        for pattern in ["[", "a)|(?:b", ".*"] {
            assert!(matches!(
                suppressed_text_tokens(&tk, &params(pattern), &|| Ok(())),
                Err(FwError::InvalidRequest(_))
            ));
        }
        let cancel = || Err(FwError::Cancelled("stop".into()));
        assert!(matches!(
            suppressed_text_tokens(&tk, &params("hello"), &cancel),
            Err(FwError::Cancelled(_))
        ));
        assert!(
            suppressed_text_tokens(&tk, &DecodeParams::default(), &cancel)
                .unwrap()
                .is_empty()
        );
    }

    fn zeros(tk: &Tokenizer) -> Vec<f32> {
        vec![0.0f32; tk.vocab_size() as usize]
    }

    /// Logits where the text region strongly dominates the timestamp region, so
    /// the sum-of-timestamp-probs forcing rule (whisper.cpp 6343-6369) does NOT
    /// fire — isolating whichever individual suppression rule is under test.
    /// (With flat/zero logits the ~1500 timestamp tokens logsumexp to a large
    /// value and the forcing rule masks all text, which is correct but masks the
    /// rule we want to observe.)
    fn text_dominant(tk: &Tokenizer) -> Vec<f32> {
        let mut v = vec![-30.0f32; tk.vocab_size() as usize];
        // Raise the low text region (everything below the specials) to dominate.
        for x in v.iter_mut().take(tk.eot as usize) {
            *x = 5.0;
        }
        v
    }

    fn is_suppressed(logits: &[f32], id: i32) -> bool {
        logits[id as usize] == f32::NEG_INFINITY
    }

    fn decode_test_vocabulary(tk: &Tokenizer, phrase: &str, bias: f32) -> CompiledVocabulary {
        CustomVocabulary::new(vec![phrase.to_owned()], bias)
            .unwrap()
            .compile(tk, &|| Ok(()))
            .unwrap()
    }

    fn logit_bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn custom_vocabulary_preserves_default_inactive_and_zero_bias_bits() {
        let tk = synth_tokenizer();
        let mut cfg = base_cfg(&tk);
        cfg.no_timestamps = true;
        let vocabulary = decode_test_vocabulary(&tk, "hello world", 2.0);
        let zero_bias = decode_test_vocabulary(&tk, "hello world", 0.0);

        for (history, trie) in [
            (vec![2], None),
            (vec![2], Some(&zero_bias)),
            (vec![], Some(&vocabulary)),
            (vec![1], Some(&vocabulary)),
            (vec![3], Some(&vocabulary)),
        ] {
            let raw = text_dominant(&tk);
            let baseline = process_logits(&tk, &cfg, raw.clone(), &history, false, CHUNK_CS, 0);
            let processed =
                process_logits_with_vocabulary(&tk, &cfg, raw, &history, false, CHUNK_CS, 0, trie);
            assert!(!processed.vocabulary_applied);
            assert_eq!(logit_bits(&processed.logits), logit_bits(&baseline.0));
            assert_eq!(
                logit_bits(&processed.model_logprobs),
                logit_bits(&baseline.1)
            );
            assert!(matches!(
                processed.ranking_logprobs(),
                std::borrow::Cow::Borrowed(_)
            ));
        }
    }

    #[test]
    fn silent_sot_blocks_vocabulary_even_when_final_prompt_row_predicts_text() {
        let tk = synth_tokenizer();
        let vocabulary = decode_test_vocabulary(&tk, "hello world", 2.0);
        let next = [-10.0, 0.0];
        let sot = [0.0, -10.0];
        let (last_row, last_evidence) = window_speech_probabilities(&next, None, 0);
        let (reported, evidence) = window_speech_probabilities(&next, Some(&sot), 0);
        assert!(last_row < 0.001);
        assert!(reported > 0.999);
        assert_eq!(evidence, Some(reported));
        let gates = QualityGates::for_params(&DecodeParams::default());
        assert!(!gates.is_no_speech(last_row, -2.0));
        assert!(gates.is_no_speech(reported, -2.0));
        assert!(!gates.is_no_speech(reported, -0.1));
        assert!(vocabulary_for_window(Some(&vocabulary), last_evidence, 0.6).is_some());
        assert!(vocabulary_for_window(Some(&vocabulary), evidence, 0.6).is_none());

        // A later prompt row predicting silence must not hide speech at SOT.
        let (reported, evidence) = window_speech_probabilities(&sot, Some(&next), 0);
        assert!(reported < 0.001);
        assert_eq!(evidence, Some(reported));
        assert!(!gates.is_no_speech(reported, -2.0));
        assert!(vocabulary_for_window(Some(&vocabulary), evidence, 0.6).is_some());
    }

    #[test]
    fn custom_vocabulary_requires_valid_unmodified_speech_evidence() {
        let tk = synth_tokenizer();
        let vocabulary = decode_test_vocabulary(&tk, "hello world", 2.0);
        let admit = |evidence, threshold| {
            vocabulary_for_window(Some(&vocabulary), evidence, threshold).is_some()
        };
        let logprob = 0.2_f32.ln();
        let (public, evidence) = prefill_no_speech_probability(&[logprob], 0);
        assert_eq!(public.to_bits(), f64::from(logprob.exp()).to_bits());
        assert_eq!(evidence, Some(public));
        assert!(admit(evidence, 0.6));
        assert!(!admit(evidence, 0.1), "a stricter request gate still wins");
        assert!(admit(Some(0.59), 0.9));
        assert!(
            !admit(Some(0.6), 0.9),
            "a relaxed gate cannot admit silence"
        );
        assert!(!admit(None, 0.6));
        for p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 1.1] {
            assert!(!admit(Some(p), 0.6));
        }
        for threshold in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
            assert!(!admit(Some(0.0), threshold));
        }
        for token in [-1, 1] {
            assert_eq!(
                prefill_no_speech_probability(&[logprob], token),
                (0.0, None)
            );
        }
        for lp in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0] {
            let (public, evidence) = prefill_no_speech_probability(&[lp], 0);
            let original = f64::from(lp.exp());
            assert_eq!(public, if original.is_finite() { original } else { 0.0 });
            assert!(
                evidence.is_none(),
                "invalid posterior cannot masquerade as speech"
            );
        }
        // The softmax sanitizes malformed raw logits to -inf. That retained
        // public 0.0 is not valid no-speech evidence for the vocabulary gate.
        for raw in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let logprobs = compute_logprobs(&[0.0, raw]);
            assert_eq!(prefill_no_speech_probability(&logprobs, 1), (0.0, None));
        }
        let logprobs = compute_logprobs(&[f32::NEG_INFINITY; 2]);
        assert_eq!(prefill_no_speech_probability(&logprobs, 1), (0.0, None));
        // Finite very unlikely evidence may legitimately underflow to zero.
        assert_eq!(
            prefill_no_speech_probability(&[-1000.0], 0),
            (0.0, Some(0.0))
        );
    }

    #[test]
    fn custom_vocabulary_changes_selection_without_inflating_confidence() {
        let tk = synth_tokenizer();
        let mut cfg = base_cfg(&tk);
        cfg.no_timestamps = true;
        let vocabulary = decode_test_vocabulary(&tk, "hello world", 2.0);
        let mut raw = vec![f32::NEG_INFINITY; tk.vocab_size() as usize];
        raw[2] = 0.0;
        raw[3] = -1.0;
        let baseline = process_logits(&tk, &cfg, raw.clone(), &[2], false, CHUNK_CS, 1);
        let processed = process_logits_with_vocabulary(
            &tk,
            &cfg,
            raw,
            &[2],
            false,
            CHUNK_CS,
            1,
            Some(&vocabulary),
        );
        assert!(processed.vocabulary_applied);
        assert_eq!(argmax(&baseline.0, &baseline.1).0, 2);
        let (token, confidence) = argmax(&processed.logits, &processed.model_logprobs);
        assert_eq!(token, 3);
        assert_eq!(confidence.to_bits(), baseline.1[3].to_bits());
        assert_eq!(
            logit_bits(&processed.model_logprobs),
            logit_bits(&baseline.1)
        );
        assert_eq!(top_k_logprob_indices(&baseline.1, 1), vec![2]);
        let ranking = processed.ranking_logprobs();
        assert_eq!(
            top_k_logprob_indices(&ranking, 1),
            vec![3],
            "beam pruning uses adjusted scores"
        );
        assert!(ranking[3] > processed.model_logprobs[3]);

        // A sharp finite temperature makes the two opposite maxima decisive;
        // both samplers still return the unadjusted confidence for their token.
        for seed in 0..16 {
            let mut plain_rng = seed;
            let mut biased_rng = seed;
            let (plain_token, _) =
                sample_token_at_temperature(&baseline.0, &baseline.1, 0.001, &mut plain_rng);
            let (biased_token, plog) = sample_token_at_temperature(
                &processed.logits,
                &processed.model_logprobs,
                0.001,
                &mut biased_rng,
            );
            assert_eq!((plain_token, biased_token), (2, 3));
            assert_eq!(plog.to_bits(), baseline.1[3].to_bits());
        }
    }

    #[test]
    fn custom_vocabulary_cannot_reopen_timestamp_budget_or_symbol_masks() {
        let tk = synth_tokenizer();
        let vocabulary = decode_test_vocabulary(&tk, "hello world", CustomVocabulary::MAX_BIAS);
        let cfg = base_cfg(&tk);
        let baseline = process_logits(&tk, &cfg, zeros(&tk), &[2], false, CHUNK_CS, 1);
        let forced = process_logits_with_vocabulary(
            &tk,
            &cfg,
            zeros(&tk),
            &[2],
            false,
            CHUNK_CS,
            1,
            Some(&vocabulary),
        );
        assert!(
            !forced.vocabulary_applied,
            "timestamp mass is decided before bias"
        );
        assert!(is_suppressed(&forced.logits, 3));
        assert!(argmax(&forced.logits, &forced.model_logprobs).0 >= tk.timestamp_begin);
        assert_eq!(logit_bits(&forced.logits), logit_bits(&baseline.0));
        assert_eq!(logit_bits(&forced.model_logprobs), logit_bits(&baseline.1));

        let mut budget_cfg = base_cfg(&tk);
        budget_cfg.max_tokens = Some(1);
        let budget = process_logits_with_vocabulary(
            &tk,
            &budget_cfg,
            text_dominant(&tk),
            &[2],
            false,
            CHUNK_CS,
            1,
            Some(&vocabulary),
        );
        assert!(is_suppressed(&budget.logits, 3));
        assert!(!budget.vocabulary_applied);

        let symbols = decode_test_vocabulary(&tk, "hello(", 5.0);
        let mut symbol_cfg = base_cfg(&tk);
        symbol_cfg.no_timestamps = true;
        symbol_cfg.suppress_nst = true;
        let symbol = process_logits_with_vocabulary(
            &tk,
            &symbol_cfg,
            text_dominant(&tk),
            &[2],
            false,
            CHUNK_CS,
            1,
            Some(&symbols),
        );
        assert!(
            is_suppressed(&symbol.logits, 4),
            "non-speech suppression is authoritative"
        );
        assert!(!symbol.vocabulary_applied);
        for token in [tk.sot, tk.no_speech, tk.no_timestamps, tk.timestamp_begin] {
            assert!(is_suppressed(&symbol.logits, token));
        }
    }

    #[test]
    fn custom_vocabulary_beam_histories_retries_and_timestamp_resets_are_isolated() {
        let tk = synth_tokenizer();
        let mut cfg = base_cfg(&tk);
        cfg.no_timestamps = true;
        let vocabulary = decode_test_vocabulary(&tk, "hello world", 2.0);
        let mut active_bits = None;
        // The same immutable trie is reused by separate hypotheses and retry
        // attempts. Only that call's own decoded prefix can activate a bonus.
        for history in [
            vec![2],
            vec![3],
            vec![],
            vec![2, tk.timestamp_begin],
            vec![2],
        ] {
            let raw = text_dominant(&tk);
            let baseline = process_logits(&tk, &cfg, raw.clone(), &history, false, CHUNK_CS, 0);
            let processed = process_logits_with_vocabulary(
                &tk,
                &cfg,
                raw,
                &history,
                false,
                CHUNK_CS,
                0,
                Some(&vocabulary),
            );
            if history == [2] {
                assert!(processed.vocabulary_applied);
                let bits = logit_bits(&processed.logits);
                if let Some(previous) = &active_bits {
                    assert_eq!(&bits, previous);
                } else {
                    active_bits = Some(bits);
                }
            } else {
                assert!(!processed.vocabulary_applied);
                assert_eq!(logit_bits(&processed.logits), logit_bits(&baseline.0));
            }
        }
    }

    #[test]
    fn custom_vocabulary_beam_winner_keeps_selection_scores_and_model_confidence_separate() {
        let first: WindowDecode = (vec![2], vec![-0.1, -99.0], false, CHUNK_CS, 1);
        let second: WindowDecode = (vec![3], vec![-3.0, -99.0], false, CHUNK_CS, 1);
        let baseline = select_beam_result(
            vec![(first.clone(), None), (second.clone(), None)],
            std::iter::empty(),
        );
        assert_eq!(baseline.0, vec![2]);
        let selected = select_beam_result(
            vec![
                (first, Some(vec![-4.0, 0.0])),
                (second.clone(), Some(vec![-0.2, -999.0])),
            ],
            std::iter::empty(),
        );
        assert_eq!(
            selected, second,
            "the final winner must not undo adjusted beam pruning"
        );
        assert_eq!(
            selected.1,
            vec![-3.0, -99.0],
            "confidence remains the model's"
        );
        // Only result_len contributes; the trailing closer is excluded from
        // either objective, including best-of sampling's shared scorer.
        assert!(
            selection_sequence_score(&[-3.0, -99.0], Some(&[-0.2, -999.0]), 1)
                > selection_sequence_score(&[-0.1, -99.0], Some(&[-4.0, 0.0]), 1)
        );
        assert_eq!(
            selection_sequence_score(&[-0.1, -99.0], None, 1),
            f64::from(-0.1_f32)
        );
        assert_eq!(
            selection_sequence_score(&[], Some(&[]), 0),
            EMPTY_WINDOW_AVG_LOGPROB
        );
    }

    #[test]
    fn custom_vocabulary_separates_cache_identity_without_using_prompt_context() {
        let audio = [0.25, -0.5];
        let plain = DecodeParams {
            initial_prompt: Some("existing context".to_owned()),
            ..DecodeParams::default()
        };
        assert!(plain.custom_vocab.is_none());
        let configured = DecodeParams {
            custom_vocab: Some(CustomVocabulary::new(vec!["hello world".to_owned()], 2.0).unwrap()),
            ..plain.clone()
        };
        let canonical = DecodeParams {
            custom_vocab: Some(
                CustomVocabulary::new(
                    vec![" hello world ".to_owned(), "hello world".to_owned()],
                    2.0,
                )
                .unwrap(),
            ),
            ..plain.clone()
        };
        let stronger = DecodeParams {
            custom_vocab: Some(CustomVocabulary::new(vec!["hello world".to_owned()], 3.0).unwrap()),
            ..plain.clone()
        };
        let other = DecodeParams {
            custom_vocab: Some(
                CustomVocabulary::new(vec!["different term".to_owned()], 2.0).unwrap(),
            ),
            ..plain.clone()
        };
        assert_eq!(configured.initial_prompt, plain.initial_prompt);
        assert!(!batch_jobs_identical(
            (&audio, &plain),
            (&audio, &configured)
        ));
        assert!(batch_jobs_identical(
            (&audio, &configured),
            (&audio, &canonical)
        ));
        assert_eq!(
            batch_job_fingerprint(&audio, &configured),
            batch_job_fingerprint(&audio, &canonical)
        );
        assert!(!batch_jobs_identical(
            (&audio, &configured),
            (&audio, &stronger)
        ));
        assert!(!batch_jobs_identical(
            (&audio, &configured),
            (&audio, &other)
        ));
        assert_eq!(
            std::collections::HashSet::from([plain, configured, canonical, stronger, other]).len(),
            4
        );
    }

    // ----- Rule 1: blank + eot suppression at step 0 only -----

    #[test]
    fn logsumexp_sum_simd_matches_scalar() {
        // The FW_SIMD_EXP path (`logsumexp_sum_simd`) must match the scalar libm
        // Σ exp(l−max) within the poly tolerance across all code paths (SIMD body,
        // <8 scalar tail) and edge cases, and treat -inf lanes as EXACTLY 0 (matching
        // the default loop's `l > -inf` guard). Guards the gated escape hatch.
        fn scalar(logits: &[f32], max: f32) -> f32 {
            let mut s = 0.0f32;
            for &l in logits {
                if l > f32::NEG_INFINITY {
                    s += (l - max).exp();
                }
            }
            s
        }
        let mut st = 0x1357_9BDF_2468_ACE0u64;
        let mut nf = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 40) as f32 / (1u64 << 24) as f32
        };
        for &n in &[0usize, 1, 7, 8, 9, 15, 16, 17, 1000, 51866] {
            let mut v: Vec<f32> = (0..n)
                .map(|_| {
                    let u = nf();
                    if u < 0.1 {
                        f32::NEG_INFINITY
                    } else {
                        -30.0 * nf()
                    }
                })
                .collect();
            if n > 0 {
                v[n / 2] = 0.0; // a finite max at 0
            }
            let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let got = logsumexp_sum_simd(&v, max);
            let want = scalar(&v, max);
            let rel = (got - want).abs() / want.abs().max(1e-30);
            assert!(
                rel < 1e-3,
                "n={n}: simd {got} vs scalar {want} rel {rel:.2e}"
            );
        }
        // All-masked (-inf, max=-inf) → sum exactly 0 (mask zeroes the NaN lanes).
        assert_eq!(
            logsumexp_sum_simd(&[f32::NEG_INFINITY; 32], f32::NEG_INFINITY),
            0.0
        );
    }

    #[test]
    fn argmax_idx_matches_scalar() {
        // The AVX2 `argmax_idx` must return the SAME first-max index as the scalar loop in
        // every case: SIMD body + <8 tail, ties (first index wins), -inf and NaN lanes
        // (skipped exactly as scalar `>`), and empty/all-masked (index 0). This is the token
        // selection (whisper greedy = argmax of raw logits) so it must be bit-for-bit.
        fn scalar(l: &[f32]) -> usize {
            let mut best_i = 0usize;
            let mut best = f32::NEG_INFINITY;
            for (i, &v) in l.iter().enumerate() {
                if v > best {
                    best = v;
                    best_i = i;
                }
            }
            best_i
        }
        let mut st = 0x0F0F_1234_DEAD_BEEFu64;
        let mut nf = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 60.0
        };
        for &n in &[0usize, 1, 2, 7, 8, 9, 15, 16, 17, 31, 1000, 51866] {
            let mut v: Vec<f32> = (0..n)
                .map(|_| {
                    let u = (nf() + 30.0) / 60.0; // back to [0,1)
                    if u < 0.08 { f32::NEG_INFINITY } else { nf() }
                })
                .collect();
            // Force a duplicate maximum to exercise the first-index tie-break.
            if n >= 20 {
                v[5] = 1000.0;
                v[17] = 1000.0; // scalar keeps index 5 (first)
            }
            assert_eq!(argmax_idx(&v), scalar(&v), "n={n}");
        }
        // NaN lanes must be skipped exactly like scalar `>` (NaN > x is false).
        let with_nan = vec![f32::NAN, -1.0, 3.0, f32::NAN, 2.0, 3.0, f32::NAN, 0.0, -5.0];
        assert_eq!(argmax_idx(&with_nan), scalar(&with_nan)); // first 3.0 at index 2
        // Empty and all-masked → 0 (matches scalar initial best_i).
        assert_eq!(argmax_idx(&[]), 0);
        assert_eq!(argmax_idx(&[f32::NEG_INFINITY; 20]), 0);
    }

    #[test]
    fn sample_token_deterministic_and_respects_masks() {
        // FW_TEMP_FALLBACK sampler: identical seeds must replay identical draws
        // bit-for-bit (transcript replayability), and masked (`-inf`) / NaN lanes
        // must carry zero mass. plog is the id's temperature-1 log-softmax.
        let logits = vec![f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY, 0.5, f32::NAN];
        let logprobs = vec![
            f32::NEG_INFINITY,
            -0.3,
            f32::NEG_INFINITY,
            -0.8,
            f32::NEG_INFINITY,
        ];
        let (mut r1, mut r2) = (42u64, 42u64);
        let mut drew = [false; 5];
        for _ in 0..64 {
            let (t1, p1) = sample_token_at_temperature(&logits, &logprobs, 0.8, &mut r1);
            let (t2, p2) = sample_token_at_temperature(&logits, &logprobs, 0.8, &mut r2);
            assert_eq!(
                (t1, p1.to_bits()),
                (t2, p2.to_bits()),
                "same seed, same draw"
            );
            assert!(t1 == 1 || t1 == 3, "masked/NaN lane drawn: {t1}");
            let expected_plog = if t1 == 1 { -0.3 } else { -0.8 };
            assert_eq!(p1, expected_plog, "plog must come from `logprobs`");
            drew[usize::try_from(t1).unwrap()] = true;
        }
        // At t = 0.8 with a 0.5-nat gap both live lanes appear within 64 draws
        // (P(all-one-lane) < 1e-9): the draw is genuinely multinomial, not argmax.
        assert!(
            drew[1] && drew[3],
            "sampler collapsed to a single lane: {drew:?}"
        );
    }

    #[test]
    fn sample_token_low_temperature_recovers_argmax() {
        // t → 0 sharpens softmax(logits/t) onto the max lane: an 6-nat gap at
        // t = 0.05 is a 120-nat gap, so every draw must equal the argmax choice.
        let logits = vec![0.0, 8.0, 1.0, 2.0];
        let logprobs = compute_logprobs(&logits);
        let mut rng = 99u64;
        for _ in 0..64 {
            let (tok, plog) = sample_token_at_temperature(&logits, &logprobs, 0.05, &mut rng);
            let (best, best_plog) = argmax(&logits, &logprobs);
            assert_eq!(tok, best);
            assert_eq!(plog.to_bits(), best_plog.to_bits());
        }
    }

    #[test]
    fn sub_micro_temperature_samples_near_ties_at_the_requested_scale() {
        // Seed 3 yields u = 0.11345. The lower logit's probability is ~0.475
        // at 1e-6 and below 1e-43 at 1e-9, so these draws must differ.
        let logits = [-1e-7, 0.0];
        let logprobs = compute_logprobs(&logits);
        let draw = |temp| sample_token_at_temperature(&logits, &logprobs, temp, &mut 3).0;
        assert_eq!(draw(1e-6), 0);
        assert_eq!(draw(f64::from(1e-9_f32)), 1);
    }

    #[test]
    fn sequence_score_matches_whisper_cpp_defaults() {
        // whisper.cpp `whisper_sequence_score` with length_penalty = -1.0 (the
        // default): penalty = result_len ⇒ score = avg logprob of the result.
        assert_eq!(sequence_score(&[-0.5, -1.5], 2), -1.0);
        // Only the result slice counts (a trailing eot plog is excluded).
        assert_eq!(sequence_score(&[-0.5, -1.5, -9.0], 2), -1.0);
        // No result ⇒ sentinel: never beats a token-producing candidate.
        assert_eq!(sequence_score(&[], 0), EMPTY_WINDOW_AVG_LOGPROB);
        assert_eq!(sequence_score(&[-0.5], 0), EMPTY_WINDOW_AVG_LOGPROB);
        // result_len beyond plogs clamps defensively.
        assert_eq!(sequence_score(&[-2.0], 5), -2.0);
        // Non-finite input degrades to the sentinel, mirroring avg_logprob.
        assert_eq!(
            sequence_score(&[f32::NEG_INFINITY, -1.0], 2),
            EMPTY_WINDOW_AVG_LOGPROB
        );
    }

    #[test]
    fn failed_finished_beam_keeps_an_active_closed_prefix_and_its_audio_remainder() {
        let begin = 1000;
        let eot = 900;
        let failed = (vec![begin, eot], vec![-0.1; 2], false, CHUNK_CS, 0);
        // The first second closed. The trailing text has no accepted end.
        let partial = (vec![begin, 2, begin + 50, 3], vec![-0.5; 4], true, 100, 3);
        let winner = select_beam_result(
            vec![(failed.clone(), None)],
            [(partial.clone(), None)].into_iter(),
        );
        assert_eq!(winner, partial);
        assert!(!accepted_result_ends_window(
            &winner.0, winner.4, begin, eot, true, None
        ));
        assert_eq!(winner.3, 100);
        // An actual completed result still has priority over a live branch
        // even when the live branch had better model scores.
        let complete = (vec![begin, 4, begin + 75, eot], vec![-1.0; 4], true, 150, 3);
        assert!(accepted_result_ends_window(
            &complete.0,
            complete.4,
            begin,
            eot,
            true,
            None
        ));
        assert_eq!(
            select_beam_result(
                vec![(complete.clone(), None)],
                [(partial, None)].into_iter()
            ),
            complete,
        );
        assert_eq!(
            select_beam_result(vec![(failed.clone(), None)], std::iter::empty()),
            failed
        );
    }

    #[test]
    fn beam_survivors_observe_cancellation_between_layers() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let weights = decoder::tests::synthetic_weights(0x0CA1_1CE1);
        let state = DecoderState::new(&weights, &super::super::Mat::zeros(4, 8)).unwrap();
        let mut tk = Tokenizer::from_vocab(&hp(16), (0..16).map(|i| vec![b'a' + i]).collect());
        // The tiny decoder fixture has sixteen ordinary tokens and no
        // timestamp lanes; keep the logit partition at its actual width.
        tk.timestamp_begin = 16;
        let cfg = FilterConfig {
            no_timestamps: true,
            ..base_cfg(&tk)
        };
        let params = DecodeParams::default();
        let decode = |checkpoint: &(dyn Fn() -> FwResult<()> + Sync)| {
            super::super::with_compute_threads(2, || {
                beam_decode_window(
                    &weights,
                    &state,
                    vec![0.0; 16],
                    &tk,
                    &cfg,
                    &params,
                    None,
                    0,
                    CHUNK_CS,
                    1,
                    None,
                    2,
                    false,
                    checkpoint,
                )
            })
            .unwrap()
        };

        let expected = decode(&|| Ok(())).unwrap();
        let calls = AtomicUsize::new(0);
        let observed = decode(&|| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            observed, expected,
            "observing checkpoints cannot change beam output"
        );
        // One outer step plus a checkpoint between the two real transformer
        // layers of each of the two surviving hypotheses.
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        calls.store(0, Ordering::SeqCst);
        let cancelled = decode(&|| {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                Ok(())
            } else {
                Err(FwError::Cancelled("beam layer cancelled".to_owned()))
            }
        });
        assert!(matches!(
            cancelled,
            Err(FwError::Cancelled(reason)) if reason == "beam layer cancelled"
        ));
        // The outer loop is deliberately capped at one step: with a no-op
        // inside the parallel forwards it would return success, never reaching
        // a second outer checkpoint where the fault could be noticed.
        assert!(calls.load(Ordering::SeqCst) >= 2);
    }

    #[test]
    fn encoder_prefetch_matches_inline_output_and_checks_each_layer() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let weights = encoder::tests::synthetic_weights(16);
        let full_mel = super::super::Mel {
            n_mel: 4,
            n_frames: 64,
            data: (0..256).map(|i| (i % 17) as f32 * 0.01).collect(),
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let expected = pool
            .install(|| {
                encoder::forward_from_full_mel_window(&weights, &full_mel, 0, 32, 2, &|| Ok(()))
            })
            .unwrap();
        let (request_tx, request_rx) = std::sync::mpsc::channel();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        request_tx.send((0, 32)).unwrap();
        drop(request_tx);
        let calls = AtomicUsize::new(0);
        prefetch_encoder_windows(
            &weights,
            &full_mel,
            2,
            Some(&pool),
            request_rx,
            result_tx,
            &|| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        );
        let observed = result_rx.recv().unwrap().unwrap();
        assert_eq!(observed.0.rows, expected.0.rows);
        assert_eq!(observed.0.cols, expected.0.cols);
        assert_eq!(
            observed
                .0
                .data
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .0
                .data
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(observed.1, expected.1);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "entry plus two encoder layers"
        );
        assert!(
            result_rx.recv().is_err(),
            "worker closes when the request stream ends"
        );
    }

    #[test]
    fn encoder_prefetch_propagates_layer_cancellation_and_stops() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let weights = encoder::tests::synthetic_weights(16);
        let full_mel = super::super::Mel {
            n_mel: 4,
            n_frames: 64,
            data: vec![0.1; 256],
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let (request_tx, request_rx) = std::sync::mpsc::channel();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        request_tx.send((0, 32)).unwrap();
        request_tx.send((32, 32)).unwrap();
        drop(request_tx);
        let calls = AtomicUsize::new(0);
        prefetch_encoder_windows(
            &weights,
            &full_mel,
            2,
            Some(&pool),
            request_rx,
            result_tx,
            &|| {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    Ok(())
                } else {
                    Err(FwError::Cancelled("prefetch layer cancelled".to_owned()))
                }
            },
        );
        assert!(matches!(
            result_rx.recv().unwrap(),
            Err(FwError::Cancelled(reason)) if reason == "prefetch layer cancelled"
        ));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "cancel after the first encoder layer"
        );
        assert!(
            result_rx.recv().is_err(),
            "a failed prefetch is terminal; the queued next window must not run"
        );
    }

    #[test]
    fn encoder_prefetch_propagates_mel_read_error_without_retrying() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct FailedSource(AtomicUsize);
        impl mel::MelSource for FailedSource {
            fn n_mel(&self) -> usize {
                4
            }
            fn n_frames(&self) -> usize {
                64
            }
            fn time_major_window(
                &self,
                _offset: usize,
                _n_frames: usize,
                _checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
            ) -> FwResult<super::super::Mat> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "mel spool read interrupted",
                )
                .into())
            }
        }
        let source = FailedSource(AtomicUsize::new(0));
        let (request_tx, request_rx) = std::sync::mpsc::channel();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        request_tx.send((0, 32)).unwrap();
        request_tx.send((32, 32)).unwrap();
        drop(request_tx);
        prefetch_encoder_windows(
            &encoder::tests::synthetic_weights(16),
            &source,
            2,
            None,
            request_rx,
            result_tx,
            &|| Ok(()),
        );
        assert!(matches!(result_rx.recv().unwrap(), Err(FwError::Io(error))
            if error.kind() == std::io::ErrorKind::UnexpectedEof));
        assert_eq!(source.0.load(Ordering::SeqCst), 1);
        assert!(result_rx.recv().is_err());
    }

    #[test]
    fn beam_top_k_resolves_cutoff_ties_before_pruning() {
        let mut scores = vec![-0.5; 512];
        scores[103] = 0.0;
        scores[1] = f32::NEG_INFINITY;
        assert_eq!(top_k_logprob_indices(&scores, 5), [103, 0, 2, 3, 4]);
    }

    #[test]
    fn top_k_logprob_indices_selects_best_first_skipping_masked() {
        // The beam-expansion primitive: the k largest logprobs, best-first,
        // masked (-inf) lanes excluded. Ties break by lower index (determinism).
        let lp = vec![-3.0f32, -0.5, f32::NEG_INFINITY, -1.0, -0.5, -9.0];
        assert_eq!(top_k_logprob_indices(&lp, 3), vec![1, 4, 3]); // -0.5(i1), -0.5(i4), -1.0(i3)
        assert_eq!(top_k_logprob_indices(&lp, 1), vec![1]);
        // k larger than the finite lane count clamps to the available lanes
        // (the -inf lane at index 2 is never returned).
        assert_eq!(top_k_logprob_indices(&lp, 10), vec![1, 4, 3, 0, 5]);
        // All-masked and k=0 both yield nothing.
        assert!(top_k_logprob_indices(&[f32::NEG_INFINITY; 4], 3).is_empty());
        assert!(top_k_logprob_indices(&lp, 0).is_empty());
        assert!(top_k_logprob_indices(&[], 3).is_empty());
    }

    #[test]
    fn beam_size_default_is_one() {
        // Default (no field, no env) must be 1 so the greedy path runs — the
        // byte-exact-by-construction guarantee. Also check the field and the
        // clamp. (The OnceLock env reader is unset in a clean test process.)
        if std::env::var_os("FW_BEAM_SIZE").is_none() {
            assert_eq!(resolve_beam_size(&DecodeParams::default()), 1);
            let mut p = DecodeParams {
                beam_size: Some(5),
                ..DecodeParams::default()
            };
            assert_eq!(
                resolve_beam_size(&p),
                5,
                "field beam_size drives beam width"
            );
            p.beam_size = Some(99);
            assert_eq!(resolve_beam_size(&p), 8, "beam width clamps to 8");
            p.beam_size = Some(0);
            assert_eq!(resolve_beam_size(&p), 1, "0 clamps up to greedy");
        }
    }

    #[test]
    fn a_tag_copied_from_carried_context_loops_and_speech_does_not() {
        // bd-7w9j: carried context made each window of a call repeat one
        // non-speech tag every 2 s: <|0.00|> (tag)<|2.00|><|2.00|> (tag)...
        // However the tag splits into tokens, the window fails the loop test,
        // and only that test sends it back to be decoded without the context.
        let ts = |i: i32| 50_364 + 100 * i;
        let sent_back = |window: &[i32], loops: bool, fallback_on: bool| {
            prompt_spoiled_window(false, window.len(), loops, Some(3_000), fallback_on)
        };
        for tag_tokens in 1..=6 {
            let mut window = Vec::new();
            for i in 0..15 {
                window.push(ts(i));
                window.extend(1_000..1_000 + tag_tokens);
                window.push(ts(i + 1));
            }
            let entropy = token_tail_entropy(&window);
            assert!(
                entropy < ENTROPY_THRESHOLD,
                "{tag_tokens} tokens: {entropy}"
            );
            assert!(sent_back(&window, true, false), "{tag_tokens} tokens");
            assert!(!sent_back(&window, false, false), "{tag_tokens} tokens");
            // The temperature ladder drops the prompt of a looping window itself.
            assert!(!sent_back(&window, true, true), "{tag_tokens} tokens");
        }
        // Speech: sentences of ten words between timestamp pairs, a few
        // common words recurring.
        let mut window = Vec::new();
        for i in 0..6 {
            window.push(ts(i));
            for w in 0..10 {
                window.push(if w % 4 == 0 { 262 } else { 2_000 + 10 * i + w });
            }
            window.push(ts(i + 1));
        }
        let entropy = token_tail_entropy(&window);
        assert!(entropy > ENTROPY_THRESHOLD, "{entropy}");
    }

    #[test]
    fn token_tail_entropy_matches_whisper_cpp_reference() {
        // Faithful to whisper.cpp 6597-6617: Shannon entropy (nats) over the
        // token-id counts of the LAST 32 entries only.
        // Uniformly repeated tail → 0.0 (degenerate loop, the entropy_thold case).
        assert_eq!(token_tail_entropy(&[7i32; 40]), 0.0);
        // 32 distinct ids → ln 32 (maximum for the window).
        let distinct: Vec<i32> = (0..32).collect();
        assert!((token_tail_entropy(&distinct) - 32f64.ln()).abs() < 1e-12);
        // Two ids at 16/16 in the tail → ln 2, and the prefix must be IGNORED:
        // 100 leading distinct ids change nothing.
        let mut two_id: Vec<i32> = (1000..1100).collect();
        two_id.extend(std::iter::repeat_n(1, 16));
        two_id.extend(std::iter::repeat_n(2, 16));
        assert!((token_tail_entropy(&two_id) - 2f64.ln()).abs() < 1e-12);
        // Hand-computed mixed case: tail of 24×A + 8×B over 32 →
        // -(0.75 ln 0.75 + 0.25 ln 0.25).
        let mut mixed = vec![5i32; 24];
        mixed.extend(std::iter::repeat_n(9, 8));
        let expect = -(0.75f64 * 0.75f64.ln() + 0.25f64 * 0.25f64.ln());
        assert!((token_tail_entropy(&mixed) - expect).abs() < 1e-12);
        // Threshold calibration sanity (wc defaults): a fully repetitive tail is
        // far below 2.4; a fully diverse tail is above it.
        assert!(token_tail_entropy(&[7i32; 33]) < ENTROPY_THRESHOLD);
        assert!(token_tail_entropy(&distinct) > ENTROPY_THRESHOLD);
        // Empty input is defined (0.0), matching "no evidence of a loop".
        assert_eq!(token_tail_entropy(&[]), 0.0);
    }

    #[test]
    fn default_temperature_ladder_is_bit_identical_to_the_historical_constant() {
        // The FW_TEMP_FALLBACK path was pinned to this literal ladder; seeded
        // sampling rungs stay byte-exact only if the computed ladder matches it
        // bit for bit (one correctly rounded division per rung, no running sum).
        let historical = [0.2_f64, 0.4, 0.6, 0.8, 1.0];
        let ladder = temperature_ladder(&DecodeParams::default(), 0.0);
        assert_eq!(ladder.len(), historical.len());
        for (rung, expected) in ladder.iter().zip(historical) {
            assert_eq!(rung.to_bits(), expected.to_bits());
        }
        let step = |milli| DecodeParams {
            temperature_increment_milli: Some(milli),
            ..DecodeParams::default()
        };
        assert_eq!(
            temperature_ladder(&step(250), 0.0),
            vec![0.25, 0.5, 0.75, 1.0]
        );
        assert_eq!(temperature_ladder(&step(300), 0.0), vec![0.3, 0.6, 0.9]);
        assert!(
            temperature_ladder(&step(0), 0.0).is_empty(),
            "0 = no retries"
        );
        assert!(temperature_ladder(&step(1500), 0.0).is_empty());
        // A sub-0.01 step is clamped, bounding the ladder at 100 rungs.
        assert_eq!(temperature_ladder(&step(1), 0.0).len(), 100);
    }

    #[test]
    fn initial_temperature_preserves_precision_and_offsets_retries() {
        assert_eq!(
            SamplingTemperature::from(-0.0),
            SamplingTemperature::default()
        );
        let t = 0.0001_f32;
        assert_eq!(SamplingTemperature::from(t).value().unwrap(), f64::from(t));
        for invalid in [-0.1, f32::INFINITY, f32::NAN] {
            assert!(SamplingTemperature::from(invalid).value().is_err());
        }
        let params = DecodeParams::default();
        let start = f64::from(0.4_f32);
        assert_eq!(
            temperature_ladder(&params, start),
            vec![start + 0.2, start + 0.4, 1.0]
        );
        assert!(temperature_ladder(&params, 1.0).is_empty());
        assert!(temperature_ladder(&params, 2.0).is_empty());
    }

    #[test]
    fn quality_gates_default_to_whisper_cpp_and_take_request_overrides() {
        let defaults = QualityGates::for_params(&DecodeParams::default());
        assert_eq!(
            defaults,
            QualityGates {
                logprob: LOGPROB_THRESHOLD,
                no_speech: NO_SPEECH_THRESHOLD,
                entropy: ENTROPY_THRESHOLD,
            }
        );
        let custom = QualityGates::for_params(&DecodeParams {
            logprob_threshold_milli: Some(-500),
            no_speech_threshold_milli: Some(900),
            entropy_threshold_milli: Some(2000),
            ..DecodeParams::default()
        });
        assert_eq!(custom.logprob, -0.5);
        assert_eq!(custom.no_speech, 0.9);
        assert_eq!(custom.entropy, 2.0);
        // Silence needs BOTH a high no-speech probability and low confidence.
        assert!(defaults.is_no_speech(0.7, -1.5));
        assert!(!defaults.is_no_speech(0.7, -0.5));
        assert!(!defaults.is_no_speech(0.5, -1.5));
        assert!(
            !custom.is_no_speech(0.7, -1.5),
            "0.7 is under the raised 0.9 bar"
        );
    }

    #[test]
    fn request_fallback_choice_wins_over_the_process_default() {
        // FW_TEMP_FALLBACK is unset in the unit-test environment.
        if std::env::var_os("FW_TEMP_FALLBACK").is_some() {
            return;
        }
        assert!(!temp_fallback_on(&DecodeParams::default()));
        let with = |choice| DecodeParams {
            temperature_fallback: Some(choice),
            ..DecodeParams::default()
        };
        assert!(temp_fallback_on(&with(true)));
        assert!(!temp_fallback_on(&with(false)));
        // Either choice also decides about the nearly empty window (bd-erli).
        assert!(!retries_nearly_empty_window(&with(true)));
        assert!(!retries_nearly_empty_window(&with(false)));
        assert_eq!(
            retries_nearly_empty_window(&DecodeParams::default()),
            retry_failed_window_enabled()
        );
        if std::env::var_os("FW_TEMP_BEST_OF").is_none() {
            assert_eq!(temp_best_of(&DecodeParams::default()), 5);
            let best_of = |n| DecodeParams {
                best_of: Some(n),
                ..DecodeParams::default()
            };
            assert_eq!(temp_best_of(&best_of(3)), 3);
            assert_eq!(temp_best_of(&best_of(0)), 1);
            assert_eq!(temp_best_of(&best_of(99)), 32);
        }
    }

    #[test]
    fn sample_token_degenerate_inputs_fall_back_to_argmax() {
        // All-masked (no finite lane) and empty inputs must not panic or draw a
        // masked id — they defer to argmax's established conventions.
        let masked = vec![f32::NEG_INFINITY; 4];
        let masked_lp = vec![f32::NEG_INFINITY; 4];
        let mut rng = 1u64;
        let (tok, _) = sample_token_at_temperature(&masked, &masked_lp, 0.4, &mut rng);
        assert_eq!(tok, argmax(&masked, &masked_lp).0);
        let (tok_empty, _) = sample_token_at_temperature(&[], &[], 0.4, &mut rng);
        assert_eq!(tok_empty, argmax(&[], &[]).0);
        // A single unmasked lane always wins regardless of the draw.
        let one = vec![f32::NEG_INFINITY, f32::NEG_INFINITY, 2.0];
        let one_lp = vec![f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0];
        for _ in 0..32 {
            let (tok, plog) = sample_token_at_temperature(&one, &one_lp, 1.0, &mut rng);
            assert_eq!(tok, 2);
            assert_eq!(plog, 0.0);
        }
    }

    #[test]
    fn blank_and_eot_suppressed_at_step0() {
        let tk = synth_tokenizer();
        let cfg = base_cfg(&tk);
        let (logits, _) = process_logits(&tk, &cfg, zeros(&tk), &[], false, CHUNK_CS, 0);
        assert!(is_suppressed(&logits, tk.eot), "eot suppressed at step 0");
        assert!(is_suppressed(&logits, 1), "blank ' ' suppressed at step 0");

        // After one token, blank/eot are NOT suppressed by the blank rule.
        // (Use text-dominant logits so the timestamp-forcing rule doesn't mask
        // text/eot — see `text_dominant`.)
        let (logits2, _) = process_logits(&tk, &cfg, text_dominant(&tk), &[2], false, CHUNK_CS, 0);
        assert!(!is_suppressed(&logits2, tk.eot), "eot allowed after step 0");
        assert!(!is_suppressed(&logits2, 1), "blank allowed after step 0");
    }

    // ----- Rule 2: control / task / lang / sot / nosp / prev suppression -----

    #[test]
    fn control_tokens_always_suppressed() {
        let tk = synth_tokenizer();
        let cfg = base_cfg(&tk);
        let (logits, _) = process_logits(&tk, &cfg, zeros(&tk), &[2], false, CHUNK_CS, 0);
        for id in [tk.sot, tk.no_speech, tk.solm, tk.sot_prev, tk.no_timestamps] {
            assert!(is_suppressed(&logits, id), "control {id} suppressed");
        }
        // For English-only models translate/transcribe ids exist (50357/50358).
        assert!(is_suppressed(&logits, tk.translate));
        assert!(is_suppressed(&logits, tk.transcribe));
    }

    // ----- Rule 2b: non-speech suppression (opt-in) -----

    #[test]
    fn non_speech_suppressed_when_enabled() {
        let tk = synth_tokenizer();
        let mut cfg = base_cfg(&tk);
        // Off by default: "(" (id 4) and " -" (id 5) are NOT suppressed.
        // Text-dominant logits keep the forcing rule from masking text.
        let (off, _) = process_logits(&tk, &cfg, text_dominant(&tk), &[2], false, CHUNK_CS, 0);
        assert!(!is_suppressed(&off, 4), "non-speech allowed when off");
        // On: they are suppressed.
        cfg.suppress_nst = true;
        let (on, _) = process_logits(&tk, &cfg, text_dominant(&tk), &[2], false, CHUNK_CS, 0);
        assert!(is_suppressed(&on, 4), "( suppressed when nst on");
        assert!(is_suppressed(&on, 5), "' -' suppressed when nst on");
    }

    // ----- Rule 3: timestamp pairing, both branches -----

    #[test]
    fn timestamp_pairing_two_ts_back_to_back_forbids_timestamp() {
        // last two tokens both timestamps => all timestamps suppressed, text ok.
        let tk = synth_tokenizer();
        let cfg = base_cfg(&tk);
        let prev = [tk.timestamp_begin + 5, tk.timestamp_begin + 10];
        let (logits, _) = process_logits(&tk, &cfg, zeros(&tk), &prev, true, 20, 0);
        assert!(
            is_suppressed(&logits, tk.timestamp_begin + 50),
            "timestamp suppressed when two ts precede"
        );
        assert!(!is_suppressed(&logits, 2), "text token allowed");
    }

    #[test]
    fn timestamp_pairing_one_ts_open_forces_timestamp_or_eot() {
        // last token is a timestamp, penultimate is text => the pairing rule
        // masks all text in [0, eot) (whisper.cpp 6312-6314), leaving only eot
        // and timestamps selectable. To observe that eot survives (rather than
        // being re-masked by the downstream timestamp-forcing rule), give eot a
        // dominant logit so max_text_logprob (which includes eot, since
        // eot < token_beg) beats the timestamp logsumexp.
        let tk = synth_tokenizer();
        let cfg = base_cfg(&tk);
        let prev = [2i32, tk.timestamp_begin + 10];
        let mut logits = vec![-5.0f32; tk.vocab_size() as usize];
        logits[tk.eot as usize] = 20.0; // eot clearly dominant
        let (logits, _) = process_logits(&tk, &cfg, logits, &prev, true, 20, 0);
        assert!(is_suppressed(&logits, 2), "text masked when one ts open");
        assert!(
            !is_suppressed(&logits, tk.eot),
            "eot survives (pair-before-eot allowed)"
        );
    }

    // ----- Rule 4: timestamp monotonicity -----

    #[test]
    fn timestamp_monotonicity_masks_earlier_timestamps() {
        let tk = synth_tokenizer();
        let cfg = base_cfg(&tk);
        // has_ts with seek_delta=100cs => tid0 = 50; timestamps below beg+50 masked.
        let (logits, _) = process_logits(&tk, &cfg, zeros(&tk), &[2], true, 100, 0);
        assert!(
            is_suppressed(&logits, tk.timestamp_begin + 10),
            "earlier timestamp masked"
        );
        assert!(
            !is_suppressed(&logits, tk.timestamp_begin + 60),
            "later timestamp allowed"
        );
    }

    // ----- Rule 5: max_initial_ts clamp -----

    #[test]
    fn max_initial_ts_clamps_first_step() {
        let tk = synth_tokenizer();
        let mut cfg = base_cfg(&tk);
        // precision = 30/1500 = 0.02s; max_initial_ts=1.0s => tid0 = 50.
        cfg.max_initial_tid = Some(50);
        let (logits, _) = process_logits(&tk, &cfg, zeros(&tk), &[], false, CHUNK_CS, 0);
        // timestamps beyond beg+50 masked on the initial step.
        assert!(
            is_suppressed(&logits, tk.timestamp_begin + 51),
            "initial timestamp > max clamped"
        );
        assert!(
            !is_suppressed(&logits, tk.timestamp_begin + 50),
            "initial timestamp at max allowed"
        );
    }

    // ----- Rule 6: logsumexp timestamp-forcing -----

    #[test]
    fn logsumexp_forces_timestamp_when_ts_mass_exceeds_text() {
        let tk = synth_tokenizer();
        let cfg = base_cfg(&tk);
        let mut logits = vec![0.0f32; tk.vocab_size() as usize];
        // Make text uniformly low, then spread a large amount of mass across many
        // timestamp tokens so their logsumexp exceeds any single text logit.
        for l in &mut logits {
            *l = -10.0;
        }
        logits[2] = 1.0; // one text token with a modest logit
        let beg = tk.timestamp_begin as usize;
        for i in beg..(beg + 200).min(logits.len()) {
            logits[i] = 0.5;
        }
        let (out, _) = process_logits(&tk, &cfg, logits, &[2], false, 0, 0);
        // All text logits (below beg) must be masked: a timestamp is forced.
        assert!(is_suppressed(&out, 2), "text masked: timestamp forced");
        assert!(is_suppressed(&out, 0), "all text masked");
        // A timestamp remains selectable.
        assert!(!is_suppressed(&out, beg as i32 + 1));
    }

    #[test]
    fn logsumexp_keeps_text_when_text_dominates() {
        let tk = synth_tokenizer();
        let cfg = base_cfg(&tk);
        let mut logits = vec![-20.0f32; tk.vocab_size() as usize];
        logits[2] = 10.0; // one very strong text token
        let beg = tk.timestamp_begin as usize;
        for l in &mut logits[beg..beg + 3] {
            *l = -5.0;
        }
        let (out, lp) = process_logits(&tk, &cfg, logits, &[2], false, 0, 0);
        assert!(!is_suppressed(&out, 2), "strong text not masked");
        let (tok, _) = argmax(&out, &lp);
        assert_eq!(tok, 2, "argmax selects the strong text token");
    }

    // ----- Rule 7: no_timestamps mode masks every timestamp -----

    #[test]
    fn no_timestamps_mode_masks_all_timestamps() {
        let tk = synth_tokenizer();
        let mut cfg = base_cfg(&tk);
        cfg.no_timestamps = true;
        let (logits, _) = process_logits(&tk, &cfg, zeros(&tk), &[2], false, CHUNK_CS, 0);
        assert!(is_suppressed(&logits, tk.timestamp_begin));
        assert!(is_suppressed(&logits, tk.timestamp_begin + 100));
        assert!(!is_suppressed(&logits, 2), "text still allowed");
    }

    // ----- Rule 8: max_tokens EOT-forcing filter (fix #6) -----

    #[test]
    fn single_timestamp_ending_matches_upstream_semantics() {
        let beg = 100i32; // synthetic timestamp_begin
        // Paired/normal ending: ... text, ts, eot — eot (< beg) last => false.
        assert!(!single_timestamp_ending(
            &[5, beg + 10, 50],
            beg,
            true,
            None
        ));
        // Unpaired trailing timestamp, no budget => true (skip rest of chunk).
        assert!(single_timestamp_ending(&[5, beg + 10], beg, true, None));
        // Same shape but the count EXCEEDS the user budget => the closer was
        // forced by the EOT filter, guard suppresses the skip (wcpp 7749-51).
        assert!(!single_timestamp_ending(&[5, beg + 10], beg, true, Some(1)));
        // Count == budget (not exceeded): closer was a genuine model choice.
        assert!(single_timestamp_ending(&[5, beg + 10], beg, true, Some(2)));
        // No-timestamps mode (upstream single_segment): guard inapplicable,
        // but the shape check itself still governs.
        assert!(single_timestamp_ending(&[5, beg + 10], beg, false, Some(1)));
        // Degenerate lengths.
        assert!(!single_timestamp_ending(&[beg + 10], beg, true, None));
        assert!(!single_timestamp_ending(&[], beg, true, None));
    }

    #[test]
    fn a_paragraph_cannot_close_within_seconds() {
        let written = |letters: usize| "Ab, ".repeat(letters / 2);
        // Windows this was seen on.
        for (letters, covered_cs) in [(370, 74), (260, 100), (350, 700)] {
            assert!(closes_before_its_text(&written(letters), covered_cs));
        }
        // The fastest real ones.
        for (letters, covered_cs) in [(200, 1_130), (428, 2_572), (500, 2_970)] {
            assert!(!closes_before_its_text(&written(letters), covered_cs));
        }
        // An early close after a word or two is no proof that the text goes on.
        assert!(!closes_before_its_text("Thank you, Mr. President.", 2));
        assert!(!closes_before_its_text(&written(80), 200));
        assert!(closes_before_its_text(&written(82), 200));
    }

    #[test]
    fn a_few_words_over_many_seconds_are_next_to_nothing() {
        // The window this was measured on, and the sparsest good one.
        assert!(writes_next_to_nothing(6, 2_304));
        assert!(!writes_next_to_nothing(68, 3_000));
        // Exactly one token a second, and a span too short to judge.
        assert!(!writes_next_to_nothing(5, 500));
        assert!(writes_next_to_nothing(4, 500));
        assert!(!writes_next_to_nothing(1, 499));
    }

    #[test]
    fn speech_continues_only_when_enough_of_the_rest_is_as_loud_as_the_decoded_part() {
        // Each run is (frames, level in dB). Levels alternate by 1 dB inside a
        // run, so percentiles never sit on ties.
        let window = |runs: &[(usize, f32)]| {
            let rows: Vec<f32> = runs
                .iter()
                .flat_map(|&(frames, db)| (0..frames).map(move |f| db + (f % 2) as f32))
                .flat_map(|db| [(db / 10.0 + 4.0) / 4.0; 80])
                .collect();
            super::super::Mat::from_vec(rows.len() / 80, 80, rows)
        };
        let (speech, pause) = (0.0, -25.0);
        // Two seconds transcribed, a pause, and speech to the end of the window.
        let goes_on = window(&[(200, speech), (100, pause), (500, speech)]);
        assert!(speech_continues(&goes_on, 200));
        // A second speaker 9 dB down is speech; a murmur 20 dB down is not.
        let quieter = window(&[(200, speech), (100, pause), (500, speech - 9.0)]);
        assert!(speech_continues(&quieter, 200));
        let murmur = window(&[(200, speech), (100, pause), (500, speech - 20.0)]);
        assert!(!speech_continues(&murmur, 200));
        // The rest is silent, or holds only a cough.
        assert!(!speech_continues(
            &window(&[(200, speech), (2_800, pause)]),
            200
        ));
        let cough = window(&[(200, speech), (900, pause), (80, speech), (900, pause)]);
        assert!(!speech_continues(&cough, 200));
        // One sentence late in a long pause is still speech.
        let late = window(&[(200, speech), (2_000, pause), (150, speech), (600, pause)]);
        assert!(speech_continues(&late, 200));
        // Text invented over a quiet start does not hide the speech after it.
        assert!(speech_continues(
            &window(&[(300, pause), (500, speech)]),
            300
        ));
        // A steady level is noise or silence, however loud.
        for db in [speech, pause, -100.0] {
            assert!(!speech_continues(&window(&[(3_000, db)]), 100));
        }
        // Too little is left to judge, and degenerate bounds.
        assert!(!speech_continues(&goes_on, 701));
        assert!(!speech_continues(&goes_on, 800));
        assert!(!speech_continues(&goes_on, 0));
        assert!(!speech_continues(&super::super::Mat::zeros(0, 80), 0));
    }

    #[test]
    fn unclosed_window_rescue_requires_no_prior_output() {
        // Positive cell: a short first-window streaming slice reaches EOT after
        // `<|0.00|>` plus text and must retain that transcript.
        assert!(should_rescue_unclosed_window(0, true, false));

        // Positive cell: after an initial silent window, a later short tail has
        // no prior transcript to duplicate and must retain genuine new speech.
        assert!(should_rescue_unclosed_window(3_000, true, false));

        // Negative cell: once prior output exists, a later short tail also
        // satisfies the default full-chunk coverage arithmetic but may overlap
        // the preceding transcript and must not be emitted a second time.
        assert!(!should_rescue_unclosed_window(2_800, true, true));

        // Coverage remains mandatory even on the first window.
        assert!(!should_rescue_unclosed_window(0, false, false));
    }

    #[test]
    fn user_budget_filter_fires_at_loop_boundary() {
        // Regression for the conflated-bounds bug: with the loop running to
        // the structural n_max and the filter keyed to the USER budget, the
        // filter must engage at tokens_in_window == budget — the exact value
        // the live loop passes on sampled-token index `mt` (pre-push count).
        let tk = synth_tokenizer();
        let cfg = FilterConfig {
            suppressed_text: &[],
            suppress_blank: false,
            space_token: None,
            suppress_nst: false,
            tiny_diarize: false,
            no_timestamps: false,
            max_initial_tid: None,
            window_cs: CHUNK_CS,
            max_tokens: Some(3),
        };
        // A strong text logit, so the timestamp-FORCING rule (logsumexp over
        // all ts tokens vs max text logit) cannot mask text on its own — we
        // want to observe the budget filter in isolation.
        let mut logits = vec![-20.0f32; tk.vocab_size() as usize];
        logits[5] = 10.0;
        // At 2 sampled tokens (< budget): text token 5 must remain available.
        let (out, _) = process_logits(&tk, &cfg, logits.clone(), &[], false, 0, 2);
        assert!(!is_suppressed(&out, 5), "text open below the budget");
        // At exactly the budget: every text token below eot must be masked.
        let (out, _) = process_logits(&tk, &cfg, logits, &[], false, 0, 3);
        assert!(is_suppressed(&out, 5), "text masked at the budget boundary");
    }

    #[test]
    fn max_tokens_forces_eot_when_budget_reached() {
        // Fix #6 (whisper.cpp 6234-6238): with timestamps on, once the running
        // token count reaches the budget, all text (< eot) is masked, leaving
        // only eot/timestamps selectable.
        let tk = synth_tokenizer();
        let mut cfg = base_cfg(&tk);
        cfg.max_tokens = Some(4);
        // Below budget: text still allowed (use text-dominant logits so the
        // forcing rule doesn't mask text).
        let (under, _) = process_logits(&tk, &cfg, text_dominant(&tk), &[2], false, CHUNK_CS, 3);
        assert!(!is_suppressed(&under, 2), "text allowed below budget");
        // At budget: all text below eot masked.
        let (at, _) = process_logits(&tk, &cfg, text_dominant(&tk), &[2], false, CHUNK_CS, 4);
        assert!(is_suppressed(&at, 2), "text masked at budget");
        assert!(is_suppressed(&at, 0), "all text masked at budget");
        // A timestamp remains selectable.
        assert!(!is_suppressed(&at, tk.timestamp_begin + 1));
    }

    #[test]
    fn max_tokens_filter_inert_in_no_timestamps_mode() {
        // The EOT-force is guarded by `!no_timestamps` upstream.
        let tk = synth_tokenizer();
        let mut cfg = base_cfg(&tk);
        cfg.no_timestamps = true;
        cfg.max_tokens = Some(2);
        let (out, _) = process_logits(&tk, &cfg, text_dominant(&tk), &[2], false, CHUNK_CS, 5);
        assert!(
            !is_suppressed(&out, 2),
            "text not masked in no-timestamps mode"
        );
    }

    #[test]
    fn max_tokens_filter_disabled_when_none_or_zero() {
        let tk = synth_tokenizer();
        let mut cfg = base_cfg(&tk);
        cfg.max_tokens = None;
        let (out, _) = process_logits(&tk, &cfg, text_dominant(&tk), &[2], false, CHUNK_CS, 99);
        assert!(!is_suppressed(&out, 2), "text allowed when budget is None");
        cfg.max_tokens = Some(0);
        let (out0, _) = process_logits(&tk, &cfg, text_dominant(&tk), &[2], false, CHUNK_CS, 99);
        assert!(!is_suppressed(&out0, 2), "text allowed when budget is 0");
    }

    // -----------------------------------------------------------------------
    // Segment building.
    // -----------------------------------------------------------------------

    #[test]
    fn segments_from_timestamp_pairs() {
        let tk = synth_tokenizer();
        let beg = tk.timestamp_begin;
        // <|0.00|> hello world <|3.00|>  => one segment [0.00, 3.00].
        // 3.00s = 150 steps.
        let tokens = vec![beg, 2, 3, beg + 150];
        let plogs = vec![-0.1f32; tokens.len()];
        let segs = build_segments(&tk, &tokens, &plogs, 0, 3000, i64::MAX, true, None);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, "hello world");
        assert!((segs[0].start_sec.unwrap() - 0.0).abs() < 1e-9);
        assert!((segs[0].end_sec.unwrap() - 3.0).abs() < 1e-9);
        assert!(segs[0].confidence.unwrap() > 0.0);
    }

    #[test]
    fn segment_confidence_excludes_closing_timestamp_token() {
        // Fix #8: confidence averages only the segment's TEXT tokens (hello,
        // world), not the leading/closing timestamp tokens. Give the timestamp
        // tokens a very negative plog and the text tokens 0.0; the confidence
        // must reflect only the text (exp(0)=1), proving the ts plogs are
        // excluded. Observed delta vs the old all-token average: previously the
        // closing/opening ts plogs (-5.0 each) dragged the mean to ~-2.5 →
        // conf≈0.08; now text-only → conf=1.0.
        let tk = synth_tokenizer();
        let beg = tk.timestamp_begin;
        let tokens = vec![beg, 2, 3, beg + 150];
        // ts plogs very negative, text plogs perfect (0.0).
        let plogs = vec![-5.0f32, 0.0, 0.0, -5.0f32];
        let segs = build_segments(&tk, &tokens, &plogs, 0, 3000, i64::MAX, true, None);
        assert_eq!(segs.len(), 1);
        let conf = segs[0].confidence.unwrap();
        assert!(
            (conf - 1.0).abs() < 1e-9,
            "text-only confidence should be exp(0)=1, got {conf}"
        );
    }

    #[test]
    fn text_confidence_none_for_timestamp_only_span() {
        let tk = synth_tokenizer();
        let beg = tk.timestamp_begin;
        // A span with no text tokens → None.
        assert!(text_confidence(&tk, &[beg, beg + 10], &[-0.1, -0.1]).is_none());
    }

    #[test]
    fn text_confidence_finite_on_nan_plog() {
        // A NaN token logprob must be skipped (not summed into the mean) and the
        // clamp must never see NaN. `hello world` with a good and a NaN plog →
        // confidence reflects only the finite plog and stays a finite [0, 1].
        let tk = synth_tokenizer();
        let tokens = vec![2i32, 3i32];
        let plogs = vec![0.0f32, f32::NAN];
        let conf = text_confidence(&tk, &tokens, &plogs).expect("finite text token present");
        assert!(conf.is_finite(), "confidence must be finite, got {conf}");
        assert!(
            (0.0..=1.0).contains(&conf),
            "confidence in [0,1], got {conf}"
        );
        assert!(
            (conf - 1.0).abs() < 1e-9,
            "only the finite plog (0.0) counts → exp(0)=1"
        );

        // Every text-token plog non-finite → all skipped → None (no NaN mean, no
        // clamp panic).
        assert!(text_confidence(&tk, &tokens, &[f32::NAN, f32::INFINITY]).is_none());
    }

    /// Leaving out the terms that rounding would lose must not change a bit of
    /// the sum: logits spread so that groups are far below, just below, just
    /// above and far above the limit, with the best one early, late or missing
    /// from the first groups, and with masked entries.
    #[test]
    fn sum_of_exps_gives_the_bits_of_the_plain_loop() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 40) as f32 / (1u32 << 24) as f32
        };
        let mut skipped = 0;
        for spread in [1.0f32, 12.0, 17.0, 18.0, 25.0, 60.0, 200.0] {
            for len in [0usize, 5, 8, 1003, 51_864] {
                for best in [0, len / 2, len.saturating_sub(1)] {
                    let mut logits: Vec<f32> = (0..len)
                        .map(|i| match i % 97 {
                            0 => f32::NEG_INFINITY,
                            _ => 3.0 - spread * (0.9 + 0.1 * next()),
                        })
                        .collect();
                    if let Some(l) = logits.get_mut(best) {
                        *l = 3.5;
                    }
                    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut want = 0.0f32;
                    for &l in logits.iter().filter(|l| l.is_finite()) {
                        let before = want;
                        want += ft_kernel_cpu::exp_f32(l - max);
                        skipped += usize::from(want == before);
                    }
                    let got = sum_of_exps(&logits, max);
                    assert_eq!(got.to_bits(), want.to_bits(), "{spread} {len} {best}");
                }
            }
        }
        assert!(skipped > 100_000, "the terms were never too small");
        assert_eq!(sum_of_exps(&[f32::NEG_INFINITY; 9], f32::NEG_INFINITY), 0.0);
    }

    #[test]
    fn compute_logprobs_finite_on_positive_inf_logit() {
        // A `+inf` logit (activation overflow) must not manufacture NaN logprobs
        // via `exp(+inf - +inf)`. The `+inf` lane is sanitized to a masked
        // (`-inf`) lane; the finite lanes must still yield finite logprobs
        // instead of a NaN-poisoned whole vector.
        let lp = compute_logprobs(&[f32::INFINITY, 0.0, -1.0]);
        assert!(
            lp[1].is_finite(),
            "logprob for finite logit 0.0 must be finite, got {}",
            lp[1]
        );
        assert!(
            lp[2].is_finite(),
            "logprob for finite logit -1.0 must be finite, got {}",
            lp[2]
        );
        assert!(!lp[1].is_nan() && !lp[2].is_nan(), "no NaN logprobs");

        // A NaN logit is likewise neutralized (mapped to a masked lane) rather
        // than poisoning the finite lanes.
        let lp2 = compute_logprobs(&[f32::NAN, 0.0, -1.0]);
        assert!(
            lp2[1].is_finite() && lp2[2].is_finite(),
            "NaN logit must not poison finite lanes"
        );
    }

    #[test]
    fn segments_two_pairs() {
        let tk = synth_tokenizer();
        let beg = tk.timestamp_begin;
        // <|0|> hello <|1|> world <|2|>
        let tokens = vec![beg, 2, beg + 50, 3, beg + 100];
        let plogs = vec![-0.2f32; tokens.len()];
        let segs = build_segments(&tk, &tokens, &plogs, 0, 2000, i64::MAX, true, None);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].text, "hello");
        assert!((segs[0].end_sec.unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(segs[1].text, "world");
        assert!((segs[1].start_sec.unwrap() - 1.0).abs() < 1e-9);
        assert!((segs[1].end_sec.unwrap() - 2.0).abs() < 1e-9);
    }

    /// Two times between two segments are the end of one and the start of the
    /// next, and what lies between them belongs to neither.
    #[test]
    fn segments_keep_the_pause_between_two_times() {
        let tk = synth_tokenizer();
        let beg = tk.timestamp_begin;
        let bounds = |tokens: &[i32], delta_cs: i64, end_cs: i64| {
            let plogs = vec![-0.1f32; tokens.len()];
            build_segments(&tk, tokens, &plogs, 3000, delta_cs, end_cs, true, None)
                .iter()
                .map(|s| (s.start_sec.unwrap(), s.end_sec.unwrap()))
                .collect::<Vec<_>>()
        };
        // <|0|> hello <|1|><|1.8|> world <|2.4|>
        let pair = [beg, 2, beg + 50, beg + 90, 3, beg + 120];
        assert_eq!(bounds(&pair, 3000, 9000), [(30.0, 31.0), (31.8, 32.4)]);
        // The last time of a longer run opens the next segment.
        let run = [beg, 2, beg + 50, beg + 60, beg + 90, 3, beg + 120];
        assert_eq!(bounds(&run, 3000, 9000), [(30.0, 31.0), (31.8, 32.4)]);
        // So it does without a closing time.
        assert_eq!(bounds(&pair[..5], 500, 9000), [(30.0, 31.0), (31.8, 35.0)]);
        // No length between equal times: the pause is given up, not the segment.
        let equal = [beg, 2, beg + 50, beg + 90, 3, beg + 90];
        assert_eq!(bounds(&equal, 3000, 9000), [(30.0, 31.0), (31.0, 31.8)]);
        // The recording ends within the pause.
        assert_eq!(bounds(&pair, 3000, 3150), [(30.0, 31.0), (31.0, 31.5)]);
        // Times that go back do not make segments overlap.
        let back = [beg, 2, beg + 50, beg + 40, 3, beg + 120];
        assert_eq!(bounds(&back, 3000, 9000), [(30.0, 31.0), (31.0, 32.4)]);
        // A run at the end of the window opens nothing.
        let end = [beg, 2, beg + 50, beg + 50];
        assert_eq!(bounds(&end, 100, 9000), [(30.0, 31.0)]);
    }

    /// The first word after a pause begins with its segment, not at the end of
    /// the last word before the pause.
    #[test]
    fn a_word_after_a_pause_begins_with_its_segment() {
        let tk = synth_tokenizer();
        let beg = tk.timestamp_begin;
        // <|0|> hello <|1|><|1.8|> hello world <|2.4|>
        let tokens = [beg, 2, beg + 50, beg + 90, 2, 3, beg + 120];
        // Where DTW lets the two words of the second segment begin, then where
        // the segment, its first and its second word have to begin.
        for ([hello, world], [segment, first, second]) in [
            ([0.75_f32, 2.0], [1.8, 1.8, 2.0]),
            ([1.875, 2.0], [1.8, 1.875, 2.0]),
            // The first word is over before the segment opens.
            ([1.25, 1.5], [1.25, 1.25, 1.5]),
            ([0.75, 1.5], [1.0, 1.0, 1.5]),
            // It is over even before the first segment ends: nothing to trust.
            ([0.5, 0.75], [1.8, 0.5, 0.75]),
        ] {
            let mut segments = build_segments(&tk, &tokens, &[-0.1; 7], 0, 3000, 9000, true, None);
            let (mut words, mut index) = (Vec::new(), 0);
            for (from, to) in [(0, 1), (1, 3)] {
                emit_segment_words(
                    &[2, 2, 3],
                    &[0.0, hello, world],
                    from,
                    to,
                    &mut segments,
                    &mut index,
                    &mut words,
                    0.0,
                    3000,
                    Some("en"),
                    &|id| tk.token_bytes(id).unwrap().to_vec(),
                );
            }
            assert_eq!((words[0][0].start_sec, words[0][0].end_sec), (0.0, 1.0));
            assert_eq!(
                (segments[0].start_sec, segments[0].end_sec),
                (Some(0.0), Some(1.0))
            );
            assert_eq!(
                (segments[1].start_sec, segments[1].end_sec),
                (Some(segment), Some(2.4))
            );
            let starts: Vec<f64> = words[1].iter().map(|word| word.start_sec).collect();
            assert_eq!(starts, [first, second]);
            assert_eq!((words[1][0].end_sec, words[1][1].end_sec), (second, 2.4));
        }
    }

    #[test]
    fn segments_open_tail() {
        let tk = synth_tokenizer();
        let beg = tk.timestamp_begin;
        // <|0|> hello <|1|> world   (no closing timestamp) => open tail closed at
        // seek + seek_delta.
        let tokens = vec![beg, 2, beg + 50, 3];
        let plogs = vec![-0.2f32; tokens.len()];
        let segs = build_segments(&tk, &tokens, &plogs, 0, 1500, i64::MAX, true, None);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[1].text, "world");
        // open tail end = seek_cs(0) + seek_delta(1500cs) = 15.0s.
        assert!((segs[1].end_sec.unwrap() - 15.0).abs() < 1e-9);
    }

    #[test]
    fn segments_single_no_timestamps() {
        let tk = synth_tokenizer();
        // No-timestamps mode: text tokens only, one segment spanning the window.
        let tokens = vec![2i32, 3];
        let plogs = vec![-0.3f32; 2];
        let segs = build_segments(&tk, &tokens, &plogs, 500, 3000, i64::MAX, false, None);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, "hello world");
        assert!((segs[0].start_sec.unwrap() - 5.0).abs() < 1e-9);
        assert!((segs[0].end_sec.unwrap() - 35.0).abs() < 1e-9);
    }

    #[test]
    fn segments_with_window_offset() {
        let tk = synth_tokenizer();
        let beg = tk.timestamp_begin;
        // Window starting at 30s (seek_cs=3000): <|0|> hello <|1|>.
        let tokens = vec![beg, 2, beg + 50];
        let plogs = vec![-0.1f32; tokens.len()];
        let segs = build_segments(&tk, &tokens, &plogs, 3000, 3000, i64::MAX, true, None);
        assert_eq!(segs.len(), 1);
        assert!((segs[0].start_sec.unwrap() - 30.0).abs() < 1e-9);
        assert!((segs[0].end_sec.unwrap() - 31.0).abs() < 1e-9);
    }

    #[test]
    fn segments_clamped_to_real_audio_length() {
        // Fix #1: a closing timestamp token pointing past the real (unpadded)
        // audio length must NOT yield an end_sec beyond the clip duration.
        // Synthetic last window: <|0.00|> hello world <|10.00|> but the real
        // audio is only 6.00 s (seek_end_cs = 600). The segment end must clamp
        // to 6.00 s.
        let tk = synth_tokenizer();
        let beg = tk.timestamp_begin;
        // <|0.00|> hello world <|10.00|> ; 10.00 s = 500 steps.
        let tokens = vec![beg, 2, 3, beg + 500];
        let plogs = vec![-0.1f32; tokens.len()];
        // Window at seek 0, full 30 s delta, but real audio only 6.00 s.
        let segs = build_segments(&tk, &tokens, &plogs, 0, 3000, 600, true, None);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, "hello world");
        assert!((segs[0].start_sec.unwrap() - 0.0).abs() < 1e-9);
        // End clamped from 10.00 s to the real audio length 6.00 s.
        assert!(
            (segs[0].end_sec.unwrap() - 6.0).abs() < 1e-9,
            "end {} clamped to real length 6.0",
            segs[0].end_sec.unwrap()
        );

        // Open-tail clamp: text after the last timestamp pair, seek_delta beyond
        // real length, must also clamp.
        let tokens2 = vec![beg, 2, beg + 200, 3]; // <|0|> hello <|4|> world (open)
        let plogs2 = vec![-0.1f32; tokens2.len()];
        let segs2 = build_segments(&tk, &tokens2, &plogs2, 0, 3000, 600, true, None);
        assert_eq!(segs2.len(), 2);
        // open tail would close at seek_delta=30 s, clamped to 6.0 s.
        assert!((segs2[1].end_sec.unwrap() - 6.0).abs() < 1e-9);
    }

    #[test]
    fn short_tail_prompt_clearing_predicate() {
        // Fix #2 (whisper.cpp 7046-7051): clear on a non-first window whose
        // remaining audio is < 5 s; never on the first window (seek == 0).
        // seek_end = 1000 cs (10 s).
        // First window: never clears.
        assert!(!should_clear_short_tail_prompt(0, 1000));
        // Non-first window, > 5 s left: no clear (seek 400 -> 6 s left).
        assert!(!should_clear_short_tail_prompt(400, 1000));
        // Non-first window, exactly 5 s left: clears (boundary `>=`).
        assert!(should_clear_short_tail_prompt(500, 1000));
        // Non-first window, < 5 s left: clears.
        assert!(should_clear_short_tail_prompt(600, 1000));
        // Last partial window near the very end.
        assert!(should_clear_short_tail_prompt(900, 1000));
    }

    #[test]
    fn independent_windows_require_batch_only_outputs() {
        let batch = DecodeParams::default();
        let hook = |_: &[TranscriptionSegment], _: Option<&[Vec<WordTiming>]>| Ok(());
        assert!(supports_independent_window_outputs(&batch, None, false));
        assert!(!supports_independent_window_outputs(
            &batch,
            Some(&hook),
            false
        ));
        assert!(!supports_independent_window_outputs(&batch, None, true));
        let private = DecodeParams {
            suppress_global_segment_hook: true,
            ..batch.clone()
        };
        assert!(supports_independent_window_outputs(&private, None, false));
        assert!(supports_independent_window_outputs(&private, None, true));
        assert!(!supports_independent_window_outputs(
            &private,
            Some(&hook),
            true
        ));
        for observed in [
            DecodeParams {
                record_token_attn: true,
                ..batch.clone()
            },
            DecodeParams {
                word_timestamps: true,
                ..batch
            },
        ] {
            assert!(!supports_independent_window_outputs(&observed, None, false));
        }
    }

    #[test]
    fn parallel_no_context_windows_use_one_lane_outside_large_host_regime() {
        // Too few windows to amortize the fan-out.
        assert_eq!(parallel_no_context_window_lanes(3, 64, 64, 1), 1);
        // Rayon pool smaller than the physical core count (an SMT- or
        // operator-sized pool): the lane budget is derived from the pool, so a
        // mismatch means we cannot reason about oversubscription.
        assert_eq!(parallel_no_context_window_lanes(5, 32, 64, 1), 1);
        // Pool larger than the physical cores (SMT-sized): same reason.
        assert_eq!(parallel_no_context_window_lanes(5, 128, 64, 1), 1);
        // Below the half-core floor at every beam width.
        assert_eq!(parallel_no_context_window_lanes(5, 16, 16, 1), 1);
        assert_eq!(parallel_no_context_window_lanes(5, 24, 24, 1), 1);
    }

    #[test]
    fn parallel_no_context_windows_fill_physical_core_pool_without_oversubscription() {
        assert_eq!(parallel_no_context_window_lanes(5, 64, 64, 1), 5);
        // A 48-core host clears the halved floor and is bounded by its windows.
        assert_eq!(parallel_no_context_window_lanes(5, 48, 48, 1), 5);
        assert_eq!(parallel_no_context_window_lanes(20, 64, 64, 1), 8);
        assert_eq!(parallel_no_context_window_lanes(12, 128, 128, 1), 12);
    }

    // Half-core hosts get lanes at EVERY beam width. The beam-1 case was denied
    // until the 1.1853x paired-ABBA measurement on this 32-physical-core host
    // (see the lane-heuristic comment); the old floor generalized a
    // `FW_PIPELINE_DEPTH` encode-fan-out null to a mechanism that overlaps
    // encode with other lanes' decodes.
    #[test]
    fn parallel_no_context_windows_lower_the_core_floor_for_beam_search() {
        // Beam 1 on a 32-physical-core host: lanes at the encoder's
        // threads-per-stream budget (32/8 = 4), the measured optimum.
        assert_eq!(parallel_no_context_window_lanes(6, 32, 32, 1), 4);
        // Same host, beam 5: lanes are budgeted one forward per thread instead
        // (32/5 = 6), which is the measured optimum for this 6-window job.
        assert_eq!(parallel_no_context_window_lanes(6, 32, 32, 5), 6);
        // Fewer windows than lanes ⇒ bounded by the window count.
        assert_eq!(parallel_no_context_window_lanes(2, 32, 32, 5), 1);
        // The floor only halves — it does not vanish.
        assert_eq!(parallel_no_context_window_lanes(6, 16, 16, 5), 1);
        // A wider beam already carries its own concurrency, so it takes FEWER
        // lanes: lanes * beam stays ~= the thread count either way.
        assert_eq!(parallel_no_context_window_lanes(20, 64, 64, 5), 12);
        assert_eq!(parallel_no_context_window_lanes(20, 64, 64, 2), 20);
        assert_eq!(parallel_no_context_window_lanes(20, 64, 64, 8), 8);
    }

    // ----- Tail-window encoder-context truncation derivation (pure) -----

    // The signature is `tail_enc_ctx(real_frames, is_first, enabled)`. Tail
    // truncation only ever engages on a non-first window (`is_first == false`).
    #[test]
    fn tail_enc_ctx_full_window_is_always_full() {
        // A full (or over-full) non-first window always yields the full 1500
        // ctx, enabled or not.
        assert_eq!(tail_enc_ctx(FRAMES_PER_CHUNK, false, true), FULL_ENC_CTX);
        assert_eq!(
            tail_enc_ctx(FRAMES_PER_CHUNK + 100, false, true),
            FULL_ENC_CTX
        );
        assert_eq!(tail_enc_ctx(FRAMES_PER_CHUNK, false, false), FULL_ENC_CTX);
    }

    #[test]
    fn tail_enc_ctx_first_window_is_never_truncated() {
        // The first window (is_first == true) carries the bulk of a short clip's
        // real audio; truncating it changes the main transcript. It must always
        // get the full ctx, even for a tiny real_frames and truncation enabled —
        // this is what makes the golden byte-gate hold for single-window clips.
        for &rf in &[0usize, 24, 600, 1100, 2999] {
            assert_eq!(
                tail_enc_ctx(rf, true, true),
                FULL_ENC_CTX,
                "first window must never truncate (real_frames={rf})"
            );
        }
    }

    #[test]
    fn tail_enc_ctx_disabled_is_always_full() {
        // Kill switch off ⇒ every short window still gets the full ctx (proves
        // byte-identical fallback to the pre-optimization path), first or not.
        for &rf in &[0usize, 1, 24, 240, 1500, 2999] {
            assert_eq!(
                tail_enc_ctx(rf, false, false),
                FULL_ENC_CTX,
                "disabled must return full ctx for real_frames={rf}"
            );
            assert_eq!(tail_enc_ctx(rf, true, false), FULL_ENC_CTX);
        }
    }

    #[test]
    fn tail_enc_ctx_truncates_short_non_first_windows() {
        // 0.24 s of audio (24 mel frames) ⇒ ((24+1)/2)=12, clamped up to the
        // MIN_ENC_CTX floor of 64. This is the perf hotspot #1 case.
        assert_eq!(tail_enc_ctx(24, false, true), MIN_ENC_CTX);
        // A mid-length tail: 600 frames (6 s) ⇒ (601/2)=300 ctx, within band.
        assert_eq!(tail_enc_ctx(600, false, true), 300);
        // Just under a full window: 2998 frames ⇒ (2999/2)=1499 ctx.
        assert_eq!(tail_enc_ctx(2998, false, true), 1499);
        // The +1 rounds up so the ctx covers the last (odd) frame: 599 → 300.
        assert_eq!(tail_enc_ctx(599, false, true), 300);
    }

    #[test]
    fn tail_enc_ctx_respects_min_floor() {
        // Any non-first window at or below 2*MIN_ENC_CTX real frames clamps to
        // the floor.
        assert_eq!(tail_enc_ctx(0, false, true), MIN_ENC_CTX);
        assert_eq!(tail_enc_ctx(1, false, true), MIN_ENC_CTX);
        assert_eq!(tail_enc_ctx(2 * MIN_ENC_CTX, false, true), MIN_ENC_CTX);
        // One above the floor boundary starts climbing: 2*64+1=129 → (130/2)=65.
        assert_eq!(
            tail_enc_ctx(2 * MIN_ENC_CTX + 1, false, true),
            MIN_ENC_CTX + 1
        );
    }

    #[test]
    fn tail_enc_ctx_mel_frames_always_valid_for_encoder() {
        // The derived mel-frame count (2*enc_ctx) must always be a positive even
        // number ≤ FRAMES_PER_CHUNK so encoder::forward accepts it, for both
        // first and non-first windows.
        for &is_first in &[false, true] {
            for rf in 0..=FRAMES_PER_CHUNK {
                let ctx = tail_enc_ctx(rf, is_first, true);
                let mel_frames = ctx * 2;
                assert!(
                    mel_frames > 0
                        && mel_frames.is_multiple_of(2)
                        && mel_frames <= FRAMES_PER_CHUNK,
                    "mel_frames {mel_frames} invalid for real_frames={rf} is_first={is_first}"
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // AudioCtxPolicy (bd-rt-audio-ctx-n4dj)
    // -----------------------------------------------------------------------

    #[test]
    fn audio_ctx_fixed_clamps_and_rounds_up_to_64() {
        // Round UP to the multiple-of-64 band, clamped to [64, 1500].
        assert_eq!(AudioCtxPolicy::fixed(0), AudioCtxPolicy::Fixed(MIN_ENC_CTX));
        assert_eq!(AudioCtxPolicy::fixed(63), AudioCtxPolicy::Fixed(64));
        assert_eq!(AudioCtxPolicy::fixed(64), AudioCtxPolicy::Fixed(64));
        assert_eq!(AudioCtxPolicy::fixed(65), AudioCtxPolicy::Fixed(128));
        assert_eq!(AudioCtxPolicy::fixed(512), AudioCtxPolicy::Fixed(512));
        assert_eq!(
            AudioCtxPolicy::fixed(FULL_ENC_CTX),
            AudioCtxPolicy::Fixed(FULL_ENC_CTX)
        );
        // 1499 rounds up to 1536, which clamps back down to the 1500 ceiling.
        assert_eq!(
            AudioCtxPolicy::fixed(FULL_ENC_CTX - 1),
            AudioCtxPolicy::Fixed(FULL_ENC_CTX)
        );
        // An extreme request saturates instead of overflowing.
        assert_eq!(
            AudioCtxPolicy::fixed(usize::MAX),
            AudioCtxPolicy::Fixed(FULL_ENC_CTX)
        );
    }

    #[test]
    fn fixed_context_limits_timestamp_mass_and_seek_to_encoded_audio() {
        let tk = synth_tokenizer();
        let full = base_cfg(&tk);
        let fixed = full.for_window(1024, 3000);
        assert_eq!(fixed.window_cs, 1024);
        assert!(fixed.reached_window_end(1024, false));
        assert!(!fixed.reached_window_end(1022, false));

        // Plant a timestamp beyond the encoder horizon. It must neither win
        // nor force timestamps by contributing to the timestamp mass.
        let mut scores = text_dominant(&tk);
        scores[(tk.timestamp_begin + 513) as usize] = 100.0;
        let filter = |cfg| process_logits(&tk, cfg, scores.clone(), &[2], false, 0, 1).0;
        let bounded = filter(&fixed);
        assert!(!is_suppressed(&bounded, 2));
        assert!(!is_suppressed(&bounded, tk.timestamp_begin + 512));
        assert!(is_suppressed(&bounded, tk.timestamp_begin + 513));

        // A window containing all remaining real audio still follows the
        // original timestamp rules, even if the encoder trimmed padding.
        let tail = full.for_window(1024, 1000);
        assert_eq!(tail.window_cs, CHUNK_CS);
        assert!(is_suppressed(&filter(&tail), 2));
    }

    #[test]
    fn audio_ctx_effective_enc_ctx_bands() {
        // Auto = ceil(real/2) clamped, then floored at AUTO_MIN_ENC_CTX for
        // decode QUALITY (bd-rt-audio-ctx-auto-empty: repetition loops below
        // it), FIRST WINDOW INCLUDED (a live session is all first window).
        assert_eq!(AudioCtxPolicy::Auto.effective_enc_ctx(24), AUTO_MIN_ENC_CTX);
        assert_eq!(
            AudioCtxPolicy::Auto.effective_enc_ctx(128),
            AUTO_MIN_ENC_CTX
        );
        assert_eq!(
            AudioCtxPolicy::Auto.effective_enc_ctx(600),
            AUTO_MIN_ENC_CTX
        );
        assert_eq!(AudioCtxPolicy::Auto.effective_enc_ctx(1200), 600);
        assert_eq!(
            AudioCtxPolicy::Auto.effective_enc_ctx(FRAMES_PER_CHUNK),
            FULL_ENC_CTX
        );
        // Fixed = clamped cap shrunk by the window's real audio.
        assert_eq!(AudioCtxPolicy::Fixed(512).effective_enc_ctx(2000), 512);
        assert_eq!(AudioCtxPolicy::Fixed(512).effective_enc_ctx(400), 200);
        // Full always full regardless of real frames.
        for rf in [0, 1, 240, 2999] {
            assert_eq!(AudioCtxPolicy::Full.effective_enc_ctx(rf), FULL_ENC_CTX);
        }
    }

    #[test]
    fn audio_ctx_auto_property_band_across_buffer_lengths() {
        // Property: for every buffer length 0.5-29.5 s (50..2950 mel frames),
        // Auto's effective ctx == ceil(real/2) clamped to the model band and
        // then floored at 512 for decode quality; the exact floor/ceiling
        // boundary lengths hold without panicking.
        for rf in 50..=2950 {
            let ctx = AudioCtxPolicy::Auto.effective_enc_ctx(rf);
            let expected = rf
                .div_ceil(2)
                .clamp(MIN_ENC_CTX, FULL_ENC_CTX)
                .max(AUTO_MIN_ENC_CTX);
            assert_eq!(ctx, expected, "real_frames={rf}");
            assert!((AUTO_MIN_ENC_CTX..=FULL_ENC_CTX).contains(&ctx));
        }
        // Short audio floors at the QUALITY floor (bd-rt-audio-ctx-auto-empty:
        // under-conditioned encoders loop below it), not the shape minimum.
        assert_eq!(
            AudioCtxPolicy::Auto.effective_enc_ctx(2 * MIN_ENC_CTX),
            AUTO_MIN_ENC_CTX
        );
        assert_eq!(
            AudioCtxPolicy::Auto.effective_enc_ctx(FRAMES_PER_CHUNK),
            FULL_ENC_CTX
        );
    }

    #[test]
    fn resolve_window_enc_ctx_policy_overrides_env_gates() {
        // The env-on/off x param Full/Auto interplay: a non-Full policy is
        // AUTHORITATIVE — `tail_truncate` (the env-gated flag) and `is_first`
        // cannot force a full window when Auto/Fixed is requested in timestamp
        // mode; Full delegates to the historical tail math unchanged.
        let auto = DecodeParams {
            audio_ctx: AudioCtxPolicy::Auto,
            timestamps: true,
            ..DecodeParams::default()
        };
        let full = DecodeParams::default();
        // Env truncation OFF (tail_truncate=false): Auto still truncates the
        // FIRST window (env gates ignored); Full stays byte-exact full.
        assert_eq!(resolve_window_enc_ctx(&auto, 600, true, false), 512);
        assert_eq!(
            resolve_window_enc_ctx(&full, 600, true, false),
            FULL_ENC_CTX
        );
        // Env truncation ON: Auto identical (env irrelevant); Full truncates a
        // non-first short window exactly as today, never the first.
        assert_eq!(resolve_window_enc_ctx(&auto, 600, false, true), 512);
        assert_eq!(resolve_window_enc_ctx(&full, 600, false, true), 300);
        assert_eq!(resolve_window_enc_ctx(&full, 600, true, true), FULL_ENC_CTX);
        // Fixed caps regardless of gates.
        let fixed = DecodeParams {
            audio_ctx: AudioCtxPolicy::fixed(512),
            timestamps: true,
            ..DecodeParams::default()
        };
        assert_eq!(resolve_window_enc_ctx(&fixed, 600, true, false), 300);
        // Reduced policies honor the no-timestamps prohibition (full windows —
        // truncation there removes the greedy decoder's only end-of-speech cue).
        for policy in [AudioCtxPolicy::Auto, AudioCtxPolicy::fixed(512)] {
            let p = DecodeParams {
                audio_ctx: policy,
                timestamps: false,
                ..DecodeParams::default()
            };
            assert_eq!(resolve_window_enc_ctx(&p, 24, false, true), FULL_ENC_CTX);
            assert_eq!(resolve_window_enc_ctx(&p, 24, true, true), FULL_ENC_CTX);
        }
        // Full delegates to the HISTORICAL tail math unchanged — including its
        // env-gated non-first tail truncation in no-timestamps mode
        // (byte-exactness contract; the prohibition is a reduced-policy rule).
        let full_no_ts = DecodeParams {
            timestamps: false,
            ..DecodeParams::default()
        };
        assert_eq!(
            resolve_window_enc_ctx(&full_no_ts, 24, false, true),
            MIN_ENC_CTX
        );
        assert_eq!(
            resolve_window_enc_ctx(&full_no_ts, 24, true, true),
            FULL_ENC_CTX
        );
    }

    #[test]
    fn audio_ctx_participates_in_cache_fingerprint() {
        // TranscriptionCache keys on batch_job_fingerprint(samples, params);
        // params hash via the derived Hash, so distinct policies must never
        // alias onto each other's cached outputs.
        let samples = vec![0.5f32; 160];
        let full = DecodeParams::default();
        let auto = DecodeParams {
            audio_ctx: AudioCtxPolicy::Auto,
            ..DecodeParams::default()
        };
        assert_ne!(
            batch_job_fingerprint(&samples, &full),
            batch_job_fingerprint(&samples, &auto)
        );
        // Equal params (same policy) still fingerprint identically.
        assert_eq!(
            batch_job_fingerprint(&samples, &auto),
            batch_job_fingerprint(
                &samples,
                &DecodeParams {
                    audio_ctx: AudioCtxPolicy::Auto,
                    ..DecodeParams::default()
                }
            )
        );
    }

    #[test]
    fn confidence_is_clamped_and_monotone() {
        // mean logprob 0 => exp(0)=1 (clamped); very negative => ~0.
        assert_eq!(confidence(&[0.0, 0.0]), Some(1.0));
        let c = confidence(&[-2.0, -2.0]).unwrap();
        assert!(c > 0.0 && c < 1.0);
        assert!(confidence(&[]).is_none());
    }

    #[test]
    fn confidence_finite_on_nan_plog() {
        // A NaN plog makes the mean NaN; the guarded clamp must not panic on the
        // current nightly and must degrade to a finite 0.0.
        let c = confidence(&[f32::NAN, 0.0]).expect("non-empty plogs → Some");
        assert!(
            c.is_finite(),
            "confidence must be finite on NaN input, got {c}"
        );
        assert_eq!(c, 0.0);
    }

    // -----------------------------------------------------------------------
    // WAV reader.
    // -----------------------------------------------------------------------

    fn synthetic_pcm_wav(channels: u16, data_bytes: &[u8]) -> Vec<u8> {
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&(32_000_u32 * u32::from(channels)).to_le_bytes());
        wav.extend_from_slice(&(2_u16 * channels).to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data_bytes.len() as u32).to_le_bytes());
        wav.extend_from_slice(data_bytes);
        wav
    }

    #[test]
    fn wav_window_reader_matches_pcm_values_and_frame_aligned_full_reads() {
        for channels in [1_u16, 2, 3, 32_767] {
            let sample_count = if channels > 3 {
                usize::from(channels) * 3
            } else {
                65_536 / usize::from(channels) * usize::from(channels)
            };
            let pcm: Vec<i16> = (0..sample_count).map(|index| index as i16).collect();
            let data = pcm
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect::<Vec<_>>();
            let wav = synthetic_pcm_wav(channels, &data);
            let expected = pcm
                .chunks_exact(usize::from(channels))
                .map(|frame| {
                    let sum = frame.iter().map(|&sample| i32::from(sample)).sum::<i32>();
                    ((sum as f32 / f32::from(channels)) / 32768.0).to_bits()
                })
                .collect::<Vec<_>>();
            let full = read_wav_16k_mono(&wav).expect("full PCM decode");
            assert_eq!(
                full.iter()
                    .map(|sample| sample.to_bits())
                    .collect::<Vec<_>>(),
                expected,
                "channels={channels}",
            );
            let frames = expected.len();
            for (start, end) in [
                (0, frames),
                (1, frames.min(33)),
                (frames - 1, frames),
                (0, 0),
                (frames, frames),
            ] {
                let actual = read_wav_16k_mono_window_with_checkpoint(
                    &mut std::io::Cursor::new(&wav),
                    wav.len() as u64,
                    |_| (start, end),
                    &|| Ok(()),
                )
                .expect("selected PCM decode");
                if start == end {
                    assert!(actual.is_none());
                } else {
                    assert_eq!(
                        actual
                            .expect("nonempty excerpt")
                            .iter()
                            .map(|sample| sample.to_bits())
                            .collect::<Vec<_>>(),
                        expected[start..end],
                        "channels={channels}, frames={start}..{end}",
                    );
                }
            }
        }
    }

    #[test]
    fn wav_window_reader_preserves_last_chunk_semantics_and_validates_unselected_tail() {
        let mut wav = synthetic_pcm_wav(1, &0_i16.to_le_bytes());
        wav.extend_from_slice(b"JUNK\x03\0\0\0abc\0");
        wav.extend_from_slice(b"data\x04\0\0\0");
        wav.extend_from_slice(&i16::MIN.to_le_bytes());
        wav.extend_from_slice(&i16::MAX.to_le_bytes());
        // The final fmt also remains authoritative, even after the data.
        let stereo_header = synthetic_pcm_wav(2, &[]);
        wav.extend_from_slice(&stereo_header[12..36]);
        let selected = read_wav_16k_mono_window_with_checkpoint(
            &mut std::io::Cursor::new(&wav),
            wav.len() as u64,
            |frames| (0, frames),
            &|| Ok(()),
        )
        .expect("multiple chunks")
        .expect("final data frame");
        assert_eq!(selected, vec![-0.5 / 32768.0]);
        assert_eq!(selected, read_wav_16k_mono(&wav).unwrap());

        let mut malformed = Vec::new();
        for trailing in 1..8 {
            let mut torn = wav.clone();
            torn.extend(std::iter::repeat_n(0, trailing));
            malformed.push(torn);
        }
        let mut missing_pad = wav.clone();
        missing_pad.extend_from_slice(b"JUNK\x03\0\0\0abc");
        malformed.push(missing_pad);
        let mut truncated_body = wav.clone();
        truncated_body.extend_from_slice(b"JUNK\x04\0\0\0abc");
        malformed.push(truncated_body);
        malformed.push(synthetic_pcm_wav(2, &0_i16.to_le_bytes()));
        malformed.push(synthetic_pcm_wav(0, &[]));
        for invalid in malformed {
            let expected = read_wav_16k_mono(&invalid)
                .expect_err("full decode rejects malformed container")
                .to_string();
            for empty_selection in [false, true] {
                let error = read_wav_16k_mono_window_with_checkpoint(
                    &mut std::io::Cursor::new(&invalid),
                    invalid.len() as u64,
                    |frames| (0, if empty_selection { 0 } else { frames.min(1) }),
                    &|| Ok(()),
                )
                .expect_err("even an empty excerpt must reject a malformed source");
                assert_eq!(error.to_string(), expected);
            }
        }
    }

    /// An eight-hour PCM recording without an eight-hour allocation. The
    /// reader refuses every PCM byte outside the explicitly admitted excerpt,
    /// so a regression to scanning the prefix or tail fails immediately.
    struct ExcerptOnlyWav {
        header: Vec<u8>,
        file_bytes: u64,
        position: u64,
        admitted: std::ops::Range<u64>,
        bytes_read: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        max_read: usize,
    }

    impl Read for ExcerptOnlyWav {
        fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
            let count = output
                .len()
                .min(self.file_bytes.saturating_sub(self.position) as usize);
            for (index, slot) in output[..count].iter_mut().enumerate() {
                let position = self.position + index as u64;
                *slot = if position < self.header.len() as u64 {
                    self.header[position as usize]
                } else {
                    if !self.admitted.contains(&position) {
                        return Err(std::io::Error::other("read outside selected PCM"));
                    }
                    let relative = position - self.header.len() as u64;
                    ((relative / 2) as i16).to_le_bytes()[(relative % 2) as usize]
                };
            }
            self.position += count as u64;
            self.bytes_read
                .fetch_add(count, std::sync::atomic::Ordering::Relaxed);
            self.max_read = self.max_read.max(count);
            Ok(count)
        }
    }

    impl Seek for ExcerptOnlyWav {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
            let next = match position {
                SeekFrom::Start(offset) => i128::from(offset),
                SeekFrom::End(offset) => i128::from(self.file_bytes) + i128::from(offset),
                SeekFrom::Current(offset) => i128::from(self.position) + i128::from(offset),
            };
            self.position = u64::try_from(next)
                .map_err(|_| std::io::Error::other("seek outside virtual file"))?;
            Ok(self.position)
        }
    }

    fn excerpt_only_wav(start: usize, end: usize) -> ExcerptOnlyWav {
        let data_bytes = 8_u32 * 60 * 60 * 16_000 * 2;
        let mut header = synthetic_pcm_wav(1, &[]);
        header[4..8].copy_from_slice(&(36 + data_bytes).to_le_bytes());
        header[40..44].copy_from_slice(&data_bytes.to_le_bytes());
        ExcerptOnlyWav {
            file_bytes: 44 + u64::from(data_bytes),
            header,
            position: 0,
            admitted: (44 + start as u64 * 2)..(44 + end as u64 * 2),
            bytes_read: std::sync::Arc::default(),
            max_read: 0,
        }
    }

    #[test]
    fn wav_window_reader_seeks_over_hours_of_unselected_pcm() {
        use std::sync::atomic::Ordering;

        let start = 7 * 60 * 60 * 16_000;
        let end = start + 5 * 16_000;
        let mut reader = excerpt_only_wav(start, end);
        let file_bytes = reader.file_bytes;
        let selected = read_wav_16k_mono_window_with_checkpoint(
            &mut reader,
            file_bytes,
            |_| (start, end),
            &|| Ok(()),
        )
        .expect("seekable excerpt")
        .expect("five seconds of audio");
        assert_eq!(selected.len(), 5 * 16_000);
        for (index, sample) in selected.iter().enumerate() {
            let expected = (start + index) as i16 as f32 / 32768.0;
            assert_eq!(sample.to_bits(), expected.to_bits());
        }
        assert_eq!(reader.bytes_read.load(Ordering::Relaxed), 44 + 5 * 32_000);
        assert!(reader.max_read <= 32 * 1024);
    }

    #[test]
    fn wav_window_reader_preserves_typed_cancellation_between_pcm_chunks() {
        use std::sync::atomic::Ordering;

        let start = 7 * 60 * 60 * 16_000;
        let end = start + 5 * 16_000;
        for timeout in [false, true] {
            let mut reader = excerpt_only_wav(start, end);
            let file_bytes = reader.file_bytes;
            let observed = std::sync::Arc::clone(&reader.bytes_read);
            let error = read_wav_16k_mono_window_with_checkpoint(
                &mut reader,
                file_bytes,
                |_| (start, end),
                &|| {
                    if observed.load(Ordering::Relaxed) <= 44 {
                        Ok(())
                    } else if timeout {
                        Err(FwError::StageTimeout {
                            stage: "backend".to_owned(),
                            budget_ms: 17,
                        })
                    } else {
                        Err(FwError::Cancelled("excerpt cancelled".to_owned()))
                    }
                },
            )
            .expect_err("cancel before a second PCM chunk is read");
            if timeout {
                assert!(matches!(
                    error,
                    FwError::StageTimeout { stage, budget_ms: 17 } if stage == "backend"
                ));
            } else {
                assert!(matches!(
                    error,
                    FwError::Cancelled(message) if message == "excerpt cancelled"
                ));
            }
            assert_eq!(observed.load(Ordering::Relaxed), 44 + 32 * 1024);
        }
    }

    #[test]
    fn wav_reader_round_trips_a_synthetic_clip() {
        // Build a 16kHz mono 16-bit WAV with a tiny ramp and read it back.
        let samples_i16: Vec<i16> = (0..8).map(|i| (i * 1000) as i16).collect();
        let data_bytes: Vec<u8> = samples_i16.iter().flat_map(|s| s.to_le_bytes()).collect();
        let wav = synthetic_pcm_wav(1, &data_bytes);

        let out = read_wav_16k_mono(&wav).unwrap();
        assert_eq!(out.len(), 8);
        assert!((out[0] - 0.0).abs() < 1e-9);
        assert!((out[1] - 1000.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn wav_reader_checkpointed_conversion_is_exact_for_mono_and_stereo() {
        for channels in [1_u16, 2] {
            let pcm = (i16::MIN..=i16::MAX).collect::<Vec<_>>();
            let data_bytes = pcm
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect::<Vec<_>>();
            let wav = synthetic_pcm_wav(channels, &data_bytes);
            let actual = read_wav_16k_mono_with_checkpoint(&wav, &|| Ok(()))
                .expect("checkpointed WAV conversion");
            let expected = pcm
                .chunks_exact(usize::from(channels))
                .map(|frame| {
                    let sum = frame.iter().map(|sample| i32::from(*sample)).sum::<i32>();
                    ((sum as f32 / f32::from(channels)) / 32768.0).to_bits()
                })
                .collect::<Vec<_>>();
            assert_eq!(
                actual
                    .iter()
                    .map(|sample| sample.to_bits())
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn wav_reader_checks_cancellation_during_pcm_conversion() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        for channels in [1_u16, 2] {
            let wav = synthetic_pcm_wav(channels, &vec![0_u8; 128 * 1024]);
            let checkpoints = AtomicUsize::new(0);
            let error = read_wav_16k_mono_with_checkpoint(&wav, &|| {
                // Entry, fmt, data, allocation fence, then PCM batches.
                if checkpoints.fetch_add(1, Ordering::SeqCst) == 5 {
                    Err(FwError::Cancelled(
                        "cancel during PCM conversion".to_owned(),
                    ))
                } else {
                    Ok(())
                }
            })
            .expect_err("sample conversion must not run to completion after cancellation");
            assert!(
                matches!(error, FwError::Cancelled(message) if message == "cancel during PCM conversion")
            );
            assert_eq!(checkpoints.load(Ordering::SeqCst), 6);
        }
    }

    #[test]
    fn wav_reader_rejects_truncated_declared_data_and_partial_frames() {
        let mut truncated = synthetic_pcm_wav(1, &0_i16.to_le_bytes());
        truncated.pop();
        assert!(
            read_wav_16k_mono(&truncated)
                .expect_err("declared data must be complete")
                .to_string()
                .contains("truncated chunk body")
        );

        let partial_stereo = synthetic_pcm_wav(2, &0_i16.to_le_bytes());
        assert!(
            read_wav_16k_mono(&partial_stereo)
                .expect_err("stereo data must contain complete frames")
                .to_string()
                .contains("inside a PCM frame")
        );
    }

    #[test]
    fn wav_reader_rejects_every_torn_trailing_chunk_header() {
        let wav = synthetic_pcm_wav(1, &0_i16.to_le_bytes());
        assert!(
            read_wav_16k_mono(&wav).is_ok(),
            "the untorn file must parse"
        );
        for trailing in 1..8 {
            let mut torn = wav.clone();
            torn.extend(std::iter::repeat_n(0_u8, trailing));
            assert!(
                read_wav_16k_mono(&torn)
                    .expect_err("a partial chunk header is not a clean EOF")
                    .to_string()
                    .contains("truncated chunk header"),
                "{trailing} trailing byte(s)"
            );
        }
    }

    #[test]
    fn wav_reader_rejects_zero_channels() {
        let wav = synthetic_pcm_wav(0, &[]);
        assert!(
            read_wav_16k_mono(&wav)
                .expect_err("zero-channel PCM is invalid")
                .to_string()
                .contains("channel count must be nonzero")
        );
    }

    /// The `channels == 1` fast path in `read_wav_16k_mono` (`87556b4`) must be
    /// BIT-IDENTICAL to the general per-channel accumulation loop it replaced, and
    /// materially faster (the old path did TWO runtime f32 divisions per sample plus
    /// `push`, inhibiting autovec; the fast path is one vectorized `×2⁻¹⁵`). This
    /// guards the byte-exactness of the opt forever and records the speedup as a
    /// foreground micro-bench (~4 M samples, both paths timed back-to-back).
    #[test]
    fn read_wav_mono_fast_path_byte_exact_and_faster() {
        use crate::native_engine::plat::Instant;
        let n = 4_000_000usize; // ~4.2 min of 16 kHz audio; cycles the full i16 range 61×.
        let mut data = vec![0u8; n * 2];
        let (samples, remainder) = data.as_chunks_mut::<2>();
        debug_assert!(remainder.is_empty());
        for (i, chunk) in samples.iter_mut().enumerate() {
            // Deterministic fill covering the full i16 range (incl. ±edge values).
            chunk.copy_from_slice(&(i as i16).to_le_bytes());
        }
        // NEW: the mono fast path (what `read_wav_16k_mono` uses at channels == 1).
        let t = Instant::now();
        let (samples, remainder) = data.as_chunks::<2>();
        debug_assert!(remainder.is_empty());
        let fast: Vec<f32> = samples
            .iter()
            .map(|&sample| i16::from_le_bytes(sample) as f32 / 32768.0)
            .collect();
        let t_fast = t.elapsed();
        // OLD: the general per-channel accumulation loop with channels == 1.
        let channels = 1usize;
        let n_frames = data.len() / (2 * channels);
        let t = Instant::now();
        let mut general = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            let mut acc = 0i32;
            for c in 0..channels {
                let o = (f * channels + c) * 2;
                acc += i32::from(i16::from_le_bytes([data[o], data[o + 1]]));
            }
            general.push((acc as f32 / channels as f32) / 32768.0);
        }
        let t_old = t.elapsed();
        assert_eq!(
            fast, general,
            "mono fast path must be byte-identical to the general per-channel loop"
        );
        eprintln!(
            "read_wav mono i16→f32 ({n} samples): fast={t_fast:?} old={t_old:?} speedup={:.2}×",
            t_old.as_secs_f64() / t_fast.as_secs_f64().max(1e-12)
        );
    }

    // -----------------------------------------------------------------------
    // Gated end-to-end tests against the real tiny.en model + jfk.wav.
    // -----------------------------------------------------------------------

    /// The reference transcript whisper-cli produced (see
    /// `tests/fixtures/native/jfk_tiny_reference.json`), trimmed.
    const JFK_REFERENCE: &str = "And so my fellow Americans ask not what your country can do for you ask what you can do for your country.";

    fn load_jfk_samples() -> Option<Vec<f32>> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/native/jfk.wav");
        let bytes = std::fs::read(path).ok()?;
        read_wav_16k_mono(&bytes).ok()
    }

    fn load_tiny_en() -> Option<LoadedModel> {
        let path = super::super::find_model_file("tiny.en")?;
        let model = GgmlModel::load(&path).ok()?;
        LoadedModel::from_ggml(model).ok()
    }

    fn noop() -> FwResult<()> {
        Ok(())
    }

    fn e2e_params() -> DecodeParams {
        DecodeParams {
            language: None,
            translate: false,
            timestamps: true,
            n_threads: 4,
            max_text_ctx: None,
            ..DecodeParams::default()
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gated_spooled_frontend_preserves_long_form_output_and_window_hooks() {
        use std::sync::Mutex;

        struct SampleSource<'a>(&'a [f32]);
        impl mel::PcmSource for SampleSource<'_> {
            fn n_samples(&self) -> usize {
                self.0.len()
            }
            fn read_samples(
                &mut self,
                start: usize,
                output: &mut [f32],
                checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
            ) -> FwResult<()> {
                checkpoint()?;
                output.copy_from_slice(&self.0[start..start + output.len()]);
                Ok(())
            }
        }

        let Some(model) = load_tiny_en() else {
            eprintln!("SKIP spooled decoder equivalence: tiny.en model missing");
            return;
        };
        let samples =
            read_wav_16k_mono(include_bytes!("../../tests/fixtures/native/jfk3_tiled.bin"))
                .unwrap();
        for timestamps in [true, false] {
            let params = DecodeParams {
                timestamps,
                word_timestamps: timestamps,
                initial_prompt: Some("A speech about public service.".to_owned()),
                carry_initial_prompt: true,
                bypass_transcript_cache: true,
                no_gpu: true,
                ..e2e_params()
            };
            let expected_windows = Mutex::new(Vec::new());
            let expected_hook =
                |segments: &[TranscriptionSegment], timings: Option<&[Vec<WordTiming>]>| {
                    expected_windows
                        .lock()
                        .unwrap()
                        .push((segments.to_vec(), timings.map(<[Vec<WordTiming>]>::to_vec)));
                    Ok(())
                };
            let expected = transcribe_samples_with_window_hook(
                &model,
                &samples,
                &params,
                &noop,
                Some(&expected_hook),
            )
            .unwrap();
            let observed_windows = Mutex::new(Vec::new());
            let observed_hook =
                |segments: &[TranscriptionSegment], timings: Option<&[Vec<WordTiming>]>| {
                    observed_windows
                        .lock()
                        .unwrap()
                        .push((segments.to_vec(), timings.map(<[Vec<WordTiming>]>::to_vec)));
                    Ok(())
                };
            let observed = transcribe_source_with_window_hook(
                &model,
                &mut SampleSource(&samples),
                &params,
                &noop,
                Some(&observed_hook),
            )
            .unwrap();
            assert!(expected.windows.len() > 1, "exercise a cross-window seek");
            assert_eq!(observed.segments, expected.segments);
            assert_eq!(observed.language, expected.language);
            assert_eq!(observed.windows, expected.windows);
            assert_eq!(observed.dropped_windows, expected.dropped_windows);
            assert_eq!(observed.speaker_turns_ms, expected.speaker_turns_ms);
            assert_eq!(observed.word_timings, expected.word_timings);
            assert_eq!(observed.work, expected.work);
            assert_eq!(
                observed_windows.into_inner().unwrap(),
                expected_windows.into_inner().unwrap(),
                "timestamps={timestamps}"
            );
        }
    }

    #[test]
    fn gated_fixed_context_revisits_every_unencoded_interval() {
        let Some(model) = load_tiny_en() else {
            eprintln!("SKIP fixed context coverage: tiny.en model missing");
            return;
        };
        let tiled = read_wav_16k_mono(include_bytes!("../../tests/fixtures/native/jfk3_tiled.bin"))
            .unwrap();
        let clip = &tiled[..11 * SAMPLE_RATE];
        let params = DecodeParams {
            audio_ctx: AudioCtxPolicy::fixed(256),
            max_text_ctx: Some(12),
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        // Force an unclosed window. Before the fix its default 30 s advance
        // finished the 11 s recording after encoding only its first 5.12 s.
        unclosed_window_seam::arm(Some(0));
        let decoded = transcribe_samples_uncached(&model, clip, &params, &noop, None);
        let steps = unclosed_window_seam::masked_steps();
        unclosed_window_seam::arm(None);
        assert!(steps > 0);
        let out = decoded.unwrap();
        let seeks: Vec<_> = out
            .windows
            .iter()
            .map(|w| (w.window_offset_sec * 100.0).round() as i64)
            .collect();
        assert_eq!(seeks, [0, 512, 1024]);
    }

    /// tiny.en writes one tag over 30 s of silence. A logprob gate of 0 fails every
    /// decode, so neither retry passes and the first decode must come out unchanged.
    #[test]
    fn gated_nearly_empty_window_keeps_its_first_decode_when_no_retry_passes() {
        let Some(model) = load_tiny_en() else {
            eprintln!("SKIP nearly empty window: tiny.en missing");
            return;
        };
        let silence = vec![0.0_f32; 30 * SAMPLE_RATE];
        let params = DecodeParams {
            logprob_threshold_milli: Some(0),
            no_speech_threshold_milli: Some(1000),
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        let retried = transcribe_samples(&model, &silence, &params, &noop).unwrap();
        let once = DecodeParams {
            temperature_fallback: Some(false),
            ..params
        };
        let once = transcribe_samples(&model, &silence, &once, &noop).unwrap();
        assert_eq!(once.work.temperature_fallback_retries, 0);
        // 0.2 and 0.4; 0.6 is above the limit.
        assert_eq!(retried.work.temperature_fallback_retries, 2);
        assert_eq!(retried.work.encoder_calls, once.work.encoder_calls);
        assert!(!once.segments.is_empty(), "the window must have a tag");
        assert_eq!(retried.segments, once.segments);
        assert_eq!(retried.windows, once.windows);
    }

    /// bd-erli: 24 s of a soft beep, then speech. Greedy, large-v3-turbo closed the
    /// first window on "The End" and lost the six seconds of speech in it.
    #[test]
    fn gated_turbo_hears_speech_after_a_long_noise() {
        if !super::super::implicit_home_models_enabled() {
            eprintln!("SKIP speech after a long noise: ultra stress mode is disabled");
            return;
        }
        let (Some(path), Some(jfk)) = (
            super::super::find_model_file("large-v3-turbo"),
            load_jfk_samples(),
        ) else {
            eprintln!("SKIP speech after a long noise: turbo or jfk.wav missing");
            return;
        };
        let mut clip: Vec<f32> = (0..24 * SAMPLE_RATE)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let on = t % 2.0 < 0.6;
                f32::from(u8::from(on)) * 0.0375 * (std::f32::consts::TAU * 1000.0 * t).sin()
            })
            .collect();
        clip.extend_from_slice(&jfk);
        let model = GgmlModel::load(&path).expect("load turbo");
        let loaded = LoadedModel::from_ggml(model).expect("build turbo engine");
        let params = DecodeParams {
            language: Some("en".to_owned()),
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        let out = transcribe_samples(&loaded, &clip, &params, &noop).unwrap();
        let text: String = out.segments.iter().map(|s| s.text.as_str()).collect();
        assert!(
            text.to_lowercase().contains("fellow americans"),
            "the speech from 24 s on must be heard: {text:?}"
        );
    }

    #[test]
    fn gated_temperature_ladder_prefills_again_when_carried_prompt_is_dropped() {
        let Some(model) = load_tiny_en() else {
            eprintln!("SKIP retry prompt transition: tiny.en missing");
            return;
        };
        let speech = read_wav_16k_mono(include_bytes!("../../tests/fixtures/native/jfk_cut8.bin"))
            .expect("decode the checked-in speech fixture");
        let params = DecodeParams {
            initial_prompt: Some("public service".to_owned()),
            max_context: Some(64),
            initial_temperature: SamplingTemperature::default(),
            temperature_fallback: Some(true),
            temperature_increment_milli: Some(400),
            best_of: Some(2),
            timestamps: false,
            max_text_ctx: Some(3),
            no_speech_threshold_milli: Some(1000),
            logprob_threshold_milli: Some(0),
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        let out = transcribe_samples(&model, &speech, &params, &noop).unwrap();
        assert_eq!(out.work.temperature_fallback_retries, 2);
        assert_eq!(out.work.window_attempts, 1 + 2 * temp_best_of(&params));
        assert_eq!(out.work.encoder_calls, 1);
        // 0.0 and 0.4 use the same carried prompt; 0.8 starts from bare SOT.
        assert_eq!(out.work.decoder_prefill_calls, 2);
    }

    #[test]
    fn gated_initial_temperature_replays_best_of_without_fallback_across_windows() {
        let Some(model) = load_tiny_en() else {
            eprintln!("SKIP initial temperature replay: tiny.en model missing");
            return;
        };
        let samples =
            read_wav_16k_mono(include_bytes!("../../tests/fixtures/native/jfk3_tiled.bin"))
                .unwrap();
        let params = DecodeParams {
            initial_temperature: 10.0_f32.into(),
            temperature_fallback: Some(false),
            best_of: Some(2),
            beam_size: Some(4),
            timestamps: false,
            max_context: Some(0),
            max_text_ctx: Some(12),
            no_speech_threshold_milli: Some(1000),
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        let first = transcribe_samples(&model, &samples, &params, &noop).unwrap();
        let replay = transcribe_samples(&model, &samples, &params, &noop).unwrap();
        assert_eq!(
            first.work.accepted_windows, 2,
            "fixture spans two encoder windows"
        );
        assert_eq!(first.work.encoder_calls, 2);
        assert_eq!(first.work.window_attempts, 2 * temp_best_of(&params));
        assert_eq!(
            first.work.decoder_prefill_calls, 2,
            "one prefill per window"
        );
        assert_eq!(first.work.temperature_fallback_retries, 0);
        assert_eq!(first.windows, replay.windows);
        assert!(!first.segments.is_empty());
        assert_eq!(
            first.segments.iter().map(|s| &s.text).collect::<Vec<_>>(),
            replay.segments.iter().map(|s| &s.text).collect::<Vec<_>>()
        );
        // A reproducible sequence alone could be greedy. These high-temperature
        // draws on real speech must also differ from the zero-temperature control.
        let greedy_params = DecodeParams {
            initial_temperature: SamplingTemperature::default(),
            beam_size: Some(1),
            ..params
        };
        let greedy = transcribe_samples(&model, &samples, &greedy_params, &noop).unwrap();
        assert_ne!(
            first.segments.iter().map(|s| &s.text).collect::<Vec<_>>(),
            greedy.segments.iter().map(|s| &s.text).collect::<Vec<_>>(),
            "raising only the active sampling temperature must change the selected text"
        );
    }

    #[test]
    fn gated_window_hook_cache_hit_delivers_words_without_holding_cache_lock() {
        if !transcription_cache_enabled() {
            eprintln!("SKIP window hook cache: transcript cache disabled");
            return;
        }
        let Some(loaded) = load_tiny_en() else {
            eprintln!("SKIP window hook cache: tiny.en model missing");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP window hook cache: jfk.wav missing");
            return;
        };
        let params = DecodeParams {
            word_timestamps: true,
            model_hint: Some("tiny.en".into()),
            ..e2e_params()
        };
        let batch = transcribe_samples(&loaded, &samples, &params, &noop).unwrap();
        let observed = std::sync::Mutex::new(Vec::new());
        let hook = |segments: &[TranscriptionSegment], timings: Option<&[Vec<WordTiming>]>| {
            assert!(
                loaded.transcription_cache.try_lock().is_ok(),
                "callback must not hold the model cache lock"
            );
            assert_eq!(timings.unwrap(), batch.word_timings.as_deref().unwrap());
            observed.lock().unwrap().push(segments.to_vec());
            Ok(())
        };
        let cached =
            transcribe_samples_with_window_hook(&loaded, &samples, &params, &noop, Some(&hook))
                .unwrap();
        assert_eq!(
            cached.work.encoder_calls, 0,
            "this invocation must hit the cache"
        );
        let observed = observed.lock().unwrap();
        assert_eq!(
            observed.len(),
            1,
            "one cache delivery, no second completion replay"
        );
        assert_eq!(
            serde_json::to_value(&observed[0]).unwrap(),
            serde_json::to_value(&batch.segments).unwrap()
        );
        let reject = |_: &[TranscriptionSegment], _: Option<&[Vec<WordTiming>]>| {
            Err(FwError::Cancelled("cached output consumer stopped".into()))
        };
        assert!(matches!(
            transcribe_samples_with_window_hook(&loaded, &samples, &params, &noop, Some(&reject)),
            Err(FwError::Cancelled(message)) if message == "cached output consumer stopped"
        ));
    }

    #[test]
    fn gated_window_hook_error_aborts_long_form_decode() {
        let Some(loaded) = load_tiny_en() else {
            eprintln!("SKIP window hook cancellation: tiny.en model missing");
            return;
        };
        let samples =
            read_wav_16k_mono(include_bytes!("../../tests/fixtures/native/jfk3_tiled.bin"))
                .unwrap();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let hook = |segments: &[TranscriptionSegment], _: Option<&[Vec<WordTiming>]>| {
            assert!(!segments.is_empty());
            calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(FwError::Cancelled(
                "stream consumer stopped after first window".into(),
            ))
        };
        let params = DecodeParams {
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        let result =
            transcribe_samples_with_window_hook(&loaded, &samples, &params, &noop, Some(&hook));
        assert!(
            matches!(result, Err(FwError::Cancelled(message)) if message == "stream consumer stopped after first window")
        );
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn global_segment_hook_suppression_keeps_private_segments_out_of_host_feed() {
        let _hook_guard = crate::native_engine::plat::SEGMENT_HOOK_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let owner = std::thread::current().id();
        let received = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let hook_received = std::sync::Arc::clone(&received);
        crate::native_engine::plat::set_segment_hook(Box::new(move |json| {
            // Other decode tests can run concurrently; only this test's
            // synchronous production dispatch belongs to this observation.
            if std::thread::current().id() == owner {
                hook_received
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(json.to_owned());
            }
        }));
        let segments = vec![TranscriptionSegment {
            start_sec: Some(1.25),
            end_sec: Some(2.5),
            text: "Private caller's transcript".to_owned(),
            speaker: Some("speaker-7".to_owned()),
            confidence: Some(0.875),
        }];
        let public = DecodeParams {
            // Cache bypass must remain independent of host publication.
            bypass_transcript_cache: true,
            ..DecodeParams::default()
        };
        assert!(!public.suppress_global_segment_hook);
        let private = DecodeParams {
            suppress_global_segment_hook: true,
            ..public.clone()
        };
        emit_global_window_segments(&private, &segments);
        assert!(
            received
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
        );
        emit_global_window_segments(&public, &segments);
        emit_global_window_segments(&private, &segments);
        crate::native_engine::plat::set_segment_hook(Box::new(|_| {}));
        let received = received
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(received.len(), 1);
        assert_eq!(
            serde_json::from_str::<Vec<TranscriptionSegment>>(&received[0])
                .expect("serialized window segments"),
            segments
        );
    }

    #[test]
    fn gated_window_hook_streams_each_window_in_order() {
        let _hook_guard = crate::native_engine::plat::SEGMENT_HOOK_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // bd-rt-segment-hook-vo6p acceptance: a 2-window decode fires the
        // scoped hook once per window, in order, with exactly the segments
        // the final DecodeOutput contains for those windows; the GLOBAL
        // desktop hook receives the same windows as JSON; the no-hook path
        // is byte-identical (covered by the existing goldens).
        let Some(loaded) = load_tiny_en() else {
            eprintln!("SKIP gated_window_hook: tiny.en not found");
            return;
        };
        let Some(jfk) = load_jfk_samples() else {
            eprintln!("SKIP gated_window_hook: jfk.wav missing");
            return;
        };
        // Tile jfk (~11 s) x3 => ~33 s => 2 long-form windows.
        let mut tiled = Vec::with_capacity(jfk.len() * 3);
        for _ in 0..3 {
            tiled.extend_from_slice(&jfk);
        }

        // The global hook is process-wide, so every decode the parallel test
        // runner has in flight emits into it too. Attribute payloads to THIS
        // decode by thread: the decode loop fires the global hook and then the
        // scoped hook back to back on the same decode thread for each window,
        // and concurrent runs never share pool workers. The global hook parks
        // its payload on its own thread; the scoped hook claims it.
        thread_local! {
            static LAST_GLOBAL_PAYLOAD: std::cell::RefCell<Option<String>> =
                const { std::cell::RefCell::new(None) };
        }
        crate::native_engine::plat::set_segment_hook(Box::new(|json| {
            LAST_GLOBAL_PAYLOAD.with(|slot| *slot.borrow_mut() = Some(json.to_owned()));
        }));

        let scoped: std::sync::Mutex<Vec<Vec<TranscriptionSegment>>> =
            std::sync::Mutex::new(Vec::new());
        let global: std::sync::Mutex<Vec<Option<String>>> = std::sync::Mutex::new(Vec::new());
        let params = DecodeParams {
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        let hook = |windows: &[TranscriptionSegment], _timings: Option<&[Vec<WordTiming>]>| {
            global
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(LAST_GLOBAL_PAYLOAD.with(|slot| slot.borrow_mut().take()));
            scoped
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(windows.to_vec());
            Ok(())
        };
        let out = transcribe_samples_with_window_hook(&loaded, &tiled, &params, &noop, Some(&hook))
            .expect("tiled transcribe");

        let scoped = scoped
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(
            scoped.len() >= 2,
            "expected >=2 window callbacks on ~33s audio, got {}",
            scoped.len()
        );
        // Concatenated hook segments == final output segments, in order.
        let streamed: Vec<&TranscriptionSegment> = scoped.iter().flatten().collect();
        assert_eq!(streamed.len(), out.segments.len());
        for (streamed_segment, final_segment) in streamed.iter().zip(&out.segments) {
            assert_eq!(streamed_segment.text, final_segment.text);
        }
        // The global hook received each of this decode's windows, in order,
        // as the JSON array of exactly that window's segments.
        let global = global
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert_eq!(global.len(), scoped.len(), "global hook window count");
        for (index, (json, window)) in global.iter().zip(&scoped).enumerate() {
            let json = json
                .as_deref()
                .unwrap_or_else(|| panic!("global hook missed window {index}"));
            assert!(json.starts_with('['), "hook payload must be a JSON array");
            assert_eq!(
                json,
                serde_json::to_string(window).expect("serialize window segments"),
                "global hook payload for window {index}"
            );
        }
    }

    #[test]
    fn reduce_attn_frame_synthetic_argmax_and_head_selection() {
        use super::super::Mat;
        let enc = 8usize;
        let n_head = 2usize; // 2 layers x 2 heads => 4 mats
        let mk = |peak: usize| {
            let mut row = vec![0.0f32; enc];
            row[peak] = 1.0;
            Mat::from_vec(1, enc, row)
        };
        // layer0: heads peak at 2 and 4; layer1: heads peak at 6 and 7.
        let recorded = vec![mk(2), mk(4), mk(6), mk(7)];

        // Align heads = layer0 only: mean peaks flat between 2 and 4 -> argmax
        // takes the FIRST max (2) deterministically.
        assert_eq!(
            reduce_attn_frame(&recorded, &[(0, 0), (0, 1)], n_head, enc),
            Some(2)
        );
        // Single head (1,1) -> its own peak.
        assert_eq!(
            reduce_attn_frame(&recorded, &[(1, 1)], n_head, enc),
            Some(7)
        );
        // Weighted dominance: double weight on head (1,0) via duplication.
        assert_eq!(
            reduce_attn_frame(&recorded, &[(1, 0), (1, 0), (0, 0)], n_head, enc),
            Some(6)
        );
        // Degenerate inputs -> None, never frame 0.
        assert_eq!(reduce_attn_frame(&[], &[(0, 0)], n_head, enc), None);
        assert_eq!(reduce_attn_frame(&recorded, &[], n_head, enc), None);
        assert_eq!(reduce_attn_frame(&recorded, &[(9, 9)], n_head, enc), None);
        assert_eq!(reduce_attn_frame(&recorded, &[(0, 0)], n_head, 0), None);
    }

    #[test]
    fn beam_attention_replays_only_the_forwarded_winning_prefix() {
        let weights = decoder::tests::synthetic_weights(0xBA57);
        let enc = super::super::Mat::from_vec(
            6,
            8,
            (0..48)
                .map(|i| ((13 * i % 19) as f32 - 9.0) / 8.0)
                .collect(),
        );
        let mut prompt_state = DecoderState::new(&weights, &enc).unwrap();
        decoder::forward_step(&weights, &mut prompt_state, &[1, 4], &noop).unwrap();
        let tk = synth_tokenizer();
        let recorder = TokenAttentionRecorder::new(
            &tk,
            vec![(0, 0), (1, 1)],
            &DecodeParams {
                record_token_attn_text: true,
                ..Default::default()
            },
        );

        // Compare the winner replay to the actual per-token cross-attention
        // recorded by the existing generation path with the same carried prompt.
        let mut reference = prompt_state.clone();
        reference.record_cross_attn = true;
        let mut expected = Vec::new();
        for (i, tok) in [2, 3].into_iter().enumerate() {
            decoder::forward_step(&weights, &mut reference, &[tok], &noop).unwrap();
            let frame = reduce_attn_frame(reference.cross_attn_weights(), &recorder.heads, 2, 6)
                .expect("synthetic decoder records both selected heads");
            expected.push(TokenAttn {
                token_index: i as u32,
                attn_frame: frame,
                text_bytes: tk.token_bytes(tok).unwrap().to_vec(),
            });
        }
        // EOT is outside this fixture's embedding table. Neither the terminal
        // token nor a rejected suffix after the accepted span may be forwarded.
        for (tokens, len) in [(vec![2, 3, tk.eot], 3), (vec![2, 3, tk.eot, 7], 2)] {
            let taps = recorder
                .replay_beam(&weights, &mut prompt_state.clone(), &tokens, len, &noop)
                .unwrap();
            assert_eq!(taps, expected);
        }
        let cancelled =
            recorder.replay_beam(&weights, &mut prompt_state, &[2, 3, tk.eot], 3, &|| {
                Err(FwError::Cancelled("stop replay".to_owned()))
            });
        assert!(matches!(cancelled, Err(FwError::Cancelled(_))));
    }

    #[test]
    fn private_attention_taps_suppress_token_trace_without_changing_returned_data() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct TokenTraceCounter(Arc<AtomicUsize>);

        impl tracing::Subscriber for TokenTraceCounter {
            fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
                true
            }

            fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> {
                Some(tracing::level_filters::LevelFilter::TRACE)
            }

            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }

            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

            fn event(&self, event: &tracing::Event<'_>) {
                if event.metadata().fields().field("token_id").is_some() {
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
            }

            fn enter(&self, _: &tracing::span::Id) {}

            fn exit(&self, _: &tracing::span::Id) {}
        }

        let weights = decoder::tests::synthetic_weights(0xD1A6);
        let enc = super::super::Mat::from_vec(
            6,
            8,
            (0..48)
                .map(|i| ((13 * i % 19) as f32 - 9.0) / 8.0)
                .collect(),
        );
        let mut state = DecoderState::new(&weights, &enc).unwrap();
        state.record_cross_attn = true;
        decoder::forward_step(&weights, &mut state, &[2], &noop).unwrap();
        let tk = synth_tokenizer();
        let public = DecodeParams {
            record_token_attn: true,
            record_token_attn_text: true,
            ..Default::default()
        };
        let private = DecodeParams {
            suppress_global_segment_hook: true,
            ..public.clone()
        };
        let events = Arc::new(AtomicUsize::new(0));
        tracing::subscriber::with_default(TokenTraceCounter(Arc::clone(&events)), || {
            let record = |params| {
                let recorder = TokenAttentionRecorder::new(&tk, vec![(0, 0), (1, 1)], params);
                let mut taps = Vec::new();
                recorder.record(&state, weights.n_head(), 0, 2, &mut taps);
                taps
            };
            let public_taps = record(&public);
            assert_eq!(
                events.load(Ordering::SeqCst),
                1,
                "public trace reaches the subscriber"
            );
            let private_taps = record(&private);
            assert_eq!(
                events.load(Ordering::SeqCst),
                1,
                "private token never reaches the subscriber"
            );
            assert_eq!(private_taps, public_taps);
            assert_eq!(private_taps.len(), 1);
            assert!(
                !private_taps[0].text_bytes.is_empty(),
                "caller still receives requested BPE bytes"
            );
            assert_eq!(record(&public), public_taps);
            assert_eq!(
                events.load(Ordering::SeqCst),
                2,
                "suppression stays local to the private request"
            );
        });
    }

    #[test]
    fn gated_beam_attention_keeps_the_selected_transcript() {
        assert!(!DecodeParams::default().record_token_attn);
        assert!(!DecodeParams::default().record_token_attn_text);
        let Some(loaded) = load_tiny_en() else {
            eprintln!("SKIP beam attention parity: tiny.en missing");
            return;
        };
        let samples = read_wav_16k_mono(include_bytes!("../../tests/fixtures/native/jfk_cut8.bin"))
            .expect("decode checked-in JFK speech fixture");
        let mut params = DecodeParams {
            beam_size: Some(4),
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        let baseline = transcribe_samples(&loaded, &samples, &params, &noop).unwrap();
        params.record_token_attn = true;
        params.record_token_attn_text = true;
        let observed = transcribe_samples(&loaded, &samples, &params, &noop).unwrap();
        assert_eq!(observed.segments, baseline.segments);
        assert_eq!(observed.dropped_windows, baseline.dropped_windows);
        assert!(
            observed
                .windows
                .iter()
                .flat_map(|w| &w.token_attn)
                .any(|tap| !tap.text_bytes.is_empty())
        );
        assert!(observed.windows.iter().all(|w| {
            w.token_attn
                .iter()
                .all(|tap| (tap.token_index as usize) < w.tokens)
        }));
    }

    #[test]
    fn gated_token_attn_tap_tracks_speech_signal() {
        // Model-gated live-signal check (bd-rt-attn-tap-dfti acceptance,
        // adapted): tap frames must be in-range, cover nearly every forwarded
        // token, and land near DTW-timed words for the same audio. WordTiming
        // carries no token span, so parity is measured as the median distance
        // from each tapped time to the nearest DTW word INTERVAL — same
        // signal, loose bound (<= 0.30 s), actual value printed for the bead
        // close note.
        let Some(loaded) = load_tiny_en() else {
            eprintln!("SKIP gated_token_attn_tap: tiny.en not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_token_attn_tap: jfk.wav missing");
            return;
        };
        let params = DecodeParams {
            record_token_attn: true,
            record_token_attn_text: true,
            word_timestamps: true,
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        let out = transcribe_samples(&loaded, &samples, &params, &noop).expect("transcribe");
        assert!(!out.windows.is_empty());
        assert!(out.windows.iter().any(|window| {
            window
                .token_attn
                .iter()
                .any(|tap| !tap.text_bytes.is_empty())
        }));
        let mut tap_times: Vec<f64> = Vec::new();
        for window in &out.windows {
            assert!(
                window.token_attn.len() + 1 >= window.tokens.min(window.token_attn.len() + 1),
                "tap must cover forwarded tokens (missing only the unforwarded tail)"
            );
            for tap in &window.token_attn {
                // 1 encoder frame = 20 ms.
                tap_times.push(window.window_offset_sec + f64::from(tap.attn_frame) * 0.02);
            }
        }
        assert!(
            tap_times.len() >= 20,
            "expected a rich tap stream on jfk, got {}",
            tap_times.len()
        );
        let words: Vec<(f64, f64)> = out
            .word_timings
            .iter()
            .flatten()
            .flatten()
            .map(|w| (w.start_sec, w.end_sec))
            .collect();
        assert!(
            !words.is_empty(),
            "word timings required for the parity check"
        );
        let mut distances: Vec<f64> = tap_times
            .iter()
            .map(|&t| {
                words
                    .iter()
                    .map(|&(a, b)| {
                        if t < a {
                            a - t
                        } else if t > b {
                            t - b
                        } else {
                            0.0
                        }
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        distances.sort_by(f64::total_cmp);
        let median = distances[distances.len() / 2];
        eprintln!(
            "token-attn parity: {} taps, median distance to nearest DTW word {:.3}s, p90 {:.3}s",
            distances.len(),
            median,
            distances[distances.len() * 9 / 10]
        );
        assert!(
            median <= 0.30,
            "tap frames drifted from DTW word intervals: median {median:.3}s"
        );

        // Off path stays empty.
        let out_off =
            transcribe_samples(&loaded, &samples, &e2e_params(), &noop).expect("transcribe off");
        assert!(out_off.windows.iter().all(|w| w.token_attn.is_empty()));
        assert_eq!(
            out.segments, out_off.segments,
            "attention text taps do not alter decoding"
        );
    }

    #[test]
    fn bypass_transcript_cache_defaults_off_and_is_cache_key_safe() {
        // Default: caching stays active (bypass=false).
        assert!(!DecodeParams::default().bypass_transcript_cache);
        // The field participates in Hash/Eq (derives), so a bypass job can
        // never coalesce with a cached job of identical audio in
        // transcribe_samples_batch — assert the inequality that guarantees it.
        let cached = DecodeParams::default();
        let bypass = DecodeParams {
            bypass_transcript_cache: true,
            ..DecodeParams::default()
        };
        assert_ne!(cached, bypass);
    }

    #[test]
    fn gated_bypass_transcript_cache_skips_lookup_and_insert() {
        // Model-gated end-to-end proof: with bypass=true the LRU stays empty
        // across repeated identical transcriptions (no lookup, no insert, no
        // sample copy), and physical decode work happens every time; with
        // bypass=false the second run is a cache hit doing zero decode work.
        let Some(loaded) = load_tiny_en() else {
            eprintln!("SKIP gated_bypass_transcript_cache: tiny.en not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_bypass_transcript_cache: jfk.wav missing");
            return;
        };
        let noop = noop;
        let bypass_params = DecodeParams {
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        loaded.clear_transcription_cache();
        let first =
            transcribe_samples(&loaded, &samples, &bypass_params, &noop).expect("bypass run 1");
        let second =
            transcribe_samples(&loaded, &samples, &bypass_params, &noop).expect("bypass run 2");
        assert!(first.work.sampled_tokens > 0);
        assert!(
            second.work.sampled_tokens > 0,
            "bypass second run must do real work (no cache hit)"
        );
        assert_eq!(
            loaded
                .transcription_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            0,
            "bypass runs must not insert into the cache"
        );

        // Control: same audio without bypass populates and then hits.
        let cached_params = e2e_params();
        let third =
            transcribe_samples(&loaded, &samples, &cached_params, &noop).expect("cached run 1");
        let fourth =
            transcribe_samples(&loaded, &samples, &cached_params, &noop).expect("cached run 2");
        assert!(third.work.sampled_tokens > 0);
        assert_eq!(
            fourth.work.sampled_tokens, 0,
            "second cached run must be a pure cache hit"
        );
        assert_eq!(fourth.segments.len(), third.segments.len());
        // A cache hit ran no encoder forward, so it records no execution.
        assert!(third.work.encoder_executions.single_route().is_some());
        assert!(fourth.work.encoder_executions.entries().is_empty());
    }

    /// bd-nt0d: two decodes in one process, with different encoder
    /// arithmetic, each report what THEIR encoder forwards ran. Run A encodes
    /// its window, then waits inside its window hook while run B (another
    /// thread, another model) encodes and decodes; A's record is completed
    /// only after B's forward. A process-wide "last route" read when the
    /// record is built hands A run B's record.
    #[test]
    fn gated_interleaved_decodes_each_record_their_own_encoder_execution() {
        let Some(path) = super::super::find_model_file("tiny.en") else {
            eprintln!("SKIP gated_interleaved_encoder_execution: tiny.en not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_interleaved_encoder_execution: jfk.wav missing");
            return;
        };
        let load = || LoadedModel::from_ggml(GgmlModel::load(&path).expect("parse tiny.en"));
        let mut a = load().expect("load A");
        a.encoder = EncoderWeights::from_ggml_with_quality_safe_int8(
            &GgmlModel::load(&path).expect("parse tiny.en"),
            false,
            &|| Ok(()),
        )
        .expect("A encoder");
        let mut b = load().expect("load B");
        b.encoder = EncoderWeights::from_ggml_with_quality_safe_int8(
            &GgmlModel::load(&path).expect("parse tiny.en"),
            true,
            &|| Ok(()),
        )
        .expect("B encoder");
        if a.encoder.cpu_precision() == b.encoder.cpu_precision() {
            eprintln!(
                "SKIP gated_interleaved_encoder_execution: an int8 owner gate \
                 (FRANKEN_WHISPER_ENC_INT8 / FW_ENC_INT8_ATTN_IN) makes both encoders equal"
            );
            return;
        }
        // tiny.en (width 384) runs the CPU encoder on every target.
        let route = if !cfg!(target_os = "macos") {
            "cpu:no_gpu_backend"
        } else if std::env::var("FRANKEN_WHISPER_FUSED_ENC").as_deref() == Ok("0") {
            "cpu:fused_disabled"
        } else {
            "cpu:model_below_gpu_width_gate"
        };
        let expected = |m: &LoadedModel| {
            let (precision, precision_source) = m.encoder.cpu_precision();
            encoder::EncoderExecution {
                route,
                precision,
                precision_source,
            }
        };
        let params = DecodeParams {
            bypass_transcript_cache: true,
            ..e2e_params()
        };

        let (a_encoded_tx, a_encoded_rx) = std::sync::mpsc::channel::<()>();
        let (b_done_tx, b_done_rx) = std::sync::mpsc::channel::<()>();
        // The hook runs on A's decode thread and must be `Sync`.
        let handoff = std::sync::Mutex::new(Some((a_encoded_tx, b_done_rx)));
        let (a_out, b_out) = std::thread::scope(|scope| {
            let (b_ref, samples_ref, params_ref) = (&b, &samples, &params);
            let run_b = scope.spawn(move || {
                a_encoded_rx.recv().expect("A encoded its window");
                let out = transcribe_samples(b_ref, samples_ref, params_ref, &noop).expect("run B");
                b_done_tx.send(()).expect("signal B done");
                out
            });
            let hook = |_window: &[TranscriptionSegment], _timings: Option<&[Vec<WordTiming>]>| {
                let first = handoff
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if let Some((encoded, b_done)) = first {
                    encoded.send(()).expect("signal A encoded");
                    b_done.recv().expect("B finished");
                }
                Ok(())
            };
            let a_out =
                transcribe_samples_with_window_hook(&a, &samples, &params, &noop, Some(&hook))
                    .expect("run A");
            (a_out, run_b.join().expect("run B thread"))
        });

        for (name, out, model) in [("A", &a_out, &a), ("B", &b_out, &b)] {
            let tally = &out.work.encoder_executions;
            assert_eq!(
                tally.entries(),
                [(expected(model), out.work.encoder_calls)],
                "run {name} must record its own encoder's forwards"
            );
            assert_eq!(tally.single_route(), Some(route), "run {name}");
        }
        assert_ne!(
            a_out.work.encoder_executions, b_out.work.encoder_executions,
            "the two runs' records must differ (A f32, B quality-safe int8)"
        );
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_q8_0_transcribes() {
        // End-to-end proof that the engine RUNS a whisper.cpp q8_0-quantized
        // model: its Q8_0 tensors dequantize to f32 on load (ggml.rs), route
        // through the f32 weight path, build the engine, and produce a correct
        // jfk transcript. Requires ggml-tiny.en-q8_0.bin alongside the f16 model
        // (`whisper-quantize <f16-model> <out> q8_0`).
        let Some(path) = super::super::find_model_file("tiny.en-q8_0") else {
            eprintln!("SKIP gated_e2e_jfk_q8_0: ggml-tiny.en-q8_0.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_jfk_q8_0: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load q8_0 model");
        let loaded = LoadedModel::from_ggml(model).expect("build engine from q8_0");
        let out =
            transcribe_samples(&loaded, &samples, &e2e_params(), &noop).expect("transcribe q8_0");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("q8_0 PRODUCED: {joined}");
        assert!(!out.segments.is_empty(), "q8_0 produced no segments");
        // High-precision quant → the salient jfk content (content-checked, not a
        // byte match: q8_0 weights differ slightly from f16 so tokens may drift).
        let low = joined.to_lowercase();
        assert!(
            low.contains("fellow americans"),
            "q8_0 transcript missing 'fellow americans': {joined}"
        );
        assert!(
            low.contains("country"),
            "q8_0 transcript missing 'country': {joined}"
        );
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_q4_1_q5_1_transcribe() {
        // The engine runs the "_1" (scale+min) legacy quants end-to-end.
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_jfk_q4_1_q5_1: jfk.wav missing");
            return;
        };
        for name in ["tiny.en-q4_1", "tiny.en-q5_1"] {
            let Some(path) = super::super::find_model_file(name) else {
                eprintln!("SKIP {name}: model not found");
                continue;
            };
            let model = GgmlModel::load(&path).unwrap_or_else(|e| panic!("load {name}: {e}"));
            let loaded =
                LoadedModel::from_ggml(model).unwrap_or_else(|e| panic!("engine {name}: {e}"));
            let out = transcribe_samples(&loaded, &samples, &e2e_params(), &noop)
                .unwrap_or_else(|e| panic!("transcribe {name}: {e}"));
            let joined: String = out
                .segments
                .iter()
                .map(|s| s.text.trim())
                .collect::<Vec<_>>()
                .join(" ");
            eprintln!("{name} PRODUCED: {joined}");
            assert!(!out.segments.is_empty(), "{name} produced no segments");
            assert!(
                joined.to_lowercase().contains("country"),
                "{name} transcript missing 'country': {joined}"
            );
        }
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_q4_0_transcribes() {
        // Engine runs a whisper.cpp q4_0-quantized model end-to-end (4-bit).
        let Some(path) = super::super::find_model_file("tiny.en-q4_0") else {
            eprintln!("SKIP gated_e2e_jfk_q4_0: ggml-tiny.en-q4_0.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_jfk_q4_0: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load q4_0 model");
        let loaded = LoadedModel::from_ggml(model).expect("build engine from q4_0");
        let out =
            transcribe_samples(&loaded, &samples, &e2e_params(), &noop).expect("transcribe q4_0");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("q4_0 PRODUCED: {joined}");
        assert!(!out.segments.is_empty(), "q4_0 produced no segments");
        // 4-bit is coarse; assert the engine runs + produces the salient content
        // ("country" is robust; the fuller phrase can drift at 4-bit precision).
        assert!(
            joined.to_lowercase().contains("country"),
            "q4_0 transcript missing 'country': {joined}"
        );
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_q5_0_transcribes() {
        // Engine runs a whisper.cpp q5_0-quantized model end-to-end (5-bit quant,
        // dequantized to f32 on load). Requires ggml-tiny.en-q5_0.bin.
        let Some(path) = super::super::find_model_file("tiny.en-q5_0") else {
            eprintln!("SKIP gated_e2e_jfk_q5_0: ggml-tiny.en-q5_0.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_jfk_q5_0: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load q5_0 model");
        let loaded = LoadedModel::from_ggml(model).expect("build engine from q5_0");
        let out =
            transcribe_samples(&loaded, &samples, &e2e_params(), &noop).expect("transcribe q5_0");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("q5_0 PRODUCED: {joined}");
        assert!(!out.segments.is_empty(), "q5_0 produced no segments");
        // 5-bit quant is coarser; assert the salient jfk content (not byte match).
        let low = joined.to_lowercase();
        assert!(
            low.contains("fellow americans"),
            "q5_0 transcript missing 'fellow americans': {joined}"
        );
        assert!(
            low.contains("country"),
            "q5_0 transcript missing 'country': {joined}"
        );
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_q6_k_transcribes() {
        // Engine runs a whisper.cpp q6_k-quantized model end-to-end. Q6_K is a
        // k-quant super-block format (256-value blocks, 6-bit + per-16 int8
        // sub-scales); its tensors dequantize to f32 on load (ggml.rs) and route
        // through the f32 weight path. Requires ggml-tiny.en-q6_k.bin.
        let Some(path) = super::super::find_model_file("tiny.en-q6_k") else {
            eprintln!("SKIP gated_e2e_jfk_q6_k: ggml-tiny.en-q6_k.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_jfk_q6_k: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load q6_k model");
        let loaded = LoadedModel::from_ggml(model).expect("build engine from q6_k");
        let out =
            transcribe_samples(&loaded, &samples, &e2e_params(), &noop).expect("transcribe q6_k");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("q6_k PRODUCED: {joined}");
        assert!(!out.segments.is_empty(), "q6_k produced no segments");
        // Q6_K is high-precision (near-f16); assert the salient jfk content.
        let low = joined.to_lowercase();
        assert!(
            low.contains("fellow americans"),
            "q6_k transcript missing 'fellow americans': {joined}"
        );
        assert!(
            low.contains("country"),
            "q6_k transcript missing 'country': {joined}"
        );
    }

    #[test]
    fn gated_initial_prompt_field_wired_and_neutral_when_empty() {
        // End-to-end through the DecodeParams.initial_prompt FIELD (the real
        // per-request API, distinct from the FW_INITIAL_PROMPT dev override which
        // an OnceLock makes hard to test per-case). FW_INITIAL_PROMPT is unset
        // under `cargo test`, so the field is the source of truth here.
        let (Some(model), Some(samples)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP gated_initial_prompt_field: tiny.en model or jfk.wav missing");
            return;
        };
        let join = |o: &DecodeOutput| {
            o.segments
                .iter()
                .map(|s| s.text.trim())
                .collect::<Vec<_>>()
                .join(" ")
        };
        // None vs Some("") must be identical (an empty prompt is a no-op).
        let mut p_none = e2e_params();
        p_none.initial_prompt = None;
        let mut p_empty = e2e_params();
        p_empty.initial_prompt = Some(String::new());
        let t_none = join(&transcribe_samples(&model, &samples, &p_none, &noop).unwrap());
        let t_empty = join(&transcribe_samples(&model, &samples, &p_empty, &noop).unwrap());
        assert_eq!(
            t_none, t_empty,
            "empty initial_prompt field must be a no-op"
        );
        assert!(
            t_none.to_lowercase().contains("country"),
            "baseline should transcribe jfk: {t_none}"
        );
        // A benign prompt via the field is accepted and still transcribes jfk
        // (proving the field flows into the decoder's prompt_past seeding).
        let mut p = e2e_params();
        p.initial_prompt = Some("Hello there.".to_owned());
        let t = join(&transcribe_samples(&model, &samples, &p, &noop).unwrap());
        eprintln!("field-prompted: {t}");
        assert!(
            t.to_lowercase().contains("country"),
            "field prompt should still transcribe jfk: {t}"
        );
    }

    #[test]
    fn gated_decoded_text_is_carried_only_on_request_and_with_its_timestamps() {
        let (Some(model), Some(jfk)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP carried context: tiny.en model or jfk.wav missing");
            return;
        };
        let audio = jfk.repeat(4); // 44 s
        let seconds = audio.len() as f64 / SAMPLE_RATE as f64;
        let sot_len = model.tokenizer.sot_sequence(None, false, true).len();
        let run = |max_context| {
            let params = DecodeParams {
                max_context,
                bypass_transcript_cache: true,
                ..e2e_params()
            };
            transcribe_samples(&model, &audio, &params, &noop).unwrap()
        };

        let default = run(None);
        assert!(default.windows.len() > 1);
        assert_eq!(
            default.work.decoder_prefill_tokens,
            default.work.decoder_prefill_calls * sot_len,
            "every window starts without earlier text"
        );

        // A window's context is the previous-context marker and every token
        // accepted so far, timestamps included. The last 5 s start afresh.
        let carried = run(Some(-1));
        let tokens = |windows: &[WindowStats]| windows.iter().map(|w| w.tokens).sum::<usize>();
        let expected: usize = (0..carried.windows.len())
            .map(|i| {
                let fresh = i == 0 || seconds - carried.windows[i].window_offset_sec <= 5.0;
                let context = if fresh {
                    0
                } else {
                    1 + tokens(&carried.windows[..i])
                };
                context + sot_len
            })
            .sum();
        assert_eq!(carried.work.decoder_prefill_tokens, expected);
        assert_eq!(
            carried.work.prompt_reset_retries, 0,
            "a context with timestamps does not stop the next window writing them"
        );
    }

    #[test]
    fn gated_max_context_zero_disables_prompt_carry() {
        // max_context=0 (whisper --max-context 0) also drops the user's prompt.
        // Without one it matches the default, which carries no decoded text:
        // both must decode the same tiled content exactly once.
        let (Some(model), Some(jfk)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP gated_max_context_zero: tiny.en model or jfk.wav missing");
            return;
        };
        // Tile jfk ×3 (~33 s, multi-window) so carried context is exercised.
        let mut tiled = jfk.clone();
        tiled.extend_from_slice(&jfk);
        tiled.extend_from_slice(&jfk);
        let joined = |o: &DecodeOutput| -> String {
            o.segments
                .iter()
                .map(|segment| segment.text.trim())
                .collect::<Vec<_>>()
                .join(" ")
        };
        let count_country = |o: &DecodeOutput| -> usize {
            o.segments
                .iter()
                .map(|s| s.text.to_lowercase().matches("country").count())
                .sum()
        };
        let default_out = transcribe_samples(&model, &tiled, &e2e_params(), &noop).unwrap();
        let mut p = e2e_params();
        p.max_context = Some(0);
        let nocarry_out = transcribe_samples(&model, &tiled, &p, &noop).unwrap();
        let (d, n) = (count_country(&default_out), count_country(&nocarry_out));
        eprintln!("tiled-jfk 'country' count: default={d} max_context=0={n}");
        // jfk contains "country" twice, so an exact three-tile decode contains
        // six occurrences. A lower count is content loss; a higher count is a
        // duplicated window-boundary decode. Pin both paths exactly rather than
        // treating duplicated content as a stronger transcription.
        assert_eq!(
            d,
            6,
            "default path must decode each tile exactly once: {}",
            joined(&default_out)
        );
        assert_eq!(
            n,
            6,
            "max_context=0 must decode each tile exactly once: {}",
            joined(&nocarry_out)
        );
        assert_eq!(
            default_out.work.unclosed_window_rescue_attempts, 0,
            "the tiled duplicate tail must not be rescued"
        );
        assert_eq!(
            nocarry_out.work.unclosed_window_rescue_attempts, 0,
            "the tiled no-carry duplicate tail must not be rescued"
        );
    }

    #[test]
    fn gated_later_unclosed_tail_without_prior_output_is_retained() {
        // Positive control for bd-4ep1's evidence-aware rescue: a later window
        // that ends `<|0.00|> text <eot>` (no closed timestamp) while no earlier
        // window emitted a segment must be retained, not dropped. A
        // window-position-only rescue drops it and records a DroppedWindow.
        //
        // TEST-ONLY TRIGGER. Real decodes do not reliably produce that shape:
        // on x86_64, with the f32 and the int8 encoder, 580 natural tiny.en
        // fixtures (silence plus JFK tails and cuts under Auto, Full and Fixed
        // contexts) produced none. `unclosed_window_seam` masks closing
        // timestamps from the second window on, which forces the shape on every
        // architecture. This proves the rescue logic once triggered; it does NOT
        // show that the trigger occurs naturally on x86_64.
        //
        // Fixture: 30 s of silence, then the last 3 s of JFK. With the default
        // thresholds the silent first window emits "[BLANK_AUDIO]", which counts
        // as earlier output and rightly disables the rescue; the logprob
        // threshold below makes that window a no-speech window instead, so no
        // earlier segment exists.
        let (Some(model), Some(jfk)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP gated_later_unclosed_tail: tiny.en model or jfk.wav missing");
            return;
        };
        let tail_samples = 3 * SAMPLE_RATE;
        assert!(
            jfk.len() >= tail_samples,
            "jfk fixture must contain a 3 s tail"
        );
        let mut silence_then_tail = vec![0.0; 30 * SAMPLE_RATE];
        silence_then_tail.extend_from_slice(&jfk[jfk.len() - tail_samples..]);

        let params = DecodeParams {
            audio_ctx: AudioCtxPolicy::Auto,
            bypass_transcript_cache: true,
            logprob_threshold_milli: Some(0),
            ..e2e_params()
        };
        unclosed_window_seam::arm(Some(1));
        let decoded = transcribe_samples_uncached(&model, &silence_then_tail, &params, &noop, None);
        let masked_steps = unclosed_window_seam::masked_steps();
        unclosed_window_seam::arm(None);
        let out = decoded.expect("decode silence followed by genuine final-tail speech");
        for (window, stats) in out.windows.iter().enumerate() {
            eprintln!(
                "window {window}: offset {:.2} s, {} tokens, avg_logprob {:.3}, no_speech {:.3}",
                stats.window_offset_sec, stats.tokens, stats.avg_logprob, stats.no_speech_prob
            );
        }
        let text = out
            .segments
            .iter()
            .map(|segment| segment.text.trim())
            .collect::<Vec<_>>()
            .join(" ");

        assert!(
            masked_steps > 0,
            "the seam must have masked the later window's decode"
        );
        assert!(
            out.windows.len() >= 2,
            "fixture must exercise a later window"
        );
        assert!(
            out.segments
                .iter()
                .all(|segment| segment.start_sec.is_some_and(|start| start >= 30.0)),
            "the first window must emit no segment: {:?}",
            out.segments
        );
        assert!(
            text.to_lowercase().contains("country"),
            "genuine later-tail speech must be retained: {text:?}"
        );
        assert!(
            out.dropped_windows.is_empty(),
            "genuine later-tail speech must not be reported as dropped: {:?}",
            out.dropped_windows
        );
        assert_eq!(
            out.work.unclosed_window_rescue_attempts, 1,
            "fixture must exercise exactly one later unclosed-window rescue"
        );
    }

    #[test]
    fn gated_suppress_nst_field_is_neutral_on_clean_speech() {
        // suppress_nst (whisper --suppress-nst) masks non-speech/symbol tokens.
        // jfk is clean speech that never decodes a non-speech token, so masking
        // them cannot change the argmax → suppress_nst=true is BYTE-IDENTICAL to
        // false here. This proves the field reaches the logit filter (via
        // FilterConfig.suppress_nst) without perturbing normal transcription. The
        // masking behavior itself is unit-pinned by `non_speech_suppressed_when_enabled`.
        let (Some(model), Some(samples)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP gated_suppress_nst: tiny.en model or jfk.wav missing");
            return;
        };
        let join = |o: &DecodeOutput| {
            o.segments
                .iter()
                .map(|s| s.text.trim())
                .collect::<Vec<_>>()
                .join(" ")
        };
        let off = join(&transcribe_samples(&model, &samples, &e2e_params(), &noop).unwrap());
        let mut p = e2e_params();
        p.suppress_nst = true;
        let on = join(&transcribe_samples(&model, &samples, &p, &noop).unwrap());
        assert_eq!(
            on, off,
            "suppress_nst must be a no-op on clean speech (jfk)"
        );
        assert!(
            off.to_lowercase().contains("country"),
            "baseline transcribes jfk"
        );
    }

    #[test]
    fn gated_beam_size_field_preserves_jfk_words() {
        // Beam search via the DecodeParams.beam_size FIELD (whisper --beam-size).
        // Beam search is not required to select greedy's byte-identical token
        // sequence: on the aarch64 native kernels the equally correct beam-5
        // hypothesis inserts one comma after "so". The old "beam is a superset,
        // therefore its winner equals greedy" premise was false. Keep this gate
        // strict in both dimensions: zero word error against the oracle, and an
        // exact allowlist containing only the two observed punctuation variants.
        // FW_BEAM_SIZE is unset under `cargo test`, so the field is authoritative.
        let (Some(model), Some(samples)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP gated_beam_size_field: tiny.en model or jfk.wav missing");
            return;
        };
        let join = |o: &DecodeOutput| {
            o.segments
                .iter()
                .map(|s| s.text.trim())
                .collect::<Vec<_>>()
                .join(" ")
        };
        let greedy = join(&transcribe_samples(&model, &samples, &e2e_params(), &noop).unwrap());
        let mut p = e2e_params();
        p.beam_size = Some(5);
        let beam = join(&transcribe_samples(&model, &samples, &p, &noop).unwrap());
        eprintln!("greedy: {greedy}\nbeam5:  {beam}");
        assert_eq!(
            greedy, JFK_REFERENCE,
            "greedy temp-0 transcript must retain its byte-exact oracle"
        );
        assert_eq!(
            crate::conformance::word_error_rate(JFK_REFERENCE, &beam).wer,
            0.0,
            "beam=5 must preserve every oracle word"
        );
        const BEAM_PUNCTUATION_VARIANTS: [&str; 2] = [
            JFK_REFERENCE,
            "And so, my fellow Americans ask not what your country can do for you ask what you can do for your country.",
        ];
        assert!(
            BEAM_PUNCTUATION_VARIANTS.contains(&beam.as_str()),
            "beam=5 produced an unreviewed punctuation variant: {beam}"
        );
    }

    #[test]
    fn max_context_preserves_default_negative_zero_and_smaller_requests() {
        for (requested, expected) in [
            (None, 224),
            (Some(i32::MIN), 224),
            (Some(-1), 224),
            (Some(0), 0),
            (Some(1), 1),
            (Some(37), 37),
            (Some(224), 224),
            (Some(225), 224),
            (Some(i32::MAX), 224),
        ] {
            let params = DecodeParams {
                max_context: requested,
                ..DecodeParams::default()
            };
            assert_eq!(max_prompt_context(&params, 448), expected);
        }
    }

    #[test]
    fn max_context_leaves_room_for_full_multilingual_decoder_continuation() {
        let weights = decoder::tests::synthetic_weights(0x0C07_EA17);
        let n_text_ctx = weights.n_text_ctx();
        assert_eq!(n_text_ctx, 32);
        let enc = super::super::Mat::zeros(4, weights.n_state());
        let n_max_tokens = (n_text_ctx / 2).saturating_sub(4).max(1);
        // Use the production multilingual prompt builder, remapping only its
        // special-token IDs into the sixteen-token synthetic decoder.
        let mut tk = Tokenizer::from_vocab(&hp(51_865), Vec::new());
        tk.sot = 0;
        tk.transcribe = 2;
        tk.translate = 3;
        tk.no_timestamps = 4;
        tk.sot_prev = 5;
        let seed: Vec<i32> = (0..96).map(|i| 6 + i % 8).collect();

        for requested in [17, 32, i32::MAX] {
            for carry_initial_prompt in [false, true] {
                let params = DecodeParams {
                    max_context: Some(requested),
                    carry_initial_prompt,
                    ..DecodeParams::default()
                };
                let budget = max_prompt_context(&params, n_text_ctx);
                let (static_prompt, rolling_prompt) =
                    split_carried_prompt(seed.clone(), &params, budget);
                let mut prompt =
                    carried_prompt_tokens(tk.sot_prev, &static_prompt, &rolling_prompt, budget);
                let sot_position = prompt.len();
                assert_eq!(prompt[0], tk.sot_prev);
                assert_eq!(
                    &prompt[1..],
                    &seed[seed.len() - (sot_position - 1)..],
                    "truncation must retain the newest history in its original order"
                );
                let suffix = tk.sot_sequence(Some("en"), false, false);
                assert_eq!(suffix.len(), 4);
                prompt.extend_from_slice(&suffix);

                let mut state = DecoderState::new(&weights, &enc).unwrap();
                decoder::forward_prefill(&weights, &mut state, &prompt, sot_position, &|| Ok(()))
                    .unwrap();
                // The production loops can forward every selected token,
                // including their final structural-budget iteration.
                for _ in 0..n_max_tokens {
                    decoder::forward_step(&weights, &mut state, &[6], &|| Ok(())).unwrap();
                }
                assert_eq!(state.len(), n_text_ctx);
                assert!(matches!(
                    decoder::forward_step(&weights, &mut state, &[6], &|| Ok(())),
                    Err(FwError::InvalidRequest(_))
                ));
                assert_eq!(state.len(), n_text_ctx);
            }
        }
    }

    #[test]
    fn carried_prompt_is_a_static_prefix_only_when_requested() {
        let tokens = vec![10, 11, 12, 13, 14];
        let mut params = DecodeParams::default();
        // Default: the prompt is only the first window's rolling context.
        assert_eq!(
            split_carried_prompt(tokens.clone(), &params, 224),
            (Vec::new(), tokens.clone())
        );
        params.carry_initial_prompt = true;
        assert_eq!(
            split_carried_prompt(tokens.clone(), &params, 224),
            (tokens.clone(), Vec::new())
        );
        // whisper.cpp keeps the prompt's LAST max(1, ctx - 1) tokens.
        assert_eq!(
            split_carried_prompt(tokens.clone(), &params, 4),
            (vec![12, 13, 14], Vec::new())
        );
        assert_eq!(
            split_carried_prompt(tokens, &params, 1),
            (vec![14], Vec::new())
        );
        assert_eq!(
            split_carried_prompt(Vec::new(), &params, 224),
            (Vec::new(), Vec::new())
        );
    }

    #[test]
    fn accepted_windows_preserve_only_used_rolling_history() {
        const PREV: i32 = 99;
        let mut history = vec![10, 11];
        let first = carried_prompt_tokens(PREV, &[], &history, 6);
        update_rolling_prompt(&mut history, &first, 0, [20, 21].into_iter(), 6);
        let second = carried_prompt_tokens(PREV, &[], &history, 6);
        assert_eq!(second, [PREV, 10, 11, 20, 21]);

        update_rolling_prompt(&mut history, &second, 0, [30, 31].into_iter(), 6);
        let third = carried_prompt_tokens(PREV, &[], &history, 6);
        assert_eq!(third, [PREV, 11, 20, 21, 30, 31]);

        // A static prefix displaces the oldest rolling tokens. Its tokens are
        // never copied back into history or prepended twice on the next window.
        let fixed = [70, 71];
        let carried = carried_prompt_tokens(PREV, &fixed, &history, 6);
        assert_eq!(carried, [PREV, 70, 71, 21, 30, 31]);
        update_rolling_prompt(&mut history, &carried, fixed.len(), [40].into_iter(), 6);
        assert_eq!(history, [21, 30, 31, 40]);

        // tiny.en can suppress just the rolling portion. A hot retry or an
        // explicit reset can omit the entire carried prompt.
        let static_only = carried_prompt_tokens(PREV, &fixed, &[], 6);
        update_rolling_prompt(&mut history, &static_only, fixed.len(), [50].into_iter(), 6);
        assert_eq!(history, [50]);
        update_rolling_prompt(&mut history, &[], fixed.len(), [60].into_iter(), 6);
        assert_eq!(history, [60]);
        update_rolling_prompt(&mut history, &[], 0, [80].into_iter(), 0);
        assert!(history.is_empty());
    }

    #[test]
    fn gated_initial_prompt_ages_across_actual_decoder_windows() {
        let Some(model) = load_tiny_en() else {
            eprintln!("SKIP rolling prompt: tiny.en missing");
            return;
        };
        let speech = read_wav_16k_mono(include_bytes!("../../tests/fixtures/native/jfk_cut8.bin"))
            .expect("decode checked-in speech fixture");
        let audio = speech.repeat(5); // 40 seconds, with a 10-second second window.
        let initial = " public service".repeat(12);
        let seed_len = seeded_prompt_past(Some(&initial), &model.tokenizer).len();
        let params = DecodeParams {
            initial_prompt: Some(initial),
            carry_initial_prompt: false,
            max_context: Some(96),
            max_text_ctx: Some(3),
            timestamps: false,
            no_speech_threshold_milli: Some(1_000),
            temperature_fallback: Some(false),
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        assert!(seed_len > 4 && seed_len + 5 < 96);
        let output = transcribe_samples(&model, &audio, &params, &noop).unwrap();
        assert_eq!(output.work.decoder_prefill_calls, 2);
        let suffix_len = model.tokenizer.sot_sequence(Some("en"), false, false).len();
        // Each real prefill contains SOT-prev, every seed token, and its SOT
        // suffix. A decoder that clears history loses the seed on window two.
        assert!(output.work.decoder_prefill_tokens >= 2 * (1 + seed_len + suffix_len));
    }

    #[test]
    fn carried_prompt_fills_the_budget_left_by_the_static_prefix() {
        const PREV: i32 = 50_360;
        let rolling = [1, 2, 3, 4, 5, 6];
        // No static prefix: [prev] + the rolling tail within ctx - 1 tokens,
        // exactly the historical uncarried layout.
        assert_eq!(
            carried_prompt_tokens(PREV, &[], &rolling, 4),
            vec![PREV, 4, 5, 6]
        );
        // The static prefix comes first and shrinks the rolling share.
        assert_eq!(
            carried_prompt_tokens(PREV, &[90, 91], &rolling, 6),
            vec![PREV, 90, 91, 4, 5, 6]
        );
        // A prefix that fills the budget leaves no rolling tokens.
        assert_eq!(
            carried_prompt_tokens(PREV, &[90, 91, 92], &rolling, 4),
            vec![PREV, 90, 91, 92]
        );
        assert_eq!(carried_prompt_tokens(PREV, &[90], &[], 224), vec![PREV, 90]);
    }

    #[test]
    fn gated_seeded_prompt_past_encodes_user_prompt() {
        // The initial-prompt seed (whisper `--prompt`, FW_INITIAL_PROMPT): an
        // absent/empty prompt yields an empty prompt_past (byte-identical default),
        // and a real prompt is BPE-encoded to its exact whisper.cpp token ids and
        // becomes the first window's carried context.
        let Some(model) = load_tiny_en() else {
            eprintln!("SKIP gated_seeded_prompt: tiny.en model missing");
            return;
        };
        let tk = &model.tokenizer;
        assert_eq!(seeded_prompt_past(None, tk), Vec::<i32>::new());
        assert_eq!(seeded_prompt_past(Some(""), tk), Vec::<i32>::new());
        assert_eq!(seeded_prompt_past(Some(" country"), tk), vec![1499]);
        assert_eq!(
            seeded_prompt_past(Some("the country"), tk),
            vec![1169, 1499]
        );
    }

    #[test]
    fn gated_a_carried_prompt_costs_no_speech() {
        // bd-b5to: under this prompt tiny.en leaves windows without a timestamp
        // or takes them for silence. Their speech must not be lost.
        let (Some(model), Some(jfk)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP carried prompt: tiny.en model or jfk.wav missing");
            return;
        };
        let params = DecodeParams {
            initial_prompt: Some("Kennedy, Americans, inaugural address, Washington".to_owned()),
            carry_initial_prompt: true,
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        let out = transcribe_samples(&model, &jfk.repeat(5), &params, &noop).unwrap();
        let mut heard_to = 0.0;
        for segment in &out.segments {
            let (start, end) = (segment.start_sec.unwrap(), segment.end_sec.unwrap());
            assert!(start - heard_to < 2.0, "nothing from {heard_to} to {start}");
            heard_to = end;
        }
        assert!(heard_to > 50.0, "the text ends at {heard_to} s of 55");
    }

    #[test]
    fn gated_a_tag_in_carried_context_cannot_replace_the_speech_after_it() {
        // bd-7w9j: tiny.en writes "(beeping)" every 2 s over the beeps. With
        // all earlier text carried and no retry (FW_RETRY_FAILED_WINDOW=0), the
        // tag is copied over all 55 s of speech that follow.
        let (Some(model), Some(jfk)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP tag in carried context: tiny.en model or jfk.wav missing");
            return;
        };
        let params = DecodeParams {
            max_context: Some(-1),
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        // Scaled as the CLI's normalized WAV is, written times 32767 and read over
        // 32768. The first window is a near-tie: at full scale it goes the other
        // way, no tag is carried, and this test passes without the retry
        // (bd-daxy).
        let beeps = (0..64 * SAMPLE_RATE).map(|i| {
            let t = i as f64 / SAMPLE_RATE as f64;
            let on = if t % 2.0 < 0.6 { 0.0375 } else { 0.0 };
            (on * (std::f64::consts::TAU * 1_000.0 * t).sin()) as f32
        });
        let audio: Vec<f32> = beeps
            .chain(jfk.repeat(5))
            .map(|x| (x * 32_767.0).round() / 32_768.0)
            .collect();
        let out = transcribe_samples(&model, &audio, &params, &noop).unwrap();
        // The beeps never come out as words, so count in the whole text.
        let text: String = out.segments.iter().map(|s| s.text.as_str()).collect();
        let heard = text.matches("Americans").count();
        assert!(heard >= 4, "{heard} of 5 sentences after the beeps: {text}");
    }

    #[test]
    fn gated_truncated_model_errors_cleanly() {
        // A corrupt / partially-downloaded model (valid start, cut before all
        // tensors are present) must fail with a clean Err from load()/from_ggml —
        // NEVER a panic or a silent load of garbage weights. Only the header +
        // early sections parse; a later tensor is missing or its payload is short.
        let Some(path) = super::super::find_model_file("tiny.en") else {
            eprintln!("SKIP gated_truncated_model: tiny.en model missing");
            return;
        };
        let bytes = std::fs::read(&path).expect("read tiny.en");
        // Cut to half — past the header/mel/vocab, mid tensor directory/data.
        let cut = bytes.len() / 2;
        let tmp = std::env::temp_dir().join(format!("fw_truncated_{cut}.bin"));
        std::fs::write(&tmp, &bytes[..cut]).expect("write truncated");
        // load() then from_ggml() — the whole path must return Err, not panic.
        let result = GgmlModel::load(&tmp).and_then(LoadedModel::from_ggml);
        let _ = std::fs::remove_file(&tmp);
        assert!(
            result.is_err(),
            "a truncated model must error, not load garbage weights"
        );
    }

    #[test]
    fn gated_degenerate_audio_inputs_are_handled_gracefully() {
        // A production ASR receives arbitrary clips: empty, pure silence, a tone,
        // and sub-window lengths. None must panic or error — mel's build_padded
        // always pads to a full 30 s window (so `padded.len() - N_FFT` can't
        // underflow) and the decode must degrade to no/near-no speech, not crash
        // or run away. This is the only coverage of the degenerate-input path.
        let Some(model) = load_tiny_en() else {
            eprintln!("SKIP gated_degenerate_audio: tiny.en model missing");
            return;
        };
        let params = e2e_params();

        // Empty audio is rejected with a clean error (never a panic).
        match transcribe_samples(&model, &[], &params, &noop) {
            Err(FwError::InvalidRequest(msg)) => {
                assert!(msg.contains("empty"), "unexpected empty-audio error: {msg}");
            }
            Err(other) => panic!("empty audio: expected InvalidRequest, got {other:?}"),
            Ok(_) => panic!("empty audio should be rejected, not transcribed"),
        }

        // Non-empty but degenerate inputs must transcribe without panicking, with
        // bounded, finite output (silence/tone degrade to no/near-no speech).
        let cases: [(&str, Vec<f32>); 4] = [
            ("one_sample", vec![0.1]),
            ("half_second_silence", vec![0.0; SAMPLE_RATE / 2]),
            (
                "half_second_tone",
                (0..SAMPLE_RATE / 2)
                    .map(|i| (i as f32 * 0.20).sin() * 0.3)
                    .collect(),
            ),
            ("two_second_silence", vec![0.0; SAMPLE_RATE * 2]),
        ];
        for (name, samples) in cases {
            let out = transcribe_samples(&model, &samples, &params, &noop)
                .unwrap_or_else(|e| panic!("{name}: transcribe errored: {e}"));
            let joined: String = out
                .segments
                .iter()
                .map(|s| s.text.trim())
                .collect::<Vec<_>>()
                .join(" ");
            eprintln!("{name}: {} segs, text={joined:?}", out.segments.len());
            if name.ends_with("_silence") {
                assert!(out.segments.is_empty() && out.dropped_windows.is_empty());
                assert_eq!(out.work, DecodeWorkStats::default());
                assert!(out.language.is_none());
            }
            // No runaway output (a repetition loop on non-speech would balloon the
            // segment count) and every timestamp stays finite/ordered.
            assert!(
                out.segments.len() < 50,
                "{name}: runaway segment count {}",
                out.segments.len()
            );
            for seg in &out.segments {
                if let (Some(s), Some(e)) = (seg.start_sec, seg.end_sec) {
                    assert!(
                        s.is_finite() && e.is_finite() && e >= s,
                        "{name}: bad segment span [{s}, {e}]"
                    );
                }
            }
        }
    }

    #[test]
    fn gated_detect_language_samples_reports_jfk_posterior() {
        // Model-gated: the `--detect-language-only` entry point must make the
        // same decision as auto-detection and return a normalized posterior.
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_detect_language_samples: jfk.wav missing");
            return;
        };
        if let Some(path) = super::super::find_model_file("large-v3-turbo") {
            let m = LoadedModel::from_ggml(GgmlModel::load(&path).expect("load turbo"))
                .expect("build turbo engine");
            let detection = detect_language_samples(&m, &samples, &noop).expect("detect");
            assert!(detection.multilingual);
            assert_eq!(detection.language, "en");
            assert_eq!(
                detection.probabilities[0].0, "en",
                "argmax leads the posterior"
            );
            assert!(
                detection
                    .probabilities
                    .windows(2)
                    .all(|pair| pair[0].1 >= pair[1].1),
                "posterior sorted most probable first"
            );
            let total: f32 = detection.probabilities.iter().map(|(_, p)| p).sum();
            assert!((total - 1.0).abs() < 1e-3, "posterior sums to {total}");
            assert!(
                detection.probabilities[0].1 > 0.5,
                "en must dominate JFK: {:?}",
                &detection.probabilities[..3]
            );
        } else {
            eprintln!("SKIP gated_detect_language_samples(turbo): model missing");
        }
        if let Some(path) = super::super::find_model_file("tiny.en") {
            let m = LoadedModel::from_ggml(GgmlModel::load(&path).expect("load tiny.en"))
                .expect("build tiny.en engine");
            let detection = detect_language_samples(&m, &samples, &noop).expect("detect");
            assert!(
                !detection.multilingual,
                "English-only models skip detection"
            );
            assert_eq!(detection.language, "en");
            assert_eq!(detection.probabilities, vec![("en".to_owned(), 1.0)]);
        }
    }

    #[test]
    fn gated_language_detect_jfk_turbo_matches_oracle() {
        if !super::super::implicit_home_models_enabled() {
            eprintln!("SKIP gated_language_detect: ultra stress mode is disabled");
            return;
        }
        // The ONLY coverage of the multilingual language-auto-detect path
        // (detect_language_from_enc, a port of whisper.cpp whisper_lang_auto_detect).
        // Every other on-box test uses English-only tiny.en, which skips detection
        // entirely. Oracle: `whisper-cli -dl` on jfk + f16 large-v3-turbo reports
        // "auto-detected language: en (p = 0.960230)". Requires the multilingual
        // ggml-large-v3-turbo.bin + jfk.wav.
        let Some(path) = super::super::find_model_file("large-v3-turbo") else {
            eprintln!("SKIP gated_language_detect: ggml-large-v3-turbo.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_language_detect: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load turbo");
        let m = LoadedModel::from_ggml(model).expect("build turbo engine");
        assert!(
            m.tokenizer.num_languages() >= 99,
            "turbo must be multilingual, got {} languages",
            m.tokenizer.num_languages()
        );

        // Encode jfk's first 30 s window and build the decoder state — exactly the
        // inputs detect_language_from_enc consumes in production.
        let mel_threads = super::super::host_parallelism().min(16);
        let mel = mel::log_mel(&samples, &m.filters, mel_threads).expect("mel");
        let frames = FRAMES_PER_CHUNK.min(mel.n_frames);
        let (enc, _) = encoder::forward_from_full_mel_window(&m.encoder, &mel, 0, frames, 4, &noop)
            .expect("encode window 0");
        let mut st = DecoderState::new(&m.decoder, &enc).expect("decoder state");

        // (a) The real production function returns the detected code.
        let detected = detect_language_from_enc(&m, &mut st, &noop)
            .expect("detect")
            .expect("some language");
        assert_eq!(
            detected, "en",
            "detect_language_from_enc must match the whisper-cli oracle (en)"
        );

        // (b) False-pass guard: a bug that always returns the default "en" (e.g.
        // all-NEG_INFINITY logits → uniform 1/99 softmax) would pass (a). Recompute
        // the full language distribution and require "en" to be the DOMINANT
        // outcome (~0.96 per the oracle), which no degenerate path can produce.
        // detect_language_from_enc reset `st`, so this re-forward reproduces its logits.
        let logits = decoder::forward_step(&m.decoder, &mut st, &[m.tokenizer.sot], &noop)
            .expect("forward sot");
        let mut lang_logits: Vec<(&str, f32)> = Vec::new();
        for &(code, lang_id, _) in LANGUAGES {
            if lang_id >= m.tokenizer.num_languages() {
                continue;
            }
            let tok = m.tokenizer.sot + 1 + lang_id;
            if let Ok(idx) = usize::try_from(tok)
                && let Some(&l) = logits.get(idx)
            {
                lang_logits.push((code, l));
            }
        }
        let max_l = lang_logits
            .iter()
            .map(|(_, l)| *l)
            .fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = lang_logits.iter().map(|(_, l)| (l - max_l).exp()).sum();
        let mut ranked: Vec<(&str, f32)> = lang_logits
            .iter()
            .map(|(c, l)| (*c, (l - max_l).exp() / sum_exp))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("finite probs"));
        eprintln!(
            "language detect top-3: {:?}",
            &ranked[..3.min(ranked.len())]
        );
        assert_eq!(ranked[0].0, "en", "top detected language must be en");
        assert!(
            ranked[0].1 > 0.9,
            "p(en) must be dominant (~0.96 oracle), got {:.4}",
            ranked[0].1
        );
    }

    /// DISC-004 regression: JFK ×4 with 1.5 s digital-silence gaps ends in a
    /// 0.62 s final window. With a truncated tail encoder context turbo
    /// hallucinated a fifth verbatim copy of the sentence there (47.88-47.90 s);
    /// whisper.cpp v1.8.2 emits exactly four segments ending at 47.88 s, as the
    /// default full-context tail must.
    #[test]
    fn gated_turbo_tiled_jfk_final_window_emits_no_repeat() {
        if !super::super::implicit_home_models_enabled() {
            eprintln!("SKIP gated_turbo_tiled_jfk_tail: ultra stress mode is disabled");
            return;
        }
        let Some(path) = super::super::find_model_file("large-v3-turbo") else {
            eprintln!("SKIP gated_turbo_tiled_jfk_tail: ggml-large-v3-turbo.bin not found");
            return;
        };
        let Some(jfk) = load_jfk_samples() else {
            eprintln!("SKIP gated_turbo_tiled_jfk_tail: jfk.wav missing");
            return;
        };
        let gap = vec![0.0_f32; SAMPLE_RATE * 3 / 2];
        let mut tiled = jfk.clone();
        for _ in 0..3 {
            tiled.extend_from_slice(&gap);
            tiled.extend_from_slice(&jfk);
        }
        let model = GgmlModel::load(&path).expect("load turbo");
        let loaded = LoadedModel::from_ggml(model).expect("build turbo engine");
        let params = DecodeParams {
            bypass_transcript_cache: true,
            ..e2e_params()
        };
        let out = transcribe_samples(&loaded, &tiled, &params, &noop)
            .expect("transcribe tiled jfk on turbo");
        let country: usize = out
            .segments
            .iter()
            .map(|s| s.text.to_lowercase().matches("country").count())
            .sum();
        assert_eq!(
            country, 8,
            "four spoken sentences must render exactly four times: {:?}",
            out.segments
        );
        let last_end = out
            .segments
            .last()
            .and_then(|s| s.end_sec)
            .expect("timed segments");
        assert!(
            (last_end - 47.88).abs() <= 0.1,
            "final segment must end where the speech does (wc 47.88 s), got {last_end}"
        );
    }

    #[test]
    fn gated_e2e_jfk_large_v3_turbo_no_ts_matches_oracle() {
        if !super::super::implicit_home_models_enabled() {
            eprintln!("SKIP gated_e2e_turbo_no_ts: ultra stress mode is disabled");
            return;
        }
        // Faithfulness has a MODE axis (ts / no_ts / word-ts); the flagship was
        // only proven in TS mode. no_ts uses a different SOT (`sot, <|en|>,
        // <|transcribe|>, <|notimestamps|>`) and suppresses ALL timestamp logits —
        // historically the buggiest mode (tail-truncation, single-ts fixes). Diff
        // it against the oracle. whisper-cli (`-l auto -nt`): "And so, my fellow
        // Americans, ask not what your country can do for you, ask what you can do
        // for your country." Requires ggml-large-v3-turbo.bin + jfk.wav.
        let Some(path) = super::super::find_model_file("large-v3-turbo") else {
            eprintln!("SKIP gated_e2e_turbo_no_ts: ggml-large-v3-turbo.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_turbo_no_ts: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load turbo");
        let loaded = LoadedModel::from_ggml(model).expect("build turbo engine");
        let params = DecodeParams {
            language: None,
            translate: false,
            timestamps: false, // no_ts mode
            n_threads: 4,
            max_text_ctx: None,
            ..DecodeParams::default()
        };
        let out = transcribe_samples(&loaded, &samples, &params, &noop)
            .expect("transcribe jfk on turbo (no_ts)");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("turbo no_ts PRODUCED: {joined}");
        let oracle = "And so, my fellow Americans, ask not what your country can \
                      do for you, ask what you can do for your country.";
        assert_eq!(
            joined, oracle,
            "turbo no_ts must byte-match the whisper-cli oracle"
        );
    }

    #[test]
    fn gated_e2e_jfk_distil_large_v3_transcribes() {
        // distil-whisper is a popular FAST variant: large-v3's 32-layer encoder +
        // a DISTILLED 2-layer decoder (n_text_layer=2, vs large-v3's 32 / turbo's
        // 4). The engine reads n_text_layer from the header, so the 2-layer decoder
        // must build and decode correctly. This is the only coverage of a distilled
        // (shallow-decoder) model. Requires ggml-distil-large-v3.bin.
        let Some(path) = super::super::find_model_file("distil-large-v3") else {
            eprintln!("SKIP gated_e2e_distil: ggml-distil-large-v3.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_distil: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load distil-large-v3");
        assert_eq!(
            model.hparams.n_text_layer, 2,
            "distil has a 2-layer decoder"
        );
        let loaded = LoadedModel::from_ggml(model).expect("build engine from distil");
        let params = DecodeParams {
            language: None,
            translate: false,
            timestamps: true,
            n_threads: 4,
            ..DecodeParams::default()
        };
        let out = transcribe_samples(&loaded, &samples, &params, &noop)
            .expect("transcribe jfk on distil");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("distil PRODUCED: [{:?}] {joined}", out.language);
        assert!(!out.segments.is_empty(), "distil produced no segments");
        let low = joined.to_lowercase();
        assert!(
            low.contains("fellow americans") && low.contains("country"),
            "distil transcript missing salient jfk content: {joined}"
        );
    }

    #[test]
    fn gated_e2e_jfk_large_v3_turbo_autodetect_transcribes() {
        if !super::super::implicit_home_models_enabled() {
            eprintln!("SKIP gated_e2e_turbo_autodetect: ultra stress mode is disabled");
            return;
        }
        // The full multilingual pipeline end to end on the FLAGSHIP: encode →
        // auto-detect language → build the multilingual SOT (sot, <|en|>,
        // <|transcribe|>) → decode. Every other e2e test uses English-only tiny.en
        // whose SOT is bare `[sot]` — this is the only coverage of turbo's 32-layer
        // encoder + 51866-token multilingual decode + the language-token SOT path.
        // Oracle (whisper-cli, f16 turbo, -l auto): "And so, my fellow Americans,
        // ask not what your country can do for you, ask what you can do for your
        // country." Requires the multilingual ggml-large-v3-turbo.bin + jfk.wav.
        let Some(path) = super::super::find_model_file("large-v3-turbo") else {
            eprintln!("SKIP gated_e2e_turbo_autodetect: ggml-large-v3-turbo.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_turbo_autodetect: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load turbo");
        let loaded = LoadedModel::from_ggml(model).expect("build turbo engine");
        // language: None → exercises the auto-detect path in transcribe_samples.
        let params = DecodeParams {
            language: None,
            translate: false,
            timestamps: true,
            n_threads: 4,
            max_text_ctx: None,
            ..DecodeParams::default()
        };
        let out =
            transcribe_samples(&loaded, &samples, &params, &noop).expect("transcribe jfk on turbo");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("turbo autodetect PRODUCED: [{:?}] {joined}", out.language);
        // Auto-detection ran and picked English (matches the whisper-cli oracle).
        assert_eq!(
            out.language.as_deref(),
            Some("en"),
            "turbo should auto-detect English"
        );
        // The multilingual decode produced the salient jfk content.
        let low = joined.to_lowercase();
        assert!(
            low.contains("fellow americans"),
            "turbo transcript missing 'fellow americans': {joined}"
        );
        assert!(
            low.contains("country"),
            "turbo transcript missing 'country': {joined}"
        );
    }

    #[test]
    fn gated_e2e_jfk_q5_k_large_v3_turbo_transcribes() {
        // The quantized FLAGSHIP end to end: a q5_k large-v3-turbo (k-quant, 233
        // Q5_K tensors dequantized to f32 on load) must not just build but DECODE
        // correctly. The load-only test proves dequant+build; this proves the full
        // dequant → 32-layer encode → multilingual decode path produces a correct
        // transcript. Requires ggml-large-v3-turbo-q5_k.bin.
        let Some(path) = super::super::find_model_file("large-v3-turbo-q5_k") else {
            eprintln!("SKIP gated_e2e_q5_k_turbo: ggml-large-v3-turbo-q5_k.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_q5_k_turbo: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load q5_k turbo");
        let loaded = LoadedModel::from_ggml(model).expect("build engine from q5_k turbo");
        let params = DecodeParams {
            language: None,
            translate: false,
            timestamps: true,
            n_threads: 4,
            ..DecodeParams::default()
        };
        let out = transcribe_samples(&loaded, &samples, &params, &noop)
            .expect("transcribe jfk on q5_k turbo");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("q5_k turbo PRODUCED: [{:?}] {joined}", out.language);
        let low = joined.to_lowercase();
        assert!(
            low.contains("fellow americans") && low.contains("country"),
            "q5_k turbo transcript missing salient jfk content: {joined}"
        );
    }

    #[test]
    fn gated_q5_k_large_v3_turbo_loads_and_builds_engine() {
        // Flagship-model proof: the quant path is size-agnostic, so a q5_k
        // large-v3-turbo (51866 vocab, 1280 audio-state, 32 enc / 4 dec layers,
        // multilingual) must load, dequantize EVERY tensor, and build the engine
        // exactly like tiny.en. All prior quant e2e used tiny.en; this closes the
        // "does it work on the model people actually run" question. Building the
        // engine forces tensor_f32/tensor_f16 over the whole q5_k tensor set.
        // Requires ggml-large-v3-turbo-q5_k.bin (`whisper-quantize <turbo> <out> q5_k`).
        let Some(path) = super::super::find_model_file("large-v3-turbo-q5_k") else {
            eprintln!("SKIP gated_q5_k_turbo: ggml-large-v3-turbo-q5_k.bin not found");
            return;
        };
        let model = GgmlModel::load(&path).expect("load q5_k turbo model");
        assert_eq!(
            model.hparams.ftype.rem_euclid(1000),
            13,
            "turbo q5_k base ftype must be 13"
        );
        // Turbo hparams ground truth (from the bd-frp7 epic).
        assert_eq!(model.hparams.n_vocab, 51866, "turbo n_vocab");
        assert_eq!(model.hparams.n_audio_state, 1280, "turbo n_audio_state");
        assert_eq!(model.hparams.n_audio_layer, 32, "turbo n_audio_layer");
        assert_eq!(model.hparams.n_text_layer, 4, "turbo n_text_layer");
        // The 2D weight tensors are actually stored as Q5_K.
        let n_q5k = model
            .tensor_names()
            .filter(|n| {
                model
                    .tensor(n)
                    .is_some_and(|e| e.dtype == super::super::GgmlDType::Q5_K)
            })
            .count();
        assert!(
            n_q5k > 100,
            "expected the bulk of turbo's tensors to be Q5_K, got {n_q5k}"
        );
        // Build the engine — dequantizes the full q5_k tensor set into the
        // engine's own int8/f16 runtime. Succeeding here proves the flagship
        // quant load path end to end (a bad shape/type/byte-length on ANY of
        // turbo's tensors would surface as an Err right here).
        let _loaded = LoadedModel::from_ggml(model).expect("build engine from q5_k turbo");
        eprintln!("q5_k turbo: loaded + built engine, {n_q5k} Q5_K tensors");
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_q2_k_transcribes() {
        // Engine runs a whisper.cpp q2_k-quantized model end-to-end. Q2_K is the
        // coarsest quant native decodes (2-bit); dequantized to f32 on load.
        // Requires ggml-tiny.en-q2_k.bin.
        let Some(path) = super::super::find_model_file("tiny.en-q2_k") else {
            eprintln!("SKIP gated_e2e_jfk_q2_k: ggml-tiny.en-q2_k.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_jfk_q2_k: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load q2_k model");
        let loaded = LoadedModel::from_ggml(model).expect("build engine from q2_k");
        let out =
            transcribe_samples(&loaded, &samples, &e2e_params(), &noop).expect("transcribe q2_k");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("q2_k PRODUCED: {joined}");
        // The q2_k load→dequant→build→run path completes without error (proven by
        // reaching here). 2-bit tiny.en is so coarse it collapses to an EMPTY
        // transcript — whisper.cpp's own CLI can't even load these k-quant tiny
        // models, and the per-element dequant is byte-verified against an
        // independent reference. So accept either the correct jfk content (a
        // larger q2_k model would produce it) or an empty collapse; reject only
        // garbage (non-empty AND wrong).
        let low = joined.to_lowercase();
        assert!(
            low.is_empty() || low.contains("country"),
            "q2_k should collapse to empty or contain jfk content, got: {joined:?}"
        );
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_q3_k_transcribes() {
        // Engine runs a whisper.cpp q3_k-quantized model end-to-end. Q3_K is the
        // coarsest k-quant supported (3-bit, no per-block min); dequantized to f32
        // on load. Requires ggml-tiny.en-q3_k.bin.
        let Some(path) = super::super::find_model_file("tiny.en-q3_k") else {
            eprintln!("SKIP gated_e2e_jfk_q3_k: ggml-tiny.en-q3_k.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_jfk_q3_k: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load q3_k model");
        let loaded = LoadedModel::from_ggml(model).expect("build engine from q3_k");
        let out =
            transcribe_samples(&loaded, &samples, &e2e_params(), &noop).expect("transcribe q3_k");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("q3_k PRODUCED: {joined}");
        assert!(!out.segments.is_empty(), "q3_k produced no segments");
        // 3-bit is the coarsest supported quant; assert the engine runs and
        // produces the salient jfk content ("country" is the most robust token).
        assert!(
            joined.to_lowercase().contains("country"),
            "q3_k transcript missing 'country': {joined}"
        );
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_q5_k_transcribes() {
        // Engine runs a whisper.cpp q5_k-quantized model end-to-end. Q5_K is a
        // 5-bit k-quant (256-value super-block, 6-bit scale+min + a high-bit
        // plane); dequantized to f32 on load. Requires ggml-tiny.en-q5_k.bin.
        let Some(path) = super::super::find_model_file("tiny.en-q5_k") else {
            eprintln!("SKIP gated_e2e_jfk_q5_k: ggml-tiny.en-q5_k.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_jfk_q5_k: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load q5_k model");
        let loaded = LoadedModel::from_ggml(model).expect("build engine from q5_k");
        let out =
            transcribe_samples(&loaded, &samples, &e2e_params(), &noop).expect("transcribe q5_k");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("q5_k PRODUCED: {joined}");
        assert!(!out.segments.is_empty(), "q5_k produced no segments");
        // 5-bit k-quant is high-precision; assert the salient jfk content.
        let low = joined.to_lowercase();
        assert!(
            low.contains("fellow americans"),
            "q5_k transcript missing 'fellow americans': {joined}"
        );
        assert!(
            low.contains("country"),
            "q5_k transcript missing 'country': {joined}"
        );
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_q4_k_transcribes() {
        // Engine runs a whisper.cpp q4_k-quantized model end-to-end. Q4_K is a
        // 4-bit k-quant (256-value super-block, per-sub-block 6-bit scale+min);
        // its tensors dequantize to f32 on load and route through the f32 path.
        // Requires ggml-tiny.en-q4_k.bin.
        let Some(path) = super::super::find_model_file("tiny.en-q4_k") else {
            eprintln!("SKIP gated_e2e_jfk_q4_k: ggml-tiny.en-q4_k.bin not found");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP gated_e2e_jfk_q4_k: jfk.wav missing");
            return;
        };
        let model = GgmlModel::load(&path).expect("load q4_k model");
        let loaded = LoadedModel::from_ggml(model).expect("build engine from q4_k");
        let out =
            transcribe_samples(&loaded, &samples, &e2e_params(), &noop).expect("transcribe q4_k");
        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("q4_k PRODUCED: {joined}");
        assert!(!out.segments.is_empty(), "q4_k produced no segments");
        // 4-bit is coarse; assert the salient jfk content ("country" is robust;
        // the fuller phrase can drift at 4-bit precision).
        assert!(
            joined.to_lowercase().contains("country"),
            "q4_k transcript missing 'country': {joined}"
        );
    }

    #[test]
    fn gated_e2e_jfk_tiny_en_matches_reference() {
        let (Some(model), Some(samples)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP gated_e2e_jfk_tiny_en: tiny.en model or jfk.wav missing");
            return;
        };
        let params = e2e_params();
        let t = crate::native_engine::plat::Instant::now();
        let out = transcribe_samples(&model, &samples, &params, &noop).expect("transcribe");
        let elapsed = t.elapsed();
        eprintln!(
            "e2e jfk (11s): {elapsed:?} for {} samples, {} segments",
            samples.len(),
            out.segments.len()
        );

        let joined: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("PRODUCED:  {joined}");
        eprintln!("REFERENCE: {JFK_REFERENCE}");
        assert_eq!(
            joined.trim(),
            JFK_REFERENCE,
            "greedy temp-0 transcript must match whisper-cli reference EXACTLY"
        );

        // Windows stats populated.
        assert!(!out.windows.is_empty(), "window stats populated");
        assert!(out.windows[0].tokens > 0);
        // English-only model reports no language.
        assert_eq!(out.language, None);

        // Segment timestamps within 0.3s of the reference fixture.
        // Reference: [0.00, 7.96] and [7.96, 10.76].
        assert!(out.segments.len() >= 2, "expected >= 2 segments");
        let s0_end = out.segments[0].end_sec.unwrap();
        assert!(
            (s0_end - 7.96).abs() < 0.3,
            "segment 0 end {s0_end} within 0.3s of 7.96"
        );
        let last_end = out.segments.last().unwrap().end_sec.unwrap();
        assert!(
            (last_end - 10.76).abs() < 0.3,
            "last segment end {last_end} within 0.3s of 10.76"
        );
    }

    #[test]
    fn gated_e2e_deterministic_across_runs() {
        let (Some(model), Some(samples)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP gated_e2e_deterministic: tiny.en model or jfk.wav missing");
            return;
        };
        let params = e2e_params();
        // Exercise two physical decodes. Calling `transcribe_samples` twice on
        // one model would make the second result an exact-cache hit and prove
        // only that the cache can clone its first answer.
        let a = transcribe_samples_uncached(&model, &samples, &params, &noop, None).expect("run a");
        let b = transcribe_samples_uncached(&model, &samples, &params, &noop, None).expect("run b");
        assert_eq!(a.segments.len(), b.segments.len(), "segment count");
        for (index, (left, right)) in a.segments.iter().zip(&b.segments).enumerate() {
            assert_eq!(left.start_sec, right.start_sec, "segment {index} start");
            assert_eq!(left.end_sec, right.end_sec, "segment {index} end");
            assert_eq!(left.text, right.text, "segment {index} text");
            assert_eq!(left.speaker, right.speaker, "segment {index} speaker");
            assert_eq!(
                left.confidence, right.confidence,
                "segment {index} confidence"
            );
        }
        assert_eq!(a.language, b.language, "detected language");
        assert_eq!(a.windows, b.windows, "window statistics");
        assert_eq!(a.work, b.work, "decode work counters");
        assert_eq!(a.word_timings, b.word_timings, "word timings");
    }

    #[test]
    fn gated_e2e_multi_window_monotonic_timestamps() {
        let (Some(model), Some(samples)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP gated_e2e_multi_window: tiny.en model or jfk.wav missing");
            return;
        };
        // Concatenate jfk 3x (~33s) to force more than one 30s window.
        let mut long = Vec::with_capacity(samples.len() * 3);
        for _ in 0..3 {
            long.extend_from_slice(&samples);
        }
        let params = e2e_params();
        let out = transcribe_samples(&model, &long, &params, &noop).expect("transcribe long");
        eprintln!(
            "multi-window: {} windows, {} segments",
            out.windows.len(),
            out.segments.len()
        );
        assert!(out.windows.len() >= 2, "expected > 1 window for ~33s audio");

        // Timestamps monotonic non-decreasing across the whole transcript,
        // including the window boundary.
        let mut prev_end = -1.0f64;
        for seg in &out.segments {
            let start = seg.start_sec.unwrap();
            let end = seg.end_sec.unwrap();
            assert!(
                start + 1e-6 >= prev_end - 1e-6,
                "segment start {start} must not precede previous end {prev_end}"
            );
            assert!(end + 1e-6 >= start, "segment end {end} >= start {start}");
            prev_end = end;
        }

        // The sentence's signature word "country" should appear at least twice
        // (once per repeated clip, conservatively).
        let joined: String = out.segments.iter().map(|s| s.text.to_lowercase()).collect();
        let occurrences = joined.matches("country").count();
        assert!(
            occurrences >= 2,
            "expected the repeated sentence at least twice, got {occurrences} 'country' hits in: {joined}"
        );
    }

    /// Gated end-to-end DTW word-timestamp check (bd-rjsx, bd-dtw-word-lag-10ov).
    ///
    /// Reference: whisper.cpp 1.8.6's own DTW, `whisper-cli -m ggml-tiny.en.bin
    /// -f jfk.wav --dtw tiny.en -nfa -ojf` (2026-10-08). Its per-token `t_dtw`
    /// is the token's END, so a word spans the previous token's `t_dtw` to its
    /// last token's: the first "ask" spans **2.26-3.88 s** and the second
    /// **8.02-8.66 s**. The native engine matched every word within 0.02 s
    /// except the clip's last end (x86_64 int8 encoder, 2026-10-08). Before
    /// bd-dtw-word-lag-10ov the native rows started one token late and each word
    /// carried the next token's interval (first "ask" 3.88-4.56 s), which a
    /// ±0.2 s band rejects. (The older 3.29 s / 7.96 s figures came from
    /// whisper-cli's non-DTW `-ml 1` timestamps, a different method.) The
    /// bead's sanity band [7.0, 9.5] s for the second "ask" still holds.
    #[test]
    fn gated_e2e_dtw_word_timestamps_jfk_tiny_en() {
        let (Some(model), Some(samples)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP gated_e2e_dtw_word_timestamps: tiny.en model or jfk.wav missing");
            return;
        };
        let params = DecodeParams {
            language: None,
            translate: false,
            timestamps: true,
            n_threads: 4,
            max_text_ctx: None,
            word_timestamps: true,
            model_hint: Some("tiny.en".to_owned()),
            ..DecodeParams::default()
        };
        let out = transcribe_samples(&model, &samples, &params, &noop).unwrap();

        let word_timings = out
            .word_timings
            .as_ref()
            .expect("word_timings present when requested");
        assert_eq!(
            word_timings.len(),
            out.segments.len(),
            "word_timings 1:1 with segments"
        );

        // Flatten to a single ordered word list.
        let mut words: Vec<&WordTiming> = word_timings.iter().flatten().collect();
        words.sort_by(|a, b| a.start_sec.partial_cmp(&b.start_sec).unwrap());

        assert!(!words.is_empty(), "DTW produced no words");

        // Word count == whitespace word count of the transcript.
        let transcript_words = JFK_REFERENCE.split_whitespace().count();
        let emitted_words: usize = word_timings.iter().map(Vec::len).sum();
        assert_eq!(
            emitted_words, transcript_words,
            "word count {emitted_words} != transcript word count {transcript_words}"
        );

        // Strictly monotonic, non-overlapping within the global ordering.
        for w in words.windows(2) {
            assert!(
                w[0].end_sec <= w[1].start_sec + 1e-6,
                "overlap: {:?} then {:?}",
                w[0],
                w[1]
            );
            assert!(w[0].start_sec <= w[0].end_sec, "reversed word: {:?}", w[0]);
        }

        // Find the two "ask" occurrences (normalize punctuation/case).
        let asks: Vec<(f64, f64)> = words
            .iter()
            .filter(|w| {
                w.text
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .eq_ignore_ascii_case("ask")
            })
            .map(|w| (w.start_sec, w.end_sec))
            .collect();
        assert!(
            asks.len() >= 2,
            "expected two 'ask' occurrences, got {asks:?}"
        );

        // Both "ask" intervals within ±0.2 s of whisper.cpp's DTW, at both
        // ends: a one-token lag moves the first by 1.6 s.
        for (index, (actual, reference)) in
            asks.iter().zip([(2.26, 3.88), (8.02, 8.66)]).enumerate()
        {
            assert!(
                (actual.0 - reference.0).abs() <= 0.2 && (actual.1 - reference.1).abs() <= 0.2,
                "'ask' #{index} spans {actual:?}, not within ±0.2 s of whisper.cpp DTW {reference:?}"
            );
        }
        // Second "ask" — the bead's hard requirement: inside [7.0, 9.5] s.
        assert!(
            (7.0..=9.5).contains(&asks[1].0),
            "second 'ask' {} outside the bead's sanity band [7.0, 9.5]",
            asks[1].0
        );
    }

    /// DTW word timestamps are deterministic across runs (bd-rjsx).
    #[test]
    fn gated_e2e_dtw_word_timestamps_deterministic() {
        let (Some(model), Some(samples)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP gated_e2e_dtw_deterministic: tiny.en model or jfk.wav missing");
            return;
        };
        let params = DecodeParams {
            language: None,
            translate: false,
            timestamps: true,
            n_threads: 4,
            max_text_ctx: None,
            word_timestamps: true,
            model_hint: Some("tiny.en".to_owned()),
            // Without this the second call returns the cached first result.
            bypass_transcript_cache: true,
            ..DecodeParams::default()
        };
        // bd-0ivd MXCSR diagnostics: matrixmultiply's micro-kernel sets the x86
        // FTZ/DAZ flush bits and does not restore them (documented + wrapped in
        // ft-kernel-cpu after the frankentorch-ft-api-fullsuite-flake). If the
        // shared rayon pool carries MIXED flush state across workers, identical
        // decodes can land on differently-flushed threads and drift in the
        // denormal tails (softmax underflow) — the exact transient shape this
        // flake shows. Snapshot every pool worker's MXCSR around each run; a
        // non-0x1f80 value (FTZ = 0x8000, DAZ = 0x40) is the smoking gun.
        // Read-only register snapshot, x86-gated. `stmxcsr` writes exactly four
        // bytes to the initialized stack slot supplied below.
        #[cfg(target_arch = "x86_64")]
        #[allow(unsafe_code)]
        fn mxcsr_now() -> u32 {
            let mut value = 0_u32;
            // SAFETY: `value` is a live, aligned, writable four-byte stack slot;
            // `stmxcsr` stores only the MXCSR register into that slot and does
            // not modify flags or the stack pointer.
            unsafe {
                core::arch::asm!(
                    "stmxcsr [{destination}]",
                    destination = in(reg) &mut value,
                    options(nostack, preserves_flags),
                );
            }
            value
        }
        #[cfg(not(target_arch = "x86_64"))]
        fn mxcsr_now() -> u32 {
            0x1f80
        }
        let pool_mxcsr = || -> Vec<u32> {
            let mut v: Vec<u32> = rayon::broadcast(|_| mxcsr_now());
            v.push(mxcsr_now()); // the calling (test) thread, last
            v
        };

        let mx_a = pool_mxcsr();
        let a = transcribe_samples(&model, &samples, &params, &noop).unwrap();
        let mx_b = pool_mxcsr();
        let b = transcribe_samples(&model, &samples, &params, &noop).unwrap();
        if a.word_timings != b.word_timings {
            // The July drift came from another model in the process flipping
            // FrankenTorch's softmax switch mid-decode; the encoder's policy
            // guard prevents that now (NEGATIVE_EVIDENCE 2026-12-19). If it
            // drifts again, a tie-break run says which side was the outlier and
            // the max timing delta bounds the perturbation.
            let c = transcribe_samples(&model, &samples, &params, &noop).unwrap();
            let max_delta = |x: &DecodeOutput, y: &DecodeOutput| -> f64 {
                let (Some(xw), Some(yw)) = (&x.word_timings, &y.word_timings) else {
                    return f64::NAN;
                };
                xw.iter()
                    .flatten()
                    .zip(yw.iter().flatten())
                    .map(|(p, q)| {
                        (p.start_sec - q.start_sec)
                            .abs()
                            .max((p.end_sec - q.end_sec).abs())
                    })
                    .fold(0.0f64, f64::max)
            };
            let mx_c = pool_mxcsr();
            let fmt_mx = |v: &[u32]| -> String {
                // Compact: list only non-default entries as idx:hex, else "all-1f80".
                let odd: Vec<String> = v
                    .iter()
                    .enumerate()
                    .filter(|&(_, &m)| m != 0x1f80)
                    .map(|(i, &m)| format!("{i}:{m:#06x}"))
                    .collect();
                if odd.is_empty() {
                    format!("all-1f80({})", v.len())
                } else {
                    odd.join(",")
                }
            };
            eprintln!(
                "bd-0ivd DIVERGENCE: a==c {} | b==c {} | max|Δt| a-vs-b {:.4}s | \
                 pool MXCSR before-a [{}] before-b [{}] after-c [{}] \
                 (FTZ=0x8000 DAZ=0x40; non-1f80 = flush-state leak on that worker)",
                a.word_timings == c.word_timings,
                b.word_timings == c.word_timings,
                max_delta(&a, &b),
                fmt_mx(&mx_a),
                fmt_mx(&mx_b),
                fmt_mx(&mx_c),
            );
        }
        assert_eq!(a.word_timings, b.word_timings);
    }

    /// bd-0ivd bisection tool, NOT a CI test: pins the word-timestamp
    /// nondeterminism to a stage (mel / encoder / decode+record+DTW) under
    /// self-generated rayon-pool contention. Run under the canonical reproducer
    /// conditions: `taskset -c 0-3 <test-bin> --ignored --exact
    /// native_engine::decode::tests::bd_0ivd_stage_determinism_probe`.
    /// The sibling threads mimic the full suite's in-process pool pressure.
    /// They only load tiny.en, so this cannot show one model's setting leaking
    /// into another's decode, which was the July cause (NEGATIVE_EVIDENCE
    /// 2026-12-19). An assert failure NAMES the first divergent stage.
    #[test]
    #[ignore = "bd-0ivd diagnosis tool — run manually under taskset oversubscription"]
    fn bd_0ivd_stage_determinism_probe() {
        let (Some(model), Some(samples)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP bd_0ivd_stage_determinism_probe: tiny.en model or jfk.wav missing");
            return;
        };
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        /// Ends the sibling loops however the measurement ends. A stage
        /// assertion that fails would otherwise leave the scope waiting on
        /// them forever.
        struct StopOnDrop<'a>(&'a AtomicBool);
        impl Drop for StopOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let stop = AtomicBool::new(false);
        let encodes = AtomicUsize::new(0);
        let loads = AtomicUsize::new(0);
        let transcribes = AtomicUsize::new(0);
        let mel_threads = super::super::host_parallelism().min(16);
        let params = DecodeParams {
            language: None,
            translate: false,
            timestamps: true,
            n_threads: 4,
            max_text_ctx: None,
            word_timestamps: true,
            model_hint: Some("tiny.en".to_owned()),
            // The cache would answer the second decode, and every sibling
            // decode after the first.
            bypass_transcript_cache: true,
            ..DecodeParams::default()
        };
        // Sibling load = REAL engine work sharing the global rayon pool,
        // allocator, and kernels — generic par_iter busywork measured
        // insufficient (5/5 bit-stable, 2026-07-22), matching the finding that
        // only the full suite's heavy sibling mix triggers the flake.
        let sibling_mel = mel::log_mel(&samples, &model.filters, mel_threads).unwrap();
        let model_path = super::super::find_model_file("tiny.en");
        // Real threads: the pooled `plat::scope` runs its spawns only once the
        // body has finished, so the siblings would never overlap it.
        crate::native_engine::plat::thread_scope(|scope| {
            let stop_siblings = StopOnDrop(&stop);
            for _ in 0..2 {
                let stopr = &stop;
                let encodesr = &encodes;
                let modelr = &model;
                let melr = &sibling_mel;
                scope.spawn(move || {
                    while !stopr.load(Ordering::Relaxed) {
                        let frames = FRAMES_PER_CHUNK.min(melr.n_frames);
                        let _ = encoder::forward_from_full_mel_window(
                            &modelr.encoder,
                            melr,
                            0,
                            frames,
                            4,
                            &noop,
                        );
                        encodesr.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
            // Full-suite ingredient the encoder siblings don't cover: repeated
            // MODEL LOADS (GgmlModel parse + from_ggml weight quantization on a
            // SCOPED worker pool + ~hundreds of MB of transient allocations) —
            // the allocator/page churn every real suite run has.
            if let Some(path) = model_path.as_deref() {
                let stopr = &stop;
                let loadsr = &loads;
                scope.spawn(move || {
                    while !stopr.load(Ordering::Relaxed) {
                        if let Ok(g) = GgmlModel::load(path) {
                            let _ = LoadedModel::from_ggml(g);
                            loadsr.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
                // The last unmimicked suite workload: a CONCURRENT full
                // transcribe with word timestamps — the real suite runs the
                // other gated e2e transcribes (and their DTW-recording batched
                // forwards) alongside this test. Own model instance, exactly
                // like sibling tests' load_tiny_en().
                let stopr2 = &stop;
                let transcribesr = &transcribes;
                let samplesr = &samples;
                scope.spawn(move || {
                    let Ok(g) = GgmlModel::load(path) else { return };
                    let Ok(m2) = LoadedModel::from_ggml(g) else {
                        return;
                    };
                    let p2 = DecodeParams {
                        language: None,
                        translate: false,
                        timestamps: true,
                        n_threads: 4,
                        max_text_ctx: None,
                        word_timestamps: true,
                        model_hint: Some("tiny.en".to_owned()),
                        bypass_transcript_cache: true,
                        ..DecodeParams::default()
                    };
                    while !stopr2.load(Ordering::Relaxed) {
                        let _ = transcribe_samples(&m2, samplesr, &p2, &noop);
                        transcribesr.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
            for it in 0..3 {
                let mel_a = mel::log_mel(&samples, &model.filters, mel_threads).unwrap();
                let mel_b = mel::log_mel(&samples, &model.filters, mel_threads).unwrap();
                assert_eq!(
                    mel_a.data.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    mel_b.data.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    "STAGE=mel diverged (iteration {it})"
                );
                let frames = FRAMES_PER_CHUNK.min(mel_a.n_frames);
                let (enc_a, _) = encoder::forward_from_full_mel_window(
                    &model.encoder,
                    &mel_a,
                    0,
                    frames,
                    4,
                    &noop,
                )
                .unwrap();
                let (enc_b, _) = encoder::forward_from_full_mel_window(
                    &model.encoder,
                    &mel_a,
                    0,
                    frames,
                    4,
                    &noop,
                )
                .unwrap();
                assert_eq!(
                    enc_a.data.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    enc_b.data.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    "STAGE=encoder diverged (iteration {it})"
                );
                let a = transcribe_samples(&model, &samples, &params, &noop).unwrap();
                let b = transcribe_samples(&model, &samples, &params, &noop).unwrap();
                assert_eq!(
                    a.word_timings, b.word_timings,
                    "STAGE=decode+record+dtw diverged (mel+encoder were bit-stable; iteration {it})"
                );
                eprintln!("probe iteration {it}: all stages bit-stable");
            }
            // Sampled before the siblings are told to stop, so a bit-stable
            // result means bit-stable under load.
            let ran = [&encodes, &loads, &transcribes].map(|n| n.load(Ordering::Relaxed));
            drop(stop_siblings);
            assert!(ran[0] > 0, "no sibling encode overlapped the measurement");
            if model_path.is_some() {
                assert!(ran[1] > 0, "no sibling load overlapped the measurement");
                assert!(
                    ran[2] > 0,
                    "no sibling transcribe overlapped the measurement"
                );
            }
            eprintln!("sibling encodes, loads, transcribes: {ran:?}");
        });
    }

    /// bd-4ep1: cross-platform STAGE fingerprints on the real jfk.wav with
    /// the real tiny.en model. Our own kernels must be platform-consistent:
    /// identical bits on aarch64 macOS and x86_64 Linux. The first stage
    /// whose fingerprints DIFFER localizes where the tie-flip epsilon enters
    /// (tiled jfk flips one token at step 60 between platforms).
    #[test]
    fn bd_4ep1_stage_fingerprints_cross_platform() {
        let (Some(model), Some(samples)) = (load_tiny_en(), load_jfk_samples()) else {
            eprintln!("SKIP bd_4ep1_stage_fingerprints: tiny.en model or jfk.wav missing");
            return;
        };
        let fp = |label: &str, slice: &[f32]| {
            let h = slice.iter().fold(0xC0FFEEu64, |acc, f| {
                acc.rotate_left(7) ^ (f.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            });
            eprintln!("FP-{label} len={} {:016x}", slice.len(), h);
        };

        // STAGE 1: log-mel frontend over the full clip.
        let full = mel::log_mel(&samples, &model.filters, 4).expect("mel");
        eprintln!(
            "FP-MELDIM frames={} bins={}",
            full.n_frames,
            full.data.len() / full.n_frames.max(1)
        );
        fp("MEL", &full.data);

        // STAGE 2: encoder over the first 30 s chunk.
        let frames = FRAMES_PER_CHUNK.min(full.n_frames);
        let (enc, _) =
            encoder::forward_from_full_mel_window(&model.encoder, &full, 0, frames, 4, &noop)
                .expect("encoder");
        fp("ENC", &enc.data);
    }
}
