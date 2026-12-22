//! Versioned immutable G4 speech encoder-frame and attention-page interface
//! for FrankenOS UCR-38 (`AGT.19` / `bd-fos-ucr-38-avo`).
//!
//! This module qualifies immutable Whisper encoder-frame sharing across audio
//! chunk boundaries, physical attention-page boundaries, and batched neighbor
//! requests while preserving strictly caller-private decoder continuations:
//!
//! * **Typed prefix keys** ([`SpeechEncoderPrefixKey`]) bind the exact input
//!   PCM sample bits (`f32::to_bits()` SHA-256), sample rate, preprocessing and
//!   frontend revisions, chunk frame offset & frame count, mask digest
//!   ([`AudioFrameMask`]), model identity & weights SHA-256, sharing authority
//!   & generation, and fixed numeric route. Changing any field — including a
//!   single audio sample, signed zero, or one mask byte — forces a cache miss.
//! * **Real Whisper encoder execution** runs [`mel::log_mel_with_checkpoint`]
//!   and [`encoder::forward_from_full_mel_window`] inside [`AdmittedModel`]'s
//!   CPU-only bounded worker grant with batch- and page-invariant reductions.
//! * **Immutable attention-page storage** ([`ImmutableSpeechEncoderState`],
//!   [`SpeechAttentionPage`]) stores shared encoder frames strictly as
//!   read-only `Arc<[f32]>` slices across fixed-capacity physical pages.
//! * **Explicit allocation accounting & completion fences**
//!   ([`SpeechEncoderStatePool`], [`SpeechEncoderStateLease`],
//!   [`SpeechCompletionFenceId`], [`SpeechPoolTraceEvent`]) enforce a hard
//!   separation between logical release/retirement and physical reclamation /
//!   reuse (permitted only after all readers quiesce AND the completion fence
//!   retires).
//! * **Real private Whisper decoder continuations**
//!   ([`decode_private_continuation`]) allocate a fresh caller-private
//!   [`decoder::DecoderState`] + `KvCache` per request and never mutate or
//!   attach continuation state to shared encoder frames.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use super::decoder::{self, DecoderState};
use super::encoder::{self, EncoderExecution};
use super::mel;
use super::model_store::{AdmittedModel, CanonicalAudio, FRONTEND_REVISION};
use super::{Mat, WhisperHParams};
use crate::error::{FwError, FwResult};

/// Version of the immutable speech encoder-state contract.
pub const SPEECH_ENCODER_CONTRACT_VERSION: u32 = 1;

/// Version of the physical speech attention-page layout schema.
pub const SPEECH_ATTENTION_PAGE_SCHEMA_VERSION: u32 = 1;

/// Canonical fixed numeric route identifier for the qualified G4 CPU Whisper
/// encoder.
pub const SPEECH_G4_NUMERIC_ROUTE_CPU_F32: &str =
    "g4.whisper-encoder.cpu-f32.batch-page-invariant.v1";

/// Explicit mask over encoder mel/acoustic frames bound into
/// [`ExactAudioInputKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioFrameMask {
    /// Logical frame count covered by this mask.
    pub frame_count: usize,
    /// Per-frame mask bytes (`0` = masked out, non-zero = active).
    pub bytes: Vec<u8>,
}

impl AudioFrameMask {
    /// Construct an all-active mask for `frame_count` frames.
    #[must_use]
    pub fn unmasked(frame_count: usize) -> Self {
        Self {
            frame_count,
            bytes: vec![1u8; frame_count],
        }
    }

    /// Deterministic domain-separated SHA-256 digest of this mask.
    #[must_use]
    pub fn digest_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"fw.ucr38.audio_mask.v1\0");
        h.update((self.frame_count as u64).to_le_bytes());
        h.update((self.bytes.len() as u64).to_le_bytes());
        h.update(&self.bytes);
        hex_lower(&h.finalize())
    }
}

/// Exact canonical input audio + preprocessing + chunk position + mask key.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExactAudioInputKey {
    /// SHA-256 over exact IEEE-754 little-endian `f32::to_bits()` of the PCM
    /// samples (preserving signed zero and single-sample edits).
    pub audio_samples_sha256: String,
    /// Canonical sample rate in Hz (must be `16_000`).
    pub sample_rate_hz: u32,
    /// Exact sample count in the canonical PCM slice.
    pub sample_count: usize,
    /// Caller preprocessing/resampling recipe revision.
    pub preprocessing_revision: String,
    /// Native log-mel frontend revision ([`FRONTEND_REVISION`]).
    pub frontend_revision: String,
    /// Mel frame offset at which this chunk begins.
    pub chunk_frame_offset: usize,
    /// Positive even mel frame count encoded for this chunk (`<= 2*n_audio_ctx`).
    pub chunk_n_frames: usize,
    /// Deterministic SHA-256 digest of the bound [`AudioFrameMask`].
    pub mask_digest_sha256: String,
}

impl ExactAudioInputKey {
    /// Build an exact audio input key from [`CanonicalAudio`], chunk mel bounds,
    /// and [`AudioFrameMask`].
    ///
    /// # Errors
    /// Returns [`FwError::InvalidRequest`] on non-16kHz audio, non-finite
    /// samples, zero/odd `chunk_n_frames`, or mismatched mask length.
    pub fn from_canonical_audio(
        audio: &CanonicalAudio<'_>,
        chunk_frame_offset: usize,
        chunk_n_frames: usize,
        mask: &AudioFrameMask,
    ) -> FwResult<Self> {
        if audio.sample_rate_hz != 16_000 {
            return Err(FwError::InvalidRequest(format!(
                "encoder_state: expected 16000 Hz mono PCM, got {}",
                audio.sample_rate_hz
            )));
        }
        if audio.preprocessing_revision.trim().is_empty() {
            return Err(FwError::InvalidRequest(
                "encoder_state: preprocessing_revision must not be empty".to_owned(),
            ));
        }
        if chunk_n_frames == 0 || !chunk_n_frames.is_multiple_of(2) {
            return Err(FwError::InvalidRequest(format!(
                "encoder_state: chunk_n_frames {chunk_n_frames} must be positive and even"
            )));
        }
        if mask.bytes.len() != mask.frame_count {
            return Err(FwError::InvalidRequest(format!(
                "encoder_state: mask byte len {} != frame_count {}",
                mask.bytes.len(),
                mask.frame_count
            )));
        }
        let mut h = Sha256::new();
        h.update(b"fw.ucr38.pcm16k.v1\0");
        h.update((audio.samples.len() as u64).to_le_bytes());
        for &s in audio.samples {
            if !s.is_finite() {
                return Err(FwError::InvalidRequest(
                    "encoder_state: non-finite PCM sample".to_owned(),
                ));
            }
            h.update(s.to_bits().to_le_bytes());
        }
        Ok(Self {
            audio_samples_sha256: hex_lower(&h.finalize()),
            sample_rate_hz: audio.sample_rate_hz,
            sample_count: audio.samples.len(),
            preprocessing_revision: audio.preprocessing_revision.to_owned(),
            frontend_revision: FRONTEND_REVISION.to_owned(),
            chunk_frame_offset,
            chunk_n_frames,
            mask_digest_sha256: mask.digest_sha256(),
        })
    }
}

/// Pinned Whisper model identity bound into [`SpeechEncoderPrefixKey`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpeechModelKey {
    /// Host model store identifier.
    pub store_id: String,
    /// Model identifier inside the store.
    pub model_id: String,
    /// Lowercase 64-hex SHA-256 digest of the admitted model weights.
    pub weights_sha256: String,
    /// Encoder mel bin count.
    pub n_mels: i32,
    /// Encoder maximum context length.
    pub n_audio_ctx: i32,
    /// Encoder hidden width.
    pub n_audio_state: i32,
    /// Encoder layer count.
    pub n_audio_layer: i32,
}

impl SpeechModelKey {
    /// Derive a [`SpeechModelKey`] directly from an [`AdmittedModel`].
    #[must_use]
    pub fn from_admitted_model(model: &AdmittedModel) -> Self {
        let id = model.identity();
        let hp: WhisperHParams = model.hparams();
        Self {
            store_id: id.store_id.clone(),
            model_id: id.model_id.clone(),
            weights_sha256: hex_lower(&id.sha256),
            n_mels: hp.n_mels,
            n_audio_ctx: hp.n_audio_ctx,
            n_audio_state: hp.n_audio_state,
            n_audio_layer: hp.n_audio_layer,
        }
    }
}

/// Sharing authority and generation bound into [`SpeechEncoderPrefixKey`].
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpeechSharingAuthorityKey {
    /// Tenant / isolation authority domain.
    pub sharing_authority: String,
    /// Monotonic generation epoch; bumping invalidates reuse.
    pub generation: u64,
}

impl SpeechSharingAuthorityKey {
    /// Derive directly from an [`AdmittedModel`]'s store identity.
    #[must_use]
    pub fn from_admitted_model(model: &AdmittedModel) -> Self {
        let id = model.identity();
        Self {
            sharing_authority: id.sharing_authority.clone(),
            generation: id.generation,
        }
    }

    /// Redacted authority label safe for public qualification logs.
    #[must_use]
    pub fn redacted_label(&self) -> String {
        let digest = sha256_hex(self.sharing_authority.as_bytes());
        format!("redacted:auth#{}@gen{}", &digest[..12], self.generation)
    }
}

impl fmt::Debug for SpeechSharingAuthorityKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpeechSharingAuthorityKey")
            .field("sharing_authority", &self.redacted_label())
            .field("generation", &self.generation)
            .finish()
    }
}

/// Fixed numeric reduction contract for bit-exact speech encoder sharing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpeechReductionContract {
    /// Fixed row-major CPU fp32 reduction invariant to batch neighbors and
    /// physical attention-page placement.
    BatchAndPageInvariantF32,
}

impl SpeechReductionContract {
    /// Stable wire tag included in key digests.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BatchAndPageInvariantF32 => "batch-and-page-invariant-f32",
        }
    }
}

/// Numeric route key bound into [`SpeechEncoderPrefixKey`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpeechNumericRouteKey {
    /// Stable numeric route identifier.
    pub route_id: String,
    /// Fixed reduction contract.
    pub reduction_contract: SpeechReductionContract,
    /// Explicit arithmetic precision tag.
    pub precision_tag: String,
}

impl SpeechNumericRouteKey {
    /// Canonical G4 CPU fp32 Whisper encoder route.
    #[must_use]
    pub fn g4_whisper_cpu_f32() -> Self {
        Self {
            route_id: SPEECH_G4_NUMERIC_ROUTE_CPU_F32.to_owned(),
            reduction_contract: SpeechReductionContract::BatchAndPageInvariantF32,
            precision_tag: "cpu-f32".to_owned(),
        }
    }
}

/// Versioned typed prefix key governing immutable speech encoder-frame reuse.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpeechEncoderPrefixKey {
    /// Contract version (must equal [`SPEECH_ENCODER_CONTRACT_VERSION`]).
    pub contract_version: u32,
    /// Exact input audio, preprocessing revision, chunk bounds, and mask.
    pub input: ExactAudioInputKey,
    /// Admitted Whisper model identity & weights digest.
    pub model: SpeechModelKey,
    /// Sharing authority & monotonic generation.
    pub authority: SpeechSharingAuthorityKey,
    /// Fixed numeric route & reduction contract.
    pub numeric_route: SpeechNumericRouteKey,
}

impl SpeechEncoderPrefixKey {
    /// Validate that all typed fields are populated and contract-compatible.
    ///
    /// # Errors
    /// Returns [`FwError::InvalidRequest`] on version mismatch or malformed fields.
    pub fn validate(&self) -> FwResult<()> {
        if self.contract_version != SPEECH_ENCODER_CONTRACT_VERSION {
            return Err(FwError::InvalidRequest(format!(
                "encoder_state: unsupported contract_version {} (supported: {SPEECH_ENCODER_CONTRACT_VERSION})",
                self.contract_version
            )));
        }
        if !is_sha256_hex(&self.input.audio_samples_sha256)
            || !is_sha256_hex(&self.input.mask_digest_sha256)
            || !is_sha256_hex(&self.model.weights_sha256)
        {
            return Err(FwError::InvalidRequest(
                "encoder_state: prefix key SHA-256 digests must be 64 lowercase hex chars"
                    .to_owned(),
            ));
        }
        if self.authority.sharing_authority.trim().is_empty() || self.authority.generation == 0 {
            return Err(FwError::InvalidRequest(
                "encoder_state: sharing_authority must be non-empty and generation >= 1".to_owned(),
            ));
        }
        if self.numeric_route.route_id.trim().is_empty() {
            return Err(FwError::InvalidRequest(
                "encoder_state: numeric_route.route_id must not be empty".to_owned(),
            ));
        }
        Ok(())
    }

    /// Canonical SHA-256 digest covering all typed prefix key fields.
    #[must_use]
    pub fn prefix_digest_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"fw.ucr38.speech_prefix_key.v1\0");
        h.update(self.contract_version.to_le_bytes());
        update_len_str(&mut h, &self.input.audio_samples_sha256);
        h.update(self.input.sample_rate_hz.to_le_bytes());
        h.update((self.input.sample_count as u64).to_le_bytes());
        update_len_str(&mut h, &self.input.preprocessing_revision);
        update_len_str(&mut h, &self.input.frontend_revision);
        h.update((self.input.chunk_frame_offset as u64).to_le_bytes());
        h.update((self.input.chunk_n_frames as u64).to_le_bytes());
        update_len_str(&mut h, &self.input.mask_digest_sha256);
        update_len_str(&mut h, &self.model.store_id);
        update_len_str(&mut h, &self.model.model_id);
        update_len_str(&mut h, &self.model.weights_sha256);
        h.update(self.model.n_mels.to_le_bytes());
        h.update(self.model.n_audio_ctx.to_le_bytes());
        h.update(self.model.n_audio_state.to_le_bytes());
        h.update(self.model.n_audio_layer.to_le_bytes());
        update_len_str(&mut h, &self.authority.sharing_authority);
        h.update(self.authority.generation.to_le_bytes());
        update_len_str(&mut h, &self.numeric_route.route_id);
        update_len_str(&mut h, self.numeric_route.reduction_contract.as_str());
        update_len_str(&mut h, &self.numeric_route.precision_tag);
        hex_lower(&h.finalize())
    }

    /// Diagnostic digest of `(audio_samples, chunk_offset, chunk_n_frames, model)`
    /// used to classify authority/generation/route/preprocessing/mask misses.
    #[must_use]
    pub fn content_and_model_digest_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"fw.ucr38.speech_content_model.v1\0");
        update_len_str(&mut h, &self.input.audio_samples_sha256);
        h.update((self.input.chunk_frame_offset as u64).to_le_bytes());
        h.update((self.input.chunk_n_frames as u64).to_le_bytes());
        update_len_str(&mut h, &self.model.weights_sha256);
        hex_lower(&h.finalize())
    }
}

/// Monotonic completion fence guarding physical page retirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpeechCompletionFenceId(pub u64);

/// Placement hint controlling which frame offset inside the first physical
/// attention page holds logical frame 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpeechPagePlacementHint {
    /// Starting frame slot inside the first physical attention page (modulo
    /// `physical_page_capacity_frames`).
    pub logical_chunk_start_offset_frames: usize,
}

/// Immutable fixed-capacity physical attention page holding read-only Whisper
/// encoder frames.
#[derive(Debug, Clone)]
pub struct SpeechAttentionPage {
    /// Attention-page schema version ([`SPEECH_ATTENTION_PAGE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Pool-assigned physical page identifier.
    pub physical_page_id: u64,
    /// Starting frame index inside this physical page where this chunk slice begins.
    pub slot_offset_frames: usize,
    /// Number of valid logical encoder frames stored in this physical page.
    pub frame_count: usize,
    /// Hidden width per frame (`n_audio_state`).
    pub state_dim: usize,
    /// Byte length of the valid logical frame slice (`frame_count * state_dim * 4`).
    pub valid_byte_len: usize,
    /// Full immutable physical page backing (`page_capacity_frames * state_dim`).
    page_backing: Arc<[f32]>,
    /// SHA-256 of the valid frame slice within this physical page.
    pub valid_slice_sha256: String,
}

impl SpeechAttentionPage {
    /// Read-only view of the valid logical frames stored in this physical page.
    #[must_use]
    pub fn valid_frames_slice(&self) -> &[f32] {
        let start = self.slot_offset_frames * self.state_dim;
        let len = self.frame_count * self.state_dim;
        &self.page_backing[start..start + len]
    }
}

/// Bit-exact comparison vector between two [`ImmutableSpeechEncoderState`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitExactFrameParity {
    /// Whether every `f32::to_bits()` element and shape matched identically.
    pub bit_exact: bool,
    /// Total logical float elements compared (`frame_count * state_dim`).
    pub compared_elements: usize,
    /// Total logical bytes compared (`compared_elements * 4`).
    pub compared_bytes: usize,
    /// Expected (reference) encoder bytes SHA-256.
    pub expected_sha256: String,
    /// Observed (candidate) encoder bytes SHA-256.
    pub observed_sha256: String,
    /// First diverging float index and `(expected_bits, observed_bits)` if any.
    pub first_divergence: Option<(usize, u32, u32)>,
}

/// Versioned immutable Whisper G4 encoder-frame state shareable across callers.
///
/// Contains **zero** private decoder state (`DecoderState` / `KvCache`) and
/// exposes **no** mutable access to shared frames.
#[derive(Debug, Clone)]
pub struct ImmutableSpeechEncoderState {
    /// Contract version ([`SPEECH_ENCODER_CONTRACT_VERSION`]).
    pub contract_version: u32,
    /// Attention-page schema version ([`SPEECH_ATTENTION_PAGE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Typed prefix key authorizing reuse of this state.
    pub key: SpeechEncoderPrefixKey,
    /// Canonical SHA-256 digest of [`Self::key`].
    pub key_digest_sha256: String,
    /// Pool allocation slot identifier.
    pub slot_id: u64,
    /// Completion fence guarding physical reclamation of this state's pages.
    pub completion_fence: SpeechCompletionFenceId,
    /// Starting frame slot inside the first physical page.
    pub logical_chunk_start_offset_frames: usize,
    /// Total logical encoder frames (`chunk_n_frames / 2`).
    pub frame_count: usize,
    /// Hidden width per frame (`n_audio_state`).
    pub state_dim: usize,
    /// Physical attention pages covering this logical chunk in logical order.
    attention_pages: Vec<SpeechAttentionPage>,
    /// Execution provenance returned by [`encoder::forward_from_full_mel_window`].
    pub execution: EncoderExecution,
    /// SHA-256 of the canonical log-mel window bytes (`f32::to_bits().to_le_bytes()`).
    pub mel_bytes_sha256: String,
    /// SHA-256 of the contiguous logical encoder frame bytes (`f32::to_bits().to_le_bytes()`).
    pub encoder_bytes_sha256: String,
    /// Exact byte length of logical encoder frames (`frame_count * state_dim * 4`).
    pub logical_frame_bytes: usize,
    /// Physical bytes reserved across all backing attention page frames.
    pub physical_allocated_bytes: usize,
}

impl ImmutableSpeechEncoderState {
    /// Read-only slice of the physical attention pages backing this state.
    #[must_use]
    pub fn attention_pages(&self) -> &[SpeechAttentionPage] {
        &self.attention_pages
    }

    /// Physical page IDs backing this logical chunk, in logical order.
    #[must_use]
    pub fn physical_page_ids(&self) -> Vec<u64> {
        self.attention_pages
            .iter()
            .map(|p| p.physical_page_id)
            .collect()
    }

    /// Reconstruct the contiguous logical `[frame_count, state_dim]` encoder
    /// matrix by reading strictly across [`Self::attention_pages`] in fixed
    /// logical order.
    #[must_use]
    pub fn reconstruct_logical_mat(&self) -> Mat {
        let mut data = Vec::with_capacity(self.frame_count * self.state_dim);
        for page in &self.attention_pages {
            data.extend_from_slice(page.valid_frames_slice());
        }
        Mat::from_vec(self.frame_count, self.state_dim, data)
    }

    /// Reconstruct canonical IEEE-754 little-endian encoder frame bytes across
    /// physical page boundaries.
    #[must_use]
    pub fn reconstruct_logical_bytes_le(&self) -> Vec<u8> {
        let mat = self.reconstruct_logical_mat();
        let mut out = Vec::with_capacity(mat.data.len() * 4);
        for v in mat.data {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        out
    }

    /// Compare this immutable encoder state bit-for-bit (`f32::to_bits()`)
    /// against `other`.
    #[must_use]
    pub fn bit_exact_parity(&self, other: &Self) -> BitExactFrameParity {
        let lhs = self.reconstruct_logical_mat();
        let rhs = other.reconstruct_logical_mat();
        let min_len = lhs.data.len().min(rhs.data.len());
        let mut first_divergence = None;
        for idx in 0..min_len {
            let lb = lhs.data[idx].to_bits();
            let rb = rhs.data[idx].to_bits();
            if lb != rb {
                first_divergence = Some((idx, lb, rb));
                break;
            }
        }
        if first_divergence.is_none() && lhs.data.len() != rhs.data.len() {
            first_divergence = Some((min_len, lhs.data.len() as u32, rhs.data.len() as u32));
        }
        let max_elems = lhs.data.len().max(rhs.data.len());
        BitExactFrameParity {
            bit_exact: first_divergence.is_none()
                && self.frame_count == other.frame_count
                && self.state_dim == other.state_dim
                && self.encoder_bytes_sha256 == other.encoder_bytes_sha256,
            compared_elements: max_elems,
            compared_bytes: max_elems * 4,
            expected_sha256: self.encoder_bytes_sha256.clone(),
            observed_sha256: other.encoder_bytes_sha256.clone(),
            first_divergence,
        }
    }
}

/// Configuration for [`SpeechEncoderStatePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechPoolConfig {
    /// Fixed number of encoder frames fitting in one physical attention page.
    pub physical_page_capacity_frames: usize,
    /// Encoder hidden dimension per frame (`n_audio_state`).
    pub state_dim: usize,
    /// Hard maximum live allocated physical bytes across active and
    /// retired-awaiting-fence pages.
    pub max_live_bytes: u64,
}

impl SpeechPoolConfig {
    /// Bytes per single physical attention page frame.
    #[must_use]
    pub const fn bytes_per_physical_page(&self) -> usize {
        self.physical_page_capacity_frames * self.state_dim * 4
    }
}

/// Explicit allocation accounting snapshot for [`SpeechEncoderStatePool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeechPoolAccounting {
    /// Physical page capacity in encoder frames.
    pub physical_page_capacity_frames: usize,
    /// Physical bytes per attention page frame.
    pub bytes_per_physical_page: usize,
    /// Monotonic count of fresh physical pages ever allocated.
    pub total_physical_pages_allocated: u64,
    /// Physical pages currently occupied (published or awaiting fence retirement).
    pub live_physical_pages: usize,
    /// Physical pages logically retired but blocked on readers or armed fences.
    pub retired_awaiting_fence_pages: usize,
    /// Reclaimed physical pages ready for safe reuse.
    pub reclaimable_free_pages: usize,
    /// Count of physical pages reused from previously reclaimed frames.
    pub physical_page_reuses: u64,
    /// Currently live allocated physical bytes.
    pub live_allocated_bytes: u64,
    /// Peak live allocated physical bytes.
    pub peak_allocated_bytes: u64,
    /// Cumulative physical bytes allocated across all publish operations.
    pub cumulative_allocated_bytes: u64,
    /// Cumulative physical bytes reclaimed after quiescence and fence retirement.
    pub reclaimed_bytes: u64,
    /// Count of exact prefix-key shared hits.
    pub cache_hits: u64,
    /// Count of prefix-key misses.
    pub cache_misses: u64,
    /// Count of misses where content+model matched but authority, generation,
    /// route, preprocessing revision, or mask diverged.
    pub authority_or_route_mismatches_isolated: u64,
    /// Count of encodes cancelled before completion-fence publish.
    pub cancelled_before_publish: u64,
}

/// Structured lifecycle trace separating logical release, completion-fence
/// retirement, physical reclamation, and physical reuse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeechPoolTraceEvent {
    /// Physical attention pages allocated for a new slot.
    Allocated {
        slot_id: u64,
        physical_page_ids: Vec<u64>,
        logical_chunk_offset: usize,
        bytes: u64,
        fence_id: SpeechCompletionFenceId,
        key_digest_prefix: String,
    },
    /// Physical pages reused from previously reclaimed page frames.
    PhysicallyReused {
        new_slot_id: u64,
        reused_physical_page_ids: Vec<u64>,
        prior_slot_id: u64,
        bytes: u64,
    },
    /// Encoder computation finished and published behind its completion fence.
    CompletedFencePublished {
        slot_id: u64,
        fence_id: SpeechCompletionFenceId,
        encoder_bytes_sha256: String,
    },
    /// Exact prefix-key hit sharing immutable attention pages read-only.
    SharedHit {
        slot_id: u64,
        physical_page_ids: Vec<u64>,
        active_readers: usize,
        key_digest_prefix: String,
    },
    /// Miss isolated despite matching audio/chunk/model because authority,
    /// generation, numeric route, preprocessing revision, or mask differed.
    AuthorityOrKeyMismatchIsolated {
        reason: String,
        key_digest_prefix: String,
    },
    /// Reader lease dropped or explicitly logically released (does NOT reclaim
    /// physical pages while readers remain or fence is armed).
    LogicalReleased {
        slot_id: u64,
        remaining_readers: usize,
        fence_retired: bool,
    },
    /// Entry removed from active lookup index; physical pages await quiescence
    /// and completion-fence retirement.
    LogicallyRetired {
        slot_id: u64,
        remaining_readers: usize,
        fence_retired: bool,
    },
    /// Armed completion fence retired.
    FenceRetired {
        fence_id: SpeechCompletionFenceId,
        slot_id: u64,
    },
    /// Physical pages returned to free list AFTER quiescence AND fence retirement.
    PhysicallyReclaimed {
        slot_id: u64,
        physical_page_ids: Vec<u64>,
        reclaimed_bytes: u64,
    },
    /// Cooperative cancellation fired before completion-fence publish.
    CancelledBeforeFence {
        slot_id: u64,
        physical_page_ids: Vec<u64>,
        reclaimed_bytes: u64,
    },
}

type ScratchReservation = (u64, SpeechCompletionFenceId, Vec<(u64, Option<u64>)>, u64);

struct SlotRecord {
    state: Arc<ImmutableSpeechEncoderState>,
    content_model_digest: String,
    active_readers: usize,
    fence_retired: bool,
    logically_retired: bool,
    physically_reclaimed: bool,
}

struct PoolInner {
    cfg: SpeechPoolConfig,
    next_slot_id: u64,
    next_fence_id: u64,
    next_physical_page_id: u64,
    active_index: HashMap<String, u64>,
    slots: BTreeMap<u64, SlotRecord>,
    fence_to_slot: HashMap<SpeechCompletionFenceId, u64>,
    free_physical_pages: VecDeque<(u64, u64)>,
    accounting: SpeechPoolAccounting,
    trace: Vec<SpeechPoolTraceEvent>,
}

impl PoolInner {
    fn new(cfg: SpeechPoolConfig) -> Self {
        let bytes_per_page = cfg.bytes_per_physical_page();
        Self {
            cfg,
            next_slot_id: 1,
            next_fence_id: 1,
            next_physical_page_id: 1,
            active_index: HashMap::new(),
            slots: BTreeMap::new(),
            fence_to_slot: HashMap::new(),
            free_physical_pages: VecDeque::new(),
            accounting: SpeechPoolAccounting {
                physical_page_capacity_frames: cfg.physical_page_capacity_frames,
                bytes_per_physical_page: bytes_per_page,
                total_physical_pages_allocated: 0,
                live_physical_pages: 0,
                retired_awaiting_fence_pages: 0,
                reclaimable_free_pages: 0,
                physical_page_reuses: 0,
                live_allocated_bytes: 0,
                peak_allocated_bytes: 0,
                cumulative_allocated_bytes: 0,
                reclaimed_bytes: 0,
                cache_hits: 0,
                cache_misses: 0,
                authority_or_route_mismatches_isolated: 0,
                cancelled_before_publish: 0,
            },
            trace: Vec::new(),
        }
    }

    fn refresh_gauges(&mut self) {
        let mut live_pages = 0usize;
        let mut awaiting_pages = 0usize;
        for rec in self.slots.values() {
            if !rec.physically_reclaimed {
                let count = rec.state.attention_pages.len();
                live_pages += count;
                if rec.logically_retired && (rec.active_readers > 0 || !rec.fence_retired) {
                    awaiting_pages += count;
                }
            }
        }
        self.accounting.live_physical_pages = live_pages;
        self.accounting.retired_awaiting_fence_pages = awaiting_pages;
        self.accounting.reclaimable_free_pages = self.free_physical_pages.len();
        self.accounting.live_allocated_bytes =
            (live_pages as u64) * (self.accounting.bytes_per_physical_page as u64);
        if self.accounting.live_allocated_bytes > self.accounting.peak_allocated_bytes {
            self.accounting.peak_allocated_bytes = self.accounting.live_allocated_bytes;
        }
    }

    fn diagnose_mismatch(&self, requested: &SpeechEncoderPrefixKey) -> Option<String> {
        let cm = requested.content_and_model_digest_sha256();
        for &slot_id in self.active_index.values() {
            if let Some(rec) = self.slots.get(&slot_id)
                && rec.content_model_digest == cm
            {
                let existing = &rec.state.key;
                if existing.authority.sharing_authority != requested.authority.sharing_authority {
                    return Some("sharing_authority_changed".to_owned());
                }
                if existing.authority.generation != requested.authority.generation {
                    return Some("authority_generation_changed".to_owned());
                }
                if existing.numeric_route != requested.numeric_route {
                    return Some("numeric_route_changed".to_owned());
                }
                if existing.input.preprocessing_revision != requested.input.preprocessing_revision {
                    return Some("preprocessing_revision_changed".to_owned());
                }
                if existing.input.mask_digest_sha256 != requested.input.mask_digest_sha256 {
                    return Some("mask_digest_changed".to_owned());
                }
                return Some("prefix_key_field_changed".to_owned());
            }
        }
        None
    }
}

/// RAII reader lease on a published [`ImmutableSpeechEncoderState`].
pub struct SpeechEncoderStateLease {
    state: Arc<ImmutableSpeechEncoderState>,
    pool: Arc<Mutex<PoolInner>>,
    released: AtomicBool,
    was_cache_hit: bool,
}

impl SpeechEncoderStateLease {
    /// Immutable shared speech encoder state.
    #[must_use]
    pub fn state(&self) -> &ImmutableSpeechEncoderState {
        &self.state
    }

    /// Whether this lease hit an existing immutable entry (`true`) or encoded
    /// fresh frames (`false`).
    #[must_use]
    pub fn was_cache_hit(&self) -> bool {
        self.was_cache_hit
    }

    /// Completion fence guarding this slot's physical attention pages.
    #[must_use]
    pub fn completion_fence(&self) -> SpeechCompletionFenceId {
        self.state.completion_fence
    }

    /// Explicitly release this reader lease logically (idempotent; also runs on
    /// [`Drop`]).
    pub fn logical_release(&self) {
        if self.released.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut inner = self
            .pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(rec) = inner.slots.get_mut(&self.state.slot_id) {
            rec.active_readers = rec.active_readers.saturating_sub(1);
            let remaining = rec.active_readers;
            let fence_retired = rec.fence_retired;
            inner.trace.push(SpeechPoolTraceEvent::LogicalReleased {
                slot_id: self.state.slot_id,
                remaining_readers: remaining,
                fence_retired,
            });
            inner.refresh_gauges();
        }
    }
}

impl Drop for SpeechEncoderStateLease {
    fn drop(&mut self) {
        self.logical_release();
    }
}

impl fmt::Debug for SpeechEncoderStateLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpeechEncoderStateLease")
            .field("slot_id", &self.state.slot_id)
            .field("completion_fence", &self.state.completion_fence)
            .field("was_cache_hit", &self.was_cache_hit)
            .field("released", &self.released.load(Ordering::Acquire))
            .finish()
    }
}

/// Shared pool of immutable Whisper G4 encoder-frame states backed by
/// fixed-capacity physical attention pages with explicit allocation accounting
/// and completion fences.
#[derive(Clone)]
pub struct SpeechEncoderStatePool {
    inner: Arc<Mutex<PoolInner>>,
}

impl SpeechEncoderStatePool {
    /// Construct a new pool with `cfg`.
    ///
    /// # Errors
    /// Returns [`FwError::InvalidRequest`] if any dimension or budget is zero.
    pub fn new(cfg: SpeechPoolConfig) -> FwResult<Self> {
        if cfg.physical_page_capacity_frames == 0 || cfg.state_dim == 0 || cfg.max_live_bytes == 0 {
            return Err(FwError::InvalidRequest(
                "encoder_state: SpeechPoolConfig requires non-zero capacity, state_dim, and max_live_bytes"
                    .to_owned(),
            ));
        }
        Ok(Self {
            inner: Arc::new(Mutex::new(PoolInner::new(cfg))),
        })
    }

    /// Look up an existing published immutable speech encoder state by exact
    /// [`SpeechEncoderPrefixKey`].
    ///
    /// # Errors
    /// Propagates prefix-key validation errors.
    pub fn lookup(
        &self,
        key: &SpeechEncoderPrefixKey,
    ) -> FwResult<Option<SpeechEncoderStateLease>> {
        key.validate()?;
        let digest = key.prefix_digest_sha256();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&slot_id) = inner.active_index.get(&digest)
            && let Some(rec) = inner.slots.get_mut(&slot_id)
            && !rec.logically_retired
            && !rec.physically_reclaimed
        {
            rec.active_readers += 1;
            let readers = rec.active_readers;
            let state = Arc::clone(&rec.state);
            let page_ids = state.physical_page_ids();
            inner.accounting.cache_hits += 1;
            inner.trace.push(SpeechPoolTraceEvent::SharedHit {
                slot_id,
                physical_page_ids: page_ids,
                active_readers: readers,
                key_digest_prefix: digest[..12].to_owned(),
            });
            return Ok(Some(SpeechEncoderStateLease {
                state,
                pool: Arc::clone(&self.inner),
                released: AtomicBool::new(false),
                was_cache_hit: true,
            }));
        }
        Ok(None)
    }

    /// Look up `key` or run an isolated Whisper encoder pass (`log_mel` ->
    /// `encoder::forward_from_full_mel_window`) inside `model`'s admitted
    /// CPU-only compute grant, publishing immutable attention-paged frames.
    ///
    /// # Errors
    /// Propagates admission, prefix-key, budget, cancellation, and encoder errors.
    pub fn get_or_encode_isolated(
        &self,
        model: &AdmittedModel,
        key: SpeechEncoderPrefixKey,
        audio: CanonicalAudio<'_>,
        placement: SpeechPagePlacementHint,
        worker_grant: usize,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<SpeechEncoderStateLease> {
        model.check_admitted()?;
        validate_key_against_model_and_audio(&key, model, &audio)?;
        if let Some(hit) = self.lookup(&key)? {
            return Ok(hit);
        }
        self.record_miss_diagnostics(&key);
        let enc_frames = key.input.chunk_n_frames / 2;
        let (slot_id, fence_id, scratch_pages, scratch_bytes) =
            self.reserve_scratch(enc_frames, placement)?;

        let encoded = match encode_single_chunk(
            model,
            &audio,
            key.input.chunk_frame_offset,
            key.input.chunk_n_frames,
            worker_grant,
            checkpoint,
        ) {
            Ok(out) => out,
            Err(err) => {
                self.abort_before_fence(slot_id, scratch_pages, scratch_bytes);
                return Err(err);
            }
        };

        self.publish_with_reservation(
            key,
            encoded.0,
            encoded.1,
            encoded.2,
            placement,
            slot_id,
            fence_id,
            scratch_pages,
        )
    }

    /// Execute a real batched encoding pass across arbitrary neighboring
    /// requests inside `model`'s bounded CPU compute grant, reusing hits and
    /// publishing each miss at its requested [`SpeechPagePlacementHint`].
    ///
    /// # Errors
    /// Propagates admission, validation, budget, cancellation, and encoder errors.
    pub fn get_or_encode_batch(
        &self,
        model: &AdmittedModel,
        batch: &[(
            SpeechEncoderPrefixKey,
            CanonicalAudio<'_>,
            SpeechPagePlacementHint,
        )],
        worker_grant: usize,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Vec<SpeechEncoderStateLease>> {
        if batch.is_empty() {
            return Err(FwError::InvalidRequest(
                "encoder_state: batch must not be empty".to_owned(),
            ));
        }
        model.check_admitted()?;
        for (key, audio, _) in batch {
            validate_key_against_model_and_audio(key, model, audio)?;
        }

        let mut results: Vec<Option<SpeechEncoderStateLease>> =
            (0..batch.len()).map(|_| None).collect();
        let mut misses = Vec::new();

        for (idx, (key, _, _)) in batch.iter().enumerate() {
            if let Some(hit) = self.lookup(key)? {
                results[idx] = Some(hit);
            } else {
                self.record_miss_diagnostics(key);
                misses.push(idx);
            }
        }

        if !misses.is_empty() {
            let mut reservations = Vec::with_capacity(misses.len());
            for &idx in &misses {
                let (key, _, placement) = &batch[idx];
                match self.reserve_scratch(key.input.chunk_n_frames / 2, *placement) {
                    Ok(res) => reservations.push(res),
                    Err(err) => {
                        for (sid, _, pages, bytes) in reservations {
                            self.abort_before_fence(sid, pages, bytes);
                        }
                        return Err(err);
                    }
                }
            }

            // Encode all missed neighbors inside a single admitted CPU compute
            // operation so neighbor requests genuinely co-execute in the same
            // batch pass with fixed deterministic reduction order.
            let encoded_batch: FwResult<Vec<(Mat, EncoderExecution, String)>> = model
                .run_admitted_compute(worker_grant, checkpoint, |loaded, workers, guarded| {
                    let mut outs = Vec::with_capacity(misses.len());
                    for &idx in &misses {
                        guarded()?;
                        let (key, audio, _) = &batch[idx];
                        let full_mel = mel::log_mel_with_checkpoint(
                            audio.samples,
                            &loaded.filters,
                            workers,
                            guarded,
                        )?;
                        let mel_window = mel::chunk_frames(
                            &full_mel,
                            key.input.chunk_frame_offset,
                            key.input.chunk_n_frames,
                        );
                        let mel_sha = hash_f32_slice_le(&mel_window.data);
                        let (enc_mat, exec) = encoder::forward_from_full_mel_window(
                            &loaded.encoder,
                            &full_mel,
                            key.input.chunk_frame_offset,
                            key.input.chunk_n_frames,
                            workers,
                            guarded,
                        )?;
                        outs.push((enc_mat, exec, mel_sha));
                    }
                    Ok(outs)
                });

            let encoded_batch = match encoded_batch {
                Ok(outs) => outs,
                Err(err) => {
                    for (sid, _, pages, bytes) in reservations {
                        self.abort_before_fence(sid, pages, bytes);
                    }
                    return Err(err);
                }
            };

            for ((&idx, (enc_mat, exec, mel_sha)), (slot_id, fence_id, scratch_pages, _)) in
                misses.iter().zip(encoded_batch).zip(reservations)
            {
                let (key, _, placement) = &batch[idx];
                let lease = self.publish_with_reservation(
                    key.clone(),
                    enc_mat,
                    exec,
                    mel_sha,
                    *placement,
                    slot_id,
                    fence_id,
                    scratch_pages,
                )?;
                results[idx] = Some(lease);
            }
        }

        Ok(results
            .into_iter()
            .map(|opt| opt.expect("every batch entry resolved"))
            .collect())
    }

    /// Logically retire a published key from the active lookup table without
    /// physically reclaiming its pages while readers remain or its fence is armed.
    pub fn retire_key(&self, key: &SpeechEncoderPrefixKey) -> bool {
        let digest = key.prefix_digest_sha256();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(slot_id) = inner.active_index.remove(&digest) else {
            return false;
        };
        if let Some(rec) = inner.slots.get_mut(&slot_id) {
            rec.logically_retired = true;
            let remaining = rec.active_readers;
            let fence_retired = rec.fence_retired;
            inner.trace.push(SpeechPoolTraceEvent::LogicallyRetired {
                slot_id,
                remaining_readers: remaining,
                fence_retired,
            });
            inner.refresh_gauges();
            return true;
        }
        false
    }

    /// Logically retire all active entries (e.g., on reset/generation rollover).
    pub fn reset_logical_index(&self) -> usize {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut retired_slots: Vec<u64> = inner.active_index.values().copied().collect();
        retired_slots.sort_unstable();
        inner.active_index.clear();
        let mut count = 0usize;
        for slot_id in retired_slots {
            if let Some(rec) = inner.slots.get_mut(&slot_id)
                && !rec.logically_retired
            {
                rec.logically_retired = true;
                let remaining = rec.active_readers;
                let fence_retired = rec.fence_retired;
                inner.trace.push(SpeechPoolTraceEvent::LogicallyRetired {
                    slot_id,
                    remaining_readers: remaining,
                    fence_retired,
                });
                count += 1;
            }
        }
        inner.refresh_gauges();
        count
    }

    /// Retire an armed [`SpeechCompletionFenceId`], permitting physical
    /// reclamation once all readers have quiesced and the slot is logically retired.
    ///
    /// # Errors
    /// Returns [`FwError::InvalidRequest`] if `fence_id` is unknown.
    pub fn retire_fence(&self, fence_id: SpeechCompletionFenceId) -> FwResult<()> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(&slot_id) = inner.fence_to_slot.get(&fence_id) else {
            return Err(FwError::InvalidRequest(format!(
                "encoder_state: unknown completion fence {fence_id:?}"
            )));
        };
        if let Some(rec) = inner.slots.get_mut(&slot_id)
            && !rec.fence_retired
        {
            rec.fence_retired = true;
            inner
                .trace
                .push(SpeechPoolTraceEvent::FenceRetired { fence_id, slot_id });
            inner.refresh_gauges();
        }
        Ok(())
    }

    /// Physically reclaim every slot that is simultaneously logically retired,
    /// reader-quiescent (`active_readers == 0`), and fence-retired.
    pub fn reclaim_retired_pages(&self) -> usize {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bytes_per_page = inner.accounting.bytes_per_physical_page as u64;
        let ready: Vec<u64> = inner
            .slots
            .iter()
            .filter_map(|(&slot_id, rec)| {
                if rec.logically_retired
                    && rec.active_readers == 0
                    && rec.fence_retired
                    && !rec.physically_reclaimed
                {
                    Some(slot_id)
                } else {
                    None
                }
            })
            .collect();

        let mut reclaimed_pages = 0usize;
        for slot_id in ready {
            let (page_ids, reclaimed_bytes) = {
                let rec = inner.slots.get_mut(&slot_id).expect("slot exists");
                rec.physically_reclaimed = true;
                let page_ids = rec.state.physical_page_ids();
                let reclaimed_bytes = (page_ids.len() as u64) * bytes_per_page;
                (page_ids, reclaimed_bytes)
            };
            reclaimed_pages += page_ids.len();
            for &pid in &page_ids {
                inner.free_physical_pages.push_back((pid, slot_id));
            }
            inner.accounting.reclaimed_bytes += reclaimed_bytes;
            inner.trace.push(SpeechPoolTraceEvent::PhysicallyReclaimed {
                slot_id,
                physical_page_ids: page_ids,
                reclaimed_bytes,
            });
        }
        inner.refresh_gauges();
        reclaimed_pages
    }

    /// Snapshot allocation accounting counters and gauges.
    #[must_use]
    pub fn accounting(&self) -> SpeechPoolAccounting {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .accounting
            .clone()
    }

    /// Snapshot the ordered lifecycle trace.
    #[must_use]
    pub fn trace(&self) -> Vec<SpeechPoolTraceEvent> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .trace
            .clone()
    }

    fn record_miss_diagnostics(&self, key: &SpeechEncoderPrefixKey) {
        let digest = key.prefix_digest_sha256();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.accounting.cache_misses += 1;
        if let Some(reason) = inner.diagnose_mismatch(key) {
            inner.accounting.authority_or_route_mismatches_isolated += 1;
            inner
                .trace
                .push(SpeechPoolTraceEvent::AuthorityOrKeyMismatchIsolated {
                    reason,
                    key_digest_prefix: digest[..12].to_owned(),
                });
        }
    }

    fn reserve_scratch(
        &self,
        frame_count: usize,
        placement: SpeechPagePlacementHint,
    ) -> FwResult<ScratchReservation> {
        if frame_count == 0 {
            return Err(FwError::InvalidRequest(
                "encoder_state: frame_count must be > 0".to_owned(),
            ));
        }
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cap = inner.cfg.physical_page_capacity_frames;
        let offset = placement.logical_chunk_start_offset_frames % cap;
        let pages_needed = (offset + frame_count).div_ceil(cap);
        let bytes_per_page = inner.accounting.bytes_per_physical_page as u64;
        let needed_bytes = (pages_needed as u64) * bytes_per_page;

        if inner.accounting.live_allocated_bytes + needed_bytes > inner.cfg.max_live_bytes {
            return Err(FwError::InvalidRequest(format!(
                "encoder_state.budget_exceeded: live={} + needed={} > max={}",
                inner.accounting.live_allocated_bytes, needed_bytes, inner.cfg.max_live_bytes
            )));
        }

        let slot_id = inner.next_slot_id;
        inner.next_slot_id += 1;
        let fence_id = SpeechCompletionFenceId(inner.next_fence_id);
        inner.next_fence_id += 1;

        let mut assigned = Vec::with_capacity(pages_needed);
        for _ in 0..pages_needed {
            if let Some((reused_pid, prior_slot)) = inner.free_physical_pages.pop_front() {
                assigned.push((reused_pid, Some(prior_slot)));
                inner.accounting.physical_page_reuses += 1;
            } else {
                let fresh_pid = inner.next_physical_page_id;
                inner.next_physical_page_id += 1;
                inner.accounting.total_physical_pages_allocated += 1;
                assigned.push((fresh_pid, None));
            }
        }
        inner.accounting.reclaimable_free_pages = inner.free_physical_pages.len();
        Ok((slot_id, fence_id, assigned, needed_bytes))
    }

    fn abort_before_fence(
        &self,
        slot_id: u64,
        assigned_pages: Vec<(u64, Option<u64>)>,
        bytes: u64,
    ) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut page_ids = Vec::with_capacity(assigned_pages.len());
        for (pid, prior_opt) in assigned_pages {
            page_ids.push(pid);
            inner
                .free_physical_pages
                .push_back((pid, prior_opt.unwrap_or(slot_id)));
        }
        inner.accounting.cancelled_before_publish += 1;
        inner
            .trace
            .push(SpeechPoolTraceEvent::CancelledBeforeFence {
                slot_id,
                physical_page_ids: page_ids,
                reclaimed_bytes: bytes,
            });
        inner.refresh_gauges();
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_with_reservation(
        &self,
        key: SpeechEncoderPrefixKey,
        enc_mat: Mat,
        execution: EncoderExecution,
        mel_bytes_sha256: String,
        placement: SpeechPagePlacementHint,
        slot_id: u64,
        fence_id: SpeechCompletionFenceId,
        assigned_pages: Vec<(u64, Option<u64>)>,
    ) -> FwResult<SpeechEncoderStateLease> {
        let frame_count = enc_mat.rows;
        let state_dim = enc_mat.cols;
        let encoder_bytes_sha256 = hash_f32_slice_le(&enc_mat.data);
        let key_digest = key.prefix_digest_sha256();
        let content_model_digest = key.content_and_model_digest_sha256();

        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state_dim != inner.cfg.state_dim {
            return Err(FwError::InvalidRequest(format!(
                "encoder_state: encoded state_dim {state_dim} != pool state_dim {}",
                inner.cfg.state_dim
            )));
        }

        let cap = inner.cfg.physical_page_capacity_frames;
        let start_offset = placement.logical_chunk_start_offset_frames % cap;
        let pages_needed = (start_offset + frame_count).div_ceil(cap);
        if assigned_pages.len() != pages_needed {
            return Err(FwError::InvalidRequest(format!(
                "encoder_state: reserved {} pages but {frame_count} frames at offset {start_offset} require {pages_needed}",
                assigned_pages.len()
            )));
        }

        let mut attention_pages = Vec::with_capacity(pages_needed);
        let mut cursor = 0usize;
        for (page_idx, &(physical_page_id, _)) in assigned_pages.iter().enumerate() {
            let slot_offset_frames = if page_idx == 0 { start_offset } else { 0 };
            let remaining = frame_count - cursor;
            let count = remaining.min(cap - slot_offset_frames);
            // Poison unused frame slots inside each physical page so any
            // boundary bug immediately diverges.
            let mut backing = vec![-777.5f32; cap * state_dim];
            let src_start = cursor * state_dim;
            let src_len = count * state_dim;
            let dst_start = slot_offset_frames * state_dim;
            backing[dst_start..dst_start + src_len]
                .copy_from_slice(&enc_mat.data[src_start..src_start + src_len]);
            let valid_slice_sha256 = hash_f32_slice_le(&backing[dst_start..dst_start + src_len]);
            attention_pages.push(SpeechAttentionPage {
                schema_version: SPEECH_ATTENTION_PAGE_SCHEMA_VERSION,
                physical_page_id,
                slot_offset_frames,
                frame_count: count,
                state_dim,
                valid_byte_len: src_len * 4,
                page_backing: Arc::from(backing.into_boxed_slice()),
                valid_slice_sha256,
            });
            cursor += count;
        }

        let physical_allocated_bytes = pages_needed * inner.accounting.bytes_per_physical_page;
        let state = Arc::new(ImmutableSpeechEncoderState {
            contract_version: SPEECH_ENCODER_CONTRACT_VERSION,
            schema_version: SPEECH_ATTENTION_PAGE_SCHEMA_VERSION,
            key,
            key_digest_sha256: key_digest.clone(),
            slot_id,
            completion_fence: fence_id,
            logical_chunk_start_offset_frames: start_offset,
            frame_count,
            state_dim,
            attention_pages,
            execution,
            mel_bytes_sha256,
            encoder_bytes_sha256: encoder_bytes_sha256.clone(),
            logical_frame_bytes: frame_count * state_dim * 4,
            physical_allocated_bytes,
        });

        let page_ids = state.physical_page_ids();
        let reused_pages: Vec<(u64, u64)> = assigned_pages
            .iter()
            .filter_map(|&(pid, prior)| prior.map(|ps| (pid, ps)))
            .collect();
        if !reused_pages.is_empty() {
            let prior_slot_id = reused_pages[0].1;
            inner.trace.push(SpeechPoolTraceEvent::PhysicallyReused {
                new_slot_id: slot_id,
                reused_physical_page_ids: reused_pages.iter().map(|&(pid, _)| pid).collect(),
                prior_slot_id,
                bytes: physical_allocated_bytes as u64,
            });
        }

        inner.accounting.cumulative_allocated_bytes += physical_allocated_bytes as u64;
        inner.trace.push(SpeechPoolTraceEvent::Allocated {
            slot_id,
            physical_page_ids: page_ids,
            logical_chunk_offset: start_offset,
            bytes: physical_allocated_bytes as u64,
            fence_id,
            key_digest_prefix: key_digest[..12].to_owned(),
        });
        inner
            .trace
            .push(SpeechPoolTraceEvent::CompletedFencePublished {
                slot_id,
                fence_id,
                encoder_bytes_sha256,
            });

        inner.fence_to_slot.insert(fence_id, slot_id);
        inner.active_index.insert(key_digest, slot_id);
        inner.slots.insert(
            slot_id,
            SlotRecord {
                state: Arc::clone(&state),
                content_model_digest,
                active_readers: 1,
                fence_retired: false,
                logically_retired: false,
                physically_reclaimed: false,
            },
        );
        inner.refresh_gauges();

        Ok(SpeechEncoderStateLease {
            state,
            pool: Arc::clone(&self.inner),
            released: AtomicBool::new(false),
            was_cache_hit: false,
        })
    }
}

/// Caller-private Whisper decoder continuation configuration. Never stored
/// inside [`ImmutableSpeechEncoderState`] or [`SpeechEncoderStatePool`].
#[derive(Clone, PartialEq, Eq)]
pub struct PrivateSpeechContinuationConfig {
    /// Caller-private session identifier (redacted on debug output).
    pub session_id: String,
    /// Optional explicit language code (e.g. `Some("en")`).
    pub language: Option<String>,
    /// Whether to translate rather than transcribe.
    pub translate: bool,
    /// Optional caller-private prompt tokens prepended via SOT-prev before the
    /// standard Whisper SOT sequence.
    pub private_prompt_tokens: Vec<i32>,
    /// Maximum greedy decode tokens to emit from the private [`DecoderState`].
    pub max_decode_tokens: usize,
    /// Requested CPU worker grant (`<= admission.limits.max_workers`).
    pub worker_grant: usize,
}

impl fmt::Debug for PrivateSpeechContinuationConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digest = sha256_hex(self.session_id.as_bytes());
        f.debug_struct("PrivateSpeechContinuationConfig")
            .field("session_id", &format!("redacted:sess#{}", &digest[..12]))
            .field("language", &self.language)
            .field("translate", &self.translate)
            .field("private_prompt_len", &self.private_prompt_tokens.len())
            .field("max_decode_tokens", &self.max_decode_tokens)
            .finish()
    }
}

/// Output of a strictly caller-private Whisper decoder continuation run over
/// an immutable shared [`ImmutableSpeechEncoderState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivateSpeechContinuationOutput {
    /// Decoded text produced from this caller's private [`DecoderState`].
    pub decoded_text: String,
    /// Emitted token IDs (excluding SOT prompt tokens and terminating EOT).
    pub emitted_tokens: Vec<i32>,
    /// SHA-256 of the first greedy step logits (`f32::to_bits().to_le_bytes()`).
    pub first_step_logits_sha256: String,
    /// SHA-256 binding this caller's prompt, emitted token trajectory, and step
    /// logits (unique per private continuation).
    pub private_continuation_sha256: String,
    /// Approximate private `DecoderState` self-attention KV footprint in bytes.
    pub private_kv_bytes: usize,
    /// SHA-256 of the immutable shared encoder frame bytes consumed read-only.
    pub source_encoder_bytes_sha256: String,
}

/// Run a strictly caller-private Whisper decoder continuation over an immutable
/// [`ImmutableSpeechEncoderState`] using the real [`DecoderState`],
/// [`decoder::forward_prefill`], and [`decoder::forward_step`].
///
/// The shared [`ImmutableSpeechEncoderState`] is read exclusively through its
/// immutable [`SpeechAttentionPage`]s; no continuation state is ever stored on
/// or mutated through the shared state or pool.
///
/// # Errors
/// Propagates admission, cancellation, and decoder errors.
pub fn decode_private_continuation(
    model: &AdmittedModel,
    state: &ImmutableSpeechEncoderState,
    cfg: &PrivateSpeechContinuationConfig,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<PrivateSpeechContinuationOutput> {
    if cfg.max_decode_tokens == 0 {
        return Err(FwError::InvalidRequest(
            "encoder_state: max_decode_tokens must be > 0".to_owned(),
        ));
    }
    let model_key = SpeechModelKey::from_admitted_model(model);
    if model_key != state.key.model {
        return Err(FwError::InvalidRequest(
            "encoder_state: admitted model does not match encoder state model key".to_owned(),
        ));
    }
    let enc_mat = state.reconstruct_logical_mat();
    let enc_sha = state.encoder_bytes_sha256.clone();

    model.run_admitted_compute(cfg.worker_grant.max(1), checkpoint, |loaded, _, guarded| {
        let mut st = DecoderState::new_with_checkpoint(&loaded.decoder, &enc_mat, guarded)?;
        let tk = &loaded.tokenizer;
        let sot_seq = tk.sot_sequence(cfg.language.as_deref(), cfg.translate, false);
        let mut prompt = Vec::with_capacity(cfg.private_prompt_tokens.len() + sot_seq.len() + 1);
        let sot_position = if !cfg.private_prompt_tokens.is_empty() {
            prompt.push(tk.sot_prev);
            prompt.extend_from_slice(&cfg.private_prompt_tokens);
            prompt.len()
        } else {
            0
        };
        prompt.extend_from_slice(&sot_seq);
        if prompt.len() >= loaded.decoder.n_text_ctx() {
            return Err(FwError::InvalidRequest(format!(
                "encoder_state: prompt len {} >= decoder n_text_ctx {}",
                prompt.len(),
                loaded.decoder.n_text_ctx()
            )));
        }

        let (mut logits, _sot_logits) =
            decoder::forward_prefill(&loaded.decoder, &mut st, &prompt, sot_position, guarded)?;
        let first_step_logits_sha256 = hash_f32_slice_le(&logits);

        let mut cont_hash = Sha256::new();
        cont_hash.update(b"fw.ucr38.private_decoder_cont.v1\0");
        update_len_str(&mut cont_hash, &cfg.session_id);
        cont_hash.update((prompt.len() as u64).to_le_bytes());
        for &p in &prompt {
            cont_hash.update(p.to_le_bytes());
        }
        update_len_str(&mut cont_hash, &first_step_logits_sha256);

        let mut emitted = Vec::new();
        let max_steps = cfg
            .max_decode_tokens
            .min(loaded.decoder.n_text_ctx().saturating_sub(prompt.len()));
        for step in 0..max_steps {
            guarded()?;
            // Suppress non-text timestamp/special tokens only beyond EOT so
            // real speech tokens decode cleanly and deterministically.
            let next_tok = argmax_greedy(&logits, tk.eot, tk.sot, step == 0);
            cont_hash.update(next_tok.to_le_bytes());
            if next_tok == tk.eot {
                break;
            }
            emitted.push(next_tok);
            if step + 1 < max_steps {
                logits = decoder::forward_step(&loaded.decoder, &mut st, &[next_tok], guarded)?;
                cont_hash.update(hash_f32_slice_le(&logits).as_bytes());
            }
        }

        let decoded_text = tk.decode(&emitted);
        let private_kv_bytes = loaded.decoder.n_layer()
            * loaded.decoder.n_text_ctx()
            * loaded.decoder.n_state()
            * 2
            * std::mem::size_of::<f32>();

        Ok(PrivateSpeechContinuationOutput {
            decoded_text,
            emitted_tokens: emitted,
            first_step_logits_sha256,
            private_continuation_sha256: hex_lower(&cont_hash.finalize()),
            private_kv_bytes,
            source_encoder_bytes_sha256: enc_sha,
        })
    })
}

// ── internal helpers ────────────────────────────────────────────────────────

fn validate_key_against_model_and_audio(
    key: &SpeechEncoderPrefixKey,
    model: &AdmittedModel,
    audio: &CanonicalAudio<'_>,
) -> FwResult<()> {
    key.validate()?;
    let expected_model = SpeechModelKey::from_admitted_model(model);
    if key.model != expected_model {
        return Err(FwError::InvalidRequest(
            "encoder_state: prefix key model does not match admitted model".to_owned(),
        ));
    }
    if audio.sample_rate_hz != 16_000
        || audio.preprocessing_revision != model.identity().preprocessing_revision
    {
        return Err(FwError::InvalidRequest(
            "encoder_state: audio sample rate or preprocessing_revision mismatches admitted model"
                .to_owned(),
        ));
    }
    Ok(())
}

fn encode_single_chunk(
    model: &AdmittedModel,
    audio: &CanonicalAudio<'_>,
    chunk_frame_offset: usize,
    chunk_n_frames: usize,
    worker_grant: usize,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<(Mat, EncoderExecution, String)> {
    model.run_admitted_compute(
        worker_grant.max(1),
        checkpoint,
        |loaded, workers, guarded| {
            let full_mel =
                mel::log_mel_with_checkpoint(audio.samples, &loaded.filters, workers, guarded)?;
            let mel_window = mel::chunk_frames(&full_mel, chunk_frame_offset, chunk_n_frames);
            let mel_sha = hash_f32_slice_le(&mel_window.data);
            let (enc_mat, exec) = encoder::forward_from_full_mel_window(
                &loaded.encoder,
                &full_mel,
                chunk_frame_offset,
                chunk_n_frames,
                workers,
                guarded,
            )?;
            Ok((enc_mat, exec, mel_sha))
        },
    )
}

fn argmax_greedy(logits: &[f32], eot: i32, sot: i32, forbid_eot: bool) -> i32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        let id = idx as i32;
        if forbid_eot && id == eot {
            continue;
        }
        // Keep special tokens other than EOT out of greedy text continuation.
        if id >= sot && id != eot {
            continue;
        }
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as i32
}

fn hash_f32_slice_le(data: &[f32]) -> String {
    let mut h = Sha256::new();
    h.update((data.len() as u64).to_le_bytes());
    for &v in data {
        h.update(v.to_bits().to_le_bytes());
    }
    hex_lower(&h.finalize())
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex_lower(&Sha256::digest(bytes))
}

fn update_len_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Lower-case hex, as `sha256sum` prints a digest.
#[must_use]
pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}
