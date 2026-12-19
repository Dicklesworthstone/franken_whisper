//! Real native insanely-fast engine (bd-s8w8).
//!
//! This module is the in-process, pure-Rust insanely-fast-whisper engine. Like
//! [`whisper_cpp_native`](super::whisper_cpp_native) it runs **genuine** ASR
//! inference through [`crate::native_engine`] (real ggml weights, real log-mel
//! frontend, real encoder/decoder forward passes) — there are **no canned
//! phrases, no mock segmentation, and no subprocess execution**. The former
//! "pilot" that fabricated deterministic phrases from audio-energy regions is
//! gone.
//!
//! ## The insanely-fast identity: throughput via parallel *contiguous ranges*
//!
//! [`whisper_cpp_native`](super::whisper_cpp_native) calls
//! [`decode::transcribe_samples`] once over the whole clip; that function
//! windows the audio into 30 s chunks and decodes them **sequentially**,
//! carrying whisper's seek-continuation and a rolling text prompt across window
//! boundaries.
//!
//! This engine trades a *minimum* of that continuity for **throughput**: it
//! partitions the audio into a small number of **contiguous, equally long
//! ranges** (one per worker) and decodes the ranges **in parallel** across a
//! worker pool. Each worker runs the **real sequential**
//! [`decode::transcribe_samples`] over its whole contiguous span — so whisper's
//! seek-continuation, rolling text prompt, and timestamp-seek behavior are
//! preserved *within* a range. The per-range transcripts are then merged in
//! range order, offsetting each range's timestamps by its base start time.
//! Multilingual auto-detection chooses one source language from the selected
//! recording before workers start, so the translation/transcription prompts
//! in all ranges agree with the reported source language.
//!
//! Compared to the old design (hard per-window round-robin, one seam *per
//! window*, no rolling prompt at all), contiguous ranges cut the discontinuities
//! from one-per-30 s-window down to **one per worker boundary** (`n_workers - 1`
//! seams total) and restore the rolling prompt everywhere except at those few
//! seams. This is exactly how production chunked-batched ASR (real
//! `insanely-fast-whisper`) trades a handful of chunk seams for parallelism.
//!
//! ### Honest tradeoff
//!
//! The `n_workers - 1` range boundaries are hard cuts: at each seam the next
//! range starts a fresh decode with no carried prompt. Every cut moves to the
//! quietest moment nearby, because a cut inside a word leaves neither range the
//! whole word (bd-mqe2); in speech without a pause a word may still be clipped
//! or duplicated. With `n_workers` ranges that is `n_workers - 1` such seams for
//! the whole clip (versus `n_windows - 1` in the old per-window design —
//! typically ~30× fewer). When *zero* discontinuity matters more than
//! throughput, use the sequential
//! [`whisper_cpp_native`](super::whisper_cpp_native) engine.
//!
//! ### Determinism & the worker-count contract
//!
//! Output is **deterministic for a fixed worker count** (greedy / temperature-0,
//! shared read-only weights, ranges merged in deterministic range order). It now
//! **varies with the worker count by design** — more workers means more (and
//! differently-placed) range seams — exactly like every chunked ASR batcher.
//!
//! Two important properties the gated tests pin down:
//!
//! - **1 worker == sequential, byte-exact.** With one worker there is exactly
//!   one range spanning the whole clip, so [`run`] degenerates to a single
//!   [`decode::transcribe_samples`] call — identical to the
//!   [`whisper_cpp_native`](super::whisper_cpp_native) path.
//! - **N workers: deterministic for fixed N, and word-bounded vs sequential.**
//!   Re-running with the same N yields byte-identical output; the word-diff
//!   versus the 1-worker (sequential) reference stays small because seams are
//!   rare and each range is a real sequential decode.
//!
//! ## Model resolution, silence pre-gate, availability, word timestamps
//!
//! These policies are identical to
//! [`whisper_cpp_native`](super::whisper_cpp_native): the model is resolved from
//! `request.model` then `$FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL`; a cheap energy
//! pre-gate returns an empty result for pure silence without loading any
//! weights; availability is the same honest default-or-scan model-file check;
//! and word-level timestamps reuse that module's real attention-DTW projection
//! with an explicit interpolation fallback when alignment is unavailable.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};

use crate::audio::NativeTranscriptionInput;
use crate::error::{FwError, FwResult};
use crate::model::{BackendKind, TranscribeRequest, TranscriptionResult, TranscriptionSegment};
use crate::native_engine::dtw::WordTiming;
use crate::native_engine::mel::{N_SAMPLES_30S, SAMPLE_RATE};
use crate::native_engine::{self, NativeWhisperModel, decode};

use super::native_audio::analyze_wav_with_token;
use super::whisper_cpp_native::{
    NativeStreamProjector, WordTimestampMode, encoder_provenance_fields, project_native_segments,
    request_needs_dtw, request_word_timestamp_mode,
};

/// Stable schema tag for the honest native raw-output metadata (shared with the
/// whisper.cpp native engine so the evidence ledger has one schema).
const SCHEMA_VERSION: &str = "native-v2";

/// Default `batch_size` (max concurrent ranges) when the request does not set
/// one — matches the historical insanely-fast default.
const DEFAULT_BATCH_SIZE: usize = 24;

/// How far a cut between two ranges may move to land in a pause.
const CUT_REACH: usize = 2 * SAMPLE_RATE;

/// Minimum intra-op threads a worker must be able to keep for window-range
/// parallelism to be worth enabling.
///
/// The sequential path ([`decode::transcribe_samples`]) already saturates the
/// machine with **intra-op** (rayon) parallelism on every encoder GEMM /
/// decoder GEMV. Layering `n_workers × threads_per_worker` on top of that only
/// helps when each worker still gets enough intra-op threads to run its GEMMs
/// efficiently — otherwise the workers just oversubscribe the cores and thrash
/// (the measured `×1.09–1.43` *slowdown* at `7 workers × 2 threads` on a 14-core
/// host; see `tests/artifacts/perf/.../HOTSPOTS.md`). A worker needs at least
/// this many intra-op threads or we do not spawn it.
///
/// # Why `5` (fewer workers × fuller threads)
///
/// The round-3 pass-3 measurements on a 14-core host (`fw_scale_600.wav`, both
/// models, seq vs IF) show a clean throughput/accuracy tradeoff *per worker*
/// (each extra worker adds one cold-started range seam):
///
/// | workers | tpw | wall ratio (IF/seq) | tiny LCS-diff vs seq |
/// |--------:|----:|--------------------:|---------------------:|
/// | 1       | 14  | 0.96 (byte-exact)   | 0.0 %                |
/// | 2       | 7   | 0.93                | 22 %                 |
/// | 3       | 4   | 0.87                | 41 %                 |
///
/// The marginal wall gain from the 3rd worker (0.93 → 0.87) is small, while its
/// extra seam roughly **doubles** the tiny-model word-diff (a cold range start
/// can drift / loop through its whole span). `5` makes the default `14 / 5 = 2`
/// workers on this host — the sweet spot: still **faster** than sequential
/// (~0.93×) with far less seam drift — and "fewer workers × fuller threads"
/// generally (8 cores ⇒ 1 worker = sequential; 32 cores ⇒ 6 workers). The
/// product `n_workers × threads_per_worker` never exceeds `total_threads`, so
/// there is no oversubscription. Callers that want maximum throughput can raise
/// `batch_size` to lift the worker ceiling; callers that want byte-exact output
/// use the sequential [`whisper_cpp_native`](super::whisper_cpp_native) engine
/// (or `batch_size = 1` here).
const MIN_THREADS_PER_WORKER: usize = 5;

/// The effective [`MIN_THREADS_PER_WORKER`], with a **measurement-only** override
/// via `$FRANKEN_WHISPER_IF_MIN_THREADS` (a positive integer). Production always
/// uses the compiled-in default; the env var exists solely so the perf-loop knob
/// sweep can probe alternate budgets (4 / 5 / 7) without recompiling. An unset,
/// empty, zero, or unparsable value falls back to the const, so the policy is
/// data-derived and the default is unchanged.
fn min_threads_per_worker() -> usize {
    std::env::var("FRANKEN_WHISPER_IF_MIN_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(MIN_THREADS_PER_WORKER)
}

/// Honestly report whether the native insanely-fast engine can run.
///
/// Shares [`whisper_cpp_native::is_available`](super::whisper_cpp_native::is_available)'s
/// exact policy: both engines run the **same** [`crate::native_engine`] over the
/// **same** ggml model files, so they must agree on availability. Reports `true`
/// only when a usable model header exists (the configured default resolves, or
/// any `ggml-*.bin` with a valid header sits in a search dir). Never panics or
/// performs network access.
#[must_use]
pub fn is_available() -> bool {
    super::whisper_cpp_native::is_available()
}

fn effective_model_spec(request: &TranscribeRequest) -> String {
    super::NativeAsrModel::for_request(BackendKind::InsanelyFast, request)
        .spec()
        .to_owned()
}

/// The number of 30 s windows `n_samples` spans (`ceil(len / N_SAMPLES_30S)`),
/// used only to size the worker pool and partition the clip into contiguous
/// ranges. A clip shorter than one window counts as one window; empty input is
/// zero.
fn n_windows(n_samples: usize) -> usize {
    n_samples.div_ceil(N_SAMPLES_30S)
}

/// Where sample `index` lies in the selected audio, in seconds.
fn sample_sec(index: usize) -> f64 {
    index as f64 / SAMPLE_RATE as f64
}

/// Worker-pool sizing: pure, tested. Returns `(n_workers, threads_per_worker)`.
///
/// # Policy (round-3 pass-3, measurement-derived)
///
/// The old policy (`workers = min(windows, batch, total_threads/2)`, then
/// `threads = total_threads / workers`) handed out e.g. `7 workers × 2 threads`
/// on a 14-core host. Because the sequential decode already saturates the cores
/// with **intra-op** (rayon) parallelism, that *oversubscribed* the machine and
/// the parallel path ran `×1.09–1.43` **slower** than sequential (measured;
/// `tests/artifacts/perf/.../HOTSPOTS.md`). The fix is to add workers **only
/// when there is genuine headroom** — i.e. only when each worker can still hold
/// at least [`MIN_THREADS_PER_WORKER`] intra-op threads:
///
/// - `n_workers = min(n_windows, batch_size, total_threads / MIN_THREADS_PER_WORKER)`,
///   floored at 1. With `MIN_THREADS_PER_WORKER = 4` this is ≤ 3 workers on a
///   14-core box (`14/4 = 3`) and **falls back to a single worker** whenever
///   `total_threads < 2 * MIN_THREADS_PER_WORKER` (≤ 7 threads) — at which point
///   intra-op parallelism alone already fills the machine and the run
///   degenerates to the byte-exact sequential path.
/// - `threads_per_worker = max(1, total_threads / n_workers)` — the intra-op
///   budget split evenly. By construction `n_workers × threads_per_worker
///   ≤ total_threads`, so workers **never oversubscribe** the cores.
///
/// `batch_size` still caps concurrency (a request can force `1` to serialize, or
/// a larger value, but the `total_threads / MIN_THREADS_PER_WORKER` ceiling is
/// the real governor). Every branch is guarded so a zero or absurd input never
/// yields a zero worker or zero thread count (which would deadlock or
/// divide-by-zero).
pub(crate) fn plan_workers(
    n_windows: usize,
    batch_size: Option<usize>,
    total_threads: usize,
) -> (usize, usize) {
    let batch = batch_size.unwrap_or(DEFAULT_BATCH_SIZE).max(1);
    let total_threads = total_threads.max(1);
    // Headroom ceiling: only as many workers as can each keep
    // `MIN_THREADS_PER_WORKER` intra-op threads. This is the lever that prevents
    // oversubscription on top of the already-saturating intra-op parallelism.
    let headroom = (total_threads / min_threads_per_worker()).max(1);
    let n_workers = n_windows.max(1).min(batch).min(headroom).max(1);
    let threads_per_worker = (total_threads / n_workers).max(1);
    (n_workers, threads_per_worker)
}

/// Split the audio into at most `n_workers` **contiguous** spans of samples that
/// cover all of it. The spans are equally long, except that every cut moves to
/// the quietest moment within [`CUT_REACH`] (bd-mqe2). Fewer spans than workers
/// come back when more would not lower the windows each worker decodes.
///
/// Contiguity is the accuracy linchpin: each range is a single contiguous audio
/// span that one worker decodes with the **real sequential**
/// [`decode::transcribe_samples`], so seek-continuation and the rolling prompt
/// are preserved within the range. Seams occur only **between** ranges
/// (`returned_len - 1` of them).
fn plan_ranges(
    input: &RangeInput<'_>,
    n_workers: usize,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<Vec<Range<usize>>> {
    let n_samples = input.n_samples();
    let windows = n_windows(n_samples);
    if windows == 0 {
        return Ok(Vec::new());
    }
    let count = windows.div_ceil(windows.div_ceil(n_workers.max(1)));
    let mut cuts = vec![0];
    for index in 1..count {
        // Whole centiseconds, like every decoder time. At least 15 s lie on
        // either side of a cut, so its reach stays inside the audio.
        let even = n_samples / count * index;
        let even = even - even % (SAMPLE_RATE / 100);
        let from = even - CUT_REACH;
        let nearby = input.read(from..even + CUT_REACH, checkpoint)?;
        let cut = crate::audio::quietest_moment(&nearby).map_or(even, |pause| from + pause);
        cuts.push(cut);
    }
    cuts.push(n_samples);
    Ok(cuts.windows(2).map(|pair| pair[0]..pair[1]).collect())
}

/// Resolve the total intra-op thread budget for a request (request override,
/// else the engine default), mirroring the whisper.cpp native engine. The
/// whole run computes on a pool of exactly this many workers; the parallel
/// ranges share it (bd-threads-flag-unbounded-f4pq).
fn total_threads_for(request: &TranscribeRequest) -> usize {
    super::request_compute_threads(request)
}

/// Build the per-worker [`decode::DecodeParams`] for a request, with the
/// caller-chosen `threads_per_worker` (the rest of the params are window-shape
/// independent).
fn decode_params(request: &TranscribeRequest, threads_per_worker: usize) -> decode::DecodeParams {
    let want_dtw = request_needs_dtw(request);
    let mut params = decode::DecodeParams {
        language: request.language.clone(),
        translate: request.translate,
        // Beam width (`--beam-size`) is a per-window decode param, so it applies
        // correctly within every range. These params are shared by every range,
        // so they carry the prompt only when it prefixes every window
        // (`--carry-initial-prompt`); otherwise it seeds only the clip's first
        // window (see [`first_range_params`]).
        initial_prompt: request
            .backend_params
            .prompt
            .clone()
            .filter(|prompt| !prompt.is_empty() && request.backend_params.carry_initial_prompt),
        carry_initial_prompt: request.backend_params.carry_initial_prompt,
        beam_size: request
            .backend_params
            .decoding
            .as_ref()
            .and_then(|d| d.beam_size)
            .map(|n| n as usize),
        // Suppress non-speech tokens (whisper `--suppress-nst`) for cleaner text.
        suppress_nst: request.backend_params.suppress_nst,
        // Max carried context (whisper `--max-context`); 0 disables prompt carry.
        max_context: request
            .backend_params
            .decoding
            .as_ref()
            .and_then(|d| d.max_context),
        // `--no-timestamps` hides the times afterwards (bd-ez5c).
        timestamps: true,
        n_threads: threads_per_worker,
        max_text_ctx: None,
        word_timestamps: want_dtw,
        model_hint: want_dtw.then(|| effective_model_spec(request)),
        ..decode::DecodeParams::default()
    };
    super::apply_native_decode_controls(&mut params, request);
    params
}

/// Params for the range that starts at window 0: the shared params plus the
/// user prompt (whisper `--prompt`). Like the sequential engine, the prompt
/// seeds only the clip's first window and then ages out of the carried
/// context; later ranges start from an empty context, as before.
fn first_range_params(
    params: &decode::DecodeParams,
    request: &TranscribeRequest,
) -> decode::DecodeParams {
    let mut first = params.clone();
    first.initial_prompt = request
        .backend_params
        .prompt
        .clone()
        .filter(|prompt| !prompt.is_empty());
    first
}

/// Freeze one acoustic language decision before workers can emit partials.
/// A single range can reuse its own first encoder pass for auto-detection.
fn pin_batch_language(
    params: &mut decode::DecodeParams,
    ranges: usize,
    multilingual: bool,
    probe: impl FnOnce() -> FwResult<Option<decode::LanguageProbe>>,
) -> FwResult<Option<native_engine::encoder::EncoderExecution>> {
    if ranges < 2 || !multilingual || params.language.as_deref().is_some_and(|s| s != "auto") {
        return Ok(None);
    }
    let Some(probe) = probe()? else {
        // Every range of a digitally silent recording already returns empty.
        return Ok(None);
    };
    params.language = Some(probe.detection.language);
    params.language_already_detected = true;
    Ok(probe.execution)
}

/// One contiguous range's decode result, tagged with the sample it starts at
/// for the ordered merge. Its times count from there.
struct RangeResult {
    start_sample: usize,
    output: decode::DecodeOutput,
}

/// A completed decoder window retained only while an earlier range is running.
/// Timestamps already include the range offset; the shared projector applies
/// the request's source offset afterward, just like the final merge.
struct RangeWindow {
    segments: Vec<TranscriptionSegment>,
    timings: Option<Vec<Vec<WordTiming>>>,
}

struct RangeStreamState {
    start_sample: usize,
    windows: VecDeque<RangeWindow>,
    finished: bool,
}

/// Serialize a source-ordered prefix without ever waiting for another worker.
/// The shared compute pool may execute later ranges first, including on a
/// single thread. Those workers enqueue their windows and continue decoding;
/// completion of the missing prefix drains any now-contiguous queued output.
/// A single projector retains subtitle groups and DTW fallback across seams.
struct OrderedRangeStream<'a> {
    ranges: Vec<RangeStreamState>,
    next_range: usize,
    projector: NativeStreamProjector<'a>,
    stop: Arc<AtomicBool>,
    failed: bool,
}

impl<'a> OrderedRangeStream<'a> {
    fn new(ranges: &[Range<usize>], projector: NativeStreamProjector<'a>) -> Self {
        Self {
            ranges: ranges
                .iter()
                .map(|range| RangeStreamState {
                    start_sample: range.start,
                    windows: VecDeque::new(),
                    finished: false,
                })
                .collect(),
            next_range: 0,
            projector,
            stop: Arc::new(AtomicBool::new(false)),
            failed: false,
        }
    }

    fn ensure_active(&self) -> FwResult<()> {
        if self.failed || self.stop.load(Ordering::Relaxed) {
            Err(FwError::Cancelled(
                "insanely-fast streaming attempt already failed".to_owned(),
            ))
        } else {
            Ok(())
        }
    }

    fn push_window(
        &mut self,
        range_index: usize,
        segments: &[TranscriptionSegment],
        timings: Option<&[Vec<WordTiming>]>,
    ) -> FwResult<()> {
        self.ensure_active()?;
        let result = (|| {
            if timings.is_some_and(|values| values.len() > segments.len()) {
                return Err(FwError::ContractViolation(
                    "insanely-fast streaming received extra DTW timing vectors".to_owned(),
                ));
            }
            let range = self.ranges.get_mut(range_index).ok_or_else(|| {
                FwError::ContractViolation(
                    "insanely-fast streaming received an unknown range".to_owned(),
                )
            })?;
            if range.finished {
                return Err(FwError::ContractViolation(
                    "insanely-fast streaming received a window after range completion".to_owned(),
                ));
            }
            let offset = sample_sec(range.start_sample);
            let mut window = RangeWindow {
                segments: segments.to_vec(),
                timings: timings.map(|values| values.to_vec()),
            };
            for segment in &mut window.segments {
                segment.start_sec = segment.start_sec.map(|start| start + offset);
                segment.end_sec = segment.end_sec.map(|end| end + offset);
            }
            if let Some(timings) = &mut window.timings {
                for word in timings.iter_mut().flatten() {
                    word.start_sec += offset;
                    word.end_sec += offset;
                }
            }
            if !window.segments.is_empty() {
                range.windows.push_back(window);
            }
            self.drain_ready()
        })();
        // Latch while the caller holds the coordinator mutex: a sibling must
        // never release queued text after this projection failed.
        self.failed |= result.is_err();
        result
    }

    fn finish_range(&mut self, range_index: usize) -> FwResult<()> {
        self.ensure_active()?;
        let result = (|| {
            let range = self.ranges.get_mut(range_index).ok_or_else(|| {
                FwError::ContractViolation(
                    "insanely-fast streaming completed an unknown range".to_owned(),
                )
            })?;
            if range.finished {
                return Err(FwError::ContractViolation(
                    "insanely-fast streaming completed a range twice".to_owned(),
                ));
            }
            range.finished = true;
            self.drain_ready()
        })();
        self.failed |= result.is_err();
        result
    }

    fn drain_ready(&mut self) -> FwResult<()> {
        while let Some(range) = self.ranges.get_mut(self.next_range) {
            while let Some(window) = range.windows.pop_front() {
                if self.stop.load(Ordering::Relaxed) {
                    return Err(FwError::Cancelled(
                        "insanely-fast streaming worker stopped".to_owned(),
                    ));
                }
                self.projector
                    .push_window(&window.segments, window.timings.as_deref())?;
            }
            if !range.finished {
                break;
            }
            self.next_range += 1;
        }
        self.ensure_active()
    }

    fn finish(self) -> FwResult<usize> {
        self.ensure_active()?;
        if self.next_range != self.ranges.len() {
            return Err(FwError::ContractViolation(
                "insanely-fast streaming ended before every range completed".to_owned(),
            ));
        }
        self.projector.finish()
    }
}

/// Run real native insanely-fast (parallel contiguous-range) inference over
/// `normalized_wav` (guaranteed 16 kHz mono PCM16 by the pipeline) and return a
/// [`TranscriptionResult`].
///
/// See the module docs for the contiguous-range strategy, the worker-count
/// determinism contract, and shared model-resolution / silence-pre-gate /
/// word-timestamp policies.
///
/// # Errors
///
/// - [`FwError::BackendUnavailable`] when no model can be resolved. (Diarization is
///   NOT gated here: the native path uses the orchestrator's local heuristic and needs
///   no HuggingFace token; the bridge-only token gate lives in `readiness_for`.)
/// - [`FwError::Io`] / [`FwError::InvalidRequest`] when the WAV cannot be read.
/// - [`FwError::Cancelled`] when the cancellation token's deadline expires
///   (propagated into every worker; the first error wins).
/// - Whatever model-load or decode errors the native engine surfaces.
pub fn run(
    request: &TranscribeRequest,
    normalized_wav: &Path,
    work_dir: &Path,
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
) -> FwResult<TranscriptionResult> {
    super::with_native_timeout(timeout, token, |token| {
        super::with_native_compute(request, total_threads_for(request), || {
            run_in_compute_pool(
                request,
                normalized_wav,
                work_dir,
                timeout,
                Some(token),
                None,
            )
        })
    })
}

/// Stream the completed source-ordered prefix while parallel ranges decode.
/// Later ranges never wait for an earlier worker: their completed windows are
/// buffered until the prefix reaches them. The callback runs serially on the
/// compute pool, with the same word projection and grouping as [`run`].
/// Already delivered segments remain provisional if any worker later fails.
///
/// # Errors
/// Propagates the same errors as [`run`], including cancellation during delivery.
pub fn run_streaming(
    request: &TranscribeRequest,
    normalized_wav: &Path,
    work_dir: &Path,
    timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
    on_segment: &(dyn Fn(TranscriptionSegment) + Sync),
) -> FwResult<TranscriptionResult> {
    super::with_native_timeout(timeout, token, |token| {
        let mut result = super::with_native_compute(request, total_threads_for(request), || {
            run_in_compute_pool(
                request,
                normalized_wav,
                work_dir,
                timeout,
                Some(token),
                Some(on_segment),
            )
        })?;
        // Silence and language-only paths do not construct a range coordinator.
        if result
            .raw_output
            .get("streaming_emitted_segments")
            .is_none()
        {
            result.raw_output["streaming_emitted_segments"] = json!(0);
        }
        Ok(result)
    })
}

fn run_in_compute_pool(
    request: &TranscribeRequest,
    normalized_wav: &Path,
    _work_dir: &Path,
    _timeout: Duration,
    token: Option<&crate::orchestrator::CancellationToken>,
    on_segment: Option<&(dyn Fn(TranscriptionSegment) + Sync)>,
) -> FwResult<TranscriptionResult> {
    // NOTE (bd-0522): the native path never contacts HuggingFace. Diarization is added
    // downstream by the orchestrator's local heuristic `Diarize` stage, so this function
    // must NOT gate on an HF token — doing so was a false requirement. The token gate now
    // lives in `backend::readiness_for`, fired only when the bridge will diarize.
    if let Some(tok) = token {
        tok.checkpoint()?;
    }

    // Select the model spec up front. Package authentication stays below the
    // silence pre-gate so silent clips avoid hashing multi-GB weights.
    let selection = super::NativeAsrModel::for_request(BackendKind::InsanelyFast, request);
    selection.validate_task(request)?;
    let spec = selection.spec().to_owned();

    // Requested audio window (`--offset-ms` / `--duration-ms`): the normalized
    // PCM is sliced before decode and timestamps are shifted back into the
    // source timebase, exactly as on whisper.cpp native.
    let audio_window = super::requested_audio_window(request);

    // Silence pre-gate: cheap energy analysis avoids a multi-GB model load on a
    // digital-silence clip (shared policy with whisper.cpp native). Quiet or
    // brief nonzero audio still reaches ASR. The analyzer scans the whole clip,
    // so a windowed request skips it.
    if audio_window.is_none() {
        let analysis = analyze_wav_with_token(normalized_wav, None, token)?;
        if let Some(analysis) = analysis.as_ref()
            && analysis.is_digital_silence()
        {
            return Ok(silence_result(request, &spec, analysis.duration_ms));
        }
    }

    if let Some(tok) = token {
        tok.checkpoint()?;
    }

    // Resolve + load the model (cached, reference-counted, read-only weights).
    let is_cancelled = || token.is_some_and(|token| token.checkpoint().is_err());
    let model_source = selection.resolve(&is_cancelled)
        .map_err(|error| match error {
            error @ FwError::Cancelled(_) => token
                .and_then(|token| token.checkpoint().err())
                .unwrap_or(error),
            error @ FwError::StageTimeout { .. } => error,
            other => FwError::BackendUnavailable(format!(
                "{other}; select a model with --model or FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL, or provision the default with `{}`", selection.install_hint()
            )),
        })?;
    let model_path = model_source.path().to_path_buf();
    let checkpoint = || token.map_or(Ok(()), crate::orchestrator::CancellationToken::checkpoint);
    let model = model_source.load_with_checkpoint(&checkpoint)?;

    let Some((mut audio, window_offset_ms)) =
        crate::audio::read_native_transcription_input_with_checkpoint(
            normalized_wav,
            audio_window,
            &checkpoint,
        )?
    else {
        let mut result = silence_result(request, &spec, 0);
        super::tag_audio_window(&mut result.raw_output, audio_window, true);
        return Ok(result);
    };

    if let Some(tok) = token {
        tok.checkpoint()?;
    }

    // `--detect-language-only`: report the language without decoding text.
    if request.backend_params.detect_language_only {
        let detection = match &mut audio {
            NativeTranscriptionInput::Samples(samples) => {
                model.detect_language(samples, &checkpoint)?
            }
            #[cfg(not(target_arch = "wasm32"))]
            NativeTranscriptionInput::Source(source) => {
                decode::detect_language_source(model.loaded(), source, &checkpoint)?
            }
        };
        return Ok(super::native_language_detection_result(
            BackendKind::InsanelyFast,
            "insanely-fast-native",
            &spec,
            &detection,
        ));
    }

    // Size the worker pool from the 30 s-window count, then partition the clip
    // into that many CONTIGUOUS ranges, cut in pauses (one per worker).
    let win_count = n_windows(audio.n_samples());
    let batch_size = request
        .backend_params
        .batch_size
        .and_then(|v| usize::try_from(v).ok());
    let total_threads = total_threads_for(request);
    let (n_workers, threads_per_worker) = plan_workers(win_count, batch_size, total_threads);
    let ranges = plan_ranges(&RangeInput::from(&audio), n_workers, &checkpoint)?;

    let mut params = decode_params(request, threads_per_worker);
    let detection_execution = pin_batch_language(
        &mut params,
        ranges.len(),
        model.loaded().tokenizer.is_multilingual(),
        || match &mut audio {
            NativeTranscriptionInput::Samples(samples) => {
                decode::probe_language_samples(model.loaded(), samples, &checkpoint)
            }
            #[cfg(not(target_arch = "wasm32"))]
            NativeTranscriptionInput::Source(source) => {
                decode::probe_language_source(model.loaded(), source, &checkpoint)
            }
        },
    )?;
    let first_params = first_range_params(&params, request);
    let stream = on_segment.map(|callback| {
        Mutex::new(OrderedRangeStream::new(
            &ranges,
            NativeStreamProjector::new(request, token, callback, window_offset_ms as f64 / 1000.0),
        ))
    });

    // Decode each contiguous range with the real sequential decode (parallel
    // across workers); merge in range order, offsetting timestamps by each
    // range's base start time.
    let range_results = decode_ranges_parallel(
        &model,
        RangeInput::from(&audio),
        &ranges,
        &params,
        &first_params,
        token,
        stream.as_ref(),
    )?;

    let mut merged = merge_ranges(&range_results)?;
    if let Some(execution) = detection_execution {
        let mut tally = native_engine::encoder::EncoderExecutionTally::default();
        tally.record(execution);
        tally.merge(&merged.encoder_executions);
        merged.encoder_executions = tally;
    }
    if window_offset_ms > 0 {
        shift_merged_output(&mut merged, window_offset_ms as f64 / 1000.0);
    }
    // Seams are the hard cuts BETWEEN ranges: one fewer than the number of
    // (non-empty) ranges actually decoded.
    let seams = ranges.len().saturating_sub(1);

    let word_mode = request_word_timestamp_mode(request);
    let projected = project_native_segments(
        request,
        &merged.segments,
        merged.word_timings.as_deref(),
        token,
    )?;
    let version_tag = model.version_tag_with_checkpoint(&checkpoint)?;

    let mut raw_output = raw_output_json(
        &spec,
        &model_path,
        version_tag,
        win_count,
        n_workers,
        threads_per_worker,
        &ranges,
        seams,
        &merged.windows,
        word_mode,
        request.backend_params.split_on_word,
        false,
    );
    if let Value::Object(map) = &mut raw_output {
        map.extend(super::native_decode_recovery_fields(
            &merged.dropped_windows,
            merged.prompt_reset_retries,
            merged.temperature_fallback_retries,
        ));
        map.extend(encoder_provenance_fields(
            native_engine::encoder_int8_effective_policy_decision(&model.loaded().hparams),
            &merged.encoder_executions,
        ));
    }
    projected.annotate_raw_output(&mut raw_output);
    let language = super::native_transcript_language(
        model.loaded().tokenizer.is_multilingual(),
        merged.language.as_deref(),
        !merged.windows.is_empty(),
        &projected.transcript,
        request.language.as_deref(),
        &mut raw_output,
    );
    super::annotate_native_tiny_diarize(request, &mut raw_output, &merged.speaker_turns_ms);
    super::tag_audio_window(&mut raw_output, audio_window, false);
    if let Some(stream) = stream {
        let emitted = stream
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .finish()?;
        if emitted != projected.segments.len() {
            return Err(FwError::ContractViolation(format!(
                "insanely-fast streaming emitted {emitted} segments but finalized {}",
                projected.segments.len()
            )));
        }
        raw_output["streaming_emitted_segments"] = json!(emitted);
    }

    Ok(TranscriptionResult {
        backend: BackendKind::InsanelyFast,
        transcript: projected.transcript,
        language,
        segments: projected.segments,
        acceleration: None,
        diarization: None,
        raw_output,
        artifact_paths: Vec::new(),
    })
}

/// One worker's contiguous audio span. Seekable ranges share only the opened
/// WAV descriptor; each range builds its own globally normalized frontend,
/// exactly as the resident slice path does at the existing worker seams.
enum RangeInput<'a> {
    Samples(&'a [f32]),
    #[cfg(not(target_arch = "wasm32"))]
    Source(crate::audio::NativePcmSource),
}

impl<'a> From<&'a NativeTranscriptionInput> for RangeInput<'a> {
    fn from(input: &'a NativeTranscriptionInput) -> Self {
        match input {
            NativeTranscriptionInput::Samples(samples) => Self::Samples(samples),
            #[cfg(not(target_arch = "wasm32"))]
            NativeTranscriptionInput::Source(source) => Self::Source(source.clone()),
        }
    }
}

impl<'a> RangeInput<'a> {
    fn n_samples(&self) -> usize {
        match self {
            Self::Samples(samples) => samples.len(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Source(source) => source.n_samples(),
        }
    }

    fn subrange(&self, range: Range<usize>) -> FwResult<Self> {
        match self {
            Self::Samples(samples) => Ok(Self::Samples(&samples[range])),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Source(source) => source.subrange(range.start, range.end).map(Self::Source),
        }
    }

    /// The samples of one short range, read from the file when they are not in
    /// memory already.
    fn read(
        &self,
        range: Range<usize>,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Cow<'a, [f32]>> {
        checkpoint()?;
        match self.subrange(range)? {
            Self::Samples(samples) => Ok(Cow::Borrowed(samples)),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Source(mut source) => {
                use crate::native_engine::mel::PcmSource as _;

                let mut samples = vec![0.0; source.n_samples()];
                source.read_samples(0, &mut samples, checkpoint)?;
                Ok(Cow::Owned(samples))
            }
        }
    }

    fn transcribe(
        &mut self,
        model: &NativeWhisperModel,
        params: &decode::DecodeParams,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
        on_window: Option<decode::WindowHook<'_>>,
    ) -> FwResult<decode::DecodeOutput> {
        match self {
            Self::Samples(samples) => decode::transcribe_samples_with_window_hook(
                model.loaded(),
                samples,
                params,
                checkpoint,
                on_window,
            ),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Source(source) => decode::transcribe_source_with_window_hook(
                model.loaded(),
                source,
                params,
                checkpoint,
                on_window,
            ),
        }
    }
}

/// Decode each contiguous `range` (one per worker) as one job on the run's
/// compute pool (`plat::scope`; no thread of its own — the ranges and their
/// nested kernels share the `--threads` pool), running the **real
/// sequential** [`NativeWhisperModel::transcribe`]
/// ([`decode::transcribe_samples`]) over the range's contiguous audio span on
/// the **shared** `Arc<NativeWhisperModel>` (weights are read-only). Returns the
/// per-range outputs in source order.
///
/// Because each worker runs the full sequential decode over a contiguous span,
/// seek-continuation and the rolling text prompt are preserved **within** every
/// range; the only discontinuities are the `ranges.len() - 1` seams between
/// ranges. With a single range (1 worker) this is byte-identical to the
/// sequential [`whisper_cpp_native`](super::whisper_cpp_native) path.
///
/// The first range decodes with `first_params` (which may carry
/// the user prompt); every other range decodes with `params`.
///
/// Cancellation + first-error: a shared [`AtomicBool`] short-circuits remaining
/// ranges the moment any range errors (or the token expires); the first error
/// observed is returned. For a **fixed** range partition the merged result is
/// deterministic regardless of which worker finished first.
fn decode_ranges_parallel(
    model: &NativeWhisperModel,
    input: RangeInput<'_>,
    ranges: &[Range<usize>],
    params: &decode::DecodeParams,
    first_params: &decode::DecodeParams,
    token: Option<&crate::orchestrator::CancellationToken>,
    stream: Option<&Mutex<OrderedRangeStream<'_>>>,
) -> FwResult<Vec<RangeResult>> {
    let local_stop = AtomicBool::new(false);
    let streaming_stop = stream.map(|stream| {
        Arc::clone(
            &stream
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .stop,
        )
    });
    let stop = streaming_stop.as_deref().unwrap_or(&local_stop);
    let first_error: Mutex<Option<FwError>> = Mutex::new(None);
    let results: Mutex<Vec<RangeResult>> = Mutex::new(Vec::with_capacity(ranges.len()));

    native_engine::plat::scope(|scope| {
        for (range_index, range) in ranges.iter().enumerate() {
            let first_error = &first_error;
            let results = &results;
            let start_sample = range.start;
            let mut span = match input.subrange(range.clone()) {
                Ok(span) => span,
                Err(error) => {
                    record_range_failure(error, first_error, stop);
                    break;
                }
            };
            if span.n_samples() == 0 {
                if let Some(stream) = stream {
                    let mut coordinator = stream
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !stop.load(Ordering::Relaxed) {
                        let result = coordinator.finish_range(range_index);
                        if let Err(error) = result {
                            record_range_failure(error, first_error, stop);
                        }
                    }
                }
                continue;
            }
            let params = if start_sample == 0 {
                first_params
            } else {
                params
            };
            scope.spawn(move || {
                // A worker's checkpoint: honor the orchestrator token AND the
                // shared stop flag so a sibling's error/cancellation halts every
                // worker promptly.
                let checkpoint = || -> FwResult<()> {
                    if stop.load(Ordering::Relaxed) {
                        return Err(FwError::Cancelled(
                            "insanely-fast worker stopped".to_owned(),
                        ));
                    }
                    token.map_or(Ok(()), crate::orchestrator::CancellationToken::checkpoint)
                };
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                // Measurement-only (PERF_SPANS): per-worker wall + span samples so
                // worker finish-time SKEW (range imbalance: even duration split,
                // uneven speech density) is observable. No behavior change.
                let worker_t0 = std::time::Instant::now();
                let window_hook =
                    |segments: &[TranscriptionSegment], timings: Option<&[Vec<WordTiming>]>| {
                        let mut coordinator = stream
                            .expect("window hook requires a stream")
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let result = checkpoint()
                            .and_then(|()| coordinator.push_window(range_index, segments, timings));
                        preserve_stream_failure(result, first_error, stop)
                    };
                let output = span
                    .transcribe(
                        model,
                        params,
                        &checkpoint,
                        stream.map(|_| &window_hook as decode::WindowHook<'_>),
                    )
                    .and_then(|output| {
                        if let Some(stream) = stream {
                            let mut coordinator = stream
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            let result =
                                checkpoint().and_then(|()| coordinator.finish_range(range_index));
                            preserve_stream_failure(result, first_error, stop)?;
                        }
                        Ok(output)
                    });
                match output {
                    Ok(output) => {
                        crate::native_engine::perf_span(
                            "if_worker",
                            worker_t0.elapsed().as_secs_f64() * 1e3,
                            &format!(
                                "\"start_sample\":{start_sample},\"samples\":{}",
                                span.n_samples()
                            ),
                        );
                        results
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(RangeResult {
                                start_sample,
                                output,
                            });
                    }
                    Err(err) => {
                        record_range_failure(err, first_error, stop);
                    }
                }
            });
        }
    });

    if let Some(err) = first_error.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }

    let mut results = results.into_inner().unwrap_or_else(|e| e.into_inner());
    results.sort_by_key(|r| r.start_sample);
    Ok(results)
}

fn record_range_failure(error: FwError, first_error: &Mutex<Option<FwError>>, stop: &AtomicBool) {
    let mut slot = first_error
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if slot.is_none() {
        *slot = Some(error);
    }
    stop.store(true, Ordering::Relaxed);
}

/// Called while the coordinator mutex is held. Preserve the actual projection
/// error before a sibling can observe the stop flag and report cancellation;
/// the internal cancellation only unwinds the current decoder to its worker.
fn preserve_stream_failure(
    result: FwResult<()>,
    first_error: &Mutex<Option<FwError>>,
    stop: &AtomicBool,
) -> FwResult<()> {
    if let Err(error) = result {
        record_range_failure(error, first_error, stop);
        return Err(FwError::Cancelled(
            "insanely-fast streaming worker stopped".to_owned(),
        ));
    }
    Ok(())
}

/// The deterministic merge of per-range outputs into a whole-clip result.
#[derive(Debug)]
struct MergedOutput {
    segments: Vec<TranscriptionSegment>,
    word_timings: Option<Vec<Vec<WordTiming>>>,
    windows: Vec<decode::WindowStats>,
    dropped_windows: Vec<decode::DroppedWindow>,
    speaker_turns_ms: Vec<u64>,
    prompt_reset_retries: usize,
    temperature_fallback_retries: usize,
    language: Option<String>,
    /// Every range's encoder forwards: this run's, and no other run's.
    encoder_executions: native_engine::encoder::EncoderExecutionTally,
}

/// Merge per-range decode outputs in range order. Each range decodes its
/// contiguous span with timestamps *relative to the range start*, so every
/// segment/window-stat is offset by the range's start to map it back into
/// whole-clip time. All reported source languages must agree.
///
/// Seam semantics: ranges are simply concatenated in source order. Each
/// range's internal segments already carry whisper's seek-continuation; the
/// `ranges.len() - 1` boundaries between ranges are plain concatenation points
/// (no de-duplication is attempted — a word straddling a seam may appear in both
/// adjacent ranges, the documented chunked-batcher behavior).
///
/// This is the determinism linchpin: because ranges are merged strictly by their
/// start, the merged result does not depend on which worker decoded which
/// range or in what order they finished — for a fixed range partition.
fn merge_ranges(results: &[RangeResult]) -> FwResult<MergedOutput> {
    let mut segments = Vec::new();
    let mut word_timings = results
        .iter()
        .any(|result| result.output.word_timings.is_some())
        .then(Vec::new);
    let mut windows = Vec::new();
    let mut dropped_windows = Vec::new();
    let mut speaker_turns_ms = Vec::new();
    let mut prompt_reset_retries = 0;
    let mut temperature_fallback_retries = 0;
    let mut language = None;
    let mut encoder_executions = native_engine::encoder::EncoderExecutionTally::default();

    for result in results {
        if let Some(timings) = &result.output.word_timings
            && timings.len() > result.output.segments.len()
        {
            return Err(FwError::InvalidRequest(format!(
                "dtw projection normalization [FW-DTW-PROJECTION-EXTRA-SEGMENTS]: range starting at {:.2} s has {} timing vectors for {} engine segments",
                sample_sec(result.start_sample),
                timings.len(),
                result.output.segments.len()
            )));
        }
        let offset = sample_sec(result.start_sample);
        if let Some(range_language) = &result.output.language {
            if language
                .as_ref()
                .is_some_and(|first| first != range_language)
            {
                return Err(FwError::ContractViolation(format!(
                    "insanely-fast range starting at {offset:.2} s reported conflicting source language {range_language:?}"
                )));
            }
            language.get_or_insert_with(|| range_language.clone());
        }
        encoder_executions.merge(&result.output.work.encoder_executions);
        prompt_reset_retries += result.output.work.prompt_reset_retries;
        temperature_fallback_retries += result.output.work.temperature_fallback_retries;
        for (index, seg) in result.output.segments.iter().enumerate() {
            segments.push(TranscriptionSegment {
                start_sec: seg.start_sec.map(|s| s + offset),
                end_sec: seg.end_sec.map(|s| s + offset),
                text: seg.text.clone(),
                speaker: seg.speaker.clone(),
                confidence: seg.confidence,
            });
            if let Some(merged_timings) = &mut word_timings {
                // Keep a slot even when a range or segment has no alignment.
                // Otherwise the next range's words would attach to the wrong
                // source segment and could silently replace its text.
                let words = result
                    .output
                    .word_timings
                    .as_ref()
                    .and_then(|timings| timings.get(index))
                    .map(|words| {
                        words
                            .iter()
                            .map(|word| WordTiming {
                                text: word.text.clone(),
                                start_sec: word.start_sec + offset,
                                end_sec: word.end_sec + offset,
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                merged_timings.push(words);
            }
        }
        for win in &result.output.windows {
            windows.push(decode::WindowStats {
                avg_logprob: win.avg_logprob,
                no_speech_prob: win.no_speech_prob,
                tokens: win.tokens,
                window_offset_sec: win.window_offset_sec + offset,
                token_attn: win.token_attn.clone(),
            });
        }
        dropped_windows.extend(result.output.dropped_windows.iter().map(|window| {
            decode::DroppedWindow {
                start_sec: window.start_sec + offset,
                end_sec: window.end_sec + offset,
                ..window.clone()
            }
        }));
        let offset_ms = result.start_sample as u64 * 1_000 / SAMPLE_RATE as u64;
        speaker_turns_ms.extend(
            result
                .output
                .speaker_turns_ms
                .iter()
                .map(|boundary| boundary.saturating_add(offset_ms)),
        );
    }

    Ok(MergedOutput {
        segments,
        word_timings,
        windows,
        dropped_windows,
        speaker_turns_ms,
        prompt_reset_retries,
        temperature_fallback_retries,
        language,
        encoder_executions,
    })
}

/// Shift a merged whole-window result into the source timebase of a windowed
/// (`--offset-ms`) run.
fn shift_merged_output(merged: &mut MergedOutput, offset_sec: f64) {
    for segment in &mut merged.segments {
        if let Some(start) = segment.start_sec.as_mut() {
            *start += offset_sec;
        }
        if let Some(end) = segment.end_sec.as_mut() {
            *end += offset_sec;
        }
    }
    for window in &mut merged.windows {
        window.window_offset_sec += offset_sec;
    }
    if let Some(timings) = &mut merged.word_timings {
        for word in timings.iter_mut().flatten() {
            word.start_sec += offset_sec;
            word.end_sec += offset_sec;
        }
    }
    for dropped in &mut merged.dropped_windows {
        dropped.start_sec += offset_sec;
        dropped.end_sec += offset_sec;
    }
    let offset_ms = (offset_sec * 1000.0).round() as u64;
    for boundary in &mut merged.speaker_turns_ms {
        *boundary = boundary.saturating_add(offset_ms);
    }
}

/// The honest raw-output metadata JSON for a real-inference parallel
/// contiguous-range run.
///
/// The `native-v2` fields (`parallel_windows`, `workers`, `threads_per_worker`,
/// `windows`, …) plus `ranges` (the contiguous partition, in seconds of the
/// selected audio) and `seams` (the cuts between ranges, `ranges.len() - 1`).
#[allow(clippy::too_many_arguments)]
fn raw_output_json(
    spec: &str,
    model_path: &Path,
    version_tag: String,
    parallel_windows: usize,
    workers: usize,
    threads_per_worker: usize,
    ranges: &[Range<usize>],
    seams: usize,
    windows: &[decode::WindowStats],
    word_mode: WordTimestampMode,
    split_on_word: bool,
    silence: bool,
) -> Value {
    let word_timestamps = if word_mode != WordTimestampMode::None || split_on_word {
        "interpolated"
    } else {
        "none"
    };
    let windows_json: Vec<Value> = windows
        .iter()
        .map(|w| {
            json!({
                "window_offset_sec": w.window_offset_sec,
                "tokens": w.tokens,
                "avg_logprob": w.avg_logprob,
                "no_speech_prob": w.no_speech_prob,
            })
        })
        .collect();
    let ranges_json: Vec<Value> = ranges
        .iter()
        .map(|range| {
            json!({
                "start_sec": sample_sec(range.start),
                "end_sec": sample_sec(range.end),
            })
        })
        .collect();
    json!({
        "engine": "insanely-fast-native",
        "schema_version": SCHEMA_VERSION,
        "in_process": true,
        "implementation": "real-inference",
        "silence": silence,
        "parallel_windows": parallel_windows,
        "workers": workers,
        "threads_per_worker": threads_per_worker,
        "ranges": ranges_json,
        "seams": seams,
        "model": spec,
        "model_path": model_path.display().to_string(),
        "model_version_tag": version_tag,
        "windows": windows_json,
        "word_timestamps": word_timestamps,
    })
}

/// Build the empty-but-valid result for a pure-silence clip, taken **without
/// loading the model** (the energy pre-gate already proved there is nothing to
/// transcribe).
fn silence_result(
    request: &TranscribeRequest,
    spec: &str,
    duration_ms: u64,
) -> TranscriptionResult {
    let mut result = TranscriptionResult {
        backend: BackendKind::InsanelyFast,
        transcript: String::new(),
        language: request
            .language
            .clone()
            .filter(|language| language != "auto"),
        segments: Vec::new(),
        acceleration: None,
        diarization: None,
        raw_output: json!({
            "engine": "insanely-fast-native",
            "schema_version": SCHEMA_VERSION,
            "in_process": true,
            "implementation": "real-inference",
            "silence": true,
            "parallel_windows": 0,
            "workers": 0,
            "threads_per_worker": 0,
            "ranges": [],
            "seams": 0,
            "model": spec,
            "model_loaded": false,
            "duration_ms": duration_ms,
            "windows": [],
            "word_timestamps": "none",
        }),
        artifact_paths: Vec::new(),
    };
    super::annotate_native_tiny_diarize(request, &mut result.raw_output, &[]);
    result
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use crate::backend::Engine;
    use crate::model::{
        BackendKind, BackendParams, InputSource, TranscribeRequest, TranscriptionSegment,
    };
    use crate::orchestrator::CancellationToken;

    use super::*;

    fn request() -> TranscribeRequest {
        TranscribeRequest {
            input: InputSource::File {
                path: PathBuf::from("input.wav"),
            },
            backend: BackendKind::InsanelyFast,
            model: Some("tiny.en".to_owned()),
            language: Some("en".to_owned()),
            translate: false,
            diarize: false,
            persist: false,
            db_path: PathBuf::from("state.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        }
    }

    #[test]
    fn tiny_diarize_is_explicit_for_native_ranges() {
        let mut req = request();
        assert!(!decode_params(&req, 2).tiny_diarize);
        assert!(
            silence_result(&req, "small.en-tdrz", 5_000)
                .raw_output
                .get("tiny_diarize")
                .is_none()
        );
        req.backend_params.tiny_diarize = true;
        assert!(decode_params(&req, 2).tiny_diarize);
        assert!(first_range_params(&decode_params(&req, 2), &req).tiny_diarize);
        assert_eq!(
            silence_result(&req, "small.en-tdrz", 5_000).raw_output["tiny_diarize"]["boundaries_ms"],
            json!([])
        );
    }

    #[test]
    fn decode_params_preserve_cpu_only_permission_in_every_range() {
        let mut req = request();
        assert!(!decode_params(&req, 2).no_gpu);
        req.backend_params.no_gpu = true;
        let params = decode_params(&req, 2);
        assert!(params.no_gpu);
        assert!(first_range_params(&params, &req).no_gpu);
    }

    #[test]
    fn decode_params_seed_the_prompt_into_the_first_range_only() {
        use crate::model::DecodingParams;
        let mut req = request();
        assert_eq!(decode_params(&req, 4).beam_size, None);
        // Beam width reaches the engine (a per-window param, correct per range).
        req.backend_params.decoding = Some(DecodingParams {
            beam_size: Some(3),
            ..DecodingParams::default()
        });
        assert_eq!(decode_params(&req, 4).beam_size, Some(3));
        // The prompt seeds only the clip's first window: the shared params
        // never carry it, the window-0 range's params do.
        req.backend_params.prompt = Some("domain terms".to_owned());
        let shared = decode_params(&req, 4);
        assert_eq!(shared.initial_prompt, None);
        let first = first_range_params(&shared, &req);
        let mut expected = shared.clone();
        expected.initial_prompt = Some("domain terms".to_owned());
        assert_eq!(
            first, expected,
            "only the prompt differs from the shared params"
        );
        // An empty prompt is no prompt.
        req.backend_params.prompt = Some(String::new());
        assert_eq!(first_range_params(&shared, &req), shared);

        // A carried prompt prefixes every window of every range.
        req.backend_params.prompt = Some("domain terms".to_owned());
        req.backend_params.carry_initial_prompt = true;
        let carried = decode_params(&req, 4);
        assert!(carried.carry_initial_prompt);
        assert_eq!(carried.initial_prompt.as_deref(), Some("domain terms"));
        assert_eq!(first_range_params(&carried, &req), carried);
    }

    #[test]
    fn decode_params_request_alignment_for_words_and_native_speaker_projection() {
        let mut req = request();
        assert!(!decode_params(&req, 2).word_timestamps);
        req.backend_params.timestamp_level = Some(crate::model::TimestampLevel::Word);
        let params = decode_params(&req, 2);
        assert!(params.word_timestamps);
        assert_eq!(params.model_hint.as_deref(), Some("tiny.en"));
        assert_eq!(params.n_threads, 2);

        req.backend_params.timestamp_level = None;
        req.diarize = true;
        assert!(decode_params(&req, 2).word_timestamps);
        req.backend_params.no_timestamps = true;
        let params = decode_params(&req, 2);
        assert!(params.timestamps, "hidden times still steer the decoder");
        assert!(!params.word_timestamps);
        assert!(params.model_hint.is_none());
    }

    fn write_pcm16_mono_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
        let data_len = (samples.len() * 2) as u32;
        let mut bytes = Vec::with_capacity(44 + data_len as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36u32 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("write wav");
    }

    // ── Engine-trait shape ────────────────────────────────────────────────

    #[test]
    fn native_engine_name_follows_naming_convention() {
        let engine = super::super::InsanelyFastNativeEngine;
        assert_eq!(engine.name(), "insanely-fast-native");
    }

    #[test]
    fn native_engine_kind_matches_bridge_adapter() {
        let native = super::super::InsanelyFastNativeEngine;
        let bridge = super::super::InsanelyFastEngine;
        assert_eq!(native.kind(), bridge.kind());
        assert_eq!(native.kind(), BackendKind::InsanelyFast);
    }

    #[test]
    fn native_engine_name_distinct_from_bridge() {
        let native = super::super::InsanelyFastNativeEngine;
        let bridge = super::super::InsanelyFastEngine;
        assert_ne!(native.name(), bridge.name());
        assert!(native.name().contains("native"));
    }

    #[test]
    fn availability_agrees_with_whisper_cpp_native() {
        // Both engines run the same native engine over the same model files, so
        // their availability must be identical.
        assert_eq!(
            is_available(),
            super::super::whisper_cpp_native::is_available()
        );
    }

    // ── plan_workers pure-function matrix ─────────────────────────────────

    #[test]
    fn plan_workers_typical_split() {
        // 16 threads, plenty of windows, default batch: headroom = 16/5 = 3,
        // workers = min(10, 24, 3) = 3; threads_per_worker = 16 / 3 = 5. The
        // round-3 policy keeps each worker at >= MIN_THREADS_PER_WORKER so the
        // product (3*5=15) never oversubscribes the 16 threads.
        let (w, t) = plan_workers(10, None, 16);
        assert_eq!(w, 3);
        assert_eq!(t, 5);
        assert!(w * t <= 16, "must not oversubscribe");
    }

    #[test]
    fn plan_workers_one_window() {
        // A single window => exactly one worker gets the whole thread budget.
        let (w, t) = plan_workers(1, None, 16);
        assert_eq!(w, 1);
        assert_eq!(t, 16);
    }

    #[test]
    fn plan_workers_small_thread_budget_falls_back_to_one_worker() {
        // < 2 * MIN_THREADS_PER_WORKER (i.e. < 10) threads: headroom = total/5
        // floored at 1 => a single worker (intra-op parallelism alone already
        // fills the machine; degenerates to the byte-exact sequential path).
        for total in 1..=9 {
            let (w, t) = plan_workers(50, None, total);
            assert_eq!(w, 1, "total_threads={total} must yield 1 worker");
            assert_eq!(t, total.max(1));
        }
    }

    #[test]
    fn plan_workers_no_oversubscription_invariant() {
        // For any plausible (windows, threads) the product workers*threads never
        // exceeds the thread budget — the core round-3 oversubscription fix.
        for total in 1..=64 {
            for windows in [1usize, 2, 4, 8, 16, 64, 240] {
                let (w, t) = plan_workers(windows, None, total);
                assert!(
                    w * t <= total.max(1),
                    "windows={windows} total={total} => {w}*{t} > {total}"
                );
                assert!(w >= 1 && t >= 1);
            }
        }
    }

    #[test]
    fn plan_workers_batch_size_one_serializes() {
        // batch_size = 1 caps concurrency to one worker regardless of windows.
        let (w, t) = plan_workers(20, Some(1), 32);
        assert_eq!(w, 1);
        assert_eq!(t, 32);
    }

    #[test]
    fn plan_workers_zero_threads_guarded() {
        // Zero threads must never yield a zero worker or zero thread count.
        let (w, t) = plan_workers(8, None, 0);
        assert!(w >= 1, "workers floored at 1, got {w}");
        assert!(t >= 1, "threads_per_worker floored at 1, got {t}");
    }

    #[test]
    fn plan_workers_zero_windows_guarded() {
        // Defensive: zero windows still floors workers at 1 (run() never calls
        // with zero, but the pure fn must not divide by zero).
        let (w, t) = plan_workers(0, None, 8);
        assert!(w >= 1);
        assert!(t >= 1);
    }

    #[test]
    fn plan_workers_batch_caps_below_headroom() {
        // batch_size limits workers even when threads/windows would allow more:
        // headroom = 64/4 = 16, but batch_size 4 caps to 4 workers; tpw = 64/4 = 16.
        let (w, t) = plan_workers(100, Some(4), 64);
        assert_eq!(w, 4);
        assert_eq!(t, 16);
    }

    // ── n_windows / plan_ranges / range input ─────────────────────────────

    #[test]
    fn n_windows_counts_30s_chunks() {
        assert_eq!(n_windows(0), 0);
        assert_eq!(n_windows(SAMPLE_RATE), 1); // 1 s < 30 s.
        assert_eq!(n_windows(N_SAMPLES_30S), 1); // exactly 30 s.
        assert_eq!(n_windows(N_SAMPLES_30S + 1), 2); // 30 s + 1.
        assert_eq!(n_windows(N_SAMPLES_30S * 3), 3);
    }

    /// Consecutive ranges between `cuts`, which are whole 30 s windows.
    fn window_ranges(cuts: &[usize]) -> Vec<Range<usize>> {
        cuts.windows(2)
            .map(|pair| pair[0] * N_SAMPLES_30S..pair[1] * N_SAMPLES_30S)
            .collect()
    }

    fn ranges_of(samples: &[f32], n_workers: usize) -> Vec<Range<usize>> {
        plan_ranges(&RangeInput::Samples(samples), n_workers, &|| Ok(())).unwrap()
    }

    #[test]
    fn plan_ranges_cover_the_clip_once_in_spans_of_similar_length() {
        assert!(ranges_of(&[], 4).is_empty());
        for (seconds, workers, count) in [
            (5, 8, 1),
            (150, 1, 1),
            (31, 8, 2),
            (119, 4, 4),
            // Two windows each is what three ranges need as well as four.
            (150, 4, 3),
            (290, 3, 3),
        ] {
            let samples = vec![0.1_f32; seconds * SAMPLE_RATE + 17];
            let ranges = ranges_of(&samples, workers);
            assert_eq!(ranges.len(), count, "{seconds} s, {workers} workers");
            assert_eq!(ranges[0].start, 0);
            assert_eq!(ranges[count - 1].end, samples.len());
            for pair in ranges.windows(2) {
                assert_eq!(pair[0].end, pair[1].start);
                assert_eq!(pair[1].start % (SAMPLE_RATE / 100), 0);
            }
            for range in &ranges {
                let off = range.len().abs_diff(samples.len() / count);
                assert!(off <= 2 * CUT_REACH, "{range:?} of {}", samples.len());
            }
        }
    }

    #[test]
    fn plan_ranges_cut_in_the_quietest_moment_within_reach() {
        // Cuts fall at 30 s and 60 s in an even split of 90 s.
        let mut samples = vec![0.2_f32; 90 * SAMPLE_RATE];
        for (from_ms, level) in [(27_500, 0.0), (28_600, 0.01), (30_900, 0.001)] {
            let from = from_ms * SAMPLE_RATE / 1_000;
            samples[from..from + SAMPLE_RATE / 5].fill(level);
        }
        let ranges = ranges_of(&samples, 3);
        // 27.5 s is silent but out of reach; 30.9 s is the quietest within it.
        let cut = sample_sec(ranges[1].start);
        assert!((30.95..=31.05).contains(&cut), "{cut}");
        let cut = sample_sec(ranges[2].start);
        assert!((58.0..=62.0).contains(&cut), "{cut}");
    }

    #[test]
    fn resident_range_input_borrows_the_exact_contiguous_span() {
        let samples = vec![0.1f32; N_SAMPLES_30S + 5 * SAMPLE_RATE];
        let input = RangeInput::Samples(&samples);
        let span = input
            .subrange(N_SAMPLES_30S..samples.len())
            .expect("the 5 s remainder");
        assert_eq!(span.n_samples(), 5 * SAMPLE_RATE);
        match span {
            RangeInput::Samples(span) => {
                assert_eq!(span.as_ptr(), samples[N_SAMPLES_30S..].as_ptr());
                assert_eq!(span, &samples[N_SAMPLES_30S..]);
            }
            #[cfg(not(target_arch = "wasm32"))]
            RangeInput::Source(_) => panic!("resident input must remain a borrowed slice"),
        }
        assert!(matches!(
            input.read(5..9, &|| Ok(())).unwrap(),
            Cow::Borrowed([_, _, _, _])
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn seekable_ranges_preserve_excerpt_offsets_seams_and_the_partial_tail() {
        use std::io::{Seek, SeekFrom, Write};

        use crate::native_engine::mel::PcmSource as _;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("long-ranges.wav");
        let prefix = 16_016;
        let selected_samples = 10 * N_SAMPLES_30S + 17;
        let total_samples = prefix + selected_samples;
        // A sparse recording exceeds resident admission without constructing
        // either its PCM or its container in memory. Mark both sides of the
        // worker seams so an off-by-one or a double-applied excerpt offset is
        // observable in the samples each real worker source reads.
        write_pcm16_mono_wav(&path, 16_000, &[]);
        let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        let data_bytes = u32::try_from(total_samples * 2).unwrap();
        file.seek(SeekFrom::Start(4)).unwrap();
        file.write_all(&(36 + data_bytes).to_le_bytes()).unwrap();
        file.seek(SeekFrom::Start(40)).unwrap();
        file.write_all(&data_bytes.to_le_bytes()).unwrap();
        file.set_len(44 + u64::from(data_bytes)).unwrap();
        let markers = [
            (0, -32_768_i16),
            // The last 10 ms that the first cut may move into.
            (1_631_990, 555),
            (4 * N_SAMPLES_30S - 1, 111),
            (4 * N_SAMPLES_30S, 222),
            (8 * N_SAMPLES_30S - 1, 333),
            (8 * N_SAMPLES_30S, 444),
            (selected_samples - 1, 32_767),
        ];
        for (sample, value) in markers {
            file.seek(SeekFrom::Start(44 + ((prefix + sample) * 2) as u64))
                .unwrap();
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        drop(file);

        let (audio, offset) = crate::audio::read_native_transcription_input_with_checkpoint(
            &path,
            Some((1_001, None)),
            &|| Ok(()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(offset, 1_001);
        assert_eq!(audio.n_samples(), selected_samples);
        assert!(matches!(audio, NativeTranscriptionInput::Source(_)));
        let input = RangeInput::from(&audio);
        // Cuts are found in the file too: at the end of the silence in reach,
        // which the marker shortens by one step at the first cut.
        assert_eq!(
            plan_ranges(&input, 3, &|| Ok(())).unwrap(),
            [
                0..1_631_040,
                1_631_040..3_231_200,
                3_231_200..selected_samples
            ]
        );
        let mut ranges = window_ranges(&[0, 4, 8]);
        ranges.push(8 * N_SAMPLES_30S..selected_samples);
        let expected = [(-32_768_i16, 111_i16), (222, 333), (444, 32_767)];
        for (range, (first, last)) in ranges.into_iter().zip(expected) {
            let RangeInput::Source(mut source) = input.subrange(range).unwrap() else {
                panic!("a seekable range must not materialize the recording");
            };
            let mut sample = [0.0];
            source.read_samples(0, &mut sample, &|| Ok(())).unwrap();
            assert_eq!(sample, [f32::from(first) / 32_768.0]);
            source
                .read_samples(source.n_samples() - 1, &mut sample, &|| Ok(()))
                .unwrap();
            assert_eq!(sample, [f32::from(last) / 32_768.0]);
            assert!(
                source
                    .read_samples(source.n_samples(), &mut sample, &|| Ok(()))
                    .is_err()
            );
        }
    }

    // ── merge_ranges offsets timestamps by the range's base window ─────────

    fn out_with_segment(start: f64, end: f64, text: &str, offset_sec: f64) -> decode::DecodeOutput {
        decode::DecodeOutput {
            segments: vec![TranscriptionSegment {
                start_sec: Some(start),
                end_sec: Some(end),
                text: text.to_owned(),
                speaker: None,
                confidence: Some(0.9),
            }],
            language: Some("en".to_owned()),
            windows: vec![decode::WindowStats {
                avg_logprob: -0.2,
                no_speech_prob: 0.01,
                tokens: 3,
                window_offset_sec: offset_sec,
                token_attn: Vec::new(),
            }],
            dropped_windows: Vec::new(),
            speaker_turns_ms: Vec::new(),
            work: decode::DecodeWorkStats::default(),
            word_timings: None,
        }
    }

    fn projected_range_segments(
        request: &TranscribeRequest,
        ranges: &[RangeResult],
        source_offset: f64,
    ) -> Vec<TranscriptionSegment> {
        let mut merged = merge_ranges(ranges).expect("merge range outputs");
        shift_merged_output(&mut merged, source_offset);
        project_native_segments(
            request,
            &merged.segments,
            merged.word_timings.as_deref(),
            None,
        )
        .expect("project merged output")
        .segments
    }

    #[test]
    fn native_streaming_parallel_releases_windows_before_range_completion() {
        let request = request();
        let emitted = Mutex::new(Vec::new());
        let callback = |segment| emitted.lock().unwrap().push(segment);
        let mut stream = OrderedRangeStream::new(
            &window_ranges(&[0, 2, 3]),
            NativeStreamProjector::new(&request, None, &callback, 0.123),
        );
        let mut first = out_with_segment(0.25, 1.75, "first", 0.0);
        first
            .segments
            .extend(out_with_segment(30.1, 31.25, "second", 30.0).segments);
        let later = out_with_segment(0.2, 1.8, "third", 0.0);

        stream.push_window(1, &later.segments, None).unwrap();
        stream.finish_range(1).unwrap();
        assert!(emitted.lock().unwrap().is_empty());
        stream.push_window(0, &first.segments[..1], None).unwrap();
        assert_eq!(emitted.lock().unwrap().len(), 1);
        stream.push_window(0, &first.segments[1..], None).unwrap();
        assert_eq!(emitted.lock().unwrap().len(), 2);
        stream.finish_range(0).unwrap();
        assert_eq!(emitted.lock().unwrap().len(), 3);
        assert_eq!(stream.finish().unwrap(), 3);

        let expected = projected_range_segments(
            &request,
            &[
                RangeResult {
                    start_sample: 0,
                    output: first,
                },
                RangeResult {
                    start_sample: 2 * N_SAMPLES_30S,
                    output: later,
                },
            ],
            0.123,
        );
        assert_eq!(
            serde_json::to_value(&*emitted.lock().unwrap()).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
    }

    #[test]
    fn native_streaming_parallel_dtw_subtitles_span_range_boundaries() {
        for no_timestamps in [false, true] {
            let mut request = request();
            request.backend_params.word_timestamps = Some(crate::model::WordTimestampParams {
                max_len: Some(13),
                ..Default::default()
            });
            request.backend_params.no_timestamps = no_timestamps;
            let mut first = out_with_segment(28.0, 30.0, "one two", 0.0);
            first.word_timings = Some(vec![vec![
                WordTiming {
                    text: "one".to_owned(),
                    start_sec: 28.25,
                    end_sec: 29.0,
                },
                WordTiming {
                    text: "two".to_owned(),
                    start_sec: 29.0,
                    end_sec: 29.8,
                },
            ]]);
            let mut later = out_with_segment(0.0, 2.0, "three four", 0.0);
            later.word_timings = Some(vec![vec![
                WordTiming {
                    text: "three".to_owned(),
                    start_sec: 0.1,
                    end_sec: 0.8,
                },
                WordTiming {
                    text: "four".to_owned(),
                    start_sec: 0.8,
                    end_sec: 1.75,
                },
            ]]);
            let emitted = Mutex::new(Vec::new());
            let callback = |segment| emitted.lock().unwrap().push(segment);
            let mut stream = OrderedRangeStream::new(
                &window_ranges(&[0, 1, 2]),
                NativeStreamProjector::new(&request, None, &callback, 0.123),
            );
            stream
                .push_window(1, &later.segments, later.word_timings.as_deref())
                .unwrap();
            stream.finish_range(1).unwrap();
            stream
                .push_window(0, &first.segments, first.word_timings.as_deref())
                .unwrap();
            assert!(emitted.lock().unwrap().is_empty(), "subtitle remains open");
            stream.finish_range(0).unwrap();
            assert_eq!(emitted.lock().unwrap().len(), 1);
            assert_eq!(emitted.lock().unwrap()[0].text, "one two three");
            assert_eq!(stream.finish().unwrap(), 2);
            let expected = projected_range_segments(
                &request,
                &[
                    RangeResult {
                        start_sample: 0,
                        output: first,
                    },
                    RangeResult {
                        start_sample: N_SAMPLES_30S,
                        output: later,
                    },
                ],
                0.123,
            );
            assert_eq!(
                serde_json::to_value(&*emitted.lock().unwrap()).unwrap(),
                serde_json::to_value(expected).unwrap()
            );
        }
    }

    #[test]
    fn native_streaming_parallel_late_dtw_preserves_missing_range_slots() {
        let mut request = request();
        request.diarize = true;
        let first = out_with_segment(1.0, 3.0, "alpha beta", 0.0);
        let mut middle = out_with_segment(0.2, 2.0, "gamma delta", 0.0);
        middle.word_timings = Some(vec![vec![
            WordTiming {
                text: "gamma".to_owned(),
                start_sec: 0.25,
                end_sec: 0.9,
            },
            WordTiming {
                text: "delta".to_owned(),
                start_sec: 0.9,
                end_sec: 1.9,
            },
        ]]);
        let last = out_with_segment(0.1, 1.0, "epsilon", 0.0);
        let emitted = Mutex::new(Vec::new());
        let callback = |segment| emitted.lock().unwrap().push(segment);
        let mut stream = OrderedRangeStream::new(
            &window_ranges(&[0, 1, 2, 3]),
            NativeStreamProjector::new(&request, None, &callback, 1.001),
        );
        stream.push_window(2, &last.segments, None).unwrap();
        stream.finish_range(2).unwrap();
        stream.push_window(0, &first.segments, None).unwrap();
        stream.finish_range(0).unwrap();
        assert!(emitted.lock().unwrap().is_empty(), "DTW mode is not known");
        stream
            .push_window(1, &middle.segments, middle.word_timings.as_deref())
            .unwrap();
        assert_eq!(emitted.lock().unwrap().len(), 4);
        stream.finish_range(1).unwrap();
        assert_eq!(stream.finish().unwrap(), 5);
        let expected = projected_range_segments(
            &request,
            &[
                RangeResult {
                    start_sample: 0,
                    output: first,
                },
                RangeResult {
                    start_sample: N_SAMPLES_30S,
                    output: middle,
                },
                RangeResult {
                    start_sample: 2 * N_SAMPLES_30S,
                    output: last,
                },
            ],
            1.001,
        );
        assert_eq!(
            serde_json::to_value(&*emitted.lock().unwrap()).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
    }

    #[test]
    fn native_streaming_parallel_whole_range_batches_and_empty_ranges_emit_once() {
        let request = request();
        let emitted = Mutex::new(Vec::new());
        let callback = |segment| emitted.lock().unwrap().push(segment);
        let mut stream = OrderedRangeStream::new(
            &window_ranges(&[0, 1, 3, 4]),
            NativeStreamProjector::new(&request, None, &callback, 0.001),
        );
        let mut cached = out_with_segment(0.2, 1.0, "first", 0.0);
        cached
            .segments
            .extend(out_with_segment(30.1, 31.0, "second", 30.0).segments);
        // Cache hits deliver every window of this range in one synchronous hook.
        stream.push_window(1, &cached.segments, None).unwrap();
        stream.finish_range(2).unwrap();
        stream.finish_range(1).unwrap();
        assert!(emitted.lock().unwrap().is_empty());
        stream.finish_range(0).unwrap();
        assert_eq!(stream.finish().unwrap(), 2);
        let expected = projected_range_segments(
            &request,
            &[RangeResult {
                start_sample: N_SAMPLES_30S,
                output: cached,
            }],
            0.001,
        );
        assert_eq!(
            serde_json::to_value(&*emitted.lock().unwrap()).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
        let empty = OrderedRangeStream::new(
            &[],
            NativeStreamProjector::new(&request, None, &callback, 0.0),
        );
        assert_eq!(empty.finish().unwrap(), 0);
        assert_eq!(emitted.lock().unwrap().len(), 2);
    }

    #[test]
    fn native_streaming_parallel_failure_latches_and_keeps_original_error() {
        let request = request();
        let emitted = Mutex::new(Vec::new());
        let callback = |segment| emitted.lock().unwrap().push(segment);
        let mut stream = OrderedRangeStream::new(
            &window_ranges(&[0, 1, 2, 3]),
            NativeStreamProjector::new(&request, None, &callback, 0.0),
        );
        stream
            .push_window(
                0,
                &out_with_segment(0.0, 1.0, "accepted", 0.0).segments,
                None,
            )
            .unwrap();
        stream
            .push_window(
                1,
                &out_with_segment(2.0, 1.0, "invalid", 0.0).segments,
                None,
            )
            .unwrap();
        stream.finish_range(1).unwrap();
        stream
            .push_window(2, &out_with_segment(0.0, 1.0, "queued", 0.0).segments, None)
            .unwrap();
        let first_error = Mutex::new(None);
        let stop = Arc::clone(&stream.stop);
        let failure = stream.finish_range(0);
        assert!(matches!(failure, Err(FwError::ContractViolation(_))));
        assert!(preserve_stream_failure(failure, &first_error, &stop).is_err());
        assert!(stop.load(Ordering::Relaxed));
        assert!(matches!(stream.finish_range(2), Err(FwError::Cancelled(_))));
        assert!(matches!(stream.finish(), Err(FwError::Cancelled(_))));
        record_range_failure(
            FwError::Cancelled("sibling observed stop".to_owned()),
            &first_error,
            &stop,
        );
        assert!(matches!(
            first_error.into_inner().unwrap(),
            Some(FwError::ContractViolation(_))
        ));
        assert_eq!(
            emitted.lock().unwrap().len(),
            1,
            "queued text must not escape"
        );
    }

    #[test]
    fn native_streaming_parallel_sibling_failure_interrupts_queued_drain() {
        let request = request();
        let emitted = Mutex::new(Vec::new());
        let stop = Arc::new(AtomicBool::new(false));
        let callback = |segment| {
            emitted.lock().unwrap().push(segment);
            // Deterministically model another worker failing during delivery.
            stop.store(true, Ordering::Relaxed);
        };
        let mut stream = OrderedRangeStream::new(
            &window_ranges(&[0, 1, 3]),
            NativeStreamProjector::new(&request, None, &callback, 0.0),
        );
        stream.stop = Arc::clone(&stop);
        stream
            .push_window(1, &out_with_segment(0.0, 1.0, "first", 0.0).segments, None)
            .unwrap();
        stream
            .push_window(
                1,
                &out_with_segment(30.0, 31.0, "queued", 30.0).segments,
                None,
            )
            .unwrap();
        stream.finish_range(1).unwrap();
        assert!(matches!(stream.finish_range(0), Err(FwError::Cancelled(_))));
        assert!(matches!(stream.finish(), Err(FwError::Cancelled(_))));
        assert_eq!(emitted.lock().unwrap().len(), 1);
    }

    #[test]
    fn native_streaming_parallel_cancellation_prevents_buffered_delivery() {
        let request = request();
        let token = CancellationToken::already_expired();
        let emitted = Mutex::new(Vec::new());
        let callback = |segment| emitted.lock().unwrap().push(segment);
        let mut stream = OrderedRangeStream::new(
            &window_ranges(&[0, 1, 2]),
            NativeStreamProjector::new(&request, Some(&token), &callback, 0.0),
        );
        stream
            .push_window(1, &out_with_segment(0.0, 1.0, "queued", 0.0).segments, None)
            .unwrap();
        stream.finish_range(1).unwrap();
        assert!(matches!(stream.finish_range(0), Err(FwError::Cancelled(_))));
        assert!(matches!(stream.finish(), Err(FwError::Cancelled(_))));
        assert!(emitted.lock().unwrap().is_empty());
    }

    #[test]
    fn merge_ranges_offsets_each_range_by_its_start() {
        // Each range's decode emits its segments RELATIVE to the range start, so
        // the merge offsets the second one by its 60 s.
        let results = vec![
            RangeResult {
                start_sample: 0,
                output: out_with_segment(0.0, 5.0, "first", 0.0),
            },
            RangeResult {
                start_sample: 2 * N_SAMPLES_30S,
                output: out_with_segment(1.0, 4.0, "second", 0.0),
            },
        ];
        let merged = merge_ranges(&results).expect("merge ranges");
        assert_eq!(merged.segments.len(), 2);
        // Range 0's segment is unshifted.
        assert_eq!(merged.segments[0].start_sec, Some(0.0));
        assert_eq!(merged.segments[1].start_sec, Some(61.0));
        assert_eq!(merged.segments[1].end_sec, Some(64.0));
        // Window stats offset too.
        assert_eq!(merged.windows[1].window_offset_sec, 60.0);
        assert_eq!(merged.language, Some("en".to_owned()));
    }

    #[test]
    fn batch_language_pins_one_recording_decision_for_all_range_prompts() {
        for requested in [None, Some("auto".to_owned())] {
            let mut req = request();
            req.language = requested;
            req.backend_params.prompt = Some("initial prompt".to_owned());
            let mut params = decode_params(&req, 2);
            let mut calls = 0;
            pin_batch_language(&mut params, 3, true, || {
                calls += 1;
                Ok(Some(decode::LanguageProbe {
                    detection: decode::LanguageDetection {
                        language: "de".to_owned(),
                        probabilities: vec![("de".to_owned(), 1.0)],
                        multilingual: true,
                    },
                    execution: None,
                }))
            })
            .unwrap();
            assert_eq!(calls, 1);
            let first = first_range_params(&params, &req);
            assert_eq!(first.initial_prompt.as_deref(), Some("initial prompt"));
            assert!(params.initial_prompt.is_none());
            for worker in [&first, &params] {
                assert_eq!(worker.language.as_deref(), Some("de"));
                assert!(worker.language_already_detected);
            }
        }
    }

    #[test]
    fn batch_language_skips_unneeded_probes_and_preserves_silence_and_cancellation() {
        for (ranges, multilingual, language) in [
            (1, true, None),
            (3, false, Some("auto")),
            (3, true, Some("es")),
        ] {
            let mut params = decode::DecodeParams {
                language: language.map(str::to_owned),
                ..Default::default()
            };
            assert!(
                pin_batch_language(&mut params, ranges, multilingual, || panic!(
                    "unneeded probe"
                ))
                .unwrap()
                .is_none()
            );
            assert!(!params.language_already_detected);
            assert_eq!(params.language.as_deref(), language);
        }
        let mut auto = decode::DecodeParams::default();
        assert!(
            pin_batch_language(&mut auto, 3, true, || Ok(None))
                .unwrap()
                .is_none()
        );
        assert_eq!(auto, decode::DecodeParams::default());
        assert!(matches!(
            pin_batch_language(&mut auto, 3, true, || Err(FwError::Cancelled(
                "probe".into()
            ))),
            Err(FwError::Cancelled(_))
        ));
        assert_eq!(auto, decode::DecodeParams::default());
    }

    #[test]
    fn batch_language_rejects_conflicting_completed_ranges() {
        let first = out_with_segment(0.0, 2.0, "hello", 0.0);
        let mut second = out_with_segment(0.0, 2.0, "hola", 0.0);
        second.language = Some("es".into());
        let ranges = [
            RangeResult {
                start_sample: 0,
                output: first,
            },
            RangeResult {
                start_sample: N_SAMPLES_30S,
                output: second,
            },
        ];
        assert!(matches!(
            merge_ranges(&ranges),
            Err(FwError::ContractViolation(_))
        ));
    }

    #[test]
    fn tiny_diarize_range_merge_preserves_source_time_and_avoids_seam_invention() {
        let mut first = out_with_segment(0.0, 10.0, "first", 0.0);
        first.speaker_turns_ms = vec![1_020, 8_100];
        let mut second = out_with_segment(1.0, 20.0, "second", 0.0);
        second.speaker_turns_ms = vec![1_500, 12_340];
        let results = [
            RangeResult {
                start_sample: 0,
                output: first,
            },
            RangeResult {
                start_sample: 2 * N_SAMPLES_30S,
                output: second,
            },
        ];
        let mut merged = merge_ranges(&results).unwrap();
        assert_eq!(merged.speaker_turns_ms, [1_020, 8_100, 61_500, 72_340]);
        shift_merged_output(&mut merged, 10.123);
        assert_eq!(merged.speaker_turns_ms, [11_143, 18_223, 71_623, 82_463]);
        let mut req = request();
        req.backend_params.tiny_diarize = true;
        let mut raw = json!({});
        super::super::annotate_native_tiny_diarize(&req, &mut raw, &merged.speaker_turns_ms);
        assert_eq!(
            raw["tiny_diarize"]["boundaries_ms"],
            json!([11_143, 18_223, 71_623, 82_463])
        );
    }

    /// bd-nt0d: the run's encoder record is every range's forwards, merged;
    /// a range whose GPU forward fell back keeps its own route.
    #[test]
    fn merge_ranges_merges_every_ranges_encoder_executions() {
        use native_engine::encoder::{
            EncoderExecution, EncoderPrecision, GemmPrecision, METAL_PRECISION_SOURCE,
            metal_encoder_precision,
        };
        let metal = EncoderExecution {
            route: "gpu_fused_stem",
            precision: metal_encoder_precision(true, false, false, 64),
            precision_source: METAL_PRECISION_SOURCE,
        };
        // A CPU fallback runs the CPU weights (f32 here) and reports them.
        let fallback = EncoderExecution {
            route: "cpu:gpu_forward_failed",
            precision: EncoderPrecision {
                conv_stem: GemmPrecision::F32,
                attn_qkv: GemmPrecision::F32,
                attention: GemmPrecision::F32,
                attn_out: GemmPrecision::F32,
                mlp_fc1: GemmPrecision::F32,
                mlp_fc2: GemmPrecision::F32,
            },
            precision_source: "encoder_int8_policy",
        };
        let mut first = out_with_segment(0.0, 5.0, "first", 0.0);
        first.work.encoder_executions.record(metal);
        first.work.encoder_executions.record(metal);
        let mut second = out_with_segment(1.0, 4.0, "second", 0.0);
        second.work.encoder_executions.record(fallback);
        second.work.encoder_executions.record(metal);
        let merged = merge_ranges(&[
            RangeResult {
                start_sample: 0,
                output: first,
            },
            RangeResult {
                start_sample: 2 * N_SAMPLES_30S,
                output: second,
            },
        ])
        .expect("merge ranges");
        assert_eq!(
            merged.encoder_executions.entries(),
            [(metal, 3), (fallback, 1)]
        );
        assert_eq!(merged.encoder_executions.single_route(), None);
    }

    #[test]
    fn windowed_merge_moves_segments_and_windows_into_source_time() {
        let results = vec![
            RangeResult {
                start_sample: 0,
                output: out_with_segment(0.5, 2.0, "first", 0.0),
            },
            RangeResult {
                start_sample: N_SAMPLES_30S,
                output: out_with_segment(1.0, 4.0, "second", 0.0),
            },
        ];
        let mut merged = merge_ranges(&results).expect("merge ranges");
        shift_merged_output(&mut merged, 60.0);
        assert_eq!(merged.segments[0].start_sec, Some(60.5));
        assert_eq!(merged.segments[0].end_sec, Some(62.0));
        assert_eq!(merged.segments[1].start_sec, Some(91.0));
        assert_eq!(merged.segments[1].end_sec, Some(94.0));
        assert_eq!(merged.windows[0].window_offset_sec, 60.0);
        assert_eq!(merged.windows[1].window_offset_sec, 90.0);
    }

    #[test]
    fn range_merge_preserves_word_association_offsets_and_recovery_evidence() {
        let mut first = out_with_segment(0.0, 2.0, "alpha beta", 0.0);
        first.work.prompt_reset_retries = 2;
        first.work.temperature_fallback_retries = 3;
        // Only the middle range has DTW observations. Empty slots must survive
        // both missing ranges so its words never overwrite another transcript.
        let mut middle = out_with_segment(1.0, 4.0, "gamma delta", 0.0);
        middle.word_timings = Some(vec![vec![
            WordTiming {
                text: "gamma".to_owned(),
                start_sec: 1.25,
                end_sec: 1.75,
            },
            WordTiming {
                text: "delta".to_owned(),
                start_sec: 1.75,
                end_sec: 3.5,
            },
        ]]);
        middle.dropped_windows.push(decode::DroppedWindow {
            start_sec: 4.0,
            end_sec: 6.0,
            reason: "window_closed_no_timestamp",
            no_speech_prob: 0.01,
            avg_logprob: -1.5,
            retried: true,
        });
        middle.work.prompt_reset_retries = 1;
        middle.work.temperature_fallback_retries = 4;
        let results = vec![
            RangeResult {
                start_sample: 0,
                output: first,
            },
            RangeResult {
                start_sample: 2 * N_SAMPLES_30S,
                output: middle,
            },
            RangeResult {
                start_sample: 4 * N_SAMPLES_30S,
                output: out_with_segment(0.0, 2.0, "epsilon", 0.0),
            },
        ];
        let mut merged = merge_ranges(&results).expect("merge aligned and unaligned ranges");
        shift_merged_output(&mut merged, 10.0);
        let words = merged.word_timings.as_ref().expect("word slots retained");
        assert_eq!(words.len(), 3);
        assert!(words[0].is_empty());
        assert!(words[2].is_empty());
        assert_eq!(words[1][0].start_sec, 71.25);
        assert_eq!(words[1][1].end_sec, 73.5);
        assert_eq!(merged.dropped_windows[0].start_sec, 74.0);
        assert_eq!(merged.dropped_windows[0].end_sec, 76.0);
        assert_eq!(merged.prompt_reset_retries, 3);
        assert_eq!(merged.temperature_fallback_retries, 7);

        let mut req = request();
        req.backend_params.timestamp_level = Some(crate::model::TimestampLevel::Word);
        let projected =
            project_native_segments(&req, &merged.segments, merged.word_timings.as_deref(), None)
                .expect("merged canonical projection");
        assert_eq!(
            super::super::transcript_from_segments(&projected.segments),
            "alpha beta gamma delta epsilon"
        );
        assert_eq!(projected.segments[2].start_sec, Some(71.25));
        assert_eq!(projected.segments[3].end_sec, Some(73.5));
        assert_eq!(projected.segments[4].start_sec, Some(130.0));
        let mut metadata = Value::Object(super::super::native_decode_recovery_fields(
            &merged.dropped_windows,
            merged.prompt_reset_retries,
            merged.temperature_fallback_retries,
        ));
        projected.annotate_raw_output(&mut metadata);
        assert_eq!(metadata["word_timestamps"], "dtw");
        assert_eq!(metadata["projection_timeline"]["decoder_word_units"], 2);
        assert_eq!(
            metadata["projection_timeline"]["interpolated_fallback_segments"],
            2
        );
        assert_eq!(metadata["projection_timeline"]["word_aligned_safe"], false);
        assert_eq!(metadata["dropped_windows"][0]["start_sec"], 74.0);
        assert_eq!(metadata["decode_work"]["temperature_fallback_retries"], 7);
    }

    #[test]
    fn range_merge_rejects_orphan_word_timing_vectors_before_they_can_shift() {
        let mut output = out_with_segment(0.0, 2.0, "one", 0.0);
        output.word_timings = Some(vec![Vec::new(), Vec::new()]);
        let error = merge_ranges(&[RangeResult {
            start_sample: 0,
            output,
        }])
        .expect_err("an extra vector could steal the next range's segment");
        assert!(
            error
                .to_string()
                .contains("FW-DTW-PROJECTION-EXTRA-SEGMENTS")
        );
    }

    // ── Model resolution / availability ───────────────────────────────────

    #[test]
    fn run_without_any_configured_or_release_model_is_backend_unavailable() {
        let mut req = request();
        req.model = None;
        if native_engine::configured_or_release_model_available() {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("a.wav");
        let mut samples = vec![0i16; 1_600];
        samples.extend((0..16_000).map(|i| if i % 2 == 0 { 9_000i16 } else { -9_000 }));
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let err = run(&req, &wav, dir.path(), Duration::from_secs(1), None)
            .expect_err("no model => unavailable");
        assert!(matches!(err, FwError::BackendUnavailable(_)));
        let msg = err.to_string();
        assert!(
            msg.contains("FRANKEN_WHISPER_NATIVE_DEFAULT_MODEL"),
            "message names the env var: {msg}"
        );
    }

    #[test]
    fn run_nonexistent_model_spec_is_backend_unavailable_with_dirs() {
        let mut req = request();
        req.model = Some("definitely-not-a-real-model-zzz".to_owned());
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("a.wav");
        let mut samples = vec![0i16; 1_600];
        samples.extend((0..16_000).map(|i| if i % 2 == 0 { 9_000i16 } else { -9_000 }));
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let err = run(&req, &wav, dir.path(), Duration::from_secs(1), None)
            .expect_err("missing model => unavailable");
        assert!(matches!(err, FwError::BackendUnavailable(_)));
        let msg = err.to_string();
        assert!(
            msg.contains("ggml-definitely-not-a-real-model-zzz.bin"),
            "message names the searched filename: {msg}"
        );
    }

    // ── Diarization gate ──────────────────────────────────────────────────

    #[test]
    fn run_diarize_without_token_is_not_gated_on_token() {
        // bd-0522: the native insanely-fast path never contacts HuggingFace — diarization
        // is added downstream by the orchestrator's local heuristic `Diarize` stage. So a
        // diarize request without a token must NOT be rejected here for lack of a token.
        // It may still fail for an unrelated reason (e.g. no model in the test env); we
        // only assert the failure is NOT the (now-removed) spurious HF-token gate.
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("tone.wav");
        let mut samples = vec![0i16; 1_600];
        samples.extend((0..16_000).map(|i| if i % 2 == 0 { 9_000i16 } else { -9_000 }));
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let mut req = request();
        req.diarize = true;
        if let Err(e) = run(&req, &wav, dir.path(), Duration::from_secs(1), None) {
            let msg = e.to_string().to_lowercase();
            assert!(
                !msg.contains("hf token") && !msg.contains("huggingface"),
                "native diarize must not be gated on an HF token, got: {e}"
            );
        }
    }

    // ── Silence pre-gate ──────────────────────────────────────────────────

    #[test]
    fn run_pure_silence_returns_empty_without_loading_model() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("silence.wav");
        write_pcm16_mono_wav(&wav, 16_000, &vec![0i16; 16_000]);

        let req = request();
        let start = std::time::Instant::now();
        let result = run(&req, &wav, dir.path(), Duration::from_secs(5), None)
            .expect("silence run should succeed");
        let elapsed = start.elapsed();

        assert!(result.segments.is_empty(), "silence => no segments");
        assert!(result.transcript.is_empty(), "silence => empty transcript");
        assert_eq!(result.raw_output["silence"].as_bool(), Some(true));
        assert_eq!(result.raw_output["model_loaded"].as_bool(), Some(false));
        assert_eq!(
            result.raw_output["engine"].as_str(),
            Some("insanely-fast-native")
        );
        assert_eq!(
            result.raw_output["schema_version"].as_str(),
            Some(SCHEMA_VERSION)
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "silence pre-gate should return fast, took {elapsed:?}"
        );
    }

    // ── Cancellation ──────────────────────────────────────────────────────

    #[test]
    fn run_expired_token_is_cancelled_quickly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = dir.path().join("tone.wav");
        let mut samples = vec![0i16; 1_600];
        samples.extend((0..16_000).map(|i| if i % 2 == 0 { 9_000i16 } else { -9_000 }));
        write_pcm16_mono_wav(&wav, 16_000, &samples);

        let req = request();
        let token = CancellationToken::with_deadline_from_now(Duration::from_millis(0));
        std::thread::sleep(Duration::from_millis(5));

        let start = std::time::Instant::now();
        let result = run(&req, &wav, dir.path(), Duration::from_secs(1), Some(&token));
        assert!(result.is_err(), "expired token must cancel");
        assert!(
            matches!(result.unwrap_err(), FwError::Cancelled(_)),
            "expected FW-CANCELLED"
        );
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "cancellation should be fast"
        );
    }

    // ── raw_output schema ─────────────────────────────────────────────────

    #[test]
    fn raw_output_carries_parallel_range_metadata() {
        // 4 windows split into 2 contiguous ranges => 1 seam.
        let ranges = [0..61 * SAMPLE_RATE, 61 * SAMPLE_RATE..4 * N_SAMPLES_30S];
        let json = raw_output_json(
            "tiny.en",
            Path::new("/models/ggml-tiny.en.bin"),
            "fw-native-v1+sha256:abc".to_owned(),
            4,
            2,
            4,
            &ranges,
            1,
            &[],
            WordTimestampMode::Word,
            false,
            false,
        );
        assert_eq!(json["engine"].as_str(), Some("insanely-fast-native"));
        assert_eq!(json["schema_version"].as_str(), Some(SCHEMA_VERSION));
        assert_eq!(json["implementation"].as_str(), Some("real-inference"));
        assert_eq!(json["in_process"].as_bool(), Some(true));
        assert_eq!(json["parallel_windows"].as_u64(), Some(4));
        assert_eq!(json["workers"].as_u64(), Some(2));
        assert_eq!(json["threads_per_worker"].as_u64(), Some(4));
        assert_eq!(json["word_timestamps"].as_str(), Some("interpolated"));
        assert_eq!(json["seams"].as_u64(), Some(1));
        assert_eq!(
            json["ranges"],
            json!([
                { "start_sec": 0.0, "end_sec": 61.0 },
                { "start_sec": 61.0, "end_sec": 120.0 },
            ])
        );
    }

    // ── Gated end-to-end against the real tiny.en model + jfk.wav ─────────

    /// The exact reference transcript from
    /// `tests/fixtures/native/jfk_tiny_reference.json` (joined, trimmed).
    const JFK_REFERENCE: &str = "And so my fellow Americans ask not what your country can do for \
        you ask what you can do for your country.";

    fn tiny_en_available() -> bool {
        native_engine::find_model_file("tiny.en").is_some()
    }

    fn load_jfk_samples() -> Option<Vec<f32>> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/native/jfk.wav");
        let bytes = std::fs::read(path).ok()?;
        decode::read_wav_16k_mono(&bytes).ok()
    }

    fn load_tiny_en() -> Option<std::sync::Arc<NativeWhisperModel>> {
        let path = native_engine::find_model_file("tiny.en")?;
        NativeWhisperModel::load(&path).ok()
    }

    #[test]
    fn gated_parallel_streaming_matches_cached_batch_word_projection() {
        if std::env::var("FW_TRANSCRIPT_CACHE").is_ok_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        }) {
            eprintln!("SKIP parallel streaming cache: transcript cache disabled");
            return;
        }
        let Some(model_path) = native_engine::find_model_file("tiny.en") else {
            eprintln!("SKIP parallel streaming cache: tiny.en model missing");
            return;
        };
        let Some(samples) = load_jfk_samples() else {
            eprintln!("SKIP parallel streaming cache: jfk.wav missing");
            return;
        };
        let mut request = request();
        request.backend_params.threads = Some(10);
        request.backend_params.batch_size = Some(2);
        request.backend_params.no_gpu = true;
        request.backend_params.offset_ms = Some(1_001);
        request.backend_params.word_timestamps = Some(crate::model::WordTimestampParams {
            max_len: Some(24),
            ..Default::default()
        });
        if plan_workers(2, Some(2), total_threads_for(&request)).0 != 2 {
            eprintln!(
                "SKIP parallel streaming cache: configured compute budget lacks two-range headroom"
            );
            return;
        }

        let directory = tempfile::tempdir().expect("temporary input directory");
        // The model cache is keyed by canonical path. Give this test its own
        // entry so parallel model tests cannot evict its primed range results.
        let isolated_model = directory.path().join("ggml-tiny.en.bin");
        std::fs::hard_link(&model_path, &isolated_model)
            .or_else(|_| std::fs::copy(&model_path, &isolated_model).map(|_| ()))
            .expect("link or copy tiny.en into the temporary model path");
        request.model = Some(isolated_model.to_string_lossy().into_owned());
        let wav = directory.path().join("streaming-ranges.wav");
        // The source prefix is excluded by --offset-ms. Three JFK copies leave
        // two real decoder windows, partitioned into two contiguous ranges.
        let mut pcm = vec![0_i16; 16_016];
        for _ in 0..3 {
            pcm.extend(samples.iter().map(|sample| {
                (sample * 32_768.0)
                    .round()
                    .clamp(i16::MIN as f32, i16::MAX as f32) as i16
            }));
        }
        write_pcm16_mono_wav(&wav, 16_000, &pcm);
        // Ordinary backend calls keep only weak residency. Holding this Arc is
        // necessary for a later invocation to exercise the transcript cache.
        let held_model = NativeWhisperModel::load(&isolated_model).expect("load isolated tiny.en");
        let stream_once = || {
            let emitted = Mutex::new(Vec::new());
            let callback = |segment| emitted.lock().unwrap().push(segment);
            let result = run_streaming(
                &request,
                &wav,
                directory.path(),
                Duration::from_secs(120),
                None,
                &callback,
            )
            .expect("stream parallel ranges");
            (result, emitted.into_inner().unwrap())
        };
        let (initial, initial_segments) = stream_once();
        let batch = run(
            &request,
            &wav,
            directory.path(),
            Duration::from_secs(120),
            None,
        )
        .expect("batch parallel ranges");
        let (cached, cached_segments) = stream_once();
        assert!(!batch.segments.is_empty());
        assert!(batch.raw_output.get("streaming_emitted_segments").is_none());
        for (result, emitted) in [(&initial, &initial_segments), (&cached, &cached_segments)] {
            assert_eq!(result.raw_output["workers"].as_u64(), Some(2));
            assert_eq!(result.raw_output["ranges"].as_array().unwrap().len(), 2);
            assert_eq!(
                result.raw_output["streaming_emitted_segments"].as_u64(),
                Some(emitted.len() as u64)
            );
            assert_eq!(result.transcript, batch.transcript);
            assert_eq!(
                serde_json::to_value(emitted).unwrap(),
                serde_json::to_value(&result.segments).unwrap(),
                "every callback must equal its finalized projected segment"
            );
            assert_eq!(
                serde_json::to_value(&result.segments).unwrap(),
                serde_json::to_value(&batch.segments).unwrap(),
                "streaming must preserve the fixed-worker batch output"
            );
            assert!(
                emitted
                    .iter()
                    .all(|segment| segment.start_sec.is_some_and(|start| start >= 1.001))
            );
        }
        assert_eq!(
            cached.raw_output["encoder_execution"],
            json!([]),
            "primed range cache must perform no physical encoder calls"
        );
        drop(held_model);
    }

    #[test]
    fn gated_single_window_matches_whisper_cpp_native() {
        if !tiny_en_available() {
            eprintln!("SKIP gated_single_window: tiny.en model missing");
            return;
        }
        let wav = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/native/jfk.wav");
        let mut req = request();
        req.model = Some("tiny.en".to_owned());
        req.language = None;

        let engine = super::super::InsanelyFastNativeEngine;
        let result = crate::backend::Engine::run(
            &engine,
            &req,
            Path::new(wav),
            Path::new("."),
            Duration::from_secs(120),
            None,
        )
        .expect("e2e run");

        // jfk.wav is ~11 s => a single 30 s window. The single-window path runs
        // the SAME native engine over the SAME samples as whisper.cpp native, so
        // the transcript must match the shared reference exactly.
        assert_eq!(result.transcript.trim(), JFK_REFERENCE);
        assert_eq!(
            result.raw_output["engine"].as_str(),
            Some("insanely-fast-native")
        );
        assert_eq!(result.raw_output["parallel_windows"].as_u64(), Some(1));
        assert_eq!(result.raw_output["silence"].as_bool(), Some(false));
        assert!(result.segments.len() >= 2, "expected >= 2 segments");
    }

    /// Greedy `DecodeParams` matching what [`run`] builds (timestamps on,
    /// auto-detect language), with the given intra-op thread budget. The
    /// transcript cache is bypassed: these tests compare separate decodes.
    fn det_params(n_threads: usize) -> decode::DecodeParams {
        decode::DecodeParams {
            language: None,
            translate: false,
            timestamps: true,
            n_threads,
            max_text_ctx: None,
            bypass_transcript_cache: true,
            ..decode::DecodeParams::default()
        }
    }

    /// Decode `samples` with an explicit forced worker count (via batch_size),
    /// running the real contiguous-range path, and return the engine-level
    /// (merged, offset) outputs as plain text + segment bounds + (n_workers,
    /// n_windows). This exercises exactly the [`run`] partition/merge machinery.
    fn decode_with_workers(
        model: &NativeWhisperModel,
        samples: &[f32],
        batch_size: Option<usize>,
        total_threads: usize,
    ) -> (String, Vec<(f64, f64)>, usize, usize) {
        let win_count = n_windows(samples.len());
        let (n_workers, tpw) = plan_workers(win_count, batch_size, total_threads);
        let ranges = ranges_of(samples, n_workers);
        let params = det_params(tpw);
        let results = decode_ranges_parallel(
            model,
            RangeInput::Samples(samples),
            &ranges,
            &params,
            &params,
            None,
            None,
        )
        .expect("decode");
        let merged = merge_ranges(&results).expect("merge ranges");
        let text: String = merged
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        let bounds: Vec<(f64, f64)> = merged
            .segments
            .iter()
            .map(|s| (s.start_sec.unwrap_or(0.0), s.end_sec.unwrap_or(0.0)))
            .collect();
        (text, bounds, ranges.len(), win_count)
    }

    /// Direct sequential reference: one `transcribe_samples` over the whole clip
    /// (the byte-golden whisper.cpp-native path), rendered to the same
    /// (text, bounds) shape as [`decode_with_workers`].
    fn sequential_reference(
        model: &NativeWhisperModel,
        samples: &[f32],
        n_threads: usize,
    ) -> (String, Vec<(f64, f64)>) {
        let params = det_params(n_threads);
        let out = model
            .transcribe(samples, &params, &|| Ok(()))
            .expect("sequential decode");
        let text: String = out
            .segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        let bounds: Vec<(f64, f64)> = out
            .segments
            .iter()
            .map(|s| (s.start_sec.unwrap_or(0.0), s.end_sec.unwrap_or(0.0)))
            .collect();
        (text, bounds)
    }

    /// Word-diff rate between two transcripts: the symmetric word-multiset
    /// difference normalized by the larger word count (a coarse, order-agnostic
    /// divergence metric, matching the scale-baseline HOTSPOTS measure).
    fn word_diff_rate(a: &str, b: &str) -> f64 {
        use std::collections::HashMap;
        let count = |s: &str| {
            let mut m: HashMap<String, i64> = HashMap::new();
            for w in s.split_whitespace() {
                *m.entry(w.to_lowercase()).or_default() += 1;
            }
            m
        };
        let ma = count(a);
        let mb = count(b);
        let mut keys: std::collections::HashSet<&String> = ma.keys().collect();
        keys.extend(mb.keys());
        let diff: i64 = keys
            .iter()
            .map(|k| (ma.get(*k).copied().unwrap_or(0) - mb.get(*k).copied().unwrap_or(0)).abs())
            .sum();
        let total = a
            .split_whitespace()
            .count()
            .max(b.split_whitespace().count());
        if total == 0 {
            0.0
        } else {
            diff as f64 / total as f64
        }
    }

    /// jfk concatenated 3× (~33 s => 2 windows) — the fixed multi-window fixture.
    fn jfk3x_samples() -> Option<Vec<f32>> {
        let samples = load_jfk_samples()?;
        let mut long = Vec::with_capacity(samples.len() * 3);
        for _ in 0..3 {
            long.extend_from_slice(&samples);
        }
        Some(long)
    }

    #[test]
    fn gated_one_worker_equals_sequential_byte_exact() {
        // NEW CONTRACT: with a single worker there is exactly one range spanning
        // the whole clip, so the IF path degenerates to one `transcribe_samples`
        // call — byte-identical to the sequential whisper.cpp-native path.
        let Some(model) = load_tiny_en() else {
            eprintln!("SKIP gated_one_worker_equals_sequential: tiny.en model missing");
            return;
        };
        let Some(long) = jfk3x_samples() else {
            eprintln!("SKIP gated_one_worker_equals_sequential: jfk.wav missing");
            return;
        };

        // Force 1 worker (batch_size 1).
        let (text_if1, bounds_if1, n_workers, win_count) =
            decode_with_workers(&model, &long, Some(1), 8);
        assert_eq!(n_workers, 1, "batch_size 1 forces a single worker/range");
        assert!(win_count >= 2, "expected >= 2 windows for ~33s audio");

        let (text_seq, bounds_seq) = sequential_reference(&model, &long, 8);

        assert_eq!(
            text_if1, text_seq,
            "1-worker IF transcript must equal sequential exactly"
        );
        assert_eq!(
            bounds_if1, bounds_seq,
            "1-worker IF timestamps must equal sequential exactly"
        );
        // The whole-clip sequential decode covers both internal 30 s windows:
        // its last segment ends past 30 s.
        assert!(
            bounds_seq.last().is_some_and(|&(_, e)| e >= 30.0 - 1e-6),
            "expected the decode to cover past 30 s: {bounds_seq:?}"
        );
    }

    #[test]
    fn gated_fixed_count_deterministic() {
        // NEW CONTRACT: output varies WITH worker count by design, but is
        // deterministic FOR A FIXED count — re-running the 2-worker partition
        // yields byte-identical text and timestamps.
        let Some(model) = load_tiny_en() else {
            eprintln!("SKIP gated_fixed_count_deterministic: tiny.en model missing");
            return;
        };
        let Some(long) = jfk3x_samples() else {
            eprintln!("SKIP gated_fixed_count_deterministic: jfk.wav missing");
            return;
        };

        // batch_size 8 with a 16-thread budget => headroom 16/5 = 3, capped to
        // the 2 windows => 2 workers (one seam) for this 2-window clip.
        let (text_a, bounds_a, workers_a, _) = decode_with_workers(&model, &long, Some(8), 16);
        let (text_b, bounds_b, workers_b, _) = decode_with_workers(&model, &long, Some(8), 16);
        assert_eq!(workers_a, 2, "expected 2 workers for the 2-window fixture");
        assert_eq!(workers_a, workers_b);
        assert_eq!(text_a, text_b, "fixed worker count must be deterministic");
        assert_eq!(bounds_a, bounds_b, "fixed worker count timestamps stable");

        // Timestamps monotonic non-decreasing across the seam.
        let mut prev_end = -1.0f64;
        for (start, end) in &bounds_a {
            assert!(
                *start + 1e-6 >= prev_end - 1e-6,
                "segment start {start} must not precede previous end {prev_end}"
            );
            assert!(*end + 1e-6 >= *start, "segment end {end} >= start {start}");
            prev_end = *end;
        }
        let second = sample_sec(ranges_of(&long, 2)[1].start);
        assert!(
            bounds_a.iter().any(|&(start, _)| start >= second),
            "expected segments in the second range ({second} s on): {bounds_a:?}"
        );
    }

    #[test]
    fn gated_word_diff_vs_sequential_bounded() {
        // The N-worker word-diff vs sequential is bounded (contiguous ranges + real
        // per-range decode keep seams rare; was 67% with the old hard-window
        // round-robin design).
        //
        // BOUND NOTE (2026-07-24, WhiteCreek): the jfk3x fixture is a WORST CASE for
        // this metric — three IDENTICAL jfk tiles where the 3rd spans the 30s window
        // boundary. Two things inflate the diff here that do NOT occur on real audio:
        // (a) the tiled-identical content makes the greedy decoder REPEAT, and the
        //     range-slice (2-worker) vs continuous (sequential) windowing diverge in
        //     HOW they repeat — an inherent range-boundary effect, NOT a streaming
        //     defect (verified: jfk's last 3s decodes correctly standalone, "ask what
        //     you can do for your country" — range1 does not hallucinate);
        // (b) historically the sequential baseline also DROPPED the tail (bd-r0qd),
        //     now fixed default-on (cf41f54).
        // Net measured on this worst-case fixture: ~17%. Bounded at 25% here (real
        // audio is far lower); a proper tightening needs a NON-tiled multi-window
        // fixture. See docs/NEGATIVE_EVIDENCE.md + project_native_request_param_wiring.
        let Some(model) = load_tiny_en() else {
            eprintln!("SKIP gated_word_diff_vs_sequential: tiny.en model missing");
            return;
        };
        let Some(long) = jfk3x_samples() else {
            eprintln!("SKIP gated_word_diff_vs_sequential: jfk.wav missing");
            return;
        };

        let (text_par, _, workers, _) = decode_with_workers(&model, &long, Some(8), 16);
        assert_eq!(workers, 2, "expected the 2-worker partition");
        let (text_seq, _) = sequential_reference(&model, &long, 16);

        let rate = word_diff_rate(&text_par, &text_seq);
        assert!(
            rate < 0.25,
            "2-worker word-diff vs sequential must be < 25% on the worst-case \
             tiled fixture, got {:.1}% (par={text_par:?} seq={text_seq:?})",
            rate * 100.0
        );

        // The signature word still recurs in the parallel output.
        assert!(
            text_par.to_lowercase().matches("country").count() >= 2,
            "expected the repeated sentence at least twice: {text_par}"
        );
    }
}
