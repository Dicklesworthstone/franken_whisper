# Native-Engine Replacement Contract

## Purpose

This document defines the executable contract that every native Rust engine implementation must satisfy before it can replace a subprocess bridge adapter in production. It covers trait compliance, conformance invariants, shadow-run comparison methodology, rollout gates, and deterministic fallback policy.

This contract is referenced by: bd-1rj.9 (whisper.cpp), bd-1rj.10 (insanely-fast), bd-1rj.11 (diarization), bd-3pf.18 (cross-engine conformance comparator).

## 1. Engine Trait Compliance

Every native engine must implement the `Engine` trait (`src/backend/mod.rs`):

| Method | Requirement |
|---|---|
| `name()` | Stable human-readable identifier. Must be distinct from the bridge adapter it replaces (e.g. `"whisper.cpp-native"` vs `"whisper.cpp"`). |
| `kind()` | Returns the **same** `BackendKind` variant as the bridge adapter it replaces. |
| `capabilities()` | Must declare at least the capabilities the bridge adapter declares. May declare additional capabilities. |
| `is_available()` | Must return `true` when the engine's compiled-in dependencies are functional. Must not shell out to check external binaries. |
| `run()` | Produces a `TranscriptionResult` satisfying all invariants in `docs/engine_compatibility_spec.md`. |

### 1.1 StreamingEngine (optional)

Native engines that support incremental segment delivery implement `StreamingEngine`.
The native whisper.cpp and insanely-fast adapters deliver completed decode
windows while later windows are still being processed. The external whisper.cpp
adapter implements
the same callback interface by replaying its completed batch result; its callback
interface alone does not establish incremental inference. Implementations must:

- Deliver segments in monotonic timestamp order.
- Never deliver a segment that later changes (no retraction).
- Call `on_segment` for each segment before `run_streaming` returns the final result.
- The final `TranscriptionResult` must contain the union of all streamed segments.

The native callback runs on the decode thread after timestamp and requested word
projection. Timestamps include `--offset-ms`. A subtitle group that could still
grow across a window boundary is held until it is complete. A transcript-cache
hit replays the cached segments exactly once; an uncached run must not replay its
already delivered segments at completion. Callback cancellation and projection
errors stop decoding before another window is accepted.

Native insanely-fast decodes one contiguous range per worker. The ranges are
equally long, except that each cut moves to the quietest moment within 2 s, so
that it rarely falls inside a word (bd-mqe2); `raw_output.ranges` lists them in
seconds. Workers may finish out of order, but callbacks publish only the completed
source-ordered prefix. Later ranges buffer their windows without waiting for an
earlier worker; the shared compute pool must remain free to schedule that worker.
One projection state spans every range, so word timings, interpolation fallback,
and unfinished subtitle groups match the final merged result. A range's local
timestamps receive its range offset before the requested source offset. A failed
worker stops the attempt; previously delivered segments remain provisional.

#### Pipeline previews

`FrankenWhisperEngine::transcribe_with_stream` and ordinary `fw robot run`
forward backend callbacks through the existing sequenced stage-event channel.
They emit `event: "stage"`, `stage: "backend"`, `code: "transcript.partial"`.
The payload contains `text`, `start_sec`, `end_sec`, `confidence`, and `speaker`,
plus zero-based `attempt` and `segment_index`, `backend`, `implementation`, and
`provisional: true`. Payload `run_id`, `seq`, and `ts` match the outer envelope.
Native whisper.cpp and insanely-fast emit these previews between decode windows;
native whisper-diarization emits the ASR text before whole-clip speaker
assignment, with `speaker: null`. Its preview subtitle groups may differ from
the final speaker-separated groups. That pipeline-only path does not change the
public `StreamingEngine` contract: `WhisperDiarizationNativeEngine::run_streaming`
still delivers the final labeled segments after whole-clip processing and
reports `supports_streaming: false`. Bridge adapters emit previews after their
batch result is available.

The native diarization progress path records `streaming_preview_segments` and
`streaming_preview_kind: "asr_before_diarization"` in `raw_output`. This is the
number of provisional ASR segments, which need not equal the final labeled
segment count; it is separate from `streaming_emitted_segments` used by the
exact-final-segment streaming APIs. Silence and language-only requests produce
no text previews.

A failed attempt that emitted previews publishes `transcript.reset` before a
fallback can publish another attempt. Its payload identifies the discarded
`attempt`, `backend`, `implementation`, `discarded_segments`, and the stable
`FW-*` error code in `reason`. Consumers clear that attempt's preview before
accepting the next attempt. Successful previews are still provisional: later
alignment, punctuation, confidence normalization, and diarization stages may
change the final presentation. `run_complete` is the sole final transcript
authority, and `run_error` must never be interpreted as successful completion.

The plain `transcribe` API does not request or retain these previews. Successful
streaming runs persist them with their original event order and final report.
This uses one model and does not enable the separate `--speculative` fast/quality
pipeline or the `robot listen` microphone lifecycle.

### 1.2 Naming Convention

Native engine names follow the pattern `"<backend>-native"` (e.g. `"whisper.cpp-native"`, `"insanely-fast-native"`). The bridge adapter retains the undecorated name (e.g. `"whisper.cpp"`). This allows shadow-run comparison to distinguish engine identity in `ReplayEnvelope.backend_identity`.

### 1.3 Model File Formats

Explicit model paths and short names use the same supported GGML header formats
for native routing, capability probes, and resident/streamed parsing:

| Model base `ftype` | Format |
|---|---|
| 0, 1 | f32, f16 |
| 2, 3 | Q4_0, Q4_1 |
| 7, 8, 9 | Q8_0, Q5_0, Q5_1 |
| 10, 11, 12, 13, 14 | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K |

The nonnegative quantization-version prefix (`version * 1000 + base`) is stripped
before this check, matching whisper.cpp's model-type handling. Negative headers
and unsupported base formats are rejected. Model file types and per-tensor
GGML_TYPE values are different enums: Q8_0, for example, uses model base 7 and
tensor type 8. Every tensor still passes its own dtype, shape, and payload-length
validation. A header-only availability probe does not certify a complete model.

Desktop inference can expand quantized file weights to f32. Accepting a compressed
file does not establish lower resident memory, faster decoding, or equivalent
transcripts; those require model-specific measurements. The default package
remains the authenticated f16 release. This format integration does not promote
the separate calibrated AWQ artifact roadmap or the opt-in encoder int8 policy.

### 1.4 Long-recording native input

The native whisper.cpp, whisper-diarization ASR, and insanely-fast adapters
admit the selected normalized WAV span before allocating PCM. Inputs through
the existing 16 MiB transcript-cache sample ceiling retain the resident path.
Larger inputs use a seekable PCM source and a temporary mel file, with bounded
PCM/conversion blocks and one requested encoder window at a time. Speculative
prefetch and independent decoder workers retain their existing concurrency
budgets. Source spans share a validated open descriptor, serialize absolute
reads, and reject observed file-size or modification-time changes.

The frontend computes the same reflection, FFT, filter projection, and global
mel maximum as the resident path. It stores raw frame-major values and applies
the global clamp and normalization when reading an encoder window. A late loud
passage therefore still affects earlier quiet frames. Decoder prompts, seek
continuation, word timestamps, and callbacks use the same decode implementation.
Language-only requests also preserve whole-span normalization. Insanely-fast
keeps its established per-worker ranges and separate normalization at those
range boundaries; requested excerpt offsets are applied exactly once.

Each spool requires `4 * n_mel * (floor(n_samples / 160) + 3000)` bytes in the
operating system's temporary directory. Insanely-fast creates one spool per
worker range. The temporary file closes on success, cancellation, or error;
I/O failure does not trigger a whole-recording allocation fallback. A temporary
directory on tmpfs still consumes host memory. Long-source requests bypass the
PCM-retaining transcript cache, including individually small worker ranges;
short whole-file requests keep their existing cache behavior.

This bounds PCM and mel working buffers independently of recording duration.
It does not bound model weights, accumulated transcript output, recording-wide
analysis metadata, or model stages such as alignment and diarization.

The default built-in normalizer also avoids full-recording waveform vectors.
It keeps the current decoded mono packet, one preceding interpolation sample,
and an 8,192-sample output batch. Absolute output indices preserve the existing
resampling arithmetic across packet boundaries; EOF length, clipping, and
PCM16 quantization remain identical to batch normalization. The codec controls
its own packet allocations. Normalized output is staged beside the destination
and published after successful finalization and the cancellation fence, so
pre-publication failures preserve an existing destination and input/output
path collisions do not truncate the source. Successful publication is the
normalizer's commit point; subsequent cancellation belongs to the next stage.
Standard RIFF size overflow is rejected before writing an invalid batch. The external ffmpeg fallback and
explicit WAV pass-through policy retain their existing behavior.

Native acoustic and ECAPA diarization also use the opened WAV as a bounded
PCM source. Hashing covers the exact complete container on the same descriptor
with a 64 KiB buffer; acoustic feature extraction reads 8,192 samples per block.
The shared resident/source implementation preserves acoustic frame arithmetic,
speaker supervision, clustering, report identity, and transcript projection.
ECAPA reads only its existing discovery and validation windows, each capped at
48,000 samples, with unchanged padding and evidence weights. A final descriptor
check after clustering rejects an input that changed before report publication.
These bounds apply to waveform access; tracklets, clustering state, and output
keep their existing resource contracts. Sortformer, source separation, and
browser resident input remain separate paths.

### 1.5 Learned voice detection and speech-region decoding

`--vad --vad-model PATH` selects the native 16 kHz Silero graph when `PATH`
contains the official safetensors tensor layout. The reference is
[`snakers4/silero-vad` at `446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4`](https://github.com/snakers4/silero-vad/tree/446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4).
The [official `silero_vad_16k.safetensors` file](https://raw.githubusercontent.com/snakers4/silero-vad/446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4/src/silero_vad/data/silero_vad_16k.safetensors)
has SHA-256
`64cf7fecff23d5f1c4053940a94290b21959efae78b32b6e535f69758591797d`.
Acquisition is explicit; inference never downloads a model. The loader validates
the complete tensor census, shapes, F32 dtype, finite values, regular-file
identity, and an 8 MiB size limit, then records the supplied model's hash. The
reference checksum identifies the validated upstream artifact; the loader also
admits compatible explicitly supplied weights rather than enforcing that hash.

Inference uses the existing native neural kernels and FrankenTorch primitives:
learned STFT, four convolutions, a 128-unit LSTM, and a sigmoid posterior. Each
step reads 512 PCM samples and carries 64 context samples plus recurrent state.
The final partial frame is zero-padded. State belongs to one recording and
advances only after the frame and its cancellation checkpoint succeed. PCM
and inference working buffers are bounded; interval metadata grows with the
number of detected speech regions.

`--vad-threshold` is a finite speech probability in `[0, 1]`, defaulting to
`0.5`. Segmentation applies the upstream hysteresis, minimum speech/silence
durations, maximum-duration silence splitting, and padding. Defaults are
250 ms minimum speech, 2,000 ms minimum silence, 30 ms padding, and no maximum
duration. Only the minimum silence differs from upstream, whose 100 ms would
hand Whisper clips too short to recognize reliably (bd-ufjo). A probability
threshold without a native model fails explicitly; it is never reinterpreted
as RMS amplitude. Nonzero `samples_overlap` is unsupported. Plain `--vad` keeps
the existing energy detector and silence-skip policy. Invalid explicit weights
or failed inference never fall back to energy.

The learned detector examines the normalized source. Native ASR then intersects
its intervals with the requested excerpt and decodes each remaining nonempty
interval in order. Adjacent maximum-duration splits stay separate. Reads use
the original WAV with absolute `offset_ms` and positive `duration_ms`; audio is
not concatenated. Segment timestamps, decoder windows, recovery gaps, word-unit
plans, and TinyDiarize boundaries keep the source timebase. The first interval
with a model-backed language result establishes the reported language for later
automatic requests. An English-only checkpoint reports English when it emits
text, including when the request supplied another valid source-language hint.
Empty excerpts can repeat a request hint even when the model was loaded. Native
transcription results mark this case with `language_from_inference: false` so
the hint cannot pin or overwrite the language of a later speech interval.
Language-only requests independently detect the first selected voiced interval.

Decoder context resets at each interval. The aggregate records this policy,
the exact selected/executed intervals, each region's native diagnostics,
projection evidence, retry counts, and model/runtime identity. This opt-in
policy can change recognition compared with whole-recording decoding. Numerical
VAD conformance does not certify downstream WER, speaker quality, or speed.

One native backend, one loaded model and one timeout/cancellation scope own the
complete request. The default timeout counts every interval as at least one
30-second decoder window.
When an observer is present, accepted decoder windows emit provisional ASR
segments while each selected speech interval is still running. Preview times
use the source clock. Completing an interval does not publish a second copy.
A failed interval, a final source-validation failure, or a timeout during
policy completion retracts the full preview prefix, including segments already
delivered from the failing interval. The source's
container hash is bound to normalization and VAD, checked again before ASR,
and rechecked through the current path after decoding, alongside the original
descriptor's snapshot. Replacing a waveform through native DTLN clears old VAD
state and reruns the selected detector against the replacement hash before
downstream stages can consume it.

The native whisper-diarization adapter's per-region heuristic speaker labels
are discarded before preview/merge. Text-producing requests using that adapter
require a planned, enabled common Diarize stage so identities are assigned once
over the source; language-only requests do not require speaker assignment.
Other native ASR adapters leave common speaker assignment to the same stage.
Locally detected speech regions require native ASR and currently reject the
separate speculative pipeline. Custom pipelines that skip the VAD stage cannot
silently pass unconsumed VAD controls into a native runner.

Legacy whisper.cpp VAD remains available through explicit
`FRANKEN_WHISPER_NATIVE_EXECUTION=0` and `--backend whisper-cpp`, with its GGML
model and controls forwarded to that external runner. Local energy detection
does not preempt that model. A failed bridge cannot recover through native ASR
while discarding unconsumed VAD controls; a safetensors selection is always
treated as a local-model request.

## Native DTLN source separation

With DTLN weights configured, native source separation reads normalized PCM in
8,192-sample batches. The recurrent model carries its state across batches and
writes each completed hop to a temporary WAV. The stage publishes the file
after the final overlap, PCM quantization, and cancellation check. Input RMS
includes the unframed tail. Output duration follows the last complete 512-sample
frame with a 128-sample hop. The Sortformer duration limit applies to its own
model admission.

## 2. Conformance Invariants

All invariants from `docs/engine_compatibility_spec.md` apply. Key enforcement points:

### 2.1 Segment Invariants (runtime)

Validated by `conformance::validate_segment_invariants()` in the orchestrator after the backend stage:

| Invariant | Threshold |
|---|---|
| Timestamp ordering | `end_sec >= start_sec - 1e-6` |
| Monotonicity (non-overlap) | `start_sec >= prev_end_sec - 1e-6` (default policy) |
| Confidence range | `0.0 <= confidence <= 1.0` (when present) |
| Speaker label | Non-empty after trim (when present) |

Violation triggers `backend.contract_violation` event and fails closed.

### 2.2 Cross-Engine Tolerance (shadow-run)

Validated by `conformance::compare_segments_with_tolerance()`:

| Metric | Tolerance |
|---|---|
| Timestamp drift | `CANONICAL_TIMESTAMP_TOLERANCE_SEC` (50ms, `src/conformance.rs`) |
| Text parity | Exact match (default). Normalized comparison for stochastic paths. |
| Speaker labels | Inexact match by default (`require_speaker_exact = false`). |
| Segment count | Must match (length_mismatch = false). |

### 2.3 Replay Determinism

Each run produces a `ReplayEnvelope` with SHA-256 hashes. For deterministic engines:
- Same input WAV + same engine version must produce identical `output_payload_hash`.
- The `backend_identity` and `backend_version` must be stable across runs.

## 3. Conformance Corpus

### 3.1 Corpus Structure

Golden corpus fixtures live in `tests/fixtures/conformance/corpus/`. Each fixture is a JSON file:

```json
{
  "name": "golden_short_utterance_bridge_cross_engine",
  "tags": ["short_utterance", "bridge"],
  "tolerance": {
    "timestamp_tolerance_sec": 0.05,
    "require_text_exact": true,
    "require_speaker_exact": false
  },
  "pair_drift_caps": {
    "max_timestamp_violations": 0,
    "max_text_mismatches": 0,
    "max_speaker_mismatches": 0,
    "allow_length_mismatch": false
  },
  "canonical": [ ... ],
  "engines": [
    {
      "engine": "whisper_cpp_bridge_short_utterance",
      "format": "json_payload",
      "artifact": "tests/fixtures/golden/whisper_cpp_short_utterance_output.json",
      "expect_within_tolerance": true
    },
    {
      "engine": "insanely_fast_bridge_short_utterance",
      "format": "json_payload",
      "artifact": "tests/fixtures/golden/insanely_fast_short_utterance_output.json",
      "expect_within_tolerance": true
    },
    {
      "engine": "whisper_diarization_bridge_short_utterance",
      "format": "diarization_srt",
      "artifact": "tests/fixtures/golden/diarization_short_utterance_output.srt",
      "expect_within_tolerance": true
    }
  ]
}
```

### 3.2 Minimum Corpus Coverage

Before a native engine can replace its bridge adapter, the executable harness
must satisfy all of these gates:

| Gate | Requirement | Enforcement |
|---|---|---|
| Corpus size | `>= 10` fixtures | `MIN_CORPUS_FIXTURES` in `tests/conformance_harness.rs` |
| Scenario tags | Must include `long_form`, `multilingual`, `multi_speaker_overlap`, `silence_heavy`, `noisy_environment`, `code_switching`, `short_utterance`, `variable_volume_overlap` | `REQUIRED_CORPUS_TAGS` in `tests/conformance_harness.rs` |
| Backend-family presence | For each family (`whisper_cpp`, `insanely_fast`, `whisper_diarization`), at least one bridge + one native engine fixture must be present | `per_backend_family_coverage` gate summary |
| Pairwise drift caps | Every engine pair must remain within per-fixture `pair_drift_caps` | `pair_report_within_caps` gate check |

Harness outputs a machine-readable gate summary in:

`target/conformance/bridge_native_conformance_bundle.json`

### 3.3 Canonical Segments

Each fixture defines `canonical` segments as the ground-truth reference. This is typically derived from the bridge adapter's output on a fixed engine version, manually verified for correctness.

## 4. Shadow-Run Comparison

### 4.1 Shadow-Run Architecture

A shadow run executes both the bridge adapter and native engine on the same input, then compares results. The orchestrator supports this via `execute_with_order`:

1. Primary engine produces the production result.
2. Shadow engine runs in parallel (or sequentially if resource-constrained).
3. Results are compared using `compare_segments_with_tolerance()` and `compare_replay_envelopes()`.
4. Comparison report is logged as evidence (not user-facing).

### 4.2 Comparison Metrics

Each shadow-run comparison produces:

| Metric | Source | Threshold |
|---|---|---|
| `segment_count_match` | `SegmentComparisonReport.length_mismatch` | Must be false |
| `text_mismatch_ratio` | `text_mismatches / expected_segments` | Must be 0.0 for deterministic paths |
| `timestamp_violation_ratio` | `timestamp_violations / expected_segments` | Must be 0.0 |
| `speaker_mismatch_ratio` | `speaker_mismatches / expected_segments` | Informational (not a gate) |
| `output_hash_match` | `ReplayComparisonReport.output_hash_match` | Informational for cross-engine |
| `within_tolerance` | `SegmentComparisonReport.within_tolerance()` | Must be true |

### 4.3 Shadow-Run CI Gate

The CI gate (bd-3pf.18) runs shadow comparisons on the full conformance corpus:

- All `within_tolerance()` must return `true`.
- Zero text mismatches across all fixtures.
- Zero timestamp violations across all fixtures.
- Results logged to `shadow_run_report.json` artifact.

## 5. Rollout Gates

### 5.1 Pre-Rollout Checklist

A native engine may replace its bridge adapter only when ALL gates pass:

| # | Gate | Enforcement |
|---|---|---|
| 1 | Engine trait compiles and passes type checks | `cargo check` |
| 2 | `is_available()` returns true in CI environment | Unit test |
| 3 | All conformance corpus fixtures pass `within_tolerance()` | `tests/conformance_harness.rs` |
| 4 | Shadow-run CI gate passes on full corpus | bd-3pf.18 CI job |
| 5 | Replay determinism: same-input same-engine produces identical output hash across 3 runs | `tests/replay_envelope.rs` |
| 6 | No clippy warnings (`cargo clippy --all-targets -- -D warnings`) | CI |
| 7 | Benchmark regression: native engine latency within 120% of bridge adapter baseline | `cargo bench` |
| 8 | Capabilities superset: native declares >= bridge adapter capabilities | Unit test |
| 9 | Cancellation compliance: `CancellationToken::checkpoint()` honored mid-execution | Integration test |
| 10 | Streaming parity (if applicable): segment delivery order matches bridge adapter | Streaming harness test |
| 11 | Corpus breadth gate: minimum fixture count + required scenario tags | `gate_summary` in conformance artifact |
| 12 | Engine-coverage gate: bridge/native observed for every backend family | `gate_summary.per_backend_family_coverage` |
| 13 | Pairwise drift-cap gate: no pair exceeds fixture-declared cap thresholds | `gate_summary.pairwise_drift_caps_ok` |

### 5.1.1 Compatibility-envelope gate mapping

The parity envelope from `docs/engine_compatibility_spec.md` is enforced with
the following release-gate mapping:

| Envelope axis | Required result | Verification |
|---|---|---|
| Text parity | `length_mismatch == false` and `text_mismatches == 0` | `cargo test --test conformance_harness` |
| Timestamp tolerance | `timestamp_violations == 0` under canonical 50ms tolerance (unless fixture override) | `cargo test --test conformance_harness` |
| Speaker stability | Pairwise `speaker_mismatches` within fixture caps (`pair_drift_caps`) | `cargo test --test conformance_harness` |
| Confidence comparability | All confidence values finite and in `[0,1]` (or `None`) | `cargo test --lib -- conformance::tests::rejects_confidence_` |
| Replay determinism linkage | Replay envelope fields present and drift-comparable | `cargo test --test replay_envelope` |

Native promotion claims must cite these concrete checks and their latest
passing run.

### 5.2 Rollout Stages

```
Stage 0: Native engine exists, shadow-run comparison available
         → BackendKind dispatch still routes to bridge adapter
         → Shadow results logged as evidence only

Stage 1: Shadow-run CI gate enabled and green for 1 week
         → All conformance corpus fixtures pass
         → Native engine registered in all_engines() but not in auto_priority()

Stage 2: Native engine added to auto_priority() behind bridge adapter
         → Only used when bridge adapter is unavailable
         → Fallback path validated in CI

Stage 3: Native engine promoted to primary in auto_priority()
         → Bridge adapter becomes fallback
         → Shadow-run comparison continues (now bridge shadows native)

Stage 4: Bridge adapter deprecated
         → Removed from auto_priority()
         → Kept in codebase for regression comparison
         → is_available() may return false (binary not shipped)
```

### 5.2.1 Runtime rollout selector

`evaluate_backend_selection()` reads `FRANKEN_WHISPER_NATIVE_ROLLOUT_STAGE` (`src/conformance.rs` `NativeEngineRolloutStage`):
- `shadow`/`0`
- `validated`/`1`
- `fallback`/`2`
- `primary`/`3`
- `sole`/`4`

Routing-order behavior:
- `shadow`, `validated`, `fallback`: force static `auto_priority()` ordering.
- `primary`, `sole`: allow adaptive recommended order.

Execution behavior is controlled by both:
- `FRANKEN_WHISPER_NATIVE_ROLLOUT_STAGE`
- `FRANKEN_WHISPER_NATIVE_EXECUTION`

Current deterministic execution policy:
- Native execution disabled (default): bridge adapters execute for all rollout stages.
- Native execution enabled + `primary`: native preferred, bridge fallback on native failure.
- Native execution enabled + `sole`: native only (fail closed if unavailable).

The routing evidence payload includes:
- `native_rollout_stage`
- `native_rollout_forced_static_order`

### 5.3 Rollback Trigger

Immediate rollback to previous stage if any of:
- Conformance corpus regression (any fixture moves from pass to fail).
- Production `backend.contract_violation` event from native engine.
- Replay determinism failure (same input produces different output hashes across runs).
- Latency regression > 150% of bridge adapter baseline on any corpus fixture.

## 6. Fallback Policy

### 6.1 Deterministic Fallback

When a native engine is primary but fails, the orchestrator falls back deterministically:

1. Native engine `run()` returns `Err` → try next engine in `auto_priority()` order.
2. Native engine `run()` returns `Ok` but `validate_segment_invariants()` fails → log `backend.contract_violation`, try next engine.
3. All engines exhausted → return `BackendUnavailable` error with collected failure reasons.

### 6.2 Fallback Evidence

Every fallback event is recorded as:
- `backend.fallback` event in the run event log.
- Evidence values: `{primary_engine, fallback_engine, fallback_reason, attempt_count}`.
- Routing evidence ledger entry (if adaptive routing enabled).

### 6.3 No Silent Degradation

The fallback policy is fail-closed, not fail-open:
- A native engine that passes `is_available()` but produces invalid output is a contract violation, not a silent degradation.
- Contract violations increment the adaptive routing calibration penalty for that engine.
- After `ADAPTIVE_FALLBACK_BRIER_THRESHOLD` (0.35) consecutive poor scores, the engine is deprioritized in routing.

### 6.4 Per-request whisper.cpp decoding controls (bd-6goy)

The native backends map the whisper.cpp decoding flags onto
`DecodeParams` per request (`backend::apply_native_decode_controls`). A
request that passes none of them decodes byte-identically to the default
(greedy, no ladder, whisper.cpp thresholds):

| Flag | Native effect |
|---|---|
| `--beam-size N` | beam search on temperature-0 windows (clamped to 1..8) |
| `--temperature T` | first-pass temperature for each window (default 0). A positive value samples deterministically and keeps the best of N candidates (default 5), including with `--no-fallback`. |
| `--best-of N`, `--temperature-increment X`, `--entropy-threshold X`, `--logprob-threshold X` | enable the quality-gated temperature-fallback ladder for this run, with these values. A retry samples at `T + k * X` up to 1.0. An increment of 0 disables retries. |
| `--no-fallback` | disables the quality-gated ladder, and the retry of a nearly empty window below, while preserving the requested first-pass temperature and candidate count |
| `--no-speech-threshold X` | moves the silent-window gate only |
| `--audio-ctx N` (N > 0) | fixed encoder context (`AudioCtxPolicy::fixed`); 0 = full window |
| `--max-segment-length N` | whisper.cpp `-ml N` when no explicit word-timestamp params are given: 1 = one word per segment, N > 1 = segments of at most N characters regrouped at word boundaries (like `-ml N -sow`). Native engines share attention-DTW projection, with explicitly tagged interpolation when no DTW observations are available. Streaming keeps unfinished groups across window and worker boundaries. |
| `--detect-language-only` | every native backend returns the detected language and its top-10 posterior with no transcript; downstream speaker stages skip |
| `--prompt TEXT` | seeds the first window's carried context (insanely-fast-native: the first range); a window it leaves silent, unfinished or nearly empty is decoded again without it (DISC-028) |
| `--carry-initial-prompt` | `DecodeParams::carry_initial_prompt`: the prompt's last `max(1, ctx - 1)` tokens prefix every window's carried prompt (whisper.cpp `prompt_past0`) and, with `--max-context`, the rolling decoded context fills the rest; the short-tail clear drops both |
| `--max-context N` (N ≠ 0) | `DecodeParams::max_context`: each window also sees up to N tokens decoded before it, timestamps included; off by default (DISC-027), and `0` drops the prompt too |
| `--timestamp-level word` | one segment per word on whisper.cpp-native and insanely-fast-native; the diarization backend keeps engine segments and warns |

`FW_TEMP_FALLBACK` / `FW_TEMP_BEST_OF` / `FW_BEAM_SIZE` remain the process-wide
operator hatches (`FW_TEMP_FALLBACK` only applies when the request makes no
explicit choice). With neither, one kind of window is still decoded again
(DISC-029): a greedy one with timestamps and no prompt that writes less than a
token a second over 5 s or more and fails the ladder's quality gate. It gets the
ladder's temperatures up to 0.5, and keeps its first text if no retry passes the
gate. `FW_RETRY_FAILED_WINDOW=0` turns this off as well. Native `--suppress-regex` uses Rust regex syntax and matches
the complete byte sequence of each text token, including leading spaces.
For example, `' ?[0-9]+'` suppresses a token consisting of digits with an
optional leading space. It operates on individual model tokens, so several
allowed tokens can still spell the same text. Invalid patterns return a
request error. Control and timestamp tokens keep their structural roles.
`--word-threshold` is reported as an unsupported native option. The CLI rejects non-finite thresholds, a negative
`--temperature`, a `--temperature-increment` outside [0, 1], and `--best-of 0`.

Attention-DTW word output uses Unicode-complete token groups for Chinese
(`zh`), Japanese (`ja`), Thai (`th`), Lao (`lo`), Myanmar (`my`), and Cantonese
(`yue`), following Whisper's language selection. A group can contain several
Unicode scalars from one BPE token or several byte-fragment tokens that complete
one scalar. Each group takes its first token's alignment time, and closing
punctuation attaches to the preceding group. These units describe decoder-token
alignment and can cover part of a lexical word. Translation to English uses
English space-prefix grouping regardless of the detected source language.

Subtitle grouping and speaker-change regrouping retain source whitespace and
adjacent Unicode units within each engine segment. Separate engine segments
use the established single-space separator. Batch and incremental projection
share the same grouping, including groups carried across decode windows.
Canonical normalization enforces positive, ordered intervals inside the parent
segment. Opt-in live word grain accepts these same complete UTF-8 groups for
AlignAtt and LocalAgreement. DTW geometry and exact text matching still
guard every committed word; AlignAtt additionally requires contiguous safe attention
taps. The final group remains mutable. Missing or malformed alignment retains
the segment fallback. A whitespace boundary in the current transcript still
requires a complete word in the comparison prefix, including English output
translated from a source language that ordinarily uses adjacent units.

The live policy returns `continuation_separator` for a committed prefix with a
held tail. Its string contains the exact intervening source whitespace; an
empty string proves adjacency. Hosts save it until the next nonempty commit
from that utterance, including the endpoint flush. Empty held steps leave the
saved separator intact, and a new utterance starts with the usual segment
separator. CLI delta bytes, decoder prompts, stored live histories, and Apple
committed snapshots preserve this boundary. The units can still cover only part
of a lexical word or grapheme; Apple keyboard delivery therefore tracks UTF-8
byte offsets rather than assuming every commit increases a grapheme count.

### 6.5 Cancellation of parallel inference

Beam-search survivors and speculative next-window encodes share the caller's
cancellation checkpoint. CPU transformer layer boundaries remain cancellable
in these paths, including when work runs on the compute pool. A failed
prefetch delivers its typed error and stops before accepting another window;
the decode loop propagates that error instead of retrying it inline. Scoped
workers finish before the transcription call returns.

Individual compute kernels and already-submitted GPU work still complete
before their next checkpoint. Model-free tests exercise cancellation inside
the real synthetic encoder and decoder layer stacks, and compare successful
prefetched output bit-for-bit with the inline encoder.

## 7. Implementation Guidance

### 7.1 File Organization

```
src/backend/
  mod.rs                    # Engine trait, dispatch, routing
  whisper_cpp.rs            # Bridge adapter (existing)
  whisper_cpp_native.rs     # Native engine (new, bd-1rj.9)
  insanely_fast.rs          # Bridge adapter (existing)
  insanely_fast_native.rs   # Native engine (new, bd-1rj.10)
  whisper_diarization.rs    # Bridge adapter (existing)
  diarization_native.rs     # Native engine (new, bd-1rj.11)
  normalize.rs              # Output normalization (shared)
```

### 7.2 Registration

Native engines are registered in `all_engines()` alongside bridge adapters. The `auto_priority()` function controls dispatch order per rollout stage.

### 7.3 Testing Pattern

Each native engine should have:

1. **Unit tests** in its source file: `is_available()`, `capabilities()`, basic `run()` with mock input.
2. **Conformance harness fixtures**: JSON fixtures under `tests/fixtures/conformance/corpus/` comparing native output to canonical segments.
3. **Shadow-run integration test**: Side-by-side execution with bridge adapter on real audio.
4. **Replay determinism test**: 3 identical runs produce identical `output_payload_hash`.

## 8. Performance

### 8.1 Measured CPU performance

Real-Time Factor (RTF) = wall-clock / audio-duration; **< 1.0 means faster
than realtime**. Competitive results use the actual `whisper-cli` legacy
incumbent in the same `examples/incumbent_ab.rs` invocation, with matched
threads and greedy decoding on both sides (`-bs 1 -bo 1`).

| Model | Workload | Decode mode | Result vs `whisper.cpp` CPU |
|-------|----------|-------------|-----------------------------|
| tiny.en | 124.5 s / 5 windows | no timestamps | native **1.52× faster** |
| tiny.en | 300 s / 10 windows | no timestamps | native **1.51× faster** |

Before/after measurements of the native engine are maintenance self-speedups,
not competitive results. Their lever-by-lever record lives in
`docs/PERF_LEDGER.md`; rejected and non-comparable measurements live in
`docs/NEGATIVE_EVIDENCE.md`.

#### Decoder per-token floors (Round 2, f16 compute default ON)

Decoder token-step latency at the parallel/compute floor (real
jfk-derived state, 200 steps, M4 Pro under variable agent load):

| Path | ms/token |
|------|----------|
| large-v3-turbo (f16 ON, production) | **10.3** |
| large-v3-turbo (f16 OFF, contrast) | 38.9 |
| tiny.en (f16 ON) | **5.2** |

The f16-resident decoder compute path (vectorized NEON-fp16 slice dequant →
8-lane dot) crushed every weight-bound Linear vs the f32 path — mlp 8×,
logits 3.3× — and shaved **−11.5 % off the large e2e wall** (Round 2 pass 3).
The encoder is compute-bound GEMM (M=1500), where halving the resident weight
bytes buys no compute time. It keeps the file's f16 weights for the memory where
that costs none either: on x86 with AVX2, FMA and F16C, whose kernel rearranges
the weights for every product anyway and widens them on the way (bd-l2dc). The
values are those of an f32 copy. `FW_MATMUL_BLOCKED=0` selects the older kernel
and with it the f32 copy.

#### `FRANKEN_WHISPER_NATIVE_F16_COMPUTE` — opt-**out** kill switch

f16-resident decoder compute is now the **default ON** production path. The
env var is an **opt-out** kill switch: set
`FRANKEN_WHISPER_NATIVE_F16_COMPUTE=0` (or `false`, read once via `OnceLock`)
to force the legacy f32-everywhere decoder weights. Both states are
conformance-clean — golden transcripts and segment timestamps are byte-exact
on tiny.en and large-v3-turbo with the switch ON **and** OFF. Use the opt-out
only on hosts without a hardware fp16 convert intrinsic, where the slice
dequant would not pay for itself.

### 8.2 Profiling spans

Set `FRANKEN_WHISPER_PERF_SPANS=1` to emit per-stage timing spans
(`model_parse`, `model_weights`, `model_check` or `model_hash` beside them,
`encoder_window`, `decode_loop`, …) on stderr as NDJSON, for the profile-driven optimization
loop. Off by default (zero overhead — a single `OnceLock`-cached env read).

### 8.3 Tail-truncation opt-in

Tail-window encoder-context truncation is **off by default**: every window,
including a file's short final window, runs the full-pad (3000-frame /
1500-ctx) encoder pass exactly like whisper.cpp's default. Setting
`FRANKEN_WHISPER_NATIVE_TAIL_TRUNCATE` to any value other than `0`/`false`
(read once via `OnceLock`) opts in to the `audio_ctx`-style truncation of
non-first partial windows — faster, but measured to hallucinate repeated
content in short final windows and to stretch final end timestamps, so it
is not transcript-equivalent.
Full accuracy/precision analysis: `DISCREPANCIES.md` **DISC-004**.

### 8.4 Promotion-criteria status (RTF gate)

Per bd-2th6 acceptance, against the rollout gates in §5:

| Criterion | Target | Measured (this host) | Status |
|-----------|--------|----------------------|--------|
| tiny.en RTF | < 1.0 on ≥ 8 cores | **0.043** | **EXCEEDED** |
| large-v3-turbo | functional e2e, no OOM on 32 GB | RTF **0.88** (now < 1.0) | **MET** (and faster than realtime) |
| criterion benches (`benches/native_engine_bench.rs`) | committed | landed (Round 2 pass 1) with saved baselines: mel, encoder window, decoder token step, logits GEMV, f16 GEMV dequant throughput, e2e tiny | **MET** |
| clippy | no regressions | clean | MET |

## 9. `raw_output` Schema (`native-v2`)

Every native-engine `TranscriptionResult.raw_output` is a JSON object carrying a
stable `schema_version` string (`SCHEMA_VERSION` in
`src/backend/whisper_cpp_native.rs`, currently **`native-v2`**). Agents key off
`schema_version` first; unknown values should be treated as forward-incompatible.
Bump the version only on a breaking field change (rename/removal/semantic shift),
never on additive fields. bd-nt0d stayed on `native-v2`: `encoder_execution`
is additive, and `encoder_route` keeps its name, type and values. It now
describes the run rather than the process (the same value whenever one run is
in flight, which is every CLI single-input run), and it is omitted where one
value would be false (no forward, or several routes), as other fields already
are on the silence path.

A correction like this one, which only stops a field from stating something
false, does not bump the version, and must be recorded in this section. Readers
must therefore treat every field below that is marked *(optional)* as one that
can be absent, `encoder_route` included (bd-q2g7).

### 9.1 Full result (model was run)

| Field | Type | Meaning |
|-------|------|---------|
| `engine` | string | Always `"whisper.cpp-native"` (the in-process real engine, not the subprocess bridge). |
| `schema_version` | string | `"native-v2"`. |
| `in_process` | bool | Always `true` — distinguishes this from the bridge adapter's `raw_output`. |
| `implementation` | string | `"real-inference"` (asserted by the `no_canned_phrases` honesty guard — never a canned/mock marker). |
| `silence` | bool | `true` iff the energy pre-gate classified the clip as silence. |
| `model` | string | Model spec as requested (e.g. `tiny.en`). |
| `model_path` | string | Resolved on-disk ggml path. |
| `model_version_tag` | string | `fw-native-v1+sha256:<12 hex>` content hash of the model file (replay identity). |
| `encoder_int8_policy` | object | The calibrated encoder-quantization decision (see §9.2). A decision, not a record of what ran. |
| `encoder_execution` | array | What this run's encoder forwards ran (see §9.2a): one entry per distinct route and arithmetic. Empty when the request ran no encoder forward (a transcription-cache hit, or a follower of an identical batch job). |
| `encoder_route` | string *(optional)* | The route every encoder forward of **this run** took: `"gpu_fused_stem"` / `"gpu_fused"` (macOS Metal) or `"cpu:<reason the GPU route was declined>"`. Absent when no forward ran or the forwards took different routes (`encoder_execution` then lists each). |
| `windows` | array | Per-decode-window stats (see §9.3). |
| `dropped_windows` | array | Windows not classified as silence that advanced without transcript output, including the first window (see §9.4, bd-nqzf). Empty when no such omission occurred. |
| `decode_work` | object | Recovery counters: `prompt_reset_retries`, `temperature_fallback_retries`. |
| `word_timestamps` | string | `"dtw"` (real cross-attention DTW alignment, bd-rjsx), `"interpolated"` (segment-proportional), or `"none"`. |
| `audio_window` | object *(optional)* | Present only on `--offset-ms`/`--duration-ms` runs: `offset_ms`, `duration_ms`, `timebase: "source"` (bd-vgod). Timestamps stay in the source-file timebase. All three native backends honor the window. |
| `diarization_word_units` | object *(optional)* | Present when DTW word units were produced only for native diarization (no word-level output requested): `units` and, per engine segment, `unit_start`/`unit_end`/`start_sec`/`end_sec`/`text`. After diarization the orchestrator collapses the units back into the engine's segments, split only where the attributed speaker changes (event `orchestration.segments_regrouped`); `projection_timeline.output_segments` then counts the regrouped segments. |

### 9.2 `encoder_int8_policy` object

| Field | Type | Meaning |
|-------|------|---------|
| `action` | string | `"f32"` (full-precision encoder, the default) or `"quality_safe_int8"` (int8 encoder). |
| `reason` | string | Why: `"calibration_wer_budget_exceeded"` (calibrated model whose measured delta is over budget; the current default for `tiny.en` and `large-v3-turbo` on x86_64 AVX2), `"calibrated_model_budget_pass"` (measured delta within budget), `"uncalibrated_model_fallback"`, `"cpu_feature_fallback"` (the AVX2 int8 kernels are not compiled: non-AVX2 and non-x86 builds; `FW_ENC_ATTN_OUT_I8I32=1` still runs the int8 arm there through the portable scalar kernels), `"operator_forced_quality_safe_int8"` (`FW_ENC_ATTN_OUT_I8I32=1`) or `"operator_f32_kill_switch"` (`=0`). |
| `calibration_id` | string | Identifier of the calibration record behind the default (`docs/PERF_LEDGER.md`). |
| `corpus_wer_delta_budget` | number | Largest corpus WER delta (int8 minus f32) that admits the int8 default. |
| `measured_corpus_wer_delta` | number or null | The calibration's measured delta for this model; `null` for an uncalibrated shape. |
| `quant_rel_rmse_budget` | number | Relative-RMSE budget for the quantized weights. |

The default is the f32 encoder on every target; the int8 encoder is an
operator opt-in (`docs/planning/DISCREPANCIES.md` DISC-010). The decision
selects the CPU encoder's weights, and the older owner gates
(`FRANKEN_WHISPER_ENC_INT8`, `FW_ENC_INT8_ATTN_IN`, and `FW_ENC_INT8_FC1`
when the decision is f32) override it. The macOS Metal encoder, used for
models of width ≥ 1024 when available, never runs the int8 kernels, whatever
`action` says: from macOS 13 on, its matmuls take the checkpoint's f16 weights
and f32 activations (Apple's `MPSMatrixMultiplication`), and attention, layer
norm and GELU run in f32. On older systems, or with `FT_METAL_MPS=0`, its own
kernels round the activations, and attention's keys and values, to f16.
`encoder_execution` records what actually ran.
`fw capabilities --json` reports the same per-model defaults, the process
override and the Metal encoder's arithmetic under
`native_compute.encoder_precision`.

### 9.2a `encoder_execution[]` element (bd-nt0d)

Each encoder forward returns what computed it; the run's record counts them,
so concurrent runs in one process (batch lanes, `listen` sessions, library
callers) never report each other's route. The insanely-fast backend merges
the records of its parallel ranges.

| Field | Type | Meaning |
|-------|------|---------|
| `route` | string | `"gpu_fused_stem"`, `"gpu_fused"` or `"cpu:<reason>"`, as for `encoder_route`. |
| `encoder_calls` | integer | Forwards of this run that took this route and arithmetic. |
| `precision` | object | The arithmetic of each GEMM family: `conv_stem`, `attn_qkv`, `attention` (the `Q·Kᵀ` and `·V` products), `attn_out`, `mlp_fc1`, `mlp_fc2`. |
| `precision_source` | string | What chose `precision`: `"metal_encoder"` on the Metal routes, else the gate that picked the CPU weights: `"encoder_int8_policy"`, `"FRANKEN_WHISPER_ENC_INT8"`, `"FW_ENC_INT8_ATTN_IN"` or `"FW_ENC_INT8_FC1"`. |

`precision` values: `"f32"` (f32 operands and accumulation; on the CPU the
attention softmax of large-v3-turbo uses the polynomial `exp`,
`FW_SDPA_POLY_EXP`); `"i7"` (7-bit integer weights, u8-quantized activations,
i32 accumulation); `"i8"` (8-bit integer weights, i8-quantized activations,
i32 accumulation; the quality-safe `attn_out`); `"f16"` (f16 weights and
f16-rounded activations, f32 accumulation; the Metal encoder's own simdgroup
GEMM: before macOS 13, or `FT_METAL_MPS=0`); `"f16_weights"` (f16 weights, f32
activations, f32 accumulation; the Metal encoder from macOS 13 on, and the CPU
encoder on x86 with AVX2, FMA and F16C, on wasm32 and on iOS, for the matrices a
model file stores as f16; what the policy calls the f32 encoder);
`"q8_0_weights"` (q8_0 block weights dequantized to f32; wasm32/iOS); `"f16_kv"` (attention only: f32 queries, f16-rounded keys
and values, f32 softmax and accumulation; the Metal encoder's own attention
kernel: before macOS 13, or `FT_METAL_MPS=0`); `"mixed"` (the layers of one
family differ). For the Metal values, ft-kernel-metal reports what the kernels
it selects round (`encoder_rounding`). The feasibility harnesses
`FW_ENC_WEIGHT_ROUNDTRIP` and `FW_ENC_ACT_ROUNDTRIP` (f32 GEMMs over
int8-rounded values) are not distinguished from `"f32"`.

### 9.3 `windows[]` element

| Field | Type | Meaning |
|-------|------|---------|
| `window_offset_sec` | number | Start of this 30 s decode window, in seconds. |
| `tokens` | integer | Result tokens emitted for the window (`result_len`). |
| `avg_logprob` | number | Mean token log-probability over the result (whisper.cpp quality signal). |
| `no_speech_prob` | number | No-speech probability from the window's first forward. |

### 9.4 `dropped_windows[]` element (bd-nqzf)

Audio the decoder advanced through without emitting transcript text, although
it was not classified as silence. Usually this is a whole window: first and
later windows, short clips, and independent no-timestamp windows all count. It
can also be the rest of a window whose text ended early (DISC-025). Accepted
control tokens alone do not establish successful transcription. The entry
reports an omission; it does not prove that the omitted audio contained speech. Each entry is mirrored into
`RunReport.warnings`, the evidence ledger (`native_decode_dropped_windows`),
and a `backend.dropped_windows` stage event by the orchestrator.

| Field | Type | Meaning |
|-------|------|---------|
| `start_sec` | number | Start of the skipped audio, source timebase. |
| `end_sec` | number | End of the skipped decoder advance, clamped to the decoder's audio end. |
| `reason` | string | `"window_closed_no_timestamp"` when no tokens were accepted; `"window_emitted_no_text"` when accepted tokens produced no transcript text; `"speech_after_last_timestamp"` when three windows in a row ended early and the decoder gave up on the rest of the third. |
| `no_speech_prob` | number | No-speech probability of the discarded window. |
| `avg_logprob` | number | Mean token log-probability of the discarded window. |
| `retried` | bool | Whether the default-on prompt-reset retry (`FW_RETRY_FAILED_WINDOW`) already re-attempted the window. |

Silence classified by the existing no-speech gate is excluded. Windows that
successfully recover text are excluded too. Recording these omissions does not
change token selection, seek advancement, or retry policy.

The live fast lane keeps a decode with omissions provisional while audio can
still be retried. A quality pass with any omitted window emits
`confirm_decode_incomplete` instead of confirming or correcting the complete
utterance, preserving the fast transcript. This boundary applies even when the
omission starts at time zero or the quality pass returned no segments.

### 9.5 Silence short-circuit

When the energy pre-gate proves silence, the engine returns **without loading the
model** (saving a multi-GB load). The `raw_output` then carries the same `engine` /
`schema_version` / `in_process` / `implementation` keys with `silence: true`, an
empty `windows` array, and `word_timestamps: "none"`, plus two silence-only fields:

| Field | Type | Meaning |
|-------|------|---------|
| `model_loaded` | bool | `false` — the model was never resolved or loaded. |
| `duration_ms` | integer | Clip duration measured by the pre-gate. |

Because no model was loaded, the silence variant **omits** `model_path`,
`model_version_tag`, `encoder_int8_policy`, `encoder_execution` and
`encoder_route`, and (on the model-resolution-failure path) may also omit them.
Consumers must treat those fields as optional and gate on `model_loaded` /
`silence` before reading them.

## 10. References

- `docs/engine_compatibility_spec.md` — Segment invariants and enforcement points
- `docs/conformance-contract.md` — Conformance axes and parity definitions
- `docs/benchmark_regression_policy.md` — Performance regression thresholds
- `tests/artifacts/perf/20260605T0218Z-native-engine-baseline/RESULTS.md` — Optimization arc results + interleaved benchmark numbers
- `DISCREPANCIES.md` — DISC-003 greedy-vs-beam, DISC-004 tail-window truncation, DISC-005 temperature-fallback ladder divergence
- `src/conformance.rs` — `CANONICAL_TIMESTAMP_TOLERANCE_SEC`, validation and comparison functions
- `tests/conformance_harness.rs` — Fixture-driven conformance test infrastructure
- `tests/replay_envelope.rs` — Replay determinism test infrastructure
