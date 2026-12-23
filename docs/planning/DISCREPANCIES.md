# Known Conformance Divergences

> This document tracks intentional or investigating deviations from the 
> `docs/engine_compatibility_spec.md`.

## DISC-001: Floating-point precision in SRT timestamps
- **Reference:** whisper.cpp SRT output rounds to milliseconds.
- **Our impl:** `src/export.rs` uses `.round()` then formats.
- **Impact:** Negligible drift (< 1ms).
- **Resolution:** ACCEPTED.
- **Tests affected:** All fixtures using `diarization_srt` format.
- **Review date:** 2026-04-12

## DISC-002: Speaker label remapping
- **Reference:** Bridge adapters use engine-specific prefixes (e.g., `SPEAKER_00`).
- **Our impl:** Native pilots may use different internal IDs during rollout.
- **Impact:** Cross-engine comparison requires `require_speaker_exact = false`.
- **Resolution:** ACCEPTED per spec §3.3.
- **Tests affected:** `corpus/*_cross_engine.json`.
- **Review date:** 2026-04-12

## DISC-003: Greedy vs beam-search divergence between native engine and whisper-cli defaults
- **Reference:** `whisper-cli` defaults to **beam search** (`-bs 5`).
- **Our impl:** The native in-process engine (`src/native_engine/decode.rs`) decodes **greedily** (temperature 0, no beam) by default. Beam search is implemented behind `FW_BEAM_SIZE` (default 1 = greedy) but stays opt-in. **Measured to reduce WER on hard audio** (Steve Jobs iPhone keynote, tiny.en, drop removed via `FW_RETRY_FAILED_WINDOW`): `FW_BEAM_SIZE=5` cuts WER **0.1044 → 0.0984**, crossing below this profile's 0.10 gate that greedy fails (NEGATIVE_EVIDENCE 2026-07-23). The full long-form quality stack is `FW_RETRY_FAILED_WINDOW=1 FW_BEAM_SIZE=5` (the retry flag has been **default-on** since 2026-07-24; residual drops are surfaced structurally via `raw_output.dropped_windows` / `RunReport.warnings` per bd-nqzf).
- **Impact:** Occasional word-choice, punctuation, and timestamp differences between engines or compute backends on the same audio. On `jfk.wav` + `tiny.en`, native beam-5 on aarch64 inserts one comma after `so`; native greedy and the current Metal `whisper-cli -bs 5 -bo 1 -nf` omit it, while current CPU-only whisper.cpp also changes capitalization and segment closure. All observed variants have WER 0.0. The final-segment **end-timestamp drift is ~240 ms** (native 11.00s vs bridge 10.76s).
- **Resolution:** **ACCEPTED for rollout stages below `primary`.** The bridge-vs-native conformance gate uses a dedicated **native-rollout tolerance profile** — WER ≤ 0.10 and per-segment timestamps within **0.3 s** — deliberately looser than the canonical 50 ms (`CANONICAL_TIMESTAMP_TOLERANCE_SEC`). **Revisit (tighten back toward canonical) when native beam search lands** and the engine is promoted to `primary`.
- **WER metric:** the gate uses real edit-distance WER (`conformance::word_error_rate`, edits ÷ reference words, ASR-normalized). Measured long-form quality (2026-07-23, `tiny.en`, `example_audio_track_01`, vs `whisper-cli` beam=5): greedy default WER 0.528, `FW_RETRY_FAILED_WINDOW` 0.164, `FW_TEMP_FALLBACK` 0.192 — the residual above 0.10 is the greedy-vs-beam gap this discrepancy is about.
- **Tests affected:** `tests/conformance_comparator_tests.rs::gated_bridge_vs_native_conformance_jfk_tiny_en` and `src/native_engine/decode.rs::gated_beam_size_field_preserves_jfk_words`. The latter retains the byte-exact greedy oracle, requires beam WER 0.0, and admits only the two reviewed native punctuation strings.
- **Review date:** 2026-08-08 (corrected the invalid beam-equals-greedy premise)

## DISC-004: Tail-window encoder-context truncation (audio_ctx)
- **Reference:** whisper.cpp's **default** behavior pads every 30 s window to the full `n_audio_ctx = 1500` encoder context (3000 mel frames), even a near-empty final window. whisper.cpp *also* ships an **opt-in** `audio_ctx` / `-ac` knob that runs the encoder with a *reduced* context for shorter audio, explicitly trading accuracy for speed.
- **Our impl:** `src/native_engine/decode.rs` offers a scoped, automatic form of `audio_ctx` behind `FRANKEN_WHISPER_NATIVE_TAIL_TRUNCATE`: for any **non-first** window whose remaining real audio is under 30 s, the encoder runs with `enc_ctx = ceil(real_frames/2).clamp(64, 1500)` on a truncated `2*enc_ctx`-frame mel chunk (`tail_enc_ctx`). The first window is never truncated. Per-request `AudioCtxPolicy::{Auto, Fixed}` (listen) is separate and unaffected.
- For a timestamped request with `AudioCtxPolicy::Fixed(n)`, a window can end inside real speech. Timestamp sampling and seek advances both stop at the encoded horizon. For example, a 512-frame pass covers 10.24 seconds. Previously a closing timestamp or a failed window could advance 30 seconds and skip the next 19.76 seconds of input. The no-timestamps path retains its full 30-second encoder context.
- **Precision invariance:** `max_initial_ts` stays derived from the full model `n_audio_ctx`; timestamp tokens keep absolute 20 ms meaning; cross-K/V and DTW adapt to `enc_frames`.
- **History:** landed default-ON 2026-06-05 as a speed lever (jfk.wav turbo tail encode 4210 ms → 236 ms, e2e 11.0 s → 7.0 s on 8 threads) on the evidence that it only perturbed spurious trailing-silence hallucinations.
- **Correctness finding (2026-10-06, Linux x86_64, large-v3-turbo f16 + tiny.en pinned packages, matched greedy timestamp-mode decoding, whisper.cpp v1.7.5 and v1.8.2 built from source as oracles):** a truncated tail context makes the decoder hallucinate prior content that is not in the audio.
  - turbo, JFK ×4 with 1.5 s digital-silence gaps (48.5 s): truncation emits a **fifth verbatim copy** of the sentence as a 47.88–47.90 s segment inside the 0.62 s final window. Truncation floors of 64, 250, and 500 encoder frames all hallucinate it; only the full 1500 context does not. whisper.cpp v1.8.2 (with and without temperature fallback) and v1.7.5 emit exactly four segments ending at 47.88 s.
  - tiny.en, gapless JFK ×3: truncation re-renders the final tile ("country" ×8 instead of ×6) — the long-red `gated_max_context_zero_disables_prompt_carry` pin (bd-4ep1), previously attributed to irreducible FFT epsilon. Full context: exactly ×6.
  - turbo, JFK ×3 / ×5 with gaps: content correct either way, but truncation stretches the final segment end to the file end (35.99 s / 60.99 s) where full context and whisper.cpp end at 35.40 / 60.40 s (wc 35.38 / 60.38 s).
  - turbo, JFK and JFK + 4 s silence (single speech window): identical either way.
  - Full context matched whisper.cpp v1.8.2 in segment count, text, and end times (±20 ms) on every fixture above.
- **Resolution:** **REVISED — default OFF (opt-in).** The lever is not a transcript-equivalent optimization, so it cannot back speed claims. Unset/`0`/`false` ⇒ full-context tails exactly like whisper.cpp; any other value of `FRANKEN_WHISPER_NATIVE_TAIL_TRUNCATE` re-enables truncation for operators who accept the risk. Cost: one full encoder pass for each file's final partial window (measured here at opt-level 2, 4 threads, including model load: JFK ×3 53 → 58 s, JFK ×5 62 → 68 s; short single-window clips pay one extra full encode for their tail window, ~4 s on the 8-thread reference box).
- **Tests affected:** `src/native_engine/decode.rs::gated_max_context_zero_disables_prompt_carry` (green by default again), new `gated_turbo_tiled_jfk_final_window_emits_no_repeat`; `tests/conformance_comparator_tests.rs::gated_audio_ctx_policy_mechanism_ab_jfk_tiny_en` (Full now expects full context at every seek); hermetic `tail_enc_ctx_*` unit tests unchanged (they pass `enabled` explicitly).
- **Review date:** 2026-10-06

## DISC-005: Temperature-fallback ladder (`FW_TEMP_FALLBACK`) is sampling-based and not byte-reproducible against pure-greedy
- **Reference:** whisper.cpp recovers failed windows via temperature fallback — retries at `t = 0.2…1.0` with multinomial sampling, `greedy.best_of = 5` candidates per temperature, prompt conditioning only below `t = 0.5`, and per-sequence scoring (`whisper_sequence_score`).
- **Our impl:** `src/native_engine/decode.rs` ships the same ladder **gated, default-OFF** (`FW_TEMP_FALLBACK=1`; `FW_TEMP_BEST_OF` overrides the candidate count). Triggers: window closes no timestamp, avg logprob < −1.0, or a low-entropy repetitive tail (whisper.cpp `entropy_thold` 2.4). Sampling is deterministic per (window, rung, candidate) via a seeded SplitMix64 stream, so gate-ON output is **replayable run-to-run** — but by construction it diverges from the pure-greedy transcript whenever a window fails the quality gate.
- **Impact (measured, tiny.en, `example_audio_track_01` 124.5 s, timestamps mode):** default greedy drops two full 30 s windows (643 chars); gate-ON recovers both (1273 chars with best_of = 5), md5-identical across runs. Divergence is confined to quality-failed windows; clean clips (`jfk.wav`) are byte-identical with the gate on or off.
- **Kill switch:** default. The gate is opt-in; unset ⇒ the ladder never fires and decode is byte-identical to the pre-ladder engine. `FW_TEMP_BEST_OF=1` additionally reproduces the single-candidate ladder byte-for-byte for A/B archaeology.
- **Resolution:** **ACCEPTED (default OFF; enabling is a quality-over-reproducibility trade the operator makes explicitly).** The default-ON decision is deliberately reserved (see NEGATIVE_EVIDENCE 2026-07-14: "owner faithfulness call") because it changes golden transcripts on repetitive/tiled audio — toward whisper.cpp, per the measured tiled-jfk comparison. Revisit alongside native beam search (DISC-003's revisit point). Since 2026-12-22 a nearly empty window of low confidence uses the rungs up to 0.5 by default (DISC-029); every other window still never enters the ladder.
- **Tests affected:** `src/native_engine/decode.rs` sampler/entropy/score unit tests (`sample_token_*`, `token_tail_entropy_matches_whisper_cpp_reference`, `sequence_score_matches_whisper_cpp_defaults`); gated e2e goldens unaffected (gate off in CI).
- **Review date:** 2026-07-22

## DISC-006: Acoustic speaker labels are permutation-stable, not identity-stable

- **Reference:** External diarizers expose backend-specific labels and confidence
  semantics; whisper.cpp byte-exactness does not define a waveform speaker
  profile or independent turn timeline.
- **Our impl:** `src/diarization.rs` emits opaque within-run references after
  deterministic constrained clustering. Anchored caller references sort first;
  unanchored labels use earliest reliable occurrence plus a total-order compact
  feature-vector tie-break. ASR text/confidence remain authoritative and
  unchanged by projection, but cluster numbers need not match an external
  backend.
- **Impact:** Cross-engine scoring must use maximum-overlap permutation before
  DER/JER. Labels cannot be interpreted as name, gender, or legal identity.
  The historical text/temporal heuristic is rejected by both acoustic and
  verified-external provenance gates.
- **Rollout:** `auto` defaults to `shadow`; explicit
  `--diarization-engine acoustic` is available. Promotion requires retained
  public-corpus accuracy/calibration and same-host performance evidence. Those
  certification states are currently `NO-DATA`.
- **Resolution:** **ACCEPTED as a new typed output contract, not a byte-exact
  whisper.cpp claim.**
- **Tests affected:** acoustic contract/scoring, deterministic replay,
  hard/soft hint, clustering, projection, persistence, and rollout resolver
  tests.
- **Review date:** 2026-07-28

## DISC-007: Native Sortformer archive-profile comparison used mismatched streaming geometry

- **Reference:** The pinned NeMo Streaming Sortformer v2.1 adapter emits the
  authenticated anonymous speaker turns for the same normalized public WAV.
- **Our impl:** The original safe Rust invocation used the archive-default
  `188/1/1/0/188/188` chunk/context/FIFO/update/cache geometry while the NeMo
  comparison lane used NVIDIA's recommended `340/1/40/40/300/188` profile.
  That mismatched comparison differed at four 80 ms boundaries among 16 turns:
  native/reference `13840/13760` ms (start), `64800/64880` ms (end),
  `74480/74400` ms (end), and `101840/101760` ms (end).
- **Historical impact:** On this one public development row, archive-profile
  native DER/JER was
  `0.021214713430` / `0.029991623791` versus NeMo
  `0.019846022241` / `0.029477961362`. Speaker-lane identities and the other
  turn boundaries matched. It was a valid configuration-comparison loss, not a
  valid same-profile implementation-parity row.
- **Resolution:** **RESOLVED for the accepted recommended profile.** Native now
  uses the published recommended geometry. A regenerated identity-bound public
  pack covers four complete/declared fixtures and 4,540 L1-L8 tensors. On the
  full 102-second row, native L5 drift is inside the unchanged frozen envelope
  and native L7 activity plus all 16 L8 turns are byte-exact against source.
  Sortformer remains evaluation-only because corpus accuracy, fixed-four-lane
  capacity, resource tiers, and product routing are separate gates.
- **Tests affected:** Complete recommended-profile L1-L8 public parity,
  short-final-chunk FIFO regression, pinned libc++ top-k tie regression, and
  full-recording session parity.
- **Review date:** 2026-08-08

## DISC-008: Unclosed timestamp rescue is first-window only

- **Reference:** whisper.cpp's end-of-window rescue retains a timestamp-mode
  sequence with no closed timestamp when its current seek delta covers the
  remaining audio.
- **Our impl:** The native greedy and beam paths apply that has-timestamp-free
  rescue only at `seek_cs == 0`. Later windows must close a timestamp before
  their text can be retained; otherwise they follow the existing failed-window
  path.
- **Reason:** A short first-window streaming decode can legitimately emit
  `<|0.00|>` plus text and EOT, so removing the rescue entirely loses real
  speech. On a later short tail, however, the default `CHUNK_CS` seek delta
  makes coverage true before the model closes a timestamp. If the preceding
  window already emitted the overlapping speech, accepting that tail emits it
  a second time. The first-window boundary preserves the streaming case without
  adding transcript-deduplication heuristics.
- **Observed impact:** On canonical tiny.en plus tiled `jfk.wav` (three tiles),
  the unbounded coverage rescue produced eight occurrences of `country` in
  both the default and `max_context=0` cells; the exact oracle is six. This is
  a decoding-boundary defect, not a prompt-carry difference.
- **Resolution:** **ACCEPTED as a narrow native quality divergence.** The policy
  is shared by greedy and beam decoding and is pinned by opposite first-window
  and later-tail unit cells plus the model-level exact tiled-JFK gate.
- **Tests affected:**
  `src/native_engine/decode.rs::unclosed_window_rescue_is_first_window_only`
  and `gated_max_context_zero_disables_prompt_carry`.
- **Review date:** 2026-08-24

## DISC-009: Native DTW word timings lagged one token (RESOLVED)

- **Reference:** whisper.cpp v1.8.6 `whisper_exp_compute_token_level_timestamps_dtw`
  (`src/whisper.cpp` 8823-8975) and OpenAI `timing.py::find_alignment`. The
  alignment prompt is `sot [lang] not <text> eot`; `sot_sequence_length` is
  taken BEFORE `<|notimestamps|>` is pushed (8857); every head is z-normalized
  over all token rows (8915) before the view drops the sot sequence and `eot`
  (8933), so the DTW rows are `[not, text_0 .. text_{n-1}]`. The frame where the
  path leaves row r is the END of text token r (8945-8970): the `not` row is the
  one that emits `text_0`.
- **Our impl (until bd-dtw-word-lag-10ov):** `decode.rs::window_word_timings`
  took `sot_len` after pushing `not`, so the DTW rows started at `text_0`'s input
  row, which attends to `text_1`'s audio; `dtw::token_timestamps` also
  normalized over the text rows only (the "fix #3" of commit 0553cbbd, whose
  rationale reversed the source's order).
- **Impact (before the fix):** every word carried the next token's interval
  (first word of a clip pinned to 0.0 and stretched; multi-token words started
  at the end of their first token). Reference: whisper-cli 1.8.6
  `--dtw large.v3.turbo -nfa -ojf -l en` on the same `large-v3-turbo` f16 ggml
  bytes (macOS, Metal; `-nfa` is required, flash attention silently disables
  DTW). fw flags: `--json --no-diarize --no-persist --language en
  --max-segment-length 1 --split-on-word`, default greedy decode, default
  int8 encoder policy. 8 narration clips, 155-156 words, mean |dstart| /
  |dend| against the same reference word (k=0) and against the next one (k=+1):

  | build | host | k=0 | k=+1 |
  |---|---|---|---|
  | fw 0.8.0 | macOS | 0.302 / 0.294 s | 0.046 / 0.054 s |
  | fw 0.10.0 | trj (Linux x86_64) | 0.299 / 0.289 s | 0.054 / 0.066 s |
  | this fix | trj (Linux x86_64) | **0.027 / 0.032 s** | 0.332 / 0.347 s |

- **Fix:** `dtw_alignment_prompt` returns whisper.cpp's `sot_sequence_length`
  (`not` excluded) and `token_timestamps` aligns rows `[not, text...]` after
  normalizing over every recorded row. Both corrections landed together; the
  per-correction split was not measured separately. The residual (~1.5 encoder
  frames) includes the cross-host reference (Metal f16 vs x86 int8 encoder)
  and fw's segment-bounded word grouping (a word's end is the next word's start;
  a segment's last word ends at its timestamp token).
- **Resolution:** **RESOLVED** (2026-10-08). DTW word timestamps change for
  every run that requests them, toward the reference; transcripts and segment
  text are unchanged.
- **Tests affected:**
  `src/native_engine/dtw.rs::token_timestamps_time_each_token_by_the_row_that_emits_it`,
  `token_timestamps_normalize_over_every_recorded_row` and the reworked
  `token_timestamps_*` cells;
  `src/native_engine/decode.rs::dtw_alignment_rows_start_at_the_notimestamps_row`.
  `gated_e2e_dtw_word_timestamps_jfk_tiny_en` now checks both "ask" intervals
  against whisper.cpp's own DTW (`whisper-cli 1.8.6 -m ggml-tiny.en.bin
  --dtw tiny.en -nfa -ojf`: 2.26-3.88 s and 8.02-8.66 s, ±0.2 s). Its old
  first-"ask" band (3.29 ± 0.75 s) came from whisper-cli's non-DTW `-ml 1`
  times and admitted the lagged 3.88 s; the fixed engine gives 2.26-3.88 s.
  On that clip the fixed native DTW matches whisper.cpp's word boundaries
  within 0.02 s for 21 of 22 words (mean |dstart| 0.003 s, |dend| 0.013 s;
  the clip's last end is clamped to the segment end).
- **Review date:** 2026-10-08

## DISC-010: The default native encoder is f32; the quality-safe int8 encoder is opt-in

- **Reference:** whisper.cpp computes the encoder in f32 from f16 weights.
  From 2026-07-10 (calibration `encoder-int8-calibration-2026-07-10`) the
  native engine instead defaulted to a quality-safe int8 encoder (q/k/v/fc1/fc2
  i7 maddubs, `attn.out` i8 with i32 accumulation) for the `tiny.en` and
  `large-v3-turbo` shapes on x86_64 AVX2 builds.
- **Why that default did not hold:** its only live transcript gate was the
  11 s JFK clip. The "paired whisper.cpp fixture corpus, 9/9, WER delta
  0.0000" row compares committed JSON files under `tests/fixtures/golden/`
  and never runs the encoder. A consumer then found clean TTS narration lines
  that int8 misheard and f32 transcribed correctly ("sit" → "sits",
  "Y" → "wide", "manim" → "Man-Im"; bd-int8-encoder-mishears-m1q9), and int8
  lowered turbo's JFK language-ID posterior p(en) from 0.934 to 0.889
  (whisper.cpp: 0.963; bd-2lmj).
- **Recalibration (`encoder-int8-calibration-2026-10-08`):** same release
  binary, every input run with `FW_ENC_ATTN_OUT_I8I32=1` and `=0`, batch mode,
  greedy, `--language en`, 8 threads, on an x86_64 AVX2 host. Corpus: the 61
  narration lines of the bug report plus every 8th utterance (sorted ids) of
  LibriSpeech test-clean, 389 utterances and 7,659 reference words. Scoring:
  word-level Levenshtein after lowercasing, stripping punctuation, spelling
  out numbers and applying Whisper's British→American spelling map. Paired
  bootstrap over utterances (10,000 resamples).

  | model | corpus | f32 errors | int8 errors | WER delta | CI95 | int8 worse / better (utterances) |
  |---|---|---|---|---|---|---|
  | large-v3-turbo | narration (1,185 words) | 33 | 39 | +0.00506 | [+0.0000, +0.0129] | 3 / 0 |
  | large-v3-turbo | LibriSpeech subset (6,474) | 154 | 156 | +0.00031 | [−0.0024, +0.0039] | 5 / 10 |
  | **large-v3-turbo** | **pooled (7,659)** | **187** | **195** | **+0.00104** | [−0.0015, +0.0043] | 8 / 10 |
  | tiny.en | narration | 55 | 56 | +0.00084 | [−0.0018, +0.0037] | 2 / 1 |
  | tiny.en | LibriSpeech subset | 334 | 339 | +0.00077 | [−0.0014, +0.0029] | 14 / 11 |
  | **tiny.en** | **pooled** | **389** | **395** | **+0.00078** | [−0.0011, +0.0027] | 16 / 12 |

  The two arms disagree in both directions: on LibriSpeech, int8 made fewer
  errors than f32 on ten turbo utterances ("He darted like an arrow" where f32
  heard "Lake and Arrow"). Its misses are heavier, though: one turbo utterance lost
  nine words ("…define recognition as ~~I have seen this before~~ than as
  ~~this has existed before~~"), and letters-only character error is higher
  for int8 on both models (turbo +40 of 33,894 letters, tiny.en +11). Both
  pooled deltas exceed the unchanged 0.0 budget. Neither is significant at
  this corpus size (P(delta > 0) = 0.73 for turbo, 0.77 for tiny.en), but the
  policy's loss matrix weighs a false accept (word errors) above a false
  fallback (speed), so the budget decides.
- **Our impl:** `encoder_int8_policy_decision` admits int8 for a model only
  when its calibration row's measured corpus WER delta is ≤ 0.0. Both rows
  are over budget, so the default is f32 on every target
  (`reason: "calibration_wer_budget_exceeded"` on AVX2 builds,
  `"cpu_feature_fallback"` elsewhere). `FW_ENC_ATTN_OUT_I8I32=1` still selects
  the int8 encoder for any model on the CPU encoder (through the portable
  scalar kernels on non-AVX2 builds); `=0` forces f32. The macOS Metal
  encoder, used for models of width ≥ 1024 when available, never runs the
  int8 kernels under either setting: its matmuls take the checkpoint's f16
  weights and f32 activations with f32 accumulation, and its attention is f32
  (macOS 13 on; its older kernels round activations, keys and values to f16).
  Every native backend's run reports the decision and the measured delta in
  `raw_output.encoder_int8_policy`, and what its encoder forwards actually
  ran (route, per-GEMM-family arithmetic, and the gate that chose it, which
  is an older owner gate when one is set) in `raw_output.encoder_execution`
  (bd-nt0d). `fw capabilities --json` lists the per-model defaults and the
  Metal encoder's arithmetic under `native_compute.encoder_precision`.
- **Cost (same binary, both arms and an A/A null for each in one invocation,
  alternating order, 4 rounds, 8 threads pinned to one CCD, quiet host):**
  turbo whole job on the 124.5 s `track01` clip: median 17.14 s f32 vs
  12.46 s int8, f32/int8 1.378× (range 1.359–1.406; A/A nulls 1.006 and
  1.008), peak RSS 4.68 GB vs 2.83 GB. tiny.en: 1.21 s vs 1.08 s, 1.120×
  (1.101–1.130; nulls 0.995 and 1.004), 0.23 GB vs 0.22 GB. A turbo batch of
  the 61 short narration clips costs more: 170.7 s vs 111.3 s, 1.535×
  (`docs/PERF_LEDGER.md` under this calibration id). The
  README's whisper.cpp ratios (2.99× turbo, 1.52× / 1.51× tiny.en)
  were measured with the int8 encoder and describe the opt-in, not the
  default; the default's incumbent ratio has not been re-certified.
- **Resolution:** **ACCEPTED: default f32 (closer to whisper.cpp), int8
  opt-in.** Revisit when a calibration row for the int8 encoder measures a
  pooled delta ≤ 0.0 on a corpus at least this large that includes these 389
  utterances, or when language ID is certified under int8 on a multilingual
  corpus.
- **Tests affected:** `native_engine::tests::encoder_int8_policy_*`,
  `encoder_int8_override_forces_either_arm_over_the_default`;
  `native_engine_e2e::gated_default_encoder_is_the_f32_path_{tiny_en,large_v3_turbo}`
  (the default run's window statistics must equal the `=0` run's and differ
  from the `=1` run's), the default-policy assertions of the JFK gates, and
  `robot::tests::capabilities_catalog_is_self_describing_and_complete`. The
  per-layer int8 quantization budgets
  (`encoder::tests::real_*_quality_safe_int8_per_layer_error_budget`) now
  build the int8 weights explicitly instead of skipping when the default is
  f32. `decode::tests::gated_language_detect_jfk_turbo_matches_oracle` passes
  again on x86_64 with the default encoder. The per-run record is guarded by
  `native_engine_e2e::gated_encoder_execution_reflects_every_int8_gate_tiny_en`
  and `gated_metal_encoder_execution_large_v3_turbo` (bd-nt0d).
- **Review date:** 2026-10-08

## DISC-011: Diarization regrouping restores normalized segment confidence mass

- **Previous behavior:** The acceleration stage normalized temporary native
  diarization word units. Regrouping then averaged those shares into final
  speaker-split segments, so the emitted shares lost mass while
  `acceleration.post_mass` still reported the earlier unit-level total of 1.
- **Current behavior:** Regroup the saved backend confidences over the same
  speaker runs, then apply the existing deterministic CPU normalization to
  the final segments. Missing confidences use each final segment's text-length
  fallback. The final `input_values`, `pre_mass`, and `post_mass` now describe
  the emitted segments. The earlier stage event retains its historical
  word-unit measurements.
- **Impact:** Normalized values change for diarized native results that
  regroup word units; without a speaker split, they equal normalization over
  the original engine segments. Backend raw confidences, transcript text,
  timestamps, speaker attribution, and pipelines without acceleration retain
  their semantics. If a historical or malformed report has lost its parallel
  raw values, regrouping clears the normalization claim and its masses rather
  than presenting derived shares as backend confidence.
- **Validation:** Regression tests compose the actual normalization and
  regrouping paths for unequal source-segment lengths, speaker splits, missing
  raw confidences, and a malformed raw vector. These are deterministic contract
  tests, not model-accuracy or performance evidence.
- **Tracked by:** `bd-regroup-normalized-share-sum-9h7w`.
- **Review date:** 2026-11-29

## DISC-012: Quantized GGML files reach the native model loader

- **Previous behavior:** Resident and streamed parsers already decoded legacy
  and K-quant GGML tensors, but model discovery and capability probes still
  admitted only f32/f16 headers. Operator-selected quantized files were rejected
  before their implemented loader could run.
- **Current behavior:** Discovery, capability probes, and both parsers share
  the existing supported model-type set, including positive quantization-version
  prefixes. Malformed negative headers no longer alias a supported base through
  Euclidean remainder. Per-tensor dtype, shape, and payload validation remain
  required; authenticated release aliases retain their existing trust checks.
- **Evidence scope:** Hermetic regressions cover explicit paths, short names,
  capability hyperparameters, versioned headers, malformed formats, and a real
  synthetic Q8_0 payload decoded through resident and streamed loaders. They do
  not establish speech accuracy or a performance improvement. Desktop weights
  can expand to f32, and the default release stays f16. Real-model WER/RSS/timing
  qualification and the separate calibrated AWQ roadmap remain open.
- **Review date:** 2026-11-29

## DISC-013: Opt-in word-grain live commits use DTW audio boundaries

- **Previous behavior:** AlignAtt emitted only complete segments and kept the
  last segment mutable until audio closure.
- **Opt-in behavior:** `--alignatt-grain word` permits a prefix inside that
  segment when every accepted BPE token backing it has a safe attention tap.
  Original token bytes are joined before UTF-8 decoding, matched against the
  emitted word text, and cut only at a real DTW word end. Missing or inconsistent
  timing metadata falls back to segment grain; the final word stays mutable.
  The CLI and TUI share this configuration. Apple Live and all defaults retain
  the existing segment policy.
- **Evidence scope:** Model-free regressions exercise exact delta reconstruction,
  safe audio-origin advances, UTF-8/BPE boundaries, token gaps, unsafe-prefix
  termination, and later decoder windows. A gated real-model listen regression
  uses the existing NDJSON contract validator. The optional DTW recording pass
  adds compute; no WER, silence-hallucination, or latency improvement is claimed
  without model/corpus measurements.
- **Corrected 2026-12-19 (`bd-ncwi`):** The word end is still where a delta
  stops, but the CLI no longer cuts the audio there. Each decode now covers the
  open utterance from its start and the policy releases only what follows the
  words it has committed; both LocalAgreement policies do the same. Decoding
  from the last committed word left clips of a fraction of a second, which
  Whisper filled with invented words. Measurements are in
  `docs/NEGATIVE_EVIDENCE.md`. Apple Live keeps its own audio cursor and still
  cuts at the word end (`bd-cnlf`).
- **Tracked by:** GitHub issue #21 (word-grain request); `bd-uwhx.2.2` remains open
  for Apple token commits and recoverable quality corrections.
- **Review date:** 2026-12-19

## DISC-014: Incomplete live decodes cannot certify transcript history

- **Previous behavior:** The live driver ignored native `dropped_windows`.
  A fast step could commit across omitted speech and advance its audio
  origin. The quality lane discarded the same metadata before comparison,
  permitting a partial transcript to replace a complete fast utterance.
- **Corrected behavior:** Segment- and word-grain AlignAtt keep incomplete
  steps provisional. LocalAgreement clears its comparison history instead
  of agreeing two incomplete outputs into durable text. The next complete
  decode can recover the retained audio. The driver emits metadata-only
  `fast_decode_incomplete` warnings with session-relative loss intervals;
  identical consecutive step gaps are deduplicated with bounded state.
- **Terminal behavior:** Finalization retains all surviving text and reports
  unresolved gaps explicitly before closing the utterance. Incomplete
  quality output emits `confirm_decode_incomplete` and never reaches the
  correction tracker or trusted prompt carry. Later quality jobs continue.
  No speech recovery, latency, or accuracy improvement is claimed for audio
  that the native decoder still cannot transcribe.
- **Evidence scope:** Model-free regressions cover shared policy holdback,
  recovery from the unchanged audio origin, exact cumulative UTF-8 deltas,
  LocalAgreement history invalidation, session-time warning offsets and
  deduplication, and quality-lane continuation without a false correction.
- **Related work:** Extends the loss-visibility contract from
  `bd-longform-window-drop-silent-nqzf` to the live driver in
  `bd-rt-listen-epic-polh`; it does not certify their performance gates.
- **Review date:** 2026-11-30

## DISC-015: Opt-in custom vocabulary biases native phrase continuations

- **Previous behavior:** Domain phrases could only enter the initial prompt,
  consuming text-context capacity. There was no bounded, model-specific
  vocabulary preference shared by batch and both live lanes.
- **Opt-in behavior:** `--custom-vocab FILE_OR_CSV` accepts a validated UTF-8
  phrase list; `@FILE` requires a file. `--custom-vocab-bias` defaults to 2
  and accepts finite values from 0 through 5. Limits bound input bytes,
  phrase count, and individual phrase length. Duplicate phrases collapse
  before cache identity or model-specific BPE compilation. Parsed text,
  rather than a host filename, is stored with persisted requests.
- **Decoder contract:** Only continuations of an already emitted,
  non-whitespace phrase prefix at a text boundary receive a bonus. First
  tokens and one-token phrases are unchanged. Matching is case-sensitive;
  timestamp forcing and suppression masks run before the preference. Valid
  unbiased per-window no-speech evidence is required; this is not a new
  independent framewise VAD. Confidence and quality gates use model scores
  without the bonus. Beam and sampling candidate ranking use separate
  selection scores so the final winner does not silently discard the bias.
- **Integration:** Native adapters, independent no-context windows, batch
  requests, `robot listen`, and `tui listen` share the configuration. Fast
  and quality models compile it against their own tokenizers. Vocabulary
  does not consume prompt context. External subprocess backends reject
  it explicitly with `FW-UNSUPPORTED`. Requests without vocabulary retain
  their existing default decoding behavior and serialized shape.
- **Evidence scope:** Deterministic regressions cover configuration and CSV
  parsing, bounded UTF-8 file input, serde validation, prefix matching,
  masking and speech admission, selection-versus-confidence separation,
  and native parameter forwarding. Full application builds and real-model
  domain WER, silence behavior, and latency remain unqualified in this
  constrained executor; these tests do not establish an accuracy gain.
- **Tracked by:** GitHub issue #21 (custom-vocabulary request); its stable
  toolchain and real-model acceptance work remain separate.
- **Review date:** 2026-11-30

## DISC-016: Native TinyDiarize uses accepted timestamp-token evidence

- **Previous behavior:** Native adapters accepted `--tiny-diarize` but the
  decoder always suppressed the speaker-turn token. Only the whisper.cpp bridge
  could supply its turn metadata to acoustic boundary fusion.
- **Opt-in behavior:** A TinyDiarize-trained checkpoint can emit its speaker-turn
  token when the option is enabled. The native decoder records only accepted,
  nonempty text spans with a real closing timestamp, and emits strictly ordered
  interior boundaries in source-relative milliseconds. Untimed output and
  unfinished text spans never use a synthetic window endpoint as evidence.
- **Integration:** All three native adapters preserve these boundaries through
  audio offsets, batched range merges, and cached results. The option is part
  of decode-cache identity. The orchestrator validates native provenance, the
  versioned metadata shape, ordering, and recording bounds before admitting any
  hint. Audit events retain aggregate counts and validation reasons only.
- **Evidence scope:** Model-free regressions cover token masking, accepted-span
  extraction, absent timing, invalid/duplicate/terminal boundaries, cache
  separation, adapter forwarding, source offsets, and parser rejection. They
  do not establish real-model turn accuracy, calibrated speaker-change
  probabilities, or a performance improvement. Ordinary decoding defaults are
  unchanged; speaker identities are never inferred from these tokens.
- **Related work:** Supplies the native TinyDiarize input for
  `bd-odj7.13.10`; its calibrated fusion and public-corpus gates remain open.
- **Review date:** 2026-12-02

## DISC-019: Explicit native Silero VAD changes the ASR input-window policy

- **Previous behavior:** Native VAD accepted model/probability controls without
  evaluating the supplied learned model. A probability threshold could become
  an RMS threshold, and nonempty VAD intervals did not drive native ASR input
  selection. This could classify ordinary speech as silence.
- **Corrected behavior:** An explicit official-layout 16 kHz Silero safetensors
  model runs the learned recurrent graph and upstream interval segmentation.
  Probability thresholds require that model and are never waveform amplitudes.
  Native ASR decodes the selected source-time intervals independently, resetting
  decoder context at each interval and using the first inference language.
  Model/inference errors are fatal to that request; plain energy VAD remains
  available when no model or probability control is supplied.
- **Intentional divergence:** Removing nonspeech input and resetting context can
  change mel normalization, word choice, and timestamps compared with the same
  ASR model on the whole recording. This is an explicit opt-in feature, not a
  byte-equivalent optimization. Native learned VAD currently rejects nonzero
  overlap, speculative streaming, and bridge-only ASR. Explicit external
  whisper.cpp retains its own GGML VAD behavior without a local energy pre-gate.
- **Evidence scope:** The pinned official ONNX oracle covers 511 recurrent
  frames with maximum posterior error `1.624e-6` and maximum final-state error
  `1.4305e-5`; all retained intervals match upstream across three policies per
  input. Source identity, stage cancellation, real-model silence/speech handling,
  and region merging are separately checked. These checks do not establish
  end-to-end ASR transcript parity, WER, or a performance advantage. See
  `docs/PERF_LEDGER.md` for the qualification limits.
- **Resolution:** Explicit native model selection enables this behavior; no
  default model or energy threshold is changed.
- **Review date:** 2026-12-04

## DISC-017: Native compute pools retire excess idle workers after bursts

- **Previous behavior:** Concurrent runs could leave every pool for a shared
  width resident after completion. A burst spanning several widths only
  retired old widths when another request needed a new one. Environment and
  direct-library thread requests could also exceed the process CPU allowance.
- **Corrected behavior:** Requested, environment, and default widths are
  bounded to `1..=usable_cpus()`. Each completed run retains at most one idle
  pool for its width, with at most four idle pools across the process. Release
  immediately retires excess idle workers, including an idle pool whose width
  also has an active lease. Active runs remain isolated and keep their workers;
  nested calls keep the enclosing pool, and sequential runs can reuse it.
- **Evidence scope:** Exact-source tests using real Rayon cover width limits,
  same-width and mixed-width bursts, active-lease preservation, nested scopes,
  repeated reuse, and worker termination after retirement. They do not measure
  inference throughput, end-to-end memory, or Apple/WebAssembly runtime behavior.
- **Related work:** Closes the idle-retention and environment-width gaps in
  `bd-threads-unclamped-pools-never-retired-7kuk`; no performance improvement is
  claimed without the separate incumbent comparison.
- **Review date:** 2026-12-02

## DISC-018: Native CPU-only requests enforce device permission throughout inference

- **Previous behavior:** Native adapters accepted `--no-gpu` without forwarding
  it to the decoder or the automatic Metal execution paths. Process-level GPU
  switches could disable acceleration, but could not isolate concurrent
  requests with different permissions.
- **Corrected behavior:** Each native compute pool has an immutable device
  policy on every worker. CPU-only runs decline the fused encoder stem, fused
  transformer stack, and per-matrix Metal offload before their device work.
  All three native adapters, model-load caps, encoder prefetch, source
  separation, and diarization retain the effective policy. CPU-only permission
  is inherited and normalized before transcript-cache lookup. Mixed-policy
  library batches execute sequentially within their shared worker budget.
- **Concurrency:** Idle reuse matches policy without increasing the one-pool
  per-width or four-pool global idle limits. Same-pool nesting stays supported.
  A pool transition during an active encoder policy pin fails explicitly,
  preventing a nested request from waiting on its caller's SDPA policy lock.
- **Provenance:** `compute_device_policy` records permission, independently of
  actual encoder execution. Capability discovery outside a request and GPU
  resources cached by earlier automatic runs remain separate. Finalized-event
  replay through the legacy non-Send callback API occurs on its caller after
  the inference scope; it is not a native compute operation.
- **Evidence scope:** Model-free tests exercise real Rayon workers, concurrent
  and nested policies, capped loading, bounded idle reuse, cache separation,
  mixed-batch ordering, and pre-probe rejection. They do not qualify Metal
  execution on Apple hardware, model accuracy, or CPU/GPU performance parity.
  Automatic dispatch remains the default when CPU-only mode is not requested.
- **Review date:** 2026-12-02

## DISC-020 Native word timing uses Unicode-complete groups for unspaced languages

- The previous space-prefix grouping could collapse Chinese, Japanese, Thai,
  Lao, Myanmar, and Cantonese text into a whole-segment timing unit.
- Native attention-DTW output now groups complete UTF-8 token spans for these
  six languages, matching Whisper's language selection. Byte fragments stay
  together until they complete a Unicode scalar. A token containing several
  scalars remains one alignment unit. Closing punctuation attaches to the
  preceding unit. Translation to English selects space-prefix grouping.
- Subtitle grouping and speaker-change regrouping retain the original source
  separators within each engine segment. Incremental projection carries the
  unfinished subtitle group across decode windows using the same grouping as
  batch projection. Separate engine segments receive a single-space separator.
- Model-free regressions cover all six language codes, split UTF-8 sequences,
  literal replacement characters, malformed text fallback, closing punctuation,
  English grouping, parent timing bounds, mixed-script subtitle length limits,
  cross-window delivery, and source-preserving speaker changes. Real-model
  alignment-quality qualification remains open.
- The units describe decoder-token alignment and may cover part of a lexical
  word. Live emission of these groups is described in DISC-021.
- Reviewed on 2026-12-06.

## DISC-021 Live word commits preserve Unicode adjacency across host boundaries

- The previous live word policy required whitespace between every DTW unit.
  Valid Chinese, Japanese, Thai, Lao, Myanmar, and Cantonese alignments could
  therefore fall back to whole-segment commits. CLI and Apple append helpers
  also inserted a space between every committed chunk.
- Opt-in AlignAtt and LocalAgreement word grain now accept native
  Unicode-complete units for those six languages. Every cut retains the exact
  text/DTW geometry checks, final-unit holdback, confidence and missing-audio
  gates. AlignAtt also requires safe contiguous BPE attention taps, including
  every byte fragment of a complete UTF-8 group and its attached punctuation.
- Decisions carry the verified source separator before the held continuation.
  Hosts retain it across empty held steps and consume it only on the next
  nonempty commit in that utterance. An empty separator preserves adjacency;
  tabs and multiple spaces remain exact. CLI robot deltas and prompt history
  use identical bytes. Stored uncorrected histories and export tails already
  concatenate those deltas verbatim.
- Apple queues preserve each utterance's separator with its endpoint PCM.
  Keyboard receipts also retain UTF-8 byte offsets so a later combining scalar
  or joined emoji is delivered even when Swift's grapheme count does not grow.
  Existing character offsets continue to identify complete utterances for
  quality review.
- Model-free tests cover all six languages, unsafe split UTF-8 taps, attached
  punctuation, mixed Latin/CJK source separators, successive word commits,
  LocalAgreement, empty held decisions, endpoint flushes, prompt and NDJSON
  reconstruction. Apple tests cover queued boundaries and byte-offset receipts.
  Segment grain remains the default; this is not a latency or model-quality
  qualification.

## DISC-022: Native silence decisions use the start-of-transcript posterior

- **Previous behavior:** Native silence gates and reported `no_speech_prob`
  used the final prompt row, after any language, task, or no-timestamps tokens.
  Custom vocabulary separately requested the SOT row for admission, so the
  two decisions could disagree about the same window.
- **Corrected behavior:** Both sequential and independent-window decoding
  always request the unfiltered SOT posterior and use it for silence decisions,
  reported no-speech probability, and vocabulary admission. The internal
  prefill API requires the SOT position, including after carried prompt text.
  Only the SOT and final rows are projected; the final row still supplies
  next-token logits. Their shared transformer pass and KV continuation are
  unchanged, and logits profiling includes both projected rows.
- **Oracle:** OpenAI Whisper captures `logits[:, self.sot_index]` before
  selecting the final row for generation:
  [pinned decoding.py](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/whisper/decoding.py#L680-L706).
- **Intentional transcript change:** A high SOT no-speech probability can now
  suppress a low-confidence window whose final prompt row predicts text.
  Conversely, a later prompt row predicting silence cannot hide speech at
  SOT. Confident speech still overrides the no-speech gate, and the request
  thresholds are unchanged. Prompts whose SOT is already the final token,
  including English-only timestamp prompts, retain their previous posterior.
- **Evidence scope:** Model-free regressions exercise conflicting SOT/final
  predictions, confidence overrides, vocabulary admission, carried prompts,
  f32 and f16/int8-output projections, unchanged generation logits and KV
  continuation, and invalid SOT positions without state mutation. They do not
  establish corpus WER, a measured hallucination reduction, or a performance
  improvement; real-model qualification remains separate.
- **Review date:** 2026-12-06

## DISC-023: Explicit native history limits retain decoder generation capacity

- **Previous behavior:** A nonnegative `--max-context` could exceed half the
  model's text context. A long initial prompt or rolling history could then
  exhaust positional capacity during prefill or partway through generation,
  failing the transcription request.
- **Corrected behavior:** Explicit nonnegative limits are capped at
  `n_text_ctx/2`, matching whisper.cpp's
  [history-budget calculation](https://github.com/ggml-org/whisper.cpp/blob/197887742188b0ca0368e350b6815e57a80e1375/src/whisper.cpp#L7100-L7102).
  That history budget already includes `sot_prev`. The remaining positions
  accommodate the longest four-token SOT/language/task/no-timestamps suffix
  and the existing `n_text_ctx/2 - 4` generation budget, including the last
  forwarded token in greedy and beam decoding.
- **Compatibility:** Unset and negative requests retain the model limit and
  existing tiny.en policy; zero still disables carry. Smaller explicit limits
  retain their behavior. Truncation preserves the existing static-prompt and
  rolling-tail ordering. Generation length and request token budgets do not
  change. Oversized limits may now use less history than a previously
  successful short decode, so transcript equivalence is not claimed for them.
- **Evidence scope:** Model-free tests cover request-limit semantics and use
  the actual synthetic decoder, multilingual prompt builder, and carried-prompt
  helpers to fill a 32-position context through the complete continuation.
  Cases include limits just above half, at full capacity, and `i32::MAX`,
  with and without a static initial prompt. The next token still reaches the
  decoder's real context-limit error. These tests do not measure speech
  accuracy, long-form WER, or performance.
- **Review date:** 2026-12-07

## DISC-024: DTLN uses the recurrent activation serialized by the 500h model

The converted normalized 500h HDF5 checkpoint contains weights only. The
corresponding upstream TensorFlow 2.2.0 SavedModel explicitly records
`recurrent_activation="sigmoid"` on `lstm`, `lstm_1`, `lstm_2` and
`lstm_3`. Earlier conversion receipts inferred hard sigmoid from a historical
Keras default. Both native separator stages now use logistic sigmoid for the
input, forget and output gates. Existing converted tensor bytes remain valid.
New receipts use version 2 to distinguish the corrected model contract.
This changes audio produced by model-enabled DTLN separation.

The model regression compares every output sample to an independent serving
graph evaluation with an absolute tolerance of `1e-4`. Its synthetic input
covers 13 consecutive overlapping frames and exercises carried state in
all four layers. The reference came from TensorFlow CPU 2.18.1 running the
[`DTLN_norm_500h_saved_model` at the pinned upstream revision](https://github.com/breizhn/DTLN/tree/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc/pretrained_model/DTLN_norm_500h_saved_model).
The serialized graph SHA-256 is
`9dad8f2a52cfd174150cbb73b23afbc34bceb3628a5096024848dfdbec1fbef3`.
The HDF5 checkpoint and tensor payload pins are separate from the graph.

To reproduce the reference with NumPy and TensorFlow on CPU, load one fresh
copy of the upstream SavedModel and preserve its state between calls:

```python
infer = tf.saved_model.load("pretrained_model/DTLN_norm_500h_saved_model").signatures["serving_default"]
x = np.array([((7*i % 128) - 64)/256 + ((3*i % 29) - 14)/128
              for i in range(2048)], dtype="<f4")
y = np.zeros_like(x)
for i in range(0, len(x) - 511, 128):
    block = tf.constant(x[None, i:i+512])
    y[i:i+512] += infer(input_1=block)["conv1d_1"].numpy().reshape(512)
```

The committed little-endian f32 output has SHA-256
`cb75673cae7f4d70f3e564dadfca3976b17fdddbcf27e871a124b9167ae9b9fe`.
With the converted weights in `FRANKEN_WHISPER_DTLN_WEIGHTS`, run
`cargo test --lib real_weights_match_normalized_500h_tensorflow_saved_model -- --ignored`.
This measures numerical fidelity on a synthetic input. Perceptual speech
quality and downstream transcription accuracy require separate evaluations.

- **Tracked by:** GitHub issue #12.
- **Review date:** 2026-12-08

## DISC-025: A lone closing timestamp does not skip speech that follows it

- **Reference:** When a window's output ends in one unpaired timestamp, whisper.cpp
  (and OpenAI's decoder) takes it to mean that nothing follows and moves on to the
  end of the 30 s window.
- **Problem:** The model also ends that way in the middle of speech. On a 3 h 46 min
  call with large-v3-turbo, 12 of 489 windows skipped more than 2 s like this,
  118 s in all. Speaker detection marked 109 s of it as speech, and another run of
  the same recording has 402 words there. The worst window returned five tokens for
  its first second and skipped 29 s. Nothing reported it, because each window had
  returned some text. Eleven of the twelve had an average log-probability above
  -0.3, so whisper.cpp's quality retry would not have caught them either.
- **Our behavior:** The decoder compares the rest of the window with the part it
  transcribed. If at least 1 s of the rest is within 12 dB of that speech, and the
  window has quiet moments as speech does, decoding continues from the timestamp.
  Otherwise the rest is skipped as upstream does. It is also skipped when the window
  wrote more than 25 letters for every second before the timestamp: then the time is
  wrong, not the text, and the text already covers the rest. After three closes
  in a row within 5 s of their window's start, the decoder gives up on that window
  and reports the rest in `dropped_windows`.
- **Thresholds:** In that call, skips that lost speech held at least 1.4 s of audio
  that loud and harmless skips at most 0.8 s. They come from one recording. The
  fastest of 1,900 windows with right times held 18 letters a second, the slowest
  one with a wrong time 50.
- **Scope:** Timestamp mode, greedy and beam. The engine's no-timestamp mode
  (`DecodeParams::timestamps = false`) has no timestamp to continue from.
- **Tests:** `speech_continues_only_when_enough_of_the_rest_is_as_loud_as_the_decoded_part`,
  `a_paragraph_cannot_close_within_seconds`.
- **Review date:** 2026-12-19

## DISC-026: `--no-timestamps` hides the times and leaves decoding alone

- **Reference:** `whisper-cli -nt` switches the decoder to no-timestamp mode. It
  then has no timestamp to resume from and moves on 30 s at a time, so whatever a
  window's text did not reach is lost. Nothing reports it.
- **Previous behavior:** The native engines did the same. On six LibriSpeech
  test-clean readers (1,677 words) it cost whole passages of 30 to 60 words:

  | Word errors | default | `--no-timestamps` |
  |---|---|---|
  | fw, large-v3-turbo | 2.6%, 71 s | 15.7%, 68 s |
  | fw, tiny.en | 5.7%, 12 s | 16.2%, 10 s |
  | whisper.cpp, tiny.en, matched greedy | 5.9%, 13 s | 16.8% (`-nt`), 11 s |

- **Our behavior:** The native engines decode with timestamps and remove the times
  from the result, so the words are those of the default run. Speculative runs
  already did this.
- **Unchanged:** `DecodeParams::timestamps = false` remains the engine's
  no-timestamp mode for library callers, benches and `PROBE_NO_TS=1`. The matched
  ratios against `whisper-cli -nt` were measured there. The external whisper.cpp
  bridge still passes `-nt`.
- **Tests:** `gated_hiding_the_times_does_not_change_the_text`, and the decoder
  setup test of each native engine.
- **Review date:** 2026-12-19

## DISC-027: Decoded text is not carried from one window to the next by default

- **Reference:** whisper.cpp and OpenAI's decoder give each 30 s window the tokens
  decoded before it, timestamps included. whisper.cpp's `no_context` only forgets
  text from earlier calls.
- **Previous behavior:** The native engine carried the text but dropped its
  timestamps. That taught the next window to write none, and a window that closes
  no timestamp is lost or has to be decoded again. It was the cause of bd-r0qd,
  which had been put down to the int8 encoder. tiny.en had a separate rule that
  carried nothing.
- **Measurement:** Six LibriSpeech test-clean readers, 8 minutes each, 7,355 words,
  greedy, no fallback, Apple M5 Ultra:

  | Word errors (extra words) | tiny.en | large-v3-turbo |
  |---|---|---|
  | fw, nothing carried | 5.5% (60) | 2.3% (14) |
  | fw, text without timestamps (old default, turbo) | 6.2% (127) | 3.4% (75) |
  | fw, text with timestamps | 5.0% (46) | 3.6% (106) |
  | whisper.cpp 1.8.6, with its context | 5.3% (57) | 3.9% (113) |
  | whisper.cpp 1.8.6, `-mc 0` | 5.7% (60) | 2.3% (13) |

  Without timestamps 98 of tiny.en's 113 windows were decoded twice; with them,
  none. The extra words are mostly a phrase or sentence repeated over and over.
  whisper.cpp's own defaults (beam 5, fallback) bring turbo to 2.5%, still above
  greedy decoding without context.

  A 3 h 46 min two-person call, large-v3-turbo, sequential engine, one build
  (0d7a8870): with nothing carried, 40,555 words in 506 windows; with everything
  carried (`--max-context -1`), 13,874 words in 659 windows. The call opens with
  24 s that the model tags as a sound effect, and with the tag carried, every
  later window wrote the same tag every 2 s to the end: 13,836 of 13,874
  segments. No window was decoded again and nothing warned. Such a window now
  fails the loop test and is decoded again without the context (DISC-028,
  bd-7w9j): with everything carried the call keeps 41,366 words in 679 windows,
  5 of them decoded twice, and the tag stops at 22 s as it does without context.
- **Our behavior:** Nothing is carried unless the request sets `--max-context`.
  Then the context holds timestamps, as upstream's does. The user's `--prompt`
  reaches the first window, and every window with `--carry-initial-prompt`.
- **Cost:** tiny.en would be about half a point better with the context. One rule
  for every model was worth more than that.
- **Tests:** `gated_decoded_text_is_carried_only_on_request_and_with_its_timestamps`.
- **Review date:** 2026-12-19

## DISC-028: A window that a prompt leaves without text is decoded again without it

- **Reference:** whisper.cpp puts `--prompt` before the first window as bare text
  tokens, and before every window with `--carry-initial-prompt`. It keeps what the
  window yields: a window judged silent is dropped, and one that closes no
  timestamp only goes through the temperature fallback, which is off here
  (DISC-005).
- **Problem:** The prompt is part of what the model hears. Bare text teaches
  tiny.en to write no timestamps. A list of names pushed one reader's no-speech
  probability to 0.62 against a threshold of 0.6, and 30 s of clear speech were
  dropped without a warning. Under a carried prompt tiny.en also wrote two words
  and closed them 23 s later.
- **Our behavior:** A window that carries a prompt and comes out silent, closes no
  timestamp, writes less than a token a second over 5 s or more, or loops is
  decoded once more without the prompt. A window loops when its last 32 tokens
  fail whisper.cpp's entropy test (below 2.4), the test its temperature fallback
  uses; carried context can make every window copy one tag (DISC-027, bd-7w9j).
  `FW_RETRY_FAILED_WINDOW=0` turns this off. Windows without a prompt never enter
  it. The prompt stays bare tokens: given as one timed segment instead, a list of
  names made large-v3-turbo count from 1 to 14 over 29 s of speech, and on 24
  starts in mid-speech it lost more words than the bare prompt.
- **Measurement:** Six LibriSpeech test-clean readers, 48 minutes, 7,355 words,
  greedy, no fallback, a prompt of ten names that the readers say 11 times. Cells
  are word error rate, then windows decoded twice, then names written correctly.

  | | tiny.en | large-v3-turbo |
  |---|---|---|
  | no prompt | 5.5%, none, 8 | 2.3%, none, 9 |
  | `--prompt`, before | 5.5%, 4 of 109 | 2.3%, none |
  | `--prompt`, now | 5.5%, 4 of 109, 8 | 2.3%, none, 9 |
  | `--carry-initial-prompt`, before | 8.1%, 71 of 113 | 2.3%, none |
  | `--carry-initial-prompt`, now | 5.8%, 72 of 110, 9 | 2.3%, none, 9 |

  With the prompt carried, tiny.en also writes 2 names where nobody says one.
  The loop test changed no text on these readers, in any of the four ways of
  running (no prompt, `--prompt`, `--carry-initial-prompt`, `--max-context -1`)
  with either model, and each run decoded as many windows twice as before. For a
  call where it mattered, see DISC-027.
- **Cost:** Most windows of a carried prompt are decoded twice with tiny.en, and a
  prompted window that is really silent is decoded twice with any model. So is
  one that loops: 5 of 679 on the call in DISC-027.
- **Tests:** `gated_a_carried_prompt_costs_no_speech`,
  `a_few_words_over_many_seconds_are_next_to_nothing`,
  `a_tag_copied_from_carried_context_loops_and_speech_does_not`,
  `gated_a_tag_in_carried_context_cannot_replace_the_speech_after_it`.
- **Review date:** 2026-12-20

## DISC-029: A nearly empty window of low confidence is decoded again at a low temperature

- **Reference:** whisper.cpp decodes any window that fails its quality gates again
  at temperatures from 0.2 to 1.0. With `-nf` it keeps the first decode, whatever
  it says.
- **Problem:** A long noise before the first word can end in a near-tie. After 24 s
  of beeps large-v3-turbo wrote "The End" over 0 to 29.98 s at an average log
  probability of -1.57, and the first 6 s of speech were lost. The two best first
  tokens stood at 0.11 each, and whisper.cpp 1.8.6 with `-nf` writes the same line
  or the speech depending on its attention kernel. After 24 s of pink noise all four
  of its variants lose the speech. The engines agree; the model is unsure.
- **Our behavior:** With the ladder off (DISC-005), one kind of window still gets its
  rungs up to 0.5: a greedy one with timestamps and no prompt that writes less than a
  token a second over 5 s or more and fails the quality gates. The first retry that
  passes the gates replaces it. If none does, the first decode stands. A window with
  a prompt has its own retry (DISC-028). The sampler is seeded, so a run repeats.
  `--no-fallback`, `FW_RETRY_FAILED_WINDOW=0` and any setting that turns the whole
  ladder on switch this rule off.
- **Measurement:** With the whole ladder on, large-v3-turbo kept all five sentences
  after the beeps with one retry and after the pink noise with two; with it off, four
  of five in both. The rule alone, on x86, with both models and 14 clips (noises, noise
  before speech, 48 minutes of LibriSpeech): turbo kept all five sentences after the
  beeps instead of four, and the other 27 transcripts did not change. On an Apple M4 Pro
  with the Metal encoder, turbo kept all five sentences after the beeps and after the pink
  noise with the rule, and four of five with `--no-fallback`, where the window again
  reads "The End".
- **Cost:** At most the ladder's low rungs for each such window. The encoder does not
  run again.
- **Tests:** `gated_turbo_hears_speech_after_a_long_noise` (the speech is heard, and when no
  retry can pass the gates the first decode stands), `a_few_words_over_many_seconds_are_next_to_nothing`.
- **Review date:** 2026-12-22

## DISC-030: Large matrix products on x86 add in the order of FrankenTorch's own kernel

- **Reference:** Until now every large `f32` product on x86 went to the
  `matrixmultiply` crate, and `FW_MATMUL_BLOCKED=0` still sends it there.
- **Our behavior:** On processors with AVX2, FMA and F16C, a product of at least 24
  rows, 64 columns and 2^24 multiplications takes
  `ft_kernel_cpu::matmul_f32_fastest`. It sums blocks of 256 products from fixed
  starting places, so the last bits differ from `matrixmultiply`'s but do not depend
  on the number of threads. This reaches the encoder's layers and, for long
  enough stretches of audio, Sortformer's. The encoder's attention takes the same
  kernel through `ft_kernel_cpu::sdpa_forward_f32_fastest`, from 24 queries and 2^20
  multiplications a head. The decoder's scores for one token have a single column and
  keep their route, and so do ARM, WebAssembly and products that Metal takes.
  The encoder's layers keep the file's `f16` weights (bd-l2dc), which the same kernel
  widens (`matmul_f32_by_half_columns`): the bits of the `f32` copy, but products of
  every size take it. So short live windows of the small models differ in the last
  bits as well.
- **Reason:** `matrixmultiply` packs the right matrix again for every tile, and the
  encoder spends nearly all its time in these products and its attention (bd-jg6n).
- **Measurement:** On an EPYC 7282, tiny.en and large-v3-turbo made the same words on
  both routes from six LibriSpeech readings (1,677 words), 6.4% and 3.0% of them wrong,
  and Sortformer's reports on 61 s of two readers were equal in every field at 1, 4
  and 16 threads. For the times see `docs/PERF_LEDGER.md`, 2026-12-22.
- **Tests:** in FrankenTorch,
  `blocked_product_agrees_with_the_plain_sum_at_every_edge`,
  `blocked_product_has_the_same_bits_at_any_thread_count`,
  `blocked_product_is_for_large_products_with_enough_rows_and_columns`,
  `blocked_attention_agrees_with_the_plain_sum_at_any_thread_count`. Here
  `f16_weights_stay_f16_where_the_product_widens_them`; the run reports name such
  layers `f16_weights`, which `gated_encoder_execution_reflects_every_int8_gate_tiny_en`
  and the two dispatch tests of the native backends expect on these processors.
- **Review date:** 2026-12-22

## DISC-031: The decoder's block product adds in one order on every platform

- **Reference:** Until now `nn::gemv_i8w_f32a_blocked`, the decoder's second MLP
  product, had two orders of addition. On x86 with AVX2 the 32 products of a block
  were added in eight lanes; everywhere else one after the other.
- **Our behavior:** Every platform adds as the AVX2 version does. The results on x86
  keep their bits. On ARM and WebAssembly the last bits of this product change, and
  with them possibly a word.
- **Reason:** A processor cannot add eight products at once if each sum has to wait
  for the one before. On an Apple M4 Pro the product took about four times as long
  in the old order as in the new one, and it is the decoder's largest matrix that
  runs on one thread (bd-iyj6).
- **Measurement:** Apple M4 Pro, release builds before and after, six LibriSpeech
  test-clean readers of 2 minutes (1,677 words), greedy. tiny.en: 3 of 6 transcripts
  change; 80 words wrong or missing instead of 79, 17 extra both times. The CPU encoder
  gives the same result, so the decoder is the cause. large-v3-turbo with
  `FT_METAL_MPS=0`, so that only the decoder differs: 4 of 6 transcripts change, 37 + 6
  instead of 38 + 6. Most of these changes are commas and capitals. In two readers 72
  more words stand in stretches of 25 or more words without a punctuation mark (729
  instead of 657); with MPS (DISC-033) it is 675. Whisper writes such stretches on its
  own: whisper.cpp 1.8.6 writes 613 such words without carried context and 719 with it.
- **Tests:** `block_scaled_product_adds_in_one_order_everywhere`,
  `quantized_cohort_gemvs_match_scalar_rows_bit_exact`.
- **Review date:** 2026-12-22

## DISC-032: A line after a pause begins at the time the model opens it with

- **Reference:** whisper.cpp 1.8.3, the pinned version. After a line it skips the
  second of two times in a row and lets the next line begin at the first
  (`t0 = t1`). whisper.cpp 1.8.6 and OpenAI's `transcribe.py` use the second.
- **Our behavior:** As 1.8.6 (`build_segments`). Three cases differ from it. If the
  opening time is not before the line's end, or the times run backwards, the line begins
  where the one before ended. If the word aligner hears the whole first word before the
  opening time, the line begins with that word, but not before the end of the line
  before. And with word times, the first word of a line begins no earlier than its line.
- **Reason:** The pause belongs to neither line. With the old rule subtitles appeared
  during the silence, words without times of their own were spread over it, and a pause in
  which someone speaks without text could not be reported. The second and third case keep
  every line longer than nothing and its words inside it; live commits need that.
- **Measurement:** `docs/NEGATIVE_EVIDENCE.md`, 2026-12-22. The text of the lines does
  not change.
- **Consequence:** `examples/incumbent_ab.rs` compares word starts with the pinned 1.8.3
  and refuses a row if more than 5% differ by over 750 ms. The first words of lines after
  a pause now count there: 2.8% of the words of the readings above begin over 0.2 s later
  than before, in one of them 7.9%. The limit stays; 1.8.6 as the pinned version would
  end the difference. Speaker segments begin with their lines, and the speaker-count
  shares made from them change with them; the speaker model's turns do not. On the two
  readers every line kept its speaker.
- **Tests:** `segments_keep_the_pause_between_two_times`,
  `a_word_after_a_pause_begins_with_its_segment`.
- **Review date:** 2026-12-22

## DISC-033: The Metal encoder multiplies with Apple's MPS

- **Reference:** Until now FrankenTorch's own Metal kernels ran the matrix products of
  the encoder on Apple Silicon. They round the activations of each linear and the keys
  and values of attention to f16; the sums are f32.
- **Our behavior:** From macOS 13 on Apple's `MPSMatrixMultiplication` runs these
  products on f32 activations, with the projection weights resident as f16, and
  nothing is rounded to f16 on the way. `FT_METAL_MPS=0` brings the own kernels back.
  Models narrower than the Metal encoder's width gate, such as tiny.en, run on the CPU
  and do not change.
- **Reason:** A 30 s window of large-v3-turbo takes 0.49 to 0.53 s instead of 1.10 to
  1.47 s on an Apple M4 Pro (bd-453z, `docs/PERF_LEDGER.md` 2026-12-22).
- **Measurement:** Mac mini with an M4 Pro, the same release build with and without
  `FT_METAL_MPS=0`, large-v3-turbo, greedy, six LibriSpeech test-clean readers of 2
  minutes (1,677 words). 4 of 6 transcripts change; 37 words wrong or missing and 6
  extra either way. The changes are commas and capitals, and one word is spelled
  differently ("spilligot", "spilligote"). Words in stretches of 25 or more words
  without a punctuation mark: 675 with MPS, 729 without. On the 61 s of two readers the
  last word becomes "hedge" instead of "Hedge."; the CPU encoder also writes "hedge."
  there.
- **Tests:** FrankenTorch `mps_w16_kernel_is_exact_and_repeatable_or_unavailable`,
  `mha_mps_matches_cpu_and_repeats_or_unavailable`; here
  `metal_encoder_precision_follows_the_kernels_rounding`.
- **Review date:** 2026-12-22

## DISC-034: On Windows the exponentials no longer come from MinGW

- **Reference:** The Windows program (`x86_64-pc-windows-gnu`, the target of the
  released `fw.exe`) took `expf` from MinGW, an x87 routine (`frndint`, `f2xm1`,
  `fscale`). Linux and macOS take it from their C library; glibc and musl use the
  numbers of Arm's optimized-routines.
- **Our behavior:** On that target `ft_kernel_cpu::exp_f32` is a Rust version of those
  numbers, never more than one step from the correctly rounded value. It serves the
  sigmoids, the decoder's token probabilities and the attention of ECAPA.
  The softmax rows of the attention and of Sortformer go through `exp_and_sum_f32`,
  which on processors with AVX2 and FMA takes eight values at a time with the steps of
  glibc's `expf` for such processors. Elsewhere `exp_f32` stays `f32::exp`, bit for
  bit, and with glibc `exp_and_sum_f32` gives the bits of one call after the other.
- **Reason:** MinGW's `expf` takes tens of nanoseconds a call. On a 4-core laptop the
  encoder of tiny.en took 1.26 to 1.47 s for a 30 s window with it. Replacing it in the
  attention alone (`FT_SDPA_POLY_EXP=1`) brought that to 0.65 to 0.73 s (bd-fmue,
  `docs/PERF_LEDGER.md` 2026-12-23).
- **Measurement:** Windows 11 laptop (i7-8650U), greedy, `--language en`, no speaker
  labels. Old program 461e719e against e43cc120 (`exp_f32`) and a89e0ce3 (also
  `exp_and_sum_f32`); both carry other engine changes as well (the ledger entry lists
  them). JFK with tiny.en (9 runs) and large-v3-turbo: unchanged. Two
  readers (61 s) with tiny.en keeps its 120 words, but its end is split differently:
  "Heaven." / "A good place to be raised to..." / "Hedge." (54.8 to 59.8 s) becomes
  "Heaven, a good place to be raised to..." / "Hedge." (54.8 to 60.67 s). With both
  new programs the transcript of two readers is the Linux one exactly: all 19 lines,
  times and text, against Linux builds of a89e0ce3 and of ffa1147b on an AMD EPYC. On
  six LibriSpeech test-clean readers of 8 minutes (7,355 words) tiny.en with a89e0ce3
  gives the Linux transcript exactly on all six (lines, times and text); the old program
  differs from Linux in the words themselves on all six. Word errors: 405 (5.51%) with
  the old program, 386 (5.25%) with the new one and on Linux; fewer on four readers,
  the same on one, 41 instead of 38 on one. The speaker model's output on two readers
  (turns and lanes) is the same with all three programs. So the old Windows output was
  the one that differed, and this change brings Linux's back.
- **Tests:** FrankenTorch `exp_f32_table_is_within_one_step_of_the_rounded_value`
  (every 1,021st value of the whole range, both signs, and the ends) and
  `exp_and_sum_f32_has_the_bits_of_single_calls`, run on Linux x86.
- **Review date:** 2026-12-23
