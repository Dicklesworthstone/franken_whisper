# Real-Time Streaming Architecture (`fw robot listen`)

Reference for the live streaming subsystem (epic `bd-rt-listen-epic-polh`). The
agent-facing quickstart and event contract live in
[README → Real-Time Streaming](../README.md#real-time-streaming-fw-robot-listen);
this document is the architecture, design-rationale, tunables, and
failure-mode reference. Measured latency or quality claims trace to
`docs/PERF_LEDGER.md`; configured buffer durations and model context geometry
describe the implementation, not measured performance.

---

## 1. What this is

A single-threaded live driver (`run_listen_session`, `src/listen.rs`) composing
independently tested pieces:

```text
capture source ──► resampler ──► SessionBuffer ──► StreamingVad ──► step decode ──► EmissionPolicy ──► NDJSON events
  (cpal mic /        (to 16 kHz     (bounded rolling   (20 ms causal     (native engine,    (AlignAtt /         (stdout,
   ffmpeg /           mono f32)      buffer)            energy VAD)       AudioCtxPolicy     EndpointCommit /    explicitly
   stdin-pcm /                                         │                 Auto; greedy       LocalAgreement)     flushed)
   file-replay)                                        │                 + attn tap)
                                                       ▼
                                              utterance lifecycle (speech_started … utterance_end)
                                                       ▼
                                     confirm lane (background quality model)  +  SQLite persistence
```

It bypasses the 10-stage orchestrator **on purpose**: pipeline stages are
path-typed end-to-end (`PipelineIntermediate` carries `Option<PathBuf>`) with
fixed wall-clock budgets per stage — structurally wrong for an unbounded live
session. This was decided in the epic bead; do not relitigate it here.

Native file transcription also publishes completed ASR-window previews through
sequenced backend stage events; its final `run_complete` remains authoritative
after postprocessing. The live driver has a separate session lifecycle and
writes NDJSON directly, one event per line, flushed immediately. With
`--diarize`, contiguous resampled PCM also feeds an independent bounded speaker
worker before VAD or utterance trimming can discard silence or context.

## 2. Design decisions and their rationale

### 2.1 AlignAtt is the emission policy; LocalAgreement ships as fallback

Published SOTA for incremental Whisper-style decoding:

- **Simul-Whisper** (Interspeech 2024, arXiv 2406.10052): 1 s chunks,
  ~1.5% absolute WER cost against offline decoding.
- **SimulStreaming** (IWSLT 2025 winner, arXiv 2506.17077): ~5× faster than
  LocalAgreement-based whisper_streaming.
- **WhisperLiveKit** made AlignAtt its default policy.

The decoder exposes the alignment-head attention used by AlignAtt through
`DecodeParams::record_token_attn`. Greedy and sampled decodes record focus
as tokens are generated. With beam search (for example,
`FW_BEAM_SIZE=4 fw robot listen`), the decoder first selects a transcript,
then replays its accepted tokens against the same audio and prompt to recover
their focus. This adds decoder work on the live step. Rejected hypotheses
cannot move the commit boundary. The final sampled token is held back when
its attention was not observed.

The default applies the attention rule at SEGMENT grain: the token-prefix rule yields a
safe time boundary, and whole segments ending before that boundary commit.
The final segment stays mutable until audio closes.

`--alignatt-grain word` opts into sub-segment commits. It binds a contiguous
safe BPE-token prefix to real DTW word boundaries, preserving UTF-8 characters
split across tokens and holding the final word until its continuation is
known. Every token backing a word must clear the attention holdback; a missing
tap or unsafe token blocks everything after it. If word timings are missing,
overlap, fall outside their segment, or do not match the emitted text, the
policy falls back to the existing segment rule. This conservative check can
also hold valid text when DTW and segment timing disagree. Session headers
identify this opt-in policy as `alignatt-word`; the `transcript.delta` and
`utterance_end` schemas are unchanged.

A segment commit moves the start of the next decode past the committed audio.
A word commit does not: the rest of the audio would often be a fraction of a
second with nothing before it, and Whisper fills such clips with invented
words (bd-ncwi). Under word grain and both LocalAgreement policies every
decode covers the open utterance from its start. The policy lines the new
words up with those it has committed, by the fewest word edits and then by
time, and releases what follows. Committed text stays as it was first written
even when a later decode words it differently.

On the shortened window of a step Whisper can write a phrase twice. When three
or more words come back directly after themselves, word commits stop before the
second copy and segment commits wait. A later decode settles it, at the latest
the one that closes the utterance, which commits everything it wrote.

Word grain adds a DTW alignment forward to fast-lane decodes. It enables earlier
commit boundaries within a segment but is not a measured latency improvement:
the extra compute can outweigh the reduction in waiting on a given host/model.
Model-free regressions cover exact append-only reconstruction, BPE/UTF-8
boundaries, missing/unsafe taps, and window offsets. Model-backed WER, silence
hallucination, and end-to-end latency qualification remain required before any
default change. The library exposes `AlignAttPolicy::with_grain` and the shared
`live_policy::AlignAttGrain::step`. Apple Live offers the same choice in the
Live Dictation panel. The C ABI accepts `"alignatt_grain":"word"` in
`fw_live_decode_pcm` options. Both default to segment commits.

LocalAgreement-2 (`--policy local-agreement`, arXiv 2307.14743, ~3.3 s average
lag, double decode) ships as model-agnostic insurance and A/B baseline — never
the default. It needs nothing from decoder internals: every decode covers the
open utterance from its start, so two consecutive ones are directly comparable,
and the complete segments inside their longest common prefix commit.
`--policy local-agreement-word` commits whole words instead, cut at DTW word
ends.

`--policy endpoint-commit` is the zero-intelligence control arm the latency
harness keeps forever: mutable partials every step, one commit at utterance
close.

### 2.2 Dynamic encoder context is the big per-tick lever

Encoding a full padded 30 s window dominates per-tick cost (~1.8–2.6 s turbo,
~0.65 s tiny.en; PERF_LEDGER). Padding mainly suppresses hallucinations on
tail silence (NPUsper, arXiv 2607.01108) at roughly 3.8× the encode cost. The
live driver instead:

- runs each mid-utterance step decode with `AudioCtxPolicy::Auto` — encoder
  context tracks the live slice, floored at `AUTO_MIN_ENC_CTX` = 512 frames to
  avoid repetition loops from an under-conditioned encoder (probe:
  `audio_ctx_auto_probe`: Auto tracks Full's text on jfk slices at 2–4× less
  decode);
- replaces padding's hallucination protection with VAD gating plus the
  quality-confirm lane;
- keeps the utterance-CLOSE endpoint decode at `AudioCtxPolicy::Full` (batch
  grade, full 30 s padding semantics) so committed utterance text gets the
  conservative treatment.

The general `DecodeParams::audio_ctx` machinery continues to be tuned in
`bd-rt-audio-ctx-n4dj`.

### 2.3 Bounded rolling buffer, not seek-resume

Cross-attention K/V is invalidated whenever encoder input grows, so carrying
decoder state across ticks buys little for a large engine change
(investigation conclusion recorded in `bd-rt-buffer-a6l5`). The shipped shape:

- bounded 16 kHz mono rolling buffer, default cap 12 s (`--max-buffer-sec`),
  trimmed at COMMITTED word boundaries minus a 200 ms keep-back margin
  (mirroring whisper.cpp `--keep`) so a word is never clipped at the seam;
- neither lane is told what was said before. Given its own earlier words, a
  greedy fast model repeats them, and the quality model gains nothing (bd-vb6o;
  measurements in `docs/NEGATIVE_EVIDENCE.md`);
- exact session clock: buffer index → absolute session time via a
  trimmed-samples counter in SAMPLES (never floats), consistent under
  arbitrary push/trim sequences; the resampler's sub-5 ms group delay is
  deliberately ignored (far below the 20 ms mel frame);
- silence retention: trims keep at least `min_tail_sec` of audio so speech
  onset after long silence still receives its full VAD pre-pad;
- allocation-stable: front trims use `Vec::drain` (memmove in place, capacity
  never shrinks) — after warmup the buffer stops allocating (asserted by test).

This is the published pattern (whisper_streaming, SimulStreaming
`--audio_max_len`, whisper.cpp stream `--length`/`--keep`). It turns O(n²)
"re-decode a growing file" into O(1) per step over a bounded window.

### 2.4 Append-only committed text

Industry streams converged on interim-results-plus-finals (Deepgram interim
results with `speech_final` endpointing; AssemblyAI partials with
`UtteranceEnd`; OpenAI Realtime incremental deltas). All allow revising what
was already shown. That is hostile to agents acting on durable state: anything
consumed must be re-writable.

The live contract splits the stream instead:

- `transcript.delta` is append-only: concatenating an utterance's deltas IS
  its committed transcript, and committed text is NEVER rewritten. Retraction
  count is zero by construction (verified in the latency campaign). Its
  `tokens` field counts what the policy committed: whole segments by default,
  words under word grain and LocalAgreement (characters in scripts written
  without spaces), model tokens under `endpoint-commit`.
- `transcript.partial` is the explicitly mutable preview garnish — safe to
  display, unsafe to persist.
- `utterance_end` is the act-now signal (the Deepgram `speech_final` /
  AssemblyAI `UtteranceEnd` analog), carrying the full committed text.

Consumers key durable actions on deltas + `utterance_end` and treat partials
as ephemeral.

If the microphone disconnects, a capture subprocess fails, or stdin ends
inside a PCM frame, the session drains complete buffered frames, flushes the
resampler, and makes a bounded attempt to finish any open utterance. Its
`utterance_end` carries the text recovered up to that point. The terminal
`run_error` reports the original capture failure. A failure during that last
decode emits `endpoint_flush_failed` and preserves earlier committed words.

A fatal fast-model error during a step or endpoint closes the active utterance
with `reason: "session_end"` and `decode_error_code`. Its deltas and final text
contain the words already committed. A partial preview can still contain
additional words that the model never confirmed. The session then returns the
original decoder error. Persistent sessions save the utterance and the error
in sequence.

An incomplete native decode is not an authoritative prefix. If the engine
reports a dropped window, every surviving word from that step stays mutable,
the audio origin does not advance, and LocalAgreement discards its comparison
history. A later complete decode can retry the retained audio normally.
`listen.warning {reason: "fast_decode_incomplete"}` exposes every dropped
interval in session time with the native reason, confidence statistics, and
retry status. Identical consecutive step gaps are deduplicated; the state
retains only one decode's identities, not a growing session history.

At an endpoint, retention/length limit, EOF, or cancellation, finalization
preserves surviving words and emits any unresolved gaps again with
`detail.phase: "final"` and `action: "retained_surviving_text"`. An
`utterance_end` with such a warning must not be treated as a complete
transcription. The audio buffer remains bounded; this handling does not
guarantee recovery of permanently undecodable speech or retain a recording.

### 2.5 The confirm lane never blocks the live lane

Background worker re-transcribes each CLOSED utterance with the quality model
(default `large-v3-turbo`, loaded lazily on first use), compares via the batch
CorrectionTracker, and emits `transcript.confirm` / `transcript.correct`
keyed by `utterance_id`. These verdicts may arrive after their
`utterance_end`; ordering discipline is identical on the in-loop drain and the
terminal drain. Bound the lane: more than `--confirm-queue-bound` (default 4)
unconfirmed jobs drops the OLDEST with a `confirm_lag` warning; session end
waits at most `--confirm-drain-sec` (default 10 s) before abandoning in-flight
jobs with a `confirm_drain_timeout` warning.

Confidence comparison retains the measured confidence of source segments
backing the fast lane's committed text, including incremental and word-grain
commits. Mutable previews do not contribute. The utterance mean gives each
contributing source segment one vote, matching the quality lane's segment
mean; grouping several segments into one delta does not change their weight.
For valid quality output, when either lane lacks complete confidence evidence
in `[0, 1]`, only the confidence-difference criterion is skipped. Text WER and
edit-distance tolerances still confirm matching text, correct disagreements,
and recover speech missing from the fast transcript. Live verdicts expose
`drift.confidence_delta: null` in that case; a measured match remains numeric
zero. Missing metadata therefore cannot manufacture a confidence correction
or increase adaptive holdback by itself. Non-finite quality confidence remains
a malformed decoder result and emits `confirm_job_failed`, preserving the fast
transcript.

Unlimited unpaced `--source file-replay` (no `--realtime-pace`,
`--max-seconds 0`) is the deterministic evaluation mode: a full queue makes
the fast lane wait instead of dropping the oldest job, and normal EOF drains
every queued and in-flight confirm with no wall-clock cap (bd-fdk6). Its
verdict stream therefore does not depend on host speed. An explicit
`--max-seconds` keeps queue admission nonblocking so slow quality inference
cannot prevent the capture loop from reaching its listening deadline; its
final drain obeys `--confirm-drain-sec`, even if EOF arrives before the time
limit. Queue waits and both terminal drain modes observe Ctrl-C; cancellation
stops waiting for quality work while retaining the fast transcript. A bounded
drain releases queued audio and cancels active quality inference at its next
checkpoint. The `confirm_drain_timeout` detail records which drain ran
(`"drain": "bounded" | "until_idle"`).

The fast lane gives the last decode of a live utterance six times the median
latency of its most recent 31 step decodes, with a one-second minimum. That
decode uses the full encoder window, up to three times the work of a step.
When inference reaches a checkpoint after the deadline, the stream emits
`endpoint_flush_timeout` and closes the utterance with the words committed
so far. The quality lane can still review the complete buffered utterance.
Uninterrupted, unpaced file replay uses the full final decode unless a
wall-time limit was explicitly set with `--max-seconds`.

Ctrl-C and `--max-seconds` interrupt an active provisional decode at its
next native checkpoint. The session then stops capture. If the signal arrives
during an endpoint decode, the session finishes that same utterance under the
shutdown budget before processing the remaining boundaries from its capture read.
It drains microphone or stdin audio already accepted by the capture ring,
including any queued loss markers, and flushes the resampler. File replay
stops at its current read position. During shutdown, queued utterances
share the remaining endpoint budget and the fast lane skips partial updates.

Capture, persistence, or output errors also shut down the quality queue:
queued audio is released, an idle worker wakes and exits, and in-flight
inference receives cancellation at its next checkpoint. If a worker cannot
start or its decoder panics, the session emits a structured warning and
continues with the fast transcript. It does not keep accepting jobs into a
queue without a consumer. Cancellation during the terminal quality drain
retains the interrupted exit status.

A quality decode that omits a native window cannot confirm or replace the
fast transcript. It emits `confirm_decode_incomplete` and keeps the fast
words. Later utterances still receive quality verdicts. Its dropped-window
intervals use the same session timebase as fast-lane warnings, including
utterances after a trim.
These warnings carry metadata only, with no transcript text or PCM, and
follow the existing durable-event persistence path.

The live quality tracker releases each resolved fast transcript and correction
payload as soon as it returns the verdict. It retains unresolved comparisons,
monotonic correction IDs, and cumulative drift/latency statistics. It does not
keep a second transcript history for the entire session. Library
consumers can select `CorrectionHistory::PendingOnly` when they own published
verdicts, while the batch tracker's default retains resolved history for
inspection.

Enablement matrix (resolved up front so `session_start` is truthful):
`auto` ⇒ ON iff the turbo package is installed AND the fast lane did not fall
back to turbo (self-confirmation is meaningless); `none` ⇒ off; explicit spec
⇒ honored unless it names the effective fast model.

### 2.6 Crash-durable persistence with bounded pending state

One session = ONE run row (`backend = "native-listen"`), same SQLite store as
batch runs. Each transaction appends pending delta segments, stream events,
and newly closed utterance text atomically and bumps `runs.finished_at`
as "last known alive". A crashed session is recognizable as a listen run
whose events lack the session-end marker. Mutable `transcript.partial`
events are deliberately NOT persisted (unlike batch, where every event is
kept) — the divergence is documented in the storage row-type docs
(`src/storage.rs`). `--no-persist` disables; `--db` selects the store.

Healthy stats heartbeats flush immediately. Committed deltas and events also
flush every five seconds, independently of VAD and `--stats-interval-sec`, or
once the pending batch reaches 64 rows or 256 KiB. A periodic flush can persist
an open utterance's exact delta/event prefix; it appends transcript text only
when that utterance actually closes.
Corrections and later closure therefore do not duplicate an earlier prefix.
Each write remains one atomic savepoint transaction.

A failed transaction retains the exact pending batch for retry, with a
five-second backoff for automatic retries. The buffer is limited to 1,024
combined segment/event rows and 4 MiB of accounted pending data. Before
admitting an item that would cross either bound, the sink retries
the write; if storage still fails, the session ends with a storage `run_error`.
It neither drops earlier pending rows to make room nor publishes a successful
session close. The existing durable prefix remains readable. The final warning
summary keeps up to 64 distinct bounded-length reasons and a
`warning_summary_truncated` marker when needed; exact warning events continue
through the ordinary event stream and persistence path.

#### Bounded latency statistics

Step-latency and confirmation-lag summaries retain the latest 2,048 observations
per lane for rolling percentiles. Mean step latency and maximum confirmation
lag continue to describe the entire session. Stats events and the robot schema
declare these scopes in `latency_contract`, including the percentile window
size. Consumers of older streams must allow that metadata to be absent.

The endpoint controller uses the latest 31 exact step timings from this bounded
history, preserving its responsiveness to recent load after the ring wraps.

### 2.7 Persistent live speaker evidence

`--diarize` opts into a session-owned Sortformer worker. Provision its pinned,
authenticated package with `fw pull sortformer`; alternatively supply both
`--diarization-receipt` and `--diarization-package`. Authentication and model
loading finish before capture begins and before `listen.session_start`. An
explicitly requested package that cannot be verified or loaded fails startup.
The session header's `diarization` object records the model identity, package
hash, frontend version, PCM normalization, four-lane capacity, and queue/context limits without
recording local package paths. The field is null when the lane is disabled.

The speaker queue clamps finite resampler overshoot to `[-1, 1]` in its private
PCM copy, as declared by `normalization: "finite_pcm_clamped_to_unit_interval"`.
Values already in range are unchanged; NaN and infinity disable the lane. This
is a per-sample clamp, with no data-dependent rescaling across chunks. Raw ASR
audio, the persistence integrity hash, sample counts, and timing are unchanged.

One model, streaming frontend, recurrent cache, and activity hysteresis span
the entire received 16 kHz mono stream, including silence. Utterance endpoints,
quality corrections, and rolling ASR-buffer trims never reset speaker state.
Labels `SPEAKER_00` through `SPEAKER_03` identify anonymous native model lanes
within this session. They are neither named-person recognition nor an estimate
that the recording contains no more than four physical speakers. The header
declares `four_lane_capped_output_true_speaker_count_unknown` explicitly.

The fixed model profile uses 27.2 seconds of central audio, 3.2 seconds of right
context, and 80 ms of left context. Its first full result therefore needs about
30.4 seconds of received audio plus centered-STFT lookahead and inference time;
later full coverage batches advance by 27.2 seconds. EOF flushes a shorter tail.
This is a context requirement in audio time, not a claim that inference keeps
up with real time. The incremental frontend reports its own version
(`sortformer-pcm-stream-v1`); model-free transport/frontend tests do not promote
whole-file reference parity, diarization accuracy, or throughput certification.

The output is an independent `diarization.update` timeline:

```json
{"event":"diarization.update","schema_version":"1.1.0","run_id":"run-123","seq":10,"ts":"2026-02-22T00:00:31Z","revision":1,"sample_rate_hz":16000,"start_sample":0,"end_sample":435200,"t0_sec":0.0,"t1_sec":27.2,"turns":[{"start_sample":20480,"end_sample":44800,"t0_sec":1.28,"t1_sec":2.8,"speaker":"SPEAKER_00"}],"stability":"finalized"}
```

Revisions start at one and advance consecutively. Coverage starts at sample
zero; each subsequent update begins exactly where the previous one ended.
Sample indices are the authority, and second-valued fields equal those indices
divided by 16,000. Each turn is clipped to its update's coverage; a continuing
speaker retains the same lane in the next update. Cross-speaker overlap is
preserved. An empty `turns` array finalizes an unattributed interval, not a
promise of silence. A sub-hop EOF remainder has coverage but no invented
speaker activity. Audio beyond the last coverage end is pending or unknown.

Speaker updates can arrive after `utterance_end` and after a quality verdict.
They never rewrite `transcript.delta`, nor do they assign a single speaker to
a delta that may span several turns. Consumers intersect speaker intervals
with text's session-time intervals, including corrected text. The TTY relay
preserves these events. Persistence records their exact payloads in the run's
event history; this first live route does not materialize speaker labels into
the coarser stored transcript segment rows. Consumers that only read those
rows must read the event timeline to obtain live attribution. Events contain
times and anonymous lanes, not audio, embeddings, or inferred personal names.

The speaker lane admits at most 60 seconds of queued PCM in packets of at most
one second, retains at most eight result batches, and reserves a separate
warning slot. Microphone, stdin, paced replay, and explicitly time-limited
sessions never wait for speaker inference during submission. At the first
input or output overrun, capture loss, discontinuous sample clock, inference
failure, or worker failure, the lane releases queued audio and disables itself
for the rest of the session. Already published coverage remains valid. A
`listen.warning` reports `action: "disabled_for_session"`, the covered and
submitted sample watermarks, and a stable cause. It never skips hidden context
and resumes under the same speaker identities.

Unlimited unpaced file replay waits for space in the same bounded
queues. While submitting audio it publishes ready speaker results, allowing
both queues to make progress even when inference or event output is slower
than file reading. At normal EOF it drains all accepted audio and frontend
tail work. Replay therefore retains the complete speaker timeline without
requiring `--realtime-pace`; this can slow transcript processing to the speaker
worker's speed. Cancellation and model failures still stop outstanding work.
An explicit `--max-seconds` selects the nonblocking policy above, including
when the last read reaches EOF, so replay cannot defeat the session time limit.

For other sessions, `--diarization-drain-sec` bounds queue and frontend-tail
drain (default ten seconds, zero permits no additional wait). Cancellation or
a drain timeout stops outstanding work at inference checkpoints and leaves the
suffix unattributed; `diarization_drain_timeout` identifies this explicitly.
Results are published as they drain rather than accumulated in a second
session-sized batch. Dropping the lane signals cancellation without joining a
busy inference thread. These bounds cover the speaker lane; they are not a
claim that every existing listen metric or transcript accumulator has constant
memory usage.

## 3. Pipeline stages in detail

| Stage | Implementation | Notes |
|-------|----------------|-------|
| Capture | `CaptureSource` trait, `src/capture.rs` | cpal mic primary (CoreAudio/ALSA/WASAPI) with SPSC ring (`--capture-buffer-sec`, default 30 s, absorbs slow-consumer stalls); ffmpeg fallback when cpal cannot open a device; stdin-pcm (s16le/f32le, configurable rate/channels, backpressures upstream when the ring fills); fixture replay for tests |
| Resample | streaming resampler (`bd-rt-resampler-pbk9`) | windowed-sinc (rubato-class), NOT the linear interpolation the batch builtin decoder uses; any rate/channels → 16 kHz mono f32 |
| Buffer | `SessionBuffer`, `src/listen.rs` | An open utterance closes before the rolling cap can evict its beginning. Both the endpoint decoder and quality lane receive the retained audio. |
| VAD | `StreamingVad`, `src/listen.rs` | causal: running noise-floor energy pre-gate (`--vad-gate-db`, default 9 dB above floor; levels are taken above 120 Hz, so the rumble of a car or a fan neither opens an utterance nor hides a pause, while the decoder gets the audio unfiltered) + state machine (`--vad-min-speech-ms` 250, `--vad-endpoint-ms` 600). A neural second tier seam exists (`VoiceClassifier`); the evaluated earshot classifier was REJECTED (passes loud harmonic music at every usable threshold — see ignored `earshot_eval_*` tests). 20 ms frames = 320 samples @16 kHz = one encoder frame; single authority for the grid shared by AlignAtt and mel framing. `--no-vad` disables gating entirely (one continuous utterance split only by `--max-utterance-sec`) |
| Step decode | native engine, greedy | every `--step-ms` (default 300): decode the un-committed slice (the whole open utterance under word commits) with timestamps ON, transcript cache bypassed (rolling audio can never hit), language pinned to the fast lane's choice, no prompt, `suppress_nst` ON (bracket-noise markers like `[MUSIC]` are chatter on live caption streams), `record_token_attn` ON for AlignAtt |
| Policy | `EmissionPolicy` trait | §2.1; quality gate holds all commits on steps with `no_speech_prob > 0.6` or `mean logprob < −1.0` (counted as `policy_holdbacks`) after alignatt hallucinated confident text on a music-only fixture |
| Endpoint | utterance lifecycle (`bd-rt-endpoint-i3k2`) | every `speech_started` matched by exactly one `utterance_end` (same id, ids from 1, never nested); empty-text closes are normal (breath/cough); reaching `--max-utterance-sec` (90 seconds of source audio) emits `timeout`, and a close triggered by the rolling buffer limit emits `max_len`. Both split the speech at the quietest 100 ms of its last quarter (at most 3 s back, never before committed text) rather than at the limit itself, which usually falls inside a word; the next utterance starts at the split. Missing capture audio closes the current utterance with `capture_gap`. Ctrl+C closes open utterances with reason `session_end` and maps to exit code 130 |
| Confirm | `ConfirmLane`, `src/listen.rs` | §2.5 |
| Speakers (opt-in) | `ListenDiarizationLane`, `src/listen_diarization.rs` + `SortformerStreamingSession`, `src/sortformer_inference.rs` | §2.7; continuous session PCM independent of VAD/utterance boundaries, bounded asynchronous inference, finalized coverage with overlap |
| Persist | `ListenPersistSink`, `src/listen.rs` + `src/storage.rs` | §2.6 |

### Capture continuity

Capture loss has an ordered position on the source clock. The ring delivers
accepted audio before a loss, then its missing native-frame interval, then any
accepted audio after it. A cumulative overrun counter can rise while older
audio is still queued; that counter alone does not move the decoder clock.

The `capture_overrun` warning distinguishes two phases. A bounded `detected`
notice reports `cumulative_frames_dropped` and the native sample rate while
the driver waits for the boundary. A `boundary` warning records the exact
`start_frame`/`end_frame`, `dropped_frames`, native rate, absolute 16 kHz
`start_sample`/`end_sample`, and `t0_sec`/`t1_sec`. The interval is half-open.
Sample boundaries use the ceiling of the absolute native-frame conversion,
including at fractional rates such as 44.1 kHz.

At that boundary, the driver finalizes the open utterance over retained audio,
emits `utterance_end` with reason `capture_gap`, and clears the rolling audio,
VAD partial frame/onset, and emission policy. Quality jobs for earlier
utterances can finish. Later speech opens a new utterance at its original source
time. The resampler discards its old history without flushing a padded tail
across the loss, then resumes on the same absolute output-sample grid.

Missing audio is never replaced with synthetic PCM. `session_stats.audio_sec`
counts received output audio, while transcript timestamps include missing time.
The streamed PCM hash likewise covers received samples only; persisted boundary
warnings identify the missing intervals. A gap followed immediately by EOF
does not manufacture another utterance or resampler output. The speaker lane
retains its existing conservative policy of disabling itself after capture loss.

Fast-lane model resolution (`bd-rt-model-provision-ffki`):
An explicit `--language en` selects the pinned `tiny.en` package by default.
Other hints select multilingual `tiny`. On a multilingual model, omitting
the hint or passing `--language auto` detects the first available source
language and pins it for subsequent steps, endpoints, and quality review.
English-only fast models pin English at startup. For transcription, missing packages fall back to the turbo model with a
`fast_model_fallback` warning (confirm lane then disables itself); provision
with `fw pull tiny` / `fw pull tiny-en`.

### Framed TTY audio input

`fw robot listen --source tty-audio` accepts v1 `mulaw+zlib+b64` audio frames
from stdin, including the `mic_audio_chunk` envelopes emitted by the existing
microphone streamer. `fw tui listen` accepts the same source. Each complete
frame is decoded to 8 kHz mono PCM and passed through the normal capture ring,
16 kHz resampler, VAD, emission policy, optional speaker lane, and persistence.
The receiver does not require ffmpeg or wait for the sender to finish before
making audio available. Terminal stdin is supported for newline-framed input.

```sh
fw tty-audio encode --input meeting.wav | fw robot listen --source tty-audio
```

Memory is bounded by the capture ring, one 1 MiB NDJSON line, and one decoded
frame (at most 80,000 mu-law samples). A full ring backpressures the input.
Sequences must start at zero and remain contiguous; corrupt frames, sequence
gaps, duplicates, invalid metadata, and malformed streams terminate reception
after the verified audio prefix drains. Supplied CRC32 and SHA-256 fields are
checked before publication; legacy frames may omit them. These checks detect
corruption and do not authenticate the sender. Transcript-v2 payloads are not
audio and are rejected by this source.

By default, transport EOF finishes a legacy audio stream. With
`--tty-require-close`, EOF without a valid close packet is a truncation error.
An explicit normal or peer-requested `session_close` must identify exactly the
last data sequence and finishes the logical session immediately, even if an
SSH/PTY transport remains open. Bytes after that close are outside this
session. A remote error/timeout close reports failure. On Linux, Android, and
Apple platforms, idle stdin uses bounded polling so stop joins its reader
without waiting for the sender; other platforms use the existing detachable
blocking-reader contract. Raw `--stdin-*` format overrides and file-replay
options do not apply to framed input.

## 4. Tunables reference (CLI flags and defaults)

| Flag | Default | Meaning |
|------|---------|---------|
| `--source` | `mic` | `mic` \| `stdin-pcm` \| `tty-audio` \| `file-replay` |
| `--input` | — | WAV, MP3, M4A/AAC, FLAC, or Ogg input for `file-replay`, with streaming downmix and resampling |
| `--realtime-pace` | off | pace replay at real time (default: as fast as possible) |
| `--capture-backend` | `auto` | `auto` \| `cpal` \| `ffmpeg` |
| `--mic-device` | system default | input device name |
| `--list-devices` | off | enumerate input devices as NDJSON and exit (metadata only; never triggers a macOS TCC prompt) |
| `--fast-model` | auto | fast-lane model override (default tiny.en/tiny per language rule) |
| `--custom-vocab` | none | existing UTF-8 file, `@FILE`, or comma-separated phrases; shared by fast and quality native decodes without consuming prompt context |
| `--custom-vocab-bias` | 2 | finite continuation-logit bonus in `[0, 5]`; requires `--custom-vocab` |
| `--policy` | `alignatt` | `alignatt` \| `endpoint-commit` \| `local-agreement` \| `local-agreement-word` |
| `--alignatt-holdback-ms` | 200 | danger-zone width behind the live edge before tokens commit |
| `--alignatt-grain` | `segment` | `segment` \| `word`; word mode uses additional DTW alignment and requires the AlignAtt policy |
| `--step-ms` | 300 | step decode cadence |
| `--adaptive` | off | bd-rt-adaptive-contract-yw68: adapt step cadence (±50 ms within [200, 1000]) and AlignAtt holdback (±2 frames within [5, 25]) under the alien-artifact contract; Brier-gated deterministic fallback to these configured values; every decision emits a `listen.controller` event and live state rides `listen.session_stats.controllers` |
| `--max-buffer-sec` | 12 | rolling buffer cap |
| `--language` | detect-and-pin | ISO 639-1 hint |
| `--max-seconds` | 0 (unbounded) | end the session after N seconds of listening, counted from capture start (model load excluded) |
| `--max-utterance-sec` | 90 | force-close pathologically long open speech |
| `--no-partials` | off | suppress mutable `transcript.partial` previews (first remedy for slow consumers) |
| `--stats-interval-sec` | 30 | `listen.session_stats` heartbeat interval (0 = final only) |
| `--capture-buffer-sec` | 30 | capture ring capacity absorbing consumer stalls |
| `--stdin-rate` / `--stdin-channels` / `--stdin-format` | 16000 / 1 / s16le | stdin-pcm format |
| `--tty-require-close` | off | require a valid session close from a framed TTY audio sender |
| `--no-vad` | off | disable VAD gating (harness baselines, continuous feeds) |
| `--vad-gate-db` | 9 | energy gate above running noise floor |
| `--vad-min-speech-ms` | 250 | sustained voice before an utterance opens |
| `--vad-endpoint-ms` | 600 | sustained silence that closes an utterance |
| `--quality-model` | `auto` | confirm-lane model: `auto` \| `none` \| explicit spec |
| `--confirm-drain-sec` | 10 | session-end wait for in-flight confirms |
| `--confirm-queue-bound` | 4 | max unconfirmed utterances before oldest-drop |
| `--diarize` | off | enable the authenticated session Sortformer speaker timeline |
| `--diarization-receipt` / `--diarization-package` | verified cache | paired explicit authenticated model files; require `--diarize` |
| `--diarization-drain-sec` | 10 | finite session-end speaker drain budget in `[0, 3600]`; unlimited unpaced file replay drains to idle at normal EOF |
| `--db` | `.franken_whisper/storage.sqlite3` | run-history store |
| `--no-persist` | off | disable SQLite persistence |

Library note: `ListenConfig`'s library default has persistence OFF; the CLI
turns it on unless `--no-persist`.

### Live translation to English

`fw robot listen --translate --language es` streams English captions from
Spanish speech. The same flag works with `fw tui listen`. Omit `--language`
or pass `--language auto` to detect and pin the source language on the first
decode. Use `fw pull tiny` to install the default multilingual fast model.

Both live lanes use Whisper's translation task. To confirm translated
utterances, pass a separate multilingual model such as
`--quality-model /models/ggml-small.bin`. Automatic turbo confirmation is
disabled during translation. An English-only or turbo fast model fails before
capture starts. An incompatible explicit quality model emits
`quality_model_unavailable` and the fast translation continues.

Translation sessions publish `task: "translate"` and `output_language: "en"`
in `listen.session_start` and the final stored result's `raw_output`. The
stored result's `language` describes the source speech; committed and
corrected text contain the English output. Timestamps refer to source audio.

### Domain vocabulary

Both live surfaces accept the same vocabulary input as `transcribe`:

```bash
fw robot listen --custom-vocab @domain-terms.txt --custom-vocab-bias 2
fw tui listen --custom-vocab 'Kubernetes,café,FrankenWhisper'
```

The file or CSV is read and validated before the session starts, then shared
by the fast decoder and every quality-confirm job. Each model compiles the
phrases against its own tokenizer; an unencodable phrase is an explicit error.
Files may contain newline-separated phrases and quoted CSV fields. `@FILE`
requires a readable file instead of interpreting a missing filename as a
phrase. Limits are 512 phrases, 256 UTF-8 bytes each, and 64 KiB of input.

Bias begins only after a non-whitespace BPE prefix has already been emitted
at a text boundary. The decoder can split that prefix across different BPE
tokens and still favor the next piece of the same phrase. The first text
token, suppressed tokens, and mandatory timestamp selection retain their
ordinary behavior.
Matching is case-sensitive. The model's valid, unbiased prefill no-speech
estimate must indicate speech; this remains required with `--no-vad` and
is separate from the live energy gate. Reported model confidence and quality
gates exclude the vocabulary bonus.

Parsed phrases are persisted with the request unless `--no-persist` is used;
the source filename is not retained. No vocabulary is active by default.
Domain WER, silence-hallucination rates, and latency have not been qualified
by these model-free contract regressions.

## 5. Failure modes and structured diagnostics

Every degradation is a machine-readable `listen.warning {reason, detail}` —
never stderr prose. Taxonomy:

| Warning | Cause | Consumer action |
|---------|-------|-----------------|
| `silent_input` | first seconds pure digital zeros — macOS TCC denial signature (denial delivers zeros, not errors) | remediation text names System Settings → Privacy & Security → Microphone; pre-authorize before headless/SSH use, or pipe `--source stdin-pcm` |
| `capture_overrun` | consumer slower than capture; ring dropped frames | `detail.phase` distinguishes early detection from an ordered loss boundary; retain the exact missing interval and treat `capture_gap` as an utterance boundary; raise `--capture-buffer-sec` or reduce downstream backpressure |
| `fallback_capture_backend` | cpal could not open device; ffmpeg took over | expect higher latency; fix host audio for cpal if possible |
| `fast_model_fallback` | tiny package missing; turbo loaded instead | `fw pull tiny` / `fw pull tiny-en`; confirm lane disabled itself |
| `quality_model_unavailable` | turbo package missing for confirm lane | `fw pull whisper` (or accept fast-lane-only output) |
| `confirm_worker_unavailable` | the operating system could not start the quality worker | keep the fast transcript; check available system resources before retrying |
| `confirm_worker_failed` | quality decoder panicked and confirmation was disabled | keep the fast transcript; retry the recording separately and inspect the diagnostic |
| `confirm_job_failed` | one quality decode failed | keep that utterance's fast text; later utterances can still receive quality verdicts |
| `confirm_decode_incomplete` | quality inference omitted one or more audio windows | keep the fast text; inspect `detail.dropped_windows` for session-time loss intervals |
| `fast_decode_incomplete` | fast inference omitted one or more audio windows | step text stays mutable for retry; `phase: final` marks unresolved loss alongside surviving final text |
| `confirm_lag` | queue exceeded bound; oldest unconfirmed utterance dropped | raise `--confirm-queue-bound`; faster host; smaller `--max-utterance-sec` |
| `diarization_input_overrun` / `diarization_result_overrun` | bounded speaker queue filled during live, paced, or explicitly time-limited capture | retain the finalized prefix; the remaining speaker timeline is unavailable for this session; check compute/output pressure; unlimited unpaced file replay waits for queue space |
| `diarization_capture_overrun` / `diarization_audio_gap` | source continuity cannot be established | speaker lane stays disabled; inspect sample watermarks instead of reusing identities across missing audio |
| `diarization_audio_invalid` / `diarization_resource_limit` | invalid PCM/clock or allocation failure | retain the transcript and finalized speaker prefix; inspect the stable cause |
| `diarization_decode_failed` / `diarization_worker_failed` | speaker inference returned an error or the worker panicked | lane stays disabled; the warning contains an error code or stable cause, without model paths or raw inference text |
| `diarization_cancelled` / `diarization_drain_timeout` | cancellation or terminal speaker-drain deadline | no further speaker updates; the uncovered suffix remains unknown |
| `forced_trim` | the rolling buffer dropped audio of the open utterance. The length limit closes an utterance with `max_len` before that can happen, so this marks a fault; trimming silence and closed utterances is routine and sends nothing | the utterance's text may miss `t0_sec` to `t1_sec` (`dropped_sec` long); `utterance_id` names it |
| `decode_behind` | step decodes lagging real time | reduce encode cost (quiet host, fewer threads competing); larger `--step-ms` |
| `persist_degraded` | storage sink failed an atomic flush; its exact pending batch is retained within a bounded buffer | check disk/space; continued failure at the buffer limit ends the session with a storage error; use `--no-persist` if history is optional |
| `endpoint_flush_timeout` | final fast decode reached its deadline at an inference checkpoint | the utterance closes with its committed words; the warning identifies the unfinished audio interval and budget |

Device discovery is metadata-only (`enumerate_input_devices`): opening a
stream is what triggers the macOS TCC prompt, so health probes never do it.
When a requested device name does not exist, the error lists what DOES exist.

## 6. Latency evidence (what we can honestly claim)

To compare segment and word commits on the same fast model, run the following
from the repository checkout on a quiet host. Both arms use `tiny.en` and the
tracked JFK audio. Disabling the background quality model keeps its work out
of the timing measurements.

```sh
cargo +stable build --release --bin franken_whisper --example listen_latency_ab
target/release/franken_whisper pull tiny-en
target/release/examples/listen_latency_ab --fw target/release/franken_whisper \
  --arms alignatt,alignatt-word --quality-model none --rounds 2 \
  --fixtures short,pauses,long,noisy,negative --out word-vs-segment.json
```

The `long` fixture supplies the repeated same-arm (A/A) measurements.
Use the reported TTFT and commit-lag medians for a comparison only when
`comparative_verdicts_allowed` is true. The gate requires valid, correctly paced
sessions and a per-arm A/A ratio from 0.98 through 1.02. Inspect WER on speech
and the number of emitted words on the tone fixture alongside the timing results.

To measure vocabulary bias on the same model, build the CLI and its WER scorer.
The paired run uses Python 3 and FFmpeg with the `flite` filter. Supply the path
to your local GGML model file.

```sh
cargo +1.95.0 build --locked --release --bin fw --example wer_probe
python3 scripts/custom_vocab_ab.py /path/to/ggml-tiny.en.bin > vocab-ab.json
```

Compare the baseline and custom-vocabulary corpus WER, exact name and part-code
recovery, and the fraction of silence clips that produced text. The report
includes the two transcripts for each input and the audio, model, and binary
hashes. The spoken domain fixtures use a single synthetic voice.

First campaign (`examples/listen_latency_ab.rs`, release build, real binary
over `--source stdin-pcm`, paced 20 ms PCM injection; PERF_LEDGER
2026-08-23, `bd-rt-latency-harness-3dkh`, artifact
`docs/perf_artifacts/listen_latency_campaign1_2026-08-23.json`,
host load ≈28–43):

- TTFT medians 3.1–5.6 s across jfk-derived fixtures (dominated by model load
  + first decode under contention).
- Commit-lag p50 ≈ 0.79–1.21 s behind the committed audio.
- Partial cadence p50 489 ms at `--step-ms 300` (cadence = step + decode time).
- Zero retractions by construction; joined delta text identical across policy
  arms; tone-only negative fixture produced zero output (the quality-gate fix).

That campaign's A/A nulls missed the pre-declared band, so it banks NO
cross-policy comparison — quiet-host reruns can. The campaign's durable yield
was two shipped bug fixes (AlignAtt committed-index soundness across
re-decodes; non-speech holdback gate) plus the attention-tap purity probe
(`examples/attn_tap_purity_probe.rs`: tap on/off transcripts identical).

Deterministic correctness testing of the live path (file-replay e2e, golden
NDJSON streams, lifecycle invariants) is wave 6 bead `bd-rt-e2e-0zo5`.

## 7. Adaptive controllers: shipped, default-off (`--adaptive`)

The deterministic policies above are the default product. The two sanctioned
adaptive controllers (bd-rt-adaptive-contract-yw68) now EXIST behind
`--adaptive`, copying the `SpeculationWindowController` shape: state space
(overrun posterior / correction posterior), action space (step ±50 ms within
[200, 1000]; holdback ±2 frames within [5, 25]), loss asymmetry (missed ticks;
corrections cost ~10x staleness), Beta posteriors with Brier-scored rolling
calibration, deterministic fallback to the configured values when Brier > 0.25
with >= 10 samples, bounded evidence ledger, `listen.controller` events, and a
controller snapshot in every `listen.session_stats`. Default OFF: flipping the
default requires harness evidence per ledger discipline.

## 8. Scope boundaries

- Live speaker attribution is an explicit four-lane Sortformer timeline with
  substantial model context latency. Unlimited-speaker clustering, enrollment,
  named identities, speaker merges/splits, and retroactive speaker corrections
  remain outside this route.
- Fast lane decodes greedy-only; AlignAtt requires the attention tap, which
  fails requests with beam > 1 (`FW-UNSUPPORTED`).
- `file-replay` accepts WAV, MP3, M4A/AAC, FLAC, and Ogg/Vorbis recordings.
  Compressed input is decoded one bounded packet at a time, then downmixed and
  resampled by the live pipeline. `--realtime-pace` follows the decoded sample
  clock. Codec failures and changing sample rates or channel counts end replay
  with an error so later words retain accurate source timing.
- Four-speaker Sortformer capacity limits and diarization certification
  caveats (README) also apply to this opt-in live route. The incremental
  frontend needs its own measured acoustic and performance qualification.
