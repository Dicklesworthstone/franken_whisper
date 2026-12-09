// franken_whisper playground driver: consent → verified downloads → fused
// transcribe+diarize → speaker-attributed transcript + exports.
import { MODELS, totalBytes } from "./model-manifest.js?v=@SITEV@";
import { recordingBatch } from "./batch-recordings.js?v=@SITEV@";
import { readAudioInput } from "./audio-input.js?v=@SITEV@";
import { captionFile, transcriptGapNotice } from "./captions.js?v=@SITEV@";
import { MicrophoneRecorder, offerRecordingDownload } from "./microphone.js?v=@SITEV@";
import { transcriptEditor } from "./transcript-editor.js?v=@SITEV@";
import { editSavedText, savedTranscriptControls, renameSavedSpeaker } from "./saved-transcripts.js?v=@SITEV@";

const $ = (id) => document.getElementById(id);
let saved;
let editor;
let batch;

function selectedModels() {
  const models = ["whisper"];
  if ($("diarize").checked) models.push("sortformer");
  if ($("clean-audio").checked) models.push("denoiser");
  return models;
}

function selectionBytes() {
  return selectedModels().reduce((sum, id) => sum + totalBytes(id), 0);
}
const DENOISER_STALL_MS = 180_000;

const state = {
  worker: null,
  workerGeneration: 0,
  nextOperationId: 1,
  booted: false,
  canReadFiles: false,
  modelsReady: false,
  loadedModels: new Set(),
  loadingModels: false,
  busy: false,
  file: null,
  recorder: null,
  activeRun: null,
  result: null,
  resultContext: null,
  wallMs: 0,
  nameMap: new Map(),
  reviewFile: null,
  reviewUrl: null,
  reviewEnd: null,
  persistName: null,
  lane: "serial",
  activeStage: "idle",
  lastWorkerMessageAt: 0,
  recoveryNotice: null,
  recoveryKind: "err",
  // Live-run progress model (see the "run progress" section below).
  run: null,
  // Download-rate estimator (EMA of bytes/second).
  dl: { lastAt: 0, lastLoaded: 0, rate: 0, lastFile: null },
};

// Calibration learned from completed runs on THIS machine, persisted so the
// second run's estimate is good from the first second. Values are seconds of
// wall clock per second of audio for the two long stages. Keyed per engine
// lane: the threaded and serial builds differ ~5x, and a browser update can
// flip which lane a machine gets.
function calKey() {
  return `fw-run-calibration-v1-${state.lane ?? "serial"}`;
}
function loadCalibration() {
  try {
    const c = JSON.parse(localStorage.getItem(calKey()) ?? "null");
    if (c && Number.isFinite(c.whisperRate) && Number.isFinite(c.sortformerRate)) return c;
  } catch {
    /* fall through */
  }
  // First-run defaults measured on an M-series desktop: threaded lane 1.56x
  // realtime overall, serial 8.35x; the diarizer measured ~0.11x of audio.
  return state.lane === "threaded"
    ? { whisperRate: 1.6, sortformerRate: 0.1 }
    : { whisperRate: 8.0, sortformerRate: 0.12 };
}
function saveCalibration(cal) {
  try {
    localStorage.setItem(calKey(), JSON.stringify(cal));
  } catch {
    /* storage may be denied; the defaults still work */
  }
}

const STAGE_LABELS = {
  "whisper:scan": "scanning the model's tensor directory…",
  "whisper:weights": "hydrating Whisper weights (f16-resident)…",
  "whisper:ready": "Whisper ready.",
  "sortformer:verify": "re-verifying the Sortformer package against its conversion receipt…",
  "sortformer:weights": "building the Sortformer graph…",
  "sortformer:ready": "Sortformer ready.",
  "audio:decode": "decoding audio (Symphonia) and resampling to 16 kHz…",
  "audio:denoise": "cleaning up the audio (FastEnhancer denoiser)…",
  "whisper:decode": "transcribing with large-v3-turbo (the long part)…",
  "sortformer:diarize": "diarizing (Sortformer, 80 ms frames)…",
  "fuse:project": "fusing speakers onto the transcript…",
  "threads:arming": "starting the worker pool…",
  done: "finishing…",
};

function setStatus(text, kind = "") {
  const el = $("status");
  // Preserve the failure prefix consumed by the production click-path harness.
  el.textContent = kind === "err" && !text.startsWith("error:") ? `error: ${text}` : text;
  el.className = `status ${kind}`;
}

function fmtBytes(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)} MB`;
  return `${n} B`;
}

function fmtTime(sec) {
  if (sec == null || !Number.isFinite(sec)) return "--:--";
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

function speakerClass(speaker) {
  const m = /^SPEAKER_(\d+)$/.exec(speaker ?? "");
  return m ? `spk-${Number(m[1]) % 4}` : "spk-x";
}

// ---- speaker naming --------------------------------------------------------

// Parse the optional "names/titles" field: comma- or newline-separated,
// trimmed, empties dropped.
function parseSpeakerNames(raw) {
  return (raw ?? "")
    .split(/[,\n]/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

// Assign the user's names to detected SPEAKER_NN labels in order of first
// appearance in the merged transcript. Returns a Map from raw label to
// display name; labels beyond the provided names keep their raw form.
function buildSpeakerNameMap(result, names) {
  const map = new Map();
  if (!names.length) return map;
  for (const seg of result.speaker_segments) {
    const label = seg.speaker;
    if (label == null || map.has(label)) continue;
    if (map.size < names.length) map.set(label, names[map.size]);
  }
  return map;
}

function displaySpeaker(label, nameMap) {
  if (label == null) return "UNKNOWN";
  return nameMap.get(label) ?? label;
}

function releaseReviewAudio() {
  state.reviewEnd = null;
  if (!state.reviewUrl) return;
  const audio = $("review-player");
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  audio.hidden = true;
  URL.revokeObjectURL(state.reviewUrl);
  state.reviewUrl = null;
}

function setReviewSource(file, persistName) {
  releaseReviewAudio();
  state.reviewFile = file;
  state.persistName = persistName;
  $("review-status").textContent = "";
}

async function playSpeakerSample(segment) {
  if (!state.reviewFile) return;
  const audio = $("review-player");
  if (!state.reviewUrl) {
    state.reviewUrl = URL.createObjectURL(state.reviewFile);
    audio.src = state.reviewUrl;
  }
  const url = state.reviewUrl;
  state.reviewEnd = Math.min(segment.end_sec, segment.start_sec + 8);
  audio.hidden = false;
  try {
    audio.currentTime = segment.start_sec;
    await audio.play();
  } catch {
    if (state.reviewUrl === url) $("review-status").textContent = "The browser could not play this recording.";
  }
}

function editSpeaker(label, input) {
  const name = input.value.trim();
  input.value = name;
  if ((state.nameMap.get(label) ?? "") === name) return;
  const context = state.resultContext;
  const edits = new Map(context.speakerEdits);
  edits.set(label, name);
  context.speakerEdits = [...edits];
  if (name) state.nameMap.set(label, name);
  else state.nameMap.delete(label);
  renderResult(false);
  const notice = $("review-status");
  notice.textContent = "Updated speaker names in the transcript and exports.";
  if (state.persistName) {
    state.persistName(label, name).then(updated => {
      if (!updated && state.resultContext === context) notice.textContent = "Name updated in this tab. The saved copy is unavailable.";
    }).catch(() => {
      if (state.resultContext === context) notice.textContent = "Name updated in this tab. Could not update the saved transcript.";
    });
  }
}

function renderSpeakerReview(rows, attributed) {
  const box = $("review-speakers");
  box.textContent = "";
  const samples = new Map();
  if (attributed) for (const row of rows) {
    if (!row.speaker) continue;
    if (!samples.has(row.speaker)) samples.set(row.speaker, null);
    if (!samples.get(row.speaker) && Number.isFinite(row.start_sec) && row.start_sec >= 0 &&
        Number.isFinite(row.end_sec) && row.end_sec > row.start_sec) samples.set(row.speaker, row);
  }
  $("speaker-review").hidden = !samples.size;
  $("review-attach").hidden = !!state.reviewFile || !samples.size;
  for (const [speaker, sample] of samples) {
    const row = document.createElement("div");
    row.className = "row";
    const label = document.createElement("label");
    label.textContent = speaker + " ";
    const input = document.createElement("input");
    input.className = "text-input";
    input.maxLength = 120;
    input.placeholder = "Speaker name";
    input.value = state.nameMap.get(speaker) ?? "";
    input.addEventListener("change", () => editSpeaker(speaker, input));
    label.appendChild(input);
    row.appendChild(label);
    if (sample && state.reviewFile) {
      const listen = document.createElement("button");
      listen.type = "button";
      listen.className = "btn";
      listen.textContent = "Listen at " + fmtTime(sample.start_sec);
      listen.setAttribute("aria-label", "Listen to " + speaker + " at " + fmtTime(sample.start_sec));
      listen.addEventListener("click", () => playSpeakerSample(sample));
      row.appendChild(listen);
    }
    box.appendChild(row);
  }
}

// ---- run progress ----------------------------------------------------------
//
// The engine emits one "encoder_window" span per 30-second window, in order,
// and whisper's decode is by far the dominant stage. The model:
//   whisper remaining  = windows_left × observed mean seconds per window
//                        (calibrated rate until the first window lands)
//   sortformer         = audio_sec × calibrated rate (ticks prove liveness)
//   bar percent        = elapsed / (elapsed + remaining estimate)
// Every number shown is measured on this machine; the first-run defaults say
// "about" and correct themselves as windows complete.

function fmtDur(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "…";
  const s = Math.round(sec);
  if (s >= 3600) return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
  if (s >= 60) return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
  return `${s}s`;
}

function beginRun(audioSec) {
  const cal = loadCalibration();
  state.run = {
    audioSec,
    cal,
    startedAt: performance.now(),
    phase: "whisper",
    windowsTotal: Math.max(1, Math.ceil(audioSec / 30)),
    windowsDone: 0,
    lastWindowAt: performance.now(),
    windowSecs: [],
    sortStartedAt: null,
  };
  // The live panel takes over the transcript column (feedback belongs where
  // the result will land, next to the button that started it — not in the
  // model-download area at the top of the page).
  $("result-placeholder").hidden = true;
  $("result-wrap").hidden = true;
  const live = $("live-transcript");
  live.textContent = "";
  live.hidden = false;
  appendListeningCue();
  $("run-panel").hidden = false;
  $("run-panel").scrollIntoView({ behavior: "smooth", block: "nearest" });
  updateRunProgress();
}

// The pulsing cue at the bottom of the live stream: proof of life between
// windows, replaced each time real words arrive.
function appendListeningCue() {
  const cue = document.createElement("div");
  cue.className = "seg";
  cue.id = "live-cue";
  const span = document.createElement("span");
  span.className = "listening";
  span.textContent = "decoding";
  cue.appendChild(span);
  $("live-transcript").appendChild(cue);
}

function appendLiveSegments(segments) {
  const active = state.activeRun;
  if (!active || !Array.isArray(segments)) return;
  const live = $("live-transcript");
  document.getElementById("live-cue")?.remove();
  const offset = active.offsetSec;
  const first = active.segments.length;
  for (const seg of segments) {
    if (!seg || typeof seg.text !== "string") continue;
    // The worker emits decoder windows before speaker attribution. Retain
    // only that received text, in source time, so stopping never invents a
    // complete transcript or a speaker assignment.
    const received = {
      start_sec: Number.isFinite(seg.start_sec) ? seg.start_sec + offset : null,
      end_sec: Number.isFinite(seg.end_sec) ? seg.end_sec + offset : null,
      text: seg.text,
      speaker: null,
    };
    active.segments.push(received);
    if (live.hidden) continue;
    const row = document.createElement("div");
    row.className = "seg";
    const t = document.createElement("span");
    t.className = "t";
    t.textContent = `${fmtTime(received.start_sec)}–${fmtTime(received.end_sec)}`;
    const txt = document.createElement("span");
    txt.textContent = seg.text;
    row.append(t, txt);
    live.appendChild(row);
  }
  if (active.writer && active.segments.length > first) {
    const context = resultContext(active, false, "Saved during transcription.");
    active.writer.append(savedMetadata(active, context), active.segments.slice(first));
  }
  if (!live.hidden) {
    appendListeningCue();
    live.scrollTop = live.scrollHeight;
  }
}

const PHASE_LABELS = {
  whisper: "Transcribing with large-v3-turbo",
  sortformer: "Identifying the speakers (Sortformer)",
  fuse: "Attributing lines to speakers",
};

function runEstimates(run) {
  const now = performance.now();
  const elapsed = (now - run.startedAt) / 1000;
  // Seconds of audio each window covers (the last window is usually short).
  const secPerWindow = run.audioSec / run.windowsTotal;
  const meanWindow =
    run.windowSecs.length > 0
      ? run.windowSecs.reduce((a, b) => a + b, 0) / run.windowSecs.length
      : run.cal.whisperRate * secPerWindow;
  const sortTotal = state.activeRun?.diarize ? run.cal.sortformerRate * run.audioSec : 0;
  let remaining;
  if (run.phase === "whisper") {
    const windowsLeft = Math.max(0, run.windowsTotal - run.windowsDone);
    // The in-flight window's spent time is not subtracted; the estimate
    // stays a little conservative rather than optimistic.
    remaining = windowsLeft * meanWindow + sortTotal;
  } else if (run.phase === "sortformer") {
    const sortElapsed = (now - (run.sortStartedAt ?? now)) / 1000;
    remaining = Math.max(0, sortTotal - sortElapsed);
  } else {
    remaining = 0;
  }
  return { elapsed, remaining };
}

function updateRunProgress() {
  const run = state.run;
  if (!run) return;
  const { elapsed, remaining } = runEstimates(run);
  const pct = Math.min(99, Math.floor((elapsed / Math.max(1e-6, elapsed + remaining)) * 100));
  $("run-pct").textContent = `${pct}%`;
  $("run-bar-fill").style.width = `${pct}%`;
  $("run-stage").textContent = PHASE_LABELS[run.phase] ?? run.phase;
  let timing;
  let short;
  if (run.phase === "whisper") {
    const inWindow = Math.min(run.windowsDone + 1, run.windowsTotal);
    const basis = run.windowSecs.length > 0 ? "measured on this run" : "first estimate";
    timing =
      `window ${inWindow} of ${run.windowsTotal} · elapsed ${fmtDur(elapsed)} · ` +
      `about ${fmtDur(remaining)} remaining (${basis})`;
    short = `${pct}% · window ${inWindow}/${run.windowsTotal} · ~${fmtDur(remaining)} left`;
  } else if (run.phase === "sortformer") {
    timing = `elapsed ${fmtDur(elapsed)} · about ${fmtDur(remaining)} remaining`;
    short = `${pct}% · diarizing · ~${fmtDur(remaining)} left`;
  } else {
    timing = `elapsed ${fmtDur(elapsed)}`;
    short = `${pct}% · finishing`;
  }
  $("run-timing").textContent = timing;
  // Compact echo directly under the Run button, so the click gets feedback
  // exactly where it happened.
  $("stage-line").hidden = false;
  $("stage-line").textContent = short;
}

// Refresh the countdown once a second even when no engine event arrives.
setInterval(() => {
  if (state.busy && state.run) updateRunProgress();
  if (
    state.busy &&
    state.activeStage.startsWith("audio:denoise") &&
    performance.now() - state.lastWorkerMessageAt > DENOISER_STALL_MS
  ) {
    stopUnresponsiveDenoiser();
  }
}, 1000);

function finishRunCalibration() {
  const run = state.run;
  if (!run) return;
  const cal = { ...run.cal };
  if (run.windowSecs.length > 0) {
    const meanWindow = run.windowSecs.reduce((a, b) => a + b, 0) / run.windowSecs.length;
    cal.whisperRate = meanWindow / (run.audioSec / run.windowsTotal);
  }
  if (run.sortStartedAt != null && state.result?.diarized !== false) {
    const end = run.sortEndedAt ?? performance.now();
    const sortSecs = (end - run.sortStartedAt) / 1000;
    cal.sortformerRate = Math.max(0.01, sortSecs / run.audioSec);
  }
  saveCalibration(cal);
}

// ---- worker wiring ---------------------------------------------------------

function bootWorker() {
  const generation = ++state.workerGeneration;
  let worker;
  try {
    worker = new Worker("./engine-worker.js?v=@SITEV@", { type: "module" });
  } catch (error) {
    state.worker = null;
    state.booted = false;
    state.modelsReady = false;
    state.loadingModels = false;
    state.recoveryNotice = `Could not start the engine: ${error.message ?? error}`;
    state.recoveryKind = "err";
    setLoadButton("Retry starting engine", false);
    setStatus(state.recoveryNotice, "err");
    maybeEnableRun();
    return;
  }
  state.worker = worker;
  state.lastWorkerMessageAt = performance.now();
  worker.onmessage = (e) => {
    if (state.worker !== worker || state.workerGeneration !== generation) return;
    handle(e.data);
  };
  worker.onerror = (e) => {
    if (state.worker !== worker || state.workerGeneration !== generation) return;
    workerFailed(e.message || "The engine worker stopped unexpectedly.");
  };
  worker.onmessageerror = () => {
    if (state.worker !== worker || state.workerGeneration !== generation) return;
    workerFailed("The engine returned an unreadable message.");
  };
}

function setLoadButton(label, disabled) {
  const button = $("load-models");
  button.querySelector("span").textContent = label;
  button.disabled = disabled || state.recorder !== null;
}

function hideRunProgress() {
  $("run-panel").hidden = true;
  $("stage-line").hidden = true;
  document.getElementById("live-cue")?.remove();
}

function resetWorker(notice, kind, restart = true) {
  // Fence the old worker before termination: even a previously queued event
  // or a delayed file read must not belong to the next run.
  const retired = state.worker;
  state.worker = null;
  state.workerGeneration += 1;
  retired?.terminate();
  state.loadedModels.clear();
  state.booted = false;
  state.modelsReady = false;
  state.loadingModels = false;
  state.activeStage = "idle";
  state.recoveryNotice = notice;
  state.recoveryKind = kind;
  $("consent").hidden = true;
  $("progress-wrap").hidden = true;
  setLoadButton(restart ? "Reload models" : "Retry starting engine", restart);
  setStatus(notice, kind);
  maybeEnableRun();
  if (restart) bootWorker();
}

function resultContext(active, complete, reason = "") {
  return {
    fileName: active.fileName,
    sourceBytes: active.file.size,
    names: [...active.names],
    language: active.language ?? "auto",
    denoise: active.denoise,
    complete,
    reason,
  };
}

function savedMetadata(active, context) {
  return { context, wallMs: Math.max(0, performance.now() - active.startedAt),
    audioSec: active.audioSec == null ? null : active.audioSec + active.offsetSec,
    offsetSec: active.offsetSec };
}

function restoreSaved(row) {
  showTranscript(row, null,
    (index, previous, text) => editSavedText(row.id, index, previous, text),
    (label, name) => renameSavedSpeaker(row.id, label, name));
}

function reviewedSpeakerNames(result, context) {
  const names = context.complete ? buildSpeakerNameMap(result, context.names) : new Map();
  for (const [label, name] of context.speakerEdits ?? []) {
    if (name) names.set(label, name);
    else names.delete(label);
  }
  return names;
}

function showTranscript(row, file, saveText, saveName) {
  state.resultContext = row.context;
  state.wallMs = row.wallMs;
  state.result = row.result ?? { audio_sec: row.audioSec, skipped_leading_sec: row.offsetSec,
    speaker_segments: row.segments, turns: [] };
  state.nameMap = reviewedSpeakerNames(state.result, row.context);
  editor.open(row.context.complete ? originalRows(state.result) : [], row.context.textEdits, saveText);
  setReviewSource(file, saveName);
  renderResult();
}

function interruptRun(reason, { restartEngine = false, pauseBatch = true, kind = "err" } = {}) {
  const active = state.activeRun;
  if (!active) return;
  state.activeRun = null;
  state.busy = false;
  state.run = null;
  state.activeStage = "idle";
  hideRunProgress();

  if (active.segments.length > 0) {
    setReviewSource(null, null);
    state.result = {
      audio_sec: active.audioSec == null ? null : active.audioSec + active.offsetSec,
      skipped_leading_sec: active.offsetSec,
      speaker_segments: active.segments,
      turns: [],
    };
    state.resultContext = resultContext(active, false, reason);
    editor.open([]);
    state.wallMs = Math.max(0, performance.now() - active.startedAt);
    state.nameMap = new Map();
    active.writer?.finish(savedMetadata(active, state.resultContext), state.result);
    renderResult();
  } else if (state.result) {
    // A failed new attempt must not erase a previous successful transcript.
    renderResult();
  } else {
    $("result-placeholder").hidden = false;
    $("result-wrap").hidden = true;
  }

  const retained = active.segments.length > 0
    ? " Received transcript is available below as an incomplete download; speakers were not assigned."
    : " No transcript was received from this attempt.";
  const recovery = restartEngine ? " Reload the models to transcribe again." : "";
  const notice = `${reason}${retained}${recovery}`;
  if (restartEngine) resetWorker(notice, kind);
  else setStatus(notice, kind);
  maybeEnableRun();
  if (active.batchItem) batch.finish(active.batchItem,
    active.segments.length ? currentBatchTranscript(active) : null, reason, pauseBatch);
}

function downloadBatch(items) {
  const recordings = items.map(item => {
    const entry = { index: item.index + 1, file_name: item.file.name, source_bytes: item.file.size,
      status: item.status.toLowerCase(), error: item.failure || null };
    if (!item.transcript) return { ...entry, transcript: null };
    const { result, context, wallMs } = item.transcript;
    const names = reviewedSpeakerNames(result, context);
    const edits = new Map(context.textEdits);
    const segments = originalRows(result).map((row, index) => ({
      ...row,
      ...(edits.has(index) ? { original_text: row.text, text: edits.get(index) } : {}),
      ...(names.has(row.speaker) ? { speaker_name: names.get(row.speaker) } : {}),
    }));
    return { ...entry, transcript: {
      complete: context.complete, incomplete_reason: context.reason || null,
      audio_sec: result.audio_sec, wall_ms: wallMs, language: result.language ?? null,
      skipped_leading_sec: result.skipped_leading_sec ?? 0,
      dropped_windows: result.dropped_windows ?? null, diarization_error: result.diarization_error ?? null,
      dropped_window_details: result.dropped_window_details ?? null,
      segments, speaker_turns: result.turns,
    } };
  });
  download("franken-whisper-batch.transcripts.json",
    JSON.stringify({ schema: "franken_whisper.browser_batch.v1", recordings }, null, 2),
    "application/json");
}

function currentBatchTranscript(active) {
  return { result: state.result, context: state.resultContext, wallMs: state.wallMs, writer: active.writer };
}

function workerFailed(message) {
  if (state.activeRun) {
    interruptRun(`Processing failed: ${message}`, { restartEngine: true });
  } else {
    resetWorker(`Engine error: ${message}. Restart the engine and reload the models.`, "err", false);
  }
}

function stopRun() {
  const active = state.activeRun;
  if (!active) return;
  // Synchronous WASM cannot service a queued cancel message. Terminating its
  // worker stops it immediately; verified model files remain in the cache.
  interruptRun("Stopped by you.", { restartEngine: active.submitted, kind: "warn" });
}

function stopUnresponsiveDenoiser() {
  interruptRun(
    "The FastEnhancer denoiser stopped responding. Retry with audio clean-up turned off.",
    { restartEngine: true },
  );
}

function handle(m) {
  if (!m || typeof m.type !== "string") return;
  const runMessage = ["audio-meta", "partial-segments", "span", "result"].includes(m.type);
  if (m.operationId != null || runMessage) {
    const active = state.activeRun;
    if (!active || !active.submitted || m.operationId !== active.operationId) return;
  }
  state.lastWorkerMessageAt = performance.now();
  switch (m.type) {
    case "booted": {
      state.booted = true;
      state.canReadFiles = m.canReadFiles === true;
      state.lane = m.lane ?? "serial";
      if (state.recoveryNotice) {
        setStatus(state.recoveryNotice, state.recoveryKind);
      } else {
        setStatus(
          `engine booted (fw-wasm ${m.version}, ${state.lane} lane). Load the models to begin.`,
        );
      }
      $("load-models").disabled = false;
      maybeEnableRun();
      break;
    }
    case "model-progress": {
      const bar = $("progress-bar");
      const text = $("progress-text");
      $("progress-wrap").hidden = false;
      const files = selectedModels().flatMap((id) => [MODELS[id].weights, ...MODELS[id].sidecars]);
      const index = files.findIndex((spec) => spec.name === m.file);
      const base = files.slice(0, Math.max(0, index)).reduce((sum, spec) => sum + spec.bytes, 0);
      const total = selectionBytes();
      const done = base + (m.loaded ?? 0);
      const pct = Math.min(100, Math.floor((done / total) * 100));
      bar.style.width = `${pct}%`;
      const phase = m.phase === "rehash" ? "resuming (re-hashing banked bytes)" : m.phase;
      // Live rate + remaining-time estimate (EMA over deltas, per file).
      let eta = "";
      if (m.phase === "download") {
        const now = performance.now();
        const d = state.dl;
        if (d.lastFile !== m.file) {
          d.lastFile = m.file;
          d.lastAt = now;
          d.lastLoaded = m.loaded;
          d.rate = 0;
        } else if (now > d.lastAt) {
          const inst = ((m.loaded - d.lastLoaded) * 1000) / (now - d.lastAt);
          d.rate = d.rate === 0 ? inst : d.rate * 0.8 + inst * 0.2;
          d.lastAt = now;
          d.lastLoaded = m.loaded;
        }
        if (d.rate > 1) {
          const remainingBytes = total - done;
          eta = ` · ${fmtBytes(d.rate)}/s · about ${fmtDur(remainingBytes / d.rate)} left`;
        }
      }
      text.textContent = `${m.file}: ${fmtBytes(m.loaded)} of ${fmtBytes(m.total)} (${phase}); ${pct}% overall${eta}`;
      break;
    }
    case "stage": {
      state.activeStage = m.stage;
      const denoiseProgress = /^audio:denoise:(\d+)\/(\d+)$/.exec(m.stage);
      let label = STAGE_LABELS[m.stage] ?? m.stage;
      if (denoiseProgress) {
        const completed = Number(denoiseProgress[1]);
        const total = Number(denoiseProgress[2]);
        label =
          completed >= total
            ? `audio clean-up complete (${total} chunk${total === 1 ? "" : "s"}).`
            : `cleaning up the audio (FastEnhancer denoiser), chunk ${completed + 1} of ${total}…`;
      }
      setStatus(label);
      if (state.run) {
        if (m.stage === "sortformer:diarize") {
          state.run.phase = "sortformer";
          state.run.sortStartedAt = performance.now();
          const cue = document.querySelector("#live-cue .listening");
          if (cue) cue.textContent = "identifying speakers";
        } else if (m.stage === "fuse:project") {
          state.run.sortEndedAt = performance.now();
          state.run.phase = "fuse";
        }
        updateRunProgress();
      } else if (state.busy) {
        $("stage-line").hidden = false;
        $("stage-line").textContent = label;
      }
      break;
    }
    case "audio-meta": {
      if (!Number.isFinite(m.audio_sec) || m.audio_sec < 0) {
        interruptRun("The engine returned an invalid audio duration.", { restartEngine: true });
        break;
      }
      state.activeRun.audioSec = m.audio_sec;
      state.activeRun.offsetSec = Number.isFinite(m.skipped_leading_sec)
        ? Math.max(0, m.skipped_leading_sec)
        : 0;
      state.activeStage = "whisper:decode";
      beginRun(m.audio_sec);
      state.run.offsetSec = state.activeRun.offsetSec;
      state.run.denoised = m.denoised === true;
      const skipped =
        state.run.offsetSec > 0.5
          ? `skipped ${fmtDur(state.run.offsetSec)} of leading silence; `
          : "";
      setStatus(
        `decoded ${fmtDur(m.audio_sec)} of audio; ${skipped}transcription starts now ` +
          `(${state.run.windowsTotal} window${state.run.windowsTotal === 1 ? "" : "s"} of up to 30 s each)`,
      );
      break;
    }
    case "partial-segments": {
      appendLiveSegments(m.segments ?? []);
      break;
    }
    case "span": {
      const run = state.run;
      if (!run) break;
      if (m.span === "encoder_window") {
        const now = performance.now();
        run.windowSecs.push((now - run.lastWindowAt) / 1000);
        run.lastWindowAt = now;
        run.windowsDone += 1;
      }
      // sortformer_tick needs no bookkeeping: the 1-second repaint shows the
      // countdown, and the tick's arrival proves the stage is alive.
      updateRunProgress();
      break;
    }
    case "whisper-ready": {
      state.loadedModels.add("whisper");
      setStatus("Whisper loaded.");
      break;
    }
    case "sortformer-ready": {
      state.loadedModels.add("sortformer");
      setStatus("Sortformer loaded.");
      break;
    }
    case "denoiser-ready": {
      state.loadedModels.add("denoiser");
      break;
    }
    case "ready": {
      state.loadedModels.add("whisper");
      if (m.sortformerReady !== false) state.loadedModels.add("sortformer");
      if (m.denoiserReady !== false) state.loadedModels.add("denoiser");
      state.loadingModels = false;
      state.recoveryNotice = null;
      state.lane = m.lane ?? "serial";
      $("progress-wrap").hidden = true;
      $("load-models").disabled = true;
      $("load-models").querySelector("span").textContent = "Models loaded ✓";
      const laneNote =
        m.lane === "threaded"
          ? `threaded engine, ${m.threads} workers`
          : "serial engine (this browser gets the single-thread build)";
      // The production click-path harness recognizes the default two-model route.
      const readyLabel = $("diarize").checked ? "Both models ready" : "Selected models ready";
      setStatus(`${readyLabel} (${laneNote}). Pick a recording.`, "ok");
      maybeEnableRun();
      break;
    }
    case "result": {
      const active = state.activeRun;
      if (!m.result || !Number.isFinite(m.result.audio_sec) || m.result.audio_sec < 0 ||
          !Array.isArray(m.result.speaker_segments) || !Array.isArray(m.result.turns) ||
          !Array.isArray(transcriptRows(m.result)) ||
          transcriptRows(m.result).some((segment) => !segment || typeof segment.text !== "string")) {
        interruptRun("The engine returned an invalid transcript result.", { restartEngine: true });
        break;
      }
      state.busy = false;
      state.result = m.result;
      state.resultContext = resultContext(active, true);
      state.wallMs = Number.isFinite(m.wall_ms) ? Math.max(0, m.wall_ms) : performance.now() - active.startedAt;
      state.nameMap = buildSpeakerNameMap(m.result, active.names);
      editor.open(originalRows(state.result), [], active.writer?.editText);
      setReviewSource(active.file, active.writer ? (label, name) => active.writer.rename(label, name) : null);
      active.writer?.finish({ context: state.resultContext, wallMs: state.wallMs }, state.result);
      finishRunCalibration();
      state.activeRun = null;
      state.run = null;
      state.activeStage = "idle";
      hideRunProgress();
      $("progress-wrap").hidden = true;
      renderResult();
      if (m.result.diarization_error) {
        setStatus("Transcription finished. Speaker identification was unavailable.", "warn");
      } else {
        setStatus("Done.", "ok");
      }
      maybeEnableRun();
      if (active.batchItem) batch.finish(active.batchItem, currentBatchTranscript(active));
      break;
    }
    case "cache-cleared": {
      // Deleting OPFS entries cannot release weights held in WASM memory.
      // Retire that worker before a lighter selection starts loading again.
      resetWorker("Cache cleared. Select the models to load.", "ok");
      refreshModelSelection();
      break;
    }
    case "error": {
      if (state.activeRun) {
        interruptRun(`Processing failed: ${m.message}`, {
          restartEngine: !m.invalidVocabulary && !m.invalidAudio,
          pauseBatch: !m.invalidAudio,
        });
        break;
      }
      if (!state.booted) {
        resetWorker(String(m.message ?? "The engine could not boot."), "err", false);
        break;
      }
      state.loadingModels = false;
      state.activeStage = "idle";
      $("progress-wrap").hidden = true;
      setStatus(`error: ${m.message}`, "err");
      // A failed model load must leave a way forward: re-enable the load
      // button as a retry (already-verified files are skipped, a partial
      // download resumes from its last byte).
      if (!state.modelsReady) {
        const btn = $("load-models");
        btn.disabled = false;
        btn.querySelector("span").textContent = "Retry loading models";
      }
      maybeEnableRun();
      break;
    }
    default:
      break;
  }
}

// ---- rendering -------------------------------------------------------------

function originalRows(result) {
  return result.diarized === false ? result.segments : result.speaker_segments;
}

function transcriptRows(result) {
  return editor.rows(originalRows(result));
}

function renderResult(refreshReview = true) {
  const r = state.result;
  const context = state.resultContext;
  if (!r || !context) return;
  const rt = r.audio_sec > 0 ? (state.wallMs / 1000 / r.audio_sec).toFixed(2) : "?";
  const speakers = new Set(r.speaker_segments.map((s) => s.speaker).filter((s) => s != null));
  $("result-placeholder").hidden = true;
  $("result-wrap").hidden = false;
  const named = state.nameMap.size > 0;
  const attributed = context.complete && r.diarized !== false;
  if (refreshReview) renderSpeakerReview(r.speaker_segments, attributed);
  const notice = $("result-notice");
  const speakerWarning = r.diarization_error ? `Speaker identification failed: ${r.diarization_error}` : "";
  const completedNotice = [speakerWarning, transcriptGapNotice(r)].filter(Boolean).join(" ");
  notice.hidden = context.complete && !completedNotice;
  notice.textContent = context.complete ? completedNotice :
    `Incomplete transcript. ${context.reason} Only received transcript windows are included; ` +
    "the recording was not fully processed and speaker attribution is unavailable.";
  $("result-meta").textContent = context.complete
    ? `${context.fileName} · ${fmtTime(r.audio_sec)} of audio · ${(state.wallMs / 1000).toFixed(1)} s wall ` +
      `(${rt}× realtime on this machine) · ` +
      (attributed ? `${speakers.size} speaker(s) · ${r.turns.length} turns` : (speakerWarning ? "speaker labels unavailable" : "speaker identification off")) +
      (context.speakerEdits?.length ? " · speaker names reviewed" : named ? " · names assigned by first appearance" : "") +
      ((r.skipped_leading_sec ?? 0) > 0.5
        ? ` · skipped ${fmtDur(r.skipped_leading_sec)} of leading silence`
        : "") +
      (r.dropped_windows > 0 ? ` · ⚠ ${r.dropped_windows} dropped window(s)` : "")
    : `${context.fileName} · incomplete · ${r.speaker_segments.length} received segment(s) · ` +
      `${(state.wallMs / 1000).toFixed(1)} s elapsed`;

  const box = $("output");
  box.textContent = "";
  for (const seg of transcriptRows(r)) {
    const row = document.createElement("div");
    row.className = "seg";
    const t = document.createElement("span");
    t.className = "t";
    t.textContent = `${fmtTime(seg.start_sec)}–${fmtTime(seg.end_sec)}`;
    row.appendChild(t);
    if (attributed) {
      const spk = document.createElement("span");
      spk.className = `spk ${speakerClass(seg.speaker)}`;
      spk.textContent = displaySpeaker(seg.speaker, state.nameMap);
      if (seg.speaker != null && state.nameMap.has(seg.speaker)) {
        spk.title = `detected as ${seg.speaker}`;
      }
      row.appendChild(spk);
    }
    const txt = document.createElement("span");
    txt.textContent = seg.text;
    row.appendChild(txt);
    box.appendChild(row);
  }
  if (!transcriptRows(r).length) box.textContent = r.dropped_windows > 0 ? "(no transcript recovered)" : "(no speech detected)";
  $("download-md").hidden = false;
  $("download-html").hidden = false;
  $("download-srt").hidden = false;
  $("download-vtt").hidden = false;
}

// ---- exports ---------------------------------------------------------------

function exportMd() {
  const r = state.result;
  const context = state.resultContext;
  if (!r || !context) return;
  const lines = [
    `# ${context.complete ? "Transcript" : "Incomplete transcript"} — ${context.fileName}`,
    "",
    context.complete
      ? "- Status: complete"
      : `- **Status: incomplete.** ${context.reason}`,
    context.complete
      ? (r.diarized === false ? "- Engine: franken_whisper wasm (Whisper large-v3-turbo)" : "- Engine: franken_whisper wasm (Whisper large-v3-turbo + Sortformer diarization)")
      : "- Engine: franken_whisper wasm (received Whisper large-v3-turbo transcript windows)",
    context.complete
      ? `- Audio: ${r.audio_sec.toFixed(1)} s · ${r.diarized === false ? "transcribed" : "transcribed + diarized"} in ${(state.wallMs / 1000).toFixed(1)} s in this browser`
      : `- Stopped after ${(state.wallMs / 1000).toFixed(1)} s; only received text is included. The recording was not fully processed and speaker attribution is unavailable.`,
    context.complete && state.nameMap.size > 0
      ? `- ${context.speakerEdits?.length ? "Reviewed speaker names" : "Speaker names were assigned to detected voices in order of first appearance"} (${[...state.nameMap.entries()].map(([k, v]) => `${k} = ${v}`).join(", ")})`
      : null,
    r.diarization_error ? `- Speaker identification failed: ${r.diarization_error}` : null,
    r.dropped_windows > 0
      ? `- **Warning: ${transcriptGapNotice(r)}**`
      : null,
    "",
  ].filter((l) => l !== null);
  for (const seg of transcriptRows(r)) {
    const attribution = context.complete && r.diarized !== false ? ` ${displaySpeaker(seg.speaker, state.nameMap)}` : "";
    lines.push(
      `**[${fmtTime(seg.start_sec)}–${fmtTime(seg.end_sec)}]${attribution}:** ${seg.text.trim()}`,
    );
    lines.push("");
  }
  download(`${context.fileName}${context.complete ? "" : ".incomplete"}.transcript.md`, lines.join("\n"), "text/markdown");
}

function esc(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

const SPK_COLORS = ["#34d399", "#fbbf24", "#93c5fd", "#f9a8d4"];

function exportHtml() {
  const r = state.result;
  const context = state.resultContext;
  if (!r || !context) return;
  const title = `${context.complete ? "Transcript" : "Incomplete transcript"} — ${context.fileName}`;
  const rows = transcriptRows(r)
    .map((seg) => {
      const m = /^SPEAKER_(\d+)$/.exec(seg.speaker ?? "");
      const color = m ? SPK_COLORS[Number(m[1]) % 4] : "#94a3b8";
      const attribution = context.complete && r.diarized !== false
        ? ` <span class="spk" style="color:${color};border-color:${color}66">${esc(displaySpeaker(seg.speaker, state.nameMap))}</span>`
        : "";
      return `      <div class="seg"><span class="t">${fmtTime(seg.start_sec)}–${fmtTime(seg.end_sec)}</span>${attribution} ${esc(seg.text.trim())}</div>`;
    })
    .join("\n");
  const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(title)}</title>
<style>
  body{margin:0;background:#060b09;color:#d6e5dd;font:16px/1.75 ui-sans-serif,system-ui,sans-serif;padding:3rem 1.5rem}
  main{max-width:46rem;margin:0 auto}
  h1{font-size:1.3rem;color:#a7f3d0}
  .meta{color:#7d8f86;font-size:.85rem;margin-bottom:2rem}
  .notice{color:#fbbf24;border-left:2px solid;padding-left:.8rem}
  .seg{margin:.6rem 0}
  .t{color:#5f7a6e;font-family:ui-monospace,monospace;font-size:.75rem;margin-right:.5rem}
  .spk{font-family:ui-monospace,monospace;font-size:.72rem;font-weight:800;border:1px solid;border-radius:999px;padding:.08rem .5rem;margin-right:.5rem}
</style></head><body><main>
  <h1>${esc(title)}</h1>
  <div class="meta">${context.complete
    ? `franken_whisper wasm (large-v3-turbo${r.diarized === false ? "" : " + Sortformer"}) · ${r.audio_sec.toFixed(1)} s of audio · processed in ${(state.wallMs / 1000).toFixed(1)} s in the browser`
    : `franken_whisper wasm · received transcript windows · ${(state.wallMs / 1000).toFixed(1)} s elapsed`}</div>
${context.complete ? "" : `  <p class="notice"><strong>Incomplete transcript.</strong> ${esc(context.reason)} Only received text is included. The recording was not fully processed and speaker attribution is unavailable.</p>`}
${r.diarization_error ? `  <p class="notice">Speaker identification failed: ${esc(r.diarization_error)}</p>` : ""}
${r.dropped_windows > 0 ? `  <p class="notice">${esc(transcriptGapNotice(r))}</p>` : ""}
${rows}
</main></body></html>
`;
  download(`${context.fileName}${context.complete ? "" : ".incomplete"}.transcript.html`, html, "text/html");
}

function download(name, text, mime) {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

// ---- input wiring ----------------------------------------------------------

function refreshModelSelection() {
  maybeEnableRun();
  $("selection-size").textContent = fmtBytes(selectionBytes());
  $("local-model-names").textContent = selectedModels().flatMap((id) =>
    [MODELS[id].weights, ...MODELS[id].sidecars].map((file) => file.name)).join(", ");
  if (!state.worker && state.recoveryNotice) {
    setLoadButton("Retry starting engine", state.busy || state.loadingModels);
  } else {
    setLoadButton(state.modelsReady ? "Models loaded ✓" : `Load models (${fmtBytes(selectionBytes())})`,
      !state.booted || state.modelsReady || state.loadingModels || state.busy);
  }
}

function maybeEnableRun() {
  state.modelsReady = selectedModels().every((id) => state.loadedModels.has(id));
  const recording = state.recorder !== null;
  $("saved-open").disabled = state.busy || recording;
  $("keep-transcript").disabled = state.busy;
  $("diarize").disabled = state.busy || state.loadingModels || recording;
  $("clean-audio").disabled = state.busy || state.loadingModels || recording;
  const available = batch.count ? batch.hasPending : !!state.file;
  $("run").textContent = batch.count ? "Transcribe queued recordings" :
    ($("diarize").checked ? "Transcribe + diarize" : "Transcribe");
  $("run").disabled = !(state.modelsReady && available && !state.busy && !state.loadingModels && !recording);
  batch.controls(state.busy || recording || state.loadingModels);
  $("stop").hidden = !state.busy;
  $("stop").disabled = !state.busy;
  $("clear-cache").disabled = !state.booted || state.busy || state.loadingModels || recording;
  $("record").disabled = !MicrophoneRecorder.supported() || state.busy || state.loadingModels || recording;
  $("record-stop").hidden = !recording;
  $("record-stop").disabled = !state.recorder?.running || state.recorder?.stopping;
  $("record-cancel").hidden = !recording;
  $("record-meter").hidden = !recording;
  const inputLocked = recording || batch.active;
  $("file-input").disabled = inputLocked;
  $("sample").disabled = inputLocked || batch.count > 0;
  $("record").disabled ||= batch.count > 0;
  $("drop").setAttribute("aria-disabled", String(inputLocked));
  if (recording) $("load-models").disabled = true;
}

function acceptFiles(selection) {
  const files = Array.from(selection ?? []);
  if (!files.length || state.recorder || batch.active) return;
  if (files.length === 1 && !batch.count) {
    acceptFile(files[0]);
    return;
  }
  state.file = null;
  batch.add(files);
}

function acceptFile(file) {
  if (!file || state.recorder || batch.count) return false;
  state.file = file;
  $("record-status").textContent = "";
  $("drop-hint").textContent = `${file.name} (${fmtBytes(file.size)}), ready.`;
  maybeEnableRun();
  return true;
}

async function startRecording() {
  if (state.recorder || state.busy || state.loadingModels || !MicrophoneRecorder.supported()) return;
  releaseReviewAudio();
  const recorder = new MicrophoneRecorder({
    onProgress({ seconds, level, limit }) {
      if (state.recorder !== recorder) return;
      $("record-time").textContent = `${fmtTime(seconds)} / ${fmtTime(limit)}`;
      $("record-level").value = level;
    },
    onComplete({ file, seconds, reason }) {
      if (state.recorder !== recorder) return;
      state.recorder = null;
      acceptFile(file);
      offerRecordingDownload($("save-recording"), file);
      refreshModelSelection();
      const notice = reason === "limit" ? "Recording limit reached. " :
        reason === "interrupted" ? "Microphone interrupted. Captured audio saved. " : "";
      $("record-status").textContent = `${notice}${fmtTime(seconds)} ready. Select Transcribe to process it.`;
    },
    onError(error) {
      if (state.recorder !== recorder) return;
      state.recorder = null;
      refreshModelSelection();
      $("record-status").textContent = `Recording failed. ${error.message ?? error}`;
    },
  });
  state.recorder = recorder;
  $("consent").hidden = true;
  $("record-time").textContent = "";
  $("record-level").value = 0;
  $("record-status").textContent = "Allow microphone access to start recording.";
  maybeEnableRun();
  try {
    const started = await recorder.start();
    if (state.recorder !== recorder || !started) return;
    $("record-status").textContent = "Recording locally. Stop to use the audio for transcription.";
    maybeEnableRun();
  } catch (error) {
    if (state.recorder !== recorder) return;
    state.recorder = null;
    refreshModelSelection();
    $("record-status").textContent = error.name === "NotAllowedError"
      ? "Microphone access was denied. Allow it in your browser’s site settings, then try again."
      : `Could not start recording. ${error.message ?? error}`;
  }
}

function cancelRecording() {
  const recorder = state.recorder;
  if (!recorder) return;
  state.recorder = null;
  recorder.cancel();
  refreshModelSelection();
  $("record-status").textContent = "Recording cancelled.";
}

function runOptions() {
  const names = parseSpeakerNames($("speaker-names").value);
  return {
    names,
    vocabulary: $("custom-vocabulary").value || undefined,
    prompt: names.length ? `Speakers: ${names.join(", ")}.` : undefined,
    language: $("language").value === "auto" ? undefined : $("language").value,
    denoise: $("clean-audio").checked,
    diarize: $("diarize").checked,
  };
}

async function startRun(file, options, batchItem = null) {
  if (!file || state.busy || state.loadingModels || state.recorder || !state.modelsReady || !state.worker) return;
  releaseReviewAudio();
  const worker = state.worker;
  const active = {
    ...options,
    operationId: state.nextOperationId++,
    writer: saved.begin(),
    workerGeneration: state.workerGeneration,
    fileName: file.name,
    file,
    batchItem,
    startedAt: performance.now(),
    submitted: false,
    audioSec: null,
    offsetSec: 0,
    segments: [],
  };
  state.activeRun = active;
  state.busy = true;
  state.run = null;
  state.activeStage = "audio:read";
  state.lastWorkerMessageAt = performance.now();
  state.recoveryNotice = null;
  $("load-models").disabled = true;
  $("download-md").hidden = true;
  $("download-html").hidden = true;
  $("download-srt").hidden = true;
  $("download-vtt").hidden = true;
  $("result-wrap").hidden = true;
  $("result-placeholder").hidden = false;
  hideRunProgress();
  $("stage-line").hidden = false;
  $("stage-line").textContent = `Reading ${active.fileName}…`;
  setStatus(`Reading ${active.fileName}…`);
  maybeEnableRun();
  try {
    const isCurrent = () => state.activeRun === active && state.worker === worker &&
      state.workerGeneration === active.workerGeneration;
    const input = await readAudioInput(file, isCurrent, state.canReadFiles);
    if (!input || !isCurrent()) return;
    const { buf, ext } = input;
    active.submitted = true;
    state.activeStage = "audio:decode";
    setStatus(`Processing ${active.fileName}…`);
    try {
      worker.postMessage({
        type: "transcribe",
        operationId: active.operationId,
        ...(input.file ? { file: input.file } : { audio: buf }),
        ext,
        prompt: active.prompt,
        vocabulary: active.vocabulary,
        language: active.language,
        denoise: active.denoise,
        diarize: active.diarize,
      }, input.file ? [] : [buf]);
    } catch (error) {
      active.submitted = false;
      throw error;
    }
  } catch (error) {
    // A stopped file read may settle after a different run has already
    // started. Its failure belongs only to the retired attempt.
    if (state.activeRun !== active) return;
    interruptRun(`Could not read or send ${active.fileName}: ${error.message ?? error}`, { pauseBatch: false });
  }
}

function init() {
  editor = transcriptEditor(edits => {
    state.resultContext.textEdits = edits;
    renderResult(false);
  }, fmtTime);
  batch = recordingBatch(startRun, item => {
    const row = item.transcript;
    showTranscript(row, item.file, row.writer?.editText, row.writer?.rename);
  }, downloadBatch, () => {
    $("drop-hint").textContent = batch.count
      ? batch.count + " recordings in this batch. Choose more to add them."
      : "Drop recordings here, or click to choose.";
    maybeEnableRun();
  });
  saved = savedTranscriptControls("turbo", () => !state.busy && !state.recorder, restoreSaved);
  $("review-player").addEventListener("timeupdate", () => {
    const audio = $("review-player");
    if (state.reviewEnd !== null && audio.currentTime >= state.reviewEnd) {
      state.reviewEnd = null;
      audio.pause();
    }
  });
  $("review-file").addEventListener("change", event => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || !state.resultContext) return;
    const { fileName, sourceBytes } = state.resultContext;
    if (file.name !== fileName || (sourceBytes != null && file.size !== sourceBytes)) {
      $("review-status").textContent = "Choose the original recording named " + fileName + ".";
      return;
    }
    setReviewSource(file, state.persistName);
    renderSpeakerReview(state.result.speaker_segments, state.resultContext.complete && state.result.diarized !== false);
  });
  globalThis.addEventListener("pagehide", releaseReviewAudio);
  $("license").textContent =
    `${MODELS.whisper.label}: ${MODELS.whisper.license} · ${MODELS.sortformer.label}: ${MODELS.sortformer.license}`;

  $("load-models").addEventListener("click", () => {
    if (state.busy || state.loadingModels || state.recorder) return;
    if (!state.booted || !state.worker) {
      resetWorker("Reload the models once the engine is ready.", "warn");
      return;
    }
    $("consent").hidden = false;
    $("load-models").disabled = true;
  });
  function loadSelectedModels(localFiles) {
    if (state.busy || state.loadingModels || state.recorder || !state.booted || !state.worker) return;
    $("consent").hidden = true;
    state.recoveryNotice = null;
    state.loadingModels = true;
    setLoadButton("Loading models…", true);
    const cacheFiles = $("cache-local-models").checked;
    setStatus(localFiles
      ? (cacheFiles ? "verifying and caching local model files…" : "verifying models from disk…")
      : "loading models (verified cache first; missing downloads resume where they left off)…");
    maybeEnableRun();
    try {
      state.worker.postMessage({
        type: "load-models", diarize: $("diarize").checked, denoise: $("clean-audio").checked,
        ...(localFiles ? (cacheFiles ? { localFiles } : { directFiles: localFiles }) : {}),
      });
    } catch (error) {
      workerFailed(error.message ?? String(error));
    }
  }
  $("consent-yes").addEventListener("click", () => loadSelectedModels());
  const localModelInput = $("local-model-files");
  $("choose-local-models").addEventListener("click", () => localModelInput.click());
  localModelInput.addEventListener("change", () => {
    const files = Array.from(localModelInput.files);
    localModelInput.value = "";
    if (files.length && !$("consent").hidden) loadSelectedModels(files);
  });
  $("consent-no").addEventListener("click", () => {
    $("consent").hidden = true;
    $("load-models").disabled = !state.booted || state.modelsReady || state.busy || state.loadingModels || state.recorder !== null;
  });
  $("clear-cache").addEventListener("click", () => {
    if (state.busy || state.loadingModels || state.recorder || !state.booted || !state.worker) return;
    state.loadingModels = true;
    $("load-models").disabled = true;
    maybeEnableRun();
    try {
      state.worker.postMessage({ type: "clear-cache" });
    } catch (error) {
      workerFailed(error.message ?? String(error));
    }
  });

  const drop = $("drop");
  const input = $("file-input");
  drop.addEventListener("click", () => { if (!state.recorder) input.click(); });
  drop.addEventListener("keydown", (e) => {
    if (!state.recorder && (e.key === "Enter" || e.key === " ")) input.click();
  });
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("hover");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("hover"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("hover");
    acceptFiles(e.dataTransfer?.files);
  });
  input.addEventListener("change", () => {
    acceptFiles(input.files);
    input.value = "";
  });

  $("sample").addEventListener("click", async () => {
    if (state.recorder) return;
    const selectedFile = state.file;
    try {
      const resp = await fetch("./assets/samples/jfk-1961.mp3");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      if (state.file !== selectedFile) return;
      if (!acceptFile(new File([blob], "jfk-1961.mp3", { type: "audio/mpeg" }))) return;
      setStatus("Sample loaded: JFK inaugural excerpt, 11 seconds, one speaker.", "ok");
    } catch (e) {
      if (!state.recorder) setStatus(`could not fetch the sample: ${e.message ?? e}`, "err");
    }
  });

  for (const id of ["diarize", "clean-audio"]) {
    $(id).addEventListener("change", () => {
      refreshModelSelection();
      if (state.booted && !state.busy && !state.loadingModels) {
        setStatus(state.modelsReady ? "Selected models ready. Pick a recording." : "Load the selected models to continue.");
      }
    });
  }
  if (!MicrophoneRecorder.supported()) {
    $("record-status").textContent = "Microphone capture is unavailable in this browser. Choose an audio file to transcribe.";
  }
  $("record").addEventListener("click", startRecording);
  $("record-stop").addEventListener("click", () => {
    if (!state.recorder?.running) return;
    state.recorder.stop();
    $("record-status").textContent = "Finishing the recording…";
    maybeEnableRun();
  });
  $("record-cancel").addEventListener("click", cancelRecording);
  globalThis.addEventListener("pagehide", cancelRecording);
  refreshModelSelection();
  $("run").addEventListener("click", () => batch.count
    ? batch.start(runOptions()) : startRun(state.file, runOptions()));
  $("stop").addEventListener("click", stopRun);

  for (const format of ["srt", "vtt"]) {
    $(`download-${format}`).addEventListener("click", () => {
      const context = state.resultContext;
      if (!state.result || !context) return;
      const label = context.complete && state.result.diarized !== false
        ? (speaker) => displaySpeaker(speaker, state.nameMap) : undefined;
      const filename = `${context.fileName}${context.complete ? "" : ".incomplete"}.${format}`;
      download(filename, captionFile(transcriptRows(state.result), format, label),
        format === "vtt" ? "text/vtt" : "application/x-subrip");
    });
  }
  $("download-md").addEventListener("click", exportMd);
  $("download-html").addEventListener("click", exportHtml);

  maybeEnableRun();
  bootWorker();
}

init();
