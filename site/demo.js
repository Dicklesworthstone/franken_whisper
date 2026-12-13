// Lightweight transcription with either pinned tiny model and the serial WASM engine.
import { MicrophoneDraft } from "./live-draft.js?v=@SITEV@";
import { readAudioInput } from "./audio-input.js?v=@SITEV@";
import { MODELS } from "./model-manifest.js?v=@SITEV@";
import { captionFile, transcriptGapNotice } from "./captions.js?v=@SITEV@";
import { MicrophoneRecorder, offerRecordingDownload } from "./microphone.js?v=@SITEV@";
import { transcriptEditor } from "./transcript-editor.js?v=@SITEV@";
import { editSavedText, savedTranscriptControls } from "./saved-transcripts.js?v=@SITEV@";

const $ = (id) => document.getElementById(id);
let saved;
let editor;

const state = {
  worker: null,
  ready: false,
  modelId: "tiny-en",
  canPinLanguage: false,
  canTranslate: false,
  canReadFiles: false,
  recorder: null,
  draft: null,
  pendingDraft: null,
  nextRequestId: 1,
  fileName: null,
  activeFile: null,
  result: null,
  wallMs: 0,
};

function setStatus(text, kind = "info") {
  const el = $("demo-status");
  el.textContent = text;
  el.className = `status ${kind}`;
}

function fmtTime(sec) {
  if (sec == null) return "--:--";
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}.${String(Math.floor((s % 1) * 10))}`;
}

function appendSegments(box, segments) {
  for (const seg of segments) {
    const row = document.createElement("div");
    row.className = "seg";
    const time = document.createElement("span");
    time.className = "t";
    time.textContent = `[${fmtTime(seg.start_sec)} → ${fmtTime(seg.end_sec)}]`;
    const words = document.createElement("span");
    words.textContent = seg.text;
    row.append(time, words);
    box.appendChild(row);
  }
}

function renderSegments(result) {
  const box = $("demo-output");
  box.textContent = "";
  appendSegments(box, editor.rows(result.segments));
  if (!result.segments.length) {
    box.textContent = result.dropped_windows > 0 ? "(no transcript recovered)" : "(no speech detected)";
  }
}

// ---- exports -------------------------------------------------------------

function exportStem() {
  return state.fileName + (state.result.task === "translate" ? ".en" : "") +
    (state.result.incomplete ? ".incomplete" : "");
}

function resultLabel(result) {
  if (result.task === "translate") return result.incomplete ? "Incomplete English translation" : "English translation";
  return result.incomplete ? "Incomplete transcript" : "Transcript";
}

function languageNote(result, modelId, requestedLanguage) {
  if (requestedLanguage) return ` · Pinned language: ${requestedLanguage}`;
  return modelId === "tiny" && result.language ? ` · Detected language: ${result.language}` : "";
}

function resultDescription() {
  const { result, wallMs } = state;
  const language = languageNote(result, result.modelId, result.requestedLanguage);
  if (result.incomplete) return `${resultLabel(result)}. ${result.incomplete}${language}`;
  const action = result.task === "translate" ? "translated into English" : "transcribed";
  return `${result.audio_sec.toFixed(1)} s of audio · ${action} in ${(wallMs / 1000).toFixed(1)} s in this browser${language}`;
}

function markdownExport() {
  const { result, fileName } = state;
  const lines = [
    `# ${resultLabel(result)} — ${fileName}`,
    "",
    `- Engine: franken_whisper wasm · ${MODELS[result.modelId].label}`,
    `- ${resultDescription()}`,
    result.dropped_windows > 0 ? `- **Warning: ${transcriptGapNotice(result)}**` : null,
    "",
  ].filter((l) => l !== null);
  for (const seg of editor.rows(result.segments)) {
    lines.push(`**[${fmtTime(seg.start_sec)} → ${fmtTime(seg.end_sec)}]** ${seg.text.trim()}`);
    lines.push("");
  }
  return lines.join("\n");
}

function esc(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function htmlExport() {
  const { result, fileName } = state;
  const title = `${resultLabel(result)} — ${esc(fileName)}`;
  const rows = editor.rows(result.segments)
    .map(
      (seg) =>
        `      <div class="seg"><span class="t">[${fmtTime(seg.start_sec)} → ${fmtTime(seg.end_sec)}]</span> ${esc(seg.text.trim())}</div>`,
    )
    .join("\n");
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title}</title>
<style>
  body{margin:0;background:#04100a;color:#d1fae5;font:16px/1.7 ui-sans-serif,system-ui,sans-serif;padding:3rem 1.5rem}
  main{max-width:46rem;margin:0 auto}
  h1{font-size:1.3rem;color:#a7f3d0}
  .meta{color:#64748b;font-size:.85rem;margin-bottom:2rem}
  .seg{margin:.6rem 0}
  .t{color:#10b981;font-family:ui-monospace,monospace;font-size:.8rem;margin-right:.5rem}
</style></head><body><main>
  <h1>${title}</h1>
  <div class="meta">franken_whisper wasm · ${esc(MODELS[result.modelId].label)} · ${esc(resultDescription())}</div>
${result.dropped_windows > 0 ? `  <p>${esc(transcriptGapNotice(result))}</p>` : ""}
${rows}
</main></body></html>
`;
}

function download(name, text, mime) {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

// ---- wiring --------------------------------------------------------------

function refreshInputs() {
  $("custom-vocabulary").disabled = !!state.activeFile || !!state.recorder;
  $("keep-transcript").disabled = $("saved-open").disabled = !!state.activeFile || !!state.recorder;
  $("spoken-language-field").hidden = state.modelId !== "tiny";
  $("speech-task-field").hidden = !state.canTranslate;
  $("speech-task").disabled = !state.canTranslate || !!state.activeFile || !!state.recorder;
  $("spoken-language").disabled = !state.ready || !state.canPinLanguage || !!state.activeFile || !!state.recorder;
  $("language-unavailable").hidden = state.modelId !== "tiny" || !state.ready || state.canPinLanguage;
  $("demo-model").disabled = !!state.activeFile || !!state.recorder || (!!state.worker && !state.ready);
  $("live-captions").disabled = !!state.activeFile || !!state.recorder;
  $("demo-file").disabled = !state.ready || !!state.activeFile || !!state.recorder;
  const recorder = state.recorder;
  const button = $("record-audio");
  button.disabled = recorder ? recorder.stopping : !state.ready || !!state.activeFile || !MicrophoneRecorder.supported();
  button.textContent = recorder ? (recorder.running ? "Finish recording" : "Cancel microphone request") : "Record audio";
}

function selectedLanguage() {
  const code = $("spoken-language").value;
  return state.canPinLanguage && code && code !== "auto" ? code : null;
}

function runOptions() {
  return { modelId: state.modelId, requestedLanguage: selectedLanguage(),
    task: state.canTranslate && $("speech-task").value === "translate" ? "translate" : "transcribe",
    vocabulary: $("custom-vocabulary").value || undefined, microphoneDraft: [], writer: saved.begin() };
}

function closeDraft() {
  state.draft?.close();
  state.draft = null;
  // The synchronous WASM call can still reply. Its ID belongs only to the
  // retired draft, even if a final file decode has since been queued.
  state.pendingDraft?.resolve(null);
  state.pendingDraft = null;
}

function startDraft(recorder, capture) {
  $("draft-segments").textContent = "";
  $("draft-label").textContent = capture.task === "translate" ? "Live English translation" : "Live draft";
  $("draft-wrap").hidden = !$("live-captions").checked;
  if ($("draft-wrap").hidden) return;
  const worker = state.worker;
  state.draft = new MicrophoneDraft(recorder, (audio) => new Promise((resolve, reject) => {
    const id = state.nextRequestId++;
    state.pendingDraft = { id, resolve, reject };
    try {
      worker.postMessage({ type: "transcribe", id, audio, ext: "wav", task: capture.task, language: capture.requestedLanguage, vocabulary: capture.vocabulary }, [audio]);
    } catch (error) {
      state.pendingDraft = null;
      reject(error);
    }
  }), (segments) => {
    if (!segments.length) return;
    capture.microphoneDraft.push(...segments);
    capture.writer?.append(savedMeta(capture, "Only the live microphone draft is included."), segments);
    appendSegments($("draft-segments"), segments);
  }, () => {
    $("draft-label").textContent = "Live draft interrupted. Recording continues.";
  });
}

function savedMeta(run, reason = "", wallMs = 0) {
  return { context: { fileName: run.name, modelId: run.modelId, requestedLanguage: run.requestedLanguage, task: run.task, complete: !reason, reason }, wallMs };
}

function showResult(fileName, result, wallMs, modelId, requestedLanguage, task = "transcribe", edits = [], persist = null) {
  state.fileName = fileName;
  state.result = { ...result, modelId, requestedLanguage, task };
  state.wallMs = wallMs;
  $("draft-wrap").hidden = true;
  const label = task === "translate" ? resultLabel(state.result) : `${result.incomplete ? "Incomplete" : "Completed"} transcript`;
  $("completed-label").textContent = [`${label} · ${fileName}`, transcriptGapNotice(result)].filter(Boolean).join(" · ");
  $("completed-label").hidden = false;
  editor.open(result.incomplete ? [] : result.segments, edits, persist);
  renderSegments(result);
  for (const format of ["md", "html", "srt", "vtt"]) $(`demo-export-${format}`).disabled = false;
}

function receiveWindow(run, incoming) {
  if (!Array.isArray(incoming)) return;
  const segments = incoming.filter(s => typeof s?.text === "string" && s.text.trim());
  if (!segments.length) return;
  if (run.writer) {
    const meta = savedMeta(run, "Only received decoder windows are included.");
    if (!run.segments.length && run.microphoneDraft.length) run.writer.replacePrefix(meta, segments);
    else run.writer.append(meta, segments);
  }
  if (!run.segments.length) {
    $("draft-segments").textContent = "";
    $("draft-label").textContent = `${run.task === "translate" ? "Translating into English" : "Transcribing"} · ${run.name}`;
    $("draft-wrap").hidden = false;
  }
  run.segments.push(...segments);
  appendSegments($("draft-segments"), segments);
}

function recover(run, reason) {
  if (!run) return false;
  const segments = run.segments.length ? run.segments : run.microphoneDraft;
  if (!segments.length) return false;
  const origin = run.segments.length ? "Only received decoder windows are included." : "Only the live microphone draft is included.";
  const incomplete = `${reason} ${origin}`;
  showResult(run.name, { segments, incomplete }, 0, run.modelId, run.requestedLanguage, run.task);
  run.writer?.finish(savedMeta(run, incomplete), state.result);
  return true;
}

function retireWorker(message, kind) {
  closeDraft();
  const worker = state.worker;
  state.worker = null;
  worker?.terminate();
  state.ready = false;
  state.canPinLanguage = false;
  state.canTranslate = false;
  const recovered = recover(state.activeFile, message);
  state.activeFile = null;
  refreshInputs();
  $("demo-start").disabled = false;
  $("local-model-file").disabled = false;
  $("demo-stop").hidden = true;
  setStatus(recovered ? `${message} Incomplete transcript available to download.` : message, kind);
}

function bootWorker(localModel = null) {
  if (state.worker) return;
  const usingLocalModel = localModel !== null;
  const modelId = state.modelId;
  const modelName = modelId === "tiny" ? "multilingual" : "English";
  $("demo-start").disabled = true;
  $("local-model-file").disabled = true;
  $("demo-stop").hidden = false;
  setStatus("Starting the transcription engine…");
  let worker;
  try {
    worker = new Worker("./fw-worker.js?v=@SITEV@", { type: "module" });
  } catch (error) {
    retireWorker(String(error.message ?? error), "err");
    return;
  }
  state.worker = worker;
  refreshInputs();
  worker.onmessage = (e) => {
    if (state.worker !== worker) return;
    const m = e.data;
    const pending = state.pendingDraft;
    if (pending && pending.id === m.id && (m.type === "result" || m.type === "error")) {
      state.pendingDraft = null;
      if (m.type === "error") pending.reject(new Error(m.message));
      else pending.resolve(m.result);
      return;
    }
    const run = state.activeFile;
    if (m.id > 0 && m.id !== run?.id) return;
    if (m.type === "partial-segments") {
      if (run && m.id === run.id) receiveWindow(run, m.segments);
      return;
    }
    if (m.type === "booted") {
      state.canReadFiles = m.canReadFiles === true;
      setStatus(usingLocalModel ? `Verifying and loading the local ${modelName} model…` : `Loading the ${modelName} model…`);
      try {
        worker.postMessage(usingLocalModel ? { type: "init-local", id: 0, modelId, file: localModel } : { type: "init", id: 0, modelId });
      } catch (error) {
        retireWorker(`Could not start model loading: ${error.message ?? error}. Choose the model again.`, "err");
      }
      localModel = null;
    } else if (m.type === "model-progress") {
      const pct = Math.floor((m.loaded / m.total) * 100);
      setStatus(m.phase === "download" ? `Downloading ${modelName} model: ${pct}% of 78 MB` :
        `Loading ${modelName} model: ${m.phase} (${pct}%)`);
    } else if (m.type === "ready") {
      state.ready = true;
      state.canPinLanguage = modelId === "tiny" && m.canPinLanguage === true;
      state.canTranslate = modelId === "tiny" && m.canTranslate === true;
      if (!state.canTranslate) $("speech-task").value = "transcribe";
      if (!state.canPinLanguage) $("spoken-language").value = "auto";
      refreshInputs();
      $("demo-stop").hidden = true;
      const source = usingLocalModel ? `Local ${modelName} model verified for this tab.` : "Ready.";
      setStatus(`${source} Record audio or choose a recording.`, "ok");
    } else if (m.type === "result" && run && m.id === run.id) {
      state.activeFile = null;
      showResult(run.name, m.result, m.wall_ms, run.modelId, run.requestedLanguage, run.task, [], run.writer?.editText);
      run.writer?.finish(savedMeta(run, "", m.wall_ms), state.result);
      const language = languageNote(m.result, run.modelId, run.requestedLanguage);
      const action = run.task === "translate" ? "Translated into English" : "Transcribed";
      setStatus(`${action} · ${run.name} (${m.result.audio_sec.toFixed(1)} s of audio) in ${(m.wall_ms / 1000).toFixed(1)} s${language}.`, "ok");
      refreshInputs();
      $("demo-stop").hidden = true;
    } else if (m.type === "error" && m.invalidVocabulary && run) {
      state.activeFile = null;
      recover(run, "The custom vocabulary was rejected.");
      refreshInputs();
      $("demo-stop").hidden = true;
      setStatus(m.message, "err");
    } else if (m.type === "error") {
      const detail = String(m.message).replace(/[.]+$/, "");
      const retry = usingLocalModel && m.id === 0 ? "Choose a local model file to retry." : "Load the model to retry.";
      retireWorker(`Error: ${detail}. ${retry}`, "err");
    }
  };
  worker.onerror = (event) => {
    if (state.worker === worker) retireWorker(`Worker error: ${event.message}. Load the model to retry.`, "err");
  };
  worker.onmessageerror = () => {
    if (state.worker === worker) retireWorker("Unreadable engine response. Load the model to retry.", "err");
  };
}

async function handleRecording() {
  const status = $("record-status");
  if (state.recorder) {
    if (state.recorder.running) {
      state.recorder.stop();
      status.textContent = "Finishing recording…";
    } else {
      closeDraft();
      $("draft-wrap").hidden = true;
      state.recorder.cancel();
      state.recorder = null;
      status.textContent = "Microphone request cancelled.";
    }
    refreshInputs();
    return;
  }
  if (!state.ready || !!state.activeFile) return;
  const capture = { ...runOptions(), name: "Microphone-" + new Date().toISOString().replace(/[:.]/g, "-") };
  const recorder = new MicrophoneRecorder({
    onProgress({ seconds, level }) {
      if (state.recorder !== recorder) return;
      $("record-duration").textContent = fmtTime(seconds);
      state.draft?.observe(level);
    },
    onComplete({ file, reason }) {
      if (state.recorder !== recorder) return;
      state.recorder = null;
      closeDraft();
      $("draft-label").textContent = "Recording draft";
      offerRecordingDownload($("save-recording"), file);
      const notice = reason === "interrupted" ? "Microphone interrupted. " :
        reason === "limit" ? "Recording limit reached. " : "";
      status.textContent = notice + "WAV recording available to save.";
      refreshInputs();
      if (state.ready) void transcribeFile(file, capture);
      else recover({ ...capture, name: file.name, segments: [] }, "The transcription engine stopped.");
    },
    onError(error) {
      if (state.recorder !== recorder) return;
      state.recorder = null;
      closeDraft();
      if (capture.microphoneDraft.length) {
        recover({ ...capture, segments: [] }, "Microphone capture failed before the recording could be finalized.");
      }
      if (!$("draft-segments").childElementCount) $("draft-wrap").hidden = true;
      status.textContent = error.message ?? String(error);
      refreshInputs();
    },
  });
  state.recorder = recorder;
  startDraft(recorder, capture);
  $("record-duration").textContent = "";
  status.textContent = "Waiting for microphone access…";
  refreshInputs();
  try {
    if (await recorder.start() && state.recorder === recorder) {
      status.textContent = "Recording locally.";
      refreshInputs();
    }
  } catch (error) {
    recorder.onError(error);
  }
}

async function transcribeFile(file, capture = null) {
  if (!file || !state.ready || !!state.activeFile || state.recorder) return;
  const worker = state.worker;
  const run = { ...(capture ?? runOptions()),
    id: state.nextRequestId++, name: file.name, segments: [] };
  state.activeFile = run;
  refreshInputs();
  $("demo-stop").hidden = false;
  setStatus(`${run.task === "translate" ? "Translating into English" : "Transcribing"} ${file.name}…`);
  try {
    const current = () => state.worker === worker && state.activeFile === run;
    const input = await readAudioInput(file, current, state.canReadFiles);
    if (!input || !current()) return;
    const { buf, ext } = input;
    worker.postMessage({ type: "transcribe", id: run.id, ...(input.file ? { file: input.file } : { audio: buf }),
      ext, reportWindows: true, task: run.task, language: run.requestedLanguage, vocabulary: run.vocabulary }, input.file ? [] : [buf]);
  } catch (error) {
    if (state.worker !== worker || state.activeFile !== run) return;
    recover(run, "Could not submit the recording.");
    state.activeFile = null;
    refreshInputs();
    $("demo-stop").hidden = true;
    setStatus(`Could not submit the recording: ${error.message ?? error}`, "err");
  }
}

function selectModel() {
  const modelId = $("demo-model").value === "tiny" ? "tiny" : "tiny-en";
  if (modelId !== state.modelId) {
    retireWorker("Load the selected model to record or choose audio.", "info");
    state.modelId = modelId;
  }
  refreshInputs();
  const model = MODELS[modelId];
  $("local-model-name").textContent = model.weights.name;
  $("local-model-download").href = model.downloadUrl;
  $("demo-start").textContent = modelId === "tiny" ? "Load multilingual model (78 MB)" : "Load English model (78 MB)";
}

function init() {
  editor = transcriptEditor(() => renderSegments(state.result), fmtTime);
  saved = savedTranscriptControls("lightweight", () => !state.activeFile && !state.recorder, row => {
    const result = row.result ?? { segments: row.segments, incomplete: row.context.reason };
    showResult(row.context.fileName, result, row.wallMs, row.context.modelId, row.context.requestedLanguage,
      row.context.task, row.context.textEdits, (index, previous, text) => editSavedText(row.id, index, previous, text));
  });
  selectModel();
  $("demo-model").addEventListener("change", selectModel);
  $("demo-start").addEventListener("click", () => bootWorker());
  $("local-model-file").addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    event.target.value = ""; // Allow selecting the same file again after Stop or an error.
    if (file) bootWorker(file);
  });
  $("demo-stop").addEventListener("click", () => {
    retireWorker("Stopped. Load the model to start again.", "warn");
  });

  $("record-audio").addEventListener("click", handleRecording);
  globalThis.addEventListener("pagehide", () => {
    closeDraft();
    state.recorder?.cancel();
    state.recorder = null;
    $("record-duration").textContent = "";
    refreshInputs();
  });
  if (!MicrophoneRecorder.supported()) {
    $("record-status").textContent = "Microphone capture is unavailable in this browser. Choose an audio file to transcribe.";
  }
  refreshInputs();

  $("demo-file").addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (file) $("draft-wrap").hidden = true;
    event.target.value = "";
    void transcribeFile(file);
  });

  for (const format of ["srt", "vtt"]) {
    $(`demo-export-${format}`).addEventListener("click", () => {
      download(`${exportStem()}.${format}`, captionFile(editor.rows(state.result.segments), format),
        format === "vtt" ? "text/vtt" : "application/x-subrip");
    });
  }
  $("demo-export-md").addEventListener("click", () => {
    download(`${exportStem()}.transcript.md`, markdownExport(), "text/markdown");
  });
  $("demo-export-html").addEventListener("click", () => {
    download(`${exportStem()}.transcript.html`, htmlExport(), "text/html");
  });
}

init();
