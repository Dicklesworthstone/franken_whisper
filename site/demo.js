// franken_whisper in-browser demo: pick an mp3/m4a/wav, transcribe with the
// wasm engine (tiny.en, serial build), export .md or styled .html.
import { MicrophoneDraft } from "./live-draft.js?v=@SITEV@";
import { readAudioInput } from "./audio-input.js?v=@SITEV@";
import { captionFile } from "./captions.js?v=@SITEV@";
import { MicrophoneRecorder, offerRecordingDownload } from "./microphone.js?v=@SITEV@";

const $ = (id) => document.getElementById(id);

const state = {
  worker: null,
  ready: false,
  busy: false,
  recorder: null,
  draft: null,
  pendingDraft: null,
  nextDraftId: 2,
  fileName: null,
  pendingName: null,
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
  appendSegments(box, result.segments);
  if (!result.segments.length) {
    box.textContent = "(no speech detected)";
  }
}

// ---- exports -------------------------------------------------------------

function markdownExport() {
  const { result, fileName, wallMs } = state;
  const lines = [
    `# Transcript — ${fileName}`,
    "",
    `- Engine: franken_whisper wasm (tiny.en, serial build)`,
    `- Audio: ${result.audio_sec.toFixed(1)} s · transcribed in ${(wallMs / 1000).toFixed(1)} s in this browser`,
    result.dropped_windows > 0
      ? `- **Warning: ${result.dropped_windows} window(s) dropped without output**`
      : null,
    "",
  ].filter((l) => l !== null);
  for (const seg of result.segments) {
    lines.push(`**[${fmtTime(seg.start_sec)} → ${fmtTime(seg.end_sec)}]** ${seg.text.trim()}`);
    lines.push("");
  }
  return lines.join("\n");
}

function esc(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function htmlExport() {
  const { result, fileName, wallMs } = state;
  const rows = result.segments
    .map(
      (seg) =>
        `      <div class="seg"><span class="t">[${fmtTime(seg.start_sec)} → ${fmtTime(seg.end_sec)}]</span> ${esc(seg.text.trim())}</div>`,
    )
    .join("\n");
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Transcript — ${esc(fileName)}</title>
<style>
  body{margin:0;background:#04100a;color:#d1fae5;font:16px/1.7 ui-sans-serif,system-ui,sans-serif;padding:3rem 1.5rem}
  main{max-width:46rem;margin:0 auto}
  h1{font-size:1.3rem;color:#a7f3d0}
  .meta{color:#64748b;font-size:.85rem;margin-bottom:2rem}
  .seg{margin:.6rem 0}
  .t{color:#10b981;font-family:ui-monospace,monospace;font-size:.8rem;margin-right:.5rem}
</style></head><body><main>
  <h1>Transcript — ${esc(fileName)}</h1>
  <div class="meta">franken_whisper wasm (tiny.en) · ${result.audio_sec.toFixed(1)} s of audio · transcribed in ${(wallMs / 1000).toFixed(1)} s in the browser</div>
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
  $("live-captions").disabled = state.busy || !!state.recorder;
  $("demo-file").disabled = !state.ready || state.busy || !!state.recorder;
  const recorder = state.recorder;
  const button = $("record-audio");
  button.disabled = recorder ? recorder.stopping : !state.ready || state.busy || !MicrophoneRecorder.supported();
  button.textContent = recorder ? (recorder.running ? "Finish recording" : "Cancel microphone request") : "Record audio";
}

function closeDraft() {
  state.draft?.close();
  state.draft = null;
  // The synchronous WASM call can still reply. Its ID belongs only to the
  // retired draft, even if a final file decode has since been queued.
  state.pendingDraft?.resolve(null);
  state.pendingDraft = null;
}

function startDraft(recorder) {
  $("draft-segments").textContent = "";
  $("draft-label").textContent = "Live draft";
  $("draft-wrap").hidden = !$("live-captions").checked;
  if ($("draft-wrap").hidden) return;
  const worker = state.worker;
  state.draft = new MicrophoneDraft(recorder, (audio) => new Promise((resolve, reject) => {
    const id = state.nextDraftId++;
    state.pendingDraft = { id, resolve, reject };
    try {
      worker.postMessage({ type: "transcribe", id, audio, ext: "wav" }, [audio]);
    } catch (error) {
      state.pendingDraft = null;
      reject(error);
    }
  }), (segments) => appendSegments($("draft-segments"), segments), () => {
    $("draft-label").textContent = "Live draft interrupted. Recording continues.";
  });
}

function retireWorker(message, kind) {
  closeDraft();
  const worker = state.worker;
  state.worker = null;
  worker?.terminate();
  state.ready = false;
  state.busy = false;
  refreshInputs();
  $("demo-start").disabled = false;
  $("demo-stop").hidden = true;
  setStatus(message, kind);
}

function bootWorker() {
  $("demo-start").disabled = true;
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
  worker.onmessage = (e) => {
    if (state.worker !== worker) return;
    const m = e.data;
    if (m.id >= 2 && (m.type === "result" || m.type === "error")) {
      const pending = state.pendingDraft;
      if (pending?.id !== m.id) return;
      state.pendingDraft = null;
      if (m.type === "error") pending.reject(new Error(m.message));
      else pending.resolve(m.result);
      return;
    }
    if (m.type === "booted") {
      setStatus("Loading the English model…");
      worker.postMessage({ type: "init", id: 0 });
    } else if (m.type === "model-progress") {
      const pct = Math.floor((m.loaded / m.total) * 100);
      setStatus(m.phase === "download" ? `Downloading tiny.en: ${pct}% of 78 MB` :
        `Loading tiny.en: ${m.phase} (${pct}%)`);
    } else if (m.type === "ready") {
      state.ready = true;
      refreshInputs();
      $("demo-stop").hidden = true;
      setStatus("Ready. Record audio or choose an English recording.", "ok");
    } else if (m.type === "result" && state.busy) {
      state.busy = false;
      state.fileName = state.pendingName;
      state.result = m.result;
      state.wallMs = m.wall_ms;
      setStatus(`Transcribed ${state.fileName} (${m.result.audio_sec.toFixed(1)} s of audio) in ${(m.wall_ms / 1000).toFixed(1)} s.`, "ok");
      $("draft-wrap").hidden = true;
      $("completed-label").textContent = `Completed transcript · ${state.fileName}`;
      $("completed-label").hidden = false;
      renderSegments(m.result);
      $("demo-export-md").disabled = false;
      $("demo-export-html").disabled = false;
      $("demo-export-srt").disabled = false;
      $("demo-export-vtt").disabled = false;
      refreshInputs();
      $("demo-stop").hidden = true;
    } else if (m.type === "error") {
      retireWorker(`Error: ${m.message}. Load the model to retry.`, "err");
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
  if (!state.ready || state.busy) return;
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
      void transcribeFile(file);
    },
    onError(error) {
      if (state.recorder !== recorder) return;
      state.recorder = null;
      closeDraft();
      if (!$("draft-segments").childElementCount) $("draft-wrap").hidden = true;
      status.textContent = error.message ?? String(error);
      refreshInputs();
    },
  });
  state.recorder = recorder;
  startDraft(recorder);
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

async function transcribeFile(file) {
  if (!file || !state.ready || state.busy || state.recorder) return;
  const worker = state.worker;
  state.busy = true;
  state.pendingName = file.name;
  refreshInputs();
  $("demo-stop").hidden = false;
  setStatus(`Transcribing ${file.name}…`);
  try {
    const input = await readAudioInput(file, () => state.worker === worker);
    if (!input || state.worker !== worker) return;
    const { buf, ext } = input;
    worker.postMessage({ type: "transcribe", id: 1, audio: buf, ext }, [buf]);
  } catch (error) {
    if (state.worker !== worker) return;
    state.busy = false;
    refreshInputs();
    $("demo-stop").hidden = true;
    setStatus(`Could not submit the recording: ${error.message ?? error}`, "err");
  }
}

function init() {
  $("demo-start").addEventListener("click", bootWorker);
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
      download(`${state.fileName}.${format}`, captionFile(state.result.segments, format),
        format === "vtt" ? "text/vtt" : "application/x-subrip");
    });
  }
  $("demo-export-md").addEventListener("click", () => {
    download(`${state.fileName}.transcript.md`, markdownExport(), "text/markdown");
  });
  $("demo-export-html").addEventListener("click", () => {
    download(`${state.fileName}.transcript.html`, htmlExport(), "text/html");
  });
}

init();
