// franken_whisper wasm engine worker (bd-m2jm, W3).
//
// Module workers silently DROP messages posted before `onmessage` exists, and
// any top-level `await import()` opens that window. So: install a buffering
// handler FIRST, then import, then drain.
const pending = [];
let ready = false;
self.onmessage = (e) => {
  if (!ready) pending.push(e);
  else route(e);
};

let ensureModel;
let readLocalTinyModel;
let decodeRecording;
let models;
let wasm = null;
let canPinLanguage = false;
let canTranslate = false;

// Feed the engine's host-fed clock before every re-entry so perf spans read
// real durations (std::time::Instant is a trap on wasm32).
function feedClock() {
  wasm.set_now_micros(Math.trunc(performance.now() * 1000));
}

function post(type, data) {
  self.postMessage({ type, ...data });
}

async function modelBytes(modelId, spec) {
  const dir = await ensureModel(modelId, (progress) => post("model-progress", progress));
  const handle = await dir.getFileHandle(spec.name);
  return new Uint8Array(await (await handle.getFile()).arrayBuffer());
}

let windowRequest = null;
globalThis.__fwSegments = (json) => {
  if (windowRequest == null) return;
  try {
    const segments = JSON.parse(json);
    if (!Array.isArray(segments) || !segments.length) return;
    // Staged ASR returns final cues on the source clock, but streams each
    // window on the trimmed PCM clock. Rebase only the streamed cues.
    const { id, offsetSec } = windowRequest;
    for (const segment of segments) {
      if (Number.isFinite(segment.start_sec)) segment.start_sec += offsetSec;
      if (Number.isFinite(segment.end_sec)) segment.end_sec += offsetSec;
    }
    post("partial-segments", { id, segments });
  } catch {
    // A malformed preview does not invalidate the final decoder result.
  }
};

async function route(e) {
  const { type, id } = e.data;
  try {
    if (type === "init" || type === "init-local") {
      const modelId = e.data.modelId ?? "tiny-en";
      if (modelId !== "tiny-en" && modelId !== "tiny") throw new Error("Choose an English or multilingual tiny model.");
      const spec = models[modelId].weights;
      const bytes = type === "init-local" ? await readLocalTinyModel(e.data.file, spec) : await modelBytes(modelId, spec);
      feedClock();
      const t0 = performance.now();
      const info = JSON.parse(wasm.load_model(bytes));
      canPinLanguage = modelId === "tiny" && typeof wasm.decode_audio === "function" &&
        typeof wasm.run_prepared_transcript === "function";
      canTranslate = modelId === "tiny" && typeof wasm.decode_audio === "function" &&
        typeof wasm.translate_prepared_to_english === "function";
      post("ready", {
        canPinLanguage,
        canTranslate,
        id,
        info,
        load_ms: Math.round(performance.now() - t0),
        version: wasm.version(),
      });
    } else if (type === "transcribe") {
      feedClock();
      const t0 = performance.now();
      let result;
      const language = e.data.language;
      const task = e.data.task ?? "transcribe";
      if (task !== "transcribe" && task !== "translate") throw new Error("Unknown speech task.");
      if (task === "translate" && !canTranslate) {
        throw new Error("English translation requires the multilingual model and a translation-capable engine.");
      }
      try {
        if (task === "translate" || (language && language !== "auto")) {
          if (task === "transcribe" && !canPinLanguage) throw new Error("This model and engine support automatic language detection only.");
          const meta = JSON.parse(decodeRecording(e.data, wasm.decode_audio, wasm.decode_audio_file, false));
          windowRequest = e.data.reportWindows ? { id, offsetSec: meta.skipped_leading_sec ?? 0 } : null;
          feedClock();
          result = JSON.parse(task === "translate"
            ? wasm.translate_prepared_to_english(language, e.data.vocabulary)
            : wasm.run_prepared_transcript(undefined, language, e.data.vocabulary));
        } else {
          windowRequest = e.data.reportWindows ? { id, offsetSec: 0 } : null;
          result = JSON.parse(decodeRecording(e.data, wasm.transcribe_audio, wasm.transcribe_audio_file, true, e.data.vocabulary));
        }
      } finally {
        windowRequest = null;
      }
      feedClock();
      post("result", { id, result, wall_ms: Math.round(performance.now() - t0) });
    } else {
      throw new Error(`unknown message type: ${type}`);
    }
  } catch (err) {
    post("error", { id, message: String(err?.message ?? err), invalidVocabulary: err?.name === "InvalidCustomVocabulary" });
  }
}

// Import AFTER the buffering handler is installed.
(async () => {
  try {
    const [mod, loader, manifest] = await Promise.all([
      import("./pkg/fw_wasm.js?v=@SITEV@"),
      import("./loader.js?v=@SITEV@"),
      import("./model-manifest.js?v=@SITEV@"),
    ]);
    ensureModel = loader.ensureModel;
    readLocalTinyModel = loader.readLocalTinyModel;
    decodeRecording = loader.decodeRecording;
    models = manifest.MODELS;
    await mod.default({ module_or_path: new URL("./pkg/fw_wasm_bg.wasm?v=@SITEV@", self.location.href) });
    wasm = mod;
    ready = true;
    post("booted", { version: wasm.version(), canReadFiles: typeof FileReaderSync === "function" &&
      typeof wasm.decode_audio_file === "function" && typeof wasm.transcribe_audio_file === "function" });
    for (const e of pending.splice(0)) route(e);
  } catch (err) {
    post("error", { id: null, message: `engine failed to boot: ${String(err?.message ?? err)}` });
  }
})();
