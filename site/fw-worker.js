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
let readLocalEnglishModel;
let tinyWeights;
let wasm = null;

// Feed the engine's host-fed clock before every re-entry so perf spans read
// real durations (std::time::Instant is a trap on wasm32).
function feedClock() {
  wasm.set_now_micros(Math.trunc(performance.now() * 1000));
}

function post(type, data) {
  self.postMessage({ type, ...data });
}

async function modelBytes() {
  const dir = await ensureModel("tiny-en", (progress) => post("model-progress", progress));
  const handle = await dir.getFileHandle(tinyWeights.name);
  return new Uint8Array(await (await handle.getFile()).arrayBuffer());
}

let windowRequest = null;
globalThis.__fwSegments = (json) => {
  if (windowRequest == null) return;
  try {
    const segments = JSON.parse(json);
    if (Array.isArray(segments) && segments.length) post("partial-segments", { id: windowRequest, segments });
  } catch {
    // A malformed preview does not invalidate the final decoder result.
  }
};

async function route(e) {
  const { type, id } = e.data;
  try {
    if (type === "init" || type === "init-local") {
      const bytes = type === "init-local" ? await readLocalEnglishModel(e.data.file) : await modelBytes();
      feedClock();
      const t0 = performance.now();
      const info = JSON.parse(wasm.load_model(bytes));
      post("ready", {
        id,
        info,
        load_ms: Math.round(performance.now() - t0),
        version: wasm.version(),
      });
    } else if (type === "transcribe") {
      feedClock();
      const t0 = performance.now();
      let result;
      windowRequest = e.data.reportWindows ? id : null;
      try {
        result = JSON.parse(wasm.transcribe_audio(new Uint8Array(e.data.audio), e.data.ext, true));
      } finally {
        windowRequest = null;
      }
      feedClock();
      post("result", { id, result, wall_ms: Math.round(performance.now() - t0) });
    } else {
      throw new Error(`unknown message type: ${type}`);
    }
  } catch (err) {
    post("error", { id, message: String(err?.message ?? err) });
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
    readLocalEnglishModel = loader.readLocalEnglishModel;
    tinyWeights = manifest.MODELS["tiny-en"].weights;
    await mod.default({ module_or_path: new URL("./pkg/fw_wasm_bg.wasm?v=@SITEV@", self.location.href) });
    wasm = mod;
    ready = true;
    post("booted", { version: wasm.version() });
    for (const e of pending.splice(0)) route(e);
  } catch (err) {
    post("error", { id: null, message: `engine failed to boot: ${String(err?.message ?? err)}` });
  }
})();
