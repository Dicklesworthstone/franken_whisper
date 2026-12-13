// franken_whisper engine worker: the whole pipeline lives here — verified
// model downloads (loader.js → OPFS), the wasm engine (whisper large-v3-turbo
// + Sortformer diarization, one code path with the native CLI), and the
// fused transcribe+diarize call.
//
// Module workers silently DROP messages posted before `onmessage` exists, and
// any top-level `await import()` opens that window. So: install a buffering
// handler FIRST, then import, then drain.
const pending = [];
let ready = false;

// A wasm trap surfaces as an opaque `RuntimeError: unreachable`. The engine's
// panic hook banks the real message in `globalThis.__fwLastPanic` first; an
// allocation failure aborts without any message, which on this engine means
// the 4 GB wasm ceiling — say so instead of shrugging.
function describeError(err) {
  const raw = String(err?.message ?? err);
  if (!/unreachable/i.test(raw)) return raw;
  const panic = globalThis.__fwLastPanic;
  delete globalThis.__fwLastPanic;
  if (panic) return `engine panic: ${panic}`;
  return (
    "the engine ran out of memory (wasm's 4 GB ceiling) or hit an internal trap. " +
    "Try a shorter recording; details, if any, are in the browser console."
  );
}

self.onmessage = (e) => {
  if (!ready) pending.push(e);
  else enqueue(e);
};

let commandQueue = Promise.resolve();
let activeOperationId = null;

function post(type, data) {
  const scope = activeOperationId == null ? {} : { operationId: activeOperationId };
  self.postMessage({ type, ...(data ?? {}), ...scope });
}

function enqueue(e) {
  // Loading crosses async OPFS/download boundaries. Serialize it with cache
  // operations and transcription so a later command cannot change models or
  // attach its ID to callbacks from an earlier command.
  commandQueue = commandQueue.then(async () => {
    const message = e.data ?? {};
    activeOperationId = message.type === "transcribe" ? message.operationId : null;
    try {
      await route(e);
    } catch (err) {
      post("error", { message: describeError(err), command: message.type,
        invalidAudio: err?.name === "InvalidAudioInput",
        invalidVocabulary: err?.name === "InvalidCustomVocabulary" });
    } finally {
      activeOperationId = null;
    }
  });
}

let wasm = null;
let loaderMod = null;
let manifest = null;
let readWhisperTensor = null;
let whisperReady = false;
let sortformerReady = false;

// Feed the engine's host-fed clock before every re-entry (std::time::Instant
// is a trap on wasm32; plat.rs reads this).
function feedClock() {
  wasm.set_now_micros(Math.trunc(performance.now() * 1000));
}

// The engine's streamed ggml loader pulls tensor payloads through this hook:
// a synchronous positioned read against the selected file or verified cache.
globalThis.__fwModelReadAt = (offset, len) => {
  if (!readWhisperTensor) throw new Error("Whisper model reader is closed");
  return readWhisperTensor(offset, len);
};

// Engine stage callbacks (named stages, e.g. "whisper:weights",
// "sortformer:diarize") — relayed so the page can narrate long operations.
globalThis.__fwStage = (name) => post("stage", { stage: name });

// Live transcript: each finished 30-second window's segments stream to the
// page as they land, so words appear while the run is still going.
globalThis.__fwSegments = (json) => {
  try {
    post("partial-segments", { segments: JSON.parse(json) });
  } catch {
    /* a malformed partial is display-only; the final result is authoritative */
  }
};

// Engine perf spans double as the progress heartbeat: "encoder_window" fires
// once per 30-second window (the page counts them against the window total),
// "sortformer_tick" is the diarizer's throttled liveness signal. Forward the
// two the page uses, rate-limited so a fast run cannot flood the channel.
let lastTickForward = 0;
globalThis.__fwSpan = (name, ms) => {
  if (name === "encoder_window") {
    post("span", { span: name, ms });
  } else if (name === "sortformer_tick") {
    const now = performance.now();
    if (now - lastTickForward > 250) {
      lastTickForward = now;
      post("span", { span: name, ms });
    }
  }
};

function modelProgress(model) {
  return (progress) => post("model-progress", { model, ...progress });
}

async function loadWhisper({ localFiles, directFiles }) {
  if (whisperReady) return;
  const spec = manifest.MODELS.whisper.weights;
  const progress = modelProgress("whisper");
  let handle;
  let info;
  try {
    if (directFiles) {
      readWhisperTensor = await loaderMod.openLocalWhisper(directFiles, progress);
    } else {
      const dir = await loaderMod.ensureModel("whisper", progress, localFiles);
      handle = await (await dir.getFileHandle(spec.name)).createSyncAccessHandle();
      readWhisperTensor = (offset, len) => {
        const bytes = new Uint8Array(len);
        const got = handle.read(bytes, { at: offset });
        if (got !== len) throw new Error(`OPFS read at ${offset}: wanted ${len}, got ${got}`);
        return bytes;
      };
    }
    readWhisperTensor = loaderMod.bufferedModelReader(readWhisperTensor, spec.bytes);
    feedClock();
    info = JSON.parse(wasm.load_whisper_streamed(spec.bytes));
  } finally {
    readWhisperTensor = null;
    handle?.close();
  }
  whisperReady = true;
  post("whisper-ready", { info });
}

let denoiserReady = false;
async function assetReader(modelId, { directFiles, localFiles }) {
  const progress = modelProgress(modelId);
  if (directFiles) return (spec) => loaderMod.readLocalAsset(spec, directFiles, progress);
  const dir = await loaderMod.ensureModel(modelId, progress, localFiles);
  return async (spec) => {
    const file = await (await dir.getFileHandle(spec.name)).getFile();
    return new Uint8Array(await file.arrayBuffer());
  };
}

async function loadDenoiser(source) {
  if (denoiserReady) return;
  const read = await assetReader("denoiser", source);
  const bytes = await read(manifest.MODELS.denoiser.weights);
  feedClock();
  wasm.load_denoiser(bytes);
  denoiserReady = true;
  post("denoiser-ready");
}

async function loadSortformer(source) {
  if (sortformerReady) return;
  let result;
  if (typeof FileReaderSync === "function" && typeof wasm.load_sortformer_streamed === "function") {
    feedClock();
    result = await loaderMod.loadStreamedSortformer(wasm, source, modelProgress("sortformer"));
  } else {
    const read = await assetReader("sortformer", source);
    const model = manifest.MODELS.sortformer;
    const weights = await read(model.weights);
    const receipt = await read(model.sidecars[0]);
    feedClock();
    result = wasm.load_sortformer(receipt, weights);
  }
  const info = JSON.parse(result);
  sortformerReady = true;
  post("sortformer-ready", { info });
}

async function route(e) {
  const m = e.data;
  switch (m.type) {
    case "load-models": {
      // The pool arms FIRST: the engine's model load touches rayon's global
      // pool, which can only initialize once — arming later fails with
      // "already initialized". Model loading itself never runs on the pool
      // (tensor reads go through this worker's thread-confined OPFS handle;
      // the engine keeps its load on the calling thread on wasm), so the
      // parked workers only ever serve compute.
      await armThreadPool();
      await loadWhisper(m);
      if (m.diarize !== false) await loadSortformer(m);
      if (m.denoise !== false) await loadDenoiser(m);
      post("ready", { version: wasm.version(), lane, threads, sortformerReady, denoiserReady });
      break;
    }
    case "transcribe": {
      if (!Number.isSafeInteger(m.operationId) || m.operationId <= 0) {
        throw new Error("transcription requires a positive operationId");
      }
      const diarize = m.diarize !== false;
      if (!whisperReady || (diarize && !sortformerReady) || (m.denoise !== false && !denoiserReady)) {
        throw new Error("The models selected for this recording are not loaded.");
      }
      feedClock();
      const t0 = performance.now();
      // Two stages so the page can build its progress model (window total,
      // remaining-time estimate) from the decoded duration before the long
      // stage starts.
      let decoded;
      try {
        decoded = loaderMod.decodeRecording(m, wasm.decode_audio, wasm.decode_audio_file, m.denoise !== false);
      } catch (error) {
        // The Rust audio reader returns format/data failures as JsValue strings.
        // A WASM trap still goes through worker recovery.
        if (typeof error !== "string") throw error;
        const invalid = new Error(error);
        invalid.name = "InvalidAudioInput";
        throw invalid;
      }
      const meta = JSON.parse(decoded);
      post("audio-meta", {
        audio_sec: meta.audio_sec,
        skipped_leading_sec: meta.skipped_leading_sec ?? 0,
        denoised: meta.denoised === true,
      });
      feedClock();
      const prompt = m.prompt ?? undefined;
      const language = m.language ?? undefined;
      const result = JSON.parse(diarize
        ? wasm.run_prepared(prompt, language, true, m.vocabulary)
        : wasm.run_prepared_transcript(prompt, language, m.vocabulary));
      feedClock();
      post("result", { result, wall_ms: Math.round(performance.now() - t0) });
      break;
    }
    case "clear-cache": {
      await loaderMod.clearModels();
      whisperReady = false;
      sortformerReady = false;
      denoiserReady = false;
      post("cache-cleared", {});
      break;
    }
    default:
      throw new Error(`unknown message type: ${m.type}`);
  }
}

// ---- lane selection --------------------------------------------------------
//
// `pkg-threaded` is linked `--shared-memory --import-memory` with atomics and
// carries wasm-bindgen-rayon's worker pool. Sharedness is a LINK-TIME
// property, so this is a choice of module, not a flag. The choice is an
// ALLOW-LIST, not feature detection: SharedArrayBuffer also exists on
// iOS/WebKit under COOP/COEP, but growing a shared memory toward 2 GB kills
// the tab there, and this engine holds 2.4 GB of weights. Blink only, and
// only when actually cross-origin isolated.
function blinkAllowsThreads() {
  if (typeof SharedArrayBuffer !== "function") return false;
  if (self.crossOriginIsolated !== true) return false;
  const ua = self.navigator?.userAgent ?? "";
  // Every iOS browser is WebKit under the skin, whatever the brand in the UA.
  if (/iPhone|iPad|iPod|CriOS|FxiOS|EdgiOS/.test(ua)) return false;
  return /Chrom(e|ium)\/\d/.test(ua);
}

// The rayon workers spawn from a blob URL of wasm-bindgen-rayon's helper
// script. A `worker-src` CSP without `blob:` kills that — and it would kill
// it AFTER the 2 GB models are staged, when falling back is ruinous. Prove
// the blob-module-worker path with a byte-sized canary at boot, before a
// single weight byte is downloaded.
async function blobModuleWorkerWorks() {
  let url;
  try {
    url = URL.createObjectURL(new Blob(["self.postMessage('ok');"], { type: "text/javascript" }));
    const w = new Worker(url, { type: "module" });
    try {
      await new Promise((resolve, reject) => {
        const t = setTimeout(() => reject(new Error("canary timeout")), 3000);
        w.onmessage = () => {
          clearTimeout(t);
          resolve();
        };
        w.onerror = (e) => {
          clearTimeout(t);
          reject(e);
        };
      });
      return true;
    } finally {
      w.terminate();
    }
  } catch {
    return false;
  } finally {
    if (url) URL.revokeObjectURL(url);
  }
}

let lane = "serial";
let threads = 1;

function targetThreads() {
  return Math.max(1, Math.min((self.navigator?.hardwareConcurrency ?? 4) - 1, 8));
}

// Called from route("load-models") AFTER both models hydrate: a rayon worker
// parked in `Atomics.wait` blocks a shared-memory `grow`, and everything up
// to that point is nothing but grows. Arming after hydration costs nothing.
async function armThreadPool() {
  if (lane !== "threaded" || threads > 1) return;
  post("stage", { stage: "threads:arming" });
  await wasm.initThreadPool(targetThreads());
  threads = wasm.thread_count();
  post("stage", { stage: `threads:armed (${threads})` });
}

// Import AFTER the buffering handler is installed.
(async () => {
  try {
    const wantThreads = blinkAllowsThreads() && (await blobModuleWorkerWorks());
    const pkgDir = wantThreads ? "./pkg-threaded" : "./pkg";
    const [engine, loader, mf] = await Promise.all([
      import(`${pkgDir}/fw_wasm.js?v=@SITEV@`),
      import("./loader.js?v=@SITEV@"),
      import("./model-manifest.js?v=@SITEV@"),
    ]);
    // wasm-bindgen 0.2.105+ accepts one options object. Passing no argument
    // still works today, but emits a deprecation warning and leaves the wasm
    // URL outside this deploy's cache-busting contract.
    const wasmUrl = new URL(`${pkgDir}/fw_wasm_bg.wasm?v=@SITEV@`, self.location.href);
    await engine.default({ module_or_path: wasmUrl });
    // The build flags are a claim; the instantiated memory is the receipt. A
    // "threaded" module whose memory is a plain ArrayBuffer would run, run
    // single-threaded, and never say so.
    if (wantThreads) {
      if (!(engine.wasm_memory().buffer instanceof SharedArrayBuffer)) {
        throw new Error("pkg-threaded instantiated with a non-shared memory");
      }
      lane = "threaded";
    }
    wasm = engine;
    loaderMod = loader;
    manifest = mf;
    ready = true;
    post("booted", { version: wasm.version(), lane,
      canReadFiles: typeof FileReaderSync === "function" && typeof wasm.decode_audio_file === "function" });
    for (const queued of pending.splice(0)) {
      enqueue(queued);
    }
  } catch (err) {
    post("error", { message: `engine failed to boot: ${String(err?.message ?? err)}` });
  }
})();
