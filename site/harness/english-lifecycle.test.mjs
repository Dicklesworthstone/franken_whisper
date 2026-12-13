// Exercise the shipped English page and worker without downloading a model.
// Run with node --experimental-vm-modules --test site/harness/english-lifecycle.test.mjs
import assert from "node:assert/strict";
import { resolveObjectURL } from "node:buffer";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import { setImmediate as nextTurn } from "node:timers/promises";
import vm from "node:vm";

const pageURL = new URL("../demo.js", import.meta.url);
const pageHTML = readFileSync(new URL("../demo.html", import.meta.url), "utf8");
const windowOne = { start_sec: 7.125, end_sec: 9.5, text: "First window." };
const windowTwo = { start_sec: 32, end_sec: 33.25, text: "Second window." };

async function application(microphoneClass = null) {
  const downloads = [];
  const elements = new Map();
  const workers = [];

  class Element {
    constructor(tag, attrs = "") {
      this.tag = tag;
      this.hidden = /\bhidden\b/.test(attrs);
      this.disabled = /\bdisabled\b/.test(attrs);
      this.children = [];
      this.handlers = new Map();
      this.ownText = "";
    }
    get textContent() { return this.ownText + this.children.map((node) => node.textContent).join(""); }
    set textContent(text) { this.ownText = String(text); this.children = []; }
    get childElementCount() { return this.children.length; }
    append(...nodes) { this.children.push(...nodes); }
    appendChild(node) { this.append(node); return node; }
    addEventListener(type, handler) { this.handlers.set(type, handler); }
    emit(type) { return this.handlers.get(type)?.({ target: this }); }
    click() {
      assert.ok(!this.disabled, "the control must be enabled");
      if (this.tag === "a") {
        const blob = resolveObjectURL(this.href);
        assert.ok(blob instanceof Blob, "the export handler must create a real Blob");
        downloads.push({ name: this.download, blob });
      }
      this.emit("click");
    }
  }

  for (const [, tag, attrs, id] of pageHTML.matchAll(/<([a-z][\w-]*)\b([^>]*\bid="([^"]+)"[^>]*)>/gi)) {
    elements.set(id, new Element(tag, attrs));
  }
  function element(id) {
    assert.ok(elements.has(id), `missing #${id} in shipped page`);
    return elements.get(id);
  }

  class Worker {
    constructor() { this.messages = []; workers.push(this); }
    postMessage(message, transfer = []) {
      assert.ok(!this.terminated, "cannot send to retired worker");
      this.messages.push(structuredClone(message, { transfer }));
    }
    terminate() { this.terminated = true; }
    // A message may already be queued before terminate().
    emit(data) { this.onmessage?.({ data }); }
  }

  const context = vm.createContext({
    document: { getElementById: element, createElement: (tag) => new Element(tag) },
    Worker, URL, Blob, File, performance, console,
    addEventListener() {},
    setTimeout: (handler, ms) => setTimeout(handler, ms).unref(),
    clearTimeout,
  });
  const modules = new Map();
  function load(url) {
    url.search = "";
    if (microphoneClass && url.pathname.endsWith("/microphone.js") && !modules.has(url.href)) {
      modules.set(url.href, new vm.SyntheticModule(["MicrophoneRecorder", "offerRecordingDownload"], function () {
        this.setExport("MicrophoneRecorder", microphoneClass);
        this.setExport("offerRecordingDownload", () => {});
      }, { context, identifier: url.href }));
    }
    if (!modules.has(url.href)) {
      modules.set(url.href, new vm.SourceTextModule(readFileSync(url, "utf8"), {
        context, identifier: url.href, initializeImportMeta(meta) { meta.url = url.href; },
      }));
    }
    return modules.get(url.href);
  }
  const page = load(new URL(pageURL));
  await page.link((specifier, parent) => load(new URL(specifier, parent.identifier)));
  await page.evaluate();

  return {
    element,
    boot(canPinLanguage = false, canTranslate = false) {
      element("demo-start").click();
      const worker = workers.at(-1);
      worker.emit({ type: "booted", version: "fixture" });
      const init = worker.messages.at(-1);
      assert.equal(init.type, "init");
      worker.emit({ type: "ready", id: init.id, canPinLanguage, canTranslate, version: "fixture" });
      return worker;
    },
    selectModel(file) {
      const input = element("local-model-file");
      assert.ok(!input.disabled);
      input.files = [file];
      input.emit("change");
      return workers.at(-1);
    },
    async choose(name, worker) {
      const input = element("demo-file");
      assert.ok(!input.disabled);
      input.files = [new File(["test audio"], name, { type: "audio/wav" })];
      const before = worker.messages.length;
      input.emit("change");
      await nextTurn();
      const request = worker.messages.slice(before).find((message) => message.type === "transcribe");
      assert.ok(request, "choosing a file must dispatch transcription");
      assert.equal(request.reportWindows, true);
      assert.ok(Number.isSafeInteger(request.id));
      return request.id;
    },
    async download(format) {
      const before = downloads.length;
      element(`demo-export-${format}`).click();
      assert.equal(downloads.length, before + 1);
      const { name, blob } = downloads.at(-1);
      return { name, text: await blob.text() };
    },
  };
}

function partial(worker, id, ...segments) {
  worker.emit({ type: "partial-segments", id, segments });
}

function complete(worker, id, text) {
  worker.emit({ type: "result", id, wall_ms: 700, result: {
    audio_sec: 60, dropped_windows: 0,
    segments: [{ start_sec: 21, end_sec: 23, text }],
  } });
}

test("lightweight results expose omitted source intervals in review and human exports", async () => {
  const ui = await application();
  const worker = ui.boot();
  const id = await ui.choose("source.wav", worker);
  worker.emit({ type: "result", id, wall_ms: 100, result: {
    audio_sec: 70, dropped_windows: 1, segments: [],
    dropped_window_details: [{ start_sec: 60.125, end_sec: 62.5 }],
  } });
  const range = /00:01:00\.125–00:01:02\.500/;
  assert.match(ui.element("completed-label").textContent, range);
  assert.doesNotMatch(ui.element("demo-output").textContent, /no speech/i);
  for (const format of ["md", "html"]) assert.match((await ui.download(format)).text, range);
  assert.equal((await ui.download("srt")).text, "");
});

test("lightweight corrections stay with their recording and exports", async () => {
  const ui = await application();
  const worker = ui.boot();
  const first = await ui.choose("talk.wav", worker);
  complete(worker, first, "uncorrected");
  const editor = ui.element("transcript-editor");
  editor.open = true;
  editor.emit("toggle");
  ui.element("edit-words").value = "Bernoulli";
  ui.element("edit-apply").click();
  assert.match(ui.element("demo-output").textContent, /Bernoulli/);
  for (const format of ["md", "html", "srt", "vtt"]) {
    const { text } = await ui.download(format);
    assert.match(text, /Bernoulli/);
    assert.doesNotMatch(text, /uncorrected/);
  }
  const second = await ui.choose("talk.wav", worker);
  complete(worker, second, "Different recording.");
  editor.open = true;
  editor.emit("toggle");
  assert.equal(ui.element("edit-words").value, "Different recording.");
  assert.equal(ui.element("edit-undo").disabled, true);
  assert.doesNotMatch((await ui.download("vtt")).text, /Bernoulli/);
});

test("an invalid vocabulary can be corrected without losing the loaded English model", async () => {
  const ui = await application();
  const worker = ui.boot();
  ui.element("custom-vocabulary").value = "two\tterms";
  const id = await ui.choose("retry.wav", worker);
  assert.equal(worker.messages.at(-1).vocabulary, "two\tterms");
  worker.emit({ type: "error", id, invalidVocabulary: true, message: "Invalid phrase" });
  assert.ok(!worker.terminated);
  assert.equal(ui.element("custom-vocabulary").disabled, false);
  ui.element("custom-vocabulary").value = "MTR-4482";
  const retry = await ui.choose("retry.wav", worker);
  assert.equal(worker.messages.at(-1).vocabulary, "MTR-4482");
  complete(worker, retry, "Done.");
  assert.match(ui.element("demo-output").textContent, /Done/);
});

test("lightweight multilingual selection retains each result's actual model and language", async () => {
  const ui = await application();
  const english = ui.boot();
  const englishRun = await ui.choose("english.wav", english);
  const choice = ui.element("demo-model");
  assert.equal(choice.disabled, true);
  complete(english, englishRun, "An earlier transcript.");
  assert.equal(choice.disabled, false);
  choice.value = "tiny";
  choice.emit("change");
  assert.ok(english.terminated);
  assert.equal(ui.element("demo-file").disabled, true);
  assert.match(ui.element("local-model-download").href, /whisper-tiny-f16-v1\/ggml-tiny\.bin$/);
  assert.match((await ui.download("md")).text, /Whisper tiny\.en/);
  const multi = ui.boot();
  assert.equal(multi.messages[0].modelId, "tiny");
  const id = await ui.choose("entrevista.wav", multi);
  multi.emit({ type: "result", id, wall_ms: 10, result: {
    language: "es", audio_sec: 2, dropped_windows: 0,
    segments: [{ start_sec: 0, end_sec: 2, text: "Buenos días." }],
  } });
  assert.match(ui.element("demo-status").textContent, /Detected language: es/);
  choice.value = "tiny-en";
  choice.emit("change");
  complete(multi, id, "Late result");
  for (const format of ["md", "html"]) {
    const { text } = await ui.download(format);
    assert.match(text, /Whisper tiny \(multilingual transcription\)/);
    assert.match(text, /Detected language: es/);
    assert.match(text, /Buenos días/);
    assert.doesNotMatch(text, /Late result/);
  }
});

test("a microphone keeps its spoken language and translation task through drafts, final decode and export", async () => {
  let recorder;
  class Recorder {
    static supported() { return true; }
    constructor(events) { Object.assign(this, events); recorder = this; }
    async start() { this.running = true; this.frames = 0; this.sampleRate = 16000; return true; }
    wavBetween() { return new Blob(["captured audio"]); }
    stop() { this.running = false; this.onComplete({ file: new File(["final audio"], "mic.wav") }); }
  }
  const ui = await application(Recorder);
  const model = ui.element("demo-model"), language = ui.element("spoken-language");
  model.value = "tiny";
  model.emit("change");
  const worker = ui.boot(true, true);
  const task = ui.element("speech-task");
  assert.equal(ui.element("speech-task-field").hidden, false);
  task.value = "translate";
  assert.equal(language.disabled, false);
  language.value = "es";
  ui.element("live-captions").checked = true;
  ui.element("record-audio").click();
  await nextTurn();
  assert.equal(language.disabled, true);
  assert.equal(task.disabled, true);
  task.value = "transcribe";
  language.value = "de"; // An external DOM change cannot change an active capture.
  for (let index = 1; index <= 2; index++) {
    recorder.frames = 8 * 16000 * index;
    recorder.onProgress({ seconds: 8 * index, level: 0.2 });
    await nextTurn();
    const draft = worker.messages.at(-1);
    assert.equal(draft.language, "es");
    assert.equal(draft.task, "translate");
    assert.ok(!draft.reportWindows);
    worker.emit({ type: "result", id: draft.id, result: {
      segments: [{ start_sec: 1, end_sec: 2, text: "Borrador." }],
    } });
    await nextTurn();
  }
  ui.element("record-audio").click();
  await nextTurn();
  const final = worker.messages.at(-1);
  assert.equal(final.language, "es");
  assert.equal(final.task, "translate");
  assert.equal(final.reportWindows, true);
  complete(worker, final.id, "Final.");
  assert.match((await ui.download("md")).text, /Pinned language: es/);
  assert.match((await ui.download("md")).text, /English translation/);
  assert.equal((await ui.download("vtt")).name, "mic.wav.en.vtt");

  task.value = "translate";
  const file = await ui.choose("next.wav", worker);
  assert.equal(worker.messages.at(-1).task, "translate");
  task.value = "transcribe";
  assert.equal(worker.messages.at(-1).language, "de");
  language.value = "fr";
  partial(worker, file, windowOne);
  ui.element("demo-stop").click();
  assert.match((await ui.download("html")).text, /Pinned language: de/);
  assert.match((await ui.download("html")).text, /Incomplete English translation/);
  assert.equal((await ui.download("srt")).name, "next.wav.en.incomplete.srt");
  assert.doesNotMatch((await ui.download("html")).text, /Detected language|Pinned language: fr/);
});

test("an older engine keeps automatic multilingual transcription available", async () => {
  const ui = await application();
  const model = ui.element("demo-model");
  model.value = "tiny";
  model.emit("change");
  const worker = ui.boot(false);
  assert.ok(ui.element("speech-task-field").hidden);
  ui.element("speech-task").value = "translate";
  assert.ok(ui.element("spoken-language").disabled);
  assert.equal(ui.element("language-unavailable").hidden, false);
  await ui.choose("auto.wav", worker);
  assert.equal(worker.messages.at(-1).language, null);
  assert.equal(worker.messages.at(-1).task, "transcribe");
});

test("Stop preserves only the active English file's received windows and source-time downloads", async () => {
  const ui = await application();
  const worker = ui.boot();
  const id = await ui.choose("session.wav", worker);
  partial(worker, id + 100, { ...windowOne, text: "Wrong request." });
  partial(worker, id, windowOne);
  partial(worker, id, windowTwo);
  assert.equal(ui.element("draft-wrap").hidden, false);
  assert.match(ui.element("draft-segments").textContent, /First window\.[\s\S]*Second window\./);
  assert.doesNotMatch(ui.element("draft-segments").textContent, /Wrong request/);
  ui.element("demo-stop").click();
  assert.ok(worker.terminated);
  complete(worker, id, "Late completion.");
  partial(worker, id, { ...windowTwo, text: "Late preview." });

  const output = ui.element("demo-output").textContent;
  assert.match(output, /First window\.[\s\S]*Second window\./);
  assert.doesNotMatch(output, /Wrong request|Late/);
  assert.match(ui.element("completed-label").textContent, /incomplete|partial/i);
  const vtt = await ui.download("vtt");
  assert.equal(vtt.name, "session.wav.incomplete.vtt");
  assert.equal(vtt.text, "WEBVTT\n\n1\n00:00:07.125 --> 00:00:09.500\nFirst window.\n\n" +
    "2\n00:00:32.000 --> 00:00:33.250\nSecond window.\n\n");
  const md = await ui.download("md");
  assert.equal(md.name, "session.wav.incomplete.transcript.md");
  assert.match(md.text, /incomplete|partial/i);
  assert.match(md.text, /First window\.[\s\S]*Second window\./);
  assert.doesNotMatch(md.text, /Wrong request|Late/);

  const nextWorker = ui.boot();
  const next = await ui.choose("next.wav", nextWorker);
  partial(worker, id, { ...windowOne, text: "Retired engine." });
  complete(worker, id, "Retired engine.");
  complete(nextWorker, next, "Final text.");
  assert.equal((await ui.download("md")).name, "next.wav.transcript.md");
  assert.match(ui.element("demo-output").textContent, /Final text\./);
  assert.doesNotMatch(ui.element("demo-output").textContent, /window|Retired/);
});

test("a decoder error or worker crash preserves just the current file's available words", async () => {
  for (const failure of ["decode", "crash"]) {
    const ui = await application();
    const worker = ui.boot();
    const first = await ui.choose("earlier.wav", worker);
    complete(worker, first, "Previous completed transcript.");
    const id = await ui.choose("current.wav", worker);
    assert.notEqual(id, first);
    partial(worker, first, { ...windowOne, text: "Earlier file." });
    partial(worker, id, windowTwo);
    if (failure === "crash") worker.onerror({ message: "audio worker terminated", preventDefault() {} });
    else worker.emit({ type: "error", id, message: "decode failed" });
    const md = await ui.download("md");
    assert.equal(md.name, "current.wav.incomplete.transcript.md");
    assert.match(md.text, /incomplete|partial/i);
    assert.match(md.text, /Second window\./);
    assert.doesNotMatch(md.text, /Previous completed|Earlier file/);
  }
});

test("stopping before any file windows arrive cannot relabel an earlier completed transcript", async () => {
  const ui = await application();
  const worker = ui.boot();
  const first = await ui.choose("saved.wav", worker);
  complete(worker, first, "Completed words.");
  await ui.choose("empty.wav", worker);
  ui.element("demo-stop").click();
  const md = await ui.download("md");
  assert.equal(md.name, "saved.wav.transcript.md");
  assert.match(md.text, /Completed words\./);
  assert.doesNotMatch(md.text, /empty\.wav|incomplete/i);
});

test("a completed English run replaces its previews and ignores replies from earlier requests", async () => {
  const ui = await application();
  const worker = ui.boot();
  const first = await ui.choose("first.wav", worker);
  partial(worker, first, windowOne);
  complete(worker, first, "Authoritative first result.");
  const next = await ui.choose("final.wav", worker);
  assert.notEqual(next, first);
  partial(worker, first, { ...windowOne, text: "Stale preview." });
  worker.emit({ type: "error", id: first, message: "stale decode failure" });
  complete(worker, first, "Stale result.");
  partial(worker, next, windowTwo);
  complete(worker, next, "Authoritative second result.");
  partial(worker, next, { ...windowOne, text: "After completion." });
  const vtt = await ui.download("vtt");
  assert.equal(vtt.name, "final.wav.vtt");
  assert.equal(vtt.text, "WEBVTT\n\n1\n00:00:21.000 --> 00:00:23.000\nAuthoritative second result.\n\n");
  assert.match(ui.element("completed-label").textContent, /completed/i);
  assert.doesNotMatch(ui.element("demo-output").textContent, /Stale|After completion|window|first result/);
});

test("local model selection supports Stop, retry and the normal file transcription flow", async () => {
  const ui = await application();
  const model = new File(["local bytes"], "renamed.bin");
  const cancelled = ui.selectModel(model);
  assert.equal(ui.element("demo-stop").hidden, false);
  assert.equal(ui.element("demo-start").disabled, true);
  assert.equal(ui.element("demo-file").disabled, true);
  cancelled.emit({ type: "booted" });
  const init = cancelled.messages.at(-1);
  assert.equal(init.type, "init-local");
  assert.equal(await init.file.text(), "local bytes");
  ui.element("demo-stop").click();
  cancelled.emit({ type: "ready", id: init.id });
  assert.equal(ui.element("demo-file").disabled, true);

  const failed = ui.selectModel(model);
  failed.emit({ type: "booted" });
  failed.emit({ type: "error", id: 0, message: "Choose an unmodified copy of ggml-tiny.en.bin." });
  assert.match(ui.element("demo-status").textContent, /ggml-tiny\.en\.bin/);
  assert.equal(ui.element("demo-start").disabled, false);
  const verified = ui.selectModel(model);
  verified.emit({ type: "booted" });
  verified.emit({ type: "ready", id: verified.messages.at(-1).id });
  assert.match(ui.element("demo-status").textContent, /local.+verified.+tab/i);
  const id = await ui.choose("meeting.wav", verified);
  complete(verified, id, "Local transcription.");
  assert.match((await ui.download("md")).text, /Local transcription/);
});

const pinnedModel = Buffer.from("pinned model fixture");
async function serialWorker(staged = {}) {
  const emitted = [], loaded = [];
  const offlineAccess = [];
  function unavailable(kind) {
    offlineAccess.push(kind);
    throw new Error(`${kind} unavailable`);
  }
  const context = vm.createContext({
    URL, URLSearchParams, performance, console,
    fetch() { unavailable("network"); },
    navigator: { storage: { getDirectory() { unavailable("OPFS"); } } },
    location: { href: "https://fixture.invalid/fw-worker.js" },
    postMessage(message) { emitted.push(structuredClone(message)); },
  });
  context.self = context;
  const dependencies = new Map();
  async function boundary(path, values) {
    const module = new vm.SyntheticModule(Object.keys(values), function initialize() {
      for (const [key, value] of Object.entries(values)) this.setExport(key, value);
    }, { context });
    await module.link(() => { throw new Error("unexpected fixture dependency"); });
    await module.evaluate();
    dependencies.set(path, module);
  }
  await boundary("pkg/fw_wasm.js", {
    ...staged,
    default() {}, version: () => "test", set_now_micros() {},
    load_model(bytes) { loaded.push(Buffer.from(bytes)); return "{}"; },
    transcribe_audio(bytes, _ext, _timestamps, vocabulary) {
      assert.equal(vocabulary, bytes[0] === 1 ? "MTR-4482" : undefined);
      context.__fwSegments?.(JSON.stringify([windowOne]));
      if (bytes[0] === 2) throw new Error("decode failed after the first window");
      return JSON.stringify({ audio_sec: 10, segments: [windowTwo], dropped_windows: 0 });
    },
  });
  await boundary("model-manifest.js", {
    MODELS: { "tiny-en": { weights: {
      name: "ggml-tiny.en.bin", bytes: pinnedModel.length,
      sha256: createHash("sha256").update(pinnedModel).digest("hex"),
    } }, tiny: { weights: {
      name: "ggml-tiny.bin", bytes: pinnedModel.length,
      sha256: createHash("sha256").update(Buffer.from(pinnedModel).reverse()).digest("hex"),
    } } }, CHUNK_BYTES: 4, ENDPOINT_BYTES: 4,
  });
  // Load the shipped verifier and hash. Only the test's manifest pin and WASM are fixtures.
  for (const path of ["sha256.js", "loader.js"]) {
    const module = new vm.SourceTextModule(readFileSync(new URL("../" + path, import.meta.url), "utf8"), { context });
    await module.link((specifier) => dependencies.get(specifier.slice(2).split("?")[0]));
    await module.evaluate();
    dependencies.set(path, module);
  }
  const url = new URL("../fw-worker.js", import.meta.url);
  const entry = new vm.SourceTextModule(readFileSync(url, "utf8"), {
    context, identifier: url.href,
    importModuleDynamically(specifier) {
      const path = specifier.split("?")[0].replace(/^\.\//, "");
      assert.ok(dependencies.has(path), `unexpected worker import: ${specifier}`);
      return dependencies.get(path);
    },
  });
  await entry.link(() => { throw new Error("unexpected static worker import"); });
  await entry.evaluate();
  await nextTurn();
  assert.equal(emitted.at(-1).type, "booted");
  return { context, emitted, loaded, offlineAccess };
}

test("local tiny.en bytes must match the full pin before entering WASM, without OPFS or fetch", async () => {
  const { context, emitted, loaded, offlineAccess } = await serialWorker();
  const corrupt = Buffer.from(pinnedModel);
  corrupt[Math.floor(corrupt.length / 2)] ^= 1;
  let reads = 0;
  const badSize = { size: 0, arrayBuffer() { throw new Error("unexpected read"); } };
  const truncatedRead = { size: pinnedModel.length, async arrayBuffer() { return new ArrayBuffer(1); } };
  const unreadable = { size: pinnedModel.length, async arrayBuffer() { throw new Error("read denied"); } };
  for (const [file, message] of [
    [badSize, /wrong size/i], [new File([corrupt], "ggml-tiny.en.bin"), /unmodified/i],
    [truncatedRead, /unmodified/i], [unreadable, /readable copy/i],
  ]) {
    context.onmessage({ data: { type: "init-local", id: 0, file } });
    await nextTurn();
    assert.equal(emitted.at(-1).type, "error");
    assert.match(emitted.at(-1).message, message);
    assert.equal(loaded.length, 0);
  }
  const readable = { size: pinnedModel.length, async arrayBuffer() {
    assert.equal(++reads, 1, "must load the verified bytes without rereading the file");
    return Uint8Array.from(pinnedModel).buffer;
  } };
  context.onmessage({ data: { type: "init-local", id: 0, file: readable } });
  await nextTurn();
  assert.equal(emitted.at(-1).type, "ready");
  assert.deepEqual(loaded, [pinnedModel]);
  assert.deepEqual(offlineAccess, []);
});

test("the download option reports unavailable storage and a local selection can recover", async () => {
  const { context, emitted, loaded, offlineAccess } = await serialWorker();
  context.onmessage({ data: { type: "init", id: 0 } });
  await nextTurn();
  assert.equal(emitted.at(-1).type, "error");
  assert.match(emitted.at(-1).message, /OPFS/);
  assert.deepEqual(offlineAccess, ["OPFS"]);
  assert.equal(loaded.length, 0);
  context.onmessage({ data: { type: "init-local", id: 0, file: new File([pinnedModel], "copy.bin") } });
  await nextTurn();
  assert.equal(emitted.at(-1).type, "ready");
  assert.deepEqual(loaded, [pinnedModel]);
  assert.deepEqual(offlineAccess, ["OPFS"]);
});

test("the multilingual worker authenticates the chosen variant and rejects other model families", async () => {
  const { context, emitted, loaded, offlineAccess } = await serialWorker();
  const select = async (modelId, bytes) => {
    context.onmessage({ data: { type: "init-local", id: 0, modelId, file: new File([bytes], "renamed.bin") } });
    await nextTurn();
    return emitted.at(-1);
  };
  assert.match((await select("tiny", pinnedModel)).message, /unmodified copy of ggml-tiny\.bin/);
  assert.equal((await select("whisper", pinnedModel)).type, "error");
  assert.equal(loaded.length, 0);
  const multilingual = Buffer.from(pinnedModel).reverse();
  assert.equal((await select("tiny", multilingual)).type, "ready");
  assert.deepEqual(loaded, [multilingual]);
  assert.deepEqual(offlineAccess, []);
});

test("pinned windows use source time exactly once and never leak offsets into another request", async () => {
  let context, emitted, stagedCalls = 0;
  ({ context, emitted } = await serialWorker({
    decode_audio(_bytes, ext, denoise) {
      assert.equal(ext, "wav");
      assert.equal(denoise, false);
      return JSON.stringify({ skipped_leading_sec: 3.25 });
    },
    run_prepared_transcript(prompt, language, vocabulary) {
      assert.equal(vocabulary, "Dr. Álvarez");
      assert.equal(prompt, undefined);
      assert.equal(language, "es");
      stagedCalls++;
      context.__fwSegments(JSON.stringify([{ start_sec: 0.25, end_sec: 1, text: "Hola." }]));
      return JSON.stringify({ language, segments: [{ start_sec: 3.5, end_sec: 4.25, text: "Hola." }] });
    },
  }));
  context.onmessage({ data: { type: "init-local", id: 0, modelId: "tiny",
    file: new File([Buffer.from(pinnedModel).reverse()], "tiny.bin") } });
  await nextTurn();
  assert.equal(emitted.at(-1).canPinLanguage, true);
  for (const [id, language, reportWindows] of [[1, "es", true], [2, "es", false], [3, null, true]]) {
    context.onmessage({ data: { type: "transcribe", id, ext: "wav", audio: Uint8Array.of(1).buffer, language, reportWindows,
      vocabulary: language ? "Dr. Álvarez" : "MTR-4482" } });
    await nextTurn();
    const messages = emitted.filter(m => m.id === id);
    assert.equal(messages.at(-1).type, "result");
    const preview = messages.filter(m => m.type === "partial-segments");
    assert.equal(preview.length, reportWindows ? 1 : 0);
    if (id === 1) {
      assert.deepEqual(preview[0].segments, [{ start_sec: 3.5, end_sec: 4.25, text: "Hola." }]);
      assert.deepEqual(messages.at(-1).result.segments, preview[0].segments);
    } else if (id === 3) assert.deepEqual(preview[0].segments, [windowOne]);
  }
  assert.equal(stagedCalls, 2);
});

test("English translation uses its own decoder task with pinned or detected source language", async () => {
  let context, emitted;
  const calls = [];
  ({ context, emitted } = await serialWorker({
    decode_audio() { return JSON.stringify({ skipped_leading_sec: 2 }); },
    translate_prepared_to_english(language, vocabulary) {
      calls.push([language, vocabulary]);
      context.__fwSegments(JSON.stringify([{ start_sec: 0, end_sec: 1, text: "Hello." }]));
      return JSON.stringify({ task: "translate", output_language: "en", language: "es",
        segments: [{ start_sec: 2, end_sec: 3, text: "Hello." }] });
    },
  }));
  for (const modelId of ["tiny-en", "tiny"]) {
    const bytes = modelId === "tiny" ? Buffer.from(pinnedModel).reverse() : pinnedModel;
    context.onmessage({ data: { type: "init-local", id: 0, modelId, file: new File([bytes], "model.bin") } });
    await nextTurn();
    assert.equal(emitted.at(-1).canTranslate, modelId === "tiny");
    for (const language of [undefined, "es"]) {
      context.onmessage({ data: { type: "transcribe", id: 17, audio: new ArrayBuffer(1),
        ext: "wav", task: "translate", reportWindows: true, language, vocabulary: "Hello" } });
      await nextTurn();
      if (modelId === "tiny-en") assert.match(emitted.at(-1).message, /requires the multilingual model/);
      else {
        const { result } = emitted.at(-1);
        assert.equal(result.output_language, "en");
        assert.equal(result.language, "es");
        assert.deepEqual(emitted.at(-2).segments, result.segments);
      }
    }
  }
  assert.deepEqual(calls, [[undefined, "Hello"], ["es", "Hello"]]);
});

test("the English worker forwards native window callbacks only for the requesting file decode", async () => {
  const { context, emitted } = await serialWorker();
  context.onmessage({ data: { type: "init-local", id: 0, file: new File([pinnedModel], "renamed.bin") } });
  await nextTurn();
  assert.equal(emitted.at(-1).type, "ready");

  for (const [id, reportWindows, marker] of [[10, true, 1], [11, true, 2], [12, false, 1]]) {
    context.onmessage({ data: {
      type: "transcribe", id, ext: "wav", audio: Uint8Array.of(marker).buffer, reportWindows,
      vocabulary: marker === 1 ? "MTR-4482" : undefined,
    } });
    await nextTurn();
    const messages = emitted.filter((message) => message.id === id);
    const received = messages.filter((message) => message.type === "partial-segments");
    if (reportWindows) {
      assert.equal(received.length, 1);
      assert.deepEqual(received[0].segments, [windowOne]);
    } else {
      assert.equal(received.length, 0, "a microphone draft must not publish file windows");
    }
    assert.equal(messages.at(-1).type, marker === 2 ? "error" : "result");
  }
  const windows = emitted.filter((message) => message.type === "partial-segments").length;
  context.__fwSegments?.(JSON.stringify([windowTwo]));
  assert.equal(emitted.filter((message) => message.type === "partial-segments").length, windows,
    "a callback outside a file decode must not inherit an earlier request ID");
});
