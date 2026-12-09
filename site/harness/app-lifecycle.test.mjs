// Model-free lifecycle regressions for the actual browser app, not a copied
// state machine. Run with:
//   node --experimental-vm-modules --test site/harness/app-lifecycle.test.mjs
//
// app.js and its real manifest are evaluated unchanged as ES modules. Only
// the external DOM, Worker, file reads, timers, and download APIs are fixtures.
// These tests do not execute WASM, verify model downloads, or certify browser
// rendering; they exercise the production event handlers and export code.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { setImmediate as nextTurn } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import { microphoneFixture } from "./microphone-fixture.mjs";

const APP_URL = new URL("../app.js", import.meta.url);
const MANIFEST_URL = new URL("../model-manifest.js", import.meta.url);
const MICROPHONE_URL = new URL("../microphone.js", import.meta.url);
const HTML = readFileSync(new URL("../index.html", import.meta.url), "utf8");

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((accept, decline) => {
    resolve = accept;
    reject = decline;
  });
  return { promise, resolve, reject };
}

function file(name, bytes = [1, 2, 3], read) {
  return {
    name,
    size: bytes.length,
    arrayBuffer: read ?? (async () => Uint8Array.from(bytes).buffer),
  };
}

function result(text = "Completed words.") {
  const segment = {
    start_sec: 0,
    end_sec: 2,
    text,
    speaker: "SPEAKER_00",
    confidence: 0.9,
  };
  return {
    audio_sec: 60,
    processed_audio_sec: 60,
    skipped_leading_sec: 0,
    language: "en",
    dropped_windows: 0,
    segments: [segment],
    speaker_segments: [segment],
    turns: [{ start_sec: 0, end_sec: 2, speaker: "SPEAKER_00" }],
  };
}

async function application(audioOptions = {}) {
  assert.equal(
    typeof vm.SourceTextModule,
    "function",
    "run this harness with node --experimental-vm-modules --test",
  );

  const audio = microphoneFixture(audioOptions);
  const pageListeners = new Map();
  const elements = new Map();
  const workers = [];
  const downloads = [];
  const blobs = new Map();
  const intervals = [];
  const timeouts = [];
  let now = 1_000;

  class Element {
    constructor(tag = "div", id = "") {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.children = [];
      this.parentNode = null;
      this.listeners = new Map();
      this.hidden = false;
      this.disabled = false;
      this.value = "";
      this.checked = false;
      this.files = [];
      this.style = {};
      this.dataset = {};
      this.className = "";
      this.ownText = "";
      this.classList = {
        add: (name) => {
          this.className = [...new Set([...this.className.split(/\s+/), name])].join(" ").trim();
        },
        remove: (name) => {
          this.className = this.className.split(/\s+/).filter((part) => part !== name).join(" ");
        },
      };
    }

    get textContent() {
      return this.ownText + this.children.map((child) => child.textContent).join("");
    }

    set textContent(value) {
      this.ownText = String(value ?? "");
      for (const child of this.children) child.parentNode = null;
      this.children = [];
    }

    get scrollHeight() {
      return this.children.length;
    }

    appendChild(child) {
      child.parentNode = this;
      this.children.push(child);
      return child;
    }

    append(...children) {
      for (const child of children) this.appendChild(child);
    }

    remove() {
      if (this.parentNode) {
        this.parentNode.children = this.parentNode.children.filter((child) => child !== this);
        this.parentNode = null;
      }
    }

    querySelector(selector) {
      for (const child of this.children) {
        if (
          (selector.startsWith(".") && child.className.split(/\s+/).includes(selector.slice(1))) ||
          (selector.startsWith("#") && child.id === selector.slice(1)) ||
          child.tagName.toLowerCase() === selector
        ) return child;
        const nested = child.querySelector(selector);
        if (nested) return nested;
      }
      return null;
    }

    addEventListener(type, listener) {
      const listeners = this.listeners.get(type) ?? [];
      listeners.push(listener);
      this.listeners.set(type, listeners);
    }

    emit(type, extra = {}) {
      const event = { target: this, currentTarget: this, preventDefault() {}, ...extra };
      return Promise.all((this.listeners.get(type) ?? []).map((listener) => listener(event)));
    }

    click() {
      if (this.disabled) return Promise.resolve([]);
      if (this.tagName === "A" && this.download) {
        const blob = blobs.get(this.href);
        assert.ok(blob, "download must reference a real exported Blob");
        downloads.push({ name: this.download, blob });
      }
      return this.emit("click");
    }

    scrollIntoView() {}
    focus() {}
    setAttribute(name, value) { this[name] = String(value); }
    removeAttribute(name) { delete this[name]; }
  }

  // Keep fixture IDs and initial button state tied to the shipped markup.
  for (const match of HTML.matchAll(/<([a-z][\w-]*)\b([^>]*\bid="([^"]+)"[^>]*)>/gi)) {
    const [, tag, attributes, id] = match;
    const element = new Element(tag, id);
    element.hidden = /\bhidden(?:\s|=|$)/.test(attributes);
    element.disabled = /\bdisabled(?:\s|=|$)/.test(attributes);
    element.checked = /\bchecked(?:\s|=|$)/.test(attributes);
    element.value = /\bvalue="([^"]*)"/.exec(attributes)?.[1] ?? "";
    assert.ok(!elements.has(id), `duplicate page id: ${id}`);
    elements.set(id, element);
  }
  assert.ok(elements.has("stop"), "the real page must expose a Stop button");
  elements.get("load-models").appendChild(new Element("span"));
  elements.get("language").value = "auto";
  elements.get("clean-audio").checked = true;

  function find(id) {
    if (elements.has(id)) return elements.get(id);
    for (const element of elements.values()) {
      const child = element.querySelector(`#${id}`);
      if (child) return child;
    }
    return null;
  }

  const document = {
    getElementById: find,
    createElement: (tag) => new Element(tag),
    querySelector(selector) {
      const [id, child] = selector.split(/\s+/, 2);
      assert.ok(id.startsWith("#"), `unsupported fixture selector: ${selector}`);
      const element = find(id.slice(1));
      return child ? element?.querySelector(child) ?? null : element;
    },
  };

  class WorkerFixture {
    constructor(url, options) {
      this.url = url;
      this.options = options;
      this.messages = [];
      this.terminations = 0;
      workers.push(this);
    }

    postMessage(message, transfer = []) {
      assert.equal(this.terminations, 0, "cannot post work to a terminated worker");
      this.messages.push(structuredClone(message, { transfer }));
    }

    terminate() { this.terminations += 1; }

    // Deliberately retain callbacks after termination. This models messages
    // already queued at retirement and proves the production identity fence.
    emit(message) { this.onmessage?.({ data: message, target: this }); }

    fail(message) {
      this.onerror?.({ message, target: this, preventDefault() {} });
    }
  }

  const localValues = new Map();
  const context = vm.createContext({
    ...audio.globals,
    addEventListener(type, callback) { pageListeners.set(type, callback); },
    document,
    Worker: WorkerFixture,
    Blob,
    File,
    console,
    performance: { now: () => now },
    localStorage: {
      getItem: (key) => localValues.get(key) ?? null,
      setItem: (key, value) => localValues.set(key, value),
    },
    URL: class extends URL {
      static createObjectURL(blob) {
        const id = `blob:fixture-${blobs.size + 1}`;
        blobs.set(id, blob);
        return id;
      }
      static revokeObjectURL(url) { blobs.delete(url); }
    },
    setInterval(callback) { intervals.push(callback); return intervals.length; },
    setTimeout(callback, delay) { const timer = { at: now + delay, callback }; timeouts.push(timer); return timer; },
    clearTimeout(timer) { if (timer) timer.cancelled = true; },
    fetch() { throw new Error("this lifecycle test must not fetch a sample or model"); },
  });
  const manifest = new vm.SourceTextModule(readFileSync(MANIFEST_URL, "utf8"), {
    context,
    identifier: MANIFEST_URL.href,
  });
  const microphone = new vm.SourceTextModule(readFileSync(MICROPHONE_URL, "utf8"), {
    context, identifier: MICROPHONE_URL.href,
    initializeImportMeta: (meta) => { meta.url = MICROPHONE_URL.href; },
  });
  const app = new vm.SourceTextModule(readFileSync(APP_URL, "utf8"), {
    context,
    identifier: APP_URL.href,
  });
  const batchURL = new URL("../batch-recordings.js", import.meta.url);
  const batch = new vm.SourceTextModule(readFileSync(batchURL, "utf8"), { context });
  const audioInputURL = new URL("../audio-input.js", import.meta.url);
  const audioInput = new vm.SourceTextModule(readFileSync(audioInputURL, "utf8"), { context });
  const captionsURL = new URL("../captions.js", import.meta.url);
  const captions = new vm.SourceTextModule(readFileSync(captionsURL, "utf8"), { context });
  const editorURL = new URL("../transcript-editor.js", import.meta.url);
  const editor = new vm.SourceTextModule(readFileSync(editorURL, "utf8"), { context });
  const savedURL = new URL("../saved-transcripts.js", import.meta.url);
  const saved = new vm.SourceTextModule(readFileSync(savedURL, "utf8"), { context });
  await app.link((specifier) => {
    const resolved = new URL(specifier, APP_URL);
    if (fileURLToPath(resolved) === fileURLToPath(batchURL)) return batch;
    if (fileURLToPath(resolved) === fileURLToPath(audioInputURL)) return audioInput;
    if (fileURLToPath(resolved) === fileURLToPath(captionsURL)) return captions;
    if (fileURLToPath(resolved) === fileURLToPath(editorURL)) return editor;
    if (fileURLToPath(resolved) === fileURLToPath(savedURL)) return saved;
    if (fileURLToPath(resolved) === fileURLToPath(MICROPHONE_URL)) return microphone;
    assert.equal(fileURLToPath(resolved), fileURLToPath(MANIFEST_URL));
    return manifest;
  });
  await app.evaluate();
  assert.equal(workers.length, 1, "the real app initializes one worker");

  return {
    audio,
    leave() { pageListeners.get("pagehide")?.(); },
    workers,
    downloads,
    element(id) {
      const element = find(id);
      assert.ok(element, `missing fixture element #${id}`);
      return element;
    },
    click(id) { return this.element(id).click(); },
    async choose(selectedFile) {
      this.element("file-input").files = [selectedFile];
      await this.element("file-input").emit("change");
    },
    ready(worker = workers.at(-1)) {
      worker.emit({ type: "booted", version: "fixture", lane: "serial" });
      worker.emit({ type: "ready", version: "fixture", lane: "serial", threads: 1 });
    },
    request(worker = workers.at(-1)) {
      const request = worker.messages.filter((message) => message.type === "transcribe").at(-1);
      assert.ok(request, "a real Run click must dispatch transcription");
      assert.notEqual(request.operationId, undefined, "transcription needs an operation identity");
      return request;
    },
    reply(worker, request, message) {
      worker.emit({ ...message, operationId: request.operationId });
    },
    advance(milliseconds) {
      now += milliseconds;
      for (const callback of intervals) callback();
      for (const timer of timeouts.splice(0)) {
        if (timer.cancelled) continue;
        if (timer.at <= now) timer.callback();
        else timeouts.push(timer);
      }
    },
    async exported(format) {
      await this.click(`download-${format}`);
      const download = downloads.at(-1);
      assert.ok(download, "the real export handler must create a download");
      return { name: download.name, text: await download.blob.text() };
    },
  };
}

async function running(ui, selected = file("meeting.wav")) {
  ui.ready();
  await ui.choose(selected);
  await ui.click("run");
  const worker = ui.workers.at(-1);
  return { worker, request: ui.request(worker) };
}

function partial(ui, worker, request, text = "Words received before stopping.") {
  ui.reply(worker, request, {
    type: "audio-meta",
    audio_sec: 60,
    skipped_leading_sec: 2,
    denoised: false,
  });
  ui.reply(worker, request, {
    type: "partial-segments",
    segments: [{ start_sec: 0, end_sec: 1, text, speaker: null, confidence: 0.8 }],
  });
}

test("storage is opt-in and unavailable storage does not interrupt a run or its exports", async () => {
  for (const enabled of [false, true]) {
    const ui = await application();
    ui.element("keep-transcript").checked = enabled;
    const { worker, request } = await running(ui);
    partial(ui, worker, request);
    ui.reply(worker, request, { type: "result", result: result("Final words."), wall_ms: 32 });
    await nextTurn();
    assert.equal(ui.element("keep-transcript").disabled, false);
    assert.equal(ui.element("saved-status").textContent.includes("Could not save"), enabled);
    assert.match((await ui.exported("srt")).text, /Final words/);
  }
});

test("reviewing a speaker name updates every export without another decode", async () => {
  const ui = await application();
  const { worker, request } = await running(ui);
  const transcript = result("First voice.");
  transcript.speaker_segments.push({ start_sec: 3, end_sec: 5, text: "Second line.", speaker: "SPEAKER_00" });
  ui.reply(worker, request, { type: "result", result: transcript, wall_ms: 100 });
  assert.equal(ui.element("speaker-review").hidden, false);
  const [editor] = ui.element("review-speakers").children;
  const input = editor.children[0].children[0];
  input.value = "  Alicia & Sam  ";
  await input.emit("change");
  assert.match(ui.element("output").textContent, /Alicia & SamFirst voice/);
  assert.match(ui.element("output").textContent, /Alicia & SamSecond line/);
  for (const format of ["md", "html", "srt", "vtt"]) {
    const { text } = await ui.exported(format);
    assert.match(text, /Alicia &(?:amp;)? Sam/);
    assert.match(text, /Second line/);
  }
  assert.equal(worker.messages.filter(m => m.type === "transcribe").length, 1);
  input.value = "";
  await input.emit("change");
  assert.match((await ui.exported("vtt")).text, /SPEAKER_00/);
});

test("correcting a speaker segment updates every export and preserves timestamps and original words", async () => {
  const ui = await application();
  const { worker, request } = await running(ui);
  const transcript = result("First voice.");
  transcript.speaker_segments.push({ start_sec: 3, end_sec: 5, text: "The wrong name.", speaker: "SPEAKER_01" });
  ui.reply(worker, request, { type: "result", result: transcript, wall_ms: 100 });
  const panel = ui.element("transcript-editor");
  assert.equal(panel.hidden, false);
  panel.open = true;
  await panel.emit("toggle");
  const picker = ui.element("edit-segment");
  assert.equal(picker.children.length, 2);
  picker.value = "1";
  await picker.emit("change");
  const input = ui.element("edit-words");
  assert.equal(input.value, "The wrong name.");
  input.value = "  Dr. Solé <speaks>.  ";
  await ui.click("edit-apply");
  assert.equal(transcript.speaker_segments[1].text, "The wrong name.");
  assert.match(ui.element("output").textContent, /Dr. Solé <speaks>/);
  for (const format of ["md", "html", "srt", "vtt"]) {
    const { text } = await ui.exported(format);
    assert.match(text, /Dr. Solé/);
    assert.match(text, /First voice/);
    assert.doesNotMatch(text, /wrong name/);
    if (format === "vtt") assert.match(text, /00:00:03\.000 --> 00:00:05\.000\nSPEAKER_01: Dr. Solé &lt;speaks&gt;/);
  }
  await ui.click("edit-undo");
  assert.match((await ui.exported("vtt")).text, /The wrong name/);
  assert.equal(worker.messages.filter(m => m.type === "transcribe").length, 1);
});

test("the full playground passes local model files only after explicit selection", async () => {
  const ui = await application();
  const worker = ui.workers[0];
  worker.emit({ type: "booted", version: "fixture", lane: "serial" });
  await ui.click("load-models");
  assert.match(ui.element("local-model-names").textContent, /conversion-receipt\.json/);
  ui.element("diarize").checked = false;
  await ui.element("diarize").emit("change");
  assert.doesNotMatch(ui.element("local-model-names").textContent, /conversion-receipt/);
  const picker = ui.element("local-model-files");
  await picker.emit("change");
  assert.equal(worker.messages.length, 0);
  picker.files = [new File(["weights fixture"], "ggml-large-v3-turbo-q8_0.bin")];
  await picker.emit("change");
  const [request] = worker.messages;
  assert.equal(request.type, "load-models");
  assert.equal(request.diarize, false);
  assert.equal(request.directFiles.length, 1);
  assert.equal(await request.directFiles[0].text(), "weights fixture");
  assert.equal(request.localFiles, undefined);
  assert.equal(ui.element("consent").hidden, true);
});

test("the full playground can still import selected files into its verified cache", async () => {
  const ui = await application();
  const worker = ui.workers[0];
  worker.emit({ type: "booted", version: "fixture", lane: "serial" });
  await ui.click("load-models");
  ui.element("cache-local-models").checked = true;
  const picker = ui.element("local-model-files");
  picker.files = [new File(["local weights"], "weights.safetensors")];
  await picker.emit("change");
  assert.equal(worker.messages[0].directFiles, undefined);
  assert.equal(await worker.messages[0].localFiles[0].text(), "local weights");
});

test("stop during file reading cancels dispatch and keeps the loaded worker usable", async () => {
  const ui = await application();
  ui.ready();
  const worker = ui.workers[0];
  const read = deferred();
  await ui.choose(file("slow.wav", [7, 8], () => read.promise));
  const pendingClick = ui.click("run");
  assert.equal(ui.element("stop").disabled, false);
  assert.equal(ui.element("run").disabled, true);
  await ui.click("stop");
  assert.equal(worker.terminations, 0, "no WASM work was dispatched");
  assert.equal(ui.element("stop").disabled, true);
  assert.equal(ui.element("run").disabled, false);
  assert.equal(worker.messages.filter((message) => message.type === "transcribe").length, 0);

  await ui.choose(file("retry.wav", [9]));
  await ui.click("run");
  read.resolve(Uint8Array.from([7, 8]).buffer);
  await pendingClick;
  assert.equal(ui.workers.length, 1);
  assert.equal(worker.messages.filter((message) => message.type === "transcribe").length, 1);
  assert.equal(ui.request(worker).ext, "wav");
  assert.deepEqual([...new Uint8Array(ui.request(worker).audio)], [9]);
  assert.equal(ui.element("run").disabled, true, "the newer run remains active");
});

test("stop preserves received words as incomplete MD and HTML without assigning speakers", async () => {
  const ui = await application();
  ui.element("speaker-names").value = "Alice";
  const { worker, request } = await running(ui);
  partial(ui, worker, request, "Actual <words> & nothing invented.");
  await ui.click("stop");
  assert.equal(worker.terminations, 1);
  assert.equal(ui.workers.length, 2);
  assert.equal(ui.element("stop").disabled, true);
  assert.equal(ui.element("run").disabled, true, "reset models must be reloaded before retry");
  assert.equal(ui.element("download-md").hidden, false);
  assert.equal(ui.element("download-html").hidden, false);
  assert.match(ui.element("output").textContent, /Actual <words> & nothing invented\./);
  const markdown = await ui.exported("md");
  const html = await ui.exported("html");
  for (const exported of [markdown, html]) {
    assert.match(exported.name, /^meeting\.wav/);
    assert.match(exported.text, /incomplete/i);
    assert.match(exported.text, /00:02.*00:03/);
    assert.doesNotMatch(exported.text, /SPEAKER_\d+|names were assigned|>Alice<|Alice:\*\*/);
  }
  assert.match(markdown.text, /Actual <words> & nothing invented\./);
  assert.match(html.text, /Actual &lt;words&gt; &amp; nothing invented\./);
});

test("a dropped decoder interval is reviewable without turning it into a caption", async () => {
  const ui = await application();
  const { worker, request } = await running(ui);
  const transcript = { ...result(), segments: [], speaker_segments: [], dropped_windows: 1,
    skipped_leading_sec: 12, dropped_window_details: [{ start_sec: 30.25, end_sec: 36.5 }] };
  ui.reply(worker, request, { type: "result", result: transcript, wall_ms: 2000 });
  const range = /00:00:30\.250–00:00:36\.500/;
  assert.match(ui.element("result-notice").textContent, range);
  assert.doesNotMatch(ui.element("output").textContent, /no speech/i);
  for (const format of ["md", "html"]) assert.match((await ui.exported(format)).text, range);
  assert.equal((await ui.exported("srt")).text, "");
});

test("caption downloads preserve source time, speaker names, and text boundaries", async () => {
  const ui = await application();
  ui.element("speaker-names").value = "Alice";
  const { worker, request } = await running(ui);
  const transcript = result();
  transcript.speaker_segments[0] = {
    start_sec: 3599.9996, end_sec: 3602.1009, speaker: "SPEAKER_00", text: "Line\n\n<two> & three",
  };
  ui.reply(worker, request, { type: "result", result: transcript, wall_ms: 2000 });
  const srt = await ui.exported("srt");
  const vtt = await ui.exported("vtt");
  assert.equal(srt.name, "meeting.wav.srt");
  assert.equal(srt.text, "1\n01:00:00,000 --> 01:00:02,101\nAlice: Line &lt;two&gt; &amp; three\n\n");
  assert.equal(vtt.text, "WEBVTT\n\n1\n01:00:00.000 --> 01:00:02.101\nAlice: Line &lt;two&gt; &amp; three\n\n");
});

test("recovered caption files contain only received words and carry an incomplete filename", async () => {
  const ui = await application();
  const { worker, request } = await running(ui);
  partial(ui, worker, request, "Saved words.");
  await ui.click("stop");
  const vtt = await ui.exported("vtt");
  assert.equal(vtt.name, "meeting.wav.incomplete.vtt");
  assert.match(vtt.text, /00:00:02\.\d{3} --> 00:00:03\.\d{3}\nSaved words\./);
});

test("retired worker messages cannot overwrite recovery or the next completed run", async () => {
  const ui = await application();
  const { worker: retired, request: oldRequest } = await running(ui);
  partial(ui, retired, oldRequest);
  await ui.click("stop");
  const recoveredText = ui.element("output").textContent;
  const recoveredStatus = ui.element("status").textContent;
  for (const message of [
    { type: "ready", lane: "threaded", threads: 8 },
    { type: "stage", stage: "whisper:decode" },
    { type: "partial-segments", segments: [{ text: "STALE PARTIAL" }] },
    { type: "result", result: result("STALE RESULT"), wall_ms: 1 },
    { type: "error", message: "STALE ERROR" },
  ]) ui.reply(retired, oldRequest, message);
  retired.fail("STALE WORKER FAILURE");
  assert.equal(ui.element("output").textContent, recoveredText);
  assert.equal(ui.element("status").textContent, recoveredStatus);
  assert.equal(ui.element("run").disabled, true);

  const replacement = ui.workers.at(-1);
  replacement.emit({ type: "booted", version: "fixture", lane: "serial" });
  await ui.click("load-models");
  await ui.click("consent-yes");
  assert.equal(replacement.messages.at(-1).type, "load-models");
  replacement.emit({ type: "ready", version: "fixture", lane: "serial", threads: 1 });
  await ui.click("run");
  const nextRequest = ui.request(replacement);
  assert.notEqual(nextRequest.operationId, oldRequest.operationId);
  ui.reply(replacement, nextRequest, { type: "result", result: result("Fresh result."), wall_ms: 10 });
  ui.reply(retired, oldRequest, { type: "result", result: result("STALE RESULT"), wall_ms: 1 });
  assert.match(ui.element("output").textContent, /Fresh result\./);
  assert.doesNotMatch(ui.element("output").textContent, /STALE/);
  assert.equal(ui.element("stop").disabled, true);
  assert.equal(ui.element("run").disabled, false);
});

test("run snapshots file, speaker names, language, and denoise before asynchronous reading", async () => {
  const ui = await application();
  ui.ready();
  const worker = ui.workers[0];
  const read = deferred();
  await ui.choose(file("original.wav", [7, 8], () => read.promise));
  ui.element("speaker-names").value = "Alice";
  ui.element("language").value = "de";
  ui.element("custom-vocabulary").value = "Edelweiß\nMTR-4482";
  ui.element("clean-audio").checked = false;
  const pendingClick = ui.click("run");
  await ui.choose(file("next.mp3", [9]));
  ui.element("speaker-names").value = "Bob";
  ui.element("custom-vocabulary").value = "next run";
  ui.element("language").value = "fr";
  ui.element("clean-audio").checked = true;
  read.resolve(Uint8Array.from([7, 8]).buffer);
  await pendingClick;
  const request = ui.request(worker);
  assert.equal(request.ext, "wav");
  assert.equal(request.prompt, "Speakers: Alice.");
  assert.equal(request.vocabulary, "Edelweiß\nMTR-4482");
  assert.equal(request.language, "de");
  assert.equal(request.denoise, false);
  assert.deepEqual([...new Uint8Array(request.audio)], [7, 8]);
  ui.reply(worker, request, { type: "result", result: result("Original recording."), wall_ms: 10 });
  const markdown = await ui.exported("md");
  const html = await ui.exported("html");
  for (const exported of [markdown, html]) {
    assert.match(exported.name, /^original\.wav/);
    assert.match(exported.text, /original\.wav/);
    assert.match(exported.text, /Alice/);
    assert.doesNotMatch(exported.text, /next\.mp3|Bob/);
  }
  assert.match(ui.element("drop-hint").textContent, /next\.mp3/);
  await ui.click("run");
  const nextRequest = ui.request(worker);
  assert.equal(nextRequest.ext, "mp3");
  assert.equal(nextRequest.prompt, "Speakers: Bob.");
  assert.equal(nextRequest.language, "fr");
  assert.equal(nextRequest.denoise, true);
  assert.deepEqual([...new Uint8Array(nextRequest.audio)], [9]);
});

test("messages from an earlier operation on the same worker cannot finish the current run", async () => {
  const ui = await application();
  const { worker, request: first } = await running(ui);
  ui.reply(worker, first, { type: "result", result: result("First run."), wall_ms: 10 });
  await ui.choose(file("second.wav"));
  await ui.click("run");
  const second = ui.request(worker);
  assert.notEqual(second.operationId, first.operationId);
  partial(ui, worker, second, "Second run partial.");
  const visible = ui.element("live-transcript").textContent;
  const status = ui.element("status").textContent;
  for (const message of [
    { type: "stage", stage: "audio:denoise" },
    { type: "partial-segments", segments: [{ text: "WRONG RUN" }] },
    { type: "result", result: result("WRONG RUN"), wall_ms: 10 },
    { type: "error", message: "WRONG RUN" },
  ]) ui.reply(worker, first, message);
  assert.equal(ui.element("live-transcript").textContent, visible);
  assert.equal(ui.element("status").textContent, status);
  assert.equal(ui.element("run").disabled, true);
  assert.equal(ui.element("stop").disabled, false);
  ui.reply(worker, second, { type: "result", result: result("Second run final."), wall_ms: 10 });
  assert.match(ui.element("output").textContent, /Second run final\./);
});

test("file-read rejection leaves models loaded and the next file can run", async () => {
  const ui = await application();
  ui.ready();
  const worker = ui.workers[0];
  await ui.choose(file("unreadable.wav", [], async () => { throw new Error("fixture read denied"); }));
  await assert.doesNotReject(ui.click("run"));
  assert.match(ui.element("status").textContent, /fixture read denied/);
  assert.equal(ui.element("stop").disabled, true);
  assert.equal(ui.element("run").disabled, false);
  assert.equal(worker.terminations, 0);
  assert.equal(worker.messages.filter((message) => message.type === "transcribe").length, 0);
  const staleRead = deferred();
  await ui.choose(file("late-failure.wav", [], () => staleRead.promise));
  const oldClick = ui.click("run");
  await ui.click("stop");
  await ui.choose(file("readable.wav"));
  await ui.click("run");
  assert.ok(ui.request(worker));
  const currentStatus = ui.element("status").textContent;
  staleRead.reject(new Error("stopped operation failed too late"));
  await assert.doesNotReject(oldClick);
  assert.equal(ui.element("status").textContent, currentStatus);
  assert.equal(ui.element("run").disabled, true);
  assert.equal(ui.element("stop").disabled, false);
});

test("worker failure recovers actual partial output and offers a cached-model retry", async () => {
  const ui = await application();
  const { worker, request } = await running(ui, file("interrupted.wav"));
  partial(ui, worker, request, "Keep these received words.");
  worker.fail("fixture worker crash");
  assert.equal(worker.terminations, 1);
  assert.equal(ui.workers.length, 2);
  assert.equal(ui.element("stop").disabled, true);
  assert.equal(ui.element("run").disabled, true);
  assert.match(ui.element("status").textContent, /fixture worker crash/);
  assert.match(ui.element("output").textContent, /Keep these received words\./);
  const exported = await ui.exported("md");
  assert.match(exported.text, /incomplete/i);
  assert.match(exported.text, /Keep these received words\./);
  assert.match(exported.name, /^interrupted\.wav/);
  ui.workers.at(-1).emit({ type: "booted", version: "fixture", lane: "serial" });
  assert.equal(ui.element("load-models").disabled, false);
  assert.equal(ui.element("run").disabled, true);
});

test("a Whisper-only run skips optional downloads and exports complete source-time segments", async () => {
  const ui = await application();
  const worker = ui.workers[0];
  worker.emit({ type: "booted", version: "fixture", lane: "serial" });
  for (const id of ["diarize", "clean-audio"]) {
    ui.element(id).checked = false;
    await ui.element(id).emit("change");
  }
  await ui.click("load-models");
  assert.match(ui.element("selection-size").textContent, /874 MB/);
  await ui.click("consent-yes");
  assert.deepEqual(worker.messages.at(-1), { type: "load-models", diarize: false, denoise: false });
  worker.emit({ type: "ready", version: "fixture", sortformerReady: false, denoiserReady: false });
  await ui.choose(file("interview.wav"));
  await ui.click("run");
  const request = ui.request();
  assert.equal(request.diarize, false);
  assert.equal(request.denoise, false);
  ui.reply(worker, request, {
    type: "result",
    result: {
      diarized: false, audio_sec: 15, dropped_windows: 0, turns: [], speaker_segments: [],
      segments: [{ start_sec: 10, end_sec: 15, text: "A complete answer." }],
    },
  });
  assert.match(ui.element("output").textContent, /00:10–00:15A complete answer/);
  assert.match(ui.element("result-meta").textContent, /speaker identification off/);
  for (const format of ["md", "html"]) {
    const { text, name } = await ui.exported(format);
    assert.match(text, /00:10–00:15/);
    assert.match(text, /A complete answer/);
    assert.doesNotMatch(text, /UNKNOWN|Sortformer|incomplete/i);
    assert.doesNotMatch(name, /incomplete/);
  }

  ui.element("diarize").checked = true;
  await ui.element("diarize").emit("change");
  assert.equal(ui.element("run").disabled, true);
  await ui.click("load-models");
  await ui.click("consent-yes");
  worker.emit({ type: "error", command: "load-models", message: "Sortformer storage quota exceeded" });
  ui.element("diarize").checked = false;
  await ui.element("diarize").emit("change");
  assert.equal(ui.element("run").disabled, false, "Whisper survives an optional model failure");
  assert.match(ui.element("output").textContent, /A complete answer/);
});

test("a speaker-stage failure preserves the final ASR result and its warning in both exports", async () => {
  const ui = await application();
  const { worker, request } = await running(ui);
  partial(ui, worker, request, "Earlier provisional text.");
  ui.reply(worker, request, {
    type: "result",
    result: {
      diarized: false, diarization_error: "capacity < input duration", audio_sec: 130,
      segments: [{ start_sec: 125, end_sec: 130, text: "The authoritative last window." }],
      speaker_segments: [], turns: [], dropped_windows: 1,
    },
  });
  assert.equal(worker.terminations, 0);
  assert.equal(ui.element("run").disabled, false);
  assert.match(ui.element("status").textContent, /Transcription finished/);
  assert.match(ui.element("result-notice").textContent, /capacity < input duration/);
  assert.equal(ui.element("result-notice").hidden, false);
  assert.doesNotMatch(ui.element("result-meta").textContent, /identification off/);
  for (const format of ["md", "html"]) {
    const { text, name } = await ui.exported(format);
    assert.match(text, /02:05–02:10/);
    assert.match(text, /authoritative last window/);
    assert.match(text, /Speaker identification failed/);
    assert.match(text, /1 window\(s\) dropped/);
    assert.doesNotMatch(text, /Earlier provisional text|UNKNOWN|SPEAKER_00|\+ Sortformer/);
    assert.doesNotMatch(name, /incomplete/);
    if (format === "html") assert.match(text, /capacity &lt; input duration/);
  }

  // A blocked OPFS clear leaves the usable worker and result in place.
  await ui.click("clear-cache");
  worker.emit({ type: "error", command: "clear-cache", message: "Storage locked" });
  assert.match(ui.element("status").textContent, /Storage locked/);
  assert.equal(worker.terminations, 0);
  assert.equal(ui.element("run").disabled, false);
  await ui.click("clear-cache");
  worker.emit({ type: "cache-cleared" });
  assert.equal(worker.terminations, 1, "release the model heap");
  assert.equal(ui.element("run").disabled, true);
  ui.workers.at(-1).emit({ type: "booted", version: "fixture", lane: "serial" });
  assert.match(ui.element("status").textContent, /Cache cleared/);
  assert.equal(ui.element("load-models").disabled, false);
  assert.match(ui.element("output").textContent, /authoritative last window/);
});

async function waitUntil(predicate, description) {
  for (let turns = 0; turns < 50 && !predicate(); turns += 1) await nextTurn();
  assert.ok(predicate(), description);
}

test("actual worker serializes loading and carries each operation ID through callbacks, errors, and retry", async () => {
  const messages = [];
  const modelLoads = [];
  const gate = deferred();
  let tick = 1_000;
  const workerURL = new URL("../engine-worker.js", import.meta.url);
  const self = {
    postMessage: (message) => messages.push(structuredClone(message)),
    crossOriginIsolated: false,
    navigator: { userAgent: "Model-free lifecycle fixture", hardwareConcurrency: 1 },
    location: { href: workerURL.href },
  };
  const context = vm.createContext({
    self,
    console,
    URL,
    Blob,
    performance: { now: () => tick++ },
    SharedArrayBuffer: undefined,
  });

  // These are explicit WASM/OPFS-loader substitutes. All message routing,
  // command sequencing, hook forwarding, and error handling remain the
  // production engine-worker.js code evaluated below.
  const wasmBoundary = {
    default: async () => {},
    set_now_micros: () => {},
    version: () => "fixture",
    load_whisper_streamed() {
      context.__fwStage("fixture:model-load");
      return JSON.stringify({ multilingual: true });
    },
    load_sortformer: () => JSON.stringify({ speaker_lanes: 4 }),
    load_denoiser: () => {},
    decode_audio(_bytes, _extension, denoise) {
      context.__fwStage("audio:decode");
      return JSON.stringify({ audio_sec: 12, skipped_leading_sec: 2, denoised: denoise });
    },
    run_prepared_transcript(prompt, language, vocabulary) {
      assert.equal(vocabulary, "Clermont-Ferrand");
      assert.equal(prompt, "Vocabulary");
      assert.equal(language, "fr");
      return JSON.stringify({ audio_sec: 14, diarized: false, segments: [], speaker_segments: [], turns: [] });
    },
    run_prepared(prompt, _language, recoverDiarization, vocabulary) {
      assert.equal(vocabulary, prompt === "first operation" ? "Edelweiß" : undefined);
      assert.equal(recoverDiarization, true, "the page requests recovery after a completed decode");
      context.__fwStage("whisper:decode");
      context.__fwSegments(JSON.stringify([{ start_sec: 0, end_sec: 1, text: prompt, speaker: null }]));
      context.__fwSpan("encoder_window", 5);
      context.__fwSpan("sortformer_tick", 256);
      if (prompt === "fail this operation") throw new Error("fixture decode failure");
      return JSON.stringify(result(prompt));
    },
  };
  const loaderBoundary = {
    decodeRecording: (await import("../loader.js")).decodeRecording,
    bufferedModelReader: (await import("../loader.js")).bufferedModelReader,
    async ensureModel(model, onProgress) {
      modelLoads.push(model);
      onProgress({ file: model, loaded: 1, total: 1, phase: "verified" });
      if (model === "whisper") await gate.promise;
      return {
        async getFileHandle() {
          return {
            async createSyncAccessHandle() {
              return { read: (bytes) => bytes.length, close() {} };
            },
            getFile: async () => new Blob(["fixture weights; never interpreted"]),
          };
        },
      };
    },
    clearModels: async () => {},
  };
  function boundaryModule(values, identifier) {
    return new vm.SyntheticModule(Object.keys(values), function initialize() {
      for (const [name, value] of Object.entries(values)) this.setExport(name, value);
    }, { context, identifier });
  }
  const wasm = boundaryModule(wasmBoundary, "fixture:wasm-boundary");
  const loader = boundaryModule(loaderBoundary, "fixture:loader-boundary");
  const manifest = new vm.SourceTextModule(readFileSync(MANIFEST_URL, "utf8"), {
    context,
    identifier: MANIFEST_URL.href,
  });
  for (const module of [wasm, loader, manifest]) {
    await module.link(() => { throw new Error("unexpected dependency of fixture module"); });
    await module.evaluate();
  }
  const worker = new vm.SourceTextModule(readFileSync(workerURL, "utf8"), {
    context,
    identifier: workerURL.href,
    importModuleDynamically(specifier) {
      const path = new URL(specifier, workerURL).pathname;
      if (path.endsWith("/pkg/fw_wasm.js")) return wasm;
      if (path.endsWith("/loader.js")) return loader;
      if (path.endsWith("/model-manifest.js")) return manifest;
      throw new Error(`unexpected worker import: ${specifier}`);
    },
  });
  await worker.link(() => { throw new Error("unexpected static worker import"); });
  await worker.evaluate();
  await waitUntil(() => messages.some((message) => message.type === "booted"), "worker boots");

  self.onmessage({ data: { type: "load-models" } });
  await waitUntil(() => modelLoads.includes("whisper"), "first model load reaches the gate");
  for (const [operationId, prompt] of [
    [101, "first operation"],
    [102, "fail this operation"],
    [103, "third operation"],
  ]) {
    self.onmessage({ data: {
      type: "transcribe", operationId, prompt, language: "en", denoise: false,
      vocabulary: operationId === 101 ? "Edelweiß" : undefined,
      audio: Uint8Array.from([1, 2]).buffer, ext: "wav",
    } });
  }
  await nextTurn();
  assert.equal(
    messages.filter((message) => message.type === "result" || message.type === "error").length,
    0,
    "queued transcription must wait for the asynchronous model load",
  );
  gate.resolve();
  await waitUntil(
    () => messages.filter((message) => message.type === "result" || message.type === "error").length === 3,
    "every queued operation reaches its own terminal response",
  );
  const terminal = messages.filter((message) => message.type === "result" || message.type === "error");
  assert.deepEqual(terminal.map(({ type, operationId }) => [type, operationId]), [
    ["result", 101], ["error", 102], ["result", 103],
  ]);
  assert.match(terminal[1].message, /fixture decode failure/);
  const modelStage = messages.find((message) => message.stage === "fixture:model-load");
  assert.ok(modelStage.operationId == null, "model progress is outside any transcription");
  const runMessages = messages.filter((message) =>
    ["audio-meta", "partial-segments", "span", "result", "error"].includes(message.type) ||
    (message.type === "stage" && message.stage !== "fixture:model-load")
  );
  let lastOperationId = 101;
  for (const message of runMessages) {
    assert.ok([101, 102, 103].includes(message.operationId), `${message.type} needs its operation ID`);
    assert.ok(message.operationId >= lastOperationId, "queued runs must not interleave callbacks");
    lastOperationId = message.operationId;
  }
  for (const operationId of [101, 102, 103]) {
    const types = runMessages.filter((message) => message.operationId === operationId).map((message) => message.type);
    for (const expected of ["stage", "audio-meta", "partial-segments", "span"]) {
      assert.ok(types.includes(expected), `operation ${operationId} carries ${expected}`);
    }
  }

  self.onmessage({ data: { type: "clear-cache" } });
  self.onmessage({ data: { type: "load-models", diarize: false, denoise: false } });
  const send = (operationId, diarize, denoise) => self.onmessage({ data: {
    type: "transcribe", operationId, prompt: "Vocabulary", language: "fr", vocabulary: "Clermont-Ferrand", diarize, denoise,
    audio: new ArrayBuffer(1), ext: "wav",
  } });
  send(104, false, false);
  send(105, true, false);
  send(106, false, true);
  await waitUntil(() => messages.some((m) => m.operationId === 106 && m.type === "error"), "selected model checks");
  assert.deepEqual(modelLoads, ["whisper", "sortformer", "denoiser", "whisper"]);
  assert.equal(messages.find((m) => m.operationId === 104 && m.type === "result").result.diarized, false);
  assert.equal(messages.find((m) => m.operationId === 104 && m.type === "audio-meta").denoised, false);
  assert.match(messages.find((m) => m.operationId === 105 && m.type === "error").message, /not loaded/);
  self.onmessage({ data: { type: "load-models", diarize: false, denoise: true } });
  send(107, false, true);
  await waitUntil(() => messages.some((m) => m.operationId === 107 && m.type === "result"), "optional denoiser loads");
  assert.deepEqual(modelLoads.slice(3), ["whisper", "denoiser"]);
  assert.equal(messages.find((m) => m.operationId === 107 && m.type === "audio-meta").denoised, true);
});


test("microphone recording uses the file transcription path and fences other input", async () => {
  const ui = await application();
  ui.ready();
  await ui.choose(file("previous.wav"));
  await ui.click("record");
  assert.equal(ui.element("run").disabled, true);
  assert.equal(ui.element("file-input").disabled, true);
  assert.equal(ui.element("clear-cache").disabled, true);
  await ui.choose(file("dropped-during-capture.wav"));
  assert.match(ui.element("drop-hint").textContent, /previous.wav/);
  assert.equal(ui.element("record-stop").disabled, false);
  ui.audio.nodes[0].feed([1, -1, 0.5]);
  await ui.click("record-stop");
  await waitUntil(() => ui.element("drop-hint").textContent.startsWith("microphone-"), "WAV must become the selected input");
  assert.equal(ui.audio.tracks[0].readyState, "ended");
  assert.equal(ui.element("run").disabled, false);
  assert.equal(ui.element("record-cancel").hidden, true);
  await ui.click("run");
  const request = ui.request();
  assert.equal(request.ext, "wav");
  const bytes = new DataView(request.audio);
  assert.equal(bytes.getUint32(24, true), 48_000);
  assert.equal(bytes.getUint32(40, true), 6);
  assert.equal(bytes.getInt16(44, true), 32767);
  assert.equal(bytes.getInt16(46, true), -32768);
  assert.equal(ui.element("record").disabled, true);
  await ui.element("record").emit("click");
  assert.equal(ui.audio.requests.length, 1, "inference must not start another microphone session");
  ui.reply(ui.workers[0], request, { type: "result", result: result("Recorded speech."), wall_ms: 10 });
  assert.match(ui.element("output").textContent, /Recorded speech/);
  const exported = await ui.exported("md");
  assert.match(exported.name, /^microphone-.*\.wav\.transcript\.md$/);
});

test("cancelled microphone permission cannot replace a later file run", async () => {
  const ui = await application({ pendingPermission: true });
  ui.ready();
  await ui.choose(file("meeting.wav"));
  const pendingStart = ui.click("record");
  assert.equal(ui.element("record-stop").disabled, true);
  await ui.click("record-cancel");
  await ui.click("run");
  const request = ui.request();
  const activeStatus = ui.element("status").textContent;
  ui.audio.requests[0].resolve(ui.audio.requests[0].stream);
  await pendingStart;
  assert.equal(ui.audio.tracks[0].readyState, "ended");
  assert.equal(ui.audio.nodes.length, 0);
  assert.equal(ui.element("status").textContent, activeStatus);
  assert.match(ui.element("drop-hint").textContent, /meeting.wav/);
  assert.equal(ui.element("run").disabled, true);
  ui.reply(ui.workers[0], request, { type: "result", result: result("The selected file."), wall_ms: 10 });
  assert.match(ui.element("output").textContent, /The selected file/);
});

test("cancel and page exit discard the recording without replacing a transcript", async () => {
  const ui = await application();
  const { worker, request } = await running(ui);
  ui.reply(worker, request, { type: "result", result: result("Keep this result."), wall_ms: 10 });
  const original = await ui.exported("md");
  await ui.click("record");
  ui.audio.nodes[0].feed([0.5]);
  await ui.click("record-cancel");
  assert.equal(ui.audio.tracks[0].readyState, "ended");
  assert.deepEqual(await ui.exported("md"), original);
  await ui.click("record");
  ui.leave();
  assert.equal(ui.audio.tracks[1].readyState, "ended");
  assert.equal(ui.element("record-cancel").hidden, true);
  assert.deepEqual(await ui.exported("md"), original);
});

test("denied permission has an actionable status and leaves file input usable", async () => {
  const ui = await application({ pendingPermission: true });
  ui.ready();
  const pendingStart = ui.click("record");
  ui.audio.requests[0].reject(new DOMException("denied", "NotAllowedError"));
  await pendingStart;
  assert.match(ui.element("record-status").textContent, /site settings/);
  assert.equal(ui.element("file-input").disabled, false);
  assert.equal(ui.element("record").disabled, false);
  assert.equal(ui.audio.contexts[0].closes, 1);
});

test("multiple recordings share the worker and settings, and reviewed outputs stay independent", async () => {
  const ui = await application();
  ui.ready();
  const worker = ui.workers[0], picker = ui.element("file-input");
  const list = ui.element("batch-list");
  picker.files = [file("same.wav", [1]), file("damaged.wav", [2]), file("same.wav", [3])];
  await picker.emit("change");
  ui.element("language").value = "fr";
  await ui.click("run");
  const first = ui.request(worker);
  assert.deepEqual([...new Uint8Array(first.audio)], [1]);
  assert.equal(ui.element("batch-clear").disabled, true);
  ui.element("language").value = "de";
  ui.reply(worker, first, { type: "result", result: result("First words.") });
  // A mock native codec rejection applies only to the second input.
  await waitUntil(() => list.children[2].textContent.includes("Processing") ||
    worker.messages.filter(m => m.type === "transcribe").length === 2, "next recording");
  const second = ui.request(worker);
  if (new Uint8Array(second.audio)[0] === 2) {
    ui.reply(worker, second, { type: "error", message: "Unsupported audio", invalidAudio: true });
  }
  await waitUntil(() => new Uint8Array(ui.request(worker).audio)[0] === 3, "last recording");
  const third = ui.request(worker);
  assert.equal(third.language, "fr");
  assert.match(list.children[1].textContent, /Interrupted/);
  ui.reply(worker, first, { type: "result", result: result("Stale words.") });
  ui.reply(worker, third, { type: "result", result: result("Third words.") });
  assert.equal(worker.terminations, 0);
  assert.equal(ui.element("run").disabled, true);
  async function open(index) {
    list.value = String(index);
    await list.emit("change");
    await ui.click("batch-open");
  }
  await open(0);
  const panel = ui.element("transcript-editor");
  panel.open = true;
  await panel.emit("toggle");
  ui.element("edit-words").value = "Reviewed first.";
  await ui.click("edit-apply");
  await open(2);
  assert.match((await ui.exported("md")).text, /Third words/);
  await open(0);
  assert.match((await ui.exported("md")).text, /Reviewed first/);
  assert.doesNotMatch((await ui.exported("srt")).text, /Third|Stale/);
  const archive = JSON.parse((await ui.exported("batch")).text);
  assert.equal(archive.schema, "franken_whisper.browser_batch.v1");
  assert.deepEqual(archive.recordings.map(row => [row.index, row.file_name]),
    [[1, "same.wav"], [2, "damaged.wav"], [3, "same.wav"]]);
  assert.equal(archive.recordings[0].transcript.segments[0].text, "Reviewed first.");
  assert.equal(archive.recordings[0].transcript.segments[0].original_text, "First words.");
  assert.equal(archive.recordings[1].transcript, null);
  assert.match(archive.recordings[1].error, /Unsupported audio/);
  assert.equal(archive.recordings[2].transcript.segments[0].text, "Third words.");
  assert.equal(ui.workers.length, 1);
});

test("stopping a batch retains its partial recording and permits continuing after model reload", async () => {
  const ui = await application();
  ui.ready();
  const worker = ui.workers[0], picker = ui.element("file-input");
  picker.files = [file("first.wav", [4]), file("next.wav", [5])];
  await picker.emit("change");
  await ui.click("run");
  const request = ui.request(worker);
  partial(ui, worker, request, "Prefix from first.");
  await ui.click("stop");
  assert.match(ui.element("batch-list").children[0].textContent, /Incomplete/);
  assert.match(ui.element("batch-list").children[1].textContent, /Queued/);
  assert.equal(ui.element("run").disabled, true);
  assert.equal(ui.workers.length, 2);
  const replacement = ui.workers[1];
  ui.ready(replacement);
  await ui.click("run");
  const next = ui.request(replacement);
  assert.deepEqual([...new Uint8Array(next.audio)], [5]);
  ui.reply(replacement, next, { type: "result", result: result("Second recording.") });
  ui.element("batch-list").value = "0";
  await ui.element("batch-list").emit("change");
  await ui.click("batch-open");
  assert.match((await ui.exported("md")).text, /Prefix from first/);
  const archive = JSON.parse((await ui.exported("batch")).text);
  assert.equal(archive.recordings[0].transcript.complete, false);
  assert.match(archive.recordings[0].transcript.incomplete_reason, /Stopped/);
  assert.equal(archive.recordings[0].transcript.segments[0].text, "Prefix from first.");
  await ui.click("batch-retry");
  assert.match(ui.element("batch-list").children[0].textContent, /Queued/);
  await ui.click("run");
  assert.deepEqual([...new Uint8Array(ui.request(replacement).audio)], [4]);
});

test("batch retries preserve the furthest draft and its file until a complete result supersedes it", async () => {
  const ui = await application();
  ui.ready();
  const worker = ui.workers[0], picker = ui.element("file-input");
  picker.files = [file("same.wav", [1]), file("same.wav", [2])];
  await picker.emit("change");
  await ui.click("run");
  ui.reply(worker, ui.request(worker), { type: "result", result: result("Other recording.") });
  await waitUntil(() => new Uint8Array(ui.request(worker).audio)[0] === 2, "second recording");

  function preview(offset, end, text) {
    const request = ui.request(worker);
    ui.reply(worker, request, { type: "audio-meta", audio_sec: 60, skipped_leading_sec: offset });
    ui.reply(worker, request, { type: "partial-segments", segments: [
      { start_sec: 0, end_sec: end, text, speaker: null, confidence: 0.8 },
    ] });
  }
  function fail(reason) {
    ui.reply(worker, ui.request(worker), { type: "error", message: reason, invalidAudio: true });
  }
  async function retry(lastError) {
    await ui.click("batch-retry");
    assert.equal(ui.element("batch-retry").disabled, true);
    const queued = JSON.parse((await ui.exported("batch")).text).recordings[1];
    assert.equal(queued.status, "queued");
    assert.match(queued.error, lastError);
    await ui.click("run");
    assert.deepEqual([...new Uint8Array(ui.request(worker).audio)], [2]);
  }
  async function checkDraft(text, reason, latestError) {
    const recordings = JSON.parse((await ui.exported("batch")).text).recordings;
    assert.equal(recordings[0].transcript.segments[0].text, "Other recording.");
    const current = recordings[1];
    assert.equal(current.status, "incomplete");
    assert.match(current.error, latestError);
    assert.match(current.transcript.incomplete_reason, reason);
    assert.equal(current.transcript.segments[0].text, text);
    assert.ok((await ui.exported("md")).text.includes(text));
  }
  preview(20, 4, "Original draft.");
  fail("Initial failure");
  await retry(/Initial failure/);
  preview(0, 16, "Shorter draft.");
  fail("Shorter retry failed");
  await checkDraft("Original draft.", /Initial failure/, /Shorter retry failed/);
  await retry(/Shorter retry failed/);
  fail("No audio from retry");
  await checkDraft("Original draft.", /Initial failure/, /No audio from retry/);
  await retry(/No audio from retry/);
  preview(0, 24, "Equal draft.");
  fail("Equal retry failed");
  await checkDraft("Original draft.", /Initial failure/, /Equal retry failed/);
  await retry(/Equal retry failed/);
  preview(0, 26, "More recovered words.");
  fail("Later failure");
  await checkDraft("More recovered words.", /Later failure/, /Later failure/);
  await retry(/Later failure/);
  ui.reply(worker, ui.request(worker), { type: "result", result: result("Final words.") });
  const final = JSON.parse((await ui.exported("batch")).text).recordings[1];
  assert.equal(final.status, "complete");
  assert.equal(final.error, null);
  assert.equal(final.transcript.complete, true);
  assert.equal(final.transcript.segments[0].text, "Final words.");
});
