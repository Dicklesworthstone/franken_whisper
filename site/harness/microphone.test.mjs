import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { setImmediate as nextTurn } from "node:timers/promises";
import vm from "node:vm";
import { microphoneFixture } from "./microphone-fixture.mjs";

async function recorder(options = {}) {
  const audio = microphoneFixture(options);
  const timers = new Map();
  const context = vm.createContext({
    ...audio.globals, URL, Blob,
    setTimeout(fn, ms) { const id = Symbol(); timers.set(id, { fn, ms }); return id; },
    clearTimeout(id) { timers.delete(id); },
  });
  const url = new URL("../microphone.js", import.meta.url);
  const module = new vm.SourceTextModule(readFileSync(url, "utf8"), {
    context, identifier: url.href, initializeImportMeta: (meta) => { meta.url = url.href; },
  });
  const inputURL = new URL("../audio-input.js", import.meta.url);
  const input = new vm.SourceTextModule(readFileSync(inputURL, "utf8"), { context });
  await module.link((specifier) => {
    assert.equal(new URL(specifier, url).pathname, inputURL.pathname);
    return input;
  });
  await module.evaluate();
  const progress = [], completions = [], errors = [];
  const capture = new module.namespace.MicrophoneRecorder({
    onProgress: (value) => progress.push(value),
    onComplete: (value) => completions.push(value),
    onError: (value) => errors.push(value),
  });
  return { capture, progress, completions, errors, audio, timers };
}

async function flush() { await nextTurn(); }

function assertReleased(r) {
  assert.ok(r.audio.tracks.every((track) => track.stops > 0));
  assert.ok(r.audio.contexts.every((context) => context.closes === 1));
  assert.ok(r.audio.nodes.every((node) => node.port.closed && node.disconnected));
  assert.equal(r.timers.size, 0);
}

test("microphone produces PCM16 WAV at the actual device rate and releases capture", async () => {
  const r = await recorder();
  await r.capture.start();
  r.audio.nodes[0].feed([1, -1, NaN, 0.5]);
  r.capture.stop();
  await flush();
  assert.equal(r.errors.length, 0);
  assert.equal(r.completions.length, 1);
  const { file, seconds, reason } = r.completions[0];
  const bytes = await file.arrayBuffer();
  const view = new DataView(bytes);
  assert.match(file.name, /^microphone-.+\.wav$/);
  assert.equal(file.type, "audio/wav");
  assert.equal(file.size, 52);
  assert.equal(Buffer.from(bytes).toString("ascii", 0, 4), "RIFF");
  assert.equal(Buffer.from(bytes).toString("ascii", 8, 16), "WAVEfmt ");
  assert.equal(Buffer.from(bytes).toString("ascii", 36, 40), "data");
  assert.equal(view.getUint32(4, true), bytes.byteLength - 8);
  assert.equal(view.getUint16(20, true), 1);
  assert.equal(view.getUint16(22, true), 1);
  assert.equal(view.getUint32(24, true), 48_000);
  assert.equal(view.getUint32(28, true), 96_000);
  assert.equal(view.getUint16(32, true), 2);
  assert.equal(view.getUint16(34, true), 16);
  assert.equal(view.getUint32(40, true), 8);
  assert.deepEqual([0, 1, 2, 3].map((i) => view.getInt16(44 + i * 2, true)), [32767, -32768, 0, 16384]);
  assert.equal(seconds, 4 / 48_000);
  assert.equal(reason, "stopped");
  assertReleased(r);
  r.capture.cancel();
  assertReleased(r);
});

test("worklet downmixes, reports real levels and stops exactly at its bounded buffer", async () => {
  const audio = microphoneFixture({ sampleRate: 10 });
  const messages = [];
  const processor = audio.processor({ maxFrames: 4, packetFrames: 3 }, (m) => messages.push(m));
  assert.equal(processor.process([[Float32Array.of(1, 1, NaN, -3, 1), Float32Array.of(-1, 1, 1, -3, 1)]]), false);
  await flush();
  const progress = messages.find((m) => m.type === "progress");
  assert.equal(progress.frames, 4);
  assert.equal(progress.level, 0.75);
  const complete = messages.find((m) => m.type === "complete");
  assert.equal(complete.reason, "limit");
  assert.equal(complete.frames, 4);
  const packets = messages.filter((m) => m.type === "pcm");
  assert.deepEqual(packets.map((m) => m.startFrame), [0, 3]);
  assert.deepEqual(packets.map((m) => m.samples.byteLength), [6, 2]);
  assert.equal(messages.at(-1), complete);
  const pcm = Buffer.concat(packets.map((m) => Buffer.from(m.samples)));
  assert.deepEqual([0, 1, 2, 3].map((i) => pcm.readInt16LE(i * 2)), [0, 32767, 16384, -32768]);
  assert.equal(processor.process([[Float32Array.of(1)]]), false);
  processor.port.onmessage({ data: { type: "stop" } });
  await flush();
  assert.equal(messages.filter((m) => m.type === "complete").length, 1);
});

test("cancel during permission prompt stops tracks when the grant arrives", async () => {
  const r = await recorder({ pendingPermission: true });
  const started = r.capture.start();
  r.capture.cancel();
  r.audio.requests[0].resolve(r.audio.requests[0].stream);
  assert.equal(await started, false);
  assert.equal(r.completions.length, 0);
  assert.equal(r.errors.length, 0);
  assertReleased(r);
});

test("worklet load failure releases an already granted or later granted microphone", async () => {
  for (const pendingPermission of [false, true]) {
    const r = await recorder({ pendingPermission, moduleError: new Error("worklet unavailable") });
    await assert.rejects(r.capture.start(), /worklet unavailable/);
    if (pendingPermission) r.audio.requests[0].resolve(r.audio.requests[0].stream);
    await flush();
    assertReleased(r);
  }
});

test("permission denial closes the resumed audio context and can be retried", async () => {
  const r = await recorder({ pendingPermission: true });
  const started = r.capture.start();
  r.audio.requests[0].reject(new DOMException("denied", "NotAllowedError"));
  await assert.rejects(started, { name: "NotAllowedError" });
  // This fixture allocates its would-be track before permission. The browser
  // never exposes a track on denial; only its context must be released.
  assert.equal(r.audio.contexts[0].closes, 1);
  assert.equal(r.timers.size, 0);
});

test("cancel discards delivered packets and suppresses a queued completion", async () => {
  const r = await recorder();
  await r.capture.start();
  r.audio.nodes[0].feed(new Float32Array(2049).fill(0.5));
  await flush();
  assert.equal(r.capture.frames, 2048);
  r.capture.stop();
  r.capture.cancel();
  await flush();
  assert.equal(r.completions.length, 0);
  assert.equal(r.errors.length, 0);
  assertReleased(r);
});

test("microphone disconnection preserves the captured prefix and marks interruption", async () => {
  const r = await recorder();
  await r.capture.start();
  r.audio.nodes[0].feed([0.5, -0.5]);
  r.audio.tracks[0].emit("ended");
  await flush();
  assert.equal(r.completions[0].reason, "interrupted");
  assert.equal(r.completions[0].file.size, 48);
  assertReleased(r);
});

test("recording cap is both frame-bounded and wall-clock-bounded", async () => {
  const r = await recorder({ sampleRate: 192_000 });
  await r.capture.start();
  assert.equal(r.audio.nodes[0].processor.maxFrames, 32 * 1024 * 1024 / 2);
  assert.equal(r.audio.nodes[0].processor.packetBytes, 4096);
  r.audio.nodes[0].feed([0.5]);
  assert.equal(r.timers.size, 1);
  const timer = [...r.timers.values()][0];
  assert.equal(timer.ms, (32 * 1024 * 1024 / 2 / 192_000) * 1000);
  timer.fn();
  await flush();
  assert.equal(r.completions[0].reason, "limit");
  assertReleased(r);
});

test("a nonresponsive worklet with no delivered audio releases the microphone with a visible failure", async () => {
  const r = await recorder();
  await r.capture.start();
  r.audio.nodes[0].processor.port.onmessage = null;
  r.capture.stop();
  [...r.timers.values()].find((timer) => timer.ms === 5000).fn();
  await flush();
  assert.equal(r.completions.length, 0);
  assert.match(r.errors[0].message, /could not finish/);
  assertReleased(r);
});

test("empty capture fails without selecting an empty WAV", async () => {
  const r = await recorder();
  await r.capture.start();
  r.capture.stop();
  await flush();
  assert.equal(r.completions.length, 0);
  assert.match(r.errors[0].message, /No microphone audio/);
  assertReleased(r);
});


test("unsupported 16 kHz context falls back to the device rate", async () => {
  const r = await recorder({ sampleRate: 44_100, rejectRequestedRate: true });
  await r.capture.start();
  r.audio.nodes[0].feed([0.5]);
  r.capture.stop();
  await flush();
  const bytes = await r.completions[0].file.arrayBuffer();
  assert.equal(new DataView(bytes).getUint32(24, true), 44_100);
  assertReleased(r);
});

test("context-close rejection preserves the captured WAV and stops hardware", async () => {
  const r = await recorder({ closeError: new Error("context already closed") });
  await r.capture.start();
  r.audio.nodes[0].feed([0.5]);
  r.capture.stop();
  await flush();
  assert.equal(r.completions.length, 1);
  assert.equal(r.errors.length, 0);
  assertReleased(r);
});

// Two full PCM packets plus an unfinished tail across irregular render quanta.
const fullFrames = 2 * 2048;
const totalFrames = fullFrames + 37;
const levels = [-1, -0.5, 0, 0.5, 1];
const pcmCodes = [-32768, -16384, 0, 16384, 32767];

async function feedPackets(r) {
  const samples = Float32Array.from({ length: totalFrames }, (_, i) => levels[i % levels.length]);
  for (let i = 0; i < samples.length; i += 127) {
    r.audio.nodes[0].feed(samples.subarray(i, i + 127));
  }
  await flush();
}

async function assertWave(r, frames, reason) {
  assert.equal(r.errors.length, 0);
  assert.equal(r.completions.length, 1);
  const result = r.completions[0];
  assert.equal(result.reason, reason);
  assert.equal(result.seconds, frames / 48_000);
  const bytes = Buffer.from(await result.file.arrayBuffer());
  assert.equal(bytes.byteLength, 44 + 2 * frames);
  assert.equal(bytes.readUInt32LE(4), bytes.byteLength - 8);
  assert.equal(bytes.readUInt32LE(40), 2 * frames);
  const expected = Buffer.alloc(frames * 2);
  for (let i = 0; i < frames; i++) expected.writeInt16LE(pcmCodes[i % pcmCodes.length], i * 2);
  assert.deepEqual(bytes.subarray(44), expected);
  assertReleased(r);
}

test("normal Stop assembles all PCM packets and the final fragment byte-exactly", async () => {
  const r = await recorder();
  await r.capture.start();
  await feedPackets(r);
  r.capture.stop();
  await flush();
  await assertWave(r, totalFrames, "stopped");
});

test("processor death preserves the delivered prefix once", async () => {
  const r = await recorder();
  await r.capture.start();
  await feedPackets(r);
  const lostProcessor = r.audio.nodes[0].onprocessorerror;
  lostProcessor();
  lostProcessor();
  await assertWave(r, fullFrames, "interrupted");
});

test("flush timeout returns the delivered prefix even after Stop", async () => {
  const r = await recorder();
  await r.capture.start();
  await feedPackets(r);
  r.audio.nodes[0].processor.port.onmessage = null;
  r.capture.stop();
  [...r.timers.values()].find((timer) => timer.ms === 5000).fn();
  await flush();
  await assertWave(r, fullFrames, "interrupted");
});

test("a missing or invalid packet can only finalize the contiguous prefix", async () => {
  for (const message of [
    { type: "pcm", startFrame: fullFrames + 1, samples: new ArrayBuffer(2) },
    { type: "pcm", startFrame: fullFrames, samples: new ArrayBuffer(4098) },
    { type: "pcm", startFrame: fullFrames, samples: new ArrayBuffer(3) },
    { type: "complete", frames: totalFrames, reason: "stopped" },
  ]) {
    const r = await recorder();
    await r.capture.start();
    await feedPackets(r);
    r.audio.nodes[0].port.onmessage({ data: message });
    await assertWave(r, fullFrames, "interrupted");
  }
});

test("processor death before the first packet reports an error without an empty WAV", async () => {
  const r = await recorder();
  await r.capture.start();
  r.audio.nodes[0].feed([0.5]);
  r.audio.nodes[0].onprocessorerror();
  assert.equal(r.completions.length, 0);
  assert.match(r.errors[0].message, /processor stopped/);
  assertReleased(r);
});

test("live snapshots can span packet boundaries without consuming the final WAV", async () => {
  const r = await recorder();
  await r.capture.start();
  const node = r.audio.nodes[0];
  for (let i = 0; i < 32; i++) node.feed(new Float32Array(128).fill(i < 16 ? 1 : -1));
  await flush();
  const snapshot = new DataView(await r.capture.wavBetween(2047, 2050).arrayBuffer());
  assert.equal(snapshot.getUint32(40, true), 6);
  assert.deepEqual([44, 46, 48].map(index => snapshot.getInt16(index, true)), [32767, -32768, -32768]);
  r.capture.stop();
  await flush();
  assert.equal(r.completions[0].file.size, 44 + 4096 * 2);
});
