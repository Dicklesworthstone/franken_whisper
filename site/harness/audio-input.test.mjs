import assert from "node:assert/strict";
import test from "node:test";
import { readAudioInput } from "../audio-input.js";

test("native input bytes reach WASM unchanged", async () => {
  const file = new File([Uint8Array.of(4, 3)], "meeting.M4A", { type: "audio/mp4" });
  const input = await readAudioInput(file, () => true);
  assert.equal(input.ext, "m4a");
  assert.deepEqual([...new Uint8Array(input.buf)], [4, 3]);
});

test("voice notes become mono PCM with their decoded rate and duration", async (t) => {
  t.after(() => { delete globalThis.OfflineAudioContext; });
  globalThis.OfflineAudioContext = class {
    constructor(channels, length, rate) { assert.deepEqual([channels, length, rate], [1, 1, 16000]); }
    async decodeAudioData() {
      return { length: 3, numberOfChannels: 2, sampleRate: 16000,
        getChannelData: (ch) => ch ? [-1, 1, 1] : [-1, -1, 0.5] };
    }
  };
  const file = new File(["bytes"], "untitled", { type: "audio/ogg; codecs=opus" });
  const { buf, ext } = await readAudioInput(file, () => true);
  assert.equal(ext, "wav");
  const view = new DataView(buf);
  assert.equal(view.getUint32(24, true), 16000);
  assert.equal(view.getUint32(40, true), 6);
  assert.equal(view.getUint16(22, true), 1);
  assert.deepEqual([44, 46, 48].map(i => view.getInt16(i, true)), [-32768, 0, 24575]);
  let checks = 0;
  assert.equal(await readAudioInput(file, () => ++checks === 1), null);
});

test("unsupported voice-note codecs produce an actionable file error", async (t) => {
  t.after(() => { delete globalThis.OfflineAudioContext; });
  globalThis.OfflineAudioContext = class { async decodeAudioData() { throw new Error("bad stream"); } };
  await assert.rejects(readAudioInput(new File(["bad"], "memo.opus"), () => true), /Could not decode memo.opus/);
});
