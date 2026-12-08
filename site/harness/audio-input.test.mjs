import assert from "node:assert/strict";
import test from "node:test";
import { readAudioInput } from "../audio-input.js";

// A first Ogg page is enough to exercise routing; the audio decoder itself
// is covered with real runtime-encoded recordings by portable_audio_decode.
function oggPage(packet, lacing = [packet.length]) {
  const bytes = new Uint8Array(27 + lacing.length + packet.length);
  bytes.set(new TextEncoder().encode("OggS"));
  bytes[5] = 2; // beginning of stream, no continued packet
  bytes[26] = lacing.length;
  bytes.set(lacing, 27);
  bytes.set(packet, 27 + lacing.length);
  return bytes;
}

function identification(signature, length) {
  const packet = new Uint8Array(length);
  packet.set(new TextEncoder().encode(signature));
  return oggPage(packet);
}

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
  const file = new File([identification("OpusHead", 19)], "untitled", { type: "audio/ogg; codecs=opus" });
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

test("FLAC and damaged native inputs reach Rust without a browser retry", async (t) => {
  t.after(() => { delete globalThis.OfflineAudioContext; });
  globalThis.OfflineAudioContext = class {
    constructor() { assert.fail("native files must not enter the browser decoder"); }
  };
  for (const [name, type, payload] of [
    ["meeting.FLAC", "audio/flac", "fLaCpayload"],
    ["untitled", "audio/x-flac", "fLaCpayload"],
    ["renamed.webm", "audio/webm", "fLaCpayload"],
    ["truncated.flac", "audio/flac", "fLaC"],
    ["damaged.wav", "audio/opus", "bad native input"],
    ["damaged.m4a", "audio/webm", "bad native input"],
  ]) {
    const file = new File([payload], name, { type });
    const input = await readAudioInput(file, () => true);
    assert.equal(new TextDecoder().decode(input.buf), payload, name);
    assert.equal(input.ext, name.split(".").pop().toLowerCase(), name);
  }
});

test("Ogg Vorbis is identified from its first packet and goes to Rust", async (t) => {
  t.after(() => { delete globalThis.OfflineAudioContext; });
  globalThis.OfflineAudioContext = class {
    constructor() { assert.fail("Vorbis must not depend on browser codec support"); }
  };
  const bytes = identification("\x01vorbis", 30);
  for (const [name, type] of [
    ["meeting.ogg", "audio/ogg"],
    ["meeting.oga", "application/ogg"],
    ["renamed.webm", "audio/webm"],
    ["renamed.opus", "audio/opus"],
    ["untitled", "audio/ogg; codecs=opus"],
  ]) {
    const input = await readAudioInput(new File([bytes], name, { type }), () => true);
    assert.deepEqual(new Uint8Array(input.buf), bytes, name);
  }
});

test("native recordings are routed from a bounded header without materializing the encoded file", async () => {
  const file = new File([new Uint8Array(250000)], "session.wav", { type: "audio/wav" });
  let largest = 0;
  file.arrayBuffer = () => assert.fail("native recording was read in full");
  file.slice = (start, end) => {
    largest = Math.max(largest, end - start);
    return Blob.prototype.slice.call(file, start, end);
  };
  assert.deepEqual(await readAudioInput(file, () => true, true), { file, ext: "wav" });
  assert.ok(largest <= 65307);
  assert.equal(await readAudioInput(file, () => false, true), null);
});

test("Ogg Opus and WebM retain browser decoding", async (t) => {
  t.after(() => { delete globalThis.OfflineAudioContext; });
  let calls = 0;
  globalThis.OfflineAudioContext = class {
    async decodeAudioData() {
      calls++;
      return { length: 2, numberOfChannels: 1, sampleRate: 16000,
        getChannelData: () => [0.25, -0.25] };
    }
  };
  const opus = identification("OpusHead", 19);
  const cases = [
    ["meeting.ogg", "audio/ogg", opus],
    ["meeting.oga", "application/ogg", opus],
    ["meeting.opus", "audio/opus", opus],
    ["untitled", "audio/ogg; codecs=opus", opus],
    ["voice.webm", "audio/webm", "webm bytes"],
    ["voice.weba", "audio/webm", "webm bytes"],
    ["untitled", "video/webm", "webm bytes"],
  ];
  for (const [name, type, payload] of cases) {
    const input = await readAudioInput(new File([payload], name, { type }), () => true);
    assert.equal(input.ext, "wav", name);
    assert.equal(new DataView(input.buf).getUint32(40, true), 4, name);
  }
  assert.equal(calls, cases.length);
});

test("unknown and truncated Ogg packets cannot trigger a tolerant browser fallback", async (t) => {
  t.after(() => { delete globalThis.OfflineAudioContext; });
  globalThis.OfflineAudioContext = class {
    constructor() { assert.fail("unknown Ogg must retain native error handling"); }
  };
  const opus = identification("OpusHead", 19);
  const wrongVersion = opus.slice();
  wrongVersion[4] = 1;
  const continued = opus.slice();
  continued[5] = 3;
  const laterPacket = new TextEncoder().encode("?OpusHead");
  for (const bytes of [
    opus.slice(0, 28 + 8), // signature present but first packet truncated
    opus.slice(0, 27), // lacing table truncated
    wrongVersion,
    continued,
    oggPage(laterPacket, [1, 8]), // OpusHead belongs to the second packet
    oggPage(new TextEncoder().encode("not an identification header")),
  ]) {
    const input = await readAudioInput(new File([bytes], "voice.ogg", { type: "audio/ogg; codecs=opus" }), () => true);
    assert.deepEqual(new Uint8Array(input.buf), bytes);
  }
});
