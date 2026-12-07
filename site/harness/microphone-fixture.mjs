import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const source = readFileSync(new URL("../microphone-worklet.js", import.meta.url), "utf8");

// Web Audio and permission are the fixture boundaries. Audio processing runs
// through the shipped worklet, with MessagePort transfers reproduced here.
export function microphoneFixture({
  sampleRate = 48_000, pendingPermission = false, moduleError = null,
  rejectRequestedRate = false, closeError = null,
} = {}) {
  const contexts = [];
  const nodes = [];
  const requests = [];
  const tracks = [];

  class Track {
    constructor() {
      this.readyState = "live";
      this.stops = 0;
      this.listeners = new Map();
      tracks.push(this);
    }
    addEventListener(type, fn) { this.listeners.set(type, fn); }
    removeEventListener(type, fn) { if (this.listeners.get(type) === fn) this.listeners.delete(type); }
    stop() { this.stops++; this.readyState = "ended"; }
    emit(type) {
      if (type === "ended") this.readyState = "ended";
      this.listeners.get(type)?.();
    }
  }

  function processor(maxFrames, deliver) {
    let Processor;
    class Base {
      constructor() {
        this.port = {
          onmessage: null,
          postMessage(value, transfer = []) {
            const cloned = structuredClone(value, { transfer });
            queueMicrotask(() => deliver(cloned));
          },
        };
      }
    }
    vm.runInNewContext(source, {
      AudioWorkletProcessor: Base, sampleRate, ArrayBuffer, DataView,
      registerProcessor(name, value) {
        assert.equal(name, "fw-microphone-capture");
        Processor = value;
      },
    });
    return new Processor({ processorOptions: { maxFrames } });
  }

  class Context {
    constructor(options) {
      if (options) {
        assert.equal(options.sampleRate, 16_000);
        if (rejectRequestedRate) throw new DOMException("rate unavailable", "NotSupportedError");
      }
      this.sampleRate = sampleRate; // Devices may use a different actual rate.
      this.state = "suspended";
      this.closes = 0;
      this.destination = {};
      this.audioWorklet = { addModule: async (url) => {
        assert.match(String(url), /microphone-worklet\.js\?v=/);
        if (moduleError) throw moduleError;
      } };
      contexts.push(this);
    }
    async resume() { this.state = "running"; }
    async close() {
      this.state = "closed";
      this.closes++;
      if (closeError) throw closeError;
    }
    createMediaStreamSource(stream) {
      assert.ok(stream.getTracks().length);
      this.source = { connect() {}, disconnect() { this.disconnected = true; } };
      return this.source;
    }
  }

  class WorkletNode {
    constructor(context, name, options) {
      assert.equal(name, "fw-microphone-capture");
      this.port = {
        onmessage: null,
        postMessage: (data) => queueMicrotask(() => this.processor.port.onmessage?.({ data })),
        close() { this.closed = true; },
      };
      this.processor = processor(options.processorOptions.maxFrames, (data) => this.port.onmessage?.({ data }));
      nodes.push(this);
    }
    connect() {}
    disconnect() { this.disconnected = true; }
    feed(...channels) { return this.processor.process([channels.map((values) => Float32Array.from(values))]); }
  }

  const globals = {
    isSecureContext: true, AudioContext: Context, AudioWorkletNode: WorkletNode,
    navigator: { mediaDevices: { getUserMedia: async (constraints) => {
      assert.equal(constraints.audio.channelCount, 1);
      const track = new Track();
      const stream = { getTracks: () => [track] };
      if (!pendingPermission) { requests.push({ stream }); return stream; }
      return new Promise((resolve, reject) => requests.push({ stream, resolve, reject }));
    } } },
    ArrayBuffer, DataView, Uint8Array, File,
  };
  return { globals, contexts, nodes, tracks, requests, processor };
}
