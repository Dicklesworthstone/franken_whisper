import { pcm16Header } from "./audio-input.js?v=@SITEV@";

// Capture PCM and emit a WAV accepted by the same decoder as uploaded files.
// Browser MediaRecorder defaults often produce WebM/Opus, which this WASM
// build cannot decode. AudioWorklet avoids that format dependency.
const MAX_SECONDS = 5 * 60;
const MAX_BYTES = 32 * 1024 * 1024;
const PACKET_FRAMES = 2048;

export class MicrophoneRecorder {
  static supported() {
    return globalThis.isSecureContext === true &&
      typeof globalThis.navigator?.mediaDevices?.getUserMedia === "function" &&
      typeof globalThis.AudioContext === "function" &&
      typeof globalThis.AudioWorkletNode === "function";
  }

  constructor({ onProgress, onComplete, onError }) {
    this.onProgress = onProgress;
    this.onComplete = onComplete;
    this.onError = onError;
    this.packets = [];
    this.frames = 0;
    this.closed = false;
    this.running = false;
    this.stopping = false;
    this.context = null;
    this.stream = null;
    this.source = null;
    this.node = null;
    this.stopTimer = null;
    this.limitTimer = null;
    this.interrupted = () => this.stop("interrupted");
  }

  async start() {
    if (this.closed || this.context) return false;
    if (!MicrophoneRecorder.supported()) {
      throw new Error("Microphone recording requires a secure page and a browser with AudioWorklet support.");
    }
    try {
      // Resume inside the click gesture, before awaiting microphone permission.
      try {
        this.context = new AudioContext({ sampleRate: 16_000 });
      } catch (error) {
        if (error.name !== "NotSupportedError") throw error;
        this.context = new AudioContext();
      }
      const resumed = this.context.resume();
      const stream = navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      }).then((value) => {
        // Permission can resolve after Cancel or a failed worklet load.
        if (this.closed) value.getTracks().forEach((track) => track.stop());
        else this.stream = value;
      });
      await Promise.all([
        resumed, stream,
        this.context.audioWorklet.addModule(new URL("./microphone-worklet.js?v=@SITEV@", import.meta.url)),
      ]);
      if (this.closed) return false;
      const rate = this.context.sampleRate;
      const maxFrames = Math.min(Math.floor(MAX_SECONDS * rate), MAX_BYTES / 2);
      this.maxFrames = maxFrames;
      this.sampleRate = rate;
      this.durationLimit = maxFrames / rate;
      this.node = new AudioWorkletNode(this.context, "fw-microphone-capture", {
        numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
        processorOptions: { maxFrames, packetFrames: PACKET_FRAMES },
      });
      this.node.port.onmessage = ({ data }) => this.receive(data);
      this.node.port.onmessageerror = () => this.fail(new Error("The microphone returned unreadable audio data."));
      this.node.onprocessorerror = () => this.fail(new Error("The microphone audio processor stopped. Try recording again."));
      this.source = this.context.createMediaStreamSource(this.stream);
      for (const track of this.stream.getTracks()) {
        track.addEventListener("ended", this.interrupted);
        track.addEventListener("mute", this.interrupted);
        if (track.readyState === "ended") throw new Error("The microphone disconnected before recording began.");
      }
      this.source.connect(this.node);
      this.node.connect(this.context.destination);
      this.running = true;
      this.context.onstatechange = () => {
        if (this.running && !this.stopping && this.context.state !== "running") this.stop("interrupted");
      };
      this.limitTimer = setTimeout(() => this.stop("limit"), this.durationLimit * 1000);
      this.onProgress({ seconds: 0, level: 0, limit: this.durationLimit });
      return true;
    } catch (error) {
      if (this.closed) return false;
      this.cancel();
      throw error;
    }
  }

  stop(reason = "stopped") {
    if (this.closed || this.stopping || !this.running) return;
    this.stopping = true;
    this.stopReason = reason;
    this.stream.getTracks().forEach((track) => track.stop());
    try {
      this.node.port.postMessage({ type: "stop" });
    } catch (error) {
      this.fail(error);
      return;
    }
    // A suspended audio graph must resume to deliver its final worklet message.
    this.context.resume().catch(() => this.fail(new Error("Recording was interrupted before the audio could be saved.")));
    this.stopTimer = setTimeout(() => this.fail(new Error("The microphone could not finish saving the recording. Try again.")), 5000);
  }

  receive(message) {
    if (this.closed) return;
    if (message.type === "progress") {
      this.onProgress({ seconds: message.frames / this.sampleRate, level: message.level, limit: this.durationLimit });
      return;
    }
    if (message.type === "pcm") {
      const samples = message.samples;
      // Only the final packet may be short. A gap or overlap ends the usable prefix.
      if (!(samples instanceof ArrayBuffer) || message.startFrame !== this.frames ||
          this.frames % PACKET_FRAMES !== 0 || samples.byteLength === 0 || samples.byteLength % 2 !== 0 ||
          samples.byteLength > PACKET_FRAMES * 2 || this.frames + samples.byteLength / 2 > this.maxFrames) {
        this.fail(new Error("The microphone returned an invalid audio packet."));
        return;
      }
      this.packets.push(samples);
      this.frames += samples.byteLength / 2;
      return;
    }
    if (message.type !== "complete") return;
    if (message.frames !== this.frames) {
      this.fail(new Error("The microphone recording ended with missing audio."));
      return;
    }
    if (!this.frames) {
      this.fail(new Error("No microphone audio was captured. Try recording again."));
      return;
    }
    this.finish(this.stopReason ?? message.reason);
  }

  // Snapshots reference only the selected packet range. Capturing continues
  // while a worker reads this immutable Blob, including on a slow decoder.
  wavBetween(start, end) {
    if (this.closed || !Number.isSafeInteger(start) || !Number.isSafeInteger(end) ||
        start < 0 || end <= start || end > this.frames) throw new RangeError("Invalid microphone sample range.");
    const parts = [pcm16Header(end - start, this.sampleRate)];
    for (let i = Math.floor(start / PACKET_FRAMES); i * PACKET_FRAMES < end; i++) {
      const packet = this.packets[i];
      const first = Math.max(0, start - i * PACKET_FRAMES);
      const last = Math.min(packet.byteLength / 2, end - i * PACKET_FRAMES);
      parts.push(new Uint8Array(packet, first * 2, (last - first) * 2));
    }
    return new Blob(parts, { type: "audio/wav" });
  }

  finish(reason) {
    const seconds = this.frames / this.sampleRate;
    const audio = this.wavBetween(0, this.frames);
    this.cancel();
    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    const file = new File([audio], `microphone-${stamp}.wav`, { type: "audio/wav" });
    this.onComplete({ file, seconds, reason });
  }

  fail(error) {
    if (this.closed) return;
    if (this.frames) {
      this.finish("interrupted");
      return;
    }
    this.cancel();
    this.onError(error);
  }

  cancel() {
    this.closed = true;
    this.packets = [];
    this.frames = 0;
    this.running = false;
    clearTimeout(this.stopTimer);
    clearTimeout(this.limitTimer);
    for (const track of this.stream?.getTracks() ?? []) {
      track.removeEventListener("ended", this.interrupted);
      track.removeEventListener("mute", this.interrupted);
      track.stop();
    }
    this.stream = null;
    this.source?.disconnect();
    this.source = null;
    if (this.node) {
      this.node.onprocessorerror = null;
      this.node.port.onmessage = null;
      this.node.port.onmessageerror = null;
      this.node.port.close();
      this.node.disconnect();
      this.node = null;
    }
    if (this.context) {
      this.context.onstatechange = null;
      // Tracks and nodes are already stopped. A teardown-only context error
      // must not discard the finished WAV or reject a pending permission cancel.
      this.context.close().catch(() => {});
      this.context = null;
    }
  }
}

export function offerRecordingDownload(link, file) {
  if (link.href?.startsWith("blob:")) URL.revokeObjectURL(link.href);
  link.href = URL.createObjectURL(file);
  link.download = file.name;
  link.hidden = false;
}
