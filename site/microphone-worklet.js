// Transfer PCM16 to the page in small packets so it survives a failed audio graph.
// The output remains silent while the connected graph pulls microphone input.
class MicrophoneCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const { maxFrames, packetFrames } = options.processorOptions;
    if (!Number.isSafeInteger(maxFrames) || maxFrames < 1 || maxFrames > 16_777_216) {
      throw new Error("invalid microphone buffer size");
    }
    if (!Number.isSafeInteger(packetFrames) || packetFrames < 1) {
      throw new Error("invalid microphone packet size");
    }
    this.packetBytes = Math.min(maxFrames, packetFrames) * 2;
    this.pcm = null;
    this.usedBytes = 0;
    this.maxFrames = maxFrames;
    this.frames = 0;
    this.meterFrames = 0;
    this.meterEnergy = 0;
    this.stopped = false;
    this.port.onmessage = ({ data }) => {
      if (data?.type === "stop") this.finish("stopped");
    };
  }

  sendPacket() {
    if (!this.pcm) return;
    const buffer = this.pcm.buffer;
    const samples = this.usedBytes === buffer.byteLength ? buffer : buffer.slice(0, this.usedBytes);
    this.port.postMessage({
      type: "pcm", startFrame: this.frames - this.usedBytes / 2, samples,
    }, [samples]);
    this.pcm = null;
    this.usedBytes = 0;
  }

  finish(reason) {
    if (this.stopped) return;
    this.stopped = true;
    this.sendPacket();
    this.port.postMessage({ type: "complete", frames: this.frames, reason });
  }

  process(inputs) {
    if (this.stopped) return false;
    const channels = inputs[0];
    if (!channels?.length) return true;
    const count = Math.min(channels[0].length, this.maxFrames - this.frames);
    for (let i = 0; i < count; i++) {
      let sample = 0;
      for (const channel of channels) sample += Number.isFinite(channel[i]) ? channel[i] : 0;
      sample = Math.max(-1, Math.min(1, sample / channels.length));
      if (!this.pcm) this.pcm = new DataView(new ArrayBuffer(this.packetBytes));
      this.pcm.setInt16(this.usedBytes, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
      this.usedBytes += 2;
      this.frames++;
      if (this.usedBytes === this.packetBytes) this.sendPacket();
      this.meterEnergy += sample * sample;
      this.meterFrames++;
    }
    if (this.meterFrames >= sampleRate / 5) {
      this.port.postMessage({
        type: "progress", frames: this.frames,
        level: Math.sqrt(this.meterEnergy / this.meterFrames),
      });
      this.meterFrames = 0;
      this.meterEnergy = 0;
    }
    if (this.frames === this.maxFrames) this.finish("limit");
    return !this.stopped;
  }
}

registerProcessor("fw-microphone-capture", MicrophoneCapture);
