// PCM16 stays on the audio thread until Stop, with a fixed allocation cap.
// The output remains silent while the connected graph pulls microphone input.
class MicrophoneCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const { maxFrames } = options.processorOptions;
    if (!Number.isSafeInteger(maxFrames) || maxFrames < 1 || maxFrames > 16_777_216) {
      throw new Error("invalid microphone buffer size");
    }
    this.buffer = new ArrayBuffer(maxFrames * 2);
    this.pcm = new DataView(this.buffer);
    this.maxFrames = maxFrames;
    this.frames = 0;
    this.meterFrames = 0;
    this.meterEnergy = 0;
    this.stopped = false;
    this.port.onmessage = ({ data }) => {
      if (data?.type === "stop") this.finish("stopped");
    };
  }

  finish(reason) {
    if (this.stopped) return;
    this.stopped = true;
    this.port.postMessage({
      type: "complete", samples: this.buffer, frames: this.frames, reason,
    }, [this.buffer]);
    this.buffer = null;
    this.pcm = null;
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
      this.pcm.setInt16(this.frames * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
      this.frames++;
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
