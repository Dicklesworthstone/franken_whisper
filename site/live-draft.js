// Decode at most one slice at a time with the already-loaded tiny.en worker.
// The recorder owns the complete PCM. Final transcription always uses that WAV.
export class MicrophoneDraft {
  constructor(recorder, decode, append, onError) {
    this.recorder = recorder;
    this.decode = decode;
    this.append = append;
    this.onError = onError;
    this.cursor = 0;
    this.quietFrame = 0;
    this.aboveThreshold = false;
    this.busy = false;
    this.closed = false;
  }

  observe(level) {
    if (this.closed) return;
    // Prefer a pause for a cut; continuous and quiet speech use the time bound.
    if (this.aboveThreshold && level < 0.012) this.quietFrame = this.recorder.frames;
    this.aboveThreshold = level >= 0.012;
    void this.pump();
  }

  async pump() {
    if (this.busy || this.closed) return;
    const rate = this.recorder.sampleRate;
    if (!rate) return;
    const start = this.cursor;
    const cap = start + 8 * rate;
    let end;
    if (this.quietFrame >= start + 3 * rate && this.quietFrame <= cap) end = this.quietFrame;
    else if (this.recorder.frames >= cap) end = cap;
    else return;

    this.busy = true;
    try {
      const audio = await this.recorder.wavBetween(start, end).arrayBuffer();
      if (this.closed) return;
      const result = await this.decode(audio);
      if (this.closed) return;
      const segments = [];
      const duration = (end - start) / rate;
      for (const segment of result.segments) {
        const { start_sec: from, end_sec: to, text } = segment;
        if (!Number.isFinite(from) || !Number.isFinite(to) || !text?.trim()) continue;
        const begin = Math.max(0, from);
        const finish = Math.min(duration, to);
        if (finish > begin) segments.push({
          start_sec: start / rate + begin, end_sec: start / rate + finish, text,
        });
      }
      this.cursor = end;
      this.append(segments);
    } catch (error) {
      if (!this.closed) this.onError(error);
      this.closed = true;
    } finally {
      this.busy = false;
    }
    if (!this.closed) void this.pump();
  }

  close() {
    this.closed = true;
  }
}
