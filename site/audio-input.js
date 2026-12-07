// Preserve the WASM decoding path for its native formats. Web Audio also
// decodes voice notes in containers such as WebM or Ogg when the OS supports them.
const browserExtensions = new Set(["flac", "oga", "ogg", "opus", "weba", "webm"]);
const browserTypes = new Set(["audio/flac", "audio/x-flac", "audio/ogg", "audio/opus",
  "audio/webm", "video/webm", "application/ogg"]);

export function pcm16Header(frames, rate) {
  if (!Number.isSafeInteger(frames) || frames < 0 || frames * 2 > 0xffffffff - 36 ||
      !Number.isInteger(rate) || rate <= 0 || rate > 0x7fffffff) {
    throw new Error("The recording exceeds the PCM WAV format limits.");
  }
  const header = new ArrayBuffer(44);
  const view = new DataView(header);
  for (const [offset, text] of [[0, "RIFF"], [8, "WAVE"], [12, "fmt "], [36, "data"]]) {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  }
  view.setUint32(4, 36 + frames * 2, true);
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  view.setUint32(40, frames * 2, true);
  return header;
}

export async function readAudioInput(file, isCurrent) {
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  const mime = (file.type || "").toLowerCase().split(";")[0].trim();
  const bytes = await file.arrayBuffer();
  if (!isCurrent()) return null;
  if (!browserExtensions.has(ext) && !browserTypes.has(mime)) return { buf: bytes, ext };

  if (!globalThis.OfflineAudioContext) {
    throw new Error("This browser cannot decode this format locally. Choose a WAV, MP3, or M4A recording.");
  }
  let decoded;
  try {
    decoded = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(bytes);
  } catch (error) {
    throw new Error(`Could not decode ${file.name} in this browser. Check the file or choose a WAV, MP3, or M4A recording.`, { cause: error });
  }
  if (!isCurrent()) return null;
  if (!decoded.length || !decoded.numberOfChannels) throw new Error("The recording contains no audio samples.");
  const header = pcm16Header(decoded.length, decoded.sampleRate);
  const buf = new ArrayBuffer(header.byteLength + decoded.length * 2);
  new Uint8Array(buf).set(new Uint8Array(header));
  const pcm = new DataView(buf, header.byteLength);
  const channels = Array.from({ length: decoded.numberOfChannels }, (_, ch) => decoded.getChannelData(ch));
  // Let Stop and newer selections take effect while mixing a long recording.
  const blockFrames = 262144;
  for (let start = 0; start < decoded.length; start += blockFrames) {
    if (start) {
      await new Promise((resume) => setTimeout(resume, 0));
      if (!isCurrent()) return null;
    }
    const end = Math.min(start + blockFrames, decoded.length);
    for (let frame = start; frame < end; frame++) {
      let sum = 0;
      for (const channel of channels) sum += channel[frame];
      const x = Math.max(-1, Math.min(1, sum / channels.length));
      pcm.setInt16(frame * 2, Math.round(x * (x < 0 ? 32768 : 32767)), true);
    }
  }
  return { buf, ext: "wav" };
}
