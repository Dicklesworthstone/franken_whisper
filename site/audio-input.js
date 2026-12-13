// Preserve the WASM decoding path for its native formats, including its
// corruption and source-clock checks. Web Audio handles WebM and Opus where
// the browser supports them; it is never a retry after a native decode error.
const browserExtensions = new Set(["opus", "weba", "webm"]);
const browserTypes = new Set(["audio/opus", "audio/webm", "video/webm"]);
const nativeExtensions = new Set(["mp3", "m4a", "mp4", "aac", "wav", "flac", "ogg", "oga"]);
const nativeTypes = new Set(["audio/mpeg", "audio/mp4", "video/mp4", "audio/aac",
  "audio/wav", "audio/wave", "audio/x-wav", "audio/flac", "audio/x-flac", "audio/ogg", "application/ogg"]);

function asciiAt(bytes, offset, text) {
  if (offset + text.length > bytes.length) return false;
  for (let i = 0; i < text.length; i++) {
    if (bytes[offset + i] !== text.charCodeAt(i)) return false;
  }
  return true;
}

function firstOggCodec(bytes) {
  if (!asciiAt(bytes, 0, "OggS")) return null;
  // The first identification packet is on the beginning-of-stream page.
  // Inspect its actual lacing boundary, so text in a later packet cannot
  // misroute a damaged native recording to the tolerant browser decoder.
  if (bytes.length < 27 || bytes[4] !== 0 || (bytes[5] & 3) !== 2) return "unknown";
  const segments = bytes[26];
  const payload = 27 + segments;
  if (payload > bytes.length) return "unknown";
  let length = 0;
  let complete = false;
  for (let i = 0; i < segments; i++) {
    const size = bytes[27 + i];
    length += size;
    if (size < 255) {
      complete = true;
      break;
    }
  }
  if (!complete || payload + length > bytes.length) return "unknown";
  if (length >= 8 && asciiAt(bytes, payload, "OpusHead")) return "opus";
  if (length >= 7 && asciiAt(bytes, payload, "\x01vorbis")) return "vorbis";
  return "unknown";
}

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

export async function readAudioInput(file, isCurrent, streamNative = false) {
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  const mime = (file.type || "").toLowerCase().split(";")[0].trim();
  // The longest first Ogg page has a 27-byte header, 255 laces and a
  // 65,025-byte payload. Codec routing never needs the rest of the file.
  const fromDisk = streamNative && typeof file.slice === "function";
  const bytes = await (fromDisk ? file.slice(0, 65307) : file).arrayBuffer();
  if (!isCurrent()) return null;
  const view = new Uint8Array(bytes);
  const ogg = firstOggCodec(view);
  const native = nativeExtensions.has(ext) || nativeTypes.has(mime) ||
    asciiAt(view, 0, "fLaC") || (asciiAt(view, 0, "RIFF") && asciiAt(view, 8, "WAVE"));
  const browser = ogg === "opus" ||
    (ogg === null && !native && (browserExtensions.has(ext) || browserTypes.has(mime)));
  if (!browser) return fromDisk ? { file, ext } : { buf: bytes, ext };

  if (!globalThis.OfflineAudioContext) {
    throw new Error("This browser cannot decode this format locally. Choose a WAV, MP3, or M4A recording.");
  }
  let decoded;
  try {
    const encoded = fromDisk && bytes.byteLength !== file.size ? await file.arrayBuffer() : bytes;
    if (!isCurrent()) return null;
    decoded = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(encoded);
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
