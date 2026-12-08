// Verified model loader: /model/* (same-origin proxy) → OPFS → verified files.
//
// OPFS (not the Cache API) because the whisper engine reads the 1.5 GB ggml
// file through a SYNCHRONOUS positioned reader (FileSystemSyncAccessHandle in
// the worker) so tensors hydrate one at a time — the file is never resident
// as one blob on either side of the boundary.
//
// Discipline per file (size + full SHA-256 against the pinned manifest):
// * Cold: streamed fetch → ONE writable held open (WebKit copies the whole
//   file per createWritable open) → incremental SHA-256 (WebCrypto cannot
//   stream) → full-pin check → verified marker records head/tail digests.
// * Warm: size + head/tail endpoint digests against the marker written by a
//   past FULL verification (reads ~16 MB instead of 2 GB). `?fullverify`
//   forces the full digest on every cached asset.
// * Resume: a failed network read commits the unverified prefix. A retry
//   re-hashes its saved bytes, then Range-fetches the remainder. Abrupt worker
//   termination can still discard bytes in its open OPFS transaction.
//
// Runs inside the engine worker (OPFS sync handles are worker-only anyway).

import { CHUNK_BYTES, ENDPOINT_BYTES, MODELS } from "./model-manifest.js?v=@SITEV@";
import { Sha256 } from "./sha256.js?v=@SITEV@";

const FULL_VERIFY = new URLSearchParams(globalThis.location?.search ?? "").has("fullverify");

function assetUrl(modelId, name) {
  return `/model/${modelId}/${name}`;
}

function markerName(name) {
  return `${name}.verified.json`;
}

async function opfsRoot() {
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle("fw-models", { create: true });
}

async function readMarker(dir, name) {
  try {
    const handle = await dir.getFileHandle(markerName(name));
    return JSON.parse(await (await handle.getFile()).text());
  } catch {
    return null;
  }
}

async function writeMarker(dir, name, marker) {
  const handle = await dir.getFileHandle(markerName(name), { create: true });
  const writable = await handle.createWritable();
  try {
    await writable.write(JSON.stringify(marker));
    await writable.close();
  } catch (error) {
    try {
      await writable.abort();
    } catch {
      /* already errored */
    }
    throw error;
  }
}

function yieldToEventLoop() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

async function digestFileRange(file, start, end, onRead) {
  const hasher = new Sha256();
  let pos = start;
  while (pos < end) {
    const next = Math.min(pos + CHUNK_BYTES, end);
    const bytes = new Uint8Array(await file.slice(pos, next).arrayBuffer());
    if (bytes.length !== next - pos) throw new Error("Incomplete model file read.");
    hasher.update(bytes);
    pos = next;
    onRead?.(pos);
    await yieldToEventLoop();
  }
  return hasher.hex();
}

function selectedFile(spec, files) {
  const matches = files.filter((file) => file.name === spec.name);
  if (matches.length !== 1 || matches[0].size !== spec.bytes) {
    throw new Error(`Choose one copy of ${spec.name} (${spec.bytes.toLocaleString("en-US")} bytes).`);
  }
  return matches[0];
}

// A File supplied to a worker is a snapshot. Verify the snapshot used by
// the tensor reader, keeping only a verification chunk or one tensor in JS.
export async function openLocalWhisper(files, onProgress) {
  const spec = MODELS.whisper.weights;
  const file = selectedFile(spec, files);
  if (typeof FileReaderSync !== "function") {
    throw new Error("This browser cannot read model tensors directly. Select the option to keep a browser copy and choose the files again.");
  }
  const digest = await digestFileRange(file, 0, spec.bytes, (loaded) =>
    onProgress({ file: spec.name, loaded, total: spec.bytes, phase: "verifying" }));
  if (digest !== spec.sha256) throw new Error(`${spec.name} does not match the pinned SHA-256.`);
  return positionedFileReader(file);
}

function positionedFileReader(file) {
  const reader = new FileReaderSync();
  return (offset, len) => {
    if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(len) ||
        offset < 0 || len < 0 || offset > file.size - len) throw new Error("Read outside the selected file.");
    const bytes = new Uint8Array(reader.readAsArrayBuffer(file.slice(offset, offset + len)));
    if (bytes.length !== len) throw new Error(`Incomplete read from ${file.name}.`);
    return bytes;
  };
}

// The ggml directory scanner reads individual token lengths, token strings
// and tensor headers. Batch adjacent requests before crossing the browser's
// file boundary. Tensor payloads remain direct reads at their original size.
export function bufferedModelReader(readAt, size) {
  const blockBytes = 8192;
  let block = new Uint8Array(0);
  let start = 0;
  return (offset, len) => {
    if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(len) ||
        offset < 0 || len < 0 || offset > size - len) throw new Error("Read outside the model file.");
    if (!len) return new Uint8Array(0);
    if (len >= blockBytes) return readAt(offset, len);
    if (offset < start || offset + len > start + block.length) {
      const count = Math.min(blockBytes, size - offset);
      const next = readAt(offset, count);
      if (next.length !== count) throw new Error("Incomplete model directory read.");
      block = next;
      start = offset;
    }
    return block.subarray(offset - start, offset - start + len);
  };
}

// Both WASM entry points complete synchronously. Release the File even if
// the source changes on disk, the decoder rejects a packet, or WASM traps.
export function decodeRecording(message, fromBytes, fromFile, ...args) {
  const ext = message.ext ?? "";
  if (!message.file) return fromBytes(new Uint8Array(message.audio), ext, ...args);
  globalThis.__fwAudioReadAt = positionedFileReader(message.file);
  try {
    return fromFile(message.file.size, ext, ...args);
  } finally {
    delete globalThis.__fwAudioReadAt;
  }
}

// The engine authenticates the entire assembled package against the pinned
// receipt before building the graph. Each temporary JS buffer is one chunk.
export async function loadStreamedSortformer(wasm, { directFiles, localFiles }, progress) {
  const model = MODELS.sortformer;
  const spec = model.weights;
  let receipt;
  let weights;
  if (directFiles) {
    weights = selectedFile(spec, directFiles);
    receipt = await readLocalAsset(model.sidecars[0], directFiles, progress);
  } else {
    const dir = await ensureModel("sortformer", progress, localFiles);
    weights = await (await dir.getFileHandle(spec.name)).getFile();
    const file = await (await dir.getFileHandle(model.sidecars[0].name)).getFile();
    receipt = new Uint8Array(await file.arrayBuffer());
  }
  const read = positionedFileReader(weights);
  globalThis.__fwSortformerReadAt = (offset, len) => {
    const bytes = read(offset, len);
    progress({ file: spec.name, loaded: offset + len, total: spec.bytes, phase: "reading" });
    return bytes;
  };
  try {
    return wasm.load_sortformer_streamed(receipt, weights.size);
  } finally {
    delete globalThis.__fwSortformerReadAt;
  }
}

// Sortformer and FastEnhancer accept contiguous bytes. Hash those same
// bytes in slices so verification does not allocate a second model buffer.
export async function readLocalAsset(spec, files, onProgress) {
  const file = selectedFile(spec, files);
  const bytes = new Uint8Array(await file.arrayBuffer());
  if (bytes.length !== spec.bytes) throw new Error(`Incomplete read of ${spec.name}.`);
  const hash = new Sha256();
  for (let start = 0; start < bytes.length; start += CHUNK_BYTES) {
    const end = Math.min(start + CHUNK_BYTES, bytes.length);
    hash.update(bytes.subarray(start, end));
    onProgress({ file: spec.name, loaded: end, total: spec.bytes, phase: "verifying" });
    await yieldToEventLoop();
  }
  if (hash.hex() !== spec.sha256) throw new Error(`${spec.name} does not match the pinned SHA-256.`);
  return bytes;
}

// The tiny variants fit in load_model as a single byte array.
// Verify that very array so a selected file never needs a second read or OPFS.
export async function readLocalTinyModel(file, spec) {
  if (file?.size !== spec.bytes) {
    throw new Error(`Choose ${spec.name} (${spec.bytes.toLocaleString("en-US")} bytes). The selected file has the wrong size.`);
  }
  let bytes;
  try {
    bytes = new Uint8Array(await file.arrayBuffer());
  } catch {
    throw new Error(`Could not read the selected file. Choose a readable copy of ${spec.name}.`);
  }
  if (bytes.length !== spec.bytes || new Sha256().update(bytes).hex() !== spec.sha256) {
    throw new Error(`This file does not match the selected model. Choose an unmodified copy of ${spec.name}.`);
  }
  return bytes;
}

/** Cheap warm-start proof: exact size + head/tail digests recorded by a past
 * full verification. Falls back to (and `?fullverify` forces) the full pin. */
async function cachedFileValid(dir, spec) {
  let file;
  try {
    const handle = await dir.getFileHandle(spec.name);
    file = await handle.getFile();
  } catch {
    return false;
  }
  if (file.size !== spec.bytes) return false;
  const marker = await readMarker(dir, spec.name);
  if (!marker || marker.sha256 !== spec.sha256) return false;
  // Manifest-pinned endpoint digests beat the marker-recorded ones (they
  // come from the same pinned artifact, computed offline); either way the
  // marker only exists after a past FULL verification.
  const head = spec.head ?? marker.head;
  const tail = spec.tail ?? marker.tail;
  if (!FULL_VERIFY && !spec.verifyFullOnLoad && head && tail && spec.bytes >= 2 * ENDPOINT_BYTES) {
    const gotHead = await digestFileRange(file, 0, ENDPOINT_BYTES);
    const gotTail = await digestFileRange(file, spec.bytes - ENDPOINT_BYTES, spec.bytes);
    return gotHead === head && gotTail === tail;
  }
  return (await digestFileRange(file, 0, spec.bytes)) === spec.sha256;
}

/** Stream (or resume) one file into OPFS with incremental verification. */
async function downloadVerified(dir, modelId, spec, onProgress) {
  const handle = await dir.getFileHandle(spec.name, { create: true });
  let existing = (await handle.getFile()).size;
  if (existing > spec.bytes) {
    // Corrupt overshoot: start over.
    await dir.removeEntry(spec.name);
    return downloadVerified(dir, modelId, spec, onProgress);
  }

  // A certificate belongs to the bytes it verified. Invalidate any old marker
  // before replacing/appending bytes, including when a failed last read leaves
  // a complete-sized file whose full digest has not yet been checked.
  await writeMarker(dir, spec.name, { sha256: null, bytes: spec.bytes });

  // Re-hash whatever a previous attempt already banked, so the incremental
  // digest covers the WHOLE file even across resumes.
  let hasher = new Sha256();
  if (existing > 0) {
    const file = await handle.getFile();
    let pos = 0;
    while (pos < existing) {
      const next = Math.min(pos + CHUNK_BYTES, existing);
      hasher.update(new Uint8Array(await file.slice(pos, next).arrayBuffer()));
      pos = next;
      onProgress?.({ file: spec.name, loaded: pos, total: spec.bytes, phase: "rehash" });
      await yieldToEventLoop();
    }
  }

  if (existing < spec.bytes) {
    const headers = existing > 0 ? { range: `bytes=${existing}-` } : {};
    const resp = await fetch(assetUrl(modelId, spec.name), { headers });
    let writable = null;
    let reader = null;
    let loaded = existing;
    try {
      if (resp.status !== 200 && resp.status !== 206) {
        throw new Error(`${spec.name}: HTTP ${resp.status}`);
      }
      let responseEnd = spec.bytes;
      if (resp.status === 206) {
        const encoding = resp.headers.get("content-encoding")?.trim().toLowerCase();
        if (encoding && encoding !== "identity") {
          throw new Error(`${spec.name}: encoded partial response cannot resume model bytes`);
        }
        const range = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(
          resp.headers.get("content-range") ?? "",
        );
        const [start, end, total] = range ? range.slice(1).map(Number) : [];
        if (
          ![start, end, total].every(Number.isSafeInteger) ||
          start !== existing ||
          end < start ||
          end >= total ||
          total !== spec.bytes
        ) {
          throw new Error(`${spec.name}: invalid Content-Range for resume at ${existing}`);
        }
        responseEnd = end + 1;
        const length = resp.headers.get("content-length");
        if (
          length !== null &&
          (!/^\d+$/.test(length) || Number(length) !== responseEnd - existing)
        ) {
          throw new Error(`${spec.name}: Content-Length does not match the requested model bytes`);
        }
      } else if (existing > 0) {
        // Server ignored the range: restart the hash and overwrite from zero.
        existing = 0;
        loaded = 0;
        hasher = new Sha256();
      }
      // Full responses may be transparently decompressed by fetch; their
      // Content-Length need not equal the decoded model size. Count the body
      // bytes below and require the full pin before publishing a certificate.
      if (!resp.body) throw new Error(`${spec.name}: response has no download body`);
      reader = resp.body.getReader();
      writable = await handle.createWritable({ keepExistingData: existing > 0 });
      if (existing > 0) await writable.seek(existing);
      for (;;) {
        let chunk;
        try {
          chunk = await reader.read();
        } catch (error) {
          // OPFS writes are transactional: abort() discards this attempt's
          // bytes. Closing here banks the successfully written, UNVERIFIED
          // prefix so retries can re-hash it and request only the remainder.
          // Storage, validation, and progress-callback failures still abort.
          await writable.close();
          writable = null;
          if (error?.name === "AbortError") throw error;
          throw new Error(
            `${spec.name}: download interrupted at ${loaded} of ${spec.bytes} bytes (will resume)`,
            { cause: error },
          );
        }
        const { done, value } = chunk;
        if (done) break;
        if (loaded + value.byteLength > responseEnd) {
          throw new Error(`${spec.name}: stream exceeded declared model byte range`);
        }
        await writable.write(value);
        hasher.update(value);
        loaded += value.byteLength;
        onProgress?.({ file: spec.name, loaded, total: spec.bytes, phase: "download" });
      }
      await writable.close();
      writable = null;
    } catch (err) {
      if (writable) {
        try {
          await writable.abort();
        } catch {
          /* already errored */
        }
      }
      throw err;
    } finally {
      try {
        if (reader) await reader.cancel();
        else await resp.body?.cancel();
      } catch {
        /* an errored response still needs its reader lock released */
      } finally {
        reader?.releaseLock();
      }
    }
    if (loaded !== spec.bytes) {
      throw new Error(`${spec.name}: got ${loaded} of ${spec.bytes} bytes (will resume)`);
    }
  }

  const digest = hasher.hex();
  if (digest !== spec.sha256) {
    await dir.removeEntry(spec.name);
    throw new Error(
      `${spec.name}: digest ${digest.slice(0, 12)}… does not match pin ${spec.sha256.slice(0, 12)}…`,
    );
  }
  // Record endpoint digests for cheap warm-start proofs.
  const file = await handle.getFile();
  const marker = { sha256: spec.sha256, bytes: spec.bytes };
  if (!spec.verifyFullOnLoad && spec.bytes >= 2 * ENDPOINT_BYTES) {
    marker.head = await digestFileRange(file, 0, ENDPOINT_BYTES);
    marker.tail = await digestFileRange(file, spec.bytes - ENDPOINT_BYTES, spec.bytes);
  }
  await writeMarker(dir, spec.name, marker);
}

// The user's file is copied in bounded chunks. Publish the OPFS transaction
// only after verifying the bytes that were actually written. A wrong local
// file must leave any resumable download intact.
async function importVerified(dir, spec, files, onProgress) {
  const file = selectedFile(spec, files);
  const handle = await dir.getFileHandle(spec.name, { create: true });
  const writable = await handle.createWritable();
  try {
    const hasher = new Sha256();
    for (let start = 0; start < spec.bytes; start += CHUNK_BYTES) {
      const end = Math.min(start + CHUNK_BYTES, spec.bytes);
      const bytes = new Uint8Array(await file.slice(start, end).arrayBuffer());
      if (bytes.length !== end - start) throw new Error(`Incomplete read of ${spec.name}.`);
      hasher.update(bytes);
      await writable.write(bytes);
      onProgress?.({ file: spec.name, loaded: end, total: spec.bytes, phase: "import" });
    }
    if (hasher.hex() !== spec.sha256) throw new Error(`${spec.name} does not match the pinned SHA-256.`);
    await writable.close();
  } catch (error) {
    try { await writable.abort(); } catch { /* already closed or errored */ }
    throw error;
  }
  // Large browser models have manifest-pinned endpoints. For other assets
  // cachedFileValid falls back to the full digest on their next load.
  await writeMarker(dir, spec.name, { sha256: spec.sha256, bytes: spec.bytes });
}

/** Ensure every file of `modelId` is present and verified in OPFS.
 * Returns the OPFS directory handle holding the files.
 *
 * Transient upstream failures are a certainty at 2 GB scale (a measured
 * one-off 502 from the release host mid-pull stranded the page), so each
 * file retries with backoff. Retries are cheap: the partial file survives in
 * OPFS and the next attempt resumes from its last byte. A digest mismatch is
 * NOT retried — that is a wrong-bytes signal, not a flaky network. */
export async function ensureModel(modelId, onProgress, localFiles) {
  const model = MODELS[modelId];
  if (!model) throw new Error(`unknown model: ${modelId}`);
  const dir = await opfsRoot();
  const files = [model.weights, ...model.sidecars];
  const BACKOFF_MS = [2000, 8000, 30000];
  for (const spec of files) {
    if (await cachedFileValid(dir, spec)) {
      onProgress?.({ file: spec.name, loaded: spec.bytes, total: spec.bytes, phase: "cached" });
      continue;
    }
    if (localFiles !== undefined) {
      await importVerified(dir, spec, localFiles, onProgress);
      onProgress?.({ file: spec.name, loaded: spec.bytes, total: spec.bytes, phase: "verified" });
      continue;
    }
    for (let attempt = 0; ; attempt++) {
      try {
        await downloadVerified(dir, modelId, spec, onProgress);
        break;
      } catch (err) {
        if (err?.name === "AbortError") throw err;
        const message = String(err?.message ?? err);
        const transient = /HTTP (429|5\d\d)|network|fetch|load failed|will resume/i.test(message);
        if (!transient || attempt >= BACKOFF_MS.length) throw err;
        const wait = BACKOFF_MS[attempt];
        onProgress?.({
          file: spec.name,
          loaded: 0,
          total: spec.bytes,
          phase: `retrying in ${Math.round(wait / 1000)}s (${message.slice(0, 80)})`,
        });
        await new Promise((r) => setTimeout(r, wait));
      }
    }
    onProgress?.({ file: spec.name, loaded: spec.bytes, total: spec.bytes, phase: "verified" });
  }
  return dir;
}

/** Drop every cached model file (the playground's "clear cache" button). */
export async function clearModels() {
  const root = await navigator.storage.getDirectory();
  try {
    await root.removeEntry("fw-models", { recursive: true });
  } catch (error) {
    if (error?.name !== "NotFoundError") throw error;
  }
}
