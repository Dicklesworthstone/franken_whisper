// Run the production loader and SHA-256 implementation with transactional
// OPFS and HTTP boundaries. The writable fixture publishes only on close;
// abort discards staged bytes, as required by the File System Standard.
// These model-free tests do not certify a browser's OPFS implementation.
//   node --experimental-vm-modules --test site/harness/loader-resume.test.mjs
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const MODEL = Uint8Array.from({ length: 47 }, (_, index) => (index * 17 + 5) % 256);
const NAME = "model.bin";
const MARKER = `${NAME}.verified.json`;
const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
const SPEC = { name: NAME, bytes: MODEL.length, sha256: sha256(MODEL) };

function storage(initial = []) {
  const files = new Map(initial.map(([name, bytes]) => [name, Uint8Array.from(bytes)]));
  const operations = [];
  let fail = null;
  const rejectAt = (name, action) => {
    if (name === NAME && fail === action) {
      fail = null;
      throw new Error(`fixture storage ${action} failed`);
    }
  };
  const directory = {
    async getFileHandle(name, { create = false } = {}) {
      if (!files.has(name)) {
        if (!create) throw new Error(`missing ${name}`);
        files.set(name, new Uint8Array());
      }
      return {
        async getFile() {
          return new Blob([files.get(name)]);
        },
        async createWritable({ keepExistingData = false } = {}) {
          rejectAt(name, "open");
          let staged = keepExistingData ? files.get(name).slice() : new Uint8Array();
          let position = 0;
          let open = true;
          const requireOpen = () => assert.equal(open, true, "closed OPFS writer was reused");
          operations.push({ name, action: "open", keepExistingData });
          return {
            async seek(offset) {
              requireOpen();
              rejectAt(name, "seek");
              position = offset;
              operations.push({ name, action: "seek", offset });
            },
            async write(value) {
              requireOpen();
              rejectAt(name, "write");
              const bytes = typeof value === "string" ? new TextEncoder().encode(value) : value;
              const next = new Uint8Array(Math.max(staged.length, position + bytes.length));
              next.set(staged);
              next.set(bytes, position);
              staged = next;
              position += bytes.length;
              operations.push({ name, action: "write", bytes: bytes.length });
            },
            async close() {
              requireOpen();
              rejectAt(name, "close");
              files.set(name, staged.slice());
              open = false;
              operations.push({ name, action: "close", size: staged.length });
            },
            async abort() {
              requireOpen();
              open = false;
              operations.push({ name, action: "abort" });
            },
          };
        },
      };
    },
    async removeEntry(name) {
      files.delete(name);
      operations.push({ name, action: "remove" });
    },
  };
  return {
    files,
    operations,
    directory,
    root: { async getDirectoryHandle() { return directory; } },
    failNext(action) { fail = action; },
    marker() { return JSON.parse(new TextDecoder().decode(files.get(MARKER))); },
  };
}

function response(chunks, { status = 200, headers = {}, error = null, body = true } = {}) {
  const state = { reads: 0, cancels: 0, releases: 0, locked: false };
  const queue = chunks.map((chunk) => Uint8Array.from(chunk));
  const stream = {
    getReader() {
      assert.equal(state.locked, false);
      state.locked = true;
      return {
        async read() {
          state.reads += 1;
          if (queue.length) return { done: false, value: queue.shift() };
          if (error) throw error;
          return { done: true };
        },
        async cancel() {
          state.cancels += 1;
          if (error) throw error;
        },
        releaseLock() { state.locked = false; state.releases += 1; },
      };
    },
    async cancel() { state.cancels += 1; },
  };
  return {
    state,
    status,
    headers: new Headers(headers),
    body: body ? stream : null,
  };
}

function remaining(start, options = {}) {
  return response([MODEL.subarray(start)], {
    status: 206,
    headers: {
      "content-range": `bytes ${start}-${MODEL.length - 1}/${MODEL.length}`,
      "content-length": String(MODEL.length - start),
    },
    ...options,
  });
}

async function loader(responses, store = storage(), spec = SPEC, sidecar = SPEC) {
  assert.equal(typeof vm.SourceTextModule, "function", "enable --experimental-vm-modules");
  const requests = [];
  const delays = [];
  const progress = [];
  const context = vm.createContext({
    Uint8Array,
    FileReaderSync: class {
      readAsArrayBuffer(slice) { return slice.syncBytes.buffer; }
    },
    Uint32Array,
    DataView,
    TextEncoder,
    URLSearchParams,
    navigator: { storage: { async getDirectory() { return store.root; } } },
    async fetch(url, { headers }) {
      requests.push({ url, headers, stored: store.files.get(NAME)?.slice(), marker: store.marker() });
      assert.ok(responses.length, "unexpected download attempt");
      const next = responses.shift();
      if (next instanceof Error) throw next;
      return next;
    },
    setTimeout(callback, delay) { delays.push(delay); queueMicrotask(callback); },
  });
  const hashModule = new vm.SourceTextModule(
    readFileSync(new URL("../sha256.js", import.meta.url), "utf8"), { context },
  );
  const manifest = new vm.SyntheticModule(["MODELS", "CHUNK_BYTES", "ENDPOINT_BYTES"], function () {
    this.setExport("MODELS", { whisper: { weights: spec, sidecars: [] },
      sortformer: { weights: spec, sidecars: [sidecar] } });
    this.setExport("CHUNK_BYTES", 5);
    this.setExport("ENDPOINT_BYTES", 4);
  }, { context });
  const production = new vm.SourceTextModule(
    readFileSync(new URL("../loader.js", import.meta.url), "utf8"), { context },
  );
  await production.link((specifier) => {
    if (specifier.startsWith("./sha256.js")) return hashModule;
    if (specifier.startsWith("./model-manifest.js")) return manifest;
    throw new Error(`unexpected production import: ${specifier}`);
  });
  await production.evaluate();
  return {
    store, requests, delays, progress,
    clear: () => production.namespace.clearModels(),
    ensure: (files) => production.namespace.ensureModel("whisper", (event) => progress.push(event), files),
    openDirect: (files) => production.namespace.openLocalWhisper(files, (event) => progress.push(event)),
    readAsset: (files) => production.namespace.readLocalAsset(spec, files, (event) => progress.push(event)),
    readPackage: (files, load) => production.namespace.loadStreamedSortformer(
      { load_sortformer_streamed: load }, { directFiles: files }, (event) => progress.push(event)),
    packageReader: () => context.__fwSortformerReadAt,
  };
}

test("direct tensor loading verifies bounded slices before serving random reads with storage unavailable", async () => {
  const store = storage();
  Object.defineProperty(store, "root", { get() { throw new Error("OPFS unavailable"); } });
  const app = await loader([], store);
  const ranges = [];
  const source = {
    name: NAME, size: MODEL.length,
    slice(start, end) {
      const syncBytes = MODEL.slice(start, end);
      ranges.push([start, end]);
      return { syncBytes, arrayBuffer: async () => syncBytes.buffer };
    },
  };
  const read = await app.openDirect([source]);
  assert.ok(ranges.every(([start, end]) => end - start <= 5));
  assert.equal(ranges.at(-1)[1], MODEL.length);
  for (const [offset, length] of [[34, 7], [2, 8], [47, 0]]) {
    assert.deepEqual(read(offset, length), MODEL.subarray(offset, offset + length));
  }
  for (const range of [[-1, 3], [0, -1], [46, 2], [0.5, 1]]) {
    assert.throws(() => read(...range), /outside the selected file/);
  }
  assert.equal(app.requests.length, 0);
  assert.equal(store.operations.length, 0);
});

test("file-backed Sortformer verifies the receipt, feeds exact package ranges and releases the reader on failure", async () => {
  const receipt = new File(["approved receipt"], "receipt.json");
  const spec = { name: receipt.name, bytes: receipt.size, sha256: sha256(await receipt.text()) };
  const app = await loader([], storage(), SPEC, spec);
  const weights = { name: NAME, size: MODEL.length, slice(start, end) {
    return { syncBytes: MODEL.slice(start, end) };
  }};
  let checks = 0;
  const verify = (bytes, size) => {
    checks++;
    assert.equal(new TextDecoder().decode(bytes), "approved receipt");
    assert.equal(size, MODEL.length);
    assert.deepEqual(app.packageReader()(17, 13), MODEL.slice(17, 30));
    throw new Error("engine rejected package");
  };
  await assert.rejects(app.readPackage([weights, receipt], verify), /engine rejected package/);
  assert.equal(app.packageReader(), undefined);
  await assert.rejects(app.readPackage([weights, new File(["tampered receipt"], receipt.name)], verify), /pinned SHA-256/);
  assert.equal(checks, 1);
  assert.equal(app.requests.length, 0);
  assert.equal(app.store.operations.length, 0);
});

test("direct asset loads use pinned bytes and reject corrupt, ambiguous, or missing model files", async () => {
  const app = await loader([]);
  const correct = new File([MODEL], NAME);
  assert.deepEqual(await app.readAsset([correct]), MODEL);
  const wrongBytes = MODEL.slice();
  wrongBytes[10] ^= 1;
  const corrupt = new File([wrongBytes], NAME);
  for (const load of [app.openDirect, app.readAsset]) {
    await assert.rejects(load([corrupt]), /pinned SHA-256/);
    await assert.rejects(load([correct, correct]), /Choose one copy/);
    await assert.rejects(load([]), /Choose one copy/);
  }
  assert.equal(app.store.operations.length, 0);
  assert.equal(app.requests.length, 0);
});

test("the ggml directory reader batches sequential metadata and preserves random tensor reads", async () => {
  const { bufferedModelReader } = await import("../loader.js");
  const bytes = Uint8Array.from({ length: 30001 }, (_, index) => index % 247);
  const calls = [];
  const read = bufferedModelReader((offset, len) => {
    calls.push([offset, len]);
    return bytes.slice(offset, offset + len);
  }, bytes.length);
  for (let i = 0; i < 8000; i += 4) assert.deepEqual(read(i, 4), bytes.slice(i, i + 4));
  assert.equal(calls.length, 1);
  for (const [offset, len] of [[8188, 12], [20000, 9000], [30000, 1], [5, 7], [30001, 0]]) {
    assert.deepEqual(read(offset, len), bytes.slice(offset, offset + len));
  }
  assert.ok(calls.some(([off, size]) => off === 20000 && size === 9000));
  assert.throws(() => read(30001, 1), /outside/);
});

test("local import hashes bounded slices and reuses its verified cache without HTTP", async () => {
  const app = await loader([]);
  const file = new File([MODEL], NAME);
  const ranges = [];
  const source = {
    name: file.name, size: file.size,
    slice(start, end) {
      ranges.push([start, end]);
      return file.slice(start, end);
    },
  };
  await app.ensure([source]);
  assert.deepEqual(app.store.files.get(NAME), MODEL);
  assert.equal(app.store.marker().sha256, SPEC.sha256);
  assert.equal(ranges.length, Math.ceil(MODEL.length / 5));
  assert.ok(ranges.every(([start, end]) => end > start && end - start <= 5));
  await app.ensure([]);
  assert.equal(app.progress.at(-1).phase, "cached");
  assert.equal(app.requests.length, 0);
});

test("missing or invalid user files leave resumable bytes intact and never download", async () => {
  const prefix = MODEL.slice(0, 9);
  const app = await loader([], storage([[NAME, prefix]]));
  await assert.rejects(app.ensure([]), /Choose one copy/);
  await assert.rejects(app.ensure([new File([prefix], NAME)]), /Choose one copy/);
  const corrupt = MODEL.slice();
  corrupt[8] ^= 1;
  await assert.rejects(app.ensure([new File([corrupt], NAME)]), /pinned SHA-256/);
  assert.deepEqual(app.store.files.get(NAME), prefix);
  assert.equal(app.store.files.has(MARKER), false);
  assert.equal(app.requests.length, 0);
  await app.ensure([new File([MODEL], NAME)]);
  assert.deepEqual(app.store.files.get(NAME), MODEL);
});

test("clearing an absent model cache succeeds and storage failures reach the caller", async () => {
  const store = storage();
  const app = await loader([], store);
  let failure = "NotFoundError";
  store.root.removeEntry = async (name, options) => {
    assert.equal(name, "fw-models");
    assert.equal(options.recursive, true);
    throw Object.assign(new Error(failure), { name: failure });
  };
  await app.clear();
  failure = "NoModificationAllowedError";
  await assert.rejects(app.clear(), { name: failure });
});

function assertVerified(store) {
  assert.deepEqual(store.files.get(NAME), MODEL);
  assert.equal(sha256(store.files.get(NAME)), SPEC.sha256);
  assert.equal(store.marker().sha256, SPEC.sha256);
  assert.equal(store.marker().bytes, MODEL.length);
}

function assertReleased(reply, acquired = true) {
  assert.equal(reply.state.cancels, 1, "response is canceled when no longer needed");
  assert.equal(reply.state.releases, acquired ? 1 : 0);
  assert.equal(reply.state.locked, false);
}

test("interrupted cold downloads bank exact prefixes and resume across consecutive retries", async () => {
  const first = response([MODEL.subarray(0, 3), MODEL.subarray(3, 11)], {
    error: new TypeError("socket disconnected"),
  });
  const middle = response([MODEL.subarray(11, 18)], {
    status: 206,
    headers: { "content-range": "bytes 11-46/47", "content-length": "36" },
    error: new TypeError("connection reset"),
  });
  const last = remaining(18);
  const app = await loader([first, middle, last]);
  await app.ensure();
  assert.deepEqual(app.requests.map((request) => request.headers.range), [undefined, "bytes=11-", "bytes=18-"]);
  assert.deepEqual(app.requests.map((request) => request.stored), [new Uint8Array(), MODEL.slice(0, 11), MODEL.slice(0, 18)]);
  assert.ok(app.requests.every((request) => request.marker.sha256 === null));
  assert.deepEqual(app.delays.filter((delay) => delay > 0), [2000, 8000]);
  assertVerified(app.store);
  for (const reply of [first, middle, last]) assertReleased(reply);
  await app.ensure();
  assert.equal(app.requests.length, 3, "verified warm cache needs no network request");
  assert.equal(app.progress.at(-1).phase, "cached");
});

test("explicit abort preserves the prefix without retry and a fresh worker resumes it", async () => {
  const abort = Object.assign(new Error("load failed: canceled"), { name: "AbortError" });
  const first = response([MODEL.subarray(0, 13)], { error: abort });
  const app = await loader([first]);
  await assert.rejects(app.ensure(), (error) => error === abort);
  assert.deepEqual(app.store.files.get(NAME), MODEL.slice(0, 13));
  assert.equal(app.store.marker().sha256, null);
  assert.equal(app.requests.length, 1);
  assertReleased(first);
  const retry = await loader([remaining(13)], app.store);
  await retry.ensure();
  assert.equal(retry.requests[0].headers.range, "bytes=13-");
  assertVerified(app.store);
});

test("a server ignoring Range safely replaces the prefix and restarts the digest", async () => {
  const app = await loader([
    response([MODEL.subarray(0, 17), MODEL.subarray(17)], {
      headers: { "content-length": String(MODEL.length) },
    }),
  ], storage([[NAME, MODEL.subarray(0, 9)]]));
  await app.ensure();
  assert.equal(app.requests[0].headers.range, "bytes=9-");
  assertVerified(app.store);
  assert.equal(app.store.operations.find((op) => op.name === NAME && op.action === "open").keepExistingData, false);
});

test("transparent compression of full responses is verified using decoded bytes", async (t) => {
  for (const encoding of ["gzip", "br"]) {
    await t.test(encoding, async () => {
      // Fetch exposes a decoded body while Content-Length still describes
      // the wire representation. The model pin describes the decoded file.
      const reply = response([MODEL.subarray(0, 17), MODEL.subarray(17)], {
        headers: { "content-encoding": encoding, "content-length": "31" },
      });
      const app = await loader([reply], storage([[NAME, MODEL.subarray(0, 9)]]));
      await app.ensure();
      assertVerified(app.store);
      assertReleased(reply);
    });
  }
});

test("truncated and shorter valid range responses retain bytes for subsequent requests", async () => {
  const first = response([MODEL.subarray(0, 10)]);
  const second = response([MODEL.subarray(10, 20)], {
    status: 206,
    headers: { "content-range": `bytes 10-19/${MODEL.length}`, "content-length": "10" },
  });
  const last = remaining(20);
  const app = await loader([first, second, last]);
  await app.ensure();
  assert.deepEqual(app.requests.map((request) => request.headers.range), [undefined, "bytes=10-", "bytes=20-"]);
  assertVerified(app.store);
  for (const reply of [first, second, last]) assertReleased(reply);
});

test("malformed range, length, status, and missing-body replies cannot change a saved prefix", async (t) => {
  for (const [label, options, pattern] of [
    ["missing range", { status: 206 }, /Content-Range/],
    ["wrong offset", { status: 206, headers: { "content-range": "bytes 0-46/47" } }, /Content-Range/],
    ["wrong total", { status: 206, headers: { "content-range": "bytes 7-45/46" } }, /Content-Range/],
    ["inverted range", { status: 206, headers: { "content-range": "bytes 7-6/47" } }, /Content-Range/],
    ["unknown total", { status: 206, headers: { "content-range": "bytes 7-46/*" } }, /Content-Range/],
    ["unsafe integer", { status: 206, headers: { "content-range": "bytes 7-9007199254740993/9007199254740994" } }, /Content-Range/],
    ["wrong range length", { status: 206, headers: { "content-range": "bytes 7-46/47", "content-length": "39" } }, /Content-Length/],
    ["noninteger range length", { status: 206, headers: { "content-range": "bytes 7-46/47", "content-length": "4e1" } }, /Content-Length/],
    ["encoded range", { status: 206, headers: { "content-range": "bytes 7-46/47", "content-encoding": "gzip" } }, /encoded partial response/],
    ["unexpected success", { status: 204 }, /HTTP 204/],
    ["missing body", { body: false }, /no download body/],
  ]) {
    await t.test(label, async () => {
      const reply = response([MODEL], options);
      const app = await loader([reply], storage([[NAME, MODEL.subarray(0, 7)]]));
      await assert.rejects(app.ensure(), pattern);
      assert.deepEqual(app.store.files.get(NAME), MODEL.slice(0, 7));
      assert.equal(app.store.operations.filter((op) => op.name === NAME).length, 0);
      assert.equal(app.requests.length, 1);
      if (options.body !== false) assertReleased(reply, false);
    });
  }
});

test("HTTP failures release their bodies and transient statuses retry from the saved prefix", async () => {
  const unavailable = response([], { status: 503 });
  const last = remaining(7);
  const app = await loader([unavailable, last], storage([[NAME, MODEL.subarray(0, 7)]]));
  await app.ensure();
  assertReleased(unavailable, false);
  assertReleased(last);
  assert.ok(app.requests.every((request) => request.headers.range === "bytes=7-"));
  assertVerified(app.store);
});

test("a response exceeding its declared range aborts its transaction and cancels the download", async () => {
  const reply = response([MODEL.subarray(7, 10), MODEL.subarray(10, 12)], {
    status: 206,
    headers: { "content-range": "bytes 7-10/47" },
  });
  const app = await loader([reply], storage([[NAME, MODEL.subarray(0, 7)]]));
  await assert.rejects(app.ensure(), /exceeded declared model byte range/);
  assert.deepEqual(app.store.files.get(NAME), MODEL.slice(0, 7));
  assert.ok(app.store.operations.some((op) => op.name === NAME && op.action === "abort"));
  assertReleased(reply);
});

test("storage failures preserve the previous prefix and release both stream resources", async (t) => {
  for (const action of ["open", "seek", "write", "close"]) {
    await t.test(action, async () => {
      const saved = storage([[NAME, MODEL.subarray(0, 7)]]);
      saved.failNext(action);
      const reply = remaining(7);
      const app = await loader([reply], saved);
      await assert.rejects(app.ensure(), new RegExp(`storage ${action} failed`));
      assert.deepEqual(saved.files.get(NAME), MODEL.slice(0, 7));
      assert.equal(app.requests.length, 1);
      assertReleased(reply);
      if (action !== "open") assert.ok(saved.operations.some((op) => op.name === NAME && op.action === "abort"));
    });
  }
});

test("retry exhaustion leaves the latest committed prefix available to a later session", async () => {
  const replies = Array.from({ length: 4 }, (_, index) => response(
    [MODEL.subarray(index * 5, (index + 1) * 5)],
    index === 0 ? { error: new Error("offline") } : {
      status: 206,
      headers: { "content-range": `bytes ${index * 5}-46/47` },
      error: new Error("offline"),
    },
  ));
  const app = await loader([...replies]);
  await assert.rejects(app.ensure(), /interrupted at 20 of 47 bytes/);
  assert.deepEqual(app.store.files.get(NAME), MODEL.slice(0, 20));
  assert.equal(app.store.marker().sha256, null);
  assert.deepEqual(app.delays.filter((delay) => delay > 0), [2000, 8000, 30000]);
  for (const reply of replies) assertReleased(reply);
  const later = await loader([remaining(20)], app.store);
  await later.ensure();
  assertVerified(app.store);
});

test("a full-sized interrupted corrupt file cannot reuse an old warm-cache certificate", async () => {
  const corrupt = MODEL.slice();
  corrupt[20] ^= 255; // keep the endpoint proofs identical to the pinned model
  const priorMarker = new TextEncoder().encode(JSON.stringify({
    ...SPEC,
    head: sha256(MODEL.subarray(0, 4)),
    tail: sha256(MODEL.subarray(MODEL.length - 4)),
  }));
  const reply = response([corrupt.subarray(7)], {
    status: 206,
    headers: { "content-range": "bytes 7-46/47" },
    error: new TypeError("connection reset after last chunk"),
  });
  const app = await loader([reply], storage([[NAME, MODEL.subarray(0, 7)], [MARKER, priorMarker]]));
  await assert.rejects(app.ensure(), /does not match pin/);
  assert.equal(app.requests.length, 1, "retry rehashes the full local file before another fetch");
  assert.equal(app.store.files.has(NAME), false);
  assert.equal(app.store.marker().sha256, null);
  assert.ok(!app.progress.some((event) => event.phase === "verified" || event.phase === "cached"));
  assertReleased(reply);
});

test("full verification rejects middle-byte cache damage even with matching endpoints", async () => {
  const store = storage();
  const cold = await loader([response([MODEL])], store);
  await cold.ensure();
  const middle = Math.floor(MODEL.length / 2);
  store.files.get(NAME)[middle] ^= 1;
  const warm = await loader([], store, { ...SPEC, verifyFullOnLoad: true });
  await assert.rejects(warm.ensure(), /does not match pin/);
  assert.equal(store.files.has(NAME), false);
  assert.equal(warm.requests.length, 0);
});

test("the lightweight playground pins both tiny weights to the native distributions", async () => {
  const { MODELS } = await import("../model-manifest.js");
  for (const id of ["tiny-en", "tiny"]) {
    const [native] = JSON.parse(readFileSync(
      new URL(`../../models/whisper-${id}-manifest-v1.json`, import.meta.url), "utf8",
    )).files;
    const { weights, sidecars, downloadUrl } = MODELS[id];
    assert.equal(weights.name, native.filename);
    assert.equal(weights.bytes, native.size);
    assert.equal(weights.sha256, native.sha256);
    assert.equal(downloadUrl, native.url);
    assert.equal(weights.verifyFullOnLoad, true);
    assert.deepEqual(sidecars, []);
  }
});
