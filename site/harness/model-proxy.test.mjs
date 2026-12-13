// Exercise the Pages handler with only the upstream network replaced.
import assert from "node:assert/strict";
import test from "node:test";
import { onRequest } from "../functions/model/[[path]].js";

function request(path, headers) {
  return onRequest({
    request: new Request(`https://example.test/model/${path.join("/")}`, { headers }),
    params: { path },
  });
}

test("a resumed tiny.en download survives a primary connection failure", async (t) => {
  const urls = [];
  t.mock.method(globalThis, "fetch", async (upstream) => {
    urls.push(upstream.url);
    assert.equal(upstream.headers.get("range"), "bytes=42-");
    assert.equal(upstream.headers.get("cookie"), null);
    if (urls.length === 1) throw new TypeError("connection reset");
    return new Response("bytes", {
      status: 206,
      headers: { "Content-Range": "bytes 42-46/47", "Content-Length": "5" },
    });
  });
  const result = await request(["tiny-en", "ggml-tiny.en.bin"], {
    Range: "bytes=42-", Cookie: "local-only=1",
  });
  assert.equal(urls.length, 2);
  assert.equal(new URL(urls[0]).hostname, "huggingface.co");
  assert.equal(new URL(urls[1]).hostname, "github.com");
  assert.equal(result.status, 206);
  assert.equal(result.headers.get("content-range"), "bytes 42-46/47");
  assert.equal(await result.text(), "bytes");
});

test("exhausted mirrors return a retryable failure and unknown files never fetch", async (t) => {
  const fetch = t.mock.method(globalThis, "fetch", async () => {
    throw new TypeError("network error");
  });
  assert.equal((await request(["tiny-en", "other.bin"])).status, 404);
  assert.equal(fetch.mock.callCount(), 0);
  assert.equal((await request(["tiny-en", "ggml-tiny.en.bin"])).status, 502);
  assert.equal(fetch.mock.callCount(), 2);
});

test("the multilingual route forwards byte ranges to its pinned multilingual mirrors", async (t) => {
  const urls = [];
  t.mock.method(globalThis, "fetch", async (upstream) => {
    assert.equal(upstream.headers.get("range"), "bytes=800-");
    urls.push(upstream.url);
    return new Response("data", { status: urls.length === 1 ? 404 : 206 });
  });
  assert.equal((await request(["tiny", "ggml-tiny.en.bin"])).status, 404);
  assert.equal((await request(["tiny", "ggml-tiny.bin"], { Range: "bytes=800-" })).status, 206);
  assert.equal(urls.length, 2);
  assert.match(urls[0], /5359861c739e955e79d9a303bcbc70fb988958b1\/ggml-tiny\.bin$/);
  assert.match(urls[1], /whisper-tiny-f16-v1\/ggml-tiny\.bin$/);
});
