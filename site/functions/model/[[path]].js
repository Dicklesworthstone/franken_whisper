// Same-origin model proxy (Cloudflare Pages Function).
//
// Upstreams send no CORS headers (GitHub) or would widen the page's CSP
// (Hugging Face), so this function forwards /model/<model>/<file> to pinned
// upstream URLs and the page keeps `connect-src 'self'`. It is a model
// mirror, not an open proxy: only the allow-listed files forward, and only
// the Range request header crosses.
//
// Each file lists upstreams in preference order. Hugging Face first: its CDN
// absorbs load that made GitHub releases return 5xx under concurrent
// downloads. The org repo (Dicklesworthstone/franken-whisper-models) is the
// canonical home (the eigenvalue repo was moved into the org via the HF
// repos/move API on 2026-08-13; the old user-repo URLs redirect, so that
// entry stays as a live fallback), and the GitHub release remains the last
// resort.
const HF_ORG = "https://huggingface.co/Dicklesworthstone/franken-whisper-models/resolve/main/";
const HF_EIGEN = "https://huggingface.co/eigenvalue/franken-whisper-sortformer/resolve/main/";
const GH_SORTFORMER =
  "https://github.com/Dicklesworthstone/franken_whisper/releases/download/sortformer-v2.1-f32-v1/";

const FILES = {
  "tiny/ggml-tiny.bin": [
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-tiny.bin",
    "https://github.com/Dicklesworthstone/franken_whisper/releases/download/whisper-tiny-f16-v1/ggml-tiny.bin",
  ],
  "tiny-en/ggml-tiny.en.bin": [
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-tiny.en.bin",
    "https://github.com/Dicklesworthstone/franken_whisper/releases/download/whisper-tiny-en-f16-v1/ggml-tiny.en.bin",
  ],
  "whisper/ggml-large-v3-turbo.bin": [
    // The canonical upstream our manifest pins (same sha256, verified):
    // whisper.cpp's own model repo on Hugging Face.
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
    "https://github.com/Dicklesworthstone/franken_whisper/releases/download/whisper-large-v3-turbo-f16-v1/ggml-large-v3-turbo.bin",
  ],
  // The q8_0 lane (bd-3be3): canonical upstream first (the repo our manifest
  // pin came from), then our org mirror (sha-verified byte-identical copy,
  // uploaded 2026-08-13) so a ggerganov-repo outage can't strand the page.
  "whisper/ggml-large-v3-turbo-q8_0.bin": [
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin",
    `${HF_ORG}ggml-large-v3-turbo-q8_0.bin`,
  ],
  "sortformer/weights.safetensors": [
    `${HF_ORG}weights.safetensors`,
    `${HF_EIGEN}weights.safetensors`,
    `${GH_SORTFORMER}weights.safetensors`,
  ],
  "sortformer/conversion-receipt.json": [
    `${HF_ORG}conversion-receipt.json`,
    `${HF_EIGEN}conversion-receipt.json`,
    `${GH_SORTFORMER}conversion-receipt.json`,
  ],
  // FastEnhancer-S denoiser (838 KB; default pipeline stage, bd-z6kz).
  "denoiser/fastenhancer-s-48k-denoise.safetensors": [
    `${HF_ORG}fastenhancer-s-48k-denoise.safetensors`,
    `${HF_EIGEN}fastenhancer-s-48k-denoise.safetensors`,
  ],
};

export async function onRequest({ request, params }) {
  const parts = Array.isArray(params.path) ? params.path : [params.path];
  if (parts.length !== 2) return new Response("not found", { status: 404 });
  const upstreams = FILES[parts.join("/")];
  if (!upstreams) return new Response("not found", { status: 404 });

  const headers = request.headers.has("range") ? { range: request.headers.get("range") } : {};
  let last = null;
  for (const url of upstreams) {
    let resp;
    try {
      resp = await fetch(new Request(url, { method: "GET", headers, redirect: "follow" }));
    } catch {
      last = "network error";
      continue;
    }
    if (resp.status === 200 || resp.status === 206) {
      const out = new Headers();
      for (const name of ["content-length", "content-range", "accept-ranges", "etag"]) {
        const value = resp.headers.get(name);
        if (value) out.set(name, value);
      }
      out.set("content-type", "application/octet-stream");
      // Immutable pinned artifacts: cache aggressively (the loader verifies
      // every byte against sha256 pins regardless of where they came from).
      out.set("cache-control", "public, max-age=31536000, immutable");
      return new Response(resp.body, { status: resp.status, headers: out });
    }
    last = resp.status;
    // Drain the failed body so the subrequest slot frees promptly.
    try {
      await resp.body?.cancel();
    } catch {
      /* already closed */
    }
  }
  return new Response(`every upstream failed (last: ${last})`, { status: 502 });
}
