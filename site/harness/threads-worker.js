// Harness worker: the threaded lane end to end with the REAL models, served
// same-origin by serve.mjs. No OPFS (the model arrives as one ArrayBuffer and
// feeds the streamed loader through the same __fwModelReadAt hook the
// production worker registers over its OPFS handle).
const post = (m) => self.postMessage(m);
const stage = (s) => post({ stage: s });

try {
  stage("boot");
  if (self.crossOriginIsolated !== true) throw new Error("not crossOriginIsolated");
  const pkg = await import("../pkg-threaded/fw_wasm.js");
  await pkg.default();
  if (!(pkg.wasm_memory().buffer instanceof SharedArrayBuffer)) {
    throw new Error("threaded module got a non-shared memory");
  }
  globalThis.__fwStage = (s) => stage(`engine:${s}`);

  // Arm FIRST: the engine's model load initializes rayon's global pool
  // implicitly (rayon::join in the weight build), and a global pool can only
  // be built once — arming later hits "already initialized". The
  // parked-worker/grow hazard is what this harness exists to test.
  stage("arm thread pool");
  await pkg
    .initThreadPool(Math.max(1, Math.min((navigator.hardwareConcurrency ?? 4) - 1, 8)))
    .catch((e) => {
      throw new Error(
        `initThreadPool: ${e?.message ?? e} :: ${String(e?.stack ?? "").slice(0, 300)}`,
      );
    });

  stage("fetch turbo (1.5 GB, local)");
  const turbo = new Uint8Array(await (await fetch("/local/turbo.bin")).arrayBuffer());
  globalThis.__fwModelReadAt = (offset, len) => turbo.subarray(offset, offset + len);
  stage("load whisper (streamed)");
  pkg.set_now_micros(Math.trunc(performance.now() * 1000));
  pkg.load_whisper_streamed(turbo.byteLength);

  // One staged recording must survive correctable errors without another
  // audio decode or model invocation. The final retry uses the same samples.
  const clip = new Uint8Array(await (await fetch("/local/clip.bin")).arrayBuffer());
  const prepareStarted = performance.now();
  pkg.decode_audio(clip, "mp3", true);
  const prepareMs = performance.now() - prepareStarted;
  const expectSetupError = (call, reason) => {
    try { call(); } catch (error) {
      if (reason.test(String(error?.message ?? error))) return;
      throw error;
    }
    throw new Error("Expected setup failure: " + reason);
  };
  expectSetupError(() => pkg.run_prepared(), /no diarizer loaded/i);
  expectSetupError(() => pkg.translate_prepared_to_english(), /non-turbo/i);
  expectSetupError(() => pkg.run_prepared_transcript(undefined, "not-a-language"), /language/i);
  expectSetupError(() => pkg.run_prepared_transcript(undefined, undefined, "x".repeat(66000)), /vocabulary/i);

  stage("fetch + load sortformer");
  const receipt = new Uint8Array(await (await fetch("/local/receipt.json")).arrayBuffer());
  const weights = new Uint8Array(
    await (await fetch("/local/sortformer.safetensors")).arrayBuffer(),
  );
  pkg.load_sortformer(receipt, weights);

  const threads = pkg.thread_count();

  stage(`transcribe+diarize (threads=${threads})`);
  pkg.set_now_micros(Math.trunc(performance.now() * 1000));
  const t0 = performance.now();
  const result = JSON.parse(pkg.run_prepared());
  const wallSec = (prepareMs + performance.now() - t0) / 1000;

  post({
    ok: threads > 1 && result.segments.length > 0,
    threads,
    wall_sec: Number(wallSec.toFixed(1)),
    audio_sec: Number(result.audio_sec.toFixed(1)),
    rt_ratio: Number((wallSec / result.audio_sec).toFixed(2)),
    dropped_windows: result.dropped_windows,
    speakers: [...new Set(result.speaker_segments.map((s) => s.speaker))],
    text: result.speaker_segments
      .map((s) => s.text.trim())
      .join(" ")
      .slice(0, 400),
  });
} catch (e) {
  post({ ok: false, error: String(e?.message ?? e) });
}
