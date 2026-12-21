/* fw_ios.h — the C ABI of fw-ios, the franken_whisper engine as a static
 * library for iOS. This header is the contract the Swift side reads; keep it
 * in lockstep with fw-ios/src/lib.rs (the stated source of truth for
 * behavior).
 *
 * ── Contract ──────────────────────────────────────────────────────────────
 *
 * Return codes (int32_t): 0 = success. Non-zero values are stable:
 *   1 generic failure          2 usage (NULL/malformed argument, bad options)
 *   3 model file I/O           4 input decode / invalid audio or request
 *   5 unsupported on target    6 cancelled by host
 * Pointer-returning entry points return NULL on failure. In every failure
 * case a human-readable reason is available from fw_last_error_message().
 *
 * Ownership:
 *   - `char **out_json` results are OWNED BY THE CALLER; release each with
 *     fw_string_free() exactly once.
 *   - `const char *` returns are owned by the library (fw_last_error_message,
 *     fw_version) or by the engine handle (fw_engine_info_json — valid only
 *     until fw_engine_close).
 *
 * Threading: FwEngine is NOT thread-safe. Serialize every call that takes an
 * engine handle (the app wraps the handle in a Swift actor). The global
 * entry points (callbacks, cancel, error message) are safe from any thread;
 * fw_last_error_message reports the calling thread's last error.
 *
 * Callbacks are invoked from whichever thread runs the engine (decode loop /
 * load). They must be thread-safe and non-blocking. A callback may clear or
 * replace itself, but must not invoke engine work recursively. Clear a callback
 * (func = NULL) before releasing its ctx; clearing from another thread waits
 * for an in-flight callback to return.
 *
 * Cancellation: fw_request_cancel() sets a process-wide flag checked at the
 * engine's cooperative checkpoints; the in-flight call returns code 6. Call
 * fw_reset_cancel() before the next run. A live decode with its own cancellation
 * token checks that token independently of the process-wide flag.
 *
 * Typical session:
 *   engine = fw_engine_open("/…/ggml-large-v3-turbo-q8_0.bin");
 *   fw_engine_load_sortformer(engine, receipt_path, package_path); // optional
 *   fw_engine_load_denoiser(engine, denoiser_path);                // optional
 *   fw_stage_pcm(engine, pcm, n, true, &stage_json);   // or fw_stage_audio_file
 *   fw_run_prepared(engine, "{\"diarize\":true}", &result_json);
 *   fw_string_free(stage_json); fw_string_free(result_json);
 *   fw_engine_close(engine);
 */

#ifndef FW_IOS_H
#define FW_IOS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque engine handle: whisper model + optional Sortformer diarizer +
 * optional FastEnhancer denoiser + the staged PCM between fw_stage_* and
 * fw_run_prepared. */
typedef struct FwEngine FwEngine;
typedef struct FwLiveCancellation FwLiveCancellation;

/* ── Diagnostics ────────────────────────────────────────────────────────── */

/* The calling thread's last error message. Never NULL; empty string when no
 * error has been recorded. Valid until the next library call on this
 * thread. */
const char *fw_last_error_message(void);

/* The crate version, e.g. "0.1.0". Static lifetime. */
const char *fw_version(void);

/* ── Engine lifecycle ───────────────────────────────────────────────────── */

/* Parse and load a whisper ggml model (.bin; f16 or q8_0) from an absolute
 * path. Multi-second on a phone; call off the main thread. Set FW_STREAM_LOAD
 * (via setenv, before the FIRST engine call of the process) to pread tensors
 * instead of holding the file as one resident blob during load.
 * Returns NULL on failure. */
FwEngine *fw_engine_open(const char *model_path);

/* Same handle ownership. An operation-local token can cancel the scan or
 * weight hydration. Retain it until return. On cancellation no handle is
 * returned; NULL token preserves fw_engine_open's uncancellable behavior. */
FwEngine *fw_engine_open_with_cancel(const char *model_path,
                                     const FwLiveCancellation *token);

/* Release an engine and everything it holds (model, diarizer, denoiser,
 * staged PCM). NULL is a no-op; closing twice is undefined. */
void fw_engine_close(FwEngine *engine);

/* Model info JSON: {crate_version, n_vocab, n_audio_layer, n_text_layer,
 * n_mels, multilingual, default_threads}. Owned by the engine; valid until
 * fw_engine_close. Returns "{}" for NULL. */
const char *fw_engine_info_json(const FwEngine *engine);

/* Authenticate and load the Sortformer diarization package from absolute
 * paths (conversion-receipt JSON + weights.safetensors) — the same trust-root
 * verification chain the CLI runs. ~0.5 GB resident once loaded. */
int32_t fw_engine_load_sortformer(FwEngine *engine,
                                  const char *receipt_path,
                                  const char *package_path);

/* Hydrate the FastEnhancer-S denoiser from its pinned artifact (838 KB). */
int32_t fw_engine_load_denoiser(FwEngine *engine, const char *artifact_path);

/* 1 when the respective optional component is loaded, else 0. */
int32_t fw_engine_has_sortformer(const FwEngine *engine);
int32_t fw_engine_has_denoiser(const FwEngine *engine);

/* ── Staging (stage once, then run) ─────────────────────────────────────────
 *
 * Both stagers return {"audio_sec": …, "skipped_leading_sec": …,
 * "denoised": bool, "waveform_peaks": [0..1, ...]}. The array holds absolute
 * peaks in up to 96 equal-duration bins across the trimmed, conditioned PCM.
 * The app also uses the duration to size its progress model (whisper decodes
 * 30-second windows sequentially: ceil(audio_sec / 30) windows) before the
 * long stage starts. Denoise runs only when requested AND a denoiser is
 * loaded. Leading silence is trimmed before the model hears anything; every
 * emitted timestamp gets the offset added back. Staged PCM is consumed by
 * the next fw_run_prepared. Cancellation is checked between file packets
 * and before and after each denoising chunk. A cancelled stage returns 6
 * without replacing staged PCM. */

/* Decode an audio file held in memory (mp3/m4a/aac/wav; `ext` is a lowercase
 * extension hint, "" lets the demuxer probe) to 16 kHz mono and stage it.
 * Compiled for iOS targets; on other targets returns 5 (unsupported). */
int32_t fw_stage_audio_file(FwEngine *engine,
                            const uint8_t *bytes, size_t len,
                            const char *ext,
                            bool denoise,
                            char **out_json);

/* Stage 16 kHz mono f32 PCM in [-1, 1] (e.g. a microphone capture). */
int32_t fw_stage_pcm(FwEngine *engine,
                     const float *pcm, size_t len,
                     bool denoise,
                     char **out_json);

/* ── The run ────────────────────────────────────────────────────────────────
 *
 * options_json (NULL or "" = all defaults; unknown keys are rejected):
 *   {
 *     "language": "en" | null,        // null/"auto" = auto-detect
 *     "initial_prompt": "…" | null,
 *     "custom_vocab": {"phrases":["FrankenWhisper"],"bias":2} | null,
 *     "translate": false,
 *     "translation_model_path": null, // optional pinned ggml-tiny.bin for translate=true
 *     "diarize": false,               // needs fw_engine_load_sortformer
 *     "timestamps": true,
 *     "word_timestamps": false,       // DTW word timings -> "words"
 *     "beam_size": 1,                 // clamped [1,8]; 1 = greedy
 *     "n_threads": 4                  // default: engine host policy
 *   }
 *
 * An explicit translation model is verified for exact size and SHA-256 before
 * staged PCM is consumed. Its weights are released after ASR. The engine
 * retains its original weights, denoiser and diarizer for later runs. Without
 * a translation model path, translate requires a translation-capable primary.
 * custom_vocab uses the selected model's tokenizer. Bias (default 2, range
 * 0..5) favors matching phrase continuations without using prompt tokens.
 * The list accepts 1..512 phrases, at most 256 UTF-8 bytes per phrase and
 * 64 KiB total. Invalid vocabulary leaves the staged PCM available to retry.
 *
 * Result JSON:
 *   {
 *     "language": "en",
 *     "segments": [{start_sec, end_sec, text, speaker, confidence}, …],
 *     "turns": [{start_ms, end_ms, speaker_ref?, …}, …],          // diarize
 *     "speaker_segments": [{start_sec, end_sec, speaker, text, …}, …],
 *     "mixed_speaker_segment_indices": [...],
 *     "overlap_suspected_segment_indices": [...],
 *     "words": [[{text, start_sec, end_sec}, …], …] | null,       // per segment
 *     "dropped_windows": 0,
 *     "dropped_window_details": [{start_sec, end_sec, reason,
 *                                 no_speech_prob, avg_logprob, retried}, …],
 *     "audio_sec": 12.3,
 *     "skipped_leading_sec": 0.0,
 *     "diarization_error": "…" | null
 *   }
 *
 * Speaker runs can split a decoder segment at an aligned word boundary.
 * The words array and mixed/overlap indices refer to the original segments.
 * Diarization may compute DTW internally with supported model families;
 * only an explicit word_timestamps request includes the words array.
 *
 * Diarization degrades, transcription does not: requesting diarize without a
 * loaded diarizer fails fast (code 4) BEFORE the decode starts, but a
 * diarize-stage failure AFTER a successful decode (e.g. audio beyond
 * Sortformer's two-hour capacity) returns the finished speakerless
 * transcript with the reason in "diarization_error" instead of discarding
 * minutes of work. Cancellation always aborts the whole call (code 6).
 *
 * Live-transcript timebase: segments streamed through the segments callback
 * are in the TRIMMED timebase; only the final result adds
 * skipped_leading_sec back. Hosts displaying live times should add the
 * staging response's skipped_leading_sec themselves.
 *
 * Long-running: minutes for long audio. Run off the main thread; watch the
 * progress callback ("encoder_window" spans count decode windows) and the
 * segments callback (one JSON array per finished window, the live
 * transcript). */
int32_t fw_run_prepared(FwEngine *engine,
                        const char *options_json,
                        char **out_json);

/* Decode one live utterance: in segment grain only its currently UNCOMMITTED
 * slice, in word grain all of it from its start. The host owns capture, VAD,
 * and its session clock; Rust owns decoding and the exact AlignAtt durability
 * decision shared with `fw robot listen`.
 *
 * options_json (NULL or "" = defaults; unknown keys rejected):
 *   {"language":null,"initial_prompt":null,"custom_vocab":null,"end_of_utterance":false,
 *    "alignatt_holdback_ms":200,"alignatt_grain":"segment","committed_words":null,"n_threads":4}
 *
 * Mid-utterance calls use dynamic AudioCtx and the real attention tap. The
 * result separates append-only `commit_text` from mutable `partial_tail` and
 * reports `commit_through_sec` relative to THIS PCM slice. Endpoint calls use
 * full encoder context and commit the complete remaining transcript. Result:
 *   {language, commit_text, commit_through_sec, partial_tail, commit_tokens,
 *    commit_confidence, holdback, continuation_separator, committed_words,
 *    end_of_utterance, dropped_windows}
 * dropped_window_details gives their times relative to the supplied PCM slice.
 * dropped_windows counts omitted windows in THIS decode. Subsequent previews
 * can recover them. A nonzero endpoint count means commit_text contains only
 * the surviving words and can be empty.
 *
 * `alignatt_grain` accepts "segment" (default) or "word". Word mode runs DTW
 * so stable words can commit before their segment ends. The audio left after
 * a word is too short to recognize by itself, so every word-mode call takes
 * the utterance from its start and releases only the words that are new. Pass
 * each result's committed_words, unread, with the next call for the SAME
 * utterance, including its endpoint; null starts an utterance. Keep the
 * utterance's own committed words out of initial_prompt. Segment mode returns
 * null and rejects anything else.
 * Both modes finalize the complete remainder at the endpoint.
 * Save continuation_separator after a nonempty commit for the next nonempty
 * commit in the SAME utterance, including its endpoint: "" preserves adjacent
 * Unicode groups, other strings preserve source whitespace, null selects the
 * ordinary space separator. Empty held steps keep the saved value unchanged.
 * Reset it at a new utterance; queued endpoints retain their own saved value.
 * custom_vocab has the same meaning and limits as fw_run_prepared.
 *
 * `alignatt_holdback_ms` is bounded to 0..300000 and 0 retains a one-frame
 * safety floor, matching the core live driver.
 *
 * `pcm` is 16 kHz mono f32. A step requires at least 0.5 seconds; an endpoint
 * accepts any non-empty remainder. The result string is caller-owned and must
 * be released with fw_string_free(). */
int32_t fw_live_decode_pcm(FwEngine *engine,
                           const float *pcm, size_t len,
                           const char *options_json,
                           char **out_json);

/* Per-call cancellation for background live decoding. A token starts clear,
 * is sticky once requested and may be signalled from any thread. Keep it
 * alive until the decode and all uses return, then free it once.
 * NULL selects the same process-wide flag as fw_live_decode_pcm. */
FwLiveCancellation *fw_live_cancel_create(void);
void fw_live_cancel_request(const FwLiveCancellation *token);
bool fw_live_cancel_requested(const FwLiveCancellation *token);
void fw_live_cancel_free(FwLiveCancellation *token);
int32_t fw_live_decode_pcm_with_cancel(FwEngine *engine,
                                       const float *pcm, size_t len,
                                       const char *options_json,
                                       const FwLiveCancellation *token,
                                       char **out_json);

/* ── Progress + live transcript ─────────────────────────────────────────── */

/* Engine heartbeat: named spans with a value (milliseconds for engine perf
 * spans such as "encoder_window"; a 0..1 fraction for "audio:denoise";
 * 0.0 for bare stage markers like "whisper:weights", "sortformer:diarize",
 * "done"). Invoked from the engine's thread. */
typedef void (*FwProgressFn)(void *ctx, const char *span, double value);

/* Live transcript: one JSON array of segments per finished decode window,
 * emitted while fw_run_prepared is still running. */
typedef void (*FwSegmentsFn)(void *ctx, const char *segments_json);

/* Install/replace/clear (func = NULL) the process-wide callbacks. `ctx` is
 * never dereferenced by the library, only handed back to `func`. */
void fw_set_progress_callback(FwProgressFn func, void *ctx);
void fw_set_segments_callback(FwSegmentsFn func, void *ctx);

/* ── Cancellation ───────────────────────────────────────────────────────── */

/* Request cooperative cancellation of the in-flight engine call (it returns
 * code 6 at its next checkpoint). Process-wide and sticky: call
 * fw_reset_cancel() before the next run. Safe from any thread. */
void fw_request_cancel(void);
void fw_reset_cancel(void);

/* ── Memory ─────────────────────────────────────────────────────────────── */

/* Release a string this library returned through a `char **` out-parameter.
 * NULL is a no-op. */
void fw_string_free(char *s);

#ifdef __cplusplus
}
#endif

#endif /* FW_IOS_H */
