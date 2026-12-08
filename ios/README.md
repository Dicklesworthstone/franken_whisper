# FrankenWhisper for iOS

The browser playground as a native SwiftUI app: download the models once, then
record or import audio or video and get a speaker-attributed transcript entirely
on device — the same pure-Rust engine (`src/native_engine`) the CLI and the
website run, compiled for the phone through the `fw-ios` boundary crate.

In Shortcuts, pass a recording or file to **Transcribe Audio File** and use
its text output in the next action. Download or import Whisper large-v3-turbo
once in the app first. The action opens FrankenWhisper, transcribes in the
recording's original language and leaves the current project and history intact.

Videos from Photos, Files, and the Share sheet keep their pixels on the device.
AVFoundation extracts a local audio track for the Rust engine; the original
video is retained only in the app's purgeable cache. Decoder-provided DTW word
alignment powers an optional Subtitle Studio with a live preview, four polished
starting looks, font/size/text/highlight/backdrop controls, and word-level
karaoke glow/pop animation. The burned H.264/QuickTime export can be shared or
saved to Photos. FrankenWhisper refuses to fabricate karaoke timing when a
decoder result does not contain real alignment data.

From another app’s Share sheet, choose **Transcribe with FrankenWhisper**.
**Send for later** keeps one audio or video file ready for the next time
FrankenWhisper can import it. **Send and open FrankenWhisper** also requests an
immediate app switch. If the host declines the switch, open FrankenWhisper
manually. If a file is already waiting, import it before sending another.

With history enabled, file, video, and recording transcriptions save the first
completed speech window to Recent transcripts. Further windows refresh that
partial transcript at most once every 15 seconds. If the app closes early,
reopen Recent transcripts to read or export the last saved progress. Finishing
the run replaces the partial with the final transcript. Turning history off
during a run discards its checkpoint and stops saving that run. The library
retains the newest 20 Markdown transcripts for up to 14 days. Source media,
prompts, and word-level timing stay out of history. Device backups exclude it.

## Building

```bash
# 1. Build the Rust engine for device + simulator and assemble FwCore.xcframework
ios/build-rust.sh

# 2. Generate the Xcode project (only needed after project.yml changes)
cd ios && xcodegen generate

# 3. Build/run
xcodebuild -project FrankenWhisper.xcodeproj -scheme FrankenWhisper \
  -destination "generic/platform=iOS Simulator" CODE_SIGNING_ALLOWED=NO build
# or open FrankenWhisper.xcodeproj in Xcode and run on a device/simulator.
```

Requirements: Xcode with the iOS platform installed, `xcodegen` (brew), and the
`aarch64-apple-ios` / `aarch64-apple-ios-sim` Rust targets (the script adds
them). Simulator builds are arm64-only (Apple Silicon hosts); an Intel host
would need the `x86_64-apple-ios` Rust target added to `build-rust.sh`.

### Mac microphone access

The Catalyst build uses `FrankenWhisper-Mac.entitlements`. App Sandbox needs
`com.apple.security.device.microphone`; the separate Hardened Runtime
`com.apple.security.device.audio-input` entitlement does not replace it. Keep
both enabled and keep `NSMicrophoneUsageDescription` in the app's Info.plist.
Record and Live request permission before starting capture. After a denial,
enable FrankenWhisper in **System Settings → Privacy & Security → Microphone**
and try again.

Validate a signed Catalyst build before release; an unsigned build does not
prove that these entitlements reach the installed app:

```bash
codesign -d --entitlements :- /path/to/FrankenWhisper.app
```

The signed entitlement dictionary must include the sandbox and both microphone
keys above with boolean `true` values. For a fresh-prompt test on a development
Mac, quit the app and run
`tccutil reset Microphone com.frankenwhisper.FrankenWhisper` (this resets only
this app's microphone choice). Relaunch the signed app, click Record, allow
access, and verify the level meter and captured speech. Separately deny access
and verify the recovery instructions; re-enabling access must allow a retry.

## App Store archive

```bash
xcodebuild -project ios/FrankenWhisper.xcodeproj -scheme FrankenWhisper \
  -configuration Release -destination "generic/platform=iOS" \
  -archivePath "$PWD/ios/build/FrankenWhisper.xcarchive" archive

xcodebuild -exportArchive \
  -archivePath "$PWD/ios/build/FrankenWhisper.xcarchive" \
  -exportPath "$PWD/ios/build/export" \
  -exportOptionsPlist ios/AppStoreExportOptions.plist
```

The export configuration preserves the checked-in marketing version and build
number instead of letting App Store Connect renumber the binary.

## Live dictation keyboard (1.1)

The containing app now has a low-latency dictation lane backed by the pinned
74 MB multilingual Whisper tiny package. It keeps an explicitly activated,
visible microphone session alive for at most one hour, splits speech at
natural pauses, and decodes each bounded phrase through the same local Rust
engine. The custom keyboard inserts the fast model's committed text into the
current field and can display phrase reviews from the shared App Group. While listening, the app
also publishes a normalized level plus 14 real frequency bands so the keyboard
can render the captured signal without exposing raw microphone samples.

iOS does not allow keyboard extensions to use the microphone. The first Start
therefore opens FrankenWhisper for one visible activation; after the user
returns, subsequent Start/Finish commands stay in the keyboard for the life of
that one-hour session. Between utterances the microphone remains visibly
active but incoming samples are discarded. The keyboard requires Full Access
because Apple gates App Group access behind that switch. It uses the expanded
sandbox only for this local command/transcript handoff: the extension contains
no network client and never receives audio or model bytes. Background audio
mode exists solely to keep that explicit recording session alive across apps.

If microphone updates stop arriving, the keyboard pauses automatic insertion
and offers **Check dictation**. Open it to inspect the committed words. A fresh
microphone update resumes delivery, including during silence. Once the mic
stops, only the field that observed capture can receive final words automatically.

If you switch fields or the host app gives the keyboard insufficient context
to confirm an insertion, open the **Recover dictation** (•••) menu. You can
insert the remaining text into the current field, mark the last insertion as
received if you see it in the document, or copy the full current dictation.
The keyboard remembers its position across restarts. Its private receipt
stores the session, document identifier and character offsets. The transcript
remains in the local handoff across a containing-app restart. If capture was
interrupted, reopen FrankenWhisper to recover the committed prefix and review
any missing speech. Starting another dictation keeps the previous one available
for manual recovery. **Clear dictation text** removes both and their reviews.

Open **Phrase review** in Live Dictation or **Review phrases** in the keyboard
menu to compare each original phrase with the local large model's result. The
fast text can reach the host app while the review is pending. On a cold
keyboard start, the first closed phrase can load an already verified
large-v3-turbo model in the background. An unavailable model, a full review
queue or an interrupted pass leaves the original available and shows the
review status. If the fast decoder fails, capture stops and any already closed
phrases with retained audio can still be recovered from the quality pass.

You can copy either version. After dictation ends, expand **Transcript with
available suggestions** to preview and copy the complete dictation with the
retained corrections in capture order. Unreviewed text stays in the copy.
To replace an inserted phrase, select its exact
original in the host field, tap **Refresh** in the review panel and choose
**Replace selected original**. Undo works by selecting the replacement. These
actions require the keyboard to verify the document, delivery receipt and
surrounding dictation. When a host supplies insufficient context, use Copy.
The current and previous dictations retain bounded review history for manual
recovery across app launches. Use **Clear dictation text** to erase them.

## How it hangs together

- **`fw-ios/`** (repo root) is the boundary crate: a `staticlib` that mounts
  the parent's engine sources by `#[path]` (the fw-wasm recipe) and exposes
  the C ABI documented in `fw-ios/include/fw_ios.h` — engine open/close,
  Sortformer + denoiser load, PCM/file staging, the fused run, progress and
  live-transcript callbacks, cooperative cancel.
- **Models are downloaded, never bundled** (`Sources/ModelStore.swift`):
  Whisper large-v3-turbo **q8_0** (874 MB, the browser lane's
  transcript-identical quantization), multilingual Whisper **tiny f16** (74 MB,
  realtime/keyboard speed lane), the Sortformer diarizer package (492 MB +
  receipt), and the FastEnhancer denoiser (838 KB) — resumable
  32 MiB ranged downloads, SHA-256 pinned to `site/model-manifest.js`,
  stored in Application Support, excluded from iCloud backup.
- **Memory**: the q8_0 weights stay block-resident (the `target_os = "ios"`
  arms of the wasm q8 lane in `src/native_engine/{encoder,decoder}.rs`), and
  `FW_STREAM_LOAD=1` (set in `FrankenWhisperApp.init`) preads tensors at load
  instead of holding the file as a blob. Working set is roughly 0.9 GB
  (whisper) + 0.5 GB (Sortformer); the entitlement requests the increased
  memory limit, which needs that capability on your signing profile for
  device runs.
- **Two accuracy classes**: ordinary transcription never changes model or
  options; it remains on large-v3-turbo with optional denoising, timestamps,
  and Sortformer. Realtime/keyboard work uses a separate resident tiny handle,
  greedy text-only decode, and no diarization. `FW_IOS_LIVE_FAST_MODEL=0` is
  the diagnostic kill switch that routes live work back through the established
  large-model path.
- **Live transcript**: the batch engine's per-window segment feed and span
  heartbeat (`src/native_engine/plat.rs`, `ios_hooks`) stream through the
  C callbacks into the UI, so text appears window by window and the progress
  bar counts real `encoder_window` events.
- **Live / Keyboard AlignAtt**: the host-pushed microphone lane calls
  `fw_live_decode_pcm` over only the uncommitted utterance slice. Mid-utterance
  decodes use the core's dynamic encoder context, attention tap, and the exact
  AlignAtt policy shared with `fw robot listen`, keeping mutable preview text
  separate from append-only committed text. Endpoint decodes restore full
  context before committing the remainder. In Live Dictation, select **Word**
  to align individual words during previews. **Segment** is the default.
- **Speaker names, like the website**: an optional pre-run names field feeds
  Whisper's decoding prompt (so names come out spelled right) and then labels
  the detected `SPEAKER_NN` lanes in order of first appearance; after a run,
  each voice can be renamed in place. Names flow into every export.
- **Transcribe or translate**: the batch workspace exposes the native Whisper
  task directly. Source-language transcription remains the default; Translate
  to English is an explicit opt-in, runs through the same local Rust decoder,
  and is labeled in the result and human-readable exports.
- **Advanced decoding without clutter**: a compact disclosure exposes the
  native engine's byte-identical greedy default, its real beam-5 careful mode,
  and a batch context prompt that can include speaker names. Domain vocabulary
  is separate: enter one phrase per line under Advanced decoding or Live →
  Domain vocabulary. A comma belongs to the phrase. The decoder biases an
  already-matched phrase continuation without using prompt tokens. Bias defaults
  to 2 (range 0–5). Each batch or armed keyboard service snapshots the list;
  fast previews, endpoints and queued quality reviews use that service's terms.
  The list stays in the containing workspace's memory. End the keyboard service
  to edit it. Shortcuts transcriptions use their own default options.
- **Exports**: a styled self-contained HTML page and GitHub-flavored Markdown
  (both matching the browser demo's exports), plus plain text; SRT and JSON
  live behind the "More" menu. Video results additionally offer an entirely
  local caption burn-in with real word-timed karaoke animation.
- **Capture** is an `AVAudioEngine` tap converted to 16 kHz mono f32
  (`Sources/AudioRecorder.swift`); imported audio decodes in Rust via the same
  symphonia path the browser uses, while imported video audio is extracted by
  AVFoundation into a cache-scoped M4A before entering that same engine.

## Notes

- `FwCore.xcframework` and `FrankenWhisper.xcodeproj` are generated. The
  `project.yml`, Swift sources, privacy manifest, app-icon catalog, entitlement,
  and App Store export options are the reviewable release sources.
- On-device speed on A17/A18-class hardware is unmeasured; the app shows the
  measured wall time and RTF after each run and claims nothing else.
- The Sortformer diarizer is development-uncertified upstream and capped at
  four anonymous lanes; the app repeats that caveat in the result footer and
  never presents a lane count as a true speaker count.
- Nothing leaves the device after the one-time model download: no accounts,
  no telemetry, no cloud.
