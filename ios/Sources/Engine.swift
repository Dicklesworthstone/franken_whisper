// The Rust engine behind an actor: one handle, strictly serialized access,
// exactly the concurrency contract fw-ios/include/fw_ios.h documents.
//
// Progress plumbing: the engine's per-window heartbeat and live-transcript
// feed arrive through two process-wide C callbacks. The trampolines capture
// nothing (a C function pointer in Swift cannot). Admission keeps the
// current workspace's opaque ctx alive until both callback slots quiesce.

import FwCore
import Foundation

enum EngineError: LocalizedError {
    case native(code: Int32, message: String)
    case invalid(String)

    var errorDescription: String? {
        switch self {
        case .native(_, let message): message
        case .invalid(let message): message
        }
    }

    /// Code 6 is the header's stable "cancelled via fw_request_cancel".
    var isCancellation: Bool {
        if case .native(let code, _) = self { return code == 6 }
        return false
    }

    static func lastFromNative(code: Int32) -> EngineError {
        .native(code: code, message: String(cString: fw_last_error_message()))
    }
}

/// The ABI exposes one pair of callbacks and one sticky batch-cancel flag.
final class NativeEngineAdmission: @unchecked Sendable {
    static let shared = NativeEngineAdmission(installCallbacks: { EngineHooks.install($0) }) { cancelled in
        if cancelled { fw_request_cancel() } else { fw_reset_cancel() }
    }

    private let condition = NSCondition()
    private var active: EngineHooks?
    private var calls = 0
    private var waiting: [UUID] = []
    private let setNativeCancellation: @Sendable (Bool) -> Void
    private let installCallbacks: @Sendable (EngineHooks?) -> Void

    init(installCallbacks: @escaping @Sendable (EngineHooks?) -> Void = { _ in },
         setNativeCancellation: @escaping @Sendable (Bool) -> Void) {
        self.installCallbacks = installCallbacks
        self.setNativeCancellation = setNativeCancellation
    }

    var callbackOwner: EngineHooks? {
        condition.lock()
        defer { condition.unlock() }
        return active
    }

    /// No owner holds admission across a Swift suspension. The fast and
    /// quality handles in one workspace can still execute concurrently.
    func enter(_ workspace: EngineHooks, cancellation: LiveDecodeCancellation? = nil) throws {
        condition.lock()
        var ticket: UUID?
        defer {
            if let ticket, let index = waiting.firstIndex(of: ticket) {
                waiting.remove(at: index)
                condition.broadcast()
            }
            condition.unlock()
        }
        while true {
            if cancellation?.isCancelled ?? workspace.batchCancelled {
                throw EngineError.native(code: 6, message: "Cancelled before native engine admission.")
            }
            let available = active == nil || (active === workspace && calls > 0)
            if available && waiting.first == ticket { break }
            // A stream of same-window previews must not starve a waiting window.
            if ticket == nil {
                let id = UUID()
                waiting.append(id)
                ticket = id
            }
            condition.wait()
        }
        if active == nil {
            active = workspace
            installCallbacks(workspace)
            setNativeCancellation(workspace.batchCancelled)
        }
        calls += 1
    }

    func leave(_ workspace: EngineHooks) {
        condition.lock()
        defer { condition.unlock() }
        precondition(active === workspace && calls > 0)
        calls -= 1
        if calls == 0 {
            // Keep active retained and refuse even this owner's new work
            // while the native setters wait for in-flight callbacks. A
            // callback can request cancellation, so never wait under lock.
            condition.unlock()
            installCallbacks(nil)
            condition.lock()
            active = nil
            setNativeCancellation(false)
            condition.broadcast()
        }
    }

    func setCancelled(_ cancelled: Bool, for workspace: EngineHooks) {
        condition.lock()
        defer { condition.unlock() }
        workspace.batchCancelled = cancelled
        if active === workspace { setNativeCancellation(cancelled) }
        condition.broadcast()
    }

    func wakeCancelledLiveCalls() {
        condition.lock()
        condition.broadcast()
        condition.unlock()
    }
}

/// Handlers belong to a single workspace. Native worker threads can emit a
/// callback from a different thread than the one that entered the ABI.
final class EngineHooks: @unchecked Sendable {
    // Accessed only under this workspace's admission gate condition.
    fileprivate var batchCancelled = false
    private let lock = NSLock()
    private var spanHandler: (@Sendable (String, Double) -> Void)?
    private var segmentsHandler: (@Sendable (String) -> Void)?

    func set(
        span: (@Sendable (String, Double) -> Void)?,
        segments: (@Sendable (String) -> Void)?
    ) {
        lock.lock()
        spanHandler = span
        segmentsHandler = segments
        lock.unlock()
    }

    fileprivate func fire(span: String, value: Double) {
        lock.lock()
        let handler = spanHandler
        lock.unlock()
        handler?(span, value)
    }

    func fire(segmentsJSON: String) {
        lock.lock()
        let handler = segmentsHandler
        lock.unlock()
        handler?(segmentsJSON)
    }

    fileprivate static func install(_ owner: EngineHooks?) {
        guard let owner else {
            fw_set_progress_callback(nil, nil)
            fw_set_segments_callback(nil, nil)
            return
        }
        let ctx = Unmanaged.passUnretained(owner).toOpaque()
        fw_set_progress_callback(
            { ctx, span, value in
                guard let ctx, let span else { return }
                Unmanaged<EngineHooks>.fromOpaque(ctx).takeUnretainedValue()
                    .fire(span: String(cString: span), value: value)
            }, ctx)
        fw_set_segments_callback(
            { ctx, json in
                guard let ctx, let json else { return }
                Unmanaged<EngineHooks>.fromOpaque(ctx).takeUnretainedValue()
                    .fire(segmentsJSON: String(cString: json))
            }, ctx)
    }
}

struct StageInfo: Decodable {
    var audioSec: Double
    var skippedLeadingSec: Double
    var denoised: Bool
    var waveformPeaks: [Double]?
}

enum LiveCommitGrain: String, Encodable {
    case segment, word
}

/// The words Rust has committed from one utterance. In word grain every decode
/// takes the utterance from its start, because the audio left after a word is
/// too short to recognize, and Rust needs these to release only what is new.
/// Swift hands them back unread.
struct LiveCommittedWords: Codable, Equatable {
    var units: [String]
    var throughSec: Double
}

struct LiveDecodeOptions: Encodable {
    var language: String?
    var initialPrompt: String?
    var endOfUtterance: Bool
    var alignattHoldbackMs: UInt64 = 200
    var alignattGrain: LiveCommitGrain = .segment
    /// Word grain only: the previous result's value for the same utterance.
    var committedWords: LiveCommittedWords?
    var nThreads: Int = 4
    var customVocab: DomainVocabulary?

    var json: String {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        guard let data = try? encoder.encode(self),
              let value = String(data: data, encoding: .utf8)
        else { return "{}" }
        return value
    }
}

struct LiveDecodeResult: Decodable, Equatable {
    var language: String?
    var commitText: String
    var commitThroughSec: Double?
    var partialTail: String?
    var commitTokens: UInt64
    var commitConfidence: Double?
    var holdback: Bool
    var endOfUtterance: Bool
    var droppedWindows: Int
    /// Exact separator before the next commit in this utterance. Empty means
    /// adjacent Unicode units; nil retains the ordinary segment separator.
    var continuationSeparator: String?
    /// Word grain only: pass it with the next decode of this utterance.
    var committedWords: LiveCommittedWords?

    var hasFinalGap: Bool { endOfUtterance && droppedWindows > 0 }

    /// Carry only verified source separators across a mutable-tail boundary.
    /// An empty decision leaves the pending separator untouched.
    @discardableResult
    func appendCommit(to text: inout String, continuationSeparator: inout String?) -> Bool {
        let commit = commitText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !commit.isEmpty else { return false }
        if !text.isEmpty { text += continuationSeparator ?? " " }
        text += commit
        continuationSeparator = self.continuationSeparator
        return true
    }
}

/// A closed utterance can yield the quality engine to a foreground operation
/// without touching the tiny model's cancellation state.
final class LiveDecodeCancellation: @unchecked Sendable {
    fileprivate let token = fw_live_cancel_create()

    var isCancelled: Bool { fw_live_cancel_requested(token) }
    func cancel() {
        fw_live_cancel_request(token)
        NativeEngineAdmission.shared.wakeCancelledLiveCalls()
    }
    deinit { fw_live_cancel_free(token) }
}

// ── The actor ──────────────────────────────────────────────────────────────

/// All engine access lives here. The Rust handle is not thread-safe; the
/// actor's serialization is the whole safety argument, so no engine call may
/// leave this type. Load and run are long BLOCKING calls that park one
/// cooperative-pool thread — the same accepted tradeoff as FrankenTTS.
actor Engine {
    nonisolated let hooks: EngineHooks
    init(hooks: EngineHooks = EngineHooks()) { self.hooks = hooks }

    private var handle: OpaquePointer?
    private var loadedModel: URL?
    private var failedQualityLoadSession: String?
    private var lifecycleFence = EngineLifecycleFence()

    static func decoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }

    var isLoaded: Bool { handle != nil }

    func hasLoadedModel(at url: URL) -> Bool {
        handle != nil && loadedModel == url.standardizedFileURL
    }

    var hasDiarizer: Bool { fw_engine_has_sortformer(handle) == 1 }
    var hasDenoiser: Bool { fw_engine_has_denoiser(handle) == 1 }

    /// Hydrates the whisper model from its ggml file. Multi-second on a
    /// phone; the caller watches EngineHooks for "whisper:*" stage markers.
    func load(
        modelPath: URL, lifecycleToken: UInt64, cancellation: LiveDecodeCancellation? = nil
    ) throws {
        guard cancellation?.isCancelled != true else { throw CancellationError() }
        guard lifecycleFence.accept(lifecycleToken) else {
            throw EngineError.invalid("engine lifecycle operation was superseded")
        }
        let requestedModel = modelPath.standardizedFileURL
        if handle != nil, loadedModel == requestedModel { return }
        // The physical-device profiler and realtime lane can request different
        // model files. A non-nil handle is idempotent only for the same file.
        try NativeEngineAdmission.shared.enter(hooks, cancellation: cancellation)
        defer { NativeEngineAdmission.shared.leave(hooks) }
        if let handle { fw_engine_close(handle) }
        handle = nil
        loadedModel = nil
        let opened = withExtendedLifetime(cancellation) {
            fw_engine_open_with_cancel(modelPath.path, cancellation?.token)
        }
        if cancellation?.isCancelled == true {
            if let opened { fw_engine_close(opened) }
            throw CancellationError()
        }
        guard let opened else { throw EngineError.lastFromNative(code: 3) }
        handle = opened
        loadedModel = requestedModel
    }

    /// Authenticate + load the Sortformer diarizer (receipt + package paths).
    func loadSortformer(receipt: URL, package: URL) throws {
        guard let handle else { throw EngineError.invalid("engine not loaded") }
        try NativeEngineAdmission.shared.enter(hooks)
        defer { NativeEngineAdmission.shared.leave(hooks) }
        let code = fw_engine_load_sortformer(handle, receipt.path, package.path)
        guard code == 0 else { throw EngineError.lastFromNative(code: code) }
    }

    func loadDenoiser(at path: URL) throws {
        guard let handle else { throw EngineError.invalid("engine not loaded") }
        try NativeEngineAdmission.shared.enter(hooks)
        defer { NativeEngineAdmission.shared.leave(hooks) }
        let code = fw_engine_load_denoiser(handle, path.path)
        guard code == 0 else { throw EngineError.lastFromNative(code: code) }
    }

    /// Drops everything (model, diarizer, denoiser, staged PCM), freeing
    /// ~1.5 GB. Safe to call at any idle moment; the next run reloads.
    func unload(lifecycleToken: UInt64) {
        // A delayed memory-pressure task must not close a model claimed by a
        // newer foreground assembly that happened to reach this actor first.
        guard lifecycleFence.accept(lifecycleToken) else { return }
        if let handle {
            fw_engine_close(handle)
        }
        handle = nil
        loadedModel = nil
    }

    /// Stage microphone PCM (16 kHz mono, [-1, 1]) for the next run.
    func stage(pcm samples: [Float], denoise: Bool) throws -> StageInfo {
        guard let handle else { throw EngineError.invalid("engine not loaded") }
        var out: UnsafeMutablePointer<CChar>?
        try NativeEngineAdmission.shared.enter(hooks)
        defer { NativeEngineAdmission.shared.leave(hooks) }
        let code = samples.withUnsafeBufferPointer { buffer in
            fw_stage_pcm(handle, buffer.baseAddress, buffer.count, denoise, &out)
        }
        return try Self.takeJSON(StageInfo.self, code: code, out: out)
    }

    /// Decode + stage an imported audio file (mp3/m4a/wav bytes).
    func stage(fileData: Data, ext: String, denoise: Bool) throws -> StageInfo {
        guard let handle else { throw EngineError.invalid("engine not loaded") }
        var out: UnsafeMutablePointer<CChar>?
        try NativeEngineAdmission.shared.enter(hooks)
        defer { NativeEngineAdmission.shared.leave(hooks) }
        let code = fileData.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            fw_stage_audio_file(
                handle, raw.bindMemory(to: UInt8.self).baseAddress, raw.count,
                ext.lowercased(), denoise, &out)
        }
        return try Self.takeJSON(StageInfo.self, code: code, out: out)
    }

    /// Keep one file's staging and decode together on the resident batch actor.
    /// A Shortcut transcribes the original language without workspace prompts.
    func transcribeAudioFile(
        _ data: Data, filename: String, modelPath: URL,
        lifecycleToken: UInt64, cancellation: LiveDecodeCancellation
    ) throws -> String {
        guard !data.isEmpty else { throw EngineError.invalid("The audio file is empty.") }
        try load(modelPath: modelPath, lifecycleToken: lifecycleToken, cancellation: cancellation)
        guard !cancellation.isCancelled else { throw CancellationError() }
        _ = try stage(fileData: data, ext: (filename as NSString).pathExtension, denoise: false)
        guard !cancellation.isCancelled else { throw CancellationError() }
        let result = try run(options: RunOptions())
        guard !cancellation.isCancelled else { throw CancellationError() }
        return result.transcript
    }

    /// Run the fused whisper (+ optional Sortformer + fusion) pipeline over
    /// the staged PCM. Minutes for long audio; live windows stream through
    /// EngineHooks while this call is still running.
    func run(options: RunOptions) throws -> Transcription {
        guard let handle else { throw EngineError.invalid("engine not loaded") }
        var out: UnsafeMutablePointer<CChar>?
        try NativeEngineAdmission.shared.enter(hooks)
        defer { NativeEngineAdmission.shared.leave(hooks) }
        let code = fw_run_prepared(handle, options.json, &out)
        return try Self.takeJSON(Transcription.self, code: code, out: out)
    }

    /// One true-live step: in segment grain over the utterance's uncommitted
    /// audio, in word grain over all of it. Rust owns dynamic-context decode
    /// and the shared AlignAtt policy; Swift owns capture, VAD, and the exact
    /// sample cursor.
    func liveDecode(
        pcm samples: [Float], options: LiveDecodeOptions,
        cancellation: LiveDecodeCancellation? = nil
    ) throws -> LiveDecodeResult {
        guard let handle else { throw EngineError.invalid("engine not loaded") }
        var out: UnsafeMutablePointer<CChar>?
        try NativeEngineAdmission.shared.enter(hooks, cancellation: cancellation)
        defer { NativeEngineAdmission.shared.leave(hooks) }
        let code = withExtendedLifetime(cancellation) {
            samples.withUnsafeBufferPointer { buffer in
                fw_live_decode_pcm_with_cancel(
                    handle, buffer.baseAddress, buffer.count, options.json, cancellation?.token, &out)
            }
        }
        return try Self.takeJSON(LiveDecodeResult.self, code: code, out: out)
    }

    /// A keyboard-launched app can hold only the tiny model when speech starts.
    /// Use the large actor's existing handle or hydrate its verified Whisper
    /// file on first demand. No auxiliary models or staged input are needed.
    func reviewClosedPhrase(
        pcm: [Float], options: LiveDecodeOptions, modelURL: URL, allowLoad: Bool,
        lifecycleToken: UInt64, sessionID: String, cancellation: LiveDecodeCancellation
    ) throws -> LiveDecodeResult {
        guard !cancellation.isCancelled else { throw CancellationError() }
        let cold = !hasLoadedModel(at: modelURL)
        if cold {
            // An explicit profiling/foreground model has priority over review.
            guard handle == nil, allowLoad, failedQualityLoadSession != sessionID else {
                throw EngineError.invalid("The quality model is unavailable for this dictation.")
            }
            do {
                try load(modelPath: modelURL, lifecycleToken: lifecycleToken, cancellation: cancellation)
            } catch {
                if !cancellation.isCancelled { failedQualityLoadSession = sessionID }
                throw error
            }
        }
        // This actor method does not suspend. A cancelled cold review can
        // release the handle it just created without evicting a prewarmed
        // foreground model or a handle since claimed by another operation.
        defer {
            if cold && cancellation.isCancelled { unload(lifecycleToken: lifecycleToken) }
        }
        guard !cancellation.isCancelled else { throw CancellationError() }
        return try liveDecode(pcm: pcm, options: options, cancellation: cancellation)
    }

    /// Cooperative cancel of the in-flight run: process-wide flag, checked at
    /// the engine's checkpoints. Deliberately nonisolated — the whole point
    /// is to interrupt a call currently holding the actor.
    nonisolated func requestCancel() {
        NativeEngineAdmission.shared.setCancelled(true, for: hooks)
    }

    nonisolated func resetCancel() {
        NativeEngineAdmission.shared.setCancelled(false, for: hooks)
    }

    private static func takeJSON<T: Decodable>(
        _ type: T.Type, code: Int32, out: UnsafeMutablePointer<CChar>?
    ) throws -> T {
        guard code == 0, let out else {
            if let out { fw_string_free(out) }
            throw EngineError.lastFromNative(code: code)
        }
        defer { fw_string_free(out) }
        let json = String(cString: out)
        do {
            return try decoder().decode(T.self, from: Data(json.utf8))
        } catch {
            throw EngineError.invalid("engine returned unparseable JSON: \(error)")
        }
    }
}
