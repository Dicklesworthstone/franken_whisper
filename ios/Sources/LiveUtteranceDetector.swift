import Foundation

/// The tap has stopped admitting audio after this boundary. Known discarded
/// samples use the same 16 kHz clock as recognition; a conversion failure has
/// additional loss whose length cannot be inferred from the converted PCM.
struct LiveCaptureDiscontinuity: Equatable {
    enum Reason: Equatable {
        case capacityExceeded, allocationFailed, conversionFailed, invalidPCM, interruptedConversion
    }

    let reason: Reason
    fileprivate(set) var discardedSamples: UInt64 = 0
    fileprivate(set) var hasUnmeasuredLoss = false

    var message: String {
        switch reason {
        case .capacityExceeded:
            return "Dictation stopped because microphone audio arrived faster than it could be read. Review the saved text, then restart and repeat any missing words."
        case .allocationFailed, .conversionFailed, .invalidPCM, .interruptedConversion:
            return "Dictation stopped because microphone audio could not be captured continuously. Review the saved text, then restart and repeat any missing words."
        }
    }
}

struct LiveCaptureRead {
    let samples: [Float]
    /// Even a callback rejected after overflow proves the tap is running.
    let receivedInput: Bool
    let discontinuity: LiveCaptureDiscontinuity?

    static let empty = Self(samples: [], receivedInput: false, discontinuity: nil)
}

/// The microphone producer is bounded independently of the endpoint and
/// quality queues. A stalled main actor can retain at most eight seconds of
/// live PCM. Keep the exact prefix and latch the first gap: draining space
/// never permits later audio to be joined across discarded speech.
struct LiveCaptureBuffer {
    static let defaultCapacitySamples = 8 * 16_000

    let capacitySamples: Int
    private var samples: [Float] = []
    private var receivedInput = false
    private var discontinuity: LiveCaptureDiscontinuity?
    private var epoch: UInt64 = 0
    private var inputsInFlight = 0

    init(capacitySamples: Int = Self.defaultCapacitySamples) {
        precondition(capacitySamples > 0)
        self.capacitySamples = capacitySamples
        samples.reserveCapacity(capacitySamples)
    }

    /// Conversion runs outside the sink lock. Its ticket prevents a callback
    /// already in flight during Start from republishing discarded standby PCM.
    mutating func beginInput() -> UInt64 {
        inputsInFlight += 1
        return epoch
    }

    mutating func endInput(epoch inputEpoch: UInt64) {
        guard inputEpoch == epoch else { return }
        inputsInFlight = max(0, inputsInFlight - 1)
    }

    mutating func append<C: Collection>(contentsOf input: C, epoch inputEpoch: UInt64)
    where C.Element == Float {
        guard inputEpoch == epoch else { return }
        receivedInput = receivedInput || !input.isEmpty
        if discontinuity != nil {
            recordDiscarded(input.count)
            return
        }
        let room = min(input.count, capacitySamples - samples.count)
        let accepted = input.prefix(room).prefix { $0.isFinite }
        samples.append(contentsOf: accepted)
        if accepted.count < room {
            discontinuity = LiveCaptureDiscontinuity(reason: .invalidPCM)
        } else if input.count > room {
            discontinuity = LiveCaptureDiscontinuity(reason: .capacityExceeded)
        }
        recordDiscarded(input.count - accepted.count)
    }

    mutating func fail(_ reason: LiveCaptureDiscontinuity.Reason, epoch inputEpoch: UInt64) {
        guard inputEpoch == epoch else { return }
        receivedInput = true
        if discontinuity == nil { discontinuity = LiveCaptureDiscontinuity(reason: reason) }
        discontinuity?.hasUnmeasuredLoss = true
    }

    private mutating func recordDiscarded(_ count: Int) {
        guard let prior = discontinuity, count > 0 else { return }
        let (total, overflow) = prior.discardedSamples.addingReportingOverflow(UInt64(count))
        discontinuity?.discardedSamples = overflow ? .max : total
    }

    mutating func drain() -> LiveCaptureRead {
        let read = LiveCaptureRead(
            samples: samples, receivedInput: receivedInput, discontinuity: discontinuity)
        samples = []
        samples.reserveCapacity(capacitySamples)
        receivedInput = false
        return read
    }

    /// Do not rely on removing an AVAudioEngine tap to join its callback.
    /// Fence a still-converting tail and make that unmeasured loss explicit.
    mutating func finish() -> LiveCaptureRead {
        if inputsInFlight > 0 { fail(.interruptedConversion, epoch: epoch) }
        epoch &+= 1
        inputsInFlight = 0
        return drain()
    }

    /// Only an explicit new dictation transaction can reopen admission. Audio
    /// captured while armed is intentionally outside that transaction.
    mutating func discardStandby() {
        samples.removeAll(keepingCapacity: true)
        receivedInput = false
        discontinuity = nil
        inputsInFlight = 0
        epoch &+= 1
    }
}

/// An interrupted audio tap can stay installed without delivering buffers.
/// Even a completely silent buffer proves capture is working. Tolerate
/// transient input-route changes before finishing the user's dictation.
struct LiveCaptureWatchdog {
    private var lastBuffer: ContinuousClock.Instant

    init(startedAt: ContinuousClock.Instant = .now) {
        lastBuffer = startedAt
    }

    mutating func isStalled(receivedSamples: Bool, now: ContinuousClock.Instant = .now) -> Bool {
        if receivedSamples { lastBuffer = now }
        return lastBuffer.duration(to: now) >= .seconds(3)
    }
}

/// Endpoint audio waiting behind the one native decode in flight. Only the
/// still-uncommitted suffix needs an endpoint decode. Limit both latency from
/// many small jobs and memory from long phrases (60 s at mono 16 kHz).
struct LiveEndpointQueue {
    private static let maxPhrases = 8
    private static let maxSamples = 60 * 16_000
    struct Entry {
        let pcm: [Float]
        let utteranceID: Int
        let firstCommittedCharacter: Int?
        let qualitySkipReason: String?
        let continuationSeparator: String?
    }
    private var phrases: [Entry] = []
    private(set) var sampleCount = 0
    var count: Int { phrases.count }
    var isEmpty: Bool { phrases.isEmpty }

    /// Stop at the end of a phrase when there is no longer room to guarantee
    /// the next one. Waiting for its final sample could lose 28 s of speech.
    var needsCapturePause: Bool {
        count >= Self.maxPhrases || Self.maxSamples - sampleCount < LiveUtteranceDetector.maxUtteranceSamples
    }

    /// A refusal leaves the entire admitted FIFO intact for draining.
    mutating func admit(
        _ pcm: [Float], committedSamples: Int, utteranceID: Int = 0,
        firstCommittedCharacter: Int? = nil, qualitySkipReason: String? = nil,
        continuationSeparator: String? = nil
    ) -> Bool {
        let start = min(max(0, committedSamples), pcm.count)
        let remaining = pcm.count - start
        guard remaining > 0 else { return true }
        guard count < Self.maxPhrases, remaining <= Self.maxSamples - sampleCount else { return false }
        phrases.append(Entry(
            pcm: start == 0 ? pcm : Array(pcm[start...]), utteranceID: utteranceID,
            firstCommittedCharacter: firstCommittedCharacter, qualitySkipReason: qualitySkipReason,
            continuationSeparator: continuationSeparator))
        sampleCount += remaining
        return true
    }

    /// After a fast-model failure, keep the identities and exact prefix
    /// offsets of every closed phrase in their original capture order.
    mutating func drainAfterFailure(of current: Entry) -> [Entry] {
        let closed = [current] + phrases
        self = LiveEndpointQueue()
        return closed
    }

    mutating func popFirst() -> Entry? {
        guard !phrases.isEmpty else { return nil }
        let entry = phrases.removeFirst()
        sampleCount -= entry.pcm.count
        return entry
    }
}

/// A small causal endpoint detector for the iOS host-pushed audio lane.
/// It does no recognition: it only turns continuous 16 kHz PCM into bounded
/// utterances that the same Rust engine used by batch transcription decodes.
/// Apple-specific capture stays host-owned; Rust now shares the consequential
/// AlignAtt commit/preview policy with the CLI live driver.
struct LiveUtteranceDetector {
    private static let sampleRate = 16_000
    private static let frameSamples = 320       // 20 ms
    private static let preRollSamples = 4_800   // 300 ms
    private static let minSpeechFrames = 13     // 260 ms
    private static let endpointFrames = 35      // 700 ms
    fileprivate static let maxUtteranceSamples = 28 * sampleRate

    private var pending: [Float] = []
    private var preRoll: [Float] = []
    private var utterance: [Float] = []
    private var consecutiveSpeech = 0
    private var consecutiveSilence = 0
    // A length cut bounds a decode request; only an acoustic endpoint ends speech.
    // Count the quiet frames across a cut until speech resumes or the pause qualifies.
    private var silenceAfterCut: Int?
    private var noiseRMS: Float = 0.004
    private(set) var isInSpeech = false

    /// Snapshot the active utterance without changing VAD state. This is the
    /// host-owned rolling audio that Rust's true-live AlignAtt step decodes;
    /// callers must treat it as immutable and advance their own committed
    /// sample cursor only from `commit_through_sec`.
    var activeUtterance: [Float]? {
        guard isInSpeech else { return nil }
        if pending.isEmpty { return utterance }
        return utterance + pending
    }

    mutating func reset() {
        self = LiveUtteranceDetector()
    }

    mutating func push(_ samples: [Float]) -> [[Float]] {
        guard !samples.isEmpty else { return [] }
        pending.append(contentsOf: samples)
        var completed: [[Float]] = []
        var consumedSamples = 0

        while pending.count - consumedSamples >= Self.frameSamples {
            let frameEnd = consumedSamples + Self.frameSamples
            let frame = Array(pending[consumedSamples..<frameEnd])
            consumedSamples = frameEnd
            if let closed = consume(frame) { completed.append(closed) }
        }
        if consumedSamples > 0 {
            // Remove once per callback. Removing every 20 ms frame shifted the
            // entire remainder each time and made large catch-up batches
            // quadratic on the latency-sensitive dictation path.
            pending.removeFirst(consumedSamples)
        }
        return completed
    }

    mutating func flush() -> [Float]? {
        if !pending.isEmpty {
            let tail = pending
            pending.removeAll(keepingCapacity: true)
            if isInSpeech {
                utterance.append(contentsOf: tail)
            } else if silenceAfterCut != nil, frameRMS(tail) >= speechGate {
                // Finish may fall between the cap and the next complete VAD frame.
                let out = preRoll + tail
                reset()
                return out
            }
        }
        // Entering speech already required 260 ms of consecutive voiced
        // frames. A user can tap Finish immediately after a short command.
        guard isInSpeech else {
            reset()
            return nil
        }
        let out = utterance
        reset()
        return out
    }

    private var speechGate: Float { max(0.009, noiseRMS * 3.2) }

    private func frameRMS(_ frame: [Float]) -> Float {
        sqrt(frame.reduce(Float(0)) { $0 + $1 * $1 } / Float(frame.count))
    }

    private mutating func consume(_ frame: [Float]) -> [Float]? {
        let rms = frameRMS(frame)
        let voiced = rms >= speechGate

        if let quietFrames = silenceAfterCut {
            preRoll.append(contentsOf: frame)
            if voiced {
                utterance = preRoll
                preRoll.removeAll(keepingCapacity: true)
                isInSpeech = true
                silenceAfterCut = nil
            } else if quietFrames + 1 >= Self.endpointFrames {
                preRoll.removeAll(keepingCapacity: true)
                silenceAfterCut = nil
            } else {
                silenceAfterCut = quietFrames + 1
            }
            return nil
        }

        if !isInSpeech {
            if !voiced {
                noiseRMS = noiseRMS * 0.985 + rms * 0.015
                consecutiveSpeech = 0
            } else {
                consecutiveSpeech += 1
            }
            preRoll.append(contentsOf: frame)
            if preRoll.count > Self.preRollSamples {
                preRoll.removeFirst(preRoll.count - Self.preRollSamples)
            }
            if consecutiveSpeech >= Self.minSpeechFrames {
                isInSpeech = true
                utterance = preRoll
                preRoll.removeAll(keepingCapacity: true)
                consecutiveSilence = 0
            }
            return nil
        }

        utterance.append(contentsOf: frame)
        consecutiveSilence = voiced ? 0 : consecutiveSilence + 1
        let endpoint = consecutiveSilence >= Self.endpointFrames
        let reachedCap = utterance.count >= Self.maxUtteranceSamples
        guard endpoint || reachedCap else { return nil }

        // A natural endpoint keeps 160 ms of closing silence. At a length
        // cut, adjacent requests partition the stream without removing PCM.
        let out: [Float]
        if endpoint {
            let trim = (consecutiveSilence - 8) * Self.frameSamples
            out = Array(utterance.dropLast(trim))
        } else {
            out = utterance
            silenceAfterCut = consecutiveSilence
        }
        isInSpeech = false
        utterance.removeAll(keepingCapacity: true)
        consecutiveSpeech = 0
        consecutiveSilence = 0
        return out
    }
}
