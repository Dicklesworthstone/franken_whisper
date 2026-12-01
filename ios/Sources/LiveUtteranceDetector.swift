import Foundation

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
        firstCommittedCharacter: Int? = nil, qualitySkipReason: String? = nil
    ) -> Bool {
        let start = min(max(0, committedSamples), pcm.count)
        let remaining = pcm.count - start
        guard remaining > 0 else { return true }
        guard count < Self.maxPhrases, remaining <= Self.maxSamples - sampleCount else { return false }
        phrases.append(Entry(
            pcm: start == 0 ? pcm : Array(pcm[start...]), utteranceID: utteranceID,
            firstCommittedCharacter: firstCommittedCharacter, qualitySkipReason: qualitySkipReason))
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
            } else {
                preRoll.append(contentsOf: tail)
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

    private mutating func consume(_ frame: [Float]) -> [Float]? {
        let meanSquare = frame.reduce(Float(0)) { $0 + $1 * $1 } / Float(frame.count)
        let rms = sqrt(meanSquare)
        let gate = max(0.009, noiseRMS * 3.2)
        let voiced = rms >= gate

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

        let keepTail = endpoint ? 8 * Self.frameSamples : 0 // 160 ms of closing silence
        let trim = max(0, consecutiveSilence * Self.frameSamples - keepTail)
        let end = max(0, utterance.count - trim)
        let out = Array(utterance.prefix(end))
        isInSpeech = false
        utterance.removeAll(keepingCapacity: true)
        consecutiveSpeech = 0
        consecutiveSilence = 0
        return out
    }
}
