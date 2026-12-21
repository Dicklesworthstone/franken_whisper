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

/// Endpoint audio waiting behind the one native decode in flight. In segment
/// grain only the still-uncommitted suffix needs an endpoint decode; words
/// committed one by one need the phrase whole. Limit both latency from many
/// small jobs and memory from long phrases (60 s at mono 16 kHz).
struct LiveEndpointQueue {
    private static let maxPhrases = 8
    private static let maxSamples = 60 * 16_000
    struct Entry {
        let pcm: [Float]
        let utteranceID: Int
        let firstCommittedCharacter: Int?
        let qualitySkipReason: String?
        let continuationSeparator: String?
        let committedWords: LiveCommittedWords?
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
        continuationSeparator: String? = nil, committedWords: LiveCommittedWords? = nil
    ) -> Bool {
        guard committedSamples < pcm.count else { return true }
        let start = committedWords == nil ? max(0, committedSamples) : 0
        let remaining = pcm.count - start
        guard count < Self.maxPhrases, remaining <= Self.maxSamples - sampleCount else { return false }
        phrases.append(Entry(
            pcm: start == 0 ? pcm : Array(pcm[start...]), utteranceID: utteranceID,
            firstCommittedCharacter: firstCommittedCharacter, qualitySkipReason: qualitySkipReason,
            continuationSeparator: continuationSeparator, committedWords: committedWords))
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

/// How loud a frame is without the rumble of a car, the wind or a fan. Rumble
/// swings too much to be learned as background, so it opened utterances and
/// hid the pauses and soft words of a speaker. A second-order Butterworth
/// high-pass at 120 Hz for 16 kHz audio; it runs on from frame to frame, and
/// only the detector hears it.
private struct VoiceLevel {
    private var x1: Float = 0, x2: Float = 0, y1: Float = 0, y2: Float = 0

    mutating func rms(_ frame: [Float]) -> Float {
        var energy: Float = 0
        for x in frame {
            let y = 0.967_227_3 * (x - 2 * x1 + x2) + 1.933_380_2 * y1 - 0.935_528_9 * y2
            (x2, x1, y2, y1) = (x1, x, y1, y)
            energy += y * y
        }
        return sqrt(energy / Float(frame.count))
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
    private static let minSpeechFrames = 13     // 260 ms ...
    private static let onsetFrames = 25         // ... within 500 ms
    private static let onsetPadFrames = 10      // 200 ms before the first of them
    private static let endpointFrames = 35      // 700 ms
    fileprivate static let maxUtteranceSamples = 28 * sampleRate
    private static let cutSearchSamples = 3 * sampleRate
    private static let cutPauseFrames = 6       // 120 ms
    private static let lowestGate: Float = 0.009
    private static let gateOverNoise: Float = 2.82      // 9 dB
    private static let noiseRisePerFrame: Float = 1.0233 // 10 dB a second

    private var pending: [Float] = []
    private var preRoll: [Float] = []
    private var utterance: [Float] = []
    /// One entry for each frame of `preRoll` or, in speech, of `utterance`.
    private var frames: [(rms: Float, voiced: Bool)] = []
    private var level = VoiceLevel()
    private var consecutiveSilence = 0
    // A length cut bounds a decode request; only an acoustic endpoint ends speech.
    // Count the quiet frames across a cut until speech resumes or the pause qualifies.
    private var silenceAfterCut: Int?
    /// The background level, by the rule of the CLI's live detector: down at once
    /// to any quieter frame, up by 10 dB a second. The dips between words hold it
    /// under a speaker, while a steady hum is learned in two or three seconds.
    /// Averaging the frames below the gate took soft speech for noise: the gate
    /// rose over the speaker and stayed there.
    private var noiseRMS = Self.lowestGate / Self.gateOverNoise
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

    /// `committedSamples` is how much of the active utterance the decoder has
    /// already turned into final text. A length cut never falls before it.
    mutating func push(_ samples: [Float], committedSamples: Int = 0) -> [[Float]] {
        guard !samples.isEmpty else { return [] }
        pending.append(contentsOf: samples)
        var completed: [[Float]] = []
        var consumedSamples = 0
        var committed = committedSamples

        while pending.count - consumedSamples >= Self.frameSamples {
            let frameEnd = consumedSamples + Self.frameSamples
            let frame = Array(pending[consumedSamples..<frameEnd])
            consumedSamples = frameEnd
            if let closed = consume(frame, committedSamples: committed) {
                completed.append(closed)
                committed = 0
            }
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
            } else if silenceAfterCut != nil, level.rms(tail) >= speechGate {
                // Finish may fall between the cap and the next complete VAD frame.
                let out = preRoll + tail
                reset()
                return out
            }
        }
        // Entering speech already required 260 ms of voiced frames. A user
        // can tap Finish immediately after a short command.
        guard isInSpeech else {
            reset()
            return nil
        }
        let out = utterance
        reset()
        return out
    }

    private var speechGate: Float { noiseRMS * Self.gateOverNoise }

    /// Where to split an utterance that has reached the length limit. The limit
    /// itself usually falls inside a word, and then neither decode hears that
    /// word whole. If final text already reaches into the last 3 s, split where
    /// it ends; otherwise in the middle of the quietest 120 ms of those 3 s,
    /// the latest on a tie.
    private func lengthCut(committedSamples: Int) -> Int {
        let searchStart = utterance.count - Self.cutSearchSamples
        if committedSamples >= searchStart {
            return min(committedSamples, utterance.count) / Self.frameSamples * Self.frameSamples
        }
        let energies = frames.suffix(Self.cutSearchSamples / Self.frameSamples).map { $0.rms * $0.rms }
        var quietest = (first: 0, energy: Float.infinity)
        for first in 0...energies.count - Self.cutPauseFrames {
            let energy = energies[first..<first + Self.cutPauseFrames].reduce(0, +)
            if energy <= quietest.energy { quietest = (first, energy) }
        }
        return searchStart + (quietest.first + Self.cutPauseFrames / 2) * Self.frameSamples
    }

    /// Start an utterance with the audio before now, from frame `first` on.
    private mutating func open(from first: Int = 0) {
        utterance = Array(preRoll[(first * Self.frameSamples)...])
        frames.removeFirst(first)
        preRoll.removeAll(keepingCapacity: true)
        consecutiveSilence = 0
        silenceAfterCut = nil
        isInSpeech = true
    }

    private mutating func consume(_ frame: [Float], committedSamples: Int) -> [Float]? {
        let rms = level.rms(frame)
        noiseRMS = max(
            min(rms, noiseRMS * Self.noiseRisePerFrame), Self.lowestGate / Self.gateOverNoise)
        let voiced = rms >= speechGate
        frames.append((rms, voiced))

        if let quietFrames = silenceAfterCut {
            preRoll.append(contentsOf: frame)
            if voiced {
                open()
            } else if quietFrames + 1 >= Self.endpointFrames {
                preRoll.removeAll(keepingCapacity: true)
                frames.removeAll(keepingCapacity: true)
                silenceAfterCut = nil
            } else {
                silenceAfterCut = quietFrames + 1
            }
            return nil
        }

        if !isInSpeech {
            preRoll.append(contentsOf: frame)
            let excess = frames.count - Self.onsetFrames - Self.onsetPadFrames
            if excess > 0 {
                preRoll.removeFirst(excess * Self.frameSamples)
                frames.removeFirst(excess)
            }
            let recent = frames.suffix(Self.onsetFrames)
            if voiced, recent.filter(\.voiced).count >= Self.minSpeechFrames,
               let first = recent.firstIndex(where: \.voiced)
            {
                open(from: max(0, first - Self.onsetPadFrames))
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
        if endpoint {
            let out = Array(utterance.dropLast((consecutiveSilence - 8) * Self.frameSamples))
            utterance.removeAll(keepingCapacity: true)
            frames.removeAll(keepingCapacity: true)
            consecutiveSilence = 0
            isInSpeech = false
            return out
        }
        let cut = lengthCut(committedSamples: committedSamples)
        let out = Array(utterance[..<cut])
        preRoll = Array(utterance[cut...])
        frames.removeFirst(cut / Self.frameSamples)
        if frames.contains(where: \.voiced) {
            // `consecutiveSilence` still counts from the last voiced frame.
            let quiet = consecutiveSilence
            open()
            consecutiveSilence = quiet
        } else {
            silenceAfterCut = consecutiveSilence
            consecutiveSilence = 0
            utterance.removeAll(keepingCapacity: true)
            isInSpeech = false
        }
        return out
    }
}
