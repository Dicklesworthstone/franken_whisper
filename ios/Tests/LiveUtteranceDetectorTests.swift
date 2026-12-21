import FwCore
import XCTest

final class LiveUtteranceDetectorTests: XCTestCase {
    func testLiveCapturePreservesExactPCMAtTheBoundAndAcrossDrains() {
        var capture = LiveCaptureBuffer(capacitySamples: 4)
        let first = capture.beginInput()
        capture.append(contentsOf: [Float(1), 2, 3, 4], epoch: first)
        capture.endInput(epoch: first)
        let initial = capture.drain()
        XCTAssertEqual(initial.samples, [1, 2, 3, 4])
        XCTAssertTrue(initial.receivedInput)
        XCTAssertNil(initial.discontinuity)
        XCTAssertFalse(capture.drain().receivedInput)

        let next = capture.beginInput()
        capture.append(contentsOf: [Float(5), 6], epoch: next)
        capture.endInput(epoch: next)
        XCTAssertEqual(capture.drain().samples, [5, 6])
    }

    func testOverflowLatchesAnExactPrefixAndNeverBridgesAcrossADrain() {
        var capture = LiveCaptureBuffer(capacitySamples: 4)
        let first = capture.beginInput()
        capture.append(contentsOf: [Float(1), 2, 3, 4, 5, 6], epoch: first)
        capture.endInput(epoch: first)
        let initial = capture.drain()
        XCTAssertEqual(initial.samples, [1, 2, 3, 4])
        XCTAssertEqual(initial.discontinuity?.reason, .capacityExceeded)
        XCTAssertEqual(initial.discontinuity?.discardedSamples, 2)
        XCTAssertEqual(initial.discontinuity?.hasUnmeasuredLoss, false)

        let later = capture.beginInput()
        capture.append(contentsOf: [Float(7), 8, 9], epoch: later)
        capture.endInput(epoch: later)
        let stopped = capture.drain()
        XCTAssertTrue(stopped.samples.isEmpty, "free capacity must not reopen a broken stream")
        XCTAssertTrue(stopped.receivedInput, "the standby watchdog still sees incoming callbacks")
        XCTAssertEqual(stopped.discontinuity?.discardedSamples, 5)
    }

    func testLongStandbyIsBoundedAndStartFencesAlreadyConvertingAudio() {
        var capture = LiveCaptureBuffer(capacitySamples: 8)
        for _ in 0..<5_000 {
            let epoch = capture.beginInput()
            capture.append(contentsOf: [Float(1), 2], epoch: epoch)
            capture.endInput(epoch: epoch)
        }
        let standby = capture.drain()
        XCTAssertEqual(standby.samples.count, 8)
        XCTAssertEqual(standby.discontinuity?.discardedSamples, 9_992)

        let stale = capture.beginInput()
        capture.discardStandby()
        capture.append(contentsOf: [Float(99)], epoch: stale)
        capture.fail(.conversionFailed, epoch: stale)
        capture.endInput(epoch: stale)
        let cleared = capture.drain()
        XCTAssertTrue(cleared.samples.isEmpty)
        XCTAssertFalse(cleared.receivedInput)
        XCTAssertNil(cleared.discontinuity)

        let active = capture.beginInput()
        capture.append(contentsOf: [Float(3), 4], epoch: active)
        capture.endInput(epoch: active)
        let fresh = capture.drain()
        XCTAssertEqual(fresh.samples, [3, 4])
        XCTAssertNil(fresh.discontinuity)
    }

    func testConversionFailurePreservesEarlierAudioAndReportsUnknownLoss() {
        var capture = LiveCaptureBuffer(capacitySamples: 8)
        let first = capture.beginInput()
        capture.append(contentsOf: [Float(1), 2], epoch: first)
        capture.endInput(epoch: first)
        let failed = capture.beginInput()
        capture.fail(.conversionFailed, epoch: failed)
        capture.endInput(epoch: failed)
        let later = capture.beginInput()
        capture.append(contentsOf: [Float(3), 4], epoch: later)
        capture.endInput(epoch: later)
        let read = capture.drain()
        XCTAssertEqual(read.samples, [1, 2])
        XCTAssertEqual(read.discontinuity?.reason, .conversionFailed)
        XCTAssertEqual(read.discontinuity?.discardedSamples, 2)
        XCTAssertEqual(read.discontinuity?.hasUnmeasuredLoss, true)

        // Further errors enrich loss accounting without hiding the first cause.
        let exhausted = capture.beginInput()
        capture.fail(.allocationFailed, epoch: exhausted)
        capture.endInput(epoch: exhausted)
        XCTAssertEqual(capture.drain().discontinuity?.reason, .conversionFailed)
    }

    func testNonfiniteCaptureStopsBeforeTheInvalidSample() {
        for invalid in [Float.nan, .infinity, -.infinity] {
            var capture = LiveCaptureBuffer(capacitySamples: 8)
            let epoch = capture.beginInput()
            capture.append(contentsOf: [Float(1), invalid, 3], epoch: epoch)
            capture.endInput(epoch: epoch)
            let read = capture.drain()
            XCTAssertEqual(read.samples, [1])
            XCTAssertEqual(read.discontinuity?.reason, .invalidPCM)
            XCTAssertEqual(read.discontinuity?.discardedSamples, 2)
            XCTAssertEqual(read.discontinuity?.hasUnmeasuredLoss, false)
        }
    }

    func testCaptureLossFinalizesOnlyTheContiguousSpeechPrefix() {
        var capture = LiveCaptureBuffer(capacitySamples: 20 * frame)
        var detector = LiveUtteranceDetector()
        let first = capture.beginInput()
        capture.append(contentsOf: samples(amplitude: 0.04, frames: 10), epoch: first)
        capture.endInput(epoch: first)
        XCTAssertTrue(detector.push(capture.drain().samples).isEmpty)

        let overflow = capture.beginInput()
        capture.append(contentsOf: samples(amplitude: 0.04, frames: 25), epoch: overflow)
        capture.endInput(epoch: overflow)
        let retained = capture.drain()
        XCTAssertEqual(retained.discontinuity?.discardedSamples, UInt64(5 * frame))
        XCTAssertTrue(detector.push(retained.samples).isEmpty)

        // The producer can run until stop removes the tap, but its post-gap
        // audio can never be included in this endpoint or its quality review.
        let afterGap = capture.beginInput()
        capture.append(contentsOf: samples(amplitude: 0.08, frames: 10), epoch: afterGap)
        capture.endInput(epoch: afterGap)
        XCTAssertTrue(capture.drain().samples.isEmpty)
        XCTAssertEqual(detector.flush(), samples(amplitude: 0.04, frames: 30))
        XCTAssertNil(detector.flush())
    }

    func testFinalCaptureDrainFencesAnInFlightConversionAndReportsItsLoss() {
        var capture = LiveCaptureBuffer(capacitySamples: 8)
        let completed = capture.beginInput()
        capture.append(contentsOf: [Float(1), 2], epoch: completed)
        capture.endInput(epoch: completed)
        let pending = capture.beginInput()

        let final = capture.finish()
        XCTAssertEqual(final.samples, [1, 2])
        XCTAssertEqual(final.discontinuity?.reason, .interruptedConversion)
        XCTAssertEqual(final.discontinuity?.discardedSamples, 0)
        XCTAssertEqual(final.discontinuity?.hasUnmeasuredLoss, true)

        capture.append(contentsOf: [Float(3), 4], epoch: pending)
        capture.fail(.conversionFailed, epoch: pending)
        capture.endInput(epoch: pending)
        XCTAssertTrue(capture.drain().samples.isEmpty)
    }

    func testDiscardedStandbyConversionCannotMarkTheNewTransactionIncomplete() {
        var capture = LiveCaptureBuffer(capacitySamples: 8)
        let standby = capture.beginInput()
        capture.discardStandby()
        let active = capture.beginInput()
        capture.append(contentsOf: [Float(1), 2], epoch: active)
        capture.endInput(epoch: active)
        let final = capture.finish()
        XCTAssertEqual(final.samples, [1, 2])
        XCTAssertNil(final.discontinuity)
        capture.append(contentsOf: [Float(99)], epoch: standby)
        capture.endInput(epoch: standby)
        XCTAssertTrue(capture.drain().samples.isEmpty)
    }

    func testConverterBufferingDoesNotPretendPCMReachedTheDriver() {
        var capture = LiveCaptureBuffer(capacitySamples: 8)
        let waiting = capture.beginInput()
        capture.endInput(epoch: waiting)
        let read = capture.drain()
        XCTAssertFalse(read.receivedInput)
        XCTAssertTrue(read.samples.isEmpty)
        XCTAssertNil(read.discontinuity)
    }

    func testCaptureStallRequiresContinuousMissingBuffersEvenForSilentInput() {
        let start = ContinuousClock.now
        var watchdog = LiveCaptureWatchdog(startedAt: start)
        XCTAssertFalse(watchdog.isStalled(receivedSamples: false, now: start + .seconds(2)))
        // A tap full of zero samples still proves the microphone is running.
        XCTAssertFalse(watchdog.isStalled(receivedSamples: true, now: start + .seconds(2)))
        XCTAssertFalse(watchdog.isStalled(receivedSamples: false, now: start + .seconds(4)))
        XCTAssertTrue(watchdog.isStalled(receivedSamples: false, now: start + .seconds(5)))
    }

    func testLiveCommitGrainEncodesForTheRustABI() throws {
        var options = LiveDecodeOptions(language: "en", endOfUtterance: false)
        func grain() throws -> String? {
            let object = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(options.json.utf8)) as? [String: Any])
            return object["alignatt_grain"] as? String
        }
        XCTAssertEqual(try grain(), "segment")
        options.alignattGrain = .word
        XCTAssertEqual(try grain(), "word")
    }

    func testCommittedWordsGoBackToRustAsTheyCame() throws {
        let words = #"{"units":["and","so"],"through_sec":0.62}"#
        let result = try Engine.decoder().decode(LiveDecodeResult.self, from: Data(#"""
        {"commit_text": "And so", "commit_tokens": 2, "holdback": true, "dropped_windows": 0,
         "end_of_utterance": false, "committed_words": \#(words)}
        """#.utf8))
        let options = LiveDecodeOptions(
            endOfUtterance: true, alignattGrain: .word, committedWords: result.committedWords)
        let sent = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(options.json.utf8)) as? [String: Any])
        let expected = try JSONSerialization.jsonObject(with: Data(words.utf8)) as? NSDictionary
        XCTAssertEqual(sent["committed_words"] as? NSDictionary, expected)
        XCTAssertNotNil(expected)
    }

    func testAPhraseWithCommittedWordsIsQueuedWhole() throws {
        let words = LiveCommittedWords(units: ["and", "so"], throughSec: 2 / 16_000)
        var queue = LiveEndpointQueue()
        XCTAssertTrue(queue.admit([1, 2, 3], committedSamples: 2, utteranceID: 1, committedWords: words))
        XCTAssertEqual(queue.sampleCount, 3)
        // Nothing is left to decode once the words reach the end.
        XCTAssertTrue(queue.admit([4, 5], committedSamples: 2, utteranceID: 2, committedWords: words))
        let entry = try XCTUnwrap(queue.popFirst())
        XCTAssertEqual(entry.pcm, [1, 2, 3])
        XCTAssertEqual(entry.committedWords, words)
        XCTAssertTrue(queue.isEmpty)
        XCTAssertEqual(queue.sampleCount, 0)
    }

    private let frame = 320

    func testSilenceDoesNotProduceAnUtterance() {
        var detector = LiveUtteranceDetector()

        XCTAssertTrue(detector.push(samples(amplitude: 0, frames: 100)).isEmpty)
        XCTAssertNil(detector.flush())
    }

    func testNaturalPauseCommitsOnePhrase() {
        var detector = LiveUtteranceDetector()
        let speech = samples(amplitude: 0.04, frames: 55)
        let pause = samples(amplitude: 0, frames: 40)

        let completed = detector.push(speech + pause)

        XCTAssertEqual(completed.count, 1)
        XCTAssertGreaterThan(completed[0].count, 16_000)
        XCTAssertFalse(detector.isInSpeech)
    }

    func testTwoSpeechBurstsProduceTwoPhrases() {
        var detector = LiveUtteranceDetector()
        let speech = samples(amplitude: 0.04, frames: 45)
        let pause = samples(amplitude: 0, frames: 40)

        let completed = detector.push(speech + pause + speech + pause)

        XCTAssertEqual(completed.count, 2)
    }

    func testFlushReturnsActiveHalfSecondPhrase() {
        var detector = LiveUtteranceDetector()
        XCTAssertTrue(detector.push(samples(amplitude: 0.04, frames: 30)).isEmpty)

        let final = detector.flush()

        XCTAssertNotNil(final)
        XCTAssertGreaterThanOrEqual(final?.count ?? 0, 8_000)
        XCTAssertFalse(detector.isInSpeech)
    }

    func testFinishPreservesShortConfirmedCommandAndPartialFrame() {
        var detector = LiveUtteranceDetector()
        let command = samples(amplitude: 0.04, frames: 13) + [0.03, 0.03]
        XCTAssertTrue(detector.push(command).isEmpty)
        XCTAssertEqual(detector.flush(), command)
        XCTAssertNil(detector.flush())
    }

    func testShortCommandFollowedByPauseRetainsClosingTail() {
        var detector = LiveUtteranceDetector()
        let command = samples(amplitude: 0.04, frames: 13)
        let pause = samples(amplitude: 0, frames: 35)
        XCTAssertEqual(detector.push(command + pause), [command + samples(amplitude: 0, frames: 8)])
        XCTAssertNil(detector.flush())
    }

    func testSubOnsetBurstStaysRejectedAtFinishAndPause() {
        var detector = LiveUtteranceDetector()
        let burst = samples(amplitude: 0.04, frames: 12)
        XCTAssertTrue(detector.push(burst).isEmpty)
        XCTAssertNil(detector.flush())
        XCTAssertTrue(detector.push(burst + samples(amplitude: 0, frames: 40)).isEmpty)
        XCTAssertNil(detector.flush())
    }

    func testLengthCutLandsInTheQuietestRecentMoment() {
        var detector = LiveUtteranceDetector()
        // Dips at 20.2 s (deepest, but too far back), 26.2 s and 27.7 s, each of
        // 120 ms. The one at 26.2 s is the quietest within 3 s of the limit.
        var talk = speech(frames: 28 * 50)
        for (dip, amplitude) in [(1_010, Float(0)), (1_310, 0.01), (1_385, 0.02)] {
            talk.replaceSubrange(
                dip * frame..<(dip + 6) * frame, with: samples(amplitude: amplitude, frames: 6))
        }
        let cut = (1_310 + 3) * frame
        XCTAssertEqual(detector.push(talk), [Array(talk[..<cut])])
        // The rest opens the next utterance, so no word loses its start.
        XCTAssertEqual(detector.activeUtterance, Array(talk[cut...]))
        XCTAssertEqual(detector.flush(), Array(talk[cut...]))
    }

    func testSoftSpeechInANoisyRoomDoesNotShutOutTheSpeechAfterIt() {
        var detector = LiveUtteranceDetector()
        let room = samples(amplitude: 0.0084, frames: 100)
        // Words of 400 ms with 80 ms of the room between them. Averaging the
        // soft ones into the noise once raised the gate over the normal ones,
        // which then raised it further.
        func words(_ amplitude: Float, count: Int) -> [Float] {
            let word = samples(amplitude: amplitude, frames: 20) + samples(amplitude: 0.0084, frames: 4)
            return Array(repeating: word, count: count).flatMap { $0 }
        }
        let talk = words(0.05, count: 40)
        XCTAssertTrue(detector.push(room + words(0.02, count: 10)).isEmpty)
        let heard = detector.push(talk + samples(amplitude: 0.0084, frames: 40))
        XCTAssertEqual(heard.count, 1)
        XCTAssertGreaterThanOrEqual(heard.first?.count ?? 0, talk.count)
    }

    func testSteadyNoiseIsLearnedAndOpensNothingAfterwards() {
        for level: Float in [0.0084, 0.02, 0.084] {
            var detector = LiveUtteranceDetector()
            // A sudden loud hum can pass for speech until the gate has risen.
            XCTAssertLessThanOrEqual(detector.push(samples(amplitude: level, frames: 5 * 50)).count, 1)
            XCTAssertFalse(detector.isInSpeech, "\(level)")
            XCTAssertTrue(detector.push(samples(amplitude: level, frames: 60 * 50)).isEmpty, "\(level)")
            XCTAssertFalse(detector.isInSpeech, "\(level)")
        }
    }

    /// Traffic and wind swing far more than the gate, but below a voice.
    func testRumbleOpensNothingAndLeavesThePausesOfASpeakerAudible() {
        var (seed, drift): (UInt32, Float) = (1, 0)
        var rumble: [Float] = (0..<20 * 16_000).map { _ in
            seed = seed &* 1_664_525 &+ 1_013_904_223
            drift = 0.995 * drift + Float(seed >> 8) / Float(1 << 23) - 1
            return drift
        }
        let rms = sqrt(rumble.reduce(0) { $0 + $1 * $1 } / Float(rumble.count))
        rumble = rumble.map { $0 * 0.03 / rms }
        var detector = LiveUtteranceDetector()
        XCTAssertTrue(detector.push(rumble).isEmpty)
        XCTAssertFalse(detector.isInSpeech)

        // Two phrases of 2 s, each with a pause of 1 s after it.
        let phrase = speech(frames: 100) + samples(amplitude: 0, frames: 50)
        let talk = zip(phrase + phrase, rumble).map { $0 + $1 }
        XCTAssertEqual(detector.push(talk).count, 2)
    }

    func testLengthCutLandsWhereRecentFinalTextEnds() {
        var talk = speech(frames: 28 * 50)
        talk.replaceSubrange(26 * 50 * frame..<(26 * 50 + 6) * frame, with: samples(amplitude: 0, frames: 6))
        let pause = (26 * 50 + 3) * frame
        // Final text up to 27 s and a bit: split there, on a whole frame, so
        // that audio is neither decoded twice nor cut before its text.
        // Final text that ends more than 3 s back leaves the choice to the pause.
        for (committed, cut) in [(27 * 16_000 + 100, 27 * 16_000), (28 * 16_000, 28 * 16_000), (24 * 16_000, pause)] {
            var detector = LiveUtteranceDetector()
            XCTAssertTrue(detector.push(Array(talk.dropLast(frame))).isEmpty)
            XCTAssertEqual(
                detector.push(Array(talk.suffix(frame)), committedSamples: committed), [Array(talk[..<cut])])
            XCTAssertEqual(detector.flush(), cut == talk.count ? nil : Array(talk[cut...]))
        }
    }

    func testFinalTextOfOneUtteranceDoesNotMoveTheCutOfTheNext() {
        var detector = LiveUtteranceDetector()
        let even = speech(frames: 28 * 50)
        XCTAssertTrue(detector.push(Array(even.dropLast(frame))).isEmpty)
        let completed = detector.push(
            Array(even.suffix(frame)) + even, committedSamples: 26 * 16_000)
        XCTAssertEqual(completed.map(\.count), [26 * 16_000, evenCut])
    }

    /// Where `speech` is cut: its last dip, the quietest, ends at the limit.
    private let evenCut = (28 * 50 - 3) * 320

    func testForcedCutPreservesAShortContinuationAndSubframeFinish() {
        let block = speech(frames: 28 * 50)
        let tail = [Float](repeating: 0.08, count: 137)
        for suffix in [tail, samples(amplitude: 0.08, frames: 3) + tail] {
            var detector = LiveUtteranceDetector()
            // The audio callback straddles the 28-second decoder boundary.
            XCTAssertTrue(detector.push(Array(block.dropLast(71))).isEmpty)
            XCTAssertEqual(detector.push(Array(block.suffix(71)) + suffix), [Array(block[..<evenCut])])
            XCTAssertEqual(detector.flush(), Array(block[evenCut...]) + suffix)
            XCTAssertNil(detector.flush())
        }
    }

    func testForcedCutRetainsAnInternalPauseAndEndpointsTheShortSuffix() {
        var detector = LiveUtteranceDetector()
        let block = speech(frames: 28 * 50 - 5) + samples(amplitude: 0, frames: 5)
        let continuation = samples(amplitude: 0, frames: 4) + samples(amplitude: 0.08, frames: 2)
        let completed = detector.push(block + continuation + samples(amplitude: 0, frames: 35))
        XCTAssertEqual(completed, [
            Array(block[..<evenCut]),
            Array(block[evenCut...]) + continuation + samples(amplitude: 0, frames: 8),
        ])
        XCTAssertNil(detector.flush())
    }

    func testForcedCutAtFinishDoesNotQueueASilenceOnlyDecode() {
        var detector = LiveUtteranceDetector()
        let block = speech(frames: 28 * 50 - 6) + samples(amplitude: 0, frames: 6)
        XCTAssertEqual(
            detector.push(block + Array(repeating: Float(0), count: 513)), [Array(block[..<evenCut])])
        XCTAssertNil(detector.flush())
    }

    func testPauseSpanningTheCutRestoresNormalSpeechOnset() {
        var detector = LiveUtteranceDetector()
        let block = speech(frames: 28 * 50 - 15) + samples(amplitude: 0, frames: 15)
        XCTAssertEqual(detector.push(block), [Array(block[..<evenCut])])
        // Silence on both sides of the split completes one acoustic endpoint.
        XCTAssertTrue(detector.push(samples(amplitude: 0, frames: 20)).isEmpty)
        XCTAssertTrue(detector.push(samples(amplitude: 0.08, frames: 12)).isEmpty)
        XCTAssertNil(detector.flush())
    }

    func testEndpointQueueKeepsOnlyUncommittedAudioAndDrainsInOrderAtCapacity() {
        var queue = LiveEndpointQueue()
        for index in 0..<8 {
            XCTAssertTrue(queue.admit([99, Float(index)], committedSamples: 1))
        }
        XCTAssertEqual(queue.sampleCount, 8)
        // Fully committed audio consumes no queue slot, even at capacity.
        XCTAssertTrue(queue.admit([99], committedSamples: 1))
        XCTAssertFalse(queue.admit([8], committedSamples: 0))
        XCTAssertEqual(queue.count, 8)
        XCTAssertTrue(queue.needsCapturePause)
        XCTAssertEqual(queue.popFirst()?.pcm, [0])
        XCTAssertFalse(queue.needsCapturePause)
        XCTAssertTrue(queue.admit([8], committedSamples: 0))
        for index in 1...8 { XCTAssertEqual(queue.popFirst()?.pcm, [Float(index)]) }
        XCTAssertNil(queue.popFirst())
        XCTAssertEqual(queue.sampleCount, 0)
    }

    func testEndpointQueueBoundsQueuedPCMIndependentlyOfPhraseCount() {
        var queue = LiveEndpointQueue()
        let block = [Float](repeating: 0, count: 20 * 16_000)
        for _ in 0..<3 { XCTAssertTrue(queue.admit(block, committedSamples: 0)) }
        XCTAssertFalse(queue.admit([1], committedSamples: 0))
        XCTAssertEqual(queue.count, 3)
        XCTAssertEqual(queue.sampleCount, 60 * 16_000)
        XCTAssertEqual(queue.popFirst()?.pcm.count, block.count)
        XCTAssertTrue(queue.admit([1], committedSamples: 0))
        XCTAssertEqual(queue.sampleCount, 40 * 16_000 + 1)
    }

    func testPauseAtPhraseBoundaryReservesRoomForOneLongestUtterance() {
        var queue = LiveEndpointQueue()
        let block = [Float](repeating: 0, count: 16 * 16_000)
        XCTAssertTrue(queue.admit(block, committedSamples: 0))
        XCTAssertTrue(queue.admit(block, committedSamples: 0))
        XCTAssertFalse(queue.needsCapturePause, "exactly 28 seconds still fit")
        XCTAssertTrue(queue.admit([1], committedSamples: 0))
        XCTAssertTrue(queue.needsCapturePause)
    }

    func testLargeBatchMatchesIrregularCallbackChunks() {
        let input =
            samples(amplitude: 0.002, frames: 9)
            + samples(amplitude: 0.04, frames: 80)
            + samples(amplitude: 0, frames: 42)
            + samples(amplitude: 0.05, frames: 55)
            + samples(amplitude: 0, frames: 41)

        var batched = LiveUtteranceDetector()
        var chunked = LiveUtteranceDetector()
        let batchedOutput = batched.push(input)

        var chunkedOutput: [[Float]] = []
        var cursor = 0
        let callbackSizes = [137, 911, 43, 2_047, 319, 5_003]
        var callbackIndex = 0
        while cursor < input.count {
            let end = min(input.count, cursor + callbackSizes[callbackIndex % callbackSizes.count])
            chunkedOutput.append(contentsOf: chunked.push(Array(input[cursor..<end])))
            cursor = end
            callbackIndex += 1
        }

        XCTAssertEqual(batchedOutput, chunkedOutput)
        XCTAssertEqual(batched.flush(), chunked.flush())
        XCTAssertEqual(batched.isInSpeech, chunked.isInSpeech)
    }

    func testActiveUtteranceSnapshotIsNonMutatingAndIncludesPendingTail() {
        var detector = LiveUtteranceDetector()
        let speech = samples(amplitude: 0.04, frames: 20)
        let pendingTail = Array(repeating: Float(0.05), count: 137)

        XCTAssertTrue(detector.push(speech + pendingTail).isEmpty)
        let first = detector.activeUtterance
        let second = detector.activeUtterance

        XCTAssertNotNil(first)
        XCTAssertEqual(first, second)
        XCTAssertEqual(first?.count, 20 * frame + pendingTail.count)
        XCTAssertTrue(detector.isInSpeech)
    }

    func testActiveUtteranceDisappearsAfterEndpoint() {
        var detector = LiveUtteranceDetector()
        let completed = detector.push(
            samples(amplitude: 0.04, frames: 45)
                + samples(amplitude: 0, frames: 40))

        XCTAssertEqual(completed.count, 1)
        XCTAssertNil(detector.activeUtterance)
    }

    func testLiveDecodeResultDecodesStableAndMutableFields() throws {
        let json = Data(#"""
        {
          "language": "en",
          "commit_text": "stable words",
          "commit_through_sec": 1.4,
          "partial_tail": " changing edge",
          "commit_tokens": 2,
          "commit_confidence": 0.91,
          "holdback": true,
          "dropped_windows": 1,
          "end_of_utterance": false
        }
        """#.utf8)

        let result = try Engine.decoder().decode(LiveDecodeResult.self, from: json)

        XCTAssertEqual(result.language, "en")
        XCTAssertEqual(result.commitText, "stable words")
        XCTAssertEqual(result.commitThroughSec, 1.4)
        XCTAssertEqual(result.partialTail, " changing edge")
        XCTAssertEqual(result.commitTokens, 2)
        XCTAssertEqual(result.commitConfidence, 0.91)
        XCTAssertNil(result.continuationSeparator)
        XCTAssertTrue(result.holdback)
        XCTAssertFalse(result.endOfUtterance)
        XCTAssertFalse(result.hasFinalGap)
        var endpoint = result
        endpoint.endOfUtterance = true
        XCTAssertTrue(endpoint.hasFinalGap)
        endpoint.droppedWindows = 0
        XCTAssertFalse(endpoint.hasFinalGap)
    }

    func testUnicodeLiveCommitsCarryExactSeparatorsThroughHoldbackAndQueuedEndpoint() throws {
        let json = Data(#"""
        {
          "language": "zh", "commit_text": "你好", "commit_through_sec": 0.5,
          "partial_tail": "Rust世界", "commit_tokens": 2, "commit_confidence": 0.91,
          "holdback": false, "end_of_utterance": false, "dropped_windows": 0,
          "continuation_separator": "\t "
        }
        """#.utf8)
        let first = try Engine.decoder().decode(LiveDecodeResult.self, from: json)
        var text = "earlier phrase"
        var separator: String?
        XCTAssertTrue(first.appendCommit(to: &text, continuationSeparator: &separator))
        XCTAssertEqual(text, "earlier phrase 你好")
        XCTAssertEqual(separator, "\t ")

        var held = first
        held.commitText = ""
        held.holdback = true
        held.continuationSeparator = nil
        XCTAssertFalse(held.appendCommit(to: &text, continuationSeparator: &separator))
        XCTAssertEqual(separator, "\t ")

        var next = first
        next.commitText = "Rust"
        next.continuationSeparator = ""
        XCTAssertTrue(next.appendCommit(to: &text, continuationSeparator: &separator))
        XCTAssertEqual(text, "earlier phrase 你好\t Rust")
        var queue = LiveEndpointQueue()
        XCTAssertTrue(queue.admit(
            [0, 1], committedSamples: 1, utteranceID: 7,
            firstCommittedCharacter: "earlier phrase ".count, continuationSeparator: separator))
        // A new utterance resets its own boundary while this endpoint waits.
        separator = nil
        let entry = try XCTUnwrap(queue.popFirst())
        XCTAssertEqual(entry.pcm, [1])
        XCTAssertEqual(entry.firstCommittedCharacter, "earlier phrase ".count)
        var endpointSeparator = entry.continuationSeparator
        var endpoint = first
        endpoint.commitText = "世界"
        endpoint.endOfUtterance = true
        endpoint.continuationSeparator = nil
        XCTAssertTrue(endpoint.appendCommit(to: &text, continuationSeparator: &endpointSeparator))
        XCTAssertTrue(text.utf8.elementsEqual("earlier phrase 你好\t Rust世界".utf8))
        XCTAssertNil(separator)

        endpoint.commitText = "next"
        XCTAssertTrue(endpoint.appendCommit(to: &text, continuationSeparator: &separator))
        XCTAssertEqual(text, "earlier phrase 你好\t Rust世界 next")
    }

    func testEndpointFailureDrainRetainsEachUtterancesSourceSeparator() throws {
        var queue = LiveEndpointQueue()
        XCTAssertTrue(queue.admit([1], committedSamples: 0, utteranceID: 1, continuationSeparator: ""))
        XCTAssertTrue(queue.admit([2], committedSamples: 0, utteranceID: 2, continuationSeparator: "  "))
        let current = try XCTUnwrap(queue.popFirst())
        let drained = queue.drainAfterFailure(of: current)
        XCTAssertEqual(drained.map(\.utteranceID), [1, 2])
        XCTAssertEqual(drained.map(\.continuationSeparator), ["", "  "])
        XCTAssertTrue(queue.isEmpty)
    }

    func testLinkedLiveDecodeABIFailsClosedForNullEngine() {
        var out: UnsafeMutablePointer<CChar>?

        let code = fw_live_decode_pcm(nil, nil, 0, nil, &out)

        XCTAssertEqual(code, 2)
        XCTAssertNil(out)
        XCTAssertEqual(
            String(cString: fw_last_error_message()),
            "fw_live_decode_pcm: engine was NULL")
    }

    /// A tone of this level, far above the rumble the detector leaves out.
    private func samples(amplitude: Float, frames: Int) -> [Float] {
        (0..<frame * frames).map { $0 % 2 == 0 ? amplitude : -amplitude }
    }

    /// A level the detector keeps hearing: it dips for 20 ms every half second,
    /// where an unbroken tone is learned as background noise. Each dip is a
    /// little deeper than the one before, so the last is the quietest.
    private func speech(frames: Int) -> [Float] {
        (0..<frames).flatMap { index in
            let dip = 0.007 * sqrt(1 - Float(index) / Float(frames + 1))
            return samples(amplitude: index % 25 == 24 ? dip : 0.04, frames: 1)
        }
    }
}
