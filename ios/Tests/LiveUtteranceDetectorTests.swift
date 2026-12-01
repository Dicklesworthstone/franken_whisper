import FwCore
import XCTest

final class LiveUtteranceDetectorTests: XCTestCase {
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
        XCTAssertTrue(result.holdback)
        XCTAssertFalse(result.endOfUtterance)
        XCTAssertFalse(result.hasFinalGap)
        var endpoint = result
        endpoint.endOfUtterance = true
        XCTAssertTrue(endpoint.hasFinalGap)
        endpoint.droppedWindows = 0
        XCTAssertFalse(endpoint.hasFinalGap)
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

    private func samples(amplitude: Float, frames: Int) -> [Float] {
        Array(repeating: amplitude, count: frame * frames)
    }
}
