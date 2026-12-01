import XCTest

@MainActor
final class LiveQualityReviewerTests: XCTestCase {
    private func decoded(_ text: String) -> LiveDecodeResult {
        LiveDecodeResult(
            commitText: text, commitTokens: 1, commitConfidence: nil,
            holdback: false, endOfUtterance: true, droppedWindows: 0)
    }

    func testClosedAudioRemainsWholeWhenFastEndpointOnlyNeedsTheSuffix() async throws {
        let reviewer = LiveQualityReviewer(maxPhrases: 2, maxSamples: 4)
        var endpoints = LiveEndpointQueue()
        let full: [Float] = [1, 2, 3, 4]
        XCTAssertTrue(reviewer.reserve(id: 1, sessionID: "previous", pcm: full))
        XCTAssertTrue(endpoints.admit(full, committedSamples: 2, utteranceID: 1, firstCommittedCharacter: 7))
        let entry = try XCTUnwrap(endpoints.popFirst())
        XCTAssertEqual(entry.pcm, [3, 4])
        XCTAssertEqual(entry.firstCommittedCharacter, 7)
        let finished = expectation(description: "retained prior session")
        XCTAssertTrue(reviewer.enqueue(id: entry.utteranceID, decode: { pcm, token in
            XCTAssertEqual(pcm, full)
            XCTAssertFalse(token.isCancelled)
            return self.decoded("all four samples")
        }, finish: { result in
            XCTAssertEqual(try? result.get().commitText, "all four samples")
            finished.fulfill()
        }))
        reviewer.cancel(retaining: "previous")
        XCTAssertFalse(reviewer.reserve(id: 2, sessionID: "next", pcm: [5]))
        await fulfillment(of: [finished], timeout: 3)
        XCTAssertFalse(reviewer.hasPendingWork)
        XCTAssertTrue(reviewer.reserve(id: 2, sessionID: "next", pcm: [5]))
    }

    func testFastEndpointFailureReturnsOnlyClosedPhrasesInCaptureOrder() throws {
        var queue = LiveEndpointQueue()
        XCTAssertTrue(queue.admit([1, 2, 3], committedSamples: 1, utteranceID: 4,
                                  firstCommittedCharacter: 12))
        let failed = try XCTUnwrap(queue.popFirst())
        XCTAssertTrue(queue.admit([4], committedSamples: 0, utteranceID: 5))
        XCTAssertTrue(queue.admit([5, 6], committedSamples: 0, utteranceID: 6,
                                  qualitySkipReason: "The quality review queue was full."))
        let closed = queue.drainAfterFailure(of: failed)
        XCTAssertEqual(closed.map(\.utteranceID), [4, 5, 6])
        XCTAssertEqual(closed.map(\.firstCommittedCharacter), [12, nil, nil])
        XCTAssertEqual(closed[0].pcm, [2, 3])
        XCTAssertNotNil(closed[2].qualitySkipReason)
        XCTAssertEqual(queue.sampleCount, 0)
        XCTAssertTrue(queue.isEmpty)
    }

    func testCancellationDiscardsQueuedJobsAndFencesALateSuccess() async throws {
        let reviewer = LiveQualityReviewer(maxPhrases: 2, maxSamples: 6)
        let started = expectation(description: "native decode entered")
        var resume: CheckedContinuation<Void, Never>?
        var finishes = 0
        XCTAssertTrue(reviewer.reserve(id: 1, sessionID: "cancelled", pcm: [1, 2, 3, 4]))
        XCTAssertTrue(reviewer.reserve(id: 2, sessionID: "cancelled", pcm: [5]))
        XCTAssertFalse(reviewer.reserve(id: 3, sessionID: "cancelled", pcm: [6]))
        XCTAssertTrue(reviewer.enqueue(id: 1, decode: { _, token in
            await withCheckedContinuation { continuation in
                resume = continuation
                started.fulfill()
            }
            XCTAssertTrue(token.isCancelled)
            return self.decoded("late result")
        }, finish: { _ in finishes += 1 }))
        XCTAssertTrue(reviewer.enqueue(id: 2, decode: { _, _ in
            XCTFail("cancelled queued audio reached the model")
            return self.decoded("never")
        }, finish: { _ in finishes += 1 }))
        await fulfillment(of: [started], timeout: 3)
        let draining = try XCTUnwrap(reviewer.cancel())
        XCTAssertFalse(reviewer.reserve(id: 3, sessionID: "next", pcm: [1, 2, 3]))
        XCTAssertTrue(reviewer.reserve(id: 3, sessionID: "next", pcm: [1, 2]))
        resume?.resume()
        await draining.value
        XCTAssertEqual(finishes, 0)
        XCTAssertTrue(reviewer.reserve(id: 4, sessionID: "next", pcm: [1, 2, 3, 4]))
    }
}
