import UIKit
import XCTest
@testable import FrankenWhisper

@MainActor
final class LiveFinishExpirationTests: XCTestCase {
    func testExpirationPublishesTheRecoverablePrefixBeforeReleasingBackgroundTime() throws {
        var expire: LabModel.FinishExpiration?
        var published: [DictationSnapshot] = []
        let old = DictationBridge.read()
        defer { DictationBridge.write(old) }
        let model = LabModel(
            acquireFinishTime: { handler in
                expire = handler
                return UIBackgroundTaskIdentifier(rawValue: 7)
            },
            releaseFinishTime: { _ in published.append(DictationBridge.read()) })
        model.liveDictationText = "committed prefix"
        model.livePartialText = "uncommitted preview"
        model.liveDictationState = .finishing
        model.beginLiveFinishBackgroundTask()
        let callback = try XCTUnwrap(expire)
        callback()

        XCTAssertEqual(published.count, 1)
        let snapshot = try XCTUnwrap(published.first)
        XCTAssertEqual(snapshot.state, .failed)
        XCTAssertEqual(snapshot.text, "committed prefix")
        XCTAssertEqual(snapshot.incompleteTranscript, true)
        XCTAssertNil(snapshot.expiresAt)
        XCTAssertTrue(model.livePartialText.isEmpty)
        callback()
        XCTAssertEqual(published.count, 1)
    }

    func testEndedGrantCannotExpireANewerGrantEvenWhenUIKitReusesAnIdentifier() throws {
        var expirations: [LabModel.FinishExpiration] = []
        var ends = 0
        let old = DictationBridge.read()
        defer { DictationBridge.write(old) }
        let model = LabModel(
            acquireFinishTime: { handler in
                expirations.append(handler)
                return UIBackgroundTaskIdentifier(rawValue: 11)
            },
            releaseFinishTime: { _ in ends += 1 })
        model.beginLiveFinishBackgroundTask()
        let stale = try XCTUnwrap(expirations.first)
        model.endLiveFinishBackgroundTask()
        model.liveDictationState = .finishing
        model.beginLiveFinishBackgroundTask()
        XCTAssertEqual(expirations.count, 2)
        stale()
        XCTAssertEqual(model.liveDictationState, .finishing)
        XCTAssertFalse(model.liveTranscriptIncomplete)
        XCTAssertEqual(ends, 1)

        let current = try XCTUnwrap(expirations.last)
        model.liveDictationState = .failed("Microphone stopped")
        current()
        XCTAssertEqual(model.liveDictationState, .failed("Microphone stopped"))
        XCTAssertFalse(model.liveTranscriptIncomplete)
        XCTAssertEqual(ends, 2)
    }
}
