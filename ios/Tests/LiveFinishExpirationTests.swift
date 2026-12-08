import UIKit
import XCTest
@testable import FrankenWhisper

@MainActor
final class LiveFinishExpirationTests: XCTestCase {
    func testAppInitializationRetainsTheKeyboardHandoffForRecovery() throws {
        // Exercise the app entry point. The bridge's isolated tests cover
        // relaunch state transitions, but an extra write at startup used to
        // immediately erase the prefix, previous transaction and review.
        let defaults = try XCTUnwrap(UserDefaults(suiteName: DictationBridge.appGroup))
        let keys = ["dictation.snapshot.v1", "dictation.previous.v1", "dictation.quality.v1"]
        let saved = keys.map { defaults.object(forKey: $0) }
        defer {
            for (key, value) in zip(keys, saved) {
                if let value { defaults.set(value, forKey: key) }
                else { defaults.removeObject(forKey: key) }
            }
            defaults.synchronize()
        }
        let earlier = try XCTUnwrap(PreviousDictation(sessionID: "earlier", text: "First phrase"))
        DictationBridge.writePrevious(earlier, in: defaults)
        let snapshot = DictationSnapshot(
            sessionID: "active", state: .failed, text: "Keep this prefix", revision: 3,
            message: "Interrupted", level: nil, spectrum: nil, expiresAt: nil, updatedAt: 123,
            previousSessionID: earlier.sessionID, incompleteTranscript: true)
        DictationBridge.write(snapshot, in: defaults)
        DictationQualityStore.begin(sessionID: snapshot.sessionID, previousSessionID: nil, in: defaults)

        _ = FrankenWhisperApp()
        XCTAssertEqual(DictationBridge.read(in: defaults), snapshot)
        XCTAssertEqual(DictationBridge.readPrevious(sessionID: earlier.sessionID, in: defaults), earlier)
        XCTAssertNotNil(DictationQualityStore.read(sessionID: snapshot.sessionID, in: defaults))
    }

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
