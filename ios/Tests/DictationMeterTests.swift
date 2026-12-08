import Foundation
import XCTest

final class DictationMeterTests: XCTestCase {
    func testOnlyFreshCaptureCanAttachToAFieldAndSilentMeterCanResumeDelivery() throws {
        let suite = "DictationSignal." + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let document = UUID()
        var base = DictationSnapshot.empty
        base.sessionID = "speech"
        base.state = .listening
        base.text = "private words"
        base.revision = 2
        base.updatedAt = 100
        base.expiresAt = 3_700
        DictationBridge.write(base, in: defaults)
        var reader = DictationBridge.SnapshotReader()
        var context = DictationKeyboardDelivery()
        let stale = context.observe(reader.read(in: defaults), document: document, at: 110)
        XCTAssertTrue(stale.missingSignal)
        XCTAssertFalse(stale.mayAttach)
        XCTAssertFalse(stale.mayInsert)

        XCTAssertTrue(DictationBridge.writeMeter(sessionID: base.sessionID, revision: base.revision,
            level: 0, spectrum: [0, 0], updatedAt: 111, in: defaults))
        let fresh = reader.read(in: defaults)
        XCTAssertEqual(fresh.revision, base.revision)
        let resumed = context.observe(fresh, document: document, at: 111.25)
        XCTAssertTrue(resumed.resumed)
        XCTAssertTrue(resumed.mayAttach)
        XCTAssertTrue(resumed.mayInsert)
        XCTAssertFalse(context.observe(fresh, document: document, at: 112).resumed)
        XCTAssertFalse(context.observe(fresh, document: document, at: 115).mayInsert)
        XCTAssertFalse(context.observe(fresh, document: document, at: 104).mayInsert)
    }

    func testOnlyTheListeningFieldCanDrainFinishingOrIdleText() {
        let original = UUID(), other = UUID()
        var context = DictationKeyboardDelivery()
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "current"
        snapshot.state = .listening
        snapshot.text = "final words"
        snapshot.updatedAt = 10
        XCTAssertTrue(context.observe(snapshot, document: original, at: 10).mayAttach)
        snapshot.state = .finishing
        let finishing = context.observe(snapshot, document: original, at: 23)
        XCTAssertTrue(finishing.mayInsert)
        XCTAssertFalse(finishing.mayAttach)
        snapshot.state = .idle
        XCTAssertTrue(context.observe(snapshot, document: original, at: 24).mayInsert)
        XCTAssertFalse(context.observe(snapshot, document: other, at: 24).mayInsert)
        snapshot.state = .finishing
        XCTAssertFalse(context.observe(snapshot, document: other, at: 24).mayAttach)
        XCTAssertFalse(context.observe(snapshot, document: original, at: 24).mayInsert)
        var receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: original)
        XCTAssertEqual(receipt.reserve(snapshot, document: other, explicit: true), "final words")
        snapshot.state = .listening
        snapshot.updatedAt = 30
        snapshot.expiresAt = 29
        XCTAssertFalse(context.observe(snapshot, document: original, at: 30).mayAttach)
    }

    func testFinishedQualityOnlyDictationRemainsAvailableForManualRecovery() throws {
        let suite = "DictationQualityRecovery." + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "finished"
        DictationBridge.write(snapshot, in: defaults)
        DictationQualityStore.begin(sessionID: snapshot.sessionID, previousSessionID: nil, in: defaults)
        XCTAssertTrue(DictationQualityStore.record(.reviewed(
            sessionID: snapshot.sessionID, utteranceID: 1, startCharacter: 0, original: "",
            candidate: "Recovered by the quality model", confidence: nil), in: defaults))
        DictationBridge.recoverAfterRelaunch(in: defaults, now: 20)
        let restored = DictationBridge.read(in: defaults)
        let history = try XCTUnwrap(DictationQualityStore.read(sessionID: restored.sessionID, in: defaults))
        XCTAssertEqual(history.reviewedTranscript(for: restored.sessionID, original: restored.text),
                       "Recovered by the quality model")
        var context = DictationKeyboardDelivery()
        XCTAssertFalse(context.observe(restored, document: UUID(), at: 21).mayInsert)
    }

    func testRelaunchRecoversCommittedSuffixAndSettlesOrphanedReview() throws {
        let suite = "DictationRelaunchTests." + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let document = UUID()
        let old = try XCTUnwrap(PreviousDictation(sessionID: "old", text: "Earlier dictation"))
        DictationBridge.writePrevious(old, in: defaults)
        var snapshot = DictationSnapshot(
            sessionID: "current", state: .listening, text: "日本語", revision: 4,
            message: nil, level: 0.7, spectrum: [0.5], expiresAt: 300, updatedAt: 100,
            previousSessionID: old.sessionID)
        var receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: document)
        XCTAssertEqual(receipt.reserve(snapshot, document: document, explicit: true), "日本語")
        receipt.confirm(try XCTUnwrap(receipt.attempt).id)
        snapshot.text += " café"
        snapshot.revision += 1
        DictationBridge.write(snapshot, in: defaults)
        DictationQualityStore.begin(sessionID: snapshot.sessionID, previousSessionID: nil, in: defaults)
        let pending = DictationQualityReview.pending(
            sessionID: snapshot.sessionID, utteranceID: 2, startCharacter: 3, original: " café")
        XCTAssertTrue(DictationQualityStore.record(pending, in: defaults))

        DictationBridge.recoverAfterRelaunch(in: defaults, now: 120)
        let recovered = DictationBridge.read(in: defaults)
        XCTAssertEqual(recovered.sessionID, snapshot.sessionID)
        XCTAssertEqual(recovered.revision, snapshot.revision)
        XCTAssertEqual(recovered.text, snapshot.text)
        XCTAssertEqual(recovered.state, .failed)
        XCTAssertEqual(recovered.incompleteTranscript, true)
        XCTAssertNil(recovered.expiresAt)
        XCTAssertFalse(recovered.canEndSession(at: 121))
        XCTAssertNil(recovered.spectrum)
        XCTAssertEqual(receipt.reserve(recovered, document: document, explicit: true), " café")
        XCTAssertEqual(DictationBridge.readPrevious(sessionID: try XCTUnwrap(recovered.previousSessionID),
                                                   in: defaults), old)
        let review = try XCTUnwrap(DictationQualityStore.read(sessionID: snapshot.sessionID,
                                                              in: defaults)?.reviews.first)
        XCTAssertEqual(review.outcome, .unreviewed)
        XCTAssertEqual(review.original, " café")
        DictationBridge.recoverAfterRelaunch(in: defaults, now: 121)
        XCTAssertEqual(DictationBridge.read(in: defaults), recovered)
    }

    func testRelaunchDisarmsCompletedDictationAndMarksUnfinishedCapture() throws {
        let suite = "DictationTerminalTests." + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        DictationBridge.recoverAfterRelaunch(in: defaults)
        XCTAssertEqual(DictationBridge.read(in: defaults), .empty)
        for state in [DictationSnapshot.State.armed, .finishing] {
            let snapshot = DictationSnapshot(
                sessionID: "s", state: state, text: "committed", revision: 1,
                message: nil, level: 0, spectrum: nil, expiresAt: 300, updatedAt: 100)
            DictationBridge.write(snapshot, in: defaults)
            DictationBridge.recoverAfterRelaunch(in: defaults, now: 120)
            let restored = DictationBridge.read(in: defaults)
            XCTAssertEqual(restored.state, state == .armed ? .idle : .failed)
            XCTAssertEqual(restored.incompleteTranscript == true, state == .finishing)
            XCTAssertNil(restored.expiresAt)
            XCTAssertEqual(restored.text, "committed")
        }
    }

    func testCommandTimeoutOffersForegroundWithoutReplayingCommands() {
        var wait = DictationCommandWait()
        var snapshot = DictationSnapshot(
            sessionID: "first", state: .armed, text: "saved", revision: 4,
            message: nil, level: 0, spectrum: nil, expiresAt: 300, updatedAt: 100)
        wait.sent(.start, for: snapshot, at: 10)
        XCTAssertEqual(wait.prompt(for: snapshot, at: 13.9), .waiting(.start))
        XCTAssertEqual(wait.prompt(for: snapshot, at: 14), .openApp(startRequested: true))

        // An ordinary acknowledgement rolls over the insertion transaction.
        snapshot.sessionID = "second"
        snapshot.state = .listening
        XCTAssertNil(wait.prompt(for: snapshot, at: 15))
        wait.sent(.stop, for: snapshot, at: 16)
        XCTAssertEqual(wait.prompt(for: snapshot, at: 20), .openApp(startRequested: false))
        snapshot.state = .finishing
        XCTAssertEqual(wait.prompt(for: snapshot, at: 21), .waiting(.stop))
        XCTAssertEqual(wait.prompt(for: snapshot, at: 25), .openApp(startRequested: false))
        snapshot.state = .armed
        XCTAssertNil(wait.prompt(for: snapshot, at: 26))
        wait.sent(.endSession, for: snapshot, at: 27)
        XCTAssertEqual(wait.prompt(for: snapshot, at: 31), .openApp(startRequested: false))
        snapshot.state = .idle
        XCTAssertNil(wait.prompt(for: snapshot, at: 32))
    }

    func testMeterUpdatesDoNotRewriteTextOrCrossTransactionBoundaries() throws {
        let suite = "DictationMeterTests." + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        var base = DictationSnapshot(
            sessionID: "first", state: .listening, text: String(repeating: "speech ", count: 8_000),
            revision: 3, message: nil, level: 0.2, spectrum: [0.1], expiresAt: 300, updatedAt: 100)
        DictationBridge.write(base, in: defaults)
        let original = try XCTUnwrap(defaults.data(forKey: "dictation.snapshot.v1"))
        func meter(_ time: TimeInterval) -> Bool {
            DictationBridge.writeMeter(sessionID: base.sessionID, revision: base.revision,
                                       level: 0.75, spectrum: [0.6], updatedAt: time, in: defaults)
        }

        // A v1 reader never negotiates the meter lane; the producer must
        // continue publishing complete snapshots for that session.
        XCTAssertEqual(DictationBridge.read(in: defaults), base)
        XCTAssertFalse(meter(101))

        var reader = DictationBridge.SnapshotReader()
        XCTAssertEqual(reader.read(in: defaults), base)
        XCTAssertTrue(meter(101))
        XCTAssertEqual(defaults.data(forKey: "dictation.snapshot.v1"), original)
        XCTAssertLessThan(try XCTUnwrap(defaults.data(forKey: "dictation.meter.v1")).count, 256)
        var expected = base
        expected.level = 0.75
        expected.spectrum = [0.6]
        expected.updatedAt = 101
        XCTAssertEqual(reader.read(in: defaults), expected)
        XCTAssertEqual(DictationBridge.read(in: defaults), base)

        base.state = .finishing
        DictationBridge.write(base, in: defaults)
        XCTAssertEqual(reader.read(in: defaults), base)
        base.state = .listening
        base.revision += 1
        base.text += "more words"
        DictationBridge.write(base, in: defaults)
        XCTAssertEqual(reader.read(in: defaults), base)
        XCTAssertTrue(meter(99)) // Earlier than the authoritative snapshot.
        XCTAssertEqual(reader.read(in: defaults), base)

        base.sessionID = "second"
        DictationBridge.write(base, in: defaults)
        XCTAssertFalse(meter(110))
        XCTAssertEqual(reader.read(in: defaults), base)
        XCTAssertTrue(meter(110))
        DictationBridge.write(.empty, in: defaults)
        XCTAssertEqual(reader.read(in: defaults), .empty)
    }
}
