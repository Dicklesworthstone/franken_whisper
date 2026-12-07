import XCTest
import UIKit

final class FrankenWhisperSharedStoreTests: XCTestCase {
    func testKeyboardCanEndAnActiveMicrophoneWithoutAnyDictatedText() {
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "first"
        snapshot.expiresAt = 20
        for state in [DictationSnapshot.State.armed, .listening, .finishing] {
            snapshot.state = state
            XCTAssertTrue(snapshot.canEndSession(at: 19))
            XCTAssertFalse(snapshot.canEndSession(at: 20))
        }
        snapshot.state = .idle
        XCTAssertFalse(snapshot.canEndSession(at: 19))
        snapshot.state = .failed
        XCTAssertFalse(snapshot.canEndSession(at: 19))
        snapshot.state = .finishing
        snapshot.expiresAt = nil
        XCTAssertFalse(snapshot.canEndSession(at: 19))
    }

    func testDelayedKeyboardCommandCannotControlTheNextTransaction() throws {
        let command = DictationCommand(id: "id", action: .endSession, createdAt: 1, targetSessionID: "first")
        let decoded = try JSONDecoder().decode(DictationCommand.self, from: JSONEncoder().encode(command))
        XCTAssertTrue(decoded.applies(to: "first"))
        XCTAssertFalse(decoded.applies(to: "next"))
        let old = Data(#"{"id":"old","action":"stop","createdAt":1}"#.utf8)
        let legacy = try JSONDecoder().decode(DictationCommand.self, from: old)
        XCTAssertTrue(legacy.applies(to: "first"))
        XCTAssertFalse(legacy.applies(to: ""))
    }

    func testRecoveryRollsOverWithoutReplayingPriorDictationIntoTheNewField() throws {
        let suite = "frankenwhisper.dictation.tests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let previous = try XCTUnwrap(PreviousDictation(
            sessionID: "first", text: "First phrase 👩🏽‍🚀", incompleteTranscript: true))
        DictationBridge.writePrevious(previous, in: defaults)

        var next = DictationSnapshot.empty
        next.sessionID = "next"
        next.previousSessionID = previous.sessionID
        let reopened = try JSONDecoder().decode(
            DictationSnapshot.self, from: JSONEncoder().encode(next))
        let id = try XCTUnwrap(reopened.previousSessionID)
        XCTAssertEqual(DictationBridge.readPrevious(sessionID: id, in: defaults), previous)
        let document = UUID()
        var receipt = DictationDelivery(sessionID: next.sessionID, documentID: document)
        XCTAssertNil(receipt.reserve(reopened, document: document, explicit: false))
        next.text = "New text"
        XCTAssertEqual(receipt.reserve(next, document: document, explicit: false), "New text")
        XCTAssertNil(PreviousDictation(sessionID: "empty", text: ""))

        let replacement = try XCTUnwrap(PreviousDictation(sessionID: next.sessionID, text: next.text))
        DictationBridge.writePrevious(replacement, in: defaults)
        XCTAssertNil(DictationBridge.readPrevious(sessionID: id, in: defaults))
        XCTAssertEqual(DictationBridge.readPrevious(sessionID: next.sessionID, in: defaults), replacement)
        DictationBridge.writePrevious(nil, in: defaults)
        XCTAssertNil(DictationBridge.readPrevious(sessionID: next.sessionID, in: defaults))
    }

    func testOlderKeyboardSnapshotHasNoPreviousDictation() throws {
        let data = Data(#"{"sessionID":"old","state":"idle","text":"original","revision":1,"updatedAt":0}"#.utf8)
        let old = try JSONDecoder().decode(DictationSnapshot.self, from: data)
        XCTAssertNil(old.previousSessionID)
        XCTAssertNil(old.incompleteTranscript)
        XCTAssertEqual(old.text, "original")
    }

    func testReopenedKeyboardDoesNotReplayAnUnconfirmedInsertion() throws {
        let document = UUID()
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "utterance"
        snapshot.text = "Say 👩🏽‍🚀"
        var receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: document)
        XCTAssertEqual(receipt.reserve(snapshot, document: document, explicit: false), snapshot.text)
        let firstID = try XCTUnwrap(receipt.attempt?.id)
        var reopened = try JSONDecoder().decode(
            DictationDelivery.self, from: JSONEncoder().encode(receipt))
        snapshot.text += " again"
        XCTAssertNil(reopened.reserve(snapshot, document: document, explicit: false))
        reopened.confirm(firstID)
        XCTAssertEqual(reopened.reserve(snapshot, document: document, explicit: false, before: "Say 👩🏽‍🚀"), " again")
        reopened.confirm(firstID)
        XCTAssertNotNil(reopened.attempt)
    }

    func testDeliveryCarriesUnicodeScalarsThatExtendAnAlreadyInsertedGrapheme() throws {
        for (base, continuation) in [("ก", "\u{0E49}"), ("မ", "\u{103C}"), ("👩", "\u{200D}💻")] {
            let document = UUID()
            var snapshot = DictationSnapshot.empty
            snapshot.sessionID = UUID().uuidString
            snapshot.text = base
            var receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: document)
            XCTAssertEqual(receipt.reserve(snapshot, document: document, explicit: false), base)
            let firstID = try XCTUnwrap(receipt.attempt?.id)
            // A newer snapshot can arrive before the old insertion is confirmed.
            snapshot.text += continuation
            XCTAssertEqual(snapshot.text.count, base.count)
            receipt = try JSONDecoder().decode(DictationDelivery.self, from: JSONEncoder().encode(receipt))
            receipt.confirm(firstID)
            XCTAssertTrue(receipt.hasUndeliveredText(in: snapshot))
            XCTAssertFalse(receipt.hasDelivered(snapshot))
            let suffix = try XCTUnwrap(receipt.reserve(snapshot, document: document, explicit: false, before: base))
            XCTAssertTrue(suffix.utf8.elementsEqual(continuation.utf8))
            XCTAssertTrue(DictationDelivery.insertionIsVisible(
                before: base, after: snapshot.text, inserted: suffix))
            receipt.confirm(try XCTUnwrap(receipt.attempt?.id))
            XCTAssertTrue(receipt.hasDelivered(snapshot))
            XCTAssertFalse(receipt.hasUndeliveredText(in: snapshot))
            XCTAssertNil(receipt.reserve(snapshot, document: document, explicit: false))
        }
    }

    func testOlderDeliveryReceiptsResumeAtTheirExistingCharacterBoundary() throws {
        let document = UUID()
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "older-session"
        snapshot.text = "你好 世界"
        let legacy = try JSONSerialization.data(withJSONObject: [
            "sessionID": snapshot.sessionID,
            "documentID": document.uuidString,
            "confirmedCharacters": 2,
        ])
        var receipt = try JSONDecoder().decode(DictationDelivery.self, from: legacy)
        XCTAssertEqual(receipt.reserve(snapshot, document: document, explicit: false, before: "你好"), " 世界")
        receipt.confirm(try XCTUnwrap(receipt.attempt?.id))
        XCTAssertTrue(receipt.hasDelivered(snapshot))
    }

    func testMovingToAnotherFieldRequiresExplicitRecovery() throws {
        let original = UUID()
        let destination = UUID()
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "utterance"
        snapshot.text = "One"
        var receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: original)
        XCTAssertEqual(receipt.reserve(snapshot, document: original, explicit: false), "One")
        receipt.confirm(try XCTUnwrap(receipt.attempt?.id))
        snapshot.text += " two"
        XCTAssertNil(receipt.reserve(snapshot, document: destination, explicit: false))
        XCTAssertEqual(receipt.reserve(snapshot, document: destination, explicit: true), " two")
        receipt.confirm(try XCTUnwrap(receipt.attempt?.id))
        XCTAssertNil(receipt.reserve(snapshot, document: destination, explicit: false))
        snapshot.sessionID = "next"
        XCTAssertNil(receipt.reserve(snapshot, document: destination, explicit: true))
    }

    func testMovingCaretWithinFieldRequiresRecoveryBeforeFurtherInsertion() throws {
        let document = UUID()
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "dictation"
        snapshot.text = "first phrase"
        var receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: document)
        XCTAssertEqual(receipt.reserve(snapshot, document: document, explicit: false), "first phrase")
        receipt.confirm(try XCTUnwrap(receipt.attempt?.id))

        snapshot.text += " second"
        XCTAssertNil(receipt.reserve(snapshot, document: document, explicit: false, before: "another phrase"))
        XCTAssertNil(receipt.reserve(snapshot, document: document, explicit: false, before: nil))
        XCTAssertNil(receipt.reserve(snapshot, document: document, explicit: false, before: ""))
        XCTAssertNil(receipt.attempt)
        XCTAssertEqual(receipt.reserve(snapshot, document: document, explicit: true, before: "new caret"), " second")
        receipt.confirm(try XCTUnwrap(receipt.attempt?.id))

        // Reopening the keyboard must remember which part was inserted here.
        receipt = try JSONDecoder().decode(DictationDelivery.self, from: JSONEncoder().encode(receipt))
        snapshot.text += " third"
        XCTAssertNil(receipt.reserve(snapshot, document: document, explicit: false, before: "first phrase"))
        XCTAssertEqual(receipt.reserve(snapshot, document: document, explicit: false, before: "new caret second"), " third")
    }

    func testContinuationAcceptsAHostTruncatedDictationPrefix() throws {
        let document = UUID()
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "dictation"
        snapshot.text = "spoken words 👩🏽‍🚀"
        var receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: document)
        _ = receipt.reserve(snapshot, document: document, explicit: false)
        receipt.confirm(try XCTUnwrap(receipt.attempt?.id))
        snapshot.text += " next"
        XCTAssertEqual(receipt.reserve(snapshot, document: document, explicit: false, before: "words 👩🏽‍🚀"), " next")
    }

    func testRetryIncludesUnconfirmedSuffixAndIgnoresLateAcknowledgment() throws {
        let document = UUID()
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "utterance"
        snapshot.text = "One"
        var receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: document)
        XCTAssertEqual(receipt.reserve(snapshot, document: document, explicit: false), "One")
        let oldID = try XCTUnwrap(receipt.attempt?.id)
        snapshot.text += " two"
        XCTAssertEqual(receipt.reserve(snapshot, document: document, explicit: true), "One two")
        let newID = try XCTUnwrap(receipt.attempt?.id)
        receipt.confirm(oldID)
        XCTAssertEqual(receipt.confirmedCharacters, 0)
        XCTAssertEqual(receipt.attempt?.id, newID)
        receipt.confirm(newID)
        XCTAssertEqual(receipt.confirmedCharacters, snapshot.text.count)
        XCTAssertNil(receipt.attempt)
    }

    func testUnsentRetryRestoresTheOriginalAmbiguousAttempt() throws {
        let first = UUID()
        let second = UUID()
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "dictation"
        snapshot.text = "phrase"
        var receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: first)
        _ = receipt.reserve(snapshot, document: first, explicit: false)
        let original = receipt
        _ = receipt.reserve(snapshot, document: second, explicit: true)
        let retry = try XCTUnwrap(receipt.attempt?.id)
        receipt.restoreUnsent(retry, to: original)
        XCTAssertEqual(receipt, original)
        XCTAssertNil(receipt.reserve(snapshot, document: first, explicit: false))
        _ = receipt.reserve(snapshot, document: second, explicit: true)
        let newer = receipt
        receipt.restoreUnsent(retry, to: original)
        XCTAssertEqual(receipt, newer)
    }

    func testHostConfirmationRequiresAnObservableChange() {
        XCTAssertFalse(DictationDelivery.insertionIsVisible(before: "Yes", after: "Yes", inserted: "Yes"))
        XCTAssertFalse(DictationDelivery.insertionIsVisible(before: "hello", after: "o", inserted: "go"))
        XCTAssertTrue(DictationDelivery.insertionIsVisible(before: nil, after: "Yes", inserted: "Yes"))
        XCTAssertFalse(DictationDelivery.insertionIsVisible(before: nil, after: "s", inserted: "Yes"))
        XCTAssertFalse(DictationDelivery.insertionIsVisible(before: "hello", after: "o", inserted: "go"))
        XCTAssertFalse(DictationDelivery.insertionIsVisible(before: nil, after: nil, inserted: "Yes"))
        XCTAssertFalse(DictationDelivery.insertionIsVisible(before: "", after: "", inserted: "Yes"))
        XCTAssertFalse(DictationDelivery.insertionIsVisible(before: "A", after: "A no", inserted: " yes"))
        XCTAssertTrue(DictationDelivery.insertionIsVisible(before: "", after: "Yes", inserted: "Yes"))
        XCTAssertTrue(DictationDelivery.insertionIsVisible(before: "A", after: "es", inserted: " yes"))
    }

    func testWrongCursorWithTheSameLastWordKeepsTheDictationAvailableForRetry() throws {
        let document = UUID()
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "same-field"
        snapshot.text = " tomorrow"
        var receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: document)
        let suffix = try XCTUnwrap(receipt.reserve(snapshot, document: document, explicit: false))
        let attemptID = try XCTUnwrap(receipt.attempt?.id)
        if DictationDelivery.insertionIsVisible(before: "We leave", after: "They arrive tomorrow", inserted: suffix) {
            receipt.confirm(attemptID)
        }
        XCTAssertEqual(receipt.confirmedCharacters, 0)
        XCTAssertEqual(receipt.reserve(snapshot, document: document, explicit: true), suffix)
    }

    func testHostCanExpandOrTruncateAConsistentCursorWindow() {
        XCTAssertTrue(DictationDelivery.insertionIsVisible(
            before: "leave", after: "We leave tomorrow", inserted: " tomorrow"))
        XCTAssertTrue(DictationDelivery.insertionIsVisible(
            before: "We leave", after: "ave tomorrow", inserted: " tomorrow"))
        XCTAssertFalse(DictationDelivery.insertionIsVisible(
            before: "", after: "Something else tomorrow", inserted: " tomorrow"))
    }

    func testLiveDictationSurfacesRemainReadableInBothAppearances() throws {
        let darkTraits = UITraitCollection(userInterfaceStyle: .dark)
        let lightTraits = UITraitCollection(userInterfaceStyle: .light)
        let background = UIColor(Lab.background)
        let panel = UIColor(Lab.panelStrong)
        let text = UIColor(Lab.textPrimary)

        let darkBackground = try rgba(background.resolvedColor(with: darkTraits))
        let lightBackground = try rgba(background.resolvedColor(with: lightTraits))
        let darkPanel = try rgba(panel.resolvedColor(with: darkTraits))
        let lightPanel = try rgba(panel.resolvedColor(with: lightTraits))
        let darkText = try rgba(text.resolvedColor(with: darkTraits))
        let lightText = try rgba(text.resolvedColor(with: lightTraits))

        XCTAssertGreaterThan(contrastRatio(darkText, darkBackground), 7)
        XCTAssertGreaterThan(contrastRatio(lightText, lightBackground), 7)
        XCTAssertGreaterThan(contrastRatio(darkText, darkPanel), 7)
        XCTAssertGreaterThan(contrastRatio(lightText, lightPanel), 7)
        XCTAssertNotEqual(darkBackground, lightBackground)
        XCTAssertNotEqual(darkPanel, lightPanel)
    }

    func testOnlyGeneratedStagedMediaNamesAreAccepted() {
        let generated = "\(UUID().uuidString).m4a"
        XCTAssertTrue(FrankenWhisperSharedStore.isValidStagedMediaName(generated))

        for malformed in [
            ".",
            "..",
            "../recording.m4a",
            "/tmp/recording.m4a",
            "recording.m4a",
            "\(UUID().uuidString)",
            "\(UUID().uuidString).m4a/extra",
            "\(UUID().uuidString).thisextensionistoolong"
        ] {
            XCTAssertFalse(
                FrankenWhisperSharedStore.isValidStagedMediaName(malformed),
                "unexpectedly accepted \(malformed)"
            )
        }
    }

    private func rgba(_ color: UIColor) throws -> [CGFloat] {
        var red: CGFloat = 0
        var green: CGFloat = 0
        var blue: CGFloat = 0
        var alpha: CGFloat = 0
        guard color.getRed(&red, green: &green, blue: &blue, alpha: &alpha) else {
            throw XCTSkip("Theme color could not be resolved in the active color space")
        }
        return [red, green, blue, alpha]
    }

    private func relativeLuminance(_ rgba: [CGFloat]) -> CGFloat {
        func linear(_ component: CGFloat) -> CGFloat {
            component <= 0.04045
                ? component / 12.92
                : pow((component + 0.055) / 1.055, 2.4)
        }
        return 0.2126 * linear(rgba[0]) + 0.7152 * linear(rgba[1]) + 0.0722 * linear(rgba[2])
    }

    private func contrastRatio(_ first: [CGFloat], _ second: [CGFloat]) -> CGFloat {
        let firstLuminance = relativeLuminance(first)
        let secondLuminance = relativeLuminance(second)
        return (max(firstLuminance, secondLuminance) + 0.05)
            / (min(firstLuminance, secondLuminance) + 0.05)
    }
}
