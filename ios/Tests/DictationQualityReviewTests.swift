import Foundation
import XCTest

final class DictationQualityReviewTests: XCTestCase {
    private func withDefaults(_ body: (UserDefaults) throws -> Void) throws {
        let suite = "frankenwhisper.quality.tests." + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        try body(defaults)
    }

    func testInterruptingOneWindowsReviewLeavesTheOtherWindowsQualityPassPending() throws {
        try withDefaults { defaults in
            for id in ["first", "second"] {
                DictationQualityStore.begin(sessionID: id, previousSessionID: "first", in: defaults)
                XCTAssertTrue(DictationQualityStore.record(
                    .pending(sessionID: id, utteranceID: 1, startCharacter: 0, original: id), in: defaults))
            }
            DictationQualityStore.interruptPending(reason: "An unrelated batch began.", sessions: [], in: defaults)
            DictationQualityStore.interruptPending(reason: "Previous review stopped.", sessions: ["first"], in: defaults)
            XCTAssertEqual(DictationQualityStore.read(sessionID: "first", in: defaults)?.reviews.first?.outcome,
                           .unreviewed)
            XCTAssertEqual(DictationQualityStore.read(sessionID: "second", in: defaults)?.reviews.first?.outcome,
                           .pending)
            XCTAssertTrue(DictationQualityStore.record(
                .reviewed(sessionID: "second", utteranceID: 1, startCharacter: 0,
                          original: "second", candidate: "Second", confidence: 0.9), in: defaults))
        }
    }

    func testQualityOutcomesPreserveExactPhrasesAndNeverInventConfidence() {
        let phrase = " 👩🏽‍🚀 e\u{301} "
        let original = DictationQualityReview.pending(
            sessionID: "s", utteranceID: 1, startCharacter: 7, original: phrase)
        XCTAssertEqual(original.outcome, .pending)
        XCTAssertNil(original.candidate)
        for confidence in [Double.nan, .infinity, -0.01, 1.01] {
            let result = DictationQualityReview.reviewed(
                sessionID: "s", utteranceID: 1, startCharacter: 7, original: phrase,
                candidate: phrase, confidence: confidence)
            XCTAssertEqual(result.outcome, .confirmed)
            XCTAssertNil(result.confidence)
            XCTAssertEqual(Array(result.original.utf8), Array(phrase.utf8))
            XCTAssertEqual(result.candidate.map { Array($0.utf8) }, Array(phrase.utf8))
        }
        let corrected = DictationQualityReview.reviewed(
            sessionID: "s", utteranceID: 1, startCharacter: 7, original: phrase,
            candidate: " É ", confidence: 0.72)
        XCTAssertEqual(corrected.outcome, .corrected)
        XCTAssertEqual(corrected.candidate, " É ")
        XCTAssertEqual(corrected.confidence, 0.72)
        let empty = DictationQualityReview.reviewed(
            sessionID: "s", utteranceID: 1, startCharacter: 7, original: phrase,
            candidate: " \n", confidence: 0.99)
        XCTAssertEqual(empty.outcome, .unreviewed)
        XCTAssertNil(empty.candidate)
        XCTAssertNil(empty.confidence)
        XCTAssertNotNil(empty.reason)
    }

    func testOutOfOrderCompletionUpdatesOnlyTheReservedPhrase() throws {
        try withDefaults { defaults in
            DictationQualityStore.begin(sessionID: "s", previousSessionID: nil, in: defaults)
            for id in 1...2 {
                XCTAssertTrue(DictationQualityStore.record(
                    .pending(sessionID: "s", utteranceID: id, startCharacter: 7 * id, original: " set "),
                    in: defaults))
            }
            func finish(_ id: Int, original: String = " set ", start: Int? = nil, candidate: String) -> Bool {
                DictationQualityStore.record(
                    .reviewed(sessionID: "s", utteranceID: id, startCharacter: start ?? 7 * id,
                              original: original, candidate: candidate, confidence: nil), in: defaults)
            }
            XCTAssertTrue(finish(2, candidate: " sit "))
            XCTAssertFalse(finish(1, original: "set", candidate: " sit "))
            XCTAssertFalse(finish(1, start: 0, candidate: " sit "))
            XCTAssertTrue(finish(1, candidate: " set "))
            XCTAssertTrue(finish(2, candidate: " sit "))
            XCTAssertFalse(finish(2, candidate: "late rewrite"))
            let history = try XCTUnwrap(DictationQualityStore.read(sessionID: "s", in: defaults))
            XCTAssertEqual(history.reviews.map(\.utteranceID), [1, 2])
            XCTAssertEqual(history.reviews.map(\.outcome), [.confirmed, .corrected])
            XCTAssertEqual(history.omittedCount, 0)
        }
    }

    func testReviewedCopyPreservesUnreviewedTextAndOrdersMissedPhrases() throws {
        try withDefaults { defaults in
            let id = "reviewed"
            DictationQualityStore.begin(sessionID: id, previousSessionID: nil, in: defaults)
            let original = "👩🏽‍🚀 cafe\u{301} unchanged"
            let afterName = "👩🏽‍🚀 cafe\u{301}".count
            let edits = [
                (0, 0, "", "opening"), (1, 2, "cafe\u{301}", "coffee shop"),
                (2, afterName, "", "missed"), (3, afterName, "", "phrase"),
                (4, original.count, "", "ending")
            ]
            for (phrase, start, old, _) in edits {
                XCTAssertTrue(DictationQualityStore.record(
                    .pending(sessionID: id, utteranceID: phrase, startCharacter: start, original: old),
                    in: defaults))
            }
            for (phrase, start, old, new) in edits.reversed() {
                XCTAssertTrue(DictationQualityStore.record(
                    .reviewed(sessionID: id, utteranceID: phrase, startCharacter: start,
                              original: old, candidate: new, confidence: nil), in: defaults))
            }
            let history = try XCTUnwrap(DictationQualityStore.read(sessionID: id, in: defaults))
            XCTAssertEqual(history.reviewedTranscript(for: id, original: original),
                           "opening 👩🏽‍🚀 coffee shop missed phrase unchanged ending")
            XCTAssertNil(history.reviewedTranscript(for: "other", original: original))
            XCTAssertNil(history.reviewedTranscript(for: id, original: "👩🏽‍🚀 café unchanged"))
            XCTAssertNil(history.reviewedTranscript(for: id, original: "👩🏽‍🚀"))
        }
    }

    func testReviewedCopyHandlesEmptyFastPassAndRejectsOverlappingReplacements() throws {
        try withDefaults { defaults in
            let id = "missed"
            DictationQualityStore.begin(sessionID: id, previousSessionID: nil, in: defaults)
            for (phrase, start, old, new) in [(1, 0, "", "recovered"), (2, 0, "", "words")] {
                XCTAssertTrue(DictationQualityStore.record(
                    .reviewed(sessionID: id, utteranceID: phrase, startCharacter: start,
                              original: old, candidate: new, confidence: nil), in: defaults))
            }
            var history = try XCTUnwrap(DictationQualityStore.read(sessionID: id, in: defaults))
            XCTAssertEqual(history.reviewedTranscript(for: id, original: ""), "recovered words")
            for (phrase, start, old) in [(3, 0, "one two"), (4, 4, "two")] {
                XCTAssertTrue(DictationQualityStore.record(
                    .reviewed(sessionID: id, utteranceID: phrase, startCharacter: start,
                              original: old, candidate: "replacement", confidence: nil), in: defaults))
            }
            history = try XCTUnwrap(DictationQualityStore.read(sessionID: id, in: defaults))
            XCTAssertNil(history.reviewedTranscript(for: id, original: "one two"))
        }
    }

    func testPreviousSessionMayCompleteReservedPhrasesUntilClearedOrSuperseded() throws {
        XCTAssertNil(PreviousDictation(sessionID: "a", text: ""))
        XCTAssertEqual(PreviousDictation(sessionID: "a", text: "", retainEmpty: true)?.sessionID, "a")
        XCTAssertNil(PreviousDictation(sessionID: "", text: "", retainEmpty: true))
        try withDefaults { defaults in
            let first = DictationQualityReview.pending(
                sessionID: "first", utteranceID: 1, startCharacter: 0, original: "sea")
            let final = DictationQualityReview.reviewed(
                sessionID: "first", utteranceID: 1, startCharacter: 0, original: "sea",
                candidate: "see", confidence: nil)
            DictationQualityStore.begin(sessionID: "first", previousSessionID: nil, in: defaults)
            XCTAssertTrue(DictationQualityStore.record(first, in: defaults))
            DictationQualityStore.begin(sessionID: "second", previousSessionID: "first", in: defaults)
            XCTAssertTrue(DictationQualityStore.record(final, in: defaults))
            XCTAssertFalse(DictationQualityStore.record(
                .pending(sessionID: "first", utteranceID: 2, startCharacter: 3, original: " extra"),
                in: defaults))
            XCTAssertEqual(DictationQualityStore.read(sessionID: "first", in: defaults)?.reviews, [final])
            XCTAssertEqual(DictationQualityStore.read(sessionID: "second", in: defaults)?.reviews, [])
            DictationQualityStore.begin(sessionID: "third", previousSessionID: "second", in: defaults)
            XCTAssertFalse(DictationQualityStore.record(final, in: defaults))
            XCTAssertNil(DictationQualityStore.read(sessionID: "first", in: defaults))
            DictationQualityStore.clear(in: defaults)
            XCTAssertNil(DictationQualityStore.read(sessionID: "third", in: defaults))
            XCTAssertFalse(DictationQualityStore.record(first, in: defaults))
        }
    }

    func testInterruptedReviewsAreRecoverableButCannotOverwriteSettledResults() throws {
        try withDefaults { defaults in
            DictationQualityStore.begin(sessionID: "old", previousSessionID: nil, in: defaults)
            XCTAssertTrue(DictationQualityStore.record(
                .pending(sessionID: "old", utteranceID: 1, startCharacter: 0, original: " before "),
                in: defaults))
            DictationQualityStore.begin(sessionID: "new", previousSessionID: "old", in: defaults)
            XCTAssertTrue(DictationQualityStore.record(
                .pending(sessionID: "new", utteranceID: 2, startCharacter: 0, original: "after"),
                in: defaults))
            DictationQualityStore.interruptPending(reason: "The app restarted.", in: defaults)
            for (id, text) in [("old", " before "), ("new", "after")] {
                let review = try XCTUnwrap(DictationQualityStore.read(sessionID: id, in: defaults)?.reviews.first)
                XCTAssertEqual(review.original, text)
                XCTAssertEqual(review.outcome, .unreviewed)
                XCTAssertEqual(review.reason, "The app restarted.")
                XCTAssertNil(review.candidate)
                XCTAssertNil(review.confidence)
            }
            XCTAssertFalse(DictationQualityStore.record(
                .reviewed(sessionID: "old", utteranceID: 1, startCharacter: 0, original: " before ",
                          candidate: "too late", confidence: nil), in: defaults))
        }
    }

    func testRetentionBoundsRowsAndBytesWithoutOfferingTruncatedReplacements() throws {
        try withDefaults { defaults in
            DictationQualityStore.begin(sessionID: "s", previousSessionID: nil, in: defaults)
            let count = DictationQualityStore.maxReviews + 2
            for id in 0..<count {
                XCTAssertTrue(DictationQualityStore.record(
                    .pending(sessionID: "s", utteranceID: id, startCharacter: id, original: "x"), in: defaults))
            }
            XCTAssertFalse(DictationQualityStore.record(
                .reviewed(sessionID: "s", utteranceID: 0, startCharacter: 0, original: "x",
                          candidate: "evicted", confidence: nil), in: defaults))
            let large = String(repeating: "🌒", count: DictationQualityStore.maxTextBytes / 4 + 1)
            XCTAssertFalse(DictationQualityStore.record(
                .pending(sessionID: "s", utteranceID: count, startCharacter: count, original: large),
                in: defaults))
            XCTAssertTrue(DictationQualityStore.record(
                .reviewed(sessionID: "s", utteranceID: count - 1, startCharacter: count - 1,
                          original: "x", candidate: large, confidence: 0.9), in: defaults))
            let history = try XCTUnwrap(DictationQualityStore.read(sessionID: "s", in: defaults))
            XCTAssertEqual(history.omittedCount, 3)
            XCTAssertEqual(history.reviews.count, DictationQualityStore.maxReviews)
            XCTAssertEqual(history.reviews.last?.outcome, .unreviewed)
            XCTAssertEqual(history.reviews.last?.original, "x")
            XCTAssertNil(history.reviews.last?.candidate)
        }
    }
}

final class DictationPhraseSelectionTests: XCTestCase {
    func testMultipleCorrectionsSurviveRelaunchAndCanBeUndoneInAnyOrder() throws {
        let document = UUID()
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "session"
        snapshot.state = .armed
        snapshot.text = "one two three"
        let history = [
            DictationQualityReview.reviewed(sessionID: "session", utteranceID: 1, startCharacter: 0,
                                           original: "one", candidate: "first 👩🏽‍🚀", confidence: nil),
            .reviewed(sessionID: "session", utteranceID: 2, startCharacter: 4,
                      original: "two", candidate: "2", confidence: nil),
            .reviewed(sessionID: "session", utteranceID: 3, startCharacter: 8,
                      original: "three", candidate: "third", confidence: nil)
        ]
        var receipt = DictationDelivery(sessionID: "session", documentID: document)
        _ = receipt.reserve(snapshot, document: document, explicit: false)
        receipt.confirm(try XCTUnwrap(receipt.attempt?.id))
        func action(_ i: Int, _ selection: String, _ before: String, _ after: String,
                    using reviews: [DictationQualityReview]? = nil) -> DictationQualityReview.SelectionAction? {
            history[i].selectionAction(in: snapshot, history: reviews ?? history, receipt: receipt,
                                       document: document, selected: selection, before: before, after: after)
        }
        XCTAssertEqual(action(0, "one", "", " two three"), .apply)
        let first = try XCTUnwrap(receipt.reserveReview(1))
        // Termination may have happened on either side of the proxy write.
        receipt = try JSONDecoder().decode(DictationDelivery.self, from: JSONEncoder().encode(receipt))
        XCTAssertNil(receipt.reserveReview(2))
        XCTAssertEqual(action(0, "one", "", " two three"), .confirmOriginal)
        XCTAssertEqual(action(0, "first 👩🏽‍🚀", "", " two three"), .confirmCorrection)
        XCTAssertNil(action(1, "two", "first 👩🏽‍🚀 ", " three"))
        receipt.confirmReview(first, corrected: true)

        XCTAssertEqual(action(2, "three", "first 👩🏽‍🚀 two ", ""), .apply)
        let third = try XCTUnwrap(receipt.reserveReview(3))
        receipt.confirmReview(first, corrected: false)
        XCTAssertEqual(receipt.reviewAttempt?.id, third)
        receipt.confirmReview(third, corrected: true)
        XCTAssertNil(action(1, "two", "external change ", " third"))
        XCTAssertNil(action(1, "two", "first 👩🏽‍🚀 ", " third", using: [history[1], history[2]]))
        XCTAssertEqual(action(1, "two", "first 👩🏽‍🚀 ", " third"), .apply)
        let second = try XCTUnwrap(receipt.reserveReview(2))
        receipt.confirmReview(second, corrected: true)
        receipt = try JSONDecoder().decode(DictationDelivery.self, from: JSONEncoder().encode(receipt))
        XCTAssertEqual(action(0, "first 👩🏽‍🚀", "", " 2 third"), .undo)
        XCTAssertEqual(action(1, "2", "first 👩🏽‍🚀 ", " third"), .undo)
        let undo = try XCTUnwrap(receipt.reserveReview(2))
        receipt.confirmReview(undo, corrected: false)
        XCTAssertEqual(action(0, "first 👩🏽‍🚀", "", " two third"), .undo)
        XCTAssertNil(action(1, "2", "first 👩🏽‍🚀 ", " third"))
    }

    func testReplacementAndUndoRequireConfirmedDeliveryAndExactVisibleCharacters() throws {
        let document = UUID()
        let prefix = "🎙️ "
        let source = "café"
        var snapshot = DictationSnapshot.empty
        snapshot.sessionID = "session"
        snapshot.text = prefix + source + " now"
        snapshot.state = .armed
        let review = DictationQualityReview.reviewed(
            sessionID: snapshot.sessionID, utteranceID: 1, startCharacter: prefix.count,
            original: source, candidate: "coffee", confidence: nil)
        var receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: document)
        func matches(
            _ selected: String?, expected: String = "café", before: String? = "🎙️ ",
            after: String? = " now", current: UUID? = nil
        ) -> Bool {
            review.ownsHostSelection(in: snapshot, receipt: receipt, document: current ?? document,
                                     expected: expected, selected: selected, before: before, after: after)
        }
        _ = receipt.reserve(snapshot, document: document, explicit: false)
        XCTAssertFalse(matches(source))
        let attempt = try XCTUnwrap(receipt.attempt)
        receipt.confirm(attempt.id)
        XCTAssertTrue(matches(source, before: "Earlier 🎙️ ", after: " now."))
        XCTAssertTrue(matches("coffee", expected: "coffee"))
        XCTAssertFalse(matches(nil))
        XCTAssertFalse(matches("cafe\u{301}"))
        XCTAssertFalse(matches(source, before: nil))
        XCTAssertFalse(matches(source, after: " no"))
        XCTAssertFalse(matches(source, current: UUID()))
        snapshot.state = .listening
        XCTAssertFalse(matches(source))
        snapshot.state = .idle
        snapshot.sessionID = "new"
        XCTAssertFalse(matches(source))
    }
}
