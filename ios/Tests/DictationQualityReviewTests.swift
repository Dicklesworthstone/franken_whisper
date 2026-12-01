import Foundation
import XCTest

final class DictationQualityReviewTests: XCTestCase {
    private func withDefaults(_ body: (UserDefaults) throws -> Void) throws {
        let suite = "frankenwhisper.quality.tests." + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        try body(defaults)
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
