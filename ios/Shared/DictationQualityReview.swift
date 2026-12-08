import Foundation

/// One closed phrase in the containing app's append-only transcription. The
/// offset counts Characters, just like DictationDelivery. Neither string is
/// host-document context or proof of a successful keyboard insertion.
struct DictationQualityReview: Codable, Equatable {
    enum Outcome: String, Codable {
        case pending, confirmed, corrected, unreviewed
    }

    let sessionID: String
    let utteranceID: Int
    let startCharacter: Int
    let original: String
    let candidate: String?
    let confidence: Double?
    let outcome: Outcome
    let reason: String?

    static func pending(
        sessionID: String, utteranceID: Int, startCharacter: Int, original: String
    ) -> Self {
        Self(sessionID: sessionID, utteranceID: utteranceID, startCharacter: startCharacter,
             original: original, candidate: nil, confidence: nil, outcome: .pending, reason: nil)
    }

    static func reviewed(
        sessionID: String, utteranceID: Int, startCharacter: Int, original: String,
        candidate: String, confidence: Double?
    ) -> Self {
        guard !candidate.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return .unreviewed(sessionID: sessionID, utteranceID: utteranceID,
                               startCharacter: startCharacter, original: original,
                               reason: "The quality pass returned no words.")
        }
        return Self(sessionID: sessionID, utteranceID: utteranceID, startCharacter: startCharacter,
                    original: original, candidate: candidate,
                    confidence: confidence.flatMap { $0.isFinite && (0...1).contains($0) ? $0 : nil },
                    outcome: original == candidate ? .confirmed : .corrected, reason: nil)
    }

    static func unreviewed(
        sessionID: String, utteranceID: Int, startCharacter: Int, original: String, reason: String
    ) -> Self {
        Self(sessionID: sessionID, utteranceID: utteranceID, startCharacter: startCharacter,
             original: original, candidate: nil, confidence: nil, outcome: .unreviewed,
             reason: reason.utf8.count <= 512 ? reason : "The quality pass could not finish.")
    }

    fileprivate func interrupted(_ reason: String) -> Self {
        .unreviewed(sessionID: sessionID, utteranceID: utteranceID, startCharacter: startCharacter,
                    original: original, reason: reason)
    }

    fileprivate var textBytes: Int {
        original.utf8.count + (candidate?.utf8.count ?? 0) + (reason?.utf8.count ?? 0)
    }

    /// Keep byte-exact ownership even when Swift considers two different
    /// Unicode encodings equal under canonical equivalence.
    fileprivate func originalRange(in text: String, after cursor: String.Index,
                                   sourceOffset: Int) -> Range<String.Index>? {
        guard startCharacter >= sourceOffset,
              let lower = text.index(cursor, offsetBy: startCharacter - sourceOffset, limitedBy: text.endIndex),
              let upper = text.index(lower, offsetBy: original.count, limitedBy: text.endIndex),
              text[lower..<upper].utf8.elementsEqual(original.utf8) else { return nil }
        return lower..<upper
    }
}

struct DictationQualityHistory: Codable, Equatable {
    let sessionID: String
    fileprivate(set) var reviews: [DictationQualityReview] = []
    fileprivate(set) var omittedCount = 0
    fileprivate var latestUtteranceID = -1

    /// Build a separate copy from the immutable fast transcript. All offsets
    /// refer to the original, including when several missed phrases share
    /// an insertion point or a correction changes the grapheme count.
    func reviewedTranscript(for id: String, original: String) -> String? {
        let edits = reviews.filter { $0.outcome == .corrected }
        guard id == sessionID, !edits.isEmpty else { return nil }
        var output = ""
        var cursor = original.startIndex
        var offset = 0
        var separateNext = false
        func append(_ piece: Substring, separate: Bool) {
            guard let first = piece.first else { return }
            if separate, let last = output.last, !last.isWhitespace && !first.isWhitespace {
                output.append(" ")
            }
            output.append(contentsOf: piece)
        }
        for edit in edits {
            guard edit.sessionID == id, let candidate = edit.candidate, !candidate.isEmpty,
                  let range = edit.originalRange(in: original, after: cursor, sourceOffset: offset) else { return nil }
            if range.lowerBound > cursor {
                append(original[cursor..<range.lowerBound], separate: separateNext)
                separateNext = false
            }
            append(candidate[...], separate: separateNext || edit.original.isEmpty)
            separateNext = edit.original.isEmpty
            cursor = range.upperBound
            offset = edit.startCharacter + edit.original.count
        }
        append(original[cursor...], separate: separateNext)
        return output
    }

    fileprivate mutating func record(_ proposed: DictationQualityReview, allowNew: Bool) -> Bool {
        // Reserve phrases in capture order. Completions can arrive in any
        // order, but cannot recreate an evicted entry or revise a final one.
        let index = reviews.firstIndex { $0.utteranceID == proposed.utteranceID }
        if let index {
            let existing = reviews[index]
            guard existing.startCharacter == proposed.startCharacter,
                  existing.original.utf8.elementsEqual(proposed.original.utf8) else { return false }
            if existing == proposed { return true }
            guard existing.outcome == .pending, proposed.outcome != .pending else { return false }
        } else {
            guard allowNew, proposed.utteranceID > latestUtteranceID else { return false }
            latestUtteranceID = proposed.utteranceID
        }

        // Always leave enough room to mark a pending phrase interrupted. A
        // phrase too large for this ledger remains in the app's live snapshot.
        if proposed.original.utf8.count > DictationQualityStore.maxTextBytes - 512 {
            omittedCount += 1
            return false
        }
        let entry = proposed.textBytes <= DictationQualityStore.maxTextBytes ? proposed
            : proposed.interrupted("This phrase exceeds the local review storage limit.")
        if let index { reviews[index] = entry } else { reviews.append(entry) }
        var total = reviews.reduce(0) { $0 + $1.textBytes }
        while reviews.count > DictationQualityStore.maxReviews || total > DictationQualityStore.maxTextBytes {
            total -= reviews.removeFirst().textBytes
            omittedCount += 1
        }
        return reviews.contains { $0.utteranceID == proposed.utteranceID }
    }
}

/// The containing app is the sole writer. The keyboard reads the single App
/// Group value on demand. Keep the active transaction and the previous ID
/// advertised for recovery. Ignore results for older or cleared transactions.
enum DictationQualityStore {
    static let maxReviews = 32
    static let maxTextBytes = 32 * 1024
    private static let key = "dictation.quality.v1"
    private static let writerLock = NSLock()

    private struct Archive: Codable {
        var current: DictationQualityHistory
        var previous: DictationQualityHistory?

        func history(_ id: String) -> DictationQualityHistory? {
            if current.sessionID == id { return current }
            return previous?.sessionID == id ? previous : nil
        }
    }

    private static func load(_ defaults: UserDefaults) -> Archive? {
        defaults.synchronize()
        guard let data = defaults.data(forKey: key) else { return nil }
        return try? JSONDecoder().decode(Archive.self, from: data)
    }

    private static func save(_ archive: Archive, to defaults: UserDefaults) -> Bool {
        guard let data = try? JSONEncoder().encode(archive) else { return false }
        defaults.set(data, forKey: key)
        return defaults.synchronize()
    }

    static func read(
        sessionID: String, in defaults: UserDefaults? = UserDefaults(suiteName: DictationBridge.appGroup)
    ) -> DictationQualityHistory? {
        guard !sessionID.isEmpty, let defaults else { return nil }
        return load(defaults)?.history(sessionID)
    }

    static func begin(
        sessionID: String, previousSessionID: String?,
        in defaults: UserDefaults? = UserDefaults(suiteName: DictationBridge.appGroup)
    ) {
        guard !sessionID.isEmpty, let defaults else { return }
        writerLock.lock()
        defer { writerLock.unlock() }
        let old = load(defaults)
        guard old?.current.sessionID != sessionID else { return }
        let previous = previousSessionID.flatMap { old?.history($0) }
        _ = save(Archive(current: DictationQualityHistory(sessionID: sessionID), previous: previous),
                 to: defaults)
    }

    @discardableResult
    static func record(
        _ review: DictationQualityReview,
        in defaults: UserDefaults? = UserDefaults(suiteName: DictationBridge.appGroup)
    ) -> Bool {
        guard let defaults, !review.sessionID.isEmpty, review.startCharacter >= 0,
              review.utteranceID >= 0 else { return false }
        writerLock.lock()
        defer { writerLock.unlock() }
        guard var archive = load(defaults) else { return false }
        let retained: Bool
        if archive.current.sessionID == review.sessionID {
            retained = archive.current.record(review, allowNew: true)
        } else if archive.previous?.sessionID == review.sessionID {
            retained = archive.previous?.record(review, allowNew: false) ?? false
        } else { return false }
        let saved = save(archive, to: defaults)
        return retained && saved
    }

    static func interruptPending(
        reason: String, sessions: Set<String>? = nil,
        in defaults: UserDefaults? = UserDefaults(suiteName: DictationBridge.appGroup)
    ) {
        guard let defaults, sessions?.isEmpty != true else { return }
        writerLock.lock()
        defer { writerLock.unlock() }
        guard var archive = load(defaults) else { return }
        func interrupt(_ history: inout DictationQualityHistory) {
            guard sessions?.contains(history.sessionID) != false else { return }
            for entry in history.reviews where entry.outcome == .pending {
                _ = history.record(entry.interrupted(reason), allowNew: false)
            }
        }
        interrupt(&archive.current)
        if var previous = archive.previous {
            interrupt(&previous)
            archive.previous = previous
        }
        _ = save(archive, to: defaults)
    }

    static func clear(in defaults: UserDefaults? = UserDefaults(suiteName: DictationBridge.appGroup)) {
        guard let defaults else { return }
        writerLock.lock()
        defer { writerLock.unlock() }
        defaults.removeObject(forKey: key)
        defaults.synchronize()
    }
}

extension DictationQualityReview {
    /// The keyboard may replace only a deliberate selection in this delivered
    /// transcript. Truncated or unavailable context fails the ownership proof.
    /// Host text and surrounding context are read transiently, never stored.
    func ownsHostSelection(
        in snapshot: DictationSnapshot, receipt: DictationDelivery?, document: UUID,
        expected: String, selected: String?, before: String?, after: String?,
        history: [DictationQualityReview] = []
    ) -> Bool {
        guard outcome == .corrected, snapshot.sessionID == sessionID,
              snapshot.state == .idle || snapshot.state == .armed || snapshot.state == .failed,
              let receipt, receipt.attempt == nil, receipt.sessionID == sessionID, receipt.documentID == document,
              receipt.hasDelivered(snapshot),
              receipt.reviewAttempt == nil || receipt.reviewAttempt?.utteranceID == utteranceID,
              let selected, !expected.isEmpty, selected.utf8.elementsEqual(expected.utf8),
              startCharacter >= 0,
              let before, let after else { return false }
        // Locate every edited span in the immutable fast transcript, where
        // offsets stay valid even if a replacement changes grapheme boundaries.
        let ids = (receipt.correctedPhrases ?? []).subtracting([utteranceID])
        let edits = history.filter { ids.contains($0.utteranceID) }
        guard Set(edits.map(\.utteranceID)) == ids, edits.count == ids.count else { return false }
        var left = ""
        var right = ""
        var passedSelection = false
        var cursor = snapshot.text.startIndex
        var sourceOffset = 0
        for edit in (edits + [self]).sorted(by: { $0.startCharacter < $1.startCharacter }) {
            guard edit.sessionID == sessionID, edit.outcome == .corrected, let replacement = edit.candidate,
                  let range = edit.originalRange(in: snapshot.text, after: cursor, sourceOffset: sourceOffset)
            else { return false }
            let gap = snapshot.text[cursor..<range.lowerBound]
            if passedSelection { right.append(contentsOf: gap) } else { left.append(contentsOf: gap) }
            if edit.utteranceID == utteranceID {
                passedSelection = true
            } else if passedSelection {
                right += replacement
            } else {
                left += replacement
            }
            cursor = range.upperBound
            sourceOffset = edit.startCharacter + edit.original.count
        }
        right.append(contentsOf: snapshot.text[cursor...])
        let prefix = left.utf8
        let suffix = right.utf8
        return before.utf8.suffix(prefix.count).elementsEqual(prefix)
            && after.utf8.prefix(suffix.count).elementsEqual(suffix)
    }

    enum SelectionAction: Equatable {
        case apply, undo, confirmOriginal, confirmCorrection
    }

    func selectionAction(
        in snapshot: DictationSnapshot, history: [DictationQualityReview], receipt: DictationDelivery?,
        document: UUID, selected: String?, before: String?, after: String?
    ) -> SelectionAction? {
        guard let receipt, let candidate, !candidate.isEmpty, !original.isEmpty,
              let selected else { return nil }
        let pending = receipt.reviewAttempt?.utteranceID == utteranceID
        let applied = receipt.correctedPhrases?.contains(utteranceID) == true
        let isCandidate = selected.utf8.elementsEqual(candidate.utf8)
        guard pending || applied == isCandidate,
              ownsHostSelection(in: snapshot, receipt: receipt, document: document,
                                expected: isCandidate ? candidate : original, selected: selected,
                                before: before, after: after, history: history)
        else { return nil }
        if pending { return isCandidate ? .confirmCorrection : .confirmOriginal }
        return isCandidate ? .undo : .apply
    }
}
