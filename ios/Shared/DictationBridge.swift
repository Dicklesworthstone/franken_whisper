import Foundation

/// The tiny snapshot handoff between the containing app and its keyboard. The
/// app is the sole snapshot writer; the keyboard writes only the separate
/// command value below and never sees microphone samples or model files.
/// Apple requires the keyboard's Full Access switch for this shared container
/// even though no data is sent over a network. One encoded value makes each
/// cross-process snapshot atomic.
struct DictationSnapshot: Codable, Equatable {
    enum State: String, Codable {
        case idle
        /// The containing app has a time-bounded background microphone
        /// session alive. The keyboard can start locally without opening it.
        case armed
        case listening
        case finishing
        case failed
    }

    var sessionID: String
    var state: State
    var text: String
    var revision: Int
    var message: String?
    /// Normalized microphone energy and frequency bands. These are derived
    /// locally from the current capture window and exist only to animate the
    /// keyboard while it is actively listening.
    var level: Float?
    var spectrum: [Float]?
    var expiresAt: TimeInterval?
    var updatedAt: TimeInterval
    /// Only an identifier rides the metering lane. The keyboard reads the
    /// previous transaction's actual text on a deliberate recovery action.
    var previousSessionID: String? = nil
    /// An unresolved decode gap occurred in a closed phrase. Optional for older snapshots.
    var incompleteTranscript: Bool? = nil

    static let incompleteMessage = "Some speech could not be transcribed. Check the text and repeat any missing words."

    static let empty = DictationSnapshot(
        sessionID: "", state: .idle, text: "", revision: 0,
        message: nil, level: nil, spectrum: nil, expiresAt: nil, updatedAt: 0)

    func canEndSession(at time: TimeInterval) -> Bool {
        guard !sessionID.isEmpty, let expiresAt, time < expiresAt else { return false }
        return state == .armed || state == .listening || state == .finishing
    }
}

/// One superseded transaction retained by the containing app. It can be
/// copied manually, but it never enters the extension's delivery receipt.
struct PreviousDictation: Codable, Equatable {
    let sessionID: String
    let text: String

    let incompleteTranscript: Bool?

    /// A quality review can recover speech that the fast pass missed entirely.
    /// Retain its session ID without treating the empty fast text as deliverable.
    init?(
        sessionID: String, text: String, incompleteTranscript: Bool? = nil,
        retainEmpty: Bool = false
    ) {
        guard !sessionID.isEmpty, !text.isEmpty || retainEmpty else { return nil }
        self.sessionID = sessionID
        self.text = text
        self.incompleteTranscript = incompleteTranscript
    }
}

/// Extension-private delivery receipt. The containing app still owns the
/// transcript. Never persist host text, selections, or surrounding context.
struct DictationDelivery: Codable, Equatable {
    var sessionID: String
    var documentID: UUID
    private(set) var confirmedCharacters = 0
    /// Append-only delivery uses bytes: a newly committed combining scalar
    /// can extend a grapheme without increasing String.count.
    private(set) var confirmedUTF8Bytes: Int?
    /// First byte of the contiguous dictation at the last chosen insertion
    /// point. Earlier bytes may have been delivered to a different caret.
    private(set) var insertionStartByte: Int?
    private(set) var attempt: Attempt?
    /// Transaction metadata only. The original and candidate text belong
    /// to the containing app's immutable, bounded quality history.
    private(set) var correctedPhrases: Set<Int>?
    private(set) var reviewAttempt: ReviewAttempt?

    struct ReviewAttempt: Codable, Equatable {
        let id: UUID
        let utteranceID: Int
    }

    mutating func reserveReview(_ utteranceID: Int) -> UUID? {
        guard attempt == nil, reviewAttempt == nil else { return nil }
        let id = UUID()
        reviewAttempt = ReviewAttempt(id: id, utteranceID: utteranceID)
        return id
    }

    mutating func confirmReview(_ id: UUID, corrected: Bool) {
        guard let pending = reviewAttempt, pending.id == id else { return }
        var ids = correctedPhrases ?? []
        if corrected { ids.insert(pending.utteranceID) } else { ids.remove(pending.utteranceID) }
        correctedPhrases = ids.isEmpty ? nil : ids
        reviewAttempt = nil
    }

    struct Attempt: Codable, Equatable {
        let id: UUID
        let throughCharacters: Int
        let throughUTF8Bytes: Int?
    }

    private func confirmedByteCount(in snapshot: DictationSnapshot) -> Int? {
        guard snapshot.sessionID == sessionID, confirmedCharacters >= 0 else { return nil }
        if let confirmedUTF8Bytes {
            guard confirmedUTF8Bytes >= 0, confirmedUTF8Bytes <= snapshot.text.utf8.count
            else { return nil }
            return confirmedUTF8Bytes
        }
        // Receipts from segment-only delivery predate the byte cursor.
        guard confirmedCharacters <= snapshot.text.count else { return nil }
        return snapshot.text.prefix(confirmedCharacters).utf8.count
    }

    func hasUndeliveredText(in snapshot: DictationSnapshot) -> Bool {
        guard let offset = confirmedByteCount(in: snapshot) else { return false }
        return offset < snapshot.text.utf8.count
    }

    func hasDelivered(_ snapshot: DictationSnapshot) -> Bool {
        confirmedByteCount(in: snapshot) == snapshot.text.utf8.count
    }

    /// Reserve before calling insertText. A terminated extension can then
    /// offer recovery even if the host accepted the text just before exit.
    mutating func reserve(
        _ snapshot: DictationSnapshot, document: UUID, explicit: Bool, before: String? = nil
    ) -> String? {
        guard let offset = confirmedByteCount(in: snapshot), offset < snapshot.text.utf8.count,
              explicit || (document == documentID && attempt == nil),
              let suffix = String(bytes: snapshot.text.utf8.dropFirst(offset), encoding: .utf8)
        else { return nil }
        if explicit {
            insertionStartByte = offset
        } else if offset > 0 {
            // Moving the caret within a field preserves its document ID.
            // Compare all visible bytes shared with the text delivered here.
            // The receipt contains only offsets, never host document text.
            let start = insertionStartByte ?? 0
            guard start >= 0, start < offset, let before, !before.isEmpty else { return nil }
            let expected = snapshot.text.utf8.prefix(offset).dropFirst(start)
            let overlap = min(expected.count, before.utf8.count)
            guard before.utf8.suffix(overlap).elementsEqual(expected.suffix(overlap)) else { return nil }
        }
        documentID = document
        attempt = Attempt(id: UUID(), throughCharacters: snapshot.text.count,
                          throughUTF8Bytes: snapshot.text.utf8.count)
        return suffix
    }

    /// Only before insertText is invoked. An explicit retry may have superseded
    /// an ambiguous delivery, so put back its exact reservation.
    mutating func restoreUnsent(_ id: UUID, to prior: Self) {
        guard attempt?.id == id, prior.sessionID == sessionID else { return }
        self = prior
    }

    mutating func confirm(_ id: UUID) {
        guard let attempt, attempt.id == id else { return }
        confirmedCharacters = attempt.throughCharacters
        confirmedUTF8Bytes = attempt.throughUTF8Bytes
        self.attempt = nil
    }

    /// Proxies can return a truncated context, or none at all. Only accept
    /// a changed context with an observable matching suffix.
    static func insertionIsVisible(before: String?, after: String?, inserted: String) -> Bool {
        guard let after, !after.isEmpty, before != after, !inserted.isEmpty
        else { return false }
        // At the start of an empty field some hosts expose no prior context.
        guard let before, !before.isEmpty else { return after == inserted }
        // A host can shorten the visible context without editing the document.
        guard !before.hasSuffix(after) else { return false }
        let expected = before + inserted
        // The proxy may reveal a shorter or longer window around the cursor.
        // Every overlapping character must agree, including the old text when
        // it is visible. An unrelated cursor location may end in the same word.
        return expected.hasSuffix(after) || after.hasSuffix(expected)
    }
}

/// A tiny control lane in the opposite direction. Once the containing app has
/// visibly activated a time-bounded microphone session, the keyboard can start
/// and stop utterances without another app switch. Initial microphone
/// activation still happens in the containing app because iOS never grants a
/// custom keyboard microphone access.
struct DictationCommand: Codable, Equatable {
    enum Action: String, Codable {
        case start
        case stop
        case endSession = "end_session"
    }

    var id: String
    var action: Action
    var createdAt: TimeInterval
    /// Older extensions do not send a target. New commands belong to the
    /// transaction visible when the user tapped the keyboard.
    var targetSessionID: String?

    func applies(to sessionID: String) -> Bool {
        !sessionID.isEmpty && (targetSessionID == nil || targetSessionID == sessionID)
    }
}

/// A persisted "listening" value can outlive the process that owns the mic.
/// Automatic delivery belongs to a field that observed recent capture. The
/// same field can drain final decoder output after the mic stops.
struct DictationKeyboardDelivery {
    struct Access {
        let mayAttach: Bool
        let mayInsert: Bool
        let resumed: Bool
        let missingSignal: Bool
    }

    private var observed: (session: String, document: UUID)?
    private var wasReceiving = false

    mutating func observe(_ snapshot: DictationSnapshot, document: UUID, at now: TimeInterval) -> Access {
        let expired = snapshot.expiresAt.map { $0 <= now } ?? false
        // Capture publishes at roughly 4 Hz, including silent PCM. Give the
        // app's three-second input watchdog time to publish its final state.
        let age = now - snapshot.updatedAt
        let listening = snapshot.state == .listening && !snapshot.sessionID.isEmpty && !expired
        let receiving = listening && age >= 0 && age < 4
        let resumed = receiving && !wasReceiving
        wasReceiving = receiving
        if receiving {
            observed = (snapshot.sessionID, document)
        } else if observed?.session != snapshot.sessionID || observed?.document != document {
            observed = nil
        }
        let canDrain = observed != nil && !expired
            && (snapshot.state == .finishing || snapshot.state == .armed || snapshot.state == .idle)
        return Access(mayAttach: receiving, mayInsert: receiving || canDrain,
                      resumed: resumed, missingSignal: listening && !receiving)
    }
}

/// Tracks only a keyboard request and elapsed time. The containing app remains
/// authoritative for capture; a timeout simply offers a user-initiated link.
struct DictationCommandWait {
    enum Prompt: Equatable {
        case waiting(DictationCommand.Action)
        case openApp(startRequested: Bool)
    }

    private var pending: (action: DictationCommand.Action, session: String,
                          state: DictationSnapshot.State, sentAt: TimeInterval)?

    mutating func sent(_ action: DictationCommand.Action, for snapshot: DictationSnapshot, at uptime: TimeInterval) {
        pending = (action, snapshot.sessionID, snapshot.state, uptime)
    }

    mutating func prompt(for snapshot: DictationSnapshot, at uptime: TimeInterval) -> Prompt? {
        if pending?.session != snapshot.sessionID || pending?.state != snapshot.state {
            pending = nil
        }
        // The extension can appear after Finish. A host killed during that
        // last decode cannot publish another transition.
        if pending == nil, snapshot.state == .finishing, !snapshot.sessionID.isEmpty {
            sent(.stop, for: snapshot, at: uptime)
        }
        guard let pending else { return nil }
        if uptime - pending.sentAt >= 4 {
            return .openApp(startRequested: pending.action == .start)
        }
        return .waiting(pending.action)
    }
}

enum DictationBridge {
    static let appGroup = "group.com.frankenwhisper.dictation"
    private static let snapshotKey = "dictation.snapshot.v1"
    private static let commandKey = "dictation.command.v1"

    private static let previousKey = "dictation.previous.v1"

    /// Publish the text before advertising its ID. Readers verify that ID
    /// again on selection, so a stale menu cannot copy a newer transaction.
    static func writePrevious(
        _ previous: PreviousDictation?, in defaults: UserDefaults? = UserDefaults(suiteName: appGroup)
    ) {
        guard let defaults else { return }
        if let previous {
            guard let data = try? JSONEncoder().encode(previous) else { return }
            defaults.set(data, forKey: previousKey)
        } else {
            defaults.removeObject(forKey: previousKey)
        }
        defaults.synchronize()
    }

    static func readPrevious(
        sessionID: String, in defaults: UserDefaults? = UserDefaults(suiteName: appGroup)
    ) -> PreviousDictation? {
        guard let defaults else { return nil }
        defaults.synchronize()
        guard let data = defaults.data(forKey: previousKey),
              let previous = try? JSONDecoder().decode(PreviousDictation.self, from: data),
              previous.sessionID == sessionID else { return nil }
        return previous
    }

    private static let meterKey = "dictation.meter.v1"
    private static let meterReaderKey = "dictation.meter-reader-session.v1"

    /// Meter frames cannot carry text or change the insertion transaction.
    /// A late frame is ignored after a commit, stop or session rollover.
    private struct Meter: Codable {
        let sessionID: String
        let revision: Int
        let level: Float
        let spectrum: [Float]
        let updatedAt: TimeInterval
    }

    /// The extension retains the last decoded transcript while polling.
    /// Negotiation is per session so an older installed keyboard continues
    /// receiving complete v1 snapshots at its original meter cadence.
    struct SnapshotReader {
        private var baseData: Data?
        private var base = DictationSnapshot.empty

        mutating func read(
            in defaults: UserDefaults? = UserDefaults(suiteName: DictationBridge.appGroup)
        ) -> DictationSnapshot {
            guard let defaults else { return .empty }
            defaults.synchronize()
            let data = defaults.data(forKey: snapshotKey)
            if data != baseData {
                baseData = data
                base = data.flatMap { try? JSONDecoder().decode(DictationSnapshot.self, from: $0) } ?? .empty
            }
            guard base.state == .listening, !base.sessionID.isEmpty else { return base }
            if defaults.string(forKey: meterReaderKey) != base.sessionID {
                defaults.set(base.sessionID, forKey: meterReaderKey)
                defaults.synchronize()
            }
            guard let data = defaults.data(forKey: meterKey),
                  let frame = try? JSONDecoder().decode(Meter.self, from: data),
                  frame.sessionID == base.sessionID, frame.revision == base.revision,
                  frame.updatedAt >= base.updatedAt else { return base }
            var snapshot = base
            snapshot.level = frame.level
            snapshot.spectrum = frame.spectrum
            snapshot.updatedAt = frame.updatedAt
            return snapshot
        }
    }

    /// One-shot reads for delivery and recovery actions use the authoritative
    /// snapshot alone. No insertion decision depends on the current meter.
    static func read(in defaults: UserDefaults? = UserDefaults(suiteName: appGroup)) -> DictationSnapshot {
        guard let defaults else { return .empty }
        defaults.synchronize()
        guard let data = defaults.data(forKey: snapshotKey),
              let snapshot = try? JSONDecoder().decode(DictationSnapshot.self, from: data)
        else { return .empty }
        return snapshot
    }

    /// Called once by a new containing-app process, before any scene can start
    /// capture. Delivery receipts refer to the original session and byte
    /// offsets, so closing a dead microphone must not create a new revision.
    static func recoverAfterRelaunch(
        in defaults: UserDefaults? = UserDefaults(suiteName: appGroup),
        now: TimeInterval = Date().timeIntervalSince1970
    ) {
        var snapshot = read(in: defaults)
        DictationQualityStore.interruptPending(reason: "The app closed before review finished.", in: defaults)
        switch snapshot.state {
        case .listening, .finishing:
            snapshot.state = .failed
            snapshot.incompleteTranscript = true
            snapshot.message = "Dictation was interrupted when the app closed. Check the recovered text before continuing."
        case .armed:
            snapshot.state = .idle
            snapshot.message = nil
        case .idle, .failed:
            guard snapshot.expiresAt != nil else { return }
        }
        snapshot.expiresAt = nil
        snapshot.level = 0
        snapshot.spectrum = nil
        snapshot.updatedAt = now
        write(snapshot, in: defaults)
    }

    static func write(_ snapshot: DictationSnapshot, in defaults: UserDefaults? = UserDefaults(suiteName: appGroup)) {
        guard let defaults, let data = try? JSONEncoder().encode(snapshot) else { return }
        defaults.set(data, forKey: snapshotKey)
        defaults.synchronize()
    }

    static func writeMeter(
        sessionID: String, revision: Int, level: Float, spectrum: [Float], updatedAt: TimeInterval,
        in defaults: UserDefaults? = UserDefaults(suiteName: appGroup)
    ) -> Bool {
        guard let defaults, !sessionID.isEmpty,
              defaults.string(forKey: meterReaderKey) == sessionID else { return false }
        let frame = Meter(sessionID: sessionID, revision: revision, level: level,
                          spectrum: spectrum, updatedAt: updatedAt)
        guard let data = try? JSONEncoder().encode(frame) else { return false }
        defaults.set(data, forKey: meterKey)
        defaults.synchronize()
        return true
    }

    static func readCommand() -> DictationCommand? {
        guard let defaults = UserDefaults(suiteName: appGroup) else { return nil }
        // Match snapshot reads: synchronize before fetching so the containing
        // app observes the extension's newest command, not a value captured
        // before cross-process preferences were refreshed.
        defaults.synchronize()
        guard let data = defaults.data(forKey: commandKey) else { return nil }
        return try? JSONDecoder().decode(DictationCommand.self, from: data)
    }

    static func writeCommand(_ action: DictationCommand.Action, for sessionID: String) {
        guard !sessionID.isEmpty, let defaults = UserDefaults(suiteName: appGroup),
              let data = try? JSONEncoder().encode(
                  DictationCommand(
                      id: UUID().uuidString,
                      action: action,
                      createdAt: Date().timeIntervalSince1970,
                      targetSessionID: sessionID))
        else { return }
        defaults.set(data, forKey: commandKey)
        defaults.synchronize()
    }
}
