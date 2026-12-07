import Foundation

#if !targetEnvironment(macCatalyst)
import ActivityKit
#endif

struct FrankenWhisperRunContentState: Codable, Hashable {
    enum Status: String, Codable, Hashable {
        case preparing
        case activating
        case listening
        case armed
        case decoding
        case speakers
        case fusing
        case complete
        case cancelled
        case failed
    }

    var stage: String
    var detail: String
    var windowsDone: Int
    var windowsTotal: Int
    var emittedSegments: Int
    var elapsedSeconds: Int
    var status: Status
}

#if !targetEnvironment(macCatalyst)
struct FrankenWhisperRunActivityAttributes: ActivityAttributes {
    typealias ContentState = FrankenWhisperRunContentState
    var runID: UUID
    var startedAt: Date
}
#else
struct FrankenWhisperRunActivityAttributes {
    typealias ContentState = FrankenWhisperRunContentState
    var runID: UUID
    var startedAt: Date
}
#endif

struct FrankenWhisperWidgetSnapshot: Codable, Hashable {
    enum Readiness: String, Codable {
        case modelRequired
        case waking
        case ready
        case working
        case complete
        case needsAttention
    }

    var readiness: Readiness
    var headline: String
    var detail: String
    var updatedAt: Date

    static let placeholder = FrankenWhisperWidgetSnapshot(
        readiness: .ready,
        headline: "Open the Observatory",
        detail: "Transcribe privately on this device",
        updatedAt: .now
    )
}

enum FrankenWhisperSharedStore {
    static let suiteName = "group.com.frankenwhisper.dictation"
    private static let widgetKey = "widget.snapshot.v1"
    private static let stagedMediaKey = "share.staged-media.v1"
    private static let requestedActionKey = "intent.requested-action.v1"

    private static func incomingDirectory(in container: URL) -> URL {
        container.appendingPathComponent("Incoming", isDirectory: true)
    }

    /// Staged names are generated as `<UUID>.<extension>`. Revalidate that
    /// grammar before turning cross-process preference data back into a path:
    /// a merely path-component-safe value such as `.` resolves to the Incoming
    /// directory itself.
    static func isValidStagedMediaName(_ name: String) -> Bool {
        SharedMediaInbox.isValidName(name)
    }

    private static func stagedMediaURL(named name: String, in container: URL) -> URL? {
        guard isValidStagedMediaName(name) else { return nil }
        return incomingDirectory(in: container).appendingPathComponent(name)
    }

    enum RequestedAction: String {
        case transcribe
        case live
    }

    static func loadWidgetSnapshot() -> FrankenWhisperWidgetSnapshot {
        guard let defaults = UserDefaults(suiteName: suiteName) else { return .placeholder }
        defaults.synchronize()
        guard let data = defaults.data(forKey: widgetKey),
              let snapshot = try? JSONDecoder().decode(FrankenWhisperWidgetSnapshot.self, from: data)
        else { return .placeholder }
        return snapshot
    }

    static func save(_ snapshot: FrankenWhisperWidgetSnapshot) {
        guard let defaults = UserDefaults(suiteName: suiteName),
              let data = try? JSONEncoder().encode(snapshot)
        else { return }
        defaults.set(data, forKey: widgetKey)
        defaults.synchronize()
    }

    static func mediaInbox() throws -> SharedMediaInbox {
        guard let container = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: suiteName)
        else { throw CocoaError(.fileNoSuchFile) }
        return SharedMediaInbox(container: container)
    }

    static func publishSharedMedia(_ draft: SharedMediaInbox.Draft) throws {
        if let defaults = UserDefaults(suiteName: suiteName),
           let container = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: suiteName) {
            defaults.synchronize()
            if let name = defaults.string(forKey: stagedMediaKey),
               let url = stagedMediaURL(named: name, in: container), SharedMediaInbox.isRegularFile(url) {
                throw SharedMediaInbox.DeliveryError.occupied
            }
        }
        try mediaInbox().publish(draft)
    }

    @MainActor private static var importInbox: SharedMediaInbox?

    @MainActor static func consumeStagedMediaURL() -> URL? {
        if importInbox == nil { importInbox = try? mediaInbox() }
        if let file = importInbox?.claim() { return file }
        // Consume an already-sent handoff from the previous app version.
        guard let defaults = UserDefaults(suiteName: suiteName) else { return nil }
        defaults.synchronize()
        guard let name = defaults.string(forKey: stagedMediaKey) else { return nil }
        guard let container = FileManager.default.containerURL(
                  forSecurityApplicationGroupIdentifier: suiteName),
              let stagedURL = stagedMediaURL(named: name, in: container)
        else {
            defaults.removeObject(forKey: stagedMediaKey)
            defaults.synchronize()
            return nil
        }
        defaults.removeObject(forKey: stagedMediaKey)
        defaults.synchronize()
        guard SharedMediaInbox.isRegularFile(stagedURL) else { return nil }
        return stagedURL
    }

    static func request(_ action: RequestedAction) {
        guard let defaults = UserDefaults(suiteName: suiteName) else { return }
        defaults.set(action.rawValue, forKey: requestedActionKey)
        defaults.synchronize()
    }

    static func consumeRequestedAction() -> RequestedAction? {
        guard let defaults = UserDefaults(suiteName: suiteName) else { return nil }
        defaults.synchronize()
        guard let rawValue = defaults.string(forKey: requestedActionKey)
        else { return nil }
        defaults.removeObject(forKey: requestedActionKey)
        defaults.synchronize()
        return RequestedAction(rawValue: rawValue)
    }
}
