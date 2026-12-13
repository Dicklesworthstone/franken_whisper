import Foundation
import Observation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

struct TranscriptHistoryEntry: Codable, Equatable, Identifiable {
    let id: UUID
    let createdAt: Date
    let sourceName: String
    let language: String
    let characterCount: Int
    let audioSeconds: Double
    let processingSeconds: Double
    let translatedToEnglish: Bool
    let byteCount: Int
    let fileName: String

    private enum CodingKeys: String, CodingKey {
        case id, createdAtMilliseconds, sourceName, language, characterCount
        case audioSeconds, processingSeconds, translatedToEnglish, byteCount, fileName
    }

    init(id: UUID, createdAt: Date, sourceName: String, language: String,
         characterCount: Int, audioSeconds: Double, processingSeconds: Double,
         translatedToEnglish: Bool, byteCount: Int, fileName: String) {
        self.id = id
        self.createdAt = createdAt
        self.sourceName = sourceName
        self.language = language
        self.characterCount = characterCount
        self.audioSeconds = audioSeconds
        self.processingSeconds = processingSeconds
        self.translatedToEnglish = translatedToEnglish
        self.byteCount = byteCount
        self.fileName = fileName
    }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        id = try values.decode(UUID.self, forKey: .id)
        let milliseconds = try values.decode(Int64.self, forKey: .createdAtMilliseconds)
        createdAt = Date(timeIntervalSince1970: Double(milliseconds) / 1_000)
        sourceName = try values.decode(String.self, forKey: .sourceName)
        language = try values.decode(String.self, forKey: .language)
        characterCount = try values.decode(Int.self, forKey: .characterCount)
        audioSeconds = try values.decode(Double.self, forKey: .audioSeconds)
        processingSeconds = try values.decode(Double.self, forKey: .processingSeconds)
        translatedToEnglish = try values.decode(Bool.self, forKey: .translatedToEnglish)
        byteCount = try values.decode(Int.self, forKey: .byteCount)
        fileName = try values.decode(String.self, forKey: .fileName)
    }

    func encode(to encoder: Encoder) throws {
        var values = encoder.container(keyedBy: CodingKeys.self)
        try values.encode(id, forKey: .id)
        try values.encode(Self.milliseconds(createdAt), forKey: .createdAtMilliseconds)
        try values.encode(sourceName, forKey: .sourceName)
        try values.encode(language, forKey: .language)
        try values.encode(characterCount, forKey: .characterCount)
        try values.encode(audioSeconds, forKey: .audioSeconds)
        try values.encode(processingSeconds, forKey: .processingSeconds)
        try values.encode(translatedToEnglish, forKey: .translatedToEnglish)
        try values.encode(byteCount, forKey: .byteCount)
        try values.encode(fileName, forKey: .fileName)
    }

    static func normalized(_ date: Date) -> Date? {
        let scaled = date.timeIntervalSince1970 * 1_000
        guard scaled.isFinite, let value = Int64(exactly: scaled.rounded()) else { return nil }
        return Date(timeIntervalSince1970: Double(value) / 1_000)
    }

    private static func milliseconds(_ date: Date) throws -> Int64 {
        let scaled = date.timeIntervalSince1970 * 1_000
        guard scaled.isFinite, let value = Int64(exactly: scaled.rounded()) else {
            throw TranscriptHistoryError.invalidResult
        }
        return value
    }
}

struct TranscriptHistoryResult {
    let markdown: String
    let sourceName: String
    let language: String
    let audioSeconds: Double
    let processingSeconds: Double
    let translatedToEnglish: Bool
}

@Observable
final class TranscriptHistoryStore {
    /// Every app window edits the same manifest and observes the same privacy
    /// preference. Multiple independent snapshots could overwrite each other.
    @MainActor static let shared = TranscriptHistoryStore()
    static let maximumEntries = 20
    static let maximumAge: TimeInterval = 14 * 24 * 60 * 60
    static let maximumStoredBytes = 8 * 1_024 * 1_024

    private static let automaticSavingKey = "fw.history.save-automatically"
    private let preferences: UserDefaults
    var automaticallySavesTranscripts: Bool {
        didSet {
            preferences.set(automaticallySavesTranscripts, forKey: Self.automaticSavingKey)
            if !automaticallySavesTranscripts {
                let partials = activeBatches.values.compactMap(\.entry)
                activeBatches.removeAll()
                for partial in partials { delete(partial) }
            }
        }
    }

    /// A run publishes one ordinary history entry. Relaunch needs no journal
    /// replay, and deleting or redacting the entry revokes future replacements.
    private struct Batch {
        var entry: TranscriptHistoryEntry?
        var lastAttempt: Date?
    }
    @ObservationIgnored private var activeBatches: [UUID: Batch] = [:]

    private static let manifestSchema = "frankenwhisper.transcript-history.v1"
    private static let manifestName = "history.json"
    private(set) var entries: [TranscriptHistoryEntry] = []
    private(set) var storageBytes = 0
    private let directory: URL
    private let fileManager: FileManager
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()
    private var pendingRemoval: [RetiredFile] = []

    init(directory requestedDirectory: URL? = nil, now: Date = .now,
         fileManager: FileManager = .default, preferences: UserDefaults = .standard) {
        self.preferences = preferences
        automaticallySavesTranscripts = preferences.object(forKey: Self.automaticSavingKey) as? Bool ?? true
        self.fileManager = fileManager
        directory = requestedDirectory ?? Self.defaultDirectory(fileManager: fileManager)
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        prepareDirectory()
        reload(now: now)
    }

    func recordAutomatically(_ result: @autoclosure () -> TranscriptHistoryResult) throws {
        guard automaticallySavesTranscripts else { return }
        try record(result())
    }

    func beginBatch() -> UUID? {
        guard automaticallySavesTranscripts else { return nil }
        let token = UUID()
        activeBatches[token] = Batch()
        return token
    }

    func endBatch(_ token: UUID?) {
        if let token { activeBatches.removeValue(forKey: token) }
    }

    /// Save the first nonempty window immediately. Rate-limit subsequent
    /// Markdown renders and always let the finished result replace the partial.
    func publishBatch(_ token: UUID?, finished: Bool, now: Date = .now,
                      result: () -> TranscriptHistoryResult?) throws {
        guard let token, let batch = activeBatches[token] else { return }
        defer { if finished { endBatch(token) } }
        if !finished, let last = batch.lastAttempt, now.timeIntervalSince(last) >= 0,
           now.timeIntervalSince(last) < 15 { return }
        let index = batch.entry.flatMap { entries.firstIndex(of: $0) }
        if batch.entry != nil && index == nil {
            endBatch(token)
            return
        }
        guard let result = result() else {
            if finished, let entry = batch.entry { delete(entry) }
            return
        }
        activeBatches[token]?.lastAttempt = now
        activeBatches[token]?.entry = try save(result, createdAt: now, replacing: index)
    }

    @discardableResult
    func record(_ result: TranscriptHistoryResult,
                createdAt: Date = .now) throws -> TranscriptHistoryEntry {
        try save(result, createdAt: createdAt, replacing: nil)
    }

    /// Rewrite only the chosen library copy. The replacement keeps the run's
    /// date and facts, and gets a new private file so publication is atomic.
    func redact(_ phrase: String, in entry: TranscriptHistoryEntry) throws {
        guard !phrase.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw TranscriptHistoryError.noMatch
        }
        guard let index = entries.firstIndex(of: entry), let original = text(for: entry) else {
            throw TranscriptHistoryError.unavailable
        }
        let markdown = original.replacingOccurrences(of: phrase, with: "[redacted]", options: .literal)
        let source = entry.sourceName.replacingOccurrences(of: phrase, with: "[redacted]", options: .literal)
        guard markdown != original || source != entry.sourceName else { throw TranscriptHistoryError.noMatch }
        let replacement = TranscriptHistoryResult(
            markdown: markdown, sourceName: source, language: entry.language,
            audioSeconds: entry.audioSeconds, processingSeconds: entry.processingSeconds,
            translatedToEnglish: entry.translatedToEnglish
        )
        _ = try save(replacement, createdAt: entry.createdAt, replacing: index, redacting: true)
        if pendingRemoval.contains(where: { $0.id == entry.id }) {
            throw TranscriptHistoryError.cleanupPending
        }
    }

    private func save(_ result: TranscriptHistoryResult, createdAt: Date,
                      replacing index: Int?, redacting: Bool = false) throws -> TranscriptHistoryEntry {
        let data = Data(result.markdown.utf8)
        if redacting, let index, data.count > Self.maximumStoredBytes - (storageBytes - entries[index].byteCount) {
            throw TranscriptHistoryError.redactionTooLarge
        }
        guard let stableCreatedAt = TranscriptHistoryEntry.normalized(createdAt),
              !result.markdown.isEmpty, data.count <= Self.maximumStoredBytes,
              result.audioSeconds.isFinite, result.audioSeconds >= 0,
              result.processingSeconds.isFinite, result.processingSeconds >= 0 else {
            throw TranscriptHistoryError.invalidResult
        }

        let id = UUID()
        let fileName = "\(id.uuidString.lowercased()).md"
        let url = directory.appendingPathComponent(fileName, isDirectory: false)
        // A phone can terminate the app between these two atomic file writes.
        // Record ownership first so reload can discard an unpublished private
        // document while preserving the last successfully published window.
        let candidate = RetiredFile(id: id, fileName: fileName)
        try writeManifest(with: pendingRemoval + [candidate])
        pendingRemoval.append(candidate)
        try data.write(to: url, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
        excludeFromBackup(url)
        let entry = TranscriptHistoryEntry(
            id: id, createdAt: stableCreatedAt,
            sourceName: Self.boundedLabel(result.sourceName, fallback: "Recording"),
            language: Self.boundedLabel(result.language, fallback: "Unknown language"),
            characterCount: result.markdown.count, audioSeconds: result.audioSeconds,
            processingSeconds: result.processingSeconds,
            translatedToEnglish: result.translatedToEnglish,
            byteCount: data.count, fileName: fileName
        )
        let previousEntries = entries
        let removed: [TranscriptHistoryEntry]
        if let index {
            let old = entries[index]
            entries[index] = entry
            if redacting {
                removed = [old]
                recalculateStorage()
            } else {
                removed = [old] + prune(now: stableCreatedAt)
            }
        } else {
            entries.insert(entry, at: 0)
            removed = prune(now: stableCreatedAt)
        }
        do {
            try persistManifest(retiring: removed)
        } catch {
            entries = previousEntries
            pendingRemoval = remainingFiles(pendingRemoval, protecting: Set(entries.map(\.id)))
            recalculateStorage()
            throw error
        }
        return entry
    }

    func fileURL(for entry: TranscriptHistoryEntry) -> URL? {
        guard entries.contains(where: { $0.id == entry.id && $0.fileName == entry.fileName }),
              Self.isOwnedFileName(entry.fileName, id: entry.id) else { return nil }
        let url = directory.appendingPathComponent(entry.fileName, isDirectory: false)
        guard fileManager.fileExists(atPath: url.path) else { return nil }
        return url
    }

    func text(for entry: TranscriptHistoryEntry) -> String? {
        guard let url = fileURL(for: entry), let data = try? Data(contentsOf: url),
              data.count == entry.byteCount, data.count <= Self.maximumStoredBytes else { return nil }
        return String(data: data, encoding: .utf8)
    }

    func delete(_ entry: TranscriptHistoryEntry) {
        guard let index = entries.firstIndex(where: { $0.id == entry.id }) else { return }
        let removed = entries.remove(at: index)
        recalculateStorage()
        do {
            try persistManifest(retiring: [removed])
        } catch {
            entries.insert(removed, at: index)
            recalculateStorage()
        }
    }

    func deleteAll() {
        activeBatches.removeAll()
        let removed = entries
        entries.removeAll(keepingCapacity: false)
        recalculateStorage()
        do {
            try persistManifest(retiring: removed)
        } catch {
            entries = removed
            recalculateStorage()
        }
    }

    private func prepareDirectory() {
        try? fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
        excludeFromBackup(directory)
    }

    private func excludeFromBackup(_ url: URL) {
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        var mutableURL = url
        try? mutableURL.setResourceValues(values)
    }

    private func reload(now: Date) {
        let manifestURL = directory.appendingPathComponent(Self.manifestName)
        guard let data = try? Data(contentsOf: manifestURL), data.count <= 512_000,
              let manifest = try? decoder.decode(Manifest.self, from: data),
              manifest.schema == Self.manifestSchema else {
            entries = []
            storageBytes = 0
            return
        }
        pendingRemoval = remainingFiles(manifest.pendingRemoval ?? [],
                                        protecting: Set(manifest.entries.map(\.id)))
        var seenIDs = Set<UUID>()
        entries = manifest.entries.filter { entry in
            guard seenIDs.insert(entry.id).inserted, Self.isValidMetadata(entry),
                  Self.isOwnedFileName(entry.fileName, id: entry.id) else { return false }
            let url = directory.appendingPathComponent(entry.fileName, isDirectory: false)
            guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  values.isRegularFile == true, values.fileSize == entry.byteCount else { return false }
            return true
        }
        let removed = prune(now: now)
        do {
            try persistManifest(retiring: removed)
        } catch {
            // The previous manifest and every referenced document remain intact.
        }
    }

    @discardableResult
    private func prune(now: Date) -> [TranscriptHistoryEntry] {
        entries.sort {
            if $0.createdAt == $1.createdAt { return $0.id.uuidString < $1.id.uuidString }
            return $0.createdAt > $1.createdAt
        }
        var kept: [TranscriptHistoryEntry] = []
        var removed: [TranscriptHistoryEntry] = []
        var bytes = 0
        for entry in entries {
            let fits = kept.count < Self.maximumEntries
                && now.timeIntervalSince(entry.createdAt) <= Self.maximumAge
                && entry.createdAt.timeIntervalSince(now) <= 60
                && bytes <= Self.maximumStoredBytes - entry.byteCount
            if fits {
                kept.append(entry)
                bytes += entry.byteCount
            } else {
                removed.append(entry)
            }
        }
        entries = kept
        storageBytes = bytes
        return removed
    }

    private func recalculateStorage() {
        storageBytes = entries.reduce(0) { $0 + $1.byteCount }
    }

    private func persistManifest(retiring removed: [TranscriptHistoryEntry]) throws {
        let activeIDs = Set(entries.map(\.id))
        let retired = pendingRemoval.filter { !activeIDs.contains($0.id) }
            + removed.map { RetiredFile(id: $0.id, fileName: $0.fileName) }
        try writeManifest(with: retired)

        // Publish removals first. After interruption, reload only retries the
        // explicitly retired files, protecting every entry in the manifest.
        pendingRemoval = remainingFiles(retired, protecting: activeIDs)
    }

    private func writeManifest(with retired: [RetiredFile]) throws {
        let manifest = Manifest(schema: Self.manifestSchema, entries: entries,
                                pendingRemoval: retired.isEmpty ? nil : retired)
        let data = try encoder.encode(manifest)
        try data.write(to: directory.appendingPathComponent(Self.manifestName),
                       options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
    }

    var hasPendingRemoval: Bool { !pendingRemoval.isEmpty }

    func retryRemoval() {
        pendingRemoval = remainingFiles(pendingRemoval, protecting: Set(entries.map(\.id)))
    }

    /// A long-lived app can outlast the retention period without saving
    /// another transcript. Retire expired entries when a scene becomes
    /// active or the library opens, using the same durable deletion journal.
    func refreshRetention(now: Date = .now) throws {
        guard entries.contains(where: { now.timeIntervalSince($0.createdAt) > Self.maximumAge }) else {
            if hasPendingRemoval { retryRemoval() }
            return
        }
        let previous = entries
        let removed = prune(now: now)
        do {
            try persistManifest(retiring: removed)
        } catch {
            entries = previous
            recalculateStorage()
            throw error
        }
    }

    private func remainingFiles(_ retired: [RetiredFile], protecting activeIDs: Set<UUID>) -> [RetiredFile] {
        retired.filter { file in
            guard Self.isOwnedFileName(file.fileName, id: file.id),
                  !activeIDs.contains(file.id) else { return false }
            // unlink never descends into a directory, even if another process
            // has replaced the retired document with one since publication.
            return directory.appendingPathComponent(file.fileName).withUnsafeFileSystemRepresentation { path in
                guard let path else { return true }
                return unlink(path) != 0 && errno != ENOENT
            }
        }
    }

    private static func boundedLabel(_ value: String, fallback: String) -> String {
        let bounded = String(value.trimmingCharacters(in: .whitespacesAndNewlines).prefix(160))
        return bounded.isEmpty ? fallback : bounded
    }

    private static func isValidMetadata(_ entry: TranscriptHistoryEntry) -> Bool {
        !entry.sourceName.isEmpty && entry.sourceName.count <= 160
            && !entry.language.isEmpty && entry.language.count <= 160
            && entry.characterCount > 0
            && entry.audioSeconds.isFinite && entry.audioSeconds >= 0
            && entry.processingSeconds.isFinite && entry.processingSeconds >= 0
            && entry.byteCount > 0 && entry.byteCount <= maximumStoredBytes
    }

    private static func isOwnedFileName(_ fileName: String, id: UUID) -> Bool {
        let url = URL(fileURLWithPath: fileName)
        return url.lastPathComponent == fileName
            && url.deletingPathExtension().lastPathComponent == id.uuidString.lowercased()
            && url.pathExtension.lowercased() == "md"
    }

    private static func defaultDirectory(fileManager: FileManager) -> URL {
        let root = (try? fileManager.url(for: .applicationSupportDirectory,
                                         in: .userDomainMask, appropriateFor: nil, create: true))
            ?? fileManager.temporaryDirectory
        return root.appendingPathComponent("FrankenWhisper", isDirectory: true)
            .appendingPathComponent("Transcript History", isDirectory: true)
    }

    private struct RetiredFile: Codable {
        let id: UUID
        let fileName: String
    }

    private struct Manifest: Codable {
        let schema: String
        let entries: [TranscriptHistoryEntry]
        let pendingRemoval: [RetiredFile]?
    }
}

enum TranscriptHistoryError: LocalizedError {
    case invalidResult, noMatch, unavailable, cleanupPending, redactionTooLarge

    var errorDescription: String? {
        switch self {
        case .invalidResult: "The transcript is not valid for local history."
        case .noMatch: "Enter exact text from the saved transcript or its source name."
        case .unavailable: "This saved transcript is no longer available."
        case .cleanupPending: "The redacted copy is saved. Removal of the original file will retry when history next opens."
        case .redactionTooLarge: "The replacements would exceed the history storage limit. Try a longer phrase."
        }
    }
}
