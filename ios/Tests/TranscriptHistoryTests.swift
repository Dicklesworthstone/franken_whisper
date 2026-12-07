import Foundation
import XCTest
@testable import FrankenWhisper

final class TranscriptHistoryTests: XCTestCase {
    @MainActor
    func testAppWindowsObserveOneHistoryAndOneSavingPreference() {
        // Only check identity in the installed app. All transcript and
        // preference mutations in this suite use a test directory or suite.
        let first = LabModel()
        let second = LabModel()
        XCTAssertTrue(first.history === second.history)
    }

    func testForegroundRetentionRetiresOnlyExpiredEntriesWithoutAnotherSave() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let now = Date(timeIntervalSince1970: 2_000_000_000)
        let store = TranscriptHistoryStore(directory: directory, now: now)
        let oldest = try store.record(result(markdown: "older", audioSeconds: 1), createdAt: now)
        let newer = try store.record(result(markdown: "newer", audioSeconds: 1), createdAt: now.addingTimeInterval(60))
        let retiredURL = try XCTUnwrap(store.fileURL(for: oldest))
        let boundary = now.addingTimeInterval(TranscriptHistoryStore.maximumAge)
        try store.refreshRetention(now: boundary)
        XCTAssertEqual(store.entries, [newer, oldest])
        try store.refreshRetention(now: boundary.addingTimeInterval(1))
        XCTAssertEqual(store.entries, [newer])
        XCTAssertEqual(store.storageBytes, newer.byteCount)
        XCTAssertFalse(FileManager.default.fileExists(atPath: retiredURL.path))
        try store.refreshRetention(now: boundary.addingTimeInterval(2))
        let reopened = TranscriptHistoryStore(directory: directory, now: boundary.addingTimeInterval(2))
        XCTAssertEqual(reopened.entries, [newer])
        XCTAssertEqual(reopened.text(for: newer), "newer")
    }

    func testHistoryPersistsTranscriptWithoutSourceMediaOrPromptMetadata() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = TranscriptHistoryStore(directory: directory)
        let transcript = "# Transcript — interview.m4a\n\n**[0:00–0:02] Jeff:** hello"

        let entry = try store.record(
            TranscriptHistoryResult(markdown: transcript, sourceName: " interview.m4a ",
                                    language: "en", audioSeconds: 2, processingSeconds: 1.25,
                                    translatedToEnglish: false)
        )

        XCTAssertEqual(entry.sourceName, "interview.m4a")
        XCTAssertEqual(store.text(for: entry), transcript)
        XCTAssertEqual(store.storageBytes, Data(transcript.utf8).count)
        let manifest = try String(contentsOf: directory.appendingPathComponent("history.json"),
                                  encoding: .utf8)
        XCTAssertTrue(manifest.contains("frankenwhisper.transcript-history.v1"))
        XCTAssertFalse(manifest.contains(transcript))
        for forbidden in ["audioData", "videoURL", "initialPrompt", "words", "speakerNameMap"] {
            XCTAssertFalse(manifest.localizedCaseInsensitiveContains(forbidden), forbidden)
        }
        let restored = TranscriptHistoryStore(directory: directory)
        XCTAssertEqual(restored.entries, [entry])
        XCTAssertEqual(restored.text(for: entry), transcript)
    }

    func testOptOutPersistsAcrossLaunchesAndSkipsAutomaticSerialization() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let suite = "fw-history-tests-" + UUID().uuidString
        let preferences = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { preferences.removePersistentDomain(forName: suite) }
        let store = TranscriptHistoryStore(directory: directory, preferences: preferences)
        try store.recordAutomatically(result(markdown: "keep", audioSeconds: 1))
        store.automaticallySavesTranscripts = false
        let reopened = TranscriptHistoryStore(directory: directory, preferences: preferences)
        XCTAssertFalse(reopened.automaticallySavesTranscripts)
        var rendered = false
        func privateResult() -> TranscriptHistoryResult {
            rendered = true
            return result(markdown: "private", audioSeconds: 1)
        }
        try reopened.recordAutomatically(privateResult())
        XCTAssertFalse(rendered)
        XCTAssertEqual(reopened.entries.count, 1)
        let entry = try XCTUnwrap(reopened.entries.first)
        XCTAssertEqual(reopened.text(for: entry), "keep")
        reopened.automaticallySavesTranscripts = true
        try reopened.recordAutomatically(privateResult())
        XCTAssertTrue(rendered)
        XCTAssertEqual(reopened.entries.count, 2)
    }

    func testBatchRelaunchReadsLastPublishedWindowAndCompletionReplacesIt() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = TranscriptHistoryStore(directory: directory)
        let token = try XCTUnwrap(store.beginBatch())
        let now = Date()
        try store.publishBatch(token, finished: false, now: now) { nil }
        XCTAssertTrue(store.entries.isEmpty)
        try store.publishBatch(token, finished: false, now: now) {
            result(markdown: "First window", audioSeconds: 90)
        }
        let first = try XCTUnwrap(store.entries.first)
        let original = try XCTUnwrap(store.fileURL(for: first))
        try store.publishBatch(token, finished: false, now: now.addingTimeInterval(1)) {
            XCTFail("Rendering every callback copies the entire transcript.")
            return nil
        }
        let later = now.addingTimeInterval(16)
        try store.publishBatch(token, finished: false, now: later) {
            result(markdown: "First and second windows", audioSeconds: 90)
        }
        let restored = TranscriptHistoryStore(directory: directory, now: later)
        let saved = try XCTUnwrap(restored.entries.first)
        XCTAssertEqual(restored.entries.count, 1)
        XCTAssertEqual(restored.text(for: saved), "First and second windows")
        XCTAssertFalse(FileManager.default.fileExists(atPath: original.path))

        try store.publishBatch(token, finished: true, now: later) {
            result(markdown: "Final diarized transcript", audioSeconds: 90)
        }
        let completed = TranscriptHistoryStore(directory: directory, now: later)
        XCTAssertEqual(completed.entries.count, 1)
        XCTAssertEqual(completed.text(for: try XCTUnwrap(completed.entries.first)), "Final diarized transcript")
        try store.publishBatch(token, finished: false, now: later) {
            XCTFail("A late callback must not replace a finished run.")
            return nil
        }
    }

    func testPrivacyActionsDuringBatchPreventRecreatingPrivateText() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let suite = "fw-checkpoint-tests-" + UUID().uuidString
        let preferences = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { preferences.removePersistentDomain(forName: suite) }
        let store = TranscriptHistoryStore(directory: directory, preferences: preferences)
        let keep = try store.record(result(markdown: "Older run", audioSeconds: 1))
        for action in ["redact", "delete", "disable", "clear"] {
            let token = try XCTUnwrap(store.beginBatch())
            try store.publishBatch(token, finished: false) {
                result(markdown: "Private words", audioSeconds: 90)
            }
            let partial = try XCTUnwrap(store.entries.first { store.text(for: $0) == "Private words" })
            switch action {
            case "redact": try store.redact("Private", in: partial)
            case "delete": store.delete(partial)
            case "disable":
                store.automaticallySavesTranscripts = false
                XCTAssertNil(store.beginBatch())
                XCTAssertEqual(store.text(for: keep), "Older run")
                store.automaticallySavesTranscripts = true
            default: store.deleteAll()
            }
            try store.publishBatch(token, finished: true) {
                XCTFail("A late result must not undo a privacy action.")
                return nil
            }
            XCTAssertFalse(store.entries.contains { store.text(for: $0) == "Private words" })
        }
        let silent = store.beginBatch()
        store.deleteAll()
        try store.publishBatch(silent, finished: false) {
            XCTFail("Clear also covers runs waiting for their first window.")
            return nil
        }
    }

    func testUnpublishedCheckpointGetsRemovedAfterInterruptedReplacement() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = TranscriptHistoryStore(directory: directory)
        let previous = try store.record(result(markdown: "Completed window", audioSeconds: 90))
        let manifestURL = directory.appendingPathComponent("history.json")
        let data = try Data(contentsOf: manifestURL)
        var manifest = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let id = UUID()
        let fileName = id.uuidString.lowercased() + ".md"
        manifest["pendingRemoval"] = [["id": id.uuidString, "fileName": fileName]]
        try JSONSerialization.data(withJSONObject: manifest).write(to: manifestURL)
        let candidate = directory.appendingPathComponent(fileName)
        try Data("Unpublished next window".utf8).write(to: candidate)

        let restored = TranscriptHistoryStore(directory: directory)
        XCTAssertEqual(restored.entries, [previous])
        XCTAssertEqual(restored.text(for: previous), "Completed window")
        XCTAssertFalse(FileManager.default.fileExists(atPath: candidate.path))
    }

    func testRedactionReplacesEveryMatchingWordAndRemovesTheOriginalFile() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = TranscriptHistoryStore(directory: directory)
        let original = try store.record(
            TranscriptHistoryResult(markdown: "# Morgan.wav\nMorgan met Morgan. MORGAN stayed.",
                                    sourceName: "Morgan.wav", language: "en", audioSeconds: 9,
                                    processingSeconds: 2, translatedToEnglish: false))
        let originalURL = try XCTUnwrap(store.fileURL(for: original))
        try store.redact("Morgan", in: original)

        XCTAssertFalse(FileManager.default.fileExists(atPath: originalURL.path))
        XCTAssertNil(store.fileURL(for: original))
        let restored = TranscriptHistoryStore(directory: directory)
        XCTAssertEqual(restored.entries.count, 1)
        let entry = try XCTUnwrap(restored.entries.first)
        let expected = "# [redacted].wav\n[redacted] met [redacted]. MORGAN stayed."
        XCTAssertEqual(restored.text(for: entry), expected)
        XCTAssertEqual(entry.sourceName, "[redacted].wav")
        XCTAssertEqual(entry.createdAt, original.createdAt)
        XCTAssertEqual(entry.audioSeconds, 9)
        XCTAssertEqual(entry.characterCount, expected.count)
        XCTAssertEqual(restored.storageBytes, expected.utf8.count)
        let manifest = try String(contentsOf: directory.appendingPathComponent("history.json"),
                                  encoding: .utf8)
        XCTAssertFalse(manifest.contains("Morgan"))
    }

    func testRedactionFailurePreservesExistingContentAndUnrelatedEntries() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = TranscriptHistoryStore(directory: directory)
        let first = try store.record(result(markdown: "one", audioSeconds: 1))
        let second = try store.record(result(markdown: "two", audioSeconds: 2))
        XCTAssertThrowsError(try store.redact("", in: first))
        XCTAssertThrowsError(try store.redact("two", in: first))
        XCTAssertEqual(store.text(for: first), "one")
        try store.redact("one", in: first)
        XCTAssertThrowsError(try store.redact("one", in: first))
        XCTAssertEqual(store.text(for: second), "two")
        XCTAssertEqual(store.entries.count, 2)
    }

    func testReopeningCompletesInterruptedRedactionCleanupOnlyForRetiredDocument() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = TranscriptHistoryStore(directory: directory)
        let original = try store.record(result(markdown: "private note", audioSeconds: 1))
        let oldURL = try XCTUnwrap(store.fileURL(for: original))
        try store.redact("private", in: original)
        // Reconstruct the exact post-manifest/pre-unlink crash window.
        try Data("private note".utf8).write(to: oldURL)
        let unrelated = directory.appendingPathComponent("unclaimed.md")
        try Data("owner data".utf8).write(to: unrelated)
        let restored = TranscriptHistoryStore(directory: directory)
        XCTAssertEqual(restored.text(for: try XCTUnwrap(restored.entries.first)), "[redacted] note")
        XCTAssertFalse(FileManager.default.fileExists(atPath: oldURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: unrelated.path))
    }

    func testInterruptedClearAndRetentionRetryOwnedFilesOnReload() throws {
        for expire in [false, true] {
            let directory = try temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let now = Date()
            let store = TranscriptHistoryStore(directory: directory, now: now)
            let entry = try store.record(result(markdown: "forgotten words", audioSeconds: 1), createdAt: now)
            let url = try XCTUnwrap(store.fileURL(for: entry))
            let later = now.addingTimeInterval(TranscriptHistoryStore.maximumAge + 1)
            if expire {
                XCTAssertTrue(TranscriptHistoryStore(directory: directory, now: later).entries.isEmpty)
            } else {
                store.deleteAll()
            }
            // Recreate the post-publication/pre-unlink state from the durable manifest.
            try Data("forgotten words".utf8).write(to: url)
            let restored = TranscriptHistoryStore(directory: directory, now: later)
            XCTAssertTrue(restored.entries.isEmpty)
            XCTAssertFalse(restored.hasPendingRemoval)
            XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
        }
    }

    func testRemovalRetryCannotRecurseIntoReplacementDirectory() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = TranscriptHistoryStore(directory: directory)
        let entry = try store.record(result(markdown: "remove", audioSeconds: 1))
        let url = try XCTUnwrap(store.fileURL(for: entry))
        try FileManager.default.removeItem(at: url)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        let unrelated = url.appendingPathComponent("owner.txt")
        try Data("keep".utf8).write(to: unrelated)
        store.delete(entry)
        XCTAssertTrue(store.entries.isEmpty)
        XCTAssertTrue(store.hasPendingRemoval)
        store.retryRemoval()
        XCTAssertTrue(FileManager.default.fileExists(atPath: unrelated.path))
        try FileManager.default.removeItem(at: url)
        store.retryRemoval()
        XCTAssertFalse(store.hasPendingRemoval)
    }

    func testHistoryRejectsEmptyOrNonFiniteResults() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = TranscriptHistoryStore(directory: directory)
        XCTAssertThrowsError(try store.record(result(markdown: "", audioSeconds: 1)))
        XCTAssertThrowsError(try store.record(result(markdown: "transcript", audioSeconds: .infinity)))
        XCTAssertTrue(store.entries.isEmpty)
    }

    func testHistoryPrunesByCountAndAge() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let now = Date()
        let store = TranscriptHistoryStore(directory: directory, now: now)
        for index in 0..<(TranscriptHistoryStore.maximumEntries + 3) {
            try store.record(result(markdown: "transcript \(index)", audioSeconds: 1), createdAt: now)
        }
        XCTAssertEqual(store.entries.count, TranscriptHistoryStore.maximumEntries)
        let retainedURLs = try store.entries.map { try XCTUnwrap(store.fileURL(for: $0)) }
        let expired = TranscriptHistoryStore(
            directory: directory,
            now: now.addingTimeInterval(TranscriptHistoryStore.maximumAge + 1)
        )
        XCTAssertTrue(expired.entries.isEmpty)
        XCTAssertEqual(expired.storageBytes, 0)
        XCTAssertTrue(retainedURLs.allSatisfy { !FileManager.default.fileExists(atPath: $0.path) })
    }

    func testMalformedManifestDoesNotDeleteUnclaimedTranscript() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = TranscriptHistoryStore(directory: directory)
        let entry = try store.record(result(markdown: "transcript", audioSeconds: 1))
        let transcriptURL = try XCTUnwrap(store.fileURL(for: entry))
        try Data("{not-json".utf8).write(to: directory.appendingPathComponent("history.json"),
                                         options: .atomic)
        let recovered = TranscriptHistoryStore(directory: directory)
        XCTAssertTrue(recovered.entries.isEmpty)
        XCTAssertTrue(FileManager.default.fileExists(atPath: transcriptURL.path))
    }

    func testDeleteAndClearRemoveOnlyOwnedHistoryFiles() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let unrelated = directory.appendingPathComponent("keep-me.md")
        try Data("owner data".utf8).write(to: unrelated)
        let store = TranscriptHistoryStore(directory: directory)
        let first = try store.record(result(markdown: "first", audioSeconds: 1))
        let second = try store.record(result(markdown: "second", audioSeconds: 1))
        let firstURL = try XCTUnwrap(store.fileURL(for: first))
        let secondURL = try XCTUnwrap(store.fileURL(for: second))
        store.delete(first)
        XCTAssertFalse(FileManager.default.fileExists(atPath: firstURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: secondURL.path))
        store.deleteAll()
        XCTAssertFalse(FileManager.default.fileExists(atPath: secondURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: unrelated.path))
        XCTAssertTrue(store.entries.isEmpty)
    }

    private func result(markdown: String, audioSeconds: Double) -> TranscriptHistoryResult {
        TranscriptHistoryResult(markdown: markdown, sourceName: "recording", language: "en",
                                audioSeconds: audioSeconds, processingSeconds: 1,
                                translatedToEnglish: false)
    }

    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("FrankenWhisperHistoryTests-" + UUID().uuidString,
                                    isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }
}
