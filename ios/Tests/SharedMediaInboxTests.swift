import Foundation
import XCTest

final class SharedMediaInboxTests: XCTestCase {
    private func withContainer(_ body: (URL, URL) throws -> Void) throws {
        let manager = FileManager.default
        let container = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try manager.createDirectory(at: container, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: container) }
        let source = container.appendingPathComponent("speech.m4a")
        try Data("first recording".utf8).write(to: source)
        try body(container, source)
    }

    func testOnlyAcceptedSharesAreVisibleAndAKilledImportIsRecoverable() throws {
        try withContainer { container, source in
            let sender = SharedMediaInbox(container: container)
            let app = SharedMediaInbox(container: container)
            let cancelled = try sender.prepare(from: source, preferredExtension: nil)
            XCTAssertNil(app.claim())
            cancelled.discard()
            XCTAssertNil(app.claim())
            XCTAssertThrowsError(try sender.publish(cancelled))

            let draft = try sender.prepare(from: source, preferredExtension: nil)
            try sender.publish(draft)
            let imported = try XCTUnwrap(app.claim())
            XCTAssertEqual(imported.pathExtension, "m4a")
            XCTAssertEqual(try String(contentsOf: imported, encoding: .utf8), "first recording")
            XCTAssertNil(app.claim(), "The same app process may import the file only once.")
            let relaunched = SharedMediaInbox(container: container)
            XCTAssertEqual(relaunched.claim(), imported)
            try FileManager.default.removeItem(at: imported)
            XCTAssertNil(SharedMediaInbox(container: container).claim())
            XCTAssertTrue(FileManager.default.fileExists(atPath: source.path))
        }
    }

    func testSecondShareCannotReplaceAnUnopenedOrImportingFile() throws {
        try withContainer { container, source in
            let first = SharedMediaInbox(container: container)
            let second = SharedMediaInbox(container: container)
            let app = SharedMediaInbox(container: container)
            let one = try first.prepare(from: source, preferredExtension: nil)
            try Data("second recording".utf8).write(to: source)
            let two = try second.prepare(from: source, preferredExtension: "WAV")
            defer { two.discard() }
            try first.publish(one)
            XCTAssertThrowsError(try second.publish(two))
            let importing = try XCTUnwrap(app.claim())
            XCTAssertThrowsError(try second.publish(two))
            XCTAssertEqual(try String(contentsOf: importing, encoding: .utf8), "first recording")
            try FileManager.default.removeItem(at: importing)
            try second.publish(two)
            let next = try XCTUnwrap(app.claim())
            XCTAssertEqual(next.pathExtension, "wav")
            XCTAssertEqual(try String(contentsOf: next, encoding: .utf8), "second recording")
        }
    }

    func testInboxRejectsDirectoryAndSymlinkSources() throws {
        try withContainer { container, source in
            let inbox = SharedMediaInbox(container: container)
            let link = container.appendingPathComponent("linked.m4a")
            try FileManager.default.createSymbolicLink(at: link, withDestinationURL: source)
            XCTAssertThrowsError(try inbox.prepare(from: container, preferredExtension: nil))
            XCTAssertThrowsError(try inbox.prepare(from: link, preferredExtension: nil))
            XCTAssertNil(inbox.claim())
        }
    }

    func testSimultaneousSendersPreserveBothRecordings() throws {
        try withContainer { container, source in
            let app = SharedMediaInbox(container: container)
            let first = try app.prepare(from: source, preferredExtension: nil)
            try Data("second recording".utf8).write(to: source)
            let drafts = [first, try app.prepare(from: source, preferredExtension: nil)]
            defer { for draft in drafts { draft.discard() } }
            DispatchQueue.concurrentPerform(iterations: drafts.count) { index in
                try? SharedMediaInbox(container: container).publish(drafts[index])
            }
            let accepted = try XCTUnwrap(app.claim())
            let firstText = try String(contentsOf: accepted, encoding: .utf8)
            try FileManager.default.removeItem(at: accepted)
            // The losing sender retains its complete draft and can retry.
            for draft in drafts { try? app.publish(draft) }
            let retried = try XCTUnwrap(app.claim())
            let secondText = try String(contentsOf: retried, encoding: .utf8)
            XCTAssertEqual(Set([firstText, secondText]), ["first recording", "second recording"])
        }
    }
}
