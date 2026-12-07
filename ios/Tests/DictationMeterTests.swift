import Foundation
import XCTest

final class DictationMeterTests: XCTestCase {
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
