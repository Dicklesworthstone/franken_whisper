import XCTest

final class ModelStoreTests: XCTestCase {
    @MainActor
    func testLocalImportChecksPinnedBytesAndPreservesExistingModels() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = ModelStore(modelDirectory: root)
        let source = root.appendingPathComponent("renamed-model.bin")
        let pin = ModelFile(label: "fixture", relativePath: "lane/model.bin", bytes: 5,
                            sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824", urls: [])
        let other = ModelFile(label: "same size", relativePath: "lane/other.bin", bytes: 5,
                              sha256: String(repeating: "0", count: 64), urls: [])
        let destination = store.url(for: pin)
        let receipt = destination.appendingPathExtension("verified")
        try Data("hello".utf8).write(to: source)
        try await store.installLocalFile(source, matching: [other, pin])
        XCTAssertEqual(try Data(contentsOf: destination), Data("hello".utf8))
        XCTAssertEqual(try String(contentsOf: receipt, encoding: .utf8), pin.sha256 + "\n")
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.url(for: other).path))
        for bad in ["shorter", "wrong"] {
            try Data(bad.utf8).write(to: source)
            do {
                try await store.installLocalFile(source, matching: [pin])
                XCTFail("Unverified bytes were accepted")
            } catch {}
            XCTAssertEqual(try Data(contentsOf: destination), Data("hello".utf8))
            XCTAssertEqual(try String(contentsOf: receipt, encoding: .utf8), pin.sha256 + "\n")
        }
        try Data("hello".utf8).write(to: source)
        let cancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await store.installLocalFile(source, matching: [pin])
        }
        do {
            try await cancelled.value
            XCTFail("Cancelled import succeeded")
        } catch is CancellationError {}
        XCTAssertEqual(try Data(contentsOf: destination), Data("hello".utf8))
        XCTAssertEqual(try String(contentsOf: receipt, encoding: .utf8), pin.sha256 + "\n")
    }

    @MainActor
    func testRealtimeInstallSurvivesRelaunchWithoutTheBatchModels() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ModelStore(modelDirectory: directory)
        let model = ModelManifest.tiny
        let file = store.url(for: model)
        try FileManager.default.createDirectory(
            at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data().write(to: file)
        let handle = try FileHandle(forWritingTo: file)
        try handle.truncate(atOffset: UInt64(model.bytes))
        try handle.close()
        store.refreshCachedBytes()
        XCTAssertFalse(store.realtimeModelVerified)

        let receipt = file.appendingPathExtension("verified")
        try Data("wrong digest\n".utf8).write(to: receipt)
        store.refreshCachedBytes()
        XCTAssertFalse(store.realtimeModelVerified)
        try Data("\(model.sha256)\n".utf8).write(to: receipt)
        store.refreshCachedBytes()
        XCTAssertTrue(store.realtimeModelVerified)

        let relaunched = ModelStore(modelDirectory: directory)
        XCTAssertTrue(relaunched.realtimeModelVerified)
        XCTAssertFalse(relaunched.isComplete)
        XCTAssertEqual(relaunched.phase, .idle)
        XCTAssertEqual(ModelDownload.realtime.files.map(\.relativePath), [model.relativePath])
        XCTAssertEqual(ModelDownload.realtime.totalBytes, model.bytes)
        await relaunched.clear()
        XCTAssertFalse(relaunched.realtimeModelVerified)
    }

    @MainActor
    func testVerifiedQualityModelCanBeUsedBeforeAuxiliaryModelsAreInstalled() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ModelStore(modelDirectory: directory)
        let model = ModelManifest.whisper
        let file = store.url(for: model)
        try FileManager.default.createDirectory(
            at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data().write(to: file)
        let handle = try FileHandle(forWritingTo: file)
        try handle.truncate(atOffset: UInt64(model.bytes))
        try handle.close()
        store.refreshCachedBytes()
        XCTAssertFalse(store.qualityModelVerified)
        try Data("\(model.sha256)\n".utf8).write(to: file.appendingPathExtension("verified"))
        let cold = ModelStore(modelDirectory: directory)
        XCTAssertTrue(cold.qualityModelVerified)
        XCTAssertFalse(cold.isComplete)
        XCTAssertFalse(cold.realtimeModelVerified)
        await cold.clear()
        XCTAssertFalse(cold.qualityModelVerified)
    }

    func testEngineLifecycleFenceRejectsDelayedOlderUnload() {
        var fence = EngineLifecycleFence()

        XCTAssertTrue(fence.accept(8))
        XCTAssertTrue(fence.accept(9))
        XCTAssertFalse(fence.accept(8))
        XCTAssertEqual(fence.latestToken, 9)
    }

    func testValidPartialResponseAcceptsExactReturnedRange() throws {
        let response = try httpResponse(
            status: 206,
            headers: ["Content-Range": "bytes 100-149/1000"])

        let length = try ModelStore.validatedResponseLength(
            response: response,
            dataCount: 50,
            requestedRange: 100...199,
            fileBytes: 1_000,
            label: "fixture")

        XCTAssertEqual(length, 50)
    }

    func testZeroLengthPartialResponseIsRejectedInsteadOfSpinning() throws {
        let response = try httpResponse(
            status: 206,
            headers: ["Content-Range": "bytes 100-149/1000"])

        XCTAssertThrowsError(
            try ModelStore.validatedResponseLength(
                response: response,
                dataCount: 0,
                requestedRange: 100...199,
                fileBytes: 1_000,
                label: "fixture"))
    }

    func testWrongContentRangeStartIsRejected() throws {
        let response = try httpResponse(
            status: 206,
            headers: ["Content-Range": "bytes 0-49/1000"])

        XCTAssertThrowsError(
            try ModelStore.validatedResponseLength(
                response: response,
                dataCount: 50,
                requestedRange: 100...199,
                fileBytes: 1_000,
                label: "fixture"))
    }

    func testFullResponseMustContainTheWholeFile() throws {
        let response = try httpResponse(status: 200)
        XCTAssertEqual(
            try ModelStore.validatedResponseLength(
                response: response,
                dataCount: 1_000,
                requestedRange: 0...199,
                fileBytes: 1_000,
                label: "fixture"),
            1_000)
        XCTAssertThrowsError(
            try ModelStore.validatedResponseLength(
                response: response,
                dataCount: 200,
                requestedRange: 0...199,
                fileBytes: 1_000,
                label: "fixture"))
    }

    private func httpResponse(
        status: Int,
        headers: [String: String] = [:]
    ) throws -> HTTPURLResponse {
        try XCTUnwrap(
            HTTPURLResponse(
                url: URL(string: "https://example.invalid/model.bin")!,
                statusCode: status,
                httpVersion: "HTTP/1.1",
                headerFields: headers))
    }
}
