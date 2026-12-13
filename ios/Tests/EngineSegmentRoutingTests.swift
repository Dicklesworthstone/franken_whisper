import XCTest
@testable import FrankenWhisper

@MainActor
final class EngineSegmentRoutingTests: XCTestCase {
    func testWindowSegmentsBelongOnlyToAnActiveBatchDecode() {
        let running = LabModel.RunState.running(windowsDone: 0, windowsTotal: 1, stage: "decoding")
        XCTAssertFalse(running.acceptsWindowSegments(forLoad: true))
        XCTAssertTrue(running.acceptsWindowSegments(forLoad: false))

        let inactive: [LabModel.RunState] = [.idle, .staging, .done, .failed("cancelled")]
        for state in inactive {
            XCTAssertFalse(state.acceptsWindowSegments(forLoad: true))
            XCTAssertFalse(state.acceptsWindowSegments(forLoad: false))
        }
    }
}

@MainActor
final class MicrophoneWorkspaceTests: XCTestCase {
    func testCompetingWindowCannotStartRecordOrClearTheActiveKeyboardHandoff() {
        let recording = LabModel()
        let other = LabModel()
        let initial = DictationBridge.read()
        XCTAssertTrue(recording.reserveMicrophoneWorkspace(forDictation: false))
        // Stand in for a successfully started AVAudioEngine tap.
        recording.recorder.isRecording = true
        defer { recording.recorder.isRecording = false }
        other.startLiveDictation()
        other.handleKeyboardURL(URL(string: "frankenwhisper://dictate")!)
        other.retryKeyboardDictation()
        other.toggleRecording()
        other.clearLiveDictationText()
        XCTAssertEqual(other.liveDictationState, .idle)
        XCTAssertNotNil(other.lastError)
        XCTAssertFalse(other.recorder.isRecording)
        XCTAssertTrue(recording.recorder.isRecording)
        XCTAssertEqual(DictationBridge.read(), initial)
        recording.recorder.isRecording = false
        XCTAssertTrue(other.reserveMicrophoneWorkspace(forDictation: false))
    }

    func testStaleWindowRefreshesTheLastDictationBeforeItCanClearOrReplaceIt() {
        let old = DictationBridge.read()
        defer { DictationBridge.write(old) }
        let other = LabModel()
        let finished = DictationSnapshot(
            sessionID: UUID().uuidString, state: .idle, text: "Finished in another window",
            revision: 7, message: nil, level: nil, spectrum: nil, expiresAt: nil, updatedAt: 123)
        DictationBridge.write(finished)
        other.clearLiveDictationText()
        XCTAssertEqual(DictationBridge.read(), finished)
        XCTAssertEqual(other.liveDictationText, finished.text)
        XCTAssertEqual(other.liveSessionID, finished.sessionID)
        let latest = DictationSnapshot(
            sessionID: UUID().uuidString, state: .idle, text: "More recent dictation",
            revision: 1, message: nil, level: nil, spectrum: nil, expiresAt: nil, updatedAt: 234)
        DictationBridge.write(latest)
        XCTAssertTrue(other.reserveMicrophoneWorkspace(forDictation: true))
        XCTAssertEqual(other.liveDictationText, latest.text)
        XCTAssertEqual(other.liveSessionID, latest.sessionID)
    }
}

final class NativeEngineAdmissionTests: XCTestCase {
    private final class Flag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false

        func set(_ cancelled: Bool) {
            lock.lock()
            value = cancelled
            lock.unlock()
        }

        var isSet: Bool {
            lock.lock()
            defer { lock.unlock() }
            return value
        }
    }

    func testQueuedBatchCancelAndResetCannotAffectAnotherWorkspace() throws {
        let flag = Flag()
        let gate = NativeEngineAdmission { flag.set($0) }
        let first = EngineHooks()
        let other = EngineHooks()

        try gate.enter(first)
        try gate.enter(first) // Concurrent fast/quality handles within one workspace.
        gate.setCancelled(true, for: other)
        XCTAssertFalse(flag.isSet)
        XCTAssertThrowsError(try gate.enter(other)) { error in
            XCTAssertTrue((error as? EngineError)?.isCancellation == true)
        }
        gate.leave(first)
        XCTAssertTrue(gate.callbackOwner === first)
        gate.setCancelled(true, for: first)
        XCTAssertTrue(flag.isSet)
        gate.setCancelled(false, for: other)
        XCTAssertTrue(flag.isSet)
        gate.leave(first)
        XCTAssertNil(gate.callbackOwner)
        XCTAssertFalse(flag.isSet)

        try gate.enter(other)
        XCTAssertTrue(gate.callbackOwner === other)
        XCTAssertFalse(flag.isSet)
        gate.leave(other)
        // A cancelled batch stays cancelled across its stage/run boundary.
        XCTAssertThrowsError(try gate.enter(first))
        gate.setCancelled(false, for: first)
        try gate.enter(first)
        gate.leave(first)
    }

    private final class CallbackSlot: @unchecked Sendable {
        private let lock = NSLock()
        private var owner: EngineHooks?

        func install(_ owner: EngineHooks?) {
            lock.lock()
            self.owner = owner
            lock.unlock()
        }

        func emit(_ text: String) {
            lock.lock()
            let target = owner
            lock.unlock()
            target?.fire(segmentsJSON: text)
        }
    }

    func testOtherWindowChangingHandlersCannotStealTheActiveTranscript() throws {
        let slot = CallbackSlot()
        let gate = NativeEngineAdmission(installCallbacks: { slot.install($0) }) { _ in }
        let first = EngineHooks()
        let second = EngineHooks()
        let firstReceived = Flag()
        let secondReceived = Flag()

        first.set(span: nil, segments: { firstReceived.set($0 == "first window") })
        try gate.enter(first)
        second.set(span: nil, segments: { secondReceived.set($0 == "second window") })
        slot.emit("first window")
        XCTAssertTrue(firstReceived.isSet)
        XCTAssertFalse(secondReceived.isSet)
        gate.leave(first)

        try gate.enter(second)
        first.set(span: nil, segments: nil)
        slot.emit("second window")
        XCTAssertTrue(secondReceived.isSet)
        gate.leave(second)
    }

    func testWorkspaceRemainsOwnedUntilNativeCallbackRetirementFinishes() throws {
        let clearing = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let returned = DispatchSemaphore(value: 0)
        let gate = NativeEngineAdmission(installCallbacks: { owner in
            if owner == nil {
                clearing.signal()
                _ = release.wait(timeout: .now() + 3)
            }
        }) { _ in }
        let first = EngineHooks()
        let other = EngineHooks()
        try gate.enter(first)
        DispatchQueue.global().async {
            gate.leave(first)
            returned.signal()
        }
        XCTAssertEqual(clearing.wait(timeout: .now() + 2), .success)
        XCTAssertTrue(gate.callbackOwner === first)
        // The callback may cancel while its native registration is draining.
        gate.setCancelled(true, for: other)
        XCTAssertThrowsError(try gate.enter(other))
        release.signal()
        XCTAssertEqual(returned.wait(timeout: .now() + 2), .success)
        XCTAssertNil(gate.callbackOwner)
    }

    func testForeignCallCanTakeOwnershipAfterNativeReturn() throws {
        let gate = NativeEngineAdmission { _ in }
        let first = EngineHooks()
        let second = EngineHooks()
        try gate.enter(first)
        let started = DispatchSemaphore(value: 0)
        let completed = DispatchSemaphore(value: 0)
        DispatchQueue.global().async {
            started.signal()
            defer { completed.signal() }
            do {
                try gate.enter(second)
                defer { gate.leave(second) }
                XCTAssertTrue(gate.callbackOwner === second)
            } catch { XCTFail("Unexpected admission failure: \(error)") }
        }
        XCTAssertEqual(started.wait(timeout: .now() + 2), .success)
        XCTAssertTrue(gate.callbackOwner === first)
        gate.leave(first)
        XCTAssertEqual(completed.wait(timeout: .now() + 2), .success)
        XCTAssertNil(gate.callbackOwner)
    }
}
