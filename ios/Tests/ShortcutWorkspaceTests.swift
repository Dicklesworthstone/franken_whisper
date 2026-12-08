import XCTest
@testable import FrankenWhisper

@MainActor
final class ShortcutWorkspaceTests: XCTestCase {
    func testColdActionUsesFirstWindowAndLaterActionsUseLastActiveWindow() async throws {
        let router = ShortcutWorkspace()
        let first = LabModel()
        let second = LabModel()
        let cold = Task { try await router.resolve() }
        await Task.yield()
        router.activate(first)
        let resolved = try await cold.value
        XCTAssertTrue(resolved === first)
        router.activate(second)
        let focused = try await router.resolve()
        XCTAssertTrue(focused === second)
    }

    func testCancelledColdActionDoesNotConsumeNextWindow() async throws {
        let router = ShortcutWorkspace()
        let cancelled = Task { try await router.resolve() }
        await Task.yield()
        cancelled.cancel()
        do {
            _ = try await cancelled.value
            XCTFail("Cancelled action resolved a workspace")
        } catch is CancellationError {}
        let next = LabModel()
        router.activate(next)
        let focused = try await router.resolve()
        XCTAssertTrue(focused === next)
    }
}
