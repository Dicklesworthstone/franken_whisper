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
