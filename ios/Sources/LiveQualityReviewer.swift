import Foundation

/// Closed audio awaiting a fast endpoint, queued reviews and the in-flight
/// decode all share one fixed phrase and PCM budget.
@MainActor
final class LiveQualityReviewer {
    typealias Decode = @MainActor ([Float], LiveDecodeCancellation) async throws -> LiveDecodeResult
    typealias Finish = @MainActor (Result<LiveDecodeResult, Error>) -> Void

    private struct Job {
        let id: Int
        let decode: Decode
        let finish: Finish
    }

    private let maxPhrases: Int
    private let maxSamples: Int
    private struct Audio {
        let sessionID: String
        let pcm: [Float]
    }

    private var audio: [Int: Audio] = [:]
    private var jobs: [Job] = []
    private var runningID: Int?
    private var cancellation: LiveDecodeCancellation?
    private var task: Task<Void, Never>?

    init(maxPhrases: Int = 3, maxSamples: Int = 56 * 16_000) {
        self.maxPhrases = maxPhrases
        self.maxSamples = maxSamples
    }

    func reserve(id: Int, sessionID: String, pcm: [Float]) -> Bool {
        let occupied = audio.values.reduce(0) { $0 + $1.pcm.count }
        guard !pcm.isEmpty, audio[id] == nil, audio.count < maxPhrases,
              pcm.count <= maxSamples - occupied else { return false }
        audio[id] = Audio(sessionID: sessionID, pcm: pcm)
        return true
    }

    func releaseReservation(_ id: Int) {
        guard runningID != id else { return }
        audio.removeValue(forKey: id)
    }

    func enqueue(id: Int, decode: @escaping Decode, finish: @escaping Finish) -> Bool {
        guard audio[id] != nil, runningID != id, !jobs.contains(where: { $0.id == id })
        else { return false }
        jobs.append(Job(id: id, decode: decode, finish: finish))
        startNext()
        return true
    }

    /// Keep counting the active buffer until its native checkpoint returns.
    @discardableResult
    func cancel(retaining sessionID: String? = nil) -> Task<Void, Never>? {
        if let id = runningID, audio[id]?.sessionID != sessionID {
            cancellation?.cancel()
        }
        jobs.removeAll { audio[$0.id]?.sessionID != sessionID }
        audio = audio.filter { $0.key == runningID || $0.value.sessionID == sessionID }
        return task
    }

    var retainedSessionIDs: Set<String> {
        Set(audio.values.map(\.sessionID))
    }

    var hasPendingWork: Bool {
        !jobs.isEmpty || (task != nil && cancellation?.isCancelled == false)
    }

    private func startNext() {
        guard task == nil, !jobs.isEmpty else { return }
        let job = jobs.removeFirst()
        guard let pcm = audio[job.id]?.pcm else { return }
        let token = LiveDecodeCancellation()
        cancellation = token
        runningID = job.id
        task = Task(priority: .utility) {
            let result: Result<LiveDecodeResult, Error>
            do {
                result = .success(try await job.decode(pcm, token))
            } catch {
                result = .failure(error)
            }
            self.audio.removeValue(forKey: job.id)
            self.runningID = nil
            self.cancellation = nil
            self.task = nil
            if !token.isCancelled { job.finish(result) }
            self.startNext()
        }
    }
}
