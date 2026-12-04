// Microphone capture: AVAudioEngine tap → mono Float32 at 16 kHz, the exact
// PCM whisper consumes. The recording lives only in memory and is handed to
// the engine, matching the app's microphone permission copy.
//
// Threading: the AVAudioEngine tap fires on a realtime audio thread, which
// must never block on the main thread. Conversion and accumulation therefore
// happen inside a small lock-protected sink the tap owns; the UI observes
// only the main-actor fields. (Same shape as the FrankenTTS enrollment
// recorder, retargeted from 24 kHz to 16 kHz.)

import AVFoundation
import Foundation

/// Owned by the audio tap: converts to 16 kHz mono and accumulates under a lock.
private final class CaptureSink: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Float] = []
    private var liveBuffer: LiveCaptureBuffer?
    private var acceptingInput = true
    private var recentPeak: Float = 0
    let converter: AVAudioConverter
    let format: AVAudioFormat

    init?(from input: AVAudioFormat, live: Bool) {
        guard
            let target = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: AudioRecorder.targetRate,
                channels: 1, interleaved: false),
            let converter = AVAudioConverter(from: input, to: target)
        else { return nil }
        self.converter = converter
        self.format = target
        self.liveBuffer = live ? LiveCaptureBuffer() : nil
    }

    func consume(_ buffer: AVAudioPCMBuffer) {
        lock.lock()
        guard acceptingInput else {
            lock.unlock()
            return
        }
        let epoch = liveBuffer?.beginInput()
        lock.unlock()
        let ratio = format.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else {
            failLiveCapture(.allocationFailed, epoch: epoch)
            return
        }
        var served = false
        var conversionError: NSError?
        let status = converter.convert(to: out, error: &conversionError) { _, status in
            if served {
                status.pointee = .noDataNow
                return nil
            }
            served = true
            status.pointee = .haveData
            return buffer
        }
        if epoch != nil, conversionError != nil || status == .error {
            failLiveCapture(.conversionFailed, epoch: epoch)
            return
        }
        // A converter may legitimately need more input before returning PCM.
        guard out.frameLength > 0 else {
            endInput(epoch: epoch)
            return
        }
        guard let channel = out.floatChannelData?[0] else {
            failLiveCapture(.conversionFailed, epoch: epoch)
            return
        }
        let chunk = UnsafeBufferPointer(start: channel, count: Int(out.frameLength))
        var peak: Float = 0
        for value in chunk { peak = max(peak, abs(value)) }
        lock.lock()
        defer { lock.unlock() }
        if let epoch {
            liveBuffer?.append(contentsOf: chunk, epoch: epoch)
            liveBuffer?.endInput(epoch: epoch)
        } else if acceptingInput {
            samples.append(contentsOf: chunk)
        }
        recentPeak = peak
    }

    private func failLiveCapture(_ reason: LiveCaptureDiscontinuity.Reason, epoch: UInt64?) {
        guard let epoch else { return }
        lock.lock()
        liveBuffer?.fail(reason, epoch: epoch)
        liveBuffer?.endInput(epoch: epoch)
        lock.unlock()
    }

    private func endInput(epoch: UInt64?) {
        guard let epoch else { return }
        lock.lock()
        liveBuffer?.endInput(epoch: epoch)
        lock.unlock()
    }

    /// Most recent chunk's peak, for the live level meter.
    func levelPeek() -> Float {
        lock.lock()
        defer { lock.unlock() }
        return recentPeak
    }

    func drain() -> LiveCaptureRead {
        lock.lock()
        defer { lock.unlock() }
        if let read = liveBuffer?.drain() { return read }
        let out = samples
        samples = []
        return LiveCaptureRead(samples: out, receivedInput: !out.isEmpty, discontinuity: nil)
    }

    func discardStandby() {
        lock.lock()
        liveBuffer?.discardStandby()
        lock.unlock()
    }

    func finishUtterance() -> LiveCaptureRead {
        lock.lock()
        defer { lock.unlock() }
        return liveBuffer?.finish() ?? .empty
    }

    func finish() -> LiveCaptureRead {
        lock.lock()
        defer { lock.unlock() }
        acceptingInput = false
        if let read = liveBuffer?.finish() { return read }
        let out = samples
        samples = []
        return LiveCaptureRead(samples: out, receivedInput: !out.isEmpty, discontinuity: nil)
    }
}

@MainActor
@Observable
final class AudioRecorder {
    /// nonisolated: the capture sink reads this off the main actor (it is an
    /// immutable constant, so isolation buys nothing but a Swift 6 error).
    nonisolated static let targetRate: Double = 16_000

    var isRecording = false
    var seconds: Double = 0
    /// 0...1 input level for the meter, updated a few times a second.
    var level: Float = 0

    private let audioEngine = AVAudioEngine()
    private var sink: CaptureSink?
    private var timer: Timer?

    func start(live: Bool = false) throws {
        let session = AVAudioSession.sharedInstance()
        // .default keeps the system input chain, including automatic gain
        // control. .measurement disables it and hands over raw low-gain
        // samples — near-silent transcription input on a phone held at arm's
        // length. Lesson inherited from FrankenTTS, learned on a real device.
        try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
        try session.setActive(true)

        let input = audioEngine.inputNode
        let inputFormat = input.outputFormat(forBus: 0)
        guard let sink = CaptureSink(from: inputFormat, live: live) else {
            throw EngineError.invalid("cannot build the 16 kHz capture pipeline")
        }
        self.sink = sink
        input.installTap(onBus: 0, bufferSize: 4096, format: inputFormat) { buffer, _ in
            sink.consume(buffer)
        }
        audioEngine.prepare()
        do {
            try audioEngine.start()
        } catch {
            // Never leave the tap installed on failure: a second installTap
            // on the same bus raises an ObjC exception (a crash, not a throw).
            input.removeTap(onBus: 0)
            self.sink = nil
            try? session.setActive(false, options: [.notifyOthersOnDeactivation])
            throw error
        }
        isRecording = true
        seconds = 0
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                self.seconds += 0.25
                self.level = min(1, (self.sink?.levelPeek() ?? 0) * 1.6)
            }
        }
    }

    /// Stops and returns the captured 16 kHz mono PCM.
    func stop() -> [Float] {
        stopLiveCapture().samples
    }

    /// Stop the producer before draining its exact retained prefix and loss
    /// state. Batch recording keeps its original full-recording semantics.
    func stopLiveCapture() -> LiveCaptureRead {
        timer?.invalidate()
        timer = nil
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        isRecording = false
        try? AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
        let captured = sink?.finish() ?? .empty
        sink = nil
        level = 0
        return captured
    }

    /// Drain newly captured PCM without stopping the realtime tap.
    func takeAvailable() -> LiveCaptureRead {
        sink?.drain() ?? .empty
    }

    /// Fence the transaction's last callback while capture continues in
    /// standby. A conversion racing Finish cannot become invisible tail loss.
    func finishLiveUtterance() -> LiveCaptureRead {
        sink?.finishUtterance() ?? .empty
    }

    /// A new transaction discards bounded standby PCM and any old loss latch.
    func discardLiveStandby() {
        sink?.discardStandby()
    }
}
