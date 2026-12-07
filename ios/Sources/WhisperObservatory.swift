import SwiftUI

/// Displays the signal passed to the decoder and its live, timestamped output.
struct WhisperObservatory: View {
    let state: LabModel.RunState
    let segments: [TranscriptSegment]
    let waveformPeaks: [Double]
    let audioSeconds: Double
    let started: Date?
    let estimatedFinishElapsed: TimeInterval?
    let cancel: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    private var run: (done: Int, total: Int, stage: String)? {
        guard case .running(let done, let total, let stage) = state else { return nil }
        return (done, total, stage)
    }

    private var stage: String {
        switch state {
        case .staging: "Preparing the signal"
        case .running(_, _, let stage): stage.capitalized
        case .done: "Transcript complete"
        case .failed: "The circuit opened"
        case .idle: "Observatory standing by"
        }
    }

    private var detail: String {
        switch state {
        case .staging:
            "Decoding audio, trimming silence, and applying the selected on-device conditioning."
        case .running(let done, let total, let stage) where stage == "decoding":
            "The encoder has completed \(done) of \(total) real 30-second inference windows."
        case .running(_, _, let stage) where stage == "labeling speakers":
            "Sortformer is mapping acoustic turns into anonymous speaker lanes."
        case .running where run?.stage == "fusing":
            "Timestamped words and speaker turns are being projected onto one transcript."
        case .running(let done, let total, _):
            "Native pipeline activity · \(done) of \(total) windows complete."
        case .done:
            "All requested local stages finished and the final transcript was published."
        case .failed(let reason): reason
        case .idle: "Choose or record audio to energize the machine."
        }
    }

    private var active: Bool {
        if case .staging = state { return true }
        if case .running = state { return true }
        return false
    }

    private var accent: Color {
        switch state {
        case .failed: Lab.danger
        case .done: Lab.emerald
        case .running(_, _, let stage) where stage == "labeling speakers": Lab.violet
        case .running(_, _, let stage) where stage == "fusing": Lab.amber
        default: Lab.cyan
        }
    }

    private var uniqueSpeakers: Int {
        Set(segments.compactMap(\.speaker)).count
    }

    var body: some View {
        observatoryCard
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Transcription observatory")
            .accessibilityValue("\(stage). \(detail)")
    }

    private var observatoryCard: some View {
        observatoryContent
            .padding(18)
            .background { observatoryBackground }
            .overlay { observatoryBorder }
            .shadow(color: accent.opacity(active ? 0.2 : 0.06), radius: 30, y: 14)
    }

    private var observatoryBackground: some View {
        RoundedRectangle(cornerRadius: 24, style: .continuous)
            .fill(
                reduceTransparency
                    ? Color(red: 0.015, green: 0.055, blue: 0.05)
                    : Color.black.opacity(0.44)
            )
            .overlay {
                LinearGradient(
                    colors: [accent.opacity(0.12), .clear, Lab.violet.opacity(0.06)],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                )
                .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
            }
    }

    private var observatoryBorder: some View {
        RoundedRectangle(cornerRadius: 24, style: .continuous)
            .strokeBorder(
                LinearGradient(
                    colors: [accent.opacity(0.55), Color.white.opacity(0.04), Lab.violet.opacity(0.2)],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                ),
                lineWidth: 1
            )
    }

    @ViewBuilder
    private var observatoryContent: some View {
        VStack(alignment: .leading, spacing: 16) {
            TimelineView(.periodic(from: .now, by: 1)) { clock in
                header(at: clock.date)
            }

            ZStack {
                chamberCanvas
                chamberLabels
            }
            .frame(height: 238)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Conditioned audio and decoded speech")
            .accessibilityValue(signalDescription)

            TimelineView(.periodic(from: .now, by: 1)) { clock in
                metrics(at: clock.date)
            }

            latestSegment

            if active {
                Button(role: .cancel, action: cancel) {
                    Label("Abort run", systemImage: "stop.fill")
                }
                .buttonStyle(GhostButtonStyle(tint: Lab.danger))
            }
        }
        .animation(reduceMotion ? nil : .snappy(duration: 0.35), value: stage)
    }

    @ViewBuilder
    private var latestSegment: some View {
        if let latest = segments.last?.text.trimmingCharacters(in: .whitespaces),
           !latest.isEmpty
        {
            HStack(alignment: .firstTextBaseline, spacing: 9) {
                Image(systemName: "quote.bubble.fill")
                    .foregroundStyle(accent)
                Text(latest)
                    .font(.system(size: Lab.typeSize(13), weight: .medium))
                    .foregroundStyle(Lab.textPrimary)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var signalDescription: String {
        let timeline = "\(segments.count) decoded segments across \(Self.clock(audioSeconds)) of audio."
        guard let peak = waveformPeaks.max(), peak.isFinite else { return timeline }
        return "Peak level \(Int((min(1, max(0, peak)) * 100).rounded())) percent of full scale. " + timeline
    }

    private func header(at date: Date) -> some View {
        HStack(alignment: .top, spacing: 12) {
            ZStack {
                Circle().fill(accent.opacity(0.14))
                Circle().stroke(accent.opacity(0.6), lineWidth: 1)
                Image(systemName: stageSymbol)
                    .font(.system(size: Lab.typeSize(18), weight: .semibold))
                    .foregroundStyle(accent)
                    .symbolEffect(.pulse, isActive: active && !reduceMotion)
            }
            .frame(width: 44, height: 44)

            VStack(alignment: .leading, spacing: 4) {
                Text(stage.uppercased())
                    .font(.system(size: Lab.typeSize(13), weight: .black, design: .monospaced))
                    .tracking(1.5)
                    .foregroundStyle(Lab.textPrimary)
                Text(detail)
                    .font(.system(size: Lab.typeSize(12)))
                    .foregroundStyle(Lab.textSecondary)
            }

            Spacer(minLength: 8)
            if active {
                VStack(alignment: .trailing, spacing: 3) {
                    Text(Self.clock(elapsed(at: date)))
                        .foregroundStyle(Lab.textSecondary)
                    if let eta = remainingSeconds(at: date) {
                        Text("≈ \(eta)s left")
                            .foregroundStyle(accent)
                            .contentTransition(.numericText())
                            .accessibilityLabel("About \(eta) seconds remaining")
                    }
                }
                .font(.system(size: Lab.typeSize(12), weight: .semibold, design: .monospaced))
                .monospacedDigit()
            }
        }
    }

    private var stageSymbol: String {
        switch state {
        case .staging: "waveform.path.ecg"
        case .running(_, _, let stage) where stage == "labeling speakers": "person.2.wave.2"
        case .running(_, _, let stage) where stage == "fusing": "point.3.connected.trianglepath.dotted"
        case .running: "ear.badge.waveform"
        case .done: "checkmark.seal.fill"
        case .failed: "bolt.slash.fill"
        case .idle: "waveform.badge.magnifyingglass"
        }
    }

    private var chamberLabels: some View {
        VStack {
            HStack {
                instrumentLabel("CONDITIONED AUDIO")
                Spacer()
                instrumentLabel(waveformPeaks.isEmpty ? "NO WAVEFORM" : Self.clock(audioSeconds))
            }
            Spacer()
            HStack {
                instrumentLabel("DECODED SEGMENTS")
                Spacer()
            }
            Spacer()
            HStack {
                instrumentLabel(run.map { "WINDOW \($0.done)/\($0.total)" } ?? "SIGNAL")
                Spacer()
                instrumentLabel("\(segments.count) SEGMENTS")
            }
        }
        .padding(12)
    }

    private func instrumentLabel(_ text: String) -> some View {
        Text(text)
            .font(.system(size: Lab.typeSize(9), weight: .bold, design: .monospaced))
            .tracking(1.2)
            .foregroundStyle(Lab.textSecondary.opacity(0.8))
    }

    private func metrics(at date: Date) -> some View {
        HStack(spacing: 9) {
            metric("WINDOWS", run.map { "\($0.done)/\($0.total)" } ?? "—")
            metric("SEGMENTS", segments.count.formatted())
            metric("SPEAKERS", uniqueSpeakers == 0 ? "—" : uniqueSpeakers.formatted())
            if let eta = remainingSeconds(at: date) {
                metric("ETA", "≈\(eta)s")
            } else {
                metric("ELAPSED", Self.clock(elapsed(at: date)))
            }
        }
    }

    private func remainingSeconds(at date: Date) -> Int? {
        guard active, let estimatedFinishElapsed else { return nil }
        return max(1, Int(ceil(estimatedFinishElapsed - elapsed(at: date))))
    }

    private func metric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.system(size: Lab.typeSize(8), weight: .bold, design: .monospaced))
                .tracking(1)
                .foregroundStyle(Lab.textSecondary.opacity(0.75))
            Text(value)
                .font(.system(size: Lab.typeSize(12), weight: .semibold, design: .monospaced))
                .foregroundStyle(Lab.textPrimary)
                .monospacedDigit()
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 10))
    }

    private var chamberCanvas: some View {
        Canvas(opaque: false, colorMode: .linear, rendersAsynchronously: true) { context, size in
            let rect = CGRect(origin: .zero, size: size).insetBy(dx: 1, dy: 1)
            context.fill(Path(roundedRect: rect, cornerRadius: 18), with: .color(Color.black.opacity(0.52)))

            let x: CGFloat = 16
            let width = max(0, size.width - x * 2)
            let centerY = size.height * 0.30
            let baseline = CGRect(x: x, y: centerY, width: width, height: 1)
            context.fill(Path(baseline), with: .color(Lab.textSecondary.opacity(0.35)))
            if !waveformPeaks.isEmpty {
                let binWidth = width / CGFloat(waveformPeaks.count)
                var bars = Path()
                for (index, peak) in waveformPeaks.enumerated() where peak > 0 {
                    let amplitude = CGFloat(min(1, peak)) * size.height * 0.16
                    bars.addRect(CGRect(
                        x: x + CGFloat(index) * binWidth, y: centerY - amplitude,
                        width: binWidth * 0.85, height: amplitude * 2
                    ))
                }
                context.fill(bars, with: .color(Lab.cyan))
            }

            // Live callbacks and staged audio share a time base: both omit
            // trimmed leading silence. Preserve gaps between decoded segments.
            let track = CGRect(x: x, y: size.height * 0.63, width: width, height: 12)
            context.fill(Path(track), with: .color(Lab.textSecondary.opacity(0.12)))
            if audioSeconds.isFinite && audioSeconds > 0 {
                var intervals = Path()
                for segment in segments {
                    guard let start = segment.startSec, let end = segment.endSec,
                          start.isFinite, end.isFinite else { continue }
                    let lower = max(0, start)
                    let upper = min(audioSeconds, end)
                    guard lower < upper else { continue }
                    intervals.addRect(CGRect(
                        x: x + width * CGFloat(lower / audioSeconds), y: track.minY,
                        width: width * CGFloat((upper - lower) / audioSeconds), height: track.height
                    ))
                }
                context.fill(intervals, with: .color(Lab.emerald))
            }
            drawWindows(context: &context, size: size)
        }
    }

    private func drawWindows(context: inout GraphicsContext, size: CGSize) {
        guard let run else { return }
        let visible = min(18, max(1, run.total))
        let width = min(15, (size.width - 36) / CGFloat(visible) - 3)
        let startX = size.width * 0.5 - CGFloat(visible) * (width + 3) * 0.5
        let completedFraction = min(1, max(0, Double(run.done) / Double(max(1, run.total))))
        for index in 0..<visible {
            let frame = CGRect(
                x: startX + CGFloat(index) * (width + 3),
                y: size.height - 42,
                width: width,
                height: 14
            )
            context.fill(
                Path(roundedRect: frame, cornerRadius: 3),
                with: .color(Color.white.opacity(0.06))
            )
            // Each visible cell represents an equal fraction of the entire
            // run, and its partial fill preserves early progress. A 100-window
            // recording should visibly move after window 1, not wait until
            // enough work has accumulated to fill 1 of 18 whole cells.
            let cellStart = Double(index) / Double(visible)
            let cellFill = min(1, max(0, (completedFraction - cellStart) * Double(visible)))
            if cellFill > 0 {
                let filled = CGRect(
                    x: frame.minX,
                    y: frame.minY,
                    width: frame.width * CGFloat(cellFill),
                    height: frame.height
                )
                context.fill(
                    Path(roundedRect: filled, cornerRadius: 3),
                    with: .color(accent.opacity(0.9))
                )
            }
        }
    }

    private func elapsed(at date: Date) -> TimeInterval {
        max(0, date.timeIntervalSince(started ?? date))
    }

    private static func clock(_ seconds: TimeInterval) -> String {
        let whole = max(0, Int(seconds.rounded(.down)))
        return String(format: "%d:%02d", whole / 60, whole % 60)
    }
}
