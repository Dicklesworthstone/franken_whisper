// Transcript export. The headline formats mirror the website's exports —
// a self-contained dark HTML page and GitHub-flavored Markdown, both built
// with the user's speaker names — plus plain text, SRT, WebVTT, and JSON.
//
// Everything is built from the same segments the UI renders, so what you
// share is exactly what you saw.

import CoreTransferable
import Foundation
import UniformTypeIdentifiers

enum TranscriptFormat: String, CaseIterable, Identifiable {
    case html = "HTML"
    case markdown = "MD"
    case text = "TXT"
    case srt = "SRT"
    case webVTT = "VTT"
    case json = "JSON"
    var id: String { rawValue }

    var fileExtension: String {
        switch self {
        case .html: "html"
        case .markdown: "md"
        case .text: "txt"
        case .srt: "srt"
        case .webVTT: "vtt"
        case .json: "json"
        }
    }

    var contentType: UTType {
        switch self {
        case .html: .html
        case .json: .json
        case .text: .plainText
        case .markdown, .srt, .webVTT: UTType(filenameExtension: fileExtension, conformingTo: .plainText) ?? .plainText
        }
    }

    var menuLabel: String {
        switch self {
        case .html: "Styled web page (HTML)"
        case .markdown: "Markdown (GitHub-flavored)"
        case .text: "Plain text"
        case .srt: "Subtitles (SRT)"
        case .webVTT: "Web captions (WebVTT)"
        case .json: "Structured data (JSON)"
        }
    }
}

/// Everything an export needs beyond the result itself: where the audio came
/// from, how long the run took, and the user's speaker-name assignments
/// (raw `SPEAKER_NN` lane → display name).
struct ExportContext {
    var sourceName: String
    var wallSeconds: Double
    var names: [String: String]
    var translatedToEnglish: Bool
    var audioTimelineOffset: Double = 0
    var videoDuration: Double? = nil

    func display(_ speaker: String?) -> String {
        guard let speaker else { return "UNKNOWN" }
        return names[speaker] ?? speaker
    }

    var asrModel: ModelFile {
        translatedToEnglish ? ModelManifest.tiny : ModelManifest.whisper
    }

    var taskDescription: String {
        translatedToEnglish ? "translated to English" : "transcribed"
    }
}

enum TranscriptExport {
    // The website's lane palette (site/app.js SPK_COLORS), keyed by lane
    // number so the HTML export matches what the browser demo produces.
    private static let speakerHexes = ["#34d399", "#fbbf24", "#93c5fd", "#f9a8d4"]

    private static func hex(for speaker: String?) -> String {
        guard let speaker,
            let lane = speaker.split(separator: "_").last.flatMap({ Int($0) })
        else { return "#94a3b8" }
        return speakerHexes[lane % speakerHexes.count]
    }

    static func content(
        _ format: TranscriptFormat, from result: Transcription, context: ExportContext
    ) -> String {
        switch format {
        case .html: html(from: result, context: context)
        case .markdown: markdown(from: result, context: context)
        case .text: text(from: result, context: context)
        case .srt: srt(from: result, context: context)
        case .webVTT: captions(from: result, context: context, webVTT: true)
        case .json: json(from: result, context: context)
        }
    }

    // ── Plain text ─────────────────────────────────────────────────────────

    static func text(from result: Transcription, context: ExportContext) -> String {
        let body: String
        if !result.speakerSegments.isEmpty {
            body = result.speakerSegments.map { run in
                "[\(context.display(run.speaker))] \(run.text)"
            }
            .joined(separator: "\n\n")
        } else {
            body = result.transcript
        }
        let notices = [result.interruptionReason.map { "Partial transcript — \($0)" },
                       gapNotice(result, context: context)].compactMap { $0 }
        return (notices + [body]).filter { !$0.isEmpty }.joined(separator: "\n\n")
    }

    // ── GitHub-flavored Markdown (mirrors site/app.js exportMd) ────────────

    static func markdown(from result: Transcription, context: ExportContext) -> String {
        var lines: [String] = [
            "# Transcript — \(context.sourceName)",
            "",
            "- Engine: franken_whisper on-device (\(context.asrModel.label))",
            String(
                format: "- Audio: %.1f s · %@%@ in %.1f s on device",
                result.audioSec,
                context.taskDescription,
                result.speakerSegments.isEmpty ? "" : " + diarized",
                context.wallSeconds),
        ]
        if let reason = result.interruptionReason {
            lines.append("- **Partial transcript** — \(reason)")
        }
        if !context.names.isEmpty {
            let assigned = context.names.sorted { $0.key < $1.key }
                .map { "\($0.key) = \($0.value)" }
                .joined(separator: ", ")
            lines.append(
                "- Speaker names were assigned to detected voices in order of first appearance (\(assigned))"
            )
        }
        if let notice = gapNotice(result, context: context) {
            lines.append("- **Warning: \(notice)**")
        }
        if let reason = result.diarizationError {
            lines.append("- **Warning: diarization unavailable — \(reason)**")
        }
        lines.append("")

        if !result.speakerSegments.isEmpty {
            for run in result.speakerSegments {
                lines.append(
                    "**[\(span(run.startSec, run.endSec))] \(context.display(run.speaker)):** "
                        + run.text.trimmingCharacters(in: .whitespaces))
                lines.append("")
            }
        } else {
            for segment in result.segments {
                let text = segment.text.trimmingCharacters(in: .whitespaces)
                if text.isEmpty { continue }
                lines.append("**[\(span(segment.startSec, segment.endSec))]** \(text)")
                lines.append("")
            }
        }
        return lines.joined(separator: "\n")
    }

    // ── Self-contained HTML (mirrors site/app.js exportHtml) ───────────────

    static func html(from result: Transcription, context: ExportContext) -> String {
        let rows: String
        if !result.speakerSegments.isEmpty {
            rows = result.speakerSegments.map { run in
                let color = hex(for: run.speaker)
                return "      <div class=\"seg\"><span class=\"t\">\(span(run.startSec, run.endSec))</span> "
                    + "<span class=\"spk\" style=\"color:\(color);border-color:\(color)66\">"
                    + "\(escape(context.display(run.speaker)))</span> "
                    + escape(run.text.trimmingCharacters(in: .whitespaces)) + "</div>"
            }
            .joined(separator: "\n")
        } else {
            rows = result.segments.compactMap { segment in
                let text = segment.text.trimmingCharacters(in: .whitespaces)
                if text.isEmpty { return nil }
                return "      <div class=\"seg\"><span class=\"t\">\(span(segment.startSec, segment.endSec))</span> "
                    + escape(text) + "</div>"
            }
            .joined(separator: "\n")
        }
        let warning = gapNotice(result, context: context).map {
            "<div class=\"warn\">⚠ \(escape($0))</div>"
        } ?? ""
        let partialWarning = result.interruptionReason.map {
            "<div class=\"warn\">Partial transcript — \(escape($0))</div>"
        } ?? ""
        let meta = String(
            format: "franken_whisper on-device (%@) · %.1f s of audio · %@ locally in %.1f s",
            context.asrModel.label, result.audioSec, context.taskDescription, context.wallSeconds)
        return """
            <!doctype html>
            <html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
            <title>Transcript — \(escape(context.sourceName))</title>
            <style>
              body{margin:0;background:#060b09;color:#d6e5dd;font:16px/1.75 ui-sans-serif,system-ui,sans-serif;padding:3rem 1.5rem}
              main{max-width:46rem;margin:0 auto}
              h1{font-size:1.3rem;color:#a7f3d0}
              .meta{color:#7d8f86;font-size:.85rem;margin-bottom:2rem}
              .warn{color:#fbbf24;font-size:.85rem;margin-bottom:1rem}
              .seg{margin:.6rem 0}
              .t{color:#5f7a6e;font-family:ui-monospace,monospace;font-size:.75rem;margin-right:.5rem}
              .spk{font-family:ui-monospace,monospace;font-size:.72rem;font-weight:800;border:1px solid;border-radius:999px;padding:.08rem .5rem;margin-right:.5rem}
            </style></head><body><main>
              <h1>Transcript — \(escape(context.sourceName))</h1>
              <div class="meta">\(meta)</div>
              \(partialWarning)
              \(warning)
            \(rows)
            </main></body></html>
            """
    }

    // ── SRT and WebVTT ──────────────────────────────────────────────────────

    static func srt(from result: Transcription, context: ExportContext) -> String {
        captions(from: result, context: context, webVTT: false)
    }

    private struct CaptionCue {
        let start: Int64
        let end: Int64
        let text: String
    }

    private static func captions(
        from result: Transcription, context: ExportContext, webVTT: Bool
    ) -> String {
        // The FFI already restores leading silence on both complete and
        // recovered segments. Only shift from extracted audio to source video.
        var cues: [CaptionCue] = []
        func append(start: Double?, end: Double?, text: String, speaker: String?) {
            guard let (from, to) = mediaRange(start, end, context: context) else { return }
            let body = captionText(text)
            guard !body.isEmpty else { return }
            let label = speaker.map { "[" + captionText(context.display($0)) + "] " } ?? ""
            cues.append(CaptionCue(start: from, end: to, text: label + body))
        }

        if result.speakerSegments.isEmpty {
            for segment in result.segments {
                append(start: segment.startSec, end: segment.endSec, text: segment.text, speaker: segment.speaker)
            }
        } else {
            // A display run can span a long monologue. Keep individual caption
            // times when the whole run matches consecutive decoder segments.
            // A word-aligned change *inside* a segment must use its real run.
            var firstSegmentAt: [Double: Int] = [:]
            for (index, segment) in result.segments.enumerated() {
                if let start = segment.startSec, start.isFinite, firstSegmentAt[start] == nil {
                    firstSegmentAt[start] = index
                }
            }
            for run in result.speakerSegments {
                if let group = decoderSegments(for: run, in: result.segments, firstSegmentAt: firstSegmentAt) {
                    for segment in group {
                        append(start: segment.startSec, end: segment.endSec, text: segment.text, speaker: run.speaker)
                    }
                    continue
                }
                append(start: run.startSec, end: run.endSec, text: run.text, speaker: run.speaker)
            }
        }
        let separator = webVTT ? "." : ","
        var output = webVTT ? "WEBVTT\n\n" : ""
        for (index, cue) in cues.sorted(by: { $0.start < $1.start }).enumerated() {
            output += "\(index + 1)\n\(timestamp(cue.start, separator)) --> \(timestamp(cue.end, separator))\n\(cue.text)\n\n"
        }
        return output
    }

    private static func decoderSegments(
        for run: SpeakerRun, in segments: [TranscriptSegment], firstSegmentAt: [Double: Int]
    ) -> ArraySlice<TranscriptSegment>? {
        guard let start = run.startSec, let end = run.endSec, let first = firstSegmentAt[start],
              run.segmentCount > 1, run.segmentCount <= segments.count - first else { return nil }
        let group = segments[first..<(first + run.segmentCount)]
        guard group.last?.endSec == end, group.allSatisfy({ segment in
            guard let from = segment.startSec, let to = segment.endSec else { return false }
            return from >= start && to > from && to <= end
        }), captionText(group.map(\.text).joined(separator: " ")) == captionText(run.text) else { return nil }
        return group
    }

    private static func captionText(_ text: String) -> String {
        // Embedded blank lines end cues, and markup-capable players parse angle brackets.
        escape(text.split(whereSeparator: \.isWhitespace).joined(separator: " "))
    }

    // ── JSON ───────────────────────────────────────────────────────────────

    /// The full structured result — segments, speaker runs, turns, and the
    /// DTW word timings when they were requested — in the engine's own
    /// snake_case key style. This is the only export that carries `words`.
    static func json(from result: Transcription, context: ExportContext? = nil) -> String {
        var result = result
        if let context {
            result.asrModel = context.asrModel.label
            result.asrModelSha256 = context.asrModel.sha256
            result.translatedToEnglish = context.translatedToEnglish
            if context.videoDuration != nil || context.audioTimelineOffset != 0 {
                result.sourceVideoAudioOffsetSec = context.audioTimelineOffset
            }
        }
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(result) else { return "{}" }
        return String(decoding: data, as: UTF8.self)
    }

    // ── Formatting helpers ─────────────────────────────────────────────────

    private static func escape(_ text: String) -> String {
        text.replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
    }

    /// Native ranges already include leading silence. Apply the audio track's
    /// presentation offset once and clip to the source video's visible span.
    private static func mediaRange(
        _ start: Double?, _ end: Double?, context: ExportContext
    ) -> (Int64, Int64)? {
        guard let start, let end, start.isFinite, end.isFinite,
              start >= 0, end > start, context.audioTimelineOffset.isFinite else { return nil }
        let lower = max(0, start + context.audioTimelineOffset)
        let upper = min(end + context.audioTimelineOffset, context.videoDuration ?? .infinity)
        guard upper > lower, let from = Int64(exactly: (lower * 1000).rounded()),
              let to = Int64(exactly: (upper * 1000).rounded()), from < Int64.max else { return nil }
        if let duration = context.videoDuration, Double(from) >= (duration * 1000).rounded() { return nil }
        return (from, max(from + 1, to))
    }

    static func gapNotice(_ result: Transcription, context: ExportContext) -> String? {
        guard result.droppedWindows > 0 else { return nil }
        let summary = result.droppedWindows == 1 ? "1 window produced no transcript." :
            "\(result.droppedWindows) windows produced no transcript."
        let ranges = (result.droppedWindowDetails ?? []).compactMap { gap -> String? in
            guard let (from, to) = mediaRange(gap.startSec, gap.endSec, context: context) else { return nil }
            return timestamp(from, ".") + "–" + timestamp(to, ".")
        }
        return ranges.isEmpty ? summary : summary + " Review " + ranges.joined(separator: ", ") + "."
    }

    private static func clock(_ seconds: Double?) -> String {
        guard let seconds else { return "—" }
        let clamped = max(0, Int(seconds.rounded()))
        return String(format: "%d:%02d", clamped / 60, clamped % 60)
    }

    private static func span(_ start: Double?, _ end: Double?) -> String {
        "\(clock(start))–\(clock(end))"
    }

    private static func timestamp(_ milliseconds: Int64, _ separator: String) -> String {
        String(format: "%02lld:%02lld:%02lld", milliseconds / 3_600_000,
               milliseconds / 60_000 % 60, milliseconds / 1000 % 60)
            + separator + String(format: "%03lld", milliseconds % 1000)
    }
}

/// Capture the selected run and its speaker labels when a transfer is requested.
/// SwiftUI can construct these values while laying out the results; serialize
/// the transcript only when the share destination or save dialog requests it.
struct TranscriptFile: Transferable {
    let result: Transcription
    let context: ExportContext
    let format: TranscriptFormat

    var suggestedFilename: String {
        let component = (context.sourceName as NSString).lastPathComponent as NSString
        let separators = CharacterSet.controlCharacters.union(CharacterSet(charactersIn: "/:\\"))
        let cleaned = component.deletingPathExtension.components(separatedBy: separators)
            .filter { !$0.isEmpty }.joined(separator: "-")
            .trimmingCharacters(in: .whitespacesAndNewlines.union(CharacterSet(charactersIn: ".")))
        // Stay below the filesystem component limit, including multibyte names.
        var stem = ""
        var bytes = 0
        for character in cleaned {
            let length = String(character).utf8.count
            guard bytes + length <= 160 else { break }
            stem.append(character)
            bytes += length
        }
        if stem.isEmpty { stem = "FrankenWhisper" }
        let suffix = result.isPartial ? "-partial-transcript" : "-transcript"
        return stem + suffix + "." + format.fileExtension
    }

    var data: Data {
        Data(TranscriptExport.content(format, from: result, context: context).utf8)
    }

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(exportedContentType: .html) { try write($0) }
            .exportingCondition { $0.format == .html }
        FileRepresentation(exportedContentType: TranscriptFormat.markdown.contentType) { try write($0) }
            .exportingCondition { $0.format == .markdown }
        FileRepresentation(exportedContentType: TranscriptFormat.srt.contentType) { try write($0) }
            .exportingCondition { $0.format == .srt }
        FileRepresentation(exportedContentType: TranscriptFormat.webVTT.contentType) { try write($0) }
            .exportingCondition { $0.format == .webVTT }
        FileRepresentation(exportedContentType: .json) { try write($0) }
            .exportingCondition { $0.format == .json }
        FileRepresentation(exportedContentType: .plainText) { try write($0) }
    }

    private static func write(_ file: TranscriptFile) throws -> SentTransferredFile {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        do {
            let url = directory.appendingPathComponent(file.suggestedFilename)
            try file.data.write(to: url, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
            return SentTransferredFile(url)
        } catch {
            try? FileManager.default.removeItem(at: directory)
            throw error
        }
    }
}
