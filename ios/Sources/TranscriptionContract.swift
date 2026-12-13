import Foundation

// Values shared by the Swift UI, transcript exporters, tests, and the
// `fw_run_prepared` JSON boundary documented in fw_ios.h.

struct TranscriptSegment: Codable, Identifiable, Hashable {
    var startSec: Double?
    var endSec: Double?
    var text: String
    var speaker: String?
    var confidence: Double?
    var id: String { "\(startSec ?? -1)-\(endSec ?? -1)-\(text)" }
}

struct SpeakerRun: Codable, Identifiable, Hashable {
    var startSec: Double?
    var endSec: Double?
    var speaker: String?
    var text: String
    var segmentCount: Int
    var speakerConfidence: Double?
    var id: String { "\(startSec ?? -1)-\(speaker ?? "?")-\(segmentCount)" }
}

struct WordTiming: Codable, Hashable, SubtitleTimingSource {
    var text: String
    var startSec: Double
    var endSec: Double
}

struct Transcription: Codable {
    var language: String?
    var segments: [TranscriptSegment]
    var turns: [Turn]
    var speakerSegments: [SpeakerRun]
    var words: [[WordTiming]]?
    var droppedWindows: Int
    /// Decoder evidence in source audio time, including any leading silence.
    /// Older saved transcripts carry only the count.
    var droppedWindowDetails: [DroppedWindow]? = nil
    var audioSec: Double
    var skippedLeadingSec: Double
    /// Set when diarization was requested but failed after a successful
    /// decode. The transcript survives without speakers and this explains why.
    var diarizationError: String?
    /// Completed decode windows recovered after a cancelled or failed batch.
    /// Absent from successful native results and older saved JSON.
    var interruptionReason: String? = nil
    /// Provenance attached when a batch is exported, including partial runs.
    var asrModel: String? = nil
    var asrModelSha256: String? = nil
    var translatedToEnglish: Bool? = nil
    var sourceVideoAudioOffsetSec: Double? = nil

    var isPartial: Bool { interruptionReason != nil }

    struct DroppedWindow: Codable, Hashable {
        var startSec: Double
        var endSec: Double
        var reason: String
        var noSpeechProb: Double?
        var avgLogprob: Double?
        var retried: Bool
    }

    struct Turn: Codable, Hashable {
        var startMs: UInt64
        var endMs: UInt64
        var speakerRef: String?
    }

    var transcript: String {
        segments.map { $0.text.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
    }
}

/// Capture completed windows synchronously on the native callback thread.
/// A run can end before its last UI task executes, so recovery uses this
/// buffer independently of the main actor's progress presentation.
final class BatchTranscriptRecovery: @unchecked Sendable {
    private let lock = NSLock()
    private var segments: [TranscriptSegment] = []

    func append(_ completed: [TranscriptSegment]) {
        lock.lock()
        segments.append(contentsOf: completed)
        lock.unlock()
    }

    func recover(
        language: String?, audioSeconds: Double, skippedLeadingSeconds: Double,
        reason: String
    ) -> Transcription? {
        lock.lock()
        let completed = segments.filter {
            !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        lock.unlock()
        guard !completed.isEmpty,
              audioSeconds.isFinite, audioSeconds >= 0,
              skippedLeadingSeconds.isFinite, skippedLeadingSeconds >= 0 else { return nil }

        let restored = completed.map { segment in
            var segment = segment
            segment.startSec = segment.startSec.map { $0 + skippedLeadingSeconds }
            segment.endSec = segment.endSec.map { $0 + skippedLeadingSeconds }
            return segment
        }
        return Transcription(
            language: language, segments: restored, turns: [], speakerSegments: [],
            words: nil, droppedWindows: 0, audioSec: audioSeconds,
            skippedLeadingSec: skippedLeadingSeconds, interruptionReason: reason)
    }
}

enum DecodeMode: String, CaseIterable, Identifiable {
    case fast
    case careful

    var id: Self { self }
    var label: String { self == .fast ? "Fast" : "Careful" }
    var beamSize: Int? { self == .careful ? 5 : nil }
}

enum TranscriptionPrompt {
    static let maxContextCharacters = 800

    static func combined(speakerNames: [String], context: String) -> String? {
        var parts: [String] = []
        if !speakerNames.isEmpty {
            parts.append("Speakers: \(speakerNames.joined(separator: ", ")).")
        }

        let trimmedContext = context.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedContext.isEmpty {
            parts.append("Context: \(trimmedContext)")
        }

        guard !parts.isEmpty else { return nil }
        return String(parts.joined(separator: " ").prefix(maxContextCharacters))
    }
}

/// The workspace keeps this list in memory. A line is one literal phrase,
/// including embedded commas. Rust validates it again for the selected model.
struct DomainVocabulary: Encodable, Equatable, Sendable {
    let phrases: [String]
    let bias: Double

    enum InputError: String, LocalizedError {
        case inputLength = "The vocabulary exceeds 64 KiB. Shorten the phrase list."
        case phraseCount = "Use at most 512 domain phrases."
        case phraseLength = "Each domain phrase must fit in 256 UTF-8 bytes."
        case controlCharacter = "Remove control characters from the domain phrases."
        case bias = "Choose a vocabulary bias between 0 and 5."

        var errorDescription: String? { rawValue }
    }

    private init(phrases: [String], bias: Double) {
        self.phrases = phrases
        self.bias = bias
    }

    static func parse(_ text: String, bias: Double) throws -> Self? {
        guard text.utf8.count <= 65_536 else { throw InputError.inputLength }
        var phrases: [String] = []
        for line in text.split(whereSeparator: \.isNewline) {
            let phrase = line.trimmingCharacters(in: .whitespaces)
            guard !phrase.isEmpty else { continue }
            guard phrases.count < 512 else { throw InputError.phraseCount }
            guard phrase.utf8.count <= 256 else { throw InputError.phraseLength }
            guard !phrase.unicodeScalars.contains(where: { $0.properties.generalCategory == .control })
            else { throw InputError.controlCharacter }
            phrases.append(phrase)
        }
        guard !phrases.isEmpty else { return nil }
        guard bias.isFinite, (0...5).contains(bias) else { throw InputError.bias }
        return Self(phrases: phrases, bias: bias)
    }
}

struct RunOptions {
    var language: String?
    var initialPrompt: String?
    var translate = false
    var translationModelPath: String?
    var diarize = false
    /// `nil` preserves the native engine's normal timestamped transcript.
    /// Live keyboard dictation sets this to false because it only needs text.
    var timestamps: Bool?
    var wordTimestamps = false
    /// `nil` keeps the engine's byte-identical greedy default. The careful
    /// UI mode sends five, matching whisper.cpp's quality-oriented default.
    var beamSize: Int?
    var customVocab: DomainVocabulary?

    var json: String {
        var object: [String: Any] = [
            "translate": translate,
            "diarize": diarize,
            "word_timestamps": wordTimestamps
        ]
        if translate, let translationModelPath {
            object["translation_model_path"] = translationModelPath
        }
        if let language, !language.isEmpty, language != "auto" {
            object["language"] = language
        }
        if let initialPrompt, !initialPrompt.trimmingCharacters(in: .whitespaces).isEmpty {
            object["initial_prompt"] = initialPrompt
        }
        if let timestamps {
            object["timestamps"] = timestamps
        }
        if let beamSize {
            object["beam_size"] = beamSize
        }
        if let customVocab {
            object["custom_vocab"] = ["phrases": customVocab.phrases, "bias": customVocab.bias] as [String: Any]
        }
        let data = (try? JSONSerialization.data(withJSONObject: object)) ?? Data("{}".utf8)
        return String(bytes: data, encoding: .utf8) ?? "{}"
    }
}
