import Foundation
import XCTest

final class TranslationParityTests: XCTestCase {
    func testRunOptionsCarriesTranslateTaskAcrossTheSwiftBoundary() throws {
        let options = RunOptions(
            language: "es",
            initialPrompt: nil,
            translate: true,
            diarize: false,
            wordTimestamps: false
        )
        let data = try XCTUnwrap(options.json.data(using: .utf8))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )

        XCTAssertEqual(object["language"] as? String, "es")
        XCTAssertEqual(object["translate"] as? Bool, true)
    }

    func testDefaultTaskRemainsSourceLanguageTranscription() throws {
        let data = try XCTUnwrap(RunOptions(language: nil, initialPrompt: nil).json.data(using: .utf8))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )

        XCTAssertEqual(object["translate"] as? Bool, false)
    }

    func testCarefulDecodeModeReachesTheExistingBeamSearchABI() throws {
        let options = RunOptions(
            language: nil,
            initialPrompt: nil,
            beamSize: DecodeMode.careful.beamSize
        )
        let data = try XCTUnwrap(options.json.data(using: .utf8))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )

        XCTAssertEqual(object["beam_size"] as? Int, 5)
    }

    func testFastDecodeModePreservesGreedyDefaultByOmission() throws {
        let options = RunOptions(
            language: nil,
            initialPrompt: nil,
            beamSize: DecodeMode.fast.beamSize
        )
        let data = try XCTUnwrap(options.json.data(using: .utf8))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )

        XCTAssertNil(object["beam_size"])
    }

    func testContextPromptAugmentsSpeakerNamesAndIsBounded() {
        let context = String(repeating: "cardiomyopathy ", count: 100)
        let prompt = TranscriptionPrompt.combined(
            speakerNames: ["Dr. Sarah Chen", "Jeff Emanuel"],
            context: context
        )

        XCTAssertTrue(prompt?.hasPrefix("Speakers: Dr. Sarah Chen, Jeff Emanuel. Context: ") == true)
        XCTAssertEqual(prompt?.count, TranscriptionPrompt.maxContextCharacters)
        XCTAssertNil(TranscriptionPrompt.combined(speakerNames: [], context: "  \n "))
    }

    func testHumanReadableExportsLabelTranslatedOutput() {
        let result = Transcription(
            language: "es",
            segments: [
                TranscriptSegment(
                    startSec: 0,
                    endSec: 1,
                    text: "Hello from Madrid.",
                    speaker: nil,
                    confidence: 0.98
                )
            ],
            turns: [],
            speakerSegments: [],
            words: nil,
            droppedWindows: 0,
            audioSec: 1,
            skippedLeadingSec: 0,
            diarizationError: nil
        )
        let context = ExportContext(
            sourceName: "spanish.wav",
            wallSeconds: 0.5,
            names: [:],
            translatedToEnglish: true
        )

        XCTAssertTrue(TranscriptExport.markdown(from: result, context: context).contains("translated to English"))
        XCTAssertTrue(TranscriptExport.html(from: result, context: context).contains("translated to English"))

        let transcriptionContext = ExportContext(
            sourceName: "spanish.wav",
            wallSeconds: 0.5,
            names: [:],
            translatedToEnglish: false
        )
        XCTAssertTrue(
            TranscriptExport.markdown(from: result, context: transcriptionContext)
                .contains("· transcribed in")
        )
        XCTAssertTrue(
            TranscriptExport.html(from: result, context: transcriptionContext)
                .contains("· transcribed locally")
        )
    }
}

final class TranscriptRecoveryTests: XCTestCase {
    func testRecoveryPreservesCompletedWindowsAndRestoresOriginalMediaTimesOnce() throws {
        let recovery = BatchTranscriptRecovery()
        let first = TranscriptSegment(startSec: 0.5, endSec: 2, text: "  hello 👋",
                                      speaker: nil, confidence: 0.9)
        let second = TranscriptSegment(startSec: 30, endSec: 32, text: "welcome back",
                                       speaker: nil, confidence: 0.8)
        recovery.append([first])
        recovery.append([second])

        let partial = try XCTUnwrap(recovery.recover(
            language: "en", audioSeconds: 120, skippedLeadingSeconds: 7,
            reason: "Stopped by the user."))
        XCTAssertEqual(partial.segments.map(\.text), [first.text, second.text])
        XCTAssertEqual(partial.segments.map(\.startSec), [7.5, 37])
        XCTAssertEqual(partial.segments.map(\.endSec), [9, 39])
        XCTAssertEqual(partial.segments.map(\.confidence), [0.9, 0.8])
        XCTAssertEqual(partial.audioSec, 120)
        XCTAssertTrue(partial.isPartial)
        XCTAssertTrue(partial.turns.isEmpty)
        XCTAssertTrue(partial.speakerSegments.isEmpty)
        XCTAssertNil(partial.words)
        XCTAssertEqual(partial.droppedWindows, 0)
        XCTAssertEqual(recovery.recover(language: nil, audioSeconds: 120,
                                        skippedLeadingSeconds: 7, reason: "Stopped")?.segments,
                       partial.segments)
    }

    func testRecoveryRequiresCompletedSpeechAndPreservesMissingTimestamps() throws {
        let recovery = BatchTranscriptRecovery()
        XCTAssertNil(recovery.recover(language: nil, audioSeconds: 30,
                                      skippedLeadingSeconds: 0, reason: "Stopped"))
        recovery.append([TranscriptSegment(startSec: nil, endSec: nil, text: "\n ",
                                           speaker: nil, confidence: nil)])
        XCTAssertNil(recovery.recover(language: nil, audioSeconds: 30,
                                      skippedLeadingSeconds: 0, reason: "Stopped"))
        recovery.append([TranscriptSegment(startSec: nil, endSec: nil, text: "saved speech",
                                           speaker: nil, confidence: nil)])
        let partial = try XCTUnwrap(recovery.recover(
            language: nil, audioSeconds: 30, skippedLeadingSeconds: 5, reason: "Stopped"))
        XCTAssertNil(partial.language)
        XCTAssertNil(partial.segments.last?.startSec)
        XCTAssertNil(partial.segments.last?.endSec)
        XCTAssertEqual(partial.transcript, "saved speech")
    }

    func testNativeJSONWithoutInterruptionStillDecodesAsComplete() throws {
        let data = Data("""
            {"language":"en","segments":[],"turns":[],"speaker_segments":[],
             "dropped_windows":0,"audio_sec":30,"skipped_leading_sec":2}
            """.utf8)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let result = try decoder.decode(Transcription.self, from: data)
        XCTAssertFalse(result.isPartial)
        XCTAssertNil(result.interruptionReason)
        let exported = try XCTUnwrap(TranscriptExport.json(from: result).data(using: .utf8))
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: exported) as? [String: Any])
        XCTAssertNil(object["interruption_reason"])
    }

    func testRecoveredExportsCarryExplicitPartialOutcomeWithoutInventingSubtitleWords() throws {
        let recovery = BatchTranscriptRecovery()
        recovery.append([TranscriptSegment(startSec: 0, endSec: 2, text: "saved speech",
                                           speaker: nil, confidence: nil)])
        let reason = "Decode stopped <unexpectedly> & needs retry."
        let partial = try XCTUnwrap(recovery.recover(
            language: "es", audioSeconds: 30, skippedLeadingSeconds: 7, reason: reason))
        let context = ExportContext(sourceName: "meeting.wav", wallSeconds: 3,
                                    names: [:], translatedToEnglish: true)
        let markdown = TranscriptExport.markdown(from: partial, context: context)
        XCTAssertTrue(markdown.contains("Partial transcript"))
        XCTAssertTrue(markdown.contains(reason))
        XCTAssertTrue(markdown.contains("translated to English"))
        XCTAssertTrue(TranscriptExport.text(from: partial, context: context).hasPrefix("Partial transcript"))
        XCTAssertTrue(TranscriptExport.html(from: partial, context: context)
            .contains("Decode stopped &lt;unexpectedly&gt; &amp; needs retry."))
        XCTAssertEqual(TranscriptExport.srt(from: partial, context: context),
                       "1\n00:00:07,000 --> 00:00:09,000\nsaved speech\n\n")

        let data = try XCTUnwrap(TranscriptExport.json(from: partial).data(using: .utf8))
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let restored = try decoder.decode(Transcription.self, from: data)
        XCTAssertEqual(restored.interruptionReason, reason)
        XCTAssertEqual(restored.segments, partial.segments)
        var completed = partial
        completed.interruptionReason = nil
        XCTAssertEqual(TranscriptExport.text(from: completed, context: context), "saved speech")
    }

    func testFileExportKeepsTheChosenFormatAndPartialSourceName() throws {
        let recovery = BatchTranscriptRecovery()
        recovery.append([TranscriptSegment(startSec: 0, endSec: 1, text: "saved speech",
                                           speaker: nil, confidence: nil)])
        let partial = try XCTUnwrap(recovery.recover(
            language: "en", audioSeconds: 10, skippedLeadingSeconds: 2, reason: "Stopped"))
        let context = ExportContext(sourceName: "imports/team:meeting.wav", wallSeconds: 4,
                                    names: [:], translatedToEnglish: false)
        for format in TranscriptFormat.allCases {
            let file = TranscriptFile(result: partial, context: context, format: format)
            XCTAssertEqual(file.suggestedFilename, "team-meeting-partial-transcript." + format.fileExtension)
            XCTAssertEqual(String(decoding: file.data, as: UTF8.self),
                           TranscriptExport.content(format, from: partial, context: context))
        }
        var complete = partial
        complete.interruptionReason = nil
        var edited = context
        edited.sourceName = String(repeating: "語", count: 200) + ".m4a"
        let completeFile = TranscriptFile(result: complete, context: edited, format: .srt)
        XCTAssertLessThan(completeFile.suggestedFilename.utf8.count, 255)
        XCTAssertTrue(completeFile.suggestedFilename.hasSuffix("-transcript.srt"))
        XCTAssertFalse(completeFile.suggestedFilename.contains("partial"))
    }

    func testRecoverySnapshotDoesNotDependOnMainActorCallbackDelivery() throws {
        let recovery = BatchTranscriptRecovery()
        let callbacksFinished = DispatchGroup()
        for index in 0..<32 {
            callbacksFinished.enter()
            DispatchQueue.global().async {
                recovery.append([TranscriptSegment(
                    startSec: Double(index), endSec: Double(index + 1),
                    text: "window \(index)", speaker: nil, confidence: nil)])
                callbacksFinished.leave()
            }
        }
        XCTAssertEqual(callbacksFinished.wait(timeout: .now() + 5), .success)
        let result = try XCTUnwrap(recovery.recover(
            language: nil, audioSeconds: 40, skippedLeadingSeconds: 0, reason: "Stopped"))
        XCTAssertEqual(result.segments.count, 32)
        XCTAssertEqual(Set(result.segments.map(\.text)).count, 32)
    }
}
