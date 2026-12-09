import Foundation
import XCTest

final class TranslationParityTests: XCTestCase {
    func testDomainVocabularyReachesBatchAndBothLivePhasesSeparatelyFromThePrompt() throws {
        let vocabulary = try XCTUnwrap(DomainVocabulary.parse("ACME, Inc.\r\n  東京駅  \n\n", bias: 3.5))
        let batch = RunOptions(initialPrompt: "context", customVocab: vocabulary)
        let preview = LiveDecodeOptions(initialPrompt: "context", endOfUtterance: false, customVocab: vocabulary)
        let endpoint = LiveDecodeOptions(initialPrompt: "context", endOfUtterance: true, customVocab: vocabulary)
        for json in [batch.json, preview.json, endpoint.json] {
            let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
            let config = try XCTUnwrap(object["custom_vocab"] as? [String: Any])
            XCTAssertEqual(config["phrases"] as? [String], ["ACME, Inc.", "東京駅"])
            XCTAssertEqual(config["bias"] as? Double, 3.5)
            XCTAssertEqual(object["initial_prompt"] as? String, "context")
        }
        for json in [RunOptions().json, LiveDecodeOptions(endOfUtterance: true).json] {
            let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
            XCTAssertNil(object["custom_vocab"])
        }
    }

    func testDomainVocabularyValidatesUtf8LimitsBeforeCapture() throws {
        XCTAssertNil(try DomainVocabulary.parse(" \r\n ", bias: 2))
        let largest = String(repeating: "é", count: 128)
        XCTAssertNotNil(try DomainVocabulary.parse(largest, bias: 0))
        for invalid in [largest + "a", "ab\tcd", String(repeating: "name\n", count: 513),
                        String(repeating: " ", count: 65_537)] {
            XCTAssertThrowsError(try DomainVocabulary.parse(invalid, bias: 2))
        }
        for invalid in [Double.nan, .infinity, -1, 5.1] {
            XCTAssertThrowsError(try DomainVocabulary.parse("FrankenWhisper", bias: invalid))
        }
    }

    func testRunOptionsCarriesTranslateTaskAcrossTheSwiftBoundary() throws {
        let options = RunOptions(
            language: "es",
            initialPrompt: nil,
            translate: true,
            translationModelPath: "/models/ggml-tiny.bin",
            diarize: false,
            wordTimestamps: false
        )
        let data = try XCTUnwrap(options.json.data(using: .utf8))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )

        XCTAssertEqual(object["language"] as? String, "es")
        XCTAssertEqual(object["translate"] as? Bool, true)
        XCTAssertEqual(object["translation_model_path"] as? String, "/models/ggml-tiny.bin")
    }

    func testDefaultTaskRemainsSourceLanguageTranscription() throws {
        let data = try XCTUnwrap(RunOptions(language: nil, initialPrompt: nil).json.data(using: .utf8))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )

        XCTAssertEqual(object["translate"] as? Bool, false)
        XCTAssertNil(object["translation_model_path"])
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

    func testHumanReadableExportsLabelTranslatedOutput() throws {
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

        for format in [TranscriptFormat.markdown, .html] {
            let text = TranscriptExport.content(format, from: result, context: context)
            XCTAssertTrue(text.contains(ModelManifest.tiny.label))
            XCTAssertFalse(text.contains(ModelManifest.whisper.label))
        }
        let json = TranscriptExport.content(.json, from: result, context: context)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        XCTAssertEqual(object["asr_model_sha256"] as? String, ModelManifest.tiny.sha256)
        XCTAssertEqual(object["translated_to_english"] as? Bool, true)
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

    func testDroppedWindowEvidenceUsesSourceTimeAndSurvivesStructuredExport() throws {
        let data = Data("""
            {"segments":[],"turns":[],"speaker_segments":[],"dropped_windows":2,
             "audio_sec":36,"skipped_leading_sec":10,"dropped_window_details":[
              {"start_sec":10,"end_sec":30,"reason":"window_emitted_no_text","retried":true},
              {"start_sec":32,"end_sec":36,"reason":"window_closed_no_timestamp","retried":false}]}
            """.utf8)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let result = try decoder.decode(Transcription.self, from: data)
        let context = ExportContext(sourceName: "edited.mov", wallSeconds: 2, names: [:],
                                    translatedToEnglish: false, audioTimelineOffset: -12, videoDuration: 22)
        let ranges = "00:00:00.000–00:00:18.000, 00:00:20.000–00:00:22.000"
        XCTAssertTrue(TranscriptExport.markdown(from: result, context: context).contains(ranges))
        XCTAssertTrue(TranscriptExport.text(from: result, context: context).contains(ranges))
        XCTAssertTrue(TranscriptExport.html(from: result, context: context).contains(ranges))
        let json = TranscriptExport.json(from: result, context: context)
        let restored = try decoder.decode(Transcription.self, from: Data(json.utf8))
        XCTAssertEqual(restored.droppedWindowDetails, result.droppedWindowDetails)
        XCTAssertEqual(restored.sourceVideoAudioOffsetSec, -12)
        XCTAssertEqual(TranscriptExport.srt(from: result, context: context), "")
        var legacy = result
        legacy.droppedWindowDetails = nil
        XCTAssertEqual(TranscriptExport.gapNotice(legacy, context: context), "2 windows produced no transcript.")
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

    func testVideoCaptionExportsUseTheOriginalTrackTimelineAndSpeakerTurns() throws {
        var result = Transcription(
            language: "en",
            segments: [TranscriptSegment(startSec: 2, endSec: 4, text: "Yes. Why?",
                                         speaker: "A", confidence: nil)],
            turns: [], speakerSegments: [
                SpeakerRun(startSec: 2, endSec: 3.125, speaker: "A", text: "Yes.",
                           segmentCount: 1, speakerConfidence: nil),
                SpeakerRun(startSec: 3.125, endSec: 4, speaker: "B", text: "Why?\n\n<really> & →",
                           segmentCount: 1, speakerConfidence: nil)
            ], words: nil, droppedWindows: 0, audioSec: 5, skippedLeadingSec: 2)
        let context = ExportContext(sourceName: "interview.mov", wallSeconds: 1,
                                    names: ["A": "Ann", "B": "Bo\n\nB"],
                                    translatedToEnglish: false, audioTimelineOffset: 1.25,
                                    videoDuration: 5)
        let srt = "1\n00:00:03,250 --> 00:00:04,375\n[Ann] Yes.\n\n"
            + "2\n00:00:04,375 --> 00:00:05,000\n[Bo B] Why? &lt;really&gt; &amp; →\n\n"
        XCTAssertEqual(TranscriptExport.content(.srt, from: result, context: context), srt)
        let file = TranscriptFile(result: result, context: context, format: .webVTT)
        XCTAssertEqual(file.suggestedFilename, "interview-transcript.vtt")
        XCTAssertEqual(String(decoding: file.data, as: UTF8.self),
                       "WEBVTT\n\n" + srt.replacingOccurrences(of: ",", with: "."))

        // Completed decoder segments already contain the native silence offset.
        // A partial run has no final diarization or additional unseen words.
        result.speakerSegments = []
        result.segments[0].speaker = nil
        result.interruptionReason = "Stopped"
        let partial = TranscriptFile(result: result, context: context, format: .webVTT)
        XCTAssertEqual(partial.suggestedFilename, "interview-partial-transcript.vtt")
        XCTAssertEqual(String(decoding: partial.data, as: UTF8.self),
                       "WEBVTT\n\n1\n00:00:03.250 --> 00:00:05.000\nYes. Why?\n\n")
    }

    func testCaptionExportClipsNegativeTrackStartsAndSkipsUnusableCues() {
        func segment(_ start: Double?, _ end: Double?, _ text: String) -> TranscriptSegment {
            TranscriptSegment(startSec: start, endSec: end, text: text, speaker: nil, confidence: nil)
        }
        let result = Transcription(language: "en", segments: [
            segment(2.1264, 2.12649, "brief"), segment(0.8, 1.4, "crosses zero"),
            segment(0, 0.4, "before picture"), segment(3, 4, "after picture"),
            segment(nil, 2, "untimed"), segment(.nan, 2, "invalid start"),
            segment(1, .infinity, "invalid end"), segment(2, 1, "backwards"), segment(1, 2, "\n ")
        ], turns: [], speakerSegments: [], words: nil, droppedWindows: 0,
           audioSec: 4, skippedLeadingSec: 0)
        let context = ExportContext(sourceName: "edit.mov", wallSeconds: 0, names: [:],
                                    translatedToEnglish: false, audioTimelineOffset: -1,
                                    videoDuration: 2)
        XCTAssertEqual(TranscriptExport.content(.webVTT, from: result, context: context),
                       "WEBVTT\n\n1\n00:00:00.000 --> 00:00:00.400\ncrosses zero\n\n"
                        + "2\n00:00:01.126 --> 00:00:01.127\nbrief\n\n")
    }

    func testJoinedSpeakerRunKeepsIndividualDecoderCaptionTimes() {
        let result = Transcription(language: "en", segments: [
            TranscriptSegment(startSec: 0, endSec: 1, text: "One.", speaker: "A", confidence: nil),
            TranscriptSegment(startSec: 3, endSec: 4, text: "Two.", speaker: "A", confidence: nil)
        ], turns: [], speakerSegments: [
            SpeakerRun(startSec: 0, endSec: 4, speaker: "A", text: "One. Two.",
                       segmentCount: 2, speakerConfidence: nil)
        ], words: nil, droppedWindows: 0, audioSec: 4, skippedLeadingSec: 0)
        let context = ExportContext(sourceName: "talk.wav", wallSeconds: 0, names: ["A": "Sam"],
                                    translatedToEnglish: false)
        XCTAssertEqual(TranscriptExport.content(.srt, from: result, context: context),
                       "1\n00:00:00,000 --> 00:00:01,000\n[Sam] One.\n\n"
                        + "2\n00:00:03,000 --> 00:00:04,000\n[Sam] Two.\n\n")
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
