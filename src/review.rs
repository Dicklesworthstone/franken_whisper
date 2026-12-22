//! Reuse a stored transcript while applying recording-bound speaker review actions.
//!
//! The source snapshot remains immutable. A revision reruns audio preparation
//! and diarization, preserves the completed ASR output, and becomes a new run.

use std::path::PathBuf;

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::error::{FwError, FwResult};
use crate::model::{
    BackendKind, DiarizationRequest, InputSource, ReplayEnvelope, SPEAKER_REVIEW_SCHEMA_VERSION,
    SpeakerReviewDocument, TranscribeRequest, TranscriptionResult,
};

/// Apply explicit answers or retractions without executing the stored run's ASR backend.
/// The revision is always persisted as a new run in `db_path`. No transcript
/// artifacts are overwritten; they can be exported from the resulting run.
#[derive(Debug, Clone)]
pub struct SpeakerReviewRevisionRequest {
    pub source_run_id: String,
    pub review: SpeakerReviewDocument,
    /// Replacement location of the original audio. Required for sources that
    /// originally came from stdin or a microphone; its prepared bytes must still match.
    pub input_override: Option<PathBuf>,
    pub db_path: PathBuf,
    /// Budget for this revision, independently of the earlier ASR run's budget.
    pub timeout_ms: Option<u64>,
}

/// Canonical request, result, and replay metadata read from one stored row.
/// The loader validates their relationship before returning the snapshot.
#[derive(Debug, Clone)]
pub struct StoredSpeakerReviewSource {
    pub run_id: String,
    pub request: TranscribeRequest,
    pub result: TranscriptionResult,
    pub replay: ReplayEnvelope,
    pub warnings: Vec<String>,
}

/// Stable revision failures without source paths, transcript text, or names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerReviewRevisionError {
    SourceNotFound,
    InvalidSource,
    UnsupportedSource,
    SourceMismatch,
    RecordingMismatch,
    StaleBaseline,
    InputRequired,
    InputHashUnavailable,
    NoPreviousReview,
    AsrChanged,
}

impl SpeakerReviewRevisionError {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SourceNotFound => "speaker_review.source_not_found",
            Self::InvalidSource => "speaker_review.invalid_source",
            Self::UnsupportedSource => "speaker_review.unsupported_source",
            Self::SourceMismatch => "speaker_review.source_mismatch",
            Self::RecordingMismatch => "speaker_review.recording_mismatch",
            Self::StaleBaseline => "speaker_review.stale_baseline",
            Self::InputRequired => "speaker_review.input_required",
            Self::InputHashUnavailable => "speaker_review.input_hash_unavailable",
            Self::NoPreviousReview => "speaker_review.no_previous_review",
            Self::AsrChanged => "speaker_review.asr_changed",
        }
    }

    const fn message(self) -> &'static str {
        match self {
            Self::SourceNotFound => "the selected source run does not exist",
            Self::InvalidSource => "the stored source request, result, or replay is invalid",
            Self::UnsupportedSource => {
                "speaker review requires a completed transcription with a diarization report; live sessions cannot be replayed"
            }
            Self::SourceMismatch => "the loaded source differs from the selected run",
            Self::RecordingMismatch => {
                "the review, source run, and prepared recording must identify the same audio"
            }
            Self::StaleBaseline => {
                "retained review intervals differ from the selected source; export a fresh review"
            }
            Self::InputRequired => {
                "an explicit audio file is required for a source originally read from stdin or a microphone"
            }
            Self::InputHashUnavailable => "the prepared recording could not be authenticated",
            Self::NoPreviousReview => {
                "the source run contains no previous answered review to reopen"
            }
            Self::AsrChanged => {
                "speaker review changed completed ASR text, timing, confidence, or provenance"
            }
        }
    }
}

impl std::fmt::Display for SpeakerReviewRevisionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.as_str(), self.message())
    }
}

impl std::error::Error for SpeakerReviewRevisionError {}

impl From<SpeakerReviewRevisionError> for FwError {
    fn from(error: SpeakerReviewRevisionError) -> Self {
        Self::InvalidRequest(error.to_string())
    }
}

/// Retained on the new run's event stream and in its evidence. The ASR hash is
/// the source backend's original hash, not a claim that ASR ran again.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct SpeakerReviewRevisionLineage {
    pub schema_version: &'static str,
    pub source_run_id: String,
    pub source_snapshot_sha256: String,
    pub normalized_input_sha256: String,
    pub source_asr_output_sha256: Option<String>,
    pub source_hint_document_sha256: Option<String>,
    /// Always binds the compiled interval document, including an empty one after
    /// all answers are retracted. The acoustic report itself has no hint digest
    /// when there is no current enrollment evidence.
    pub revised_hint_document_sha256: String,
    pub projection_basis: &'static str,
}

#[derive(Debug)]
pub(crate) struct PreparedSpeakerReviewRevision {
    pub request: TranscribeRequest,
    pub result: TranscriptionResult,
    pub replay: ReplayEnvelope,
    pub warnings: Vec<String>,
    pub lineage: SpeakerReviewRevisionLineage,
}

impl StoredSpeakerReviewSource {
    /// Authenticate the durable source before accepting any new answers.
    pub fn validate(&self) -> FwResult<()> {
        if self.request.backend == BackendKind::NativeListen
            || self.result.backend == BackendKind::NativeListen
            || self.replay.pcm_sha256.is_some()
            || self.replay.live_note.is_some()
            || !self.request.diarize
            || self.result.diarization.is_none()
        {
            return Err(SpeakerReviewRevisionError::UnsupportedSource.into());
        }
        let report = self.result.diarization.as_ref().expect("checked report");
        report
            .validate_against_request(&self.diarization_request(), None)
            .map_err(|_| SpeakerReviewRevisionError::InvalidSource)?;
        if self.run_id.is_empty()
            || self
                .replay
                .input_content_hash
                .as_ref()
                .is_some_and(|hash| hash != &report.normalized_input_sha256)
        {
            return Err(SpeakerReviewRevisionError::InvalidSource.into());
        }
        Ok(())
    }

    fn diarization_request(&self) -> DiarizationRequest {
        self.request
            .backend_params
            .acoustic_diarization
            .clone()
            .unwrap_or_default()
    }

    /// Reopen the questions retained by the previous explicit review, even if
    /// successful answers removed those questions from the latest report.
    /// Actions start empty so reopening never silently changes prior evidence.
    pub fn reopen_review(&self) -> FwResult<SpeakerReviewDocument> {
        self.validate()?;
        let request = self.diarization_request();
        let previous = request
            .speaker_review
            .as_ref()
            .ok_or(SpeakerReviewRevisionError::NoPreviousReview)?;
        Ok(SpeakerReviewDocument {
            schema_version: SPEAKER_REVIEW_SCHEMA_VERSION.to_owned(),
            normalized_input_sha256: previous.normalized_input_sha256.clone(),
            queries: previous.queries.clone(),
            answers: Vec::new(),
            known_intervals: request.known_intervals,
            retracted_query_ids: Vec::new(),
        })
    }

    pub(crate) fn prepare_revision(
        &self,
        options: &SpeakerReviewRevisionRequest,
    ) -> FwResult<PreparedSpeakerReviewRevision> {
        self.validate()?;
        if self.run_id != options.source_run_id {
            return Err(SpeakerReviewRevisionError::SourceMismatch.into());
        }
        let source_report = self.result.diarization.as_ref().expect("validated report");
        if options.review.normalized_input_sha256 != source_report.normalized_input_sha256 {
            return Err(SpeakerReviewRevisionError::RecordingMismatch.into());
        }
        let mut diarization = self.diarization_request();
        if options.review.known_intervals != diarization.known_intervals {
            return Err(SpeakerReviewRevisionError::StaleBaseline.into());
        }
        diarization.known_intervals = options
            .review
            .compile_intervals()
            .map_err(|error| FwError::InvalidRequest(error.to_string()))?;
        diarization.speaker_review = Some(options.review.clone());
        let snapshot = serde_json::to_vec(&(
            &self.run_id,
            &self.request,
            &self.result,
            &self.replay,
            &self.warnings,
        ))
        .map_err(|_| SpeakerReviewRevisionError::InvalidSource)?;
        let lineage = SpeakerReviewRevisionLineage {
            schema_version: "speaker-review-revision-v1",
            source_run_id: self.run_id.clone(),
            source_snapshot_sha256: crate::hex_lower(&Sha256::digest(&snapshot)),
            normalized_input_sha256: source_report.normalized_input_sha256.clone(),
            source_asr_output_sha256: self.replay.output_payload_hash.clone(),
            source_hint_document_sha256: source_report.hint_document_sha256.clone(),
            revised_hint_document_sha256: crate::model::speaker_hint_document_sha256(&diarization),
            projection_basis: "stored_segments",
        };
        let mut request = self.request.clone();
        if let Some(path) = &options.input_override {
            request.input = InputSource::File { path: path.clone() };
        } else if !matches!(request.input, InputSource::File { .. }) {
            return Err(SpeakerReviewRevisionError::InputRequired.into());
        }
        request.db_path = options.db_path.clone();
        request.timeout_ms = options.timeout_ms;
        request.persist = true;
        request.backend_params.output_formats.clear();
        request.backend_params.acoustic_diarization = Some(diarization);
        let mut result = self.result.clone();
        result.artifact_paths.clear();
        result.diarization = None;
        for segment in &mut result.segments {
            segment.speaker = None;
        }
        Ok(PreparedSpeakerReviewRevision {
            request,
            result,
            replay: self.replay.clone(),
            warnings: self.warnings.clone(),
            lineage,
        })
    }

    pub(crate) fn validate_reused_asr(&self, result: &TranscriptionResult) -> FwResult<()> {
        let same_number = |left: Option<f64>, right: Option<f64>| {
            left.map(f64::to_bits) == right.map(f64::to_bits)
        };
        let same_segments = self.result.segments.len() == result.segments.len()
            && self
                .result
                .segments
                .iter()
                .zip(&result.segments)
                .all(|(left, right)| {
                    left.text == right.text
                        && same_number(left.start_sec, right.start_sec)
                        && same_number(left.end_sec, right.end_sec)
                        && same_number(left.confidence, right.confidence)
                });
        if self.result.backend != result.backend
            || self.result.language != result.language
            || self.result.transcript != result.transcript
            || self.result.raw_output != result.raw_output
            || serde_json::to_vec(&self.result.acceleration)?
                != serde_json::to_vec(&result.acceleration)?
            || !same_segments
        {
            return Err(SpeakerReviewRevisionError::AsrChanged.into());
        }
        Ok(())
    }
}

impl PreparedSpeakerReviewRevision {
    /// Check the finalized post-separation waveform before any speaker model
    /// can run. The native diarizer rechecks its opened descriptor as well.
    pub(crate) fn validate_prepared_audio(&self, hash: Option<&str>) -> FwResult<()> {
        let hash = hash.ok_or(SpeakerReviewRevisionError::InputHashUnavailable)?;
        if hash != self.lineage.normalized_input_sha256 {
            return Err(SpeakerReviewRevisionError::RecordingMismatch.into());
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model::{
        BackendParams, DiarizationFallbackStatus, DiarizationReport,
        DiarizationSpeakerEvidenceMode, DiarizationTurn, KnownSpeakerInterval, KnownSpeakerPolicy,
        OutputFormat, SpeakerAttributionQuery, SpeakerAttributionQueryReason, SpeakerCountOutcome,
        SpeakerCountOutcomeReason, SpeakerCountOutcomeStatus, SpeakerCountRequest,
        SpeakerEvidenceReason, SpeakerEvidenceSummary, SpeakerHintDisposition,
        SpeakerHintEvidenceSummary, SpeakerProfileSummary, SpeakerQueryAnswer,
        TranscriptionSegment,
    };

    pub(crate) fn source_fixture() -> StoredSpeakerReviewSource {
        let source = StoredSpeakerReviewSource {
            run_id: "stored-source".to_owned(),
            request: TranscribeRequest {
                input: InputSource::File {
                    path: PathBuf::from("source.wav"),
                },
                backend: BackendKind::WhisperCpp,
                model: Some("unavailable-source-asr-model".to_owned()),
                language: Some("fr".to_owned()),
                translate: false,
                diarize: true,
                persist: true,
                db_path: PathBuf::from("source.sqlite3"),
                timeout_ms: Some(1234),
                backend_params: BackendParams {
                    output_formats: vec![OutputFormat::Txt, OutputFormat::JsonFull],
                    acoustic_diarization: Some(DiarizationRequest::default()),
                    ..BackendParams::default()
                },
            },
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "  Au\t café.  ".to_owned(),
                language: Some("fr".to_owned()),
                segments: vec![TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(6.0),
                    text: "Au\t café.".to_owned(),
                    speaker: Some("SPEAKER_00".to_owned()),
                    confidence: Some(0.875),
                }],
                acceleration: None,
                diarization: Some(DiarizationReport {
                    implementation: "native-sortformer-v1".to_owned(),
                    contract_version: "sortformer-diarization-v1".to_owned(),
                    feature_schema: "sortformer-activity-80ms-v1".to_owned(),
                    speaker_evidence_mode: DiarizationSpeakerEvidenceMode::SortformerActivity,
                    normalized_input_sha256: "a".repeat(64),
                    hint_document_sha256: None,
                    turns: vec![DiarizationTurn {
                        start_ms: 0,
                        end_ms: 6000,
                        speaker_ref: Some("SPEAKER_00".to_owned()),
                        speaker_confidence: Some(0.9),
                        change_confidence: None,
                        overlap_suspected: false,
                        hard_hint_attributed: false,
                    }],
                    profiles: vec![SpeakerProfileSummary {
                        speaker_ref: "SPEAKER_00".to_owned(),
                        frame_count: 75,
                        voiced_duration_ms: 6000,
                        reliability: 0.9,
                        voice_profile_count: 1,
                        channel_profile_count: 0,
                        training_accepted_count: 1,
                        training_downweighted_count: 0,
                        training_quarantined_count: 0,
                        anchored: false,
                        soft_hint_contradiction: None,
                    }],
                    hint_evidence: Vec::new(),
                    speaker_queries: Vec::new(),
                    speaker_count: SpeakerCountOutcome {
                        request: SpeakerCountRequest::Infer,
                        estimate: None,
                        status: SpeakerCountOutcomeStatus::Unresolved,
                        supported_speaker_count: 1,
                        active_speaker_refs: vec!["SPEAKER_00".to_owned()],
                        dominant_speaker_share: 1.0,
                        unknown_voiced_share: 0.0,
                        reasons: vec![SpeakerCountOutcomeReason::SpeakerCountEvidenceUnresolved],
                        speaker_evidence: vec![SpeakerEvidenceSummary {
                            speaker_ref: "SPEAKER_00".to_owned(),
                            assigned_tracklet_count: 1,
                            independent_tracklet_count: 1,
                            recurrence_episode_count: 1,
                            voiced_frame_count: 75,
                            independent_voiced_frame_count: 75,
                            voiced_duration_ms: 6000,
                            mean_assignment_confidence: 0.9,
                            profile_reliability: 0.9,
                            hard_anchored: false,
                            separated_from_supported_speakers: true,
                            reasons: vec![SpeakerEvidenceReason::SupportedByLearnedModelActivity],
                            supported: true,
                        }],
                    },
                    fallback_status: DiarizationFallbackStatus::SpeakerCountUnresolved,
                    operational_partition: None,
                    neural_representation: None,
                    speaker_segments: Vec::new(),
                    diagnostics: Vec::new(),
                }),
                raw_output: serde_json::json!({
                    "engine": "fixture-asr",
                    "projection_timeline": {
                        "schema_version": "dtw-projection-v2",
                        "unit": "seconds",
                        "interval_semantics": "half_open",
                        "timestamp_epsilon_sec": 1e-6,
                        "minimum_duration_sec": 0.001,
                        "input_engine_segments": 1,
                        "input_timed_segments": 1,
                        "canonical_units": 3,
                        "output_segments": 1,
                        "decoder_word_units": 3,
                        "interpolated_fallback_units": 0,
                        "segment_geometry_fallback_units": 0,
                        "interpolated_fallback_segments": 0,
                        "segment_geometry_fallback_segments": 0,
                        "clamped_units": 0,
                        "expanded_units": 0,
                        "fallback_reasons": [],
                        "word_aligned_safe": true,
                        "supported_provenance": [
                            "decoder_word_timestamp",
                            "segment_interpolation_fallback",
                            "segment_geometry_fallback"
                        ],
                    },
                    "diarization_word_units": {"units": 3},
                }),
                artifact_paths: vec!["source.txt".to_owned()],
            },
            replay: ReplayEnvelope {
                input_content_hash: Some("a".repeat(64)),
                backend_identity: Some("fixture-asr".to_owned()),
                backend_version: Some("fixture-v1".to_owned()),
                output_payload_hash: Some("b".repeat(64)),
                ..ReplayEnvelope::default()
            },
            warnings: vec!["source ASR warning".to_owned()],
        };
        source.validate().expect("valid source fixture");
        source
    }

    pub(crate) fn revision_options(
        source: &StoredSpeakerReviewSource,
    ) -> SpeakerReviewRevisionRequest {
        let hash = &source
            .result
            .diarization
            .as_ref()
            .unwrap()
            .normalized_input_sha256;
        let mut query = SpeakerAttributionQuery {
            query_id_sha256: String::new(),
            start_ms: 0,
            end_ms: 6000,
            reason: SpeakerAttributionQueryReason::UnknownAttribution,
            candidate_speaker_refs: Vec::new(),
            suggested_policy: KnownSpeakerPolicy::SoftEnrollment,
        };
        query.query_id_sha256 = crate::model::speaker_attribution_query_sha256(hash, &query);
        SpeakerReviewRevisionRequest {
            source_run_id: source.run_id.clone(),
            review: SpeakerReviewDocument {
                schema_version: SPEAKER_REVIEW_SCHEMA_VERSION.to_owned(),
                normalized_input_sha256: hash.clone(),
                answers: vec![SpeakerQueryAnswer {
                    query_id_sha256: query.query_id_sha256.clone(),
                    speaker_ref: "reviewed-speaker".to_owned(),
                    confidence: 0.95,
                    policy: KnownSpeakerPolicy::HardMustLink,
                }],
                queries: vec![query],
                known_intervals: source.diarization_request().known_intervals,
                retracted_query_ids: Vec::new(),
            },
            input_override: None,
            db_path: PathBuf::from("current.sqlite3"),
            timeout_ms: Some(9000),
        }
    }

    pub(crate) fn reviewed_source_fixture() -> StoredSpeakerReviewSource {
        let mut source = source_fixture();
        let mut review = revision_options(&source).review;
        review.answers[0].speaker_ref = "SPEAKER_00".to_owned();
        let mut request = source.diarization_request();
        request.known_intervals = review.compile_intervals().unwrap();
        request.speaker_review = Some(review);
        let report = source.result.diarization.as_mut().unwrap();
        report.contract_version = crate::model::SORTFORMER_SUPERVISED_CONTRACT_VERSION.to_owned();
        report.hint_document_sha256 = Some(crate::model::speaker_hint_document_sha256(&request));
        report.turns[0].speaker_confidence = Some(1.0);
        report.turns[0].hard_hint_attributed = true;
        report.profiles[0].anchored = true;
        report.speaker_count.speaker_evidence[0].hard_anchored = true;
        report.speaker_count.speaker_evidence[0]
            .reasons
            .push(SpeakerEvidenceReason::SupportedByHardHint);
        report.hint_evidence = vec![SpeakerHintEvidenceSummary {
            hint_index: 0,
            speaker_ref: "SPEAKER_00".to_owned(),
            policy: KnownSpeakerPolicy::HardMustLink,
            disposition: SpeakerHintDisposition::HardAttributed,
            usable_tracklet_count: 1,
            accepted_tracklet_count: 1,
            rejected_tracklet_count: 0,
            profile_accepted_tracklet_count: 0,
            profile_downweighted_tracklet_count: 0,
            profile_quarantined_tracklet_count: 0,
            applied_weight: 0.0,
            contradiction_score: None,
        }];
        source.request.backend_params.acoustic_diarization = Some(request);
        source.validate().expect("valid reviewed source fixture");
        source
    }

    #[test]
    fn revision_preparation_preserves_asr_and_disables_inherited_exports() {
        let source = source_fixture();
        let before =
            serde_json::to_value((&source.request, &source.result, &source.replay)).unwrap();
        let options = revision_options(&source);
        let prepared = source.prepare_revision(&options).unwrap();
        source.validate_reused_asr(&prepared.result).unwrap();
        assert!(
            prepared
                .result
                .segments
                .iter()
                .all(|segment| segment.speaker.is_none())
        );
        assert!(prepared.result.diarization.is_none());
        assert!(prepared.result.artifact_paths.is_empty());
        assert!(prepared.request.backend_params.output_formats.is_empty());
        assert_eq!(prepared.request.db_path, options.db_path);
        assert_eq!(prepared.request.timeout_ms, options.timeout_ms);
        assert!(prepared.request.persist);
        assert_eq!(prepared.request.model, source.request.model);
        assert_eq!(
            prepared.replay.backend_identity,
            source.replay.backend_identity
        );
        assert_eq!(
            prepared.replay.backend_version,
            source.replay.backend_version
        );
        assert_eq!(
            prepared.replay.output_payload_hash,
            source.replay.output_payload_hash
        );
        assert_eq!(prepared.lineage.projection_basis, "stored_segments");
        assert_eq!(prepared.lineage.source_snapshot_sha256.len(), 64);
        assert_eq!(
            prepared.lineage.source_snapshot_sha256,
            source
                .prepare_revision(&options)
                .unwrap()
                .lineage
                .source_snapshot_sha256
        );
        assert_eq!(
            serde_json::to_value((&source.request, &source.result, &source.replay)).unwrap(),
            before
        );
    }

    #[test]
    fn revision_rejects_cross_recording_stale_and_corrupt_authority() {
        let source = source_fixture();
        let mut options = revision_options(&source);
        options.review.normalized_input_sha256 = "c".repeat(64);
        assert!(
            source
                .prepare_revision(&options)
                .unwrap_err()
                .to_string()
                .contains("speaker_review.recording_mismatch")
        );
        options = revision_options(&source);
        options.source_run_id = "another-run".to_owned();
        assert!(
            source
                .prepare_revision(&options)
                .unwrap_err()
                .to_string()
                .contains("speaker_review.source_mismatch")
        );
        options = revision_options(&source);
        options.review.known_intervals.push(KnownSpeakerInterval {
            speaker_ref: "independent".to_owned(),
            start_ms: 0,
            end_ms: 100,
            confidence: 0.8,
            policy: KnownSpeakerPolicy::SoftEnrollment,
            provenance: None,
        });
        assert!(
            source
                .prepare_revision(&options)
                .unwrap_err()
                .to_string()
                .contains("speaker_review.stale_baseline")
        );

        let mut corrupted = source.clone();
        corrupted.replay.input_content_hash = Some("d".repeat(64));
        let error = corrupted.validate().unwrap_err().to_string();
        assert!(error.contains("speaker_review.invalid_source"));
        for private in [
            "source.wav",
            "SPEAKER_00",
            source.result.transcript.as_str(),
            &"d".repeat(64),
        ] {
            assert!(!error.contains(private));
        }
        corrupted = source.clone();
        corrupted
            .result
            .diarization
            .as_mut()
            .unwrap()
            .feature_schema = "unknown".to_owned();
        assert!(corrupted.validate().is_err());
        corrupted = source;
        corrupted.result.backend = BackendKind::NativeListen;
        assert!(
            corrupted
                .validate()
                .unwrap_err()
                .to_string()
                .contains("speaker_review.unsupported_source")
        );
    }

    #[test]
    fn revision_requires_explicit_audio_for_nonfile_sources_and_rechecks_prepared_bytes() {
        let mut source = source_fixture();
        source.request.input = InputSource::Stdin {
            hint_extension: Some("wav".to_owned()),
        };
        let mut options = revision_options(&source);
        assert!(
            source
                .prepare_revision(&options)
                .unwrap_err()
                .to_string()
                .contains("speaker_review.input_required")
        );
        options.input_override = Some(PathBuf::from("relocated.wav"));
        let prepared = source.prepare_revision(&options).unwrap();
        assert!(
            matches!(prepared.request.input, InputSource::File { ref path } if path == &PathBuf::from("relocated.wav"))
        );
        assert!(
            prepared
                .validate_prepared_audio(Some(&"a".repeat(64)))
                .is_ok()
        );
        assert!(
            prepared
                .validate_prepared_audio(Some(&"e".repeat(64)))
                .unwrap_err()
                .to_string()
                .contains("speaker_review.recording_mismatch")
        );
        assert!(
            prepared
                .validate_prepared_audio(None)
                .unwrap_err()
                .to_string()
                .contains("speaker_review.input_hash_unavailable")
        );
    }

    #[test]
    fn revision_asr_guard_allows_only_speaker_changes() {
        let source = source_fixture();
        let mut revised = source.result.clone();
        revised.segments[0].speaker = Some("different".to_owned());
        revised.diarization = None;
        revised.artifact_paths.clear();
        source.validate_reused_asr(&revised).unwrap();
        let mut altered = revised.clone();
        altered.transcript.push(' ');
        assert!(source.validate_reused_asr(&altered).is_err());
        altered = revised.clone();
        altered.segments[0].start_sec = Some(-0.0);
        assert!(source.validate_reused_asr(&altered).is_err());
        altered = revised.clone();
        altered.segments[0].confidence = Some(0.9);
        assert!(source.validate_reused_asr(&altered).is_err());
        altered = revised;
        altered.raw_output["engine"] = serde_json::json!("rerun");
        assert!(source.validate_reused_asr(&altered).is_err());
    }

    #[test]
    fn reopened_review_preserves_original_questions_and_current_baseline() {
        let source = reviewed_source_fixture();
        assert!(
            source
                .result
                .diarization
                .as_ref()
                .unwrap()
                .speaker_queries
                .is_empty()
        );
        let original = source.diarization_request();
        let mut reopened = source.reopen_review().unwrap();
        assert_eq!(reopened.schema_version, SPEAKER_REVIEW_SCHEMA_VERSION);
        assert_eq!(
            reopened.queries,
            original.speaker_review.as_ref().unwrap().queries
        );
        assert_eq!(reopened.known_intervals, original.known_intervals);
        assert!(reopened.answers.is_empty());
        assert!(reopened.retracted_query_ids.is_empty());
        reopened.answers = original.speaker_review.as_ref().unwrap().answers.clone();
        reopened.answers[0].speaker_ref = "corrected-speaker".to_owned();
        let options = SpeakerReviewRevisionRequest {
            review: reopened,
            ..revision_options(&source)
        };
        let prepared = source.prepare_revision(&options).unwrap();
        let current = &prepared
            .request
            .backend_params
            .acoustic_diarization
            .as_ref()
            .unwrap()
            .known_intervals;
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].speaker_ref, "corrected-speaker");
        assert_eq!(
            source.diarization_request().known_intervals[0].speaker_ref,
            "SPEAKER_00"
        );
        assert!(
            source_fixture()
                .reopen_review()
                .unwrap_err()
                .to_string()
                .contains("speaker_review.no_previous_review")
        );
    }

    #[test]
    fn revision_can_retract_the_last_hint_without_losing_audit_or_asr_authority() {
        let source = reviewed_source_fixture();
        let original = source.diarization_request();
        let mut review = source.reopen_review().unwrap();
        review.retracted_query_ids = vec![review.queries[0].query_id_sha256.clone()];
        let options = SpeakerReviewRevisionRequest {
            review: review.clone(),
            ..revision_options(&source)
        };
        let prepared = source
            .prepare_revision(&options)
            .expect("retraction-only revision");
        let request = prepared
            .request
            .backend_params
            .acoustic_diarization
            .as_ref()
            .unwrap();
        request
            .validate(6_000)
            .expect("valid empty current enrollment");
        assert!(request.known_intervals.is_empty());
        assert_eq!(request.speaker_review.as_ref(), Some(&review));
        assert_eq!(review.known_intervals, original.known_intervals);
        assert!(review.answers.is_empty());
        assert_eq!(
            prepared.lineage.source_hint_document_sha256,
            source
                .result
                .diarization
                .as_ref()
                .unwrap()
                .hint_document_sha256
        );
        assert_eq!(
            prepared.lineage.revised_hint_document_sha256,
            crate::model::speaker_hint_document_sha256(request)
        );
        assert_ne!(
            prepared.lineage.source_hint_document_sha256.as_deref(),
            Some(prepared.lineage.revised_hint_document_sha256.as_str())
        );
        source.validate_reused_asr(&prepared.result).unwrap();
        prepared
            .validate_prepared_audio(Some(&"a".repeat(64)))
            .unwrap();

        let unhinted_result = source_fixture().result;
        let report = unhinted_result.diarization.as_ref().unwrap();
        assert!(report.hint_document_sha256.is_none());
        assert!(report.hint_evidence.is_empty());
        report
            .validate_against_request(request, Some(6_000))
            .expect("audit-only review does not require current acoustic hint evidence");
        assert!(
            source
                .result
                .diarization
                .as_ref()
                .unwrap()
                .validate_against_request(request, Some(6_000))
                .is_err(),
            "the old report cannot retain withdrawn hint evidence"
        );
        source.validate_reused_asr(&unhinted_result).unwrap();

        let withdrawn = StoredSpeakerReviewSource {
            run_id: "withdrawn-source".to_owned(),
            request: prepared.request,
            result: unhinted_result,
            replay: prepared.replay,
            warnings: prepared.warnings,
        };
        withdrawn
            .validate()
            .expect("durable retraction-only source");
        let mut reopened = withdrawn.reopen_review().unwrap();
        assert_eq!(reopened.queries, review.queries);
        assert!(reopened.known_intervals.is_empty());
        assert!(reopened.answers.is_empty());
        assert!(reopened.retracted_query_ids.is_empty());
        reopened.answers = original.speaker_review.as_ref().unwrap().answers.clone();
        let restored = withdrawn
            .prepare_revision(&SpeakerReviewRevisionRequest {
                review: reopened,
                ..revision_options(&withdrawn)
            })
            .expect("explicitly restore the earlier answer");
        assert_eq!(
            restored
                .request
                .backend_params
                .acoustic_diarization
                .unwrap()
                .known_intervals,
            original.known_intervals
        );
        assert_eq!(
            source.diarization_request(),
            original,
            "source remains immutable"
        );

        let mut stale = options;
        stale.review.known_intervals.clear();
        assert!(
            source
                .prepare_revision(&stale)
                .unwrap_err()
                .to_string()
                .contains("speaker_review.stale_baseline"),
            "retraction does not authorize omitting the source baseline"
        );
    }

    #[test]
    fn revision_retraction_preserves_empty_report_replay_and_audio_bounds() {
        let source = reviewed_source_fixture();
        let mut review = source.reopen_review().unwrap();
        review.retracted_query_ids = vec![review.queries[0].query_id_sha256.clone()];
        let prepared = source
            .prepare_revision(&SpeakerReviewRevisionRequest {
                review,
                ..revision_options(&source)
            })
            .unwrap();
        let request = prepared
            .request
            .backend_params
            .acoustic_diarization
            .as_ref()
            .unwrap();
        let error = request.validate(5_999).unwrap_err();
        assert_eq!(
            error.code,
            crate::model::DiarizationValidationCode::InvalidSpeakerReview
        );
        assert!(error.message.contains("speaker_review.invalid_intervals"));
        request
            .validate(6_000)
            .expect("retained evidence fits the actual recording");

        let mut silent_result = source_fixture().result;
        let report = silent_result.diarization.as_mut().unwrap();
        report.turns.clear();
        report.profiles.clear();
        report.speaker_count.supported_speaker_count = 0;
        report.speaker_count.active_speaker_refs.clear();
        report.speaker_count.speaker_evidence.clear();
        report.speaker_count.dominant_speaker_share = 0.0;
        report.speaker_count.unknown_voiced_share = 0.0;
        report.speaker_count.reasons = vec![SpeakerCountOutcomeReason::NoSupportedSpeakers];
        report
            .validate()
            .expect("valid native report with no active speech");
        report
            .validate_against_request(request, None)
            .expect("replay infers its duration bound from the retained audit");
        report
            .validate_against_request(request, Some(6_000))
            .unwrap();
        assert!(
            report
                .validate_against_request(request, Some(5_999))
                .is_err()
        );
        let silent_source = StoredSpeakerReviewSource {
            run_id: "withdrawn-silent-source".to_owned(),
            request: prepared.request,
            result: silent_result,
            replay: prepared.replay,
            warnings: prepared.warnings,
        };
        silent_source
            .validate()
            .expect("empty-turn revisions remain loadable");
        assert!(
            silent_source
                .reopen_review()
                .unwrap()
                .known_intervals
                .is_empty()
        );
    }

    #[test]
    fn revision_preserves_explicit_review_schema_semantics() {
        let source = source_fixture();
        for schema in [
            "speaker-review-v1",
            "speaker-review-v2",
            SPEAKER_REVIEW_SCHEMA_VERSION,
        ] {
            let mut options = revision_options(&source);
            options.review.schema_version = schema.to_owned();
            let expected = options.review.compile_intervals().unwrap();
            let prepared = source.prepare_revision(&options).unwrap();
            let request = prepared
                .request
                .backend_params
                .acoustic_diarization
                .unwrap();
            assert_eq!(request.known_intervals, expected);
            assert_eq!(request.speaker_review.unwrap().schema_version, schema);
        }
    }
}
