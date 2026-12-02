//! Recording-bound answers to emitted speaker-attribution queries.
//!
//! A review retains the original queries and the caller's explicit answers.
//! The ordinary diarization request carries both the review and its derived
//! enrollment intervals, so replay and storage validation can check the same
//! authority that the inference boundary checked.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::{
    DiarizationReport, DiarizationRequest, DiarizationValidationCode, KnownSpeakerInterval,
    KnownSpeakerPolicy, MAX_KNOWN_SPEAKER_INTERVALS, MAX_SPEAKER_QUERIES, SpeakerAttributionQuery,
    known_speaker_policy_rank, lowercase_sha256, validate_speaker_queries,
};

pub const SPEAKER_REVIEW_SCHEMA_VERSION: &str = "speaker-review-v1";

/// One caller-supplied attribution for the exact interval of an emitted query.
///
/// Speaker references remain scoped to the recording. A caller may introduce
/// a reference when answering an unknown-speaker query. The policy is required
/// so a suggested soft enrollment never becomes an implicit hard constraint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeakerQueryAnswer {
    pub query_id_sha256: String,
    pub speaker_ref: String,
    pub confidence: f64,
    pub policy: KnownSpeakerPolicy,
}

/// Portable review input accepted by the normal speaker-hints entry point.
///
/// `known_intervals` retains any earlier caller supervision. Answers derive
/// their time bounds from the original query and retain its ID as provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeakerReviewDocument {
    pub schema_version: String,
    pub normalized_input_sha256: String,
    pub queries: Vec<SpeakerAttributionQuery>,
    pub answers: Vec<SpeakerQueryAnswer>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_intervals: Vec<KnownSpeakerInterval>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerReviewValidationCode {
    InvalidSchema,
    InvalidRecordingHash,
    InvalidQuery,
    EmptyAnswers,
    TooManyAnswers,
    UnknownQuery,
    DuplicateAnswer,
    InvalidIntervals,
    ConflictingAnswers,
    DerivedIntervalsMismatch,
    RecordingMismatch,
    InvalidReport,
}

impl SpeakerReviewValidationCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidSchema => "speaker_review.invalid_schema",
            Self::InvalidRecordingHash => "speaker_review.invalid_recording_hash",
            Self::InvalidQuery => "speaker_review.invalid_query",
            Self::EmptyAnswers => "speaker_review.empty_answers",
            Self::TooManyAnswers => "speaker_review.too_many_answers",
            Self::UnknownQuery => "speaker_review.unknown_query",
            Self::DuplicateAnswer => "speaker_review.duplicate_answer",
            Self::InvalidIntervals => "speaker_review.invalid_intervals",
            Self::ConflictingAnswers => "speaker_review.conflicting_answers",
            Self::DerivedIntervalsMismatch => "speaker_review.derived_intervals_mismatch",
            Self::RecordingMismatch => "speaker_review.recording_mismatch",
            Self::InvalidReport => "speaker_review.invalid_report",
        }
    }

    const fn message(self) -> &'static str {
        match self {
            Self::InvalidSchema => "review document must use speaker-review-v1",
            Self::InvalidRecordingHash => "review recording hash must be lowercase SHA-256",
            Self::InvalidQuery => {
                "review queries must be valid, ordered, unique, and content-bound"
            }
            Self::EmptyAnswers => "review document requires at least one explicit answer",
            Self::TooManyAnswers => "review answers exceed the 32-query limit",
            Self::UnknownQuery => "review answer does not identify a query in this document",
            Self::DuplicateAnswer => "review document answers the same query more than once",
            Self::InvalidIntervals => {
                "review enrollment intervals violate the speaker-hints contract"
            }
            Self::ConflictingAnswers => {
                "review contains overlapping hard assignments to different speakers"
            }
            Self::DerivedIntervalsMismatch => {
                "request intervals differ from the retained review answers"
            }
            Self::RecordingMismatch => "review answers belong to a different normalized recording",
            Self::InvalidReport => "source diarization report is invalid",
        }
    }
}

/// A stable reason code without recording hashes, speaker references, or paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeakerReviewValidationError {
    pub code: SpeakerReviewValidationCode,
}

impl std::fmt::Display for SpeakerReviewValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.code.as_str(), self.code.message())
    }
}

impl std::error::Error for SpeakerReviewValidationError {}

impl From<SpeakerReviewValidationCode> for SpeakerReviewValidationError {
    fn from(code: SpeakerReviewValidationCode) -> Self {
        Self { code }
    }
}

impl SpeakerReviewDocument {
    /// Export an unanswered template from an already validated report.
    /// Earlier caller intervals can be copied into `known_intervals` before
    /// compiling the review; the report does not retain those private fields.
    pub fn from_report(report: &DiarizationReport) -> Result<Self, SpeakerReviewValidationError> {
        report
            .validate()
            .map_err(|_| SpeakerReviewValidationCode::InvalidReport)?;
        Ok(Self {
            schema_version: SPEAKER_REVIEW_SCHEMA_VERSION.to_owned(),
            normalized_input_sha256: report.normalized_input_sha256.clone(),
            queries: report.speaker_queries.clone(),
            answers: Vec::new(),
            known_intervals: Vec::new(),
        })
    }

    /// Compile the complete review transaction before any profile is changed.
    /// Output order is independent of answer order. Time bounds always come
    /// from the query, and hard-constraint contradictions fail atomically.
    pub fn compile_intervals(
        &self,
    ) -> Result<Vec<KnownSpeakerInterval>, SpeakerReviewValidationError> {
        self.validate_header()?;
        validate_speaker_queries(&self.normalized_input_sha256, &self.queries)
            .map_err(|_| SpeakerReviewValidationCode::InvalidQuery)?;
        if self.answers.is_empty() {
            return Err(SpeakerReviewValidationCode::EmptyAnswers.into());
        }
        if self.answers.len() > MAX_SPEAKER_QUERIES {
            return Err(SpeakerReviewValidationCode::TooManyAnswers.into());
        }
        if self.known_intervals.len() > MAX_KNOWN_SPEAKER_INTERVALS {
            return Err(SpeakerReviewValidationCode::InvalidIntervals.into());
        }

        let queries = self
            .queries
            .iter()
            .map(|query| (query.query_id_sha256.as_str(), query))
            .collect::<BTreeMap<_, _>>();
        let mut answered = BTreeSet::new();
        let mut intervals = self.known_intervals.clone();
        for answer in &self.answers {
            let query = queries
                .get(answer.query_id_sha256.as_str())
                .ok_or(SpeakerReviewValidationCode::UnknownQuery)?;
            if !answered.insert(answer.query_id_sha256.as_str()) {
                return Err(SpeakerReviewValidationCode::DuplicateAnswer.into());
            }
            intervals.push(KnownSpeakerInterval {
                speaker_ref: answer.speaker_ref.clone(),
                start_ms: query.start_ms,
                end_ms: query.end_ms,
                confidence: answer.confidence,
                policy: answer.policy,
                provenance: Some(query.query_id_sha256.clone()),
            });
        }
        intervals.sort_by(|left, right| {
            left.start_ms
                .cmp(&right.start_ms)
                .then(left.end_ms.cmp(&right.end_ms))
                .then(left.speaker_ref.cmp(&right.speaker_ref))
                .then(
                    known_speaker_policy_rank(left.policy)
                        .cmp(&known_speaker_policy_rank(right.policy)),
                )
                .then(left.confidence.total_cmp(&right.confidence))
                .then(left.provenance.cmp(&right.provenance))
        });
        // Repeating a retained answer must not increase that evidence's weight.
        // Validate the final unique count after deduplication so a review at
        // the interval cap can still confirm an existing answer unchanged.
        intervals.dedup();
        let request = DiarizationRequest {
            known_intervals: intervals,
            ..DiarizationRequest::default()
        };
        request.validate(u64::MAX).map_err(|error| {
            if error.code == DiarizationValidationCode::ContradictoryHardHints {
                SpeakerReviewValidationCode::ConflictingAnswers
            } else {
                SpeakerReviewValidationCode::InvalidIntervals
            }
        })?;
        Ok(request.known_intervals)
    }

    /// Check the actual audio hash at the inference boundary. This check also
    /// works for the standalone Sortformer command, which consumes intervals
    /// directly rather than constructing a complete diarization request.
    pub fn validate_recording_input(
        &self,
        normalized_input_sha256: &str,
    ) -> Result<(), SpeakerReviewValidationError> {
        self.validate_header()?;
        if self.normalized_input_sha256 != normalized_input_sha256 {
            return Err(SpeakerReviewValidationCode::RecordingMismatch.into());
        }
        Ok(())
    }

    pub(super) fn validate_compiled_intervals(
        &self,
        intervals: &[KnownSpeakerInterval],
    ) -> Result<(), SpeakerReviewValidationError> {
        if self.compile_intervals()? != intervals {
            return Err(SpeakerReviewValidationCode::DerivedIntervalsMismatch.into());
        }
        Ok(())
    }

    fn validate_header(&self) -> Result<(), SpeakerReviewValidationError> {
        if self.schema_version != SPEAKER_REVIEW_SCHEMA_VERSION {
            return Err(SpeakerReviewValidationCode::InvalidSchema.into());
        }
        if !lowercase_sha256(&self.normalized_input_sha256) {
            return Err(SpeakerReviewValidationCode::InvalidRecordingHash.into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{SpeakerAttributionQueryReason, speaker_attribution_query_sha256};

    fn query(input: &str, start_ms: u64, end_ms: u64) -> SpeakerAttributionQuery {
        let mut query = SpeakerAttributionQuery {
            query_id_sha256: String::new(),
            start_ms,
            end_ms,
            reason: SpeakerAttributionQueryReason::UnknownAttribution,
            candidate_speaker_refs: Vec::new(),
            suggested_policy: KnownSpeakerPolicy::SoftEnrollment,
        };
        query.query_id_sha256 = speaker_attribution_query_sha256(input, &query);
        query
    }

    fn review() -> SpeakerReviewDocument {
        let input = "a".repeat(64);
        let queries = vec![query(&input, 100, 500), query(&input, 600, 900)];
        let answers = queries
            .iter()
            .map(|query| SpeakerQueryAnswer {
                query_id_sha256: query.query_id_sha256.clone(),
                speaker_ref: "caller-reference".to_owned(),
                confidence: 0.85,
                policy: KnownSpeakerPolicy::SoftEnrollment,
            })
            .collect();
        SpeakerReviewDocument {
            schema_version: SPEAKER_REVIEW_SCHEMA_VERSION.to_owned(),
            normalized_input_sha256: input,
            queries,
            answers,
            known_intervals: Vec::new(),
        }
    }

    #[test]
    fn review_compiles_exact_query_intervals_and_retains_prior_supervision() {
        let mut document = review();
        document.known_intervals.push(KnownSpeakerInterval {
            speaker_ref: "earlier-reference".to_owned(),
            start_ms: 0,
            end_ms: 50,
            confidence: 1.0,
            policy: KnownSpeakerPolicy::HardMustLink,
            provenance: Some("caller".to_owned()),
        });
        let expected = document.compile_intervals().expect("valid review");
        assert_eq!(expected[0], document.known_intervals[0]);
        assert_eq!(expected[1].start_ms, 100);
        assert_eq!(expected[1].end_ms, 500);
        assert_eq!(expected[1].confidence, 0.85);
        assert_eq!(expected[1].policy, KnownSpeakerPolicy::SoftEnrollment);
        assert_eq!(
            expected[1].provenance.as_deref(),
            Some(document.queries[0].query_id_sha256.as_str())
        );
        document.answers.reverse();
        assert_eq!(
            document.compile_intervals().expect("reordered answers"),
            expected
        );
    }

    #[test]
    fn repeated_review_answers_do_not_duplicate_retained_evidence_even_at_the_limit() {
        let mut document = review();
        let original = document.compile_intervals().expect("initial answers");
        document.known_intervals = original.clone();
        assert_eq!(
            document.compile_intervals().expect("same answers repeated"),
            original
        );

        while document.known_intervals.len() < MAX_KNOWN_SPEAKER_INTERVALS {
            let start_ms = 1_000 + document.known_intervals.len() as u64 * 10;
            document.known_intervals.push(KnownSpeakerInterval {
                speaker_ref: "earlier-reference".to_owned(),
                start_ms,
                end_ms: start_ms + 5,
                confidence: 1.0,
                policy: KnownSpeakerPolicy::SoftEnrollment,
                provenance: Some("caller".to_owned()),
            });
        }
        assert_eq!(
            document
                .compile_intervals()
                .expect("repeated answers at cap"),
            document.known_intervals
        );
        document.answers[0].speaker_ref = "new-reference".to_owned();
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::InvalidIntervals
        );
    }

    #[test]
    fn altered_queries_and_answers_to_missing_or_duplicate_queries_are_rejected() {
        let mut document = review();
        document.queries[0].end_ms += 1;
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::InvalidQuery
        );

        let mut document = review();
        document.answers[0].query_id_sha256 = "b".repeat(64);
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::UnknownQuery
        );

        let mut document = review();
        document.answers.push(document.answers[0].clone());
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::DuplicateAnswer
        );

        let mut document = review();
        document.queries.insert(0, document.queries[0].clone());
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::InvalidQuery
        );
    }

    #[test]
    fn explicit_hard_answers_reject_conflicts_before_returning_intervals() {
        let mut document = review();
        document.queries[1] = query(&document.normalized_input_sha256, 200, 700);
        document.answers[1].query_id_sha256 = document.queries[1].query_id_sha256.clone();
        document.answers[1].speaker_ref = "other-reference".to_owned();
        for answer in &mut document.answers {
            answer.policy = KnownSpeakerPolicy::HardMustLink;
        }
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::ConflictingAnswers
        );
        document.answers[1].speaker_ref = document.answers[0].speaker_ref.clone();
        assert!(document.compile_intervals().is_ok());
    }

    #[test]
    fn review_rejects_unbounded_or_invalid_input_with_private_data_free_errors() {
        let mut document = review();
        document.answers[0].speaker_ref = "private-speaker-reference".to_owned();
        document.answers[0].confidence = f64::NAN;
        let error = document.compile_intervals().unwrap_err();
        assert_eq!(error.code, SpeakerReviewValidationCode::InvalidIntervals);
        assert!(!error.to_string().contains("private-speaker-reference"));
        assert!(
            !error
                .to_string()
                .contains(&document.normalized_input_sha256)
        );

        let mut document = review();
        document.answers = vec![document.answers[0].clone(); MAX_SPEAKER_QUERIES + 1];
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::TooManyAnswers
        );
        document.answers.clear();
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::EmptyAnswers
        );

        let mut document = review();
        document.schema_version = "speaker-review-v2".to_owned();
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::InvalidSchema
        );
        document.schema_version = SPEAKER_REVIEW_SCHEMA_VERSION.to_owned();
        document.normalized_input_sha256 = "A".repeat(64);
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::InvalidRecordingHash
        );
    }

    #[test]
    fn review_request_round_trip_retains_recording_and_derived_interval_authority() {
        let document = review();
        let request = DiarizationRequest {
            known_intervals: document.compile_intervals().expect("review intervals"),
            speaker_review: Some(document),
            ..DiarizationRequest::default()
        };
        let encoded = serde_json::to_vec(&request).expect("request JSON");
        let mut restored: DiarizationRequest =
            serde_json::from_slice(&encoded).expect("round trip");
        restored.validate(1_000).expect("restored request");
        restored
            .validate_recording_input(&"a".repeat(64))
            .expect("same recording");
        assert_eq!(
            restored
                .validate_recording_input(&"b".repeat(64))
                .unwrap_err()
                .code,
            SpeakerReviewValidationCode::RecordingMismatch
        );
        restored.known_intervals[0].end_ms += 1;
        assert_eq!(
            restored.validate(1_000).unwrap_err().code,
            DiarizationValidationCode::InvalidSpeakerReview
        );
    }

    #[test]
    fn review_deserialization_requires_an_explicit_policy_and_rejects_extra_fields() {
        let document = review();
        let mut value = serde_json::to_value(&document).expect("review JSON");
        value["answers"][0]
            .as_object_mut()
            .unwrap()
            .remove("policy");
        assert!(serde_json::from_value::<SpeakerReviewDocument>(value).is_err());
        let mut value = serde_json::to_value(&document).expect("review JSON");
        value["answers"][0]["start_ms"] = serde_json::json!(0);
        assert!(serde_json::from_value::<SpeakerReviewDocument>(value).is_err());
    }
}
