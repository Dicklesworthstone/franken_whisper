//! Recording-bound answers to emitted speaker-attribution queries.
//!
//! A review retains the original queries and the caller's explicit actions.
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

pub const SPEAKER_REVIEW_SCHEMA_VERSION: &str = "speaker-review-v3";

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
/// From v2, re-answering that exact query replaces its earlier compiled evidence;
/// unrelated caller intervals remain authoritative. The retained intervals
/// are never mutated, so the request preserves the prior answer for audit.
/// Persisted v1 documents keep their original append-and-deduplicate semantics.
/// V3 also permits explicitly retracting an earlier answer by its query ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeakerReviewDocument {
    pub schema_version: String,
    pub normalized_input_sha256: String,
    pub queries: Vec<SpeakerAttributionQuery>,
    pub answers: Vec<SpeakerQueryAnswer>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_intervals: Vec<KnownSpeakerInterval>,
    /// V3-only removals of retained evidence from these exact queries. A query
    /// cannot be both answered and retracted in the same review transaction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub retracted_query_ids: Vec<String>,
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
    UnsupportedRetractions,
    TooManyRetractions,
    UnknownRetraction,
    DuplicateRetraction,
    ConflictingActions,
    MissingRetainedAnswer,
    InvalidRetainedAnswer,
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
            Self::UnsupportedRetractions => "speaker_review.unsupported_retractions",
            Self::TooManyRetractions => "speaker_review.too_many_retractions",
            Self::UnknownRetraction => "speaker_review.unknown_retraction",
            Self::DuplicateRetraction => "speaker_review.duplicate_retraction",
            Self::ConflictingActions => "speaker_review.conflicting_actions",
            Self::MissingRetainedAnswer => "speaker_review.missing_retained_answer",
            Self::InvalidRetainedAnswer => "speaker_review.invalid_retained_answer",
            Self::InvalidIntervals => "speaker_review.invalid_intervals",
            Self::ConflictingAnswers => "speaker_review.conflicting_answers",
            Self::DerivedIntervalsMismatch => "speaker_review.derived_intervals_mismatch",
            Self::RecordingMismatch => "speaker_review.recording_mismatch",
            Self::InvalidReport => "speaker_review.invalid_report",
        }
    }

    const fn message(self) -> &'static str {
        match self {
            Self::InvalidSchema => {
                "review document must use speaker-review-v1, speaker-review-v2, or speaker-review-v3"
            }
            Self::InvalidRecordingHash => "review recording hash must be lowercase SHA-256",
            Self::InvalidQuery => {
                "review queries must be valid, ordered, unique, and content-bound"
            }
            Self::EmptyAnswers => {
                "review document requires at least one explicit answer or retraction"
            }
            Self::TooManyAnswers => "review answers exceed the 32-query limit",
            Self::UnknownQuery => "review answer does not identify a query in this document",
            Self::DuplicateAnswer => "review document answers the same query more than once",
            Self::UnsupportedRetractions => "answer retractions require speaker-review-v3",
            Self::TooManyRetractions => "review retractions exceed the 32-query limit",
            Self::UnknownRetraction => {
                "review retraction does not identify a query in this document"
            }
            Self::DuplicateRetraction => "review document retracts the same query more than once",
            Self::ConflictingActions => "review document both answers and retracts the same query",
            Self::MissingRetainedAnswer => {
                "review retraction requires retained evidence from that query"
            }
            Self::InvalidRetainedAnswer => {
                "retained answer geometry does not match its original query"
            }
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
            retracted_query_ids: Vec::new(),
        })
    }

    /// Compile the complete review transaction before any profile is changed.
    /// Output order is independent of answer order. Time bounds always come
    /// from the query, and hard-constraint contradictions fail atomically.
    /// A v2 or v3 correction supersedes only evidence carrying the same query
    /// ID and exact bounds. Changing a soft answer must not train two profiles
    /// from one answer, and a hard correction must not conflict with itself.
    /// V3 retractions remove only that query's retained evidence and require an
    /// existing answer. Unrelated hints and the immutable audit baseline remain.
    pub fn compile_intervals(
        &self,
    ) -> Result<Vec<KnownSpeakerInterval>, SpeakerReviewValidationError> {
        self.validate_header()?;
        validate_speaker_queries(&self.normalized_input_sha256, &self.queries)
            .map_err(|_| SpeakerReviewValidationCode::InvalidQuery)?;
        if self.answers.is_empty() && self.retracted_query_ids.is_empty() {
            return Err(SpeakerReviewValidationCode::EmptyAnswers.into());
        }
        if self.answers.len() > MAX_SPEAKER_QUERIES {
            return Err(SpeakerReviewValidationCode::TooManyAnswers.into());
        }
        if self.retracted_query_ids.len() > MAX_SPEAKER_QUERIES {
            return Err(SpeakerReviewValidationCode::TooManyRetractions.into());
        }
        if self.known_intervals.len() > MAX_KNOWN_SPEAKER_INTERVALS {
            return Err(SpeakerReviewValidationCode::InvalidIntervals.into());
        }

        let queries = self
            .queries
            .iter()
            .map(|query| (query.query_id_sha256.as_str(), query))
            .collect::<BTreeMap<_, _>>();
        let replaces_retained_answers = self.schema_version != "speaker-review-v1";
        if replaces_retained_answers {
            // Validate the retained source before applying corrections. Invalid
            // input must not become acceptable merely because an answer hides it.
            validate_intervals(self.known_intervals.clone())?;
        }
        let mut answered = BTreeSet::new();
        let mut intervals = Vec::with_capacity(self.known_intervals.len() + self.answers.len());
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
        let mut retracted = BTreeSet::new();
        for query_id in &self.retracted_query_ids {
            if !queries.contains_key(query_id.as_str()) {
                return Err(SpeakerReviewValidationCode::UnknownRetraction.into());
            }
            if !retracted.insert(query_id.as_str()) {
                return Err(SpeakerReviewValidationCode::DuplicateRetraction.into());
            }
            if answered.contains(query_id.as_str()) {
                return Err(SpeakerReviewValidationCode::ConflictingActions.into());
            }
        }
        let mut retained_retractions = BTreeSet::new();
        for retained in &self.known_intervals {
            if replaces_retained_answers
                && let Some(query_id) = retained.provenance.as_deref()
                && (answered.contains(query_id) || retracted.contains(query_id))
            {
                let query = queries[query_id];
                if retained.start_ms != query.start_ms || retained.end_ms != query.end_ms {
                    return Err(SpeakerReviewValidationCode::InvalidRetainedAnswer.into());
                }
                if retracted.contains(query_id) {
                    retained_retractions.insert(query_id);
                }
                // This action supersedes only evidence from its exact query.
                // The previous value stays in self.known_intervals for audit.
                continue;
            }
            intervals.push(retained.clone());
        }
        if retained_retractions != retracted {
            return Err(SpeakerReviewValidationCode::MissingRetainedAnswer.into());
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
        validate_intervals(intervals)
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
        audio_duration_ms: u64,
    ) -> Result<(), SpeakerReviewValidationError> {
        if self.compile_intervals()? != intervals {
            return Err(SpeakerReviewValidationCode::DerivedIntervalsMismatch.into());
        }
        if !self.retracted_query_ids.is_empty()
            && self
                .known_intervals
                .iter()
                .any(|hint| hint.end_ms > audio_duration_ms)
        {
            // Retraction must not hide prior evidence that never fit this
            // recording. V1/v2 have no removal action and keep their semantics.
            return Err(SpeakerReviewValidationCode::InvalidIntervals.into());
        }
        Ok(())
    }

    fn validate_header(&self) -> Result<(), SpeakerReviewValidationError> {
        if !matches!(
            self.schema_version.as_str(),
            "speaker-review-v1" | "speaker-review-v2" | SPEAKER_REVIEW_SCHEMA_VERSION
        ) {
            return Err(SpeakerReviewValidationCode::InvalidSchema.into());
        }
        if self.schema_version != SPEAKER_REVIEW_SCHEMA_VERSION
            && !self.retracted_query_ids.is_empty()
        {
            return Err(SpeakerReviewValidationCode::UnsupportedRetractions.into());
        }
        if !lowercase_sha256(&self.normalized_input_sha256) {
            return Err(SpeakerReviewValidationCode::InvalidRecordingHash.into());
        }
        Ok(())
    }
}

fn validate_intervals(
    intervals: Vec<KnownSpeakerInterval>,
) -> Result<Vec<KnownSpeakerInterval>, SpeakerReviewValidationError> {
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
            retracted_query_ids: Vec::new(),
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
        let corrected = document.compile_intervals().expect("correction at cap");
        assert_eq!(corrected.len(), MAX_KNOWN_SPEAKER_INTERVALS);
        assert_eq!(corrected[0].speaker_ref, "new-reference");
        assert_eq!(&corrected[1..], &document.known_intervals[1..]);

        // A genuinely additional query still consumes an interval slot. A
        // correction used to append another copy and wrongly failed here too.
        let extra = query(&document.normalized_input_sha256, 910, 950);
        document.answers.push(SpeakerQueryAnswer {
            query_id_sha256: extra.query_id_sha256.clone(),
            speaker_ref: "additional-reference".to_owned(),
            confidence: 0.9,
            policy: KnownSpeakerPolicy::SoftEnrollment,
        });
        document.queries.push(extra);
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::InvalidIntervals
        );
    }

    #[test]
    fn corrected_answers_replace_only_their_own_evidence_and_can_be_undone() {
        for policy in [
            KnownSpeakerPolicy::HardMustLink,
            KnownSpeakerPolicy::SoftEnrollment,
        ] {
            let mut document = review();
            document.answers[0].policy = policy;
            let original_answers = document.answers.clone();
            let original = document.compile_intervals().expect("initial answers");
            document.known_intervals = original.clone();
            document.answers.truncate(1);
            document.answers[0].speaker_ref = "corrected-reference".to_owned();
            document.answers[0].confidence = 0.95;
            document.answers[0].policy = KnownSpeakerPolicy::HardMustLink;
            let retained_document = document.clone();

            let corrected = document.compile_intervals().expect("corrected answer");
            assert_eq!(document, retained_document, "compilation is transactional");
            assert_eq!(corrected.len(), 2, "one answer cannot train two profiles");
            assert_eq!(corrected[0].speaker_ref, "corrected-reference");
            assert_eq!(corrected[0].confidence, 0.95);
            assert_eq!(corrected[0].policy, KnownSpeakerPolicy::HardMustLink);
            assert_eq!(corrected[0].start_ms, original[0].start_ms);
            assert_eq!(corrected[0].end_ms, original[0].end_ms);
            assert_eq!(corrected[0].provenance, original[0].provenance);
            assert_eq!(corrected[1], original[1], "unanswered evidence survives");

            document.known_intervals = corrected.clone();
            document = serde_json::from_slice(&serde_json::to_vec(&document).unwrap()).unwrap();
            assert_eq!(document.compile_intervals().unwrap(), corrected);
            document.answers = original_answers;
            assert_eq!(document.compile_intervals().unwrap(), original);
        }
    }

    #[test]
    fn corrections_preserve_independent_hints_and_fail_atomically_on_conflict() {
        let mut document = review();
        document.answers[0].policy = KnownSpeakerPolicy::HardMustLink;
        document.known_intervals = document.compile_intervals().unwrap();
        let mut independent = document.known_intervals[0].clone();
        independent.provenance = Some("independent-caller-evidence".to_owned());
        document.known_intervals.push(independent.clone());
        document.answers[0].speaker_ref = "corrected-reference".to_owned();
        let before = document.clone();
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::ConflictingAnswers
        );
        assert_eq!(document, before);

        document.answers[0].policy = KnownSpeakerPolicy::SoftEnrollment;
        let corrected = document.compile_intervals().unwrap();
        assert_eq!(corrected.len(), 3);
        assert!(corrected.contains(&independent));
        assert!(corrected.iter().any(|interval| {
            interval.speaker_ref == "corrected-reference"
                && interval.policy == KnownSpeakerPolicy::SoftEnrollment
        }));
    }

    #[test]
    fn corrections_reject_misbound_or_invalid_retained_evidence() {
        let mut document = review();
        document.known_intervals = document.compile_intervals().unwrap();
        document.known_intervals[0].end_ms += 1;
        let error = document.compile_intervals().unwrap_err();
        assert_eq!(
            error.code,
            SpeakerReviewValidationCode::InvalidRetainedAnswer
        );
        assert_eq!(
            error.code.as_str(),
            "speaker_review.invalid_retained_answer"
        );
        assert!(!error.to_string().contains("caller-reference"));
        assert!(
            !error
                .to_string()
                .contains(&document.normalized_input_sha256)
        );

        document.known_intervals[0].end_ms -= 1;
        document.known_intervals[0].confidence = f64::NAN;
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::InvalidIntervals
        );
    }

    #[test]
    fn persisted_v1_answers_keep_their_original_compilation_semantics() {
        let mut document = review();
        document.schema_version = "speaker-review-v1".to_owned();
        document.known_intervals = document.compile_intervals().unwrap();
        document.answers[0].speaker_ref = "amended-reference".to_owned();
        let compiled = document.compile_intervals().unwrap();
        assert_eq!(compiled.len(), 3, "v1 appended changed soft answers");
        assert_eq!(compiled[0].speaker_ref, "amended-reference");
        assert_eq!(compiled[1].speaker_ref, "caller-reference");
        let request = DiarizationRequest {
            known_intervals: compiled,
            speaker_review: Some(document.clone()),
            ..DiarizationRequest::default()
        };
        let restored: DiarizationRequest =
            serde_json::from_slice(&serde_json::to_vec(&request).unwrap()).unwrap();
        restored
            .validate(1_000)
            .expect("persisted v1 remains valid");

        for schema in ["speaker-review-v2", SPEAKER_REVIEW_SCHEMA_VERSION] {
            document.schema_version = schema.to_owned();
            let corrected = document.compile_intervals().unwrap();
            assert_eq!(corrected.len(), 2, "v2 and v3 replace the answered query");
            assert_eq!(corrected[0].speaker_ref, "amended-reference");
            assert_eq!(corrected[1].start_ms, 600);
        }
    }

    #[test]
    fn retractions_remove_only_the_exact_query_evidence_and_preserve_the_audit() {
        for policy in [
            KnownSpeakerPolicy::SoftEnrollment,
            KnownSpeakerPolicy::HardMustLink,
        ] {
            let mut document = review();
            document.answers[0].policy = policy;
            let original = document.compile_intervals().unwrap();
            document.known_intervals = original.clone();
            let mut independent = original[0].clone();
            independent.provenance = Some("independent-caller-evidence".to_owned());
            document.known_intervals.push(independent.clone());
            let mut without_provenance = original[0].clone();
            without_provenance.provenance = None;
            document.known_intervals.push(without_provenance.clone());
            document.answers.clear();
            document.retracted_query_ids = vec![document.queries[0].query_id_sha256.clone()];
            let before = document.clone();

            let compiled = document.compile_intervals().expect("withdraw one answer");
            assert_eq!(document, before, "the full baseline remains auditable");
            assert_eq!(compiled.len(), 3);
            assert!(
                compiled.contains(&original[1]),
                "unanswered evidence survives"
            );
            assert!(compiled.contains(&independent));
            assert!(compiled.contains(&without_provenance));
            assert!(!compiled.contains(&original[0]));
            let request = DiarizationRequest {
                known_intervals: compiled,
                speaker_review: Some(document),
                ..DiarizationRequest::default()
            };
            let restored: DiarizationRequest =
                serde_json::from_slice(&serde_json::to_vec(&request).unwrap()).unwrap();
            restored
                .validate(1_000)
                .expect("audited retraction replays");
            assert_eq!(restored.speaker_review.unwrap(), before);
        }
    }

    #[test]
    fn retractions_remove_legacy_query_evidence_and_allow_other_answers_atomically() {
        let mut document = review();
        document.schema_version = "speaker-review-v1".to_owned();
        document.known_intervals = document.compile_intervals().unwrap();
        document.answers[0].speaker_ref = "amended-reference".to_owned();
        document.known_intervals = document.compile_intervals().unwrap();
        assert_eq!(document.known_intervals.len(), 3);

        document.schema_version = SPEAKER_REVIEW_SCHEMA_VERSION.to_owned();
        document.retracted_query_ids = vec![document.queries[0].query_id_sha256.clone()];
        document.answers.remove(0);
        document.answers[0].speaker_ref = "second-corrected-reference".to_owned();
        document.answers[0].policy = KnownSpeakerPolicy::HardMustLink;
        let compiled = document.compile_intervals().expect("mixed review actions");
        assert_eq!(compiled.len(), 1);
        assert_eq!(compiled[0].speaker_ref, "second-corrected-reference");
        assert_eq!(compiled[0].policy, KnownSpeakerPolicy::HardMustLink);
        assert_eq!(compiled[0].start_ms, 600);
        assert_eq!(compiled[0].end_ms, 900);
        assert_eq!(
            compiled[0].provenance.as_deref(),
            Some(document.queries[1].query_id_sha256.as_str())
        );
        assert_eq!(document.known_intervals.len(), 3);
    }

    #[test]
    fn retractions_can_withdraw_the_final_answer_and_later_restore_it_explicitly() {
        let mut document = review();
        document.answers.truncate(1);
        let original_answers = document.answers.clone();
        let original = document.compile_intervals().unwrap();
        document.known_intervals = original.clone();
        document.answers.clear();
        document.retracted_query_ids = vec![document.queries[0].query_id_sha256.clone()];
        assert!(document.compile_intervals().unwrap().is_empty());

        let mut request = DiarizationRequest {
            known_intervals: Vec::new(),
            speaker_review: Some(document.clone()),
            ..DiarizationRequest::default()
        };
        request
            .validate(1_000)
            .expect("zero current hints are valid");
        request.known_intervals = original.clone();
        assert_eq!(
            request.validate(1_000).unwrap_err().code,
            DiarizationValidationCode::InvalidSpeakerReview,
            "replay cannot resurrect withdrawn evidence"
        );

        document.known_intervals.clear();
        document.retracted_query_ids.clear();
        document.answers = original_answers;
        assert_eq!(document.compile_intervals().unwrap(), original);
    }

    #[test]
    fn retractions_reject_unknown_duplicate_conflicting_or_unanswered_queries() {
        let mut baseline = review();
        baseline.known_intervals = baseline.compile_intervals().unwrap();
        let first_answer = baseline.answers[0].clone();
        baseline.answers.clear();
        baseline.retracted_query_ids = vec![baseline.queries[0].query_id_sha256.clone()];

        let mut cases = Vec::new();
        let mut document = baseline.clone();
        document.retracted_query_ids[0] = "private-unknown-query".to_owned();
        cases.push((document, SpeakerReviewValidationCode::UnknownRetraction));
        let mut document = baseline.clone();
        document.retracted_query_ids[0] = query(&"b".repeat(64), 100, 500).query_id_sha256;
        cases.push((document, SpeakerReviewValidationCode::UnknownRetraction));
        let mut document = baseline.clone();
        document
            .retracted_query_ids
            .push(document.retracted_query_ids[0].clone());
        cases.push((document, SpeakerReviewValidationCode::DuplicateRetraction));
        let mut document = baseline.clone();
        document.answers.push(first_answer);
        cases.push((document, SpeakerReviewValidationCode::ConflictingActions));
        let mut document = baseline.clone();
        document.known_intervals.remove(0);
        cases.push((document, SpeakerReviewValidationCode::MissingRetainedAnswer));
        let mut document = baseline.clone();
        document.known_intervals[0].provenance = None;
        cases.push((document, SpeakerReviewValidationCode::MissingRetainedAnswer));
        let mut document = baseline.clone();
        document.retracted_query_ids =
            vec![document.retracted_query_ids[0].clone(); MAX_SPEAKER_QUERIES + 1];
        cases.push((document, SpeakerReviewValidationCode::TooManyRetractions));
        for (document, expected) in cases {
            let before = document.clone();
            let error = document.compile_intervals().unwrap_err();
            assert_eq!(error.code, expected);
            assert_eq!(
                document, before,
                "failed actions cannot mutate the baseline"
            );
            for private in [
                "private-unknown-query",
                "caller-reference",
                document.normalized_input_sha256.as_str(),
                baseline.queries[0].query_id_sha256.as_str(),
            ] {
                assert!(!error.to_string().contains(private));
            }
        }
    }

    #[test]
    fn retractions_cannot_hide_invalid_or_misbound_retained_evidence() {
        let mut document = review();
        document.known_intervals = document.compile_intervals().unwrap();
        document.answers.clear();
        document.retracted_query_ids = vec![document.queries[0].query_id_sha256.clone()];
        let mut misbound = document.known_intervals[0].clone();
        misbound.end_ms += 1;
        document.known_intervals.push(misbound);
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::InvalidRetainedAnswer,
            "one matching interval cannot conceal another misbound interval"
        );
        document.known_intervals.pop();
        document.known_intervals[0].confidence = f64::NAN;
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::InvalidIntervals
        );
        document.known_intervals[0].confidence = 1.0;
        document.known_intervals[0].policy = KnownSpeakerPolicy::HardMustLink;
        let mut conflicting = document.known_intervals[0].clone();
        conflicting.speaker_ref = "independent-conflicting-reference".to_owned();
        conflicting.provenance = None;
        document.known_intervals.push(conflicting);
        assert_eq!(
            document.compile_intervals().unwrap_err().code,
            SpeakerReviewValidationCode::ConflictingAnswers,
            "the retained baseline must validate before any evidence is removed"
        );
    }

    #[test]
    fn retractions_are_explicitly_versioned_and_empty_actions_preserve_legacy_json() {
        for schema in ["speaker-review-v1", "speaker-review-v2"] {
            let mut document = review();
            document.schema_version = schema.to_owned();
            document.known_intervals = document.compile_intervals().unwrap();
            let encoded = serde_json::to_value(&document).unwrap();
            assert!(encoded.get("retracted_query_ids").is_none());
            let restored: SpeakerReviewDocument = serde_json::from_value(encoded).unwrap();
            assert!(restored.retracted_query_ids.is_empty());
            assert_eq!(
                restored.compile_intervals().unwrap(),
                document.known_intervals
            );

            document.retracted_query_ids = vec![document.queries[0].query_id_sha256.clone()];
            assert_eq!(
                document.compile_intervals().unwrap_err().code,
                SpeakerReviewValidationCode::UnsupportedRetractions
            );
            assert_eq!(
                document
                    .validate_recording_input(&document.normalized_input_sha256)
                    .unwrap_err()
                    .code,
                SpeakerReviewValidationCode::UnsupportedRetractions
            );
        }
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
        document.schema_version = "speaker-review-v4".to_owned();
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
        let mut document = review();
        document.known_intervals = document.compile_intervals().expect("prior review answers");
        document.answers[0].speaker_ref = "corrected-reference".to_owned();
        let request = DiarizationRequest {
            known_intervals: document.compile_intervals().expect("review intervals"),
            speaker_review: Some(document),
            ..DiarizationRequest::default()
        };
        let encoded = serde_json::to_vec(&request).expect("request JSON");
        let mut restored: DiarizationRequest =
            serde_json::from_slice(&encoded).expect("round trip");
        restored.validate(1_000).expect("restored request");
        assert_eq!(restored.known_intervals.len(), 2);
        assert_eq!(
            restored.known_intervals[0].speaker_ref,
            "corrected-reference"
        );
        assert_eq!(
            restored.speaker_review.as_ref().unwrap().known_intervals[0].speaker_ref,
            "caller-reference"
        );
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
