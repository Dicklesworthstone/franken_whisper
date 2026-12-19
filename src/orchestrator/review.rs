//! Speaker-only revisions reuse completed ASR while retaining the ordinary
//! pipeline's stage ordering and backend requirements unchanged.

use crate::review::{SpeakerReviewRevisionError, SpeakerReviewRevisionRequest};

use super::*;

impl FrankenWhisperEngine {
    /// Apply a recording-bound review to a stored transcript and persist a new
    /// run. Audio preparation and diarization execute; ASR, alignment,
    /// punctuation, confidence normalization, and artifact export do not.
    pub fn apply_speaker_review(
        &self,
        request: SpeakerReviewRevisionRequest,
    ) -> FwResult<RunReport> {
        self.apply_speaker_review_internal(request, None, None)
    }

    /// Cancel-safe variant of [`Self::apply_speaker_review`]. The source run
    /// remains intact. Cancellation observed before the transaction's final
    /// commit checkpoint leaves no revision; a completed commit returns success.
    pub fn apply_speaker_review_cancellable(
        &self,
        request: SpeakerReviewRevisionRequest,
        cancel: RunCancel,
    ) -> FwResult<RunReport> {
        self.apply_speaker_review_internal(request, None, Some(cancel))
    }

    /// Stream the same ordered stage events retained by the new run.
    pub fn apply_speaker_review_with_stream_cancellable(
        &self,
        request: SpeakerReviewRevisionRequest,
        event_tx: Sender<StreamedRunEvent>,
        cancel: RunCancel,
    ) -> FwResult<RunReport> {
        self.apply_speaker_review_internal(request, Some(event_tx), Some(cancel))
    }

    fn apply_speaker_review_internal(
        &self,
        request: SpeakerReviewRevisionRequest,
        event_tx: Option<Sender<StreamedRunEvent>>,
        run_cancel: Option<RunCancel>,
    ) -> FwResult<RunReport> {
        let state_root = self.state_root.clone();
        let handle = self
            .runtime
            .handle()
            .spawn(crate::with_caller_cx(async move {
                run_speaker_review_revision(request, &state_root, event_tx, run_cancel).await
            }));
        self.runtime.block_on(handle)
    }
}

async fn run_speaker_review_revision(
    options: SpeakerReviewRevisionRequest,
    state_root: &Path,
    event_tx: Option<Sender<StreamedRunEvent>>,
    run_cancel: Option<RunCancel>,
) -> FwResult<RunReport> {
    let stage_budgets = StageBudgetPolicy::from_env();
    fs::create_dir_all(state_root.join("tmp"))?;
    let run_tmp_dir = tempfile::Builder::new()
        .prefix("fw-review-")
        .tempdir_in(state_root.join("tmp"))?;
    let mut pcx = PipelineCx::new(options.timeout_ms);
    pcx.run_cancel = run_cancel;
    pcx.cleanup_budget_ms = stage_budgets.cleanup_budget_ms;
    pcx.register_finalizer(
        "run_tmp_dir",
        Finalizer::TempDir(run_tmp_dir.path().to_path_buf()),
    );
    let run_id = Uuid::new_v4().to_string();
    let started_at = Utc::now().to_rfc3339();
    let trace_id = pcx.trace_id().to_string();
    let mut log = EventLog::new(run_id.clone(), trace_id.clone(), event_tx);
    let outcome = run_speaker_review_body(
        &options,
        &run_tmp_dir,
        &mut pcx,
        &mut log,
        stage_budgets,
        &run_id,
        &trace_id,
        &started_at,
    )
    .await;
    pcx.run_finalizers_bounded(stage_budgets.cleanup_budget_ms);
    outcome
}

#[allow(clippy::too_many_arguments)]
async fn run_speaker_review_body(
    options: &SpeakerReviewRevisionRequest,
    run_tmp_dir: &tempfile::TempDir,
    pcx: &mut PipelineCx,
    log: &mut EventLog,
    mut stage_budgets: StageBudgetPolicy,
    run_id: &str,
    trace_id: &str,
    started_at: &str,
) -> FwResult<RunReport> {
    checkpoint_or_emit("review", pcx, log)?;
    log.mark_stage_start();
    log.push(
        "review",
        "review.start",
        "loading the stored transcription for speaker review",
        json!({"source_run_id": options.source_run_id}),
    );
    let source_id = options.source_run_id.clone();
    let source_db = options.db_path.clone();
    let source_token = pcx.named_stage_token("review", stage_budgets.ingest_ms);
    let source =
        run_stage_with_token_budget("review", stage_budgets.ingest_ms, source_token, move || {
            source_token.checkpoint()?;
            if !source_db.try_exists()? {
                return Err(SpeakerReviewRevisionError::SourceNotFound.into());
            }
            let store = RunStore::open(&source_db)?;
            let source = store
                .load_speaker_review_source(&source_id)?
                .ok_or(SpeakerReviewRevisionError::SourceNotFound)?;
            source_token.checkpoint()?;
            Ok(source)
        })?;
    let mut prepared = source.prepare_revision(options)?;
    let diarization_request = prepared
        .request
        .backend_params
        .acoustic_diarization
        .as_ref()
        .expect("prepared review request");
    validate_diarization_execution_request(
        resolved_diarization_engine(&prepared.request, &prepared.result),
        diarization_request,
        None,
    )?;
    if let Some(clamp) = backend::request_threads_clamp(&prepared.request) {
        prepared.request.backend_params.threads = u32::try_from(clamp.effective).ok();
        prepared.warnings.push(clamp.warning());
    }
    let lineage = serde_json::to_value(&prepared.lineage)?;
    pcx.record_evidence_values(std::slice::from_ref(&lineage));
    log.push(
        "review",
        "review.asr_reused",
        "reusing completed ASR text, timestamps, confidences, and backend provenance",
        lineage,
    );

    let mut inter = PipelineIntermediate::new();
    inter.warnings.append(&mut prepared.warnings);
    for stage in [
        PipelineStage::Ingest,
        PipelineStage::Normalize,
        PipelineStage::Vad,
        PipelineStage::Separate,
    ] {
        if let Some((_, payload)) = optional_stage_skip(stage, &prepared.request) {
            log.push(
                stage.label(),
                &format!("{}.skip", stage.label()),
                &format!("skipping {} stage", stage.label()),
                payload,
            );
            continue;
        }
        match stage {
            PipelineStage::Ingest => {
                execute_ingest(
                    pcx,
                    log,
                    &prepared.request,
                    run_tmp_dir,
                    stage_budgets,
                    &mut inter,
                )
                .await?;
            }
            PipelineStage::Normalize => {
                execute_normalize(pcx, log, stage_budgets, run_tmp_dir, &mut inter).await?;
                stage_budgets = stage_budgets.for_recording(inter.normalized_duration);
            }
            PipelineStage::Vad => {
                execute_vad(pcx, log, &prepared.request, stage_budgets, &mut inter).await?;
            }
            PipelineStage::Separate => {
                execute_separate(
                    pcx,
                    log,
                    &prepared.request,
                    stage_budgets,
                    run_tmp_dir,
                    &mut inter,
                )
                .await?;
            }
            _ => unreachable!("audio preparation stages only"),
        }
    }
    prepared.validate_prepared_audio(inter.normalized_input_sha256.as_deref())?;
    checkpoint_or_emit("review", pcx, log)?;
    log.push(
        "review",
        "review.recording_verified",
        "prepared audio matches the source transcript and answered review",
        json!({"normalized_input_sha256": inter.normalized_input_sha256}),
    );
    inter.result = Some(prepared.result);
    let recovery =
        completed_transcript_snapshot(inter.result.as_ref(), Some("reused_asr"), run_id, "diarize");
    // A current VAD decision must never skip this transaction's diarization
    // and leave the source report paired with newly compiled answers.
    retain_completed_transcript(
        execute_diarize_with_projection_basis(
            pcx,
            log,
            &prepared.request,
            stage_budgets,
            &mut inter,
            DiarizationProjectionBasis::StoredSegments,
        )
        .await,
        recovery,
    )?;
    let result = inter.result.take().ok_or_else(|| {
        FwError::ContractViolation("speaker review produced no transcription result".to_owned())
    })?;
    source.validate_reused_asr(&result)?;
    let report = result.diarization.as_ref().ok_or_else(|| {
        FwError::ContractViolation("speaker review produced no diarization report".to_owned())
    })?;
    let revised_request = prepared
        .request
        .backend_params
        .acoustic_diarization
        .as_ref()
        .expect("prepared review request");
    report
        .validate_against_request(revised_request, None)
        .map_err(FwError::ContractViolation)?;
    if report.normalized_input_sha256 != prepared.lineage.normalized_input_sha256 {
        return Err(SpeakerReviewRevisionError::RecordingMismatch.into());
    }
    let changed_segments = source
        .result
        .segments
        .iter()
        .zip(&result.segments)
        .filter(|(before, after)| before.speaker != after.speaker)
        .count();
    log.push(
        "review",
        "review.revised",
        "recomputed speaker attribution without rerunning ASR",
        json!({
            "source_run_id": source.run_id,
            "changed_segments": changed_segments,
            "segments": result.segments.len(),
            "projection_basis": prepared.lineage.projection_basis,
        }),
    );
    checkpoint_or_emit("persist", pcx, log)?;
    let mut replay = prepared.replay;
    replay.input_content_hash = inter.normalized_input_sha256;
    let mut report = RunReport {
        run_id: run_id.to_owned(),
        trace_id: trace_id.to_owned(),
        started_at_rfc3339: started_at.to_owned(),
        finished_at_rfc3339: Utc::now().to_rfc3339(),
        input_path: inter
            .input_path
            .as_ref()
            .map_or_else(String::new, |path| path.display().to_string()),
        normalized_wav_path: inter
            .normalized_wav
            .as_ref()
            .map_or_else(String::new, |path| path.display().to_string()),
        request: prepared.request,
        result,
        events: Vec::new(),
        warnings: inter.warnings,
        evidence: pcx.evidence().to_vec(),
        replay,
    };
    log.mark_stage_start();
    log.push(
        "persist",
        "persist.start",
        "writing the speaker revision as a new run",
        json!({"budget_ms": stage_budgets.persist_ms}),
    );
    report.events = log.events.clone();
    let persisted = report.clone();
    let persist_db = report.request.db_path.clone();
    let persist_token = pcx.named_stage_token("persist", stage_budgets.persist_ms);
    if let Err(error) =
        commit_speaker_revision(stage_budgets.persist_ms, persist_token, move || {
            let store = RunStore::open(&persist_db)?;
            store.persist_report_cancellable(&persisted, Some(&persist_token))
        })
    {
        let code = stage_failure_code("persist", &error);
        log.push(
            "persist",
            &code,
            stage_failure_message(&error, "failed to persist speaker revision"),
            json!({"error": error.to_string()}),
        );
        return retain_completed_transcript(
            Err(error),
            completed_transcript_snapshot(Some(&report.result), Some("diarize"), run_id, "persist"),
        );
    }
    log.push(
        "persist",
        "persist.ok",
        "speaker revision persisted; source run retained",
        json!({"source_run_id": source.run_id}),
    );
    report.events = log.events.clone();
    Ok(report)
}

/// The durable transaction is the final authority for a revision's outcome.
/// Ordinary stage runners reject a result that arrives after cancellation or
/// a deadline, even after joining its worker. Once persistence has committed,
/// that fence must not tell the caller to retry an already-created revision.
fn commit_speaker_revision<F>(budget_ms: u64, token: CancellationToken, persist: F) -> FwResult<()>
where
    F: FnOnce() -> FwResult<()> + Send + 'static,
{
    use std::sync::atomic::{AtomicBool, Ordering};

    let committed = Arc::new(AtomicBool::new(false));
    let worker_committed = Arc::clone(&committed);
    let outcome = run_stage_with_token_budget("persist", budget_ms, token, move || {
        persist()?;
        worker_committed.store(true, Ordering::Release);
        Ok(())
    });
    if committed.load(Ordering::Acquire) {
        Ok(())
    } else {
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{InputSource, SpeakerQueryAnswer};

    fn test_engine(root: &Path) -> FrankenWhisperEngine {
        FrankenWhisperEngine {
            runtime: RuntimeBuilder::new()
                .worker_threads(1)
                .blocking_threads(1, 2)
                .build()
                .expect("review runtime"),
            state_root: root.to_owned(),
            pipeline_config: PipelineConfig::default(),
        }
    }

    fn seed_review_source(root: &Path) -> RunReport {
        let input = root.join("source.wav");
        let samples: Vec<_> = (0..96_000)
            .map(|index| {
                (index as f32 * 120.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.35
            })
            .collect();
        audio::write_normalized_wav_16k_mono_with_checkpoint(&input, &samples, &|| Ok(()))
            .expect("original recording");
        let normalized_dir = root.join("source-normalized");
        fs::create_dir_all(&normalized_dir).unwrap();
        // Reapply the same normalization to the original input during review.
        // A second normalization of this output need not preserve WAV bytes.
        let normalized =
            audio::normalize_to_wav(&input, &normalized_dir).expect("source normalization");
        let (samples, hash) =
            audio::read_normalized_wav_16k_mono_with_hash_and_checkpoint(&normalized, &|| Ok(()))
                .expect("source waveform and exact hash");
        let mut source = crate::review::tests::source_fixture();
        source.request.input = InputSource::File {
            path: input.clone(),
        };
        source.request.db_path = root.join("review.sqlite3");
        source.request.backend_params.threads = Some(1);
        source.request.backend_params.no_gpu = true;
        source
            .result
            .diarization
            .as_mut()
            .unwrap()
            .normalized_input_sha256 = hash.clone();
        source.replay.input_content_hash = Some(hash.clone());
        let mut original_review = crate::review::tests::revision_options(&source).review;
        original_review.answers[0].speaker_ref = "earlier-speaker".to_owned();
        original_review.answers[0].confidence = 1.0;
        let request = DiarizationRequest {
            engine: DiarizationEngine::Acoustic,
            fallback: DiarizationFallbackPolicy::Acoustic,
            speaker_count: SpeakerCountRequest::HardConstraint { count: 1 },
            known_intervals: original_review.compile_intervals().unwrap(),
            speaker_review: Some(original_review),
            enrollment_edge_guard_ms: 0,
            ..DiarizationRequest::default()
        };
        let boundaries = AcousticBoundaryHints {
            speech_regions_ms: vec![(0, 6_000)],
            ..AcousticBoundaryHints::default()
        };
        let (report, projection) = diarization::diarize_acoustic_pcm(
            diarization::AcousticDiarizationInput {
                samples: &samples,
                normalized_input_sha256: &hash,
                segments: &source.result.segments,
                word_aligned: false,
                request: &request,
                boundary_hints: &boundaries,
            },
            || false,
        )
        .expect("actual source diarization");
        apply_native_diarization_projection(&mut source.result, projection, report);
        source.request.backend_params.acoustic_diarization = Some(request);
        source.validate().expect("authenticated source report");
        let artifact = root.join("source.txt");
        fs::write(&artifact, b"original exported transcript\n").unwrap();
        source.result.artifact_paths = vec![artifact.display().to_string()];
        let report = RunReport {
            run_id: source.run_id,
            trace_id: "source-trace".to_owned(),
            started_at_rfc3339: "2026-12-14T10:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-12-14T10:00:01Z".to_owned(),
            input_path: input.display().to_string(),
            normalized_wav_path: normalized.display().to_string(),
            request: source.request,
            result: source.result,
            events: Vec::new(),
            warnings: source.warnings,
            evidence: Vec::new(),
            replay: source.replay,
        };
        RunStore::open(&report.request.db_path)
            .unwrap()
            .persist_report(&report)
            .expect("persist actual source run");
        report
    }

    fn correction_options(source: &RunReport) -> SpeakerReviewRevisionRequest {
        let mut review = RunStore::open(&source.request.db_path)
            .unwrap()
            .load_speaker_review_for_correction(&source.run_id)
            .unwrap()
            .unwrap();
        review.answers.push(SpeakerQueryAnswer {
            query_id_sha256: review.queries[0].query_id_sha256.clone(),
            speaker_ref: "corrected-speaker".to_owned(),
            confidence: 1.0,
            policy: KnownSpeakerPolicy::HardMustLink,
        });
        SpeakerReviewRevisionRequest {
            source_run_id: source.run_id.clone(),
            review,
            input_override: None,
            db_path: source.request.db_path.clone(),
            timeout_ms: Some(60_000),
        }
    }

    #[test]
    fn stored_review_revision_reruns_acoustics_preserves_asr_and_persists_lineage() {
        let directory = tempfile::tempdir().unwrap();
        let source = seed_review_source(directory.path());
        let store = RunStore::open(&source.request.db_path).unwrap();
        let original = store
            .load_speaker_review_source(&source.run_id)
            .unwrap()
            .unwrap();
        let original_snapshot = serde_json::to_value((
            &original.request,
            &original.result,
            &original.replay,
            &original.warnings,
        ))
        .unwrap();
        // Source ASR is intentionally unavailable. Its historical word-unit
        // summary survives regrouping, but does not contain the word timings.
        assert_eq!(
            source.request.model.as_deref(),
            Some("unavailable-source-asr-model")
        );
        assert!(has_canonical_word_alignment(&source.result.raw_output));
        let mut options = correction_options(&source);
        let relocated = directory.path().join("relocated.wav");
        fs::copy(&source.input_path, &relocated).unwrap();
        options.input_override = Some(relocated.clone());
        let engine = test_engine(directory.path());
        let (event_tx, event_rx) = mpsc::channel();
        let revised = engine
            .apply_speaker_review_with_stream_cancellable(options, event_tx, RunCancel::new())
            .expect("speaker-only revision without an ASR model");
        assert_ne!(revised.run_id, source.run_id);
        original.validate_reused_asr(&revised.result).unwrap();
        assert_eq!(revised.result.segments.len(), 1);
        assert_eq!(
            revised.result.segments[0].speaker.as_deref(),
            Some("corrected-speaker")
        );
        assert_eq!(
            revised.input_path,
            relocated.display().to_string(),
            "the explicit relocated original is used"
        );
        assert!(revised.result.artifact_paths.is_empty());
        assert!(revised.request.backend_params.output_formats.is_empty());
        assert_eq!(
            fs::read(&source.result.artifact_paths[0]).unwrap(),
            b"original exported transcript\n"
        );
        assert_eq!(
            serde_json::to_value(&revised.replay).unwrap(),
            serde_json::to_value(&source.replay).unwrap(),
            "the original ASR identity and payload hash remain authoritative"
        );
        let diarization = revised.result.diarization.as_ref().unwrap();
        assert_eq!(diarization.implementation, "native-acoustic-v2");
        assert_eq!(diarization.hint_evidence.len(), 1);
        assert_eq!(
            diarization.hint_evidence[0].speaker_ref,
            "corrected-speaker"
        );
        assert!(
            diarization
                .profiles
                .iter()
                .all(|profile| profile.speaker_ref != "earlier-speaker")
        );
        let lineage = revised
            .events
            .iter()
            .find(|event| event.code == "review.asr_reused")
            .expect("durable source lineage");
        assert_eq!(lineage.payload["source_run_id"], source.run_id);
        assert_eq!(lineage.payload["projection_basis"], "stored_segments");
        assert_eq!(
            lineage.payload["source_snapshot_sha256"]
                .as_str()
                .unwrap()
                .len(),
            64
        );
        assert!(revised.events.iter().all(|event| !matches!(
            event.stage.as_str(),
            "backend" | "acceleration" | "align" | "punctuate" | "export"
        )));
        assert_eq!(
            event_rx
                .try_iter()
                .map(|event| event.event.code)
                .collect::<Vec<_>>(),
            revised
                .events
                .iter()
                .map(|event| event.code.clone())
                .collect::<Vec<_>>()
        );
        let unchanged = store
            .load_speaker_review_source(&source.run_id)
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::to_value((
                &unchanged.request,
                &unchanged.result,
                &unchanged.replay,
                &unchanged.warnings,
            ))
            .unwrap(),
            original_snapshot
        );
        let retained = store.load_run_details(&revised.run_id).unwrap().unwrap();
        assert!(retained.events.iter().any(|event| {
            event.code == "review.asr_reused" && event.payload == lineage.payload
        }));
        let mut reopened = store
            .load_speaker_review_for_correction(&revised.run_id)
            .unwrap()
            .unwrap();
        assert!(reopened.answers.is_empty());
        assert_eq!(reopened.known_intervals.len(), 1);
        assert_eq!(reopened.known_intervals[0].speaker_ref, "corrected-speaker");
        assert_eq!(
            reopened.queries,
            source
                .request
                .backend_params
                .acoustic_diarization
                .as_ref()
                .unwrap()
                .speaker_review
                .as_ref()
                .unwrap()
                .queries
        );
        assert_eq!(store.list_recent_runs(10).unwrap().len(), 2);
        reopened.retracted_query_ids = vec![reopened.queries[0].query_id_sha256.clone()];
        let retraction = reopened.clone();
        let withdrawn = engine
            .apply_speaker_review(SpeakerReviewRevisionRequest {
                source_run_id: revised.run_id.clone(),
                review: reopened,
                input_override: None,
                db_path: source.request.db_path.clone(),
                timeout_ms: Some(60_000),
            })
            .expect("retraction-only revision reruns real acoustic diarization");
        assert_ne!(withdrawn.run_id, revised.run_id);
        original.validate_reused_asr(&withdrawn.result).unwrap();
        let withdrawn_request = withdrawn
            .request
            .backend_params
            .acoustic_diarization
            .as_ref()
            .unwrap();
        assert!(withdrawn_request.known_intervals.is_empty());
        assert_eq!(withdrawn_request.speaker_review.as_ref(), Some(&retraction));
        let withdrawn_report = withdrawn.result.diarization.as_ref().unwrap();
        assert_eq!(withdrawn_report.implementation, "native-acoustic-v2");
        assert!(withdrawn_report.hint_document_sha256.is_none());
        assert!(withdrawn_report.hint_evidence.is_empty());
        assert!(withdrawn_report.profiles.iter().all(|profile| {
            !profile.anchored
                && !matches!(
                    profile.speaker_ref.as_str(),
                    "earlier-speaker" | "corrected-speaker"
                )
        }));
        assert!(withdrawn_report.turns.iter().all(|turn| {
            !turn.hard_hint_attributed
                && !matches!(
                    turn.speaker_ref.as_deref(),
                    Some("earlier-speaker" | "corrected-speaker")
                )
        }));
        withdrawn_report
            .validate_against_request(withdrawn_request, Some(6_000))
            .expect("zero current hints retain a valid audited acoustic report");
        let withdrawn_lineage = withdrawn
            .events
            .iter()
            .find(|event| event.code == "review.asr_reused")
            .unwrap();
        assert_eq!(withdrawn_lineage.payload["source_run_id"], revised.run_id);
        assert_eq!(
            withdrawn_lineage.payload["source_hint_document_sha256"],
            serde_json::to_value(&diarization.hint_document_sha256).unwrap()
        );
        assert_eq!(
            withdrawn_lineage.payload["revised_hint_document_sha256"],
            crate::model::speaker_hint_document_sha256(withdrawn_request)
        );
        let persisted = store
            .load_speaker_review_source(&withdrawn.run_id)
            .unwrap()
            .unwrap();
        assert_eq!(
            persisted
                .request
                .backend_params
                .acoustic_diarization
                .as_ref(),
            Some(withdrawn_request)
        );
        assert_eq!(
            persisted.result.diarization.as_ref(),
            Some(withdrawn_report)
        );
        let unchanged_corrected = store
            .load_speaker_review_source(&revised.run_id)
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::to_value((
                &unchanged_corrected.request,
                &unchanged_corrected.result,
                &unchanged_corrected.replay,
            ))
            .unwrap(),
            serde_json::to_value((&revised.request, &revised.result, &revised.replay)).unwrap()
        );
        assert_eq!(store.list_recent_runs(10).unwrap().len(), 3);
        assert!(
            PipelineConfig::new(vec![
                PipelineStage::Ingest,
                PipelineStage::Normalize,
                PipelineStage::Diarize,
            ])
            .validate()
            .is_err(),
            "ordinary pipelines still require Backend before Diarize"
        );
    }

    #[test]
    fn stored_review_revision_rejects_other_audio_and_cancellation_without_new_runs() {
        let directory = tempfile::tempdir().unwrap();
        let source = seed_review_source(directory.path());
        let engine = test_engine(directory.path());
        let other_audio = directory.path().join("other.wav");
        audio::write_normalized_wav_16k_mono_with_checkpoint(
            &other_audio,
            &vec![0.0; 96_000],
            &|| Ok(()),
        )
        .unwrap();
        let mut options = correction_options(&source);
        options.input_override = Some(other_audio);
        let (event_tx, event_rx) = mpsc::channel();
        let error = engine
            .apply_speaker_review_with_stream_cancellable(options, event_tx, RunCancel::new())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("speaker_review.recording_mismatch")
        );
        assert!(
            event_rx
                .try_iter()
                .all(|event| event.event.code != "diarize.start")
        );
        let cancel = RunCancel::new();
        cancel.cancel();
        let error = engine
            .apply_speaker_review_cancellable(correction_options(&source), cancel)
            .unwrap_err();
        assert!(matches!(error.root_cause(), FwError::Cancelled(_)));
        let mut missing = correction_options(&source);
        missing.db_path = directory.path().join("missing/history.sqlite3");
        let missing_path = missing.db_path.clone();
        assert!(
            engine
                .apply_speaker_review(missing)
                .unwrap_err()
                .to_string()
                .contains("speaker_review.source_not_found")
        );
        assert!(!missing_path.exists());
        assert!(!missing_path.parent().unwrap().exists());
        assert_eq!(
            RunStore::open(&source.request.db_path)
                .unwrap()
                .list_recent_runs(10)
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn committed_speaker_revision_is_successful_when_cancellation_arrives_after_commit() {
        let directory = tempfile::tempdir().unwrap();
        let source = seed_review_source(directory.path());
        let mut revision = source.clone();
        revision.run_id = "committed-revision".to_owned();
        let db = source.request.db_path.clone();
        let cancel = RunCancel::new();
        let mut pcx = PipelineCx::new(None);
        pcx.run_cancel = Some(cancel);
        let token = pcx.named_stage_token("persist", 20_000);
        commit_speaker_revision(20_000, token, move || {
            RunStore::open(&db)?.persist_report_cancellable(&revision, Some(&token))?;
            cancel.cancel();
            Ok(())
        })
        .expect("a completed commit must not be reported as cancelled");
        assert!(token.checkpoint().is_err());
        let store = RunStore::open(&source.request.db_path).unwrap();
        assert!(
            store
                .load_run_details("committed-revision")
                .unwrap()
                .is_some()
        );
        let mut rejected = source.clone();
        rejected.run_id = "cancelled-revision".to_owned();
        let db = source.request.db_path.clone();
        let error = commit_speaker_revision(20_000, token, move || {
            RunStore::open(&db)?.persist_report_cancellable(&rejected, Some(&token))
        })
        .unwrap_err();
        assert!(matches!(error.root_cause(), FwError::Cancelled(_)));
        assert!(
            store
                .load_run_details("cancelled-revision")
                .unwrap()
                .is_none()
        );
    }
}
