//! Bounded, session-owned speaker evidence for the live listen driver.
//!
//! One authenticated Sortformer graph, recurrent cache, frontend, and activity
//! state span the entire received 16 kHz stream, including silence. Published
//! coverage never revises committed transcript text. If input continuity or a
//! queue bound is lost, this lane stops for the session instead of restarting
//! speaker identities or silently skipping audio. No audio or embeddings are
//! retained by the event contract.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{Value, json};

use crate::error::{FwError, FwResult};
use crate::sortformer_inference::{
    SORTFORMER_SAMPLE_RATE_HZ, SORTFORMER_SPEAKER_LANES, SORTFORMER_STREAM_FRONTEND_VERSION,
    SortformerPcm, SortformerStreamingSession, SortformerStreamingUpdate,
};

const PACKET_SAMPLES: usize = SORTFORMER_SAMPLE_RATE_HZ;
const INPUT_QUEUE_SAMPLES: usize = 60 * SORTFORMER_SAMPLE_RATE_HZ;
const RESULT_QUEUE_BOUND: usize = 8;
const MAX_UPDATE_SAMPLES: u64 = 30 * SORTFORMER_SAMPLE_RATE_HZ as u64;
pub(crate) const MAX_TURNS_PER_UPDATE: usize = 4 * 376;
const WAIT_SLICE: Duration = Duration::from_millis(25);

/// Live capture cannot wait for inference. Unpaced recordings can slow their
/// producer instead, preserving every sample without growing either queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ListenDiarizationMode {
    Live,
    Replay,
}

impl ListenDiarizationMode {
    /// Only an unlimited replay may wait for speaker inference. A session
    /// with an explicit wall-clock budget must keep admission nonblocking so
    /// its driver can reach the next deadline check.
    pub(crate) fn for_session(unpaced_replay: bool, max_seconds: f64) -> Self {
        if unpaced_replay && max_seconds == 0.0 {
            Self::Replay
        } else {
            Self::Live
        }
    }
}

/// Explicit opt-in live speaker settings. The default source is the verified
/// package provisioned by `fw pull sortformer`; explicit files must be paired.
#[derive(Clone)]
pub struct ListenDiarizationConfig {
    pub receipt: Option<PathBuf>,
    pub package: Option<PathBuf>,
    pub drain_sec: f64,
}

impl Default for ListenDiarizationConfig {
    fn default() -> Self {
        Self {
            receipt: None,
            package: None,
            drain_sec: 10.0,
        }
    }
}

impl std::fmt::Debug for ListenDiarizationConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ListenDiarizationConfig")
            .field("explicit_package", &self.package.is_some())
            .field("drain_sec", &self.drain_sec)
            .finish()
    }
}

impl ListenDiarizationConfig {
    pub fn validate(&self) -> FwResult<()> {
        if self.receipt.is_some() != self.package.is_some() {
            return Err(FwError::InvalidRequest(
                "live diarization receipt and package must be supplied together".to_owned(),
            ));
        }
        if !self.drain_sec.is_finite() || !(0.0..=3_600.0).contains(&self.drain_sec) {
            return Err(FwError::InvalidRequest(
                "live diarization drain_sec must be finite and within 0..=3600 seconds".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Path-free provenance and resource limits carried by session_start.
#[derive(Debug, Clone, Serialize)]
pub struct ListenDiarizationInfo {
    pub engine: &'static str,
    pub model_id: &'static str,
    pub model_sha256: &'static str,
    pub frontend_version: &'static str,
    pub normalization: &'static str,
    pub speaker_capacity: usize,
    pub capacity_status: &'static str,
    pub chunk_sec: f64,
    pub right_context_sec: f64,
    pub input_queue_sec: u64,
    pub result_queue_bound: usize,
}

impl Default for ListenDiarizationInfo {
    fn default() -> Self {
        Self {
            engine: "sortformer",
            model_id: crate::sortformer_conformance::SORTFORMER_MODEL_ID,
            model_sha256: crate::sortformer_conformance::SORTFORMER_PACKAGE_SHA256,
            frontend_version: SORTFORMER_STREAM_FRONTEND_VERSION,
            normalization: "finite_pcm_clamped_to_unit_interval",
            speaker_capacity: SORTFORMER_SPEAKER_LANES,
            capacity_status: "four_lane_capped_output_true_speaker_count_unknown",
            chunk_sec: 27.2,
            right_context_sec: 3.2,
            input_queue_sec: 60,
            result_queue_bound: RESULT_QUEUE_BOUND,
        }
    }
}

/// One model-native speaker interval, clipped to an update's coverage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListenDiarizationTurn {
    pub start_sample: u64,
    pub end_sample: u64,
    pub speaker: usize,
}

/// Immutable speaker coverage in the received session PCM's sample clock.
/// Adjacent updates have touching coverage bounds. Cross-speaker overlap is
/// preserved; an empty turn list never means that coverage was omitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListenDiarizationCoverage {
    pub revision: u64,
    pub start_sample: u64,
    pub end_sample: u64,
    pub turns: Vec<ListenDiarizationTurn>,
}

impl ListenDiarizationCoverage {
    /// Shared geometry gate for the producer and robot-stream validator.
    pub(crate) fn validate_after(&self, previous_end: u64, previous_revision: u64) -> FwResult<()> {
        let invalid = || {
            FwError::ContractViolation(
                "invalid live speaker coverage geometry or revision".to_owned(),
            )
        };
        if self.start_sample != previous_end
            || self.end_sample <= self.start_sample
            || self.end_sample - self.start_sample > MAX_UPDATE_SAMPLES
            || previous_revision.checked_add(1) != Some(self.revision)
            || self.turns.len() > MAX_TURNS_PER_UPDATE
        {
            return Err(invalid());
        }
        let mut lane_ends = [self.start_sample; SORTFORMER_SPEAKER_LANES];
        let mut previous_key = None;
        for turn in &self.turns {
            let key = (turn.start_sample, turn.end_sample, turn.speaker);
            if turn.speaker >= SORTFORMER_SPEAKER_LANES
                || turn.start_sample < self.start_sample
                || turn.end_sample > self.end_sample
                || turn.end_sample <= turn.start_sample
                || turn.start_sample < lane_ends[turn.speaker]
                || previous_key.is_some_and(|previous| previous > key)
            {
                return Err(invalid());
            }
            lane_ends[turn.speaker] = turn.end_sample;
            previous_key = Some(key);
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) enum ListenDiarizationEvent {
    Coverage(ListenDiarizationCoverage),
    Warning { reason: &'static str, detail: Value },
}

struct AudioPacket {
    samples: Vec<f32>,
}

#[derive(Default)]
struct QueueState {
    packets: VecDeque<AudioPacket>,
    queued_samples: usize,
    results: VecDeque<ListenDiarizationCoverage>,
    warning: Option<(&'static str, Value)>,
    submitted_end: u64,
    covered_end: u64,
    revision: u64,
    finishing: bool,
    stopped: bool,
    worker_exited: bool,
}

struct Shared {
    state: Mutex<QueueState>,
    changed: Condvar,
    abort: AtomicBool,
    mode: ListenDiarizationMode,
}

impl Shared {
    fn stop(&self, reason: Option<(&'static str, Value)>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.stop_locked(&mut state, reason);
    }

    fn stop_locked(&self, state: &mut QueueState, reason: Option<(&'static str, Value)>) {
        if !state.stopped {
            if let Some((reason, detail)) = reason {
                state.warning = Some((
                    reason,
                    json!({
                        "action": "disabled_for_session",
                        "covered_through_sample": state.covered_end,
                        "submitted_through_sample": state.submitted_end,
                        "sample_rate_hz": SORTFORMER_SAMPLE_RATE_HZ,
                        "detail": detail,
                    }),
                ));
            }
            state.stopped = true;
            state.packets.clear();
            state.queued_samples = 0;
        }
        self.abort.store(true, Ordering::Release);
        self.changed.notify_all();
    }
}

enum DecoderInput<'a> {
    Pcm(&'a [f32]),
    Finish,
}

type SpeakerDecoder = Box<
    dyn FnMut(
            DecoderInput<'_>,
            &(dyn Fn() -> FwResult<()> + Sync),
        ) -> FwResult<Vec<SortformerStreamingUpdate>>
        + Send,
>;

/// Session-loop handle. Inference never holds the queue lock; input and result
/// memory are bounded independently. Drop signals cancellation without joining
/// a potentially busy compute thread.
pub(crate) struct ListenDiarizationLane {
    shared: Arc<Shared>,
    drain: Duration,
}

impl ListenDiarizationLane {
    /// Authenticate and load before capture begins. Explicit opt-in failures
    /// are errors, not a silent switch to an unrequested speaker engine.
    pub(crate) fn open(
        config: &ListenDiarizationConfig,
        compute_threads: usize,
        mode: ListenDiarizationMode,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Self> {
        config.validate()?;
        if compute_threads == 0 {
            return Err(FwError::InvalidRequest(
                "live diarization compute_threads must be positive".to_owned(),
            ));
        }
        checkpoint()?;
        let (receipt, package_path) = match (&config.receipt, &config.package) {
            (Some(receipt), Some(package)) => (receipt.clone(), package.clone()),
            _ => {
                let cached =
                    crate::model_distribution::resolve_cached_sortformer_with_cancel(|| {
                        checkpoint().is_err()
                    })
                    .map_err(|error| match error {
                        error @ FwError::Cancelled(_) => checkpoint().err().unwrap_or(error),
                        other => crate::model_distribution::name_install_command(
                            other,
                            "the Sortformer speaker model",
                            "sortformer",
                        ),
                    })?;
                (cached.receipt_path, cached.package_path)
            }
        };
        let package =
            crate::sortformer_conformance::load_verified_sortformer_package_with_checkpoint(
                &receipt,
                &package_path,
                checkpoint,
            )?;
        let mut session = crate::native_engine::with_compute_threads(compute_threads, || {
            SortformerStreamingSession::from_verified_package_with_checkpoint(&package, checkpoint)
        })??;
        checkpoint()?;
        let decoder: SpeakerDecoder = Box::new(move |input, checkpoint| {
            crate::native_engine::with_compute_threads(compute_threads, || match input {
                DecoderInput::Pcm(samples) => {
                    session.push_pcm_with_checkpoint(SortformerPcm::mono_16khz(samples), checkpoint)
                }
                DecoderInput::Finish => session.finish_with_checkpoint(checkpoint),
            })?
        });
        Self::spawn_with_mode(Duration::from_secs_f64(config.drain_sec), mode, decoder)
    }

    #[cfg(test)]
    fn spawn(drain: Duration, decoder: SpeakerDecoder) -> FwResult<Self> {
        Self::spawn_with_mode(drain, ListenDiarizationMode::Live, decoder)
    }

    fn spawn_with_mode(
        drain: Duration,
        mode: ListenDiarizationMode,
        mut decoder: SpeakerDecoder,
    ) -> FwResult<Self> {
        let shared = Arc::new(Shared {
            state: Mutex::new(QueueState::default()),
            changed: Condvar::new(),
            abort: AtomicBool::new(false),
            mode,
        });
        let worker_shared = Arc::clone(&shared);
        let caller_cx = asupersync::Cx::current();
        std::thread::Builder::new()
            .name("fw-live-speakers".to_owned())
            .spawn(move || {
                let _caller = asupersync::Cx::set_current(caller_cx);
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_worker(&worker_shared, &mut decoder)
                }));
                match outcome {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) if !worker_shared.abort.load(Ordering::Acquire) => {
                        worker_shared.stop(Some((
                            "diarization_decode_failed",
                            json!({"code": error.error_code()}),
                        )));
                    }
                    Ok(Err(_)) => {}
                    Err(_) => worker_shared.stop(Some((
                        "diarization_worker_failed",
                        json!({"cause": "worker_panicked"}),
                    ))),
                }
                let mut state = worker_shared
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                state.worker_exited = true;
                state.packets.clear();
                state.queued_samples = 0;
                worker_shared.changed.notify_all();
            })?;
        Ok(Self { shared, drain })
    }

    /// Admission of contiguous raw 16 kHz mono PCM. Live capture never waits;
    /// replay backpressures its producer and emits pending results while it
    /// waits, so a full result queue cannot deadlock a full input queue.
    /// Packets are
    /// coalesced up to one second so tiny capture reads cannot grow metadata
    /// independently of the fixed sample budget. Finite resampler overshoot is
    /// clamped only in this lane's copy, without changing source PCM or its
    /// sample clock. False means the lane stopped.
    pub(crate) fn submit_with_events(
        &self,
        start_sample: u64,
        pcm: &[f32],
        is_cancelled: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(ListenDiarizationEvent) -> FwResult<()>,
    ) -> FwResult<bool> {
        if is_cancelled() {
            self.shared.stop(Some(("diarization_cancelled", json!({}))));
            return Ok(false);
        }
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.stopped || state.finishing || state.worker_exited {
            return Ok(false);
        }
        if start_sample != state.submitted_end {
            self.shared.stop_locked(
                &mut state,
                Some((
                    "diarization_audio_gap",
                    json!({"received_start_sample": start_sample}),
                )),
            );
            return Ok(false);
        }
        let Some(end) = u64::try_from(pcm.len())
            .ok()
            .and_then(|len| start_sample.checked_add(len))
        else {
            self.shared.stop_locked(
                &mut state,
                Some((
                    "diarization_audio_invalid",
                    json!({"cause": "sample_clock_overflow"}),
                )),
            );
            return Ok(false);
        };
        if self.shared.mode == ListenDiarizationMode::Live
            && pcm.len() > INPUT_QUEUE_SAMPLES.saturating_sub(state.queued_samples)
        {
            self.shared.stop_locked(
                &mut state,
                Some((
                    "diarization_input_overrun",
                    json!({"queued_sample_bound": INPUT_QUEUE_SAMPLES}),
                )),
            );
            return Ok(false);
        }
        if pcm.iter().any(|sample| !sample.is_finite()) {
            self.shared.stop_locked(
                &mut state,
                Some((
                    "diarization_audio_invalid",
                    json!({"cause": "nonfinite_pcm"}),
                )),
            );
            return Ok(false);
        }
        let mut remaining = pcm;
        while !remaining.is_empty() {
            if state.stopped || state.finishing || state.worker_exited {
                return Ok(false);
            }
            if is_cancelled() {
                self.shared
                    .stop_locked(&mut state, Some(("diarization_cancelled", json!({}))));
                return Ok(false);
            }
            if self.shared.mode == ListenDiarizationMode::Replay {
                if let Some(event) = take_event(&mut state) {
                    self.shared.changed.notify_all();
                    drop(state);
                    if let Err(error) = emit(event) {
                        self.shared.stop(None);
                        return Err(error);
                    }
                    state = self
                        .shared
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    continue;
                }
                if state.queued_samples == INPUT_QUEUE_SAMPLES {
                    (state, _) = self
                        .shared
                        .changed
                        .wait_timeout(state, WAIT_SLICE)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    continue;
                }
            }
            if state
                .packets
                .back()
                .is_none_or(|packet| packet.samples.len() == PACKET_SAMPLES)
            {
                let mut samples = Vec::new();
                if samples.try_reserve_exact(PACKET_SAMPLES).is_err()
                    || state.packets.try_reserve(1).is_err()
                {
                    self.shared.stop_locked(
                        &mut state,
                        Some((
                            "diarization_resource_limit",
                            json!({"cause": "input_allocation"}),
                        )),
                    );
                    return Ok(false);
                }
                state.packets.push_back(AudioPacket { samples });
            }
            let available = INPUT_QUEUE_SAMPLES - state.queued_samples;
            let packet = state.packets.back_mut().expect("an input packet exists");
            let count = remaining
                .len()
                .min(PACKET_SAMPLES - packet.samples.len())
                .min(available);
            packet.samples.extend(
                remaining[..count]
                    .iter()
                    .map(|&sample| sample.clamp(-1.0, 1.0)),
            );
            remaining = &remaining[count..];
            state.queued_samples += count;
            // The complete end was checked before admission. Updating the
            // watermark per packet preserves its exact prefix on cancellation.
            state.submitted_end += count as u64;
            self.shared.changed.notify_all();
        }
        debug_assert_eq!(state.submitted_end, end);
        Ok(true)
    }

    #[cfg(test)]
    fn submit(&self, start_sample: u64, pcm: &[f32], is_cancelled: &dyn Fn() -> bool) -> bool {
        self.submit_with_events(start_sample, pcm, is_cancelled, &mut |_| Ok(()))
            .expect("infallible test event sink")
    }

    /// Capture reports dropped frames in its native clock. Their exact position
    /// inside buffered audio is unavailable, so continuing the same speaker
    /// identity state would assert continuity the source cannot establish.
    pub(crate) fn capture_gap(&self, cumulative_dropped_frames: u64) {
        self.shared.stop(Some((
            "diarization_capture_overrun",
            json!({"cumulative_capture_frames_dropped": cumulative_dropped_frames}),
        )));
    }

    pub(crate) fn try_recv(&self) -> Option<ListenDiarizationEvent> {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let event = take_event(&mut state);
        if event.is_some() {
            self.shared.changed.notify_all();
        }
        event
    }

    /// Finish the frontend tail and drain before final session stats. No new
    /// submissions are accepted. Emit each event before waiting for more so
    /// the drain never accumulates a second result queue. A normal unpaced
    /// replay EOF waits until idle; live/error shutdown retains its deadline.
    pub(crate) fn finish_and_drain_with_events(
        &self,
        is_cancelled: &dyn Fn() -> bool,
        drain_until_idle: bool,
        emit: &mut dyn FnMut(ListenDiarizationEvent) -> FwResult<()>,
    ) -> FwResult<()> {
        let deadline = (!(drain_until_idle && self.shared.mode == ListenDiarizationMode::Replay))
            .then(|| Instant::now() + self.drain);
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.finishing = true;
        self.shared.changed.notify_all();
        loop {
            if let Some(event) = take_event(&mut state) {
                self.shared.changed.notify_all();
                drop(state);
                if let Err(error) = emit(event) {
                    self.shared.stop(None);
                    return Err(error);
                }
                state = self
                    .shared
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                continue;
            }
            if state.stopped || state.worker_exited {
                break;
            }
            if is_cancelled() {
                self.shared
                    .stop_locked(&mut state, Some(("diarization_cancelled", json!({}))));
                continue;
            }
            let now = Instant::now();
            if deadline.is_some_and(|deadline| now >= deadline) {
                self.shared.stop_locked(
                    &mut state,
                    Some((
                        "diarization_drain_timeout",
                        json!({"drain_sec": self.drain.as_secs_f64()}),
                    )),
                );
                continue;
            }
            let (next, _) = self
                .shared
                .changed
                .wait_timeout(
                    state,
                    deadline.map_or(WAIT_SLICE, |deadline| {
                        WAIT_SLICE.min(deadline.saturating_duration_since(now))
                    }),
                )
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
        }
        Ok(())
    }

    #[cfg(test)]
    fn finish_and_drain(&self, is_cancelled: &dyn Fn() -> bool) -> Vec<ListenDiarizationEvent> {
        let mut events = Vec::new();
        self.finish_and_drain_with_events(is_cancelled, false, &mut |event| {
            events.push(event);
            Ok(())
        })
        .expect("infallible test event sink");
        events
    }
}

impl Drop for ListenDiarizationLane {
    fn drop(&mut self) {
        self.shared.stop(None);
    }
}

fn take_event(state: &mut QueueState) -> Option<ListenDiarizationEvent> {
    if let Some(coverage) = state.results.pop_front() {
        return Some(ListenDiarizationEvent::Coverage(coverage));
    }
    state
        .warning
        .take()
        .map(|(reason, detail)| ListenDiarizationEvent::Warning { reason, detail })
}

fn run_worker(shared: &Shared, decoder: &mut SpeakerDecoder) -> FwResult<()> {
    let checkpoint = || {
        if shared.abort.load(Ordering::Acquire) {
            Err(FwError::Cancelled("live diarization stopped".to_owned()))
        } else {
            Ok(())
        }
    };
    let mut processed_end = 0_u64;
    loop {
        let packet = {
            let mut state = shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if state.stopped {
                    return Ok(());
                }
                if let Some(packet) = state.packets.pop_front() {
                    state.queued_samples -= packet.samples.len();
                    shared.changed.notify_all();
                    break Some(packet);
                }
                if state.finishing {
                    break None;
                }
                state = shared
                    .changed
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };
        checkpoint()?;
        let finishing = packet.is_none();
        let updates = match packet.as_ref() {
            Some(packet) => {
                processed_end = processed_end
                    .checked_add(packet.samples.len() as u64)
                    .ok_or_else(|| {
                        FwError::ContractViolation("live speaker sample clock overflow".to_owned())
                    })?;
                decoder(DecoderInput::Pcm(&packet.samples), &checkpoint)?
            }
            None => decoder(DecoderInput::Finish, &checkpoint)?,
        };
        // A one-second push can complete at most one full chunk; EOF can also
        // flush one final short chunk. Bound output even if a decoder regresses.
        if updates.len() > 2 {
            return Err(FwError::ContractViolation(
                "live speaker decoder returned too many coverage batches".to_owned(),
            ));
        }
        for update in updates {
            checkpoint()?;
            let mut state = shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if state.stopped {
                    return Ok(());
                }
                if state.results.len() < RESULT_QUEUE_BOUND {
                    break;
                }
                if shared.mode == ListenDiarizationMode::Live {
                    shared.stop_locked(
                        &mut state,
                        Some((
                            "diarization_result_overrun",
                            json!({"result_queue_bound": RESULT_QUEUE_BOUND}),
                        )),
                    );
                    return Ok(());
                }
                state = shared
                    .changed
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let coverage =
                checked_coverage(update, state.covered_end, processed_end, state.revision)?;
            state.covered_end = coverage.end_sample;
            state.revision = coverage.revision;
            state.results.push_back(coverage);
            shared.changed.notify_all();
        }
        if finishing {
            let state = shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.covered_end != processed_end {
                return Err(FwError::ContractViolation(
                    "live speaker EOF left unreported audio coverage".to_owned(),
                ));
            }
            return Ok(());
        }
    }
}

fn checked_coverage(
    update: SortformerStreamingUpdate,
    expected_start: u64,
    processed_end: u64,
    previous_revision: u64,
) -> FwResult<ListenDiarizationCoverage> {
    let invalid =
        || FwError::ContractViolation("invalid live speaker coverage geometry".to_owned());
    if update.end_sample > processed_end || update.turns.len() > MAX_TURNS_PER_UPDATE {
        return Err(invalid());
    }
    let mut turns = update
        .turns
        .into_iter()
        .map(|turn| ListenDiarizationTurn {
            start_sample: turn.start_sample,
            end_sample: turn.end_sample,
            speaker: turn.speaker,
        })
        .collect::<Vec<_>>();
    turns.sort_by_key(|turn| (turn.start_sample, turn.end_sample, turn.speaker));
    let coverage = ListenDiarizationCoverage {
        revision: previous_revision.checked_add(1).ok_or_else(invalid)?,
        start_sample: update.start_sample,
        end_sample: update.end_sample,
        turns,
    };
    coverage.validate_after(expected_start, previous_revision)?;
    Ok(coverage)
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{self, Receiver, Sender};

    use super::*;
    use crate::sortformer_inference::SortformerStreamingTurn;

    // These decoders exercise transport/lifecycle contracts without a model.
    // Their synthetic turns are not evidence of acoustic inference quality.
    fn immediate_decoder() -> SpeakerDecoder {
        let mut cursor = 0;
        Box::new(move |input, checkpoint| {
            checkpoint()?;
            let DecoderInput::Pcm(samples) = input else {
                return Ok(Vec::new());
            };
            let start_sample = cursor;
            cursor += samples.len() as u64;
            Ok(vec![SortformerStreamingUpdate {
                start_sample,
                end_sample: cursor,
                turns: vec![SortformerStreamingTurn {
                    start_sample,
                    end_sample: cursor,
                    speaker: 2,
                }],
            }])
        })
    }

    fn blocked_decoder() -> (SpeakerDecoder, Receiver<()>, Sender<()>) {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let mut entered_tx = Some(entered_tx);
        let mut next = immediate_decoder();
        let decoder: SpeakerDecoder = Box::new(move |input, checkpoint| {
            if let Some(entered_tx) = entered_tx.take() {
                entered_tx.send(()).expect("announce decoder entry");
                loop {
                    checkpoint()?;
                    match release_rx.recv_timeout(WAIT_SLICE) {
                        Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                    }
                }
            }
            next(input, checkpoint)
        });
        (decoder, entered_rx, release_tx)
    }

    fn wait_for(lane: &ListenDiarizationLane, condition: impl Fn(&QueueState) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut state = lane.shared.state.lock().expect("queue lock");
        while !condition(&state) {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "worker did not reach the expected state"
            );
            (state, _) = lane
                .shared
                .changed
                .wait_timeout(state, remaining)
                .expect("queue wakeup");
        }
    }

    fn drain_events(lane: &ListenDiarizationLane) -> Vec<ListenDiarizationEvent> {
        std::iter::from_fn(|| lane.try_recv()).collect()
    }

    fn assert_complete_coverage(events: &[ListenDiarizationEvent], end_sample: u64) {
        let mut expected_start = 0;
        let mut previous_revision = 0;
        for event in events {
            let ListenDiarizationEvent::Coverage(coverage) = event else {
                panic!("lossless replay must not degrade: {event:?}");
            };
            coverage
                .validate_after(expected_start, previous_revision)
                .expect("contiguous, consecutive coverage");
            expected_start = coverage.end_sample;
            previous_revision = coverage.revision;
        }
        assert_eq!(expected_start, end_sample, "every input sample is covered");
    }

    #[test]
    fn listen_diarization_lossless_mode_requires_unlimited_unpaced_replay() {
        assert_eq!(
            ListenDiarizationMode::for_session(true, 0.0),
            ListenDiarizationMode::Replay
        );
        for max_seconds in [0.001, 1.0, 3_600.0] {
            assert_eq!(
                ListenDiarizationMode::for_session(true, max_seconds),
                ListenDiarizationMode::Live,
                "explicit time budgets must keep input admission nonblocking"
            );
        }
        for max_seconds in [0.0, 1.0] {
            assert_eq!(
                ListenDiarizationMode::for_session(false, max_seconds),
                ListenDiarizationMode::Live,
                "microphone, stdin and paced replay remain live"
            );
        }
    }

    #[test]
    fn listen_diarization_replay_backpressures_input_without_losing_audio() {
        let (blocked, entered, release) = blocked_decoder();
        let mut blocked = blocked;
        let mut received = 0_usize;
        let sample_at = |index: usize| (index % 257) as f32 / 128.0 - 1.0;
        let decoder: SpeakerDecoder = Box::new(move |input, checkpoint| {
            if let DecoderInput::Pcm(samples) = &input {
                for (offset, &sample) in samples.iter().enumerate() {
                    assert_eq!(sample, sample_at(received + offset));
                }
                received += samples.len();
            }
            blocked(input, checkpoint)
        });
        let lane = Arc::new(
            ListenDiarizationLane::spawn_with_mode(
                Duration::ZERO,
                ListenDiarizationMode::Replay,
                decoder,
            )
            .expect("worker"),
        );
        let first = (0..PACKET_SAMPLES).map(sample_at).collect::<Vec<_>>();
        assert!(lane.submit(0, &first, &|| false));
        entered
            .recv_timeout(Duration::from_secs(5))
            .expect("first packet is decoding");

        let end = PACKET_SAMPLES + 2 * INPUT_QUEUE_SAMPLES + 137;
        let producer_lane = Arc::clone(&lane);
        let (done_tx, done_rx) = mpsc::channel();
        let producer = std::thread::spawn(move || {
            let source = (PACKET_SAMPLES..end).map(sample_at).collect::<Vec<_>>();
            let mut events = Vec::new();
            let mut emit = |event| {
                events.push(event);
                Ok(())
            };
            assert!(
                producer_lane
                    .submit_with_events(PACKET_SAMPLES as u64, &source, &|| false, &mut emit)
                    .expect("lossless admission")
            );
            producer_lane
                .finish_and_drain_with_events(&|| false, true, &mut emit)
                .expect("complete replay drain");
            done_tx.send(events).expect("return replay events");
        });
        wait_for(&lane, |state| state.queued_samples == INPUT_QUEUE_SAMPLES);
        assert!(matches!(done_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        {
            let state = lane.shared.state.lock().expect("queue lock");
            assert!(!state.stopped);
            assert_eq!(
                state.submitted_end,
                (PACKET_SAMPLES + INPUT_QUEUE_SAMPLES) as u64
            );
            assert!(state.packets.len() <= INPUT_QUEUE_SAMPLES / PACKET_SAMPLES);
        }
        release.send(()).expect("release decoder");
        let events = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("replay completes after producer resumes");
        producer.join().expect("producer thread");
        assert_complete_coverage(&events, end as u64);
        assert!(events.len() > RESULT_QUEUE_BOUND);
        wait_for(&lane, |state| state.worker_exited);
        assert_eq!(
            lane.shared.state.lock().expect("queue lock").queued_samples,
            0
        );
    }

    #[test]
    fn listen_diarization_replay_result_queue_waits_until_consumer_frees_capacity() {
        let lane = ListenDiarizationLane::spawn_with_mode(
            Duration::ZERO,
            ListenDiarizationMode::Replay,
            immediate_decoder(),
        )
        .expect("worker");
        let end = (RESULT_QUEUE_BOUND + 2) * PACKET_SAMPLES;
        assert!(lane.submit(0, &vec![0.0; end], &|| false));
        wait_for(&lane, |state| state.results.len() == RESULT_QUEUE_BOUND);
        {
            let state = lane.shared.state.lock().expect("queue lock");
            assert!(!state.stopped && !state.worker_exited);
            assert_eq!(
                state.covered_end,
                (RESULT_QUEUE_BOUND * PACKET_SAMPLES) as u64
            );
        }
        let mut events = vec![lane.try_recv().expect("first queued coverage")];
        wait_for(&lane, |state| {
            state.covered_end > (RESULT_QUEUE_BOUND * PACKET_SAMPLES) as u64
        });
        lane.finish_and_drain_with_events(&|| false, true, &mut |event| {
            events.push(event);
            Ok(())
        })
        .expect("replay output resumes");
        assert_complete_coverage(&events, end as u64);
    }

    #[test]
    fn listen_diarization_replay_input_wait_observes_cancellation() {
        let (decoder, entered, _release) = blocked_decoder();
        let lane = Arc::new(
            ListenDiarizationLane::spawn_with_mode(
                Duration::ZERO,
                ListenDiarizationMode::Replay,
                decoder,
            )
            .expect("worker"),
        );
        assert!(lane.submit(0, &vec![0.0; PACKET_SAMPLES], &|| false));
        entered
            .recv_timeout(Duration::from_secs(5))
            .expect("in-flight packet");
        assert!(lane.submit(
            PACKET_SAMPLES as u64,
            &vec![0.0; INPUT_QUEUE_SAMPLES],
            &|| false,
        ));
        let cancelled = Arc::new(AtomicBool::new(false));
        let producer_cancelled = Arc::clone(&cancelled);
        let producer_lane = Arc::clone(&lane);
        let (waiting_tx, waiting_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let producer = std::thread::spawn(move || {
            let polls = std::sync::atomic::AtomicUsize::new(0);
            let is_cancelled = || {
                if polls.fetch_add(1, Ordering::Relaxed) == 1 {
                    waiting_tx
                        .send(())
                        .expect("admission entered its wait loop");
                }
                producer_cancelled.load(Ordering::Acquire)
            };
            let result = producer_lane.submit_with_events(
                (PACKET_SAMPLES + INPUT_QUEUE_SAMPLES) as u64,
                &[0.0],
                &is_cancelled,
                &mut |_| Ok(()),
            );
            done_tx.send(result).expect("return cancelled admission");
        });
        waiting_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("producer is waiting for full input queue");
        assert!(matches!(done_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        cancelled.store(true, Ordering::Release);
        assert!(
            !done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("cancelled producer wakes")
                .expect("cancellation disables the lane")
        );
        producer.join().expect("producer thread");
        wait_for(&lane, |state| state.worker_exited);
        let events = drain_events(&lane);
        assert!(matches!(
            &events[..],
            [ListenDiarizationEvent::Warning {
                reason: "diarization_cancelled",
                ..
            }]
        ));
        assert_eq!(
            lane.shared.state.lock().expect("queue lock").queued_samples,
            0
        );
    }

    #[test]
    fn listen_diarization_replay_input_wait_wakes_on_worker_failure() {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let decoder: SpeakerDecoder = Box::new(move |_, checkpoint| {
            entered_tx.send(()).expect("decode entered");
            loop {
                checkpoint()?;
                match release_rx.recv_timeout(WAIT_SLICE) {
                    Ok(()) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            Err(FwError::InvalidRequest(
                "synthetic decoder failure".to_owned(),
            ))
        });
        let lane = Arc::new(
            ListenDiarizationLane::spawn_with_mode(
                Duration::ZERO,
                ListenDiarizationMode::Replay,
                decoder,
            )
            .expect("worker"),
        );
        assert!(lane.submit(0, &[0.0], &|| false));
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("decoder entered");
        let producer_lane = Arc::clone(&lane);
        let (done_tx, done_rx) = mpsc::channel();
        let producer = std::thread::spawn(move || {
            let result = producer_lane.submit_with_events(
                1,
                &vec![0.0; INPUT_QUEUE_SAMPLES + 1],
                &|| false,
                &mut |_| Ok(()),
            );
            done_tx.send(result).expect("return worker failure");
        });
        wait_for(&lane, |state| state.queued_samples == INPUT_QUEUE_SAMPLES);
        assert!(matches!(done_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        release_tx.send(()).expect("fail the decoder");
        assert!(
            !done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("producer observes worker failure")
                .expect("worker failure degrades the lane")
        );
        producer.join().expect("producer thread");
        let events = lane.finish_and_drain(&|| false);
        assert!(matches!(
            &events[..],
            [ListenDiarizationEvent::Warning {
                reason: "diarization_decode_failed",
                ..
            }]
        ));
    }

    #[test]
    fn listen_diarization_replay_eof_waits_for_tail_despite_zero_live_drain_budget() {
        let (decoder, entered, release) = blocked_decoder();
        let lane = Arc::new(
            ListenDiarizationLane::spawn_with_mode(
                Duration::ZERO,
                ListenDiarizationMode::Replay,
                decoder,
            )
            .expect("worker"),
        );
        assert!(lane.submit(0, &[0.0; 159], &|| false));
        entered
            .recv_timeout(Duration::from_secs(5))
            .expect("tail decode entered");
        let drainer_lane = Arc::clone(&lane);
        let (done_tx, done_rx) = mpsc::channel();
        let drainer = std::thread::spawn(move || {
            let mut events = Vec::new();
            drainer_lane
                .finish_and_drain_with_events(&|| false, true, &mut |event| {
                    events.push(event);
                    Ok(())
                })
                .expect("lossless EOF drain");
            done_tx.send(events).expect("return tail events");
        });
        wait_for(&lane, |state| state.finishing);
        assert!(matches!(done_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        release.send(()).expect("release EOF tail");
        let events = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("EOF completes");
        drainer.join().expect("drain thread");
        assert_complete_coverage(&events, 159);
    }

    #[test]
    fn listen_diarization_replay_eof_wait_observes_cancellation() {
        let (decoder, entered, _release) = blocked_decoder();
        let lane = Arc::new(
            ListenDiarizationLane::spawn_with_mode(
                Duration::ZERO,
                ListenDiarizationMode::Replay,
                decoder,
            )
            .expect("worker"),
        );
        assert!(lane.submit(0, &[0.0; 159], &|| false));
        entered
            .recv_timeout(Duration::from_secs(5))
            .expect("tail decode entered");
        let cancelled = Arc::new(AtomicBool::new(false));
        let drainer_cancelled = Arc::clone(&cancelled);
        let drainer_lane = Arc::clone(&lane);
        let (done_tx, done_rx) = mpsc::channel();
        let drainer = std::thread::spawn(move || {
            let mut events = Vec::new();
            drainer_lane
                .finish_and_drain_with_events(
                    &|| drainer_cancelled.load(Ordering::Acquire),
                    true,
                    &mut |event| {
                        events.push(event);
                        Ok(())
                    },
                )
                .expect("cancellable EOF drain");
            done_tx.send(events).expect("return cancelled drain");
        });
        wait_for(&lane, |state| state.finishing);
        assert!(matches!(done_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        cancelled.store(true, Ordering::Release);
        let events = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("cancelled EOF wakes");
        drainer.join().expect("drain thread");
        wait_for(&lane, |state| state.worker_exited);
        assert!(matches!(
            &events[..],
            [ListenDiarizationEvent::Warning {
                reason: "diarization_cancelled",
                ..
            }]
        ));
    }

    #[test]
    fn listen_diarization_replay_coverage_is_independent_of_input_chunks() {
        fn replay(chunks: &[usize]) -> Vec<ListenDiarizationCoverage> {
            let interval = 2 * PACKET_SAMPLES as u64;
            let mut received = 0_u64;
            let mut covered = 0_u64;
            let decoder: SpeakerDecoder = Box::new(move |input, checkpoint| {
                checkpoint()?;
                let finishing = match input {
                    DecoderInput::Pcm(samples) => {
                        received += samples.len() as u64;
                        false
                    }
                    DecoderInput::Finish => true,
                };
                if received - covered >= interval || (finishing && received > covered) {
                    let start_sample = covered;
                    covered = (covered + interval).min(received);
                    return Ok(vec![SortformerStreamingUpdate {
                        start_sample,
                        end_sample: covered,
                        turns: vec![SortformerStreamingTurn {
                            start_sample,
                            end_sample: covered,
                            speaker: (start_sample / interval) as usize % SORTFORMER_SPEAKER_LANES,
                        }],
                    }]);
                }
                Ok(Vec::new())
            });
            let lane = ListenDiarizationLane::spawn_with_mode(
                Duration::ZERO,
                ListenDiarizationMode::Replay,
                decoder,
            )
            .expect("worker");
            let source = vec![0.25; 2 * INPUT_QUEUE_SAMPLES + 159];
            let mut events = Vec::new();
            let mut emit = |event| {
                events.push(event);
                Ok(())
            };
            let mut offset = 0;
            let mut chunk = 0;
            while offset < source.len() {
                let end = source.len().min(offset + chunks[chunk % chunks.len()]);
                assert!(
                    lane.submit_with_events(
                        offset as u64,
                        &source[offset..end],
                        &|| false,
                        &mut emit,
                    )
                    .expect("chunk admission")
                );
                offset = end;
                chunk += 1;
            }
            lane.finish_and_drain_with_events(&|| false, true, &mut emit)
                .expect("chunk-independent EOF");
            assert_complete_coverage(&events, source.len() as u64);
            events
                .into_iter()
                .map(|event| match event {
                    ListenDiarizationEvent::Coverage(coverage) => coverage,
                    ListenDiarizationEvent::Warning { .. } => unreachable!("coverage was checked"),
                })
                .collect()
        }
        let bulk = replay(&[2 * INPUT_QUEUE_SAMPLES + 159]);
        let fragmented = replay(&[113, 4_097, 16_000, 29]);
        assert_eq!(bulk, fragmented);
    }

    #[test]
    fn listen_diarization_replay_emitter_failure_stops_queued_work() {
        let lane = ListenDiarizationLane::spawn_with_mode(
            Duration::ZERO,
            ListenDiarizationMode::Replay,
            immediate_decoder(),
        )
        .expect("worker");
        let end = (RESULT_QUEUE_BOUND + 2) * PACKET_SAMPLES;
        assert!(lane.submit(0, &vec![0.0; end], &|| false));
        wait_for(&lane, |state| state.results.len() == RESULT_QUEUE_BOUND);
        let result = lane.submit_with_events(end as u64, &[0.0], &|| false, &mut |_| {
            Err(FwError::InvalidRequest(
                "synthetic output failure".to_owned(),
            ))
        });
        assert!(
            matches!(result, Err(FwError::InvalidRequest(detail)) if detail == "synthetic output failure")
        );
        wait_for(&lane, |state| state.worker_exited);
        let state = lane.shared.state.lock().expect("queue lock");
        assert!(state.stopped && state.packets.is_empty());
        assert_eq!(state.queued_samples, 0);
        assert_eq!(state.submitted_end, end as u64);
    }

    #[test]
    fn listen_diarization_config_rejects_partial_packages_and_redacts_paths() {
        let mut config = ListenDiarizationConfig::default();
        config.validate().expect("default config");
        config.receipt = Some(PathBuf::from("/private/speaker-receipt.json"));
        assert!(config.validate().is_err());
        config.package = Some(PathBuf::from("/private/speaker-model.bin"));
        config.validate().expect("paired explicit config");
        let debug = format!("{config:?}");
        assert!(debug.contains("explicit_package: true"));
        assert!(!debug.contains("private"));
        for invalid in [f64::NAN, f64::INFINITY, -0.01, 3_600.01] {
            config.drain_sec = invalid;
            assert!(config.validate().is_err());
        }
    }

    #[test]
    fn listen_diarization_normalizes_resampler_overshoot_only_in_speaker_copy() {
        let observed = Arc::new(Mutex::new(Vec::new()));
        let worker_observed = Arc::clone(&observed);
        let mut next = immediate_decoder();
        let decoder: SpeakerDecoder = Box::new(move |input, checkpoint| {
            if let DecoderInput::Pcm(samples) = &input {
                worker_observed
                    .lock()
                    .expect("observed PCM")
                    .extend_from_slice(samples);
            }
            next(input, checkpoint)
        });
        let lane = ListenDiarizationLane::spawn(Duration::from_secs(5), decoder).expect("worker");
        let source = [1.02, -1.02, 0.25, -0.5, 1.0, -1.0, 0.0];
        assert!(lane.submit(0, &source, &|| false));
        let events = lane.finish_and_drain(&|| false);
        assert_eq!(
            *observed.lock().expect("observed PCM"),
            [1.0, -1.0, 0.25, -0.5, 1.0, -1.0, 0.0]
        );
        assert_eq!(
            source,
            [1.02, -1.02, 0.25, -0.5, 1.0, -1.0, 0.0],
            "raw ASR/hash input remains untouched"
        );
        assert!(
            matches!(&events[..], [ListenDiarizationEvent::Coverage(coverage)] if coverage.start_sample == 0 && coverage.end_sample == source.len() as u64)
        );
        assert_eq!(
            ListenDiarizationInfo::default().normalization,
            "finite_pcm_clamped_to_unit_interval"
        );
    }

    #[test]
    fn listen_diarization_nonfinite_audio_is_rejected_before_queue_admission() {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let observed = Arc::new(AtomicBool::new(false));
            let worker_observed = Arc::clone(&observed);
            let decoder: SpeakerDecoder = Box::new(move |_, _| {
                worker_observed.store(true, Ordering::Release);
                Ok(Vec::new())
            });
            let lane =
                ListenDiarizationLane::spawn(Duration::from_secs(1), decoder).expect("worker");
            assert!(!lane.submit(0, &[0.1, invalid], &|| false));
            let events = lane.finish_and_drain(&|| false);
            wait_for(&lane, |state| state.worker_exited);
            assert!(!observed.load(Ordering::Acquire));
            let [ListenDiarizationEvent::Warning { reason, detail }] = &events[..] else {
                panic!("nonfinite source must disable the lane");
            };
            assert_eq!(*reason, "diarization_audio_invalid");
            assert_eq!(detail["detail"]["cause"], "nonfinite_pcm");
            assert_eq!(detail["submitted_through_sample"], 0);
        }
    }

    #[test]
    fn listen_diarization_input_overrun_disables_instead_of_restarting_identity() {
        let (decoder, entered, _release) = blocked_decoder();
        let lane = ListenDiarizationLane::spawn(Duration::from_secs(1), decoder).expect("worker");
        assert!(lane.submit(0, &vec![0.0; PACKET_SAMPLES], &|| false));
        entered
            .recv_timeout(Duration::from_secs(5))
            .expect("in-flight packet");
        assert!(lane.submit(
            PACKET_SAMPLES as u64,
            &vec![0.0; INPUT_QUEUE_SAMPLES],
            &|| false
        ));
        let submitted = (PACKET_SAMPLES + INPUT_QUEUE_SAMPLES) as u64;
        assert!(!lane.submit(submitted, &[0.0], &|| false));
        assert!(!lane.submit(0, &[0.0], &|| false));
        wait_for(&lane, |state| state.worker_exited);
        let events = drain_events(&lane);
        assert_eq!(events.len(), 1);
        let ListenDiarizationEvent::Warning { reason, detail } = &events[0] else {
            panic!("overflow must retain its warning");
        };
        assert_eq!(*reason, "diarization_input_overrun");
        assert_eq!(detail["action"], "disabled_for_session");
        assert_eq!(detail["covered_through_sample"], 0);
        assert_eq!(detail["submitted_through_sample"], submitted);
        assert_eq!(
            lane.shared.state.lock().expect("queue lock").queued_samples,
            0
        );
    }

    #[test]
    fn listen_diarization_result_overrun_retains_exact_prefix_and_reserved_warning() {
        let lane = ListenDiarizationLane::spawn(Duration::from_secs(1), immediate_decoder())
            .expect("worker");
        let pcm = vec![0.0; (RESULT_QUEUE_BOUND + 1) * PACKET_SAMPLES];
        assert!(lane.submit(0, &pcm, &|| false));
        wait_for(&lane, |state| state.worker_exited);
        let events = drain_events(&lane);
        assert_eq!(events.len(), RESULT_QUEUE_BOUND + 1);
        for (index, event) in events[..RESULT_QUEUE_BOUND].iter().enumerate() {
            let ListenDiarizationEvent::Coverage(coverage) = event else {
                panic!("valid prefix must precede degradation");
            };
            assert_eq!(coverage.revision, index as u64 + 1);
            assert_eq!(coverage.start_sample, (index * PACKET_SAMPLES) as u64);
            assert_eq!(coverage.end_sample, ((index + 1) * PACKET_SAMPLES) as u64);
            assert_eq!(coverage.turns[0].speaker, 2);
        }
        let ListenDiarizationEvent::Warning { reason, detail } = events.last().expect("warning")
        else {
            panic!("output saturation must not suppress the warning");
        };
        assert_eq!(*reason, "diarization_result_overrun");
        assert_eq!(
            detail["covered_through_sample"],
            (RESULT_QUEUE_BOUND * PACKET_SAMPLES) as u64
        );
    }

    #[test]
    fn listen_diarization_decode_failure_preserves_prefix_without_error_payload_leak() {
        let mut next = immediate_decoder();
        let mut calls = 0;
        let decoder: SpeakerDecoder = Box::new(move |input, checkpoint| {
            calls += 1;
            if calls == 2 {
                return Err(FwError::InvalidRequest(
                    "private-model-path-and-audio-marker".to_owned(),
                ));
            }
            next(input, checkpoint)
        });
        let lane = ListenDiarizationLane::spawn(Duration::from_secs(1), decoder).expect("worker");
        assert!(lane.submit(0, &vec![0.0; 2 * PACKET_SAMPLES], &|| false));
        wait_for(&lane, |state| state.worker_exited);
        let events = drain_events(&lane);
        assert_eq!(events.len(), 2);
        assert!(
            matches!(&events[0], ListenDiarizationEvent::Coverage(coverage) if coverage.end_sample == PACKET_SAMPLES as u64)
        );
        let ListenDiarizationEvent::Warning { reason, detail } = &events[1] else {
            panic!("decode failure must be visible");
        };
        assert_eq!(*reason, "diarization_decode_failed");
        assert_eq!(
            detail["detail"]["code"],
            FwError::InvalidRequest(String::new()).error_code()
        );
        assert!(!detail.to_string().contains("private-model"));
    }

    #[test]
    fn listen_diarization_capture_gap_latches_once_and_stops_future_admission() {
        let lane = ListenDiarizationLane::spawn(Duration::from_secs(1), immediate_decoder())
            .expect("worker");
        lane.capture_gap(512);
        lane.capture_gap(1_024);
        assert!(!lane.submit(0, &[0.0; 10], &|| false));
        let events = lane.finish_and_drain(&|| false);
        assert_eq!(events.len(), 1);
        let ListenDiarizationEvent::Warning { reason, detail } = &events[0] else {
            panic!("capture loss requires explicit degradation");
        };
        assert_eq!(*reason, "diarization_capture_overrun");
        assert_eq!(detail["detail"]["cumulative_capture_frames_dropped"], 512);
    }

    #[test]
    fn listen_diarization_source_clock_gap_is_never_accepted_as_contiguous_audio() {
        let lane = ListenDiarizationLane::spawn(Duration::from_secs(1), immediate_decoder())
            .expect("worker");
        assert!(!lane.submit(160, &[0.0], &|| false));
        let events = lane.finish_and_drain(&|| false);
        assert!(matches!(
            &events[..],
            [ListenDiarizationEvent::Warning {
                reason: "diarization_audio_gap",
                ..
            }]
        ));
    }

    #[test]
    fn listen_diarization_drain_timeout_cancels_inflight_without_waiting_for_decode() {
        let (decoder, entered, _release) = blocked_decoder();
        let lane = ListenDiarizationLane::spawn(Duration::ZERO, decoder).expect("worker");
        assert!(lane.submit(0, &[0.0; 160], &|| false));
        entered
            .recv_timeout(Duration::from_secs(5))
            .expect("decode started");
        let events = lane.finish_and_drain(&|| false);
        assert!(matches!(
            &events[..],
            [ListenDiarizationEvent::Warning {
                reason: "diarization_drain_timeout",
                ..
            }]
        ));
        wait_for(&lane, |state| state.worker_exited);
        assert!(
            lane.try_recv().is_none(),
            "aborted inference must not publish later coverage"
        );
    }

    #[test]
    fn listen_diarization_drop_signals_cancellation_without_joining_worker() {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (cancelled_tx, cancelled_rx) = mpsc::channel();
        let decoder: SpeakerDecoder = Box::new(move |_, checkpoint| {
            entered_tx.send(()).expect("decode entered");
            release_rx.recv().expect("release decode");
            let result = checkpoint();
            cancelled_tx
                .send(result.is_err())
                .expect("report cancellation");
            result?;
            Ok(Vec::new())
        });
        let lane = ListenDiarizationLane::spawn(Duration::from_secs(1), decoder).expect("worker");
        assert!(lane.submit(0, &[0.0; 160], &|| false));
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("decode started");
        let (dropped_tx, dropped_rx) = mpsc::channel();
        let dropper = std::thread::spawn(move || {
            drop(lane);
            dropped_tx.send(()).expect("drop returned");
        });
        let dropped_before_release = dropped_rx.recv_timeout(Duration::from_secs(5));
        release_tx
            .send(())
            .expect("release worker even if the assertion fails");
        dropper.join().expect("drop thread");
        assert!(
            dropped_before_release.is_ok(),
            "Drop must not wait for inference"
        );
        assert!(
            cancelled_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("worker checkpoint")
        );
    }

    #[test]
    fn listen_diarization_finish_preserves_short_unattributed_tail_and_empty_session() {
        let mut received = 0;
        let decoder: SpeakerDecoder = Box::new(move |input, checkpoint| {
            checkpoint()?;
            match input {
                DecoderInput::Pcm(samples) => {
                    received += samples.len() as u64;
                    Ok(Vec::new())
                }
                DecoderInput::Finish => Ok(vec![SortformerStreamingUpdate {
                    start_sample: 0,
                    end_sample: received,
                    turns: Vec::new(),
                }]),
            }
        });
        let lane = ListenDiarizationLane::spawn(Duration::from_secs(5), decoder).expect("worker");
        assert!(lane.submit(0, &[0.0; 159], &|| false));
        let events = lane.finish_and_drain(&|| false);
        assert!(
            matches!(&events[..], [ListenDiarizationEvent::Coverage(coverage)] if coverage.start_sample == 0 && coverage.end_sample == 159 && coverage.turns.is_empty())
        );
        assert!(!lane.submit(159, &[0.0], &|| false));

        let empty = ListenDiarizationLane::spawn(Duration::from_secs(5), immediate_decoder())
            .expect("worker");
        assert!(empty.finish_and_drain(&|| false).is_empty());
    }

    #[test]
    fn listen_diarization_coverage_rejects_hidden_gaps_and_preserves_cross_lane_overlap() {
        let mut update = SortformerStreamingUpdate {
            start_sample: 0,
            end_sample: 16_000,
            turns: vec![
                SortformerStreamingTurn {
                    start_sample: 8_000,
                    end_sample: 12_000,
                    speaker: 1,
                },
                SortformerStreamingTurn {
                    start_sample: 4_000,
                    end_sample: 10_000,
                    speaker: 0,
                },
            ],
        };
        let coverage =
            checked_coverage(update.clone(), 0, 16_000, 0).expect("cross-speaker overlap");
        assert_eq!(coverage.turns[0].speaker, 0);
        assert_eq!(coverage.turns[1].speaker, 1);
        assert!(checked_coverage(update.clone(), 1, 16_000, 0).is_err());
        assert!(checked_coverage(update.clone(), 0, 15_999, 0).is_err());
        assert!(coverage.validate_after(0, 1).is_err());
        update.turns[0].speaker = 0;
        assert!(
            checked_coverage(update.clone(), 0, 16_000, 0).is_err(),
            "same-lane overlap is invalid"
        );
        update.turns[0].speaker = 4;
        assert!(
            checked_coverage(update, 0, 16_000, 0).is_err(),
            "model-native lane capacity is strict"
        );
    }
}
