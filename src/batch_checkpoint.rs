//! Durable progress for an explicitly checkpointed local-file batch.
//!
//! The checkpoint contains identities and run receipts, never transcript text.
//! A hit must still resolve to the authoritative SQLite request and result.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{FwError, FwResult, RecoverableTranscript, RecoveryStatus};
use crate::export::ProtectedInputPaths;
use crate::model::{InputSource, RunReport, TranscribeRequest, TranscriptionResult};
use crate::storage::RunStore;

const SCHEMA: &str = "file-batch-checkpoint-v1";
const MAX_CHECKPOINT_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Journal {
    schema: String,
    entries: BTreeMap<String, Receipt>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    input_sha256: String,
    settings_sha256: String,
    stored_request_sha256: String,
    result_sha256: String,
    details_sha256: String,
    run_id: String,
    trace_id: String,
    input_path: String,
    normalized_wav_path: String,
}

/// One prepared input, bound to the bytes inspected before inference.
pub struct PreparedInput {
    key: String,
    input_sha256: String,
    settings_sha256: String,
    /// A complete stored result, when no new inference is necessary.
    pub reused: Option<RunReport>,
}

/// An exclusive checkpoint session. Dropping it releases the stable lock inode.
pub struct BatchCheckpoint {
    path: PathBuf,
    _lock: File,
    journal: Journal,
    protected: ProtectedInputPaths,
    asset_paths: BTreeMap<String, Option<PathBuf>>,
    asset_files: BTreeMap<PathBuf, (fs::Metadata, String)>,
    assets_sha256: String,
    reuse_warning: Option<String>,
}

impl BatchCheckpoint {
    /// Open or create a batch checkpoint. The caller must keep this value alive
    /// for the entire batch, including export repair and result publication.
    pub fn open(
        path: &Path,
        template: &TranscribeRequest,
        inputs: &[PathBuf],
        input_list: Option<&Path>,
        check: &dyn Fn() -> FwResult<()>,
    ) -> FwResult<Self> {
        Self::open_with_sources(
            path,
            template,
            inputs,
            input_list.filter(|p| p.as_os_str() != "-"),
            check,
        )
    }

    pub(crate) fn open_with_sources<'a>(
        path: &Path,
        template: &TranscribeRequest,
        inputs: &[PathBuf],
        supporting_files: impl IntoIterator<Item = &'a Path>,
        check: &dyn Fn() -> FwResult<()>,
    ) -> FwResult<Self> {
        check()?;
        if !template.persist {
            return Err(FwError::InvalidRequest(
                "--checkpoint requires persistence; remove --no-persist".to_owned(),
            ));
        }
        let mut lock_name = path.as_os_str().to_owned();
        lock_name.push(".lock");
        let lock_path = PathBuf::from(lock_name);
        let mut protected = ProtectedInputPaths::default();
        for input in inputs {
            protected.protect(input);
        }
        for source in supporting_files {
            protected.protect(source);
        }
        protected.protect(&template.db_path);
        protected.check_destination(path)?;
        protected.check_destination(&lock_path)?;
        protected.protect(path);
        protected.protect(&lock_path);
        let cwd = std::env::current_dir()?;
        for input in inputs {
            let source = InputSource::File {
                path: input.clone(),
            };
            let prefix = crate::orchestrator::artifact_output_prefix(&source, &cwd);
            protected.check_formats(&prefix, &template.backend_params.output_formats)?;
        }

        let parent = parent_directory(path);
        fs::create_dir_all(parent)?;
        let lock = open_regular(&lock_path, true, true)?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(FwError::InvalidRequest(format!(
                    "another batch is using checkpoint {}",
                    path.display(),
                )));
            }
            Err(std::fs::TryLockError::Error(error)) => return Err(error.into()),
        }
        let journal = match open_regular(path, false, true) {
            Ok(mut file) => {
                if file.metadata()?.len() > MAX_CHECKPOINT_BYTES {
                    return Err(FwError::InvalidRequest(
                        "batch checkpoint exceeds 32 MiB".to_owned(),
                    ));
                }
                let mut bytes = Vec::new();
                (&mut file)
                    .take(MAX_CHECKPOINT_BYTES + 1)
                    .read_to_end(&mut bytes)?;
                if bytes.len() as u64 > MAX_CHECKPOINT_BYTES {
                    return Err(FwError::InvalidRequest(
                        "batch checkpoint exceeds 32 MiB".to_owned(),
                    ));
                }
                let journal: Journal = serde_json::from_slice(&bytes).map_err(|error| {
                    FwError::InvalidRequest(format!(
                        "invalid batch checkpoint {}: {error}; choose a new checkpoint path to start again",
                        path.display(),
                    ))
                })?;
                if journal.schema != SCHEMA {
                    return Err(FwError::InvalidRequest(format!(
                        "unsupported batch checkpoint schema {:?}",
                        journal.schema,
                    )));
                }
                journal
            }
            Err(FwError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => Journal {
                schema: SCHEMA.to_owned(),
                entries: BTreeMap::new(),
            },
            Err(error) => return Err(error),
        };
        let (asset_paths, reuse_warning) =
            resolve_assets(template, &crate::native_engine::model_probe_path)?;
        let mut asset_files = BTreeMap::new();
        for path in asset_paths.values().flatten() {
            if !asset_files.contains_key(path) {
                asset_files.insert(path.clone(), (fs::metadata(path)?, hash_file(path, check)?));
                protected.protect(path);
            }
        }
        let hashes: BTreeMap<_, _> = asset_files
            .iter()
            .map(|(path, (_, hash))| (path, hash))
            .collect();
        let assets_sha256 =
            json_digest(serde_json::json!({"paths": asset_paths, "hashes": hashes}))?;
        for input in inputs {
            let source = InputSource::File {
                path: input.clone(),
            };
            protected.check_formats(
                &crate::orchestrator::artifact_output_prefix(&source, &cwd),
                &template.backend_params.output_formats,
            )?;
        }
        let checkpoint = Self {
            path: path.to_owned(),
            _lock: lock,
            journal,
            protected,
            asset_paths,
            asset_files,
            assets_sha256,
            reuse_warning,
        };
        // Establish a writable, synced checkpoint before expensive work begins.
        checkpoint.save()?;
        Ok(checkpoint)
    }

    /// Some external model IDs/directories cannot be identified by local file
    /// contents. Those configurations still run, but never certify reuse.
    pub fn reuse_warning(&self) -> Option<&str> {
        self.reuse_warning.as_deref()
    }

    fn validate_assets(&self, request: &TranscribeRequest) -> FwResult<()> {
        if resolve_assets(request, &crate::native_engine::model_probe_path)?.0 != self.asset_paths {
            return Err(FwError::InvalidRequest(
                "model selection changed during the batch; restart with the same checkpoint"
                    .to_owned(),
            ));
        }
        for (path, (original, _)) in &self.asset_files {
            let current = fs::metadata(path)?;
            if current.len() != original.len() || current.modified()? != original.modified()? {
                return Err(FwError::InvalidRequest(
                    "model file changed during the batch; restart with the same checkpoint"
                        .to_owned(),
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt as _;
                if (
                    current.dev(),
                    current.ino(),
                    current.ctime(),
                    current.ctime_nsec(),
                ) != (
                    original.dev(),
                    original.ino(),
                    original.ctime(),
                    original.ctime_nsec(),
                ) {
                    return Err(FwError::InvalidRequest(
                        "model file identity changed during the batch".to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Inspect an input and, if possible, recover its completed stored result.
    /// Cancellation is checked during bounded reads and before export repair.
    pub fn prepare(
        &self,
        request: &TranscribeRequest,
        check: &dyn Fn() -> FwResult<()>,
    ) -> FwResult<PreparedInput> {
        let input = file_input(request)?;
        self.validate_assets(request)?;
        let mut prepared = PreparedInput {
            key: path_key(input)?,
            input_sha256: hash_file(input, check)?,
            settings_sha256: settings_digest(request, Some(&self.assets_sha256))?,
            reused: None,
        };
        if self.reuse_warning.is_none()
            && let Some(receipt) = self.journal.entries.get(&prepared.key)
            && receipt.input_sha256 == prepared.input_sha256
            && receipt.settings_sha256 == prepared.settings_sha256
        {
            prepared.reused = self.load_completed(receipt, request, check)?;
        }
        Ok(prepared)
    }

    fn load_completed(
        &self,
        receipt: &Receipt,
        request: &TranscribeRequest,
        check: &dyn Fn() -> FwResult<()>,
    ) -> FwResult<Option<RunReport>> {
        check()?;
        match fs::metadata(&request.db_path) {
            Ok(metadata) if metadata.is_file() => {}
            Ok(_) => {
                return Err(FwError::InvalidRequest(
                    "batch history is not a regular file".to_owned(),
                ));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        }
        let store = RunStore::open(&request.db_path)?;
        let Some(stored_request) = store.stored_request_json(&receipt.run_id)? else {
            return Ok(None);
        };
        let stored_request_value: serde_json::Value = serde_json::from_str(&stored_request)?;
        if json_digest(stored_request_value.clone())? != receipt.stored_request_sha256 {
            return Ok(None);
        }
        let Some(mut result) = store.load_export_result(&receipt.run_id)? else {
            return Ok(None);
        };
        if result_digest(&result)? != receipt.result_sha256 {
            return Ok(None);
        }
        let Some(details) = store.load_run_details(&receipt.run_id)? else {
            return Ok(None);
        };
        if json_digest(serde_json::to_value(&details)?)? != receipt.details_sha256 {
            return Ok(None);
        }
        check()?;
        self.repair_exports(request, &mut result)?;
        check()?;
        let mut warnings = details.warnings;
        warnings.push(format!(
            "reused completed run {} from the batch checkpoint; no inference ran; transient evidence is not stored in history",
            receipt.run_id,
        ));
        Ok(Some(RunReport {
            run_id: details.run_id,
            trace_id: receipt.trace_id.clone(),
            started_at_rfc3339: details.started_at_rfc3339,
            finished_at_rfc3339: details.finished_at_rfc3339,
            input_path: receipt.input_path.clone(),
            normalized_wav_path: receipt.normalized_wav_path.clone(),
            request: serde_json::from_value(stored_request_value)?,
            result,
            events: details.events,
            warnings,
            evidence: Vec::new(),
            replay: details.replay,
        }))
    }

    fn repair_exports(
        &self,
        request: &TranscribeRequest,
        result: &mut TranscriptionResult,
    ) -> FwResult<()> {
        let formats = &request.backend_params.output_formats;
        if formats.is_empty() {
            return Ok(());
        }
        let prefix =
            crate::orchestrator::artifact_output_prefix(&request.input, &std::env::current_dir()?);
        self.publish_exports(&prefix, formats, result)
    }

    fn publish_exports(
        &self,
        prefix: &Path,
        formats: &[crate::model::OutputFormat],
        result: &mut TranscriptionResult,
    ) -> FwResult<()> {
        self.protected.check_formats(prefix, formats)?;
        // Existence does not authenticate an artifact: another run can have
        // replaced it. Re-render the whole requested set from the saved result.
        result.artifact_paths = crate::export::write_artifacts(formats, result, prefix)?
            .into_iter()
            .map(|path| path.display().to_string())
            .collect();
        Ok(())
    }

    /// Record success only after the input is unchanged and its complete
    /// result and request can be read back from the authoritative database.
    pub fn complete(
        &mut self,
        prepared: PreparedInput,
        report: &RunReport,
        check: &dyn Fn() -> FwResult<()>,
    ) -> FwResult<()> {
        check()?;
        if self.reuse_warning.is_some() {
            return Ok(());
        }
        self.validate_assets(&report.request)?;
        if hash_file(file_input(&report.request)?, check)? != prepared.input_sha256 {
            return Err(FwError::InvalidRequest(
                "input changed during transcription; result was not marked reusable".to_owned(),
            ));
        }
        if !fs::metadata(&report.request.db_path)?.is_file() {
            return Err(FwError::Storage(
                "completed batch history is not a regular file".to_owned(),
            ));
        }
        let store = RunStore::open(&report.request.db_path)?;
        let stored_request = store.stored_request_json(&report.run_id)?.ok_or_else(|| {
            FwError::Storage("completed batch result is absent from history".to_owned())
        })?;
        let stored_request_sha256 = json_digest(serde_json::from_str(&stored_request)?)?;
        if stored_request_sha256 != json_digest(serde_json::to_value(&report.request)?)? {
            return Err(FwError::Storage(
                "stored request changed before checkpoint publication".to_owned(),
            ));
        }
        let stored_result = store.load_export_result(&report.run_id)?.ok_or_else(|| {
            FwError::Storage("completed batch result is absent from history".to_owned())
        })?;
        let digest = result_digest(&report.result)?;
        if result_digest(&stored_result)? != digest {
            return Err(FwError::Storage(
                "stored result changed before checkpoint publication".to_owned(),
            ));
        }
        let details = store.load_run_details(&report.run_id)?.ok_or_else(|| {
            FwError::Storage("completed batch details are absent from history".to_owned())
        })?;
        check()?;
        let receipt = Receipt {
            input_sha256: prepared.input_sha256,
            settings_sha256: prepared.settings_sha256,
            stored_request_sha256,
            result_sha256: digest,
            details_sha256: json_digest(serde_json::to_value(&details)?)?,
            run_id: report.run_id.clone(),
            trace_id: report.trace_id.clone(),
            input_path: report.input_path.clone(),
            normalized_wav_path: report.normalized_wav_path.clone(),
        };
        let previous = self.journal.entries.insert(prepared.key.clone(), receipt);
        if let Err(error) = self.save() {
            if let Some(previous) = previous {
                self.journal.entries.insert(prepared.key, previous);
            } else {
                self.journal.entries.remove(&prepared.key);
            }
            return Err(error);
        }
        check()
    }

    fn save(&self) -> FwResult<()> {
        let bytes = serde_json::to_vec(&self.journal)?;
        if bytes.len() as u64 > MAX_CHECKPOINT_BYTES {
            return Err(FwError::InvalidRequest(
                "batch checkpoint exceeds 32 MiB".to_owned(),
            ));
        }
        // Like YouTube resume: sync a same-directory temporary, rename while
        // holding the stable lock inode, then sync the parent directory.
        let parent = parent_directory(&self.path);
        let mut temporary = tempfile::Builder::new()
            .prefix(".fw-batch-")
            .tempfile_in(parent)?;
        temporary.write_all(&bytes)?;
        temporary.as_file().sync_all()?;
        temporary
            .persist(&self.path)
            .map_err(|error| FwError::Io(error.error))?;
        #[cfg(unix)]
        File::open(parent)?.sync_all()?;
        Ok(())
    }
}

/// A checkpoint-write failure must not hide text already saved in history.
pub fn retain_checkpoint_result(error: FwError, report: &RunReport) -> FwError {
    error.with_recovery(RecoverableTranscript {
        schema_version: "franken-whisper-recoverable-transcript-v1",
        status: RecoveryStatus::Incomplete,
        run_id: report.run_id.clone(),
        failed_stage: "checkpoint".to_owned(),
        completed_stage: "persist".to_owned(),
        backend: report.result.backend.as_str().to_owned(),
        language: report.result.language.clone(),
        transcript: report.result.transcript.clone(),
        segments: report.result.segments.clone(),
    })
}

/// Each selected asset's file, or `None` when it has no identifiable one.
type AssetPaths = BTreeMap<String, Option<PathBuf>>;

/// The assets a request uses, and why reuse must be disabled, if it must.
fn resolve_assets(
    request: &TranscribeRequest,
    probe: &dyn Fn(&str) -> Option<PathBuf>,
) -> FwResult<(AssetPaths, Option<String>)> {
    let model = request
        .model
        .clone()
        .filter(|model| !model.is_empty())
        .unwrap_or_else(crate::native_engine::configured_or_release_model_spec);
    let params = serde_json::to_value(&request.backend_params)?;
    let mut selectors = vec![("whisper".to_owned(), model.clone())];
    for pointer in [
        "/vad/model_path",
        "/diarization_config/whisper_model",
        "/alignment/alignment_model",
        "/punctuation/model",
        "/source_separation/model",
    ] {
        if let Some(spec) = params.pointer(pointer).and_then(serde_json::Value::as_str) {
            selectors.push((pointer.to_owned(), spec.to_owned()));
        }
    }
    if let Some((fast, quality)) = request.speculative_lane_models() {
        selectors.push(("/speculative/fast_model_name".to_owned(), fast));
        // A quality lane that names no model uses the one listed above.
        if let Some(quality) = quality {
            selectors.push(("/speculative/quality_model_name".to_owned(), quality));
        }
    }
    let mut paths = BTreeMap::new();
    let mut warning = None;
    for (key, spec) in selectors {
        let path = Path::new(&spec);
        let resolved = if path.is_file() {
            Some(fs::canonicalize(path)?)
        } else if path.is_dir() {
            None
        } else {
            probe(&spec)
        };
        if resolved.is_none() {
            warning = Some(format!(
                "checkpoint reuse disabled: cannot identify local model asset {key} ({spec}); inputs will run normally; select identifiable local model files to enable reuse",
            ));
        }
        paths.insert(key, resolved);
    }
    let mut add_file = |key: String, path: Option<PathBuf>| -> FwResult<()> {
        let resolved = path
            .filter(|path| path.is_file())
            .map(fs::canonicalize)
            .transpose()?;
        paths.insert(key, resolved);
        Ok(())
    };
    // Presence matters too: installing a denoiser or Sortformer package can
    // change a previously successful fallback, even with identical CLI flags.
    if crate::denoise::denoise_enabled() {
        add_file("denoiser".to_owned(), crate::denoise::artifact_path())?;
    }
    add_file("dtln".to_owned(), crate::separate::weights_path_from_env())?;
    if crate::native_engine::is_release_package_spec(&model)
        && let Ok(directory) = crate::model_distribution::whisper_cache_dir()
    {
        for file in crate::model_distribution::builtin_whisper_manifest()?.files {
            add_file(
                format!("whisper-package/{}", file.filename),
                Some(directory.join(file.filename)),
            )?;
        }
    }
    if request.diarize {
        if let Ok(directory) = crate::model_distribution::sortformer_cache_dir() {
            for file in crate::model_distribution::builtin_manifest()?.files {
                add_file(
                    format!("sortformer/{}", file.filename),
                    Some(directory.join(file.filename)),
                )?;
            }
        }
        add_file(
            "ecapa".to_owned(),
            crate::native_engine::weights::resolve_aux_model(
                crate::ecapa_conformance::ECAPA_PACKAGE_FILENAME,
            )
            .ok(),
        )?;
    }
    Ok((paths, warning))
}

fn file_input(request: &TranscribeRequest) -> FwResult<&Path> {
    match &request.input {
        InputSource::File { path } => Ok(path),
        _ => Err(FwError::InvalidRequest(
            "batch checkpoints require file inputs".to_owned(),
        )),
    }
}

fn parent_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn path_key(path: &Path) -> FwResult<String> {
    let path = fs::canonicalize(path)?;
    Ok(crate::hex_lower(&Sha256::digest(
        path.as_os_str().as_encoded_bytes(),
    )))
}

fn settings_digest(request: &TranscribeRequest, model_sha256: Option<&str>) -> FwResult<String> {
    let mut value = serde_json::to_value(request)?;
    value
        .as_object_mut()
        .expect("a request serializes as an object")
        .remove("input");
    // Relative DB/output/model spellings are meaningful relative to the cwd.
    // Behavior overrides are hashed, not copied into the on-disk checkpoint.
    let overrides: BTreeMap<String, String> = std::env::vars_os()
        .filter_map(|(key, value)| {
            let key = key.into_string().ok()?;
            (key.starts_with("FRANKEN_WHISPER_") || key.starts_with("FW_")).then(|| {
                (
                    key,
                    crate::hex_lower(&Sha256::digest(value.as_encoded_bytes())),
                )
            })
        })
        .collect();
    json_digest(serde_json::json!({
        "schema": SCHEMA,
        "version": env!("CARGO_PKG_VERSION"),
        "request": value,
        "cwd": std::env::current_dir()?,
        "default_model": request.model.as_deref().filter(|model| !model.is_empty())
            .is_none().then(crate::native_engine::configured_or_release_model_spec),
        "model_assets_sha256": model_sha256,
        "overrides": overrides,
    }))
}

fn result_digest(result: &TranscriptionResult) -> FwResult<String> {
    let mut value = serde_json::to_value(result)?;
    value
        .as_object_mut()
        .expect("a result serializes as an object")
        .remove("artifact_paths");
    json_digest(value)
}

fn json_digest(mut value: serde_json::Value) -> FwResult<String> {
    value.sort_all_objects();
    Ok(crate::hex_lower(&Sha256::digest(serde_json::to_vec(
        &value,
    )?)))
}

fn hash_file(path: &Path, check: &dyn Fn() -> FwResult<()>) -> FwResult<String> {
    check()?;
    let mut file = open_regular(path, false, false)?;
    let before = file.metadata()?;
    let mut hash = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        check()?;
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    let after = file.metadata()?;
    if before.len() != after.len() || before.modified()? != after.modified()? {
        return Err(FwError::InvalidRequest(
            "input changed while hashing it".to_owned(),
        ));
    }
    check()?;
    Ok(crate::hex_lower(&hash.finalize()))
}

fn open_regular(path: &Path, create_lock: bool, no_symlink: bool) -> FwResult<File> {
    let mut options = OpenOptions::new();
    options
        .read(true)
        .write(create_lock)
        .create(create_lock)
        .truncate(false);
    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        let mut flags = rustix::fs::OFlags::NONBLOCK;
        if no_symlink {
            flags |= rustix::fs::OFlags::NOFOLLOW;
        }
        options.custom_flags(flags.bits() as i32);
    }
    #[cfg(windows)]
    if no_symlink {
        use std::os::windows::fs::OpenOptionsExt as _;
        options.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let file = options.open(path)?;
    let opened = file.metadata()?;
    let named = if no_symlink {
        fs::symlink_metadata(path)?
    } else {
        fs::metadata(path)?
    };
    if !opened.is_file() || !named.is_file() {
        return Err(FwError::InvalidRequest(format!(
            "not a regular batch file: {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if (opened.dev(), opened.ino()) != (named.dev(), named.ino()) {
            return Err(FwError::InvalidRequest(
                "batch file changed while opening it".to_owned(),
            ));
        }
    }
    #[cfg(windows)]
    if no_symlink {
        use std::os::windows::fs::MetadataExt as _;
        if (opened.file_attributes() | named.file_attributes()) & 0x0400 != 0 {
            return Err(FwError::InvalidRequest(
                "batch checkpoint cannot be a reparse point".to_owned(),
            ));
        }
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BackendKind, BackendParams, ReplayEnvelope, TranscriptionSegment};
    use fsqlite_types::value::SqliteValue;

    fn fixture() -> (tempfile::TempDir, TranscribeRequest) {
        let directory = tempfile::tempdir().unwrap();
        let input = directory.path().join("recording.wav");
        fs::write(&input, b"synthetic input fingerprint").unwrap();
        let model = directory.path().join("local-model.bin");
        fs::write(&model, b"synthetic model fingerprint").unwrap();
        let request = TranscribeRequest {
            input: InputSource::File { path: input },
            backend: BackendKind::WhisperCpp,
            model: Some(model.display().to_string()),
            language: Some("en".to_owned()),
            translate: false,
            diarize: false,
            persist: true,
            db_path: directory.path().join("history.sqlite3"),
            timeout_ms: None,
            backend_params: BackendParams::default(),
        };
        (directory, request)
    }

    fn open(directory: &Path, request: &TranscribeRequest) -> BatchCheckpoint {
        BatchCheckpoint::open(
            &directory.join("progress.json"),
            request,
            &[file_input(request).unwrap().to_owned()],
            None,
            &|| Ok(()),
        )
        .unwrap()
    }

    fn report(request: &TranscribeRequest) -> RunReport {
        RunReport {
            run_id: "checkpoint-completed-run".to_owned(),
            trace_id: "checkpoint-original-trace".to_owned(),
            started_at_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
            finished_at_rfc3339: "2026-01-01T00:00:01Z".to_owned(),
            input_path: file_input(request).unwrap().display().to_string(),
            normalized_wav_path: "expired-temporary-normalized.wav".to_owned(),
            request: request.clone(),
            result: TranscriptionResult {
                backend: BackendKind::WhisperCpp,
                transcript: "A completed synthetic transcript.".to_owned(),
                language: Some("en".to_owned()),
                segments: vec![TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(1.0),
                    speaker: None,
                    text: "A completed synthetic transcript.".to_owned(),
                    confidence: Some(0.8),
                }],
                acceleration: None,
                diarization: None,
                raw_output: serde_json::json!({"test": "checkpoint"}),
                artifact_paths: Vec::new(),
            },
            events: Vec::new(),
            warnings: Vec::new(),
            evidence: Vec::new(),
            replay: ReplayEnvelope::default(),
        }
    }

    fn save_completed(checkpoint: &mut BatchCheckpoint, request: &TranscribeRequest) -> RunReport {
        let prepared = checkpoint.prepare(request, &|| Ok(())).unwrap();
        assert!(prepared.reused.is_none());
        let report = report(request);
        RunStore::open(&request.db_path)
            .unwrap()
            .persist_report(&report)
            .unwrap();
        checkpoint.complete(prepared, &report, &|| Ok(())).unwrap();
        report
    }

    #[test]
    fn checkpoint_resumes_from_history_after_restart_without_copying_transcript() {
        let (directory, request) = fixture();
        let mut checkpoint = open(directory.path(), &request);
        let original = save_completed(&mut checkpoint, &request);
        drop(checkpoint);
        let bytes = fs::read_to_string(directory.path().join("progress.json")).unwrap();
        assert!(!bytes.contains(&original.result.transcript));
        let checkpoint = open(directory.path(), &request);
        let restored = checkpoint
            .prepare(&request, &|| Ok(()))
            .unwrap()
            .reused
            .unwrap();
        assert_eq!(restored.run_id, original.run_id);
        assert_eq!(restored.trace_id, original.trace_id);
        assert_eq!(restored.result.transcript, original.result.transcript);
        assert_eq!(restored.result.segments.len(), 1);
        assert!(
            restored
                .warnings
                .iter()
                .any(|warning| warning.contains("no inference ran"))
        );
    }

    #[test]
    fn file_batch_speaker_hints_change_only_the_bound_recording_checkpoint_identity() {
        use crate::cli::{Cli, Command};
        use clap::Parser as _;

        let (directory, fixture) = fixture();
        let first = file_input(&fixture).unwrap();
        let second = directory.path().join("unhinted.wav");
        fs::write(&second, b"second recording").unwrap();
        let document = directory.path().join("hints.json");
        let model = Path::new(fixture.model.as_deref().unwrap());
        let Command::Transcribe(args) = Cli::try_parse_from([
            Path::new("fw"),
            Path::new("transcribe"),
            Path::new("--input"),
            first,
            Path::new("--input"),
            &second,
            Path::new("--speaker-hints-for"),
            first,
            &document,
            Path::new("--backend"),
            Path::new("whisper-cpp"),
            Path::new("--model"),
            model,
            Path::new("--db"),
            &fixture.db_path,
        ])
        .unwrap()
        .command
        else {
            panic!("expected transcribe");
        };
        let batch = args.into_batch().unwrap();
        let hints = br#"[{"speaker_ref":"reviewed","start_ms":0,"end_ms":400,"confidence":0.9,"policy":"soft_enrollment"}]"#;
        fs::write(&document, hints).unwrap();
        let first_request = batch.try_request_for(first).unwrap();
        let second_request = batch.try_request_for(&second).unwrap();
        let mut checkpoint = open(directory.path(), &first_request);
        for (index, request) in [&first_request, &second_request].into_iter().enumerate() {
            let prepared = checkpoint.prepare(request, &|| Ok(())).unwrap();
            let mut report = report(request);
            report.run_id = format!("file-hints-{index}");
            RunStore::open(&request.db_path)
                .unwrap()
                .persist_report(&report)
                .unwrap();
            checkpoint.complete(prepared, &report, &|| Ok(())).unwrap();
        }
        drop(checkpoint);
        let checkpoint = open(directory.path(), &first_request);
        let reused = |path| {
            checkpoint
                .prepare(&batch.try_request_for(path).unwrap(), &|| Ok(()))
                .unwrap()
                .reused
                .is_some()
        };
        assert!(reused(first));
        assert!(reused(&second));
        fs::write(&document, b"[]").unwrap();
        assert!(!reused(first));
        assert!(reused(&second));
        fs::write(&document, hints).unwrap();
        assert!(reused(first));
        fs::write(&document, b"invalid").unwrap();
        assert!(batch.try_request_for(first).is_err());
        assert!(reused(&second));
        let journal = fs::read_to_string(directory.path().join("progress.json")).unwrap();
        assert!(!journal.contains("reviewed"));
        assert!(!journal.contains("hints.json"));
    }

    #[test]
    fn incomplete_changed_input_and_changed_settings_are_not_reused() {
        let (directory, request) = fixture();
        let checkpoint = open(directory.path(), &request);
        assert!(
            checkpoint
                .prepare(&request, &|| Ok(()))
                .unwrap()
                .reused
                .is_none()
        );
        drop(checkpoint); // An interrupted or failed run never publishes a receipt.
        let mut checkpoint = open(directory.path(), &request);
        assert!(
            checkpoint
                .prepare(&request, &|| Ok(()))
                .unwrap()
                .reused
                .is_none()
        );
        save_completed(&mut checkpoint, &request);
        let mut changed = request.clone();
        changed.language = Some("fr".to_owned());
        assert!(
            checkpoint
                .prepare(&changed, &|| Ok(()))
                .unwrap()
                .reused
                .is_none()
        );
        changed = request.clone();
        changed.translate = true;
        assert!(
            checkpoint
                .prepare(&changed, &|| Ok(()))
                .unwrap()
                .reused
                .is_none()
        );
        fs::write(file_input(&request).unwrap(), b"different recording bytes").unwrap();
        assert!(
            checkpoint
                .prepare(&request, &|| Ok(()))
                .unwrap()
                .reused
                .is_none()
        );
    }

    #[test]
    fn missing_database_is_a_miss_and_is_not_created_by_resume() {
        let (directory, request) = fixture();
        let mut checkpoint = open(directory.path(), &request);
        save_completed(&mut checkpoint, &request);
        fs::rename(
            &request.db_path,
            directory.path().join("retained-history.sqlite3"),
        )
        .unwrap();
        assert!(
            checkpoint
                .prepare(&request, &|| Ok(()))
                .unwrap()
                .reused
                .is_none()
        );
        assert!(!request.db_path.exists());
    }

    #[test]
    fn changed_authoritative_result_invalidates_the_receipt() {
        let (directory, request) = fixture();
        let mut checkpoint = open(directory.path(), &request);
        let mut changed = save_completed(&mut checkpoint, &request);
        changed.result.transcript = "Changed authoritative result.".to_owned();
        changed.result.segments[0].text = changed.result.transcript.clone();
        // A run id is saved once, so change the saved row itself.
        let updated = RunStore::open(&request.db_path)
            .unwrap()
            .connection()
            .execute_with_params(
                "UPDATE runs SET result_json = ?1, transcript = ?2 WHERE id = ?3",
                &[
                    SqliteValue::Text(serde_json::to_string(&changed.result).unwrap().into()),
                    SqliteValue::Text(changed.result.transcript.clone().into()),
                    SqliteValue::Text(changed.run_id.clone().into()),
                ],
            )
            .unwrap();
        assert_eq!(updated, 1);
        assert!(
            checkpoint
                .prepare(&request, &|| Ok(()))
                .unwrap()
                .reused
                .is_none()
        );
    }

    #[test]
    fn changed_stored_request_cannot_certify_a_completed_report() {
        let (directory, request) = fixture();
        let mut checkpoint = open(directory.path(), &request);
        let prepared = checkpoint.prepare(&request, &|| Ok(())).unwrap();
        let original = report(&request);
        let mut replacement = original.clone();
        replacement.request.language = Some("fr".to_owned());
        RunStore::open(&request.db_path)
            .unwrap()
            .persist_report(&replacement)
            .unwrap();
        assert!(
            checkpoint
                .complete(prepared, &original, &|| Ok(()))
                .is_err()
        );
        assert!(checkpoint.journal.entries.is_empty());
    }

    #[test]
    fn resumed_export_replaces_stale_text_with_the_saved_result() {
        let (directory, request) = fixture();
        let checkpoint = open(directory.path(), &request);
        let prefix = directory.path().join("published");
        let output = directory.path().join("published.txt");
        fs::write(&output, b"stale text from another run").unwrap();
        let mut result = report(&request).result;
        checkpoint
            .publish_exports(&prefix, &[crate::model::OutputFormat::Txt], &mut result)
            .unwrap();
        let text = fs::read_to_string(&output).unwrap();
        assert!(text.contains("A completed synthetic transcript."));
        assert!(!text.contains("stale text"));
        assert_eq!(result.artifact_paths, vec![output.display().to_string()]);
    }

    #[test]
    fn model_file_content_is_bound_across_restarts() {
        let (directory, mut request) = fixture();
        let model = directory.path().join("local-model.bin");
        fs::write(&model, b"first synthetic model").unwrap();
        request.model = Some(model.display().to_string());
        let mut checkpoint = open(directory.path(), &request);
        save_completed(&mut checkpoint, &request);
        fs::write(&model, b"changed synthetic model with a different length").unwrap();
        assert!(checkpoint.prepare(&request, &|| Ok(())).is_err());
        drop(checkpoint);
        let checkpoint = open(directory.path(), &request);
        assert!(
            checkpoint
                .prepare(&request, &|| Ok(()))
                .unwrap()
                .reused
                .is_none()
        );
    }

    #[test]
    fn requested_vad_asset_content_invalidates_a_prior_completion() {
        let (directory, mut request) = fixture();
        let vad = directory.path().join("vad.safetensors");
        fs::write(&vad, b"first synthetic VAD weights").unwrap();
        request.backend_params.vad = Some(crate::model::VadParams {
            model_path: Some(vad.clone()),
            ..Default::default()
        });
        let mut checkpoint = open(directory.path(), &request);
        save_completed(&mut checkpoint, &request);
        drop(checkpoint);
        fs::write(vad, b"changed synthetic VAD weights").unwrap();
        let checkpoint = open(directory.path(), &request);
        assert!(
            checkpoint
                .prepare(&request, &|| Ok(()))
                .unwrap()
                .reused
                .is_none()
        );
    }

    #[test]
    fn named_model_resolution_binds_the_selected_file() {
        let (directory, mut request) = fixture();
        let selected = directory.path().join("ggml-tiny.en.bin");
        fs::write(&selected, b"named model first contents").unwrap();
        request.model = Some("tiny.en".to_owned());
        let resolver = |spec: &str| (spec == "tiny.en").then(|| selected.clone());
        let (paths, warning) = resolve_assets(&request, &resolver).unwrap();
        assert!(warning.is_none());
        let path = paths["whisper"].as_ref().unwrap();
        assert_eq!(path, &selected);
        let original = hash_file(path, &|| Ok(())).unwrap();
        fs::write(&selected, b"named model changed contents").unwrap();
        assert_ne!(hash_file(path, &|| Ok(())).unwrap(), original);
    }

    #[test]
    fn unresolved_model_directory_runs_without_certifying_reuse() {
        let (directory, mut request) = fixture();
        request.model = Some(directory.path().display().to_string());
        let mut checkpoint = open(directory.path(), &request);
        assert!(
            checkpoint
                .reuse_warning()
                .unwrap()
                .contains("reuse disabled")
        );
        save_completed(&mut checkpoint, &request);
        assert!(checkpoint.journal.entries.is_empty());
        assert!(
            checkpoint
                .prepare(&request, &|| Ok(()))
                .unwrap()
                .reused
                .is_none()
        );
    }

    #[test]
    fn resumed_success_is_fenced_after_export_repair() {
        let (directory, request) = fixture();
        let mut checkpoint = open(directory.path(), &request);
        save_completed(&mut checkpoint, &request);
        let receipt = checkpoint.journal.entries.values().next().unwrap();
        let checks = std::cell::Cell::new(0);
        let result = checkpoint.load_completed(receipt, &request, &|| {
            checks.set(checks.get() + 1);
            if checks.get() == 3 {
                Err(FwError::Cancelled("deadline after export".to_owned()))
            } else {
                Ok(())
            }
        });
        assert!(matches!(result, Err(FwError::Cancelled(_))));
        assert_eq!(checks.get(), 3);
    }

    #[test]
    fn changed_input_cannot_publish_a_success_receipt() {
        let (directory, request) = fixture();
        let mut checkpoint = open(directory.path(), &request);
        let prepared = checkpoint.prepare(&request, &|| Ok(())).unwrap();
        let report = report(&request);
        RunStore::open(&request.db_path)
            .unwrap()
            .persist_report(&report)
            .unwrap();
        fs::write(file_input(&request).unwrap(), b"changed during inference").unwrap();
        assert!(checkpoint.complete(prepared, &report, &|| Ok(())).is_err());
        assert!(checkpoint.journal.entries.is_empty());
        assert!(
            RunStore::open(&request.db_path)
                .unwrap()
                .load_export_result(&report.run_id)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn lock_is_exclusive_and_corrupt_journal_is_preserved() {
        let (directory, request) = fixture();
        let checkpoint = open(directory.path(), &request);
        assert!(
            BatchCheckpoint::open(
                &directory.path().join("progress.json"),
                &request,
                &[file_input(&request).unwrap().to_owned()],
                None,
                &|| Ok(()),
            )
            .is_err()
        );
        drop(checkpoint);
        fs::write(
            directory.path().join("progress.json"),
            b"invalid checkpoint",
        )
        .unwrap();
        assert!(
            BatchCheckpoint::open(
                &directory.path().join("progress.json"),
                &request,
                &[file_input(&request).unwrap().to_owned()],
                None,
                &|| Ok(()),
            )
            .is_err()
        );
        assert_eq!(
            fs::read(directory.path().join("progress.json")).unwrap(),
            b"invalid checkpoint"
        );
    }

    #[test]
    fn checkpoint_cannot_replace_recording_list_or_database() {
        let (directory, request) = fixture();
        let input = file_input(&request).unwrap();
        let list = directory.path().join("inputs.txt");
        fs::write(&list, b"recording.wav\n").unwrap();
        for destination in [input, list.as_path(), request.db_path.as_path()] {
            assert!(
                BatchCheckpoint::open(
                    destination,
                    &request,
                    &[input.to_owned()],
                    Some(&list),
                    &|| Ok(())
                )
                .is_err()
            );
        }
        assert_eq!(fs::read(input).unwrap(), b"synthetic input fingerprint");
        assert_eq!(fs::read(list).unwrap(), b"recording.wav\n");
        assert!(!request.db_path.exists());
    }

    #[test]
    fn hashing_honors_cancellation_between_bounded_reads() {
        let (directory, request) = fixture();
        let checkpoint = open(directory.path(), &request);
        fs::write(file_input(&request).unwrap(), vec![0_u8; 200_000]).unwrap();
        let checks = std::cell::Cell::new(0);
        let error = checkpoint
            .prepare(&request, &|| {
                checks.set(checks.get() + 1);
                if checks.get() >= 3 {
                    Err(FwError::Cancelled("test cancellation".to_owned()))
                } else {
                    Ok(())
                }
            })
            .err()
            .expect("cancelled hash");
        assert!(matches!(error, FwError::Cancelled(_)));
        assert_eq!(checks.get(), 3);
    }

    #[test]
    fn checkpoint_failure_retains_already_persisted_text() {
        let (directory, request) = fixture();
        let mut checkpoint = open(directory.path(), &request);
        let prepared = checkpoint.prepare(&request, &|| Ok(())).unwrap();
        let report = report(&request);
        RunStore::open(&request.db_path)
            .unwrap()
            .persist_report(&report)
            .unwrap();
        fs::rename(
            &checkpoint.path,
            directory.path().join("retained-progress.json"),
        )
        .unwrap();
        fs::create_dir(&checkpoint.path).unwrap();
        let error = checkpoint
            .complete(prepared, &report, &|| Ok(()))
            .unwrap_err();
        let error = retain_checkpoint_result(error, &report);
        let recovery = error.recovery().unwrap();
        assert_eq!(recovery.transcript, report.result.transcript);
        assert_eq!(recovery.failed_stage, "checkpoint");
        assert!(checkpoint.journal.entries.is_empty());
    }
}
