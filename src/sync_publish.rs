// Included in sync::engine. Snapshots publish through one manifest
// replacement; channel files belonging to a published snapshot are immutable.

const SNAPSHOT_DIRECTORY_PREFIX: &str = "snapshot-";

fn validate_manifest_channel_layout(version: &str, directory: Option<&str>) -> FwResult<()> {
    match (version.split('.').next(), directory) {
        (Some("1"), None) => Ok(()),
        (Some("2"), Some(directory))
            if directory
                .strip_prefix(SNAPSHOT_DIRECTORY_PREFIX)
                .is_some_and(|id| {
                    id.len() == 32
                        && id
                            .bytes()
                            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                }) =>
        {
            Ok(())
        }
        (Some("1" | "2"), _) => Err(FwError::Storage(
            "invalid archive channel layout: format 1 requires root channels; format 2 requires a snapshot directory with a 32-digit lowercase hexadecimal identity"
                .to_owned(),
        )),
        _ => Err(FwError::Storage(format!(
            "export format version mismatch: expected major 1 or 2, got {version}"
        ))),
    }
}

impl SyncManifest {
    /// Locate channels using this exact manifest, rather than re-reading a
    /// mutable root manifest. Format-1 archives use `archive_root`; format-2
    /// archives select one immutable, immediate child directory.
    ///
    /// This validates the format and rejects path traversal and symlinked
    /// snapshot directories. Checksums must still be verified before import.
    pub fn channel_directory(&self, archive_root: &Path) -> FwResult<PathBuf> {
        resolve_snapshot_directory(
            archive_root,
            &self.export_format_version,
            self.channels_dir.as_deref(),
        )
    }
}

impl IncrementalExportManifest {
    /// Locate the run, segment, event and deletion channels selected by this manifest.
    pub fn channel_directory(&self, archive_root: &Path) -> FwResult<PathBuf> {
        resolve_snapshot_directory(
            archive_root,
            &self.export_format_version,
            self.channels_dir.as_deref(),
        )
    }
}

fn resolve_snapshot_directory(
    archive_root: &Path,
    version: &str,
    directory: Option<&str>,
) -> FwResult<PathBuf> {
    validate_manifest_channel_layout(version, directory)?;
    let Some(directory) = directory else {
        return Ok(archive_root.to_path_buf());
    };
    let path = archive_root.join(directory);
    let metadata = fs::symlink_metadata(&path).map_err(|error| {
        FwError::Storage(format!(
            "cannot open archive snapshot {}: {error}",
            path.display()
        ))
    })?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(FwError::Storage(format!(
            "archive snapshot must be a real directory, not a symlink: {}",
            path.display()
        )));
    }
    Ok(path)
}

struct SnapshotStaging {
    archive_root: PathBuf,
    channel_dir: PathBuf,
    directory_name: String,
}

impl SnapshotStaging {
    fn create(archive_root: &Path) -> FwResult<Self> {
        let directory_name = format!(
            "{SNAPSHOT_DIRECTORY_PREFIX}{}",
            uuid::Uuid::new_v4().simple()
        );
        let channel_dir = archive_root.join(&directory_name);
        // create_dir, not create_dir_all: never reuse or truncate a generation
        // created by a previous attempt, even in the event of an ID collision.
        fs::create_dir(&channel_dir)?;
        Ok(Self {
            archive_root: archive_root.to_path_buf(),
            channel_dir,
            directory_name,
        })
    }

    fn path(&self) -> &Path {
        &self.channel_dir
    }

    fn directory_name(&self) -> &str {
        &self.directory_name
    }

    fn publish(self, manifest: SyncManifest) -> FwResult<SyncManifest> {
        self.publish_with_before_commit(manifest, || Ok(()))
    }

    fn publish_with_before_commit(
        self,
        mut manifest: SyncManifest,
        before_commit: impl FnOnce() -> FwResult<()>,
    ) -> FwResult<SyncManifest> {
        // Every retained generation is also a standalone legacy-layout
        // archive, so operators can restore it directly without editing a
        // manifest or copying channels. It is never recursively redirected.
        manifest.export_format_version = EXPORT_FORMAT_VERSION.to_owned();
        manifest.channels_dir = None;
        let standalone = serde_json::to_vec_pretty(&manifest)?;
        manifest.export_format_version = SNAPSHOT_FORMAT_VERSION.to_owned();
        manifest.channels_dir = Some(self.directory_name.clone());
        self.commit(&standalone, &manifest, false, before_commit)?;
        Ok(manifest)
    }

    fn publish_incremental(
        self,
        mut manifest: IncrementalExportManifest,
    ) -> FwResult<IncrementalExportManifest> {
        let standalone = serde_json::to_vec_pretty(&manifest)?;
        manifest.export_format_version = SNAPSHOT_FORMAT_VERSION.to_owned();
        manifest.channels_dir = Some(self.directory_name.clone());
        self.commit(
            &standalone,
            &manifest,
            manifest.deleted_runs.is_some(),
            || Ok(()),
        )?;
        Ok(manifest)
    }

    fn commit(
        &self,
        standalone: &[u8],
        selected: &impl Serialize,
        has_deletions: bool,
        before_commit: impl FnOnce() -> FwResult<()>,
    ) -> FwResult<()> {
        seal_snapshot_directory(&self.channel_dir, standalone, has_deletions)?;
        sync_parent_dir(&self.archive_root)?;
        retain_legacy_snapshot(&self.archive_root)?;
        before_commit()?;
        publish_snapshot_manifest(&self.archive_root, selected)?;
        // The directory deliberately has no RAII deletion guard. In
        // particular, a failure AFTER the manifest replacement must never
        // remove channels that readers can already see. Failed staging and
        // prior snapshots are retained; readers use only the selected one.
        sync_parent_dir(&self.archive_root.join("manifest.json")).map_err(|error| {
            FwError::Storage(format!(
                "snapshot was published in {}, but directory sync failed; the complete snapshot is visible and crash durability is uncertain: {error}",
                self.archive_root.display()
            ))
        })
    }
}

fn publish_snapshot_manifest(directory: &Path, manifest: &impl Serialize) -> FwResult<()> {
    persist_replacement(
        &directory.join("manifest.json"),
        &serde_json::to_vec_pretty(manifest)?,
    )
}

// Both the manifest and the source cursor are commit points. Keep the old
// file visible until its fully flushed replacement is ready, including on Windows.
fn persist_replacement(path: &Path, bytes: &[u8]) -> FwResult<()> {
    let directory = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::Builder::new()
        .prefix(".fw-publish-")
        .tempfile_in(directory)?;
    file.write_all(bytes)?;
    file.flush()?;
    file.as_file().sync_all()?;
    // NamedTempFile::persist replaces atomically on both Unix and Windows;
    // never use the remove-then-rename fallback for this commit point.
    file.persist(path).map_err(|error| {
        FwError::Storage(format!(
            "cannot publish {}: {}",
            path.display(),
            error.error
        ))
    })?;
    Ok(())
}

fn seal_snapshot_directory(
    directory: &Path,
    manifest_bytes: &[u8],
    has_deletions: bool,
) -> FwResult<()> {
    // All writes and optional compression finish before publication. Sync
    // physical channels and directory entries before a durable root manifest
    // can select the new generation.
    for stem in ["runs", "segments", "events"]
        .into_iter()
        .chain(has_deletions.then_some(DELETED_RUNS_STEM))
    {
        let path = resolve_jsonl_path(directory, stem);
        OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)?
            .sync_all()?;
    }
    persist_replacement(&directory.join("manifest.json"), manifest_bytes)?;
    sync_parent_dir(&directory.join("manifest.json"))?;
    sync_parent_dir(directory)?;
    Ok(())
}

fn retain_legacy_snapshot(archive_root: &Path) -> FwResult<()> {
    let text = match fs::read_to_string(archive_root.join("manifest.json")) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let manifest: SyncManifest = serde_json::from_str(&text)
        .map_err(|error| FwError::Storage(format!("invalid previous manifest: {error}")))?;
    validate_export_format_version(&manifest)?;
    if manifest.channels_dir.is_some() {
        // Format-2 snapshots already have their own complete child manifest.
        return Ok(());
    }

    // A legacy root manifest will be replaced, so retain its exact bytes and
    // verified channels as a standalone snapshot first. Copy rather than hard
    // link: later edits of the old root channel names cannot corrupt recovery.
    let paths = validate_checksums(&manifest, archive_root)?;
    let retained = SnapshotStaging::create(archive_root)?;
    #[derive(Deserialize)]
    struct Extensions {
        deleted_runs: Option<DeletedRunsChannel>,
    }
    let extensions: Extensions = serde_json::from_str(&text)?;
    let deleted = extensions
        .deleted_runs
        .map(|_| resolve_jsonl_path(archive_root, DELETED_RUNS_STEM));
    for (stem, source) in [
        ("runs", &paths.runs),
        ("segments", &paths.segments),
        ("events", &paths.events),
    ]
    .into_iter()
    .chain(deleted.as_ref().map(|path| (DELETED_RUNS_STEM, path)))
    {
        let suffix = if source.extension().is_some_and(|ext| ext == "gz") {
            "jsonl.gz"
        } else {
            "jsonl"
        };
        let destination = retained.path().join(format!("{stem}.{suffix}"));
        let mut reader = fs::File::open(source)?;
        let mut writer = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(destination)?;
        std::io::copy(&mut reader, &mut writer)?;
        writer.flush()?;
        writer.sync_all()?;
    }
    validate_checksums(&manifest, retained.path())?;
    if deleted.is_some() {
        load_deleted_runs_channel(&text, retained.path())?;
    }
    seal_snapshot_directory(retained.path(), text.as_bytes(), deleted.is_some())?;
    Ok(())
}

#[cfg(test)]
mod snapshot_publication_tests {
    use super::*;

    fn write_channels(directory: &Path, label: &str) -> SyncManifest {
        let runs = format!("{{\"id\":\"{label}\"}}\n");
        let segments = format!("{{\"run_id\":\"{label}\",\"idx\":0}}\n");
        let events = format!("{{\"run_id\":\"{label}\",\"seq\":0}}\n");
        for (name, bytes) in [
            ("runs.jsonl", &runs),
            ("segments.jsonl", &segments),
            ("events.jsonl", &events),
        ] {
            fs::write(directory.join(name), bytes).expect("write channel");
        }
        SyncManifest {
            schema_version: SCHEMA_VERSION.to_owned(),
            export_format_version: EXPORT_FORMAT_VERSION.to_owned(),
            channels_dir: None,
            created_at_rfc3339: "2026-01-01T00:00:00Z".to_owned(),
            source_db_path: label.to_owned(),
            row_counts: RowCounts {
                runs: 1,
                segments: 1,
                events: 1,
            },
            checksums: FileChecksums {
                runs_jsonl_sha256: crate::hex_lower(&Sha256::digest(runs.as_bytes())),
                segments_jsonl_sha256: crate::hex_lower(&Sha256::digest(segments.as_bytes())),
                events_jsonl_sha256: crate::hex_lower(&Sha256::digest(events.as_bytes())),
            },
        }
    }

    fn publish_fixture(root: &Path, label: &str) -> SyncManifest {
        let staging = SnapshotStaging::create(root).expect("staging");
        let manifest = write_channels(staging.path(), label);
        staging.publish(manifest).expect("publish")
    }

    fn read_manifest(root: &Path) -> SyncManifest {
        serde_json::from_slice(&fs::read(root.join("manifest.json")).expect("read manifest"))
            .expect("parse manifest")
    }

    fn snapshot_bytes(manifest: &SyncManifest, root: &Path) -> Vec<Vec<u8>> {
        let directory = manifest.channel_directory(root).expect("channel directory");
        [
            "runs.jsonl",
            "segments.jsonl",
            "events.jsonl",
            "manifest.json",
        ]
        .iter()
        .map(|name| fs::read(directory.join(name)).expect("snapshot bytes"))
        .collect()
    }

    #[test]
    fn full_snapshot_publishes_one_manifest_and_retains_standalone_generations() {
        let root = tempfile::tempdir().expect("tempdir");
        let previous = publish_fixture(root.path(), "first");
        let previous_bytes = snapshot_bytes(&previous, root.path());
        let current = publish_fixture(root.path(), "second");

        assert_eq!(current.export_format_version, "2.0");
        assert_ne!(previous.channels_dir, current.channels_dir);
        assert_eq!(
            read_manifest(root.path()).channels_dir,
            current.channels_dir
        );
        assert_eq!(snapshot_bytes(&previous, root.path()), previous_bytes);
        // A reader holding the old manifest keeps the same verified bytes
        // after publication, without re-reading the current root manifest.
        validate_checksums(&previous, root.path()).expect("old reader remains valid");
        validate_checksums(&current, root.path()).expect("new reader is valid");
        for manifest in [previous, current] {
            let directory = manifest.channel_directory(root.path()).expect("generation");
            let standalone = read_manifest(&directory);
            assert_eq!(standalone.export_format_version, "1.0");
            assert_eq!(standalone.channels_dir, None);
            assert_eq!(standalone.checksums, manifest.checksums);
            validate_checksums(&standalone, &directory).expect("standalone restore inputs");
        }
    }

    #[test]
    fn incomplete_staging_cannot_replace_the_last_complete_snapshot() {
        let root = tempfile::tempdir().expect("tempdir");
        let previous = publish_fixture(root.path(), "complete");
        let previous_bytes = snapshot_bytes(&previous, root.path());
        let root_manifest = fs::read(root.path().join("manifest.json")).expect("manifest");
        let incomplete = SnapshotStaging::create(root.path()).expect("staging");
        fs::write(incomplete.path().join("runs.jsonl"), b"new runs\n").expect("partial write");

        incomplete
            .publish(previous.clone())
            .expect_err("missing channel");
        assert_eq!(
            fs::read(root.path().join("manifest.json")).expect("manifest remains"),
            root_manifest
        );
        assert_eq!(snapshot_bytes(&previous, root.path()), previous_bytes);
        validate_checksums(&previous, root.path()).expect("last complete snapshot");
    }

    #[test]
    fn failed_commit_keeps_the_previous_manifest_and_complete_staged_snapshot() {
        let root = tempfile::tempdir().expect("tempdir");
        let previous = publish_fixture(root.path(), "complete");
        let root_manifest = fs::read(root.path().join("manifest.json")).expect("manifest");
        let staging = SnapshotStaging::create(root.path()).expect("staging");
        let staged_path = staging.path().to_path_buf();
        let next = write_channels(&staged_path, "uncommitted");
        let error = staging
            .publish_with_before_commit(next, || {
                assert_eq!(fs::read(root.path().join("manifest.json"))?, root_manifest);
                Err(FwError::Io(std::io::Error::other("injected before commit")))
            })
            .expect_err("injected publication failure");

        assert!(error.to_string().contains("injected before commit"));
        assert_eq!(
            read_manifest(root.path()).channels_dir,
            previous.channels_dir
        );
        validate_checksums(&previous, root.path()).expect("previous snapshot");
        let staged_manifest = read_manifest(&staged_path);
        assert_eq!(staged_manifest.source_db_path, "uncommitted");
        validate_checksums(&staged_manifest, &staged_path).expect("recoverable staging");
    }

    #[test]
    fn interrupted_publication_does_not_change_the_visible_snapshot() {
        let root = tempfile::tempdir().expect("tempdir");
        let previous = publish_fixture(root.path(), "complete");
        let root_manifest = fs::read(root.path().join("manifest.json")).expect("manifest");
        let staging = SnapshotStaging::create(root.path()).expect("staging");
        let manifest = write_channels(staging.path(), "interrupted");
        let result = std::panic::catch_unwind(|| {
            staging.publish_with_before_commit(manifest, || panic!("interrupted before commit"))
        });
        assert!(result.is_err());
        assert_eq!(
            fs::read(root.path().join("manifest.json")).expect("manifest"),
            root_manifest
        );
        validate_checksums(&previous, root.path()).expect("previous remains complete");
    }

    #[test]
    fn failed_compression_never_touches_published_channels() {
        let root = tempfile::tempdir().expect("tempdir");
        let previous = publish_fixture(root.path(), "complete");
        let previous_bytes = snapshot_bytes(&previous, root.path());
        let staging = SnapshotStaging::create(root.path()).expect("staging");
        write_channels(staging.path(), "compressing");
        // The first channel compresses successfully; the second fails while
        // creating its output. All of this still happens in private staging.
        fs::create_dir(staging.path().join("segments.jsonl.tmp")).expect("block gzip temp");
        gzip_export_files(staging.path()).expect_err("second channel compression fails");
        assert!(staging.path().join("runs.jsonl.gz").is_file());
        assert_eq!(
            read_manifest(root.path()).channels_dir,
            previous.channels_dir
        );
        assert_eq!(snapshot_bytes(&previous, root.path()), previous_bytes);
        validate_checksums(&previous, root.path()).expect("old snapshot survives gzip failure");
    }

    #[test]
    fn gzip_snapshot_is_complete_before_it_becomes_visible() {
        let root = tempfile::tempdir().expect("tempdir");
        let staging = SnapshotStaging::create(root.path()).expect("staging");
        let next = write_channels(staging.path(), "compressed");
        assert_eq!(gzip_export_files(staging.path()).expect("gzip").len(), 3);
        let manifest = staging.publish(next).expect("publish compressed snapshot");
        let directory = manifest.channel_directory(root.path()).expect("directory");
        for stem in ["runs", "segments", "events"] {
            assert!(directory.join(format!("{stem}.jsonl.gz")).is_file());
            assert!(!directory.join(format!("{stem}.jsonl")).exists());
        }
        validate_checksums(&manifest, root.path()).expect("compressed logical bytes match");
        let standalone = read_manifest(&directory);
        validate_checksums(&standalone, &directory).expect("compressed standalone snapshot");
    }

    #[test]
    fn migrating_a_legacy_snapshot_preserves_exact_manifest_and_independent_channels() {
        for gzip in [false, true] {
            let root = tempfile::tempdir().expect("tempdir");
            let legacy = write_channels(root.path(), "legacy");
            if gzip {
                gzip_export_files(root.path()).expect("gzip legacy");
            }
            // Retention preserves even the original whitespace and extension
            // fields, rather than reconstructing an incomplete legacy manifest.
            let mut value = serde_json::to_value(&legacy).expect("manifest value");
            value["producer_note"] = serde_json::json!("preserve this metadata");
            let original = format!("{}\n", serde_json::to_string(&value).expect("serialize"));
            fs::write(root.path().join("manifest.json"), &original).expect("legacy manifest");
            let current = publish_fixture(root.path(), "current");
            let retained: Vec<PathBuf> = fs::read_dir(root.path())
                .expect("entries")
                .map(|entry| entry.expect("entry").path())
                .filter(|path| path.is_dir())
                .filter(|path| {
                    path.file_name() != current.channels_dir.as_deref().map(std::ffi::OsStr::new)
                })
                .collect();
            assert_eq!(retained.len(), 1, "one retained legacy snapshot");
            assert_eq!(
                fs::read(retained[0].join("manifest.json")).expect("retained manifest"),
                original.as_bytes()
            );
            validate_checksums(&legacy, &retained[0]).expect("retained legacy archive");
            // Legacy root names can subsequently be edited without changing
            // the retained archive (retention must not use hard links).
            let old_runs = resolve_jsonl_path(root.path(), "runs");
            fs::write(old_runs, b"later edit").expect("edit obsolete root channel");
            validate_checksums(&legacy, &retained[0]).expect("independent retained bytes");
            validate_checksums(&current, root.path()).expect("current archive also independent");
        }
    }

    #[test]
    fn corrupt_legacy_archive_is_preserved_without_publishing_over_it() {
        let root = tempfile::tempdir().expect("tempdir");
        let legacy = write_channels(root.path(), "legacy");
        publish_snapshot_manifest(root.path(), &legacy).expect("manifest");
        let original = fs::read(root.path().join("manifest.json")).expect("manifest");
        fs::write(
            root.path().join("segments.jsonl"),
            b"corrupt legacy channel",
        )
        .expect("corrupt channel");
        let staging = SnapshotStaging::create(root.path()).expect("staging");
        let next = write_channels(staging.path(), "next");
        let error = staging
            .publish(next)
            .expect_err("cannot retain corrupted legacy archive");
        assert!(error.to_string().contains("checksum mismatch"));
        assert_eq!(
            fs::read(root.path().join("manifest.json")).expect("manifest"),
            original
        );
    }

    #[test]
    fn generation_layout_rejects_ambiguous_versions_and_noncanonical_paths() {
        let root = tempfile::tempdir().expect("tempdir");
        let valid = publish_fixture(root.path(), "valid");
        for value in [
            "",
            ".",
            "..",
            "../snapshot-00000000000000000000000000000000",
            "/snapshot-00000000000000000000000000000000",
            "snapshot-00000000000000000000000000000000/child",
            "snapshot-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            "snapshot-0000000000000000000000000000000g",
        ] {
            let mut bad = valid.clone();
            bad.channels_dir = Some(value.to_owned());
            bad.channel_directory(root.path())
                .expect_err("invalid directory");
        }
        let mut bad = valid.clone();
        bad.channels_dir = None;
        validate_export_format_version(&bad).expect_err("v2 needs a generation");
        bad = valid.clone();
        bad.export_format_version = "1.0".to_owned();
        validate_export_format_version(&bad).expect_err("v1 cannot redirect channels");
        bad.export_format_version = "3.0".to_owned();
        validate_export_format_version(&bad).expect_err("future format unsupported");
    }

    #[test]
    fn missing_generation_never_falls_back_to_stale_root_channels() {
        let root = tempfile::tempdir().expect("tempdir");
        let mut manifest = write_channels(root.path(), "stale");
        manifest.export_format_version = "2.0".to_owned();
        manifest.channels_dir = Some("snapshot-00000000000000000000000000000000".to_owned());
        validate_checksums(&manifest, root.path()).expect_err("declared generation missing");
    }

    #[cfg(unix)]
    #[test]
    fn generation_directory_cannot_be_a_symlink() {
        let root = tempfile::tempdir().expect("tempdir");
        let outside = tempfile::tempdir().expect("outside");
        let mut manifest = write_channels(outside.path(), "outside");
        let name = "snapshot-00000000000000000000000000000000";
        std::os::unix::fs::symlink(outside.path(), root.path().join(name)).expect("symlink");
        manifest.export_format_version = "2.0".to_owned();
        manifest.channels_dir = Some(name.to_owned());
        let error = manifest
            .channel_directory(root.path())
            .expect_err("symlink rejected");
        assert!(error.to_string().contains("not a symlink"));
    }
}
