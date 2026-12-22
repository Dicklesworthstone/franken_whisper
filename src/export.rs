use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::error::{FwError, FwResult, RecoverableTranscript, RecoveryArtifacts};
use crate::model::{OutputFormat, TranscriptionResult, TranscriptionSegment};

fn artifact_path(prefix: &Path, format: OutputFormat) -> PathBuf {
    let extension = match format {
        OutputFormat::Md => ".md",
        OutputFormat::Txt => ".txt",
        OutputFormat::Vtt => ".vtt",
        OutputFormat::Srt => ".srt",
        OutputFormat::Csv => ".csv",
        OutputFormat::Json => ".json",
        OutputFormat::JsonFull => ".json_full",
        OutputFormat::Lrc => ".lrc",
        OutputFormat::Rttm => ".rttm",
    };
    let mut name = prefix.as_os_str().to_owned();
    name.push(extension);
    PathBuf::from(name)
}

#[derive(Eq, Hash, PartialEq)]
enum FileIdentity {
    #[cfg(any(unix, windows))]
    Existing(u64, u64),
    Named(PathBuf),
}

fn file_identity(path: &Path) -> FileIdentity {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if let Ok(metadata) = fs::metadata(path) {
            return FileIdentity::Existing(metadata.dev(), metadata.ino());
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        // Query the file ID without requesting read access to its contents.
        if let Ok(file) = fs::OpenOptions::new().access_mode(0).open(path)
            && let Ok(info) = winapi_util::file::information(&file)
            && info.file_index() != 0
        {
            return FileIdentity::Existing(info.volume_serial_number(), info.file_index());
        }
    }

    // A not-yet-created history database or later batch input still reserves
    // its name. Resolve the directory so relative and absolute paths agree.
    let parent = path.parent().filter(|dir| !dir.as_os_str().is_empty());
    let resolved = fs::canonicalize(path).ok().or_else(|| {
        let directory = fs::canonicalize(parent.unwrap_or(Path::new("."))).ok()?;
        Some(directory.join(path.file_name()?))
    });
    FileIdentity::Named(resolved.unwrap_or_else(|| path.to_owned()))
}

#[derive(Default)]
pub(crate) struct ProtectedInputPaths {
    paths: HashMap<FileIdentity, PathBuf>,
}

impl ProtectedInputPaths {
    pub(crate) fn protect(&mut self, path: &Path) {
        self.paths
            .entry(file_identity(path))
            .or_insert_with(|| path.to_owned());
    }

    pub(crate) fn for_request(request: &crate::model::TranscribeRequest) -> Self {
        let mut protected = Self::default();
        if let crate::model::InputSource::File { path } = &request.input {
            protected.protect(path);
        }
        if request.persist {
            protected.protect(&request.db_path);
        }
        protected
    }

    pub(crate) fn check_destination(&self, destination: &Path) -> FwResult<()> {
        if let Some(input) = self.paths.get(&file_identity(destination)) {
            return Err(FwError::InvalidRequest(format!(
                "transcript output `{}` would overwrite protected file `{}`; choose a different output location or format",
                destination.display(),
                input.display()
            )));
        }
        Ok(())
    }

    pub(crate) fn check_formats(&self, prefix: &Path, formats: &[OutputFormat]) -> FwResult<()> {
        for &format in formats {
            self.check_destination(&artifact_path(prefix, format))?;
        }
        Ok(())
    }
}

/// Render and sync every requested format before replacing any destination.
/// Each replacement is atomic; a later publication error reports how many
/// complete files were already published. Rendering errors preserve all
/// existing destinations.
pub fn write_artifacts(
    formats: &[OutputFormat],
    result: &TranscriptionResult,
    output_prefix: &Path,
) -> FwResult<Vec<PathBuf>> {
    write_artifacts_with_inventory(formats, result, output_prefix, &[])
}

/// Include successfully published sibling artifacts when the pipeline exports
/// formats independently. Public exports start a new inventory instead of
/// retaining paths from a previous transcription or history export.
pub(crate) fn write_artifacts_with_inventory(
    formats: &[OutputFormat],
    result: &TranscriptionResult,
    output_prefix: &Path,
    already_published: &[String],
) -> FwResult<Vec<PathBuf>> {
    write_artifacts_from_snapshot(formats, result, output_prefix, already_published, None)
}

/// Replace speaker labels with the names given for them. Labels that share a
/// name become one speaker.
pub(crate) fn name_speakers(
    formats: &[OutputFormat],
    segments: &mut [TranscriptionSegment],
    names: &[(String, String)],
) -> FwResult<()> {
    if names.is_empty() {
        return Ok(());
    }
    // These also carry the evidence behind each label.
    if formats.iter().any(|format| {
        matches!(
            format,
            OutputFormat::Json | OutputFormat::JsonFull | OutputFormat::Rttm
        )
    }) {
        return Err(FwError::InvalidRequest(
            "speaker names apply to md, txt, vtt, srt, csv and lrc; json, json-full and rttm keep the run's own labels".to_owned(),
        ));
    }
    let present: BTreeSet<&str> = segments
        .iter()
        .filter_map(|segment| segment.speaker.as_deref())
        .map(str::trim)
        .filter(|label| !label.is_empty())
        .collect();
    let mut by_label = HashMap::new();
    for (label, name) in names {
        if !present.contains(label.as_str()) {
            let known = if present.is_empty() {
                "it has no speaker labels".to_owned()
            } else {
                format!("it has {}", Vec::from_iter(present).join(", "))
            };
            return Err(FwError::InvalidRequest(format!(
                "the run has no speaker `{label}`; {known}"
            )));
        }
        if by_label.insert(label.as_str(), name).is_some() {
            return Err(FwError::InvalidRequest(format!(
                "speaker `{label}` is named twice"
            )));
        }
    }
    for speaker in segments
        .iter_mut()
        .filter_map(|segment| segment.speaker.as_mut())
    {
        if let Some(name) = by_label.get(speaker.trim()) {
            speaker.clone_from(name);
        }
    }
    Ok(())
}

/// A live RTTM file is rendered from finalized events in the same read snapshot
/// as the transcript. Publish it with its siblings only after every format renders.
pub(crate) fn write_artifacts_from_snapshot(
    formats: &[OutputFormat],
    result: &TranscriptionResult,
    output_prefix: &Path,
    already_published: &[String],
    mut live_rttm: Option<File>,
) -> FwResult<Vec<PathBuf>> {
    let mut artifacts: Vec<(OutputFormat, PathBuf)> = Vec::new();

    for fmt in formats {
        if artifacts.iter().any(|(previous, _)| previous == fmt) {
            continue;
        }
        artifacts.push((*fmt, artifact_path(output_prefix, *fmt)));
    }

    let export_result = formats.contains(&OutputFormat::JsonFull).then(|| {
        let mut exported = result.clone();
        exported.artifact_paths = already_published
            .iter()
            .cloned()
            .chain(artifacts.iter().map(|(_, path)| path.display().to_string()))
            .collect();
        exported
    });
    let result = export_result.as_ref().unwrap_or(result);

    write_artifact_set(&artifacts, true, |format, path| match format {
        OutputFormat::Md => write_md(
            path,
            output_prefix,
            None,
            &result.transcript,
            &result.segments,
            result.raw_output.get("dropped_windows"),
        ),
        OutputFormat::Txt => write_txt(path, &result.transcript, &result.segments),
        OutputFormat::Vtt => write_vtt(path, &result.segments),
        OutputFormat::Srt => write_srt(path, &result.segments),
        OutputFormat::Csv => write_csv(path, &result.segments),
        OutputFormat::Json => write_json(path, result),
        OutputFormat::JsonFull => write_json_full(path, result),
        OutputFormat::Lrc => write_lrc(path, &result.segments),
        OutputFormat::Rttm => {
            if let Some(mut source) = live_rttm.take() {
                return write_atomic(path, |writer| {
                    std::io::copy(&mut source, writer)?;
                    Ok(())
                });
            }
            let report = result
                .diarization
                .as_ref()
                .filter(|report| {
                    report.speaker_evidence_mode
                        != crate::model::DiarizationSpeakerEvidenceMode::None
                })
                .ok_or_else(|| {
                    FwError::InvalidRequest(
                        "RTTM export requires a diarization report with speaker activity evidence"
                            .to_owned(),
                    )
                })?;
            report.validate().map_err(|error| {
                FwError::InvalidRequest(format!(
                    "invalid diarization report for RTTM export: {error}"
                ))
            })?;
            let recording = rttm_recording_id(output_prefix)?;
            write_atomic(path, |writer| {
                write_rttm_turns(writer, &recording, &report.turns)
            })
        }
    })
}

/// Publish only requested formats under the engine-generated run prefix.
pub(crate) fn write_recovery_artifacts(
    formats: &[OutputFormat],
    prefix: &Path,
    recovery: &RecoverableTranscript,
    protected: &ProtectedInputPaths,
) -> RecoveryArtifacts {
    let mut report = RecoveryArtifacts::default();
    // Bridges may obtain the canonical text and the timed segments from
    // independent outputs. Check coverage once before publishing any format.
    let segments_cover_text = recovery.transcript.split_whitespace().eq(recovery
        .segments
        .iter()
        .flat_map(|segment| segment.text.split_whitespace()));
    let mut attempted = Vec::new();
    for &format in formats {
        if attempted.contains(&format) {
            continue;
        }
        attempted.push(format);
        let destination = artifact_path(prefix, format);
        let published = protected.check_destination(&destination).and_then(|()| {
            write_artifact_set(&[(format, destination.clone())], false, |_, staging| {
                write_recovery_format(format, staging, prefix, recovery, segments_cover_text)
            })
        });
        match published {
            Ok(_) => report
                .artifact_paths
                .push(destination.display().to_string()),
            Err(error) => report.warnings.push(format!(
                "Could not export incomplete {format:?} to {}: {error}",
                destination.display()
            )),
        }
    }
    report
}

fn write_recovery_format(
    format: OutputFormat,
    path: &Path,
    prefix: &Path,
    recovery: &RecoverableTranscript,
    segments_cover_text: bool,
) -> FwResult<()> {
    let segments = &recovery.segments;
    // A partial subtitle must retain all recovered words on the real source
    // timeline. An untimed transcript still exports losslessly to TXT or JSON.
    let timed_format = matches!(
        format,
        OutputFormat::Srt | OutputFormat::Vtt | OutputFormat::Lrc | OutputFormat::Csv
    );
    if timed_format && !segments_cover_text {
        return Err(FwError::InvalidRequest(
            "timed segments do not cover the canonical recovered transcript".to_owned(),
        ));
    }
    if timed_format
        && (segments.is_empty()
            || segments.iter().any(|segment| {
                segment.start_sec.is_none()
                    || (format != OutputFormat::Lrc && segment.end_sec.is_none())
            }))
    {
        return Err(FwError::InvalidRequest(
            "source timestamps are unavailable for some recovered text".to_owned(),
        ));
    }
    // Untimed formats keep all the words even where the segments do not.
    let covering: &[TranscriptionSegment] = if segments_cover_text { segments } else { &[] };
    match format {
        OutputFormat::Md => write_md(
            path,
            prefix,
            Some("Incomplete: the run stopped before it was finished."),
            &recovery.transcript,
            covering,
            None,
        ),
        OutputFormat::Txt => write_txt(path, &recovery.transcript, covering),
        OutputFormat::Vtt => write_vtt(path, segments),
        OutputFormat::Srt => write_srt(path, segments),
        OutputFormat::Csv => write_csv(path, segments),
        OutputFormat::Lrc => write_lrc(path, segments),
        OutputFormat::Rttm => Err(FwError::InvalidRequest(
            "recovered transcript has no finalized diarization turn report for RTTM".to_owned(),
        )),
        OutputFormat::Json => {
            #[derive(Serialize)]
            struct PartialJson<'a> {
                status: crate::error::RecoveryStatus,
                run_id: &'a str,
                transcript: &'a str,
                transcription: &'a [TranscriptionSegment],
            }
            write_atomic(path, |file| {
                serde_json::to_writer_pretty(
                    file,
                    &PartialJson {
                        status: recovery.status,
                        run_id: &recovery.run_id,
                        transcript: &recovery.transcript,
                        transcription: segments,
                    },
                )?;
                Ok(())
            })
        }
        OutputFormat::JsonFull => write_atomic(path, |file| {
            serde_json::to_writer_pretty(file, recovery)?;
            Ok(())
        }),
    }
}

fn write_artifact_set(
    artifacts: &[(OutputFormat, PathBuf)],
    replace_existing: bool,
    mut render: impl FnMut(OutputFormat, &Path) -> FwResult<()>,
) -> FwResult<Vec<PathBuf>> {
    let Some((_, first_path)) = artifacts.first() else {
        return Ok(Vec::new());
    };
    let parent = first_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    for (_, destination) in artifacts {
        match fs::symlink_metadata(destination) {
            Ok(metadata) if metadata.is_file() => {}
            Ok(_) => {
                return Err(FwError::InvalidRequest(format!(
                    "artifact destination is not a regular file: {}",
                    destination.display()
                )));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }

    fs::create_dir_all(parent)?;
    let mut staged = Vec::with_capacity(artifacts.len());
    for (format, destination) in artifacts {
        let temporary = tempfile::Builder::new()
            .prefix(".fw-export-")
            .tempfile_in(parent)?
            .into_temp_path();
        // Renderers can replace the staging path atomically. Close the reserved
        // descriptor first, then sync the rendered file at its current path.
        render(*format, &temporary)?;
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&temporary)?
            .sync_all()?;
        staged.push((*format, temporary, destination.clone()));
    }

    // Publish the inventory last, so a failed earlier replacement cannot leave
    // a new full JSON document advertising files that were never published.
    staged.sort_by_key(|(format, _, _)| *format == OutputFormat::JsonFull);
    for (published, (_, temporary, destination)) in staged.into_iter().enumerate() {
        let publication = if replace_existing {
            temporary.persist(&destination)
        } else {
            temporary.persist_noclobber(&destination)
        };
        publication.map_err(|error| {
            FwError::Io(std::io::Error::new(
                error.error.kind(),
                format!(
                    "could not publish artifact {} after {published} artifact(s) were already \
                     published; published files remain complete: {}",
                    destination.display(),
                    error.error
                ),
            ))
        })?;
    }

    #[cfg(unix)]
    File::open(parent)
        .and_then(|directory| directory.sync_all())
        .map_err(|error| {
            FwError::Io(std::io::Error::new(
                error.kind(),
                format!(
                    "all {} artifact(s) were published, but syncing directory {} failed: {error}",
                    artifacts.len(),
                    parent.display()
                ),
            ))
        })?;

    Ok(artifacts.iter().map(|(_, path)| path.clone()).collect())
}

/// Stage beside the destination so a failed render, write, or sync never
/// truncates an existing transcript. The rename publishes one complete file;
/// syncing the parent then confirms the directory entry on Unix filesystems.
fn write_atomic(
    path: &Path,
    render: impl FnOnce(&mut BufWriter<tempfile::NamedTempFile>) -> FwResult<()>,
) -> FwResult<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staging = tempfile::Builder::new()
        .prefix(".fw-export-")
        .suffix(".tmp")
        .tempfile_in(parent)?;
    let mut writer = BufWriter::new(staging);
    render(&mut writer)?;
    writer.flush()?;
    let staging = writer.into_inner().map_err(|error| error.into_error())?;
    let file: &File = staging.as_file();
    file.sync_all()?;
    staging
        .persist(path)
        .map_err(|error| crate::error::FwError::Io(error.error))?;
    #[cfg(unix)]
    File::open(parent)?.sync_all()?;
    Ok(())
}

/// RTTM uses whitespace-delimited identifiers. Encode arbitrary bytes reversibly,
/// including literal percent signs, so names cannot introduce extra fields or rows.
fn rttm_identifier(bytes: &[u8]) -> String {
    const HEX: &[u8] = b"0123456789ABCDEF";
    let mut token = String::with_capacity(bytes.len());
    for &byte in bytes {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-') {
            token.push(char::from(byte));
        } else {
            token.push('%');
            token.push(char::from(HEX[usize::from(byte >> 4)]));
            token.push(char::from(HEX[usize::from(byte & 15)]));
        }
    }
    token
}

pub(crate) fn rttm_recording_id(prefix: &Path) -> FwResult<String> {
    prefix
        .file_name()
        .map(|name| rttm_identifier(name.as_encoded_bytes()))
        .ok_or_else(|| {
            FwError::InvalidRequest(
                "RTTM export requires an output prefix with a recording name".into(),
            )
        })
}

fn write_rttm_turns(
    writer: &mut impl Write,
    recording: &str,
    turns: &[crate::model::DiarizationTurn],
) -> FwResult<()> {
    for turn in turns {
        // RTTM SPEAKER rows assert an identity. Unknown activity stays in
        // JSON; grouping it under one speaker would invent an identity.
        let Some(speaker) = &turn.speaker_ref else {
            continue;
        };
        let start = turn.start_ms;
        let duration = turn.end_ms - start; // validated diarization report
        writeln!(
            writer,
            "SPEAKER {recording} 1 {}.{:03} {}.{:03} <NA> <NA> {} <NA> <NA>",
            start / 1_000,
            start % 1_000,
            duration / 1_000,
            duration % 1_000,
            rttm_identifier(speaker.as_bytes())
        )?;
    }
    Ok(())
}

/// The transcript as a conversation, titled with the recording's name.
fn write_md(
    path: &Path,
    prefix: &Path,
    note: Option<&str>,
    transcript: &str,
    segments: &[TranscriptionSegment],
    dropped: Option<&serde_json::Value>,
) -> FwResult<()> {
    let title = prefix.file_name().unwrap_or_default().to_string_lossy();
    let page =
        crate::youtube::render::render_conversation(&title, note, transcript, segments, dropped)?;
    write_atomic(path, |file| {
        file.write_all(page.as_bytes())?;
        Ok(())
    })
}

fn write_txt(path: &Path, transcript: &str, segments: &[TranscriptionSegment]) -> FwResult<()> {
    // BufWriter batches the per-segment writeln! into ~8 KiB write() syscalls
    // instead of one syscall per line — byte-identical output, far fewer syscalls
    // on long transcripts. Explicit flush surfaces write errors (raw-File drop
    // would swallow them).
    write_atomic(path, |mut file| {
        if segments.is_empty() && !transcript.is_empty() {
            writeln!(file, "{}", transcript)?;
        }
        for seg in segments {
            write_speaker_prefix(&mut file, seg)?;
            writeln!(file, "{}", seg.text)?;
        }
        Ok(())
    })
}

/// The transcript `fw transcribe` prints in human mode: one whisper.cpp-style
/// `[HH:MM:SS.mmm --> HH:MM:SS.mmm]` line per timed segment, with the
/// `[SPEAKER] ` prefix of the TXT format on diarized segments. A result with
/// no timed segment (e.g. `--no-timestamps`) prints its plain transcript.
#[must_use]
pub fn render_console_transcript(result: &TranscriptionResult) -> String {
    let timed = result
        .segments
        .iter()
        .any(|seg| seg.start_sec.is_some() && seg.end_sec.is_some());
    if !timed {
        return format!("{}\n", result.transcript);
    }
    let mut out = Vec::new();
    for seg in &result.segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        // Writes into a Vec cannot fail.
        if let (Some(start), Some(end)) = (seg.start_sec, seg.end_sec) {
            let _ = write!(
                out,
                "[{} --> {}]  ",
                format_timestamp_vtt(start),
                format_timestamp_vtt(end)
            );
        }
        let _ = write_speaker_prefix(&mut out, seg);
        let _ = writeln!(out, "{text}");
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The segment's diarization label, ready to embed in a line-oriented format:
/// `None` for undiarized or blank labels (so undiarized output stays
/// byte-identical), with line breaks folded to spaces so a hostile or malformed
/// backend label cannot split a cue or a transcript line.
fn speaker_label(seg: &TranscriptionSegment) -> Option<std::borrow::Cow<'_, str>> {
    let speaker = seg.speaker.as_deref()?.trim();
    if speaker.is_empty() {
        return None;
    }
    if speaker.contains(['\n', '\r']) {
        Some(std::borrow::Cow::Owned(speaker.replace(['\n', '\r'], " ")))
    } else {
        Some(std::borrow::Cow::Borrowed(speaker))
    }
}

/// `[SPEAKER_01] ` prefix used by the TXT, SRT, and LRC writers for diarized
/// segments (the shape the README documents for those formats).
fn write_speaker_prefix(
    writer: &mut impl Write,
    seg: &TranscriptionSegment,
) -> std::io::Result<()> {
    match speaker_label(seg) {
        Some(speaker) => write!(writer, "[{speaker}] "),
        None => Ok(()),
    }
}

/// Literal WebVTT text, including voice annotations. Escaping `&`, `<`, and
/// `>` keeps transcript text out of the cue markup/entity parser and also
/// prevents a spoken `-->` from becoming a cue-timing delimiter.
fn write_vtt_text(writer: &mut impl Write, text: &str) -> std::io::Result<()> {
    let mut copied = 0;
    for (index, symbol) in text.match_indices(['&', '<', '>']) {
        writer.write_all(&text.as_bytes()[copied..index])?;
        writer.write_all(match symbol {
            "&" => b"&amp;",
            "<" => b"&lt;",
            _ => b"&gt;",
        })?;
        copied = index + 1;
    }
    writer.write_all(&text.as_bytes()[copied..])
}

/// Write the body of one subtitle cue without letting transcript line breaks
/// terminate it. Ordinary nonempty lines keep their text and line boundaries;
/// CRLF and lone CR become LF, while leading/trailing and interior blank lines
/// are omitted. Blank lines delimit both SRT and WebVTT cues, so retaining one
/// inside the body would leave every subsequent line outside its timestamp.
fn write_subtitle_text(writer: &mut impl Write, text: &str, webvtt: bool) -> std::io::Result<()> {
    for (index, line) in text
        .split(['\r', '\n'])
        .filter(|line| !line.trim().is_empty())
        .enumerate()
    {
        if index > 0 {
            writer.write_all(b"\n")?;
        }
        if webvtt {
            write_vtt_text(writer, line)?;
        } else {
            writer.write_all(line.as_bytes())?;
        }
    }
    Ok(())
}

/// VTT cue timestamp (`HH:MM:SS.mmm`) rendered straight into the output writer
/// via [`Display`](std::fmt::Display), with no intermediate `String` allocation —
/// the same allocation-free lever already applied to SRT (`SrtTimestamp`, commit
/// 6de0c5e). `write_vtt` emits two of these per cue; the previous `format!`-into-
/// `String` form allocated twice per segment. Byte-identical output.
#[derive(Clone, Copy)]
struct VttTimestamp(u64);

impl std::fmt::Display for VttTimestamp {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let total_ms = self.0;
        let h = total_ms / 3_600_000;
        let m = (total_ms % 3_600_000) / 60_000;
        let s = (total_ms % 60_000) / 1000;
        let ms = total_ms % 1000;
        write!(formatter, "{h:02}:{m:02}:{s:02}.{ms:03}")
    }
}

fn format_timestamp_vtt(seconds: f64) -> VttTimestamp {
    VttTimestamp((seconds * 1000.0).round() as u64)
}

/// Independent `format!`-based reference used by the byte-exactness unit test.
#[cfg(test)]
fn format_timestamp_vtt_owned(seconds: f64) -> String {
    let total_ms = (seconds * 1000.0).round() as u64;
    let h = total_ms / 3_600_000;
    let m = (total_ms % 3_600_000) / 60_000;
    let s = (total_ms % 60_000) / 1000;
    let ms = total_ms % 1000;
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

#[derive(Clone, Copy)]
struct SrtTimestamp(u64);

impl std::fmt::Display for SrtTimestamp {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let total_ms = self.0;
        let h = total_ms / 3_600_000;
        let m = (total_ms % 3_600_000) / 60_000;
        let s = (total_ms % 60_000) / 1000;
        let ms = total_ms % 1000;
        write!(formatter, "{h:02}:{m:02}:{s:02},{ms:03}")
    }
}

fn format_timestamp_srt(seconds: f64) -> SrtTimestamp {
    SrtTimestamp((seconds * 1000.0).round() as u64)
}

#[cfg(test)]
fn format_timestamp_srt_owned(seconds: f64) -> String {
    let total_ms = (seconds * 1000.0).round() as u64;
    let h = total_ms / 3_600_000;
    let m = (total_ms % 3_600_000) / 60_000;
    let s = (total_ms % 60_000) / 1000;
    let ms = total_ms % 1000;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

fn write_vtt(path: &Path, segments: &[TranscriptionSegment]) -> FwResult<()> {
    write_atomic(path, |mut file| {
        writeln!(file, "WEBVTT\n")?;
        for seg in segments {
            if let (Some(start), Some(end)) = (seg.start_sec, seg.end_sec) {
                writeln!(
                    file,
                    "{} --> {}",
                    format_timestamp_vtt(start),
                    format_timestamp_vtt(end)
                )?;
                match speaker_label(seg) {
                    Some(speaker) => {
                        file.write_all(b"<v ")?;
                        write_vtt_text(&mut file, &speaker)?;
                        file.write_all(b">")?;
                        write_subtitle_text(&mut file, &seg.text, true)?;
                        file.write_all(b"</v>\n\n")?;
                    }
                    None => {
                        write_subtitle_text(&mut file, &seg.text, true)?;
                        file.write_all(b"\n\n")?;
                    }
                }
            }
        }
        Ok(())
    })
}

fn write_srt(path: &Path, segments: &[TranscriptionSegment]) -> FwResult<()> {
    write_atomic(path, |mut file| {
        let mut cue_number = 0usize;
        for seg in segments {
            if let (Some(start), Some(end)) = (seg.start_sec, seg.end_sec) {
                cue_number += 1;
                writeln!(file, "{cue_number}")?;
                writeln!(
                    file,
                    "{} --> {}",
                    format_timestamp_srt(start),
                    format_timestamp_srt(end)
                )?;
                write_speaker_prefix(&mut file, seg)?;
                write_subtitle_text(&mut file, &seg.text, false)?;
                file.write_all(b"\n\n")?;
            }
        }
        Ok(())
    })
}

fn write_csv_escaped(writer: &mut impl Write, value: &str) -> std::io::Result<()> {
    let bytes = value.as_bytes();
    let mut copied = 0;
    for (quote, _) in value.match_indices('"') {
        writer.write_all(&bytes[copied..quote])?;
        writer.write_all(b"\"\"")?;
        copied = quote + 1;
    }
    writer.write_all(&bytes[copied..])
}

fn write_csv_rows(
    writer: &mut impl Write,
    segments: &[TranscriptionSegment],
) -> std::io::Result<()> {
    writeln!(writer, "start,end,speaker,text")?;
    for seg in segments {
        let start = seg.start_sec.unwrap_or(0.0);
        let end = seg.end_sec.unwrap_or(0.0);
        let speaker = seg.speaker.as_deref().unwrap_or("");
        write!(writer, "{start},{end},\"")?;
        write_csv_escaped(writer, speaker)?;
        writer.write_all(b"\",\"")?;
        write_csv_escaped(writer, &seg.text)?;
        writer.write_all(b"\"\n")?;
    }
    Ok(())
}

fn write_csv(path: &Path, segments: &[TranscriptionSegment]) -> FwResult<()> {
    write_atomic(path, |mut file| {
        write_csv_rows(&mut file, segments)?;
        Ok(())
    })
}

#[derive(Serialize)]
struct JsonTranscript<'a> {
    transcription: &'a [TranscriptionSegment],
}

fn write_json(path: &Path, result: &TranscriptionResult) -> FwResult<()> {
    write_atomic(path, |file| {
        serde_json::to_writer_pretty(
            file,
            &JsonTranscript {
                transcription: &result.segments,
            },
        )?;
        Ok(())
    })
}

fn write_json_full(path: &Path, result: &TranscriptionResult) -> FwResult<()> {
    write_atomic(path, |file| {
        serde_json::to_writer_pretty(file, result)?;
        Ok(())
    })
}

fn write_lrc(path: &Path, segments: &[TranscriptionSegment]) -> FwResult<()> {
    write_atomic(path, |mut file| {
        for seg in segments {
            if let Some(start) = seg.start_sec {
                let total_ms = (start * 1000.0).round() as u64;
                let m = total_ms / 60_000;
                let s = (total_ms % 60_000) / 1000;
                let cs = (total_ms % 1000) / 10;
                write!(file, "[{m:02}:{s:02}.{cs:02}] ")?;
                write_speaker_prefix(&mut file, seg)?;
                writeln!(file, "{}", seg.text)?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rttm_retains_overlapping_lanes_exact_milliseconds_and_distinct_opaque_ids() {
        let turn = |start_ms, end_ms, name: Option<&str>| crate::model::DiarizationTurn {
            start_ms,
            end_ms,
            speaker_ref: name.map(str::to_owned),
            speaker_confidence: None,
            change_confidence: None,
            overlap_suspected: false,
            hard_hint_attributed: false,
        };
        let turns = [
            turn(7, 1_308, Some("a b")),
            turn(500, 1_501, Some("a%20b")),
            turn(900, 1_004, None),
            turn(3_004, 3_005, Some("甲\n乙")),
        ];
        let mut output = Vec::new();
        write_rttm_turns(&mut output, &rttm_identifier(b"session one"), &turns).unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            concat!(
                "SPEAKER session%20one 1 0.007 1.301 <NA> <NA> a%20b <NA> <NA>\n",
                "SPEAKER session%20one 1 0.500 1.001 <NA> <NA> a%2520b <NA> <NA>\n",
                "SPEAKER session%20one 1 3.004 0.001 <NA> <NA> %E7%94%B2%0A%E4%B9%99 <NA> <NA>\n",
            )
        );
    }

    #[test]
    fn named_speakers_replace_their_labels_or_nothing_changes() {
        let segments: Vec<_> = [Some("A"), Some(" B "), None, Some("C"), Some("A")]
            .into_iter()
            .map(|speaker| TranscriptionSegment {
                text: "words".to_owned(),
                start_sec: None,
                end_sec: None,
                speaker: speaker.map(str::to_owned),
                confidence: None,
            })
            .collect();
        let name = |format, segments: &[TranscriptionSegment], names: &[(&str, &str)]| {
            let mut segments = segments.to_vec();
            let names: Vec<_> = names
                .iter()
                .map(|(label, name)| ((*label).to_owned(), (*name).to_owned()))
                .collect();
            super::name_speakers(&[OutputFormat::Txt, format], &mut segments, &names)
                .map(|()| segments.into_iter().map(|s| s.speaker).collect::<Vec<_>>())
                .map_err(|error| error.to_string())
        };
        let some = |speaker: &str| Some(speaker.to_owned());

        // Swapped labels stay apart; labels with one name become one speaker.
        assert_eq!(
            name(OutputFormat::Md, &segments, &[("A", "B"), ("B", "A")]).unwrap(),
            [some("B"), some("A"), None, some("C"), some("B")]
        );
        assert_eq!(
            name(OutputFormat::Srt, &segments, &[("A", "Ann"), ("C", "Ann")]).unwrap(),
            [some("Ann"), some(" B "), None, some("Ann"), some("Ann")]
        );
        for (format, segments, names, reason) in [
            (OutputFormat::Md, &segments[..], vec![("D", "x")], "A, B, C"),
            (
                OutputFormat::Md,
                &segments[2..3],
                vec![("A", "x")],
                "no speaker labels",
            ),
            (
                OutputFormat::Md,
                &segments[..],
                vec![("A", "x"), ("A", "y")],
                "named twice",
            ),
            (
                OutputFormat::Json,
                &segments[..],
                vec![("A", "x")],
                "keep the run's own",
            ),
            (
                OutputFormat::JsonFull,
                &segments[..],
                vec![("A", "x")],
                "keep the run's own",
            ),
            (
                OutputFormat::Rttm,
                &segments[..],
                vec![("A", "x")],
                "keep the run's own",
            ),
        ] {
            let error = name(format, segments, &names).unwrap_err();
            assert!(error.contains(reason), "{format:?}: {error}");
        }
        assert!(name(OutputFormat::Json, &segments, &[]).is_ok());
    }

    #[test]
    fn partial_exports_preserve_existing_destinations_and_skip_unavailable_timings() {
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join("meeting.test-run.partial");
        let original = dir.path().join("input.wav");
        fs::write(&original, b"source recording").unwrap();
        let partial_txt = artifact_path(&prefix, OutputFormat::Txt);
        fs::hard_link(&original, &partial_txt).unwrap();
        let partial_csv = artifact_path(&prefix, OutputFormat::Csv);
        fs::write(&partial_csv, b"existing recovery").unwrap();
        let mut protected = ProtectedInputPaths::default();
        protected.protect(&original);
        let mut recovery = RecoverableTranscript {
            schema_version: "franken-whisper-recoverable-transcript-v1",
            status: crate::error::RecoveryStatus::Incomplete,
            run_id: "test-run".to_owned(),
            failed_stage: "diarize".to_owned(),
            completed_stage: "backend".to_owned(),
            backend: "whisper_cpp".to_owned(),
            language: None,
            transcript: "surviving words".to_owned(),
            segments: vec![TranscriptionSegment {
                text: "surviving words".to_owned(),
                start_sec: Some(3.0),
                end_sec: Some(4.0),
                speaker: Some("Alice".to_owned()),
                confidence: None,
            }],
        };
        let formats = [OutputFormat::Txt, OutputFormat::Csv, OutputFormat::JsonFull];
        let report = write_recovery_artifacts(&formats, &prefix, &recovery, &protected);
        assert_eq!(report.artifact_paths.len(), 1);
        assert_eq!(report.warnings.len(), 2);
        assert_eq!(fs::read(&original).unwrap(), b"source recording");
        assert_eq!(fs::read(&partial_csv).unwrap(), b"existing recovery");
        let full = serde_json::from_reader::<_, serde_json::Value>(
            File::open(&report.artifact_paths[0]).unwrap(),
        )
        .unwrap();
        assert_eq!(full["segments"][0]["speaker"], "Alice");
        recovery.segments[0].start_sec = None;
        let report = write_recovery_artifacts(
            &[OutputFormat::Srt, OutputFormat::Json],
            &prefix,
            &recovery,
            &protected,
        );
        assert_eq!(report.artifact_paths.len(), 1);
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("source timestamps"));
        assert!(!artifact_path(&prefix, OutputFormat::Srt).exists());

        // Preserve canonical bridge text even if an independent subtitle
        // stream contains only its first few words.
        recovery.segments[0].start_sec = Some(3.0);
        recovery.transcript.push_str(" with unmatched tail");
        let prefix = dir.path().join("incomplete-segments.partial");
        let report = write_recovery_artifacts(
            &[
                OutputFormat::Srt,
                OutputFormat::Txt,
                OutputFormat::Json,
                OutputFormat::Md,
            ],
            &prefix,
            &recovery,
            &protected,
        );
        assert_eq!(report.artifact_paths.len(), 3);
        assert_eq!(
            fs::read_to_string(artifact_path(&prefix, OutputFormat::Md)).unwrap(),
            "# incomplete-segments.partial\n\n\
             > Incomplete: the run stopped before it was finished.\n\n\
             surviving words with unmatched tail\n"
        );
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("do not cover"));
        assert!(!artifact_path(&prefix, OutputFormat::Srt).exists());
        assert_eq!(
            fs::read_to_string(artifact_path(&prefix, OutputFormat::Txt)).unwrap(),
            "surviving words with unmatched tail\n"
        );
        let compact: serde_json::Value = serde_json::from_reader(
            File::open(artifact_path(&prefix, OutputFormat::Json)).unwrap(),
        )
        .unwrap();
        assert_eq!(compact["transcript"], recovery.transcript);
        assert_eq!(compact["transcription"][0]["text"], "surviving words");
    }

    #[test]
    fn render_failure_preserves_every_previous_artifact() {
        let dir = tempfile::tempdir().expect("tempdir");
        let txt = dir.path().join("meeting.txt");
        let vtt = dir.path().join("meeting.vtt");
        fs::write(&txt, "previous TXT").expect("previous TXT");
        fs::write(&vtt, "previous VTT").expect("previous VTT");
        let artifacts = vec![
            (OutputFormat::Txt, txt.clone()),
            (OutputFormat::Vtt, vtt.clone()),
        ];

        let error = write_artifact_set(&artifacts, true, |format, path| {
            fs::write(path, "replacement")?;
            if format == OutputFormat::Vtt {
                return Err(std::io::Error::other("injected render failure").into());
            }
            Ok(())
        })
        .expect_err("later render must fail");

        assert!(error.to_string().contains("injected render failure"));
        assert_eq!(fs::read_to_string(txt).expect("read TXT"), "previous TXT");
        assert_eq!(fs::read_to_string(vtt).expect("read VTT"), "previous VTT");
        assert_eq!(fs::read_dir(dir.path()).expect("read directory").count(), 2);
    }

    #[test]
    fn protects_all_requested_formats_and_reserves_missing_destinations() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("meeting.part1");
        let mut protected = super::ProtectedInputPaths::default();
        for (format, ext) in [
            (OutputFormat::Md, "md"),
            (OutputFormat::Txt, "txt"),
            (OutputFormat::Vtt, "vtt"),
            (OutputFormat::Srt, "srt"),
            (OutputFormat::Csv, "csv"),
            (OutputFormat::Json, "json"),
            (OutputFormat::JsonFull, "json_full"),
            (OutputFormat::Lrc, "lrc"),
        ] {
            let path = dir.path().join(format!("meeting.part1.{ext}"));
            protected
                .check_formats(&prefix, &[format])
                .expect("free destination");
            protected.protect(&path);
            let error = protected
                .check_formats(&prefix, &[format])
                .expect_err("reserved destination");
            assert!(error.to_string().contains(&format!("meeting.part1.{ext}")));
        }
    }

    #[test]
    fn nonregular_destination_is_rejected_before_any_rendering() {
        let dir = tempfile::tempdir().expect("tempdir");
        let txt = dir.path().join("meeting.txt");
        let vtt = dir.path().join("meeting.vtt");
        fs::write(&txt, "previous TXT").expect("previous TXT");
        fs::create_dir(&vtt).expect("conflicting directory");
        let artifacts = vec![(OutputFormat::Txt, txt.clone()), (OutputFormat::Vtt, vtt)];
        let mut calls = 0;

        let error = write_artifact_set(&artifacts, true, |_, _| {
            calls += 1;
            Ok(())
        })
        .expect_err("directory is not an artifact file");

        assert!(error.to_string().contains("not a regular file"));
        assert_eq!(calls, 0);
        assert_eq!(fs::read_to_string(txt).expect("read TXT"), "previous TXT");
    }

    #[cfg(unix)]
    #[test]
    fn dangling_artifact_symlink_is_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let destination = dir.path().join("meeting.txt");
        let target = dir.path().join("unrelated.txt");
        std::os::unix::fs::symlink(&target, &destination).expect("dangling symlink");
        let mut calls = 0;

        write_artifact_set(&[(OutputFormat::Txt, destination.clone())], true, |_, _| {
            calls += 1;
            Ok(())
        })
        .expect_err("symlink is not an artifact file");

        assert_eq!(calls, 0);
        assert!(
            fs::symlink_metadata(destination)
                .expect("link remains")
                .file_type()
                .is_symlink()
        );
        assert!(!target.exists());
    }

    #[test]
    fn publication_failure_reports_complete_files_already_published() {
        let dir = tempfile::tempdir().expect("tempdir");
        let txt = dir.path().join("meeting.txt");
        let vtt = dir.path().join("meeting.vtt");
        fs::write(&txt, "previous TXT").expect("previous TXT");
        let artifacts = vec![
            (OutputFormat::Txt, txt.clone()),
            (OutputFormat::Vtt, vtt.clone()),
        ];

        let error = write_artifact_set(&artifacts, true, |format, path| {
            fs::write(path, "complete replacement")?;
            // Simulate a conflicting destination appearing after preflight.
            if format == OutputFormat::Vtt {
                fs::create_dir(&vtt)?;
            }
            Ok(())
        })
        .expect_err("late publication conflict");

        assert!(
            error
                .to_string()
                .contains("after 1 artifact(s) were already published")
        );
        assert_eq!(
            fs::read_to_string(txt).expect("read TXT"),
            "complete replacement"
        );
        assert!(vtt.is_dir());
        assert_eq!(fs::read_dir(dir.path()).expect("read directory").count(), 2);
    }

    #[test]
    fn full_json_describes_the_new_complete_artifact_set() {
        let result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: "hello".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.0),
                text: "hello".to_owned(),
                speaker: None,
                confidence: Some(0.9),
            }],
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({"language": "en", "metadata": "preserved"}),
            artifact_paths: vec!["original/meeting.srt".to_owned()],
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("new-directory/meeting");
        let paths = write_artifacts(
            &[OutputFormat::JsonFull, OutputFormat::Txt, OutputFormat::Txt],
            &result,
            &prefix,
        )
        .expect("publish new artifact set");

        assert_eq!(
            paths,
            vec![
                prefix.with_extension("json_full"),
                prefix.with_extension("txt")
            ]
        );
        let exported: TranscriptionResult =
            serde_json::from_slice(&fs::read(&paths[0]).expect("read full JSON"))
                .expect("parse full JSON");
        assert_eq!(
            exported.artifact_paths,
            paths
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
        );
        assert_eq!(exported.language, result.language);
        assert_eq!(exported.raw_output, result.raw_output);
        assert_eq!(exported.segments, result.segments);
        assert_eq!(result.artifact_paths, vec!["original/meeting.srt"]);
        assert_eq!(fs::read_to_string(&paths[1]).expect("read TXT"), "hello\n");
        assert_eq!(
            fs::read_dir(prefix.parent().expect("parent"))
                .expect("read output directory")
                .count(),
            2
        );
    }

    #[test]
    fn full_json_inventory_is_not_published_before_other_artifacts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let full = dir.path().join("meeting.json_full");
        let txt = dir.path().join("meeting.txt");
        fs::write(&full, "previous full JSON").expect("previous inventory");
        let artifacts = vec![
            (OutputFormat::JsonFull, full.clone()),
            (OutputFormat::Txt, txt.clone()),
        ];

        write_artifact_set(&artifacts, true, |format, path| {
            fs::write(path, "replacement")?;
            if format == OutputFormat::Txt {
                fs::create_dir(&txt)?;
            }
            Ok(())
        })
        .expect_err("late TXT publication conflict");

        assert_eq!(
            fs::read_to_string(full).expect("read inventory"),
            "previous full JSON"
        );
        assert!(txt.is_dir());
    }

    #[test]
    fn atomic_export_failure_preserves_existing_bytes_and_open_reader() {
        use std::io::Read;

        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("transcript.txt");
        let previous = b"previous complete transcript\n";
        std::fs::write(&path, previous).expect("write original");
        let mut reader = File::open(&path).expect("open original reader");
        let error = write_atomic(&path, |writer| {
            // Force bytes through BufWriter into the staging file before the
            // simulated renderer failure; the old destination must stay whole.
            writer.write_all(&vec![b'x'; 32_768])?;
            writer.flush()?;
            assert_eq!(std::fs::read(&path)?, previous);
            Err(std::io::Error::other("render interrupted after partial output").into())
        })
        .expect_err("render failure is propagated");
        assert_eq!(error.error_code(), "FW-IO");
        assert!(error.to_string().contains("render interrupted"));
        assert_eq!(
            std::fs::read(&path).expect("read preserved output"),
            previous
        );
        let mut observed = Vec::new();
        reader
            .read_to_end(&mut observed)
            .expect("read original handle");
        assert_eq!(observed, previous);
        assert_eq!(
            std::fs::read_dir(directory.path())
                .expect("list outputs")
                .count(),
            1
        );
    }

    #[test]
    fn atomic_export_failure_never_publishes_a_new_partial_file() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("transcript.srt");
        write_atomic(&path, |writer| {
            writer.write_all(b"1\n00:00:00,000 -->")?;
            writer.flush()?;
            Err(std::io::Error::other("injected write failure").into())
        })
        .expect_err("write failure");
        assert!(!path.exists());
        assert_eq!(
            std::fs::read_dir(directory.path())
                .expect("list outputs")
                .count(),
            0
        );
    }

    #[test]
    fn atomic_export_publish_failure_preserves_destination_directory() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("transcript.txt");
        std::fs::create_dir(&path).expect("conflicting directory");
        let retained = path.join("keep.txt");
        std::fs::write(&retained, b"retained").expect("directory contents");
        write_atomic(&path, |writer| {
            writer.write_all(b"complete replacement\n")?;
            Ok(())
        })
        .expect_err("cannot replace directory with file");
        assert_eq!(
            std::fs::read(&retained).expect("retained contents"),
            b"retained"
        );
        assert_eq!(
            std::fs::read_dir(directory.path())
                .expect("list outputs")
                .count(),
            1
        );
    }

    #[cfg(unix)]
    #[test]
    fn atomic_export_replaces_each_format_without_mutating_old_hardlinks() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let prefix = directory.path().join("transcript");
        let result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: "recovered words".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.25),
                text: "recovered words".to_owned(),
                speaker: Some("SPEAKER_00".to_owned()),
                confidence: Some(0.9),
            }],
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({}),
            artifact_paths: Vec::new(),
        };
        let formats = [
            (OutputFormat::Md, "md"),
            (OutputFormat::Txt, "txt"),
            (OutputFormat::Vtt, "vtt"),
            (OutputFormat::Srt, "srt"),
            (OutputFormat::Csv, "csv"),
            (OutputFormat::Json, "json"),
            (OutputFormat::JsonFull, "json_full"),
            (OutputFormat::Lrc, "lrc"),
        ];
        for (format, extension) in formats {
            let path = prefix.with_extension(extension);
            let original_link = directory.path().join(format!("original.{extension}"));
            std::fs::write(&path, b"previous complete transcript\n").expect("write old artifact");
            std::fs::hard_link(&path, &original_link).expect("retain old inode");
            let paths = write_artifacts(&[format], &result, &prefix).expect("publish format");
            assert_eq!(paths, vec![path.clone()]);
            assert_eq!(
                std::fs::read(&original_link).expect("old artifact"),
                b"previous complete transcript\n",
                "{extension} must replace the file, not truncate its inode"
            );
            let replacement = std::fs::read_to_string(&path).expect("new artifact");
            assert!(replacement.contains("recovered words"), "{extension}");
        }
        assert_eq!(
            std::fs::read_dir(directory.path())
                .expect("list outputs")
                .count(),
            16
        );
    }

    fn historical_csv_bytes(result: &TranscriptionResult) -> Vec<u8> {
        let mut bytes = Vec::new();
        writeln!(bytes, "start,end,speaker,text").expect("write CSV header");
        for seg in &result.segments {
            let start = seg.start_sec.unwrap_or(0.0);
            let end = seg.end_sec.unwrap_or(0.0);
            let speaker = seg.speaker.as_deref().unwrap_or("");
            let escaped_speaker = speaker.replace('"', "\"\"");
            let escaped_text = seg.text.replace('"', "\"\"");
            writeln!(
                bytes,
                "{start},{end},\"{escaped_speaker}\",\"{escaped_text}\""
            )
            .expect("write historical CSV row");
        }
        bytes
    }

    fn streaming_csv_bytes(result: &TranscriptionResult) -> Vec<u8> {
        let mut bytes = Vec::new();
        write_csv_rows(&mut bytes, &result.segments).expect("write streaming CSV rows");
        bytes
    }

    fn owned_json_transcript_bytes(segments: &[TranscriptionSegment]) -> Vec<u8> {
        serde_json::to_vec_pretty(&serde_json::json!({ "transcription": segments }))
            .expect("serialize owned JSON transcript")
    }

    fn borrowed_json_transcript_bytes(segments: &[TranscriptionSegment]) -> Vec<u8> {
        serde_json::to_vec_pretty(&JsonTranscript {
            transcription: segments,
        })
        .expect("serialize borrowed JSON transcript")
    }

    #[test]
    fn test_format_timestamp_vtt() {
        assert_eq!(format_timestamp_vtt(0.0).to_string(), "00:00:00.000");
        assert_eq!(format_timestamp_vtt(1.5).to_string(), "00:00:01.500");
        assert_eq!(format_timestamp_vtt(3661.123).to_string(), "01:01:01.123");
        // The allocation-free Display wrapper must match the format!-based
        // reference bit-for-bit across a range of times (incl. hour rollover).
        for &sec in &[
            0.0,
            0.4999,
            0.5,
            1.5,
            59.999,
            3599.999,
            3661.123,
            86_399.999_5,
        ] {
            assert_eq!(
                format_timestamp_vtt(sec).to_string(),
                format_timestamp_vtt_owned(sec),
                "VTT timestamp mismatch at {sec}"
            );
        }
    }

    #[test]
    fn test_format_timestamp_srt() {
        let cases = [
            f64::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            0.000_49,
            0.000_5,
            1.5,
            59.999_5,
            3_661.123,
            f64::INFINITY,
            f64::NAN,
        ];
        for seconds in cases {
            assert_eq!(
                format_timestamp_srt(seconds).to_string(),
                format_timestamp_srt_owned(seconds),
                "timestamp bytes changed for {seconds:?}"
            );
        }
    }

    #[test]
    fn test_csv_escaping_speaker_and_text() {
        let result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: "".to_string(),
            language: None,
            segments: vec![TranscriptionSegment {
                start_sec: Some(1.0),
                end_sec: Some(2.0),
                text: "Hello, \"world\"".to_string(),
                speaker: Some("Speaker 1, \"Boss\"".to_string()),
                confidence: None,
            }],
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({}),
            artifact_paths: vec![],
        };

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.csv");
        write_csv(&path, &result.segments).unwrap();

        let content = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            content,
            "start,end,speaker,text\n1,2,\"Speaker 1, \"\"Boss\"\"\",\"Hello, \"\"world\"\"\"\n"
        );
    }

    #[test]
    fn streaming_csv_escape_matches_historical_bytes() {
        let cases = [
            (None, ""),
            (Some("speaker"), "plain transcript"),
            (Some("\"start"), "middle \" quote"),
            (Some("end\""), "consecutive \"\" quotes"),
            (Some("comma, CR\rLF\n"), "backslash \\ and 日本語 🎧"),
        ];
        let result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: String::new(),
            language: None,
            segments: cases
                .into_iter()
                .enumerate()
                .map(|(index, (speaker, text))| TranscriptionSegment {
                    start_sec: (index != 0).then_some(index as f64 * 1.25),
                    end_sec: Some(index as f64 * 1.25 + 1.0),
                    text: text.to_owned(),
                    speaker: speaker.map(str::to_owned),
                    confidence: None,
                })
                .collect(),
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({}),
            artifact_paths: Vec::new(),
        };

        assert_eq!(
            streaming_csv_bytes(&result),
            historical_csv_bytes(&result),
            "streaming CSV escape changed output bytes"
        );
    }

    #[test]
    #[ignore = "perf microbench, not a correctness gate"]
    fn streaming_csv_escape_perf() {
        use sha2::{Digest as _, Sha256};
        use std::hint::black_box;
        use std::time::Instant;

        const SAMPLES: usize = 21;
        const ITERATIONS: usize = 4_000;

        fn write_historical_rows(
            writer: &mut impl Write,
            result: &TranscriptionResult,
        ) -> std::io::Result<()> {
            writeln!(writer, "start,end,speaker,text")?;
            for seg in &result.segments {
                let start = seg.start_sec.unwrap_or(0.0);
                let end = seg.end_sec.unwrap_or(0.0);
                let speaker = seg.speaker.as_deref().unwrap_or("");
                let escaped_speaker = speaker.replace('"', "\"\"");
                let escaped_text = seg.text.replace('"', "\"\"");
                writeln!(
                    writer,
                    "{start},{end},\"{escaped_speaker}\",\"{escaped_text}\""
                )?;
            }
            Ok(())
        }

        fn time_historical(result: &TranscriptionResult, output: &mut Vec<u8>) -> u128 {
            let started = Instant::now();
            for _ in 0..ITERATIONS {
                output.clear();
                write_historical_rows(output, black_box(result)).expect("write historical CSV");
                black_box(output.as_slice());
            }
            started.elapsed().as_nanos()
        }

        fn time_streaming(result: &TranscriptionResult, output: &mut Vec<u8>) -> u128 {
            let started = Instant::now();
            for _ in 0..ITERATIONS {
                output.clear();
                write_csv_rows(output, &black_box(result).segments).expect("write streaming CSV");
                black_box(output.as_slice());
            }
            started.elapsed().as_nanos()
        }

        fn percentile(values: &[f64], percentile: usize) -> f64 {
            let mut sorted = values.to_vec();
            sorted.sort_by(f64::total_cmp);
            sorted[(sorted.len() - 1) * percentile / 100]
        }

        fn median_ns(values: &[u128]) -> u128 {
            let mut sorted = values.to_vec();
            sorted.sort_unstable();
            sorted[sorted.len() / 2]
        }

        let result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: String::new(),
            language: Some("en".to_owned()),
            segments: (0..32)
                .map(|index| TranscriptionSegment {
                    start_sec: Some(f64::from(index) * 1.25),
                    end_sec: Some(f64::from(index + 1) * 1.25),
                    text: if index % 8 == 0 {
                        format!(
                            "segment {index:02}: measured \"quoted\" transcript with Unicode λ and 🎧"
                        )
                    } else {
                        format!(
                            "segment {index:02}: measured transcript output with Unicode λ and 🎧"
                        )
                    },
                    speaker: (index % 4 == 0).then(|| format!("SPEAKER_{:02}", index % 3)),
                    confidence: Some(0.85 + f64::from(index % 10) / 100.0),
                })
                .collect(),
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({}),
            artifact_paths: Vec::new(),
        };
        let expected = historical_csv_bytes(&result);
        assert_eq!(streaming_csv_bytes(&result), expected, "exact CSV bytes");
        let executable = std::fs::read(std::env::current_exe().expect("test executable path"))
            .expect("read test executable");
        eprintln!(
            "csv_streaming_escape binary_sha256={} shape=current_like segments={} output_bytes={} output_sha256={}",
            crate::hex_lower(&Sha256::digest(executable)),
            result.segments.len(),
            expected.len(),
            crate::hex_lower(&Sha256::digest(&expected))
        );

        let mut null_first_output = Vec::with_capacity(expected.len());
        let mut null_second_output = Vec::with_capacity(expected.len());
        let mut historical_output = Vec::with_capacity(expected.len());
        let mut streaming_output = Vec::with_capacity(expected.len());
        for _ in 0..3 {
            black_box(time_historical(&result, &mut historical_output));
            black_box(time_streaming(&result, &mut streaming_output));
        }

        let mut null_ratios = Vec::with_capacity(SAMPLES);
        let mut speedups = Vec::with_capacity(SAMPLES);
        let mut historical_times = Vec::with_capacity(SAMPLES);
        let mut streaming_times = Vec::with_capacity(SAMPLES);
        for sample in 0..SAMPLES {
            let first = time_historical(&result, &mut null_first_output);
            let second = time_historical(&result, &mut null_second_output);
            let (numerator, denominator) = if sample % 2 == 0 {
                (first, second)
            } else {
                (second, first)
            };
            null_ratios.push(numerator as f64 / denominator as f64);

            let (historical, streaming) = if sample % 2 == 0 {
                (
                    time_historical(&result, &mut historical_output),
                    time_streaming(&result, &mut streaming_output),
                )
            } else {
                let streaming = time_streaming(&result, &mut streaming_output);
                let historical = time_historical(&result, &mut historical_output);
                (historical, streaming)
            };
            historical_times.push(historical);
            streaming_times.push(streaming);
            speedups.push(historical as f64 / streaming as f64);
        }

        let null_p10 = percentile(&null_ratios, 10);
        let null_median = percentile(&null_ratios, 50);
        let null_p90 = percentile(&null_ratios, 90);
        let speedup_p10 = percentile(&speedups, 10);
        let speedup_median = percentile(&speedups, 50);
        let speedup_p90 = percentile(&speedups, 90);
        let wins = speedups.iter().filter(|ratio| **ratio > 1.0).count();
        eprintln!(
            "csv_streaming_escape samples={SAMPLES} iterations={ITERATIONS} null_p10={null_p10:.6} null_median={null_median:.6} null_p90={null_p90:.6} historical_arm_median_ns={} streaming_arm_median_ns={} speedup_p10={speedup_p10:.6} speedup_median={speedup_median:.6} speedup_p90={speedup_p90:.6} wins={wins}/{SAMPLES}",
            median_ns(&historical_times),
            median_ns(&streaming_times)
        );
        eprintln!("csv_streaming_escape null_ratios={null_ratios:?} speedups={speedups:?}");

        assert!(
            (0.95..=1.05).contains(&null_median),
            "null median {null_median:.6} outside predeclared guard"
        );
        assert!(
            speedup_p10 > null_p90.max(1.05),
            "candidate p10 {speedup_p10:.6} did not clear max(null p90 {null_p90:.6}, 1.05)"
        );
        assert!(
            wins >= 18,
            "candidate won {wins}/{SAMPLES}; predeclared gate requires at least 18"
        );
    }

    #[test]
    fn borrowed_json_transcript_matches_owned_value_bytes() {
        let cases = [
            Vec::new(),
            vec![TranscriptionSegment {
                start_sec: None,
                end_sec: None,
                text: String::new(),
                speaker: None,
                confidence: None,
            }],
            vec![
                TranscriptionSegment {
                    start_sec: Some(-0.0),
                    end_sec: Some(1.25),
                    text: "line one\nline two \\\"quoted\\\" λ 🎧".to_owned(),
                    speaker: Some("SPEAKER_00/話者".to_owned()),
                    confidence: Some(0.9375),
                },
                TranscriptionSegment {
                    start_sec: Some(123.456_789),
                    end_sec: Some(456.789_012),
                    text: "第二段".repeat(64),
                    speaker: None,
                    confidence: Some(0.999_999),
                },
            ],
        ];

        for segments in &cases {
            assert_eq!(
                borrowed_json_transcript_bytes(segments),
                owned_json_transcript_bytes(segments),
                "borrowed JSON transcript bytes differ"
            );
        }

        assert_eq!(
            String::from_utf8(borrowed_json_transcript_bytes(&[])).expect("UTF-8 JSON"),
            "{\n  \"transcription\": []\n}"
        );
    }

    #[test]
    #[ignore = "perf microbench, not a correctness gate"]
    fn borrowed_json_transcript_serialization_perf() {
        use sha2::{Digest as _, Sha256};
        use std::hint::black_box;
        use std::time::Instant;

        const SAMPLES: usize = 21;

        let executable = std::fs::read(std::env::current_exe().expect("test executable path"))
            .expect("read test executable");
        eprintln!(
            "export_json_serialization binary_sha256={}",
            crate::hex_lower(&Sha256::digest(executable))
        );

        fn time_owned(segments: &[TranscriptionSegment], iterations: usize) -> u128 {
            let started = Instant::now();
            for _ in 0..iterations {
                let envelope = serde_json::json!({
                    "transcription": black_box(segments),
                });
                let mut bytes = Vec::new();
                serde_json::to_writer_pretty(&mut bytes, black_box(&envelope))
                    .expect("serialize owned JSON transcript");
                drop(black_box(bytes));
            }
            started.elapsed().as_nanos()
        }

        fn time_borrowed(segments: &[TranscriptionSegment], iterations: usize) -> u128 {
            let started = Instant::now();
            for _ in 0..iterations {
                let envelope = JsonTranscript {
                    transcription: black_box(segments),
                };
                let mut bytes = Vec::new();
                serde_json::to_writer_pretty(&mut bytes, black_box(&envelope))
                    .expect("serialize borrowed JSON transcript");
                drop(black_box(bytes));
            }
            started.elapsed().as_nanos()
        }

        fn percentile(values: &[f64], percentile: usize) -> f64 {
            let mut sorted = values.to_vec();
            sorted.sort_by(f64::total_cmp);
            sorted[(sorted.len() - 1) * percentile / 100]
        }

        fn median_ns(values: &[u128]) -> u128 {
            let mut sorted = values.to_vec();
            sorted.sort_unstable();
            sorted[sorted.len() / 2]
        }

        fn run_shape(name: &str, segments: &[TranscriptionSegment], iterations: usize) {
            let owned_bytes = owned_json_transcript_bytes(segments);
            let borrowed_bytes = borrowed_json_transcript_bytes(segments);
            assert_eq!(borrowed_bytes, owned_bytes, "{name} exact bytes");
            eprintln!(
                "export_json_serialization shape={name} segments={} output_bytes={} output_sha256={}",
                segments.len(),
                owned_bytes.len(),
                crate::hex_lower(&Sha256::digest(&owned_bytes))
            );

            for _ in 0..3 {
                black_box(time_owned(segments, iterations));
                black_box(time_borrowed(segments, iterations));
            }

            let mut null_ratios = Vec::with_capacity(SAMPLES);
            let mut speedups = Vec::with_capacity(SAMPLES);
            let mut owned_times = Vec::with_capacity(SAMPLES);
            let mut borrowed_times = Vec::with_capacity(SAMPLES);

            for sample in 0..SAMPLES {
                let null_first = time_owned(segments, iterations);
                let null_second = time_owned(segments, iterations);
                let (null_numerator, null_denominator) = if sample % 2 == 0 {
                    (null_first, null_second)
                } else {
                    (null_second, null_first)
                };
                null_ratios.push(null_numerator as f64 / null_denominator as f64);

                let (owned, borrowed) = if sample % 2 == 0 {
                    (
                        time_owned(segments, iterations),
                        time_borrowed(segments, iterations),
                    )
                } else {
                    let borrowed = time_borrowed(segments, iterations);
                    let owned = time_owned(segments, iterations);
                    (owned, borrowed)
                };
                owned_times.push(owned);
                borrowed_times.push(borrowed);
                speedups.push(owned as f64 / borrowed as f64);
            }

            let null_median = percentile(&null_ratios, 50);
            assert!(
                (0.95..=1.05).contains(&null_median),
                "{name} null median {null_median:.6} outside predeclared guard"
            );
            eprintln!(
                "export_json_serialization shape={name} samples={SAMPLES} iterations={iterations} null_p10={:.6} null_median={null_median:.6} null_p90={:.6} owned_arm_median_ns={} borrowed_arm_median_ns={} speedup_p10={:.6} speedup_median={:.6} speedup_p90={:.6}",
                percentile(&null_ratios, 10),
                percentile(&null_ratios, 90),
                median_ns(&owned_times),
                median_ns(&borrowed_times),
                percentile(&speedups, 10),
                percentile(&speedups, 50),
                percentile(&speedups, 90),
            );
            eprintln!(
                "export_json_serialization shape={name} null_ratios={null_ratios:?} speedups={speedups:?}"
            );
        }

        let current_like = (0..32)
            .map(|index| TranscriptionSegment {
                start_sec: Some(f64::from(index) * 1.25),
                end_sec: Some(f64::from(index + 1) * 1.25),
                text: format!(
                    "segment {index:02}: measured transcript output with Unicode λ and 🎧"
                ),
                speaker: (index % 4 == 0).then(|| format!("SPEAKER_{:02}", index % 3)),
                confidence: Some(0.85 + f64::from(index % 10) / 100.0),
            })
            .collect::<Vec<_>>();
        let long = (0..4_096)
            .map(|index| TranscriptionSegment {
                start_sec: Some(index as f64 * 0.75),
                end_sec: Some((index + 1) as f64 * 0.75),
                text: format!(
                    "long segment {index:04}: escaped \\\"text\\\", line-safe Unicode 日本語 {}",
                    "payload ".repeat(6)
                ),
                speaker: Some(format!("SPEAKER_{:02}", index % 16)),
                confidence: Some(0.8 + f64::from(index % 20) / 100.0),
            })
            .collect::<Vec<_>>();

        run_shape("current_like", &current_like, 1_000);
        run_shape("long", &long, 8);
    }

    /// Byte-exact output guard for the `BufWriter`-wrapped writers (srt/vtt/txt
    /// previously had no content test). Confirms the buffered+flushed writers emit
    /// the exact bytes across a multi-segment result — the buffering change must be
    /// transparent.
    #[test]
    fn writers_emit_byte_exact_content() {
        let result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: "hello world".to_string(),
            language: Some("en".to_string()),
            segments: vec![
                TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(1.5),
                    text: "hello".to_string(),
                    speaker: None,
                    confidence: None,
                },
                TranscriptionSegment {
                    start_sec: Some(1.5),
                    end_sec: Some(3.0),
                    text: "world".to_string(),
                    speaker: None,
                    confidence: None,
                },
            ],
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({}),
            artifact_paths: vec![],
        };
        let dir = tempfile::tempdir().unwrap();

        let srt = dir.path().join("o.srt");
        write_srt(&srt, &result.segments).unwrap();
        assert_eq!(
            std::fs::read_to_string(&srt).unwrap(),
            "1\n00:00:00,000 --> 00:00:01,500\nhello\n\n2\n00:00:01,500 --> 00:00:03,000\nworld\n\n"
        );

        let vtt = dir.path().join("o.vtt");
        write_vtt(&vtt, &result.segments).unwrap();
        assert_eq!(
            std::fs::read_to_string(&vtt).unwrap(),
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nhello\n\n00:00:01.500 --> 00:00:03.000\nworld\n\n"
        );

        let txt = dir.path().join("o.txt");
        write_txt(&txt, &result.transcript, &result.segments).unwrap();
        assert_eq!(std::fs::read_to_string(&txt).unwrap(), "hello\nworld\n");
    }

    #[test]
    fn console_transcript_shows_timed_speaker_lines_or_plain_text() {
        let segment = |start: Option<f64>, end: Option<f64>, text: &str, speaker: Option<&str>| {
            TranscriptionSegment {
                start_sec: start,
                end_sec: end,
                text: text.to_owned(),
                speaker: speaker.map(str::to_owned),
                confidence: None,
            }
        };
        let mut result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: "hello there. all clear".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![
                segment(Some(0.02), Some(10.44), " hello there.", Some("SPEAKER_00")),
                segment(Some(10.44), Some(3_725.5), "all clear", None),
                segment(Some(3_725.5), Some(3_726.0), "  ", None),
            ],
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({}),
            artifact_paths: Vec::new(),
        };
        assert_eq!(
            render_console_transcript(&result),
            "[00:00:00.020 --> 00:00:10.440]  [SPEAKER_00] hello there.\n\
             [00:00:10.440 --> 01:02:05.500]  all clear\n"
        );
        // --no-timestamps: nothing to place on a timeline, print the text.
        for seg in &mut result.segments {
            seg.start_sec = None;
            seg.end_sec = None;
        }
        assert_eq!(
            render_console_transcript(&result),
            "hello there. all clear\n"
        );
    }

    #[test]
    fn diarized_segments_carry_speaker_labels_in_every_text_format() {
        let segment =
            |start: f64, end: f64, text: &str, speaker: Option<&str>| TranscriptionSegment {
                start_sec: Some(start),
                end_sec: Some(end),
                text: text.to_owned(),
                speaker: speaker.map(str::to_owned),
                confidence: None,
            };
        let result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: "hello there all clear".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![
                segment(0.0, 1.5, "hello there", Some("SPEAKER_00")),
                segment(1.5, 3.0, "unlabelled", None),
                segment(3.0, 4.0, "blank label", Some("  ")),
                segment(4.0, 5.25, "all clear", Some("Ann <&> Bo\nb")),
            ],
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({}),
            artifact_paths: Vec::new(),
        };
        let dir = tempfile::tempdir().expect("tempdir");

        let txt = dir.path().join("d.txt");
        write_txt(&txt, &result.transcript, &result.segments).expect("write TXT");
        assert_eq!(
            std::fs::read_to_string(&txt).expect("read TXT"),
            "[SPEAKER_00] hello there\nunlabelled\nblank label\n[Ann <&> Bo b] all clear\n"
        );

        let srt = dir.path().join("d.srt");
        write_srt(&srt, &result.segments).expect("write SRT");
        assert_eq!(
            std::fs::read_to_string(&srt).expect("read SRT"),
            "1\n00:00:00,000 --> 00:00:01,500\n[SPEAKER_00] hello there\n\n\
             2\n00:00:01,500 --> 00:00:03,000\nunlabelled\n\n\
             3\n00:00:03,000 --> 00:00:04,000\nblank label\n\n\
             4\n00:00:04,000 --> 00:00:05,250\n[Ann <&> Bo b] all clear\n\n"
        );

        let vtt = dir.path().join("d.vtt");
        write_vtt(&vtt, &result.segments).expect("write VTT");
        assert_eq!(
            std::fs::read_to_string(&vtt).expect("read VTT"),
            "WEBVTT\n\n\
             00:00:00.000 --> 00:00:01.500\n<v SPEAKER_00>hello there</v>\n\n\
             00:00:01.500 --> 00:00:03.000\nunlabelled\n\n\
             00:00:03.000 --> 00:00:04.000\nblank label\n\n\
             00:00:04.000 --> 00:00:05.250\n<v Ann &lt;&amp;&gt; Bo b>all clear</v>\n\n"
        );

        let lrc = dir.path().join("d.lrc");
        write_lrc(&lrc, &result.segments).expect("write LRC");
        assert_eq!(
            std::fs::read_to_string(&lrc).expect("read LRC"),
            "[00:00.00] [SPEAKER_00] hello there\n[00:01.50] unlabelled\n\
             [00:03.00] blank label\n[00:04.00] [Ann <&> Bo b] all clear\n"
        );
    }

    #[test]
    fn vtt_keeps_transcript_markup_entities_and_timing_text_literal() {
        let text = "Use <name> &copy; &amp; <00:00:00.500> --> 日本語 🎧";
        let result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: text.to_owned(),
            language: Some("en".to_owned()),
            segments: vec![
                TranscriptionSegment {
                    start_sec: Some(0.0),
                    end_sec: Some(1.0),
                    text: text.to_owned(),
                    speaker: None,
                    confidence: None,
                },
                TranscriptionSegment {
                    start_sec: Some(1.0),
                    end_sec: Some(2.0),
                    text: "</v><b>Say &lt; literally.</b>".to_owned(),
                    speaker: Some("A < B & C > D".to_owned()),
                    confidence: None,
                },
            ],
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({}),
            artifact_paths: Vec::new(),
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("literal.vtt");

        write_vtt(&path, &result.segments).expect("write VTT");

        // WebVTT decodes character references once. In particular, spoken
        // entity syntax must retain its ampersand after that decoding, and a
        // transcript's timestamp-shaped tag must never become a karaoke cue.
        assert_eq!(
            fs::read_to_string(path).expect("read VTT"),
            "WEBVTT\n\n\
             00:00:00.000 --> 00:00:01.000\n\
             Use &lt;name&gt; &amp;copy; &amp;amp; &lt;00:00:00.500&gt; --&gt; 日本語 🎧\n\n\
             00:00:01.000 --> 00:00:02.000\n\
             <v A &lt; B &amp; C &gt; D>&lt;/v&gt;&lt;b&gt;Say &amp;lt; literally.&lt;/b&gt;</v>\n\n"
        );
        assert_eq!(result.segments[0].text, text);
        assert_eq!(result.segments[1].text, "</v><b>Say &lt; literally.</b>");
    }

    #[test]
    fn subtitle_blank_lines_cannot_orphan_the_rest_of_a_segment() {
        let texts = [
            "\r\nfirst line\r\nsecond line\r\n\r\n \t\r\n日本語 🎧\r\n",
            "single\nnewline",
            "\n\nfinal\rline\n\n",
        ];
        let result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: "first line second line 日本語 🎧 single newline final line".to_owned(),
            language: Some("en".to_owned()),
            segments: texts
                .iter()
                .enumerate()
                .map(|(index, text)| TranscriptionSegment {
                    start_sec: Some(index as f64),
                    end_sec: Some((index + 1) as f64),
                    text: (*text).to_owned(),
                    speaker: (index == 0).then(|| "SPEAKER_00".to_owned()),
                    confidence: None,
                })
                .collect(),
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({}),
            artifact_paths: Vec::new(),
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("multiline");

        write_artifacts(&[OutputFormat::Srt, OutputFormat::Vtt], &result, &prefix)
            .expect("export subtitles");

        assert_eq!(
            fs::read_to_string(dir.path().join("multiline.srt")).expect("read SRT"),
            "1\n00:00:00,000 --> 00:00:01,000\n\
             [SPEAKER_00] first line\nsecond line\n日本語 🎧\n\n\
             2\n00:00:01,000 --> 00:00:02,000\nsingle\nnewline\n\n\
             3\n00:00:02,000 --> 00:00:03,000\nfinal\nline\n\n"
        );
        assert_eq!(
            fs::read_to_string(dir.path().join("multiline.vtt")).expect("read VTT"),
            "WEBVTT\n\n\
             00:00:00.000 --> 00:00:01.000\n\
             <v SPEAKER_00>first line\nsecond line\n日本語 🎧</v>\n\n\
             00:00:01.000 --> 00:00:02.000\nsingle\nnewline\n\n\
             00:00:02.000 --> 00:00:03.000\nfinal\nline\n\n"
        );
        for (segment, original) in result.segments.iter().zip(texts) {
            assert_eq!(segment.text, original, "export must not alter stored text");
        }
    }

    #[test]
    fn srt_numbers_only_emitted_timed_cues() {
        let result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: "timed one timed two".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![
                TranscriptionSegment {
                    start_sec: None,
                    end_sec: None,
                    text: "untimed prefix".to_owned(),
                    speaker: None,
                    confidence: None,
                },
                TranscriptionSegment {
                    start_sec: Some(1.0),
                    end_sec: Some(2.0),
                    text: "timed one".to_owned(),
                    speaker: None,
                    confidence: None,
                },
                TranscriptionSegment {
                    start_sec: Some(2.0),
                    end_sec: None,
                    text: "partial timestamp".to_owned(),
                    speaker: None,
                    confidence: None,
                },
                TranscriptionSegment {
                    start_sec: Some(3.0),
                    end_sec: Some(4.0),
                    text: "timed two".to_owned(),
                    speaker: None,
                    confidence: None,
                },
            ],
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({}),
            artifact_paths: Vec::new(),
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("gapped-source.srt");

        write_srt(&path, &result.segments).expect("write SRT");

        assert_eq!(
            std::fs::read_to_string(path).expect("read SRT"),
            "1\n00:00:01,000 --> 00:00:02,000\ntimed one\n\n2\n00:00:03,000 --> 00:00:04,000\ntimed two\n\n"
        );
    }

    #[test]
    fn txt_uses_root_transcript_when_backend_emits_no_segments() {
        let result = TranscriptionResult {
            backend: crate::model::BackendKind::InsanelyFast,
            transcript: "root-only transcript".to_owned(),
            language: Some("en".to_owned()),
            segments: Vec::new(),
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({"text": "root-only transcript"}),
            artifact_paths: Vec::new(),
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("root-only.txt");

        write_txt(&path, &result.transcript, &result.segments).expect("write TXT");

        assert_eq!(
            std::fs::read_to_string(path).expect("read TXT"),
            "root-only transcript\n"
        );
    }

    // Darwin's filesystem APIs reject ill-formed UTF-8 path components with
    // EILSEQ even though Rust exposes Unix OsString byte constructors there.
    // Exercise the byte-preservation contract only on Unix targets whose file
    // APIs can actually create such a name.
    #[cfg(all(unix, not(target_vendor = "apple")))]
    #[test]
    fn artifact_extension_preserves_non_utf8_prefix_bytes() {
        use std::os::unix::ffi::OsStringExt;

        let result = TranscriptionResult {
            backend: crate::model::BackendKind::WhisperCpp,
            transcript: "hello".to_owned(),
            language: Some("en".to_owned()),
            segments: vec![TranscriptionSegment {
                start_sec: Some(0.0),
                end_sec: Some(1.0),
                text: "hello".to_owned(),
                speaker: None,
                confidence: None,
            }],
            acceleration: None,
            diarization: None,
            raw_output: serde_json::json!({}),
            artifact_paths: Vec::new(),
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir
            .path()
            .join(std::ffi::OsString::from_vec(b"artifact-\x80".to_vec()));
        let mut expected = prefix.as_os_str().to_os_string();
        expected.push(".txt");
        let expected = PathBuf::from(expected);

        let artifacts = write_artifacts(&[OutputFormat::Txt], &result, &prefix)
            .expect("write artifact with non-UTF-8 prefix");

        assert_eq!(artifacts, vec![expected.clone()]);
        assert_eq!(
            std::fs::read_to_string(expected).expect("read exact artifact path"),
            "hello\n"
        );
    }
}
