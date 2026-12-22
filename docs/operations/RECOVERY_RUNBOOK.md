# RECOVERY_RUNBOOK.md

## Purpose

Operational recovery for `franken_whisper` persistence and sync faults.

Canonical storage: `frankensqlite` (`fsqlite`) DB.

## Quick Triage Checklist

1. Identify failing operation:
- ingest
- backend run
- persist
- sync export
- sync import

2. Capture artifacts:
- stderr/stdout logs
- robot-mode event stream
- sync manifest/temp files

3. Validate DB accessibility:
- open DB with `fsqlite`
- run simple query (`SELECT 1`)

4. Determine scope:
- single run corruption
- table-level integrity issue
- sync artifact mismatch

## Scenario A: Failed Persist During Run

Symptoms:
- transcription succeeds but run missing from DB.

Procedure:
1. Locate final result envelope from robot-mode output.
2. Re-run persist-only command with saved result payload.
3. Verify rows in `runs`, `segments`, `events`, and any expected derived
   native-diarization index tables.
4. Record remediation event linked to original `run_id`.

## Scenario B: Export Failed Mid-Write

Symptoms:
- an unselected `snapshot-<id>/` directory contains partial channels or gzip
  temporary files after a full or incremental export.

Procedure:
1. Ensure sync lock is released or confirmed stale.
2. Preserve the archive root and the directory selected by its `manifest.json`
   field `channels_dir`. Staging or gzip failures leave any earlier published
   manifest intact. A full export can retry into the same output directory.
   For an incremental retry, keep the cursor and retry in place while it still
   matches the archive's starting position. Use a fresh directory for the next
   delta after the cursor advances.
3. If publication reports a directory-sync failure, the complete snapshot is
   visible but its crash durability is uncertain. Preserve the selected
   directory and verify the archive once storage is healthy:
   `sync verify-jsonl --input <snapshot_dir>` restores it into a private
   scratch copy and exits 1 with the reason if that fails.
4. Restore a full backup into a fresh database with
   `sync import-jsonl --input <snapshot_dir> --db <fresh_db> --conflict-policy reject`.
   Import verifies channel checksums and row contracts. A retained snapshot
   with its own manifest also accepts `--input <snapshot_dir>/snapshot-<id>`.
5. For incremental recovery, restore the matching baseline and apply later
   deltas in cursor order to the same database. A first incremental export
   with no prior cursor carries a baseline. A later delta carries only changes.
   For an authoritative backup that should replace changed aggregates and apply
   listed deletions, use `--conflict-policy overwrite-strict`. Verify each
   replay with `sync validate-jsonl --input <delta_dir> --db <restored_db>`.

## Scenario C: Import Conflict

Symptoms:
- duplicate key mismatch, import aborted.

Procedure:
1. Inspect `sync_conflicts.jsonl`.
2. Classify conflicts:
- benign duplicates
- divergent payloads
3. Choose explicit policy:
- default reject
- overwrite only with operator intent
- overwrite-strict when in-place child-row replacement is explicitly intended
4. Re-run import with selected conflict policy.
5. If error indicates child-row `UPDATE`/`DELETE` is unsupported:
- retry with `--conflict-policy overwrite-strict` if strict in-place replacement is desired and DB health is trusted,
- stop in-place overwrite attempts,
- create a fresh target DB,
- import snapshot into that empty DB,
- swap active DB pointer only after validation.

## Scenario D: Corrupted or Inaccessible DB

Symptoms:
- `fsqlite::Connection::open` or core query errors.

Procedure:
1. Create timestamped backup copy of DB file.
2. Restore a full JSONL backup into a fresh DB, or reconstruct its incremental
   chain using Scenario B.
3. Compare row counts + checksums against manifest.
4. Switch active DB pointer only after validation.

## Scenario F: Legacy Schema Migration Blocked

Symptoms:
- open/migration fails with a safe-legacy-migration error.

Procedure:
1. Preserve original DB as immutable evidence copy.
2. Attempt reopen once to allow rollback-safe snapshot/rebuild/swap migration to finish.
3. If failure persists, locate a full backup or a baseline and its ordered deltas.
4. Create a fresh DB path.
5. Import snapshot with reject policy:
- `cargo run -- sync import-jsonl --input <baseline_dir> --db <fresh_db> --conflict-policy reject`
  and apply any subsequent deltas as described in Scenario B.
6. Validate row counts/checksums and basic run queries.
7. Verify that native-diarization index rows were rebuilt for runs whose
   `result_json` contains a typed diarization report.
8. Switch active DB pointer only after successful validation.

## Scenario G: Diarization Index Missing or Inconsistent

Symptoms:
- canonical `runs.result_json` contains a native diarization report, but one or
  more derived diarization tables are empty or inconsistent.

Procedure:
1. Preserve the DB and latest JSONL snapshot as immutable evidence copies.
2. Confirm that `runs.request_json` and `runs.result_json` decode successfully;
   do not attempt to reconstruct speaker assignments from transcript text.
3. Export a fresh checksum-verified JSONL snapshot.
4. Import that snapshot into a fresh DB with reject policy. The import rebuilds
   all derived diarization indexes from canonical run JSON.
5. Compare run IDs and normalized row counts, then inspect representative turn
   boundaries and opaque speaker references.
6. Confirm that no raw audio, spectral features, embeddings, or reusable
   speaker vectors exist in the rebuilt schema.
7. Switch the active DB pointer only after all checks pass.

## Scenario E: Backend Process Crash/Hang

Symptoms:
- external backend command timeout or non-zero exit.

Procedure:
1. Capture command, args, exit status, stderr.
2. Emit error event with backend id and stage.
3. Fallback to next backend if policy allows.
4. If all fail, persist failed run shell with diagnostics.

## Post-Recovery Validation

Run:
- `cargo check --all-targets`
- `cargo test`
- targeted CLI smoke for persist/sync paths

Then verify:
- no orphan lock files
- run/event counts consistent
- robot mode outputs valid NDJSON
