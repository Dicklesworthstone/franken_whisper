#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Focused Audit #24 caller-owned weight access & scheduling suite ==="
cargo test --locked --test audit24_weight_access_and_scheduling

echo "=== 2. Standalone Audit #24 offline report (synthetic + explicit unrun cells) ==="
env -u FW_MODEL_STORE_TINY_EN cargo run --locked --example audit24_weight_access_benchmark

echo "=== 3. Intentional failing control (expected exit 1 + FIRST_DIVERGENCE) ==="
set +e
OUT="$(env -u FW_MODEL_STORE_TINY_EN cargo run --locked --example audit24_weight_access_benchmark -- --failing-control 2>&1)"
RC=$?
set -e
printf '%s\n' "$OUT"
if [ "$RC" -ne 1 ]; then
  echo "ERROR: expected exit code 1 from --failing-control, got $RC" >&2
  exit 1
fi
printf '%s\n' "$OUT" | grep -q "FIRST_DIVERGENCE"

if [ -n "${FW_MODEL_STORE_TINY_EN:-}" ]; then
  echo "=== 4. Live pinned ggml-tiny.en.bin 1..=8 workers + short-read + mapping + int8 parity (release) ==="
  cargo test --locked --release --test audit24_weight_access_and_scheduling \
    real_tiny_en_jfk_workers_1_to_8_short_reads_mapping_default_and_int8 -- --ignored --nocapture
  echo "=== 5. Release cold/warm separate Default vs Int8Encoder benchmark ==="
  cargo run --locked --release --example audit24_weight_access_benchmark
fi

echo "FW_AUDIT24_E2E_ALL_PASS"
