#!/usr/bin/env bash
set -euo pipefail

# FrankenOS UCR-18 reproducible end-to-end verification script for franken_whisper.
# Exercises focused unit tests, the public-interface consumer report (including
# real pinned ggml-tiny.en.bin parity when FW_MODEL_STORE_TINY_EN is set), and
# its intentional --failing-control negative control.

echo "=== 1. Focused model_store + bounded HostReader + resident memory unit tests ==="
cargo test --locked --lib native_engine::ggml::tests::bounded_host
cargo test --locked --lib native_engine::model_store::tests
cargo test --locked --lib resident_memory

echo "=== 2. Public-interface UCR-18 consumer report (expected PASS) ==="
cargo run --locked --example ucr18_model_store_consumer

echo "=== 3. Intentional failing control (expected exit 1 + FIRST_DIVERGENCE) ==="
set +e
neg_out="$(cargo run --locked --example ucr18_model_store_consumer -- --failing-control 2>&1)"
neg_rc=$?
set -e
printf '%s\n' "$neg_out"
if [ "$neg_rc" -eq 0 ]; then
  echo "ERROR: --failing-control unexpectedly exited 0" >&2
  exit 1
fi
if ! printf '%s\n' "$neg_out" | grep -q 'FIRST_DIVERGENCE'; then
  echo "ERROR: --failing-control did not emit FIRST_DIVERGENCE" >&2
  exit 1
fi

if [ -n "${FW_MODEL_STORE_TINY_EN:-}" ]; then
  echo "=== 4. Real pinned ggml-tiny.en.bin JFK parity gate ==="
  cargo test --locked --lib real_tiny_en_admission -- --ignored --test-threads=1
fi

echo "FW_UCR18_E2E_ALL_PASS"
