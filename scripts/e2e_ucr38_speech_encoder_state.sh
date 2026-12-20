#!/usr/bin/env bash
set -euo pipefail

# FrankenOS UCR-38 reproducible end-to-end verification script for franken_whisper.
# Exercises:
# 1. Focused UCR-38 immutable speech encoder-state acceptance tests.
# 2. Public-interface consumer report (including real pinned ggml-tiny.en.bin +
#    JFK speech parity when FW_MODEL_STORE_TINY_EN is set).
# 3. Intentional --failing-control negative control (expected exit 1 + FIRST_DIVERGENCE).
# 4. Real pinned ggml-tiny.en.bin UCR-38 parity test when FW_MODEL_STORE_TINY_EN is set.

echo "=== 1. Focused UCR-38 immutable speech encoder-state acceptance suite ==="
cargo test --locked --test ucr38_speech_encoder_state

echo "=== 2. Public-interface UCR-38 consumer report (expected PASS) ==="
cargo run --locked --example ucr38_speech_encoder_consumer

echo "=== 3. Intentional failing control (expected exit 1 + FIRST_DIVERGENCE) ==="
set +e
neg_out="$(cargo run --locked --example ucr38_speech_encoder_consumer -- --failing-control 2>&1)"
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
  echo "=== 4. Real pinned ggml-tiny.en.bin JFK UCR-38 parity gate ==="
  cargo test --locked --test ucr38_speech_encoder_state real_tiny_en_jfk_isolated_vs_batched_page_boundary_and_private_decoder_parity -- --ignored --test-threads=1
fi

echo "FW_UCR38_E2E_ALL_PASS"
