#!/usr/bin/env bash
# Finish the ASR fixture, then move only the integration test's private
# normalized WAV. The following diarization stage must fail after ASR.
set -euo pipefail
mock="$(dirname "$0")/../../mocks/mock_whisper_cpp.sh"
"$mock" "$@"
if [[ ${1:-} == -f ]]; then
    case "$2" in
        "${FRANKEN_WHISPER_STATE_DIR:?}"/tmp/fw-run-*/normalized_16k_mono.wav)
            mv -- "$2" "$2.after-asr"
            ;;
        *) echo "expected a private normalized WAV" >&2; exit 1 ;;
    esac
fi
