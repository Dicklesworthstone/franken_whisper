#!/bin/bash
set -euo pipefail
out_prefix=""
model=""
input_file=""
window_flag_seen=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -of)
      out_prefix="$2"
      shift 2
      ;;
    -m)
      model="$2"
      shift 2
      ;;
    -f)
      input_file="$2"
      shift 2
      ;;
    -ot|-d)
      window_flag_seen=1
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done
if [[ -z "${out_prefix}" ]]; then
  echo "missing -of output prefix" >&2
  exit 2
fi
if [[ -n "${FW_TEST_STUB_LOG:-}" ]]; then
  printf '%s\t%s\n' "${model}" "${out_prefix}" >> "${FW_TEST_STUB_LOG}"
fi
if [[ -n "${FW_TEST_STUB_AUDIO_DIR:-}" ]]; then
  if [[ "${window_flag_seen}" != 0 || -z "${input_file}" ]]; then
    echo "speculative lane received an unsliced input or repeated window flags" >&2
    exit 2
  fi
  cp "${input_file}" "${FW_TEST_STUB_AUDIO_DIR}/${model##*/}-${input_file##*/}"
fi
language_json='"en"'
if [[ -n "${FW_TEST_STUB_LANGUAGE_JSON:-}" ]]; then
  language_json="${FW_TEST_STUB_LANGUAGE_JSON}"
fi
if [[ -n "${FW_TEST_STUB_QUALITY_MODEL:-}" && "${model}" == "${FW_TEST_STUB_QUALITY_MODEL}" ]]; then
  language_json="${FW_TEST_STUB_QUALITY_LANGUAGE_JSON:-null}"
fi
transcript="stub transcript"
if [[ -n "${FW_TEST_STUB_QUALITY_SENTINEL:-}" ]]; then
  if [[ "${model}" == "${FW_TEST_STUB_QUALITY_MODEL}" ]]; then
    if [[ -e "${FW_TEST_STUB_QUALITY_SENTINEL}" ]]; then
      echo "injected quality lane failure" >&2
      exit 17
    fi
    : > "${FW_TEST_STUB_QUALITY_SENTINEL}"
    transcript="reviewed words"
  else
    transcript="fast preview"
  fi
fi
printf '{"text":"%s","language":%s,"segments":[{"start":0.0,"end":0.5,"text":"%s","speaker":"SPEAKER_00","confidence":0.9}]}\n' "${transcript}" "${language_json}" "${transcript}" > "${out_prefix}.json"
