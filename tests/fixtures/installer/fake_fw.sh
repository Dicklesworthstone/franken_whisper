#!/usr/bin/env bash
# Fake fw for tests/installer_contract.rs. Tests link this tracked executable
# into a bin directory and write only outcome DATA beside it (bd-wijg):
#   fake_fw_outcome = "<pull exit status> <doctor ready: true|false>"
#   <command>.version = "<version exit status> <reported version>" (optional)
#   fake_fw_doctor_home / fake_fw_doctor_model_dir = required cache context
root="${0%/*}"
read -r pull_status doctor_ready < "$root/fake_fw_outcome"
printf '%s\n' "$*" >> "$FW_INSTALLER_CALL_LOG"
printf '%s\n' "$HOME" >> "$FW_INSTALLER_HOME_LOG"
if [[ "$1" == "--version" ]]; then
    version_status=0
    reported_version=0.12.1
    if [[ -f "$root/${0##*/}.version" ]]; then
        read -r version_status reported_version < "$root/${0##*/}.version"
    fi
    printf 'franken_whisper %s\n' "$reported_version"
    exit "$version_status"
fi
case "$1 ${2:-}" in
    "pull all")
        exit "$pull_status"
        ;;
    "doctor --json")
        if [[ -f "$root/fake_fw_doctor_home" ]]; then
            IFS= read -r required_home < "$root/fake_fw_doctor_home"
            [[ "$HOME" == "$required_home" ]] || doctor_ready=false
        fi
        if [[ -f "$root/fake_fw_doctor_model_dir" ]]; then
            IFS= read -r required_model_dir < "$root/fake_fw_doctor_model_dir"
            [[ "${FRANKEN_WHISPER_MODEL_DIR:-}" == "$required_model_dir" ]] || doctor_ready=false
        fi
        printf '{"schema_version":"franken-whisper-doctor-v1","ready":%s}\n' "$doctor_ready"
        exit 0
        ;;
    "capabilities --json")
        printf '%s\n' '{"schema_version":"franken-whisper-capabilities-v1"}'
        exit 0
        ;;
    "robot schema")
        printf '%s\n' '{"schema_version":"installer-test"}'
        exit 0
        ;;
esac
exit 64
