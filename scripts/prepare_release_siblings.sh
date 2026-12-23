#!/usr/bin/env bash
# Provision or verify the exact sibling commits required by Cargo path
# dependencies. Existing sibling directories are never reset, cleaned, or
# overwritten: a mismatch fails closed with an actionable error.
set -euo pipefail

# Sibling pins matching Cargo.toml / Cargo.lock:
# - frankensqlite v0.6.0 (release tag)
# - frankentorch 6de15198 (Metal encoder on MPS, built from f16; x86 matrix kernel; fast exp on MinGW; vector softmax)
# - frankentui v0.11.1 (release tag)
# - frankentts v0.1.13 (release tag)
# - frankenjax 1816ae56 (publication_revision: frankenjax-core/frankenjax-lax 0.1.0)
FRANKENSQLITE_REVISION="61085eb83ba37a196638b89e5598b793271b8889"
FRANKENTORCH_REVISION="6de15198efd7fc2ca433e003eab23c48f8106be1"
FRANKENTUI_REVISION="2714404717f5b1f58fb65443cd3b47e60a557de9"
FRANKENTTS_REVISION="ae3f55e62c1bff955d642fd6f7179524ca45bae7"
FRANKENJAX_REVISION="1816ae56b4ff251c8644e9250176a30585650196"

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mode="checkout"
if [ "${1:-}" = "--verify-only" ]; then
    mode="verify"
    shift
fi
if [ "$#" -gt 1 ]; then
    echo "usage: $0 [--verify-only] [parent-directory]" >&2
    exit 2
fi
parent=${1:-$(dirname "$repo_root")}

require_sibling() {
    local name="$1" remote="$2" revision="$3"
    local target="$parent/$name"
    if [ ! -e "$target" ]; then
        if [ "$mode" = "verify" ]; then
            echo "missing required sibling checkout: $target" >&2
            exit 1
        fi
        git clone --filter=blob:none --no-checkout "$remote" "$target"
        git -C "$target" fetch --depth 1 origin "$revision"
        git -C "$target" checkout --detach "$revision"
    fi

    [ -d "$target/.git" ] || {
        echo "required sibling path is not a git checkout: $target" >&2
        exit 1
    }
    local actual
    actual=$(git -C "$target" rev-parse HEAD)
    [ "$actual" = "$revision" ] || {
        echo "$name is at $actual but release builds require $revision" >&2
        echo "Use a separate clean parent directory; this script will not alter an existing checkout." >&2
        exit 1
    }
    if [ -n "$(git -C "$target" status --porcelain=v1)" ]; then
        echo "$name has tracked or untracked changes; release sibling inputs must be clean" >&2
        exit 1
    fi
    printf '%s %s\n' "$name" "$revision"
}

command -v git >/dev/null 2>&1 || {
    echo "git is required to prepare release sibling crates" >&2
    exit 1
}
if [ "$mode" = "checkout" ]; then
    mkdir -p "$parent"
elif [ ! -d "$parent" ]; then
    echo "sibling parent directory does not exist: $parent" >&2
    exit 1
fi

require_sibling \
    "frankensqlite" \
    "https://github.com/Dicklesworthstone/frankensqlite.git" \
    "$FRANKENSQLITE_REVISION"
require_sibling \
    "frankentorch" \
    "https://github.com/Dicklesworthstone/frankentorch.git" \
    "$FRANKENTORCH_REVISION"
require_sibling \
    "frankentui" \
    "https://github.com/Dicklesworthstone/frankentui.git" \
    "$FRANKENTUI_REVISION"
require_sibling \
    "frankentts" \
    "https://github.com/Dicklesworthstone/franken_tts.git" \
    "$FRANKENTTS_REVISION"
require_sibling \
    "frankenjax" \
    "https://github.com/Dicklesworthstone/frankenjax.git" \
    "$FRANKENJAX_REVISION"
