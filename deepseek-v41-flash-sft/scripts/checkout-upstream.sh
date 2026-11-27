#!/bin/sh
# Retrieve Git history and code from the exact HF revision, with no weight payloads.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
dir=${1:-"$root/work/DeepSeek-V4.1-Flash"}
url=https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
rev=314113f8a7dadb388215396ba5fbee2c610a04d6
export GIT_LFS_SKIP_SMUDGE=1
mkdir -p "$dir"
if [ ! -d "$dir/.git" ]; then
    if [ -n "$(ls -A "$dir")" ]; then
        echo "Destination already contains files: $dir" >&2
        exit 1
    fi
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
fi
[ "$(git -C "$dir" remote get-url origin)" = "$url" ] || { echo "Destination has a different origin" >&2; exit 1; }
if [ -n "$(git -C "$dir" status --porcelain --untracked-files=normal)" ]; then
    echo "Destination has local changes: $dir" >&2
    exit 1
fi
git -C "$dir" fetch --depth 1 --filter=blob:none origin "$rev"
git -C "$dir" sparse-checkout init --no-cone
git -C "$dir" sparse-checkout set --no-cone '/inference/' '/encoding/' '/evaluation/' '/LICENSE' '/README.md' '/config.json' '/chat_template.jinja'
git -C "$dir" checkout --detach "$rev"
test "$(git -C "$dir" rev-parse HEAD)" = "$rev"
echo "Verified $rev in $dir"
