#!/usr/bin/env bash
# Export MuScriptor (small, medium or large) to the ONNX/INT8 layout SmeggingTrack uses, with a
# batch dimension so beam search and guidance decode all rows in one pass. Large is not hosted
# as ONNX at all; small/medium exports replace the downloaded (one-row) files.
#
# Needs: python3 (3.10+), git, about 3× the checkpoint size of free disk (20 GB for large) and
# RAM, and a Hugging Face account that accepted the terms of MuScriptor/muscriptor-<size>
# (each size separately), logged in with `hf auth login` or HF_TOKEN.
#
# Usage: tools/muscriptor-export.sh <small|medium|large> [dest-dir]
#   dest-dir defaults to the dir SmeggingTrack reads ($SMEGGINGTRACK_MUSCRIPTOR_DIR/<size>).
#   MUSCRIPTOR_CKPT=/path/model.safetensors  use this checkpoint instead of the downloaded one
#   WORK=/path                               build dir (default: a temp dir in ~/.cache, removed after)
# The checkpoint is downloaded once to ~/.cache/smeggingtrack/muscriptor-checkpoints/<size> and
# reused by later exports; delete that dir to free the space.
set -euo pipefail

size="${1:-}"
[[ "$size" =~ ^(small|medium|large)$ ]] || { echo "usage: $0 <small|medium|large> [dest-dir]" >&2; exit 2; }
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UPSTREAM=https://github.com/muscriptor/muscriptor
UPSTREAM_REV=2d8f3289cd65b743fb2aee9ce78131214a744ca4

base="${SMEGGINGTRACK_MUSCRIPTOR_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/smeggingtrack/muscriptor}"
dest="${2:-$base/$size}"
# In the home directory: the venv and checkpoint are large, and /tmp or /var/tmp are often small.
cache="${XDG_CACHE_HOME:-$HOME/.cache}/smeggingtrack"
work="${WORK:-}"
if [[ -z "$work" ]]; then
    mkdir -p "$cache"
    work="$(mktemp -d "$cache/export.XXXXXX")"
    trap 'rm -rf "$work"' EXIT
fi
mkdir -p "$work"
echo "Building in $work, installing to $dest"

echo "== Python environment"
python3 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install -q torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install -q onnx==1.24.0 onnxruntime==1.32.0 numpy==2.5.5 einops==0.8.2 mido==1.3.3 \
    packaging==26.4 safetensors==0.8.0 soundfile==0.14.0 huggingface_hub==2.8.0

echo "== Upstream model code"
git init -q "$work/muscriptor"
git -C "$work/muscriptor" fetch -q --depth 1 "$UPSTREAM" "$UPSTREAM_REV"
git -C "$work/muscriptor" checkout -q FETCH_HEAD

ckpt="${MUSCRIPTOR_CKPT:-}"
if [[ -z "$ckpt" ]]; then
    ckpt_dir="$cache/muscriptor-checkpoints/$size"
    ckpt="$ckpt_dir/model.safetensors"
    if [[ -s "$ckpt" ]]; then
        echo "== Reusing checkpoint $ckpt"
    else
        echo "== Downloading MuScriptor/muscriptor-$size (gated) to $ckpt_dir"
        if ! "$work/venv/bin/hf" auth whoami >/dev/null 2>&1; then
            echo "Not logged in to Hugging Face: run 'hf auth login' or set HF_TOKEN" >&2
            exit 1
        fi
        mkdir -p "$ckpt_dir"
        "$work/venv/bin/hf" download "MuScriptor/muscriptor-$size" model.safetensors config.json --local-dir "$ckpt_dir"
    fi
fi

echo "== Exporting"
"$py" -I "$here/muscriptor_export.py" --size "$size" --checkpoint "$ckpt" --reference "$work/muscriptor" --out "$work/out"

mkdir -p "$dest"
# The GPU decoder (lm-gpu-*) is optional: SmeggingTrack uses it when a GPU backend works.
for f in cond.onnx lm-int8.onnx lm-gpu.weights lm-gpu-prefill.onnx lm-gpu-step.onnx; do
    cp "$work/out/$f" "$dest/$f.part" && mv "$dest/$f.part" "$dest/$f"
done
# Tells SmeggingTrack these are local exports (no pinned checksums).
echo "muscriptor-export 2 $size" > "$dest/exported"
echo "Done: $dest"
echo "The weights are CC BY-NC 4.0 (non-commercial) with the MuScriptor conditions of use."
