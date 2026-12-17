#!/usr/bin/env bash
# Download the DINOv3, SigLIP 2 (image and text), CLIP and MoCo-v3 weights into the
# Hugging Face cache and check that each one loads on the CPU.
# DINOv3 is gated: accept its license on Hugging Face and run `uv run hf auth login` first.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
scripts/run.sh dermadrift.preload_weights "$@"
