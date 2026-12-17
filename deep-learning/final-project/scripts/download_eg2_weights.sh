#!/usr/bin/env bash
# Download EmbeddingGemma 2 (google/embeddinggemma-2, Apache 2.0, not gated) into the
# Hugging Face cache with the hf CLI of the EG2 environment (envs/eg2).
# The checkpoint is one model.safetensors with the text, vision and audio parts;
# the audio part is skipped at load time (audio_config=None), not at download time.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
uv run --project "$ROOT/envs/eg2" hf download google/embeddinggemma-2
