#!/usr/bin/env bash
# Build the environment from a fresh clone: fetch the pinned official code, install
# Python 3.14 and the exact package versions in uv.lock (dev group included), then
# check that torch imports and an official module runs.
# Safe to re-run. Needs git and uv on PATH and network access.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

if ! command -v uv >/dev/null; then
  echo "error: uv is not installed, see https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

scripts/fetch_upstream.sh

# --locked fails instead of re-resolving when uv.lock does not match pyproject.toml.
uv sync --locked --group dev --python 3.14

uv run python -c "
import sys

import torch

print(f'python {sys.version.split()[0]}')
print(f'torch {torch.__version__}, built for CUDA {torch.version.cuda}, CUDA available: {torch.cuda.is_available()}')
"
scripts/run.sh src.distillation.optimize_image --help >/dev/null
echo "official module OK: src.distillation.optimize_image imports and parses --help"
echo "environment OK: $ROOT/.venv"
