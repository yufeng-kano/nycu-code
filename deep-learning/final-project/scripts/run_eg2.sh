#!/usr/bin/env bash
# Same as scripts/run.sh, but inside the EmbeddingGemma 2 environment envs/eg2
# (its own pyproject.toml, uv.lock and .venv; transformers >= 5.18).
# Both the official code (import name `src`) and our package (`dermadrift`) are importable,
# the working directory is the project root, and .env is loaded when it exists.
# Usage: scripts/run_eg2.sh <module> [args...]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
ENV_FILE=()
if [ -f "$ROOT/.env" ]; then
  ENV_FILE=(--env-file "$ROOT/.env")
fi
PYTHONPATH="$ROOT/src/drifting-distillation:$ROOT/src" exec uv run --project "$ROOT/envs/eg2" "${ENV_FILE[@]}" python -u -m "$@"
