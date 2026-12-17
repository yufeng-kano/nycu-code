#!/usr/bin/env bash
# Run a Python module from the project root with both the official code
# (import name `src`) and our package (`dermadrift`) importable.
# API keys in .env (not committed) are loaded when the file exists.
# Usage: scripts/run.sh <module> [args...]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
ENV_FILE=()
if [ -f "$ROOT/.env" ]; then
  ENV_FILE=(--env-file "$ROOT/.env")
fi
PYTHONPATH="$ROOT/src/drifting-distillation:$ROOT/src" exec uv run "${ENV_FILE[@]}" python -u -m "$@"
