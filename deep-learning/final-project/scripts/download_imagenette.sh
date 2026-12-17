#!/usr/bin/env bash
# Download ImageNette into data/imagenette2 with the official downloader.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
scripts/run.sh src.tools.download_data imagenette --root data
