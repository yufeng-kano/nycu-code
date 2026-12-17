#!/usr/bin/env bash
# Download the authors' distilled ImageNette set (DINOv3, noise init, IPC 10) with the
# official downloader into data/distilled/<tag>/, one folder per class.
# Skips the download when the folder already holds 10 classes x 10 images.
set -euo pipefail

TAG=imagenette_dinov3_noise_ipc10
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=data/distilled/$TAG
cd "$ROOT"

if [ -d "$OUT" ] && [ "$(find "$OUT" -type f -name '*.png' | wc -l)" -eq 100 ]; then
  echo "$OUT already has 100 images, skipping download"
else
  scripts/run.sh src.tools.download_distilled "$TAG" --out "$OUT"
fi

for CLASS_DIR in "$OUT"/*/; do
  echo "$CLASS_DIR $(find "$CLASS_DIR" -type f | wc -l) files"
done
