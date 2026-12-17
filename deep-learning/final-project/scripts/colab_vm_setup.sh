#!/usr/bin/env bash
# Runs on a Colab VM inside the unpacked project (started detached by
# scripts/colab_job.sh). Installs the pinned uv, builds the exact environment with
# scripts/setup_env.sh (uv-managed Python 3.14 and the torch pinned in uv.lock, never
# the VM's own Python or torch), checks that CUDA works, downloads ImageNette, then
# places the DINOv3 weights from the uploaded tarball into the Hugging Face cache and
# loads them offline through the official extractor.
# The weights tarball is uploaded while this script runs; the driver creates
# WEIGHTS_TAR.ok once its md5 matches, and this script waits for that file.
# Usage: scripts/colab_vm_setup.sh UV_VERSION WEIGHTS_TAR [cuda|cpu]
# Pass `cpu` only for a dry run of this script on a CPU runtime.
set -euo pipefail

UV_VERSION=$1
WEIGHTS_TAR=$2
DEVICE=${3:-cuda}
MODEL=facebook/dinov3-vitb16-pretrain-lvd1689m
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

export PATH=$HOME/.local/bin:$PATH
export UV_PYTHON_PREFERENCE=only-managed
# The Colab image points uv at its system Python; this project uses its own.
unset UV_SYSTEM_PYTHON UV_CONSTRAINT UV_BUILD_CONSTRAINT UV_BREAK_SYSTEM_PACKAGES UV_INSTALL_DIR

if [ "$(uv --version 2>/dev/null | cut -d' ' -f2)" != "$UV_VERSION" ]; then
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" |
    env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
fi
echo "uv: $(command -v uv), $(uv --version)"
if [ "$(uv --version | cut -d' ' -f2)" != "$UV_VERSION" ]; then
  echo "error: uv $UV_VERSION is not first on PATH" >&2
  exit 1
fi

scripts/setup_env.sh

uv run python -c "
import sys

import torch

assert sys.version_info[:2] == (3, 14), sys.version
assert torch.__version__.startswith('2.10.0'), torch.__version__
print(f'python {sys.version.split()[0]} at {sys.executable}, torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')
if '$DEVICE' == 'cuda':
    assert torch.cuda.is_available(), 'CUDA is not available to the project torch'
    print(f'GPU OK: {torch.cuda.get_device_name(0)}')
"
echo "$(date '+%F %T') environment built"

scripts/download_imagenette.sh
echo "imagenette train classes: $(find data/imagenette2/train -mindepth 1 -maxdepth 1 -type d | wc -l)," \
  "images: $(find data/imagenette2/train -type f | wc -l)"
echo "$(date '+%F %T') imagenette ready"

for ((WAITED = 0; WAITED < 1800; WAITED += 5)); do
  if [ -e "$WEIGHTS_TAR.ok" ]; then
    break
  fi
  sleep 5
done
if [ ! -e "$WEIGHTS_TAR.ok" ]; then
  echo "error: $WEIGHTS_TAR.ok did not appear within 1800 s" >&2
  exit 1
fi
HUB=$HOME/.cache/huggingface/hub
mkdir -p "$HUB"
tar -xf "$WEIGHTS_TAR" -C "$HUB"
rm -f "$WEIGHTS_TAR" "$WEIGHTS_TAR.ok"
# Hugging Face names large-file blobs by their sha256, so each blob checks itself.
for BLOB in "$HUB/models--${MODEL/\//--}"/blobs/*; do
  NAME=${BLOB##*/}
  if [ "${#NAME}" -eq 64 ] && [ "$(sha256sum "$BLOB" | cut -d' ' -f1)" != "$NAME" ]; then
    echo "error: sha256 mismatch for $BLOB" >&2
    exit 1
  fi
done
# The same loading path as the distillation: the official get_extractor, offline.
HF_HUB_OFFLINE=1 PYTHONPATH="$ROOT/src/drifting-distillation:$ROOT/src" uv run python -c "
import torch

from src.extractors import get_extractor

extractor = get_extractor('dinov3', mode='cls_grid').eval()
with torch.no_grad():
    features = extractor(torch.rand(1, 3, 224, 224))['cls_grid']
print(f'weights OK offline: $MODEL via get_extractor, cls_grid features {tuple(features.shape)}')
"
echo "setup OK"
