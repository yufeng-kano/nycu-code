#!/usr/bin/env bash
# Runs on a Colab VM inside the unpacked project (started detached by
# scripts/colab_job.sh). Installs the pinned uv, builds the exact environment with
# scripts/setup_env.sh (uv-managed Python 3.14 and the torch pinned in uv.lock, never
# the VM's own Python or torch) and checks that CUDA works. Then prepares what the job
# needs, a comma list of:
#   imagenette  download ImageNette with scripts/download_imagenette.sh
#   dermamnist  unpack XFER/dermamnist.tar (data/dermamnist/train and classes.json) and
#               check the PNG count of every class against counts.train in classes.json
#   dinov3      place the DINOv3 weights from XFER/dinov3.tar into the Hugging Face cache
#   siglip2     download SigLIP 2 from Hugging Face (not gated, no token)
#   mocov3      download MoCo-v3 ViT-B from Hugging Face (not gated, no token)
#   eg2         build the EmbeddingGemma 2 environment (envs/eg2) and download its weights
#   upload      unpack XFER/upload.tar (extra files under data/) into the project
# Every weight is then loaded offline through the official get_extractor, the same path
# as the distillation (jobs run with HF_HUB_OFFLINE=1).
# The tarballs are uploaded while this script runs; the driver creates NAME.tar.ok once
# the md5 matches, and this script waits for that file.
# Usage: scripts/colab_vm_setup.sh UV_VERSION cuda|cpu XFER NEEDS
# Pass `cpu` only for a dry run of this script on a CPU runtime.
set -euo pipefail

UV_VERSION=$1
DEVICE=$2
XFER=$3
NEEDS=$4
ROOT=$(cd "$(dirname "$0")/.." && pwd)
HUB=$HOME/.cache/huggingface/hub
cd "$ROOT"

export PATH=$HOME/.local/bin:$PATH
export UV_PYTHON_PREFERENCE=only-managed
# The Colab image points uv at its system Python; this project uses its own.
unset UV_SYSTEM_PYTHON UV_CONSTRAINT UV_BUILD_CONSTRAINT UV_BREAK_SYSTEM_PACKAGES UV_INSTALL_DIR

needs() {
  [[ ",$NEEDS," == *",$1,"* ]]
}

# wait_upload NAME DEST: wait for XFER/NAME.tar.ok (the driver's md5 check), unpack the
# tarball into DEST, delete it.
wait_upload() {
  local tarball=$XFER/$1.tar dest=$2 waited
  for ((waited = 0; waited < 1800; waited += 5)); do
    if [ -e "$tarball.ok" ]; then
      break
    fi
    sleep 5
  done
  if [ ! -e "$tarball.ok" ]; then
    echo "error: $tarball.ok did not appear within 1800 s" >&2
    exit 1
  fi
  mkdir -p "$dest"
  tar -xf "$tarball" -C "$dest"
  echo "unpacked $1.tar into $dest: $(tar -tf "$tarball" | grep -vc '/$') files"
  if [ "$1" = upload ]; then
    tar -tf "$tarball" | sed 's/^/  upload: /'
  fi
  rm -f "$tarball" "$tarball.ok"
}

# check_offline BACKBONE: load the weights offline through the official get_extractor.
check_offline() {
  HF_HUB_OFFLINE=1 PYTHONPATH="$ROOT/src/drifting-distillation:$ROOT/src" uv run python -c "
import torch

from src.extractors import BACKBONE_DEFAULTS, get_extractor

extractor = get_extractor('$1', mode='cls_grid').eval()
with torch.no_grad():
    features = extractor(torch.rand(1, 3, 224, 224))['cls_grid']
print(f'weights OK offline: $1 ({BACKBONE_DEFAULTS[\"$1\"]}) via get_extractor, cls_grid features {tuple(features.shape)}')
"
}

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

if needs imagenette; then
  scripts/download_imagenette.sh
  echo "imagenette train classes: $(find data/imagenette2/train -mindepth 1 -maxdepth 1 -type d | wc -l)," \
    "images: $(find data/imagenette2/train -type f | wc -l)"
  echo "$(date '+%F %T') imagenette ready"
fi

if needs dermamnist; then
  wait_upload dermamnist "$ROOT"
  uv run python -c "
import json
from pathlib import Path

train = Path('data/dermamnist/train')
classes = json.loads(Path('data/dermamnist/classes.json').read_text())['classes']
expected = {c['folder']: c['counts']['train'] for c in classes}
actual = {d.name: len(list(d.glob('*.png'))) for d in train.iterdir()}
assert actual == expected, f'PNG counts {actual} != counts.train {expected}'
print('dermamnist train counts OK (folder: PNGs, equal to counts.train):', actual)
"
  echo "$(date '+%F %T') dermamnist ready"
fi

if needs upload; then
  wait_upload upload "$ROOT"
fi

if needs dinov3; then
  wait_upload dinov3 "$HUB"
  MODEL=facebook/dinov3-vitb16-pretrain-lvd1689m
  # Hugging Face names large-file blobs by their sha256, so each blob checks itself.
  for BLOB in "$HUB/models--${MODEL/\//--}"/blobs/*; do
    NAME=${BLOB##*/}
    if [ "${#NAME}" -eq 64 ] && [ "$(sha256sum "$BLOB" | cut -d' ' -f1)" != "$NAME" ]; then
      echo "error: sha256 mismatch for $BLOB" >&2
      exit 1
    fi
  done
  check_offline dinov3
fi

if needs siglip2; then
  # Online once: get_extractor downloads exactly the files the distillation loads.
  PYTHONPATH="$ROOT/src/drifting-distillation:$ROOT/src" uv run python -c "
from src.extractors import get_extractor

get_extractor('siglip2', mode='cls_grid')
"
  echo "siglip2 snapshot: $(ls "$HUB/models--google--siglip2-base-patch16-224/snapshots")"
  check_offline siglip2
fi

if needs mocov3; then
  PYTHONPATH="$ROOT/src/drifting-distillation:$ROOT/src" uv run python -c "
from src.extractors import get_extractor

get_extractor('mocov3', mode='cls_grid')
"
  echo "mocov3 snapshot: $(ls "$HUB/models--nyu-visionx--moco-v3-vit-b/snapshots")"
  check_offline mocov3
fi
if needs eg2; then
  uv sync --project "$ROOT/envs/eg2" --locked
  scripts/download_eg2_weights.sh
  PYTHONPATH="$ROOT/src/drifting-distillation:$ROOT/src" uv run --project "$ROOT/envs/eg2" python -c "
import torch
import transformers

from dermadrift.embeddinggemma2 import EmbeddingGemma2Image

encoder = EmbeddingGemma2Image(soft_tokens=140).to('$DEVICE')
with torch.no_grad():
    embedding = encoder(torch.rand(2, 3, 224, 224, device='$DEVICE'))
print(f'eg2 OK: transformers {transformers.__version__}, torch {torch.__version__}, embedding {tuple(embedding.shape)}')
"
fi
echo "setup OK"
