#!/usr/bin/env bash
# Build both environments on the GB10 host (run there, from ~/final-project, after
# scripts/gb10_sync.sh): fetch the pinned official code, install Python 3.14.11 (the version
# of the local .venv) and the exact packages of the synced uv.lock files (from envs/gb10/),
# run a real CUDA conv and matmul in both environments, then download the MoCo-v3 and
# EmbeddingGemma 2 weights (no token; the gated DINOv3 download fails, which is expected).
# torch 2.10.0+cu130 warns that the GB10 (capability 12.1) is above its maximum (12.0): its
# sm_120 kernels run on 12.1, and the conv and matmul results are compared with the CPU here.
# Safe to re-run. Usually started detached: scripts/gb10_run.sh setup scripts/gb10_setup.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export PATH=$HOME/.local/bin:$PATH
# The host's ~/.cache/huggingface/hub is owned by root; gb10_run.sh sets the same HF_HOME.
export HF_HOME=${HF_HOME:-$ROOT/data/hf-home}
PYTHON=3.14.11

scripts/fetch_upstream.sh
# The host's uv (0.13.9) has no 3.14.11 download; a newer uv run from the uv cache installs it
# into the same managed-Python folder, where the host's uv finds it. --no-bin: no python3.14
# link in ~/.local/bin, which belongs to other work.
if ! uv python find "$PYTHON" >/dev/null 2>&1; then
  uvx uv@0.13.17 python install --no-bin "$PYTHON"
fi
uv sync --locked --group dev --python "$PYTHON"
uv sync --locked --project envs/eg2 --python "$PYTHON"

GPU_CHECK="
import sys

import torch

print(f'python {sys.version.split()[0]}, torch {torch.__version__}, CUDA {torch.version.cuda}')
print(f'device {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}, arch list {torch.cuda.get_arch_list()}')
x = torch.randn(8, 3, 224, 224, device='cuda')
conv = torch.nn.Conv2d(3, 64, 7, stride=2).cuda()
a = torch.randn(1024, 1024, device='cuda')
cpu = torch.nn.functional.conv2d(x.cpu(), conv.weight.cpu(), conv.bias.cpu(), stride=2)
print(f'conv max |cuda - cpu| {(conv(x).cpu() - cpu).abs().max().item():.2e}')
print(f'matmul max |cuda - cpu| {((a @ a).cpu() - a.cpu() @ a.cpu()).abs().max().item():.2e}')
"
uv run python -c "$GPU_CHECK"
uv run --project envs/eg2 python -c "$GPU_CHECK"
echo "GPU check OK in both environments"

scripts/download_weights.sh || echo "download_weights.sh failed (expected for gated DINOv3); see the lines above for MoCo-v3"
scripts/download_eg2_weights.sh
echo "setup done"
