"""050-pixel-unet-w128-lr2e4-b32: 038 with batch 32 and four times the updates (the same number of images seen).

Follows 047 (batch 64, 102,400 updates), which stayed about half a point ahead of 038 (batch 128, 51,200 updates)
at every evaluation with the same number of images seen. This run takes one more step on the same axis: 800 epochs
again, 204,800 optimizer and EMA updates. One variable changed against 047: batch size at fixed epochs.
Runs on the shared RTX 5070 Ti machine under scripts/tools/guard_shared_gpu.py (checkpoints every 3,200 updates).

Usage: python scripts/train/050-pixel-unet-w128-lr2e4-b32.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(
            backbone="unet",
            unet_base=128,
            batch_size=32,
            eta=1.0,
            lr=2e-4,
            updates=204800,
            eval_every=51200,
            sample_batch=128,
            save_every=3200,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
