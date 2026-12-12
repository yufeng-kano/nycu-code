"""047-pixel-unet-w128-lr2e4-b64: 038 with batch 64 and twice the updates (the same number of images seen).

038 (base width 128, batch 128, learning rate 2e-4, 51,200 updates) reaches gFID 11.42 with 250 DDIM steps, and
training it longer at batch 128 made it worse (041). This run keeps the number of passes over the data (800 epochs)
and doubles the number of optimizer and EMA updates instead. One variable changed: batch size at fixed epochs.
Runs on the shared RTX 5070 Ti machine under scripts/tools/guard_shared_gpu.py, so it is killed whenever another
process uses that GPU and resumed later: checkpoints every 1,600 updates, evaluation batches of 128.

Usage: python scripts/train/047-pixel-unet-w128-lr2e4-b64.py [--smoke]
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
            batch_size=64,
            eta=1.0,
            lr=2e-4,
            updates=102400,
            eval_every=25600,
            sample_batch=128,
            save_every=1600,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
