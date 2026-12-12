"""041-pixel-unet-w128-lr2e4-long: 038 continued from its last checkpoint to 102,400 updates (twice the length).

038 (base width 128, batch 128, dropout 0.1, learning rate 2e-4) scores 13.82 with 100 sampling steps and 11.42
with 250. Its checkpoint is copied on the first start, so the first 51,200 updates are those of 038. Evaluated
during training with DDIM 100 steps at eta 1; the comparison that counts is the 250-step one afterwards.

Usage: python scripts/train/041-pixel-unet-w128-lr2e4-long.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.data import LAB  # noqa: E402
from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    run_name: str = Path(__file__).stem
    target: Path = LAB / "checkpoints" / f"{run_name}.pt"
    if not target.exists():
        shutil.copyfile(src=LAB / "checkpoints" / "038-pixel-unet-w128-lr2e4.pt", dst=target)
    train_pixel(
        config=PixelConfig(
            backbone="unet",
            unet_base=128,
            batch_size=128,
            eta=1.0,
            lr=2e-4,
            updates=102400,
            eval_every=25600,
        ),
        run_name=run_name,
    )
