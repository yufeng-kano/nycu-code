"""054-pixel-unet-w192-lr2e4-cosine: 045 (base width 192) with the cosine noise schedule of 053.

The two changes that each beat 038 on their own, put together: width 192 (045: 10.83 with 250 DDIM steps against
11.42) and the cosine schedule (053: 14.40 at 25,600 updates with 100 steps, where 038 had 16.42 and 045 15.48).
Against 045 one variable changes (the schedule), against 053 one variable changes (the width).
22 GB of GPU memory at batch 128, so it runs on a Colab A100.

Usage: python scripts/train/054-pixel-unet-w192-lr2e4-cosine.py [--smoke]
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
            unet_base=192,
            batch_size=128,
            eta=1.0,
            lr=2e-4,
            schedule="cosine",
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
