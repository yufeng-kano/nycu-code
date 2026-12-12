"""061-pixel-unet-w192-lr2e4-seed2: 045 (base width 192) with training seed 2.

Third training of the width-192 recipe, next to 045 (seed 0, 10.83 with 250 DDIM steps) and 058 (seed 1). The
width-128 recipe ends 0.82 apart between two seeds, so one run per width cannot tell whether the width helps; with
three runs per width the two groups can be compared. One variable changed against 045: the training seed.

It also keeps two more EMA copies (decay 0.9995 and 0.9997), which do not influence the training.
Runs on the GB10 (22 GB at batch 128; the copies stay on the GPU there).

Usage: python scripts/train/061-pixel-unet-w192-lr2e4-seed2.py [--smoke]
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
            seed=2,
            extra_ema_decays=(0.9995, 0.9997),
            sample_batch=256,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
