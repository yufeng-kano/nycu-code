"""049-pixel-unet-w128-lr2e4-seed1: 038 again with training seed 1 instead of 0.

Measures how much the score of the best U-Net recipe (038: gFID 11.42 with 250 DDIM steps) moves between two
trainings. The sampling seed alone moves it by about 0.1 (11.41 / 11.38 / 11.58 for three seeds). Without this
number a difference of half a point between two recipes cannot be judged, and the final notebook run is itself
a new training of the recipe. One variable changed: the training seed.

The same training also keeps three more EMA copies with decay 0.999, 0.9995 and 0.9997. The template's EMA is
min(0.9999, (1 + step) / (10 + step)), and the second term stays below 0.9999 until step 89,990, so in a run of
51,200 updates the main copy never reaches 0.9999: its decay ends at 0.99982 (a decay above that would give the
same weights). The extra copies do not influence the training, so the main result stays a pure repeat of 038; at
the end each copy is scored with 250 DDIM steps, which gives the EMA comparison without three more trainings.

Usage: python scripts/train/049-pixel-unet-w128-lr2e4-seed1.py [--smoke]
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
            batch_size=128,
            eta=1.0,
            lr=2e-4,
            seed=1,
            extra_ema_decays=(0.999, 0.9995, 0.9997),
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
