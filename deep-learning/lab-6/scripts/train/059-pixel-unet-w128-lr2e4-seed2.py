"""059-pixel-unet-w128-lr2e4-seed2: the 038 recipe with training seed 2, and two more EMA copies.

Third training of the width-128 recipe (038: seed 0, 11.42 with 250 DDIM steps; 049: seed 1, 12.24). It widens
the estimate of the seed-to-seed spread, against which every other comparison has to be read, and it repeats the
EMA comparison of 049 (decay 0.9995: 11.70, 0.9997: 11.80, template: 12.24) on another seed.
One variable changed against 038: the training seed. The extra EMA copies do not influence the training.

Usage: python scripts/train/059-pixel-unet-w128-lr2e4-seed2.py [--smoke]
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
            seed=2,
            extra_ema_decays=(0.9995, 0.9997),
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
