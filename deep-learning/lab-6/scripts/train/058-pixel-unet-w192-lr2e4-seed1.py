"""058-pixel-unet-w192-lr2e4-seed1: 045 (base width 192) with training seed 1.

038 and 049 are the width-128 recipe with seeds 0 and 1; they end at 11.42 and 12.24 with 250 DDIM steps, so the
0.59 by which 045 (width 192, seed 0, 10.83) beats 038 is inside the seed-to-seed spread. This run is the second
seed at width 192: together with 045 it shows whether the width is a real gain. One variable changed against 045:
the training seed.

It also keeps two more EMA copies (decay 0.9995 and 0.9997, the two best of 049), on the CPU and updated every
10 steps because the training alone takes 23 of the 24 GB of the RTX 3090 Ti; they do not influence the training.

From update 12,800 on, the batch of 128 goes through the network in two halves whose gradients are added up
(accumulate=2): in one pass the run died twice of out-of-memory on the 24 GB card (after the first evaluation
and again an hour after the restart). Group norm and dropout work per image, so the update is the same in
distribution; only the order of the dropout random numbers differs.

Usage: python scripts/train/058-pixel-unet-w192-lr2e4-seed1.py [--smoke]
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
            accumulate=2,
            eta=1.0,
            lr=2e-4,
            seed=1,
            extra_ema_decays=(0.9995, 0.9997),
            extra_ema_every=10,
            sample_batch=256,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
