"""053-pixel-unet-w128-lr2e4-cosine: 038 with the cosine noise schedule instead of the linear one.

The linear schedule (beta 1e-4 to 0.02) destroys a 64 x 64 image early: alpha_bar is below 0.05 for the last 340
of the 1,000 steps, so a third of the training steps and of the sampling chain see almost pure noise. The cosine
schedule of Nichol and Dhariwal (2021) spreads the signal-to-noise ratio more evenly. Everything else is 038
(width 128, batch 128, learning rate 2e-4, dropout 0.1, 51,200 updates, noise-prediction MSE). One variable
changed: the schedule, in training and in sampling.

Usage: python scripts/train/053-pixel-unet-w128-lr2e4-cosine.py [--smoke]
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
            schedule="cosine",
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
