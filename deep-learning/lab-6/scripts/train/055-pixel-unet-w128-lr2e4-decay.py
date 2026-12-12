"""055-pixel-unet-w128-lr2e4-decay: 038 with the learning rate decayed to zero along half a cosine.

Three runs with a constant rate of 2e-4 got worse late in training: 041 (038 continued, 11.42 -> 12.70 with 250
steps), 053 (13.57 -> 15.06 between 38,400 and 51,200 updates) and the DiT 048 went flat. The reference images of
the FID are the training images themselves, so memorising them cannot explain a worse score; a rate that stays too
high for the end of training can. Everything else is 038 (width 128, batch 128, dropout 0.1, 51,200 updates, linear
noise schedule). One variable changed: the learning-rate schedule.

Usage: python scripts/train/055-pixel-unet-w128-lr2e4-decay.py [--smoke]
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
            lr_schedule="cosine",
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
