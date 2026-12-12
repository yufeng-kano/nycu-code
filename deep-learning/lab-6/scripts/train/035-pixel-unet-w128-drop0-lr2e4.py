"""035-pixel-unet-w128-drop0-lr2e4: 028 (base width 128) without dropout and with learning rate 2e-4.

Two changes at once, each tested alone on the width-64 model first: dropout 0.0 instead of 0.1 took 027 from 18.42
to 15.77 (033), learning rate 2e-4 instead of 1e-4 was 1.9 ahead of 027 at 38,400 updates (034). A width-128 run takes
7.5 hours, so they are combined here. Batch 128, 51,200 updates, evaluated with DDIM 100 steps at eta 1, as 028
(gFID 15.01).

Usage: python scripts/train/035-pixel-unet-w128-drop0-lr2e4.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(backbone="unet", unet_base=128, batch_size=128, eta=1.0, dropout=0.0, lr=2e-4),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
