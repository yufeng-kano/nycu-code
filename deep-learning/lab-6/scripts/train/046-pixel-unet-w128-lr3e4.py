"""046-pixel-unet-w128-lr3e4: 038 with learning rate 3e-4 instead of 2e-4.

At base width 128 the step from 1e-4 (028) to 2e-4 (038) improved gFID from 12.17 to 11.42 (250 DDIM steps).
This run takes one more step on the same axis. One variable changed: learning rate.
Run on the GB10 machine (about 143 images per second, half the speed of the 3090 Ti).

Usage: python scripts/train/046-pixel-unet-w128-lr3e4.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(backbone="unet", unet_base=128, batch_size=128, eta=1.0, lr=3e-4),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
