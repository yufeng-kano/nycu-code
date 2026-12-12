"""038-pixel-unet-w128-lr2e4: 028 (base width 128) with learning rate 2e-4 instead of 1e-4, dropout kept at 0.1.

035 changed dropout and learning rate together and lost to 028 with 250 sampling steps (12.78 against 12.17). On
the width-64 model each change alone still helps with 250 steps (033: 15.16, 034: 14.28, 027: 15.99), the learning
rate more. This run isolates the learning rate on the wide model. Compare with 028 at 250 steps, not at 100.

Usage: python scripts/train/038-pixel-unet-w128-lr2e4.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(backbone="unet", unet_base=128, batch_size=128, eta=1.0, lr=2e-4),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
