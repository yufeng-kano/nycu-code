"""034-pixel-unet-b128-lr2e4: 027 with learning rate 2e-4 instead of 1e-4.

Template U-Net, batch 128, 51,200 updates, evaluated with DDIM 100 steps at eta 1, as 027 (gFID 18.42).

Usage: python scripts/train/034-pixel-unet-b128-lr2e4.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(backbone="unet", batch_size=128, eta=1.0, lr=2e-4),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
