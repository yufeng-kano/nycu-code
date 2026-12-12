"""028-pixel-unet-w128: 027 with base width 128 instead of 64 (72.6M parameters instead of 18.2M).

Same batch 128, 51,200 updates and evaluation sampler (DDIM 100 steps, eta 1) as 027.

Usage: python scripts/train/028-pixel-unet-w128.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(backbone="unet", unet_base=128, batch_size=128, eta=1.0),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
