"""033-pixel-unet-b128-drop0: 027 without dropout (0.0 instead of 0.1).

Template U-Net, batch 128, 51,200 updates, evaluated with DDIM 100 steps at eta 1, as 027 (gFID 18.42).

Usage: python scripts/train/033-pixel-unet-b128-drop0.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(backbone="unet", batch_size=128, eta=1.0, dropout=0.0),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
