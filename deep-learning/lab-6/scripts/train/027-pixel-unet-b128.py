"""027-pixel-unet-b128: the template U-Net in pixel space with batch 128 instead of 32 (same 51,200 updates).

Compared with the fallback notebook run (batch 32), this sees four times as many images. Evaluated with DDIM 100 steps
at eta 1, where the fallback weights score 25.45 (32.63 at eta 0).

Usage: python scripts/train/027-pixel-unet-b128.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(backbone="unet", batch_size=128, eta=1.0),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
