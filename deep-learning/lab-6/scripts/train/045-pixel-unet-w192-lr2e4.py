"""045-pixel-unet-w192-lr2e4: 038 with base width 192 instead of 128.

Width was the largest single gain so far (base 64 -> 128 at learning rate 2e-4: gFID 14.28 -> 11.42 with 250 DDIM
steps). This run takes the next step: 192 / 384 / 768 / 768 channels, about 2.25 times the compute of 038.
One variable changed: base width. Run on a Colab A100.

Usage: python scripts/train/045-pixel-unet-w192-lr2e4.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(backbone="unet", unet_base=192, batch_size=128, eta=1.0, lr=2e-4),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
