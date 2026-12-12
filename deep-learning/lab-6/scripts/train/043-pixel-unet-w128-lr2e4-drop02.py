"""043-pixel-unet-w128-lr2e4-drop02: 038 with dropout 0.2 instead of 0.1.

038 (base width 128, batch 128, learning rate 2e-4, dropout 0.1) is the best U-Net: gFID 11.42 with 250 DDIM steps.
Removing dropout made this width worse (035: 12.78) and doubling the length did not help at 76,800 updates (041), so
the model looks limited by overfitting on 8,189 images. One variable changed: dropout.
First run on a Colab A100 (the local 3090 Ti was busy with 041).

Usage: python scripts/train/043-pixel-unet-w128-lr2e4-drop02.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(backbone="unet", unet_base=128, batch_size=128, eta=1.0, lr=2e-4, dropout=0.2),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
