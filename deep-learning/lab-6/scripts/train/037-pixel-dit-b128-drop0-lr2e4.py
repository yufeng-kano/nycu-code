"""037-pixel-dit-b128-drop0-lr2e4: 030 (template DiT in pixel space, batch 128) without dropout and with learning rate 2e-4.

The two changes that helped the pixel U-Net (033, 034), applied together. Compared with 030 (gFID 70.02).

Usage: python scripts/train/037-pixel-dit-b128-drop0-lr2e4.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(backbone="dit", batch_size=128, eta=1.0, dropout=0.0, lr=2e-4),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
