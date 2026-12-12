"""031-pixel-dit-b128-xpred: 030 with a network that outputs the clean image instead of the noise.

The output is converted to a noise prediction inside the model, so the loss is still the DDPM noise MSE and the
sampler is unchanged (lib.pixel.ReparameterisedDenoiser). Template DiT, batch 128, 51,200 updates, as 030.

Usage: python scripts/train/031-pixel-dit-b128-xpred.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(backbone="dit", batch_size=128, eta=1.0, prediction="clean"),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
