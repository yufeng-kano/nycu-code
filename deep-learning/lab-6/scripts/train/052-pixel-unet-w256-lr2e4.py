"""052-pixel-unet-w256-lr2e4: 038 with base width 256 instead of 128.

Width is the one axis that keeps paying: base 64 -> 128 took gFID from 14.28 to 11.42 (250 DDIM steps), and 045
(base 192) was at 12.70 with 100 steps after 38,400 updates, where 038 was at 14.62 (13.82 at its end). This run
takes the next step: 256 / 512 / 1024 / 1024 channels, 290M parameters, about four times the compute of 038 and
31 GB of GPU memory at batch 128, so it needs a Colab A100. One variable changed: base width.
Two intermediate evaluations instead of four, because each costs about half an hour at this size.

Usage: python scripts/train/052-pixel-unet-w256-lr2e4.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(
            backbone="unet",
            unet_base=256,
            batch_size=128,
            eta=1.0,
            lr=2e-4,
            eval_every=25600,
            sample_batch=256,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
