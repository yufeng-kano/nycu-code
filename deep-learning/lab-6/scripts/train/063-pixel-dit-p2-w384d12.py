"""063-pixel-dit-p2-w384d12: 040 with patch size 2 instead of 4.

The DiT has gone flat at 14.10 (048) while the U-Net is at 10.8. With patch 4 a token is a 4 x 4 block of pixels
and fine texture has to come out of one linear layer; with patch 2 the image is 32 x 32 = 1,024 tokens of 2 x 2
pixels, four times as many, at about five times the compute. Everything else is 040 (width 384, depth 12, 6 heads,
batch 128, dropout 0, learning rate 2e-4, 102,400 updates), so the comparison is with 040: 22.91 with 100 DDIM
steps and 20.59 with 250 (at 25,600 / 51,200 / 76,800 updates: 49.24 / 33.67 / 27.15). One variable changed: the
patch size.

One pass of 128 images needs 28.6 GB, more than any free GPU has, so the batch goes through the network in four
parts of 32 and the gradients are added up before the optimizer step. The DiT has no batch statistics (layer
norm only) and no dropout here, so this is the same update as a single pass.
Runs on the shared RTX 5070 Ti under the guard.

Usage: python scripts/train/063-pixel-dit-p2-w384d12.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(
            backbone="dit",
            dit_patch=2,
            dit_hidden=384,
            dit_depth=12,
            dit_heads=6,
            batch_size=128,
            accumulate=4,
            eta=1.0,
            dropout=0.0,
            lr=2e-4,
            updates=102400,
            eval_every=25600,
            sample_batch=64,
            save_every=1600,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
