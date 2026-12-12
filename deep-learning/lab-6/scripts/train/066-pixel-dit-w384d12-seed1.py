"""066-pixel-dit-w384d12-seed1: the best patch-4 DiT recipe (040 -> 042 -> 048) with training seed 1.

Every DiT result so far is a single training. On the U-Net the same recipe with three seeds ended at 11.42 /
12.24 / 10.87, so differences below about 1 between single runs carry no information there; for the DiT that
spread is unknown. This run repeats the recipe of 048 (patch 4, width 384, depth 12, 6 heads, batch 128, dropout
0, learning rate 2e-4, 307,200 updates) in one piece with seed 1. Compare with 048: 15.12 with 100 DDIM steps and
14.10 with 250; on the way 22.91 at 102,400 (040) and 15.90 at 153,600 (042). One variable changed: the seed.
Runs on the GB10.

Usage: python scripts/train/066-pixel-dit-w384d12-seed1.py [--smoke]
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
            dit_hidden=384,
            dit_depth=12,
            dit_heads=6,
            batch_size=128,
            eta=1.0,
            dropout=0.0,
            lr=2e-4,
            updates=307200,
            eval_every=51200,
            sample_batch=256,
            save_every=3200,
            seed=1,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
