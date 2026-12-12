"""068-pixel-dit-p2-w384d12-b64-seed1: 064 (patch 2, batch 64, 204,800 updates) with training seed 1.

064 is the best DiT (12.71 with 250 DDIM steps) and the recipe planned for the final notebook, but it is a
single training. On the U-Net the same recipe with three seeds spread over 1.4 points. This run repeats 064 with
seed 1 so that the score of the final notebook run can be judged. One variable changed against 064: the seed.

Runs on the shared RTX 5070 Ti under the guard, where 64 images of 1,024 tokens do not fit under the memory cap,
so the batch goes through in two halves with the gradients added up; the DiT has no batch statistics and no
dropout here, so this is the same update as a single pass.
Compare with 064: 30.60 / 20.69 / 15.84 / 14.07 at 51,200 / 102,400 / 153,600 / 204,800 updates, 12.71 with 250.

Usage: python scripts/train/068-pixel-dit-p2-w384d12-b64-seed1.py [--smoke]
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
            batch_size=64,
            accumulate=2,
            eta=1.0,
            dropout=0.0,
            lr=2e-4,
            updates=204800,
            eval_every=51200,
            sample_batch=64,
            save_every=3200,
            seed=1,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
