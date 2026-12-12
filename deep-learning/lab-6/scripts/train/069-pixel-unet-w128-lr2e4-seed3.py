"""069-pixel-unet-w128-lr2e4-seed3: 038 (the final U-Net recipe) with training seed 3.

Seeds 0 / 1 / 2 of this recipe (038, 049, 059) end at 11.42 / 12.24 / 10.87 with 250 DDIM steps. Two more seeds
make the spread a five-run statistic for the report and for judging the score of the final notebook run. One
variable changed against 038: the training seed. No extra EMA copies. One pass of 128 images ran out of memory on
the 15 GB T4 (13.9 GB allocated), so the batch goes through in two halves with the gradients added up, as in 058;
the U-Net has group norm only, so the update differs from a single pass only in the dropout masks.

Runs on a Kaggle notebook GPU (Tesla T4, a quarter of the RTX 3090 Ti's speed) in sessions of at most 12 hours;
the checkpoint is written every 800 updates so that a session can stop and the next one resume.

Usage: python scripts/train/069-pixel-unet-w128-lr2e4-seed3.py [--smoke]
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
            unet_base=128,
            batch_size=128,
            accumulate=2,
            eta=1.0,
            lr=2e-4,
            seed=3,
            eval_every=51200,
            sample_batch=128,
            save_every=800,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
