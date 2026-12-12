"""067-pixel-dit-p2-w384d12-b64-long: 064 (patch 2, batch 64) continued from 204,800 to 409,600 updates.

064 showed that the patch-2 DiT can be trained with batch 64 in one pass on the RTX 3090 Ti (a pure configuration
change of the template) and that at equal images it is ahead of the batch-128 run 063 at every evaluation. 065
shows the batch-128 model still improving beyond 102,400 updates (16.61 -> 15.28 -> 13.99 with 100 DDIM steps).
This run answers how long the final notebook should train: 064 continued with the same settings for another
204,800 updates, which is the same number of images as 065. One variable changed against 064: the update count.

The longer EMA copy (0.99995) of 064 is carried on.

Usage: python scripts/train/067-pixel-dit-p2-w384d12-b64-long.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.data import LAB  # noqa: E402
from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    run_name: str = Path(__file__).stem
    target: Path = LAB / "checkpoints" / f"{run_name}.pt"
    if not target.exists():
        shutil.copyfile(src=LAB / "checkpoints" / "064-pixel-dit-p2-w384d12-b64.pt", dst=target)
    train_pixel(
        config=PixelConfig(
            backbone="dit",
            dit_patch=2,
            dit_hidden=384,
            dit_depth=12,
            dit_heads=6,
            batch_size=64,
            eta=1.0,
            dropout=0.0,
            lr=2e-4,
            updates=409600,
            eval_every=51200,
            extra_ema_decays=(0.99995,),
            sample_batch=128,
            save_every=3200,
        ),
        run_name=run_name,
    )
