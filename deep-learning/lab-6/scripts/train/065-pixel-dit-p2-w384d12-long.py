"""065-pixel-dit-p2-w384d12-long: 063 (patch 2) continued from 102,400 to 204,800 updates.

063 ended at 16.61 with 100 DDIM steps and 14.85 with 250, against 22.91 and 20.59 for the same recipe with
patch 4 (040). The patch-4 DiT kept improving up to 307,200 updates (048: 14.10) and got worse after that, so the
question is how far the patch-2 model goes and where it stops. This run continues 063 with the same settings for
another 102,400 updates; one variable changed against 063: the number of updates.

One longer EMA copy (0.99995) is kept alongside on the CPU, started from the main EMA of update 102,400; it does
not influence the training.
Runs on the shared RTX 5070 Ti under the guard; the batch goes through in four parts of 32 as in 063.

Usage: python scripts/train/065-pixel-dit-p2-w384d12-long.py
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
        shutil.copyfile(src=LAB / "checkpoints" / "063-pixel-dit-p2-w384d12.pt", dst=target)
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
            updates=204800,
            eval_every=25600,
            sample_batch=64,
            save_every=1600,
            extra_ema_decays=(0.99995,),
            extra_ema_every=10,
        ),
        run_name=run_name,
    )
