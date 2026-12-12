"""062-pixel-dit-w384d12-long4-ema: the best DiT continued for 76,800 more updates with two longer EMA copies.

060 compared shorter averages on the DiT and found the opposite of the U-Net: with 250 DDIM steps the template's
decay 0.9999 scored 14.32, 0.9995 scored 15.07 and 0.999 scored 15.31. If a longer average is better, an even
longer one may be better still. This run continues 060 (332,800 updates) with the same settings and keeps copies
with decay 0.99995 and 0.99998 alongside, started from the main EMA of update 332,800; 76,800 updates are 3.8 and
1.5 averaging horizons of the two copies. The copies do not influence the training.
Runs on the shared RTX 5070 Ti under the guard.

Usage: python scripts/train/062-pixel-dit-w384d12-long4-ema.py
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
        shutil.copyfile(src=LAB / "checkpoints" / "060-pixel-dit-w384d12-long3-ema.pt", dst=target)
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
            updates=409600,
            eval_every=25600,
            sample_batch=256,
            save_every=1600,
            extra_ema_decays=(0.99995, 0.99998),
        ),
        run_name=run_name,
    )
