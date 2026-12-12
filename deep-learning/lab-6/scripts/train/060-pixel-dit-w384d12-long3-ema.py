"""060-pixel-dit-w384d12-long3-ema: 048 continued for 25,600 updates with three more EMA copies.

In the U-Net run 049 a shorter EMA scored better than the template's (decay 0.9995: 11.70, template: 12.24, with
250 DDIM steps). This asks the same question for the best DiT (048, 307,200 updates, 14.10): the training simply
goes on from 048's checkpoint with the same settings, while copies with decay 0.999, 0.9995 and 0.9997 are averaged
alongside, starting from the raw weights of update 307,200 (25,600 updates are 13 averaging horizons of the
slowest copy). The copies do not influence the training. At the end every copy is scored with 250 DDIM steps.
Runs on the shared RTX 5070 Ti under the guard.

Usage: python scripts/train/060-pixel-dit-w384d12-long3-ema.py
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
        shutil.copyfile(src=LAB / "checkpoints" / "048-pixel-dit-w384d12-long2.pt", dst=target)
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
            updates=332800,
            eval_every=25600,
            sample_batch=256,
            save_every=1600,
            extra_ema_decays=(0.999, 0.9995, 0.9997),
        ),
        run_name=run_name,
    )
