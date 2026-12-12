"""039-pixel-dit-b128-drop0-lr2e4-long: 037 continued from its last checkpoint to 204,800 updates (four times the length).

037 (template DiT in pixel space, batch 128, dropout 0, learning rate 2e-4) was still falling fast when it stopped:
gFID 110.74 / 70.42 / 58.93 / 52.59 at 12,800 / 25,600 / 38,400 / 51,200 updates. The checkpoint of 037 is copied on
the first start, so the first 51,200 updates are those of 037.

Usage: python scripts/train/039-pixel-dit-b128-drop0-lr2e4-long.py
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
        shutil.copyfile(src=LAB / "checkpoints" / "037-pixel-dit-b128-drop0-lr2e4.pt", dst=target)
    train_pixel(
        config=PixelConfig(
            backbone="dit",
            batch_size=128,
            eta=1.0,
            dropout=0.0,
            lr=2e-4,
            updates=204800,
            eval_every=25600,
        ),
        run_name=run_name,
    )
