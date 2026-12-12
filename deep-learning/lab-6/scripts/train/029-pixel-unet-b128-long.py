"""029-pixel-unet-b128-long: 027 continued from its last checkpoint to 102,400 updates (twice the length).

The checkpoint of 027 (weights, EMA, optimiser state, history) is copied on the first start, so the first 51,200
updates are those of 027.

Usage: python scripts/train/029-pixel-unet-b128-long.py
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
        shutil.copyfile(src=LAB / "checkpoints" / "027-pixel-unet-b128.pt", dst=target)
    train_pixel(
        config=PixelConfig(backbone="unet", batch_size=128, eta=1.0, updates=102400),
        run_name=run_name,
    )
