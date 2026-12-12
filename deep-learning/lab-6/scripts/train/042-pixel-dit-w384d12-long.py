"""042-pixel-dit-w384d12-long: 040 continued from its last checkpoint to 204,800 updates (twice the length).

040 (pixel-space DiT, width 384, depth 12, patch 4, batch 128, dropout 0, learning rate 2e-4) was still falling when
it stopped: gFID 49.24 / 33.67 / 27.15 / 22.91 at 25,600 / 51,200 / 76,800 / 102,400 updates (DDIM 100 steps, eta 1);
20.59 with 250 steps. Its checkpoint is copied on the first start.

Usage: python scripts/train/042-pixel-dit-w384d12-long.py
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
        shutil.copyfile(src=LAB / "checkpoints" / "040-pixel-dit-w384d12.pt", dst=target)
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
            updates=204800,
            eval_every=25600,
        ),
        run_name=run_name,
    )
