"""048-pixel-dit-w384d12-long2: 042 continued from its last checkpoint to 409,600 updates (four times 040).

042 (040 continued to 204,800 updates) was still falling when it stopped: gFID 18.80 / 17.22 / 16.38 / 15.90 at
128,000 / 153,600 / 179,200 / 204,800 updates (DDIM 100 steps, eta 1); 14.54 with 250 steps. Its checkpoint is
copied on the first start. Run on a Colab A100.

Usage: python scripts/train/048-pixel-dit-w384d12-long2.py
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
        shutil.copyfile(src=LAB / "checkpoints" / "042-pixel-dit-w384d12-long.pt", dst=target)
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
            eval_every=51200,
        ),
        run_name=run_name,
    )
