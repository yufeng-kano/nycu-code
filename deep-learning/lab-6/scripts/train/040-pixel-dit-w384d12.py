"""040-pixel-dit-w384d12: a larger pixel-space DiT (width 384, depth 12, 6 heads instead of 256 / 8 / 8), patch 4.

Otherwise the recipe of 037 / 039: batch 128, dropout 0, learning rate 2e-4, evaluated with DDIM 100 steps at eta 1.
102,400 updates; the template-size DiT scores 39.57 at that point (039) and 30.14 at 179,200.

Usage: python scripts/train/040-pixel-dit-w384d12.py [--smoke]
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
            dit_hidden=384,
            dit_depth=12,
            dit_heads=6,
            batch_size=128,
            eta=1.0,
            dropout=0.0,
            lr=2e-4,
            updates=102400,
            eval_every=25600,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
