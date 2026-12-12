"""056-pixel-dit-w384d12-decay: 040 with the learning rate decayed to zero along half a cosine.

The DiT counterpart of 055. 040 (patch 4, width 384, depth 12, dropout 0, constant rate 2e-4, 102,400 updates)
reached 22.91 with 100 steps and 20.59 with 250; its continuations needed 307,200 updates for 14.10 and then went
flat. If the constant rate is what holds the end of training back, the same 102,400 updates with a decaying rate
should land clearly below 040. One variable changed: the learning-rate schedule.
Runs on the shared RTX 5070 Ti under the guard (7 GB at batch 128).

Usage: python scripts/train/056-pixel-dit-w384d12-decay.py [--smoke]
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
            lr_schedule="cosine",
            updates=102400,
            eval_every=25600,
            sample_batch=256,
            save_every=1600,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
