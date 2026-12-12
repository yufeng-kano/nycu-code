"""057-pixel-unet-w128-lr2e4-decay-seed1: 055 (learning rate decayed along a cosine) with training seed 1.

038 and 049 are the same recipe with seeds 0 and 1 and a constant learning rate; they end 0.82 apart (11.42 and
12.24 with 250 DDIM steps) although they agree to 0.06 until three quarters of the training. If the constant rate
is what makes the end of training noisy, the pair 055 / 057 (seeds 0 and 1 with the decaying rate) should end
closer together. One variable changed against 055: the training seed.

The run also keeps three more EMA copies (decay 0.999, 0.9995, 0.9997), which do not influence the training.
In 049 the copy with 0.9995 scored 11.70 against 12.24 for the template's decay; this shows whether a shorter
average still helps once the learning rate goes to zero.

Usage: python scripts/train/057-pixel-unet-w128-lr2e4-decay-seed1.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(
            backbone="unet",
            unet_base=128,
            batch_size=128,
            eta=1.0,
            lr=2e-4,
            lr_schedule="cosine",
            seed=1,
            extra_ema_decays=(0.999, 0.9995, 0.9997),
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
