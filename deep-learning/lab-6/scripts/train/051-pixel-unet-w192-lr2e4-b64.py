"""051-pixel-unet-w192-lr2e4-b64: the two changes that helped 038, together: base width 192 and batch 64.

045 (base width 192, batch 128, 51,200 updates) and 047 (base width 128, batch 64, 102,400 updates) each change one
variable of 038 and were ahead of it at their intermediate evaluations. This run combines them: base width 192,
batch 64, 102,400 updates (800 epochs, as in all three). It changes two variables against 038, so it is read
against 045 and 047, not against 038 alone. Run on a Colab A100.

Usage: python scripts/train/051-pixel-unet-w192-lr2e4-b64.py [--smoke]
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
            unet_base=192,
            batch_size=64,
            eta=1.0,
            lr=2e-4,
            updates=102400,
            eval_every=25600,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
