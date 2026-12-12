"""064-pixel-dit-p2-w384d12-b64: 063 with batch 64 in one pass and twice the updates.

063 (patch 2) leads 040 (patch 4) by 13 and 9.5 points at a quarter and at half of the training, so patch 2 is
the likely final DiT. The final notebook is run on the RTX 3090 Ti and its training loop has no gradient
accumulation; 128 images of 1,024 tokens need 28.6 GB there. With batch 64 (14.6 GB) the recipe is a pure
configuration change of the template. This run measures what that costs: the same number of images as 063
(204,800 updates of 64 instead of 102,400 of 128), same learning rate, everything else unchanged. One variable
changed against 063: the batch size (with the update count following it).

The EMA of the template (0.9999) spans half as many images here as in 063, so one longer copy (0.99995, the
same span in images) is kept alongside; in the notebook that is the `ema_decay` setting.

Compare with 063 at equal images: 51,200 / 102,400 / 153,600 / 204,800 updates here against 25,600 / 51,200 /
76,800 / 102,400 there (36.40 / 24.16 / ...).

Usage: python scripts/train/064-pixel-dit-p2-w384d12-b64.py [--smoke]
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
            dit_patch=2,
            dit_hidden=384,
            dit_depth=12,
            dit_heads=6,
            batch_size=64,
            eta=1.0,
            dropout=0.0,
            lr=2e-4,
            updates=204800,
            eval_every=51200,
            extra_ema_decays=(0.99995,),
            sample_batch=128,
            save_every=3200,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
