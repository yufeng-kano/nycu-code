"""022-latent-unet-c32: the template's U-Net (base 256, multipliers (1, 2)) on the 32-channel latent of decoder 018, no REPA.

Usage: python scripts/train/022-latent-unet-c32.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.latent import LatentConfig, train_latent  # noqa: E402

if __name__ == "__main__":
    train_latent(
        config=LatentConfig(decoder_run="018-decoder-c32", backbone="unet"),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
