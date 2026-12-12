"""006: DDPM on RAE latents with the template's U-Net (base 256, multipliers (1, 2)), no REPA. Same budget as 004.

Usage: python scripts/train/006-latent-unet.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.latent import LatentConfig, train_latent  # noqa: E402

if __name__ == "__main__":
    train_latent(
        config=LatentConfig(decoder_run="002-decoder-l1-perc", backbone="unet"),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
