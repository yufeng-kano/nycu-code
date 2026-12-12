"""004: DDPM on RAE latents (encoder 001, K = 4, decoder 002) with the template's DiT (width 384, depth 12), no REPA.

Template budget: 51,200 updates at batch 32.

Usage: python scripts/train/004-latent-dit.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.latent import LatentConfig, train_latent  # noqa: E402

if __name__ == "__main__":
    smoke: bool = "--smoke" in sys.argv[1:]
    train_latent(
        config=LatentConfig(decoder_run="002-decoder-l1-perc"),
        run_name=Path(__file__).stem,
        smoke=smoke,
    )
