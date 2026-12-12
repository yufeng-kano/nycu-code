"""017-latent-dit-repa-c16: 005 on the 16-channel latent (decoder 016).

Usage: python scripts/train/017-latent-dit-repa-c16.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.latent import LatentConfig, train_latent  # noqa: E402

if __name__ == "__main__":
    train_latent(
        config=LatentConfig(decoder_run="016-decoder-c16", repa_weight=0.5),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
