"""005: 004 plus the REPA head (linear, on block 4, predicts the clean latent, weight 0.5). Same budget as 004.

Usage: python scripts/train/005-latent-dit-repa.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.latent import LatentConfig, train_latent  # noqa: E402

if __name__ == "__main__":
    train_latent(
        config=LatentConfig(decoder_run="002-decoder-l1-perc", repa_weight=0.5),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
