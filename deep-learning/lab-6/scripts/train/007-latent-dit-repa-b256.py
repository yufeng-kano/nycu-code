"""007: 005 with batch 256 instead of 32 (same 51,200 updates, so 8 times the samples seen).

Usage: python scripts/train/007-latent-dit-repa-b256.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.latent import LatentConfig, train_latent  # noqa: E402

if __name__ == "__main__":
    train_latent(
        config=LatentConfig(decoder_run="002-decoder-l1-perc", repa_weight=0.5, batch_size=256),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
