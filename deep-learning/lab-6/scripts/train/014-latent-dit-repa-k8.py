"""014-latent-dit-repa-k8: 005 on the K = 8 latent (decoder 011).

Usage: python scripts/train/014-latent-dit-repa-k8.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.latent import LatentConfig, train_latent  # noqa: E402

if __name__ == "__main__":
    train_latent(
        config=LatentConfig(decoder_run="011-decoder-k8", repa_weight=0.5),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
