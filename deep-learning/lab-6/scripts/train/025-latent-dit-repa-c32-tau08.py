"""025-latent-dit-repa-c32-tau08: 019 on the latent of decoder 024 (tau 0.8).

Usage: python scripts/train/025-latent-dit-repa-c32-tau08.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.latent import LatentConfig, train_latent  # noqa: E402

if __name__ == "__main__":
    train_latent(
        config=LatentConfig(decoder_run="024-decoder-c32-tau08", repa_weight=0.5),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
