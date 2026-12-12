"""010-decoder-k1: decoder 002 on the latent of the last encoder layer only (K = 1 instead of 4).

Usage: python scripts/train/010-decoder-k1.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.decoder import DecoderConfig, train_decoder  # noqa: E402

if __name__ == "__main__":
    train_decoder(
        config=DecoderConfig(last_k=1),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
