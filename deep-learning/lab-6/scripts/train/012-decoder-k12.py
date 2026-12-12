"""012-decoder-k12: decoder 002 on the latent summed over all 12 encoder layers (K = 12 instead of 4).

Usage: python scripts/train/012-decoder-k12.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.decoder import DecoderConfig, train_decoder  # noqa: E402

if __name__ == "__main__":
    train_decoder(
        config=DecoderConfig(last_k=12),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
