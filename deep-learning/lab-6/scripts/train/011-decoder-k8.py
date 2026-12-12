"""011-decoder-k8: decoder 002 on the latent summed over the last 8 encoder layers (K = 8 instead of 4).

Usage: python scripts/train/011-decoder-k8.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.decoder import DecoderConfig, train_decoder  # noqa: E402

if __name__ == "__main__":
    train_decoder(
        config=DecoderConfig(last_k=8),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
