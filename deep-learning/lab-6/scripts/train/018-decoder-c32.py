"""018-decoder-c32: 016 with 32 channels per token instead of 16.

Usage: python scripts/train/018-decoder-c32.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.decoder import DecoderConfig, train_decoder  # noqa: E402

if __name__ == "__main__":
    train_decoder(
        config=DecoderConfig(latent_channels=32, noise_tau=0.3),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
