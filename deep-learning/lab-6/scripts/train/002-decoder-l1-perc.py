"""002: the decoder with L1 + perceptual loss only (no discriminator). Encoder 001, last K = 4, noise tau 0.8.

Usage: python scripts/train/002-decoder-l1-perc.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.decoder import DecoderConfig, train_decoder  # noqa: E402

if __name__ == "__main__":
    smoke: bool = "--smoke" in sys.argv[1:]
    train_decoder(
        config=DecoderConfig(encoder_run="001-dino-vit-smoke" if smoke else "001-dino-vit"),
        run_name=Path(__file__).stem,
        smoke=smoke,
    )
