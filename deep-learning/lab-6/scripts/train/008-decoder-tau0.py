"""008-decoder-tau0: decoder 002 without noise augmentation (tau 0 instead of 0.8).

Usage: python scripts/train/008-decoder-tau0.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.decoder import DecoderConfig, train_decoder  # noqa: E402

if __name__ == "__main__":
    train_decoder(
        config=DecoderConfig(noise_tau=0.0),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
