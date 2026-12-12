"""009-decoder-tau05: decoder 002 with noise augmentation tau 0.5 instead of 0.8.

Usage: python scripts/train/009-decoder-tau05.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.decoder import DecoderConfig, train_decoder  # noqa: E402

if __name__ == "__main__":
    train_decoder(
        config=DecoderConfig(noise_tau=0.5),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
