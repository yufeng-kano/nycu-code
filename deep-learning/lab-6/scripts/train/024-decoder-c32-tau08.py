"""024-decoder-c32-tau08: 018 with noise augmentation tau 0.8 instead of 0.3 on the 32-channel latent.

Usage: python scripts/train/024-decoder-c32-tau08.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.decoder import DecoderConfig, train_decoder  # noqa: E402

if __name__ == "__main__":
    train_decoder(
        config=DecoderConfig(latent_channels=32, noise_tau=0.8),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
