"""016-decoder-c16: decoder 002 with a learned bottleneck of 16 channels per token (noise tau 0.3 on the compressed latent).

Usage: python scripts/train/016-decoder-c16.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.decoder import DecoderConfig, train_decoder  # noqa: E402

if __name__ == "__main__":
    train_decoder(
        config=DecoderConfig(latent_channels=16, noise_tau=0.3),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
