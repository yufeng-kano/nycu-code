"""001: the encoder. ViT (patch 8, width 192, depth 12) trained with DINO from scratch on the 8,189 course images.

Usage: python scripts/train/001-dino-vit.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.dino import DinoConfig, train_dino  # noqa: E402

if __name__ == "__main__":
    train_dino(
        config=DinoConfig(),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
