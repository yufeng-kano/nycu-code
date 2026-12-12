"""036-latent-dit-repa-c32-b256-drop0-lr2e4: 023 without dropout and with learning rate 2e-4.

The two changes that helped the pixel U-Net (033, 034), applied together to the best RAE DiT. Compared with 023:
gFID 51.18 with DDIM 100 steps at eta 0 (the evaluation during training), 39.96 with eta 1 and guidance 1.0.

Usage: python scripts/train/036-latent-dit-repa-c32-b256-drop0-lr2e4.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.latent import LatentConfig, train_latent  # noqa: E402

if __name__ == "__main__":
    train_latent(
        config=LatentConfig(
            decoder_run="018-decoder-c32",
            repa_weight=0.5,
            batch_size=256,
            dropout=0.0,
            lr=2e-4,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
