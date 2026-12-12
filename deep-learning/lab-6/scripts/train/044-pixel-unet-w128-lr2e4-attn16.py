"""044-pixel-unet-w128-lr2e4-attn16: 038 with self-attention at 16 x 16 as well.

038 (base width 128, batch 128, learning rate 2e-4, dropout 0.1) has the template's single attention layer at the
8 x 8 bottleneck: gFID 11.42 with 250 DDIM steps. Here both residual blocks of level 2 (16 x 16, 512 channels) are
followed by the same attention layer, in the encoder and in the decoder: four more layers, about 4M more parameters.
One variable changed: where attention is applied.

Usage: python scripts/train/044-pixel-unet-w128-lr2e4-attn16.py [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.pixel import PixelConfig, train_pixel  # noqa: E402

if __name__ == "__main__":
    train_pixel(
        config=PixelConfig(
            backbone="unet",
            unet_base=128,
            unet_attention_levels=(2,),
            batch_size=128,
            eta=1.0,
            lr=2e-4,
        ),
        run_name=Path(__file__).stem,
        smoke="--smoke" in sys.argv[1:],
    )
