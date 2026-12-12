"""Sample 8,189 images from a pixel-space model and print the local FID.

Usage: python scripts/tools/sample_pixel.py SOURCE [--sampler METHOD:STEPS:ETA ...] [--seed S] [--batch B] [--zip NAME]
SOURCE is a script run name (checkpoints/SOURCE.pt) or the path of a notebook export (*_EMA_weights.pth).
Each --sampler entry is evaluated in turn, for example ddim:100:0 ddim:100:1 ddpm:1000:1.
--zip writes result/NAME.zip in the Kaggle format for the last sampler.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.data import LAB  # noqa: E402
from lib.fid import fid  # noqa: E402
from lib.pixel import generate_images, load_pixel_model  # noqa: E402
from sample_latent import IMAGE_COUNT, write_zip  # noqa: E402


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--sampler", nargs="+", default=["ddim:100:0"])
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--zip", default="")
    arguments: argparse.Namespace = parser.parse_args()

    device: torch.device = torch.device("cuda")
    model, diffusion, use_amp = load_pixel_model(source=arguments.source, device=device)
    images: torch.Tensor | None = None
    for sampler in arguments.sampler:
        method, steps, eta = sampler.split(":")
        start_time: float = time.time()
        images = generate_images(
            model=model,
            diffusion=diffusion,
            count=IMAGE_COUNT,
            method=method,
            sampling_steps=int(steps),
            eta=float(eta),
            seed=arguments.seed,
            batch_size=arguments.batch,
            use_amp=use_amp,
        )
        value: float = fid(images=images, device=device)
        print(
            f"{arguments.source} | {method} {steps} steps, eta {eta}, seed {arguments.seed} | gFID {value:.3f} | "
            f"{(time.time() - start_time) / 60:.1f} min",
            flush=True,
        )
    if arguments.zip and images is not None:
        path: Path = LAB / "result" / f"{arguments.zip}.zip"
        write_zip(images=images, path=path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
