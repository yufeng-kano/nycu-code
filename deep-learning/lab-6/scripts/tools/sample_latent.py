"""Sample 8,189 images from a finished latent-diffusion run and print the local FID.

Usage: python scripts/tools/sample_latent.py RUN [--guidance W ...] [--steps N] [--seed S] [--eta E] [--decoder RUN] [--zip]
--decoder swaps in the decoder of another run; it must share the encoder and last K of the run's own decoder.
Several --guidance values are evaluated one after the other from the same initial noise.
--zip writes result/RUN.zip in the Kaggle format for the last guidance value.
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.data import LAB  # noqa: E402
from lib.decoder import load_decoder  # noqa: E402
from lib.fid import fid  # noqa: E402
from lib.latent import generate_images, load_latent_model  # noqa: E402

IMAGE_COUNT: int = 8189


def write_zip(images: torch.Tensor, path: Path) -> None:
    """Flat archive of fake_00000.png ... in 8-bit RGB, the contract the template's validator checks."""
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for index, pixels in enumerate(images.permute(dims=(0, 2, 3, 1)).cpu().numpy()):
            buffer: io.BytesIO = io.BytesIO()
            Image.fromarray(pixels, mode="RGB").save(buffer, format="PNG")
            archive.writestr(f"fake_{index:05d}.png", buffer.getvalue())


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--guidance", type=float, nargs="+", default=[0.0])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--decoder", default="")
    parser.add_argument("--zip", action="store_true")
    arguments: argparse.Namespace = parser.parse_args()

    device: torch.device = torch.device("cuda")
    model, diffusion, decoder, latent_shape, config = load_latent_model(run_name=arguments.run, device=device)
    if arguments.decoder:
        decoder, _, _ = load_decoder(run_name=arguments.decoder, device=device)
    images: torch.Tensor | None = None
    for guidance in arguments.guidance:
        images = generate_images(
            model=model,
            diffusion=diffusion,
            decoder=decoder,
            count=IMAGE_COUNT,
            latent_shape=latent_shape,
            sampling_steps=arguments.steps,
            seed=arguments.seed,
            batch_size=config.sample_batch,
            guidance=guidance,
            use_amp=config.use_amp,
            latent_scale=config.latent_scale,
            eta=arguments.eta,
        )
        value: float = fid(images=images, device=device)
        print(
            f"{arguments.run} | decoder {arguments.decoder or config.decoder_run} | DDIM {arguments.steps} steps, "
            f"eta {arguments.eta}, seed {arguments.seed}, guidance {guidance} | gFID {value:.3f}",
            flush=True,
        )
    if arguments.zip and images is not None:
        path: Path = LAB / "result" / f"{arguments.run}.zip"
        write_zip(images=images, path=path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
