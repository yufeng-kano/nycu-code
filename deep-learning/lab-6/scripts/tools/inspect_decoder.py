"""Write result/RUN-recon.png: real images (odd rows) above their reconstructions (even rows).

Usage: python scripts/tools/inspect_decoder.py RUN [--noise SIGMA]
--noise adds Gaussian noise of that standard deviation to the latent before decoding.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.data import LAB, load_dataset_tensor, to_uint8, to_unit_range  # noqa: E402
from lib.decoder import load_decoder  # noqa: E402


@torch.no_grad()
def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--noise", type=float, default=0.0)
    arguments: argparse.Namespace = parser.parse_args()

    device: torch.device = torch.device("cuda")
    decoder, encoder, last_k = load_decoder(run_name=arguments.run, device=device)
    data: torch.Tensor = load_dataset_tensor()
    index: torch.Tensor = torch.randperm(data.shape[0], generator=torch.Generator().manual_seed(0))[:32]
    real: torch.Tensor = data[index].to(device)
    latent: torch.Tensor = encoder.latent(images=to_unit_range(images=real), last_k=last_k)
    if arguments.noise > 0:
        generator: torch.Generator = torch.Generator(device=device).manual_seed(0)
        latent = latent + arguments.noise * torch.randn(latent.shape, device=device, generator=generator)
    reconstruction: torch.Tensor = to_uint8(images=decoder(latent))
    rows: list[torch.Tensor] = []
    for start in range(0, 32, 8):
        rows.extend([real[start : start + 8], reconstruction[start : start + 8]])
    suffix: str = f"-noise{arguments.noise:g}" if arguments.noise > 0 else ""
    path: Path = LAB / "result" / f"{arguments.run}-recon{suffix}.png"
    save_image(torch.cat(tensors=rows, dim=0).float() / 255.0, path, nrow=8, padding=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
