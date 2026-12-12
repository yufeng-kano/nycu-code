"""Where does a pixel-space model lose quality? Noise the real images to step t, denoise them back, measure FID.

Usage: python scripts/tools/diagnose_pixel.py SOURCE [--stride S] [--eta E] [--levels T ...]
SOURCE is a script run name or the path of a notebook export, as in sample_pixel.py.
The reverse process visits every S-th timestep from t down to 0 (stride 10 matches 100 sampling steps over the
whole chain, stride 4 matches 250). A model that was perfect below t would score the FID of the real set against
itself, so the rise from one level to the next shows which noise range costs the most.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.data import load_dataset_tensor, to_uint8, to_unit_range  # noqa: E402
from lib.fid import fid  # noqa: E402
from lib.pixel import load_pixel_model  # noqa: E402


@torch.inference_mode()
def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--levels", type=int, nargs="+", default=[100, 250, 400, 550, 700, 850, 999])
    parser.add_argument("--batch", type=int, default=512)
    arguments: argparse.Namespace = parser.parse_args()

    device: torch.device = torch.device("cuda")
    model, diffusion, use_amp = load_pixel_model(source=arguments.source, device=device)
    data: torch.Tensor = load_dataset_tensor()
    generator: torch.Generator = torch.Generator(device=device).manual_seed(0)
    for level in arguments.levels:
        steps: list[int] = list(range(level, -1, -arguments.stride))
        if steps[-1] != 0:
            steps.append(0)
        chunks: list[torch.Tensor] = []
        for start in range(0, data.shape[0], arguments.batch):
            clean: torch.Tensor = to_unit_range(images=data[start : start + arguments.batch].to(device))
            noise: torch.Tensor = torch.randn(clean.shape, device=device, generator=generator)
            timesteps: torch.Tensor = torch.full((clean.shape[0],), level, device=device, dtype=torch.long)
            image: torch.Tensor = diffusion.q_sample(clean=clean, timesteps=timesteps, noise=noise)
            for index, step in enumerate(steps):
                timesteps = torch.full((clean.shape[0],), step, device=device, dtype=torch.long)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    predicted_noise: torch.Tensor = model(image, timesteps)
                image = diffusion.ddim_step(
                    noisy=image,
                    timesteps=timesteps,
                    previous_timestep=steps[index + 1] if index + 1 < len(steps) else -1,
                    predicted_noise=predicted_noise.float(),
                    eta=arguments.eta,
                    generator=generator,
                )
            chunks.append(to_uint8(images=image).cpu())
        value: float = fid(images=torch.cat(tensors=chunks, dim=0), device=device)
        signal: float = float(diffusion.sqrt_alpha_bar[level])
        print(
            f"{arguments.source} | real images noised to t={level} (signal {signal:.3f}), "
            f"{len(steps)} steps back, eta {arguments.eta} | FID {value:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
