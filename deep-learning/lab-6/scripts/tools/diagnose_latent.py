"""Where does a latent run fail? Denoise real latents from several noise levels and score the decoded images.

Usage: python scripts/tools/diagnose_latent.py RUN
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import LAB, load_dataset_tensor, to_uint8
from lib.decoder import load_decoder
from lib.fid import fid
from lib.latent import build_denoiser, encode_dataset, load_latent_model

RUN: str = sys.argv[1]
device = torch.device("cuda")
model, diffusion, decoder, latent_shape, config = load_latent_model(run_name=RUN, device=device)
_, encoder, last_k = load_decoder(run_name=config.decoder_run, device=device)
data = load_dataset_tensor().to(device)
latents = encode_dataset(encoder=encoder, data=data, last_k=last_k)[: data.shape[0]] * config.latent_scale

# Spectrum of the latent tokens
tokens = latents.permute(0, 2, 3, 1).reshape(-1, latents.shape[1]).float()
tokens = tokens - tokens.mean(dim=0)
eigen = torch.linalg.eigvalsh(tokens.T @ tokens / tokens.shape[0]).flip(dims=(0,))
ratio = eigen.cumsum(dim=0) / eigen.sum()
print("token PCA, cumulative variance at k:", {k: round(ratio[k - 1].item(), 3) for k in (8, 16, 32, 48, 64, 96, 128, 192) if k <= ratio.shape[0]}, flush=True)
flat = latents.flatten(start_dim=1).float()
flat = flat - flat.mean(dim=0)
singular = torch.linalg.svdvals(flat[:4096])
energy = (singular**2).cumsum(dim=0) / (singular**2).sum()
print("whole-latent PCA (4096 images), cumulative variance at k:", {k: round(energy[k - 1].item(), 3) for k in (16, 64, 256, 1024, 2048) if k <= energy.shape[0]}, flush=True)


@torch.no_grad()
def denoise_from(start_step: int, steps: int, net: torch.nn.Module) -> float:
    generator = torch.Generator(device=device).manual_seed(12345)
    outputs = []
    for begin in range(0, latents.shape[0], 512):
        clean = latents[begin : begin + 512]
        schedule = torch.linspace(start_step, 0, steps).round().long().tolist()
        t0 = torch.full((clean.shape[0],), start_step, device=device, dtype=torch.long)
        noise = torch.randn(clean.shape, device=device, generator=generator)
        x = diffusion.q_sample(clean=clean, timesteps=t0, noise=noise)
        for index, step in enumerate(schedule):
            t = torch.full((clean.shape[0],), step, device=device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.float16):
                output = net(x, t)
            eps = (output[0] if isinstance(output, tuple) else output).float()
            a = diffusion.alpha_bar[step]
            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
            prev = schedule[index + 1] if index + 1 < len(schedule) else -1
            ap = diffusion.alpha_bar[prev] if prev >= 0 else torch.tensor(1.0, device=device)
            x = ap.sqrt() * x0 + (1 - ap).sqrt() * eps
        outputs.append(to_uint8(images=decoder(x / config.latent_scale)))
    return fid(images=torch.cat(outputs, dim=0), device=device)


for start in (100, 250, 400, 550, 700, 850, 999):
    steps = max(10, start // 10)
    print(f"real latents noised to t={start} (signal {diffusion.alpha_bar[start].sqrt().item():.3f}), DDIM {steps} steps back | FID {denoise_from(start, steps, model):.2f}", flush=True)

# Online weights instead of EMA
state = torch.load(LAB / "checkpoints" / f"{RUN}.pt", map_location=device, weights_only=False)
online = build_denoiser(config=config, latent_dim=latent_shape[0], grid=latent_shape[1]).to(device)
online.load_state_dict(state["model"])
online.eval()
print(f"online weights, from pure noise, DDIM 100 | FID {denoise_from(999, 100, online):.2f}", flush=True)
