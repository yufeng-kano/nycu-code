"""DDPM in the RAE latent space, with the template's denoiser classes on the 192 x 8 x 8 latent grid."""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image

from lib.data import LAB, load_dataset_tensor, to_uint8, to_unit_range
from lib.decoder import Decoder, load_decoder
from lib.fid import fid
from lib.template_diffusion import GaussianDiffusion
from lib.template_dit import DenoisingDiT
from lib.template_unet import DenoisingUNet
from lib.vit import VisionEncoder


@dataclass
class LatentConfig:
    decoder_run: str = "002-decoder-l1-perc"
    backbone: str = "dit"  # "dit" or "unet"
    # DiT on the latent grid (patch size 1: one token per latent position)
    dit_hidden: int = 384
    dit_depth: int = 12
    dit_heads: int = 6
    # U-Net on the latent grid
    unet_base: int = 256
    unet_multipliers: tuple[int, ...] = (1, 2)
    dropout: float = 0.1
    # REPA head: predicts the clean latent from an early feature. 0 disables it.
    repa_weight: float = 0.0
    repa_block: int = 4
    # Diffusion (template values)
    diffusion_steps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    # The latent is multiplied by this before diffusion (and divided again before decoding). Above 1 it raises the
    # signal-to-noise ratio at every step, which moves the schedule towards less noise.
    latent_scale: float = 1.0
    # Optimisation (template values: batch 32, 51,200 updates = 200 epochs over 8,189 images)
    updates: int = 51200
    batch_size: int = 32
    lr: float = 1e-4
    ema_decay: float = 0.9999
    max_grad_norm: float = 1.0
    use_amp: bool = True
    seed: int = 0
    # Evaluation
    eval_every: int = 12800
    sampling_steps: int = 100
    sample_seed: int = 12345
    sample_batch: int = 512


class LatentGaussianDiffusion(GaussianDiffusion):
    """The template's diffusion without the [-1, 1] clamps, which only make sense for pixels."""

    @torch.inference_mode()
    def sample_latent(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        sampling_steps: int,
        generator: torch.Generator,
        guidance: float = 0.0,
        use_amp: bool = False,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """DDIM in latent space; eta 0 is deterministic, eta 1 adds the DDPM amount of fresh noise at every step.

        `model(latent, timesteps)` returns the predicted noise, or (noise, clean-latent estimate of the REPA head).
        With guidance > 0 the noise prediction is pushed away from the one implied by the REPA head.
        """
        device: torch.device = self.betas.device
        latent: torch.Tensor = torch.randn(shape, device=device, generator=generator)
        steps: list[int] = torch.linspace(self.timesteps - 1, 0, sampling_steps).round().long().tolist()
        for index, step in enumerate(steps):
            timesteps: torch.Tensor = torch.full(size=(shape[0],), fill_value=step, device=device, dtype=torch.long)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                output = model(latent, timesteps)
            signal: torch.Tensor = self.extract(values=self.sqrt_alpha_bar, timesteps=timesteps, image=latent)
            sigma: torch.Tensor = self.extract(values=self.sqrt_one_minus_alpha_bar, timesteps=timesteps, image=latent)
            if isinstance(output, tuple):
                noise: torch.Tensor = output[0].float()
                if guidance > 0:
                    weak_noise: torch.Tensor = (latent - signal * output[1].float()) / sigma
                    noise = noise + guidance * (noise - weak_noise)
            else:
                noise = output.float()
            clean: torch.Tensor = (latent - sigma * noise) / signal
            previous: int = steps[index + 1] if index + 1 < len(steps) else -1
            alpha_previous: torch.Tensor = self.alpha_bar[previous] if previous >= 0 else latent.new_tensor(1.0)
            alpha_current: torch.Tensor = self.alpha_bar[step]
            fresh: torch.Tensor = (
                eta
                * ((1.0 - alpha_previous) / (1.0 - alpha_current)).sqrt()
                * (1.0 - alpha_current / alpha_previous).sqrt()
            )
            latent = alpha_previous.sqrt() * clean + (1.0 - alpha_previous - fresh**2).clamp(min=0.0).sqrt() * noise
            if eta > 0 and previous >= 0:
                latent = latent + fresh * torch.randn(shape, device=device, generator=generator)
        if not torch.isfinite(latent).all():
            raise FloatingPointError("non-finite latent during sampling")
        return latent


class RepaDenoiser(nn.Module):
    """A denoiser plus a linear head that predicts the clean latent from one early feature.

    The feature is read with a forward hook, so the template's forward pass stays untouched.
    forward returns (predicted noise, clean-latent estimate).
    """

    def __init__(self, denoiser: nn.Module, tap: nn.Module, feature_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.denoiser: nn.Module = denoiser
        self.head: nn.Linear = nn.Linear(in_features=feature_dim, out_features=latent_dim)
        self._feature: torch.Tensor | None = None
        tap.register_forward_hook(self._store)

    def _store(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        self._feature = output

    def forward(self, latent: torch.Tensor, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        noise: torch.Tensor = self.denoiser(latent, timesteps)
        feature: torch.Tensor = self._feature
        if feature.ndim == 4:  # U-Net feature map (B, C, H, W) -> tokens (B, H*W, C)
            feature = feature.flatten(start_dim=2).transpose(1, 2)
        estimate: torch.Tensor = self.head(feature).transpose(1, 2).reshape(latent.shape)
        return noise, estimate


def build_denoiser(config: LatentConfig, latent_dim: int, grid: int) -> nn.Module:
    if config.backbone == "dit":
        denoiser: nn.Module = DenoisingDiT(
            in_channels=latent_dim,
            image_size=grid,
            patch_size=1,
            hidden_size=config.dit_hidden,
            depth=config.dit_depth,
            num_heads=config.dit_heads,
            mlp_ratio=4.0,
            dropout=config.dropout,
        )
        tap: nn.Module = denoiser.blocks[config.repa_block - 1]
        feature_dim: int = config.dit_hidden
    elif config.backbone == "unet":
        denoiser = DenoisingUNet(
            in_channels=latent_dim,
            base_channels=config.unet_base,
            channel_multipliers=config.unet_multipliers,
            dropout=config.dropout,
        )
        tap = denoiser.down_blocks[0][1]
        feature_dim = config.unet_base * config.unet_multipliers[0]
    else:
        raise ValueError(config.backbone)
    if config.repa_weight > 0:
        return RepaDenoiser(denoiser=denoiser, tap=tap, feature_dim=feature_dim, latent_dim=latent_dim)
    return denoiser


@torch.no_grad()
def encode_dataset(encoder: VisionEncoder, data: torch.Tensor, last_k: int) -> torch.Tensor:
    """Latents of every image and of its horizontal flip, (2N, C, G, G) on the GPU."""
    latents: list[torch.Tensor] = []
    for flipped in (False, True):
        for start in range(0, data.shape[0], 512):
            images: torch.Tensor = to_unit_range(images=data[start : start + 512])
            if flipped:
                images = images.flip(dims=(3,))
            latents.append(encoder.latent(images=images, last_k=last_k))
    return torch.cat(tensors=latents, dim=0)


@torch.no_grad()
def generate_images(
    model: nn.Module,
    diffusion: LatentGaussianDiffusion,
    decoder: Decoder,
    count: int,
    latent_shape: tuple[int, int, int],
    sampling_steps: int,
    seed: int,
    batch_size: int,
    guidance: float = 0.0,
    use_amp: bool = True,
    latent_scale: float = 1.0,
    eta: float = 0.0,
) -> torch.Tensor:
    """`count` generated images as uint8 (count, 3, 64, 64) on the GPU."""
    model.eval()
    generator: torch.Generator = torch.Generator(device=diffusion.betas.device).manual_seed(seed)
    outputs: list[torch.Tensor] = []
    for start in range(0, count, batch_size):
        current: int = min(batch_size, count - start)
        latent: torch.Tensor = diffusion.sample_latent(
            model=model,
            shape=(current, *latent_shape),
            sampling_steps=sampling_steps,
            generator=generator,
            guidance=guidance,
            use_amp=use_amp,
            eta=eta,
        )
        outputs.append(to_uint8(images=decoder(latent / latent_scale)))
    return torch.cat(tensors=outputs, dim=0)


def train_latent(config: LatentConfig, run_name: str, smoke: bool = False) -> Path:
    torch.manual_seed(config.seed)
    device: torch.device = torch.device("cuda")
    checkpoint_path: Path = LAB / "checkpoints" / f"{run_name}.pt"
    decoder, encoder, last_k = load_decoder(run_name=config.decoder_run, device=device)
    data: torch.Tensor = load_dataset_tensor().to(device)
    latents: torch.Tensor = encode_dataset(encoder=encoder, data=data, last_k=last_k) * config.latent_scale
    latent_shape: tuple[int, int, int] = tuple(latents.shape[1:])
    updates: int = 60 if smoke else config.updates
    eval_every: int = 30 if smoke else config.eval_every
    eval_count: int = 256 if smoke else data.shape[0]

    model: nn.Module = build_denoiser(config=config, latent_dim=latent_shape[0], grid=latent_shape[1]).to(device)
    ema_model: nn.Module = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion: LatentGaussianDiffusion = LatentGaussianDiffusion(
        timesteps=config.diffusion_steps,
        beta_start=config.beta_start,
        beta_end=config.beta_end,
    ).to(device)
    optimizer: torch.optim.Adam = torch.optim.Adam(params=model.parameters(), lr=config.lr)
    scaler: torch.amp.GradScaler = torch.amp.GradScaler("cuda", enabled=config.use_amp)
    use_repa: bool = config.repa_weight > 0

    parameters: int = sum(p.numel() for p in model.parameters())
    print(
        f"run {run_name} | {config.backbone} parameters {parameters:,} | latents {tuple(latents.shape)} "
        f"std {latents.std().item():.3f} | updates {updates}",
        flush=True,
    )
    print(f"config {json.dumps(asdict(config))}", flush=True)
    evaluations: list[dict[str, float]] = []
    history: list[dict[str, float]] = []
    start_time: float = time.time()
    noise_sum: float = 0.0
    repa_sum: float = 0.0
    window: int = 0

    for update in range(1, updates + 1):
        model.train()
        index: torch.Tensor = torch.randint(low=0, high=latents.shape[0], size=(config.batch_size,), device=device)
        clean: torch.Tensor = latents[index]
        timesteps: torch.Tensor = torch.randint(
            low=0,
            high=config.diffusion_steps,
            size=(config.batch_size,),
            device=device,
        )
        noise: torch.Tensor = torch.randn_like(input=clean)
        noisy: torch.Tensor = diffusion.q_sample(clean=clean, timesteps=timesteps, noise=noise)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.use_amp):
            output = model(noisy, timesteps)
        if use_repa:
            noise_loss: torch.Tensor = F.mse_loss(input=output[0].float(), target=noise)
            # Divided by the squared scale, so the weight means the same for every latent_scale.
            repa_loss: torch.Tensor = F.mse_loss(input=output[1].float(), target=clean) / config.latent_scale**2
            loss: torch.Tensor = noise_loss + config.repa_weight * repa_loss
            repa_sum += float(repa_loss.detach())
        else:
            noise_loss = F.mse_loss(input=output.float(), target=noise)
            loss = noise_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at update {update}")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=config.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            # The template's EMA warm-up.
            decay: float = min(config.ema_decay, (1.0 + update) / (10.0 + update))
            for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
                ema_parameter.lerp_(end=parameter, weight=1.0 - decay)
        noise_sum += float(noise_loss.detach())
        window += 1

        if update % 1600 == 0 or update == updates or (smoke and update % 30 == 0):
            record: dict[str, float] = {
                "update": update,
                "noise_mse": noise_sum / window,
                "repa_mse": repa_sum / window,
                "minutes": (time.time() - start_time) / 60,
            }
            history.append(record)
            line: str = (
                f"update {update:6d}/{updates} | noise MSE {record['noise_mse']:.5f} | "
                f"repa MSE {record['repa_mse']:.5f} | {record['minutes']:.1f} min"
            )
            noise_sum, repa_sum, window = 0.0, 0.0, 0
            if update % eval_every == 0 or update == updates:
                generated: torch.Tensor = generate_images(
                    model=ema_model,
                    diffusion=diffusion,
                    decoder=decoder,
                    count=eval_count,
                    latent_shape=latent_shape,
                    sampling_steps=config.sampling_steps,
                    seed=config.sample_seed,
                    batch_size=config.sample_batch,
                    use_amp=config.use_amp,
                    latent_scale=config.latent_scale,
                )
                value: float = fid(images=generated, device=device)
                evaluations.append({"update": update, "gfid": value})
                line += f" | gFID {value:.3f}"
                if not smoke:
                    save_image(
                        generated[:64].float() / 255.0,
                        LAB / "result" / f"{run_name}-samples.png",
                        nrow=8,
                        padding=2,
                    )
            print(line, flush=True)

    if not smoke:
        temporary: Path = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "ema_model": ema_model.state_dict(),
                "model": model.state_dict(),
                "config": asdict(config),
                "latent_shape": latent_shape,
                "history": history,
                "evaluations": evaluations,
            },
            temporary,
        )
        os.replace(temporary, checkpoint_path)
        result: dict = {
            "run": run_name,
            "config": asdict(config),
            "parameters": parameters,
            "updates": updates,
            "minutes": round((time.time() - start_time) / 60, 1),
            "gfid": evaluations[-1]["gfid"],
            "sampler": f"DDIM {config.sampling_steps} steps, eta 0, seed {config.sample_seed}, EMA weights",
            "evaluations": evaluations,
            "history": history,
        }
        (LAB / "result" / f"{run_name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"done in {(time.time() - start_time) / 60:.1f} min", flush=True)
    return checkpoint_path


def load_latent_model(
    run_name: str,
    device: torch.device,
) -> tuple[nn.Module, LatentGaussianDiffusion, Decoder, tuple[int, int, int], LatentConfig]:
    """EMA denoiser, diffusion, decoder, latent shape and config of a finished run."""
    state: dict = torch.load(LAB / "checkpoints" / f"{run_name}.pt", map_location=device, weights_only=False)
    values: dict = state["config"]
    values["unet_multipliers"] = tuple(values["unet_multipliers"])
    config: LatentConfig = LatentConfig(**values)
    decoder, _, _ = load_decoder(run_name=config.decoder_run, device=device)
    latent_shape: tuple[int, int, int] = tuple(state["latent_shape"])
    model: nn.Module = build_denoiser(config=config, latent_dim=latent_shape[0], grid=latent_shape[1])
    model.load_state_dict(state["ema_model"])
    model.requires_grad_(False)
    diffusion: LatentGaussianDiffusion = LatentGaussianDiffusion(
        timesteps=config.diffusion_steps,
        beta_start=config.beta_start,
        beta_end=config.beta_end,
    ).to(device)
    return model.eval().to(device), diffusion, decoder, latent_shape, config
