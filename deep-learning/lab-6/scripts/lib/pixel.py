"""Pixel-space DDPM with the template's denoisers: the same training step as the notebooks, as a script.

Used to tune what the final notebooks will run (width, training length, batch size, sampler).
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image

from lib.data import LAB, load_dataset_tensor, to_uint8, to_unit_range
from lib.fid import fid, inception
from lib.template_diffusion import GaussianDiffusion
from lib.template_dit import DenoisingDiT
from lib.template_unet import DenoisingUNet, SpatialAttention


# On a GPU shared with other people's services, cap this process (fraction of the card's memory) so that their
# headroom never depends on what cuDNN's benchmark mode or an evaluation batch tries to allocate.
if os.environ.get("LAB6_GPU_MEMORY_FRACTION") and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(fraction=float(os.environ["LAB6_GPU_MEMORY_FRACTION"]))


@dataclass
class PixelConfig:
    backbone: str = "unet"  # "unet" or "dit"
    # U-Net (template values)
    unet_base: int = 64
    unet_multipliers: tuple[int, ...] = (1, 2, 4, 4)
    # Levels (indices into unet_multipliers; level 2 is 16 x 16) whose residual blocks are each followed by
    # self-attention, in the encoder and in the decoder. The template has attention at the bottleneck only.
    unet_attention_levels: tuple[int, ...] = ()
    # DiT (template values)
    dit_patch: int = 4
    dit_hidden: int = 256
    dit_depth: int = 8
    dit_heads: int = 8
    dropout: float = 0.1
    # What the network outputs: "noise" (template), "clean" (the clean image) or "velocity"
    # (sqrt(alpha_bar) * noise - sqrt(1 - alpha_bar) * clean). The loss stays the noise MSE in every case: the
    # output is converted to a noise prediction first.
    prediction: str = "noise"
    # Diffusion (template values)
    diffusion_steps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    # "linear" is the template's schedule; "cosine" is the one of Nichol and Dhariwal (2021), see make_diffusion.
    schedule: str = "linear"
    # Optimisation (template values: batch 32, 51,200 updates = 200 epochs over 8,189 images)
    updates: int = 51200
    batch_size: int = 32
    # The batch is pushed through the network in this many equal parts and the gradients are added up before the
    # one optimizer step. Without batch statistics in the network this is the same update as one pass, with the
    # memory of a part.
    accumulate: int = 1
    lr: float = 1e-4
    warmup_updates: int = 0
    # "constant" (the template) or "cosine": after the warm-up the rate falls to zero along half a cosine.
    lr_schedule: str = "constant"
    ema_decay: float = 0.9999
    # Further EMA copies kept next to the main one (same warm-up), to compare decays within one training.
    # They are stored in the checkpoint and scored once at the end with `final_steps` DDIM steps.
    extra_ema_decays: tuple[float, ...] = ()
    # 1 keeps the extra copies on the GPU and updates them every step. A larger value keeps them on the CPU and
    # updates them every that many steps with the decay raised to that power (the same averaging horizon), for
    # models whose training already fills the GPU.
    extra_ema_every: int = 1
    final_steps: int = 250
    max_grad_norm: float = 1.0
    use_amp: bool = True
    seed: int = 0
    # Evaluation during training
    eval_every: int = 12800
    eval_count: int = 8189
    sampling_method: str = "ddim"
    sampling_steps: int = 100
    eta: float = 0.0
    sample_seed: int = 12345
    sample_batch: int = 512
    save_every: int = 6400


class ReparameterisedDenoiser(nn.Module):
    """A network that outputs the clean image or the velocity, wrapped so that it returns the predicted noise.

    With x_t = a * x_0 + s * noise (a = sqrt(alpha_bar_t), s = sqrt(1 - alpha_bar_t)):
    clean output x:     noise = (x_t - a * x) / s
    velocity output v:  noise = s * x_t + a * v      (v = a * noise - s * x_0)
    Training and sampling code see an ordinary noise-prediction model.
    """

    def __init__(self, network: nn.Module, prediction: str, diffusion: GaussianDiffusion) -> None:
        super().__init__()
        if prediction not in {"clean", "velocity"}:
            raise ValueError(prediction)
        self.network: nn.Module = network
        self.prediction: str = prediction
        self.register_buffer("signal_scale", diffusion.sqrt_alpha_bar.clone())
        self.register_buffer("noise_scale", diffusion.sqrt_one_minus_alpha_bar.clone())

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.network(x, timesteps).float()
        signal: torch.Tensor = self.signal_scale[timesteps].reshape(-1, 1, 1, 1)
        noise: torch.Tensor = self.noise_scale[timesteps].reshape(-1, 1, 1, 1)
        if self.prediction == "clean":
            return (x.float() - signal * output) / noise
        return noise * x.float() + signal * output


class ResidualAttentionBlock(nn.Module):
    """A template ResidualBlock followed by the template's SpatialAttention; called like the block it wraps."""

    def __init__(self, block: nn.Module, channels: int) -> None:
        super().__init__()
        self.block: nn.Module = block
        self.attention: SpatialAttention = SpatialAttention(channels=channels)

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        return self.attention(self.block(x, time_embedding))


def add_unet_attention(network: DenoisingUNet, levels: tuple[int, ...], widths: list[int]) -> None:
    """Follow both residual blocks of each listed level with self-attention, encoder and decoder."""
    for level in levels:
        decoder_blocks: nn.ModuleList = network.up_blocks[len(widths) - 1 - level]  # stored deepest level first
        for blocks in (network.down_blocks[level], decoder_blocks):
            for index in range(2):
                blocks[index] = ResidualAttentionBlock(block=blocks[index], channels=widths[level])


def learning_rate(config: PixelConfig, update: int, updates: int) -> float:
    """Learning rate of the one-based `update`: linear warm-up, then constant or half a cosine down to zero."""
    if update < config.warmup_updates:
        return config.lr * update / config.warmup_updates
    if config.lr_schedule == "constant":
        return config.lr
    if config.lr_schedule != "cosine":
        raise ValueError(config.lr_schedule)
    progress: float = (update - config.warmup_updates) / max(1, updates - config.warmup_updates)
    return config.lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def make_diffusion(config: PixelConfig) -> GaussianDiffusion:
    """The template's diffusion object; for the cosine schedule its buffers are replaced, the methods stay.

    Cosine: alpha_bar(t) = f(t + 1) / f(0) with f(s) = cos^2(((s / T + 0.008) / 1.008) * pi / 2) for the zero-based
    step t, and beta_t = 1 - alpha_bar(t) / alpha_bar(t - 1), clipped to 0.999.
    """
    diffusion: GaussianDiffusion = GaussianDiffusion(
        timesteps=config.diffusion_steps,
        beta_start=config.beta_start,
        beta_end=config.beta_end,
    )
    if config.schedule == "linear":
        return diffusion
    if config.schedule != "cosine":
        raise ValueError(config.schedule)
    steps: torch.Tensor = torch.arange(config.diffusion_steps + 1, dtype=torch.float64) / config.diffusion_steps
    curve: torch.Tensor = torch.cos((steps + 0.008) / 1.008 * math.pi / 2) ** 2
    betas: torch.Tensor = (1.0 - curve[1:] / curve[:-1]).clamp(max=0.999)
    alphas: torch.Tensor = 1.0 - betas
    alpha_bar: torch.Tensor = torch.cumprod(alphas, dim=0)
    previous: torch.Tensor = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])
    values: dict[str, torch.Tensor] = {
        "betas": betas,
        "alpha_bar": alpha_bar,
        "sqrt_alpha_bar": alpha_bar.sqrt(),
        "sqrt_one_minus_alpha_bar": (1.0 - alpha_bar).sqrt(),
        "posterior_variance": betas * (1.0 - previous) / (1.0 - alpha_bar),
        "posterior_coef1": betas * previous.sqrt() / (1.0 - alpha_bar),
        "posterior_coef2": (1.0 - previous) * alphas.sqrt() / (1.0 - alpha_bar),
    }
    for name, value in values.items():
        getattr(diffusion, name).copy_(value.float())
    return diffusion


def build_denoiser(config: PixelConfig) -> nn.Module:
    if config.backbone == "unet":
        network: nn.Module = DenoisingUNet(
            in_channels=3,
            base_channels=config.unet_base,
            channel_multipliers=tuple(config.unet_multipliers),
            dropout=config.dropout,
        )
        if config.unet_attention_levels:
            add_unet_attention(
                network=network,
                levels=tuple(config.unet_attention_levels),
                widths=[config.unet_base * value for value in config.unet_multipliers],
            )
    elif config.backbone == "dit":
        network = DenoisingDiT(
            in_channels=3,
            image_size=64,
            patch_size=config.dit_patch,
            hidden_size=config.dit_hidden,
            depth=config.dit_depth,
            num_heads=config.dit_heads,
            dropout=config.dropout,
        )
    else:
        raise ValueError(config.backbone)
    if config.prediction == "noise":
        return network
    return ReparameterisedDenoiser(
        network=network,
        prediction=config.prediction,
        diffusion=make_diffusion(config=config),
    )


@torch.inference_mode()
def generate_images(
    model: nn.Module,
    diffusion: GaussianDiffusion,
    count: int,
    method: str,
    sampling_steps: int,
    eta: float,
    seed: int,
    batch_size: int,
    use_amp: bool,
) -> torch.Tensor:
    """`count` uint8 images (N, 3, 64, 64) from the template's sampler, one generator for the whole set."""
    device: torch.device = diffusion.betas.device
    generator: torch.Generator = torch.Generator(device=device).manual_seed(seed)
    chunks: list[torch.Tensor] = []
    for start in range(0, count, batch_size):
        size: int = min(batch_size, count - start)
        images: torch.Tensor = diffusion.sample(
            model=model,
            shape=(size, 3, 64, 64),
            method=method,
            sampling_steps=sampling_steps,
            eta=eta,
            generator=generator,
            use_amp=use_amp,
        )
        chunks.append(to_uint8(images=images).cpu())
    return torch.cat(tensors=chunks, dim=0)


def train_pixel(config: PixelConfig, run_name: str, smoke: bool = False) -> Path:
    """Train (or resume) a pixel-space denoiser; checkpoint, result JSON and sample grid are named after the run."""
    device: torch.device = torch.device("cuda")
    if config.batch_size % config.accumulate != 0:
        raise ValueError("batch_size must be a multiple of accumulate")
    torch.manual_seed(config.seed)
    torch.backends.cudnn.benchmark = True
    checkpoint_path: Path = LAB / "checkpoints" / f"{run_name}{'-smoke' if smoke else ''}.pt"
    data: torch.Tensor = load_dataset_tensor().to(device)
    updates: int = 60 if smoke else config.updates
    eval_every: int = 30 if smoke else config.eval_every
    eval_count: int = 256 if smoke else config.eval_count

    model: nn.Module = build_denoiser(config=config).to(device)
    ema_model: nn.Module = copy.deepcopy(model).eval().requires_grad_(False)
    extra_emas: dict[float, nn.Module] = {
        decay: copy.deepcopy(model).eval().requires_grad_(False).to(
            device if config.extra_ema_every == 1 else torch.device("cpu")
        )
        for decay in config.extra_ema_decays
    }
    diffusion: GaussianDiffusion = make_diffusion(config=config).to(device)
    optimizer: torch.optim.Adam = torch.optim.Adam(params=model.parameters(), lr=config.lr)
    scaler: torch.amp.GradScaler = torch.amp.GradScaler("cuda", enabled=config.use_amp)
    evaluations: list[dict[str, float]] = []
    history: list[dict[str, float]] = []
    first_update: int = 1
    elapsed_before: float = 0.0
    if checkpoint_path.exists() and not smoke:
        # Loaded to the CPU and dropped after use: on the GPU the checkpoint would stay there next to the model.
        state: dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        ema_model.load_state_dict(state["ema_model"])
        for extra_decay, extra_model in extra_emas.items():
            stored: dict | None = state.get("extra_ema", {}).get(str(extra_decay))
            if stored is None:
                # A run continued from a checkpoint without this copy. A shorter average than the main one starts
                # from the raw weights, a longer one from the main EMA, which is the closer starting point.
                origin: str = "ema_model" if extra_decay > config.ema_decay else "model"
                print(f"EMA copy {extra_decay} starts from '{origin}' of update {state['update']}", flush=True)
                stored = state[origin]
            extra_model.load_state_dict(stored)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        evaluations, history = state["evaluations"], state["history"]
        first_update = state["update"] + 1
        elapsed_before = state["seconds"]
        print(f"resumed from update {state['update']}", flush=True)
        del state

    parameters: int = sum(p.numel() for p in model.parameters())
    print(f"run {run_name} | {config.backbone} parameters {parameters:,} | updates {updates}", flush=True)
    print(f"config {json.dumps(asdict(config))}", flush=True)
    start_time: float = time.time() - elapsed_before
    loss_sum: float = 0.0
    window: int = 0

    def save(update: int) -> None:
        temporary: Path = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "ema_model": ema_model.state_dict(),
                "extra_ema": {str(decay): extra.state_dict() for decay, extra in extra_emas.items()},
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": asdict(config),
                "update": update,
                "seconds": time.time() - start_time,
                "history": history,
                "evaluations": evaluations,
            },
            temporary,
        )
        os.replace(temporary, checkpoint_path)

    for update in range(first_update, updates + 1):
        model.train()
        if config.warmup_updates > 0 or config.lr_schedule != "constant":
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(config=config, update=update, updates=updates)
        index: torch.Tensor = torch.randint(low=0, high=data.shape[0], size=(config.batch_size,), device=device)
        clean: torch.Tensor = to_unit_range(images=data[index])
        flip: torch.Tensor = torch.rand(size=(config.batch_size, 1, 1, 1), device=device) < 0.5
        clean = torch.where(flip, clean.flip(dims=(3,)), clean)
        timesteps: torch.Tensor = torch.randint(
            low=0,
            high=config.diffusion_steps,
            size=(config.batch_size,),
            device=device,
        )
        noise: torch.Tensor = torch.randn_like(input=clean)
        noisy: torch.Tensor = diffusion.q_sample(clean=clean, timesteps=timesteps, noise=noise)
        optimizer.zero_grad(set_to_none=True)
        if config.accumulate == 1:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.use_amp):
                predicted_noise: torch.Tensor = model(noisy, timesteps)
            loss: torch.Tensor = F.mse_loss(input=predicted_noise.float(), target=noise)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at update {update}")
            scaler.scale(loss).backward()
        else:
            part_size: int = config.batch_size // config.accumulate
            loss = torch.zeros((), device=device)
            for part in range(config.accumulate):
                rows: slice = slice(part * part_size, (part + 1) * part_size)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.use_amp):
                    predicted_noise = model(noisy[rows], timesteps[rows])
                # Mean over the part, divided by the number of parts: the parts add up to the full-batch mean.
                part_loss: torch.Tensor = F.mse_loss(input=predicted_noise.float(), target=noise[rows]) / config.accumulate
                if not torch.isfinite(part_loss):
                    raise FloatingPointError(f"non-finite loss at update {update}")
                scaler.scale(part_loss).backward()
                loss = loss + part_loss.detach()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=config.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            # The template's EMA warm-up.
            decay: float = min(config.ema_decay, (1.0 + update) / (10.0 + update))
            for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
                ema_parameter.lerp_(end=parameter, weight=1.0 - decay)
            if extra_emas and update % config.extra_ema_every == 0:
                for extra_decay, extra_model in extra_emas.items():
                    decay = min(extra_decay, (1.0 + update) / (10.0 + update)) ** config.extra_ema_every
                    for ema_parameter, parameter in zip(extra_model.parameters(), model.parameters()):
                        ema_parameter.lerp_(end=parameter.to(ema_parameter.device), weight=1.0 - decay)
        loss_sum += float(loss.detach())
        window += 1

        if update % 1600 == 0 or update == updates or (smoke and update % 30 == 0):
            record: dict[str, float] = {
                "update": update,
                "noise_mse": loss_sum / window,
                "minutes": (time.time() - start_time) / 60,
            }
            history.append(record)
            line: str = f"update {update:6d}/{updates} | noise MSE {record['noise_mse']:.5f} | {record['minutes']:.1f} min"
            loss_sum, window = 0.0, 0
            if update % eval_every == 0 or update == updates:
                generated: torch.Tensor = generate_images(
                    model=ema_model,
                    diffusion=diffusion,
                    count=eval_count,
                    method=config.sampling_method,
                    sampling_steps=config.sampling_steps,
                    eta=config.eta,
                    seed=config.sample_seed,
                    batch_size=config.sample_batch,
                    use_amp=config.use_amp,
                )
                torch.cuda.empty_cache()  # the sampling cache would otherwise crowd out the Inception network
                value: float = fid(images=generated, device=device)
                # Give the GPU back before training goes on: a model that fills the card (width 192 on 24 GB)
                # otherwise runs out of memory on the first step after an evaluation.
                inception(device=torch.device("cpu"))
                torch.cuda.empty_cache()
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
        if not smoke and (update % config.save_every == 0 or update == updates):
            save(update=update)

    final_scores: dict[str, float] = {}
    if extra_emas:
        # One score per EMA decay, same noise, `final_steps` DDIM steps (the 100-step score ranks models badly).
        for name, candidate in [(str(config.ema_decay), ema_model)] + [(str(d), m) for d, m in extra_emas.items()]:
            candidate.to(device)
            generated = generate_images(
                model=candidate,
                diffusion=diffusion,
                count=eval_count,
                method="ddim",
                sampling_steps=4 if smoke else config.final_steps,
                eta=config.eta,
                seed=config.sample_seed,
                batch_size=config.sample_batch,
                use_amp=config.use_amp,
            )
            torch.cuda.empty_cache()
            final_scores[name] = fid(images=generated, device=device)
            if candidate is not ema_model and config.extra_ema_every != 1:
                candidate.to(torch.device("cpu"))
            print(f"final | EMA decay {name} | ddim {config.final_steps} steps, eta {config.eta} | gFID {final_scores[name]:.3f}", flush=True)
    if not smoke:
        result: dict = {
            "run": run_name,
            "config": asdict(config),
            "parameters": parameters,
            "updates": updates,
            "minutes": round((time.time() - start_time) / 60, 1),
            "gfid": evaluations[-1]["gfid"],
            "sampler": (
                f"{config.sampling_method} {config.sampling_steps} steps, eta {config.eta}, "
                f"seed {config.sample_seed}, EMA weights"
            ),
            "evaluations": evaluations,
            "final_scores": final_scores,
            "history": history,
        }
        (LAB / "result" / f"{run_name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"done in {(time.time() - start_time) / 60:.1f} min", flush=True)
    return checkpoint_path


def load_pixel_model(source: str, device: torch.device) -> tuple[nn.Module, GaussianDiffusion, bool]:
    """EMA denoiser and diffusion of a script run (its name, or NAME@DECAY for one of its extra EMA copies) or of a
    notebook export (path to *_EMA_weights.pth)."""
    if source.endswith(".pth"):
        state: dict = torch.load(source, map_location=device, weights_only=False)
        model_config: dict = dict(state["model_config"])
        is_unet: bool = "base_channels" in model_config
        if is_unet:
            model_config["channel_multipliers"] = tuple(model_config["channel_multipliers"])
        model: nn.Module = (DenoisingUNet if is_unet else DenoisingDiT)(**model_config)
        diffusion: GaussianDiffusion = GaussianDiffusion(**state["diffusion_config"]).to(device)
        use_amp: bool = True
    else:
        run_name, _, extra_decay = source.partition("@")
        state = torch.load(LAB / "checkpoints" / f"{run_name}.pt", map_location=device, weights_only=False)
        if extra_decay:
            state["ema_model"] = state["extra_ema"][extra_decay]
        values: dict = state["config"]
        values["unet_multipliers"] = tuple(values["unet_multipliers"])
        values["unet_attention_levels"] = tuple(values.get("unet_attention_levels", ()))
        values["extra_ema_decays"] = tuple(values.get("extra_ema_decays", ()))
        config: PixelConfig = PixelConfig(**values)
        model = build_denoiser(config=config)
        diffusion = make_diffusion(config=config).to(device)
        use_amp = config.use_amp
    model.load_state_dict(state["ema_model"])
    model.requires_grad_(False)
    return model.eval().to(device), diffusion, use_amp
