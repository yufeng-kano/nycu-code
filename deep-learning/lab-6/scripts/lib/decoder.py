"""The RAE decoder: latent (192 x 8 x 8) -> image (3 x 64 x 64), trained while the encoder stays frozen.

Nothing here uses pretrained weights. The perceptual loss and the discriminator backbone are our own encoder.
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

from lib.data import LAB, load_dataset_tensor, to_uint8, to_unit_range
from lib.dino import cosine_schedule, load_encoder
from lib.fid import features, fid_from_features, real_features
from lib.vit import Block, VisionEncoder


@dataclass
class DecoderConfig:
    encoder_run: str = "001-dino-vit"
    last_k: int = 4
    # Learned compression of the latent to this many channels per token, trained with the decoder. 0 keeps all.
    latent_channels: int = 0
    # Decoder
    width: int = 384
    depth: int = 8
    heads: int = 6
    # Losses
    perceptual_weight: float = 1.0
    perceptual_layers: tuple[int, ...] = (3, 6, 9, 12)
    gan_weight: float = 0.0  # 0 disables the discriminator entirely
    gan_start_epoch: int = 100
    discriminator_warmup_epochs: int = 1  # the discriminator trains alone for this long before gan_start_epoch
    gan_scale_max: float = 1e4  # upper bound of the adaptive weight
    init_run: str = ""  # start from the decoder of this finished run instead of from scratch
    discriminator_layers: tuple[int, ...] = (3, 6, 9, 12)
    discriminator_width: int = 256
    noise_tau: float = 0.8
    # Optimisation
    epochs: int = 300
    batch_size: int = 128
    lr: float = 2e-4
    min_lr: float = 2e-5
    warmup_epochs: int = 5
    betas: tuple[float, float] = (0.5, 0.9)
    ema_decay: float = 0.999
    seed: int = 0
    eval_every: int = 50


class Decoder(nn.Module):
    """ViT decoder: one token per latent position, each token painted as a patch of pixels."""

    def __init__(
        self,
        latent_dim: int = 192,
        grid_size: int = 8,
        patch_size: int = 8,
        width: int = 384,
        depth: int = 8,
        heads: int = 6,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.grid_size: int = grid_size
        self.patch_size: int = patch_size
        self.input_projection: nn.Linear = nn.Linear(in_features=latent_dim, out_features=width)
        self.position_embedding: nn.Parameter = nn.Parameter(torch.zeros(1, grid_size**2, width))
        self.blocks: nn.ModuleList = nn.ModuleList(
            modules=[Block(width=width, heads=heads, mlp_ratio=mlp_ratio, drop_path=0.0) for _ in range(depth)],
        )
        self.norm: nn.LayerNorm = nn.LayerNorm(normalized_shape=width, eps=1e-6)
        self.output_projection: nn.Linear = nn.Linear(in_features=width, out_features=3 * patch_size**2)
        nn.init.trunc_normal_(tensor=self.position_embedding, std=0.02)
        self.apply(VisionEncoder._init_weights)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        batch: int = latent.shape[0]
        grid: int = self.grid_size
        patch: int = self.patch_size
        tokens: torch.Tensor = self.input_projection(latent.flatten(start_dim=2).transpose(1, 2))
        tokens = tokens + self.position_embedding
        for block in self.blocks:
            tokens = block(tokens)
        pixels: torch.Tensor = self.output_projection(self.norm(tokens))
        # (B, grid row, grid column, pixel row, pixel column, 3) -> (B, 3, H, W)
        pixels = pixels.reshape(batch, grid, grid, patch, patch, 3).permute(dims=(0, 5, 1, 3, 2, 4))
        return pixels.reshape(batch, 3, grid * patch, grid * patch)


class Bottleneck(nn.Module):
    """A linear map from the encoder latent to a few channels per token, standardised per channel.

    It is trained together with the decoder; afterwards it is frozen and counts as part of the encoder.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.projection: nn.Conv2d = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1)
        self.norm: nn.BatchNorm2d = nn.BatchNorm2d(num_features=out_channels, affine=False)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.norm(self.projection(latent))

    @torch.no_grad()
    def calibrate(self, latents: torch.Tensor) -> None:
        """Set the normalisation statistics to the exact ones of `latents` (the whole dataset)."""
        projected: torch.Tensor = torch.cat(
            tensors=[self.projection(latents[start : start + 1024]) for start in range(0, latents.shape[0], 1024)],
            dim=0,
        )
        self.norm.running_mean.copy_(projected.mean(dim=(0, 2, 3)))
        self.norm.running_var.copy_(projected.var(dim=(0, 2, 3)))


class CompressedEncoder(nn.Module):
    """The frozen encoder followed by a frozen bottleneck, with the encoder's interface."""

    def __init__(self, encoder: VisionEncoder, bottleneck: Bottleneck) -> None:
        super().__init__()
        self.encoder: VisionEncoder = encoder
        self.bottleneck: Bottleneck = bottleneck
        self.width: int = bottleneck.projection.out_channels
        self.grid_size: int = encoder.grid_size
        self.patch_size: int = encoder.patch_size

    def hidden_states(self, images: torch.Tensor) -> list[torch.Tensor]:
        return self.encoder.hidden_states(images=images)

    def latent(self, images: torch.Tensor, last_k: int) -> torch.Tensor:
        return self.bottleneck(self.encoder.latent(images=images, last_k=last_k))


class Discriminator(nn.Module):
    """Small convolutional heads on patch tokens of the frozen encoder; one 8 x 8 logit map per chosen layer."""

    def __init__(self, layers: tuple[int, ...], token_dim: int, width: int) -> None:
        super().__init__()
        self.layers: tuple[int, ...] = layers
        spectral = nn.utils.parametrizations.spectral_norm
        self.heads: nn.ModuleList = nn.ModuleList(
            modules=[
                nn.Sequential(
                    spectral(nn.Conv2d(in_channels=token_dim, out_channels=width, kernel_size=3, padding=1)),
                    nn.LeakyReLU(negative_slope=0.2),
                    spectral(nn.Conv2d(in_channels=width, out_channels=width, kernel_size=3, padding=1)),
                    nn.LeakyReLU(negative_slope=0.2),
                    spectral(nn.Conv2d(in_channels=width, out_channels=1, kernel_size=1)),
                )
                for _ in layers
            ],
        )

    def forward(self, states: list[torch.Tensor]) -> torch.Tensor:
        """`states` are the encoder's hidden states; returns all logits concatenated, (B, layers * G * G)."""
        logits: list[torch.Tensor] = []
        for head, layer in zip(self.heads, self.layers):
            tokens: torch.Tensor = states[layer - 1][:, 1:]
            grid: int = int(math.sqrt(tokens.shape[1]))
            feature_map: torch.Tensor = F.layer_norm(input=tokens, normalized_shape=(tokens.shape[-1],))
            feature_map = feature_map.transpose(1, 2).reshape(tokens.shape[0], -1, grid, grid)
            logits.append(head(feature_map).flatten(start_dim=1))
        return torch.cat(tensors=logits, dim=1)


def diff_augment(images: torch.Tensor) -> torch.Tensor:
    """Differentiable augmentation for the discriminator input: colour, translation and cutout, per image."""
    batch, _, height, width = images.shape
    device: torch.device = images.device
    out: torch.Tensor = images + (torch.rand(batch, 1, 1, 1, device=device) - 0.5)
    mean: torch.Tensor = out.mean(dim=1, keepdim=True)
    out = (out - mean) * (torch.rand(batch, 1, 1, 1, device=device) * 2) + mean
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    out = (out - mean) * (torch.rand(batch, 1, 1, 1, device=device) + 0.5) + mean

    shift: int = height // 8
    shift_x: torch.Tensor = torch.randint(low=-shift, high=shift + 1, size=(batch,), device=device)
    shift_y: torch.Tensor = torch.randint(low=-shift, high=shift + 1, size=(batch,), device=device)
    theta: torch.Tensor = torch.zeros(batch, 2, 3, device=device)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = shift_x.float() * 2 / width
    theta[:, 1, 2] = shift_y.float() * 2 / height
    grid: torch.Tensor = F.affine_grid(theta=theta, size=list(out.shape), align_corners=False)
    out = F.grid_sample(input=out, grid=grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    cut: int = height // 2
    top: torch.Tensor = torch.randint(low=0, high=height - cut + 1, size=(batch, 1, 1), device=device)
    left: torch.Tensor = torch.randint(low=0, high=width - cut + 1, size=(batch, 1, 1), device=device)
    rows: torch.Tensor = torch.arange(height, device=device).reshape(1, height, 1)
    columns: torch.Tensor = torch.arange(width, device=device).reshape(1, 1, width)
    hole: torch.Tensor = (rows >= top) & (rows < top + cut) & (columns >= left) & (columns < left + cut)
    return out * (~hole).unsqueeze(dim=1).to(out.dtype)


def perceptual_loss(
    reconstructed_states: list[torch.Tensor],
    target_states: list[torch.Tensor],
    layers: tuple[int, ...],
) -> torch.Tensor:
    """Mean squared distance between layer-normalised encoder features of the reconstruction and of the real image."""
    total: torch.Tensor = reconstructed_states[0].new_zeros(size=())
    for layer in layers:
        width: int = target_states[layer - 1].shape[-1]
        total = total + F.mse_loss(
            input=F.layer_norm(input=reconstructed_states[layer - 1], normalized_shape=(width,)),
            target=F.layer_norm(input=target_states[layer - 1], normalized_shape=(width,)),
        )
    return total / len(layers)


def latent_from_states(states: list[torch.Tensor], last_k: int) -> torch.Tensor:
    """Same definition as VisionEncoder.latent, from hidden states that are already computed."""
    summed: torch.Tensor = torch.stack(tensors=states[-last_k:], dim=0).sum(dim=0)[:, 1:]
    width: int = summed.shape[-1]
    grid: int = int(math.sqrt(summed.shape[1]))
    normed: torch.Tensor = F.layer_norm(input=summed, normalized_shape=(width,))
    return normed.transpose(1, 2).reshape(summed.shape[0], width, grid, grid)


@torch.no_grad()
def evaluate_reconstruction(
    decoder: Decoder,
    encoder: VisionEncoder | CompressedEncoder,
    data: torch.Tensor,
    last_k: int,
    device: torch.device,
) -> dict[str, float]:
    """rFID and PSNR of clean-latent reconstructions of all images (uint8 `data` on the GPU)."""
    decoder.eval()
    outputs: list[torch.Tensor] = []
    squared_error: float = 0.0
    for start in range(0, data.shape[0], 512):
        batch: torch.Tensor = data[start : start + 512]
        reconstruction: torch.Tensor = to_uint8(
            images=decoder(encoder.latent(images=to_unit_range(images=batch), last_k=last_k)),
        )
        squared_error += float(((reconstruction.float() - batch.float()) ** 2).sum())
        outputs.append(reconstruction)
    reconstructed: torch.Tensor = torch.cat(tensors=outputs, dim=0)
    mse: float = squared_error / reconstructed.numel()
    return {
        "rfid": fid_from_features(
            feature_array=features(images=reconstructed, device=device),
            reference=real_features(device=device),
        ),
        "psnr": 10 * math.log10(255.0**2 / mse),
    }


def train_decoder(config: DecoderConfig, run_name: str, smoke: bool = False) -> Path:
    torch.manual_seed(config.seed)
    device: torch.device = torch.device("cuda")
    # A smoke run saves under its own name, so the next stage can be smoke-tested against it.
    checkpoint_path: Path = LAB / "checkpoints" / f"{run_name}{'-smoke' if smoke else ''}.pt"
    encoder: VisionEncoder = load_encoder(run_name=config.encoder_run, device=device)
    data: torch.Tensor = load_dataset_tensor().to(device)
    if smoke:
        data = data[:512]
    epochs: int = 4 if smoke else config.epochs
    gan_start: int = 2 if smoke else config.gan_start_epoch
    steps_per_epoch: int = data.shape[0] // config.batch_size
    total_steps: int = epochs * steps_per_epoch
    use_gan: bool = config.gan_weight > 0

    bottleneck: Bottleneck | None = None
    ema_bottleneck: Bottleneck | None = None
    evaluation_encoder: VisionEncoder | CompressedEncoder = encoder
    if config.latent_channels > 0:
        assert not config.init_run, "init_run is not supported together with a bottleneck"
        bottleneck = Bottleneck(in_channels=encoder.width, out_channels=config.latent_channels).to(device)
        ema_bottleneck = copy.deepcopy(bottleneck).eval().requires_grad_(False)
        evaluation_encoder = CompressedEncoder(encoder=encoder, bottleneck=ema_bottleneck)
    decoder: Decoder = Decoder(
        latent_dim=config.latent_channels or encoder.width,
        grid_size=encoder.grid_size,
        patch_size=encoder.patch_size,
        width=config.width,
        depth=config.depth,
        heads=config.heads,
    ).to(device)
    if config.init_run:
        initial: dict = torch.load(LAB / "checkpoints" / f"{config.init_run}.pt", map_location=device, weights_only=False)
        decoder.load_state_dict(initial["decoder_online"])
    ema_decoder: Decoder = copy.deepcopy(decoder).eval().requires_grad_(False)
    if config.init_run:
        ema_decoder.load_state_dict(initial["decoder"])
    trainable: list[nn.Parameter] = list(decoder.parameters())
    if bottleneck is not None:
        trainable += list(bottleneck.parameters())
    optimizer: torch.optim.Adam = torch.optim.Adam(params=trainable, lr=config.lr, betas=config.betas)
    discriminator: Discriminator | None = None
    discriminator_optimizer: torch.optim.Adam | None = None
    if use_gan:
        discriminator = Discriminator(
            layers=config.discriminator_layers,
            token_dim=encoder.width,
            width=config.discriminator_width,
        ).to(device)
        discriminator_optimizer = torch.optim.Adam(
            params=discriminator.parameters(),
            lr=config.lr,
            betas=config.betas,
        )

    parameters: int = sum(p.numel() for p in decoder.parameters())
    print(f"run {run_name} | decoder parameters {parameters:,} | steps/epoch {steps_per_epoch} | epochs {epochs}", flush=True)
    print(f"config {json.dumps(asdict(config))}", flush=True)
    history: list[dict[str, float]] = []
    evaluations: list[dict[str, float]] = []
    start_time: float = time.time()
    last_layer: nn.Parameter = decoder.output_projection.weight

    for epoch in range(epochs):
        decoder.train()
        if bottleneck is not None:
            bottleneck.train()
        gan_on: bool = use_gan and epoch >= gan_start
        order: torch.Tensor = torch.randperm(data.shape[0], device=device)
        sums: dict[str, float] = {
            "l1": 0.0,
            "perceptual": 0.0,
            "generator": 0.0,
            "discriminator": 0.0,
            "gan_scale": 0.0,
            "real_logit": 0.0,
            "fake_logit": 0.0,
        }
        for index in range(steps_per_epoch):
            step: int = epoch * steps_per_epoch + index
            warmup_steps: int = config.warmup_epochs * steps_per_epoch
            lr: float = (
                config.lr * (step + 1) / warmup_steps
                if step < warmup_steps
                else cosine_schedule(
                    start=config.lr,
                    end=config.min_lr,
                    step=step - warmup_steps,
                    total=max(total_steps - warmup_steps, 1),
                )
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            images: torch.Tensor = to_unit_range(images=data[order[index * config.batch_size : (index + 1) * config.batch_size]])
            flip: torch.Tensor = torch.rand(images.shape[0], device=device) < 0.5
            images = torch.where(flip[:, None, None, None], images.flip(dims=(3,)), images)
            with torch.no_grad():
                target_states: list[torch.Tensor] = encoder.hidden_states(images=images)
                latent: torch.Tensor = latent_from_states(states=target_states, last_k=config.last_k)
                sigma: torch.Tensor = (torch.randn(images.shape[0], 1, 1, 1, device=device) * config.noise_tau).abs()
            if bottleneck is not None:
                latent = bottleneck(latent)
            noisy_latent: torch.Tensor = latent + sigma * torch.randn_like(input=latent)

            reconstruction: torch.Tensor = decoder(noisy_latent)
            reconstructed_states: list[torch.Tensor] = encoder.hidden_states(images=reconstruction)
            l1: torch.Tensor = F.l1_loss(input=reconstruction, target=images)
            perceptual: torch.Tensor = perceptual_loss(
                reconstructed_states=reconstructed_states,
                target_states=target_states,
                layers=config.perceptual_layers,
            )
            reconstruction_loss: torch.Tensor = l1 + config.perceptual_weight * perceptual
            loss: torch.Tensor = reconstruction_loss

            if gan_on:
                assert discriminator is not None and discriminator_optimizer is not None
                fake_logits: torch.Tensor = discriminator(encoder.hidden_states(images=diff_augment(images=reconstruction)))
                generator_loss: torch.Tensor = -fake_logits.mean()
                # VQGAN's adaptive weight: balance the two gradients at the decoder's last layer.
                reconstruction_grad: torch.Tensor = torch.autograd.grad(
                    outputs=reconstruction_loss,
                    inputs=last_layer,
                    retain_graph=True,
                )[0]
                generator_grad: torch.Tensor = torch.autograd.grad(
                    outputs=generator_loss,
                    inputs=last_layer,
                    retain_graph=True,
                )[0]
                gan_scale: torch.Tensor = (reconstruction_grad.norm() / (generator_grad.norm() + 1e-4)).clamp(max=config.gan_scale_max).detach()
                loss = loss + config.gan_weight * gan_scale * generator_loss
                sums["generator"] += float(generator_loss.detach())
                sums["gan_scale"] += float(gan_scale)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for ema_parameter, parameter in zip(ema_decoder.parameters(), decoder.parameters()):
                    ema_parameter.lerp_(end=parameter, weight=1.0 - config.ema_decay)
                if bottleneck is not None and ema_bottleneck is not None:
                    for ema_parameter, parameter in zip(ema_bottleneck.parameters(), bottleneck.parameters()):
                        ema_parameter.lerp_(end=parameter, weight=1.0 - config.ema_decay)
                    for ema_buffer, buffer in zip(ema_bottleneck.buffers(), bottleneck.buffers()):
                        ema_buffer.copy_(buffer)

            if use_gan and epoch >= gan_start - config.discriminator_warmup_epochs:
                # The discriminator starts before the adversarial term, so its first signal is not random.
                assert discriminator is not None and discriminator_optimizer is not None
                for group in discriminator_optimizer.param_groups:
                    group["lr"] = lr
                with torch.no_grad():
                    real_states: list[torch.Tensor] = encoder.hidden_states(images=diff_augment(images=images))
                    fake_states: list[torch.Tensor] = encoder.hidden_states(images=diff_augment(images=reconstruction.detach()))
                real_logits: torch.Tensor = discriminator(real_states)
                fake_logits_detached: torch.Tensor = discriminator(fake_states)
                discriminator_loss: torch.Tensor = (
                    F.relu(input=1.0 - real_logits).mean() + F.relu(input=1.0 + fake_logits_detached).mean()
                )
                sums["real_logit"] += float(real_logits.detach().mean())
                sums["fake_logit"] += float(fake_logits_detached.detach().mean())
                discriminator_optimizer.zero_grad(set_to_none=True)
                discriminator_loss.backward()
                discriminator_optimizer.step()
                sums["discriminator"] += float(discriminator_loss.detach())

            sums["l1"] += float(l1.detach())
            sums["perceptual"] += float(perceptual.detach())

        record: dict[str, float] = {"epoch": epoch + 1, **{key: value / steps_per_epoch for key, value in sums.items()}}
        history.append(record)
        line: str = (
            f"epoch {epoch + 1:4d}/{epochs} | l1 {record['l1']:.4f} | perceptual {record['perceptual']:.4f} | "
            f"generator {record['generator']:.4f} | discriminator {record['discriminator']:.4f} | "
            f"logits real {record['real_logit']:+.3f} fake {record['fake_logit']:+.3f} | "
            f"gan scale {record['gan_scale']:.3f} | lr {lr:.2e} | {(time.time() - start_time) / 60:.1f} min"
        )
        evaluate_now: bool = (epoch + 1) % config.eval_every == 0 or epoch + 1 == epochs
        if evaluate_now:
            if ema_bottleneck is not None and epoch + 1 == epochs:
                # Final statistics: exact per-channel mean and variance over the whole dataset and its flips.
                with torch.no_grad():
                    ema_bottleneck.calibrate(
                        latents=torch.cat(
                            tensors=[
                                encoder.latent(
                                    images=to_unit_range(images=data[start : start + 512]).flip(dims=(3,))
                                    if flipped
                                    else to_unit_range(images=data[start : start + 512]),
                                    last_k=config.last_k,
                                )
                                for flipped in (False, True)
                                for start in range(0, data.shape[0], 512)
                            ],
                            dim=0,
                        ),
                    )
            metrics: dict[str, float] = evaluate_reconstruction(
                decoder=ema_decoder,
                encoder=evaluation_encoder,
                data=data,
                last_k=config.last_k,
                device=device,
            )
            evaluations.append({"epoch": epoch + 1, **metrics})
            line += f" | rFID {metrics['rfid']:.3f} | PSNR {metrics['psnr']:.2f}"
        if evaluate_now or (epoch + 1) % 10 == 0 or epoch < 3:
            print(line, flush=True)

    temporary: Path = checkpoint_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "decoder": ema_decoder.state_dict(),
            "decoder_online": decoder.state_dict(),
            "bottleneck": ema_bottleneck.state_dict() if ema_bottleneck is not None else None,
            "discriminator": discriminator.state_dict() if discriminator is not None else None,
            "config": asdict(config),
            "history": history,
            "evaluations": evaluations,
        },
        temporary,
    )
    os.replace(temporary, checkpoint_path)
    if not smoke:
        result: dict = {
            "run": run_name,
            "config": asdict(config),
            "decoder_parameters": parameters,
            "epochs": epochs,
            "updates": total_steps,
            "minutes": round((time.time() - start_time) / 60, 1),
            "rfid": evaluations[-1]["rfid"],
            "psnr": evaluations[-1]["psnr"],
            "evaluations": evaluations,
            "history": history,
        }
        (LAB / "result" / f"{run_name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"done in {(time.time() - start_time) / 60:.1f} min", flush=True)
    return checkpoint_path


def load_decoder(run_name: str, device: torch.device) -> tuple[Decoder, VisionEncoder | CompressedEncoder, int]:
    """The EMA decoder of a finished run with its frozen encoder (bottleneck included, if any) and its last_k."""
    state: dict = torch.load(LAB / "checkpoints" / f"{run_name}.pt", map_location=device, weights_only=False)
    config: dict = state["config"]
    encoder: VisionEncoder | CompressedEncoder = load_encoder(run_name=config["encoder_run"], device=device)
    if config.get("latent_channels", 0) > 0:
        bottleneck: Bottleneck = Bottleneck(in_channels=encoder.width, out_channels=config["latent_channels"])
        bottleneck.load_state_dict(state["bottleneck"])
        bottleneck.requires_grad_(False)
        encoder = CompressedEncoder(encoder=encoder, bottleneck=bottleneck).eval().to(device)
    decoder: Decoder = Decoder(
        latent_dim=encoder.width,
        grid_size=encoder.grid_size,
        patch_size=encoder.patch_size,
        width=config["width"],
        depth=config["depth"],
        heads=config["heads"],
    )
    decoder.load_state_dict(state["decoder"])
    decoder.requires_grad_(False)
    return decoder.eval().to(device), encoder, config["last_k"]
