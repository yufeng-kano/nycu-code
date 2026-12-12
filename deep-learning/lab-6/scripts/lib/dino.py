"""DINO (self-distillation with no labels) for the encoder, trained from scratch on the course images only."""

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

from lib.augment import color_jitter, gaussian_blur, random_grayscale, random_resized_crop, solarize
from lib.data import LAB, load_dataset_tensor
from lib.vit import VisionEncoder


@dataclass
class DinoConfig:
    # Encoder
    patch_size: int = 8
    width: int = 192
    depth: int = 12
    heads: int = 3
    drop_path: float = 0.1
    # DINO head
    head_hidden: int = 2048
    head_bottleneck: int = 256
    prototypes: int = 4096
    # Multi-crop
    global_scale: tuple[float, float] = (0.4, 1.0)
    local_scale: tuple[float, float] = (0.1, 0.4)
    local_size: int = 32
    local_crops: int = 6
    # Loss
    student_temp: float = 0.1
    teacher_temp_start: float = 0.04
    teacher_temp_end: float = 0.07
    teacher_temp_warmup_epochs: int = 30
    center_momentum: float = 0.9
    # Optimisation
    epochs: int = 800
    batch_size: int = 256
    lr: float = 5e-4
    min_lr: float = 1e-6
    warmup_epochs: int = 10
    weight_decay_start: float = 0.04
    weight_decay_end: float = 0.4
    teacher_momentum: float = 0.996
    clip_grad: float = 3.0
    freeze_last_layer_epochs: int = 1
    use_amp: bool = True
    seed: int = 0
    checkpoint_every: int = 25


class DinoHead(nn.Module):
    """MLP -> L2-normalised bottleneck -> weight-normalised prototypes."""

    def __init__(self, width: int, hidden: int, bottleneck: int, prototypes: int) -> None:
        super().__init__()
        self.mlp: nn.Sequential = nn.Sequential(
            nn.Linear(in_features=width, out_features=hidden),
            nn.GELU(),
            nn.Linear(in_features=hidden, out_features=hidden),
            nn.GELU(),
            nn.Linear(in_features=hidden, out_features=bottleneck),
        )
        self.last_layer: nn.Module = nn.utils.parametrizations.weight_norm(
            nn.Linear(in_features=bottleneck, out_features=prototypes, bias=False),
        )
        self.last_layer.parametrizations.weight.original0.data.fill_(1.0)
        self.last_layer.parametrizations.weight.original0.requires_grad = False
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(tensor=module.weight, std=0.02)
                nn.init.zeros_(tensor=module.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.last_layer(F.normalize(input=self.mlp(features), dim=-1))


def cosine_schedule(start: float, end: float, step: int, total: int) -> float:
    return end + 0.5 * (start - end) * (1 + math.cos(math.pi * min(step, total) / total))


def make_views(images: torch.Tensor, config: DinoConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Two global views (2B, 3, 64, 64) and the local views (local_crops * B, 3, local_size, local_size) in [-1, 1].

    `images` are uint8 (B, 3, 64, 64) on the GPU.
    """
    unit: torch.Tensor = images.float() / 255.0
    size: int = images.shape[-1]

    def colour(view: torch.Tensor) -> torch.Tensor:
        return random_grayscale(images=color_jitter(images=view))

    first: torch.Tensor = gaussian_blur(
        images=colour(random_resized_crop(images=unit, out_size=size, scale=config.global_scale)),
        p=1.0,
    )
    second: torch.Tensor = solarize(
        images=gaussian_blur(
            images=colour(random_resized_crop(images=unit, out_size=size, scale=config.global_scale)),
            p=0.1,
        ),
    )
    local_views: list[torch.Tensor] = [
        gaussian_blur(
            images=colour(random_resized_crop(images=unit, out_size=config.local_size, scale=config.local_scale)),
            p=0.5,
        )
        for _ in range(config.local_crops)
    ]
    global_views: torch.Tensor = torch.cat(tensors=[first, second], dim=0)
    return global_views * 2 - 1, torch.cat(tensors=local_views, dim=0) * 2 - 1


def dino_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    center: torch.Tensor,
    views: int,
    student_temp: float,
    teacher_temp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy between the two teacher views and every different student view.

    student_logits is (views * B, P) with the two global views first; teacher_logits is (2 * B, P).
    Returns the loss and the mean entropy of the teacher's sharpened distribution (a collapse monitor).
    """
    student: list[torch.Tensor] = (student_logits.float() / student_temp).log_softmax(dim=-1).chunk(chunks=views)
    teacher_probs: torch.Tensor = ((teacher_logits.float() - center) / teacher_temp).softmax(dim=-1)
    teacher: list[torch.Tensor] = teacher_probs.chunk(chunks=2)
    total: torch.Tensor = student_logits.new_zeros(size=())
    terms: int = 0
    for teacher_index, target in enumerate(teacher):
        for student_index, log_probs in enumerate(student):
            if student_index == teacher_index:
                continue
            total = total + (-target * log_probs).sum(dim=-1).mean()
            terms += 1
    entropy: torch.Tensor = -(teacher_probs * teacher_probs.clamp(min=1e-12).log()).sum(dim=-1).mean()
    return total / terms, entropy


def train_dino(config: DinoConfig, run_name: str, smoke: bool = False) -> Path:
    """Train the encoder; returns the checkpoint path. The teacher's weights are the encoder that gets used."""
    torch.manual_seed(config.seed)
    device: torch.device = torch.device("cuda")
    # A smoke run saves under its own name, so later stages can be smoke-tested against it.
    checkpoint_path: Path = LAB / "checkpoints" / f"{run_name}{'-smoke' if smoke else ''}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    data: torch.Tensor = load_dataset_tensor().to(device)
    if smoke:
        data = data[:512]
    steps_per_epoch: int = data.shape[0] // config.batch_size
    epochs: int = 2 if smoke else config.epochs
    total_steps: int = epochs * steps_per_epoch

    def build_encoder(drop_path: float) -> VisionEncoder:
        return VisionEncoder(
            image_size=data.shape[-1],
            patch_size=config.patch_size,
            width=config.width,
            depth=config.depth,
            heads=config.heads,
            drop_path=drop_path,
        )

    def build_head() -> DinoHead:
        return DinoHead(
            width=config.width,
            hidden=config.head_hidden,
            bottleneck=config.head_bottleneck,
            prototypes=config.prototypes,
        )

    student: nn.ModuleDict = nn.ModuleDict({"encoder": build_encoder(drop_path=config.drop_path), "head": build_head()})
    teacher: nn.ModuleDict = nn.ModuleDict({"encoder": build_encoder(drop_path=0.0), "head": build_head()})
    student.to(device)
    teacher.to(device)
    teacher.load_state_dict(student.state_dict())
    teacher.requires_grad_(False)
    teacher.eval()

    decay: list[nn.Parameter] = [p for p in student.parameters() if p.requires_grad and p.ndim > 1]
    no_decay: list[nn.Parameter] = [p for p in student.parameters() if p.requires_grad and p.ndim <= 1]
    optimizer: torch.optim.AdamW = torch.optim.AdamW(
        params=[{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=config.lr,
    )
    scaler: torch.amp.GradScaler = torch.amp.GradScaler("cuda", enabled=config.use_amp)
    center: torch.Tensor = torch.zeros(1, config.prototypes, device=device)
    start_epoch: int = 0
    history: list[dict[str, float]] = []

    if checkpoint_path.exists() and not smoke:
        state: dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
        student.load_state_dict(state["student"])
        teacher.load_state_dict(state["teacher"])
        optimizer.load_state_dict(state["optimizer"])
        center = state["center"]
        start_epoch = state["epoch"]
        history = state["history"]
        print(f"resumed from epoch {start_epoch}", flush=True)

    parameters: int = sum(p.numel() for p in student["encoder"].parameters())
    print(f"run {run_name} | encoder parameters {parameters:,} | steps/epoch {steps_per_epoch} | epochs {epochs}", flush=True)
    print(f"config {json.dumps(asdict(config))}", flush=True)
    start_time: float = time.time()
    views: int = 2 + config.local_crops

    for epoch in range(start_epoch, epochs):
        student.train()
        order: torch.Tensor = torch.randperm(data.shape[0], device=device)
        loss_sum: float = 0.0
        entropy_sum: float = 0.0
        teacher_temp: float = config.teacher_temp_start + (config.teacher_temp_end - config.teacher_temp_start) * min(
            1.0, epoch / max(config.teacher_temp_warmup_epochs, 1)
        )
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
            weight_decay: float = cosine_schedule(
                start=config.weight_decay_start,
                end=config.weight_decay_end,
                step=step,
                total=total_steps,
            )
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[0]["weight_decay"] = weight_decay
            optimizer.param_groups[1]["lr"] = lr

            batch: torch.Tensor = data[order[index * config.batch_size : (index + 1) * config.batch_size]]
            with torch.no_grad():
                global_views, local_views = make_views(images=batch, config=config)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.use_amp):
                with torch.no_grad():
                    teacher_logits: torch.Tensor = teacher["head"](teacher["encoder"](global_views))
                student_logits: torch.Tensor = torch.cat(
                    tensors=[
                        student["head"](student["encoder"](global_views)),
                        student["head"](student["encoder"](local_views)),
                    ],
                    dim=0,
                )
            loss, entropy = dino_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                center=center,
                views=views,
                student_temp=config.student_temp,
                teacher_temp=teacher_temp,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite DINO loss at epoch {epoch + 1}, step {index}")

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(parameters=student.parameters(), max_norm=config.clip_grad)
            if epoch < config.freeze_last_layer_epochs:
                for parameter in student["head"].last_layer.parameters():
                    parameter.grad = None
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                momentum: float = cosine_schedule(
                    start=config.teacher_momentum,
                    end=1.0,
                    step=step,
                    total=total_steps,
                )
                for teacher_parameter, student_parameter in zip(teacher.parameters(), student.parameters()):
                    teacher_parameter.lerp_(end=student_parameter, weight=1.0 - momentum)
                center = center * config.center_momentum + teacher_logits.float().mean(dim=0, keepdim=True) * (
                    1 - config.center_momentum
                )
            loss_sum += float(loss.detach())
            entropy_sum += float(entropy.detach())

        history.append(
            {
                "epoch": epoch + 1,
                "loss": loss_sum / steps_per_epoch,
                "teacher_entropy": entropy_sum / steps_per_epoch,
                "lr": lr,
                "teacher_temp": teacher_temp,
            }
        )
        if (epoch + 1) % 10 == 0 or epoch < 5 or epoch + 1 == epochs:
            elapsed: float = (time.time() - start_time) / 60
            print(
                f"epoch {epoch + 1:4d}/{epochs} | loss {history[-1]['loss']:.4f} | "
                f"teacher entropy {history[-1]['teacher_entropy']:.3f} (uniform {math.log(config.prototypes):.2f}) | "
                f"lr {lr:.2e} | teacher temp {teacher_temp:.3f} | {elapsed:.1f} min",
                flush=True,
            )
        if (epoch + 1) % config.checkpoint_every == 0 or epoch + 1 == epochs:
            temporary: Path = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "student": student.state_dict(),
                    "teacher": teacher.state_dict(),
                    "encoder": copy.deepcopy(teacher["encoder"].state_dict()),
                    "optimizer": optimizer.state_dict(),
                    "center": center,
                    "epoch": epoch + 1,
                    "history": history,
                    "config": asdict(config),
                },
                temporary,
            )
            os.replace(temporary, checkpoint_path)

    if not smoke:
        result: dict = {
            "run": run_name,
            "config": asdict(config),
            "encoder_parameters": parameters,
            "epochs": epochs,
            "updates": total_steps,
            "minutes": round((time.time() - start_time) / 60, 1),
            "final_loss": history[-1]["loss"],
            "final_teacher_entropy": history[-1]["teacher_entropy"],
            "history": history,
        }
        (LAB / "result" / f"{run_name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"done in {(time.time() - start_time) / 60:.1f} min", flush=True)
    return checkpoint_path


def load_encoder(run_name: str, device: torch.device) -> VisionEncoder:
    """The frozen teacher encoder of a finished run."""
    state: dict = torch.load(LAB / "checkpoints" / f"{run_name}.pt", map_location=device, weights_only=False)
    config: dict = state["config"]
    encoder: VisionEncoder = VisionEncoder(
        patch_size=config["patch_size"],
        width=config["width"],
        depth=config["depth"],
        heads=config["heads"],
    )
    encoder.load_state_dict(state["encoder"])
    encoder.requires_grad_(False)
    return encoder.eval().to(device)


def ensure_encoder(config: DinoConfig, run_name: str, device: torch.device) -> VisionEncoder:
    """The frozen encoder of `run_name`: loaded if its training has finished, trained (or resumed) first otherwise.

    Both notebooks call this with the same run name, so the encoder is trained once and shared.
    """
    checkpoint_path: Path = LAB / "checkpoints" / f"{run_name}.pt"
    finished: bool = False
    if checkpoint_path.exists():
        state: dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        finished = state["epoch"] >= config.epochs
    if finished:
        print(f"encoder {run_name}: found a finished checkpoint ({config.epochs} epochs), loading it", flush=True)
    else:
        print(f"encoder {run_name}: no finished checkpoint, training", flush=True)
        train_dino(config=config, run_name=run_name)
    return load_encoder(run_name=run_name, device=device)
