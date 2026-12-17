"""Text term of the distillation: pull every synthetic view towards its class texts.

loss = drifting_loss + w(step) * mean_views(1 - max_texts cos(image embedding, text))

The image embedding is the SigLIP 2 vision pooler_output. The official extractor in
mode cls_grid puts it at location 0 of every image, so the term reuses the features
of the drifting loss and needs no second forward pass.

The official loop in distill_class calls drifting_loss directly, so this is the one
place where the official code is monkey patched: enable() replaces the name
drifting_loss in src.distillation.optimize_image, disable() puts the original back.

w(step) is --text_weight, or with --text_decay_steps D it falls linearly from
--text_weight at step 0 to 0 at step D and stays 0. The patched function cannot
see the loop variable, so it counts its own calls: distill_class calls
drifting_loss exactly once per step, starting at the step stored in the class
checkpoint. enable() reads that step from the same checkpoint file, so a resumed
class continues the schedule where it stopped.
"""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from src.distillation import optimize_image
from src.extractors import BACKBONE_DEFAULTS
from torch import Tensor, nn

if TYPE_CHECKING:
    # Type hints only: distill.py runs as __main__ and imports this module.
    from dermadrift.distill import Args, LossFn

DriftingLoss = Callable[
    [Tensor, nn.Module, dict[str, Tensor], "LossFn"],
    tuple[Tensor, Tensor, Tensor, Tensor],
]


class CaptureSynthetic(nn.Module):
    """Extractor wrapper that keeps the last output while ``capture`` is True.

    Only the patched drifting_loss turns capture on, so the real-image calls of
    precompute_pos_latents are never kept.
    """

    def __init__(self, extractor: nn.Module) -> None:
        super().__init__()
        self.extractor = extractor
        self.capture = False
        self.last: dict[str, Tensor] | None = None

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        out = self.extractor(x)
        if self.capture:
            self.last = out
        return out


original_drifting_loss: DriftingLoss | None = None


def enable(args: Args, class_idx: int, extractor: nn.Module) -> nn.Module:
    """Patch drifting_loss for class ``class_idx``; return the extractor to pass to distill_class."""
    global original_drifting_loss
    if original_drifting_loss is not None:
        raise RuntimeError("text_term.enable called twice without disable")
    if args.backbone != "siglip2" or args.mode != "cls_grid":
        raise ValueError(
            "The text term needs --backbone siglip2 --mode cls_grid (image embedding at"
            f" location 0); got --backbone {args.backbone} --mode {args.mode}"
        )
    if args.text_features is None:
        raise ValueError("--text_weight > 0 needs --text_features")
    if args.text_decay_steps is not None and args.text_decay_steps <= 0:
        raise ValueError(
            f"--text_decay_steps must be positive; got {args.text_decay_steps}"
        )

    bank = torch.load(f=args.text_features, map_location="cpu")
    if bank["model"] != BACKBONE_DEFAULTS["siglip2"]:
        raise ValueError(
            f"{args.text_features} was computed with {bank['model']},"
            f" not {BACKBONE_DEFAULTS['siglip2']}"
        )
    texts = bank["features"][bank["labels"] == class_idx].to(
        device=args.device,
        dtype=torch.float32,
    )  # [K, C], L2-normalized
    if texts.shape[0] == 0:
        raise ValueError(f"{args.text_features} has no text of class {class_idx}")

    # Same file and key as distill_class uses to resume.
    ckpt_path = Path(args.out_dir) / f"{class_idx:04d}" / "checkpoint.pt"
    start_step = (
        torch.load(
            f=ckpt_path,
            map_location="cpu",
            weights_only=False,
        )["step"]
        if ckpt_path.exists()
        else 0
    )
    print(
        f"[class {class_idx}] text term: {texts.shape[0]} texts from {args.text_features},"
        f" weight {args.text_weight}, decay steps {args.text_decay_steps},"
        f" start step {start_step}",
        flush=True,
    )

    wrapped = CaptureSynthetic(extractor=extractor)
    original = optimize_image.drifting_loss
    step = start_step

    def drifting_loss_with_text(
        syn: Tensor,
        extractor: nn.Module,
        pos_latents: dict[str, Tensor],
        loss_fn: LossFn = optimize_image.single_feature_loss,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        nonlocal step
        if extractor is not wrapped:
            raise RuntimeError(
                "drifting_loss got an extractor that text_term.enable did not return"
            )
        wrapped.capture = True
        try:
            loss, pos_mag, neg_mag, raw_rms = original(
                syn=syn,
                extractor=extractor,
                pos_latents=pos_latents,
                loss_fn=loss_fn,
            )
        finally:
            wrapped.capture = False
        feats = wrapped.last["cls_grid"]  # [views * (1 + patches), C]
        wrapped.last = None

        if args.text_decay_steps is None:
            weight = args.text_weight
        else:
            weight = args.text_weight * max(0.0, 1.0 - step / args.text_decay_steps)
        # The loop runs under fp16 autocast; compute the cosine in float32.
        with torch.autocast(device_type="cuda", enabled=False):
            image = feats.view(
                syn.shape[0],
                -1,
                feats.shape[-1],
            )[:, 0].float()  # [views, C], location 0 = pooled embedding
            cosine = F.normalize(input=image, dim=-1) @ texts.T  # [views, K]
            best = cosine.max(dim=1).values
            text_loss = (1.0 - best).mean()
            total = loss + weight * text_loss

        # Same condition as the official log line, which this line precedes.
        if step % args.log_every == 0 or step == args.steps - 1:
            # wins: per class text (in file order), the number of views whose max it is.
            wins = torch.bincount(
                input=cosine.argmax(dim=1),
                minlength=texts.shape[0],
            )
            print(
                f"[class {class_idx}] step {step:5d}/{args.steps} text"
                f" | drift_loss {loss.item():.5f} | text_loss {text_loss.item():.5f}"
                f" | cos {best.mean().item():.4f} | weight {weight:.4g}"
                f" | wins {wins.tolist()}",
                flush=True,
            )
        step += 1
        return total, pos_mag, neg_mag, raw_rms

    original_drifting_loss = original
    optimize_image.drifting_loss = drifting_loss_with_text
    return wrapped


def disable() -> None:
    """Restore the official drifting_loss; does nothing when the term is not enabled."""
    global original_drifting_loss
    if original_drifting_loss is not None:
        optimize_image.drifting_loss = original_drifting_loss
        original_drifting_loss = None
