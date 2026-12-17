"""Text term of the distillation: pull every synthetic view towards its class texts.

loss = drifting_loss + w(step) * mean_views(1 - max_texts cos(image embedding, text))

Where the image embedding comes from depends on --text_backbone:

- not set: the SigLIP 2 vision pooler_output of the drifting extractor itself. The
  official extractor in mode cls_grid puts it at location 0 of every image, so the
  term reuses the features of the drifting loss and needs no second forward pass.
- siglip2 or embeddinggemma2: a second frozen image-text encoder, used only for the
  text term, runs on the same augmented views the drifting extractor sees in that
  step. The drifting extractor can then be any backbone (e.g. MoCo-v3). siglip2 is
  the official SigLIP 2 extractor in mode cls (the same pooler_output as above);
  embeddinggemma2 is dermadrift.embeddinggemma2.EmbeddingGemma2Image, importable only
  in the EG2 environment (scripts/run_eg2.sh). The second encoder is called inside
  the loop's fp16 autocast; a module that needs another precision sets it itself.
  With --text_chunk_views K the views go through it K at a time under activation
  checkpointing: the same loss and gradient, less memory, one more forward pass.
  With --text_views K only the first K views of the step go through it (a multiple
  of num_images, so every image gets K / num_images views); the term is their mean.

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
from src.extractors import BACKBONE_DEFAULTS, get_extractor
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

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


class SigLIP2Pooled(nn.Module):
    """Official SigLIP 2 extractor in mode cls: raw [0, 1] images -> pooler_output [N, 768]."""

    def __init__(self) -> None:
        super().__init__()
        self.extractor = get_extractor(backbone="siglip2", mode="cls")

    def forward(self, x: Tensor) -> Tensor:
        return self.extractor(x)["cls"]


original_drifting_loss: DriftingLoss | None = None
# Second encoders of --text_backbone, built once per process and kept across classes.
text_encoders: dict[str, nn.Module] = {}


def enable(args: Args, class_idx: int, extractor: nn.Module) -> nn.Module:
    """Patch drifting_loss for class ``class_idx``; return the extractor to pass to distill_class."""
    global original_drifting_loss
    if original_drifting_loss is not None:
        raise RuntimeError("text_term.enable called twice without disable")
    text_backbone = args.text_backbone
    if text_backbone is None and (
        args.backbone != "siglip2" or args.mode != "cls_grid"
    ):
        raise ValueError(
            "The text term needs --backbone siglip2 --mode cls_grid (image embedding at"
            f" location 0); got --backbone {args.backbone} --mode {args.mode}."
            " With another drifting backbone, set --text_backbone"
        )
    if args.text_features is None:
        raise ValueError("--text_weight > 0 needs --text_features")
    if args.text_decay_steps is not None and args.text_decay_steps <= 0:
        raise ValueError(
            f"--text_decay_steps must be positive; got {args.text_decay_steps}"
        )
    if args.text_chunk_views is not None and args.text_chunk_views <= 0:
        raise ValueError(
            f"--text_chunk_views must be positive; got {args.text_chunk_views}"
        )
    if args.text_views is not None and (
        text_backbone is None
        or args.text_views <= 0
        or args.text_views % args.num_images != 0
        or args.text_views > args.num_images * args.augs_per_batch
    ):
        raise ValueError(
            "--text_views needs --text_backbone and must be a positive multiple of"
            f" --num_images {args.num_images}, at most"
            f" {args.num_images * args.augs_per_batch}; got {args.text_views}"
        )

    bank = torch.load(f=args.text_features, map_location="cpu")
    if text_backbone is None:
        if bank["model"] != BACKBONE_DEFAULTS["siglip2"]:
            raise ValueError(
                f"{args.text_features} was computed with {bank['model']},"
                f" not {BACKBONE_DEFAULTS['siglip2']}"
            )
    elif text_backbone == "siglip2":
        # Files from before the "backbone" key are SigLIP 2 files.
        if (
            bank.get("backbone", "siglip2") != "siglip2"
            or bank["model"] != BACKBONE_DEFAULTS["siglip2"]
        ):
            raise ValueError(
                f"{args.text_features} was computed with {bank['model']}"
                f" (backbone {bank.get('backbone')}), not --text_backbone siglip2"
                f" ({BACKBONE_DEFAULTS['siglip2']})"
            )
    elif bank.get("backbone") != text_backbone:
        raise ValueError(
            f"{args.text_features} was computed with {bank['model']}"
            f" (backbone {bank.get('backbone')}), not --text_backbone {text_backbone}"
        )
    texts = bank["features"][bank["labels"] == class_idx].to(
        device=args.device,
        dtype=torch.float32,
    )  # [K, C], L2-normalized
    if texts.shape[0] == 0:
        raise ValueError(f"{args.text_features} has no text of class {class_idx}")

    text_encoder: nn.Module | None = None
    if text_backbone is not None:
        if text_backbone not in text_encoders:
            if text_backbone == "siglip2":
                encoder = SigLIP2Pooled()
            else:
                try:
                    from dermadrift.embeddinggemma2 import EmbeddingGemma2Image
                except ImportError as e:
                    raise ImportError(
                        "--text_backbone embeddinggemma2 needs"
                        " dermadrift.embeddinggemma2, which imports only in the"
                        " EmbeddingGemma 2 environment: run through scripts/run_eg2.sh"
                        " (docs/upstream.md)"
                    ) from e
                encoder = EmbeddingGemma2Image(soft_tokens=args.text_soft_tokens)
            encoder = encoder.to(device=args.device).eval()
            for p in encoder.parameters():
                p.requires_grad_(requires_grad=False)
            text_encoders[text_backbone] = encoder
        text_encoder = text_encoders[text_backbone]
        with torch.no_grad():
            dim = text_encoder(
                torch.zeros(1, 3, args.crop_res, args.crop_res, device=args.device)
            ).shape[-1]
        if dim != texts.shape[1]:
            raise ValueError(
                f"--text_backbone {text_backbone} gives {dim}-d image embeddings;"
                f" {args.text_features} has {texts.shape[1]}-d text features"
            )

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
    if text_backbone is not None:
        print(
            f"[class {class_idx}] text term: image embedding from a second encoder,"
            f" --text_backbone {text_backbone}, views per step {args.text_views},"
            f" chunk views {args.text_chunk_views}",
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
        if text_encoder is None:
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
            # Location 0 = pooled embedding.
            pooled = feats.view(syn.shape[0], -1, feats.shape[-1])[:, 0]  # [views, C]
        else:
            loss, pos_mag, neg_mag, raw_rms = original(
                syn=syn,
                extractor=extractor,
                pos_latents=pos_latents,
                loss_fn=loss_fn,
            )
            # The same augmented views, under the loop's autocast. The loop builds them
            # as x.repeat(augs, ...), so the first K views hold K / num_images views
            # of every image.
            views = syn if args.text_views is None else syn[: args.text_views]
            if args.text_chunk_views is None:
                pooled = text_encoder(views)  # [views, C]
            else:
                pooled = torch.cat(
                    [
                        checkpoint(text_encoder, chunk, use_reentrant=False)
                        for chunk in views.split(split_size=args.text_chunk_views)
                    ]
                )

        if args.text_decay_steps is None:
            weight = args.text_weight
        else:
            weight = args.text_weight * max(0.0, 1.0 - step / args.text_decay_steps)
        # The loop runs under fp16 autocast; compute the cosine in float32.
        with torch.autocast(device_type="cuda", enabled=False):
            image = pooled.float()  # [views, C]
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
