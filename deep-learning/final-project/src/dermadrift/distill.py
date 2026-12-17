"""Distillation entry point: the official image distillation plus a run record.

Reproduces ``src.distillation.optimize_image.main`` and calls the official
``distill_class`` for every class. On top of that it:

- reads arguments from files (``--config a.args b.args``); the command line overrides them,
- writes ``{out_dir}/run-{start}.json`` at the start and after every class
  (args, commits, diff, seed, time, memory),
- enables the text term (``dermadrift.text_term``) when ``--text_weight`` is above 0;
  ``--text_backbone`` gives the term its own image-text encoder.

    scripts/run.sh dermadrift.distill --config configs/imagenette_dinov3.args --classes 0

Other code can pass its own extractor or loss function to ``distill``.
"""

import argparse
import datetime
import functools
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import torch
from src.args import ImageArgs
from src.distillation.drifting import single_feature_loss
from src.distillation.optimize_image import distill_class
from src.distillation.rded_init import load_teacher
from src.download import ensure_path
from src.extractors import get_extractor
from torch import Tensor, nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_DIR = PROJECT_ROOT / "src" / "drifting-distillation"

LossFn = Callable[[Tensor, Tensor, int, int], tuple[Tensor, Tensor, Tensor, Tensor]]


class Args(ImageArgs):
    config: list[str] | None = None  # Argument files; later files and the CLI win
    text_features: str | None = None  # Text feature file (dermadrift.text_features)
    text_weight: float = 0.0  # Weight of the text term; 0 = off
    text_decay_steps: int | None = None  # None = fixed weight; else 0 at this step
    # Second frozen image-text encoder used only by the text term;
    # None = the drifting extractor's own pooled embedding (siglip2, cls_grid)
    text_backbone: Literal["siglip2", "embeddinggemma2"] | None = None
    text_chunk_views: int | None = None  # Views per text-encoder pass; None = all
    text_views: int | None = None  # First K views go to the text encoder; None = all
    text_soft_tokens: int = (
        70  # EmbeddingGemma 2 vision token budget (70, 140, 280, ...)
    )
    gpu_memory_fraction: float | None = None  # Per-process cap of GPU memory


def git_output(args: list[str], cwd: Path) -> str:
    return subprocess.run(
        args=["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def distill(
    args: Args,
    extractor: nn.Module,
    loss_fn: LossFn,
    teacher: nn.Module | None,
) -> None:
    """Distill every class of ``args.classes`` with the official ``distill_class`` and keep a run record."""
    autocast = functools.partial(
        torch.autocast,
        device_type="cuda",
        dtype=torch.float16,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = datetime.datetime.now()
    # A file at the out_dir root: every subdirectory of out_dir is read as a class.
    record_path = out_dir / f"run-{start:%Y%m%d-%H%M%S}.json"
    untracked = git_output(
        args=[
            "ls-files",
            "--others",
            "--exclude-standard",
            "--",
            ".",
        ],
        cwd=PROJECT_ROOT,
    ).splitlines()
    untracked_hashes = (
        git_output(args=["hash-object", "--", *untracked], cwd=PROJECT_ROOT).split()
        if untracked
        else []
    )
    record = {
        "start": start.isoformat(timespec="seconds"),
        "argv": sys.argv,
        "args": args.as_dict(),
        "config_files": {path: Path(path).read_text() for path in args.config or []},
        "extractor": f"{type(extractor).__module__}.{type(extractor).__qualname__}",
        "loss_fn": repr(loss_fn),
        "seed_convention": "official distill_class calls torch.manual_seed(class_idx if seed is None else seed)"
        " at the start of every class",
        "upstream_commit": git_output(
            args=["rev-parse", "HEAD"], cwd=UPSTREAM_DIR
        ).strip(),
        "upstream_status": git_output(args=["status", "--porcelain"], cwd=UPSTREAM_DIR),
        "repo_commit": git_output(args=["rev-parse", "HEAD"], cwd=PROJECT_ROOT).strip(),
        # Diff of tracked files against HEAD, restricted to the final-project directory.
        "repo_diff": git_output(args=["diff", "HEAD", "--", "."], cwd=PROJECT_ROOT),
        # Untracked files are not in the diff; their git blob hashes identify the exact content.
        "repo_untracked": dict(
            zip(
                untracked,
                untracked_hashes,
                strict=True,
            )
        ),
        "hostname": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(device=args.device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "classes": [],
    }
    # Written once before the first class, so an interrupted run still leaves a record.
    record_path.write_text(data=json.dumps(obj=record, indent=2))

    for c in args.classes:
        class_dir = out_dir / f"{c:04d}"
        skipped = (class_dir / "done").exists()
        resumed = (class_dir / "checkpoint.pt").exists()
        torch.cuda.reset_peak_memory_stats(device=args.device)
        class_start = time.perf_counter()
        if skipped or args.text_weight <= 0:
            # distill_class skips a finished class by itself.
            distill_class(
                args=args,
                class_idx=c,
                extractor=extractor,
                loss_fn=loss_fn,
                autocast=autocast,
                teacher=teacher,
            )
        else:
            from dermadrift import text_term

            try:
                class_extractor = text_term.enable(
                    args=args,
                    class_idx=c,
                    extractor=extractor,
                )
                distill_class(
                    args=args,
                    class_idx=c,
                    extractor=class_extractor,
                    loss_fn=loss_fn,
                    autocast=autocast,
                    teacher=teacher,
                )
            finally:
                text_term.disable()
        record["classes"].append(
            {
                "class_idx": c,
                "seed": c if args.seed is None else args.seed,
                "skipped_already_done": skipped,
                "resumed_from_checkpoint": resumed,
                "wall_seconds": round(time.perf_counter() - class_start, ndigits=2),
                "peak_memory_mib": round(
                    torch.cuda.max_memory_allocated(device=args.device) / 2**20,
                    ndigits=1,
                ),
                "end": datetime.datetime.now().isoformat(timespec="seconds"),
            }
        )
        tmp_path = record_path.with_suffix(suffix=".json.tmp")
        tmp_path.write_text(data=json.dumps(obj=record, indent=2))
        os.replace(src=tmp_path, dst=record_path)
        print(f"[class {c}] run record: {record_path}", flush=True)


def main() -> None:
    torch.set_float32_matmul_precision(precision="high")
    torch.backends.cudnn.allow_tf32 = True
    # Find the config files first; Tap puts their arguments before the command line, so the command line wins.
    config_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_parser.add_argument(
        "--config",
        nargs="*",
        default=[],
    )
    config_files = config_parser.parse_known_args()[0].config
    args = Args(explicit_bool=True, config_files=config_files).parse_args()
    # Tap accepts abbreviations such as --conf, which the pre-parser above does not load.
    if (args.config or []) != config_files:
        raise ValueError(
            f"--config must be written in full on the command line; got {args.config}"
        )
    if args.gpu_memory_fraction is not None:
        # set_per_process_memory_fraction needs a device index; "cuda" alone means the current device.
        device = torch.device(args.device)
        torch.cuda.set_per_process_memory_fraction(
            fraction=args.gpu_memory_fraction,
            device=torch.cuda.current_device()
            if device.index is None
            else device.index,
        )
    ensure_path(path=args.data_dir)  # ImageNette / ImageWoof download on first use

    extractor = get_extractor(
        backbone=args.backbone,
        mode=args.mode,
        standardize=args.standardize,
        compile=args.compile,
    ).to(device=args.device)
    extractor.eval()
    for p in extractor.parameters():
        p.requires_grad_(requires_grad=False)

    loss_fn = functools.partial(single_feature_loss, temps=tuple(args.temps))
    if args.compile:
        loss_fn = functools.partial(
            torch.compile(model=single_feature_loss), temps=tuple(args.temps)
        )

    teacher = (
        load_teacher(teacher=args.rded_teacher, device=args.device)
        if args.init == "rded"
        else None
    )

    distill(
        args=args,
        extractor=extractor,
        loss_fn=loss_fn,
        teacher=teacher,
    )


if __name__ == "__main__":
    main()
