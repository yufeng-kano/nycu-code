"""Training-throughput benchmark of a GPU: images per second, memory and GPU utilisation against batch size.

Usage: python bench_gpu.py                      full sweep, then two processes at once
       python bench_gpu.py --one MODEL BATCH    one configuration, prints one JSON line
Models: unet128 (Lab 6 pixel U-Net, base width 128, 64 x 64), dit384 (Lab 6 pixel DiT, width 384, depth 12),
minisam (Lab 4 segmentation model of run 003, 320 x 320; needs lab4_model.py next to this file).
Inputs are random tensors that already sit on the GPU, so the numbers are the GPU side only: no data loading.
The template modules are looked up next to this file first, then in ../lib.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType

import torch
import torch.nn.functional as F

HERE: Path = Path(__file__).resolve().parent
SWEEP: dict[str, list[int]] = {
    "unet128": [32, 64, 128, 256, 512],
    "dit384": [64, 128, 256, 512, 1024],
    "minisam": [16, 32, 64, 128],
}
TIMED_SECONDS: float = 8.0
WARMUP_STEPS: int = 5


def load_module(name: str) -> ModuleType:
    for folder in (HERE, HERE.parent / "lib"):
        path: Path = folder / f"{name}.py"
        if path.exists():
            spec = importlib.util.spec_from_file_location(name, path)
            module: ModuleType = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError(name)


class UtilisationSampler:
    """Mean of nvidia-smi's GPU utilisation, sampled twice a second while running."""

    def __init__(self) -> None:
        self.values: list[float] = []
        self.active: bool = False
        self.thread: threading.Thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self) -> None:
        while self.active:
            try:
                text: str = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                ).stdout
                self.values.append(float(text.strip().splitlines()[0]))
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                pass
            time.sleep(0.5)

    def __enter__(self) -> "UtilisationSampler":
        self.active = True
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.active = False
        self.thread.join(timeout=6)

    def mean(self) -> float:
        return sum(self.values) / len(self.values) if self.values else float("nan")


def bench_one(model_name: str, batch: int, seconds: float) -> dict:
    device: torch.device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    if model_name == "unet128":
        model = load_module("template_unet").DenoisingUNet(in_channels=3, base_channels=128).to(device)
        size, dtype = 64, torch.float16
    elif model_name == "dit384":
        model = load_module("template_dit").DenoisingDiT(
            in_channels=3,
            image_size=64,
            patch_size=4,
            hidden_size=384,
            depth=12,
            num_heads=6,
            dropout=0.0,
        ).to(device)
        size, dtype = 64, torch.float16
    elif model_name == "minisam":
        lab4: ModuleType = load_module("lab4_model")
        config = lab4.ExperimentConfig()
        model = lab4.MiniSAM(cfg=config).to(device)
        size, dtype = config.img_size, torch.bfloat16
    else:
        raise ValueError(model_name)
    optimizer: torch.optim.Optimizer = torch.optim.AdamW(params=model.parameters(), lr=1e-4)
    scaler: torch.amp.GradScaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    images: torch.Tensor = torch.randn(batch, 3, size, size, device=device)
    timesteps: torch.Tensor = torch.randint(low=0, high=1000, size=(batch,), device=device)
    masks: torch.Tensor = torch.randint(low=0, high=20, size=(batch, size, size), device=device)

    def step() -> None:
        with torch.autocast(device_type="cuda", dtype=dtype):
            output = model(images) if model_name == "minisam" else model(images, timesteps)
        if model_name == "minisam":
            loss: torch.Tensor = F.cross_entropy(input=output[0].float(), target=masks) + 0.4 * F.cross_entropy(
                input=output[1].float(),
                target=masks,
            )
        else:
            loss = F.mse_loss(input=output.float(), target=images)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    model.train()
    for _ in range(WARMUP_STEPS):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    steps: int = 0
    with UtilisationSampler() as sampler:
        start: float = time.time()
        while time.time() - start < seconds or steps < 3:
            step()
            steps += 1
        torch.cuda.synchronize()
        elapsed: float = time.time() - start
    return {
        "model": model_name,
        "batch": batch,
        "images_per_second": round(batch * steps / elapsed, 1),
        "milliseconds_per_step": round(1000 * elapsed / steps, 1),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "gpu_utilisation": round(sampler.mean(), 1),
        "steps": steps,
    }


def run_child(model_name: str, batch: int, seconds: float) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--one", model_name, str(batch), "--seconds", str(seconds)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def child_result(process: subprocess.Popen) -> dict:
    stdout, stderr = process.communicate()
    for line in reversed(stdout.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    if "OutOfMemoryError" in stderr or "out of memory" in stderr:
        return {"error": "out of memory"}
    return {"error": (stderr.strip().splitlines() or ["no output"])[-1][:200]}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("--one", nargs=2, metavar=("MODEL", "BATCH"))
    parser.add_argument("--seconds", type=float, default=TIMED_SECONDS)
    arguments: argparse.Namespace = parser.parse_args()
    if arguments.one:
        print(json.dumps(bench_one(model_name=arguments.one[0], batch=int(arguments.one[1]), seconds=arguments.seconds)))
        return

    properties = torch.cuda.get_device_properties(0)
    print(
        f"GPU {properties.name} | {properties.total_memory / 2**30:.0f} GB | torch {torch.__version__} | "
        f"{os.cpu_count()} CPU threads",
        flush=True,
    )
    results: list[dict] = []
    for model_name, batches in SWEEP.items():
        for batch in batches:
            result: dict = child_result(process=run_child(model_name=model_name, batch=batch, seconds=arguments.seconds))
            result.update({"model": model_name, "batch": batch, "processes": 1})
            results.append(result)
            print(json.dumps(result), flush=True)
            if "error" in result:
                break
    # Two trainings on the same GPU at once: does the total beat one alone?
    for model_name, batch in (("minisam", 16), ("unet128", 128), ("dit384", 128)):
        children: list[subprocess.Popen] = [
            run_child(model_name=model_name, batch=batch, seconds=arguments.seconds + 6) for _ in range(2)
        ]
        pair: list[dict] = [child_result(process=child) for child in children]
        total: float = sum(item.get("images_per_second", 0.0) for item in pair)
        result = {"model": model_name, "batch": batch, "processes": 2, "images_per_second": round(total, 1), "each": pair}
        results.append(result)
        print(json.dumps(result), flush=True)
    print("RESULTS " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
