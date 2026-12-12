"""The course images as one uint8 tensor. 8,189 images of 64 x 64 take 100 MB, so they live on the GPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

LAB: Path = Path(__file__).resolve().parents[2]
REAL_ROOT: Path = LAB / "resized_flowers102"


def load_dataset_tensor(root: Path = REAL_ROOT) -> torch.Tensor:
    """All images in file-name order as uint8 (N, 3, 64, 64)."""
    files: list[Path] = sorted(path for path in root.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    arrays: list[np.ndarray] = []
    for path in files:
        with Image.open(path) as image:
            arrays.append(np.asarray(image.convert("RGB")))
    return torch.from_numpy(np.stack(arrays, axis=0)).permute(dims=(0, 3, 1, 2)).contiguous()


def to_unit_range(images: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] -> float [-1, 1]."""
    return images.float() / 127.5 - 1.0


def to_uint8(images: torch.Tensor) -> torch.Tensor:
    """float [-1, 1] -> uint8 [0, 255], the rounding the template's export uses."""
    return ((images.float().clamp(min=-1.0, max=1.0) + 1.0) * 127.5).round().to(torch.uint8)
