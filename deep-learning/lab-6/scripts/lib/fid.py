"""Local Fréchet Inception Distance against the 8,189 course images.

The Inception network (pytorch-fid weights, the standard FID network) is an evaluation tool only: it is never part
of a model or of a training loss. Statistics of the real images are cached in checkpoints/fid/.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_fid.fid_score import calculate_frechet_distance
from pytorch_fid.inception import InceptionV3

LAB: Path = Path(__file__).resolve().parents[2]
REAL_ROOT: Path = LAB / "resized_flowers102"
CACHE_DIR: Path = LAB / "checkpoints" / "fid"
FEATURE_DIM: int = 2048

_inception: InceptionV3 | None = None


def inception(device: torch.device) -> InceptionV3:
    """The pool3 feature extractor, created once per process."""
    global _inception
    if _inception is None:
        _inception = InceptionV3(output_blocks=(InceptionV3.BLOCK_INDEX_BY_DIM[FEATURE_DIM],)).eval()
    return _inception.to(device)


def load_images(source: Path) -> np.ndarray:
    """Read every image of a folder or a zip, sorted by name, as uint8 (N, H, W, 3)."""
    arrays: list[np.ndarray] = []
    if source.is_dir():
        for path in sorted(p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            with Image.open(path) as image:
                arrays.append(np.asarray(image.convert("RGB")))
    else:
        with zipfile.ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                with Image.open(io.BytesIO(archive.read(name))) as image:
                    arrays.append(np.asarray(image.convert("RGB")))
    return np.stack(arrays, axis=0)


@torch.no_grad()
def features(images: np.ndarray | torch.Tensor, device: torch.device, batch_size: int = 256) -> np.ndarray:
    """Inception pool3 features (N, 2048) of uint8 images given as (N, H, W, 3) or (N, 3, H, W)."""
    tensor: torch.Tensor = torch.as_tensor(images)
    assert tensor.dtype == torch.uint8, tensor.dtype
    if tensor.shape[-1] == 3:
        tensor = tensor.permute(dims=(0, 3, 1, 2))
    model: InceptionV3 = inception(device=device)
    chunks: list[np.ndarray] = []
    for start in range(0, tensor.shape[0], batch_size):
        batch: torch.Tensor = tensor[start : start + batch_size].to(device).float() / 255.0
        chunks.append(model(batch)[0].flatten(start_dim=1).double().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def statistics(feature_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return feature_array.mean(axis=0), np.cov(feature_array, rowvar=False)


def real_features(device: torch.device) -> np.ndarray:
    """Features of the 8,189 real images in file-name order, cached on disk."""
    cache: Path = CACHE_DIR / "real-features.npy"
    if cache.exists():
        return np.load(cache)
    array: np.ndarray = features(images=load_images(source=REAL_ROOT), device=device)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache, array)
    return array


def fid_from_features(feature_array: np.ndarray, reference: np.ndarray) -> float:
    mean, covariance = statistics(feature_array=feature_array)
    reference_mean, reference_covariance = statistics(feature_array=reference)
    return float(
        calculate_frechet_distance(
            mu1=mean,
            sigma1=covariance,
            mu2=reference_mean,
            sigma2=reference_covariance,
        )
    )


def fid(images: np.ndarray | torch.Tensor, device: torch.device) -> float:
    """FID of uint8 images against all real images."""
    return fid_from_features(
        feature_array=features(images=images, device=device),
        reference=real_features(device=device),
    )
