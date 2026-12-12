"""Local FID of a submission zip or an image folder against the 8,189 course images.

Usage:
    python scripts/tools/fid.py PATH [PATH ...]    FID of each zip / folder
    python scripts/tools/fid.py --check            sanity checks: real vs real, and random halves of the real set
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.fid import features, fid_from_features, load_images, real_features  # noqa: E402


def check(device: torch.device) -> None:
    reference: np.ndarray = real_features(device=device)
    print(f"real features: {reference.shape}")
    print(f"real vs real: {fid_from_features(feature_array=reference, reference=reference):.4f}")
    values: list[float] = []
    for seed in range(3):
        order: np.ndarray = np.random.default_rng(seed=seed).permutation(reference.shape[0])
        half: int = reference.shape[0] // 2
        value: float = fid_from_features(
            feature_array=reference[order[:half]],
            reference=reference[order[half:]],
        )
        values.append(value)
        print(f"random halves, seed {seed}: {value:.4f}")
    print(f"half vs half mean: {np.mean(values):.4f}")
    for seed in range(3):
        order = np.random.default_rng(seed=seed).permutation(reference.shape[0])
        value = fid_from_features(feature_array=reference[order[: reference.shape[0] // 2]], reference=reference)
        print(f"random half vs all, seed {seed}: {value:.4f}")


def main() -> None:
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arguments: list[str] = sys.argv[1:]
    if arguments == ["--check"]:
        check(device=device)
        return
    reference: np.ndarray = real_features(device=device)
    for argument in arguments:
        images: np.ndarray = load_images(source=Path(argument))
        value: float = fid_from_features(
            feature_array=features(images=images, device=device),
            reference=reference,
        )
        print(f"{argument}: {images.shape[0]} images, FID {value:.4f}")


if __name__ == "__main__":
    main()
