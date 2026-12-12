"""Check the course dataset in resized_flowers102/ and print its basic statistics.

Usage: python scripts/tools/validate_data.py
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

LAB_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_ROOT: Path = LAB_ROOT / "resized_flowers102"
EXPECTED_COUNT: int = 8189
EXPECTED_SIZE: tuple[int, int] = (64, 64)


def main() -> None:
    files: list[Path] = sorted(path for path in DATA_ROOT.iterdir() if path.is_file())
    suffixes: Counter[str] = Counter(path.suffix.lower() for path in files)
    print(f"files: {len(files)} (expected {EXPECTED_COUNT}), suffixes: {dict(suffixes)}")

    expected_names: set[str] = {f"image_{index:05d}.jpg" for index in range(1, EXPECTED_COUNT + 1)}
    names: set[str] = {path.name for path in files}
    print(f"missing names: {len(expected_names - names)}, unexpected names: {len(names - expected_names)}")

    problems: list[str] = []
    modes: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    digests: dict[str, list[str]] = {}
    pixel_sum: np.ndarray = np.zeros(shape=3, dtype=np.float64)
    pixel_square_sum: np.ndarray = np.zeros(shape=3, dtype=np.float64)
    pixel_count: int = 0

    for path in files:
        raw: bytes = path.read_bytes()
        digests.setdefault(hashlib.md5(raw).hexdigest(), []).append(path.name)
        try:
            with Image.open(path) as image:
                image.load()
                modes[image.mode] += 1
                formats[str(image.format)] += 1
                if image.size != EXPECTED_SIZE:
                    problems.append(f"{path.name}: size {image.size}")
                pixels: np.ndarray = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
        except Exception as error:  # a broken file must be listed, not abort the scan
            problems.append(f"{path.name}: {error}")
            continue
        pixel_sum += pixels.sum(axis=(0, 1))
        pixel_square_sum += np.square(pixels).sum(axis=(0, 1))
        pixel_count += pixels.shape[0] * pixels.shape[1]

    mean: np.ndarray = pixel_sum / pixel_count
    std: np.ndarray = np.sqrt(pixel_square_sum / pixel_count - np.square(mean))
    duplicates: list[list[str]] = [group for group in digests.values() if len(group) > 1]

    print(f"modes: {dict(modes)}, formats: {dict(formats)}")
    print(f"RGB mean in [0, 1]: {np.round(mean, 4).tolist()}, std: {np.round(std, 4).tolist()}")
    print(f"byte-identical groups: {len(duplicates)}")
    for group in duplicates[:10]:
        print("  ", group)
    print(f"problems: {len(problems)}")
    for line in problems[:20]:
        print("  ", line)


if __name__ == "__main__":
    main()
