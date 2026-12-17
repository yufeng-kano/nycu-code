"""Download DermaMNIST (224 px) and convert it to one folder per class.

prepare: download the official npz into data/dermamnist/raw/ (MD5 checked) and
    write data/dermamnist/{train,val,test}/<label>_<short_name>/<split>_<row:05d>.png,
    where <row> is the row index of the image in that split of the npz.
check: compare the folders with the npz labels and the official split sizes,
    print a per-class count table, and exit non-zero on any mismatch.

Run from the project root: scripts/run.sh dermadrift.dermamnist {prepare,check}
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import medmnist
import numpy as np
from PIL import Image

DATA_DIR = Path("data/dermamnist")
RAW_DIR = DATA_DIR / "raw"
CLASSES_JSON = DATA_DIR / "classes.json"
SPLITS = ("train", "val", "test")
SIZE = 224
INFO = medmnist.INFO["dermamnist"]
NPZ_PATH = RAW_DIR / f"dermamnist_{SIZE}.npz"
EXPECTED_TOTALS = {"train": 7007, "val": 1003, "test": 2005}
# HAM10000 diagnosis codes. MedMNIST only ships the full names; its label order
# is the alphabetical order of these codes.
SHORT_NAMES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
FOLDERS = [f"{label}_{short}" for label, short in enumerate(SHORT_NAMES)]
# Number of random images per split decoded and compared pixel by pixel in check.
PIXEL_CHECK_PER_SPLIT = 50


def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (images [N, 224, 224, 3] uint8, labels [N] int64) of one split."""
    dataset = medmnist.DermaMNIST(
        split=split,
        size=SIZE,
        root=str(RAW_DIR),
        download=False,
        mmap_mode="r",
    )
    images, labels = dataset.imgs, dataset.labels
    assert images.shape == (len(labels), SIZE, SIZE, 3), images.shape
    assert images.dtype == np.uint8, images.dtype
    assert labels.shape == (len(images), 1), labels.shape
    return images, labels[:, 0].astype(np.int64)


def npz_md5() -> str:
    md5 = hashlib.md5()
    with NPZ_PATH.open(mode="rb") as f:
        while chunk := f.read(1 << 24):
            md5.update(chunk)
    return md5.hexdigest()


def image_path(split: str, label: int, row: int) -> Path:
    return DATA_DIR / split / FOLDERS[label] / f"{split}_{row:05d}.png"


def prepare() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # Downloads only when the file is missing or fails the official MD5 check.
    medmnist.DermaMNIST(
        split="train",
        size=SIZE,
        root=str(RAW_DIR),
        download=True,
    )
    md5 = npz_md5()
    if md5 != INFO["MD5_224"]:
        sys.exit(f"MD5 mismatch for {NPZ_PATH}: {md5} != {INFO['MD5_224']}")
    print(f"{NPZ_PATH} MD5 {md5} OK")

    counts = {split: [0] * len(FOLDERS) for split in SPLITS}
    for split in SPLITS:
        images, labels = load_split(split=split)
        for folder in FOLDERS:
            (DATA_DIR / split / folder).mkdir(parents=True, exist_ok=True)
        written = 0
        for row, label in enumerate(labels.tolist()):
            counts[split][label] += 1
            path = image_path(split=split, label=label, row=row)
            if path.exists():
                continue
            # Write to a non-image name first so an interrupted run never leaves
            # a truncated PNG that the folder datasets would pick up.
            tmp_path = path.with_name(path.name + ".tmp")
            Image.fromarray(obj=np.asarray(images[row])).save(
                fp=tmp_path,
                format="PNG",
            )
            os.replace(src=tmp_path, dst=path)
            written += 1
        print(
            f"{split}: {len(labels)} images, {written} written, {len(labels) - written} already present"
        )

    classes = [
        {
            "label": label,
            "folder": FOLDERS[label],
            "short_name": SHORT_NAMES[label],
            "name": INFO["label"][str(label)],
            "counts": {split: counts[split][label] for split in SPLITS},
        }
        for label in range(len(FOLDERS))
    ]
    summary = {
        "source": {
            "dataset": "dermamnist",
            "medmnist_version": medmnist.__version__,
            "size": SIZE,
            "url": INFO["url_224"],
            "md5": INFO["MD5_224"],
            "license": INFO["license"],
        },
        "classes": classes,
    }
    CLASSES_JSON.write_text(json.dumps(obj=summary, indent=2) + "\n")
    print(f"wrote {CLASSES_JSON}")


def check() -> None:
    if len(INFO["label"]) != len(FOLDERS):
        sys.exit(
            f"medmnist lists {len(INFO['label'])} classes, expected {len(FOLDERS)}"
        )
    errors = []
    counts = {split: [0] * len(FOLDERS) for split in SPLITS}
    rng = np.random.default_rng(seed=0)
    for split in SPLITS:
        images, labels = load_split(split=split)
        split_dir = DATA_DIR / split
        class_dirs = sorted(
            entry.name for entry in os.scandir(split_dir) if entry.is_dir()
        )
        if class_dirs != FOLDERS:
            errors.append(f"{split}: class folders {class_dirs} != {FOLDERS}")
        expected = {
            image_path(split=split, label=label, row=row)
            for row, label in enumerate(labels.tolist())
        }
        on_disk = {path for path in split_dir.rglob("*") if path.is_file()}
        for path in on_disk:
            if path.parent.name in FOLDERS:
                counts[split][FOLDERS.index(path.parent.name)] += 1
        missing, extra = expected - on_disk, on_disk - expected
        if missing:
            errors.append(f"{split}: {len(missing)} missing files, e.g. {min(missing)}")
        if extra:
            errors.append(f"{split}: {len(extra)} unexpected files, e.g. {min(extra)}")
        npz_counts = np.bincount(labels, minlength=len(FOLDERS)).tolist()
        if counts[split] != npz_counts:
            errors.append(
                f"{split}: per-class counts {counts[split]} != npz labels {npz_counts}"
            )
        if (
            len(labels) != INFO["n_samples"][split]
            or len(labels) != EXPECTED_TOTALS[split]
        ):
            errors.append(
                f"{split}: npz has {len(labels)} images, medmnist INFO says {INFO['n_samples'][split]}, "
                f"expected {EXPECTED_TOTALS[split]}"
            )
        rows = rng.choice(
            a=len(labels),
            size=PIXEL_CHECK_PER_SPLIT,
            replace=False,
        ).tolist()
        for row in rows:
            path = image_path(split=split, label=int(labels[row]), row=row)
            if path in on_disk and not np.array_equal(
                a1=np.asarray(Image.open(fp=path).convert("RGB")),
                a2=images[row],
            ):
                errors.append(f"{split}: pixels of {path} differ from npz row {row}")

    if CLASSES_JSON.exists():
        recorded = json.loads(CLASSES_JSON.read_text())["classes"]
        for split in SPLITS:
            recorded_counts = [entry["counts"][split] for entry in recorded]
            if recorded_counts != counts[split]:
                errors.append(
                    f"{split}: {CLASSES_JSON} counts {recorded_counts} != disk {counts[split]}"
                )
    else:
        errors.append(f"{CLASSES_JSON} missing")

    header = (
        f"{'class':<10}"
        + "".join(f"{split:>8}" for split in SPLITS)
        + f"{'total':>8}  name"
    )
    print(header)
    print("-" * len(header))
    for label, folder in enumerate(FOLDERS):
        split_counts = [counts[split][label] for split in SPLITS]
        print(
            f"{folder:<10}"
            + "".join(f"{count:>8}" for count in split_counts)
            + f"{sum(split_counts):>8}  {INFO['label'][str(label)]}"
        )
    print("-" * len(header))
    split_totals = [sum(counts[split]) for split in SPLITS]
    print(
        f"{'total':<10}"
        + "".join(f"{total:>8}" for total in split_totals)
        + f"{sum(split_totals):>8}"
    )
    print(
        f"{'expected':<10}"
        + "".join(f"{INFO['n_samples'][split]:>8}" for split in SPLITS)
    )
    print(
        f"pixel check: {PIXEL_CHECK_PER_SPLIT} random images per split compared with the npz"
    )

    if errors:
        print("\n".join(f"ERROR {error}" for error in errors))
        sys.exit(1)
    print("OK: folders match the npz labels and the medmnist split sizes")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("prepare", "check"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        check()


if __name__ == "__main__":
    main()
