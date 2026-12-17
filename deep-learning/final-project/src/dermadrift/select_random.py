"""Randomly pick the same number of real training images from every class.

The result has the layout of a distilled set, one folder per class
(<out_dir>/0000 .. 0006), so it goes through the same evaluation.
<out_dir>/selection.json records the seed and the chosen source files.
ImageFolder ignores files at the top level, so the record does not become a class.

Run from the project root:
    scripts/run.sh dermadrift.select_random --data_dir data/dermamnist/train \
        --ipc 10 --seed 0 --out_dir outputs/dermamnist/random_ipc10_s0
"""

import argparse
import json
import random
import shutil
from pathlib import Path

from src.evaluation.dc_utils import IMG_EXTENSIONS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data_dir", default="data/dermamnist/train")
    parser.add_argument(
        "--ipc",
        type=int,
        default=10,
        help="Images per class.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(
            f"[select] {out_dir} is not empty; remove it or pick another --out_dir"
        )

    data_dir = Path(args.data_dir)
    class_folders = sorted(p for p in data_dir.iterdir() if p.is_dir())
    rng = random.Random(x=args.seed)
    classes = []
    for label, folder in enumerate(class_folders):
        # Sorted before sampling, so the choice depends only on the seed.
        files = sorted(
            f for f in folder.iterdir() if f.suffix.lower() in IMG_EXTENSIONS
        )
        if len(files) < args.ipc:
            raise SystemExit(
                f"[select] {folder} has {len(files)} images, fewer than --ipc {args.ipc}"
            )
        chosen = sorted(rng.sample(population=files, k=args.ipc))
        class_dir = out_dir / f"{label:04d}"
        class_dir.mkdir(parents=True)
        for source in chosen:
            shutil.copy2(src=source, dst=class_dir / source.name)
        classes.append(
            {
                "label": label,
                "source_folder": folder.name,
                "out_folder": class_dir.name,
                "files": [str(source) for source in chosen],
            }
        )
        print(
            f"[select] {folder.name}: {args.ipc} of {len(files)} -> {class_dir}",
            flush=True,
        )

    record = {
        "seed": args.seed,
        "ipc": args.ipc,
        "data_dir": args.data_dir,
        "classes": classes,
    }
    (out_dir / "selection.json").write_text(data=json.dumps(obj=record, indent=2))
    print(f"[select] wrote {out_dir / 'selection.json'}", flush=True)


if __name__ == "__main__":
    main()
