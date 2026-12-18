"""Build the lesion-image panels of the slide deck from the distilled and selected images.

Run from the project root (CPU only, no GPU or matplotlib needed):
    uv run --no-sync python report/export_slide_images.py

The panels hold only images, no text: the deck writes the labels as slide text, so the
tile size and gaps below must match the slide layout. Charts are not exported here; the
deck draws them as HTML from the evaluation summaries.

Outputs (report/slides-images/, not in git):
  distilled_per_class.jpg  first synthetic image of each class, DINOv3, classes by training
                           count (largest first); one row of 224 px tiles, 16 px apart
  real_per_class.jpg       first real image of each class from random set s0, same layout
  encoder_grid.jpg         rows: real (random set s0), DINOv3, MoCo-v3, SigLIP 2, CLIP;
                           columns: first 4 images of nv, then first 4 of vasc; 192 px tiles,
                           16 px apart, 64 px between the two classes (shown at half size)
"""

import json
from pathlib import Path

from PIL import Image

ROOT: Path = Path(__file__).resolve().parent.parent
OUT_DIR: Path = ROOT / "report" / "slides-images"
DISTILLED_DIR: Path = ROOT / "outputs" / "dermamnist"
CLASSES_JSON: Path = ROOT / "data" / "dermamnist" / "classes.json"
BACKGROUND: tuple[int, int, int] = (251, 251, 248)  # deck background #FBFBF8


def first_images(run: str, label: int, count: int) -> list[Path]:
    folder: Path = DISTILLED_DIR / run / f"{label:04d}"
    paths: list[Path] = sorted(folder.glob("*.png"))[:count]
    if len(paths) < count:
        raise FileNotFoundError(f"{folder} has {len(paths)} images, need {count}")
    return paths


def compose(
    rows: list[list[Path]],
    tile: int,
    gap: int,
    block: int,
    block_gap: int,
    out: Path,
) -> None:
    """Paste the images row by row; a wider gap follows every `block` columns."""
    columns: int = max(len(row) for row in rows)
    blocks: int = (columns - 1) // block
    width: int = columns * tile + (columns - 1 - blocks) * gap + blocks * block_gap
    height: int = len(rows) * tile + (len(rows) - 1) * gap
    canvas: Image.Image = Image.new(mode="RGB", size=(width, height), color=BACKGROUND)
    for row_index, row in enumerate(rows):
        for column, path in enumerate(row):
            x: int = column * (tile + gap) + (column // block) * (block_gap - gap)
            y: int = row_index * (tile + gap)
            image: Image.Image = (
                Image.open(path)
                .convert("RGB")
                .resize((tile, tile), Image.Resampling.LANCZOS)
            )
            canvas.paste(image, (x, y))
    canvas.save(out, quality=92)
    print(f"[slides] {out.relative_to(ROOT)} {width}x{height}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    classes: list[dict] = json.loads(CLASSES_JSON.read_text())["classes"]
    by_count: list[dict] = sorted(
        classes, key=lambda item: item["counts"]["train"], reverse=True
    )
    labels: dict[str, int] = {item["short_name"]: item["label"] for item in classes}
    print("[slides] class order:", ", ".join(item["short_name"] for item in by_count))

    for run, name in (
        ("dinov3_noise_ipc10", "distilled_per_class.jpg"),
        ("random_ipc10_s0", "real_per_class.jpg"),
    ):
        compose(
            rows=[
                [
                    first_images(run=run, label=item["label"], count=1)[0]
                    for item in by_count
                ]
            ],
            tile=224,
            gap=16,
            block=len(by_count),
            block_gap=16,
            out=OUT_DIR / name,
        )
    compose(
        rows=[
            [
                path
                for name in ("nv", "vasc")
                for path in first_images(run=run, label=labels[name], count=4)
            ]
            for run in (
                "random_ipc10_s0",
                "dinov3_noise_ipc10",
                "mocov3_noise_ipc10",
                "siglip2_noise_ipc10",
                "clip_noise_ipc10",
            )
        ],
        tile=192,
        gap=16,
        block=4,
        block_gap=64,
        out=OUT_DIR / "encoder_grid.jpg",
    )


if __name__ == "__main__":
    main()
