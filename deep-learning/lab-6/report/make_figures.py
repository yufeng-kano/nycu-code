"""Build the report figures from the experiment logs in ../logs and the outputs of the two executed notebooks.

Figures (vector PDF, generated at the printed width so labels stay 7-8 pt):
  figures/curves.pdf   (a) per-epoch training loss of both notebooks, (b) gFID during training of the script runs
  figures/seeds.pdf    250-step gFID of every training seed per recipe
  figures/samples.pdf  the first 32 images of each notebook's images.zip
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

LAB_DIR: Path = Path(__file__).resolve().parent.parent
LOG_DIR: Path = LAB_DIR / "logs"
FIG_DIR: Path = Path(__file__).resolve().parent / "figures"
OUTPUTS: Path = LAB_DIR / "student_outputs"

BLUE: str = "#2a78d6"
ORANGE: str = "#eb6834"
AQUA: str = "#1baf7a"
INK: str = "#0b0b0b"
INK_SECONDARY: str = "#52514e"
GRID: str = "#e4e3df"
TEXT_WIDTH: float = 16.6 / 2.54  # A4 with 2.2 cm side margins, in inches

plt.rcParams.update(
    {
        "font.family": "SF Pro Text",
        "font.size": 7.5,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": INK_SECONDARY,
        "axes.labelcolor": INK,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "text.color": INK,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def gfid_points(run: str) -> list[tuple[int, float]]:
    """(update, gFID) pairs of the 100-step evaluations a training log printed."""
    text: str = (LOG_DIR / f"{run}.log").read_text(encoding="utf-8", errors="replace")
    return [(int(update), float(score)) for update, score in re.findall(r"update\s+(\d+)/\d+ .*\| gFID ([\d.]+)", text)]


def final_gfid(log: str) -> float:
    """The 250-step score of a training log's final evaluation or of a separate sampling log."""
    text: str = (LOG_DIR / log).read_text(encoding="utf-8", errors="replace")
    match = re.search(r"(?:final \| EMA decay 0\.9999 \|| ddim 250 steps)[^\n]*gFID ([\d.]+)", text)
    assert match is not None, log
    return float(match.group(1))


def chain(runs: list[str]) -> tuple[list[float], list[float]]:
    points: list[tuple[int, float]] = sorted({point for run in runs for point in gfid_points(run=run)})
    return [update / 1000 for update, _ in points], [score for _, score in points]


def curves() -> None:
    figure, (left, right) = plt.subplots(nrows=1, ncols=2, figsize=(TEXT_WIDTH, 2.0))

    for folder, label, color in (("DDPM", "U-Net notebook", BLUE), ("DiT", "DiT notebook", ORANGE)):
        history: list[dict] = json.loads((OUTPUTS / folder / "outputs" / "training_history.json").read_text(encoding="utf-8"))
        left.plot(
            [entry["global_step"] / 1000 for entry in history],
            [entry["mse"] for entry in history],
            color=color,
            linewidth=1.2,
            label=label,
        )
    left.set_yscale("log")
    left.set_ylim(0.02, 0.06)
    left.set_yticks([0.02, 0.03, 0.04, 0.05, 0.06])
    left.set_yticklabels(["0.02", "0.03", "0.04", "0.05", "0.06"])
    left.minorticks_off()
    left.set_xlabel("optimizer updates (thousands)")
    left.set_ylabel("noise MSE, mean per epoch")
    left.set_title("(a) training loss of the two notebooks", loc="left")
    left.legend(loc="upper right")

    for index, run in enumerate(("038-pixel-unet-w128-lr2e4", "049-pixel-unet-w128-lr2e4-seed1", "059-pixel-unet-w128-lr2e4-seed2")):
        x, y = chain(runs=[run])
        right.plot(x, y, color=BLUE, linewidth=1.0, marker="o", markersize=2.5, label="U-Net, seeds 0 to 2" if index == 0 else None)
    x, y = chain(runs=["064-pixel-dit-p2-w384d12-b64", "067-pixel-dit-p2-w384d12-b64-long"])
    right.plot(x, y, color=ORANGE, linewidth=1.2, marker="o", markersize=2.5, label="DiT patch 2, batch 64")
    x, y = chain(runs=["040-pixel-dit-w384d12", "042-pixel-dit-w384d12-long", "048-pixel-dit-w384d12-long2"])
    right.plot(x, y, color=AQUA, linewidth=1.2, marker="o", markersize=2.5, label="DiT patch 4, batch 128")
    final_x: list[float] = [204.8, 307.2, 409.6]
    final_y: list[float] = [
        final_gfid(log="064-pixel-dit-p2-w384d12-b64.log"),
        final_gfid(log="samples-067-at-307200.log"),
        final_gfid(log="067-pixel-dit-p2-w384d12-b64-long.log"),
    ]
    right.plot(
        final_x,
        final_y,
        color=ORANGE,
        linestyle="none",
        marker="D",
        markersize=4,
        markerfacecolor="white",
        markeredgewidth=1.0,
        label="DiT patch 2, 250 steps",
    )
    right.axvline(x=204.8, color=INK_SECONDARY, linewidth=0.6, linestyle=(0, (3, 2)))
    right.text(x=209, y=23.5, s="DiT notebook\nstops here", color=INK_SECONDARY, fontsize=6.5, va="top")
    right.set_ylim(10, 36)
    right.set_xlim(0, 420)
    right.set_xlabel("optimizer updates (thousands)")
    right.set_ylabel("local gFID, DDIM 100 steps, eta 1")
    right.set_title("(b) gFID during training (script runs)", loc="left")
    right.legend(loc="upper right")

    figure.tight_layout(w_pad=2.0)
    figure.savefig(FIG_DIR / "curves.pdf")
    plt.close(figure)


def seeds() -> None:
    # 250-step scores per training seed, as recorded in result/summary.md (some came from separate sampling runs).
    rows: list[tuple[str, list[float], str]] = [
        ("U-Net width 128", [11.42, 12.24, 10.87, 11.62, 11.55], BLUE),  # 038, 049, 059, 069, 070
        ("U-Net width 192", [10.83, 12.05, 12.11], BLUE),  # 045, 058, 061
        ("DiT patch 2", [12.71, 12.93, 13.52], ORANGE),  # 064, 068, the DiT notebook
        ("DiT patch 4", [14.10, 14.55], AQUA),  # 048 at 307,200 updates, 066
    ]
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH * 0.44, 1.55))
    for position, (label, values, color) in enumerate(reversed(rows)):
        axis.scatter(values, [position] * len(values), s=16, color=color, edgecolors="white", linewidths=0.8, zorder=3)
        mean: float = float(np.mean(values))
        axis.plot([mean, mean], [position - 0.28, position + 0.28], color=INK, linewidth=1.0, zorder=4)
        axis.text(x=15.35, y=position, s=f"mean {mean:.2f}", va="center", fontsize=6.5, color=INK_SECONDARY)
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([label for label, _, _ in reversed(rows)])
    axis.set_xlim(10.4, 16.6)
    axis.set_ylim(-0.6, len(rows) - 0.4)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("local gFID, DDIM 250 steps, eta 1")
    figure.tight_layout()
    figure.savefig(FIG_DIR / "seeds.pdf")
    plt.close(figure)


def grid(archive: Path, rows: int, columns: int) -> np.ndarray:
    with zipfile.ZipFile(archive) as handle:
        images: list[np.ndarray] = [
            np.asarray(Image.open(io.BytesIO(handle.read(f"fake_{index:05d}.png"))).convert("RGB"))
            for index in range(rows * columns)
        ]
    gap: int = 2
    canvas: np.ndarray = np.full(shape=(rows * (64 + gap) - gap, columns * (64 + gap) - gap, 3), fill_value=255, dtype=np.uint8)
    for index, image in enumerate(images):
        row, column = divmod(index, columns)
        canvas[row * (64 + gap) : row * (64 + gap) + 64, column * (64 + gap) : column * (64 + gap) + 64] = image
    return canvas


def samples() -> None:
    figure, axes = plt.subplots(nrows=1, ncols=2, figsize=(TEXT_WIDTH, 1.6))
    for axis, folder, title in (
        (axes[0], "DDPM", "(a) U-Net notebook, DDPM 1,000 steps"),
        (axes[1], "DiT", "(b) DiT notebook, DDIM 250 steps, eta 1"),
    ):
        axis.imshow(grid(archive=OUTPUTS / folder / "images.zip", rows=4, columns=8), interpolation="nearest")
        axis.set_title(title, loc="left")
        axis.axis("off")
    figure.tight_layout(w_pad=1.5)
    figure.savefig(FIG_DIR / "samples.pdf", dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    curves()
    seeds()
    samples()
    print("figures written to", FIG_DIR)
