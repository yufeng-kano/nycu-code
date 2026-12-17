"""Build every report table and figure from the result files; no number is typed by hand.

Run from the project root (CPU only, the main environment has no matplotlib):
    uv run --no-sync --with matplotlib python report/make_figures.py

Runs whose results are not there yet are skipped and listed on stdout. Tables show a
red placeholder (\\pending) and figures show "pending" for them, so rerunning the script
after the results arrive fills them in.

Completion rules: a DermaMNIST evaluation needs summary.json, an ImageNette evaluation
needs all three hard_seed*.json, a distilled class needs its "done" file.

Outputs:
  tables/results_table.md, .csv  dermadrift.results_table, written here instead of outputs/tables
  tables/main_results.tex        test and val metrics of every DermaMNIST run
  tables/probe.tex               feature probe on val (linear probe, k-NN, text AUROC)
  tables/imagenette.tex          ImageNette reproduction
  tables/cost.tex                distillation time and peak memory from the run records; time
                                 excludes classes resumed from a checkpoint (marked *)
  tables/numbers.tex             \\newcommand macros with the key numbers for the text
  figures/class_counts.pdf       training images per class
  figures/recall.pdf             per-class test recall, distilled sets vs random selection
  figures/grid_<run>.pdf         10 synthetic images of nv, mel, df next to real images, per run
  figures/compare_<class>.pdf    real images and every run's synthetic images of one class
"""

import ast
import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import Image

ROOT: Path = Path(__file__).resolve().parent.parent
REPORT: Path = ROOT / "report"
FIG_DIR: Path = REPORT / "figures"
TABLE_DIR: Path = REPORT / "tables"
EVAL_DIR: Path = ROOT / "outputs" / "eval" / "dermamnist"
IMAGENETTE_EVAL_DIR: Path = ROOT / "outputs" / "eval" / "imagenette"
DISTILLED_DIR: Path = ROOT / "outputs" / "dermamnist"
CLASSES_JSON: Path = ROOT / "data" / "dermamnist" / "classes.json"
EG2_PROBE: Path = ROOT / "outputs" / "analysis" / "eg2_probe" / "eval.json"
# Smoke check of the EmbeddingGemma 2 text side; the only source of the budget-70 AUROC
# with all 7,007 descriptions (no bootstrap interval). Marked with a dagger in the table.
EG2_SMOKE_AUROC: Path = ROOT / "outputs" / "smoke" / "eg2-verify" / "text_auroc.json"

# Paper (Dataset Distillation via Drifting, arXiv 2611.16642), Table B.4: ImageNette,
# DINOv3, noise init, 10 images per class, hard labels, ResNet-18. Literal (checked
# against the arXiv HTML on 2026-12-18), like PAPER_IN1K below.
PAPER_IMAGENETTE: str = "56.4 ± 0.8"
# Same paper, Table B.1: ImageNet-1k, from-scratch ResNet-18, noise init, hard labels,
# 10 images per class, top-1 by distillation backbone (means only).
PAPER_IN1K: dict[str, str] = {
    "Moco": "27.0",
    "Dino": "21.3",
    "Siglip": "14.9",
    "Clip": "6.1",
}
# Same-config rerun of one evaluation: identical random selection (seed 1), training
# seed 42, 2,000 epochs; only the output folder differs. Measures GPU nondeterminism.
RERUN_PAIR: tuple[Path, Path] = (
    ROOT
    / "outputs"
    / "eval"
    / "smoke-verify"
    / "random_ipc10_s1_default"
    / "seed42.json",
    ROOT / "outputs" / "eval" / "dermamnist" / "random_ipc10_s1" / "seed42.json",
)
# 200-step smoke runs of the two-encoder text term (MoCo-v3 drifting, 10 views per step).
EG2_JOINT: Path = ROOT / "outputs" / "smoke" / "eg2-joint" / "summary.json"
EG2_JOINT_RECORDS: dict[str, Path] = {
    "df-eg2-v10-w1": ROOT / "outputs" / "smoke" / "mocov3-text-eg2-df-v10",
    "df-eg2-v10-w1e-6": ROOT / "outputs" / "smoke" / "mocov3-text-eg2-df-v10-w1e-6",
}
EG2_SOURCE: Path = ROOT / "src" / "dermadrift" / "embeddinggemma2.py"
# Speed of the differentiable EmbeddingGemma 2 image path alone (no drifting encoder).
EG2_GATE: Path = ROOT / "outputs" / "smoke" / "eg2-gate" / "gpu.json"
TEXT_PROBE_Q4: Path = ROOT / "outputs" / "analysis" / "text_probe" / "q4.json"
TEXT_PROBE_Q5: Path = ROOT / "outputs" / "analysis" / "text_probe" / "q5.json"
DESCRIPTIONS: Path = ROOT / "data" / "text" / "descriptions.jsonl"
PILOT_DESCRIPTIONS: Path = ROOT / "data" / "text" / "descriptions_pilot.jsonl"

PENDING_TEX: str = r"\pending"

BLUE: str = "#257de0"
ORANGE: str = "#f47230"
AQUA: str = "#00b894"
VIOLET: str = "#6a4ce2"
GREEN: str = "#008a17"
MAGENTA: str = "#c2185b"
INK: str = "#0b0b0b"
INK_SECONDARY: str = "#52514e"
GRID: str = "#e4e3df"
RANDOM_FILL: str = "#d9d8d4"
TEXT_WIDTH: float = 16.6 / 2.54  # A4 with 2.2 cm side margins, in inches

GRID_CLASSES: list[str] = [
    "nv",
    "mel",
    "df",
]  # largest, a mid-size cancer class, smallest
REAL_PER_ROW: int = 3
THUMB: int = 128  # thumbnail pixels; about 220 dpi at the printed cell size


@dataclass(frozen=True)
class Run:
    key: str  # folder name under outputs/eval/dermamnist and outputs/dermamnist
    macro: str  # LaTeX macro stem in numbers.tex (letters only)
    label: str  # English figure label
    group: str  # control, encoder, text, old_text
    drift: str  # LaTeX: drifting encoder or the training set
    text: str  # LaTeX: text term
    color: str = INK
    marker: str = "o"


RANDOM_RUNS: list[Run] = [
    Run(
        key=f"random_ipc10_s{seed}",
        macro=f"Random{letter}",
        label=f"random s{seed}",
        group="control",
        drift=f"隨機挑選（seed {seed}）",
        text="—",
    )
    for seed, letter in ((0, "A"), (1, "B"), (2, "C"))
]
FULL_RUN: Run = Run(
    key="full",
    macro="Full",
    label="full training data",
    group="control",
    drift="全部訓練資料",
    text="—",
)
DISTILLED_RUNS: list[Run] = [
    Run(
        key="dinov3_noise_ipc10",
        macro="Dino",
        label="DINOv3",
        group="encoder",
        drift="DINOv3",
        text="無",
        color=BLUE,
        marker="o",
    ),
    Run(
        key="siglip2_noise_ipc10",
        macro="Siglip",
        label="SigLIP 2",
        group="encoder",
        drift="SigLIP 2",
        text="無",
        color=ORANGE,
        marker="s",
    ),
    Run(
        key="mocov3_noise_ipc10",
        macro="Moco",
        label="MoCo-v3",
        group="encoder",
        drift="MoCo-v3",
        text="無",
        color=AQUA,
        marker="^",
    ),
    Run(
        key="clip_noise_ipc10",
        macro="Clip",
        label="CLIP",
        group="encoder",
        drift="CLIP",
        text="無",
        color=VIOLET,
        marker="D",
    ),
    Run(
        key="mocov3_text_eg2_desc",
        macro="MocoEg",
        label="MoCo-v3 + EmbeddingGemma 2 text",
        group="text",
        drift="MoCo-v3",
        text="EmbeddingGemma 2，逐張描述",
        color=GREEN,
        marker="v",
    ),
    Run(
        key="mocov3_text_siglip2_desc",
        macro="MocoSiglip",
        label="MoCo-v3 + SigLIP 2 text",
        group="text",
        drift="MoCo-v3",
        text="SigLIP 2，逐張描述",
        color=MAGENTA,
        marker="P",
    ),
    Run(
        key="siglip2_text_desc",
        macro="SiglipDesc",
        label="SigLIP 2 + own text,\ndescriptions",
        group="old_text",
        drift="SigLIP 2",
        text="同一個 SigLIP 2，逐張描述",
        color=INK,
        marker="o",
    ),
    Run(
        key="siglip2_text_bank",
        macro="SiglipBank",
        label="SigLIP 2 + own text,\nclass bank",
        group="old_text",
        drift="SigLIP 2",
        text="同一個 SigLIP 2，類別文字庫",
        color=INK,
        marker="o",
    ),
]
ALL_EVAL_RUNS: list[Run] = RANDOM_RUNS + [FULL_RUN] + DISTILLED_RUNS
RUN_BY_KEY: dict[str, Run] = {run.key: run for run in ALL_EVAL_RUNS}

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

missing: list[str] = []


def fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def pm(mean: float, std: float | None) -> str:
    return fmt(mean) if std is None else f"{fmt(mean)} ± {fmt(std)}"


def load_classes() -> list[dict]:
    return json.loads(CLASSES_JSON.read_text())["classes"]


def run_results_table() -> dict[str, dict[str, str]]:
    """Run dermadrift.results_table into report/tables and return its CSV rows by run."""
    out: Path = TABLE_DIR / "results_table"
    env: dict[str, str] = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "dermadrift.results_table",
            "--eval_dir",
            str(EVAL_DIR),
            "--out",
            str(out),
        ],
        cwd=ROOT,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    with out.with_suffix(".csv").open(newline="") as handle:
        rows: dict[str, dict[str, str]] = {
            row["run"]: row for row in csv.DictReader(handle)
        }
    for run_key in sorted(rows):
        if run_key not in RUN_BY_KEY:
            print(
                f"[unlisted] {EVAL_DIR / run_key} has a summary but is not in the run list; not in the report"
            )
    for run in ALL_EVAL_RUNS:
        if run.key not in rows:
            missing.append(
                f"evaluation {run.key} ({EVAL_DIR / run.key / 'summary.json'})"
            )
    return rows


def load_summaries() -> dict[str, dict]:
    return {
        run.key: json.loads((EVAL_DIR / run.key / "summary.json").read_text())
        for run in ALL_EVAL_RUNS
        if (EVAL_DIR / run.key / "summary.json").exists()
    }


def metric(row: dict[str, str], name: str) -> tuple[float, float | None]:
    std: str = row[f"{name}_std"]
    return float(row[f"{name}_mean"]), (float(std) if std else None)


def random_pooled(
    rows: dict[str, dict[str, str]], name: str
) -> tuple[float, float, float] | None:
    """Mean of the three random sets' means, and the min and max of those means."""
    if any(run.key not in rows for run in RANDOM_RUNS):
        return None
    means: list[float] = [float(rows[run.key][f"{name}_mean"]) for run in RANDOM_RUNS]
    return float(np.mean(means)), min(means), max(means)


def main_table(rows: dict[str, dict[str, str]], macros: list[str]) -> None:
    columns: list[str] = [
        "test_balanced_accuracy",
        "test_accuracy",
        "val_balanced_accuracy",
    ]
    suffix: dict[str, str] = {
        "test_balanced_accuracy": "TestBal",
        "test_accuracy": "TestAcc",
        "val_balanced_accuracy": "ValBal",
    }
    lines: list[str] = [
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}p{4.6cm} r r r c@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{測試集} & 驗證集 & \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-5}",
        r"訓練影像 & 文字項 & balanced acc. & accuracy & balanced acc. & seed \\",
        r"\midrule",
    ]

    def run_line(run: Run) -> str:
        if run.key not in rows:
            cells: list[str] = [PENDING_TEX] * 4
            stems: list[str] = [suffix[column] for column in columns]
            stems += [f"{stem}Mean" for stem in stems] + [
                "Seeds",
                "Epochs",
                "TrainImages",
            ]
            macros.extend(
                rf"\newcommand{{\{run.macro}{stem}}}{{{PENDING_TEX}}}" for stem in stems
            )
        else:
            row: dict[str, str] = rows[run.key]
            cells = []
            for column in columns:
                mean, std = metric(row=row, name=column)
                cells.append(pm(mean=mean, std=std))
                macros.append(
                    rf"\newcommand{{\{run.macro}{suffix[column]}}}{{{pm(mean=mean, std=std)}}}"
                )
                macros.append(
                    rf"\newcommand{{\{run.macro}{suffix[column]}Mean}}{{{fmt(mean)}}}"
                )
            cells.append(row["seeds"])
            macros.append(rf"\newcommand{{\{run.macro}Seeds}}{{{row['seeds']}}}")
            macros.append(
                rf"\newcommand{{\{run.macro}Epochs}}{{{int(row['epochs']):,}}}"
            )
            macros.append(
                rf"\newcommand{{\{run.macro}TrainImages}}{{{int(row['train_images']):,}}}"
            )
        name: str = run.drift if run.group == "control" else f"蒸餾（{run.drift}）"
        return " & ".join([name, run.text, *cells]) + r" \\"

    for run in RANDOM_RUNS:
        lines.append(run_line(run=run))
    pooled_means: list[str] = []
    pooled_ranges: list[str] = []
    for column in columns:
        pooled = random_pooled(rows=rows, name=column)
        if pooled is None:
            pooled_means.append(PENDING_TEX)
            pooled_ranges.append(PENDING_TEX)
            macros.extend(
                rf"\newcommand{{\Random{suffix[column]}{stat}}}{{{PENDING_TEX}}}"
                for stat in ("Mean", "Min", "Max")
            )
            continue
        mean, low, high = pooled
        pooled_means.append(rf"\textbf{{{fmt(mean)}}}")
        pooled_ranges.append(f"{fmt(low)}–{fmt(high)}")
        macros.append(rf"\newcommand{{\Random{suffix[column]}Mean}}{{{fmt(mean)}}}")
        macros.append(rf"\newcommand{{\Random{suffix[column]}Min}}{{{fmt(low)}}}")
        macros.append(rf"\newcommand{{\Random{suffix[column]}Max}}{{{fmt(high)}}}")
    lines.append(
        r"\textbf{隨機挑選，三組平均} & — & "
        + " & ".join(pooled_means)
        + r" & 3 × 5 \\"
    )
    lines.append(r"\quad 三組平均的範圍 & — & " + " & ".join(pooled_ranges) + r" & \\")
    lines.append(run_line(run=FULL_RUN))
    for group in ("encoder", "text", "old_text"):
        lines.append(r"\midrule")
        lines += [run_line(run=run) for run in DISTILLED_RUNS if run.group == group]
    lines += [r"\bottomrule", r"\end{tabularx}"]
    (TABLE_DIR / "main_results.tex").write_text("\n".join(lines) + "\n")


def recall_figure(summaries: dict[str, dict], classes: list[dict]) -> None:
    order: list[dict] = sorted(classes, key=lambda item: -item["counts"]["train"])
    names: list[str] = [item["short_name"] for item in order]
    panels: list[tuple[str, list[Run]]] = [
        (
            "(a) encoder comparison, no text term. Marker: mean of 5 training seeds; bar: min to max",
            [run for run in DISTILLED_RUNS if run.group == "encoder"],
        ),
        (
            "(b) text term, MoCo-v3 drifting",
            [
                RUN_BY_KEY["mocov3_text_eg2_desc"],
                RUN_BY_KEY["mocov3_noise_ipc10"],
                RUN_BY_KEY["mocov3_text_siglip2_desc"],
            ],
        ),
    ]
    figure, axes = plt.subplots(nrows=2, ncols=1, figsize=(TEXT_WIDTH, 3.8))
    counts: dict[str, int] = {
        item["short_name"]: item["counts"]["train"] for item in order
    }
    have_random: bool = all(run.key in summaries for run in RANDOM_RUNS)
    for axis, (title, runs) in zip(axes, panels, strict=True):
        for index, name in enumerate(names):
            if have_random:
                set_means: list[float] = [
                    summaries[run.key]["test"][f"recall/{name}"]["mean"]
                    for run in RANDOM_RUNS
                ]
                axis.add_patch(
                    Rectangle(
                        xy=(index - 0.42, min(set_means)),
                        width=0.84,
                        height=max(set_means) - min(set_means),
                        facecolor=RANDOM_FILL,
                        edgecolor="none",
                        zorder=1,
                    )
                )
                axis.plot(
                    [index - 0.42, index + 0.42],
                    [np.mean(set_means)] * 2,
                    color=INK_SECONDARY,
                    linewidth=0.9,
                    zorder=2,
                )
            if FULL_RUN.key in summaries:
                full_mean: float = summaries[FULL_RUN.key]["test"][f"recall/{name}"][
                    "mean"
                ]
                axis.plot(
                    [index - 0.42, index + 0.42],
                    [full_mean] * 2,
                    color=INK,
                    linewidth=0.9,
                    linestyle=(0, (3, 2)),
                    zorder=2,
                )
        offsets: np.ndarray = np.linspace(-0.27, 0.27, num=len(runs))
        for offset, run in zip(offsets, runs, strict=True):
            if run.key not in summaries:
                axis.plot(
                    [],
                    [],
                    color=run.color,
                    marker=run.marker,
                    linestyle="none",
                    markersize=5.5 if run.marker in "^vP" else 4.5,
                    label=f"{run.label} (pending)",
                )
                continue
            for index, name in enumerate(names):
                values: list[float] = summaries[run.key]["test"][f"recall/{name}"][
                    "values"
                ]
                axis.plot(
                    [index + offset] * 2,
                    [min(values), max(values)],
                    color=run.color,
                    linewidth=1.0,
                    zorder=3,
                )
            axis.plot(
                [index + offset for index in range(len(names))],
                [
                    summaries[run.key]["test"][f"recall/{name}"]["mean"]
                    for name in names
                ],
                color=run.color,
                marker=run.marker,
                linestyle="none",
                markersize=5.5 if run.marker in "^vP" else 4.5,
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=4,
                label=run.label,
            )
        axis.add_patch(
            Rectangle(
                xy=(0, 0),
                width=0,
                height=0,
                facecolor=RANDOM_FILL,
                label="random real images:\nrange of the 3 sets, line = mean",
            )
        )
        axis.plot(
            [],
            [],
            color=INK,
            linewidth=0.9,
            linestyle=(0, (3, 2)),
            label="full training data"
            + ("" if FULL_RUN.key in summaries else " (pending)"),
        )
        axis.set_ylim(0, 100)
        axis.set_xlim(-0.55, len(names) - 0.45)
        axis.set_xticks(range(len(names)))
        axis.set_xticklabels([f"{name}\n{counts[name]:,}" for name in names])
        axis.set_xlabel("class, with its number of training images", labelpad=2)
        axis.set_ylabel("test recall (%)")
        axis.set_title(title, loc="left")
        axis.grid(axis="x", visible=False)
        axis.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            handletextpad=0.5,
            borderaxespad=0,
            labelspacing=0.6,
        )
    figure.tight_layout(h_pad=1.0)
    figure.savefig(FIG_DIR / "recall.pdf")
    plt.close(figure)


def class_counts_figure(classes: list[dict]) -> None:
    order: list[dict] = sorted(classes, key=lambda item: item["counts"]["train"])
    total: int = sum(item["counts"]["train"] for item in classes)
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH * 0.46, 1.7))
    counts: list[int] = [item["counts"]["train"] for item in order]
    axis.barh(range(len(order)), counts, height=0.62, color=BLUE, zorder=2)
    for position, count in enumerate(counts):
        axis.text(
            x=count + 60,
            y=position,
            s=f"{count:,} ({100 * count / total:.1f}%)",
            va="center",
            fontsize=6.5,
            color=INK_SECONDARY,
        )
    axis.set_yticks(range(len(order)))
    axis.set_yticklabels([item["short_name"] for item in order])
    axis.set_xlim(0, max(counts) * 1.32)
    axis.set_xlabel(f"training images (total {total:,})")
    axis.grid(axis="y", visible=False)
    figure.tight_layout()
    figure.savefig(FIG_DIR / "class_counts.pdf")
    plt.close(figure)


def class_done(run_key: str, label: int) -> bool:
    return (DISTILLED_DIR / run_key / f"{label:04d}" / "done").exists()


def thumbs(folder: Path, count: int) -> list[np.ndarray]:
    paths: list[Path] = sorted(folder.glob("*.png"))[:count]
    return [
        np.asarray(
            Image.open(path)
            .convert("RGB")
            .resize((THUMB, THUMB), Image.Resampling.LANCZOS)
        )
        for path in paths
    ]


def draw_row(
    axis: plt.Axes, images: list[np.ndarray | None], row: int, gap_after: int | None
) -> None:
    """Place one row of thumbnails in data coordinates (1 unit = 1 cell); None draws a pending cell."""
    for column, image in enumerate(images):
        x: float = column + (
            0.35 if gap_after is not None and column >= gap_after else 0.0
        )
        extent: tuple[float, float, float, float] = (
            x + 0.03,
            x + 0.97,
            row + 0.97,
            row + 0.03,
        )
        if image is None:
            axis.add_patch(
                Rectangle(
                    xy=(x + 0.03, row + 0.03),
                    width=0.94,
                    height=0.94,
                    facecolor="#f2f1ee",
                    edgecolor="none",
                )
            )
            continue
        axis.imshow(image, extent=extent, interpolation="none")


def grid_figure(run: Run, classes_by_name: dict[str, dict]) -> bool:
    """Real images (left) and the 10 synthetic images (right) of nv, mel and df for one run."""
    if not any(
        class_done(run_key=run.key, label=classes_by_name[name]["label"])
        for name in GRID_CLASSES
    ):
        return False
    columns: int = REAL_PER_ROW + 10
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH, 0.42 + 0.47 * len(GRID_CLASSES)))
    for row, name in enumerate(GRID_CLASSES):
        info: dict = classes_by_name[name]
        real: list[np.ndarray | None] = list(
            thumbs(
                folder=DISTILLED_DIR / "random_ipc10_s0" / f"{info['label']:04d}",
                count=REAL_PER_ROW,
            )
        )
        if class_done(run_key=run.key, label=info["label"]):
            synthetic: list[np.ndarray | None] = list(
                thumbs(
                    folder=DISTILLED_DIR / run.key / f"{info['label']:04d}", count=10
                )
            )
        else:
            synthetic = [None] * 10
            axis.text(
                x=REAL_PER_ROW + 0.35 + 5,
                y=row + 0.5,
                s="pending: class not distilled yet",
                ha="center",
                va="center",
                fontsize=7,
                color="#c0392b",
            )
            missing.append(f"distilled class {name} of {run.key} (grid shows pending)")
        draw_row(axis=axis, images=real + synthetic, row=row, gap_after=REAL_PER_ROW)
        axis.text(
            x=-0.12,
            y=row + 0.5,
            s=f"{name}\n{info['counts']['train']:,}",
            ha="right",
            va="center",
            fontsize=7,
        )
    axis.text(
        x=REAL_PER_ROW / 2,
        y=-0.12,
        s="real (random set s0)",
        ha="center",
        va="bottom",
        fontsize=7,
        color=INK_SECONDARY,
    )
    axis.text(
        x=REAL_PER_ROW + 0.35 + 5,
        y=-0.12,
        s=f"10 synthetic images, {run.label.replace('\n', ' ')}",
        ha="center",
        va="bottom",
        fontsize=7,
        color=INK_SECONDARY,
    )
    axis.set_xlim(-0.05, columns + 0.35)
    axis.set_ylim(len(GRID_CLASSES), -0.45)
    axis.set_aspect("equal")
    axis.axis("off")
    figure.subplots_adjust(left=0.07, right=0.995, top=0.995, bottom=0.005)
    figure.savefig(FIG_DIR / f"grid_{run.key}.pdf", dpi=300)
    plt.close(figure)
    return True


def compare_figure(name: str, classes_by_name: dict[str, dict]) -> None:
    """One class: 10 real images, then every run's 10 synthetic images (pending rows stay grey)."""
    info: dict = classes_by_name[name]
    rows: list[tuple[str, bool, list[np.ndarray | None]]] = [
        (
            "real, random set s0",
            True,
            list(
                thumbs(
                    folder=DISTILLED_DIR / "random_ipc10_s0" / f"{info['label']:04d}",
                    count=10,
                )
            ),
        )
    ]
    for run in DISTILLED_RUNS:
        if class_done(run_key=run.key, label=info["label"]):
            rows.append(
                (
                    run.label,
                    True,
                    list(
                        thumbs(
                            folder=DISTILLED_DIR / run.key / f"{info['label']:04d}",
                            count=10,
                        )
                    ),
                )
            )
        else:
            rows.append((run.label, False, [None] * 10))
    label_width: float = 2.3  # cells reserved left of the images for the row labels
    cell_inches: float = TEXT_WIDTH / (10.1 + label_width)
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH, cell_inches * len(rows) + 0.02))
    for row, (label, done, images) in enumerate(rows):
        draw_row(axis=axis, images=images, row=row, gap_after=None)
        axis.text(
            x=-0.12,
            y=row + 0.5,
            s=label.replace(" + ", "\n+ "),
            ha="right",
            va="center",
            fontsize=6.5,
        )
        if not done:
            axis.text(
                x=5,
                y=row + 0.5,
                s="pending: class not distilled yet",
                ha="center",
                va="center",
                fontsize=7,
                color="#c0392b",
            )
    axis.set_xlim(-label_width, 10.1)
    axis.set_ylim(len(rows), 0)
    axis.set_aspect("equal")
    axis.axis("off")
    figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    figure.savefig(FIG_DIR / f"compare_{name}.pdf", dpi=300)
    plt.close(figure)


def probe_table(macros: list[str]) -> None:
    probe: dict = json.loads(EG2_PROBE.read_text())
    prefix: str = probe["chosen_prompt"]
    separability: dict = probe["separability"]
    comparison: dict = probe["comparison"]
    smoke: dict = (
        json.loads(EG2_SMOKE_AUROC.read_text()) if EG2_SMOKE_AUROC.exists() else {}
    )
    smoke_used: bool = False
    sources: list[str] = [
        "class_names",
        "class_bank",
        "descriptions_pilot",
        "descriptions",
    ]
    # Number of texts per source: q5 records the three small banks, the description file has one line per image.
    q5_sources: dict = json.loads(TEXT_PROBE_Q5.read_text())["sources"]
    text_counts: dict[str, int] = {
        source: sum(q5_sources[source]["texts_per_class"]) for source in sources[:3]
    }
    text_counts["descriptions"] = sum(
        1 for line in DESCRIPTIONS.read_text().splitlines() if line
    )
    encoders: list[tuple[str, str, str]] = [
        ("dinov3", "DINOv3", "Dino"),
        ("siglip2", "SigLIP 2", "Siglip"),
        ("clip", "CLIP", "Clip"),
        ("mocov3", "MoCo-v3", "Moco"),
        ("embeddinggemma2_t280", r"\quad 預算 280", "EgHigh"),
        ("embeddinggemma2_t140", r"\quad 預算 140", "EgMid"),
        ("embeddinggemma2_t70", r"\quad 預算 70", "EgLow"),
    ]
    lines: list[str] = [
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}X r r r r r r@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{影像特徵，balanced acc.} & \multicolumn{4}{c}{文字當分類器，平均 AUROC} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-7}",
        r"encoder & 線性探針 & k-NN 5 & "
        + " & ".join(
            f"{label} {text_counts[source]:,}"
            for label, source in zip(
                ("類別名", "文字庫", "試點描述", "全部描述"), sources, strict=True
            )
        )
        + r" \\",
        r"\midrule",
    ]
    for key, label, stem in encoders:
        if key == "embeddinggemma2_t280":
            lines.append(
                r"\multicolumn{7}{@{}l}{EmbeddingGemma 2，依 vision token 預算} \\"
            )
        if key not in separability:
            lines.append(label + r" & \multicolumn{6}{c}{沒有做特徵分析} \\")
            continue
        cells: list[str] = [
            fmt(separability[key]["linear_probe"]["balanced_accuracy"], digits=1),
            fmt(separability[key]["knn_5"]["balanced_accuracy"], digits=1),
        ]
        macros.append(rf"\newcommand{{\Probe{stem}Linear}}{{{cells[0]}}}")
        for source in sources:
            value: float | None = None
            mark: str = ""
            if key == "siglip2":
                value = comparison[source]["siglip2"]["mean_auroc"]
            elif key.startswith("embeddinggemma2"):
                budget: str = str(separability[key]["soft_tokens"])
                if source in probe["prompts"][budget][prefix]:
                    value = probe["prompts"][budget][prefix][source]["mean_auroc"]
                elif budget == str(probe["select_tokens"]):
                    value = comparison[source]["embeddinggemma2"]["mean_auroc"]
                if budget == str(probe["select_tokens"]) and source != "descriptions":
                    assert (
                        abs(value - comparison[source]["embeddinggemma2"]["mean_auroc"])
                        < 1e-9
                    ), (key, source)
                smoke_key: str = f"t{budget}_{source}"
                if value is None and smoke_key in smoke:
                    value = smoke[smoke_key]["mean_auroc"]
                    mark = r"\textsuperscript{†}"
                    smoke_used = True
            else:
                # DINOv3 and MoCo-v3 have no text side; CLIP has one but was not probed.
                cells.append("未做" if key == "clip" else "—")
                continue
            cells.append("未量" if value is None else fmt(value, digits=1) + mark)
            if value is not None:
                macros.append(
                    rf"\newcommand{{\Probe{stem}Auroc{source.title().replace('_', '')}}}{{{fmt(value, digits=1)}}}"
                )
        lines.append(" & ".join([label, *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    lines.append(
        r"\par{\footnotesize 「—」：encoder 沒有文字端。「未做」：有文字端，但沒有做文字分析。「未量」：沒有量。"
        + (r"† 來自短測試，沒有信賴區間。" if smoke_used else "")
        + "}"
    )
    (TABLE_DIR / "probe.tex").write_text("\n".join(lines) + "\n")


def imagenette_table(macros: list[str]) -> None:
    rows: list[tuple[str, str, str]] = [("論文", PAPER_IMAGENETTE, "—")]
    macros.append(rf"\newcommand{{\InetPaper}}{{{PAPER_IMAGENETTE}}}")
    for folder, label, stem in (
        ("official_dinov3_noise_ipc10", "官方釋出的蒸餾影像，我們評估", "InetOfficial"),
        ("own_dinov3_noise_ipc10", "我們自己蒸餾、自己評估", "InetOwn"),
    ):
        paths: list[Path] = [
            IMAGENETTE_EVAL_DIR / folder / f"hard_seed{seed}.json"
            for seed in (42, 43, 44)
        ]
        if not all(path.exists() for path in paths):
            missing.append(
                f"ImageNette evaluation {folder} ({sum(path.exists() for path in paths)} of 3 seeds)"
            )
            rows.append((label, PENDING_TEX, PENDING_TEX))
            macros.append(rf"\newcommand{{\{stem}}}{{{PENDING_TEX}}}")
            continue
        values: list[float] = [
            json.loads(path.read_text())["final_top1"] for path in paths
        ]
        mean: str = pm(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)))
        rows.append((label, mean, "、".join(fmt(value) for value in values)))
        macros.append(rf"\newcommand{{\{stem}}}{{{mean}}}")
    lines: list[str] = [
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}X r r@{}}",
        r"\toprule",
        r"影像 & top-1（\%） & seed 42、43、44 \\",
        r"\midrule",
        *[" & ".join(row) + r" \\" for row in rows],
        r"\bottomrule",
        r"\end{tabularx}",
    ]
    (TABLE_DIR / "imagenette.tex").write_text("\n".join(lines) + "\n")


def cost_table(classes: list[dict]) -> None:
    """Per run and GPU: wall time per class and peak memory, nv apart; resumed classes have no time."""
    nv_label: int = next(
        item["label"] for item in classes if item["short_name"] == "nv"
    )
    any_resumed: bool = False
    lines: list[str] = [
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}X l c r r r r@{}}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{每類時間（分）} & \multicolumn{2}{c}{記憶體峰值（GiB）} \\",
        r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        r"蒸餾設定 & GPU & 類別 & nv 以外平均 & nv & nv 以外最大 & nv \\",
        r"\midrule",
    ]
    for group in ("encoder", "text", "old_text"):
        for run in (run for run in DISTILLED_RUNS if run.group == group):
            records: list[dict] = [
                entry
                | {
                    "gpu": record["gpu"]
                    .replace("NVIDIA ", "")
                    .replace("GeForce ", "")
                    .replace("-SXM4-", " ")
                }
                for path in sorted((DISTILLED_DIR / run.key).glob("run-*.json"))
                for record in [json.loads(path.read_text())]
                for entry in record["classes"]
                if not entry["skipped_already_done"]
            ]
            name: str = run.drift if run.text == "無" else f"{run.drift} + {run.text}"
            if not records:
                missing.append(f"run records of {run.key}")
                lines.append(rf"{name} & {PENDING_TEX} & & & & & \\")
                continue
            for gpu in sorted({entry["gpu"] for entry in records}):
                on_gpu: list[dict] = [entry for entry in records if entry["gpu"] == gpu]
                timed: list[dict] = [
                    entry for entry in on_gpu if not entry["resumed_from_checkpoint"]
                ]
                other_time: list[float] = [
                    e["wall_seconds"] / 60 for e in timed if e["class_idx"] != nv_label
                ]
                nv_time: list[float] = [
                    e["wall_seconds"] / 60 for e in timed if e["class_idx"] == nv_label
                ]
                other_memory: list[float] = [
                    e["peak_memory_mib"] / 1024
                    for e in on_gpu
                    if e["class_idx"] != nv_label
                ]
                nv_memory: list[float] = [
                    e["peak_memory_mib"] / 1024
                    for e in on_gpu
                    if e["class_idx"] == nv_label
                ]
                resumed: int = len(on_gpu) - len(timed)
                any_resumed = any_resumed or resumed > 0
                count: str = str(len({entry["class_idx"] for entry in on_gpu}))
                cells: list[str] = [
                    name,
                    gpu,
                    count,
                    (fmt(float(np.mean(other_time)), digits=1) if other_time else "—")
                    + ("*" if resumed else ""),
                    fmt(float(np.mean(nv_time)), digits=1) if nv_time else "—",
                    fmt(max(other_memory), digits=1) if other_memory else "—",
                    fmt(max(nv_memory), digits=1) if nv_memory else "—",
                ]
                lines.append(" & ".join(cells) + r" \\")
                name = ""
            done: int = sum(
                class_done(run_key=run.key, label=item["label"]) for item in classes
            )
            if done < len(classes):
                missing.append(
                    f"distillation {run.key}: {done} of {len(classes)} classes done"
                )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabularx}")
    if any_resumed:
        lines.append(
            r"\par{\footnotesize * 有類別從 checkpoint 續跑，那一類的時間不完整，不算進平均。}"
        )
    (TABLE_DIR / "cost.tex").write_text("\n".join(lines) + "\n")


def signed(value: float, digits: int = 1) -> str:
    return f"{'+' if value >= 0 else '−'}{abs(value):.{digits}f}"


def ast_default(source: Path, class_name: str, argument: str) -> int:
    """Default value of `argument` in `class_name.__init__`, read without importing the module."""
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            init: ast.FunctionDef = next(
                item
                for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name == "__init__"
            )
            names: list[str] = [arg.arg for arg in init.args.args]
            defaults: list[ast.expr] = [None] * (
                len(names) - len(init.args.defaults)
            ) + list(init.args.defaults)
            return ast.literal_eval(defaults[names.index(argument)])
    raise KeyError(f"{class_name}.__init__({argument}) not found in {source}")


def prose_macros(
    macros: list[str],
    classes: list[dict],
    summaries: dict[str, dict],
    rows: dict[str, dict[str, str]],
) -> None:
    """Macros for every number the report text quotes outside the tables."""

    def define(name: str, value: str) -> None:
        macros.append(rf"\newcommand{{\{name}}}{{{value}}}")

    macros.append("% Prose numbers")
    for stem, value in PAPER_IN1K.items():
        define(name=f"PaperIn{stem}", value=value)

    # Distillation settings: one record per class; every DermaMNIST run must share them.
    shared: tuple[str, ...] = (
        "steps",
        "num_images",
        "augs_per_batch",
        "temps",
        "res",
        "init",
        "lr",
    )
    records: dict[str, list[dict]] = {
        run.key: [
            json.loads(path.read_text())
            for path in sorted((DISTILLED_DIR / run.key).glob("run-*.json"))
        ]
        for run in DISTILLED_RUNS
    }
    base: dict = records["dinov3_noise_ipc10"][0]["args"]
    for run_key, run_records in records.items():
        for record in run_records:
            assert all(record["args"][key] == base[key] for key in shared), run_key
    define(name="DistSteps", value=f"{base['steps']:,}")
    define(name="DistIpc", value=str(base["num_images"]))
    define(name="DistAugs", value=str(base["augs_per_batch"]))
    define(name="DistViews", value=str(base["num_images"] * base["augs_per_batch"]))
    define(name="DistTemp", value=str(base["temps"][0]))
    define(name="DistRes", value=str(base["res"]))
    define(name="DistIpcTotal", value=str(base["num_images"] * len(classes)))
    gpus: set[str] = {
        record["gpu"] for run_records in records.values() for record in run_records
    }
    define(name="NumGpuKinds", value=str(len(gpus)))

    # The main text-term run: budget and views come from its own run record.
    eg_records: list[dict] = records["mocov3_text_eg2_desc"]
    if eg_records:
        eg_args: dict = eg_records[0]["args"]
        define(name="EgBudget", value=str(eg_args["text_soft_tokens"]))
        define(name="TextViews", value=str(eg_args["text_views"]))
        define(name="TextWeight", value=f"{eg_args['text_weight']:g}")
    else:
        for name in ("EgBudget", "TextViews", "TextWeight"):
            define(name=name, value=PENDING_TEX)
    for record in records["mocov3_text_siglip2_desc"]:
        assert eg_records and record["args"]["text_views"] == eg_args["text_views"]
    probe: dict = json.loads(EG2_PROBE.read_text())
    define(name="EgDefaultBudget", value=str(probe["select_tokens"]))
    define(
        name="EgLowBudget",
        value=str(probe["separability"]["embeddinggemma2_t70"]["soft_tokens"]),
    )

    # Classes and splits.
    names: list[str] = [item["short_name"] for item in classes]
    define(name="NumClasses", value=str(len(classes)))
    for split in ("val", "test"):
        define(
            name=f"Count{split.title()}",
            value=f"{sum(item['counts'][split] for item in classes):,}",
        )
        for item in classes:
            define(
                name=f"{split.title()}{item['short_name'].title()}",
                value=f"{item['counts'][split]:,}",
            )
    nv: dict = next(item for item in classes if item["short_name"] == "nv")
    define(
        name="NvShare",
        value=fmt(
            100 * nv["counts"]["train"] / sum(i["counts"]["train"] for i in classes), 1
        ),
    )
    define(
        name="AlwaysNvTest",
        value=fmt(
            100 * nv["counts"]["test"] / sum(i["counts"]["test"] for i in classes), 1
        ),
    )

    # Evaluation settings.
    dino: dict = summaries["dinov3_noise_ipc10"]
    define(name="EvalSeeds", value=str(dino["num_seeds"]))
    define(name="EvalSeedList", value=f"{min(dino['seeds'])}–{max(dino['seeds'])}")
    define(name="EvalEpochs", value=f"{dino['epochs']:,}")
    define(name="EvalSeconds", value=f"{dino['wall_seconds_mean']:.0f}")
    pooled = random_pooled(rows=rows, name="test_balanced_accuracy")
    for run_key, stem in (
        ("dinov3_noise_ipc10", "Dino"),
        ("mocov3_noise_ipc10", "Moco"),
    ):
        if pooled is None or run_key not in rows:
            define(name=f"{stem}MinusRandom", value=PENDING_TEX)
            continue
        define(
            name=f"{stem}MinusRandom",
            value=signed(
                float(rows[run_key]["test_balanced_accuracy_mean"]) - pooled[0], 2
            ),
        )

    # Differences between two runs, test balanced accuracy (first minus second).
    for first_key, second_key, stem in (
        ("mocov3_text_eg2_desc", "mocov3_noise_ipc10", "MocoEgMinusMoco"),
        ("mocov3_text_siglip2_desc", "mocov3_noise_ipc10", "MocoSiglipMinusMoco"),
        ("mocov3_text_eg2_desc", "mocov3_text_siglip2_desc", "MocoEgMinusMocoSiglip"),
        ("siglip2_text_desc", "siglip2_noise_ipc10", "SiglipDescMinusSiglip"),
        ("siglip2_text_bank", "siglip2_noise_ipc10", "SiglipBankMinusSiglip"),
        ("mocov3_noise_ipc10", "dinov3_noise_ipc10", "MocoMinusDino"),
    ):
        if first_key not in rows or second_key not in rows:
            define(name=stem, value=PENDING_TEX)
            continue
        define(
            name=stem,
            value=signed(
                float(rows[first_key]["test_balanced_accuracy_mean"])
                - float(rows[second_key]["test_balanced_accuracy_mean"]),
                2,
            ),
        )

    # Same-config rerun of one evaluation.
    first, second = (json.loads(path.read_text()) for path in RERUN_PAIR)
    assert first["selection"] == second["selection"]
    assert (first["seed"], first["epochs"]) == (second["seed"], second["epochs"])
    assert {k: v for k, v in first["config"].items() if k != "train_dir"} == {
        k: v for k, v in second["config"].items() if k != "train_dir"
    }
    first_bal: float = first["test"]["balanced_accuracy"]
    second_bal: float = second["test"]["balanced_accuracy"]
    define(name="RerunFirst", value=fmt(first_bal))
    define(name="RerunSecond", value=fmt(second_bal))
    # From the printed values, so the three macros agree on the page.
    define(
        name="RerunDiff",
        value=fmt(abs(float(fmt(first_bal)) - float(fmt(second_bal)))),
    )

    # Per-class test recall: every run, plus the mean and range of the random sets.
    for item in names:
        stem: str = item.title()
        for run in [FULL_RUN, *DISTILLED_RUNS]:
            define(
                name=f"Recall{run.macro}{stem}",
                value=fmt(summaries[run.key]["test"][f"recall/{item}"]["mean"], 1)
                if run.key in summaries
                else PENDING_TEX,
            )
        if all(run.key in summaries for run in RANDOM_RUNS):
            means: list[float] = [
                summaries[run.key]["test"][f"recall/{item}"]["mean"]
                for run in RANDOM_RUNS
            ]
            define(name=f"RecallRandom{stem}", value=fmt(float(np.mean(means)), 1))
            define(name=f"RecallRandomMin{stem}", value=fmt(min(means), 1))
            define(name=f"RecallRandomMax{stem}", value=fmt(max(means), 1))

    # EmbeddingGemma 2 probe: all-description comparison with SigLIP 2, intervals.
    intervals: dict = probe["ci95_balanced_accuracy_and_auroc"]
    for source, stem in (
        ("descriptions", "Desc"),
        ("descriptions_pilot", "Pilot"),
        ("class_names", "Names"),
    ):
        pair: dict = probe["comparison"][source]
        eg: dict = pair["embeddinggemma2"]
        sig: dict = pair["siglip2"]
        (bal_low, bal_high), (auroc_low, auroc_high) = intervals[f"text {source}"]
        define(name=f"ProbeEg{stem}BalAcc", value=fmt(eg["balanced_accuracy"], 1))
        define(name=f"ProbeSiglip{stem}BalAcc", value=fmt(sig["balanced_accuracy"], 1))
        define(
            name=f"Probe{stem}BalDiff",
            value=signed(eg["balanced_accuracy"] - sig["balanced_accuracy"]),
        )
        define(
            name=f"Probe{stem}BalCi", value=f"{signed(bal_low)} 到 {signed(bal_high)}"
        )
        define(
            name=f"Probe{stem}AurocDiff",
            value=signed(eg["mean_auroc"] - sig["mean_auroc"]),
        )
        define(
            name=f"Probe{stem}AurocCi",
            value=f"{signed(auroc_low)} 到 {signed(auroc_high)}",
        )
        for index, item in enumerate(names):
            define(
                name=f"ProbeEg{stem}Auroc{item.title()}",
                value=f"{eg['auroc'][index]:.0f}",
            )
            define(
                name=f"ProbeSiglip{stem}Auroc{item.title()}",
                value=f"{sig['auroc'][index]:.0f}",
            )
    # Budget-70 smoke check with all descriptions: per-class AUROC (no interval).
    smoke_auroc: dict = json.loads(EG2_SMOKE_AUROC.read_text())
    low_budget: int = probe["separability"]["embeddinggemma2_t70"]["soft_tokens"]
    for index, item in enumerate(names):
        define(
            name=f"ProbeEgLowDescAuroc{item.title()}",
            value=f"{smoke_auroc[f't{low_budget}_descriptions']['auroc'][index]:.0f}",
        )
    separability: dict = probe["separability"]
    linear_diff: float = (
        separability[f"embeddinggemma2_t{probe['select_tokens']}"]["linear_probe"][
            "balanced_accuracy"
        ]
        - separability["siglip2"]["linear_probe"]["balanced_accuracy"]
    )
    (linear_low, linear_high), _ = intervals["probe vs siglip2"]
    define(name="ProbeLinearDiff", value=signed(linear_diff))
    define(name="ProbeLinearCi", value=f"{signed(linear_low)} 到 {signed(linear_high)}")
    q4_encoders: dict = json.loads(TEXT_PROBE_Q4.read_text())["encoders"]
    define(name="ProbeTrainImages", value=f"{q4_encoders['dinov3']['n_train']:,}")
    bank: dict = q4_encoders["siglip2"]["image_bank_max"]
    define(name="ProxySiglipThirty", value=fmt(bank["30"]["mean_auroc_mean"], 1))
    define(name="ProxySiglipFour", value=fmt(bank["4"]["mean_auroc_mean"], 1))

    # Two-encoder smoke runs: cosine at the first and last logged step.
    joint: dict = json.loads(EG2_JOINT.read_text())["runs"]
    smoke_args: dict[str, dict] = {
        run_name: json.loads(next(folder.glob("run-*.json")).read_text())["args"]
        for run_name, folder in EG2_JOINT_RECORDS.items()
    }
    tiny: float = smoke_args["df-eg2-v10-w1e-6"]["text_weight"]
    assert smoke_args["df-eg2-v10-w1"]["text_weight"] == 1.0
    for run_args in smoke_args.values():
        # These records predate --text_soft_tokens, so the encoder ran at its default budget.
        assert run_args.get("text_soft_tokens") is None
    define(
        name="SmokeBudget",
        value=str(
            ast_default(
                source=EG2_SOURCE,
                class_name="EmbeddingGemma2Image",
                argument="soft_tokens",
            )
        ),
    )
    define(name="SmokeSteps", value=str(smoke_args["df-eg2-v10-w1"]["steps"]))
    define(name="TinyWeight", value=rf"10\textsuperscript{{−{round(-np.log10(tiny))}}}")
    for run_name, stem in (
        ("df-eg2-v10-w1", "CosEgDf"),
        ("df-eg2-v10-w1e-6", "CosEgDfTiny"),
        ("nv-eg2-v10", "CosEgNv"),
        ("nv-siglip2-v10", "CosSigNv"),
    ):
        cos: dict[str, float] = joint[run_name]["cos"]
        steps: list[str] = sorted(cos, key=int)
        define(name=f"{stem}Start", value=f"{cos[steps[0]]:.4f}")
        define(name=f"{stem}End", value=f"{cos[steps[-1]]:.4f}")
        define(name=f"{stem}Rise", value=f"{cos[steps[-1]] - cos[steps[0]]:.3f}")
    # Projected minutes per class for 10,000 steps (largest class nv, 10 text views).
    for run_name, stem in (
        ("nv-eg2-v10", "SmokeEgNvMin"),
        ("nv-siglip2-v10", "SmokeSigNvMin"),
        ("nv-mocov3-only", "SmokeMocoNvMin"),
    ):
        define(name=stem, value=f"{joint[run_name]['projected_10000_steps_min']:.0f}")
    define(
        name="SmokeMocoStepSeconds",
        value=f"{joint['nv-mocov3-only']['sec_per_100_steps'] / 100:.2f}",
    )

    # EmbeddingGemma 2 alone, all 100 views per step, bf16, 10 views per pass.
    for entry in json.loads(EG2_GATE.read_text())["bench"]:
        if entry["precision"] != "bf16" or entry["chunk"] != 10:
            continue
        seconds: float = float(np.median(entry["seconds_per_step"]))
        stem = {70: "Low", 140: "Mid", 280: "High"}[entry["budget"]]
        define(name=f"GateSeconds{stem}", value=fmt(seconds, 1))
        define(name=f"GateHours{stem}", value=fmt(seconds * base["steps"] / 3600, 1))

    # Descriptions.
    lines: list[dict] = [
        json.loads(line) for line in DESCRIPTIONS.read_text().splitlines() if line
    ]
    models: set[str] = {line["model"] for line in lines}
    per_call: set[int] = {line["images_per_call"] for line in lines}
    assert len(models) == 1 and len(per_call) == 1, (models, per_call)
    define(name="NumDescriptions", value=f"{len(lines):,}")
    define(
        name="DescModel",
        value={"claude-opus-5-5": "Claude Opus 5.5"}[models.pop()],
    )
    define(name="DescPerCall", value=str(per_call.pop()))
    pilot_labels: list[int] = [
        json.loads(line)["label"]
        for line in PILOT_DESCRIPTIONS.read_text().splitlines()
        if line
    ]
    per_class: set[int] = {pilot_labels.count(label) for label in set(pilot_labels)}
    assert len(per_class) == 1, per_class
    define(name="PilotCount", value=str(len(pilot_labels)))
    define(name="PilotPerClass", value=str(per_class.pop()))

    # ImageNette: seeds of our own distillation that are evaluated so far.
    own: int = sum(
        (
            IMAGENETTE_EVAL_DIR / "own_dinov3_noise_ipc10" / f"hard_seed{seed}.json"
        ).exists()
        for seed in (42, 43, 44)
    )
    define(name="InetOwnDone", value=str(own))

    # Caption note of the nv comparison figure: only while some run has no nv images yet.
    nv_label: int = nv["label"]
    unfinished: bool = any(
        not class_done(run_key=run.key, label=nv_label) for run in DISTILLED_RUNS
    )
    define(
        name="ComparePendingNote",
        value="灰色列是還沒蒸餾完的實驗。" if unfinished else "",
    )


def check_font() -> None:
    font_manager.findfont(
        font_manager.FontProperties(family="SF Pro Text"), fallback_to_default=False
    )


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    check_font()
    classes: list[dict] = load_classes()
    classes_by_name: dict[str, dict] = {item["short_name"]: item for item in classes}
    macros: list[str] = [
        "% Generated by report/make_figures.py; do not edit. Percent unless noted.",
        r"\providecommand{\pending}{\textcolor{red}{待補}}",
    ]

    rows: dict[str, dict[str, str]] = run_results_table()
    summaries: dict[str, dict] = load_summaries()
    main_table(rows=rows, macros=macros)
    probe_table(macros=macros)
    imagenette_table(macros=macros)
    cost_table(classes=classes)
    for item in classes:
        macros.append(
            rf"\newcommand{{\Count{item['short_name'].title()}}}{{{item['counts']['train']:,}}}"
        )
    macros.append(
        rf"\newcommand{{\CountTotal}}{{{sum(item['counts']['train'] for item in classes):,}}}"
    )
    prose_macros(macros=macros, classes=classes, summaries=summaries, rows=rows)
    (TABLE_DIR / "numbers.tex").write_text("\n".join(macros) + "\n")

    class_counts_figure(classes=classes)
    recall_figure(summaries=summaries, classes=classes)
    grids: list[str] = [
        run.key
        for run in DISTILLED_RUNS
        if grid_figure(run=run, classes_by_name=classes_by_name)
    ]
    for run in DISTILLED_RUNS:
        if run.key not in grids:
            missing.append(f"distilled images of {run.key} (no grid figure)")
    for name in GRID_CLASSES:
        compare_figure(name=name, classes_by_name=classes_by_name)

    print(f"[report] tables in {TABLE_DIR}, figures in {FIG_DIR}")
    print(f"[report] grid figures: {', '.join(grids) if grids else 'none'}")
    if missing:
        print(f"[report] missing ({len(missing)}), rerun when they arrive:")
        for item in missing:
            print(f"  - {item}")


if __name__ == "__main__":
    main()
