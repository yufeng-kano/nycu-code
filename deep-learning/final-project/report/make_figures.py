"""Build every report table and figure from the result files; no number is typed by hand.

Run from the project root (CPU only, the main environment has no matplotlib):
    uv run --no-sync --with matplotlib python report/make_figures.py

Runs whose results are not there yet are skipped and listed on stdout. Tables show a
red placeholder (\\pending) and figures show "pending" for them, so rerunning the script
after the results arrive fills them in. numbers.tex also defines \\ifDone<macro> per run,
so main.tex can word a sentence for both states, and settings with several distillation
seeds (Arm) are pooled over the runs that are done.

Completion rules: a DermaMNIST evaluation needs summary.json, an ImageNette evaluation
needs all three hard_seed*.json, a distilled class needs its "done" file.

Outputs:
  tables/results_table.md, .csv  dermadrift.results_table, written here instead of outputs/tables
  tables/main_results.tex        test and val metrics of every DermaMNIST run, by group, with
                                 the pooled random sets and the pooled no-text MoCo-v3 runs
  tables/probe.tex               feature probe on val (linear probe, k-NN, text AUROC)
  tables/imagenette.tex          ImageNette reproduction
  tables/cost.tex                distillation time and peak memory from the run records; time
                                 excludes classes resumed from a checkpoint (marked *)
  tables/machines.tex            GPU that distilled each class of each run, from the run records
  tables/numbers.tex             \\newcommand macros with the key numbers for the text
  figures/class_counts.pdf       training images per class
  figures/recall.pdf             per-class test recall of the encoders vs random selection
  figures/recall_text.pdf        per-class test recall of the text-term settings vs the
                                 three no-text MoCo-v3 runs
  figures/text_band.pdf          test balanced accuracy of every text-term run vs the band
                                 of the three no-text MoCo-v3 runs
  figures/confusion.pdf          pooled test confusion of the no-text MoCo-v3 runs and each
                                 text-term setting minus it
  figures/grid_<run>.pdf         10 synthetic images of nv, mel, df next to real images, per run
  figures/compare.pdf            real images and each setting's first synthetic images of nv
                                 and vasc
"""

import ast
import csv
import json
import os
import re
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
PAPER_IMAGENETTE: str = "56.4~±~0.8"  # ~: no line break inside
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
    group: str  # control, encoder, moco_rerun, text, old_text
    drift: str  # LaTeX: drifting encoder or the training set
    text: str  # LaTeX: text term
    color: str = INK
    marker: str = "o"
    distill_seed: int | None = None  # --seed of the distillation; None is the default
    compare: bool = True  # one run per setting: rows of the compare and cost figures


@dataclass(frozen=True)
class Arm:
    """One setting distilled once or more with different distillation seeds."""

    stem: str  # LaTeX macro stem (letters only)
    label: str  # English figure label
    runs: tuple[str, ...]  # run keys; the first is the default distillation seed
    color: str
    marker: str


RANDOM_RUNS: list[Run] = [
    Run(
        key=f"random_ipc10_s{seed}",
        macro=f"Random{letter}",
        label=f"random s{seed}",
        group="control",
        drift=f"隨機挑選（挑選種子 {seed}）",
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
        key="mocov3_noise_ipc10_seed100",
        macro="MocoRerunA",
        label="MoCo-v3, seed 100",
        group="moco_rerun",
        drift="MoCo-v3",
        text="無",
        color=AQUA,
        marker="^",
        distill_seed=100,
        compare=False,
    ),
    Run(
        key="mocov3_noise_ipc10_seed200",
        macro="MocoRerunB",
        label="MoCo-v3, seed 200",
        group="moco_rerun",
        drift="MoCo-v3",
        text="無",
        color=AQUA,
        marker="^",
        distill_seed=200,
        compare=False,
    ),
    Run(
        key="mocov3_text_eg2_desc",
        macro="MocoEg",
        label="MoCo-v3 + EG2 desc.",
        group="text",
        drift="MoCo-v3",
        text="EG2，逐張描述",
        color=GREEN,
        marker="v",
    ),
    Run(
        key="mocov3_text_eg2_desc_seed100",
        macro="MocoEgRerun",
        label="MoCo-v3 + EG2 desc., seed 100",
        group="text",
        drift="MoCo-v3",
        text="EG2，逐張描述",
        color=GREEN,
        marker="v",
        distill_seed=100,
        compare=False,
    ),
    Run(
        key="mocov3_text_siglip2_desc",
        macro="MocoSiglip",
        label="MoCo-v3 + SigLIP 2 desc.",
        group="text",
        drift="MoCo-v3",
        text="SigLIP 2，逐張描述",
        color=MAGENTA,
        marker="P",
    ),
    Run(
        key="mocov3_text_siglip2_desc_seed100",
        macro="MocoSiglipRerun",
        label="MoCo-v3 + SigLIP 2 desc., seed 100",
        group="text",
        drift="MoCo-v3",
        text="SigLIP 2，逐張描述",
        color=MAGENTA,
        marker="P",
        distill_seed=100,
        compare=False,
    ),
    Run(
        key="mocov3_text_siglip2_desc_decay",
        macro="MocoSiglipDecay",
        label="MoCo-v3 + SigLIP 2 desc.,\nweight 1 to 0",
        group="text",
        drift="MoCo-v3",
        text="SigLIP 2，逐張描述，權重 1~→~0",
        color=ORANGE,
        marker="D",
    ),
    Run(
        key="mocov3_text_siglip2_bank",
        macro="MocoSiglipBank",
        label="MoCo-v3 + SigLIP 2\nclass bank",
        group="text",
        drift="MoCo-v3",
        text="SigLIP 2，類別文字庫",
        color=VIOLET,
        marker="s",
    ),
    Run(
        key="siglip2_text_desc",
        macro="SiglipDesc",
        label="SigLIP 2 + own desc.",
        group="old_text",
        drift="SigLIP 2",
        text="同一個 SigLIP 2，逐張描述",
        color=INK,
        marker="o",
    ),
    Run(
        key="siglip2_text_bank",
        macro="SiglipBank",
        label="SigLIP 2 + own\nclass bank",
        group="old_text",
        drift="SigLIP 2",
        text="同一個 SigLIP 2，類別文字庫",
        color=INK,
        marker="o",
    ),
]
ALL_EVAL_RUNS: list[Run] = RANDOM_RUNS + [FULL_RUN] + DISTILLED_RUNS
RUN_BY_KEY: dict[str, Run] = {run.key: run for run in ALL_EVAL_RUNS}
GROUP_TITLES: dict[str, str] = {
    "encoder": "蒸餾，沒有文字項：換 drifting 的 encoder",
    "moco_rerun": "MoCo-v3 換蒸餾種子重跑（同上一段的 MoCo-v3，只換種子）",
    "text": "MoCo-v3 drifting，另一個凍結的圖文 encoder 算文字項",
    "old_text": "舊設計：SigLIP 2 同時負責 drifting 和文字項",
}

# Settings whose runs are pooled in the text-term comparison. The baseline is the
# no-text MoCo-v3 distilled with three distillation seeds; its spread is the noise floor.
BASE_ARM: Arm = Arm(
    stem="Base",
    label="MoCo-v3, no text",
    runs=(
        "mocov3_noise_ipc10",
        "mocov3_noise_ipc10_seed100",
        "mocov3_noise_ipc10_seed200",
    ),
    color=AQUA,
    marker="^",
)
TEXT_ARMS: list[Arm] = [
    Arm(
        stem="EgArm",
        label="+ EG2 desc.",
        runs=("mocov3_text_eg2_desc", "mocov3_text_eg2_desc_seed100"),
        color=GREEN,
        marker="v",
    ),
    Arm(
        stem="SigArm",
        label="+ SigLIP 2 desc.",
        runs=("mocov3_text_siglip2_desc", "mocov3_text_siglip2_desc_seed100"),
        color=MAGENTA,
        marker="P",
    ),
    Arm(
        stem="DecayArm",
        label="+ SigLIP 2 desc., weight 1 to 0",
        runs=("mocov3_text_siglip2_desc_decay",),
        color=ORANGE,
        marker="D",
    ),
    Arm(
        stem="BankArm",
        label="+ SigLIP 2 class bank",
        runs=("mocov3_text_siglip2_bank",),
        color=VIOLET,
        marker="s",
    ),
]
# Pooled confusion matrices quoted in the text: arm stem and its runs.
CONFUSION_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("Random", tuple(run.key for run in RANDOM_RUNS)),
    (BASE_ARM.stem, BASE_ARM.runs),
    *[(arm.stem, arm.runs) for arm in TEXT_ARMS],
    ("Siglip", ("siglip2_noise_ipc10",)),
    ("Clip", ("clip_noise_ipc10",)),
    ("SiglipDesc", ("siglip2_text_desc",)),
    ("SiglipBank", ("siglip2_text_bank",)),
]
# Machine of each distilled class, keyed on the GPU name in the run record (Colab
# hostnames are random container ids). Short cell text and a light cell tint.
MACHINES: dict[str, tuple[str, str]] = {
    "NVIDIA GeForce RTX 3090 Ti": ("3090 Ti", "FFFFFF"),
    "NVIDIA GeForce RTX 5070 Ti": ("5070 Ti", "E6F0FB"),
    "NVIDIA GB10": ("GB10", "FDE9DD"),
    "NVIDIA L4": ("L4", "E4F5EF"),
    "NVIDIA A100-SXM4-40GB": ("A100", "ECE7FB"),
}
# Cross-machine check: MoCo-v3, no text, class 3, same seed, 300 steps, PNG pixels 0-255.
XENV_DIFF: Path = ROOT / "outputs" / "smoke" / "gb10" / "xenv_pixel_diff.json"
LOG_DIR: Path = ROOT / "outputs" / "logs"
COMPARE_CLASSES: list[str] = ["nv", "vasc"]
COMPARE_PER_CLASS: int = 5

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
checks: list[
    str
] = []  # results that make a sentence of main.tex wrong; printed at the end


def fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def pm(mean: float, std: float | None) -> str:
    # Non-breaking spaces, so a mean and its std never split across lines.
    return fmt(mean) if std is None else f"{fmt(mean)}~±~{fmt(std)}"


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


def printed(rows: dict[str, dict[str, str]], key: str, name: str) -> float:
    """A run's mean as the tables print it (two decimals), so text and tables agree."""
    return float(fmt(float(rows[key][f"{name}_mean"])))


def pooled(
    rows: dict[str, dict[str, str]], keys: list[str] | tuple[str, ...], name: str
) -> tuple[float, float, float] | None:
    """Mean of several runs' printed means, and their min and max; None if one is missing."""
    if any(key not in rows for key in keys):
        return None
    means: list[float] = [printed(rows=rows, key=key, name=name) for key in keys]
    return float(np.mean(means)), min(means), max(means)


def random_pooled(
    rows: dict[str, dict[str, str]], name: str
) -> tuple[float, float, float] | None:
    """Mean of the three random sets' means, and the min and max of those means."""
    return pooled(rows=rows, keys=[run.key for run in RANDOM_RUNS], name=name)


def run_name(run: Run) -> str:
    """LaTeX name of a set of training images in the tables."""
    if run.distill_seed is None:
        return run.drift
    return f"{run.drift}，蒸餾種子 {run.distill_seed}"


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
        r"\begin{tabularx}{\linewidth}{@{}l >{\raggedright\arraybackslash}X r r r@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{測試集} & 驗證集 \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-5}",
        r"訓練影像 & 文字項 & balanced acc. & accuracy & balanced acc. \\",
    ]

    def run_line(run: Run) -> str:
        if run.key not in rows:
            cells: list[str] = [PENDING_TEX] * 3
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
            macros.append(rf"\newcommand{{\{run.macro}Seeds}}{{{row['seeds']}}}")
            macros.append(
                rf"\newcommand{{\{run.macro}Epochs}}{{{int(row['epochs']):,}}}"
            )
            macros.append(
                rf"\newcommand{{\{run.macro}TrainImages}}{{{int(row['train_images']):,}}}"
            )
        return " & ".join([run_name(run=run), run.text, *cells]) + r" \\"

    def pooled_lines(
        keys: list[str] | tuple[str, ...], stem: str, title: str
    ) -> list[str]:
        """Bold mean row and range row of several runs; macros \\<stem><column>Mean, Min, Max."""
        means: list[str] = []
        ranges: list[str] = []
        for column in columns:
            result = pooled(rows=rows, keys=keys, name=column)
            if result is None:
                means.append(PENDING_TEX)
                ranges.append(PENDING_TEX)
                macros.extend(
                    rf"\newcommand{{\{stem}{suffix[column]}{stat}}}{{{PENDING_TEX}}}"
                    for stat in ("Mean", "Min", "Max")
                )
                continue
            mean, low, high = result
            means.append(rf"\textbf{{{fmt(mean)}}}")
            ranges.append(f"{fmt(low)}–{fmt(high)}")
            macros.append(rf"\newcommand{{\{stem}{suffix[column]}Mean}}{{{fmt(mean)}}}")
            macros.append(rf"\newcommand{{\{stem}{suffix[column]}Min}}{{{fmt(low)}}}")
            macros.append(rf"\newcommand{{\{stem}{suffix[column]}Max}}{{{fmt(high)}}}")
        return [
            rf"\textbf{{{title}}} & — & " + " & ".join(means) + r" \\",
            r"\quad 平均的範圍 & — & " + " & ".join(ranges) + r" \\",
        ]

    def header(title: str) -> list[str]:
        return [
            r"\midrule",
            rf"\multicolumn{{5}}{{@{{}}l}}{{\color{{muted}}{title}}} \\",
        ]

    lines += header(title="對照：真實影像")
    lines += [run_line(run=run) for run in RANDOM_RUNS]
    lines += pooled_lines(
        keys=[run.key for run in RANDOM_RUNS],
        stem="Random",
        title="隨機挑選，三組平均",
    )
    lines.append(run_line(run=FULL_RUN))
    for group in ("encoder", "moco_rerun", "text", "old_text"):
        lines += header(title=GROUP_TITLES[group])
        lines += [run_line(run=run) for run in DISTILLED_RUNS if run.group == group]
        if group == "moco_rerun":
            lines += pooled_lines(
                keys=BASE_ARM.runs,
                stem=BASE_ARM.stem,
                title="MoCo-v3，三次平均",
            )
    lines += [r"\bottomrule", r"\end{tabularx}"]
    (TABLE_DIR / "main_results.tex").write_text("\n".join(lines) + "\n")


def class_order(classes: list[dict]) -> list[str]:
    """Class short names from the largest to the smallest training class."""
    return [
        item["short_name"]
        for item in sorted(classes, key=lambda item: -item["counts"]["train"])
    ]


def recall_axis(axis: plt.Axes, classes: list[dict], title: str) -> None:
    """Ticks, limits and labels shared by the per-class recall panels."""
    counts: dict[str, int] = {
        item["short_name"]: item["counts"]["train"] for item in classes
    }
    names: list[str] = class_order(classes=classes)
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


def recall_band(
    axis: plt.Axes,
    summaries: dict[str, dict],
    names: list[str],
    keys: list[str] | tuple[str, ...],
    color: str,
    label: str,
) -> None:
    """Per class: a band from the lowest to the highest run mean, and a line at their mean."""
    if any(key not in summaries for key in keys):
        return
    for index, name in enumerate(names):
        means: list[float] = [
            summaries[key]["test"][f"recall/{name}"]["mean"] for key in keys
        ]
        axis.add_patch(
            Rectangle(
                xy=(index - 0.42, min(means)),
                width=0.84,
                height=max(means) - min(means),
                facecolor=color,
                edgecolor="none",
                zorder=1,
            )
        )
        axis.plot(
            [index - 0.42, index + 0.42],
            [np.mean(means)] * 2,
            color=INK_SECONDARY,
            linewidth=0.9,
            zorder=2,
        )
    axis.add_patch(
        Rectangle(xy=(0, 0), width=0, height=0, facecolor=color, label=label)
    )


def recall_figure(summaries: dict[str, dict], classes: list[dict]) -> None:
    """Per-class test recall of the encoders without text, against random selection."""
    names: list[str] = class_order(classes=classes)
    runs: list[Run] = [run for run in DISTILLED_RUNS if run.group == "encoder"]
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH, 2.05))
    recall_band(
        axis=axis,
        summaries=summaries,
        names=names,
        keys=[run.key for run in RANDOM_RUNS],
        color=RANDOM_FILL,
        label="random real images:\nrange of the 3 sets, line = mean",
    )
    if FULL_RUN.key in summaries:
        for index, name in enumerate(names):
            axis.plot(
                [index - 0.42, index + 0.42],
                [summaries[FULL_RUN.key]["test"][f"recall/{name}"]["mean"]] * 2,
                color=INK,
                linewidth=0.9,
                linestyle=(0, (3, 2)),
                zorder=2,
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
    offsets: np.ndarray = np.linspace(-0.27, 0.27, num=len(runs))
    for offset, run in zip(offsets, runs, strict=True):
        if run.key not in summaries:
            axis.plot([], [], color=run.color, marker=run.marker, linestyle="none")
            continue
        for index, name in enumerate(names):
            values: list[float] = summaries[run.key]["test"][f"recall/{name}"]["values"]
            axis.plot(
                [index + offset] * 2,
                [min(values), max(values)],
                color=run.color,
                linewidth=1.0,
                zorder=3,
            )
        axis.plot(
            [index + offset for index in range(len(names))],
            [summaries[run.key]["test"][f"recall/{name}"]["mean"] for name in names],
            color=run.color,
            marker=run.marker,
            linestyle="none",
            markersize=5.5 if run.marker in "^vP" else 4.5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=4,
            label=run.label,
        )
    recall_axis(
        axis=axis,
        classes=classes,
        title="Marker: mean of 5 training seeds; bar: min to max",
    )
    figure.tight_layout()
    figure.savefig(FIG_DIR / "recall.pdf")
    plt.close(figure)


def arm_runs(arm: Arm, summaries: dict[str, dict]) -> list[str]:
    """Runs of a setting whose evaluation is done."""
    return [key for key in arm.runs if key in summaries]


def arm_label(arm: Arm, done: int) -> str:
    """Figure label with the number of runs it pools; says so when a rerun is pending."""
    label: str = f"{arm.label}\n({'mean of ' if done > 1 else ''}{done} run{'s' if done > 1 else ''}"
    if done < len(arm.runs):
        label += f", {len(arm.runs) - done} pending"
    return label + ")"


def recall_text_figure(summaries: dict[str, dict], classes: list[dict]) -> None:
    """Per-class test recall of the text-term settings against the three no-text MoCo-v3 runs."""
    names: list[str] = class_order(classes=classes)
    arms: list[Arm] = TEXT_ARMS
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH, 2.05))
    recall_band(
        axis=axis,
        summaries=summaries,
        names=names,
        keys=BASE_ARM.runs,
        color="#cfeee6",
        label="MoCo-v3, no text:\nrange of the 3 runs, line = mean",
    )
    offsets: np.ndarray = np.linspace(-0.22, 0.22, num=len(arms))
    for offset, arm in zip(offsets, arms, strict=True):
        keys: list[str] = arm_runs(arm=arm, summaries=summaries)
        if not keys:
            axis.plot(
                [],
                [],
                color=arm.color,
                marker=arm.marker,
                linestyle="none",
                label=f"{arm.label}\n(pending)",
            )
            continue
        means: np.ndarray = np.array(
            [
                [summaries[key]["test"][f"recall/{name}"]["mean"] for name in names]
                for key in keys
            ]
        )
        if len(keys) > 1:
            for index in range(len(names)):
                axis.plot(
                    [index + offset] * 2,
                    [means[:, index].min(), means[:, index].max()],
                    color=arm.color,
                    linewidth=1.0,
                    zorder=3,
                )
        axis.plot(
            [index + offset for index in range(len(names))],
            means.mean(axis=0),
            color=arm.color,
            marker=arm.marker,
            linestyle="none",
            markersize=5.5 if arm.marker in "^vP" else 4.5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=4,
            label=arm_label(arm=arm, done=len(keys)),
        )
    recall_axis(
        axis=axis,
        classes=classes,
        title="Marker: mean over runs of the 5-seed mean; bar: lowest to highest run",
    )
    figure.tight_layout()
    figure.savefig(FIG_DIR / "recall_text.pdf")
    plt.close(figure)


def text_band_figure(summaries: dict[str, dict]) -> None:
    """Test balanced accuracy of every run of the text-term settings, against the
    band of the three no-text MoCo-v3 runs. Error bar: std over training seeds."""
    rows: list[tuple[str, tuple[str, ...], str, str]] = [
        (
            "random real images",
            tuple(run.key for run in RANDOM_RUNS),
            INK_SECONDARY,
            "o",
        ),
        ("MoCo-v3, no text", BASE_ARM.runs, BASE_ARM.color, BASE_ARM.marker),
        *[(arm.label, arm.runs, arm.color, arm.marker) for arm in TEXT_ARMS],
    ]
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH, 2.25))
    if all(key in summaries for key in BASE_ARM.runs):
        means: list[float] = [
            summaries[key]["test"]["balanced_accuracy"]["mean"] for key in BASE_ARM.runs
        ]
        axis.axvspan(min(means), max(means), color="#cfeee6", zorder=0, linewidth=0)
        axis.axvline(
            float(np.mean(means)),
            color=AQUA,
            linewidth=0.8,
            linestyle=(0, (3, 2)),
            zorder=1,
        )
        axis.text(
            x=float(np.mean(means)),
            y=-0.75,
            s="band: lowest to highest no-text MoCo-v3 run; dashed: their mean",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=INK_SECONDARY,
        )
    pending_x: float = 44.6
    for row, (label, keys, color, marker) in enumerate(rows):
        spread: np.ndarray = (
            np.linspace(-0.18, 0.18, num=len(keys)) if len(keys) > 1 else np.zeros(1)
        )
        for position, key in zip(spread, keys, strict=True):
            run: Run = RUN_BY_KEY[key]
            if key not in summaries:
                axis.text(
                    x=pending_x,
                    y=row + position,
                    s=f"pending: {'rerun, seed ' + str(run.distill_seed) if run.distill_seed else 'not evaluated yet'}",
                    ha="left",
                    va="center",
                    fontsize=6.5,
                    color="#c0392b",
                )
                continue
            result: dict = summaries[key]["test"]["balanced_accuracy"]
            rerun: bool = run.distill_seed is not None
            axis.errorbar(
                x=result["mean"],
                y=row + position,
                xerr=result["std"],
                color=color,
                marker=marker,
                markersize=5.0 if marker in "^vP" else 4.2,
                markerfacecolor="white" if rerun else color,
                markeredgecolor=color,
                markeredgewidth=0.9,
                elinewidth=0.8,
                capsize=0,
                linestyle="none",
                zorder=3,
            )
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([row[0] for row in rows])
    axis.set_ylim(len(rows) - 0.5, -0.8)
    axis.set_xlim(34.5, 52.5)
    axis.set_xlabel("test balanced accuracy (%), mean ± std over 5 training seeds")
    axis.grid(axis="y", visible=False)
    # No legend: filled marker = default distillation seed, hollow = rerun (in the caption).
    figure.tight_layout()
    figure.savefig(FIG_DIR / "text_band.pdf")
    plt.close(figure)


def pooled_confusion(keys: list[str] | tuple[str, ...]) -> np.ndarray | None:
    """Sum of the test confusion matrices (rows true, columns predicted) over every
    training seed of every listed run; None if a run has no summary yet."""
    if any(not (EVAL_DIR / key / "summary.json").exists() for key in keys):
        return None
    matrices: list[np.ndarray] = [
        np.array(json.loads(path.read_text())["test"]["confusion_matrix"])
        for key in keys
        for path in sorted((EVAL_DIR / key).glob("seed*.json"))
    ]
    return np.sum(matrices, axis=0)


def confusion_figure(classes: list[dict], summaries: dict[str, dict]) -> None:
    """Row-normalized test confusion of the no-text MoCo-v3 runs, and each text-term
    setting minus it, in percentage points."""
    by_label: list[str] = [
        item["short_name"] for item in sorted(classes, key=lambda item: item["label"])
    ]
    names: list[str] = class_order(classes=classes)
    order: list[int] = [by_label.index(name) for name in names]

    def normalized(keys: list[str] | tuple[str, ...]) -> np.ndarray | None:
        total: np.ndarray | None = pooled_confusion(keys=keys)
        if total is None:
            return None
        total = total[np.ix_(order, order)]
        return 100 * total / total.sum(axis=1, keepdims=True)

    base: np.ndarray | None = normalized(keys=BASE_ARM.runs)
    arms: list[Arm] = TEXT_ARMS
    figure, axes = plt.subplots(
        nrows=1, ncols=1 + len(arms), figsize=(TEXT_WIDTH, 2.05)
    )
    panels: list[tuple[str, np.ndarray | None, bool]] = [
        ("(a) MoCo-v3, no text\n(3 runs pooled), row %", base, False)
    ]
    for letter, arm in zip("bcde", arms, strict=True):
        keys: list[str] = arm_runs(arm=arm, summaries=summaries)
        matrix: np.ndarray | None = normalized(keys=keys) if keys else None
        runs: str = (
            f"({len(keys)} run{'s' if len(keys) > 1 else ''}) minus (a)"
            if keys
            else "minus (a)"
        )
        panels.append(
            (
                f"({letter}) {arm.label.removeprefix('+ ').replace(', ', ',\n')}\n{runs}",
                None if matrix is None or base is None else matrix - base,
                True,
            )
        )
    for axis, (title, matrix, difference) in zip(axes, panels, strict=True):
        axis.set_title(title, loc="left", fontsize=6.5)
        axis.set_xticks(range(len(names)))
        axis.set_yticks(range(len(names)))
        axis.set_xticklabels(names, rotation=90, fontsize=6)
        axis.set_yticklabels(names if axis is axes[0] else [], fontsize=6)
        axis.tick_params(length=0, pad=1.5)
        axis.grid(visible=False)
        for spine in axis.spines.values():
            spine.set_visible(False)
        if matrix is None:
            # Empty image keeps the panel the same size as the others.
            axis.imshow(np.full((len(names), len(names)), np.nan), cmap="Blues")
            axis.text(
                x=3,
                y=3,
                s="pending",
                ha="center",
                va="center",
                fontsize=7,
                color="#c0392b",
            )
            axis.set_xlim(-0.5, 6.5)
            axis.set_ylim(6.5, -0.5)
            continue
        if difference:
            axis.imshow(matrix, cmap="RdBu_r", vmin=-20, vmax=20)
        else:
            axis.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
        for row in range(len(names)):
            for column in range(len(names)):
                value: float = matrix[row, column]
                if difference and abs(value) < 5:
                    continue
                dark: bool = abs(value) > 14 if difference else value > 55
                axis.text(
                    x=column,
                    y=row,
                    s=f"{value:+.0f}" if difference else f"{value:.0f}",
                    ha="center",
                    va="center",
                    fontsize=5.2,
                    color="white" if dark else INK,
                )
    axes[0].set_ylabel("true class", fontsize=6.5, labelpad=1)
    for axis in axes:
        axis.set_xlabel("predicted", fontsize=6.5, labelpad=1)
    figure.tight_layout(w_pad=0.6)
    figure.savefig(FIG_DIR / "confusion.pdf")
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


def compare_figure(classes_by_name: dict[str, dict]) -> None:
    """Real images, then one row per setting: the first COMPARE_PER_CLASS synthetic
    images of each class in COMPARE_CLASSES side by side (pending cells stay grey)."""
    labels: list[int] = [classes_by_name[name]["label"] for name in COMPARE_CLASSES]
    count: int = COMPARE_PER_CLASS

    def images(run_key: str) -> tuple[bool, list[np.ndarray | None]]:
        cells: list[np.ndarray | None] = []
        done: bool = True
        for label in labels:
            if run_key.startswith("random") or class_done(run_key=run_key, label=label):
                cells += thumbs(
                    folder=DISTILLED_DIR / run_key / f"{label:04d}", count=count
                )
            else:
                cells += [None] * count
                done = False
        return done, cells

    rows: list[tuple[str, bool, list[np.ndarray | None]]] = [
        ("real, random set s0", *images(run_key="random_ipc10_s0"))
    ]
    rows += [
        (run.label, *images(run_key=run.key)) for run in DISTILLED_RUNS if run.compare
    ]
    gap: float = 0.35
    width: float = count * len(labels) + gap * (len(labels) - 1)
    label_width: float = 2.7  # cells reserved left of the images for the row labels
    header: float = 0.45  # cells reserved above the images for the class names
    cell_inches: float = TEXT_WIDTH / (width + label_width)
    figure, axis = plt.subplots(
        figsize=(TEXT_WIDTH, cell_inches * (len(rows) + header) + 0.02)
    )
    for row, (label, done, cells) in enumerate(rows):
        for block in range(len(labels)):
            block_cells: list[np.ndarray | None] = cells[
                block * count : (block + 1) * count
            ]
            offset: float = block * (count + gap)
            for column, image in enumerate(block_cells):
                x: float = offset + column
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
                axis.imshow(
                    image,
                    extent=(x + 0.03, x + 0.97, row + 0.97, row + 0.03),
                    interpolation="none",
                )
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
                x=width / 2,
                y=row + 0.5,
                s="pending: not distilled yet",
                ha="center",
                va="center",
                fontsize=7,
                color="#c0392b",
            )
    for block, name in enumerate(COMPARE_CLASSES):
        info: dict = classes_by_name[name]
        axis.text(
            x=block * (count + gap) + count / 2,
            y=-0.1,
            s=f"{name} ({info['counts']['train']:,} training images), first {count} of 10",
            ha="center",
            va="bottom",
            fontsize=7,
            color=INK_SECONDARY,
        )
    axis.set_xlim(-label_width, width)
    axis.set_ylim(len(rows), -header)
    axis.set_aspect("equal")
    axis.axis("off")
    figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    figure.savefig(FIG_DIR / "compare.pdf", dpi=300)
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
        r"\par\smallskip{\raggedright\footnotesize 「—」：encoder 沒有文字端。「未做」：有文字端，但沒有做文字分析。「未量」：這個預算沒有算這一欄。"
        + (r"† 來自短測試，沒有信賴區間。" if smoke_used else "")
        + r"\par}"
    )
    (TABLE_DIR / "probe.tex").write_text("\n".join(lines) + "\n")


def imagenette_table(macros: list[str]) -> None:
    rows: list[tuple[str, str, str]] = [("論文", PAPER_IMAGENETTE, "—")]
    macros.append(rf"\newcommand{{\InetPaper}}{{{PAPER_IMAGENETTE}}}")
    for folder, label, stem in (
        ("official_dinov3_noise_ipc10", "官方釋出的影像", "InetOfficial"),
        ("own_dinov3_noise_ipc10", "自己蒸餾的影像", "InetOwn"),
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
        r"\begin{tabular}{@{}l r r@{}}",
        r"\toprule",
        r"影像 & top-1（\%） & 訓練種子 42、43、44 \\",
        r"\midrule",
        *[" & ".join(row) + r" \\" for row in rows],
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (TABLE_DIR / "imagenette.tex").write_text("\n".join(lines) + "\n")


def cost_table(classes: list[dict], macros: list[str]) -> None:
    """Per run and GPU: wall time per class and peak memory, nv apart; resumed classes have no time.
    Minutes on the local RTX 3090 Ti also go to macros \\Cost<run>NvMin and \\Cost<run>OtherMin."""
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
        for run in (
            run for run in DISTILLED_RUNS if run.group == group and run.compare
        ):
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
                if gpu == "RTX 3090 Ti":
                    for stem, times in (("Nv", nv_time), ("Other", other_time)):
                        if times:
                            macros.append(
                                rf"\newcommand{{\Cost{run.macro}{stem}Min}}{{{fmt(float(np.mean(times)), digits=1)}}}"
                            )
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
            r"\par\smallskip{\raggedright\footnotesize * 有類別從 checkpoint 續跑，那一類的時間不完整，不算進平均。\par}"
        )
    (TABLE_DIR / "cost.tex").write_text("\n".join(lines) + "\n")


def class_machines(run: Run) -> dict[int, set[str]]:
    """GPU of every class a run distilled, from its run records (one record per call;
    a record may list no class if the call stopped early)."""
    machines: dict[int, set[str]] = {}
    for path in sorted((DISTILLED_DIR / run.key).glob("run-*.json")):
        record: dict = json.loads(path.read_text())
        assert record["args"]["seed"] == run.distill_seed, (path, run.distill_seed)
        for entry in record["classes"]:
            if not entry["skipped_already_done"]:
                machines.setdefault(entry["class_idx"], set()).add(record["gpu"])
    return machines


def machine_table(classes: list[dict], macros: list[str]) -> None:
    """Per run and class: the GPU that distilled it. Different machines do not follow
    the same trajectory, so this is part of every comparison between runs."""
    names: list[str] = class_order(classes=classes)
    label_of: dict[str, int] = {item["short_name"]: item["label"] for item in classes}
    lines: list[str] = [
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}X "
        + " ".join(["c"] * len(names))
        + "@{}}",
        r"\toprule",
        "蒸餾設定 & " + " & ".join(names) + r" \\",
    ]
    by_run: dict[str, dict[int, set[str]]] = {}
    for group in ("encoder", "moco_rerun", "text", "old_text"):
        lines += [
            r"\midrule",
            rf"\multicolumn{{{len(names) + 1}}}{{@{{}}l}}{{\color{{muted}}{GROUP_TITLES[group]}}} \\",
        ]
        for run in (run for run in DISTILLED_RUNS if run.group == group):
            machines: dict[int, set[str]] = class_machines(run=run)
            by_run[run.key] = machines
            cells: list[str] = []
            for name in names:
                label: int = label_of[name]
                if not class_done(run_key=run.key, label=label):
                    cells.append(PENDING_TEX)
                elif label not in machines:
                    cells.append("?")
                    missing.append(
                        f"run record of {run.key} class {name} (machine table shows ?)"
                    )
                else:
                    gpus: list[str] = sorted(machines[label])
                    # An unlisted GPU shows its cleaned name without a tint.
                    known: dict[str, tuple[str, str]] = {
                        gpu: MACHINES.get(
                            gpu,
                            (
                                gpu.replace("NVIDIA ", "").replace("GeForce ", ""),
                                "FFFFFF",
                            ),
                        )
                        for gpu in gpus
                    }
                    text: str = "/".join(known[gpu][0] for gpu in gpus)
                    tint: str = known[gpus[0]][1] if len(gpus) == 1 else "FFFFFF"
                    cells.append(
                        text
                        if tint == "FFFFFF"
                        else rf"\cellcolor[HTML]{{{tint}}}{text}"
                    )
            name_cell: str = run_name(run=run) + (
                "" if run.text == "無" else f" + {run.text}"
            )
            lines.append(" & ".join([name_cell, *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    (TABLE_DIR / "machines.tex").write_text("\n".join(lines) + "\n")

    # Classes on which two runs used different machines, for the text.
    def differing(first: str, second: str) -> str:
        if not by_run[first] or not by_run[second]:
            return PENDING_TEX
        return "、".join(
            name
            for name in names
            if by_run[first].get(label_of[name]) != by_run[second].get(label_of[name])
        )

    for first, second, stem in (
        ("mocov3_text_eg2_desc", "mocov3_noise_ipc10", "MachineDiffEgBase"),
        ("mocov3_text_siglip2_desc", "mocov3_noise_ipc10", "MachineDiffSigBase"),
        ("mocov3_noise_ipc10_seed100", "mocov3_noise_ipc10", "MachineDiffRerunBase"),
    ):
        macros.append(rf"\newcommand{{\{stem}}}{{{differing(first, second)}}}")
    macros.append(rf"\newcommand{{\NumMachines}}{{{len(MACHINES)}}}")


def log_start_cosine() -> dict[str, dict[int, float]]:
    """Cosine of the text term at step 0, per run and class, from finished distillation
    logs (a finished log names its run record)."""
    found: dict[str, dict[int, float]] = {}
    for path in sorted(LOG_DIR.rglob("*.log")):
        text: str = path.read_text(errors="replace")
        record: re.Match | None = re.search(
            r"run record: outputs/dermamnist/(\w+)/run-", text
        )
        if record is None:
            continue
        for match in re.finditer(
            r"\[class (\d+)\] step\s+0/\d+ text \|.*?\| cos ([\d.]+)", text
        ):
            found.setdefault(record.group(1), {})[int(match.group(1))] = float(
                match.group(2)
            )
    return found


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
    # Every MoCo-v3 text-term run uses the same reduced setting as the main run.
    for run in (run for run in DISTILLED_RUNS if run.group == "text"):
        for record in records[run.key]:
            assert eg_records and record["args"]["text_views"] == eg_args["text_views"]
            assert record["args"]["text_weight"] == eg_args["text_weight"], run.key
            if record["args"]["text_backbone"] == "embeddinggemma2":
                assert record["args"]["text_soft_tokens"] == eg_args["text_soft_tokens"]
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
    random_test = random_pooled(rows=rows, name="test_balanced_accuracy")
    for run_key, stem in (
        ("dinov3_noise_ipc10", "Dino"),
        ("mocov3_noise_ipc10", "Moco"),
    ):
        if random_test is None or run_key not in rows:
            define(name=f"{stem}MinusRandom", value=PENDING_TEX)
            continue
        define(
            name=f"{stem}MinusRandom",
            value=signed(
                printed(rows=rows, key=run_key, name="test_balanced_accuracy")
                - float(fmt(random_test[0])),
                2,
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
        ("clip_noise_ipc10", "siglip2_noise_ipc10", "ClipMinusSiglip"),
        (
            "mocov3_text_eg2_desc",
            "mocov3_text_siglip2_desc_seed100",
            "MocoEgMinusMocoSiglipRerun",
        ),
        (
            "mocov3_text_siglip2_desc_decay",
            "mocov3_text_siglip2_desc",
            "MocoSiglipDecayMinusMocoSiglip",
        ),
        (
            "mocov3_text_siglip2_desc_decay",
            "mocov3_text_siglip2_desc_seed100",
            "MocoSiglipDecayMinusMocoSiglipRerun",
        ),
        (
            "mocov3_text_siglip2_bank",
            "mocov3_text_siglip2_desc",
            "MocoBankMinusMocoSiglip",
        ),
    ):
        # <stem>Abs drops the sign, for sentences that say the direction in words;
        # use it only for pairs whose results are final.
        if first_key not in rows or second_key not in rows:
            define(name=stem, value=PENDING_TEX)
            define(name=f"{stem}Abs", value=PENDING_TEX)
            continue
        difference: float = printed(
            rows=rows, key=first_key, name="test_balanced_accuracy"
        ) - printed(rows=rows, key=second_key, name="test_balanced_accuracy")
        define(name=stem, value=signed(difference, 2))
        define(name=f"{stem}Abs", value=fmt(abs(difference)))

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
        # Differences of the printed (one-decimal) values, so they add up on the page.
        define(
            name=f"Probe{stem}BalDiff",
            value=signed(
                float(fmt(eg["balanced_accuracy"], 1))
                - float(fmt(sig["balanced_accuracy"], 1))
            ),
        )
        define(
            name=f"Probe{stem}BalCi", value=f"{signed(bal_low)} 到 {signed(bal_high)}"
        )
        define(
            name=f"Probe{stem}AurocDiff",
            value=signed(
                float(fmt(eg["mean_auroc"], 1)) - float(fmt(sig["mean_auroc"], 1))
            ),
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
    linear_diff: float = float(
        fmt(
            separability[f"embeddinggemma2_t{probe['select_tokens']}"]["linear_probe"][
                "balanced_accuracy"
            ],
            1,
        )
    ) - float(fmt(separability["siglip2"]["linear_probe"]["balanced_accuracy"], 1))
    (linear_low, linear_high), _ = intervals["probe vs siglip2"]
    define(name="ProbeLinearDiff", value=signed(linear_diff))
    define(name="ProbeLinearCi", value=f"{signed(linear_low)} 到 {signed(linear_high)}")
    q4_encoders: dict = json.loads(TEXT_PROBE_Q4.read_text())["encoders"]
    # Every probed encoder used the same capped training subset.
    caps: set[tuple[int, int]] = {
        (entry["n_train"], entry["train_max_per_class"])
        for entry in [*separability.values(), *q4_encoders.values()]
    }
    assert len(caps) == 1, caps
    train_images, max_per_class = caps.pop()
    define(name="ProbeTrainImages", value=f"{train_images:,}")
    define(name="ProbeMaxPerClass", value=str(max_per_class))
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

    # Caption note of the comparison figure: only while a row has no images yet.
    unfinished: bool = any(
        not class_done(run_key=run.key, label=item["label"])
        for run in DISTILLED_RUNS
        if run.compare
        for item in classes
        if item["short_name"] in COMPARE_CLASSES
    )
    define(
        name="ComparePendingNote",
        value="灰色列是還沒蒸餾完的實驗。" if unfinished else "",
    )


def relation_phrase(values: list[float], low: float, high: float) -> str:
    """Where each value lies against a band [low, high], in words (Traditional Chinese)."""
    words: list[str] = [
        "低於基準最低的一次"
        if value < low
        else "高於基準最高的一次"
        if value > high
        else "在基準三次的範圍內"
        for value in values
    ]
    if len(words) == 1:
        return words[0]
    if len(set(words)) == 1:
        count: str = {2: "兩", 3: "三"}.get(len(words), str(len(words)))
        return f"{count}次都{words[0]}"
    return "、".join(f"第 {index + 1} 次{word}" for index, word in enumerate(words))


def text_term_macros(
    macros: list[str],
    classes: list[dict],
    summaries: dict[str, dict],
    rows: dict[str, dict[str, str]],
) -> None:
    """Macros for the text-term comparison: per-setting pooling over distillation seeds,
    signed differences to the no-text MoCo-v3 runs, relation phrases that stay true
    once pending reruns arrive, pooled confusion, step-0 cosine, cross-machine check."""

    def define(name: str, value: str) -> None:
        macros.append(rf"\newcommand{{\{name}}}{{{value}}}")

    macros.append("% Text-term comparison")
    bal: str = "test_balanced_accuracy"
    names: list[str] = class_order(classes=classes)

    # \ifDone<macro> is true once a run's evaluation exists.
    for run in ALL_EVAL_RUNS:
        macros.append(rf"\newif\ifDone{run.macro}")
        if run.key in rows:
            macros.append(rf"\Done{run.macro}true")

    base: tuple[float, float, float] | None = pooled(
        rows=rows, keys=BASE_ARM.runs, name=bal
    )
    assert base is not None, "the no-text MoCo-v3 baseline runs are all needed"
    base_mean: float = float(fmt(base[0]))
    base_low: float = base[1]
    base_high: float = base[2]
    define(name="BaseRuns", value=str(len(BASE_ARM.runs)))
    define(name="BaseSpread", value=fmt(base_high - base_low))
    stds: list[float] = [float(rows[key][f"{bal}_std"]) for key in BASE_ARM.runs]
    define(name="BaseStdMin", value=fmt(min(stds)))
    define(name="BaseStdMax", value=fmt(max(stds)))

    # Every run of the text-term group against the baseline mean and its lowest run.
    for run in DISTILLED_RUNS:
        if run.group != "text":
            continue
        if run.key not in rows:
            for stem in ("MinusBase", "MinusBaseMin"):
                define(name=f"{run.macro}{stem}", value=PENDING_TEX)
                define(name=f"{run.macro}{stem}Abs", value=PENDING_TEX)
            continue
        value: float = printed(rows=rows, key=run.key, name=bal)
        define(name=f"{run.macro}MinusBase", value=signed(value - base_mean, 2))
        define(name=f"{run.macro}MinusBaseMin", value=signed(value - base_low, 2))
        define(name=f"{run.macro}MinusBaseAbs", value=fmt(abs(value - base_mean)))
        define(name=f"{run.macro}MinusBaseMinAbs", value=fmt(abs(value - base_low)))

    # Settings pooled over their available runs.
    arm_values: dict[str, list[float]] = {}
    for arm in TEXT_ARMS:
        keys: list[str] = [key for key in arm.runs if key in rows]
        values: list[float] = [printed(rows=rows, key=key, name=bal) for key in keys]
        arm_values[arm.stem] = values
        define(name=f"{arm.stem}Runs", value=str(len(keys)))
        # Number of runs behind a pooled number, on its own line of the key-number
        # strip; a pending rerun is said on the page.
        if 0 < len(keys) < len(arm.runs):
            note: str = rf"\newline {len(keys)} 次，重跑待補"
        elif len(keys) > 1:
            note = rf"\newline {len(keys)} 次平均"
        else:
            note = ""
        define(name=f"{arm.stem}RunsNote", value=note)
        if not keys:
            for stem in (
                "TestBalMean",
                "TestBalMin",
                "TestBalMax",
                "MinusBase",
                "MinusBaseAbs",
            ):
                define(name=f"{arm.stem}{stem}", value=PENDING_TEX)
            define(name=f"{arm.stem}RelBase", value=PENDING_TEX)
            continue
        mean: float = float(fmt(float(np.mean(values))))
        define(name=f"{arm.stem}TestBalMean", value=fmt(mean))
        define(name=f"{arm.stem}TestBalMin", value=fmt(min(values)))
        define(name=f"{arm.stem}TestBalMax", value=fmt(max(values)))
        define(name=f"{arm.stem}MinusBase", value=signed(mean - base_mean, 2))
        define(name=f"{arm.stem}MinusBaseAbs", value=fmt(abs(mean - base_mean)))
        define(
            name=f"{arm.stem}RelBase",
            value=relation_phrase(values=values, low=base_low, high=base_high),
        )
    eg: list[float] = arm_values["EgArm"]
    sig: list[float] = arm_values["SigArm"]
    define(
        name="EgArmMinusSigArm",
        value=signed(float(fmt(np.mean(eg))) - float(fmt(np.mean(sig))), 2),
    )
    if min(eg) > max(sig):
        relation: str = "EmbeddingGemma 2 的每一次都高於 SigLIP 2 的每一次"
    elif max(eg) < min(sig):
        relation = "EmbeddingGemma 2 的每一次都低於 SigLIP 2 的每一次"
    else:
        relation = "EmbeddingGemma 2 和 SigLIP 2 的範圍重疊"
    define(name="EgRelSig", value=relation)

    # Headlines that hold only while no text-term run beats the baseline: a computed flag,
    # so a pending run that lands above the band turns them red instead of staying wrong.
    text_runs: list[str] = [
        run.key for run in DISTILLED_RUNS if run.group == "text" and run.key in rows
    ]
    above: list[str] = [
        key for key in text_runs if printed(rows=rows, key=key, name=bal) > base_high
    ]
    macros.append(r"\newif\ifTextBeatsBase")
    if above:
        macros.append(r"\TextBeatsBasetrue")
        checks.append(
            f"text-term runs above the highest no-text MoCo-v3 run: {', '.join(above)};"
            " rewrite the headlines marked in red"
        )
    # The reversed bkl descriptions: does any EmbeddingGemma 2 run fall below the baseline on bkl?
    low_bkl: list[str] = [
        key
        for key in ("mocov3_text_eg2_desc", "mocov3_text_eg2_desc_seed100")
        if key in summaries
        and summaries[key]["test"]["recall/bkl"]["mean"]
        < min(summaries[k]["test"]["recall/bkl"]["mean"] for k in BASE_ARM.runs)
    ]
    macros.append(r"\newif\ifEgBklLow")
    if low_bkl:
        macros.append(r"\EgBklLowtrue")
        checks.append(f"bkl recall below the baseline range: {', '.join(low_bkl)}")
    # Image-only encoders: DINOv3 (one distillation) against the three MoCo-v3 runs.
    define(
        name="DinoMinusBaseMax",
        value=signed(
            printed(rows=rows, key="dinov3_noise_ipc10", name=bal) - base_high, 2
        ),
    )

    # Old design (SigLIP 2 drifts and scores the text) against the baseline mean.
    old: list[float] = [
        printed(rows=rows, key=key, name=bal)
        for key in ("siglip2_noise_ipc10", "siglip2_text_desc", "siglip2_text_bank")
    ]
    define(name="OldBelowBaseMin", value=fmt(base_mean - max(old)))
    define(name="OldBelowBaseMax", value=fmt(base_mean - min(old)))
    # Image-only encoders (DINOv3, all three MoCo-v3 runs) minus image-text encoders
    # (SigLIP 2, CLIP): lowest and highest gap between any two of these runs.
    image_only: list[float] = [
        printed(rows=rows, key=key, name=bal)
        for key in ("dinov3_noise_ipc10", *BASE_ARM.runs)
    ]
    image_text: list[float] = [
        printed(rows=rows, key=key, name=bal)
        for key in ("siglip2_noise_ipc10", "clip_noise_ipc10")
    ]
    define(name="EncGapMin", value=fmt(min(image_only) - max(image_text)))
    define(name="EncGapMax", value=fmt(max(image_only) - min(image_text)))

    # Per-class test recall pooled over the available runs of each setting.
    for stem, keys in [(BASE_ARM.stem, BASE_ARM.runs)] + [
        (arm.stem, arm.runs) for arm in TEXT_ARMS
    ]:
        done: list[str] = [key for key in keys if key in summaries]
        for name in names:
            if not done:
                for stat in ("", "Min", "Max"):
                    define(name=f"Recall{stem}{stat}{name.title()}", value=PENDING_TEX)
                continue
            means: list[float] = [
                summaries[key]["test"][f"recall/{name}"]["mean"] for key in done
            ]
            define(name=f"Recall{stem}{name.title()}", value=fmt(np.mean(means), 1))
            define(name=f"Recall{stem}Min{name.title()}", value=fmt(min(means), 1))
            define(name=f"Recall{stem}Max{name.title()}", value=fmt(max(means), 1))

    # Share of each class in the test set.
    test_total: int = sum(item["counts"]["test"] for item in classes)
    for item in classes:
        define(
            name=f"TestShare{item['short_name'].title()}",
            value=fmt(100 * item["counts"]["test"] / test_total, 1),
        )

    # Pooled test confusion, row-normalized (percent of the true class), and the share
    # of all test predictions that go to each class.
    by_label: list[str] = [
        item["short_name"] for item in sorted(classes, key=lambda item: item["label"])
    ]
    for stem, keys in CONFUSION_GROUPS:
        total: np.ndarray | None = pooled_confusion(
            keys=[key for key in keys if key in summaries]
        )
        if not [key for key in keys if key in summaries]:
            total = None
        for true_index, true_name in enumerate(by_label):
            for pred_index, pred_name in enumerate(by_label):
                define(
                    name=f"Conf{stem}{true_name.title()}To{pred_name.title()}",
                    value=PENDING_TEX
                    if total is None
                    else fmt(
                        100 * total[true_index, pred_index] / total[true_index].sum(),
                        1,
                    ),
                )
            define(
                name=f"PredShare{stem}{true_name.title()}",
                value=PENDING_TEX
                if total is None
                else fmt(100 * total[:, true_index].sum() / total.sum(), 1),
            )

    # Text-term cosine at step 0 of the full runs (budget of the run, from the logs).
    cosine: dict[str, dict[int, float]] = log_start_cosine()
    eg_cos: dict[int, float] = cosine.get("mocov3_text_eg2_desc", {})
    sig_cos: dict[int, float] = {
        label: value
        for key in (
            "mocov3_text_siglip2_desc",
            "mocov3_text_siglip2_desc_seed100",
            "mocov3_text_siglip2_desc_decay",
        )
        for label, value in cosine.get(key, {}).items()
    }
    sig_values: list[float] = [
        value
        for key in (
            "mocov3_text_siglip2_desc",
            "mocov3_text_siglip2_desc_seed100",
            "mocov3_text_siglip2_desc_decay",
        )
        for value in cosine.get(key, {}).values()
    ]
    define(name="CosStartEgMin", value=f"{min(eg_cos.values()):.2f}")
    define(name="CosStartEgMax", value=f"{max(eg_cos.values()):.2f}")
    define(name="CosStartEgClasses", value=str(len(eg_cos)))
    # Classes of the run without a local step-0 log line, and the machine that ran them.
    eg_machines: dict[int, set[str]] = class_machines(
        run=RUN_BY_KEY["mocov3_text_eg2_desc"]
    )
    no_log: list[str] = [
        f"{by_label[label]} 在 "
        + "/".join(MACHINES.get(gpu, (gpu, ""))[0] for gpu in sorted(gpus))
        + " 上蒸餾，它的 log 沒有取回本機"
        for label, gpus in sorted(eg_machines.items())
        if label not in eg_cos
    ]
    define(name="CosStartEgNote", value=f"（{'；'.join(no_log)}）" if no_log else "")
    define(name="CosStartSigMin", value=f"{min(sig_values):.2f}")
    define(name="CosStartSigMax", value=f"{max(sig_values):.2f}")
    define(
        name="CosStartSigClassNames",
        value="、".join(by_label[label] for label in sorted(sig_cos)),
    )
    define(name="CosStartSigRuns", value=str(len(sig_values)))

    # Weight decay of the decay run, and the size of the class text bank.
    decay_steps: set[int] = {
        json.loads(path.read_text())["args"]["text_decay_steps"]
        for path in (DISTILLED_DIR / "mocov3_text_siglip2_desc_decay").glob(
            "run-*.json"
        )
    }
    assert len(decay_steps) == 1, decay_steps
    define(name="DecaySteps", value=f"{decay_steps.pop():,}")
    bank_sizes: set[int] = set(
        json.loads(TEXT_PROBE_Q5.read_text())["sources"]["class_bank"][
            "texts_per_class"
        ]
    )
    assert len(bank_sizes) == 1, bank_sizes
    define(name="BankPerClass", value=str(bank_sizes.pop()))

    # Cross-machine check of the distillation itself (pixel values 0-255).
    xenv: dict[str, dict] = json.loads(XENV_DIFF.read_text())
    same: dict = xenv["local-xenv-main-a vs local-xenv-main-b"]
    cross: dict = xenv["gb10-xenv-main vs local-xenv-main-a"]
    seed: dict = xenv["gb10-xenv-main vs gb10-xenv-seed1"]
    xenv_steps: set[int] = {
        json.loads(path.read_text())["args"]["steps"]
        for folder in ("gb10/xenv-main", "gb10/xenv-seed1", "eg2-joint/xenv-main-a")
        for path in (ROOT / "outputs" / "smoke" / folder).glob("run-*.json")
    }
    assert len(xenv_steps) == 1, xenv_steps
    define(name="XenvSteps", value=str(xenv_steps.pop()))
    define(name="XenvSameMax", value=str(same["max_abs"]))
    define(name="XenvCrossMax", value=str(cross["max_abs"]))
    define(name="XenvCrossMean", value=fmt(cross["mean_abs"], 1))
    define(name="XenvSeedMean", value=fmt(seed["mean_abs"], 1))
    define(
        name="XenvRatioPct",
        value=f"{100 * cross['mean_abs'] / seed['mean_abs']:.0f}",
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
    cost_table(classes=classes, macros=macros)
    machine_table(classes=classes, macros=macros)
    for item in classes:
        macros.append(
            rf"\newcommand{{\Count{item['short_name'].title()}}}{{{item['counts']['train']:,}}}"
        )
    macros.append(
        rf"\newcommand{{\CountTotal}}{{{sum(item['counts']['train'] for item in classes):,}}}"
    )
    prose_macros(macros=macros, classes=classes, summaries=summaries, rows=rows)
    text_term_macros(macros=macros, classes=classes, summaries=summaries, rows=rows)
    (TABLE_DIR / "numbers.tex").write_text("\n".join(macros) + "\n")

    class_counts_figure(classes=classes)
    recall_figure(summaries=summaries, classes=classes)
    recall_text_figure(summaries=summaries, classes=classes)
    text_band_figure(summaries=summaries)
    confusion_figure(classes=classes, summaries=summaries)
    grids: list[str] = [
        run.key
        for run in DISTILLED_RUNS
        if grid_figure(run=run, classes_by_name=classes_by_name)
    ]
    for run in DISTILLED_RUNS:
        if run.key not in grids:
            missing.append(f"distilled images of {run.key} (no grid figure)")
    compare_figure(classes_by_name=classes_by_name)

    print(f"[report] tables in {TABLE_DIR}, figures in {FIG_DIR}")
    print(f"[report] grid figures: {', '.join(grids) if grids else 'none'}")
    for item in checks:
        print(f"[check] {item}")
    if missing:
        print(f"[report] missing ({len(missing)}), rerun when they arrive:")
        for item in missing:
            print(f"  - {item}")


if __name__ == "__main__":
    main()
