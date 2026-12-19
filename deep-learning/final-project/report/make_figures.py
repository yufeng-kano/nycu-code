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
  tables/minority.tex            test recall of the two smallest classes for every text-term run
                                 against the range of the three no-text MoCo-v3 runs
  tables/numbers.tex             \\newcommand macros with the key numbers for the text
  figures/class_counts.pdf       training images per class
  figures/recall.pdf             per-class test recall of the encoders vs random selection
  figures/recall_text.pdf        per-class test recall of the text-term settings vs the
                                 three no-text MoCo-v3 runs
  figures/text_band.pdf          test balanced accuracy of every text-term run vs the band
                                 of the three no-text MoCo-v3 runs
  figures/overview.pdf           page-one summary: every setting's runs against the random picks
                                 and the no-text MoCo-v3 runs
  figures/pipeline.pdf           boxes and arrows of one distillation step and the text term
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
from matplotlib.patches import FancyBboxPatch, Rectangle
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
BROWN: str = "#9c5b2e"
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
        color=BROWN,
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
        color=INK,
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
        text="SigLIP 2，逐張描述，權重遞減",
        color=ORANGE,
        marker="D",
    ),
    Run(
        key="mocov3_text_siglip2_desc_decay_seed100",
        macro="MocoSiglipDecayRerun",
        label="MoCo-v3 + SigLIP 2 desc.,\nweight 1 to 0, seed 100",
        group="text",
        drift="MoCo-v3",
        text="SigLIP 2，逐張描述，權重遞減",
        color=ORANGE,
        marker="D",
        distill_seed=100,
        compare=False,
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
        key="mocov3_text_siglip2_bank_seed100",
        macro="MocoSiglipBankRerun",
        label="MoCo-v3 + SigLIP 2\nclass bank, seed 100",
        group="text",
        drift="MoCo-v3",
        text="SigLIP 2，類別文字庫",
        color=VIOLET,
        marker="s",
        distill_seed=100,
        compare=False,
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
    "moco_rerun": "MoCo-v3 換蒸餾種子重跑（設定同上一段的 MoCo-v3）",
    "text": "MoCo-v3 drifting，文字項 encoder（EG2 或 SigLIP 2）算文字項",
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
        runs=(
            "mocov3_text_siglip2_desc_decay",
            "mocov3_text_siglip2_desc_decay_seed100",
        ),
        color=ORANGE,
        marker="D",
    ),
    Arm(
        stem="BankArm",
        label="+ SigLIP 2 class bank",
        runs=("mocov3_text_siglip2_bank", "mocov3_text_siglip2_bank_seed100"),
        color=VIOLET,
        marker="s",
    ),
]
ARM_BY_STEM: dict[str, Arm] = {arm.stem: arm for arm in TEXT_ARMS}
# Row names of the two body figures (overview and text band), in the report's own
# terms and identical in both; the appendix figures keep the short English Arm labels.
BODY_BASE_LABEL: str = "MoCo-v3，沒有文字項（基準）"
BODY_RANDOM_LABEL: str = "每類隨機挑選的真實影像"
BODY_TEXT_LABELS: dict[str, str] = {
    "EgArm": "+ EmbeddingGemma 2 文字項，逐張描述",
    "SigArm": "+ SigLIP 2 文字項，逐張描述",
    "DecayArm": "+ SigLIP 2 文字項，逐張描述，權重遞減",
    "BankArm": "+ SigLIP 2 文字項，類別文字庫",
}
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
        # PingFang TC draws the Chinese labels of the body figures.
        "font.family": ["SF Pro Text", "PingFang TC"],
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


def short_name(run: Run) -> str:
    """Shorter LaTeX name for the narrow first column of the machine and cost tables,
    which print the group title above the runs: the text term only for runs that have
    one, and "種子" for the distillation seed (said in the caption)."""
    name: str = run.drift if run.text == "無" else run.text
    if run.distill_seed is None:
        return name
    return f"{name}，種子 {run.distill_seed}"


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
            BODY_RANDOM_LABEL,
            tuple(run.key for run in RANDOM_RUNS),
            INK_SECONDARY,
            "o",
        ),
        (BODY_BASE_LABEL, BASE_ARM.runs, BASE_ARM.color, BASE_ARM.marker),
        *[
            (BODY_TEXT_LABELS[arm.stem], arm.runs, arm.color, arm.marker)
            for arm in TEXT_ARMS
        ],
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
            y=-0.85,
            s="綠色帶：基準最低到最高的一次；虛線：基準的平均",
            ha="center",
            va="bottom",
            fontsize=7,
            color=INK_SECONDARY,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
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
            # Filled: default distillation seed (and the random sets); hollow: seed 100;
            # a cross: seed 200 (baseline only).
            run_marker: str = "x" if run.distill_seed == 200 else marker
            axis.errorbar(
                x=result["mean"],
                y=row + position,
                xerr=result["std"],
                color=color,
                marker=run_marker,
                markersize=5.0 if run_marker in "^vPx" else 4.2,
                markerfacecolor="white" if run.distill_seed == 100 else color,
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
    axis.set_xlabel("測試集 balanced accuracy (%)，5 個訓練種子的平均 ± 標準差")
    axis.grid(axis="y", visible=False)
    # No legend: the markers are explained in the caption.
    figure.tight_layout()
    # Type 3: PingFang TC is a font collection, which Type 42 embedding drops.
    with plt.rc_context({"pdf.fonttype": 3}):
        figure.savefig(FIG_DIR / "text_band.pdf")
    plt.close(figure)


def overview_figure(summaries: dict[str, dict]) -> None:
    """Page-one summary: one row per setting, marker at the mean of its runs, line from
    its lowest to its highest run; bands for the random picks and the no-text MoCo-v3."""

    def runs(keys: tuple[str, ...]) -> str:
        return f"{len(keys)} 次"

    random_keys: tuple[str, ...] = tuple(run.key for run in RANDOM_RUNS)
    groups: list[tuple[str, list[tuple[str, tuple[str, ...], str, str]]]] = [
        (
            "真實影像",
            [
                (
                    f"{BODY_RANDOM_LABEL}（{len(random_keys)} 組）",
                    random_keys,
                    INK_SECONDARY,
                    "o",
                )
            ],
        ),
        (
            "蒸餾，沒有文字項",
            [
                (f"{label}（{runs(keys)}）", keys, color, marker)
                for label, keys, color, marker in (
                    (
                        "DINOv3",
                        ("dinov3_noise_ipc10",),
                        RUN_BY_KEY["dinov3_noise_ipc10"].color,
                        RUN_BY_KEY["dinov3_noise_ipc10"].marker,
                    ),
                    (BODY_BASE_LABEL, BASE_ARM.runs, BASE_ARM.color, BASE_ARM.marker),
                    (
                        "SigLIP 2",
                        ("siglip2_noise_ipc10",),
                        RUN_BY_KEY["siglip2_noise_ipc10"].color,
                        RUN_BY_KEY["siglip2_noise_ipc10"].marker,
                    ),
                    (
                        "CLIP",
                        ("clip_noise_ipc10",),
                        RUN_BY_KEY["clip_noise_ipc10"].color,
                        RUN_BY_KEY["clip_noise_ipc10"].marker,
                    ),
                )
            ],
        ),
        (
            f"MoCo-v3 加文字項（各 {runs(TEXT_ARMS[0].runs)}）",
            [
                (BODY_TEXT_LABELS[arm.stem], arm.runs, arm.color, arm.marker)
                for arm in TEXT_ARMS
            ],
        ),
    ]
    assert len({len(arm.runs) for arm in TEXT_ARMS}) == 1
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH, 2.55))
    for keys, fill, name in (
        (random_keys, RANDOM_FILL, "隨機挑選"),
        (BASE_ARM.runs, "#cfeee6", "基準"),
    ):
        means: list[float] = [
            summaries[key]["test"]["balanced_accuracy"]["mean"] for key in keys
        ]
        axis.axvspan(min(means), max(means), color=fill, zorder=0, linewidth=0)
        axis.text(
            x=(min(means) + max(means)) / 2,
            y=-1.0,
            s=name,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=INK_SECONDARY,
        )
    ticks: list[float] = []
    labels: list[str] = []
    position: float = 0.0
    for title, rows in groups:
        axis.text(
            x=31.3,
            y=position - 0.05,
            s=title,
            ha="left",
            va="center",
            fontsize=6.5,
            color=INK_SECONDARY,
        )
        position += 0.85
        for label, keys, color, marker in rows:
            values: list[float] = [
                summaries[key]["test"]["balanced_accuracy"]["mean"]
                for key in keys
                if key in summaries
            ]
            if values:
                axis.plot(
                    [min(values), max(values)],
                    [position] * 2,
                    color=color,
                    linewidth=1.2,
                    zorder=2,
                )
                axis.plot(
                    float(np.mean(values)),
                    position,
                    color=color,
                    marker=marker,
                    markersize=5.0 if marker in "^vP" else 4.2,
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                    linestyle="none",
                    zorder=3,
                )
            ticks.append(position)
            labels.append(label)
            position += 1.0
        position += 0.2
    axis.set_yticks(ticks)
    axis.set_yticklabels(labels)
    axis.set_ylim(position - 0.9, -0.95)
    axis.set_xlim(31, 51)
    axis.set_xlabel(
        "測試集 balanced accuracy (%)；點：各次蒸餾的平均，橫線：最低到最高的一次"
    )
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)
    figure.tight_layout()
    # Type 3: PingFang TC is a font collection, which Type 42 embedding drops.
    with plt.rc_context({"pdf.fonttype": 3}):
        figure.savefig(FIG_DIR / "overview.pdf")
    plt.close(figure)


def pipeline_figure(args: dict, num_classes: int, text_views: int) -> None:
    """Boxes and arrows of one distillation step, the optional text term, and scoring."""
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH, 2.5))
    axis.set_xlim(0, 100)
    axis.set_ylim(-7.5, 44)
    axis.axis("off")
    views: int = args["num_images"] * args["augs_per_batch"]

    def box(x: float, y: float, text: str, fill: str, width: float = 17.0) -> None:
        axis.add_patch(
            FancyBboxPatch(
                xy=(x - width / 2, y - 4.2),
                width=width,
                height=8.4,
                boxstyle="round,pad=0.3,rounding_size=1.2",
                facecolor=fill,
                edgecolor=INK_SECONDARY,
                linewidth=0.6,
                zorder=2,
            )
        )
        axis.text(x, y, text, ha="center", va="center", fontsize=6.3, zorder=3)

    def arrow(
        start: tuple[float, float],
        end: tuple[float, float],
        label: str = "",
        dashed: bool = False,
        offset: tuple[float, float] = (0.0, 1.6),
    ) -> None:
        axis.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={
                "arrowstyle": "-|>",
                "color": INK_SECONDARY,
                "linewidth": 0.7,
                "linestyle": (0, (3, 2)) if dashed else "-",
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 7,
            },
            zorder=1,
        )
        if label:
            axis.text(
                (start[0] + end[0]) / 2 + offset[0],
                (start[1] + end[1]) / 2 + offset[1],
                label,
                ha="center",
                va="bottom",
                fontsize=6.0,
                color=INK_SECONDARY,
            )

    drift_fill: str = "#e8f1fc"
    text_fill: str = "#fbe9f1"
    # Text-term region behind the lower row.
    axis.add_patch(
        FancyBboxPatch(
            xy=(19.5, -7.0),
            width=79.5,
            height=15.6,
            boxstyle="round,pad=0.2,rounding_size=1.5",
            facecolor="#fdf6f9",
            edgecolor=MAGENTA,
            linewidth=0.6,
            linestyle=(0, (3, 2)),
            zorder=0,
        )
    )
    axis.text(
        98.5,
        -6.3,
        "文字項（只在文字設定裡）",
        ha="right",
        va="bottom",
        fontsize=6.0,
        color=MAGENTA,
        style="italic",
    )
    box(
        9,
        20,
        f"一個類別的\n{args['num_images']} 張合成影像\n（從雜訊開始）",
        "white",
    )
    box(
        29.5,
        20,
        f"{views} 個 view\n（每張做 {args['augs_per_batch']} 次\n隨機增強）",
        "white",
    )
    box(50, 20, "凍結的 encoder：\nDINOv3、MoCo-v3、\nSigLIP 2 或 CLIP", drift_fill)
    box(50, 33.5, "同一類的\n真實影像", "white", width=15.0)
    box(
        70.5,
        20,
        "移動方向 V：\n拉向真實影像，\n推離其他 view",
        drift_fill,
    )
    box(91.5, 20, "loss", "white", width=10.0)
    box(
        50,
        2.5,
        "凍結的圖文 encoder：\nEmbeddingGemma 2\n或 SigLIP 2",
        text_fill,
        width=20.0,
    )
    box(
        73.5,
        2.5,
        "1 − 和同類最接近\n文字的 cosine，\n乘上權重",
        text_fill,
        width=20.0,
    )
    arrow((17.8, 20), (20.7, 20))
    arrow((38.3, 20), (41.2, 20))
    arrow((58.8, 20), (61.7, 20))
    arrow((50, 29.0), (50, 24.5))
    arrow((79.3, 20), (86.2, 20))
    arrow(
        (29.5, 15.5),
        (41.0, 7.0),
        f"{views} 個裡的 {text_views} 個",
        offset=(-6.5, -1.5),
    )
    arrow((60.3, 2.5), (63.2, 2.5))
    arrow((83.8, 5.0), (91.5, 15.5))
    # Gradient back to the pixels, over the top of the figure.
    axis.plot([91.5, 91.5, 9.5], [24.2, 39.5, 39.5], color=BLUE, linewidth=0.8)
    axis.annotate(
        "",
        xy=(9.5, 24.2),
        xytext=(9.5, 39.5),
        arrowprops={
            "arrowstyle": "-|>",
            "color": BLUE,
            "linewidth": 0.8,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 7,
        },
        zorder=1,
    )
    axis.text(
        11.5,
        40.0,
        f"梯度只更新像素；重複 {args['steps']:,} 步，再換下一個類別（共 {num_classes} 類）",
        ha="left",
        va="bottom",
        fontsize=6.0,
        color=BLUE,
    )
    figure.tight_layout(pad=0.1)
    # Type 3: PingFang TC is a font collection, which Type 42 embedding drops.
    with plt.rc_context({"pdf.fonttype": 3}):
        figure.savefig(FIG_DIR / "pipeline.pdf")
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
    # Two rows of three: (a) top left, (b)-(e) on the remaining cells but the bottom left,
    # so each matrix is large enough to read at print size.
    figure, grid = plt.subplots(nrows=2, ncols=3, figsize=(TEXT_WIDTH, 5.0))
    grid[1, 0].axis("off")
    axes: list[plt.Axes] = [grid[0, 0], grid[0, 1], grid[0, 2], grid[1, 1], grid[1, 2]]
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
        axis.set_title(title, loc="left", fontsize=7)
        axis.set_xticks(range(len(names)))
        axis.set_yticks(range(len(names)))
        axis.set_xticklabels(names, rotation=90, fontsize=7)
        axis.set_yticklabels(names, fontsize=7)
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
                    fontsize=6.5,
                    color="white" if dark else INK,
                )
    for axis in axes:
        axis.set_ylabel("true class", fontsize=7, labelpad=1)
        axis.set_xlabel("predicted", fontsize=7, labelpad=1)
    figure.tight_layout(w_pad=1.0, h_pad=1.0)
    figure.savefig(FIG_DIR / "confusion.pdf")
    plt.close(figure)


def class_counts_figure(classes: list[dict]) -> None:
    order: list[dict] = sorted(classes, key=lambda item: item["counts"]["train"])
    total: int = sum(item["counts"]["train"] for item in classes)
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH * 0.46, 1.45))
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
        s="real (random set 1)",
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
        ("real, random set 1", *images(run_key="random_ipc10_s0"))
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
        + (r"† 來自初步文字分析，沒有信賴區間。" if smoke_used else "")
        + r"\par}"
    )
    (TABLE_DIR / "probe.tex").write_text("\n".join(lines) + "\n")


def imagenette_table(macros: list[str]) -> None:
    rows: list[tuple[str, str]] = [("論文", PAPER_IMAGENETTE)]
    macros.append(rf"\newcommand{{\InetPaper}}{{{PAPER_IMAGENETTE}}}")
    seeds: tuple[int, ...] = (42, 43, 44)
    macros.append(
        rf"\newcommand{{\InetSeedList}}{{{'、'.join(str(seed) for seed in seeds)}}}"
    )
    for folder, label, stem in (
        ("official_dinov3_noise_ipc10", "官方釋出的影像", "InetOfficial"),
        ("own_dinov3_noise_ipc10", "自己蒸餾的影像", "InetOwn"),
    ):
        paths: list[Path] = [
            IMAGENETTE_EVAL_DIR / folder / f"hard_seed{seed}.json" for seed in seeds
        ]
        if not all(path.exists() for path in paths):
            missing.append(
                f"ImageNette evaluation {folder} ({sum(path.exists() for path in paths)} of 3 seeds)"
            )
            rows.append((label, PENDING_TEX))
            macros.append(rf"\newcommand{{\{stem}}}{{{PENDING_TEX}}}")
            macros.append(rf"\newcommand{{\{stem}Seeds}}{{{PENDING_TEX}}}")
            continue
        values: list[float] = [
            json.loads(path.read_text())["final_top1"] for path in paths
        ]
        mean: str = pm(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)))
        rows.append((label, mean))
        macros.append(rf"\newcommand{{\{stem}}}{{{mean}}}")
        macros.append(
            rf"\newcommand{{\{stem}Seeds}}{{{'、'.join(fmt(value) for value in values)}}}"
        )
    lines: list[str] = [
        r"\begin{tabular}{@{}l r@{}}",
        r"\toprule",
        r"影像 & top-1（\%），平均 ± 標準差 \\",
        r"\midrule",
        *[" & ".join(row) + r" \\" for row in rows],
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (TABLE_DIR / "imagenette.tex").write_text("\n".join(lines) + "\n")


def cost_table(classes: list[dict], macros: list[str]) -> None:
    """Per run: wall time per class and peak memory, the classes other than nv by GPU and
    nv apart (one row per GPU of the other classes, nv on the first row); resumed classes
    have no time. Minutes on the local RTX 3090 Ti also go to macros \\Cost<run>NvMin and
    \\Cost<run>OtherMin."""
    nv_label: int = next(
        item["label"] for item in classes if item["short_name"] == "nv"
    )
    any_resumed: bool = False

    def minutes(entries: list[dict]) -> str:
        timed: list[float] = [
            entry["wall_seconds"] / 60
            for entry in entries
            if not entry["resumed_from_checkpoint"]
        ]
        resumed: bool = len(timed) < len(entries)
        return (fmt(float(np.mean(timed)), digits=1) if timed else "—") + (
            "*" if resumed else ""
        )

    def memory(entries: list[dict]) -> str:
        return fmt(max(entry["peak_memory_mib"] / 1024 for entry in entries), digits=1)

    lines: list[str] = [
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}X l c r r l r r@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{nv 以外的類別} & \multicolumn{3}{c}{nv} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-8}",
        r"蒸餾設定 & GPU & 類別數 & 每類分鐘 & GiB & GPU & 分鐘 & GiB \\",
    ]
    for group in ("encoder", "moco_rerun", "text", "old_text"):
        lines += [
            r"\midrule",
            rf"\multicolumn{{8}}{{@{{}}l}}{{\color{{muted}}{GROUP_TITLES[group]}}} \\",
        ]
        for run in (run for run in DISTILLED_RUNS if run.group == group):
            records: list[dict] = [
                entry
                | {
                    "gpu": record["gpu"]
                    .replace("NVIDIA ", "")
                    .replace("GeForce ", "")
                    .replace("RTX ", "")
                    .replace("-SXM4-", " ")
                }
                for path in sorted((DISTILLED_DIR / run.key).glob("run-*.json"))
                for record in [json.loads(path.read_text())]
                for entry in record["classes"]
                if not entry["skipped_already_done"]
            ]
            name: str = short_name(run=run)
            if not records:
                missing.append(f"run records of {run.key}")
                lines.append(rf"{name} & {PENDING_TEX} & & & & & & \\")
                continue
            nv: list[dict] = [e for e in records if e["class_idx"] == nv_label]
            other: list[dict] = [e for e in records if e["class_idx"] != nv_label]
            any_resumed = any_resumed or any(
                entry["resumed_from_checkpoint"] for entry in records
            )
            nv_cells: list[str] = (
                ["/".join(sorted({e["gpu"] for e in nv})), minutes(nv), memory(nv)]
                if nv
                else ["—", "—", "—"]
            )
            for gpu in sorted({entry["gpu"] for entry in other}):
                on_gpu: list[dict] = [e for e in other if e["gpu"] == gpu]
                cells: list[str] = [
                    name,
                    gpu,
                    str(len({entry["class_idx"] for entry in on_gpu})),
                    minutes(on_gpu),
                    memory(on_gpu),
                    *nv_cells,
                ]
                lines.append(" & ".join(cells) + r" \\")
                name = ""
                nv_cells = ["", "", ""]
            for stem, entries in (("Nv", nv), ("Other", other)):
                local: list[float] = [
                    e["wall_seconds"] / 60
                    for e in entries
                    if e["gpu"] == "3090 Ti" and not e["resumed_from_checkpoint"]
                ]
                if local:
                    macros.append(
                        rf"\newcommand{{\Cost{run.macro}{stem}Min}}{{{fmt(float(np.mean(local)), digits=1)}}}"
                    )
            done: int = sum(
                class_done(run_key=run.key, label=item["label"]) for item in classes
            )
            if done < len(classes):
                missing.append(
                    f"distillation {run.key}: {done} of {len(classes)} classes done"
                )
    lines += [r"\bottomrule", r"\end{tabularx}"]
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
            lines.append(" & ".join([short_name(run=run), *cells]) + r" \\")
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

    macros.append(
        rf"\newcommand{{\MachineDiffRerunBase}}{{{differing(first='mocov3_noise_ipc10_seed100', second='mocov3_noise_ipc10')}}}"
    )
    # Every text-term run against the no-text run of the same distillation seed;
    # "無" when every class ran on the same machine.
    sig_differing: dict[int | None, set[str]] = {}
    for run in (run for run in DISTILLED_RUNS if run.group == "text"):
        base_key: str = (
            "mocov3_noise_ipc10"
            if run.distill_seed is None
            else f"mocov3_noise_ipc10_seed{run.distill_seed}"
        )
        classes_differing: str = differing(first=run.key, second=base_key) or "無"
        macros.append(rf"\newcommand{{\MachineDiff{run.macro}}}{{{classes_differing}}}")
        if "siglip2" in run.key:
            sig_differing.setdefault(run.distill_seed, set()).add(classes_differing)
    # The text states one value for the three SigLIP 2 settings per distillation seed.
    for seed, stem in ((None, "MachineDiffSigFirst"), (100, "MachineDiffSigRerun")):
        if len(sig_differing[seed]) != 1:
            checks.append(
                f"SigLIP 2 text runs of seed {seed} differ from the baseline on different"
                f" classes: {sig_differing[seed]}; rewrite the machine sentence"
            )
        macros.append(
            rf"\newcommand{{\{stem}}}{{{'／'.join(sorted(sig_differing[seed]))}}}"
        )
    macros.append(rf"\newcommand{{\NumMachines}}{{{len(MACHINES)}}}")


def minority_table(
    classes: list[dict], summaries: dict[str, dict], macros: list[str]
) -> None:
    """Test recall of the two smallest classes for every text-term run, against the
    range of the three no-text MoCo-v3 runs (one-decimal values, as printed)."""
    smallest: list[str] = class_order(classes=classes)[-2:]
    by_name: dict[str, dict] = {item["short_name"]: item for item in classes}
    lines: list[str] = [
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}X r r@{}}",
        r"\toprule",
        "文字項 & "
        + " & ".join(
            f"{name}（訓練 {by_name[name]['counts']['train']} 張，測試 {by_name[name]['counts']['test']} 張）"
            for name in smallest
        )
        + r" \\",
        r"\midrule",
    ]
    band: dict[str, tuple[float, float]] = {}
    for name in smallest:
        values: list[float] = [
            float(fmt(summaries[key]["test"][f"recall/{name}"]["mean"], 1))
            for key in BASE_ARM.runs
        ]
        band[name] = (min(values), max(values))
        # One test image of the class, in recall points of one classifier seed.
        macros.append(
            rf"\newcommand{{\PointsPerImage{name.title()}}}{{{fmt(100 / by_name[name]['counts']['test'], 1)}}}"
        )
    lines.append(
        r"無（基準範圍） & "
        + " & ".join(
            f"{fmt(band[name][0], 1)}–{fmt(band[name][1], 1)}" for name in smallest
        )
        + r" \\"
    )
    for arm in TEXT_ARMS:
        lines.append(r"\midrule")
        for key in arm.runs:
            run: Run = RUN_BY_KEY[key]
            cells: list[str] = []
            for name in smallest:
                if key not in summaries:
                    cells.append(PENDING_TEX)
                    continue
                value: float = float(
                    fmt(summaries[key]["test"][f"recall/{name}"]["mean"], 1)
                )
                low, high = band[name]
                note: str = (
                    f"低 {fmt(low - value, 1)}"
                    if value < low
                    else f"高 {fmt(value - high, 1)}"
                    if value > high
                    else "範圍內"
                )
                cells.append(f"{fmt(value, 1)}（{note}）")
            lines.append(" & ".join([short_name(run=run), *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    (TABLE_DIR / "minority.tex").write_text("\n".join(lines) + "\n")

    # df above the baseline's highest run: how many text-term runs, which one most,
    # and how many test images the gaps are (one-decimal values, as printed).
    assert "df" in smallest
    df_high: float = band["df"][1]
    df_point: float = 100 / by_name["df"]["counts"]["test"]
    text_keys: list[str] = [key for arm in TEXT_ARMS for key in arm.runs]
    df_value: dict[str, float] = {
        key: float(fmt(summaries[key]["test"]["recall/df"]["mean"], 1))
        for key in text_keys
    }
    df_above: dict[str, float] = {
        key: value - df_high for key, value in df_value.items() if value > df_high
    }
    eg_keys: tuple[str, ...] = ARM_BY_STEM["EgArm"].runs
    df_top: str = max(df_above, key=lambda key: df_above[key])
    eg_top: float = max(df_above.get(key, 0.0) for key in eg_keys)
    base_df_mean: float = float(
        fmt(
            np.mean(
                [summaries[key]["test"]["recall/df"]["mean"] for key in BASE_ARM.runs]
            ),
            1,
        )
    )
    eg_over_mean: float = max(df_value[key] for key in eg_keys) - base_df_mean

    def define(name: str, value: str) -> None:
        macros.append(rf"\newcommand{{\{name}}}{{{value}}}")

    define(name="TextRunCount", value=str(len(text_keys)))
    define(name="DfAboveCount", value=str(len(df_above)))
    define(
        name="DfAboveSigCount",
        value=str(len([key for key in df_above if key not in eg_keys])),
    )
    define(name="DfAboveMaxGap", value=fmt(df_above[df_top], 1))
    define(name="DfAboveMaxImages", value=str(round(df_above[df_top] / df_point)))
    define(name="EgDfAboveMaxGap", value=fmt(eg_top, 1))
    define(name="EgDfAboveImages", value=str(round(eg_top / df_point)))
    define(name="EgDfOverBaseMean", value=fmt(eg_over_mean, 1))
    define(name="EgDfOverBaseMeanImages", value=str(round(eg_over_mean / df_point)))
    # The text says: both EmbeddingGemma 2 runs above the band on df, the largest
    # gap from the SigLIP 2 decay rerun, and some SigLIP 2 runs above it too.
    macros.append(r"\newif\ifDfAsWritten")
    if (
        all(key in df_above for key in eg_keys)
        and df_top == "mocov3_text_siglip2_desc_decay_seed100"
        and len(df_above) > len(eg_keys)
    ):
        macros.append(r"\DfAsWrittentrue")
    else:
        checks.append(
            f"df above the baseline band: {df_above}; rewrite the red df sentences"
        )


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

    # Image-text encoders without text: the two classes they lose most on against the
    # random mean (printed one-decimal values, so the page adds up).
    random_recall: dict[str, str] = {
        item: fmt(
            np.mean(
                [
                    summaries[run.key]["test"][f"recall/{item}"]["mean"]
                    for run in RANDOM_RUNS
                ]
            ),
            1,
        )
        for item in names
    }
    for run_key, stem in (
        ("siglip2_noise_ipc10", "Siglip"),
        ("clip_noise_ipc10", "Clip"),
    ):
        recall: dict[str, str] = {
            item: fmt(summaries[run_key]["test"][f"recall/{item}"]["mean"], 1)
            for item in names
        }
        gaps: list[tuple[float, str]] = sorted(
            (float(recall[item]) - float(random_recall[item]), item) for item in names
        )
        for rank, (gap, item) in zip(("One", "Two"), gaps[:2], strict=True):
            define(name=f"{stem}Loss{rank}Name", value=item)
            define(name=f"{stem}Loss{rank}Gap", value=fmt(-gap, 1))
            define(name=f"{stem}Loss{rank}Recall", value=recall[item])
            define(name=f"{stem}Loss{rank}Random", value=random_recall[item])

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
    """Where each value lies against a band [low, high], with its distance to the
    nearest edge, in words (Traditional Chinese)."""
    sides: list[str] = [
        "below" if value < low else "above" if value > high else "inside"
        for value in values
    ]
    gaps: list[str] = [
        fmt(low - value) if side == "below" else fmt(value - high)
        for value, side in zip(values, sides, strict=True)
    ]
    if len(set(sides)) == 1 and len(values) > 1:
        count: str = {2: "兩", 3: "三"}.get(len(values), str(len(values)))
        if sides[0] == "inside":
            return f"{count}次都在基準範圍內"
        word: str = "低於基準最低" if sides[0] == "below" else "高於基準最高"
        sign: str = "低" if sides[0] == "below" else "高"
        return f"{count}次都{word}的一次（{sign} {' 和 '.join(gaps)} 分）"
    words: list[str] = [
        f"比基準最低的一次低 {gap} 分"
        if side == "below"
        else f"比基準最高的一次高 {gap} 分"
        if side == "above"
        else "在基準範圍內"
        for side, gap in zip(sides, gaps, strict=True)
    ]
    if len(words) == 1:
        return words[0]
    return "，".join(f"第 {index + 1} 次{word}" for index, word in enumerate(words))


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
        define(name=f"{run.macro}MinusBaseMax", value=signed(value - base_high, 2))
        define(name=f"{run.macro}MinusBaseMaxAbs", value=fmt(abs(value - base_high)))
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
            note: str = rf"\newline {len(keys)} 次，{PENDING_TEX}"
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
    # The same placement on the validation set, against the baseline's validation range.
    val: str = "val_balanced_accuracy"
    base_val: tuple[float, float, float] | None = pooled(
        rows=rows, keys=BASE_ARM.runs, name=val
    )
    assert base_val is not None
    val_values: dict[str, list[float]] = {
        arm.stem: [
            printed(rows=rows, key=key, name=val) for key in arm.runs if key in rows
        ]
        for arm in TEXT_ARMS
    }
    for arm in TEXT_ARMS:
        define(
            name=f"{arm.stem}ValRelBase",
            value=relation_phrase(
                values=val_values[arm.stem], low=base_val[1], high=base_val[2]
            ),
        )
    # Validation order of the two description settings, paired by distillation seed
    # (arm.runs: default seed first, then seed 100), against the baseline's own range.
    pairs: list[tuple[float, float]] = list(
        zip(val_values["SigArm"], val_values["EgArm"], strict=True)
    )
    define(
        name="ValDescPairs",
        value="、".join(f"{fmt(sig)} 對 {fmt(eg)}" for sig, eg in pairs),
    )
    define(name="ValDescGapMin", value=fmt(min(sig - eg for sig, eg in pairs)))
    define(name="ValDescGapMax", value=fmt(max(sig - eg for sig, eg in pairs)))
    define(name="BaseValSpread", value=fmt(base_val[2] - base_val[1]))
    define(name="BankValMin", value=fmt(min(val_values["BankArm"])))
    define(name="BankValMax", value=fmt(max(val_values["BankArm"])))
    # The text says SigLIP 2 descriptions beat EmbeddingGemma 2 on validation at both
    # seeds, by less than the baseline's validation range, and both class bank runs
    # stay below every EmbeddingGemma 2 run.
    macros.append(r"\newif\ifValReversedAsWritten")
    if (
        all(sig > eg for sig, eg in pairs)
        and max(sig - eg for sig, eg in pairs) < base_val[2] - base_val[1]
        and max(val_values["BankArm"]) < min(val_values["EgArm"])
    ):
        macros.append(r"\ValReversedAsWrittentrue")
    else:
        checks.append(
            f"validation order of the description settings changed: {pairs}; rewrite the red sentences"
        )

    eg: list[float] = arm_values["EgArm"]
    sig: list[float] = arm_values["SigArm"]
    # SigLIP 2 at constant weight: per-image descriptions and the class bank, four runs.
    sig_const: list[float] = arm_values["SigArm"] + arm_values["BankArm"]
    define(
        name="EgArmMinusSigArm",
        value=signed(float(fmt(np.mean(eg))) - float(fmt(np.mean(sig))), 2),
    )
    define(
        name="EgArmMinusSigArmAbs",
        value=fmt(abs(float(fmt(np.mean(eg))) - float(fmt(np.mean(sig))))),
    )
    define(name="SigConstRuns", value=str(len(sig_const)))
    define(name="SigConstMin", value=fmt(min(sig_const)))
    define(name="SigConstMax", value=fmt(max(sig_const)))
    define(name="SigConstBelowBaseMinLow", value=fmt(base_low - max(sig_const)))
    define(name="SigConstBelowBaseMinHigh", value=fmt(base_low - min(sig_const)))
    # Closest pair of an EmbeddingGemma 2 run and a constant-weight SigLIP 2 run.
    define(name="EgMinMinusSigConstMax", value=signed(min(eg) - max(sig_const), 2))
    define(name="EgMinMinusSigConstMaxAbs", value=fmt(abs(min(eg) - max(sig_const))))
    if min(eg) > max(sig_const):
        relation: str = (
            f"EmbeddingGemma 2 的兩次都高於 SigLIP 2 權重固定的 {len(sig_const)} 次"
        )
    elif max(eg) < min(sig_const):
        relation = (
            f"EmbeddingGemma 2 的兩次都低於 SigLIP 2 權重固定的 {len(sig_const)} 次"
        )
    else:
        relation = "EmbeddingGemma 2 和 SigLIP 2 權重固定的範圍重疊"
    define(name="EgRelSig", value=relation)
    # The same against the SigLIP 2 per-image descriptions only (same text source).
    define(name="EgMinMinusSigDescMaxAbs", value=fmt(abs(min(eg) - max(sig))))
    if min(eg) > max(sig):
        relation = f"EmbeddingGemma 2 的兩次都高於 SigLIP 2 逐張描述的 {len(sig)} 次"
    elif max(eg) < min(sig):
        relation = f"EmbeddingGemma 2 的兩次都低於 SigLIP 2 逐張描述的 {len(sig)} 次"
    else:
        relation = "EmbeddingGemma 2 和 SigLIP 2 逐張描述的範圍重疊"
    define(name="EgRelSigDesc", value=relation)

    # Orderings the report states in words; each flag turns its sentence red if the data change.
    spread: float = base_high - base_low
    flags: dict[str, tuple[bool, str]] = {
        # Every SigLIP 2 run at constant weight is below the lowest baseline run.
        "SigConstBelowAsWritten": (
            max(sig_const) < base_low,
            "a constant-weight SigLIP 2 run is no longer below the baseline range",
        ),
        # The decaying weight: mean inside the baseline range, each run within 0.5 of it.
        "DecayInBandAsWritten": (
            base_low <= float(np.mean(arm_values["DecayArm"])) <= base_high
            and all(
                base_low - 0.5 < value < base_high + 0.5
                for value in arm_values["DecayArm"]
            ),
            "the decaying-weight runs are no longer at the baseline range",
        ),
        # EmbeddingGemma 2: mean within the rerun spread of the baseline mean, and above
        # every constant-weight SigLIP 2 run.
        "EgNoHarmAsWritten": (
            abs(float(np.mean(eg)) - base_mean) < spread and min(eg) > max(sig_const),
            "EmbeddingGemma 2 is no longer level with the baseline and above SigLIP 2",
        ),
    }
    # On validation: SigLIP 2 descriptions are never below the baseline range by more
    # than the baseline's own validation spread.
    flags["SigValMildAsWritten"] = (
        all(
            base_val[1] - value < base_val[2] - base_val[1]
            for value in val_values["SigArm"]
        ),
        "SigLIP 2 descriptions now drop clearly on validation",
    )
    for flag, (holds, message) in flags.items():
        macros.append(rf"\newif\if{flag}")
        if holds:
            macros.append(rf"\{flag}true")
        else:
            checks.append(f"{message}; rewrite the red sentence")

    # Headlines that hold only while no text-term setting beats the baseline: a computed
    # flag, so a result that lands clearly above the band turns them red instead of
    # staying wrong. Clearly above: a setting's mean above the highest baseline run, or
    # one run above it by more than the baseline's own spread.
    text_runs: list[str] = [
        run.key for run in DISTILLED_RUNS if run.group == "text" and run.key in rows
    ]
    above: list[str] = [
        key for key in text_runs if printed(rows=rows, key=key, name=bal) > base_high
    ]
    beats: list[str] = [
        arm.stem
        for arm in TEXT_ARMS
        if float(np.mean(arm_values[arm.stem])) > base_high
    ] + [
        key
        for key in above
        if printed(rows=rows, key=key, name=bal) - base_high > base_high - base_low
    ]
    macros.append(r"\newif\ifTextBeatsBase")
    if beats:
        macros.append(r"\TextBeatsBasetrue")
        checks.append(
            f"text-term results clearly above the no-text MoCo-v3 band: {', '.join(beats)};"
            " rewrite the headlines marked in red"
        )
    # The text names the one run above the band; red if that is no longer the case.
    macros.append(r"\newif\ifAboveAsWritten")
    if above == ["mocov3_text_siglip2_desc_decay_seed100"]:
        macros.append(r"\AboveAsWrittentrue")
    else:
        checks.append(
            f"runs above the band are {above}, not only the decay rerun; rewrite the red sentence"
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
    define(
        name="DinoMinusBaseMaxAbs",
        value=fmt(
            abs(printed(rows=rows, key="dinov3_noise_ipc10", name=bal) - base_high)
        ),
    )
    # The text calls DINOv3 the highest-scoring encoder.
    encoder_scores: dict[str, float] = {
        key: printed(rows=rows, key=key, name=bal)
        for key in ("dinov3_noise_ipc10", "siglip2_noise_ipc10", "clip_noise_ipc10")
        + BASE_ARM.runs
    }
    if max(encoder_scores, key=lambda key: encoder_scores[key]) != "dinov3_noise_ipc10":
        checks.append("DINOv3 is no longer the highest-scoring encoder run")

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
    # The text says: image-only above image-text; inside each group the gap is about
    # the baseline's rerun spread (DINOv3 vs the best MoCo-v3 run within 1.5 times it,
    # SigLIP 2 vs CLIP within it); no distilled run beats the lowest random pick.
    random_low: float = min(
        printed(rows=rows, key=run.key, name=bal) for run in RANDOM_RUNS
    )
    distilled: list[float] = [
        printed(rows=rows, key=run.key, name=bal)
        for run in DISTILLED_RUNS
        if run.key in rows
    ]
    for flag, holds, message in (
        (
            "EncGroupsAsWritten",
            min(image_only) > max(image_text)
            and max(image_only)
            - max(printed(rows=rows, key=k, name=bal) for k in BASE_ARM.runs)
            < 1.5 * (base_high - base_low)
            and max(image_text) - min(image_text) < base_high - base_low,
            "the encoder groups or their order inside a group changed",
        ),
        (
            "BelowRandomAsWritten",
            max(distilled) < random_low,
            "a distilled run now beats the lowest random pick",
        ),
        (
            # Validation: DINOv3 above every random pick, the MoCo-v3 runs overlap them.
            "ValEncAsWritten",
            printed(rows=rows, key="dinov3_noise_ipc10", name="val_balanced_accuracy")
            > max(
                printed(rows=rows, key=run.key, name="val_balanced_accuracy")
                for run in RANDOM_RUNS
            )
            and max(
                printed(rows=rows, key=key, name="val_balanced_accuracy")
                for key in BASE_ARM.runs
            )
            >= min(
                printed(rows=rows, key=run.key, name="val_balanced_accuracy")
                for run in RANDOM_RUNS
            ),
            "the validation order of DINOv3, MoCo-v3 and the random picks changed",
        ),
    ):
        macros.append(rf"\newif\if{flag}")
        if holds:
            macros.append(rf"\{flag}true")
        else:
            checks.append(f"{message}; rewrite the red sentence")

    # Number of random picks, and of distillations of each other encoder (one each).
    define(name="RandomSets", value=str(len(RANDOM_RUNS)))
    single: set[int] = {
        sum(1 for run in DISTILLED_RUNS if run.key == key and key in rows)
        for key in ("dinov3_noise_ipc10", "siglip2_noise_ipc10", "clip_noise_ipc10")
    }
    assert len(single) == 1, "DINOv3, SigLIP 2 and CLIP differ in their number of runs"
    define(name="SingleEncoderRuns", value=str(single.pop()))
    # Every text setting has the same number of distillation runs.
    arm_run_counts: set[int] = {len(arm.runs) for arm in TEXT_ARMS}
    assert len(arm_run_counts) == 1, "the text settings differ in their number of runs"
    define(name="TextArmRuns", value=str(arm_run_counts.pop()))
    # Old design against the baseline mean on validation too.
    old_val: list[float] = [
        printed(rows=rows, key=key, name=val)
        for key in ("siglip2_noise_ipc10", "siglip2_text_desc", "siglip2_text_bank")
    ]
    base_val_mean: float = float(fmt(base_val[0]))
    define(name="OldValBelowBaseMin", value=fmt(base_val_mean - max(old_val)))
    define(name="OldValBelowBaseMax", value=fmt(base_val_mean - min(old_val)))

    # Per-class orderings the text states in words (test recall, 5-seed means).
    def recall(key: str, name: str) -> float:
        return summaries[key]["test"][f"recall/{name}"]["mean"]

    random_recall: dict[str, list[float]] = {
        name: [recall(key=run.key, name=name) for run in RANDOM_RUNS] for name in names
    }
    base_recall: dict[str, list[float]] = {
        name: [recall(key=key, name=name) for key in BASE_ARM.runs] for name in names
    }
    sig_const_keys: tuple[str, ...] = (
        ARM_BY_STEM["SigArm"].runs + ARM_BY_STEM["BankArm"].runs
    )
    eg_keys: tuple[str, ...] = ARM_BY_STEM["EgArm"].runs
    decay_first, decay_rerun = ARM_BY_STEM["DecayArm"].runs
    # Largest per-class drop of the constant-weight SigLIP 2 runs from the baseline mean.
    sig_drop: dict[str, float] = {
        name: float(np.mean(base_recall[name]))
        - float(np.mean([recall(key=key, name=name) for key in sig_const_keys]))
        for name in names
    }
    # DINOv3 and the pooled baseline against the mean of the random picks.
    dino_gap: dict[str, float] = {
        name: float(np.mean(random_recall[name]))
        - recall(key="dinov3_noise_ipc10", name=name)
        for name in names
    }
    base_gap: dict[str, float] = {
        name: float(np.mean(random_recall[name])) - float(np.mean(base_recall[name]))
        for name in names
    }
    dino_nv: float = recall(key="dinov3_noise_ipc10", name="nv")

    def inside(value: float, name: str) -> bool:
        return min(base_recall[name]) <= value <= max(base_recall[name])

    for flag, holds, message in (
        (
            # vasc is the class the constant-weight SigLIP 2 runs lose most.
            "SigVascAsWritten",
            max(sig_drop, key=lambda name: sig_drop[name]) == "vasc",
            "vasc is no longer the class SigLIP 2 at constant weight loses most",
        ),
        (
            # DINOv3 on nv: inside the random range, above its mean; it loses most on bcc.
            "DinoClassAsWritten",
            min(random_recall["nv"]) <= dino_nv <= max(random_recall["nv"])
            and dino_nv > float(np.mean(random_recall["nv"]))
            and max(dino_gap, key=lambda name: dino_gap[name]) == "bcc",
            "DINOv3's nv recall or its worst class changed",
        ),
        (
            # Appendix D and A: per-class statements about the minority classes.
            "MinorityAsWritten",
            all(
                recall(key=key, name="vasc") < min(base_recall["vasc"])
                for key in sig_const_keys
            )
            and all(
                inside(value=recall(key=key, name="vasc"), name="vasc")
                and recall(key=key, name="df") > max(base_recall["df"])
                and recall(key=key, name="akiec") < min(base_recall["akiec"])
                for key in eg_keys
            )
            and inside(value=recall(key=decay_first, name="vasc"), name="vasc")
            and inside(value=recall(key=decay_first, name="df"), name="df")
            and recall(key=decay_rerun, name="vasc") < min(base_recall["vasc"])
            and recall(key=decay_rerun, name="df") > max(base_recall["df"])
            and set(sorted(base_gap, key=lambda name: base_gap[name])[-2:])
            == {"vasc", "df"},
            "a per-class statement about vasc, df or akiec no longer holds",
        ),
        (
            # Both EmbeddingGemma 2 runs are above both SigLIP 2 description runs, and
            # the closest pair is about the rerun spread (within half a point of it).
            "EgCloseAsWritten",
            min(eg) > max(sig) and abs((min(eg) - max(sig)) - spread) < 0.5,
            (
                "the closest EmbeddingGemma 2 / SigLIP 2 description pair is no longer"
                " above and about the rerun spread"
            ),
        ),
    ):
        macros.append(rf"\newif\if{flag}")
        if holds:
            macros.append(rf"\{flag}true")
        else:
            checks.append(f"{message}; rewrite the red sentence")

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
    eg_keys: tuple[str, ...] = ARM_BY_STEM["EgArm"].runs
    sig_keys: tuple[str, ...] = (
        ARM_BY_STEM["SigArm"].runs + ARM_BY_STEM["DecayArm"].runs
    )
    bank_keys: tuple[str, ...] = ARM_BY_STEM["BankArm"].runs
    eg_values: list[float] = [
        value for key in eg_keys for value in cosine.get(key, {}).values()
    ]
    sig_values: list[float] = [
        value for key in sig_keys for value in cosine.get(key, {}).values()
    ]
    bank_values: list[float] = [
        value for key in bank_keys for value in cosine.get(key, {}).values()
    ]
    sig_classes: set[int] = {label for key in sig_keys for label in cosine.get(key, {})}
    define(name="CosStartEgMin", value=f"{min(eg_values):.2f}")
    define(name="CosStartEgMax", value=f"{max(eg_values):.2f}")
    define(name="CosStartEgLogs", value=str(len(eg_values)))
    define(name="CosStartEgClassTotal", value=str(len(classes) * len(eg_keys)))
    define(name="CosStartSigMin", value=f"{min(sig_values):.2f}")
    define(name="CosStartSigMax", value=f"{max(sig_values):.2f}")
    define(
        name="CosStartSigClassNames",
        value="、".join(by_label[label] for label in sorted(sig_classes)),
    )
    define(name="CosStartSigRuns", value=str(len(sig_values)))
    define(name="CosStartBankMin", value=f"{min(bank_values):.2f}")
    define(name="CosStartBankMax", value=f"{max(bank_values):.2f}")
    # Loss value 1 - cosine at step 0: SigLIP 2 descriptions over EmbeddingGemma 2.
    define(
        name="LossRatioSigEg",
        value=fmt((1 - np.mean(sig_values)) / (1 - np.mean(eg_values)), 1),
    )
    define(name="LossStartEg", value=fmt(1 - np.mean(eg_values)))
    define(name="CosStartEgMean", value=fmt(np.mean(eg_values)))
    define(name="CosStartSigMean", value=fmt(np.mean(sig_values)))
    define(name="LossStartSig", value=fmt(1 - np.mean(sig_values)))

    # Weight decay of the decay runs, and the size of the class text bank.
    decay_steps: set[int] = {
        json.loads(path.read_text())["args"]["text_decay_steps"]
        for key in ARM_BY_STEM["DecayArm"].runs
        for path in (DISTILLED_DIR / key).glob("run-*.json")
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

    # Pixel distance between synthetic image sets (0-255, image i against image i).
    label_of: dict[str, int] = {item["short_name"]: item["label"] for item in classes}

    def pixel_difference(first: str, second: str, name: str) -> str:
        folders: list[Path] = [
            DISTILLED_DIR / key / f"{label_of[name]:04d}" for key in (first, second)
        ]
        files: list[list[str]] = [
            sorted(path.name for path in folder.glob("*.png")) for folder in folders
        ]
        assert files[0] == files[1] and files[0], (first, second, name)
        stacks: list[np.ndarray] = [
            np.stack(
                [
                    np.asarray(Image.open(folder / file).convert("RGB"), np.float64)
                    for file in files[0]
                ]
            )
            for folder in folders
        ]
        same_machine: bool = class_machines(run=RUN_BY_KEY[first]).get(
            label_of[name]
        ) == class_machines(run=RUN_BY_KEY[second]).get(label_of[name])
        if not same_machine:
            checks.append(
                f"pixel pair {first} / {second} ({name}) ran on different machines;"
                " the text says every quoted pair ran on one machine"
            )
        return fmt(float(np.abs(stacks[0] - stacks[1]).mean()), 1)

    define(
        name="PixVascDescDecay",
        value=pixel_difference(
            first="mocov3_text_siglip2_desc",
            second="mocov3_text_siglip2_desc_decay",
            name="vasc",
        ),
    )
    define(
        name="PixVascDescDecayRerun",
        value=pixel_difference(
            first="mocov3_text_siglip2_desc_seed100",
            second="mocov3_text_siglip2_desc_decay_seed100",
            name="vasc",
        ),
    )
    define(
        name="PixVascBaseDesc",
        value=pixel_difference(
            first="mocov3_noise_ipc10", second="mocov3_text_siglip2_desc", name="vasc"
        ),
    )
    seed_pairs: list[float] = [
        float(pixel_difference(first=first, second=second, name="vasc"))
        for index, first in enumerate(BASE_ARM.runs)
        for second in BASE_ARM.runs[index + 1 :]
    ]
    define(name="PixVascBaseSeedMin", value=fmt(min(seed_pairs), 1))
    define(name="PixVascBaseSeedMax", value=fmt(max(seed_pairs), 1))
    # nv of the default seed: the only class where the EmbeddingGemma 2 run, the SigLIP 2
    # run and the no-text run all ran on the same machine.
    define(
        name="PixNvBaseEg",
        value=pixel_difference(
            first="mocov3_noise_ipc10", second="mocov3_text_eg2_desc", name="nv"
        ),
    )
    define(
        name="PixNvBaseSig",
        value=pixel_difference(
            first="mocov3_noise_ipc10", second="mocov3_text_siglip2_desc", name="nv"
        ),
    )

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
    minority_table(classes=classes, summaries=summaries, macros=macros)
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
    overview_figure(summaries=summaries)
    pipeline_figure(
        args=json.loads(
            min((DISTILLED_DIR / "dinov3_noise_ipc10").glob("run-*.json")).read_text()
        )["args"],
        num_classes=len(classes),
        text_views=json.loads(
            min((DISTILLED_DIR / "mocov3_text_eg2_desc").glob("run-*.json")).read_text()
        )["args"]["text_views"],
    )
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
