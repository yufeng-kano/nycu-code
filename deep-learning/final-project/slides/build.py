"""Build HTML chart fragments from the result files and splice them into the slides.

Slides in src/project/slides/*.html carry <!--CHART:name--> placeholders; the finished
deck files go to deck/project/. Every plotted number is read from the result files,
except the paper's ImageNette number, which is a published constant.

Charts are absolutely placed <div> marks and <p> labels inside one <div class="chart">.
Labels use the chart-* classes of deck.css (28px or more).
"""

import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

HERE: Path = Path(__file__).resolve().parent
REPO: Path = HERE.parent
EVAL: Path = REPO / "outputs" / "eval" / "dermamnist"
INET: Path = REPO / "outputs" / "eval" / "imagenette"
SRC: Path = HERE / "src" / "project"
OUT: Path = HERE / "deck" / "project"

# ImageNette, DINOv3, from noise, 10 images per class: top-1 (%) as the paper reports it
PAPER_IMAGENETTE: tuple[float, float] = (56.4, 0.8)

BASE_RUNS: tuple[str, ...] = (
    "mocov3_noise_ipc10",
    "mocov3_noise_ipc10_seed100",
    "mocov3_noise_ipc10_seed200",
)
# (row name, first run); every text arm has a rerun with the suffix _seed100
ARMS: tuple[tuple[str, str], ...] = (
    ("EmbeddingGemma 2", "mocov3_text_eg2_desc"),
    ("SigLIP 2 descriptions", "mocov3_text_siglip2_desc"),
    ("SigLIP 2 class bank", "mocov3_text_siglip2_bank"),
    ("SigLIP 2, weight 1 → 0", "mocov3_text_siglip2_desc_decay"),
)
DOT: int = 36  # dot diameter in px, must match .dot in deck.css


def score(run: str, key: str = "balanced_accuracy", split: str = "test") -> float:
    return json.loads((EVAL / run / "summary.json").read_text())[split][key]["mean"]


def pin(text: str, cls: str, left: float, top: float, width: float, align: str) -> str:
    return (
        f'<p class="{cls} pin" style="left:{left:.0f}px;top:{top:.0f}px;'
        f'width:{width:.0f}px;text-align:{align}">{text}</p>'
    )


def mark(cls: str, left: float, top: float, width: float, height: float) -> str:
    return (
        f'<div class="{cls}" style="left:{left:.0f}px;top:{top:.0f}px;'
        f'width:{width:.0f}px;height:{height:.0f}px"></div>'
    )


@dataclass
class Panel:
    """One x axis of a dot chart: a value list per row, a shaded band, the axis range."""

    title: str
    values: list[list[float]]
    styles: list[str]
    band: tuple[float, float]
    band_label: str
    lo: float
    hi: float
    step: float
    width: int
    show_values: bool


def dot_chart(
    names: list[str],
    panels: list[Panel],
    verdicts: list[str],
    header: str,
    name_w: int,
    row_h: int,
    gap: int,
) -> str:
    """Rows of dots, one row per name, over one or more panels side by side.

    The band (for example the no-text runs) is shaded behind the rows. A verdict
    column is drawn right of the last panel when verdicts are given.
    """
    total_w = (
        name_w
        + sum(p.width for p in panels)
        + gap * (len(panels) - 1)
        + (gap + 420 if verdicts else 0)
    )
    top = 0
    html: list[str] = []
    if header:
        html.append(
            pin(
                text=header,
                cls="chart-label",
                left=0,
                top=top,
                width=total_w,
                align="left",
            )
        )
        top += 56
    if any(p.band_label for p in panels):
        top += 64
    elif any(p.title for p in panels):
        top += 48
    y0 = top
    height = len(names) * row_h
    for index, name in enumerate(names):
        html.append(
            pin(
                text=name,
                cls="chart-name",
                left=0,
                top=y0 + index * row_h + row_h / 2 - 19,
                width=name_w - 24,
                align="left",
            )
        )
    x = name_w
    for panel in panels:
        scale = panel.width / (panel.hi - panel.lo)
        if panel.title:
            html.append(
                pin(
                    text=panel.title,
                    cls="chart-name",
                    left=x,
                    top=y0 - 48,
                    width=panel.width,
                    align="left",
                )
            )
        tick = panel.lo
        while tick <= panel.hi + 1e-9:
            tx = x + (tick - panel.lo) * scale
            html.append(mark(cls="gridline", left=tx, top=y0, width=0, height=height))
            html.append(
                pin(
                    text=f"{tick:g}",
                    cls="chart-label",
                    left=tx - 50,
                    top=y0 + height + 10,
                    width=100,
                    align="center",
                )
            )
            tick += panel.step
        bx = x + (panel.band[0] - panel.lo) * scale
        bw = (panel.band[1] - panel.band[0]) * scale
        html.append(mark(cls="band", left=bx, top=y0, width=bw, height=height))
        if panel.band_label:
            html.append(
                pin(
                    text=panel.band_label,
                    cls="chart-label",
                    left=bx + bw / 2 - 200,
                    top=y0 - 60,
                    width=400,
                    align="center",
                )
            )
        for index, (values, style) in enumerate(zip(panel.values, panel.styles)):
            cy = y0 + index * row_h + row_h / 2
            xs = [x + (v - panel.lo) * scale for v in sorted(values)]
            # two dots at the same spot move apart a little, so both stay visible;
            # dots that only overlap stay on the row's baseline (the white ring separates them)
            shifts = [0.0] * len(xs)
            for i in range(1, len(xs)):
                if xs[i] - xs[i - 1] < 4:
                    shifts[i - 1], shifts[i] = -8.0, 8.0
            for value, dx, shift in zip(sorted(values), xs, shifts):
                html.append(
                    mark(
                        cls=f"dot {style}",
                        left=dx - DOT / 2,
                        top=cy - DOT / 2 + shift,
                        width=DOT,
                        height=DOT,
                    )
                )
                if panel.show_values:
                    html.append(
                        pin(
                            text=f"{value:.2f}",
                            cls="chart-value",
                            left=dx - 60,
                            top=cy - DOT / 2 - 42,
                            width=120,
                            align="center",
                        )
                    )
        x += panel.width + gap
    for index, verdict in enumerate(verdicts):
        html.append(
            pin(
                text=verdict,
                cls="chart-verdict",
                left=x + 8,
                top=y0 + index * row_h + row_h / 2 - 18,
                width=412,
                align="left",
            )
        )
    full_h = y0 + height + 56
    return (
        f'<div class="chart" style="width:{total_w:.0f}px;height:{full_h:.0f}px">'
        + "".join(html)
        + "</div>"
    )


def verdict(values: list[float], band: tuple[float, float]) -> str:
    """Where a pair of runs lands against the band, in a few words."""
    below = sum(v < band[0] for v in values)
    above = sum(v > band[1] for v in values)
    inside = len(values) - below - above
    if above:
        # a run above the band by less than the band's own width is not a gain
        if max(values) - band[1] < band[1] - band[0]:
            return "at the edge, not a gain"
        return "above the band"
    if below == len(values):
        return "below the band"
    if inside == len(values):
        return "inside the band"
    return "one inside, one below"


def class_bars() -> str:
    """Training images per class, largest first; the largest class carries the accent."""
    classes = json.loads((REPO / "data" / "dermamnist" / "classes.json").read_text())[
        "classes"
    ]
    order = sorted(classes, key=lambda c: c["counts"]["train"], reverse=True)
    name_w, bar_max, row_h, bar_h = 130, 620, 72, 44
    scale = bar_max / order[0]["counts"]["train"]
    html: list[str] = []
    for index, item in enumerate(order):
        n = item["counts"]["train"]
        top = index * row_h
        width = max(n * scale, 6)
        html.append(
            pin(
                text=item["short_name"],
                cls="chart-name",
                left=0,
                top=top + row_h / 2 - 19,
                width=name_w - 24,
                align="right",
            )
        )
        bar = "bar-acc" if index == 0 else "bar-gray"
        html.append(
            mark(
                cls=f"pin {bar}",
                left=name_w,
                top=top + (row_h - bar_h) / 2,
                width=width,
                height=bar_h,
            )
        )
        html.append(
            pin(
                text=f"{n:,}",
                cls="chart-value",
                left=name_w + width + 16,
                top=top + row_h / 2 - 18,
                width=160,
                align="left",
            )
        )
    html.append(
        mark(cls="vaxis", left=name_w, top=0, width=0, height=len(order) * row_h)
    )
    return (
        f'<div class="chart" style="width:{name_w + bar_max + 180}px;height:{len(order) * row_h}px">'
        + "".join(html)
        + "</div>"
    )


def bars_inet() -> str:
    """ImageNette top-1: the paper, the official images and our own, on a zero-based axis."""
    bars: list[tuple[str, float, float, str]] = [
        ("Paper", PAPER_IMAGENETTE[0], PAPER_IMAGENETTE[1], "bar-light")
    ]
    for folder, name, cls in (
        ("official_dinov3_noise_ipc10", "Paper's images", "bar-gray"),
        ("own_dinov3_noise_ipc10", "Our images", "bar-acc"),
    ):
        values = [
            json.loads((INET / folder / f"hard_seed{seed}.json").read_text())[
                "final_top1"
            ]
            for seed in (42, 43, 44)
        ]
        bars.append((name, mean(values), stdev(values), cls))
    print(
        "[numbers] imagenette", [(n, round(m, 2), round(s, 2)) for n, m, s, _ in bars]
    )
    axis_w, col_w, bar_w, track_h, top0 = 90, 300, 180, 360, 104
    scale = track_h / 60
    html: list[str] = [
        pin(
            text="ImageNette top-1 accuracy (%)",
            cls="chart-label",
            left=0,
            top=0,
            width=700,
            align="left",
        )
    ]
    base = top0 + track_h
    for tick in (0, 20, 40, 60):
        y = base - tick * scale
        html.append(
            pin(
                text=f"{tick}",
                cls="chart-label",
                left=0,
                top=y - 17,
                width=axis_w - 20,
                align="right",
            )
        )
        html.append(
            mark(
                cls="axis" if tick == 0 else "hgrid",
                left=axis_w,
                top=y,
                width=3 * col_w,
                height=0,
            )
        )
    for index, (name, value, std, cls) in enumerate(bars):
        cx = axis_w + index * col_w + col_w / 2
        h = value * scale
        html.append(
            mark(
                cls=f"pin {cls}",
                left=cx - bar_w / 2,
                top=base - h,
                width=bar_w,
                height=h,
            )
        )
        # whisker: plus or minus one standard deviation
        html.append(
            mark(
                cls="whisker",
                left=cx - 1.5,
                top=base - (value + std) * scale,
                width=0,
                height=2 * std * scale,
            )
        )
        html.append(
            mark(
                cls="whisker-cap",
                left=cx - 16,
                top=base - (value + std) * scale,
                width=32,
                height=0,
            )
        )
        html.append(
            mark(
                cls="whisker-cap",
                left=cx - 16,
                top=base - (value - std) * scale,
                width=32,
                height=0,
            )
        )
        digits = 1 if name == "Paper" else 2
        html.append(
            pin(
                text=f"{value:.{digits}f}",
                cls="chart-value",
                left=cx - 100,
                top=top0 - 52,
                width=200,
                align="center",
            )
        )
        html.append(
            pin(
                text=name,
                cls="chart-name",
                left=cx - col_w / 2,
                top=base + 16,
                width=col_w,
                align="center",
            )
        )
    return (
        f'<div class="chart" style="width:{axis_w + 3 * col_w}px;height:{base + 64:.0f}px">'
        + "".join(html)
        + "</div>"
    )


def bar_chart(
    rows: list[tuple[str, float, str]],
    groups: dict[int, str],
    scale_max: float,
) -> str:
    """Horizontal bars on test balanced accuracy, with the lowest random draw dashed.

    rows: (name, value, bar class). groups: row index -> label above the group that
    starts there ("" for a gap without a label). scale_max: the value of the longest bar.
    """
    name_w, bar_max, row_h, bar_h, top0 = 300, 1000, 64, 40, 56
    scale = bar_max / scale_max
    # values sit in one column right of the longest bar, clear of the reference line
    value_x = name_w + bar_max + 24
    html: list[str] = [
        pin(
            text="Balanced accuracy on test (%) · dashed: lowest random draw",
            cls="chart-label",
            left=0,
            top=0,
            width=1300,
            align="left",
        )
    ]
    top = top0
    for index, (name, value, cls) in enumerate(rows):
        if index in groups:
            top += 16 if index else 0
            if groups[index]:
                html.append(
                    pin(
                        text=groups[index],
                        cls="chart-label",
                        left=name_w + 12,
                        top=top,
                        width=600,
                        align="left",
                    )
                )
                top += 44
        html.append(
            pin(
                text=name,
                cls="chart-name",
                left=0,
                top=top + row_h / 2 - 19,
                width=name_w - 24,
                align="right",
            )
        )
        html.append(
            mark(
                cls=f"pin {cls}",
                left=name_w,
                top=top + (row_h - bar_h) / 2,
                width=value * scale,
                height=bar_h,
            )
        )
        html.append(
            pin(
                text=f"{value:.2f}",
                cls="chart-value",
                left=value_x,
                top=top + row_h / 2 - 18,
                width=110,
                align="right",
            )
        )
        top += row_h
    low = min(score(run=f"random_ipc10_s{s}") for s in range(3))
    html.append(
        mark(
            cls="refline",
            left=name_w + low * scale,
            top=top0,
            width=0,
            height=top - top0,
        )
    )
    html.append(mark(cls="vaxis", left=name_w, top=top0, width=0, height=top - top0))
    return (
        f'<div class="chart" style="width:{value_x + 110}px;height:{top:.0f}px">'
        + "".join(html)
        + "</div>"
    )


def bars_random() -> str:
    """All images, the three random draws and the best distilled set (DINOv3)."""
    full = score(run="full")
    rows: list[tuple[str, float, str]] = [
        ("All 7,007 images", full, "bar-light"),
        *[
            (f"Random draw {s + 1}", score(run=f"random_ipc10_s{s}"), "bar-ink")
            for s in range(3)
        ],
        ("DINOv3", score(run="dinov3_noise_ipc10"), "bar-acc"),
    ]
    return bar_chart(rows=rows, groups={0: "", 1: "", 4: ""}, scale_max=full)


def bars_encoders() -> str:
    """The four encoders, image-only against image-text; the axis ends at 50."""
    rows: list[tuple[str, float, str]] = [
        ("DINOv3", score(run="dinov3_noise_ipc10"), "bar-ink"),
        ("MoCo-v3", score(run=BASE_RUNS[0]), "bar-ink"),
        ("SigLIP 2", score(run="siglip2_noise_ipc10"), "bar-gray"),
        ("CLIP", score(run="clip_noise_ipc10"), "bar-gray"),
    ]
    return bar_chart(
        rows=rows,
        groups={0: "Image-only", 2: "Image-text"},
        scale_max=50.0,
    )


def dots_noise() -> str:
    """The three no-text runs on one axis, with the band they span shaded."""
    runs = [
        (score(run=r), name)
        for r, name in zip(BASE_RUNS, ("first run", "seed 100", "seed 200"))
    ]
    values = [v for v, _ in runs]
    lo, hi, width, x0, band_h = 42.0, 45.0, 1200, 60, 250
    scale = width / (hi - lo)
    band = (min(values), max(values))
    print(
        f"[numbers] base {values} mean {mean(values):.2f} spread {band[1] - band[0]:.2f}"
    )
    top0 = 56
    html: list[str] = [
        pin(
            text="Balanced accuracy on test (%)",
            cls="chart-label",
            left=0,
            top=0,
            width=1200,
            align="left",
        )
    ]
    tick = lo
    while tick <= hi + 1e-9:
        tx = x0 + (tick - lo) * scale
        html.append(mark(cls="gridline", left=tx, top=top0, width=0, height=band_h))
        html.append(
            pin(
                text=f"{tick:g}",
                cls="chart-label",
                left=tx - 50,
                top=top0 + band_h + 10,
                width=100,
                align="center",
            )
        )
        tick += 0.5
    bx = x0 + (band[0] - lo) * scale
    bw = (band[1] - band[0]) * scale
    html.append(mark(cls="band", left=bx, top=top0, width=bw, height=band_h))
    cy = top0 + band_h / 2
    for value, name in runs:
        dx = x0 + (value - lo) * scale
        # the upper edge is the mark a text term has to clear: the slide's one accent
        style = "dot-acc" if value == band[1] else "dot-ink"
        html.append(
            mark(
                cls=f"dot {style}",
                left=dx - DOT / 2,
                top=cy - DOT / 2,
                width=DOT,
                height=DOT,
            )
        )
        html.append(
            pin(
                text=f"{value:.2f}",
                cls="chart-value",
                left=dx - 60,
                top=cy - DOT / 2 - 44,
                width=120,
                align="center",
            )
        )
        html.append(
            pin(
                text=name,
                cls="chart-label",
                left=dx - 90,
                top=cy + DOT / 2 + 10,
                width=180,
                align="center",
            )
        )
    html.append(
        pin(
            text=f"noise band, {band[1] - band[0]:.2f} points",
            cls="chart-label",
            left=bx + bw / 2 - 200,
            top=top0 + band_h - 48,
            width=400,
            align="center",
        )
    )
    return (
        f'<div class="chart" style="width:{x0 + width + 60}px;height:{top0 + band_h + 56}px">'
        + "".join(html)
        + "</div>"
    )


def dots_text() -> str:
    """Each text arm's two runs against the band of the three no-text runs, on test."""
    base = [score(run=r) for r in BASE_RUNS]
    band = (min(base), max(base))
    values = [[score(run=r), score(run=f"{r}_seed100")] for _, r in ARMS]
    eg2, decay = values[0], values[3]
    print(
        f"[numbers] eg2 {eg2} lowest below band by {band[0] - min(eg2):.2f}; "
        f"decay {decay} mean {mean(decay):.2f}, above band by {max(decay) - band[1]:.2f}; "
        f"base mean {mean(base):.2f}"
    )
    panel = Panel(
        title="",
        values=values,
        styles=["dot-gray", "dot-gray", "dot-gray", "dot-hollow"],
        band=band,
        band_label="no text term, 3 runs",
        lo=38.0,
        hi=45.0,
        step=1.0,
        width=760,
        show_values=True,
    )
    return dot_chart(
        names=[name for name, _ in ARMS],
        panels=[panel],
        # "below the band" is visible in the chart, so only the other verdicts are written
        verdicts=[
            "" if text == "below the band" else text
            for text in (verdict(values=v, band=band) for v in values)
        ],
        header="Balanced accuracy (%)",
        name_w=440,
        row_h=92,
        gap=40,
    )


def dots_valtest() -> str:
    """EmbeddingGemma 2 and SigLIP 2 descriptions on test and on validation, same axis."""
    arms = [ARMS[0], ARMS[1]]
    panels: list[Panel] = []
    for split, title in (("test", "On test"), ("val", "On validation")):
        base = [score(run=r, split=split) for r in BASE_RUNS]
        values = [
            [score(run=r, split=split), score(run=f"{r}_seed100", split=split)]
            for _, r in arms
        ]
        print(f"[numbers] {split}: base {[round(v, 2) for v in base]}; arms {values}")
        panels.append(
            Panel(
                title=title,
                values=values,
                styles=["dot-acc", "dot-gray"],
                band=(min(base), max(base)),
                band_label="",
                lo=38.0,
                hi=48.0,
                step=2.0,
                width=540,
                show_values=False,
            )
        )
    return dot_chart(
        names=[name for name, _ in arms],
        panels=panels,
        verdicts=[],
        header="Balanced accuracy (%) · shaded band: no text term",
        name_w=440,
        row_h=110,
        gap=120,
    )


def dots_minority() -> str:
    """Recall of the two smallest classes, vasc and df, for the baseline and each text arm."""
    panels: list[Panel] = []
    for cls, lo, hi, step in (("vasc", 40.0, 75.0, 5.0), ("df", 20.0, 55.0, 5.0)):
        key = f"recall/{cls}"
        base = [score(run=r, key=key) for r in BASE_RUNS]
        values = [
            [score(run=r, key=key), score(run=f"{r}_seed100", key=key)] for _, r in ARMS
        ]
        print(
            f"[numbers] {cls} recall: base {[round(v, 1) for v in base]}; arms {values}"
        )
        n_test = next(
            c["counts"]["test"]
            for c in json.loads(
                (REPO / "data" / "dermamnist" / "classes.json").read_text()
            )["classes"]
            if c["short_name"] == cls
        )
        panels.append(
            Panel(
                title=f"{cls} · {n_test} test images",
                values=values,
                styles=["dot-gray", "dot-gray", "dot-gray", "dot-hollow"],
                band=(min(base), max(base)),
                band_label="",
                lo=lo,
                hi=hi,
                step=step,
                width=520,
                show_values=False,
            )
        )
    return dot_chart(
        names=[name for name, _ in ARMS],
        panels=panels,
        verdicts=[],
        header="Recall on test (%) · shaded band: no text term",
        name_w=440,
        row_h=76,
        gap=120,
    )


def main() -> None:
    charts = {
        "class_bars": class_bars(),
        "bars_inet": bars_inet(),
        "bars_random": bars_random(),
        "bars_encoders": bars_encoders(),
        "dots_noise": dots_noise(),
        "dots_text": dots_text(),
        "dots_valtest": dots_valtest(),
        "dots_minority": dots_minority(),
    }
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "slides").mkdir(parents=True)
    shutil.copy(SRC / "deck.json", OUT / "deck.json")
    shutil.copy(SRC / "deck.css", OUT / "deck.css")
    for path in sorted((SRC / "slides").glob("*.html")):
        text = path.read_text()
        for name, html in charts.items():
            text = text.replace(f"<!--CHART:{name}-->", html)
        if "<!--CHART:" in text:
            sys.exit(f"unfilled chart in {path.name}")
        (OUT / "slides" / path.name).write_text(text)
    print(
        "[build] slides:",
        ", ".join(p.stem for p in sorted((OUT / "slides").glob("*.html"))),
    )


if __name__ == "__main__":
    main()
