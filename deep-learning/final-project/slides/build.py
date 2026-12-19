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


def score(run: str, key: str = "balanced_accuracy", split: str = "test") -> float:
    """One run's score, rounded as the report prints it, so that means over runs
    are means of the printed values and agree with the report's figures."""
    value = json.loads((EVAL / run / "summary.json").read_text())[split][key]["mean"]
    return round(value, 2)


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


def range_bars(
    names: list[str],
    styles: list[str],
    panels: list[tuple[str, list[list[float]]]],
    header: str,
    scale_end: float,
    digits: int,
    reference: bool,
) -> str:
    """Horizontal bars at the mean of each row's runs, with a line from the lowest to the
    highest run, over one or two panels that share the name column.

    panels: (title, runs per row). scale_end: the value at the right end of every panel.
    With reference=True the first row is the no-text baseline: a gap follows it and a
    dashed line marks its mean in each panel. A row whose runs span less than the line
    width (equal runs) gets no line.
    One panel: the values stand in one column right of the scale end, as in bar_chart.
    Two panels: the values stand in one column just right of the panel's highest run and
    dashed line, so they are not read as part of the next panel.
    """
    row_h, bar_h, cap_h, stroke, gap = 64, 40, 12, 3, 56
    if len(panels) == 1:
        name_w, bar_max, panel_w = 380, 1000, 1000 + 24 + 110
    else:
        # the full 1664px content width, split between the name column and the panels
        name_w = 350
        bar_max = (1664 - name_w - gap) // 2 - 16 - 100
        panel_w = bar_max + 16 + 100
    scale = bar_max / scale_end
    total_w = name_w + len(panels) * panel_w + (len(panels) - 1) * gap
    html: list[str] = [
        pin(
            text=header,
            cls="chart-label",
            left=0,
            top=0,
            width=total_w,
            align="left",
        )
    ]
    top0 = 56 + (48 if any(title for title, _ in panels) else 0)
    tops: list[float] = []
    top = top0
    for index, name in enumerate(names):
        top += 16 if reference and index == 1 else 0
        tops.append(top)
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
        top += row_h
    x = name_w
    for title, rows in panels:
        if title:
            html.append(
                pin(
                    text=title,
                    cls="chart-name",
                    left=x + 12,
                    top=top0 - 48,
                    width=panel_w,
                    align="left",
                )
            )
        ref = mean(rows[0]) if reference else 0.0
        if len(panels) == 1:
            value_x, value_w, align = x + bar_max + 24, 110, "right"
        else:
            # one left-aligned column just right of the panel's highest run and dashed line
            value_x = x + max(ref, *[max(runs) for runs in rows]) * scale + 16
            value_w, align = 100, "left"
        for row_top, runs, style in zip(tops, rows, styles):
            html.append(
                mark(
                    cls=f"pin {style}",
                    left=x,
                    top=row_top + (row_h - bar_h) / 2,
                    width=mean(runs) * scale,
                    height=bar_h,
                )
            )
            html.append(
                pin(
                    text=f"{mean(runs):.{digits}f}",
                    cls="chart-value",
                    left=value_x,
                    top=row_top + row_h / 2 - 18,
                    width=value_w,
                    align=align,
                )
            )
        if reference:
            html.append(
                mark(
                    cls="refline",
                    left=x + ref * scale,
                    top=top0,
                    width=0,
                    height=top - top0,
                )
            )
        # whiskers last, so they sit on top of bars and the dashed line; each is drawn
        # twice, a 1px white outline first, so the ink line still reads over an ink bar
        for row_top, runs in zip(tops, rows):
            cy = row_top + row_h / 2
            lo, hi = x + min(runs) * scale, x + max(runs) * scale
            if hi - lo < stroke:
                continue
            for cls, pad in (("err-halo", 1), ("err", 0)):
                html.append(
                    mark(
                        cls=cls,
                        left=lo - pad,
                        top=cy - stroke / 2 - pad,
                        width=hi - lo + 2 * pad,
                        height=stroke + 2 * pad,
                    )
                )
                for end in (lo, hi):
                    html.append(
                        mark(
                            cls=cls,
                            left=end - stroke / 2 - pad,
                            top=cy - cap_h / 2 - pad,
                            width=stroke + 2 * pad,
                            height=cap_h + 2 * pad,
                        )
                    )
        html.append(mark(cls="vaxis", left=x, top=top0, width=0, height=top - top0))
        x += panel_w + gap
    return (
        f'<div class="chart" style="width:{total_w}px;height:{top:.0f}px">'
        + "".join(html)
        + "</div>"
    )


def print_runs(label: str, names: list[str], rows: list[list[float]]) -> None:
    """Mean, lowest and highest run of every row, for the build log."""
    print(
        f"[numbers] {label}:",
        "; ".join(
            f"{name} mean {mean(runs):.2f} range {min(runs):.2f}-{max(runs):.2f}"
            for name, runs in zip(names, rows)
        ),
    )


def bars_noise() -> str:
    """The three no-text MoCo-v3 runs, one bar each."""
    names = ["First run", "Seed 100", "Seed 200"]
    values = [score(run=r) for r in BASE_RUNS]
    print(
        f"[numbers] base {[round(v, 2) for v in values]} mean {mean(values):.2f} "
        f"spread {max(values) - min(values):.2f}"
    )
    return range_bars(
        names=names,
        styles=["bar-ink" for _ in values],
        panels=[("", [[v] for v in values])],
        header="Balanced accuracy on test (%) · MoCo-v3, no text term, one bar per run",
        scale_end=50.0,
        digits=2,
        reference=False,
    )


def bars_text() -> str:
    """The no-text baseline and each text arm on test: mean, lowest to highest run."""
    names = ["No text term", *[name for name, _ in ARMS]]
    rows = [
        [score(run=r) for r in BASE_RUNS],
        *[[score(run=r), score(run=f"{r}_seed100")] for _, r in ARMS],
    ]
    print_runs(label="text arms, test", names=names, rows=rows)
    return range_bars(
        names=names,
        styles=["bar-ink"] + ["bar-gray"] * len(ARMS),
        panels=[("", rows)],
        header=(
            "Balanced accuracy on test (%) · bar: mean of the runs · "
            "line: lowest to highest run · dashed: no-text mean"
        ),
        scale_end=50.0,
        digits=2,
        reference=True,
    )


def bars_valtest() -> str:
    """No text term, EmbeddingGemma 2 and SigLIP 2 descriptions on test and on validation."""
    arms = [ARMS[0], ARMS[1]]
    names = ["No text term", *[name for name, _ in arms]]
    panels: list[tuple[str, list[list[float]]]] = []
    for split, title in (("test", "On test"), ("val", "On validation")):
        rows = [
            [score(run=r, split=split) for r in BASE_RUNS],
            *[
                [score(run=r, split=split), score(run=f"{r}_seed100", split=split)]
                for _, r in arms
            ],
        ]
        print_runs(label=split, names=names, rows=rows)
        panels.append((title, rows))
    return range_bars(
        names=names,
        styles=["bar-ink", "bar-acc", "bar-gray"],
        panels=panels,
        header=(
            "Balanced accuracy (%) · bar: mean of the runs · "
            "line: lowest to highest run · dashed: no-text mean"
        ),
        scale_end=50.0,
        digits=2,
        reference=True,
    )


def bars_minority() -> str:
    """Recall of the two smallest classes, vasc and df, for the baseline and each text arm."""
    names = ["No text term", *[name for name, _ in ARMS]]
    classes = json.loads((REPO / "data" / "dermamnist" / "classes.json").read_text())[
        "classes"
    ]
    panels: list[tuple[str, list[list[float]]]] = []
    for cls in ("vasc", "df"):
        key = f"recall/{cls}"
        rows = [
            [score(run=r, key=key) for r in BASE_RUNS],
            *[
                [score(run=r, key=key), score(run=f"{r}_seed100", key=key)]
                for _, r in ARMS
            ],
        ]
        print_runs(label=f"{cls} recall", names=names, rows=rows)
        n_test = next(c["counts"]["test"] for c in classes if c["short_name"] == cls)
        panels.append((f"{cls} · {n_test} test images", rows))
    return range_bars(
        names=names,
        styles=["bar-ink"] + ["bar-gray"] * len(ARMS),
        panels=panels,
        header=(
            "Recall on test (%) · bar: mean of the runs · "
            "line: lowest to highest run · dashed: no-text mean"
        ),
        scale_end=80.0,
        digits=1,
        reference=True,
    )


def main() -> None:
    charts = {
        "class_bars": class_bars(),
        "bars_inet": bars_inet(),
        "bars_random": bars_random(),
        "bars_encoders": bars_encoders(),
        "bars_noise": bars_noise(),
        "bars_text": bars_text(),
        "bars_valtest": bars_valtest(),
        "bars_minority": bars_minority(),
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
