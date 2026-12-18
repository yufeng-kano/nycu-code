"""Build HTML chart fragments from summary.json and splice them into the slides.

Slides in src/project/slides/*.html carry <!--CHART:name--> placeholders; the finished
deck files go to deck/project/. Every plotted number is read from the result files.
"""

import json
import shutil
import sys
from pathlib import Path

HERE: Path = Path(__file__).resolve().parent
REPO: Path = HERE.parent
EVAL: Path = REPO / "outputs" / "eval" / "dermamnist"
SRC: Path = HERE / "src" / "project"
OUT: Path = HERE / "deck" / "project"

# Colours live in deck.css as classes: one accent, the rest black and grays.
# Dot style = (marker class, value label class).
INK, ACCENT, GRAY, HOLLOW = (
    ("dink", ""),
    ("dacc", "acc"),
    ("dgray", "lgray"),
    ("dhollow", "lgray"),
)


EG2_RERUN: bool = (EVAL / "mocov3_text_eg2_desc_seed100" / "summary.json").exists()


def test(run: str, key: str = "balanced_accuracy") -> float:
    return json.loads((EVAL / run / "summary.json").read_text())["test"][key]["mean"]


def f2(value: float) -> str:
    return f"{value:.2f}"


def f1(value: float) -> str:
    return f"{value:.1f}"


def bars_random() -> str:
    scale = 14.0
    moco = [
        test(r)
        for r in (
            "mocov3_noise_ipc10",
            "mocov3_noise_ipc10_seed100",
            "mocov3_noise_ipc10_seed200",
        )
    ]
    rows = [
        ("All 7,007 training images", test("full"), "bink", f2(test("full")), False),
        (
            "Random draw 1",
            test("random_ipc10_s0"),
            "blight",
            f2(test("random_ipc10_s0")),
            False,
        ),
        (
            "Random draw 2",
            test("random_ipc10_s1"),
            "blight",
            f2(test("random_ipc10_s1")),
            False,
        ),
        (
            "Random draw 3",
            test("random_ipc10_s2"),
            "blight",
            f2(test("random_ipc10_s2")),
            False,
        ),
        (
            "DINOv3",
            test("dinov3_noise_ipc10"),
            "bacc",
            f2(test("dinov3_noise_ipc10")),
            True,
        ),
        (
            "MoCo-v3",
            moco[0],
            "bacc",
            f"{f2(moco[0])}  (reruns {f2(moco[1])}, {f2(moco[2])})",
            True,
        ),
        (
            "SigLIP 2",
            test("siglip2_noise_ipc10"),
            "bdark",
            f2(test("siglip2_noise_ipc10")),
            True,
        ),
        ("CLIP", test("clip_noise_ipc10"), "bdark", f2(test("clip_noise_ipc10")), True),
    ]
    html = ['<div class="plot" style="width:1664px;height:440px">', '<div class="col">']
    for label, value, cls, text, distilled in rows:
        lab_cls = "blab b" if distilled else "blab"
        html.append(
            f'<div class="brow"><p class="{lab_cls}">{label}</p><div class="bax">'
            f'<div class="{cls}" style="width:{value * scale:.0f}px;height:38px"></div>'
            f'<p class="bval">{text}</p></div></div>'
        )
    html.append("</div>")
    low = min(test(f"random_ipc10_s{s}") for s in range(3))
    # label width + row gap + axis border width
    x = 330 + 16 + 2 + low * scale
    # the line runs down to the DINOv3 row only, so it never crosses a value label
    html.append(
        f'<div class="vdash" style="left:{x:.0f}px;top:0px;height:{5 * 54}px"></div>'
    )
    html.append(
        f'<p class="t24 mut" style="position:absolute;left:{x + 12:.0f}px;top:-34px;width:400px;margin:0">'
        f"lowest random draw: {f2(low)}</p>"
    )
    html.append("</div>")
    return "\n".join(html)


def dot_plot(
    rows: list[tuple[str, str, list[float], tuple[str, str]]],
    band: tuple[float, float],
    lo: float,
    hi: float,
    step: float,
    row_h: int,
    digits: int,
    pending_row: int | None,
) -> str:
    x0, width = 544, 1000
    scale = width / (hi - lo)
    fmt = f2 if digits == 2 else f1
    height = len(rows) * row_h
    html = [f'<div class="plot" style="width:1664px;height:{height + 44}px">']
    tick = lo
    while tick <= hi + 1e-9:
        x = x0 + (tick - lo) * scale
        html.append(
            f'<div class="vline" style="left:{x:.0f}px;top:0px;height:{height}px"></div>'
        )
        html.append(
            f'<p class="tick" style="left:{x - 40:.0f}px;top:{height + 8}px">{tick:g}</p>'
        )
        tick += step
    bx = x0 + (band[0] - lo) * scale
    html.append(
        f'<div class="band" style="left:{bx:.0f}px;top:0px;width:{(band[1] - band[0]) * scale:.0f}px;height:{height}px"></div>'
    )
    for index, (label, sub, values, (marker, text_cls)) in enumerate(rows):
        top = index * row_h
        html.append(f'<p class="rlab" style="top:{top + 8}px">{label}</p>')
        html.append(f'<p class="rsub" style="top:{top + 42}px">{sub}</p>')
        xs = sorted((x0 + (v - lo) * scale, v) for v in values)
        for order, (x, value) in enumerate(xs):
            close = any(abs(x - other) < 70 for other, _ in xs if other != x)
            below = close and order % 2 == 1
            html.append(
                f'<div class="dot {marker}" style="left:{x - 13:.0f}px;top:{top + row_h // 2 + 4}px"></div>'
            )
            label_top = top + row_h // 2 + 34 if below else top + row_h // 2 - 26
            html.append(
                f'<p class="dlab {text_cls}" style="left:{x - 40:.0f}px;top:{label_top}px">{fmt(value)}</p>'
            )
        if pending_row == index:
            html.append(
                f'<p class="pending" style="position:absolute;left:{x0 + 12}px;top:{top + row_h // 2 - 20}px;width:556px;margin:0;white-space:nowrap;padding:6px 12px">'
                "EmbeddingGemma 2 rerun (seed 100): 重跑待補</p>"
            )
    html.append("</div>")
    return "\n".join(html)


def base_runs(key: str) -> list[float]:
    return [
        test(r, key)
        for r in (
            "mocov3_noise_ipc10",
            "mocov3_noise_ipc10_seed100",
            "mocov3_noise_ipc10_seed200",
        )
    ]


def arms(key: str) -> list[tuple[str, list[float]]]:
    return [
        (
            "eg2",
            [test("mocov3_text_eg2_desc", key)]
            + ([test("mocov3_text_eg2_desc_seed100", key)] if EG2_RERUN else []),
        ),
        (
            "sig_desc",
            [
                test("mocov3_text_siglip2_desc", key),
                test("mocov3_text_siglip2_desc_seed100", key),
            ],
        ),
        (
            "sig_bank",
            [
                test("mocov3_text_siglip2_bank", key),
                test("mocov3_text_siglip2_bank_seed100", key),
            ],
        ),
        (
            "decay",
            [
                test("mocov3_text_siglip2_desc_decay", key),
                test("mocov3_text_siglip2_desc_decay_seed100", key),
            ],
        ),
    ]


def dots_text() -> str:
    base = base_runs("balanced_accuracy")
    a = dict(arms("balanced_accuracy"))
    decay_mean = sum(a["decay"]) / 2
    base_mean = sum(base) / 3
    print(
        f"[numbers] base {base} mean {base_mean:.2f} spread {max(base) - min(base):.2f}"
    )
    print(
        f"[numbers] decay mean {decay_mean:.2f}; eg2 - base min {a['eg2'][0] - min(base):.2f}; decay2 - base max {max(a['decay']) - max(base):.2f}"
    )
    rows = [
        ("No text term (baseline)", "3 distillation seeds = the band", base, INK),
        (
            "EmbeddingGemma 2 · descriptions",
            "2 runs"
            if EG2_RERUN
            else f"first run {f2(min(base) - a['eg2'][0])} below the band",
            a["eg2"],
            GRAY,
        ),
        (
            "SigLIP 2 · descriptions",
            "2 runs, both below the band",
            a["sig_desc"],
            GRAY,
        ),
        (
            "SigLIP 2 · class text bank",
            "2 runs, both below the band",
            a["sig_bank"],
            GRAY,
        ),
        (
            "SigLIP 2 · descriptions, weight 1 → 0",
            f"mean {f2(decay_mean)}, baseline mean {f2(base_mean)}",
            a["decay"],
            HOLLOW,
        ),
    ]
    return dot_plot(
        rows=rows,
        band=(min(base), max(base)),
        lo=37,
        hi=45,
        step=1,
        row_h=72,
        digits=2,
        pending_row=None if EG2_RERUN else 1,
    )


def dots_vasc() -> str:
    key = "recall/vasc"
    base = base_runs(key)
    a = dict(arms(key))
    print(f"[numbers] vasc base {base}; arms {a}")
    rows = [
        (
            "No text term (baseline)",
            f"the band: {f1(min(base))}–{f1(max(base))}",
            base,
            INK,
        ),
        (
            "EmbeddingGemma 2 · descriptions",
            "2 runs" if EG2_RERUN else "first run inside the band",
            a["eg2"],
            GRAY,
        ),
        (
            "SigLIP 2 · descriptions",
            "2 runs, both below the band",
            a["sig_desc"],
            ACCENT,
        ),
        (
            "SigLIP 2 · class text bank",
            "2 runs, both below the band",
            a["sig_bank"],
            ACCENT,
        ),
        (
            "SigLIP 2 · descriptions, weight 1 → 0",
            "1 run inside, 1 run below",
            a["decay"],
            HOLLOW,
        ),
    ]
    return dot_plot(
        rows=rows,
        band=(min(base), max(base)),
        lo=40,
        hi=75,
        step=5,
        row_h=96,
        digits=1,
        pending_row=None if EG2_RERUN else 1,
    )


def class_bars() -> str:
    classes = json.loads((REPO / "data" / "dermamnist" / "classes.json").read_text())[
        "classes"
    ]
    order = sorted(classes, key=lambda c: c["counts"]["train"], reverse=True)
    total = sum(c["counts"]["train"] for c in classes)
    scale = 520 / order[0]["counts"]["train"]
    html = ['<div class="col">']
    for item in order:
        n = item["counts"]["train"]
        # the largest class carries the accent: it is the imbalance the title is about
        bar = "bacc" if item is order[0] else "bdark"
        html.append(
            f'<div class="brow" style="height:46px"><p class="blab" style="width:90px">{item["short_name"]}</p>'
            f'<div class="bax" style="height:46px"><div class="{bar}" style="width:{max(n * scale, 4):.0f}px;height:30px"></div>'
            f'<p class="bval" style="font-size:28px">{n:,} ({100 * n / total:.1f}%)</p></div></div>'
        )
    html.append("</div>")
    return "\n".join(html)


def main() -> None:
    charts = {
        "bars_random": bars_random(),
        "dots_text": dots_text(),
        "dots_vasc": dots_vasc(),
        "class_bars": class_bars(),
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
