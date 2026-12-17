"""Build the comparison table from the evaluation summaries, without copying numbers by hand.

Reads <eval_dir>/*/summary.json (written by dermadrift.evaluate) and writes
<out>.md and <out>.csv: one row per run, sorted by run name. Columns: test
balanced accuracy, test accuracy, val balanced accuracy (mean ± std over
seeds) and the per-class test recall (mean over seeds). Values in percent.

Run from the project root:
    scripts/run.sh dermadrift.results_table --eval_dir outputs/eval/dermamnist
"""

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--eval_dir", default="outputs/eval/dermamnist")
    parser.add_argument(
        "--out",
        default=None,
        help="Output path without suffix. Default outputs/tables/<eval_dir name>.",
    )
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    out = Path(args.out) if args.out else Path("outputs/tables") / eval_dir.name
    summary_paths = sorted(eval_dir.glob(pattern="*/summary.json"))
    if not summary_paths:
        raise SystemExit(f"[table] no */summary.json under {eval_dir}")
    summaries = [json.loads(s=path.read_text()) for path in summary_paths]

    class_names = [
        key.removeprefix("recall/")
        for key in summaries[0]["test"]
        if key.startswith("recall/")
    ]
    metric_columns = [
        ("test", "balanced_accuracy", "test balanced accuracy"),
        ("test", "accuracy", "test accuracy"),
        ("val", "balanced_accuracy", "val balanced accuracy"),
    ]
    csv_header = ["run", "seeds", "train_images", "epochs"]
    for split, key, _ in metric_columns:
        csv_header += [f"{split}_{key}_mean", f"{split}_{key}_std"]
    csv_header += [f"test_recall_{name}_mean" for name in class_names]
    md_header = ["run", "seeds", "train images", "epochs"]
    md_header += [title for _, _, title in metric_columns]
    md_header += [f"test recall {name}" for name in class_names]

    csv_rows = []
    md_rows = []
    for path, summary in zip(
        summary_paths,
        summaries,
        strict=True,
    ):
        run = path.parent.name
        csv_row = [
            run,
            summary["num_seeds"],
            summary["train_images"],
            summary["epochs"],
        ]
        md_row = [
            run,
            str(summary["num_seeds"]),
            str(summary["train_images"]),
            str(summary["epochs"]),
        ]
        for split, key, _ in metric_columns:
            stat = summary[split][key]
            csv_row += [
                f"{stat['mean']:.4f}",
                "" if stat["std"] is None else f"{stat['std']:.4f}",
            ]
            md_row.append(
                f"{stat['mean']:.2f}"
                + ("" if stat["std"] is None else f" ± {stat['std']:.2f}")
            )
        for name in class_names:
            mean = summary["test"][f"recall/{name}"]["mean"]
            csv_row.append(f"{mean:.4f}")
            md_row.append(f"{mean:.1f}")
        csv_rows.append(csv_row)
        md_rows.append(md_row)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(suffix=".csv").open(mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        writer.writerows(csv_rows)
    lines = [
        f"Source: {eval_dir}/*/summary.json. Percent; mean ± sample std over seeds.",
        "",
        "| " + " | ".join(md_header) + " |",
        "|" + "|".join("---" for _ in md_header) + "|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in md_rows]
    out.with_suffix(suffix=".md").write_text(data="\n".join(lines) + "\n")
    print("\n".join(lines))
    print(
        f"[table] wrote {out.with_suffix(suffix='.md')} and {out.with_suffix(suffix='.csv')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
