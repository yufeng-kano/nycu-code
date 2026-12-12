"""Execute a short copy of a working notebook end to end: 1 epoch, 64 exported images.

Usage: python scripts/tools/smoke_notebook.py NOTEBOOK OUT.ipynb
The copy writes everything under student_outputs/smoke/ so a real run is never touched. Each patch must match
exactly one code cell.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

LAB: Path = Path(__file__).resolve().parents[2]

PATCHES: tuple[tuple[str, str], ...] = (
    ('work_dir = project_root / "student_outputs" /', 'work_dir = project_root / "student_outputs" / "smoke" /'),
    ("num_epochs = ", "num_epochs = 1"),
    ("num_submission_images = ", "num_submission_images = 64"),
)


def main() -> int:
    source: Path = Path(sys.argv[1]).resolve()
    out: Path = Path(sys.argv[2]).resolve()
    notebook = nbformat.read(source, as_version=4)
    for old, new in PATCHES:
        hits = [cell for cell in notebook.cells if cell.cell_type == "code" and old in cell.source]
        assert len(hits) == 1, (old, len(hits))
        if old.startswith("num_"):
            # A final notebook carries another value: replace the whole assignment line.
            name: str = old.split(" = ")[0]
            hits[0].source = re.sub(rf"(?m)^{name} = .*$", new, hits[0].source)
        else:
            hits[0].source = hits[0].source.replace(old, new)

    client: NotebookClient = NotebookClient(
        nb=notebook,
        timeout=-1,
        kernel_name="python3",
        resources={"metadata": {"path": str(LAB)}},
    )
    start: float = time.time()
    failed: bool = False
    try:
        client.execute()
    except Exception as error:  # keep the partial outputs so the failing cell can be read
        failed = True
        print(f"execution stopped: {str(error)[-1500:]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, out)

    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    executed: int = sum(cell.get("execution_count") is not None for cell in code_cells)
    print(f"{source.name}: {executed}/{len(code_cells)} code cells in {(time.time() - start) / 60:.1f} min -> {out}")
    for cell in code_cells:
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                lines: list[str] = [line for line in output["text"].splitlines() if line.strip()]
                wanted: list[str] = [
                    line
                    for line in lines
                    if any(key in line for key in ("Epoch ", "passed", "Trainable", "Validated", "seconds", "Device", "GPU"))
                ]
                for line in wanted[:6]:
                    print("   ", line[:160])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
