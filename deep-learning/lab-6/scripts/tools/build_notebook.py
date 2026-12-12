"""Build the two working notebooks from the TA templates: name cell and the 8 TODO blocks filled.

Usage: python scripts/tools/build_notebook.py [--force] [--final unet=VARIANT] [--final dit=VARIANT] [--out-dir DIR]
Each TODO placeholder line `raise NotImplementedError("TODO n: ...")` is replaced by the code below, indented like
the placeholder. The templates are never modified. Without --force a working notebook that already holds cell
outputs is left alone, so an executed notebook is not wiped by accident.

--final replaces values in the configuration cell by the final recipe of that variant (FINAL below); every changed
line keeps the template's value in a comment. Without it the notebooks carry the template's defaults.
--out-dir writes the notebooks to another folder (for checking a variant without touching the working copies);
the modules in scripts/lib are then left alone.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

LAB: Path = Path(__file__).resolve().parents[2]
NAME_OLD: str = "Hi I'm XXX, XXXXXXXXXX."
NAME_NEW: str = "Hi I'm 黃毓峰, 315834011."

# ---------------------------------------------------------------------------------------------------------------------
# TODO blocks shared by both notebooks
# ---------------------------------------------------------------------------------------------------------------------

TODO_1: str = """
transform: transforms.Compose = transforms.Compose(
    transforms=[
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),  # PIL uint8 (H, W, 3) -> float (3, H, W) in [0, 1]
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),  # [0, 1] -> [-1, 1]
    ],
)
"""

TODO_5: str = """
signal_scale: torch.Tensor = self.extract(
    values=self.sqrt_alpha_bar,
    timesteps=timesteps,
    image=clean,
)
noise_scale: torch.Tensor = self.extract(
    values=self.sqrt_one_minus_alpha_bar,
    timesteps=timesteps,
    image=clean,
)
return signal_scale * clean + noise_scale * noise
"""

TODO_6: str = """
predicted_clean: torch.Tensor = self.predict_clean(
    noisy=noisy,
    timesteps=timesteps,
    predicted_noise=predicted_noise,
).clamp(min=-1.0, max=1.0)
coef_clean: torch.Tensor = self.extract(
    values=self.posterior_coef1,
    timesteps=timesteps,
    image=noisy,
)
coef_noisy: torch.Tensor = self.extract(
    values=self.posterior_coef2,
    timesteps=timesteps,
    image=noisy,
)
variance: torch.Tensor = self.extract(
    values=self.posterior_variance,
    timesteps=timesteps,
    image=noisy,
)
posterior_mean: torch.Tensor = coef_clean * predicted_clean + coef_noisy * noisy
fresh_noise: torch.Tensor = torch.randn(
    size=noisy.shape,
    generator=generator,
    device=noisy.device,
)
# No noise is added at t = 0: that step returns the final image.
keep_noise: torch.Tensor = self.extract(
    values=(timesteps > 0).to(dtype=noisy.dtype),
    timesteps=torch.arange(end=timesteps.shape[0], device=timesteps.device),
    image=noisy,
)
return posterior_mean + keep_noise * variance.sqrt() * fresh_noise
"""

TODO_7: str = """
timesteps: torch.Tensor = torch.randint(
    low=0,
    high=diffusion_steps,
    size=(b_size,),
    device=device,
)
noise: torch.Tensor = torch.randn_like(input=real_images)
noisy_images: torch.Tensor = diffusion.q_sample(
    clean=real_images,
    timesteps=timesteps,
    noise=noise,
)
"""

TODO_8: str = """
predicted_noise: torch.Tensor = model({model_input}=noisy_images, timesteps=timesteps)
loss: torch.Tensor = F.mse_loss(input=predicted_noise.float(), target=noise.float())
"""

# ---------------------------------------------------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------------------------------------------------

UNET_TODO_2: str = """
hidden: torch.Tensor = self.conv1(F.silu(input=self.norm1(x)))
# (B, out_channels) -> (B, out_channels, 1, 1): one bias per channel, shared by every pixel.
time_bias: torch.Tensor = self.time_projection(time_embedding)[:, :, None, None]
hidden = hidden + time_bias
hidden = self.conv2(self.dropout(F.silu(input=self.norm2(hidden))))
return hidden + self.shortcut(x)
"""

UNET_TODO_3: str = """
self.down_blocks.append(
    nn.ModuleList(
        modules=[
            ResidualBlock(
                in_channels=current,
                out_channels=width,
                time_dim=time_dim,
                dropout=dropout,
            ),
            ResidualBlock(
                in_channels=width,
                out_channels=width,
                time_dim=time_dim,
                dropout=dropout,
            ),
        ],
    ),
)
is_last_level: bool = level == len(widths) - 1
self.downsamples.append(
    nn.Identity()
    if is_last_level
    else nn.Conv2d(
        in_channels=width,
        out_channels=width,
        kernel_size=4,
        stride=2,
        padding=1,
    ),
)
current = width
"""

UNET_TODO_4: str = """
self.up_blocks.append(
    nn.ModuleList(
        modules=[
            ResidualBlock(
                in_channels=current + width,  # decoder features + the skip of this level
                out_channels=width,
                time_dim=time_dim,
                dropout=dropout,
            ),
            ResidualBlock(
                in_channels=width,
                out_channels=width,
                time_dim=time_dim,
                dropout=dropout,
            ),
        ],
    ),
)
if level > 0:
    self.upsamples.append(
        nn.Sequential(
            nn.Upsample(scale_factor=2.0, mode="nearest"),
            nn.Conv2d(
                in_channels=width,
                out_channels=widths[level - 1],
                kernel_size=3,
                padding=1,
            ),
        ),
    )
    current = widths[level - 1]
else:
    self.upsamples.append(nn.Identity())
    current = width
"""

# ---------------------------------------------------------------------------------------------------------------------
# DiT
# ---------------------------------------------------------------------------------------------------------------------

DIT_TODO_2: str = """
shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation(condition).chunk(chunks=6, dim=1)

attention_input: torch.Tensor = adaptive_normalize(
    normalized_tokens=self.norm_attention(tokens),
    shift=shift_a,
    scale=scale_a,
)
attended, _ = self.attention(
    query=attention_input,
    key=attention_input,
    value=attention_input,
    need_weights=False,
)
tokens = tokens + gate_a[:, None, :] * attended

mlp_input: torch.Tensor = adaptive_normalize(
    normalized_tokens=self.norm_mlp(tokens),
    shift=shift_m,
    scale=scale_m,
)
tokens = tokens + gate_m[:, None, :] * self.mlp(mlp_input)
return tokens
"""

DIT_TODO_3: str = """
batch: int = images.shape[0]
grid: int = self.grid_size
patch: int = self.patch_size
channels: int = self.in_channels
# (B, C, H, W) -> (B, C, grid row, pixel row, grid column, pixel column)
patches: torch.Tensor = images.reshape(batch, channels, grid, patch, grid, patch)
# -> (B, grid row, grid column, pixel row, pixel column, C): channels change fastest
patches = patches.permute(dims=(0, 2, 4, 3, 5, 1))
return patches.reshape(batch, grid * grid, patch * patch * channels)
"""

DIT_TODO_4: str = """
batch: int = patch_values.shape[0]
grid: int = self.grid_size
patch: int = self.patch_size
channels: int = self.in_channels
# (B, G*G, P*P*C) -> (B, grid row, grid column, pixel row, pixel column, C)
patches: torch.Tensor = patch_values.reshape(batch, grid, grid, patch, patch, channels)
# -> (B, C, grid row, pixel row, grid column, pixel column), the layout patchify started from
patches = patches.permute(dims=(0, 5, 1, 3, 2, 4))
return patches.reshape(batch, channels, grid * patch, grid * patch)
"""

NOTEBOOKS: dict[str, tuple[str, dict[int, str]]] = {
    "Lab6_UNet_315834011.ipynb": (
        "Lab6_Unet_studentID.ipynb",
        {
            1: TODO_1,
            2: UNET_TODO_2,
            3: UNET_TODO_3,
            4: UNET_TODO_4,
            5: TODO_5,
            6: TODO_6,
            7: TODO_7,
            8: TODO_8.format(model_input="x"),
        },
    ),
    "Lab6_DiT_315834011.ipynb": (
        "Lab6_DiT_studentID.ipynb",
        {
            1: TODO_1,
            2: DIT_TODO_2,
            3: DIT_TODO_3,
            4: DIT_TODO_4,
            5: TODO_5,
            6: TODO_6,
            7: TODO_7,
            8: TODO_8.format(model_input="images"),
        },
    ),
}


# ---------------------------------------------------------------------------------------------------------------------
# Final recipes: values of the configuration cell, by notebook and variant. Nothing outside that cell changes.
# One epoch is ceil(8189 / 128) = 64 optimizer updates at batch 128.
# ---------------------------------------------------------------------------------------------------------------------

UNET_FINAL: dict[str, str] = {
    "batch_size": "128",
    "lr": "2e-4",
    "num_epochs": "800",  # 51,200 updates, as run 038
    "log_every": "64",  # one line per epoch
    "preview_every": "40",
    "checkpoint_every": "100",
    "sampling_method": '"ddpm"',  # the full 1,000-step chain: 0.6 better than 250 DDIM steps on runs 028 and 038
    "ddim_eta": "1.0",
    "sample_batch_size": "256",
}
DIT_FINAL: dict[str, str] = {
    "batch_size": "128",
    "dit_hidden_size": "384",
    "dit_depth": "12",
    "dit_num_heads": "6",
    "dropout": "0.0",
    "lr": "2e-4",
    "num_epochs": "4800",  # 307,200 updates, as run 048
    "log_every": "64",
    "preview_every": "240",
    "checkpoint_every": "600",
    "sampling_steps": "250",
    "ddim_eta": "1.0",
    "sample_batch_size": "256",
}
FINAL: dict[str, dict[str, dict[str, str]]] = {
    "unet": {
        "w128": {**UNET_FINAL, "base_channels": "128"},
        "w192": {**UNET_FINAL, "base_channels": "192"},
    },
    "dit": {
        "p4": {**DIT_FINAL},
        # Run 064: patch 2 with batch 64 in one pass (16 GB on the RTX 3090 Ti). One epoch is ceil(8189 / 64) = 128
        # updates, so 1,600 epochs are 204,800 updates.
        "p2": {
            **DIT_FINAL,
            "dit_patch_size": "2",
            "batch_size": "64",
            "num_epochs": "1600",
            "log_every": "128",
            "preview_every": "80",
            "checkpoint_every": "200",
            "sample_batch_size": "128",
        },
    },
}
FINAL_TARGETS: dict[str, str] = {"unet": "Lab6_UNet_315834011.ipynb", "dit": "Lab6_DiT_315834011.ipynb"}


def apply_final(notebook: dict, values: dict[str, str]) -> None:
    """Set `name = value` lines of the configuration cell; the template's value stays in a trailing comment."""
    cells: list[dict] = [
        cell
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and any(line.startswith("num_epochs = ") for line in cell["source"])
    ]
    assert len(cells) == 1, len(cells)
    lines: list[str] = "".join(cells[0]["source"]).split("\n")
    for name, value in values.items():
        hits: list[int] = [index for index, line in enumerate(lines) if line.startswith(f"{name} = ")]
        assert len(hits) == 1, (name, len(hits))
        old_value: str = lines[hits[0]].split("#")[0][len(name) + 3 :].strip()
        if old_value != value:
            lines[hits[0]] = f"{name} = {value}  # template: {old_value}"
    source: str = "\n".join(lines)
    compile(source, "configuration cell", "exec")
    cells[0]["source"] = source.splitlines(keepends=True)


def fill_todo(source: str, number: int, code: str) -> str:
    """Replace the placeholder line of one TODO by `code`, indented like the placeholder."""
    marker: str = f'raise NotImplementedError("TODO {number}:'
    lines: list[str] = source.split("\n")
    hits: list[int] = [index for index, line in enumerate(lines) if line.strip().startswith(marker)]
    assert len(hits) == 1, (number, len(hits))
    indent: str = lines[hits[0]][: len(lines[hits[0]]) - len(lines[hits[0]].lstrip())]
    block: list[str] = textwrap.indent(text=code.strip("\n"), prefix=indent).split("\n")
    return "\n".join(lines[: hits[0]] + block + lines[hits[0] + 1 :])


def filled_notebook(target: str, template: str, todos: dict[int, str]) -> dict:
    """The template as a notebook dict with the name cell and every TODO block filled."""
    notebook: dict = json.loads((LAB / template).read_text(encoding="utf-8"))
    remaining: set[int] = set(todos)
    named: int = 0
    for cell in notebook["cells"]:
        source: str = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and NAME_OLD in source:
            source = source.replace(NAME_OLD, NAME_NEW)
            named += 1
        if cell["cell_type"] == "code":
            for number in sorted(remaining):
                if f'raise NotImplementedError("TODO {number}:' in source:
                    source = fill_todo(source=source, number=number, code=todos[number])
                    remaining.discard(number)
            compile(source, f"{target}:{cell.get('id')}", "exec")
        cell["source"] = source.splitlines(keepends=True)
    assert named == 1, named
    assert not remaining, remaining
    return notebook


def build(target: str, notebook: dict, force: bool, folder: Path = LAB) -> None:
    target_path: Path = folder / target
    if target_path.exists() and not force:
        existing: dict = json.loads(target_path.read_text(encoding="utf-8"))
        if any(cell.get("outputs") for cell in existing["cells"]):
            print(f"{target}: holds cell outputs, skipped (use --force to rebuild)")
            return
    target_path.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"{target}: built")


MODULE_HEADER: str = '''"""Generated by scripts/tools/build_notebook.py from the filled TA template ({origin}). Do not edit.

The experiment scripts import the template's classes from here, so scripts and notebooks run the same code.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

'''

# Module file -> (working notebook it comes from, ids of the definition cells).
MODULES: dict[str, tuple[str, tuple[str, ...]]] = {
    "template_unet.py": ("Lab6_UNet_315834011.ipynb", ("lab7-2026-ddpm-11", "lab7-2026-ddpm-12")),
    "template_dit.py": ("Lab6_DiT_315834011.ipynb", ("lab7-2026-dit-11", "lab7-2026-dit-12")),
    "template_diffusion.py": ("Lab6_DiT_315834011.ipynb", ("lab7-2026-dit-14",)),
}


def export_modules(notebooks: dict[str, dict]) -> None:
    """Write the template's model and diffusion classes (TODOs filled) to scripts/lib/ for the experiment scripts."""
    for file_name, (origin, cell_ids) in MODULES.items():
        cells: dict[str, str] = {cell.get("id"): "".join(cell["source"]) for cell in notebooks[origin]["cells"]}
        body: str = "\n\n".join(cells[cell_id].rstrip("\n") for cell_id in cell_ids)
        source: str = MODULE_HEADER.format(origin=origin) + body + "\n"
        compile(source, file_name, "exec")
        (LAB / "scripts" / "lib" / file_name).write_text(source, encoding="utf-8")
        print(f"scripts/lib/{file_name}: exported")


def main() -> None:
    arguments: list[str] = sys.argv[1:]
    force: bool = "--force" in arguments
    folder: Path = LAB
    if "--out-dir" in arguments:
        folder = Path(arguments[arguments.index("--out-dir") + 1]).resolve()
        folder.mkdir(parents=True, exist_ok=True)
    notebooks: dict[str, dict] = {
        target: filled_notebook(target=target, template=template, todos=todos)
        for target, (template, todos) in NOTEBOOKS.items()
    }
    if folder == LAB:
        # The modules always come from the template's defaults; the final recipe only changes configuration values.
        export_modules(notebooks=notebooks)
    for index, argument in enumerate(arguments):
        if argument == "--final":
            kind, _, variant = arguments[index + 1].partition("=")
            apply_final(notebook=notebooks[FINAL_TARGETS[kind]], values=FINAL[kind][variant])
            print(f"{FINAL_TARGETS[kind]}: final recipe '{variant}'")
    for target, notebook in notebooks.items():
        build(target=target, notebook=notebook, force=force, folder=folder)


if __name__ == "__main__":
    main()
