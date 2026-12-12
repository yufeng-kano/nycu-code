"""Label-free visual checks of a trained encoder.

Usage: python scripts/tools/inspect_encoder.py RUN [--last-k K]
Writes result/RUN-pca.png (images over the first three principal components of their patch latents) and
result/RUN-knn.png (query images in the first column, their nearest neighbours by [CLS] cosine similarity after).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.data import LAB, load_dataset_tensor, to_unit_range  # noqa: E402
from lib.dino import load_encoder  # noqa: E402


@torch.no_grad()
def main() -> None:
    run_name: str = sys.argv[1]
    last_k: int = int(sys.argv[sys.argv.index("--last-k") + 1]) if "--last-k" in sys.argv else 4
    device: torch.device = torch.device("cuda")
    encoder = load_encoder(run_name=run_name, device=device)
    data: torch.Tensor = load_dataset_tensor().to(device)

    latents: list[torch.Tensor] = []
    cls_tokens: list[torch.Tensor] = []
    for start in range(0, data.shape[0], 512):
        images: torch.Tensor = to_unit_range(images=data[start : start + 512])
        latents.append(encoder.latent(images=images, last_k=last_k))
        cls_tokens.append(F.normalize(input=encoder(images), dim=-1))
    latent: torch.Tensor = torch.cat(tensors=latents, dim=0)  # (N, C, G, G)
    cls: torch.Tensor = torch.cat(tensors=cls_tokens, dim=0)
    count, channels, grid, _ = latent.shape

    # Principal components of all patch tokens; show the first three as RGB.
    tokens: torch.Tensor = latent.permute(dims=(0, 2, 3, 1)).reshape(-1, channels)
    centered: torch.Tensor = tokens - tokens.mean(dim=0, keepdim=True)
    _, singular, components = torch.pca_lowrank(A=centered, q=8, center=False)
    explained: torch.Tensor = singular**2 / (centered**2).sum()
    print(f"latent std {tokens.std().item():.3f} | variance explained by the first 8 components: "
          f"{[round(value, 3) for value in explained.tolist()]}")
    shown: torch.Tensor = torch.linspace(start=0, end=count - 1, steps=32).long().to(device)
    projected: torch.Tensor = (centered.reshape(count, grid * grid, channels)[shown] @ components[:, :3])
    low: torch.Tensor = projected.amin(dim=(0, 1), keepdim=True)
    high: torch.Tensor = projected.amax(dim=(0, 1), keepdim=True)
    maps: torch.Tensor = ((projected - low) / (high - low)).reshape(-1, grid, grid, 3).permute(dims=(0, 3, 1, 2))
    maps = F.interpolate(input=maps, size=data.shape[-1], mode="nearest")
    originals: torch.Tensor = data[shown].float() / 255.0
    rows: list[torch.Tensor] = []
    for start in range(0, 32, 8):
        rows += [originals[start : start + 8], maps[start : start + 8]]
    save_image(torch.cat(tensors=rows, dim=0), LAB / "result" / f"{run_name}-pca.png", nrow=8, padding=2)

    # Nearest neighbours by [CLS] cosine similarity.
    queries: torch.Tensor = torch.linspace(start=0, end=count - 1, steps=10).long().to(device)
    similarity: torch.Tensor = cls[queries] @ cls.T
    neighbours: torch.Tensor = similarity.topk(k=10, dim=1).indices  # the first hit is the query itself
    save_image(
        data[neighbours.reshape(-1)].float() / 255.0,
        LAB / "result" / f"{run_name}-knn.png",
        nrow=10,
        padding=2,
    )
    mean_top: float = similarity.topk(k=10, dim=1).values[:, 1:].mean().item()
    print(f"mean cosine similarity of the 9 nearest neighbours: {mean_top:.3f} | all pairs: {(cls @ cls.T).mean().item():.3f}")
    print(f"wrote result/{run_name}-pca.png and result/{run_name}-knn.png")


if __name__ == "__main__":
    main()
