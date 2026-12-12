"""A plain Vision Transformer, used as the self-trained encoder (and as the building block of the decoder)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads: int = heads
        self.qkv: nn.Linear = nn.Linear(in_features=width, out_features=width * 3)
        self.proj: nn.Linear = nn.Linear(in_features=width, out_features=width)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, count, width = tokens.shape
        qkv: torch.Tensor = self.qkv(tokens).reshape(batch, count, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(dims=(2, 0, 3, 1, 4))
        attended: torch.Tensor = F.scaled_dot_product_attention(query=query, key=key, value=value)
        return self.proj(attended.transpose(1, 2).reshape(batch, count, width))


class Block(nn.Module):
    """Pre-norm Transformer block with stochastic depth."""

    def __init__(self, width: int, heads: int, mlp_ratio: float, drop_path: float) -> None:
        super().__init__()
        self.norm1: nn.LayerNorm = nn.LayerNorm(normalized_shape=width, eps=1e-6)
        self.attention: Attention = Attention(width=width, heads=heads)
        self.norm2: nn.LayerNorm = nn.LayerNorm(normalized_shape=width, eps=1e-6)
        self.mlp: nn.Sequential = nn.Sequential(
            nn.Linear(in_features=width, out_features=int(width * mlp_ratio)),
            nn.GELU(),
            nn.Linear(in_features=int(width * mlp_ratio), out_features=width),
        )
        self.drop_path: float = drop_path

    def _residual(self, branch: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_path == 0.0:
            return branch
        keep: torch.Tensor = torch.rand(branch.shape[0], 1, 1, device=branch.device) >= self.drop_path
        return branch * keep / (1.0 - self.drop_path)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens + self._residual(self.attention(self.norm1(tokens)))
        return tokens + self._residual(self.mlp(self.norm2(tokens)))


class VisionEncoder(nn.Module):
    """ViT encoder: 64 x 64 image -> one [CLS] token and an 8 x 8 grid of patch tokens."""

    def __init__(
        self,
        image_size: int = 64,
        patch_size: int = 8,
        width: int = 192,
        depth: int = 12,
        heads: int = 3,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_size: int = patch_size
        self.grid_size: int = image_size // patch_size
        self.width: int = width
        self.patch_embedding: nn.Conv2d = nn.Conv2d(
            in_channels=3,
            out_channels=width,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.cls_token: nn.Parameter = nn.Parameter(torch.zeros(1, 1, width))
        self.position_embedding: nn.Parameter = nn.Parameter(torch.zeros(1, 1 + self.grid_size**2, width))
        rates: list[float] = [drop_path * index / max(depth - 1, 1) for index in range(depth)]
        self.blocks: nn.ModuleList = nn.ModuleList(
            modules=[Block(width=width, heads=heads, mlp_ratio=mlp_ratio, drop_path=rate) for rate in rates],
        )
        self.norm: nn.LayerNorm = nn.LayerNorm(normalized_shape=width, eps=1e-6)
        nn.init.trunc_normal_(tensor=self.cls_token, std=0.02)
        nn.init.trunc_normal_(tensor=self.position_embedding, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(tensor=module.weight, std=0.02)
            nn.init.zeros_(tensor=module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(tensor=module.weight)
            nn.init.zeros_(tensor=module.bias)

    def _positions(self, grid: int) -> torch.Tensor:
        """Position embeddings for a `grid` x `grid` patch layout (smaller crops interpolate the learned grid)."""
        if grid == self.grid_size:
            return self.position_embedding
        patches: torch.Tensor = self.position_embedding[:, 1:].reshape(1, self.grid_size, self.grid_size, self.width)
        patches = F.interpolate(
            input=patches.permute(dims=(0, 3, 1, 2)),
            size=(grid, grid),
            mode="bilinear",
            align_corners=False,
        )
        patches = patches.permute(dims=(0, 2, 3, 1)).reshape(1, grid * grid, self.width)
        return torch.cat(tensors=[self.position_embedding[:, :1], patches], dim=1)

    def hidden_states(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Output of every block, each (B, 1 + N, width), for images in [-1, 1]."""
        patches: torch.Tensor = self.patch_embedding(images).flatten(start_dim=2).transpose(1, 2)
        grid: int = images.shape[-1] // self.patch_size
        cls: torch.Tensor = self.cls_token.expand(patches.shape[0], -1, -1)
        tokens: torch.Tensor = torch.cat(tensors=[cls, patches], dim=1) + self._positions(grid=grid)
        states: list[torch.Tensor] = []
        for block in self.blocks:
            tokens = block(tokens)
            states.append(tokens)
        return states

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """The normalised [CLS] token (B, width), the input of the DINO head."""
        return self.norm(self.hidden_states(images=images)[-1])[:, 0]

    @torch.no_grad()
    def latent(self, images: torch.Tensor, last_k: int) -> torch.Tensor:
        """RAE latent: patch tokens of the last `last_k` blocks summed, then a parameter-free layer norm.

        Returns (B, width, grid, grid); every token has zero mean and unit variance over its channels.
        """
        states: list[torch.Tensor] = self.hidden_states(images=images)
        summed: torch.Tensor = torch.stack(tensors=states[-last_k:], dim=0).sum(dim=0)[:, 1:]
        normed: torch.Tensor = F.layer_norm(input=summed, normalized_shape=(self.width,))
        grid: int = images.shape[-1] // self.patch_size
        return normed.transpose(1, 2).reshape(images.shape[0], self.width, grid, grid)
