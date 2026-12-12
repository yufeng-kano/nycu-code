"""Batched GPU augmentations with independent random parameters per image.

Every function takes and returns float images (B, 3, H, W) in [0, 1].
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def random_resized_crop(
    images: torch.Tensor,
    out_size: int,
    scale: tuple[float, float],
    flip_p: float = 0.5,
) -> torch.Tensor:
    """Crop a random box (area fraction in `scale`, aspect ratio in [3/4, 4/3]), resize it and flip it at random."""
    batch: int = images.shape[0]
    device: torch.device = images.device
    area: torch.Tensor = torch.empty(batch, device=device).uniform_(scale[0], scale[1])
    log_ratio: torch.Tensor = torch.empty(batch, device=device).uniform_(math.log(3 / 4), math.log(4 / 3))
    aspect: torch.Tensor = log_ratio.exp()
    # Half-extent of the box in normalised coordinates, where the full image spans [-1, 1].
    half_w: torch.Tensor = (area * aspect).sqrt().clamp(max=1.0)
    half_h: torch.Tensor = (area / aspect).sqrt().clamp(max=1.0)
    center_x: torch.Tensor = (torch.rand(batch, device=device) * 2 - 1) * (1 - half_w)
    center_y: torch.Tensor = (torch.rand(batch, device=device) * 2 - 1) * (1 - half_h)
    sign: torch.Tensor = torch.where(torch.rand(batch, device=device) < flip_p, -1.0, 1.0)

    theta: torch.Tensor = torch.zeros(batch, 2, 3, device=device)
    theta[:, 0, 0] = half_w * sign
    theta[:, 0, 2] = center_x
    theta[:, 1, 1] = half_h
    theta[:, 1, 2] = center_y
    grid: torch.Tensor = F.affine_grid(
        theta=theta,
        size=(batch, images.shape[1], out_size, out_size),
        align_corners=False,
    )
    return F.grid_sample(
        input=images,
        grid=grid,
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )


def _grayscale(images: torch.Tensor) -> torch.Tensor:
    weights: torch.Tensor = images.new_tensor([0.299, 0.587, 0.114]).reshape(1, 3, 1, 1)
    return (images * weights).sum(dim=1, keepdim=True)


def color_jitter(
    images: torch.Tensor,
    brightness: float = 0.4,
    contrast: float = 0.4,
    saturation: float = 0.2,
    hue: float = 0.1,
    p: float = 0.8,
) -> torch.Tensor:
    """Brightness, contrast, saturation and hue jitter, applied to each image with probability p."""
    batch: int = images.shape[0]
    device: torch.device = images.device

    def factor(strength: float) -> torch.Tensor:
        return torch.empty(batch, 1, 1, 1, device=device).uniform_(1 - strength, 1 + strength)

    out: torch.Tensor = images * factor(brightness)
    mean: torch.Tensor = _grayscale(out).mean(dim=(1, 2, 3), keepdim=True)
    out = (out - mean) * factor(contrast) + mean
    gray: torch.Tensor = _grayscale(out)
    out = (out - gray) * factor(saturation) + gray

    # Hue: rotate the two chroma axes of YIQ by a random angle.
    angle: torch.Tensor = torch.empty(batch, device=device).uniform_(-hue, hue) * 2 * math.pi
    rgb_to_yiq: torch.Tensor = images.new_tensor(
        [[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]]
    )
    yiq_to_rgb: torch.Tensor = torch.linalg.inv(rgb_to_yiq)
    rotation: torch.Tensor = torch.zeros(batch, 3, 3, device=device)
    rotation[:, 0, 0] = 1.0
    rotation[:, 1, 1] = angle.cos()
    rotation[:, 1, 2] = -angle.sin()
    rotation[:, 2, 1] = angle.sin()
    rotation[:, 2, 2] = angle.cos()
    matrix: torch.Tensor = yiq_to_rgb @ rotation @ rgb_to_yiq
    out = torch.einsum("bij,bjhw->bihw", matrix, out).clamp(min=0.0, max=1.0)

    keep: torch.Tensor = (torch.rand(batch, 1, 1, 1, device=device) < p).to(images.dtype)
    return keep * out + (1 - keep) * images


def random_grayscale(images: torch.Tensor, p: float = 0.2) -> torch.Tensor:
    keep: torch.Tensor = (torch.rand(images.shape[0], 1, 1, 1, device=images.device) < p).to(images.dtype)
    return keep * _grayscale(images).expand_as(images) + (1 - keep) * images


def gaussian_blur(
    images: torch.Tensor,
    p: float,
    sigma: tuple[float, float] = (0.1, 0.6),
    kernel_size: int = 5,
) -> torch.Tensor:
    """Gaussian blur with a per-image sigma. The range is DINO's (0.1, 2.0) at 224 pixels scaled to 64 pixels."""
    batch, channels, height, width = images.shape
    device: torch.device = images.device
    sigmas: torch.Tensor = torch.empty(batch, device=device).uniform_(sigma[0], sigma[1])
    offsets: torch.Tensor = torch.arange(kernel_size, device=device).float() - (kernel_size - 1) / 2
    kernel_1d: torch.Tensor = torch.exp(-offsets[None, :] ** 2 / (2 * sigmas[:, None] ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum(dim=1, keepdim=True)
    kernel_2d: torch.Tensor = kernel_1d[:, :, None] * kernel_1d[:, None, :]
    # One group per (image, channel), so every image is filtered with its own kernel.
    weight: torch.Tensor = kernel_2d.repeat_interleave(repeats=channels, dim=0)[:, None]
    padded: torch.Tensor = F.pad(
        input=images.reshape(1, batch * channels, height, width),
        pad=(kernel_size // 2,) * 4,
        mode="reflect",
    )
    blurred: torch.Tensor = F.conv2d(input=padded, weight=weight, groups=batch * channels).reshape(images.shape)
    keep: torch.Tensor = (torch.rand(batch, 1, 1, 1, device=device) < p).to(images.dtype)
    return keep * blurred + (1 - keep) * images


def solarize(images: torch.Tensor, p: float = 0.2, threshold: float = 0.5) -> torch.Tensor:
    keep: torch.Tensor = (torch.rand(images.shape[0], 1, 1, 1, device=images.device) < p).to(images.dtype)
    return keep * torch.where(images >= threshold, 1.0 - images, images) + (1 - keep) * images
