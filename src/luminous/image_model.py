"""A compact unconditional DDPM U-Net for image-generation research.

This is a learning baseline, not a production-quality text-to-image system.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def sinusoidal_time_embedding(timesteps: torch.Tensor, dimension: int) -> torch.Tensor:
    """Create sinusoidal embeddings for integer diffusion timesteps."""
    half = dimension // 2
    scale = math.log(10000) / max(half - 1, 1)
    frequencies = torch.exp(
        torch.arange(half, device=timesteps.device, dtype=torch.float32) * -scale
    )
    angles = timesteps.float()[:, None] * frequencies[None, :]
    embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
    if dimension % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class TimeResidualBlock(nn.Module):
    """Convolutional residual block conditioned on a diffusion timestep."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_projection = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_projection(F.silu(time_embedding))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class ImageUNet(nn.Module):
    """Small U-Net that predicts noise in an RGB image."""

    def __init__(self, image_channels: int = 3, base_channels: int = 32,
                 time_dim: int = 128) -> None:
        super().__init__()
        if image_channels < 1 or base_channels < 8 or base_channels % 8:
            raise ValueError("image_channels must be positive and base_channels divisible by 8")
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )
        self.input = nn.Conv2d(image_channels, base_channels, 3, padding=1)
        self.down1 = TimeResidualBlock(base_channels, base_channels, time_dim)
        self.downsample1 = nn.Conv2d(base_channels, base_channels, 4, stride=2, padding=1)
        self.down2 = TimeResidualBlock(base_channels, base_channels * 2, time_dim)
        self.downsample2 = nn.Conv2d(base_channels * 2, base_channels * 2, 4, stride=2, padding=1)
        self.middle = TimeResidualBlock(base_channels * 2, base_channels * 2, time_dim)
        self.up2 = TimeResidualBlock(base_channels * 4, base_channels * 2, time_dim)
        self.up1 = TimeResidualBlock(base_channels * 3, base_channels, time_dim)
        self.output_norm = nn.GroupNorm(8, base_channels)
        self.output = nn.Conv2d(base_channels, image_channels, 3, padding=1)

    def forward(self, images: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError("images must have shape [batch, channels, height, width]")
        if images.shape[-2] % 4 or images.shape[-1] % 4:
            raise ValueError("image height and width must be divisible by 4")
        if timesteps.ndim != 1 or timesteps.shape[0] != images.shape[0]:
            raise ValueError("timesteps must have one value per image")
        time = self.time_mlp(sinusoidal_time_embedding(timesteps, self.time_dim))
        x0 = self.input(images)
        x1 = self.down1(x0, time)
        x2 = self.down2(self.downsample1(x1), time)
        middle = self.middle(self.downsample2(x2), time)
        up2 = F.interpolate(middle, scale_factor=2, mode="nearest")
        up2 = self.up2(torch.cat((up2, x2), dim=1), time)
        up1 = F.interpolate(up2, scale_factor=2, mode="nearest")
        up1 = self.up1(torch.cat((up1, x1), dim=1), time)
        return self.output(F.silu(self.output_norm(up1)))
