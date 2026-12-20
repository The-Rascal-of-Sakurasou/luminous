"""Denoising diffusion probabilistic model (DDPM) utilities."""

from __future__ import annotations

import torch
from torch import nn

from luminous.image_model import ImageUNet


class GaussianDiffusion:
    """Simple DDPM noise schedule, training loss, and ancestral sampler."""

    def __init__(self, timesteps: int = 1000, beta_start: float = 1e-4,
                 beta_end: float = 0.02, device: torch.device | str = "cpu") -> None:
        if timesteps < 2:
            raise ValueError("timesteps must be at least 2")
        if not 0 < beta_start < beta_end < 1:
            raise ValueError("betas must satisfy 0 < beta_start < beta_end < 1")
        self.timesteps = timesteps
        self.device = torch.device(device)
        betas = torch.linspace(beta_start, beta_end, timesteps, device=self.device)
        alphas = 1.0 - betas
        self.betas = betas
        self.alphas = alphas
        self.alpha_bars = torch.cumprod(alphas, dim=0)
        self.alpha_bars_previous = torch.cat(
            (torch.ones(1, device=self.device), self.alpha_bars[:-1])
        )
        self.posterior_variance = (
            betas * (1.0 - self.alpha_bars_previous) / (1.0 - self.alpha_bars)
        )

    def add_noise(self, clean_images: torch.Tensor, timesteps: torch.Tensor,
                  noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the forward diffusion process to clean images."""
        if noise is None:
            noise = torch.randn_like(clean_images)
        alpha_bar = self.alpha_bars[timesteps].view(-1, 1, 1, 1)
        noisy = alpha_bar.sqrt() * clean_images + (1.0 - alpha_bar).sqrt() * noise
        return noisy, noise

    def training_loss(self, model: nn.Module, clean_images: torch.Tensor) -> torch.Tensor:
        """Train the network to predict the noise added to each image."""
        batch = clean_images.shape[0]
        timesteps = torch.randint(0, self.timesteps, (batch,), device=clean_images.device)
        noisy, noise = self.add_noise(clean_images, timesteps)
        predicted_noise = model(noisy, timesteps)
        return nn.functional.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def sample(self, model: ImageUNet, shape: tuple[int, int, int, int],
               device: torch.device | str | None = None) -> torch.Tensor:
        """Generate images by iteratively removing predicted noise."""
        target_device = torch.device(device) if device is not None else self.device
        was_training = model.training
        model.eval()
        try:
            images = torch.randn(shape, device=target_device)
            for index in reversed(range(self.timesteps)):
                t = torch.full((shape[0],), index, device=target_device, dtype=torch.long)
                beta = self.betas[index]
                alpha = self.alphas[index]
                alpha_bar = self.alpha_bars[index]
                predicted_noise = model(images, t)
                images = (images - beta / torch.sqrt(1.0 - alpha_bar) * predicted_noise) / torch.sqrt(alpha)
                if index > 0:
                    images = images + torch.sqrt(self.posterior_variance[index]) * torch.randn_like(images)
            return images.clamp(-1.0, 1.0)
        finally:
            model.train(was_training)
