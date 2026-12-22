"""Denoising diffusion probabilistic model (DDPM) utilities."""

from __future__ import annotations

import math

import torch
from torch import nn

from luminous.image_model import ImageUNet


class GaussianDiffusion:
    """Simple DDPM noise schedule, training loss, and ancestral sampler."""

    def __init__(self, timesteps: int = 1000, beta_start: float = 1e-4,
                 beta_end: float = 0.02, device: torch.device | str = "cpu") -> None:
        if type(timesteps) is not int or timesteps < 2:
            raise ValueError("timesteps must be an integer of at least 2")
        if (
            not math.isfinite(beta_start)
            or not math.isfinite(beta_end)
            or not 0 < beta_start < beta_end < 1
        ):
            raise ValueError("betas must be finite and satisfy 0 < beta_start < beta_end < 1")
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
        """Apply the forward diffusion process to a batch of floating-point images."""
        if clean_images.ndim != 4 or clean_images.shape[0] < 1:
            raise ValueError("clean_images must have shape [batch, channels, height, width]")
        if not clean_images.is_floating_point():
            raise ValueError("clean_images must use a floating-point dtype")
        if (
            timesteps.ndim != 1
            or timesteps.shape[0] != clean_images.shape[0]
            or timesteps.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("timesteps must be a one-dimensional integer tensor with one value per image")
        timesteps = timesteps.to(device=clean_images.device, dtype=torch.long)
        if timesteps.numel() and (
            timesteps.min().item() < 0 or timesteps.max().item() >= self.timesteps
        ):
            raise ValueError("timesteps contain values outside the diffusion schedule")
        if noise is None:
            noise = torch.randn_like(clean_images)
        elif noise.shape != clean_images.shape or noise.device != clean_images.device:
            raise ValueError("noise must have the same shape and device as clean_images")
        elif noise.dtype != clean_images.dtype:
            raise ValueError("noise must have the same dtype as clean_images")

        alpha_bars = self.alpha_bars.to(device=clean_images.device, dtype=clean_images.dtype)
        alpha_bar = alpha_bars[timesteps].view(-1, 1, 1, 1)
        noisy = alpha_bar.sqrt() * clean_images + (1.0 - alpha_bar).sqrt() * noise
        return noisy, noise

    def training_loss(self, model: nn.Module, clean_images: torch.Tensor) -> torch.Tensor:
        """Train the network to predict the noise added to each image."""
        if clean_images.ndim != 4 or clean_images.shape[0] < 1:
            raise ValueError("clean_images must have shape [batch, channels, height, width]")
        timesteps = torch.randint(
            0, self.timesteps, (clean_images.shape[0],), device=clean_images.device
        )
        noisy, noise = self.add_noise(clean_images, timesteps)
        predicted_noise = model(noisy, timesteps)
        if predicted_noise.shape != noise.shape:
            raise ValueError("model output must have the same shape as the input noise")
        return nn.functional.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def sample(self, model: ImageUNet, shape: tuple[int, int, int, int],
               device: torch.device | str | None = None) -> torch.Tensor:
        """Generate images; the model must already reside on the requested device."""
        if (
            not isinstance(shape, tuple)
            or len(shape) != 4
            or any(type(size) is not int or size < 1 for size in shape)
        ):
            raise ValueError("shape must contain four positive integers: [batch, channels, height, width]")
        if shape[-2] % 4 or shape[-1] % 4:
            raise ValueError("image height and width must be divisible by 4")
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            raise ValueError("model must contain parameters") from None
        target_device = torch.device(device) if device is not None else model_device
        if target_device != model_device:
            raise ValueError("move the model to the requested device before sampling")

        was_training = model.training
        model.eval()
        try:
            betas = self.betas.to(target_device)
            alphas = self.alphas.to(target_device)
            alpha_bars = self.alpha_bars.to(target_device)
            posterior_variance = self.posterior_variance.to(target_device)
            images = torch.randn(shape, device=target_device)
            for index in reversed(range(self.timesteps)):
                t = torch.full((shape[0],), index, device=target_device, dtype=torch.long)
                beta = betas[index]
                alpha = alphas[index]
                alpha_bar = alpha_bars[index]
                predicted_noise = model(images, t)
                if predicted_noise.shape != images.shape:
                    raise ValueError("model output must have the same shape as the sample")
                images = (images - beta / torch.sqrt(1.0 - alpha_bar) * predicted_noise) / torch.sqrt(alpha)
                if index > 0:
                    images = images + torch.sqrt(posterior_variance[index]) * torch.randn_like(images)
            return images.clamp(-1.0, 1.0)
        finally:
            model.train(was_training)
