import torch
import pytest

from luminous.diffusion import GaussianDiffusion
from luminous.image_model import ImageUNet, sinusoidal_time_embedding


def tiny_unet():
    return ImageUNet(image_channels=3, base_channels=8, time_dim=32)


def test_time_embedding_shape():
    result = sinusoidal_time_embedding(torch.tensor([0, 1, 5]), 31)
    assert result.shape == (3, 31)


def test_unet_predicts_noise_with_same_shape():
    model = tiny_unet()
    images = torch.randn(2, 3, 16, 16)
    timesteps = torch.tensor([2, 7])
    assert model(images, timesteps).shape == images.shape


def test_unet_rejects_incompatible_image_size():
    model = tiny_unet()
    with pytest.raises(ValueError):
        model(torch.randn(1, 3, 15, 16), torch.tensor([1]))


def test_diffusion_add_noise_preserves_shape():
    diffusion = GaussianDiffusion(timesteps=10)
    images = torch.randn(2, 3, 16, 16)
    noisy, noise = diffusion.add_noise(images, torch.tensor([0, 9]))
    assert noisy.shape == images.shape
    assert noise.shape == images.shape


def test_diffusion_training_loss_is_finite():
    model = tiny_unet()
    diffusion = GaussianDiffusion(timesteps=10)
    loss = diffusion.training_loss(model, torch.randn(2, 3, 16, 16))
    assert torch.isfinite(loss)


def test_diffusion_sampler_shape_and_mode_restore():
    model = tiny_unet()
    diffusion = GaussianDiffusion(timesteps=4)
    model.train()
    generated = diffusion.sample(model, (1, 3, 16, 16))
    assert generated.shape == (1, 3, 16, 16)
    assert model.training



@pytest.mark.parametrize("timesteps", [
    torch.tensor([0]),
    torch.tensor([-1, 2]),
    torch.tensor([0, 10]),
    torch.tensor([0.0, 1.0]),
])
def test_diffusion_rejects_invalid_timesteps(timesteps):
    diffusion = GaussianDiffusion(timesteps=10)
    with pytest.raises(ValueError):
        diffusion.add_noise(torch.randn(2, 3, 16, 16), timesteps)


def test_diffusion_rejects_non_image_and_integer_inputs():
    diffusion = GaussianDiffusion(timesteps=10)
    with pytest.raises(ValueError):
        diffusion.add_noise(torch.randn(2, 16), torch.tensor([0, 1]))
    with pytest.raises(ValueError):
        diffusion.add_noise(torch.ones(2, 3, 16, 16, dtype=torch.int64), torch.tensor([0, 1]))


def test_diffusion_rejects_noise_with_wrong_shape_or_dtype():
    diffusion = GaussianDiffusion(timesteps=10)
    images = torch.randn(2, 3, 16, 16)
    with pytest.raises(ValueError):
        diffusion.add_noise(images, torch.tensor([0, 1]), torch.randn(2, 3, 8, 8))
    with pytest.raises(ValueError):
        diffusion.add_noise(images, torch.tensor([0, 1]), torch.ones_like(images, dtype=torch.float64))


def test_diffusion_sampler_rejects_invalid_shape_and_device():
    model = tiny_unet()
    diffusion = GaussianDiffusion(timesteps=4)
    with pytest.raises(ValueError):
        diffusion.sample(model, (1, 3, 15, 16))
    with pytest.raises(ValueError):
        diffusion.sample(model, (1, 3, 16, 16), device="meta")
