import pytest
import torch

from luminous.model import LuminousLanguageModel, ModelConfig


def tiny_model():
    config = ModelConfig(
        vocab_size=32,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
    )
    return LuminousLanguageModel(config)


def test_forward_returns_logits_and_loss():
    model = tiny_model()
    tokens = torch.randint(0, 32, (2, 8))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 8, 32)
    assert loss is not None
    assert torch.isfinite(loss)


def test_forward_without_targets_has_no_loss():
    logits, loss = tiny_model()(torch.randint(0, 32, (1, 5)))
    assert logits.shape == (1, 5, 32)
    assert loss is None


def test_generation_adds_requested_number_of_tokens():
    model = tiny_model()
    prompt = torch.tensor([[1, 2, 3]])
    generated = model.generate(prompt, max_new_tokens=4, top_k=5)
    assert generated.shape == (1, 7)
    assert torch.equal(generated[:, :3], prompt)


def test_rejects_sequence_longer_than_context():
    model = tiny_model()
    with pytest.raises(ValueError):
        model(torch.randint(0, 32, (1, 17)))


def test_config_requires_divisible_embedding_size():
    with pytest.raises(ValueError):
        ModelConfig(n_embd=15, n_head=2)
