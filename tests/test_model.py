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
    generated = model.generate(
        prompt, max_new_tokens=4, top_k=5, top_p=0.9,
        repetition_penalty=1.1,
    )
    assert generated.shape == (1, 7)
    assert torch.equal(generated[:, :3], prompt)


@pytest.mark.parametrize("kwargs", [
    {"top_p": 0.0}, {"top_p": 1.1}, {"repetition_penalty": 0.9},
    {"temperature": 0.0}, {"top_k": 0},
])
def test_generation_rejects_invalid_sampling_settings(kwargs):
    with pytest.raises(ValueError):
        tiny_model().generate(torch.tensor([[1, 2]]), 1, **kwargs)


def test_rejects_sequence_longer_than_context():
    model = tiny_model()
    with pytest.raises(ValueError):
        model(torch.randint(0, 32, (1, 17)))


def test_config_requires_divisible_embedding_size():
    with pytest.raises(ValueError):
        ModelConfig(n_embd=15, n_head=2)


def test_generation_rejects_token_ids_outside_vocabulary():
    model = tiny_model()
    with pytest.raises(ValueError):
        model.generate(torch.tensor([[1, 32]]), max_new_tokens=1)


def test_generation_rejects_non_integer_token_tensor():
    model = tiny_model()
    with pytest.raises(ValueError):
        model.generate(torch.tensor([[1.0, 2.0]]), max_new_tokens=1)


def test_forward_rejects_token_ids_outside_vocabulary():
    model = tiny_model()
    with pytest.raises(ValueError):
        model(torch.tensor([[1, 32]]))


def test_forward_rejects_invalid_target_ids():
    model = tiny_model()
    with pytest.raises(ValueError):
        model(torch.tensor([[1, 2]]), torch.tensor([[2, 32]]))


def test_forward_rejects_non_integer_input_ids():
    model = tiny_model()
    with pytest.raises(ValueError):
        model(torch.tensor([[1.0, 2.0]]))


@pytest.mark.parametrize("kwargs", [
    {"temperature": float("nan")},
    {"top_p": float("nan")},
    {"repetition_penalty": float("inf")},
    {"top_k": 1.5},
    {"max_new_tokens": 1.5},
])
def test_generation_rejects_invalid_sampling_parameters(kwargs):
    model = tiny_model()
    parameters = {"max_new_tokens": 1}
    parameters.update(kwargs)
    with pytest.raises(ValueError):
        model.generate(torch.tensor([[1, 2]]), **parameters)


def test_generation_stops_after_requested_token_sequence():
    model = tiny_model()

    def scripted_forward(input_ids, targets=None):
        logits = torch.full(
            (input_ids.size(0), input_ids.size(1), model.config.vocab_size),
            -100.0,
        )
        next_id = 4 if input_ids[0, -1].item() == 3 else 3
        logits[:, -1, next_id] = 100.0
        return logits, None

    model.forward = scripted_forward
    result = model.generate(
        torch.tensor([[1, 2]]),
        max_new_tokens=10,
        stop_sequences=[[3, 4]],
    )
    assert result.tolist() == [[1, 2, 3, 4]]


@pytest.mark.parametrize("stop_sequences", [
    [[]],
    [[32]],
    [[1.5]],
])
def test_generation_rejects_invalid_stop_sequences(stop_sequences):
    with pytest.raises(ValueError):
        tiny_model().generate(
            torch.tensor([[1, 2]]),
            max_new_tokens=2,
            stop_sequences=stop_sequences,
        )


def test_stop_sequences_require_single_sequence_batch():
    with pytest.raises(ValueError):
        tiny_model().generate(
            torch.tensor([[1, 2], [3, 4]]),
            max_new_tokens=2,
            stop_sequences=[[5]],
        )


@pytest.mark.parametrize("kwargs", [
    {"vocab_size": 32.5},
    {"block_size": 4.5},
    {"n_layer": 1.5},
    {"dropout": float("nan")},
    {"dropout": float("inf")},
])
def test_model_config_rejects_invalid_dimensions_and_dropout(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


def test_forward_rejects_empty_batch():
    with pytest.raises(ValueError):
        tiny_model()(torch.empty((0, 2), dtype=torch.long))
