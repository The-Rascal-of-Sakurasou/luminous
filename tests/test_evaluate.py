import math

import pytest
import torch

from luminous.evaluate import evaluate_tokens
from luminous.model import LuminousLanguageModel, ModelConfig


def make_model():
    return LuminousLanguageModel(
        ModelConfig(
            vocab_size=16,
            block_size=4,
            n_layer=1,
            n_head=2,
            n_embd=8,
            dropout=0.0,
        )
    )


def test_evaluation_scores_every_next_token_once():
    model = make_model()
    metrics = evaluate_tokens(model, torch.tensor([1, 2, 3, 4, 5, 6, 7]))
    assert metrics["tokens"] == 6
    assert math.isfinite(metrics["mean_nll"])
    assert math.isclose(metrics["perplexity"], math.exp(metrics["mean_nll"]))
    assert model.training


def test_evaluation_accepts_eval_mode_and_restores_it():
    model = make_model()
    model.eval()
    evaluate_tokens(model, torch.tensor([1, 2, 3, 4, 5]))
    assert not model.training


@pytest.mark.parametrize("tokens", [
    torch.tensor([1]),
    torch.tensor([[1, 2, 3]]),
    torch.tensor([1.0, 2.0, 3.0]),
])
def test_evaluation_rejects_invalid_token_streams(tokens):
    with pytest.raises(ValueError):
        evaluate_tokens(make_model(), tokens)


def test_evaluation_rejects_out_of_vocabulary_ids():
    with pytest.raises(ValueError):
        evaluate_tokens(make_model(), torch.tensor([1, 2, 16]))


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = type("Config", (), {"vocab_size": 32, "block_size": 4})()
        self.sequences = []

    def forward(self, input_ids):
        self.sequences.append(input_ids.detach().cpu().clone())
        logits = torch.zeros(input_ids.size(0), input_ids.size(1), self.config.vocab_size)
        return logits, None


def test_evaluation_uses_full_available_context_for_each_target():
    model = RecordingModel()
    tokens = torch.arange(11, dtype=torch.long)
    metrics = evaluate_tokens(model, tokens)
    assert metrics["tokens"] == 10
    assert len(model.sequences) == 10
    assert model.sequences[0].tolist() == [[0]]
    assert model.sequences[3].tolist() == [[0, 1, 2, 3]]
    assert model.sequences[4].tolist() == [[1, 2, 3, 4]]
    assert model.sequences[-1].tolist() == [[6, 7, 8, 9]]
