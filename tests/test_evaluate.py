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
