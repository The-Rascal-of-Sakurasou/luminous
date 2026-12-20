import torch
import pytest

from luminous.bpe_tokenizer import ByteBPETokenizer
from luminous.model import LuminousLanguageModel, ModelConfig
from luminous.training import (
    TrainingConfig,
    encode_text_file,
    get_batch,
    load_checkpoint,
    split_tokens,
    train_model,
)


def tiny_model():
    return LuminousLanguageModel(
        ModelConfig(
            vocab_size=256,
            block_size=8,
            n_layer=1,
            n_head=2,
            n_embd=16,
            dropout=0.0,
        )
    )


def test_get_batch_targets_are_shifted_by_one():
    tokens = torch.arange(30)
    x, y = get_batch(tokens, batch_size=4, block_size=5)
    assert x.shape == y.shape == (4, 5)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y[:, -1], x[:, -1] + 1)


def test_split_tokens_preserves_order_and_all_tokens():
    tokens = torch.arange(20)
    train, validation = split_tokens(tokens, 0.8)
    assert train.tolist() == list(range(16))
    assert validation.tolist() == list(range(16, 20))


def test_split_tokens_rejects_too_small_input():
    with pytest.raises(ValueError):
        split_tokens(torch.arange(3), 0.8)


def test_encode_text_file_reads_utf8(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("日本語 luminous", encoding="utf-8")
    tokens = encode_text_file(path)
    assert tokens.tolist() == list("日本語 luminous".encode("utf-8"))


def test_encode_text_file_with_bpe_tokenizer(tmp_path):
    path = tmp_path / "sample-bpe.txt"
    text = "日本語の文章。日本語の文章。"
    path.write_text(text, encoding="utf-8")
    tokenizer = ByteBPETokenizer.train(text, vocab_size=280)
    tokens = encode_text_file(path, tokenizer)
    assert tokenizer.decode(tokens.tolist()) == text
    assert tokens.dtype == torch.long


def test_training_runs_and_saves_loadable_checkpoint(tmp_path):
    torch.manual_seed(1)
    tokens = torch.randint(0, 256, (400,), dtype=torch.long)
    model = tiny_model()
    checkpoint = tmp_path / "model.pt"
    history = train_model(
        model,
        tokens,
        TrainingConfig(
            max_steps=2,
            batch_size=2,
            eval_interval=1,
            eval_batches=1,
            train_split=0.8,
        ),
        checkpoint_path=checkpoint,
    )
    assert len(history) == 2
    assert checkpoint.exists()
    restored, metadata = load_checkpoint(checkpoint)
    assert isinstance(restored, LuminousLanguageModel)
    assert metadata["step"] in (1, 2)


def test_training_can_resume_from_latest_checkpoint(tmp_path):
    tokens = torch.randint(0, 256, (500,), dtype=torch.long)
    checkpoint = tmp_path / "resume.pt"
    train_model(
        tiny_model(), tokens,
        TrainingConfig(max_steps=2, batch_size=2, eval_interval=1, eval_batches=1, train_split=0.8, seed=17),
        checkpoint_path=checkpoint,
    )
    history = train_model(
        tiny_model(), tokens,
        TrainingConfig(max_steps=4, batch_size=2, eval_interval=1, eval_batches=1, train_split=0.8, seed=17),
        checkpoint_path=checkpoint,
        resume_from=checkpoint,
    )
    assert [int(item["step"]) for item in history] == [3, 4]
    _, metadata = load_checkpoint(checkpoint)
    assert metadata["step"] == 4
    assert "optimizer_state_dict" in metadata
    assert "torch_rng_state" in metadata


def test_resume_rejects_incompatible_model_config(tmp_path):
    tokens = torch.randint(0, 256, (500,), dtype=torch.long)
    checkpoint = tmp_path / "resume.pt"
    train_model(
        tiny_model(), tokens,
        TrainingConfig(max_steps=1, batch_size=2, eval_batches=1, train_split=0.8),
        checkpoint_path=checkpoint,
    )
    incompatible = LuminousLanguageModel(
        ModelConfig(vocab_size=256, block_size=8, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    )
    with pytest.raises(ValueError, match="model configuration"):
        train_model(
            incompatible, tokens,
            TrainingConfig(max_steps=2, batch_size=2, eval_batches=1, train_split=0.8),
            resume_from=checkpoint,
        )


def test_split_tokens_accepts_exact_split_index():
    tokens = torch.arange(20)
    train, validation = split_tokens(tokens, 0.5, split_index=13)
    assert train.tolist() == list(range(13))
    assert validation.tolist() == list(range(13, 20))


def test_resume_rejects_tokenizer_fingerprint_mismatch(tmp_path):
    tokens = torch.randint(0, 256, (500,), dtype=torch.long)
    checkpoint = tmp_path / "tokenizer-resume.pt"
    train_model(
        tiny_model(), tokens,
        TrainingConfig(max_steps=1, batch_size=2, eval_batches=1, train_split=0.8),
        checkpoint_path=checkpoint,
        tokenizer_fingerprint="tokenizer-A",
    )
    with pytest.raises(ValueError, match="tokenizer"):
        train_model(
            tiny_model(), tokens,
            TrainingConfig(max_steps=2, batch_size=2, eval_batches=1, train_split=0.8),
            resume_from=checkpoint,
            tokenizer_fingerprint="tokenizer-B",
        )


@pytest.mark.parametrize("kwargs", [
    {"max_steps": 1.5},
    {"batch_size": 0},
    {"gradient_accumulation_steps": 0},
    {"gradient_accumulation_steps": 1.5},
    {"learning_rate": float("nan")},
    {"weight_decay": float("inf")},
    {"train_split": float("nan")},
    {"eval_interval": 0},
])
def test_training_config_rejects_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)


def test_training_runs_with_gradient_accumulation(tmp_path):
    tokens = torch.randint(0, 256, (500,), dtype=torch.long)
    checkpoint = tmp_path / "accumulated.pt"
    history = train_model(
        tiny_model(),
        tokens,
        TrainingConfig(
            max_steps=2,
            batch_size=2,
            gradient_accumulation_steps=3,
            eval_interval=1,
            eval_batches=1,
            train_split=0.8,
        ),
        checkpoint_path=checkpoint,
    )
    assert len(history) == 2
    assert checkpoint.exists()
