"""Training utilities for the Luminous next-token language model."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from luminous.bpe_tokenizer import BYTE_TOKENIZER_FINGERPRINT, ByteBPETokenizer
from luminous.model import LuminousLanguageModel, ModelConfig


@dataclass
class TrainingConfig:
    """Settings for a small, reproducible training run."""

    max_steps: int = 1000
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    eval_interval: int = 100
    eval_batches: int = 10
    gradient_clip: float = 1.0
    train_split: float = 0.9
    seed: int = 42

    def __post_init__(self) -> None:
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(self.gradient_accumulation_steps) is not int or self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be a positive integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if type(self.eval_interval) is not int or self.eval_interval < 1:
            raise ValueError("eval_interval must be a positive integer")
        if type(self.eval_batches) is not int or self.eval_batches < 1:
            raise ValueError("eval_batches must be a positive integer")
        if not math.isfinite(self.gradient_clip) or self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be finite and positive")
        if not math.isfinite(self.train_split) or not 0.0 < self.train_split < 1.0:
            raise ValueError("train_split must be finite and between 0 and 1")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")


def encode_text_file(
    path: str | Path,
    tokenizer: ByteBPETokenizer | None = None,
) -> torch.Tensor:
    """Read UTF-8 text and encode it as bytes or with a supplied BPE tokenizer."""
    text = Path(path).read_text(encoding="utf-8")
    if not text:
        raise ValueError("training text file is empty")
    token_ids = tokenizer.encode(text) if tokenizer is not None else list(text.encode("utf-8"))
    return torch.tensor(token_ids, dtype=torch.long)


def split_tokens(
    tokens: torch.Tensor,
    train_split: float = 0.9,
    split_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a one-dimensional token stream into chronological train/validation parts."""
    if tokens.ndim != 1:
        raise ValueError("tokens must be a one-dimensional tensor")
    if not 0.0 < train_split < 1.0:
        raise ValueError("train_split must be between 0 and 1")
    split_at = int(tokens.numel() * train_split) if split_index is None else split_index
    if type(split_at) is not int or split_at < 2 or tokens.numel() - split_at < 2:
        raise ValueError("not enough tokens for both training and validation")
    return tokens[:split_at], tokens[split_at:]


def get_batch(
    tokens: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample contexts and their one-token-shifted next-token targets."""
    if tokens.ndim != 1:
        raise ValueError("tokens must be one-dimensional")
    if batch_size < 1 or block_size < 1:
        raise ValueError("batch_size and block_size must be positive")
    max_start = tokens.numel() - block_size - 1
    if max_start < 0:
        raise ValueError("token stream must contain at least block_size + 1 tokens")
    starts = torch.randint(
        0, max_start + 1, (batch_size,), generator=generator
    )
    offsets = torch.arange(block_size)
    indices = starts[:, None] + offsets[None, :]
    x = tokens[indices].to(device)
    y = tokens[indices + 1].to(device)
    return x, y


@torch.no_grad()
def estimate_loss(
    model: LuminousLanguageModel,
    train_tokens: torch.Tensor,
    validation_tokens: torch.Tensor,
    config: TrainingConfig,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Estimate mean next-token loss on training and validation batches."""
    was_training = model.training
    model.eval()
    results: dict[str, float] = {}
    try:
        for name, tokens in (
            ("train", train_tokens),
            ("validation", validation_tokens),
        ):
            losses = []
            for _ in range(config.eval_batches):
                x, y = get_batch(
                    tokens, config.batch_size, model.config.block_size, device
                )
                _, loss = model(x, y)
                if loss is None:
                    raise RuntimeError("model did not return a loss")
                losses.append(loss.item())
            results[name] = sum(losses) / len(losses)
    finally:
        model.train(was_training)
    return results


def train_model(
    model: LuminousLanguageModel,
    tokens: torch.Tensor,
    config: TrainingConfig | None = None,
    *,
    device: torch.device | str = "cpu",
    checkpoint_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    split_index: int | None = None,
    tokenizer_fingerprint: str = BYTE_TOKENIZER_FINGERPRINT,
) -> list[dict[str, float]]:
    """Train a model, periodically save the latest checkpoint, and optionally resume."""

    config = config or TrainingConfig()
    if tokens.dtype not in (torch.int32, torch.int64, torch.uint8):
        raise ValueError("tokens must contain integer token IDs")
    if tokens.numel() < model.config.block_size + 3:
        raise ValueError("training corpus is too small for the configured block_size")

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device(device)
    model.to(device)
    train_tokens, validation_tokens = split_tokens(
        tokens.long(), config.train_split, split_index
    )
    required = model.config.block_size + 1
    if train_tokens.numel() < required or validation_tokens.numel() < required:
        raise ValueError("both data splits must contain at least block_size + 1 tokens")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history: list[dict[str, float]] = []
    best_validation = math.inf
    start_step = 0
    if resume_from is not None:
        checkpoint = torch.load(resume_from, map_location=device, weights_only=True)
        if checkpoint.get("model_config") != asdict(model.config):
            raise ValueError("resume checkpoint model configuration does not match")
        previous_config = checkpoint.get("training_config", {})
        for key in ("batch_size", "gradient_accumulation_steps", "learning_rate", "weight_decay", "gradient_clip", "train_split", "seed", "eval_interval", "eval_batches"):
            if previous_config.get(key) != getattr(config, key):
                raise ValueError(f"resume training configuration differs for {key}")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("split_index") != split_index:
            raise ValueError("resume checkpoint data split does not match")
        if checkpoint.get("tokenizer_fingerprint") != tokenizer_fingerprint:
            raise ValueError("resume checkpoint tokenizer does not match")
        start_step = int(checkpoint["step"])
        best_validation = float(checkpoint.get("best_validation", math.inf))
        rng_state = checkpoint.get("torch_rng_state")
        if rng_state is not None:
            torch.set_rng_state(rng_state.cpu())
        cuda_rng_state = checkpoint.get("cuda_rng_state")
        if cuda_rng_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng_state])
        if start_step >= config.max_steps:
            raise ValueError("checkpoint step must be lower than max_steps to resume")

    for step in range(start_step + 1, config.max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(config.gradient_accumulation_steps):
            x, y = get_batch(
                train_tokens, config.batch_size, model.config.block_size, device
            )
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("model did not return a loss")
            (loss / config.gradient_accumulation_steps).backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()

        if step == 1 or step % config.eval_interval == 0 or step == config.max_steps:
            metrics = estimate_loss(
                model,
                train_tokens,
                validation_tokens,
                config,
                device,
            )
            metrics["step"] = float(step)
            history.append(metrics)
            best_validation = min(best_validation, metrics["validation"])
            metrics["best_validation"] = best_validation
            if checkpoint_path is not None:
                save_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer,
                    step,
                    metrics,
                    config,
                    best_validation=best_validation,
                    split_index=split_index,
                    tokenizer_fingerprint=tokenizer_fingerprint,
                )
    return history


def save_checkpoint(
    path: str | Path,
    model: LuminousLanguageModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    metrics: dict[str, float],
    training_config: TrainingConfig,
    *,
    best_validation: float = math.inf,
    split_index: int | None = None,
    tokenizer_fingerprint: str = BYTE_TOKENIZER_FINGERPRINT,
) -> None:
    """Persist the latest model, optimizer, progress, and RNG state for resuming."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "metrics": metrics,
        "training_config": asdict(training_config),
        "best_validation": best_validation,
        "split_index": split_index,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[LuminousLanguageModel, dict[str, Any]]:
    """Load a Luminous checkpoint created by save_checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = LuminousLanguageModel(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model, checkpoint
