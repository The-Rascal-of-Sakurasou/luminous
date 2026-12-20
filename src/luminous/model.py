"""A compact decoder-only Transformer language model implemented with PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    """Hyperparameters for a small GPT-style model."""

    vocab_size: int = 256
    block_size: int = 128
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 64
    dropout: float = 0.1

    def __post_init__(self) -> None:
        integer_settings = {
            "vocab_size": self.vocab_size,
            "block_size": self.block_size,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "n_embd": self.n_embd,
        }
        if any(type(value) is not int for value in integer_settings.values()):
            raise ValueError("model dimensions and vocabulary size must be integers")
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.block_size < 1:
            raise ValueError("block_size must be positive")
        if self.n_layer < 1 or self.n_head < 1 or self.n_embd < 1:
            raise ValueError("layer, head, and embedding counts must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
            or not 0.0 <= self.dropout < 1.0
        ):
            raise ValueError("dropout must be finite and in [0, 1)")


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention that cannot read future positions."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            config.n_embd,
            config.n_head,
            dropout=config.dropout,
            batch_first=True,
        )
        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.ones(config.block_size, config.block_size, dtype=torch.bool),
                diagonal=1,
            ),
            persistent=False,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        mask = self.causal_mask[:length, :length]
        attended, _ = self.attention(
            x, x, x, attn_mask=mask, need_weights=False
        )
        return self.dropout(attended)


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    """Pre-normalized Transformer block with residual connections."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.feed_forward = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


class LuminousLanguageModel(nn.Module):
    """A small GPT-style next-token predictor."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.token_embedding = nn.Embedding(
            self.config.vocab_size, self.config.n_embd
        )
        self.position_embedding = nn.Embedding(
            self.config.block_size, self.config.n_embd
        )
        self.embedding_dropout = nn.Dropout(self.config.dropout)
        self.blocks = nn.Sequential(
            *(TransformerBlock(self.config) for _ in range(self.config.n_layer))
        )
        self.final_norm = nn.LayerNorm(self.config.n_embd)
        self.output_head = nn.Linear(
            self.config.n_embd, self.config.vocab_size, bias=False
        )
        # Weight tying reduces parameters and is common in language models.
        self.output_head.weight = self.token_embedding.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.size(0) == 0:
            raise ValueError("input batch must not be empty")
        if input_ids.size(1) == 0:
            raise ValueError("input sequence must not be empty")
        if input_ids.size(1) > self.config.block_size:
            raise ValueError("input sequence exceeds configured block_size")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must contain integer token IDs")
        if input_ids.min().item() < 0 or input_ids.max().item() >= self.config.vocab_size:
            raise ValueError("input_ids contain token IDs outside the model vocabulary")

        _, length = input_ids.shape
        positions = torch.arange(length, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.embedding_dropout(x)
        x = self.final_norm(self.blocks(x))
        logits = self.output_head(x)

        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same shape as input_ids")
            if targets.dtype not in (torch.int32, torch.int64):
                raise ValueError("targets must contain integer token IDs")
            if targets.min().item() < 0 or targets.max().item() >= self.config.vocab_size:
                raise ValueError("targets contain token IDs outside the model vocabulary")
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        stop_sequences: list[list[int]] | None = None,
    ) -> torch.Tensor:
        """Sample tokens with temperature, top-k/top-p, and repetition control."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be a positive integer")
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be finite and in (0, 1]")
        if not math.isfinite(repetition_penalty) or repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be finite and at least 1")
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a non-empty 2D tensor")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must contain integer token IDs")
        if input_ids.size(0) < 1:
            raise ValueError("input_ids must contain at least one sequence")
        if input_ids.min().item() < 0 or input_ids.max().item() >= self.config.vocab_size:
            raise ValueError("input_ids contain token IDs outside the model vocabulary")
        if stop_sequences is not None:
            if input_ids.size(0) != 1:
                raise ValueError("stop_sequences currently require batch size 1")
            for sequence in stop_sequences:
                if (
                    not isinstance(sequence, list)
                    or not sequence
                    or any(type(token_id) is not int or not 0 <= token_id < self.config.vocab_size for token_id in sequence)
                ):
                    raise ValueError("each stop sequence must contain valid token IDs")

        was_training = self.training
        self.eval()
        try:
            result = input_ids
            for _ in range(max_new_tokens):
                context = result[:, -self.config.block_size :]
                logits, _ = self(context)
                next_logits = logits[:, -1, :] / temperature
                if repetition_penalty > 1.0:
                    for row in range(result.size(0)):
                        seen = torch.unique(result[row])
                        values = next_logits[row, seen]
                        next_logits[row, seen] = torch.where(
                            values < 0, values * repetition_penalty,
                            values / repetition_penalty,
                        )
                if top_k is not None:
                    k = min(top_k, next_logits.size(-1))
                    values, _ = torch.topk(next_logits, k)
                    next_logits[next_logits < values[:, [-1]]] = -torch.inf
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(
                        next_logits, descending=True, dim=-1
                    )
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    remove = cumulative_probs > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
                    filtered = torch.full_like(next_logits, -torch.inf)
                    next_logits = filtered.scatter(1, sorted_indices, sorted_logits)
                probabilities = F.softmax(next_logits, dim=-1)
                next_id = torch.multinomial(probabilities, num_samples=1)
                result = torch.cat((result, next_id), dim=1)
                if stop_sequences:
                    generated_ids = result[0].tolist()
                    if any(
                        len(generated_ids) >= len(sequence)
                        and generated_ids[-len(sequence):] == sequence
                        for sequence in stop_sequences
                    ):
                        break
            return result
        finally:
            self.train(was_training)
