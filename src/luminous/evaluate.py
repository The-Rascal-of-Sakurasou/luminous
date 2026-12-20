"""Held-out next-token evaluation for LUMINOUS language-model checkpoints."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from luminous.bpe_tokenizer import BYTE_TOKENIZER_FINGERPRINT, ByteBPETokenizer
from luminous.training import load_checkpoint


@torch.no_grad()
def evaluate_tokens(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Compute token-weighted negative log-likelihood and perplexity.

    Each target token is scored once using all available preceding context,
    up to the model's configured context length. This is deliberately
    conservative and uses one forward pass per target for correct context.
    """
    if tokens.ndim != 1 or tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("tokens must be a one-dimensional integer tensor")
    if tokens.numel() < 2:
        raise ValueError("evaluation text must contain at least two tokens")
    if tokens.min().item() < 0 or tokens.max().item() >= model.config.vocab_size:
        raise ValueError("evaluation tokens exceed the model vocabulary")

    device = torch.device(device)
    model.to(device)
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    try:
        for target_index in range(1, tokens.numel()):
            context_start = max(0, target_index - model.config.block_size)
            inputs = tokens[context_start:target_index].to(
                device=device, dtype=torch.long
            ).unsqueeze(0)
            target = tokens[target_index : target_index + 1].to(
                device=device, dtype=torch.long
            )
            logits, _ = model(inputs)
            nll = F.cross_entropy(
                logits[:, -1, :],
                target,
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tokens += 1
    finally:
        model.train(was_training)

    mean_nll = total_nll / total_tokens
    perplexity = math.exp(mean_nll) if mean_nll < 709 else math.inf
    return {
        "tokens": float(total_tokens),
        "mean_nll": mean_nll,
        "perplexity": perplexity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a LUMINOUS checkpoint on held-out text.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True, help="Held-out UTF-8 text file, not used for training")
    parser.add_argument("--tokenizer", help="BPE tokenizer JSON used during training")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    if args.device == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        parser.error("MPS was requested but is not available")

    tokenizer = ByteBPETokenizer.load(args.tokenizer) if args.tokenizer else None
    model, checkpoint = load_checkpoint(args.checkpoint, device=args.device)
    expected_vocab = tokenizer.vocab_size if tokenizer is not None else 256
    if model.config.vocab_size != expected_vocab:
        parser.error("Tokenizer vocabulary does not match checkpoint vocabulary")
    expected_fingerprint = (
        tokenizer.fingerprint if tokenizer is not None else BYTE_TOKENIZER_FINGERPRINT
    )
    if checkpoint.get("tokenizer_fingerprint") != expected_fingerprint:
        parser.error("Tokenizer fingerprint does not match checkpoint tokenizer")

    text = Path(args.text).read_text(encoding="utf-8")
    token_ids = tokenizer.encode(text) if tokenizer is not None else list(text.encode("utf-8"))
    metrics = evaluate_tokens(model, torch.tensor(token_ids, dtype=torch.long), device=args.device)
    print(f"checkpoint_step: {checkpoint.get('step', 'unknown')}")
    print(f"evaluated_tokens: {int(metrics['tokens'])}")
    print(f"mean_negative_log_likelihood: {metrics['mean_nll']:.6f}")
    print(f"perplexity: {metrics['perplexity']:.6f}")
    print("Note: compare models only on the same held-out text and tokenizer.")


if __name__ == "__main__":
    main()
