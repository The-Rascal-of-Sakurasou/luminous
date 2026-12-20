"""Command-line entry point: python -m luminous.train --text data.txt."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from luminous.bpe_tokenizer import ByteBPETokenizer

from luminous.model import LuminousLanguageModel, ModelConfig
from luminous.training import TrainingConfig, encode_text_file, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small Luminous language model.")
    parser.add_argument("--text", required=True, help="Path to a UTF-8 training text file")
    tokenizer_group = parser.add_mutually_exclusive_group()
    tokenizer_group.add_argument("--tokenizer", help="Load a previously trained BPE tokenizer JSON")
    tokenizer_group.add_argument("--train-bpe", action="store_true", help="Train a byte-level BPE tokenizer from the supplied corpus")
    parser.add_argument("--tokenizer-output", default="tokenizers/luminous-bpe.json")
    parser.add_argument("--vocab-size", type=int, default=512, help="BPE vocabulary size when --train-bpe is used")
    parser.add_argument("--output", default="checkpoints/luminous.pt")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--embedding-size", type=int, default=64)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    if args.device == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        parser.error("MPS was requested but is not available")

    tokenizer = None
    if args.tokenizer:
        tokenizer = ByteBPETokenizer.load(args.tokenizer)
    elif args.train_bpe:
        corpus = Path(args.text).read_text(encoding="utf-8")
        tokenizer = ByteBPETokenizer.train(corpus, vocab_size=args.vocab_size)
        tokenizer.save(args.tokenizer_output)
        print(f"BPE tokenizer saved to: {args.tokenizer_output}")
    tokens = encode_text_file(args.text, tokenizer)
    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size if tokenizer is not None else 256,
        block_size=args.block_size,
        n_layer=args.layers,
        n_head=args.heads,
        n_embd=args.embedding_size,
    )
    model = LuminousLanguageModel(model_config)
    training_config = TrainingConfig(
        max_steps=args.steps,
        batch_size=args.batch_size,
    )
    history = train_model(
        model,
        tokens,
        training_config,
        device=args.device,
        checkpoint_path=args.output,
    )
    for metrics in history:
        print(
            f"step={int(metrics['step']):5d} "
            f"train_loss={metrics['train']:.4f} "
            f"validation_loss={metrics['validation']:.4f}"
        )
    print(f"Best checkpoint saved to: {args.output}")
    if tokenizer is not None:
        print("Keep the matching tokenizer JSON with this checkpoint for later encoding/decoding.")


if __name__ == "__main__":
    main()
