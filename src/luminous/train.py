"""Command-line entry point: python -m luminous.train --text data.txt."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from luminous.bpe_tokenizer import BYTE_TOKENIZER_FINGERPRINT, ByteBPETokenizer

from luminous.model import LuminousLanguageModel, ModelConfig
from luminous.training import TrainingConfig, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small Luminous language model.")
    parser.add_argument("--text", required=True, help="Path to a UTF-8 training text file")
    tokenizer_group = parser.add_mutually_exclusive_group()
    tokenizer_group.add_argument("--tokenizer", help="Load a previously trained BPE tokenizer JSON")
    tokenizer_group.add_argument("--train-bpe", action="store_true", help="Train a byte-level BPE tokenizer from the supplied corpus")
    parser.add_argument("--tokenizer-output", default="tokenizers/luminous-bpe.json")
    parser.add_argument("--vocab-size", type=int, default=512, help="BPE vocabulary size when --train-bpe is used")
    parser.add_argument("--output", default="checkpoints/luminous.pt")
    parser.add_argument("--steps", type=int, default=1000, help="Total target steps, including steps already completed")
    parser.add_argument("--resume", action="store_true", help="Resume optimizer/model state from --output")
    parser.add_argument("--train-split", type=float, default=0.9, help="Fraction of corpus used for training")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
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

    if not 0.0 < args.train_split < 1.0:
        parser.error("--train-split must be between 0 and 1")
    if args.steps < 1:
        parser.error("--steps must be positive")

    corpus = Path(args.text).read_text(encoding="utf-8")
    char_split = int(len(corpus) * args.train_split)
    training_text, validation_text = corpus[:char_split], corpus[char_split:]
    if not training_text.strip() or not validation_text.strip():
        parser.error("corpus is too small for the requested training/validation split")

    tokenizer = None
    if args.tokenizer:
        tokenizer = ByteBPETokenizer.load(args.tokenizer)
    elif args.train_bpe:
        tokenizer = ByteBPETokenizer.train(training_text, vocab_size=args.vocab_size)
        tokenizer.save(args.tokenizer_output)
        print(f"BPE tokenizer (fit only on training text) saved to: {args.tokenizer_output}")

    encode = tokenizer.encode if tokenizer is not None else lambda text: list(text.encode("utf-8"))
    train_ids = encode(training_text)
    validation_ids = encode(validation_text)
    split_index = len(train_ids)
    tokens = torch.tensor(train_ids + validation_ids, dtype=torch.long)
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
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        train_split=args.train_split,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        seed=args.seed,
    )
    history = train_model(
        model,
        tokens,
        training_config,
        device=args.device,
        checkpoint_path=args.output,
        resume_from=args.output if args.resume else None,
        split_index=split_index,
        tokenizer_fingerprint=(
            tokenizer.fingerprint if tokenizer is not None else BYTE_TOKENIZER_FINGERPRINT
        ),
    )
    for metrics in history:
        print(
            f"step={int(metrics['step']):5d} "
            f"train_loss={metrics['train']:.4f} "
            f"validation_loss={metrics['validation']:.4f}"
        )
    print(f"Latest resumable checkpoint saved to: {args.output}")
    if tokenizer is not None:
        print("Keep the matching tokenizer JSON with this checkpoint for later encoding/decoding.")


if __name__ == "__main__":
    main()
