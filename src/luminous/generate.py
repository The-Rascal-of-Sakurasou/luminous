"""Generate text from a trained LUMINOUS language-model checkpoint."""

from __future__ import annotations

import argparse

import torch

from luminous.bpe_tokenizer import BYTE_TOKENIZER_FINGERPRINT, ByteBPETokenizer
from luminous.dialogue import format_conversation
from luminous.training import load_checkpoint


def build_prompt(text: str, *, chat: bool = False, system_prompt: str = "正確で分かりやすく回答してください。") -> str:
    """Build either a continuation prompt or a serialized chat turn."""
    if not chat:
        return text
    return format_conversation(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        include_open_assistant=True,
    )


def encode_prompt(text: str, tokenizer: ByteBPETokenizer | None) -> list[int]:
    """Encode a prompt with the tokenizer used for training."""
    return tokenizer.encode(text) if tokenizer is not None else list(text.encode("utf-8"))


def decode_tokens(token_ids: list[int], tokenizer: ByteBPETokenizer | None) -> str:
    """Decode generated token IDs."""
    return (
        tokenizer.decode(token_ids)
        if tokenizer is not None
        else bytes(token_ids).decode("utf-8", errors="replace")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with a trained LUMINOUS model.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True, help="Starting text or user question")
    parser.add_argument("--chat", action="store_true", help="Format prompt as a user turn and open an assistant turn")
    parser.add_argument("--system-prompt", default="正確で分かりやすく回答してください。")
    parser.add_argument("--tokenizer", help="BPE tokenizer JSON used during training")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    args = parser.parse_args()

    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must not be negative")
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
        parser.error(
            f"Tokenizer vocabulary ({expected_vocab}) does not match "
            f"checkpoint vocabulary ({model.config.vocab_size})."
        )
    expected_fingerprint = (
        tokenizer.fingerprint if tokenizer is not None else BYTE_TOKENIZER_FINGERPRINT
    )
    if checkpoint.get("tokenizer_fingerprint") != expected_fingerprint:
        parser.error("Tokenizer fingerprint does not match checkpoint; use the exact tokenizer used during training.")

    prompt_text = build_prompt(
        args.prompt, chat=args.chat, system_prompt=args.system_prompt
    )
    prompt_ids = encode_prompt(prompt_text, tokenizer)
    if not prompt_ids:
        parser.error("The prompt must contain at least one token")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
    torch.manual_seed(args.seed)
    stop_sequences = [encode_prompt("<|end|>", tokenizer)] if args.chat else None
    generated = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        stop_sequences=stop_sequences,
    )
    output_ids = generated[0].tolist()
    if stop_sequences and output_ids[-len(stop_sequences[0]):] == stop_sequences[0]:
        output_ids = output_ids[:-len(stop_sequences[0])]
    print(decode_tokens(output_ids, tokenizer))
    print(
        f"\n[checkpoint step={checkpoint.get('step', 'unknown')}; "
        f"device={args.device}; vocab={model.config.vocab_size}]"
    )


if __name__ == "__main__":
    main()
