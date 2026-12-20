"""A tiny UTF-8 byte tokenizer.

This deliberately simple tokenizer maps each byte to an integer in [0, 255].
It is not optimized for language-model quality; it is a transparent first
building block that can represent Japanese text without a vocabulary file.
"""

from __future__ import annotations


class ByteTokenizer:
    """Encode and decode text as UTF-8 byte IDs."""

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        """Convert text into UTF-8 byte IDs."""
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        """Convert UTF-8 byte IDs back into text."""
        if not isinstance(token_ids, list):
            raise TypeError("token_ids must be a list of integers")
        if any(type(token_id) is not int or not 0 <= token_id < self.vocab_size
               for token_id in token_ids):
            raise ValueError("every token ID must be an integer from 0 to 255")
        return bytes(token_ids).decode("utf-8", errors="replace")
