"""A trainable byte-level BPE tokenizer for Japanese and multilingual text.

The base vocabulary contains all 256 UTF-8 byte values. Learned merges add
frequent byte/subword pieces while preserving the ability to encode any text.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

_BASE_VOCAB_SIZE = 256
_FORMAT = "luminous-byte-bpe-v2"
_LEGACY_FORMAT = "luminous-byte-bpe-v1"
_DEFAULT_SPECIAL_TOKENS = ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")
BYTE_TOKENIZER_FINGERPRINT = "luminous-utf8-byte-v1"


def _merge_pair(sequence: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace non-overlapping occurrences of pair from left to right."""
    merged: list[int] = []
    index = 0
    while index < len(sequence):
        if (
            index + 1 < len(sequence)
            and sequence[index] == pair[0]
            and sequence[index + 1] == pair[1]
        ):
            merged.append(new_id)
            index += 2
        else:
            merged.append(sequence[index])
            index += 1
    return merged


class ByteBPETokenizer:
    """A deterministic byte-level BPE tokenizer with JSON persistence."""

    def __init__(
        self,
        merges: Iterable[tuple[int, int]] = (),
        special_tokens: Iterable[str] = _DEFAULT_SPECIAL_TOKENS,
    ) -> None:
        self.merges: list[tuple[int, int]] = []
        self._pieces: list[bytes] = [bytes([value]) for value in range(_BASE_VOCAB_SIZE)]
        if isinstance(special_tokens, (str, bytes)):
            raise ValueError("special_tokens must be an iterable of unique strings")
        self.special_tokens = tuple(special_tokens)
        if (
            any(not isinstance(token, str) or not token for token in self.special_tokens)
            or len(set(self.special_tokens)) != len(self.special_tokens)
        ):
            raise ValueError("special tokens must be non-empty unique strings")
        for pair in merges:
            if (
                not isinstance(pair, (tuple, list))
                or len(pair) != 2
                or type(pair[0]) is not int
                or type(pair[1]) is not int
            ):
                raise ValueError("each merge must contain exactly two integer token IDs")
            left, right = pair
            if left < 0 or right < 0 or left >= len(self._pieces) or right >= len(self._pieces):
                raise ValueError("merge references a token that has not been created")
            self.merges.append((left, right))
            self._pieces.append(self._pieces[left] + self._pieces[right])

    @property
    def vocab_size(self) -> int:
        return len(self._pieces) + len(self.special_tokens)

    @property
    def special_token_ids(self) -> dict[str, int]:
        """Return reserved IDs assigned after all byte/subword pieces."""
        start = len(self._pieces)
        return {
            token: start + index for index, token in enumerate(self.special_tokens)
        }

    @property
    def fingerprint(self) -> str:
        """Stable identifier for the exact merge table, not just vocabulary size."""
        payload = json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def train(
        cls,
        texts: str | Iterable[str],
        *,
        vocab_size: int = 512,
        min_frequency: int = 2,
    ) -> "ByteBPETokenizer":
        """Learn merges from text documents using deterministic frequency counts."""
        if type(vocab_size) is not int or vocab_size < _BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be an integer of at least {_BASE_VOCAB_SIZE}")
        if type(min_frequency) is not int or min_frequency < 1:
            raise ValueError("min_frequency must be a positive integer")
        documents = [texts] if isinstance(texts, str) else list(texts)
        if any(not isinstance(text, str) for text in documents):
            raise TypeError("all training documents must be strings")
        sequences = [list(text.encode("utf-8")) for text in documents if text]
        if not sequences:
            raise ValueError("training corpus must contain non-empty text")

        tokenizer = cls()
        # vocab_size counts byte/subword pieces; reserved special tokens are additional.
        while len(tokenizer._pieces) < vocab_size:
            pair_counts: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                pair_counts.update(zip(sequence, sequence[1:]))
            if not pair_counts:
                break
            pair, frequency = min(
                pair_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
            if frequency < min_frequency:
                break
            new_id = len(tokenizer._pieces)
            tokenizer.merges.append(pair)
            tokenizer._pieces.append(
                tokenizer._pieces[pair[0]] + tokenizer._pieces[pair[1]]
            )
            sequences = [
                _merge_pair(sequence, pair, new_id) for sequence in sequences
            ]
        return tokenizer

    def _encode_plain(self, text: str) -> list[int]:
        token_ids = list(text.encode("utf-8"))
        for rank, pair in enumerate(self.merges):
            token_ids = _merge_pair(token_ids, pair, _BASE_VOCAB_SIZE + rank)
        return token_ids

    def encode(self, text: str) -> list[int]:
        """Encode text, treating reserved dialogue markers as atomic tokens."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not self.special_tokens:
            return self._encode_plain(text)
        ordered = sorted(self.special_tokens, key=len, reverse=True)
        output: list[int] = []
        cursor = 0
        while cursor < len(text):
            matches = [
                (position, token)
                for token in ordered
                if (position := text.find(token, cursor)) >= 0
            ]
            if not matches:
                output.extend(self._encode_plain(text[cursor:]))
                break
            position, token = min(matches, key=lambda item: (item[0], -len(item[1])))
            output.extend(self._encode_plain(text[cursor:position]))
            output.append(self.special_token_ids[token])
            cursor = position + len(token)
        return output

    def decode(self, token_ids: list[int]) -> str:
        """Decode byte/subword IDs and restore reserved special-token strings."""
        if not isinstance(token_ids, list):
            raise TypeError("token_ids must be a list of integers")
        if any(
            type(token_id) is not int or not 0 <= token_id < self.vocab_size
            for token_id in token_ids
        ):
            raise ValueError("token ID is outside this tokenizer's vocabulary")
        output: list[str] = []
        byte_buffer = bytearray()
        piece_count = len(self._pieces)
        for token_id in token_ids:
            if token_id < piece_count:
                byte_buffer.extend(self._pieces[token_id])
            else:
                if byte_buffer:
                    output.append(bytes(byte_buffer).decode("utf-8", errors="replace"))
                    byte_buffer.clear()
                output.append(self.special_tokens[token_id - piece_count])
        if byte_buffer:
            output.append(bytes(byte_buffer).decode("utf-8", errors="replace"))
        return "".join(output)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible tokenizer definition."""
        return {
            "format": _FORMAT,
            "base_vocab_size": _BASE_VOCAB_SIZE,
            "merges": [list(pair) for pair in self.merges],
            "special_tokens": list(self.special_tokens),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "ByteBPETokenizer":
        if not isinstance(data, dict) or data.get("format") not in (_FORMAT, _LEGACY_FORMAT):
            raise ValueError("unsupported tokenizer format")
        if data.get("base_vocab_size") != _BASE_VOCAB_SIZE:
            raise ValueError("unexpected base vocabulary size")
        merges = data.get("merges")
        if not isinstance(merges, list):
            raise ValueError("tokenizer merges must be a list")
        if data.get("format") == _LEGACY_FORMAT:
            return cls(merges, special_tokens=())
        special_tokens = data.get("special_tokens", _DEFAULT_SPECIAL_TOKENS)
        if not isinstance(special_tokens, list):
            raise ValueError("special_tokens must be a list")
        return cls(merges, special_tokens=special_tokens)

    def save(self, path: str | Path) -> None:
        """Save the tokenizer definition as UTF-8 JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        """Load a tokenizer definition from UTF-8 JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
