"""Simple, consistent text formatting for supervised dialogue corpora.

The markers are ordinary UTF-8 text in the current byte tokenizer. They are
formatting conventions, not dedicated special tokens.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path


_ALLOWED_ROLES = {"system", "user", "assistant"}


def format_conversation(
    messages: Iterable[Mapping[str, str]],
    *,
    include_open_assistant: bool = False,
) -> str:
    """Format a conversation as role-labelled text for next-token training."""
    parts: list[str] = []
    count = 0
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise TypeError(f"message {index} must be a mapping")
        role = message.get("role")
        content = message.get("content")
        if role not in _ALLOWED_ROLES:
            raise ValueError(f"message {index} has an unsupported role")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"message {index} content must be a non-empty string")
        parts.append(f"<|{role}|>\n{content.strip()}\n<|end|>\n")
        count += 1
    if count == 0:
        raise ValueError("a conversation must contain at least one message")
    if include_open_assistant:
        parts.append("<|assistant|>\n")
    return "".join(parts)


def write_conversations(
    conversations: Iterable[Iterable[Mapping[str, str]]],
    destination: str | Path,
) -> int:
    """Write formatted conversations to a UTF-8 text corpus; return count."""
    formatted = [format_conversation(messages) for messages in conversations]
    if not formatted:
        raise ValueError("at least one conversation is required")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(formatted), encoding="utf-8")
    return len(formatted)
