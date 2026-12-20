import pytest

from luminous.dialogue import format_conversation, write_conversations


def test_formats_japanese_multi_turn_dialogue():
    result = format_conversation([
        {"role": "user", "content": "こんにちは"},
        {"role": "assistant", "content": "こんにちは。今日は何をしますか？"},
    ], include_open_assistant=True)
    assert "<|user|>\nこんにちは\n<|end|>" in result
    assert result.endswith("<|assistant|>\n")


def test_rejects_unknown_role_and_empty_conversation():
    with pytest.raises(ValueError):
        format_conversation([{"role": "tool", "content": "result"}])
    with pytest.raises(ValueError):
        format_conversation([])


def test_write_conversations_creates_utf8_corpus(tmp_path):
    path = tmp_path / "nested" / "dialogue.txt"
    count = write_conversations([
        [{"role": "user", "content": "質問"}, {"role": "assistant", "content": "回答"}]
    ], path)
    assert count == 1
    assert "質問" in path.read_text(encoding="utf-8")
