import pytest

from luminous.tokenizer import ByteTokenizer


def test_round_trip_japanese_text():
    tokenizer = ByteTokenizer()
    text = "こんにちは、luminous！"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_empty_text():
    tokenizer = ByteTokenizer()
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


def test_token_ids_are_utf8_bytes():
    tokenizer = ByteTokenizer()
    encoded = tokenizer.encode("A")
    assert encoded == [65]
    assert tokenizer.vocab_size == 256


def test_encode_rejects_non_string():
    with pytest.raises(TypeError):
        ByteTokenizer().encode(123)


def test_decode_rejects_invalid_token_ids():
    with pytest.raises(ValueError):
        ByteTokenizer().decode([256])
    with pytest.raises(ValueError):
        ByteTokenizer().decode([-1])
