import pytest

from luminous.bpe_tokenizer import ByteBPETokenizer


def test_round_trip_japanese_and_multilingual_text():
    texts = ["日本語の文章です。日本語の文章です。", "LUMINOUS AI"]
    tokenizer = ByteBPETokenizer.train(texts, vocab_size=300, min_frequency=2)
    sample = "日本語とEnglishと絵文字🙂"
    assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_repeated_text_uses_fewer_tokens_than_utf8_bytes():
    text = "人工知能を研究する。人工知能を研究する。人工知能を研究する。"
    tokenizer = ByteBPETokenizer.train(text, vocab_size=320, min_frequency=2)
    assert len(tokenizer.encode(text)) < len(text.encode("utf-8"))
    assert tokenizer.vocab_size > 256


def test_training_is_deterministic():
    corpus = ["abcabcabc", "abcabc"]
    first = ByteBPETokenizer.train(corpus, vocab_size=270)
    second = ByteBPETokenizer.train(corpus, vocab_size=270)
    assert first.to_dict() == second.to_dict()


def test_save_and_load_preserve_encoding(tmp_path):
    tokenizer = ByteBPETokenizer.train("これはテストです。これはテストです。", vocab_size=300)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    restored = ByteBPETokenizer.load(path)
    sample = "復元できるか確認する🙂"
    assert restored.to_dict() == tokenizer.to_dict()
    assert restored.encode(sample) == tokenizer.encode(sample)
    assert restored.decode(restored.encode(sample)) == sample


@pytest.mark.parametrize("kwargs", [
    {"vocab_size": 255},
    {"min_frequency": 0},
])
def test_rejects_invalid_training_settings(kwargs):
    with pytest.raises(ValueError):
        ByteBPETokenizer.train("abcabc", **kwargs)


def test_rejects_empty_or_invalid_corpus():
    with pytest.raises(ValueError):
        ByteBPETokenizer.train(["", ""])
    with pytest.raises(TypeError):
        ByteBPETokenizer.train(["valid", 12])


def test_rejects_invalid_token_ids_and_merge_references():
    tokenizer = ByteBPETokenizer.train("abcabc", vocab_size=260)
    with pytest.raises(ValueError):
        tokenizer.decode([tokenizer.vocab_size])
    with pytest.raises(ValueError):
        ByteBPETokenizer([(256, 0)])


def test_tokenizer_fingerprint_is_stable_and_tracks_merge_table():
    first = ByteBPETokenizer.train("abcabcabc", vocab_size=270)
    same = ByteBPETokenizer.from_dict(first.to_dict())
    different = ByteBPETokenizer.train("xyzxyzxyz", vocab_size=270)
    assert first.fingerprint == same.fingerprint
    assert first.fingerprint != different.fingerprint


def test_dialogue_markers_are_atomic_special_tokens():
    tokenizer = ByteBPETokenizer.train("会話の文章。会話の文章。", vocab_size=280)
    text = "<|system|>説明する<|user|>こんにちは<|assistant|>回答です<|end|>"
    ids = tokenizer.encode(text)
    special_ids = tokenizer.special_token_ids
    assert ids.count(special_ids["<|system|>"]) == 1
    assert ids.count(special_ids["<|user|>"]) == 1
    assert ids.count(special_ids["<|assistant|>"]) == 1
    assert ids.count(special_ids["<|end|>"]) == 1
    assert tokenizer.decode(ids) == text


def test_legacy_tokenizer_without_special_tokens_still_loads():
    legacy = {
        "format": "luminous-byte-bpe-v1",
        "base_vocab_size": 256,
        "merges": [],
    }
    tokenizer = ByteBPETokenizer.from_dict(legacy)
    assert tokenizer.special_tokens == ()
    assert tokenizer.decode(tokenizer.encode("日本語")) == "日本語"
