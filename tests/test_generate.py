from luminous.bpe_tokenizer import ByteBPETokenizer
from luminous.generate import build_prompt, decode_tokens, encode_prompt


def test_plain_prompt_is_not_modified():
    assert build_prompt("こんにちは") == "こんにちは"


def test_chat_prompt_opens_assistant_turn():
    prompt = build_prompt("こんにちは", chat=True, system_prompt="簡潔に答える")
    assert "<|system|>" in prompt
    assert "簡潔に答える" in prompt
    assert "<|user|>" in prompt
    assert "こんにちは" in prompt
    assert prompt.endswith("<|assistant|>\n")


def test_byte_tokenizer_prompt_round_trip():
    text = "日本語とEnglish🙂"
    assert decode_tokens(encode_prompt(text, None), None) == text


def test_bpe_prompt_round_trip():
    tokenizer = ByteBPETokenizer.train("日本語のテスト。日本語のテスト。", vocab_size=280)
    text = "日本語とEnglish🙂"
    ids = encode_prompt(text, tokenizer)
    assert decode_tokens(ids, tokenizer) == text
