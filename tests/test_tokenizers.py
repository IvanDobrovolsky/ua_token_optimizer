import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from ua_token_optimizer import tokenizers

TEXT = "Привіт, світе! Як справи? Добре, дякую. Ґудзик і пʼять сіл. " * 40


@pytest.fixture(scope="module")
def byte_level():
    """Return a small byte-level BPE tokenizer trained on Ukrainian text, raw and wrapped as a transformers one."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    tok.train_from_iterator([TEXT], trainer)
    return tok, PreTrainedTokenizerFast(tokenizer_object=tok)


def test_byte_decoder_inverts_the_byte_level_alphabet():
    decoder = tokenizers.byte_decoder()
    assert sorted(decoder.values()) == list(range(256))
    assert set(decoder) == set(pre_tokenizers.ByteLevel.alphabet())
    text = "Привіт, ґудзик і пʼять сіл"
    ((piece, _),) = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False).pre_tokenize_str(text)
    assert bytes(decoder[c] for c in piece).decode("utf-8") == text


def test_surfaces_decode_byte_level_entries(byte_level):
    _, wrapped = byte_level
    surfaces = set(tokenizers.surfaces(wrapped))
    assert " світе" in surfaces or " сві" in surfaces
    assert not any("Ġ" in s for s in surfaces)


def test_the_three_tokenizer_kinds_count_alike(byte_level):
    raw, wrapped = byte_level
    texts = ["Привіт, світе!", "Ґудзик і пʼять сіл."]
    assert tokenizers.count(raw, texts) == tokenizers.count(wrapped, texts)
    assert tokenizers.vocabulary_size(raw) == tokenizers.vocabulary_size(wrapped) == raw.get_vocab_size()
    assert tokenizers.count_long(raw, TEXT, chunk=10**6) == tokenizers.count(raw, [TEXT])[0]
