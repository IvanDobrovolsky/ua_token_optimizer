"""Load the production tokenizers at their pinned revisions, encode text and decode their vocabularies."""

from collections.abc import Iterator, Sequence

import tiktoken
import tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from ua_token_optimizer import config

Tokenizer = tiktoken.Encoding | PreTrainedTokenizerBase | tokenizers.Tokenizer


def load(key: str) -> tiktoken.Encoding | PreTrainedTokenizerBase:
    """Return the production tokenizer config.TOKENIZERS[key]."""
    pin = config.TOKENIZERS[key]
    if pin.revision is None:
        return tiktoken.get_encoding(pin.name)
    token = config.HF_TOKEN_FILE.read_text().strip() if config.HF_TOKEN_FILE.exists() else None
    extra = {"fix_mistral_regex": True} if pin.fix_mistral_regex else {}
    return AutoTokenizer.from_pretrained(pin.name, revision=pin.revision, token=token, **extra)


def encode(tok: Tokenizer, texts: Sequence[str]) -> list[list[int]]:
    """Return the token ids of each text, without special tokens."""
    if isinstance(tok, tiktoken.Encoding):
        return tok.encode_ordinary_batch(list(texts))
    if isinstance(tok, tokenizers.Tokenizer):
        return [e.ids for e in tok.encode_batch(list(texts))]
    return tok(list(texts), add_special_tokens=False)["input_ids"]


def count(tok: Tokenizer, texts: Sequence[str]) -> list[int]:
    """Return the number of tokens of each text."""
    return [len(ids) for ids in encode(tok, texts)]


def count_long(tok: Tokenizer, text: str, chunk: int = 200_000) -> int:
    """Return the tokens of a long text encoded in chunks of `chunk` characters."""
    return sum(count(tok, [text[i : i + chunk] for i in range(0, len(text), chunk)]))


def vocabulary_size(tok: Tokenizer) -> int:
    """Return the number of entries in the vocabulary, special tokens included."""
    if isinstance(tok, tiktoken.Encoding):
        return tok.n_vocab
    if isinstance(tok, tokenizers.Tokenizer):
        return tok.get_vocab_size()
    return len(tok.get_vocab())


def byte_decoder() -> dict[str, int]:
    """Return GPT-2's map from the printable characters of a byte-level vocabulary back to bytes."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    shifted = [b for b in range(256) if b not in printable]
    chars = [chr(b) for b in printable] + [chr(256 + i) for i in range(len(shifted))]
    return dict(zip(chars, printable + shifted, strict=True))


def surfaces(tok: tiktoken.Encoding | PreTrainedTokenizerBase) -> Iterator[str]:
    """Yield the text of every vocabulary entry that decodes to whole UTF-8 characters."""
    if isinstance(tok, tiktoken.Encoding):
        raw_entries = tok.token_byte_values()
    else:
        vocab = list(tok.get_vocab())
        if sum("Ġ" in t or "Ċ" in t for t in vocab[:4000]) <= 5:  # SentencePiece: ▁ marks a space
            yield from (t.replace("▁", " ") for t in vocab)
            return
        decoder = byte_decoder()
        raw_entries = []
        for entry in vocab:
            if all(c in decoder for c in entry):
                raw_entries.append(bytes(decoder[c] for c in entry))
            else:  # an added token, stored as plain text
                raw_entries.append(entry.encode("utf-8"))
    for raw in raw_entries:
        try:
            yield raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
