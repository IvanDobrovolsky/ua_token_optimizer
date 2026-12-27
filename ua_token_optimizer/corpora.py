"""Read the corpora: BrUK and Brown as texts, FLORES-200 as cleaned sentences."""

import re
import unicodedata

import nltk.corpus

from ua_token_optimizer import config

TIERS = ("good", "so-so", "bad")
WORDS = re.compile(r"[\w]+|[^\w\s]")  # words and punctuation marks: the fertility denominator
LETTER_RUNS = re.compile(r"[^\W\d_]+")  # letters only: the word types of the coverage measures
SPACES = re.compile(r"\s+")

nltk.data.path.insert(0, str(config.NLTK))


def bruk(tiers: tuple[str, ...] = TIERS) -> list[str]:
    """Return the BrUK texts of the given tiers, tier by tier, each tier sorted by file name."""
    return [
        p.read_text(encoding="utf-8", errors="ignore")
        for tier in tiers
        for p in sorted((config.BRUK / tier).glob("*.txt"))
    ]


def brown() -> list[str]:
    """Return each Brown file as one string, its tokenized sentences joined by spaces."""
    corpus = nltk.corpus.brown
    return [" ".join(" ".join(s) for s in corpus.sents(f)) for f in corpus.fileids()]


def brown_sentences() -> list[str]:
    """Return every Brown sentence as one string, its tokens joined by spaces."""
    return [" ".join(s) for s in nltk.corpus.brown.sents()]


def clean(sentence: str) -> str:
    """Return a FLORES line in NFC, without zero-width spaces and byte-order marks, CSV quoting or repeated spaces."""
    s = unicodedata.normalize("NFC", sentence).replace("\u200b", "").replace("\ufeff", "")
    t = s.strip()
    if len(t) > 1 and t[0] == '"' and t[-1] == '"' and '""' in t:
        s = t[1:-1].replace('""', '"')
    return SPACES.sub(" ", s).strip()


def flores(code: str, split: str) -> list[str]:
    """Return the cleaned FLORES-200 sentences of one language (eng_Latn, ukr_Cyrl, ...) and split (dev, devtest)."""
    lines = (config.FLORES / split / f"{code}.{split}").read_text(encoding="utf-8").split("\n")
    return [clean(line) for line in (lines[:-1] if lines[-1] == "" else lines)]
