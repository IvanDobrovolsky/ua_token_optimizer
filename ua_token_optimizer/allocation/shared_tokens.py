"""Which of a multilingual tokenizer's Ukrainian tokens it also uses for Russian, Bulgarian or English text."""

import collections
import logging

import pandas as pd
from tokenizers import Tokenizer

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer import tokenizers
from ua_token_optimizer.allocation import config, train

logger = logging.getLogger(__name__)
KINDS = ("ukrainian_only", "shared_with_ru", "shared_with_bg", "cyrillic_common", "script_neutral")


def ids(tok: Tokenizer, text: str, chunk: int = 200_000) -> list[int]:
    """Return the token ids of a long text encoded in chunks."""
    return [
        i for part in tokenizers.encode(tok, [text[j : j + chunk] for j in range(0, len(text), chunk)]) for i in part
    ]


def kind(token: int, used: dict[str, set[int]]) -> str:
    """Return where else a Ukrainian token occurs: English text, both Russian and Bulgarian, one of them, or nowhere."""
    if token in used["en"]:
        return "script_neutral"
    if token in used["ru"] and token in used["bg"]:
        return "cyrillic_common"
    if token in used["ru"]:
        return "shared_with_ru"
    return "shared_with_bg" if token in used["bg"] else "ukrainian_only"


def measure(key: str, texts: dict[str, str]) -> dict[str, float | str]:
    """Return one tokenizer's share of Ukrainian tokens of each kind and how much of its vocabulary Ukrainian uses."""
    tok = Tokenizer.from_file(str(config.TOKENIZERS / "multilingual" / f"{key}.json"))
    uk = ids(tok, texts["uk"])
    used = {lang: set(ids(tok, texts[lang])) for lang in ("ru", "bg", "en")}
    kinds = collections.Counter(kind(t, used) for t in uk)
    row: dict[str, float | str] = {
        "tokenizer": key,
        "uk_tokens": len(uk),
        "uk_bytes_per_token": round(len(texts["uk"].encode()) / len(uk), 4),
    }
    row |= {f"{k}_pct": round(100 * kinds[k] / len(uk), 2) for k in KINDS}
    row |= {
        "distinct_uk_types": len(set(uk)),
        "vocab": tok.get_vocab_size(),
        "uk_vocab_use_pct": round(100 * len(set(uk)) / tok.get_vocab_size(), 2),
    }
    logger.info(
        "%-16s Ukrainian-only %.1f%%, shared with Russian %.1f%%",
        key,
        row["ukrainian_only_pct"],
        row["shared_with_ru_pct"],
    )
    return row


def main() -> None:
    """Decompose the Ukrainian tokens of every multilingual condition."""
    ua_token_optimizer.log.setup()
    chars = config.EVALUATION_MB["shared"] * 1024**2
    texts = {
        lang: train.held_out("multilingual", lang).read_text(encoding="utf-8", errors="ignore")[:chars]
        for lang in ("uk", "ru", "bg", "en")
    }
    rows = [measure(key, texts) for key in sorted(config.CONDITIONS["multilingual"])]
    out = ua_token_optimizer.config.RESULTS / "allocation_shared_tokens.csv"
    pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
