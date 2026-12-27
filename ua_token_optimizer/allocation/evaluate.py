"""Bytes and characters per token and fertility of the bilingual and production tokenizers on held-out text."""

import logging

import pandas as pd
from tokenizers import Tokenizer

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer import corpora, tokenizers
from ua_token_optimizer.allocation import config, train

logger = logging.getLogger(__name__)
PAIRS = {"fineweb": ("fineweb_uk", "fineweb_en"), "bruk_brown": ("bruk_uk", "brown_en")}  # Ukrainian, English
ISOLATED_WORDS = 20_000  # the first words of each test set, encoded one by one


def test_sets() -> dict[str, str]:
    """Return the held-out FineWeb texts in each language, BrUK and Brown."""
    chars = config.EVALUATION_MB["bilingual"] * 1024**2
    sets = {
        f"fineweb_{lang}": train.held_out("bilingual", lang).read_text(encoding="utf-8", errors="ignore")[:chars]
        for lang in ("uk", "en")
    }
    return sets | {"bruk_uk": "\n".join(corpora.bruk()), "brown_en": " ".join(corpora.brown_sentences())}


def measure(label: str, tok: tokenizers.Tokenizer, sets: dict[str, str]) -> dict[str, float | str]:
    """Return one tokenizer's metrics on every test set and the Ukrainian against English ratios."""
    row: dict[str, float | str] = {"tokenizer": label, "vocab": tokenizers.vocabulary_size(tok)}
    for name, text in sets.items():
        n = tokenizers.count_long(tok, text)
        words = corpora.WORDS.findall(text)
        row[f"{name}__bytes_per_token"] = round(len(text.encode()) / n, 3)
        row[f"{name}__chars_per_token"] = round(len(text) / n, 3)
        row[f"{name}__fertility_text"] = round(n / len(words), 4)
        isolated = tokenizers.count(tok, [w for w in words if w.strip()][:ISOLATED_WORDS])
        row[f"{name}__fertility_word"] = round(sum(isolated) / len(isolated), 4)
    for protocol in ("fertility_text", "fertility_word", "bytes_per_token"):
        for pair, (uk, en) in PAIRS.items():
            row[f"ratio_{pair}__{protocol}"] = round(row[f"{uk}__{protocol}"] / row[f"{en}__{protocol}"], 4)
    logger.info(
        "%-28s Ukrainian/English tokens per word %.3f (FineWeb), %.3f (BrUK/Brown)",
        label,
        row["ratio_fineweb__fertility_text"],
        row["ratio_bruk_brown__fertility_text"],
    )
    return row


def main() -> None:
    """Evaluate every bilingual condition, then every production tokenizer."""
    ua_token_optimizer.log.setup()
    sets = test_sets()
    rows = [
        measure(f"ours:{key}", Tokenizer.from_file(str(config.TOKENIZERS / "bilingual" / f"{key}.json")), sets)
        for key in sorted(config.CONDITIONS["bilingual"])
    ]
    rows += [
        measure(pin.label, tokenizers.load(key), sets) for key, pin in ua_token_optimizer.config.TOKENIZERS.items()
    ]
    out = ua_token_optimizer.config.RESULTS / "allocation_bilingual.csv"
    pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
