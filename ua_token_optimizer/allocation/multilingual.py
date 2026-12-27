"""Bytes per token of the multilingual and production tokenizers in each of ten languages, and their parity."""

import logging

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer import tokenizers
from ua_token_optimizer.allocation import config, train

logger = logging.getLogger(__name__)
BLOCKS = 200  # contiguous blocks of held-out text the bootstrap resamples
BOOTSTRAP = 200


def bytes_per_token(text: str, tok: tokenizers.Tokenizer, rng: np.random.Generator) -> tuple[float, float, float]:
    """Return bytes per token of a text with its 95% bootstrap interval over contiguous blocks."""
    step = max(1, len(text) // BLOCKS)
    blocks = [text[i : i + step] for i in range(0, len(text) - step, step)][:BLOCKS]
    b = np.array([len(c.encode()) for c in blocks], float)
    t = np.array(tokenizers.count(tok, blocks), float)
    idx = rng.integers(0, len(b), size=(BOOTSTRAP, len(b)))
    r = np.sort(b[idx].sum(1) / t[idx].sum(1))
    return b.sum() / t.sum(), r[int(0.025 * BOOTSTRAP)], r[int(0.975 * BOOTSTRAP)]


def measure(
    label: str, tok: tokenizers.Tokenizer, texts: dict[str, str], rng: np.random.Generator
) -> dict[str, float | str]:
    """Return one tokenizer's bytes per token per language, worst-to-best cost ratio, Gini and Ukrainian's rank."""
    row: dict[str, float | str] = {"tokenizer": label, "vocab": tokenizers.vocabulary_size(tok)}
    for lang, text in texts.items():
        m, lo, hi = bytes_per_token(text, tok, rng)
        row |= {f"{lang}_bpt": round(m, 4), f"{lang}_lo": round(lo, 4), f"{lang}_hi": round(hi, 4)}
    v = np.array([row[f"{lang}_bpt"] for lang in texts])
    cost = np.sort(1 / v)
    n = len(cost)
    row["parity_ratio"] = round(float(cost.max() / cost.min()), 4)
    row["gini"] = round(float((2 * np.arange(1, n + 1) - n - 1) @ cost / (n * cost.sum())), 4)
    row["uk_rank"] = int(np.argsort(-v).tolist().index(list(texts).index("uk")) + 1)
    logger.info(
        "%-22s uk %.2f ru %.2f en %.2f zh %.2f bytes per token, parity %.2f",
        label,
        row["uk_bpt"],
        row["ru_bpt"],
        row["en_bpt"],
        row["zh_bpt"],
        row["parity_ratio"],
    )
    return row


def main() -> None:
    """Evaluate every multilingual condition, then the production tokenizers, on each language's held-out text."""
    ua_token_optimizer.log.setup()
    chars = config.EVALUATION_MB["multilingual"] * 1024**2
    texts = {
        lang: train.held_out("multilingual", lang).read_text(encoding="utf-8", errors="ignore")[:chars]
        for lang in config.CORPORA["multilingual"].languages
    }
    rng = np.random.default_rng(ua_token_optimizer.config.SEED)
    rows = [
        measure(key, Tokenizer.from_file(str(config.TOKENIZERS / "multilingual" / f"{key}.json")), texts, rng)
        for key in sorted(config.CONDITIONS["multilingual"])
    ]
    rows += [
        measure(ua_token_optimizer.config.TOKENIZERS[key].label, tokenizers.load(key), texts, rng)
        for key in config.PRODUCTION
    ]
    out = ua_token_optimizer.config.RESULTS / "allocation_multilingual.csv"
    pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
