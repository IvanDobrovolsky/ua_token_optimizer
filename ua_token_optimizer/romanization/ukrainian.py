"""Tokens of BrUK's Ukrainian running text in Cyrillic and in the three official Latin transliterations."""

import logging

import numpy as np
import pandas as pd

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer import corpora, tokenizers
from ua_token_optimizer.romanization import config, languages, transliteration

logger = logging.getLogger(__name__)


def count(texts: list[str], versions: tuple[str, ...]) -> dict[tuple[str, str], np.ndarray]:
    """Return every text's tokens per tokenizer, in Cyrillic (the source) and in each transliteration."""
    latin = {v: [transliteration.SYSTEMS[v](t) for t in texts] for v in versions}
    logger.info("BrUK: %d texts transliterated", len(texts))
    counts = {}
    for k in ua_token_optimizer.config.TOKENIZERS:
        tok = tokenizers.load(k)
        counts[(k, "source")] = np.array(tokenizers.count(tok, texts))
        for v in versions:
            counts[(k, v)] = np.array(tokenizers.count(tok, latin[v]))
        logger.info("%-12s Cyrillic %d tokens", k, counts[(k, "source")].sum())
    return counts


def changes(counts: dict[tuple[str, str], np.ndarray], versions: tuple[str, ...]) -> list[dict[str, float | str]]:
    """Return each transliteration's change in tokens with its interval, one resampling of the texts per tokenizer."""
    rng = np.random.default_rng(ua_token_optimizer.config.SEED)
    rows = []
    for k in sorted(ua_token_optimizer.config.TOKENIZERS):
        cyrillic = counts[(k, "source")]
        idx = rng.integers(0, len(cyrillic), (config.BOOTSTRAP, len(cyrillic)))
        for v in versions:
            pct, lo, hi = languages.change(counts[(k, v)], cyrillic, idx)
            rows.append(
                {
                    "tokenizer": k,
                    "label": ua_token_optimizer.config.TOKENIZERS[k].label,
                    "version": v,
                    "cyrillic_tokens": int(cyrillic.sum()),
                    "latin_tokens": int(counts[(k, v)].sum()),
                    "latin_vs_cyrillic_pct": pct,
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
    return rows


def main() -> None:
    """Count every BrUK text in each script with every tokenizer; write the counts and the changes."""
    ua_token_optimizer.log.setup()
    versions = config.LANGUAGES["uk"].versions
    counts = count(corpora.bruk(tuple(sorted(corpora.TIERS))), versions)  # every text in path order
    runs = ua_token_optimizer.config.RUNS / "romanization"
    runs.mkdir(parents=True, exist_ok=True)
    long = [(k, v, i, int(n)) for (k, v), values in counts.items() for i, n in enumerate(values)]
    pd.DataFrame(long, columns=["tokenizer", "version", "text", "tokens"]).to_parquet(runs / "ukrainian_counts.parquet")
    out = ua_token_optimizer.config.RESULTS / "romanization_ukrainian.csv"
    pd.DataFrame(changes(counts, versions)).to_csv(out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
