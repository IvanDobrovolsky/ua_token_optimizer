"""Tokens of FLORES-200 in Cyrillic and in Latin for nine languages, and the Slavic languages' single-token coverage."""

import collections
import logging
import re

import numpy as np
import pandas as pd

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer import corpora, tokenizers
from ua_token_optimizer.romanization import config, transliteration

logger = logging.getLogger(__name__)
LETTERS = {  # the letters each target script must not keep from the source script
    "Latin": re.compile(r"[\u0400-\u04FF\u0500-\u052F]"),
    "Cyrillic": re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]"),
}
Texts = dict[tuple[str, str, str], list[str]]  # (split, language or reference, version) to sentences


def other(script: str) -> str:
    """Return the script a transliteration from `script` writes."""
    return "Latin" if script == "Cyrillic" else "Cyrillic"


def texts() -> tuple[Texts, list[dict]]:
    """Return every split of every language in its source script and each transliteration, and the leftover letters."""
    out: Texts = {}
    leftover = []
    for split in config.SPLITS:
        for lang, spec in config.LANGUAGES.items():
            source = corpora.flores(spec.flores, split)
            out[(split, lang, "source")] = source
            for version in spec.versions:
                converted = [transliteration.SYSTEMS[version](s) for s in source]
                out[(split, lang, version)] = converted
                left = sum(len(LETTERS[other(spec.script)].findall(s)) for s in converted)
                letters = sum(c.isalpha() for s in converted for c in s)
                leftover.append(
                    {
                        "split": split,
                        "lang": lang,
                        "version": version,
                        "target_script": other(spec.script),
                        "leftover_letters": left,
                        "letters": letters,
                        "leftover_pct": round(100 * left / letters, 4),
                    }
                )
        for code in config.REFERENCES:
            out[(split, code, "source")] = corpora.flores(code, split)
        if len({len(v) for (s, _, _), v in out.items() if s == split}) != 1:
            raise ValueError(f"the FLORES {split} files do not have the same number of sentences")
    return out, leftover


def change(latin: np.ndarray, cyrillic: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    """Return how much more Latin costs than Cyrillic, in percent, with its 95% bootstrap interval over units."""
    pct = 100 * (latin.sum() / cyrillic.sum() - 1)
    lo, hi = np.percentile(100 * (latin[idx].sum(1) / cyrillic[idx].sum(1) - 1), [2.5, 97.5])
    return round(float(pct), 2), round(float(lo), 2), round(float(hi), 2)


def summary(counts: dict[tuple[str, str, str, str], np.ndarray]) -> pd.DataFrame:
    """Return each language, version and tokenizer's Latin against Cyrillic cost and its parity with English."""
    rng = np.random.default_rng(ua_token_optimizer.config.SEED)
    rows = []
    for split in config.SPLITS:
        n = len(counts[(split, "eng_Latn", "source", "o200k_base")])
        idx = rng.integers(0, n, (config.BOOTSTRAP, n))
        english = {k: counts[(split, "eng_Latn", "source", k)].sum() for k in ua_token_optimizer.config.TOKENIZERS}
        for lang, spec in config.LANGUAGES.items():
            for k in ua_token_optimizer.config.TOKENIZERS:
                source = counts[(split, lang, "source", k)]
                for version in spec.versions:
                    converted = counts[(split, lang, version, k)]
                    latin, cyrillic = (converted, source) if spec.script == "Cyrillic" else (source, converted)
                    pct, lo, hi = change(latin, cyrillic, idx)
                    rows.append(
                        {
                            "split": split,
                            "lang": lang,
                            "version": version,
                            "tokenizer": k,
                            "cyrillic_tokens": int(cyrillic.sum()),
                            "latin_tokens": int(latin.sum()),
                            "latin_vs_cyrillic_pct": pct,
                            "ci_lo": lo,
                            "ci_hi": hi,
                            "cheaper": "Latin" if pct < 0 else "Cyrillic",
                            "parity_cyrillic": round(cyrillic.sum() / english[k], 4),
                            "parity_latin": round(latin.sum() / english[k], 4),
                        }
                    )
        for code in config.REFERENCES[1:]:
            for k in ua_token_optimizer.config.TOKENIZERS:
                parity = round(counts[(split, code, "source", k)].sum() / english[k], 4)
                rows.append({"split": split, "lang": code, "version": "source", "tokenizer": k, "parity_latin": parity})
    return pd.DataFrame(rows)


def coverage(tok: tokenizers.Tokenizer, key: str, all_texts: Texts) -> list[dict]:
    """Return the share of each Slavic language's FLORES word occurrences that are one token after a space."""
    rows = []
    for lang in config.SLAVIC:
        sentences = [s for split in config.SPLITS for s in all_texts[(split, lang, "source")]]
        freq = collections.Counter(w.lower() for s in sentences for w in corpora.LETTER_RUNS.findall(s))
        words = list(freq)
        lengths = tokenizers.count(tok, [" " + w for w in words])
        single = sum(freq[w] for w, n in zip(words, lengths, strict=True) if n == 1)
        rows.append({"lang": lang, "tokenizer": key, "single_token_pct": round(100 * single / freq.total(), 2)})
    return rows


def main() -> None:
    """Count every version with every tokenizer; write the counts, summary, coverage and leftover letters."""
    ua_token_optimizer.log.setup()
    all_texts, leftover = texts()
    for row in leftover:
        logger.info("%(split)-7s %(lang)s %(version)-17s leftover %(leftover_letters)d of %(letters)d letters", row)
    counts, cover = {}, []
    for k in ua_token_optimizer.config.TOKENIZERS:
        tok = tokenizers.load(k)
        counts |= {(*key, k): np.array(tokenizers.count(tok, sentences)) for key, sentences in all_texts.items()}
        cover += coverage(tok, k, all_texts)
        logger.info("%s counted", k)
    runs = ua_token_optimizer.config.RUNS / "romanization"
    runs.mkdir(parents=True, exist_ok=True)
    long = [(*key, i, int(n)) for key, values in counts.items() for i, n in enumerate(values)]
    columns = ["split", "lang", "version", "tokenizer", "sentence", "tokens"]
    pd.DataFrame(long, columns=columns).to_parquet(runs / "language_counts.parquet", index=False)
    results = ua_token_optimizer.config.RESULTS
    summary(counts).to_csv(results / "romanization_languages.csv", index=False, lineterminator="\n")
    pd.DataFrame(cover).to_csv(results / "romanization_coverage.csv", index=False, lineterminator="\n")
    pd.DataFrame(leftover).to_csv(results / "romanization_leftover.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
