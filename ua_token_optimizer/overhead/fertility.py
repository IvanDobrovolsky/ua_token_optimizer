"""Fertility on BrUK and Brown, each tokenizer's Cyrillic vocabulary and single-token coverage, and associations."""

import collections
import itertools
import json
import logging
import re

import numpy as np
import pandas as pd
from scipy import stats

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer import corpora, tokenizers

logger = logging.getLogger(__name__)
CYRILLIC = re.compile(r"[Ѐ-ӿ]")
UKRAINIAN_ONLY = set("іїєґІЇЄҐ")  # Ukrainian letters absent from Russian
RUSSIAN_ONLY = set("ыъёэЫЪЁЭ")  # Russian letters absent from Ukrainian
BOOTSTRAP = 10_000
ASSOCIATIONS = {
    "cyr_entries": "Cyrillic vocabulary entries",
    "cyr_share_pct": "Cyrillic share of vocabulary (%)",
    "ua_specific_entries": "Ukrainian-specific entries",
    "mean_chars_per_cyr_entry": "Mean characters per Cyrillic entry",
    "single_token_freqweighted_pct": "Frequency-weighted single-token coverage (%)",
    "top1000_single_token_pct": "Top-1000 word single-token coverage (%)",
}
Row = dict[str, float | str]


class Corpus:
    """BrUK and Brown as texts with their word counts, and BrUK's word types, most frequent first."""

    def __init__(self) -> None:
        self.texts = {"uk": corpora.bruk(), "en": corpora.brown()}
        self.words = {lang: [len(corpora.WORDS.findall(t)) for t in texts] for lang, texts in self.texts.items()}
        self.uk = "\n".join(self.texts["uk"])
        self.types = collections.Counter(w.lower() for w in corpora.LETTER_RUNS.findall(self.uk)).most_common()


def interval(tokens: list[int], words: list[int], rng: np.random.Generator) -> tuple[float, float]:
    """Return the 95% bootstrap interval of tokens per word over texts; fertility is a ratio of sums."""
    t, w = np.asarray(tokens, float), np.asarray(words, float)
    idx = rng.integers(0, len(t), size=(BOOTSTRAP, len(t)))
    r = np.sort(t[idx].sum(1) / w[idx].sum(1))
    return float(r[int(0.025 * BOOTSTRAP)]), float(r[int(0.975 * BOOTSTRAP)])


def vocabulary(tok: tokenizers.Tokenizer) -> Row:
    """Return how many vocabulary entries are Cyrillic, Ukrainian- or Russian-specific, and their mean length."""
    entries = [s for s in tokenizers.surfaces(tok) if CYRILLIC.search(s)]
    size = tokenizers.vocabulary_size(tok)
    return {
        "vocab_size": size,
        "cyr_entries": len(entries),
        "cyr_share_pct": round(100 * len(entries) / size, 2),
        "ua_specific_entries": sum(any(c in UKRAINIAN_ONLY for c in s) for s in entries),
        "ru_specific_entries": sum(any(c in RUSSIAN_ONLY for c in s) for s in entries),
        "mean_chars_per_cyr_entry": round(float(np.mean([len(CYRILLIC.findall(s)) for s in entries])), 2),
    }


def fertility(tok: tokenizers.Tokenizer, corpus: Corpus, rng: np.random.Generator) -> Row:
    """Return tokens per word in each language with its interval, their ratio, and BrUK's characters per token."""
    row: Row = {}
    counts = {lang: tokenizers.count(tok, corpus.texts[lang]) for lang in ("uk", "en")}
    per_word = {lang: sum(counts[lang]) / sum(corpus.words[lang]) for lang in counts}
    for lang in counts:
        lo, hi = interval(counts[lang], corpus.words[lang], rng)
        row |= {
            f"{lang}_fertility": round(per_word[lang], 4),
            f"{lang}_ci_lo": round(lo, 4),
            f"{lang}_ci_hi": round(hi, 4),
        }
    row["ratio"] = round(per_word["uk"] / per_word["en"], 4)
    row["uk_chars_per_token"] = round(len(corpus.uk) / sum(counts["uk"]), 3)
    row["cyr_chars_per_token"] = round(len(CYRILLIC.findall(corpus.uk)) / sum(counts["uk"]), 3)
    return row


def coverage(tok: tokenizers.Tokenizer, corpus: Corpus) -> Row:
    """Return how many BrUK word occurrences and frequent word types are one token after a space."""
    lengths = tokenizers.count(tok, [" " + w for w, _ in corpus.types])
    single = [n == 1 for n in lengths]
    total = sum(c for _, c in corpus.types)
    weighted = sum(c for (_, c), one in zip(corpus.types, single, strict=True) if one)
    return {
        "single_token_freqweighted_pct": round(100 * weighted / total, 2),
        **{f"top{n}_single_token_pct": round(100 * sum(single[:n]) / n, 1) for n in (1000, 100, 10000)},
        "single_token_types_pct": round(100 * sum(single) / len(single), 2),
        "tokens_per_word_weighted": round(
            sum(n * c for n, (_, c) in zip(lengths, corpus.types, strict=True)) / total, 3
        ),
    }


def measure(key: str, corpus: Corpus, rng: np.random.Generator) -> Row:
    """Return one tokenizer's row of the table."""
    tok = tokenizers.load(key)
    row = {"tokenizer": key, "label": ua_token_optimizer.config.TOKENIZERS[key].label}
    row |= vocabulary(tok) | fertility(tok, corpus, rng) | coverage(tok, corpus)
    logger.info(
        "%-20s Cyrillic entries %6d; tokens per word: Ukrainian %.4f, English %.4f",
        row["label"],
        row["cyr_entries"],
        row["uk_fertility"],
        row["en_fertility"],
    )
    return row


def exact_p(x: pd.Series, y: pd.Series) -> float:
    """Return the two-sided p of Spearman's rho over every ordering of y's ranks, exact where n is small."""
    rx = stats.rankdata(x) - (len(x) + 1) / 2
    orders = np.array(list(itertools.permutations(range(1, len(x) + 1))), float)
    orders -= orders.mean(axis=1, keepdims=True)
    rho = orders @ rx / (np.sqrt((orders**2).sum(axis=1)) * np.sqrt((rx**2).sum()))
    return float(np.mean(np.abs(rho) >= abs(stats.spearmanr(x, y)[0]) - 1e-12))


def holm(p: dict[str, float]) -> dict[str, float]:
    """Return Holm's step-down adjustment of a family of p-values."""
    adjusted, running = {}, 0.0
    for i, key in enumerate(sorted(p, key=p.__getitem__)):
        running = max(running, min(1.0, (len(p) - i) * p[key]))
        adjusted[key] = running
    return adjusted


def associations(table: pd.DataFrame) -> dict[str, Row]:
    """Return the Spearman and Pearson correlations of each vocabulary measure with Ukrainian fertility."""
    out = {}
    for column, name in ASSOCIATIONS.items():
        rho, p = stats.spearmanr(table[column], table.uk_fertility)
        r, pp = stats.pearsonr(table[column], table.uk_fertility)
        out[column] = {
            "name": name,
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(p),
            "pearson_r": round(float(r), 4),
            "pearson_p": float(pp),
            "n": len(table),
            "spearman_p_exact": exact_p(table[column], table.uk_fertility),
        }
    for column, p in holm({c: v["spearman_p_exact"] for c, v in out.items()}).items():
        out[column]["spearman_p_holm"] = p
    return out


def main() -> None:
    """Measure every production tokenizer on BrUK and Brown; write the table and the associations."""
    ua_token_optimizer.log.setup()
    corpus = Corpus()
    logger.info(
        "BrUK: %d texts, %d words; Brown: %d texts, %d words",
        len(corpus.texts["uk"]),
        sum(corpus.words["uk"]),
        len(corpus.texts["en"]),
        sum(corpus.words["en"]),
    )
    rng = np.random.default_rng(ua_token_optimizer.config.SEED)
    table = pd.DataFrame([measure(key, corpus, rng) for key in ua_token_optimizer.config.TOKENIZERS]).sort_values(
        "ratio"
    )
    results = ua_token_optimizer.config.RESULTS
    table.to_csv(results / "overhead_fertility.csv", index=False, lineterminator="\n")
    text = json.dumps(associations(table), indent=1, ensure_ascii=False) + "\n"
    (results / "overhead_associations.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
