"""
01 — Tokenizer Benchmark
Replicates Maksymenko & Turuta (2025) on the BrUK corpus and extends to 2026 models.

Outputs:
  results/fertility.parquet — tokens per word for each tokenizer
  results/vocab_analysis.parquet — Cyrillic vocabulary coverage per tokenizer
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ua_token_optimizer.tokenizers import (
    REGISTRY,
    analyze_vocab,
    count_tokens,
    load_tokenizer,
    word_count_paper,
)

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"


def load_bruk_corpus() -> str:
    """Load all texts from BrUK corpus (good + so-so + bad)."""
    bruk_path = DATA_DIR / "bruk" / "data"
    if not bruk_path.exists():
        print("BrUK corpus not found. Run: make download-corpora")
        sys.exit(1)

    texts = []
    for folder in ["good", "so-so", "bad"]:
        folder_path = bruk_path / folder
        if folder_path.exists():
            for f in sorted(folder_path.glob("*.txt")):
                texts.append(f.read_text(encoding="utf-8", errors="ignore"))

    full_text = "\n".join(texts)
    print(f"BrUK corpus: {len(texts)} texts, {len(full_text):,} chars")
    return full_text


def run_fertility(corpus: str) -> pd.DataFrame:
    """Compute fertility (tokens per word) for each tokenizer."""
    words = word_count_paper(corpus)
    chars = len(corpus)
    print(f"Words (paper method): {words:,}")

    rows = []
    for key, cfg in REGISTRY.items():
        print(f"  Counting {cfg['label']}...", end=" ", flush=True)
        tok = load_tokenizer(key)
        tokens = count_tokens(tok, corpus)
        fertility = tokens / words
        cpt = chars / tokens
        print(f"{tokens:,} tokens, {fertility:.2f} tok/word")

        rows.append({
            "tokenizer": key,
            "label": cfg["label"],
            "total_tokens": tokens,
            "total_words": words,
            "total_chars": chars,
            "fertility": round(fertility, 3),
            "chars_per_token": round(cpt, 2),
        })

    return pd.DataFrame(rows)


def run_vocab_analysis() -> pd.DataFrame:
    """Analyze Cyrillic vocabulary coverage per tokenizer."""
    rows = []
    for key, cfg in REGISTRY.items():
        print(f"  Analyzing {cfg['label']}...", end=" ", flush=True)
        tok = load_tokenizer(key)
        stats = analyze_vocab(tok, key)
        print(f"{stats.cyrillic_count:,} Cyrillic tokens, CPT={stats.mean_cpt:.1f}")

        rows.append({
            "tokenizer": key,
            "label": cfg["label"],
            "vocab_size": stats.total,
            "cyrillic_tokens": stats.cyrillic_count,
            "mean_cpt": round(stats.mean_cpt, 1),
            "median_cpt": stats.median_cpt,
            "mean_bpt": round(stats.mean_bpt, 1),
        })

    return pd.DataFrame(rows)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("01 — Tokenizer Benchmark (BrUK corpus)")
    print("=" * 60)

    corpus = load_bruk_corpus()

    print("\n--- Fertility ---")
    df_fert = run_fertility(corpus)
    df_fert.to_parquet(RESULTS_DIR / "fertility.parquet", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'fertility.parquet'}")
    print(df_fert.to_string(index=False))

    print("\n--- Vocabulary Analysis ---")
    df_vocab = run_vocab_analysis()
    df_vocab.to_parquet(RESULTS_DIR / "vocab_analysis.parquet", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'vocab_analysis.parquet'}")
    print(df_vocab.to_string(index=False))


if __name__ == "__main__":
    main()
