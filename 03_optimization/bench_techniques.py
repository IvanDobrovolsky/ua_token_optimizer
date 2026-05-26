"""
Comprehensive benchmark of all optimization techniques across all tokenizers.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ua_token_optimizer.tokenizers import REGISTRY, count_tokens, load_tokenizer

from techniques import (
    apply_abbreviation_contraction,
    apply_compound_splitting,
    apply_numeral_optimization,
    analyze_morphological_savings,
)

RESULTS_DIR = Path(__file__).parent / "results"


def load_corpus() -> str:
    bruk_path = Path("01_tokenizer_benchmark/data/bruk/data")
    texts = []
    for folder in ["good", "so-so", "bad"]:
        folder_path = bruk_path / folder
        if folder_path.exists():
            for f in sorted(folder_path.glob("*.txt")):
                texts.append(f.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(texts)


def bench_text_transform(name: str, original: str, transformed: str, tokenizers: dict) -> list[dict]:
    rows = []
    for key, tok in tokenizers.items():
        orig_tokens = count_tokens(tok, original)
        trans_tokens = count_tokens(tok, transformed)
        reduction = orig_tokens - trans_tokens
        pct = (reduction / orig_tokens * 100) if orig_tokens else 0
        rows.append({
            "technique": name,
            "tokenizer": key,
            "label": REGISTRY[key]["label"],
            "original_tokens": orig_tokens,
            "optimized_tokens": trans_tokens,
            "reduction": reduction,
            "reduction_pct": round(pct, 2),
        })
    return rows


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("03 — Comprehensive Technique Benchmark")
    print("=" * 60)

    corpus = load_corpus()
    print(f"Corpus: {len(corpus):,} chars")

    # Load tokenizers
    print("\nLoading tokenizers...")
    tokenizers = {}
    for key, cfg in REGISTRY.items():
        try:
            tokenizers[key] = load_tokenizer(key)
            print(f"  {cfg['label']} OK")
        except Exception as e:
            print(f"  {cfg['label']} SKIP: {str(e)[:40]}")

    all_rows = []

    # === 1. Numeral optimization ===
    print("\n--- 1. Numeral Optimization (spelled-out → digits) ---")
    numeralized = apply_numeral_optimization(corpus)
    chars_changed = len(corpus) - len(numeralized)
    print(f"  Chars changed: {chars_changed:,}")
    rows = bench_text_transform("numeral_optimization", corpus, numeralized, tokenizers)
    all_rows.extend(rows)
    for r in rows:
        print(f"  {r['label']:<22} {r['reduction']:>+8,} ({r['reduction_pct']:>+6.2f}%)")

    # === 2. Abbreviation contraction ===
    print("\n--- 2. Abbreviation Contraction (long form → short) ---")
    abbreviated = apply_abbreviation_contraction(corpus)
    chars_changed = len(corpus) - len(abbreviated)
    print(f"  Chars changed: {chars_changed:,}")
    rows = bench_text_transform("abbreviation_contraction", corpus, abbreviated, tokenizers)
    all_rows.extend(rows)
    for r in rows:
        print(f"  {r['label']:<22} {r['reduction']:>+8,} ({r['reduction_pct']:>+6.2f}%)")

    # === 3. Compound splitting ===
    print("\n--- 3. Compound Splitting ---")
    split = apply_compound_splitting(corpus)
    chars_changed = len(split) - len(corpus)
    print(f"  Chars changed: {chars_changed:+,}")
    rows = bench_text_transform("compound_splitting", corpus, split, tokenizers)
    all_rows.extend(rows)
    for r in rows:
        print(f"  {r['label']:<22} {r['reduction']:>+8,} ({r['reduction_pct']:>+6.2f}%)")

    # === 4. Morphological normalization (ceiling analysis on o200k) ===
    print("\n--- 4. Morphological Normalization (ceiling, o200k only) ---")
    tok_o200k = tokenizers.get("o200k_base")
    if tok_o200k:
        def count_o200k(text):
            return count_tokens(tok_o200k, text)

        morph_result = analyze_morphological_savings(corpus, count_o200k, min_freq=5)
        print(f"  Analyzed words: {len(morph_result['candidates']):,} with savings")
        print(f"  Original tokens: {morph_result['total_original']:,}")
        print(f"  Cheapest forms:  {morph_result['total_cheapest']:,}")
        print(f"  Ceiling saving:  {morph_result['total_saving']:,} ({morph_result['reduction_pct']:.1f}%)")
        print(f"\n  Top 20 morphological optimization candidates:")
        print(f"  {'Word':<22} {'Freq':>6} {'Tok':>4} → {'Cheapest form':<22} {'Tok':>4} {'Save':>5} {'Total':>7}")
        print("  " + "-" * 80)
        for c in morph_result["candidates"][:20]:
            print(f"  {c['word']:<22} {c['freq']:>6} {c['orig_tokens']:>4} → {c['cheapest_form']:<22} {c['cheapest_tokens']:>4} {c['saving_per_word']:>5} {c['total_saving']:>7}")

        all_rows.append({
            "technique": "morphological_normalization",
            "tokenizer": "o200k_base",
            "label": "GPT-4o/5.4",
            "original_tokens": morph_result["total_original"],
            "optimized_tokens": morph_result["total_cheapest"],
            "reduction": morph_result["total_saving"],
            "reduction_pct": round(morph_result["reduction_pct"], 2),
        })

        # Save morphological candidates
        pd.DataFrame(morph_result["candidates"]).to_parquet(
            RESULTS_DIR / "morphological_candidates.parquet", index=False
        )

    # === 5. All combined ===
    print("\n--- 5. All Techniques Combined (numeral + abbreviation + compound) ---")
    combined = apply_numeral_optimization(corpus)
    combined = apply_abbreviation_contraction(combined)
    combined = apply_compound_splitting(combined)
    rows = bench_text_transform("all_combined", corpus, combined, tokenizers)
    all_rows.extend(rows)
    for r in rows:
        print(f"  {r['label']:<22} {r['reduction']:>+8,} ({r['reduction_pct']:>+6.2f}%)")

    # Save everything
    df = pd.DataFrame(all_rows)
    df.to_parquet(RESULTS_DIR / "techniques_benchmark.parquet", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'techniques_benchmark.parquet'} ({len(df)} rows)")

    # Summary table
    print("\n" + "=" * 60)
    print("SUMMARY: Token reduction by technique (o200k)")
    print("=" * 60)
    o200k_rows = df[df["tokenizer"] == "o200k_base"]
    if not o200k_rows.empty:
        print(o200k_rows[["technique", "original_tokens", "optimized_tokens", "reduction", "reduction_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
