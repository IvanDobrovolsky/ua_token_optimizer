"""
03 — Optimization Stage 1: Token Reduction Benchmarks
Tests optimization techniques on BrUK corpus across all tokenizers.
No API calls — pure local token counting.

Outputs:
  results/transliteration.parquet — Cyrillic vs Latin token counts
  results/filler_removal.parquet — before/after filler stripping
  results/stage1_summary.parquet — all techniques compared
"""

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ua_token_optimizer.tokenizers import REGISTRY, count_tokens, load_tokenizer, word_count_paper

DATA_DIR = Path(__file__).parent.parent / "01_tokenizer_benchmark" / "data"
RESULTS_DIR = Path(__file__).parent / "results"

# Official Ukrainian transliteration (KMU 2010, passport standard)
TRANSLIT_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "h", "ґ": "g",
    "д": "d", "е": "e", "є": "ye", "ж": "zh", "з": "z",
    "и": "y", "і": "i", "ї": "yi", "й": "i", "к": "k",
    "л": "l", "м": "m", "н": "n", "о": "o", "п": "p",
    "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
    "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ь": "", "ю": "yu", "я": "ya",
    "А": "A", "Б": "B", "В": "V", "Г": "H", "Ґ": "G",
    "Д": "D", "Е": "E", "Є": "Ye", "Ж": "Zh", "З": "Z",
    "И": "Y", "І": "I", "Ї": "Yi", "Й": "I", "К": "K",
    "Л": "L", "М": "M", "Н": "N", "О": "O", "П": "P",
    "Р": "R", "С": "S", "Т": "T", "У": "U", "Ф": "F",
    "Х": "Kh", "Ц": "Ts", "Ч": "Ch", "Ш": "Sh", "Щ": "Shch",
    "Ь": "", "Ю": "Yu", "Я": "Ya",
}

# Common Ukrainian filler words/phrases to remove
FILLERS = [
    "будь ласка", "підкажіть будь ласка", "підкажіть",
    "чи можливо", "чи можете", "чи можна",
    "скажіть будь ласка", "скажіть",
    "я хотів би", "я хотіла б", "я б хотів", "я б хотіла",
    "мені потрібно дізнатися", "мені цікаво",
    "допоможіть розібратися", "допоможіть",
    "порадьте", "порадьте будь ласка",
    "якщо можна", "якщо не важко",
    "дуже дякую", "заздалегідь дякую", "дякую",
    "добрий день", "доброго дня", "вітаю",
    "вибачте за турботу", "вибачте",
    "прошу", "будь ласка допоможіть",
]


def transliterate(text: str) -> str:
    """Convert Ukrainian Cyrillic to Latin using official KMU 2010 rules."""
    result = []
    for char in text:
        result.append(TRANSLIT_MAP.get(char, char))
    return "".join(result)


def remove_fillers(text: str) -> str:
    """Remove common Ukrainian filler words and phrases."""
    result = text
    for filler in sorted(FILLERS, key=len, reverse=True):
        result = re.sub(re.escape(filler), "", result, flags=re.IGNORECASE)
    # Clean up double spaces
    result = re.sub(r"\s{2,}", " ", result).strip()
    # Clean up orphaned punctuation
    result = re.sub(r"\s+([,.])", r"\1", result)
    return result


def load_corpus() -> str:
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
    return "\n".join(texts)


def load_rag_queries() -> list[str]:
    """Load Ukrainian query texts from RAG study."""
    queries_path = Path(__file__).parent.parent / "02_rag_cost_study" / "data" / "queries.parquet"
    if queries_path.exists():
        df = pd.read_parquet(queries_path)
        return df["text_uk"].tolist()
    return []


def benchmark_technique(name: str, original: str, transformed: str, tokenizers: dict) -> list[dict]:
    """Count tokens before/after for all tokenizers."""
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
            "original_chars": len(original),
            "optimized_chars": len(transformed),
        })
    return rows


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("03 — Optimization Stage 1: Token Reduction")
    print("=" * 60)

    corpus = load_corpus()
    words = word_count_paper(corpus)
    print(f"BrUK corpus: {len(corpus):,} chars, {words:,} words")

    # Load tokenizers
    print("\nLoading tokenizers...")
    tokenizers = {}
    for key, cfg in REGISTRY.items():
        try:
            tokenizers[key] = load_tokenizer(key)
            print(f"  {cfg['label']} OK")
        except Exception as e:
            print(f"  {cfg['label']} SKIPPED: {str(e)[:50]}")

    all_rows = []

    # === TECHNIQUE 1: Transliteration ===
    print("\n--- Transliteration (Cyrillic → Latin) ---")
    transliterated = transliterate(corpus)
    print(f"  Original: {len(corpus):,} chars")
    print(f"  Transliterated: {len(transliterated):,} chars")

    translit_rows = benchmark_technique("transliteration", corpus, transliterated, tokenizers)
    all_rows.extend(translit_rows)

    print(f"\n  {'Tokenizer':<22} {'Original':>10} {'Translit':>10} {'Change':>8} {'%':>7}")
    print("  " + "-" * 60)
    for r in translit_rows:
        sign = "+" if r["reduction"] < 0 else "-"
        print(f"  {r['label']:<22} {r['original_tokens']:>10,} {r['optimized_tokens']:>10,} {sign}{abs(r['reduction']):>7,} {r['reduction_pct']:>6.1f}%")

    pd.DataFrame(translit_rows).to_parquet(RESULTS_DIR / "transliteration.parquet", index=False)

    # === TECHNIQUE 2: Filler Removal ===
    print("\n--- Filler Word Removal ---")
    defillered = remove_fillers(corpus)
    chars_removed = len(corpus) - len(defillered)
    print(f"  Chars removed: {chars_removed:,} ({chars_removed/len(corpus)*100:.2f}%)")

    filler_rows = benchmark_technique("filler_removal", corpus, defillered, tokenizers)
    all_rows.extend(filler_rows)

    print(f"\n  {'Tokenizer':<22} {'Original':>10} {'Cleaned':>10} {'Saved':>8} {'%':>7}")
    print("  " + "-" * 60)
    for r in filler_rows:
        print(f"  {r['label']:<22} {r['original_tokens']:>10,} {r['optimized_tokens']:>10,} {r['reduction']:>8,} {r['reduction_pct']:>6.1f}%")

    pd.DataFrame(filler_rows).to_parquet(RESULTS_DIR / "filler_removal.parquet", index=False)

    # === TECHNIQUE 3: Transliteration on RAG queries ===
    print("\n--- Transliteration on RAG Queries ---")
    rag_queries = load_rag_queries()
    if rag_queries:
        rag_text = "\n".join(rag_queries)
        rag_translit = transliterate(rag_text)
        rag_rows = benchmark_technique("transliteration_rag", rag_text, rag_translit, tokenizers)
        all_rows.extend(rag_rows)

        print(f"\n  {'Tokenizer':<22} {'Original':>10} {'Translit':>10} {'Change':>8} {'%':>7}")
        print("  " + "-" * 60)
        for r in rag_rows:
            sign = "+" if r["reduction"] < 0 else "-"
            print(f"  {r['label']:<22} {r['original_tokens']:>10,} {r['optimized_tokens']:>10,} {sign}{abs(r['reduction']):>7,} {r['reduction_pct']:>6.1f}%")

    # === Summary ===
    df_all = pd.DataFrame(all_rows)
    df_all.to_parquet(RESULTS_DIR / "stage1_summary.parquet", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'stage1_summary.parquet'} ({len(df_all)} rows)")


if __name__ == "__main__":
    main()
