"""
Test queries for e-commerce RAG benchmark.
Each query has: Ukrainian, English, transliteration (KMU 55) variants.
Expected answers are derived deterministically from the API data.

Query types:
1. Price lookup — exact factual answer
2. Top-N by rating — ranked list from data
3. Comparison — multiple products side by side
4. Specs lookup — specific attribute value
5. Budget filter — products within price range
"""

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"


def transliterate_kmu55(text: str) -> str:
    """Ukrainian → Latin (KMU 55 / passport standard)."""
    table = {
        "а": "a", "б": "b", "в": "v", "г": "h", "ґ": "g", "д": "d",
        "е": "e", "є": "ye", "ж": "zh", "з": "z", "и": "y", "і": "i",
        "ї": "yi", "й": "i", "к": "k", "л": "l", "м": "m", "н": "n",
        "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
        "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
        "ь": "", "ю": "yu", "я": "ya",
    }
    result = []
    for ch in text:
        lower = ch.lower()
        if lower in table:
            mapped = table[lower]
            result.append(mapped.upper() if ch.isupper() else mapped)
        else:
            result.append(ch)
    return "".join(result)


def build_queries(kb: pd.DataFrame) -> list[dict]:
    """Generate deterministic queries with expected answers from KB data."""
    queries = []

    # --- Type 1: Price lookup ---
    for _, row in kb[kb["reviews"] > 100].head(10).iterrows():
        queries.append({
            "type": "price_lookup",
            "category": row["category"],
            "uk": f"Скільки коштує {row['title']}?",
            "en": f"How much does {row['title']} cost?",
            "expected_answer": f"{row['price']} грн",
            "product_id": row["id"],
        })

    # --- Type 2: Top-N by rating ---
    for cat in kb["category"].unique():
        cat_df = kb[(kb["category"] == cat) & (kb["reviews"] > 20)].nlargest(3, "rating")
        if len(cat_df) < 3:
            continue
        top3 = cat_df[["title", "rating", "reviews", "price"]].to_dict("records")
        queries.append({
            "type": "top_n_rating",
            "category": cat,
            "uk": f"Які 3 найкращі товари в категорії {cat} за відгуками покупців?",
            "en": f"What are the top 3 best-rated products in {cat} category based on customer reviews?",
            "expected_answer": top3,
        })

    # --- Type 3: Budget filter ---
    for cat in kb["category"].unique():
        budget = 10000
        affordable = kb[(kb["category"] == cat) & (kb["price"] <= budget) & (kb["reviews"] > 10)]
        if len(affordable) < 3:
            continue
        best = affordable.nlargest(3, "rating")[["title", "price", "rating"]].to_dict("records")
        queries.append({
            "type": "budget_filter",
            "category": cat,
            "uk": f"Порекомендуй товар в категорії {cat} до {budget} грн з хорошими відгуками",
            "en": f"Recommend a product in {cat} category under {budget} UAH with good reviews",
            "expected_answer": best,
        })

    # --- Type 4: Comparison ---
    for cat in kb["category"].unique():
        cat_df = kb[(kb["category"] == cat) & (kb["reviews"] > 50)]
        if len(cat_df) < 2:
            continue
        p1, p2 = cat_df.iloc[0], cat_df.iloc[1]
        queries.append({
            "type": "comparison",
            "category": cat,
            "uk": f"Порівняй {p1['title']} та {p2['title']} — що краще за відгуками?",
            "en": f"Compare {p1['title']} and {p2['title']} — which is better rated?",
            "expected_answer": {
                "product_1": {"title": p1["title"], "rating": p1["rating"], "reviews": p1["reviews"], "price": p1["price"]},
                "product_2": {"title": p2["title"], "rating": p2["rating"], "reviews": p2["reviews"], "price": p2["price"]},
                "winner": p1["title"] if p1["rating"] >= p2["rating"] else p2["title"],
            },
        })

    # --- Type 5: Specs lookup ---
    with_specs = kb[kb.apply(lambda r: "Характеристики:" in r["text"], axis=1)]
    for _, row in with_specs.head(10).iterrows():
        # Extract first spec from text
        lines = row["text"].split("\n")
        spec_lines = [l.strip() for l in lines if l.strip().startswith("  ") and ":" in l]
        if spec_lines:
            spec_name = spec_lines[0].split(":")[0].strip()
            spec_value = spec_lines[0].split(":", 1)[1].strip()
            queries.append({
                "type": "specs_lookup",
                "category": row["category"],
                "uk": f"Який {spec_name.lower()} у {row['title']}?",
                "en": f"What is the {spec_name.lower()} of {row['title']}?",
                "expected_answer": spec_value,
                "product_id": row["id"],
            })

    # Add transliteration for all queries
    for q in queries:
        q["translit"] = transliterate_kmu55(q["uk"])

    return queries


def main():
    kb = pd.read_parquet(DATA_DIR / "knowledge_base.parquet")
    print(f"KB: {len(kb)} documents")

    queries = build_queries(kb)
    print(f"Queries generated: {len(queries)}")

    # Stats by type
    from collections import Counter
    types = Counter(q["type"] for q in queries)
    print(f"\nBy type:")
    for t, c in types.most_common():
        print(f"  {t:20s}: {c}")

    # Convert numpy types to native Python for JSON serialization
    def fix_types(obj):
        if isinstance(obj, dict):
            return {k: fix_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [fix_types(v) for v in obj]
        elif hasattr(obj, "item"):  # numpy scalar
            return obj.item()
        return obj

    queries = fix_types(queries)

    # Save
    with open(DATA_DIR / "queries.json", "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {DATA_DIR / 'queries.json'}")

    # Show samples
    print(f"\n=== SAMPLES ===")
    for q in queries[:5]:
        print(f"\n[{q['type']}] ({q['category']})")
        print(f"  UK: {q['uk']}")
        print(f"  EN: {q['en']}")
        print(f"  TR: {q['translit']}")
        print(f"  Expected: {str(q['expected_answer'])[:100]}")


if __name__ == "__main__":
    main()
