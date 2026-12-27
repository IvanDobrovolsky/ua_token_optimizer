"""Build the knowledge base, one document per distinct Rozetka product, and the queries with their expected answers."""

import json
import logging
import re

import pandas as pd
from pydantic import JsonValue

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer.compression import config

logger = logging.getLogger(__name__)
Product = dict[str, JsonValue]
STATUS = {
    "available": "В наявності",
    "limited": "Закінчується",
    "out_of_stock": "Немає в наявності",
    "waiting_for_supply": "Очікується поставка",
}


def plain(html: JsonValue) -> str:
    """Return the first 500 characters of a description without its HTML tags and repeated spaces."""
    if not html:
        return ""
    text = html.get("text", "") if isinstance(html, dict) else html
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(text))).strip()[:500]


def document(p: Product) -> str:
    """Return a product's document: its fields in Ukrainian, one per line."""
    lines = [f"Товар: {p['title']}", f"Ціна: {p['price']} грн"]
    old = p.get("old_price")
    if old and old > p["price"]:
        lines.append(f"Стара ціна: {old} грн (знижка {round((1 - p['price'] / old) * 100)}%)")
    if p.get("brand"):
        lines.append(f"Бренд: {p['brand']}")
    if p.get("seller_name"):
        lines.append(f"Продавець: {p['seller_name']}")
    lines.append(f"Наявність: {STATUS.get(p.get('sell_status', ''), p.get('sell_status', ''))}")
    if p.get("comments_amount", 0) > 0:
        lines.append(f"Рейтинг: {p.get('comments_mark', 0)}/5 ({p['comments_amount']} відгуків)")
    specs = p.get("specs") or []
    if specs:
        lines.append("Характеристики:")
        lines += [f"  {s['name']}: {s['value']}" for s in specs[:15] if s.get("name") and s.get("value")]
    description = plain(p.get("description", ""))
    if len(description) > 50:
        lines.append(f"Опис: {description}")
    return "\n".join(lines)


def distinct(raw: list[Product]) -> list[Product]:
    """Return one record per product id in the kept categories: the one with the most fields filled."""
    best: dict[int, tuple[int, Product]] = {}
    for p in raw:
        if (
            p.get("id") is None
            or not p.get("title")
            or not p.get("price")
            or p.get("category") not in config.CATEGORIES
        ):
            continue
        filled = sum(v not in (None, "", [], 0) for v in p.values())
        if p["id"] not in best or filled > best[p["id"]][0]:
            best[p["id"]] = (filled, p)
    return [p for _, p in best.values()]


def knowledge_base(products: list[Product]) -> pd.DataFrame:
    """Return the documents longer than 100 characters, with the fields the queries use."""
    rows = [
        {
            "id": p["id"],
            "category": p["category"],
            "title": p["title"],
            "price": p["price"],
            "brand": p.get("brand", "") or "",
            "rating": p.get("comments_mark", 0) or 0,
            "reviews": p.get("comments_amount", 0) or 0,
            "text": document(p),
        }
        for p in products
    ]
    kb = pd.DataFrame([r for r in rows if len(r["text"]) > 100]).drop_duplicates("id").reset_index(drop=True)
    if not kb.text.is_unique:
        raise ValueError("two products have the same document")
    return kb


def query(kind: str, category: str, uk: str, en: str, expected: JsonValue) -> dict[str, JsonValue]:
    """Return one query: its type, category, Ukrainian and English text and expected answer."""
    return {"type": kind, "category": category, "uk": uk, "en": en, "expected": expected}


def price_queries(kb: pd.DataFrame, categories: list[str]) -> list[dict[str, JsonValue]]:
    """Return 50 price questions about the most reviewed products, spread over the categories."""
    pool = kb[kb.reviews > 50].sort_values("reviews", ascending=False)
    per = max(1, 50 // len(categories))
    picked = pd.concat([pool[pool.category == c].head(per + 2) for c in categories]).head(50)
    return [
        query(
            "price",
            r.category,
            f"Скільки коштує {r.title}?",
            f"How much does {r.title} cost?",
            {"price": int(r.price), "id": int(r.id)},
        )
        for _, r in picked.iterrows()
    ]


def extreme_queries(kb: pd.DataFrame, c: str) -> list[dict[str, JsonValue]]:
    """Return the cheapest and the most expensive product questions of one category."""
    s = kb[(kb.category == c) & (kb.reviews > 5)]
    if len(s) < 3:
        return []
    lo, hi = s.nsmallest(1, "price").iloc[0], s.nlargest(1, "price").iloc[0]
    return [
        query(
            "cheapest",
            c,
            f"Який найдешевший товар у категорії {c}?",
            f"What is the cheapest product in the {c} category?",
            {"price": int(lo.price), "id": int(lo.id)},
        ),
        query(
            "expensive",
            c,
            f"Який найдорожчий товар у категорії {c}?",
            f"What is the most expensive product in the {c} category?",
            {"price": int(hi.price), "id": int(hi.id)},
        ),
    ]


def top3_queries(kb: pd.DataFrame, c: str) -> list[dict[str, JsonValue]]:
    """Return the question for the three best-rated products of one category."""
    s = kb[(kb.category == c) & (kb.reviews > 20)].nlargest(3, "rating")
    if len(s) < 3:
        return []
    return [
        query(
            "top3",
            c,
            f"Назви 3 найкращі товари за рейтингом у категорії {c}.",
            f"Name the top 3 highest-rated products in the {c} category.",
            [{"title": r.title, "price": int(r.price), "rating": float(r.rating)} for _, r in s.iterrows()],
        )
    ]


def budget_queries(kb: pd.DataFrame, c: str) -> list[dict[str, JsonValue]]:
    """Return the questions for products under 5,000, 10,000 and 20,000 hryvnias in one category."""
    out = []
    for limit in (5000, 10000, 20000):
        s = kb[(kb.category == c) & (kb.price <= limit) & (kb.reviews > 10)].nlargest(3, "rating")
        if len(s) >= 2:
            out.append(
                query(
                    "budget",
                    c,
                    f"Які товари в категорії {c} коштують до {limit} грн?",
                    f"Which products in the {c} category cost under {limit} UAH?",
                    [{"title": r.title, "price": int(r.price)} for _, r in s.iterrows()],
                )
            )
    return out


def brand_queries(kb: pd.DataFrame, c: str) -> list[dict[str, JsonValue]]:
    """Return how-many questions for the two most common brands of one category."""
    counts = kb[kb.category == c].brand.value_counts().head(2)
    return [
        query(
            "brand",
            c,
            f"Скільки товарів бренду {b} є в категорії {c}?",
            f"How many {b} products are in the {c} category?",
            {"brand": b, "count": int(n)},
        )
        for b, n in counts.items()
        if b and n >= 3
    ]


def compare_queries(kb: pd.DataFrame, c: str) -> list[dict[str, JsonValue]]:
    """Return two rating comparisons between well-reviewed products of one category."""
    s = kb[(kb.category == c) & (kb.reviews > 30)].nlargest(4, "reviews")
    if len(s) < 4:
        return []
    out = []
    for a, b in ((0, 1), (2, 3)):
        p1, p2 = s.iloc[a], s.iloc[b]
        out.append(
            query(
                "compare",
                c,
                f"Порівняй рейтинги {p1.title} та {p2.title}.",
                f"Compare the ratings of {p1.title} and {p2.title}.",
                {
                    "p1_rating": float(p1.rating),
                    "p2_rating": float(p2.rating),
                    "p1_id": int(p1.id),
                    "p2_id": int(p2.id),
                },
            )
        )
    return out


def queries(kb: pd.DataFrame) -> list[dict[str, JsonValue]]:
    """Return the seven query types, type by type and category by category."""
    categories = sorted(kb.category.unique())
    out = price_queries(kb, categories)
    for make in (extreme_queries, top3_queries, budget_queries, brand_queries, compare_queries):
        out += [q for c in categories for q in make(kb, c)]
    return out


def main() -> None:
    """Write the knowledge base, the queries and the catalogue counts."""
    ua_token_optimizer.log.setup()
    raw = json.loads(config.PRODUCTS.read_text(encoding="utf-8"))
    kb = knowledge_base(distinct(raw))
    config.RUNS.mkdir(parents=True, exist_ok=True)
    kb.to_parquet(config.KNOWLEDGE_BASE, index=False)
    qs = queries(kb)
    config.QUERIES.write_text(json.dumps(qs, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = {
        "records": len(raw),
        "distinct_ids": len({p.get("id") for p in raw}),
        "products": len(kb),
        "per_category": kb.category.value_counts().sort_index().to_dict(),
        "queries": pd.Series([q["type"] for q in qs]).value_counts().sort_index().to_dict(),
    }
    logger.info("%s", counts)
    out = ua_token_optimizer.config.RESULTS / "compression_knowledge_base.json"
    out.write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
