"""
Build knowledge base documents from Rozetka product data.
Each product becomes a structured KB document in Ukrainian.

The KB format mirrors what real e-commerce RAG systems use:
- Product name, price, availability
- Technical specs
- Review summary (count + rating)
- Description (cleaned)
"""

import json
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"


def clean_html(text: str) -> str:
    """Strip HTML tags and normalize whitespace."""
    if not text:
        return ""
    if isinstance(text, dict):
        text = text.get("text", "")
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:500]  # cap description length


def build_document(product: dict) -> str:
    """Build a structured KB document from product data."""
    lines = []

    # Title
    title = product.get("title", "")
    if not title:
        return ""
    lines.append(f"Товар: {title}")

    # Price
    price = product.get("price")
    if price:
        lines.append(f"Ціна: {price} грн")
        old = product.get("old_price")
        if old and old > price:
            discount = round((1 - price / old) * 100)
            lines.append(f"Стара ціна: {old} грн (знижка {discount}%)")

    # Brand and seller
    brand = product.get("brand", "")
    if brand:
        lines.append(f"Бренд: {brand}")
    seller = product.get("seller_name", "")
    if seller:
        lines.append(f"Продавець: {seller}")

    # Availability
    status = product.get("sell_status", "")
    status_map = {
        "available": "В наявності",
        "limited": "Закінчується",
        "out_of_stock": "Немає в наявності",
        "waiting_for_supply": "Очікується поставка",
    }
    lines.append(f"Наявність: {status_map.get(status, status)}")

    # Rating and reviews
    reviews = product.get("comments_amount", 0)
    rating = product.get("comments_mark", 0)
    if reviews > 0:
        lines.append(f"Рейтинг: {rating}/5 ({reviews} відгуків)")

    # Specs
    specs = product.get("specs", [])
    if specs:
        lines.append("Характеристики:")
        for s in specs[:15]:  # cap at 15 specs
            name = s.get("name", "")
            value = s.get("value", "")
            if name and value:
                lines.append(f"  {name}: {value}")

    # Description
    desc = clean_html(product.get("description", ""))
    if desc and len(desc) > 50:
        lines.append(f"Опис: {desc}")

    return "\n".join(lines)


def main():
    with open(DATA_DIR / "rozetka_products.json", encoding="utf-8") as f:
        products = json.load(f)

    # Filter to products with title + price
    full = [p for p in products if p.get("title") and p.get("price")]
    print(f"Products with full data: {len(full)}")

    # Build KB documents
    docs = []
    for p in full:
        doc_text = build_document(p)
        if doc_text and len(doc_text) > 100:
            docs.append({
                "id": p["id"],
                "category": p["category"],
                "title": p["title"],
                "price": p["price"],
                "brand": p.get("brand", ""),
                "rating": p.get("comments_mark", 0),
                "reviews": p.get("comments_amount", 0),
                "text": doc_text,
            })

    print(f"KB documents built: {len(docs)}")
    print(f"Avg document length: {sum(len(d['text']) for d in docs) / len(docs):.0f} chars")

    # Save as parquet
    df = pd.DataFrame(docs)
    df.to_parquet(DATA_DIR / "knowledge_base.parquet", index=False)
    print(f"Saved: {DATA_DIR / 'knowledge_base.parquet'}")

    # Stats
    print(f"\nPer category:")
    for cat, group in df.groupby("category"):
        print(f"  {cat:20s}: {len(group)} docs, avg {group['text'].str.len().mean():.0f} chars")

    # Show sample
    print(f"\n=== SAMPLE DOCUMENT ===\n")
    sample = df[df["reviews"] > 50].iloc[0]
    print(sample["text"])


if __name__ == "__main__":
    main()
