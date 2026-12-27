"""Rebuild the e-commerce RAG benchmark from the raw Rozetka dump.

The previous build had a defect that propagated into every Study 3 number:
rozetka_products.json holds 2,150 records for only 1,071 distinct product ids
(most ids appear twice), and build_kb.py never de-duplicated. The published
knowledge base therefore contained 1,536 rows for 768 distinct products, and
the brand-count ground truth was exactly 2x the true value.

This script de-duplicates by product id, rebuilds the knowledge base, and
regenerates all seven query types with ground truth derived from the
de-duplicated catalogue.

Run: venv/bin/python 07_rag_v2/01_build_kb_and_queries.py
"""
import json, re, random
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "03_ecommerce_rag/data/rozetka_products.json"
OUT = ROOT / "07_rag_v2/data"; OUT.mkdir(parents=True, exist_ok=True)
random.seed(42)

# Categories kept in the published study (three were dropped for corrupt data).
KEEP = {"headphones", "smartphones", "laptops", "vacuum_cleaners", "tvs",
        "routers", "monitors", "washing_machines", "refrigerators", "tablets"}

STATUS = {"available": "В наявності", "limited": "Закінчується",
          "out_of_stock": "Немає в наявності", "waiting_for_supply": "Очікується поставка"}

def clean_html(t):
    if not t: return ""
    if isinstance(t, dict): t = t.get("text", "")
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(t))).strip()[:500]

def build_document(p):
    L = []
    if not p.get("title"): return ""
    L.append(f"Товар: {p['title']}")
    if p.get("price"):
        L.append(f"Ціна: {p['price']} грн")
        old = p.get("old_price")
        if old and old > p["price"]:
            L.append(f"Стара ціна: {old} грн (знижка {round((1-p['price']/old)*100)}%)")
    if p.get("brand"):       L.append(f"Бренд: {p['brand']}")
    if p.get("seller_name"): L.append(f"Продавець: {p['seller_name']}")
    L.append(f"Наявність: {STATUS.get(p.get('sell_status',''), p.get('sell_status',''))}")
    if p.get("comments_amount", 0) > 0:
        L.append(f"Рейтинг: {p.get('comments_mark',0)}/5 ({p['comments_amount']} відгуків)")
    specs = p.get("specs") or []
    if specs:
        L.append("Характеристики:")
        for s in specs[:15]:
            if s.get("name") and s.get("value"): L.append(f"  {s['name']}: {s['value']}")
    d = clean_html(p.get("description", ""))
    if len(d) > 50: L.append(f"Опис: {d}")
    return "\n".join(L)

TR = {"а":"a","б":"b","в":"v","г":"h","ґ":"g","д":"d","е":"e","є":"ye","ж":"zh","з":"z",
      "и":"y","і":"i","ї":"yi","й":"i","к":"k","л":"l","м":"m","н":"n","о":"o","п":"p",
      "р":"r","с":"s","т":"t","у":"u","ф":"f","х":"kh","ц":"ts","ч":"ch","ш":"sh",
      "щ":"shch","ь":"","ю":"yu","я":"ya"}
def translit(s):
    o = []
    for ch in s:
        m = TR.get(ch.lower())
        o.append((m.upper() if ch.isupper() else m) if m is not None else ch)
    return "".join(o)

def main():
    raw = json.load(open(SRC, encoding="utf-8"))
    print(f"raw records: {len(raw):,}  distinct ids: {len({p.get('id') for p in raw}):,}")

    # De-duplicate by id, keeping the record with the most fields populated.
    best = {}
    for p in raw:
        pid = p.get("id")
        if pid is None or not p.get("title") or not p.get("price"): continue
        if p.get("category") not in KEEP: continue
        score = sum(1 for v in p.values() if v not in (None, "", [], 0))
        if pid not in best or score > best[pid][0]: best[pid] = (score, p)
    products = [p for _, p in best.values()]
    print(f"after de-duplication and category filter: {len(products):,} products")

    docs = []
    for p in products:
        t = build_document(p)
        if t and len(t) > 100:
            docs.append({"id": p["id"], "category": p["category"], "title": p["title"],
                         "price": p["price"], "brand": p.get("brand", "") or "",
                         "rating": p.get("comments_mark", 0) or 0,
                         "reviews": p.get("comments_amount", 0) or 0, "text": t})
    kb = pd.DataFrame(docs).drop_duplicates("id").reset_index(drop=True)
    assert kb.id.is_unique and kb.text.is_unique, "de-duplication failed"
    kb.to_parquet(OUT / "knowledge_base.parquet", index=False)
    print(f"KB: {len(kb):,} unique products across {kb.category.nunique()} categories")
    print(kb.category.value_counts().to_string())

    # ── Queries: same seven types as the published benchmark ──
    Q = []
    cats = sorted(kb.category.unique())

    # price: highest-review products, spread across categories
    pool = kb[kb.reviews > 50].sort_values("reviews", ascending=False)
    per = max(1, 50 // len(cats))
    picked = pd.concat([pool[pool.category == c].head(per + 2) for c in cats]).head(50)
    for _, r in picked.iterrows():
        Q.append({"type": "price", "category": r.category,
                  "uk": f"Скільки коштує {r.title}?", "en": f"How much does {r.title} cost?",
                  "expected": {"price": int(r.price), "id": int(r.id)}})

    # cheapest / most expensive per category
    for c in cats:
        s = kb[(kb.category == c) & (kb.reviews > 5)]
        if len(s) < 3: continue
        lo, hi = s.nsmallest(1, "price").iloc[0], s.nlargest(1, "price").iloc[0]
        Q.append({"type": "cheapest", "category": c,
                  "uk": f"Який найдешевший товар у категорії {c}?",
                  "en": f"What is the cheapest product in the {c} category?",
                  "expected": {"price": int(lo.price), "id": int(lo.id)}})
        Q.append({"type": "expensive", "category": c,
                  "uk": f"Який найдорожчий товар у категорії {c}?",
                  "en": f"What is the most expensive product in the {c} category?",
                  "expected": {"price": int(hi.price), "id": int(hi.id)}})

    # top3 by rating per category
    for c in cats:
        s = kb[(kb.category == c) & (kb.reviews > 20)].nlargest(3, "rating")
        if len(s) < 3: continue
        Q.append({"type": "top3", "category": c,
                  "uk": f"Назви 3 найкращі товари за рейтингом у категорії {c}.",
                  "en": f"Name the top 3 highest-rated products in the {c} category.",
                  "expected": [{"title": r.title, "price": int(r.price), "rating": float(r.rating)}
                               for _, r in s.iterrows()]})

    # budget filter: three price thresholds per category
    for c in cats:
        for lim in (5000, 10000, 20000):
            s = kb[(kb.category == c) & (kb.price <= lim) & (kb.reviews > 10)].nlargest(3, "rating")
            if len(s) < 2: continue
            Q.append({"type": "budget", "category": c,
                      "uk": f"Які товари в категорії {c} коштують до {lim} грн?",
                      "en": f"Which products in the {c} category cost under {lim} UAH?",
                      "expected": [{"title": r.title, "price": int(r.price)} for _, r in s.iterrows()]})

    # brand filter: two most common brands per category, count from DE-DUPLICATED KB
    for c in cats:
        s = kb[kb.category == c]
        for b, n in s.brand.value_counts().head(2).items():
            if not b or n < 3: continue
            Q.append({"type": "brand", "category": c,
                      "uk": f"Скільки товарів бренду {b} є в категорії {c}?",
                      "en": f"How many {b} products are in the {c} category?",
                      "expected": {"brand": b, "count": int(n)}})

    # compare: two well-reviewed products per category
    for c in cats:
        s = kb[(kb.category == c) & (kb.reviews > 30)].nlargest(4, "reviews")
        if len(s) < 4: continue
        for a, b in [(0, 1), (2, 3)]:
            p1, p2 = s.iloc[a], s.iloc[b]
            Q.append({"type": "compare", "category": c,
                      "uk": f"Порівняй рейтинги {p1.title} та {p2.title}.",
                      "en": f"Compare the ratings of {p1.title} and {p2.title}.",
                      "expected": {"p1_rating": float(p1.rating), "p2_rating": float(p2.rating),
                                   "p1_id": int(p1.id), "p2_id": int(p2.id)}})

    for q in Q: q["translit"] = translit(q["uk"])
    json.dump(Q, open(OUT / "queries.json", "w"), ensure_ascii=False, indent=1)
    print(f"\nqueries: {len(Q)}")
    print(pd.Series([q['type'] for q in Q]).value_counts().to_string())

    # sanity: every brand count must match the de-duplicated catalogue
    for q in Q:
        if q["type"] == "brand":
            true = len(kb[(kb.category == q["category"]) & (kb.brand == q["expected"]["brand"])])
            assert true == q["expected"]["count"], (q, true)
    print("\nground-truth brand counts verified against de-duplicated KB")

if __name__ == "__main__":
    main()
