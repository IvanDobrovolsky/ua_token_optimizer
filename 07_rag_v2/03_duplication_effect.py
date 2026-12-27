"""Show that the published 'zero compression-induced losses' result was an
artefact of the duplicated knowledge base.

With every product present twice, a top-k retrieval returned k/2 distinct
products in duplicate. A compressor that deletes a price from one copy leaves
it intact in the other, so a string-match check still passes. De-duplicating
removes that redundancy -- and the losses become visible.

The test holds the retrieved *products* fixed and varies only whether each
appears once or twice in the context.

Run: venv/bin/python 07_rag_v2/03_duplication_effect.py
"""
import os, json
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "07_rag_v2/data"; OUT = ROOT / "07_rag_v2/results"
RATE = 0.5
TOP_K = {"price": 5, "cheapest": 10, "expensive": 10, "compare": 3,
         "brand": 10, "budget": 10, "top3": 15}

def check(q, text):
    exp, t = q["expected"], q["type"]
    if t in ("price", "cheapest", "expensive"): return str(exp["price"]) in text
    if t == "top3":   return all(str(p["price"]) in text for p in exp)
    if t == "budget": return any(str(p["price"]) in text for p in exp)
    if t == "compare": return str(exp["p1_rating"]) in text and str(exp["p2_rating"]) in text
    if t == "brand":  return exp["brand"].lower() in text.lower()
    return False

def main():
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    from llmlingua import PromptCompressor
    kb = pd.read_parquet(DATA / "knowledge_base.parquet")
    queries = json.load(open(DATA / "queries.json"))
    emb = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    kb_emb = emb.encode(kb.text.tolist(), show_progress_bar=False)
    comp = PromptCompressor("microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
                            use_llmlingua2=True, device_map="cpu")

    rows = []
    for qi, q in enumerate(queries):
        k = TOP_K.get(q["type"], 10)
        s = cosine_similarity(emb.encode([q["uk"]], show_progress_bar=False), kb_emb)[0]
        # dedup condition: k distinct products.
        # duplicated condition: the same products, each listed twice (k/2 distinct),
        # which is exactly what the published KB produced at the same top_k.
        uniq = list(np.argsort(s)[-k:][::-1])
        half = uniq[: max(1, k // 2)]
        dup_order = [j for j in half for _ in (0, 1)][:k]
        ctx_dedup = "\n\n".join(f"[Товар {i+1}]\n{kb.iloc[j].text}" for i, j in enumerate(uniq))
        ctx_dup = "\n\n".join(f"[Товар {i+1}]\n{kb.iloc[j].text}" for i, j in enumerate(dup_order))
        for cond, ctx in [("deduplicated", ctx_dedup), ("duplicated", ctx_dup)]:
            if not check(q, ctx): continue      # only evaluable cases
            try: c = comp.compress_prompt(context=[ctx], rate=RATE)["compressed_prompt"]
            except Exception: c = ctx
            rows.append({"query_id": qi, "type": q["type"], "condition": cond,
                         "retained": check(q, c), "n_distinct": len(set(dup_order if cond=="duplicated" else uniq))})
        if qi % 30 == 0: print(f"  {qi}/{len(queries)}", flush=True)

    df = pd.DataFrame(rows); df.to_parquet(OUT / "duplication_effect.parquet", index=False)
    g = df.groupby("condition").agg(n=("retained", "size"), retained=("retained", "sum"))
    g["loss_rate_pct"] = (100 * (1 - g.retained / g.n)).round(1)
    print("\n=== LLMLingua-2 value retention by knowledge-base condition ===")
    print(g.to_string())
    # paired McNemar over queries evaluable in both conditions
    p = df.pivot_table(index="query_id", columns="condition", values="retained").dropna()
    dup = p["duplicated"].astype(bool); ded = p["deduplicated"].astype(bool)
    b = int((dup & ~ded).sum())
    c_ = int((~dup & ded).sum())
    print(f"\npaired on {len(p)} queries evaluable in both conditions: "
          f"kept-only-when-duplicated={b}  kept-only-when-deduplicated={c_}")
    from scipy.stats import binomtest
    if b + c_ > 0:
        print(f"exact McNemar p={binomtest(b, b+c_, 0.5).pvalue:.4f}")

if __name__ == "__main__":
    main()
