"""
Reproduce accuracy validation: compression value retention + LLM end-to-end.
Tests ALL query types, sends to Gemini for end-to-end confirmation.

Run: GOOGLE_API_KEY=... python3 03_ecommerce_rag/experiments/accuracy_validation.py
"""

import os, json, sys, time
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from llmlingua import PromptCompressor

DATA_DIR = Path("03_ecommerce_rag/data")
RESULTS_DIR = Path("03_ecommerce_rag/results")

# Query-aware retrieval depth
TOP_K = {"price": 5, "cheapest": 10, "expensive": 10, "compare": 3,
         "brand": 10, "budget": 10, "top3": 15}


def main():
    kb = pd.read_parquet(DATA_DIR / "knowledge_base.parquet")
    with open(DATA_DIR / "queries.json") as f:
        queries = json.load(f)

    emb_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    kb_emb = emb_model.encode(kb["text"].tolist(), show_progress_bar=False)
    compressor = PromptCompressor(
        model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
        use_llmlingua2=True, device_map="cpu",
    )

    # ── Step 1: String-matching validation ──
    print("=" * 60)
    print("Step 1: Value retention after compression (string matching)")
    print("=" * 60)

    results = []
    for qi, q in enumerate(queries):
        tk = TOP_K.get(q["type"], 10)
        q_emb = emb_model.encode([q["uk"]])
        scores = cosine_similarity(q_emb, kb_emb)[0]
        top_idx = np.argsort(scores)[-tk:][::-1]
        context = "\n\n".join(f"[Товар {i+1}]\n{kb.iloc[idx]['text']}" for i, idx in enumerate(top_idx))

        try:
            comp = compressor.compress_prompt(context=[context], rate=0.5)
            compressed = comp["compressed_prompt"]
        except:
            compressed = context

        exp = q["expected"]
        qtype = q["type"]

        # Determine check value based on query type
        if qtype in ("price", "cheapest", "expensive"):
            check_val = str(exp["price"])
            orig_ok = check_val in context
            comp_ok = check_val in compressed
        elif qtype == "top3":
            prices = [str(p["price"]) for p in exp]
            orig_ok = sum(1 for p in prices if p in context) == len(prices)
            comp_ok = sum(1 for p in prices if p in compressed) == len(prices)
        elif qtype == "budget":
            prices = [str(p["price"]) for p in exp]
            orig_ok = any(p in context for p in prices)
            comp_ok = any(p in compressed for p in prices)
        elif qtype == "compare":
            p1 = str(exp.get("p1_rating", ""))
            p2 = str(exp.get("p2_rating", ""))
            orig_ok = p1 in context and p2 in context
            comp_ok = p1 in compressed and p2 in compressed
        elif qtype == "brand":
            orig_ok = exp["brand"].lower() in context.lower()
            comp_ok = exp["brand"].lower() in compressed.lower()
        else:
            orig_ok = comp_ok = False

        results.append({"query_id": qi, "type": qtype, "orig": orig_ok, "comp": comp_ok})

    df = pd.DataFrame(results)
    print(f"\n{'Type':12s} {'N':>4} {'Retrieved':>10} {'Compressed':>11} {'Lost':>5}")
    print("-" * 45)
    for t in sorted(df["type"].unique()):
        s = df[df["type"] == t]
        n, o, c = len(s), s["orig"].sum(), s["comp"].sum()
        print(f"{t:12s} {n:>4} {o:>9} ({o/n*100:.0f}%) {c:>9} ({c/n*100:.0f}%) {o-c:>5}")
    n, o, c = len(df), df["orig"].sum(), df["comp"].sum()
    print(f"{'TOTAL':12s} {n:>4} {o:>9} ({o/n*100:.0f}%) {c:>9} ({c/n*100:.0f}%) {o-c:>5}")

    df.to_parquet(RESULTS_DIR / "accuracy_validation.parquet", index=False)

    # ── Step 2: End-to-end LLM validation (ALL retrievable queries) ──
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key and Path("/etc/secrets/aistudio").exists():
        api_key = open("/etc/secrets/aistudio").read().strip()

    if not api_key:
        print("\nSkipping LLM validation (no GOOGLE_API_KEY).")
        return

    from google import genai
    client = genai.Client(api_key=api_key)

    # Use string-matching results to find retrievable queries
    retrievable = df[df["orig"]]
    retrievable_ids = set(retrievable["query_id"].tolist())
    test_queries = [(qi, q) for qi, q in enumerate(queries) if qi in retrievable_ids]

    print(f"\n{'=' * 60}")
    print(f"Step 2: End-to-end LLM validation ({len(test_queries)} retrievable queries)")
    print(f"{'=' * 60}")

    # Build type-specific prompts and checks
    def build_prompt_suffix(q):
        qtype = q["type"]
        if qtype in ("price", "cheapest", "expensive"):
            return f"Запитання: {q['uk']}\nВідповідай коротко, вкажи точну ціну."
        elif qtype == "compare":
            return f"Запитання: {q['uk']}\nВідповідай коротко, вкажи рейтинги обох товарів."
        elif qtype == "brand":
            return f"Запитання: {q['uk']}\nВідповідай коротко, вкажи бренд та кількість."
        elif qtype == "budget":
            return f"Запитання: {q['uk']}\nВідповідай коротко, вкажи товари з цінами."
        elif qtype == "top3":
            return f"Запитання: {q['uk']}\nВідповідай коротко, вкажи 3 товари з цінами."
        return f"Запитання: {q['uk']}\nВідповідай коротко."

    def check_answer(q, response_text):
        exp = q["expected"]
        qtype = q["type"]
        text = response_text.lower() if response_text else ""
        if qtype in ("price", "cheapest", "expensive"):
            return str(exp["price"]) in text
        elif qtype == "compare":
            p1 = str(exp.get("p1_rating", ""))
            p2 = str(exp.get("p2_rating", ""))
            return p1 in text and p2 in text
        elif qtype == "brand":
            return exp["brand"].lower() in text
        elif qtype == "budget":
            prices = [str(p["price"]) for p in exp]
            return any(p in text for p in prices)
        elif qtype == "top3":
            prices = [str(p["price"]) for p in exp]
            return sum(1 for p in prices if p in text) == len(prices)
        return False

    llm_results = []
    for i, (qi, q) in enumerate(test_queries):
        tk = TOP_K.get(q["type"], 10)
        q_emb = emb_model.encode([q["uk"]])
        scores = cosine_similarity(q_emb, kb_emb)[0]
        top_idx = np.argsort(scores)[-tk:][::-1]
        context = "\n\n".join(f"[Товар {j+1}]\n{kb.iloc[idx]['text']}" for j, idx in enumerate(top_idx))

        try:
            comp = compressor.compress_prompt(context=[context], rate=0.5)
            compressed = comp["compressed_prompt"]
        except:
            continue

        suffix = build_prompt_suffix(q)
        prompt_raw = f"{context}\n\n{suffix}"
        prompt_comp = f"{compressed}\n\n{suffix}"

        try:
            resp_raw = client.models.generate_content(model="gemini-2.5-flash", contents=prompt_raw)
            time.sleep(0.5)
            resp_comp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt_comp)

            raw_correct = check_answer(q, resp_raw.text)
            comp_correct = check_answer(q, resp_comp.text)

            llm_results.append({
                "query_id": qi, "type": q["type"],
                "raw_correct": raw_correct, "comp_correct": comp_correct,
            })

            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{len(test_queries)}]", flush=True)
        except Exception as e:
            print(f"  Error q{qi}: {str(e)[:60]}")
        time.sleep(0.3)

    if llm_results:
        llm_df = pd.DataFrame(llm_results)
        raw_ok = llm_df["raw_correct"].sum()
        comp_ok = llm_df["comp_correct"].sum()
        print(f"\nLLM validation: {len(llm_df)} queries")
        print(f"  Raw context:    {raw_ok}/{len(llm_df)} correct")
        print(f"  Compressed:     {comp_ok}/{len(llm_df)} correct")

        print(f"\n  By type:")
        for t in sorted(llm_df["type"].unique()):
            s = llm_df[llm_df["type"] == t]
            r = s["raw_correct"].sum()
            c = s["comp_correct"].sum()
            print(f"    {t:12s}: raw {r}/{len(s)}, comp {c}/{len(s)}")

        llm_df.to_parquet(RESULTS_DIR / "llm_validation.parquet", index=False)


if __name__ == "__main__":
    main()
