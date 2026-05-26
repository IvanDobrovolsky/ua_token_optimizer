"""
02 — Ukrainian Business RAG Cost Study
Measures tokenization cost of real Ukrainian service queries with retrieved context.

Outputs:
  results/token_counts.parquet — per-query token counts across all tokenizers
  results/cost_analysis.parquet — cost projections at 10K/100K/1M scale
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ua_token_optimizer.retriever import ServiceRouter
from ua_token_optimizer.tokenizers import PRICING, REGISTRY, count_tokens, load_tokenizer

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("02 — Ukrainian Business RAG Cost Study")
    print("=" * 60)

    # Load knowledge base — one retriever per service (isolated, like production)
    kb_dir = DATA_DIR / "knowledge_base"
    print(f"\nLoading knowledge base from {kb_dir}...")
    router = ServiceRouter(kb_dir)
    total_docs = sum(len(r.documents) for r in router.retrievers.values())
    for svc, r in sorted(router.retrievers.items()):
        print(f"  {svc}: {len(r.documents)} docs")
    print(f"  TOTAL: {total_docs} docs across {len(router.retrievers)} services")

    # Load queries
    queries = pd.read_parquet(DATA_DIR / "queries.parquet")
    print(f"  {len(queries)} queries loaded")

    # Load tokenizers
    print("\nLoading tokenizers...")
    tokenizers = {}
    for key, cfg in REGISTRY.items():
        try:
            tokenizers[key] = load_tokenizer(key)
            print(f"  {cfg['label']} OK")
        except Exception as e:
            print(f"  {cfg['label']} SKIPPED: {str(e)[:50]}")

    # Claude token counting via API
    claude_client = None
    try:
        import anthropic
        claude_client = anthropic.Anthropic()
        print("  Claude API OK")
    except Exception:
        print("  Claude API SKIPPED (no ANTHROPIC_API_KEY)")

    # Process each query — routed to its own service's KB
    print("\nRunning benchmark...")
    rows = []
    for _, q in queries.iterrows():
        service = q["category"]  # category = service name (nova_poshta, privatbank, etc.)
        ctx = router.build_context(q["text_uk"], service, top_k=3)
        full_uk = f"{ctx}\n\nЗапитання: {q['text_uk']}"

        for key, tok in tokenizers.items():
            q_uk = count_tokens(tok, q["text_uk"])
            q_en = count_tokens(tok, q["text_en"])
            ctx_tok = count_tokens(tok, ctx)
            full_tok = count_tokens(tok, full_uk)
            ratio = q_uk / q_en if q_en else 1.5
            en_est = int(full_tok / ratio)

            rows.append({
                "query_id": q["id"],
                "domain": q["category"],
                "tokenizer": key,
                "label": REGISTRY[key]["label"],
                "query_tokens_uk": q_uk,
                "query_tokens_en": q_en,
                "context_tokens": ctx_tok,
                "full_prompt_tokens_uk": full_tok,
                "full_prompt_tokens_en_est": en_est,
                "ratio": round(full_tok / en_est, 2) if en_est else 0,
            })

        # Claude (API-based counting)
        if claude_client:
            try:
                resp = claude_client.messages.count_tokens(
                    model="claude-haiku-4-5-20251001",
                    messages=[{"role": "user", "content": full_uk}],
                )
                uk_tok = resp.input_tokens
                resp_en = claude_client.messages.count_tokens(
                    model="claude-haiku-4-5-20251001",
                    messages=[{"role": "user", "content": q["text_en"]}],
                )
                resp_uk_q = claude_client.messages.count_tokens(
                    model="claude-haiku-4-5-20251001",
                    messages=[{"role": "user", "content": q["text_uk"]}],
                )
                ratio = resp_uk_q.input_tokens / resp_en.input_tokens
                en_est = int(uk_tok / ratio)
                rows.append({
                    "query_id": q["id"],
                    "domain": q["category"],
                    "tokenizer": "claude",
                    "label": "Claude 4.5/4.6",
                    "query_tokens_uk": resp_uk_q.input_tokens,
                    "query_tokens_en": resp_en.input_tokens,
                    "context_tokens": uk_tok - resp_uk_q.input_tokens,
                    "full_prompt_tokens_uk": uk_tok,
                    "full_prompt_tokens_en_est": en_est,
                    "ratio": round(uk_tok / en_est, 2) if en_est else 0,
                })
                time.sleep(0.05)
            except Exception as e:
                print(f"    Claude failed on {q['id']}: {str(e)[:40]}")

    df_tokens = pd.DataFrame(rows)
    df_tokens.to_parquet(RESULTS_DIR / "token_counts.parquet", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'token_counts.parquet'} ({len(df_tokens)} rows)")

    # Cost analysis
    cost_rows = []
    for key in list(REGISTRY.keys()) + ["claude"]:
        subset = df_tokens[df_tokens["tokenizer"] == key]
        if subset.empty:
            continue
        avg_uk = subset["full_prompt_tokens_uk"].mean()
        avg_en = subset["full_prompt_tokens_en_est"].mean()
        avg_ratio = subset["ratio"].mean()
        label = subset["label"].iloc[0]

        # Look up pricing (map claude to both haiku and sonnet)
        price_keys = [key]
        if key == "claude":
            price_keys = ["claude_haiku", "claude_sonnet"]
        elif key == "gemma4":
            price_keys = ["gemma4"]  # Gemini Flash pricing

        for pk in price_keys:
            p = PRICING.get(pk)
            if not p:
                continue
            plabel = label if pk == key else f"Claude {'Haiku 4.5' if 'haiku' in pk else 'Sonnet 4.6'}"
            for scale_label, n in [("10K", 10_000), ("100K", 100_000), ("1M", 1_000_000)]:
                cost_uk = avg_uk * n * p["input"] / 1_000_000
                cost_en = avg_en * n * p["input"] / 1_000_000
                cost_rows.append({
                    "tokenizer": pk,
                    "label": plabel,
                    "scale": scale_label,
                    "queries": n,
                    "input_price_per_1m": p["input"],
                    "output_price_per_1m": p["output"],
                    "price_source": p["source"],
                    "avg_tokens_uk": round(avg_uk),
                    "avg_tokens_en": round(avg_en),
                    "avg_ratio": round(avg_ratio, 2),
                    "monthly_cost_uk": round(cost_uk, 2),
                    "monthly_cost_en": round(cost_en, 2),
                    "language_tax": round(cost_uk - cost_en, 2),
                })

    df_cost = pd.DataFrame(cost_rows)
    df_cost.to_parquet(RESULTS_DIR / "cost_analysis.parquet", index=False)
    print(f"Saved: {RESULTS_DIR / 'cost_analysis.parquet'} ({len(df_cost)} rows)")

    # Print summary
    print("\n--- Summary (1M queries/month, input only) ---\n")
    summary = df_cost[df_cost["scale"] == "1M"].sort_values("monthly_cost_uk")
    print(summary[["label", "input_price_per_1m", "avg_tokens_uk", "monthly_cost_uk", "monthly_cost_en", "language_tax", "price_source"]].to_string(index=False))


if __name__ == "__main__":
    main()
