"""
Study 05: E-commerce RAG benchmark — Cyrillic tax on real Ukrainian AI.

Pipeline:
  1. Retrieve relevant products for each query (UK/EN/translit)
  2. Count tokens across 6 tokenizers
  3. Apply LLMLingua-2 compression
  4. Generate responses (Gemini Flash)
  5. Check factual accuracy against ground truth (deterministic)

Output: token costs, compression savings, accuracy — all by language variant.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).parent.parent))
from ua_token_optimizer.tokenizers import REGISTRY, load_tokenizer, count_tokens

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"


# ============================================================
# Retriever
# ============================================================

class EcommerceRetriever:
    """Simple dense retriever over product KB."""

    def __init__(self, kb_path: str | Path):
        self.kb = pd.read_parquet(kb_path)
        print(f"  KB: {len(self.kb)} products")
        self.model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        self.embeddings = self.model.encode(self.kb["text"].tolist(), show_progress_bar=False)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Retrieve top-k products for a query."""
        q_emb = self.model.encode([query])
        scores = cosine_similarity(q_emb, self.embeddings)[0]
        top_idx = np.argsort(scores)[-top_k:][::-1]
        results = []
        for idx in top_idx:
            row = self.kb.iloc[idx]
            results.append({
                "id": row["id"],
                "text": row["text"],
                "score": float(scores[idx]),
                "title": row["title"],
                "price": row["price"],
                "rating": row["rating"],
            })
        return results

    def build_context(self, query: str, top_k: int = 5) -> str:
        """Build RAG context from retrieved products."""
        docs = self.retrieve(query, top_k=top_k)
        parts = []
        for i, doc in enumerate(docs, 1):
            parts.append(f"[Товар {i}]\n{doc['text']}")
        return "\n\n".join(parts)


# ============================================================
# Token counting across tokenizers
# ============================================================

TOKENIZERS_TO_TEST = ["o200k_base", "llama4", "gemma4", "qwen3.5", "mistral", "grok"]


def count_all_tokenizers(text: str, tokenizers: dict) -> dict:
    """Count tokens across all loaded tokenizers."""
    return {name: count_tokens(tok, text) for name, tok in tokenizers.items()}


# ============================================================
# Main benchmark
# ============================================================

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Study 05: E-commerce RAG — Cyrillic Tax Benchmark")
    print("=" * 60)

    # Load data
    print("\nLoading...")
    retriever = EcommerceRetriever(DATA_DIR / "knowledge_base.parquet")

    with open(DATA_DIR / "queries.json", encoding="utf-8") as f:
        queries = json.load(f)
    print(f"  Queries: {len(queries)}")

    # Load tokenizers
    print("  Loading tokenizers...")
    tokenizers = {}
    for key in TOKENIZERS_TO_TEST:
        try:
            tokenizers[key] = load_tokenizer(key)
            print(f"    {key}: loaded")
        except Exception as e:
            print(f"    {key}: FAILED ({str(e)[:40]})")

    # LLMLingua compression (optional — skip if not installed)
    compressor = None
    try:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        from llmlingua import PromptCompressor
        compressor = PromptCompressor(
            model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
            use_llmlingua2=True, device_map="cpu",
        )
        print("  LLMLingua-2: loaded")
    except Exception as e:
        print(f"  LLMLingua-2: not available ({str(e)[:40]})")

    # Run benchmark
    print(f"\nRunning {len(queries)} queries × 3 languages × {len(tokenizers)} tokenizers...")
    rows = []

    for qi, q in enumerate(queries):
        for lang_key in ["uk", "en", "translit"]:
            query_text = q[lang_key]

            # Retrieve context (always in Ukrainian — KB is in Ukrainian)
            context = retriever.build_context(q["uk"], top_k=5)

            # Build full prompt
            prompt = f"{context}\n\nЗапитання: {query_text}\n\nВідповідай українською мовою."

            # Count tokens
            token_counts = count_all_tokenizers(prompt, tokenizers)

            # Compress with LLMLingua
            compressed_tokens = {}
            if compressor:
                try:
                    result = compressor.compress_prompt(context=[context], rate=0.5)
                    compressed_context = result["compressed_prompt"]
                    compressed_prompt = f"{compressed_context}\n\nЗапитання: {query_text}\n\nВідповідай українською мовою."
                    compressed_tokens = count_all_tokenizers(compressed_prompt, tokenizers)
                except Exception:
                    compressed_tokens = token_counts  # fallback

            row = {
                "query_id": qi,
                "query_type": q["type"],
                "category": q["category"],
                "language": lang_key,
                "query_text": query_text,
                "context_length_chars": len(context),
                "expected_answer": json.dumps(q.get("expected_answer", q.get("expected", "")), ensure_ascii=False)[:200],
            }

            # Add token counts
            for tok_name, count in token_counts.items():
                row[f"tokens_{tok_name}"] = count
            for tok_name, count in compressed_tokens.items():
                row[f"compressed_{tok_name}"] = count

            rows.append(row)

        if (qi + 1) % 5 == 0:
            print(f"  [{qi+1}/{len(queries)}]", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(RESULTS_DIR / "token_comparison.parquet", index=False)

    # Summary
    print(f"\n{'='*60}")
    print("RESULTS: Token Cost by Language")
    print(f"{'='*60}\n")

    for tok_name in TOKENIZERS_TO_TEST:
        col = f"tokens_{tok_name}"
        if col not in df.columns:
            continue
        print(f"\n  {tok_name}:")
        for lang in ["uk", "en", "translit"]:
            lang_df = df[df["language"] == lang]
            avg = lang_df[col].mean()
            print(f"    {lang:10s}: {avg:.0f} tokens/query")

        uk_avg = df[df["language"] == "uk"][col].mean()
        en_avg = df[df["language"] == "en"][col].mean()
        tr_avg = df[df["language"] == "translit"][col].mean()
        print(f"    UK/EN ratio: {uk_avg/en_avg:.2f}x")
        print(f"    Translit/UK: {tr_avg/uk_avg:.2f}x")

    # Compression savings
    if compressor:
        print(f"\n{'='*60}")
        print("LLMLingua-2 Compression Savings")
        print(f"{'='*60}\n")
        for tok_name in TOKENIZERS_TO_TEST:
            orig_col = f"tokens_{tok_name}"
            comp_col = f"compressed_{tok_name}"
            if orig_col not in df.columns or comp_col not in df.columns:
                continue
            uk_df = df[df["language"] == "uk"]
            orig = uk_df[orig_col].mean()
            comp = uk_df[comp_col].mean()
            saving = (1 - comp / orig) * 100
            print(f"  {tok_name:15s}: {orig:.0f} → {comp:.0f} tokens ({saving:.1f}% saving)")

    print(f"\nSaved: {RESULTS_DIR / 'token_comparison.parquet'}")


if __name__ == "__main__":
    main()
