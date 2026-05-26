"""Benchmark token costs of RAG pipeline with Ukrainian legal documents."""

import json
import sys
from pathlib import Path

import tiktoken
from transformers import AutoTokenizer

from retriever import UkrainianRetriever


TOKENIZERS = {
    "o200k_base": {"type": "tiktoken", "name": "o200k_base"},
    "llama4": {"type": "hf", "name": "meta-llama/Llama-4-Scout-17B-16E-Instruct"},
    "qwen3": {"type": "hf", "name": "Qwen/Qwen3-32B"},
    "mistral": {"type": "hf", "name": "mistralai/Mistral-Small-24B-Instruct-2501"},
}

QUERIES_UK = [
    "Чи може роботодавець звільнити мобілізованого працівника за скороченням штату?",
    "Як оскаржити розмір компенсації за пошкоджене житло через єВідновлення?",
    "Яку групу оподаткування обрати для ФОП, що надає IT-послуги нерезидентам?",
    "Які документи потрібні для стягнення аліментів через виконавчу службу?",
    "Як визначається місце проживання дитини після розлучення батьків?",
    "Які права має внутрішньо переміщена особа на отримання державних послуг?",
]

QUERIES_EN = [
    "Can an employer dismiss a mobilized employee due to staff reduction?",
    "How to appeal the compensation amount for damaged housing through eVidnovlennya?",
    "Which taxation group to choose for a FOP providing IT services to non-residents?",
    "What documents are needed for alimony collection through the enforcement service?",
    "How is the child's place of residence determined after parents' divorce?",
    "What rights does an internally displaced person have to receive government services?",
]


def load_tokenizer(config: dict):
    if config["type"] == "tiktoken":
        return tiktoken.get_encoding(config["name"])
    return AutoTokenizer.from_pretrained(config["name"])


def count_tokens(tokenizer, text: str) -> int:
    if hasattr(tokenizer, "encode_ordinary"):
        return len(tokenizer.encode_ordinary(text))
    return len(tokenizer.encode(text, add_special_tokens=False))


def main():
    kb_path = Path("../../data/knowledge_base/legal_uk.jsonl")
    output_path = Path("../../data/results/rag_benchmark.jsonl")

    print("Loading retriever and knowledge base...")
    retriever = UkrainianRetriever()
    retriever.load_knowledge_base(kb_path)
    print(f"  Loaded {len(retriever.documents)} documents")

    print("\nLoading tokenizers...")
    tokenizers = {}
    for name, config in TOKENIZERS.items():
        try:
            tokenizers[name] = load_tokenizer(config)
            print(f"  Loaded: {name}")
        except Exception as e:
            print(f"  Skipped {name}: {e}")

    results = []
    print("\n" + "=" * 80)
    print(f"{'Query':<60} {'Tokenizer':<12} {'Q_tok':<7} {'Ctx_tok':<8} {'Total':<7} {'EN_est':<7} {'Ratio'}")
    print("=" * 80)

    for i, (q_uk, q_en) in enumerate(zip(QUERIES_UK, QUERIES_EN)):
        # Retrieve context using Ukrainian query
        context_uk = retriever.build_context(q_uk, top_k=3)

        for tok_name, tok in tokenizers.items():
            # Token cost: query only
            q_tokens_uk = count_tokens(tok, q_uk)
            q_tokens_en = count_tokens(tok, q_en)

            # Token cost: retrieved context
            ctx_tokens_uk = count_tokens(tok, context_uk)

            # Token cost: full RAG prompt (context + query)
            full_prompt_uk = f"{context_uk}\n\nЗапитання: {q_uk}"
            full_tokens_uk = count_tokens(tok, full_prompt_uk)

            # Estimate English equivalent (using ratio from query)
            ratio_q = q_tokens_uk / q_tokens_en if q_tokens_en > 0 else 2.0
            en_estimate = int(full_tokens_uk / ratio_q)

            ratio_full = full_tokens_uk / en_estimate if en_estimate > 0 else 0

            result = {
                "query_id": i,
                "tokenizer": tok_name,
                "query_tokens_uk": q_tokens_uk,
                "query_tokens_en": q_tokens_en,
                "context_tokens_uk": ctx_tokens_uk,
                "full_prompt_tokens_uk": full_tokens_uk,
                "full_prompt_tokens_en_estimate": en_estimate,
                "ratio": round(ratio_full, 2),
                "context_word_count": len(context_uk.split()),
            }
            results.append(result)

            if tok_name == "o200k_base":
                short_q = q_uk[:55] + "..." if len(q_uk) > 55 else q_uk
                print(f"  {short_q:<60} {tok_name:<12} {q_tokens_uk:<7} {ctx_tokens_uk:<8} {full_tokens_uk:<7} {en_estimate:<7} {ratio_full:.2f}x")

    print("=" * 80)

    # Summary
    print("\n=== SUMMARY: RAG TOKEN COST (o200k_base) ===\n")
    o200k_results = [r for r in results if r["tokenizer"] == "o200k_base"]
    avg_ctx = sum(r["context_tokens_uk"] for r in o200k_results) / len(o200k_results)
    avg_full = sum(r["full_prompt_tokens_uk"] for r in o200k_results) / len(o200k_results)
    avg_q = sum(r["query_tokens_uk"] for r in o200k_results) / len(o200k_results)

    print(f"  Avg query tokens (UK): {avg_q:.0f}")
    print(f"  Avg context tokens (UK): {avg_ctx:.0f}")
    print(f"  Avg full RAG prompt (UK): {avg_full:.0f}")
    print(f"  Context is {avg_ctx/avg_full*100:.0f}% of total input cost")
    print()
    print(f"  At GPT-5.4 pricing ($2.50/1M input):")
    print(f"    Per query: ${avg_full * 2.50 / 1_000_000:.6f}")
    print(f"    Per 100K queries/month: ${avg_full * 100_000 * 2.50 / 1_000_000:.2f}")
    print(f"    English equivalent: ${(avg_full/2.45) * 100_000 * 2.50 / 1_000_000:.2f}")
    print(f"    Monthly overpay: ${(avg_full - avg_full/2.45) * 100_000 * 2.50 / 1_000_000:.2f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
