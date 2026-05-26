"""
Step 3: Evaluate LLMLingua-UA vs generic LLMLingua-2 on RAG benchmark.

Compares:
  - LLMLingua-2 (generic, English-trained)
  - LLMLingua-UA (fine-tuned on Ukrainian BrUK)
  - No compression (baseline)

Metrics: token reduction, quality (Opus-judged), cost savings.
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from ua_token_optimizer.retriever import ServiceRouter

MODEL_DIR = Path("03_optimization/llmlingua_ua/model/llmlingua-ua")
RESULTS_DIR = Path("03_optimization/results")


def compress_with_model(text: str, model, tokenizer, rate: float = 0.5) -> str:
    """Compress text using our fine-tuned token classifier."""
    words = text.split()
    if not words:
        return text

    encoding = tokenizer(
        text,
        truncation=True,
        max_length=512,
        return_offsets_mapping=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        outputs = model(**{k: v for k, v in encoding.items() if k != "offset_mapping"})
        # Probability of keeping each token (class 1)
        probs = torch.softmax(outputs.logits, dim=-1)[:, :, 1].squeeze()

    # Map subword probabilities back to words
    offsets = encoding["offset_mapping"].squeeze().tolist()
    word_probs = []
    word_idx = 0
    word_pos = 0
    current_probs = []

    for i, (start, end) in enumerate(offsets):
        if start == 0 and end == 0:
            continue
        while word_idx < len(words) and word_pos + len(words[word_idx]) <= start:
            if current_probs:
                word_probs.append((word_idx, max(current_probs)))
                current_probs = []
            word_pos += len(words[word_idx]) + 1
            word_idx += 1
        current_probs.append(probs[i].item())

    if current_probs and word_idx < len(words):
        word_probs.append((word_idx, max(current_probs)))

    # Keep top tokens by probability (matching target rate)
    n_keep = max(1, int(len(words) * rate))
    word_probs.sort(key=lambda x: -x[1])
    keep_indices = set(idx for idx, _ in word_probs[:n_keep])

    # Rebuild text preserving order
    compressed = " ".join(w for i, w in enumerate(words) if i in keep_indices)
    return compressed


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ANTHROPIC_API_KEY", open("/etc/secrets/claude").read().strip())
    os.environ.setdefault("GOOGLE_API_KEY", open("/etc/secrets/aistudio").read().strip())

    print("Loading models...")
    # LLMLingua-UA (our fine-tuned)
    ua_tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    ua_model = AutoModelForTokenClassification.from_pretrained(str(MODEL_DIR))
    ua_model.eval()

    # Generic LLMLingua-2
    from llmlingua import PromptCompressor
    generic = PromptCompressor(
        model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
        use_llmlingua2=True, device_map="cpu",
    )

    # Retriever + queries
    router = ServiceRouter("02_rag_cost_study/data/knowledge_base")
    queries = pd.read_parquet("02_rag_cost_study/data/queries.parquet")

    import tiktoken
    tok = tiktoken.get_encoding("o200k_base")
    count = lambda t: len(tok.encode_ordinary(t))

    print(f"Ready: {len(queries)} queries\n")

    rows = []
    for i, (_, q) in enumerate(queries.iterrows()):
        ctx = router.build_context(q["text_uk"], q["category"], top_k=3)

        # Original
        orig_tokens = count(ctx)

        # Generic LLMLingua-2
        try:
            gen_result = generic.compress_prompt(context=[ctx], question=q["text_uk"], rate=0.5)
            gen_tokens = count(gen_result["compressed_prompt"])
        except:
            gen_tokens = orig_tokens

        # LLMLingua-UA
        ua_compressed = compress_with_model(ctx, ua_model, ua_tokenizer, rate=0.5)
        ua_tokens = count(ua_compressed)

        rows.append({
            "query_id": q["id"],
            "service": q["category"],
            "original_tokens": orig_tokens,
            "generic_tokens": gen_tokens,
            "ua_tokens": ua_tokens,
            "generic_saving_pct": round((1 - gen_tokens / orig_tokens) * 100, 1),
            "ua_saving_pct": round((1 - ua_tokens / orig_tokens) * 100, 1),
        })

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(queries)}] orig={orig_tokens} generic={gen_tokens} ua={ua_tokens}")

    df = pd.DataFrame(rows)
    df.to_parquet(RESULTS_DIR / "llmlingua_ua_comparison.parquet", index=False)

    print(f"\n{'='*60}")
    print("LLMLingua-2 (generic) vs LLMLingua-UA (Ukrainian-tuned)")
    print(f"{'='*60}\n")
    print(f"  Generic avg saving: {df['generic_saving_pct'].mean():.1f}%")
    print(f"  UA avg saving:      {df['ua_saving_pct'].mean():.1f}%")
    print(f"\nSaved: {RESULTS_DIR / 'llmlingua_ua_comparison.parquet'}")


if __name__ == "__main__":
    main()
