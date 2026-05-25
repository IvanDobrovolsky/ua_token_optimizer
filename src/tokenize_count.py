"""Count tokens for Ukrainian vs English prompt pairs across multiple tokenizers."""

import json
import sys
from pathlib import Path

import tiktoken
from transformers import AutoTokenizer


TOKENIZERS = {
    "cl100k_base": {"type": "tiktoken", "name": "cl100k_base"},
    "o200k_base": {"type": "tiktoken", "name": "o200k_base"},
    "llama4": {"type": "hf", "name": "meta-llama/Llama-4-Scout-17B-16E-Instruct"},
    "qwen3": {"type": "hf", "name": "Qwen/Qwen3-32B"},
    "mistral": {"type": "hf", "name": "mistralai/Mistral-Small-24B-Instruct-2501"},
}


def load_tokenizer(config: dict):
    if config["type"] == "tiktoken":
        return tiktoken.get_encoding(config["name"])
    return AutoTokenizer.from_pretrained(config["name"])


def count_tokens(tokenizer, text: str) -> int:
    if hasattr(tokenizer, "encode_ordinary"):
        return len(tokenizer.encode_ordinary(text))
    return len(tokenizer.encode(text, add_special_tokens=False))


def process_prompt(prompt: dict, tokenizers: dict) -> list[dict]:
    results = []
    is_rag = prompt.get("type") == "rag"

    for tok_name, tok in tokenizers.items():
        if is_rag:
            text_uk = prompt["context_uk"] + "\n\n" + prompt["text_uk"]
            text_en = prompt["context_en"] + "\n\n" + prompt["text_en"]
        else:
            text_uk = prompt["text_uk"]
            text_en = prompt["text_en"]

        tokens_uk = count_tokens(tok, text_uk)
        tokens_en = count_tokens(tok, text_en)
        ratio = tokens_uk / tokens_en if tokens_en > 0 else 0

        results.append({
            "prompt_id": prompt["id"],
            "category": prompt["category"],
            "prompt_type": prompt.get("type", "query"),
            "tokenizer": tok_name,
            "chars_uk": len(text_uk),
            "chars_en": len(text_en),
            "tokens_uk": tokens_uk,
            "tokens_en": tokens_en,
            "ratio": round(ratio, 2),
            "fertility_uk": round(tokens_uk / len(text_uk.split()), 2),
            "fertility_en": round(tokens_en / len(text_en.split()), 2),
            "chars_per_token_uk": round(len(text_uk) / tokens_uk, 2) if tokens_uk else 0,
            "chars_per_token_en": round(len(text_en) / tokens_en, 2) if tokens_en else 0,
        })

    return results


def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else "data/prompts/prompts_pilot.jsonl"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "data/results/pilot_token_counts.jsonl"
    input_path = Path(input_file)
    output_path = Path(output_file)

    prompts = [json.loads(line) for line in input_path.read_text().strip().splitlines()]

    # Load only tokenizers that are available
    tokenizers = {}
    for name, config in TOKENIZERS.items():
        try:
            tokenizers[name] = load_tokenizer(config)
            print(f"Loaded: {name}")
        except Exception as e:
            print(f"Skipped {name}: {e}")

    if not tokenizers:
        print("No tokenizers available. Install requirements first.")
        sys.exit(1)

    results = []
    for prompt in prompts:
        results.extend(process_prompt(prompt, tokenizers))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Print summary
    print(f"\nProcessed {len(prompts)} prompts × {len(tokenizers)} tokenizers = {len(results)} measurements\n")

    for tok_name in tokenizers:
        tok_results = [r for r in results if r["tokenizer"] == tok_name]
        query_results = [r for r in tok_results if r["prompt_type"] == "query"]
        rag_results = [r for r in tok_results if r["prompt_type"] == "rag"]

        avg_ratio_q = sum(r["ratio"] for r in query_results) / len(query_results) if query_results else 0
        avg_ratio_r = sum(r["ratio"] for r in rag_results) / len(rag_results) if rag_results else 0

        print(f"[{tok_name}]")
        if query_results:
            print(f"  Queries:  avg ratio UK/EN = {avg_ratio_q:.2f}x")
        if rag_results:
            print(f"  RAG:      avg ratio UK/EN = {avg_ratio_r:.2f}x")
        print()


if __name__ == "__main__":
    main()
