"""Replicate Maksymenko & Turuta (2025) using the actual BrUK corpus."""

import json
import sys
from pathlib import Path
from collections import defaultdict

import tiktoken
from transformers import AutoTokenizer

TOKENIZERS = {
    "cl100k_base": {"type": "tiktoken", "name": "cl100k_base", "paper_name": "GPT-3.5/4"},
    "o200k_base": {"type": "tiktoken", "name": "o200k_base", "paper_name": "GPT-4o/5.4"},
    "llama4": {"type": "hf", "name": "meta-llama/Llama-4-Scout-17B-16E-Instruct", "paper_name": "Llama 4"},
    "qwen3": {"type": "hf", "name": "Qwen/Qwen3-32B", "paper_name": "Qwen 3"},
    "mistral": {"type": "hf", "name": "mistralai/Mistral-Small-24B-Instruct-2501", "paper_name": "Mistral Small"},
}

PAPER_FERTILITY = {
    "cl100k_base": 3.32,
    "o200k_base": 1.98,
    "llama4": 1.88,  # Llama 3.1 in paper
}


def load_tokenizer(config: dict):
    if config["type"] == "tiktoken":
        return tiktoken.get_encoding(config["name"])
    return AutoTokenizer.from_pretrained(config["name"])


def count_tokens(tokenizer, text: str) -> int:
    if hasattr(tokenizer, "encode_ordinary"):
        return len(tokenizer.encode_ordinary(text))
    return len(tokenizer.encode(text, add_special_tokens=False))


def load_bruk_corpus(path: Path) -> tuple[str, int]:
    """Load all good-quality texts from BrUK, return concatenated text and word count."""
    texts = []
    for f in sorted(path.glob("*.txt")):
        texts.append(f.read_text(encoding="utf-8", errors="ignore"))
    full_text = "\n".join(texts)
    words = full_text.split()
    return full_text, len(words)


def main():
    bruk_path = Path("data/sources/bruk/data/good")
    if not bruk_path.exists():
        print("BrUK corpus not found at data/sources/bruk/data/good")
        sys.exit(1)

    print("Loading BrUK corpus...")
    full_text, word_count = load_bruk_corpus(bruk_path)
    char_count = len(full_text)
    print(f"  Texts loaded: {len(list(bruk_path.glob('*.txt')))}")
    print(f"  Total words: {word_count:,}")
    print(f"  Total chars: {char_count:,}")
    print(f"  Avg chars/word: {char_count/word_count:.2f}")
    print()

    # Load tokenizers
    tokenizers = {}
    for name, config in TOKENIZERS.items():
        try:
            tokenizers[name] = load_tokenizer(config)
            print(f"  Loaded: {name}")
        except Exception as e:
            print(f"  Skipped {name}: {e}")

    print()
    print("=" * 70)
    print(f"{'Tokenizer':<14} {'Tokens':>10} {'Fertility':>10} {'Paper':>8} {'Delta':>8} {'Improvement':>12}")
    print("=" * 70)

    results = []
    for name, tok in tokenizers.items():
        print(f"  Counting {name}...", end=" ", flush=True)
        token_count = count_tokens(tok, full_text)
        fertility = token_count / word_count
        paper_val = PAPER_FERTILITY.get(name)
        delta = f"{fertility - paper_val:+.2f}" if paper_val else "—"
        improvement = ""
        if name == "o200k_base":
            cl100k_count = results[0]["total_tokens"] if results else None
            if cl100k_count:
                improvement = f"-{(1 - token_count/cl100k_count)*100:.0f}%"

        print("done")
        print(f"  {TOKENIZERS[name]['paper_name']:<14} {token_count:>10,} {fertility:>10.2f} {paper_val or '—':>8} {delta:>8} {improvement:>12}")

        results.append({
            "tokenizer": name,
            "model_name": TOKENIZERS[name]["paper_name"],
            "total_tokens": token_count,
            "total_words": word_count,
            "fertility": round(fertility, 3),
            "paper_fertility": paper_val,
            "chars_per_token": round(char_count / token_count, 2),
        })

    print("=" * 70)
    print()

    # Cost projection
    print("=== COST PROJECTION (per 1M words of Ukrainian legal/gov text) ===")
    print()
    rates = {
        "cl100k_base": {"input": 0.50, "output": 1.50, "model": "GPT-3.5 Turbo (legacy)"},
        "o200k_base": {"input": 2.50, "output": 15.00, "model": "GPT-5.4"},
        "llama4": {"input": 0.00, "output": 0.00, "model": "Llama 4 (self-hosted)"},
        "qwen3": {"input": 0.00, "output": 0.00, "model": "Qwen 3 (self-hosted)"},
        "mistral": {"input": 0.10, "output": 0.30, "model": "Mistral Small"},
    }

    for r in results:
        rate = rates.get(r["tokenizer"], {})
        if rate.get("input", 0) > 0:
            cost_per_1m_words = (r["fertility"] * 1_000_000 / 1_000_000) * rate["input"]
            print(f"  {rate['model']:<25} {r['fertility']:.2f} tok/word × ${rate['input']}/1M = ${cost_per_1m_words:.2f} per 1M words input")

    # Save results
    output_path = Path("data/results/bruk_replication.jsonl")
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
