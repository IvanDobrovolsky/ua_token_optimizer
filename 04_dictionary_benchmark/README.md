# 04 — Dictionary Benchmark

Definitive romanization experiment on the entire Ukrainian language.

## Data

**lang-uk Word Stress Dictionary**: 2,787,452 unique word forms covering every inflection, grammatical case, conjugation, and derivation in the Ukrainian language. Source: [lang-uk/ukrainian-word-stress-dictionary](https://github.com/lang-uk/ukrainian-word-stress-dictionary).

## Method

Each word tokenized in 4 scripts (Cyrillic, KMU 55, DSTU 9112 A, DSTU 9112 B) across 6 modern tokenizers. 78 million encode operations.

## Implementation

Full Rust (`src/main.rs`) using:
- `tokenizers` crate (HuggingFace) for Llama 4, Gemma 4, Qwen 3.5, Mistral, Grok
- `tiktoken-rs` for o200k_base (GPT-5.4)
- `rayon` for parallelism
- Total runtime: ~260 seconds

## Key Finding

The better a tokenizer handles Cyrillic, the more it loses from romanization. Latinization of Ukrainian fights against the trajectory of AI development.

## Run

```bash
# Requires tokenizer caches in ua_token_optimizer/profiler/tokenizer_cache/
# and dictionary in data/stress.txt
cargo build --release
./target/release/bench
```
