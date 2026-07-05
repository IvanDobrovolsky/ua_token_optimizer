# Ukrainian Token Optimizer

Measuring and mitigating the tokenization overhead for Ukrainian AI systems.

## Studies

```
01_tokenizer_benchmark/   BrUK corpus (1.34M words), 9 tokenizers, Maksymenko & Turuta (2025) replication
02_dictionary_benchmark/  5 languages (8.4M words), Rust benchmark, script tax = training data
03_ecommerce_rag/         1,536 Rozetka products, 145 queries, deterministic accuracy evaluation
04_optimization/          LLMLingua-2 compression, training attempts (v1-v6), tokenizer surgery
```

## Key Findings

- Ukrainian text costs 68–121% more tokens than English on modern tokenizers (up to 220% on cl100k)
- Romanization (Latin script) increases cost by 2–19% on modern tokenizers
- Prompt compression (LLMLingua-2) saves 47–49% with no factual accuracy loss
- A balanced BPE tokenizer reduces the overhead from 2.22× to 1.30× at same vocab size
- Compressed Ukrainian reaches parity with uncompressed English on most tokenizers

## Shared Utilities

- `ua_token_optimizer/` — tokenizer loading, RAG retriever, pricing data
- `ua_token_optimizer/profiler/` — Rust-based corpus profiler (parallel, Rayon)

## Requirements

```bash
pip install -r requirements.txt
# For Study 02 (Rust benchmark):
cargo build --release -p ua-dict-bench
```

## Data

- BrUK corpus: download via `01_tokenizer_benchmark/download_bruk.sh`
- Rozetka products: fetched via `rozetka-api` package (see `03_ecommerce_rag/`)
- HuggingFace dataset: `idobrovolskyi/cyrillic-vs-latin-tokenization`
