# 01 — Tokenizer Benchmark

Replicates and extends Maksymenko & Turuta (2025) tokenization efficiency study using the BrUK corpus.

## Data

- **BrUK corpus**: 1,444 texts, 1.34M words, 7.57M chars. Fetched from [github.com/brown-uk/corpus](https://github.com/brown-uk/corpus) via `make download-corpora`.
- Word counting uses the paper's methodology: `[\w]+|[^\w\s]` regex (punctuation as separate tokens).

## Models tested

cl100k_base (GPT-3.5/4), o200k_base (GPT-4o/5.4), Llama 4 Scout, Gemma 4 / Gemini, Qwen 3, Qwen 3.5, Mistral Small, Grok (xAI). Claude counted via API.

## Outputs

- `results/fertility.parquet` — tokens per word for each tokenizer on BrUK
- `results/vocab_analysis.parquet` — Cyrillic vocabulary coverage (token count, CPT, BPT)

## Run

```bash
make benchmark
# or directly:
uv run python 01_tokenizer_benchmark/run.py
```
