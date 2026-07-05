# Study 03: E-Commerce RAG Benchmark

1,536 products from Rozetka (Ukraine's largest online retailer) across 10 categories, with 145 deterministic queries.

## Pipeline

```bash
# 1. Build knowledge base from API data
python build_kb.py

# 2. Generate queries with expected answers
python queries.py

# 3. Run tokenization + compression benchmark
HF_TOKEN=... python run.py
```

## Data

- `data/rozetka_products.json` — raw API data (title, price, specs, reviews)
- `data/knowledge_base.parquet` — structured KB documents
- `data/queries.json` — 145 queries with deterministic expected answers
- `results/token_comparison.parquet` — tokenization results (6 tokenizers × 3 languages)
- `results/accuracy_validation.parquet` — factual accuracy after compression
- `results/confidence_intervals.json` — bootstrap 95% CI

## Query Types

| Type | Count | Example |
|------|-------|---------|
| Price lookup | 50 | "Скільки коштує BOSCH BGC05AAA1?" |
| Budget filter | 27 | "Порадь пилосос до 5000 грн" |
| Brand filter | 20 | "Покажи всі Dyson" |
| Comparison | 18 | "Що краще: Samsung чи LG?" |
| Top-3 rating | 10 | "Топ-3 навушники за відгуками" |
| Cheapest | 10 | "Найдешевший ноутбук?" |
| Most expensive | 10 | "Найдорожчий телевізор?" |
