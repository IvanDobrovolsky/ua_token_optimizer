# Study 03: E-Commerce RAG Benchmark

2,150 products from Rozetka (Ukraine's largest online retailer) across 13 categories, with 191 deterministic queries.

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
- `data/queries.json` — 191 queries with deterministic expected answers
- `results/token_comparison.parquet` — tokenization results (6 tokenizers × 3 languages)
- `results/accuracy_validation.parquet` — factual accuracy after compression
- `results/confidence_intervals.json` — bootstrap 95% CI

## Query Types

| Type | Count | Example |
|------|-------|---------|
| Price lookup | 65 | "Скільки коштує BOSCH BGS05A220?" |
| Budget filter | 35 | "Порадь пилосос до 5000 грн" |
| Comparison | 26 | "Що краще: Samsung чи LG?" |
| Brand filter | 26 | "Покажи всі Dyson" |
| Top-3 rating | 13 | "Топ-3 навушники за відгуками" |
| Cheapest | 13 | "Найдешевший ноутбук?" |
| Most expensive | 13 | "Найдорожчий телевізор?" |
