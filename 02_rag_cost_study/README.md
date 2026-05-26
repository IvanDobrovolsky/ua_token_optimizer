# 02 — Ukrainian Business RAG Cost Study

Measures tokenization cost of real-world Ukrainian RAG queries across 9 services.

## Data

### Knowledge Base (53 docs across 9 services)
Each service has an isolated knowledge base (no cross-service retrieval), matching production architecture.

| Service | Docs | Source |
|---------|------|--------|
| Nova Poshta | 8 | Official terms of service PDF, tariffs page |
| PrivatBank | 5 | Deposit conditions, credit terms, FOP services |
| Monobank | 5 | Tariff PDF (21.05.2026), API docs |
| Diia | 6 | Portal service descriptions, AI assistant page |
| Kyivstar | 4 | Support articles, tariff plans |
| Rozetka | 6 | AI assistant capabilities, return policy |
| Ukrzaliznytsia | 4 | Refund rules (2026), passenger rights |
| Lapathoniia | 2 | Platform docs, model specifications |
| Legal codes | 13 | Labor/Family/Tax Code articles, CMU resolutions |

### Queries (45 total)
6 queries per service (3 for Lapathoniia). Each query has Ukrainian + English pair for ratio calculation. Scenarios based on real use cases observed on service websites and FAQ pages.

## Retrieval

Multilingual sentence-transformer embeddings (paraphrase-multilingual-MiniLM-L12-v2) with cosine similarity, top-3 retrieval. ServiceRouter ensures each query only searches its own service's KB.

## Outputs

- `results/token_counts.parquet` — 405 rows (45 queries x 9 tokenizers)
- `results/cost_analysis.parquet` — cost projections at 10K/100K/1M queries/month

## Run

```bash
make rag
# or directly:
uv run python 02_rag_cost_study/run.py
```
