# Findings

## Study 01: Tokenizer Benchmark (BrUK corpus, 1.34M words)

Replication of Maksymenko & Turuta (2025) extended to 2026 models.

### Tokens per word (lower = cheaper)

| Rank | Model | Tok/word | Cyrillic vocab | CPT |
|------|-------|----------|---------------|-----|
| 1 | Llama 4 Scout | 1.74 | 1,439 | 3.5 |
| 2 | Gemma 4 / Gemini | 1.84 | 13,395 | 4.8 |
| 3 | GPT-4o/5.4 (o200k) | 1.96 | 14,208 | 4.4 |
| 4 | Mistral Small | 2.01 | 748 | 3.2 |
| 5 | Qwen 3.5 | 2.01 | 1,194 | 3.5 |
| 6 | Grok (xAI) | 2.27 | 3,068 | 3.7 |
| 7 | Claude 4.5/4.6 | 2.42 | unknown | 2.4 |
| 8 | Qwen 3 | 2.82 | 496 | 2.8 |
| 9 | GPT-3.5/4 (cl100k) | 3.33 | 729 | 3.1 |

### Key findings
- Cyrillic token count is NOT predictive for byte-level BPE: Llama 4 has 1,439 tokens but ranks #1
- Gemma 4 = Gemini 2.5 tokenizer (same 262K SentencePiece vocab)
- cl100k → o200k was a 41% improvement (only major tokenizer upgrade since GPT-3.5)
- Qwen 3 → 3.5 improved 29% (rebuilt tokenizer)
- No further improvement since GPT-4o launch (mid-2024) for OpenAI models

## Study 02: Ukrainian Business RAG Cost (45 queries, 53 KB docs, 9 services)

### Services benchmarked
Nova Poshta (8 docs), PrivatBank (5), Monobank (5), Diia (6), Kyivstar (4), Rozetka (6), Ukrzaliznytsia (4), Lapathoniia (2), Legal codes (13).

### Architecture
Per-service isolated retrieval (ServiceRouter) — each query searches only its own service's KB. Matches production architecture.

### Token ratios in RAG context (lower = cheaper)

| Model | Avg tokens/query | UK/EN ratio | Language tax at 1M queries/mo |
|-------|-----------------|-------------|-------------------------------|
| Llama 4 (DeepInfra $0.08/1M) | 896 | 1.30x | +$16 |
| Gemma 4 (Google $0.15/1M) | 982 | 1.34x | +$36 |
| GPT-5.4 ($2.50/1M) | 1,006 | 1.47x | +$788 |
| Qwen 3.5 ($0.065/1M) | 1,058 | 1.43x | +$20 |
| Mistral Small ($0.10/1M) | 1,102 | 1.51x | +$36 |
| Grok ($1.25/1M) | 1,204 | 1.71x | +$615 |
| Claude Haiku ($1.00/1M) | 1,271 | 1.63x | +$485 |
| Claude Sonnet ($3.00/1M) | 1,271 | 1.63x | +$1,456 |

### Key findings
- RAG ratios (1.3-1.7x) are lower than corpus ratios (1.7-2.3x) because KB content contains Latin terms (API, URLs, product codes) that tokenize identically
- Context is 90%+ of input token cost — optimizing retrieved context has the highest ROI
- Cheapest total cost: Qwen 3.5 Flash ($69/mo at 1M queries)
- Cheapest language tax: Llama 4 via DeepInfra (+$16/mo)
- Most expensive: Claude Sonnet 4.6 ($3,812/mo, +$1,456 language tax)

## Study 03: Optimization (in progress)

### Stage 1: Token reduction (BrUK corpus, local, free)
Techniques being benchmarked:
1. Transliteration (Cyrillic → Latin)
2. Filler word removal
3. Vocabulary-aware synonym replacement
4. Extractive context compression

### Stage 2: Quality impact (RAG corpus, API calls)
Only techniques that pass Stage 1 proceed to quality evaluation.
- Model: Gemini 2.5 Flash (cheapest API)
- Judge: Claude Opus 4.6 (blind evaluation)
- Human validators: 2 independent reviewers on 20% subset
