# LLMLingua-UA: Ukrainian-Tuned Prompt Compression

Fine-tuned LLMLingua-2 for Ukrainian language. Trained on BrUK corpus compression labels.

## Pipeline

```bash
# Step 1: Generate compression labels (~$3.60 API cost)
python scripts/01_generate_labels.py

# Step 2: Fine-tune XLM-RoBERTa (CPU, ~2-4 hours)
python scripts/02_train.py

# Step 3: Compare generic vs UA on RAG benchmark
python scripts/03_evaluate.py
```

## Method

1. **Label generation:** Claude Opus compresses each BrUK text. Align original ↔ compressed to get per-token keep/drop labels.
2. **Training:** Fine-tune from `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` checkpoint on Ukrainian labels. Token classification (binary: keep=1, drop=0).
3. **Evaluation:** Compare generic LLMLingua-2 vs LLMLingua-UA on Study 02 RAG benchmark (45 queries, 8 services).

## Data

- Training: BrUK corpus, ~1,400 texts, balanced genres
- Evaluation: Study 02 RAG (separate dataset — no train/eval leakage)
