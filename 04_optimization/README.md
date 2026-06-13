# Study 04: Optimization

Prompt compression (LLMLingua-2) and tokenizer surgery experiments.

## Active Scripts

- `llmlingua_ua/scripts/train_v5.py` — best training pipeline (Spacy alignment, VR/AG filtering)
- `llmlingua_ua/scripts/train_v6.py` — mixed training with domain data
- `ua_rules.py` — Ukrainian rule-based post-compression (particles, intensifiers, pro-drop)
- `run.py` — romanization and token reduction benchmarks

## Archive

`archive/` contains earlier training versions (v2-v4) and exploratory scripts.
These are preserved for reproducibility of the training progression documented in the paper.

## Key Results

- Generic LLMLingua-2 achieves 50.8% compression on Ukrainian RAG
- Six fine-tuning attempts (v1-v6) could not beat generic
- Balanced tokenizer reduces UK/EN ratio from 2.25× to 1.32×
