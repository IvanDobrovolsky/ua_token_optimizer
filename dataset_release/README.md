---
language:
  - uk
  - sr
  - kk
  - az
  - ro
  - en
license: apache-2.0
task_categories:
  - text-classification
  - token-classification
tags:
  - tokenization
  - multilingual
  - cyrillic
  - benchmark
  - ukrainian
  - rag
  - prompt-compression
pretty_name: "Cyrillic Tokenization Overhead Benchmark"
size_categories:
  - 1K<n<10K
---

# Cyrillic Tokenization Overhead Benchmark

This dataset accompanies the paper *"Beyond Two Bytes per Letter: Tokenization Overhead in Cyrillic AI Systems"* submitted to the MRL Workshop at EMNLP 2026. It contains all the data needed to reproduce the paper's three studies, along with a balanced BPE tokenizer trained as part of the research.

## What's inside

| Directory | What it contains |
|-----------|-----------------|
| `study01_corpus_benchmark/` | Tokenization fertility measured on the BrUK corpus (1.34M Ukrainian words) and Brown corpus (1.23M English words) across 9 commercial tokenizers |
| `study02_dictionary_benchmark/` | Cyrillic-vs-Latin tokenization costs for 5 languages totaling 8.37M word forms |
| `study03_ecommerce_rag/` | A 1,536-product Ukrainian e-commerce knowledge base with 145 queries, token counts, and accuracy validation |
| `balanced_tokenizer/` | Balanced BPE tokenizers at 4 vocab sizes + 11 sweep configs |
| `evaluation/` | Held-out test data, balanced tokenizer results (Tables 5--6), word-level fertility, bootstrap CIs, and merge candidate analysis (Appendix B) |
| `scripts/` | Training and evaluation script for the balanced tokenizer experiment |

## Study 1 -- Corpus benchmark

We tokenized the BrUK corpus (Maksymenko & Turuta, 2025) with nine commercial tokenizers and recorded tokens-per-word (fertility). The English baseline uses the Brown corpus accessed via NLTK. Word counting follows the paper's convention where punctuation counts as a separate token (`[\w]+|[^\w\s]`).

- `fertility.parquet` -- one row per tokenizer per corpus: tokenizer name, label, corpus (bruk_uk or brown_en), total tokens, total words, fertility. Includes Claude 4.5/4.6 (UK only, measured via API).
- `vocab_analysis.parquet` -- Cyrillic vocabulary size and average characters per Cyrillic entry for each tokenizer

The BrUK and Brown corpora are not included here. BrUK can be downloaded from [brown-uk/corpus](https://github.com/brown-uk/corpus); Brown is available via NLTK.

## Study 2 -- Dictionary benchmark

We compiled word-form dictionaries for five languages that have both standardized Cyrillic and Latin orthographies, tokenized every word in both scripts, and compared the cost.

| Language | Word forms | Script situation | Source |
|----------|-----------|------------------|--------|
| Ukrainian | 2,787,452 | Cyrillic-only | [lang-uk dictionary](https://github.com/lang-uk/ukrainian-word-stress-dictionary) |
| Serbian | 2,051,643 | Both scripts in active use | [turanjanin/serbian-language-tools](https://github.com/turanjanin/serbian-language-tools) |
| Moldovan | 1,555,360 | Switched to Latin (Romanian) | [Wiktionary dump](https://dumps.wikimedia.org/) |
| Kazakh | 1,173,925 | Mid-transition to Latin | [taem/hunspell-kk](https://github.com/taem/hunspell-kk) |
| Azerbaijani | 801,603 | Switched to Latin in 2001 | [AzadSafique/hunspell-az_AZ](https://github.com/AzadSafique/hunspell-az_AZ) |

Files:

- `five_languages.parquet` -- summary table with columns: language, tokenizer, latin_tokens, cyrillic_tokens, cyrillic_penalty_pct, status (5 languages x 6 tokenizers = 30 rows)
- Individual `{language}.parquet` files with per-tokenizer, per-script breakdowns
- `romanization_full.csv` -- Ukrainian tokenization across four scripts (Cyrillic, KMU 55, DSTU 9112 System A, DSTU 9112 System B) and six tokenizers

## Study 3 -- E-commerce RAG benchmark

A production-scale benchmark built from 1,536 real product listings retrieved from Rozetka, Ukraine's largest online retailer.

**Knowledge base** (`knowledge_base.parquet`):
1,536 products across 10 categories (headphones, smartphones, laptops, vacuum cleaners, TVs, routers, monitors, washing machines, refrigerators, tablets). Each row contains the product ID, title, price in UAH, brand, rating, review count, category, and a full-text document suitable for RAG retrieval.

**Queries** (`queries.json`):
145 deterministic queries in seven types -- price lookup (50), budget filter (27), brand search (20), product comparison (18), top-3 by rating (10), cheapest (10), and most expensive (10). Each query includes Ukrainian text, an English translation, a KMU-55 transliteration, and the expected answer derived from the knowledge base.

**Token counts** (`token_comparison.parquet`):
Every query tokenized in three language variants (Ukrainian, English, transliterated) across six tokenizers (o200k, Llama 4, Gemma 4, Qwen 3.5, Mistral Small, Grok), with and without LLMLingua-2 compression at rate 0.5. That's 145 queries x 3 languages = 435 rows.

**Accuracy validation** (`accuracy_validation.parquet`):
For each of the 145 queries, whether the expected value (price, rating, brand name) was present in the retrieved context before and after compression. Of 80 queries where retrieval succeeded, compression preserved all checked values -- zero losses.

**LLM validation** (`llm_validation.parquet`):
End-to-end evaluation: we sent both raw and compressed contexts to Gemini 2.5 Flash and checked whether the model's answer contained the expected value. Result: 74 out of 80 correct in both conditions. The six errors were identical across raw and compressed inputs -- compression caused no additional failures.

## Balanced tokenizer

We trained byte-level BPE tokenizers on equal amounts of English (Brown corpus) and Ukrainian (BrUK corpus) text using the HuggingFace `tokenizers` library with the full 256-byte initial alphabet. We trained at four requested vocabulary sizes (32K, 50K, 100K, 200K); at 200K, BPE converged at 158,184 entries as the training data exhausted available merges. We also trained 11 sweep configurations at 100K vocab varying the Ukrainian data share from 0% to 100%.

The file `tokenizer_balanced.json` can be loaded directly:

```python
from tokenizers import Tokenizer

tok = Tokenizer.from_file("balanced_tokenizer/tokenizer_balanced.json")
tokens = tok.encode("Привіт, як справи?")
print(len(tokens.ids))
```

On held-out test data (5,000 words per language, 80/20 split, seed 42), the 158K balanced tokenizer achieves a UK/EN ratio of 1.30x compared to 2.22x for production o200k (200K vocab) -- fewer vocabulary entries, better allocation.

## Evaluation

- `table5_results.json` -- balanced vs production tokenizer results (Table 5)
- `table6_sweep_results.json` -- training data balance sweep at 100K vocab (Table 6)
- `bootstrap_results.json` -- 95% bootstrap confidence intervals (10,000 resamples)
- `word_level_fertility.csv` -- per-word token counts for 5,000 Ukrainian test words across all configs (Figure 6)
- `held_out_en.txt`, `held_out_uk.txt` -- held-out test words (5,000 each)
- `appendix_b_merge_candidates.json` -- top expensive Ukrainian words on Qwen 3 (Appendix B): top-100 savings = 7.6%, top-500 = 18.1% of freq-weighted tokens

## Data collection and ethics

The BrUK and Brown corpora are not redistributed; they must be obtained from their original sources ([brown-uk/corpus](https://github.com/brown-uk/corpus) and NLTK, respectively). Product data from Rozetka was retrieved through the public API and contains only factual commercial information (titles, prices, specifications). No personal data is included anywhere in this dataset. Compression evaluation used the Google Gemini 2.5 Flash API. No human subjects were involved.

## Citation

```bibtex
@inproceedings{dobrovolskyi2026twobytes,
  title={Beyond Two Bytes per Letter: Tokenization Overhead in Cyrillic {AI} Systems},
  author={Dobrovolskyi, Ivan},
  booktitle={Proceedings of the 6th Workshop on Multilingual Representation Learning (MRL)},
  year={2026}
}
```

## License

Apache 2.0
