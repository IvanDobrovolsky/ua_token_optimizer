# Rebuild after the MRL 2026 rejection

Everything in `05_`–`09_` was written in September 2026 to replace results the
original submission got wrong. The original directories `01_`–`04_` are left in
place; where a number differs, the rebuilt directory is authoritative.

## Why the rebuild was necessary

**Two measurement bugs invalidated the central claims.**

`ua_token_optimizer/tokenizers.py::analyze_vocab` decoded byte-level BPE
vocabulary entries with `.encode("latin1")`. That raises `UnicodeEncodeError`
for any entry containing a character at U+0100 or above — which includes the
`Ġ` leading-space marker and the second UTF-8 byte of Cyrillic р–я — and the
entry was silently skipped. tiktoken and SentencePiece vocabularies decoded
correctly, so only byte-level BPE was affected and the error looked systematic
rather than random.

| Tokenizer | Published | Correct |
|---|---|---|
| Llama 4 Scout | 1,439 | 22,832 |
| Qwen 3.5 | 1,194 | 18,580 |
| Mistral Small | 748 | 7,685 |
| Qwen 3 | 496 | 4,122 |

The consequence was not only wrong numbers. The paper built a whole discussion
around Llama 4 being an anomaly — lowest overhead with almost no Cyrillic
vocabulary. Llama 4 in fact has the *most* Cyrillic vocabulary of the eight tokenizers
with public vocabularies.

`03_ecommerce_rag/build_kb.py` never de-duplicated. `rozetka_products.json`
holds 2,150 records for 1,071 distinct product ids, so the published "1,536
products" knowledge base is 768 products listed twice, and every brand-query
expected `count` is exactly twice the truth.

## What each new directory does

| Directory | Replaces | Contents |
|---|---|---|
| `05_downstream/` | the proof-of-concept tokenizer | 3 GB FineWeb-2/FineWeb corpora, 10 properly trained tokenizers, small-LM training and bits-per-byte evaluation |
| `07_rag_v2/` | Study 3 | de-duplicated benchmark, compression baselines, duplication control |
| `08_study1_v2/` | Study 1 | corrected vocabulary analysis, bootstrap CIs, allocation measures |
| `09_study2_v2/` | Study 2 | per-tokenizer script matrix, Moldovan orthography sensitivity |

## Running it

Everything uses `venv/bin/python` (torch 2.12 + MPS, transformers 5.9,
tokenizers 0.22, tiktoken, llmlingua). `HF_TOKEN` is read from `/etc/secrets/hf`.

```bash
# Study 1 — fertility and vocabulary allocation           (~25 min)
venv/bin/python 08_study1_v2/run.py

# Study 2 — script matrix and Moldovan sensitivity        (~20 min)
venv/bin/python 09_study2_v2/romanization_tables.py
venv/bin/python 09_study2_v2/moldovan_sensitivity.py

# Study 3 — de-duplicated RAG benchmark                   (~45 min)
venv/bin/python 07_rag_v2/01_build_kb_and_queries.py
venv/bin/python 07_rag_v2/02_retrieve_compress.py
venv/bin/python 07_rag_v2/03_duplication_effect.py

# Tokenizers — 3 GB download, then 10 tokenizers          (~1 h)
TARGET_GB=3 venv/bin/python 05_downstream/scripts/00_fetch_corpus.py uk en
BUDGET_GB=2 venv/bin/python 05_downstream/scripts/02_train_tokenizers.py
venv/bin/python 05_downstream/scripts/04_eval_tokenizers.py

# Language models — the long one                          (~9 h on an M1 Max)
TRAIN_CHARS_M=400 venv/bin/python 05_downstream/scripts/03_prepare_lm_data.py
TOKEN_BUDGET_M=40 BATCH=8 ACCUM=4 SEQ=512 N_LAYER=6 D_MODEL=384 N_HEAD=6 D_FF=1024 LR=8e-4 \
  venv/bin/python 05_downstream/scripts/05_train_lm.py \
  uk050_v32k uk000_v32k uk010_v32k uk100_v32k uk025_v32k
venv/bin/python 05_downstream/scripts/06_eval_lm.py
```

Every step is idempotent: existing corpora, tokenizers, token bins and
checkpoints are reused rather than rebuilt.

## Notes for anyone continuing this

* **Sustained MPS throughput is far below the cold-start rate.** A fresh
  benchmark reports ~11K tok/s for the 42M-parameter configuration; the
  sustained rate after an hour is ~3K. Size runs from a sustained measurement,
  not a cold one. Training also stalls badly if the machine is under memory
  pressure — the process gets paged out and never recovers its working set.
  Run one heavy job at a time.
* **Tokenizer training peaks around 7 GB of RAM per 1 GB of text budget.**
* The held-out evaluation splits live in `05_downstream/heldout/` and are
  deterministic: regenerating them from the final corpus shard reproduces them
  byte for byte.
* The paper's tables are generated from these result files by
  `../ua-token-optimizer-paper/latex/build_tables.py`. Do not transcribe
  numbers into the manuscript — the original submission did, and the paper
  ended up disagreeing with its own released data in several places.

## Finishing Section 7

The language-model runs are the only incomplete piece. Once
`05_downstream/checkpoints/` holds a `.pt` for each condition:

```bash
venv/bin/python 05_downstream/scripts/06_eval_lm.py     # writes results/lm_eval.csv
cd ../ua-token-optimizer-paper/latex
python3 build_tables.py        # table_lm.tex switches from placeholder to data
python3 make_figures.py        # emits fig_lm.pdf
python3 verify_claims.py       # must stay at 0 failures
latexmk -lualatex main.tex
```

Then add the §7 results prose and a `\includegraphics{figures/fig_lm.pdf}`
figure, and re-check that the body still ends by page 8 (References must start
on page 9 or earlier).

**Do not run the evaluation while training is in progress.** Both use MPS, and
the contention triggers `kIOGPUCommandBufferCallbackErrorImpactingInteractivity`
faults — one earlier run logged 107 of them and was discarded rather than
trusted. One GPU job at a time.

Read the ordering of conditions, not the absolute numbers: at 23.2M parameters
and 40M tokens these models are far below compute-optimal, which is stated in
the Limitations.
