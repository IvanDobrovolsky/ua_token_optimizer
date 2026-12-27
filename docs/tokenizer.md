# Tokenizer work

The brief for whoever builds the tokenizer part of the study, the `allocation` and `lm` steps. It covers the
questions, the work they build on, what exists, what is wrong with it, and what to build, in order. Each item has
the check that ends it. [AGENTS.md](../AGENTS.md) and [overview.md](overview.md) apply throughout; read them first.

## Questions

Users cannot change their tokenizer, but model builders can. This part measures two things: what giving Ukrainian a
share of a tokenizer's training text buys Ukrainian, and what it costs everyone else.

| # | Question | Items |
|---|---|---|
| T1 | How does Ukrainian's share of the training text change its cost on parallel text, and where does the gain flatten? | W1, W2, W4 |
| T2 | What does that share cost English and the other languages, against production tokenizers of the same size? | W1, W5 |
| T3 | Does Russian, which shares the script, lower Ukrainian's cost? Is the effect Russian's, or that of Cyrillic text in general? | W2, W3 |
| T4 | Which vocabulary measure tracks Ukrainian's cost when only the training text changes? | W6 |
| T5 | Do language models trained on these tokenizers show the same at equal compute and equal text? | W7, after D1 |

All three reviews of the July 2026 version ([reviews.md](reviews.md)) asked for T5: a language model trained on the
balanced tokenizer.

## Prior work

Most of this has been done at scale for other languages. What is left here is three things:
- the Ukrainian curve at low shares, on parallel text;
- its price against production tokenizers;
- the Russian spillover.

Read these papers before designing anything, and credit what they measured as theirs.

| Work | What it did | Label |
|---|---|---|
| Meister, Altıntaş & Bosselut 2026, arXiv 2610.12144 | 123 models of 1.27B parameters, 54 tokenizers, 31 languages including Ukrainian (0.8% of the training data) and Russian (18.1%). Corpus, token budget and optimisation are fixed, with byte-matched retraining. Leaving a language out of tokenizer training raises its bits per byte; a larger share does not always help. | [verified] |
| Paniv et al. 2026 (Lapa), UNLP 2026 | Gemma-3-12B's tokenizer adapted to Ukrainian: 1.5 times fewer tokens, full benchmarks | [verified] |
| Serval 2026 | a sweep of one language's share of the tokenizer training text, for French | [verified] |
| Kiulian et al. 2025, UNLP 2025 | a Ukrainian–English parity tokenizer | [agent-reported] |
| Foroutan et al. 2025, arXiv 2508.04796 | parity-aware BPE | [agent-reported] |
| Serval, Zenodo 10.5281/zenodo.25139330 | parity-aware tokenizers for the 24 EU languages and 10 others | [agent-reported] |
| Altıntaş & Raffel 2026 (MoTo), arXiv 2611.11027 | per-language tokenizers merged into one vocabulary | [agent-reported] |
| von Rad et al. 2026, arXiv 2611.27491 | 39 models of 1B parameters that differ only in the tokenizer | [agent-reported] |

[verified] rows were read in full in November 2026; [agent-reported] rows come from their abstracts.

## What exists

- **Tokenizers** (`runs/tokenizers/`, `make allocation-train`): byte-level BPE with o200k's pre-tokenization.
  - **Bilingual**, trained on 2 GiB of FineWeb-2 Ukrainian and FineWeb English:
    - Ukrainian at 0, 10, 25, 50, 75 and 100%, with 32,768 entries;
    - 50% with 65,536, 131,072 and 200,000 entries;
    - 0% with 200,000.
  - **Multilingual**, trained on 1,200 MiB of ten languages with 131,072 entries. The other languages are weighted by
    natural size to the power 0.3.
    - Ukrainian at 0, 2, 5, 10 and 20%;
    - at 5%, with and without Russian, three variants each.
    - `ml_uk05` and `ru_with_s0` are the same condition.
- **Language models** (`runs/checkpoints/`, `make lm-train`): 23.2M parameters, on the 32K tokenizers at 0, 10, 25,
  50 and 100% Ukrainian, 40M tokens each. The 75% stream is prepared, but its model was never trained.
- **Results:** `allocation_bilingual.csv`, `allocation_multilingual.csv`, `allocation_shared_tokens.csv` and
  `lm_eval.csv`.

The bilingual tokenizers with 200,000 entries, on BrUK against Brown (`results/allocation_bilingual.csv`):
- English-only, Ukrainian costs 3.50 times English's tokens per word; with half Ukrainian training text, 1.13 times.
- The production tokenizers range from 1.68 (Llama 4) to 3.20 (cl100k).
- English bytes per token on FineWeb fall from 4.856 to 4.762 with half Ukrainian text, so English takes 2.0% more
  tokens.

## What is wrong now

| # | Problem | Where | Fixed by |
|---|---|---|---|
| P1 | Parity, Gini and Ukrainian's rank across languages come from bytes per token, which grows with UTF-8 width (1 to 3 bytes a character). On FLORES-200, removing Russian makes parity worse, while these columns say better. [agent-reported] | `allocation/multilingual.py:38-43` | W1 |
| P2 | Ukrainian and English are compared on different texts, per word. Per-word ratios overstate cost, because Ukrainian needs fewer words for the same content. Llama 4's tokens-per-word ratio is 1.68 (`results/overhead_fertility.csv`), but its FLORES devtest parity is 1.54 (`results/romanization_languages.csv`). | `allocation/evaluate.py` | W1 |
| P3 | The bilingual evaluation has no intervals. | `allocation/evaluate.py` | W1 |
| P4 | The three "seeds" are 40 MiB offsets into ordered pools, not samples. Their windows overlap (English by up to 90%), and the Chinese pool's mix of scripts drifts along the file. So their spread is not sampling variance. [agent-reported] | `allocation/config.py:82`, `allocation/train.py:97` | W2 |
| P5 | `shared_tokens` counts a token as shared after one occurrence in 3M characters, and labels any token seen in English as script-neutral first. In the arm without Russian, it counts tokens as "shared with Russian" although the vocabulary never saw Russian. It describes, but cannot separate sharing from competition. [agent-reported] | `allocation/shared_tokens.py` | W6 |
| P6 | The models are matched on tokens, not on text. 40M tokens cover about 32M characters of each language for `uk000_v32k` and 80M for `uk050_v32k`: 40M divided by 1/c_uk + 1/c_en, with the characters per token c of `results/lm_eval.csv`. On held-out FineWeb text, the five models rank by bits per byte in that same order, in both languages. [verified] | `lm/train.py` | W7 |
| P7 | 23.2M parameters trained on 40M tokens is far below compute-optimal. Belebele scores 0.21 to 0.24, at or below chance (0.25). [verified] | `results/lm_eval.csv` | W7 |
| P8 | SIB-200 inputs are cut at 128 tokens. `uk000_v32k` cuts 112 of the 204 Ukrainian test sentences (the longest has 362 tokens), and `uk100_v32k` one English sentence; the other tokenizers cut none. [verified] | `lm/evaluate.py:74` | W7 |
| P9 | Belebele keeps only the last 448 tokens of passage and question, so a tokenizer that needs more tokens loses more of the passage. | `lm/evaluate.py:124` | W7 |
| P10 | One pretraining seed, one learning rate for every condition, 32K vocabularies only and no 75% model. The baseline is our English-only tokenizer, not a production one. | `lm/config.py` | W7 |

## What to build

Do W0 first and W1 next, then W2, W3 and W4 in any order, then W5 and W6. W7 waits for decision D1. An item is done
when its check passes. Its numbers go in `results/`, and its method in `docs/overview.md` §4–5.

### W0. Reproduce what exists

Run `uv sync`, `make data`, `make allocation-corpus` (11.4 GiB of text at the pinned revisions), `make allocation-train`,
`make allocation-evaluate` and `make allocation-multilingual`.

**Check:** `git diff results/` is empty, which shows that tokenizer training reproduces on your machine. If it does
not, stop and report it, because every later number depends on it.

### W1. Parity on parallel text for every tokenizer (T1, T2; P1–P3)

- **New script** `allocation/parity.py` (`make allocation-parity`):
  - It counts tokens of FLORES-200 dev and devtest in the ten languages of the multilingual corpus, for every
    bilingual, multilingual and production tokenizer.
  - It reads the sentences with `corpora.flores` and counts each on its own, as `romanization/languages.py` does.
  - FLORES codes: `ukr_Cyrl`, `rus_Cyrl`, `bul_Cyrl`, `deu_Latn`, `fra_Latn`, `spa_Latn`, `pol_Latn`, `zho_Hans`,
    `arb_Arab` and `eng_Latn`.
- **Output** `results/allocation_parity.csv`:
  - columns: split, tokenizer, language, tokens, and the premium against English on the same sentences;
  - the premium gets a 95% interval from 2,000 resamples of the sentences, drawn tokenizer by tokenizer, then language
    by language.
- Remove `parity_ratio`, `gini` and `uk_rank` from `allocation/multilingual.py`. Keep its held-out bytes per token, but
  draw no conclusion from the Chinese held-out text (P4).
- Give `allocation/evaluate.py` intervals by resampling texts, as `overhead/fertility.py` does.

**Check:**
- For the production tokenizers, the Ukrainian premium equals `parity_cyrillic` in `results/romanization_languages.csv`
  for the same split.
- For the trained tokenizers, the November audit measured the FLORES premiums below, on dev and devtest together
  [agent-reported]. Reproduce them, or explain the difference.

| Tokenizers | Ukrainian share | Ukrainian against English |
|---|---|---|
| bilingual, 32,768 entries | 0, 10, 25, 50, 75, 100% | 5.04, 1.48, 1.30, 1.16, 1.04, 0.56 |
| multilingual, 131,072 entries | 0, 2, 5, 10, 20% | 2.043, 1.464, 1.326, 1.232, 1.146 |

### W2. Replicates that are samples (T1, T3; P4)

- **Sampling:** in `train.multilingual_text`, draw documents at random from the pool outside the held-out text. Seed
  the generator from `ua_token_optimizer.config.SEED` and the replicate number; this replaces skipping 40 MiB per
  seed.
- **Rename** `seed` to `replicate`, and remove `SKIP_PER_SEED`.
- **Train 18 tokenizers,** with no duplicate condition:
  - three replicates of each share (0, 2, 5, 10, 20%);
  - three replicates without Russian, at 5%.

**Check:**
- `allocation_parity.csv` gives every share a spread over replicates.
- Removing Russian has an interval for Ukrainian over replicates and sentences.
- For reference, the November audit found 3.24% more Ukrainian tokens without Russian on FLORES, 95% interval 3.06
  to 3.41 [agent-reported].

### W3. What Russian does (T3)

- **Code:** add `give_to` to `Condition`. In `train.mix`, the dropped language's bytes then go to that language,
  instead of being spread over the rest.
- **Train 12 tokenizers:** four conditions, three replicates each.
  - 5% Ukrainian, Russian's bytes given to Bulgarian, which keeps the Cyrillic total;
  - 5% Ukrainian, no Bulgarian;
  - 5% Ukrainian, neither Russian nor Bulgarian;
  - 0% Ukrainian, no Russian.

**Check:** one table of Ukrainian's FLORES premium per condition says whether the spillover comes from Russian or
from Cyrillic text in general.

### W4. Where the gain flattens, and the vocabulary size (T1)

- **Bilingual, 32,768 entries:** add 2% and 5%, since the curve has no point between 0 and 10%.
- **Bilingual, 131,072 entries:** 0, 2, 5, 10 and 20%, to match the multilingual vocabulary. 50% exists already as
  `uk050_v128k`.

**Check:** both curves are in `allocation_parity.csv`, with the share of the gap to parity each point closes. For
reference, in the multilingual sweep the audit found that 2% closes 55% of that gap, 5% 69%, 10% 78% and 20% 86%
[agent-reported].

### W5. The price for English and the other languages (T2)

- **New script** `allocation/tradeoff.py`. For every trained and production tokenizer, it reports:
  - Ukrainian's FLORES premium;
  - English tokens per FLORES sentence;
  - the total tokens of the same content over the ten languages.
- **Output:** `results/allocation_tradeoff.csv`.

**Check:** the table answers two questions at 131,072 and 200,000 entries:
- how many more English tokens a given Ukrainian premium costs;
- where each production tokenizer sits against the trained curve.

The existing 200,000-entry pair gives one point already. Half Ukrainian text takes Ukrainian from 3.50 to 1.13 times
English's tokens per word, and costs English 2.0% more tokens on FineWeb (`results/allocation_bilingual.csv`).

### W6. The vocabulary that tracks the cost (T4; P5)

- **New script** `allocation/vocabulary.py`. For every distinct trained tokenizer:
  - it computes the overhead step's vocabulary measures (`vocabulary` and `coverage` in `overhead/fertility.py`);
  - it correlates each with Ukrainian's FLORES premium, with Spearman's rho, a permutation p and Holm's adjustment, as
    `overhead/fertility.py` does;
  - it writes `results/allocation_vocabulary.csv`.

  Exact enumeration of the permutations is practical only up to about ten tokenizers; beyond that, sample them with a
  seeded generator.
- **`shared_tokens.py`:** call a token shared only above a frequency, and drop the English-first labelling. The audit
  used 10 per million tokens of the other language's held-out text. Otherwise, remove the script and its result.

**Check:** the correlations use each distinct tokenizer once. For reference, among ten distinct multilingual
tokenizers, the audit found these Spearman correlations with BrUK tokens per word [agent-reported]:
- frequency-weighted single-token coverage, −1.000;
- Cyrillic entries, −0.818;
- entries with a Ukrainian-only letter, −0.782.

### W7. Language models (T5; P6–P10), after D1

- **Option A, a check at fixed compute:**
  - give SIB-200 a length that fits the longest test sentence (362 tokens);
  - give Belebele the same characters of context for every tokenizer;
  - train the 75% model and rerun `make lm-evaluate`;
  - report the models as efficiency at fixed compute, and state that they saw different amounts of text.
- **Option B, done properly:**
  - matched compute and matched text (equal training characters per language);
  - a learning-rate sweep per condition and at least three pretraining seeds;
  - models large enough for Belebele to rise above chance;
  - the 200,000-entry tokenizers and one production tokenizer in the same setup.

  Even then, B is a Ukrainian slice of Meister et al. 2026.

**Check:** `lm_eval.csv` holds the new runs with their seeds and intervals, and `docs/overview.md` §5 says what the
models can and cannot show.

## Decisions for the paper's author

| # | Decision | Recommendation |
|---|---|---|
| D1 | Language models: A (check at fixed compute), B (done properly) or C (none in the paper) | A, or C if space is short; the intrinsic results do not need the models |
| D2 | The headline vocabulary | 131,072 and 200,000 entries, which compare with production tokenizers; 32,768 only where the models need it |
| D3 | Release a tokenizer | no: Ukrainian-adapted tokenizers exist already (Kiulian et al. 2025; Lapa) |
| D4 | Other languages | only as the cost side of T2; Chinese only on FLORES |

## Rules

- **AGENTS.md applies:**
  - one script per job, each with a make target;
  - settings in the step's `config.py`;
  - results written by the script that computes them;
  - a test for new logic;
  - `make check` before each commit.
- **Ask first** before downloads, long training runs, installs or deleting files.
- **One heavy job at a time,** under `nice`. Multilingual training peaked at 18 GB of memory, and two jobs on the Apple
  GPU fault.
- **Pin every new input:** a dataset revision in the step's `config.py`.
- **Seeded draws:** random draws come from generators seeded with `ua_token_optimizer.config.SEED`, in a fixed order. A
  change of order is a change of result.
- **Changed results:** when a committed result changes, say what changed and why under Reproduction in
  `docs/overview.md`.

## Setup

- `uv sync`, then W0.
- A Hugging Face account with access to the gated Llama 4 repository (`meta-llama/Llama-4-Scout-17B-16E-Instruct`),
  for its tokenizer. The read token goes in `/etc/secrets/hf`. Without access, leave Llama 4 out and say so.
- Disk: 11.4 GiB of corpora under `data/`, plus tokenizers, held-out text, token streams and checkpoints under `runs/`.
- The existing runs used an Apple-silicon Mac with 32 GB of memory.
