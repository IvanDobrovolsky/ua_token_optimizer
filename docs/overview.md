# Overview

The study measures what Ukrainian costs in LLM tokens and what changes the cost. It has four parts: Ukrainian
against English across current tokenizers, with the vocabulary that explains the gap; Latin script under Ukraine's
three official transliterations, with eight other languages as the contrast; prompt compression on a Ukrainian RAG
benchmark; and tokenizers trained at a controlled Ukrainian share, with small language models on them. The steps
below follow the data; each lists what it reads, what it computes and the rules it keeps.

## Questions

| Step | Question |
|---|---|
| overhead | How many more tokens per word do current tokenizers spend on Ukrainian than on English, and which vocabulary measure tracks it? |
| romanization | Is Ukrainian cheaper in Latin script? How do eight other languages written in Cyrillic or Latin compare? |
| compression | At half the tokens, which compressor keeps the answer to a question about Ukrainian product data? |
| allocation | How does Ukrainian's share of a tokenizer's training text change Ukrainian's cost, bilingually and among ten languages? |
| lm | What does that share do to small language models trained on the same text? |

## Data

| Input | What | Pin | Read by |
|---|---|---|---|
| BrUK | Brown Ukrainian corpus: 1,444 texts in the good, so-so and bad tiers | `brown-uk/corpus` at `71feab7` | overhead, romanization, allocation, lm |
| Brown | NLTK's Brown corpus: 500 files, 57,340 sentences | `nltk/nltk_data` at `18fcb54`, SHA-256 | overhead, allocation, lm |
| FLORES-200 | 997 dev and 1,012 devtest sentences per language | tarball SHA-256 | romanization |
| FineWeb-2, FineWeb | web text: Ukrainian and English for the bilingual corpus, ten languages for the multilingual one | revisions in `allocation/config.py` | allocation, lm, romanization (sizes) |
| Rozetka catalogue | `inputs/rozetka_products.json`: 2,150 records of 1,071 distinct products | tracked as fetched | compression |
| SIB-200, Belebele | topic classification and reading comprehension, Ukrainian and English | revisions in `lm/config.py` | lm |

`make data` downloads BrUK, Brown and FLORES-200. The production tokenizers load at the commits in
`ua_token_optimizer/config.py`; only Llama 4's is gated, so `make reproduce` needs a Hugging Face read token in
`/etc/secrets/hf`.

## 1. overhead

- **fertility**: tokens per word on BrUK (every tier) and Brown (one text per file); a word is a run of word
  characters or one punctuation mark. 95% intervals from 10,000 resamples of the texts, Ukrainian then English for each
  tokenizer in the order of `TOKENIZERS`. Vocabulary measures read every entry that decodes to whole UTF-8 characters:
  Cyrillic entries, entries with a letter only Ukrainian has (і ї є ґ) or only Russian has (ы ъ ё э), their mean
  Cyrillic length. Single-token coverage encodes each BrUK letter-run type once with a leading space: the share of
  types, of running words, and of the 100, 1,000 and 10,000 most frequent. Each measure's Spearman correlation with
  Ukrainian fertility has an exact two-sided permutation p over all 8! orderings, Holm-adjusted across the six.
- **protocol**: o200k on held-out 20% of BrUK's good and so-so texts and of Brown's sentences (5,000 words each):
  words encoded alone, in running text counted by whitespace, and in running text counted with punctuation, and how
  much of the spread each convention makes.

## 2. romanization

- **ukrainian**: every BrUK text in Cyrillic and in KMU 55, DSTU 9112 A and DSTU 9112 B (uklatn). The change in
  tokens has a 95% interval from 2,000 resamples of the texts, one draw per tokenizer in name order, texts in path order.
- **languages**: FLORES-200 dev and devtest, cleaned (NFC, zero-width characters, CSV quoting, repeated spaces), in
  nine languages under their official systems: Ukrainian (three), Russian (ICAO 9303), Belarusian (national 2007),
  Bulgarian (Streamlined, Transliteration Act 2009), Macedonian (official), Serbian (Gaj Latin), Kazakh (Latin 2021);
  Azerbaijani (Cyrillic 1958) and Moldovan (Cyrillic 1967, with a bound most favourable to Cyrillic) go from Latin to
  Cyrillic. Per split: the change in tokens with a 2,000-resample interval, parity against English, Croatian, Bosnian
  and Turkish on the same sentences, the leftover letters of the source script, and each tokenizer's single-token
  coverage of each language.
- **web**: FineWeb-2's training bytes per language and script at its pinned revision.
- **analysis**: agreement of the two splits, Latin's direction per language, the within-language correlation of the
  penalty with coverage, parity ranges and web shares.

The transliterations reproduce the 91 documented cases in `tests/test_transliteration.py`.

## 3. compression

- **knowledge_base**: one document per distinct product (the record with most fields), in ten categories; documents
  under 100 characters are dropped, leaving 789. 144 queries of seven types (price, cheapest, expensive, top 3, budget,
  brand, compare) with answers computed from the knowledge base.
- **retrieve**: multilingual MiniLM embeddings on CPU; each query type retrieves its own number of products. Seven
  methods at a 50% target: none, truncation, random tokens, stopword removal, field pruning, extractive selection,
  LLMLingua-2. A context keeps the answer if the expected values appear in it as strings. Token counts of each context
  and its LLMLingua-2 output on six tokenizers.
- **duplication**: the same queries with each product listed twice, against the deduplicated contexts; McNemar's test.

## 4. allocation

- **corpus**: FineWeb-2 (Ukrainian and the others) and FineWeb's 10B-token sample (English) as text shards: 3 GiB each
  of Ukrainian and English, and 500 MiB per language of ten (English 1,000 MiB, from two files).
- **train**: byte-level BPE with o200k's pre-tokenization. Bilingual: Ukrainian shares of 0 to 100% at 32,768 entries,
  and 50% (and 0%) at larger vocabularies, 2 GiB each. Multilingual: Ukrainian at 0 to 20% of 1,200 MiB and 131,072
  entries, the other languages by natural size to the power 0.3; Russian with and without, three resamples each.
  Held-out text comes from each language's last shard and is never trained on.
- **evaluate**, **multilingual**, **shared_tokens**: bytes and characters per token and fertility on held-out FineWeb,
  BrUK and Brown; bytes per token in ten languages; where Ukrainian's tokens also occur. The parity, Gini and rank
  columns compare bytes per token across scripts and are not valid. [tokenizer.md](tokenizer.md) lists the known
  problems of this step and the next, and what to build.

## 5. lm

- **prepare**, **train**: six bilingual tokenizers' streams of 400M characters per language; five 23.2M-parameter
  models (6 layers, width 384, 512 positions), 40M tokens each, 2,441 steps.
- **evaluate**: bits per byte on the same raw texts, SIB-200 after fine-tuning (three seeds), zero-shot Belebele.
  The models are far below compute-optimal; read the order of the conditions, not the absolute values. They are
  matched on tokens, not on text, and SIB-200 inputs are cut at 128 tokens; see [tokenizer.md](tokenizer.md).

## Reproduction

`make reproduce` reruns overhead, romanization and compression from `make data` and fails if a file in `results/`
changes. Allocation and lm need the corpora in `data/` and the tokenizers, streams and checkpoints in `runs/`; their
committed results come from those artifacts, and their make targets rerun them.

The restructured code was checked against the earlier runs:

| Result | Compared with | Outcome |
|---|---|---|
| `overhead_*` | September Study 1 | identical, Gemma 4 at its newer commit included |
| `romanization_languages.csv`, `romanization_analysis.json`, `romanization_web.json` | December running-text run | identical |
| `romanization_ukrainian.csv` | December BrUK run | identical counts, changes and intervals |
| `compression_*` | September RAG run | identical, but 4 Mistral counts of LLMLingua-2 output 1 token lower |
| `allocation_bilingual.csv` | September tokenizer evaluation | identical, but Mistral's BrUK fertility 2.0144 (was 2.0145) |
| `allocation_multilingual.csv`, `allocation_shared_tokens.csv` | September multilingual run | identical apart from Mistral and English, below |
| `lm_eval.csv` | the September run | carried over; uk050_v32k's bits per byte recomputed identically on all four texts |

- **Mistral**: transformers' fix of Mistral's pre-tokenizer pattern is on everywhere. It changes BrUK by 6 tokens in
  2.7M and Arabic bytes per token from 5.877 to 5.943; the rest moves in the fourth decimal. Mistral's newer commit
  changes no count.
- **English held-out text, multilingual**: the earlier run cut it from the last shard of the first English file, before
  a second file was added; `ru_without_s2`, trained after that, read it. The tail of the current last shard, which no
  tokenizer read, raises English bytes per token by 0.039 to 0.049 on all 18 tokenizers; no Ukrainian value moves.
- **Gemma 4**: its tokenizer changed on 3 Nov 2026 (219 glitch tokens remediated); every Gemma value is unchanged.

## Notes

- Sustained Apple GPU throughput is far below the cold-start rate (about 3K against 11K tokens per second for the LM
  configuration); size runs from a sustained measurement. Training stalls under memory pressure.
- Multilingual tokenizer training peaked at 18 GB of memory.
- Two jobs on the Apple GPU at once fault (`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`); one run logged
  107 such faults and was discarded.
