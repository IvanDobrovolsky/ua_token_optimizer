# Ukrainian Token Optimizer

<p align="center">
  <a href="docs/overview.md">Overview</a> ·
  <a href="docs/tokenizer.md">Tokenizer work</a> ·
  <a href="docs/references.bib">References</a>
</p>

What Ukrainian costs in LLM tokens and what changes the cost: the overhead against English on current tokenizers,
Latin script under Ukraine's three official transliterations with eight other languages as the contrast, prompt
compression on a Ukrainian RAG benchmark, and tokenizers trained at a controlled Ukrainian share.

## Research questions

1. How many more tokens per word do current tokenizers spend on Ukrainian than on English, and which vocabulary
   measure tracks it?
2. Is Ukrainian cheaper in Latin script? How do eight other languages written in Cyrillic or Latin compare?
3. At half the tokens, which compressor keeps the answer to a question about Ukrainian product data?
4. How does Ukrainian's share of a tokenizer's training text change Ukrainian's cost, and what does it do to small
   language models trained on it?

## Study design

```mermaid
flowchart LR
    data[("BrUK, Brown, FLORES-200,<br/>FineWeb-2, Rozetka catalogue")]
    overhead["<b>overhead</b><br/>Ukrainian vs English fertility,<br/>vocabulary allocation, counting protocol"]
    romanization["<b>romanization</b><br/>Cyrillic vs Latin: Ukraine's 3 standards,<br/>8 more languages, web sizes"]
    compression["<b>compression</b><br/>Rozetka RAG: 7 compressors at 50%,<br/>answer kept, tokens on 6 tokenizers"]
    allocation["<b>allocation</b><br/>BPE at controlled Ukrainian shares,<br/>bilingual and ten languages"]
    lm["<b>lm</b><br/>small LMs on those tokenizers:<br/>bits per byte, SIB-200, Belebele"]
    data --> overhead
    data --> romanization
    data --> compression
    data --> allocation --> lm
```

## Setup and results

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12.14 and the exact package versions in `uv.lock`.

```bash
uv sync
```

Recompute every result that needs only the pinned downloads (overhead, romanization, compression) and check that
none changes. The Llama 4 tokenizer is gated: put a Hugging Face read token with access to it in `/etc/secrets/hf`.

```bash
make reproduce
```

Each step, one script at a time:

| Step | Command | Output | What |
|---|---|---|---|
| | `make data` | `data/` | BrUK, Brown and FLORES-200 at their pins |
| overhead | `make overhead-fertility` | [`overhead_fertility.csv`](results/overhead_fertility.csv), [`overhead_associations.json`](results/overhead_associations.json) | fertility, Cyrillic vocabulary and single-token coverage of 8 tokenizers, and their correlations |
| | `make overhead-protocol` | [`overhead_protocol.json`](results/overhead_protocol.json) | the Ukrainian/English ratio under three counting protocols |
| romanization | `make romanization-ukrainian` | [`romanization_ukrainian.csv`](results/romanization_ukrainian.csv) | BrUK in Cyrillic, KMU 55, DSTU 9112 A and B |
| | `make romanization-languages` | [`romanization_languages.csv`](results/romanization_languages.csv), [`romanization_coverage.csv`](results/romanization_coverage.csv), [`romanization_leftover.csv`](results/romanization_leftover.csv) | nine languages in both scripts on FLORES-200 |
| | `make romanization-web` | [`romanization_web.json`](results/romanization_web.json) | FineWeb-2 bytes per language and script |
| | `make romanization-analysis` | [`romanization_analysis.json`](results/romanization_analysis.json) | agreement of splits, direction per language, correlations, parity, web shares |
| compression | `make compression-knowledge-base` | [`compression_knowledge_base.json`](results/compression_knowledge_base.json), [`compression_queries.json`](results/compression_queries.json) | 789 products and 144 queries with their answers |
| | `make compression-retrieve` | [`compression_contexts.csv`](results/compression_contexts.csv), [`compression_methods.csv`](results/compression_methods.csv), [`compression_tokens.csv`](results/compression_tokens.csv) | retrieval, 7 compressors, context lengths on 6 tokenizers |
| | `make compression-duplication` | [`compression_duplication.csv`](results/compression_duplication.csv) | duplicated against deduplicated contexts |
| allocation | `make allocation-corpus` | `data/bilingual/`, `data/multilingual/` | FineWeb-2 and FineWeb text shards |
| | `make allocation-train` | `runs/tokenizers/` | 21 byte-level BPE tokenizers |
| | `make allocation-evaluate` | [`allocation_bilingual.csv`](results/allocation_bilingual.csv) | bilingual and production tokenizers on held-out text, BrUK and Brown |
| | `make allocation-multilingual` | [`allocation_multilingual.csv`](results/allocation_multilingual.csv) | bytes per token in ten languages, parity and Gini |
| | `make allocation-shared-tokens` | [`allocation_shared_tokens.csv`](results/allocation_shared_tokens.csv) | where Ukrainian's tokens also occur |
| lm | `make lm-prepare` | `runs/lm_data/` | token streams of six tokenizers |
| | `make lm-train` | `runs/checkpoints/`, `runs/lm/` | five 23.2M-parameter models |
| | `make lm-evaluate` | [`lm_eval.csv`](results/lm_eval.csv) | bits per byte, SIB-200, Belebele |

## Datasets, tokenizers and models

### Datasets

| Name | Revision | Licence |
|---|---|---|
| [BrUK](https://github.com/brown-uk/corpus) | `71feab7` | CC BY-NC-SA 4.0 |
| [Brown corpus](https://github.com/nltk/nltk_data) (NLTK data) | `18fcb54` | redistribution permitted, per its README |
| [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200) | tarball SHA-256 `b8b0b767` | CC BY-SA 4.0 |
| [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | `af9c133` | ODC-By |
| [HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | `9bb295d` | ODC-By |
| [Davlan/sib200](https://huggingface.co/datasets/Davlan/sib200) | `38977a6` | CC BY-SA 4.0 |
| [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) | `7899cdf` | CC BY-SA 4.0 |
| Rozetka catalogue, [`inputs/rozetka_products.json`](inputs/rozetka_products.json) | as fetched from Rozetka's API | not stated |

### Tokenizers

| Name | Revision | Licence |
|---|---|---|
| cl100k_base, o200k_base ([tiktoken](https://github.com/openai/tiktoken)) | tiktoken 0.13.0 | MIT |
| [meta-llama/Llama-4-Scout-17B-16E-Instruct](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) | `92f3b15` | Llama 4 Community License |
| [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | `4ecc2ba` | Apache-2.0 |
| [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) | `9216db5` | Apache-2.0 |
| [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `851bf6e` | Apache-2.0 |
| [mistralai/Mistral-Small-24B-Instruct-2501](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501) | `8f4e4ef` | Apache-2.0 |
| [Xenova/grok-1-tokenizer](https://huggingface.co/Xenova/grok-1-tokenizer) | `40ee9ae` | Apache-2.0 |

### Models and software

| Name | Revision | Licence |
|---|---|---|
| [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | `e8f8c21` | Apache-2.0 |
| [microsoft/llmlingua-2-xlm-roberta-large-meetingbank](https://huggingface.co/microsoft/llmlingua-2-xlm-roberta-large-meetingbank) | `ebaba9b` | MIT |
| [uklatn](https://github.com/paiv/uklatn) | 1.20.0 | MIT |

## Project structure

- [`ua_token_optimizer/`](ua_token_optimizer/): shared code and pins
  - [`overhead/`](ua_token_optimizer/overhead/): fertility, vocabulary and counting protocol
  - [`romanization/`](ua_token_optimizer/romanization/): official transliterations and the script comparison
  - [`compression/`](ua_token_optimizer/compression/): the Rozetka RAG benchmark and its compressors
  - [`allocation/`](ua_token_optimizer/allocation/): web corpora, tokenizer training and evaluation
  - [`lm/`](ua_token_optimizer/lm/): small language models and their evaluation
- [`inputs/`](inputs/): the Rozetka catalogue as fetched
- [`results/`](results/): every step's results
- [`tests/`](tests/): tests
- [`docs/`](docs/): the study plan, the brief for the tokenizer work, the reviews of the July 2026 version, and
  references
- `data/` downloads and corpora (git-ignored)
- `runs/` trained tokenizers and models, token streams, per-text counts (git-ignored)

## Styleguide and tests

[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html), checked by
[ruff](https://docs.astral.sh/ruff/).

Lint, check the formatting and run the tests:

```bash
make check
```

Reformat and apply linting fixes:

```bash
make format
```

## Licence

Code: [Apache-2.0](LICENSE). Data keeps its own licence, listed above.
