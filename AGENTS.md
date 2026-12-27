# Guidelines for AI coding agents

What Ukrainian costs in LLM tokens, and what changes it: the overhead against English, romanization, prompt
compression and the tokenizer's vocabulary. The paper lives in a separate repository; its tables are generated from
`results/`. `docs/overview.md`, the study plan, lists the steps with their rules; read it first. Run `uv sync`,
`make check` and `make reproduce` from the repo root.

## Layout

- `ua_token_optimizer/`: one package. Its root holds the code and pins more than one step shares (`config.py`,
  `log.py`, `tokenizers.py`, `corpora.py`, `download.py`); one subpackage per step, in the order the data flows:
  `overhead/` (fertility, vocabulary and protocol), `romanization/` (Cyrillic against Latin in nine languages),
  `compression/` (the Rozetka RAG benchmark), `allocation/` (tokenizers trained at controlled Ukrainian shares) and
  `lm/` (small language models on those tokenizers). A step imports only the root and earlier steps.
- `inputs/`: tracked inputs that cannot be downloaded again (the Rozetka catalogue as fetched; the live API's prices
  change). `results/`: every step's small final outputs, named `<step>_<what>`.
- `tests/`; `docs/overview.md` (the study plan and its notes), `docs/tokenizer.md` (the brief for the tokenizer
  work), `docs/reviews.md` (the reviews of the July 2026 version) and `docs/references.bib`.
- `data/` (downloads and corpora) and `runs/` (trained tokenizers and models, token streams, per-text counts) are
  git-ignored. `data/legacy/` keeps the outputs of the code before the restructure.

## Rules

- **Ask first** before anything that spends money, leaves the machine or is hard to undo: API runs, corpus downloads,
  tokenizer or model training, installs, deleting files, pushing.
- **Keys come only from files**, never environment variables: the Hugging Face read token from `/etc/secrets/hf` (the
  gated Llama 4 tokenizer). Never read, print or log a key.
- **Git:** commit or push only when Ivan asks; never rewrite published history. No attribution trailers
  ("Co-Authored-By", "Generated with").
- **One heavy job at a time**, under `nice`: two jobs on the Apple GPU fault, and memory pressure stalls training.
  Check for leftover processes after a long task.
- **Names:** the steps are overhead, romanization, compression, allocation and lm; no study numbers.

## Code

- uv only: `uv add` (`--dev` for tools); commit `uv.lock` with `pyproject.toml`.
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) via ruff with 120-character lines.
  `make check` also enforces at most 500 lines per file and short, simple functions. The only import aliases are
  `import numpy as np` and `import pandas as pd`; never alias the repo's own modules.
- Flat scripts, one job each, named for the job, run as modules, each with a `make <step>-<script>` target. Settings
  live in the step's `config.py`; a script may take one command-line argument that picks a configuration defined there
  (`python -m ua_token_optimizer.lm.train uk050_v32k`).
- Simple and robust: checks only at real boundaries, few branches, few constants (inline a value used once and never
  tuned). Every `main()` reads as a short list of well-named steps. Every file starts with one line that says plainly
  what it does.
- Code used by more than one step lives in the package root; code for one step stays in its folder. Never copy code
  between steps. A module needing the shared and its step's settings imports `ua_token_optimizer.config` by full name,
  and another step's settings the same way (`ua_token_optimizer.allocation.config`).
- Inputs are fixed by pins: production tokenizers by commit in `ua_token_optimizer.config.TOKENIZERS`, downloads by
  the commit in their URL or a SHA-256 in `ua_token_optimizer.config.DOWNLOADS`, datasets and models by revision in the
  step's `config.py`.
- Output goes through `logging`: `logger = logging.getLogger(__name__)` with `%s` arguments, and each script calls
  `ua_token_optimizer.log.setup()` at its entry point. Ruff bans `print`.
- One-line docstrings; comments only for a non-obvious why. Type hints everywhere, no `typing.Any`
  (`pydantic.JsonValue` for open JSON). Pins are pydantic models; tables stay in pandas.
- Small final outputs are CSV or JSON in `results/`, written directly by the script that computes them
  (`json.dumps(obj, indent=1, ensure_ascii=False) + "\n"` or `DataFrame.to_csv(index=False, lineterminator="\n")`).
  `make reproduce` reruns every step that needs only `make data` and fails if a file in `results/` changes.
- Random draws come from generators seeded with `ua_token_optimizer.config.SEED`, drawn in a fixed order of
  tokenizers and texts; reordering either changes the intervals, so a change of order is a change of result.
- New logic gets a test. Tests block the network, skip cleanly without `data/`, and the suite stays under a minute.

## Writing and evidence

- Plain, short sentences; tables or lists to compare things; no filler. No text about the document itself or its
  edit history.
- Every number has a source: a file in `results/`, or a paper's own text. Label claims **[verified]** (recomputed, or
  read in the source) or **[agent-reported]**.
- Credit prior work: what others measured is cited as theirs, never presented as a finding here. Quote papers
  verbatim from the full text, not from summaries.
- Never transcribe numbers into the paper by hand; regenerate its tables from `results/`.
