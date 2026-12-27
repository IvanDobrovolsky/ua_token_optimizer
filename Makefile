PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff
REPRODUCED := overhead-fertility overhead-protocol romanization-ukrainian romanization-languages romanization-web \
	romanization-analysis compression-knowledge-base compression-retrieve compression-duplication

.PHONY: data check format reproduce $(REPRODUCED) allocation-corpus allocation-train allocation-evaluate \
	allocation-multilingual allocation-shared-tokens lm-prepare lm-train lm-evaluate

.venv/bin/python:
	@echo "make: no .venv here; run uv sync first" && exit 1

# Downloads BrUK, FLORES-200 and NLTK's Brown corpus at their pins into data/; needs no token.
data: .venv/bin/python
	$(PY) -m ua_token_optimizer.download

check: .venv/bin/python
	$(RUFF) check .
	$(RUFF) format --check .
	$(PY) -m pytest -q -p no:cacheprovider

format: .venv/bin/python
	$(RUFF) format .
	$(RUFF) check --fix .

# Recomputes every result that needs only the pinned downloads, then fails if any differs from its committed file.
reproduce: $(REPRODUCED)
	git diff --exit-code --stat -- results/
	@test -z "$$(git status --porcelain -- results/)" || (git status --short -- results/ && exit 1)

overhead-fertility: data
	$(PY) -m ua_token_optimizer.overhead.fertility

overhead-protocol: data
	$(PY) -m ua_token_optimizer.overhead.protocol

romanization-ukrainian: data
	$(PY) -m ua_token_optimizer.romanization.ukrainian

romanization-languages: data
	$(PY) -m ua_token_optimizer.romanization.languages

romanization-web: .venv/bin/python
	$(PY) -m ua_token_optimizer.romanization.web

romanization-analysis: romanization-languages romanization-web
	$(PY) -m ua_token_optimizer.romanization.analysis

compression-knowledge-base: .venv/bin/python
	$(PY) -m ua_token_optimizer.compression.knowledge_base

compression-retrieve: compression-knowledge-base
	$(PY) -m ua_token_optimizer.compression.retrieve

compression-duplication: compression-knowledge-base
	$(PY) -m ua_token_optimizer.compression.duplication

# Downloads FineWeb-2 and FineWeb into data/bilingual/ and data/multilingual/: 11.4 GiB of text.
allocation-corpus: .venv/bin/python
	$(PY) -m ua_token_optimizer.allocation.corpus

# Trains the 21 tokenizers; each multilingual one peaked at 18 GB of memory.
allocation-train: allocation-corpus
	$(PY) -m ua_token_optimizer.allocation.train

allocation-evaluate: data
	$(PY) -m ua_token_optimizer.allocation.evaluate

allocation-multilingual: .venv/bin/python
	$(PY) -m ua_token_optimizer.allocation.multilingual

allocation-shared-tokens: .venv/bin/python
	$(PY) -m ua_token_optimizer.allocation.shared_tokens

lm-prepare: .venv/bin/python
	$(PY) -m ua_token_optimizer.lm.prepare

# Trains the five language models one after another, on the Apple GPU when there is one.
lm-train: lm-prepare
	$(PY) -m ua_token_optimizer.lm.train

lm-evaluate: data
	$(PY) -m ua_token_optimizer.lm.evaluate
