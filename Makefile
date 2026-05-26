.PHONY: setup download-corpora benchmark rag optimize eval all clean

setup:
	uv sync
	$(MAKE) download-corpora

download-corpora:
	@if [ ! -d "01_tokenizer_benchmark/data/bruk" ]; then \
		git clone --depth 1 https://github.com/brown-uk/corpus.git 01_tokenizer_benchmark/data/bruk; \
	fi
	uv run python -c "import nltk; nltk.download('brown', download_dir='01_tokenizer_benchmark/data/brown_en')"

benchmark:
	uv run python 01_tokenizer_benchmark/run.py

rag:
	uv run python 02_rag_cost_study/run.py

optimize:
	uv run python 03_optimization/run.py

eval:
	uv run python 02_rag_cost_study/eval.py

all: benchmark rag eval optimize

clean:
	rm -rf 01_tokenizer_benchmark/data/bruk
	rm -rf 01_tokenizer_benchmark/data/brown_en
