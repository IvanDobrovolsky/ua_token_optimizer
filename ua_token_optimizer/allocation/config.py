"""The allocation step's settings: the web corpora, the pre-tokenizer and the tokenizer conditions trained on them."""

from pydantic import BaseModel, ConfigDict

import ua_token_optimizer.config

CORPORA_DATA = ua_token_optimizer.config.DATA  # <corpus>/<lang>/shard_*.txt
TOKENIZERS = ua_token_optimizer.config.RUNS / "tokenizers"  # <corpus>/<condition>.json
HELDOUT = ua_token_optimizer.config.RUNS / "heldout"  # <corpus>_<lang>.txt, never trained on
SHARD_MB = 256
REVISIONS = {
    "HuggingFaceFW/fineweb-2": "af9c13333eb981300149d5ca60a8e9d659b276b9",
    "HuggingFaceFW/fineweb": "9bb295ddab0e05d785b879661af7260fed5140fc",
}
FINEWEB2 = {  # FineWeb-2's subset per language; English comes from FineWeb's 10B-token sample
    "uk": "ukr_Cyrl",
    "ru": "rus_Cyrl",
    "bg": "bul_Cyrl",
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "pl": "pol_Latn",
    "zh": "cmn_Hani",
    "ar": "arb_Arab",
}
PATTERN = (  # o200k's pre-tokenization: digit runs of at most 3, no merges across word boundaries
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class Corpus(BaseModel):
    """A web corpus: its languages, what is fetched of each, and how much of each is held out."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    languages: tuple[str, ...]
    bytes_per_file: int  # the i-th parquet file of a language is read until it has i times this many bytes in all
    files: dict[str, int] = {}  # parquet files read per language, if more than one
    heldout_bytes: int  # per language


class Condition(BaseModel):
    """A tokenizer to train: Ukrainian's share of the budget, the vocabulary, a language left out, a resampling seed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uk_share: float
    vocab: int
    drop: str | None = None
    seed: int = 0


CORPORA = {
    "bilingual": Corpus(languages=("uk", "en"), bytes_per_file=3 * 1024**3, heldout_bytes=40 * 1024**2),
    "multilingual": Corpus(
        languages=("en", "uk", "ru", "bg", "de", "fr", "es", "pl", "zh", "ar"),
        bytes_per_file=500 * 1024**2,
        files={"en": 2},
        heldout_bytes=20 * 1024**2,
    ),
}
BUDGET = {"bilingual": 2 * 1024**3, "multilingual": 1200 * 1024**2}  # training bytes per tokenizer
ALPHA = 0.3  # temperature exponent of the multilingual mix: a language's weight is its natural size to the power ALPHA
NATURAL_BYTES = {  # FineWeb-2 and FineWeb train-parquet bytes per language
    "uk": 91241545309,
    "ru": 1987554520397,
    "bg": 49044014988,
    "de": 772108850771,
    "fr": 539897427722,
    "es": 637611323581,
    "pl": 225858675350,
    "zh": 1621984299196,
    "ar": 105963830058,
    "en": 53417984478442,
}
SKIP_PER_SEED = 40 * 1024**2  # bytes each seed skips at the start of every language's pool
CONDITIONS = {
    "bilingual": {
        **{f"uk{round(100 * s):03d}_v32k": Condition(uk_share=s, vocab=32768) for s in (0, 0.1, 0.25, 0.5, 0.75, 1)},
        "uk050_v64k": Condition(uk_share=0.5, vocab=65536),
        "uk050_v128k": Condition(uk_share=0.5, vocab=131072),
        "uk050_v200k": Condition(uk_share=0.5, vocab=200000),
        "uk000_v200k": Condition(uk_share=0, vocab=200000),
    },
    "multilingual": {
        **{f"ml_uk{round(100 * s):02d}": Condition(uk_share=s, vocab=131072) for s in (0, 0.02, 0.05, 0.1, 0.2)},
        **{f"ru_with_s{seed}": Condition(uk_share=0.05, vocab=131072, seed=seed) for seed in (0, 1, 2)},
        **{f"ru_without_s{seed}": Condition(uk_share=0.05, vocab=131072, drop="ru", seed=seed) for seed in (0, 1, 2)},
    },
}
EVALUATION_MB = {"bilingual": 8, "multilingual": 4, "shared": 3}  # held-out text each evaluation reads per language
PRODUCTION = ("o200k_base", "cl100k_base", "llama4", "gemma4", "qwen3.5", "mistral", "grok")  # the multilingual order
