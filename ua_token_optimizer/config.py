"""Settings more than one step shares: the folders, the production tokenizers and the pinned downloads."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"  # downloaded inputs and corpora
RUNS = REPO_ROOT / "runs"  # trained tokenizers and models, token streams, per-unit counts, built benchmarks
RESULTS = REPO_ROOT / "results"  # every step's small final outputs, named <step>_<what>
INPUTS = REPO_ROOT / "inputs"  # tracked inputs that cannot be downloaded again
HF_TOKEN_FILE = Path("/etc/secrets/hf")  # read token: the gated Llama 4 tokenizer and the FineWeb downloads
SEED = 42

BRUK = DATA / "bruk" / "data"  # the good, so-so and bad tiers of the Brown Ukrainian corpus
FLORES = DATA / "flores200"  # FLORES-200, one file per language and split
NLTK = DATA / "nltk"  # NLTK's Brown corpus

COMMIT = r"^[0-9a-f]{40}$"


class Tokenizer(BaseModel):
    """A production tokenizer: a tiktoken encoding, or a Hugging Face repository at one commit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    name: str
    revision: str | None = Field(default=None, pattern=COMMIT)  # None for a tiktoken encoding
    fix_mistral_regex: bool = False  # transformers' fix for Mistral's pre-tokenizer pattern


class Download(BaseModel):
    """A file fetched into data/: an archive unpacked into folder, or a file saved into it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str  # a URL with a commit in it, or a file checked by sha256
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    folder: str


TOKENIZERS = {
    "cl100k_base": Tokenizer(label="GPT-3.5/4 (cl100k)", name="cl100k_base"),
    "o200k_base": Tokenizer(label="GPT-5.4 (o200k)", name="o200k_base"),
    "llama4": Tokenizer(
        label="Llama 4 Scout",
        name="meta-llama/Llama-4-Scout-17B-16E-Instruct",
        revision="92f3b1597a195b523d8d9e5700e57e4fbb8f20d3",
    ),
    "gemma4": Tokenizer(
        label="Gemma 4 / Gemini", name="google/gemma-4-E4B-it", revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
    ),
    "qwen3": Tokenizer(label="Qwen 3", name="Qwen/Qwen3-32B", revision="9216db5781bf21249d130ec9da846c4624c16137"),
    "qwen3.5": Tokenizer(label="Qwen 3.5", name="Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "mistral": Tokenizer(
        label="Mistral Small",
        name="mistralai/Mistral-Small-24B-Instruct-2501",
        revision="8f4e4ef338fcc155464a42e15580e27a3bc91dd9",
        fix_mistral_regex=True,
    ),
    "grok": Tokenizer(
        label="Grok (xAI)", name="Xenova/grok-1-tokenizer", revision="40ee9ae4aed428f623d105e0d85afbbb7985c4b6"
    ),
}

DOWNLOADS = {
    "bruk": Download(
        url="https://github.com/brown-uk/corpus/archive/71feab7f5105abb0046fac760de3c30a9a24d524.tar.gz",
        folder="bruk",
    ),
    "flores200": Download(
        url="https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
        sha256="b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6",
        folder="flores200",
    ),
    "brown": Download(
        url="https://raw.githubusercontent.com/nltk/nltk_data/18fcb5421e3d590673282ee5c1624facf960b52c/packages/corpora/brown.zip",
        sha256="9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6",
        folder="nltk/corpora",
    ),
}
