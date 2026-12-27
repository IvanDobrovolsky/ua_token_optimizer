"""Fetch the FineWeb-2 and FineWeb corpora as UTF-8 text shards; the argument picks one corpus, default both."""

import logging
import shutil
import sys
from pathlib import Path
from typing import TextIO

from huggingface_hub import HfApi, hf_hub_download
from pyarrow import parquet

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer.allocation import config

logger = logging.getLogger(__name__)


def source(lang: str) -> tuple[str, str]:
    """Return the dataset repository and the folder of a language's training parquet files."""
    if lang == "en":
        return "HuggingFaceFW/fineweb", "sample/10BT/"
    return "HuggingFaceFW/fineweb-2", f"data/{config.FINEWEB2[lang]}/train/"


def shards(corpus: str, lang: str) -> list[Path]:
    """Return a language's text shards in order."""
    return sorted((config.CORPORA_DATA / corpus / lang).glob("shard_*.txt"))


class Writer:
    """Write documents into numbered shards, starting a new one once a shard holds SHARD_MB."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.index, self.size, self.total = folder, 0, 0, 0
        self.file: TextIO | None = None

    def start(self) -> None:
        """Close the current shard and open the next."""
        if self.file:
            self.file.close()
        self.file = (self.folder / f"shard_{self.index:04d}.txt").open("w", encoding="utf-8")
        self.index, self.size = self.index + 1, 0

    def write(self, text: str) -> None:
        """Write one document followed by a blank line."""
        doc = text.replace("\x00", "") + "\n\n"
        self.file.write(doc)
        n = len(doc.encode())
        self.size, self.total = self.size + n, self.total + n


def fetch(corpus: str, lang: str) -> None:
    """Write a language's documents into data/<corpus>/<lang>/, each parquet file into new shards until its target."""
    spec = config.CORPORA[corpus]
    folder = config.CORPORA_DATA / corpus / lang
    if shards(corpus, lang):
        logger.info("%s %s: in %s", corpus, lang, folder)
        return
    repo, prefix = source(lang)
    revision = config.REVISIONS[repo]
    files = sorted(
        f
        for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
        if f.startswith(prefix) and f.endswith(".parquet")
    )
    partial = folder.with_name(lang + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    out = Writer(partial)
    for i, name in enumerate(files[: spec.files.get(lang, 1)]):
        path = hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=partial / "download")
        out.start()
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=2000, columns=["text"]):
            for text in batch.column("text").to_pylist():
                if text:
                    out.write(text)
            if out.size >= config.SHARD_MB * 1024**2:
                out.start()
            if out.total >= (i + 1) * spec.bytes_per_file:
                break
        logger.info("%s %s: %s, %.2f GB in all", corpus, lang, name, out.total / 1024**3)
    out.file.close()
    shutil.rmtree(partial / "download")
    partial.rename(folder)


def main() -> None:
    """Fetch every language of the corpus named on the command line, or of both corpora."""
    ua_token_optimizer.log.setup()
    for corpus in sys.argv[1:] or list(config.CORPORA):
        for lang in config.CORPORA[corpus].languages:
            fetch(corpus, lang)
    logger.info("corpora in %s", ua_token_optimizer.config.DATA)


if __name__ == "__main__":
    main()
