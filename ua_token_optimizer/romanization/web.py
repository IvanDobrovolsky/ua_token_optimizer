"""How much FineWeb-2 text each language has in Cyrillic and in Latin, by the size of its training files."""

import json
import logging

from huggingface_hub import HfApi
from huggingface_hub.errors import RemoteEntryNotFoundError

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer.romanization import config

logger = logging.getLogger(__name__)


def subset_size(api: HfApi, subset: str) -> dict[str, int]:
    """Return the bytes and number of the training parquet files of one FineWeb-2 subset, zero if it has none."""
    try:
        files = [
            f.size
            for f in api.list_repo_tree(
                "HuggingFaceFW/fineweb-2",
                path_in_repo=f"data/{subset}/train",
                revision=config.FINEWEB2_REVISION,
                repo_type="dataset",
                recursive=True,
            )
            if f.path.endswith(".parquet")
        ]
    except RemoteEntryNotFoundError:
        files = []
    return {"train_parquet_bytes": sum(files), "files": len(files)}


def main() -> None:
    """Write the size of each language's Cyrillic and Latin FineWeb-2 subsets."""
    ua_token_optimizer.log.setup()
    api = HfApi()
    sizes = {}
    for spec in config.LANGUAGES.values():
        for script in ("Cyrl", "Latn"):
            sizes[f"{spec.web}_{script}"] = subset_size(api, f"{spec.web}_{script}")
            logger.info("%s_%s: %s", spec.web, script, sizes[f"{spec.web}_{script}"])
    text = json.dumps(sizes, indent=1) + "\n"
    (ua_token_optimizer.config.RESULTS / "romanization_web.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
