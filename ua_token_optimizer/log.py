"""Log the repo's lines to stdout as "time module message"; every script calls setup() when it starts."""

import logging
import sys

OURS = ("__main__", "ua_token_optimizer")


def setup() -> None:
    """Show this repo's INFO lines and only the warnings of libraries such as transformers and httpx."""
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(module)-14s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout
    )
    for name in OURS:
        logging.getLogger(name).setLevel(logging.INFO)
