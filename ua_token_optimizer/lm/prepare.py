"""Tokenize one fixed bilingual text stream with each condition's tokenizer: the same characters, in the same order."""

import json
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import ua_token_optimizer.allocation.config
import ua_token_optimizer.log
from ua_token_optimizer.allocation import corpus, train
from ua_token_optimizer.lm import config

logger = logging.getLogger(__name__)


def documents(paths: list[Path], limit: int) -> Iterator[str]:
    """Yield the documents of the files, split at blank lines, until they hold limit characters."""
    n = 0
    for path in paths:
        with path.open(encoding="utf-8", errors="ignore") as fh:
            lines: list[str] = []
            for line in fh:
                if line.strip():
                    lines.append(line)
                elif lines:
                    doc, lines = "".join(lines), []
                    yield doc
                    n += len(doc)
                    if n >= limit:
                        return


def stream() -> Iterator[str]:
    """Yield Ukrainian and English training documents interleaved so their characters stay even."""
    uk = documents(corpus.shards("bilingual", "uk")[:-1], config.TRAIN_CHARS)
    en = documents(corpus.shards("bilingual", "en")[:-1], config.TRAIN_CHARS)
    chars = {"uk": 0, "en": 0}
    done = {"uk": False, "en": False}
    while not all(done.values()):
        lang = "uk" if (chars["uk"] <= chars["en"] and not done["uk"]) or done["en"] else "en"
        doc = next(uk if lang == "uk" else en, None)
        if doc is None:
            done[lang] = True
        else:
            chars[lang] += len(doc)
            yield doc


def encode(tok: Tokenizer, docs: Iterable[str], out: Path, batch: int = 2000) -> int:
    """Write the token ids of every document, each followed by the end-of-text token, as uint16; return their number."""
    eot = tok.token_to_id("<|endoftext|>")
    parts, pending = [], []
    for doc in docs:
        pending.append(doc)
        if len(pending) >= batch:
            parts += [np.asarray([*e.ids, eot], dtype=np.uint16) for e in tok.encode_batch(pending)]
            pending = []
    parts += [np.asarray([*e.ids, eot], dtype=np.uint16) for e in tok.encode_batch(pending)]
    ids = np.concatenate(parts) if parts else np.zeros(0, np.uint16)
    ids.tofile(out)
    return len(ids)


def main() -> None:
    """Write every condition's training and validation streams that are not written yet, and their sizes."""
    ua_token_optimizer.log.setup()
    stats_path = config.STREAMS / "stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    for name in config.CONDITIONS:
        folder = config.STREAMS / name
        if name in stats and (folder / "train.bin").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        tok = Tokenizer.from_file(str(ua_token_optimizer.allocation.config.TOKENIZERS / "bilingual" / f"{name}.json"))
        if tok.get_vocab_size() > 65535:
            raise ValueError(f"{name}: token ids do not fit in uint16")
        stats[name] = {"train_tokens": encode(tok, stream(), folder / "train.bin")}
        for lang in ("uk", "en"):
            docs = documents([train.held_out("bilingual", lang)], config.VAL_CHARS)
            stats[name][f"val_{lang}_tokens"] = encode(tok, docs, folder / f"val_{lang}.bin")
        stats[name] |= {"vocab": tok.get_vocab_size(), "train_chars": 2 * config.TRAIN_CHARS}
        stats_path.write_text(json.dumps(stats, indent=1) + "\n")
        logger.info("%s: %s", name, stats[name])


if __name__ == "__main__":
    main()
