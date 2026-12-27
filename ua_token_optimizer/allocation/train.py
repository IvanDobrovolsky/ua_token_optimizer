"""Train byte-level BPE tokenizers at controlled Ukrainian shares; an argument picks the corpus, default both."""

import json
import logging
import shutil
import sys
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

import ua_token_optimizer.log
from ua_token_optimizer.allocation import config, corpus

logger = logging.getLogger(__name__)


def held_out(name: str, lang: str) -> Path:
    """Return a language's held-out text from its last shard: the first documents if bilingual, else the last."""
    path = config.HELDOUT / f"{name}_{lang}.txt"
    if path.exists():
        return path
    docs = corpus.shards(name, lang)[-1].read_text(encoding="utf-8", errors="ignore").split("\n\n")
    ordered = docs if name == "bilingual" else docs[::-1]
    keep, n = [], 0
    for d in ordered:
        keep.append(d)
        n += len(d.encode()) + 2
        if n >= config.CORPORA[name].heldout_bytes:
            break
    config.HELDOUT.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(keep if name == "bilingual" else keep[::-1]), encoding="utf-8")
    return path


def bilingual_text(lang: str, nbytes: int, out: Path) -> int:
    """Write the first nbytes of a language's bilingual training shards, all but the last, to out."""
    got = 0
    with out.open("w", encoding="utf-8") as fh:
        for shard in corpus.shards("bilingual", lang)[:-1]:
            with shard.open(encoding="utf-8", errors="ignore") as src:
                for line in src:
                    fh.write(line)
                    got += len(line.encode())
                    if got >= nbytes:
                        return got
    return got


def multilingual_text(lang: str, nbytes: int, out: Path, skip: int) -> int:
    """Write nbytes of a language's multilingual pool to out after skipping skip bytes, never its held-out tail."""
    shards = corpus.shards("multilingual", lang)
    in_last = max(0, shards[-1].stat().st_size - held_out("multilingual", lang).stat().st_size)
    got = skipped = 0
    with out.open("w", encoding="utf-8") as fh:
        for i, shard in enumerate(shards):
            cap, read = in_last if i == len(shards) - 1 else shard.stat().st_size, 0
            with shard.open(encoding="utf-8", errors="ignore") as src:
                for line in src:
                    n = len(line.encode())
                    read += n
                    if skipped < skip:
                        skipped += n
                    else:
                        fh.write(line)
                        got += n
                        if got >= nbytes:
                            return got
                    if read >= cap:
                        break
    return got


def mix(condition: config.Condition) -> dict[str, int]:
    """Return the multilingual budget per language: Ukrainian's share, the rest by temperature over natural sizes."""
    others = [lang for lang in config.CORPORA["multilingual"].languages if lang not in ("uk", condition.drop)]
    weight = {lang: config.NATURAL_BYTES[lang] ** config.ALPHA for lang in others}
    uk = int(config.BUDGET["multilingual"] * condition.uk_share)
    rest = config.BUDGET["multilingual"] - uk
    return {"uk": uk} | {lang: int(rest * weight[lang] / sum(weight.values())) for lang in others}


def texts(name: str, key: str, condition: config.Condition, work: Path) -> dict[str, int]:
    """Write one condition's training text per language into work; return the bytes requested per file written."""
    if name == "bilingual":
        uk = int(config.BUDGET["bilingual"] * condition.uk_share)
        requested = {"en": config.BUDGET["bilingual"] - uk, "uk": uk}
    else:
        requested = dict(sorted(mix(condition).items()))
    written = {}
    for lang, nbytes in requested.items():
        if nbytes <= 0:
            continue
        out = work / f"{key}_{lang}.txt"
        if name == "bilingual":
            got = bilingual_text(lang, nbytes, out)
        else:
            got = multilingual_text(lang, nbytes, out, condition.seed * config.SKIP_PER_SEED)
            if got < 0.98 * nbytes:
                raise ValueError(f"{key}: the {lang} pool holds {got} of the {nbytes} bytes requested")
        written[lang] = got
    return {"requested_bytes": requested, "delivered_bytes": written}


def train(name: str, key: str) -> None:
    """Train one condition's tokenizer and write it with a note of its mix."""
    dest = config.TOKENIZERS / name / f"{key}.json"
    if dest.exists():
        logger.info("%s: trained", key)
        return
    condition = config.CONDITIONS[name][key]
    work = dest.with_suffix(".work")
    work.mkdir(parents=True, exist_ok=True)
    mix_bytes = texts(name, key, condition, work)
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(config.PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=condition.vocab,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train([str(work / f"{key}_{lang}.txt") for lang in mix_bytes["delivered_bytes"]], trainer)
    tok.save(str(dest))
    note = condition.model_dump() | {"budget_bytes": config.BUDGET[name]} | mix_bytes
    dest.with_suffix(".meta.json").write_text(json.dumps(note, indent=1) + "\n", encoding="utf-8")
    shutil.rmtree(work)
    logger.info("%s: vocabulary %d", key, tok.get_vocab_size())


def main() -> None:
    """Train every condition not trained yet of the corpus named on the command line, or of both."""
    ua_token_optimizer.log.setup()
    for name in sys.argv[1:] or list(config.CORPORA):
        for lang in config.CORPORA[name].languages:
            held_out(name, lang)
        for key in config.CONDITIONS[name]:
            train(name, key)


if __name__ == "__main__":
    main()
