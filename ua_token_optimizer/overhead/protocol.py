"""How much of a Ukrainian/English ratio is protocol: words encoded alone or in running text, and how counted."""

import json
import logging
import random

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer import corpora, tokenizers

logger = logging.getLogger(__name__)
N = 5000  # words per language


def held_out_text() -> tuple[str, str]:
    """Return the held-out 20% of BrUK good and so-so texts and of Brown sentences, shuffled with the seed."""
    files = sorted(
        [
            *(ua_token_optimizer.config.BRUK / "good").glob("*.txt"),
            *(ua_token_optimizer.config.BRUK / "so-so").glob("*.txt"),
        ]
    )
    random.Random(ua_token_optimizer.config.SEED).shuffle(files)
    uk = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in files[int(len(files) * 0.8) :])
    sentences = corpora.brown_sentences()
    random.Random(ua_token_optimizer.config.SEED).shuffle(sentences)
    return uk, " ".join(sentences[int(len(sentences) * 0.8) :])


def ratios() -> dict[str, dict[str, float | int | str]]:
    """Return o200k's tokens per word in each language under three protocols, and each convention's share."""
    enc = tokenizers.load("o200k_base")
    uk, en = held_out_text()
    out = {
        "sample": {
            "words_per_language": N,
            "seed": ua_token_optimizer.config.SEED,
            "corpus": "BrUK good+so-so held-out 20%; Brown held-out 20%",
        }
    }
    per_lang = {}
    for lang, text in (("uk", uk), ("en", en)):
        words = text.split()[:N]
        joined = " ".join(words)
        tokens = tokenizers.count(enc, [joined])[0]
        per_lang[lang] = {
            "word_by_word_whitespace": sum(tokenizers.count(enc, words)) / N,
            "continuous_whitespace": tokens / N,
            "continuous_regex": tokens / len(corpora.WORDS.findall(joined)),
        }
    for protocol in per_lang["uk"]:
        u, e = per_lang["uk"][protocol], per_lang["en"][protocol]
        out[protocol] = {"uk": round(u, 4), "en": round(e, 4), "ratio": round(u / e, 4)}
    r1, r2, r3 = (out[p]["ratio"] for p in per_lang["uk"])
    out["attribution"] = {
        "encoding_protocol_pct_of_spread": round(100 * abs(r1 - r2) / abs(r1 - r3), 1),
        "word_count_convention_pct_of_spread": round(100 * abs(r2 - r3) / abs(r1 - r3), 1),
    }
    return out


def main() -> None:
    """Write the protocol comparison."""
    ua_token_optimizer.log.setup()
    out = ratios()
    logger.info("ratios: %s", {p: out[p]["ratio"] for p in out if "ratio" in out[p]})
    text = json.dumps(out, indent=1, ensure_ascii=False) + "\n"
    (ua_token_optimizer.config.RESULTS / "overhead_protocol.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
