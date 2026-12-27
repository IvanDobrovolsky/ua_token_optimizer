"""How much of a reported UK/EN ratio is protocol rather than tokenizer.

Two conventions move the number: whether text is encoded continuously or word
by word, and whether words are counted by whitespace or by the regular
expression that treats punctuation as separate items. Papers that report both
protocols sometimes attribute the whole gap to the first. This script measures
each separately on one fixed sample so the attribution is checkable.

Run: venv/bin/python 08_study1_v2/protocol_sensitivity.py
"""
import os, re, json, random
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path
import tiktoken, nltk

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "08_study1_v2/results"; OUT.mkdir(parents=True, exist_ok=True)
WORD_RE = re.compile(r"[\w]+|[^\w\s]", re.UNICODE)
N = 5000
SEED = 42

def main():
    enc = tiktoken.get_encoding("o200k_base")
    # BrUK good+so-so, 80/20 split, seed 42 -- the split used by the tokenizer study
    bruk = ROOT / "01_tokenizer_benchmark/data/bruk/data"
    files = sorted(list((bruk / "good").glob("*.txt")) + list((bruk / "so-so").glob("*.txt")))
    rng = random.Random(SEED); rng.shuffle(files)
    uk = "\n".join(f.read_text(encoding="utf-8", errors="ignore")
                   for f in files[int(len(files) * 0.8):])
    nltk.download("brown", quiet=True)
    from nltk.corpus import brown
    sents = list(brown.sents()); rng2 = random.Random(SEED); rng2.shuffle(sents)
    en = " ".join(" ".join(s) for s in sents[int(len(sents) * 0.8):])

    uk_w, en_w = uk.split()[:N], en.split()[:N]
    uk_s, en_s = " ".join(uk_w), " ".join(en_w)

    # (a) word-by-word encoding, whitespace words
    a_uk = sum(len(enc.encode_ordinary(w)) for w in uk_w) / N
    a_en = sum(len(enc.encode_ordinary(w)) for w in en_w) / N
    # (b) continuous encoding, whitespace words
    tu, te = len(enc.encode_ordinary(uk_s)), len(enc.encode_ordinary(en_s))
    b_uk, b_en = tu / N, te / N
    # (c) continuous encoding, regex words
    c_uk = tu / len(WORD_RE.findall(uk_s)); c_en = te / len(WORD_RE.findall(en_s))

    res = {
        "sample": {"words_per_language": N, "seed": SEED,
                   "corpus": "BrUK good+so-so held-out 20%; Brown held-out 20%"},
        "word_by_word_whitespace": {"uk": round(a_uk, 4), "en": round(a_en, 4),
                                    "ratio": round(a_uk / a_en, 4)},
        "continuous_whitespace":   {"uk": round(b_uk, 4), "en": round(b_en, 4),
                                    "ratio": round(b_uk / b_en, 4)},
        "continuous_regex":        {"uk": round(c_uk, 4), "en": round(c_en, 4),
                                    "ratio": round(c_uk / c_en, 4)},
    }
    r1, r2, r3 = (res[k]["ratio"] for k in
                  ["word_by_word_whitespace", "continuous_whitespace", "continuous_regex"])
    span = abs(r1 - r3)
    res["attribution"] = {
        "encoding_protocol_pct_of_spread": round(100 * abs(r1 - r2) / span, 1),
        "word_count_convention_pct_of_spread": round(100 * abs(r2 - r3) / span, 1),
    }
    json.dump(res, open(OUT / "protocol_sensitivity.json", "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
