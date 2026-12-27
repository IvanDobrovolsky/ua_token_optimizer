"""Train the improved balanced byte-level BPE tokenizers.

Four changes from the earlier proof-of-concept:

  1. Corpus. 3 GB of Ukrainian (FineWeb-2 ukr_Cyrl) and 3 GB of English
     (FineWeb sample/10BT) instead of BrUK+Brown (~6 MB each). The old run
     requested a 200K vocabulary and converged at 158K because the corpus
     ran out of merges -- an artifact, not a finding.
  2. Pre-tokenizer. A GPT-4o-style regex Split before ByteLevel. The old run
     used bare ByteLevel, so merges could span whitespace and unbounded digit
     runs; isolated-word evaluation hid that, but it wastes vocabulary and
     produces tokens no production tokenizer would emit.
  3. Budget. Conditions are matched on UTF-8 *bytes* of training text, which
     is what a practitioner actually allocates. This is conservative for
     Ukrainian: at equal bytes Cyrillic buys roughly half as many characters.
  4. Held-out. Evaluation uses text from documents never seen in training,
     reported both in-domain (FineWeb) and out-of-domain (BrUK / Brown).

Run: venv/bin/python 05_downstream/scripts/02_train_tokenizers.py
"""
import os, re, sys, json, time, random, unicodedata
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "true"
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers, Regex

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
OUT = ROOT / "tokenizers"; OUT.mkdir(exist_ok=True)
WORK = ROOT / "heldout"
WORK.mkdir(parents=True, exist_ok=True)

random.seed(42)

# GPT-4o / o200k_base pre-tokenization pattern. Caps digit runs at 3 and keeps
# merges from crossing word boundaries.
O200K_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# ── Held-out split: reserve the last shard of each language ──
def shards(lang):
    return sorted((CORPUS / lang).glob("shard_*.txt"))

def build_split(lang, heldout_mb=40):
    """Reserve `heldout_mb` from the final shard; the rest is training text."""
    sh = shards(lang)
    assert sh, f"no shards for {lang} -- run 00_fetch_corpus.py"
    ho = WORK / f"heldout_{lang}.txt"
    if not ho.exists():
        last = sh[-1]
        data = last.read_text(encoding="utf-8", errors="ignore")
        # split on document boundaries so no document straddles the split
        docs = data.split("\n\n")
        keep, n = [], 0
        for d in docs:
            keep.append(d); n += len(d.encode()) + 2
            if n >= heldout_mb * 1024**2: break
        ho.write_text("\n\n".join(keep), encoding="utf-8")
        print(f"[{lang}] held-out: {ho.stat().st_size/1024**2:.0f} MB ({len(keep):,} docs)", flush=True)
    return sh[:-1], ho

def take_bytes(files, nbytes, out):
    """Concatenate `nbytes` of UTF-8 text from `files` into `out`."""
    got = 0
    with open(out, "w", encoding="utf-8") as fh:
        for f in files:
            if got >= nbytes: break
            with open(f, encoding="utf-8", errors="ignore") as src:
                for line in src:
                    fh.write(line); got += len(line.encode())
                    if got >= nbytes: break
    return got

UK_TRAIN, UK_HELD = build_split("uk")
EN_TRAIN, EN_HELD = build_split("en")

BUDGET = int(os.environ.get("BUDGET_GB", "2.0")) * 1024**3   # total bytes per tokenizer
CONFIGS = json.loads(os.environ.get("CONFIGS", "null")) or [
    # (name, uk_share, vocab_size)
    ("uk000_v32k",   0.00, 32768), ("uk010_v32k", 0.10, 32768),
    ("uk025_v32k",   0.25, 32768), ("uk050_v32k", 0.50, 32768),
    ("uk075_v32k",   0.75, 32768), ("uk100_v32k", 1.00, 32768),
    ("uk050_v64k",   0.50, 65536),
    ("uk050_v128k",  0.50, 131072),
    ("uk050_v200k",  0.50, 200000),
    ("uk000_v200k",  0.00, 200000),
]

ALPHABET = pre_tokenizers.ByteLevel.alphabet()

def train(name, uk_share, vocab_size):
    dest = OUT / f"{name}.json"
    if dest.exists():
        print(f"  {name}: cached"); return dest
    t0 = time.time()
    uk_b = int(BUDGET * uk_share); en_b = BUDGET - uk_b
    files = []
    if en_b > 0:
        p = WORK / f"{name}_en.txt"; got = take_bytes(EN_TRAIN, en_b, p); files.append(str(p))
    if uk_b > 0:
        p = WORK / f"{name}_uk.txt"; got = take_bytes(UK_TRAIN, uk_b, p); files.append(str(p))

    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(O200K_PATTERN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.train(files, trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=ALPHABET,
        show_progress=False,
    ))
    tok.save(str(dest))
    for f in files:
        try: os.remove(f)
        except OSError: pass
    print(f"  {name}: vocab={tok.get_vocab_size():,} uk={uk_share:.0%} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return dest

if __name__ == "__main__":
    print(f"Budget per tokenizer: {BUDGET/1024**3:.1f} GB of text\n")
    for name, share, vs in CONFIGS:
        train(name, share, vs)
    print(f"\nTokenizers in {OUT}")
