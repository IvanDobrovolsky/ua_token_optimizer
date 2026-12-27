"""Tokenize one fixed bilingual text stream with each candidate tokenizer.

Every condition sees the *same characters in the same order*; only the
tokenizer differs. The stream interleaves Ukrainian and English documents
50/50 by character count, so neither language is advantaged by the fact that
Cyrillic costs two UTF-8 bytes per character.

Output: 05_downstream/lm_data/<tok>/{train,val_uk,val_en}.bin  (uint16 token ids)
"""
import os, sys, json, gc
import numpy as np
from pathlib import Path
os.environ["TOKENIZERS_PARALLELISM"] = "true"
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
TOKDIR = ROOT / "tokenizers"
OUT = ROOT / "lm_data"; OUT.mkdir(exist_ok=True)
WORK = ROOT / "heldout"

# Characters of training text per language. Chosen so that even the most
# efficient tokenizer produces more tokens than any training budget we use.
TRAIN_CHARS_PER_LANG = int(float(os.environ.get("TRAIN_CHARS_M", "500")) * 1_000_000)
VAL_CHARS_PER_LANG = 4_000_000

def docs(paths, limit_chars, skip_chars=0):
    """Yield documents (split on blank lines) until limit_chars is reached."""
    n = 0; skipped = 0
    for p in paths:
        with open(p, encoding="utf-8", errors="ignore") as fh:
            buf = []
            for line in fh:
                if line.strip() == "":
                    if buf:
                        d = "".join(buf); buf = []
                        if skipped < skip_chars:
                            skipped += len(d); continue
                        yield d; n += len(d)
                        if n >= limit_chars: return
                else:
                    buf.append(line)

def shard_paths(lang):
    return sorted((CORPUS / lang).glob("shard_*.txt"))

def build_stream():
    """Interleave UK and EN documents 50/50 by characters, deterministically."""
    uk = docs(shard_paths("uk")[:-1], TRAIN_CHARS_PER_LANG)
    en = docs(shard_paths("en")[:-1], TRAIN_CHARS_PER_LANG)
    cu = ce = 0
    uk_done = en_done = False
    while not (uk_done and en_done):
        if (cu <= ce and not uk_done) or en_done:
            try:
                d = next(uk); cu += len(d); yield d
            except StopIteration:
                uk_done = True
        else:
            try:
                d = next(en); ce += len(d); yield d
            except StopIteration:
                en_done = True

def encode_to_bin(tok, doc_iter, out_path, eot_id, batch=2000):
    arrs = []; buf = []; total = 0
    def flush():
        nonlocal buf, total
        if not buf: return
        for e in tok.encode_batch(buf):
            arrs.append(np.asarray(e.ids + [eot_id], dtype=np.uint16))
            total += len(e.ids) + 1
        buf = []
    for d in doc_iter:
        buf.append(d)
        if len(buf) >= batch: flush()
    flush()
    a = np.concatenate(arrs) if arrs else np.zeros(0, np.uint16)
    a.tofile(out_path)
    del arrs; gc.collect()
    return len(a)

def main():
    names = sys.argv[1:] or [p.stem for p in sorted(TOKDIR.glob("*_v32k.json"))]
    stats = {}
    stats_path = OUT / "stats.json"
    if stats_path.exists():
        stats = json.load(open(stats_path))
    for name in names:
        d = OUT / name; d.mkdir(exist_ok=True)
        if (d / "train.bin").exists() and name in stats:
            print(f"{name}: cached ({stats[name]['train_tokens']:,} train tokens)"); continue
        tok = Tokenizer.from_file(str(TOKDIR / f"{name}.json"))
        eot = tok.token_to_id("<|endoftext|>")
        assert eot is not None and tok.get_vocab_size() <= 65535

        n_tr = encode_to_bin(tok, build_stream(), d / "train.bin", eot)
        # validation held out from the reserved shard, per language
        n_vu = encode_to_bin(tok, docs([WORK / "heldout_uk.txt"], VAL_CHARS_PER_LANG), d / "val_uk.bin", eot)
        n_ve = encode_to_bin(tok, docs([WORK / "heldout_en.txt"], VAL_CHARS_PER_LANG), d / "val_en.bin", eot)
        stats[name] = {"train_tokens": n_tr, "val_uk_tokens": n_vu, "val_en_tokens": n_ve,
                       "vocab": tok.get_vocab_size(),
                       "train_chars": 2 * TRAIN_CHARS_PER_LANG}
        json.dump(stats, open(stats_path, "w"), indent=1)
        print(f"{name}: train={n_tr:,} tok  val_uk={n_vu:,}  val_en={n_ve:,}  "
              f"(chars/token on train = {2*TRAIN_CHARS_PER_LANG/n_tr:.3f})", flush=True)

if __name__ == "__main__":
    main()
