"""Train multilingual byte-level BPE tokenizers with a controlled Ukrainian share.

Design. Production tokenizers do not use a flat language mix; they resample by
temperature, p_i proportional to n_i^alpha, so that low-resource languages are
over-sampled relative to their raw size. We hold the total training budget and
the vocabulary fixed, apply the same temperature to the non-Ukrainian languages
in every condition, and vary only Ukrainian's share of the budget. Anything that
changes between conditions is therefore Ukrainian allocation alone.

Conditions are named uk<share>_<vocab>. A LANGS override supports the
with/without-Russian contrast that tests whether a script-mate helps Ukrainian
through shared merges or competes with it for vocabulary.

Run: BUDGET_MB=2000 VOCAB=131072 venv/bin/python 10_multilingual/scripts/01_train.py
"""
import os, sys, json, time, resource
from pathlib import Path
os.environ["TOKENIZERS_PARALLELISM"] = "true"
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers, Regex

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
OUT = ROOT / "tokenizers"; OUT.mkdir(exist_ok=True)
WORK = Path("/private/tmp/claude-501/-Users-tati-Desktop-ivan-ua-token-optimizer/6c5000fb-7845-4f2d-8156-03a4cb59b2fe/scratchpad/mlwork")
WORK.mkdir(parents=True, exist_ok=True)

O200K = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
ALPHABET = pre_tokenizers.ByteLevel.alphabet()
HELDOUT_MB = 20          # reserved from the tail of each language, never trained on

BUDGET = int(os.environ.get("BUDGET_MB", "2000")) * 1024**2
VOCAB = int(os.environ.get("VOCAB", "131072"))
ALPHA = float(os.environ.get("ALPHA", "0.3"))     # temperature exponent for the non-UK mix


def shards(lang):
    return sorted((CORPUS / lang).glob("shard_*.txt"))


# Temperature weights must come from the NATURAL corpus sizes, not from our
# local pools. Our pools are deliberately uniform (~510 MB each), so weighting
# by them makes n_i^alpha identical for every language and the temperature a
# no-op. These are summed train-parquet bytes from the FineWeb-2/FineWeb repos,
# retrieved 2026-09-23 (the repos are live; re-measure before quoting).
NATURAL = json.load(open(ROOT / "corpus_natural_sizes.json"))

def lang_bytes(lang):
    return NATURAL[lang]

def pool_bytes(lang):
    return sum(p.stat().st_size for p in shards(lang))


def held_out(lang):
    """Reserve the tail of the last shard; deterministic and never trained on."""
    p = WORK / f"heldout_{lang}.txt"
    if not p.exists():
        data = shards(lang)[-1].read_text(encoding="utf-8", errors="ignore")
        docs = data.split("\n\n")
        keep, n = [], 0
        for d in reversed(docs):
            keep.append(d); n += len(d.encode()) + 2
            if n >= HELDOUT_MB * 1024**2: break
        p.write_text("\n\n".join(reversed(keep)), encoding="utf-8")
    return p


def take(lang, nbytes, out, skip=0):
    """Concatenate nbytes of training text after skipping `skip` bytes.

    `skip` gives paired resampling: the same offset across conditions keeps a
    comparison paired, and varying it across seeds resamples the pool.
    """
    held = held_out(lang).stat().st_size
    sh = shards(lang)
    budget_in_last = max(0, sh[-1].stat().st_size - held)
    got = 0; skipped = 0
    with open(out, "w", encoding="utf-8") as fh:
        for i, f in enumerate(sh):
            if got >= nbytes: break
            cap = budget_in_last if i == len(sh) - 1 else f.stat().st_size
            with open(f, encoding="utf-8", errors="ignore") as src:
                read = 0
                for line in src:
                    n = len(line.encode())
                    if skipped < skip:
                        skipped += n; read += n
                        if read >= cap: break
                        continue
                    fh.write(line); got += n; read += n
                    if got >= nbytes or read >= cap: break
    return got


def mix(uk_share, langs, alpha=ALPHA, drop=None):
    """Budget split: Ukrainian gets uk_share; the rest split by temperature.

    `drop` removes a language and redistributes its bytes across the remaining
    non-Ukrainian ones in proportion to their weights, so the with/without
    contrast changes only that language's presence -- total budget, vocabulary
    and Ukrainian's absolute bytes all stay fixed.
    """
    others = [l for l in langs if l != "uk" and l != drop]
    w = {l: lang_bytes(l) ** alpha for l in others}
    tot = sum(w.values())
    out = {"uk": int(BUDGET * uk_share)} if "uk" in langs else {}
    rest = BUDGET - out.get("uk", 0)
    for l in others:
        out[l] = int(rest * w[l] / tot)
    return out


def train(name, uk_share, langs, vocab=VOCAB, drop=None, seed=0):
    dest = OUT / f"{name}.json"
    if dest.exists():
        print(f"  {name}: cached"); return dest
    t0 = time.time()
    alloc = mix(uk_share, langs, drop=drop)
    files = []; delivered = {}
    for l, nb in sorted(alloc.items()):
        if nb <= 0: continue
        p = WORK / f"{name}_{l}.txt"
        # seed offsets the read window; identical across conditions at seed 0
        skip = seed * 40 * 1024**2
        got = take(l, nb, p, skip=skip); files.append(str(p)); delivered[l] = got
        if got < nb * 0.98:
            raise SystemExit(f"{name}: {l} under-delivered {got/1024**2:.0f} MB "
                             f"of {nb/1024**2:.0f} MB requested -- pool exhausted")
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(O200K), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.train(files, trainers.BpeTrainer(
        vocab_size=vocab, special_tokens=["<|endoftext|>"],
        initial_alphabet=ALPHABET, show_progress=False))
    tok.save(str(dest))
    json.dump({"uk_share": uk_share, "langs": langs, "alpha": ALPHA,
               "budget_bytes": BUDGET, "vocab": vocab, "drop": drop, "seed": seed,
               "requested_bytes": alloc, "delivered_bytes": delivered},
              open(OUT / f"{name}.meta.json", "w"), indent=1)
    for f in files:
        try: os.remove(f)
        except OSError: pass
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3
    print(f"  {name}: vocab={tok.get_vocab_size():,} uk={uk_share:.0%} "
          f"{time.time()-t0:.0f}s peakRSS={rss:.1f}GB", flush=True)
    return dest


ALL = ["en", "uk", "ru", "bg", "de", "fr", "es", "pl", "zh", "ar"]
NO_RU = [l for l in ALL if l != "ru"]

if __name__ == "__main__":
    # allocation sweep: Ukrainian's natural alpha=0.3 share is 4.71%, so these
    # points bracket it; and the paired Russian contrast at three seeds.
    conds = [(f"ml_uk{int(s*100):02d}", s, ALL, None, 0)
             for s in (0.00, 0.02, 0.05, 0.10, 0.20)]
    for sd in (0, 1, 2):
        conds.append((f"ru_with_s{sd}", 0.05, ALL, None, sd))
        conds.append((f"ru_without_s{sd}", 0.05, ALL, "ru", sd))
    if "CONDS" in os.environ:
        conds = [tuple(c) for c in json.loads(os.environ["CONDS"])]
    print(f"budget={BUDGET/1024**3:.1f}GB vocab={VOCAB:,} alpha={ALPHA}")
    print(f"natural alpha={ALPHA} shares: " +
          " ".join(f"{l}={100*lang_bytes(l)**ALPHA/sum(lang_bytes(x)**ALPHA for x in ALL):.1f}%"
                   for l in ALL) + "\n")
    for name, share, langs, drop, seed in conds:
        train(name, share, langs, drop=drop, seed=seed)
