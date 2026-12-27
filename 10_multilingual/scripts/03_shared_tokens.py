"""Does a script-mate help or compete? Decompose Ukrainian's tokens.

Study 1 found that Cyrillic vocabulary in production tokenizers is mostly
Russian: Llama 4 holds 677 Ukrainian-specific entries against 2,324
Russian-specific ones. Two readings follow, with opposite implications.

  Sharing:     Russian data buys merges Ukrainian also uses, so Ukrainian rides
               along on a bigger language's allocation.
  Competition: Russian consumes vocabulary that would otherwise have gone to
               Ukrainian-specific forms, so Ukrainian pays for its neighbour.

Both predict the same aggregate fertility change in some regimes, so we
decompose instead. For each tokenizer we tokenize held-out Ukrainian and label
every emitted token by where else it is used: only in Ukrainian text, shared
with Russian, shared with other Cyrillic (Bulgarian), or script-neutral. The
paired with/without-Russian arms then show whether removing Russian costs
Ukrainian its shared tokens or frees budget for Ukrainian-specific ones.

Run: venv/bin/python 10_multilingual/scripts/03_shared_tokens.py
"""
import os, json, collections
from pathlib import Path
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np, pandas as pd
from tokenizers import Tokenizer as HFTok

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "tokenizers"; OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
WORK = Path("/private/tmp/claude-501/-Users-tati-Desktop-ivan-ua-token-optimizer/6c5000fb-7845-4f2d-8156-03a4cb59b2fe/scratchpad/mlwork")
SAMPLE_MB = 3

def held(lang, mb=SAMPLE_MB):
    return (WORK / f"heldout_{lang}.txt").read_text(encoding="utf-8", errors="ignore")[: mb * 1024**2]

def ids(tok, text, chunk=200_000):
    out = []
    for i in range(0, len(text), chunk):
        out.extend(tok.encode(text[i:i+chunk]).ids)
    return out

def main():
    texts = {l: held(l) for l in ["uk", "ru", "bg", "en"]}
    rows = []
    for p in sorted(TOK.glob("*.json")):
        if p.name.endswith(".meta.json"): continue
        tok = HFTok.from_file(str(p))
        uk = ids(tok, texts["uk"])
        sets = {l: set(ids(tok, texts[l])) for l in ["ru", "bg", "en"]}
        n = len(uk)
        cnt = collections.Counter()
        for t in uk:
            in_ru, in_bg, in_en = t in sets["ru"], t in sets["bg"], t in sets["en"]
            if in_en:                 cnt["script_neutral"] += 1   # also used by Latin text
            elif in_ru and in_bg:     cnt["cyrillic_common"] += 1
            elif in_ru:               cnt["shared_with_ru"] += 1
            elif in_bg:               cnt["shared_with_bg"] += 1
            else:                     cnt["ukrainian_only"] += 1
        r = {"tokenizer": p.stem, "uk_tokens": n,
             "uk_bytes_per_token": round(len(texts["uk"].encode()) / n, 4)}
        for k in ["ukrainian_only", "shared_with_ru", "shared_with_bg",
                  "cyrillic_common", "script_neutral"]:
            r[k + "_pct"] = round(100 * cnt[k] / n, 2)
        # how much of the vocabulary is reachable from Ukrainian at all
        r["distinct_uk_types"] = len(set(uk))
        r["vocab"] = tok.get_vocab_size()
        r["uk_vocab_use_pct"] = round(100 * len(set(uk)) / tok.get_vocab_size(), 2)
        rows.append(r)
        print(f"{p.stem:18} uk_bpt={r['uk_bytes_per_token']:.3f} "
              f"uk-only={r['ukrainian_only_pct']:5.1f}% +ru={r['shared_with_ru_pct']:5.1f}% "
              f"cyr-common={r['cyrillic_common_pct']:5.1f}% neutral={r['script_neutral_pct']:5.1f}% "
              f"vocab-used={r['uk_vocab_use_pct']:.1f}%", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shared_tokens.csv", index=False)

    # paired with/without-Russian contrast
    w = df[df.tokenizer.str.startswith("ru_with_")].sort_values("tokenizer")
    o = df[df.tokenizer.str.startswith("ru_without_")].sort_values("tokenizer")
    if len(w) and len(w) == len(o):
        d = w.uk_bytes_per_token.values - o.uk_bytes_per_token.values
        print(f"\n=== paired Russian contrast ({len(d)} seeds) ===")
        print(f"  uk bytes/token  with RU: {w.uk_bytes_per_token.mean():.4f}"
              f"   without RU: {o.uk_bytes_per_token.mean():.4f}")
        print(f"  paired delta (with - without): {d.mean():+.4f} "
              f"(range {d.min():+.4f}..{d.max():+.4f})")
        print(f"  -> Russian {'HELPS' if d.mean() > 0 else 'COSTS'} Ukrainian "
              f"{abs(100*d.mean()/o.uk_bytes_per_token.mean()):.2f}% of bytes/token")
        print(f"  uk-only share  with RU: {w.ukrainian_only_pct.mean():.1f}%"
              f"   without RU: {o.ukrainian_only_pct.mean():.1f}%")
    print(f"\nwrote {OUT/'shared_tokens.csv'}")

if __name__ == "__main__":
    main()
