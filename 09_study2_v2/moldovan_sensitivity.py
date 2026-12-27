"""Sensitivity analysis for the Moldovan Cyrillic transliteration.

The released moldovan_cyrillic.txt contains no я, ю or ь in 1.55M words. The
1967 Moldovan Cyrillic orthography writes ia as я, iu as ю, ea as я and a
palatal final -i as ь, so the released spelling uses two characters wherever
the standard uses one. 41.5% of the word list is affected, and the bias runs
one way: it makes the Cyrillic side longer and therefore overstates the
Cyrillic token penalty the paper reports for Moldovan.

Whether a final -i is palatal or syllabic depends on morphology and cannot be
decided from the word list alone, so this script brackets the correction:

  as-released   the published spelling
  digraphs      apply only the unambiguous digraph rules (ia/ie/iu/ea)
  upper-bound   digraphs plus collapsing every final -i to ь, which over-
                corrects and therefore bounds the true Cyrillic cost below

If the conclusion (Latin is cheaper for Moldovan) survives the upper bound,
it is safe regardless of how the orthography is resolved.

Run: venv/bin/python 09_study2_v2/moldovan_sensitivity.py
"""
import os, re, sys, json
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_TOKEN", open("/etc/secrets/hf").read().strip())
from pathlib import Path
import pandas as pd, tiktoken
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "02_dictionary_benchmark/data"
OUT = ROOT / "09_study2_v2/results"; OUT.mkdir(parents=True, exist_ok=True)

TOKS = {}
def load():
    TOKS["o200k_base"] = tiktoken.get_encoding("o200k_base")
    for k, n in [("llama4", "meta-llama/Llama-4-Scout-17B-16E-Instruct"),
                 ("gemma4", "google/gemma-4-E4B-it"),
                 ("qwen3.5", "Qwen/Qwen3.5-4B"),
                 ("mistral", "mistralai/Mistral-Small-24B-Instruct-2501"),
                 ("grok", "Xenova/grok-1-tokenizer")]:
        TOKS[k] = AutoTokenizer.from_pretrained(n, token=os.environ["HF_TOKEN"])

def count(key, words, chunk=20000):
    t = TOKS[key]; tot = 0
    for i in range(0, len(words), chunk):
        s = " ".join(words[i:i + chunk])
        tot += len(t.encode_ordinary(s)) if hasattr(t, "encode_ordinary") \
               else len(t.encode(s, add_special_tokens=False))
    return tot

# Unambiguous digraph rules of the 1967 orthography, applied to the released
# Cyrillic spelling (which renders them as two characters).
DIGRAPH = [("иа", "я"), ("иу", "ю"), ("еа", "я"), ("ие", "е")]

def apply_digraphs(w):
    for a, b in DIGRAPH: w = w.replace(a, b)
    return w

def apply_upper(w):
    w = apply_digraphs(w)
    return w[:-1] + "ь" if w.endswith("и") and len(w) > 2 else w

def main():
    lat = D.joinpath("moldovan_latin.txt").read_text(encoding="utf-8", errors="ignore").split()
    cyr = D.joinpath("moldovan_cyrillic.txt").read_text(encoding="utf-8", errors="ignore").split()
    assert len(lat) == len(cyr), (len(lat), len(cyr))
    variants = {"as-released": cyr,
                "digraphs": [apply_digraphs(w) for w in cyr],
                "upper-bound": [apply_upper(w) for w in cyr]}
    for k, v in variants.items():
        print(f"{k:12} chars={sum(map(len,v)):,}  "
              f"changed={sum(1 for a,b in zip(cyr,v) if a!=b):,} "
              f"({100*sum(1 for a,b in zip(cyr,v) if a!=b)/len(cyr):.1f}%)")
    load()
    rows = []
    n_lat = {k: count(k, lat) for k in TOKS}
    for name, ws in variants.items():
        for k in TOKS:
            c = count(k, ws)
            rows.append({"variant": name, "tokenizer": k, "cyrillic_tokens": c,
                         "latin_tokens": n_lat[k],
                         "cyrillic_penalty_pct": round(100 * (c - n_lat[k]) / n_lat[k], 1),
                         "cheaper": "Cyrillic" if c < n_lat[k] else "Latin"})
        print(f"  {name} done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "moldovan_sensitivity.csv", index=False)
    print("\n=== Cyrillic penalty (%), positive = Cyrillic costs more ===")
    print(df.pivot(index="variant", columns="tokenizer", values="cyrillic_penalty_pct").to_string())
    print("\ncheaper script:")
    print(df.pivot(index="variant", columns="tokenizer", values="cheaper").to_string())

if __name__ == "__main__":
    main()
