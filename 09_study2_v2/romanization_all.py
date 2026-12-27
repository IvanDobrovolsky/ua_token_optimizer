"""Romanization measured on every tokenizer with a public vocabulary.

The published version reported six tokenizers. Table 1 covers eight, and the
two that were omitted -- cl100k and Qwen 3, the two with the least Cyrillic
vocabulary -- are exactly the ones where the conclusion can reverse. Reporting
the conclusion over a silently narrowed set is not defensible, so this script
measures all eight and lets the table say where the effect holds.

Run: venv/bin/python 09_study2_v2/romanization_all.py
"""
import os, gzip, re, json
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_TOKEN", open("/etc/secrets/hf").read().strip())
from pathlib import Path
import pandas as pd, tiktoken
from transformers import AutoTokenizer
import uklatn

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "09_study2_v2/results"; OUT.mkdir(parents=True, exist_ok=True)

REG = {
    "llama4":  ("hf", "meta-llama/Llama-4-Scout-17B-16E-Instruct", "Llama 4"),
    "gemma4":  ("hf", "google/gemma-4-E4B-it", "Gemma 4"),
    "o200k_base": ("tk", "o200k_base", "o200k"),
    "qwen3.5": ("hf", "Qwen/Qwen3.5-4B", "Qwen 3.5"),
    "mistral": ("hf", "mistralai/Mistral-Small-24B-Instruct-2501", "Mistral"),
    "grok":    ("hf", "Xenova/grok-1-tokenizer", "Grok"),
    "qwen3":   ("hf", "Qwen/Qwen3-32B", "Qwen 3"),
    "cl100k_base": ("tk", "cl100k_base", "cl100k"),
}
SYSTEMS = {"KMU 55": uklatn.KMU_55,
           "DSTU A": uklatn.DSTU_9112_A,
           "DSTU B": uklatn.DSTU_9112_B}

def load(k):
    kind, name, _ = REG[k]
    return tiktoken.get_encoding(name) if kind == "tk" else \
        AutoTokenizer.from_pretrained(name, token=os.environ["HF_TOKEN"])

def count(tok, text, chunk=400_000):
    n = 0
    for i in range(0, len(text), chunk):
        s = text[i:i+chunk]
        n += len(tok.encode_ordinary(s)) if hasattr(tok, "encode_ordinary") \
             else len(tok.encode(s, add_special_tokens=False))
    return n

def main():
    # Replicates the filter in 02_dictionary_benchmark/src/main.rs exactly:
    # strip the combining acute that marks stress, trim, lowercase, drop any
    # line containing a space, keep only words whose characters are Ukrainian
    # Cyrillic or an ASCII apostrophe, then sort and de-duplicate.
    import unicodedata
    ALLOWED = set(chr(c) for c in range(0x430, 0x44F + 1)) | set("iїєґ") | {"'"}
    ALLOWED |= {"\u0456", "\u0457", "\u0454", "\u0491"}
    src = ROOT / "04_optimization/data/stress.txt.gz"   # plain UTF-8 despite the name
    seen = set()
    with open(src, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.strip().replace("\u0301", "").lower()
            if not w or " " in w or len(w.encode()) < 2: continue
            if all(c in ALLOWED for c in w): seen.add(w)
    words = sorted(seen)
    cyr = " ".join(words)
    print(f"Ukrainian word forms: {len(words):,}  chars: {len(cyr):,}", flush=True)
    lat = {name: " ".join(uklatn.encode(w, t) for w in words)
           for name, t in SYSTEMS.items()}
    for n, v in lat.items(): print(f"  {n}: {len(v):,} chars", flush=True)

    rows = []
    for k, (_, _, label) in REG.items():
        tok = load(k)
        c = count(tok, cyr)
        r = {"tokenizer": k, "label": label, "cyrillic_tokens": c}
        for name in SYSTEMS:
            t = count(tok, lat[name])
            r[f"{name}_tokens"] = t
            r[f"{name}_pct"] = round(100 * (t - c) / c, 1)
        r["best_latin"] = min(SYSTEMS, key=lambda n: r[f"{n}_tokens"])
        r["best_latin_pct"] = r[f"{r['best_latin']}_pct"]
        r["cheaper"] = "Latin" if r["best_latin_pct"] < 0 else "Cyrillic"
        rows.append(r)
        print(f"{label:10} cyr={c:>10,}  " +
              "  ".join(f"{n}={r[f'{n}_pct']:+.1f}%" for n in SYSTEMS) +
              f"   cheaper={r['cheaper']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "romanization_all.csv", index=False)
    n_cyr = (df.cheaper == "Cyrillic").sum()
    print(f"\nCyrillic cheaper on {n_cyr}/{len(df)} tokenizers "
          f"(using each tokenizer's best romanization)")
    print(f"wrote {OUT/'romanization_all.csv'}")

if __name__ == "__main__":
    main()
