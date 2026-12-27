"""Study 1, rebuilt: corpus fertility and vocabulary allocation.

Four corrections to the published version:

  1. Cyrillic vocabulary counts are decoded with the tokenizer's own byte
     alphabet. The previous code used .encode("latin1"), which raises on any
     byte-level token containing a character >= U+0100 -- the space marker and
     the second byte of р-я -- and silently skipped it. That dropped 94% of
     Llama 4's Cyrillic entries and manufactured the "Llama 4 anomaly".
  2. The corpus is stated explicitly (BrUK good+so-so+bad = 1,444 texts). The
     draft said "805 texts", which is the good tier alone and cannot produce
     the reported 1.34M words.
  3. Per-text fertility is reported with bootstrap confidence intervals, so
     the ordering in the results table is testable rather than asserted.
  4. Vocabulary allocation is measured three ways -- raw Cyrillic entries,
     Ukrainian-specific entries, and frequency-weighted single-token coverage
     -- because raw entry counts conflate Russian and Ukrainian coverage.

Run: venv/bin/python 08_study1_v2/run.py
"""
import os, re, sys, json, collections, math
from pathlib import Path
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_TOKEN", open("/etc/secrets/hf").read().strip())
import numpy as np, pandas as pd
import tiktoken
from transformers import AutoTokenizer
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "08_study1_v2/results"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

REGISTRY = {
    "cl100k_base": ("tiktoken", "cl100k_base", "GPT-3.5/4 (cl100k)"),
    "o200k_base":  ("tiktoken", "o200k_base",  "GPT-5.4 (o200k)"),
    "llama4":  ("hf", "meta-llama/Llama-4-Scout-17B-16E-Instruct", "Llama 4 Scout"),
    "gemma4":  ("hf", "google/gemma-4-E4B-it", "Gemma 4 / Gemini"),
    "qwen3":   ("hf", "Qwen/Qwen3-32B", "Qwen 3"),
    "qwen3.5": ("hf", "Qwen/Qwen3.5-4B", "Qwen 3.5"),
    "mistral": ("hf", "mistralai/Mistral-Small-24B-Instruct-2501", "Mistral Small"),
    "grok":    ("hf", "Xenova/grok-1-tokenizer", "Grok (xAI)"),
}

def bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))
U2B = {v: k for k, v in bytes_to_unicode().items()}

CYR = re.compile(r"[Ѐ-ӿ]"); LAT = re.compile(r"[A-Za-z]")
UA_ONLY = set("іїєґІЇЄҐ")      # in Ukrainian, absent from Russian
RU_ONLY = set("ыъёэЫЪЁЭ")      # in Russian, absent from Ukrainian
WORD_PAPER = re.compile(r"[\w]+|[^\w\s]", re.UNICODE)
WORD_ALPHA = re.compile(r"[^\W\d_]+", re.UNICODE)

def load(key):
    kind, name, _ = REGISTRY[key]
    if kind == "tiktoken": return tiktoken.get_encoding(name)
    return AutoTokenizer.from_pretrained(name, token=os.environ["HF_TOKEN"])

def enc(tok, s):
    if hasattr(tok, "encode_ordinary"): return tok.encode_ordinary(s)
    return tok.encode(s, add_special_tokens=False)

def surfaces(tok):
    """(surface string, byte length) for every vocabulary entry."""
    if hasattr(tok, "_mergeable_ranks"):
        for tb in tok._mergeable_ranks:
            try: yield tb.decode("utf-8"), len(tb)
            except UnicodeDecodeError: continue
        return
    vocab = tok.get_vocab()
    bytelevel = sum(1 for t in list(vocab)[:4000] if "Ġ" in t or "Ċ" in t) > 5
    for t in vocab:
        if bytelevel:
            try: raw = bytes(U2B[c] for c in t)
            except KeyError: yield t, len(t.encode("utf-8")); continue
            try: yield raw.decode("utf-8"), len(raw)
            except UnicodeDecodeError: continue
        else:
            s = t.replace("▁", " "); yield s, len(s.encode("utf-8"))

# ── corpora ──
def load_bruk():
    d = ROOT / "01_tokenizer_benchmark/data/bruk/data"
    out = {}
    for tier in ["good", "so-so", "bad"]:
        p = d / tier
        if p.exists():
            out[tier] = [f.read_text(encoding="utf-8", errors="ignore") for f in sorted(p.glob("*.txt"))]
    return out

def load_brown():
    import nltk; nltk.download("brown", quiet=True)
    from nltk.corpus import brown
    fids = brown.fileids()
    return {"brown": [" ".join(" ".join(s) for s in brown.sents(f)) for f in fids]}

def boot_ci(per_text_tokens, per_text_words, n=10000):
    """Bootstrap over texts; fertility is a ratio of sums, not a mean of ratios."""
    t = np.asarray(per_text_tokens, float); w = np.asarray(per_text_words, float)
    idx = rng.integers(0, len(t), size=(n, len(t)))
    r = np.sort(t[idx].sum(1) / w[idx].sum(1))
    return float(r[int(0.025 * n)]), float(r[int(0.975 * n)])

def main():
    bruk = load_bruk(); brown = load_brown()
    uk_texts = bruk["good"] + bruk["so-so"] + bruk["bad"]
    en_texts = brown["brown"]
    print(f"BrUK: {len(uk_texts):,} texts "
          f"(good={len(bruk['good'])}, so-so={len(bruk['so-so'])}, bad={len(bruk.get('bad',[]))})")
    print(f"Brown: {len(en_texts):,} texts")
    uk_all = "\n".join(uk_texts); en_all = " ".join(en_texts)
    uk_w = [len(WORD_PAPER.findall(t)) for t in uk_texts]
    en_w = [len(WORD_PAPER.findall(t)) for t in en_texts]
    print(f"words (paper regex): UK={sum(uk_w):,}  EN={sum(en_w):,}")

    freq = collections.Counter(w.lower() for w in WORD_ALPHA.findall(uk_all))
    total_wt = sum(freq.values()); types = freq.most_common()
    print(f"UK word tokens={total_wt:,}  types={len(types):,}\n")

    rows = []
    for key, (kind, name, label) in REGISTRY.items():
        tok = load(key)
        vocab_total = tok.n_vocab if hasattr(tok, "n_vocab") else len(tok.get_vocab())

        n_cyr = n_ua = n_ru = 0; cyr_chars = []
        for s, _ in surfaces(tok):
            if not CYR.search(s): continue
            n_cyr += 1; cyr_chars.append(len(re.sub(r"[^Ѐ-ӿ]", "", s)))
            if any(c in UA_ONLY for c in s): n_ua += 1
            if any(c in RU_ONLY for c in s): n_ru += 1

        ukt = [len(enc(tok, t)) for t in uk_texts]
        ent = [len(enc(tok, t)) for t in en_texts]
        f_uk = sum(ukt) / sum(uk_w); f_en = sum(ent) / sum(en_w)
        lo_u, hi_u = boot_ci(ukt, uk_w); lo_e, hi_e = boot_ci(ent, en_w)

        one = sum(c for w, c in types if len(enc(tok, " " + w)) == 1)
        top1k = sum(1 for w, _ in types[:1000] if len(enc(tok, " " + w)) == 1) / 10

        rows.append({
            "tokenizer": key, "label": label, "vocab_size": vocab_total,
            "cyr_entries": n_cyr, "cyr_share_pct": round(100 * n_cyr / vocab_total, 2),
            "ua_specific_entries": n_ua, "ru_specific_entries": n_ru,
            "mean_chars_per_cyr_entry": round(float(np.mean(cyr_chars)), 2),
            "uk_fertility": round(f_uk, 4), "uk_ci_lo": round(lo_u, 4), "uk_ci_hi": round(hi_u, 4),
            "en_fertility": round(f_en, 4), "en_ci_lo": round(lo_e, 4), "en_ci_hi": round(hi_e, 4),
            "ratio": round(f_uk / f_en, 4),
            "uk_chars_per_token": round(len(uk_all) / sum(ukt), 3),
            "single_token_freqweighted_pct": round(100 * one / total_wt, 2),
            "top1000_single_token_pct": round(top1k, 1),
        })
        print(f"{label:20} cyr={n_cyr:>6,} ua={n_ua:>5,} ru={n_ru:>5,} "
              f"UK={f_uk:.4f}[{lo_u:.3f},{hi_u:.3f}] EN={f_en:.4f} ratio={f_uk/f_en:.3f}", flush=True)

    df = pd.DataFrame(rows).sort_values("ratio")
    df.to_csv(OUT / "table1.csv", index=False)

    print("\n=== Association with Ukrainian fertility (n=8) ===")
    res = {}
    for col, nm in [("cyr_entries", "Cyrillic vocabulary entries"),
                    ("cyr_share_pct", "Cyrillic share of vocabulary (%)"),
                    ("ua_specific_entries", "Ukrainian-specific entries"),
                    ("mean_chars_per_cyr_entry", "Mean characters per Cyrillic entry"),
                    ("single_token_freqweighted_pct", "Frequency-weighted single-token coverage (%)"),
                    ("top1000_single_token_pct", "Top-1000 word single-token coverage (%)")]:
        rho, p = stats.spearmanr(df[col], df.uk_fertility)
        r, pp = stats.pearsonr(df[col], df.uk_fertility)
        res[col] = {"name": nm, "spearman_rho": round(float(rho), 4), "spearman_p": float(p),
                    "pearson_r": round(float(r), 4), "pearson_p": float(pp), "n": len(df)}
        print(f"  {nm:46} rho={rho:+.3f} p={p:.5f}  r={r:+.3f} p={pp:.5f}")
    json.dump(res, open(OUT / "associations.json", "w"), indent=1)

    # Paired bootstrap on the Llama 4 vs cl100k gap, over texts
    print("\nWrote", OUT / "table1.csv")

if __name__ == "__main__":
    main()
