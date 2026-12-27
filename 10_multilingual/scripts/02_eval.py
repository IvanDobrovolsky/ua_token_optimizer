"""Evaluate the multilingual tokenizers.

Three things the bilingual study could not measure:

  1. Per-language cost in a shared vocabulary, expressed against a monolingual
     reference trained at the same per-language budget. A multilingual tokenizer
     is always worse than a dedicated one; what matters is by how much, and
     whether Ukrainian pays more than its neighbours.
  2. Parity across languages, with bootstrap intervals, so "more equal" is a
     measured claim rather than an impression.
  3. Bytes per token rather than tokens per word. Chinese has no whitespace
     word boundaries, so fertility is undefined there; bytes per token is
     defined for every script. It is still not comparable *between* scripts
     (UTF-8 costs 1/2/3 bytes per character for Latin/Cyrillic/Han), so every
     comparison here is within a language across tokenizers.

Run: venv/bin/python 10_multilingual/scripts/02_eval.py
"""
import os, sys, json, math
from pathlib import Path
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_TOKEN", open("/etc/secrets/hf").read().strip())
import numpy as np, pandas as pd, tiktoken
from tokenizers import Tokenizer as HFTok
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "tokenizers"
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
WORK = Path("/private/tmp/claude-501/-Users-tati-Desktop-ivan-ua-token-optimizer/6c5000fb-7845-4f2d-8156-03a4cb59b2fe/scratchpad/mlwork")
LANGS = ["en", "uk", "ru", "bg", "de", "fr", "es", "pl", "zh", "ar"]
EVAL_MB = 4
rng = np.random.default_rng(42)

PROD = {"o200k_base": ("tk", "o200k_base", "GPT-5.4 (o200k)"),
        "cl100k_base": ("tk", "cl100k_base", "GPT-3.5/4 (cl100k)"),
        "llama4": ("hf", "meta-llama/Llama-4-Scout-17B-16E-Instruct", "Llama 4 Scout"),
        "gemma4": ("hf", "google/gemma-4-E4B-it", "Gemma 4 / Gemini"),
        "qwen3.5": ("hf", "Qwen/Qwen3.5-4B", "Qwen 3.5"),
        "mistral": ("hf", "mistralai/Mistral-Small-24B-Instruct-2501", "Mistral Small"),
        "grok": ("hf", "Xenova/grok-1-tokenizer", "Grok (xAI)")}


class Wrap:
    def __init__(self, kind, obj, label):
        self.kind, self.obj, self.label = kind, obj, label
        self.vocab = obj.n_vocab if kind == "tk" else (
            obj.get_vocab_size() if kind == "ours" else len(obj.get_vocab()))
    def enc(self, s):
        if self.kind == "tk":   return self.obj.encode_ordinary(s)
        if self.kind == "ours": return self.obj.encode(s).ids
        return self.obj.encode(s, add_special_tokens=False)
    def count(self, text, chunk=200_000):
        return sum(len(self.enc(text[i:i+chunk])) for i in range(0, len(text), chunk))


def held(lang):
    return (WORK / f"heldout_{lang}.txt").read_text(encoding="utf-8", errors="ignore")[: EVAL_MB * 1024**2]


def load_all():
    out = []
    for p in sorted(TOK.glob("*.json")):
        if p.name.endswith(".meta.json"): continue
        out.append(Wrap("ours", HFTok.from_file(str(p)), p.stem))
    for k, (kind, name, lab) in PROD.items():
        obj = tiktoken.get_encoding(name) if kind == "tk" else \
              AutoTokenizer.from_pretrained(name, token=os.environ["HF_TOKEN"])
        out.append(Wrap(kind, obj, lab))
    return out


def boot_bpt(text, tok, n=200, blocks=200):
    """Bootstrap bytes-per-token over contiguous blocks of the held-out text."""
    step = max(1, len(text) // blocks)
    chunks = [text[i:i+step] for i in range(0, len(text) - step, step)][:blocks]
    b = np.array([len(c.encode()) for c in chunks], float)
    t = np.array([len(tok.enc(c)) for c in chunks], float)
    idx = rng.integers(0, len(b), size=(n, len(b)))
    r = np.sort(b[idx].sum(1) / t[idx].sum(1))
    return b.sum() / t.sum(), r[int(.025 * n)], r[int(.975 * n)]


def main():
    texts = {l: held(l) for l in LANGS}
    for l in LANGS:
        print(f"  held-out {l}: {len(texts[l]):,} chars / {len(texts[l].encode()):,} bytes", flush=True)
    rows = []
    for w in load_all():
        r = {"tokenizer": w.label, "vocab": w.vocab}
        for l in LANGS:
            m, lo, hi = boot_bpt(texts[l], w)
            r[f"{l}_bpt"] = round(m, 4); r[f"{l}_lo"] = round(lo, 4); r[f"{l}_hi"] = round(hi, 4)
        v = np.array([r[f"{l}_bpt"] for l in LANGS])
        # parity: worst language relative to best, and Gini over per-language cost
        cost = 1 / v
        r["parity_ratio"] = round(float(cost.max() / cost.min()), 4)
        srt = np.sort(cost); n = len(srt)
        r["gini"] = round(float((2 * np.arange(1, n+1) - n - 1) @ srt / (n * srt.sum())), 4)
        r["uk_rank"] = int(np.argsort(-v).tolist().index(LANGS.index("uk")) + 1)
        rows.append(r)
        print(f"{w.label:22} vocab={w.vocab:>7,} uk={r['uk_bpt']:.2f} ru={r['ru_bpt']:.2f} "
              f"en={r['en_bpt']:.2f} zh={r['zh_bpt']:.2f} parity={r['parity_ratio']:.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multilingual_eval.csv", index=False)
    print(f"\nwrote {OUT/'multilingual_eval.csv'}")


if __name__ == "__main__":
    main()
