"""Intrinsic evaluation of the new tokenizers against production tokenizers.

Reports every metric under a single, stated protocol rather than mixing
full-text and word-by-word numbers across tables as the earlier draft did:

  bytes_per_token   -- primary, tokenizer-agnostic, comparable across vocabularies
  chars_per_token   -- same quantity in characters
  fertility_text    -- tokens per word, continuous-text encoding (Table 1 protocol)
  fertility_word    -- tokens per word, isolated-word encoding (old Table 5 protocol)

Test sets: held-out FineWeb (in-domain for ours, out-of-domain for production)
and BrUK / Brown (out-of-domain for ours, the earlier draft's benchmark).
"""
import os, re, sys, json, collections
from pathlib import Path
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_TOKEN", open("/etc/secrets/hf").read().strip())
import numpy as np
import tiktoken
from tokenizers import Tokenizer as HFTok
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
TOKDIR = ROOT / "tokenizers"
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
WORK = ROOT / "heldout"

PROD = {
    "cl100k_base": ("tiktoken", "cl100k_base", "GPT-3.5/4 (cl100k)"),
    "o200k_base":  ("tiktoken", "o200k_base",  "GPT-5.4 (o200k)"),
    "llama4":  ("hf", "meta-llama/Llama-4-Scout-17B-16E-Instruct", "Llama 4 Scout"),
    "gemma4":  ("hf", "google/gemma-4-E4B-it", "Gemma 4 / Gemini"),
    "qwen3":   ("hf", "Qwen/Qwen3-32B", "Qwen 3"),
    "qwen3.5": ("hf", "Qwen/Qwen3.5-4B", "Qwen 3.5"),
    "mistral": ("hf", "mistralai/Mistral-Small-24B-Instruct-2501", "Mistral Small"),
    "grok":    ("hf", "Xenova/grok-1-tokenizer", "Grok (xAI)"),
}

WORD_RE = re.compile(r"[\w]+|[^\w\s]", re.UNICODE)   # the draft's "paper method"
CHUNK = 200_000                                      # chars per encode call

def load_test_sets(mb=8):
    ts = {}
    for lang, f in [("uk", WORK / "heldout_uk.txt"), ("en", WORK / "heldout_en.txt")]:
        t = f.read_text(encoding="utf-8", errors="ignore")[: mb * 1024 * 1024]
        ts[f"fineweb_{lang}"] = t
    bruk = REPO / "01_tokenizer_benchmark/data/bruk/data"
    parts = []
    for folder in ["good", "so-so", "bad"]:
        d = bruk / folder
        if d.exists():
            parts += [p.read_text(encoding="utf-8", errors="ignore") for p in sorted(d.glob("*.txt"))]
    ts["bruk_uk"] = "\n".join(parts)
    import nltk; nltk.download("brown", quiet=True)
    from nltk.corpus import brown
    ts["brown_en"] = " ".join(" ".join(s) for s in brown.sents())
    return ts

class Wrap:
    """Uniform encode() over tiktoken / transformers / raw tokenizers files."""
    def __init__(self, kind, obj, label, vocab):
        self.kind, self.obj, self.label, self.vocab = kind, obj, label, vocab
    def encode(self, s):
        if self.kind == "tiktoken": return self.obj.encode_ordinary(s)
        if self.kind == "hf":       return self.obj.encode(s, add_special_tokens=False)
        return self.obj.encode(s).ids
    def encode_many(self, xs):
        if self.kind == "ours": return [e.ids for e in self.obj.encode_batch(xs)]
        if self.kind == "hf":   return self.obj(xs, add_special_tokens=False)["input_ids"]
        return self.obj.encode_ordinary_batch(xs)
    def count(self, text):
        return sum(len(self.encode(text[i:i + CHUNK])) for i in range(0, len(text), CHUNK))

def load_all():
    toks = []
    for p in sorted(TOKDIR.glob("*.json")):
        t = HFTok.from_file(str(p))
        toks.append(Wrap("ours", t, f"ours:{p.stem}", t.get_vocab_size()))
    for key, (kind, name, label) in PROD.items():
        if kind == "tiktoken":
            e = tiktoken.get_encoding(name); toks.append(Wrap("tiktoken", e, label, e.n_vocab))
        else:
            e = AutoTokenizer.from_pretrained(name, token=os.environ["HF_TOKEN"])
            toks.append(Wrap("hf", e, label, len(e.get_vocab())))
    return toks

def main():
    ts = load_test_sets()
    for k, v in ts.items():
        print(f"test set {k}: {len(v):,} chars, {len(v.encode()):,} bytes", flush=True)
    # isolated-word sample per language, for the old protocol
    words = {}
    for k, v in ts.items():
        ws = [w for w in WORD_RE.findall(v) if w.strip()][:20000]
        words[k] = ws

    rows = []
    for w in load_all():
        r = {"tokenizer": w.label, "vocab": w.vocab}
        for name, text in ts.items():
            nb = len(text.encode()); nc = len(text); nw = len(WORD_RE.findall(text))
            nt = w.count(text)
            r[f"{name}__bytes_per_token"] = round(nb / nt, 3)
            r[f"{name}__chars_per_token"] = round(nc / nt, 3)
            r[f"{name}__fertility_text"] = round(nt / nw, 4)
            ids = w.encode_many(words[name])
            r[f"{name}__fertility_word"] = round(sum(len(i) for i in ids) / len(ids), 4)
        for proto in ["fertility_text", "fertility_word", "bytes_per_token"]:
            for pair, (u, e) in {"fineweb": ("fineweb_uk", "fineweb_en"),
                                 "bruk_brown": ("bruk_uk", "brown_en")}.items():
                a, b = r[f"{u}__{proto}"], r[f"{e}__{proto}"]
                r[f"ratio_{pair}__{proto}"] = round(a / b, 4)
        rows.append(r)
        print(f'{w.label:28} vocab={w.vocab:>7,} '
              f'UK/EN(text,fineweb)={r["ratio_fineweb__fertility_text"]:.3f} '
              f'UK/EN(text,bruk)={r["ratio_bruk_brown__fertility_text"]:.3f} '
              f'UKbytes/tok={r["fineweb_uk__bytes_per_token"]:.2f}', flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tokenizer_eval.csv", index=False)
    df.to_json(OUT / "tokenizer_eval.json", orient="records", indent=1)
    print(f"\nwrote {OUT/'tokenizer_eval.csv'}")

if __name__ == "__main__":
    main()
