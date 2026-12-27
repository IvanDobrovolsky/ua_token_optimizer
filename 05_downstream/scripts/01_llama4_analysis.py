"""Mechanistic analysis of why Llama 4 has the lowest Ukrainian overhead.

Reviewer shL10: "Llama 4 achieves the lowest native overhead (1.68x) despite
allocating only 1,439 entries to Cyrillic. The specific mechanism remains
unexplored."

That premise rests on a measurement bug (see vocab_stats below: the true count
is 22,832). This script replaces the anecdote with frequency-weighted coverage
statistics computed on the BrUK corpus.
"""
import os, re, sys, json, collections
from pathlib import Path
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_TOKEN", open("/etc/secrets/hf").read().strip())
import tiktoken
from transformers import AutoTokenizer

ROOT = Path("/Users/tati/Desktop/ivan/ua-token-optimizer")
OUT = ROOT / "05_downstream" / "results"; OUT.mkdir(parents=True, exist_ok=True)

REGISTRY = {
    "cl100k_base": ("tiktoken", "cl100k_base", "GPT-3.5/4"),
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
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))
U2B = {v: k for k, v in bytes_to_unicode().items()}

CYR = re.compile(r"[Ѐ-ӿ]")
LAT = re.compile(r"[A-Za-z]")
# Letters that exist in Ukrainian but NOT in Russian -- a cheap marker of
# Ukrainian-specific (vs Russian-inherited) vocabulary entries.
UA_ONLY = set("іїєґІЇЄҐ")
# Letters in Russian but not Ukrainian.
RU_ONLY = set("ыъёэЫЪЁЭ")

def load(key):
    kind, name, _ = REGISTRY[key]
    if kind == "tiktoken":
        return tiktoken.get_encoding(name)
    return AutoTokenizer.from_pretrained(name, token=os.environ["HF_TOKEN"])

def encode(tok, s):
    if hasattr(tok, "encode_ordinary"):
        return tok.encode_ordinary(s)
    return tok.encode(s, add_special_tokens=False)

def surfaces(key, tok):
    """(surface string, byte length) for every vocab entry."""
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

# ── BrUK frequency distribution ──
bruk = ROOT / "01_tokenizer_benchmark/data/bruk/data"
texts = []
for folder in ["good", "so-so", "bad"]:
    d = bruk / folder
    if d.exists():
        texts += [f.read_text(encoding="utf-8", errors="ignore") for f in sorted(d.glob("*.txt"))]
corpus = "\n".join(texts)
print(f"BrUK: {len(texts)} texts, {len(corpus):,} chars", flush=True)

word_re = re.compile(r"[^\W\d_]+", re.UNICODE)
freq = collections.Counter(w.lower() for w in word_re.findall(corpus))
total_word_tokens = sum(freq.values())
vocab_types = len(freq)
print(f"BrUK word tokens={total_word_tokens:,}  types={vocab_types:,}", flush=True)
types_sorted = freq.most_common()

rows = []
for key, (kind, name, label) in REGISTRY.items():
    tok = load(key)
    # ---- vocabulary composition ----
    n_cyr = n_ua = n_ru = 0
    cyr_chars = []
    for s, blen in surfaces(key, tok):
        if not CYR.search(s): continue
        n_cyr += 1
        cyr_chars.append(len(re.sub(r"[^Ѐ-ӿ]", "", s)))
        if any(c in UA_ONLY for c in s): n_ua += 1
        if any(c in RU_ONLY for c in s): n_ru += 1

    # ---- frequency-weighted single-token coverage ----
    # Encode each word type once (with a leading space, the realistic in-context form),
    # then weight by corpus frequency.
    one_tok_types = one_tok_tokens = 0
    tot_tok_weighted = 0
    for w, c in types_sorted:
        n = len(encode(tok, " " + w))
        tot_tok_weighted += n * c
        if n == 1:
            one_tok_types += 1; one_tok_tokens += c
    # ---- top-N frequent word coverage ----
    def topn_cov(n):
        sub = types_sorted[:n]
        return sum(1 for w, _ in sub if len(encode(tok, " " + w)) == 1) / len(sub) * 100

    chars_cyr = sum(1 for ch in corpus if CYR.match(ch))
    n_tokens_full = len(encode(tok, corpus))

    row = {
        "tokenizer": key, "label": label,
        "vocab_size": tok.n_vocab if hasattr(tok, "n_vocab") else len(tok.get_vocab()),
        "cyr_tokens": n_cyr,
        "cyr_share_pct": None,
        "ua_specific_tokens": n_ua,
        "ru_specific_tokens": n_ru,
        "ua_share_of_cyr_pct": round(100 * n_ua / n_cyr, 2) if n_cyr else 0,
        "mean_chars_per_cyr_entry": round(sum(cyr_chars) / len(cyr_chars), 2) if cyr_chars else 0,
        "single_token_types_pct": round(100 * one_tok_types / vocab_types, 2),
        "single_token_freqweighted_pct": round(100 * one_tok_tokens / total_word_tokens, 2),
        "top100_single_pct": round(topn_cov(100), 1),
        "top1000_single_pct": round(topn_cov(1000), 1),
        "top10000_single_pct": round(topn_cov(10000), 1),
        "corpus_chars_per_token": round(len(corpus) / n_tokens_full, 3),
        "cyr_chars_per_token": round(chars_cyr / n_tokens_full, 3),
        "tokens_per_word_weighted": round(tot_tok_weighted / total_word_tokens, 3),
    }
    row["cyr_share_pct"] = round(100 * n_cyr / row["vocab_size"], 2)
    rows.append(row)
    print(f'{label:18} cyr={n_cyr:>6,} ua-spec={n_ua:>6,} ({row["ua_share_of_cyr_pct"]:>5.1f}%) '
          f'1tok(freq-wt)={row["single_token_freqweighted_pct"]:>5.1f}% top1k={row["top1000_single_pct"]:>5.1f}% '
          f'cpt={row["corpus_chars_per_token"]:.2f}', flush=True)

import pandas as pd
df = pd.DataFrame(rows).sort_values("tokens_per_word_weighted")
df.to_json(OUT / "llama4_mechanism.json", orient="records", indent=1)
df.to_csv(OUT / "llama4_mechanism.csv", index=False)
print("\n" + df.to_string(index=False))
