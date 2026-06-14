"""
Reproduce Table 5 (balanced vs production) and Table 6 (balance sweep).
All results on held-out test data, word-by-word encoding.

Run: HF_TOKEN=... python3 03_ecommerce_rag/experiments/balanced_tokenizer.py
"""

import random, json, os
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
import tiktoken

random.seed(42)

# ── Load data ──
bruk_dir = Path("01_tokenizer_benchmark/data/bruk/data")
uk_files = sorted(list((bruk_dir / "good").glob("*.txt")) + list((bruk_dir / "so-so").glob("*.txt")))
random.shuffle(uk_files)
split = int(len(uk_files) * 0.8)
uk_train = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in uk_files[:split])
uk_test = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in uk_files[split:])

import nltk
nltk.download("brown", quiet=True)
from nltk.corpus import brown
en_all = list(brown.sents())
random.shuffle(en_all)
en_split = int(len(en_all) * 0.8)
en_train = " ".join(" ".join(s) for s in en_all[:en_split])
en_test = " ".join(" ".join(s) for s in en_all[en_split:])

uk_train_words = uk_train.split()
en_train_words = en_train.split()
total_words = min(len(uk_train_words), len(en_train_words))

uk_test_words = uk_test.split()[:5000]
en_test_words = en_test.split()[:5000]

ALPHABET = pre_tokenizers.ByteLevel.alphabet()

print(f"Train: {total_words:,} words/lang | Test: 5,000 words/lang\n")


def train_and_eval(vocab_size, uk_pct):
    uk_n = int(total_words * uk_pct / 100)
    en_n = total_words - uk_n

    train_files = []
    if en_n > 0:
        Path("/tmp/en_exp.txt").write_text(" ".join(en_train_words[:en_n]), encoding="utf-8")
        train_files.append("/tmp/en_exp.txt")
    if uk_n > 0:
        Path("/tmp/uk_exp.txt").write_text(" ".join(uk_train_words[:uk_n]), encoding="utf-8")
        train_files.append("/tmp/uk_exp.txt")

    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train(train_files, trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=["<|endoftext|>"],
        initial_alphabet=ALPHABET, show_progress=False,
    ))

    uk_tpw = sum(len(t.encode(w).ids) for w in uk_test_words) / len(uk_test_words)
    en_tpw = sum(len(t.encode(w).ids) for w in en_test_words) / len(en_test_words)
    return round(uk_tpw, 3), round(en_tpw, 3), round(uk_tpw / en_tpw, 2)


# ── Table 5: Balanced at multiple vocab sizes ──
print("=" * 50)
print("TABLE 5: Balanced (50/50) at multiple vocab sizes")
print("=" * 50)
print(f"{'Vocab':>8} {'UK tok/w':>9} {'EN tok/w':>9} {'UK/EN':>7}")
print("-" * 36)

table5 = []
for vocab in [32000, 50000, 100000, 200000]:
    uk, en, ratio = train_and_eval(vocab, 50)
    table5.append({"vocab": vocab, "uk": uk, "en": en, "ratio": ratio})
    print(f"{vocab:>8,} {uk:>9.3f} {en:>9.3f} {ratio:>6.2f}x")

# Production baseline
os.environ.setdefault("HF_TOKEN", open("/etc/secrets/hf").read().strip() if Path("/etc/secrets/hf").exists() else "")
from transformers import AutoTokenizer

prod_tokenizers = {
    "o200k": tiktoken.get_encoding("o200k_base"),
    "Llama 4": AutoTokenizer.from_pretrained("meta-llama/Llama-4-Scout-17B-16E-Instruct"),
    "Grok": AutoTokenizer.from_pretrained("Xenova/grok-1-tokenizer"),
}

for name, tok in prod_tokenizers.items():
    if hasattr(tok, "encode_ordinary"):
        uk = sum(len(tok.encode_ordinary(w)) for w in uk_test_words) / len(uk_test_words)
        en = sum(len(tok.encode_ordinary(w)) for w in en_test_words) / len(en_test_words)
    else:
        uk = sum(len(tok.encode(w, add_special_tokens=False)) for w in uk_test_words) / len(uk_test_words)
        en = sum(len(tok.encode(w, add_special_tokens=False)) for w in en_test_words) / len(en_test_words)
    print(f"{name:>8} {uk:>9.3f} {en:>9.3f} {uk/en:>6.2f}x (production)")

# ── Table 6: Balance sweep at 100K ──
print(f"\n{'=' * 50}")
print("TABLE 6: Balance sweep at 100K vocabulary")
print(f"{'=' * 50}")
print(f"{'UK %':>5} {'UK tok/w':>9} {'EN tok/w':>9} {'UK/EN':>7}")
print("-" * 33)

table6 = []
for uk_pct in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
    uk, en, ratio = train_and_eval(100000, uk_pct)
    table6.append({"uk_pct": uk_pct, "uk": uk, "en": en, "ratio": ratio})
    empty = sum(1 for w in uk_test_words if len(Tokenizer(models.BPE()).encode(w).ids) == 0) if uk_pct == 0 else 0
    print(f"{uk_pct:>4}% {uk:>9.3f} {en:>9.3f} {ratio:>6.2f}x")

# Save
out_dir = Path("03_ecommerce_rag/results")
with open(out_dir / "table5_balanced.json", "w") as f:
    json.dump(table5, f, indent=2)
with open(out_dir / "table6_sweep.json", "w") as f:
    json.dump(table6, f, indent=2)

print(f"\nSaved: table5_balanced.json, table6_sweep.json")
