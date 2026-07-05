"""
Train balanced BPE tokenizers and evaluate on held-out test data.
Produces all artifacts for Tables 5-6 and Figures 4-6, 8.

Outputs:
  balanced_tokenizer/vocab_sizes/balanced_{32,50,100,200}k.json
  balanced_tokenizer/sweep/sweep_{0..100}pct.json
  evaluation/held_out_uk.txt, held_out_en.txt
  evaluation/table5_results.json
  evaluation/table6_sweep_results.json
  evaluation/word_level_fertility.csv
  evaluation/bootstrap_results.json

Run: python3 dataset_release/scripts/train_and_evaluate.py
"""

import random, json, os, sys
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
import tiktoken

random.seed(42)
np.random.seed(42)

ROOT = Path(__file__).parent.parent
OUT_TOK = ROOT / "balanced_tokenizer"
OUT_EVAL = ROOT / "evaluation"
OUT_TOK.mkdir(parents=True, exist_ok=True)
(OUT_TOK / "vocab_sizes").mkdir(exist_ok=True)
(OUT_TOK / "sweep").mkdir(exist_ok=True)
OUT_EVAL.mkdir(parents=True, exist_ok=True)

# ── Load corpora ──
bruk_dir = Path("01_tokenizer_benchmark/data/bruk/data")
uk_files = sorted(
    list((bruk_dir / "good").glob("*.txt"))
    + list((bruk_dir / "so-so").glob("*.txt"))
)
random.shuffle(uk_files)
split = int(len(uk_files) * 0.8)
uk_train = "\n".join(
    f.read_text(encoding="utf-8", errors="ignore") for f in uk_files[:split]
)
uk_test = "\n".join(
    f.read_text(encoding="utf-8", errors="ignore") for f in uk_files[split:]
)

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

# ── Save held-out evaluation words ──
(OUT_EVAL / "held_out_uk.txt").write_text("\n".join(uk_test_words), encoding="utf-8")
(OUT_EVAL / "held_out_en.txt").write_text("\n".join(en_test_words), encoding="utf-8")
print(f"Saved {len(uk_test_words)} UK + {len(en_test_words)} EN held-out words")
print(f"Train: {total_words:,} words/lang | Test: 5,000 words/lang\n")


def train_tokenizer(vocab_size, uk_pct):
    uk_n = int(total_words * uk_pct / 100)
    en_n = total_words - uk_n
    train_files = []
    if en_n > 0:
        Path("/tmp/en_exp.txt").write_text(
            " ".join(en_train_words[:en_n]), encoding="utf-8"
        )
        train_files.append("/tmp/en_exp.txt")
    if uk_n > 0:
        Path("/tmp/uk_exp.txt").write_text(
            " ".join(uk_train_words[:uk_n]), encoding="utf-8"
        )
        train_files.append("/tmp/uk_exp.txt")

    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train(
        train_files,
        trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["<|endoftext|>"],
            initial_alphabet=ALPHABET,
            show_progress=False,
        ),
    )
    return t


def evaluate(tok, uk_words, en_words):
    uk_ferts = [len(tok.encode(w).ids) for w in uk_words]
    en_ferts = [len(tok.encode(w).ids) for w in en_words]
    uk_tpw = sum(uk_ferts) / len(uk_ferts)
    en_tpw = sum(en_ferts) / len(en_ferts)
    return uk_tpw, en_tpw, uk_ferts, en_ferts


# ── Table 5: Balanced at multiple vocab sizes ──
print("=" * 60)
print("TABLE 5: Balanced (50/50) at multiple vocab sizes")
print("=" * 60)

table5 = []
word_level_data = []

for vocab in [32000, 50000, 100000, 200000]:
    label = f"{vocab // 1000}k"
    t = train_tokenizer(vocab, 50)
    t.save(str(OUT_TOK / "vocab_sizes" / f"balanced_{label}.json"))

    uk_tpw, en_tpw, uk_ferts, en_ferts = evaluate(t, uk_test_words, en_test_words)
    ratio = uk_tpw / en_tpw
    table5.append({
        "vocab_size": vocab,
        "uk_tpw": round(uk_tpw, 3),
        "en_tpw": round(en_tpw, 3),
        "ratio": round(ratio, 2),
        "actual_vocab": len(t.get_vocab()),
    })
    print(f"  {vocab:>8,}: UK={uk_tpw:.3f} EN={en_tpw:.3f} ratio={ratio:.2f}x  saved={label}")

    # Save word-level fertility for this config
    for i, (w, f) in enumerate(zip(uk_test_words, uk_ferts)):
        word_level_data.append({
            "word": w, "config": f"balanced_{label}", "tokens": f,
        })

# Production baselines
print("\n  Production baselines:")
os.environ.setdefault(
    "HF_TOKEN",
    open("/etc/secrets/hf").read().strip() if Path("/etc/secrets/hf").exists() else "",
)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from transformers import AutoTokenizer

prod_tokenizers = {
    "o200k": tiktoken.get_encoding("o200k_base"),
    "Llama 4": AutoTokenizer.from_pretrained(
        "meta-llama/Llama-4-Scout-17B-16E-Instruct"
    ),
    "Grok": AutoTokenizer.from_pretrained("Xenova/grok-1-tokenizer"),
}

for name, tok in prod_tokenizers.items():
    if hasattr(tok, "encode_ordinary"):
        uk_ferts = [len(tok.encode_ordinary(w)) for w in uk_test_words]
        en_ferts = [len(tok.encode_ordinary(w)) for w in en_test_words]
    else:
        uk_ferts = [len(tok.encode(w, add_special_tokens=False)) for w in uk_test_words]
        en_ferts = [len(tok.encode(w, add_special_tokens=False)) for w in en_test_words]
    uk_tpw = sum(uk_ferts) / len(uk_ferts)
    en_tpw = sum(en_ferts) / len(en_ferts)
    print(f"  {name:>8}: UK={uk_tpw:.3f} EN={en_tpw:.3f} ratio={uk_tpw/en_tpw:.2f}x")

    for i, (w, f) in enumerate(zip(uk_test_words, uk_ferts)):
        word_level_data.append({"word": w, "config": name, "tokens": f})

with open(OUT_EVAL / "table5_results.json", "w") as f:
    json.dump(table5, f, indent=2)

# ── Table 6: Balance sweep at 100K ──
print(f"\n{'=' * 60}")
print("TABLE 6: Balance sweep at 100K vocabulary")
print("=" * 60)

table6 = []
for uk_pct in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
    t = train_tokenizer(100000, uk_pct)
    t.save(str(OUT_TOK / "sweep" / f"sweep_{uk_pct}pct.json"))

    uk_tpw, en_tpw, uk_ferts, en_ferts = evaluate(t, uk_test_words, en_test_words)
    ratio = uk_tpw / en_tpw
    table6.append({
        "uk_pct": uk_pct,
        "uk_tpw": round(uk_tpw, 3),
        "en_tpw": round(en_tpw, 3),
        "ratio": round(ratio, 2),
        "actual_vocab": len(t.get_vocab()),
    })
    print(f"  {uk_pct:>3}%: UK={uk_tpw:.3f} EN={en_tpw:.3f} ratio={ratio:.2f}x  saved")

    for i, (w, f) in enumerate(zip(uk_test_words, uk_ferts)):
        word_level_data.append({
            "word": w, "config": f"sweep_{uk_pct}pct", "tokens": f,
        })

with open(OUT_EVAL / "table6_sweep_results.json", "w") as f:
    json.dump(table6, f, indent=2)

# ── Word-level fertility CSV ──
import csv

with open(OUT_EVAL / "word_level_fertility.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["word", "config", "tokens"])
    writer.writeheader()
    writer.writerows(word_level_data)
print(f"\nSaved {len(word_level_data):,} word-level fertility rows")

# ── Bootstrap confidence intervals ──
print("\nBootstrapping Table 5 key comparison (balanced 200K vs o200k)...")

tok_200k = Tokenizer.from_file(str(OUT_TOK / "vocab_sizes" / "balanced_200k.json"))
tok_o200k = tiktoken.get_encoding("o200k_base")

bal_uk = np.array([len(tok_200k.encode(w).ids) for w in uk_test_words])
bal_en = np.array([len(tok_200k.encode(w).ids) for w in en_test_words])
prod_uk = np.array([len(tok_o200k.encode_ordinary(w)) for w in uk_test_words])
prod_en = np.array([len(tok_o200k.encode_ordinary(w)) for w in en_test_words])

n_boot = 10000
bal_ratios = []
prod_ratios = []
for _ in range(n_boot):
    idx_uk = np.random.randint(0, 5000, 5000)
    idx_en = np.random.randint(0, 5000, 5000)
    bal_ratios.append(bal_uk[idx_uk].mean() / bal_en[idx_en].mean())
    prod_ratios.append(prod_uk[idx_uk].mean() / prod_en[idx_en].mean())

bal_ratios = sorted(bal_ratios)
prod_ratios = sorted(prod_ratios)

# Paired bootstrap test
diff_uk = prod_uk - bal_uk
count_no_improvement = sum(
    1
    for _ in range(n_boot)
    if diff_uk[np.random.randint(0, 5000, 5000)].mean() <= 0
)

bootstrap = {
    "balanced_200k": {
        "mean": round(float(np.mean(bal_uk) / np.mean(bal_en)), 4),
        "ci_lo": round(bal_ratios[int(0.025 * n_boot)], 4),
        "ci_hi": round(bal_ratios[int(0.975 * n_boot)], 4),
    },
    "o200k_production": {
        "mean": round(float(np.mean(prod_uk) / np.mean(prod_en)), 4),
        "ci_lo": round(prod_ratios[int(0.025 * n_boot)], 4),
        "ci_hi": round(prod_ratios[int(0.975 * n_boot)], 4),
    },
    "paired_bootstrap": {
        "n_boot": n_boot,
        "p_value_upper_bound": round(count_no_improvement / n_boot, 6),
        "mean_improvement_tokens_per_word": round(float(diff_uk.mean()), 4),
    },
}

with open(OUT_EVAL / "bootstrap_results.json", "w") as f:
    json.dump(bootstrap, f, indent=2)

print(f"  Balanced 200K: {bootstrap['balanced_200k']['mean']}x "
      f"[{bootstrap['balanced_200k']['ci_lo']}, {bootstrap['balanced_200k']['ci_hi']}]")
print(f"  o200k prod:    {bootstrap['o200k_production']['mean']}x "
      f"[{bootstrap['o200k_production']['ci_lo']}, {bootstrap['o200k_production']['ci_hi']}]")
print(f"  Paired p-value: {bootstrap['paired_bootstrap']['p_value_upper_bound']}")

print(f"\nAll artifacts saved to {OUT_TOK} and {OUT_EVAL}")
