"""
LLMLingua-UA v6: Beat generic LLMLingua-2 on Ukrainian.

Three data sources:
  1. MeetingBank GPT-4 labels (39K chunks, English — from v5 cache)
  2. BrUK GPT-4o labels (~5K texts, Ukrainian general)
  3. RAG KB GPT-4o labels (~159 samples, Ukrainian business — domain-matched)

Key improvements over v5:
  - GPT-4o labels instead of Claude Opus (matching MeetingBank label quality)
  - Domain-specific RAG KB samples (oversampled to match test domain)
  - Model path contains 'xlm-roberta-large' for PromptCompressor compatibility

Run on GPU:
  pip install spacy datasets && python -m spacy download en_core_web_sm && python -m spacy download uk_core_news_sm
  python train_v6.py --work_dir /workspace/llmlingua_ua_v6 \\
    --ua_bruk_path /workspace/data/labels_gpt4o_bruk.parquet \\
    --ua_rag_path /workspace/data/labels_gpt4o_rag.parquet \\
    --en_ratio 0.60 --uk_general_ratio 0.25 --uk_domain_ratio 0.15
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

BASE_MODEL = "FacebookAI/xlm-roberta-large"
TOKENIZER_MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
SEED = 42
DEFAULT_WORK_DIR = Path("/workspace/llmlingua_ua_v6")

CONFIG = {
    "seed": SEED,
    "base_model": BASE_MODEL,
    "num_train_epochs": 10,
    "learning_rate": 1e-5,
    "per_device_train_batch_size": 10,  # match Microsoft exactly
    "per_device_eval_batch_size": 32,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_length": 512,
    "val_split": 0.1,
    "vr_filter_pct": 0.05,  # remove top 5% by variation rate
    "ag_filter_pct": 0.10,  # remove top 10% by alignment gap
    "window_size": 20,      # sliding window radius for alignment
}


# ============================================================
# Algorithm 1: Proper alignment with lemmatization
# ============================================================

def load_lemmatizer(lang: str):
    """Load Spacy model for lemmatization."""
    model_name = "uk_core_news_sm" if lang == "uk" else "en_core_web_sm"
    try:
        return spacy.load(model_name, disable=["parser", "ner"])
    except OSError:
        print(f"  Downloading {model_name}...")
        spacy.cli.download(model_name)
        return spacy.load(model_name, disable=["parser", "ner"])


def lemmatize_words(nlp, words: list[str]) -> list[str]:
    """Lemmatize a list of words using Spacy."""
    text = " ".join(words)
    doc = nlp(text)
    lemmas = []
    for token in doc:
        lemmas.append(token.lemma_.lower())
    # Spacy might tokenize differently, so fall back to original if counts mismatch
    if len(lemmas) != len(words):
        return [w.lower() for w in words]
    return lemmas


def fuzzy_match(w1: str, w2: str, lem1: str, lem2: str) -> bool:
    """Match words using exact match or lemma match."""
    # Exact (case-insensitive, stripped punctuation)
    s1 = w1.lower().strip(".,;:!?()\"'«»—–-…[]{}#")
    s2 = w2.lower().strip(".,;:!?()\"'«»—–-…[]{}#")
    if s1 == s2:
        return True
    # Lemma match
    l1 = lem1.strip(".,;:!?()\"'«»—–-…[]{}#")
    l2 = lem2.strip(".,;:!?()\"'«»—–-…[]{}#")
    if l1 and l2 and l1 == l2:
        return True
    return False


def align_labels_proper(
    original: str,
    compressed: str,
    nlp,
    window_size: int = 20,
) -> dict | None:
    """LLMLingua-2 Algorithm 1: sliding window + lemmatization alignment.

    Returns dict with labels, variation_rate, alignment_gap, or None if degenerate.
    """
    orig_words = original.split()
    comp_words = compressed.split()
    if not orig_words or not comp_words:
        return None

    # Lemmatize both
    orig_lemmas = lemmatize_words(nlp, orig_words)
    comp_lemmas = lemmatize_words(nlp, comp_words)

    n_orig = len(orig_words)
    n_comp = len(comp_words)
    labels = [0] * n_orig  # 0 = drop, 1 = keep
    matched_comp = [False] * n_comp
    prev = 0  # previous match position in original

    # For each compressed word, find it in original using sliding window
    for ci, comp_word in enumerate(comp_words):
        found = False
        # Bidirectional search: expand outward from prev
        for radius in range(window_size):
            # Search right
            right = prev + radius
            if right < n_orig and labels[right] == 0:
                if fuzzy_match(orig_words[right], comp_word,
                               orig_lemmas[right], comp_lemmas[ci]):
                    labels[right] = 1
                    matched_comp[ci] = True
                    prev = right + 1
                    found = True
                    break
            # Search left
            left = prev - radius - 1
            if left >= 0 and labels[left] == 0:
                if fuzzy_match(orig_words[left], comp_word,
                               orig_lemmas[left], comp_lemmas[ci]):
                    labels[left] = 1
                    matched_comp[ci] = True
                    prev = left + 1
                    found = True
                    break
        # If not found in window, do full scan
        if not found:
            for oi in range(n_orig):
                if labels[oi] == 0:
                    if fuzzy_match(orig_words[oi], comp_word,
                                   orig_lemmas[oi], comp_lemmas[ci]):
                        labels[oi] = 1
                        matched_comp[ci] = True
                        prev = oi + 1
                        break

    # Compute quality metrics
    keep_count = sum(labels)
    compression_rate = 1 - keep_count / n_orig

    # Variation Rate: fraction of compressed words NOT found in original
    comp_lower_stripped = set(w.lower().strip(".,;:!?()\"'«»—–-…[]{}#") for w in comp_words)
    orig_lower_stripped = set(w.lower().strip(".,;:!?()\"'«»—–-…[]{}#") for w in orig_words)
    novel_words = sum(1 for w in comp_lower_stripped if w and w not in orig_lower_stripped)
    variation_rate = novel_words / max(len(comp_words), 1)

    # Matching Rate and Hitting Rate for Alignment Gap
    matching_rate = keep_count / max(n_orig, 1)
    hitting_rate = sum(matched_comp) / max(n_comp, 1)
    alignment_gap = hitting_rate - matching_rate

    # Reject degenerate samples
    if compression_rate < 0.05 or compression_rate > 0.95:
        return None

    return {
        "labels": labels,
        "compression_rate": round(compression_rate, 4),
        "variation_rate": round(variation_rate, 4),
        "alignment_gap": round(alignment_gap, 4),
        "matching_rate": round(matching_rate, 4),
        "hitting_rate": round(hitting_rate, 4),
    }


# ============================================================
# Prepare datasets with proper alignment
# ============================================================

def prepare_meetingbank(work_dir: Path, nlp_en) -> pd.DataFrame:
    """Download MeetingBank and generate labels with proper alignment."""
    cache_path = work_dir / "data" / "meetingbank_v5.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"  MeetingBank labels loaded from cache: {len(df)} samples")
        return df

    print("  Downloading MeetingBank-LLMCompressed...")
    ds = load_dataset("microsoft/MeetingBank-LLMCompressed", split="train")
    print(f"  Downloaded: {len(ds)} samples")

    rows = []
    failed = 0
    total_chunks = 0
    for item in ds:
        originals = item.get("prompt_list") or []
        compressed = item.get("compressed_prompt_list") or []
        if not originals or not compressed:
            orig = item.get("prompt", "")
            comp = item.get("compressed_prompt", "")
            if orig and comp:
                originals = [orig]
                compressed = [comp]
            else:
                continue

        for orig_chunk, comp_chunk in zip(originals, compressed):
            total_chunks += 1
            if not orig_chunk or not comp_chunk:
                continue
            if not isinstance(orig_chunk, str) or not isinstance(comp_chunk, str):
                continue
            result = align_labels_proper(orig_chunk, comp_chunk, nlp_en,
                                         window_size=CONFIG["window_size"])
            if result is None:
                failed += 1
                continue
            rows.append({
                "text": orig_chunk,
                "source": "meetingbank",
                **result,
            })
        if len(rows) % 1000 == 0 and len(rows) > 0:
            print(f"    [{len(rows)} labels from {total_chunks} chunks]", flush=True)

    df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    print(f"  MeetingBank: {len(df)} labeled chunks ({failed} failed, {total_chunks} total)")
    print(f"  Avg compression: {df['compression_rate'].mean():.1%}")
    print(f"  Avg variation rate: {df['variation_rate'].mean():.4f}")
    print(f"  Avg alignment gap: {df['alignment_gap'].mean():.4f}")
    return df


def prepare_ukrainian_gpt4o(work_dir: Path, labels_path: str, nlp_uk,
                            source_name: str, cache_name: str) -> pd.DataFrame:
    """Align GPT-4o Ukrainian labels with proper algorithm."""
    cache_path = work_dir / "data" / cache_name
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"  {source_name} labels loaded from cache: {len(df)} samples")
        return df

    if not labels_path or not Path(labels_path).exists():
        print(f"  WARNING: {source_name} labels not found at {labels_path}")
        return pd.DataFrame()

    raw = pd.read_parquet(labels_path)
    text_col = "original_text" if "original_text" in raw.columns else "text"
    comp_col = "compressed_text"

    if comp_col not in raw.columns:
        print(f"  WARNING: No compressed_text column in {source_name}")
        return pd.DataFrame()

    print(f"  Aligning {len(raw)} {source_name} texts with Spacy Ukrainian lemmatization...")
    rows = []
    failed = 0
    for i, (_, row) in enumerate(raw.iterrows()):
        orig = row[text_col]
        comp = row[comp_col]
        if not isinstance(orig, str) or not isinstance(comp, str):
            failed += 1
            continue
        result = align_labels_proper(orig, comp, nlp_uk,
                                     window_size=CONFIG["window_size"])
        if result is None:
            failed += 1
            continue
        rows.append({
            "text": orig,
            "source": source_name,
            **result,
        })
        if (i + 1) % 500 == 0:
            print(f"    [{i+1}/{len(raw)}] {len(rows)} labels", flush=True)

    df = pd.DataFrame(rows)
    if not df.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
        print(f"  {source_name}: {len(df)} labels ({failed} failed)")
        print(f"  Avg compression: {df['compression_rate'].mean():.1%}")
        print(f"  Avg variation rate: {df['variation_rate'].mean():.4f}")
    return df


def apply_quality_filtering(df: pd.DataFrame, vr_pct: float, ag_pct: float) -> pd.DataFrame:
    """Remove top vr_pct% by variation rate and top ag_pct% by alignment gap."""
    n_before = len(df)

    vr_threshold = df["variation_rate"].quantile(1 - vr_pct)
    ag_threshold = df["alignment_gap"].quantile(1 - ag_pct)

    df = df[df["variation_rate"] <= vr_threshold]
    df = df[df["alignment_gap"] <= ag_threshold]
    df = df.reset_index(drop=True)

    n_after = len(df)
    print(f"  Quality filtering: {n_before} → {n_after} "
          f"(removed {n_before - n_after}: VR>{vr_threshold:.4f}, AG>{ag_threshold:.4f})")
    return df


# ============================================================
# Dataset + Training (same as v4)
# ============================================================

class CompressionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.items = []
        for text, word_labels in zip(texts, labels):
            if not isinstance(text, str) or not text.strip():
                continue
            encoding = tokenizer(
                text, truncation=True, max_length=max_length,
                padding="max_length", return_offsets_mapping=True,
                return_tensors="pt",
            )
            token_labels = self._align(text, word_labels, encoding)
            self.items.append({
                "input_ids": encoding["input_ids"].squeeze(),
                "attention_mask": encoding["attention_mask"].squeeze(),
                "labels": token_labels,
            })

    def _align(self, text, word_labels, encoding):
        offsets = encoding["offset_mapping"].squeeze().tolist()
        words = text.split()
        token_labels = [-100] * len(offsets)
        word_starts = []
        pos = 0
        for w in words:
            idx = text.find(w, pos)
            if idx >= 0:
                word_starts.append((idx, idx + len(w)))
                pos = idx + len(w)
            else:
                word_starts.append((pos, pos))
        for tok_idx, (start, end) in enumerate(offsets):
            if start == 0 and end == 0:
                continue
            for word_idx, (ws, we) in enumerate(word_starts):
                if start >= ws and start < we:
                    if word_idx < len(word_labels):
                        token_labels[tok_idx] = word_labels[word_idx]
                    break
        return torch.tensor(token_labels, dtype=torch.long)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    mask = labels != -100
    acc = (preds[mask] == labels[mask]).mean()

    keep_pred = preds[mask] == 1
    keep_true = labels[mask] == 1
    drop_pred = preds[mask] == 0
    drop_true = labels[mask] == 0

    tp_k = (keep_pred & keep_true).sum()
    tp_d = (drop_pred & drop_true).sum()

    prec_k = tp_k / keep_pred.sum() if keep_pred.sum() > 0 else 0
    rec_k = tp_k / keep_true.sum() if keep_true.sum() > 0 else 0
    f1_k = 2 * prec_k * rec_k / (prec_k + rec_k) if (prec_k + rec_k) > 0 else 0

    prec_d = tp_d / drop_pred.sum() if drop_pred.sum() > 0 else 0
    rec_d = tp_d / drop_true.sum() if drop_true.sum() > 0 else 0
    f1_d = 2 * prec_d * rec_d / (prec_d + rec_d) if (prec_d + rec_d) > 0 else 0

    return {
        "accuracy": float(acc),
        "keep_f1": float(f1_k), "keep_precision": float(prec_k), "keep_recall": float(rec_k),
        "drop_f1": float(f1_d), "drop_precision": float(prec_d), "drop_recall": float(rec_d),
    }


# ============================================================
# Main
# ============================================================

def sample_to_target(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Sample df to exactly n rows, oversampling if needed."""
    if len(df) == 0:
        return df
    if len(df) >= n:
        return df.sample(n=n, random_state=SEED)
    return df.sample(n=n, replace=True, random_state=SEED)


def train(args):
    work_dir = Path(args.work_dir)
    model_dir = work_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    config = {
        **CONFIG,
        "en_ratio": args.en_ratio,
        "uk_general_ratio": args.uk_general_ratio,
        "uk_domain_ratio": args.uk_domain_ratio,
        "work_dir": str(work_dir),
    }

    print("=" * 60)
    print(f"LLMLingua-UA v6: Beat generic (EN={args.en_ratio} UK_gen={args.uk_general_ratio} UK_dom={args.uk_domain_ratio})")
    print("=" * 60)

    # Load Spacy models
    print("\n  Loading Spacy models for lemmatization...")
    nlp_en = load_lemmatizer("en")
    nlp_uk = load_lemmatizer("uk")
    print(f"  English: {nlp_en.meta['name']} | Ukrainian: {nlp_uk.meta['name']}")

    # Source 1: MeetingBank (English, GPT-4 labels)
    df_en = prepare_meetingbank(work_dir, nlp_en)

    # Source 2: BrUK (Ukrainian general, GPT-4o labels)
    df_uk_gen = prepare_ukrainian_gpt4o(
        work_dir, args.ua_bruk_path, nlp_uk,
        source_name="uk_general", cache_name="uk_general_v6.parquet",
    )

    # Source 3: RAG KB (Ukrainian business, GPT-4o labels)
    df_uk_dom = prepare_ukrainian_gpt4o(
        work_dir, args.ua_rag_path, nlp_uk,
        source_name="uk_domain", cache_name="uk_domain_v6.parquet",
    )

    # Combine all and apply quality filtering
    dfs = [df for df in [df_en, df_uk_gen, df_uk_dom] if not df.empty]
    df_all = pd.concat(dfs, ignore_index=True)

    print(f"\n  Applying quality filtering...")
    df_filtered = apply_quality_filtering(
        df_all, CONFIG["vr_filter_pct"], CONFIG["ag_filter_pct"]
    )

    # Mix to target ratios
    df_en_f = df_filtered[df_filtered["source"] == "meetingbank"]
    df_gen_f = df_filtered[df_filtered["source"] == "uk_general"]
    df_dom_f = df_filtered[df_filtered["source"] == "uk_domain"]

    # Calculate target sizes based on the largest source (English)
    total_base = len(df_en_f)
    en_target = int(total_base)  # use all English data
    total = int(en_target / args.en_ratio)  # scale total from English
    gen_target = int(total * args.uk_general_ratio)
    dom_target = int(total * args.uk_domain_ratio)

    parts = [sample_to_target(df_en_f, en_target)]
    if not df_gen_f.empty:
        parts.append(sample_to_target(df_gen_f, gen_target))
    if not df_dom_f.empty:
        parts.append(sample_to_target(df_dom_f, dom_target))

    df_mixed = pd.concat(parts, ignore_index=True)

    df_mixed = df_mixed.sample(frac=1, random_state=SEED).reset_index(drop=True)

    # Clean
    df_mixed = df_mixed[df_mixed["text"].apply(lambda x: isinstance(x, str) and len(x.strip()) > 0)]
    df_mixed = df_mixed.reset_index(drop=True)

    src_counts = df_mixed["source"].value_counts()
    print(f"\n  Final dataset:")
    for src, count in src_counts.items():
        print(f"    {src}: {count} ({count/len(df_mixed)*100:.1f}%)")
    print(f"  Total: {len(df_mixed)}")
    print(f"  Avg compression: {df_mixed['compression_rate'].mean():.1%}")
    print(f"  Avg variation rate: {df_mixed['variation_rate'].mean():.4f}")

    # Split
    val_size = max(100, int(len(df_mixed) * CONFIG["val_split"]))
    df_train = df_mixed.iloc[val_size:]
    df_val = df_mixed.iloc[:val_size]
    print(f"  Train: {len(df_train)} | Val: {len(df_val)}")

    config["train_size"] = len(df_train)
    config["val_size"] = len(df_val)
    config["total_en"] = int(src_counts.get("meetingbank", 0))
    config["total_uk"] = int(src_counts.get("ukrainian", 0))

    # Load model from base
    print(f"\n  Loading {BASE_MODEL} (from scratch)...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL, num_labels=2, ignore_mismatched_sizes=True,
    )
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Datasets
    print("  Preparing datasets...")
    train_ds = CompressionDataset(
        df_train["text"].tolist(), df_train["labels"].tolist(),
        tokenizer, max_length=CONFIG["max_length"],
    )
    val_ds = CompressionDataset(
        df_val["text"].tolist(), df_val["labels"].tolist(),
        tokenizer, max_length=CONFIG["max_length"],
    )

    # Training — match Microsoft: cross-entropy, batch=10, 10 epochs
    training_args = TrainingArguments(
        output_dir=str(model_dir / "checkpoints"),
        num_train_epochs=CONFIG["num_train_epochs"],
        per_device_train_batch_size=CONFIG["per_device_train_batch_size"],
        per_device_eval_batch_size=CONFIG["per_device_eval_batch_size"],
        learning_rate=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
        warmup_ratio=CONFIG["warmup_ratio"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="drop_f1",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        fp16=torch.cuda.is_available(),
        seed=SEED,
        data_seed=SEED,
    )

    # Standard cross-entropy (matching Microsoft — no focal loss)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    print(f"\n  Training ({CONFIG['num_train_epochs']} epochs, cross-entropy, batch={CONFIG['per_device_train_batch_size']})...")
    t0 = time.time()
    result = trainer.train()
    train_time = time.time() - t0
    print(f"  Training loss: {result.training_loss:.4f}")
    print(f"  Training time: {train_time/60:.1f} minutes")

    # Evaluate
    eval_results = trainer.evaluate()
    print(f"\n  === Final Evaluation ===")
    for k, v in eval_results.items():
        print(f"    {k}: {v:.4f}")

    # Save — path MUST contain 'xlm-roberta-large' for PromptCompressor compatibility
    final_path = model_dir / "llmlingua-ua-v6-xlm-roberta-large"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))

    config["train_loss"] = result.training_loss
    config["train_time_min"] = round(train_time / 60, 1)
    config["eval_results"] = {k: round(float(v), 4) for k, v in eval_results.items()}
    (final_path / "training_config.json").write_text(json.dumps(config, indent=2))

    print(f"\n  Model saved: {final_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLMLingua-UA v6: beat generic")
    parser.add_argument("--work_dir", type=str, default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--ua_bruk_path", type=str, default=None,
                        help="GPT-4o BrUK labels parquet")
    parser.add_argument("--ua_rag_path", type=str, default=None,
                        help="GPT-4o RAG KB labels parquet")
    parser.add_argument("--en_ratio", type=float, default=0.60,
                        help="MeetingBank English ratio (default 0.60)")
    parser.add_argument("--uk_general_ratio", type=float, default=0.25,
                        help="BrUK Ukrainian general ratio (default 0.25)")
    parser.add_argument("--uk_domain_ratio", type=float, default=0.15,
                        help="RAG KB Ukrainian domain ratio (default 0.15)")
    args = parser.parse_args()
    train(args)
