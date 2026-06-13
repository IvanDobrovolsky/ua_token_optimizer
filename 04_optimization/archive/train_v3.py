"""
LLMLingua-UA v3: Mixed MeetingBank + Ukrainian training.

Key insight: v1/v2 failed because Ukrainian-only training (5K samples)
caused catastrophic forgetting of compression patterns learned from
150K MeetingBank samples. v3 mixes both datasets to retain generic
compression ability while adding Ukrainian awareness.

Pipeline:
  1. Download MeetingBank-LLMCompressed from HuggingFace (5,169 samples)
  2. Align original→compressed to get word-level keep/drop labels
  3. Load existing Ukrainian labels (from v2 pipeline)
  4. Mix datasets (configurable ratio)
  5. Train XLM-RoBERTa token classifier

Run on GPU:
  python train_v3.py                          # default 70/30 EN/UK mix
  python train_v3.py --uk_ratio 0.5           # 50/50 mix
  python train_v3.py --uk_ratio 0.0           # MeetingBank-only baseline
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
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

BASE_MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
SEED = 42

# Directories — set for GPU workspace, override with --work_dir
DEFAULT_WORK_DIR = Path("/workspace/llmlingua_ua_v3")

CONFIG = {
    "seed": SEED,
    "base_model": BASE_MODEL,
    "num_train_epochs": 5,
    "learning_rate": 1e-5,  # original LLMLingua-2 used 1e-5
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 32,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_length": 512,
    "val_split": 0.1,
    "focal_alpha": 0.75,
    "focal_gamma": 2.0,
}


# ============================================================
# Label alignment (shared between MeetingBank and Ukrainian)
# ============================================================

def align_labels(original: str, compressed: str) -> list[int] | None:
    """Align original→compressed to get per-word keep/drop labels.

    Returns list of 0/1 per word in original, or None if alignment fails.
    """
    orig_words = original.split()
    comp_words = compressed.split()
    if not orig_words or not comp_words:
        return None

    orig_lower = [w.lower().strip(".,;:!?()\"'«»—–-…") for w in orig_words]
    comp_lower = [w.lower().strip(".,;:!?()\"'«»—–-…") for w in comp_words]

    labels = [0] * len(orig_words)
    comp_idx = 0
    for i, orig_tok in enumerate(orig_lower):
        if comp_idx >= len(comp_lower):
            break
        if orig_tok == comp_lower[comp_idx]:
            labels[i] = 1
            comp_idx += 1
        elif (len(orig_tok) >= 4 and len(comp_lower[comp_idx]) >= 4
              and orig_tok[:4] == comp_lower[comp_idx][:4]):
            labels[i] = 1
            comp_idx += 1

    keep_rate = sum(labels) / len(labels)
    # Sanity: reject if alignment is degenerate
    if keep_rate < 0.05 or keep_rate > 0.95:
        return None
    # Reject if we didn't match most compressed words
    if comp_idx < len(comp_lower) * 0.5:
        return None
    return labels


# ============================================================
# Step 1: Prepare MeetingBank labels
# ============================================================

def prepare_meetingbank(work_dir: Path) -> pd.DataFrame:
    """Download MeetingBank-LLMCompressed and generate word-level labels."""
    cache_path = work_dir / "data" / "meetingbank_labels.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"  MeetingBank labels loaded from cache: {len(df)} samples")
        return df

    print("  Downloading MeetingBank-LLMCompressed from HuggingFace...")
    ds = load_dataset("microsoft/MeetingBank-LLMCompressed", split="train")
    print(f"  Downloaded: {len(ds)} samples")

    rows = []
    failed = 0
    for item in ds:
        # Each item has prompt_list (chunks) and compressed_prompt_list
        originals = item.get("prompt_list") or []
        compressed = item.get("compressed_prompt_list") or []

        if not originals or not compressed:
            # Fall back to full prompt/compressed_prompt
            orig = item.get("prompt", "")
            comp = item.get("compressed_prompt", "")
            if orig and comp:
                originals = [orig]
                compressed = [comp]
            else:
                failed += 1
                continue

        for orig_chunk, comp_chunk in zip(originals, compressed):
            if not orig_chunk or not comp_chunk:
                continue
            labels = align_labels(orig_chunk, comp_chunk)
            if labels is None:
                failed += 1
                continue
            rows.append({
                "text": orig_chunk,
                "labels": labels,
                "compression_rate": round(1 - sum(labels) / len(labels), 3),
                "source": "meetingbank",
            })

    df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    print(f"  MeetingBank: {len(df)} labeled chunks ({failed} failed alignment)")
    print(f"  Avg compression: {df['compression_rate'].mean():.1%}")
    return df


# ============================================================
# Step 2: Load Ukrainian labels
# ============================================================

def load_ukrainian_labels(work_dir: Path, ua_labels_path: str | None) -> pd.DataFrame:
    """Load Ukrainian labels from v2 pipeline or generate new ones."""
    # Try explicit path first
    if ua_labels_path and Path(ua_labels_path).exists():
        df = pd.read_parquet(ua_labels_path)
        if "original_text" in df.columns:
            df = df.rename(columns={"original_text": "text"})
        df["source"] = "ukrainian"
        print(f"  Ukrainian labels loaded: {len(df)} samples")
        print(f"  Avg compression: {df['compression_rate'].mean():.1%}")
        return df

    # Try common locations
    for candidate in [
        work_dir / "data" / "labels_v2.parquet",
        work_dir / "data" / "labels.parquet",
        Path("04_optimization/llmlingua_ua/data/labels.parquet"),
    ]:
        if candidate.exists():
            df = pd.read_parquet(candidate)
            # Normalize column names
            if "original_text" in df.columns:
                df = df.rename(columns={"original_text": "text"})
            df["source"] = "ukrainian"
            print(f"  Ukrainian labels loaded from {candidate}: {len(df)} samples")
            return df

    print("  WARNING: No Ukrainian labels found. Training on MeetingBank only.")
    return pd.DataFrame()


# ============================================================
# Step 3: Generate fresh Ukrainian labels using generic model
# ============================================================

def generate_ukrainian_labels(work_dir: Path, texts_path: str | None) -> pd.DataFrame:
    """Generate Ukrainian labels using generic LLMLingua-2 as teacher."""
    from llmlingua import PromptCompressor

    print("  Generating Ukrainian labels using generic LLMLingua-2 as teacher...")
    compressor = PromptCompressor(
        model_name=BASE_MODEL,
        use_llmlingua2=True,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
    )

    # Load Ukrainian texts
    if texts_path and Path(texts_path).exists():
        with open(texts_path) as f:
            texts = [json.loads(line)["text"] for line in f]
    else:
        # Try default location
        default = work_dir / "data" / "bruk_chunks.jsonl"
        if not default.exists():
            print("  ERROR: No Ukrainian texts found. Provide --ua_texts_path")
            return pd.DataFrame()
        with open(default) as f:
            texts = [json.loads(line)["text"] for line in f]

    print(f"  Loaded {len(texts)} Ukrainian texts")

    rows = []
    rates = [0.3, 0.5, 0.7]
    for rate in rates:
        print(f"\n  Compression rate {rate:.0%}:")
        for i, text in enumerate(texts):
            try:
                result = compressor.compress_prompt(context=[text], rate=rate)
                labels = align_labels(text, result["compressed_prompt"])
                if labels:
                    rows.append({
                        "text": text,
                        "labels": labels,
                        "compression_rate": round(1 - sum(labels) / len(labels), 3),
                        "source": "ukrainian",
                    })
            except Exception:
                pass
            if (i + 1) % 100 == 0:
                print(f"    [{i+1}/{len(texts)}] {len(rows)} labels", flush=True)

    df = pd.DataFrame(rows)
    out_path = work_dir / "data" / "labels_ua_v3.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"  Generated {len(df)} Ukrainian labels")
    return df


# ============================================================
# Dataset + Training
# ============================================================

class CompressionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.items = []
        for text, word_labels in zip(texts, labels):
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


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = torch.tensor([alpha, 1 - alpha])
        self.gamma = gamma

    def forward(self, logits, labels):
        logits = logits.view(-1, 2)
        labels = labels.view(-1)
        mask = labels != -100
        logits = logits[mask]
        labels = labels[mask]
        if len(labels) == 0:
            return torch.tensor(0.0, device=logits.device)
        ce_loss = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce_loss)
        alpha = self.alpha.to(logits.device)[labels]
        return (alpha * (1 - pt) ** self.gamma * ce_loss).mean()


class FocalTrainer(Trainer):
    def __init__(self, focal_alpha, focal_gamma, **kwargs):
        super().__init__(**kwargs)
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = self.focal_loss(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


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


def train(args):
    work_dir = Path(args.work_dir)
    model_dir = work_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)

    config = {**CONFIG, "uk_ratio": args.uk_ratio, "work_dir": str(work_dir)}

    # ---- Load data ----
    print("=" * 60)
    print(f"LLMLingua-UA v3: Mixed training (UK ratio={args.uk_ratio})")
    print("=" * 60)

    df_en = prepare_meetingbank(work_dir)

    if args.uk_ratio > 0:
        df_uk = load_ukrainian_labels(work_dir, args.ua_labels_path)
        if df_uk.empty and args.generate_ua_labels:
            df_uk = generate_ukrainian_labels(work_dir, args.ua_texts_path)
        if df_uk.empty:
            print("  No Ukrainian data — training on MeetingBank only")
            args.uk_ratio = 0
    else:
        df_uk = pd.DataFrame()

    # ---- Mix datasets ----
    if args.uk_ratio > 0 and not df_uk.empty:
        # Sample to achieve target ratio
        total_target = len(df_en) + len(df_uk)
        uk_target = int(total_target * args.uk_ratio)
        en_target = total_target - uk_target

        # Oversample smaller dataset if needed
        if len(df_uk) < uk_target:
            df_uk_sampled = df_uk.sample(n=uk_target, replace=True, random_state=SEED)
        else:
            df_uk_sampled = df_uk.sample(n=uk_target, random_state=SEED)

        if len(df_en) < en_target:
            df_en_sampled = df_en.sample(n=en_target, replace=True, random_state=SEED)
        else:
            df_en_sampled = df_en.sample(n=en_target, random_state=SEED)

        df_mixed = pd.concat([df_en_sampled, df_uk_sampled], ignore_index=True)
    else:
        df_mixed = df_en

    df_mixed = df_mixed.sample(frac=1, random_state=SEED).reset_index(drop=True)

    # Source distribution
    if "source" in df_mixed.columns:
        src_counts = df_mixed["source"].value_counts()
        print(f"\n  Dataset mix:")
        for src, count in src_counts.items():
            print(f"    {src}: {count} ({count/len(df_mixed)*100:.1f}%)")

    # Class balance
    total_keep = df_mixed["labels"].apply(sum).sum()
    total_drop = df_mixed["labels"].apply(lambda x: len(x) - sum(x)).sum()
    print(f"  Tokens: keep={total_keep:,} ({total_keep/(total_keep+total_drop)*100:.1f}%) "
          f"drop={total_drop:,} ({total_drop/(total_keep+total_drop)*100:.1f}%)")

    # ---- Clean: ensure all texts are strings ----
    df_mixed = df_mixed[df_mixed["text"].apply(lambda x: isinstance(x, str) and len(x.strip()) > 0)]
    df_mixed = df_mixed.reset_index(drop=True)
    print(f"  After cleaning: {len(df_mixed)} samples")

    # ---- Split ----
    val_size = max(100, int(len(df_mixed) * CONFIG["val_split"]))
    df_train = df_mixed.iloc[val_size:]
    df_val = df_mixed.iloc[:val_size]
    print(f"  Train: {len(df_train)} | Val: {len(df_val)}")

    config["train_size"] = len(df_train)
    config["val_size"] = len(df_val)
    config["total_en"] = int(src_counts.get("meetingbank", 0)) if "source" in df_mixed.columns else len(df_mixed)
    config["total_uk"] = int(src_counts.get("ukrainian", 0)) if "source" in df_mixed.columns else 0

    # ---- Load model ----
    print(f"\n  Loading {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL, num_labels=2, ignore_mismatched_sizes=True,
    )
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ---- Datasets ----
    print("  Preparing datasets...")
    train_ds = CompressionDataset(
        df_train["text"].tolist(), df_train["labels"].tolist(),
        tokenizer, max_length=CONFIG["max_length"],
    )
    val_ds = CompressionDataset(
        df_val["text"].tolist(), df_val["labels"].tolist(),
        tokenizer, max_length=CONFIG["max_length"],
    )

    # ---- Training ----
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

    trainer = FocalTrainer(
        focal_alpha=CONFIG["focal_alpha"],
        focal_gamma=CONFIG["focal_gamma"],
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    print(f"\n  Training ({CONFIG['num_train_epochs']} epochs, focal loss)...")
    t0 = time.time()
    result = trainer.train()
    train_time = time.time() - t0
    print(f"  Training loss: {result.training_loss:.4f}")
    print(f"  Training time: {train_time/60:.1f} minutes")

    # ---- Evaluate ----
    eval_results = trainer.evaluate()
    print(f"\n  === Final Evaluation ===")
    for k, v in eval_results.items():
        print(f"    {k}: {v:.4f}")

    # ---- Save ----
    final_path = model_dir / "llmlingua-ua-v3"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))

    config["train_loss"] = result.training_loss
    config["train_time_min"] = round(train_time / 60, 1)
    config["eval_results"] = {k: round(float(v), 4) for k, v in eval_results.items()}
    (final_path / "training_config.json").write_text(json.dumps(config, indent=2))

    print(f"\n  Model saved: {final_path}")
    print(f"  Config saved: {final_path / 'training_config.json'}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLMLingua-UA v3: mixed training")
    parser.add_argument("--work_dir", type=str, default=str(DEFAULT_WORK_DIR),
                        help="Working directory for data and model output")
    parser.add_argument("--uk_ratio", type=float, default=0.3,
                        help="Fraction of Ukrainian data in mix (0.0=EN only, 1.0=UK only)")
    parser.add_argument("--ua_labels_path", type=str, default=None,
                        help="Path to Ukrainian labels parquet (from v2 pipeline)")
    parser.add_argument("--ua_texts_path", type=str, default=None,
                        help="Path to Ukrainian texts JSONL (for generating new labels)")
    parser.add_argument("--generate_ua_labels", action="store_true",
                        help="Generate Ukrainian labels using generic LLMLingua-2 if not found")
    args = parser.parse_args()

    train(args)
