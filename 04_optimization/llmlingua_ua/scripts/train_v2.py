"""
LLMLingua-UA v2: Improved Ukrainian compression model.

Key improvements over v1:
1. Labels from generic LLMLingua-2 (teacher distillation, not GPT API)
2. Focal loss for class imbalance
3. Multi-rate training (30%, 50%, 70% compression)
4. GPU training (RTX 5090)

Pipeline: generate labels → train → evaluate
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

WORK_DIR = Path("/workspace/llmlingua_ua")
DATA_DIR = WORK_DIR / "data"
MODEL_DIR = WORK_DIR / "model"

BASE_MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
SEED = 42

CONFIG = {
    "seed": SEED,
    "num_train_epochs": 5,
    "learning_rate": 2e-5,
    "per_device_train_batch_size": 32,
    "per_device_eval_batch_size": 64,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_length": 512,
    "val_split": 0.1,
    "compression_rates": [0.3, 0.5, 0.7],  # multi-rate
    "focal_alpha": 0.75,  # weight for DROP class
    "focal_gamma": 2.0,
}


# ============================================================
# Step 1: Generate labels using generic LLMLingua-2 as teacher
# ============================================================

def generate_labels():
    """Use generic LLMLingua-2 to compress texts at multiple rates, create labels."""
    from llmlingua import PromptCompressor

    print("=" * 60)
    print("Step 1: Generating labels (LLMLingua-2 teacher distillation)")
    print("=" * 60)

    compressor = PromptCompressor(
        model_name=BASE_MODEL,
        use_llmlingua2=True,
        device_map="cuda",
    )

    # Load texts
    texts = []
    with open(DATA_DIR / "bruk_chunks.jsonl") as f:
        for line in f:
            texts.append(json.loads(line)["text"])
    print(f"  Loaded {len(texts)} texts")

    all_rows = []
    rates = CONFIG["compression_rates"]

    for rate_idx, rate in enumerate(rates):
        print(f"\n  Rate {rate:.0%} ({rate_idx+1}/{len(rates)}):")
        for i in range(0, len(texts), 100):
            batch = texts[i:i+100]
            for j, text in enumerate(batch):
                try:
                    result = compressor.compress_prompt(
                        context=[text],
                        rate=rate,
                    )
                    compressed = result["compressed_prompt"]

                    # Align: sequential matching
                    orig_tokens = text.split()
                    comp_tokens = compressed.split()
                    orig_lower = [t.lower().strip(".,;:!?()\"'«»—–-…") for t in orig_tokens]
                    comp_lower = [t.lower().strip(".,;:!?()\"'«»—–-…") for t in comp_tokens]

                    labels = [0] * len(orig_tokens)
                    comp_idx = 0
                    for k, orig_tok in enumerate(orig_lower):
                        if comp_idx >= len(comp_lower):
                            break
                        if orig_tok == comp_lower[comp_idx]:
                            labels[k] = 1
                            comp_idx += 1
                        elif (len(orig_tok) >= 4 and len(comp_lower[comp_idx]) >= 4
                              and orig_tok[:4] == comp_lower[comp_idx][:4]):
                            labels[k] = 1
                            comp_idx += 1

                    keep_count = sum(labels)
                    compression = 1 - keep_count / len(orig_tokens)

                    if 0.05 < compression < 0.95:
                        all_rows.append({
                            "text": text,
                            "labels": labels,
                            "compression_rate": round(compression, 3),
                            "target_rate": rate,
                        })
                except Exception as e:
                    pass

            done = min(i + 100, len(texts))
            print(f"    [{done}/{len(texts)}] {len(all_rows)} labels total", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_parquet(DATA_DIR / "labels_v2.parquet", index=False)

    print(f"\n  Total labels: {len(df)}")
    print(f"  By target rate:")
    for rate in rates:
        subset = df[df["target_rate"] == rate]
        print(f"    {rate:.0%}: {len(subset)} texts, avg compression {subset['compression_rate'].mean():.1%}")
    print(f"  Overall avg compression: {df['compression_rate'].mean():.1%}")
    print(f"  Label distribution: keep={df['labels'].apply(sum).sum()}, drop={df['labels'].apply(lambda x: len(x)-sum(x)).sum()}")


# ============================================================
# Step 2: Train with focal loss on GPU
# ============================================================

class FocalLoss(nn.Module):
    """Focal loss for imbalanced token classification."""
    def __init__(self, alpha=0.75, gamma=2.0, num_classes=2):
        super().__init__()
        # alpha weights the DROP class (minority)
        self.alpha = torch.tensor([alpha, 1 - alpha])
        self.gamma = gamma

    def forward(self, logits, labels):
        # Flatten
        logits = logits.view(-1, 2)
        labels = labels.view(-1)

        # Mask out -100 (padding/special tokens)
        mask = labels != -100
        logits = logits[mask]
        labels = labels[mask]

        if len(labels) == 0:
            return torch.tensor(0.0, device=logits.device)

        ce_loss = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce_loss)
        alpha = self.alpha.to(logits.device)[labels]
        focal_loss = alpha * (1 - pt) ** self.gamma * ce_loss

        return focal_loss.mean()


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


class FocalTrainer(Trainer):
    """Custom trainer with focal loss."""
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


def train():
    print("\n" + "=" * 60)
    print("Step 2: Training with focal loss on GPU")
    print("=" * 60)

    set_seed(SEED)

    df = pd.read_parquet(DATA_DIR / "labels_v2.parquet")
    print(f"  Data: {len(df)} labeled texts")
    print(f"  Avg compression: {df['compression_rate'].mean():.1%}")

    # Check class balance
    total_keep = df["labels"].apply(sum).sum()
    total_drop = df["labels"].apply(lambda x: len(x) - sum(x)).sum()
    print(f"  Class balance: keep={total_keep:,} ({total_keep/(total_keep+total_drop)*100:.1f}%) drop={total_drop:,} ({total_drop/(total_keep+total_drop)*100:.1f}%)")

    # Split
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    val_size = max(100, int(len(df) * CONFIG["val_split"]))
    df_train = df.iloc[val_size:]
    df_val = df.iloc[:val_size]
    print(f"  Train: {len(df_train)} | Val: {len(df_val)}")

    # Load model
    print(f"\n  Loading {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL, num_labels=2, ignore_mismatched_sizes=True,
    )
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Datasets
    print("  Preparing datasets...")
    train_ds = CompressionDataset(df_train["text"].tolist(), df_train["labels"].tolist(), tokenizer)
    val_ds = CompressionDataset(df_val["text"].tolist(), df_val["labels"].tolist(), tokenizer)

    # Training
    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR / "checkpoints"),
        num_train_epochs=CONFIG["num_train_epochs"],
        per_device_train_batch_size=CONFIG["per_device_train_batch_size"],
        per_device_eval_batch_size=CONFIG["per_device_eval_batch_size"],
        learning_rate=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
        warmup_ratio=CONFIG["warmup_ratio"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="drop_f1",  # optimize for DROP class
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        fp16=True,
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

    print(f"\n  Training ({CONFIG['num_train_epochs']} epochs, GPU, focal loss)...")
    result = trainer.train()
    print(f"  Training loss: {result.training_loss:.4f}")

    # Final eval
    eval_results = trainer.evaluate()
    print(f"\n  === Final Evaluation ===")
    for k, v in eval_results.items():
        print(f"    {k}: {v:.4f}")

    # Save
    final_path = MODEL_DIR / "llmlingua-ua-v2"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))

    config_out = {"config": CONFIG, "train_size": len(df_train), "val_size": len(df_val),
                  "train_loss": result.training_loss, "eval_results": {k: float(v) for k, v in eval_results.items()}}
    (final_path / "training_config.json").write_text(json.dumps(config_out, indent=2))
    print(f"\n  Model saved: {final_path}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    generate_labels()
    train()

    elapsed = time.time() - t0
    print(f"\nTotal pipeline time: {elapsed/60:.1f} minutes")
