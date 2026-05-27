"""
Step 2: Fine-tune XLM-RoBERTa for Ukrainian token compression.

Starts from Microsoft's LLMLingua-2 checkpoint.
Trains on BrUK compression labels from Step 1.
Uses Apple Metal (MPS) if available, CPU fallback.
Fully reproducible (fixed seeds, logged config).
"""

import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    set_seed,
)

DATA_DIR = Path("03_optimization/llmlingua_ua/data")
MODEL_DIR = Path("03_optimization/llmlingua_ua/model")

BASE_MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"

# Hyperparameters — matching LLMLingua-2 paper defaults
CONFIG = {
    "base_model": BASE_MODEL,
    "seed": 42,
    "num_train_epochs": 3,
    "learning_rate": 2e-5,
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size": 16,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_length": 512,
    "val_split": 0.1,
    "min_val_size": 50,
}


class CompressionDataset(Dataset):
    """Token classification dataset for compression labels."""

    def __init__(self, texts: list[str], labels: list[list[int]], tokenizer, max_length: int = 512):
        self.items = []

        for text, word_labels in zip(texts, labels):
            encoding = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_offsets_mapping=True,
                return_tensors="pt",
            )

            token_labels = self._align_labels(text, word_labels, encoding)

            self.items.append({
                "input_ids": encoding["input_ids"].squeeze(),
                "attention_mask": encoding["attention_mask"].squeeze(),
                "labels": token_labels,
            })

    def _align_labels(self, text: str, word_labels: list[int], encoding) -> torch.Tensor:
        """Map word-level labels to subword token-level labels."""
        offsets = encoding["offset_mapping"].squeeze().tolist()
        words = text.split()
        token_labels = [-100] * len(offsets)  # -100 = ignore in loss

        # Build word boundaries from text
        word_starts = []
        pos = 0
        for w in words:
            idx = text.find(w, pos)
            if idx >= 0:
                word_starts.append((idx, idx + len(w)))
                pos = idx + len(w)
            else:
                word_starts.append((pos, pos))

        # Map each token to its word
        for tok_idx, (start, end) in enumerate(offsets):
            if start == 0 and end == 0:
                continue  # Special token

            # Find which word this token belongs to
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


def get_device():
    """Detect best available device."""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    mask = labels != -100

    acc = (preds[mask] == labels[mask]).mean()

    # Precision/recall for keep class (label=1)
    keep_pred = preds[mask] == 1
    keep_true = labels[mask] == 1
    tp = (keep_pred & keep_true).sum()
    precision = tp / keep_pred.sum() if keep_pred.sum() > 0 else 0
    recall = tp / keep_true.sum() if keep_true.sum() > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "accuracy": float(acc),
        "keep_precision": float(precision),
        "keep_recall": float(recall),
        "keep_f1": float(f1),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Reproducibility
    set_seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    device = get_device()
    print(f"Device: {device}", flush=True)
    if device == "mps":
        print(f"  Apple Silicon Metal — {platform.processor()}", flush=True)

    # Load data
    print("\nLoading training data...", flush=True)
    df = pd.read_parquet(DATA_DIR / "labels.parquet")
    print(f"  {len(df)} labeled texts", flush=True)
    print(f"  Avg compression: {df['compression_rate'].mean():.1%}", flush=True)
    print(f"  Avg alignment: {df['alignment_quality'].mean():.1%}", flush=True)

    # Split train/val (deterministic with seed)
    df = df.sample(frac=1, random_state=CONFIG["seed"]).reset_index(drop=True)
    val_size = max(CONFIG["min_val_size"], int(len(df) * CONFIG["val_split"]))
    df_train = df.iloc[val_size:]
    df_val = df.iloc[:val_size]
    print(f"  Train: {len(df_train)} | Val: {len(df_val)}", flush=True)

    # Load model
    print(f"\nLoading {BASE_MODEL}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL,
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {params:,} ({trainable:,} trainable)", flush=True)

    # Datasets
    print("\nPreparing datasets...", flush=True)
    train_dataset = CompressionDataset(
        df_train["original_text"].tolist(),
        df_train["labels"].tolist(),
        tokenizer,
        max_length=CONFIG["max_length"],
    )
    val_dataset = CompressionDataset(
        df_val["original_text"].tolist(),
        df_val["labels"].tolist(),
        tokenizer,
        max_length=CONFIG["max_length"],
    )
    print(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)}", flush=True)

    # Training args
    use_mps = device == "mps"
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
        metric_for_best_model="keep_f1",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        use_cpu=(device == "cpu"),
        use_mps_device=use_mps,
        fp16=False,
        seed=CONFIG["seed"],
        data_seed=CONFIG["seed"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # Train
    print(f"\nTraining ({CONFIG['num_train_epochs']} epochs, {device})...", flush=True)
    train_result = trainer.train()
    print(f"  Training loss: {train_result.training_loss:.4f}", flush=True)

    # Evaluate
    eval_results = trainer.evaluate()
    print(f"\n=== Evaluation ===", flush=True)
    for k, v in eval_results.items():
        print(f"  {k}: {v:.4f}", flush=True)

    # Save
    final_path = MODEL_DIR / "llmlingua-ua"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))

    # Save config + results
    results = {
        "config": CONFIG,
        "device": device,
        "train_size": len(df_train),
        "val_size": len(df_val),
        "train_loss": train_result.training_loss,
        "eval_results": {k: float(v) for k, v in eval_results.items()},
    }
    (final_path / "training_config.json").write_text(json.dumps(results, indent=2))

    print(f"\nModel saved: {final_path}", flush=True)
    print(f"Config saved: {final_path / 'training_config.json'}", flush=True)


if __name__ == "__main__":
    main()
