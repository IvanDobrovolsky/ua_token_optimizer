"""
Step 2: Fine-tune XLM-RoBERTa for Ukrainian token compression.

Starts from Microsoft's LLMLingua-2 checkpoint.
Trains on BrUK compression labels from Step 1.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)

DATA_DIR = Path("03_optimization/llmlingua_ua/data")
MODEL_DIR = Path("03_optimization/llmlingua_ua/model")

BASE_MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"


class CompressionDataset(Dataset):
    """Token classification dataset for compression labels."""

    def __init__(self, texts: list[str], labels: list[list[int]], tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.encodings = []
        self.aligned_labels = []

        for text, word_labels in zip(texts, labels):
            encoding = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_offsets_mapping=True,
                return_tensors="pt",
            )

            # Align word-level labels to subword tokens
            words = text.split()
            token_labels = self._align_labels(words, word_labels, encoding)

            self.encodings.append({
                "input_ids": encoding["input_ids"].squeeze(),
                "attention_mask": encoding["attention_mask"].squeeze(),
            })
            self.aligned_labels.append(token_labels)

    def _align_labels(self, words, word_labels, encoding) -> torch.Tensor:
        """Map word-level labels to subword token-level labels."""
        offsets = encoding["offset_mapping"].squeeze().tolist()
        token_labels = [-100] * len(offsets)  # -100 = ignore in loss

        input_text = self.tokenizer.decode(encoding["input_ids"].squeeze(), skip_special_tokens=True)

        # Simple alignment: for each word, find its tokens by offset
        word_pos = 0
        word_idx = 0
        for i, (start, end) in enumerate(offsets):
            if start == 0 and end == 0:
                continue  # Special token
            # Find which word this token belongs to
            while word_idx < len(words) and word_pos + len(words[word_idx]) <= start:
                word_pos += len(words[word_idx]) + 1  # +1 for space
                word_idx += 1
            if word_idx < len(word_labels):
                token_labels[i] = word_labels[word_idx]

        return torch.tensor(token_labels, dtype=torch.long)

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        item = {k: v for k, v in self.encodings[idx].items()}
        item["labels"] = self.aligned_labels[idx]
        return item


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading training data...")
    df = pd.read_parquet(DATA_DIR / "labels.parquet")
    print(f"  {len(df)} training examples")
    print(f"  Avg compression: {df['compression_rate'].mean():.1%}")

    # Split train/val
    val_size = max(50, int(len(df) * 0.1))
    df_train = df.iloc[:-val_size]
    df_val = df.iloc[-val_size:]
    print(f"  Train: {len(df_train)} | Val: {len(df_val)}")

    # Load tokenizer and model
    print(f"\nLoading {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL,
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create datasets
    print("\nPreparing datasets...")
    train_dataset = CompressionDataset(
        df_train["original_text"].tolist(),
        df_train["labels"].tolist(),
        tokenizer,
    )
    val_dataset = CompressionDataset(
        df_val["original_text"].tolist(),
        df_val["labels"].tolist(),
        tokenizer,
    )
    print(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    # Training
    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR / "checkpoints"),
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=50,
        report_to="none",
        use_cpu=True,  # No CUDA on this Mac
        fp16=False,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        mask = labels != -100
        acc = (preds[mask] == labels[mask]).mean()
        return {"accuracy": acc}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    print("\nTraining...")
    trainer.train()

    # Save final model
    final_path = MODEL_DIR / "llmlingua-ua"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))
    print(f"\nModel saved: {final_path}")

    # Evaluate
    results = trainer.evaluate()
    print(f"Val loss: {results['eval_loss']:.4f}")
    print(f"Val accuracy: {results['eval_accuracy']:.4f}")


if __name__ == "__main__":
    main()
