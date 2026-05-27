"""
Step 1: Generate compression training data from BrUK corpus.

For each text:
  1. Send to Claude Opus: "compress this Ukrainian text, keep only essential words"
  2. Align original ↔ compressed to produce token-level keep/drop labels
  3. Save as parquet: (text, tokens, labels)

Checkpointed — can resume from where it stopped.
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

BRUK_DIR = Path("01_tokenizer_benchmark/data/bruk/data")
OUTPUT_DIR = Path("03_optimization/llmlingua_ua/data")
CHECKPOINT = OUTPUT_DIR / "labels_checkpoint.parquet"
FINAL = OUTPUT_DIR / "labels.parquet"

COMPRESS_PROMPT = """Compress the following Ukrainian text by removing filler words, redundant phrases, and unnecessary context. Keep ONLY the essential information-carrying words. Do NOT add any new words — only keep original words from the text. Do NOT paraphrase or rephrase.

Rules:
- Keep all numbers, dates, names, technical terms
- Keep key nouns, verbs, adjectives that carry meaning
- Remove articles, filler phrases, redundant descriptions
- Remove repeated information
- Keep the compressed text in Ukrainian
- Return ONLY the compressed text, nothing else

Text to compress:
{text}"""


def load_bruk_texts(max_chars: int = 2000) -> list[dict]:
    """Load BrUK texts, split long ones into chunks."""
    texts = []
    for folder in ["good", "so-so"]:
        folder_path = BRUK_DIR / folder
        if not folder_path.exists():
            continue
        for f in sorted(folder_path.glob("*.txt")):
            content = f.read_text(encoding="utf-8", errors="ignore").strip()
            # Split into chunks of max_chars
            for i in range(0, len(content), max_chars):
                chunk = content[i : i + max_chars].strip()
                if len(chunk) >= 100:  # Skip tiny chunks
                    texts.append({
                        "source_file": f.name,
                        "chunk_id": i // max_chars,
                        "text": chunk,
                    })
    return texts


def align_labels(original: str, compressed: str) -> list[int]:
    """Align original tokens with compressed text to produce keep/drop labels.

    Returns list of 0/1 labels, one per whitespace-split token in original.
    1 = keep, 0 = drop.
    """
    orig_tokens = original.split()
    comp_lower = compressed.lower()

    labels = []
    for token in orig_tokens:
        # Check if this token (or its lowercase form) appears in compressed text
        if token.lower() in comp_lower:
            labels.append(1)
        else:
            labels.append(0)

    return labels


def compress_with_gpt(text: str, client: OpenAI) -> str | None:
    """Send text to GPT-4o-mini for compression."""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": COMPRESS_PROMPT.format(text=text)}],
            max_tokens=len(text),
            timeout=30,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"    GPT error: {str(e)[:60]}", flush=True)
        return None


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAI(api_key=open("/etc/secrets/openai").read().strip())

    # Load texts
    print("Loading BrUK corpus...")
    texts = load_bruk_texts(max_chars=1500)
    print(f"  {len(texts)} text chunks")

    # Load checkpoint if exists
    done_ids = set()
    existing_rows = []
    if CHECKPOINT.exists():
        df_existing = pd.read_parquet(CHECKPOINT)
        existing_rows = df_existing.to_dict("records")
        done_ids = {(r["source_file"], r["chunk_id"]) for r in existing_rows}
        print(f"  Resuming from checkpoint: {len(done_ids)} already done")

    # Process
    rows = list(existing_rows)
    total = len(texts)
    errors = 0

    print(f"  Starting processing...", flush=True)
    for i, t in enumerate(texts):
        key = (t["source_file"], t["chunk_id"])
        if key in done_ids:
            continue

        compressed = compress_with_gpt(t["text"], client)
        if compressed is None:
            errors += 1
            if errors > 10:
                print("  Too many errors, saving checkpoint and stopping")
                break
            continue

        labels = align_labels(t["text"], compressed)
        orig_tokens = t["text"].split()
        keep_count = sum(labels)
        compression_rate = 1 - keep_count / len(orig_tokens) if orig_tokens else 0

        rows.append({
            "source_file": t["source_file"],
            "chunk_id": t["chunk_id"],
            "original_text": t["text"],
            "compressed_text": compressed,
            "token_count": len(orig_tokens),
            "keep_count": keep_count,
            "compression_rate": round(compression_rate, 3),
            "labels": labels,
        })

        # Log every 10, checkpoint every 50
        if len(rows) % 10 == 0:
            avg_rate = sum(r["compression_rate"] for r in rows) / len(rows)
            print(f"  [{len(rows)}/{total}] avg compression: {avg_rate:.1%}", flush=True)
        if len(rows) % 50 == 0:
            pd.DataFrame(rows).to_parquet(CHECKPOINT, index=False)
            print(f"    checkpoint saved", flush=True)

        # Rate limit
        time.sleep(0.3)

    # Final save
    df = pd.DataFrame(rows)
    df.to_parquet(FINAL, index=False)
    if CHECKPOINT.exists():
        CHECKPOINT.unlink()

    avg_rate = df["compression_rate"].mean()
    print(f"\nDone: {len(df)} labeled texts")
    print(f"Average compression rate: {avg_rate:.1%}")
    print(f"Errors: {errors}")
    print(f"Saved: {FINAL}")


if __name__ == "__main__":
    main()
