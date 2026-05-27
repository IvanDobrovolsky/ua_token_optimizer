"""
Step 1: Generate compression training data from BrUK corpus.

Uses GPT-4o-mini with index-based labeling — no alignment needed.
GPT returns INDICES of words to keep, not compressed text.
Parallel requests with checkpointing.
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

BRUK_DIR = Path("01_tokenizer_benchmark/data/bruk/data")
OUTPUT_DIR = Path("03_optimization/llmlingua_ua/data")
CHECKPOINT = OUTPUT_DIR / "labels_checkpoint.parquet"
FINAL = OUTPUT_DIR / "labels.parquet"

MAX_CONCURRENT = 20

INDEX_PROMPT = """Given this Ukrainian text with numbered words:

{numbered_text}

Return a JSON array of word INDICES (numbers only) that should be KEPT for a compressed version.

Rules:
- Keep numbers, dates, proper names, technical terms
- Keep key nouns, verbs that carry essential meaning
- Remove filler words, redundant adjectives, repeated information
- Remove unnecessary prepositions, conjunctions, particles
- Target keeping about 40-60% of words

Return ONLY a JSON array like [0, 3, 5, 8, ...]"""


def load_bruk_texts(max_chars: int = 1500) -> list[dict]:
    texts = []
    for folder in ["good", "so-so"]:
        folder_path = BRUK_DIR / folder
        if not folder_path.exists():
            continue
        for f in sorted(folder_path.glob("*.txt")):
            content = f.read_text(encoding="utf-8", errors="ignore").strip()
            for i in range(0, len(content), max_chars):
                chunk = content[i : i + max_chars].strip()
                if len(chunk) >= 100:
                    texts.append({
                        "source_file": f.name,
                        "chunk_id": i // max_chars,
                        "text": chunk,
                    })
    return texts


async def label_one(text: str, client: AsyncOpenAI, semaphore: asyncio.Semaphore) -> tuple[list[int], list[int]] | None:
    """Get keep/drop labels via index-based prompting."""
    words = text.split()
    numbered = " ".join(f"[{i}]{w}" for i, w in enumerate(words))

    async with semaphore:
        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": INDEX_PROMPT.format(numbered_text=numbered)}],
                max_tokens=len(words) * 4,  # enough for index list
                timeout=30,
            )
            content = response.choices[0].message.content.strip()

            # Parse JSON array of indices
            # Handle cases where GPT wraps in ```json ... ```
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]

            indices = set(json.loads(content))

            # Validate: indices must be within range
            valid_indices = {i for i in indices if 0 <= i < len(words)}
            labels = [1 if i in valid_indices else 0 for i in range(len(words))]

            return labels

        except (json.JSONDecodeError, ValueError) as e:
            print(f"    Parse error: {str(e)[:40]}", flush=True)
            return None
        except Exception as e:
            print(f"    GPT error: {str(e)[:60]}", flush=True)
            return None


async def process_batch(texts: list[dict], client: AsyncOpenAI, semaphore: asyncio.Semaphore) -> list[dict]:
    tasks = [label_one(t["text"], client, semaphore) for t in texts]
    results = await asyncio.gather(*tasks)

    rows = []
    errors = 0
    for t, labels in zip(texts, results):
        if labels is None:
            errors += 1
            continue

        orig_tokens = t["text"].split()
        keep_count = sum(labels)
        compression_rate = 1 - keep_count / len(orig_tokens) if orig_tokens else 0

        # Validate: reject if compression is unreasonable
        if compression_rate < 0.1 or compression_rate > 0.9:
            errors += 1
            continue

        kept_words = [w for w, l in zip(orig_tokens, labels) if l == 1]

        rows.append({
            "source_file": t["source_file"],
            "chunk_id": t["chunk_id"],
            "original_text": t["text"],
            "compressed_text": " ".join(kept_words),
            "token_count": len(orig_tokens),
            "keep_count": keep_count,
            "compression_rate": round(compression_rate, 3),
            "labels": labels,
        })

    return rows, errors


async def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = AsyncOpenAI(api_key=open("/etc/secrets/openai").read().strip())
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    print("Loading BrUK corpus...", flush=True)
    texts = load_bruk_texts(max_chars=1500)
    print(f"  {len(texts)} text chunks", flush=True)

    # Load checkpoint
    done_ids = set()
    existing_rows = []
    if CHECKPOINT.exists():
        df_existing = pd.read_parquet(CHECKPOINT)
        # Only keep if it has the right columns (index-based, not old alignment)
        if "alignment_quality" not in df_existing.columns and len(df_existing) > 0:
            existing_rows = df_existing.to_dict("records")
            done_ids = {(r["source_file"], r["chunk_id"]) for r in existing_rows}
            print(f"  Resuming from checkpoint: {len(done_ids)} already done", flush=True)
        else:
            print("  Old checkpoint format detected, starting fresh", flush=True)
            CHECKPOINT.unlink()

    remaining = [t for t in texts if (t["source_file"], t["chunk_id"]) not in done_ids]
    print(f"  Remaining: {len(remaining)} chunks", flush=True)
    print(f"  Method: index-based labeling (no alignment needed)", flush=True)
    print(f"  Parallel: {MAX_CONCURRENT} concurrent requests", flush=True)

    all_rows = list(existing_rows)
    total = len(texts)
    total_errors = 0

    batch_size = 100
    for batch_start in range(0, len(remaining), batch_size):
        batch = remaining[batch_start : batch_start + batch_size]
        t0 = time.time()
        new_rows, errors = await process_batch(batch, client, semaphore)
        elapsed = time.time() - t0

        all_rows.extend(new_rows)
        total_errors += errors

        avg_rate = sum(r["compression_rate"] for r in all_rows) / len(all_rows) if all_rows else 0
        rps = len(batch) / elapsed if elapsed > 0 else 0
        remaining_count = len(remaining) - batch_start - len(batch)
        eta = remaining_count / rps / 60 if rps > 0 else 0

        print(
            f"  [{len(all_rows)}/{total}] +{len(new_rows)} ok, {errors} errors | "
            f"{avg_rate:.1%} compression | {rps:.1f} req/s | ETA {eta:.0f}min",
            flush=True,
        )

        pd.DataFrame(all_rows).to_parquet(CHECKPOINT, index=False)

    # Final save
    df = pd.DataFrame(all_rows)
    df.to_parquet(FINAL, index=False)
    if CHECKPOINT.exists():
        CHECKPOINT.unlink()

    print(f"\nDone: {len(df)} labeled texts (of {total} attempted)", flush=True)
    print(f"Errors/rejected: {total_errors}", flush=True)
    print(f"Average compression rate: {df['compression_rate'].mean():.1%}", flush=True)
    print(f"Saved: {FINAL}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
