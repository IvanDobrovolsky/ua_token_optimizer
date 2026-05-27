"""
Step 1: Generate compression training data from BrUK corpus.

Follows LLMLingua-2 paper methodology (ACL 2024):
- Prompt: "compress so YOU can reconstruct the original"
- No fixed compression rate — GPT decides per text
- ONLY remove words, no reorder/change/add
- Alignment: sliding window with fuzzy (stem) matching
- Filtering: reject high variation rate + poor alignment
- Post-filter: force-keep numbers, dates, proper names

Parallel async with checkpointing.
"""

import asyncio
import json
import os
import re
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

# Following LLMLingua-2 paper Figure 2 / Appendix A Figure 9
COMPRESS_PROMPT = """Compress the given Ukrainian text to short expressions, and such that you (GPT-4) can reconstruct it as close as possible to the original. Unlike the usual text compression, I need you to comply with the 5 conditions below:
1. You can ONLY remove unimportant words.
2. Do not reorder the original words.
3. Do not change the original words.
4. Do not use abbreviations or emojis.
5. Do not add new words or symbols.

Text:
{text}

Compressed text:"""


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


def normalize_token(tok: str) -> str:
    """Strip punctuation and lowercase for matching."""
    return tok.lower().strip(".,;:!?()\"'«»—–-…:;")


def align_sliding_window(original: str, compressed: str) -> tuple[list[int], float, float]:
    """Align using sliding window with stem matching (LLMLingua-2 approach).

    Returns (labels, variation_rate, alignment_quality).
    """
    orig_tokens = original.split()
    comp_tokens = compressed.split()

    orig_norm = [normalize_token(t) for t in orig_tokens]
    comp_norm = [normalize_token(t) for t in comp_tokens]

    labels = [0] * len(orig_tokens)
    matched_comp = 0
    comp_idx = 0

    for i, orig_tok in enumerate(orig_norm):
        if comp_idx >= len(comp_norm):
            break

        comp_tok = comp_norm[comp_idx]

        # Exact match
        if orig_tok == comp_tok:
            labels[i] = 1
            comp_idx += 1
            matched_comp += 1
            continue

        # Stem match: share first 4+ chars (handles morphological variants)
        if (len(orig_tok) >= 4 and len(comp_tok) >= 4
                and orig_tok[:4] == comp_tok[:4]):
            labels[i] = 1
            comp_idx += 1
            matched_comp += 1
            continue

        # Look ahead in compressed (window of 3) for reordering tolerance
        for lookahead in range(1, min(4, len(comp_norm) - comp_idx)):
            if orig_tok == comp_norm[comp_idx + lookahead]:
                # Skip unmatched compressed tokens
                comp_idx += lookahead
                labels[i] = 1
                comp_idx += 1
                matched_comp += 1
                break

    # Variation rate: fraction of compressed tokens NOT matched in original
    orig_set = set(orig_norm)
    new_words = sum(1 for t in comp_norm if t not in orig_set and len(t) > 2)
    variation_rate = new_words / len(comp_norm) if comp_norm else 0

    # Alignment quality: fraction of compressed tokens successfully matched
    alignment_quality = matched_comp / len(comp_norm) if comp_norm else 0

    return labels, variation_rate, alignment_quality


def post_filter_labels(text: str, labels: list[int]) -> list[int]:
    """Force-keep critical tokens regardless of GPT's decision."""
    tokens = text.split()
    result = list(labels)

    for i, tok in enumerate(tokens):
        clean = normalize_token(tok)

        # Force keep: numbers and dates
        if re.search(r'\d', clean):
            result[i] = 1

        # Force keep: quoted text markers
        if tok in ('«', '»', '"', '"'):
            result[i] = 1

        # Force keep: capitalized words (likely proper names), unless at sentence start
        if i > 0 and tok[0].isupper() and len(clean) > 2:
            result[i] = 1

    return result


async def compress_one(text: str, client: AsyncOpenAI, semaphore: asyncio.Semaphore) -> str | None:
    async with semaphore:
        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": COMPRESS_PROMPT.format(text=text)}],
                max_tokens=len(text),
                temperature=0.0,  # deterministic
                timeout=30,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"    GPT error: {str(e)[:60]}", flush=True)
            return None


async def process_batch(texts: list[dict], client: AsyncOpenAI, semaphore: asyncio.Semaphore) -> tuple[list[dict], dict]:
    tasks = [compress_one(t["text"], client, semaphore) for t in texts]
    results = await asyncio.gather(*tasks)

    rows = []
    stats = {"api_error": 0, "high_variation": 0, "low_alignment": 0, "accepted": 0}

    for t, compressed in zip(texts, results):
        if compressed is None:
            stats["api_error"] += 1
            continue

        labels, variation_rate, alignment_quality = align_sliding_window(t["text"], compressed)

        # Filter: reject high variation (>5% new words) — per paper
        if variation_rate > 0.05:
            stats["high_variation"] += 1
            continue

        # Filter: reject poor alignment (<60% matched)
        if alignment_quality < 0.60:
            stats["low_alignment"] += 1
            continue

        # Post-filter: force keep numbers, names
        labels = post_filter_labels(t["text"], labels)

        orig_tokens = t["text"].split()
        keep_count = sum(labels)
        compression_rate = 1 - keep_count / len(orig_tokens) if orig_tokens else 0

        # Reject unreasonable compression
        if compression_rate < 0.05 or compression_rate > 0.85:
            stats["low_alignment"] += 1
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
            "variation_rate": round(variation_rate, 3),
            "alignment_quality": round(alignment_quality, 3),
            "labels": labels,
        })
        stats["accepted"] += 1

    return rows, stats


async def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = AsyncOpenAI(api_key=open("/etc/secrets/openai").read().strip())
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    print("Loading BrUK corpus...", flush=True)
    texts = load_bruk_texts(max_chars=1500)
    print(f"  {len(texts)} text chunks", flush=True)

    # Fresh start — delete old checkpoint
    if CHECKPOINT.exists():
        CHECKPOINT.unlink()
        print("  Deleted old checkpoint (methodology changed)", flush=True)

    print(f"  Method: LLMLingua-2 paper approach (reconstruct prompt)", flush=True)
    print(f"  Post-filter: force-keep numbers, proper names", flush=True)
    print(f"  Filters: variation<5%, alignment>60%, compression 5-85%", flush=True)
    print(f"  Parallel: {MAX_CONCURRENT} concurrent requests", flush=True)

    all_rows = []
    total = len(texts)
    total_stats = {"api_error": 0, "high_variation": 0, "low_alignment": 0, "accepted": 0}

    batch_size = 100
    for batch_start in range(0, len(texts), batch_size):
        batch = texts[batch_start : batch_start + batch_size]
        t0 = time.time()
        new_rows, stats = await process_batch(batch, client, semaphore)
        elapsed = time.time() - t0

        all_rows.extend(new_rows)
        for k in total_stats:
            total_stats[k] += stats[k]

        avg_rate = sum(r["compression_rate"] for r in all_rows) / len(all_rows) if all_rows else 0
        avg_qual = sum(r["alignment_quality"] for r in all_rows) / len(all_rows) if all_rows else 0
        rps = len(batch) / elapsed if elapsed > 0 else 0
        remaining = total - batch_start - len(batch)
        eta = remaining / rps / 60 if rps > 0 else 0

        print(
            f"  [{len(all_rows)}/{total}] +{stats['accepted']} ok "
            f"(var:{stats['high_variation']} align:{stats['low_alignment']} err:{stats['api_error']}) | "
            f"comp:{avg_rate:.0%} qual:{avg_qual:.0%} | {rps:.1f}rps ETA:{eta:.0f}m",
            flush=True,
        )

        pd.DataFrame(all_rows).to_parquet(CHECKPOINT, index=False)

    # Final save
    df = pd.DataFrame(all_rows)
    df.to_parquet(FINAL, index=False)
    if CHECKPOINT.exists():
        CHECKPOINT.unlink()

    print(f"\n=== RESULTS ===", flush=True)
    print(f"Accepted: {len(df)}/{total} ({len(df)/total*100:.1f}%)", flush=True)
    print(f"Rejected: var={total_stats['high_variation']} align={total_stats['low_alignment']} err={total_stats['api_error']}", flush=True)
    print(f"Compression: {df['compression_rate'].mean():.1%} avg", flush=True)
    print(f"Alignment: {df['alignment_quality'].mean():.1%} avg", flush=True)
    print(f"Saved: {FINAL}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
