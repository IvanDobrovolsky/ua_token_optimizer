"""
Generate high-quality Ukrainian compression labels with GPT-4o.

Two sources:
  1. BrUK corpus (5,054 texts, literary/journalistic)
  2. RAG knowledge base (53 docs, business — domain-matched to benchmark)

Uses Microsoft's exact compression prompt.
Saves raw original + compressed text (alignment done during training with Spacy).

Cost: ~$8-10 total.
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI

DATA_DIR = Path("03_optimization/llmlingua_ua/data")
RAG_KB_DIR = Path("02_rag_cost_study/data/knowledge_base")
BRUK_DIR = Path("01_tokenizer_benchmark/data/bruk/data")

MAX_CONCURRENT = 20

# Microsoft's exact prompt from LLMLingua-2 paper
COMPRESS_PROMPT = """Compress the given Ukrainian text to short expressions, and such that you (GPT-4) can reconstruct it as close as possible to the original. Unlike the usual text compression, I need you to comply with the 5 conditions below:
1. You can ONLY remove unimportant words.
2. Do not reorder the original words.
3. Do not change the original words.
4. Do not use abbreviations or emojis.
5. Do not add new words or symbols.

Text:
{text}

Compressed text:"""

# Rate-guided prompt for multi-rate compression
COMPRESS_RATE_PROMPT = """Compress the given Ukrainian text by removing approximately {pct}% of words. You (GPT-4) should be able to reconstruct the original from the result. Conditions:
1. You can ONLY remove unimportant words.
2. Do not reorder the original words.
3. Do not change the original words.
4. Do not use abbreviations or emojis.
5. Do not add new words or symbols.

Text:
{text}

Compressed text:"""


async def compress_one(text: str, client: AsyncOpenAI, sem: asyncio.Semaphore,
                       model: str = "gpt-4o", rate_pct: int | None = None) -> str | None:
    prompt = (COMPRESS_RATE_PROMPT.format(text=text, pct=rate_pct) if rate_pct
              else COMPRESS_PROMPT.format(text=text))
    async with sem:
        try:
            r = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=len(text),
                temperature=0.0,
                timeout=60,
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            print(f"    Error: {str(e)[:80]}", flush=True)
            return None


def load_bruk_texts(max_chars: int = 1500) -> list[dict]:
    texts = []
    for folder in ["good", "so-so"]:
        folder_path = BRUK_DIR / folder
        if not folder_path.exists():
            continue
        for f in sorted(folder_path.glob("*.txt")):
            content = f.read_text(encoding="utf-8", errors="ignore").strip()
            for i in range(0, len(content), max_chars):
                chunk = content[i:i + max_chars].strip()
                if len(chunk) >= 100:
                    texts.append({"source": f"bruk/{folder}/{f.name}", "text": chunk})
    return texts


def load_rag_texts() -> list[dict]:
    texts = []
    for f in sorted(RAG_KB_DIR.glob("*.parquet")):
        df = pd.read_parquet(f)
        text_col = "text" if "text" in df.columns else df.columns[0]
        for _, row in df.iterrows():
            t = row[text_col] if isinstance(row[text_col], str) else str(row[text_col])
            if len(t.strip()) >= 50:
                texts.append({"source": f"rag/{f.stem}", "text": t.strip()})
    return texts


async def label_corpus(name: str, texts: list[dict], client: AsyncOpenAI,
                       sem: asyncio.Semaphore, output_path: Path,
                       rates: list[int] | None = None):
    """Label a corpus. If rates given, compress at each rate (for small corpora)."""
    print(f"\n{'='*60}")
    print(f"Labeling: {name} ({len(texts)} texts)")
    print(f"{'='*60}")

    all_rows = []
    items = []

    if rates:
        for t in texts:
            for r in rates:
                items.append({**t, "rate_pct": r})
    else:
        items = [{**t, "rate_pct": None} for t in texts]

    batch_size = 50
    checkpoint = output_path.parent / (output_path.stem + "_ckpt.parquet")

    # Resume from checkpoint
    if checkpoint.exists():
        prev = pd.read_parquet(checkpoint)
        all_rows = prev.to_dict("records")
        done = set(r["original_text"][:100] for r in all_rows)
        items = [it for it in items if it["text"][:100] not in done]
        print(f"  Resuming: {len(all_rows)} cached, {len(items)} remaining")

    for bi in range(0, len(items), batch_size):
        batch = items[bi:bi + batch_size]
        t0 = time.time()

        tasks = [compress_one(it["text"], client, sem, rate_pct=it["rate_pct"]) for it in batch]
        results = await asyncio.gather(*tasks)

        for it, compressed in zip(batch, results):
            if compressed and len(compressed.strip()) > 10:
                all_rows.append({
                    "source": it["source"],
                    "original_text": it["text"],
                    "compressed_text": compressed,
                    "rate_pct": it.get("rate_pct"),
                })

        elapsed = time.time() - t0
        remaining = len(items) - bi - len(batch)
        print(f"  [{len(all_rows)}] +{len(batch)} ({len(batch)/elapsed:.1f} rps) {remaining} left", flush=True)

        # Checkpoint every batch
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_rows).to_parquet(checkpoint, index=False)

    df = pd.DataFrame(all_rows)
    df.to_parquet(output_path, index=False)
    if checkpoint.exists():
        checkpoint.unlink()
    print(f"  Saved {len(df)} labels -> {output_path}")
    return df


async def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        for p in ["/etc/secrets/openai", os.path.expanduser("~/.openai_key")]:
            if os.path.exists(p):
                api_key = open(p).read().strip()
                break
    if not api_key:
        print("ERROR: Set OPENAI_API_KEY or put key in /etc/secrets/openai")
        sys.exit(1)

    client = AsyncOpenAI(api_key=api_key)
    sem = asyncio.Semaphore(MAX_CONCURRENT)

    # BrUK corpus — standard compression (no rate guidance)
    bruk_out = DATA_DIR / "labels_gpt4o_bruk.parquet"
    if bruk_out.exists():
        print(f"BrUK labels complete: {bruk_out}")
    else:
        bruk_texts = load_bruk_texts()
        print(f"BrUK: {len(bruk_texts)} chunks")
        await label_corpus("BrUK (GPT-4o)", bruk_texts, client, sem, bruk_out)

    # RAG KB — multi-rate compression (small corpus, 3 rates each)
    rag_out = DATA_DIR / "labels_gpt4o_rag.parquet"
    if rag_out.exists():
        print(f"RAG labels complete: {rag_out}")
    else:
        rag_texts = load_rag_texts()
        print(f"RAG KB: {len(rag_texts)} documents")
        await label_corpus("RAG KB (GPT-4o, multi-rate)", rag_texts, client, sem, rag_out,
                           rates=[30, 50, 70])

    print("\nDone. Labels ready for training.")


if __name__ == "__main__":
    asyncio.run(main())
