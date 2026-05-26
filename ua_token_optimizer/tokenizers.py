"""Unified tokenizer loading and token counting for all supported models."""

import os
import re
from dataclasses import dataclass

import tiktoken
from transformers import AutoTokenizer

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")

REGISTRY = {
    "cl100k_base": {"type": "tiktoken", "name": "cl100k_base", "label": "GPT-3.5/4"},
    "o200k_base": {"type": "tiktoken", "name": "o200k_base", "label": "GPT-4o/5.4"},
    "llama4": {"type": "hf", "name": "meta-llama/Llama-4-Scout-17B-16E-Instruct", "label": "Llama 4 Scout"},
    "gemma4": {"type": "hf", "name": "google/gemma-4-E4B-it", "label": "Gemma 4 / Gemini"},
    "qwen3": {"type": "hf", "name": "Qwen/Qwen3-32B", "label": "Qwen 3"},
    "qwen3.5": {"type": "hf", "name": "Qwen/Qwen3.5-4B", "label": "Qwen 3.5"},
    "mistral": {"type": "hf", "name": "mistralai/Mistral-Small-24B-Instruct-2501", "label": "Mistral Small"},
    "grok": {"type": "hf", "name": "Xenova/grok-1-tokenizer", "label": "Grok (xAI)"},
}

# Input $/1M tokens — from official docs (verified May 2026)
# claude_haiku/claude_sonnet: no local tokenizer, counted via API in 02/run.py
PRICING = {
    "cl100k_base": {"input": 0.50, "output": 1.50, "source": "openai.com (legacy)"},
    "o200k_base": {"input": 2.50, "output": 15.00, "source": "openai.com/api/pricing"},
    "llama4": {"input": 0.08, "output": 0.30, "source": "deepinfra.com/pricing"},
    "gemma4": {"input": 0.15, "output": 0.60, "source": "ai.google.dev/pricing (Flash)"},
    "qwen3": {"input": 0.30, "output": 1.80, "source": "qwen.ai/apiplatform (Plus)"},
    "qwen3.5": {"input": 0.065, "output": 0.26, "source": "qwen.ai/apiplatform (Flash)"},
    "mistral": {"input": 0.10, "output": 0.30, "source": "mistral.ai/pricing"},
    "grok": {"input": 1.25, "output": 2.50, "source": "x.ai/api (Grok 4.3)"},
    "claude_haiku": {"input": 1.00, "output": 5.00, "source": "platform.claude.com/pricing"},
    "claude_sonnet": {"input": 3.00, "output": 15.00, "source": "platform.claude.com/pricing"},
}


def load_tokenizer(key: str):
    """Load a tokenizer by registry key."""
    cfg = REGISTRY[key]
    token = os.environ.get("HF_TOKEN", "")
    if cfg["type"] == "tiktoken":
        return tiktoken.get_encoding(cfg["name"])
    return AutoTokenizer.from_pretrained(cfg["name"], token=token)


def count_tokens(tokenizer, text: str) -> int:
    """Count tokens for a text string."""
    if hasattr(tokenizer, "encode_ordinary"):
        return len(tokenizer.encode_ordinary(text))
    return len(tokenizer.encode(text, add_special_tokens=False))


def word_count_paper(text: str) -> int:
    """Word count matching Maksymenko & Turuta methodology (punct as separate tokens)."""
    return len(re.findall(r"[\w]+|[^\w\s]", text))


def word_count_simple(text: str) -> int:
    """Simple whitespace-based word count."""
    return len(text.split())


@dataclass
class VocabStats:
    total: int
    cyrillic_count: int
    mean_cpt: float
    median_cpt: float
    mean_bpt: float


def analyze_vocab(tokenizer, key: str) -> VocabStats:
    """Analyze Cyrillic token coverage in a tokenizer's vocabulary."""
    cyr_lengths = []

    cyr_byte_lengths = []  # actual byte lengths for BPT computation

    if hasattr(tokenizer, "_mergeable_ranks"):
        total = len(tokenizer._mergeable_ranks)
        for token_bytes in tokenizer._mergeable_ranks:
            try:
                decoded = token_bytes.decode("utf-8")
            except (UnicodeDecodeError, AttributeError):
                continue
            # Keep only Cyrillic characters for char count
            cyr_only = re.sub("[^\u0400-\u04FF]", "", decoded)
            if cyr_only and not re.search(r"[a-zA-Z]", decoded):
                cyr_lengths.append(len(cyr_only))
                cyr_byte_lengths.append(len(token_bytes))
    else:
        vocab = tokenizer.get_vocab()
        total = len(vocab)
        for token_str in vocab:
            clean = token_str.replace("\u2581", "")
            if not clean:
                continue
            # Byte-level BPE: try latin1→utf8 decode
            try:
                raw = clean.encode("latin1")
                decoded = raw.decode("utf-8")
                if CYRILLIC_RE.search(decoded):
                    cyr_only = re.sub("[^\u0400-\u04FF]", "", decoded)
                    cyr_lengths.append(len(cyr_only) if cyr_only else len(decoded))
                    cyr_byte_lengths.append(len(raw))
                    continue
            except (UnicodeDecodeError, UnicodeEncodeError):
                pass
            if CYRILLIC_RE.search(clean):
                cyr_only = re.sub("[^\u0400-\u04FF]", "", clean)
                cyr_lengths.append(len(cyr_only) if cyr_only else len(clean))
                cyr_byte_lengths.append(len(clean.encode("utf-8")))

    if not cyr_lengths:
        return VocabStats(total, 0, 0.0, 0, 0.0)

    cyr_lengths.sort()
    cyr_byte_lengths.sort()
    mean_cpt = sum(cyr_lengths) / len(cyr_lengths)
    median_cpt = cyr_lengths[len(cyr_lengths) // 2]
    mean_bpt = sum(cyr_byte_lengths) / len(cyr_byte_lengths)

    return VocabStats(total, len(cyr_lengths), mean_cpt, median_cpt, mean_bpt)
