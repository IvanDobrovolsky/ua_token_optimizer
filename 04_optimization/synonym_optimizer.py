"""
Vocabulary-aware synonym replacement optimizer.

1. Profiles corpus to find most expensive words (Rust profiler)
2. Finds synonym candidates via fastText embeddings
3. Tests which synonyms tokenize cheaper (Rust profiler)
4. Builds substitution map and measures total savings
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FASTTEXT_PATH = Path(__file__).parent / "data" / "cc.uk.300.vec"
CYRILLIC_RE = re.compile(r"^[а-яіїєґ']+$")


class FastTextLookup:
    """Lightweight fastText .vec loader — loads only Cyrillic words."""

    def __init__(self, path: str | Path, max_words: int = 200_000):
        self.words: list[str] = []
        self.vectors: np.ndarray | None = None
        self.word2idx: dict[str, int] = {}
        self._load(Path(path), max_words)

    def _load(self, path: Path, max_words: int):
        vectors = []
        with open(path, "r", encoding="utf-8") as f:
            header = f.readline().split()
            dim = int(header[1])
            for line in f:
                parts = line.rstrip().split(" ")
                word = parts[0].lower()
                if not CYRILLIC_RE.match(word) or len(word) < 3:
                    continue
                if word in self.word2idx:
                    continue
                try:
                    vec = np.array([float(x) for x in parts[1:dim + 1]], dtype=np.float32)
                except ValueError:
                    continue
                if len(vec) != dim:
                    continue
                self.word2idx[word] = len(self.words)
                self.words.append(word)
                vectors.append(vec)
                if len(self.words) >= max_words:
                    break

        self.vectors = np.array(vectors, dtype=np.float32)
        # Normalize for cosine similarity
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.vectors /= norms

    def get_synonyms(self, word: str, top_k: int = 20, min_sim: float = 0.5) -> list[tuple[str, float]]:
        """Find most similar words by cosine similarity."""
        word = word.lower()
        if word not in self.word2idx:
            return []
        idx = self.word2idx[word]
        sims = self.vectors @ self.vectors[idx]
        top_indices = np.argsort(sims)[-top_k - 1:][::-1]
        results = []
        for i in top_indices:
            if i == idx:
                continue
            if sims[i] < min_sim:
                break
            results.append((self.words[i], float(sims[i])))
        return results[:top_k]


def main():
    from ua_token_optimizer.tokenizers import REGISTRY, count_tokens, load_tokenizer

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("03 — Vocabulary-Aware Synonym Optimizer")
    print("=" * 60)

    # Load corpus
    corpus = ""
    bruk_path = Path("01_tokenizer_benchmark/data/bruk/data")
    for folder in ["good", "so-so", "bad"]:
        folder_path = bruk_path / folder
        if folder_path.exists():
            for f in sorted(folder_path.glob("*.txt")):
                corpus += f.read_text(encoding="utf-8", errors="ignore") + " "

    words = re.findall(r"[а-яіїєґ]{4,}", corpus.lower())
    from collections import Counter
    word_freq = Counter(words)
    print(f"Corpus: {len(corpus):,} chars, {len(word_freq):,} unique words")

    # Load fastText
    print(f"\nLoading fastText ({FASTTEXT_PATH.name})...")
    ft = FastTextLookup(FASTTEXT_PATH, max_words=150_000)
    print(f"  Loaded {len(ft.words):,} Cyrillic words")

    # Load target tokenizer (o200k as reference — most widely used)
    print("\nLoading tokenizer (o200k_base)...")
    import tiktoken
    tok = tiktoken.get_encoding("o200k_base")

    def tok_count(text):
        return len(tok.encode_ordinary(text))

    # Profile: find expensive words that have synonyms
    print("\nFinding optimization candidates...")
    candidates = []
    skipped_no_synonyms = 0
    skipped_no_savings = 0

    # Sort by cost (freq × tokens)
    sorted_words = sorted(word_freq.items(), key=lambda x: -x[1] * tok_count(x[0]))

    for word, freq in sorted_words[:3000]:  # Top 3000 most expensive
        orig_tokens = tok_count(word)
        if orig_tokens <= 1:
            continue

        synonyms = ft.get_synonyms(word, top_k=15, min_sim=0.55)
        if not synonyms:
            skipped_no_synonyms += 1
            continue

        best_syn = None
        best_saving = 0
        for syn, sim in synonyms:
            syn_tokens = tok_count(syn)
            saving = orig_tokens - syn_tokens
            if saving > best_saving:
                best_saving = saving
                best_syn = (syn, syn_tokens, sim)

        if best_syn and best_saving > 0:
            candidates.append({
                "word": word,
                "freq": freq,
                "orig_tokens": orig_tokens,
                "synonym": best_syn[0],
                "syn_tokens": best_syn[1],
                "saving_per_word": best_saving,
                "total_saving": best_saving * freq,
                "similarity": round(best_syn[2], 3),
            })
        else:
            skipped_no_savings += 1

    candidates.sort(key=lambda x: -x["total_saving"])

    print(f"\n  Analyzed: {min(3000, len(sorted_words))} words")
    print(f"  No synonyms in fastText: {skipped_no_synonyms}")
    print(f"  Synonyms found but no token savings: {skipped_no_savings}")
    print(f"  Optimization candidates: {len(candidates)}")

    # Summary
    total_corpus_tokens = sum(freq * tok_count(w) for w, freq in word_freq.items())
    total_saving = sum(c["total_saving"] for c in candidates)

    print(f"\n=== RESULTS ===")
    print(f"\n  Total corpus tokens (o200k, Cyrillic words only): {total_corpus_tokens:,}")
    print(f"  Total saveable tokens: {total_saving:,}")
    print(f"  Potential reduction: {total_saving/total_corpus_tokens*100:.1f}%")

    print(f"\n  Top 30 candidates:")
    print(f"  {'Word':<20} {'Freq':>6} {'Tok':>4} → {'Synonym':<20} {'Tok':>4} {'Save':>5} {'Total':>7} {'Sim':>5}")
    print("  " + "-" * 85)
    for c in candidates[:30]:
        print(f"  {c['word']:<20} {c['freq']:>6} {c['orig_tokens']:>4} → {c['synonym']:<20} {c['syn_tokens']:>4} {c['saving_per_word']:>5} {c['total_saving']:>7} {c['similarity']:>5.2f}")

    # Save
    df = pd.DataFrame(candidates)
    df.to_parquet(results_dir / "synonym_candidates.parquet", index=False)
    print(f"\nSaved: {results_dir / 'synonym_candidates.parquet'} ({len(df)} candidates)")


if __name__ == "__main__":
    main()
