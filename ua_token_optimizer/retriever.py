"""Embedding-based retriever for Ukrainian knowledge base documents.

Each service (PrivatBank, Monobank, Rozetka, etc.) has its own isolated
knowledge base — just like in production. A PrivatBank bot never searches
Monobank docs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


class Retriever:
    """Single-service retriever. One instance per service KB."""

    def __init__(self, model: SentenceTransformer):
        self.model = model
        self.documents: list[dict] = []
        self.embeddings: np.ndarray | None = None

    def load_parquet(self, path: str | Path):
        df = pd.read_parquet(path)
        self.documents = df.to_dict("records")
        texts = [doc["text"] for doc in self.documents]
        self.embeddings = self.model.encode(texts, normalize_embeddings=True)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        query_emb = self.model.encode([query], normalize_embeddings=True)
        scores = np.dot(self.embeddings, query_emb.T).flatten()
        top_k = min(top_k, len(self.documents))
        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [{**self.documents[i], "score": float(scores[i])} for i in top_indices]

    def build_context(self, query: str, top_k: int = 3) -> str:
        docs = self.retrieve(query, top_k)
        chunks = []
        for doc in docs:
            chunks.append(f"[{doc['source']}, {doc['title']}]\n{doc['text']}")
        return "\n\n".join(chunks)


class ServiceRouter:
    """Routes queries to the correct service's retriever.

    Each parquet file in the KB directory becomes an isolated retriever.
    Query routing is explicit — the query's service field determines
    which retriever handles it. No cross-service contamination.
    """

    def __init__(self, kb_dir: str | Path, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model = SentenceTransformer(model_name)
        self.retrievers: dict[str, Retriever] = {}
        kb_dir = Path(kb_dir)
        for f in sorted(kb_dir.glob("*.parquet")):
            service = f.stem
            r = Retriever(self.model)
            r.load_parquet(f)
            self.retrievers[service] = r

    def retrieve(self, query: str, service: str, top_k: int = 3) -> list[dict]:
        """Retrieve from a specific service's KB only."""
        r = self.retrievers.get(service)
        if r is None:
            raise ValueError(f"Unknown service: {service}. Available: {list(self.retrievers.keys())}")
        return r.retrieve(query, top_k)

    def build_context(self, query: str, service: str, top_k: int = 3) -> str:
        """Build context from a specific service's KB only."""
        r = self.retrievers.get(service)
        if r is None:
            raise ValueError(f"Unknown service: {service}")
        return r.build_context(query, top_k)
