"""Embedding-based retriever for Ukrainian knowledge base documents."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


class Retriever:
    """Embeds and retrieves documents using multilingual sentence embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model = SentenceTransformer(model_name)
        self.documents: list[dict] = []
        self.embeddings: np.ndarray | None = None

    def load_parquet(self, path: str | Path):
        """Load documents from a parquet file. Expects columns: id, source, title, text."""
        df = pd.read_parquet(path)
        self.documents = df.to_dict("records")
        texts = [doc["text"] for doc in self.documents]
        self.embeddings = self.model.encode(texts, normalize_embeddings=True)

    def load_directory(self, directory: str | Path):
        """Load all parquet files from a directory."""
        directory = Path(directory)
        all_docs = []
        for f in sorted(directory.glob("*.parquet")):
            df = pd.read_parquet(f)
            all_docs.extend(df.to_dict("records"))
        self.documents = all_docs
        texts = [doc["text"] for doc in self.documents]
        self.embeddings = self.model.encode(texts, normalize_embeddings=True)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Retrieve top-k documents for a query."""
        query_emb = self.model.encode([query], normalize_embeddings=True)
        scores = np.dot(self.embeddings, query_emb.T).flatten()
        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [{**self.documents[i], "score": float(scores[i])} for i in top_indices]

    def build_context(self, query: str, top_k: int = 3) -> str:
        """Retrieve and format context for prompt injection."""
        docs = self.retrieve(query, top_k)
        chunks = []
        for doc in docs:
            chunks.append(f"[{doc['source']}, {doc['title']}]\n{doc['text']}")
        return "\n\n".join(chunks)
