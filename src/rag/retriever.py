"""Minimal RAG retriever for measuring tokenization cost of retrieved Ukrainian context."""

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


class UkrainianRetriever:
    """Embeds and retrieves Ukrainian legal/gov documents using multilingual embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None

    def load_knowledge_base(self, path: str | Path):
        """Load documents from JSONL knowledge base."""
        path = Path(path)
        self.documents = [json.loads(line) for line in path.read_text().strip().splitlines()]
        texts = [doc["text"] for doc in self.documents]
        self.embeddings = self.model.encode(texts, normalize_embeddings=True)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Retrieve top-k documents for a query."""
        query_emb = self.model.encode([query], normalize_embeddings=True)
        scores = np.dot(self.embeddings, query_emb.T).flatten()
        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [
            {**self.documents[i], "score": float(scores[i])}
            for i in top_indices
        ]

    def build_context(self, query: str, top_k: int = 3) -> str:
        """Retrieve and format context for injection into a prompt."""
        docs = self.retrieve(query, top_k)
        chunks = []
        for doc in docs:
            chunks.append(f"[{doc['source']}, {doc['title']}]\n{doc['text']}")
        return "\n\n".join(chunks)
