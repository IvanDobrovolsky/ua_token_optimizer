"""Retrieve each query's context, compress it with every method, and count what each keeps and costs per tokenizer."""

import json
import logging

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer import tokenizers
from ua_token_optimizer.compression import config, methods

logger = logging.getLogger(__name__)


class Retriever:
    """The knowledge base with its embeddings; returns a query's nearest products as one context."""

    def __init__(self) -> None:
        self.kb = pd.read_parquet(config.KNOWLEDGE_BASE)
        name, revision = config.EMBEDDER
        self.embedder = SentenceTransformer(name, revision=revision, device="cpu")
        self.embeddings = self.embedder.encode(self.kb.text.tolist(), show_progress_bar=False)

    def nearest(self, q: methods.Query) -> list[int]:
        """Return the rows of the query type's top-k products, the most similar first."""
        similarity = cosine_similarity(self.embedder.encode([q["uk"]], show_progress_bar=False), self.embeddings)[0]
        return list(np.argsort(similarity)[-config.TOP_K[q["type"]] :][::-1])

    def context(self, rows: list[int]) -> str:
        """Return the products' documents, numbered, as one context."""
        return "\n\n".join(f"[Товар {i + 1}]\n{self.kb.iloc[j].text}" for i, j in enumerate(rows))


def main() -> None:
    """Write the contexts, every method's tokens and retention, and the context lengths per tokenizer."""
    ua_token_optimizer.log.setup()
    queries = json.loads(config.QUERIES.read_text(encoding="utf-8"))
    retriever = Retriever()
    compressors = methods.Compressors(retriever.embedder)
    toks = {k: tokenizers.load(k) for k in config.TOKENIZERS}
    contexts, rows, lengths, texts = [], [], [], []
    for i, q in enumerate(queries):
        nearest = retriever.nearest(q)
        context = retriever.context(nearest)
        found = methods.retained(q, context)
        contexts.append(
            {
                "query_id": i,
                "type": q["type"],
                "category": q["category"],
                "top_k": len(nearest),
                "retrievable": found,
                "n_unique_products": len(set(retriever.kb.iloc[nearest].id)),
            }
        )
        outputs = compressors.all(context, q, i)
        base = methods.tokens(context)
        for method, text in outputs.items():
            n = methods.tokens(text)
            rows.append(
                {
                    "query_id": i,
                    "type": q["type"],
                    "method": method,
                    "tokens": n,
                    "base_tokens": base,
                    "rate": n / base,
                    "retained": methods.retained(q, text),
                    "retrievable": found,
                }
            )
            texts.append({"query_id": i, "method": method, "text": text})
        row = {"query_id": i, "type": q["type"], "context_chars": len(context), "retrievable": found}
        for k, tok in toks.items():
            row[f"tokens_{k}"], row[f"compressed_{k}"] = tokenizers.count(tok, [context, outputs["llmlingua2"]])
        lengths.append(row)
        if i % 20 == 0:
            logger.info("%d of %d queries", i, len(queries))
    config.RUNS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(texts).to_parquet(config.RUNS / "texts.parquet", index=False)
    results = ua_token_optimizer.config.RESULTS
    for name, table in (("contexts", contexts), ("methods", rows), ("tokens", lengths)):
        pd.DataFrame(table).to_csv(results / f"compression_{name}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
