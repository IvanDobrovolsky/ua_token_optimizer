"""LLMLingua-2's retention when every retrieved product appears once against twice, the products held fixed."""

import json
import logging

import pandas as pd
from scipy import stats

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer.compression import config, methods, retrieve

logger = logging.getLogger(__name__)


def main() -> None:
    """Compress each query's context with distinct and with duplicated products; write what LLMLingua-2 keeps."""
    ua_token_optimizer.log.setup()
    queries = json.loads(config.QUERIES.read_text(encoding="utf-8"))
    retriever = retrieve.Retriever()
    compressors = methods.Compressors(retriever.embedder)
    rows = []
    for i, q in enumerate(queries):
        distinct = retriever.nearest(q)
        k = len(distinct)
        duplicated = [j for j in distinct[: max(1, k // 2)] for _ in (0, 1)][:k]  # the first k/2 products, twice each
        for condition, products in (("deduplicated", distinct), ("duplicated", duplicated)):
            context = retriever.context(products)
            if methods.retained(q, context):
                kept = methods.retained(q, compressors.llmlingua2(context))
                rows.append(
                    {
                        "query_id": i,
                        "type": q["type"],
                        "condition": condition,
                        "retained": kept,
                        "n_distinct": len(set(products)),
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(ua_token_optimizer.config.RESULTS / "compression_duplication.csv", index=False, lineterminator="\n")
    paired = table.pivot_table(index="query_id", columns="condition", values="retained").dropna().astype(bool)
    twice, once = paired["duplicated"], paired["deduplicated"]
    only_duplicated, only_distinct = int((twice & ~once).sum()), int((~twice & once).sum())
    p = (
        stats.binomtest(only_duplicated, only_duplicated + only_distinct).pvalue
        if only_duplicated + only_distinct
        else 1.0
    )
    logger.info(
        "%d paired queries: kept only when duplicated %d, only when distinct %d; McNemar p = %.4f",
        len(paired),
        only_duplicated,
        only_distinct,
        p,
    )


if __name__ == "__main__":
    main()
