"""The compression step's settings: the catalogue, retrieval depth per query type, models and target rate."""

import ua_token_optimizer.config

PRODUCTS = ua_token_optimizer.config.INPUTS / "rozetka_products.json"  # the Rozetka catalogue as fetched
RUNS = ua_token_optimizer.config.RUNS / "compression"
KNOWLEDGE_BASE = RUNS / "knowledge_base.parquet"
QUERIES = ua_token_optimizer.config.RESULTS / "compression_queries.json"
CATEGORIES = (
    "headphones",
    "laptops",
    "monitors",
    "refrigerators",
    "routers",
    "smartphones",
    "tablets",
    "tvs",
    "vacuum_cleaners",
    "washing_machines",
)
TOP_K = {"price": 5, "cheapest": 10, "expensive": 10, "compare": 3, "brand": 10, "budget": 10, "top3": 15}
RATE = 0.5  # the share of tokens every compressor keeps
EMBEDDER = ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "e8f8c211226b894fcb81acc59f3b34ba3efd5f42")
LLMLINGUA = ("microsoft/llmlingua-2-xlm-roberta-large-meetingbank", "ebaba9b0e874dadd3003ffcff828e4397e568089")
TOKENIZERS = ("o200k_base", "llama4", "gemma4", "qwen3.5", "mistral", "grok")  # the context lengths compared
