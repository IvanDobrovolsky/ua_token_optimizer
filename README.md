# Ukrainian LLM Token Optimizer

Benchmark, analyze, and optimize LLM tokenization costs for Ukrainian-language applications.

## Structure

```
01_tokenizer_benchmark/   Replicates Maksymenko & Turuta (2025) on BrUK corpus, extended to 2026 models
02_rag_cost_study/        Real-world RAG cost measurement across 9 Ukrainian services
03_optimization/          Token reduction techniques (prompt compression, preprocessing, routing)
ua_token_optimizer/       Shared library (tokenizer loading, retrieval, optimizer)
```

## Setup

```bash
make setup
```

## Run

```bash
make benchmark   # 01: BrUK corpus tokenizer comparison
make rag         # 02: Ukrainian services RAG cost study
make optimize    # 03: Optimizer before/after
make all         # Everything
```

## Key Findings

- Modern frontier models fragment Ukrainian text at 1.3-2.3x vs English (down from 3-4x in GPT-3.5 era)
- In real-world RAG with Ukrainian services, the ratio is 1.3-1.7x due to Latin content in context
- Llama 4 has the best Ukrainian tokenization (1.30x), Claude the worst (1.63x)
- At 1M queries/month, the language tax ranges from $16 (Llama 4) to $1,456 (Claude Sonnet)

## References

1. Petrov, A., La Malfa, E., Torr, P., & Bibi, A. (2023). Language model tokenizers introduce unfairness between languages. NeurIPS 2023. DOI: 10.48550/arXiv.2305.15425
2. Maksymenko, D. & Turuta, O. (2025). Tokenization efficiency of current foundational LLMs for the Ukrainian language. Frontiers in AI, 8. DOI: 10.3389/frai.2025.1538165
3. Ahia, O. et al. (2023). Do all languages cost the same? Tokenization in the era of commercial language models. EMNLP 2023.

## License

Apache 2.0
