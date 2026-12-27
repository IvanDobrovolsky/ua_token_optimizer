# Reviews of the July 2026 version

Three reviews of the paper's July 2026 version, copied verbatim; the paper was rejected. That version is the preprint
[arXiv:2608.21384](https://arxiv.org/abs/2608.21384), "Beyond Two Bytes per Letter: Tokenization Overhead in Cyrillic
AI Systems". The numbers the reviews quote are that version's; several have since been corrected, and the current
ones are in [results/](../results/).

| Reviewer | Rating | Confidence |
|---|---|---|
| 2rpt | 6 (marginally above threshold) | 3 |
| SrR3 | 4 (ok but not good enough — reject) | 5 |
| shL1 | 6 (marginally above threshold) | 4 |

TL;DR as submitted: Modern tokenizers impose a 68-121% overhead on Ukrainian.
LLMLingua-2 compression cuts length by ~48% and balanced BPE reduces the ratio
to 1.30x, while romanization counterproductively raises costs.

---

## Reviewer 2rpt — rating 6, confidence 3

**Summary:** The work quantifies subword tokenization overhead across nine
commercial tokenizers and 8.37 million word forms in five languages. Ukrainian
incurs about 68–121% token overhead on modern tokenizers and 220% on cl100k.
Romanization unecessarily increases Ukrainian token counts by 2–19% on modern
models. The paper exhibits two effective mitigations, e.g. LLMLingua-2 context
compression (47–49% reduction) and balanced BPE retraining (lowering the UK/EN
ratio from 2.22 to 1.30).

**Strengths:** The paper shows strong empirical effort, pairing corpus-level
fertility measurements on BrUK and Brown with dictionary analyses and an
e-commerce RAG benchmark. The discovery that token efficiency tracks
web-dominant scripts refutes legacy assumptions about script reform.
Statistical are well written and transparent, reporting paired bootstrap
resampling (p < 0.0001) alongside non-significant correlations.

**Main Weaknesses:**

The balanced BPE tokenizer serves only as a proof-of-concept without
downstream fine-tuning. Also, it is also worh noting that the RAG compression
evaluation is tied to a single e-commerce domain across 145 queries.

There are structural issues with the expected ACL conference format, as the
submission alignment with the official ACL style guidelines and layout
formatting.

---

## Reviewer SrR3 — rating 4, confidence 5

**Summary**

This paper examines subword tokenization fragmentation in Ukrainian and other
Cyrillic-script languages across modern multilingual LLM tokenizers. The
authors analyze 8.37 million word forms across nine production tokenizers and
five languages. They find that Ukrainian requires substantially more tokens
than English, with token counts increasing by roughly 68–121% on modern
tokenizers and by as much as 220% with the older cl100k tokenizer. The paper
also considers two ways to reduce this inefficiency. First, the authors apply
LLMLingua-2 at inference time and report a 47–49% reduction in token usage
without a measurable loss in factual accuracy on an e-commerce RAG benchmark.
Second, they retrain a byte-level BPE tokenizer with a more balanced
multilingual data distribution. Under a 200K vocabulary limit, this reduces
the held-out Ukrainian/English token ratio from 2.22× to 1.30×.

Overall, the paper argues that the main reason for the observed tokenization
gap is not the use of two-byte UTF-8 encoding for Cyrillic characters, but
rather the imbalance in the amount of training data available for different
languages.

**Strengths**

S1. Broad empirical evaluation. The paper brings together several
complementary experiments: nine production tokenizers, five languages and
8.37 million word forms, a 1,536-product e-commerce RAG benchmark, and an 11
sweep over training-data balance. This provides a fairly broad empirical
picture of the problem.

S2. Practical mitigation strategies. The paper demonstrates two complementary
approaches to the problem. LLMLingua-2 provides roughly a 48% reduction in
token usage at inference time, while balancing the tokenizer's training data
substantially improves the Ukrainian/English token ratio, bringing it down to
1.30×.

**Weaknesses**

W1. Limited methodological novelty. The main techniques used in the paper are
already established in previous work. The discussion of BPE-related language
bias builds on Petrov et al. (2023), the prompt-compression experiment uses
LLMLingua-2 from Pan et al. (2024), the Ukrainian evaluation draws on
benchmarks such as Maksymenko & Turuta (2025), and the vocabulary-balancing
approach is related to Csaki et al. (2024). As a result, the main contribution
is empirical rather than methodological.

W2. Small Sample Size for Correlation Analysis: The correlation between
Cyrillic vocabulary allocation and overhead relies on only [number missing in
the copied text — the submission used n = 7] tokenizers, failing to reach
statistical significance.

W3. Writing and organization need improvement. Some sections use awkward or
overly formal phrasing, and several background explanations are repeated. The
transitions between the different experiments are also somewhat abrupt, which
makes the overall narrative harder to follow than necessary. The submission
does not appear to follow the ACL formatting requirements correctly. In
particular, Tables 1, 2, 4, and 5 contain severe word wrapping and broken
column headers, with examples such as "Toke nizer", "Estim ated EN tokens
/query", and "Syste m". These issues suggest that the tables were not
formatted using the standard ACL-compatible LaTeX setup.

W4. No downstream evaluation of the new tokenizer. The balanced BPE tokenizer
is evaluated primarily through subword fertility on held-out words. The paper
does not train or fine-tune an LLM with the proposed tokenizer, so it remains
unclear whether the improved tokenization actually translates into better
language-model performance, such as lower perplexity or improved downstream
task accuracy.

**Novelty**

I do not see a fundamental algorithmic or architectural contribution in the
current version. BPE-related subword bias, prompt compression, and
multilingual corpus balancing have all been studied previously. The novelty
is therefore mainly empirical: the paper brings these ideas together and
evaluates them specifically on Ukrainian and other Cyrillic-language datasets.
This is still potentially useful, particularly given the limited attention
that Ukrainian and other lower-resource languages receive in tokenizer
research. However, the paper should make this empirical contribution more
explicit rather than presenting the underlying techniques.

**Questions for the Authors**

Incremental Contribution: Given that tokenizer unfairness (Petrov et al.,
2023) and Ukrainian corpus benchmarks (Maksymenko & Turuta, 2025) are
established, can you clarify what primary methodological advance this paper
offers over existing literature?

Downstream evaluation: Have the authors evaluated language-model performance
using the 158K balanced BPE tokenizer? In particular, do you have results for
perplexity or downstream benchmark accuracy compared with the original
tokenizer?

Formatting: Will the manuscript be reformatted to fully comply with the
official ACL style, particularly with respect to the broken column alignment,
line wrapping, and caption formatting in Tables 1, 2, 4, and 5?

**Detailed Comments**

Formatting issues. The current submission has several visible formatting
problems that should be addressed before publication. Tables 1, 2, 4, and 5
contain excessive word wrapping and broken headers—for example, "Tokenizer" is
split into "Toke nizer", "System" into "Syste m", and "Estimated" into "Estim
ated". These problems make the tables unnecessarily difficult to read and give
the manuscript an unfinished appearance.

Writing style. The prose would benefit from another round of editing. Several
explanations, particularly those concerning BPE tokenization and UTF-8
encoding, are repeated across Sections 1, 2, 4, and 5. These concepts could be
introduced once and then referenced more briefly later. Tightening the
exposition would also make the individual empirical contributions easier to
distinguish.

Section 4.4. The balance sweep in Table 6 is arguably the strongest empirical
result in the paper. In particular, the finding that adding only 10%
target-language data reduces the Ukrainian/English token ratio from 7.89× to
1.55× is quite striking. I would encourage the authors to emphasize this
result more clearly and discuss its implications for multilingual tokenizer
training.

**Suggestions for Improving the Manuscript**

Reformat all tables using standard LaTeX practices such as booktabs
(\toprule, \midrule, and \bottomrule) and explicit column widths. This should
prevent the current word wrapping and alignment problems.

Use the official ACL LaTeX style (acl.sty) consistently so that margins,
spacing, font sizes, and section formatting follow the required template.

Remove repeated explanations of BPE and UTF-8 encoding from later sections and
keep the necessary background in one concise location.

Improve the transitions between experiments so that the paper reads as a
coherent study rather than a collection of separate evaluations.

**Additional Experiments**

Two experiments would strengthen the paper considerably: Downstream
evaluation of the balanced tokenizer. Train a small language model using the
proposed balanced BPE tokenizer and compare it with the original tokenizer in
terms of perplexity and downstream task performance. This would help
establish whether lower token fertility actually translates into better model
behavior.

Comparison of prompt-compression methods. Evaluate LLMLingua-2 against simpler
prompt-compression or summarization baselines on parallel English–Ukrainian
datasets. This would make it easier to determine whether the reported gains
are specific to LLMLingua-2 or reflect a more general benefit from prompt
compression.

---

## Reviewer shL1 — rating 6, confidence 4

This paper investigates tokenization overhead for Cyrillic-script languages
across nine production tokenizers. Analyzing 8.37 million word forms, the
authors demonstrate that token fragmentation stems primarily from training
data allocation rather than inherent UTF-8 byte limitations. The submission
evaluates two complementary mitigations: an inference-stage prompt compressor
(LLMLingua-2) that cuts Ukrainian RAG context size by 47–49% without factual
degradation across 80 retrievable cases, and a balanced byte-level BPE
tokenizer (200K cap, 158K actual entries) that reduces the held-out UK/EN
fertility ratio from 2.22× to 1.30×. Additionally, the authors show that
transliterating Ukrainian into Latin (romanization) counterproductively
increases token counts by 2–19% on modern tokenizers.

**Strengths**

Addresses the overhead at both the model developer level (balanced training
corpus allocation) and the user/inference level (prompt compression).
Clearly refutes the assumption that romanization reduces LLM costs, showing
that modern byte-level BPEs perform better on native Cyrillic than artificial
transliterations.

**Weaknesses**

The balanced tokenizer is evaluated strictly as a text profiler/tokenizer.
Without pre-training or fine-tuning a small language model on this
vocabulary, it remains unverified whether this vocabulary shift impacts
downstream loss, semantic representations, or task accuracy.

Llama 4 achieves the lowest native overhead (1.68×) despite allocating only
1,439 entries to Cyrillic. While acknowledged, the specific mechanism driving
Llama 4's efficiency remains unexplored.

**Formatting & Presentation Issues**

The document lacks uniform margins, section spacing, structured headers.
Adhering strictly to the double-column style guidelines of the conference
will ensure the work is presented at a publication-ready standard.
Figure 5 exceeds the printable column width and must be properly scaled.
