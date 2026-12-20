# Benchmarks

All numbers were produced by `python -m scripts.benchmark_retrieval_beir --dataset <name>` on CPU
(2 cores), using this repository's own retrieval components. Metrics use the standard TREC
definitions (`src/evaluation/ir_metrics.py`).

## Retrieval: nDCG@10 across three BEIR datasets

| Configuration | SciFact (science) | NFCorpus (medical) | ArguAna (arguments) |
|---|---|---|---|
| TF-IDF + SVD-64 (previous default) | 0.211 | 0.137 | 0.306 |
| BM25 | 0.652 | 0.306 | 0.387 |
| Dense: bge-small-en-v1.5 | 0.721 | 0.341 | **0.594** |
| **Hybrid: dense + BM25 (default)** | **0.737** | **0.355** | 0.590 |
| Hybrid + lexical-overlap rerank (top 30) | 0.587 | 0.286 | – |
| Hybrid + cross-encoder rerank (top 30) | 0.703 | **0.359** | – |
| Published bge-small-en-v1.5 (sanity check) | ≈ 0.71 | ≈ 0.34 | ≈ 0.60 |

Datasets: SciFact 5,183 docs / 300 queries · NFCorpus 3,633 docs / 323 queries · ArguAna 8,674 docs / 1,406 queries.
Rerank rows were skipped on ArguAna (`--no-rerank`): 1,406 queries × ~2.7 s of CPU cross-encoder time.

What this shows:

- **The dense rows match published scores on all three datasets**, so the harness measures correctly.
- **Hybrid beats every single retriever on SciFact and NFCorpus, and ties dense on ArguAna**
  (−0.004 nDCG, +0.003 recall). ArguAna queries are whole paragraphs, where BM25 is both weaker and
  slower (361 ms/query), so the lexical half adds little there.
- **Moving from TF-IDF to hybrid improved every dataset**: 3.5× on SciFact, 2.6× on NFCorpus, 1.9× on ArguAna.
- **The cross-encoder is not a free win.** It lost 0.034 on SciFact, gained 0.004 on NFCorpus, and cost
  ~2.7–2.9 s per query either way. That is why the app uses it to score the selected chunks for the
  grounding check rather than to re-select them (`src/runtime.py: funnel_sizes`).
- **The lexical-overlap reranker hurt on every dataset where it ran.** It stays only as the offline fallback.

Per-dataset tables with Recall@10, MRR@10 and latency: [scifact](scifact_retrieval.md),
[nfcorpus](nfcorpus_retrieval.md), [arguana](arguana_retrieval.md).

## Generation

`generation_eval.md` is written by `scripts/evaluate_generation.py`, run with a real LLM by the
`Evaluate generation (real LLM)` GitHub Actions workflow.
