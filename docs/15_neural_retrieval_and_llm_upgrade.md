# 15 — Neural retrieval, real LLM generation, and a public benchmark

Until this change, the running app used TF-IDF + SVD embeddings, dense-only
retrieval, a lexical reranker, and an extractive stand-in for the LLM. The
neural and hosted backends existed as code but were never wired in or run.
This document records what changed, what was measured, and the decisions the
measurements drove.

## What changed

| Area | Before | After |
|---|---|---|
| Embeddings | TF-IDF + SVD-64, fit on the corpus | `BAAI/bge-small-en-v1.5` via FastEmbed (ONNX Runtime, no PyTorch), with BGE's query-side instruction (`embed_query`) |
| Retrieval in the app | Dense only (hybrid existed but was unused) | Hybrid: dense + BM25, min-max fusion 0.6 / 0.4 |
| Reranker / grounding | Lexical overlap | MS MARCO MiniLM cross-encoder, scores converted to probabilities, used to *score* the selected chunks (see below) |
| Generation | Extractive `DeterministicTestLLM` only | Groq / Gemini / Claude / OpenAI, picked from whichever API key is set, wrapped in `FallbackLLM` (retry with backoff, then visibly labelled extractive fallback) |
| Configuration | Hard-coded in `api/state.py` | `src/runtime.py`, driven by `RAG_*` environment variables; `/health` and `/model-info` report what actually loaded |

Every neural or hosted component has an `auto` mode that falls back to the
offline implementation when it can't load (no network, no key) and logs a
warning. The fallback is never silent: the API and the Streamlit home page
show which components are running.

## Benchmark: BEIR SciFact

`python -m scripts.benchmark_retrieval_beir` runs this project's own
components (FAISS store, `DenseRetriever`, `BM25Retriever`,
`HybridRetriever`, rerankers) on BEIR SciFact: 5,183 scientific abstracts,
300 test queries with human relevance labels. Metrics follow the standard
TREC definitions (`src/evaluation/ir_metrics.py`, unit-tested against hand
computations). Results: [`benchmarks/scifact_retrieval.md`](benchmarks/scifact_retrieval.md).

Sanity check: bge-small alone scores nDCG@10 ≈ 0.72 here, in line with the
≈ 0.71 published for that model on SciFact, and BM25 lands close to the
published BM25 baseline (≈ 0.67). The harness reproduces known numbers, so
the other rows can be trusted.

## Decisions the numbers drove

1. **TF-IDF + SVD-64 was replaced.** It scored nDCG@10 ≈ 0.21, far below
   even plain BM25 (≈ 0.65). Compressing a sparse lexical representation to
   64 dense dimensions throws away most of what made it work. It remains as
   the offline fallback only.
2. **Hybrid is the default retrieval mode.** It beat dense-only on nDCG,
   recall and MRR for about 15 ms of extra latency. Fusion weights between
   0.5 and 0.8 all scored within about 0.006 of each other, so the existing
   0.6 / 0.4 was kept. Tuning it on the test queries would have been
   overfitting to the benchmark.
3. **Rerankers do not re-select chunks.** Letting the MS MARCO cross-encoder
   re-rank hybrid's top 30 *lowered* nDCG@10 (0.737 → 0.703) and cost
   about 2.7 s per query on CPU. The lexical-overlap reranker did worse still.
   MS MARCO is web search data, and its judgements transfer poorly to
   scientific claims.
4. **The cross-encoder is used as the grounding signal instead.** Its
   sigmoid scores separate relevant from irrelevant chunks sharply. On the
   sample corpus, chunks containing the answer scored about 0.9–1.0, and
   every chunk retrieved for an unanswerable question scored about 0.0.
   `ResponseValidator` rejects answers whose citations fall below 0.7
   confidence, and hybrid scores are min-max normalized per query, so they
   are not calibrated for that gate (a correct top chunk can score 0.6).
   So hybrid selects 5 chunks, and the cross-encoder scores only those 5
   (`runtime.funnel_sizes`). That gives calibrated grounding at about a
   sixth of the full rerank cost, without the ranking loss.

## Bugs found while wiring the real components

- `requirements.txt` pinned `anthropic==0.34.2`, which crashes on
  construction with current `httpx` (`proxies` argument removed), so the
  deployed Claude backend could never have run. Current Anthropic SDKs also
  reject `temperature` on `messages.create`. Both are fixed.
- FastEmbed ran ONNX inference on a single thread by default. Setting the
  thread count and embedding in length-sorted batches (then restoring the
  original order) made corpus embedding about 2.8× faster on 2 cores.
- Several tests failed or errored whenever an optional dependency group was
  not installed. They now `importorskip` cleanly.

## Memory footprint

API process RSS at startup on the sample corpus (measured with `/proc/<pid>/status`):

| Configuration | RSS |
|---|---|
| bge-small + hybrid + cross-encoder (default) | ~575 MB |
| bge-small + hybrid, lexical reranker | ~480 MB |
| All offline (TF-IDF, lexical, extractive) | ~275 MB |

Render's free plan allows 512 MB, so `render.yaml` turns the cross-encoder
off. A host with at least 1 GB of RAM (e.g. a Hugging Face Docker Space) can
run the full default.

## End-to-end check

With the full default stack and the offline answerer, `POST /chat`:

- "How many weeks of paid parental leave in the first year?" → answered,
  citation confidence 0.99.
- "Who is the CEO and what is their salary?" → the answerer cited an HR
  chunk, but the cross-encoder scored that chunk at ~0.00002, so the
  validator replaced the answer with "insufficient evidence".

## Known limitations

- Generation quality is measured by `scripts/evaluate_generation.py` (key-fact
  accuracy, refusal on unanswerable questions, citation validity, fallback
  rate) on the 10-question sample-corpus set. That set is small. It checks
  behaviour, not statistical quality.
- Follow-up runs on NFCorpus and ArguAna ([`benchmarks/README.md`](benchmarks/README.md))
  confirmed the main conclusions with one nuance. Hybrid won on NFCorpus and
  tied dense on ArguAna. The cross-encoder gained a marginal 0.004 on NFCorpus
  (it lost 0.034 on SciFact), still at about 2.9 s/query, so the
  score-don't-reselect design stands.

## Follow-up: real contracts (CUAD) and a calibrated refusal gate

To get enterprise documents and a larger, human-labelled evaluation, CUAD was added
(`src/evaluation/cuad.py`). Retrieval within each of 100 contracts
([benchmarks/cuad_retrieval.md](benchmarks/cuad_retrieval.md)): hybrid Recall@5 0.881 vs
0.774 for the old TF-IDF default. On contracts the cross-encoder improves ranking
(Recall@1 0.615 → 0.753), the opposite of SciFact. The right choice depends on the corpus.

On contracts, the cross-encoder also gives real clauses low probabilities (median ~0.25),
so the 0.7 citation-confidence threshold would refuse most answerable questions. The
threshold for cross-encoder scores is now fitted on 50 held-out contracts
(`scripts/calibrate_grounding_threshold.py`): 0.085, Youden-optimal, AUC 0.65.
`runtime.grounding_threshold` applies it whenever the cross-encoder is active, and
`RAG_MIN_CITATION_CONFIDENCE` overrides it.

`scripts/evaluate_cuad_generation.py` runs 150 questions from the *other* 50 contracts
through the full pipeline with Groq. It stores each raw answer and its citation
confidence, so the effect of any threshold is computed after the fact, and an LLM judge
from a different model family size grades answers against the lawyers' labels.
`src/llm/rate_limited.py` keeps the run inside Groq's free-plan limits: it paces requests,
honours retry-after, and stops cleanly at the daily quota so the next scheduled run can resume.
