# RAG Enterprise Intelligence

[![CI](https://github.com/dushyant0078/rag-enterprise-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/dushyant0078/rag-enterprise-intelligence/actions/workflows/ci.yml)
[![CodeQL](https://github.com/dushyant0078/rag-enterprise-intelligence/actions/workflows/codeql.yml/badge.svg)](https://github.com/dushyant0078/rag-enterprise-intelligence/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A Retrieval-Augmented Generation (RAG) system for answering questions over enterprise documents (PDFs, contracts, policies, spreadsheets, scanned pages) with **cited, validated answers, and an explicit refusal when the documents don't contain the answer.**

It runs hybrid neural + keyword retrieval, generates answers with a hosted LLM (Groq, Gemini or Claude), and checks every citation before showing the answer. Retrieval quality is measured on a **public benchmark with human relevance labels**, not on a hand-made demo set.

## Results

**Retrieval on [BEIR SciFact](docs/benchmarks/scifact_retrieval.md)** (5,183 documents, 300 labeled queries, CPU only):

| Configuration | nDCG@10 | Recall@10 | Median latency |
|---|---|---|---|
| TF-IDF + SVD (previous version) | 0.211 | 0.332 | 1 ms |
| BM25 | 0.652 | 0.774 | 16 ms |
| Dense: bge-small-en-v1.5 (ONNX) | 0.721 | 0.840 | 15 ms |
| **Hybrid: dense + BM25 (default)** | **0.737** | **0.860** | 33 ms |
| Hybrid + lexical-overlap rerank of top 30 | 0.587 | 0.759 | 59 ms |
| Hybrid + cross-encoder rerank of top 30 | 0.703 | 0.843 | 2,714 ms |

- Moving from the original TF-IDF embeddings to hybrid neural retrieval took **nDCG@10 from 0.21 to 0.74 (3.5×)**.
- The bge-small row (0.72) matches the published score for that model on SciFact (≈ 0.71), which checks that the harness is measuring correctly.
- **The reranker result changed the design.** Re-ranking with the MS MARCO cross-encoder *hurt* ranking here and cost about 2.7 s/query. But its scores separate answerable from unanswerable questions sharply (≈ 0.9–1.0 vs ≈ 0.0). So the app uses it only to score the 5 chunks hybrid retrieval already picked, and those scores feed the citation-confidence check. Details: [`docs/15_neural_retrieval_and_llm_upgrade.md`](docs/15_neural_retrieval_and_llm_upgrade.md).

**Answer quality:** `python -m scripts.evaluate_generation` checks key-fact accuracy, refusal on unanswerable questions, citation validity, and fallback rate with the configured LLM, and writes `docs/benchmarks/generation_eval.md`.

## How it works

```
Question ─► Query rewrite (conversation memory)
         ─► Hybrid retrieval: bge-small dense (FAISS) + BM25, score fusion
         ─► Cross-encoder scores the top 5 chunks (answerability)
         ─► Prompt with [Source: doc, page] tagged context ─► LLM (Groq / Gemini / Claude)
         ─► Citation check: every [Source: …] must match a retrieved chunk
             with confidence ≥ 0.7, otherwise "insufficient evidence"
         ─► Answer + citations + per-stage latency
```

- **Grounding is enforced in code, not only asked for in the prompt.** A fabricated or low-confidence citation replaces the whole answer with an "insufficient evidence" response.
- **Graceful degradation.** If the LLM provider rate-limits or fails, `FallbackLLM` retries with backoff, then answers extractively and labels the answer `fallback:`. With no network, embeddings fall back to TF-IDF. `/health` always reports what is actually running.
- **Access control.** API keys are scoped to document domains (RBAC), with rate limiting, PII masking and prompt-injection checks.
- **Swappable components** through environment variables: embedding model, retrieval mode, reranker, LLM provider ([`src/runtime.py`](src/runtime.py)).

## Quickstart

```bash
git clone https://github.com/dushyant0078/rag-enterprise-intelligence.git
cd rag-enterprise-intelligence
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env    # then put ONE free LLM key in .env, e.g. GROQ_API_KEY=...
python -m scripts.generate_sample_documents
python -m src.ingestion.cli --input documents/hr --domain hr   # repeat per folder in documents/

uvicorn api.main:app --port 8000          # terminal 1: http://localhost:8000/docs
streamlit run frontend/app.py             # terminal 2: http://localhost:8501
```

Free LLM keys: [Groq](https://console.groq.com) or [Google AI Studio (Gemini)](https://aistudio.google.com). Without a key the app still runs, answering extractively. The first start downloads the embedding and reranker models (~200 MB, cached afterwards).

Reproduce the numbers:

```bash
python -m scripts.benchmark_retrieval_beir     # retrieval, ~25 min on 2 CPU cores
python -m scripts.evaluate_generation          # answer quality with your LLM key
```

## Tech stack

**Retrieval:** FastEmbed / ONNX Runtime (bge-small-en-v1.5, MS MARCO MiniLM cross-encoder), FAISS, BM25
**LLMs:** Groq (gpt-oss-120b), Gemini, Claude, OpenAI, behind one interface with retry and fallback
**Backend:** Python, FastAPI, Pydantic · **Frontend:** Streamlit
**Evaluation:** BEIR, nDCG / Recall / MRR (TREC definitions), grounding and refusal checks
**Ops:** OpenTelemetry tracing, Prometheus metrics, Docker, Kubernetes manifests, GitHub Actions, CodeQL

## Testing

- **492 tests passing, 84% coverage** on the core install. Tests that need optional backends (Chroma, Qdrant, RAGAS, DeepEval, LangSmith) skip cleanly when those aren't installed.
- Model-dependent code is tested with lightweight fakes, so the suite runs offline. The real models are exercised by the benchmark scripts.

## Project structure

```
├── src/          core pipeline: ingestion, chunking, embeddings, retrieval, reranking,
│                 prompting, LLM backends, citations, memory, evaluation, monitoring, security
│   └── runtime.py   env-var component selection and fallbacks
├── api/          FastAPI backend
├── frontend/     Streamlit app
├── scripts/      benchmarks and evaluation (benchmark_retrieval_beir.py, evaluate_generation.py)
├── tests/        mirrors src/
├── docs/         design notes per subsystem; docs/benchmarks/ has the measured results
└── docker/, k8s/ deployment configs
```

## Known limitations

- The generation evaluation set is small (10 questions on the sample corpus). It checks behaviour (correct facts, refusals, valid citations), not statistical quality.
- Retrieval was benchmarked on one BEIR dataset. Other domains may behave differently; the script takes `--dataset nfcorpus`, `--dataset fiqa`, and others.
- Memory: the full default stack uses ~575 MB of RAM. Render's free plan (512 MB) runs it without the cross-encoder (`render.yaml`); hosts with ≥ 1 GB run everything. Measurements in [`docs/15`](docs/15_neural_retrieval_and_llm_upgrade.md#memory-footprint).
- The API runs as a single instance. Horizontal scaling needs shared session storage first ([`docs/12_docker_kubernetes_deployment.md`](docs/12_docker_kubernetes_deployment.md)).
- The throughput numbers in `reports/final_benchmark_report.md` were measured with the offline extractive answerer, before hosted LLMs were wired in. They describe API overhead, not end-to-end LLM latency.

## License

[MIT](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
