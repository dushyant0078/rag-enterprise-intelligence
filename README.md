# RAG Enterprise Intelligence

[![CI](https://github.com/dushyant0078/rag-enterprise-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/dushyant0078/rag-enterprise-intelligence/actions/workflows/ci.yml)
[![CodeQL](https://github.com/dushyant0078/rag-enterprise-intelligence/actions/workflows/codeql.yml/badge.svg)](https://github.com/dushyant0078/rag-enterprise-intelligence/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A Retrieval-Augmented Generation (RAG) system for answering questions over enterprise documents (PDFs, contracts, policies, spreadsheets, scanned pages) with **cited, validated answers, and an explicit refusal when the documents don't contain the answer.**

It runs hybrid neural + keyword retrieval, generates answers with a hosted LLM (Groq, Gemini or Claude), and checks every citation before showing the answer. Retrieval quality is measured on a **public benchmark with human relevance labels**, not on a hand-made demo set.

## Results

**Retrieval, nDCG@10 on three public [BEIR](docs/benchmarks/README.md) datasets** (human relevance labels, CPU only):

| Configuration | SciFact | NFCorpus | ArguAna |
|---|---|---|---|
| TF-IDF + SVD (previous version) | 0.211 | 0.137 | 0.306 |
| BM25 | 0.652 | 0.306 | 0.387 |
| Dense: bge-small-en-v1.5 (ONNX) | 0.721 | 0.341 | **0.594** |
| **Hybrid: dense + BM25 (default)** | **0.737** | **0.355** | 0.590 |
| Hybrid + cross-encoder rerank of top 30 | 0.703 | 0.359 | – |

- Replacing the original TF-IDF embeddings with hybrid neural retrieval improved all three datasets: **3.5× on SciFact, 2.6× on NFCorpus, 1.9× on ArguAna**.
- The dense row matches the published bge-small scores on all three datasets (≈ 0.71 / 0.34 / 0.60), which checks that the harness measures correctly.
- Hybrid wins on two datasets and ties dense on ArguAna, whose queries are whole paragraphs and where keyword matching adds little.
- **The reranker result changed the design.** The MS MARCO cross-encoder lowered SciFact by 0.034, raised NFCorpus by only 0.004, and cost about 2.7–2.9 s/query. So the app uses it only to score the 5 chunks hybrid retrieval already picked, and those scores feed the citation-confidence check. Details: [`docs/15_neural_retrieval_and_llm_upgrade.md`](docs/15_neural_retrieval_and_llm_upgrade.md).

**Retrieval on real company documents: [CUAD](docs/benchmarks/cuad_retrieval.md)** (100 commercial contracts, 421 clause questions with lawyer-labelled answers; retrieval within each contract):

| Configuration | Recall@1 | Recall@5 | MRR@10 |
|---|---|---|---|
| TF-IDF + SVD (previous version) | 0.511 | 0.774 | 0.626 |
| BM25 | 0.473 | 0.781 | 0.607 |
| Dense: bge-small-en-v1.5 | 0.544 | 0.827 | 0.662 |
| **Hybrid (default)** | **0.615** | **0.881** | **0.724** |
| Hybrid + cross-encoder rerank of top 30 | 0.753 | 0.907 | 0.821 |

Hybrid beats each single retriever on contracts too. Unlike on SciFact, the cross-encoder *helps* ranking here (+0.14 Recall@1), at ~0.7 s/query on CPU. It is available but not on by default, because the 5 chunks given to the LLM already contain the clause 88% of the time.

**Calibrating the refusal gate on held-out contracts.** The validator refuses answers whose cited chunks score below a threshold. The original 0.7 suited the sample corpus, but on contracts the web-trained cross-encoder scores real clauses low (median 0.25; *Governing Law* 0.03), so 0.7 would refuse about 70% of answerable questions. The threshold was re-fit on 50 contracts that the evaluation never uses ([calibration](docs/benchmarks/grounding_calibration.md)): Youden-optimal **0.085**. The separation is weak (ROC AUC 0.65), so the LLM's own "not in the documents" judgement is the primary check and the threshold is a backstop.

**Answer quality with a real LLM** (Groq `gpt-oss-120b`, sample enterprise corpus, [results](docs/benchmarks/generation_eval.md)):

| Answer accuracy (7 answerable) | Correct refusals (3 unanswerable) | Grounded with valid citations | Fabricated citations | Median latency |
|---|---|---|---|---|
| 100% | 100% | 100% | 0 | 516 ms |

The first run scored 71%, and both failures turned out to be bugs rather than model errors. The sample HR PDF was being generated with text running off the page, so the answer was never indexed and the LLM *correctly refused*. The answer checker also missed a correct answer written with a Unicode hyphen. Both are fixed with regression tests. With only 10 questions, this set checks behaviour, not statistical quality. That is what the CUAD evaluation below is for.

**Answer quality at scale on contracts: [CUAD generation evaluation](docs/benchmarks/cuad_generation.md)** covers 150 questions (80 where the clause is present, 70 where it is absent) on 50 held-out contracts, with confidence intervals. The generator is Groq `gpt-oss-120b`, and a different model (`gpt-oss-20b`) acts as judge against the lawyers' labels. It reports correct-answer rate, correct-refusal rate, citation accuracy, and a sweep over refusal thresholds. Groq's free plan allows about 100 requests/day per model, so a scheduled workflow runs it in daily batches and commits progress until it is complete.

**Live demo:** [huggingface.co/spaces/007dushyant/rag-enterprise-intelligence](https://huggingface.co/spaces/007dushyant/rag-enterprise-intelligence). A Gradio Space runs the full pipeline with Groq, so anyone can ask questions and see citations and refusals ([`docs/16_public_demo_deployment.md`](docs/16_public_demo_deployment.md)).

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
python -m scripts.benchmark_retrieval_beir                      # SciFact, ~25 min on 2 CPU cores
python -m scripts.benchmark_retrieval_beir --dataset nfcorpus
python -m scripts.benchmark_retrieval_beir --dataset arguana --no-rerank
python -m scripts.evaluate_generation          # answer quality with your LLM key
```

## Tech stack

**Retrieval:** FastEmbed / ONNX Runtime (bge-small-en-v1.5, MS MARCO MiniLM cross-encoder), FAISS, BM25
**LLMs:** Groq (gpt-oss-120b), Gemini, Claude, OpenAI, behind one interface with retry and fallback
**Backend:** Python, FastAPI, Pydantic · **Frontend:** Streamlit
**Evaluation:** BEIR, nDCG / Recall / MRR (TREC definitions), grounding and refusal checks
**Ops:** OpenTelemetry tracing, Prometheus metrics, Docker, Kubernetes manifests, GitHub Actions, CodeQL

## Testing

- **495 tests passing, 84% coverage** on the core install. Tests that need optional backends (Chroma, Qdrant, RAGAS, DeepEval, LangSmith) skip cleanly when those aren't installed.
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

- Answer correctness on CUAD is graded by an LLM judge against lawyer-labelled clause text. Judges make mistakes; every verdict and its one-line reason is stored in `docs/benchmarks/cuad_generation_records.jsonl` for inspection.
- On contracts, the cross-encoder separates "clause present" from "clause absent" only weakly (AUC 0.65), so the refusal gate depends mainly on the LLM. A reranker trained on legal text would likely do better.
- CUAD questions ask about one contract at a time. Questions spanning many documents ("which of our vendors allow assignment?") are not evaluated.
- Memory: the full default stack uses ~575 MB of RAM. The Hugging Face Space runs everything; Render's free plan (512 MB) runs the API without the cross-encoder (`render.yaml`). Measurements in [`docs/15`](docs/15_neural_retrieval_and_llm_upgrade.md#memory-footprint).
- The API runs as a single instance. Horizontal scaling needs shared session storage first ([`docs/12_docker_kubernetes_deployment.md`](docs/12_docker_kubernetes_deployment.md)).
- The throughput numbers in `reports/final_benchmark_report.md` were measured with the offline extractive answerer, before hosted LLMs were wired in. They describe API overhead, not end-to-end LLM latency.

## License

[MIT](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
