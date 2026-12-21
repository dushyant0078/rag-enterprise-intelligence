"""Public demo for a Hugging Face Gradio Space.

Runs the same pipeline as the FastAPI backend in-process: hybrid bge-small +
BM25 retrieval, cross-encoder grounding scores, the configured LLM (Groq via
the Space secret GROQ_API_KEY), and the citation validator that refuses
answers the documents don't support. The FastAPI app and its auth layer are
not exposed here: visitors can only ask questions about the bundled sample
corpus, so there is nothing to upload, change or delete.

On first start it generates and ingests the sample corpus (a few seconds) and
downloads the two ONNX models (~200 MB). Restarts reuse both.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # the pipeline uses repo-relative data/ paths
sys.path.insert(0, str(ROOT))
os.environ.setdefault("RAG_EMBEDDING_BACKEND", "auto")
os.environ.setdefault("RAG_RETRIEVAL_MODE", "hybrid")
os.environ.setdefault("RAG_RERANKER", "auto")

import gradio as gr  # noqa: E402

from src.ingestion.pipeline import IngestionPipeline  # noqa: E402
from src.memory.pipeline_factory import build_default_pipeline  # noqa: E402
from src.prompting.guardrails import INSUFFICIENT_EVIDENCE_PHRASE  # noqa: E402
from src.runtime import RuntimeConfig, describe  # noqa: E402

try:  # ZeroGPU Spaces refuse to start unless at least one @spaces.GPU function exists.
    import spaces

    @spaces.GPU(duration=5)
    def _zerogpu_placeholder() -> None:
        """Never called: every model here runs on CPU via ONNX Runtime."""

except ImportError:  # not on a ZeroGPU Space
    pass

REPO_URL = "https://github.com/dushyant0078/rag-enterprise-intelligence"
EXAMPLES = [
    "How many weeks of paid parental leave does an employee in their first year get?",
    "What is the enhanced due diligence threshold for international wire transfers?",
    "What notice period is needed to terminate the vendor agreement for convenience?",
    "Which metrics should be reported instead of accuracy for imbalanced classification?",
    "Who is the CEO of the company?",
]


def _prepare_corpus() -> None:
    processed = Path("data/processed")
    if any(processed.glob("*/*.json")):
        return
    from scripts.generate_sample_documents import main as generate_samples

    generate_samples()
    ingestion = IngestionPipeline()
    for domain_dir in sorted(Path("documents").iterdir()):
        if domain_dir.is_dir():
            ingestion.ingest_directory(domain_dir, domain_dir.name)


_prepare_corpus()
PIPELINE = build_default_pipeline()
_dense = getattr(PIPELINE.retriever, "dense_retriever", PIPELINE.retriever)
RUNTIME = describe(
    _dense.embedding_model,  # type: ignore[attr-defined]
    PIPELINE.llm,
    PIPELINE.reranker,
    RuntimeConfig.from_env().retrieval_mode,
)


def _sources_markdown(answer) -> str:
    if not answer.citations:
        return "_No citations._"
    rows = ["| Source | Page | Confidence | Excerpt |", "|---|---|---|---|"]
    for c in answer.citations:
        excerpt = (c.excerpt or "").replace("|", "\\|").replace("\n", " ")[:160]
        page = c.page_number if c.page_number is not None else "–"
        status = f"{c.confidence:.2f}" if not c.is_fabricated else "fabricated"
        rows.append(f"| `{c.doc_id}` | {page} | {status} | {excerpt} |")
    return "\n".join(rows)


def answer_question(question: str, session_id: str | None):
    question = (question or "").strip()
    if not question:
        return "", "", session_id
    if not session_id:
        session_id = PIPELINE.start_session(user_id="hf-space-visitor")
    result = PIPELINE.ask(session_id, question)

    refused = result.answer_text.strip() == INSUFFICIENT_EVIDENCE_PHRASE
    model = str(result.metadata.get("model", RUNTIME["llm_model"]))
    if refused:
        badge = "🛑 **Refused:** the documents don't support an answer."
    elif result.is_grounded:
        badge = f"✅ **Grounded** · confidence {result.confidence_score:.2f}"
    else:
        badge = "⚠️ Not grounded"
    if model.startswith("fallback:"):
        badge += " · answered by the extractive fallback (LLM unavailable)"
    answer_md = f"{result.answer_text}\n\n{badge} · model `{model}`"
    return answer_md, _sources_markdown(result), session_id


with gr.Blocks(title="RAG Enterprise Intelligence") as demo:
    gr.Markdown(
        "# 📚 RAG Enterprise Intelligence\n"
        "Ask about the sample enterprise documents (HR, banking, legal, insurance, technical, "
        "research, financial). Every answer is checked against its citations, and the app "
        "**refuses** when the documents don't contain the answer.\n\n"
        f"Hybrid retrieval (bge-small + BM25) scored nDCG@10 0.737 on BEIR SciFact, up from 0.211 "
        f"for the TF-IDF baseline. [Code, benchmarks and design notes]({REPO_URL})"
    )
    session = gr.State(None)
    with gr.Row():
        question = gr.Textbox(label="Question", placeholder=EXAMPLES[0], scale=5)
        ask = gr.Button("Ask", variant="primary", scale=1)
    answer = gr.Markdown(label="Answer")
    with gr.Accordion("Citations", open=True):
        sources = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=question)
    with gr.Accordion("What is running", open=False):
        gr.Markdown("\n".join(f"- **{k.replace('_', ' ')}:** `{v}`" for k, v in RUNTIME.items()))

    ask.click(answer_question, [question, session], [answer, sources, session])
    question.submit(answer_question, [question, session], [answer, sources, session])

if __name__ == "__main__":
    demo.launch()
