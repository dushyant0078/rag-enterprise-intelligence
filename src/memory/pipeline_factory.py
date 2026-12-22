"""Builds a ConversationalRAGPipeline from the currently-ingested corpus
(data/processed/) -- the "load corpus, chunk, embed, index, wire up a
retriever" sequence that scripts/build_index_and_compare_retrieval.py,
compare_reranking.py, run_conversational_pipeline_demo.py, and
run_evaluation_framework.py (Milestones 5-8) each wrote independently.
The API layer (Milestone 9) is a fifth consumer of the same sequence --
past the point where copy-pasting it again is reasonable, so it's
consolidated here. The milestone scripts are left as they were written
(each is a snapshot of that milestone's own demo), not retrofitted.
"""

from __future__ import annotations

import glob
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from src.chunking.registry import get_chunker
from src.citations.response_validator import ResponseValidator
from src.embeddings.base import EmbeddingModel
from src.llm.base import BaseLLM
from src.memory.rag_pipeline import ConversationalRAGPipeline
from src.parsing.schemas import ParsedDocument
from src.prompting.registry import get_template
from src.retrieval.base import BaseRetriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.vectorstore.faiss_store import FaissVectorStore
from src.retrieval.vectorstore.schemas import VectorRecord
from src.runtime import (
    RuntimeConfig,
    build_embedding_model,
    build_llm,
    build_reranker,
    funnel_sizes,
    grounding_threshold,
)

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_INDEX_DIR = Path("data/embeddings/faiss_index")
DEFAULT_SVD_DIMENSIONS = 64


@dataclass
class IndexBundle:
    """Everything one index build produces. `records` are kept so a BM25
    index can be built over exactly the same chunks as the vector index."""

    store: FaissVectorStore
    embedding_model: EmbeddingModel
    records: list[VectorRecord]

    @property
    def chunk_count(self) -> int:
        return len(self.records)


def build_retriever(
    bundle: IndexBundle, mode: str | None = None, namespace: str = "all"
) -> BaseRetriever:
    """Dense-only, or hybrid dense + BM25 (min-max-normalized weighted fusion,
    see src/retrieval/hybrid.py). Hybrid is the default: dense embeddings
    catch paraphrases, BM25 catches exact identifiers (clause numbers, dollar
    thresholds, acronyms) that embeddings tend to blur."""
    mode = mode or RuntimeConfig.from_env().retrieval_mode
    dense = DenseRetriever(
        embedding_model=bundle.embedding_model, vector_store=bundle.store, namespace=namespace
    )
    if mode == "dense" or not bundle.records:
        return dense
    if mode != "hybrid":
        raise ValueError(f"Unknown retrieval mode '{mode}' (expected 'hybrid' or 'dense')")

    from src.retrieval.hybrid import HybridRetriever
    from src.retrieval.sparse_bm25 import BM25Retriever

    return HybridRetriever(dense_retriever=dense, sparse_retriever=BM25Retriever(bundle.records))


def load_processed_documents(processed_dir: Path) -> list[tuple[str, str, ParsedDocument]]:
    docs = []
    for f in sorted(glob.glob(str(processed_dir / "**" / "*.json"), recursive=True)):
        data = json.loads(Path(f).read_text())
        doc_id = Path(f).stem
        domain = doc_id.split("__")[0]
        docs.append((doc_id, domain, ParsedDocument(**data)))
    return docs


def build_index(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    chunking_strategy: str = "hybrid",
) -> tuple[FaissVectorStore, EmbeddingModel, int]:
    """Backwards-compatible wrapper around build_index_bundle()."""
    bundle = build_index_bundle(processed_dir, index_dir, chunking_strategy)
    return bundle.store, bundle.embedding_model, bundle.chunk_count


def build_index_bundle(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    chunking_strategy: str = "hybrid",
    embedding_model: EmbeddingModel | None = None,
) -> IndexBundle:
    """Returns an IndexBundle (vector store, embedding model, chunk records).
    The embedding backend comes from src/runtime.py unless one is passed in
    (benchmarks pass one explicitly to compare backends). Rebuilds the
    index from whatever is currently in processed_dir -- callers that need
    this to reflect newly-ingested documents should call this again (see
    the API's /reindex endpoint).

    Always a *full* rebuild, never incremental: TF-IDF's fitted vocabulary
    (and therefore its embedding dimensionality) can change, and a switched
    RAG_EMBEDDING_BACKEND changes dimensionality too, whenever the
    underlying document set changes, so any previously-persisted index at
    index_dir is cleared first. Loading it and upserting fresh-dimensioned
    vectors into it raised a FAISS dimension-mismatch assertion the first
    time this was actually exercised end-to-end (via the API's /reindex
    endpoint after an upload changed the corpus) -- caught by running it,
    not by unit tests against a static corpus that never saw a dimension
    change.
    """
    docs = load_processed_documents(processed_dir)
    if not docs:
        raise FileNotFoundError(
            f"No processed documents found under {processed_dir} -- ingest documents first."
        )

    if index_dir.exists():
        shutil.rmtree(index_dir)

    chunker = get_chunker(chunking_strategy)
    chunks = []
    for doc_id, domain, doc in docs:
        for c in chunker.chunk(doc, doc_id):
            chunks.append((c, domain))

    texts = [c.text for c, _ in chunks]
    model = embedding_model or build_embedding_model(texts)
    vectors = model.embed(texts)
    records = [
        VectorRecord(
            id=c.chunk_id,
            vector=vectors[i].tolist(),
            metadata={
                "text": c.text,
                "doc_id": c.doc_id,
                "domain": domain,
                "page_numbers": c.page_numbers,
                "is_table": c.is_table,
            },
        )
        for i, (c, domain) in enumerate(chunks)
    ]

    store = FaissVectorStore(persist_dir=index_dir, dimensions=model.dimensions)
    store.upsert(records, namespace="all")
    store.persist()
    return IndexBundle(store=store, embedding_model=model, records=records)


def build_default_pipeline(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    llm: BaseLLM | None = None,
    retrieval_top_k: int | None = None,
    rerank_top_k: int | None = None,
) -> ConversationalRAGPipeline:
    """Components come from src/runtime.py (env-var driven): with an LLM API
    key and network access this is the full neural pipeline; with neither it
    degrades to the fully offline TF-IDF + extractive configuration.
    """
    bundle = build_index_bundle(processed_dir, index_dir)
    reranker = build_reranker()
    default_retrieval_k, default_rerank_k = funnel_sizes(reranker)
    return ConversationalRAGPipeline(
        retriever=build_retriever(bundle),
        llm=llm or build_llm(),
        prompt_template=get_template("qa"),
        reranker=reranker,
        response_validator=ResponseValidator(min_confidence=grounding_threshold(reranker)),
        retrieval_top_k=retrieval_top_k or default_retrieval_k,
        rerank_top_k=rerank_top_k or default_rerank_k,
    )
