"""Application state: every resource the API needs, built once at startup
(see main.py's lifespan context manager) and reused across requests --
rebuilding a TF-IDF model or FAISS index per-request would be both slow and
pointless. `AppState.reindex()` is the one operation that rebuilds it, for
the /reindex endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.citations.response_validator import ResponseValidator
from src.embeddings.base import EmbeddingModel
from src.evaluation.evaluator import RAGEvaluator
from src.ingestion.pipeline import IngestionPipeline
from src.llm.base import BaseLLM
from src.memory.conversation_manager import ConversationManager
from src.memory.pipeline_factory import (
    DEFAULT_INDEX_DIR,
    DEFAULT_PROCESSED_DIR,
    IndexBundle,
    build_index_bundle,
    build_retriever,
)
from src.memory.rag_pipeline import ConversationalRAGPipeline
from src.memory.session_memory import SessionMemoryStore
from src.monitoring.aggregator import MonitoringAggregator
from src.prompting.registry import get_template
from src.reranking.base import BaseReranker
from src.retrieval.base import BaseRetriever
from src.retrieval.vectorstore.faiss_store import FaissVectorStore
from src.runtime import (
    RuntimeConfig,
    build_embedding_model,
    build_llm,
    build_reranker,
    describe,
    funnel_sizes,
    grounding_threshold,
)
from src.security.api_auth import ApiKeyRegistry
from src.security.rate_limiter import TokenBucketRateLimiter


@dataclass
class AppState:
    processed_dir: Path
    index_dir: Path
    raw_upload_dir: Path
    metadata_dir: Path
    vector_store: FaissVectorStore
    embedding_model: EmbeddingModel
    llm: BaseLLM
    conversation_manager: ConversationManager
    rag_pipeline: ConversationalRAGPipeline
    evaluator: RAGEvaluator
    ingestion_pipeline: IngestionPipeline
    api_key_registry: ApiKeyRegistry
    rate_limiter: TokenBucketRateLimiter
    monitoring: MonitoringAggregator
    chunk_count: int
    domains: set[str] = field(default_factory=set)
    index_bundle: IndexBundle | None = None
    reranker: BaseReranker | None = None
    retrieval_mode: str = "hybrid"

    def retriever(self) -> BaseRetriever:
        if self.index_bundle is None:
            return build_retriever(
                IndexBundle(self.vector_store, self.embedding_model, []), mode="dense"
            )
        return build_retriever(self.index_bundle, mode=self.retrieval_mode)

    def runtime_description(self) -> dict[str, str]:
        return describe(self.embedding_model, self.llm, self.reranker, self.retrieval_mode)

    def reindex(self, domain_filter: str | None = None) -> int:
        """Rebuild the chunk index from data/processed/ -- called after
        /upload (which only ingests; indexing is a separate, explicit step,
        since re-embedding the whole corpus per upload would be wasteful at
        any real scale). `domain_filter` is accepted for API-shape
        consistency; the underlying index rebuild is always whole-corpus in
        this implementation (see docs/09_fastapi_backend.md for why a true
        per-domain incremental reindex is a documented extension, not built
        here).
        """
        # Pretrained embedding models are reused (they are corpus-independent);
        # TF-IDF is refit, since its vocabulary depends on the corpus.
        is_tfidf = self.embedding_model.model_name.startswith("tfidf")
        reuse = None if is_tfidf else self.embedding_model
        bundle = build_index_bundle(self.processed_dir, self.index_dir, embedding_model=reuse)
        self.index_bundle = bundle
        self.vector_store = bundle.store
        self.embedding_model = bundle.embedding_model
        self.chunk_count = count = bundle.chunk_count

        new_retriever = self.retriever()
        self.rag_pipeline.retriever = new_retriever
        return count


def build_app_state(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    raw_upload_dir: Path = Path("data/raw/api_uploads"),
    metadata_dir: Path = Path("data/metadata"),
    feedback_dir: Path = Path("data/feedback"),
    llm: BaseLLM | None = None,
) -> AppState:
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw_upload_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    config = RuntimeConfig.from_env()
    resolved_llm = llm or build_llm(config)
    reranker = build_reranker(config)

    try:
        bundle = build_index_bundle(processed_dir, index_dir)
        domains = {p.parent.name for p in processed_dir.glob("*/*.json")}
    except FileNotFoundError:
        # No documents ingested yet -- start with an empty, valid index rather than failing
        # app startup; /upload + /reindex populate it, and every read endpoint handles an
        # empty corpus gracefully (empty search results, "insufficient evidence" answers).
        model = build_embedding_model(["placeholder document for an empty index"], config)
        store = FaissVectorStore(persist_dir=index_dir, dimensions=model.dimensions)
        bundle = IndexBundle(store=store, embedding_model=model, records=[])
        domains = set()

    retriever = build_retriever(bundle, mode=config.retrieval_mode)
    retrieval_top_k, rerank_top_k = funnel_sizes(reranker)
    conversation_manager = ConversationManager(session_store=SessionMemoryStore(), llm=resolved_llm)
    rag_pipeline = ConversationalRAGPipeline(
        retriever=retriever,
        llm=resolved_llm,
        prompt_template=get_template("qa"),
        reranker=reranker,
        conversation_manager=conversation_manager,
        response_validator=ResponseValidator(min_confidence=grounding_threshold(reranker)),
        retrieval_top_k=retrieval_top_k,
        rerank_top_k=rerank_top_k,
    )

    return AppState(
        processed_dir=processed_dir,
        index_dir=index_dir,
        raw_upload_dir=raw_upload_dir,
        metadata_dir=metadata_dir,
        vector_store=bundle.store,
        embedding_model=bundle.embedding_model,
        llm=resolved_llm,
        conversation_manager=conversation_manager,
        rag_pipeline=rag_pipeline,
        evaluator=RAGEvaluator(rag_pipeline, k=5),
        ingestion_pipeline=IngestionPipeline(
            processed_dir=processed_dir, metadata_dir=metadata_dir
        ),
        api_key_registry=ApiKeyRegistry.with_demo_keys(),
        rate_limiter=TokenBucketRateLimiter(capacity=60, refill_per_second=1.0),
        monitoring=MonitoringAggregator(feedback_dir=feedback_dir),
        chunk_count=bundle.chunk_count,
        domains=domains,
        index_bundle=bundle,
        reranker=reranker,
        retrieval_mode=config.retrieval_mode,
    )
