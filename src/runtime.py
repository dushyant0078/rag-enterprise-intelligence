"""Runtime component selection from environment variables.

One place decides which embedding model, retrieval mode, reranker, and LLM
the running app uses, so the API, the scripts, and the benchmarks all agree.

Variables (defaults in brackets):

    RAG_EMBEDDING_BACKEND  auto | fastembed | sentence_transformers | tfidf   [auto]
    RAG_EMBEDDING_MODEL    FastEmbed / sentence-transformers id   [BAAI/bge-small-en-v1.5]
    RAG_RETRIEVAL_MODE     hybrid (dense + BM25) | dense                       [hybrid]
    RAG_RERANKER           auto | cross_encoder | lexical | none               [auto]
    RAG_RERANKER_MODEL     FastEmbed cross-encoder id     [Xenova/ms-marco-MiniLM-L-6-v2]
    RAG_LLM_BACKEND        auto | groq | gemini | claude | openai | deterministic  [auto]
    RAG_LLM_MODEL          provider model id                [DEFAULT_LLM_MODELS below]

"auto" means: use the real neural / hosted component when it can be loaded
(model downloadable, API key present), otherwise degrade to the offline one
(TF-IDF, lexical reranker, extractive DeterministicTestLLM) and log a
warning. What actually got loaded is reported by `describe()` and surfaced
at the API's /health and /model-info endpoints, so a degraded deployment is
never mistaken for the real thing.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from src.embeddings.base import EmbeddingModel
from src.llm.base import BaseLLM
from src.reranking.base import BaseReranker
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
DEFAULT_TFIDF_SVD_DIMENSIONS = 64

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Hosted model ids get retired (Groq shut down llama-3.3-70b-versatile on 2026-08-16;
# gemini-2.5-flash shuts down 2026-10-16). Override with RAG_LLM_MODEL without a code change.
DEFAULT_LLM_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-3.5-flash",
    "claude": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",
}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip().lower() or default


@dataclass(frozen=True)
class RuntimeConfig:
    embedding_backend: str
    embedding_model: str
    retrieval_mode: str
    reranker: str
    reranker_model: str
    llm_backend: str
    llm_model: str | None

    @classmethod
    def from_env(cls) -> RuntimeConfig:
        return cls(
            embedding_backend=_env("RAG_EMBEDDING_BACKEND", "auto"),
            embedding_model=os.environ.get("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            retrieval_mode=_env("RAG_RETRIEVAL_MODE", "hybrid"),
            reranker=_env("RAG_RERANKER", "auto"),
            reranker_model=os.environ.get("RAG_RERANKER_MODEL", DEFAULT_RERANKER_MODEL),
            llm_backend=_env("RAG_LLM_BACKEND", "auto"),
            llm_model=os.environ.get("RAG_LLM_MODEL") or None,
        )


# --------------------------------------------------------------------------- embeddings


@lru_cache(maxsize=4)
def _load_pretrained_embedding(backend: str, model_id: str) -> EmbeddingModel:
    """Pretrained models are corpus-independent, so they are loaded once per
    process and reused across /reindex calls (unlike TF-IDF, which must be
    refit whenever the corpus changes)."""
    if backend == "fastembed":
        from src.embeddings.fastembed_backend import FastEmbedEmbedding

        return FastEmbedEmbedding(model_id)
    if backend == "sentence_transformers":
        from src.embeddings.sentence_transformers_backend import SentenceTransformerEmbedding

        return SentenceTransformerEmbedding(model_id)
    raise ValueError(f"Unknown pretrained embedding backend '{backend}'")


def build_embedding_model(
    corpus: Sequence[str], config: RuntimeConfig | None = None
) -> EmbeddingModel:
    """Return a ready-to-use embedding model. `corpus` is only used by the
    TF-IDF backend, which is fit on it."""
    cfg = config or RuntimeConfig.from_env()
    backend = cfg.embedding_backend

    if backend in ("auto", "fastembed", "sentence_transformers"):
        pretrained = "fastembed" if backend == "auto" else backend
        try:
            return _load_pretrained_embedding(pretrained, cfg.embedding_model)
        except Exception as exc:  # noqa: BLE001
            if backend != "auto":
                raise
            logger.warning(
                "Neural embedding model %s unavailable (%s) -- falling back to offline TF-IDF.",
                cfg.embedding_model,
                exc,
            )
    elif backend != "tfidf":
        raise ValueError(f"Unknown RAG_EMBEDDING_BACKEND '{backend}'")

    from src.embeddings.tfidf_backend import TfidfEmbedding

    return TfidfEmbedding(svd_dimensions=DEFAULT_TFIDF_SVD_DIMENSIONS).fit(list(corpus))


# --------------------------------------------------------------------------- reranker


@lru_cache(maxsize=2)
def _load_cross_encoder(model_id: str) -> BaseReranker:
    from src.reranking.fastembed_cross_encoder import FastEmbedCrossEncoderReranker

    return FastEmbedCrossEncoderReranker(model_id)


def build_reranker(config: RuntimeConfig | None = None) -> BaseReranker | None:
    cfg = config or RuntimeConfig.from_env()
    if cfg.reranker == "none":
        return None
    if cfg.reranker in ("auto", "cross_encoder"):
        try:
            return _load_cross_encoder(cfg.reranker_model)
        except Exception as exc:  # noqa: BLE001
            if cfg.reranker != "auto":
                raise
            logger.warning(
                "Cross-encoder %s unavailable (%s) -- falling back to lexical reranker.",
                cfg.reranker_model,
                exc,
            )
    elif cfg.reranker != "lexical":
        raise ValueError(f"Unknown RAG_RERANKER '{cfg.reranker}'")

    from src.reranking.lexical_overlap import LexicalOverlapReranker

    return LexicalOverlapReranker()


# Citation-confidence threshold when confidences are cross-encoder probabilities.
# Calibrated on 50 held-out CUAD contracts (scripts/calibrate_grounding_threshold.py,
# docs/benchmarks/grounding_calibration.md): the Youden-optimal point is 0.0857. The
# 0.7 used for lexical scores would reject ~70% of answerable contract questions,
# because the web-trained MS MARCO cross-encoder scores legal clauses low (median
# ~0.25). The LLM's own refusal is the primary check; this is a backstop.
DEFAULT_CROSS_ENCODER_THRESHOLD = 0.085


def grounding_threshold(reranker: BaseReranker | None) -> float:
    """min_confidence for ResponseValidator, matched to the reranker's score scale.
    RAG_MIN_CITATION_CONFIDENCE overrides it."""
    override = os.environ.get("RAG_MIN_CITATION_CONFIDENCE")
    if override:
        return float(override)
    if reranker is not None and reranker.reranker_name != "lexical_overlap":
        return DEFAULT_CROSS_ENCODER_THRESHOLD
    from src.citations.response_validator import DEFAULT_MIN_CONFIDENCE

    return DEFAULT_MIN_CONFIDENCE


def funnel_sizes(reranker: BaseReranker | None) -> tuple[int, int]:
    """(retrieval_top_k, rerank_top_k) for the conversational pipeline.

    With the cross-encoder, both are 5: the reranker scores exactly the chunks
    hybrid retrieval selected and does *not* pull in different ones. On BEIR
    SciFact (docs/benchmarks/scifact_retrieval.md) letting the MS MARCO
    cross-encoder re-select from a wider pool lowered nDCG@10 (0.737 -> 0.703)
    and cost ~2.7 s/query on CPU, but its sigmoid scores are an excellent
    answerability signal (relevant chunks ~0.9-1.0, chunks for unanswerable
    questions ~0.0), which is what ResponseValidator's 0.7 citation-confidence
    threshold needs. Hybrid scores are min-max normalized per query, so they
    rank well but are not calibrated enough to gate answers on.
    """
    if reranker is not None and reranker.reranker_name != "lexical_overlap":
        return 5, 5
    return 5, 3


# --------------------------------------------------------------------------- LLM


def _detect_llm_backend() -> str:
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "claude"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "deterministic"


def _build_hosted_llm(backend: str, model: str) -> BaseLLM:
    if backend == "groq":
        from src.llm.openai_compatible_llm import OpenAICompatibleLLM

        # gpt-oss models reason before answering, and reasoning tokens count against
        # max_tokens; "low" effort keeps grounded QA answers fast and within budget.
        extra = {"reasoning_effort": "low"} if "gpt-oss" in model else None
        return OpenAICompatibleLLM(
            model=model,
            base_url=GROQ_BASE_URL,
            api_key=os.environ.get("GROQ_API_KEY"),
            extra_body=extra,
        )
    if backend == "gemini":
        from src.llm.gemini_llm import GeminiLLM

        return GeminiLLM(
            model=model,
            api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
        )
    if backend == "claude":
        from src.llm.claude_llm import ClaudeLLM

        return ClaudeLLM(model=model)
    if backend == "openai":
        from src.llm.openai_llm import OpenAILLM

        return OpenAILLM(model=model)
    raise ValueError(f"Unknown RAG_LLM_BACKEND '{backend}'")


def build_llm(config: RuntimeConfig | None = None) -> BaseLLM:
    """Hosted LLMs are wrapped in FallbackLLM, so a rate-limited free tier
    degrades to the extractive answerer (visibly marked "fallback:") instead
    of returning HTTP 500."""
    from src.llm.deterministic_test_llm import DeterministicTestLLM

    cfg = config or RuntimeConfig.from_env()
    backend = _detect_llm_backend() if cfg.llm_backend == "auto" else cfg.llm_backend

    if backend == "deterministic":
        if cfg.llm_backend == "auto":
            logger.warning(
                "No LLM API key found (GROQ_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY / "
                "OPENAI_API_KEY) -- answers will come from the offline extractive fallback."
            )
        return DeterministicTestLLM()

    model = cfg.llm_model or DEFAULT_LLM_MODELS[backend]
    from src.llm.fallback import FallbackLLM

    return FallbackLLM(_build_hosted_llm(backend, model), DeterministicTestLLM())


def describe(
    embedding_model: EmbeddingModel,
    llm: BaseLLM,
    reranker: BaseReranker | None,
    retrieval_mode: str,
) -> dict[str, str]:
    """What is *actually* running (after any auto-fallback), for /health and
    /model-info."""
    from src.llm.deterministic_test_llm import DeterministicTestLLM

    return {
        "embedding_model": embedding_model.model_name,
        "embedding_type": (
            "lexical (tf-idf)" if embedding_model.model_name.startswith("tfidf") else "neural"
        ),
        "retrieval_mode": retrieval_mode,
        "reranker": reranker.reranker_name if reranker else "none",
        "llm_model": llm.model_name,
        "llm_type": (
            "offline extractive fallback"
            if isinstance(llm, DeterministicTestLLM)
            else "hosted LLM (with extractive fallback on errors)"
        ),
    }
