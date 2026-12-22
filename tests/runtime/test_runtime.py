"""src/runtime.py: env-var component selection and its auto-fallbacks.

Model loading is monkeypatched -- these tests check the *selection logic*
(what gets chosen, when it falls back, that explicit choices fail loudly)
without downloading weights or calling hosted APIs.
"""

from __future__ import annotations

import pytest

from src import runtime
from src.embeddings.tfidf_backend import TfidfEmbedding
from src.llm.deterministic_test_llm import DeterministicTestLLM
from src.llm.fallback import FallbackLLM
from src.reranking.lexical_overlap import LexicalOverlapReranker
from src.runtime import RuntimeConfig

_KEY_VARS = (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
)


def _cfg(**overrides: str) -> RuntimeConfig:
    base = {
        "embedding_backend": "auto",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "retrieval_mode": "hybrid",
        "reranker": "auto",
        "reranker_model": "Xenova/ms-marco-MiniLM-L-6-v2",
        "llm_backend": "auto",
        "llm_model": None,
    }
    base.update(overrides)
    return RuntimeConfig(**base)


@pytest.fixture(autouse=True)
def _clear_caches_and_keys(monkeypatch: pytest.MonkeyPatch):
    cached = (runtime._load_pretrained_embedding, runtime._load_cross_encoder)
    for var in _KEY_VARS:
        monkeypatch.delenv(var, raising=False)
    for fn in cached:
        fn.cache_clear()
    yield
    for fn in cached:
        fn.cache_clear()


def _boom(*_args, **_kwargs):
    raise RuntimeError("model download blocked")


# --------------------------------------------------------------------------- config


def test_from_env_reads_and_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDING_BACKEND", " FastEmbed ")
    monkeypatch.setenv("RAG_LLM_BACKEND", "groq")
    monkeypatch.setenv("RAG_LLM_MODEL", "llama-3.1-8b-instant")
    cfg = RuntimeConfig.from_env()
    assert cfg.embedding_backend == "fastembed"
    assert cfg.llm_backend == "groq"
    assert cfg.llm_model == "llama-3.1-8b-instant"


# --------------------------------------------------------------------------- embeddings


def test_tfidf_backend_is_fit_on_corpus() -> None:
    model = runtime.build_embedding_model(
        ["alpha beta gamma", "beta gamma delta", "gamma delta epsilon"],
        _cfg(embedding_backend="tfidf"),
    )
    assert isinstance(model, TfidfEmbedding)
    assert model.embed(["beta"]).shape[0] == 1


def test_auto_embedding_falls_back_to_tfidf_when_model_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime, "_load_pretrained_embedding", _boom)
    model = runtime.build_embedding_model(["one doc here", "another doc there"], _cfg())
    assert isinstance(model, TfidfEmbedding)


def test_explicit_neural_embedding_does_not_silently_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime, "_load_pretrained_embedding", _boom)
    with pytest.raises(RuntimeError, match="download blocked"):
        runtime.build_embedding_model(["x y"], _cfg(embedding_backend="fastembed"))


def test_unknown_embedding_backend_rejected() -> None:
    with pytest.raises(ValueError, match="RAG_EMBEDDING_BACKEND"):
        runtime.build_embedding_model(["x"], _cfg(embedding_backend="word2vec"))


# --------------------------------------------------------------------------- reranker


def test_reranker_none_and_lexical() -> None:
    assert runtime.build_reranker(_cfg(reranker="none")) is None
    assert isinstance(runtime.build_reranker(_cfg(reranker="lexical")), LexicalOverlapReranker)


def test_auto_reranker_falls_back_to_lexical(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "_load_cross_encoder", _boom)
    assert isinstance(runtime.build_reranker(_cfg()), LexicalOverlapReranker)


def test_explicit_cross_encoder_failure_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "_load_cross_encoder", _boom)
    with pytest.raises(RuntimeError):
        runtime.build_reranker(_cfg(reranker="cross_encoder"))


# --------------------------------------------------------------------------- LLM


def test_no_api_key_means_offline_extractive_llm() -> None:
    assert isinstance(runtime.build_llm(_cfg()), DeterministicTestLLM)


@pytest.mark.parametrize(
    ("env_var", "expected_backend"),
    [
        ("GROQ_API_KEY", "groq"),
        ("GEMINI_API_KEY", "gemini"),
        ("GOOGLE_API_KEY", "gemini"),
        ("ANTHROPIC_API_KEY", "claude"),
        ("OPENAI_API_KEY", "openai"),
    ],
)
def test_auto_llm_detects_provider_from_api_key(
    monkeypatch: pytest.MonkeyPatch, env_var: str, expected_backend: str
) -> None:
    monkeypatch.setenv(env_var, "test-key")
    assert runtime._detect_llm_backend() == expected_backend


def test_groq_priority_when_several_keys_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert runtime._detect_llm_backend() == "groq"


def test_hosted_llm_is_wrapped_with_extractive_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    llm = runtime.build_llm(_cfg())
    assert isinstance(llm, FallbackLLM)
    assert llm.model_name == runtime.DEFAULT_LLM_MODELS["groq"]
    assert llm.primary.base_url == runtime.GROQ_BASE_URL
    assert isinstance(llm.fallback, DeterministicTestLLM)


def test_llm_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    llm = runtime.build_llm(_cfg(llm_model="llama-3.1-8b-instant"))
    assert llm.model_name == "llama-3.1-8b-instant"


def test_describe_reports_degraded_components() -> None:
    model = TfidfEmbedding(svd_dimensions=None).fit(["parental leave", "wire transfer"])
    info = runtime.describe(model, DeterministicTestLLM(), LexicalOverlapReranker(), "dense")
    assert info["embedding_type"] == "lexical (tf-idf)"
    assert info["llm_type"] == "offline extractive fallback"
    assert info["reranker"] == "lexical_overlap"
    assert info["retrieval_mode"] == "dense"


def test_funnel_sizes_cross_encoder_scores_without_reselecting() -> None:
    """Cross-encoder only re-scores hybrid's own selection (see funnel_sizes docstring)."""

    class _CE(LexicalOverlapReranker):
        reranker_name = "Xenova/ms-marco-MiniLM-L-6-v2"

    assert runtime.funnel_sizes(_CE()) == (5, 5)
    assert runtime.funnel_sizes(LexicalOverlapReranker()) == (5, 3)
    assert runtime.funnel_sizes(None) == (5, 3)


def test_grounding_threshold_matches_score_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    class _CE(LexicalOverlapReranker):
        reranker_name = "Xenova/ms-marco-MiniLM-L-6-v2"

    monkeypatch.delenv("RAG_MIN_CITATION_CONFIDENCE", raising=False)
    assert runtime.grounding_threshold(_CE()) == runtime.DEFAULT_CROSS_ENCODER_THRESHOLD
    assert runtime.grounding_threshold(LexicalOverlapReranker()) == 0.7
    assert runtime.grounding_threshold(None) == 0.7
    monkeypatch.setenv("RAG_MIN_CITATION_CONFIDENCE", "0.2")
    assert runtime.grounding_threshold(_CE()) == 0.2
