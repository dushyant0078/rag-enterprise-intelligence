"""FastEmbed backends, with the ONNX model replaced by a tiny fake so the
suite stays offline. The real models are exercised end-to-end by
scripts/benchmark_retrieval_beir.py (docs/benchmarks/)."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from src.retrieval.schemas import RetrievedChunk


class _FakeTextEmbedding:
    def __init__(self, model_name: str, cache_dir=None, threads=None) -> None:
        self.model_name = model_name
        self.query_calls: list[str] = []

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        return np.array([len(text), text.count("a") + 1.0, 1.0], dtype=np.float32)

    def embed(self, texts, **_):
        return (self._vec(t) for t in texts)

    def passage_embed(self, texts, **_):
        return (self._vec(t) for t in texts)

    def query_embed(self, query, **_):
        self.query_calls.append(query)
        return iter([self._vec("query: " + query)])


class _FakeCrossEncoder:
    def __init__(self, model_name: str, cache_dir=None, threads=None) -> None:
        self.model_name = model_name

    def rerank(self, query, documents, **_):
        # score = number of query words present in the document
        words = set(query.lower().split())
        return [float(len(words & set(d.lower().split()))) for d in documents]


@pytest.fixture()
def fake_fastembed(monkeypatch: pytest.MonkeyPatch) -> None:
    root = types.ModuleType("fastembed")
    root.TextEmbedding = _FakeTextEmbedding
    rerank_pkg = types.ModuleType("fastembed.rerank")
    ce_mod = types.ModuleType("fastembed.rerank.cross_encoder")
    ce_mod.TextCrossEncoder = _FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "fastembed", root)
    monkeypatch.setitem(sys.modules, "fastembed.rerank", rerank_pkg)
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", ce_mod)


def test_embedding_dimensions_and_normalization(fake_fastembed) -> None:
    from src.embeddings.fastembed_backend import FastEmbedEmbedding

    model = FastEmbedEmbedding("BAAI/bge-small-en-v1.5")
    assert model.dimensions == 3
    vectors = model.embed(["alpha", "banana"])
    assert vectors.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)
    assert model.embed([]).shape == (0, 3)


def test_embed_preserves_input_order_despite_length_sorting(fake_fastembed) -> None:
    from src.embeddings.fastembed_backend import FastEmbedEmbedding

    model = FastEmbedEmbedding()
    texts = ["a much longer passage of text", "short", "medium text"]
    batch = model.embed(texts)
    for i, text in enumerate(texts):
        np.testing.assert_allclose(batch[i], model.embed([text])[0], rtol=1e-6)


def test_query_side_uses_query_embedding(fake_fastembed) -> None:
    """BGE needs its query instruction prefix -- queries must go through
    query_embed(), not the passage path."""
    from src.embeddings.fastembed_backend import FastEmbedEmbedding

    model = FastEmbedEmbedding()
    vector = model.embed_query("what is aml")
    assert vector.shape == (3,)
    assert model._model.query_calls == ["what is aml"]


def test_dense_retriever_calls_embed_query(fake_fastembed, tmp_path) -> None:
    from src.embeddings.fastembed_backend import FastEmbedEmbedding
    from src.retrieval.dense import DenseRetriever
    from src.retrieval.vectorstore.faiss_store import FaissVectorStore
    from src.retrieval.vectorstore.schemas import VectorRecord

    model = FastEmbedEmbedding()
    texts = ["aaaa policy", "b"]
    vecs = model.embed(texts)
    store = FaissVectorStore(persist_dir=tmp_path, dimensions=3)
    store.upsert(
        [
            VectorRecord(id=f"c{i}", vector=v.tolist(), metadata={"text": t, "doc_id": f"d{i}"})
            for i, (t, v) in enumerate(zip(texts, vecs, strict=True))
        ]
    )
    DenseRetriever(model, store).retrieve("aml", top_k=1)
    assert model._model.query_calls == ["aml"]


def test_cross_encoder_reranks_and_annotates(fake_fastembed) -> None:
    from src.reranking.fastembed_cross_encoder import FastEmbedCrossEncoderReranker

    chunks = [
        RetrievedChunk(chunk_id="1", doc_id="d1", text="unrelated text", score=0.9),
        RetrievedChunk(chunk_id="2", doc_id="d2", text="wire transfer threshold", score=0.1),
    ]
    reranked = FastEmbedCrossEncoderReranker().rerank("wire transfer threshold", chunks, top_k=1)
    assert [c.chunk_id for c in reranked] == ["2"]
    assert reranked[0].metadata["pre_rerank_rank"] == 1
    assert reranked[0].source_retriever.endswith("ms-marco-MiniLM-L-6-v2")
    # probability scale for ResponseValidator's 0.7 threshold; raw logit preserved
    assert 0.0 < reranked[0].score < 1.0
    assert reranked[0].metadata["rerank_logit"] == 3.0
    assert FastEmbedCrossEncoderReranker().rerank("q", []) == []
