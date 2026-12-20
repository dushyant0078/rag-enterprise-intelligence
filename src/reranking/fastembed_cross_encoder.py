"""Cross-encoder reranking via FastEmbed (ONNX Runtime, no PyTorch).

A cross-encoder scores each (query, passage) pair jointly, which is far more
accurate than comparing two independently computed embeddings, but too slow
to run over a whole corpus. So it runs only on the retriever's top
candidates (retrieve wide, rerank narrow). Same ONNX rationale as
src/embeddings/fastembed_backend.py; cross_encoder_reranker.py keeps the
sentence-transformers version for GPU machines.

Scores are returned as probabilities (sigmoid of the model's logit), not raw
logits. Downstream, ResponseValidator compares citation confidence against
a fixed threshold (0.7), so reranker scores must be on a 0-1 scale: an
MS MARCO cross-encoder's raw logits range roughly from -12 to +10, which
would make that threshold meaningless. The raw logit is kept in
chunk.metadata["rerank_logit"].
"""

from __future__ import annotations

import math
import os

from src.reranking.base import BaseReranker
from src.retrieval.schemas import RetrievedChunk

DEFAULT_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class FastEmbedCrossEncoderReranker(BaseReranker):
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:
            raise ImportError(
                "fastembed is required for FastEmbedCrossEncoderReranker (pip install fastembed)."
            ) from exc

        self.reranker_name = model_id
        self._model = TextCrossEncoder(
            model_name=model_id, cache_dir=cache_dir, threads=threads or os.cpu_count()
        )

    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int | None = None
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        logits = [float(s) for s in self._model.rerank(query, [c.text for c in chunks])]
        reranked = []
        for rank, (chunk, logit) in enumerate(zip(chunks, logits, strict=True)):
            annotated = self._annotate(chunk, _sigmoid(logit), rank)
            annotated.metadata["rerank_logit"] = logit
            reranked.append(annotated)
        reranked.sort(key=lambda c: -c.score)
        return reranked[:top_k] if top_k is not None else reranked


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)
