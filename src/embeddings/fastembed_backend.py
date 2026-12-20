"""Neural embedding backend via FastEmbed (ONNX Runtime, no PyTorch).

Why FastEmbed rather than sentence-transformers for the default neural path:
the same BGE / MiniLM weights run through ONNX Runtime in a ~60 MB install
instead of a multi-GB PyTorch install, which is what makes real semantic
embeddings fit on free-tier hosting (Render / Streamlit Community Cloud).
sentence_transformers_backend.py stays available for GPU machines.

BGE models are trained with an instruction prefix on the *query* side only,
so this backend implements `embed_query()` separately from `embed()` (which
embeds passages). Skipping the prefix measurably hurts retrieval quality.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np

from src.embeddings.base import EmbeddingModel, l2_normalize
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class FastEmbedEmbedding(EmbeddingModel):
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        *,
        batch_size: int = 32,
        normalize: bool = True,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ImportError(
                "fastembed is required for FastEmbedEmbedding (pip install fastembed)."
            ) from exc

        self.model_name = model_id
        self.batch_size = batch_size
        self.normalize = normalize
        # ONNX Runtime was observed running single-threaded unless told otherwise;
        # an explicit thread count was ~2x faster on a 2-core machine.
        self._model = TextEmbedding(
            model_name=model_id, cache_dir=cache_dir, threads=threads or os.cpu_count()
        )
        # Probe once to learn the dimensionality (cheap: one short string).
        self._dimensions = int(next(iter(self._model.embed(["dimension probe"]))).shape[0])
        logger.info("Loaded FastEmbed model %s (%d dims)", model_id, self._dimensions)

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _finish(self, vectors: list[np.ndarray]) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        return l2_normalize(arr) if self.normalize else arr

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dimensions), dtype=np.float32)
        # Embed in length order so each batch pads to similar lengths (~30% faster on
        # mixed-length corpora), then restore the caller's order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = list(
            self._model.passage_embed([texts[i] for i in order], batch_size=self.batch_size)
        )
        restored: list[np.ndarray] = [np.empty(0)] * len(texts)
        for position, original_index in enumerate(order):
            restored[original_index] = vectors[position]
        return self._finish(restored)

    def embed_query(self, text: str) -> np.ndarray:
        return self._finish(list(self._model.query_embed(text)))[0]
