# Single-container public demo for a Hugging Face Docker Space: FastAPI backend
# (internal, port 8000) + Streamlit UI (public, port 7860) in one image.
#
# Why one container on HF Spaces: the free CPU tier has 16 GB RAM, enough for the full
# default stack (bge-small + BM25 hybrid + cross-encoder, ~575 MB), which Render's
# 512 MB free tier is not; and one URL with no separate API cold start.
#
# Models and the sample corpus are baked in at build time, so a visitor never waits
# for a ~200 MB model download.

FROM python:3.12-slim

# HF Spaces runs containers as uid 1000.
RUN useradd --uid 1000 --create-home appuser
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HOME=/home/appuser \
    # Pipeline: full neural default (see src/runtime.py)
    RAG_EMBEDDING_BACKEND=auto \
    RAG_RETRIEVAL_MODE=hybrid \
    RAG_RERANKER=auto \
    # Public, read-only, rate-limited demo key, pre-filled in the UI so visitors can
    # try the app without credentials. It cannot upload, reindex or run /evaluate.
    API_DEMO_KEY=public-demo-readonly \
    RAG_DEMO_API_KEY=public-demo-readonly \
    RAG_API_BASE_URL=http://127.0.0.1:8000

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY --chown=appuser:appuser . .

# Bake in: sample documents, their ingestion, and both ONNX models.
RUN python -m scripts.generate_sample_documents \
    && for d in documents/*/; do \
         python -m src.ingestion.cli --input "$d" --domain "$(basename "$d")"; \
       done \
    && python -c "from src.embeddings.fastembed_backend import FastEmbedEmbedding as E; \
from src.reranking.fastembed_cross_encoder import FastEmbedCrossEncoderReranker as R; \
E(); R(); print('models cached')" \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 7860
CMD ["bash", "deploy/huggingface/start.sh"]
