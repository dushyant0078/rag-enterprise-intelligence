from __future__ import annotations

from fastapi import APIRouter, Depends, Response
from fastapi.requests import Request

from api.dependencies import get_state, require_api_key
from api.schemas import HealthResponse, ModelInfoResponse, RootResponse
from api.state import AppState

router = APIRouter(tags=["system"])


@router.get("/", response_model=RootResponse)
def root() -> RootResponse:
    return RootResponse(
        name="RAG Enterprise Intelligence API",
        version="0.1.0",
        docs_url="/docs",
        metadata={"architecture": "see docs/02_architecture.md"},
    )


@router.get("/health", response_model=HealthResponse)
def health(state: AppState = Depends(get_state)) -> HealthResponse:
    runtime = state.runtime_description()
    components = {
        "vector_store": "ok" if state.chunk_count > 0 else "empty (no documents ingested yet)",
        "llm": state.llm.model_name,
        "llm_type": runtime["llm_type"],
        "embedding_model": runtime["embedding_model"],
        "retrieval_mode": runtime["retrieval_mode"],
        "reranker": runtime["reranker"],
        "ingestion_pipeline": "ok",
    }
    overall = "ok" if state.chunk_count > 0 else "degraded"
    return HealthResponse(status=overall, components=components)


@router.get("/metrics")
def metrics(request: Request) -> Response:
    text = request.app.state.metrics_registry.render_prometheus()
    return Response(content=text, media_type="text/plain; version=0.0.4")


@router.get("/model-info", response_model=ModelInfoResponse)
def model_info(
    state: AppState = Depends(get_state), _auth=Depends(require_api_key)
) -> ModelInfoResponse:
    runtime = state.runtime_description()
    return ModelInfoResponse(
        embedding_model=runtime["embedding_model"],
        llm_model=runtime["llm_model"],
        vector_store="faiss",
        reranker=runtime["reranker"],
        chunking_strategy="hybrid",
        embedding_type=runtime["embedding_type"],
        retrieval_mode=runtime["retrieval_mode"],
        llm_type=runtime["llm_type"],
    )
