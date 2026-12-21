"""The public demo key: can query, cannot change the corpus or run jobs."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

DEMO_KEY = "public-demo-key-for-tests"


@pytest.fixture()
def demo_client(isolated_data_dirs: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_DEMO_KEY", DEMO_KEY)
    from api.main import app

    with TestClient(app) as test_client:
        yield test_client


def _headers() -> dict[str, str]:
    return {"X-API-Key": DEMO_KEY}


def test_demo_key_can_chat_and_search(demo_client: TestClient) -> None:
    chat = demo_client.post(
        "/chat", headers=_headers(), json={"user_id": "visitor", "query": "parental leave weeks"}
    )
    assert chat.status_code == 200
    search = demo_client.post("/search", headers=_headers(), json={"query": "wire transfers"})
    assert search.status_code == 200


def test_demo_key_cannot_upload_reindex_or_evaluate(demo_client: TestClient) -> None:
    upload = demo_client.post(
        "/upload",
        headers=_headers(),
        data={"domain": "hr"},
        files={"file": ("x.txt", b"injected content", "text/plain")},
    )
    assert upload.status_code == 403
    assert demo_client.post("/reindex", headers=_headers()).status_code == 403
    assert demo_client.post("/evaluate", headers=_headers(), json={}).status_code == 403


def test_no_demo_key_unless_configured(client: TestClient) -> None:
    registry = client.app.state.app_state.api_key_registry
    assert not any(record.read_only for record in registry._keys.values())
