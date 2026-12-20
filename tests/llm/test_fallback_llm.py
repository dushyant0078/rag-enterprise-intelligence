from __future__ import annotations

import pytest

from src.llm.base import BaseLLM
from src.llm.fallback import FallbackLLM
from src.llm.schemas import LLMResponse

MESSAGES = [{"role": "user", "content": "hi"}]


class _ScriptedLLM(BaseLLM):
    """Fails the first `failures` calls, then answers."""

    def __init__(self, name: str, failures: int = 0) -> None:
        self.model_name = name
        self.failures = failures
        self.calls = 0

    def generate(self, messages, *, temperature=0.1, max_tokens=1024) -> LLMResponse:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("429 rate limited")
        return LLMResponse(content=f"answer from {self.model_name}", model=self.model_name)


def test_primary_success_is_returned_untouched() -> None:
    primary, backup = _ScriptedLLM("primary"), _ScriptedLLM("backup")
    response = FallbackLLM(primary, backup, backoff_seconds=0).generate(MESSAGES)
    assert response.model == "primary"
    assert backup.calls == 0


def test_transient_error_is_retried() -> None:
    primary, backup = _ScriptedLLM("primary", failures=1), _ScriptedLLM("backup")
    llm = FallbackLLM(primary, backup, max_retries=2, backoff_seconds=0)
    assert llm.generate(MESSAGES).model == "primary"
    assert primary.calls == 2
    assert llm.fallback_count == 0


def test_persistent_error_falls_back_and_is_labelled() -> None:
    primary, backup = _ScriptedLLM("primary", failures=99), _ScriptedLLM("backup")
    llm = FallbackLLM(primary, backup, max_retries=2, backoff_seconds=0)
    response = llm.generate(MESSAGES)
    assert response.model == "fallback:backup"
    assert response.content == "answer from backup"
    assert primary.calls == 3
    assert llm.fallback_count == 1


def test_fallback_error_propagates() -> None:
    primary, backup = _ScriptedLLM("primary", failures=99), _ScriptedLLM("backup", failures=99)
    with pytest.raises(RuntimeError):
        FallbackLLM(primary, backup, max_retries=0, backoff_seconds=0).generate(MESSAGES)
