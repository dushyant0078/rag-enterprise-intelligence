from __future__ import annotations

import pytest

from src.llm.base import BaseLLM
from src.llm.rate_limited import QuotaExhausted, RateLimitedLLM
from src.llm.schemas import LLMResponse

MSG = [{"role": "user", "content": "q"}]


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _RateLimitError(Exception):
    status_code = 429

    def __init__(self, message: str, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.response = type(
            "R", (), {"headers": {"retry-after": retry_after} if retry_after else {}}
        )()


class _LLM(BaseLLM):
    def __init__(self, errors: list[Exception] | None = None, tokens: int = 100) -> None:
        self.model_name = "m"
        self.errors = list(errors or [])
        self.tokens = tokens
        self.calls = 0

    def generate(self, messages, *, temperature=0.1, max_tokens=1024) -> LLMResponse:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return LLMResponse(content="ok", model="m", input_tokens=self.tokens, output_tokens=0)


def _wrap(inner: BaseLLM, clock: _Clock, **kw) -> RateLimitedLLM:
    return RateLimitedLLM(inner, sleep=clock.sleep, clock=clock.time, **kw)


def test_requests_are_spaced_to_the_per_minute_limit() -> None:
    clock = _Clock()
    llm = _wrap(_LLM(), clock, requests_per_minute=10)
    for _ in range(3):
        llm.generate(MSG)
    assert clock.sleeps == pytest.approx([6.0, 6.0])


def test_token_window_waits_when_per_minute_tokens_would_be_exceeded() -> None:
    clock = _Clock()
    llm = _wrap(_LLM(tokens=4_000), clock, requests_per_minute=60, tokens_per_minute=7_000)
    llm.generate(MSG)
    llm.generate(MSG)  # 8,000 tokens now in the window
    llm.generate(MSG)
    assert max(clock.sleeps) > 50


def test_per_minute_429_waits_for_retry_after_then_succeeds() -> None:
    clock = _Clock()
    inner = _LLM([_RateLimitError("Rate limit reached on tokens per minute (TPM)", "12")])
    assert _wrap(inner, clock).generate(MSG).content == "ok"
    assert 12 in clock.sleeps
    assert inner.calls == 2


def test_daily_limit_raises_quota_exhausted_without_retrying() -> None:
    clock = _Clock()
    inner = _LLM([_RateLimitError("Rate limit reached on requests per day (RPD): Limit 100")])
    with pytest.raises(QuotaExhausted):
        _wrap(inner, clock).generate(MSG)
    assert inner.calls == 1


def test_run_budget_stops_before_calling() -> None:
    clock = _Clock()
    inner = _LLM()
    llm = _wrap(inner, clock, max_requests=2)
    llm.generate(MSG)
    llm.generate(MSG)
    with pytest.raises(QuotaExhausted):
        llm.generate(MSG)
    assert inner.calls == 2


def test_other_errors_propagate() -> None:
    clock = _Clock()
    with pytest.raises(ValueError):
        _wrap(_LLM([ValueError("bad request")]), clock).generate(MSG)
