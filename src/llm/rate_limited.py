"""Client-side pacing for free-tier LLM APIs, for long batch jobs.

Groq's free plan (Dec 2026) allows gpt-oss-120b roughly 10 requests/minute,
8,000 tokens/minute, 100 requests/day and 200,000 tokens/day. A batch
evaluation that ignores this gets a wall of HTTP 429s, and if a fallback
answers instead, results that look like LLM answers but aren't. This wrapper:

* spaces requests to stay under the per-minute request and token limits,
* on a per-minute 429, waits for the provider's retry-after and retries,
* on a per-day limit, or once its own daily budget is spent, raises
  QuotaExhausted so the caller can save progress and resume tomorrow,
  never substituting another model's answer.

The interactive app keeps using FallbackLLM; this is for batch jobs.
"""

from __future__ import annotations

import time
from collections import deque

from src.llm.base import BaseLLM
from src.llm.schemas import LLMResponse
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class QuotaExhausted(RuntimeError):
    """The daily request/token allowance is used up; resume in a later run."""


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after") if hasattr(headers, "get") else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _is_rate_limit(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 429 or "429" in type(exc).__name__ + str(exc)[:40]


def _is_daily_limit(exc: Exception) -> bool:
    text = str(exc).lower()
    return "per day" in text or "(rpd)" in text or "(tpd)" in text


class RateLimitedLLM(BaseLLM):
    def __init__(
        self,
        inner: BaseLLM,
        *,
        requests_per_minute: int = 9,
        tokens_per_minute: int = 7_000,
        max_requests: int | None = None,
        max_tokens_total: int | None = None,
        max_retries: int = 6,
        sleep=time.sleep,
        clock=time.monotonic,
    ) -> None:
        self.inner = inner
        self.model_name = inner.model_name
        self.min_interval = 60.0 / requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self.max_requests = max_requests
        self.max_tokens_total = max_tokens_total
        self.max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._last_request: float | None = None
        self._token_window: deque[tuple[float, int]] = deque()
        self.requests_made = 0
        self.tokens_used = 0

    def _check_budget(self) -> None:
        if self.max_requests is not None and self.requests_made >= self.max_requests:
            raise QuotaExhausted(f"request budget of {self.max_requests} for this run used")
        if self.max_tokens_total is not None and self.tokens_used >= self.max_tokens_total:
            raise QuotaExhausted(f"token budget of {self.max_tokens_total} for this run used")

    def _pace(self) -> None:
        now = self._clock()
        if self._last_request is not None:
            wait = self.min_interval - (now - self._last_request)
            if wait > 0:
                self._sleep(wait)
                now = self._clock()
        while self._token_window and now - self._token_window[0][0] >= 60:
            self._token_window.popleft()
        in_window = sum(tokens for _, tokens in self._token_window)
        if self._token_window and in_window >= self.tokens_per_minute:
            self._sleep(60 - (now - self._token_window[0][0]) + 0.5)
            self._token_window.clear()

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        self._check_budget()
        for attempt in range(self.max_retries + 1):
            self._pace()
            self._last_request = self._clock()
            try:
                response = self.inner.generate(
                    messages, temperature=temperature, max_tokens=max_tokens
                )
            except Exception as exc:  # noqa: BLE001
                if not _is_rate_limit(exc):
                    raise
                if _is_daily_limit(exc):
                    raise QuotaExhausted(f"{self.model_name}: provider daily limit") from exc
                if attempt == self.max_retries:
                    raise
                wait = _retry_after_seconds(exc) or min(60.0, 5.0 * 2**attempt)
                logger.warning("429 from %s; retrying in %.0fs", self.model_name, wait)
                self._sleep(wait)
                continue
            used = (response.input_tokens or 0) + (response.output_tokens or 0)
            self.requests_made += 1
            self.tokens_used += used
            self._token_window.append((self._clock(), used))
            return response
        raise RuntimeError("unreachable")
