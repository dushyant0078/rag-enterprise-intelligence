"""FallbackLLM: try a primary (hosted) LLM, and on any provider error --
rate limit, timeout, outage, bad key -- retry with backoff, then answer with a
secondary backend instead of failing the request.

Free-tier LLM APIs (Groq, Gemini) rate-limit aggressively, so a public demo
that hard-fails on HTTP 429 is a broken demo. The fallback is *visible*, not
silent: the returned LLMResponse.model is prefixed with "fallback:" so the
API's response metadata, monitoring, and the UI all show which answers did
not come from the primary model.
"""

from __future__ import annotations

import time

from src.llm.base import BaseLLM
from src.llm.schemas import LLMResponse
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class FallbackLLM(BaseLLM):
    def __init__(
        self,
        primary: BaseLLM,
        fallback: BaseLLM,
        *,
        max_retries: int = 2,
        backoff_seconds: float = 1.0,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.model_name = primary.model_name
        self.fallback_count = 0

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.primary.generate(
                    messages, temperature=temperature, max_tokens=max_tokens
                )
            except Exception as exc:  # noqa: BLE001 -- any provider failure triggers fallback
                last_error = exc
                logger.warning(
                    "Primary LLM %s failed (attempt %d/%d): %s",
                    self.primary.model_name,
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )
                if attempt < self.max_retries:
                    time.sleep(self.backoff_seconds * (2**attempt))

        self.fallback_count += 1
        logger.error(
            "Primary LLM %s unavailable after retries (%s); answering with %s",
            self.primary.model_name,
            last_error,
            self.fallback.model_name,
        )
        response = self.fallback.generate(messages, temperature=temperature, max_tokens=max_tokens)
        return response.model_copy(update={"model": f"fallback:{response.model}"})
