"""OpenAICompatibleLLM (Groq and friends) with the HTTP client mocked."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("openai", reason="optional llm dependency group")

from src.llm.openai_compatible_llm import OpenAICompatibleLLM  # noqa: E402


def _response(content: str, finish_reason: str = "stop"):
    return SimpleNamespace(
        model="openai/gpt-oss-120b",
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def _llm_with(monkeypatch: pytest.MonkeyPatch, response, captured: dict, **kwargs):
    llm = OpenAICompatibleLLM(
        model="openai/gpt-oss-120b", base_url="https://example.invalid/v1", api_key="k", **kwargs
    )

    def fake_create(**request):
        captured.update(request)
        return response

    monkeypatch.setattr(llm._client.chat.completions, "create", fake_create)
    return llm


def test_answer_and_usage_are_mapped(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}
    llm = _llm_with(monkeypatch, _response("12 weeks [Source: hr, page 1]"), captured)
    result = llm.generate([{"role": "user", "content": "q"}], max_tokens=300)
    assert result.content.startswith("12 weeks")
    assert (result.input_tokens, result.output_tokens) == (10, 5)
    assert captured["max_tokens"] == 300
    assert captured["extra_body"] is None


def test_extra_body_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}
    llm = _llm_with(monkeypatch, _response("ok"), captured, extra_body={"reasoning_effort": "low"})
    llm.generate([{"role": "user", "content": "q"}])
    assert captured["extra_body"] == {"reasoning_effort": "low"}


def test_empty_answer_raises_so_fallback_can_take_over(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _llm_with(monkeypatch, _response("", finish_reason="length"), {})
    with pytest.raises(RuntimeError, match="empty answer"):
        llm.generate([{"role": "user", "content": "q"}])


def test_runtime_sets_low_reasoning_effort_for_gpt_oss_on_groq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src import runtime

    monkeypatch.setenv("GROQ_API_KEY", "k")
    gpt_oss = runtime._build_hosted_llm("groq", "openai/gpt-oss-120b")
    other = runtime._build_hosted_llm("groq", "qwen/qwen3.6-27b")
    assert gpt_oss.extra_body == {"reasoning_effort": "low"}
    assert other.extra_body is None
