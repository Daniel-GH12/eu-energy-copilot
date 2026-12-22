"""Unit tests for Ollama, OpenAI, Anthropic, Gemini providers, retries, streaming, and factory."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from eu_energy_copilot.config import Settings
from eu_energy_copilot.domain.exceptions import (
    BudgetExceededError,
    ConfigurationError,
    ProviderError,
    ProviderTimeoutError,
)
from eu_energy_copilot.domain.models import LLMMessage
from eu_energy_copilot.llm.base import FinOpsBudgetTracker
from eu_energy_copilot.llm.factory import create_llm_provider
from eu_energy_copilot.llm.providers import (
    AnthropicLLMProvider,
    BudgetedLLMProvider,
    GeminiLLMProvider,
    OllamaLLMProvider,
    OpenAILLMProvider,
)


@pytest.mark.unit
async def test_ollama_provider_generate_stream_and_health() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b"}]})
        body = json.loads(request.content.decode())
        if body.get("stream"):
            ndjson = "\n".join(
                [
                    json.dumps({"message": {"content": "PVPC "}, "done": False}),
                    json.dumps({"message": {"content": "2024"}, "done": True}),
                ]
            )
            return httpx.Response(200, content=ndjson.encode())
        return httpx.Response(
            200,
            json={
                "message": {"content": "Respuesta local 0 EUR"},
                "prompt_eval_count": 42,
                "eval_count": 12,
                "done_reason": "stop",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OllamaLLMProvider(model="qwen2.5:7b", client=client)
        assert await provider.health_check() is True

        resp = await provider.generate([LLMMessage(role="user", content="Explica PVPC")])
        assert resp.content == "Respuesta local 0 EUR"
        assert resp.provider == "ollama"
        assert resp.usage.total_tokens == 54
        assert resp.usage.estimated_cost_eur == 0.0

        chunks = [c async for c in provider.stream([LLMMessage(role="user", content="Stream")])]
        assert "".join(chunks) == "PVPC 2024"


@pytest.mark.unit
async def test_openai_anthropic_gemini_adapters_and_retry_logic() -> None:
    attempts = {"openai": 0}

    def openai_handler(request: httpx.Request) -> httpx.Response:
        attempts["openai"] += 1
        assert request.headers["Authorization"] == "Bearer sk-test"
        if attempts["openai"] == 1:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"route":"sql_only"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 18},
            },
        )

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "ant-test"
        body = json.loads(request.content.decode())
        assert "system" in body
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Analisis CNMC"}],
                "usage": {"input_tokens": 90, "output_tokens": 20},
                "stop_reason": "end_turn",
            },
        )

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "gem-test"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Resumen RD 446/2023"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 25},
            },
        )

    msgs = [
        LLMMessage(role="system", content="Eres un experto energetico."),
        LLMMessage(role="user", content="Consulta"),
    ]

    async with httpx.AsyncClient(transport=httpx.MockTransport(openai_handler)) as c_openai:
        p_openai = OpenAILLMProvider(api_key="sk-test", max_retries=2, client=c_openai)
        r_openai = await p_openai.generate(msgs, json_mode=True)
        assert attempts["openai"] == 2
        assert r_openai.content == '{"route":"sql_only"}'
        assert r_openai.usage.estimated_cost_eur > 0.0

    async with httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler)) as c_ant:
        p_ant = AnthropicLLMProvider(api_key="ant-test", client=c_ant)
        r_ant = await p_ant.generate(msgs)
        assert r_ant.content == "Analisis CNMC"
        assert r_ant.usage.total_tokens == 110

    async with httpx.AsyncClient(transport=httpx.MockTransport(gemini_handler)) as c_gem:
        p_gem = GeminiLLMProvider(api_key="gem-test", client=c_gem)
        r_gem = await p_gem.generate(msgs)
        assert r_gem.content == "Resumen RD 446/2023"
        assert r_gem.usage.total_tokens == 125


@pytest.mark.unit
async def test_provider_timeout_and_non_retryable_auth_error() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def auth_error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="invalid api key")

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as c_to:
        provider = OllamaLLMProvider(max_retries=0, timeout_seconds=1.0, client=c_to)
        with pytest.raises(ProviderTimeoutError):
            await provider.generate([LLMMessage(role="user", content="ping")])

    async with httpx.AsyncClient(transport=httpx.MockTransport(auth_error_handler)) as c_auth:
        provider_oai = OpenAILLMProvider(api_key="bad", max_retries=2, client=c_auth)
        with pytest.raises(ProviderError) as exc_info:
            await provider_oai.generate([LLMMessage(role="user", content="ping")])
        assert exc_info.value.details["status_code"] == 401


@pytest.mark.unit
async def test_factory_validation_and_budgeted_provider_decorator() -> None:
    missing_key_settings = Settings(_env_file=None, llm_provider="openai", openai_api_key=None)  # type: ignore[call-arg]
    with pytest.raises(ConfigurationError):
        create_llm_provider(missing_key_settings)

    ok_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        gemini_api_key=SecretStr("gem-key"),
    )
    budgeted = create_llm_provider(ok_settings)
    assert isinstance(budgeted, BudgetedLLMProvider)
    assert budgeted.provider_name == "gemini"

    # Ensure BudgetedLLMProvider blocks over-budget prompt before invoking HTTP client
    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Upstream provider should not be called when budget is exceeded")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_if_called)) as client:
        inner = OllamaLLMProvider(client=client)
        strict_budget = FinOpsBudgetTracker(max_tokens_per_request=50)
        wrapped = BudgetedLLMProvider(inner=inner, budget_tracker=strict_budget, default_max_tokens=100)
        with pytest.raises(BudgetExceededError):
            await wrapped.generate([LLMMessage(role="user", content="hello")])
