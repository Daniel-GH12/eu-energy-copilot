"""Concrete async LLM adapters for Ollama (0 EUR), OpenAI, Anthropic, and Gemini."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from eu_energy_copilot.domain.exceptions import ProviderError, ProviderTimeoutError
from eu_energy_copilot.domain.models import LLMMessage, LLMResponse, TokenUsage
from eu_energy_copilot.llm.base import (
    FinOpsBudgetTracker,
    LLMProvider,
    estimate_cost_eur,
    estimate_messages_tokens,
    estimate_tokens,
)

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


class _BaseHTTPProvider:
    """Shared async HTTP transport with strict timeouts and exponential-backoff retries."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str,
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        default_temperature: float = 0.1,
        default_max_tokens: int = 1024,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        self._external_client = client

    @property
    def provider_name(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    async def _post_json_with_retry(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        params: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], float]:
        """POST JSON payload with bounded retries for transient network/rate-limit errors."""
        start = time.perf_counter()
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                if self._external_client is not None:
                    response = await self._external_client.post(
                        url,
                        headers=headers,
                        json=payload,
                        params=params,
                        timeout=self._timeout,
                    )
                else:
                    async with httpx.AsyncClient(timeout=self._timeout) as client:
                        response = await client.post(
                            url,
                            headers=headers,
                            json=payload,
                            params=params,
                        )

                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                    await asyncio.sleep(0.35 * (2**attempt))
                    continue

                if response.status_code >= 400:
                    raise ProviderError(
                        f"{self._provider} API returned HTTP {response.status_code}: "
                        f"{response.text[:300]}",
                        details={
                            "provider": self._provider,
                            "model": self._model,
                            "status_code": response.status_code,
                        },
                    )

                elapsed_ms = (time.perf_counter() - start) * 1000.0
                data: dict[str, Any] = response.json()
                return data, round(elapsed_ms, 2)

            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(0.35 * (2**attempt))
                    continue
                raise ProviderTimeoutError(
                    f"{self._provider} request timed out after {self._timeout}s.",
                    details={"provider": self._provider, "model": self._model},
                ) from exc
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(0.35 * (2**attempt))
                    continue
                raise ProviderError(
                    f"{self._provider} connection error: {exc}",
                    details={"provider": self._provider, "model": self._model},
                ) from exc

        raise ProviderError(
            f"{self._provider} failed after {self._max_retries + 1} attempts: {last_exc}",
            details={"provider": self._provider, "model": self._model},
        )


class OllamaLLMProvider(_BaseHTTPProvider):
    """Local Ollama adapter (0 EUR cost, full privacy)."""

    def __init__(
        self,
        *,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        default_temperature: float = 0.1,
        default_max_tokens: int = 1024,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            provider="ollama",
            model=model,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
            client=client,
        )

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        session_id: str = "default",
    ) -> LLMResponse:
        del session_id
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": self._default_temperature if temperature is None else temperature,
                "num_predict": max_tokens or self._default_max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"

        data, latency_ms = await self._post_json_with_retry(
            f"{self._base_url}/api/chat",
            headers={"Content-Type": "application/json"},
            payload=payload,
        )

        content = str(data.get("message", {}).get("content", ""))
        prompt_tokens = int(data.get("prompt_eval_count") or estimate_messages_tokens(messages))
        completion_tokens = int(data.get("eval_count") or estimate_tokens(content))
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_eur=0.0,
        )
        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=str(data.get("done_reason") or "stop"),
        )

    async def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        session_id: str = "default",
    ) -> AsyncIterator[str]:
        del session_id
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {
                "temperature": self._default_temperature if temperature is None else temperature,
                "num_predict": max_tokens or self._default_max_tokens,
            },
        }
        url = f"{self._base_url}/api/chat"
        if self._external_client is not None:
            async with self._external_client.stream(
                "POST", url, json=payload, timeout=self._timeout
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    delta = str(chunk.get("message", {}).get("content", ""))
                    if delta:
                        yield delta
        else:
            async with (
                httpx.AsyncClient(timeout=self._timeout) as client,
                client.stream("POST", url, json=payload) as resp,
            ):
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    delta = str(chunk.get("message", {}).get("content", ""))
                    if delta:
                        yield delta

    async def health_check(self) -> bool:
        try:
            url = f"{self._base_url}/api/tags"
            if self._external_client is not None:
                resp = await self._external_client.get(url, timeout=5.0)
            else:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(url)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False


class OpenAILLMProvider(_BaseHTTPProvider):
    """OpenAI Chat Completions adapter (also compatible with OpenAI-style endpoints)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        default_temperature: float = 0.1,
        default_max_tokens: int = 1024,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            provider="openai",
            model=model,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
            client=client,
        )
        self._api_key = api_key

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        session_id: str = "default",
    ) -> LLMResponse:
        del session_id
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self._default_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self._default_max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        data, latency_ms = await self._post_json_with_retry(
            f"{self._base_url}/chat/completions",
            headers=self._headers(),
            payload=payload,
        )
        choices = data.get("choices") or [{}]
        first_choice = choices[0]
        content = str(first_choice.get("message", {}).get("content", ""))
        raw_usage = data.get("usage") or {}
        prompt_tokens = int(raw_usage.get("prompt_tokens") or estimate_messages_tokens(messages))
        completion_tokens = int(raw_usage.get("completion_tokens") or estimate_tokens(content))
        cost_eur = estimate_cost_eur(
            self.provider_name, self.model_name, prompt_tokens, completion_tokens
        )
        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                estimated_cost_eur=cost_eur,
            ),
            latency_ms=latency_ms,
            finish_reason=first_choice.get("finish_reason"),
        )

    async def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        session_id: str = "default",
    ) -> AsyncIterator[str]:
        del session_id
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self._default_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self._default_max_tokens,
            "stream": True,
        }
        url = f"{self._base_url}/chat/completions"

        async def _consume(resp: httpx.Response) -> AsyncIterator[str]:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if raw == "[DONE]":
                    break
                parsed = json.loads(raw)
                delta = str(parsed.get("choices", [{}])[0].get("delta", {}).get("content") or "")
                if delta:
                    yield delta

        if self._external_client is not None:
            async with self._external_client.stream(
                "POST", url, headers=self._headers(), json=payload, timeout=self._timeout
            ) as resp:
                async for token in _consume(resp):
                    yield token
        else:
            async with (
                httpx.AsyncClient(timeout=self._timeout) as client,
                client.stream("POST", url, headers=self._headers(), json=payload) as resp,
            ):
                async for token in _consume(resp):
                    yield token

    async def health_check(self) -> bool:
        return bool(self._api_key.strip())


class AnthropicLLMProvider(_BaseHTTPProvider):
    """Anthropic Messages API adapter."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-3-5-haiku-latest",
        base_url: str = "https://api.anthropic.com",
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        default_temperature: float = 0.1,
        default_max_tokens: int = 1024,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            provider="anthropic",
            model=model,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
            client=client,
        )
        self._api_key = api_key

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _split_messages(messages: Sequence[LLMMessage]) -> tuple[str, list[dict[str, str]]]:
        system_parts = [m.content for m in messages if m.role == "system"]
        chat_msgs = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        return "\n\n".join(system_parts), chat_msgs

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        session_id: str = "default",
    ) -> LLMResponse:
        del session_id
        system_prompt, chat_msgs = self._split_messages(messages)
        if json_mode:
            system_prompt = f"{system_prompt}\nRespond strictly with valid JSON.".strip()

        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens or self._default_max_tokens,
            "temperature": self._default_temperature if temperature is None else temperature,
            "messages": chat_msgs,
        }
        if system_prompt:
            payload["system"] = system_prompt

        data, latency_ms = await self._post_json_with_retry(
            f"{self._base_url}/v1/messages",
            headers=self._headers(),
            payload=payload,
        )
        blocks = data.get("content") or []
        content = "".join(
            str(block.get("text", "")) for block in blocks if block.get("type") == "text"
        )
        raw_usage = data.get("usage") or {}
        prompt_tokens = int(raw_usage.get("input_tokens") or estimate_messages_tokens(messages))
        completion_tokens = int(raw_usage.get("output_tokens") or estimate_tokens(content))
        cost_eur = estimate_cost_eur(
            self.provider_name, self.model_name, prompt_tokens, completion_tokens
        )
        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                estimated_cost_eur=cost_eur,
            ),
            latency_ms=latency_ms,
            finish_reason=data.get("stop_reason"),
        )

    async def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        session_id: str = "default",
    ) -> AsyncIterator[str]:
        response = await self.generate(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            session_id=session_id,
        )
        if response.content:
            yield response.content

    async def health_check(self) -> bool:
        return bool(self._api_key.strip())


class GeminiLLMProvider(_BaseHTTPProvider):
    """Google Gemini REST API adapter."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com",
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        default_temperature: float = 0.1,
        default_max_tokens: int = 1024,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            provider="gemini",
            model=model,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
            client=client,
        )
        self._api_key = api_key

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        session_id: str = "default",
    ) -> LLMResponse:
        del session_id
        system_parts = [m.content for m in messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role != "system"
        ]
        gen_config: dict[str, Any] = {
            "temperature": self._default_temperature if temperature is None else temperature,
            "maxOutputTokens": max_tokens or self._default_max_tokens,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {"contents": contents, "generationConfig": gen_config}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        url = f"{self._base_url}/v1beta/models/{self._model}:generateContent"
        data, latency_ms = await self._post_json_with_retry(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": self._api_key},
            payload=payload,
        )
        candidates = data.get("candidates") or [{}]
        parts = candidates[0].get("content", {}).get("parts") or []
        content = "".join(str(p.get("text", "")) for p in parts)
        meta = data.get("usageMetadata") or {}
        prompt_tokens = int(meta.get("promptTokenCount") or estimate_messages_tokens(messages))
        completion_tokens = int(meta.get("candidatesTokenCount") or estimate_tokens(content))
        cost_eur = estimate_cost_eur(
            self.provider_name, self.model_name, prompt_tokens, completion_tokens
        )
        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                estimated_cost_eur=cost_eur,
            ),
            latency_ms=latency_ms,
            finish_reason=candidates[0].get("finishReason"),
        )

    async def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        session_id: str = "default",
    ) -> AsyncIterator[str]:
        response = await self.generate(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            session_id=session_id,
        )
        if response.content:
            yield response.content

    async def health_check(self) -> bool:
        return bool(self._api_key.strip())


class BudgetedLLMProvider:
    """Decorator wrapping any LLMProvider with proactive and reactive FinOps budget controls."""

    def __init__(
        self,
        inner: LLMProvider,
        budget_tracker: FinOpsBudgetTracker,
        default_max_tokens: int = 1024,
    ) -> None:
        self._inner = inner
        self._budget = budget_tracker
        self._default_max_tokens = default_max_tokens

    @property
    def provider_name(self) -> str:
        return self._inner.provider_name

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def budget_tracker(self) -> FinOpsBudgetTracker:
        return self._budget

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        session_id: str = "default",
    ) -> LLMResponse:
        est_prompt = estimate_messages_tokens(messages)
        target_max = max_tokens or self._default_max_tokens
        self._budget.check_pre_call(
            session_id=session_id,
            estimated_prompt_tokens=est_prompt,
            max_output_tokens=target_max,
            provider=self.provider_name,
            model=self.model_name,
        )
        response = await self._inner.generate(
            messages,
            max_tokens=target_max,
            temperature=temperature,
            json_mode=json_mode,
            session_id=session_id,
        )
        self._budget.record_usage(session_id, response.usage)
        return response

    async def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        session_id: str = "default",
    ) -> AsyncIterator[str]:
        est_prompt = estimate_messages_tokens(messages)
        target_max = max_tokens or self._default_max_tokens
        self._budget.check_pre_call(
            session_id=session_id,
            estimated_prompt_tokens=est_prompt,
            max_output_tokens=target_max,
            provider=self.provider_name,
            model=self.model_name,
        )
        collected: list[str] = []
        async for chunk in self._inner.stream(
            messages,
            max_tokens=target_max,
            temperature=temperature,
            session_id=session_id,
        ):
            collected.append(chunk)
            yield chunk

        completion_tokens = estimate_tokens("".join(collected))
        usage = TokenUsage(
            prompt_tokens=est_prompt,
            completion_tokens=completion_tokens,
            total_tokens=est_prompt + completion_tokens,
            estimated_cost_eur=estimate_cost_eur(
                self.provider_name, self.model_name, est_prompt, completion_tokens
            ),
        )
        self._budget.record_usage(session_id, usage)

    async def health_check(self) -> bool:
        return await self._inner.health_check()
