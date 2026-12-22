"""Provider-agnostic LLM protocols, token/EUR pricing, and FinOps budget enforcement."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Protocol, runtime_checkable

from eu_energy_copilot.domain.exceptions import BudgetExceededError
from eu_energy_copilot.domain.models import LLMMessage, LLMResponse, TokenUsage


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Cost per 1 million tokens in EUR."""

    input_eur_per_1m: float
    output_eur_per_1m: float


# Approximate EUR per 1M tokens (conservative estimates for FinOps guardrails).
MODEL_PRICING_EUR_PER_1M: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(input_eur_per_1m=0.14, output_eur_per_1m=0.56),
    "gpt-4.1-mini": ModelPricing(input_eur_per_1m=0.37, output_eur_per_1m=1.48),
    "gpt-4o": ModelPricing(input_eur_per_1m=2.30, output_eur_per_1m=9.20),
    "claude-3-5-haiku": ModelPricing(input_eur_per_1m=0.74, output_eur_per_1m=3.70),
    "claude-3-5-sonnet": ModelPricing(input_eur_per_1m=2.76, output_eur_per_1m=13.80),
    "gemini-2.5-flash": ModelPricing(input_eur_per_1m=0.14, output_eur_per_1m=0.56),
    "gemini-2.0-flash": ModelPricing(input_eur_per_1m=0.09, output_eur_per_1m=0.37),
    "gemini-2.5-pro": ModelPricing(input_eur_per_1m=1.15, output_eur_per_1m=9.20),
}

DEFAULT_CLOUD_PRICING = ModelPricing(input_eur_per_1m=0.50, output_eur_per_1m=1.50)


def estimate_tokens(text: str) -> int:
    """Conservative token count estimator (~3.8 chars/token for ES/EN prose and SQL)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 3.8))


def estimate_messages_tokens(messages: Sequence[LLMMessage]) -> int:
    """Estimate prompt token count across chat messages including framing overhead."""
    return sum(estimate_tokens(msg.content) + 6 for msg in messages) + 4


def get_model_pricing(provider: str, model: str) -> ModelPricing:
    """Resolve EUR pricing per 1M tokens; local Ollama models always cost 0 EUR."""
    if provider.lower() in {"ollama", "local", "deterministic"}:
        return ModelPricing(input_eur_per_1m=0.0, output_eur_per_1m=0.0)

    normalized = model.lower()
    if normalized in MODEL_PRICING_EUR_PER_1M:
        return MODEL_PRICING_EUR_PER_1M[normalized]
    for prefix, pricing in MODEL_PRICING_EUR_PER_1M.items():
        if normalized.startswith(prefix):
            return pricing
    return DEFAULT_CLOUD_PRICING


def estimate_cost_eur(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Calculate estimated EUR cost for a single LLM invocation."""
    pricing = get_model_pricing(provider, model)
    cost = (prompt_tokens / 1_000_000.0) * pricing.input_eur_per_1m + (
        completion_tokens / 1_000_000.0
    ) * pricing.output_eur_per_1m
    return round(cost, 8)


class FinOpsBudgetTracker:
    """Thread-safe FinOps token and EUR spending guardrail across requests and sessions."""

    def __init__(
        self,
        *,
        max_tokens_per_request: int = 8000,
        max_tokens_per_session: int = 32000,
        max_eur_per_request: float = 0.05,
        max_eur_per_session: float = 0.25,
        monthly_budget_eur: float = 2.0,
    ) -> None:
        self.max_tokens_per_request = max_tokens_per_request
        self.max_tokens_per_session = max_tokens_per_session
        self.max_eur_per_request = max_eur_per_request
        self.max_eur_per_session = max_eur_per_session
        self.monthly_budget_eur = monthly_budget_eur
        self._lock = Lock()
        self._session_usage: dict[str, TokenUsage] = {}
        self._global_usage = TokenUsage()

    def check_pre_call(
        self,
        *,
        session_id: str,
        estimated_prompt_tokens: int,
        max_output_tokens: int,
        provider: str,
        model: str,
    ) -> None:
        """Validate request and session budgets before calling an upstream provider."""
        projected_req_tokens = estimated_prompt_tokens + max_output_tokens
        if projected_req_tokens > self.max_tokens_per_request:
            raise BudgetExceededError(
                f"Projected request tokens ({projected_req_tokens}) exceed per-request limit "
                f"({self.max_tokens_per_request}).",
                details={
                    "scope": "request_tokens",
                    "projected_tokens": projected_req_tokens,
                    "limit_tokens": self.max_tokens_per_request,
                },
            )

        projected_req_eur = estimate_cost_eur(
            provider, model, estimated_prompt_tokens, max_output_tokens
        )
        if projected_req_eur > self.max_eur_per_request:
            raise BudgetExceededError(
                f"Projected request cost ({projected_req_eur:.6f} EUR) exceeds per-request cap "
                f"({self.max_eur_per_request:.4f} EUR).",
                details={
                    "scope": "request_eur",
                    "projected_eur": projected_req_eur,
                    "limit_eur": self.max_eur_per_request,
                },
            )

        with self._lock:
            current_session = self._session_usage.get(session_id, TokenUsage())
            if current_session.total_tokens + estimated_prompt_tokens > self.max_tokens_per_session:
                raise BudgetExceededError(
                    f"Session '{session_id}' token budget exhausted "
                    f"({current_session.total_tokens}/{self.max_tokens_per_session}).",
                    details={
                        "scope": "session_tokens",
                        "session_id": session_id,
                        "used_tokens": current_session.total_tokens,
                        "limit_tokens": self.max_tokens_per_session,
                    },
                )
            if current_session.estimated_cost_eur + projected_req_eur > self.max_eur_per_session:
                raise BudgetExceededError(
                    f"Session '{session_id}' EUR budget exhausted "
                    f"({current_session.estimated_cost_eur:.6f}/{self.max_eur_per_session:.4f} EUR).",
                    details={
                        "scope": "session_eur",
                        "session_id": session_id,
                        "used_eur": current_session.estimated_cost_eur,
                        "limit_eur": self.max_eur_per_session,
                    },
                )
            if self._global_usage.estimated_cost_eur + projected_req_eur > self.monthly_budget_eur:
                raise BudgetExceededError(
                    f"Monthly FinOps budget ceiling ({self.monthly_budget_eur:.2f} EUR) reached.",
                    details={
                        "scope": "monthly_eur",
                        "used_eur": self._global_usage.estimated_cost_eur,
                        "limit_eur": self.monthly_budget_eur,
                    },
                )

    def record_usage(self, session_id: str, usage: TokenUsage) -> TokenUsage:
        """Record actual usage for a session and update global FinOps ledger."""
        with self._lock:
            current = self._session_usage.get(session_id, TokenUsage())
            updated = current.add(usage)
            self._session_usage[session_id] = updated
            self._global_usage = self._global_usage.add(usage)
            return updated

    def get_session_usage(self, session_id: str) -> TokenUsage:
        """Return accumulated usage for a session."""
        with self._lock:
            return self._session_usage.get(session_id, TokenUsage())

    def get_global_usage(self) -> TokenUsage:
        """Return total accumulated usage across all sessions."""
        with self._lock:
            return self._global_usage


@runtime_checkable
class LLMProvider(Protocol):
    """Unified asynchronous interface implemented by all local and cloud LLM adapters."""

    @property
    def provider_name(self) -> str:
        """Short provider identifier (e.g. 'ollama', 'openai', 'anthropic', 'gemini')."""
        ...

    @property
    def model_name(self) -> str:
        """Configured model identifier."""
        ...

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        session_id: str = "default",
    ) -> LLMResponse:
        """Generate a full chat completion with token usage and latency."""
        ...

    def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        session_id: str = "default",
    ) -> AsyncIterator[str]:
        """Yield text delta chunks incrementally for SSE streaming."""
        ...

    async def health_check(self) -> bool:
        """Return True if the provider endpoint/credentials are reachable and ready."""
        ...
