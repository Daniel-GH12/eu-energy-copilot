"""Environment-driven factory for creating budgeted LLM provider instances."""

from __future__ import annotations

import httpx

from eu_energy_copilot.config import Settings
from eu_energy_copilot.domain.exceptions import ConfigurationError
from eu_energy_copilot.llm.base import FinOpsBudgetTracker, LLMProvider
from eu_energy_copilot.llm.providers import (
    AnthropicLLMProvider,
    BudgetedLLMProvider,
    GeminiLLMProvider,
    OllamaLLMProvider,
    OpenAILLMProvider,
)


def create_budget_tracker(settings: Settings) -> FinOpsBudgetTracker:
    """Create a FinOpsBudgetTracker configured from application settings."""
    return FinOpsBudgetTracker(
        max_tokens_per_request=settings.max_tokens_per_request,
        max_tokens_per_session=settings.max_tokens_per_session,
        max_eur_per_request=settings.max_eur_per_request,
        max_eur_per_session=settings.max_eur_per_session,
        monthly_budget_eur=settings.monthly_budget_eur,
    )


def create_llm_provider(
    settings: Settings,
    *,
    budget_tracker: FinOpsBudgetTracker | None = None,
    client: httpx.AsyncClient | None = None,
) -> BudgetedLLMProvider:
    """Instantiate the configured LLM provider wrapped with FinOps budget controls."""
    tracker = budget_tracker or create_budget_tracker(settings)
    inner: LLMProvider

    if settings.llm_provider == "ollama":
        inner = OllamaLLMProvider(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            default_temperature=settings.llm_temperature,
            default_max_tokens=settings.llm_max_output_tokens,
            client=client,
        )
    elif settings.llm_provider == "openai":
        if settings.openai_api_key is None:
            raise ConfigurationError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        inner = OpenAILLMProvider(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            default_temperature=settings.llm_temperature,
            default_max_tokens=settings.llm_max_output_tokens,
            client=client,
        )
    elif settings.llm_provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise ConfigurationError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic.")
        inner = AnthropicLLMProvider(
            api_key=settings.anthropic_api_key.get_secret_value(),
            model=settings.anthropic_model,
            base_url=settings.anthropic_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            default_temperature=settings.llm_temperature,
            default_max_tokens=settings.llm_max_output_tokens,
            client=client,
        )
    elif settings.llm_provider == "gemini":
        if settings.gemini_api_key is None:
            raise ConfigurationError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        inner = GeminiLLMProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.gemini_model,
            base_url=settings.gemini_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            default_temperature=settings.llm_temperature,
            default_max_tokens=settings.llm_max_output_tokens,
            client=client,
        )
    else:
        raise ConfigurationError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")

    return BudgetedLLMProvider(
        inner=inner,
        budget_tracker=tracker,
        default_max_tokens=settings.llm_max_output_tokens,
    )
