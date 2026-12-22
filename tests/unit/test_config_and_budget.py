"""Unit tests for Pydantic v2 settings and FinOps token/EUR budget enforcement."""

from __future__ import annotations

import pytest

from eu_energy_copilot.config import Settings
from eu_energy_copilot.domain.exceptions import BudgetExceededError
from eu_energy_copilot.domain.models import TokenUsage
from eu_energy_copilot.llm.base import FinOpsBudgetTracker, estimate_cost_eur, estimate_tokens


@pytest.mark.unit
def test_settings_defaults_zero_eur_local_profile() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_provider == "ollama"
    assert settings.active_llm_model == "qwen2.5:7b"
    assert settings.monthly_budget_eur == 2.0
    assert settings.qdrant_url is None
    assert settings.openai_api_key is None


@pytest.mark.unit
def test_settings_normalizes_empty_env_strings_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_URL", "   ")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("LANGFUSE_HOST", "")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.qdrant_url is None
    assert settings.openai_api_key is None
    assert settings.langfuse_host is None


@pytest.mark.unit
def test_ollama_cost_is_always_zero_and_cloud_cost_is_positive() -> None:
    assert estimate_cost_eur("ollama", "qwen2.5:7b", 50_000, 10_000) == 0.0
    cloud_cost = estimate_cost_eur("openai", "gpt-4o-mini", 10_000, 2_000)
    assert cloud_cost > 0.0
    assert cloud_cost < 0.01  # ~0.0025 EUR
    assert estimate_tokens("Precio PVPC 2.0TD") >= 4


@pytest.mark.unit
def test_budget_tracker_enforces_request_session_and_monthly_caps() -> None:
    tracker = FinOpsBudgetTracker(
        max_tokens_per_request=2000,
        max_tokens_per_session=3000,
        max_eur_per_request=0.01,
        max_eur_per_session=0.015,
        monthly_budget_eur=0.02,
    )

    # Exceeds per-request token ceiling
    with pytest.raises(BudgetExceededError) as exc_req_tok:
        tracker.check_pre_call(
            session_id="s1",
            estimated_prompt_tokens=1500,
            max_output_tokens=1000,
            provider="ollama",
            model="qwen2.5:7b",
        )
    assert exc_req_tok.value.details["scope"] == "request_tokens"

    # Exceeds per-request EUR cap with expensive cloud model
    with pytest.raises(BudgetExceededError) as exc_req_eur:
        tracker.check_pre_call(
            session_id="s1",
            estimated_prompt_tokens=900,
            max_output_tokens=1000,
            provider="openai",
            model="gpt-4o",
        )
    assert exc_req_eur.value.details["scope"] == "request_eur"

    # Record usage and breach session token cap
    tracker.record_usage(
        "s1",
        TokenUsage(prompt_tokens=1800, completion_tokens=800, total_tokens=2600, estimated_cost_eur=0.004),
    )
    with pytest.raises(BudgetExceededError) as exc_sess_tok:
        tracker.check_pre_call(
            session_id="s1",
            estimated_prompt_tokens=500,
            max_output_tokens=500,
            provider="ollama",
            model="qwen2.5:7b",
        )
    assert exc_sess_tok.value.details["scope"] == "session_tokens"

    # Record across second session and breach monthly EUR cap
    tracker.record_usage(
        "s2",
        TokenUsage(prompt_tokens=100, completion_tokens=100, total_tokens=200, estimated_cost_eur=0.015),
    )
    with pytest.raises(BudgetExceededError) as exc_monthly:
        tracker.check_pre_call(
            session_id="s3",
            estimated_prompt_tokens=500,
            max_output_tokens=1000,
            provider="anthropic",
            model="claude-3-5-haiku-latest",
        )
    assert exc_monthly.value.details["scope"] == "monthly_eur"
