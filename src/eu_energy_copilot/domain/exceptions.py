"""Typed domain exception hierarchy for clean API error mapping and observability."""

from __future__ import annotations

from typing import Any


class CopilotError(Exception):
    """Base structured exception for all application errors."""

    code: str = "copilot_error"
    http_status: int = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize error into RFC-friendly structured response payload."""
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            }
        }


class ConfigurationError(CopilotError):
    """Raised when required provider keys or runtime settings are invalid."""

    code = "configuration_error"
    http_status = 500


class BudgetExceededError(CopilotError):
    """Raised when a FinOps token or EUR spending ceiling is breached."""

    code = "budget_exceeded"
    http_status = 429


class ProviderError(CopilotError):
    """Raised when an upstream LLM or embedding provider returns an error."""

    code = "provider_error"
    http_status = 502


class ProviderTimeoutError(ProviderError):
    """Raised when an upstream LLM or embedding call times out."""

    code = "provider_timeout"
    http_status = 504


class SQLSafetyError(CopilotError):
    """Raised when generated or supplied SQL violates read-only AST guardrails."""

    code = "sql_safety_violation"
    http_status = 400


class SQLExecutionError(CopilotError):
    """Raised when DuckDB fails to execute a validated query or exceeds timeout."""

    code = "sql_execution_error"
    http_status = 422


class PromptInjectionError(CopilotError):
    """Raised when user input matches prompt injection or jailbreak attack rules."""

    code = "prompt_injection_detected"
    http_status = 400


class InsufficientEvidenceError(CopilotError):
    """Raised when retrieved documentary evidence does not meet grounding thresholds."""

    code = "insufficient_evidence"
    http_status = 422


class SessionNotFoundError(CopilotError):
    """Raised when attempting to resume or inspect an unknown run/session."""

    code = "session_not_found"
    http_status = 404
