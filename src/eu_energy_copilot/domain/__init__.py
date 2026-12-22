"""Domain DTOs and typed exception hierarchy for eu-energy-copilot."""

from eu_energy_copilot.domain.exceptions import (
    BudgetExceededError,
    ConfigurationError,
    CopilotError,
    InsufficientEvidenceError,
    PromptInjectionError,
    ProviderError,
    ProviderTimeoutError,
    SessionNotFoundError,
    SQLExecutionError,
    SQLSafetyError,
)
from eu_energy_copilot.domain.models import (
    AgentResponse,
    Citation,
    HITLPendingReview,
    LLMMessage,
    LLMResponse,
    NodeTrace,
    RetrievedChunk,
    RunTrace,
    SQLQueryResult,
    TokenUsage,
)

__all__ = [
    "AgentResponse",
    "BudgetExceededError",
    "Citation",
    "ConfigurationError",
    "CopilotError",
    "HITLPendingReview",
    "InsufficientEvidenceError",
    "LLMMessage",
    "LLMResponse",
    "NodeTrace",
    "PromptInjectionError",
    "ProviderError",
    "ProviderTimeoutError",
    "RetrievedChunk",
    "RunTrace",
    "SQLExecutionError",
    "SQLQueryResult",
    "SQLSafetyError",
    "SessionNotFoundError",
    "TokenUsage",
]
