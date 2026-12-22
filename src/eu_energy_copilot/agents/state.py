"""Typed LangGraph state definition with parallel-safe, turn-resettable reducers."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from eu_energy_copilot.domain.models import HITLDecision, RouteType


def _merge_or_reset_list(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Append items across parallel/sequential nodes within a run, or reset on a new run."""
    if incoming and isinstance(incoming[0], dict) and incoming[0].get("__reset__") is True:
        return list(incoming[1:])
    return [*existing, *incoming]


def _merge_or_reset_notes(
    existing: list[str],
    incoming: list[str],
) -> list[str]:
    """Append guardrail notes within a run, or reset when sentinel '__RESET__' is first element."""
    if incoming and incoming[0] == "__RESET__":
        return list(incoming[1:])
    return [*existing, *incoming]


def _merge_or_set_bool(existing: bool, incoming: bool) -> bool:
    """Logical OR within a run; reset occurs explicitly via start-of-turn helper."""
    return bool(existing or incoming)


SecurityStatus = Literal["pending", "ok", "blocked_injection", "budget_exceeded"]
VerificationStatus = Literal["pending", "passed", "needs_retry", "abstain"]


class CopilotState(TypedDict, total=False):
    """JSON-serializable LangGraph state persisted cleanly by AsyncSqliteSaver / MemorySaver."""

    # Identifiers & request inputs
    run_id: str
    session_id: str
    user_query: str
    sanitized_query: str
    require_approval: bool

    # Session conversation memory (persisted across turns on the same thread_id)
    history: list[dict[str, str]]

    # Security & routing
    security_status: SecurityStatus
    security_reason: str | None
    route: RouteType | None
    route_rationale: str | None

    # Critical operation HITL metadata
    requires_human_approval: bool
    critical_reason: str | None

    # RAG agent outputs (written exclusively by rag_agent)
    rag_chunks: list[dict[str, Any]]
    rag_citations: list[dict[str, Any]]
    rag_sufficient: bool
    rag_top_score: float
    rag_abstention_reason: str | None

    # SQL analytics agent outputs (written exclusively by sql_agent)
    generated_sql: str | None
    sql_result: dict[str, Any] | None
    sql_error: str | None
    sql_attempts: int
    sql_hitl_escalation: bool
    sql_hitl_reason: str | None

    # Synthesis & Verification
    draft_answer: str
    verified_citation_ids: list[str]
    verification_status: VerificationStatus
    verification_issues: list[str]
    verify_retries: int

    # HITL resolution
    hitl_decision: HITLDecision | None
    hitl_edited_answer: str | None
    hitl_reviewer_note: str | None

    # Final serialized AgentResponse
    final_response: dict[str, Any] | None

    # Parallel-safe per-run telemetry accumulators
    trace_events: Annotated[list[dict[str, Any]], _merge_or_reset_list]
    usage_records: Annotated[list[dict[str, Any]], _merge_or_reset_list]
    guardrail_notes: Annotated[list[str], _merge_or_reset_notes]
