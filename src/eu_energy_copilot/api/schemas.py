"""Strict Pydantic v2 HTTP request and response schemas for the FastAPI layer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from eu_energy_copilot.domain.models import HITLDecision, RunTrace


class ChatRequest(BaseModel):
    """Payload for synchronous JSON and streaming SSE chat endpoints."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=3000,
        description="Natural-language regulatory or Spot vs. PVPC analytical question (ES or EN).",
    )
    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9._-]+$",
        description="Conversation thread identifier used for LangGraph session memory.",
    )
    require_approval: bool = Field(
        default=False,
        description="Force Human-in-the-Loop (HITL) approval pause before releasing the final answer.",
    )


class HITLResumeRequest(BaseModel):
    """Human supervisor resolution payload for resuming an interrupted critical run."""

    model_config = ConfigDict(extra="forbid")

    decision: HITLDecision
    edited_answer: str | None = Field(default=None, max_length=12000)
    reviewer_note: str | None = Field(default=None, max_length=1000)
    session_id: str | None = Field(default=None, max_length=128)


class HealthResponse(BaseModel):
    """Liveness / readiness health probe schema."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    version: str
    environment: str
    provider: str
    model: str
    components: dict[str, bool] = Field(default_factory=dict)


class CorpusCatalogResponse(BaseModel):
    """Indexed regulatory document catalog response."""

    model_config = ConfigDict(extra="forbid")

    document_count: int
    documents: list[dict[str, Any]]


class AnalyticsSchemaResponse(BaseModel):
    """DuckDB read-only energy mart schema introspection response."""

    model_config = ConfigDict(extra="forbid")

    summary: dict[str, Any]
    markdown: str


class TraceListResponse(BaseModel):
    """Recent execution traces response."""

    model_config = ConfigDict(extra="forbid")

    count: int
    traces: list[RunTrace]
