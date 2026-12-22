"""Strict Pydantic v2 domain models shared across RAG, Analytics, Agents, API, and MCP."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MessageRole = Literal["system", "user", "assistant"]
RouteType = Literal["rag_only", "sql_only", "hybrid", "out_of_scope"]
RunStatus = Literal["completed", "abstained", "blocked", "awaiting_approval", "rejected"]
HITLDecision = Literal["approved", "rejected", "edited"]


class TokenUsage(BaseModel):
    """Token counts and estimated FinOps cost in EUR for one call or an entire run."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_eur: float = Field(default=0.0, ge=0.0)

    def add(self, other: TokenUsage) -> TokenUsage:
        """Return a new summed TokenUsage instance."""
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            estimated_cost_eur=round(self.estimated_cost_eur + other.estimated_cost_eur, 8),
        )


class LLMMessage(BaseModel):
    """Provider-agnostic chat message."""

    model_config = ConfigDict(extra="forbid")

    role: MessageRole
    content: str


class LLMResponse(BaseModel):
    """Structured response from any LLMProvider adapter."""

    model_config = ConfigDict(extra="forbid")

    content: str
    provider: str
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)
    finish_reason: str | None = None


class RetrievedChunk(BaseModel):
    """A document chunk retrieved and scored by the hybrid Qdrant + reranking pipeline."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    document_title: str
    source_org: str
    source_type: Literal["markdown", "pdf"]
    section: str
    page: int | None = Field(default=None, ge=1)
    text: str
    source_url: str
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class Citation(BaseModel):
    """Verifiable citation referencing an indexed regulatory document fragment."""

    model_config = ConfigDict(extra="forbid")

    citation_id: str
    doc_id: str
    document_title: str
    source_org: str
    section: str
    page: int | None = Field(default=None, ge=1)
    excerpt: str
    score: float = Field(ge=0.0)
    source_url: str


class SQLQueryResult(BaseModel):
    """Result payload returned by the safe read-only DuckDB engine."""

    model_config = ConfigDict(extra="forbid")

    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int = Field(ge=0)
    truncated: bool = False
    execution_ms: float = Field(default=0.0, ge=0.0)


class NodeTrace(BaseModel):
    """Per-node structured execution telemetry for observability and debugging."""

    model_config = ConfigDict(extra="forbid")

    node: str
    status: Literal["ok", "error", "interrupted", "skipped"] = "ok"
    latency_ms: float = Field(default=0.0, ge=0.0)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    cost_eur: float = Field(default=0.0, ge=0.0)
    tools_called: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunTrace(BaseModel):
    """End-to-end structured execution trace exportable to JSONL, OTel, and Langfuse."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    session_id: str
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    route: RouteType | None = None
    provider: str
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    nodes: list[NodeTrace] = Field(default_factory=list)
    guardrails_triggered: list[str] = Field(default_factory=list)
    hitl_status: Literal["not_required", "awaiting_approval", "approved", "rejected", "edited"] = (
        "not_required"
    )


class HITLPendingReview(BaseModel):
    """Context presented to a human reviewer when LangGraph pauses at a critical checkpoint."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    session_id: str
    reason: str
    draft_answer: str
    citations: list[Citation] = Field(default_factory=list)
    executed_sql: str | None = None
    sql_row_count: int | None = None


class AgentResponse(BaseModel):
    """Canonical output returned by the LangGraph orchestrator and FastAPI endpoints."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    session_id: str
    status: RunStatus
    route: RouteType | None = None
    answer: str
    abstained: bool = False
    abstention_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    sql_result: SQLQueryResult | None = None
    hitl_review: HITLPendingReview | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)
    guardrail_notes: list[str] = Field(default_factory=list)
