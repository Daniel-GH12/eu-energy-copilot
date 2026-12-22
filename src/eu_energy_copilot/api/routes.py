"""Async FastAPI route handlers including SSE streaming, HITL resume, health, and observability."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from eu_energy_copilot import __version__
from eu_energy_copilot.agents.service import CopilotService
from eu_energy_copilot.api.schemas import (
    AnalyticsSchemaResponse,
    ChatRequest,
    CorpusCatalogResponse,
    HealthResponse,
    HITLResumeRequest,
    TraceListResponse,
)
from eu_energy_copilot.domain.exceptions import SessionNotFoundError
from eu_energy_copilot.domain.models import AgentResponse, RunTrace

router = APIRouter()


def get_copilot_service(request: Request) -> CopilotService:
    """FastAPI dependency resolving the active CopilotService from app state."""
    service: CopilotService = request.app.state.copilot_service
    return service


ServiceDep = Annotated[CopilotService, Depends(get_copilot_service)]


@router.get("/health", response_model=HealthResponse, tags=["health"])
async def health(service: ServiceDep) -> HealthResponse:
    """Fast liveness probe confirming the API process and orchestrator are initialized."""
    return HealthResponse(
        status="ok",
        version=__version__,
        environment=service.settings.app_env,
        provider=service.llm.provider_name,
        model=service.llm.model_name,
        components={"api": True},
    )


@router.get("/ready", response_model=HealthResponse, tags=["health"])
async def ready(service: ServiceDep) -> JSONResponse:
    """Deep readiness probe checking DuckDB read-only marts, Qdrant index, and LLM reachability."""
    duckdb_ok = service.duckdb_client.health_check()
    qdrant_ok = service.retriever.store.health_check()
    llm_ok = await service.llm.health_check()

    core_ready = duckdb_ok and qdrant_ok
    payload = HealthResponse(
        status="ok" if (core_ready and llm_ok) else "degraded",
        version=__version__,
        environment=service.settings.app_env,
        provider=service.llm.provider_name,
        model=service.llm.model_name,
        components={
            "duckdb": duckdb_ok,
            "qdrant": qdrant_ok,
            "llm_provider": llm_ok,
        },
    )
    status_code = 200 if core_ready else 503
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


@router.post("/api/v1/chat", response_model=AgentResponse, tags=["agent"])
async def chat(
    body: ChatRequest,
    service: ServiceDep,
) -> AgentResponse:
    """Run the full LangGraph multi-agent workflow (or pause cleanly for HITL approval)."""
    return await service.chat(
        body.query,
        session_id=body.session_id,
        require_approval=body.require_approval,
    )


def _format_sse(event: str, data: dict[str, Any]) -> str:
    encoded = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {encoded}\n\n"


@router.post("/api/v1/chat/stream", tags=["agent"])
async def chat_stream(
    body: ChatRequest,
    service: ServiceDep,
) -> StreamingResponse:
    """Stream real-time LangGraph step updates, token deltas, HITL interrupts, and final response via SSE."""

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for item in service.stream_chat(
                body.query,
                session_id=body.session_id,
                require_approval=body.require_approval,
            ):
                yield _format_sse(str(item["event"]), dict(item["data"]))
        except Exception as exc:
            error_payload = {
                "code": getattr(exc, "code", "stream_error"),
                "message": str(exc),
            }
            yield _format_sse("error", error_payload)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/v1/runs/{run_id}/resume", response_model=AgentResponse, tags=["hitl"])
async def resume_hitl_run(
    run_id: str,
    body: HITLResumeRequest,
    service: ServiceDep,
) -> AgentResponse:
    """Resume a paused Human-in-the-Loop (HITL) run with approved, edited, or rejected decision."""
    return await service.resume_run(
        run_id,
        decision=body.decision,
        edited_answer=body.edited_answer,
        reviewer_note=body.reviewer_note,
        session_id=body.session_id,
    )


@router.get("/api/v1/traces", response_model=TraceListResponse, tags=["observability"])
async def list_traces(
    service: ServiceDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> TraceListResponse:
    """Return recent structured execution traces (node latencies, tools, tokens, EUR costs)."""
    traces = service.list_recent_traces(limit=limit)
    return TraceListResponse(count=len(traces), traces=traces)


@router.get("/api/v1/traces/{run_id}", response_model=RunTrace, tags=["observability"])
async def get_trace(
    run_id: str,
    service: ServiceDep,
) -> RunTrace:
    """Inspect a specific execution trace by run_id."""
    trace = service.get_trace(run_id)
    if trace is None:
        raise SessionNotFoundError(
            f"Trace not found for run_id='{run_id}'.",
            details={"run_id": run_id},
        )
    return trace


@router.get("/api/v1/corpus", response_model=CorpusCatalogResponse, tags=["knowledge"])
async def list_corpus(service: ServiceDep) -> CorpusCatalogResponse:
    """List all indexed Spanish/EU electricity regulatory documents in Qdrant."""
    docs = service.retriever.list_indexed_documents()
    return CorpusCatalogResponse(document_count=len(docs), documents=docs)


@router.get("/api/v1/analytics/schema", response_model=AnalyticsSchemaResponse, tags=["analytics"])
async def analytics_schema(service: ServiceDep) -> AnalyticsSchemaResponse:
    """Introspect live read-only DuckDB energy marts schema and coverage metadata."""
    return AnalyticsSchemaResponse(
        summary=service.duckdb_client.get_schema_summary(),
        markdown=service.duckdb_client.get_schema_context_markdown(),
    )
