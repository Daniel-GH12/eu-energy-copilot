"""High-level application service orchestrating LangGraph runs, streaming, HITL resume, and tracing."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from eu_energy_copilot.agents.graph import build_copilot_graph
from eu_energy_copilot.agents.nodes import CopilotNodes
from eu_energy_copilot.agents.state import CopilotState
from eu_energy_copilot.analytics.duckdb_client import ReadOnlyDuckDBClient
from eu_energy_copilot.analytics.sql_guard import SQLGuard
from eu_energy_copilot.analytics.text_to_sql import TextToSQLEngine
from eu_energy_copilot.config import Settings
from eu_energy_copilot.domain.exceptions import SessionNotFoundError
from eu_energy_copilot.domain.models import (
    AgentResponse,
    HITLDecision,
    HITLPendingReview,
    NodeTrace,
    RunTrace,
    SQLQueryResult,
    TokenUsage,
)
from eu_energy_copilot.llm.base import LLMProvider
from eu_energy_copilot.observability.tracer import TraceStore
from eu_energy_copilot.rag.retriever import HybridRetriever
from eu_energy_copilot.security.hitl_policy import HITLDecisionPolicy
from eu_energy_copilot.security.prompt_guard import PromptGuard


class CopilotService:
    """Facade wrapping the compiled LangGraph orchestrator, HITL checkpoints, and trace store."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMProvider,
        retriever: HybridRetriever,
        duckdb_client: ReadOnlyDuckDBClient,
        trace_store: TraceStore,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.retriever = retriever
        self.duckdb_client = duckdb_client
        self.trace_store = trace_store

        self.sql_guard = SQLGuard(max_rows=settings.sql_max_rows)
        self.prompt_guard = PromptGuard()
        self.hitl_policy = HITLDecisionPolicy(
            enabled=settings.enable_hitl,
            row_threshold=settings.hitl_row_threshold,
        )
        self.text_to_sql = TextToSQLEngine(
            llm=llm,
            duckdb_client=duckdb_client,
            max_retries=2,
        )
        self.nodes = CopilotNodes(
            llm=llm,
            retriever=retriever,
            text_to_sql=self.text_to_sql,
            prompt_guard=self.prompt_guard,
            hitl_policy=self.hitl_policy,
            sql_guard=self.sql_guard,
            settings=settings,
        )
        self.graph = build_copilot_graph(self.nodes, checkpointer=checkpointer)
        # Tracks suspended HITL runs: run_id -> (session_id, started_at)
        self._pending_runs: dict[str, tuple[str, datetime]] = {}

    def _build_initial_state(
        self,
        *,
        run_id: str,
        session_id: str,
        query: str,
        require_approval: bool,
    ) -> CopilotState:
        return CopilotState(
            run_id=run_id,
            session_id=session_id,
            user_query=query,
            sanitized_query=query,
            require_approval=require_approval,
            security_status="pending",
            security_reason=None,
            route=None,
            route_rationale=None,
            requires_human_approval=False,
            critical_reason=None,
            rag_chunks=[],
            rag_citations=[],
            rag_sufficient=False,
            rag_top_score=0.0,
            rag_abstention_reason=None,
            generated_sql=None,
            sql_result=None,
            sql_error=None,
            sql_attempts=0,
            sql_hitl_escalation=False,
            sql_hitl_reason=None,
            draft_answer="",
            verified_citation_ids=[],
            verification_status="pending",
            verification_issues=[],
            verify_retries=0,
            hitl_decision=None,
            hitl_edited_answer=None,
            hitl_reviewer_note=None,
            final_response=None,
            trace_events=[{"__reset__": True}],
            usage_records=[{"__reset__": True}],
            guardrail_notes=["__RESET__"],
        )

    def _extract_interrupt_review(self, result: dict[str, Any]) -> HITLPendingReview | None:
        interrupts = result.get("__interrupt__")
        if not interrupts:
            return None
        first = interrupts[0]
        payload = getattr(first, "value", first)
        if isinstance(payload, dict):
            return HITLPendingReview.model_validate(payload)
        return None

    def _record_trace(
        self,
        *,
        run_id: str,
        session_id: str,
        started_at: datetime,
        elapsed_ms: float,
        state: dict[str, Any],
        hitl_status: Literal["not_required", "awaiting_approval", "approved", "rejected", "edited"],
    ) -> RunTrace:
        nodes = [
            NodeTrace.model_validate(ev)
            for ev in (state.get("trace_events") or [])
            if isinstance(ev, dict) and not ev.get("__reset__")
        ]
        usage = TokenUsage()
        for rec in state.get("usage_records") or []:
            if isinstance(rec, dict) and not rec.get("__reset__"):
                usage = usage.add(TokenUsage.model_validate(rec))

        guardrails = [
            str(g) for g in (state.get("guardrail_notes") or []) if str(g) != "__RESET__"
        ]
        run_trace = RunTrace(
            run_id=run_id,
            session_id=session_id,
            started_at=started_at,
            finished_at=datetime.now(UTC),
            total_latency_ms=round(elapsed_ms, 2),
            route=state.get("route"),
            provider=self.llm.provider_name,
            model=self.llm.model_name,
            usage=usage,
            nodes=nodes,
            guardrails_triggered=guardrails,
            hitl_status=hitl_status,
        )
        self.trace_store.record(run_trace)
        return run_trace

    async def chat(
        self,
        query: str,
        *,
        session_id: str = "default",
        require_approval: bool = False,
    ) -> AgentResponse:
        """Execute a full multi-agent LangGraph turn (or pause cleanly at HITL interrupt)."""
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()

        initial_state = self._build_initial_state(
            run_id=run_id,
            session_id=session_id,
            query=query,
            require_approval=require_approval,
        )
        config = {"configurable": {"thread_id": session_id}}
        result: dict[str, Any] = await self.graph.ainvoke(initial_state, config=config)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        pending_review = self._extract_interrupt_review(result)
        if pending_review is not None:
            self._pending_runs[run_id] = (session_id, started_at)
            trace = self._record_trace(
                run_id=run_id,
                session_id=session_id,
                started_at=started_at,
                elapsed_ms=elapsed_ms,
                state=result,
                hitl_status="awaiting_approval",
            )
            sql_raw = result.get("sql_result")
            return AgentResponse(
                run_id=run_id,
                session_id=session_id,
                status="awaiting_approval",
                route=result.get("route"),
                answer=(
                    "Operación crítica pausada en punto de supervisión humana (HITL). "
                    "Revisa `hitl_review` y llama a `/api/v1/runs/{run_id}/resume` para aprobar, editar o rechazar."
                ),
                abstained=False,
                citations=pending_review.citations,
                sql_result=SQLQueryResult.model_validate(sql_raw) if sql_raw else None,
                hitl_review=pending_review,
                usage=trace.usage,
                latency_ms=elapsed_ms,
                guardrail_notes=trace.guardrails_triggered,
            )

        trace = self._record_trace(
            run_id=run_id,
            session_id=session_id,
            started_at=started_at,
            elapsed_ms=elapsed_ms,
            state=result,
            hitl_status="not_required",
        )
        resp = AgentResponse.model_validate(result["final_response"])
        return resp.model_copy(update={"latency_ms": elapsed_ms, "usage": trace.usage})

    async def resume_run(
        self,
        run_id: str,
        *,
        decision: HITLDecision,
        edited_answer: str | None = None,
        reviewer_note: str | None = None,
        session_id: str | None = None,
    ) -> AgentResponse:
        """Resume a suspended HITL LangGraph checkpoint with human approval, edit, or rejection."""
        pending = self._pending_runs.pop(run_id, None)
        resolved_session = pending[0] if pending else session_id
        started_at = pending[1] if pending else datetime.now(UTC)
        if not resolved_session:
            raise SessionNotFoundError(
                f"No pending HITL run found for run_id='{run_id}'.",
                details={"run_id": run_id},
            )

        t0 = time.perf_counter()
        config = {"configurable": {"thread_id": resolved_session}}
        resume_payload: dict[str, Any] = {
            "decision": decision,
            "edited_answer": edited_answer,
            "reviewer_note": reviewer_note,
        }
        result: dict[str, Any] = await self.graph.ainvoke(
            Command(resume=resume_payload),
            config=config,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        trace = self._record_trace(
            run_id=run_id,
            session_id=resolved_session,
            started_at=started_at,
            elapsed_ms=elapsed_ms,
            state=result,
            hitl_status=decision,
        )
        resp = AgentResponse.model_validate(result["final_response"])
        return resp.model_copy(update={"latency_ms": elapsed_ms, "usage": trace.usage})

    async def stream_chat(
        self,
        query: str,
        *,
        session_id: str = "default",
        require_approval: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream structured graph step events, answer deltas, and final response for SSE."""
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()

        yield {
            "event": "run_started",
            "data": {"run_id": run_id, "session_id": session_id},
        }

        initial_state = self._build_initial_state(
            run_id=run_id,
            session_id=session_id,
            query=query,
            require_approval=require_approval,
        )
        config = {"configurable": {"thread_id": session_id}}

        async for update in self.graph.astream(
            initial_state,
            config=config,
            stream_mode="updates",
        ):
            if not isinstance(update, dict):
                continue
            for node_name, node_output in update.items():
                if node_name == "__interrupt__":
                    first = node_output[0] if isinstance(node_output, (list, tuple)) else node_output
                    review_val = getattr(first, "value", first)
                    yield {"event": "hitl_interrupt", "data": review_val}
                else:
                    summary: dict[str, Any] = {"node": node_name}
                    if isinstance(node_output, dict):
                        if "route" in node_output and node_output["route"]:
                            summary["route"] = node_output["route"]
                        if "verification_status" in node_output:
                            summary["verification_status"] = node_output["verification_status"]
                        if "generated_sql" in node_output and node_output["generated_sql"]:
                            summary["sql"] = node_output["generated_sql"]
                    yield {"event": "node_completed", "data": summary}

        # Inspect final checkpoint state after stream finishes
        snapshot = await self.graph.aget_state(config)
        final_values: dict[str, Any] = dict(snapshot.values)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        pending_interrupts: list[Any] = []
        for task in getattr(snapshot, "tasks", ()) or ():
            pending_interrupts.extend(getattr(task, "interrupts", ()) or ())

        if pending_interrupts:
            review = HITLPendingReview.model_validate(pending_interrupts[0].value)
            self._pending_runs[run_id] = (session_id, started_at)
            trace = self._record_trace(
                run_id=run_id,
                session_id=session_id,
                started_at=started_at,
                elapsed_ms=elapsed_ms,
                state=final_values,
                hitl_status="awaiting_approval",
            )
            sql_raw = final_values.get("sql_result")
            response = AgentResponse(
                run_id=run_id,
                session_id=session_id,
                status="awaiting_approval",
                route=final_values.get("route"),
                answer=(
                    "Operación crítica pausada en punto de supervisión humana (HITL). "
                    "Revisa `hitl_review` y llama a `/api/v1/runs/{run_id}/resume`."
                ),
                abstained=False,
                citations=review.citations,
                sql_result=SQLQueryResult.model_validate(sql_raw) if sql_raw else None,
                hitl_review=review,
                usage=trace.usage,
                latency_ms=elapsed_ms,
                guardrail_notes=trace.guardrails_triggered,
            )
            yield {"event": "final_response", "data": response.model_dump(mode="json")}
            return

        trace = self._record_trace(
            run_id=run_id,
            session_id=session_id,
            started_at=started_at,
            elapsed_ms=elapsed_ms,
            state=final_values,
            hitl_status="not_required",
        )
        response = AgentResponse.model_validate(final_values["final_response"]).model_copy(
            update={"latency_ms": elapsed_ms, "usage": trace.usage}
        )

        # Emit clean word-chunked deltas for responsive SSE UX
        words = response.answer.split(" ")
        chunk_size = 8
        for i in range(0, len(words), chunk_size):
            piece = " ".join(words[i : i + chunk_size])
            if i + chunk_size < len(words):
                piece += " "
            yield {"event": "token", "data": {"delta": piece}}

        yield {"event": "final_response", "data": response.model_dump(mode="json")}

    def get_trace(self, run_id: str) -> RunTrace | None:
        return self.trace_store.get(run_id)

    def list_recent_traces(self, limit: int = 20) -> list[RunTrace]:
        return self.trace_store.list_recent(limit=limit)
