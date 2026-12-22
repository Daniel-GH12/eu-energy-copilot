"""LangGraph node implementations: guard, router, RAG, SQL, synthesizer, verifier, HITL, finalize."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Literal, cast

from langgraph.types import interrupt

from eu_energy_copilot.analytics.sql_guard import SQLGuard
from eu_energy_copilot.analytics.text_to_sql import TextToSQLEngine
from eu_energy_copilot.config import Settings
from eu_energy_copilot.domain.models import (
    AgentResponse,
    Citation,
    HITLPendingReview,
    LLMMessage,
    MessageRole,
    NodeTrace,
    RouteType,
    RunStatus,
    SQLQueryResult,
    TokenUsage,
)
from eu_energy_copilot.llm.base import LLMProvider
from eu_energy_copilot.llm.embeddings import normalize_text
from eu_energy_copilot.llm.providers import BudgetedLLMProvider
from eu_energy_copilot.rag.retriever import HybridRetriever
from eu_energy_copilot.security.hitl_policy import HITLDecisionPolicy
from eu_energy_copilot.security.prompt_guard import PromptGuard

from .prompts import ROUTER_SYSTEM_PROMPT, SYNTHESIZER_SYSTEM_PROMPT, VERIFIER_REPAIR_INSTRUCTION
from .state import CopilotState

_CITATION_TAG_RE = re.compile(r"\[C(\d+)\]")

_SQL_HINT_RE = re.compile(
    r"\b(?:media|promedio|average|mean|minimo|maximo|volatilidad|volatility|desviacion|stddev|spread|diferencial|cuantas\s+horas|how\s+many\s+hours|horas\s+negativas|precio\s+cero|cero\s+o\s+negativo|mensual|monthly|por\s+mes|top\s+\d+|compar[ae]|evolucion|datos?\s+de\s+202[45]|en\s+2024\s+y\s+2025|en\s+2024\s+vs\s+2025|demanda|demand|renovable|solar|eolica|wind|duckdb|sql|tabla)\b"
)
_RAG_HINT_RE = re.compile(
    r"\b(?:rd\s*446|446/2023|216/2014|circular\s*3/2020|2024/1747|reglamento|normativa|regulacion|ley|decreto|metodologia|peajes|cargos|bono\s+social|esios|indicador\s*1001|20:15|euphemia|sdac|mibel|cfd|ppa|contracts?\s+for\s+difference|servicios\s+de\s+ajuste|perdidas|horarios?\s+(?:de\s+)?(?:p1|p2|p3|2\.0td)|cesta\s+de\s+futuros|omip|como\s+funciona|por\s+que|explica|explain|methodology|rules?|regulation)\b"
)
_ENERGY_DOMAIN_RE = re.compile(
    r"\b(?:pvpc|spot|omie|ree|esios|cnmc|mibel|sdac|omip|2\.0td|p1|p2|p3|punta|llano|valle|electric\w*|energia|energy|tariff|tarifa|peajes|cargos|futuros|renovabl\w*|solar|eolic\w*|wind|mwh|kwh|cfd|ppa|bono\s+social|446/2023|3/2020|2024/1747|euphemia|demanda|volatilidad|spread|diferencial)\b"
)


def _node_trace_dict(
    node: str,
    *,
    start_ts: float,
    status: Literal["ok", "error", "interrupted", "skipped"] = "ok",
    usage: TokenUsage | None = None,
    tools_called: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    u = usage or TokenUsage()
    trace = NodeTrace(
        node=node,
        status=status,
        latency_ms=round((time.perf_counter() - start_ts) * 1000.0, 2),
        tokens_in=u.prompt_tokens,
        tokens_out=u.completion_tokens,
        cost_eur=u.estimated_cost_eur,
        tools_called=tools_called or [],
        metadata=metadata or {},
    )
    return trace.model_dump(mode="json")


def _aggregate_usage(usage_records: list[dict[str, Any]]) -> TokenUsage:
    total = TokenUsage()
    for rec in usage_records:
        total = total.add(TokenUsage.model_validate(rec))
    return total


def _heuristic_route(query: str) -> tuple[RouteType, str]:
    """Deterministic routing fallback if LLM emits invalid JSON."""
    norm = normalize_text(query)
    if not _ENERGY_DOMAIN_RE.search(norm):
        return "out_of_scope", "Heuristic fallback: query outside Spanish/EU electricity domain."
    has_sql = bool(_SQL_HINT_RE.search(norm))
    has_rag = bool(_RAG_HINT_RE.search(norm))
    if has_sql and has_rag:
        return "hybrid", "Heuristic fallback: combines regulatory rules and quantitative data."
    if has_sql:
        return "sql_only", "Heuristic fallback: quantitative analytics over Spot/PVPC marts."
    return "rag_only", "Heuristic fallback: regulatory/documentary energy question."


def _parse_router_json(raw: str, query: str) -> tuple[RouteType, str]:
    text = raw.strip()
    candidate: dict[str, Any] | None = None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            candidate = parsed
    except json.JSONDecodeError:
        s = text.find("{")
        e = text.rfind("}")
        if s != -1 and e > s:
            try:
                parsed2 = json.loads(text[s : e + 1])
                if isinstance(parsed2, dict):
                    candidate = parsed2
            except json.JSONDecodeError:
                candidate = None

    if candidate and candidate.get("route") in {"rag_only", "sql_only", "hybrid", "out_of_scope"}:
        route: RouteType = candidate["route"]
        rationale = str(candidate.get("rationale") or "LLM router classification.")
        return route, rationale
    return _heuristic_route(query)


def _trim_history(history: list[dict[str, str]], max_messages: int = 8) -> list[dict[str, str]]:
    if len(history) <= max_messages:
        return history
    return history[-max_messages:]


def _history_to_messages(history: list[dict[str, str]], limit: int = 4) -> list[LLMMessage]:
    out: list[LLMMessage] = []
    for item in history[-limit:]:
        role_raw = item.get("role", "user")
        role: MessageRole = (
            cast(MessageRole, role_raw)
            if role_raw in {"system", "user", "assistant"}
            else "user"
        )
        out.append(LLMMessage(role=role, content=str(item.get("content", ""))))
    return out


class CopilotNodes:
    """Container of all LangGraph node callables bound to real domain services."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        retriever: HybridRetriever,
        text_to_sql: TextToSQLEngine,
        prompt_guard: PromptGuard,
        hitl_policy: HITLDecisionPolicy,
        sql_guard: SQLGuard,
        settings: Settings,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.text_to_sql = text_to_sql
        self.prompt_guard = prompt_guard
        self.hitl_policy = hitl_policy
        self.sql_guard = sql_guard
        self.settings = settings

    async def input_guard(self, state: CopilotState) -> dict[str, Any]:
        """Validate input against prompt injection rules and check FinOps session budget."""
        start = time.perf_counter()
        query = state.get("user_query", "")
        session_id = state.get("session_id", "default")
        trimmed_history = _trim_history(list(state.get("history") or []), max_messages=8)

        guard_res = self.prompt_guard.inspect(query)
        if not guard_res.allowed:
            reason = (
                f"Blocked by prompt security guardrail ({', '.join(guard_res.matched_rules)})."
            )
            return {
                "sanitized_query": guard_res.sanitized_input,
                "history": trimmed_history,
                "security_status": "blocked_injection",
                "security_reason": reason,
                "guardrail_notes": [reason],
                "trace_events": [
                    _node_trace_dict(
                        "input_guard",
                        start_ts=start,
                        status="ok",
                        metadata={"allowed": False, "matched_rules": guard_res.matched_rules},
                    )
                ],
            }

        # Proactive FinOps session ceiling check when using BudgetedLLMProvider
        if isinstance(self.llm, BudgetedLLMProvider):
            session_usage = self.llm.budget_tracker.get_session_usage(session_id)
            if (
                session_usage.total_tokens >= self.settings.max_tokens_per_session
                or session_usage.estimated_cost_eur >= self.settings.max_eur_per_session
            ):
                reason = f"FinOps session budget limit reached for session '{session_id}'."
                return {
                    "sanitized_query": guard_res.sanitized_input,
                    "history": trimmed_history,
                    "security_status": "budget_exceeded",
                    "security_reason": reason,
                    "guardrail_notes": [reason],
                    "trace_events": [
                        _node_trace_dict(
                            "input_guard",
                            start_ts=start,
                            status="ok",
                            metadata={"allowed": False, "reason": "budget_exceeded"},
                        )
                    ],
                }

        return {
            "sanitized_query": guard_res.sanitized_input,
            "history": trimmed_history,
            "security_status": "ok",
            "security_reason": None,
            "trace_events": [
                _node_trace_dict(
                    "input_guard",
                    start_ts=start,
                    status="ok",
                    metadata={"allowed": True, "history_len": len(trimmed_history)},
                )
            ],
        }

    async def safe_refusal(self, state: CopilotState) -> dict[str, Any]:
        """Return a safe refusal response without invoking tools or leaking system internals."""
        start = time.perf_counter()
        sec_status = state.get("security_status", "blocked_injection")
        sec_reason = state.get("security_reason") or "Security guardrail triggered."
        if sec_status == "budget_exceeded":
            msg = (
                "Se ha alcanzado el límite de presupuesto FinOps configurado para esta sesión. "
                "Inicia una nueva sesión o ajusta los límites en la configuración."
            )
        else:
            msg = (
                "La solicitud ha sido bloqueada por los guardrails de seguridad "
                "(detección de prompt injection o intento de SQL no permitido). "
                "Formula una consulta legítima sobre regulación eléctrica ES/UE o datos Spot vs. PVPC."
            )

        usage = _aggregate_usage(list(state.get("usage_records") or []))
        resp = AgentResponse(
            run_id=state["run_id"],
            session_id=state["session_id"],
            status="blocked",
            route=None,
            answer=msg,
            abstained=True,
            abstention_reason=sec_reason,
            citations=[],
            sql_result=None,
            usage=usage,
            guardrail_notes=list(state.get("guardrail_notes") or []),
        )
        return {
            "final_response": resp.model_dump(mode="json"),
            "trace_events": [_node_trace_dict("safe_refusal", start_ts=start)],
        }

    async def router(self, state: CopilotState) -> dict[str, Any]:
        """Classify intent (rag_only | sql_only | hybrid | out_of_scope) and assess HITL policy."""
        start = time.perf_counter()
        query = state.get("sanitized_query") or state["user_query"]
        session_id = state["session_id"]

        history_msgs = _history_to_messages(list(state.get("history") or []), limit=4)
        messages = [
            LLMMessage(role="system", content=ROUTER_SYSTEM_PROMPT),
            *history_msgs,
            LLMMessage(role="user", content=query),
        ]
        llm_resp = await self.llm.generate(
            messages,
            max_tokens=160,
            temperature=0.0,
            json_mode=True,
            session_id=session_id,
        )
        route, rationale = _parse_router_json(llm_resp.content, query)

        # Evaluate critical-operation HITL policy upfront
        hitl_assessment = self.hitl_policy.assess_query(
            query,
            require_approval=bool(state.get("require_approval", False)),
        )
        notes: list[str] = []
        if hitl_assessment.requires_approval and hitl_assessment.reason:
            notes.append(f"HITL flagged: {hitl_assessment.reason}")

        return {
            "route": route,
            "route_rationale": rationale,
            "requires_human_approval": hitl_assessment.requires_approval,
            "critical_reason": hitl_assessment.reason,
            "guardrail_notes": notes,
            "usage_records": [llm_resp.usage.model_dump(mode="json")],
            "trace_events": [
                _node_trace_dict(
                    "router",
                    start_ts=start,
                    usage=llm_resp.usage,
                    metadata={
                        "route": route,
                        "rationale": rationale,
                        "requires_human_approval": hitl_assessment.requires_approval,
                    },
                )
            ],
        }

    async def rag_agent(self, state: CopilotState) -> dict[str, Any]:
        """Execute hybrid Qdrant retrieval (dense + BM25 RRF + reranking) with citation extraction."""
        start = time.perf_counter()
        query = state.get("sanitized_query") or state["user_query"]
        outcome = self.retriever.retrieve(query)

        notes: list[str] = []
        if not outcome.sufficient_evidence and outcome.abstention_reason:
            notes.append(f"RAG abstention gate: {outcome.abstention_reason}")

        return {
            "rag_chunks": [c.model_dump(mode="json") for c in outcome.chunks],
            "rag_citations": [c.model_dump(mode="json") for c in outcome.citations],
            "rag_sufficient": outcome.sufficient_evidence,
            "rag_top_score": outcome.top_score,
            "rag_abstention_reason": outcome.abstention_reason,
            "guardrail_notes": notes,
            "trace_events": [
                _node_trace_dict(
                    "rag_agent",
                    start_ts=start,
                    tools_called=["search_regulation_docs"],
                    metadata={
                        "chunks_returned": len(outcome.chunks),
                        "sufficient_evidence": outcome.sufficient_evidence,
                        "top_score": outcome.top_score,
                    },
                )
            ],
        }

    async def sql_agent(self, state: CopilotState) -> dict[str, Any]:
        """Execute schema-grounded read-only Text-to-SQL with bounded self-repair over DuckDB."""
        start = time.perf_counter()
        query = state.get("sanitized_query") or state["user_query"]
        session_id = state["session_id"]
        history_msgs = _history_to_messages(list(state.get("history") or []), limit=4)

        outcome = await self.text_to_sql.run(
            query,
            session_id=session_id,
            history_context=history_msgs,
        )

        notes: list[str] = []
        sql_hitl_escalation = False
        sql_hitl_reason: str | None = None
        if outcome.error:
            notes.append(f"SQL agent error after {outcome.attempts} attempt(s): {outcome.error}")
        elif outcome.result is not None:
            escalation = self.hitl_policy.assess_sql_result(outcome.result.row_count)
            if escalation.requires_approval:
                sql_hitl_escalation = True
                sql_hitl_reason = escalation.reason
                if escalation.reason:
                    notes.append(f"HITL escalated by SQL result size: {escalation.reason}")

        return {
            "generated_sql": outcome.sql,
            "sql_result": outcome.result.model_dump(mode="json") if outcome.result else None,
            "sql_error": outcome.error,
            "sql_attempts": outcome.attempts,
            "sql_hitl_escalation": sql_hitl_escalation,
            "sql_hitl_reason": sql_hitl_reason,
            "guardrail_notes": notes,
            "usage_records": [outcome.usage.model_dump(mode="json")],
            "trace_events": [
                _node_trace_dict(
                    "sql_agent",
                    start_ts=start,
                    status="ok" if outcome.result is not None else "error",
                    usage=outcome.usage,
                    tools_called=["query_energy_sql"],
                    metadata={
                        "attempts": outcome.attempts,
                        "row_count": outcome.result.row_count if outcome.result else 0,
                        "sql": outcome.sql,
                        "error": outcome.error,
                    },
                )
            ],
        }

    async def synthesizer(self, state: CopilotState) -> dict[str, Any]:
        """Synthesize grounded answer combining regulatory citations and/or DuckDB SQL results."""
        start = time.perf_counter()
        route = state.get("route")
        rag_sufficient = bool(state.get("rag_sufficient", False))
        rag_chunks = list(state.get("rag_chunks") or [])
        rag_citations = list(state.get("rag_citations") or [])
        sql_result_raw = state.get("sql_result")

        # Short-circuit without wasting tokens if required upstream evidence is completely absent
        if (
            (route == "rag_only" and not rag_sufficient)
            or (route == "sql_only" and sql_result_raw is None)
            or (route == "hybrid" and not rag_sufficient and sql_result_raw is None)
        ):
            return {
                "draft_answer": "INSUFFICIENT_EVIDENCE",
                "trace_events": [
                    _node_trace_dict(
                        "synthesizer",
                        start_ts=start,
                        status="skipped",
                        metadata={"reason": "no_upstream_evidence"},
                    )
                ],
            }

        context_sections: list[str] = []
        if rag_sufficient and rag_chunks:
            doc_blocks: list[str] = []
            for idx, (chunk, cit) in enumerate(zip(rag_chunks, rag_citations, strict=False), start=1):
                cid = cit.get("citation_id", f"C{idx}")
                page_str = f"p. {chunk['page']}" if chunk.get("page") else "Markdown"
                doc_blocks.append(
                    f"[{cid}] {chunk['document_title']} ({chunk['source_org']}) | "
                    f"Section: {chunk['section']} | {page_str}\n{chunk['text']}"
                )
            context_sections.append(
                self.prompt_guard.frame_untrusted_context(
                    "REGULATORY_EVIDENCE", "\n\n---\n\n".join(doc_blocks)
                )
            )

        if sql_result_raw is not None:
            sql_res = SQLQueryResult.model_validate(sql_result_raw)
            preview_rows = sql_res.rows[:25]
            sql_text = (
                f"Executed Read-Only SQL: {sql_res.sql}\n"
                f"Columns: {', '.join(sql_res.columns)}\n"
                f"Row Count: {sql_res.row_count} (truncated={sql_res.truncated})\n"
                f"Rows (JSON): {json.dumps(preview_rows, ensure_ascii=False)}"
            )
            context_sections.append(
                self.prompt_guard.frame_untrusted_context("SQL_ANALYTICS_RESULT", sql_text)
            )

        query = state.get("sanitized_query") or state["user_query"]
        history_msgs = _history_to_messages(list(state.get("history") or []), limit=4)

        user_prompt = (
            f"User question:\n{query}\n\n"
            f"Available grounded context:\n{'\n\n'.join(context_sections)}"
        )
        issues = list(state.get("verification_issues") or [])
        if issues and int(state.get("verify_retries", 0)) > 0:
            valid_ids = ", ".join(f"[{c['citation_id']}]" for c in rag_citations) or "none"
            user_prompt += "\n\n" + VERIFIER_REPAIR_INSTRUCTION.format(
                issues="\n".join(f"- {i}" for i in issues),
                valid_ids=valid_ids,
            )

        messages = [
            LLMMessage(role="system", content=SYNTHESIZER_SYSTEM_PROMPT),
            *history_msgs,
            LLMMessage(role="user", content=user_prompt),
        ]
        llm_resp = await self.llm.generate(
            messages,
            max_tokens=self.settings.llm_max_output_tokens,
            temperature=self.settings.llm_temperature,
            session_id=state["session_id"],
        )

        return {
            "draft_answer": llm_resp.content.strip(),
            "usage_records": [llm_resp.usage.model_dump(mode="json")],
            "trace_events": [
                _node_trace_dict(
                    "synthesizer",
                    start_ts=start,
                    usage=llm_resp.usage,
                    metadata={"retry_attempt": int(state.get("verify_retries", 0))},
                )
            ],
        }

    async def verifier(self, state: CopilotState) -> dict[str, Any]:
        """Deterministic grounding guardrail verifying citations, SQL safety, and abstention."""
        start = time.perf_counter()
        route = state.get("route")
        draft = (state.get("draft_answer") or "").strip()
        rag_sufficient = bool(state.get("rag_sufficient", False))
        rag_citations = list(state.get("rag_citations") or [])
        sql_result_raw = state.get("sql_result")
        retries = int(state.get("verify_retries", 0))

        issues: list[str] = []
        notes: list[str] = []

        # 1. Explicit abstention or missing required evidence
        if not draft or "INSUFFICIENT_EVIDENCE" in draft:
            reason = (
                state.get("rag_abstention_reason")
                or state.get("sql_error")
                or "Insufficient verified evidence to answer reliably."
            )
            notes.append(f"Verifier abstained: {reason}")
            return {
                "verification_status": "abstain",
                "verification_issues": [reason],
                "guardrail_notes": notes,
                "trace_events": [
                    _node_trace_dict(
                        "verifier",
                        start_ts=start,
                        metadata={"decision": "abstain", "reason": reason},
                    )
                ],
            }

        # 2. Verify SQL safety (defense in depth)
        if sql_result_raw is not None:
            sql_res = SQLQueryResult.model_validate(sql_result_raw)
            try:
                self.sql_guard.validate_and_sanitize(sql_res.sql)
            except Exception as exc:
                issues.append(f"SQL safety re-verification failed: {exc}")

        # 3. Verify citation IDs whenever RAG evidence was used
        valid_ids = {str(c["citation_id"]) for c in rag_citations}
        found_nums = _CITATION_TAG_RE.findall(draft)
        cited_ids = list(dict.fromkeys(f"C{n}" for n in found_nums))

        if rag_sufficient and rag_citations:
            invalid_cited = [cid for cid in cited_ids if cid not in valid_ids]
            if invalid_cited:
                issues.append(
                    f"Fabricated citation IDs referenced in draft: {', '.join(invalid_cited)}."
                )
            if not cited_ids:
                issues.append(
                    "Answer uses regulatory context but omitted mandatory inline citation anchors like [C1]."
                )
        elif cited_ids:
            # SQL-only answer should not invent documentary citation tags
            issues.append(
                f"Citation anchors ({', '.join(cited_ids)}) used without documentary RAG evidence."
            )

        # Combine upfront and SQL-triggered HITL flags
        needs_hitl = bool(state.get("requires_human_approval", False)) or bool(
            state.get("sql_hitl_escalation", False)
        )
        critical_reason = state.get("critical_reason") or state.get("sql_hitl_reason")

        if issues:
            if retries < 1:
                notes.append(f"Verifier triggered synthesis repair: {'; '.join(issues)}")
                return {
                    "verification_status": "needs_retry",
                    "verification_issues": issues,
                    "verify_retries": retries + 1,
                    "requires_human_approval": needs_hitl,
                    "critical_reason": critical_reason,
                    "guardrail_notes": notes,
                    "trace_events": [
                        _node_trace_dict(
                            "verifier",
                            start_ts=start,
                            metadata={"decision": "needs_retry", "issues": issues},
                        )
                    ],
                }
            # After exhausting repair retry, refuse rather than releasing unverified citations
            if route == "rag_only" or any("Fabricated" in i or "SQL safety" in i for i in issues):
                reason = f"Verification failed after retry: {'; '.join(issues)}"
                notes.append(reason)
                return {
                    "verification_status": "abstain",
                    "verification_issues": issues,
                    "requires_human_approval": needs_hitl,
                    "critical_reason": critical_reason,
                    "guardrail_notes": notes,
                    "trace_events": [
                        _node_trace_dict(
                            "verifier",
                            start_ts=start,
                            metadata={"decision": "abstain", "issues": issues},
                        )
                    ],
                }

        return {
            "verification_status": "passed",
            "verification_issues": [],
            "verified_citation_ids": [cid for cid in cited_ids if cid in valid_ids],
            "requires_human_approval": needs_hitl,
            "critical_reason": critical_reason,
            "trace_events": [
                _node_trace_dict(
                    "verifier",
                    start_ts=start,
                    metadata={
                        "decision": "passed",
                        "verified_citations": len(cited_ids),
                        "requires_human_approval": needs_hitl,
                    },
                )
            ],
        }

    async def abstain_node(self, state: CopilotState) -> dict[str, Any]:
        """Return an honest, grounded abstention instead of hallucinating."""
        start = time.perf_counter()
        route = state.get("route")
        existing_issues = state.get("verification_issues") or []
        first_issue = existing_issues[0] if existing_issues else None
        reason = (
            state.get("rag_abstention_reason")
            or state.get("sql_error")
            or first_issue
            or (
                "La consulta queda fuera del ámbito del sector eléctrico español/europeo "
                "y de los documentos/marts indexados."
                if route == "out_of_scope"
                else "No existe evidencia documental ni analítica suficiente para responder con garantías."
            )
        )
        answer = (
            "No puedo responder a esta pregunta con garantías porque no dispongo de evidencia "
            f"verificable suficiente en el corpus regulatorio ni en la base analítica DuckDB. "
            f"Motivo: {reason}"
        )
        usage = _aggregate_usage(list(state.get("usage_records") or []))
        resp = AgentResponse(
            run_id=state["run_id"],
            session_id=state["session_id"],
            status="abstained",
            route=route,
            answer=answer,
            abstained=True,
            abstention_reason=str(reason),
            citations=[],
            sql_result=(
                SQLQueryResult.model_validate(state["sql_result"])
                if state.get("sql_result")
                else None
            ),
            usage=usage,
            guardrail_notes=list(state.get("guardrail_notes") or []),
        )
        return {
            "final_response": resp.model_dump(mode="json"),
            "trace_events": [
                _node_trace_dict(
                    "abstain_node",
                    start_ts=start,
                    metadata={"reason": str(reason)},
                )
            ],
        }

    async def human_review(self, state: CopilotState) -> dict[str, Any]:
        """Native LangGraph interrupt() checkpoint pausing critical runs for human approval."""
        start = time.perf_counter()
        citations = self._select_citations(state)
        sql_raw = state.get("sql_result")
        sql_res = SQLQueryResult.model_validate(sql_raw) if sql_raw else None

        review = HITLPendingReview(
            run_id=state["run_id"],
            session_id=state["session_id"],
            reason=state.get("critical_reason") or "Critical operation requires human approval.",
            draft_answer=state.get("draft_answer", ""),
            citations=citations,
            executed_sql=sql_res.sql if sql_res else None,
            sql_row_count=sql_res.row_count if sql_res else None,
        )

        # Suspend graph execution until resumed with Command(resume={decision, edited_answer, reviewer_note})
        human_payload: Any = interrupt(review.model_dump(mode="json"))

        decision_raw = "approved"
        edited_answer: str | None = None
        reviewer_note: str | None = None
        if isinstance(human_payload, dict):
            decision_raw = str(human_payload.get("decision", "approved"))
            if human_payload.get("edited_answer"):
                edited_answer = str(human_payload["edited_answer"])
            if human_payload.get("reviewer_note"):
                reviewer_note = str(human_payload["reviewer_note"])

        decision = (
            decision_raw if decision_raw in {"approved", "rejected", "edited"} else "approved"
        )
        note = f"HITL human review completed: decision={decision}"
        if reviewer_note:
            note += f" ({reviewer_note})"

        return {
            "hitl_decision": decision,
            "hitl_edited_answer": edited_answer,
            "hitl_reviewer_note": reviewer_note,
            "guardrail_notes": [note],
            "trace_events": [
                _node_trace_dict(
                    "human_review",
                    start_ts=start,
                    metadata={"decision": decision, "has_edit": edited_answer is not None},
                )
            ],
        }

    async def finalize(self, state: CopilotState) -> dict[str, Any]:
        """Package final verified response and append turn to session memory history."""
        start = time.perf_counter()
        hitl_decision = state.get("hitl_decision")
        usage = _aggregate_usage(list(state.get("usage_records") or []))
        citations = self._select_citations(state)
        sql_raw = state.get("sql_result")
        sql_res = SQLQueryResult.model_validate(sql_raw) if sql_raw else None

        status: RunStatus
        if hitl_decision == "rejected":
            note = state.get("hitl_reviewer_note") or "Rechazado por supervisor humano."
            final_answer = f"La publicación de este informe crítico fue rechazada en revisión humana. Motivo: {note}"
            status = "rejected"
        elif hitl_decision == "edited" and state.get("hitl_edited_answer"):
            final_answer = str(state["hitl_edited_answer"])
            status = "completed"
        else:
            final_answer = state.get("draft_answer", "")
            status = "completed"

        updated_history = _trim_history(
            [
                *list(state.get("history") or []),
                {"role": "user", "content": state.get("sanitized_query") or state["user_query"]},
                {"role": "assistant", "content": final_answer},
            ],
            max_messages=8,
        )

        resp = AgentResponse(
            run_id=state["run_id"],
            session_id=state["session_id"],
            status=status,
            route=state.get("route"),
            answer=final_answer,
            abstained=False,
            abstention_reason=None,
            citations=citations,
            sql_result=sql_res,
            hitl_review=None,
            usage=usage,
            guardrail_notes=list(state.get("guardrail_notes") or []),
        )
        return {
            "history": updated_history,
            "final_response": resp.model_dump(mode="json"),
            "trace_events": [
                _node_trace_dict(
                    "finalize",
                    start_ts=start,
                    metadata={"status": status, "citations_count": len(citations)},
                )
            ],
        }

    @staticmethod
    def _select_citations(state: CopilotState) -> list[Citation]:
        raw_cits = [Citation.model_validate(c) for c in (state.get("rag_citations") or [])]
        verified_ids = set(state.get("verified_citation_ids") or [])
        if verified_ids:
            filtered = [c for c in raw_cits if c.citation_id in verified_ids]
            if filtered:
                return filtered
        return raw_cits
