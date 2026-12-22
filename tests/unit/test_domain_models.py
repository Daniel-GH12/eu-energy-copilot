"""Unit tests for strict Pydantic v2 domain models and structured exception payloads."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from eu_energy_copilot.domain.exceptions import SQLSafetyError
from eu_energy_copilot.domain.models import AgentResponse, Citation, TokenUsage


@pytest.mark.unit
def test_token_usage_addition_and_strict_extra_forbid() -> None:
    u1 = TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150, estimated_cost_eur=0.001)
    u2 = TokenUsage(prompt_tokens=200, completion_tokens=100, total_tokens=300, estimated_cost_eur=0.002)
    total = u1.add(u2)
    assert total.prompt_tokens == 300
    assert total.completion_tokens == 150
    assert total.total_tokens == 450
    assert total.estimated_cost_eur == 0.003

    with pytest.raises(ValidationError):
        Citation(
            citation_id="C1",
            doc_id="rd_446_2023",
            document_title="RD 446/2023",
            source_org="BOE",
            section="Art. 1",
            page=1,
            excerpt="Texto",
            score=0.9,
            source_url="https://boe.es",
            unexpected_field="boom",  # type: ignore[call-arg]
        )


@pytest.mark.unit
def test_structured_error_payload_and_agent_response() -> None:
    err = SQLSafetyError("Blocked DROP statement", details={"node_type": "Drop"})
    payload = err.to_dict()
    assert err.http_status == 400
    assert payload["error"]["code"] == "sql_safety_violation"
    assert payload["error"]["details"]["node_type"] == "Drop"

    resp = AgentResponse(
        run_id="run-1",
        session_id="sess-1",
        status="abstained",
        route="rag_only",
        answer="No hay evidencia suficiente.",
        abstained=True,
        abstention_reason="Score below threshold",
    )
    assert resp.abstained is True
    assert resp.citations == []
