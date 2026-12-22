"""Integration tests for FastAPI async REST endpoints, SSE streaming, HITL HTTP resume, and error handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from tests.integration.test_langgraph_orchestrator import ScriptedEnergyLLM

from eu_energy_copilot.agents.service import CopilotService
from eu_energy_copilot.analytics.duckdb_client import ReadOnlyDuckDBClient
from eu_energy_copilot.api.app import create_app
from eu_energy_copilot.config import Settings
from eu_energy_copilot.llm.embeddings import LexicalSVDEmbeddingProvider
from eu_energy_copilot.observability.exporters import JSONLTraceExporter
from eu_energy_copilot.observability.tracer import TraceStore
from eu_energy_copilot.rag.chunker import StructuredChunker
from eu_energy_copilot.rag.qdrant_store import QdrantHybridStore
from eu_energy_copilot.rag.reranker import HybridCalibratedReranker
from eu_energy_copilot.rag.retriever import HybridRetriever


def _parse_sse_events(body_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body_text.strip().split("\n\n"):
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[7:].strip()
            elif line.startswith("data: "):
                data_line = line[6:].strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


@pytest.fixture(scope="module")
def api_retriever() -> HybridRetriever:
    chunker = StructuredChunker(max_chars=850, overlap_chars=140)
    _, chunks = chunker.load_and_chunk_corpus(Path("data/corpus"))
    encoder = LexicalSVDEmbeddingProvider(dimension=128)
    store = QdrantHybridStore(
        collection_name="test_api_reg",
        dense_encoder=encoder,
        in_memory=True,
    )
    store.index_chunks(chunks, recreate=True)
    return HybridRetriever(
        store=store,
        reranker=HybridCalibratedReranker(),
        top_k=4,
        prefetch_limit=10,
        min_rerank_score=0.22,
    )


@pytest.mark.integration
async def test_fastapi_health_chat_sse_hitl_traces_and_validation(
    api_retriever: HybridRetriever,
    duckdb_client: ReadOnlyDuckDBClient,
    tmp_path: Path,
) -> None:
    ckpt_file = tmp_path / "api_checkpoints.sqlite"
    async with AsyncSqliteSaver.from_conn_string(str(ckpt_file)) as saver:
        settings = Settings(_env_file=None, app_env="test", enable_hitl=True)  # type: ignore[call-arg]
        trace_store = TraceStore(exporters=[JSONLTraceExporter(tmp_path / "api_traces.jsonl")])
        service = CopilotService(
            settings=settings,
            llm=ScriptedEnergyLLM(),
            retriever=api_retriever,
            duckdb_client=duckdb_client,
            trace_store=trace_store,
            checkpointer=saver,
        )
        app = create_app(settings=settings, copilot_service=service)
        app.state.copilot_service = service

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Health & Readiness probes
            h = await client.get("/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"
            assert "X-Request-ID" in h.headers
            assert "X-Process-Time-Ms" in h.headers

            r = await client.get("/ready")
            assert r.status_code == 200
            r_body = r.json()
            assert r_body["status"] == "ok"
            assert r_body["components"] == {"duckdb": True, "qdrant": True, "llm_provider": True}

            # 2. Knowledge & Analytics introspection endpoints
            corpus_resp = await client.get("/api/v1/corpus")
            assert corpus_resp.status_code == 200
            assert corpus_resp.json()["document_count"] == 6

            schema_resp = await client.get("/api/v1/analytics/schema")
            assert schema_resp.status_code == 200
            assert "mart_spot_vs_pvpc_hourly" in schema_resp.json()["markdown"]

            # 3. Strict Pydantic v2 validation error format (extra="forbid")
            bad = await client.post(
                "/api/v1/chat",
                json={"query": "Hola", "unknown_extra_field": 123},
            )
            assert bad.status_code == 422
            assert bad.json()["error"]["code"] == "validation_error"

            # 4. Synchronous hybrid chat returning citations + DuckDB SQL result
            chat_resp = await client.post(
                "/api/v1/chat",
                json={
                    "query": "Explica el RD 446/2023 y compara la volatilidad media Spot vs PVPC en 2024 y 2025.",
                    "session_id": "api-sess-1",
                },
            )
            assert chat_resp.status_code == 200
            payload = chat_resp.json()
            assert payload["status"] == "completed"
            assert payload["route"] == "hybrid"
            assert len(payload["citations"]) >= 1
            assert payload["sql_result"]["row_count"] == 2
            run_id = payload["run_id"]

            # 5. Trace inspection endpoints
            trace_resp = await client.get(f"/api/v1/traces/{run_id}")
            assert trace_resp.status_code == 200
            assert trace_resp.json()["run_id"] == run_id

            traces_list = await client.get("/api/v1/traces?limit=5")
            assert traces_list.status_code == 200
            assert traces_list.json()["count"] >= 1

            missing_trace = await client.get("/api/v1/traces/run_does_not_exist")
            assert missing_trace.status_code == 404
            assert missing_trace.json()["error"]["code"] == "session_not_found"

            # 6. True SSE streaming endpoint
            stream_resp = await client.post(
                "/api/v1/chat/stream",
                json={
                    "query": "¿Qué porcentajes de cesta de futuros OMIP establece el RD 446/2023?",
                    "session_id": "api-sse-1",
                },
            )
            assert stream_resp.status_code == 200
            assert stream_resp.headers["content-type"].startswith("text/event-stream")
            sse_events = _parse_sse_events(stream_resp.text)
            sse_names = [name for name, _ in sse_events]
            assert sse_names[0] == "run_started"
            assert "node_completed" in sse_names
            assert "token" in sse_names
            assert sse_names[-1] == "final_response"
            assert sse_events[-1][1]["status"] == "completed"

            # 7. HTTP HITL pause -> human edit -> resume
            paused_resp = await client.post(
                "/api/v1/chat",
                json={
                    "query": "¿Qué porcentajes de cesta de futuros OMIP establece el RD 446/2023?",
                    "session_id": "api-hitl-1",
                    "require_approval": True,
                },
            )
            assert paused_resp.status_code == 200
            paused = paused_resp.json()
            assert paused["status"] == "awaiting_approval"
            assert paused["hitl_review"] is not None

            resumed_resp = await client.post(
                f"/api/v1/runs/{paused['run_id']}/resume",
                json={
                    "decision": "edited",
                    "edited_answer": "Informe revisado y validado sobre RD 446/2023 [C1].",
                    "reviewer_note": "Aprobado con edición legal.",
                },
            )
            assert resumed_resp.status_code == 200
            resumed = resumed_resp.json()
            assert resumed["status"] == "completed"
            assert resumed["answer"] == "Informe revisado y validado sobre RD 446/2023 [C1]."

            # Unknown run_id resume returns 404
            bad_resume = await client.post(
                "/api/v1/runs/run_unknown/resume",
                json={"decision": "approved"},
            )
            assert bad_resume.status_code == 404
            assert bad_resume.json()["error"]["code"] == "session_not_found"
