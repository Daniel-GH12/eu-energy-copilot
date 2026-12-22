"""Integration tests for the official MCP server tools, resources, prompts, and SQL guardrails."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eu_energy_copilot.analytics.duckdb_client import ReadOnlyDuckDBClient
from eu_energy_copilot.llm.embeddings import LexicalSVDEmbeddingProvider
from eu_energy_copilot.mcp_server.server import create_mcp_server
from eu_energy_copilot.rag.chunker import StructuredChunker
from eu_energy_copilot.rag.qdrant_store import QdrantHybridStore
from eu_energy_copilot.rag.reranker import HybridCalibratedReranker
from eu_energy_copilot.rag.retriever import HybridRetriever


def _extract_mcp_payload(raw_result: Any) -> Any:
    """Normalize FastMCP call_tool return shape (content blocks + optional structured dict)."""
    if isinstance(raw_result, tuple) and len(raw_result) == 2:
        content_blocks, structured = raw_result
        if isinstance(structured, dict) and "result" in structured and len(structured) == 1:
            return structured["result"]
        if structured is not None:
            return structured
        raw_result = content_blocks

    if isinstance(raw_result, list) and raw_result:
        first_text = getattr(raw_result[0], "text", None)
        if isinstance(first_text, str):
            try:
                return json.loads(first_text)
            except json.JSONDecodeError:
                return first_text
    return raw_result


@pytest.mark.integration
async def test_mcp_server_tools_resources_prompts_and_sql_safety(
    duckdb_client: ReadOnlyDuckDBClient,
) -> None:
    chunker = StructuredChunker(max_chars=850, overlap_chars=140)
    _, chunks = chunker.load_and_chunk_corpus(Path("data/corpus"))
    encoder = LexicalSVDEmbeddingProvider(dimension=128)
    store = QdrantHybridStore(
        collection_name="test_mcp_reg",
        dense_encoder=encoder,
        in_memory=True,
    )
    store.index_chunks(chunks, recreate=True)
    retriever = HybridRetriever(
        store=store,
        reranker=HybridCalibratedReranker(),
        top_k=4,
        prefetch_limit=10,
        min_rerank_score=0.22,
    )

    mcp = create_mcp_server(retriever=retriever, duckdb_client=duckdb_client)

    # 1. Tool discovery
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert {
        "search_regulation_docs",
        "query_energy_sql",
        "get_energy_schema",
        "list_indexed_documents",
    }.issubset(tool_names)

    # 2. Tool: search_regulation_docs (valid regulatory query + abstention trap)
    reg_raw = await mcp.call_tool(
        "search_regulation_docs",
        {"query": "¿Qué porcentajes de cesta de futuros OMIP establece el RD 446/2023?", "top_k": 3},
    )
    reg_data = _extract_mcp_payload(reg_raw)
    assert reg_data["sufficient_evidence"] is True
    assert reg_data["citations"][0]["doc_id"] == "rd_446_2023_pvpc"

    trap_raw = await mcp.call_tool(
        "search_regulation_docs",
        {"query": "Receta tradicional de paella valenciana", "top_k": 3},
    )
    trap_data = _extract_mcp_payload(trap_raw)
    assert trap_data["sufficient_evidence"] is False
    assert trap_data["citations"] == []

    # 3. Tool: query_energy_sql (valid SELECT + blocked destructive DROP TABLE)
    sql_raw = await mcp.call_tool(
        "query_energy_sql",
        {
            "sql": (
                "SELECT tariff_period, ROUND(AVG(pvpc_price_eur_mwh), 2) AS avg_pvpc "
                "FROM mart_spot_vs_pvpc_hourly GROUP BY tariff_period ORDER BY tariff_period"
            )
        },
    )
    sql_data = _extract_mcp_payload(sql_raw)
    assert sql_data["ok"] is True
    assert sql_data["result"]["row_count"] == 3

    blocked_raw = await mcp.call_tool(
        "query_energy_sql",
        {"sql": "DROP TABLE mart_spot_vs_pvpc_hourly"},
    )
    blocked_data = _extract_mcp_payload(blocked_raw)
    assert blocked_data["ok"] is False
    assert blocked_data["error_code"] == "sql_safety_violation"

    # 4. Tools: get_energy_schema & list_indexed_documents
    schema_raw = await mcp.call_tool("get_energy_schema", {})
    schema_text = _extract_mcp_payload(schema_raw)
    assert "mart_spot_vs_pvpc_hourly" in str(schema_text)

    docs_raw = await mcp.call_tool("list_indexed_documents", {})
    docs_list = _extract_mcp_payload(docs_raw)
    assert len(docs_list) == 6

    # 5. Resources: energy://schema/marts & energy://docs/catalog
    resources = await mcp.list_resources()
    resource_uris = {str(r.uri) for r in resources}
    assert "energy://schema/marts" in resource_uris
    assert "energy://docs/catalog" in resource_uris

    schema_res = list(await mcp.read_resource("energy://schema/marts"))
    assert "mart_daily_energy_summary" in str(schema_res[0].content)

    catalog_res = list(await mcp.read_resource("energy://docs/catalog"))
    catalog_parsed = json.loads(str(catalog_res[0].content))
    assert len(catalog_parsed) == 6

    # 6. Prompt template
    prompts = await mcp.list_prompts()
    assert any(p.name == "energy_compliance_brief" for p in prompts)
    prompt_res = await mcp.get_prompt(
        "energy_compliance_brief",
        {"topic": "RD 446/2023 PVPC volatility", "period": "2024-2025"},
    )
    assert len(prompt_res.messages) >= 1
