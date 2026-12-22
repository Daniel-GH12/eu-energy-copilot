"""MCP server built with the official Python MCP SDK sharing core RAG and DuckDB domain services."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP

from eu_energy_copilot.analytics.duckdb_client import ReadOnlyDuckDBClient
from eu_energy_copilot.domain.exceptions import SQLExecutionError, SQLSafetyError
from eu_energy_copilot.rag.retriever import HybridRetriever


def create_mcp_server(
    *,
    retriever: HybridRetriever,
    duckdb_client: ReadOnlyDuckDBClient,
    name: str = "eu-energy-copilot",
) -> FastMCP:
    """Create a FastMCP server exposing standardized tools, resources, and prompts."""
    mcp = FastMCP(
        name=name,
        instructions=(
            "EU Energy Copilot MCP server providing hybrid regulatory document search "
            "(Qdrant dense + BM25 RRF + reranking) and safe read-only Spot vs. PVPC DuckDB analytics."
        ),
    )

    @mcp.tool()
    def search_regulation_docs(
        query: str,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Search Spanish and EU electricity regulation documents using Qdrant hybrid RAG.

        Returns verifiable citations (document, section, page, verbatim excerpt, score)
        and `sufficient_evidence=false` when no grounded evidence supports the query.
        """
        bounded_k = max(1, min(top_k, 10))
        outcome = retriever.retrieve(query, top_k=bounded_k, doc_ids=doc_ids)
        return {
            "query": outcome.query,
            "sufficient_evidence": outcome.sufficient_evidence,
            "top_score": outcome.top_score,
            "abstention_reason": outcome.abstention_reason,
            "latency_ms": outcome.latency_ms,
            "citations": [c.model_dump(mode="json") for c in outcome.citations],
        }

    @mcp.tool()
    def query_energy_sql(sql: str) -> dict[str, Any]:
        """Execute a validated read-only SELECT query over Spanish Spot vs. PVPC DuckDB marts.

        Protected by sqlglot AST allowlisting (SELECT/WITH only, mart table whitelist,
        automatic LIMIT cap) and DuckDB read_only=True with external access disabled.
        """
        try:
            result = duckdb_client.execute_query(sql)
            return {
                "ok": True,
                "result": result.model_dump(mode="json"),
            }
        except (SQLSafetyError, SQLExecutionError) as exc:
            return {
                "ok": False,
                "error_code": exc.code,
                "message": exc.message,
                "details": exc.details,
            }

    @mcp.tool()
    def get_energy_schema() -> str:
        """Return live Markdown schema and date coverage for all whitelisted DuckDB energy marts."""
        return duckdb_client.get_schema_context_markdown()

    @mcp.tool()
    def list_indexed_documents() -> list[dict[str, Any]]:
        """List all indexed Spanish/EU electricity regulatory documents with chunk counts."""
        return retriever.list_indexed_documents()

    @mcp.resource("energy://schema/marts")
    def resource_energy_schema() -> str:
        """Live DuckDB energy marts schema resource."""
        return duckdb_client.get_schema_context_markdown()

    @mcp.resource("energy://docs/catalog")
    def resource_docs_catalog() -> str:
        """JSON catalog of all indexed regulatory documents in Qdrant."""
        return json.dumps(retriever.list_indexed_documents(), ensure_ascii=False, indent=2)

    @mcp.prompt()
    def energy_compliance_brief(topic: str, period: str = "2024-2025") -> str:
        """Reusable MCP prompt template combining regulatory citations with DuckDB market proof."""
        return (
            f"Prepare a concise, evidence-grounded Spanish/EU electricity market brief on '{topic}' "
            f"for period {period}.\n"
            "1. Call `search_regulation_docs` to retrieve exact regulatory rules and cite document, section, and page.\n"
            "2. Call `get_energy_schema` and `query_energy_sql` to quantify Spot vs. PVPC prices, spreads, or volatility.\n"
            "3. Refuse to speculate on any claim lacking documentary or SQL evidence."
        )

    return mcp
