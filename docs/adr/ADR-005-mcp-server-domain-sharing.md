# ADR-005: Official MCP Server Sharing Core Domain Services

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
External agentic clients (IDEs, Claude Desktop, orchestrators) increasingly consume enterprise tools via the Model Context Protocol (MCP). Re-implementing retrieval or SQL execution inside MCP handlers risks security drift.

## Decision
Build the MCP server using the official `mcp` Python SDK (`FastMCP`) delegating directly to the same `HybridRetriever` and `ReadOnlyDuckDBClient` services used by LangGraph and FastAPI, exposing four tools (`search_regulation_docs`, `query_energy_sql`, `get_energy_schema`, `list_indexed_documents`) and two resources (`energy://schema/marts`, `energy://docs/catalog`).

## Consequences
- **Positive:** Zero duplicated business logic; all MCP SQL calls inherit `sqlglot` AST guardrails and read-only DuckDB enforcement automatically.
- **Trade-offs:** MCP tool schemas must remain backwards-compatible with domain DTO changes.
