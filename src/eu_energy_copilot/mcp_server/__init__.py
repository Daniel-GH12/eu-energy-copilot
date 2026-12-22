"""Official Model Context Protocol (MCP) server exposing RAG and safe DuckDB analytics tools."""

from eu_energy_copilot.mcp_server.server import create_mcp_server

__all__ = ["create_mcp_server"]
