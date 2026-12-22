"""CLI entrypoint to launch the eu-energy-copilot MCP server (`python -m eu_energy_copilot.mcp_server`)."""

from __future__ import annotations

import argparse

from eu_energy_copilot.bootstrap import build_runtime_components
from eu_energy_copilot.config import get_settings
from eu_energy_copilot.mcp_server.server import create_mcp_server


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the EU Energy Copilot MCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport protocol (default: stdio for IDE/Claude Desktop integration).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    components = build_runtime_components(settings, auto_bootstrap=True, require_llm=False)
    mcp = create_mcp_server(
        retriever=components.retriever,
        duckdb_client=components.duckdb_client,
    )
    try:
        mcp.run(transport=args.transport)
    finally:
        components.close()


if __name__ == "__main__":
    main()
