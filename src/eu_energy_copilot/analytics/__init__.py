"""Safe read-only DuckDB analytics layer and SQL AST guardrails."""

from eu_energy_copilot.analytics.duckdb_client import ReadOnlyDuckDBClient
from eu_energy_copilot.analytics.seed import SeedSummary, seed_energy_duckdb
from eu_energy_copilot.analytics.sql_guard import ALLOWED_TABLES, SQLGuard, SQLValidationResult

__all__ = [
    "ALLOWED_TABLES",
    "ReadOnlyDuckDBClient",
    "SQLGuard",
    "SQLValidationResult",
    "SeedSummary",
    "seed_energy_duckdb",
]
