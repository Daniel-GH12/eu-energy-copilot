"""Shared pytest fixtures for unit, integration, and evaluation suites."""

from __future__ import annotations

from pathlib import Path

import pytest

from eu_energy_copilot.analytics.duckdb_client import ReadOnlyDuckDBClient
from eu_energy_copilot.analytics.seed import seed_energy_duckdb


@pytest.fixture(scope="session")
def seeded_duckdb_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a deterministic temporary DuckDB energy warehouse once per test session."""
    db_file = tmp_path_factory.mktemp("warehouse") / "eu_energy_test.duckdb"
    seed_energy_duckdb(db_file, start_year=2024, end_year=2025, seed=42)
    return db_file


@pytest.fixture(scope="session")
def duckdb_client(seeded_duckdb_path: Path) -> ReadOnlyDuckDBClient:
    """Read-only DuckDB client bound to the session-seeded warehouse."""
    return ReadOnlyDuckDBClient(seeded_duckdb_path, max_rows=200, timeout_seconds=10.0)
