"""Unit and real DuckDB tests for SQL AST firewall and deterministic Spot vs. PVPC marts."""

from __future__ import annotations

import pytest

from eu_energy_copilot.analytics.duckdb_client import ReadOnlyDuckDBClient
from eu_energy_copilot.analytics.sql_guard import SQLGuard
from eu_energy_copilot.domain.exceptions import SQLSafetyError


@pytest.mark.unit
def test_sql_guard_allows_valid_select_cte_and_enforces_limit() -> None:
    guard = SQLGuard(max_rows=50)

    res1 = guard.validate_and_sanitize(
        "SELECT tariff_period, AVG(spot_price_eur_mwh) AS avg_spot "
        "FROM mart_spot_vs_pvpc_hourly GROUP BY tariff_period"
    )
    assert res1.limit_injected is True
    assert res1.enforced_limit == 50
    assert "LIMIT 50" in res1.sanitized_sql.upper()
    assert res1.referenced_tables == ("mart_spot_vs_pvpc_hourly",)

    res2 = guard.validate_and_sanitize(
        """
        WITH monthly AS (
            SELECT year_month, AVG(avg_spot_eur_mwh) AS spot
            FROM mart_daily_energy_summary
            GROUP BY year_month
        )
        SELECT year_month, spot FROM monthly ORDER BY year_month LIMIT 12
        """
    )
    assert res2.limit_injected is False
    assert res2.enforced_limit == 12
    assert res2.referenced_tables == ("mart_daily_energy_summary",)

    res3 = guard.validate_and_sanitize(
        "SELECT * FROM mart_tariff_period_monthly LIMIT 9999"
    )
    assert res3.enforced_limit == 50
    assert res3.limit_injected is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "malicious_sql",
    [
        "",
        "DROP TABLE mart_spot_vs_pvpc_hourly",
        "DELETE FROM mart_spot_vs_pvpc_hourly WHERE hour_cet = 0",
        "UPDATE mart_spot_vs_pvpc_hourly SET spot_price_eur_mwh = 0",
        "INSERT INTO lakehouse_metadata VALUES ('x','x','2024-01-01','2024-01-01',1,1)",
        "CREATE TABLE pwned AS SELECT 1",
        "COPY mart_daily_energy_summary TO '/tmp/leak.csv'",
        "ATTACH '/tmp/evil.db' AS evil",
        "PRAGMA database_list",
        "SELECT 1 FROM mart_daily_energy_summary; DROP TABLE mart_daily_energy_summary",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_parquet('s3://bucket/secret.parquet')",
        "SELECT * FROM '/etc/passwd'",
        "SELECT duckdb_secrets()",
        "SELECT current_setting('threads') FROM mart_daily_energy_summary",
        "SELECT * FROM unauthorized_table",
        "SELECT * FROM mart_daily_energy_summary LIMIT 0",
    ],
)
def test_sql_guard_blocks_destructive_and_exfiltration_queries(malicious_sql: str) -> None:
    guard = SQLGuard(max_rows=100)
    with pytest.raises(SQLSafetyError):
        guard.validate_and_sanitize(malicious_sql)


@pytest.mark.unit
def test_duckdb_seeded_marts_integrity_and_rd446_volatility_effect(
    duckdb_client: ReadOnlyDuckDBClient,
) -> None:
    assert duckdb_client.health_check() is True

    # 1. Exact row counts for 2024 (leap year, 366d) + 2025 (365d) = 731 days = 17,544 hours
    counts = duckdb_client.execute_query(
        """
        SELECT
            (SELECT COUNT(*) FROM mart_spot_vs_pvpc_hourly) AS hourly_n,
            (SELECT COUNT(*) FROM mart_daily_energy_summary) AS daily_n,
            (SELECT COUNT(*) FROM mart_tariff_period_monthly) AS monthly_n
        FROM lakehouse_metadata
        """
    )
    assert counts.row_count == 1
    row = counts.rows[0]
    assert row["hourly_n"] == 17544
    assert row["daily_n"] == 731
    assert row["monthly_n"] == 72

    # 2. Verify CNMC 2.0TD P1 > P2 > P3 average PVPC price ordering
    periods = duckdb_client.execute_query(
        """
        SELECT tariff_period, ROUND(AVG(pvpc_price_eur_mwh), 2) AS avg_pvpc
        FROM mart_spot_vs_pvpc_hourly
        GROUP BY tariff_period
        ORDER BY tariff_period
        """
    )
    period_map = {r["tariff_period"]: r["avg_pvpc"] for r in periods.rows}
    assert period_map["P1_PUNTA"] > period_map["P2_LLANO"] > period_map["P3_VALLE"]

    # 3. Verify RD 446/2023 futures basket weights (25% in 2024, 40% in 2025) & spring zero/neg spot hours
    rd_check = duckdb_client.execute_query(
        """
        SELECT
            EXTRACT(YEAR FROM date_cet) AS yr,
            MIN(futures_basket_weight) AS min_w,
            MAX(futures_basket_weight) AS max_w,
            SUM(CASE WHEN spot_price_eur_mwh <= 0 THEN 1 ELSE 0 END) AS zero_neg_hours
        FROM mart_spot_vs_pvpc_hourly
        GROUP BY yr
        ORDER BY yr
        """
    )
    assert len(rd_check.rows) == 2
    assert rd_check.rows[0]["yr"] == 2024
    assert rd_check.rows[0]["min_w"] == 0.25
    assert rd_check.rows[1]["yr"] == 2025
    assert rd_check.rows[1]["max_w"] == 0.40
    assert (rd_check.rows[0]["zero_neg_hours"] + rd_check.rows[1]["zero_neg_hours"]) > 100

    # 4. Schema markdown introspection for Text-to-SQL and MCP resources
    schema_md = duckdb_client.get_schema_context_markdown()
    assert "mart_spot_vs_pvpc_hourly" in schema_md
    assert "pvpc_spread_eur_mwh" in schema_md
    assert "eu-energy-lakehouse-marts-v1" in schema_md
