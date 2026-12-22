"""Read-only DuckDB analytical execution engine with AST guardrails and timeouts."""

from __future__ import annotations

import threading
import time
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from eu_energy_copilot.analytics.sql_guard import ALLOWED_TABLES, SQLGuard
from eu_energy_copilot.domain.exceptions import SQLExecutionError
from eu_energy_copilot.domain.models import SQLQueryResult


def _serialize_cell(value: Any) -> Any:
    """Convert DuckDB native Python values into strict JSON-serializable primitives."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, float):
        return round(value, 6)
    return value


class ReadOnlyDuckDBClient:
    """Executes validated read-only SQL queries against the DuckDB energy marts."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        max_rows: int = 200,
        timeout_seconds: float = 10.0,
        allowed_tables: frozenset[str] = ALLOWED_TABLES,
    ) -> None:
        self.db_path = Path(db_path)
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds
        self.guard = SQLGuard(allowed_tables=allowed_tables, max_rows=max_rows)

    def _connect(self) -> duckdb.DuckDBPyConnection:
        if not self.db_path.exists():
            raise SQLExecutionError(
                f"DuckDB database file does not exist at '{self.db_path}'. "
                "Run `python scripts/seed_duckdb.py` to generate the reproducible energy marts.",
                details={"db_path": str(self.db_path)},
            )
        return duckdb.connect(
            str(self.db_path),
            read_only=True,
            config={"enable_external_access": False},
        )

    def execute_query(self, sql: str) -> SQLQueryResult:
        """Validate via SQLGuard and execute in read-only mode with an interrupt timeout."""
        validation = self.guard.validate_and_sanitize(sql)
        start = time.perf_counter()
        timed_out = False

        conn = self._connect()

        def _interrupt_on_timeout() -> None:
            nonlocal timed_out
            timed_out = True
            conn.interrupt()

        timer = threading.Timer(self.timeout_seconds, _interrupt_on_timeout)
        timer.daemon = True
        try:
            timer.start()
            cursor = conn.execute(validation.sanitized_sql)
            description = cursor.description or []
            columns = [str(col[0]) for col in description]
            raw_rows = cursor.fetchall()
        except duckdb.InterruptException as exc:
            raise SQLExecutionError(
                f"SQL query exceeded execution timeout ({self.timeout_seconds}s).",
                details={"sql": validation.sanitized_sql, "timeout_seconds": self.timeout_seconds},
            ) from exc
        except duckdb.Error as exc:
            if timed_out:
                raise SQLExecutionError(
                    f"SQL query exceeded execution timeout ({self.timeout_seconds}s).",
                    details={
                        "sql": validation.sanitized_sql,
                        "timeout_seconds": self.timeout_seconds,
                    },
                ) from exc
            raise SQLExecutionError(
                f"DuckDB execution error: {exc}",
                details={"sql": validation.sanitized_sql},
            ) from exc
        finally:
            timer.cancel()
            conn.close()

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        rows = [
            {col: _serialize_cell(val) for col, val in zip(columns, row, strict=False)}
            for row in raw_rows
        ]
        truncated = validation.limit_injected and len(rows) >= validation.enforced_limit

        return SQLQueryResult(
            sql=validation.sanitized_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            execution_ms=elapsed_ms,
        )

    def get_schema_summary(self) -> dict[str, Any]:
        """Introspect allowed mart tables, columns, types, row counts, and date bounds."""
        conn = self._connect()
        try:
            tables_info: dict[str, Any] = {}
            for table in sorted(self.guard.allowed_tables):
                exists = conn.execute(
                    "SELECT COUNT(*) FROM information_schema.tables "
                    "WHERE table_schema = 'main' AND table_name = ?",
                    [table],
                ).fetchone()
                if not exists or int(exists[0]) == 0:
                    continue
                cols = conn.execute(
                    "SELECT column_name, data_type FROM information_schema.columns "
                    "WHERE table_schema = 'main' AND table_name = ? ORDER BY ordinal_position",
                    [table],
                ).fetchall()
                row_count_row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()  # noqa: S608
                row_count = int(row_count_row[0]) if row_count_row else 0
                tables_info[table] = {
                    "row_count": row_count,
                    "columns": [{"name": str(c[0]), "type": str(c[1])} for c in cols],
                }

            meta_rows = conn.execute(
                "SELECT dataset_version, schema_compat, date_min, date_max, row_count, seed "
                "FROM lakehouse_metadata LIMIT 1"
            ).fetchall()
            metadata: dict[str, Any] = {}
            if meta_rows:
                m = meta_rows[0]
                metadata = {
                    "dataset_version": str(m[0]),
                    "schema_compat": str(m[1]),
                    "date_min": _serialize_cell(m[2]),
                    "date_max": _serialize_cell(m[3]),
                    "row_count": int(m[4]),
                    "seed": int(m[5]),
                }
            return {"metadata": metadata, "tables": tables_info}
        finally:
            conn.close()

    def get_schema_context_markdown(self) -> str:
        """Render a concise Markdown schema description for LLM Text-to-SQL grounding & MCP."""
        summary = self.get_schema_summary()
        lines: list[str] = ["# DuckDB Energy Analytics Marts (Read-Only)"]
        meta = summary.get("metadata", {})
        if meta:
            lines.append(
                f"Dataset: `{meta.get('dataset_version')}` | Compat: `{meta.get('schema_compat')}` "
                f"| Coverage: `{meta.get('date_min')}` to `{meta.get('date_max')}`"
            )
        lines.append("")
        for table_name, info in summary.get("tables", {}).items():
            lines.append(f"## `{table_name}` ({info['row_count']} rows)")
            for col in info["columns"]:
                lines.append(f"- `{col['name']}` ({col['type']})")
            lines.append("")
        return "\n".join(lines).strip()

    def health_check(self) -> bool:
        """Verify database file exists and can execute a read-only check."""
        try:
            result = self.execute_query("SELECT COUNT(*) AS n FROM lakehouse_metadata LIMIT 1")
            return result.row_count == 1
        except Exception:
            return False
