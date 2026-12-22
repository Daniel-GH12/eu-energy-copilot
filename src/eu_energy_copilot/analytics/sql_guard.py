"""AST-level read-only SQL validator using sqlglot for DuckDB security."""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from eu_energy_copilot.domain.exceptions import SQLSafetyError

ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "mart_spot_vs_pvpc_hourly",
        "mart_daily_energy_summary",
        "mart_tariff_period_monthly",
        "lakehouse_metadata",
    }
)

FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "read_ndjson_auto",
        "read_text",
        "read_blob",
        "parquet_scan",
        "csv_scan",
        "sqlite_scan",
        "sqlite_attach",
        "postgres_scan",
        "postgres_attach",
        "mysql_scan",
        "iceberg_scan",
        "delta_scan",
        "glob",
        "http_get",
        "http_post",
        "current_setting",
        "set_config",
        "duckdb_settings",
        "duckdb_secrets",
        "duckdb_extensions",
        "duckdb_databases",
        "duckdb_tables",
        "duckdb_views",
        "duckdb_functions",
        "duckdb_columns",
        "pragma_database_list",
        "pragma_version",
        "pragma_table_info",
        "getenv",
        "system",
        "eval",
        "exec",
    }
)

FORBIDDEN_AST_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Copy,
    exp.Command,
    exp.Pragma,
    exp.Set,
    exp.Attach,
    exp.Detach,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Merge,
    exp.TruncateTable,
    exp.Use,
    exp.Grant,
    exp.Revoke,
)

ALLOWED_ROOT_NODES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)


@dataclass(frozen=True, slots=True)
class SQLValidationResult:
    """Validated and sanitized read-only DuckDB query."""

    sanitized_sql: str
    referenced_tables: tuple[str, ...]
    enforced_limit: int
    limit_injected: bool


class SQLGuard:
    """Strict AST-based SQL firewall permitting only whitelisted read-only analytics queries."""

    def __init__(
        self,
        *,
        allowed_tables: frozenset[str] = ALLOWED_TABLES,
        max_rows: int = 200,
        max_query_length: int = 4000,
    ) -> None:
        self.allowed_tables = frozenset(t.lower() for t in allowed_tables)
        self.max_rows = max_rows
        self.max_query_length = max_query_length

    def validate_and_sanitize(self, sql: str) -> SQLValidationResult:
        """Parse, validate, and enforce a row LIMIT on a DuckDB SQL query."""
        cleaned = sql.strip().rstrip(";").strip()
        if not cleaned:
            raise SQLSafetyError("SQL query must not be empty.")
        if len(cleaned) > self.max_query_length:
            raise SQLSafetyError(
                f"SQL query length ({len(cleaned)}) exceeds maximum allowed ({self.max_query_length})."
            )

        try:
            statements = sqlglot.parse(cleaned, read="duckdb")
        except ParseError as exc:
            raise SQLSafetyError(
                f"Failed to parse SQL query safely: {exc}",
                details={"reason": "parse_error"},
            ) from exc

        non_empty = [stmt for stmt in statements if stmt is not None]
        if len(non_empty) != 1:
            raise SQLSafetyError(
                f"Exactly one SQL statement is allowed; received {len(non_empty)}.",
                details={"reason": "multi_statement", "statement_count": len(non_empty)},
            )

        tree = non_empty[0]

        if not isinstance(tree, ALLOWED_ROOT_NODES):
            raise SQLSafetyError(
                f"Only read-only SELECT queries are permitted (blocked: {type(tree).__name__}).",
                details={"reason": "disallowed_statement", "node_type": type(tree).__name__},
            )

        # Reject any nested DDL/DML/administrative expressions anywhere in the AST.
        for node in tree.walk():
            if isinstance(node, FORBIDDEN_AST_NODES):
                raise SQLSafetyError(
                    f"Forbidden SQL operation detected: {type(node).__name__}.",
                    details={"reason": "forbidden_ast_node", "node_type": type(node).__name__},
                )
            if isinstance(node, (exp.Func, exp.Anonymous)):
                func_name = self._extract_func_name(node)
                if func_name in FORBIDDEN_FUNCTIONS or func_name.startswith("pragma_"):
                    raise SQLSafetyError(
                        f"Forbidden DuckDB function detected: '{func_name}'.",
                        details={"reason": "forbidden_function", "function": func_name},
                    )

        # Collect CTE aliases defined within the query itself.
        cte_names: set[str] = {
            cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE) if cte.alias_or_name
        }

        referenced_tables: list[str] = []
        for table in tree.find_all(exp.Table):
            # Reject file-path literal scans like FROM 'secrets.csv' or FROM '/etc/passwd'.
            if isinstance(table.this, exp.Literal):
                raise SQLSafetyError(
                    "Direct file-path table scans are forbidden.",
                    details={"reason": "file_scan_blocked", "target": table.this.name},
                )

            schema_name = (table.db or "").lower()
            catalog_name = (table.catalog or "").lower()
            if catalog_name:
                raise SQLSafetyError(
                    f"Cross-catalog table access is forbidden ('{catalog_name}').",
                    details={"reason": "catalog_blocked", "catalog": catalog_name},
                )
            if schema_name and schema_name != "main":
                raise SQLSafetyError(
                    f"Access to schema '{schema_name}' is forbidden.",
                    details={"reason": "schema_blocked", "schema": schema_name},
                )

            table_name = table.name.lower()
            if not table_name:
                continue
            if table_name in cte_names:
                continue
            if table_name not in self.allowed_tables:
                raise SQLSafetyError(
                    f"Table '{table_name}' is not in the allowed energy mart whitelist.",
                    details={
                        "reason": "table_not_allowed",
                        "table": table_name,
                        "allowed_tables": sorted(self.allowed_tables),
                    },
                )
            if table_name not in referenced_tables:
                referenced_tables.append(table_name)

        enforced_limit, limit_injected = self._enforce_limit(tree)
        sanitized_sql = tree.sql(dialect="duckdb")
        return SQLValidationResult(
            sanitized_sql=sanitized_sql,
            referenced_tables=tuple(referenced_tables),
            enforced_limit=enforced_limit,
            limit_injected=limit_injected,
        )

    @staticmethod
    def _extract_func_name(node: exp.Func | exp.Anonymous) -> str:
        if isinstance(node, exp.Anonymous):
            return str(node.name).lower()
        return str(node.sql_name()).lower()  # type: ignore[no-untyped-call]

    def _enforce_limit(self, tree: exp.Expression) -> tuple[int, bool]:
        limit_node = tree.args.get("limit")
        if limit_node is None:
            tree.set("limit", exp.Limit(expression=exp.Literal.number(self.max_rows)))
            return self.max_rows, True

        limit_expr = limit_node.expression if isinstance(limit_node, exp.Limit) else None
        if not isinstance(limit_expr, exp.Literal) or not limit_expr.is_int:
            raise SQLSafetyError(
                "LIMIT clause must be a positive integer literal.",
                details={"reason": "invalid_limit"},
            )
        requested = int(limit_expr.name)
        if requested <= 0:
            raise SQLSafetyError(
                "LIMIT clause must be greater than zero.",
                details={"reason": "non_positive_limit", "requested": requested},
            )
        if requested > self.max_rows:
            limit_node.set("expression", exp.Literal.number(self.max_rows))
            return self.max_rows, True
        return requested, False
