# ADR-002: Dual-Layer Read-Only SQL Security (sqlglot AST + DuckDB Read-Only)

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
Text-to-SQL agents connected to analytical databases face prompt injection and hallucinated query risks: destructive DDL/DML (`DROP`, `DELETE`, `UPDATE`), multi-statement injection, and DuckDB-specific file/network exfiltration (`COPY ... TO`, `read_csv_auto('/etc/passwd')`, `ATTACH`, `duckdb_secrets()`).

## Decision
Enforce defense-in-depth before and during execution:
1. Parse every candidate query with `sqlglot` (`read="duckdb"`), permitting strictly one `SELECT`/`UNION`/`INTERSECT`/`EXCEPT` AST, whitelisting only approved mart tables (plus query-local CTEs), blocking forbidden AST nodes and DuckDB I/O/system functions, and injecting/capping `LIMIT <= SQL_MAX_ROWS`.
2. Execute exclusively via `duckdb.connect(..., read_only=True, config={"enable_external_access": False})` with a thread-interrupt timeout (`conn.interrupt()`).

## Consequences
- **Positive:** Neutralizes regex-bypass attacks, file exfiltration, and runaway queries even if an LLM is manipulated.
- **Trade-offs:** Ad-hoc non-whitelisted tables require explicit configuration updates.
