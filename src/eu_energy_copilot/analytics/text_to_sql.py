"""Schema-grounded Text-to-SQL engine with AST security validation and bounded self-repair."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from eu_energy_copilot.analytics.duckdb_client import ReadOnlyDuckDBClient
from eu_energy_copilot.domain.exceptions import SQLExecutionError, SQLSafetyError
from eu_energy_copilot.domain.models import LLMMessage, SQLQueryResult, TokenUsage
from eu_energy_copilot.llm.base import LLMProvider

_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)

TEXT_TO_SQL_SYSTEM_PROMPT = """You are a senior energy data engineer writing read-only DuckDB SQL queries over Spanish OMIE Spot vs. REE PVPC electricity market marts.

STRICT RULES:
1. Return ONLY a JSON object of the form: {"sql": "SELECT ..."}.
2. Use ONLY SELECT or WITH ... SELECT statements against the whitelisted tables in the schema.
3. NEVER use DDL/DML (DROP, DELETE, UPDATE, INSERT, COPY, ATTACH, PRAGMA) or external file functions.
4. Valid tariff_period values are exactly: 'P1_PUNTA', 'P2_LLANO', 'P3_VALLE'.
5. Coverage is 2024-01-01 to 2025-12-31. Use ROUND(..., 2) for EUR/MWh averages and standard deviations.
6. Prefer aggregated summary tables (mart_daily_energy_summary, mart_tariff_period_monthly) when sufficient; use mart_spot_vs_pvpc_hourly for hourly, hour_cet, solar/wind, or futures_basket_weight questions.
7. Always include ORDER BY for deterministic output and a sensible LIMIT (<= 200).
"""


class TextToSQLOutcome(BaseModel):
    """Structured output of a Text-to-SQL execution including self-repair telemetry."""

    model_config = ConfigDict(extra="forbid")

    sql: str | None = None
    result: SQLQueryResult | None = None
    attempts: int = Field(default=0, ge=0)
    error: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)


def extract_sql_from_llm_output(raw_text: str) -> str:
    """Extract raw SQL cleanly from JSON or markdown-fenced LLM output."""
    text = raw_text.strip()
    if not text:
        return ""

    # Try strict JSON first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("sql"), str):
            return str(parsed["sql"]).strip()
    except json.JSONDecodeError:
        pass

    # Try extracting an embedded JSON object
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        try:
            parsed_obj = json.loads(text[brace_start : brace_end + 1])
            if isinstance(parsed_obj, dict) and isinstance(parsed_obj.get("sql"), str):
                return str(parsed_obj["sql"]).strip()
        except json.JSONDecodeError:
            pass

    # Try SQL code block
    fence_match = _SQL_FENCE_RE.search(text)
    if fence_match:
        return fence_match.group(1).strip()

    return text


class TextToSQLEngine:
    """Generates, validates (sqlglot AST), executes (DuckDB RO), and repairs analytical SQL."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        duckdb_client: ReadOnlyDuckDBClient,
        max_retries: int = 2,
    ) -> None:
        self.llm = llm
        self.duckdb_client = duckdb_client
        self.max_retries = max_retries
        self._schema_cache: str | None = None

    def get_schema_context(self) -> str:
        """Load and cache live DuckDB schema markdown."""
        if self._schema_cache is None:
            self._schema_cache = self.duckdb_client.get_schema_context_markdown()
        return self._schema_cache

    async def run(
        self,
        question: str,
        *,
        session_id: str = "default",
        history_context: Sequence[LLMMessage] | None = None,
    ) -> TextToSQLOutcome:
        """Generate and execute read-only SQL with bounded self-repair on fixable errors."""
        start = time.perf_counter()
        schema_md = self.get_schema_context()
        total_usage = TokenUsage()
        last_sql: str | None = None
        last_error: str | None = None

        base_messages: list[LLMMessage] = [
            LLMMessage(
                role="system",
                content=f"{TEXT_TO_SQL_SYSTEM_PROMPT}\n\nDATABASE SCHEMA:\n{schema_md}",
            )
        ]
        if history_context:
            base_messages.extend(history_context[-4:])
        base_messages.append(
            LLMMessage(
                role="user",
                content=(
                    f"Write one safe read-only DuckDB SQL query to answer:\n{question}\n"
                    'Respond strictly as JSON: {"sql": "..."}'
                ),
            )
        )

        messages = list(base_messages)
        for attempt in range(1, self.max_retries + 2):
            llm_resp = await self.llm.generate(
                messages,
                max_tokens=512,
                temperature=0.0,
                json_mode=True,
                session_id=session_id,
            )
            total_usage = total_usage.add(llm_resp.usage)
            candidate_sql = extract_sql_from_llm_output(llm_resp.content)
            last_sql = candidate_sql

            try:
                result = self.duckdb_client.execute_query(candidate_sql)
                return TextToSQLOutcome(
                    sql=result.sql,
                    result=result,
                    attempts=attempt,
                    error=None,
                    usage=total_usage,
                    latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                )
            except (SQLSafetyError, SQLExecutionError) as exc:
                last_error = exc.message
                if attempt > self.max_retries:
                    break
                messages.append(LLMMessage(role="assistant", content=llm_resp.content))
                messages.append(
                    LLMMessage(
                        role="user",
                        content=(
                            f"Your previous SQL failed validation/execution:\n"
                            f"SQL: {candidate_sql}\n"
                            f"Error: {exc.message}\n"
                            "Fix the query using ONLY valid columns from the schema and read-only SELECT. "
                            'Respond strictly as JSON: {"sql": "..."}'
                        ),
                    )
                )

        return TextToSQLOutcome(
            sql=last_sql,
            result=None,
            attempts=self.max_retries + 1,
            error=last_error or "Failed to generate a valid analytical SQL query.",
            usage=total_usage,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )
