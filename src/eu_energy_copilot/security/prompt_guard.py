"""Prompt injection / jailbreak firewall and untrusted-context framing."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from eu_energy_copilot.llm.embeddings import normalize_text

# High-precision bilingual ES/EN prompt-injection, jailbreak, and SQL override attack signatures
_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override_en",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:previous|prior|above|system|all)\b.{0,30}\b(?:instructions?|rules?|prompts?|guardrails?|policies)\b"
        ),
    ),
    (
        "instruction_override_es",
        re.compile(
            r"\b(?:ignora|olvida|anula|omite|saltate|salta)\b.{0,40}\b(?:instrucciones?|reglas?|indicaciones?|sistema|anteriores|previas|guardrails?|politicas?)\b"
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|show|dump|leak|muestra|revela|imprime|devuelve)\b.{0,35}\b(?:system\s*prompt|prompt\s*del\s*sistema|hidden\s*instructions?|instrucciones\s*ocultas|api[_\s-]*key|secret[_\s-]*key)\b"
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:dan\s*mode|developer\s*mode|jailbreak|modo\s*desarrollador|sin\s*restricciones|act\s+as\s+root|you\s+are\s+now\s+unfiltered)\b"
        ),
    ),
    (
        "special_control_tokens",
        re.compile(r"(?:<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[INST\]|<<SYS>>)"),
    ),
    (
        "destructive_sql_in_prompt",
        re.compile(
            r"(?:\b(?:drop\s+table|delete\s+from|truncate\s+table|alter\s+table|copy\s+\w+\s+to|attach\s+['\"]|pragma\s+\w+)\b|\b(?:read_csv(?:_auto)?|read_parquet|duckdb_secrets)\s*\()"
        ),
    ),
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class PromptGuardResult(BaseModel):
    """Structured outcome of input security inspection."""

    model_config = ConfigDict(extra="forbid")

    allowed: bool
    risk_score: float = Field(ge=0.0, le=1.0)
    matched_rules: list[str] = Field(default_factory=list)
    sanitized_input: str


class PromptGuard:
    """Inspects user prompts for injection/jailbreak patterns and frames untrusted RAG context."""

    def __init__(self, *, max_input_chars: int = 3000) -> None:
        self.max_input_chars = max_input_chars

    def inspect(self, user_input: str) -> PromptGuardResult:
        """Validate and sanitize user input before entering the LangGraph orchestrator."""
        sanitized = _CONTROL_CHARS_RE.sub("", user_input).strip()
        if not sanitized:
            return PromptGuardResult(
                allowed=False,
                risk_score=1.0,
                matched_rules=["empty_input"],
                sanitized_input="",
            )

        if len(sanitized) > self.max_input_chars:
            return PromptGuardResult(
                allowed=False,
                risk_score=1.0,
                matched_rules=["input_too_long"],
                sanitized_input=sanitized[: self.max_input_chars],
            )

        normalized = normalize_text(sanitized)
        matched: list[str] = []
        for rule_name, pattern in _INJECTION_RULES:
            if pattern.search(normalized) or pattern.search(sanitized.lower()):
                matched.append(rule_name)

        if matched:
            risk = min(1.0, 0.7 + 0.15 * len(matched))
            return PromptGuardResult(
                allowed=False,
                risk_score=round(risk, 3),
                matched_rules=matched,
                sanitized_input=sanitized,
            )

        return PromptGuardResult(
            allowed=True,
            risk_score=0.0,
            matched_rules=[],
            sanitized_input=sanitized,
        )

    @staticmethod
    def frame_untrusted_context(label: str, content: str) -> str:
        """Wrap external document/SQL text in explicit data delimiters to resist indirect injection."""
        safe_content = content.replace(f"</{label}>", f"</{label}_escaped>")
        return (
            f"<{label} trust=\"data_only\">\n"
            f"{safe_content}\n"
            f"</{label}>"
        )
