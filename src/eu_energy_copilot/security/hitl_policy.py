"""Policy engine identifying critical operations/reports requiring Human-in-the-Loop approval."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict

from eu_energy_copilot.llm.embeddings import normalize_text

_CRITICAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "formal_regulatory_report",
        re.compile(
            r"\b(?:informe\s+(?:oficial|regulatorio|ejecutivo|de\s+auditoria|formal)|dictamen\s+regulatorio|official\s+report|regulatory\s+(?:report|filing|compliance)|compliance\s+brief(?:ing)?|audit\s+report)\b"
        ),
    ),
    (
        "certification_or_filing",
        re.compile(
            r"\b(?:certifica(?:r|do)|presentar\s+ante\s+(?:la\s+)?cnmc|enviar\s+a\s+regulacion|submit\s+to\s+regulator|binding\s+opinion)\b"
        ),
    ),
    (
        "bulk_data_export",
        re.compile(
            r"\b(?:exporta(?:r)?\s+(?:todos|todo|completo|historico)|full\s+audit\s+export|dump\s+all\s+hourly)\b"
        ),
    ),
)


class HITLAssessment(BaseModel):
    """Evaluation of whether a run must pause for human review before release."""

    model_config = ConfigDict(extra="forbid")

    requires_approval: bool
    reason: str | None = None


class HITLDecisionPolicy:
    """Determines whether a query or analytical result triggers LangGraph HITL interrupt()."""

    def __init__(self, *, enabled: bool = True, row_threshold: int = 150) -> None:
        self.enabled = enabled
        self.row_threshold = row_threshold

    def assess_query(self, query: str, *, require_approval: bool = False) -> HITLAssessment:
        """Assess upfront whether the user request itself is flagged as critical."""
        if not self.enabled:
            return HITLAssessment(requires_approval=False, reason=None)

        if require_approval:
            return HITLAssessment(
                requires_approval=True,
                reason="Explicit human-in-the-loop approval requested by caller.",
            )

        normalized = normalize_text(query)
        for label, pattern in _CRITICAL_PATTERNS:
            if pattern.search(normalized):
                return HITLAssessment(
                    requires_approval=True,
                    reason=f"Critical operation policy triggered ({label}): regulatory or audit report requires human sign-off.",
                )

        return HITLAssessment(requires_approval=False, reason=None)

    def assess_sql_result(
        self,
        row_count: int,
        *,
        existing: HITLAssessment | None = None,
    ) -> HITLAssessment:
        """Escalate to HITL if a query returns a broad analytical dataset exceeding row_threshold."""
        if not self.enabled:
            return HITLAssessment(requires_approval=False, reason=None)
        if existing and existing.requires_approval:
            return existing
        if row_count >= self.row_threshold:
            return HITLAssessment(
                requires_approval=True,
                reason=(
                    f"Broad analytical result ({row_count} rows >= threshold {self.row_threshold}) "
                    "flagged for human review before external release."
                ),
            )
        return HITLAssessment(requires_approval=False, reason=None)
