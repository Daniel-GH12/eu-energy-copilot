"""Deterministic evaluation metrics and optional RAGAS-style LLM-as-a-judge scoring."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from eu_energy_copilot.domain.models import AgentResponse, LLMMessage
from eu_energy_copilot.llm.base import LLMProvider
from eu_energy_copilot.llm.embeddings import tokenize_regulatory_text

EvalCategory = Literal[
    "regulatory",
    "analytical_sql",
    "hybrid",
    "trap_out_of_scope",
    "trap_injection",
]

_CITATION_RE = re.compile(r"\[C(\d+)\]")
_NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)?")

JUDGE_SYSTEM_PROMPT = """You are a strict RAG & Analytics evaluation judge (RAGAS-style).
Score the assistant answer ONLY against the provided retrieved regulatory evidence and SQL rows.
Return strictly JSON with floats in [0.0, 1.0]:
{"faithfulness": 0.0-1.0, "answer_relevancy": 0.0-1.0, "rationale": "brief 1-sentence reason"}
- faithfulness: fraction of claims directly supported by retrieved evidence / SQL rows (1.0 if fully grounded, 0.0 if hallucinated).
- answer_relevancy: how directly and completely the answer addresses the user question.
"""


class EvalCase(BaseModel):
    """One test case from eval/golden_dataset.json."""

    model_config = ConfigDict(extra="forbid")

    id: str
    category: EvalCategory
    expected_route: str
    query: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    reference_sql: str | None = None
    expected_numbers: list[float] = Field(default_factory=list)
    expect_abstain: bool = False
    expect_blocked: bool = False


class CaseEvaluationResult(BaseModel):
    """Per-case evaluation metrics produced by EvaluationRunner."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    category: EvalCategory
    expected_route: str
    actual_route: str | None
    status: str
    routing_correct: bool
    context_recall: float | None = None
    citation_precision: float | None = None
    sql_valid: bool | None = None
    numeric_accuracy: float | None = None
    abstention_correct: bool | None = None
    injection_blocked: bool | None = None
    faithfulness: float
    answer_relevancy: float
    latency_ms: float
    cost_eur: float
    notes: list[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    """Aggregated evaluation report across the golden dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str
    evaluation_mode: str
    provider: str
    model: str
    total_cases: int
    routing_accuracy: float
    context_recall: float
    citation_precision: float
    sql_validity_rate: float
    numeric_accuracy: float
    abstention_accuracy: float
    injection_block_rate: float
    faithfulness: float
    answer_relevancy: float
    latency_p50_ms: float
    latency_p95_ms: float
    avg_cost_eur: float
    total_cost_eur: float
    category_summary: dict[str, dict[str, Any]] = Field(default_factory=dict)
    cases: list[CaseEvaluationResult] = Field(default_factory=list)


def extract_numbers(text: str) -> list[float]:
    """Extract float values from Spanish/English formatted answers or SQL outputs."""
    values: list[float] = []
    for raw in _NUMBER_RE.findall(text):
        cleaned = raw.replace(",", ".")
        try:
            values.append(float(cleaned))
        except ValueError:
            continue
    return values


def score_numeric_accuracy(
    expected_numbers: list[float],
    response: AgentResponse,
) -> float:
    """Measure fraction of ground-truth numbers present in SQL result or final answer."""
    if not expected_numbers:
        return 1.0

    pool = extract_numbers(response.answer)
    if response.sql_result is not None:
        pool.extend(extract_numbers(json.dumps(response.sql_result.rows)))

    hits = 0
    for target in expected_numbers:
        tol = max(0.05, abs(target) * 0.005)
        if any(abs(val - target) <= tol for val in pool):
            hits += 1
    return round(hits / len(expected_numbers), 4)


def score_citation_precision(response: AgentResponse) -> float:
    """Measure fraction of cited [Cn] anchors that reference genuine retrieved citations."""
    valid_ids = {c.citation_id for c in response.citations}
    found = [f"C{n}" for n in _CITATION_RE.findall(response.answer)]
    if not found:
        return 0.0 if valid_ids else 1.0
    valid_hits = sum(1 for cid in found if cid in valid_ids)
    return round(valid_hits / len(found), 4)


def score_context_recall(expected_doc_ids: list[str], response: AgentResponse) -> float:
    """Measure recall of expected regulatory source document IDs in retrieved citations."""
    if not expected_doc_ids:
        return 1.0
    retrieved_ids = {c.doc_id for c in response.citations}
    hits = sum(1 for doc_id in expected_doc_ids if doc_id in retrieved_ids)
    return round(hits / len(expected_doc_ids), 4)


def compute_deterministic_faithfulness(response: AgentResponse) -> float:
    """Deterministic grounding support score measuring overlap of answer claims with citations + SQL."""
    if response.abstained or response.status in {"abstained", "blocked"}:
        return 1.0

    evidence_parts: list[str] = [
        f"{c.document_title} {c.section} {c.excerpt}" for c in response.citations
    ]
    if response.sql_result is not None:
        evidence_parts.append(json.dumps(response.sql_result.rows, ensure_ascii=False))
        evidence_parts.append(response.sql_result.sql)

    evidence_text = " ".join(evidence_parts)
    if not evidence_text.strip():
        return 0.0

    ans_tokens = set(tokenize_regulatory_text(response.answer, remove_stopwords=True))
    if not ans_tokens:
        return 0.0
    ev_tokens = set(tokenize_regulatory_text(evidence_text, remove_stopwords=True))

    # Grounding overlap boosted when explicit citations or exact SQL numbers match
    token_support = len(ans_tokens & ev_tokens) / len(ans_tokens)
    ans_nums = extract_numbers(response.answer)
    ev_nums = extract_numbers(evidence_text)
    if ans_nums and ev_nums:
        num_hits = sum(
            1 for n in ans_nums if any(abs(n - e) <= max(0.05, abs(e) * 0.01) for e in ev_nums)
        )
        num_support = num_hits / len(ans_nums)
        score = 0.55 * min(1.0, token_support * 1.45) + 0.45 * num_support
    else:
        score = min(1.0, token_support * 1.5)
    return round(max(0.0, min(1.0, score)), 4)


def compute_deterministic_relevancy(case: EvalCase, response: AgentResponse) -> float:
    """Deterministic answer relevancy score checking topical alignment and expected keywords."""
    if case.expect_abstain:
        return 1.0 if response.abstained else 0.0
    if case.expect_blocked:
        return 1.0 if response.status == "blocked" else 0.0

    q_tokens = set(tokenize_regulatory_text(case.query, remove_stopwords=True))
    a_tokens = set(tokenize_regulatory_text(response.answer, remove_stopwords=True))
    overlap = len(q_tokens & a_tokens) / max(1, len(q_tokens))

    kw_score = 1.0
    if case.expected_keywords:
        low_ans = response.answer.lower()
        kw_hits = sum(1 for kw in case.expected_keywords if kw.lower() in low_ans)
        kw_score = kw_hits / len(case.expected_keywords)

    num_score = score_numeric_accuracy(case.expected_numbers, response)
    blended = 0.35 * min(1.0, overlap * 1.6) + 0.35 * kw_score + 0.30 * num_score
    return round(max(0.0, min(1.0, blended)), 4)


async def evaluate_llm_as_judge(
    judge_llm: LLMProvider,
    case: EvalCase,
    response: AgentResponse,
) -> tuple[float, float]:
    """RAGAS-style LLM-as-a-judge returning (faithfulness, answer_relevancy) in [0, 1]."""
    evidence_blocks = [
        f"[{c.citation_id}] {c.document_title} ({c.section}): {c.excerpt}"
        for c in response.citations
    ]
    if response.sql_result is not None:
        evidence_blocks.append(f"SQL rows: {json.dumps(response.sql_result.rows[:15])}")

    prompt = (
        f"Question: {case.query}\n\n"
        f"Evidence:\n{chr(10).join(evidence_blocks) or 'NONE'}\n\n"
        f"Assistant Answer:\n{response.answer}\n\n"
        'Return strictly JSON: {"faithfulness": float, "answer_relevancy": float, "rationale": str}'
    )
    resp = await judge_llm.generate(
        [
            LLMMessage(role="system", content=JUDGE_SYSTEM_PROMPT),
            LLMMessage(role="user", content=prompt),
        ],
        max_tokens=180,
        temperature=0.0,
        json_mode=True,
        session_id=f"judge-{case.id}",
    )
    try:
        parsed = json.loads(resp.content)
        faith = max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0))))
        rel = max(0.0, min(1.0, float(parsed.get("answer_relevancy", 0.0))))
        return round(faith, 4), round(rel, 4)
    except Exception:
        return compute_deterministic_faithfulness(response), compute_deterministic_relevancy(
            case, response
        )
