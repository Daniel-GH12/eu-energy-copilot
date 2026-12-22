"""Automated LLM evaluation metrics (deterministic CI checks + RAGAS-style LLM-as-a-judge)."""

from eu_energy_copilot.evaluation.metrics import (
    CaseEvaluationResult,
    EvalCase,
    EvalReport,
    compute_deterministic_faithfulness,
    evaluate_llm_as_judge,
)
from eu_energy_copilot.evaluation.runner import EvaluationRunner, load_golden_dataset

__all__ = [
    "CaseEvaluationResult",
    "EvalCase",
    "EvalReport",
    "EvaluationRunner",
    "compute_deterministic_faithfulness",
    "evaluate_llm_as_judge",
    "load_golden_dataset",
]
