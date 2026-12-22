# ADR-006: Two-Tier LLM Evaluation (Deterministic CI Gate + RAGAS-Style Judge)

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
Pure LLM-as-a-judge evaluations are costly, noisy, and flaky in CI pipelines, while pure unit tests miss hallucination, retrieval recall, and answer grounding regressions.

## Decision
Split automated evaluation over `eval/golden_dataset.json` (28 curated regulatory, SQL, hybrid, and adversarial trap cases) into two tiers:
1. **Deterministic CI Gate (0 EUR, every PR via `pytest -m eval`):** checks routing accuracy, verifiable citation ID/excerpt grounding, hallucination abstention on out-of-scope traps, prompt-injection rejection, SQL validity, exact numeric agreement with DuckDB ground truth, p95 latency, and EUR cost bounds.
2. **LLM-as-a-Judge Suite (RAGAS-style `faithfulness`, `context_recall`, `answer_relevancy`):** runnable on-demand against local Ollama or low-cost cloud judge models, saving versioned JSON + Markdown benchmark reports in `eval/reports/`.

## Consequences
- **Positive:** Fast, zero-cost, flake-free PR gating plus rich semantic quality tracking for portfolio benchmarks.
- **Trade-offs:** Maintaining ground-truth SQL expectations requires updating the golden dataset if the seed RNG or mart definitions change.
