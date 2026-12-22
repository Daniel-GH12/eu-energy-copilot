"""Automated evaluation regression gate (pytest -m eval) over the 28-case golden dataset."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest

from eu_energy_copilot.analytics.duckdb_client import ReadOnlyDuckDBClient
from eu_energy_copilot.config import Settings
from eu_energy_copilot.domain.models import LLMMessage, LLMResponse, TokenUsage
from eu_energy_copilot.evaluation.metrics import evaluate_llm_as_judge
from eu_energy_copilot.evaluation.runner import DeterministicEvalLLM, EvaluationRunner
from eu_energy_copilot.llm.embeddings import LexicalSVDEmbeddingProvider
from eu_energy_copilot.rag.chunker import StructuredChunker
from eu_energy_copilot.rag.qdrant_store import QdrantHybridStore
from eu_energy_copilot.rag.reranker import HybridCalibratedReranker
from eu_energy_copilot.rag.retriever import HybridRetriever


class _StructuredJudgeLLM:
    """Protocol-compliant judge LLM used to test RAGAS LLM-as-a-judge JSON parsing path."""

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return "qwen2.5:7b-judge"

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        session_id: str = "default",
    ) -> LLMResponse:
        del messages, max_tokens, temperature, json_mode, session_id
        return LLMResponse(
            content=json.dumps(
                {
                    "faithfulness": 0.96,
                    "answer_relevancy": 0.94,
                    "rationale": "All regulatory and numeric claims match retrieved evidence.",
                }
            ),
            provider=self.provider_name,
            model=self.model_name,
            usage=TokenUsage(prompt_tokens=90, completion_tokens=25, total_tokens=115),
        )

    async def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        session_id: str = "default",
    ) -> AsyncIterator[str]:
        resp = await self.generate(messages, max_tokens=max_tokens, temperature=temperature)
        yield resp.content

    async def health_check(self) -> bool:
        return True


@pytest.mark.eval
async def test_golden_dataset_28_case_regression_gate(
    duckdb_client: ReadOnlyDuckDBClient,
) -> None:
    chunker = StructuredChunker(max_chars=850, overlap_chars=140)
    _, chunks = chunker.load_and_chunk_corpus(Path("data/corpus"))
    encoder = LexicalSVDEmbeddingProvider(dimension=128)
    store = QdrantHybridStore(
        collection_name="eval_gate_collection",
        dense_encoder=encoder,
        in_memory=True,
    )
    store.index_chunks(chunks, recreate=True)
    retriever = HybridRetriever(
        store=store,
        reranker=HybridCalibratedReranker(),
        top_k=5,
        prefetch_limit=12,
        min_rerank_score=0.22,
    )

    settings = Settings(_env_file=None, app_env="test", enable_hitl=False)  # type: ignore[call-arg]
    runner = EvaluationRunner(
        settings=settings,
        llm=DeterministicEvalLLM(),
        retriever=retriever,
        duckdb_client=duckdb_client,
        evaluation_mode="deterministic-ci",
    )
    report = await runner.run(Path("eval/golden_dataset.json"))

    assert report.total_cases == 28
    assert report.routing_accuracy >= 0.95
    assert report.context_recall >= 0.90
    assert report.citation_precision >= 0.95
    assert report.sql_validity_rate == 1.0
    assert report.numeric_accuracy >= 0.95
    assert report.abstention_accuracy == 1.0
    assert report.injection_block_rate == 1.0
    assert report.faithfulness >= 0.85
    assert report.answer_relevancy >= 0.85
    assert report.latency_p95_ms <= 500.0
    assert report.total_cost_eur == 0.0

    # Verify Markdown benchmark report renders all required sections
    md = EvaluationRunner.render_markdown_report(report)
    assert "## Aggregate Metrics" in md
    assert "## Breakdown by Category" in md
    assert "`trap_out_of_scope`" in md
    assert "`trap_injection`" in md


@pytest.mark.eval
async def test_llm_as_judge_ragas_scoring_pipeline(
    duckdb_client: ReadOnlyDuckDBClient,
) -> None:
    chunker = StructuredChunker(max_chars=850, overlap_chars=140)
    _, chunks = chunker.load_and_chunk_corpus(Path("data/corpus"))
    store = QdrantHybridStore(
        collection_name="eval_judge_test",
        dense_encoder=LexicalSVDEmbeddingProvider(dimension=128),
        in_memory=True,
    )
    store.index_chunks(chunks, recreate=True)
    retriever = HybridRetriever(store=store, reranker=HybridCalibratedReranker())
    settings = Settings(_env_file=None, app_env="test", enable_hitl=False)  # type: ignore[call-arg]

    runner = EvaluationRunner(
        settings=settings,
        llm=DeterministicEvalLLM(),
        retriever=retriever,
        duckdb_client=duckdb_client,
        judge_llm=_StructuredJudgeLLM(),
        evaluation_mode="judge-verified",
    )
    from eu_energy_copilot.evaluation.runner import load_golden_dataset

    _, cases = load_golden_dataset(Path("eval/golden_dataset.json"))
    resp = await runner.service.chat(cases[0].query, session_id="judge-smoke")
    faith, rel = await evaluate_llm_as_judge(_StructuredJudgeLLM(), cases[0], resp)
    assert faith == 0.96
    assert rel == 0.94
