"""Shared runtime bootstrap wiring DuckDB, Qdrant hybrid RAG, LLM provider, and observability."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from eu_energy_copilot.analytics.duckdb_client import ReadOnlyDuckDBClient
from eu_energy_copilot.analytics.seed import seed_energy_duckdb
from eu_energy_copilot.config import Settings
from eu_energy_copilot.llm.embeddings import create_embedding_provider
from eu_energy_copilot.llm.factory import create_llm_provider
from eu_energy_copilot.llm.providers import BudgetedLLMProvider
from eu_energy_copilot.observability.exporters import build_default_exporters
from eu_energy_copilot.observability.tracer import TraceStore
from eu_energy_copilot.rag.chunker import StructuredChunker
from eu_energy_copilot.rag.qdrant_store import QdrantHybridStore
from eu_energy_copilot.rag.reranker import create_reranker
from eu_energy_copilot.rag.retriever import HybridRetriever

logger = logging.getLogger(__name__)


@dataclass
class RuntimeComponents:
    """Initialized core domain services shared across FastAPI, MCP server, and evaluation CLI."""

    settings: Settings
    duckdb_client: ReadOnlyDuckDBClient
    qdrant_store: QdrantHybridStore
    retriever: HybridRetriever
    llm: BudgetedLLMProvider
    trace_store: TraceStore

    def close(self) -> None:
        self.qdrant_store.close()


def ensure_local_data_ready(
    settings: Settings,
    *,
    corpus_dir: Path = Path("data/corpus"),
) -> None:
    """Auto-seed DuckDB warehouse if missing so Docker/local startup works with zero manual steps."""
    if not settings.duckdb_path.exists():
        logger.info("DuckDB warehouse missing at %s; generating deterministic seed...", settings.duckdb_path)
        seed_energy_duckdb(settings.duckdb_path, start_year=2024, end_year=2025, seed=42)

    if not corpus_dir.exists():
        logger.warning("Corpus directory %s not found; skipping corpus check.", corpus_dir)


def build_runtime_components(
    settings: Settings,
    *,
    corpus_dir: Path = Path("data/corpus"),
    auto_bootstrap: bool = True,
    require_llm: bool = True,
) -> RuntimeComponents:
    """Wire all production components from Settings with optional zero-touch data bootstrap."""
    if auto_bootstrap:
        ensure_local_data_ready(settings, corpus_dir=corpus_dir)

    duckdb_client = ReadOnlyDuckDBClient(
        settings.duckdb_path,
        max_rows=settings.sql_max_rows,
        timeout_seconds=settings.sql_timeout_seconds,
    )

    dense_encoder = create_embedding_provider(settings)
    qdrant_store = QdrantHybridStore(
        collection_name=settings.qdrant_collection,
        dense_encoder=dense_encoder,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
        path=settings.qdrant_path,
    )

    if auto_bootstrap and not qdrant_store.health_check() and (corpus_dir / "manifest.json").exists():
        logger.info("Qdrant collection '%s' empty; ingesting regulatory corpus...", settings.qdrant_collection)
        chunker = StructuredChunker(max_chars=850, overlap_chars=140)
        _, chunks = chunker.load_and_chunk_corpus(corpus_dir)
        qdrant_store.index_chunks(chunks, recreate=True)

    reranker = create_reranker(settings)
    retriever = HybridRetriever(
        store=qdrant_store,
        reranker=reranker,
        top_k=settings.rag_top_k,
        prefetch_limit=settings.rag_prefetch_limit,
        min_rerank_score=settings.rag_min_rerank_score,
    )

    if require_llm:
        llm = create_llm_provider(settings)
    else:
        # MCP-only mode only uses retrieval + DuckDB; construct default Ollama provider without cloud keys
        fallback_settings = settings.model_copy(update={"llm_provider": "ollama"})
        llm = create_llm_provider(fallback_settings)

    trace_store = TraceStore(exporters=build_default_exporters(settings))
    return RuntimeComponents(
        settings=settings,
        duckdb_client=duckdb_client,
        qdrant_store=qdrant_store,
        retriever=retriever,
        llm=llm,
        trace_store=trace_store,
    )
