"""CLI pipeline to chunk the Spanish/EU regulatory corpus and index hybrid vectors into Qdrant."""

from __future__ import annotations

import argparse
from pathlib import Path

from eu_energy_copilot.config import get_settings
from eu_energy_copilot.llm.embeddings import create_embedding_provider
from eu_energy_copilot.rag.chunker import StructuredChunker
from eu_energy_copilot.rag.qdrant_store import QdrantHybridStore
from eu_energy_copilot.rag.reranker import create_reranker
from eu_energy_copilot.rag.retriever import HybridRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest Spanish/EU energy regulatory corpus (Markdown + PDF) into Qdrant."
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=Path("data/corpus"),
        help="Directory containing manifest.json and regulatory source documents.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=850,
        help="Maximum characters per structured chunk.",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=140,
        help="Character overlap between adjacent chunks within a section.",
    )
    parser.add_argument(
        "--smoke-query",
        type=str,
        default="¿Qué porcentaje de cesta de futuros OMIP establece el RD 446/2023 en 2024 y 2025?",
        help="Smoke query executed after ingestion to verify hybrid retrieval.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()

    chunker = StructuredChunker(max_chars=args.max_chars, overlap_chars=args.overlap_chars)
    metas, chunks = chunker.load_and_chunk_corpus(args.corpus_dir)

    dense_encoder = create_embedding_provider(settings)
    store = QdrantHybridStore(
        collection_name=settings.qdrant_collection,
        dense_encoder=dense_encoder,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
        path=settings.qdrant_path,
    )
    try:
        indexed = store.index_chunks(chunks, recreate=True)
        print(
            f"Indexed {indexed} chunks across {len(metas)} regulatory documents "
            f"(embedding={dense_encoder.provider_name}, dim={dense_encoder.dimension})"
        )
        for doc in store.list_documents():
            print(
                f"  - {doc['doc_id']} [{doc['source_type']}]: {doc['chunk_count']} chunks "
                f"({doc['source_org']})"
            )

        reranker = create_reranker(settings)
        retriever = HybridRetriever(
            store=store,
            reranker=reranker,
            top_k=settings.rag_top_k,
            prefetch_limit=settings.rag_prefetch_limit,
            min_rerank_score=settings.rag_min_rerank_score,
        )
        outcome = retriever.retrieve(args.smoke_query, top_k=3)
        print(
            f"\nSmoke Query ({outcome.latency_ms:.1f} ms | sufficient={outcome.sufficient_evidence} "
            f"| top_score={outcome.top_score:.3f}):"
        )
        for cit in outcome.citations:
            loc = f"p.{cit.page}" if cit.page else "MD"
            print(f"  [{cit.citation_id}] {cit.doc_id} ({loc} | {cit.section}) score={cit.score:.3f}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
