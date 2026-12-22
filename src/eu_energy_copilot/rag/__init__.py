"""Hybrid RAG subsystem: structured chunking, Qdrant dense+BM25 store, reranking, and citations."""

from eu_energy_copilot.rag.chunker import CorpusDocumentMeta, DocumentChunk, StructuredChunker
from eu_energy_copilot.rag.qdrant_store import QdrantHybridStore
from eu_energy_copilot.rag.reranker import (
    CrossEncoderReranker,
    HybridCalibratedReranker,
    Reranker,
    create_reranker,
)
from eu_energy_copilot.rag.retriever import HybridRetriever, RetrievalOutcome, extract_best_excerpt

__all__ = [
    "CorpusDocumentMeta",
    "CrossEncoderReranker",
    "DocumentChunk",
    "HybridCalibratedReranker",
    "HybridRetriever",
    "QdrantHybridStore",
    "Reranker",
    "RetrievalOutcome",
    "StructuredChunker",
    "create_reranker",
    "extract_best_excerpt",
]
