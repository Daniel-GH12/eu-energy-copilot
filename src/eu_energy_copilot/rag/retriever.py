"""End-to-end hybrid retriever with verifiable citation extraction and abstention gating."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from eu_energy_copilot.domain.models import Citation, RetrievedChunk
from eu_energy_copilot.llm.embeddings import tokenize_regulatory_text
from eu_energy_copilot.rag.qdrant_store import QdrantHybridStore
from eu_energy_copilot.rag.reranker import HybridCalibratedReranker, Reranker

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class RetrievalOutcome(BaseModel):
    """Structured result from the hybrid RAG pipeline including abstention judgment."""

    model_config = ConfigDict(extra="forbid")

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    sufficient_evidence: bool = False
    top_score: float = Field(default=0.0, ge=0.0)
    abstention_reason: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


def extract_best_excerpt(query: str, text: str, *, max_chars: int = 280) -> str:
    """Select the most relevant verbatim sentence window from `text` for verifiable citations."""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_chars:
        return clean

    q_tokens = set(tokenize_regulatory_text(query, remove_stopwords=True))
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean) if s.strip()]
    if not sentences:
        return clean[:max_chars].rstrip() + "..."

    best_idx = 0
    best_overlap = -1
    for idx, sent in enumerate(sentences):
        s_tokens = set(tokenize_regulatory_text(sent, remove_stopwords=True))
        overlap = len(q_tokens & s_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = idx

    # Build a contiguous verbatim snippet starting at the best sentence
    excerpt = sentences[best_idx]
    for nxt in sentences[best_idx + 1 :]:
        if len(excerpt) + 1 + len(nxt) <= max_chars:
            excerpt = f"{excerpt} {nxt}"
        else:
            break

    if len(excerpt) > max_chars:
        cut = excerpt.rfind(" ", 0, max_chars - 3)
        excerpt = (excerpt[:cut] if cut > 40 else excerpt[: max_chars - 3]).rstrip() + "..."
    return excerpt


class HybridRetriever:
    """Orchestrates Qdrant hybrid search (dense + BM25 RRF), reranking, citations, and abstention."""

    def __init__(
        self,
        *,
        store: QdrantHybridStore,
        reranker: Reranker | None = None,
        top_k: int = 5,
        prefetch_limit: int = 12,
        min_rerank_score: float = 0.22,
    ) -> None:
        self.store = store
        self.reranker = reranker or HybridCalibratedReranker()
        self.top_k = top_k
        self.prefetch_limit = prefetch_limit
        self.min_rerank_score = min_rerank_score

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        doc_ids: Sequence[str] | None = None,
        min_score: float | None = None,
    ) -> RetrievalOutcome:
        """Run hybrid retrieval + reranking and return verifiable citations or abstention signal."""
        start = time.perf_counter()
        k = top_k or self.top_k
        threshold = self.min_rerank_score if min_score is None else min_score

        if not query.strip():
            return RetrievalOutcome(
                query=query,
                sufficient_evidence=False,
                top_score=0.0,
                abstention_reason="Empty query cannot be grounded in documentary evidence.",
                latency_ms=0.0,
            )

        candidates = self.store.search_hybrid(
            query,
            limit=max(k * 2, self.prefetch_limit),
            prefetch_limit=self.prefetch_limit,
            doc_ids=doc_ids,
        )
        reranked = self.reranker.rerank(query, candidates, top_k=k)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if not reranked:
            return RetrievalOutcome(
                query=query,
                sufficient_evidence=False,
                top_score=0.0,
                abstention_reason="No matching regulatory passages found in Qdrant index.",
                latency_ms=elapsed_ms,
            )

        top_score = reranked[0].rerank_score
        if top_score < threshold:
            return RetrievalOutcome(
                query=query,
                chunks=reranked,
                citations=[],
                sufficient_evidence=False,
                top_score=top_score,
                abstention_reason=(
                    f"Top retrieved evidence score ({top_score:.3f}) is below minimum grounding "
                    f"threshold ({threshold:.3f}). Refusing to speculate without documentary proof."
                ),
                latency_ms=elapsed_ms,
            )

        # Keep chunks meeting at least half the threshold (and top-1 always passes >= threshold)
        floor = max(threshold * 0.60, 0.12)
        qualified = [c for c in reranked if c.rerank_score >= floor]
        citations = [
            Citation(
                citation_id=f"C{idx}",
                doc_id=chunk.doc_id,
                document_title=chunk.document_title,
                source_org=chunk.source_org,
                section=chunk.section,
                page=chunk.page,
                excerpt=extract_best_excerpt(query, chunk.text),
                score=chunk.rerank_score,
                source_url=chunk.source_url,
            )
            for idx, chunk in enumerate(qualified, start=1)
        ]
        return RetrievalOutcome(
            query=query,
            chunks=qualified,
            citations=citations,
            sufficient_evidence=True,
            top_score=top_score,
            abstention_reason=None,
            latency_ms=elapsed_ms,
        )

    def format_context_for_llm(self, outcome: RetrievalOutcome) -> str:
        """Format qualified chunks with explicit [C1..Cn] citation anchors for grounded synthesis."""
        if not outcome.sufficient_evidence or not outcome.chunks:
            return "NO_SUFFICIENT_DOCUMENTARY_EVIDENCE"

        blocks: list[str] = []
        for idx, chunk in enumerate(outcome.chunks, start=1):
            page_str = f"p. {chunk.page}" if chunk.page is not None else "Markdown"
            blocks.append(
                f"[C{idx}] Document: {chunk.document_title} ({chunk.source_org}) | "
                f"Section: {chunk.section} | Location: {page_str} | Score: {chunk.rerank_score:.3f}\n"
                f"Excerpt:\n{chunk.text}"
            )
        return "\n\n---\n\n".join(blocks)

    def list_indexed_documents(self) -> list[dict[str, Any]]:
        """Expose indexed corpus catalog (shared with API and MCP resources)."""
        return self.store.list_documents()
