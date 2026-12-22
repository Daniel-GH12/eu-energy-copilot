"""Reranking layer: calibrated hybrid semantic-lexical reranker + optional ONNX cross-encoder."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from eu_energy_copilot.config import Settings
from eu_energy_copilot.domain.exceptions import ConfigurationError
from eu_energy_copilot.domain.models import RetrievedChunk
from eu_energy_copilot.llm.embeddings import extract_regulatory_codes, tokenize_regulatory_text


@runtime_checkable
class Reranker(Protocol):
    """Protocol for second-stage relevance reranking over retrieved candidates."""

    @property
    def name(self) -> str: ...

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]: ...


class HybridCalibratedReranker:
    """Calibrated multi-signal reranker producing well-separated [0, 1] grounding scores.

    Combines dense cosine similarity, BM25 sparse score, accent/stem-aware lexical coverage,
    section-header alignment, and exact Spanish/EU regulatory code matching with a
    low-coverage grounding damper that suppresses out-of-corpus hallucinations.
    """

    _GENERIC_QUERY_TOKENS: frozenset[str] = frozenset(
        {
            "how",
            "do",
            "does",
            "did",
            "can",
            "could",
            "would",
            "should",
            "explain",
            "tell",
            "give",
            "under",
            "work",
            "works",
            "cuanto",
            "cuantos",
            "cuanta",
            "cuantas",
            "cuales",
            "porque",
            "explica",
            "dame",
            "sobre",
            "entre",
            "tiene",
            "tienen",
            "opera",
            "operan",
        }
    )

    @property
    def name(self) -> str:
        return "hybrid_scorer"

    @staticmethod
    def _stem_set(tokens: set[str]) -> set[str]:
        return {t[:6] if len(t) >= 6 else t for t in tokens}

    @classmethod
    def _substantive_tokens(cls, tokens: set[str]) -> set[str]:
        """Filter generic question verbs and standalone 4-digit years when measuring topical overlap."""
        filtered = {
            t
            for t in tokens
            if t not in cls._GENERIC_QUERY_TOKENS and not (len(t) == 4 and t.isdigit())
        }
        return filtered or tokens

    def score_pair(self, query: str, chunk: RetrievedChunk) -> float:
        q_tokens = set(tokenize_regulatory_text(query, remove_stopwords=True))
        if not q_tokens:
            return 0.0

        q_content = self._substantive_tokens(q_tokens)
        full_text = f"{chunk.document_title} {chunk.section} {chunk.text}"
        doc_tokens = set(tokenize_regulatory_text(full_text, remove_stopwords=True))
        header_tokens = set(
            tokenize_regulatory_text(f"{chunk.document_title} {chunk.section}", remove_stopwords=True)
        )

        exact_overlap = len(q_content & doc_tokens) / len(q_content)
        stem_overlap = len(self._stem_set(q_content) & self._stem_set(doc_tokens)) / len(q_content)
        lexical_coverage = 0.72 * exact_overlap + 0.28 * stem_overlap
        header_overlap = len(q_content & header_tokens) / len(q_content)

        q_codes = extract_regulatory_codes(query)
        doc_codes = extract_regulatory_codes(full_text)
        code_match = (len(q_codes & doc_codes) / len(q_codes)) if q_codes else 0.0

        dense_pos = max(0.0, min(1.0, chunk.dense_score))
        sparse_norm = 1.0 - math.exp(-max(0.0, chunk.sparse_score) / 6.0)

        # Hallucination gate: out-of-domain queries with zero lexical/sparse support stay strictly low
        if lexical_coverage == 0.0 and code_match == 0.0 and chunk.sparse_score <= 0.0:
            return round(min(dense_pos * 0.15, 0.10), 6)

        score = (
            0.30 * dense_pos
            + 0.36 * lexical_coverage
            + 0.16 * sparse_norm
            + 0.10 * header_overlap
            + 0.18 * code_match
        )

        # Multiplicative grounding damper: prevents weak single-word or noisy cosine matches
        # from crossing the abstention threshold on out-of-corpus trap queries.
        if code_match == 0.0 and lexical_coverage < 0.25:
            damper = (lexical_coverage / 0.25) ** 1.5
            score *= max(0.15, damper)

        # If query explicitly cites a regulatory code that is absent from this chunk, down-weight
        if q_codes and code_match == 0.0:
            score *= 0.80

        return round(max(0.0, min(1.0, score)), 6)

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        scored: list[RetrievedChunk] = []
        for chunk in candidates:
            rel_score = self.score_pair(query, chunk)
            scored.append(chunk.model_copy(update={"rerank_score": rel_score}))

        scored.sort(key=lambda c: (-c.rerank_score, -c.rrf_score, c.chunk_id))
        return scored[:top_k]


class CrossEncoderReranker:
    """Optional ONNX cross-encoder reranker via fastembed (`pip install -e '.[ml]'`)."""

    def __init__(self, *, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:
            raise ConfigurationError(
                "fastembed is required for RERANKER_PROVIDER=cross_encoder. "
                "Install with `pip install -e '.[ml]'` or set RERANKER_PROVIDER=hybrid_scorer."
            ) from exc
        self._model_name = model_name
        self._encoder = TextCrossEncoder(model_name=model_name)

    @property
    def name(self) -> str:
        return f"cross_encoder:{self._model_name}"

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        docs = [f"{c.document_title} | {c.section}\n{c.text}" for c in candidates]
        raw_scores = list(self._encoder.rerank(query, docs))
        scored: list[RetrievedChunk] = []
        for chunk, raw in zip(candidates, raw_scores, strict=True):
            # Map logit smoothly to (0, 1) via sigmoid for uniform threshold gating
            prob = 1.0 / (1.0 + math.exp(-float(raw)))
            scored.append(chunk.model_copy(update={"rerank_score": round(prob, 6)}))
        scored.sort(key=lambda c: (-c.rerank_score, -c.rrf_score, c.chunk_id))
        return scored[:top_k]


def create_reranker(settings: Settings) -> Reranker:
    """Instantiate configured reranker."""
    if settings.reranker_provider == "hybrid_scorer":
        return HybridCalibratedReranker()
    if settings.reranker_provider == "cross_encoder":
        return CrossEncoderReranker(model_name=settings.reranker_model)
    raise ConfigurationError(f"Unsupported RERANKER_PROVIDER: {settings.reranker_provider}")
