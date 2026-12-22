"""Qdrant hybrid vector store (Dense Cosine + Native BM25 Sparse IDF + Server-Side RRF Fusion)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from eu_energy_copilot.domain.models import RetrievedChunk
from eu_energy_copilot.llm.embeddings import BM25SparseEncoder, DenseEmbeddingProvider
from eu_energy_copilot.rag.chunker import DocumentChunk


def _chunk_point_uuid(chunk_id: str) -> str:
    """Deterministic UUIDv5 point identifier enabling idempotent Qdrant upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"eu-energy-copilot:{chunk_id}"))


class QdrantHybridStore:
    """Manages a Qdrant collection with named dense + IDF sparse vectors and RRF hybrid search."""

    def __init__(
        self,
        *,
        collection_name: str,
        dense_encoder: DenseEmbeddingProvider,
        sparse_encoder: BM25SparseEncoder | None = None,
        url: str | None = None,
        api_key: str | None = None,
        path: Path | str | None = None,
        in_memory: bool = False,
    ) -> None:
        self.collection_name = collection_name
        self.dense_encoder = dense_encoder
        self.sparse_encoder = sparse_encoder or BM25SparseEncoder()
        self._state_dir: Path | None = None

        if in_memory:
            self.client = QdrantClient(":memory:")
        elif url:
            self.client = QdrantClient(url=url, api_key=api_key, timeout=15)
            if path is not None:
                self._state_dir = Path(path)
        else:
            local_path = Path(path or "data/qdrant_local")
            local_path.mkdir(parents=True, exist_ok=True)
            self._state_dir = local_path
            self.client = QdrantClient(path=str(local_path))

        if self._state_dir is not None:
            self.dense_encoder.load_state(self._state_dir)

    def ensure_collection(self, *, recreate: bool = False) -> None:
        """Create (or recreate) the Qdrant hybrid collection with dense + sparse IDF vectors."""
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.dense_encoder.dimension,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

    def index_chunks(self, chunks: Sequence[DocumentChunk], *, recreate: bool = True) -> int:
        """Fit local encoders (if applicable), encode dense + sparse vectors, and upsert into Qdrant."""
        if not chunks:
            return 0

        embed_inputs = [chunk.embedding_text() for chunk in chunks]
        self.dense_encoder.fit(embed_inputs)
        if self._state_dir is not None:
            self.dense_encoder.save_state(self._state_dir)

        self.ensure_collection(recreate=recreate)
        dense_vectors = self.dense_encoder.embed_documents(embed_inputs)

        points: list[models.PointStruct] = []
        for chunk, dense_vec in zip(chunks, dense_vectors, strict=True):
            sparse_data = self.sparse_encoder.encode_document(chunk.embedding_text())
            points.append(
                models.PointStruct(
                    id=_chunk_point_uuid(chunk.chunk_id),
                    vector={
                        "dense": dense_vec,
                        "sparse": models.SparseVector(
                            indices=sparse_data.indices,
                            values=sparse_data.values,
                        ),
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "document_title": chunk.document_title,
                        "source_org": chunk.source_org,
                        "source_type": chunk.source_type,
                        "section": chunk.section,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                        "source_url": chunk.source_url,
                        "token_count": chunk.token_count,
                    },
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return len(points)

    @staticmethod
    def _build_filter(doc_ids: Sequence[str] | None) -> models.Filter | None:
        if not doc_ids:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchAny(any=list(doc_ids)),
                )
            ]
        )

    @staticmethod
    def _point_to_chunk(
        point: models.ScoredPoint,
        *,
        dense_score: float = 0.0,
        sparse_score: float = 0.0,
        rrf_score: float = 0.0,
    ) -> RetrievedChunk:
        payload: dict[str, Any] = point.payload or {}
        raw_page = payload.get("page")
        page = int(raw_page) if raw_page is not None else None
        source_type_raw = str(payload.get("source_type", "markdown"))
        source_type = "pdf" if source_type_raw == "pdf" else "markdown"
        return RetrievedChunk(
            chunk_id=str(payload["chunk_id"]),
            doc_id=str(payload["doc_id"]),
            document_title=str(payload["document_title"]),
            source_org=str(payload["source_org"]),
            source_type=source_type,
            section=str(payload["section"]),
            page=page,
            text=str(payload["text"]),
            source_url=str(payload["source_url"]),
            dense_score=round(float(dense_score), 6),
            sparse_score=round(float(sparse_score), 6),
            rrf_score=round(float(rrf_score), 6),
            rerank_score=round(float(rrf_score), 6),
        )

    def search_dense(
        self,
        query: str,
        *,
        limit: int = 8,
        doc_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run pure dense cosine similarity search against Qdrant."""
        dense_vec = self.dense_encoder.embed_query(query)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_vec,
            using="dense",
            query_filter=self._build_filter(doc_ids),
            limit=limit,
            with_payload=True,
        )
        return [
            self._point_to_chunk(pt, dense_score=float(pt.score), rrf_score=float(pt.score))
            for pt in response.points
        ]

    def search_sparse(
        self,
        query: str,
        *,
        limit: int = 8,
        doc_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run pure BM25 IDF sparse lexical search against Qdrant."""
        sparse_data = self.sparse_encoder.encode_query(query)
        if not sparse_data.indices:
            return []
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=models.SparseVector(indices=sparse_data.indices, values=sparse_data.values),
            using="sparse",
            query_filter=self._build_filter(doc_ids),
            limit=limit,
            with_payload=True,
        )
        return [
            self._point_to_chunk(pt, sparse_score=float(pt.score), rrf_score=float(pt.score))
            for pt in response.points
        ]

    def search_hybrid(
        self,
        query: str,
        *,
        limit: int = 10,
        prefetch_limit: int = 12,
        doc_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run native Qdrant hybrid search (Dense + Sparse BM25 IDF fused via Reciprocal Rank Fusion)."""
        dense_vec = self.dense_encoder.embed_query(query)
        sparse_data = self.sparse_encoder.encode_query(query)
        q_filter = self._build_filter(doc_ids)

        prefetches: list[models.Prefetch] = [
            models.Prefetch(
                query=dense_vec,
                using="dense",
                limit=prefetch_limit,
                filter=q_filter,
            )
        ]
        if sparse_data.indices:
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_data.indices,
                        values=sparse_data.values,
                    ),
                    using="sparse",
                    limit=prefetch_limit,
                    filter=q_filter,
                )
            )

        hybrid_resp = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

        # Collect per-channel diagnostic scores for reranking calibration & tracing
        dense_scores = {
            c.chunk_id: c.dense_score
            for c in self.search_dense(query, limit=prefetch_limit, doc_ids=doc_ids)
        }
        sparse_scores = {
            c.chunk_id: c.sparse_score
            for c in self.search_sparse(query, limit=prefetch_limit, doc_ids=doc_ids)
        }

        results: list[RetrievedChunk] = []
        for pt in hybrid_resp.points:
            payload = pt.payload or {}
            cid = str(payload.get("chunk_id", ""))
            results.append(
                self._point_to_chunk(
                    pt,
                    dense_score=dense_scores.get(cid, 0.0),
                    sparse_score=sparse_scores.get(cid, 0.0),
                    rrf_score=float(pt.score),
                )
            )
        return results

    def list_documents(self) -> list[dict[str, Any]]:
        """List all indexed regulatory documents with chunk counts and metadata."""
        if not self.client.collection_exists(self.collection_name):
            return []

        docs: dict[str, dict[str, Any]] = {}
        offset: Any = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                payload = pt.payload or {}
                doc_id = str(payload.get("doc_id", ""))
                if doc_id not in docs:
                    docs[doc_id] = {
                        "doc_id": doc_id,
                        "document_title": str(payload.get("document_title", "")),
                        "source_org": str(payload.get("source_org", "")),
                        "source_type": str(payload.get("source_type", "")),
                        "source_url": str(payload.get("source_url", "")),
                        "chunk_count": 0,
                    }
                docs[doc_id]["chunk_count"] += 1
            if next_offset is None:
                break
            offset = next_offset
        return sorted(docs.values(), key=lambda d: str(d["doc_id"]))

    def count_points(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        result = self.client.count(collection_name=self.collection_name, exact=True)
        return int(result.count)

    def health_check(self) -> bool:
        try:
            return self.client.collection_exists(self.collection_name) and self.count_points() > 0
        except Exception:
            return False

    def close(self) -> None:
        self.client.close()
