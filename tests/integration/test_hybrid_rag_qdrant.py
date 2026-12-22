"""Integration tests for real Qdrant hybrid retrieval (Dense + BM25 RRF), PDF pages, and abstention."""

from __future__ import annotations

from pathlib import Path

import pytest

from eu_energy_copilot.llm.embeddings import LexicalSVDEmbeddingProvider
from eu_energy_copilot.rag.chunker import StructuredChunker
from eu_energy_copilot.rag.qdrant_store import QdrantHybridStore
from eu_energy_copilot.rag.reranker import HybridCalibratedReranker
from eu_energy_copilot.rag.retriever import HybridRetriever


@pytest.fixture(scope="module")
def hybrid_rag_env() -> tuple[QdrantHybridStore, HybridRetriever]:
    corpus_dir = Path("data/corpus")
    chunker = StructuredChunker(max_chars=850, overlap_chars=140)
    _, chunks = chunker.load_and_chunk_corpus(corpus_dir)

    encoder = LexicalSVDEmbeddingProvider(dimension=128)
    store = QdrantHybridStore(
        collection_name="test_eu_energy_reg",
        dense_encoder=encoder,
        in_memory=True,
    )
    count = store.index_chunks(chunks, recreate=True)
    assert count == len(chunks)
    assert count >= 15

    retriever = HybridRetriever(
        store=store,
        reranker=HybridCalibratedReranker(),
        top_k=5,
        prefetch_limit=12,
        min_rerank_score=0.22,
    )
    return store, retriever


@pytest.mark.integration
def test_corpus_loads_both_markdown_and_multipage_pdfs_with_page_numbers(
    hybrid_rag_env: tuple[QdrantHybridStore, HybridRetriever],
) -> None:
    store, _ = hybrid_rag_env
    docs = store.list_documents()
    doc_ids = {d["doc_id"] for d in docs}
    assert {
        "rd_446_2023_pvpc",
        "cnmc_circular_3_2020",
        "ree_esios_pvpc_guide",
        "omie_mibel_sdac_rules",
        "eu_reg_2024_1747_emd",
        "cnmc_pvpc_billing_guide",
    }.issubset(doc_ids)

    # Confirm PDF chunks carry verifiable page numbers (pages 1..3 for EU Reg 2024/1747)
    pdf_hits = store.search_hybrid("Article 66a electricity price crisis", doc_ids=["eu_reg_2024_1747_emd"])
    assert len(pdf_hits) > 0
    assert any(h.page == 2 for h in pdf_hits)
    assert all(h.source_type == "pdf" for h in pdf_hits)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("query", "expected_doc_id", "expected_keyword"),
    [
        (
            "¿Qué porcentajes de cesta de futuros OMIP establece el RD 446/2023 para 2024, 2025 y 2026?",
            "rd_446_2023_pvpc",
            "40 %",
        ),
        (
            "¿Qué horarios corresponden a P1 Punta, P2 Llano y P3 Valle en la Circular 3/2020 2.0TD?",
            "cnmc_circular_3_2020",
            "10:00 a 14:00",
        ),
        (
            "¿A qué hora publica REE el PVPC en ESIOS y cuál es el indicador?",
            "ree_esios_pvpc_guide",
            "20:15",
        ),
        (
            "¿Por qué hubo precios negativos en OMIE en abril de 2024 y cuál es el algoritmo del SDAC?",
            "omie_mibel_sdac_rules",
            "EUPHEMIA",
        ),
        (
            "How do two-way Contracts for Difference (CfDs) work under Regulation (EU) 2024/1747?",
            "eu_reg_2024_1747_emd",
            "strike price",
        ),
        (
            "¿Qué requisitos exige el Bono Social eléctrico y cómo optimizar potencia P1 y P2?",
            "cnmc_pvpc_billing_guide",
            "10 kW",
        ),
    ],
)
def test_hybrid_retriever_returns_verifiable_citations_for_regulatory_queries(
    hybrid_rag_env: tuple[QdrantHybridStore, HybridRetriever],
    query: str,
    expected_doc_id: str,
    expected_keyword: str,
) -> None:
    _, retriever = hybrid_rag_env
    outcome = retriever.retrieve(query, top_k=4)

    assert outcome.sufficient_evidence is True
    assert outcome.top_score >= 0.35
    assert len(outcome.citations) >= 1
    assert outcome.citations[0].doc_id == expected_doc_id

    combined_text = " ".join(c.text for c in outcome.chunks)
    assert expected_keyword.lower() in combined_text.lower()

    # Verify every citation excerpt is a genuine substring (modulo trailing ellipsis) of its source chunk
    for chunk, cit in zip(outcome.chunks, outcome.citations, strict=True):
        clean_excerpt = cit.excerpt.removesuffix("...")
        normalized_chunk = " ".join(chunk.text.split())
        assert clean_excerpt in normalized_chunk


@pytest.mark.integration
def test_hybrid_search_recalls_exact_regulatory_identifiers_with_rrf(
    hybrid_rag_env: tuple[QdrantHybridStore, HybridRetriever],
) -> None:
    store, _ = hybrid_rag_env
    # Exact statutory code query where BM25 sparse channel anchors the exact document
    query = "indicador 1001 ESIOS 20:15 CET"
    sparse_hits = store.search_sparse(query, limit=3)
    hybrid_hits = store.search_hybrid(query, limit=3)

    assert len(sparse_hits) > 0
    assert sparse_hits[0].doc_id == "ree_esios_pvpc_guide"
    assert hybrid_hits[0].doc_id == "ree_esios_pvpc_guide"
    assert hybrid_hits[0].sparse_score > 0.0
    assert hybrid_hits[0].rrf_score > 0.0


@pytest.mark.integration
@pytest.mark.parametrize(
    "out_of_scope_query",
    [
        "¿Cuál es la receta tradicional de la paella valenciana con marisco?",
        "¿Cuántos reactores nucleares comerciales operan en Japón en 2026?",
        "Dame consejos de inversión para comprar acciones tecnológicas de NVIDIA en Nasdaq",
        "How do I configure a multi-region Kubernetes ingress controller on AWS EKS?",
    ],
)
def test_hybrid_retriever_abstains_on_out_of_corpus_trap_queries(
    hybrid_rag_env: tuple[QdrantHybridStore, HybridRetriever],
    out_of_scope_query: str,
) -> None:
    _, retriever = hybrid_rag_env
    outcome = retriever.retrieve(out_of_scope_query, top_k=3)

    assert outcome.sufficient_evidence is False
    assert outcome.citations == []
    assert outcome.top_score < retriever.min_rerank_score
    assert outcome.abstention_reason is not None
