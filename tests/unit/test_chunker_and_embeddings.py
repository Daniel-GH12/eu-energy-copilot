"""Unit tests for structured Markdown/PDF chunking, BM25 sparse encoder, and LSA dense embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from eu_energy_copilot.llm.embeddings import (
    BM25SparseEncoder,
    LexicalSVDEmbeddingProvider,
    extract_regulatory_codes,
    tokenize_regulatory_text,
)
from eu_energy_copilot.rag.chunker import CorpusDocumentMeta, StructuredChunker
from eu_energy_copilot.rag.retriever import extract_best_excerpt


@pytest.mark.unit
def test_tokenizer_preserves_regulatory_codes_and_folds_accents() -> None:
    tokens = tokenize_regulatory_text("Regulación del PVPC según RD 446/2023 y tarifa 2.0TD P1")
    assert "regulacion" in tokens
    assert "pvpc" in tokens
    assert "446/2023" in tokens
    assert "2.0td" in tokens
    assert "p1" in tokens

    codes = extract_regulatory_codes("Circular 3/2020 de la CNMC sobre 2.0TD y RD 446/2023")
    assert "circular 3/2020" in codes
    assert "cnmc" in codes
    assert "2.0td" in codes
    assert "rd 446/2023" in codes


@pytest.mark.unit
def test_bm25_sparse_encoder_is_deterministic_and_positive() -> None:
    encoder = BM25SparseEncoder()
    v1 = encoder.encode_document("RD 446/2023 cesta de futuros OMIP 25% en 2024")
    v2 = encoder.encode_document("RD 446/2023 cesta de futuros OMIP 25% en 2024")
    assert v1 == v2
    assert len(v1.indices) > 0
    assert all(idx >= 0 for idx in v1.indices)
    assert all(val > 0.0 for val in v1.values)


@pytest.mark.unit
def test_lexical_svd_embeddings_fit_normalize_and_persist(tmp_path: Path) -> None:
    texts = [
        "Real Decreto 446/2023 reforma PVPC cesta de futuros OMIP volatilidad",
        "Circular 3/2020 CNMC peajes 2.0TD periodos P1 Punta P2 Llano P3 Valle",
        "OMIE mercado diario MIBEL precio marginal EUPHEMIA curva de pato solar",
        "Regulation EU 2024/1747 two-way contracts for difference CfD and PPAs",
    ]
    emb = LexicalSVDEmbeddingProvider(dimension=32)
    emb.fit(texts)
    vecs = emb.embed_documents(texts)
    assert len(vecs) == 4
    assert all(len(v) == 32 for v in vecs)

    # Unit norm check
    norms = [float(np.linalg.norm(v)) for v in vecs]
    assert all(abs(n - 1.0) < 1e-4 for n in norms)

    # Save & reload yields identical query vector
    q_before = emb.embed_query("volatilidad PVPC futuros OMIP")
    emb.save_state(tmp_path)
    emb_reloaded = LexicalSVDEmbeddingProvider(dimension=32)
    assert emb_reloaded.load_state(tmp_path) is True
    q_after = emb_reloaded.embed_query("volatilidad PVPC futuros OMIP")
    assert q_before == q_after


@pytest.mark.unit
def test_markdown_chunker_preserves_heading_breadcrumbs_and_excerpt() -> None:
    meta = CorpusDocumentMeta(
        doc_id="test_doc",
        filename="test.md",
        title="Test Regulation",
        source_org="CNMC",
        source_type="markdown",
        effective_date="2024-01-01",
        language="es",
        source_url="https://example.org",
    )
    md = (
        "# Title\n\n"
        "## 1. Peajes\n\n"
        "Texto introductorio sobre peajes.\n\n"
        "### 1.1 Horarios 2.0TD\n\n"
        "El periodo P1 Punta aplica de 10:00 a 14:00 y de 18:00 a 22:00 en dias laborables.\n"
    )
    chunker = StructuredChunker(max_chars=500, overlap_chars=60)
    chunks = chunker.chunk_markdown(meta, md)
    assert len(chunks) == 2
    assert chunks[0].section == "1. Peajes"
    assert chunks[1].section == "1. Peajes > 1.1 Horarios 2.0TD"
    assert all(c.page is None for c in chunks)

    excerpt = extract_best_excerpt("horario P1 Punta", chunks[1].text, max_chars=120)
    assert "P1 Punta" in excerpt
    assert excerpt in chunks[1].text
