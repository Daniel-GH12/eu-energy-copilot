# ADR-001: Hybrid Qdrant Retrieval (Dense + Native BM25 Sparse + RRF)

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
Spanish and European electricity market documentation contains exact regulatory identifiers (`RD 446/2023`, `Circular 3/2020`, `2.0TD`, `P1/P2/P3`, `OMIE`, `ESIOS`, `MIBEL`, `SDAC`) alongside semantic conceptual questions (e.g., "how does the futures basket stabilize retail volatility?"). Pure dense vector search frequently under-ranks exact statutory codes, whereas pure lexical BM25 misses paraphrased semantic queries.

## Decision
Use **Qdrant** with dual named vectors (`dense` cosine + `sparse` with `Modifier.IDF` BM25 weights), combining candidates server-side via `Prefetch` + `FusionQuery(Fusion.RRF)` followed by a pluggable reranker. Maintain identical Qdrant Query API calls across both Docker server mode (`QDRANT_URL`) and embedded local disk/in-memory mode (`QDRANT_PATH`) so CI and local tests exercise the real engine without mocks.

## Consequences
- **Positive:** High recall on both exact statutory citations and paraphrased ES/EN questions; zero-mock integration testing; 0 EUR local deployment.
- **Trade-offs:** Slightly larger index footprint (dense + sparse postings) and ingestion pipeline complexity compared to single-vector stores.
