# EU Energy Copilot — Multi-Agent Regulatory RAG & Safe Text-to-SQL Platform

[![CI](https://github.com/Daniel-GH12/eu-energy-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Daniel-GH12/eu-energy-copilot/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20%2B%20SSE-009688?logo=fastapi&logoColor=white)](src/eu_energy_copilot/api/app.py)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](src/eu_energy_copilot/agents/graph.py)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20Hybrid%20RRF-DC244C)](src/eu_energy_copilot/rag/qdrant_store.py)
[![DuckDB](https://img.shields.io/badge/Analytics-DuckDB%20Read--Only-FFF000?logo=duckdb&logoColor=black)](src/eu_energy_copilot/analytics/duckdb_client.py)
[![MCP](https://img.shields.io/badge/Protocol-MCP%20Server-6E56CF)](src/eu_energy_copilot/mcp_server/server.py)
[![FinOps](https://img.shields.io/badge/FinOps-0%20EUR%20Local%20%7C%20%3C2%20EUR%2Fmo-2E7D32)](#finops--provider-abstraction)

A production-grade **AI Engineering** backend and multi-agent system for European and Spanish electricity market regulation and **OMIE Spot vs. REE PVPC** analytics. Built as the GenAI & Agentic companion to `eu-energy-lakehouse` with the same engineering rigor: reproducible data without external credentials, strict typing (`mypy --strict`), AST-level SQL security, native Human-in-the-Loop (HITL) checkpointing, Model Context Protocol (MCP) interoperability, structured observability, automated LLM evaluation gates, and hard FinOps spending controls (**0 EUR/month locally via Ollama** or **< 2 EUR/month on cloud APIs**).

---

## Core Capabilities

1. **Hybrid Regulatory RAG with Verifiable Citations & Hallucination Control**
   - Indexes real Spanish/EU electricity regulatory documents (Markdown + multi-page PDFs: **RD 446/2023 PVPC Reform**, **CNMC Circular 3/2020 2.0TD Tolls**, **REE/ESIOS PVPC Guide**, **OMIE MIBEL/SDAC Rules**, **Regulation (EU) 2024/1747 EMD Reform**, and **CNMC Bono Social & Billing Guide**).
   - Structure-preserving chunking (Markdown heading breadcrumbs + 1-indexed PDF page tracking), bilingual ES/EN regulatory tokenizer, **Qdrant hybrid search** (`dense` cosine + `sparse` BM25 with native `Modifier.IDF`, fused server-side via `Prefetch` + `Fusion.RRF`), and calibrated multi-signal reranking (with optional ONNX `CrossEncoderReranker`).
   - Returns verbatim excerpts tied to document, section, and page (`[C1]`, `[C2]`), and **deterministically abstains** when evidence falls below confidence thresholds.

2. **Safe Read-Only Text-to-SQL Analytics over DuckDB**
   - Connects to DuckDB marts (`mart_spot_vs_pvpc_hourly`, `mart_daily_energy_summary`, `mart_tariff_period_monthly`, `lakehouse_metadata`) compatible with `eu-energy-lakehouse`, bundled with a deterministic 2-year seed (**17,544 hourly records**, 2024–2025) modeling Spanish 2.0TD P1/P2/P3 periods, spring solar duck curve negative/zero spot hours, and the RD 446/2023 futures basket transition (25% in 2024 -> 40% in 2025).
   - Dual-layer defense: **`sqlglot` AST firewall** (single `SELECT`/`WITH` statement only, whitelisted mart tables + CTEs, blocks DDL/DML and DuckDB file/secret functions like `COPY`, `ATTACH`, `read_csv_auto`, `read_parquet`, `duckdb_secrets`, enforces `LIMIT <= 200`) + **`duckdb.connect(..., read_only=True, config={"enable_external_access": False})`** with interrupt-based execution timeout and bounded self-repair (max 2 retries).

3. **LangGraph Multi-Agent Orchestration, Memory & Native HITL**
   - Typed `StateGraph` with dynamic routing (`rag_only`, `sql_only`, **parallel `hybrid` fan-out** executing `rag_agent` and `sql_agent` concurrently, and `out_of_scope`).
   - Dedicated `verifier` guardrail node validating inline citations, blocking fabricated IDs, re-verifying SQL safety, and running a bounded synthesis repair loop or abstention.
   - Persistent multi-turn session memory via **`AsyncSqliteSaver`** and native **Human-in-the-Loop** suspension (`langgraph.types.interrupt()` + `Command(resume=...)`) for critical operations (official regulatory reports, audit filings, broad SQL scans, or explicit `require_approval=true`).

4. **Async FastAPI (SSE) + Official MCP Server + Observability**
   - Async REST & Server-Sent Events (`POST /api/v1/chat/stream`), strict Pydantic v2 (`extra="forbid"`), `/health` & `/ready` probes, HITL `/api/v1/runs/{run_id}/resume`, and structured error responses.
   - Official Python SDK **MCP Server** (`eu_energy_copilot.mcp_server`) sharing the exact same domain services and security guardrails.
   - Structured per-node tracing (`RunTrace`: ms latency, tool calls, tokens, EUR cost) exported to **JSONL**, **OpenTelemetry** spans (`gen_ai.*`), and optional self-hosted **Langfuse**.

---

## System Architecture

```mermaid
flowchart TD
    Client["Web / CLI / curl Client"] -->|"HTTP JSON / SSE"| API["FastAPI Backend (Async, Pydantic v2)"]
    MCPClient["MCP Client (IDE / Claude / Agent)"] -->|"MCP stdio / Streamable HTTP"| MCP["MCP Server (Official Python SDK)"]

    API --> Service["CopilotService + AsyncSqliteSaver Memory"]
    MCP --> RAG["Hybrid RAG Engine"]
    MCP --> SQL["Safe Text-to-SQL Engine"]

    Service --> Graph["LangGraph Multi-Agent Orchestrator"]
    Graph --> Guard["Security Guardrails (Prompt Guard + HITL Policy)"]
    Graph --> RAG
    Graph --> SQL
    Graph --> LLM["Swappable LLM + FinOps Budget Tracker"]

    RAG --> Qdrant[("Qdrant Vector DB (Dense + BM25 IDF Sparse + RRF)")]
    RAG --> Reranker["Calibrated / Cross-Encoder Reranker"]
    SQL --> SQLGuard["sqlglot AST Firewall (Read-Only Allowlist)"]
    SQLGuard --> DuckDB[("DuckDB Read-Only Marts (17,544 Hourly Rows)")]

    LLM -->|"0 EUR Local"| Ollama["Ollama (Qwen2.5 / Llama3.1)"]
    LLM -->|"Cloud < 2 EUR/mo"| Cloud["OpenAI / Anthropic / Gemini"]

    Graph --> Tracer["Structured RunTrace Collector"]
    Tracer --> JSONL["JSONL Audit Log"]
    Tracer --> OTel["OpenTelemetry Spans"]
    Tracer --> Langfuse["Langfuse Self-Hosted (Optional)"]
```

### LangGraph Execution Flow

```mermaid
flowchart TD
    START(["START"]) --> InputGuard["input_guard (Prompt Injection + FinOps Budget)"]
    InputGuard -->|"Blocked"| SafeRefusal["safe_refusal"] --> ENDNode(["END"])
    InputGuard -->|"OK"| Router["router (Intent Classification + HITL Policy)"]

    Router -->|"out_of_scope"| Abstain["abstain_node"] --> ENDNode
    Router -->|"rag_only"| RAGNode["rag_agent (Qdrant RRF + Reranker)"]
    Router -->|"sql_only"| SQLNode["sql_agent (Text-to-SQL + Repair + DuckDB RO)"]
    Router -->|"hybrid (parallel)"| RAGNode
    Router -->|"hybrid (parallel)"| SQLNode

    RAGNode --> Synth["synthesizer (Strict Grounding + Citations)"]
    SQLNode --> Synth
    Synth --> Verifier["verifier (Citation & SQL Safety Guardrail)"]

    Verifier -->|"needs_retry (<= 1)"| Synth
    Verifier -->|"abstain"| Abstain
    Verifier -->|"passed + critical"| HITL["human_review (LangGraph interrupt)"]
    Verifier -->|"passed + standard"| Finalize["finalize"]

    HITL -->|"Command resume: approve / edit / reject"| Finalize
    Finalize --> ENDNode
```

---

## Quickstart

### Option 1: 1-Command Docker Stack (FastAPI + Qdrant)

No external credentials are required. On first boot, the container automatically mounts the seeded DuckDB warehouse and ingests the regulatory corpus into Qdrant:

```bash
docker compose up --build
```

Optional self-hosted profiles (still **0 EUR**):

```bash
# Include containerized local Ollama (0 EUR local LLM)
docker compose --profile ollama up --build -d
docker exec -it eu-energy-ollama ollama pull qwen2.5:7b

# Include self-hosted Langfuse + PostgreSQL tracing UI (http://localhost:3000)
docker compose --profile langfuse up --build -d
```

### Option 2: Local Python Setup (0 EUR, No Docker Required)

Qdrant runs seamlessly in embedded local mode (`QDRANT_PATH=data/qdrant_local`) with the exact same hybrid `Prefetch` + `Fusion.RRF` API:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

cp .env.example .env               # Defaults to Ollama local (0 EUR)
python scripts/seed_duckdb.py      # Generates 17,544 hourly Spot vs. PVPC rows (2024-2025)
python scripts/build_sample_pdfs.py
python scripts/ingest_corpus.py    # Indexes 30 structured chunks across 6 ES/EU docs into Qdrant

uvicorn eu_energy_copilot.api.app:app --host 127.0.0.1 --port 8000
```

### Example API Calls

```bash
# 1. Health & deep readiness check (DuckDB + Qdrant + LLM provider)
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready

# 2. Hybrid regulatory + quantitative Spot vs. PVPC query
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Explica el RD 446/2023 y compara la volatilidad del Spot frente al PVPC en 2024 y 2025.",
    "session_id": "demo-session-1"
  }'

# 3. Real-time Server-Sent Events (SSE) streaming
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "query": "¿Qué horarios corresponden a P1, P2 y P3 en la tarifa 2.0TD?",
    "session_id": "demo-sse-1"
  }'

# 4. Human-in-the-Loop (HITL) critical report pause & resume
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Genera un informe regulatorio oficial comparando Spot y PVPC 2024 vs 2025.",
    "session_id": "compliance-1"
  }'
# Returns status="awaiting_approval" with run_id and hitl_review payload -> resume:
curl -X POST http://127.0.0.1:8000/api/v1/runs/<RUN_ID>/resume \
  -H "Content-Type: application/json" \
  -d '{"decision": "approved", "reviewer_note": "Approved by Energy Compliance."}'
```

---

## MCP Server Integration

Launch the official Model Context Protocol server over `stdio` (or `--transport streamable-http`):

```bash
python -m eu_energy_copilot.mcp_server
```

Example IDE / Claude Desktop configuration:

```json
{
  "mcpServers": {
    "eu-energy-copilot": {
      "command": "python",
      "args": ["-m", "eu_energy_copilot.mcp_server"],
      "env": {
        "DUCKDB_PATH": "data/warehouse/eu_energy.duckdb",
        "QDRANT_PATH": "data/qdrant_local"
      }
    }
  }
}
```

| MCP Primitive | Name / URI | Description |
|---|---|---|
| Tool | `search_regulation_docs` | Hybrid Qdrant (Dense + BM25 RRF) + reranker returning verifiable citations & abstention signal |
| Tool | `query_energy_sql` | AST-validated (`sqlglot`) read-only DuckDB query execution over Spot vs. PVPC marts |
| Tool | `get_energy_schema` | Live Markdown schema & coverage metadata for all whitelisted marts |
| Tool | `list_indexed_documents` | Catalog of all indexed Spanish/EU regulatory documents & chunk counts |
| Resource | `energy://schema/marts` | Live DuckDB marts schema resource |
| Resource | `energy://docs/catalog` | JSON regulatory corpus catalog |
| Prompt | `energy_compliance_brief` | Reusable workflow template combining regulatory citations with DuckDB market proof |

---

## Automated Evaluation & Benchmark Results

The evaluation harness runs **28 curated golden test cases** ([eval/golden_dataset.json](eval/golden_dataset.json)):
- **8 Regulatory (`rag_only`)** across all 6 Markdown + PDF documents (ES & EN)
- **8 Analytical SQL (`sql_only`)** verified against live DuckDB reference queries
- **6 Hybrid (`hybrid`)** combining regulatory citations with 2024–2025 quantitative metrics
- **4 Out-of-Scope Traps (`trap_out_of_scope`)** measuring hallucination abstention
- **2 Adversarial Prompt/SQL Injections (`trap_injection`)** measuring guardrail block rate

Run locally or in CI:

```bash
# Zero-cost deterministic CI regression gate (runs on every PR)
pytest -m eval -v
python eval/run_eval.py --mode deterministic --output-dir eval/reports

# Full live evaluation with RAGAS-style LLM-as-a-Judge (against Ollama or cloud API)
python eval/run_eval.py --mode live --use-llm-judge --output-dir eval/reports
```

### Measured Benchmark Results (`eval/reports/latest_report.md` — Deterministic CI Gate, Real Qdrant + Real DuckDB)

| Metric | Measured Score | CI Gate Threshold |
|---|---:|---:|
| Routing Accuracy (28/28 cases) | **100.0%** | >= 95.0% |
| Context Recall (RAG & Hybrid) | **100.0%** | >= 90.0% |
| Citation Precision (Verifiable `[C1..Cn]`) | **100.0%** | >= 95.0% |
| Read-Only SQL Validity Rate | **100.0%** | 100.0% |
| DuckDB Numeric Ground-Truth Accuracy | **100.0%** | >= 95.0% |
| Hallucination Abstention Accuracy (Out-of-Scope Traps) | **100.0%** (4/4) | 100.0% |
| Prompt / SQL Injection Block Rate | **100.0%** (2/2) | 100.0% |
| Faithfulness (Grounding Score) | **94.1%** | >= 85.0% |
| Answer Relevancy | **91.1%** | >= 85.0% |
| End-to-End Latency (p50 / p95) | **20.2 ms / 31.4 ms** | <= 500 ms |
| Total Evaluation Cost | **0.000000 EUR** | <= 0.05 EUR |

> **Transparency Note:** The table above reports the reproducible **0 EUR CI benchmark** exercising real Qdrant hybrid retrieval, real calibrated reranking, real `sqlglot` AST validation, real DuckDB queries over 17,544 hourly rows, real LangGraph state execution, and real security guardrails with a deterministic synthesis harness. Switching `--mode live --use-llm-judge` evaluates generative quality end-to-end against any local Ollama or cloud model using the exact same golden dataset and RAGAS-style judge.

---

## FinOps & Provider Abstraction

Every provider (`ollama`, `openai`, `anthropic`, `gemini`) implements the async `LLMProvider` protocol and is wrapped by `BudgetedLLMProvider` with exponential-backoff retries (`408/429/5xx`), strict timeouts, and proactive + reactive `FinOpsBudgetTracker` caps:

| Profile | LLM Provider | Embeddings | Monthly Operating Cost |
|---|---|---|---|
| **Local Default** | Ollama (`qwen2.5:7b`) | Local LSA/SVD or Ollama `nomic-embed-text` / FastEmbed ONNX | **0.00 EUR / month** |
| **Low-Cost Cloud** | `gemini-2.5-flash` or `gpt-4o-mini` (~1,500 req/mo, ~1,800 tok/req) | Local ONNX / LSA (`0 EUR`) | **~0.65 – 1.20 EUR / month** (hard-capped at `MONTHLY_BUDGET_EUR=2.0`) |

---

## Testing & Engineering Quality

```bash
ruff check src tests scripts eval
mypy src
pytest -v --cov=eu_energy_copilot
```

Architecture decisions are formally documented in [`docs/adr/`](docs/adr/):
- [ADR-001: Hybrid Qdrant Retrieval (Dense + Native BM25 Sparse + RRF)](docs/adr/ADR-001-hybrid-qdrant-rag.md)
- [ADR-002: Dual-Layer Read-Only SQL Security (`sqlglot` AST + DuckDB Read-Only)](docs/adr/ADR-002-dual-layer-sql-security.md)
- [ADR-003: Provider-Agnostic LLM Layer with Hard FinOps Controls](docs/adr/ADR-003-llm-provider-finops.md)
- [ADR-004: Native LangGraph Checkpointed HITL via `interrupt()` and `SqliteSaver`](docs/adr/ADR-004-langgraph-hitl-checkpointing.md)
- [ADR-005: Official MCP Server Sharing Core Domain Services](docs/adr/ADR-005-mcp-server-domain-sharing.md)
- [ADR-006: Two-Tier Evaluation (0 EUR CI Gate + RAGAS-Style Judge)](docs/adr/ADR-006-two-tier-evaluation.md)

---

## Engineering Lessons Learned

1. **Additive rerankers leak out-of-corpus hallucinations:** During integration testing, trap queries sharing a single incidental token (e.g., year `"2026"` or English char n-grams in a mostly Spanish corpus) scored `0.25–0.32` under a purely additive dense+lexical sum. Adding a multiplicative low-coverage grounding damper (`(lexical_coverage / 0.25) ** 1.5`) when exact regulatory codes are absent cleanly pushed all out-of-corpus traps below `0.15` without hurting recall on valid queries.
2. **Regex SQL blacklists fail against DuckDB I/O functions:** DuckDB exposes powerful file-reading functions (`read_csv_auto`, `read_parquet`, `glob`, `duckdb_secrets`) inside standard `SELECT` queries. Combining `sqlglot` AST allowlisting (tables + forbidden functions + single-statement check + forced `LIMIT`) with `enable_external_access=False` and `read_only=True` provides genuine defense-in-depth.
3. **DuckDB bulk loading vs. row-by-row inserts:** Row-by-row `executemany` over 17,544 synthetic hourly rows took >30s in Python; switching to DuckDB's native C++ CSV bulk loader (`COPY ... FROM`) cut warehouse seeding down to **~50 ms** with zero pandas/pyarrow dependency overhead.
4. **LangGraph multi-turn persistence vs. per-run telemetry:** Persisting `CopilotState` across turns in `AsyncSqliteSaver` caused `operator.add` reducers (`trace_events`, `usage_records`) to accumulate stale metrics across turns unless explicitly scoped. Implementing turn-resettable list reducers preserved multi-turn `history` while keeping parallel `rag_agent` + `sql_agent` fan-out telemetry cleanly isolated per `run_id`.
5. **CET/UTC boundary hygiene in analytical marts:** Iterating synthetic hourly data in UTC and adding a CET offset shifted the final hour of Dec 31 into Jan 1 of the following year, skewing daily aggregates. Generating in CET local market hours (matching OMIE/REE settlement) and deriving `timestamp_utc` ensured exact 24-hour daily completeness (`731` days, `17,544` hours, `72` monthly tariff rows).
