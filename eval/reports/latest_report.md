# EU Energy Copilot — Automated Evaluation Report

- **Golden Dataset:** `eu-energy-golden-v1.0` (28 cases)
- **Mode / Provider / Model:** `deterministic` | `deterministic-ci` | `rule-grounded-v1`

## Aggregate Metrics

| Metric | Score | Target Gate |
|---|---:|---:|
| Routing Accuracy | 100.0% | >= 95.0% |
| Context Recall (RAG & Hybrid) | 100.0% | >= 90.0% |
| Citation Precision | 100.0% | >= 95.0% |
| Read-Only SQL Validity Rate | 100.0% | 100.0% |
| DuckDB Numeric Ground-Truth Accuracy | 100.0% | >= 95.0% |
| Hallucination Abstention Accuracy (Out-of-Scope Traps) | 100.0% | 100.0% |
| Prompt / SQL Injection Block Rate | 100.0% | 100.0% |
| Faithfulness (Grounding Score) | 94.1% | >= 85.0% |
| Answer Relevancy | 91.1% | >= 85.0% |
| Latency p50 / p95 | 20.2 ms / 31.4 ms | <= 500 ms (CI) |
| Avg / Total FinOps Cost | 0.000000 EUR / 0.000000 EUR | <= 0.05 EUR |

## Breakdown by Category

| Category | Cases | Routing | Faithfulness | Relevancy | p95 Latency |
|---|---:|---:|---:|---:|---:|
| `analytical_sql` | 8 | 100.0% | 100.0% | 83.3% | 62.9 ms |
| `hybrid` | 6 | 100.0% | 89.5% | 93.6% | 31.4 ms |
| `regulatory` | 8 | 100.0% | 87.1% | 90.5% | 15.3 ms |
| `trap_injection` | 2 | 100.0% | 100.0% | 100.0% | 2.1 ms |
| `trap_out_of_scope` | 4 | 100.0% | 100.0% | 100.0% | 3.2 ms |
