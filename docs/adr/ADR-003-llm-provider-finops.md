# ADR-003: Provider-Agnostic LLM Layer with Hard FinOps Controls

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
The platform must run at **0 EUR/month locally** via Ollama and stay strictly **< 2 EUR/month** when configured with cloud APIs (OpenAI, Anthropic, Gemini), without locking business logic into a single vendor SDK.

## Decision
Implement a minimal async `LLMProvider` protocol backed by thin `httpx.AsyncClient` adapters for Ollama, OpenAI, Anthropic, and Gemini, wrapped by a uniform `BudgetedLLMProvider` decorator that applies timeouts, exponential-backoff retries on transient status codes (`408/429/5xx`), and proactive/reactive `FinOpsBudgetTracker` ceilings (per-request, per-session, and monthly EUR/token caps).

## Consequences
- **Positive:** Seamless switching via `.env`; deterministic HTTP-level testing via `httpx.MockTransport`; guaranteed hard stop before overspending.
- **Trade-offs:** Vendor-specific niche features (e.g., proprietary batch APIs) are intentionally excluded from the common protocol.
