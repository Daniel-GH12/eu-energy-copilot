# ADR-004: Native LangGraph Checkpointed HITL via interrupt() and SqliteSaver

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
Critical operations (e.g., formal regulatory compliance reports, broad analytical exports, or explicitly flagged audit runs) must pause for explicit human approval before releasing the final output.

## Decision
Use LangGraph's native `interrupt()` primitive inside the `human_review` node paired with persistent `SqliteSaver` checkpointing keyed by `thread_id`. FastAPI surfaces pending approvals cleanly (`status: "awaiting_approval"`) and resumes execution via `POST /api/v1/runs/{run_id}/resume` passing `Command(resume=...)` with `approved`, `edited`, or `rejected` decisions.

## Consequences
- **Positive:** Survives server restarts; preserves complete audit trail of human intervention; standard LangGraph state-machine semantics.
- **Trade-offs:** Requires clean JSON-serializable state objects inside the LangGraph checkpoint.
