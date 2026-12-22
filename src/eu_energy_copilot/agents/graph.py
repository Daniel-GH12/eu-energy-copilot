"""LangGraph StateGraph assembly with parallel hybrid fan-out and checkpointed HITL."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from eu_energy_copilot.agents.nodes import CopilotNodes
from eu_energy_copilot.agents.state import CopilotState


def _guard_branch(state: CopilotState) -> str:
    if state.get("security_status") != "ok":
        return "safe_refusal"
    return "router"


def _router_branch(state: CopilotState) -> str | list[str]:
    route = state.get("route")
    if route == "rag_only":
        return "rag_agent"
    if route == "sql_only":
        return "sql_agent"
    if route == "hybrid":
        return ["rag_agent", "sql_agent"]
    return "abstain_node"


def _verifier_branch(state: CopilotState) -> str:
    status = state.get("verification_status")
    if status == "needs_retry":
        return "synthesizer"
    if status == "abstain":
        return "abstain_node"
    if state.get("requires_human_approval"):
        return "human_review"
    return "finalize"


def build_copilot_graph(
    nodes: CopilotNodes,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> Any:
    """Compile the multi-agent LangGraph StateGraph with session persistence & HITL interrupts."""
    builder = StateGraph(CopilotState)

    builder.add_node("input_guard", nodes.input_guard)
    builder.add_node("safe_refusal", nodes.safe_refusal)
    builder.add_node("router", nodes.router)
    builder.add_node("rag_agent", nodes.rag_agent)
    builder.add_node("sql_agent", nodes.sql_agent)
    builder.add_node("synthesizer", nodes.synthesizer)
    builder.add_node("verifier", nodes.verifier)
    builder.add_node("abstain_node", nodes.abstain_node)
    builder.add_node("human_review", nodes.human_review)
    builder.add_node("finalize", nodes.finalize)

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges(
        "input_guard",
        _guard_branch,
        {"safe_refusal": "safe_refusal", "router": "router"},
    )
    builder.add_edge("safe_refusal", END)

    builder.add_conditional_edges(
        "router",
        _router_branch,
        ["rag_agent", "sql_agent", "abstain_node"],
    )
    builder.add_edge("rag_agent", "synthesizer")
    builder.add_edge("sql_agent", "synthesizer")
    builder.add_edge("synthesizer", "verifier")

    builder.add_conditional_edges(
        "verifier",
        _verifier_branch,
        {
            "synthesizer": "synthesizer",
            "abstain_node": "abstain_node",
            "human_review": "human_review",
            "finalize": "finalize",
        },
    )
    builder.add_edge("abstain_node", END)
    builder.add_edge("human_review", "finalize")
    builder.add_edge("finalize", END)

    saver = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=saver)
