"""Wire the nodes into a LangGraph graph.

load_context -> investigate <-> tools
investigate -> retrieve_policy -> gate -> respond -> promise_check -> END   (tools ran, policy search)
investigate -> gate -> respond -> promise_check -> END                      (tools ran, or a cap was hit)
tools -> gate -> respond -> promise_check -> END                            (tool-step cap)
investigate -> promise_check -> END                                         (follow-up question, or an LLM failure)

gate and promise_check are plain code (no LLM call). gate runs ActionService only when the
model proposed an action; otherwise it does nothing.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from .nodes import AgentNodes
from .state import AgentState


def build_graph(nodes: AgentNodes) -> Any:
    """Compile the graph for one turn's AgentNodes."""
    graph = StateGraph(AgentState)
    graph.add_node("load_context", nodes.load_context)
    graph.add_node("investigate", nodes.investigate)
    graph.add_node("tools", nodes.tools)
    graph.add_node("retrieve_policy", nodes.retrieve_policy)
    graph.add_node("gate", nodes.gate)
    graph.add_node("respond", nodes.respond)
    graph.add_node("promise_check", nodes.promise_check)

    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "investigate")
    graph.add_conditional_edges(
        "investigate",
        nodes.after_investigate,
        {
            "tools": "tools",
            "retrieve_policy": "retrieve_policy",
            "gate": "gate",
            "promise_check": "promise_check",
        },
    )
    graph.add_conditional_edges(
        "tools", nodes.after_tools, {"investigate": "investigate", "gate": "gate"}
    )
    graph.add_edge("retrieve_policy", "gate")
    graph.add_edge("gate", "respond")
    graph.add_edge("respond", "promise_check")
    graph.add_edge("promise_check", END)
    return graph.compile()
