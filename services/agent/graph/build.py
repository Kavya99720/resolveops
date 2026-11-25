"""Wire the nodes into a LangGraph graph.

load_context -> investigate <-> tools
investigate -> retrieve_policy -> respond -> END   (tools ran, no policy search yet)
investigate -> respond -> END                      (tools ran, or a cap was hit)
investigate -> END                                 (follow-up question, or an LLM failure)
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
    graph.add_node("respond", nodes.respond)

    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "investigate")
    graph.add_conditional_edges(
        "investigate",
        nodes.after_investigate,
        {"tools": "tools", "retrieve_policy": "retrieve_policy", "respond": "respond", END: END},
    )
    graph.add_conditional_edges(
        "tools", nodes.after_tools, {"investigate": "investigate", "respond": "respond"}
    )
    graph.add_edge("retrieve_policy", "respond")
    graph.add_edge("respond", END)
    return graph.compile()
