"""LangGraph StateGraph construction and MemorySaver checkpointer wiring."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from scout_agent.nodes import (
    analyse_batches_node,
    broaden_search_node,
    clarify_node,
    fetch_postings_node,
    intake_node,
    plan_search_node,
    route_after_fetch,
    route_after_intake,
    write_brief_node,
)
from scout_agent.state import ScoutState


def build_graph(checkpointer: MemorySaver | None = None):
    """Build and compile the Talent Market Scout StateGraph.

    Graph flow:
        START -> intake
        intake -> (clarify | plan_search)   [conditional: route_after_intake]
        clarify -> plan_search
        plan_search -> fetch_postings
        fetch_postings -> (broaden_search | analyse_batches)  [conditional: route_after_fetch]
        broaden_search -> fetch_postings
        analyse_batches -> write_brief -> END
    """
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyse_batches", analyse_batches_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden_search": "broaden_search", "analyse_batches": "analyse_batches"},
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse_batches", "write_brief")
    builder.add_edge("write_brief", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=memory)
