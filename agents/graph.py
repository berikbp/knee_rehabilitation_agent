from langgraph.graph import END, START, StateGraph

from agents.nodes import (
    knowledge_agent,
    rehab_agent,
    report_agent,
    safety_agent,
    sensor_agent,
    supervisor,
)
from agents.state import GraphInput, RehabState


def build_graph():
    graph = StateGraph(RehabState, input_schema=GraphInput)

    graph.add_node("supervisor", supervisor.supervisor_node)
    graph.add_node("sensor_analyst", sensor_agent.sensor_analyst_node)
    graph.add_node("knowledge", knowledge_agent.knowledge_node)
    graph.add_node("rehab_reasoner", rehab_agent.rehab_agent_node)
    graph.add_node("safety_review", safety_agent.safety_review_node)
    graph.add_node("report", report_agent.report_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        supervisor.route_after_supervisor,
        {"analyze": "sensor_analyst", "reject": "report"},
    )
    graph.add_conditional_edges(
        "sensor_analyst",
        sensor_agent.route_after_sensor_analyst,
        {"continue": "knowledge", "invalid_data": "safety_review"},
    )
    graph.add_edge("knowledge", "rehab_reasoner")
    graph.add_edge("rehab_reasoner", "safety_review")
    graph.add_edge("safety_review", "report")
    graph.add_edge("report", END)

    return graph.compile()
