from agents.nodes._common import extract_tool_calls
from agents.schemas import KnowledgeSummary
from agents.tools.knowledge_tools import search_rehab_evidence

KNOWLEDGE_AGENT_PROMPT = """You are the knowledge specialist of a knee
rehabilitation assessment team for post-arthroplasty patients.

Your job is to retrieve relevant background evidence for the case described
by the user. Use the search_rehab_evidence tool with 1-3 focused queries,
for example about the detected deviation, expected recovery milestones, or
the exercise in question.

Rules:
- Only cite passages returned by the tool; keep their source attached.
- If nothing relevant is found, say so honestly.
- Do not give medical advice yourself.
"""


def build_knowledge_agent():
    from langgraph.prebuilt import create_react_agent

    from agents.llm import get_llm

    return create_react_agent(
        model=get_llm(),
        tools=[search_rehab_evidence],
        prompt=KNOWLEDGE_AGENT_PROMPT,
        response_format=KnowledgeSummary,
    )


_agent = None


def knowledge_node(state: dict) -> dict:
    global _agent
    if _agent is None:
        _agent = build_knowledge_agent()

    from agents.config import EXERCISE_NAMES

    prediction = state.get("model_prediction") or {}
    predicted_class = prediction.get("predicted_class")
    exercise = EXERCISE_NAMES.get(predicted_class, "unknown")
    task = (
        f"Case context:\n"
        f"- Exercise: {exercise}\n"
        f"- Model prediction: {prediction.get('predicted_label', 'unknown')} "
        f"(confidence {prediction.get('confidence', 'n/a')})\n"
        f"- Patient: {state.get('patient_id', 'n/a')}\n\n"
        "Retrieve relevant rehabilitation evidence for this case."
    )

    result = _agent.invoke({"messages": [("user", task)]})
    structured = result["structured_response"].model_dump()

    return {
        "retrieved_evidence": structured["findings"],
        "tool_calls": extract_tool_calls("knowledge_agent", result["messages"]),
        "errors": [],
    }
