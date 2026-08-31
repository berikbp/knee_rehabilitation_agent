from agents.nodes._common import extract_tool_calls
from agents.schemas import SupervisorPlan
from agents.tools.patient_tools import get_patient_history

SUPERVISOR_PROMPT = """You are the supervisor of a knee rehabilitation
assessment team for patients recovering from total knee arthroplasty.

Your job:
1. Load the patient history with the get_patient_history tool.
2. Decide whether the request is a valid sensor-session assessment.
3. Produce a short routing plan.

You do NOT analyze sensor data yourself and you must not draw clinical
conclusions. Route 'full_assessment' for any request that names a patient
and a recorded exercise session; route 'reject' only if the request is
unrelated to rehabilitation assessment.

Respond with the structured plan only.
"""


def build_supervisor():
    from langgraph.prebuilt import create_react_agent

    from agents.llm import get_llm

    return create_react_agent(
        model=get_llm(),
        tools=[get_patient_history],
        prompt=SUPERVISOR_PROMPT,
        response_format=SupervisorPlan,
    )


_supervisor = None


def _prevalidate(
    session_id: str, patient_id: str
) -> tuple[str | None, dict | None]:
    from agents.tools.patient_tools import get_patient_history as lookup
    from agents.tools.sensor_tools import resolve_session

    try:
        session = resolve_session(session_id)
    except Exception:
        return f"Unknown session '{session_id}'.", None
    try:
        patient_history = lookup.invoke({"patient_id": patient_id})
    except Exception:
        return f"Unknown patient '{patient_id}'.", None

    expected_patient_id = session.get("patient_id")
    if expected_patient_id != patient_id:
        return (
            f"Session '{session_id}' belongs to patient "
            f"'{expected_patient_id}', not '{patient_id}'.",
            None,
        )

    return None, patient_history


def supervisor_node(state: dict) -> dict:
    session_id = state["session_id"]
    patient_id = state["patient_id"]

    rejection, patient_history = _prevalidate(session_id, patient_id)
    if rejection is not None:
        return {
            "plan": {
                "route": "reject",
                "rationale": rejection,
                "planned_steps": [],
            },
            "tool_calls": [],
            "errors": [f"Supervisor rejected request: {rejection}"],
        }

    global _supervisor
    if _supervisor is None:
        _supervisor = build_supervisor()

    task = (
        f"Patient ID: {patient_id}\n"
        f"Session ID: {session_id}\n"
        f"Request: {state['request']}\n"
        "Load the patient history and produce the routing plan."
    )

    result = _supervisor.invoke({"messages": [("user", task)]})
    plan = result["structured_response"].model_dump()

    updates = {
        "plan": plan,
        "patient_history": patient_history,
        "tool_calls": extract_tool_calls("supervisor", result["messages"]),
        "errors": [],
    }

    if plan["route"] != "full_assessment":
        updates["errors"] = [
            f"Supervisor rejected request: {plan['rationale']}"
        ]
    return updates


def route_after_supervisor(state: dict) -> str:
    plan = state.get("plan", {})
    if state.get("errors") or plan.get("route") == "reject":
        return "reject"
    return "analyze"
