import json

from agents.nodes._common import extract_tool_calls
from agents.schemas import RehabAssessment
from agents.tools.patient_tools import (
    PATIENT_TOOLS,
    get_patient_history,
    get_rehabilitation_protocol,
)

REHAB_AGENT_PROMPT = """You are the rehabilitation reasoning specialist of a
knee assessment team for post-arthroplasty (TKA) patients.

Input you receive:
- The model prediction (label + confidence) from the ML analyst.
- Objective metrics from sensor tools (EMG activation, bilateral asymmetry,
  movement intensity).
- The exact patient history, exercise protocol and retrieved evidence.

Your job:
1. Call get_rehabilitation_protocol for the exercise being assessed.
2. Call get_patient_history for the patient's baseline and constraints.
3. Compare objective findings against protocol targets and patient baseline.

Rules:
- You assess exercise execution quality, NOT medical diagnosis. Never claim
  to diagnose, treat, or prescribe; use terms like "movement deviation",
  "execution quality", "protocol alignment".
- Every factual claim must trace back to a tool output or the model
  prediction provided in the input. Do not invent metrics.
- Correction cues must come from the retrieved protocol or knowledge base.
- If deviation is persistent vs baseline, recommend clinician review.
"""


def build_rehab_agent():
    from langgraph.prebuilt import create_react_agent

    from agents.llm import get_llm

    return create_react_agent(
        model=get_llm(),
        tools=PATIENT_TOOLS,
        prompt=REHAB_AGENT_PROMPT,
        response_format=RehabAssessment,
    )


_agent = None


def rehab_agent_node(state: dict) -> dict:
    global _agent
    if _agent is None:
        _agent = build_rehab_agent()

    from agents.config import EXERCISE_NAMES
    from agents.nodes.evidence import build_evidence_payload

    prediction = state.get("model_prediction") or {}
    exercise = EXERCISE_NAMES.get(prediction.get("predicted_class"))
    if exercise is None:
        raise ValueError(
            "Cannot select a rehabilitation protocol without a valid prediction."
        )

    patient_id = state["patient_id"]
    patient_history = state.get("patient_history")
    context_calls = []
    if patient_history is None:
        patient_history = get_patient_history.invoke({"patient_id": patient_id})
        context_calls.append(
            {
                "agent": "rehab_reasoner",
                "tool": "get_patient_history",
                "args": {"patient_id": patient_id},
            }
        )

    rehab_protocol = get_rehabilitation_protocol.invoke({"exercise": exercise})
    context_calls.append(
        {
            "agent": "rehab_reasoner",
            "tool": "get_rehabilitation_protocol",
            "args": {"exercise": exercise},
        }
    )

    evidence_state = {
        **state,
        "patient_history": patient_history,
        "rehab_protocol": rehab_protocol,
    }
    evidence = build_evidence_payload(evidence_state)
    task = (
        "Structured evidence object (tool-derived):\n"
        + json.dumps(evidence, indent=2, default=str)
        + "\n\nCompare these findings with the prescribed protocol and the "
        "patient baseline using your tools, then produce your structured "
        "assessment."
    )

    result = _agent.invoke({"messages": [("user", task)]})
    assessment = result["structured_response"].model_dump()

    return {
        "patient_history": patient_history,
        "rehab_protocol": rehab_protocol,
        "rehab_assessment": assessment,
        "tool_calls": context_calls + extract_tool_calls(
            "rehab_reasoner", result["messages"]
        ),
        "errors": [],
    }
