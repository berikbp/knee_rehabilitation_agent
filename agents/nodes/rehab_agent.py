from agents.nodes._common import extract_tool_calls
from agents.schemas import RehabAssessment
from agents.tools.patient_tools import PATIENT_TOOLS

import json

REHAB_AGENT_PROMPT = """You are the rehabilitation reasoning specialist of a
knee assessment team for post-arthroplasty (TKA) patients.

Input you receive:
- The model prediction (label + confidence) from the ML analyst.
- Objective metrics from sensor tools (EMG activation, bilateral asymmetry,
  movement intensity).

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

    from agents.nodes.evidence import build_evidence_payload

    evidence = build_evidence_payload(state)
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
        "rehab_assessment": assessment,
        "tool_calls": extract_tool_calls("rehab_reasoner", result["messages"]),
        "errors": [],
    }
