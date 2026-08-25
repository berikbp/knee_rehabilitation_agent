import json

from langchain_core.tools import tool

from agents.config import DATA_DIR


def _read(name: str) -> dict:
    path = DATA_DIR / name
    return json.loads(path.read_text(encoding="utf-8-sig"))


@tool
def get_patient_history(patient_id: str) -> dict:
    """Retrieve patient profile: surgery details, constraints, baseline
    performance and previous session summaries."""
    patients = _read("patients.json")
    if patient_id not in patients:
        raise ValueError(
            f"Unknown patient '{patient_id}'. Available: {sorted(patients)}"
        )
    return patients[patient_id]


@tool
def get_rehabilitation_protocol(exercise: str) -> dict:
    """Retrieve the prescribed rehabilitation protocol for an exercise
    (squat, leg_extension or walking): target ROM, cues, common deviations,
    correction drills and red flags."""
    protocols = _read("protocols.json")
    if exercise not in protocols:
        raise ValueError(
            f"Unknown exercise '{exercise}'. Available: {sorted(protocols)}"
        )
    return protocols[exercise]


PATIENT_TOOLS = [get_patient_history, get_rehabilitation_protocol]
