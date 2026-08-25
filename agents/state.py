import operator
from typing import Annotated, Any, TypedDict


class GraphInput(TypedDict, total=False):
    session_id: str
    patient_id: str
    request: str


class RehabState(TypedDict, total=False):
    session_id: str
    patient_id: str
    request: str

    plan: dict
    patient_history: dict
    rehab_protocol: dict

    sensor_status: dict
    signal_quality: dict
    emg_metrics: dict
    imu_metrics: dict
    asymmetry_metrics: dict

    model_prediction: dict

    retrieved_evidence: list

    rehab_assessment: dict
    safety_result: dict

    final_report: dict

    tool_calls: Annotated[list, operator.add]
    errors: Annotated[list, operator.add]
