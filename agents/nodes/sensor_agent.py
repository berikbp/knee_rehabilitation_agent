"""Deterministic sensor/ML analysis stage.

Tool calls are executed by code in a fixed order - not by an LLM choosing
the next step - so the pipeline cannot derail. Every call is still logged
into the state tool-call trace, and the results are written to the session
cache exactly as before.
"""

from agents.tools import _cache
from agents.tools.ml_tools import (
    get_prediction_explanation,
    run_knee_pad_model,
)
from agents.tools.sensor_tools import (
    calculate_bilateral_asymmetry,
    calculate_emg_metrics,
    calculate_imu_metrics,
    extract_session_features,
    get_signal_quality,
    load_trial_data,
    validate_sensor_data,
)

PIPELINE = [
    ("load_trial_data", load_trial_data, {"session_id": "{session_id}"}),
    ("validate_sensor_data", validate_sensor_data, {"session_id": "{session_id}"}),
    ("get_signal_quality", get_signal_quality, {"session_id": "{session_id}"}),
    ("extract_session_features", extract_session_features, {"session_id": "{session_id}"}),
    ("run_knee_pad_model", run_knee_pad_model, {"session_id": "{session_id}"}),
    ("calculate_emg_metrics", calculate_emg_metrics, {"session_id": "{session_id}"}),
    ("calculate_imu_metrics", calculate_imu_metrics, {"session_id": "{session_id}"}),
    (
        "calculate_bilateral_asymmetry",
        calculate_bilateral_asymmetry,
        {"session_id": "{session_id}"},
    ),
    (
        "get_prediction_explanation",
        get_prediction_explanation,
        {"session_id": "{session_id}"},
    ),
]


def _execute_pipeline(session_id: str) -> list:
    trace = []
    for name, tool, template in PIPELINE:
        args = {
            key: value.replace("{session_id}", session_id)
            for key, value in template.items()
        }
        try:
            tool.invoke(args)
        except Exception as exc:
            _cache.put(session_id, f"pipeline_error_{name}", str(exc))
        trace.append({"agent": "sensor_analyst", "tool": name, "args": args})
    return trace


def sensor_analyst_node(state: dict) -> dict:
    session_id = state["session_id"]

    tool_calls = _execute_pipeline(session_id)
    validation = _cache.get(session_id, "validation") or {}
    prediction = _cache.get(session_id, "prediction")
    features = _cache.get(session_id, "features")

    errors = []
    if validation.get("valid"):
        if features is None:
            errors.append("Feature extraction failed; no 512-dim feature vector.")
        if prediction is None:
            errors.append("Model inference failed; no prediction produced.")

    return {
        "sensor_status": validation,
        "signal_quality": _cache.get(session_id, "signal_quality"),
        "emg_metrics": _cache.get(session_id, "emg_metrics"),
        "imu_metrics": _cache.get(session_id, "imu_metrics"),
        "asymmetry_metrics": _cache.get(session_id, "asymmetry_metrics"),
        "model_prediction": prediction,
        "tool_calls": tool_calls,
        "errors": errors,
    }


def route_after_sensor_analyst(state: dict) -> str:
    status = state.get("sensor_status") or {}
    has_prediction = bool(state.get("model_prediction"))
    if status.get("valid") and has_prediction:
        return "continue"
    return "invalid_data"
