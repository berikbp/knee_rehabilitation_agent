"""Deterministic sensor/ML analysis stage.

Tool calls are executed by code in a fixed order - not by an LLM choosing
the next step - so the pipeline cannot derail. Every call is still logged
into the state tool-call trace, and the results are written to the session
cache exactly as before.
"""

from agents.config import MIN_SIGNAL_QUALITY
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


def _execute_pipeline(session_id: str) -> tuple[list, list]:
    trace = []
    errors = []
    for name, tool, template in PIPELINE:
        args = {
            key: value.replace("{session_id}", session_id)
            for key, value in template.items()
        }
        trace.append(
            {"agent": "sensor_analyst", "tool": name, "args": args}
        )
        try:
            result = tool.invoke(args)
        except Exception as exc:
            message = f"{name} failed: {exc}"
            _cache.put(session_id, f"pipeline_error_{name}", message)
            errors.append(message)
            if name in {
                "load_trial_data",
                "validate_sensor_data",
                "get_signal_quality",
            }:
                break
            continue

        if isinstance(result, dict) and result.get("error"):
            message = f"{name} failed: {result['error']}"
            _cache.put(session_id, f"pipeline_error_{name}", message)
            errors.append(message)

        if name == "validate_sensor_data" and not result.get("valid", False):
            break
        if name == "get_signal_quality":
            quality = float(result.get("overall", 0.0))
            if quality < MIN_SIGNAL_QUALITY:
                break

    return trace, errors


def sensor_analyst_node(state: dict) -> dict:
    session_id = state["session_id"]

    tool_calls, errors = _execute_pipeline(session_id)
    validation = _cache.get(session_id, "validation") or {}
    quality = _cache.get(session_id, "signal_quality") or {}
    prediction = _cache.get(session_id, "prediction")
    features = _cache.get(session_id, "features")

    if (
        validation.get("valid")
        and quality.get("overall", 0.0) >= MIN_SIGNAL_QUALITY
    ):
        if features is None:
            errors.append("Feature extraction failed; no 512-dim feature vector.")
        if prediction is None:
            errors.append("Model inference failed; no prediction produced.")

    return {
        "sensor_status": validation,
        "signal_quality": quality or None,
        "emg_metrics": _cache.get(session_id, "emg_metrics"),
        "imu_metrics": _cache.get(session_id, "imu_metrics"),
        "asymmetry_metrics": _cache.get(session_id, "asymmetry_metrics"),
        "model_prediction": prediction,
        "tool_calls": tool_calls,
        "errors": errors,
    }


def route_after_sensor_analyst(state: dict) -> str:
    status = state.get("sensor_status") or {}
    quality = (state.get("signal_quality") or {}).get("overall", 0.0)
    has_prediction = bool(state.get("model_prediction"))
    if (
        status.get("valid")
        and quality >= MIN_SIGNAL_QUALITY
        and has_prediction
    ):
        return "continue"
    return "invalid_data"
