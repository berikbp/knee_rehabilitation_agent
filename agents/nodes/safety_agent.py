import math

from agents.config import MIN_MODEL_CONFIDENCE, MIN_SIGNAL_QUALITY


def _finite_float(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def safety_review_node(state: dict) -> dict:
    """Deterministic safety gate. LLM agents cannot override these rules."""
    checks = []
    quality = _finite_float(
        (state.get("signal_quality") or {}).get("overall", 0.0)
    )
    prediction = state.get("model_prediction") or {}
    confidence = _finite_float(prediction.get("confidence", 0.0))
    assessment = state.get("rehab_assessment") or {}

    checks.append(
        {
            "check": "sensor_data_valid",
            "passed": bool((state.get("sensor_status") or {}).get("valid")),
            "detail": "raw EMG/IMU validation",
        }
    )
    checks.append(
        {
            "check": "signal_quality",
            "passed": quality >= MIN_SIGNAL_QUALITY,
            "value": quality,
            "threshold": MIN_SIGNAL_QUALITY,
        }
    )
    checks.append(
        {
            "check": "model_confidence",
            "passed": confidence >= MIN_MODEL_CONFIDENCE,
            "value": confidence,
            "threshold": MIN_MODEL_CONFIDENCE,
        }
    )

    protocol_conflict = bool(assessment.get("clinician_review_recommended"))
    if protocol_conflict:
        reason = assessment.get("clinician_review_reason", "rehab reasoning")
        checks.append(
            {
                "check": "protocol_conflict",
                "passed": False,
                "detail": f"clinician review recommended: {reason}",
            }
        )

    failed = [c["check"] for c in checks if not c.get("passed", False)]

    if not (state.get("sensor_status") or {}).get("valid", False) or quality < MIN_SIGNAL_QUALITY:
        status = "INSUFFICIENT_DATA"
    elif confidence < MIN_MODEL_CONFIDENCE:
        status = "REPEAT_MEASUREMENT"
    elif protocol_conflict:
        status = "CLINICIAN_REVIEW"
    else:
        status = "SAFE_TO_REPORT"

    return {
        "safety_result": {"status": status, "checks": checks, "failed": failed},
    }


def route_after_safety(state: dict) -> str:
    return "report"
