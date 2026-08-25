"""Builds the structured evidence object handed from tools to reasoning agents."""

from agents.config import EXERCISE_NAMES


def build_evidence_payload(state: dict) -> dict:
    prediction = state.get("model_prediction") or {}
    quality = state.get("signal_quality") or {}
    emg = state.get("emg_metrics") or {}
    imu = state.get("imu_metrics") or {}
    asymmetry = state.get("asymmetry_metrics") or {}

    return {
        "session_id": state.get("session_id"),
        "patient_id": state.get("patient_id"),
        "request": state.get("request"),

        "sensor_data_status": {
            "valid": bool((state.get("sensor_status") or {}).get("valid")),
            "signal_quality": quality.get("overall"),
        },

        "model_prediction": {
            "exercise": EXERCISE_NAMES.get(prediction.get("predicted_class")),
            "class": prediction.get("predicted_label"),
            "confidence": prediction.get("confidence"),
        },

        "emg_metrics": {
            "per_muscle_activation_and_asymmetry": emg.get("per_muscle", {}),
        },

        "imu_metrics": {
            "global_movement_intensity": imu.get(
                "global_movement_intensity"
            ),
        },

        "asymmetry_metrics": {
            "per_muscle_asymmetry": asymmetry.get("per_muscle", {}),
            "overall_mean_asymmetry": asymmetry.get(
                "overall_mean_asymmetry"
            ),
        },
    }


def interpretation_basis(state: dict) -> list[str]:
    basis = []
    if state.get("model_prediction"):
        basis.append("KNEE-PAD ML classification")
    if state.get("emg_metrics") or state.get("asymmetry_metrics"):
        basis.append("EMG activation / bilateral asymmetry metrics")
    if state.get("imu_metrics"):
        basis.append("IMU-derived movement metrics")
    if state.get("rehab_assessment"):
        basis.append("protocol and patient-baseline comparison")
    if state.get("retrieved_evidence"):
        basis.append("curated rehabilitation knowledge base")
    return basis
