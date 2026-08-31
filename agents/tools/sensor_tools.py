import json

import numpy as np
from langchain_core.tools import tool

from agents.config import (
    DATASET_ROOT,
    EMG_SAMPLING_RATE,
    IMU_SAMPLING_RATE,
)
from agents.tools import _cache
from stage4_temporal import extract_temporal_features


def resolve_session(session_id: str) -> dict:
    sessions_path = DATASET_ROOT.parent.parent / "data" / "sessions.json"
    sessions = json.loads(sessions_path.read_text(encoding="utf-8"))
    if session_id not in sessions:
        raise ValueError(
            f"Unknown session '{session_id}'. Available: {sorted(sessions)}"
        )
    return sessions[session_id]


def trial_paths(session_id: str) -> tuple:
    info = resolve_session(session_id)
    trial_dir = (
        DATASET_ROOT
        / f"Subject_{info['subject_id']}"
        / str(info["label"])
        / info["trial"]
    )
    emg_path = trial_dir / "emg.npy"
    imu_path = trial_dir / "imu.npy"
    if not emg_path.exists() or not imu_path.exists():
        raise FileNotFoundError(f"Trial files not found under {trial_dir}")
    return info, emg_path, imu_path


@tool
def load_trial_data(session_id: str) -> dict:
    """Load raw EMG and IMU arrays for a rehabilitation session.

    Returns shapes, durations and sensor configuration. Must be called first
    for every session before any other sensor or ML tool.
    """
    _cache.clear(session_id)
    info, emg_path, imu_path = trial_paths(session_id)
    emg = np.load(emg_path)
    imu = np.load(imu_path)

    _cache.put(session_id, "session_info", info)
    _cache.put(session_id, "emg", emg)
    _cache.put(session_id, "imu", imu)

    return {
        "session_id": session_id,
        "subject_id": info["subject_id"],
        "emg_shape": list(emg.shape),
        "imu_shape": list(imu.shape),
        "emg_duration_s": (
            round(emg.shape[1] / EMG_SAMPLING_RATE, 2)
            if emg.ndim == 2
            else None
        ),
        "imu_duration_s": (
            round(imu.shape[1] / IMU_SAMPLING_RATE, 2)
            if imu.ndim == 2
            else None
        ),
        "emg_channels": 8,
        "imu_sensors": 8,
    }


@tool
def validate_sensor_data(session_id: str) -> dict:
    """Validate that loaded EMG/IMU arrays have correct dimensions and content.

    Rejects wrong channel counts, empty recordings and non-finite values.
    """
    emg = _cache.get(session_id, "emg")
    imu = _cache.get(session_id, "imu")
    if emg is None or imu is None:
        raise ValueError("Call load_trial_data first.")

    issues = []
    if emg.ndim != 2 or emg.shape[0] != 8:
        issues.append(f"EMG dimensions invalid: {emg.shape}, expected (8, N)")
    if imu.ndim != 2 or imu.shape[0] != 48:
        issues.append(f"IMU dimensions invalid: {imu.shape}, expected (48, N)")
    if emg.size == 0:
        issues.append("EMG recording is empty")
    if imu.size == 0:
        issues.append("IMU recording is empty")
    if emg.size and not np.all(np.isfinite(emg)):
        issues.append("EMG contains NaN or infinite values")
    if imu.size and not np.all(np.isfinite(imu)):
        issues.append("IMU contains NaN or infinite values")

    result = {"valid": len(issues) == 0, "issues": issues}
    _cache.put(session_id, "validation", result)
    return result


@tool
def get_signal_quality(session_id: str) -> dict:
    """Compute a signal quality score in [0, 1] for the session.

    Penalizes non-finite samples and flat (dead) EMG channels.
    """
    emg = _cache.get(session_id, "emg")
    imu = _cache.get(session_id, "imu")
    if emg is None or imu is None:
        raise ValueError("Call load_trial_data first.")

    def finite_ratio(x):
        return float(np.mean(np.isfinite(x))) if x.size else 0.0

    active_channels = 0
    if emg.size:
        for ch in range(emg.shape[0]):
            signal = np.nan_to_num(emg[ch])
            if np.std(signal) > 1e-6:
                active_channels += 1
    emg_quality = finite_ratio(emg) * (
        active_channels / emg.shape[0] if emg.size else 0.0
    )
    imu_quality = finite_ratio(imu)

    quality = float((emg_quality + imu_quality) / 2)
    result = {
        "overall": round(quality, 3),
        "emg": round(float(emg_quality), 3),
        "imu": round(float(imu_quality), 3),
        "active_emg_channels": active_channels,
    }
    _cache.put(session_id, "signal_quality", result)
    return result


@tool
def extract_session_features(session_id: str) -> dict:
    """Extract the 512-dim temporal + bilateral asymmetry feature vector.

    Requires validate_sensor_data to have passed. Features are stored
    server-side; pass only the session_id.
    """
    emg = _cache.get(session_id, "emg")
    imu = _cache.get(session_id, "imu")
    if emg is None or imu is None:
        return {
            "error": "Call load_trial_data first.",
            "features_stored": False,
        }

    validation = _cache.get(session_id, "validation")
    if validation is None:
        return {
            "error": "Call validate_sensor_data first.",
            "features_stored": False,
        }
    if not validation.get("valid", False):
        return {
            "error": "Sensor data failed validation; feature extraction aborted.",
            "features_stored": False,
        }

    try:
        features = extract_temporal_features(emg, imu, n_windows=4)
    except Exception as exc:
        return {
            "error": f"Feature extraction failed: {exc}",
            "features_stored": False,
        }

    _cache.put(session_id, "features", features)
    return {
        "n_features": len(features),
        "feature_groups": ["emg_temporal", "imu_temporal", "bilateral_asymmetry"],
        "features_stored": True,
    }


@tool
def calculate_emg_metrics(session_id: str) -> dict:
    """Compute per-muscle EMG activation metrics (RMS right/left + asymmetry).

    Muscles: rectus_femoris, hamstrings, tibialis_anterior, gastrocnemius.
    """
    emg = _cache.get(session_id, "emg")
    if emg is None:
        return {"error": "Call load_trial_data first."}
    if emg.shape[-1] == 0:
        return {"error": "EMG recording is empty; no metrics computable."}

    muscles = [
        "rectus_femoris",
        "hamstrings",
        "tibialis_anterior",
        "gastrocnemius",
    ]
    metrics = {}
    for i, muscle in enumerate(muscles):
        right_rms = float(np.sqrt(np.mean(np.nan_to_num(emg[i]) ** 2)))
        left_rms = float(np.sqrt(np.mean(np.nan_to_num(emg[i + 4]) ** 2)))
        denom = abs(right_rms) + abs(left_rms) + 1e-8
        metrics[muscle] = {
            "right_rms": round(right_rms, 5),
            "left_rms": round(left_rms, 5),
            "asymmetry_index": round(abs(right_rms - left_rms) / denom, 3),
        }

    result = {"per_muscle": metrics}
    _cache.put(session_id, "emg_metrics", result)
    return result


@tool
def calculate_imu_metrics(session_id: str) -> dict:
    """Compute movement-intensity metrics from the 8 IMU sensors.

    Returns acceleration/gyroscope magnitude statistics per sensor plus a
    global movement intensity score.
    """
    imu = _cache.get(session_id, "imu")
    if imu is None:
        return {"error": "Call load_trial_data first."}
    if imu.shape[-1] == 0:
        return {"error": "IMU recording is empty; no metrics computable."}

    sensors = {}
    all_intensities = []
    for sensor in range(8):
        start = sensor * 6
        acc = np.nan_to_num(imu[start : start + 3])
        gyro = np.nan_to_num(imu[start + 3 : start + 6])
        acc_mag = np.sqrt(np.sum(acc**2, axis=0))
        gyro_mag = np.sqrt(np.sum(gyro**2, axis=0))
        intensity = float(np.mean(acc_mag))
        all_intensities.append(intensity)
        sensors[f"sensor_{sensor + 1}"] = {
            "acceleration_mean": round(float(np.mean(acc_mag)), 4),
            "acceleration_max": round(float(np.max(acc_mag)), 4),
            "gyro_mean": round(float(np.mean(gyro_mag)), 4),
            "gyro_max": round(float(np.max(gyro_mag)), 4),
        }

    result = {
        "per_sensor": sensors,
        "global_movement_intensity": round(
            float(np.mean(all_intensities)), 4
        ),
    }
    _cache.put(session_id, "imu_metrics", result)
    return result


@tool
def calculate_bilateral_asymmetry(session_id: str) -> dict:
    """Compute bilateral (left/right) EMG asymmetry across temporal windows.

    High asymmetry indicates weight-shifting to the healthy side.
    Returns mean asymmetry per muscle pair and the worst window.
    """
    features = _cache.get(session_id, "features")
    if features is None:
        return {
            "error": (
                "No features available; extract_session_features "
                "must run first."
            )
        }
    if not features:
        return {"error": "Feature set is empty."}

    muscles = [
        "rectus_femoris",
        "hamstrings",
        "tibialis_anterior",
        "gastrocnemius",
    ]
    summary = {}
    for muscle in muscles:
        values = [
            features[f"window_{w}_emg_{muscle}_rms_asymmetry"]
            for w in range(1, 5)
        ]
        summary[muscle] = {
            "mean_asymmetry": round(float(np.mean(values)), 3),
            "max_asymmetry": round(float(np.max(values)), 3),
            "worst_window": int(np.argmax(values)) + 1,
        }

    overall = float(
        np.mean([m["mean_asymmetry"] for m in summary.values()])
    )
    result = {
        "per_muscle": summary,
        "overall_mean_asymmetry": round(overall, 3),
        "interpretation": (
            "values near 0 are symmetric, values above 0.3 indicate "
            "strong left/right imbalance"
        ),
    }
    _cache.put(session_id, "asymmetry_metrics", result)
    return result


SENSOR_TOOLS = [
    load_trial_data,
    validate_sensor_data,
    get_signal_quality,
    extract_session_features,
    calculate_emg_metrics,
    calculate_imu_metrics,
    calculate_bilateral_asymmetry,
]
