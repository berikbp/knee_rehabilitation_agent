import json
import math

import joblib
import numpy as np
import pandas as pd
from langchain_core.tools import tool

from agents.config import (
    FEATURE_IMPORTANCE_PATH,
    LABEL_NAMES,
    MIN_SIGNAL_QUALITY,
    MODEL_CONFIG_PATH,
    MODEL_PATH,
    MODEL_SUMMARY_PATH,
    MODEL_VERSION,
)
from agents.tools import _cache

_model = None
_feature_columns = None


def _get_model():
    global _model, _feature_columns
    if _model is None or _feature_columns is None:
        model = joblib.load(MODEL_PATH)
        config = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
        feature_columns = config["feature_columns"]
        if not feature_columns or len(feature_columns) != len(
            set(feature_columns)
        ):
            raise ValueError(
                "Model feature configuration is empty or has duplicates."
            )
        _model = model
        _feature_columns = feature_columns
    return _model, _feature_columns


@tool
def run_knee_pad_model(session_id: str) -> dict:
    """Run the frozen KNEE-PAD ExtraTrees model on the extracted features.

    Requires valid sensor data, sufficient signal quality and extracted
    features for this session. Returns the predicted class, confidence and
    full probability distribution.
    """
    features = _cache.get(session_id, "features")
    if features is None:
        return {
            "error": (
                "No features available for this session; "
                "extract_session_features must run first."
            )
        }

    validation = _cache.get(session_id, "validation") or {}
    if not validation.get("valid", False):
        return {"error": "Sensor data has not passed validation."}

    quality = _cache.get(session_id, "signal_quality") or {}
    try:
        quality_score = float(quality.get("overall", 0.0))
    except (TypeError, ValueError):
        quality_score = 0.0
    if not math.isfinite(quality_score) or quality_score < MIN_SIGNAL_QUALITY:
        return {
            "error": (
                "Signal quality is below the minimum threshold; "
                "prediction aborted."
            )
        }

    model, feature_columns = _get_model()
    row = pd.DataFrame([features]).reindex(columns=feature_columns)
    if row.isna().any().any():
        return {
            "error": (
                "Feature schema mismatch between extracted features and "
                "the frozen model; prediction aborted."
            )
        }

    probabilities = np.asarray(model.predict_proba(row)[0], dtype=float)
    if (
        probabilities.ndim != 1
        or not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0.0)
        or np.any(probabilities > 1.0)
    ):
        return {"error": "Model returned invalid class probabilities."}
    classes = getattr(model, "classes_", None)
    if classes is None or len(classes) != len(probabilities):
        return {"error": "Model class metadata does not match its probabilities."}

    class_ids = [int(class_id) for class_id in classes]
    unknown_classes = [
        class_id for class_id in class_ids if class_id not in LABEL_NAMES
    ]
    if unknown_classes:
        return {"error": f"Model returned unknown classes: {unknown_classes}"}

    best_index = int(probabilities.argmax())
    predicted_class = class_ids[best_index]
    result = {
        "model_version": MODEL_VERSION,
        "predicted_class": predicted_class,
        "predicted_label": LABEL_NAMES[predicted_class],
        "confidence": round(float(probabilities[best_index]), 4),
        "probabilities": {
            LABEL_NAMES[class_id]: round(float(probability), 4)
            for class_id, probability in zip(class_ids, probabilities)
        },
    }
    _cache.put(session_id, "prediction", result)
    return result


@tool
def get_prediction_explanation(session_id: str) -> dict:
    """Get model provenance and globally important features.

    Returns model version, held-out test metrics and the top features the
    model relies on. Does not provide per-trial attributions.
    """
    summary = json.loads(MODEL_SUMMARY_PATH.read_text(encoding="utf-8"))
    importance = pd.read_csv(FEATURE_IMPORTANCE_PATH)
    top = importance.head(8).to_dict(orient="records")

    prediction = _cache.get(session_id, "prediction")
    return {
        "model_version": MODEL_VERSION,
        "test_accuracy": round(summary["test_accuracy"], 3),
        "test_macro_f1": round(summary["test_macro_f1"], 3),
        "cv_macro_f1": round(summary["winner_cv_macro_f1"], 3),
        "evaluation_note": (
            "metrics are subject-independent (unseen patients); "
            "individual predictions may still be wrong"
        ),
        "current_prediction": prediction,
        "top_global_features": top,
    }


ML_TOOLS = [run_knee_pad_model, get_prediction_explanation]
