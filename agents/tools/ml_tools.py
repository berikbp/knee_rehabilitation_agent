import json

import joblib
import pandas as pd
from langchain_core.tools import tool

from agents.config import (
    FEATURE_IMPORTANCE_PATH,
    LABEL_NAMES,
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
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        config = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
        _feature_columns = config["feature_columns"]
    return _model, _feature_columns


@tool
def run_knee_pad_model(session_id: str) -> dict:
    """Run the frozen KNEE-PAD ExtraTrees model on the extracted features.

    Requires extract_session_features to have been called for this session.
    Returns the predicted class, confidence and full probability distribution.
    """
    features = _cache.get(session_id, "features")
    if features is None:
        return {
            "error": (
                "No features available for this session; "
                "extract_session_features must run first."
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

    probabilities = model.predict_proba(row)[0]
    best = int(probabilities.argmax())
    result = {
        "model_version": MODEL_VERSION,
        "predicted_class": best,
        "predicted_label": LABEL_NAMES[best],
        "confidence": round(float(probabilities[best]), 4),
        "probabilities": {
            LABEL_NAMES[i]: round(float(p), 4)
            for i, p in enumerate(probabilities)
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
