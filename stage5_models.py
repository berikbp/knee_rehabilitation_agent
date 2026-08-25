"""
KNEE-PAD
STAGE 5A — CLASSICAL MODEL BENCHMARK

Goal:
Compare several classifiers using the SAME 512 temporal features
and the SAME subject-independent train/test split.

Models:
1. Random Forest
2. Extra Trees
3. HistGradientBoosting
4. XGBoost (if installed)

Important:
- No subject leakage
- Same train/test subjects for every model
- Same features for every model
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

FEATURES_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage4"
    / "temporal_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "stage5"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESULTS_PATH = (
    OUTPUT_DIR
    / "model_comparison.csv"
)

RESULTS_JSON_PATH = (
    OUTPUT_DIR
    / "model_comparison.json"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20


META_COLUMNS = [
    "subject_id",
    "label",
    "trial_name",
    "trial_path",
]


# ============================================================
# OPTIONAL XGBOOST
# ============================================================

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True

except ImportError:

    XGBOOST_AVAILABLE = False

    warnings.warn(
        "XGBoost is not installed. "
        "XGBoost experiment will be skipped."
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("=" * 80)
    print("KNEE-PAD STAGE 5A")
    print("CLASSICAL MODEL BENCHMARK")
    print("=" * 80)

    print("\nLoading feature matrix...")

    if not FEATURES_PATH.exists():

        raise FileNotFoundError(
            f"Feature file not found:\n{FEATURES_PATH}"
        )

    df = pd.read_csv(
        FEATURES_PATH
    )

    print(
        f"\nSamples: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    # --------------------------------------------------------
    # Data quality
    # --------------------------------------------------------

    print(
        f"\nNaNs: {df.isna().sum().sum()}"
    )

    print(
        f"Infs: "
        f"{np.isinf(df.select_dtypes(include=np.number)).sum().sum()}"
    )

    # --------------------------------------------------------
    # Identify features
    # --------------------------------------------------------

    feature_columns = [
        c
        for c in df.columns
        if c not in META_COLUMNS
    ]

    print(
        f"\nTemporal features: "
        f"{len(feature_columns)}"
    )

    if len(feature_columns) != 512:

        raise RuntimeError(
            f"Expected 512 temporal features, "
            f"found {len(feature_columns)}"
        )

    # --------------------------------------------------------
    # Verify feature matrix
    # --------------------------------------------------------

    X = df[
        feature_columns
    ].values.astype(np.float64)

    y = df[
        "label"
    ].values.astype(int)

    groups = df[
        "subject_id"
    ].values.astype(int)

    if not np.isfinite(X).all():

        raise RuntimeError(
            "Feature matrix contains NaN or Inf values."
        )

    return (
        df,
        X,
        y,
        groups,
        feature_columns,
    )


# ============================================================
# SUBJECT-INDEPENDENT SPLIT
# ============================================================

def create_split(df, X, y, groups):

    print("\n" + "=" * 80)
    print("SUBJECT-INDEPENDENT SPLIT")
    print("=" * 80)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_idx, test_idx = next(
        splitter.split(
            X,
            y,
            groups=groups,
        )
    )

    X_train = X[
        train_idx
    ]

    X_test = X[
        test_idx
    ]

    y_train = y[
        train_idx
    ]

    y_test = y[
        test_idx
    ]

    train_subjects = sorted(
        np.unique(
            groups[train_idx]
        ).tolist()
    )

    test_subjects = sorted(
        np.unique(
            groups[test_idx]
        ).tolist()
    )

    overlap = (
        set(train_subjects)
        &
        set(test_subjects)
    )

    if overlap:

        raise RuntimeError(
            f"SUBJECT LEAKAGE DETECTED: {overlap}"
        )

    print(
        f"\nTrain trials: {len(train_idx)}"
    )

    print(
        f"Test trials:  {len(test_idx)}"
    )

    print(
        f"Train subjects ({len(train_subjects)}): "
        f"{train_subjects}"
    )

    print(
        f"Test subjects ({len(test_subjects)}): "
        f"{test_subjects}"
    )

    print("\nTraining label distribution:")

    print(
        pd.Series(y_train)
        .value_counts()
        .sort_index()
    )

    print("\nTest label distribution:")

    print(
        pd.Series(y_test)
        .value_counts()
        .sort_index()
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        train_idx,
        test_idx,
    )


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def create_models():

    models = {}

    # --------------------------------------------------------
    # 1. Random Forest
    # --------------------------------------------------------

    models["Random Forest"] = (
        RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )

    # --------------------------------------------------------
    # 2. Extra Trees
    # --------------------------------------------------------

    models["Extra Trees"] = (
        ExtraTreesClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )

    # --------------------------------------------------------
    # 3. HistGradientBoosting
    # --------------------------------------------------------

    models["HistGradientBoosting"] = (
        HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
    )

    # --------------------------------------------------------
    # 4. XGBoost
    # --------------------------------------------------------

    if XGBOOST_AVAILABLE:

        models["XGBoost"] = (
            XGBClassifier(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="multi:softprob",
                num_class=9,
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                tree_method="hist",
            )
        )

    return models


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    name,
    model,
    X_train,
    X_test,
    y_train,
    y_test,
):

    print("\n" + "=" * 80)
    print(f"MODEL: {name}")
    print("=" * 80)

    print("\nTraining...")

    model.fit(
        X_train,
        y_train,
    )

    print("Training complete.")

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    print(
        f"\nAccuracy:    {accuracy:.4f}"
    )

    print(
        f"Macro F1:    {macro_f1:.4f}"
    )

    print(
        f"Weighted F1: {weighted_f1:.4f}"
    )

    print("\nClassification report:")

    report = classification_report(
        y_test,
        predictions,
        labels=list(range(9)),
        zero_division=0,
    )

    print(report)

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=list(range(9)),
    )

    cm_path = (
        OUTPUT_DIR
        / f"{name.lower().replace(' ', '_')}_confusion_matrix.csv"
    )

    pd.DataFrame(
        cm,
        index=[f"true_{i}" for i in range(9)],
        columns=[f"pred_{i}" for i in range(9)],
    ).to_csv(
        cm_path
    )

    print(
        f"Confusion matrix saved to:\n{cm_path}"
    )

    return {
        "model": name,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=list(range(9)),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": cm.tolist(),
    }


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    model,
    model_name,
    feature_columns,
):

    if not hasattr(
        model,
        "feature_importances_",
    ):

        return

    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.feature_importances_,
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    path = (
        OUTPUT_DIR
        / f"{model_name.lower().replace(' ', '_')}_feature_importance.csv"
    )

    importance_df.to_csv(
        path,
        index=False,
    )

    print(
        f"\nFeature importance saved to:\n{path}"
    )

    print(
        "\nTop 15 features:"
    )

    print(
        importance_df
        .head(15)
        .to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    (
        df,
        X,
        y,
        groups,
        feature_columns,
    ) = load_data()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_idx,
        test_idx,
    ) = create_split(
        df,
        X,
        y,
        groups,
    )

    models = create_models()

    results = []

    trained_models = {}

    # --------------------------------------------------------
    # Train all models
    # --------------------------------------------------------

    for name, model in models.items():

        result = evaluate_model(
            name,
            model,
            X_train,
            X_test,
            y_train,
            y_test,
        )

        results.append(
            result
        )

        trained_models[name] = model

        save_feature_importance(
            model,
            name,
            feature_columns,
        )

    # --------------------------------------------------------
    # Comparison table
    # --------------------------------------------------------

    comparison = pd.DataFrame(
        [
            {
                "model": r["model"],
                "accuracy": r["accuracy"],
                "macro_f1": r["macro_f1"],
                "weighted_f1": r["weighted_f1"],
            }
            for r in results
        ]
    )

    comparison = (
        comparison
        .sort_values(
            "macro_f1",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    print("\n" + "=" * 80)
    print("STAGE 5A MODEL COMPARISON")
    print("=" * 80)

    print(
        comparison.to_string(
            index=False
        )
    )

    comparison.to_csv(
        RESULTS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Best model
    # --------------------------------------------------------

    best_model_name = (
        comparison.iloc[0]["model"]
    )

    best_macro_f1 = (
        comparison.iloc[0]["macro_f1"]
    )

    best_accuracy = (
        comparison.iloc[0]["accuracy"]
    )

    print(
        "\nBest model by Macro F1:"
    )

    print(
        f"  {best_model_name}"
    )

    print(
        f"  Accuracy: {best_accuracy:.4f}"
    )

    print(
        f"  Macro F1: {best_macro_f1:.4f}"
    )

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    output = {
        "stage": "5A",
        "description": (
            "Classical model benchmark using "
            "512 temporal features"
        ),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "samples": len(df),
        "features": len(feature_columns),
        "train_trials": len(train_idx),
        "test_trials": len(test_idx),
        "train_subjects": sorted(
            np.unique(
                groups[train_idx]
            ).tolist()
        ),
        "test_subjects": sorted(
            np.unique(
                groups[test_idx]
            ).tolist()
        ),
        "xgboost_available": XGBOOST_AVAILABLE,
        "results": results,
        "best_model": {
            "model": best_model_name,
            "accuracy": float(best_accuracy),
            "macro_f1": float(best_macro_f1),
        },
    }

    with open(
        RESULTS_JSON_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"\nComparison saved to:\n{RESULTS_PATH}"
    )

    print(
        f"Full results saved to:\n{RESULTS_JSON_PATH}"
    )

    print("\n" + "=" * 80)
    print("STAGE 5A COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()