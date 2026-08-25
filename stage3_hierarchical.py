"""
KNEE-PAD
Stage 3: Hierarchical Classification

Goal
----
Instead of directly predicting 9 classes, decompose the task:

Level 1:
    Exercise classification
        0,1,2 -> Squat
        3,4,5 -> Leg Extension
        6,7,8 -> Walking

Level 2:
    Exercise-specific error classification

        Squat:
            0 -> Correct
            1 -> Weight Transfer
            2 -> Injured Leg Forward

        Leg Extension:
            3 -> Correct
            4 -> Incomplete ROM
            5 -> Leg Lifted

        Walking:
            6 -> Correct
            7 -> Knee Not Fully Extended
            8 -> Hip Abduction

Important:
-----------
The Level-2 experiments use TRUE exercise labels.
This allows us to measure the intrinsic difficulty of
each exercise-specific classification problem.

The subject-independent split is identical to Stage 2:
    random_state = 42
    test_size = 0.20
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

FEATURES_PATH = PROJECT_ROOT / "outputs" / "features_112.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "hierarchical"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

N_ESTIMATORS = 500


# ============================================================
# LABEL DEFINITIONS
# ============================================================

LABEL_NAMES = {
    0: "Correct Squat",
    1: "Wrong Squat - Weight Transfer",
    2: "Wrong Squat - Injured Leg Forward",
    3: "Correct Leg Extension",
    4: "Wrong Leg Extension - Incomplete ROM",
    5: "Wrong Leg Extension - Leg Lifted",
    6: "Correct Walking",
    7: "Wrong Walking - Knee Not Fully Extended",
    8: "Wrong Walking - Hip Abduction",
}


# Map original labels -> exercise
EXERCISE_MAP = {
    0: "squat",
    1: "squat",
    2: "squat",

    3: "leg_extension",
    4: "leg_extension",
    5: "leg_extension",

    6: "walking",
    7: "walking",
    8: "walking",
}


EXERCISE_NAMES = {
    "squat": "Squat",
    "leg_extension": "Leg Extension",
    "walking": "Walking",
}


# Original labels belonging to each exercise
EXERCISE_LABELS = {
    "squat": [0, 1, 2],
    "leg_extension": [3, 4, 5],
    "walking": [6, 7, 8],
}


# Human-readable names for Level-2 classes
WITHIN_EXERCISE_NAMES = {
    "squat": {
        0: "Correct",
        1: "Weight Transfer",
        2: "Injured Leg Forward",
    },

    "leg_extension": {
        3: "Correct",
        4: "Incomplete ROM",
        5: "Leg Lifted",
    },

    "walking": {
        6: "Correct",
        7: "Knee Not Fully Extended",
        8: "Hip Abduction",
    },
}


# ============================================================
# FEATURE GROUPS
# ============================================================

METADATA_COLUMNS = [
    "subject_id",
    "label",
    "trial_name",
    "trial_path",
]


def get_feature_groups(df):
    """
    Identify EMG and IMU features from column names.
    """

    emg_features = [
        c for c in df.columns
        if c.startswith("right_")
        or c.startswith("left_")
    ]

    imu_features = [
        c for c in df.columns
        if c.startswith("imu_sensor_")
    ]

    all_features = emg_features + imu_features

    if len(emg_features) != 48:
        raise RuntimeError(
            f"Expected 48 EMG features, "
            f"found {len(emg_features)}"
        )

    if len(imu_features) != 64:
        raise RuntimeError(
            f"Expected 64 IMU features, "
            f"found {len(imu_features)}"
        )

    if len(all_features) != 112:
        raise RuntimeError(
            f"Expected 112 total features, "
            f"found {len(all_features)}"
        )

    return emg_features, imu_features, all_features


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("=" * 80)
    print("LOADING FEATURE MATRIX")
    print("=" * 80)

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature matrix not found:\n{FEATURES_PATH}"
        )

    df = pd.read_csv(FEATURES_PATH)

    print(f"\nSamples: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    feature_columns = [
        c for c in df.columns
        if c not in METADATA_COLUMNS
    ]

    nan_count = int(
        df[feature_columns]
        .isna()
        .sum()
        .sum()
    )

    inf_count = int(
        np.isinf(
            df[feature_columns].to_numpy()
        ).sum()
    )

    print(f"\nNaNs: {nan_count}")
    print(f"Infs: {inf_count}")

    if nan_count > 0:
        raise RuntimeError(
            "NaNs detected in feature matrix."
        )

    if inf_count > 0:
        raise RuntimeError(
            "Infs detected in feature matrix."
        )

    return df


# ============================================================
# SUBJECT-INDEPENDENT SPLIT
# ============================================================

def subject_independent_split(df):

    print("\n" + "=" * 80)
    print("SUBJECT-INDEPENDENT SPLIT")
    print("=" * 80)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    dummy_X = np.zeros(len(df))

    train_idx, test_idx = next(
        splitter.split(
            dummy_X,
            df["label"].values,
            groups=df["subject_id"].values,
        )
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    train_subjects = sorted(
        train_df["subject_id"].unique().tolist()
    )

    test_subjects = sorted(
        test_df["subject_id"].unique().tolist()
    )

    overlap = set(train_subjects) & set(test_subjects)

    if overlap:
        raise RuntimeError(
            f"Subject leakage detected: {overlap}"
        )

    print(
        f"\nTrain trials: {len(train_df)}"
    )

    print(
        f"Test trials:  {len(test_df)}"
    )

    print(
        f"Train subjects ({len(train_subjects)}): "
        f"{train_subjects}"
    )

    print(
        f"Test subjects ({len(test_subjects)}): "
        f"{test_subjects}"
    )

    return train_df, test_df


# ============================================================
# RANDOM FOREST
# ============================================================

def train_random_forest(X, y):

    classes = np.unique(y)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y,
    )

    class_weights = dict(
        zip(classes, weights)
    )

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight=class_weights,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X, y)

    return model


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    model,
    X_test,
    y_test,
    labels,
    target_names,
    title,
):
    """
    Evaluate one classifier.
    """

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    print(
        f"\nAccuracy:    {accuracy:.4f}"
    )

    print(
        f"Macro F1:    {macro_f1:.4f}"
    )

    print(
        f"Weighted F1: {weighted_f1:.4f}"
    )

    print("\nClassification report:\n")

    report_text = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=target_names,
        zero_division=0,
    )

    print(report_text)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    cm_df = pd.DataFrame(
        cm,
        index=target_names,
        columns=target_names,
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=labels,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_df": cm_df,
        "predictions": predictions,
    }


# ============================================================
# LEVEL 1 — EXERCISE CLASSIFICATION
# ============================================================

def run_exercise_classification(
    train_df,
    test_df,
    feature_columns,
):

    print("\n" + "=" * 80)
    print("LEVEL 1: EXERCISE CLASSIFICATION")
    print("=" * 80)

    train_df = train_df.copy()
    test_df = test_df.copy()

    train_df["exercise"] = (
        train_df["label"]
        .map(EXERCISE_MAP)
    )

    test_df["exercise"] = (
        test_df["label"]
        .map(EXERCISE_MAP)
    )

    exercise_to_id = {
        "squat": 0,
        "leg_extension": 1,
        "walking": 2,
    }

    train_y = (
        train_df["exercise"]
        .map(exercise_to_id)
        .values
    )

    test_y = (
        test_df["exercise"]
        .map(exercise_to_id)
        .values
    )

    X_train = train_df[
        feature_columns
    ].values

    X_test = test_df[
        feature_columns
    ].values

    print("\nClasses:")
    print("0 = Squat")
    print("1 = Leg Extension")
    print("2 = Walking")

    print("\nTraining Random Forest...")

    model = train_random_forest(
        X_train,
        train_y,
    )

    result = evaluate(
        model,
        X_test,
        test_y,
        labels=[0, 1, 2],
        target_names=[
            "Squat",
            "Leg Extension",
            "Walking",
        ],
        title="EXERCISE CLASSIFICATION RESULTS",
    )

    cm = result.pop("confusion_matrix_df")

    cm_path = OUTPUT_DIR / "exercise_confusion_matrix.csv"

    cm.to_csv(cm_path)

    print(
        f"\nConfusion matrix saved to:\n{cm_path}"
    )

    return result


# ============================================================
# LEVEL 2 — WITHIN EXERCISE
# ============================================================

def run_within_exercise_classifier(
    train_df,
    test_df,
    feature_columns,
    exercise,
):

    labels = EXERCISE_LABELS[exercise]

    names = [
        WITHIN_EXERCISE_NAMES[exercise][label]
        for label in labels
    ]

    train_subset = train_df[
        train_df["label"].isin(labels)
    ].copy()

    test_subset = test_df[
        test_df["label"].isin(labels)
    ].copy()

    print("\n" + "=" * 80)
    print(
        f"LEVEL 2: {EXERCISE_NAMES[exercise].upper()}"
    )
    print("=" * 80)

    print(
        f"\nTrain samples: {len(train_subset)}"
    )

    print(
        f"Test samples:  {len(test_subset)}"
    )

    print("\nClasses:")

    for label, name in zip(labels, names):
        print(
            f"{label} = {name}"
        )

    print("\nTraining label distribution:")

    print(
        train_subset["label"]
        .value_counts()
        .sort_index()
    )

    print("\nTest label distribution:")

    print(
        test_subset["label"]
        .value_counts()
        .sort_index()
    )

    X_train = train_subset[
        feature_columns
    ].values

    y_train = train_subset[
        "label"
    ].values

    X_test = test_subset[
        feature_columns
    ].values

    y_test = test_subset[
        "label"
    ].values

    print("\nTraining Random Forest...")

    model = train_random_forest(
        X_train,
        y_train,
    )

    result = evaluate(
        model,
        X_test,
        y_test,
        labels=labels,
        target_names=names,
        title=(
            f"{EXERCISE_NAMES[exercise]} "
            f"CLASSIFICATION RESULTS"
        ),
    )

    cm = result.pop("confusion_matrix_df")

    cm_path = (
        OUTPUT_DIR
        / f"{exercise}_confusion_matrix.csv"
    )

    cm.to_csv(cm_path)

    print(
        f"\nConfusion matrix saved to:\n{cm_path}"
    )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("KNEE-PAD STAGE 3")
    print("HIERARCHICAL CLASSIFICATION")
    print("=" * 80)

    print(
        f"\nRandom state: {RANDOM_STATE}"
    )

    print(
        f"Test size: {TEST_SIZE}"
    )

    # --------------------------------------------------------
    # 1. Load feature matrix
    # --------------------------------------------------------

    df = load_data()

    # --------------------------------------------------------
    # 2. Feature groups
    # --------------------------------------------------------

    (
        emg_features,
        imu_features,
        feature_columns,
    ) = get_feature_groups(df)

    print("\n" + "=" * 80)
    print("FEATURE GROUPS")
    print("=" * 80)

    print(
        f"\nEMG features:   {len(emg_features)}"
    )

    print(
        f"IMU features:   {len(imu_features)}"
    )

    print(
        f"All features:   {len(feature_columns)}"
    )

    # --------------------------------------------------------
    # 3. Subject-independent split
    # --------------------------------------------------------

    train_df, test_df = (
        subject_independent_split(df)
    )

    # --------------------------------------------------------
    # 4. Level 1
    # --------------------------------------------------------

    exercise_result = (
        run_exercise_classification(
            train_df,
            test_df,
            feature_columns,
        )
    )

    # --------------------------------------------------------
    # 5. Level 2
    # --------------------------------------------------------

    hierarchical_results = {}

    for exercise in [
        "squat",
        "leg_extension",
        "walking",
    ]:

        hierarchical_results[exercise] = (
            run_within_exercise_classifier(
                train_df,
                test_df,
                feature_columns,
                exercise,
            )
        )

    # --------------------------------------------------------
    # 6. Summary
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("STAGE 3 SUMMARY")
    print("=" * 80)

    summary_rows = []

    summary_rows.append(
        {
            "experiment": "Exercise Classification",
            "accuracy": exercise_result["accuracy"],
            "macro_f1": exercise_result["macro_f1"],
            "weighted_f1": exercise_result["weighted_f1"],
        }
    )

    for exercise, result in (
        hierarchical_results.items()
    ):

        summary_rows.append(
            {
                "experiment": (
                    f"{EXERCISE_NAMES[exercise]} "
                    "Error Classification"
                ),
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
                "weighted_f1": result["weighted_f1"],
            }
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    print(
        "\n"
        + summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    summary_path = (
        OUTPUT_DIR
        / "hierarchical_comparison.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------------------------
    # 7. Save JSON
    # --------------------------------------------------------

    json_results = {
        "config": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "n_estimators": N_ESTIMATORS,
        },

        "dataset": {
            "samples": len(df),
            "features": len(feature_columns),
            "subjects": int(
                df["subject_id"].nunique()
            ),
            "train_samples": len(train_df),
            "test_samples": len(test_df),
            "train_subjects": sorted(
                train_df["subject_id"]
                .unique()
                .tolist()
            ),
            "test_subjects": sorted(
                test_df["subject_id"]
                .unique()
                .tolist()
            ),
        },

        "exercise_classification": {
            k: v
            for k, v in exercise_result.items()
            if k not in ["predictions"]
        },

        "within_exercise": {
            exercise: {
                k: v
                for k, v in result.items()
                if k not in ["predictions"]
            }
            for exercise, result
            in hierarchical_results.items()
        },
    }

    json_path = (
        OUTPUT_DIR
        / "hierarchical_results.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            json_results,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"\nComparison saved to:\n{summary_path}"
    )

    print(
        f"Full results saved to:\n{json_path}"
    )

    print("\n" + "=" * 80)
    print("STAGE 3 COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()