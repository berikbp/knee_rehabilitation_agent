"""
KNEE-PAD
Stage 2: EMG vs IMU vs EMG+IMU Ablation Study

Purpose:
    Determine how much predictive information comes from:
        1. EMG only
        2. IMU only
        3. EMG + IMU

Important:
    - Subject-independent split
    - Same train/test subjects for all experiments
    - Same Random Forest configuration
    - No data leakage
"""

from pathlib import Path
import json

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

FEATURES_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "features_112.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "ablation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# LABELS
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


# ============================================================
# LOAD DATA
# ============================================================

def load_features():

    print("=" * 80)
    print("LOADING FEATURE MATRIX")
    print("=" * 80)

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

    feature_columns = [
        c
        for c in df.columns
        if c not in [
            "subject_id",
            "label",
            "trial_name",
            "trial_path",
        ]
    ]

    nan_count = int(
        df[feature_columns]
        .isna()
        .sum()
        .sum()
    )

    inf_count = int(
        np.isinf(
            df[feature_columns].values
        ).sum()
    )

    print(
        f"\nNaNs: {nan_count}"
    )

    print(
        f"Infs: {inf_count}"
    )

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
# FEATURE GROUPS
# ============================================================

def get_feature_groups(df):

    metadata = {
        "subject_id",
        "label",
        "trial_name",
        "trial_path",
    }

    all_features = [
        c
        for c in df.columns
        if c not in metadata
    ]

    emg_features = [
        c
        for c in all_features
        if c.startswith(
            (
                "right_",
                "left_",
            )
        )
    ]

    imu_features = [
        c
        for c in all_features
        if c.startswith(
            "imu_sensor_"
        )
    ]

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
        f"All features:   {len(all_features)}"
    )

    if len(emg_features) != 48:
        raise RuntimeError(
            f"Expected 48 EMG features, "
            f"got {len(emg_features)}"
        )

    if len(imu_features) != 64:
        raise RuntimeError(
            f"Expected 64 IMU features, "
            f"got {len(imu_features)}"
        )

    if len(all_features) != 112:
        raise RuntimeError(
            f"Expected 112 total features, "
            f"got {len(all_features)}"
        )

    return {
        "EMG": emg_features,
        "IMU": imu_features,
        "EMG+IMU": all_features,
    }


# ============================================================
# SUBJECT-INDEPENDENT SPLIT
# ============================================================

def create_split(df):

    print("\n" + "=" * 80)
    print("SUBJECT-INDEPENDENT SPLIT")
    print("=" * 80)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    dummy_X = np.zeros(
        len(df)
    )

    groups = (
        df["subject_id"]
        .values
    )

    train_idx, test_idx = next(
        splitter.split(
            dummy_X,
            df["label"].values,
            groups=groups,
        )
    )

    train_df = (
        df.iloc[train_idx]
        .copy()
    )

    test_df = (
        df.iloc[test_idx]
        .copy()
    )

    train_subjects = sorted(
        train_df[
            "subject_id"
        ]
        .unique()
        .tolist()
    )

    test_subjects = sorted(
        test_df[
            "subject_id"
        ]
        .unique()
        .tolist()
    )

    overlap = (
        set(train_subjects)
        &
        set(test_subjects)
    )

    if overlap:

        raise RuntimeError(
            f"DATA LEAKAGE: {overlap}"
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

    return (
        train_df,
        test_df,
    )


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
    X_train,
    y_train,
):

    classes = np.unique(
        y_train
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )

    class_weights = dict(
        zip(
            classes,
            weights,
        )
    )

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight=class_weights,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
    )

    return model


# ============================================================
# RUN EXPERIMENT
# ============================================================

def run_experiment(
    name,
    feature_columns,
    train_df,
    test_df,
):

    print("\n" + "=" * 80)
    print(f"EXPERIMENT: {name}")
    print("=" * 80)

    print(
        f"\nNumber of features: "
        f"{len(feature_columns)}"
    )

    X_train = (
        train_df[
            feature_columns
        ]
        .values
    )

    y_train = (
        train_df["label"]
        .values
    )

    X_test = (
        test_df[
            feature_columns
        ]
        .values
    )

    y_test = (
        test_df["label"]
        .values
    )

    print(
        "\nTraining Random Forest..."
    )

    model = train_model(
        X_train,
        y_train,
    )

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

    report = classification_report(
        y_test,
        predictions,
        labels=list(
            LABEL_NAMES.keys()
        ),
        target_names=[
            LABEL_NAMES[i]
            for i in LABEL_NAMES
        ],
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=list(
            LABEL_NAMES.keys()
        ),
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

    print(
        classification_report(
            y_test,
            predictions,
            labels=list(
                LABEL_NAMES.keys()
            ),
            target_names=[
                LABEL_NAMES[i]
                for i in LABEL_NAMES
            ],
            zero_division=0,
        )
    )

    # --------------------------------------------------------
    # Save confusion matrix
    # --------------------------------------------------------

    cm_df = pd.DataFrame(
        cm,
        index=[
            LABEL_NAMES[i]
            for i in LABEL_NAMES
        ],
        columns=[
            LABEL_NAMES[i]
            for i in LABEL_NAMES
        ],
    )

    cm_path = (
        OUTPUT_DIR
        / f"{name.lower().replace('+', '_')}_confusion_matrix.csv"
    )

    cm_df.to_csv(
        cm_path
    )

    # --------------------------------------------------------
    # Save feature importance
    # --------------------------------------------------------

    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance":
                model.feature_importances_,
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False,
        )
    )

    importance_path = (
        OUTPUT_DIR
        / f"{name.lower().replace('+', '_')}_feature_importance.csv"
    )

    importance_df.to_csv(
        importance_path,
        index=False,
    )

    # --------------------------------------------------------
    # Return results
    # --------------------------------------------------------

    return {
        "experiment": name,
        "num_features": len(
            feature_columns
        ),
        "accuracy": float(
            accuracy
        ),
        "macro_f1": float(
            macro_f1
        ),
        "weighted_f1": float(
            weighted_f1
        ),
        "classification_report":
            report,
        "confusion_matrix":
            cm.tolist(),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("KNEE-PAD STAGE 2")
    print("EMG vs IMU vs EMG+IMU")
    print("=" * 80)

    # --------------------------------------------------------
    # 1. Load features
    # --------------------------------------------------------

    df = load_features()

    # --------------------------------------------------------
    # 2. Feature groups
    # --------------------------------------------------------

    feature_groups = (
        get_feature_groups(df)
    )

    # --------------------------------------------------------
    # 3. Create ONE split
    # --------------------------------------------------------
    #
    # Critical:
    #
    # All three experiments use EXACTLY
    # the same subjects in train/test.
    #

    train_df, test_df = (
        create_split(df)
    )

    # --------------------------------------------------------
    # 4. Run experiments
    # --------------------------------------------------------

    results = []

    for name in [
        "EMG",
        "IMU",
        "EMG+IMU",
    ]:

        result = run_experiment(
            name=name,
            feature_columns=
                feature_groups[name],
            train_df=train_df,
            test_df=test_df,
        )

        results.append(
            result
        )

    # --------------------------------------------------------
    # 5. Comparison table
    # --------------------------------------------------------

    comparison = pd.DataFrame(
        [
            {
                "experiment":
                    r["experiment"],
                "features":
                    r["num_features"],
                "accuracy":
                    r["accuracy"],
                "macro_f1":
                    r["macro_f1"],
                "weighted_f1":
                    r["weighted_f1"],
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
    )

    print("\n" + "=" * 80)
    print("ABLATION RESULTS")
    print("=" * 80)

    print()

    print(
        comparison.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # 6. Save comparison
    # --------------------------------------------------------

    comparison_path = (
        OUTPUT_DIR
        / "ablation_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    # --------------------------------------------------------
    # 7. Save JSON
    # --------------------------------------------------------

    output = {
        "random_state":
            RANDOM_STATE,

        "test_size":
            TEST_SIZE,

        "train_subjects":
            sorted(
                train_df[
                    "subject_id"
                ]
                .unique()
                .tolist()
            ),

        "test_subjects":
            sorted(
                test_df[
                    "subject_id"
                ]
                .unique()
                .tolist()
            ),

        "results":
            results,
    }

    json_path = (
        OUTPUT_DIR
        / "ablation_results.json"
    )

    with open(
        json_path,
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
        f"\nComparison saved to:"
        f"\n{comparison_path}"
    )

    print(
        f"\nFull results saved to:"
        f"\n{json_path}"
    )

    print("\n" + "=" * 80)
    print("STAGE 2 COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()