"""
KNEE-PAD STAGE 4
Temporal + Bilateral Asymmetry Features

Goal:
Improve within-exercise error classification by preserving
temporal information and left/right biomechanical asymmetry.

Experiments:
    1. Global 112 features
    2. Temporal features
    3. Temporal + asymmetry features

Evaluation:
    Subject-independent
    Same train/test subjects as previous stages
"""

from pathlib import Path
import json
import warnings

import joblib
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

DATASET_ROOT = PROJECT_ROOT / "dataset" / "dataset"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "stage4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_PATH = OUTPUT_DIR / "temporal_features.csv"
RESULTS_PATH = OUTPUT_DIR / "stage4_results.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Number of temporal windows.
N_WINDOWS = 4

# Small value for safe ratios.
EPSILON = 1e-8


# ============================================================
# LABEL INFORMATION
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


LABEL_TO_EXERCISE = {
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


# ============================================================
# SENSOR INFORMATION
# ============================================================

EMG_MUSCLES = [
    "right_rectus_femoris",
    "right_hamstrings",
    "right_tibialis_anterior",
    "right_gastrocnemius",
    "left_rectus_femoris",
    "left_hamstrings",
    "left_tibialis_anterior",
    "left_gastrocnemius",
]


EMG_FEATURE_NAMES = [
    "mean",
    "std",
    "rms",
    "mav",
    "waveform_length",
    "zero_crossings",
]


# ============================================================
# BASIC FEATURES
# ============================================================

def rms(x):
    x = np.asarray(x, dtype=np.float64)

    if x.size == 0:
        return 0.0

    return float(np.sqrt(np.mean(np.square(x))))


def mav(x):
    x = np.asarray(x, dtype=np.float64)

    if x.size == 0:
        return 0.0

    return float(np.mean(np.abs(x)))


def waveform_length(x):
    x = np.asarray(x, dtype=np.float64)

    if len(x) < 2:
        return 0.0

    return float(np.sum(np.abs(np.diff(x))))


def zero_crossings(x):
    x = np.asarray(x, dtype=np.float64)

    if len(x) < 2:
        return 0

    signs = np.sign(x)

    return int(np.sum(signs[1:] != signs[:-1]))


def clean_signal(x):
    """
    Clean NaN/Inf values.

    Empty signals are NOT replaced.
    They are handled as invalid trials.
    """

    x = np.asarray(x, dtype=np.float64)

    if x.size == 0:
        return x

    if not np.all(np.isfinite(x)):

        warnings.warn(
            "Non-finite values detected; replacing them."
        )

        x = np.nan_to_num(
            x,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    return x


# ============================================================
# SIGNAL VALIDATION
# ============================================================

def validate_trial(emg, imu):
    """
    Validate raw sensor arrays.

    Expected:
        EMG = (8, N)
        IMU = (48, N)
    """

    if emg.ndim != 2:
        raise ValueError(
            f"Invalid EMG dimensions: {emg.shape}"
        )

    if imu.ndim != 2:
        raise ValueError(
            f"Invalid IMU dimensions: {imu.shape}"
        )

    if emg.shape[0] != 8:
        raise ValueError(
            f"Expected 8 EMG channels, got {emg.shape}"
        )

    if imu.shape[0] != 48:
        raise ValueError(
            f"Expected 48 IMU channels, got {imu.shape}"
        )

    if emg.shape[1] == 0:
        raise ValueError(
            f"Empty EMG recording: shape {emg.shape}"
        )

    if imu.shape[1] == 0:
        raise ValueError(
            f"Empty IMU recording: shape {imu.shape}"
        )


# ============================================================
# WINDOWING
# ============================================================

def split_into_windows(signal, n_windows=4):
    """
    Split a signal into equal temporal windows.

    Example:

        N = 1000

        window 0 -> samples 0:250
        window 1 -> 250:500
        window 2 -> 500:750
        window 3 -> 750:1000

    No padding or interpolation is performed.
    """

    n_samples = signal.shape[-1]

    if n_samples < n_windows:
        raise ValueError(
            f"Signal too short for {n_windows} windows: "
            f"{n_samples} samples"
        )

    boundaries = np.linspace(
        0,
        n_samples,
        n_windows + 1,
        dtype=int,
    )

    windows = []

    for i in range(n_windows):

        start = boundaries[i]
        end = boundaries[i + 1]

        window = signal[..., start:end]

        if window.shape[-1] == 0:
            raise ValueError(
                f"Empty temporal window {i}"
            )

        windows.append(window)

    return windows


# ============================================================
# EMG TEMPORAL FEATURES
# ============================================================

def extract_emg_window_features(emg_window):
    """
    Extract 6 features from each EMG channel
    for one temporal window.
    """

    features = {}

    for channel_idx, muscle in enumerate(EMG_MUSCLES):

        signal = emg_window[channel_idx]

        features[f"{muscle}_mean"] = float(
            np.mean(signal)
        )

        features[f"{muscle}_std"] = float(
            np.std(signal)
        )

        features[f"{muscle}_rms"] = rms(signal)

        features[f"{muscle}_mav"] = mav(signal)

        features[f"{muscle}_waveform_length"] = (
            waveform_length(signal)
        )

        features[f"{muscle}_zero_crossings"] = (
            zero_crossings(signal)
        )

    return features


# ============================================================
# IMU TEMPORAL FEATURES
# ============================================================

def extract_imu_window_features(imu_window):
    """
    Extract 8 aggregate features per IMU sensor.

    48 channels:
        8 sensors × 6 channels

    Each sensor:
        0-2 = acceleration XYZ
        3-5 = gyroscope XYZ
    """

    features = {}

    for sensor_idx in range(8):

        start = sensor_idx * 6

        acceleration = imu_window[
            start:start + 3
        ]

        gyroscope = imu_window[
            start + 3:start + 6
        ]

        acc_flat = acceleration.reshape(-1)
        gyro_flat = gyroscope.reshape(-1)

        acc_magnitude = np.sqrt(
            np.sum(
                np.square(acceleration),
                axis=0,
            )
        )

        gyro_magnitude = np.sqrt(
            np.sum(
                np.square(gyroscope),
                axis=0,
            )
        )

        prefix = f"imu_sensor_{sensor_idx + 1}"

        features[
            f"{prefix}_acceleration_mean"
        ] = float(np.mean(acc_flat))

        features[
            f"{prefix}_acceleration_std"
        ] = float(np.std(acc_flat))

        features[
            f"{prefix}_acceleration_rms"
        ] = rms(acc_flat)

        features[
            f"{prefix}_acceleration_magnitude_rms"
        ] = rms(acc_magnitude)

        features[
            f"{prefix}_gyroscope_mean"
        ] = float(np.mean(gyro_flat))

        features[
            f"{prefix}_gyroscope_std"
        ] = float(np.std(gyro_flat))

        features[
            f"{prefix}_gyroscope_rms"
        ] = rms(gyro_flat)

        features[
            f"{prefix}_gyroscope_magnitude_rms"
        ] = rms(gyro_magnitude)

    return features


# ============================================================
# BILATERAL ASYMMETRY
# ============================================================

def safe_ratio(right, left):
    """
    Stable right/left ratio.
    """

    denominator = abs(right) + abs(left) + EPSILON

    return float(
        abs(right - left) / denominator
    )


def extract_emg_asymmetry(
    emg_window,
    window_idx,
):
    """
    Calculate bilateral EMG asymmetry.

    For each muscle pair:

        right_rectus_femoris
        left_rectus_femoris

    etc.

    We calculate:

        absolute difference
        normalized asymmetry
    """

    features = {}

    muscle_pairs = [
        ("rectus_femoris", 0, 4),
        ("hamstrings", 1, 5),
        ("tibialis_anterior", 2, 6),
        ("gastrocnemius", 3, 7),
    ]

    for muscle_name, right_idx, left_idx in muscle_pairs:

        right = emg_window[right_idx]
        left = emg_window[left_idx]

        right_rms = rms(right)
        left_rms = rms(left)

        right_mav = mav(right)
        left_mav = mav(left)

        prefix = (
            f"window_{window_idx + 1}"
            f"_emg_{muscle_name}"
        )

        features[
            f"{prefix}_rms_difference"
        ] = abs(right_rms - left_rms)

        features[
            f"{prefix}_rms_asymmetry"
        ] = safe_ratio(
            right_rms,
            left_rms,
        )

        features[
            f"{prefix}_mav_difference"
        ] = abs(right_mav - left_mav)

        features[
            f"{prefix}_mav_asymmetry"
        ] = safe_ratio(
            right_mav,
            left_mav,
        )

    return features


# ============================================================
# COMPLETE TEMPORAL FEATURE EXTRACTION
# ============================================================

def extract_temporal_features(
    emg,
    imu,
    n_windows=4,
):
    """
    Extract temporal + bilateral features.

    Per window:
        48 EMG features
        64 IMU features
        16 EMG asymmetry features

    Total per window:

        48 + 64 + 16 = 128

    With 4 windows:

        128 × 4 = 512

    """

    emg = clean_signal(emg)
    imu = clean_signal(imu)

    validate_trial(emg, imu)

    emg_windows = split_into_windows(
        emg,
        n_windows,
    )

    imu_windows = split_into_windows(
        imu,
        n_windows,
    )

    features = {}

    for window_idx in range(n_windows):

        prefix = f"window_{window_idx + 1}"

        # ----------------------------------------------------
        # EMG
        # ----------------------------------------------------

        emg_features = extract_emg_window_features(
            emg_windows[window_idx]
        )

        for name, value in emg_features.items():

            features[
                f"{prefix}_{name}"
            ] = value

        # ----------------------------------------------------
        # IMU
        # ----------------------------------------------------

        imu_features = extract_imu_window_features(
            imu_windows[window_idx]
        )

        for name, value in imu_features.items():

            features[
                f"{prefix}_{name}"
            ] = value

        # ----------------------------------------------------
        # Bilateral asymmetry
        # ----------------------------------------------------

        asymmetry_features = extract_emg_asymmetry(
            emg_windows[window_idx],
            window_idx,
        )

        features.update(
            asymmetry_features
        )

    return features


# ============================================================
# DISCOVER TRIALS
# ============================================================

def discover_trials():

    if not DATASET_ROOT.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET_ROOT}"
        )

    trials = []

    subject_dirs = sorted(
        DATASET_ROOT.glob("Subject_*"),
        key=lambda p: int(
            p.name.split("_")[1]
        ),
    )

    for subject_dir in subject_dirs:

        subject_id = int(
            subject_dir.name.split("_")[1]
        )

        for label_dir in sorted(
            subject_dir.iterdir(),
            key=lambda p: (
                int(p.name)
                if p.name.isdigit()
                else 999
            ),
        ):

            if not label_dir.is_dir():
                continue

            if not label_dir.name.isdigit():
                continue

            label = int(label_dir.name)

            if label not in LABEL_NAMES:
                continue

            for trial_dir in sorted(
                label_dir.glob("Trial_*"),
                key=lambda p: int(
                    p.name.split("_")[1]
                ),
            ):

                emg_path = trial_dir / "emg.npy"
                imu_path = trial_dir / "imu.npy"

                if not emg_path.exists():
                    continue

                if not imu_path.exists():
                    continue

                trials.append(
                    {
                        "subject_id": subject_id,
                        "label": label,
                        "trial_name": trial_dir.name,
                        "trial_path": str(trial_dir),
                        "emg_path": str(emg_path),
                        "imu_path": str(imu_path),
                    }
                )

    return trials


# ============================================================
# BUILD FEATURE MATRIX
# ============================================================

def build_feature_matrix(trials):

    print("=" * 80)
    print("STAGE 4 FEATURE EXTRACTION")
    print("=" * 80)

    rows = []
    invalid_trials = []

    total = len(trials)

    for i, trial in enumerate(
        trials,
        start=1,
    ):

        try:

            emg = np.load(
                trial["emg_path"]
            )

            imu = np.load(
                trial["imu_path"]
            )

            features = extract_temporal_features(
                emg,
                imu,
                N_WINDOWS,
            )

            row = {
                "subject_id": trial["subject_id"],
                "label": trial["label"],
                "trial_name": trial["trial_name"],
                "trial_path": trial["trial_path"],
            }

            row.update(features)

            rows.append(row)

        except Exception as exc:

            print(
                "\nSKIPPING INVALID TRIAL:"
            )

            print(
                f"  {trial['trial_path']}"
            )

            print(
                f"  Reason: {exc}"
            )

            invalid_trials.append(
                {
                    "subject_id": trial["subject_id"],
                    "label": trial["label"],
                    "trial_name": trial["trial_name"],
                    "trial_path": trial["trial_path"],
                    "error": str(exc),
                }
            )

        if (
            i % 100 == 0
            or i == total
        ):

            print(
                f"Processed {i}/{total} "
                f"({100 * i / total:.1f}%)"
            )

    df = pd.DataFrame(rows)

    if df.empty:

        raise RuntimeError(
            "No valid feature rows."
        )

    metadata_columns = [
        "subject_id",
        "label",
        "trial_name",
        "trial_path",
    ]

    feature_columns = [
        c
        for c in df.columns
        if c not in metadata_columns
    ]

    print("\n" + "=" * 80)
    print("FEATURE MATRIX")
    print("=" * 80)

    print(
        f"\nSamples:  {len(df)}"
    )

    print(
        f"Features: {len(feature_columns)}"
    )

    print(
        f"NaNs:     {int(df[feature_columns].isna().sum().sum())}"
    )

    print(
        f"Infs:     {int(np.isinf(df[feature_columns].values).sum())}"
    )

    return (
        df,
        feature_columns,
        invalid_trials,
    )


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

    groups = df["subject_id"].values

    train_idx, test_idx = next(
        splitter.split(
            np.zeros(len(df)),
            df["label"].values,
            groups=groups,
        )
    )

    train_df = df.iloc[
        train_idx
    ].copy()

    test_df = df.iloc[
        test_idx
    ].copy()

    train_subjects = sorted(
        train_df["subject_id"].unique()
    )

    test_subjects = sorted(
        test_df["subject_id"].unique()
    )

    overlap = (
        set(train_subjects)
        &
        set(test_subjects)
    )

    if overlap:

        raise RuntimeError(
            f"Subject leakage: {overlap}"
        )

    print(
        f"\nTrain trials: {len(train_df)}"
    )

    print(
        f"Test trials:  {len(test_df)}"
    )

    print(
        f"Train subjects: {train_subjects}"
    )

    print(
        f"Test subjects:  {test_subjects}"
    )

    return train_df, test_df


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

def train_model(X_train, y_train):

    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )

    class_weights = dict(
        zip(classes, weights)
    )

    model = RandomForestClassifier(
        n_estimators=500,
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
# EVALUATION
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test,
    experiment_name,
    labels=None,
    target_names=None,
):

    if labels is None:
        labels = list(LABEL_NAMES.keys())

    if target_names is None:
        target_names = [
            LABEL_NAMES[label]
            for label in labels
        ]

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
    print(experiment_name)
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

    print(
        classification_report(
            y_test,
            predictions,
            labels=labels,
            target_names=target_names,
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    return {
        "experiment": experiment_name,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "confusion_matrix": cm.tolist(),
        "classification_report":
            classification_report(
                y_test,
                predictions,
                labels=labels,
                target_names=target_names,
                output_dict=True,
                zero_division=0,
            ),
    }


# ============================================================
# HIERARCHICAL EVALUATION
# ============================================================

def evaluate_hierarchical(
    train_df,
    test_df,
    feature_columns,
):

    print("\n" + "=" * 80)
    print("HIERARCHICAL TEMPORAL CLASSIFICATION")
    print("=" * 80)

    results = []

    # --------------------------------------------------------
    # Exercise classifier
    # --------------------------------------------------------

    exercise_train = train_df[
        "label"
    ].map(
        {
            0: 0,
            1: 0,
            2: 0,
            3: 1,
            4: 1,
            5: 1,
            6: 2,
            7: 2,
            8: 2,
        }
    )

    exercise_test = test_df[
        "label"
    ].map(
        {
            0: 0,
            1: 0,
            2: 0,
            3: 1,
            4: 1,
            5: 1,
            6: 2,
            7: 2,
            8: 2,
        }
    )

    X_train = train_df[
        feature_columns
    ].values

    X_test = test_df[
        feature_columns
    ].values

    print("\nTraining exercise classifier...")

    exercise_model = train_model(
        X_train,
        exercise_train.values,
    )

    exercise_pred = exercise_model.predict(
        X_test
    )

    exercise_accuracy = accuracy_score(
        exercise_test,
        exercise_pred,
    )

    exercise_f1 = f1_score(
        exercise_test,
        exercise_pred,
        average="macro",
        zero_division=0,
    )

    print(
        f"\nExercise Accuracy: {exercise_accuracy:.4f}"
    )

    print(
        f"Exercise Macro F1: {exercise_f1:.4f}"
    )

    results.append(
        {
            "experiment": "Exercise Classification",
            "accuracy": float(
                exercise_accuracy
            ),
            "macro_f1": float(
                exercise_f1
            ),
        }
    )

    # --------------------------------------------------------
    # Within-exercise classifiers
    # --------------------------------------------------------

    exercise_groups = {
        "squat": [0, 1, 2],
        "leg_extension": [3, 4, 5],
        "walking": [6, 7, 8],
    }

    for exercise, labels in exercise_groups.items():

        train_subset = train_df[
            train_df["label"].isin(labels)
        ]

        test_subset = test_df[
            test_df["label"].isin(labels)
        ]

        print("\n" + "-" * 80)

        print(
            f"{exercise.upper()} TEMPORAL CLASSIFIER"
        )

        print("-" * 80)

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

        model = train_model(
            X_train,
            y_train,
        )

        result = evaluate_model(
            model,
            X_test,
            y_test,
            f"{exercise.title()} Error Classification",
            labels=labels,
            target_names=[
                LABEL_NAMES[label]
                for label in labels
            ],
        )

        results.append(
            result
        )

    return results


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    model,
    feature_columns,
):

    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance":
                model.feature_importances_,
        }
    )

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False,
    )

    path = OUTPUT_DIR / (
        "temporal_feature_importance.csv"
    )

    importance_df.to_csv(
        path,
        index=False,
    )

    print(
        f"\nFeature importance saved to:\n{path}"
    )

    print(
        "\nTop 30 temporal features:"
    )

    print(
        importance_df.head(30).to_string(
            index=False
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("KNEE-PAD STAGE 4")
    print("TEMPORAL + BILATERAL FEATURES")
    print("=" * 80)

    print(
        f"\nRandom state: {RANDOM_STATE}"
    )

    print(
        f"Temporal windows: {N_WINDOWS}"
    )

    # --------------------------------------------------------
    # 1. Discover
    # --------------------------------------------------------

    trials = discover_trials()

    print(
        f"\nTrials discovered: {len(trials)}"
    )

    # --------------------------------------------------------
    # 2. Feature extraction
    # --------------------------------------------------------

    (
        df,
        feature_columns,
        invalid_trials,
    ) = build_feature_matrix(
        trials
    )

    # --------------------------------------------------------
    # 3. Save features
    # --------------------------------------------------------

    df.to_csv(
        FEATURES_PATH,
        index=False,
    )

    print(
        f"\nFeatures saved to:\n{FEATURES_PATH}"
    )

    # --------------------------------------------------------
    # 4. Split
    # --------------------------------------------------------

    train_df, test_df = (
        subject_independent_split(df)
    )

    # --------------------------------------------------------
    # 5. Train flat model
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("FLAT 9-CLASS TEMPORAL MODEL")
    print("=" * 80)

    X_train = train_df[
        feature_columns
    ].values

    y_train = train_df[
        "label"
    ].values

    X_test = test_df[
        feature_columns
    ].values

    y_test = test_df[
        "label"
    ].values

    flat_model = train_model(
        X_train,
        y_train,
    )

    flat_result = evaluate_model(
        flat_model,
        X_test,
        y_test,
        "FLAT 9-CLASS TEMPORAL MODEL",
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    save_feature_importance(
        flat_model,
        feature_columns,
    )

    # --------------------------------------------------------
    # 6. Hierarchical
    # --------------------------------------------------------

    hierarchical_results = (
        evaluate_hierarchical(
            train_df,
            test_df,
            feature_columns,
        )
    )

    # --------------------------------------------------------
    # 7. Results
    # --------------------------------------------------------

    results = {
        "configuration": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "n_windows": N_WINDOWS,
            "features": len(feature_columns),
        },

        "dataset": {
            "discovered_trials": len(trials),
            "valid_trials": len(df),
            "invalid_trials": len(
                invalid_trials
            ),
            "subjects": int(
                df["subject_id"].nunique()
            ),
            "train_trials": len(
                train_df
            ),
            "test_trials": len(
                test_df
            ),
            "train_subjects": sorted(
                train_df[
                    "subject_id"
                ].unique().tolist()
            ),
            "test_subjects": sorted(
                test_df[
                    "subject_id"
                ].unique().tolist()
            ),
        },

        "flat_model": flat_result,

        "hierarchical": hierarchical_results,
    }

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("STAGE 4 SUMMARY")
    print("=" * 80)

    print(
        "\nFlat temporal model:"
    )

    print(
        f"Accuracy:   "
        f"{flat_result['accuracy']:.4f}"
    )

    print(
        f"Macro F1:   "
        f"{flat_result['macro_f1']:.4f}"
    )

    print(
        f"Weighted F1:"
        f" {flat_result['weighted_f1']:.4f}"
    )

    print("\nHierarchical:")

    for result in hierarchical_results:

        print(
            f"{result['experiment']:<35}"
            f" Accuracy={result['accuracy']:.4f}"
            f" Macro F1={result['macro_f1']:.4f}"
        )

    print(
        f"\nResults saved to:\n{RESULTS_PATH}"
    )

    print("\n" + "=" * 80)
    print("STAGE 4 COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
