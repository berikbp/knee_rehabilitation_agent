"""
KNEE-PAD
Subject-Independent Random Forest Baseline

Dataset structure:

dataset/
└── dataset/
    ├── Subject_1/
    │   ├── 0/
    │   │   ├── Trial_1/
    │   │   │   ├── emg.npy
    │   │   │   └── imu.npy
    │   │   └── ...
    │   └── ...
    ├── Subject_2/
    └── ...

Labels:
0 = Correct Squat
1 = Wrong Squat - Weight Transfer
2 = Wrong Squat - Injured Leg Forward
3 = Correct Seated Leg Extension
4 = Wrong Leg Extension - Incomplete ROM
5 = Wrong Leg Extension - Leg Lifted
6 = Correct Walking
7 = Wrong Walking - Knee Not Fully Extended
8 = Wrong Walking - Hip Abduction

Goal:
Train a subject-independent Random Forest classifier.

Important data-quality behavior:
- Empty EMG/IMU recordings are rejected.
- Invalid channel dimensions are rejected.
- Non-finite values (NaN/Inf) are rejected.
- Invalid trials are NOT imputed with zeros.
- Rejected trials are recorded in the results JSON.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_ROOT = PROJECT_ROOT / "dataset" / "dataset"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_PATH = OUTPUT_DIR / "random_forest_baseline.joblib"
FEATURES_PATH = OUTPUT_DIR / "features_112.csv"
RESULTS_PATH = OUTPUT_DIR / "baseline_results.json"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "confusion_matrix.csv"
FEATURE_IMPORTANCE_PATH = OUTPUT_DIR / "feature_importance.csv"
INVALID_TRIALS_PATH = OUTPUT_DIR / "invalid_trials.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20

EXPECTED_TRIALS = 2086
EXPECTED_SUBJECTS = 31
EXPECTED_FEATURES = 112

EXPECTED_EMG_CHANNELS = 8
EXPECTED_IMU_CHANNELS = 48


# ============================================================
# LABEL INFORMATION
# ============================================================

LABEL_INFO = {
    0: {
        "exercise": "squat",
        "execution": "correct",
        "error": None,
    },
    1: {
        "exercise": "squat",
        "execution": "wrong",
        "error": "weight_transfer_to_healthy_leg",
    },
    2: {
        "exercise": "squat",
        "execution": "wrong",
        "error": "injured_leg_placed_in_front",
    },
    3: {
        "exercise": "seated_leg_extension",
        "execution": "correct",
        "error": None,
    },
    4: {
        "exercise": "seated_leg_extension",
        "execution": "wrong",
        "error": "incomplete_range_of_motion",
    },
    5: {
        "exercise": "seated_leg_extension",
        "execution": "wrong",
        "error": "leg_lifted_from_chair",
    },
    6: {
        "exercise": "walking",
        "execution": "correct",
        "error": None,
    },
    7: {
        "exercise": "walking",
        "execution": "wrong",
        "error": "injured_knee_not_fully_extended",
    },
    8: {
        "exercise": "walking",
        "execution": "wrong",
        "error": "hip_abduction",
    },
}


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


IMU_FEATURE_NAMES = [
    "acceleration_mean",
    "acceleration_std",
    "acceleration_rms",
    "acceleration_magnitude_rms",
    "gyroscope_mean",
    "gyroscope_std",
    "gyroscope_rms",
    "gyroscope_magnitude_rms",
]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def rms(x):
    """Root mean square."""

    x = np.asarray(x, dtype=np.float64)

    if x.size == 0:
        raise ValueError("Cannot calculate RMS of an empty signal.")

    return float(np.sqrt(np.mean(np.square(x))))


def mav(x):
    """Mean absolute value."""

    x = np.asarray(x, dtype=np.float64)

    if x.size == 0:
        raise ValueError("Cannot calculate MAV of an empty signal.")

    return float(np.mean(np.abs(x)))


def waveform_length(x):
    """
    Waveform length:

        sum(abs(x[t] - x[t-1]))
    """

    x = np.asarray(x, dtype=np.float64)

    if x.size == 0:
        raise ValueError(
            "Cannot calculate waveform length of an empty signal."
        )

    if len(x) < 2:
        return 0.0

    return float(np.sum(np.abs(np.diff(x))))


def zero_crossings(x):
    """
    Count sign changes.
    """

    x = np.asarray(x, dtype=np.float64)

    if x.size == 0:
        raise ValueError(
            "Cannot calculate zero crossings of an empty signal."
        )

    if len(x) < 2:
        return 0

    signs = np.sign(x)

    return int(np.sum(signs[1:] != signs[:-1]))


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_trial_arrays(emg, imu):
    """
    Validate raw EMG and IMU arrays before feature extraction.

    Returns:
        (True, None)
        or
        (False, reason)

    We deliberately reject invalid trials instead of imputing
    missing signals with zeros.
    """

    # --------------------------------------------------------
    # EMG dimensionality
    # --------------------------------------------------------

    if emg.ndim != 2:
        return (
            False,
            f"EMG must be 2D, got shape {emg.shape}",
        )

    # --------------------------------------------------------
    # IMU dimensionality
    # --------------------------------------------------------

    if imu.ndim != 2:
        return (
            False,
            f"IMU must be 2D, got shape {imu.shape}",
        )

    # --------------------------------------------------------
    # Channel counts
    # --------------------------------------------------------

    if emg.shape[0] != EXPECTED_EMG_CHANNELS:
        return (
            False,
            (
                f"EMG expected "
                f"{EXPECTED_EMG_CHANNELS} channels, "
                f"got shape {emg.shape}"
            ),
        )

    if imu.shape[0] != EXPECTED_IMU_CHANNELS:
        return (
            False,
            (
                f"IMU expected "
                f"{EXPECTED_IMU_CHANNELS} channels, "
                f"got shape {imu.shape}"
            ),
        )

    # --------------------------------------------------------
    # Empty recordings
    # --------------------------------------------------------

    if emg.shape[1] == 0:
        return (
            False,
            f"Empty EMG recording: shape {emg.shape}",
        )

    if imu.shape[1] == 0:
        return (
            False,
            f"Empty IMU recording: shape {imu.shape}",
        )

    if emg.size == 0:
        return (
            False,
            "EMG contains zero elements.",
        )

    if imu.size == 0:
        return (
            False,
            "IMU contains zero elements.",
        )

    # --------------------------------------------------------
    # Non-finite values
    # --------------------------------------------------------

    if not np.isfinite(emg).all():
        return (
            False,
            "EMG contains NaN or Inf values.",
        )

    if not np.isfinite(imu).all():
        return (
            False,
            "IMU contains NaN or Inf values.",
        )

    return True, None


# ============================================================
# EMG FEATURES
# ============================================================

def extract_emg_features(emg):
    """
    Extract 6 features from each of 8 EMG channels.

    Expected shape:
        (8, N)

    Returns:
        dict with 48 features.
    """

    emg = np.asarray(emg, dtype=np.float64)

    if emg.ndim != 2:
        raise ValueError(
            f"Expected 2D EMG array, got {emg.shape}"
        )

    if emg.shape[0] != EXPECTED_EMG_CHANNELS:
        raise ValueError(
            f"Expected 8 EMG channels, got {emg.shape}"
        )

    if emg.shape[1] == 0:
        raise ValueError(
            f"EMG recording is empty: {emg.shape}"
        )

    features = {}

    for channel_idx, muscle in enumerate(EMG_MUSCLES):

        signal = emg[channel_idx]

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
# IMU FEATURES
# ============================================================

def extract_imu_features(imu):
    """
    Extract 64 features from 48 IMU channels.

    Expected shape:
        (48, N)

    8 sensors × 6 channels.

    For every sensor:

        channels 0-2 -> accelerometer XYZ
        channels 3-5 -> gyroscope XYZ

    8 aggregate features per sensor.
    """

    imu = np.asarray(imu, dtype=np.float64)

    if imu.ndim != 2:
        raise ValueError(
            f"Expected 2D IMU array, got {imu.shape}"
        )

    if imu.shape[0] != EXPECTED_IMU_CHANNELS:
        raise ValueError(
            f"Expected 48 IMU channels, got {imu.shape}"
        )

    if imu.shape[1] == 0:
        raise ValueError(
            f"IMU recording is empty: {imu.shape}"
        )

    features = {}

    for sensor_idx in range(8):

        start = sensor_idx * 6

        acceleration = imu[start:start + 3]

        gyroscope = imu[start + 3:start + 6]

        # Flatten XYZ channels together.

        acc_flat = acceleration.reshape(-1)

        gyro_flat = gyroscope.reshape(-1)

        # Magnitude over time.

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
        ] = float(
            np.mean(acc_flat)
        )

        features[
            f"{prefix}_acceleration_std"
        ] = float(
            np.std(acc_flat)
        )

        features[
            f"{prefix}_acceleration_rms"
        ] = rms(acc_flat)

        features[
            f"{prefix}_acceleration_magnitude_rms"
        ] = rms(acc_magnitude)

        features[
            f"{prefix}_gyroscope_mean"
        ] = float(
            np.mean(gyro_flat)
        )

        features[
            f"{prefix}_gyroscope_std"
        ] = float(
            np.std(gyro_flat)
        )

        features[
            f"{prefix}_gyroscope_rms"
        ] = rms(gyro_flat)

        features[
            f"{prefix}_gyroscope_magnitude_rms"
        ] = rms(gyro_magnitude)

    return features


# ============================================================
# COMPLETE FEATURE EXTRACTION
# ============================================================

def extract_features(emg, imu):
    """
    Extract all 112 features.

    48 EMG
    +
    64 IMU
    =
    112 features.
    """

    valid, reason = validate_trial_arrays(
        emg,
        imu,
    )

    if not valid:
        raise ValueError(reason)

    features = {}

    features.update(
        extract_emg_features(emg)
    )

    features.update(
        extract_imu_features(imu)
    )

    if len(features) != EXPECTED_FEATURES:
        raise RuntimeError(
            f"Expected exactly {EXPECTED_FEATURES} features, "
            f"got {len(features)}"
        )

    return features


# ============================================================
# DATASET DISCOVERY
# ============================================================

def discover_trials():
    """
    Find every trial containing both EMG and IMU files.

    Note:
        File existence alone does NOT mean that a trial is valid.
        Raw array validation happens during feature extraction.
    """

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

    print("=" * 80)
    print("DATASET DISCOVERY")
    print("=" * 80)

    print("\nDataset root:")
    print(DATASET_ROOT)

    print(
        f"\nSubjects found: {len(subject_dirs)}"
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
                else 999999
            ),
        ):

            if not label_dir.is_dir():
                continue

            try:
                label = int(label_dir.name)
            except ValueError:
                continue

            if label not in LABEL_INFO:
                print(
                    f"WARNING: Unknown label {label} "
                    f"in {label_dir}"
                )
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

    print(
        f"Trials with EMG + IMU files: {len(trials)}"
    )

    return trials


# ============================================================
# FEATURE MATRIX CONSTRUCTION
# ============================================================

def build_feature_matrix(trials):
    """
    Load every trial and create the feature dataframe.

    Invalid trials are skipped and recorded.

    Returns:
        df
        feature_columns
        invalid_trials
    """

    print("\n" + "=" * 80)
    print("FEATURE EXTRACTION")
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
                trial["emg_path"],
                allow_pickle=False,
            )

            imu = np.load(
                trial["imu_path"],
                allow_pickle=False,
            )

            # Explicit validation before feature extraction.

            valid, reason = validate_trial_arrays(
                emg,
                imu,
            )

            if not valid:

                invalid_trials.append(
                    {
                        "subject_id": trial["subject_id"],
                        "label": trial["label"],
                        "trial_name": trial["trial_name"],
                        "trial_path": trial["trial_path"],
                        "reason": reason,
                    }
                )

                print(
                    f"\nSKIPPING INVALID TRIAL:"
                    f"\n  {trial['trial_path']}"
                    f"\n  Reason: {reason}"
                )

                continue

            features = extract_features(
                emg,
                imu,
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

            invalid_trials.append(
                {
                    "subject_id": trial["subject_id"],
                    "label": trial["label"],
                    "trial_name": trial["trial_name"],
                    "trial_path": trial["trial_path"],
                    "reason": str(exc),
                }
            )

            print(
                f"\nFAILED TRIAL:"
                f"\n  {trial['trial_path']}"
                f"\n  Reason: {exc}"
            )

        if i % 100 == 0 or i == total:

            print(
                f"Processed {i}/{total} trials "
                f"({100 * i / total:.1f}%)"
            )

    if invalid_trials:

        invalid_df = pd.DataFrame(
            invalid_trials
        )

        invalid_df.to_csv(
            INVALID_TRIALS_PATH,
            index=False,
        )

        print(
            f"\nInvalid trials: "
            f"{len(invalid_trials)}"
        )

        print(
            f"Invalid-trial report saved to:"
            f"\n{INVALID_TRIALS_PATH}"
        )

    else:

        print("\nNo invalid trials found.")

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError(
            "No valid feature rows were created."
        )

    metadata_columns = [
        "subject_id",
        "label",
        "trial_name",
        "trial_path",
    ]

    feature_columns = [
        column
        for column in df.columns
        if column not in metadata_columns
    ]

    print("\nFeature matrix:")
    print(f"Samples:  {len(df)}")
    print(f"Features: {len(feature_columns)}")

    if len(feature_columns) != EXPECTED_FEATURES:

        raise RuntimeError(
            f"Expected {EXPECTED_FEATURES} features, "
            f"got {len(feature_columns)}"
        )

    # --------------------------------------------------------
    # Final feature-quality validation
    # --------------------------------------------------------

    X = df[feature_columns]

    nan_count = int(
        X.isna().sum().sum()
    )

    inf_count = int(
        np.isinf(X.to_numpy()).sum()
    )

    print(
        f"\nFeature quality:"
        f"\nNaNs: {nan_count}"
        f"\nInfs: {inf_count}"
    )

    if nan_count > 0:

        bad_columns = (
            X.columns[
                X.isna().any()
            ].tolist()
        )

        raise RuntimeError(
            "NaNs detected in feature matrix. "
            f"Columns: {bad_columns}"
        )

    if inf_count > 0:

        raise RuntimeError(
            "Inf values detected in feature matrix."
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
    """
    Split by subject.

    A subject can NEVER appear in both train and test.

    This prevents subject-level data leakage.
    """

    print("\n" + "=" * 80)
    print("SUBJECT-INDEPENDENT SPLIT")
    print("=" * 80)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    X_dummy = np.zeros(
        len(df)
    )

    groups = df[
        "subject_id"
    ].values

    train_idx, test_idx = next(
        splitter.split(
            X_dummy,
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
        train_df[
            "subject_id"
        ].unique()
    )

    test_subjects = sorted(
        test_df[
            "subject_id"
        ].unique()
    )

    overlap = (
        set(train_subjects)
        &
        set(test_subjects)
    )

    if overlap:

        raise RuntimeError(
            "DATA LEAKAGE! Subjects appear "
            f"in both sets: {overlap}"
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

    print(
        "\nTrain label distribution:"
    )

    print(
        train_df[
            "label"
        ]
        .value_counts()
        .sort_index()
    )

    print(
        "\nTest label distribution:"
    )

    print(
        test_df[
            "label"
        ]
        .value_counts()
        .sort_index()
    )

    # --------------------------------------------------------
    # Check that every class exists in training.
    # --------------------------------------------------------

    missing_train_classes = (
        set(LABEL_NAMES.keys())
        -
        set(
            train_df["label"].unique()
        )
    )

    if missing_train_classes:

        raise RuntimeError(
            "The training split is missing classes: "
            f"{sorted(missing_train_classes)}"
        )

    return (
        train_df,
        test_df,
    )


# ============================================================
# MODEL TRAINING
# ============================================================

def train_random_forest(
    X_train,
    y_train,
):
    """
    Train class-balanced Random Forest.
    """

    print("\n" + "=" * 80)
    print("TRAINING RANDOM FOREST")
    print("=" * 80)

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

    print("\nClass weights:")

    for cls, weight in class_weights.items():

        print(
            f"{cls}: {weight:.4f}"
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

    print("\nFitting model...")

    model.fit(
        X_train,
        y_train,
    )

    print(
        "Training complete."
    )

    return model


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test,
):
    """
    Evaluate the classifier.
    """

    print("\n" + "=" * 80)
    print("MODEL EVALUATION")
    print("=" * 80)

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

    print(
        "\nClassification Report:"
    )
    print()

    label_ids = list(
        LABEL_NAMES.keys()
    )

    target_names = [
        LABEL_NAMES[i]
        for i in label_ids
    ]

    report_text = classification_report(
        y_test,
        predictions,
        labels=label_ids,
        target_names=target_names,
        zero_division=0,
    )

    print(
        report_text
    )

    report_dict = classification_report(
        y_test,
        predictions,
        labels=label_ids,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=label_ids,
    )

    cm_df = pd.DataFrame(
        cm,
        index=target_names,
        columns=target_names,
    )

    cm_df.to_csv(
        CONFUSION_MATRIX_PATH
    )

    print(
        f"Confusion matrix saved to:"
        f"\n{CONFUSION_MATRIX_PATH}"
    )

    return {
        "accuracy": float(
            accuracy
        ),
        "macro_f1": float(
            macro_f1
        ),
        "weighted_f1": float(
            weighted_f1
        ),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    model,
    feature_columns,
):
    """
    Save Random Forest feature importance.
    """

    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": (
                model.feature_importances_
            ),
        }
    )

    importance_df = (
        importance_df.sort_values(
            "importance",
            ascending=False,
        )
    )

    importance_df.to_csv(
        FEATURE_IMPORTANCE_PATH,
        index=False,
    )

    print(
        f"\nFeature importance saved to:"
        f"\n{FEATURE_IMPORTANCE_PATH}"
    )

    print(
        "\nTop 20 features:"
    )

    print(
        importance_df.head(20).to_string(
            index=False
        )
    )

    return importance_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print(
        "KNEE-PAD SUBJECT-INDEPENDENT "
        "RANDOM FOREST BASELINE"
    )
    print("=" * 80)

    print(
        f"\nRandom state: {RANDOM_STATE}"
    )

    print(
        f"Test size: {TEST_SIZE}"
    )

    # ========================================================
    # 1. Dataset discovery
    # ========================================================

    trials = discover_trials()

    if len(trials) != EXPECTED_TRIALS:

        print(
            "\nNOTE:"
            f"\nExpected approximately "
            f"{EXPECTED_TRIALS} trial directories "
            f"with EMG + IMU files."
            f"\nFound: {len(trials)}"
        )

    # ========================================================
    # 2. Feature extraction
    # ========================================================

    (
        df,
        feature_columns,
        invalid_trials,
    ) = build_feature_matrix(
        trials
    )

    # ========================================================
    # 3. Save feature matrix
    # ========================================================

    df.to_csv(
        FEATURES_PATH,
        index=False,
    )

    print(
        f"\nFeature matrix saved to:"
        f"\n{FEATURES_PATH}"
    )

    # ========================================================
    # 4. Subject-independent split
    # ========================================================

    (
        train_df,
        test_df,
    ) = subject_independent_split(
        df
    )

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

    # Final safety check.

    if not np.isfinite(
        X_train
    ).all():

        raise RuntimeError(
            "Non-finite values detected "
            "in X_train."
        )

    if not np.isfinite(
        X_test
    ).all():

        raise RuntimeError(
            "Non-finite values detected "
            "in X_test."
        )

    # ========================================================
    # 5. Train Random Forest
    # ========================================================

    model = train_random_forest(
        X_train,
        y_train,
    )

    # ========================================================
    # 6. Evaluate
    # ========================================================

    results = evaluate_model(
        model,
        X_test,
        y_test,
    )

    # ========================================================
    # 7. Feature importance
    # ========================================================

    save_feature_importance(
        model,
        feature_columns,
    )

    # ========================================================
    # 8. Save model
    # ========================================================

    artifact = {
        "model": model,
        "feature_columns": feature_columns,
        "label_names": LABEL_NAMES,
        "label_info": LABEL_INFO,
        "random_state": RANDOM_STATE,
        "expected_features": EXPECTED_FEATURES,
        "expected_emg_channels": EXPECTED_EMG_CHANNELS,
        "expected_imu_channels": EXPECTED_IMU_CHANNELS,
    }

    joblib.dump(
        artifact,
        MODEL_PATH,
    )

    print(
        f"\nModel saved to:"
        f"\n{MODEL_PATH}"
    )

    # ========================================================
    # 9. Dataset metadata
    # ========================================================

    results["dataset"] = {
        "discovered_trials": len(trials),
        "valid_trials": len(df),
        "invalid_trials": len(
            invalid_trials
        ),
        "total_features": len(
            feature_columns
        ),
        "total_subjects": int(
            df[
                "subject_id"
            ].nunique()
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
            ]
            .unique()
            .tolist()
        ),
        "test_subjects": sorted(
            test_df[
                "subject_id"
            ]
            .unique()
            .tolist()
        ),
    }

    # ========================================================
    # 10. Data-quality metadata
    # ========================================================

    results["data_quality"] = {
        "nan_features": int(
            df[
                feature_columns
            ]
            .isna()
            .sum()
            .sum()
        ),
        "inf_features": int(
            np.isinf(
                df[
                    feature_columns
                ]
                .to_numpy()
            ).sum()
        ),
        "invalid_trial_reasons": {},
    }

    for invalid in invalid_trials:

        reason = invalid[
            "reason"
        ]

        results[
            "data_quality"
        ][
            "invalid_trial_reasons"
        ][reason] = (
            results[
                "data_quality"
            ][
                "invalid_trial_reasons"
            ].get(
                reason,
                0,
            )
            + 1
        )

    # ========================================================
    # 11. Save results
    # ========================================================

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

    print(
        f"\nResults saved to:"
        f"\n{RESULTS_PATH}"
    )

    # ========================================================
    # 12. Final summary
    # ========================================================

    print("\n" + "=" * 80)
    print("BASELINE COMPLETE")
    print("=" * 80)

    print(
        f"\nDiscovered trials: "
        f"{len(trials)}"
    )

    print(
        f"Valid trials:     "
        f"{len(df)}"
    )

    print(
        f"Invalid trials:   "
        f"{len(invalid_trials)}"
    )

    print(
        f"Features:         "
        f"{len(feature_columns)}"
    )

    print(
        f"Subjects:         "
        f"{df['subject_id'].nunique()}"
    )

    print(
        f"Accuracy:         "
        f"{results['accuracy']:.4f}"
    )

    print(
        f"Macro F1:         "
        f"{results['macro_f1']:.4f}"
    )

    print(
        f"Weighted F1:      "
        f"{results['weighted_f1']:.4f}"
    )

    print(
        "\nData quality:"
    )

    print(
        f"  NaNs:           "
        f"{results['data_quality']['nan_features']}"
    )

    print(
        f"  Infs:           "
        f"{results['data_quality']['inf_features']}"
    )

    print("\nOutputs:")

    print(
        f"  Model:              "
        f"{MODEL_PATH}"
    )

    print(
        f"  Features:           "
        f"{FEATURES_PATH}"
    )

    print(
        f"  Results:            "
        f"{RESULTS_PATH}"
    )

    print(
        f"  Confusion matrix:   "
        f"{CONFUSION_MATRIX_PATH}"
    )

    print(
        f"  Feature importance: "
        f"{FEATURE_IMPORTANCE_PATH}"
    )

    if invalid_trials:

        print(
            f"  Invalid trials:     "
            f"{INVALID_TRIALS_PATH}"
        )


if __name__ == "__main__":
    main()