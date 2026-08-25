import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight


# =============================================================================
# CONFIG
# =============================================================================

RANDOM_STATE = 42
N_SPLITS = 3

BASE_DIR = Path(__file__).resolve().parent

FEATURE_FILE = (
    BASE_DIR
    / "outputs"
    / "stage4"
    / "temporal_features.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "stage5d_feature_ablation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Best parameters discovered in Stage 5B
BEST_PARAMS = {
    "learning_rate": 0.1,
    "max_iter": 150,
    "max_leaf_nodes": 63,
    "max_depth": 8,
    "min_samples_leaf": 30,
    "l2_regularization": 1.0,
}


# =============================================================================
# HEADER
# =============================================================================

print("=" * 80)
print("KNEE-PAD STAGE 5D")
print("FEATURE ABLATION / SENSOR CONTRIBUTION ANALYSIS")
print("=" * 80)

print("\nGoal:")
print("Determine which feature groups actually generalize to unseen subjects.")

print("\nBest Stage 5B model:")
print(BEST_PARAMS)


# =============================================================================
# LOAD DATA
# =============================================================================

print("\n" + "=" * 80)
print("LOADING TEMPORAL FEATURE MATRIX")
print("=" * 80)

df = pd.read_csv(FEATURE_FILE)

print(f"Samples: {len(df)}")
print(f"Columns: {len(df.columns)}")


# =============================================================================
# METADATA
# =============================================================================

LABEL_COL = "label"
SUBJECT_COL = "subject_id"

metadata_cols = {
    LABEL_COL,
    SUBJECT_COL,
    "trial",
    "trial_name",
    "trial_path",
    "exercise",
    "subject",
}

feature_cols = [
    c
    for c in df.columns
    if c not in metadata_cols
]

X = df[feature_cols].copy()
y = df[LABEL_COL].copy()
groups = df[SUBJECT_COL].copy()


# =============================================================================
# CLEAN FEATURES
# =============================================================================

X = X.replace([np.inf, -np.inf], np.nan)

if X.isna().sum().sum() > 0:
    print("\nNaNs detected. Filling with column medians.")
    X = X.fillna(X.median())

print(f"Features: {len(feature_cols)}")
print(f"NaNs: {X.isna().sum().sum()}")
print(f"Infs: {np.isinf(X.to_numpy()).sum()}")


# =============================================================================
# IDENTIFY FEATURE GROUPS
# =============================================================================

print("\n" + "=" * 80)
print("IDENTIFYING FEATURE GROUPS")
print("=" * 80)


# -------------------------------------------------------------------------
# IMU
# -------------------------------------------------------------------------

imu_features = [
    c for c in feature_cols
    if "imu_sensor_" in c
]


# -------------------------------------------------------------------------
# EMG asymmetry / difference
# -------------------------------------------------------------------------

asymmetry_features = [
    c for c in feature_cols
    if "_difference" in c or "_asymmetry" in c
]


# -------------------------------------------------------------------------
# Raw EMG
#
# Everything that is not IMU and not asymmetry.
#
# The raw EMG features are named by muscle, e.g.
# right_rectus_femoris
# left_hamstrings
# etc.
# -------------------------------------------------------------------------

raw_emg_features = [
    c for c in feature_cols
    if c not in imu_features
    and c not in asymmetry_features
]


# -------------------------------------------------------------------------
# Combined EMG
# -------------------------------------------------------------------------

emg_features = raw_emg_features + asymmetry_features


print(f"\nRaw EMG features:       {len(raw_emg_features)}")
print(f"EMG asymmetry features:{len(asymmetry_features)}")
print(f"Total EMG features:    {len(emg_features)}")
print(f"IMU features:          {len(imu_features)}")
print(f"All features:          {len(feature_cols)}")


# =============================================================================
# SANITY CHECK
# =============================================================================

covered = set(raw_emg_features) | set(asymmetry_features) | set(imu_features)

unclassified = [
    c for c in feature_cols
    if c not in covered
]

if unclassified:

    print("\nWARNING: Unclassified features:")
    for c in unclassified[:20]:
        print(" ", c)

    if len(unclassified) > 20:
        print(f" ... and {len(unclassified) - 20} more")

else:

    print("\nAll features successfully assigned to a feature group.")


# =============================================================================
# FEATURE SETS
# =============================================================================

feature_sets = {

    # Raw muscle activation signals
    "raw_emg": raw_emg_features,

    # IMU movement signals
    "imu": imu_features,

    # EMG + left/right asymmetry
    "emg_plus_asymmetry": emg_features,

    # Only asymmetry
    "asymmetry_only": asymmetry_features,

    # Everything
    "all_features": feature_cols,

}


# =============================================================================
# SUBJECT-INDEPENDENT SPLIT
# =============================================================================

print("\n" + "=" * 80)
print("RECREATING SUBJECT-INDEPENDENT SPLIT")
print("=" * 80)

rng = np.random.RandomState(RANDOM_STATE)

subjects = np.sort(groups.unique())

rng.shuffle(subjects)

n_test_subjects = max(
    1,
    round(len(subjects) * 0.2)
)

test_subjects = np.sort(
    subjects[:n_test_subjects]
)

train_subjects = np.sort(
    subjects[n_test_subjects:]
)

train_mask = groups.isin(train_subjects)
test_mask = groups.isin(test_subjects)

y_train = y.loc[train_mask].reset_index(drop=True)
y_test = y.loc[test_mask].reset_index(drop=True)

groups_train = groups.loc[train_mask].reset_index(drop=True)

print(f"\nTrain trials: {train_mask.sum()}")
print(f"Test trials:  {test_mask.sum()}")

print(
    f"Train subjects ({len(train_subjects)}): "
    f"{train_subjects.tolist()}"
)

print(
    f"Test subjects ({len(test_subjects)}): "
    f"{test_subjects.tolist()}"
)


# =============================================================================
# GROUPED CV
# =============================================================================

cv = GroupKFold(
    n_splits=N_SPLITS
)


# =============================================================================
# RUN ABLATION
# =============================================================================

print("\n" + "=" * 80)
print("FEATURE ABLATION")
print("=" * 80)

print(
    "\nEach feature set is evaluated using "
    f"{N_SPLITS}-fold subject-grouped CV."
)

results = []

total_start = time.time()


for set_name, selected_features in feature_sets.items():

    print("\n" + "-" * 80)
    print(f"FEATURE SET: {set_name}")
    print(f"Number of features: {len(selected_features)}")
    print("-" * 80)

    X_subset = X[selected_features]

    X_train = X_subset.loc[train_mask].reset_index(drop=True)
    X_test = X_subset.loc[test_mask].reset_index(drop=True)

    fold_accuracy = []
    fold_macro_f1 = []
    fold_weighted_f1 = []

    start = time.time()

    for fold, (tr_idx, val_idx) in enumerate(
        cv.split(
            X_train,
            y_train,
            groups_train,
        ),
        start=1,
    ):

        X_tr = X_train.iloc[tr_idx]
        y_tr = y_train.iloc[tr_idx]

        X_val = X_train.iloc[val_idx]
        y_val = y_train.iloc[val_idx]

        model = HistGradientBoostingClassifier(
            **BEST_PARAMS,
            random_state=RANDOM_STATE,
            early_stopping=True,
        )

        sample_weight = compute_sample_weight(
            class_weight="balanced",
            y=y_tr,
        )

        model.fit(
            X_tr,
            y_tr,
            sample_weight=sample_weight,
        )

        pred = model.predict(X_val)

        accuracy = accuracy_score(
            y_val,
            pred,
        )

        macro_f1 = f1_score(
            y_val,
            pred,
            average="macro",
            zero_division=0,
        )

        weighted_f1 = f1_score(
            y_val,
            pred,
            average="weighted",
            zero_division=0,
        )

        fold_accuracy.append(accuracy)
        fold_macro_f1.append(macro_f1)
        fold_weighted_f1.append(weighted_f1)

        print(
            f"Fold {fold}: "
            f"Accuracy={accuracy:.4f} | "
            f"Macro F1={macro_f1:.4f} | "
            f"Weighted F1={weighted_f1:.4f}"
        )

    elapsed = time.time() - start

    mean_accuracy = float(np.mean(fold_accuracy))
    std_accuracy = float(np.std(fold_accuracy))

    mean_macro_f1 = float(np.mean(fold_macro_f1))
    std_macro_f1 = float(np.std(fold_macro_f1))

    mean_weighted_f1 = float(
        np.mean(fold_weighted_f1)
    )

    print("\nRESULT:")
    print(
        f"Accuracy:    "
        f"{mean_accuracy:.4f} +/- {std_accuracy:.4f}"
    )

    print(
        f"Macro F1:    "
        f"{mean_macro_f1:.4f} +/- {std_macro_f1:.4f}"
    )

    print(
        f"Weighted F1: "
        f"{mean_weighted_f1:.4f}"
    )

    print(f"Time: {elapsed:.1f}s")

    results.append({
        "feature_set": set_name,
        "n_features": len(selected_features),
        "cv_accuracy_mean": mean_accuracy,
        "cv_accuracy_std": std_accuracy,
        "cv_macro_f1_mean": mean_macro_f1,
        "cv_macro_f1_std": std_macro_f1,
        "cv_weighted_f1_mean": mean_weighted_f1,
        "time_seconds": elapsed,
    })


# =============================================================================
# RESULTS
# =============================================================================

total_time = time.time() - total_start

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "cv_macro_f1_mean",
    ascending=False,
)


# =============================================================================
# SAVE RESULTS
# =============================================================================

results_file = (
    OUTPUT_DIR
    / "feature_ablation_results.csv"
)

results_df.to_csv(
    results_file,
    index=False,
)


# =============================================================================
# PRINT RESULTS
# =============================================================================

print("\n" + "=" * 80)
print("FEATURE ABLATION COMPLETE")
print("=" * 80)

print(
    f"\nTotal time: "
    f"{total_time / 60:.2f} minutes"
)

print("\nRESULTS RANKED BY MACRO F1:")

print(
    results_df.to_string(
        index=False
    )
)


# =============================================================================
# BEST FEATURE SET
# =============================================================================

best_row = results_df.iloc[0]

best_feature_set = best_row["feature_set"]

print("\n" + "=" * 80)
print("BEST FEATURE REPRESENTATION")
print("=" * 80)

print(
    f"\nBest feature set: "
    f"{best_feature_set}"
)

print(
    f"Features: "
    f"{int(best_row['n_features'])}"
)

print(
    f"CV Accuracy: "
    f"{best_row['cv_accuracy_mean']:.4f}"
)

print(
    f"CV Macro F1: "
    f"{best_row['cv_macro_f1_mean']:.4f}"
)

print(
    f"CV Weighted F1: "
    f"{best_row['cv_weighted_f1_mean']:.4f}"
)


# =============================================================================
# SAVE SUMMARY
# =============================================================================

summary = {
    "stage": "5D_feature_ablation",
    "random_state": RANDOM_STATE,
    "n_splits": N_SPLITS,

    "best_model_parameters": BEST_PARAMS,

    "feature_counts": {
        "raw_emg": len(raw_emg_features),
        "imu": len(imu_features),
        "asymmetry": len(asymmetry_features),
        "emg_plus_asymmetry": len(emg_features),
        "all_features": len(feature_cols),
    },

    "best_feature_set": best_feature_set,

    "best_cv_accuracy": float(
        best_row["cv_accuracy_mean"]
    ),

    "best_cv_macro_f1": float(
        best_row["cv_macro_f1_mean"]
    ),

    "best_cv_weighted_f1": float(
        best_row["cv_weighted_f1_mean"]
    ),

    "train_subjects": train_subjects.tolist(),
    "test_subjects": test_subjects.tolist(),

    "n_train": int(train_mask.sum()),
    "n_test": int(test_mask.sum()),

    "total_time_seconds": total_time,
}


summary_file = (
    OUTPUT_DIR
    / "stage5d_summary.json"
)

with open(
    summary_file,
    "w",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


# =============================================================================
# FEATURE LISTS
# =============================================================================

feature_lists_file = (
    OUTPUT_DIR
    / "feature_groups.json"
)

with open(
    feature_lists_file,
    "w",
) as f:

    json.dump(
        {
            "raw_emg": raw_emg_features,
            "imu": imu_features,
            "asymmetry": asymmetry_features,
            "emg_plus_asymmetry": emg_features,
            "all_features": feature_cols,
        },
        f,
        indent=2,
    )


print("\nResults saved to:")
print(results_file)
print(summary_file)
print(feature_lists_file)

print("\n" + "=" * 80)
print("STAGE 5D COMPLETE")
print("=" * 80)