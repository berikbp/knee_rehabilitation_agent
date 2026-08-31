import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from sklearn.utils.class_weight import compute_sample_weight


# =============================================================================
# CONFIG
# =============================================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

BASE_DIR = Path(__file__).resolve().parent

FEATURE_FILE = (
    BASE_DIR
    / "outputs"
    / "stage4"
    / "temporal_features.csv"
)

STAGE5B_DIR = (
    BASE_DIR
    / "outputs"
    / "stage5b_fast"
)

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "stage5c_diagnostics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COL = "label"
SUBJECT_COL = "subject_id"


# =============================================================================
# BEST PARAMETERS FROM STAGE 5B
# =============================================================================

BEST_PARAMS = {
    "learning_rate": 0.10,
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
print("KNEE-PAD STAGE 5C")
print("MODEL DIAGNOSTICS + ERROR ANALYSIS")
print("=" * 80)

start_total = time.time()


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
# FEATURE SELECTION
# =============================================================================

exclude = {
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
    if c not in exclude
]

X = df[feature_cols].copy()
y = df[LABEL_COL].copy()
groups = df[SUBJECT_COL].copy()

print(f"Features: {len(feature_cols)}")

# Safety checks
X = X.replace([np.inf, -np.inf], np.nan)

if X.isna().sum().sum() > 0:
    print("NaNs detected. Filling with column medians.")
    X = X.fillna(X.median())

print(f"NaNs after cleaning: {X.isna().sum().sum()}")
print(f"Infs after cleaning: {np.isinf(X.to_numpy()).sum()}")


# =============================================================================
# RECREATE SAME SUBJECT-INDEPENDENT SPLIT
# =============================================================================

print("\n" + "=" * 80)
print("RECREATING SUBJECT-INDEPENDENT SPLIT")
print("=" * 80)

rng = np.random.RandomState(RANDOM_STATE)

subjects = np.sort(groups.unique())
rng.shuffle(subjects)

n_test_subjects = max(
    1,
    round(len(subjects) * TEST_SIZE),
)

test_subjects = np.sort(subjects[:n_test_subjects])
train_subjects = np.sort(subjects[n_test_subjects:])

train_mask = groups.isin(train_subjects)
test_mask = groups.isin(test_subjects)

X_train = X.loc[train_mask].reset_index(drop=True)
y_train = y.loc[train_mask].reset_index(drop=True)
groups_train = groups.loc[train_mask].reset_index(drop=True)

X_test = X.loc[test_mask].reset_index(drop=True)
y_test = y.loc[test_mask].reset_index(drop=True)
groups_test = groups.loc[test_mask].reset_index(drop=True)

df_test = df.loc[test_mask].reset_index(drop=True)

print(f"Train trials: {len(X_train)}")
print(f"Test trials:  {len(X_test)}")

print(
    f"Train subjects ({len(train_subjects)}): "
    f"{train_subjects.tolist()}"
)

print(
    f"Test subjects ({len(test_subjects)}): "
    f"{test_subjects.tolist()}"
)


# =============================================================================
# TRAIN BEST MODEL
# =============================================================================

print("\n" + "=" * 80)
print("TRAINING BEST STAGE 5B MODEL")
print("=" * 80)

print(BEST_PARAMS)

model = HistGradientBoostingClassifier(
    **BEST_PARAMS,
    random_state=RANDOM_STATE,
)

sample_weight = compute_sample_weight(
    class_weight="balanced",
    y=y_train,
)

model.fit(
    X_train,
    y_train,
    sample_weight=sample_weight,
)

print("Model trained.")


# =============================================================================
# TEST PREDICTIONS
# =============================================================================

print("\n" + "=" * 80)
print("GENERATING TEST PREDICTIONS")
print("=" * 80)

test_pred = model.predict(X_test)

test_proba = model.predict_proba(X_test)

classes = model.classes_

confidence = np.max(
    test_proba,
    axis=1,
)

predicted_class_index = np.argmax(
    test_proba,
    axis=1,
)

predicted_class = classes[predicted_class_index]


# =============================================================================
# OVERALL METRICS
# =============================================================================

test_accuracy = accuracy_score(
    y_test,
    test_pred,
)

test_macro_f1 = f1_score(
    y_test,
    test_pred,
    average="macro",
    zero_division=0,
)

test_weighted_f1 = f1_score(
    y_test,
    test_pred,
    average="weighted",
    zero_division=0,
)

print("\nOVERALL TEST PERFORMANCE")

print(f"Accuracy:    {test_accuracy:.4f}")
print(f"Macro F1:    {test_macro_f1:.4f}")
print(f"Weighted F1: {test_weighted_f1:.4f}")


# =============================================================================
# CLASSIFICATION REPORT
# =============================================================================

print("\n" + "=" * 80)
print("PER-CLASS PERFORMANCE")
print("=" * 80)

report_dict = classification_report(
    y_test,
    test_pred,
    output_dict=True,
    zero_division=0,
)

report_df = (
    pd.DataFrame(report_dict)
    .transpose()
    .reset_index()
    .rename(columns={"index": "class"})
)

print(report_df.to_string(index=False))

report_file = OUTPUT_DIR / "per_class_metrics.csv"
report_df.to_csv(
    report_file,
    index=False,
)


# =============================================================================
# CONFUSION MATRIX
# =============================================================================

print("\n" + "=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)

cm = confusion_matrix(
    y_test,
    test_pred,
    labels=classes,
)

print("\nRaw confusion matrix:")
print(cm)

fig, ax = plt.subplots(figsize=(9, 7))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes,
)

disp.plot(
    ax=ax,
    xticks_rotation=45,
    values_format="d",
)

ax.set_title(
    "KNEE-PAD — Unseen Subject Confusion Matrix"
)

plt.tight_layout()

confusion_file = OUTPUT_DIR / "confusion_matrix.png"

plt.savefig(
    confusion_file,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print(f"Saved: {confusion_file}")


# =============================================================================
# NORMALIZED CONFUSION MATRIX
# =============================================================================

cm_normalized = confusion_matrix(
    y_test,
    test_pred,
    labels=classes,
    normalize="true",
)

fig, ax = plt.subplots(figsize=(9, 7))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_normalized,
    display_labels=classes,
)

disp.plot(
    ax=ax,
    xticks_rotation=45,
    values_format=".2f",
)

ax.set_title(
    "KNEE-PAD — Normalized Confusion Matrix"
)

plt.tight_layout()

normalized_cm_file = (
    OUTPUT_DIR / "confusion_matrix_normalized.png"
)

plt.savefig(
    normalized_cm_file,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print(f"Saved: {normalized_cm_file}")


# =============================================================================
# SUBJECT-LEVEL PERFORMANCE
# =============================================================================

print("\n" + "=" * 80)
print("PER-SUBJECT PERFORMANCE")
print("=" * 80)

subject_results = []

for subject in test_subjects:

    mask = groups_test == subject

    subject_true = y_test.loc[mask]
    subject_pred = pd.Series(
        test_pred,
        index=y_test.index,
    ).loc[mask]

    subject_accuracy = accuracy_score(
        subject_true,
        subject_pred,
    )

    subject_macro_f1 = f1_score(
        subject_true,
        subject_pred,
        average="macro",
        zero_division=0,
    )

    subject_weighted_f1 = f1_score(
        subject_true,
        subject_pred,
        average="weighted",
        zero_division=0,
    )

    subject_results.append(
        {
            "subject_id": subject,
            "n_samples": int(mask.sum()),
            "accuracy": subject_accuracy,
            "macro_f1": subject_macro_f1,
            "weighted_f1": subject_weighted_f1,
        }
    )

subject_df = pd.DataFrame(subject_results)

subject_df = subject_df.sort_values(
    "macro_f1",
    ascending=True,
)

print(subject_df.to_string(index=False))

subject_file = OUTPUT_DIR / "per_subject_metrics.csv"

subject_df.to_csv(
    subject_file,
    index=False,
)


# =============================================================================
# PREDICTION ERROR ANALYSIS
# =============================================================================

print("\n" + "=" * 80)
print("PREDICTION ERROR ANALYSIS")
print("=" * 80)

prediction_errors = df_test.copy()

prediction_errors["true_label"] = y_test.values
prediction_errors["predicted_label"] = test_pred
prediction_errors["confidence"] = confidence

prediction_errors["correct"] = (
    prediction_errors["true_label"]
    == prediction_errors["predicted_label"]
)

prediction_errors["error"] = (
    ~prediction_errors["correct"]
)

# Keep useful metadata first
metadata_cols = [
    c
    for c in [
        "subject_id",
        "label",
        "trial_name",
        "trial_path",
        "exercise",
    ]
    if c in prediction_errors.columns
]

error_cols = [
    "true_label",
    "predicted_label",
    "confidence",
    "correct",
    "error",
]

remaining_cols = [
    c
    for c in prediction_errors.columns
    if c not in metadata_cols + error_cols
]

prediction_errors = prediction_errors[
    metadata_cols
    + error_cols
    + remaining_cols
]

errors_only = prediction_errors[
    prediction_errors["error"]
].copy()

errors_only = errors_only.sort_values(
    "confidence",
    ascending=False,
)

errors_file = OUTPUT_DIR / "prediction_errors.csv"

errors_only.to_csv(
    errors_file,
    index=False,
)

print(f"Total test samples: {len(prediction_errors)}")
print(f"Incorrect predictions: {len(errors_only)}")
print(
    f"Error rate: "
    f"{len(errors_only) / len(prediction_errors):.4f}"
)

print(f"Saved: {errors_file}")


# =============================================================================
# CONFIDENCE ANALYSIS
# =============================================================================

print("\n" + "=" * 80)
print("CONFIDENCE ANALYSIS")
print("=" * 80)

correct_mask = prediction_errors["correct"].values

correct_confidence = confidence[correct_mask]
incorrect_confidence = confidence[~correct_mask]

print(
    f"Mean confidence — correct:   "
    f"{np.mean(correct_confidence):.4f}"
)

print(
    f"Mean confidence — incorrect: "
    f"{np.mean(incorrect_confidence):.4f}"
)

confidence_df = pd.DataFrame(
    {
        "confidence": confidence,
        "correct": correct_mask,
        "true_label": y_test.values,
        "predicted_label": test_pred,
        "subject_id": groups_test.values,
    }
)

confidence_file = OUTPUT_DIR / "confidence_analysis.csv"

confidence_df.to_csv(
    confidence_file,
    index=False,
)


# =============================================================================
# FEATURE IMPORTANCE
# =============================================================================

print("\n" + "=" * 80)
print("FEATURE IMPORTANCE")
print("=" * 80)

print(
    "Calculating permutation importance on unseen subjects..."
)

# Use a fixed number of repeats to keep this manageable.
# 512 features × 5 repeats can still take some time.
# Start with 2 repeats.
perm = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="f1_macro",
    n_repeats=2,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

importance_df = pd.DataFrame(
    {
        "feature": feature_cols,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }
)

importance_df = importance_df.sort_values(
    "importance_mean",
    ascending=False,
)

importance_file = OUTPUT_DIR / "feature_importance.csv"

importance_df.to_csv(
    importance_file,
    index=False,
)

print("\nTOP 30 FEATURES")

print(
    importance_df.head(30).to_string(
        index=False
    )
)

print(f"\nSaved: {importance_file}")


# =============================================================================
# FEATURE GROUP ANALYSIS
# =============================================================================

print("\n" + "=" * 80)
print("FEATURE GROUP ANALYSIS")
print("=" * 80)


def get_feature_group(feature_name):

    if "asymmetry" in feature_name:
        return "Asymmetry"

    if "difference" in feature_name:
        return "Difference"

    if "_emg_" in feature_name:
        return "EMG"

    if "_imu_" in feature_name:
        return "IMU"

    if "window_1_" in feature_name:
        return "Window_1"

    if "window_2_" in feature_name:
        return "Window_2"

    if "window_3_" in feature_name:
        return "Window_3"

    if "window_4_" in feature_name:
        return "Window_4"

    return "Other"


importance_df["feature_group"] = (
    importance_df["feature"]
    .apply(get_feature_group)
)

group_importance = (
    importance_df
    .groupby("feature_group")
    .agg(
        mean_importance=(
            "importance_mean",
            "mean",
        ),
        total_importance=(
            "importance_mean",
            "sum",
        ),
        n_features=(
            "feature",
            "count",
        ),
    )
    .sort_values(
        "total_importance",
        ascending=False,
    )
    .reset_index()
)

print(group_importance.to_string(index=False))

group_file = OUTPUT_DIR / "feature_group_importance.csv"

group_importance.to_csv(
    group_file,
    index=False,
)


# =============================================================================
# CLASS DISTRIBUTION
# =============================================================================

print("\n" + "=" * 80)
print("CLASS DISTRIBUTION")
print("=" * 80)

train_distribution = (
    y_train.value_counts()
    .sort_index()
    .rename("train_count")
)

test_distribution = (
    y_test.value_counts()
    .sort_index()
    .rename("test_count")
)

class_distribution = pd.concat(
    [
        train_distribution,
        test_distribution,
    ],
    axis=1,
).fillna(0)

class_distribution["train_percentage"] = (
    class_distribution["train_count"]
    / class_distribution["train_count"].sum()
)

class_distribution["test_percentage"] = (
    class_distribution["test_count"]
    / class_distribution["test_count"].sum()
)

class_distribution_file = (
    OUTPUT_DIR / "class_distribution.csv"
)

class_distribution.to_csv(
    class_distribution_file
)

print(class_distribution)


# =============================================================================
# TOP CONFIDENT ERRORS
# =============================================================================

print("\n" + "=" * 80)
print("TOP HIGH-CONFIDENCE ERRORS")
print("=" * 80)

top_errors = errors_only[
    [
        c
        for c in [
            "subject_id",
            "trial_name",
            "true_label",
            "predicted_label",
            "confidence",
        ]
        if c in errors_only.columns
    ]
].head(20)

print(top_errors.to_string(index=False))

top_errors_file = OUTPUT_DIR / "top_confident_errors.csv"

top_errors.to_csv(
    top_errors_file,
    index=False,
)


# =============================================================================
# SUMMARY
# =============================================================================

worst_subject = None

if len(subject_df) > 0:
    worst_subject = int(
        subject_df.iloc[0]["subject_id"]
    )

best_subject = None

if len(subject_df) > 0:
    best_subject = int(
        subject_df.iloc[-1]["subject_id"]
    )


top_feature = None

if len(importance_df) > 0:
    top_feature = importance_df.iloc[0]["feature"]


summary = {
    "stage": "5C_diagnostics",

    "random_state": RANDOM_STATE,

    "n_samples": int(len(df)),
    "n_features": int(len(feature_cols)),

    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),

    "n_train_subjects": int(len(train_subjects)),
    "n_test_subjects": int(len(test_subjects)),

    "train_subjects": train_subjects.tolist(),
    "test_subjects": test_subjects.tolist(),

    "best_parameters": BEST_PARAMS,

    "test_accuracy": float(test_accuracy),
    "test_macro_f1": float(test_macro_f1),
    "test_weighted_f1": float(test_weighted_f1),

    "n_errors": int(len(errors_only)),
    "error_rate": float(
        len(errors_only) / len(prediction_errors)
    ),

    "mean_correct_confidence": float(
        np.mean(correct_confidence)
    ),

    "mean_incorrect_confidence": float(
        np.mean(incorrect_confidence)
    ),

    "worst_subject": worst_subject,
    "best_subject": best_subject,

    "top_feature": top_feature,

    "output_files": {
        "per_class_metrics": str(report_file),
        "confusion_matrix": str(confusion_file),
        "normalized_confusion_matrix": str(
            normalized_cm_file
        ),
        "per_subject_metrics": str(subject_file),
        "prediction_errors": str(errors_file),
        "confidence_analysis": str(confidence_file),
        "feature_importance": str(importance_file),
        "feature_group_importance": str(group_file),
        "class_distribution": str(
            class_distribution_file
        ),
        "top_confident_errors": str(
            top_errors_file
        ),
    },
}

summary_file = OUTPUT_DIR / "stage5c_summary.json"

with open(
    summary_file,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


# =============================================================================
# FINAL OUTPUT
# =============================================================================

total_time = time.time() - start_total

print("\n" + "=" * 80)
print("STAGE 5C COMPLETE")
print("=" * 80)

print(f"\nTotal time: {total_time / 60:.2f} minutes")

print("\nFINAL TEST PERFORMANCE")
print(f"Accuracy:    {test_accuracy:.4f}")
print(f"Macro F1:    {test_macro_f1:.4f}")
print(f"Weighted F1: {test_weighted_f1:.4f}")

print("\nKEY DIAGNOSTICS")

if worst_subject is not None:
    print(f"Worst subject: {worst_subject}")

if best_subject is not None:
    print(f"Best subject:  {best_subject}")

if top_feature is not None:
    print(f"Top feature:   {top_feature}")

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\n" + "=" * 80)
