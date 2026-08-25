import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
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
    / "stage5e_extratrees_final"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# EXTRA TREES CONFIGURATION
# =============================================================================
#
# ExtraTrees was the best model family in Stage 5E.
#
# IMPORTANT:
# The final test subjects remain completely untouched during CV.
#

EXTRATREES_PARAMS = {
    "n_estimators": 500,
    "criterion": "gini",
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "bootstrap": False,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}


# =============================================================================
# HEADER
# =============================================================================

print("=" * 80)
print("KNEE-PAD STAGE 5E")
print("FINAL EXTRATREES MODEL")
print("=" * 80)

print("\nModel:")
print("ExtraTreesClassifier")

print("\nPurpose:")
print("Train and validate the winning Stage 5E model.")

print("\nPrimary metric:")
print("Macro F1")

print("\nImportant:")
print("Test subjects remain completely untouched during CV.")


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
    "exercise",
}


# =============================================================================
# IDENTIFY FEATURES
# =============================================================================

print("\n" + "=" * 80)
print("IDENTIFYING FEATURES")
print("=" * 80)

# Only use numeric columns.
#
# This fixes the previous np.isinf() problem if the CSV contains
# non-numeric metadata or string columns.

numeric_cols = df.select_dtypes(
    include=[np.number]
).columns.tolist()

feature_cols = [
    c
    for c in numeric_cols
    if c not in metadata_cols
]


if LABEL_COL not in df.columns:
    raise ValueError(
        f"Required label column '{LABEL_COL}' was not found."
    )

if SUBJECT_COL not in df.columns:
    raise ValueError(
        f"Required subject column '{SUBJECT_COL}' was not found."
    )


print(f"Numeric columns: {len(numeric_cols)}")
print(f"Feature columns: {len(feature_cols)}")

print("\nExcluded metadata:")
for col in sorted(metadata_cols):
    if col in df.columns:
        print(f"  - {col}")


# =============================================================================
# BUILD X / y / GROUPS
# =============================================================================

X = df[feature_cols].copy()
y = df[LABEL_COL].copy()
groups = df[SUBJECT_COL].copy()


# =============================================================================
# CLEAN / VALIDATE DATA
# =============================================================================

print("\n" + "=" * 80)
print("DATA VALIDATION")
print("=" * 80)

nan_count = int(X.isna().sum().sum())
inf_count = int(
    np.isinf(
        X.to_numpy(dtype=np.float64)
    ).sum()
)

print(f"Features: {X.shape[1]}")
print(f"Samples:  {X.shape[0]}")
print(f"NaNs:     {nan_count}")
print(f"Infs:     {inf_count}")

if nan_count > 0:
    print("\nFilling NaNs with column medians...")

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    X = X.fillna(
        X.median(numeric_only=True)
    )

elif inf_count > 0:
    print("\nReplacing infinite values...")

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    X = X.fillna(
        X.median(numeric_only=True)
    )


# Final check

remaining_nan = int(X.isna().sum().sum())

remaining_inf = int(
    np.isinf(
        X.to_numpy(dtype=np.float64)
    ).sum()
)

if remaining_nan > 0 or remaining_inf > 0:
    raise ValueError(
        "Feature matrix still contains NaN or Inf values."
    )

print("\nData validation passed.")


# =============================================================================
# SUBJECT-INDEPENDENT TRAIN / TEST SPLIT
# =============================================================================

print("\n" + "=" * 80)
print("SUBJECT-INDEPENDENT TRAIN / TEST SPLIT")
print("=" * 80)

rng = np.random.RandomState(RANDOM_STATE)

subjects = np.sort(
    groups.unique()
)

rng.shuffle(subjects)

n_test_subjects = max(
    1,
    round(len(subjects) * 0.20)
)

test_subjects = np.sort(
    subjects[:n_test_subjects]
)

train_subjects = np.sort(
    subjects[n_test_subjects:]
)

train_mask = groups.isin(
    train_subjects
)

test_mask = groups.isin(
    test_subjects
)


X_train = X.loc[
    train_mask
].reset_index(drop=True)

y_train = y.loc[
    train_mask
].reset_index(drop=True)

groups_train = groups.loc[
    train_mask
].reset_index(drop=True)


X_test = X.loc[
    test_mask
].reset_index(drop=True)

y_test = y.loc[
    test_mask
].reset_index(drop=True)

groups_test = groups.loc[
    test_mask
].reset_index(drop=True)


print(f"\nTrain samples: {len(X_train)}")
print(f"Test samples:  {len(X_test)}")

print(
    f"\nTrain subjects ({len(train_subjects)}):"
)

print(
    train_subjects.tolist()
)

print(
    f"\nTest subjects ({len(test_subjects)}):"
)

print(
    test_subjects.tolist()
)


# =============================================================================
# GROUPED CROSS-VALIDATION
# =============================================================================

print("\n" + "=" * 80)
print("SUBJECT-GROUPED CROSS-VALIDATION")
print("=" * 80)

print(f"Folds: {N_SPLITS}")
print("Primary metric: Macro F1")
print("Final test subjects remain untouched.")


cv = GroupKFold(
    n_splits=N_SPLITS
)


fold_results = []

start_cv = time.time()


for fold, (
    train_idx,
    val_idx,
) in enumerate(
    cv.split(
        X_train,
        y_train,
        groups_train,
    ),
    start=1,
):

    print("\n" + "-" * 80)

    print(f"FOLD {fold}/{N_SPLITS}")

    X_tr = X_train.iloc[
        train_idx
    ]

    y_tr = y_train.iloc[
        train_idx
    ]

    X_val = X_train.iloc[
        val_idx
    ]

    y_val = y_train.iloc[
        val_idx
    ]

    train_groups = groups_train.iloc[
        train_idx
    ]

    val_groups = groups_train.iloc[
        val_idx
    ]

    print(
        f"Training samples:   {len(X_tr)}"
    )

    print(
        f"Validation samples: {len(X_val)}"
    )

    print(
        f"Training subjects:   {train_groups.nunique()}"
    )

    print(
        f"Validation subjects: {val_groups.nunique()}"
    )


    # -------------------------------------------------------------------------
    # MODEL
    # -------------------------------------------------------------------------

    model = ExtraTreesClassifier(
        **EXTRATREES_PARAMS
    )


    # -------------------------------------------------------------------------
    # SAMPLE WEIGHTS
    # -------------------------------------------------------------------------

    sample_weight = compute_sample_weight(
        class_weight="balanced",
        y=y_tr,
    )


    # -------------------------------------------------------------------------
    # TRAIN
    # -------------------------------------------------------------------------

    start_fold = time.time()

    model.fit(
        X_tr,
        y_tr,
        sample_weight=sample_weight,
    )


    # -------------------------------------------------------------------------
    # VALIDATION
    # -------------------------------------------------------------------------

    pred = model.predict(
        X_val
    )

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

    elapsed = (
        time.time()
        - start_fold
    )


    print(
        f"\nFold {fold} results:"
    )

    print(
        f"Accuracy:    {accuracy:.4f}"
    )

    print(
        f"Macro F1:    {macro_f1:.4f}"
    )

    print(
        f"Weighted F1: {weighted_f1:.4f}"
    )

    print(
        f"Time:        {elapsed:.1f}s"
    )


    fold_results.append(
        {
            "fold": fold,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "n_train": len(X_tr),
            "n_validation": len(X_val),
            "n_train_subjects": train_groups.nunique(),
            "n_validation_subjects": val_groups.nunique(),
            "time_seconds": elapsed,
        }
    )


# =============================================================================
# CV SUMMARY
# =============================================================================

cv_time = time.time() - start_cv

fold_df = pd.DataFrame(
    fold_results
)

cv_accuracy_mean = fold_df[
    "accuracy"
].mean()

cv_accuracy_std = fold_df[
    "accuracy"
].std(ddof=0)

cv_macro_f1_mean = fold_df[
    "macro_f1"
].mean()

cv_macro_f1_std = fold_df[
    "macro_f1"
].std(ddof=0)

cv_weighted_f1_mean = fold_df[
    "weighted_f1"
].mean()

cv_weighted_f1_std = fold_df[
    "weighted_f1"
].std(ddof=0)


print("\n" + "=" * 80)
print("CROSS-VALIDATION SUMMARY")
print("=" * 80)

print(
    f"Accuracy:    "
    f"{cv_accuracy_mean:.4f} +/- "
    f"{cv_accuracy_std:.4f}"
)

print(
    f"Macro F1:    "
    f"{cv_macro_f1_mean:.4f} +/- "
    f"{cv_macro_f1_std:.4f}"
)

print(
    f"Weighted F1: "
    f"{cv_weighted_f1_mean:.4f} +/- "
    f"{cv_weighted_f1_std:.4f}"
)

print(
    f"CV time: "
    f"{cv_time / 60:.2f} minutes"
)


# =============================================================================
# TRAIN FINAL MODEL
# =============================================================================

print("\n" + "=" * 80)
print("TRAINING FINAL EXTRATREES MODEL")
print("=" * 80)

print(
    "Training on ALL 25 training subjects."
)

final_model = ExtraTreesClassifier(
    **EXTRATREES_PARAMS
)

final_sample_weight = compute_sample_weight(
    class_weight="balanced",
    y=y_train,
)

start_final = time.time()

final_model.fit(
    X_train,
    y_train,
    sample_weight=final_sample_weight,
)

final_train_time = (
    time.time()
    - start_final
)

print(
    f"Training complete in "
    f"{final_train_time:.1f}s"
)


# =============================================================================
# SAVE FINAL MODEL
# =============================================================================

model_file = (
    OUTPUT_DIR
    / "final_extratrees_model.joblib"
)

joblib.dump(
    final_model,
    model_file,
)

print(
    f"\nModel saved:"
)

print(model_file)


# =============================================================================
# FINAL UNSEEN TEST
# =============================================================================

print("\n" + "=" * 80)
print("FINAL UNSEEN-SUBJECT TEST")
print("=" * 80)

print(
    "These subjects were NOT used during CV:"
)

print(
    test_subjects.tolist()
)

test_pred = final_model.predict(
    X_test
)

test_proba = final_model.predict_proba(
    X_test
)

test_confidence = (
    np.max(
        test_proba,
        axis=1,
    )
)


# =============================================================================
# TEST METRICS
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


print("\nFINAL TEST RESULTS")

print(
    f"Accuracy:    {test_accuracy:.4f}"
)

print(
    f"Macro F1:    {test_macro_f1:.4f}"
)

print(
    f"Weighted F1: {test_weighted_f1:.4f}"
)


# =============================================================================
# CLASSIFICATION REPORT
# =============================================================================

print("\n" + "=" * 80)
print("PER-CLASS PERFORMANCE")
print("=" * 80)

report_dict = classification_report(
    y_test,
    test_pred,
    zero_division=0,
    output_dict=True,
)

report_text = classification_report(
    y_test,
    test_pred,
    zero_division=0,
)

print(report_text)


report_df = pd.DataFrame(
    report_dict
).transpose()

report_file = (
    OUTPUT_DIR
    / "classification_report.csv"
)

report_df.to_csv(
    report_file
)


# =============================================================================
# CONFUSION MATRIX
# =============================================================================

print("\n" + "=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)

labels = np.sort(
    y.unique()
)

cm = confusion_matrix(
    y_test,
    test_pred,
    labels=labels,
)

cm_df = pd.DataFrame(
    cm,
    index=[
        f"true_{x}"
        for x in labels
    ],
    columns=[
        f"pred_{x}"
        for x in labels
    ],
)

cm_file = (
    OUTPUT_DIR
    / "confusion_matrix.csv"
)

cm_df.to_csv(
    cm_file
)

print(cm_df)


# =============================================================================
# TEST PREDICTIONS
# =============================================================================

print("\n" + "=" * 80)
print("SAVING TEST PREDICTIONS")
print("=" * 80)

predictions_df = pd.DataFrame(
    {
        "subject_id": groups_test,
        "true_label": y_test,
        "predicted_label": test_pred,
        "confidence": test_confidence,
        "correct": (
            y_test.to_numpy()
            == test_pred
        ),
    }
)

# Add original row information if available

if "trial" in df.columns:

    original_test_df = df.loc[
        test_mask
    ].reset_index(
        drop=True
    )

    predictions_df.insert(
        1,
        "trial",
        original_test_df["trial"]
    )

if "exercise" in df.columns:

    predictions_df.insert(
        2,
        "exercise",
        original_test_df["exercise"]
    )


predictions_file = (
    OUTPUT_DIR
    / "test_predictions.csv"
)

predictions_df.to_csv(
    predictions_file,
    index=False,
)

print(
    f"Saved: {predictions_file}"
)


# =============================================================================
# FEATURE IMPORTANCE
# =============================================================================

print("\n" + "=" * 80)
print("FEATURE IMPORTANCE")
print("=" * 80)

importance_df = pd.DataFrame(
    {
        "feature": feature_cols,
        "importance": (
            final_model.feature_importances_
        ),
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

importance_df[
    "rank"
] = np.arange(
    1,
    len(importance_df) + 1,
)

importance_file = (
    OUTPUT_DIR
    / "feature_importance.csv"
)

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


# =============================================================================
# PER-SUBJECT PERFORMANCE
# =============================================================================

print("\n" + "=" * 80)
print("PER-SUBJECT PERFORMANCE")
print("=" * 80)

subject_results = []

for subject in test_subjects:

    mask = (
        groups_test.to_numpy()
        == subject
    )

    subject_true = (
        y_test.to_numpy()[mask]
    )

    subject_pred = (
        test_pred[mask]
    )

    subject_accuracy = (
        accuracy_score(
            subject_true,
            subject_pred,
        )
    )

    subject_macro_f1 = (
        f1_score(
            subject_true,
            subject_pred,
            average="macro",
            zero_division=0,
        )
    )

    subject_weighted_f1 = (
        f1_score(
            subject_true,
            subject_pred,
            average="weighted",
            zero_division=0,
        )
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


subject_df = pd.DataFrame(
    subject_results
)

subject_file = (
    OUTPUT_DIR
    / "per_subject_performance.csv"
)

subject_df.to_csv(
    subject_file,
    index=False,
)

print(
    subject_df.to_string(
        index=False
    )
)


# =============================================================================
# ERROR ANALYSIS
# =============================================================================

print("\n" + "=" * 80)
print("ERROR ANALYSIS")
print("=" * 80)

errors_df = (
    predictions_df[
        ~predictions_df["correct"]
    ]
    .copy()
)

errors_df = errors_df.sort_values(
    "confidence",
    ascending=False,
)

errors_file = (
    OUTPUT_DIR
    / "prediction_errors.csv"
)

errors_df.to_csv(
    errors_file,
    index=False,
)

print(
    f"Incorrect predictions: "
    f"{len(errors_df)}"
)

print(
    f"Error rate: "
    f"{len(errors_df) / len(predictions_df):.4f}"
)


# =============================================================================
# CONFIDENCE ANALYSIS
# =============================================================================

correct_mask = (
    predictions_df["correct"]
    .to_numpy()
)

correct_confidence = (
    test_confidence[correct_mask]
)

incorrect_confidence = (
    test_confidence[~correct_mask]
)

mean_confidence_correct = (
    float(
        np.mean(
            correct_confidence
        )
    )
    if len(correct_confidence)
    else 0.0
)

mean_confidence_incorrect = (
    float(
        np.mean(
            incorrect_confidence
        )
    )
    if len(incorrect_confidence)
    else 0.0
)

print("\nConfidence:")

print(
    f"Correct predictions:   "
    f"{mean_confidence_correct:.4f}"
)

print(
    f"Incorrect predictions: "
    f"{mean_confidence_incorrect:.4f}"
)


# =============================================================================
# SAVE FOLD RESULTS
# =============================================================================

fold_file = (
    OUTPUT_DIR
    / "cv_fold_results.csv"
)

fold_df.to_csv(
    fold_file,
    index=False,
)


# =============================================================================
# SAVE MODEL CONFIGURATION
# =============================================================================

config = {
    "stage": "5E_FINAL",
    "model_family": "ExtraTreesClassifier",
    "random_state": RANDOM_STATE,
    "n_splits": N_SPLITS,
    "primary_metric": "macro_f1",

    "feature_file": str(
        FEATURE_FILE
    ),

    "n_samples_total": int(
        len(df)
    ),

    "n_features": int(
        len(feature_cols)
    ),

    "feature_columns": feature_cols,

    "metadata_columns": [
        c
        for c in metadata_cols
        if c in df.columns
    ],

    "train_subjects": (
        train_subjects.tolist()
    ),

    "test_subjects": (
        test_subjects.tolist()
    ),

    "n_train": int(
        len(X_train)
    ),

    "n_test": int(
        len(X_test)
    ),

    "model_parameters": (
        EXTRATREES_PARAMS
    ),

    "cv_results": {
        "accuracy_mean": float(
            cv_accuracy_mean
        ),
        "accuracy_std": float(
            cv_accuracy_std
        ),
        "macro_f1_mean": float(
            cv_macro_f1_mean
        ),
        "macro_f1_std": float(
            cv_macro_f1_std
        ),
        "weighted_f1_mean": float(
            cv_weighted_f1_mean
        ),
        "weighted_f1_std": float(
            cv_weighted_f1_std
        ),
    },

    "test_results": {
        "accuracy": float(
            test_accuracy
        ),
        "macro_f1": float(
            test_macro_f1
        ),
        "weighted_f1": float(
            test_weighted_f1
        ),
        "mean_confidence_correct": (
            mean_confidence_correct
        ),
        "mean_confidence_incorrect": (
            mean_confidence_incorrect
        ),
    },

    "timing": {
        "cv_seconds": float(
            cv_time
        ),
        "final_training_seconds": float(
            final_train_time
        ),
    },
}


config_file = (
    OUTPUT_DIR
    / "stage5e_extratrees_config.json"
)

with open(
    config_file,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        config,
        f,
        indent=2,
        ensure_ascii=False,
    )


# =============================================================================
# FINAL SUMMARY
# =============================================================================

summary = {
    "stage": "5E_FINAL",
    "status": "complete",

    "winner": "ExtraTrees",

    "winner_cv_macro_f1": float(
        cv_macro_f1_mean
    ),

    "winner_cv_macro_f1_std": float(
        cv_macro_f1_std
    ),

    "cv_accuracy": float(
        cv_accuracy_mean
    ),

    "cv_accuracy_std": float(
        cv_accuracy_std
    ),

    "cv_weighted_f1": float(
        cv_weighted_f1_mean
    ),

    "test_accuracy": float(
        test_accuracy
    ),

    "test_macro_f1": float(
        test_macro_f1
    ),

    "test_weighted_f1": float(
        test_weighted_f1
    ),

    "n_features": len(
        feature_cols
    ),

    "n_train": len(
        X_train
    ),

    "n_test": len(
        X_test
    ),

    "n_train_subjects": len(
        train_subjects
    ),

    "n_test_subjects": len(
        test_subjects
    ),

    "train_subjects": (
        train_subjects.tolist()
    ),

    "test_subjects": (
        test_subjects.tolist()
    ),

    "model_file": str(
        model_file
    ),

    "cv_results_file": str(
        fold_file
    ),

    "classification_report_file": str(
        report_file
    ),

    "confusion_matrix_file": str(
        cm_file
    ),

    "predictions_file": str(
        predictions_file
    ),

    "feature_importance_file": str(
        importance_file
    ),

    "per_subject_file": str(
        subject_file
    ),

    "errors_file": str(
        errors_file
    ),
}


summary_file = (
    OUTPUT_DIR
    / "stage5e_final_summary.json"
)

with open(
    summary_file,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False,
    )


# =============================================================================
# FINAL OUTPUT
# =============================================================================

print("\n" + "=" * 80)
print("STAGE 5E FINAL COMPLETE")
print("=" * 80)

print("\nWINNER")
print("-" * 80)

print("Model: ExtraTreesClassifier")

print(
    f"CV Accuracy:    "
    f"{cv_accuracy_mean:.4f} +/- "
    f"{cv_accuracy_std:.4f}"
)

print(
    f"CV Macro F1:    "
    f"{cv_macro_f1_mean:.4f} +/- "
    f"{cv_macro_f1_std:.4f}"
)

print(
    f"CV Weighted F1: "
    f"{cv_weighted_f1_mean:.4f} +/- "
    f"{cv_weighted_f1_std:.4f}"
)

print("\nFINAL UNSEEN TEST")

print(
    f"Test Accuracy:    "
    f"{test_accuracy:.4f}"
)

print(
    f"Test Macro F1:    "
    f"{test_macro_f1:.4f}"
)

print(
    f"Test Weighted F1: "
    f"{test_weighted_f1:.4f}"
)

print("\nFILES SAVED")

print(
    f"Model:              {model_file}"
)

print(
    f"Summary:             {summary_file}"
)

print(
    f"Configuration:       {config_file}"
)

print(
    f"CV folds:            {fold_file}"
)

print(
    f"Predictions:         {predictions_file}"
)

print(
    f"Errors:              {errors_file}"
)

print(
    f"Feature importance:  {importance_file}"
)

print(
    f"Classification:      {report_file}"
)

print(
    f"Confusion matrix:    {cm_file}"
)

print(
    f"Per-subject:         {subject_file}"
)

print("\n" + "=" * 80)
print("OFFICIAL STAGE 5E MODEL SAVED")
print("=" * 80)