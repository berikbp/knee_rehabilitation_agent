import json
import itertools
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

# FAST MODE
N_ITER = 12
N_SPLITS = 3

# Keep models relatively small during tuning
EARLY_STOPPING = True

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
    / "stage5b_fast"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# LOAD DATA
# =============================================================================

print("=" * 80)
print("KNEE-PAD STAGE 5B FAST")
print("SUBJECT-GROUPED HYPERPARAMETER OPTIMIZATION")
print("=" * 80)

print("\nLoading temporal feature matrix...")

df = pd.read_csv(FEATURE_FILE)

print(f"Samples: {len(df)}")
print(f"Columns: {len(df.columns)}")


# =============================================================================
# COLUMN DEFINITIONS
# =============================================================================

LABEL_COL = "label"
SUBJECT_COL = "subject_id"

# Metadata columns that must NOT be used as ML features.
META_COLS = {
    "label",
    "subject_id",
    "trial_name",
    "trial_path",
    "trial",
    "subject",
    "exercise",
}

missing_required = []

if LABEL_COL not in df.columns:
    missing_required.append(LABEL_COL)

if SUBJECT_COL not in df.columns:
    missing_required.append(SUBJECT_COL)

if missing_required:
    raise ValueError(
        f"Missing required columns: {missing_required}\n"
        f"Available columns include:\n{df.columns[:20].tolist()}"
    )


# =============================================================================
# FEATURE MATRIX
# =============================================================================

feature_cols = [
    c
    for c in df.columns
    if c not in META_COLS
]

if not feature_cols:
    raise ValueError("No feature columns found.")

X = df[feature_cols].copy()
y = df[LABEL_COL].copy()
groups = df[SUBJECT_COL].copy()

print(f"Features: {len(feature_cols)}")

# Convert to float32 to reduce memory and improve speed.
X = X.astype(np.float32)

nan_count = int(X.isna().sum().sum())
inf_count = int(np.isinf(X.to_numpy()).sum())

print(f"\nNaNs: {nan_count}")
print(f"Infs: {inf_count}")

if nan_count > 0:
    raise ValueError("Feature matrix contains NaNs.")

if inf_count > 0:
    raise ValueError("Feature matrix contains infinite values.")


# =============================================================================
# SUBJECT-INDEPENDENT TRAIN / TEST SPLIT
# =============================================================================

print("\n" + "=" * 80)
print("SUBJECT-INDEPENDENT TRAIN / TEST SPLIT")
print("=" * 80)

rng = np.random.RandomState(RANDOM_STATE)

subjects = np.array(sorted(groups.unique()))

# IMPORTANT:
# Keep the same deterministic subject split as the previous stage.
rng.shuffle(subjects)

n_test_subjects = max(
    1,
    round(len(subjects) * 0.20),
)

test_subjects = np.sort(
    subjects[:n_test_subjects]
)

train_subjects = np.sort(
    subjects[n_test_subjects:]
)

train_mask = groups.isin(train_subjects)
test_mask = groups.isin(test_subjects)

X_train = X.loc[train_mask].reset_index(drop=True)
y_train = y.loc[train_mask].reset_index(drop=True)
groups_train = groups.loc[train_mask].reset_index(drop=True)

X_test = X.loc[test_mask].reset_index(drop=True)
y_test = y.loc[test_mask].reset_index(drop=True)

print(f"\nTrain trials: {len(X_train)}")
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
# PARAMETER SPACE
# =============================================================================

print("\n" + "=" * 80)
print("FAST RANDOMIZED SUBJECT-GROUPED CV")
print("=" * 80)

# Deliberately smaller search space.
#
# Stage 5A already established that HistGradientBoosting is the best
# classical model by Macro F1.
#
# We are NOT trying 729 combinations anymore.

parameter_space = {
    "learning_rate": [
        0.03,
        0.05,
        0.08,
        0.10,
    ],

    "max_iter": [
        100,
        150,
        200,
    ],

    "max_leaf_nodes": [
        15,
        31,
        63,
    ],

    "max_depth": [
        None,
        8,
    ],

    "min_samples_leaf": [
        10,
        20,
        30,
    ],

    "l2_regularization": [
        0.0,
        0.1,
        1.0,
    ],
}


all_combinations = list(
    itertools.product(
        parameter_space["learning_rate"],
        parameter_space["max_iter"],
        parameter_space["max_leaf_nodes"],
        parameter_space["max_depth"],
        parameter_space["min_samples_leaf"],
        parameter_space["l2_regularization"],
    )
)

print(
    f"Total possible combinations: "
    f"{len(all_combinations)}"
)

print(f"Random configurations tested: {N_ITER}")
print(f"CV folds: {N_SPLITS}")
print("Optimization metric: Macro F1")
print("Early stopping:", EARLY_STOPPING)


# =============================================================================
# SELECT RANDOM CONFIGURATIONS
# =============================================================================

rng = np.random.RandomState(RANDOM_STATE)

n_configs = min(
    N_ITER,
    len(all_combinations),
)

selected_indices = rng.choice(
    len(all_combinations),
    size=n_configs,
    replace=False,
)

configs = []

for idx in selected_indices:

    values = all_combinations[idx]

    configs.append(
        {
            "learning_rate": values[0],
            "max_iter": values[1],
            "max_leaf_nodes": values[2],
            "max_depth": values[3],
            "min_samples_leaf": values[4],
            "l2_regularization": values[5],
        }
    )


# =============================================================================
# GROUPED CROSS VALIDATION
# =============================================================================

cv = GroupKFold(
    n_splits=N_SPLITS
)

results = []

best_score = -np.inf
best_params = None

start_total = time.time()


# =============================================================================
# HYPERPARAMETER SEARCH
# =============================================================================

for i, params in enumerate(
    configs,
    start=1,
):

    print("\n" + "-" * 80)

    print(
        f"[{i}/{len(configs)}]"
    )

    print(params)

    fold_accuracy = []
    fold_macro_f1 = []

    start_config = time.time()

    # ---------------------------------------------------------
    # GROUPED CV
    # ---------------------------------------------------------

    for fold, (
        tr_idx,
        val_idx,
    ) in enumerate(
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

        # Balanced sample weights.
        sample_weight = compute_sample_weight(
            class_weight="balanced",
            y=y_tr,
        )

        model = HistGradientBoostingClassifier(

            learning_rate=params[
                "learning_rate"
            ],

            max_iter=params[
                "max_iter"
            ],

            max_leaf_nodes=params[
                "max_leaf_nodes"
            ],

            max_depth=params[
                "max_depth"
            ],

            min_samples_leaf=params[
                "min_samples_leaf"
            ],

            l2_regularization=params[
                "l2_regularization"
            ],

            early_stopping=EARLY_STOPPING,

            random_state=RANDOM_STATE,

        )

        model.fit(
            X_tr,
            y_tr,
            sample_weight=sample_weight,
        )

        pred = model.predict(X_val)

        acc = accuracy_score(
            y_val,
            pred,
        )

        macro_f1 = f1_score(
            y_val,
            pred,
            average="macro",
            zero_division=0,
        )

        fold_accuracy.append(acc)
        fold_macro_f1.append(macro_f1)

        print(
            f"  Fold {fold}: "
            f"Accuracy={acc:.4f} "
            f"Macro F1={macro_f1:.4f}"
        )

    # ---------------------------------------------------------
    # AGGREGATE
    # ---------------------------------------------------------

    mean_acc = float(
        np.mean(fold_accuracy)
    )

    std_acc = float(
        np.std(fold_accuracy)
    )

    mean_f1 = float(
        np.mean(fold_macro_f1)
    )

    std_f1 = float(
        np.std(fold_macro_f1)
    )

    elapsed = time.time() - start_config

    print(
        f"\nCV Accuracy: "
        f"{mean_acc:.4f} +/- {std_acc:.4f}"
    )

    print(
        f"CV Macro F1: "
        f"{mean_f1:.4f} +/- {std_f1:.4f}"
    )

    print(
        f"Time: {elapsed:.1f}s"
    )

    # ---------------------------------------------------------
    # SAVE RESULT
    # ---------------------------------------------------------

    result = {
        **params,

        "cv_accuracy_mean": mean_acc,
        "cv_accuracy_std": std_acc,

        "cv_macro_f1_mean": mean_f1,
        "cv_macro_f1_std": std_f1,

        "time_seconds": elapsed,
    }

    results.append(result)

    # Save after EVERY configuration.
    # If the process crashes, we don't lose everything.

    partial_df = pd.DataFrame(results)

    partial_df = partial_df.sort_values(
        "cv_macro_f1_mean",
        ascending=False,
    )

    partial_df.to_csv(
        OUTPUT_DIR
        / "optimization_results_partial.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # BEST MODEL
    # ---------------------------------------------------------

    if mean_f1 > best_score:

        best_score = mean_f1

        best_params = params.copy()

        print(
            "\n  *** NEW BEST ***"
        )

        print(
            f"  Macro F1: "
            f"{best_score:.4f}"
        )

        print(
            f"  Params: "
            f"{best_params}"
        )


# =============================================================================
# FINAL OPTIMIZATION RESULTS
# =============================================================================

total_time = time.time() - start_total

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    "cv_macro_f1_mean",
    ascending=False,
)

results_file = (
    OUTPUT_DIR
    / "optimization_results.csv"
)

results_df.to_csv(
    results_file,
    index=False,
)


# =============================================================================
# PRINT RESULTS
# =============================================================================

print("\n" + "=" * 80)
print("OPTIMIZATION COMPLETE")
print("=" * 80)

print(
    f"\nTotal time: "
    f"{total_time / 60:.2f} minutes"
)

print(
    "\nTOP CONFIGURATIONS:"
)

display_cols = [
    "learning_rate",
    "max_iter",
    "max_leaf_nodes",
    "max_depth",
    "min_samples_leaf",
    "l2_regularization",
    "cv_macro_f1_mean",
    "cv_macro_f1_std",
]

print(
    results_df[
        display_cols
    ]
    .head(10)
    .to_string(index=False)
)


# =============================================================================
# BEST PARAMETERS
# =============================================================================

print("\n" + "=" * 80)
print("BEST PARAMETERS")
print("=" * 80)

print(best_params)

print(
    f"\nBest CV Macro F1: "
    f"{best_score:.4f}"
)


# =============================================================================
# TRAIN BEST MODEL ON ALL TRAINING SUBJECTS
# =============================================================================

print("\n" + "=" * 80)
print("TRAINING BEST MODEL ON ALL TRAIN SUBJECTS")
print("=" * 80)

if best_params is None:
    raise RuntimeError(
        "No best parameters were found."
    )


best_model = HistGradientBoostingClassifier(

    **best_params,

    early_stopping=EARLY_STOPPING,

    random_state=RANDOM_STATE,

)


# Balanced classes
sample_weight = compute_sample_weight(
    class_weight="balanced",
    y=y_train,
)


best_model.fit(
    X_train,
    y_train,
    sample_weight=sample_weight,
)


# =============================================================================
# UNSEEN SUBJECT TEST
# =============================================================================

test_pred = best_model.predict(
    X_test
)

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


# =============================================================================
# FINAL TEST RESULTS
# =============================================================================

print("\n" + "=" * 80)
print("FINAL UNSEEN-SUBJECT TEST RESULTS")
print("=" * 80)

print(
    f"\nAccuracy:    "
    f"{test_accuracy:.4f}"
)

print(
    f"Macro F1:    "
    f"{test_macro_f1:.4f}"
)

print(
    f"Weighted F1: "
    f"{test_weighted_f1:.4f}"
)


# =============================================================================
# SAVE TEST PREDICTIONS
# =============================================================================

predictions_df = pd.DataFrame(
    {
        "subject_id": groups.loc[
            test_mask
        ].reset_index(drop=True),

        "true_label": y_test,

        "predicted_label": test_pred,
    }
)

predictions_file = (
    OUTPUT_DIR
    / "test_predictions.csv"
)

predictions_df.to_csv(
    predictions_file,
    index=False,
)


# =============================================================================
# SAVE SUMMARY
# =============================================================================

summary = {

    "stage": "5B_fast",

    "random_state": RANDOM_STATE,

    "n_configurations": len(configs),

    "n_folds": N_SPLITS,

    "early_stopping": EARLY_STOPPING,

    "best_parameters": best_params,

    "best_cv_macro_f1": float(
        best_score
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

    "train_subjects": (
        train_subjects.tolist()
    ),

    "test_subjects": (
        test_subjects.tolist()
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

    "total_time_seconds": float(
        total_time
    ),
}


summary_file = (
    OUTPUT_DIR
    / "stage5b_fast_results.json"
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
    )


# =============================================================================
# COMPLETE
# =============================================================================

print("\nResults saved to:")

print(
    results_file
)

print(
    summary_file
)

print(
    predictions_file
)

print("\n" + "=" * 80)
print("STAGE 5B FAST COMPLETE")
print("=" * 80)