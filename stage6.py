"""
KNEE-PAD STAGE 6
INFERENCE PIPELINE

Purpose:
    Run the finalized Stage 5E ExtraTrees model on Stage 4 features.

Input:
    outputs/stage4/temporal_features.csv

Model:
    outputs/stage5e_extratrees_final/final_extratrees_model.joblib

Output:
    outputs/stage6_inference/predictions.csv

The model expects exactly 512 numerical features.

Metadata columns:
    - subject_id
    - label
    - trial_name
    - trial_path

Important:
    The model was trained using pandas feature names.
    Therefore Stage 6 preserves the feature names and ordering
    when passing data into the model.
"""

from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage5e_extratrees_final"
    / "final_extratrees_model.joblib"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "stage6_inference"
)


# =============================================================================
# METADATA
# =============================================================================

# These columns are NOT model features.
#
# Stage 4 contains:
#
#   516 total columns
#   - 4 metadata columns
#   = 512 model features
#
METADATA_COLUMNS = [
    "subject_id",
    "label",
    "trial_name",
    "trial_path",
]


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def print_header(title: str):
    """Print a formatted section header."""

    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def validate_file(path: Path, name: str):
    """Validate that a required file exists."""

    if not path.exists():
        raise FileNotFoundError(
            f"{name} does not exist:\n{path}"
        )

    if not path.is_file():
        raise ValueError(
            f"{name} is not a file:\n{path}"
        )

    print(f"[OK] {name} exists")
    print(f"     {path}")


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model(model_path: Path):
    """Load the trained model and validate its feature metadata."""

    print_header("LOADING MODEL")

    model = joblib.load(model_path)

    print(f"Model type: {type(model).__name__}")

    # -------------------------------------------------------------------------
    # Feature count
    # -------------------------------------------------------------------------

    if not hasattr(model, "n_features_in_"):
        raise AttributeError(
            "Loaded model does not contain n_features_in_. "
            "Cannot safely validate feature count."
        )

    expected_features = model.n_features_in_

    print(f"Model expects: {expected_features} features")

    # -------------------------------------------------------------------------
    # Feature names
    # -------------------------------------------------------------------------

    if hasattr(model, "feature_names_in_"):

        feature_names = list(model.feature_names_in_)

        print(
            f"Model feature names: {len(feature_names)}"
        )

        print("[OK] Model contains feature names")

    else:

        feature_names = None

        print(
            "[WARNING] Model does not contain feature_names_in_. "
            "Feature order will be validated by count only."
        )

    return model, feature_names


# =============================================================================
# DATA LOADING
# =============================================================================

def load_input_data(input_path: Path):
    """Load Stage 4 feature CSV."""

    print_header("LOADING INPUT DATA")

    df = pd.read_csv(input_path)

    print(f"Input: {input_path}")
    print(f"Samples: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    return df


# =============================================================================
# FEATURE IDENTIFICATION
# =============================================================================

def identify_features(df: pd.DataFrame):
    """
    Separate metadata columns from model features.
    """

    print_header("IDENTIFYING FEATURES")

    # -------------------------------------------------------------------------
    # Check metadata
    # -------------------------------------------------------------------------

    missing_metadata = [
        col
        for col in METADATA_COLUMNS
        if col not in df.columns
    ]

    if missing_metadata:

        raise ValueError(
            "Expected metadata columns are missing:\n"
            + "\n".join(
                f"  - {col}"
                for col in missing_metadata
            )
        )

    # -------------------------------------------------------------------------
    # Identify features
    # -------------------------------------------------------------------------

    feature_columns = [
        col
        for col in df.columns
        if col not in METADATA_COLUMNS
    ]

    print(f"Feature columns: {len(feature_columns)}")

    print("\nExcluded metadata:")

    for col in METADATA_COLUMNS:
        print(f"  - {col}")

    return feature_columns


# =============================================================================
# FEATURE VALIDATION
# =============================================================================

def validate_features(
    df: pd.DataFrame,
    feature_columns: list[str],
    model,
    model_feature_names: list[str] | None,
):
    """
    Validate that the input data exactly matches
    what the model expects.

    Returns:
        pandas.DataFrame containing the model features.

    IMPORTANT:
        We intentionally return a DataFrame rather than a NumPy array
        so that sklearn receives the same feature names it saw during
        training.
    """

    print_header("FEATURE VALIDATION")

    expected_count = model.n_features_in_
    received_count = len(feature_columns)

    print(f"Expected features: {expected_count}")
    print(f"Received features: {received_count}")

    # =========================================================================
    # FEATURE COUNT
    # =========================================================================

    if received_count != expected_count:

        raise ValueError(
            "\nFeature count mismatch!\n"
            f"Expected: {expected_count}\n"
            f"Received: {received_count}\n\n"
            "Check metadata columns and feature generation."
        )

    print("[OK] Feature count matches model")

    # =========================================================================
    # FEATURE NAME VALIDATION
    # =========================================================================

    if model_feature_names is not None:

        print("\nChecking feature names and ordering...")

        input_feature_names = list(feature_columns)

        # ---------------------------------------------------------------------
        # Exact match
        # ---------------------------------------------------------------------

        if input_feature_names == model_feature_names:

            print(
                "[OK] Feature names and ordering match model"
            )

        else:

            # -------------------------------------------------------------
            # Identify missing / extra features
            # -------------------------------------------------------------

            input_set = set(input_feature_names)
            model_set = set(model_feature_names)

            missing_features = [
                col
                for col in model_feature_names
                if col not in input_set
            ]

            extra_features = [
                col
                for col in input_feature_names
                if col not in model_set
            ]

            # -------------------------------------------------------------
            # Same features but wrong order
            # -------------------------------------------------------------

            if not missing_features and not extra_features:

                print(
                    "[WARNING] Feature names match, "
                    "but ordering is different."
                )

                print(
                    "Reordering input columns to match "
                    "the trained model."
                )

                feature_columns = model_feature_names

                print(
                    "[OK] Features reordered to model order"
                )

            else:

                print(
                    "\n[ERROR] Feature names do not match model."
                )

                if missing_features:

                    print("\nMissing features:")

                    for col in missing_features[:30]:
                        print(f"  - {col}")

                    if len(missing_features) > 30:
                        print(
                            f"  ... and "
                            f"{len(missing_features) - 30} more"
                        )

                if extra_features:

                    print("\nUnexpected features:")

                    for col in extra_features[:30]:
                        print(f"  - {col}")

                    if len(extra_features) > 30:
                        print(
                            f"  ... and "
                            f"{len(extra_features) - 30} more"
                        )

                raise ValueError(
                    "\nInput feature names do not match "
                    "the features used to train the model."
                )

    # =========================================================================
    # BUILD MODEL INPUT
    # =========================================================================

    X = df[feature_columns]

    # =========================================================================
    # NUMERIC VALIDATION
    # =========================================================================

    print("\nChecking feature data types...")

    non_numeric_columns = [
        col
        for col in feature_columns
        if not pd.api.types.is_numeric_dtype(X[col])
    ]

    if non_numeric_columns:

        print("\nNon-numeric feature columns found:")

        for col in non_numeric_columns:
            print(f"  - {col}")

        raise TypeError(
            "\nModel features must be numeric."
        )

    print("[OK] All features are numeric")

    # =========================================================================
    # MISSING VALUES
    # =========================================================================

    print("\nChecking missing values...")

    missing_count = int(
        X.isna()
        .sum()
        .sum()
    )

    if missing_count > 0:

        missing_by_column = (
            X.isna()
            .sum()
        )

        missing_by_column = (
            missing_by_column[
                missing_by_column > 0
            ]
            .sort_values(
                ascending=False
            )
        )

        print(
            f"[WARNING] Missing values: "
            f"{missing_count}"
        )

        for col, count in missing_by_column.head(20).items():
            print(
                f"  - {col}: {count}"
            )

        raise ValueError(
            "Input contains missing values in model features. "
            "Inference stopped to avoid silently producing "
            "unreliable predictions."
        )

    print("[OK] No missing feature values")

    # =========================================================================
    # INFINITE VALUES
    # =========================================================================

    print("\nChecking infinite values...")

    X_numeric = X.to_numpy(dtype=float)

    infinite_count = int(
        np.isinf(X_numeric)
        .sum()
    )

    if infinite_count > 0:

        raise ValueError(
            f"Input contains "
            f"{infinite_count} infinite values."
        )

    print("[OK] No infinite feature values")

    # =========================================================================
    # FINITE VALUES
    # =========================================================================

    print("\nChecking finite values...")

    if not np.isfinite(X_numeric).all():

        raise ValueError(
            "Input contains non-finite numerical values."
        )

    print("[OK] All feature values are finite")

    # =========================================================================
    # FINAL MATRIX
    # =========================================================================

    print(
        f"\nFinal inference matrix shape: "
        f"{X.shape}"
    )

    print(
        "[OK] Feature validation completed"
    )

    return X


# =============================================================================
# INFERENCE
# =============================================================================

def run_inference(
    model,
    X: pd.DataFrame,
):
    """
    Run model inference.

    IMPORTANT:
        X remains a pandas DataFrame so sklearn receives
        the original feature names.
    """

    print_header("RUNNING INFERENCE")

    print(
        f"Input matrix shape: {X.shape}"
    )

    print(
        f"Input type: {type(X).__name__}"
    )

    # =========================================================================
    # PREDICTIONS
    # =========================================================================

    predictions = model.predict(X)

    print("[OK] Predictions generated")

    # =========================================================================
    # PROBABILITIES
    # =========================================================================

    probabilities = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(X)

        print(
            "[OK] Prediction probabilities generated"
        )

        print(
            f"Probability matrix shape: "
            f"{probabilities.shape}"
        )

    return predictions, probabilities


# =============================================================================
# BUILD OUTPUT
# =============================================================================

def build_output_dataframe(
    df: pd.DataFrame,
    predictions,
    probabilities,
    class_labels=None,
):
    """
    Build a clean inference output dataframe.

    Keeps original metadata and adds predictions.
    """

    print_header("BUILDING OUTPUT")

    output = pd.DataFrame()

    # =========================================================================
    # METADATA
    # =========================================================================

    for col in METADATA_COLUMNS:

        if col in df.columns:
            output[col] = df[col].values

    # =========================================================================
    # PREDICTION
    # =========================================================================

    output["prediction"] = predictions

    # =========================================================================
    # PROBABILITIES
    # =========================================================================

    if probabilities is not None:

        number_of_classes = probabilities.shape[1]

        if class_labels is None:
            class_labels = range(number_of_classes)
        elif len(class_labels) != number_of_classes:
            raise ValueError(
                "Probability columns do not match the model classes."
            )

        for class_index, class_label in enumerate(class_labels):

            output[
                f"probability_class_{class_label}"
            ] = probabilities[:, class_index]

        output["prediction_confidence"] = (
            probabilities.max(axis=1)
        )

    print(
        f"Output rows: {len(output)}"
    )

    print(
        f"Output columns: {len(output.columns)}"
    )

    return output


# =============================================================================
# OUTPUT STATISTICS
# =============================================================================

def print_prediction_summary(
    output: pd.DataFrame,
):
    """
    Print useful prediction statistics.
    """

    print_header("PREDICTION SUMMARY")

    # =========================================================================
    # PREDICTION DISTRIBUTION
    # =========================================================================

    print("Prediction distribution:")

    counts = (
        output["prediction"]
        .value_counts()
        .sort_index()
    )

    for prediction, count in counts.items():

        percentage = (
            count
            / len(output)
            * 100
        )

        print(
            f"  Class {prediction}: "
            f"{count} samples "
            f"({percentage:.2f}%)"
        )

    # =========================================================================
    # CONFIDENCE
    # =========================================================================

    if "prediction_confidence" in output.columns:

        confidence = (
            output["prediction_confidence"]
        )

        print("\nPrediction confidence:")

        print(
            f"  Mean:   {confidence.mean():.4f}"
        )

        print(
            f"  Median: {confidence.median():.4f}"
        )

        print(
            f"  Min:    {confidence.min():.4f}"
        )

        print(
            f"  Max:    {confidence.max():.4f}"
        )

    # =========================================================================
    # LABEL-BASED ACCURACY
    # =========================================================================

    if "label" in output.columns:

        labels = output["label"]

        if labels.notna().all():

            try:

                accuracy = (
                    output["prediction"].to_numpy()
                    == labels.to_numpy()
                ).mean()

                print(
                    "\nInput labels detected."
                )

                print(
                    f"Accuracy on this dataset: "
                    f"{accuracy:.4f}"
                )

                print(
                    f"Accuracy: "
                    f"{accuracy * 100:.2f}%"
                )

                print(
                    "\nNOTE:"
                )

                print(
                    "This is inference on the supplied dataset. "
                    "It should NOT automatically be treated as an "
                    "independent test-set performance estimate."
                )

            except Exception as exc:

                print(
                    f"\n[WARNING] "
                    f"Could not calculate accuracy: {exc}"
                )


# =============================================================================
# SAVE OUTPUT
# =============================================================================

def save_output(
    output: pd.DataFrame,
    output_dir: Path,
):
    """Save inference results."""

    print_header("SAVING RESULTS")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / "predictions.csv"
    )

    output.to_csv(
        output_path,
        index=False,
    )

    print("[OK] Predictions saved")
    print(f"     {output_path}")

    return output_path


# =============================================================================
# MAIN
# =============================================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "KNEE-PAD Stage 6 inference pipeline"
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to Stage 4 feature CSV",
    )

    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to trained ExtraTrees model",
    )

    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for inference results",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    model_path = Path(args.model)
    output_dir = Path(args.output_dir)

    # =========================================================================
    # RESOLVE RELATIVE PATHS
    # =========================================================================

    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    # =========================================================================
    # HEADER
    # =========================================================================

    print("=" * 80)
    print("KNEE-PAD STAGE 6")
    print("INFERENCE PIPELINE")
    print("=" * 80)

    print()
    print("Purpose:")
    print(
        "Run the finalized Stage 5E ExtraTrees model "
        "on Stage 4 feature data."
    )

    print()
    print("Model:")
    print(model_path)

    print()
    print("Input:")
    print(input_path)

    print()
    print("Output directory:")
    print(output_dir)

    # =========================================================================
    # VALIDATE FILES
    # =========================================================================

    print_header(
        "VALIDATING MODEL AND INPUT FILES"
    )

    validate_file(
        model_path,
        "Model",
    )

    validate_file(
        input_path,
        "Input",
    )

    # =========================================================================
    # LOAD MODEL
    # =========================================================================

    model, model_feature_names = load_model(
        model_path
    )

    # =========================================================================
    # LOAD DATA
    # =========================================================================

    df = load_input_data(
        input_path
    )

    # =========================================================================
    # IDENTIFY FEATURES
    # =========================================================================

    feature_columns = identify_features(
        df
    )

    # =========================================================================
    # VALIDATE FEATURES
    # =========================================================================

    X = validate_features(
        df=df,
        feature_columns=feature_columns,
        model=model,
        model_feature_names=model_feature_names,
    )

    # =========================================================================
    # INFERENCE
    # =========================================================================

    predictions, probabilities = run_inference(
        model=model,
        X=X,
    )

    # =========================================================================
    # BUILD OUTPUT
    # =========================================================================

    output = build_output_dataframe(
        df=df,
        predictions=predictions,
        probabilities=probabilities,
        class_labels=(
            model.classes_
            if probabilities is not None
            and hasattr(model, "classes_")
            else None
        ),
    )

    # =========================================================================
    # SUMMARY
    # =========================================================================

    print_prediction_summary(
        output=output,
    )

    # =========================================================================
    # SAVE
    # =========================================================================

    output_path = save_output(
        output=output,
        output_dir=output_dir,
    )

    # =========================================================================
    # FINAL
    # =========================================================================

    print()
    print("=" * 80)
    print("STAGE 6 COMPLETE")
    print("=" * 80)

    print()
    print(
        f"Samples processed: {len(df)}"
    )

    print(
        f"Features used:     {len(X.columns)}"
    )

    print(
        f"Predictions:       {len(predictions)}"
    )

    print(
        f"Output:            {output_path}"
    )

    print()
    print(
        "[SUCCESS] Stage 6 inference completed successfully."
    )


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
