from pathlib import Path
import csv
import numpy as np


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset" / "dataset"

EMG_SAMPLING_RATE = 1259.2592592592594
IMU_SAMPLING_RATE = 148.14814814814815
EXPECTED_EMG_CHANNELS = 8
EXPECTED_IMU_CHANNELS = 48

LABELS = {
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


# ============================================================
# Helpers
# ============================================================

def get_subject_id(subject_path: Path) -> int:
    """
    Subject_1 -> 1
    """
    return int(subject_path.name.split("_")[1])


def get_label(activity_path: Path) -> int:
    """
    Activity folder names are expected to be:
    0, 1, 2, ..., 8
    """
    return int(activity_path.name)


def calculate_duration(emg_samples: int, imu_samples: int) -> tuple[float, float]:
    """
    Calculate trial duration independently from EMG and IMU.
    """
    emg_duration = emg_samples / EMG_SAMPLING_RATE
    imu_duration = imu_samples / IMU_SAMPLING_RATE

    return emg_duration, imu_duration


def recording_status(emg: np.ndarray, imu: np.ndarray) -> str:
    """Return the first deterministic validation failure for a trial."""
    if emg.ndim != 2 or imu.ndim != 2:
        return "invalid_dimensions"
    if (
        emg.shape[0] != EXPECTED_EMG_CHANNELS
        or imu.shape[0] != EXPECTED_IMU_CHANNELS
    ):
        return "invalid_channel_count"
    if emg.size == 0 or imu.size == 0:
        return "empty_recording"
    if not np.all(np.isfinite(emg)) or not np.all(np.isfinite(imu)):
        return "contains_nonfinite"
    return "valid"


# ============================================================
# Main inspection
# ============================================================

def main():

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_ROOT}"
        )

    print("=" * 80)
    print("KNEE-PAD DATASET INSPECTION")
    print("=" * 80)

    print(f"\nDataset root:")
    print(DATASET_ROOT)

    rows = []

    total_trials = 0
    valid_trials = 0
    invalid_trials = 0

    # --------------------------------------------------------
    # Iterate through subjects
    # --------------------------------------------------------

    subject_paths = sorted(
        DATASET_ROOT.glob("Subject_*"),
        key=get_subject_id
    )

    print(f"\nSubjects found: {len(subject_paths)}")

    for subject_path in subject_paths:

        subject_id = get_subject_id(subject_path)

        # ----------------------------------------------------
        # Iterate through activity labels
        # ----------------------------------------------------

        activity_paths = sorted(
            [
                p for p in subject_path.iterdir()
                if p.is_dir() and p.name.isdigit()
            ],
            key=lambda p: int(p.name)
        )

        for activity_path in activity_paths:

            label = get_label(activity_path)

            label_info = LABELS.get(label)

            if label_info is None:
                print(
                    f"WARNING: Unknown label {label} "
                    f"for Subject {subject_id}"
                )
                continue

            # ------------------------------------------------
            # Iterate through trials
            # ------------------------------------------------

            trial_paths = sorted(
                [
                    p for p in activity_path.iterdir()
                    if p.is_dir() and p.name.startswith("Trial_")
                ],
                key=lambda p: int(p.name.split("_")[1])
            )

            for trial_path in trial_paths:

                total_trials += 1

                emg_path = trial_path / "emg.npy"
                imu_path = trial_path / "imu.npy"

                row = {
                    "subject_id": subject_id,
                    "label": label,
                    "exercise": label_info["exercise"],
                    "execution": label_info["execution"],
                    "error": label_info["error"],
                    "trial": trial_path.name,
                    "emg_shape": "",
                    "imu_shape": "",
                    "emg_channels": "",
                    "emg_samples": "",
                    "imu_channels": "",
                    "imu_samples": "",
                    "emg_duration_sec": "",
                    "imu_duration_sec": "",
                    "duration_difference_sec": "",
                    "emg_nan": "",
                    "imu_nan": "",
                    "emg_nonfinite": "",
                    "imu_nonfinite": "",
                    "status": "valid",
                }

                try:

                    # ----------------------------------------
                    # Check files
                    # ----------------------------------------

                    if not emg_path.exists():
                        raise FileNotFoundError("Missing emg.npy")

                    if not imu_path.exists():
                        raise FileNotFoundError("Missing imu.npy")

                    # ----------------------------------------
                    # Load arrays
                    # ----------------------------------------

                    emg = np.load(emg_path)
                    imu = np.load(imu_path)

                    # ----------------------------------------
                    # Validate dimensions
                    # ----------------------------------------

                    status = recording_status(emg, imu)
                    if status == "invalid_dimensions":
                        row.update({
                            "emg_shape": str(emg.shape),
                            "imu_shape": str(imu.shape),
                            "status": status,
                        })
                        invalid_trials += 1
                        rows.append(row)
                        continue

                    # ----------------------------------------
                    # Extract shapes
                    # ----------------------------------------

                    emg_channels, emg_samples = emg.shape
                    imu_channels, imu_samples = imu.shape

                    # ----------------------------------------
                    # Duration
                    # ----------------------------------------

                    emg_duration, imu_duration = calculate_duration(
                        emg_samples,
                        imu_samples
                    )

                    duration_difference = abs(
                        emg_duration - imu_duration
                    )

                    # ----------------------------------------
                    # NaN
                    # ----------------------------------------

                    emg_nan = int(np.isnan(emg).sum())
                    imu_nan = int(np.isnan(imu).sum())
                    emg_nonfinite = int((~np.isfinite(emg)).sum())
                    imu_nonfinite = int((~np.isfinite(imu)).sum())

                    # ----------------------------------------
                    # Save results
                    # ----------------------------------------

                    row.update({
                        "emg_shape": str(emg.shape),
                        "imu_shape": str(imu.shape),

                        "emg_channels": emg_channels,
                        "emg_samples": emg_samples,

                        "imu_channels": imu_channels,
                        "imu_samples": imu_samples,

                        "emg_duration_sec": round(
                            emg_duration, 4
                        ),

                        "imu_duration_sec": round(
                            imu_duration, 4
                        ),

                        "duration_difference_sec": round(
                            duration_difference, 4
                        ),

                        "emg_nan": emg_nan,
                        "imu_nan": imu_nan,
                        "emg_nonfinite": emg_nonfinite,
                        "imu_nonfinite": imu_nonfinite,
                    })

                    row["status"] = status
                    if status == "valid":
                        valid_trials += 1
                    else:
                        invalid_trials += 1

                except Exception as e:

                    row["status"] = f"error: {e}"

                    invalid_trials += 1

                rows.append(row)

    # ========================================================
    # Save CSV
    # ========================================================

    if not rows:
        raise RuntimeError(f"No trial directories found under {DATASET_ROOT}")

    output_path = PROJECT_ROOT / "dataset_summary.csv"

    fieldnames = list(rows[0].keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    # ========================================================
    # Summary
    # ========================================================

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print(f"\nTotal trials:   {total_trials}")
    print(f"Valid trials:   {valid_trials}")
    print(f"Invalid trials: {invalid_trials}")

    # --------------------------------------------------------
    # Label distribution
    # --------------------------------------------------------

    print("\n" + "-" * 80)
    print("LABEL DISTRIBUTION")
    print("-" * 80)

    label_counts = {}

    for row in rows:
        label = int(row["label"])
        label_counts[label] = label_counts.get(label, 0) + 1

    for label in sorted(label_counts):

        info = LABELS[label]

        print(
            f"{label}: "
            f"{label_counts[label]:4d} trials | "
            f"{info['exercise']:25s} | "
            f"{info['execution']:7s} | "
            f"{info['error']}"
        )

    # --------------------------------------------------------
    # Subject distribution
    # --------------------------------------------------------

    print("\n" + "-" * 80)
    print("SUBJECT DISTRIBUTION")
    print("-" * 80)

    subject_counts = {}

    for row in rows:
        subject = int(row["subject_id"])
        subject_counts[subject] = (
            subject_counts.get(subject, 0) + 1
        )

    for subject in sorted(subject_counts):

        print(
            f"Subject {subject:2d}: "
            f"{subject_counts[subject]:4d} trials"
        )

    # --------------------------------------------------------
    # Shape distribution
    # --------------------------------------------------------

    print("\n" + "-" * 80)
    print("EMG SHAPE DISTRIBUTION")
    print("-" * 80)

    emg_shapes = {}

    for row in rows:
        shape = row["emg_shape"]
        emg_shapes[shape] = emg_shapes.get(shape, 0) + 1

    for shape, count in sorted(
        emg_shapes.items(),
        key=lambda x: x[1],
        reverse=True
    ):

        print(f"{shape}: {count}")

    print("\n" + "-" * 80)
    print("IMU SHAPE DISTRIBUTION")
    print("-" * 80)

    imu_shapes = {}

    for row in rows:
        shape = row["imu_shape"]
        imu_shapes[shape] = imu_shapes.get(shape, 0) + 1

    for shape, count in sorted(
        imu_shapes.items(),
        key=lambda x: x[1],
        reverse=True
    ):

        print(f"{shape}: {count}")

    # --------------------------------------------------------
    # Duration statistics
    # --------------------------------------------------------

    valid_rows = [
        row for row in rows
        if row["status"] == "valid"
    ]

    if valid_rows:

        durations = np.array([
            float(row["emg_duration_sec"])
            for row in valid_rows
        ])

        print("\n" + "-" * 80)
        print("DURATION STATISTICS")
        print("-" * 80)

        print(f"Mean:   {durations.mean():.3f} sec")
        print(f"Median: {np.median(durations):.3f} sec")
        print(f"Min:    {durations.min():.3f} sec")
        print(f"Max:    {durations.max():.3f} sec")

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)

    print(f"\nSaved:")
    print(output_path)


if __name__ == "__main__":
    main()
