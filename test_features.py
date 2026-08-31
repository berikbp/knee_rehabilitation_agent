from pathlib import Path
import numpy as np

from features_extractor import extract_features


PROJECT_ROOT = Path(__file__).resolve().parent
TRIAL_PATH = (
    PROJECT_ROOT / "dataset" / "dataset" / "Subject_1" / "0" / "Trial_1"
)


def main():

    emg = np.load(
        TRIAL_PATH / "emg.npy"
    )

    imu = np.load(
        TRIAL_PATH / "imu.npy"
    )

    features = extract_features(
        emg,
        imu
    )

    print("=" * 70)
    print("FEATURE EXTRACTION")
    print("=" * 70)

    print(f"Number of features: {len(features)}")

    print("\nFirst 20 features:")

    for name, value in list(features.items())[:20]:
        print(
            f"{name:50s} {value:.6f}"
        )


if __name__ == "__main__":
    main()
