from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
TRIAL_PATH = (
    PROJECT_ROOT / "dataset" / "dataset" / "Subject_1" / "0" / "Trial_1"
)


def main():
    emg = np.load(TRIAL_PATH / "emg.npy")
    imu = np.load(TRIAL_PATH / "imu.npy")

    print("=" * 70)
    print("TRIAL ANALYSIS")
    print("=" * 70)

    print(f"EMG shape: {emg.shape}")
    print(f"IMU shape: {imu.shape}")

    print("\nEMG per channel:")
    for i in range(emg.shape[0]):
        signal = emg[i]

        print(
            f"Channel {i + 1}: "
            f"mean={signal.mean():.6f}, "
            f"std={signal.std():.6f}, "
            f"min={signal.min():.6f}, "
            f"max={signal.max():.6f}, "
            f"rms={np.sqrt(np.mean(signal ** 2)):.6f}"
        )

    print("\nIMU per channel:")
    for i in range(imu.shape[0]):
        signal = imu[i]

        print(
            f"Channel {i + 1:02d}: "
            f"mean={signal.mean():.6f}, "
            f"std={signal.std():.6f}, "
            f"min={signal.min():.6f}, "
            f"max={signal.max():.6f}, "
            f"rms={np.sqrt(np.mean(signal ** 2)):.6f}"
        )


if __name__ == "__main__":
    main()
