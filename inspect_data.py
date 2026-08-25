from pathlib import Path
import numpy as np


# Project root
PROJECT_ROOT = Path(__file__).resolve().parent

# First trial
TRIAL_PATH = PROJECT_ROOT / "dataset" / "dataset" / "Subject_1" / "0" / "Trial_1"

emg_path = TRIAL_PATH / "emg.npy"
imu_path = TRIAL_PATH / "imu.npy"


# Load data
emg = np.load(emg_path)
imu = np.load(imu_path)


print("=" * 60)
print("KNEE-PAD DATA INSPECTION")
print("=" * 60)

print("\nTrial:")
print(TRIAL_PATH)

print("\n--- EMG ---")
print("Shape:", emg.shape)
print("Dtype:", emg.dtype)
print("Min:", emg.min())
print("Max:", emg.max())
print("Mean:", emg.mean())
print("Std:", emg.std())

print("\nFirst values:")
print(emg.flatten()[:20])

print("\n--- IMU ---")
print("Shape:", imu.shape)
print("Dtype:", imu.dtype)
print("Min:", imu.min())
print("Max:", imu.max())
print("Mean:", imu.mean())
print("Std:", imu.std())

print("\nFirst values:")
print(imu.flatten()[:20])