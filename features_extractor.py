import numpy as np


EMG_SAMPLING_RATE = 1259.2592592592594
IMU_SAMPLING_RATE = 148.14814814814815


MUSCLES = [
    "right_rectus_femoris",
    "right_hamstrings",
    "right_tibialis_anterior",
    "right_gastrocnemius",
    "left_rectus_femoris",
    "left_hamstrings",
    "left_tibialis_anterior",
    "left_gastrocnemius",
]


def rms(signal):
    """Root Mean Square."""
    return np.sqrt(np.mean(signal ** 2))


def mean_absolute_value(signal):
    """Mean absolute value."""
    return np.mean(np.abs(signal))


def waveform_length(signal):
    """Total waveform length."""
    return np.sum(np.abs(np.diff(signal)))


def zero_crossings(signal):
    """Number of zero crossings."""
    return np.sum(signal[:-1] * signal[1:] < 0)


def extract_emg_features(emg):
    """
    EMG shape:
        (8, samples)

    Returns a dictionary of features.
    """

    features = {}

    for channel, muscle in enumerate(MUSCLES):
        signal = emg[channel]

        features[f"{muscle}_mean"] = float(np.mean(signal))
        features[f"{muscle}_std"] = float(np.std(signal))
        features[f"{muscle}_rms"] = float(rms(signal))
        features[f"{muscle}_mav"] = float(mean_absolute_value(signal))
        features[f"{muscle}_waveform_length"] = float(
            waveform_length(signal)
        )
        features[f"{muscle}_zero_crossings"] = int(
            zero_crossings(signal)
        )

    return features


def extract_imu_features(imu):
    """
    IMU shape:
        (48, samples)

    Channel structure for every sensor:

        0 -> accel_x
        1 -> accel_y
        2 -> accel_z
        3 -> gyro_x
        4 -> gyro_y
        5 -> gyro_z
    """

    features = {}

    for sensor in range(8):

        start = sensor * 6

        acc = imu[start:start + 3]
        gyro = imu[start + 3:start + 6]

        sensor_name = f"sensor_{sensor + 1}"

        # -------------------------
        # Acceleration
        # -------------------------

        acc_magnitude = np.sqrt(
            np.sum(acc ** 2, axis=0)
        )

        features[f"{sensor_name}_acc_mean"] = float(
            np.mean(acc_magnitude)
        )

        features[f"{sensor_name}_acc_std"] = float(
            np.std(acc_magnitude)
        )

        features[f"{sensor_name}_acc_rms"] = float(
            rms(acc_magnitude)
        )

        features[f"{sensor_name}_acc_max"] = float(
            np.max(acc_magnitude)
        )

        # -------------------------
        # Angular velocity
        # -------------------------

        gyro_magnitude = np.sqrt(
            np.sum(gyro ** 2, axis=0)
        )

        features[f"{sensor_name}_gyro_mean"] = float(
            np.mean(gyro_magnitude)
        )

        features[f"{sensor_name}_gyro_std"] = float(
            np.std(gyro_magnitude)
        )

        features[f"{sensor_name}_gyro_rms"] = float(
            rms(gyro_magnitude)
        )

        features[f"{sensor_name}_gyro_max"] = float(
            np.max(gyro_magnitude)
        )

    return features


def extract_features(emg, imu):
    """
    Extract all features from one trial.
    """

    features = {}

    features.update(
        extract_emg_features(emg)
    )

    features.update(
        extract_imu_features(imu)
    )

    return features
