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

EXPECTED_EMG_CHANNELS = len(MUSCLES)
EXPECTED_IMU_CHANNELS = 48


def _validate_signal_array(array, expected_channels, name):
    """Return a finite float array with the expected channel layout."""
    array = np.asarray(array, dtype=np.float64)

    if array.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D array, got shape {array.shape}."
        )

    if array.shape[0] != expected_channels:
        raise ValueError(
            f"{name} must have {expected_channels} channels, "
            f"got shape {array.shape}."
        )

    if array.shape[1] == 0:
        raise ValueError(f"{name} recording is empty: {array.shape}.")

    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")

    return array


def rms(signal):
    """Root Mean Square."""
    signal = np.asarray(signal, dtype=np.float64)
    return np.sqrt(np.mean(signal ** 2))


def mean_absolute_value(signal):
    """Mean absolute value."""
    signal = np.asarray(signal, dtype=np.float64)
    return np.mean(np.abs(signal))


def waveform_length(signal):
    """Total waveform length."""
    signal = np.asarray(signal, dtype=np.float64)
    return np.sum(np.abs(np.diff(signal)))


def zero_crossings(signal):
    """Number of zero crossings."""
    signal = np.asarray(signal, dtype=np.float64)
    return np.sum(signal[:-1] * signal[1:] < 0)


def extract_emg_features(emg):
    """
    EMG shape:
        (8, samples)

    Returns a dictionary of features.
    """

    emg = _validate_signal_array(
        emg,
        EXPECTED_EMG_CHANNELS,
        "EMG",
    )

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

    imu = _validate_signal_array(
        imu,
        EXPECTED_IMU_CHANNELS,
        "IMU",
    )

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
