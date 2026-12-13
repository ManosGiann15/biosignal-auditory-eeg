"""F3: Band ratios and normalized spectral entropy."""

import numpy as np
import pandas as pd

from scipy.integrate import trapezoid
from scipy.signal import welch

from src.features.spectral import (
    SAMPLING_FREQUENCY,
    CHANNELS,
    FREQUENCY_BANDS,
    METADATA_COLUMNS,
    PROJECT_ROOT,
    load_config,
    iterate_windows,
)

from src.data.loader import list_recordings


# ==================================================
# 1. Configuration
# ==================================================

RATIO_DEFINITIONS = {
    "theta_beta": ("theta", "beta"),
    "theta_alpha": ("theta", "alpha"),
    "alpha_beta": ("alpha", "beta"),
}

ENTROPY_FREQUENCY_RANGE = (1.0, 45.0)

EPSILON = 1e-30


# ==================================================
# 2. Welch PSD
# ==================================================

def calculate_psd(signal, fs=SAMPLING_FREQUENCY):
    """Calculate Welch power spectral density."""

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1 or len(signal) < fs:
        raise ValueError("Expected a 1D signal of at least 1 second.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or infinity.")

    frequencies, psd = welch(
        signal,
        fs=fs,
        window="hann",
        nperseg=len(signal),
        detrend="constant",
        scaling="density",
    )

    if not np.all(np.isfinite(psd)):
        raise ValueError("PSD contains NaN or infinity.")

    return frequencies, psd


# ==================================================
# 3. Band power
# ==================================================

def calculate_band_powers(frequencies, psd):
    """Calculate absolute power for each EEG frequency band."""

    frequencies = np.asarray(frequencies, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)

    if frequencies.ndim != 1 or psd.ndim != 1:
        raise ValueError("Frequencies and PSD must be 1D arrays.")

    if frequencies.shape != psd.shape:
        raise ValueError("Frequencies and PSD must have equal shapes.")

    if not np.all(np.isfinite(frequencies)):
        raise ValueError("Frequencies contain NaN or infinity.")

    if not np.all(np.isfinite(psd)) or np.any(psd < 0):
        raise ValueError("PSD must contain finite nonnegative values.")

    powers = {}

    for band, (low, high) in FREQUENCY_BANDS.items():

        mask = (
            (frequencies >= low)
            & (frequencies <= high)
        )

        if np.count_nonzero(mask) < 2:
            power = 0.0
        else:
            power = trapezoid(
                psd[mask],
                frequencies[mask],
            )

        powers[band] = max(float(power), 0.0)

    return powers


# ==================================================
# 4. Band ratios
# ==================================================

def calculate_band_ratios(band_powers):
    """Calculate ratios between EEG frequency bands."""

    features = {}

    for ratio_name, (numerator, denominator) in (
        RATIO_DEFINITIONS.items()
    ):

        numerator_power = float(band_powers[numerator])
        denominator_power = float(band_powers[denominator])

        if (
            not np.isfinite(numerator_power)
            or not np.isfinite(denominator_power)
            or numerator_power < 0
            or denominator_power < 0
        ):
            raise ValueError(
                "Band powers must be finite and nonnegative."
            )

        if numerator_power == 0.0 and denominator_power == 0.0:
            ratio = 0.0

        elif denominator_power == 0.0:
            ratio = numerator_power / EPSILON

        else:
            ratio = numerator_power / denominator_power

        if not np.isfinite(ratio):
            raise ValueError("Band ratio produced NaN or infinity.")

        features[f"ratio__{ratio_name}"] = float(ratio)

    return features


# ==================================================
# 5. Normalized spectral entropy
# ==================================================

def calculate_spectral_entropy(frequencies, psd):
    """Calculate normalized Shannon spectral entropy in the 1-45 Hz range."""

    frequencies = np.asarray(frequencies, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)

    if frequencies.ndim != 1 or psd.ndim != 1:
        raise ValueError("Frequencies and PSD must be 1D arrays.")

    if frequencies.shape != psd.shape:
        raise ValueError("Frequencies and PSD must have equal shapes.")

    if not np.all(np.isfinite(frequencies)):
        raise ValueError("Frequencies contain NaN or infinity.")

    if not np.all(np.isfinite(psd)) or np.any(psd < 0):
        raise ValueError("PSD must contain finite nonnegative values.")

    low, high = ENTROPY_FREQUENCY_RANGE

    mask = (
        (frequencies >= low)
        & (frequencies <= high)
    )

    spectral_power = psd[mask]

    number_of_bins = len(spectral_power)

    if number_of_bins <= 1:
        return 0.0

    total_power = float(np.sum(spectral_power))

    if total_power <= 0:
        return 0.0

    probabilities = spectral_power / total_power

    positive_probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -np.sum(
        positive_probabilities
        * np.log(positive_probabilities)
    )

    normalized_entropy = entropy / np.log(number_of_bins)

    normalized_entropy = float(
        np.clip(normalized_entropy, 0.0, 1.0)
    )

    if not np.isfinite(normalized_entropy):
        raise ValueError("Spectral entropy produced NaN or infinity.")

    return normalized_entropy


# ==================================================
# 6. Extract F3 features
# ==================================================

def extract_f3_features(signal, fs=SAMPLING_FREQUENCY):
    """Extract three band ratios and spectral entropy."""

    frequencies, psd = calculate_psd(signal, fs)

    band_powers = calculate_band_powers(
        frequencies,
        psd,
    )

    ratio_features = calculate_band_ratios(
        band_powers,
    )

    entropy = calculate_spectral_entropy(
        frequencies,
        psd,
    )

    features = {}

    features.update(ratio_features)

    features["entropy"] = entropy

    if not np.all(np.isfinite(list(features.values()))):
        raise ValueError("F3 features contain NaN or infinity.")

    return features


def ratio_entropy_row(window, fs):
    """Table columns of one window with shape (4, n_samples)."""

    row = {}

    for channel, channel_signal in zip(CHANNELS, window):

        features = extract_f3_features(channel_signal, fs)

        for ratio_name in RATIO_DEFINITIONS:
            row[f"ratio__{channel}__{ratio_name}"] = (
                features[f"ratio__{ratio_name}"]
            )

        row[f"entropy__{channel}__spectral"] = features["entropy"]

    return row


# ==================================================
# 7. Build feature table
# ==================================================

def build_feature_table(recordings, config=None):
    """Create one F3 feature row per EEG window."""

    if not isinstance(recordings, pd.DataFrame):
        raise TypeError("Recordings must be a pandas DataFrame.")

    required_columns = {
        "path",
        "subject",
        "experiment",
        "session",
    }

    missing_columns = required_columns - set(recordings.columns)

    if missing_columns:
        raise ValueError(
            f"Missing recording columns: {sorted(missing_columns)}"
        )

    if config is None:
        config = load_config()

    rows = []

    # Same D3 + D4 windows as F2
    for row, window, fs in iterate_windows(recordings, config):
        row.update(ratio_entropy_row(window, fs))
        rows.append(row)

    feature_columns = [
        f"ratio__{channel}__{ratio}"
        for channel in CHANNELS
        for ratio in RATIO_DEFINITIONS
    ] + [
        f"entropy__{channel}__spectral"
        for channel in CHANNELS
    ]

    return pd.DataFrame(
        rows,
        columns=METADATA_COLUMNS + feature_columns,
    )


# ==================================================
# 8. Main execution
# ==================================================

def main():

    raw_directory = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "auditory-eeg-1.0.0"
        / "auditory-evoked-potential-eeg-biometric-dataset-1.0.0"
    )

    recordings = list_recordings(raw_directory)

    print(f"Recordings loaded: {len(recordings)}")
    print("Calculating F3 features...")

    features = build_feature_table(recordings)

    output_directory = PROJECT_ROOT / "results"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / "features_f3.parquet"

    features.to_parquet(output_path, index=False)

    feature_columns = [
        column
        for column in features.columns
        if column not in METADATA_COLUMNS
    ]

    print("\nF3 COMPLETED")
    print(f"Windows analysed: {len(features)}")
    print(f"Metadata columns: {len(METADATA_COLUMNS)}")
    print(f"Feature columns: {len(feature_columns)}")
    print(f"Total columns: {len(features.columns)}")
    print(f"Saved to: {output_path}")

    print("\nFeature prefixes:")

    print(
        features[feature_columns]
        .columns.to_series()
        .str.split("__")
        .str[0]
        .value_counts()
        .to_string()
    )

    print("\nFeature preview:")

    print(
        features[feature_columns]
        .head(5)
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
