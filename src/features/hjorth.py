"""F4: Hjorth parameters and statistical moments."""

import numpy as np
import pandas as pd

from src.features.spectral import (
    SAMPLING_FREQUENCY,
    CHANNELS,
    METADATA_COLUMNS,
    PROJECT_ROOT,
    load_config,
    iterate_windows,
)

from src.data.loader import list_recordings


# ==================================================
# 1. Hjorth parameters and statistical moments
# ==================================================

FEATURE_NAMES = (
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
    "std",
    "skewness",
    "kurtosis",
)


# Column names of the table: family__channel__detail (INTERFACES B3)
COLUMN_PARTS = {
    "hjorth_activity": ("hjorth", "activity"),
    "hjorth_mobility": ("hjorth", "mobility"),
    "hjorth_complexity": ("hjorth", "complexity"),
    "std": ("stats", "std"),
    "skewness": ("stats", "skew"),
    "kurtosis": ("stats", "kurtosis"),
}


def extract_hjorth_features(signal):
    """Extract Hjorth parameters and statistical moments from one EEG window."""

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1 or len(signal) < SAMPLING_FREQUENCY:
        raise ValueError("Expected a 1D signal of at least 1 second.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or infinity.")

    # Remove the mean for moment calculations.
    centered = signal - np.mean(signal)

    # Population variance and standard deviation.
    activity = float(np.var(centered, ddof=0))
    standard_deviation = float(np.sqrt(activity))

    # A constant signal has no variation.
    if np.ptp(signal) == 0.0:
        return {
            "hjorth_activity": 0.0,
            "hjorth_mobility": 0.0,
            "hjorth_complexity": 0.0,
            "std": 0.0,
            "skewness": 0.0,
            "kurtosis": 0.0,
        }

    # First and second discrete derivatives.
    first_derivative = np.diff(centered)
    second_derivative = np.diff(first_derivative)

    first_variance = float(np.var(first_derivative, ddof=0))
    second_variance = float(np.var(second_derivative, ddof=0))

    # Hjorth mobility.
    mobility = (
        float(np.sqrt(first_variance / activity))
        if first_variance > 0.0
        else 0.0
    )

    # Hjorth complexity.
    derivative_mobility = (
        float(np.sqrt(second_variance / first_variance))
        if first_variance > 0.0 and second_variance > 0.0
        else 0.0
    )

    complexity = (
        derivative_mobility / mobility
        if mobility > 0.0
        else 0.0
    )

    # Standardized statistical moments.
    third_moment = float(np.mean(centered ** 3))
    fourth_moment = float(np.mean(centered ** 4))

    skewness = (
        third_moment / (standard_deviation ** 3)
    )

    # Fisher excess kurtosis: Gaussian distribution has kurtosis 0.
    kurtosis = (
        fourth_moment / (activity ** 2)
    ) - 3.0

    features = {
        "hjorth_activity": activity,
        "hjorth_mobility": mobility,
        "hjorth_complexity": complexity,
        "std": standard_deviation,
        "skewness": float(skewness),
        "kurtosis": float(kurtosis),
    }

    if not np.all(np.isfinite(list(features.values()))):
        raise ValueError("F4 features contain NaN or infinity.")

    return features


def hjorth_row(window):
    """Table columns of one window with shape (4, n_samples)."""

    row = {}

    for channel, channel_signal in zip(CHANNELS, window):

        features = extract_hjorth_features(channel_signal)

        for feature_name, value in features.items():
            family, detail = COLUMN_PARTS[feature_name]
            row[f"{family}__{channel}__{detail}"] = value

    return row


# ==================================================
# 2. Build feature table
# ==================================================

def build_feature_table(recordings, config=None):
    """Create one F4 feature row per EEG window."""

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

    # Same D3 + D4 windows as F2 and F3
    for row, window, _ in iterate_windows(recordings, config):
        row.update(hjorth_row(window))
        rows.append(row)

    feature_columns = [
        f"{family}__{channel}__{detail}"
        for family, detail in (COLUMN_PARTS[name] for name in FEATURE_NAMES)
        for channel in CHANNELS
    ]

    return pd.DataFrame(
        rows,
        columns=METADATA_COLUMNS + feature_columns,
    )


# ==================================================
# 3. Main execution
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
    print("Calculating F4 features...")

    features = build_feature_table(recordings)

    output_directory = PROJECT_ROOT / "results"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / "features_f4.parquet"

    features.to_parquet(output_path, index=False)

    feature_columns = [
        column
        for column in features.columns
        if column not in METADATA_COLUMNS
    ]

    print("\nF4 COMPLETED")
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
