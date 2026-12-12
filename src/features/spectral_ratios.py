
"""F3: Band ratios and normalized spectral entropy."""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.integrate import trapezoid
from scipy.signal import welch

from src.features.spectral import (
    SAMPLING_FREQUENCY,
    WINDOW_SIZE,
    CHANNELS,
    FREQUENCY_BANDS,
    METADATA_COLUMNS,
    CONDITIONS,
    STEP_SIZE,
)

from src.data.loader import list_recordings, load_signal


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

def calculate_psd(signal):
    """Calculate Welch power spectral density."""

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1 or len(signal) != WINDOW_SIZE:
        raise ValueError(
            f"Expected a 1D signal with {WINDOW_SIZE} samples."
        )

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or infinity.")

    frequencies, psd = welch(
        signal,
        fs=SAMPLING_FREQUENCY,
        window="hann",
        nperseg=WINDOW_SIZE,
        noverlap=WINDOW_SIZE // 2,
        detrend="constant",
        scaling="density",
    )

    return frequencies, psd


# ==================================================
# 3. Band power
# ==================================================

def calculate_band_powers(frequencies, psd):
    """Calculate absolute power for each EEG frequency band."""

    powers = {}

    for band, (low, high) in FREQUENCY_BANDS.items():

        mask = (
            (frequencies >= low)
            & (frequencies <= high)
        )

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

        ratio = (
            band_powers[numerator]
            / max(band_powers[denominator], EPSILON)
        )

        features[f"ratio__{ratio_name}"] = float(ratio)

    return features


# ==================================================
# 5. Normalized spectral entropy
# ==================================================

def calculate_spectral_entropy(frequencies, psd):
    """Calculate normalized spectral entropy in the 1–45 Hz range."""

    low, high = ENTROPY_FREQUENCY_RANGE

    mask = (
        (frequencies >= low)
        & (frequencies <= high)
    )

    spectral_power = psd[mask]

    total_power = np.sum(spectral_power)

    if total_power <= 0:
        return 0.0

    # Normalize PSD values into probabilities.
    probabilities = spectral_power / total_power

    # Remove zero probabilities to avoid log(0).
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(
        probabilities * np.log(probabilities)
    )

    # Normalize entropy to the interval [0, 1].
    number_of_bins = len(spectral_power)

    if number_of_bins <= 1:
        return 0.0

    normalized_entropy = entropy / np.log(number_of_bins)

    return float(normalized_entropy)


# ==================================================
# 6. Extract F3 features
# ==================================================

def extract_f3_features(signal):
    """Extract band ratios and spectral entropy from one EEG window."""

    frequencies, psd = calculate_psd(signal)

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

    return features


# ==================================================
# 7. Build feature table
# ==================================================

def build_feature_table(recordings):
    """Create one F3 feature row per EEG window."""

    rows = []

    for _, recording in recordings.iterrows():

        signal = load_signal(recording["path"])

        experiment = int(recording["experiment"])

        if experiment not in CONDITIONS:
            raise ValueError(
                f"Unknown experiment: {experiment}"
            )

        condition = CONDITIONS[experiment]

        window_number = 0

        for start in range(
            0,
            signal.shape[1] - WINDOW_SIZE + 1,
            STEP_SIZE,
        ):

            end = start + WINDOW_SIZE

            row = {
                "subject": recording["subject"],
                "experiment": experiment,
                "condition": condition,
                "session": recording["session"],
                "window": window_number,
            }

            for channel_index, channel in enumerate(CHANNELS):

                channel_signal = signal[
                    channel_index, start:end
                ]

                channel_features = extract_f3_features(
                    channel_signal
                )

                for feature_name, value in channel_features.items():

                    if feature_name.startswith("ratio__"):

                        ratio_name = feature_name.split(
                            "__", 1
                        )[1]

                        column_name = (
                            f"ratio__{channel}__{ratio_name}"
                        )

                    else:

                        column_name = f"entropy__{channel}"

                    row[column_name] = value

            rows.append(row)

            window_number += 1

    # Expected feature columns.
    feature_columns = [
        f"ratio__{channel}__{ratio}"
        for channel in CHANNELS
        for ratio in RATIO_DEFINITIONS
    ] + [
        f"entropy__{channel}"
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

    project_root = Path(__file__).resolve().parents[2]

    raw_directory = (
        project_root
        / "data"
        / "raw"
        / "auditory-eeg-1.0.0"
        / "auditory-evoked-potential-eeg-biometric-dataset-1.0.0"
    )

    recordings = list_recordings(raw_directory)

    print(f"Recordings loaded: {len(recordings)}")
    print("Calculating F3 features...")

    features = build_feature_table(recordings)

    output_directory = project_root / "results"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / "features_f3.parquet"

    features.to_parquet(output_path, index=False)

    print("\nF3 COMPLETED")
    print(f"Windows analysed: {len(features)}")
    print(f"Metadata columns: {len(METADATA_COLUMNS)}")
    print(
        f"Feature columns: "
        f"{len(features.columns) - len(METADATA_COLUMNS)}"
    )
    print(f"Total columns: {len(features.columns)}")
    print(f"Saved to: {output_path}")

    print("\nFeature prefixes:")
    print(
        features.columns.to_series()
        .str.split("__")
        .str[0]
        .value_counts()
        .to_string()
    )

    print("\nFeature preview:")
    print(
        features.drop(columns=METADATA_COLUMNS)
        .head(5)
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
