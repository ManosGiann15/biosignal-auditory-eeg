
"""F2: Welch PSD, absolute and relative band power, feature table."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch

from src.data.loader import list_recordings, load_signal


# ==================================================
# 1. Configuration
# ==================================================

SAMPLING_FREQUENCY = 200
WINDOW_SECONDS = 4

WINDOW_SIZE = SAMPLING_FREQUENCY * WINDOW_SECONDS
STEP_SIZE = WINDOW_SIZE // 2

CHANNELS = ("T7", "F8", "Cz", "P4")

FREQUENCY_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

CONDITIONS = {
    1: "rest_open",
    2: "rest_closed",
    5: "native",
    6: "non_native",
    7: "neutral",
    8: "native",
    9: "non_native",
    10: "neutral",
}

METADATA_COLUMNS = [
    "subject",
    "experiment",
    "condition",
    "session",
    "window",
]


# ==================================================
# 2. Welch PSD and band power
# ==================================================

def extract_bandpower_features(signal):
    """Calculate absolute and relative power for five EEG bands."""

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

    def integrate_band(low, high):
        """Integrate PSD over exact band limits using linear interpolation."""
        interior = (frequencies > low) & (frequencies < high)

        band_frequencies = np.concatenate(
            ([low], frequencies[interior], [high])
        )
        band_psd = np.interp(
            band_frequencies,
            frequencies,
            psd,
        )

        return float(trapezoid(band_psd, band_frequencies))

    total_power = integrate_band(1.0, 45.0)

    features = {}

    bands = list(FREQUENCY_BANDS.items())

    for index, (band, (low, high)) in enumerate(bands):
        power = integrate_band(low, high)

        features[f"abspower__{band}"] = np.log10(
            max(power, 1e-30)
        )

        relative_power = (
            power / total_power
            if total_power > 0
            else 0.0
        )

        features[f"relpower__{band}"] = relative_power

    return features


# ==================================================
# 3. Build feature table
# ==================================================

def build_feature_table(recordings):
    """Create one feature row per EEG window."""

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

                channel_features = extract_bandpower_features(
                    channel_signal
                )

                for feature_name, value in channel_features.items():

                    family, band = feature_name.split("__")

                    row[
                        f"{family}__{channel}__{band}"
                    ] = value

            rows.append(row)
            window_number += 1

    columns = METADATA_COLUMNS + [
        f"{family}__{channel}__{band}"
        for family in ("abspower", "relpower")
        for channel in CHANNELS
        for band in FREQUENCY_BANDS
    ]

    return pd.DataFrame(rows, columns=columns)


# ==================================================
# 4. Main execution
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
    print("Calculating F2 features...")

    features = build_feature_table(recordings)

    output_directory = project_root / "results"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / "features_f2.parquet"

    features.to_parquet(output_path, index=False)

    print("\nF2 COMPLETED")
    print(f"Windows analysed: {len(features)}")
    print(f"Metadata columns: {len(METADATA_COLUMNS)}")
    print(f"Feature columns: {len(features.columns) - len(METADATA_COLUMNS)}")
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

    print("\nRelative band power:")
    relative_columns = [
        column for column in features.columns
        if column.startswith("relpower__")
    ]

    print(
        features[relative_columns]
        .head(5)
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
