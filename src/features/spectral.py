"""F2: Welch PSD, absolute and relative band power, feature table."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.integrate import trapezoid
from scipy.signal import welch

from src.data.loader import list_recordings, load_signal
from src.preprocess.pipeline import preprocess            # D3
from src.preprocess.windowing import window_recording    # D4


# ==================================================
# 1. Configuration
# ==================================================

# Sampling frequency of the raw recordings
SAMPLING_FREQUENCY = 200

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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path=CONFIG_PATH):
    """Load the project configuration."""

    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


# ==================================================
# 2. Preprocessing (D3) and windowing (D4)
# ==================================================

def iterate_windows(recordings, config):
    """Yield (metadata, window, fs) for every window of every recording."""

    for _, recording in recordings.iterrows():

        experiment = int(recording["experiment"])

        if experiment not in CONDITIONS:
            raise ValueError(f"Unknown experiment: {experiment}")

        signal = load_signal(recording["path"])

        # D3: clean the whole recording
        cleaned, fs = preprocess(signal, SAMPLING_FREQUENCY, config)

        # D4: apply the duration cap and cut into windows
        windows = window_recording(cleaned, fs, config)

        for window_number, window in enumerate(windows):

            metadata = {
                "subject": recording["subject"],
                "experiment": experiment,
                "condition": CONDITIONS[experiment],
                "session": recording["session"],
                "window": window_number,
            }

            yield metadata, window, fs


# ==================================================
# 3. Welch PSD and band power
# ==================================================

def extract_bandpower_features(signal, fs=SAMPLING_FREQUENCY):
    """Calculate absolute and relative power for five EEG bands."""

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

    def integrate_band(low, high):
        """Integrate PSD over exact band limits using linear interpolation."""
        interior = (frequencies > low) & (frequencies < high)

        band_frequencies = np.concatenate(
            ([low], frequencies[interior], [high])
        )
        band_psd = np.interp(band_frequencies, frequencies, psd)

        return float(trapezoid(band_psd, band_frequencies))

    total_power = integrate_band(1.0, 45.0)

    features = {}

    for band, (low, high) in FREQUENCY_BANDS.items():
        power = integrate_band(low, high)

        features[f"abspower__{band}"] = np.log10(max(power, 1e-30))
        features[f"relpower__{band}"] = (
            power / total_power if total_power > 0 else 0.0
        )

    return features


def bandpower_row(window, fs):
    """Table columns of one window with shape (4, n_samples)."""

    row = {}

    for channel, channel_signal in zip(CHANNELS, window):

        features = extract_bandpower_features(channel_signal, fs)

        for feature_name, value in features.items():
            family, band = feature_name.split("__")
            row[f"{family}__{channel}__{band}"] = value

    return row


# ==================================================
# 4. Build feature table
# ==================================================

def build_feature_table(recordings, config=None):
    """Create one feature row per EEG window."""

    if config is None:
        config = load_config()

    rows = []

    for row, window, fs in iterate_windows(recordings, config):
        row.update(bandpower_row(window, fs))
        rows.append(row)

    columns = METADATA_COLUMNS + [
        f"{family}__{channel}__{band}"
        for family in ("abspower", "relpower")
        for channel in CHANNELS
        for band in FREQUENCY_BANDS
    ]

    return pd.DataFrame(rows, columns=columns)


# ==================================================
# 5. Main execution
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
    print("Calculating F2 features...")

    features = build_feature_table(recordings)

    output_directory = PROJECT_ROOT / "results"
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

    print(features[relative_columns].head(5).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
