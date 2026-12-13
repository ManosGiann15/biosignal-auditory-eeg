"""F5: Coherence and phase-locking value (PLV) for every channel pair and band."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.signal import butter, coherence, hilbert, sosfiltfilt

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
# 1. Settings
# ==================================================

# T7-F8, T7-Cz, T7-P4, F8-Cz, F8-P4, Cz-P4
CHANNEL_PAIRS = list(combinations(range(len(CHANNELS)), 2))
PAIR_NAMES = [f"{CHANNELS[i]}-{CHANNELS[j]}" for i, j in CHANNEL_PAIRS]

# Coherence must be averaged over several segments. With one segment as long
# as the window, it would be 1 for any two signals.
COHERENCE_SEGMENT_SECONDS = 1.0


# ==================================================
# 2. Coherence and PLV for one window
# ==================================================

def calculate_coherence(window, fs, bands):
    """Mean magnitude-squared coherence per channel pair and band."""

    nperseg = int(round(COHERENCE_SEGMENT_SECONDS * fs))
    features = {}

    for (i, j), pair in zip(CHANNEL_PAIRS, PAIR_NAMES):

        # A flat channel has no coherence with anything
        if np.ptp(window[i]) == 0 or np.ptp(window[j]) == 0:
            frequencies = np.fft.rfftfreq(nperseg, 1 / fs)
            values = np.zeros_like(frequencies)
        else:
            frequencies, values = coherence(
                window[i],
                window[j],
                fs=fs,
                window="hann",
                nperseg=nperseg,
                noverlap=nperseg // 2,
            )

        for band, (low, high) in bands.items():
            # [low, high): a bin on a shared limit is counted only once
            in_band = (frequencies >= low) & (frequencies < high)
            value = np.mean(values[in_band])
            features[f"coh__{pair}__{band}"] = float(np.clip(value, 0, 1))

    return features


def calculate_plv(window, fs, bands, filter_order):
    """Phase-locking value per channel pair and band."""

    flat = np.ptp(window, axis=1) == 0
    features = {}

    for band, limits in bands.items():

        sos = butter(
            filter_order, limits, btype="bandpass", fs=fs, output="sos"
        )
        filtered = sosfiltfilt(sos, window, axis=-1)
        phase = np.angle(hilbert(filtered, axis=-1))

        for (i, j), pair in zip(CHANNEL_PAIRS, PAIR_NAMES):

            if flat[i] or flat[j]:
                value = 0.0
            else:
                difference = phase[i] - phase[j]
                value = np.abs(np.mean(np.exp(1j * difference)))

            features[f"plv__{pair}__{band}"] = float(np.clip(value, 0, 1))

    return features


def extract_connectivity_features(window, fs, config):
    """Coherence and PLV of one window with shape (4, n_samples)."""

    window = np.asarray(window, dtype=np.float64)

    if window.ndim != 2 or window.shape[0] != len(CHANNELS):
        raise ValueError(f"Expected shape ({len(CHANNELS)}, n_samples).")

    if window.shape[1] < 2 * COHERENCE_SEGMENT_SECONDS * fs:
        raise ValueError("The window is too short for coherence.")

    if not np.all(np.isfinite(window)):
        raise ValueError("Signal contains NaN or infinity.")

    bands = config["features"]["bands"]
    filter_order = config["preprocess"]["filter_order"]

    features = calculate_coherence(window, fs, bands)
    features.update(calculate_plv(window, fs, bands, filter_order))

    return features


# ==================================================
# 3. Build feature table
# ==================================================

def build_feature_table(recordings, config=None):
    """Create one F5 feature row per EEG window."""

    if config is None:
        config = load_config()

    rows = []

    # Same D3 + D4 windows as F2, F3 and F4
    for row, window, fs in iterate_windows(recordings, config):
        row.update(extract_connectivity_features(window, fs, config))
        rows.append(row)

    feature_columns = [
        f"{family}__{pair}__{band}"
        for family in ("coh", "plv")
        for pair in PAIR_NAMES
        for band in config["features"]["bands"]
    ]

    return pd.DataFrame(rows, columns=METADATA_COLUMNS + feature_columns)


# ==================================================
# 4. Main execution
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
    print("Calculating F5 features...")

    features = build_feature_table(recordings)

    output_directory = PROJECT_ROOT / "results"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / "features_f5.parquet"
    features.to_parquet(output_path, index=False)

    feature_columns = features.columns[len(METADATA_COLUMNS):]

    print("\nF5 COMPLETED")
    print(f"Windows analysed: {len(features)}")
    print(f"Feature columns: {len(feature_columns)}")
    print(f"Saved to: {output_path}")

    print("\nMean value per family:")
    for family in ("coh", "plv"):
        columns = [c for c in feature_columns if c.startswith(f"{family}__")]
        print(f"{family}: {features[columns].to_numpy().mean():.3f}")


if __name__ == "__main__":
    main()
