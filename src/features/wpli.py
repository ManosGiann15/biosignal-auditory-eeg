"""F6: Weighted phase-lag index (wPLI) for every channel pair and band."""

import numpy as np
import pandas as pd
from scipy.signal import detrend
from scipy.signal.windows import hann

from src.features.spectral import (
    CHANNELS,
    METADATA_COLUMNS,
    PROJECT_ROOT,
    load_config,
    iterate_windows,
)
from src.features.connectivity import (
    CHANNEL_PAIRS,
    PAIR_NAMES,
    COHERENCE_SEGMENT_SECONDS,
)

from src.data.loader import list_recordings


# ==================================================
# 1. wPLI for one window
# ==================================================

def segment_spectra(window, fs):
    """FFT of 50% overlapping segments, the same ones coherence uses (F5).

    Returns (frequencies, spectra) with spectra shaped
    (n_channels, n_segments, n_frequencies).
    """

    nperseg = int(round(COHERENCE_SEGMENT_SECONDS * fs))

    segments = np.lib.stride_tricks.sliding_window_view(
        window, nperseg, axis=-1
    )[:, ::nperseg // 2]

    segments = detrend(segments, type="constant", axis=-1)
    spectra = np.fft.rfft(segments * hann(nperseg, sym=False), axis=-1)

    return np.fft.rfftfreq(nperseg, 1 / fs), spectra


def extract_wpli_features(window, fs, config):
    """wPLI of one window with shape (4, n_samples)."""

    window = np.asarray(window, dtype=np.float64)

    if window.ndim != 2 or window.shape[0] != len(CHANNELS):
        raise ValueError(f"Expected shape ({len(CHANNELS)}, n_samples).")

    if window.shape[1] < 2 * COHERENCE_SEGMENT_SECONDS * fs:
        raise ValueError("The window is too short for wPLI.")

    if not np.all(np.isfinite(window)):
        raise ValueError("Signal contains NaN or infinity.")

    frequencies, spectra = segment_spectra(window, fs)
    flat = np.ptp(window, axis=1) == 0
    features = {}

    for (i, j), pair in zip(CHANNEL_PAIRS, PAIR_NAMES):

        cross = spectra[i] * np.conj(spectra[j])
        imaginary = cross.imag.copy()

        # Identical signals leave tiny rounding errors instead of exact zeros,
        # which would otherwise look like a phase lag
        imaginary[np.abs(imaginary) <= 1e-10 * np.abs(cross)] = 0.0

        # Per frequency, averaged over the segments
        numerator = np.abs(imaginary.mean(axis=0))
        denominator = np.abs(imaginary).mean(axis=0)

        for band, (low, high) in config["features"]["bands"].items():

            in_band = (frequencies >= low) & (frequencies < high)
            total = denominator[in_band].sum()

            # Strong frequencies weigh more. The absolute value is taken
            # per frequency, so opposite lags do not cancel each other.
            value = (
                numerator[in_band].sum() / total
                if total > 0 and not (flat[i] or flat[j])
                else 0.0
            )
            features[f"wpli__{pair}__{band}"] = float(np.clip(value, 0, 1))

    return features


# ==================================================
# 2. Build feature table
# ==================================================

def build_feature_table(recordings, config=None):
    """Create one F6 feature row per EEG window."""

    if config is None:
        config = load_config()

    rows = []

    # Same D3 + D4 windows as F2 - F5
    for row, window, fs in iterate_windows(recordings, config):
        row.update(extract_wpli_features(window, fs, config))
        rows.append(row)

    feature_columns = [
        f"wpli__{pair}__{band}"
        for pair in PAIR_NAMES
        for band in config["features"]["bands"]
    ]

    return pd.DataFrame(rows, columns=METADATA_COLUMNS + feature_columns)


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
    print("Calculating F6 features...")

    features = build_feature_table(recordings)

    output_directory = PROJECT_ROOT / "results"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / "features_f6.parquet"
    features.to_parquet(output_path, index=False)

    feature_columns = features.columns[len(METADATA_COLUMNS):]

    print("\nF6 COMPLETED")
    print(f"Windows analysed: {len(features)}")
    print(f"Feature columns: {len(feature_columns)}")
    print(f"Mean wPLI: {features[feature_columns].to_numpy().mean():.3f}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
