
"""D5: Compare our EEG preprocessing with Filtered_Data."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from scipy.integrate import trapezoid
from scipy.signal import welch

from src.data.loader import CHANNELS, load_signal
from src.preprocess.pipeline import preprocess


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "default.yaml"

RAW_FS = 200

DEFAULT_RECORDINGS = [
    "s01_ex01_s01",
    "s02_ex02_s01",
    "s03_ex05",
    "s04_ex06",
    "s05_ex07",
    "s06_ex08",
    "s07_ex09",
    "s08_ex10",
]

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
    "common_passband": (1, 40),
    "upper_passband": (40, 45),
    "mains_region": (49, 51),
}


def read_sample_indices(path):
    """Read and validate the original CSV sample-index column."""

    values = pd.read_csv(
        path,
        usecols=[0],
    ).iloc[:, 0].to_numpy(dtype=np.float64)

    if values.size == 0:
        raise ValueError(f"No sample indices in {path}.")

    if not np.isfinite(values).all():
        raise ValueError(f"Invalid sample indices in {path}.")

    if not np.equal(values, np.floor(values)).all():
        raise ValueError(f"Non-integer sample indices in {path}.")

    if not np.all(np.diff(values) == 1):
        raise ValueError(
            f"Non-consecutive sample indices in {path}."
        )

    return values.astype(np.int64)


def verify_sample_alignment(raw_path, filtered_path):
    """Require identical sample indices in both CSV recordings."""

    raw_indices = read_sample_indices(raw_path)

    filtered_indices = read_sample_indices(filtered_path)

    if not np.array_equal(raw_indices, filtered_indices):
        raise ValueError(
            "Segmented and filtered sample indices do not match."
        )

    return raw_indices.size


def compute_psd(signal, fs):
    """Estimate four-channel PSD using Welch's method."""

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 2 or signal.shape[0] != len(CHANNELS):
        raise ValueError("Expected signal shape (4, n_samples).")

    if not np.isfinite(signal).all():
        raise ValueError("Signal must contain finite values.")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive.")

    nperseg = int(round(4 * fs))

    if nperseg < 2:
        raise ValueError("Welch segment length is too small.")

    if signal.shape[1] < nperseg:
        raise ValueError(
            "Recording is shorter than one Welch segment."
        )

    frequencies, psd = welch(
        signal,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
        axis=-1,
    )

    return frequencies, psd


def band_power(frequencies, psd, low, high):
    """Integrate power spectral density over a frequency band."""

    frequencies = np.asarray(
        frequencies, dtype=np.float64
    )

    psd = np.asarray(psd, dtype=np.float64)

    if frequencies.ndim != 1:
        raise ValueError("Frequencies must be one-dimensional.")

    if psd.ndim == 0 or psd.shape[-1] != frequencies.size:
        raise ValueError("PSD frequency dimension does not match.")

    if not np.isfinite(frequencies).all():
        raise ValueError("Frequencies must be finite.")

    if not np.isfinite(psd).all() or np.any(psd < 0):
        raise ValueError("PSD must be finite and non-negative.")

    if not np.all(np.diff(frequencies) > 0):
        raise ValueError("Frequencies must be strictly increasing.")

    if not (
        np.isfinite(low)
        and np.isfinite(high)
        and low < high
    ):
        raise ValueError("Invalid frequency band.")

    mask = (
        (frequencies >= low)
        & (frequencies <= high)
    )

    if mask.sum() < 2:
        raise ValueError(
            "Frequency band contains fewer than two bins."
        )

    return trapezoid(
        psd[..., mask],
        x=frequencies[mask],
        axis=-1,
    )


def power_ratio_db(numerator, denominator):
    """Calculate a power ratio in dB.

    Undefined ratios involving zero power are returned as NaN.
    """

    if not np.isfinite(numerator) or not np.isfinite(denominator):
        raise ValueError("Power values must be finite.")

    if numerator < 0 or denominator < 0:
        raise ValueError("Power values cannot be negative.")

    if numerator == 0 or denominator == 0:
        return np.nan

    return float(
        10 * (
            np.log10(numerator)
            - np.log10(denominator)
        )
    )


def plot_psd_comparison(
    recording,
    frequencies,
    raw_psd,
    cleaned_psd,
    authors_psd,
    output_dir,
    show=False,
):
    """Plot all four channels using a shared spectral methodology."""

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 9),
        sharex=True,
    )

    tiny = np.finfo(np.float64).tiny

    for index, (channel, ax) in enumerate(
        zip(CHANNELS, axes.flat)
    ):

        ax.semilogy(
            frequencies,
            np.maximum(raw_psd[index], tiny),
            color="0.55",
            alpha=0.8,
            label="Segmented EEG",
        )

        ax.semilogy(
            frequencies,
            np.maximum(cleaned_psd[index], tiny),
            color="tab:blue",
            linewidth=1.5,
            label="Our preprocessing",
        )

        ax.semilogy(
            frequencies,
            np.maximum(authors_psd[index], tiny),
            color="tab:orange",
            linewidth=1.5,
            label="Authors' filtered EEG",
        )

        ax.axvspan(
            40,
            45,
            color="tab:green",
            alpha=0.10,
            label="40–45 Hz region",
        )

        ax.axvline(
            50,
            color="tab:red",
            linestyle="--",
            alpha=0.6,
            label="50 Hz",
        )

        ax.set_title(channel)
        ax.set_xlim(0, 100)

        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (µV²/Hz)")

        ax.grid(True, alpha=0.2)

    handles, labels = axes.flat[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
    )

    fig.suptitle(
        f"D5 — Spectral comparison: {recording}",
        fontsize=15,
    )

    fig.tight_layout(rect=(0, 0.08, 1, 0.95))

    path = output_dir / f"{recording}_filtered_comparison.png"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    print(f"Saved: {path}")

    if show:
        plt.show()

    plt.close(fig)


def compare_recording(
    recording,
    config,
    output_dir,
    show=False,
):
    """Compare one matched segmented and filtered recording."""

    raw_dir = ROOT / config["paths"]["raw"]

    raw_path = (
        raw_dir / "Segmented_Data" / f"{recording}.csv"
    )

    filtered_path = (
        raw_dir / "Filtered_Data" / f"{recording}.csv"
    )

    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)

    if not filtered_path.is_file():
        raise FileNotFoundError(filtered_path)

    n_samples = verify_sample_alignment(
        raw_path,
        filtered_path,
    )

    raw = load_signal(raw_path)

    authors = load_signal(filtered_path)

    cleaned, fs = preprocess(raw, RAW_FS, config)

    if fs != RAW_FS:
        raise ValueError(
            "D5 comparison requires the reference sampling "
            "frequency of 200 Hz."
        )

    if raw.shape != authors.shape:
        raise ValueError("Raw and reference shapes differ.")

    if raw.shape[1] != n_samples:
        raise ValueError("Signal and index lengths differ.")

    if cleaned.shape != authors.shape:
        raise ValueError("Cleaned and reference shapes differ.")

    frequencies, raw_psd = compute_psd(raw, fs)

    cleaned_frequencies, cleaned_psd = compute_psd(
        cleaned,
        fs,
    )

    authors_frequencies, authors_psd = compute_psd(
        authors,
        fs,
    )

    if not np.array_equal(
        frequencies, cleaned_frequencies
    ):
        raise RuntimeError("Cleaned frequency grid differs.")

    if not np.array_equal(
        frequencies, authors_frequencies
    ):
        raise RuntimeError("Reference frequency grid differs.")

    rows = []

    for index, channel in enumerate(CHANNELS):

        for band, (low, high) in BANDS.items():

            raw_power = band_power(
                frequencies,
                raw_psd[index],
                low,
                high,
            )

            cleaned_power = band_power(
                frequencies,
                cleaned_psd[index],
                low,
                high,
            )

            authors_power = band_power(
                frequencies,
                authors_psd[index],
                low,
                high,
            )

            rows.append(
                {
                    "recording": recording,
                    "channel": channel,
                    "samples": n_samples,
                    "duration_s": n_samples / fs,
                    "sampling_frequency": fs,
                    "sample_indices_match": True,
                    "band": band,
                    "low_hz": low,
                    "high_hz": high,
                    "raw_power": raw_power,
                    "cleaned_power": cleaned_power,
                    "authors_power": authors_power,
                    "cleaned_vs_raw_db": power_ratio_db(
                        cleaned_power,
                        raw_power,
                    ),
                    "authors_vs_raw_db": power_ratio_db(
                        authors_power,
                        raw_power,
                    ),
                    "cleaned_vs_authors_db": power_ratio_db(
                        cleaned_power,
                        authors_power,
                    ),
                }
            )

    plot_psd_comparison(
        recording,
        frequencies,
        raw_psd,
        cleaned_psd,
        authors_psd,
        output_dir,
        show,
    )

    print(
        f"{recording}: matched {n_samples} samples, "
        f"{n_samples / fs:.3f} seconds"
    )

    return pd.DataFrame(rows)


def main():

    parser = argparse.ArgumentParser(
        description="Compare our EEG filtering with Filtered_Data."
    )

    parser.add_argument(
        "--recordings",
        nargs="+",
        default=DEFAULT_RECORDINGS,
        help="Recording identifiers without file extensions.",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively.",
    )

    args = parser.parse_args()

    if len(set(args.recordings)) != len(args.recordings):
        parser.error("Recording identifiers must be unique.")

    if not args.show:
        plt.switch_backend("Agg")

    with CONFIG_PATH.open() as file:
        config = yaml.safe_load(file)

    results_dir = ROOT / config["paths"]["results"]

    output_dir = results_dir / "figures" / "quality"

    diagnostics_dir = results_dir / "diagnostics"

    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    print("D5 — Filtered_Data spectral comparison")
    print(f"Recordings selected: {len(args.recordings)}")
    print()

    tables = []

    for recording in args.recordings:

        tables.append(
            compare_recording(
                recording,
                config,
                output_dir,
                args.show,
            )
        )

    table = pd.concat(tables, ignore_index=True)

    expected_rows = (
        len(args.recordings)
        * len(CHANNELS)
        * len(BANDS)
    )

    if len(table) != expected_rows:
        raise RuntimeError("Unexpected comparison table size.")

    output_path = (
        diagnostics_dir / "filtered_data_comparison.csv"
    )

    table.to_csv(output_path, index=False)

    print()
    print("=" * 60)
    print("FILTERED DATA COMPARISON SUMMARY")
    print("=" * 60)

    print(
        f"Matched recordings: "
        f"{table['recording'].nunique()}"
    )

    print(f"Spectral comparison rows: {len(table)}")

    print(
        "Undefined cleaned/reference ratios: "
        f"{table['cleaned_vs_authors_db'].isna().sum()}"
    )

    print()
    print("Our power relative to authors' power (dB):")

    print(
        table.groupby("band")["cleaned_vs_authors_db"]
        .agg(["count", "median", "min", "max"])
        .round(3)
        .to_string()
    )

    print()
    print(f"Output: {output_path}")

    print()
    print("D5 spectral comparison completed successfully.")


if __name__ == "__main__":
    main()
