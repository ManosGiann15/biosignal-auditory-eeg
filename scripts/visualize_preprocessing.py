
"""Generate raw and preprocessed EEG visualizations."""

from pathlib import Path
import argparse

import numpy as np
import matplotlib.pyplot as plt
import yaml

from scipy.signal import welch

from src.data.loader import load_signal, CHANNELS

from src.preprocess.pipeline import preprocess


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs" / "default.yaml"

PARQUET_DIR = ROOT / "data" / "parquet" / "Segmented_Data"

FS = 200


def save_figure(fig, output_dir, filename):
    """Save a publication-quality figure."""

    path = output_dir / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    print("Figure saved to:", path)


def plot_signal(
    signal,
    fs,
    recording,
    title,
    output_dir,
    filename,
    centered=False,
):
    """Plot all four channels of an EEG signal."""

    time = np.arange(signal.shape[1]) / fs

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(14, 9),
        sharex=True,
    )

    for i, channel in enumerate(CHANNELS):

        axes[i].plot(
            time,
            signal[i],
            linewidth=0.5,
        )

        axes[i].set_ylabel(
            f"{channel}\nAmplitude"
        )

        axes[i].grid(alpha=0.2)

        if centered:

            axes[i].axhline(
                0,
                linestyle="--",
                linewidth=0.8,
                alpha=0.5,
            )

    axes[-1].set_xlabel("Time (s)")

    fig.suptitle(
        f"{recording.upper()} - {title}",
        fontsize=15,
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        filename,
    )

    return fig


def plot_comparison(
    raw,
    cleaned,
    raw_fs,
    cleaned_fs,
    recording,
    output_dir,
):
    """Compare raw and preprocessed EEG in the time domain."""

    raw_time = np.arange(raw.shape[1]) / raw_fs

    cleaned_time = (
        np.arange(cleaned.shape[1]) / cleaned_fs
    )

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(15, 10),
        sharex=True,
    )

    for i, channel in enumerate(CHANNELS):

        axes[i, 0].plot(
            raw_time,
            raw[i],
            linewidth=0.5,
        )

        axes[i, 1].plot(
            cleaned_time,
            cleaned[i],
            linewidth=0.5,
        )

        axes[i, 0].set_ylabel(
            f"{channel}\nAmplitude"
        )

        axes[i, 1].set_ylabel("Amplitude")

        axes[i, 0].grid(alpha=0.2)
        axes[i, 1].grid(alpha=0.2)

        axes[i, 1].axhline(
            0,
            linestyle="--",
            linewidth=0.8,
            alpha=0.5,
        )

    axes[0, 0].set_title("Raw EEG")
    axes[0, 1].set_title("Preprocessed EEG")

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")

    fig.suptitle(
        f"{recording.upper()}\n"
        "Before and After EEG Preprocessing",
        fontsize=15,
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        f"{recording}_comparison.png",
    )

    return fig


def plot_psd(
    raw,
    cleaned,
    raw_fs,
    cleaned_fs,
    recording,
    config,
    output_dir,
):
    """Compare power spectral density before and after filtering."""

    low_hz, high_hz = (
        config["preprocess"]["bandpass_hz"]
    )

    notch_hz = config["preprocess"]["notch_hz"]

    raw_nperseg = min(
        int(4 * raw_fs),
        raw.shape[1],
    )

    clean_nperseg = min(
        int(4 * cleaned_fs),
        cleaned.shape[1],
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 10),
        sharex=True,
    )

    for i, channel in enumerate(CHANNELS):

        raw_frequencies, raw_psd = welch(
            raw[i],
            fs=raw_fs,
            window="hann",
            nperseg=raw_nperseg,
            noverlap=raw_nperseg // 2,
        )

        clean_frequencies, clean_psd = welch(
            cleaned[i],
            fs=cleaned_fs,
            window="hann",
            nperseg=clean_nperseg,
            noverlap=clean_nperseg // 2,
        )

        ax = axes.flat[i]

        ax.semilogy(
            raw_frequencies,
            raw_psd,
            label="Raw EEG",
            linewidth=1.2,
        )

        ax.semilogy(
            clean_frequencies,
            clean_psd,
            label="Preprocessed EEG",
            linewidth=1.2,
        )

        ax.axvspan(
            low_hz,
            high_hz,
            color="green",
            alpha=0.07,
            label="Nominal passband",
        )

        ax.axvline(
            low_hz,
            color="gray",
            linestyle="--",
        )

        ax.axvline(
            high_hz,
            color="gray",
            linestyle="--",
        )

        ax.axvline(
            notch_hz,
            color="red",
            linestyle=":",
            label=f"{notch_hz} Hz notch",
        )

        ax.set_title(channel)

        ax.set_xlabel("Frequency (Hz)")

        ax.set_ylabel("PSD (amplitude²/Hz)")

        ax.set_xlim(
            0,
            max(raw_fs, cleaned_fs) / 2,
        )

        ax.grid(alpha=0.2)
        ax.legend()

    fig.suptitle(
        f"{recording.upper()}\n"
        "Power Spectral Density Before and After Preprocessing",
        fontsize=15,
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        f"{recording}_psd.png",
    )

    return fig


def main():

    parser = argparse.ArgumentParser(
        description="Visualize EEG preprocessing."
    )

    parser.add_argument(
        "--recording",
        default="s01_ex05",
        help="Recording filename without its extension.",
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures without opening plot windows.",
    )

    args = parser.parse_args()

    if args.no_show:
        plt.switch_backend("Agg")

    with open(CONFIG_PATH) as file:
        config = yaml.safe_load(file)

    output_dir = (
        ROOT
        / config["paths"]["results"]
        / "figures"
        / "preprocessing"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    recording = args.recording

    path = PARQUET_DIR / f"{recording}.parquet"

    raw = load_signal(path)

    cleaned, fs = preprocess(raw, FS, config)

    print("\n" + "=" * 60)
    print("EEG VISUALIZATION")
    print("=" * 60)

    print("Recording:", recording)
    print("Raw shape:", raw.shape)
    print("Preprocessed shape:", cleaned.shape)
    print("Sampling frequency:", fs)

    plot_signal(
        raw,
        FS,
        recording,
        "Raw EEG",
        output_dir,
        f"{recording}_raw.png",
    )

    plot_signal(
        cleaned,
        fs,
        recording,
        "Preprocessed EEG",
        output_dir,
        f"{recording}_preprocessed.png",
        centered=True,
    )

    plot_comparison(
        raw,
        cleaned,
        FS,
        fs,
        recording,
        output_dir,
    )

    plot_psd(
        raw,
        cleaned,
        FS,
        fs,
        recording,
        config,
        output_dir,
    )

    print("\nAll four figures generated successfully.")

    if not args.no_show:
        plt.show()

    plt.close("all")


if __name__ == "__main__":
    main()
