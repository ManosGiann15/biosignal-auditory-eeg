
"""D9: Report-ready preprocessing and EMD figures."""

from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml

from scipy.signal import welch

from src.data.loader import CHANNELS, load_signal
from src.figure_style import (
    FULL_WIDTH,
    use_style,
    save_figure,
)
from src.preprocess.pipeline import preprocess
from src.preprocess.emd import (
    decompose_channel,
    reconstruct_channel,
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs" / "default.yaml"

RECORDING = "s01_ex05"
CHANNEL = "F8"

RAW_FS = 200

START_S = 10.0
DURATION_S = 4.0

OUTPUT_FOLDER = "d9"
FORMATS = ("png", "pdf")

RAW_COLOR = "#64748b"
FILTERED_COLOR = "#0f766e"
IMF_COLOR = "#0f766e"
RESIDUE_COLOR = "#2563eb"
NOTCH_COLOR = "#b91c1c"
PASSBAND_COLOR = "#d97706"


def display_interval(signal, fs):
    """Return a fixed time excerpt from a complete signal."""

    start = int(round(START_S * fs))
    end = int(round((START_S + DURATION_S) * fs))

    if end > len(signal):
        raise ValueError("Recording is too short for the display interval.")

    time = np.arange(start, end) / fs

    return time, signal[start:end]


def plot_raw_vs_filtered(raw, filtered, fs):
    """Figure D9.1: Compare the raw and filtered EEG."""

    time, raw_segment = display_interval(raw, fs)
    _, filtered_segment = display_interval(filtered, fs)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(FULL_WIDTH, 4.65),
        sharex=True,
        layout="constrained",
    )

    axes[0].plot(
        time,
        raw_segment,
        color=RAW_COLOR,
        linewidth=0.8,
    )

    axes[0].set_title("Raw EEG", loc="left")
    axes[0].set_ylabel("Amplitude (µV)")

    axes[1].plot(
        time,
        filtered_segment,
        color=FILTERED_COLOR,
        linewidth=0.8,
    )

    axes[1].set_title("Filtered EEG (EMD off)", loc="left")
    axes[1].set_ylabel("Amplitude (µV)")
    axes[1].set_xlabel("Time (s)")

    for ax in axes:
        ax.set_xlim(START_S, START_S + DURATION_S)
        ax.grid(alpha=0.2)

    fig.suptitle(
        f"{RECORDING}, {CHANNEL} — Before and after filtering\n"
        "Independent amplitude scales",
        fontweight="bold",
        fontsize=10,
    )

    fig.supxlabel(
        f"Full-recording SD: raw {np.std(raw):.3f} µV | "
        f"filtered {np.std(filtered):.3f} µV\n"
        "Illustrative 4-second excerpt; EMD disabled.",
        fontsize=7,
        color="#475569",
    )

    return fig


def calculate_psd(signal, fs):
    """Estimate PSD using identical Welch settings."""

    nperseg = int(round(4 * fs))

    return welch(
        signal,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling="density",
    )


def plot_psd(raw, filtered, fs, config):
    """Figure D9.2: Demonstrate frequency-domain filtering."""

    frequencies, raw_psd = calculate_psd(raw, fs)
    _, filtered_psd = calculate_psd(filtered, fs)

    low, high = config["preprocess"]["bandpass_hz"]
    notch = config["preprocess"]["notch_hz"]

    index = np.argmin(np.abs(frequencies - notch))

    attenuation = 10 * np.log10(
        max(raw_psd[index], 1e-30)
        / max(filtered_psd[index], 1e-30)
    )

    fig, ax = plt.subplots(
        figsize=(FULL_WIDTH, 4.35),
        layout="constrained",
    )

    ax.axvspan(
        low,
        high,
        color=PASSBAND_COLOR,
        alpha=0.08,
        label=f"Nominal passband ({low}–{high} Hz)",
    )

    ax.semilogy(
        frequencies,
        raw_psd,
        color=RAW_COLOR,
        linewidth=0.9,
        linestyle="--",
        label="Raw EEG",
    )

    ax.semilogy(
        frequencies,
        filtered_psd,
        color=FILTERED_COLOR,
        linewidth=1.2,
        label="Filtered EEG",
    )

    ax.axvline(
        notch,
        color=NOTCH_COLOR,
        linestyle=":",
        linewidth=1.0,
        label=f"{notch} Hz notch",
    )

    ax.set_xlim(0, fs / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (µV²/Hz)")

    ax.set_title(
        f"{RECORDING}, {CHANNEL} — Power spectral density",
        fontweight="bold",
    )

    fig.supxlabel(
        "Full-recording Welch PSD: Hann window, "
        "4 s segments, 50% overlap.\n"
        "50 Hz reduction reflects combined conventional preprocessing.",
        fontsize=7,
        color="#475569",
    )

    ax.legend(loc="lower left")
    ax.grid(alpha=0.15)

    ax.text(
        0.98,
        0.97,
        f"{notch} Hz PSD reduction: {attenuation:.2f} dB",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={
            "facecolor": "white",
            "edgecolor": "0.8",
            "alpha": 0.9,
        },
    )

    print(f"Raw {notch} Hz PSD: {raw_psd[index]:.8g}")
    print(f"Filtered {notch} Hz PSD: {filtered_psd[index]:.8g}")
    print(f"Attenuation: {attenuation:.4f} dB")

    return fig


def dominant_frequency(signal, fs):
    """Dominant frequency using the existing Welch PSD settings."""

    frequencies, power = calculate_psd(signal, fs)

    if not np.isfinite(power).all() or np.max(power) <= 0:
        return None

    return float(frequencies[np.argmax(power)])


def plot_emd(filtered, imfs, residue, fs):
    """Figure D9.3: Display all IMFs and the retained residue."""

    components = [
        *[
            (f"IMF {i + 1}", imf, IMF_COLOR)
            for i, imf in enumerate(imfs)
        ],
        ("Residue", residue, RESIDUE_COLOR),
    ]

    n_rows = (len(components) + 1) // 2

    fig = plt.figure(
        figsize=(FULL_WIDTH, max(4.0, (n_rows + 1) * 1.05)),
        layout="constrained",
    )

    grid = fig.add_gridspec(
        n_rows + 1,
        2,
        height_ratios=[1.2] + [1.0] * n_rows,
    )

    ticks = np.linspace(
        START_S,
        START_S + DURATION_S,
        5,
    )

    def draw_component(ax, signal, label, color, bottom=False):

        time, segment = display_interval(signal, fs)

        ax.plot(
            time,
            segment,
            color=color,
            linewidth=0.65,
        )

        ax.set_title(
            label,
            loc="left",
            fontsize=8,
        )

        ax.set_xlim(
            START_S,
            START_S + DURATION_S,
        )

        ax.set_xticks(ticks)
        ax.locator_params(axis="y", nbins=3)

        ax.tick_params(
            labelsize=7,
            labelbottom=bottom,
        )

        ax.grid(alpha=0.15)

    input_ax = fig.add_subplot(grid[0, :])

    draw_component(
        input_ax,
        filtered,
        "Filtered EEG input",
        RAW_COLOR,
    )

    for i, (label, component, color) in enumerate(components):

        column = i // n_rows
        row = i % n_rows

        ax = fig.add_subplot(
            grid[row + 1, column]
        )

        bottom = (
            row == n_rows - 1
            or i == len(components) - 1
        )

        draw_component(
            ax,
            component,
            label,
            color,
            bottom=bottom,
        )

        if label.startswith("IMF "):
            peak = dominant_frequency(component, fs)

            peak_label = (
                f"{peak:.2f} Hz peak"
                if peak is not None
                else "Peak unavailable"
            )

            ax.set_title(
                peak_label,
                loc="right",
                fontsize=7,
                color="#475569",
            )

    fig.supylabel("Amplitude (µV)", fontsize=9)
    reconstructed = reconstruct_channel(
        imfs,
        residue,
        drop_imfs=[],
    )

    error = np.max(
        np.abs(filtered - reconstructed)
    )

    fig.supxlabel(
        "Time (s)\n"
        f"Full recording: {len(filtered) / fs:.1f} s | "
        f"Reconstruction error: {error:.2e} µV\n"
        "IMF peaks: full-recording Welch PSD, 4 s segments.\n"
        "All components retained; decomposition does not establish artifact removal.",
        fontsize=7,
        color="#475569",
    )

    fig.suptitle(
        f"{RECORDING}, {CHANNEL} — EMD decomposition\n"
        f"{len(imfs)} IMFs and residue; independent amplitude scales",
        fontsize=10,
        fontweight="bold",
    )

    return fig


def main():
    """Generate the three D9 report figures."""

    use_style()

    with open(CONFIG_PATH, encoding="utf-8") as file:
        config = deepcopy(yaml.safe_load(file))

    # Conventional preprocessing is the default analysis.
    # EMD is demonstrated separately.
    config["preprocess"]["emd"]["enabled"] = False

    path = (
        ROOT
        / config["paths"]["parquet"]
        / "Segmented_Data"
        / f"{RECORDING}.parquet"
    )

    raw = load_signal(path)

    filtered, fs = preprocess(raw, RAW_FS, config)

    if fs != RAW_FS or raw.shape != filtered.shape:
        raise ValueError(
            "D9 comparison requires matching sampling rates "
            "and signal dimensions."
        )

    channel_index = list(CHANNELS).index(CHANNEL)

    raw_channel = raw[channel_index]
    filtered_channel = filtered[channel_index]

    imfs, residue = decompose_channel(filtered_channel)

    reconstructed = reconstruct_channel(
        imfs,
        residue,
        drop_imfs=[],
    )

    np.testing.assert_allclose(
        filtered_channel,
        reconstructed,
        atol=1e-10,
        rtol=1e-10,
    )

    reconstruction_error = np.max(
        np.abs(filtered_channel - reconstructed)
    )

    print("=" * 60)
    print("D9 — PREPROCESSING FIGURES")
    print("=" * 60)

    print("Recording:", RECORDING)
    print("Channel:", CHANNEL)
    print("Sampling frequency:", fs)
    print("Samples:", len(raw_channel))
    print("IMFs extracted:", len(imfs))
    print("Reconstruction error:", reconstruction_error)

    figures = [
        (
            "01_raw_vs_filtered",
            plot_raw_vs_filtered(
                raw_channel,
                filtered_channel,
                fs,
            ),
        ),
        (
            "02_power_spectral_density",
            plot_psd(
                raw_channel,
                filtered_channel,
                fs,
                config,
            ),
        ),
        (
            "03_emd_decomposition",
            plot_emd(
                filtered_channel,
                imfs,
                residue,
                fs,
            ),
        ),
    ]

    saved = []

    for name, fig in figures:
        paths = save_figure(
            fig,
            name,
            folder=OUTPUT_FOLDER,
            formats=FORMATS,
            close=True,
        )

        saved.extend(paths)

        for output_path in paths:
            print("Saved:", output_path)

    print("\nFigures generated:", len(figures))
    print("Files generated:", len(saved))
    print("EMD reconstruction: PASS")
    print("D9 FIGURE GENERATION: COMPLETED")


if __name__ == "__main__":
    main()
